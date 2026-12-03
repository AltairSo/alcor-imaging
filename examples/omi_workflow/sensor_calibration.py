"""Matched native-detector calibration, with bounded-memory GPU masters.

Run on Colab. Original FITS are read-only. Raw master darks include bias and are
never exposure-scaled. Flats are bias corrected; any residual dark contribution
is measured and reported, not silently assumed to be zero. Optical compatibility
of flats still needs inspection: headers cannot establish unchanged dust/focus.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor,as_completed

import numpy as np
from astropy.io import fits

from alcor_imaging import StackConfig, stack
from archive import atomic_json, digest
from quality import bin_mean

DETECTOR_KEYS = ('INSTRUME', 'NAXIS1', 'NAXIS2', 'XBINNING', 'YBINNING',
                 'GAIN', 'OFFSET', 'READMODE', 'XORGSUBF', 'YORGSUBF')
REQUIRED_KEYS = ('INSTRUME', 'NAXIS1', 'NAXIS2', 'XBINNING', 'YBINNING', 'GAIN', 'OFFSET')


def detector_key(header):
    missing = [k for k in REQUIRED_KEYS if header.get(k) is None]
    if missing:
        raise ValueError('Missing detector metadata: ' + ', '.join(missing))
    return tuple(header.get(k) for k in DETECTOR_KEYS)


def validate_match(light, master, *, temperature_tolerance=1.5):
    if detector_key(light) != detector_key(master):
        differences = [k for k in DETECTOR_KEYS if light.get(k) != master.get(k)]
        raise ValueError('Calibration detector mismatch: ' + ', '.join(differences))
    a, b = light.get('CCD-TEMP'), master.get('CCD-TEMP')
    if a is None or b is None or not np.isfinite([a, b]).all():
        raise ValueError('Measured detector temperatures are required')
    if abs(float(a)-float(b)) > temperature_tolerance:
        raise ValueError(f'Calibration temperature mismatch: {a} versus {b} C')


class FitsPlane:
    """Unscaled FITS memmap; apply BZERO/BSCALE only to requested pixels."""
    def __init__(self, path):
        self.hdus = fits.open(path, memmap=True, do_not_scale_image_data=True)
        self.hdu = next(h for h in self.hdus if h.header.get('NAXIS') == 2)
        self.header = self.hdu.header.copy()
    def read(self, key=np.s_[:]):
        a = np.array(self.hdu.data[key], dtype=np.float32)
        a *= float(self.header.get('BSCALE', 1))
        a += float(self.header.get('BZERO', 0))
        return a
    def close(self):
        self.hdus.close()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.close()


def robust_scatter(a):
    a = np.asarray(a)
    return float(1.4826*np.nanmedian(np.abs(a-np.nanmedian(a))))


def stage_originals(root, destination='/content/calibration_raw', workers=3):
    """Sequential buffered copies avoid thousands of random Drive FUSE reads."""
    root=Path(root);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in (root/'raw').rglob('*') if p.suffix.lower() in {'.fits','.fit','.fts'})
    def copy(path):
        relative=path.relative_to(root/'raw');out=destination/relative
        receipt=root/'receipts'/Path(str(relative)+'.json')
        expected=json.loads(receipt.read_text()) if receipt.exists() else None
        if out.exists() and expected and out.stat().st_size==expected['bytes'] and digest(out)==expected['sha256']:
            return str(relative)
        out.parent.mkdir(parents=True,exist_ok=True);part=out.with_name(out.name+'.part')
        with path.open('rb') as src,part.open('wb') as dst:
            shutil.copyfileobj(src,dst,length=8*1024**2)
        if expected and (part.stat().st_size!=expected['bytes'] or digest(part)!=expected['sha256']):
            raise ValueError('Calibration staging checksum mismatch: '+str(relative))
        part.replace(out)
        return str(relative)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(copy,p) for p in paths]
        for i,f in enumerate(as_completed(futures)):
            f.result()
            if (i+1)%10==0 or i+1==len(paths):print('CALIBRATION LOCAL STAGING',i+1,'/',len(paths),flush=True)
    return destination


def inventory(root, raw_root=None):
    root = Path(root)
    raw_root=Path(raw_root) if raw_root is not None else root/'raw'
    rows = []
    for path in sorted(raw_root.rglob('*')):
        if path.suffix.lower() not in {'.fits', '.fit', '.fts'}:
            continue
        with FitsPlane(path) as plane:
            h = dict(plane.header)
            detector_key(h)
            sample = plane.read(np.s_[::16, ::16])
        kind = str(h.get('IMAGETYP', '')).upper().replace(' FRAME', '')
        record = {'path': str(path.relative_to(raw_root)), 'header': h,
                  'kind': kind, 'filter': h.get('FILTER'), 'exposure': h.get('EXPTIME'),
                  'median': float(np.median(sample)), 'scatter': robust_scatter(sample),
                  'saturated_fraction_sample': float(np.mean(sample >= 65000)),
                  'nonfinite_fraction_sample': float(np.mean(~np.isfinite(sample)))}
        receipt = root/'receipts'/Path(record['path']+'.json')
        record['sha256'] = json.loads(receipt.read_text())['sha256'] if receipt.exists() else digest(path)
        rows.append(record)
        if len(rows)%20==0:print('CALIBRATION INVENTORY',len(rows),'frames inspected',flush=True)
    atomic_json(root/'calibration_inventory.json', rows)
    return rows


def _combine(rows, root, output, scratch, *, bias=None, normalize=False, backend='gpu',raw_root=None):
    """Materialize one frame at a time; stack reads only bounded tiles."""
    scratch = Path(scratch); scratch.mkdir(parents=True, exist_ok=True)
    frames = []; scales = []
    shape = None
    try:
        for i, row in enumerate(rows):
            with FitsPlane((Path(raw_root) if raw_root is not None else Path(root)/'raw')/row['path']) as plane:
                a = plane.read()
            if bias is not None:
                a -= bias
            scale = float(np.median(a[::8, ::8])) if normalize else 1.
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Nonpositive calibration normalization')
            if normalize:
                a /= scale
            shape = a.shape
            path = scratch/f'input_{i:03d}.npy'
            np.save(path, a); del a
            frames.append(np.load(path, mmap_mode='r')); scales.append(scale)
        master = stack(frames, StackConfig(method='sigma_clip_mean', sigma=4.,
                       max_iterations=3, tile_size=512, backend=backend))
        if normalize:
            master /= float(np.median(master[::8, ::8]))
        np.save(output, master)
        hdu = fits.PrimaryHDU(master)
        head = hdu.header
        for k in DETECTOR_KEYS:
            if rows[0]['header'].get(k) is not None:
                head[k] = rows[0]['header'][k]
        head['CCD-TEMP'] = float(np.median([r['header']['CCD-TEMP'] for r in rows]))
        head['NCOMBINE'] = len(rows); head['EXPTIME'] = float(rows[0]['exposure'])
        if rows[0]['filter'] is not None:head['FILTER'] = rows[0]['filter']
        head['CALTYPE'] = rows[0]['kind']; head['BIASSUB'] = bias is not None
        head['HISTORY'] = '4-sigma clipped mean; native sensor pixels; no resampling.'
        hdu.writeto(Path(output).with_suffix('.fits'), overwrite=True)
        return {'path': Path(output).name, 'frames': len(rows), 'shape': list(shape),
                'header': dict(head), 'normalization_levels': scales,
                'sources': [{'path': r['path'], 'sha256': r['sha256']} for r in rows],
                'sha256': digest(output),
                'percentiles': np.percentile(master[::8, ::8], [0, .1, 1, 50, 99, 99.9, 100]).tolist()}
    finally:
        frames.clear()
        # Only our temporary materialized copies; original FITS stay on Drive.
        for path in scratch.glob('input_*.npy'):
            path.unlink()


def build_library(root, *, backend='gpu', scratch='/content/calibration_build', min_frames=10,raw_root=None,
                  exclude_darks_reason=None, flat_dark_bound=None, inventory_rows=None):
    root = Path(root)
    rows = inventory_rows if inventory_rows is not None else inventory(root,raw_root=raw_root)
    if exclude_darks_reason and (not flat_dark_bound or not flat_dark_bound.get('evidence')):
        raise ValueError('Excluding darks requires a documented independent flat-dark bound')
    groups = {detector_key(r['header']) for r in rows}
    if len(groups) != 1:
        raise ValueError('Build separate libraries for each detector/gain/geometry group')
    temps = [float(r['header']['CCD-TEMP']) for r in rows]
    if max(temps)-min(temps) > 3:
        raise ValueError('Calibration frames span incompatible detector temperatures')
    key = hashlib.sha256(json.dumps({'sources': [(r['path'], r['sha256']) for r in rows],
                                    'exclude_darks_reason':exclude_darks_reason,
                                    'flat_dark_bound':flat_dark_bound,
                                    'version': 2}, sort_keys=True).encode()).hexdigest()[:16]
    out = root/'masters'/key; out.mkdir(parents=True, exist_ok=True)
    existing = out/'library.json'
    if existing.exists():
        return json.loads(existing.read_text())
    result = {'identity': key, 'output': str(out), 'bias': None, 'darks': {}, 'flats': {},
              'temperature_range': [min(temps), max(temps)], 'rejected': [],
              'method': 'Native sensor bias, exact raw darks, bias-corrected normalized flats; 4-sigma clipped means.'}
    if exclude_darks_reason:
        result['method']='Native bias and filter-matched flats; supplied darks explicitly excluded after quality audit.'
        result['dark_exclusion_reason']=exclude_darks_reason
        result['flat_dark_bound']=flat_dark_bound
    kinds = defaultdict(list)
    for r in rows:
        if r['kind']=='DARK' and exclude_darks_reason:
            result['rejected'].append({'path':r['path'],'reason':exclude_darks_reason});continue
        if r['nonfinite_fraction_sample'] > 0 or r['saturated_fraction_sample'] > .001:
            result['rejected'].append({'path': r['path'], 'reason': 'Nonfinite or saturated calibration'}); continue
        if r['kind'] == 'FLAT' and not 5000 < r['median'] < 55000:
            result['rejected'].append({'path': r['path'], 'reason': 'Flat level outside validated range'}); continue
        kinds[r['kind']].append(r)
    if len(kinds['BIAS']) < min_frames:
        raise ValueError('Insufficient matching bias frames')
    print('MASTER BIAS', len(kinds['BIAS']), flush=True)
    result['bias'] = _combine(kinds['BIAS'], root, out/'bias.npy', scratch, backend=backend,raw_root=raw_root)
    bias = np.load(out/'bias.npy', mmap_mode='r')
    for exposure in sorted({float(r['exposure']) for r in kinds['DARK']}):
        chosen = [r for r in kinds['DARK'] if float(r['exposure']) == exposure]
        if len(chosen) < min_frames:
            raise ValueError(f'Insufficient darks for {exposure}s')
        print('MASTER DARK', exposure, len(chosen), flush=True)
        result['darks'][str(exposure)] = _combine(chosen, root, out/f'dark_{exposure:g}s.npy', scratch, backend=backend,raw_root=raw_root)
        atomic_json(out/'build_progress.json', result)
    for filt in sorted({r['filter'] for r in kinds['FLAT']}):
        chosen = [r for r in kinds['FLAT'] if r['filter'] == filt]
        if len(chosen) < min_frames:
            raise ValueError(f'Insufficient flats for {filt}')
        if len({float(r['exposure']) for r in chosen}) != 1:
            raise ValueError('Flat exposures differ; separate before validating dark contribution')
        print('MASTER FLAT', filt, len(chosen), flush=True)
        result['flats'][filt] = _combine(chosen, root, out/f'flat_{filt}.npy', scratch,
                                       bias=bias, normalize=True, backend=backend,raw_root=raw_root)
        result['flats'][filt]['correction'] = 'Bias only; no matched flat-dark supplied'
        atomic_json(out/'build_progress.json', result)
    if not result['flats']:
        raise ValueError('Matched flats are required')
    if not result['darks']:
        if not exclude_darks_reason:raise ValueError('No darks; explicit audited exclusion is required')
        upper=float(flat_dark_bound['upper_adu'])
        exposure=float(flat_dark_bound['exposure_seconds'])
        if not np.isfinite(upper) or upper<0 or exposure<=0:raise ValueError('Invalid flat-dark bound')
        for rec in result['flats'].values():
            if float(rec['header']['EXPTIME'])>exposure:raise ValueError('Flat exposure exceeds bound validation exposure')
            rec['unscaled_short_dark_99pct_fraction_of_flat']=None
            rec['bulk_dark_upper_fraction_of_flat']=upper/min(rec['normalization_levels'])
            if rec['bulk_dark_upper_fraction_of_flat']>.002:raise ValueError('Independent flat dark bound exceeds 0.2%')
        result['hot_pixels']={'fraction':0.,'method':'No hot-pixel map derived from rejected darks; integration rejection only'}
        np.save(out/'hot_pixels.npy',np.zeros(bias.shape,dtype=bool))
        atomic_json(existing,result);atomic_json(root/'current_library.json',result)
        print('BIAS / FLAT MASTERS COMPLETE; DARKS EXCLUDED',out,flush=True)
        return result
    dark_long = np.load(out/result['darks'][max(result['darks'], key=float)]['path'], mmap_mode='r')
    current = np.asarray(dark_long)-bias
    limit = max(100., float(np.median(current))+12*robust_scatter(current[::8, ::8]))
    bad = current > limit
    result['hot_pixels'] = {'threshold_adu': limit, 'fraction': float(np.mean(bad)),
                            'method': 'Persistent high-dark-current pixels from longest master dark'}
    if bad.mean() > .01:
        raise ValueError('Unexpectedly large detector defect fraction; inspect calibration')
    np.save(out/'hot_pixels.npy', bad)
    # Quantify whether omitting a flat-dark could materially bias the illumination map.
    short_exp = min(result['darks'], key=float)
    short_dark = np.load(out/result['darks'][short_exp]['path'], mmap_mode='r')
    current_sample = (short_dark[::8, ::8]-bias[::8, ::8])[~bad[::8, ::8]]
    result['short_dark_current_percentiles_adu'] = np.percentile(current_sample, [1, 50, 99, 99.9]).tolist()
    for rec in result['flats'].values():
        rec['unscaled_short_dark_99pct_fraction_of_flat'] = float(max(0,np.percentile(current_sample,99))/min(rec['normalization_levels']))
        if rec['unscaled_short_dark_99pct_fraction_of_flat']>.002:
            raise ValueError('Flat dark-current bound exceeds 0.2%; matching flat-darks or an explicitly validated model are required')
    atomic_json(existing, result)
    atomic_json(root/'current_library.json', result)
    print('CALIBRATION MASTERS COMPLETE', out, flush=True)
    return result


def stage_masters(report,destination='/content/calibration_masters'):
    source=Path(report['output']);out=Path(destination)/report['identity'];out.mkdir(parents=True,exist_ok=True)
    records=[report['bias'],*report['darks'].values(),*report['flats'].values(),{'path':'hot_pixels.npy'}]
    for rec in records:
        name=rec['path']
        if Path(name).name!=name:raise ValueError('Expected a calibration master filename')
        dest=out/name
        if dest.exists() and dest.stat().st_size==(source/name).stat().st_size:
            if 'sha256' not in rec or digest(dest)==rec['sha256']:continue
        part=dest.with_name(dest.name+'.part')
        with (source/name).open('rb') as src,part.open('wb') as dst:
            shutil.copyfileobj(src,dst,length=8*1024**2)
        if 'sha256' in rec and digest(part)!=rec['sha256']:raise ValueError('Master checksum mismatch: '+name)
        part.replace(dest)
    return out


class SensorLibrary:
    def __init__(self, manifest, *, allow_bias_only_exposures=(), temperature_tolerance=1.5,
                 cache_root='/content/calibrated_light_cache',master_cache=None):
        self.report = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else manifest
        self.folder = Path(self.report['output'])
        if master_cache is not None:self.folder=stage_masters(self.report,master_cache)
        self.identity = self.report['identity']
        self.allow_bias_only_exposures = tuple(float(e) for e in allow_bias_only_exposures)
        self.temperature_tolerance = temperature_tolerance
        self.bias = np.load(self.folder/self.report['bias']['path'], mmap_mode='r')
        self.hot = np.load(self.folder/'hot_pixels.npy', mmap_mode='r')
        self.hot_y, self.hot_x = np.where(self.hot)
        policy = hashlib.sha256(json.dumps({'bias_only':self.allow_bias_only_exposures,
            'temperature_tolerance':temperature_tolerance,'version':1},sort_keys=True).encode()).hexdigest()[:10]
        self.cache_root = Path(cache_root)/self.identity/policy
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.flats = {c: np.load(self.folder/r['path'], mmap_mode='r') for c,r in self.report['flats'].items()}
        self.darks = {float(e): np.load(self.folder/r['path'], mmap_mode='r') for e,r in self.report['darks'].items()}

    def plan(self, header):
        validate_match(header, self.report['bias']['header'], temperature_tolerance=self.temperature_tolerance)
        filt = header.get('FILTER'); exposure = float(header['EXPTIME'])
        if filt not in self.flats:
            raise ValueError(f'No matched flat for {filt}')
        validate_match(header, self.report['flats'][filt]['header'], temperature_tolerance=self.temperature_tolerance)
        matches = [e for e in self.darks if np.isclose(e, exposure, rtol=1e-6, atol=0)]
        if matches:
            dark_exp = matches[0]
            validate_match(header, self.report['darks'][str(dark_exp)]['header'], temperature_tolerance=self.temperature_tolerance)
            method = 'EXACT_DARK_FLAT'
        elif exposure in self.allow_bias_only_exposures:
            dark_exp = None; method = 'BIAS_FLAT_NO_MATCHED_DARK'
        else:
            raise ValueError(f'No exact {exposure:g}s dark; no automatic CMOS dark scaling')
        return {'method': method, 'filter': filt, 'exposure': exposure, 'dark_exposure': dark_exp,
                'library': self.identity, 'temperature_C': float(header['CCD-TEMP'])}

    def apply(self, path, *, binning=2):
        if binning not in (1,2,4):
            raise ValueError('binning must be 1, 2 or 4')
        with FitsPlane(path) as plane:
            plan = self.plan(plane.header)
            a = plane.read()
        dark = self.bias if plan['dark_exposure'] is None else self.darks[plan['dark_exposure']]
        if plan['dark_exposure'] is not None:
            # A dark brighter than the entire light sky cannot represent its
            # detector signal. Reject before it can imprint false structure.
            sample=a[::16,::16];residual=sample-dark[::16,::16]
            noise=max(robust_scatter(np.diff(sample,axis=1))/np.sqrt(2),1.)
            if float(np.median(residual)) < -5*noise:
                raise ValueError('Master dark is incompatible with measured light background; inspect contamination/pedestal')
        a -= dark  # Raw dark already contains bias. Never subtract it twice.
        flat = self.flats[plan['filter']]
        valid = np.isfinite(flat) & (flat > .2) & (flat < 4)
        np.divide(a, flat, out=a, where=valid)
        a[~valid] = np.nan
        # Interpolate only independently measured hot detector pixels. No star
        # detection, astronomical detail synthesis, or negative-value clipping.
        yy, xx = self.hot_y, self.hot_x
        if len(yy):
            neighbours=[]
            for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                y=np.clip(yy+dy,0,a.shape[0]-1);x=np.clip(xx+dx,0,a.shape[1]-1)
                neighbours.append(np.where(~self.hot[y,x]&valid[y,x],a[y,x],np.nan))
            a[yy,xx]=np.nanmedian(neighbours,axis=0)
        plan['hot_pixel_interpolation_fraction'] = self.report['hot_pixels']['fraction']
        plan['invalid_flat_fraction'] = float(np.mean(~valid))
        if plan['invalid_flat_fraction']>.001:
            raise ValueError('More than 0.1% of flat pixels are invalid; inspect the flat before processing')
        if binning != 1:
            a = bin_mean(a, binning)
        return a, plan

    def frame(self, root, row, *, binning=2):
        """Reusable Colab cache, isolated from the previous lights-only cache."""
        identity = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:10]+'_'+row['id']
        metadata = self.cache_root/(identity+'.json')
        path = self.cache_root/f'{identity}_bin{binning}.npy'
        if path.exists() and metadata.exists():
            return np.load(path,mmap_mode='r'), json.loads(metadata.read_text())
        base_bin = min(binning,2)
        original=Path(root)/'raw'/row['path']
        # Stage one buffered FITS per worker; do not fault thousands of memmap
        # pages through Drive. These temporary copies never replace originals.
        with tempfile.TemporaryDirectory(prefix='alcor_light_') as scratch:
            staged=Path(scratch)/'light.fits'
            with original.open('rb') as src,staged.open('wb') as dst:
                shutil.copyfileobj(src,dst,length=8*1024**2)
            if staged.stat().st_size!=original.stat().st_size:raise IOError('Incomplete science-frame staging')
            a, plan = self.apply(staged,binning=base_bin)
        np.save(self.cache_root/f'{identity}_bin{base_bin}.npy',a)
        if base_bin==2:
            np.save(self.cache_root/f'{identity}_bin4.npy',bin_mean(a,2))
        atomic_json(metadata,plan)
        del a
        return np.load(path,mmap_mode='r'),plan

    def clear_frames(self, root, rows):
        """Remove only generated Colab cache files for a completed target."""
        prefix=hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:10]+'_'
        for row in rows:
            identity=prefix+row['id']
            for suffix in ['.json','_bin1.npy','_bin2.npy','_bin4.npy']:
                (self.cache_root/(identity+suffix)).unlink(missing_ok=True)

    def prefetch(self, root, rows, workers=2):
        """Bounded parallel Drive reads; all calibration compute stays in Colab."""
        def prepare(row):
            data,plan=self.frame(root,row,binning=4)
            del data
            return row['path']
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(prepare,row) for row in rows]
            for i,job in enumerate(as_completed(jobs)):
                job.result()
                if (i+1)%10==0 or i+1==len(rows):print('CALIBRATED LIGHT CACHE',i+1,'/',len(rows),flush=True)
