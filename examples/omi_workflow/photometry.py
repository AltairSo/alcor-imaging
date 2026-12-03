"""Relative stellar photometry for multi-night, lights-only integration.

Run on Colab after morphology screening. Compare the same unsaturated stars
within each filter; this is transparency normalization, not absolute colour
calibration. Originals are untouched and decisions remain separately auditable.
"""
from pathlib import Path
import json
import re
import warnings

import numpy as np
import sep

from archive import atomic_json
from process import catalog, choose_reference, compatible_key, transform


def field_overlap(matrix, shape, grid=96):
    """Fraction of the reference field covered, including 180-degree flips."""
    h,w=shape
    y,x=np.meshgrid((np.arange(grid)+.5)*h/grid-.5,
                    (np.arange(grid)+.5)*w/grid-.5,indexing='ij')
    points=np.stack([x.ravel(),y.ravel(),np.ones(x.size)])
    source=np.linalg.inv(matrix)@points
    return float(np.mean((source[0]>=-.5)&(source[0]<w-.5)&
                         (source[1]>=-.5)&(source[1]<h-.5)))


def aperture_fluxes(image, positions):
    """Fixed, generous apertures with local sky; reject low-S/N/clipped stars.

    Coordinates and radii are in 4x4 review pixels. A 4000-ADU ceiling in any
    binned pixel conservatively excludes native 16-bit saturation.
    """
    yy,xx=np.mgrid[-11:12,-11:12];rr=np.hypot(xx,yy)
    disk=rr<=4.5;ann=(rr>=7)&(rr<=10.5)
    h,w=image.shape;flux=np.full(len(positions),np.nan)
    for i,(x,y) in enumerate(positions):
        x,y=int(round(x)),int(round(y))
        if not (11<=x<w-11 and 11<=y<h-11):continue
        cut=image[y-11:y+12,x-11:x+12]
        if not np.isfinite(cut).all() or np.max(cut[disk])>=4000:continue
        sky=float(np.median(cut[ann]))
        noise=max(float(np.median(np.abs(cut[ann]-sky))*1.4826),1e-6)
        value=float(np.sum(cut[disk]-sky,dtype=np.float64))
        error=noise*np.sqrt(disk.sum()*(1+disk.sum()/ann.sum()))
        if value>30*error:flux[i]=value
    return flux


def relative_throughput(flux, minimum_stars=20):
    """Robust same-star ratios; normalize each filter to its 90th percentile."""
    flux=np.asarray(flux,dtype=float)
    flux=np.where(np.isfinite(flux)&(flux>0),flux,np.nan)
    valid=np.sum(np.isfinite(flux),axis=0)>=max(2,int(np.ceil(len(flux)*.4)))
    flux=flux[:,valid]
    if flux.shape[1]<minimum_stars:
        raise ValueError('Too few shared unsaturated stars for transparency measurement')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        template=np.nanmedian(flux,axis=0)
        ratios=flux/template
        level=np.nanmedian(ratios,axis=1)
        residual=ratios/level[:,None]
        scatter=1.4826*np.nanmedian(np.abs(residual-1),axis=1)
        keep=np.abs(residual-1)<np.maximum(.12,4*scatter[:,None])
        ratios=np.where(keep,ratios,np.nan)
        count=np.sum(np.isfinite(ratios),axis=1)
        level=np.nanmedian(ratios,axis=1)
    level[count<minimum_stars]=np.nan
    clear=float(np.nanpercentile(level,90))
    if not np.isfinite(clear) or clear<=0:raise ValueError('No reliable transparency reference')
    return level/clear,count,scatter


def select_integration_reference(audit):
    """Retain the inspected field while never reinserting a rejected anchor.

    A geometrically useful template can itself fail the transparency audit.
    Its accepted, already-matched neighbours provide the integration anchor.
    This changes framing only; it does not relax any frame-selection decision.
    """
    anchor = audit['reference']
    accepted = [r for r in audit['records'] if r['status'] == 'accepted'
                and r['path'] in audit['scale_factors']
                and r.get('overlap', 0) >= audit['minimum_overlap']]
    if not accepted:
        raise ValueError('No audited, overlapping light can anchor integration')
    if any(r['path'] == anchor for r in accepted):
        return {'path': anchor, 'audit_reference': anchor, 'changed': False,
                'reason': 'The inspected reference passed the stellar audit.'}
    previous = next((r for r in audit['records'] if r['path'] == anchor), {})
    same_filter = [r for r in accepted if r['filter'] == previous.get('filter')]
    pool = same_filter or accepted
    full_field = [r for r in pool if r['overlap'] >= .98]
    pool = full_field or pool
    clear = [r for r in pool if (r.get('relative_transparency') or 0) >= .9]
    pool = clear or pool
    chosen = min(pool, key=lambda r: (r.get('rms_binned_px', float('inf')), r['path']))
    return {'path': chosen['path'], 'audit_reference': anchor, 'changed': True,
            'reason': previous.get('reason', 'Original anchor did not pass the stellar audit.'),
            'selection': 'Accepted same-field neighbour; prefer the same filter, full overlap and clear throughput, then minimum stellar registration residual.'}


def audit_target(root,target,nights,reference_path,minimum_throughput=.65,
                 minimum_overlap=.8,minimum_stars=20,calibration=None):
    root=Path(root)
    rows=json.loads((root/'quality/frame_report.json').read_text())
    op=root/'quality/overrides.json'
    overrides=json.loads(op.read_text()) if op.exists() else {}
    selected=[]
    for r in rows:
        if r.get('object')!=target or r.get('night') not in nights:continue
        override=overrides.get(r['path'],{})
        status=r['status'] if override.get('source')=='stellar_flux_audit' else override.get('status',r['status'])
        if status in {'candidate','accepted'} and str(r.get('image_type','')).upper() in {'LIGHT','LIGHT FRAME'} and float(r.get('exposure') or 0)>=1:
            selected.append(r)
    if not selected or len({compatible_key(r) for r in selected})!=1:
        raise ValueError('Expected a nonempty, compatible light-frame selection')
    ref=choose_reference(selected,reference_path)
    if calibration is not None:calibration.prefetch(root,selected)
    def load(r):
        if calibration is not None:return calibration.frame(root,r,binning=4)[0]
        return np.load(root/'quality/cache'/(r['id']+'.npy'))
    reference=load(ref);refcat=catalog(reference)
    # SEP requests a writable buffer even when it only measures background.
    # Calibrated frames are intentionally read-only memory-mapped caches.
    bg=sep.Background(np.array(reference,dtype=np.float32,order='C',copy=True),bw=64,bh=64)
    obj=sep.extract(reference-bg.back(),5,err=bg.rms(),minarea=5)
    obj=obj[(obj['a']>.6)&(obj['b']>.45)&(obj['b']/obj['a']>.6)&(obj['npix']<300)&
            (obj['peak']+float(bg.globalback)<4000)]
    obj=obj[np.argsort(obj['flux'])[::-1]][:400]
    positions=np.column_stack([obj['x'],obj['y']])
    records=[];groups={}
    for i,r in enumerate(sorted(selected,key=lambda r:r['path'])):
        rec={'path':r['path'],'night':r['night'],'filter':r['filter'],'exposure':r['exposure']}
        try:
            a=load(r)
            matrix,stats=(np.eye(3),{'matches':len(refcat),'rms_binned_px':0.}) if r['id']==ref['id'] else transform(catalog(a),refcat)
            overlap=field_overlap(matrix,reference.shape)
            rec.update(stats,overlap=overlap,matrix_bin4=matrix.tolist())
            if overlap<minimum_overlap:raise ValueError('Insufficient common field coverage')
            source=(np.linalg.inv(matrix)@np.column_stack([positions,np.ones(len(positions))]).T).T[:,:2]
            flux=aperture_fluxes(a,source)/float(r['exposure'])
            rec['status']='measured'
            groups.setdefault(r['filter'],[]).append((rec,flux))
        except Exception as e:
            rec.update(status='excluded',reason=str(e))
        records.append(rec)
        print('PHOTOMETRY',i+1,len(selected),rec['status'],r['path'],flush=True)
    scales={};decisions={}
    for filt,items in groups.items():
        level,count,scatter=relative_throughput([f for _,f in items],minimum_stars)
        for (rec,_),value,n,s in zip(items,level,count,scatter):
            rec.update(relative_transparency=float(value) if np.isfinite(value) else None,
                       comparison_stars=int(n),ratio_scatter=float(s) if np.isfinite(s) else None)
            if not np.isfinite(value) or n<minimum_stars:
                rec.update(status='excluded',reason='Insufficient reliable same-star photometry')
            elif value<minimum_throughput:
                rec.update(status='excluded',reason='Severely attenuated stellar flux relative to clear frames in this filter')
            else:
                rec['status']='accepted';rec['photometric_scale']=float(1/value)
                scales[rec['path']]=rec['photometric_scale']
    for rec in records:
        if rec['status']=='excluded':
            decisions[rec['path']]={'status':'review','reason':rec['reason'],'source':'stellar_flux_audit'}
    result={'target':target,'nights':list(nights),'reference':ref['path'],
            'minimum_throughput':minimum_throughput,'minimum_overlap':minimum_overlap,
            'minimum_stars':minimum_stars,'control_stars':len(positions),
            'method':'Same-filter, same-star aperture flux rates; per-filter 90th-percentile reference. Local annular sky; no catalogue or external image.',
            'aperture_bin4':4.5,'sky_annulus_bin4':[7,10.5],
            'records':records,'scale_factors':scales,'decisions':decisions,
            'calibration_library':calibration.identity if calibration is not None else None}
    folder=root/'quality'/re.sub(r'[^A-Za-z0-9_-]+','_',target).strip('_')
    if calibration is not None:folder=folder/'calibrated'/calibration.identity
    atomic_json(folder/'stellar_flux_audit.json',result)
    return result
