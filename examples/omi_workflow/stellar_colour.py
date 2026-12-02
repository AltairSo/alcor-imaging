"""Empirical RGB colour for measured narrowband stars, run on Colab.

Only stellar chroma is changed. The input luminance, stellar positions, and
profiles are retained. Linear masters and the preceding presentation survive.
"""
from pathlib import Path
import json

import numpy as np
import sep
import tifffile
from astropy.io import fits
from PIL import Image, ImageCms
from scipy.ndimage import gaussian_filter

from finish import compress_gamut

LUMA = np.array([.2126, .7152, .0722], np.float32)


def colour_ratio(flux, gains, compression=.5, saturation=.75):
    """A restrained display ratio from positive, background-subtracted flux."""
    value = np.asarray(flux, np.float64) * np.asarray(gains, np.float64)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError('Three positive finite RGB fluxes and gains are required')
    value = value ** compression
    value /= value @ LUMA
    return (1 + saturation * (value - 1)).astype(np.float32)


def transfer_chroma(rgb, mask, ratio, strength=.9):
    """Retain the measured luminance while replacing compact stellar chroma."""
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be in [0,1]')
    lum = rgb @ LUMA
    background = gaussian_filter(rgb, (8, 8, 0))
    bg_lum = background @ LUMA
    excess = np.maximum(lum - bg_lum, 0)
    old_chroma = (rgb - lum[..., None]) - (background - bg_lum[..., None])
    wanted = excess[..., None] * (ratio - 1)
    out = rgb + (strength * mask)[..., None] * (wanted - old_chroma)
    return compress_gamut(out, lum)


def apply_rgb_star_colour(folder, palette='SHO', input_suffix='_Clean_Clouds', strength=.9):
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be in [0,1]')
    folder = Path(folder)
    p = json.loads((folder / 'render_report.json').read_text())
    if not set('RGB') <= set(p['parameters']['channels']):
        raise ValueError('RGB masters are required; do not invent stellar colours')
    inp = folder / (palette + input_suffix + '_16bit.tif')
    rgb = tifffile.imread(inp).astype(np.float32) / 65535
    h, w = rgb.shape[:2]
    scale = 4 / int(p['binning'])
    y0, y1, x0, x1 = [int(v * scale) for v in p['parameters']['crop_bin4']]
    masters = {}
    backgrounds = {}
    for c in 'RGB':
        a = fits.getdata(Path(p['input_run']) / f"master_{c}_bin{p['binning']}.fits")
        masters[c] = np.ascontiguousarray(a[y0:y1, x0:x1], dtype=np.float32)
        assert masters[c].shape == (h, w) and np.isfinite(masters[c]).all()
        backgrounds[c] = sep.Background(masters[c], bw=64, bh=64)
    detection = masters['G'] - backgrounds['G'].back()
    stars = sep.extract(detection, 5, err=backgrounds['G'].rms(), minarea=5)
    stars = stars[(stars['a'] > .8) & (stars['a'] < 8) &
                  (stars['b'] > .65 * stars['a']) & (stars['npix'] < 500)]
    mask = np.zeros((h, w), np.float32)
    ratios = np.ones_like(rgb)
    gain = [p['parameters']['rgb_gains'][c] for c in 'RGB']
    smooth = float(p['metrics']['G']['smooth_sigma_pixels'])
    measurements = []
    for star in stars:
        x, y = float(star['x']), float(star['y'])
        sigma = float(np.sqrt(star['a'] * star['b']))
        aperture = float(np.clip(2.5 * sigma, 4, 14))
        radius = int(np.ceil(2.4 * aperture))
        ix, iy = int(round(x)), int(round(y))
        xa, xb = max(0, ix-radius), min(w, ix+radius+1)
        ya, yb = max(0, iy-radius), min(h, iy+radius+1)
        yy, xx = np.ogrid[ya:yb, xa:xb]
        rr = np.hypot(xx-x, yy-y)
        disk = rr < aperture
        ann = (rr > 1.6*aperture) & (rr < 2.3*aperture)
        flux, peak, snr = [], [], []
        reliable = ann.sum() > 50 and disk.sum() > 20
        for c in 'RGB':
            patch = masters[c][ya:yb, xa:xb]
            sky = np.median(patch[ann]) if ann.any() else 0
            f = float(np.sum(patch[disk]-sky))
            pk = float(np.max(patch[disk])-sky)
            noise = max(float(backgrounds[c].globalrms), 1e-9)
            flux.append(f); peak.append(pk)
            snr.append(f / (noise*np.sqrt(max(1, int(disk.sum())))))
        # Conservative bright-star cut, matching the empirical balance audit.
        reliable = reliable and min(snr) > 25 and min(flux) > 0 and max(peak) < 25
        colour = colour_ratio(flux, gain) if reliable else np.ones(3, np.float32)
        profile_sigma = float(np.clip(1.2*np.sqrt(sigma*sigma+smooth*smooth), 2, 9))
        weight = np.exp(-.5*(rr/profile_sigma)**2).astype(np.float32)
        weight[rr > 4*profile_sigma] = 0
        take = weight > mask[ya:yb, xa:xb]
        mask[ya:yb, xa:xb][take] = weight[take]
        ratios[ya:yb, xa:xb][take] = colour
        measurements.append({'x':x,'y':y,'rgb_flux':flux,'snr':snr,
                             'rgb_peak':peak,'empirical_colour_used':bool(reliable)})
    out = transfer_chroma(rgb, mask, ratios, strength)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    error = float(np.max(np.abs(out @ LUMA - rgb @ LUMA)))
    assert error < 2e-5, error
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    stem = palette + '_Final'
    t = np.uint16(np.rint(out*65535))
    tifffile.imwrite(folder/(stem+'_16bit.tif'), t, photometric='rgb',
                     extratags=[(34675,'B',len(icc),icc,False)])
    assert np.array_equal(t, tifffile.imread(folder/(stem+'_16bit.tif')))
    im = Image.fromarray(np.uint8(np.rint(out*255)))
    im.save(folder/(stem+'.png'), icc_profile=icc)
    preview = im.copy(); preview.thumbnail((2400,1800), Image.Resampling.LANCZOS)
    preview.save(folder/(stem+'_preview.jpg'), quality=97, icc_profile=icc)
    hd = im.resize((1920,round(1920*h/w)), Image.Resampling.LANCZOS)
    hd.save(folder/(stem+'_HD.png'), icc_profile=icc)
    report = {'input':str(inp),'output':str(folder/(stem+'.png')),
              'shape':list(out.shape),'measured_stars':len(measurements),
              'empirical_rgb_stars':sum(m['empirical_colour_used'] for m in measurements),
              'neutral_fallback_stars':sum(not m['empirical_colour_used'] for m in measurements),
              'rgb_gains':dict(zip('RGB',gain)), 'strength':strength,
              'maximum_luminance_change':error,
              'method':'Compact stellar chroma from same-session RGB aperture fluxes; local annular sky; empirical ensemble balance; luminance and positions preserved.',
              'limitations':'Not catalogue colour calibration. Bright or low-SNR stars use neutral chroma. Narrowband nebular palette remains mapped colour. Optical halos may remain.',
              'stars':measurements}
    (folder/(stem+'_report.json')).write_text(json.dumps(report,indent=2))
    print('FINAL',palette,{k:v for k,v in report.items() if k!='stars'},flush=True)
    return report
