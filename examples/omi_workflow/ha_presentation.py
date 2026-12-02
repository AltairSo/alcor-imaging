"""Use measured H-alpha structure where weaker colour channels are noisy.

Presentation only: a documented synthetic luminance blend, not broadband L.
Star protection and fixed spatial smoothing avoid invented local hue features.
"""
from pathlib import Path
import json

import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, ImageCms
from scipy.ndimage import gaussian_filter

from finish import tone, compress_gamut, star_mask


def support_with_ha(folder, palette='SHO', fraction=.75, smooth_native=3.2):
    if not 0 <= fraction <= 1:
        raise ValueError('H-alpha luminance fraction must be in [0,1]')
    folder=Path(folder)
    p=json.loads((folder/'render_report.json').read_text())
    if 'Ha' not in p['parameters']['channels']:
        raise ValueError('Measured H-alpha master is required')
    inp=folder/(palette+'_Soft_Clouds_16bit.tif')
    base=tifffile.imread(inp).astype(np.float32)/65535
    h,w=base.shape[:2]
    y0,y1,x0,x1=[int(v*4/p['binning']) for v in p['parameters']['crop_bin4']]
    source=Path(p['input_run'])
    ha=fits.getdata(source/f"master_Ha_bin{p['binning']}.fits").astype(np.float32)[y0:y1,x0:x1]
    assert ha.shape==(h,w) and np.isfinite(ha).all()
    ha-=p['parameters']['backgrounds']['Ha']
    yy,xx=np.ogrid[:h,:w]
    sx,sy=p['parameters']['slopes']['Ha']
    ha-=sx*((xx+.5)/w-.5)+sy*((yy+.5)/h-.5)
    ha=gaussian_filter(ha,float(smooth_native)/p['binning'])
    ha_lum=tone(.38*np.maximum(ha,0)/p['parameters']['scales']['Ha'],strength=8,shoulder=1.9)
    ref='G' if 'G' in p['parameters']['channels'] else 'Ha'
    detection=fits.getdata(source/f"master_{ref}_bin{p['binning']}.fits").astype(np.float32)[y0:y1,x0:x1]
    protect,stars=star_mask(detection)
    protect=gaussian_filter(protect,1)
    L=np.array([.2126,.7152,.0722],np.float32)
    lum=base@L
    bright=(ha>.25*p['parameters']['scales']['Ha'])&(protect<.1)
    if np.count_nonzero(bright)<64:
        raise ValueError('Not enough strong nonstellar H-alpha for a supported finish')
    scale=float(np.median((lum[bright]-.012)/np.maximum(ha_lum[bright]-.012,.001)))
    applied_scale=float(np.clip(scale,.5,2))
    ha_lum=.012+(ha_lum-.012)*applied_scale
    new_lum=lum+fraction*(1-protect)*(ha_lum-lum)
    chroma=base-lum[...,None]
    chroma+=.85*(1-protect)[...,None]*(gaussian_filter(chroma,(3,3,0))-chroma)
    out=compress_gamut(new_lum[...,None]+chroma*(new_lum/np.maximum(lum,.02))[...,None],new_lum)
    assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1
    stem=palette+'_Ha_Detail'
    icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    t=np.uint16(np.rint(out*65535))
    tifffile.imwrite(folder/(stem+'_16bit.tif'),t,photometric='rgb',extratags=[(34675,'B',len(icc),icc,False)])
    assert np.array_equal(t,tifffile.imread(folder/(stem+'_16bit.tif')))
    im=Image.fromarray(np.uint8(np.rint(out*255)))
    im.save(folder/(stem+'.png'),icc_profile=icc)
    im.thumbnail((2400,1800),Image.Resampling.LANCZOS)
    im.save(folder/(stem+'_preview.jpg'),quality=97,icc_profile=icc)
    quiet=(protect<.03)&(gaussian_filter(lum,20)<np.percentile(lum,30))
    def scatter(a):
        a=(a-gaussian_filter(a,4))[quiet]
        return float(1.4826*np.median(np.abs(a-np.median(a)))) if len(a) else None
    report={'input':str(inp),'output':str(folder/(stem+'.png')),'shape':list(out.shape),
            'ha_master':str(source/f"master_Ha_bin{p['binning']}.fits"),
            'ha_luminance_fraction':fraction,'ha_display_scale':applied_scale,
            'scale_before_guard':scale,'scaling_pixels':int(bright.sum()),
            'smooth_sigma_pixels':float(smooth_native)/p['binning'],
            'protected_star_channel':ref,'protected_stars':len(stars),
            'quiet_scatter_before':scatter(lum),'quiet_scatter_after':scatter(out@L),
            'method':'Measured H-alpha synthetic luminance blended outside measured star profiles; fixed-scale chroma smoothing; no patch matching or generated detail.',
            'limitations':'Not broadband luminance or photometric colour. H-alpha morphology receives extra weight; weak SII/OIII fine structure is deemphasized. Original linear masters and base presentations remain unchanged.'}
    (folder/(stem+'_report.json')).write_text(json.dumps(report,indent=2))
    print('H-ALPHA SUPPORTED',palette,report,flush=True)
    return report
