"""Physical calibration checks; run with pytest in Colab alongside the workflow."""
from pathlib import Path
import numpy as np
import pytest
from astropy.io import fits

from sensor_calibration import FitsPlane, SensorLibrary, build_library, validate_match


def header(kind='LIGHT', exposure=300, filt='Ha'):
    return {'IMAGETYP':kind,'EXPTIME':exposure,'FILTER':filt,'CCD-TEMP':-10.,
            'INSTRUME':'test mono','GAIN':100,'OFFSET':50,'XBINNING':1,'YBINNING':1,
            'NAXIS1':64,'NAXIS2':48}


def write(path, data, metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    hdu=fits.PrimaryHDU(data)
    for k,v in metadata.items():hdu.header[k]=v
    hdu.writeto(path)


def test_unsigned_fits_memmap_applies_bzero_exactly(tmp_path):
    data=np.array([[0,32767,32768,65535]],np.uint16)
    write(tmp_path/'unsigned.fits',data,{})
    with FitsPlane(tmp_path/'unsigned.fits') as plane:
        np.testing.assert_array_equal(plane.read(),data)
        np.testing.assert_array_equal(plane.read(np.s_[:,2:]),data[:,2:])


@pytest.mark.parametrize('key,value',[('GAIN',125),('OFFSET',25),('XBINNING',2),
                                    ('NAXIS1',32),('INSTRUME','other'),('READMODE','other')])
def test_detector_mismatches_are_rejected(key,value):
    a=header();b=header();b[key]=value
    with pytest.raises(ValueError,match='mismatch'):validate_match(a,b)


def test_temperature_and_missing_identity_fail_closed():
    with pytest.raises(ValueError,match='temperature'):
        validate_match(header(),{**header(),'CCD-TEMP':0})
    h=header();h.pop('OFFSET')
    with pytest.raises(ValueError,match='Missing'):validate_match(h,header())


@pytest.fixture
def sensor(tmp_path):
    root=tmp_path/'library';yy,xx=np.mgrid[:48,:64]
    bias=(100+xx*.03+yy*.02).astype('float32')
    current=(3+xx*.001).astype('float32');current[20,31]=220
    flat=(.75+.5*xx/63).astype('float32')
    for i in range(5):
        write(root/f'raw/bias/{i}.fits',bias,header('BIAS',.0001))
        write(root/f'raw/dark/{i}.fits',bias+current,header('DARK',300))
        write(root/f'raw/flat/{i}.fits',bias+20000*flat,header('FLAT',.1))
    manifest=build_library(root,backend='cpu',scratch=tmp_path/'scratch',min_frames=5)
    return SensorLibrary(manifest,cache_root=tmp_path/'cache'),bias,current,flat,tmp_path


def test_calibration_reconstructs_scene_before_binning_and_preserves_negatives(sensor):
    library,bias,current,flat,tmp=sensor
    yy,xx=np.mgrid[:48,:64]
    scene=(-4+xx*.3+yy*.2).astype('float32')
    write(tmp/'light.fits',bias+current+scene*flat,header())
    out,plan=library.apply(tmp/'light.fits',binning=1)
    expected=scene*np.median(flat[::8,::8])
    np.testing.assert_allclose(out,expected,atol=3e-5)
    assert out.min()<0 and plan['method']=='EXACT_DARK_FLAT'
    reduced,_=library.apply(tmp/'light.fits',binning=2)
    np.testing.assert_allclose(reduced,out.reshape(24,2,32,2).mean((1,3)),atol=2e-6)
    assert library.report['hot_pixels']['fraction']>0


def test_missing_dark_never_silently_scales(sensor):
    library,bias,current,flat,tmp=sensor
    with pytest.raises(ValueError,match='No exact 90s dark'):
        library.plan(header(exposure=90))
    explicit=SensorLibrary(library.report,allow_bias_only_exposures=(90,),cache_root=tmp/'other')
    assert explicit.plan(header(exposure=90))['method']=='BIAS_FLAT_NO_MATCHED_DARK'
    with pytest.raises(ValueError,match='No matched flat'):
        explicit.plan(header(filt='OIII'))
    strict=SensorLibrary(library.report,cache_root=tmp/'other')
    assert strict.cache_root != explicit.cache_root


def test_staged_frame_cache_preserves_original_and_matches_native_calibration(sensor):
    library,bias,current,flat,tmp=sensor
    original=tmp/'raw/light.fits'
    write(original,bias+current+12*flat,header())
    before=original.read_bytes();row={'id':'light','path':'light.fits'}
    a,plan=library.frame(tmp,row,binning=4)
    np.testing.assert_allclose(a,12*np.median(flat[::8,::8]),atol=1e-5)
    assert plan['method']=='EXACT_DARK_FLAT'
    b,_=library.frame(tmp,row,binning=2)
    assert b.shape==tuple(n//2 for n in flat.shape)
    del a,b
    library.clear_frames(tmp,[row])
    assert not list(library.cache_root.iterdir())
    assert original.read_bytes()==before


def test_contaminated_dark_is_rejected_even_when_headers_match(sensor):
    library,bias,current,flat,tmp=sensor
    library.darks[300.]=np.asarray(bias+700)
    write(tmp/'faint.fits',bias+6,header())
    with pytest.raises(ValueError,match='incompatible with measured light background'):
        library.apply(tmp/'faint.fits')


def test_stellar_audit_accepts_read_only_calibrated_cache(tmp_path):
    import json
    from photometry import audit_target
    yy,xx=np.mgrid[:256,:256]
    image=np.full((256,256),500.,dtype=np.float32)
    rng=np.random.default_rng(28)
    for y in [30,75,120,165,210]:
        for x in [30,75,120,165,210]:
            sx,sy=np.array([x,y])+rng.uniform(-7,7,2)
            image+=rng.uniform(100,300)*np.exp(-((xx-sx)**2+(yy-sy)**2)/3)
    image+=rng.normal(0,.1,image.shape).astype('float32')
    np.save(tmp_path/'cache.npy',image)
    rows=[{'path':f'night/{i}.fits','id':str(i),'night':'night','object':'test',
           'filter':'Ha','exposure':300.,'image_type':'LIGHT','status':'candidate',
           'shape':[1024,1024],'fwhm_px':5.,'camera':'test','gain':100,'offset':50,
           'bin_x':1,'bin_y':1} for i in range(3)]
    (tmp_path/'quality').mkdir();(tmp_path/'quality/frame_report.json').write_text(json.dumps(rows))
    class Sensor:
        identity='readonly'
        def prefetch(self,*args):pass
        def frame(self,*args,**kwargs):return np.load(tmp_path/'cache.npy',mmap_mode='r'),{}
    audit=audit_target(tmp_path,'test',['night'],rows[0]['path'],calibration=Sensor())
    assert len(audit['scale_factors'])==3
    assert min(r['comparison_stars'] for r in audit['records'])>=20


def test_excluded_darks_cannot_be_used_and_require_independent_evidence(sensor):
    library,bias,current,flat,tmp=sensor
    root=tmp/'library'
    with pytest.raises(ValueError,match='independent'):
        build_library(root,backend='cpu',min_frames=5,exclude_darks_reason='contaminated')
    manifest=build_library(root,backend='cpu',min_frames=5,scratch=tmp/'scratch2',
        exclude_darks_reason='Measured dark exceeds the science background',
        flat_dark_bound={'upper_adu':10.,'exposure_seconds':300.,'evidence':'Synthetic scene bound'})
    assert not manifest['darks'] and len(manifest['rejected'])==5
    safe=SensorLibrary(manifest,allow_bias_only_exposures=(300,),cache_root=tmp/'safe')
    write(tmp/'safe.fits',bias+10*flat,header())
    actual,plan=safe.apply(tmp/'safe.fits',binning=1)
    np.testing.assert_allclose(actual,10*np.median(flat[::8,::8]),atol=1e-5)
    assert plan['method']=='BIAS_FLAT_NO_MATCHED_DARK'


def test_integration_uses_calibrated_pixels_and_remeasured_noise(tmp_path,monkeypatch):
    import json
    import process
    yy,xx=np.mgrid[:128,:128]
    scene=(2*np.exp(-((xx-63)**2+(yy-63)**2)/120)).astype('float32')
    rng=np.random.default_rng(93)
    images={};rows=[];scales={}
    for i,t in enumerate([1.,.7,.85]):
        path=f'night/{i}.fits'
        images[path]=(100+10*t*scene+rng.normal(0,.05,scene.shape)).astype('float32')
        rows.append({'id':str(i),'path':path,'night':'night','object':'test','filter':'Ha',
            'status':'candidate','image_type':'LIGHT','exposure':10,'shape':[512,512],
            'background_adu':-999,'noise_adu':999,'fwhm_px':5})
        scales[path]=1/t
    (tmp_path/'quality').mkdir();(tmp_path/'quality/frame_report.json').write_text(json.dumps(rows))
    class Sensor:
        identity='tested';allow_bias_only_exposures=();report={'identity':'tested'}
        def frame(self,root,row,binning):
            assert binning==4
            return images[row['path']],{'method':'EXACT_DARK_FLAT'}
    monkeypatch.setattr(process,'catalog',lambda a:np.zeros((20,2)))
    monkeypatch.setattr(process,'transform',lambda a,b:(np.eye(3),{'matches':20,'rms_binned_px':0,'scale':1}))
    result=process.process_target(tmp_path,'test',binning=4,backend='cpu',
        calibration=Sensor(),photometric_scales=scales)
    master=fits.getdata(Path(result['output'])/'master_Ha_bin4.fits')
    assert abs(float(master[63,63]-master[10,10])-(scene[63,63]-scene[10,10]))<.02
    rec=result['channels']['Ha']['calibration'][0]
    assert 99<rec['calibrated_background_adu']<101
    assert 0<rec['calibrated_noise_adu']<.1
    assert fits.getheader(Path(result['output'])/'master_Ha_bin4.fits')['CALSTAT']=='CALIBRATED'
