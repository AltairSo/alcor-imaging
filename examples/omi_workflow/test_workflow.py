import io
import json
import zipfile

import numpy as np
import pytest
from astropy.io import fits

import archive
from quality import star_measurements, refine_field_metrics, inspect_one


def test_shared_colour_stretch_retains_hue_and_equal_luminance():
    from finish import stretch_colour
    luma=np.array([.2126,.7152,.0722],np.float32)
    # Different brightnesses of one emission ratio should keep the same hue.
    colour=np.array([.8,.35,.2],np.float32)
    flux=np.array([.001,.1,1.,10.],np.float32)
    scene=flux[:,None]*colour
    out=stretch_colour(scene,preserve_hue=True)
    excess=out-.012
    np.testing.assert_allclose(excess/excess[:,1,None],
        np.broadcast_to(colour/colour[1],scene.shape),rtol=1e-5)
    # The chromatic and neutral versions have equal displayed luminance.
    neutral=np.repeat((scene@luma)[:,None],3,axis=1)
    reference=stretch_colour(neutral,preserve_hue=True)
    np.testing.assert_allclose(out@luma,reference@luma,rtol=1e-6,atol=1e-7)
    assert np.all(np.diff(out@luma)>0)
    assert np.isfinite(stretch_colour(np.zeros((2,3)),preserve_hue=True)).all()


def test_legacy_colour_stretch_is_unchanged():
    from finish import stretch_colour,tone
    rgb=np.array([[-1,0,.001],[.1,1,10]],np.float32)
    old=.012+.975*np.power(np.clip((tone(rgb,strength=8,shoulder=1.9)-.012)/.975,0,1),1.08)
    np.testing.assert_array_equal(stretch_colour(rgb),old)


def test_stellar_colour_retains_nebula_and_luminance():
    from stellar_colour import transfer_chroma, colour_ratio, LUMA
    yy,xx=np.mgrid[:96,:96]
    cloud=.08+.07*np.exp(-((xx-25)**2+(yy-58)**2)/650)
    star=np.exp(-((xx-61)**2+(yy-39)**2)/10)
    rgb=cloud[...,None]*np.array([1.4,.8,.6])+star[...,None]*np.array([.15,.25,.7])
    mask=star.astype('float32');mask[mask<1e-4]=0
    ratio=np.broadcast_to(colour_ratio([1.5,1, .7],[1,1,1]),rgb.shape)
    out=transfer_chroma(rgb.astype('float32'),mask,ratio)
    np.testing.assert_allclose(out@LUMA,rgb@LUMA,atol=2e-7)
    np.testing.assert_allclose(out[mask==0],rgb[mask==0],atol=2e-7)
    assert out[39,61,2]<rgb[39,61,2] and out[39,61,0]>rgb[39,61,0]
    assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1


def test_stellar_colour_rejects_nonpositive_flux_and_invalid_strength():
    from stellar_colour import colour_ratio,transfer_chroma
    with pytest.raises(ValueError):colour_ratio([1,-1,2],[1,1,1])
    with pytest.raises(ValueError):colour_ratio([1,np.nan,2],[1,1,1])
    with pytest.raises(ValueError):transfer_chroma(None,None,None,strength=1.1)


def test_same_star_photometry_recovers_cloud_attenuation_with_outliers():
    from photometry import relative_throughput
    rng=np.random.default_rng(81)
    transmission=np.array([.3,.5,.8,1,1,1,1,1.])
    stars=np.geomspace(100,4000,80)
    flux=transmission[:,None]*stars*rng.normal(1,.01,(8,80))
    flux[0,:8]*=4  # variable/contaminated measurements must not dominate
    flux[2,10:20]=np.nan
    level,count,scatter=relative_throughput(flux)
    np.testing.assert_allclose(level,transmission,atol=.02)
    assert min(count)>=60 and max(scatter)<.04


def test_apertures_remove_sky_offset_and_preserve_attenuation():
    from photometry import aperture_fluxes
    yy,xx=np.mgrid[:80,:80]
    signal=300*np.exp(-((xx-38.3)**2+(yy-41.7)**2)/2)
    clear=aperture_fluxes(500+signal,[[38.3,41.7]])
    cloudy=aperture_fluxes(900+.45*signal,[[38.3,41.7]])
    np.testing.assert_allclose(cloudy/clear,.45,atol=1e-5)
    assert np.isnan(aperture_fluxes(500+20*signal,[[38.3,41.7]])[0])


def test_field_overlap_accepts_meridian_flip_but_measures_lost_field():
    from photometry import field_overlap
    assert field_overlap(np.eye(3),(100,200))==1
    flip=np.array([[-1,0,199],[0,-1,99],[0,0,1.]])
    assert field_overlap(flip,(100,200))==1
    shifted=np.array([[1,0,100],[0,1,0],[0,0,1.]])
    assert abs(field_overlap(shifted,(100,200))-.5)<.02


def test_normalized_integration_recovers_scene_and_limits_selected_nights(tmp_path,monkeypatch):
    import process
    cache=tmp_path/'quality/cache';cache.mkdir(parents=True)
    yy,xx=np.mgrid[:128,:128]
    scene=(.2+2*np.exp(-((xx-62)**2+(yy-60)**2)/350)).astype('float32')
    rows=[];scales={}
    for i,transmission in enumerate([1.,.7,.8]):
        key=str(i);path=f'chosen/{key}.fits'
        np.save(cache/(key+'.npy'),100+10*transmission*scene)
        rows.append({'id':key,'path':path,'object':'test','night':'chosen','filter':'Ha',
                     'status':'candidate','image_type':'LIGHT','exposure':10,'noise_adu':2,
                     'background_adu':100,'shape':[512,512],'fwhm_px':5})
        scales[path]=1/transmission
    rows.append({**rows[0],'id':'unwanted','path':'other/missing.fits','night':'other'})
    (tmp_path/'quality/frame_report.json').write_text(json.dumps(rows))
    monkeypatch.setattr(process,'catalog',lambda a:np.zeros((20,2)))
    monkeypatch.setattr(process,'transform',lambda a,b:(np.eye(3),{'matches':20,'rms_binned_px':0.,'scale':1.}))
    result=process.process_target(tmp_path,'test',nights=['chosen'],binning=4,backend='cpu',
                                  reference_path='chosen/0.fits',photometric_scales=scales)
    master=fits.getdata(result['output']+'/master_Ha_bin4.fits')
    np.testing.assert_allclose(master[2:-2,2:-2],scene[2:-2,2:-2],atol=3e-6)
    channel=result['channels']['Ha']
    assert channel['frames']==3 and channel['seconds']==30
    assert set(channel['by_night'])=={'chosen'}
    np.testing.assert_allclose(np.array(channel['weights'])/channel['weights'][0],[1,.49,.64])


def test_reference_override_can_anchor_inspected_field():
    from process import choose_reference
    wrong={'path':'wrong-field-ha.fits','filter':'Ha','fwhm_px':2.0}
    correct={'path':'correct-field-oiii.fits','filter':'OIII','fwhm_px':3.0}
    assert choose_reference([wrong,correct],correct['path']) is correct
    assert choose_reference([wrong,correct]) is wrong


def test_reference_override_cannot_bypass_frame_selection():
    from process import choose_reference
    selected=[{'path':'accepted.fits','filter':'Ha','fwhm_px':3.0}]
    with pytest.raises(ValueError,match='selected light frame'):
        choose_reference(selected,'rejected.fits')


def test_cloudy_audit_anchor_is_replaced_without_reaccepting_it():
    from photometry import select_integration_reference
    records=[{'path':'cloudy','filter':'OIII','status':'excluded','overlap':1.,
              'relative_transparency':.55,'rms_binned_px':0.,'reason':'Cloud attenuation'},
             {'path':'clear','filter':'OIII','status':'accepted','overlap':.999,
              'relative_transparency':1.,'rms_binned_px':.15},
             {'path':'barely_usable','filter':'OIII','status':'accepted','overlap':1.,
              'relative_transparency':.66,'rms_binned_px':.05},
             {'path':'wrong_field','filter':'OIII','status':'excluded','overlap':.2,
              'relative_transparency':1.,'rms_binned_px':.01}]
    audit={'reference':'cloudy','records':records,'minimum_overlap':.8,
           'scale_factors':{'clear':1.,'barely_usable':1/.66}}
    before=json.dumps(audit,sort_keys=True)
    selection=select_integration_reference(audit)
    assert selection['path']=='clear' and selection['changed']
    assert selection['audit_reference']=='cloudy' and 'Cloud' in selection['reason']
    assert json.dumps(audit,sort_keys=True)==before


def test_accepted_explicit_anchor_remains_and_empty_selection_fails():
    from photometry import select_integration_reference
    row={'path':'anchor','filter':'Ha','status':'accepted','overlap':1.,'rms_binned_px':0.}
    audit={'reference':'anchor','records':[row],'minimum_overlap':.8,'scale_factors':{'anchor':1.}}
    assert select_integration_reference(audit)=={'path':'anchor','audit_reference':'anchor',
        'changed':False,'reason':'The inspected reference passed the stellar audit.'}
    audit['scale_factors']={}
    with pytest.raises(ValueError,match='No audited'):
        select_integration_reference(audit)


@pytest.mark.parametrize('name',['../outside.fits','/absolute.fits','a/../../x','a\\..\\x'])
def test_unsafe_paths(name):
    with pytest.raises(ValueError):archive.safe_relative(name)


def test_download_query_preserves_shared_key():
    u=archive.download_url('https://www.dropbox.com/scl/fo/example?rlkey=private&dl=0')
    assert 'rlkey=private' in u and 'dl=1' in u
    with pytest.raises(ValueError):archive.download_url('https://dropbox.com.evil.example/a')


class Response:
    def __init__(self,payload,content_type='application/binary'):
        self.payload=payload
        self.headers={'Content-Length':str(len(payload)),'Content-Type':content_type}
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def raise_for_status(self):pass
    def iter_content(self,n):yield self.payload


def payload():
    b=io.BytesIO();fits.PrimaryHDU(np.arange(256,dtype='uint16').reshape(16,16)).writeto(b)
    return b.getvalue()


def test_archive_resume_and_missing_receipt(tmp_path,monkeypatch):
    item={'path':'night/target/a.fits','url':'https://www.dropbox.com/scl/fi/example?dl=0'}
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(payload()))
    a=archive.import_one(item,tmp_path,retries=1)
    assert a['status']=='downloaded' and a['fits_error'] is None
    assert archive.import_one(item,tmp_path,retries=1)['status']=='verified_existing'
    receipt=tmp_path/'receipts/night/target/a.fits.json';receipt.unlink()
    assert archive.import_one(item,tmp_path,retries=1)['sha256']==a['sha256']
    assert json.loads(receipt.read_text())['bytes']==len(payload())


def test_bad_sources_archived_but_html_rejected(tmp_path,monkeypatch):
    item={'path':'night/broken.fits','url':'https://www.dropbox.com/scl/fi/example'}
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(b'broken-source'))
    r=archive.import_one(item,tmp_path,retries=1)
    assert r['status']=='downloaded' and r['fits_error']
    assert (tmp_path/'raw/night/broken.fits').read_bytes()==b'broken-source'
    item['path']='night/login.fits'
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(b'<html>login</html>','text/html'))
    assert archive.import_one(item,tmp_path,retries=1)['status']=='failed'
    assert not (tmp_path/'raw/night/login.fits').exists()


def test_conflicting_original_never_overwritten(tmp_path,monkeypatch):
    p=tmp_path/'raw/night/a.fits';p.parent.mkdir(parents=True);p.write_bytes(b'original')
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(payload()))
    r=archive.import_one({'path':'night/a.fits','url':'https://www.dropbox.com/a'},tmp_path,retries=1)
    assert r['status']=='failed' and p.read_bytes()==b'original'


def test_zip_traversal(tmp_path,monkeypatch):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:z.writestr('../escape.fits',payload())
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(b.getvalue()))
    with pytest.raises(ValueError):
        archive.import_folder_link('https://www.dropbox.com/folder',tmp_path/'drive','night',tmp_path/'stage')
    assert not (tmp_path/'escape.fits').exists()


def test_trails_are_measured_and_hot_pixels_excluded():
    rng=np.random.default_rng(12);yy,xx=np.mgrid[:1024,:1024]
    def field(sx,sy):
        a=rng.normal(500,4,(1024,1024)).astype('float32')
        for y in range(60,1000,85):
            for x in range(60,1000,85):
                a+=800*np.exp(-0.5*((xx-x)**2/sx**2+(yy-y)**2/sy**2))
        for y,x in rng.integers(0,1024,(120,2)):a[y,x]+=18000
        return a
    good,_=star_measurements(field(2.5,2.5))
    bad,_=star_measurements(field(11,2))
    assert good['sample_stars']>30 and good['axis_ratio']>0.8 and good['fwhm_px']>4
    assert bad['sample_stars']>30 and bad['axis_ratio']<0.4 and bad['trail_fraction']>0.8


def test_full_field_catches_trails_with_sparse_native_samples():
    yy,xx=np.mgrid[:512,:512];rng=np.random.default_rng(9)
    a=rng.normal(500,1,(512,512)).astype('float32')
    for y in range(25,500,50):
        for x in range(25,500,50):a+=80*np.exp(-.5*((xx-x)**2/7**2+(yy-y)**2/1.1**2))
    r=refine_field_metrics({'status':'review','reasons':[]},a)
    assert r['field_stars']>30 and r['status']=='reject'


def test_broad_sensor_step_flagged_even_with_round_stars():
    yy,xx=np.mgrid[:512,:512];rng=np.random.default_rng(19)
    a=rng.normal(500,1,(512,512)).astype('float32')
    for y in range(25,500,50):
        for x in range(25,500,50):a+=80*np.exp(-.5*((xx-x)**2+(yy-y)**2)/1.4**2)
    r=refine_field_metrics({'status':'candidate','reasons':[],'row_jump_adu':100,'noise_adu':5},a)
    assert r['status']=='review' and 'abrupt full-width row discontinuity' in r['reasons']


def test_metadata_only_sync_file_is_not_a_failed_exposure(tmp_path):
    root=tmp_path/'archive';(root/'raw').mkdir(parents=True)
    path=root/'raw/sync.fits';fits.PrimaryHDU().writeto(path)
    r=inspect_one(path,root)
    assert r['status']=='non_image' and r['night']=='root'


def test_repeated_folder_import_refreshes_updated_night(tmp_path,monkeypatch):
    def zipped(names):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:
            for name in names:z.writestr(name,payload())
        return b.getvalue()
    incoming=iter([zipped(['a.fits']),zipped(['a.fits','b.fits'])])
    monkeypatch.setattr(archive.requests,'get',lambda *a,**k:Response(next(incoming)))
    url='https://www.dropbox.com/folder'
    archive.import_folder_link(url,tmp_path/'drive','night',tmp_path/'stage',keep_staging=True)
    records=archive.import_folder_link(url,tmp_path/'drive','night',tmp_path/'stage')
    assert len(records)==2 and (tmp_path/'drive/raw/night/b.fits').exists()
    assert not list((tmp_path/'stage').glob('*.zip'))


def test_finishing_curve_preserves_order_without_hard_highlight_clipping():
    from finish import tone
    x=np.logspace(-6,6,1000)
    y=tone(x)
    assert np.all(np.diff(y)>0) and y.min()>.011 and y.max()<1


def test_gamut_compression_preserves_chroma_direction():
    from finish import compress_gamut
    rgb=np.array([[1.4,.3,-.2],[.1,.2,.3]],dtype=np.float32)
    gray=np.array([.4,.2],dtype=np.float32)
    out=compress_gamut(rgb,gray)
    assert out.min()>=.01199 and out.max()<=.99001
    np.testing.assert_allclose(out[1],rgb[1],atol=1e-7)
    before=rgb[0]-gray[0];after=out[0]-gray[0]
    np.testing.assert_allclose(after/np.linalg.norm(after),before/np.linalg.norm(before),atol=1e-6)


def test_common_crop_excludes_missing_coverage():
    from finish import common_crop
    a=np.ones((120,160),np.float32);a[:10]=np.nan;a[:,:12]=np.nan
    crop=common_crop([a,np.ones_like(a)])
    y0,y1,x0,x1=crop
    assert np.isfinite(a[y0:y1,x0:x1]).all()


@pytest.mark.parametrize('overrides',[None,{'saturation':1.3,'strength':7}])
def test_mixed_filters_do_not_change_individual_palette_exports(tmp_path,overrides):
    from finish import render
    import tifffile
    yy,xx=np.mgrid[:64,:80]
    channels=['SII','Ha','OIII','R','G','B']
    rng=np.random.default_rng(42)
    for i,c in enumerate(channels):
        a=(.05+(.3+.07*i)*np.exp(-((xx-30-i)**2+(yy-32)**2)/500)
           +rng.normal(0,.002,xx.shape)).astype('float32')
        fits.PrimaryHDU(a).writeto(tmp_path/f'master_{c}_bin4.fits')
    def run(chosen,label):
        report={'target':'test','binning':4,'output':str(tmp_path),
                'channels':{c:{'status':'integrated'} for c in chosen}}
        p={'channels':chosen,'crop_bin4':[8,56,8,72],
           'backgrounds':{c:0 for c in chosen},'slopes':{c:[0,0] for c in chosen},
           'scales':{c:1 for c in chosen},'rgb_gains':{c:1 for c in 'RGB'}}
        return render(report,parameters=p,settings=overrides,output_name=label)
    mixed=run(channels,'mixed')
    run(channels[:3],'narrowband');run(channels[3:],'broadband')
    for palette,group in [('SHO','narrowband'),('HOO','narrowband'),
                          ('HOO_Amber_Blue','narrowband'),('RGB','broadband')]:
        np.testing.assert_array_equal(tifffile.imread(tmp_path/'mixed'/f'{palette}_16bit.tif'),
                                      tifffile.imread(tmp_path/group/f'{palette}_16bit.tif'))
    if overrides:
        for s in mixed['palette_settings'].values():
            assert s['saturation']==overrides['saturation'] and s['strength']==overrides['strength']
