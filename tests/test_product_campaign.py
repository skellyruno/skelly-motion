import hashlib
import json
import numpy as np
import pytest
from PIL import Image, ImageFont
from studio_product_campaign import CampaignStage, CaptureTrack, geometry, beat_energy


def fixture(tmp_path):
    records=[]
    for i,color in enumerate([(160,40,20),(20,160,40),(40,20,160)]):
        p=tmp_path/f'{i}.png'; Image.new('RGB',(240,120),color).save(p)
        records.append({'time':i,'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'parameter_id':'mix','value':i/2})
    m=tmp_path/'track.json'; m.write_text(json.dumps({'version':1,'captures':records}))
    return tmp_path/'0.png',m,records


def test_capture_clock_and_cache(tmp_path):
    a,m,r=fixture(tmp_path); track=CaptureTrack(a,m.name,3)
    assert track.at(.999).getpixel((10,10))[:3]==(160,40,20)
    assert track.at(1).getpixel((10,10))[:3]==(20,160,40)
    assert track.at(2).getpixel((10,10))[:3]==(40,20,160)
    assert len(track.cache)==2
    assert track.at(0).getpixel((10,10))[:3]==(160,40,20)


@pytest.mark.parametrize('defect',['digest','path','clock','dimension','value'])
def test_bad_manifest_rejected(tmp_path,defect):
    a,m,r=fixture(tmp_path)
    if defect=='digest': r[1]['sha256']='0'*64
    if defect=='path': r[1]['file']='../outside.png'
    if defect=='clock': r[1]['time']=0
    if defect=='dimension':
        p=tmp_path/'1.png';Image.new('RGB',(9,9)).save(p);r[1]['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    if defect=='value': r[1]['value']=1.1
    m.write_text(json.dumps({'version':1,'captures':r}))
    with pytest.raises(ValueError): CaptureTrack(a,m.name,3)


@pytest.mark.parametrize('size',[(640,360),(360,640),(512,512),(3840,2160)])
def test_geometry_and_render(tmp_path,size):
    for aspect in [.4,1.6,4]:
        for t in np.linspace(0,1,20):
            front,back=geometry(*size,aspect,t,(.8,.2),1)
            assert np.isfinite(front).all() and np.isfinite(back).all()
            edges=np.roll(front,-1,axis=0)-front
            assert min(edges[:,0]*np.roll(edges[:,1],-1)-edges[:,1]*np.roll(edges[:,0],-1))>0
        assert (front.min(axis=0)>0).all() and (front.max(axis=0)<size).all()
    if size==(3840,2160): return
    a,m,_=fixture(tmp_path)
    stage=CampaignStage(a,*size,{'start':0,'end':3,'product_capture_manifest':m.name,'product_title':'SKELL PRODUCT','product_tagline':'CAPTURE TEST','product_beats':[.5,1.5]},lambda n,b:ImageFont.load_default(size=n))
    f=stage.render(.6);assert f.size==size
    assert np.array_equal(np.asarray(f),np.asarray(stage.render(.6)))
    assert stage.render(1.4).getpixel((size[0]//2,round(size[1]*.46)))==(20,160,40)
    assert stage.render(2.99).getpixel((size[0]//2,round(size[1]*.46)))==(40,20,160)


def test_beat_is_causal():
    assert beat_energy([1.,2.],.99)==0
    assert beat_energy([1.,2.],1.)==1
    assert 0<beat_energy([1.,2.],1.1)<1
    assert beat_energy([1.,2.],1.6)==0
