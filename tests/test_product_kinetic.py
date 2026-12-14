"""R17 editorial choreography and approved asset fidelity regressions."""
import os
from pathlib import Path
import numpy as np
import pytest
from studio_product_editorial import resolve_font, probe, audio_hash
from studio_product_kinetic import Kinetic, soundtrack_features, load_kinetic_assets, FORMATS, STORY

@pytest.fixture(scope='module')
def assets():
    a={'approved':np.zeros((842,1260,3),np.uint8),'sync':np.zeros((842,1260,3),np.uint8),'slap':np.zeros((842,1260,3),np.uint8)}
    a['sync'][113:768,497:742]=[12,34,56];a['slap'][113:768,497:742]=[65,43,21]
    for k in ('color','dyn','delay','tune'):a[k]=np.full((1263,1890,3),81,np.uint8)
    a['reels']=tuple(np.full((280,426,3),i*9,np.uint8) for i in range(24))
    return a

@pytest.fixture(scope='module')
def pcm():
    t=np.arange(480000)/16000;return (.1*np.sin(2*np.pi*110*t)*(np.sin(2*np.pi*2*t)>0)).astype(np.float32)

def test_missing_font_resolves(tmp_path):
    with pytest.warns(RuntimeWarning,match='font fallback'):
        f=resolve_font(tmp_path/'nonexistent.otf',47,'heavy')
    assert f.getbbox('SKELLIERE')[2]>20

def test_silent_and_invalid_features():
    r,b=soundtrack_features(np.zeros(480000,np.float32));assert r.shape==(720,) and b.shape==(720,4)
    assert not r.any() and not b.any()
    with pytest.raises(ValueError):soundtrack_features(np.ones(480001))
    with pytest.raises(ValueError):soundtrack_features(np.full(480000,np.nan))

def test_measured_features(pcm):
    r,b=soundtrack_features(pcm); assert 0<=r.min()<r.max()<=1 and b.shape==(720,4) and np.isfinite(b).all()
    assert np.all((b>=0)&(b<=1)); assert b[:,0].mean()>0

def test_native_state_crop(assets,pcm):
    d=Kinetic(assets,pcm,'preview');assert np.all(d.details['sync']==[12,34,56]);assert np.all(d.details['slap']==[65,43,21])

def test_clock_seek_and_transitions(assets,pcm):
    d=Kinetic(assets,pcm,'preview');assert d.clock[0][0]==0 and d.clock[-1][1]==720 and len(d.clock)==len(STORY)
    for i,(a,b) in enumerate(d.clock):
        assert b>a
        if i:assert a==d.clock[i-1][1]
        for k in (a,min(a+2,b-1),(a+b)//2,b-1):
            f=d.frame(k); assert f.shape==(540,960,3) and f.dtype==np.uint8
    a=d.clock[5][0]; f=d.frame(a+2);d.frame(719);np.testing.assert_array_equal(f,d.frame(a+2))
    with pytest.raises(ValueError):d.frame(720)

def test_original_motion_order(assets,pcm):
    d=Kinetic(assets,pcm,'preview');a,b=d.clock[6]; first=d.scene(6,0,a);last=d.scene(6,1,b-1);y=round(d.H*.62);x=480
    assert np.all(first[y,x]==0) and np.all(last[y,x]==207)

@pytest.mark.parametrize('fmt',['vertical','square','uhd'])
def test_format_render(assets,pcm,fmt):
    d=Kinetic(assets,pcm,fmt);w,h=FORMATS[fmt];f=d.frame(719);assert f.shape==(h,w,3)
    assert d.W==540 if fmt in ('vertical','square') else d.W==960

def test_complete_verified_movies():
    root=os.getenv('SKELL_R17_OUTPUT_DIR');source=os.getenv('SKELL_R17_SOURCE');q=os.getenv('SKELL_R17_QUICK4');c=os.getenv('SKELL_R17_CATALOG')
    if not all((root,source,q,c)):pytest.skip('explicit real capture and soundtrack fixture required')
    a=load_kinetic_assets(q,c);assert not np.array_equal(a['sync'],a['slap'])
    for fmt,name in [('hd','HD'),('vertical','Vertical'),('square','Square')]:
        p=Path(root)/f'Skelliere-R17-Kinetic-{name}.mp4';s=probe(p);v=next(x for x in s if x['codec_type']=='video');au=next(x for x in s if x['codec_type']=='audio');assert (v['width'],v['height'])==FORMATS[fmt];assert int(v['nb_read_frames'])==720 and float(v['duration'])==float(au['duration'])==30;assert audio_hash(p)==audio_hash(source)
