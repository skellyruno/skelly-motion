import os
from pathlib import Path
import numpy as np
import pytest
import cv2
from studio_product_performance import Performance, separate, spring, formation, load_performance_assets, STORY
from studio_product_editorial import probe, audio_hash
from test_product_kinetic import assets, pcm

def test_separation_reconstructs_and_rejects_nonfinite():
    t=np.arange(480000)/16000; x=(.2*np.sin(2*np.pi*440*t)).astype(np.float32);x[80000:80016]+=.8
    h,p=separate(x);np.testing.assert_allclose(h+p,x,atol=1e-7);assert np.std(h)>.10 and np.max(abs(p[79980:80040]))>.3
    h,p=separate(np.zeros_like(x));assert not h.any() and not p.any()
    with pytest.raises(ValueError):separate(np.full(480000,np.nan))

def test_spring_windup_impact_rebound_and_silence():
    p=spring([(20,1.)]);assert p[18]<0 and p[20]==1 and p[27]<0 and not p[:17].any() and not p[37:].any();assert not spring([]).any()

@pytest.mark.parametrize('compact,vertical',[(False,False),(True,False),(True,True)])
def test_formation_continuity(compact,vertical):
    pos=np.stack([formation(i/200,compact,vertical) for i in range(201)]);assert np.max(np.abs(np.diff(pos,axis=0)))<.01;assert np.all((pos>0)&(pos<1));np.testing.assert_allclose(pos[0],pos[-1])

def test_native_image_seek_and_independent_motion(assets,pcm):
    cv2.setNumThreads(1);a=dict(assets);a['displays']=tuple(np.full((280,426,3),i*65,np.uint8) for i in range(4));d=Performance(a,pcm,'preview');assert len(d.clock)==len(STORY) and d.clock[-1][1]==720
    k=(d.clock[1][0]+d.clock[1][1])//2;f=d.frame(k);assert d.pose(k,0)!=d.pose(k,1)
    for a,b in d.clock:assert d.frame((a+b)//2).shape==(540,960,3)
    d.frame(719);np.testing.assert_array_equal(f,d.frame(k))
    with pytest.raises(ValueError):d.frame(720)

def test_verified_output():
    vals=[os.getenv('SKELL_R19_'+k) for k in ('QUICK4','CATALOG','SOURCE','OUTPUT')]
    if not all(vals):pytest.skip('explicit media fixture')
    q,c,s,o=vals;a=load_performance_assets(q,c);assert all(not np.array_equal(a['displays'][i],a['displays'][i+1]) for i in (0,2));v,au=sorted(probe(o),key=lambda x:x['codec_type'],reverse=True);assert v['codec_type']=='video' and int(v['nb_read_frames'])==720 and (v['width'],v['height']) in ((1920,1080),(960,540));assert float(v['duration'])==float(au['duration'])==30;assert audio_hash(o)==audio_hash(s)
