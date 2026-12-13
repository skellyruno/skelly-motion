"""R16 capture fidelity, shot clock and deterministic motion checks."""
import hashlib
from zipfile import ZipFile
from pathlib import Path
import os
import numpy as np
import cv2
import pytest
from studio_product_editorial import Editorial, crop, fit_shape, read_checked, load_assets, STORY, export, audio_hash, probe

@pytest.fixture(scope='module')
def assets():
    # Synthetic fixtures validate compositing behavior; real capture QA is separate.
    rng=np.random.default_rng(16)
    a={'approved':rng.integers(0,256,(842,1260,3),dtype=np.uint8)}
    for k in ('color','dyn','delay','tune'):a[k]=rng.integers(0,256,(1263,1890,3),dtype=np.uint8)
    a['reels']=tuple(np.full((280,426,3),i*9,np.uint8) for i in range(24))
    return a

def test_uniform_scaling():
    im=np.zeros((280,426,3),np.uint8)
    w,h=fit_shape(im,960,540)
    assert w<=960 and h<=540
    assert abs(w/h-426/280)<.005

def test_crop_native_pixels(assets):
    im=assets['delay']; c=crop(im,(500,200,700,400))
    assert c.shape==(300,300,3)
    np.testing.assert_array_equal(c,im[300:600,750:1050]); assert not np.shares_memory(c,im)
    with pytest.raises(ValueError): crop(im,(0,0,1261,842))

def test_reject_changed_capture(tmp_path):
    path=tmp_path/'bad.zip'
    ok,b=cv2.imencode('.png',np.zeros((10,10,3),np.uint8));assert ok
    with ZipFile(path,'w') as z:z.writestr('a.png',b.tobytes())
    with ZipFile(path) as z:
        with pytest.raises(ValueError,match='unreviewed'):read_checked(z,'a.png','0'*64)
        assert read_checked(z,'a.png',hashlib.sha256(b.tobytes()).hexdigest()).shape==(10,10,3)

def test_timeline_and_seek(assets):
    d=Editorial(assets,events=[(1.5,.8),(4.1,.9)],width=960,height=540)
    assert len(d.clock)==len(STORY) and d.clock[0][0]==0 and d.clock[-1][1]==720
    assert all(a<b for a,b in d.clock)
    assert all(d.clock[i][1]==d.clock[i+1][0] for i in range(len(d.clock)-1))
    f=d.frame(312);d.frame(701);np.testing.assert_array_equal(f,d.frame(312))
    for a,b in d.clock:
        for k in (a,(a+b)//2,b-1):assert d.frame(k).shape==(540,960,3)
    with pytest.raises(ValueError):d.frame(720)

def test_reels_are_original_capture_sequence(assets):
    d=Editorial(assets,width=960,height=540);a,b=d.clock[6]
    f1=d.frame(a);f2=d.frame(b-1)
    # The centered interior is direct source pixels, not synthetic rendering.
    assert np.all(f1[270,646]==0) and np.all(f2[270,646]==207)

def test_no_overwrite(tmp_path):
    p=tmp_path/'existing.mp4';p.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):export(None,p,p)
    assert p.read_bytes()==b'preserve'

def test_reviewed_capture_export():
    q=os.getenv('SKELL_R16_QUICK4'); c=os.getenv('SKELL_R16_CATALOG'); out=os.getenv('SKELL_R16_OUTPUT'); src=os.getenv('SKELL_R16_SOURCE')
    if not all((q,c,out,src)):pytest.skip('explicit real-media fixture required')
    a=load_assets(q,c);d=Editorial(a,width=1920,height=1080)
    assert d.frame(340).shape==(1080,1920,3)
    streams=probe(out);v=next(x for x in streams if x['codec_type']=='video');au=next(x for x in streams if x['codec_type']=='audio')
    assert (v['width'],v['height'],int(v['nb_read_frames']))==(1920,1080,720)
    assert float(v['duration'])==float(au['duration'])==30
    assert audio_hash(out)==audio_hash(src)
