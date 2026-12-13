import hashlib
import os
from pathlib import Path
import shutil
import wave
import numpy as np
import pytest
from PIL import Image
import studio_product_assembly as assembly
import studio_product_foundry as foundry
from studio_product_director import checked_export

@pytest.fixture
def captures(tmp_path,monkeypatch):
    paths=['approved_studio.png','echo_sync_readout.png','echo_slapback_readout.png']+[f'motion/tape-motion-{i}.png' for i in range(28)]
    hashes={};base=np.full((842,1260,3),60,np.uint8)
    for j,(x0,y0,x1,y1) in enumerate(assembly.MODULES):base[y0:y1,x0:x1]=[170-j*20,100+j*20,60+j*30]
    for i,name in enumerate(paths):
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);(Image.fromarray(base) if i<3 else Image.new('RGB',(426,280),(100,i*4,55))).save(p);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(assembly,'RACK_CAPTURE_HASHES',hashes)
    art={}
    for i,(k,(name,_)) in enumerate(foundry.ART.items()):
        p=tmp_path/name;Image.new('RGB',(442,432),(80+i*30,140,75)).save(p);art[k]=(name,hashlib.sha256(p.read_bytes()).hexdigest())
    monkeypatch.setattr(foundry,'ART',art);return tmp_path

@pytest.mark.parametrize('size',[(640,360),(360,640),(512,512)])
def test_all_shots_and_seeking(captures,size):
    d=foundry.FoundryDirector(captures,*size,events=[(.8,.8),(1.2,1.)])
    try:
        assert len(d.clock)==12 and d.clock[0][0]==0 and d.clock[-1][1]==360
        assert all(b==c for (_,b),(c,_) in zip(d.clock,d.clock[1:]))
        for a,b in d.clock:
            for i in (a,(a+b)//2,b-1):
                first=d.render(i);assert first.shape==(size[1],size[0],3) and first.dtype==np.uint8
                d.render(0);assert np.array_equal(first,d.render(i))
        for i in (-1,360,1.5,True):
            with pytest.raises(IndexError):d.render(i)
    finally:d.close()

def test_new_art_digest(captures):
    name,_=foundry.ART['wake'];(captures/name).write_bytes(b'invalid')
    with pytest.raises(ValueError,match='digest'):foundry.FoundryDirector(captures,320,180)

@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),reason='requires media tools')
def test_excerpt_and_export(captures,tmp_path):
    p=tmp_path/'source.wav';sr=16000;x=np.zeros(sr*8,np.float32)
    for t in np.arange(.25,7.8,.5):
        i=int(t*sr);x[i:i+320]=.75*np.hanning(320)*np.sin(np.arange(320)*.8)
    with wave.open(str(p),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes((32767*x).astype('<i2').tobytes())
    a=tmp_path/'excerpt.wav';events=foundry.read_excerpt(p,a,0,6)
    assert len(events)>=9
    d=foundry.FoundryDirector(captures,320,180,6,24,events=events)
    try:
        out=checked_export(d,tmp_path/'film.mp4',soundtrack=a);assert out.stat().st_size>1000
        with pytest.raises(FileExistsError):checked_export(d,out,soundtrack=a)
    finally:d.close()
    with pytest.raises(ValueError,match='incomplete'):foundry.read_excerpt(p,tmp_path/'too-long.wav',5,6)

@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires native OpenGL')
def test_native_surround_and_order_independent(captures):
    d=foundry.FoundryDirector(captures,640,360,native=True)
    try:
        stage=d.module_mesh;assert len(stage.groups)==4
        a,b=d.clock[3];frame=(a+b)//2;first=d.render(frame)
        a,b=d.clock[1];orbit=d.render((a+b)//2)
        assert len({tuple(g.GetPosition()) for g in stage.groups})==4
        assert np.mean(np.abs(orbit.astype(float)-first))>1
        assert np.mean(np.abs(first.astype(float)-d.render(frame)))<.5
        assert [bool(g.GetVisibility()) for g in stage.groups]==[True,False,False,False]
    finally:d.close()
    with pytest.raises(RuntimeError,match='closed'):stage.orbit(.5)
