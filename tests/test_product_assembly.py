import hashlib
import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
import studio_product_assembly as assembly
from studio_product_director import checked_export


@pytest.mark.parametrize('size',[(960,540),(540,960),(1080,1080),(1920,1080)])
def test_assembly_geometry(size):
    w,h=size
    for contract in (False,True):
        for phase in np.linspace(0,1,21):
            for j in range(4):
                q,b,z=assembly.panel_geometry(w,h,1260/842,j,float(phase),h>w,contract)
                assert np.isfinite(q).all() and np.isfinite(b).all() and np.isfinite(z)
                edge=np.roll(q,-1,axis=0)-q
                assert np.min(edge[:,0]*np.roll(edge[:,1],-1)-edge[:,1]*np.roll(edge[:,0],-1))>0
                assert q.min()>=0 and q[:,0].max()<w and q[:,1].max()<h


@pytest.fixture
def captures(tmp_path,monkeypatch):
    paths=['approved_studio.png','echo_sync_readout.png','echo_slapback_readout.png']+[f'motion/tape-motion-{i}.png' for i in range(28)]
    digests={}
    base=np.zeros((842,1260,3),np.uint8);base[:]=(35,44,50)
    for j,(x0,y0,x1,y1) in enumerate(assembly.MODULES):base[y0:y1,x0:x1]=[170-j*20,100+j*20,60+j*30]
    for i,name in enumerate(paths):
        p=tmp_path/name;p.parent.mkdir(exist_ok=True)
        im=Image.fromarray(base) if i<3 else Image.new('RGB',(426,280),(100,i*4,55))
        im.save(p);digests[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(assembly,'RACK_CAPTURE_HASHES',digests)
    return tmp_path


@pytest.mark.parametrize('size',[(640,360),(360,640)])
def test_story_capture_identity_and_determinism(captures,size):
    t=assembly.AssemblyDirector(captures,*size,duration=15,fps=24)
    try:
        assert t.clock[0][0]==0 and t.clock[-1][1]==360
        assert all(b==c for (_,b),(c,_) in zip(t.clock,t.clock[1:]))
        for j,rect in enumerate(assembly.MODULES):
            x0,y0,x1,y1=rect;assert np.array_equal(t.modules[j],t.rgb[y0:y1,x0:x1])
        for a,b in t.clock:
            f=t.render((a+b)//2);assert f.shape==(size[1],size[0],3)
            assert f.dtype==np.uint8 and np.array_equal(f,t.render((a+b)//2))
        with pytest.raises(IndexError):t.render(360)
    finally:t.close()


def test_tamper_rejected(captures):
    (captures/'approved_studio.png').write_bytes(b'bad')
    with pytest.raises(ValueError,match='digest'):assembly.AssemblyDirector(captures,640,360)


def test_exact_export(captures,tmp_path):
    t=assembly.AssemblyDirector(captures,320,180,duration=3,fps=12)
    try:
        p=checked_export(t,tmp_path/'proof.mp4');assert p.stat().st_size>1000
        with pytest.raises(FileExistsError):checked_export(t,p)
    finally:t.close()


@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires a verified native OpenGL context')
def test_native_independent_modules(captures):
    t=assembly.AssemblyDirector(captures,640,360,mesh_macros=True)
    try:
        stage=t.module_mesh;assert len(stage.groups)==4
        a=stage.render_assembly(.2);b=stage.render_assembly(.8)
        assert a.shape==(360,640,3) and np.mean(np.abs(a.astype(float)-b))>1
        assert len({tuple(g.GetPosition()) for g in stage.groups})==4
        assert np.mean(np.abs(b.astype(float)-stage.render_assembly(.8)))<.5
        detail=stage.render_detail(1,(.38,.30),.5,(.31,.40),.31,.44)
        assert detail.shape==(360,640,3)
        assert [bool(g.GetVisibility()) for g in stage.groups]==[False,True,False,False]
        assert np.mean(np.abs(b.astype(float)-stage.render_assembly(.8)))<.5
        assert all(g.GetVisibility() for g in stage.groups)
    finally:t.close()
    with pytest.raises(RuntimeError,match='closed'):stage.render_assembly(.2)
