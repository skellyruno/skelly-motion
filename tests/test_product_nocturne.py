import os
import numpy as np
import pytest
from test_product_foundry import captures
from studio_product_nocturne import NocturneDirector, optical_focus, linear_depth


def test_perspective_depth_and_focus():
    near,far=.1,10.
    assert np.allclose(linear_depth(np.array([0.,1.]),near,far),[near,far])
    z=np.full((48,64),far*(1-near/2)/(far-near),np.float32)
    rgb=np.zeros((48,64,3),np.uint8);rgb[::2]=255;a=np.full(z.shape,255,np.uint8)
    assert np.array_equal(optical_focus(rgb,a,z,near,far,2.),rgb)
    soft=optical_focus(rgb,a,z,near,far,1.)
    assert soft.std()<rgb.std() and soft.shape==rgb.shape
    a[:,:8]=0;rgb[:,:8]=0
    assert not optical_focus(rgb,a,z,near,far,1.)[:,:8].any()
    with pytest.raises(ValueError):linear_depth(np.array([np.nan]),near,far)

@pytest.mark.parametrize('size',[(640,360),(360,640),(512,512)])
def test_all_shots_and_seek(captures,size):
    d=NocturneDirector(captures,*size,events=[(.8,.8),(2.1,1.)])
    try:
        assert len(d.clock)==10 and d.clock[-1][1]==360
        for a,b in d.clock:
            for i in (a,(a+b)//2,b-1):
                frame=d.render(i);assert frame.shape==(size[1],size[0],3) and frame.dtype==np.uint8
                d.render(0);assert np.array_equal(frame,d.render(i))
        for i in (-1,360,True,1.2):
            with pytest.raises(IndexError):d.render(i)
    finally:d.close()

@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires native OpenGL')
def test_native_displays_restore_and_optics(captures):
    d=NocturneDirector(captures,480,270,native=True)
    try:
        stage=d.module_mesh;assert len(stage.displays)==3 and len(stage.reel_textures)==24
        a,b=d.clock[5];i=(a+b)//2;f=d.render(i)
        assert stage.lens is not None and stage.displays[2][0].GetTexture()!=stage.displays[2][1]
        depth=stage.to_numpy(stage.depth_capture.GetOutput().GetPointData().GetScalars())
        assert np.isfinite(depth).all() and (depth<.999).any()
        d.render(d.clock[1][0]+4)
        assert stage.lens is None and stage.displays[2][0].GetTexture()==stage.displays[2][1]
        assert all(g.GetVisibility() for g in stage.groups)
        assert np.mean(np.abs(f.astype(float)-d.render(i)))<.6
        assert [bool(g.GetVisibility()) for g in stage.groups]==[False,False,True,False]
    finally:d.close()
