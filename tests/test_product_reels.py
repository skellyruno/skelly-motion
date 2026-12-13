from collections import Counter
import os
import math
from pathlib import Path
import cv2
import numpy as np
import pytest
import studio_product_reels as r


def fixture_frame(angles):
    y,x=np.indices((280,426));im=np.full((280,426,3),25,np.uint8)
    for (cx,cy,rx,ry),angle in zip(r.REELS,angles):
        xx,yy=(x-cx)/rx,(y-cy)/ry;rad=np.hypot(xx,yy);a=np.arctan2(yy,xx)-math.radians(angle)
        hole=(np.abs((a+np.pi/3)%(2*np.pi/3)-np.pi/3)<.4)&(rad>.35)&(rad<.84)
        im[(rad<=1)&~hole]=180
    return im


def test_unwrap_two_reels():
    expected=np.array([(32+i*5,-29+i*6) for i in range(24)])
    got=r.measured_phase([fixture_frame(a) for a in expected]);assert np.max(abs(got-expected))<.6
    with pytest.raises(ValueError,match='ambiguous'):r.measured_phase([np.zeros((280,426,3),np.uint8)]*2)
    with pytest.raises(ValueError):r.measured_phase([fixture_frame((0,0))])


def test_manifold_real_holes():
    for holes,chi in [(True,-4),(False,2)]:
        p,f=r.wheel_mesh(holes);edges=Counter(tuple(sorted((a,b))) for face in f for a,b in zip(face,face[1:]+face[:1]));assert set(edges.values())=={2}
        assert len(p)-len(edges)+len(f)==chi
        assert np.isfinite(p).all()
    with pytest.raises(ValueError):r.wheel_mesh(n=5)


def test_backing_preserves_casing_and_materials():
    im=fixture_frame((0,0));out,mask=r.clean_window(im);assert np.array_equal(out[mask==0],im[mask==0]);assert out[134,107].mean()<40
    for kind in ('flange','bearing','hub','tape'):
        tex=r.reel_material(kind);assert tex.shape==(512,512,3) and tex.dtype==np.uint8 and tex.std()>1
    assert r.reel_material('flange').mean()>r.reel_material('tape').mean()*3


@pytest.mark.skipif(not os.environ.get('SKELL_REEL_CAPTURE_ROOT') or not os.environ.get('SKELL_REEL_ART'),reason='requires hash-pinned real capture pack and native OpenGL')
def test_actual_reel_stage_and_seek():
    d=r.ReelDirector(Path(os.environ['SKELL_REEL_CAPTURE_ROOT']),480,270,art=Path(os.environ['SKELL_REEL_ART']))
    try:
        s=d.module_mesh;assert len(s.spools)==2 and len(s.caps)==17
        first=s.reel(.25);angles=[a.GetOrientation()[2] for a in s.spools];s.reel(.8);assert angles!=[a.GetOrientation()[2] for a in s.spools]
        s.orbit(.4);again=s.reel(.25);assert np.mean(abs(first.astype(float)-again))<.6
        assert s.phases.shape==(24,2) and np.all(np.diff(s.phases,axis=0)>0)
        assert abs(s.phases[-1,0]-s.phases[0,0]-104.62)<.3
        assert abs(s.phases[-1,1]-s.phases[0,1]-142.10)<.3
        with pytest.raises(ValueError):s.set_reel_phase(float('nan'))
    finally:d.close()
