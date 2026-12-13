import os
from pathlib import Path
import numpy as np
import pytest
from studio_product_optics import TurnedMetal, glass_rgba, contact_backing, OpticsDirector


def test_metal_view_and_rotor_dependence():
    m=TurnedMetal(256);a=m.render(-.38,.1,0);b=m.render(.35,-.1,0);c=m.render(-.38,.1,35)
    assert a.shape==(256,256,3) and a.dtype==np.uint8
    assert np.mean(abs(a.astype(float)-b))>4
    assert np.mean(abs(a.astype(float)-c))>1
    assert np.array_equal(a,m.render(-.38,.1,0))
    assert (a==255).mean()<.02
    for bad in (float('nan'),2):
        with pytest.raises(ValueError):m.render(bad,0)


def test_glass_transmission_and_camera_response():
    a=glass_rgba(426,280,-.4,.1);b=glass_rgba(426,280,.3,.1)
    assert a.shape==(280,426,4) and a.dtype==np.uint8
    assert a[:,:,3].max()<=46 and a[:,:,3].mean()<10
    assert np.mean(abs(a[:,:,3].astype(float)-b[:,:,3]))>1
    with pytest.raises(ValueError):glass_rgba(100000,100,0,0)


def test_contact_mask():
    a=np.full((280,426,3),180,np.uint8);b,m=contact_backing(a)
    assert np.array_equal(a[m==0],b[m==0]) and np.all(b[m>0]<180)


@pytest.mark.skipif(not all(os.environ.get(k) for k in ('SKELL_REEL_CAPTURE_ROOT','SKELL_REEL_ART','SKELL_HIRES_CAPTURE')),reason='real capture assets and native graphics runtime required')
def test_native_optics_seek_and_restoration():
    d=OpticsDirector(Path(os.environ['SKELL_REEL_CAPTURE_ROOT']),480,270,art=Path(os.environ['SKELL_REEL_ART']),hires=Path(os.environ['SKELL_HIRES_CAPTURE']))
    try:
        s=d.module_mesh;first=s.reel(.5);key=s.view_key;second=s.reel(.8)
        assert key!=s.view_key and np.mean(abs(first.astype(float)-second))>2
        assert all(t.GetTransform() is None for t in s.reel_surfaces)
        assert len(s.caps)==17 and s.glass_actor.GetForceTranslucent()
        s.orbit(.25);again=s.reel(.5)
        assert np.mean(abs(first.astype(float)-again))<.7
        assert all(t.GetTransform() is None for t in s.reel_surfaces)
        # Identical quantized key must not accidentally restore old UV rotation.
        s.reel(.5);assert all(t.GetTransform() is None for t in s.reel_surfaces)
    finally:d.close()
