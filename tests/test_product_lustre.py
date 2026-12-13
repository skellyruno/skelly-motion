import os
import numpy as np
import pytest
from test_product_foundry import captures
from studio_product_lustre import LUSTRE_CAPS, capture_grade, raised_surface, LustreDirector
from studio_product_assembly import MODULES


def test_grade():
    x=np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None],(1,256,3)).copy();y=capture_grade(x)
    assert np.all(y>=x) and np.all(np.diff(y.astype(int),axis=1)>=0)
    assert np.array_equal(y[:,[0,255]],x[:,[0,255]])
    assert np.max(y.astype(int)-x)<=6
    with pytest.raises(ValueError):capture_grade(x.astype(float))


def test_geometry_locality():
    count=0
    for rect in MODULES:
        x0,y0,x1,y1=rect;x,y,z=raised_surface(rect);assert np.isfinite(z).all()
        assert np.all(z[[0,-1],:]==0) and np.all(z[:,[0,-1]]==0)
        union=np.zeros_like(z,dtype=bool)
        for cx,cy,r in LUSTRE_CAPS:
            if not(x0<cx<x1 and y0<cy<y1):continue
            count+=1;rho=np.hypot(x-cx,y-cy)/r;union|=rho<=1.105
            assert r*.14<z[np.unravel_index(np.argmin(rho),rho.shape)]<=r*.15+.001
        assert np.all(z[~union]==0)
    assert count==17
    with pytest.raises(ValueError):raised_surface((-1,0,10,10))


@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires native OpenGL')
def test_native_source_colour_and_state(captures):
    d=LustreDirector(captures,480,270,native=True)
    try:
        s=d.module_mesh
        assert len(s.groups)==4 and all(not t.GetUseSRGBColorSpace() for t in s.textures)
        s.detail(1,(.48,.45),.5,(.5,.5),.85,0,0)
        img=s.composite(.5);x0,y0,x1,y1=MODULES[1];h=s.sizes[1][1];x,y=650,220
        s.renderer.SetWorldPoint((x-(x0+x1)/2)*h/(y1-y0),((y0+y1)/2-y)*h/(y1-y0),0,1);s.renderer.WorldToDisplay();a,b,_=s.renderer.GetDisplayPoint();a,b=int(a),int(270-b)
        expected=capture_grade(d.rgb)[y,x];actual=img[b-1:b+2,a-1:a+2].mean(axis=(0,1))
        assert np.max(np.abs(actual-expected))<5
        a,b=d.clock[4];i=(a+b)//2;f=d.render(i);d.render(0);d.render(d.clock[15][0]+5);assert np.mean(np.abs(f.astype(float)-d.render(i)))<.6
        assert s.displays[2][0].GetTexture()==s.displays[2][1]
    finally:d.close()
