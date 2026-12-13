import hashlib, os
from pathlib import Path
import cv2
import numpy as np
import pytest
from test_product_foundry import captures
import studio_product_artisan as a

@pytest.fixture
def art(tmp_path,monkeypatch):
    # Synthetic alpha fixture for math tests; no synthetic UI is used in the actual film.
    path=tmp_path/'cap.png';im=np.full((256,256,4),180,np.uint8);im[:,:,3]=255
    cv2.line(im,(110,105),(148,151),(0,0,0,0),5);cv2.line(im,(148,105),(110,151),(0,0,0,0),5)
    assert cv2.imwrite(str(path),im);monkeypatch.setattr(a,'ART_SHA',hashlib.sha256(path.read_bytes()).hexdigest());return path


def test_art_digest(art):
    m=a.CapMaterial(art);assert m.render(0).shape==(512,512,3)
    with pytest.raises(ValueError):a.CapMaterial(art,128)
    art.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='digest'):a.CapMaterial(art)


def test_independent_material_and_angle(art):
    m=a.CapMaterial(art,256);base=m.metal();p=m.markings(-90);q=m.markings(90)
    assert np.array_equal(base,m.metal()) and not np.array_equal(p,q)
    assert not np.array_equal(base,m.metal(.14))
    assert np.array_equal(m.compose(base,p)[(p==0)],base[p==0])
    assert np.array_equal(m.render(0),m.render(0))
    for angle in (float('nan'),136,-136):
        with pytest.raises(ValueError):m.markings(angle)
    with pytest.raises(ValueError):m.metal(float('inf'))


def test_capture_mask_locality():
    rgb=np.random.default_rng(11).integers(0,256,(842,1260,3),dtype=np.uint8);out,mask=a.clean_caps(rgb)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask)
    assert n==18 and np.array_equal(out[mask==0],rgb[mask==0])
    for x,y,r in a.CAPS:assert mask[y,x] and not mask[y,x-r-3]


@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires OpenGL')
def test_native_controls_and_seek(captures,art):
    d=a.ArtisanDirector(captures,480,270,art=art,material_size=256)
    try:
        s=d.module_mesh;assert len(s.caps)==17 and len({id(c['texture']) for c in s.caps})==17
        p=(.5,.49);im=s.detail(0,p,.5,(.5,.5),.25,.2,0)
        s.set_angle(0,-70);changed=s.detail(0,p,.5,(.5,.5),.25,.2,0)
        assert np.mean(np.abs(changed.astype(float)-im))>.1
        assert [c['angle'] for c in s.caps if c['index']!=0]==list(a.ANGLES[1:])
        s.set_angle(0,a.ANGLES[0]);again=s.detail(0,p,.5,(.5,.5),.25,.2,0)
        assert np.mean(np.abs(again.astype(float)-im))<.6
        start,end=d.clock[6];i=(start+end)//2;frame=d.render(i);d.render(0);d.render(d.clock[15][0]+5);assert np.mean(np.abs(frame.astype(float)-d.render(i)))<.6
        assert len(s.material_cache)<=192
        with pytest.raises(ValueError):s.set_angle(20,0)
    finally:d.close()
