import os,hashlib
import cv2
import numpy as np
import pytest
from pathlib import Path
import studio_product_faceplates as f


def test_native_registration_and_rejection(tmp_path,monkeypatch):
    base=np.random.default_rng(12).integers(0,256,(842,1260,3),dtype=np.uint8);base=cv2.GaussianBlur(base,(7,7),1.4)
    hi=cv2.resize(base,(1890,1263),interpolation=cv2.INTER_CUBIC);p=tmp_path/'hi.png';cv2.imwrite(str(p),cv2.cvtColor(hi,cv2.COLOR_RGB2BGR));monkeypatch.setattr(f,'HIRES_SHA',hashlib.sha256(p.read_bytes()).hexdigest())
    assert np.array_equal(f.read_faceplates(p,base),hi)
    with pytest.raises(ValueError,match='layout mismatch'):f.read_faceplates(p,255-base)
    p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='digest'):f.read_faceplates(p,base)


def test_crop_keeps_extra_pixels():
    y,x=np.indices((1263,1890));rgb=np.stack((x%256,y%256,x*0),axis=-1).astype(np.uint8)
    assert np.array_equal(f.crop_150(rgb,(0,0,20,20)),rgb[:30,:30])
    assert f.crop_150(rgb,f.MODULES[1]).shape==(993,368,3)
    with pytest.raises(ValueError):f.crop_150(rgb,(-1,0,10,20))

@pytest.mark.skipif(not all(os.environ.get(k) for k in ('SKELL_REEL_CAPTURE_ROOT','SKELL_REEL_ART','SKELL_HIRES_CAPTURE')),reason='requires actual capture assets and OpenGL')
def test_native_faceplate_installation():
    from studio_product_reels import ReelDirector
    d=ReelDirector(Path(os.environ['SKELL_REEL_CAPTURE_ROOT']),480,270,art=Path(os.environ['SKELL_REEL_ART']),hires=Path(os.environ['SKELL_HIRES_CAPTURE']))
    try:
        for j,rect in enumerate(f.MODULES):
            x0,y0,x1,y1=rect;parts=d.module_mesh.groups[j].GetParts();parts.InitTraversal();dims=parts.GetNextProp3D().GetTexture().GetInput().GetDimensions();assert dims[:2]==(round(1.5*(x1-x0)),round(1.5*(y1-y0)))
        for i in (0,170,260,350,670):assert d.render(i).shape==(270,480,3)
        assert d.rgb.shape==(842,1260,3)
    finally:d.close()
