"""Product stage geometry, genuine pixel sampling and opt-in frame writer."""
import numpy as np
from PIL import Image, ImageFont
from studio_product_motion import ProductStage, corners, project, write_frames


def test_product_camera_convex_and_safe_reveal():
    for w,h in [(640,360),(360,640),(1920,1080),(3840,2160)]:
        for aspect in [.4,1.6,4]:
            for t in np.linspace(0,1,20):
                p=corners(w,h,aspect,t,(.8,.2))
                assert np.isfinite(p).all()
                edges=np.roll(p,-1,axis=0)-p
                cross=edges[:,0]*np.roll(edges[:,1],-1)-edges[:,1]*np.roll(edges[:,0],-1)
                assert min(cross)>0
            assert (p.min(axis=0)>0).all()
            assert (p.max(axis=0)<[w,h]).all()


def test_product_camera_pixels_and_determinism():
    source=Image.new('RGBA',(120,80),(200,70,30,255))
    p=np.array([[20,30],[140,30],[140,110],[20,110]])
    image=project(source,(160,140),p)
    assert image.getpixel((70,70))==(200,70,30,255)
    assert image.getpixel((1,1))[3]==0
    stage=ProductStage(source,640,360)
    assert np.array_equal(np.asarray(stage.render(.5)),np.asarray(stage.render(.5)))


def test_product_frame_writer_opt_in_and_legacy(tmp_path):
    asset=tmp_path/'source.png'
    Image.new('RGB',(120,80),(200,70,30)).save(asset)
    scene={'start':0,'end':.2,'frames':5,'focus_point':[.8,.2]}
    font=lambda *args: ImageFont.load_default()
    for name in ['legacy','perspective']:
        spec=dict(scene)
        if name=='perspective':
            spec['product_camera']=name
        folder=tmp_path/name
        assert write_frames(spec,320,180,asset,folder,24,font)==24
        frames=sorted(folder.glob('*.jpg'))
        assert len(frames)==5
        for frame in frames:
            with Image.open(frame) as image:
                image.load()
                assert image.size==(320,180)
    assert (tmp_path/'legacy'/'00001.jpg').read_bytes()!=(tmp_path/'perspective'/'00001.jpg').read_bytes()


def test_campaign_writer_preserves_clock_and_legacy(tmp_path):
    import pytest
    asset=tmp_path/'source.png'
    Image.new('RGB',(120,80),(200,70,30)).save(asset)
    spec={'start':0,'end':.25,'frames':6,'product_camera':'campaign','focus_point':[.5,.5]}
    font=lambda *args: ImageFont.load_default()
    folder=tmp_path/'campaign'
    assert write_frames(spec,320,180,asset,folder,24,font)==24
    assert [p.name for p in sorted(folder.glob('*.jpg'))]==[f'{i:05d}.jpg' for i in range(1,7)]
    for frame in folder.glob('*.jpg'):
        with Image.open(frame) as im:
            im.load()
            assert im.size==(320,180)
    with pytest.raises(ValueError,match='frame count'):
        write_frames(dict(spec,frames=25),320,180,asset,tmp_path/'invalid',24,font)
