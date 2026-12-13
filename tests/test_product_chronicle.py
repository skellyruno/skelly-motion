import os, shutil, wave
import numpy as np
import pytest
from PIL import Image
from test_product_foundry import captures
from studio_product_chronicle import CAPS, STORY, calibrated_caps, ChronicleDirector, opening_audio


def test_calibrated_knobs_preserve_pixels(captures):
    with Image.open(captures/'approved_studio.png') as im:rgb=np.array(im.convert('RGB'))
    plate,controls,mask=calibrated_caps(rgb)
    assert len(controls)==len(CAPS)==17
    assert np.array_equal(plate[mask==0],rgb[mask==0])
    for (x,y,r),(_,_,_,rr,crop,a) in zip(CAPS,controls):
        assert r==rr and crop.shape==(2*r+1,2*r+1,3)
        assert np.array_equal(crop,rgb[y-r:y+r+1,x-r:x+r+1]) and a[r,r]==255
    with pytest.raises(ValueError):calibrated_caps(rgb[:10])

@pytest.mark.parametrize('size',[(640,360),(360,640)])
def test_full_thirty_second_story_and_seek(captures,size):
    d=ChronicleDirector(captures,*size,events=[(.8,.8),(2.1,1.)])
    try:
        assert len(d.clock)==len(STORY)==18 and d.clock[-1][1]==720
        assert all(b==c for (_,b),(c,_) in zip(d.clock,d.clock[1:]))
        for a,b in d.clock:
            i=(a+b)//2;f=d.render(i);assert f.shape==(size[1],size[0],3)
            d.render(0);assert np.array_equal(f,d.render(i))
        for i in (-1,720,True,1.2):
            with pytest.raises(IndexError):d.render(i)
    finally:d.close()

@pytest.mark.skipif(not shutil.which('ffmpeg'),reason='requires ffmpeg')
def test_opening_audio_and_short_rejection(tmp_path):
    p=tmp_path/'source.wav';sr=16000
    x=np.zeros(sr*31,np.int16)
    for t in np.arange(.5,30,.5):x[int(t*sr):int(t*sr)+320]=(25000*np.hanning(320)*np.sin(np.arange(320)*.8)).astype(np.int16)
    with wave.open(str(p),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(x.tobytes())
    events,gain,peak=opening_audio(p,tmp_path/'out.wav');assert len(events)>40 and gain<=0 and peak>0
    with wave.open(str(p),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(x[:sr].tobytes())
    with pytest.raises(ValueError,match='incomplete'):opening_audio(p,tmp_path/'short.wav')

@pytest.mark.skipif(os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1',reason='requires native OpenGL')
def test_native_shallow_controls_and_seek(captures):
    d=ChronicleDirector(captures,480,270,native=True)
    try:
        assert len(d.controls)==17 and len(d.module_mesh.groups)==4
        a,b=d.clock[6];i=(a+b)//2;f=d.render(i);d.render(0);d.render(d.clock[15][0]+5)
        assert np.mean(np.abs(f.astype(float)-d.render(i)))<.6
        assert d.module_mesh.displays[2][0].GetTexture()==d.module_mesh.displays[2][1]
    finally:d.close()
