import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image
from studio_product_director import Director, SHOTS, beat_clock, signed_light, soundtrack_beats, checked_export
from studio_product_trailer import shot_clock


@pytest.mark.parametrize('duration,fps',[(15,24),(30,30),(60,60),(15,60)])
def test_clock_exact(duration,fps):
    beats=[i*.5 for i in range(duration*2)]
    clock=beat_clock(SHOTS,duration,fps,beats)
    assert clock[0][0]==0 and clock[-1][1]==duration*fps
    assert all(b>a for a,b in clock)
    assert all(a[1]==b[0] for a,b in zip(clock,clock[1:]))
    assert all((b/(fps/2)).is_integer() for _,b in clock)


@pytest.mark.parametrize('beats',[[.1,.1],[1,.1],[-1],[15],[math.nan],[True]])
def test_bad_beat_track(beats):
    with pytest.raises(ValueError):beat_clock(SHOTS,15,24,beats)


def capture(tmp_path):
    p=tmp_path/'image.png';yy,xx=np.mgrid[:240,:360];img=np.dstack((xx%255,yy%255,(xx+yy)%255)).astype(np.uint8);Image.fromarray(img).save(p);return p


@pytest.mark.parametrize('size',[(640,360),(360,640),(512,512)])
def test_render_all_shots(tmp_path,size):
    r=Director(capture(tmp_path),*size,15,24,beats=[i*.5 for i in range(30)],relief=[(.5,.5,.05)])
    for a,b in r.clock:
        for f in (a,(a+b)//2,b-1):
            frame=r.render(f);assert frame.shape==(size[1],size[0],3) and frame.dtype==np.uint8
            assert np.array_equal(frame,r.render(f))
    with pytest.raises(IndexError):r.render(360)
    assert len(r._lights)<=48 and len(r._graphics)<=100


def test_light_bounded():
    a=signed_light((21,32),(.7,.2));b=signed_light((21,32),(.7,.2),True)
    assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1.45+1e-6
    assert not np.array_equal(a,b)


def test_audio_detection_and_silent_gate(tmp_path):
    if not shutil.which('ffmpeg'):pytest.skip('ffmpeg unavailable')
    rate=11025;n=rate*8
    for mode in ('click','silence'):
        signal=np.zeros(n,np.float32)
        if mode=='click':
            for i in range(16):
                at=round(i*rate*.5);signal[at:at+128]=np.sin(np.arange(128)*.8)*np.exp(-np.arange(128)/40)*.8
        path=tmp_path/(mode+'.wav')
        with wave.open(str(path),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes((signal*32767).astype('<i2').tobytes())
        beats,e=soundtrack_beats(path,15)
        assert 7.99<=e['coverage']<=8.01
        if mode=='click':assert e['confidence']>=.5 and len(beats)>10 and max(beats)<8 and abs(e['bpm']-120)<3
        else:assert not beats


def test_checked_export_and_no_clobber(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):pytest.skip('media tools unavailable')
    shots=[('macro',1,(.5,.5),1.,.1,'TEST',''),('hero',1,(.5,.5),.7,-.1,'REVEAL','')]
    r=Director(capture(tmp_path),320,180,1,24,shots=shots)
    dest=tmp_path/'export.mp4';checked_export(r,dest)
    assert dest.stat().st_size>1000
    before=dest.read_bytes()
    with pytest.raises(FileExistsError):checked_export(r,dest)
    assert dest.read_bytes()==before
    assert not list(tmp_path.glob('.product-*'))


def test_invalid_title(tmp_path):
    with pytest.raises(ValueError):Director(capture(tmp_path),320,180,1,24,shots=[('type',1,(.5,.5),1.,0.,'A|B|C','')])


def test_native_mesh_opt_in(tmp_path):
    import os
    if os.environ.get('SKELL_PRODUCT_MESH_TEST')!='1':pytest.skip('opt-in native OpenGL proof requires a verified graphics runtime')
    pytest.importorskip('vtk')
    shots=[('macro',1,(.5,.5),2.0,-.35,'MESH','')]
    r=Director(capture(tmp_path),320,180,1,24,shots=shots,relief=[(.5,.5,.05)],mesh_macros=True)
    try:
        a=r.render(1);b=r.render(18);assert a.shape==b.shape==(180,320,3)
        assert a.std()>10 and b.std()>10 and np.mean(np.abs(a.astype(np.float32)-b))>1
        assert np.max(np.abs(a.astype(np.int16)-r.render(1).astype(np.int16)))<=1
        assert r.mesh.capabilities()['driver']!='unknown'
    finally:r.close();r.close()
    with pytest.raises(RuntimeError,match='closed'):r.mesh.render((.5,.5),2.,-.2,0.,0.,(.5,.5),0.)
