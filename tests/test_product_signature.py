import math
import os
from pathlib import Path
import numpy as np
import pytest
from studio_product_signature import transients, edit_clock, STORY, SignatureDirector, soundtrack_excerpt
from studio_product_trailer import shot_clock


def test_transients_silence_and_impulses():
    x=np.zeros(16000*4,np.float32)
    assert transients(x)==[]
    for t in (.5,1.,1.5,2.,2.5,3.):
        i=int(t*16000);x[i:i+320]=np.hanning(320)*np.sin(np.arange(320)*.8)
    events=transients(x)
    assert all(any(abs(t-u)<.05 for u,_ in events) for t in (.5,1.,1.5,2.,2.5,3.))
    assert all(b-a>=.12-1e-9 for (a,_),(b,_) in zip(events,events[1:]))


@pytest.mark.parametrize('duration,fps',[(15,24),(30,30),(60,60)])
def test_clock_contiguous_and_bounded(duration,fps):
    base=shot_clock(STORY,duration,fps)
    assert edit_clock(STORY,duration,fps,[])==base
    events=[(b/fps+.08,.9) for _,b in base[:-1]]
    c=edit_clock(STORY,duration,fps,events)
    assert c[0][0]==0 and c[-1][1]==duration*fps
    assert all(b==a2 and b>a for (a,b),(a2,_) in zip(c,c[1:]))
    assert all(abs(b-e)<=round(.27*fps) for (_,b),(_,e) in zip(c,base))
    assert all(abs(b/fps-t)<=.5/fps for (_,b),(t,_) in zip(c,events))


@pytest.mark.parametrize('events',[[(float('nan'),1)],[(0,1.1)],[(16,1)]])
def test_reject_invalid_onset(events):
    with pytest.raises(ValueError):edit_clock(STORY,15,24,events)


def test_invalid_pcm():
    with pytest.raises(ValueError):transients(np.array([float('nan')]))


def test_excerpt_coverage(tmp_path):
    import wave
    source=tmp_path/'short.wav'
    with wave.open(str(source),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(bytes(16000*2))
    with pytest.raises(ValueError,match='incomplete'):soundtrack_excerpt(source,tmp_path/'excerpt.wav',0,2)


@pytest.mark.skipif(not os.environ.get('SKELL_PRODUCT_CAPTURE_ROOT'),reason='requires real reviewed capture pack')
def test_actual_capture_and_native_seek():
    root=Path(os.environ['SKELL_PRODUCT_CAPTURE_ROOT'])
    stage=SignatureDirector(root,480,270,mesh_macros=os.environ.get('SKELL_PRODUCT_MESH_TEST')=='1')
    try:
        a=stage.render(12).copy();assert a.shape==(270,480,3)
        stage.render(stage.clock[3][0]+5);stage.render(stage.clock[-1][0]+5)
        b=stage.render(12)
        assert np.mean(np.abs(a.astype(float)-b.astype(float)))<.5
        with pytest.raises(IndexError):stage.render(-1)
    finally:stage.close()
