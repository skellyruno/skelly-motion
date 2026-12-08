import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import server
import pytest
import shutil
from test_autoedit_jobs import PID, FAST, run_edit


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_render_context_caption_audio(tmp_path,monkeypatch):
    monkeypatch.setattr(server,'DATA',tmp_path)
    server.jobs.clear()
    p=tmp_path/PID;p.mkdir()
    # Visible, distinctive synthetic header and an audible right-channel-only demo.
    rng=np.random.default_rng(4)
    frame=np.full((360,640,3),40,np.uint8); frame[45:65,90:170]=rng.integers(0,255,(20,80,3),dtype=np.uint8)
    frame[65:305,90:535]=70
    Image.fromarray(frame).save(p/'fixture.png')
    subprocess.run(['ffmpeg','-v','error','-y','-loop','1','-framerate','15','-i',str(p/'fixture.png'),'-f','lavfi','-i','aevalsrc=0|0.07*sin(2*PI*440*t):s=48000:d=8','-t','8','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-c:a','aac',str(p/'source.mp4')],check=True)
    words=[dict(text='Known.',start=.2,end=1,probability=.99),dict(text='Uncertain.',start=6,end=7,probability=.1)]
    server.save_project(p,dict(id=PID,kind='clip_source',title='Test',audio_file='source.mp4',source_file='source.mp4',duration=8.,status='ready',draft_lyrics='',original_words=words,lines=[],settings={},save_state='saved',use_ai=False))
    opts=dict(trim_silence=True,loudness=False,watermark=False,endcard=False,sfx=False,callouts=False,chapter_titles=False,music=False,intro_outro=False,intro_card=False,broll=False,resolution='720p',zoom='medium',zoom_mode='context',context_plan=dict(reference=1,anchor=[90,45,80,20],geometry=[0,0,445,260],protect_intro=2,windows=[[.2,2.5],[3,5.5]]),captions=True,caption_confidence_gate=True)
    result=run_edit(opts)
    assert result['status']=='done',result.get('error')
    out=result['outputs']
    assert out['removed_seconds']==0
    assert out['extras']['context_windows_accepted']==1
    assert out['extras']['caption_cues_withheld']==1
    assert out['cues']==1
    assert "Uncertain" not in out["youtube"]["description"]
    assert "uncertain" not in out["youtube"]["tags"]
    assert 'Known.' in (p/'captions.srt').read_text() and 'Uncertain.' not in (p/'captions.srt').read_text()
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p/'autoedit.mp4'),'-f','null','-'],check=True)
    # Real decoded frames must differ where zoom is active, with identical synthetic base before intro.
    import cv2
    c=cv2.VideoCapture(str(p/'autoedit.mp4'))
    def read(t):
      c.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,f=c.read();assert ok;return f
    a,b=read(2.5),read(4.5);c.release();assert np.abs(a.astype(float)-b.astype(float)).mean()>1
