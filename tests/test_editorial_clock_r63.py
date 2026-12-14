import json,subprocess
from pathlib import Path
import numpy as np
import pytest
from studio_editorial_clock import mix_pcm,cue_priority


def test_actual_pcm_mix_clock(tmp_path):
    def run(args,cancel):subprocess.run(['ffmpeg','-v','error','-nostdin','-y',*args],check=True)
    def probe(path,*args):return json.loads(subprocess.check_output(['ffprobe','-v','error',*args,'-of','json',str(path)]))
    f=['[0:a][1:a]amix=inputs=2:normalize=0,aresample=48000,aformat=channel_layouts=stereo,apad,atrim=end_sample=192000,asetpts=N/SR/TB[aout]']
    args=['-f','lavfi','-i','anullsrc=r=48000:cl=stereo:d=4','-f','lavfi','-i','sine=f=220:r=48000:d=4']
    out=mix_pcm(args,f,tmp_path/'mix.wav',120,run,probe)
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(out),'-f','f32le','-'])
    assert len(raw)==192000*2*4 and np.max(np.abs(np.frombuffer(raw,dtype='<f4')))>0.05
    with pytest.raises(FileExistsError):mix_pcm(args,f,out,120,run,probe)


def test_phrase_priority_does_not_replace_attack():
    assert cue_priority(100,.6,[100])>cue_priority(101,.6,[100])>cue_priority(110,.6,[100])
    assert cue_priority(100,.6,[])==.6


def test_prepass_uses_shared_graph_option(tmp_path,monkeypatch):
    import studio_edit
    monkeypatch.setattr(studio_edit,'ffmpeg_major',lambda:8)
    def run(args,cancel):
        assert '-/filter_complex' in args and '-filter_complex_script' not in args
    def probe(path,*args):
        return {'streams':[dict(codec_name='pcm_f32le',time_base='1/48000',sample_rate='48000',channels=2,duration_ts=38400)]}
    mix_pcm([],['anull[aout]'],tmp_path/'mix.wav',24,run,probe)


def test_sequence_accent_budget(tmp_path,monkeypatch):
    import studio_signature_finish as finish
    from studio_editorial_clock import plan_accents
    p=tmp_path/'mix.wav';p.write_bytes(b'fixture')
    def measure(audio,at,n,cancel):
        return ([dict(time=95/30,strength=.6)] if at==0 else [dict(time=36/30,strength=.95)]),'source audio attacks'
    monkeypatch.setattr(finish,'measure_cues',measure)
    shots=[dict(id='a',at=0,length=120),dict(id='b',at=120,length=120)]
    # 61 frames apart: prefer the stronger measured transient globally.
    plans=plan_accents(p,shots,[])
    assert plans['a'][0]==[] and plans['b'][0]==[36]
