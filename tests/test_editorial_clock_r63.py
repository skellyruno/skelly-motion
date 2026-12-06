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
