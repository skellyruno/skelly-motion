import shutil, subprocess
from types import SimpleNamespace
import numpy as np
import pytest
from studio_product_shot_update import check_clock,update_shots,digest


def test_clock_rejection():
    assert check_clock([[0,2],[2,6]],6)==((0,2),(2,6))
    for c in ([[0,2],[3,6]],[[0,6],[6,6]],[[True,6]],[]):
        with pytest.raises(ValueError):check_clock(c,6)

@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),reason='requires media tools')
def test_replace_only_selected_and_preserve_audio(tmp_path):
    base=tmp_path/'base.mp4';out=tmp_path/'out.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=black:size=64x64:rate=24:duration=0.5','-f','lavfi','-i','sine=frequency=220:duration=0.5','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',str(base)],check=True)
    calls=[]
    def frame(i):calls.append(i);return np.full((64,64,3),200,np.uint8)
    d=SimpleNamespace(w=64,h=64,fps=24,edges=[6,12],clock=[(0,6),(6,12)],render=frame)
    assert update_shots(d,base,out,base_sha=digest(base),base_clock=d.clock,shots=[1])==6
    assert calls==list(range(6,12))
    def audio(p):return subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-c:a','copy','-f','adts','-'])
    assert audio(base)==audio(out)
    with pytest.raises(FileExistsError):update_shots(d,base,out,base_sha=digest(base),base_clock=d.clock,shots=[1])
    with pytest.raises(ValueError,match='digest'):update_shots(d,base,tmp_path/'bad.mp4',base_sha='wrong',base_clock=d.clock,shots=[1])
