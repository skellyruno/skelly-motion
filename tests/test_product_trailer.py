import hashlib
import json
import shutil
import subprocess
import numpy as np
import pytest
from PIL import Image
from studio_product_trailer import Trailer, shot_clock, RACK_SHOTS, projection, write_video, load_profile


def fixture(tmp_path):
    p=tmp_path/'capture.png';im=Image.new('RGB',(240,160),(60,100,80));im.save(p);return p


@pytest.mark.parametrize('duration',[15,30,60])
@pytest.mark.parametrize('fps',[24,30,60])
def test_clock(duration,fps):
    clock=shot_clock(RACK_SHOTS,duration,fps)
    assert clock[0][0]==0 and clock[-1][1]==duration*fps
    assert all(a<b for a,b in clock)
    assert all(a[1]==b[0] for a,b in zip(clock,clock[1:]))


@pytest.mark.parametrize('size',[(320,180),(180,320),(256,256)])
def test_render(tmp_path,size):
    p=fixture(tmp_path);t=Trailer(p,*size,15,24,relief=((.5,.5,.04),))
    for a,b in t.clock:
        f=t.render((a+b)//2);assert f.shape==(size[1],size[0],3) and f.dtype==np.uint8
        assert np.array_equal(f,t.render((a+b)//2))
    with pytest.raises(IndexError):t.render(360)


def test_independent_relief_projection():
    p=np.array([[.5,.5,0],[.5,.5,-.04]])
    points=projection(p,960,540,1.5,(.5,.5),2,.3,.1,0,(.5,.5))
    assert np.isfinite(points).all() and np.linalg.norm(points[0]-points[1])>1


def test_profile_integrity(tmp_path):
    p=fixture(tmp_path);q=tmp_path/'profile.json';record={'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    doc={'version':1,'capture':record,'shots':[['hero',1,[.5,.5],.7,0,'PRODUCT','']]}
    q.write_text(json.dumps(doc));path,kwargs=load_profile(tmp_path,q);assert path==p
    Trailer(path,320,180,15,24,**kwargs).render(100)
    for bad in ('../capture.png',str(p.resolve())):
        record['file']=bad;q.write_text(json.dumps(doc))
        with pytest.raises(ValueError):load_profile(tmp_path,q)
    record['file']=p.name;record['sha256']='0'*64;q.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='digest'):load_profile(tmp_path,q)


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),reason='requires FFmpeg and ffprobe')
def test_streamed_video(tmp_path):
    p=fixture(tmp_path);t=Trailer(p,320,180,1,24,shots=(('hero',1,(.5,.5),.7,0,'PRODUCT',''),));target=tmp_path/'test.mp4';write_video(t,target)
    r=subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=nb_read_frames,duration','-of','json',str(target)],text=True)
    data=json.loads(r)['streams'][0];assert int(data['nb_read_frames'])==24 and float(data['duration'])==1
    first=target.read_bytes()
    with pytest.raises(FileExistsError):write_video(t,target)
    assert target.read_bytes()==first
