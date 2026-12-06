import subprocess
import cv2 as cv
import numpy as np
from studio_finish_edges import refine,review_points,thumbnail,codec_review


def test_trimap_preserves_core_and_outside():
    f=np.zeros((90,160,3),np.uint8);f[:,60:100]=210
    a=np.zeros(f.shape[:2],np.float32);a[:,62:98]=1;a[:,59:62]=.5;a[:,98:101]=.5
    out,used=refine(f,a)
    assert used and np.all(out[a==0]==0) and np.all(out[a==1]==1)
    assert np.mean(out[:,60:62])>np.mean(out[:,59:60])
    empty=np.zeros_like(a);out,used=refine(f,empty);assert not used and not out.any()


def test_real_codec_review(tmp_path):
    path=tmp_path/'picture.mp4';n=24
    f=np.zeros((90,160,3),np.uint8);f[:,20:90]=(10,180,220)
    subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','160x90','-r','30','-i','pipe:0','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)],input=f.tobytes()*n,check=True)
    expected={i:thumbnail(f) for i in review_points(n)}
    r=codec_review(path,expected);assert len(r['samples'])==3 and not r['needs_review']
    wrong={i:np.full_like(v,255) for i,v in expected.items()};assert codec_review(path,wrong)['needs_review']
