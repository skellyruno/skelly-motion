import numpy as np
import pytest
import cv2
from studio_product_choreo import rhythm_lanes,motion_pose,rigid_sprite,composite,Choreo,STORY
from test_product_kinetic import assets,pcm


def test_silence_has_no_attacks():
    lanes,attacks=rhythm_lanes(np.zeros(480000,np.float32))
    assert not lanes.any() and not any(attacks)
    with pytest.raises(ValueError):rhythm_lanes(np.zeros(12))


def test_frequency_specific_attacks():
    x=np.zeros(480000,np.float32);t=np.arange(1600)/16000
    for start,f in [(1,90),(3,900),(5,5000)]:x[start*16000:start*16000+1600]=np.sin(2*np.pi*f*t)*np.hanning(len(t))
    lanes,attacks=rhythm_lanes(x)
    for i,start in enumerate([1,3,5]):assert any(abs(k-24*start)<=3 for k,_ in attacks[i])
    assert np.isfinite(lanes).all() and lanes.min()>=0 and lanes.max()<=1


def test_motion_is_audio_driven_and_independent():
    l=np.zeros((720,3),np.float32);l[10]=[1,.5,.2];l[9,0]=.7
    still=motion_pose(0,0,l);p=motion_pose(10,0,l);q=motion_pose(10,1,l)
    assert p[1]<still[1]-20 and p[3]>1 and p!=q and p[2]*q[2]<0
    assert motion_pose(10,0,l)==p


def test_rigid_sprite_preserves_aspect_and_original():
    im=np.full((100,50,3),[12,34,56],np.uint8);img,m=rigid_sprite(im,100,100,0)
    assert np.count_nonzero(m==255)==5000
    assert np.all(img[m==255]==[12,34,56]);assert np.all(im==[12,34,56])
    _,r=rigid_sprite(im,100,100,15);assert abs(np.sum(r)/255-5000)<100
    f=np.zeros((120,120,3),np.uint8);composite(f,img,m,3,3);assert np.any(f==56)


def test_director_seek_and_audio_sensitivity(assets,pcm):
    cv2.setNumThreads(1);d=Choreo(assets,pcm,'preview');assert len(d.clock)==len(STORY) and d.clock[0][0]==0 and d.clock[-1][1]==720
    for a,b in d.clock:
        assert a<b
        for k in (a,(a+b)//2,b-1):assert d.frame(k).shape==(540,960,3)
    a,b=d.clock[1];k=(a+b)//2;d.lanes[k]=[1,.7,.4];f=d.scene(1,.6,k);d.lanes[k]=0;g=d.scene(1,.6,k);assert np.mean(np.abs(f.astype(float)-g))>1
    d.frame(719);np.testing.assert_array_equal(g,d.scene(1,.6,k))
    with pytest.raises(ValueError):d.frame(720)

@pytest.mark.parametrize('fmt',['vertical','square'])
def test_compact_composition(assets,pcm,fmt):
    d=Choreo(assets,pcm,fmt)
    for a,b in d.clock:assert d.frame((a+b)//2).shape==(d.h,d.w,3)
