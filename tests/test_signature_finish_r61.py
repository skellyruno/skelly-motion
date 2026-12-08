import hashlib
from pathlib import Path
import cv2 as cv
import numpy as np
import pytest
from studio_signature_finish import select_accents,envelope,refined_alpha,restore,place_emblem,emblem_side,load_original


def test_sparse_cues_and_clock():
    cues=[{'time':i/30,'strength':.9 if i==150 else .7} for i in range(30,600,10)]
    peaks=select_accents(cues,600)
    assert 150 in peaks and len(peaks)<=5 and all(b-a>=72 for a,b in zip(peaks,peaks[1:]))
    assert all(36<=p<576 for p in peaks)
    assert envelope(150,peaks)==1 and envelope(150,[])==0
    assert envelope(138,[150])==0
    assert select_accents([{'time':3,'strength':float('nan')}],120)==[]


def test_matte_refines_only_supported_area():
    frame=np.zeros((96,160,3),np.uint8);frame[:,80:]=180
    p=np.zeros((48,80),np.float32);p[10:38,30:50]=1
    a=refined_alpha(p,frame)
    assert a.shape==frame.shape[:2] and a.min()>=0 and a.max()<=1
    assert a[0,0]==0 and a[48,80]==1
    assert not refined_alpha(np.zeros_like(p),frame).any()


def test_occlusion_and_stable_side():
    f=np.zeros((100,200,3),np.float32);m=np.zeros(f.shape[:2],np.float32);m[:50,:70]=1
    assert emblem_side(f,m)=='right'
    alpha=np.ones((220,220),np.float32)
    assert not place_emblem(f.copy(),alpha,(0,1,0),1,'left',m).any()
    assert place_emblem(f.copy(),alpha,(0,1,0),1,'right',m).max()==1


def test_low_light_restore_preserves_edges_and_bright_frames():
    rng=np.random.default_rng(6);f=np.full((100,160,3),20,np.uint8);f[:,80:]=60
    noisy=np.clip(f.astype(np.int16)+rng.integers(-8,9,f.shape),0,255).astype(np.uint8)
    out=restore(noisy)
    assert out[:,:60].std()<noisy[:,:60].std()
    assert float(out[:,100:].mean()-out[:,:60].mean())>35
    bright=np.full_like(f,200);assert np.array_equal(restore(bright),bright)


def test_refuses_replacement(tmp_path):
    p=tmp_path/'fake.png';p.write_bytes(b'wrong artwork')
    with pytest.raises(ValueError,match='refusing replacement'):load_original(p)
