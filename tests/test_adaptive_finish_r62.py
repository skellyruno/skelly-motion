import numpy as np
from studio_adaptive_finish import ShotReview,depth_light,mask_agreement


def test_cut_and_mask_discontinuity():
    f=np.full((90,160,3),60,np.uint8);a=np.zeros(f.shape[:2],np.float32);a[20:70,10:50]=1
    b=np.roll(a,90,axis=1);r=ShotReview();r.observe(f,a);x=r.observe(f,b)
    assert x['uncertain'] and x['budget']<=.28 and mask_agreement(a,b)==0
    assert r.observe(np.full_like(f,220),a)['cut']
    assert r.report()['matte_discontinuities']==1


def test_review_flags_output_damage():
    rng=np.random.default_rng(2);f=rng.integers(30,180,(90,160,3),dtype=np.uint8);r=ShotReview()
    r.observe(f,None);r.inspect(np.zeros_like(f));r.observe(f,None);r.inspect(np.full_like(f,255))
    out=r.report();assert out['unexpected_black']==1 and out['added_clipping']==1 and out['needs_review']


def test_depth_fails_closed_and_protects_matte():
    d=np.tile(np.linspace(0,1,20,dtype=np.float32),(10,1));a=np.zeros_like(d);a[:,0:4]=1
    x=depth_light(d,a);assert x[:,0:4].max()==0 and x[:,5].mean()>x[:,-1].mean()
    assert depth_light(np.ones_like(d),a) is None
    d[0,0]=np.nan;assert depth_light(d,a) is None


def test_clean_static_review():
    f=np.tile(np.arange(160,dtype=np.uint8),(90,1));f=np.repeat(f[:,:,None],3,axis=2);r=ShotReview()
    for _ in range(4):r.observe(f,None);r.inspect(f)
    assert not r.report()['needs_review'] and r.budget==1
