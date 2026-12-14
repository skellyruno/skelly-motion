import numpy as np
import pytest
import cv2 as cv
from studio_evolution import Direction, Matte, RenderModels
from studio_adaptive_finish import ShotReview
from studio_quality_refine import DEFECTS, prefer_retry, should_retry
from studio_sequence_semantic import match
from test_evolution_r59 import fixture


def test_adaptive_strength_governs_grade():
    frame=np.random.default_rng(3).integers(25,180,(90,160,3),dtype=np.uint8)
    for mode in ('nocturnal_ritual','skelly_signature','liquid_chrome','liminal_echo'):
        def error(s):
            engine=Direction(dict(mode=mode,strength=s,adaptive_finish=True,subject=False),160,90,180)
            out=engine.frame(frame,None,80)
            return np.abs(out.astype(float)-frame).mean()
        assert error(.2)<error(1.)


def test_relative_grade_review_and_retry_preserves_depth():
    r=ShotReview();frame=np.full((90,160,3),150,np.uint8)
    for _ in range(24):r.observe(frame,None);r.inspect(np.full_like(frame,70),relative=True)
    q=r.report();assert q['source_darkening']==24
    a=dict(technical_review=q,codec_review={'needs_review':False},matte_frames=24,original_emblem_frames=12,behind_emblem_frames=8,relative_depth_frames=24,depth_key_frames=24,accent_frames=[4])
    b=dict(a,technical_review={**q,'source_darkening':0})
    assert should_retry(a) and prefer_retry(a,b)
    for key in ('relative_depth_frames','behind_emblem_frames','depth_key_frames'):
        assert not prefer_retry(a,dict(b,**{key:b[key]-1}))
    c=ShotReview();c.observe(frame,None);c.inspect(np.full_like(frame,(255,0,0)),relative=True)
    assert c.report()['added_clipping']==1


def test_fresh_empty_detection_cannot_reuse_old_matte():
    class Model:
        missing=False
        def probability(self,f):
            h,w=f.shape[:2];p=np.zeros((h,w),np.float32)
            if not self.missing:p[h//4:3*h//4,w//4:3*w//4]=.95
            return p
    model=Model();tracker=Matte(model,[0,0,1,1],focused=True)
    frame=np.full((90,160,3),110,np.uint8)
    assert tracker.update(frame).max()>.5
    tracker.i=2;model.missing=True
    assert tracker.update(frame).max()==0 and tracker.reused==0


def test_export_local_model_pool(monkeypatch):
    import studio_performer,studio_scene_depth
    loads=[]
    def person(**kw):loads.append('person');return object()
    def depth():loads.append('depth');return object()
    monkeypatch.setattr(studio_performer,'Performer',person);monkeypatch.setattr(studio_scene_depth,'RelativeDepth',depth)
    monkeypatch.setenv('SKELLYMOTION_PERFORMER_MODELS','fixture');monkeypatch.setenv('SKELLYMOTION_DEPTH_MODELS','fixture')
    pool=RenderModels();assert loads==[]
    assert pool.performer() is pool.performer() and pool.relative_depth() is pool.relative_depth()
    assert loads==['person','depth']
    assert RenderModels().relative_depth() is not pool.relative_depth()


def test_duplicate_decoded_semantic_windows_not_independent(tmp_path):
    a=fixture(tmp_path);p=a['source']['path'];windows=[('a',p,0,60),('alias',p,0,60)]
    def request(*a,**k):raise AssertionError('Duplicate windows cannot qualify as distinct sources')
    assert match(windows,[(1.,2.,'moon light')],tmp_path,request,samples=3)==[]
