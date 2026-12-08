import numpy as np
import cv2 as cv
from studio_optical_budget import illuminate
from studio_shared_direction import SharedEffects,emblem_ink
from studio_scene_staging import Stage
from studio_adaptive_finish import ShotReview
from studio_quality_refine import prefer_retry
from test_film_arc_r78 import controls
from studio_film_arc import chapters


def test_optical_budget_preserves_shadow_and_confirmed_subject():
    f=np.full((90,160,3),.04,np.float32);f[:,::2]+=.03
    target=np.full_like(f,.8);alpha=np.ones(f.shape[:2],np.float32);alpha[10:60,55:105]=0
    out,limited=illuminate(f,target,alpha)
    assert limited and np.array_equal(out[alpha==0],f[alpha==0])
    assert np.max(out-f-(.012+.30*f))<1e-6
    assert np.min(out[:,1::2]-out[:,::2])<0
    assert np.isfinite(out).all()


def test_shared_missing_subject_blocks_background_effects_and_reentry_is_bounded():
    f=np.random.default_rng(79).random((90,160,3),dtype=np.float32)*.24
    a=np.zeros(f.shape[:2],np.float32);a[10:80,50:105]=1
    e=SharedEffects('all_fusion',160,90,79);e.subject_expected=True;e.choreography.cues={0:0,13:1}
    c=np.ones(7,np.float32);ink=emblem_ink('green')
    for i in range(13):e.apply(f.copy(),a.copy(),None,c,i,.95,1.,ink)
    old={k:e.counts[k] for k in ('apparition','glass','atmosphere')}
    _,missing,_=e.apply(f.copy(),np.zeros_like(a),None,c,13,.95,1.,ink)
    assert e.subject_gain==0 and e.stage.matte_gain==0 and e.unqualified_subject_frames==1
    assert all(e.counts[k]==n for k,n in old.items()) and not e.history and not missing.any()
    e.apply(f.copy(),a.copy(),None,c,14,.95,1.,ink)
    assert abs(e.subject_gain-.18)<1e-6 and abs(e.stage.matte_gain-.18)<1e-6
    for i in range(15,21):e.apply(f.copy(),a.copy(),None,c,i,.95,1.,ink)
    assert e.subject_gain==1 and e.stage.matte_gain==1


def test_chapter_staging_missing_matte_disables_primary_optical_light():
    f=np.full((90,160,3),.08,np.float32);c=controls();a=np.zeros(f.shape[:2],np.float32);ink=emblem_ink('green')
    s=Stage('liminal_echo',160,90);s.story=chapters(c);s.story_at=100;s.subject_expected=True
    out,mask,_=s.apply(f,a,None,c[100],0,.95,1.,ink)
    assert s.matte_gain==0 and s.light_limited_frames==0 and not mask.any() and s.environment_frames==1
    assert np.isfinite(out).all()


def test_review_records_local_ticks_and_retry_cannot_add_matte_discontinuities():
    f=np.full((90,160,3),60,np.uint8);a=np.zeros(f.shape[:2],np.float32);a[10:70,10:50]=1;b=np.roll(a,80,axis=1)
    r=ShotReview();r.observe(f,a,subject_expected=True);r.observe(f,b,subject_expected=True);r.observe(f,None,subject_expected=True);r.observe(f,b,subject_expected=True)
    q=r.report();assert q['matte_discontinuity_ticks']==[1] and q['unqualified_matte_ranges']==[[1,3]] and q['unqualified_matte_frames']==2
    from studio_quality_refine import DEFECTS
    base={k:0 for k in DEFECTS};base.update(frames=24,detail_loss=8,matte_discontinuities=0)
    original=dict(technical_review=base,codec_review={'needs_review':False},matte_frames=24,original_emblem_frames=0,accent_frames=[],subject_evidence={'spatial_discontinuities':0})
    improved=dict(original,technical_review=dict(base,detail_loss=2));assert prefer_retry(original,improved)
    assert not prefer_retry(original,dict(improved,technical_review=dict(improved['technical_review'],matte_discontinuities=1)))
    assert not prefer_retry(original,dict(improved,subject_evidence={'spatial_discontinuities':1}))
