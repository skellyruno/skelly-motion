import numpy as np
import cv2 as cv
from studio_scene_staging import Stage,KEYS
from studio_evolution import Direction
from studio_shared_direction import SharedEffects,emblem_ink


def fixture():
    rng=np.random.default_rng(77);f=rng.random((90,160,3),dtype=np.float32)*.22
    a=np.zeros((90,160),np.float32);a[12:80,60:100]=1
    d=np.full_like(a,.2);d[a>0]=.85
    return f,a,d


def test_seven_stage_grammars_and_consistent_matte_depth_mapping():
    f,a,d=fixture();outputs=[];scales=[]
    for mode in (*KEYS,'all_fusion'):
        s=Stage(mode,160,90)
        for i in range(15):out,mask,depth=s.apply(f,a,d,[.7,.8,.2,.1,.6,0,0],i,.95,1.,emblem_ink('green'))
        assert out.shape==f.shape and np.isfinite(out).all() and 0<=out.min()<=out.max()<=1
        assert 0<mask.sum()<=a.sum()+2 and depth[mask>.95].min()>.70
        assert s.visibility_lifts==15 and s.frames==15
        outputs.append(out);scales.append(s.scale_sum/s.frames)
    assert min(np.abs(outputs[i]-outputs[j]).mean() for i in range(7) for j in range(i))>.005
    assert scales[0]>.95 and scales[4]<.80


def test_fusion_pose_moves_smoothly_and_preserves_cut_boundary():
    f,a,d=fixture();s=Stage('all_fusion',160,90)
    s.apply(f,a,d,[0,0,0,0,.1,0,0],0,1.,1.,emblem_ink('green'),ordinal=1)
    old=s.pose.copy();s.apply(f,a,d,[1,1,0,0,.8,0,0],1,1.,1.,emblem_ink('green'),ordinal=3)
    assert np.max(np.abs(old-s.pose))<.12
    s.apply(f,a,d,[1,1,0,0,.8,0,0],2,1.,1.,emblem_ink('green'),ordinal=3,cut=True)
    assert s.pose[1]>.60


def test_shared_interior_shot_does_not_retrigger_titles_or_fade():
    f=np.full((90,160,3),65,np.uint8);a=np.zeros(f.shape[:2],np.float32);a[15:78,60:100]=1
    config=dict(mode='skelly_signature',heading='SKELLY AFTER DARK',shared_sync=True,adaptive_finish=True,subject=True)
    inner=Direction(config,160,90,24,opening_allowed=False,closing_allowed=False)
    end=Direction(config,160,90,24,opening_allowed=False,closing_allowed=True)
    for i in range(24):x=inner.frame(f,a,i);y=end.frame(f,a,i)
    assert not inner.graphic_positions and x.mean()>y.mean()+8


def test_source_derived_ghost_history_bounded_and_cleared():
    f,a,d=fixture();e=SharedEffects('liminal_echo',160,90,77)
    for i in range(20):out,mask,depth=e.apply(f,a,d,np.ones(7),i,1.,1.,emblem_ink('green'))
    assert e.counts['apparition']>0 and len(e.history)==13 and e.history[0][0].shape==(90,160,3)
    e.apply(f,a,d,np.zeros(7),20,1.,1.,emblem_ink('green'),cut=True)
    assert len(e.history)==1
