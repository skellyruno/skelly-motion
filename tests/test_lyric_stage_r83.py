import cv2 as cv
import numpy as np
from studio_scene_words import SceneWords
from studio_lyric_stage import compose,reserved_event
from studio_impact_words import choose
from studio_cinematic_captions import words_on_clock
from studio_quality_refine import prefer_retry,DEFECTS


def test_long_emphasized_word_preserves_complete_picture_and_clock():
    f=np.random.default_rng(83).random((180,320,3),dtype=np.float32)*.6
    event=dict(start=4,end=30,text='INTOXICATED',priority=True)
    assert reserved_event(dict(event,priority=False))
    s=SceneWords([event],320,180,'skelly_signature',staging=True)
    assert np.array_equal(s.apply(f,None,None,3,subject_expected=True),f)
    for i in range(4,30):
        # Even if a matte is lost, the full-picture rectangle is protected.
        m=None if i==12 else np.ones(f.shape[:2],np.float32)*.5
        result=s.apply(f,m,None,i,subject_expected=True)
        bg,cover,(x,y,w,h)=compose(f,i-4,26,'skelly_signature')
        assert np.array_equal(result[y:y+h,x:x+w],cv.resize(f,(w,h),interpolation=cv.INTER_AREA))
        assert np.array_equal(result[cover==0],bg[cover==0])
        assert np.any(result!=bg) and np.isfinite(result).all()
    q=s.report();assert q['staged_events']==1 and q['visible_frames']==26 and q['staged_frames']==26
    assert q['minimum_visible_fraction']>=.99 and q['depth_qualified_frames']==0
    assert np.array_equal(s.apply(f,None,None,30,subject_expected=True),f)


def test_short_word_retains_matte_depth_compositing():
    f=np.full((180,320,3),.12,np.float32);m=np.zeros(f.shape[:2],np.float32);m[20:160,125:175]=1
    d=np.full_like(m,.2);d[m>0]=.85
    e=dict(start=0,end=18,text='MASK',priority=True);s=SceneWords([e],320,180,'skelly_signature',staging=True)
    out=s.apply(f,m,d,0,subject_expected=True)
    assert not reserved_event(e) and s.report()['staged_frames']==0 and s.report()['depth_qualified_frames']==1
    assert np.array_equal(out[m==1],f[m==1])
    assert np.array_equal(s.apply(f,None,None,1,subject_expected=True),f)


def test_pair_reservation_prefers_reprise_over_orphan_hook():
    # The leading long hook has its only later occurrence blocked by an
    # explicitly emphasized word. Two slots remain for a real repeat.
    words=[]
    for word,t in [('chase',.5),('the',.7),('nightmare',.9),('chase',4.),('the',4.2),('nightmare',4.4),('Skelly',4.8),('feel',8),('pain',8.2),('feel',12),('pain',12.2)]:
        # nightmare is a brand motif; instead use a non-explicit long word.
        words.append(dict(text='infinity' if word=='nightmare' else word,start=t,end=t+.1))
    events=choose(words_on_clock(words,450),450,eligible=lambda e:not (e['text'].endswith('INFINITY') and 115<=e['start']<=150))
    assert sum(e['text']=='FEEL PAIN' for e in events)==2
    assert any(e['text']=='SKELLY' for e in events)
    assert len(events)<=5


def test_retry_preserves_rendered_motifs_and_lyric_stage_coverage():
    q={k:0 for k in DEFECTS};q.update(frames=60,detail_loss=8)
    a=dict(technical_review=q,codec_review={'needs_review':False},matte_frames=60,original_emblem_frames=0,accent_frames=[],scene_words={'visible_events':2,'visible_frames':30,'visible_motifs':['feel pain'],'staged_frames':30})
    b=dict(a,technical_review=dict(q,detail_loss=1));assert prefer_retry(a,b)
    assert not prefer_retry(a,dict(b,scene_words=dict(a['scene_words'],visible_motifs=['another'])))
    assert not prefer_retry(a,dict(b,scene_words=dict(a['scene_words'],staged_frames=29)))
