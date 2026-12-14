import numpy as np
import cv2 as cv
from studio_mv_edge_matte import refine_alpha,refine_edge
from studio_music_shot_clock import improve_boundaries
from studio_scene_polish import graphic_visibility,graphic_plate


def test_alpha_only_matches_full_projection():
    for h,w in ((90,160),(720,1280),(1080,1920)):
        f=np.full((h,w,3),25,np.uint8);f[:,w//4:3*w//4]=(200,170,120)
        a=np.zeros((h,w),np.float32);a[:,w//4:3*w//4]=1
        a[:,w//4-2:w//4+2]=.5;a[:,3*w//4-2:3*w//4+2]=.5
        radius=max(1,min(4,round(h/360)))
        _,expected,metrics=refine_edge(f,a,radius)
        actual,report=refine_alpha(f,a,radius)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
        assert report==metrics


def test_joint_boundaries_reduce_lyric_splits_without_extra_shots():
    cuts=[0,90,180,270];lyrics=[dict(start=80,end=105),dict(start=170,end=205)]
    got=improve_boundaries(cuts,{105,205},lyrics,90)
    assert len(got)==len(cuts) and got[0]==0 and got[-1]==270
    assert all(24<=b-a<=180 for a,b in zip(got,got[1:]))
    assert not any(l['start']<f<l['end'] for f in got[1:-1] for l in lyrics)
    assert improve_boundaries(cuts,[],[],90)==cuts
    assert improve_boundaries(cuts,[],[dict(start=0,end=270)],90)==cuts


def test_graphic_subject_protection_fades_and_recovers():
    plate=graphic_plate(640,360,'SKELLY AFTER DARK','SIGNATURE',(.1,.86,.27));h,w=plate.shape[:2];p=(20,240)
    m=np.zeros((360,640),np.float32)
    assert graphic_visibility(plate,p,m)==1
    m[240:240+h,20:20+w]=1
    assert graphic_visibility(plate,p,m)==0
    m[:]=0
    assert graphic_visibility(plate,p,m,0)==.16
    assert graphic_visibility(plate,p,m,.96)==1


def test_exposure_consensus_never_adds_unobserved_foreground():
    from studio_narrative_finish import exposure_consensus
    a=np.zeros((90,160),np.float32);a[20:70,60:100]=.95;a[20:70,55:60]=.42
    b=a.copy();b[20:70,55:60]=.95;b[20:30,115:120]=.95
    out,used=exposure_consensus(a,b)
    assert used and out[40,57]>a[40,57] and np.array_equal(out[a==0],a[a==0]) and np.array_equal(out[a>.78],a[a>.78])
    out,used=exposure_consensus(a,np.roll(b,60,1));assert not used and np.array_equal(out,a)


def test_continuity_pareto_does_not_hide_tradeoffs():
    from studio_take_continuity import continuity_shortlist
    def row(i,l,c):return dict(id=i,quality=.8,black_ranges=[],still_ranges=[],boundary_continuity=[dict(side='before',shot=7,shared_references=['look'],luma_delta=l,chroma_delta=c)])
    takes=[row(1,.03,.04),row(2,.11,.15),row(3,.02,.13)]
    appearance={'status':'sampled','takes':[dict(id=i,scene_boundaries=[dict(side='before',shot=7,shared_references=['look'],median=v,minimum=v-.1)]) for i,v in [(1,.8),(2,.5),(3,.9)]]}
    assert continuity_shortlist(takes,appearance)['ids']==[1,3]
    assert continuity_shortlist(takes,{'status':'not_configured'})['ids']==[1]
    appearance['takes'].pop();assert continuity_shortlist(takes,appearance)['ids']==[1,2,3]


def test_short_shot_title_keeps_one_placement():
    from studio_evolution import Direction
    engine=Direction(dict(mode='skelly_signature',heading='SKELLY AFTER DARK',adaptive_finish=True),160,90,24)
    f=np.full((90,160,3),60,np.uint8);a=np.zeros(f.shape[:2],np.float32);a[25:85,20:60]=1
    for i in range(24):engine.frame(f,a if i<12 else np.roll(a,70,axis=1),i)
    assert len(engine.graphic_positions)==1
