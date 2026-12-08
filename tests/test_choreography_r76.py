import numpy as np
from studio_choreography import cue_events,Choreography
from studio_shared_direction import MusicClock
from studio_scene_words import SceneWords
from studio_quality_refine import prefer_retry
from test_evolution_r59 import fixture


def test_impact_cues_replace_nearby_beats_and_keep_clock():
    c=np.zeros((180,7),np.float32);c[[12,65,120],1]=1
    assert cue_events(c)==[12,65,120]
    assert cue_events(c,priority=(25,))==[25,120]


def test_global_phrase_and_word_clock_continues_across_cut(tmp_path,monkeypatch):
    import studio_shared_direction as shared
    a=fixture(tmp_path);p=a['source']['path'];c=np.zeros((120,7),np.float32)
    monkeypatch.setattr(shared,'decode',lambda *a,**k:(c,{'status':'measured'}))
    pool=MusicClock();x,e=pool.shot(p,0,60,(),lambda:None,global_boundaries=(55,),impact_ticks=(75,))
    y,second=pool.shot(p,60,60,(),lambda:None,global_boundaries=(55,),impact_ticks=(75,))
    assert x[55,6]==1 and np.isclose(y[0,6],np.exp(-5/4)) and y[15,6]==1
    assert second['choreography_cues']==[[15,0]] and not c.any()


def test_cut_cue_has_no_stale_ghost_and_companion_protects_matte():
    frame=np.random.default_rng(76).random((90,160,3),dtype=np.float32)*.35
    matte=np.zeros(frame.shape[:2],np.float32);matte[15:80,60:100]=1
    depth=np.full_like(matte,.2);depth[matte>0]=.8
    c=Choreography('liminal_echo',160,90);c.cues={0:0}
    out,a,d=c.apply(frame.copy(),matte.copy(),depth.copy(),np.ones(7),0,1.,1.,np.float32([.1,.9,.2]),cut=True)
    assert c.events==1 and c.history_fallbacks==1 and c.counts['echo']==0 and c.counts['mirror']==1 and c.combinations==1
    assert len(c.history)==1 and np.array_equal(out[matte==1],frame[matte==1]) and np.isfinite(out).all()
    assert np.any(out!=frame) and np.array_equal(a,matte) and np.array_equal(d,depth)


def test_typography_lighting_is_bounded_and_protected():
    event=dict(start=8,end=30,text='MASK',priority=True)
    f=np.full((180,320,3),.18,np.float32);m=np.zeros(f.shape[:2],np.float32);m[5:160,133:183]=1
    d=np.full_like(m,.2);d[m>0]=.85
    s=SceneWords([event],320,180,'liquid_chrome');out=s.apply(f,m,d,8)
    assert np.array_equal(out[m==1],f[m==1]) and np.isfinite(out).all() and out.max()<=1 and out.min()>=0
    assert .2<s.report()['minimum_visible_fraction']<=1
    assert np.array_equal(s.apply(f,m,d,30),f)


def test_scene_word_relocates_only_when_severely_obscured():
    f=np.full((180,320,3),.18,np.float32);m=np.zeros(f.shape[:2],np.float32)
    s=SceneWords([dict(start=0,end=24,text='MASK',priority=True)],320,180,'skelly_signature')
    s.apply(f,m,None,0);cx,cy=s.positions[0];gw=s.cache[0].shape[1];gh=s.cache[0].shape[0]
    x0,x1=max(0,round(cx-gw*.7)),min(320,round(cx+gw*.7));y0,y1=max(0,round(cy-gh*.75)),min(180,round(cy+gh*.75))
    m[y0:y1,x0:x1]=1;out=s.apply(f,m,None,7)
    assert s.report()['readability_repositions']==1 and s.report()['minimum_visible_fraction']>=.57
    assert np.array_equal(out[m==1],f[m==1]) and s.positions[0]!=(cx,cy)


def test_retry_cannot_trade_word_legibility_for_grade():
    from studio_quality_refine import DEFECTS
    q={k:0 for k in DEFECTS};q.update(frames=24,detail_loss=8)
    original=dict(technical_review=q,codec_review={'needs_review':False},matte_frames=24,original_emblem_frames=0,accent_frames=[],scene_words={'visible_events':1,'visible_frames':18,'minimum_visible_fraction':.8})
    improved=dict(original,technical_review=dict(q,detail_loss=2))
    assert prefer_retry(original,improved)
    assert not prefer_retry(original,dict(improved,scene_words=dict(original['scene_words'],minimum_visible_fraction=.3)))
