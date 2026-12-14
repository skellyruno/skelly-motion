import numpy as np
import cv2 as cv
from studio_film_arc import chapters,at_tick
from studio_scene_staging import Stage,KEYS
from studio_shared_direction import MusicClock,emblem_ink
from test_evolution_r59 import fixture


def controls():
    c=np.zeros((1200,7),np.float32);c[:,4]=.35;c[300:600,4]=.85;c[600:900,4]=.35;c[900:,4]=.15;c[::15,0]=1;c[::15,1]=.8
    return c


def test_chapters_cover_song_and_arc_is_continuous():
    c=controls();r=chapters(c);assert r[0]['start']==0 and r[-1]['end']==len(c) and len(r)>=3
    assert all(a['end']==b['start'] for a,b in zip(r,r[1:]))
    assert all(x['end']-x['start']>=90 for x in r)
    assert r[0]['role']=='establish' and r[-1]['role']=='release'
    for x in r[:-1]:assert abs(at_tick(r,x['end']-1)[1]-at_tick(r,x['end'])[1])<1e-6
    assert chapters(np.zeros((600,7),np.float32))==[]


def test_music_arc_reused_across_shots(tmp_path,monkeypatch):
    import studio_shared_direction as shared,studio_film_arc as arc
    p=fixture(tmp_path)['source']['path'];c=controls();calls=[];original=arc.chapters
    monkeypatch.setattr(shared,'decode',lambda *a,**k:(c,{'status':'measured'}))
    monkeypatch.setattr(arc,'chapters',lambda x:(calls.append(1),original(x))[1])
    clock=MusicClock();_,a=clock.shot(p,0,300,(),lambda:None);_,b=clock.shot(p,300,300,(),lambda:None)
    assert len(calls)==1 and a['film_arc']['at']==0 and b['film_arc']['at']==300
    assert a['film_arc']['chapters'] and b['film_arc']['chapters']
    clock.shot(p,300,300,(),lambda:None,impact_ticks=(330,));assert len(calls)==2
    assert not c[:,6].any()


def test_optical_architecture_is_bounded_and_seven_directions_differ():
    f=np.random.default_rng(78).random((90,160,3),dtype=np.float32)*.25
    m=np.zeros(f.shape[:2],np.float32);m[15:78,62:98]=1
    d=np.full_like(m,.2);d[m>0]=.85;r=chapters(controls());outputs=[]
    for mode in (*KEYS,'all_fusion'):
        s=Stage(mode,160,90);s.story=r;s.story_at=100
        out,a,z=s.apply(f,m,d,controls()[100],0,.95,1.,emblem_ink('green'))
        assert out.shape==f.shape and np.isfinite(out).all() and 0<=out.min()<=out.max()<=1
        assert s.environment_frames==1 and s.roles=={'establish':1} and z[a>.95].min()>.70
        outputs.append(out)
    assert len({x.tobytes() for x in outputs})==7
    from studio_spatial_environment import Environment
    e=Environment(1920,1080);assert (e.sw,e.sh)==(480,270)


def test_decoded_chapter_review_covers_exact_clock():
    from studio_final_review import chapter_review
    r=chapters(controls());data=np.zeros((160,36,64,3),np.uint8);data[10:]=100
    q=chapter_review(data,r,1200)
    assert q['samples']==160 and q['chapters'][0]['dark_samples']==10
    assert sum(x['samples'] for x in q['chapters'])==160
