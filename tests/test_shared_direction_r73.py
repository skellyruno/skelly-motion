import numpy as np
import cv2 as cv
import pytest
from studio_shared_direction import clock,MusicClock,SharedEffects,PROFILES,CHANNELS,emblem_ink
from studio_evolution import ACTIVE_MODES,Direction,config,render_variants
from test_evolution_r59 import fixture


def music():
    rate=16000;y=np.zeros(rate*12,np.float32)
    for k in range(24):
        start=k*rate//2;t=np.arange(1600)/rate
        y[start:start+len(t)]+=(.6*np.sin(2*np.pi*80*t)+.12*np.sin(2*np.pi*3200*t))*np.exp(-t*40)
    return y


def test_actual_multilevel_clock_and_silence():
    values,report=clock(music());assert values.shape==(360,len(CHANNELS))
    assert report['status']=='measured' and report['beats']>10 and report['attacks']>10
    assert report['band_attacks']['bass']>10 and report['band_attacks']['high']>10
    assert values[:,0].max()==1 and values[:,1].max()>.12 and values[:,4].max()>.5
    quiet,_=clock(np.zeros(16000*2,np.float32));assert not quiet.any()


def test_all_profiles_share_every_effect_and_react():
    assert set(PROFILES)==ACTIVE_MODES and len(PROFILES)==7
    f=np.random.default_rng(3).random((90,160,3),dtype=np.float32)*.45
    m=np.zeros(f.shape[:2],np.float32);m[12:80,60:95]=1
    controls=np.ones(len(CHANNELS),np.float32)
    results=[]
    for mode in PROFILES:
        assert min(PROFILES[mode])>0
        effect=SharedEffects(mode,160,90,59)
        for i in range(20):out,mask,depth=effect.apply(f.copy(),m,None,controls,i,1.,1.,emblem_ink('green'))
        assert all(n>0 for n in effect.counts.values()) and np.isfinite(out).all()
        results.append(out.tobytes())
    assert len(set(results))==7


def test_emblem_ink_independent_from_scene_palette():
    assert np.array_equal(emblem_ink('white'),np.full(3,.94,np.float32))
    for name in ('green','violet','amber','red'):
        ink=emblem_ink(name);assert ink[1]>ink[0] and ink[1]>ink[2]
    assert config({'mode':'violet_editorial'})['mode']=='violet_editorial'
    assert 'shared_sync' not in config({'mode':'skelly_signature'})


def test_real_clock_reuses_full_audio_and_phrase_clock(tmp_path):
    a=fixture(tmp_path);p=a['source']['path'];cache=MusicClock()
    values,report=cache.shot(p,0,48,(8,),lambda:None);saved=cache.controls
    later,other=cache.shot(p,48,48,(),lambda:None)
    assert cache.controls is saved and report['scope']==other['scope']=='full soundtrack'
    assert values[8,-1]==1 and not later[:,-1].any()
    assert np.array_equal(later[:,:6],saved[48:96,:6])


def test_actual_encoded_seven_shared_modes(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);outputs=[(dict(mode=m,shared_sync=True,music_sync=True,original_emblem=True,adaptive_finish=True,subject=False,palette='violet'),tmp_path/(m+'.mp4')) for m in sorted(ACTIVE_MODES)]
    rows=[]
    from studio_evolution import RenderModels
    models=RenderModels()
    for i in range(0,len(outputs),4):rows.extend(render_variants(a['source']['path'],0,48,outputs[i:i+4],160,90,models=models))
    assert len(rows)==7 and len({p.read_bytes() for _,p in outputs})==7
    assert all(r['original_emblem_frames']>0 and len(r['codec_review']['samples'])==3 and r['shared_music']['scope']=='full soundtrack' for r in rows)


def test_fusion_emphasis_changes_with_audio():
    f=np.full((90,160,3),.2,np.float32);a=np.zeros(f.shape[:2],np.float32)
    engine=SharedEffects('all_fusion',160,90,59)
    for i in range(20):engine.apply(f.copy(),a,None,[1,1,0,0,.7,0,0],i,.75,1.,emblem_ink('green'))
    first=engine.fusion_mix.copy()
    for i in range(20,40):engine.apply(f.copy(),a,None,[0,0,0,0,.4,1,1],i,.75,1.,emblem_ink('green'))
    assert not np.array_equal(first,engine.fusion_mix)
    assert engine.fusion_leaders['kinetic_underground']==20 and engine.fusion_leaders['cinematic_surrealism']==20
