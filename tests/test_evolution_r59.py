import copy, subprocess
import cv2 as cv
import numpy as np
import pytest
from studio_evolution import Direction,Matte,MODES,ACTIVE_MODES,config,render_variants
import studio_sequence as seq
import studio_sequence_render as renderer


def fixture(tmp_path):
    p=tmp_path/'source.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=30:d=4','-f','lavfi','-i','sine=f=440:r=48000:d=4','-c:v','libx264','-threads','1','-c:a','aac','-video_track_timescale','30000','-movie_timescale','48000',str(p)],check=True)
    return {'source':{'path':p,'duration':4.,'has_audio':True,'has_video':True}}


def test_canvas_all_frames_and_seed():
    f=np.full((90,160,3),40,np.uint8);m=np.zeros(f.shape[:2],np.float32);m[10:80,65:95]=1
    for mode in MODES:
        e=Direction(dict(mode=mode,seed=59,heading='SKELLY'),160,90,120)
        for i in range(120):
            out=e.frame(f,m,i);assert out.shape==f.shape and out.dtype==np.uint8
        assert e.report()['matte_frames']==120
    with pytest.raises(ValueError):config({'mode':'violet_editorial','strength':float('nan')})
    with pytest.raises(ValueError):config({'mode':'violet_editorial','region':[.5,0,.6,1]})


def test_matte_rejects_competing_components_and_resets():
    class Model:
        def probability(self,f):
            h,w=f.shape[:2];p=np.zeros((h,w),np.float32);p[h//4:3*h//4,w//8:w//3]=.99;p[h//4:3*h//4,2*w//3:7*w//8]=.99;return p
    tracker=Matte(Model(),[0,0,1,1]);a=np.full((90,160,3),10,np.uint8)
    assert tracker.update(a).max()==0 and tracker.rejected==1
    tracker.update(np.full_like(a,240));assert tracker.cuts==1 and tracker.rejected==2


def test_shared_render_actual_canonical_source(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);out=[({'mode':m,'subject':False},tmp_path/(m+'.mp4')) for m in sorted(ACTIVE_MODES)]
    rows=[]
    for i in range(0,len(out),4):rows.extend(render_variants(a['source']['path'],15,48,out[i:i+4],160,90))
    assert len(rows)==7 and all(r['frames']==48 and r['matte_frames']==0 for r in rows)
    assert all(p.stat().st_size>1000 for _,p in out)
    assert len({p.read_bytes() for _,p in out})==7


def test_actual_sequence_editorial_save_and_render(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);store=seq.Store(tmp_path,a);original=store.snapshot(0)
    action={'op':'put','layer':{'id':'ritual','kind':'editorial','mode':'nocturnal_ritual','at':24,'length':72,'heading':'SKELLY','strength':.8,'seed':59,'subject':False}}
    result=store.mutate(0,action);state=store.snapshot(1);assert state['base']==original['base'] and state['layers'][0]['heading']=='SKELLY'
    out=tmp_path/'sequence.mp4';r=renderer.render(state,a,out,width=160,height=90)
    assert r['review']['frames']==120 and r['review']['audio_packet_clock_verified'] and r['editorial'][0]['mode']=='nocturnal_ritual'
    store.mutate(1,{'op':'undo'});assert store.snapshot(2)==original


def test_shared_palette_and_legacy_compatibility():
    assert len(ACTIVE_MODES)==7 and 'violet_editorial' not in ACTIVE_MODES
    assert config({'mode':'violet_editorial'})['mode']=='violet_editorial'
    assert config({'mode':'skelly_signature'})['palette']=='green'
    with pytest.raises(ValueError):config({'mode':'skelly_signature','palette':'invalid'})
    f=np.full((90,160,3),45,np.uint8);m=np.zeros(f.shape[:2],np.float32);m[20:75,60:90]=1
    a=Direction(dict(mode='skelly_signature',palette='green'),160,90,120)
    b=Direction(dict(mode='skelly_signature',palette='violet'),160,90,120)
    for i in range(50):
        x=a.frame(f,m,i);y=b.frame(f,m,i)
    assert not np.array_equal(x,y)
    assert a.report()['matte_frames']==50


def test_competing_matte_never_reuses_previous_person():
    class Model:
        competing=False
        def probability(self,f):
            h,w=f.shape[:2];p=np.zeros((h,w),np.float32);p[h//4:3*h//4,w//8:w//3]=.99
            if self.competing:p[h//4:3*h//4,2*w//3:7*w//8]=.99
            return p
    model=Model();tracker=Matte(model,[0,0,1,1]);frame=np.full((90,160,3),35,np.uint8)
    assert tracker.update(frame).max()>.5
    tracker.i=2;model.competing=True
    assert tracker.update(frame).max()==0 and tracker.rejected==1


def test_r61_original_emblem_and_clock(tmp_path,monkeypatch):
    from studio_signature_finish import load_original
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);mark=load_original();assert mark.shape==(220,220)
    out=tmp_path/'signature.mp4'
    rows=render_variants(a['source']['path'],0,120,[({'mode':'skelly_signature','subject':False,'music_sync':True,'original_emblem':True,'restore_detail':True},out)],160,90)
    assert rows[0]['frames']==120 and rows[0]['original_emblem_frames']>0 and out.is_file()
    assert rows[0]['music_evidence'] in ('source audio attacks','no qualified source attacks')
    with pytest.raises(ValueError):config({'mode':'skelly_signature','music_sync':'yes'})


def test_signature_has_distinct_no_model_grade():
    f=np.full((90,160,3),45,np.uint8)
    a=Direction(dict(mode='skelly_signature',subject=False),160,90,48)
    b=Direction(dict(mode='nocturnal_ritual',subject=False),160,90,48)
    x=a.frame(f,None,10);y=b.frame(f,None,10)
    assert np.mean(np.abs(x.astype(np.float32)-y))>1
    assert a.report()['matte_frames']==b.report()['matte_frames']==0


def test_r62_adaptive_review_and_relative_depth(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    monkeypatch.delenv('SKELLYMOTION_DEPTH_MODELS',raising=False)
    a=fixture(tmp_path);out=tmp_path/'adaptive.mp4'
    class DepthFixture:
        def infer(self,f):
            h,w=f.shape[:2];return np.tile(np.linspace(0,1,w,dtype=np.float32),(h,1))
    rows=render_variants(a['source']['path'],0,24,[({'mode':'skelly_signature','subject':False,'adaptive_finish':True,'relative_depth':True},out)],160,90,depth_model=DepthFixture())
    r=rows[0];assert r['relative_depth_frames']==24 and r['technical_review']['frames']==24 and 0<r['mean_effect_budget']<=1
    assert out.is_file()
    assert len(r['codec_review']['samples'])==3 and not r['codec_review']['needs_review']
    with pytest.raises(ValueError):config({'mode':'skelly_signature','relative_depth':'yes'})


def test_r63_sequence_uses_mixed_audio_and_phrase_clock(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);store=seq.Store(tmp_path,a)
    store.mutate(0,{'op':'put','layer':{'id':'signature','kind':'editorial','mode':'skelly_signature','at':0,'length':120,'subject':False,'music_sync':True}})
    store.mutate(1,{'op':'put','layer':{'id':'impact','kind':'sfx','at':60,'length':12,'effect':'impact','gain':.15}})
    state=store.snapshot(2)
    out=tmp_path/'mixed.mp4'
    r=renderer.render(state,a,out,width=160,height=90,timed_words=[{'start':1.9,'end':2.1,'text':'test'}])
    assert r['review']['audio_packet_clock_verified'] and r['review']['frames']==120
    row=r['editorial'][0]
    assert row['music_evidence'].startswith('mixed timeline PCM:') and row['phrase_boundary_count']==2
    assert out.is_file()
