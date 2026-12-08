import numpy as np
import pytest
from studio_scene_words import SceneWords,select,recognized_words
from studio_auto_stems import envelopes,separate,verify
from studio_evolution import Direction
from test_evolution_r59 import fixture
import studio_sequence as seq
import studio_sequence_render as renderer


def test_scene_words_timing_and_foreground_depth():
    event=dict(start=15,end=39,text='SKELLY',priority=True)
    f=np.full((180,320,3),.12,np.float32);matte=np.zeros(f.shape[:2],np.float32);matte[10:160,135:185]=1
    depth=np.full_like(matte,.2);depth[matte>0]=.85
    s=SceneWords([event],320,180,'skelly_signature')
    assert np.array_equal(s.apply(f,matte,depth,14),f)
    out=s.apply(f,matte,depth,15)
    assert np.array_equal(out[matte==1],f[matte==1]) and np.any(out[matte==0]!=f[matte==0])
    assert not np.array_equal(s.apply(f,matte,depth,20),out)
    assert np.array_equal(s.apply(f,matte,depth,39),f)
    report=s.report();assert report['visible_events']==1 and report['matte_occluded_frames']==2 and report['depth_qualified_frames']==2


def test_select_protected_and_low_confidence():
    words=[dict(text='skelly',start=.2,end=.4),dict(text='mask',start=2,end=2.2),dict(text='ghost',start=4,end=4.2)]
    x=dict(kind='editorial',mode='skelly_signature',shared_sync=True,original_emblem=True,at=0,length=120)
    rows,excluded=select(words,180,[x]);assert [r['text'] for r in rows]==['MASK'] and excluded==[6,120]
    rec=[dict(words=[dict(text='SKELLY',start=.5,end=.8,probability=.95),dict(text='mask',start=1,end=1.4,probability=.25),dict(text='ghost',start=2,end=2.3)])]
    assert [w['text'] for w in recognized_words(rec,4)]==['SKELLY']


def test_actual_sequence_recognition_callback_and_clock(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    monkeypatch.delenv('SKELLYMOTION_DEMUCS_CHECKPOINT',raising=False);monkeypatch.delenv('SKELLYMOTION_DEMUCS_SHA256',raising=False)
    assets=fixture(tmp_path);store=seq.Store(tmp_path,assets)
    store.mutate(0,{'op':'put','layer':{'id':'signature','kind':'editorial','mode':'skelly_signature','at':0,'length':120,'shared_sync':True,'subject':False,'adaptive_finish':True}})
    def recognize(p,d,cancel):
        assert p.is_file() and d==4
        return [{'words':[{'start':1.5,'end':1.7,'text':'SKELLY','probability':.95}]}]
    out=tmp_path/'scene.mp4';r=renderer.render(store.snapshot(1),assets,out,width=160,height=90,scene_impact=True,recognize_words=recognize)
    assert r['review']['audio_packet_clock_verified'] and r['scene_impact']['events'][0]['start']==45
    assert r['editorial'][0]['scene_words']['visible_frames']==18
    assert r['scene_impact']['source'].startswith('local recognition')


def test_local_separation_contract(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_DEMUCS_CHECKPOINT',raising=False);monkeypatch.delenv('SKELLYMOTION_DEMUCS_SHA256',raising=False)
    assert separate(tmp_path/'mix.wav',120,tmp_path)[1]['status']=='local separation model not configured'
    ck=tmp_path/'model.th';ck.write_bytes(b'fixture')
    import hashlib
    assert verify(ck,hashlib.sha256(b'fixture').hexdigest())==ck
    with pytest.raises(ValueError,match='SHA256'):verify(ck,'0'*64)
    pcm=np.zeros((4,64000),np.float32);pcm[0,16000:17600]=.5;pcm[2,32000:48000]=.2
    tracks=envelopes(pcm,120);assert [x[0] for x in tracks]==['drums','bass','vocals']
    assert tracks[0][2][29]==0 and tracks[0][2][30]>.5 and not tracks[1][2].any()
    with pytest.raises(ValueError):envelopes(pcm[:,:-1],120)


def test_soundtrack_wide_choreography_order_survives_shot_boundaries():
    from studio_choreography import cue_events,Choreography,ORDERS
    c=np.zeros((180,7),np.float32);c[[10,65,120],1]=1
    assert cue_events(c)==[10,65,120]
    frame=np.full((90,160,3),.25,np.float32);a=np.zeros(frame.shape[:2],np.float32)
    for tick,ordinal in [(10,0),(5,1),(0,2)]:
        e=Choreography('kinetic_underground',160,90);e.cues={tick:ordinal}
        for i in range(tick+1):e.apply(frame.copy(),a.copy(),None,c[0],i,1.,1.,np.ones(3,np.float32))
        assert e.effect==ORDERS['kinetic_underground'][ordinal] and e.events==1


def test_optional_demucs_real_runtime_contract(tmp_path,monkeypatch):
    # Locally initialized fixture checks actual runtime/tensor/clock integration;
    # its untrained outputs are not evidence of stem separation quality.
    torch=pytest.importorskip('torch');pytest.importorskip('demucs');pytest.importorskip('omegaconf')
    import hashlib,subprocess
    from demucs.demucs import Demucs
    from demucs.states import serialize_model
    from omegaconf import OmegaConf
    torch.manual_seed(75);model=Demucs(['drums','bass','other','vocals'],channels=8,depth=2,dconv_mode=0,segment=1)
    ck=tmp_path/'fixture.th';torch.save(serialize_model(model,OmegaConf.create({}),half=False),ck)
    monkeypatch.setenv('SKELLYMOTION_DEMUCS_CHECKPOINT',str(ck));monkeypatch.setenv('SKELLYMOTION_DEMUCS_SHA256',hashlib.sha256(ck.read_bytes()).hexdigest())
    monkeypatch.delenv('SKELLYMOTION_DEMUCS_WORKER',raising=False);monkeypatch.delenv('SKELLYMOTION_DEMUCS_PYTHON',raising=False)
    mix=tmp_path/'mix.wav';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','sine=f=440:r=48000:d=1','-ac','2','-c:a','pcm_f32le',str(mix)],check=True)
    before=mix.read_bytes();tracks,report,voice=separate(mix,30,tmp_path)
    assert report['roles']==['drums','bass','vocals'] and all(len(x[2])==30 for x in tracks) and voice.is_file()
    assert mix.read_bytes()==before
