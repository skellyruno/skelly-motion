import subprocess
import wave
import numpy as np
import cv2 as cv
from studio_cinematic_captions import build,words_on_clock
from studio_impact_words import choose
from studio_choreography import Choreography,MODES
from studio_stem_controls import build as stems,overlay,tick_activity


def test_impact_words_respect_exact_authored_clock_and_priority():
    words=[dict(start=.5,end=.7,text='skelly'),dict(start=.8,end=1,text='like'),dict(start=3,end=3.3,text='MASK!'),dict(start=6,end=6.3,text='run',emphasis=True),dict(start=9,end=9.1,text='because')]
    rows=choose(words_on_clock(words,360),360)
    assert [(r['start'],r['text']) for r in rows]==[(15,'SKELLY'),(90,'MASK'),(180,'RUN')]
    ass=build(words,360,640,360,'impact-words',directions=[dict(kind='editorial',mode='kinetic_underground',at=0,length=90)])
    assert '0:00:00.50' in ass and '0:00:03.00' in ass and '0:00:06.00' in ass and ass.count('Dialogue:')==3
    assert r'\pos(320,263)' in ass and r'\fad(0,' in ass
    assert 'because' not in ass


def test_actual_decoded_impact_word_onset(tmp_path):
    words=[dict(start=.5,end=.7,text='SKELLY'),dict(start=2.5,end=2.8,text='MASK')]
    p=tmp_path/'impact.ass';p.write_text(build(words,150,320,180,'impact-words'),encoding='utf-8')
    args=['ffmpeg','-v','error','-f','lavfi','-i','color=black:s=320x180:r=30:d=5','-vf','ass=impact.ass','-pix_fmt','rgb24','-f','rawvideo','-threads','1','-']
    a=np.frombuffer(subprocess.check_output(args,cwd=tmp_path,timeout=20),np.uint8).reshape(150,180,320,3)
    assert np.array_equal(a[14],a[0]) and np.any(a[15]!=a[0])
    assert np.array_equal(a[74],a[0]) and np.any(a[75]!=a[0])
    assert np.any(a[15]!=a[20]) and np.array_equal(a[-1],a[0])


def test_real_named_stem_decode_and_no_early_attack(tmp_path):
    n=120;pcm=np.zeros(64000,np.float32);pcm[16000:17600]=.6*np.sin(np.arange(1600)*.1)
    p=tmp_path/'kick.wav'
    with wave.open(str(p),'wb') as w:w.setparams((1,2,16000,len(pcm),'NONE','not compressed'));w.writeframes((pcm*32767).astype('<i2').tobytes())
    asset={'path':p,'duration':4.,'has_audio':True};state={'base':{'frames':180},'layers':[{'kind':'stem','asset':'music-kick-12345678','at':30,'offset':0,'length':n}]}
    tracks,evidence=stems(state,{'music-kick-12345678':asset})
    assert evidence['roles']==['kick'] and len(tracks)==1
    x=np.full((180,7),.1,np.float32);y=overlay(x,0,tracks)
    assert np.allclose(x[:30],y[:30]) and y[59,1]==0 and y[60,1]>.5 and np.array_equal(y[:,2],x[:,2])
    assert not tick_activity(pcm,n)[:30].any()
    assert np.array_equal(overlay(x,0,[]),x)


def test_all_directions_have_distinct_primary_compositions_and_cut_reset():
    rng=np.random.default_rng(12);f=rng.random((90,160,3),dtype=np.float32)*.65;a=np.zeros((90,160),np.float32);a[15:80,60:96]=1
    palette=np.array([.1,.9,.25],np.float32);outcomes=[]
    for mode in MODES[:6]:
        c=Choreography(mode,160,90)
        for i in range(20):c.apply(f.copy(),a.copy(),None,np.zeros(7),i,1.,1.,palette)
        for i in range(20,31):out,mask,_=c.apply(f.copy(),a.copy(),None,np.array([1,.9,.2,.1,.5,0,0]),i,1.,1.,palette)
        assert sum(c.counts.values())>0 and np.isfinite(out).all() and out.shape==f.shape
        outcomes.append(out.tobytes())
        result,mask,_=c.apply(f.copy(),a.copy(),None,np.ones(7),31,1.,1.,palette,cut=True)
        assert np.array_equal(result,f) and not c.history
    assert len(set(outcomes))==6
