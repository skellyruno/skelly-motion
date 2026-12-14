import hashlib
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('recovery',Path(__file__).resolve().parents[1]/'tools/recover_audio_models.py')
recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)


def test_pinned_whisper_pack_manifest_and_bad_weights(tmp_path,monkeypatch):
    (tmp_path/'model.bin').write_bytes(b'fixture');monkeypatch.setattr(recovery,'WHISPER_SHA',hashlib.sha256(b'fixture').hexdigest())
    for n in ('config.json','tokenizer.json','vocabulary.json'):(tmp_path/n).write_text('{}')
    r=recovery.provision(tmp_path,'whisper');assert r['revision']==recovery.WHISPER_REV and len(r['files'])==4
    assert recovery.check(tmp_path,'whisper')==r
    (tmp_path/'model.bin').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='SHA256'):recovery.check(tmp_path,'whisper')


def test_demucs_pack_requires_exact_full_digest(tmp_path,monkeypatch):
    p=tmp_path/recovery.DEMUCS_FILE;p.write_bytes(b'fixture');monkeypatch.setattr(recovery,'DEMUCS_SHA',hashlib.sha256(b'fixture').hexdigest())
    assert recovery.provision(tmp_path,'demucs')['files'][p.name]['bytes']==7
    p.write_bytes(b'other')
    with pytest.raises(ValueError,match='SHA256'):recovery.check(tmp_path,'demucs')


def test_scene_word_missing_subject_is_not_full_frame_overlay():
    import numpy as np
    from studio_scene_words import SceneWords
    f=np.full((90,160,3),.2,np.float32);a=np.zeros(f.shape[:2],np.float32);a[10:80,50:100]=1
    s=SceneWords([dict(start=4,end=22,text='MASK',priority=True)],160,90,'skelly_signature')
    assert np.array_equal(s.apply(f,None,None,4,subject_expected=True),f)
    out=s.apply(f,a,None,5,subject_expected=True)
    assert np.array_equal(out[a==1],f[a==1]) and np.any(out[a==0]!=f[a==0])
    assert s.report()['unqualified_subject_frames']==1 and s.report()['minimum_visible_fraction']==0
    assert np.any(s.apply(f,None,None,6)!=f)


def test_local_asr_exact_pcm_and_truncated_clock(tmp_path):
    import subprocess,numpy as np
    from studio_asr_pcm import decode
    wav=tmp_path/'source.wav'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','sine=f=440:r=48000:d=1','-ac','2','-c:a','pcm_s16le',str(wav)],check=True)
    data=decode(wav,1.)
    assert data.dtype==np.float32 and data.shape==(16000,) and np.isfinite(data).all() and np.max(np.abs(data))>.01
    with pytest.raises(ValueError,match='clock mismatch'):decode(wav,2.)
    def cancel():raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError,match='cancelled'):decode(wav,1.,cancel)



def test_two_source_word_agreement_preserves_clock_and_rejects_ambiguous():
    from studio_scene_words import corroborate_words
    def rows(*words):return [{'words':[dict(text=t,start=a,end=b,probability=p) for t,a,b,p in words]}]
    vocal=rows(('SKELLY',.5,.8,.99),('MASK!',1.2,1.6,.96),('shadow',2.,2.4,.98),('night',3.,3.4,.95))
    mix=rows(('Kelly',.5,.8,.99),('mask',1.3,1.7,.91),('shadow',2.,2.4,.4),('night',3.4,3.8,.99))
    out,report=corroborate_words(vocal,mix,4.)
    assert [(w['text'],w['start'],w['end']) for w in out]==[('MASK!',1.2,1.6)]
    assert report['vocal_confident']==4 and report['mix_confident']==3 and report['corroborated']==1


def test_actual_export_uses_two_recognition_sources(tmp_path,monkeypatch):
    import studio_sequence as seq
    import studio_sequence_render as renderer
    import studio_auto_stems
    from test_evolution_r59 import fixture
    assets=fixture(tmp_path);store=seq.Store(tmp_path,assets)
    store.mutate(0,{'op':'put','layer':{'id':'signature','kind':'editorial','mode':'skelly_signature','at':0,'length':120,'shared_sync':True,'subject':False,'adaptive_finish':True}})
    voice=tmp_path/'voice.wav';voice.write_bytes(b'controlled callback fixture');calls=[]
    monkeypatch.setattr(studio_auto_stems,'separate',lambda *a: ([],{'status':'controlled separated fixture'},voice))
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    def recognize(p,d,cancel):
        calls.append(p);assert d==4
        return [{'words':[dict(text='MASK' if p==voice else 'mask!',start=1.5 if p==voice else 1.55,end=1.8,probability=.97),dict(text='SKELLY' if p==voice else 'Kelly',start=3.,end=3.4,probability=.99)]}]
    r=renderer.render(store.snapshot(1),assets,tmp_path/'two-source.mp4',width=160,height=90,scene_impact=True,recognize_words=recognize)
    assert len(calls)==2 and calls[0]==voice and calls[1].name=='editorial-mix.wav'
    assert r['review']['audio_packet_clock_verified'] and r['scene_impact']['agreement']['corroborated']==1
    assert r['scene_impact']['events'][0]['start']==45 and r['scene_impact']['events'][0]['text']=='MASK'
    assert r['editorial'][0]['scene_words']['visible_events']==1


def test_long_word_scales_to_visible_space_without_foreground_overlay():
    import numpy as np
    from studio_scene_words import SceneWords
    f=np.full((180,320,3),.2,np.float32);m=np.zeros(f.shape[:2],np.float32);m[:,90:202]=1
    s=SceneWords([dict(start=0,end=30,text='INTOXICATED',priority=False)],320,180,'all_fusion')
    out=s.apply(f,m,None,0,subject_expected=True)
    assert s.report()['minimum_glyph_scale']<1 and s.report()['minimum_visible_fraction']>.65
    assert np.array_equal(out[m==1],f[m==1])
