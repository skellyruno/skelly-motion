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
