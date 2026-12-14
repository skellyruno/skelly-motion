import hashlib,json
import numpy as np
import pytest
from studio_plugin_flagship import aba_audio,validate_windows,Director,PROFILES
from studio_skell_separator import separate_stereo

def test_aba_preserves_phrase_and_gain(monkeypatch):
    import studio_plugin_flagship as module
    a=np.full((192000,2),.15,dtype='<f4');b=a*.6;pair=np.concatenate((a,b))
    monkeypatch.setattr(module,'audio',lambda *_:pair)
    y=aba_audio('test');assert y.shape==(576000,2)
    assert np.array_equal(y[:192000],y[384000:]);assert np.array_equal(y[192576:383424],b[576:-576]);assert np.array_equal(y[576:191424],a[576:-576]);assert not np.any(y[[0,191999,192000,383999,384000,575999]])
    pair[192000:]=a
    with pytest.raises(ValueError,match='identical'):aba_audio('test')


def test_windows_lock_audio_and_picture():
    x=[dict(start=k,macro_box=[0,0,1,1]) for k in (7,12,20)]
    assert validate_windows(x)==x
    x[0]['start']=8
    with pytest.raises(ValueError,match='exact clocks'):validate_windows(x)


@pytest.mark.parametrize('i',range(3))
def test_distinct_native_study_palette(i):
    d=Director((960,540));panel=np.full((750,280,3),53,np.uint8);macro=np.full((600,500,3),87,np.uint8)
    for stage in range(3):
        from studio_product_editorial import BONE,bgr
        bg=PROFILES[i][3] if stage==1 else BONE
        f=d.native(d.canvas(bg),panel,macro,i,.5,study=True,stage=stage)
        assert f.shape==(540,960,3) and f.dtype==np.uint8
        assert np.array_equal(f[0,0],bgr(bg))
        assert (f==53).all(axis=2).sum()>1000 and (f==87).all(axis=2).sum()>1000


@pytest.mark.parametrize('engine,delay',[('classical',1024),('tiny-neural-experimental',2880)])
def test_separator_native_cli_drain_contract(tmp_path,monkeypatch,engine,delay):
    import studio_plugin_films as films
    binary=tmp_path/'test';binary.write_bytes(b'synthetic executable fixture')
    manifest=tmp_path/'separator.json';manifest.write_text(json.dumps({'version':1,'binary':binary.name,'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'source_commit':'a'*40,'engine':engine,'latency_samples':delay}))
    x=np.random.default_rng(12).normal(0,.025,(8192,2)).astype('<f4');x[-1]=.15
    def fixture(cmd,**kw):
        a=np.fromfile(cmd[1],dtype='<f4').reshape(-1,2)
        if engine=='classical':
            assert len(a)==len(x)+delay and not np.any(a[-delay:]);src=a[:-delay]
        else:
            assert len(a)==len(x) and cmd[-1]=='.65';src=a
        delayed=np.pad(src,((delay,0),(0,0)))
        for path,part in zip(cmd[2:5],(.3,.6,.1)):np.asarray(delayed*part,dtype='<f4').tofile(path)
    monkeypatch.setattr(films,'run_child',fixture);r=separate_stereo(x,manifest)
    assert np.allclose(r['voice'],x*.3,atol=1e-8) and r['reconstruction_max_error']<1e-6
    assert r['voice'][-1,0]>.04
