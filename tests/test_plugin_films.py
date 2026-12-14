import hashlib,json,math,threading
from pathlib import Path
import numpy as np
import pytest
from studio_plugin_films import (Performance, Adapter, registry, mix_takes, smooth_gate,
    capture_identity, decode_song, segment, RATE,SAMPLES)
from studio_skell_separator import separate_stereo,load_manifest


def profile(**kw):
    return Performance(**({'effect':'Any Plugin','type':91,'knob':2,'label':'Wet','start':96,'rest':.1,'target':.9,'caption':'Real processing'}|kw))


def test_gesture_is_intentional():
    for p in (profile(),profile(rest=.5,target=.1)):
        v=p.plan();d=np.diff(v);nz=d[abs(d)>1e-9];assert np.count_nonzero(np.diff(np.sign(nz)))==1
        assert np.max(abs(d))<.052;assert np.isclose(v[0],p.rest) and np.isclose(v[-1],p.rest)
        assert np.count_nonzero(abs(v-p.target)<1e-8)>=40


def test_registry_supports_multiple_plugin_ids(tmp_path):
    exe=tmp_path/'adapter';exe.write_bytes(b'trusted local adapter fixture');manifest=tmp_path/'pin.json';manifest.write_text(json.dumps({'renderer':exe.name,'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'source_commit':'a'*40}))
    from dataclasses import asdict
    data={'version':1,'plugins':[{'id':'other-plugin','name':'Other Plugin','manifest':manifest.name,'profiles':[asdict(profile())]},{'id':'standalone-delay','name':'Standalone Delay','manifest':manifest.name,'profiles':[asdict(profile(type=0,knob=0))]}]}
    p=tmp_path/'plugins.json';p.write_text(json.dumps(data));r=registry(p);assert set(r)=={'other-plugin','standalone-delay'};r['other-plugin'].validate()
    data['plugins'][1]['id']='other-plugin';p.write_text(json.dumps(data))
    with pytest.raises(ValueError):registry(p)


def test_registry_rejects_overlap_and_untrusted_binary(tmp_path):
    p=profile();a=Adapter('test','Test',tmp_path/'absent.json',(p,profile(start=150)))
    with pytest.raises(ValueError,match='overlapping'):a.validate(verify_binary=False)
    with pytest.raises(OSError):Adapter('test','Test',tmp_path/'missing',(p,)).validate()


def test_latency_compensation_and_mix_residual(tmp_path):
    # Actual delivery clock, with a deliberately delayed fixture representing
    # a native backend that declares 1376 samples. No source claims are made.
    rng=np.random.default_rng(13);mix=rng.normal(0,.06,(30*RATE,2)).astype('<f4');layer=mix*.6;p=profile(start=168);dry=segment(layer,p.start);delay=1376
    wet=np.zeros_like(dry);wet[delay:]=dry[:-delay]*.5
    dry.tofile(tmp_path/'dry.f32');wet.tofile(tmp_path/'processed.f32')
    take={'profile':p,'folder':tmp_path,'metadata':{'latency':delay}}
    out,report=mix_takes(mix,layer,[take]);s=p.start*2000;e=s+SAMPLES
    assert np.array_equal(out[:s],mix[:s]) and np.array_equal(out[e:],mix[e:]);assert np.array_equal(out[e-delay:e],mix[e-delay:e])
    i=RATE*2;assert np.allclose(out[s+i],mix[s+i]-.5*dry[i],atol=1e-7);assert report[0]['reported_latency_samples']==delay
    altered=dry.copy();altered[500]=0;altered.tofile(tmp_path/'dry.f32')
    with pytest.raises(ValueError,match='source mismatch'):mix_takes(mix,layer,[take])


def test_separator_alignment_and_reconstruction(tmp_path,monkeypatch):
    import studio_plugin_films as films
    binary=tmp_path/'trusted';binary.write_bytes(b'test binary fixture')
    manifest=tmp_path/'separator.json';data={'version':1,'binary':binary.name,'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'source_commit':'a'*40,'engine':'classical','latency_samples':1024};manifest.write_text(json.dumps(data))
    x=np.random.default_rng(7).normal(0,.05,(8192,2)).astype('<f4')
    def fixture(cmd,**kw):
        a=np.fromfile(cmd[1],dtype='<f4').reshape(-1,2);assert np.all(a[-1024:]==0);delayed=np.zeros_like(a);delayed[1024:]=a[:-1024]
        for path,part in zip(cmd[2:],(.3,.6,.1)):np.asarray(delayed*part,dtype='<f4').tofile(path)
    monkeypatch.setattr(films,'run_child',fixture);r=separate_stereo(x,manifest);assert np.allclose(r['voice'],x*.3,atol=1e-8);assert r['reconstruction_max_error']<1e-6;assert np.allclose(r['voice']+r['residual'],x,atol=1e-8)
    binary.write_bytes(b'tamper')
    with pytest.raises(ValueError,match='digest'):load_manifest(manifest)


def test_integrated_route_rejects_hosted_cross_site_and_unknown_plugins(tmp_path,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio_plugin_films_api import build_router
    monkeypatch.delenv('LYRICFORGE_REQUIRE_AUTH',raising=False);monkeypatch.delenv('SKELL_MOTION_PLUGIN_ADAPTERS',raising=False)
    app=FastAPI();app.include_router(build_router(data=tmp_path,save_upload=None,register_job=None,executor=None,jobs={},job_lock=threading.Lock(),fail_job=None,check_cancel=None));c=TestClient(app)
    assert c.get('/api/plugin-films/catalog').json()['plugins']==[]
    assert c.get('/api/plugin-films/catalog',headers={'origin':'https://evil.invalid'}).status_code==403
    r=c.post('/api/plugin-films/create',data={'plugin':'../../arbitrary','quality':'hd'},files={'song':('test.wav',b'invalid','audio/wav')});assert r.status_code==400
    monkeypatch.setenv('LYRICFORGE_REQUIRE_AUTH','1');assert c.get('/api/plugin-films/catalog').status_code==403
