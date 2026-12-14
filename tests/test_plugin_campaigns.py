import hashlib,json,threading,wave
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from studio_plugin_campaigns import crop,ab_audio,Layout,checked

def test_crop_preserves_pixels_and_rejects_invalid_bounds():
    x=np.arange(90,dtype=np.uint8).reshape(5,6,3)
    assert np.array_equal(crop(x,[2,1,3,3]),x[1:4,2:5])
    for b in ([0,0,7,3],[-1,0,1,1],[0,0,0,1],[0.,0,1,1]):
        with pytest.raises(ValueError):crop(x,b)

def test_ab_keeps_gain_and_rejects_identical_audio(monkeypatch):
    import studio_plugin_campaigns as c
    x=np.full((384000,2),.2,dtype='<f4');x[192000:]*=.5
    monkeypatch.setattr(c,'audio',lambda *_:x)
    y=ab_audio('fixture');assert np.array_equal(y[576:191424],x[576:191424]);assert np.array_equal(y[192576:383424],x[192576:383424]);assert np.all(y[0]==0) and np.all(y[-1]==0);assert np.all(x[0]==.2)
    x[:]=.2
    with pytest.raises(ValueError):ab_audio('fixture')

def test_campaign_route_digest_and_path_validation(tmp_path,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio_plugin_films_api import build_router
    monkeypatch.delenv('LYRICFORGE_REQUIRE_AUTH',raising=False)
    app=FastAPI();app.include_router(build_router(data=tmp_path,save_upload=None,register_job=None,executor=None,jobs={},job_lock=threading.Lock(),fail_job=None,check_cancel=None));c=TestClient(app)
    ident='a'*32;root=tmp_path/'plugin-films'/ident;folder=root/'campaign';folder.mkdir(parents=True);p=folder/'showcase.mp4';p.write_bytes(b'fixture');(root/'film.mp4.json').write_text(json.dumps({'campaign_films':[{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}))
    url=f'/api/plugin-films/{ident}/campaign/showcase.mp4';assert c.get(url).status_code==200;assert c.get(url,headers={'origin':'https://evil.invalid'}).status_code==403
    assert c.get(f'/api/plugin-films/{ident}/campaign/unknown.mp4').status_code==404
    p.write_bytes(b'tampered');assert c.get(url).status_code==409

def test_native_spot_reuses_take_and_true_mixed_audio(tmp_path,monkeypatch):
    import studio_plugin_campaigns as c
    import studio_plugin_films as f
    import cv2
    p=SimpleNamespace(start=96,effect='Test Effect',caption='Real control');take={'profile':p,'folder':tmp_path,'metadata':{'control':[0,0,16,16]}}
    mix=np.full((1440000,2),.1,dtype='<f4');layer=mix*.5;wet=mix.copy();wet[192000:384000]*=.5
    monkeypatch.setattr(f,'mix_takes',lambda *a:(wet,[]));monkeypatch.setattr(cv2,'imread',lambda *_:np.zeros((64,32,3),np.uint8));
    def enc(path,frames,n,pcm,**kw):
        assert n==192 and pcm.shape==(384000,2);assert np.allclose(pcm[1000],.1) and np.allclose(pcm[193000],.05)
        a=next(frames);assert a.shape==(540,960,3)
        return {'file':Path(path).name,'sha256':'fixture'}
    monkeypatch.setattr(c,'encode',enc)
    assert c.native_spots(SimpleNamespace(name='Other Plugin'),[take],mix,layer,tmp_path/'out','estimated',size=(960,540))[0]['effect']=='Test Effect'


def test_pair_identity_detects_wrong_phrase():
    from studio_plugin_campaigns import verify_pair
    rng=np.random.default_rng(123);orig=rng.normal(0,.1,(6*48000,2)).astype('<f4');wet=orig*.8
    pair=np.concatenate((orig[48000:5*48000],wet[48000:5*48000]))
    assert min(verify_pair(pair,orig,wet,1))>.999
    with pytest.raises(ValueError):verify_pair(pair,orig,wet,0)
