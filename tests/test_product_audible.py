import hashlib,json
import numpy as np
import pytest
from studio_product_audible import gesture,split,remix,PROFILES
from studio_product_audible_project import load_project,command

def test_gesture_is_slow_deliberate_and_returns():
    for high in (.72,.78):
        a=gesture(high);d=np.diff(a);nz=d[abs(d)>1e-9]
        assert len(a)==120 and a[0]==pytest.approx(.1) and a[-1]==pytest.approx(.1)
        assert max(a)==pytest.approx(high) and max(abs(d))<.034
        assert sum(np.diff(np.sign(nz))!=0)==1
        assert sum(abs(d))==pytest.approx(2*(high-.1))

def test_supplied_layer_and_residual():
    x=np.random.default_rng(23).normal(0,.05,(48000,2)).astype('f4');s=x*.4
    y,r,m=split(x,s);assert np.array_equal(y,s) and np.allclose(y+r,x,atol=1e-7) and 'supplied' in m
    with pytest.raises(ValueError):split(x,s[:-1])

def test_offline_estimate_is_not_called_vocals():
    t=np.arange(48000)/48000;x=(.1*np.sin(2*np.pi*440*t)).astype('f4');a=np.column_stack((x,x))
    y,r,m=split(a);assert 'not isolated vocal' in m and np.allclose(y+r,a,atol=1e-7) and np.mean(y*y)>1e-6

def test_real_delta_applied_only_inside_window(tmp_path):
    a=np.full((30*48000,2),.2,dtype='f4');layer=a*.5;start=288;n=192000;dry=layer[start*2000:start*2000+n];wet=dry*.4;dry.tofile(tmp_path/'dry.f32');wet.tofile(tmp_path/'processed.f32')
    take={'effect':'test','start':start,'high':.78,'folder':tmp_path};out,rep=remix(a,layer,[take]);off=start*2000;end=off+n
    assert np.array_equal(out[:off],a[:off]) and np.array_equal(out[end:],a[end:])
    assert np.array_equal(out[off:off+9600],a[off:off+9600]) and np.array_equal(out[end-4800:end],a[end-4800:end]);assert np.mean(out[off+48000:off+96000])<.2 and rep[0]['gain']==1
    with pytest.raises(ValueError,match='overlapping'):remix(a,layer,[take,take])
    bad=dry.copy();bad[:1]=0;bad.tofile(tmp_path/'dry.f32');
    with pytest.raises(ValueError,match='mismatch'):remix(a,layer,[take])

def test_project_defaults_and_output_collision(tmp_path):
    r=tmp_path/'renderer';r.write_bytes(b'renderer fixture');m=tmp_path/'renderer.json';m.write_text(json.dumps({'renderer':'renderer','sha256':hashlib.sha256(r.read_bytes()).hexdigest(),'source_commit':'a'*40}));base=tmp_path/'base.mp4';base.touch();p=tmp_path/'job.json';p.write_text(json.dumps({'version':1,'base':'base.mp4','renderer_manifest':'renderer.json','cache':'cache','output_dir':'.','stem':'','quality':'hd'}));(tmp_path/'Skelliere-Audible-001.mp4').touch();cmd,out=command(p);assert out.name=='Skelliere-Audible-002.mp4' and '--stem' not in cmd and str(base) in cmd
    r.write_bytes(b'tampered');
    with pytest.raises(ValueError,match='digest'):load_project(p)
