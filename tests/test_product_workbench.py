import hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import studio_product_workbench as w
from studio_product_lettering import build_header,composite_header,crop_150,MODULES


def job(tmp_path,monkeypatch):
    data={k:str(tmp_path/k) for k in w.FIELDS}
    for k in ('captures','cache'):Path(data[k]).mkdir()
    for k in ('base','art','soundtrack','hires','sans','serif'):Path(data[k]).write_bytes(k.encode())
    data['output']=str(tmp_path/'out.mp4');Path(data['clock']).write_text('[[0,360],[360,720]]')
    data.update(version=1,shots=[1],base_sha=w.digest(data['base']),native_limit=960,lettering=True,require_gpu=False)
    p=tmp_path/'job.json';p.write_text(json.dumps(data));monkeypatch.setattr(w,'probe',lambda *_:({'width':960,'height':540,'nb_read_frames':'720','avg_frame_rate':'24/1'},{}))
    return p,data


def test_manifest_and_no_overwrite(tmp_path,monkeypatch):
    p,data=job(tmp_path,monkeypatch);a=w.load_job(p);assert a.shot_clock==((0,360),(360,720));assert a.shots==[1]
    a.output.write_bytes(b'old')
    with pytest.raises(FileExistsError):w.load_job(p)
    a.output.unlink();a.base.write_bytes(b'changed')
    with pytest.raises(ValueError,match='digest mismatch'):w.load_job(p)


def test_reject_malformed_settings(tmp_path,monkeypatch):
    p,data=job(tmp_path,monkeypatch)
    for key,value in [('shots',[True]),('shots',[1,1]),('shots',[2]),('native_limit',999),('lettering',1),('require_gpu','true'),('base_sha','bad')]:
        p.write_text(json.dumps(dict(data,**{key:value})))
        with pytest.raises(ValueError):w.load_job(p)


def test_gpu_reporting():
    assert w.classify_gpu({'driver':'llvmpipe (LLVM 20)'})=='software'
    assert w.classify_gpu({'driver':'ANGLE SwiftShader NVIDIA'})=='software'
    assert w.classify_gpu({'driver':'NVIDIA RTX 4090'})=='hardware-reported'
    assert w.classify_gpu({'driver':'unknown'})=='unknown'


def test_lettering_rejects_invalid_or_absent_evidence():
    with pytest.raises(ValueError):build_header(np.zeros((10,10,3),np.uint8),0,[],[])
    with pytest.raises(ValueError,match='missing native'):build_header(np.zeros((993,368,3),np.uint8),1,[],[])

@pytest.mark.skipif(not all(os.environ.get(k) for k in ('SKELL_HIRES_CAPTURE','SKELL_HEADER_SANS','SKELL_HEADER_SERIF')),reason='requires genuine assets and locally licensed fonts')
def test_actual_native_header_evidence():
    from PIL import Image
    raw=np.array(Image.open(os.environ['SKELL_HIRES_CAPTURE']).convert('RGB'))
    fonts=([os.environ['SKELL_HEADER_SANS']],[os.environ['SKELL_HEADER_SERIF']]);scores=[]
    for j,rect in enumerate(MODULES):
        panel=crop_150(raw,rect);s,l,m,r=build_header(panel,j,*fonts,scale=2)
        assert np.array_equal(s[m==0],panel[m==0]);assert not m[122:].any();assert l.shape==(244,panel.shape[1]*2,4)
        result=composite_header(s,l,2);assert result.shape==(1986,panel.shape[1]*2,3)
        assert r[0]['text']=='SKELL';scores.extend(x['score'] for x in r)
    assert min(scores)>.5
