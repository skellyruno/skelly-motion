import json, os
from pathlib import Path
import numpy as np
import pytest
from studio_plugin_refined_campaign import remix_take,stage_audio,validate_take,RefinedDirector

def test_latency_alignment_and_edges():
    n=192000; t=np.arange(n)/48000
    layer=np.stack((.04*np.sin(2*np.pi*231*t),.05*np.sin(2*np.pi*231*t)),axis=1).astype('float32')
    backing=np.full_like(layer,.2);original=layer+backing
    wet=np.zeros_like(layer);wet[1376:]=layer[:-1376]*2
    result,report=remix_take(original,{'dry':layer,'wet':wet,'meta':{'latency':1376}})
    assert np.array_equal(result[:1],original[:1]) and np.array_equal(result[-1376:],original[-1376:])
    assert np.allclose(result[24000:120000],original[24000:120000]+layer[24000:120000],atol=1e-7)
    assert report['delta_gain']==1 and report['difference_energy']>0

def test_invalid_latency():
    a=np.ones((192000,2),dtype='float32')*.1
    with pytest.raises(ValueError):remix_take(a,{'dry':a,'wet':a,'meta':{'latency':-1}})

def test_aba_uses_same_gain_and_original():
    a=np.full((192000,2),.1,np.float32);b=np.full_like(a,.2);x=stage_audio(a,b)
    assert np.array_equal(x[:192000],x[384000:])
    assert np.array_equal(x[192000+576:384000-576],b[576:-576])
    assert x.shape==(576000,2) and x.max()==.2

def test_reject_nonfinite_audio():
    a=np.zeros((192000,2),np.float32);b=a.copy();b[3]=float('nan')
    with pytest.raises(ValueError):stage_audio(a,b)
    with pytest.raises(ValueError):remix_take(a,{'dry':a,'wet':b,'meta':{'latency':0}})

def test_open_macro_and_control_layout():
    # Synthetic geometry fixture only. Real capture inspection is a separate gate.
    panel=np.full((1324,490,3),80,np.uint8);d=RefinedDirector((960,540))
    a=d.open_macro(panel,0);b=d.open_macro(panel,41)
    assert a.shape==(540,960,3) and np.any(a!=b)
    for i,boxes in enumerate(([[24,846,146,192],[170,846,146,192]],[[24,532,220,230],[244,532,220,230],[244,770,220,230]],[[24,532,220,230],[244,532,220,230],[244,770,220,230]])):
        x=d.multi(i,panel,boxes,.5,1,True);y=d.multi(i,panel,boxes,.5,0,True)
        assert x.shape==(540,960,3) and np.any(x!=y)

def test_real_multicontrol_take():
    path=os.environ.get('SKELL_MULTICONTROL_TEST_ROOT')
    if not path:pytest.skip('optional real native evidence')
    root=Path(path);entries=json.loads((root/'plans.json').read_text());assert len(entries)==3
    for e in entries:
        t=validate_take(root,e);assert min(t['counts'])>=4
        assert t['dry'].shape==(192000,2) and t['wet'].shape==t['dry'].shape

def test_gesture_contract():
    from studio_plugin_refined_campaign import gestures
    a=list(gestures());assert len(a)==3
    for entry,p in a:
        assert p.shape==(120,len(entry['keys'])) and np.min(p)>=.1 and np.max(p)<=.9
        assert np.max(abs(np.diff(p,axis=0)))<=.06
        for col in p.T:
            d=np.diff(col);s=np.sign(d[abs(d)>1e-10]);assert np.count_nonzero(s[1:]!=s[:-1])<=1
