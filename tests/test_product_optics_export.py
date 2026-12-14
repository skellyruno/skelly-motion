import numpy as np
import pytest
from studio_product_optics import TurnedMetal
from studio_product_optics_export import FastTurnedMetal, FrameCache


def test_fast_material_parity():
    old,new=TurnedMetal(256),FastTurnedMetal(256)
    for yaw,pitch,angle in [(-.38,.1,0),(.35,-.1,42),(.0,0,180),(-.8,.4,-99)]:
        delta=np.abs(old.render(yaw,pitch,angle).astype(np.int16)-new.render(yaw,pitch,angle))
        assert delta.max()<=1 and delta.mean()<.001
    with pytest.raises(ValueError):new.render(float('nan'),0)


def test_cache_resume_corruption_and_identity(tmp_path):
    calls=[]
    def render(i):calls.append(i);return np.full((16,32,3),i,np.uint8)
    a=FrameCache(tmp_path,{'version':1},32,16,4)
    assert a.get(2,render).mean()==2
    b=FrameCache(tmp_path,{'version':1},32,16,4)
    assert b.get(2,render).mean()==2 and calls==[2]
    (b.path/'000002.rgb').write_bytes(b'broken')
    assert b.get(2,render).mean()==2 and calls==[2,2]
    c=FrameCache(tmp_path,{'version':2},32,16,4)
    c.get(2,render);assert calls==[2,2,2]
    with pytest.raises(IndexError):c.get(4,render)
    with pytest.raises(ValueError):c.get(0,lambda i:np.zeros((1,1),np.uint8))
    assert not (c.path/'000000.rgb').exists()
