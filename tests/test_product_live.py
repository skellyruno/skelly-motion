import os
import numpy as np
import pytest
from pathlib import Path
from studio_product_live import (NativePanel, load_native_assets, find_packs, LiveEditorial, InteractionTake, STORY, file_hash, capture_interaction)
from studio_product_editorial import probe,audio_hash


def synthetic_panel():
    rng=np.random.default_rng(20);base=rng.integers(0,256,(160,72,3),dtype=np.uint8);x,y,w,h=8,24,56,32
    start=base[y:y+h,x:x+w].copy();frames=[start.copy() for i in range(48)]
    for i,f in enumerate(frames):f[5:10,8:15]=i*5
    frames[0]=start
    return NativePanel(base,frames,(x,y,w,h))


def test_registered_motion_preserves_complete_controls():
    p=synthetic_panel();a=p.panel(0);b=p.panel(35)
    x,y,w,h=p.roi;mask=np.ones(a.shape[:2],bool);mask[y:y+h,x:x+w]=False
    np.testing.assert_array_equal(a[mask],b[mask]);assert not np.array_equal(a,b)
    np.testing.assert_array_equal(p.at(.31),p.panel(3));np.testing.assert_array_equal(p.at(5),p.panel(47))


def test_reject_frozen_or_wrong_registration():
    p=synthetic_panel()
    with pytest.raises(ValueError,match='lacks motion'):NativePanel(p.base,[p.frames[0]]*48,p.roi)
    with pytest.raises(ValueError,match='registration'):NativePanel(p.base,p.frames,(9,25,56,32))


def test_seek_and_clock():
    panels={key:synthetic_panel() for key in ('chorus','tune','demon','transient','exciter','drive','clip','doubler')}
    rack=np.zeros((1263,1890,3),np.uint8);pcm=np.zeros(480000,np.float32);d=LiveEditorial(rack,panels,pcm,'preview')
    assert d.clock[0][0]==0 and d.clock[-1][-1]==720 and len(d.clock)==len(STORY)
    f=d.frame(224);d.frame(691);np.testing.assert_array_equal(f,d.frame(224))
    for a,b in d.clock:
        for k in (a,(a+b)//2,b-1):assert d.frame(k).shape==(540,960,3)
    with pytest.raises(ValueError):d.frame(720)
    assert not any('reel' in name or 'tape' in name for name,_ in STORY)


def test_bad_pack_refused(tmp_path):
    with pytest.raises(ValueError,match='required'):find_packs(tmp_path)
    p=tmp_path/'x.zip';p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='unverified'):load_native_assets(p,p)


def test_renderer_hash_and_revision_gate(tmp_path):
    p=tmp_path/'fake-exe';p.write_bytes(b'not executable')
    with pytest.raises(ValueError,match='hash mismatch'):capture_interaction(p,'0'*64,tmp_path/'take')
    with pytest.raises(ValueError,match='revision marker'):capture_interaction(p,file_hash(p),tmp_path/'take')
    assert not (tmp_path/'take').exists()


def test_real_captures_and_interaction():
    directory=os.getenv('SKELL_R20_ASSETS');take=os.getenv('SKELL_R20_TAKE')
    if not directory or not take:pytest.skip('explicit real capture artifacts and native interaction required')
    rack,panels=load_native_assets(*find_packs(directory));assert rack.shape==(1263,1890,3);assert len(panels)==8
    assert min(p.score for p in panels.values())>.95
    for p in panels.values():assert len(p.frames)==48
    t=InteractionTake(take);assert t.value_range[1]-t.value_range[0]>.60 and t.changed>=20 and t.difference>0
    assert not np.array_equal(t.at(.1),t.at(2.1))


def test_final_movie():
    src=os.getenv('SKELL_R20_SOURCE');out=os.getenv('SKELL_R20_MOVIE')
    if not src or not out:pytest.skip('explicit encoded movie fixture required')
    streams=probe(out);v=next(s for s in streams if s['codec_type']=='video');a=next(s for s in streams if s['codec_type']=='audio')
    assert (v['width'],v['height'],int(v['nb_read_frames']))==(1920,1080,720)
    assert abs(float(v['duration'])-30)<.001 and abs(float(a['duration'])-30)<.001 and audio_hash(src)==audio_hash(out)
