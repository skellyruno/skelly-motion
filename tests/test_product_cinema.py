import os
from pathlib import Path
import numpy as np
import pytest
from studio_product_cinema import (performance_clock,take_index,camera_view,
    interpolate_box,source_pcm,MusicTake,load_cinema,NAMES,BOUNDARIES,capture_music)
from studio_product_editorial import probe,audio_hash


def test_native_shot_duration_and_exact_clock():
    c=performance_clock([(99/24,1.),(197/24,1.),(50/24,1.)]);assert c[2]==(100,196)
    assert c[0][0]==0 and c[-1][1]==720 and c[0][1]==50
    indexes=[take_index(k) for k in range(96)]
    assert indexes[0]==0 and indexes[-1]==118 and np.all(np.diff(indexes)>0)
    assert max(abs(np.arange(96)/24-np.array(indexes)/30))<1/30
    with pytest.raises(ValueError):take_index(96)
    with pytest.raises(ValueError):performance_clock([(0,float('nan'))])
    assert not any('spiral' in n or 'tape' in n for n in NAMES)


def test_uniform_camera_no_crop_oob():
    src=np.arange(64*96*3,dtype=np.uint8).reshape(64,96,3)
    np.testing.assert_array_equal(camera_view(src,(0,0,96,64),(96,64)),src)
    np.testing.assert_array_equal(camera_view(src,(6,8,48,32),(48,32)),src[8:40,6:54])
    with pytest.raises(ValueError):camera_view(src,(60,0,48,32),(48,32))
    with pytest.raises(ValueError):camera_view(src,(0,0,48,32),(40,40))
    with pytest.raises(ValueError):camera_view(src,(float('nan'),0,48,32),(48,32))
    assert interpolate_box((0,0,96,64),(12,8,48,32),.5)==(6.,4.,72.,48.)


def test_capture_hash_gate(tmp_path):
    p=tmp_path/'untrusted';p.write_bytes(b'not a renderer')
    with pytest.raises(ValueError,match='hash mismatch'):capture_music(p,p,'a'*64,'b'*40,tmp_path/'take')
    assert not (tmp_path/'take').exists()


def test_real_song_take_and_frames():
    source=os.environ.get('SKELL_R21_SOURCE');take=os.environ.get('SKELL_R21_TAKE');assets=os.environ.get('SKELL_R20_ASSETS')
    if not (source and take and assets):pytest.skip('explicit private native capture fixture')
    d=load_cinema(assets,source,take,'preview');assert isinstance(d.interaction,MusicTake)
    assert d.interaction.changed>=20 and d.interaction.difference>0
    np.testing.assert_array_equal(source_pcm(source),np.fromfile(Path(take)/'dry.f32',dtype='<f4'))
    assert d.interaction.focus(0).shape==(1324,490,3)
    assert not np.array_equal(d.interaction.focus(0),d.interaction.focus(60))
    for a,b in d.clock:
        for k in (a,(a+b)//2,b-1):assert d.frame(k).shape==(540,960,3)
    before=d.frame(139);d.frame(699);np.testing.assert_array_equal(before,d.frame(139))
    assert d.clock[2]==(100,196)


def test_complete_ad_and_proof():
    source=os.environ.get('SKELL_R21_SOURCE');ad=os.environ.get('SKELL_R21_MOVIE');proof=os.environ.get('SKELL_R21_PROOF')
    if not (source and ad and proof):pytest.skip('explicit completed media fixtures required')
    v,a=sorted(probe(ad),key=lambda s:s['codec_type'],reverse=True)
    assert (v['width'],v['height'],int(v['nb_read_frames']))==(1920,1080,720)
    assert float(v['duration'])==float(a['duration'])==30 and audio_hash(source)==audio_hash(ad)
    v,a=sorted(probe(proof),key=lambda s:s['codec_type'],reverse=True)
    assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,240)
    assert float(v['duration'])==float(a['duration'])==8


def test_workbench_command_and_overwrite_guard(tmp_path):
    import json
    from studio_product_cinema_workbench import build_command
    source=tmp_path/'source.mp4';source.write_bytes(b'fixture');take=tmp_path/'take';take.mkdir();(take/'performance-provenance.json').write_text('{}');output=tmp_path/'new.mp4'
    args=build_command(tmp_path,source,output,take,quality='preview');assert args[args.index('--interaction')+1]==str(take) and args[-2]=='--proof'
    renderer=tmp_path/'renderer';renderer.write_bytes(b'fixture');manifest=tmp_path/'renderer.json';manifest.write_text(json.dumps({'renderer':'renderer','sha256':'a'*64,'source_commit':'b'*40}))
    args=build_command(tmp_path,source,output,manifest,mode='capture',proof=False);assert args[args.index('--renderer')+1]==str(renderer) and '--proof' not in args
    output.touch()
    with pytest.raises(FileExistsError):build_command(tmp_path,source,output,take)


def test_workbench_refuses_unsealed_or_invalid_manifest(tmp_path):
    from studio_product_cinema_workbench import build_command
    source=tmp_path/'source.mp4';source.touch();take=tmp_path/'take';take.mkdir()
    with pytest.raises(ValueError,match='sealed'):build_command(tmp_path,source,tmp_path/'out.mp4',take)
    manifest=tmp_path/'renderer.json';manifest.write_text('{"renderer":"foo","sha256":"no","source_commit":"bar"}')
    with pytest.raises(ValueError,match='pin'):build_command(tmp_path,source,tmp_path/'out.mp4',manifest,mode='capture')
