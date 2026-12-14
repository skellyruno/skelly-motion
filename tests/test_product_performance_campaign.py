"""Synthetic unit fixtures test contracts only; not native UI or DSP evidence."""
import hashlib,json,csv
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from studio_product_performance_campaign import (EFFECTS,FRAMES,SAMPLES,band_features,musical_plan,validate_plan,
    segment,roi_camera,verify_take,select_takes,candidate_profiles,renderer_manifest,source_audio,preflight)
from studio_product_campaign_workbench import commands

def signal():
    t=np.arange(SAMPLES)/48000.;x=(.17*np.sin(t*2*np.pi*100)*(1+.8*np.sin(t*2*np.pi*3))+.06*np.sin(t*2*np.pi*900)*(1+.8*np.cos(t*2*np.pi*5))).astype('<f4')
    return np.c_[x,-x].astype('<f4')

def test_stereo_features_and_musical_motion():
    a=signal();assert band_features(a).shape==(3,2,120)
    low=musical_plan(a,EFFECTS[0]);mid=musical_plan(a,EFFECTS[1]);assert np.ptp(low)>.05 and not np.array_equal(low,mid)
    assert np.array_equal(low,musical_plan(a,EFFECTS[0]));assert max(abs(np.diff(low)))<=.090001
    assert np.all((low>=.1)&(low<=.9))

def test_plan_rejections():
    for bad in (np.ones(120)*.5,np.r_[np.zeros(119),1],np.ones(119),np.r_[np.ones(119)*.5,np.nan]):
        with pytest.raises(ValueError):validate_plan(bad)
    with pytest.raises(ValueError):musical_plan(np.zeros((SAMPLES,2)),EFFECTS[0])

def test_segment_exact_samples():
    a=np.tile(signal(),(8,1))[:30*48000];s=segment(a,96);assert np.array_equal(s,a[192000:384000]);assert s.flags.c_contiguous
    with pytest.raises(ValueError):segment(a,625)
    with pytest.raises(ValueError):segment(a,True)

def test_camera_includes_entire_control_even_at_edge():
    for r in ((0,0,100,100),(390,1200,100,124),(190,500,100,100)):
        x,y,w,h=roi_camera(r,(490,1324));a,b,c,d=r
        assert x<=a and y<=b and x+w>=a+c-1e-9 and y+h>=b+d-1e-9 and x+w<=490+1e-9 and y+h<=1324+1e-9
        assert w/h==pytest.approx(4/3)
    with pytest.raises(ValueError):roi_camera((0,0,600,10),(490,1324))

def test_select_distinct_and_nonoverlap():
    def take(t,start,score):return {'metadata':{'type':t},'start_frame':start,'visual_score':score}
    result=select_takes([take(2,96,.8),take(2,192,.9),take(6,192,.5),take(31,288,.7),take(44,150,.2)])
    assert [(x['metadata']['type'],x['start_frame']) for x in result]==[(2,96),(6,192),(31,288)]

def test_catalog_profile_selection():
    rows=[{'type':6,'knob':1,'effect':'Skell Twin Chorus','label':'Depth','default':.5,'category':3}, {'type':57,'knob':2,'effect':'Skellay','label':'Feedback','default':.35,'category':3},{'type':57,'knob':5,'effect':'Skellay','label':'Mix','default':.25,'category':3}]
    p=candidate_profiles(rows);assert [(e.type,e.knob) for e in p]==[(6,1),(57,5)] and p[-1].center==.3

def test_pinned_renderer_and_gui_commands(tmp_path):
    r=tmp_path/'renderer';r.write_bytes(b'test fixture');m=tmp_path/'manifest.json';m.write_text(json.dumps({'renderer':'renderer','sha256':hashlib.sha256(r.read_bytes()).hexdigest(),'source_commit':'a'*40}));s=tmp_path/'in.mp4';s.touch()
    assert renderer_manifest(m)[0]==r
    j=commands(s,m,tmp_path/'takes',tmp_path/'out.mp4','five');assert len(j)==2 and 'record' in j[0] and 'export' in j[1]
    r.write_bytes(b'changed')
    with pytest.raises(ValueError):renderer_manifest(m)

def test_take_contract_rejects_tamper(tmp_path):
    a=signal();v=musical_plan(a,EFFECTS[0]);wet=(a*.5).astype('<f4');a.tofile(tmp_path/'dry.f32');wet.tofile(tmp_path/'processed.f32')
    changes=[0];old=None
    for i in range(120):
        # Artificial tiny fixtures solely for unit test of pixel verification.
        img=np.zeros((96,64,3),np.uint8);img[16:48,16:48,0]=i
        if i:changes.append(256)
        Image.fromarray(img).save(tmp_path/f'focus-{i:04d}.png')
    for n in ('first','last'):Image.new('RGB',(3840,2566)).save(tmp_path/f'context-{n}.png')
    m={'version':1,'type':2,'knob':0,'scale':2,'fps':30,'frames':120,'sample_rate':48000,'focus':[64,96],'context':[3840,2566],'control':[16,16,32,32],'changed_frames':119,'peak':float(np.max(abs(wet))),'difference_energy':float(np.sum((wet.astype('f8')-a)**2)),'latency':0}
    (tmp_path/'take.json').write_text(json.dumps(m))
    with (tmp_path/'events.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','sample','requested','readback','changed_pixels']);w.writerows((i,i*1600,v[i],v[i],changes[i]) for i in range(120))
    assert verify_take(tmp_path,a,v,type_id=2,knob=0,scale=2)['visual_score']>0
    Image.new('RGB',(64,96)).save(tmp_path/'focus-0060.png') # still a valid PNG, wrong motion
    # It changes pixels at the same count; force an identical predecessor instead.
    (tmp_path/'focus-0060.png').write_bytes((tmp_path/'focus-0059.png').read_bytes())
    with pytest.raises(ValueError,match='pixel-change'):verify_take(tmp_path,a,v,type_id=2,knob=0,scale=2)
    (tmp_path/'focus-0060.png').unlink()
    with pytest.raises(ValueError,match='incomplete'):verify_take(tmp_path,a,v,type_id=2,knob=0,scale=2)
