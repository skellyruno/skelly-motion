import numpy as np
import subprocess
from studio_quality_refine import refine_grade,relative_key
from studio_generation_campaign import plan
from test_generation_campaign_r35 import fixture
import studio_sequence_semantic as semantic


def test_refinement_reduces_damage_without_touching_clean():
    f=np.full((90,160,3),.45,np.float32);m=np.zeros(f.shape[:2],np.float32);m[20:70,40:120]=1
    dark=f*.05;out,used,gain=refine_grade(f,dark,m)
    assert used and gain>.05 and out[45,80].mean()>dark[45,80].mean() and np.array_equal(out[0],dark[0])
    assert refine_grade(f,f,m)[1]==0
    bright=np.full_like(f,1);out,used,gain=refine_grade(f,bright,m)
    assert used and gain>.05 and out.max()<1


def test_relative_key_requires_depth_and_protects_background():
    d=np.tile(np.linspace(0,1,160,dtype=np.float32),(90,1));m=np.zeros_like(d);m[:,40:120]=1
    k=relative_key(d,m);assert np.abs(k).max()<=.12 and not k[:,:40].any() and np.abs(k[:,50:110]).mean()>0
    assert relative_key(np.ones_like(d),m) is None


def test_campaign_budget_reaches_end_and_preserves_selections():
    b,rev,a,r,t=fixture();b['shots']=[dict(b['shots'][0],id=i+1,start=i*90,end=(i+1)*90) for i in range(12)]
    b['shots'][0]['selected']=1;r['direction']['shots']=[dict(shot=i+1,can_generate=True) for i in range(12)]
    p=plan(b,rev,a,r,t,direction='Slow camera',limit=3)
    assert [j['shot'] for j in p['jobs']]==[2,7,12] and p['frames']==270
    assert b['shots'][0]['selected']==1


def test_semantic_middle_frame_veto(tmp_path):
    p=tmp_path/'f.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=30:d=3','-c:v','libx264','-threads','1',str(p)],check=True)
    windows=[('a',p,0,60),('b',p,15,60)];phrases=[(1.,2.,'moon light')]
    def score(body,timeout):
        assert len(body['images'])==6
        return {'scores':[[25,10,25,18,18,18],[12]*6]}
    rows=semantic.match(windows,phrases,tmp_path,score,samples=3)
    assert not rows or rows[0]['asset']!='a'
    rows=semantic.match(windows,phrases,tmp_path,lambda *a,**k:{'scores':[[25,24,25,18,18,18],[12]*6]},samples=3)
    assert rows[0]['asset']=='a'


def test_fragment_recovery_requires_nearby_current_and_prior_support():
    import cv2 as cv
    from studio_quality_refine import fragment_support
    p=np.zeros((90,160),np.uint8);p[20:70,40:80]=1;p[42:47,85:90]=1;p[10:15,140:145]=1
    _,lab,stats,_=cv.connectedComponentsWithStats(p,8)
    ids=sorted(range(1,len(stats)),key=lambda j:-stats[j,cv.CC_STAT_AREA])
    prior=p.astype(np.float32);out,n=fragment_support(lab,ids,stats,prior)
    assert n==1 and out[44,87] and not out[12,142]
    assert fragment_support(lab,ids,stats,None)[1]==0


def test_retry_rejects_regression_and_keeps_immutable_output(tmp_path,monkeypatch):
    import studio_evolution as evo
    from studio_quality_refine import DEFECTS
    base=tmp_path/'base.mp4';base.write_bytes(b'fixture');target=tmp_path/'out.mp4'
    def attempt(base,at,n,outputs,w,h,**kwargs):
        cfg,path=outputs[0];strong=cfg['strength']>.8;path.write_bytes(b'primary' if strong else b'challenger')
        q={k:0 for k in DEFECTS};q.update(frames=n,detail_loss=8 if strong else 3)
        return [dict(technical_review=q,codec_review={'needs_review':False},matte_frames=24,original_emblem_frames=0,accent_frames=[])]
    monkeypatch.setattr(evo,'render_variants',attempt)
    layer=dict(at=0,length=24,mode='skelly_signature',strength=1.,adaptive_finish=True)
    report=evo.render(base,layer,target,160,90)
    assert target.read_bytes()==b'challenger' and report['automatic_retry']['accepted'] and layer['strength']==1.
    import pytest
    with pytest.raises(FileExistsError):evo.render(base,layer,target,160,90)
