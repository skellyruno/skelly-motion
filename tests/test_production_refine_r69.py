import copy
import subprocess
import numpy as np
import pytest
import cv2 as cv
import studio_evolution as evo
from studio_quality_refine import DEFECTS,linear_key
from studio_adaptive_finish import ShotReview,cut_sample,color_cut
from studio_generation_campaign import plan
from test_horror_r46 import fixture as horror_fixture
from test_evolution_r59 import fixture
import studio_sequence as seq
import studio_sequence_render as renderer
import studio_sequence_semantic as semantic


def test_authored_campaign_resume_order_and_provenance():
    args=horror_fixture();original=copy.deepcopy(args)
    p=plan(*args,direction='Slow camera',creative_profile='rural_horror',limit=6)
    assert args==original and len(p['jobs'])>=2
    first=p['jobs'][0]['shot'];args[0]['shots'][first-1]['selected']=1
    q=plan(*args,direction='Slow camera',creative_profile='rural_horror',limit=6)
    assert p['jobs'][1]['campaign_key']==q['jobs'][0]['campaign_key']


def test_same_luma_chromatic_cut_resets_matte_and_review():
    f=np.full((90,160,3),(0,0,255),np.uint8)
    g=np.full_like(f,(255,80,0))
    assert abs(float(cv.cvtColor(f,cv.COLOR_BGR2GRAY).mean())-float(cv.cvtColor(g,cv.COLOR_BGR2GRAY).mean()))<5
    assert color_cut(cut_sample(f),cut_sample(g))
    r=ShotReview();r.observe(f,None);assert r.observe(g,None)['cut']
    class Model:
        def probability(self,frame):
            h,w=frame.shape[:2];p=np.zeros((h,w),np.float32);p[h//4:3*h//4,w//4:3*w//4]=.95;return p
    matte=evo.Matte(Model(),[0,0,1,1],focused=True)
    matte.update(f);matte.update(g)
    assert matte.cuts==1 and matte.fresh==2 and matte.warped==0


def test_linear_key_preserves_background_and_highlights():
    f=np.full((90,160,3),.5,np.float32);f[:,100:]=.98
    key=np.full(f.shape[:2],.12,np.float32);key[:,:40]=0
    result=linear_key(f,key,1.)
    assert np.array_equal(result[:,:40],f[:,:40])
    assert result[:,50:90].mean()>f[:,50:90].mean()
    assert result[:,100:].max()<1.01
    assert np.array_equal(linear_key(f,np.full(key.shape,np.nan),1.),f)


def test_optional_retry_failure_keeps_primary_and_does_not_mask_cancellation(tmp_path,monkeypatch):
    base=tmp_path/'base.mp4';base.write_bytes(b'source')
    layer=dict(at=0,length=24,mode='skelly_signature',strength=1.,adaptive_finish=True)
    q={k:0 for k in DEFECTS};q.update(frames=24,detail_loss=8)
    report=dict(technical_review=q,codec_review={'needs_review':False},matte_frames=24,original_emblem_frames=0,accent_frames=[])
    def attempt(base,at,n,outputs,w,h,**kw):
        cfg,path=outputs[0]
        if cfg['strength']<.8:raise RuntimeError('optional encoder error')
        path.write_bytes(b'primary');return [report]
    monkeypatch.setattr(evo,'render_variants',attempt)
    target=tmp_path/'out.mp4';r=evo.render(base,layer,target,160,90)
    assert target.read_bytes()==b'primary' and r['automatic_retry']['failure']=='RuntimeError' and not r['automatic_retry']['accepted']
    class Cancelled(Exception):pass
    def cancelled(base,at,n,outputs,w,h,**kw):
        if outputs[0][0]['strength']<.8:raise Cancelled()
        return attempt(base,at,n,outputs,w,h,**kw)
    monkeypatch.setattr(evo,'render_variants',cancelled)
    target=tmp_path/'cancel.mp4'
    with pytest.raises(Cancelled):evo.render(base,layer,target,160,90)
    assert not target.exists()
    def changed(base,at,n,outputs,w,h,**kw):
        if outputs[0][0]['strength']<.8:
            base.write_bytes(b'changed source');raise RuntimeError('failure after change')
        return attempt(base,at,n,outputs,w,h,**kw)
    monkeypatch.setattr(evo,'render_variants',changed)
    with pytest.raises(ValueError,match='source changed'):evo.render(base,layer,target,160,90)
    assert not target.exists()


def test_semantic_temporal_rival_veto(tmp_path):
    p=tmp_path/'f.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=30:d=3','-c:v','libx264','-threads','1',str(p)],check=True)
    windows=[('a',p,0,60),('b',p,15,60)];phrases=[(1.,2.,'moon light')]
    assert not semantic.match(windows,phrases,tmp_path,lambda *a,**k:{'scores':[[25,24,25,18,29,18],[12]*6]},samples=3)
    rows=semantic.match(windows,phrases,tmp_path,lambda *a,**k:{'scores':[[25,24,25,18,22,18],[12]*6]},samples=3)
    assert rows[0]['temporal_margin']==2


def test_actual_final_movie_review(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);store=seq.Store(tmp_path,a)
    store.mutate(0,{'op':'put','layer':{'id':'signature','kind':'editorial','mode':'skelly_signature','at':0,'length':120,'subject':False,'adaptive_finish':True,'original_emblem':True}})
    out=tmp_path/'movie.mp4';report=renderer.render(store.snapshot(1),a,out,width=160,height=90)
    review=report['final_picture_review']
    assert out.is_file() and report['review']['audio_packet_clock_verified']
    assert review['samples']==16 and review['frames']==120 and review['editorial']['reviewed_shots']==1
    assert review['editorial']['shot_frames']==120
