import numpy as np
import cv2 as cv
from studio_scene_polish import continuity_ok,safe_grade,graphic_plate,graphic_position,composite_plate,animated_emblem,compare_reports
from studio_evolution import Direction,render_variants
from studio_signature_finish import load_original
from test_evolution_r59 import fixture


def test_visibility_and_spatial_guard():
    a=np.zeros((90,160),np.float32);a[20:70,30:80]=1
    assert continuity_ok(a,a) and not continuity_ok(a,np.roll(a,80,1))
    src=np.full((90,160,3),.4,np.float32);styled=src*.2
    out,recovery=safe_grade(src,styled,a,.8)
    assert recovery>.9 and out[40,40].mean()>.33 and out[0,0].mean()<out[40,40].mean()
    out,_=safe_grade(src,np.full_like(src,1.3),a,.8);assert out.max()<=1


def test_graphics_and_original_animation():
    f=np.zeros((360,640,3),np.float32);m=np.zeros(f.shape[:2],np.float32);m[200:360,:320]=1
    plate=graphic_plate(640,360,'SKELLY AFTER DARK','SIGNATURE',(.1,.86,.27));assert plate is not None and plate.shape[0]<100
    x,y=graphic_position(f,plate,m);assert x>=320 or y<200
    out=composite_plate(f.copy(),plate,(x,y),1);assert out.max()>.8
    art=load_original();early=animated_emblem(f.copy(),art,(0,1,0),1,'center',0);late=animated_emblem(f.copy(),art,(0,1,0),1,'center',1)
    assert np.count_nonzero(late)>np.count_nonzero(early)
    assert not animated_emblem(f.copy(),art,(0,1,0),1,'left',1,np.ones_like(m)).any()


def test_actual_render_variants_evidence(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);outs=[({'mode':mode,'subject':False,'adaptive_finish':True,'heading':'SKELLY','original_emblem':True},tmp_path/(mode+'.mp4')) for mode in ('skelly_signature','liquid_chrome')]
    results=render_variants(a['source']['path'],0,48,outs,160,90)
    assert all(r['original_emblem_frames']>0 and r['codec_review']['samples'] for r in results)
    assert results[0]['variant_comparison']==results[1]['variant_comparison']
    assert results[0]['variant_comparison']['technical_candidates']


def test_chrome_adaptive_preserves_more_performer_detail():
    rng=np.random.default_rng(3);f=rng.integers(25,180,(90,160,3),dtype=np.uint8);a=np.zeros(f.shape[:2],np.float32);a[10:80,45:115]=1
    old=Direction(dict(mode='liquid_chrome',strength=1),160,90,180)
    new=Direction(dict(mode='liquid_chrome',strength=1,adaptive_finish=True),160,90,180)
    x=old.frame(f,a,62);y=new.frame(f,a,62)
    assert np.abs(y.astype(float)-f)[a>0].mean()<np.abs(x.astype(float)-f)[a>0].mean()


def test_no_duplicate_branding_and_portrait_analysis_budget():
    from studio_evolution import Matte
    p=graphic_plate(640,360,'SKELLY AFTER DARK','SKELLY / AFTER DARK',(.1,.86,.27))
    q=graphic_plate(640,360,'SKELLY AFTER DARK','SIGNATURE',(.1,.86,.27))
    assert p.shape[0]<q.shape[0]
    class Model:
        def probability(self,f):
            assert max(f.shape[:2])<=320
            return np.zeros(f.shape[:2],np.float32)
    assert not Matte(Model(),[0,0,1,1]).update(np.zeros((960,160,3),np.uint8)).any()
