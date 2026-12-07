import os, subprocess
import numpy as np
import cv2 as cv
import pytest
from studio_adaptive_finish import chroma_agreement,chroma_frame
from studio_scene_depth import TemporalDepth
from studio_scene_polish import behind_possible,animated_emblem
from studio_signature_finish import load_original
from studio_narrative_finish import focus_probability
from studio_final_review import isolated_ranges,compare_samples
from studio_quality_refine import campaign_order
from studio_sequence_semantic import cues,match


def test_chroma_transport_rejects_local_color_change():
    old=np.full((90,160,3),(0,0,255),np.uint8);new=old.copy();new[20:50,30:60]=(255,80,0)
    y,x=np.indices(old.shape[:2],dtype=np.float32)
    valid=chroma_agreement(chroma_frame(old),chroma_frame(new),x,y)
    assert not valid[20:50,30:60].any() and valid[0,0]
    class Model:
        def infer(self,f):return np.tile(np.linspace(0,1,f.shape[1],dtype=np.float32),(f.shape[0],1))
    tracker=TemporalDepth(Model());tracker.update(old)
    _,info=tracker.update(np.full_like(old,(255,80,0)))
    assert info['cut'] and not info['prior_used']


def test_depth_qualified_large_emblem_preserves_foreground():
    art=load_original();f=np.zeros((180,320,3),np.float32);m=np.zeros(f.shape[:2],np.float32);m[35:150,130:190]=1
    d=np.full(m.shape,.18,np.float32);d[m>0]=.85
    assert behind_possible(m,d) and not behind_possible(m,np.ones_like(m))
    large=animated_emblem(f.copy(),art,(0,1,0),1,'behind',1,m,d)
    corner=animated_emblem(f.copy(),art,(0,1,0),1,'left',1,m,d)
    assert np.count_nonzero(large)>np.count_nonzero(corner) and not large[m>0].any()
    assert not animated_emblem(f.copy(),art,(0,1,0),1,'behind',1,m,None).any()


def test_focus_inference_matches_low_light_assistance():
    p=np.zeros((100,160),np.float32);p[25:75,55:95]=.95;p[25:75,51:55]=.42
    f=np.full((200,320,3),20,np.uint8);support=p>0
    class Model:
        def probability(self,crop):
            assert crop.mean()>40
            h,w=crop.shape[:2];q=np.zeros((h,w),np.float32);q[round(h*.125):round(h*.875),round(w*.08):round(w*.875)]=.95;return q
    out,used=focus_probability(Model(),f,p,support)
    assert used and np.array_equal(out[p>.78],p[p>.78])


def test_relative_full_movie_flags_only_isolated_effects():
    state={'layers':[{'id':'a','kind':'editorial','at':0,'length':120,'adaptive_finish':True},{'id':'t','kind':'title','at':45,'length':30}], 'transitions':[]}
    ranges=isolated_ranges(state);assert ranges==[('a',[(8,37),(83,112)])]
    source=np.full((16,36,64,3),150,np.uint8);out=source.copy();out[2:5]=30;out[6:10]=255;out[12:15]=25
    r=compare_samples(source,out,ranges);row=r['layers'][0]
    assert len(row['darkened_ranges'])==2 and not row['added_clipping_ranges']
    dark=np.full_like(source,10);assert not compare_samples(dark,dark,ranges)['layers'][0]['darkened_ranges']


def test_budget_repair_prefers_more_affordable_jobs():
    rows=[(dict(shot=i,frames=90,action='generate'),95 if i==0 else 30,i*90) for i in range(8)]
    preferred=campaign_order(rows,3,budget=100)
    assert sum(r[1] for r in preferred[:3])<=100 and all(r[0]['shot']!=0 for r in preferred[:3])
    assert len(preferred)==8
    # Ordinary allocation retains the original beginning/middle/end spread.
    assert [r[0]['shot'] for r in campaign_order(rows,3,budget=1000)[:3]]==[0,3,7]


def test_semantic_phrase_filter_and_punctuation(tmp_path):
    words=[dict(start=i*5.,end=i*5.+1,text='moon light.') for i in range(50)]
    picked=cues(words,eligible=lambda a,b:a>=150)
    assert len(picked)==16 and picked[0][0]==150 and picked[-1][0]==245
    p=tmp_path/'f.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=30:d=3','-c:v','libx264','-threads','1',str(p)],check=True)
    windows=[('a',p,0,60),('b',p,15,60)];phrases=[(1.,2.,'moon light!'),(5.,6.,'Moon light')]
    r=match(windows,phrases,tmp_path,lambda *a,**k:{'scores':[[25,24,25,18,18,18]]*2+[[12]*6]},samples=3)
    assert len(r)==2 and all(x['asset']=='a' for x in r)


@pytest.mark.skipif(not os.environ.get('SKELLYMOTION_OBJECT_MODELS'),reason='optional pinned model not installed')
def test_neural_boundary_review_actual_decoded_frames(tmp_path):
    from test_take_comparison_r31 import fixture
    import studio_take_comparison as comparison
    b,a,v=fixture(tmp_path);shot=b['shots'][0];b['references'][0]['kind']='location';shot['start']=120;shot['end']=240
    b['shots'].insert(0,dict(shot,id=2,start=0,end=120,takes=[shot['takes'][0]],selected=1))
    r=comparison.compare(b,a,1,v)['appearance'];assert r['status']=='sampled'
    first,second=[t['scene_boundaries'][0] for t in r['takes']]
    assert first['median']>second['median'] and first['shared_references']==['ref']
    assert shot['selected']==1


def test_real_encoded_relative_review(tmp_path,monkeypatch):
    from test_evolution_r59 import fixture
    import studio_sequence as seq
    import studio_sequence_render as renderer
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);s=seq.Store(tmp_path,a)
    s.mutate(0,{'op':'put','layer':{'id':'signature','kind':'editorial','mode':'skelly_signature','at':0,'length':120,'subject':False,'adaptive_finish':True}})
    p=tmp_path/'movie.mp4';r=renderer.render(s.snapshot(1),a,p,width=160,height=90)
    assert p.is_file() and r['review']['audio_packet_clock_verified']
    relative=r['final_picture_review']['source_relative'];assert relative['samples']>8 and relative['layers'][0]['id']=='signature'
