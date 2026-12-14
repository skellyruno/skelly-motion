import numpy as np
from studio_narrative_finish import focus_probability,narrative,atmosphere,repair_detail
from studio_sequence_semantic import cues
from studio_sequence_film_schedule import protected_intervals
from studio_evolution import render_variants
from test_evolution_r59 import fixture


def test_focused_second_pass_preserves_core():
    p=np.zeros((100,160),np.float32);p[25:75,55:95]=.95;p[25:75,51:55]=.42
    f=np.zeros((200,320,3),np.uint8);support=p>0
    class Model:
        def probability(self,crop):
            h,w=crop.shape[:2];q=np.zeros((h,w),np.float32);q[round(h*.125):round(h*.875),round(w*.08):round(w*.875)]=.95;return q
    out,used=focus_probability(Model(),f,p,support)
    assert used and np.array_equal(out[p==0],p[p==0]) and np.array_equal(out[p>.78],p[p>.78])
    class Wrong:
        def probability(self,crop):return np.zeros(crop.shape[:2],np.float32)
    out,used=focus_probability(Wrong(),f,p,support);assert not used and np.array_equal(out,p)


def test_full_song_cues_cover_ending():
    words=[{'start':i*5.,'end':i*5.+1,'text':'moon light.'} for i in range(50)]
    rows=cues(words);assert len(rows)==16 and rows[0][0]==0 and rows[-1][0]==245
    assert max(b[0]-a[0] for a,b in zip(rows,rows[1:]))<=20


def test_protect_every_picture_layer():
    state={'base':{'pieces':[]},'transitions':[],'layers':[{'kind':kind,'at':i*100,'length':80} for i,kind in enumerate(('visual','tracked','participant','editorial','title','music'))]}
    assert protected_intervals(state,[])==[(i*100,i*100+80) for i in range(5)]


def test_story_arc_and_relative_atmosphere():
    shots=[dict(start=i*60,end=(i+1)*60,section=1) for i in range(4)]
    lines=[dict(start=0,end=50,text='Moon light'),dict(start=120,end=170,text='moon LIGHT')]
    r=narrative(shots,[dict(id=1,activity=.8)],lines,240)
    assert r['coverage_frames']==240 and r['motifs']==1
    assert [s['narrative_role'] for s in shots]==['establish','reveal','reprise','resolve']
    assert shots[0]['lyric_motif']==shots[2]['lyric_motif']
    q=atmosphere(np.array([0.,.5,1.]));assert q[0]==0 and 0<q[1]<q[2]<1


def test_detail_repair_is_gated():
    rng=np.random.default_rng(3);f=rng.random((90,160,3),dtype=np.float32);m=np.zeros(f.shape[:2],np.float32);m[15:75,30:130]=1
    flat=np.full_like(f,.5);out,used=repair_detail(f,flat,m)
    assert used and np.array_equal(out[0],flat[0]) and out[20:70,40:120].std()>0
    assert repair_detail(f,f,m)[1] is False and repair_detail(f,flat,None)[1] is False


def test_actual_adaptive_render(tmp_path,monkeypatch):
    monkeypatch.delenv('SKELLYMOTION_PERFORMER_MODELS',raising=False)
    a=fixture(tmp_path);out=tmp_path/'adaptive.mp4'
    result=render_variants(a['source']['path'],0,24,[({'mode':'skelly_signature','subject':False,'adaptive_finish':True,'original_emblem':True},out)],160,90)[0]
    assert out.is_file() and result['original_emblem_frames']>0 and len(result['codec_review']['samples'])==3
    assert result['foreground_detail_repairs']==0 and result['subject_evidence']['focused_refinements']==0


def test_reprise_requires_new_occurrence_and_shot_budget():
    from studio_narrative_finish import shot_order
    shots=[dict(start=i*60,end=(i+1)*60,section=1) for i in range(10)]
    lines=[dict(start=0,end=180,text='moon light'),dict(start=420,end=480,text='moon light')]
    narrative(shots,[dict(id=1,activity=.2)],lines,600)
    assert shots[1]['narrative_role']!='reprise' and shots[7]['narrative_role']=='reprise'
    assert [s['start'] for s in shot_order(shots,3)[:3]]==[0,240,540]


def test_reference_transition_evidence(tmp_path):
    from test_production_campaign_r33 import fixture as board_fixture
    from studio_production_campaign import campaign
    board,state,assets,review=board_fixture(tmp_path)
    rows=campaign(board,state,assets,review)['reference_transitions']
    assert dict(before=1,after=2,kind='character',status='shared',shared=['hero']) in rows
    assert dict(before=2,after=3,kind='character',status='missing_assignment',shared=[]) in rows
    assert board['shots'][1]['selected']==1


def test_cutaways_span_song_and_preserve_existing_editorial():
    from studio_cinematic_music import cutaway_actions
    shots=[dict(start=i*60,end=(i+1)*60,framing='wide',review_lyric_split=False) for i in range(10)]
    result=dict(shots=shots,timeline_start=0,lyrics=[dict(start=60,end=90,text='moon light')],effect_frames=[[1.,0.,0.,0.]]*600)
    state=dict(base={'frames':600},layers=[dict(id='existing',kind='editorial',at=0,length=60)],transitions=[])
    assets={k:dict(duration=10,has_video=True) for k in ('a','b')}
    rows=cutaway_actions(result,state,assets)
    assert [x['layer']['at'] for x in rows]==[60,540]
    assert state['layers'][0]['id']=='existing'
