import numpy as np
from studio_take_continuity import signature,boundary_metrics,shortlist,adjacent
from test_take_comparison_r31 import fixture
import studio_take_comparison as comparison


def test_boundary_metrics_distinguish_grade():
    f=np.full((8,54,96,3),80,np.uint8);bright=np.full_like(f,160)
    ref=signature(f[-3:]);neighbors=[('before',1,ref,['look'])]
    assert boundary_metrics(f,neighbors)[0]['luma_delta']==0
    assert boundary_metrics(bright,neighbors)[0]['luma_delta']>.3
    assert boundary_metrics(f,[])==[]


def test_shortlist_never_chooses_unqualified_or_breaks_ties():
    a=dict(id=1,quality=.8,black_ranges=[],still_ranges=[])
    b=dict(a,id=2,quality=.6);c=dict(a,id=3,still_ranges=[[0,2]])
    d=dict(a,id=4,quality=None)
    assert shortlist([a,b,c,d])['ids']==[1,2]
    assert shortlist([d])['ids']==[]


def test_actual_neighbor_review(tmp_path):
    b,a,v=fixture(tmp_path);shot=b['shots'][0]
    b['references'][0]['kind']='look'
    shot['start']=120;shot['end']=240
    previous=dict(shot,id=2,start=0,end=120,takes=[shot['takes'][0]],selected=1)
    b['shots'].insert(0,previous)
    assert len(adjacent(b,shot))==1
    r=comparison.compare(b,a,1,v)
    assert r['technical_shortlist']['ids']==[1]
    first,second=[t['boundary_continuity'][0] for t in r['takes']]
    assert first['shot']==2 and first['side']=='before'
    assert first['luma_delta']<second['luma_delta']
    assert shot['selected']==1
    previous['references']=[]
    assert not comparison.compare(b,a,1,v)['takes'][0]['boundary_continuity']


def test_shortlist_does_not_double_count_overlapping_flags():
    a=dict(id=1,quality=.8,black_ranges=[[0,2]],still_ranges=[[0,2]])
    b=dict(id=2,quality=.9,black_ranges=[],still_ranges=[[0,3]])
    c=dict(id=3,quality=float("nan"),black_ranges=[],still_ranges=[])
    assert shortlist([a,b,c])['ids']==[1]
