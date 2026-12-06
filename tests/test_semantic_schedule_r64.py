from studio_semantic_schedule import select


def row(key,at,n,score):
    return dict(asset=key,start=(at+6)/30,length=n,offset=0,competitor_margin=score,negative_margin=1.,cue_margin=1.)


def test_global_coverage_beats_greedy():
    rows=[row('a',90,90,8),row('b',45,60,2),row('c',130,60,2)]
    chosen=select(rows,300,[])
    assert [r['asset'] for _,r in chosen]==['b','c']
    assert not select(rows,300,[(0,300)])


def test_unique_source_and_limit():
    rows=[row('a',30,30,2),row('a',90,30,4),row('b',150,30,3)]
    assert [at for at,_ in select(rows,240,[])]==[90,150]
    assert [at for at,_ in select(rows,240,[],1)]==[90]
    assert select(rows,240,[],0)==[]


def test_alternate_lead_recovers_protected_cue():
    # Nominal starts at 90, but its 6-frame guard overlaps [0,90).
    rows=[row('a',90,30,2)]
    chosen=select(rows,200,[(0,90)])
    assert len(chosen)==1 and chosen[0][0]==96
    assert chosen[0][0]<=round(rows[0]['start']*30)<chosen[0][0]+30
