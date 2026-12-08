import pytest
from studio_caption_delivery import layout_cues

def cue(a,b,t):return dict(start=a,end=b,text=t)

def test_text_and_input_preserved():
    a=[cue(0,1,'one plugin'),cue(1.1,2,'for the whole song')]
    r=layout_cues(a,5)
    assert len(r)==1 and ' '.join(r[0]['text'].split())=='one plugin for the whole song'
    assert a[0]['end']==1

def test_holds_never_cross_cut_or_next_cue():
    r=layout_cues([cue(0,0.5,'This is a very rapid phrase.'),cue(1,2,'next')],3,boundaries=[.6])
    assert r[0]['end']==.6
    r=layout_cues([cue(0,.5,'This is a very rapid phrase.'),cue(.8,1.2,'next')],3,width=18)
    assert r[0]['end']<=.8

def test_no_merge_over_cut():
    assert len(layout_cues([cue(0,1,'a'),cue(1.1,2,'b')],3,boundaries=[1.05]))==2

def test_balanced_wrap():
    r=layout_cues([cue(0,4,'This plugin has a library of different effects and presets.')],5)
    assert len(r[0]['text'].splitlines())==2 and max(map(len,r[0]['text'].splitlines()))<=40

@pytest.mark.parametrize('rows',[[cue(1,2,'a'),cue(1.5,3,'b')],[cue(1,5,'a')],[cue(float('nan'),1,'a')]])
def test_invalid_rejected(rows):
    with pytest.raises(ValueError):layout_cues(rows,4)
