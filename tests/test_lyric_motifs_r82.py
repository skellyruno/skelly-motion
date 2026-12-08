import numpy as np
from studio_impact_words import choose
from studio_cinematic_captions import words_on_clock,build
from studio_scene_words import corroborate_words,select,SceneWords


def timed(text,start,**kw):
    return dict(text=text,start=start,end=start+.18,**kw)


def test_recurring_hook_outranks_rare_word_and_keeps_spoken_onsets():
    words=[timed('extraordinary',.5),timed('feel',3),timed('the',3.2),timed('pain',3.4),timed('yeah',5),timed('yeah',6),timed('feel',8),timed('the',8.2),timed('pain',8.4),timed('Skelly',11)]
    events=choose(words_on_clock(words,360),360)
    hooks=[x for x in events if x.get('kind')=='phrase']
    assert [(x['text'],x['start']) for x in hooks]==[('FEEL THE PAIN',102),('FEEL THE PAIN',252)]
    assert all(x['priority'] and x['occurrences']==2 for x in hooks)
    assert any(x['text']=='SKELLY' for x in events) and not any(x['text']=='YEAH' for x in events)
    assert len(events)<=4 and all(a['end']<=b['start'] for a,b in zip(events,events[1:]))
    ass=build(words,360,640,360,'impact-words')
    assert ass.count('FEEL THE PAIN')==2 and '0:00:03.40' in ass and '0:00:08.40' in ass


def test_short_repeated_words_count_but_filler_and_stutters_do_not():
    words=[timed('pain',1),timed('pain',1.3),timed('yeah',2),timed('pain',4),timed('yeah',6),timed('yeah',8)]
    events=choose(words_on_clock(words,300),300)
    assert [x['text'] for x in events]==['PAIN','PAIN']
    assert all(x['occurrences']==2 and x['kind']=='repeated_word' for x in events)
    assert choose(words_on_clock(words[:2],300),300)==[]


def test_corroboration_cannot_splice_across_unrecognized_words():
    vocal=[];mix=[]
    for t in (1,5):
        vocal.extend([timed('feel',t,probability=.95),timed('some',t+.19,probability=.2),timed('pain',t+.39,probability=.95)])
        mix.extend([timed('feel',t,probability=.95),timed('the',t+.19,probability=.95),timed('pain',t+.39,probability=.95)])
    words,info=corroborate_words([{'words':vocal}],[{'words':mix}],10)
    assert info['corroborated']==4 and words[1]['phrase_break'] and words[3]['phrase_break']
    events=choose(words_on_clock(words,300),300)
    assert not any(x.get('kind')=='phrase' for x in events)


def test_recurring_scene_words_share_visual_motif_and_protect_foreground():
    words=[timed('feel',1),timed('the',1.2),timed('pain',1.4),timed('feel',4),timed('the',4.2),timed('pain',4.4)]
    events,_=select(words,240,[dict(kind='editorial',mode='skelly_signature',at=0,length=240,shared_sync=True,original_emblem=False)])
    assert len(events)==2 and all(x['text']=='FEEL THE PAIN' for x in events)
    s=SceneWords(events,320,180,'skelly_signature');f=np.full((180,320,3),.12,np.float32);m=np.zeros(f.shape[:2],np.float32);m[20:160,125:175]=1
    a,b=[e['start'] for e in events];assert np.array_equal(s.apply(f,m,None,a-1),f)
    x=s.apply(f,m,None,a,subject_expected=True);y=s.apply(f,m,None,b,subject_expected=True)
    assert np.array_equal(x,y) and np.array_equal(x[m==1],f[m==1])
    assert s.report()['visible_events']==2 and s.report()['visible_motifs']==['feel the pain']
