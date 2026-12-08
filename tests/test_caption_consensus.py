from studio_caption_consensus import agreement_words, timing_safe, usable_segment


def word(text, start, end=None, probability=.9):
    return dict(text=text,start=start,end=start+.3 if end is None else end,probability=probability)


def test_match_case_punctuation_and_timing():
    a=[word('Rack,',1),word('delay',1.4),word('rack',4)]
    b=[word('rack',1.1),word('delay.',1.3),word('rack',7)]
    assert agreement_words(a,b)=={0,1}


def test_no_reuse_or_low_confidence():
    a=[word('yeah',1),word('yeah',1.25),word('rack',2,probability=.2)]
    b=[word('yeah',1.1),word('rack',2)]
    assert agreement_words(a,b)=={0}


def test_bad_clock_repetition_and_gap():
    assert timing_safe([word('hello',1),word('world',1.4)])
    assert not timing_safe([word('hello',1,4)])
    assert not timing_safe([word('hello',1),word('world',4)])
    assert not timing_safe([word('yeah',1+i*.3) for i in range(6)])
    assert not timing_safe([word('bad',float('nan'))])


def test_segment_quality():
    good=dict(avg_logprob=-.3,no_speech_prob=.2,compression_ratio=1.3,words=[word('hello',1)])
    assert usable_segment(good)
    assert not usable_segment(dict(good,avg_logprob=-2))
    assert not usable_segment(dict(good,words=[word('yeah',i) for i in range(10)]))


def test_intro_and_zoom_protection():
    from studio_context_plan import protect_intro_segments, protected_picture_ranges
    kept, intro = protect_intro_segments({'protect_intro': 4}, [(1,2),(3,5),(7,10)], 10)
    assert kept == [(0,5),(7,10)] and intro == 4
    keys = [(7,1,.5,.5),(7.5,1.2,.5,.5),(9,1.2,.5,.5),(9.5,1,.5,.5)]
    assert protected_picture_ranges(intro, keys, kept) == [(0,4),(5,5.5),(5.5,7),(7,7.5)]


def test_broll_respects_protected_picture():
    from studio_broll import plan_broll
    lib = [dict(name='rack',path='rack.mp4',duration=3,keywords=['rack'])]
    words = [word('rack',s) for s in (4,12,20,35)]
    plan = plan_broll(words,lib,60,protected=[(0,10),(11,16),(19,24)])
    assert len(plan)==1 and plan[0]['start']==34.85
    assert plan_broll(words,lib,60,protected=[(float('nan'),5)])==[]
