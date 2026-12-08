"""Conservative subtitle reading holds and balanced wraps, on an existing edit clock.

No recognition, invented words, word-level timing changes, or timeline edits.
"""
from __future__ import annotations
import math


def layout_cues(cues, duration, *, boundaries=(), width=40, rate=20.0, max_hold=.65):
    """Rewrap text, merge close fragments, and extend reading holds within safe bounds.

    Invalid or overlapping input raises rather than publishing a broken subtitle track.
    `boundaries` are output-clock cuts; presentation may never extend across them.
    """
    if not math.isfinite(duration) or duration <= 0 or width < 8 or rate <= 0 or max_hold < 0:
        raise ValueError('invalid caption delivery settings')
    cuts = sorted({0.0, duration, *(float(x) for x in boundaries)})
    if any(not math.isfinite(t) or not 0 <= t <= duration for t in cuts):
        raise ValueError('invalid edit boundary')
    rows=[]
    for cue in cues:
        a,b=float(cue['start']),float(cue['end']); text=' '.join(str(cue['text']).split())
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration and text):
            raise ValueError('invalid cue')
        if rows and a < rows[-1]['end']-1e-6:
            raise ValueError('overlapping cues')
        if rows and a-rows[-1]['end'] <= .30 and b-rows[-1]['start'] <= 5.5:
            old=rows[-1]; joined=old['text']+' '+text
            if len(joined)<=2*width-1 and not any(old['start']<t<b for t in cuts):
                old.update(end=b,text=joined);continue
        rows.append(dict(start=a,end=b,text=text))
    for i,row in enumerate(rows):
        a,b,text=row['start'],row['end'],row['text']
        limit=min((t for t in cuts if t>=b),default=duration)
        if i+1<len(rows):limit=min(limit,rows[i+1]['start'])
        desired=max(.9,len(text)/rate)
        row['end']=round(min(limit,b+max_hold,max(b,a+desired)),3)
        row['start']=round(a,3)
        if len(text)>width and ' ' in text:
            words=text.split(); choices=[(' '.join(words[:k]),' '.join(words[k:])) for k in range(1,len(words))]
            left,right=min(choices,key=lambda p:(max(0,max(map(len,p))-width),abs(len(p[0])-len(p[1]))))
            row['text']=left+'\n'+right
    return rows
