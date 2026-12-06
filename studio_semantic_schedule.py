"""Bounded global selection of contrastively qualified semantic cutaways."""
from bisect import bisect_left
from functools import lru_cache
import math


def select(matches, total, occupied, limit=6):
    """Prefer coverage, evidence, then minimum departure from the authored cue lead.

    All candidates contain their measured lyric cue. Alternate lead-ins may
    rescue a useful cutaway without shifting audio, trimming source or crossing
    protected timeline intervals. A source is still used at most once.
    """
    if type(limit) is not int or not 0<=limit<=6 or len(matches)>16:
        raise ValueError('Invalid semantic schedule budget')
    candidates=[];keys={key:i for i,key in enumerate(sorted({r['asset'] for r in matches}))}
    for row in matches:
        key,n=row['asset'],row['length'];cue=round(row['start']*30)
        nominal=max(15,min(total-n-15,cue-6))
        score=sum(float(row[k]) for k in ('competitor_margin','negative_margin','cue_margin'))
        if n<1 or not math.isfinite(score):continue
        for at in sorted({max(15,min(total-n-15,cue-lead)) for lead in (0,6,12,18)}):
            if at+n>total-15 or not at<=cue<at+n:continue
            if any(at<hi+6 and at+n+6>lo for lo,hi in occupied):continue
            candidates.append((at,n,keys[key],round(score*1000),abs(at-nominal),row))
    candidates.sort(key=lambda r:(r[0],r[2],r[5]['offset'],r[4]));starts=[r[0] for r in candidates]
    following=[bisect_left(starts,r[0]+r[1]+6) for r in candidates]
    # At most 64 candidates, 16 source bits and six selections. Branch-and-cache
    # evaluates only reachable states; exact lexicographic optimization.
    @lru_cache(maxsize=100000)
    def visit(i,used,left):
        if i>=len(candidates) or not left:return (0,0,0),()
        best=visit(i+1,used,left)
        at,n,key,q,dev,row=candidates[i];bit=1<<key
        if not used&bit:
            v,tail=visit(following[i],used|bit,left-1)
            option=((v[0]+1,v[1]+q,v[2]-dev),(i,)+tail)
            if option[0]>best[0]:best=option
        return best
    _,chosen=visit(0,0,limit)
    return [(candidates[i][0],candidates[i][5]) for i in chosen]
