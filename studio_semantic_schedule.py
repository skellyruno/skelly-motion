"""Bounded global selection of contrastively qualified semantic cutaways."""
import math


def select(matches, total, occupied, limit=6):
    """Maximize distinct qualified cues, then evidence; retain timeline protection."""
    if type(limit) is not int or not 0<=limit<=6 or len(matches)>16:
        raise ValueError('Invalid semantic schedule budget')
    candidates=[]
    for row in matches:
        key,n=row['asset'],row['length'];cue=round(row['start']*30)
        at=max(15,min(total-n-15,cue-6))
        if n<1 or at+n>total-15 or not at<=cue<at+n:
            continue
        if any(at<hi+6 and at+n+6>lo for lo,hi in occupied):continue
        score=sum(float(row[k]) for k in ('competitor_margin','negative_margin','cue_margin'))
        if not math.isfinite(score):continue
        candidates.append((at,n,key,round(score*1000),row))
    candidates.sort(key=lambda r:(r[0],r[2],r[4]['offset']))
    best=();value=(0,0)
    def visit(i,chosen,used,end,score):
        nonlocal best,value
        objective=(len(chosen),score)
        if objective>value:best=tuple(chosen);value=objective
        if len(chosen)==limit or len(chosen)+min(limit-len(chosen),len(candidates)-i)<value[0]:return
        for j in range(i,len(candidates)):
            at,n,key,q,row=candidates[j]
            if key in used or at<end:continue
            visit(j+1,chosen+[(at,row)],used|{key},at+n+6,score+q)
    visit(0,[],set(),0,0)
    return list(best)
