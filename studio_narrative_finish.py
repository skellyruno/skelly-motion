"""Bounded narrative and image refinement using observed evidence, not invented geometry."""
import re
from collections import Counter
import cv2 as cv
import numpy as np


def weak_support(current,prior):
    """A missing detection is not proof that the previous performer remains."""
    core=prior>.55
    if int(core.sum())<12:return False
    return float((current[core]>.20).mean())>=.55 and float(current[core].mean())>=.25


def focus_probability(model, frame, probability, support):
    """Second inference on a small selected subject; preserve confident pixels."""
    h,w=probability.shape;core=probability>.78
    y,x=np.where(probability>.48)
    if len(x)<24:return probability,False
    pad=max(4,round(max(np.ptp(x)+1,np.ptp(y)+1)*.16))
    l,r=max(0,x.min()-pad),min(w,x.max()+pad+1);t,b=max(0,y.min()-pad),min(h,y.max()+pad+1)
    if (r-l)*(b-t)>.65*w*h or min(r-l,b-t)<12:return probability,False
    H,W=frame.shape[:2];crop=frame[round(t*H/h):round(b*H/h),round(l*W/w):round(r*W/w)]
    scale=min(1.,320/max(crop.shape[:2]));crop=cv.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),interpolation=cv.INTER_AREA)
    if float(cv.cvtColor(crop,cv.COLOR_BGR2GRAY).mean())<65:
        lut=np.rint(255*(np.arange(256)/255)**.60).astype(np.uint8)
        crop=cv.LUT(cv.GaussianBlur(crop,(3,3),.6),lut)
    q=np.asarray(model.probability(crop),np.float32)
    if q.shape!=crop.shape[:2] or not np.isfinite(q).all() or q.min()<0 or q.max()>1.00001:return probability,False
    local=cv.resize(q,(r-l,b-t),interpolation=cv.INTER_LINEAR);base=probability[t:b,l:r];solid=core[t:b,l:r]
    if solid.sum()<12 or np.mean(local[solid]>.5)<.85:return probability,False
    old=base>.5;new=local>.5
    if np.count_nonzero(old&new)/max(1,np.count_nonzero(old|new))<.60:return probability,False
    uncertain=(base>.12)&(base<.78)&(support[t:b,l:r]>0)
    out=probability.copy();out[t:b,l:r]=np.where(uncertain,.45*base+.55*local,base)
    return out,True


def spread_phrases(phrases, limit=16):
    """Sample the complete song clock, including the end, within model budget."""
    if len(phrases)<=limit:return phrases
    times=np.array([p[0] for p in phrases]);chosen={0,len(phrases)-1}
    for target in np.linspace(times[0],times[-1],limit)[1:-1]:
        chosen.add(min((i for i in range(len(phrases)) if i not in chosen),key=lambda i:(abs(times[i]-target),i)))
    return [phrases[i] for i in sorted(chosen)]


def narrative(shots,sections,lines,total):
    """Whole-clock visual arc, exact recurring text and acoustic activity only."""
    def text(line):return ' '.join(re.findall(r'[^\W_]+',line['text'].casefold()))
    motifs=Counter(text(l) for l in lines if len(text(l).split())>=2)
    ids={k:i+1 for i,k in enumerate(dict.fromkeys(text(l) for l in lines if motifs[text(l)]>=2))}
    activity={s['id']:s['activity'] for s in sections};first_occurrence={}
    for i,s in enumerate(shots):
        pos=(s['start']+s['end'])/(2*total);active=activity[s['section']]
        overlapping=[l for l in lines if l['start']<s['end'] and s['start']<l['end']]
        line=next((l for l in overlapping if text(l) in ids),None)
        motif=ids[text(line)] if line is not None else None
        reprise=motif is not None and first_occurrence.setdefault(motif,line['start'])!=line['start']
        role='establish' if i==0 else 'resolve' if i==len(shots)-1 else 'reprise' if reprise else 'reveal' if active>=.65 else 'develop' if pos<.8 else 'release'
        s['narrative_role']=role;s['lyric_motif']=motif
    return {'motifs':len(ids),'coverage_frames':sum(s['end']-s['start'] for s in shots),'scope':'Acoustic activity and exact repeated lyric text; not semantic meaning or character identity.'}


def atmosphere(far):
    """Bounded relative-distance transmission; no metric depth or calibrated lights."""
    return 1-np.exp(-1.25*np.clip(far,0,1))


def repair_detail(source,styled,matte):
    """Recover excessive loss of local source contrast, only on confirmed foreground."""
    if matte is None:return styled,False
    weights=np.array([[.0722,.7152,.2126]],np.float32)
    src=cv.transform(source,weights);dst=cv.transform(styled,weights)
    a=cv.resize(matte,(96,54),interpolation=cv.INTER_AREA)>.75
    if a.sum()<32:return styled,False
    def detail(g):
        small=cv.resize(g,(96,54),interpolation=cv.INTER_AREA)
        return float(np.abs(cv.Laplacian(small,cv.CV_32F))[a].mean())
    before=detail(src);current=detail(dst)
    if before<.025 or current>=.55*before:return styled,False
    mask=cv.GaussianBlur(np.clip((matte-.55)/.4,0,1),(3,3),.55)*.50
    candidate=styled+(source-styled)*mask[...,None]
    if detail(cv.transform(candidate,weights))<=current+.005:return styled,False
    return candidate,True


def shot_order(shots,budget):
    """Spread scarce cutaways across the complete eligible timeline, retaining fallbacks."""
    if budget<=0 or len(shots)<=budget:return shots
    indexed=[(s['start']+s['end'])/2 for s in shots];chosen=[]
    for target in np.linspace(indexed[0],indexed[-1],budget):
        j=min((j for j in range(len(shots)) if j not in chosen),key=lambda j:(abs(indexed[j]-target),j))
        chosen.append(j)
    return [shots[j] for j in sorted(chosen)]+[s for j,s in enumerate(shots) if j not in chosen]


def reference_transitions(shots,refs):
    """Report authored character/location continuity across adjacent shots only."""
    rows=[]
    for a,b in zip(shots,shots[1:]):
        if a['end']!=b['start']:continue
        for kind in ('character','location','look'):
            left={k for k in a['references'] if k in refs and refs[k]['kind']==kind}
            right={k for k in b['references'] if k in refs and refs[k]['kind']==kind}
            if not left and not right:continue
            status='shared' if left&right else 'changed' if left and right else 'missing_assignment'
            rows.append(dict(before=a['id'],after=b['id'],kind=kind,status=status,shared=sorted(left&right)))
    return rows


def exposure_consensus(lifted,raw):
    """Borrow uncertain edges from a second actual inference only on agreement.

    A global disagreement or competing crop is not evidence of missing limbs.
    Never create new foreground outside the primary weak support.
    """
    if raw.shape!=lifted.shape or not np.isfinite(raw).all() or raw.min()<0 or raw.max()>1.00001:return lifted,False
    a=lifted>.5;b=raw>.5;na=int(a.sum());nb=int(b.sum())
    if min(na,nb)<12 or not .65<=nb/na<=1.55:return lifted,False
    if np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))<.65:return lifted,False
    core=lifted>.78
    if core.sum()<12 or float((raw[core]>.5).mean())<.85:return lifted,False
    uncertain=(lifted>.12)&(lifted<.78)
    if not uncertain.any():return lifted,False
    out=lifted.copy();out[uncertain]=.65*lifted[uncertain]+.35*raw[uncertain]
    return out,True
