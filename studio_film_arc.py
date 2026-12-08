"""Soundtrack-wide creative chapters, from measured acoustic controls only."""
import math
import numpy as np


def chapters(controls):
    c=np.asarray(controls,np.float32)
    if c.ndim!=2 or c.shape[1]!=7 or len(c)>18000 or not np.isfinite(c).all():raise ValueError('Invalid film arc clock')
    n=len(c)
    if n<180 or float(c[:,4].max())<.04:return []
    # Prefer meaningful spectral changes and actual beat anchors. Preserve an
    # upper bound on chapter length, and never label a section as a chorus.
    desired=max(210,math.ceil(n/32));lo=max(90,desired//2);hi=desired+90
    boundaries=[0];beat=np.flatnonzero(c[:,0]>.98)
    while n-boundaries[-1]>hi:
        a=boundaries[-1];left=a+lo;right=min(a+hi,n-lo)
        candidates=set(range(left,right+1,15))|{int(b) for b in beat if left<=b<=right}
        if not candidates:break
        def score(t):
            before=c[max(a,t-45):t,:6].mean(0);after=c[t:min(n,t+45),:6].mean(0)
            novelty=float(np.linalg.norm(after-before));return novelty+.10*float(c[t,0])-.13*abs(t-a-desired)/desired
        boundaries.append(max(candidates,key=lambda t:(score(t),-abs(t-a-desired),-t)))
    boundaries.append(n)
    out=[];sigs=[]
    energies=[float(c[a:b,4].mean()) for a,b in zip(boundaries,boundaries[1:])]
    # Measure broad acoustic recurrence, not lyric semantics or song sections.
    peak=max(energies);lowest=min(energies)
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        sig=c[a:b,:6].mean(0);energy=energies[i];same=next((j for j,old in enumerate(sigs[:-1]) if float(np.linalg.norm(sig-old))<.105),None)
        sigs.append(sig)
        if i==0:role='establish'
        elif i==len(energies)-1:role='release'
        elif same is not None:role='reprise'
        elif peak-lowest>.12 and energy>=peak-.04:role='climax'
        else:role='develop'
        motif=int(out[same]['motif']) if same is not None else i
        out.append({'start':a,'end':b,'role':role,'energy':round(energy,4),'motif':motif,'previous_motif':out[-1]['motif'] if out else motif})
    return out


def at_tick(rows,tick):
    """Stable global chapter and a smooth within-chapter intensity envelope."""
    for row in rows:
        a,b=row['start'],row['end']
        if a<=tick<b:
            u=(tick-a)/max(1,b-a-1);pulse=math.sin(math.pi*u)**2
            role=row['role'];scale={'establish':.54,'develop':.76,'climax':1.,'reprise':.88,'release':.58}[role]
            # Meet the same restrained value at every boundary; no flashing.
            return row, .40+(scale-.40)*pulse
    return None,0.
