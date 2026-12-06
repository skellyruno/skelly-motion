"""Advisory shot-to-shot grade continuity and technical comparison, not identity."""
import math
import numpy as np


def signature(frames):
    x=np.asarray(frames)
    if x.dtype!=np.uint8 or x.ndim!=4 or x.shape[-1]!=3 or not 1<=len(x)<=48:raise ValueError('Invalid boundary samples')
    h,w=x.shape[1:3];x=x[:,h//10:h-h//10,w//10:w-w//10].astype(np.float32)/255
    y=x@np.array([.2126,.7152,.0722],np.float32)
    luma=np.percentile(y,[15,50,85],axis=(1,2))
    chroma=np.stack(((x[...,0]-y).mean((1,2)),(x[...,2]-y).mean((1,2))),axis=0)
    return np.median(np.concatenate((luma,chroma),axis=0),axis=1)


def adjacent(saved,shot):
    """Only compare contiguous shots sharing authored location/look references."""
    refs={r['id']:r['kind'] for r in saved['references']}
    out=[]
    for side in ('before','after'):
        other=next((s for s in saved['shots'] if s['id']!=shot['id'] and (s['end']==shot['start'] if side=='before' else s['start']==shot['end'])),None)
        if other is None:continue
        shared=sorted(k for k in set(shot['references'])&set(other['references']) if refs.get(k) in ('location','look'))
        if not shared:continue
        take=next((t for t in other['takes'] if t['id']==other['selected']),None)
        if take is not None and 24<=take['length']<=180 and take['length']==other['end']-other['start']:
            out.append((side,other['id'],take,shared))
    return out


def boundary_metrics(frames,neighbors):
    rows=[]
    for side,shot,ref,shared in neighbors:
        edge=frames[:3] if side=='before' else frames[-3:]
        d=np.abs(signature(edge)-ref)
        rows.append({'side':side,'shot':shot,'shared_references':shared,'luma_delta':round(float(d[:3].mean()),4),'chroma_delta':round(float(d[3:].mean()),4)})
    return rows


def shortlist(takes):
    """Return all equal best technical candidates; never break ties by aesthetics."""
    def flags(t):
        end=0.;duration=0.
        for a,b in sorted(t['black_ranges']+t['still_ranges']):
            duration+=max(0.,b-max(a,end));end=max(end,b)
        return duration
    eligible=[t for t in takes if type(t.get('quality')) in (int,float) and math.isfinite(t['quality']) and 0<=t['quality']<=1]
    if not eligible:return {'ids':[],'basis':'no qualified takes'}
    # Flag duration is advisory; intentional stills/darkness may be artistic.
    min_flags=min(flags(t) for t in eligible)
    eligible=[t for t in eligible if flags(t)<=min_flags+.001]
    return {'ids':[t['id'] for t in eligible],'basis':'least sampled dark/still duration among previously qualified takes; owner review required'}
