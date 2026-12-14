"""Optional owner-named, timeline-aligned stem cue evidence; never separation."""
import re
import numpy as np

ROLES={'kick':(0,1),'bass':(1,),'snare':(2,),'hats':(3,),'vocals':(6,),'drums':(0,)}


def tick_activity(pcm,n):
    """Frame-bin RMS, without centered look-ahead before a stem attack."""
    edges=np.rint(np.arange(n+1)*16000/30).astype(int)
    prefix=np.r_[0.,np.cumsum(pcm.astype(np.float64)**2)]
    rms=np.sqrt(np.maximum(0,np.diff(prefix[edges]))/np.diff(edges))
    peak=max(.0001,float(np.percentile(rms,95)),float(rms.max())*.3)
    return np.clip(rms/peak,0,1).astype(np.float32)


def build(state,assets,cancel=lambda:None):
    from studio_stem_direction import decode,fingerprint
    total=state['base']['frames'];tracks=[]
    if total>18000:return [],{'status':'outside stem analysis budget'}
    for layer in state['layers']:
        if layer['kind']!='stem':continue
        # Canonical asset names only, never inferred spectral labels.
        name=re.fullmatch(r'(?:music-)?(kick|bass|808|snare|hats|hi-hats|vocals|vocal|drums)(?:-[0-9a-f]{8})?',layer['asset'])
        if not name:continue
        role={'808':'bass','hi-hats':'hats','vocal':'vocals'}.get(name.group(1),name.group(1));asset=assets[layer['asset']];cancel();before=fingerprint(asset)
        pcm=decode(asset,layer['offset'],layer['length']);env=tick_activity(pcm,layer['length'])
        # Normalized positive attacks on the 30fps clock. Vocal activity is a
        # sustained envelope, not word alignment. Respect aligned clip placement.
        if role!='vocals':
            rise=np.maximum(0,np.diff(env,prepend=0));scale=max(.05,float(np.percentile(rise,95)))
            env=np.clip(rise/scale,0,1).astype(np.float32)
            for k in range(1,len(env)):env[k]=max(env[k],env[k-1]*.72)
        if fingerprint(asset)!=before:raise ValueError('Stem source changed during analysis')
        tracks.append((role,layer['at'],env))
    return tracks,{'status':'owner-named aligned stems' if tracks else 'mixed audio only','roles':sorted({x[0] for x in tracks})}


def overlay(controls,at,tracks):
    # Multiple clips for one role combine; overlapping roles take the maximum.
    values=np.zeros_like(controls);mask=np.zeros_like(controls,dtype=bool);end=at+len(controls)
    for role,start,env in tracks:
        lo=max(at,start);hi=min(end,start+len(env))
        if hi<=lo:continue
        for col in ROLES[role]:
            span=slice(lo-at,hi-at);values[span,col]=np.maximum(values[span,col],env[lo-start:hi-start]);mask[span,col]=True
    # Retain the estimated beat grid and exact phrase pulses; combine measured
    # kick/drum and vocal activity with those independent clocks.
    for col in (0,6):values[:,col]=np.maximum(values[:,col],controls[:,col])
    return np.where(mask,values,controls)
