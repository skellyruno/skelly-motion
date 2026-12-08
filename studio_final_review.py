"""Bounded decoded-picture review of the assembled movie, not just its shots."""
from pathlib import Path
import math
import numpy as np
from studio_media_probe import stamp
from studio_production_review import picture_metrics

FPS,W,H=4,64,36


def decode_samples(path,frames,scratch,run,cancel):
    path=Path(path);scratch=Path(scratch);before=stamp(path)
    expected=math.ceil(frames*FPS/30)
    if scratch.exists() or scratch.is_symlink():raise FileExistsError(scratch)
    try:
        run(['-threads','1','-i',str(path),'-map','0:v:0','-an','-vf',f'fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1','-frames:v',str(expected+1),'-pix_fmt','rgb24','-threads','1','-f','rawvideo',str(scratch)],cancel)
        cancel()
        stride=W*H*3;size=scratch.stat().st_size
        if not size or size%stride or abs(size//stride-frames*FPS/30)>1.01:raise RuntimeError('Incomplete final picture review coverage')
        data=np.fromfile(scratch,dtype=np.uint8).reshape(-1,H,W,3)
        if stamp(path)!=before:raise ValueError('Final movie changed during review')
        return data
    finally:scratch.unlink(missing_ok=True)


def isolated_ranges(state):
    """Only attribute changes to isolated adaptive editorial layers."""
    if 'analog_ritual' in state:return []
    picture=[x for x in state['layers'] if x['kind'] not in ('music','stem','sfx')]
    transitions=[(t['at']-t['half'],t['at']+t['half']) for t in state['transitions']]
    rows=[]
    for x in picture:
        if x['kind']!='editorial' or not x.get('adaptive_finish'):continue
        start,end=x['at'],x['at']+x['length'];ranges=[(start,end)]
        excluded=transitions+[(y['at'],y['at']+y['length']) for y in picture if y is not x]
        for lo,hi in excluded:
            ranges=[part for a,b in ranges for part in ((a,min(b,lo)),(max(a,hi),b)) if part[1]>part[0]]
        # Avoid sampling across edits; a 4fps sample has a 7.5-frame interval.
        ranges=[(a+8,b-8) for a,b in ranges if b-a>=24]
        if ranges:rows.append((x['id'],ranges))
    return rows


def compare_samples(reference,output,intervals):
    """Source-relative advisory evidence; never infer intentional grade is a defect."""
    if reference.dtype!=np.uint8 or output.dtype!=np.uint8 or reference.shape!=output.shape or reference.ndim!=4 or reference.shape[-1]!=3:
        raise ValueError('Unaligned final review samples')
    times=np.arange(len(output),dtype=np.float64)*30/FPS
    rows=[]
    for ident,ranges in intervals:
        indices=np.flatnonzero(np.logical_or.reduce([(times>=a)&(times<b) for a,b in ranges]))
        if not len(indices):continue
        src=reference[indices].astype(np.float32)/255;dst=output[indices].astype(np.float32)/255
        weights=np.array([.2126,.7152,.0722],np.float32)
        y=src@weights;z=dst@weights
        hi=np.percentile(y,85,axis=(1,2));out_hi=np.percentile(z,85,axis=(1,2))
        dark=(hi>=.16)&(out_hi<.65*hi)&((y-z).mean(axis=(1,2))>.06)
        clipping=(dst.max(axis=3)>.98).mean(axis=(1,2))-(src.max(axis=3)>.98).mean(axis=(1,2))>.12
        def spans(flags):
            ticks=indices[flags];groups=np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1)
            return [[round(float(g[0]/FPS),3),round(float((g[-1]+1)/FPS),3)] for g in groups if len(g)>=2]
        rows.append({'id':ident,'samples':len(indices),'darkened_ranges':spans(dark),'added_clipping_ranges':spans(clipping),
                     'median_luma_change':round(float(np.median((z-y).mean(axis=(1,2)))),4)})
    return {'layers':rows,'samples':sum(r['samples'] for r in rows),'scope':'Source-relative advisory differences on isolated adaptive intervals; darkness/clipping may be intentional. Not a performer or artistic-quality score.'}


def chapter_review(data,rows,frames):
    """Advisory evidence of the actual delivered picture in each acoustic chapter."""
    t=np.arange(len(data),dtype=np.float64)*30/FPS;out=[]
    for r in rows:
        a,b=r['start'],r['end']
        if not 0<=a<b<=frames:raise ValueError('Invalid chapter review clock')
        selected=data[(t>=a)&(t<b)]
        if not len(selected):continue
        lum=selected.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32)/255
        motion=float(np.abs(np.diff(selected.astype(np.float32)/255,axis=0)).mean()) if len(selected)>1 else 0.
        out.append({**r,'samples':len(selected),'median_luma':round(float(np.median(lum)),4),'picture_change':round(motion,4),
                    'dark_samples':int((np.percentile(selected.max(axis=-1),95,axis=(1,2))<12).sum())})
    return {'chapters':out,'samples':sum(r['samples'] for r in out),'scope':'Decoded full-composite chapter observations; not aesthetic approval or lyric meaning.'}


def review_movie(path,frames,scratch,run,cancel=lambda:None,*,reference=None,intervals=(),chapters=()):
    """Inspect actual final encoded pixels on a bounded full-film sampling clock."""
    if type(frames) is not int or not 1<=frames<=54000:raise ValueError('Invalid final review clock')
    before=stamp(path);data=decode_samples(path,frames,scratch,run,cancel)
    report=picture_metrics(data,FPS,duration=frames/30)
    if chapters:report['film_arc']=chapter_review(data,chapters,frames)
    if reference is not None and intervals:
        source=decode_samples(reference,frames,scratch,run,cancel)
        if source.shape==data.shape:report['source_relative']=compare_samples(source,data,intervals)
        else:report['source_relative']={'status':'unavailable','reason':'Source and output sample clocks differ'}
    cancel()
    if stamp(path)!=before:raise ValueError('Final movie changed during review')
    return {**report,'frames':frames,'scope':'Decoded final composite, including transitions, titles and overlays; sampled technical flags, not artistic approval'}


def editorial_summary(rows):
    """Aggregate exact shot reports without counting legacy or unavailable metrics."""
    measured=[r for r in rows if r.get('technical_review')]
    retries=[r.get('automatic_retry',{}) for r in measured]
    from studio_quality_refine import DEFECTS
    return {'reviewed_shots':len(measured),'shot_frames':sum(r['technical_review']['frames'] for r in measured),
            'defects':{k:sum(r['technical_review'].get(k,0) for r in measured) for k in DEFECTS},
            'retry_attempts':sum(bool(r.get('attempted')) for r in retries),
            'retry_accepts':sum(bool(r.get('accepted')) for r in retries),
            'retry_failures':sum(bool(r.get('failure')) for r in retries),
            'scope':'Shot-local observations; overlapping shots can count the same timeline tick'}
