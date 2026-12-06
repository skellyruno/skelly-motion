"""Bounded decoded-picture review of the assembled movie, not just its shots."""
from pathlib import Path
import math
import numpy as np
from studio_media_probe import stamp
from studio_production_review import picture_metrics

FPS,W,H=4,64,36


def review_movie(path,frames,scratch,run,cancel=lambda:None):
    """Inspect actual final encoded pixels on a bounded full-film sampling clock.

    Intentional darkness, freeze frames and cuts remain advisory. Exact A/V
    presentation verification is separate and is required before this review.
    """
    if type(frames) is not int or not 1<=frames<=54000:raise ValueError('Invalid final review clock')
    path=Path(path);scratch=Path(scratch);before=stamp(path)
    expected=math.ceil(frames*FPS/30)
    if scratch.exists() or scratch.is_symlink():raise FileExistsError(scratch)
    try:
        run(['-threads','1','-i',str(path),'-map','0:v:0','-an','-vf',f'fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1','-frames:v',str(expected+1),'-pix_fmt','rgb24','-threads','1','-f','rawvideo',str(scratch)],cancel)
        cancel()
        stride=W*H*3;size=scratch.stat().st_size
        if not size or size%stride or abs(size//stride-frames*FPS/30)>1.01:raise RuntimeError('Incomplete final picture review coverage')
        data=np.fromfile(scratch,dtype=np.uint8).reshape(-1,H,W,3)
        report=picture_metrics(data,FPS,duration=frames/30)
        cancel()
        if stamp(path)!=before:raise ValueError('Final movie changed during review')
        return {**report,'frames':frames,'scope':'Decoded final composite, including transitions, titles and overlays; sampled technical flags, not artistic approval'}
    finally:scratch.unlink(missing_ok=True)


def editorial_summary(rows):
    """Aggregate exact shot reports without counting legacy or unavailable metrics."""
    measured=[r for r in rows if r.get('technical_review')]
    retries=[r.get('automatic_retry',{}) for r in measured]
    from studio_quality_refine import DEFECTS
    return {'reviewed_shots':len(measured),'shot_frames':sum(r['technical_review']['frames'] for r in measured),
            'defects':{k:sum(r['technical_review'][k] for r in measured) for k in DEFECTS},
            'retry_attempts':sum(bool(r.get('attempted')) for r in retries),
            'retry_accepts':sum(bool(r.get('accepted')) for r in retries),
            'retry_failures':sum(bool(r.get('failure')) for r in retries),
            'scope':'Shot-local observations; overlapping shots can count the same timeline tick'}
