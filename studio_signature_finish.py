"""Bounded picture-only finishing helpers; no audio rewriting or replacement marks."""
from hashlib import sha1
from pathlib import Path
import math
import subprocess

import cv2 as cv
import numpy as np
from PIL import Image

ORIGINAL_BLOB = '9c01d698558390e6568a2a051fad2b4f03ecda64'


def select_accents(cues, frames, *, boundaries=()):
    """Sparse attack-aligned peaks on the local 30 fps shot clock."""
    if type(frames) is not int or not 24 <= frames <= 900:
        raise ValueError('Invalid signature duration')
    candidates = {}
    for cue in cues:
        t, s = cue['time'], cue['strength']
        if not math.isfinite(t) or not math.isfinite(s) or not .45 <= s <= 1:
            continue
        i = round(t * 30)
        if 36 <= i < frames - 24:
            candidates[i] = max(s, candidates.get(i, 0))
    selected = []
    from studio_editorial_clock import cue_priority
    for i in sorted(candidates, key=lambda f: (-cue_priority(f,candidates[f],boundaries), f)):
        if all(abs(i-j) >= 72 for j in selected):
            selected.append(i)
        if len(selected) >= min(5, max(1, frames//120)):
            break
    return sorted(selected)


def measure_cues(base, at, frames, cancel=lambda: None):
    from studio_mv_music import cues
    cancel()
    try:
        result = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{at/30:.9f}', '-i', str(base), '-t', f'{frames/30:.9f}', '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '11025', '-f', 'f32le', 'pipe:1'], capture_output=True, timeout=20)
    except subprocess.TimeoutExpired:
        cancel()
        return [], 'audio analysis timeout'
    cancel()
    if result.returncode or len(result.stdout) % 4:
        return [], 'source audio unavailable'
    samples = np.frombuffer(result.stdout, dtype='<f4')
    if len(samples) < round(frames/30*11025)-1103 or not np.isfinite(samples).all():
        return [], 'incomplete source audio'
    if not len(samples) or np.max(np.abs(samples)) < .001:
        return [], 'silent source audio'
    return cues(samples), 'source audio attacks'


def analyze(base, at, frames, cancel=lambda: None, *, boundaries=()):
    measured,evidence=measure_cues(base,at,frames,cancel)
    peaks=select_accents(measured,frames,boundaries=boundaries)
    return peaks, ('no qualified source attacks' if evidence=='source audio attacks' and not peaks else evidence)


def envelope(i, peaks, radius=12):
    """Raised-cosine pulse, exactly at a qualified attack and zero outside radius."""
    return max((.5+.5*math.cos(math.pi*abs(i-p)/radius) for p in peaks if abs(i-p)<radius), default=0.)


def load_original(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parent/'static'/'skelly-skull.png'
    data = path.read_bytes()
    if sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() != ORIGINAL_BLOB:
        raise ValueError('Original Skelly emblem changed; refusing replacement artwork')
    with Image.open(path) as im:
        alpha = np.asarray(im.convert('RGBA').getchannel('A'), np.float32)/255
    if alpha.shape != (220, 220) or alpha.min() >= 1 or alpha.max() <= 0:
        raise ValueError('Invalid original Skelly emblem alpha')
    return alpha


def refined_alpha(prob, frame):
    """Edge-aware upsample: only refine uncertain pixels, not person identity."""
    h, w = frame.shape[:2]
    up = cv.resize(prob, (w, h), interpolation=cv.INTER_LINEAR)
    if not np.any(up > .5):
        return np.zeros((h,w),np.float32)
    guide = cv.cvtColor(frame,cv.COLOR_BGR2GRAY).astype(np.float32)/255
    # At a strong image edge, local probability/guide covariance can sharpen
    # the transition; do not invent support beyond the initial probability.
    k = (5,5)
    mean_i = cv.boxFilter(guide,-1,k); mean_p = cv.boxFilter(up,-1,k)
    var = cv.boxFilter(guide*guide,-1,k)-mean_i*mean_i
    cov = cv.boxFilter(guide*up,-1,k)-mean_i*mean_p
    slope = cov/(np.maximum(var,0)+.005)
    guided = cv.boxFilter(slope,-1,k)*guide+cv.boxFilter(mean_p-slope*mean_i,-1,k)
    uncertainty = np.clip(4*up*(1-up),0,1)
    out = np.clip(up+.5*uncertainty*(guided-up),0,1)
    out[up<=.02] = 0
    out[up>=.98] = up[up>=.98]
    return out.astype(np.float32)


def restore(frame):
    """Conservative edge-preserving cleanup before an artistic grade."""
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    if float(np.percentile(gray,85)) >= 80:
        return frame.copy()
    clean=cv.bilateralFilter(frame,5,12,3)
    return cv.addWeighted(frame,.35,clean,.65,0)


def place_emblem(frame, alpha, color, opacity, position, matte=None):
    """Composite original alpha with optional foreground-matte occlusion."""
    h,w=frame.shape[:2]
    edge=max(4,min(220,round(min(h,w)*(.30 if position=='center' else .22))))
    mark=cv.resize(alpha,(edge,edge),interpolation=cv.INTER_AREA)
    x=(w-edge)//2 if position=='center' else (round(w*.055) if position=='left' else w-edge-round(w*.055))
    y=(h-edge)//2 if position=='center' else round(h*.075)
    x=max(0,min(w-edge,x));y=max(0,min(h-edge,y))
    a=mark*float(np.clip(opacity,0,1))
    if matte is not None:
        a*=1-np.clip(matte[y:y+edge,x:x+edge],0,1)
    crop=frame[y:y+edge,x:x+edge]
    frame[y:y+edge,x:x+edge]=crop*(1-a[...,None])+np.asarray(color,np.float32)*a[...,None]
    return frame


def emblem_side(frame, matte):
    h,w=frame.shape[:2]; edge=max(4,min(220,round(min(h,w)*.22)));y=round(h*.075)
    choices=[]
    for side,x in [('right',w-edge-round(w*.055)),('left',round(w*.055))]:
        x=max(0,min(w-edge,x));patch=frame[y:y+edge,x:x+edge]
        occ=float(matte[y:y+edge,x:x+edge].mean()) if matte is not None else 0.
        choices.append((occ*3+float(patch.mean())*.35,side))
    return min(choices)[1]
