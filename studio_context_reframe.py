"""Conservative template-anchored reframing for screen recordings.
Caller supplies an actual window-header capture and measured window geometry.
No crop when the anchor is absent, ambiguous, moving, or the window won't fit.
"""
from __future__ import annotations
import cv2
import numpy as np

def locate(frame, template, *, threshold=.80, margin=.08):
    if frame is None or template is None or frame.ndim != 2 or template.ndim != 2:
        return None
    h,w=template.shape; H,W=frame.shape
    if h<4 or w<4 or h>H or w>W or float(template.std())<5:
        return None
    scores=cv2.matchTemplate(frame,template,cv2.TM_CCOEFF_NORMED)
    _,best,_,(x,y)=cv2.minMaxLoc(scores)
    if not np.isfinite(best) or best<threshold: return None
    scores[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1]=-1
    if best-float(scores.max())<margin: return None
    return x,y,float(best)

def stable_crop(frames, template, geometry, *, max_motion=6, crop_height=640, threshold=.80):
    """Geometry (relative x,y,width,height), validated against every sample."""
    if len(frames)<3 or any(f is None for f in frames):return None
    H,W=frames[0].shape
    if any(f.shape!=(H,W) for f in frames):return None
    anchors=[locate(f,template,threshold=threshold) for f in frames]
    if any(a is None for a in anchors):return None
    xs,ys=zip(*[(a[0],a[1]) for a in anchors]);dx,dy,rw,rh=geometry
    if rw<=0 or rh<=0 or max(xs)-min(xs)>max_motion or max(ys)-min(ys)>max_motion:return None
    left=min(xs)+dx;right=max(xs)+dx+rw;top=min(ys)+dy;bottom=max(ys)+dy+rh
    if left<0 or top<0 or right>W or bottom>H:return None
    ch=int(crop_height)//18*18;cw=ch*16//9
    if ch<=0 or cw>W or ch>H or right-left>cw or bottom-top>ch:return None
    x=int(round((left+right-cw)/4))*2;y=int(round((top+bottom-ch)/4))*2
    x=max(0,min(W-cw,x));y=max(0,min(H-ch,y))
    if x>left or y>top or x+cw<right or y+ch<bottom:return None
    return (x,y,cw,ch)
