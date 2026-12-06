"""Conservative optional native trimap refinement using existing color evidence."""
import cv2 as cv
import numpy as np
from studio_mv_edge_matte import refine_edge


def refine(frame, alpha):
    if alpha is None:return None,False
    h,w=alpha.shape
    if max(h,w)>1920 or min(h,w)<16:return alpha,False
    # Restrict the operation to the existing support and a narrow uncertainty band.
    radius=max(1,min(4,round(min(h,w)/360)))
    try:_,candidate,info=refine_edge(frame,alpha,radius=radius)
    except ValueError:return alpha,False
    if info['trusted_fraction']<.08:return alpha,False
    out=np.where((alpha>.03)&(alpha<.97),candidate,alpha).astype(np.float32)
    return np.clip(out,0,1),True


def review_points(n):
    return sorted({n//6,n//2,5*n//6})


def thumbnail(frame):
    return cv.resize(frame,(96,54),interpolation=cv.INTER_AREA)


def codec_review(path, expected, cancel=lambda:None):
    """Compare actual decoded presentation samples to pre-encode picture samples."""
    cap=cv.VideoCapture(str(path));rows=[]
    try:
        if not cap.isOpened():raise RuntimeError('Could not decode editorial output')
        for i,reference in sorted(expected.items()):
            cancel()
            if not cap.set(cv.CAP_PROP_POS_FRAMES,i):raise RuntimeError('Could not seek editorial output')
            ok,frame=cap.read()
            if not ok or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(i+1))>.01:raise RuntimeError('Could not decode expected editorial tick')
            error=float(np.abs(thumbnail(frame).astype(np.float32)-reference.astype(np.float32)).mean()/255)
            rows.append({'frame':i,'mae':round(error,5),'needs_review':error>.08})
    finally:cap.release()
    return {'samples':rows,'needs_review':any(r['needs_review'] for r in rows),'scope':'Decoded sample comparison against composed picture, not aesthetic assessment'}
