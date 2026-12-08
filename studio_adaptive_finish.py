"""Conservative, observable controls for the shared picture compositor."""
import cv2 as cv
import numpy as np


def mask_agreement(previous, current):
    """Spatial continuity only; does not establish identity."""
    a=previous>.5;b=current>.5
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else 0.


def cut_sample(frame):
    """Small chroma observation; works even when two shots have the same luma."""
    return cv.cvtColor(cv.resize(frame,(96,54),interpolation=cv.INTER_AREA),cv.COLOR_BGR2YCrCb)[:,:,1:].astype(np.float32)/255


def color_cut(previous,current):
    if previous is None or current is None:return False
    delta=np.abs(previous-current).mean(axis=2)
    # Require broad chroma change, not a small moving colored object.
    return float(delta.mean())>.13 and float((delta>.10).mean())>.65


def chroma_frame(frame):
    return cv.cvtColor(frame,cv.COLOR_BGR2YCrCb)[:,:,1:].copy()


def chroma_agreement(previous,current,mx,my):
    if previous is None or previous.shape!=current.shape:return np.zeros(current.shape[:2],bool)
    old=cv.remap(previous,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
    return np.max(cv.absdiff(old,current),axis=2)<24


class ShotReview:
    def __init__(self):
        self.previous=None;self.previous_color=None;self.previous_mask=None;self.previous_output=None
        self.frames=0;self.cuts=0;self.uncertain=0;self.valid_masks=0
        self.black=0;self.clipped=0;self.detail_loss=0;self.exposure_jump=0
        self.motion=0.;self.budget=1.;self.source_darkening=0;self.source_rgb=None;self.discontinuity_ticks=[];self.missing_ranges=[];self.missing_frames=0

    def observe(self,frame,matte,*,subject_expected=False):
        thumb=cv.resize(frame,(96,54),interpolation=cv.INTER_AREA)
        gray=cv.cvtColor(thumb,cv.COLOR_BGR2GRAY).astype(np.float32)/255
        color=cut_sample(thumb);cut=False;motion=0.
        self.source_rgb=thumb
        if self.previous is not None:
            delta=float(np.mean(np.abs(gray-self.previous)))
            cut=delta>.16 or color_cut(self.previous_color,color)
            motion=min(1.,delta/.12)
        mask=None if matte is None else cv.resize(matte,(96,54),interpolation=cv.INTER_AREA)
        valid=mask is not None and .003<float(np.mean(mask>.5))<.68
        uncertain=bool(valid and self.previous_mask is not None and not cut and mask_agreement(self.previous_mask,mask)<.18)
        if cut:self.cuts+=1;self.previous_output=None
        if uncertain:
            self.uncertain+=1
            if len(self.discontinuity_ticks)<128:self.discontinuity_ticks.append(self.frames)
        if subject_expected and (not valid or uncertain):
            self.missing_frames+=1
            if self.missing_ranges and self.missing_ranges[-1][1]==self.frames:self.missing_ranges[-1][1]=self.frames+1
            elif len(self.missing_ranges)<128:self.missing_ranges.append([self.frames,self.frames+1])
        if valid:self.valid_masks+=1
        self.frames+=1;self.previous=gray;self.previous_color=color;self.previous_mask=mask if valid else None
        self.motion=.7*self.motion+.3*motion
        # Dense movement has enough visual activity already; protect gestures.
        target=max(.25,1-.6*self.motion)
        if uncertain or cut:target=min(target,.28)
        self.budget=min(target,.8*self.budget+.2*target) if target<self.budget else .85*self.budget+.15*target
        return {'cut':cut,'uncertain':uncertain,'budget':self.budget}

    def inspect(self,output,*,relative=False):
        if self.previous is None:raise RuntimeError('Observe source first')
        thumb=cv.resize(output,(96,54),interpolation=cv.INTER_AREA)
        g=cv.cvtColor(thumb,cv.COLOR_BGR2GRAY).astype(np.float32)/255
        source=self.previous
        if g.mean()<.025 and g.std()<.025 and (source.mean()>.05 or source.std()>.04):self.black+=1
        if (g>.98).mean()>(source>.98).mean()+.08 or (relative and (thumb.max(2)>250).mean()>(self.source_rgb.max(2)>250).mean()+.12):self.clipped+=1
        if relative:
            hi=float(np.percentile(source,85));out_hi=float(np.percentile(g,85))
            if hi>=.16 and out_hi<.65*hi and float((source-g).mean())>.06:self.source_darkening+=1
        def detail(x):return float(np.abs(cv.Laplacian(x,cv.CV_32F)).mean())
        d=detail(source)
        if d>.035 and detail(g)<.35*d:self.detail_loss+=1
        if self.previous_output is not None and abs(float(g.mean())-self.previous_output)>.12:self.exposure_jump+=1
        self.previous_output=float(g.mean())

    def report(self):
        return dict(frames=self.frames,cuts=self.cuts,matte_discontinuities=self.uncertain,matte_discontinuity_ticks=list(self.discontinuity_ticks),unqualified_matte_frames=self.missing_frames,unqualified_matte_ranges=[list(r) for r in self.missing_ranges],valid_mattes=self.valid_masks,unexpected_black=self.black,added_clipping=self.clipped,detail_loss=self.detail_loss,exposure_jumps=self.exposure_jump,source_darkening=self.source_darkening,needs_review=bool(self.uncertain or self.black or self.clipped or self.detail_loss or self.exposure_jump or self.source_darkening),scope='Thumbnail technical diagnostics, not identity, aesthetics or safety certification')


def depth_light(depth, matte):
    """Relative inverse depth modulation, bounded and neutral when unqualified."""
    if depth is None or depth.ndim!=2 or not np.isfinite(depth).all() or np.ptp(depth)<.08:return None
    d=np.clip(depth,0,1)
    # Prefer distant atmosphere; do not infer metric distance or surface normals.
    far=np.clip(1-d,0,1).astype(np.float32)
    if matte is not None:far*=1-np.clip(matte,0,1)
    return far
