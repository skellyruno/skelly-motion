"""Source-preserving lyric stage: deliberate editorial inset, not a new scene model."""
import cv2 as cv
import numpy as np


def reserved_event(event):
    # Keep short-word depth choreography. Already-selected long words and hooks get space to read.
    return len(event['text'])>=10 or event.get('kind')=='phrase'


def compose(frame,age,length,mode):
    """Fit the entire composed picture above a dedicated lyric corridor.

    No foreground is guessed. The original frame, including any emblem, is
    preserved as a whole image; text never touches its rectangle. The lower
    plane is constructed optical architecture, not measured physical depth.
    """
    h,w=frame.shape[:2]
    # Beat-cut into a full-picture inset and settle over the first few frames.
    # Fixed lower corridor throughout the cue; no letter position jumps.
    u=min(1.,age/7);settle=1-(1-u)**3
    scale=.68+.065*settle
    nh=max(2,min(int(h*.745),round(h*scale)));nw=max(2,min(w,round(w*nh/h)))
    left=(w-nw)//2;top=max(0,round((h*.755-nh)/2));bottom=top+nh
    # Low-key source-derived surround, not an artificial person or new footage.
    small=cv.resize(frame,(max(2,w//16),max(2,h//16)),interpolation=cv.INTER_AREA)
    blur=cv.resize(cv.GaussianBlur(small,(0,0),1.1),(w,h),interpolation=cv.INTER_LINEAR)
    y=np.linspace(0,1,h,dtype=np.float32)[:,None];x=np.linspace(-1,1,w,dtype=np.float32)[None,:]
    rim=np.exp(-((np.abs(x)-.83)/.14)**2)*np.exp(-((y-.41)/.58)**2)
    color=np.float32((.04,.37,.10) if mode=='skelly_signature' else (.11,.19,.15))
    canvas=np.clip(blur*.24+rim[...,None]*color*.20,0,1)
    canvas[top:bottom,left:left+nw]=cv.resize(frame,(nw,nh),interpolation=cv.INTER_AREA)
    # Thin structural edge outside the image, leaving all source pixels intact.
    line=max(1,round(h*.005));edge=min(h-1,round(h*.765));canvas[edge:edge+line,int(w*.09):int(w*.91)]=color*.45
    cover=np.zeros((h,w),np.float32);cover[min(h,edge+2*line):,:]=1.
    return canvas,cover,(left,top,nw,nh)
