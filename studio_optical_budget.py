"""Bounded shared environmental light; no synthetic subject reconstruction."""
import cv2 as cv
import numpy as np


def illuminate(source,optical,alpha):
    """Use a single opacity budget and limit the positive luma contribution.

    A dark recorded region may contain texture worth preserving. The light
    can reveal it, but cannot replace its entire tonal range with diffuse ink.
    Limits apply to the added luma, not the source's existing brightness.
    """
    y=cv.transform(source,np.array([[.0722,.7152,.2126]],np.float32))
    candidate=np.clip(optical,0,1)-source
    increase=cv.transform(candidate,np.array([[.0722,.7152,.2126]],np.float32))
    requested=np.clip(alpha,0,.65)
    # Dark areas get a small absolute allowance plus a source-relative allowance.
    cap=.012+.30*y
    actual=np.minimum(requested,cap/np.maximum(increase,1e-6))
    limited=bool(np.any(actual<requested-.001))
    return np.clip(source+candidate*actual[...,None],0,1),limited
