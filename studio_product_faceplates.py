"""Hash-bound 150% native faceplates for the approved Skelliere configuration."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
from studio_product_artisan import clean_caps
from studio_product_assembly import MODULES

HIRES_SHA='be1c259eca9e86cfcffd572fc692cf48c6e151a756efa999c6d7b435c559874e'
DISPLAY_RECTS={0:(18,108,233,252),3:(14,108,230,263)}


def read_faceplates(path,base):
    p=Path(path)
    if not p.is_file() or p.stat().st_size>8_000_000:raise ValueError('missing or oversized high-resolution capture')
    data=p.read_bytes()
    if hashlib.sha256(data).hexdigest()!=HIRES_SHA:raise ValueError('high-resolution capture digest mismatch')
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if im is None or im.shape!=(1263,1890,3) or base.shape!=(842,1260,3):raise ValueError('capture dimensions mismatch')
    im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    small=cv2.resize(im,(1260,842),interpolation=cv2.INTER_AREA)
    for x0,y0,x1,y1 in MODULES:
        delta=small[y0:y1,x0:x1].astype(np.float32)-base[y0:y1,x0:x1]
        if np.mean(np.abs(delta))>4:raise ValueError('high-resolution layout mismatch')
    return im


def crop_150(rgb,rect):
    """Pixel-center-registered source crop; keeps native extra pixels."""
    x0,y0,x1,y1=rect
    if rgb.shape!=(1263,1890,3) or not (0<=x0<x1<=1260 and 0<=y0<y1<=842):raise ValueError('invalid native crop')
    w,h=round(1.5*(x1-x0)),round(1.5*(y1-y0))
    xs=1.5*(x0+(np.arange(w,dtype=np.float32)+.5)*(x1-x0)/w)-.5
    ys=1.5*(y0+(np.arange(h,dtype=np.float32)+.5)*(y1-y0)/h)-.5
    mx,my=np.meshgrid(xs,ys);return cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def install_faceplates(stage,raw,base):
    _,mask=clean_caps(base);mask=cv2.resize(mask,(1890,1263),interpolation=cv2.INTER_NEAREST)
    cleaned=cv2.inpaint(raw,mask,6,cv2.INPAINT_TELEA)
    for j,rect in enumerate(MODULES):
        parts=stage.groups[j].GetParts();parts.InitTraversal();front=parts.GetNextProp3D();front.SetTexture(stage.texture(crop_150(cleaned,rect)))
        if j in DISPLAY_RECTS:
            a,b,c,d=DISPLAY_RECTS[j];x,y,_,_=rect;actor,_=stage.displays[j];tex=stage.texture(crop_150(raw,(x+a,y+b,x+c,y+d)));actor.SetTexture(tex);stage.displays[j]=(actor,tex)
    return mask
