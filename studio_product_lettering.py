"""Source-verified independent header lettering for the reviewed Skelliere rack.
Only the eight static brand/title lines are replaced; controls, readouts, ticks,
logos and other native artwork remain capture-derived. No font files distributed.
"""
from pathlib import Path
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_product_faceplates import crop_150
from studio_product_assembly import MODULES

# Native paintNativeFace source strings, approved studio layout, 150% crop coordinates.
TITLES=('OPTO C (LEGACY)','BELL 73','TAPE ECHO','JET')
# Exclude decorative rules from title recognition/reconstruction.
TITLE_X=((42,332),(113,253),(86,281),(150,224))


def _glyph(font_path, text, tracking):
    font=ImageFont.truetype(str(font_path),160)
    widths=[font.getlength(c) for c in text]; advance=tracking*160
    im=Image.new('L',(math.ceil(sum(widths)+max(0,len(text)-1)*advance)+80,260));d=ImageDraw.Draw(im);x=30.
    for c,w in zip(text,widths):
        d.text((x,16),c,font=font,fill=255);x+=w+advance
    box=im.getbbox()
    if not box:raise ValueError('empty glyph run')
    return np.asarray(im.crop(box))


def _match(roi, text, fonts, dark):
    # The native background is slowly varying here. Median estimate rejects ink.
    g=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(np.float32)
    background=cv2.medianBlur(g.astype(np.uint8),21).astype(np.float32)
    ink=np.array([41,34,25] if dark else [240,228,205],np.float32)
    ink_gray=float(ink@[.299,.587,.114]);denom=np.maximum(50,np.abs(background-ink_gray))
    contrast=(background-g if dark else g-background)/denom
    alpha=np.clip(contrast,0,1)
    ys,xs=np.where(alpha>.48)
    if len(xs)<35:raise ValueError('missing native lettering evidence')
    a,b,c,d=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    target=alpha[b:d,a:c]>.48;best=None
    for path in fonts:
        for tracking in (0,.025,.05,.075,.10,.15,.20):
            glyph=_glyph(path,text,tracking)
            small=cv2.resize(glyph,(c-a,d-b),interpolation=cv2.INTER_AREA)>122
            score=float(np.count_nonzero(small&target)/max(1,np.count_nonzero(small|target)))
            if best is None or score>best[0]:best=(score,glyph,Path(path).name,tracking)
    return (a,b,c,d),best,ink,alpha


def build_header(panel,index,fonts_sans,fonts_serif,*,scale=4,min_score=.48):
    """Create a clean substrate and separate supersampled RGBA lettering layer.
    Match outline shape to genuine source before accepting a font. A poor match
    fails closed rather than silently changing the approved typography.
    """
    if type(index)!=int or not 0<=index<4 or panel.dtype!=np.uint8 or panel.ndim!=3 or panel.shape[2]!=3 or panel.shape[0]!=993 or not 360<=panel.shape[1]<=380:raise ValueError('reviewed 150% module required')
    if scale not in (2,4) or not .4<=min_score<=1:raise ValueError('invalid lettering quality')
    x0,x1=TITLE_X[index];regions=((panel.shape[1]//2-42,50,panel.shape[1]//2+42,75,'SKELL',fonts_sans),(x0,79,x1,114,TITLES[index],fonts_serif))
    mask=np.zeros(panel.shape[:2],np.uint8);layer=np.zeros((122*scale,panel.shape[1]*scale,4),np.uint8);reports=[]
    for x,y,r,b,text,fonts in regions:
        box,best,ink,alpha=_match(panel[y:b,x:r],text,fonts,index==0)
        score,glyph,font,tracking=best
        if score<min_score:raise ValueError(f'lettering match below threshold: {text}: {score:.3f}')
        a,c,d,e=box;gx,gy=x+a,y+c;gw,gh=d-a,e-c
        # Remove original ink plus its one-pixel offset relief; leave surrounding panel intact.
        rm=(alpha>.09).astype(np.uint8)*255
        rm=cv2.dilate(rm,np.ones((3,3),np.uint8));mask[y:b,x:r]|=rm
        aa=cv2.resize(glyph,(gw*scale,gh*scale),interpolation=cv2.INTER_CUBIC)
        dest=layer[gy*scale:(gy+gh)*scale,gx*scale:(gx+gw)*scale];dest[:,:,:3]=ink;dest[:,:,3]=aa
        reports.append({'text':text,'font':font,'tracking':tracking,'score':score,'box':[gx,gy,gw,gh]})
    substrate=cv2.inpaint(panel,mask,3,cv2.INPAINT_TELEA)
    return substrate,layer,mask,reports


def composite_header(substrate,layer,scale=4):
    """Rasterize independent vector-font ink over the native substrate at target resolution."""
    h,w=substrate.shape[:2];out=cv2.resize(substrate,(w*scale,h*scale),interpolation=cv2.INTER_CUBIC)
    a=layer[:,:,3:4].astype(np.float32)/255;area=out[:layer.shape[0]]
    # The native header relief shadow is subtle and offsets one logical pixel.
    sh=cv2.GaussianBlur(a[:,:,0],(0,0),max(.5,.45*scale));sh=np.roll(sh,scale,axis=0);sh[:scale]=0
    shadow=np.array([248,229,197] if np.mean(layer[:,:,0][layer[:,:,3]>200])<80 else [15,13,10],np.float32)
    bg=area.astype(np.float32)*(1-.33*sh[:,:,None])+shadow*.33*sh[:,:,None]
    area[:]=np.uint8(np.clip(bg*(1-a)+layer[:,:,:3]*a,0,255))
    return out


def install_lettering(stage,raw,base,fonts_sans,fonts_serif,*,scale=2,min_score=.48):
    from studio_product_artisan import clean_caps
    _,mask=clean_caps(base);mask=cv2.resize(mask,(1890,1263),interpolation=cv2.INTER_NEAREST)
    cleaned=cv2.inpaint(raw,mask,6,cv2.INPAINT_TELEA);reports=[]
    # Validate all four before mutating stage. New materials only on the front plane.
    prepared=[]
    for j,rect in enumerate(MODULES):
        panel=crop_150(cleaned,rect);substrate,layer,_,report=build_header(panel,j,fonts_sans,fonts_serif,scale=scale,min_score=min_score)
        prepared.append(composite_header(substrate,layer,scale));reports.extend(report)
    for j,panel in enumerate(prepared):
        parts=stage.groups[j].GetParts();parts.InitTraversal();front=parts.GetNextProp3D();front.SetTexture(stage.texture(panel))
    return reports
