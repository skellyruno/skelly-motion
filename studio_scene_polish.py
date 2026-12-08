"""Adaptive scene finishing: preserve performance, original artwork and source clock."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def continuity_ok(prior, current):
    """Require overlap and bounded area when a motion-checked prior exists."""
    if prior is None:return True
    a=prior>.55;b=current>.55
    na=int(a.sum());nb=int(b.sum())
    if not na or not nb:return False
    return .30<=nb/na<=3.3 and np.count_nonzero(a&b)/min(na,nb)>=.22


def safe_grade(source, styled, matte, strength):
    """Conservative local visibility recovery, not physical inverse rendering."""
    weights=np.array([.0722,.7152,.2126],np.float32)
    src=cv.transform(source,weights[None,:]);dst=cv.transform(styled,weights[None,:])
    # Preserve shadows and real highlights; avoid broad washes or metallic flattening.
    floor=src*.78
    if matte is not None:floor=src*(.78+.20*matte)
    restore=np.clip((floor-dst)/np.maximum(src-dst,.02),0,.85)
    if matte is not None:
        # Protect readable foreground against an overly strong artistic color field.
        chroma=np.abs(styled-source).mean(axis=2)
        restore=np.maximum(restore,matte*np.clip((chroma-.14)*1.6,0,.45)*strength)
    restore=cv.GaussianBlur(restore,(3,3),.55)
    out=styled+(source-styled)*restore[...,None]
    # Hue-preserving soft highlight compression, anchored to original exposure.
    peak=out.max(axis=2);limit=np.maximum(.96,source.max(axis=2))
    gain=np.minimum(1,limit/np.maximum(peak,1e-6))
    return out*gain[...,None],float(np.mean(restore>.05))


def graphic_plate(width,height,heading,sub,palette):
    """Small transparent lower-third texture; never truncate authored text."""
    maxw=max(12,round(width*.82));maxh=max(12,round(height*.23))
    def font(size,bold=False):
        try:return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',max(6,size))
        except OSError:return ImageFont.load_default()
    im=Image.new('RGBA',(maxw,maxh));d=ImageDraw.Draw(im)
    title=heading.upper();size=max(6,round(min(height*.060,width*.07)))
    if ''.join(c for c in title.casefold() if c.isalnum())==''.join(c for c in sub.casefold() if c.isalnum()):sub=''
    while size>6 and d.textlength(title,font=font(size,True))>maxw-8:size-=1
    large=font(size,True);small=font(max(6,round(size*.56)))
    # Tiny previews can omit the optional subtitle, never silently truncate the title.
    if d.textlength(title,font=large)>maxw-8:return None
    rgb=tuple(int(np.clip(c,0,1)*255) for c in palette[::-1]);pad=max(2,round(height*.010))
    tw=int(np.ceil(d.textlength(title,font=large)))
    box=d.textbbox((0,0),title,font=large,anchor='lt');th=box[3]-box[1]
    sw=int(np.ceil(d.textlength(sub,font=small)));sb=d.textbbox((0,0),sub,font=small,anchor='lt');sh=sb[3]-sb[1]
    sub_ok=bool(sub) and sw<=maxw-2*pad and th+sh+5*pad<=maxh
    cw=min(maxw,max(tw,sw if sub_ok else 0)+2*pad);ch=min(maxh,th+(sh if sub_ok else 0)+5*pad)
    if ch<th+2*pad:return None
    d.rounded_rectangle((0,0,cw-1,ch-1),radius=pad,fill=(5,7,8,150))
    d.rectangle((pad,pad, min(cw-pad-1,pad+max(2,cw//5)),pad+max(1,pad//3)),fill=(*rgb,255))
    d.text((pad,2*pad),title,font=large,fill=(239,239,232,255),anchor='lt',stroke_width=0)
    if sub_ok:d.text((pad,3*pad+th),sub,font=small,fill=(208,212,209,255),anchor='lt')
    return np.asarray(im.crop((0,0,cw,ch)),np.uint8)


def graphic_position(frame,plate,matte):
    h,w=frame.shape[:2];ph,pw=plate.shape[:2];x=max(0,round(w*.055));y=max(0,h-ph-round(h*.085))
    options=[(x,y),(max(0,w-pw-x),y),(x,round(h*.08)),(max(0,w-pw-x),round(h*.08))]
    def cost(item):
        u,v=item;patch=frame[v:v+ph,u:u+pw];occ=0 if matte is None else float(matte[v:v+ph,u:u+pw].mean())
        return occ*4+float(patch.std())*.12+float(patch.mean())*.08
    return min(enumerate(options),key=lambda item:(cost(item[1])+.045*item[0],item[0]))[1]


def composite_plate(frame,plate,position,opacity):
    if plate is None or opacity<=0:return frame
    x,y=position;h,w=plate.shape[:2];crop=frame[y:y+h,x:x+w]
    if crop.shape[:2]!=(h,w):return frame
    a=plate[:,:,3:4].astype(np.float32)*(opacity/255)
    crop[:]=crop*(1-a)+plate[:,:,:3][:,:,::-1].astype(np.float32)*(a/255)
    return frame


def behind_possible(matte,depth):
    """Require spatial foreground and background depth separation before a large mark."""
    if matte is None or depth is None or matte.shape!=depth.shape or not np.isfinite(depth).all():return False
    fg=matte>.8;bg=matte<.1
    if not .04<=float(fg.mean())<=.42 or bg.mean()<.35:return False
    return float(np.percentile(depth[fg],25)-np.percentile(depth[bg],75))>.10


def animated_emblem(frame,alpha,color,opacity,position,phase,matte=None,depth=None):
    """Scale only the pinned artwork. Optional relative depth is an occlusion proxy."""
    h,w=frame.shape[:2];phase=float(np.clip(phase,0,1));scale=.30+.12*phase if position=='center' else .19+.10*phase
    if position=='behind':
        if not behind_possible(matte,depth):return frame
        scale=.60+.18*phase
    edge=max(4,min(min(h,w),round(min(h,w)*scale)))
    mark=cv.resize(alpha,(edge,edge),interpolation=cv.INTER_AREA if edge<=alpha.shape[0] else cv.INTER_LINEAR)
    x=(w-edge)//2 if position in ('center','behind') else (round(w*.055) if position=='left' else w-edge-round(w*.055))
    y=(h-edge)//2 if position in ('center','behind') else round(h*.075)
    x=max(0,min(w-edge,x));y=max(0,min(h-edge,y));a=mark*float(np.clip(opacity,0,1))
    if matte is not None:
        m=matte[y:y+edge,x:x+edge];a*=1-np.clip(m,0,1)
        if depth is not None and depth.shape==(h,w) and np.isfinite(depth).all():
            # Use local background depth only with adequate support and spread.
            d=depth[y:y+edge,x:x+edge];bg=d[m<.1]
            if len(bg)>=max(32,edge*edge//4) and np.ptp(bg)>.12:
                plane=float(np.percentile(bg,35));a*=1-np.clip((d-plane-.13)/.20,0,.9)
    crop=frame[y:y+edge,x:x+edge];crop[:]=crop*(1-a[...,None])+np.asarray(color,np.float32)*a[...,None]
    return frame


def compare_reports(reports):
    """Technical comparison, not aesthetic selection. Keep all candidates."""
    ranked=[]
    for i,r in enumerate(reports):
        q=r['technical_review'];n=max(1,q['frames']);codec=r.get('codec_review') or {}
        from studio_quality_refine import DEFECTS
        damage=sum(q.get(k,0) for k in DEFECTS)/n
        ranked.append((bool(codec.get('needs_review')),round(damage,6),i))
    best=min(ranked)[:2] if ranked else None
    return {'technical_candidates':[i for flag,damage,i in ranked if (flag,damage)==best], 'scope':'Equal best sampled technical defect rate; owner decides artistic quality'}


def graphic_visibility(plate,position,matte,previous=1.):
    """Stable lower-third: fade rather than jump when the performer crosses it.

    Use alpha-weighted coverage of visible artwork, not the bounding box.
    Decrease immediately to protect the subject; recover over several frames.
    """
    if matte is None:return min(1.,previous+.16)
    x,y=position;h,w=plate.shape[:2];crop=matte[y:y+h,x:x+w]
    if crop.shape!=(h,w):return 0.
    alpha=plate[:,:,3].astype(np.float32)/255
    coverage=float(np.sum(alpha*np.clip(crop,0,1))/max(1e-6,float(alpha.sum())))
    target=float(np.clip((.34-coverage)/.24,0,1))
    return min(target,previous+.16)
