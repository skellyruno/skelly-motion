"""Clock-exact extruded glyph planes. Relative-depth occlusion, not a 3D scene mesh."""
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from studio_cinematic_captions import words_on_clock
from studio_impact_words import choose


def select(words,total,layers,controls=None):
    """Only schedule fully contained events inside shared cinematic shots."""
    from studio_evolution import config,ACTIVE_MODES
    eligible=[x for x in layers if x.get('kind')=='editorial' and x.get('mode') in ACTIVE_MODES and config(x).get('shared_sync')]
    excluded=[]
    def allowed(r):
        match=next((x for x in eligible if x['at']<=r['start'] and r['end']<=x['at']+x['length']),None)
        if match is None or (match['at']==0 and config(match).get('original_emblem') and r['start']<36):excluded.append(r['start']);return False
        if any(x.get('kind') in ('title','tracked','visual','participant') and x['at']<r['end'] and r['start']<x['at']+x['length'] for x in layers):
            excluded.append(r['start']);return False
        return True
    def salience(r):
        if controls is None:return 0.
        # Measure nearby audio emphasis, without moving the authored word onset.
        at=r['start'];span=controls[max(0,at-2):min(total,at+5),:6]
        return float(span.max()) if span.size else 0.
    events=choose(words_on_clock(words,total),total,eligible=allowed,salience=salience) if words else []
    return events,excluded


def recognized_words(rows,duration):
    """Require actual reported word confidence; do not prompt or invent motifs."""
    from studio_sequence_vocal import measured
    words=[w for line in measured(rows,duration) for w in line['words']]
    accepted=[];gap=False
    for w in words:
        if w.get('probability',0)<.65:gap=True;continue
        accepted.append(dict(w,**({'phrase_break':True} if gap else {})));gap=False
    return accepted


def corroborate_words(vocal_rows,mix_rows,duration):
    """Conservative visual-word agreement, not a verified lyric transcript.

    Same-model passes on separated vocal and mixture share biases. Require
    matching normalized words, high confidence and close measured onsets;
    preserve the vocal timestamp rather than averaging or moving it.
    """
    from studio_voice_alignment import normalized
    vocal=recognized_words(vocal_rows,duration);mix=recognized_words(mix_rows,duration)
    accepted=[];cursor=0;previous_v=-2;previous_m=-2
    for vi,word in enumerate(vocal):
        token=normalized(word['text'])
        if not token:continue
        while cursor<len(mix) and mix[cursor]['start']<word['start']-.25:cursor+=1
        candidates=[]
        for j in range(cursor,len(mix)):
            other=mix[j]
            if other['start']>word['start']+.25:break
            if normalized(other['text'])==token and min(word['end'],other['end'])>max(word['start'],other['start']):
                candidates.append((abs(other['start']-word['start']),j))
        if candidates:
            _,j=min(candidates)
            gap=vi!=previous_v+1 or j!=previous_m+1 or word.get('phrase_break') or mix[j].get('phrase_break')
            accepted.append(dict(word,**({'phrase_break':True} if gap else {})));cursor=j+1;previous_v=vi;previous_m=j
    return accepted,{'vocal_confident':len(vocal),'mix_confident':len(mix),'corroborated':len(accepted),'onset_tolerance_seconds':.25,'scope':'Same-model agreement; not human-verified lyrics'}


def glyph(text,w,h):
    size=max(10,round(h*.24));maxw=round(w*.82)
    while True:
        try:font=ImageFont.truetype('DejaVuSans-Bold.ttf',size)
        except OSError:font=ImageFont.load_default(size=size)
        box=font.getbbox(text,stroke_width=1)
        if box[2]-box[0]<=maxw or size<=10:break
        size-=max(1,size//12)
    width=box[2]-box[0]+8;height=box[3]-box[1]+8
    im=Image.new('L',(width,height));ImageDraw.Draw(im).text((4-box[0],4-box[1]),text,font=font,fill=255,stroke_width=1)
    scale=min(1.,w*.82/im.width,h*.36/im.height)
    if scale<1:im=im.resize((max(2,round(im.width*scale)),max(2,round(im.height*scale))),Image.Resampling.LANCZOS)
    return np.asarray(im,dtype=np.float32)/255


class SceneWords:
    def __init__(self,events,w,h,mode,*,staging=False):
        self.events=events;self.w=w;self.h=h;self.mode=mode;self.cache={};self.positions={};self.visible=set();self.occluded=0;self.depth_qualified=0;self.frames=0;self.visibility=[];self.repositions={};self.unqualified_subject_frames=0;self.glyph_scales={};self.visible_motifs=set();self.staging=staging;self.staged_frames=0;self.staged_without_matte=0;self.staged_events=set()

    def apply(self,frame,matte,depth,i,*,subject_expected=False):
        event=next((x for x in self.events if x['start']<=i<x['end']),None)
        if event is None:return frame
        start=event['start'];age=i-start;length=event['end']-start
        h,w=self.h,self.w
        # Missing foreground evidence must not silently turn a behind-person
        # word into a full-screen overlay on the performer. Keep its clock.
        valid=matte is not None and matte.shape==(h,w) and .003<float((matte>.5).mean())<.68
        from studio_lyric_stage import reserved_event,compose
        staged=self.staging and reserved_event(event)
        if subject_expected and not valid and not staged:
            self.unqualified_subject_frames+=1;self.visibility.append(0.)
            return frame
        if start not in self.cache:
            mask=glyph(event['text'],w,h)
            if staged:
                factor=min(1.,w*.80/mask.shape[1],h*.155/mask.shape[0])
                if factor<1.:mask=cv.resize(mask,(max(2,round(mask.shape[1]*factor)),max(2,round(mask.shape[0]*factor))),interpolation=cv.INTER_AREA)
                self.glyph_scales[start]=factor;self.positions[start]=(w*.5,h*.88)
            self.cache[start]=mask
        mask=self.cache[start];gh,gw=mask.shape
        # Use the same combined visibility mask for placement and compositing.
        cover=np.ones((h,w),np.float32);qualified=False
        if staged:
            frame,cover,_=compose(frame,age,length,self.mode)
            self.staged_frames+=1;self.staged_events.add(start)
            if subject_expected and not valid:self.staged_without_matte+=1
        elif valid:
            from studio_scene_polish import behind_possible
            cover=1-np.clip(matte,0,1)
            if behind_possible(matte,depth):
                plane=(float(np.percentile(depth[matte>.8],25))+float(np.percentile(depth[matte<.1],75)))*.5
                cover*=1-np.clip((depth-plane)/.10,0,1);qualified=True
        # Pick a stable, readable placement from actual foreground occupancy.
        # Prefer modest occlusion; never cover the performer to recover a word.
        if start not in self.positions:
            preferred=.27 if self.mode not in ('kinetic_underground','nocturnal_ritual') else .71
            occupied=1-cover
            choices=[]
            # Long words need room to breathe. Prefer the original scale, but
            # permit smaller legible lettering if the full-width glyph would
            # lose its center behind the performer. No foreground overlay.
            scales=(1.,.82,.66,.52) if len(event['text'])>=8 and valid else (1.,)
            for factor in scales:
                resized=mask if factor==1. else cv.resize(mask,(max(2,round(gw*factor)),max(2,round(gh*factor))),interpolation=cv.INTER_AREA)
                rh,rw=resized.shape
                if factor<1. and rh<h*.085:continue
                mass=max(1.,float(resized.sum()))
                for y in (preferred,1-preferred,.50,.17,.83):
                    for x in (.50,.35,.65,.20,.80):
                        cx=float(np.clip(x*w,rw*.57,w-rw*.57));cy=float(np.clip(y*h,rh*.59,h-rh*.59))
                        px,py=round(cx-rw/2),round(cy-rh/2);crop=occupied[py:py+rh,px:px+rw]
                        if crop.shape!=resized.shape:continue
                        overlap=float((crop*resized).sum()/mass)
                        score=abs(overlap-.08)+max(0.,overlap-.16)*6+abs(x-.5)*.13+abs(y-preferred)*.12+.24*(1-factor)
                        choices.append((score,-factor,cx,cy))
            if choices:
                _,neg,cx,cy=min(choices);factor=-neg
                self.positions[start]=(cx,cy);self.glyph_scales[start]=factor
                if factor<1.:
                    self.cache[start]=cv.resize(mask,(max(2,round(gw*factor)),max(2,round(gh*factor))),interpolation=cv.INTER_AREA)
                    mask=self.cache[start];gh,gw=mask.shape
            else:self.positions[start]=(w*.5,preferred*h);self.glyph_scales[start]=1.
        cx,cy=self.positions[start]
        t=min(1.,age/7);settle=1-(1-t)**3;scale=.72+.28*settle if self.mode=='cinematic_surrealism' else 1.12-.12*settle
        skew=(1-settle)*(.15 if self.mode in ('liquid_chrome','kinetic_underground') else -.10)
        dx=gw*scale*.5;dy=gh*scale*.5
        quad=np.float32([[cx-dx,cy-dy+skew*gh],[cx+dx,cy-dy-skew*gh],[cx+dx*(1-.08*(1-t)),cy+dy],[cx-dx*(1-.08*(1-t)),cy+dy]])
        mat=cv.getPerspectiveTransform(np.float32([[0,0],[gw-1,0],[gw-1,gh-1],[0,gh-1]]),quad)
        front=cv.warpPerspective(mask,mat,(w,h))
        # A camera move or moving performer can invalidate an initially good
        # placement. Move only when readability is severely compromised, and
        # only when the actual projected glyph has a substantially better fit.
        initial=float((front*cover).sum()/max(1.,front.sum()))
        if not staged and initial<.40 and self.repositions.get(start,0)<2:
            ys,xs=np.where(front>.001)
            if len(xs):
                x0,x1,y0,y1=int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
                patch=front[y0:y1,x0:x1];mass=max(1.,float(patch.sum()));choices=[]
                for dx in (0,-round(w*.12),round(w*.12),-round(w*.24),round(w*.24)):
                    for dy in (0,-round(h*.16),round(h*.16),-round(h*.32),round(h*.32)):
                        if not 0<=x0+dx<x1+dx<=w or not 0<=y0+dy<y1+dy<=h:continue
                        visible=float((patch*cover[y0+dy:y1+dy,x0+dx:x1+dx]).sum()/mass)
                        if visible>=.57 and visible>=initial+.22:
                            choices.append((abs(dx)/w+abs(dy)/h+(1-visible)*.35,dx,dy))
                if choices:
                    _,dx,dy=min(choices);front=cv.warpAffine(front,np.float32([[1,0,dx],[0,1,dy]]),(w,h))
                    self.positions[start]=(cx+dx,cy+dy);self.repositions[start]=self.repositions.get(start,0)+1
        n=max(2,round(h*.018));k=np.zeros((n+1,round(n*.65)+1),np.uint8)
        cv.line(k,(k.shape[1]-1,n),(0,0),1,1)
        extrude=cv.dilate(front,k,anchor=(k.shape[1]-1,n))
        ink=np.float32([.20,.96,.35] if event['priority'] else [.93,.93,.93]);fade=min(1.,(length-age)/5)
        # Directional bevel shading and a soft contact shadow on visible
        # background only. Estimate local illumination from the actual picture;
        # this is image-space lighting, not calibrated world geometry.
        light=cv.GaussianBlur(cv.resize(frame,(48,27),interpolation=cv.INTER_AREA),(5,5),1.2)
        light=cv.resize(light,(w,h),interpolation=cv.INTER_LINEAR).mean(axis=2)
        grad=cv.Sobel(front,cv.CV_32F,1,0,ksize=3)+cv.Sobel(front,cv.CV_32F,0,1,ksize=3)
        bevel=np.clip(.84+.18*light+.13*np.clip(grad,-1,1),.67,1.15)
        shadow=cv.GaussianBlur(cv.warpAffine(front,np.float32([[1,0,n*.6],[0,1,n*.9]]),(w,h)),(0,0),max(.7,n*.6))
        frame=frame*(1-(shadow*cover*fade*.32)[...,None])
        ink=np.clip(ink[None,None,:]*bevel[...,None]+np.maximum(grad,0).clip(0,1)[...,None]*.06,0,1)
        if qualified:self.depth_qualified+=1
        if float((front*(1-cover)).sum())>1:self.occluded+=1
        alpha=np.clip(extrude-front*.85,0,1)*cover*fade*.75
        out=frame+(ink*.22-frame)*alpha[...,None]
        alpha=front*cover*fade*.92
        self.visibility.append(float((front*cover).sum()/max(1.,front.sum())))
        if float(alpha.sum())>1:
            self.visible.add(start);self.frames+=1
            if event.get('motif'):self.visible_motifs.add(event['motif'])
        out=out+(ink-out)*alpha[...,None]
        return out

    def report(self):return {'planned':len(self.events),'visible_events':len(self.visible),'visible_frames':self.frames,'matte_occluded_frames':self.occluded,'depth_qualified_frames':self.depth_qualified,'minimum_visible_fraction':round(min(self.visibility),4) if self.visibility else None,'readability_repositions':sum(self.repositions.values()),'unqualified_subject_frames':self.unqualified_subject_frames,'minimum_glyph_scale':min(self.glyph_scales.values(),default=None),'visible_motifs':sorted(self.visible_motifs),'staged_events':len(self.staged_events),'staged_frames':self.staged_frames,'staged_without_matte':self.staged_without_matte,'scope':'Animated perspective glyph planes, image-space bevel lighting and relative-depth/matte occlusion; not metric 3D'}
