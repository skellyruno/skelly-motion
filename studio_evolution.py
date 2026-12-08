"""Opt-in reference-inspired shot compositor on the existing editorial layer clock.
Uses verified optional person probabilities, not identity or synthetic person masks.
No model downloads, no arbitrary expressions, no audio changes inside this layer.
"""
from collections import deque
import math, os, subprocess, tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
from studio_media_probe import stamp, canonical_pts
import studio_signature_finish as finish
import studio_adaptive_finish as adaptive
import studio_finish_edges as edges
import studio_scene_polish as polish
import studio_narrative_finish as narrative_finish
import studio_quality_refine as quality_refine
import studio_shared_direction as shared

ACTIVE_MODES=set(shared.PROFILES)
MODES=ACTIVE_MODES|{'violet_editorial'}
PALETTES={'green':(.10,.86,.27),'violet':(.72,.20,.56),'white':(.82,.87,.86),'amber':(.16,.44,.79),'red':(.13,.20,.82)}
LABELS={'violet_editorial':'VIOLET EDITORIAL','nocturnal_ritual':'NOCTURNAL RITUAL','liquid_chrome':'LIQUID CHROME','liminal_echo':'LIMINAL HORROR','skelly_signature':'SKELLY SIGNATURE','kinetic_underground':'KINETIC UNDERGROUND','cinematic_surrealism':'CINEMATIC SURREALISM','all_fusion':'ALL FUSION'}
MAX_FRAMES=900

def config(layer):
    mode=layer.get('mode');strength=layer.get('strength',.75);seed=layer.get('seed',59)
    title=layer.get('heading','');subject=layer.get('subject',True)
    region=layer.get('region',[.0,.0,1.,1.]);palette=layer.get('palette','green')
    if not isinstance(palette,str) or palette not in PALETTES:raise ValueError('Invalid direction palette')
    if mode not in MODES or type(strength) not in (int,float) or not math.isfinite(strength) or not .15<=strength<=1:raise ValueError('Invalid cinematic direction')
    if type(seed) is not int or not 0<=seed<=999999 or type(subject) is not bool:raise ValueError('Invalid direction controls')
    if not isinstance(title,str) or len(title)>48 or any(ord(c)<32 for c in title):raise ValueError('Invalid editorial heading')
    if not isinstance(region,(list,tuple)) or len(region)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in region):raise ValueError('Invalid subject region')
    x,y,w,h=region
    if min(x,y)<0 or min(w,h)<.1 or x+w>1.000001 or y+h>1.000001:raise ValueError('Invalid subject region')
    result=dict(mode=mode,delay_frames=8,strength=float(strength),seed=seed,heading=title,subject=subject,region=list(region))
    if 'palette' in layer or mode=='skelly_signature':result['palette']=palette
    for key in ('music_sync','original_emblem','restore_detail','adaptive_finish','relative_depth','shared_sync'):
        if key in layer:
            if type(layer[key]) is not bool:raise ValueError('Invalid direction finishing switch')
            result[key]=layer[key]
    if mode in shared.NEW_MODES:
        for key in ('music_sync','shared_sync','adaptive_finish','original_emblem','restore_detail'):result.setdefault(key,True)
    return result


def ease(x):
    x=float(np.clip(x,0,1));return x*x*(3-2*x)


def window(i,a,b,edge=18):
    return ease((i-a)/edge)*ease((b-i)/edge)


def detail_score(frame, alpha=None):
    """Readable detail, not overall brightness or a semantic jewelry detector."""
    g=cv.cvtColor(cv.resize(frame,(160,90)),cv.COLOR_BGR2GRAY).astype(np.float32)/255
    if alpha is not None:
        mask=cv.resize(alpha,(160,90))>.45
    else:mask=g>max(.06,float(np.percentile(g,80)))
    if mask.sum()<15:return 0.
    edge=np.abs(cv.Laplacian(g,cv.CV_32F));return round(float(np.clip(edge[mask].mean()*4+g[mask].std()*2,0,1)),4)


class RenderModels:
    """Lazy, export-local model sessions. Trackers still reset at every shot."""
    def __init__(self):
        self.person=None;self.depth=None;self.music=shared.MusicClock();self.impact=[]

    def performer(self):
        if self.person is None and os.environ.get('SKELLYMOTION_PERFORMER_MODELS'):
            from studio_performer import Performer
            self.person=Performer(mask=True)
        return self.person

    def relative_depth(self):
        if self.depth is None and os.environ.get('SKELLYMOTION_DEPTH_MODELS'):
            from studio_scene_depth import RelativeDepth
            self.depth=RelativeDepth()
        return self.depth


class Matte:
    """Fresh exposure-assisted inference every other tick, short flow transport.
    Do not propagate through cuts, competing components or long missing runs.
    The supplied region is a spatial selection, never a person's identity.
    """
    def __init__(self,model,region,*,focused=False):
        self.model=model;self.region=region;self.gray=None;self.prev=None;self.misses=0;self.i=0
        self.fresh=0;self.warped=0;self.rejected=0;self.cuts=0;self.reused=0;self.last_area=None;self.discontinuities=0
        self.focused=focused;self.focused_frames=0;self.recovered_fragments=0;self.cut_color=None;self.motion_color=None;self.color_rejected_pixels=0;self.exposure_checks=0;self.exposure_agreements=0
        self.lut=np.rint(255*(np.arange(256)/255)**.60).astype(np.uint8)

    def update(self,frame):
        h,w=frame.shape[:2];scale=320/max(h,w);sw=max(32,round(w*scale));sh=max(32,round(h*scale));small=cv.resize(frame,(sw,sh),interpolation=cv.INTER_AREA)
        low_light=cv.cvtColor(small,cv.COLOR_BGR2GRAY).mean()<65
        lifted=cv.LUT(cv.GaussianBlur(small,(3,3),.6),self.lut) if low_light else small
        gray=cv.cvtColor(lifted,cv.COLOR_BGR2GRAY);prior=None;cut=False
        color=adaptive.cut_sample(small) if self.focused else None
        motion_color=adaptive.chroma_frame(small) if self.focused else None
        if self.gray is not None:
            cut=cv.absdiff(self.gray,gray).mean()>42 or (self.focused and adaptive.color_cut(self.cut_color,color))
            if cut:self.prev=None;self.misses=0;self.last_area=None;self.cuts+=1
            elif self.prev is not None:
                flow=cv.calcOpticalFlowFarneback(gray,self.gray,None,.5,3,17,3,5,1.15,0)
                yy,xx=np.indices(gray.shape,dtype=np.float32);mx,my=xx+flow[:,:,0],yy+flow[:,:,1]
                old=cv.remap(self.gray,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
                reverse=cv.calcOpticalFlowFarneback(self.gray,gray,None,.5,3,17,3,5,1.15,0)
                agreement=np.linalg.norm(flow+cv.remap(reverse,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT),axis=2)<1.8
                valid=agreement&(cv.absdiff(gray,old)<24)&(mx>=1)&(mx<sw-1)&(my>=1)&(my<sh-1)
                if self.focused:
                    chroma_ok=adaptive.chroma_agreement(self.motion_color,motion_color,mx,my)
                    self.color_rejected_pixels+=int((valid&~chroma_ok).sum());valid &= chroma_ok
                prior=cv.remap(self.prev,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)*valid
                core=prior>.55
                if core.sum()<12 or core.sum()<.55*(self.prev>.55).sum():prior=None
        x,y,rw,rh=self.region;allowed=np.zeros(gray.shape,np.float32);allowed[round(y*sh):round((y+rh)*sh),round(x*sw):round((x+rw)*sw)]=1
        if self.i%2==0 or prior is None or self.misses:
            l,r=round(x*sw),round((x+rw)*sw);top,bottom=round(y*sh),round((y+rh)*sh)
            crop=lifted[top:bottom,l:r];q=np.asarray(self.model.probability(crop),np.float32);self.fresh+=1
            if q.shape!=crop.shape[:2] or not np.isfinite(q).all() or q.min()<0 or q.max()>1.00001:raise RuntimeError('Invalid performer model output')
            if self.focused and low_light and self.fresh%2==0:
                raw=np.asarray(self.model.probability(small[top:bottom,l:r]),np.float32);self.exposure_checks+=1
                q,agreed=narrative_finish.exposure_consensus(q,raw);self.exposure_agreements+=int(agreed)
            p=np.zeros_like(gray,dtype=np.float32);p[top:bottom,l:r]=q
            count,lab,stats,_=cv.connectedComponentsWithStats((p>.48).astype(np.uint8),8)
            ids=sorted(range(1,count),key=lambda j:int(stats[j,cv.CC_STAT_AREA]),reverse=True)
            area=float((p>.5).mean());strong=float((p>.78).mean())
            competing=len(ids)>1 and stats[ids[1],cv.CC_STAT_AREA]>=.45*stats[ids[0],cv.CC_STAT_AREA]
            trusted=bool(ids and .003<=area<=.68 and strong>=max(.001,.12*area) and not competing)
            if competing:prior=None
            if trusted and prior is not None and not polish.continuity_ok(prior,p):
                # A valid mask can still be the wrong spatial subject; clear history.
                trusted=False;prior=None;self.discontinuities+=1
            if trusted:
                if self.focused:
                    support,recovered=quality_refine.fragment_support(lab,ids,stats,prior);self.recovered_fragments+=recovered
                else:support=cv.dilate((lab==ids[0]).astype(np.uint8),np.ones((7,7),np.uint8))
                p*=support
                if self.focused and self.fresh%2==1:
                    p,used=narrative_finish.focus_probability(self.model,frame,p,support*allowed)
                    self.focused_frames+=int(used)
                if prior is not None:
                    # Only uncertain edges borrow the prior; current strong evidence wins.
                    uncertain=(p>.20)&(p<.82);p[uncertain]=.68*p[uncertain]+.32*prior[uncertain]
                self.misses=0
            elif prior is not None and self.misses<2 and (not self.focused or narrative_finish.weak_support(p,prior)):
                self.misses+=1;p=prior*.94;self.reused+=1
            else:p=np.zeros_like(gray,dtype=np.float32);self.misses+=1;self.rejected+=1
        else:p=prior;self.warped+=1
        p*=allowed
        self.i+=1;self.gray=gray;self.cut_color=color;self.motion_color=motion_color;self.prev=p.astype(np.float32) if (p>.5).sum()>12 else None
        q=np.clip((p-.25)/.50,0,1);q=q*q*(3-2*q);q=cv.GaussianBlur(q,(3,3),.55)
        return finish.refined_alpha(q,frame)


def _mix(a,b,t):return a*(1-t)+b*t


class Direction:
    def __init__(self,cfg,w,h,n,*,peaks=(),audio_evidence='not requested',emblem=None,opening_allowed=True,shared_controls=None,shared_evidence=None,impact=(),closing_allowed=True):
        self.cfg=config(cfg);self.w=w;self.h=h;self.n=n;self.center=np.array([.5,.5],np.float32);self.history=deque(maxlen=13)
        self.xx,self.yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));self.x=self.xx/w;self.y=self.yy/h
        self.sx=cv.resize(self.x,(max(16,w//4),max(16,h//4)));self.sy=cv.resize(self.y,(max(16,w//4),max(16,h//4)))
        rng=np.random.default_rng(self.cfg['seed']);noise=rng.random((18,32),dtype=np.float32)
        self.cloud=cv.resize(noise,(max(16,w//4),max(16,h//4)),interpolation=cv.INTER_CUBIC);self.phase=float(rng.uniform(0,6.28))
        self.previous=None;self.mask_frames=0;self.last_luma=None;self.large_steps=0;self.detail=[]
        self.title_cache={}
        self.shared_effects=shared.SharedEffects(self.cfg['mode'],w,h,self.cfg['seed']) if self.cfg.get('shared_sync') and self.cfg['mode'] in ACTIVE_MODES else None
        if self.shared_effects is not None:self.shared_effects.subject_expected=self.cfg['subject']
        from studio_scene_words import SceneWords
        self.scene_words=SceneWords(impact,w,h,self.cfg['mode'],staging=self.shared_effects is not None) if impact else None
        self.shared_controls=shared_controls;self.shared_evidence=shared_evidence or {'status':'not requested'}
        if self.shared_effects is not None and 'choreography_cues' in self.shared_evidence:
            self.shared_effects.choreography.cues=dict(self.shared_evidence['choreography_cues'])
            arc=self.shared_evidence.get('film_arc',{})
            self.shared_effects.stage.story=arc.get('chapters',[]);self.shared_effects.stage.story_at=arc.get('at',0)
        self.peaks=tuple(peaks);self.audio_evidence=audio_evidence;self.emblem=emblem;self.opening_allowed=opening_allowed;self.closing_allowed=closing_allowed;self.emblem_side={};self.emblem_frames=0;self.behind_emblem_frames=0
        self.review=adaptive.ShotReview();self.depth_frames=0;self.depth_evidence='not requested';self.budget_sum=0.;self.edge_frames=0;self.codec_evidence=None;self.visibility_recovery=0.;self.detail_repairs=0;self.grade_repairs=0;self.grade_gain=0.;self.depth_key_frames=0;self.graphic_cache={};self.graphic_positions={};self.graphic_visibility={};self.graphic_protected_frames=0;self.deferred_title=None

    def title(self,frame,heading,sub,t,light=False):
        if not heading:return frame
        if self.cfg.get('adaptive_finish') and self.cfg['mode']!='violet_editorial':
            # Composite after the virtual camera move, not inside it.
            self.deferred_title=(heading,sub,t);return frame
        key=(heading,sub,light)
        if key not in self.title_cache:
            from PIL import Image,ImageFont,ImageDraw
            im=Image.new('RGBA',(self.w,self.h));d=ImageDraw.Draw(im)
            color=(28,22,36,255) if light else (226,221,207,255)
            try:font=ImageFont.truetype('DejaVuSans.ttf',max(16,self.h//15));small=ImageFont.truetype('DejaVuSans.ttf',max(10,self.h//42))
            except OSError:font=ImageFont.load_default();small=font
            text=heading.upper()
            while len(text)>1 and d.textlength(text,font=font)>self.w*.84:text=text[:-1]
            d.text((self.w*.065,self.h*.10),text,font=font,fill=color,anchor='lt')
            d.line((self.w*.065,self.h*.20,self.w*.30,self.h*.20),fill=color,width=max(1,self.h//300))
            d.text((self.w*.065,self.h*.23),sub,font=small,fill=color,anchor='lt')
            rgba=np.array(im);self.title_cache[key]=(rgba[:,:,:3][:,:,::-1].astype(np.float32)/255,rgba[:,:,3:4].astype(np.float32)/255)
        rgb,alpha=self.title_cache[key];return _mix(frame,rgb,alpha*t)

    def frame(self,frame,matte,i,*,depth=None,cleaned=None):
        h,w=self.h,self.w;mode=self.cfg['mode'];s=self.cfg['strength'];p=i/max(1,self.n-1);t=i/30
        self.deferred_title=None
        clean=cleaned if cleaned is not None else (finish.restore(frame) if self.cfg.get('restore_detail') else cv.GaussianBlur(frame,(3,3),.55));f=clean.astype(np.float32)/255;lum=cv.transform(f,np.array([[.0722,.7152,.2126]],np.float32))
        decision=self.review.observe(frame,matte,subject_expected=self.cfg['subject'])
        budget=decision['budget'] if self.cfg.get('adaptive_finish') else 1.
        self.budget_sum+=budget
        if self.cfg.get('adaptive_finish') and (decision['cut'] or decision['uncertain']):
            self.history.clear();self.center[:]=.5;self.last_luma=None
            if decision['uncertain']:matte=None
        a=np.zeros((h,w),np.float32) if matte is None else matte;good=.003<float((a>.5).mean())<.68
        if good:
            self.mask_frames+=1;mass=float(a.sum());xy=np.array([(a*self.x).sum()/mass,(a*self.y).sum()/mass]);self.center=.87*self.center+.13*xy
        else:a=np.zeros_like(a)
        self.detail.append(detail_score(frame,a if good else None))
        alpha=a[...,None];opening=1-ease(i/36);closing=ease((i-(self.n-42))/42)
        # Interior shared shots must not repeatedly fade to black or retrigger
        # opening titles. Keep legacy editorial behavior unchanged.
        if self.shared_effects is not None:
            if not self.opening_allowed:opening=0.
            if not self.closing_allowed:closing=0.
        # Long envelopes, no repetitive on/off flashes. Preserve current source tick.
        accent=max(window(i,int(self.n*.22),int(self.n*.45)),window(i,int(self.n*.58),int(self.n*.80)))
        palette=np.asarray(PALETTES[self.cfg.get('palette','green')],np.float32)
        # Restrained, separated windows; no full-frame periodic flashing.
        metal_accent=max(window(i,int(self.n*.28),int(self.n*.39),8),window(i,int(self.n*.70),int(self.n*.81),8))
        if self.cfg.get('music_sync') and self.peaks:
            accent=finish.envelope(i,self.peaks,18)
            metal_accent=finish.envelope(i,self.peaks[1::2][:2],8)
        if self.shared_effects is not None and self.cfg.get('music_sync'):
            bands=self.shared_controls[i] if self.shared_controls is not None else np.zeros(len(shared.CHANNELS),np.float32)
            accent=max(float(bands[2]),float(bands[6]),accent if self.peaks else 0.)
            metal_accent=max(float(bands[1]),float(bands[3]))
        accent*=budget;metal_accent*=budget
        # A shared effect budget prevents simultaneous strong echo and metal accents.
        if self.cfg.get('adaptive_finish') and mode=='skelly_signature':metal_accent*=1-.70*accent
        if mode=='violet_editorial':
            lift=np.power(f,.62);gray=lift@np.array([.0722,.7152,.2126],np.float32)
            tint=np.stack((gray*1.15+.042,gray*.84+.012,gray*1.04+.025),-1)
            out=_mix(lift,tint,.74*s)
            # Subject-only color field retains texture and contours; unreliable
            # masks simply leave the graded frame, never a fabricated shape.
            violet=np.stack((.46+.40*gray,.065+.19*gray,.37+.32*gray),-1)
            out=_mix(out,violet,alpha*accent*.92*s)
            canvas=max(window(i,0,int(self.n*.20),24),window(i,int(self.n*.43),int(self.n*.62),24),closing*.72)
            if canvas>.001:
                scale=1-.33*canvas;cw=max(2,round(w*scale));ch=max(2,round(h*scale));x=max(0,min(w-cw,round((w-cw)*(.25+.30*math.sin(t*.32+self.phase)))));y=(h-ch)//2
                paper=np.full_like(out,[.91,.90,.93]);paper[y:y+ch,x:x+cw]=cv.resize(out,(cw,ch),interpolation=cv.INTER_AREA)
                # Fine violet graphic accent, not an opaque cover over the performer.
                bar=max(2,round(w*.004));paper[y:y+ch,max(0,x-bar-5):max(0,x-5)]=[.48,.25,.55]
                out=_mix(out,paper,ease(canvas*1.5))
            out=self.title(out,self.cfg['heading'],'01 / CHROMATIC STUDY',max(opening*.85,closing*.9)*(1-.55*canvas),False)
        elif mode in ('nocturnal_ritual','skelly_signature','all_fusion'):
            cx,cy=self.center;distance=((self.x-cx)/.31)**2+((self.y-(cy+.05))/.49)**2
            spot=np.exp(-distance);rim=np.clip(cv.dilate(a,np.ones((7,7),np.uint8))-a,0,1)
            # Preserve low-light headroom, lift localized areas rather than crushing
            # shadows; no claim that this reconstructs physical incident light.
            lift=np.power(f,.68);warm=np.array([.82,1.03,1.24],np.float32)
            out=lift*(.28+.90*spot[...,None])*warm
            out+=alpha*spot[...,None]*np.array([.018,.046,.065],np.float32)*s
            out+=rim[...,None]*np.array([.018,.062,.10],np.float32)*s*.45
            # Drifting procedural haze in two depth-ordered planes. The
            # foreground matte is an occlusion proxy, not metric depth.
            cloud=cv.resize(np.roll(self.cloud,round(t*1.3),axis=1),(w,h),interpolation=cv.INTER_LINEAR)
            fog=np.clip((cloud-.27)*1.35,0,.75)*np.exp(-((self.y-.68)/.26)**2)*spot*(.36+.53*accent)*s
            behind=fog*(1-a);front=fog*.09
            if self.shared_effects is not None:
                # Shared staging owns the atmospheric budget. Avoid stacking
                # the legacy fog/beam over the new spatial light.
                protection=1. if good or not self.cfg['subject'] else 0.
                behind*=.32*protection;front*=.32*protection
            far=adaptive.depth_light(depth,a) if self.cfg.get('relative_depth') else None
            if far is not None:
                behind*=.35+.65*(narrative_finish.atmosphere(far) if self.cfg.get('adaptive_finish') else far);front*=.5;self.depth_frames+=1
            out=_mix(out,np.array([.24,.34,.44],np.float32),behind[...,None]);out=_mix(out,np.array([.19,.27,.31],np.float32),front[...,None])
            emerald=np.exp(-(((self.x-(cx+.22))/.18)**2+((self.y-.47)/.38)**2))*(1-a)
            if self.shared_effects is not None:emerald*=.40*protection
            out+=emerald[...,None]*palette*.15*accent*s
            beam=np.exp(-((self.x-cx-(self.y-.25)*.13)/(.045+.25*self.y))**2)*np.clip((.94-self.y)/.65,0,1)
            if self.shared_effects is not None:beam*=.40*protection
            out+=beam[...,None]*(1-alpha)*np.array([.014,.030,.051],np.float32)*(.25+.55*accent)*s
            if mode=='nocturnal_ritual':out=self.title(out,self.cfg['heading'],'02 / AFTER DARK',max(opening,closing),False)
            else:
                # Signature has its own dark editorial grade even with no model.
                # Preserve texture and source highlights; restrained palette spill
                # into shadows and off-centre light only, no fake subject mask.
                shadow=np.clip(1-lum*1.8,0,1)[...,None]
                split=out*np.array([1.04,.98,.92],np.float32)
                out=_mix(out,split,.55*s)
                spill=np.exp(-(((self.x-.76)/.28)**2+((self.y-.35)/.48)**2))[...,None]
                out+=palette*shadow*spill*.075*s
                out*=1-.10*s*np.clip(((self.x-.5)/.75)**2+((self.y-.5)/.75)**2,0,1)[...,None]
        elif mode=='liquid_chrome':
            gray=np.power(lum,.59);cool=np.stack((gray*1.16+.015,gray*.99,gray*.91),-1);out=_mix(np.power(f,.76),cool,.30*s)
            accent=metal_accent*.45
            if accent>.005:
                dx=np.sin(self.y*19+t*1.8+np.sin(self.x*8-t*.7))*w*.022*accent*s
                dy=np.cos(self.x*15-t*1.1)*h*.012*accent*s
                refract=cv.remap(out,self.xx+dx,self.yy+dy,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
                # Distortion lives mostly in the environment, not across the face.
                protect=0. if self.shared_effects is not None and self.cfg['subject'] and not good else 1.
                out=_mix(out,refract,(1-alpha)*accent*(.36 if self.cfg.get('adaptive_finish') else .9)*protect)
                smooth=cv.GaussianBlur(gray,(0,0),max(1.,w/180));metal=(.5+.5*np.sin(smooth*7+self.x*10-self.y*9+t*.8))**2
                chromed=np.stack((.10+.65*metal,.09+.57*metal,.08+.52*metal),-1)
                out=_mix(out,chromed,alpha*accent*s*(.22 if self.cfg.get('adaptive_finish') else .58))
                out+=palette*(1-alpha)*accent*.035
            if self.cfg.get('adaptive_finish'):out=_mix(out,f,alpha*.48*s)
            out=self.title(out,self.cfg['heading'],'03 / REFRACTED SIGNAL',max(opening,closing),False)
        elif mode in ('kinetic_underground','cinematic_surrealism'):
            lift=np.power(f,.65 if mode=='kinetic_underground' else .72)
            tint=np.array([.94,1.08,1.06] if mode=='kinetic_underground' else [1.12,.90,1.03],np.float32)
            out=_mix(lift,lift*tint,.75*s)
            out=self.title(out,self.cfg['heading'],LABELS[mode],max(opening,closing),False)
        if mode in ('liminal_echo','skelly_signature'):
            if mode=='liminal_echo':
                lift=np.power(f,.67);out=lift*np.array([1.05,1.05,.85],np.float32)*(.85+.15*(1-alpha))
            # Short bounded delayed matte histories, positioned independently and
            # occluded by the current subject. No full-frame delayed video.
            if self.previous is not None and cv.absdiff(cv.resize(frame,(96,54)),self.previous).mean()>40:self.history.clear()
            self.previous=cv.resize(frame,(96,54))
            if self.shared_effects is None and good and len(self.history)>=12 and accent>0:
                for delay,shift,color in [(12,-.16,palette*.58),(6,.13,palette*.78)]:
                    old=self.history[-delay].astype(np.float32)/255;m=np.array([[1,0,shift*w],[0,1,0]],np.float32);moved=cv.warpAffine(old,m,(w,h),flags=cv.INTER_LINEAR)
                    out=_mix(out,np.array(color,np.float32),moved[...,None]*(1-alpha)*accent*s*(.52 if mode=='skelly_signature' else .66))
            if not good:self.history.clear()
            if self.shared_effects is None:self.history.append(np.rint(a*255).astype(np.uint8))
            if mode=='skelly_signature' and metal_accent>.005 and good:
                # Only a narrow highlight on the subject, not a global warp.
                highlight=np.clip((lum-.35)*2,0,1)[...,None]*alpha
                out=_mix(out,np.power(lum,.75)[...,None]*np.array([1.12,1.0,.94],np.float32),highlight*metal_accent*.24*s)
            out=self.title(out,self.cfg['heading'],'SKELLY / AFTER DARK' if mode=='skelly_signature' else '04 / LIMINAL HORROR',max(opening,closing),False)
        if mode=='all_fusion':out=self.title(out,self.cfg['heading'],LABELS[mode],max(opening,closing),False)
        if self.cfg.get('adaptive_finish') and mode!='violet_editorial':
            # Strength governs the whole artistic grade, not just overlays.
            out=_mix(f,out,s)
            key=quality_refine.relative_key(depth,a) if good and self.cfg.get('relative_depth') else None
            if key is not None:
                out=quality_refine.linear_key(out,key,s);self.depth_key_frames+=1
            out,restored=polish.safe_grade(f,out,a if good else None,s);self.visibility_recovery+=restored
            out,repaired=narrative_finish.repair_detail(f,out,a if good else None);self.detail_repairs+=int(repaired)
            out,accepted,gain=quality_refine.refine_grade(f,out,a if good else None);self.grade_repairs+=accepted;self.grade_gain+=gain
        # A gentle gesture-responsive push-in follows stable matte centroid.
        # It is modest and independent of subject identity or skeletal joints.
        if mode in ('nocturnal_ritual','liminal_echo','skelly_signature') and good:
            detail=window(i,int(self.n*.34),int(self.n*.55),24) if self.detail[-1]>.025 else 0.
            z=1+.28*s*detail+.045*s*accent;cx,cy=self.center
            m=np.array([[z,0,(.5-cx)*w*min(.32,z-1)-(z-1)*w/2],[0,z,(.5-cy)*h*min(.24,z-1)-(z-1)*h/2]],np.float32)
            out=cv.warpAffine(out,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            a=cv.warpAffine(a,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
            if depth is not None:depth=cv.warpAffine(depth,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        if self.shared_effects is not None:
            controls=self.shared_controls[i] if self.shared_controls is not None and self.cfg.get('music_sync') else np.zeros(len(shared.CHANNELS),np.float32)
            out,a,depth=self.shared_effects.apply(out,a,depth,controls,i,s,budget,palette,cut=decision['cut'] or decision['uncertain'])
        out*=1-.45*closing*(s if self.cfg.get('adaptive_finish') else 1.)
        if self.emblem is not None:
            ink=shared.emblem_ink(self.cfg.get('palette','green'))
            if self.opening_allowed and i<min(36,self.n):
                opacity=ease(i/4)*ease((min(36,self.n)-i)/10)
                color=_mix(np.ones(3,np.float32)*.94,ink,ease((i-8)/18))
                out=polish.animated_emblem(out,self.emblem,color,opacity,'center',ease(i/25)) if self.cfg.get('adaptive_finish') else finish.place_emblem(out,self.emblem,color,opacity,'center')
                if opacity>0:self.emblem_frames+=1
            else:
                peak=next((p for p in self.peaks if abs(i-p)<12),None)
                if peak is not None and good:
                    if peak not in self.emblem_side:
                        # At most one large depth-occluded accent per signature shot.
                        behind=((mode=='skelly_signature' or self.shared_effects is not None) and self.cfg.get('adaptive_finish') and self.cfg.get('relative_depth') and self.peaks and peak==self.peaks[len(self.peaks)//2] and polish.behind_possible(a,depth))
                        self.emblem_side[peak]='behind' if behind else finish.emblem_side(out,a)
                    pulse=finish.envelope(i,[peak]);side=self.emblem_side[peak]
                    out=polish.animated_emblem(out,self.emblem,ink,.65*pulse,side,pulse,a,depth) if self.cfg.get('adaptive_finish') else finish.place_emblem(out,self.emblem,ink,.65*pulse,side,a)
                    if side!='behind' or polish.behind_possible(a,depth):
                        self.emblem_frames+=1;self.behind_emblem_frames+=int(side=='behind')
        impact_active=self.scene_words is not None and any(x['start']<=i<x['end'] for x in self.scene_words.events)
        if impact_active:out=self.scene_words.apply(out,a if good else None,depth,i,subject_expected=self.cfg['subject'])
        if self.deferred_title is not None and not impact_active:
            heading,sub,opacity=self.deferred_title;key=(heading,sub)
            if key not in self.graphic_cache:self.graphic_cache[key]=polish.graphic_plate(w,h,heading,sub,palette)
            plate=self.graphic_cache[key]
            if plate is not None and opacity>.005:
                # Freeze a placement for each opening/closing title, not every frame.
                # Short shots have overlapping title windows: do not jump corners.
                event=(key,self.n>78 and i>=self.n//2)
                if event not in self.graphic_positions:self.graphic_positions[event]=polish.graphic_position(out,plate,a if good else None)
                position=self.graphic_positions[event]
                visibility=polish.graphic_visibility(plate,position,a if good else None,self.graphic_visibility.get(event,1.))
                self.graphic_visibility[event]=visibility
                self.graphic_protected_frames+=int(visibility<.99)
                out=polish.composite_plate(out,plate,position,opacity*visibility)
        # Limit effect-created global exposure jumps; never claim photosensitivity certification.
        mean=float(cv.transform(out,np.array([[.0722,.7152,.2126]],np.float32)).mean())
        if self.last_luma is not None and abs(mean-self.last_luma)>.10:
            self.large_steps+=1;limit=self.last_luma+float(np.clip(mean-self.last_luma,-.10,.10));out*=max(.1,limit)/max(.1,mean);mean=limit
        self.last_luma=mean
        result=np.uint8(np.clip(out*255+.5,0,255))
        self.review.inspect(result,relative=bool(self.cfg.get('adaptive_finish') and mode!='violet_editorial' and closing<.25 and self.emblem is None and self.deferred_title is None))
        return result

    def report(self):
        return dict(mode=self.cfg['mode'],scene_words=self.scene_words.report() if self.scene_words is not None else {},shared_music=self.shared_evidence,choreography=dict(self.shared_effects.choreography.counts) if self.shared_effects is not None else {},choreography_combinations=self.shared_effects.choreography.combinations if self.shared_effects is not None else 0,choreography_history_fallbacks=self.shared_effects.choreography.history_fallbacks if self.shared_effects is not None else 0,stage_frames=dict(self.shared_effects.stage.counts) if self.shared_effects is not None else {},stage_visibility_lifts=self.shared_effects.stage.visibility_lifts if self.shared_effects is not None else 0,environment_frames=self.shared_effects.stage.environment_frames if self.shared_effects is not None else 0,optical_limited_frames=self.shared_effects.stage.light_limited_frames if self.shared_effects is not None else 0,unqualified_subject_frames=self.shared_effects.unqualified_subject_frames if self.shared_effects is not None else 0,stage_roles=dict(self.shared_effects.stage.roles) if self.shared_effects is not None else {},mean_stage_scale=round(self.shared_effects.stage.scale_sum/max(1,self.shared_effects.stage.frames),4) if self.shared_effects is not None else None,shared_effect_frames=dict(self.shared_effects.counts) if self.shared_effects is not None else {},fusion_emphasis=dict(self.shared_effects.fusion_leaders) if self.cfg['mode']=='all_fusion' and self.shared_effects is not None else {},frames=self.n,matte_frames=self.mask_frames,detail_score=round(float(np.mean(self.detail)),4) if self.detail else 0.,exposure_corrections=self.large_steps,music_evidence=self.audio_evidence,accent_frames=list(self.peaks),original_emblem_frames=self.emblem_frames,behind_emblem_frames=self.behind_emblem_frames,graphic_protected_frames=self.graphic_protected_frames,technical_review=self.review.report(),mean_effect_budget=round(self.budget_sum/max(1,self.review.frames),4),relative_depth_frames=self.depth_frames,relative_depth_evidence=self.depth_evidence,trimap_refined_frames=self.edge_frames,codec_review=self.codec_evidence,foreground_detail_repairs=self.detail_repairs,grade_repair_frames=self.grade_repairs,grade_loss_reduction=round(self.grade_gain,5),depth_key_frames=self.depth_key_frames,mean_visibility_recovery=round(self.visibility_recovery/max(1,self.n),4),scope='Local picture composite; lighting and haze are artistic 2D effects, not reconstructed scene radiometry')


def render_variants(base,at,n,outputs,w,h,*,cancel=lambda:None,model=None,depth_model=None,analysis_audio=None,phrase_boundaries=(),planned_accents=None,models=None):
    """One canonical decode and shared mask inference across reviewed alternatives."""
    if type(at) is not int or at<0 or type(n) is not int or not 24<=n<=MAX_FRAMES or any(type(v) is not int or v%2 or not 32<=v<=1920 for v in (w,h)) or not 1<=len(outputs)<=4:raise ValueError('Invalid evolution shot budget')
    base=Path(base);version=stamp(base);configs=[config(c) for c,_ in outputs];targets=[Path(p).absolute() for _,p in outputs]
    if len(set(targets))!=len(targets) or any(p.exists() or p.is_symlink() or p==base.resolve() for p in targets):raise ValueError('Use distinct new shot outputs')
    models=models if models is not None else RenderModels()
    if model is None and any(c['subject'] for c in configs):model=models.performer()
    regions={tuple(c['region']) for c in configs if c['subject']}
    if len(regions)>1:raise ValueError('Shared variants require the same subject region')
    tracker=Matte(model,next(iter(regions)),focused=all(c.get('adaptive_finish') for c in configs if c['subject'])) if model is not None and regions else None
    needs_music=any(c.get('music_sync') or c.get('original_emblem') for c in configs)
    audio_path=Path(analysis_audio) if analysis_audio is not None else base
    audio_version=stamp(audio_path) if needs_music else None
    local_boundaries=tuple(f-at for f in phrase_boundaries if at<=f<at+n)
    if needs_music and planned_accents is not None:
        peaks,evidence=planned_accents
        if len(peaks)>5 or any(type(k) is not int or not 36<=k<n-24 for k in peaks) or any(b-a<72 for a,b in zip(peaks,peaks[1:])):raise ValueError('Invalid planned accents')
    else:peaks,evidence=finish.analyze(audio_path,at,n,cancel,boundaries=local_boundaries) if needs_music else ([], 'not requested')
    if needs_music and analysis_audio is not None:evidence='mixed timeline PCM: '+evidence
    shared_controls,shared_evidence=(models.music.shot(audio_path,at,n,local_boundaries,cancel,global_boundaries=phrase_boundaries,impact_ticks=tuple(r['start'] for r in models.impact)) if any(c.get('shared_sync') and c.get('music_sync') for c in configs) else (None,None))
    art=finish.load_original() if any(c.get('original_emblem') for c in configs) else None
    want_depth=any(c.get('relative_depth') and (c['mode'] in ('nocturnal_ritual','skelly_signature') or c.get('shared_sync')) for c in configs)
    depth_tracker=None;depth_evidence='not requested'
    if want_depth:
        depth_evidence='optional model unavailable; 2D atmosphere fallback'
        if n>180:depth_evidence='shot exceeds 6-second relative-depth budget; 2D atmosphere fallback'
        else:
            selected_depth=depth_model if depth_model is not None else models.relative_depth()
            if selected_depth is not None:
                from studio_scene_depth import TemporalDepth
                depth_tracker=TemporalDepth(selected_depth,max_side=320,refine_edges=True)
                depth_evidence='relative inverse depth, not metric geometry'
    impact=[dict(r,start=r['start']-at,end=r['end']-at) for r in models.impact if at<=r['start'] and r['end']<=at+n]
    cap=cv.VideoCapture(str(base));source_frames=round(cap.get(cv.CAP_PROP_FRAME_COUNT))
    engines=[Direction(c,w,h,n,peaks=peaks if c.get('music_sync') or c.get('original_emblem') else (),audio_evidence=evidence if c.get('music_sync') or c.get('original_emblem') else 'not requested',emblem=art if c.get('original_emblem') else None,opening_allowed=at==0,shared_controls=shared_controls if c.get('shared_sync') else None,shared_evidence=shared_evidence if c.get('shared_sync') else None,impact=impact if c.get('shared_sync') else (),closing_allowed=source_frames>0 and at+n>=source_frames) for c in configs];procs=[];paths=[];logs=[]
    for c,e in zip(configs,engines):
        if c.get('relative_depth') and (c['mode'] in ('nocturnal_ritual','skelly_signature') or c.get('shared_sync')):e.depth_evidence=depth_evidence
    expected=[{} for _ in engines];sample_ticks=set(edges.review_points(n))
    try:
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-30)>.001 or not cap.set(cv.CAP_PROP_POS_FRAMES,at) or round(cap.get(cv.CAP_PROP_POS_FRAMES))!=at:raise ValueError('Evolution needs normalized 30fps footage')
        with tempfile.TemporaryDirectory(prefix='evolution-',dir=targets[0].parent) as tmp:
            for j in range(len(outputs)):
                path=Path(tmp)/f'{j}.mp4';paths.append(path);log=tempfile.TemporaryFile();logs.append(log)
                procs.append(subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-video_track_timescale','30000','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log))
            for i in range(n):
                cancel();ok,f=cap.read()
                if not ok:raise ValueError('Evolution source ended early')
                if f.shape[:2]!=(h,w):f=cv.resize(f,(w,h),interpolation=cv.INTER_AREA)
                matte=tracker.update(f) if tracker else None
                depth=None
                if depth_tracker is not None:
                    try:depth,_=depth_tracker.update(f)
                    except (ValueError,RuntimeError):
                        depth_tracker.reset()
                        for c,e in zip(configs,engines):
                            if c.get('relative_depth'):e.depth_evidence='relative depth with rejected frames; 2D fallback'
                # Share the refined matte and preprocessing across alternatives.
                refined,used=(edges.refine(f,matte) if matte is not None and any(c.get('adaptive_finish') and c['subject'] for c in configs) else (matte,False))
                # Shared preprocessing: one blur or restoration per source frame, not per variant.
                cleaned={}
                for j,(c,e,p) in enumerate(zip(configs,engines,procs)):
                    key=c.get('restore_detail',False)
                    if key not in cleaned:cleaned[key]=finish.restore(f) if key else cv.GaussianBlur(f,(3,3),.55)
                    chosen=refined if c.get('adaptive_finish') else matte
                    if used and c.get('adaptive_finish') and c['subject']:e.edge_frames+=1
                    result=e.frame(f,chosen if c['subject'] else None,i,depth=depth if c.get('relative_depth') else None,cleaned=cleaned[key])
                    if i in sample_ticks:expected[j][i]=edges.thumbnail(result)
                    p.stdin.write(result.tobytes())
            for p in procs:p.stdin.close()
            for p in procs:
                if p.wait(timeout=120):raise RuntimeError('Evolution picture encode failed')
            from studio_sequence_quality import probe
            for j,path in enumerate(paths):
                s=probe(path,'-show_streams')['streams'][0];packets=probe(path,'-select_streams','v:0','-show_packets','-show_entries','packet=pts')['packets']
                if (s['width'],s['height'])!=(w,h) or not canonical_pts(packets,s['time_base'],n):raise RuntimeError('Evolution picture clock mismatch')
                engines[j].codec_evidence=edges.codec_review(path,expected[j],cancel)
            cancel()
            if stamp(base)!=version or (needs_music and stamp(audio_path)!=audio_version):raise ValueError('Evolution source changed')
            from studio_atomic_publish import publish_staged
            for path,target in zip(paths,targets):publish_staged(path,target)
    finally:
        cap.release()
        for p in procs:
            if p.poll() is None:p.kill();p.wait()
            if p.stdin and not p.stdin.closed:p.stdin.close()
        for log in logs:log.close()
    evidence={'model':'verified person probability' if tracker else 'not configured; subject effects bypassed','fresh':tracker.fresh if tracker else 0,'warped':tracker.warped if tracker else 0,'rejected':tracker.rejected if tracker else 0,'short_recovery':tracker.reused if tracker else 0,'cuts':tracker.cuts if tracker else 0,'spatial_discontinuities':tracker.discontinuities if tracker else 0,'focused_refinements':tracker.focused_frames if tracker else 0,'recovered_fragments':tracker.recovered_fragments if tracker else 0,'chroma_rejected_pixels':tracker.color_rejected_pixels if tracker else 0,'exposure_checks':tracker.exposure_checks if tracker else 0,'exposure_agreements':tracker.exposure_agreements if tracker else 0}
    reports=[dict(e.report(),subject_evidence=evidence,phrase_boundary_count=len(local_boundaries) if c.get('music_sync') or c.get('original_emblem') else 0) for c,e in zip(configs,engines)]
    comparison=polish.compare_reports(reports)
    return [dict(r,variant_comparison=comparison) for r in reports]


def render(base,layer,output,width,height,*,cancel=lambda:None,model=None,analysis_audio=None,phrase_boundaries=(),planned_accents=None,models=None):
    models=models if models is not None else RenderModels()
    def attempt(cfg,path):
        return render_variants(base,layer['at'],layer['length'],[(cfg,path)],width,height,cancel=cancel,model=model,analysis_audio=analysis_audio,phrase_boundaries=phrase_boundaries,planned_accents=planned_accents,models=models)[0]
    if not layer.get('adaptive_finish') or layer['mode']=='violet_editorial' or layer['length']>180:
        return attempt(layer,output)
    output=Path(output).absolute();base_version=stamp(base);audio_version=stamp(analysis_audio) if analysis_audio is not None else None
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='reviewed-shot-',dir=output.parent) as folder:
        first=Path(folder)/'primary.mp4';report=attempt(layer,first);winner=first;retry={'attempted':False,'accepted':False}
        strength=float(layer.get('strength',.75))
        if strength>.20 and quality_refine.should_retry(report):
            retry={'attempted':True,'accepted':False,'original_strength':strength,'candidate_strength':max(.15,strength*.70)}
            alt=Path(folder)/'challenger.mp4'
            retry['original_defects']={k:report['technical_review'].get(k,0) for k in quality_refine.DEFECTS}
            try:
                candidate=attempt(dict(layer,strength=retry['candidate_strength']),alt)
            except (RuntimeError,OSError,subprocess.SubprocessError,cv.error) as exc:
                cancel()
                # Optional challenger failure cannot discard the verified primary.
                # Cancellation, invalid settings and changed sources still propagate.
                retry['failure']=type(exc).__name__
            else:
                retry['candidate_defects']={k:candidate['technical_review'].get(k,0) for k in quality_refine.DEFECTS}
                if quality_refine.prefer_retry(report,candidate):winner=alt;report=candidate;retry['accepted']=True
        cancel()
        if stamp(base)!=base_version or (audio_version is not None and stamp(analysis_audio)!=audio_version):raise ValueError('Editorial source changed during review')
        from studio_atomic_publish import publish_staged
        publish_staged(winner,output)
        return dict(report,automatic_retry=retry)
