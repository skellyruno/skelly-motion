"""R19: source-faithful performance choreography. Audio-derived motion only.
Harmonic/percussive masks are not vocal/drum stem identification. Captures are
never recolored, stretched or used to invent parameter values.
"""
from bisect import bisect_right
import argparse, math, subprocess
from zipfile import ZipFile
import cv2
import numpy as np
from studio_product_choreo import Choreo, rhythm_lanes, rigid_sprite, composite
from studio_product_kinetic import load_kinetic_assets, FORMATS, RED, PURPLE, easeout
from studio_product_editorial import BONE, INK, ACID, WHITE, bgr, export, read_checked
from studio_product_signature import edit_clock

STORY=(('wake',2.4),('ensemble',7.2),('macro',2.0),('demon',2.5),('reels',2.6),('pitch',2.5),('duet',1.8),('display',1.8),('formation',2.4),('hero',4.8))
DISPLAY_HASHES=(('motion/module-6-0.png','c53f41ea6a1fbd853e99d88f83924ab360ef8ec3999689bce1beb9777971ba3c'),('motion/module-6-12.png','f46a540b260222e2a20ff7f7c04a0665715fa9832468b20836d98ad3332dcfd8'),('motion/module-24-0.png','d7266839ed7685e252807dd983d385f6c372f793ef194a2e64c26262d89a9a32'),('motion/module-24-12.png','518ca403c88aadb2638c3cff8c726cbdcb08a7f0edc0f76d44db6be50f9c1f48'))

def load_performance_assets(q,c):
    a=load_kinetic_assets(q,c)
    with ZipFile(q) as z:a['displays']=tuple(read_checked(z,*v) for v in DISPLAY_HASHES)
    return a

def median_axis(x,axis,radius):
    # Bounded temporaries; numpy-only for the existing packaged dependency set.
    a=np.moveaxis(x,axis,0);p=np.pad(a,((radius,radius),(0,0)),mode='edge');out=np.empty_like(a)
    for start in range(0,len(a),96):
        end=min(len(a),start+96)
        out[start:end]=np.median(np.lib.stride_tricks.sliding_window_view(p[start:end+2*radius],2*radius+1,axis=0),axis=-1)
    return np.moveaxis(out,0,axis)

def separate(pcm):
    x=np.asarray(pcm,dtype=np.float32)
    if x.shape!=(480000,) or not np.isfinite(x).all():raise ValueError('expected finite 30s mono PCM')
    n=1024;hop=256;w=np.sqrt(np.hanning(n)).astype(np.float32);p=np.pad(x,(n//2,n));frames=np.lib.stride_tricks.sliding_window_view(p,n)[::hop];z=np.fft.rfft(frames*w,axis=1);a=np.abs(z).astype(np.float32)
    h=median_axis(a,0,8);v=median_axis(a,1,8);mask=h*h/(h*h+v*v+1e-12)
    y=np.fft.irfft(z*mask,n=n,axis=1).astype(np.float32)*w;out=np.zeros(len(p),np.float32);weight=np.zeros_like(out)
    for i,frame in enumerate(y):
        j=i*hop;out[j:j+n]+=frame;weight[j:j+n]+=w*w
    harmonic=(out/np.maximum(weight,1e-8))[n//2:n//2+len(x)]
    return harmonic,x-harmonic

def spring(events,frames=720):
    """Analytical windup, impact, damped overshoot and settling; random access."""
    out=np.zeros(frames,np.float32)
    for k,a in events:
        for j in range(max(0,k-3),min(frames,k+17)):
            d=j-k
            if d<0: value=-.27*a*math.sin(math.pi*(d+3)/3)
            else: value=a*math.exp(-d/5.5)*math.cos(d*.45)
            out[j]+=value
    return np.clip(out,-.45,1.15)

def smooth(x):
    x=float(np.clip(x,0,1));return x*x*(3-2*x)

def formation(p,compact=False,vertical=False):
    """Continuous choreography between authored non-crossing formations."""
    if vertical:
        keys=np.array([[[.28,.35],[.72,.35],[.28,.70],[.72,.70]],[[.25,.32],[.75,.39],[.30,.72],[.70,.65]],[[.29,.39],[.71,.32],[.25,.65],[.75,.72]],[[.28,.35],[.72,.35],[.28,.70],[.72,.70]]])
    else:
        keys=np.array([[[.15,.64],[.383,.64],[.617,.64],[.85,.64]],[[.15,.72],[.383,.55],[.617,.70],[.85,.54]],[[.15,.54],[.383,.70],[.617,.55],[.85,.72]],[[.15,.64],[.383,.64],[.617,.64],[.85,.64]]])
    if compact and not vertical:keys[:,:,1]=.65+(keys[:,:,1]-.64)*.65
    t=float(np.clip(p,0,1))*3;i=min(2,int(t));return keys[i]*(1-smooth(t-i))+keys[i+1]*smooth(t-i)

class Performance(Choreo):
    def __init__(self,a,pcm,format='hd',**kw):
        super().__init__(a,pcm,format,**kw)
        harmonic,percussive=separate(pcm);self.lanes,self.attacks=rhythm_lanes(percussive)
        self.harmonic,self.percussive=harmonic,percussive
        self.impulses=np.stack([spring(e) for e in self.attacks],axis=1)
        self.sustain=np.array([np.sqrt(np.mean(harmonic[round(i*16000/24):round((i+1)*16000/24)]**2)) for i in range(720)])
        self.sustain=np.clip(self.sustain/max(1e-7,np.quantile(self.sustain,.96)),0,1)
        self.clock=edit_clock(STORY,30,24,self.events);self.edges=[b for _,b in self.clock]
        self.ticks=sorted(set(k for k,_ in self.attacks[0]));self.phase=np.zeros(720)
        for k in range(720):
            ix=bisect_right(self.ticks,k)
            if ix and ix<len(self.ticks):self.phase[k]=math.pi*(ix-1+(k-self.ticks[ix-1])/(self.ticks[ix]-self.ticks[ix-1]))
            elif ix:self.phase[k]=math.pi*(ix-1)
    def pose(self,k,j,style='bounce'):
        k=int(np.clip(k,0,719)); lag=int(np.clip(k-j%3,0,719));lo,mid,hi=map(float,self.impulses[k]);f=float(self.impulses[lag,0]);h=float(self.sustain[k]);side=(-1)**j
        phase=self.phase[k]+j*1.27; sway=math.sin(phase)
        power={'bounce':1,'duet':1.15,'solo':.80,'glide':.44}[style]
        return (power*(side*17*mid+19*sway*h),power*(-58*f+13*hi+7*side*mid),power*(side*(14*mid+6*f)+8*sway*h),1+power*(.09*lo+.045*hi))
    def dance(self,f,im,x,y,w,h,k,j=0,style='bounce',amount=1,enter=1,base_angle=0):
        dx,dy,ang,scale=self.pose(k,j,style);prev=self.pose(k-1,j,style);amount=float(amount)
        x+=dx*amount+(1-enter)*(-48 if j%2==0 else 48);y+=dy*amount+(1-enter)*35
        ang=base_angle+ang*amount;scale=(1+(scale-1)*amount)*(.90+.10*enter)
        pix,mask=rigid_sprite(im,self.p(w),self.p(h),ang,scale)
        # Constrain actual rotated bounding box, not just its center. Wide
        # side-by-side macro layouts may use the region above the title lane.
        top=self.p(47 if not self.compact and w<self.W*.55 and h>self.H*.70 else 119); bottom=self.h-self.p(46)
        ratio=min(1.,(bottom-top)/pix.shape[0],(self.w-self.p(30))/pix.shape[1])
        if ratio<1:
            dim=(max(1,int(pix.shape[1]*ratio)),max(1,int(pix.shape[0]*ratio)));pix=cv2.resize(pix,dim,interpolation=cv2.INTER_AREA);mask=cv2.resize(mask,dim,interpolation=cv2.INTER_AREA)
        xx=self.p(x)-pix.shape[1]//2;yy=self.p(y)-pix.shape[0]//2
        xx=max(self.p(15),min(self.w-pix.shape[1]-self.p(15),xx));yy=max(top,min(bottom-pix.shape[0],yy))
        # Short directional exposure in screen space, using premultiplied alpha.
        # Filter only moving sprites; no modification to source capture arrays.
        shutter=.18 if style in ('bounce','duet') else .055
        vx=self.p((dx-prev[0])*amount*shutter);vy=self.p((dy-prev[1])*amount*shutter)
        if abs(vx)+abs(vy)>3:
            vx=int(np.clip(vx,-self.p(7),self.p(7)));vy=int(np.clip(vy,-self.p(7),self.p(7)));pad=max(abs(vx),abs(vy))+2
            a=np.pad(mask,((pad,pad),(pad,pad))).astype(np.float32)/255
            p=np.pad(pix,((pad,pad),(pad,pad),(0,0))).astype(np.float32)*a[:,:,None]
            ac=a.copy();pc=p.copy()
            for t in (.5,1.):
                m=np.float32([[1,0,-vx*t],[0,1,-vy*t]])
                ac+=cv2.warpAffine(a,m,(a.shape[1],a.shape[0]));pc+=cv2.warpAffine(p,m,(a.shape[1],a.shape[0]))
            pix=np.rint(pc/np.maximum(ac[:,:,None],1e-7)).clip(0,255).astype(np.uint8);mask=np.rint(ac/3*255).clip(0,255).astype(np.uint8);xx-=pad;yy-=pad
        shadow=cv2.GaussianBlur(mask,(0,0),max(.5,self.p(5)))
        composite(f,np.zeros_like(pix),shadow,xx+self.p(5),yy+self.p(11),.25);composite(f,pix,mask,xx,yy)
    def headline(self,f,txt,p,k,col,x=None,y=53,size=None):
        x=self.W/2 if x is None else x;size=size or (84 if self.compact else 116)
        lo,mid,hi=self.impulses[k];self.kinetic(f,txt,x,y-10*mid,size*(1+.045*lo),col,p,self.W-50,align='center')
    def ensemble(self,p,k,final=False):
        W,H=self.W,self.H;fg=WHITE if final else INK
        # A sustained group performance with changing stage color, camera
        # distance and a call-and-response cue passed among the four actors.
        blend=smooth((p-.22)/.18)*(1-smooth((p-.66)/.22)) if not final else 0
        bg=tuple(round((1-blend)*v+blend*a) for v,a in zip(BONE,ACID)) if not final else INK
        f=np.empty((self.h,self.w,3),np.uint8);f[:]=bgr(bg)
        self.headline(f,'BUILD YOUR CHAIN.' if final else 'MOVE WITH THE SOUND.',min(1,p*2.5),k,fg,size=81 if not self.compact else 56)
        self.rings(f,W/2,H*.81,k,(63,85,53) if final else (167,184,142))
        pos=formation(p,self.compact,self.vertical);lo,mid,hi=self.impulses[k]
        count=bisect_right(self.ticks,k);leader=(count//2)%4
        # Camera trucks across the group without introducing perspective
        # distortion. The end of the assembly settles into a straight line.
        zoom=1+.07*math.sin(math.pi*p)+.04*max(0,float(lo));truck=9*math.sin(p*math.tau)
        for j,im in enumerate(self.cast):
            x,y=pos[j]*[W,H];lead=(1+math.sin(self.phase[k]+j*math.pi/2))*.5
            if self.vertical:pw=W*.34;ph=H*.29;amt=.64
            else:pw=W*.20;ph=H*(.47 if self.compact else .55);amt=.80 if self.compact else 1.12
            x=W/2+(x-W/2)*zoom+truck;y=H*.62+(y-H*.62)*zoom
            # A graphic response line follows the currently leading actor.
            if j==leader and not final:
                cv2.ellipse(f,(self.p(x),self.p(min(H-52,y+ph*.51))), (self.p(pw*.42),self.p(5)),0,0,360,bgr(INK),max(1,self.p(1)),cv2.LINE_AA)
            gain=amt*(.74+.46*lead)* (1.12 if j==leader else .88)
            if final:gain*=1-.90*smooth((p-.68)/.32)
            self.dance(f,im,x,y,pw*zoom,ph*zoom,k,j,'bounce',gain,easeout(p/.10),(-1)**j*(4+4*lead)*(1-smooth((p-.75)/.25) if final else 1))
        self.label(f,k,'MODULAR EFFECTS / MUSIC-DRIVEN MOTION',fg);return f
    def frame(self,k):
        if not isinstance(k,int) or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];p=(k-a)/max(1,b-a-1);name=STORY[i][0]
        # Reuse the original macro, reel and artwork scenes, but use a sustained
        # performance stage instead of several disconnected group shots.
        mapping={'wake':0,'macro':3,'demon':4,'reels':5,'pitch':7,'duet':8,'hero':11}
        def render(i,p,k):
            n=STORY[i][0]
            if n in ('ensemble','formation'):return self.ensemble(p,k,n=='formation')
            if n=='display':
                W,H=self.W,self.H;f=self.bg[INK].copy();self.headline(f,'MODULATE.',p,k,ACID,size=100 if not self.compact else 76)
                displays=self.a['displays'];state=int(p>=.5);vertical=self.vertical
                for j in range(2):
                    x=W/2 if vertical else W*(.26+.48*j);y=H*(.37+.34*j) if vertical else H*.60
                    self.dance(f,displays[j*2+state],x,y,W*(.82 if vertical else .44),H*(.27 if vertical else .44),k,j,'glide',.20,1)
                self.label(f,k,'ORIGINAL CAPTURED DISPLAY STATES / A' if state==0 else 'ORIGINAL CAPTURED DISPLAY STATES / B',WHITE);return f
            if n=='hero':
                W,H=self.W,self.H;f=self.bg[INK].copy();self.headline(f,'SKELLIERE',p,k,WHITE,size=108 if not self.compact else 83)
                self.rings(f,W/2,H*.81,k,(50,70,48));self.dance(f,self.a['approved'],W/2,H*.60,W*.93,H*.66,k,0,'glide',.18*(1-smooth(p/.6)),easeout(p/.2))
                self.text(f,'THE NOBLE ART OF SOUND',W/2,H-40,16,ACID,'mono','center',maxw=W-48);self.label(f,k,'SKELL AUDIO',WHITE);return f
            return super(Performance,self).scene(mapping[n],p,k)
        f=render(i,p,k)
        if i and k-a<4:
            prev=render(i-1,1,a-1);t=smooth((k-a+1)/4);edge=round(self.w*t)
            # Match-motion graphic sweep. Do not warp or stretch hardware.
            if i%2:f[:,edge:]=prev[:,edge:]
            else:f[:,:self.w-edge]=prev[:,:self.w-edge];edge=self.w-edge
            if 0<edge<self.w:f[:,max(0,edge-self.p(3)):min(self.w,edge+self.p(3))]=bgr(ACID)
        return f

def main():
    cv2.setNumThreads(1);p=argparse.ArgumentParser();p.add_argument('quick4');p.add_argument('catalog');p.add_argument('source');p.add_argument('target');p.add_argument('--format',choices=FORMATS,default='hd');a=p.parse_args();raw=subprocess.check_output(['ffmpeg','-v','error','-i',a.source,'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-']);pcm=np.frombuffer(raw,dtype='<f4')[:480000];d=Performance(load_performance_assets(a.quick4,a.catalog),pcm,a.format);print('percussive attacks',[len(e) for e in d.attacks],'clock',d.clock,flush=True);export(d,a.source,a.target)
if __name__=='__main__':main()
