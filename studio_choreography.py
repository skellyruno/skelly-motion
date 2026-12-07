"""Shared, cue-gated scene compositions: profiles bias selection, not availability."""
from collections import deque
import cv2 as cv
import numpy as np

MODES=('liminal_echo','nocturnal_ritual','liquid_chrome','kinetic_underground','cinematic_surrealism','skelly_signature','all_fusion')
# Each profile can call every technique. Primary/secondary priorities are distinct.
ORDERS={m:tuple((i+j)%6 for j in (0,2,4,1,3,5)) for i,m in enumerate(MODES[:6])}

def cue_events(controls):
    """One soundtrack-wide sparse cue clock; new shots do not reset the style order."""
    c=np.asarray(controls,np.float32)
    hit=np.maximum.reduce([c[:,0]*.75,c[:,1],c[:,2]*.90,c[:,3]*.60,c[:,5],c[:,6]])
    events=[];last=-1000;previous=0.
    for i,value in enumerate(hit):
        if value>.42 and (previous<=.42 or value-previous>.18) and i-last>=42:
            events.append(i);last=i
        previous=value
    return events


class Choreography:
    def __init__(self,mode,w,h):
        self.mode=mode;self.w=w;self.h=h;self.cues=None;self.start=-1000;self.effect=0;self.events=0;self.previous=0.;self.history=deque(maxlen=13);self.counts={k:0 for k in ('echo','burn','refraction','impact','mirror','framing')}
        self.x,self.y=np.meshgrid(np.linspace(0,1,w,dtype=np.float32),np.linspace(0,1,h,dtype=np.float32));self.names=tuple(self.counts)
    def apply(self,out,a,depth,controls,i,strength,budget,palette,cut=False):
        beat,bass,mid,high,energy,change,phrase=map(float,controls)
        hit=max(beat*.75,bass,mid*.90,high*.60,change,phrase)
        if cut:self.history.clear();self.start=-1000;self.previous=hit;return out,a,depth
        delayed=self.history[0] if len(self.history)==13 else None
        # Small bounded real-picture history, not a synthesized performer.
        sw=min(self.w,320);sh=max(1,round(self.h*sw/self.w))
        self.history.append((np.uint8(np.clip(cv.resize(out,(sw,sh),interpolation=cv.INTER_AREA)*255,0,255)),np.uint8(np.clip(cv.resize(a,(sw,sh),interpolation=cv.INTER_AREA)*255,0,255))))
        # Sparse sustained compositions. Distinct primary effects, with the whole
        # library available on later accents. No fixed-time or silent flashes.
        ordinal=self.cues.get(i) if self.cues is not None else None
        local=self.cues is None and hit>.42 and (self.previous<=.42 or hit-self.previous>.18) and i-self.start>=42
        if ordinal is not None or local:
            order=ORDERS.get(self.mode,(0,1,2,3,4,5))
            if self.mode=='all_fusion':
                scores=np.array([mid+phrase,1-energy+change,bass+high,beat+bass,phrase+change,energy+beat],np.float32)
                if self.events:scores[self.effect]-=3
                self.effect=int(np.argmax(scores))
            else:self.effect=order[(self.events if ordinal is None else ordinal)%6]
            self.start=i;self.events+=1
        self.previous=hit;age=i-self.start
        if not 0<=age<30:return out,a,depth
        level=float(strength)*float(budget)*min(1.,(age+1)/4,(30-age)/8)
        if level<.025:return out,a,depth
        h,w=self.h,self.w;bg=(1-np.clip(a,0,1));alpha=bg[...,None]
        if self.effect==0 or self.effect==4:
            # Mirrored environmental panels, preserving central foreground. No
            # new subject invented when the matte is absent.
            if np.any(a>.5) and (self.effect==4 or (delayed is not None and delayed[1].max()>127)):
                self.counts[self.names[self.effect]]+=1
                shift=round(w*(.28 if self.effect==0 else .35))*(1 if self.events%2 else -1);m=np.float32([[1,0,-shift],[0,1,0]])
                mirror=cv.flip(out,1) if self.effect==4 else cv.resize(delayed[0],(w,h)).astype(np.float32)/255
                ghost=cv.warpAffine(mirror,m,(w,h),borderMode=cv.BORDER_REFLECT_101)
                matte=cv.warpAffine(cv.flip(a,1) if self.effect==4 else cv.resize(delayed[1],(w,h)).astype(np.float32)/255,m,(w,h))
                tint=ghost*.7+palette*.3
                out=out+(tint-out)*(matte[...,None]*alpha*level*.82)
                if self.effect==4:
                    side=np.clip((np.abs(self.x-.5)-.27)*9,0,1)*bg*level*.67
                    out=out+(cv.flip(out,1)-out)*side[...,None]
        elif self.effect==1:
            self.counts[self.names[self.effect]]+=1
            # Inherit the original Analog Ritual optical burn field.
            from studio_analog_optics import burn_field
            field=burn_field(self.x,self.y,age/29,1 if self.events%2 else -1)
            warm=np.array([.18,.57,1.],np.float32)
            out=out+(warm-out)*(field[...,None]*alpha*level*.52)
            # Dark film gate, with a drifting burn confined to the environment.
            gate=np.clip((np.maximum(np.abs(self.x-.5),np.abs(self.y-.5))-.39)*12,0,1)
            out*=1-(gate*bg*level*.45)[...,None]
        elif self.effect==2:
            self.counts[self.names[self.effect]]+=1
            # Larger material movement only outside confirmed foreground.
            dx=np.sin(self.y*9+age*.13)*w*.10*level;dy=np.cos(self.x*8-age*.09)*h*.035*level
            ref=cv.remap(out,self.x*(w-1)+dx,self.y*(h-1)+dy,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            out=out+(ref-out)*alpha*level*.80
        elif self.effect==3:
            self.counts[self.names[self.effect]]+=1
            z=1+.24*level;cx=.5;cy=.5
            if np.any(a>.5):mass=max(1.,float(a.sum()));cx=float((a*self.x).sum()/mass);cy=float((a*self.y).sum()/mass)
            m=np.float32([[z,0,np.clip((.5-z*cx)*w,-(z-1)*w,0)],[0,z,np.clip((.5-z*cy)*h,-(z-1)*h,0)]])
            out=cv.warpAffine(out,m,(w,h),borderMode=cv.BORDER_REFLECT_101);a=cv.warpAffine(a,m,(w,h))
            if depth is not None:depth=cv.warpAffine(depth,m,(w,h),borderMode=cv.BORDER_REFLECT_101)
        else:
            # Inherited editorial canvas, now an actual animated picture-in-picture
            # composition. Preserve the complete source instead of covering faces.
            self.counts[self.names[self.effect]]+=1
            z=1-.18*level;nw=max(1,round(w*z));nh=max(1,round(h*z));x=(w-nw)//2;y=(h-nh)//2
            small=cv.resize(out,(max(2,w//8),max(2,h//8)),interpolation=cv.INTER_AREA)
            backdrop=cv.resize(cv.GaussianBlur(small,(0,0),max(.6,h*.025/8)),(w,h),interpolation=cv.INTER_LINEAR)*(1-.78*level)
            backdrop[y:y+nh,x:x+nw]=cv.resize(out,(nw,nh),interpolation=cv.INTER_AREA)
            mask=np.zeros_like(a);mask[y:y+nh,x:x+nw]=cv.resize(a,(nw,nh),interpolation=cv.INTER_AREA)
            if depth is not None:
                d=np.zeros_like(depth);d[y:y+nh,x:x+nw]=cv.resize(depth,(nw,nh),interpolation=cv.INTER_AREA);depth=d
            out=backdrop;a=mask
        return out,a,depth
