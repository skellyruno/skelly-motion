"""R18 — music-reactive editorial choreography of verified native captures.
Rigid 2D performers, separate soundtrack feature lanes, no simulated DSP/control states.
"""
from bisect import bisect_right
import argparse, math, subprocess
import cv2
import numpy as np
from studio_product_editorial import BONE, INK, ACID, WHITE, bgr, fit_shape, export
from studio_product_kinetic import Kinetic, load_kinetic_assets, FORMATS, RED, PURPLE, easeout
from studio_product_signature import edit_clock

STORY=(('wake',2.0),('ensemble',3.0),('pressure',2.6),('macro',1.8),('demon',2.5),('reels',2.3),('delay',2.5),('pitch',2.3),('duet',2.5),('formation',3.1),('count',1.7),('hero',3.7))
LIME=(177,231,92); STEEL=(163,174,158)


def rhythm_lanes(pcm):
    """Extract distinct spectral-flux attacks from 10ms samples. No stem separation.
    Return 24fps attack/release envelopes and actual detected attack indices.
    """
    x=np.asarray(pcm,dtype=np.float32)
    if x.shape!=(480000,) or not np.isfinite(x).all():raise ValueError('expected 30-second mono PCM')
    n=1024; hop=160; sr=16000
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,(n//2,n//2)),n)[::hop]
    z=np.abs(np.fft.rfft(windows*np.hanning(n),axis=1)); hz=np.fft.rfftfreq(n,1/sr)
    lanes=np.zeros((720,3),np.float32); attacks=[]
    for j,(lo,hi,release,min_gap) in enumerate(((35,180,4.8,.19),(180,2200,3.1,.14),(2200,7600,1.8,.09))):
        s=np.log1p(z[:,(hz>=lo)&(hz<hi)]); raw=np.maximum(0,np.diff(s,axis=0,prepend=s[:1])).mean(axis=1)
        norm=np.quantile(raw,.93); ev=[]
        # Sparse attacks may occupy less than 7% of the timeline.
        if norm<=1e-6 and raw.max()>1e-6:
            norm=np.quantile(raw[raw>max(1e-6,raw.max()*.02)],.80)
        if norm>1e-6:
            strength=raw/norm; candidates=[i for i in range(2,len(raw)-2) if strength[i]>=.90 and strength[i]>=max(strength[i-2:i+3]) and i*hop/sr<30]
            accepted=[]
            for i in sorted(candidates,key=lambda i:(-strength[i],i)):
                if all(abs(i-a)*hop/sr>=min_gap for a in accepted):accepted.append(i)
            for i in sorted(accepted):
                k=min(719,round(i*hop/sr*24)); amp=min(1.,float(strength[i]/2.3));ev.append((k,amp))
                # One-frame wind-up, a peak at the measured attack, then an eased return.
                if k:lanes[k-1,j]=max(lanes[k-1,j],.22*amp)
                for m in range(k,min(720,k+int(4*release)+1)):
                    lanes[m,j]=max(lanes[m,j],amp*math.exp(-(m-k)/release))
        attacks.append(tuple(ev))
    return lanes,tuple(attacks)


def motion_pose(k,j,lanes,style='bounce',phase=0.0):
    """Independent bounded translation/rotation/scale, deterministically seekable.
    All movement is whole-capture motion. Each local point remains a similarity transform.
    """
    low,mid,high=map(float,lanes[k]); lag=min(719,max(0,k-j%3)); follower=float(lanes[lag,0]); side=(-1 if j%2 else 1)
    # Alternate stance from the actual attack count, supplied by caller as phase.
    sway=math.sin(phase+j*1.13); strength=.68*low+.32*follower
    if style=='bounce':return (side*(10*mid+19*sway*strength),-48*strength+7*high,side*(11*mid+5*strength)+4*sway,1+.085*strength)
    if style=='duet':return (side*(35*mid+14*strength),-40*follower+8*high,side*(15*mid+6*sway),1+.065*strength)
    if style=='solo':return (23*sway*mid,-25*strength,9*sway*mid+4*high,1+.09*strength)
    if style=='glide':return (27*sway*strength,-14*mid,7*sway*mid,1+.045*strength)
    raise ValueError('unknown dance style')


def rigid_sprite(im,w,h,angle,scale=1):
    """Return a BGR sprite and antialiased mask; no stretching or inpainted knobs."""
    iw,ih=fit_shape(im,max(1,round(w*scale)),max(1,round(h*scale)))
    pix=cv2.resize(im,(iw,ih),interpolation=cv2.INTER_AREA if iw<im.shape[1] else cv2.INTER_CUBIC)
    r=math.radians(angle); ow=max(1,math.ceil(abs(iw*math.cos(r))+abs(ih*math.sin(r)))+4);oh=max(1,math.ceil(abs(ih*math.cos(r))+abs(iw*math.sin(r)))+4)
    m=cv2.getRotationMatrix2D((iw/2,ih/2),angle,1);m[:,2]+=[(ow-iw)/2,(oh-ih)/2]
    mask=cv2.warpAffine(np.full((ih,iw),255,np.uint8),m,(ow,oh),flags=cv2.INTER_LINEAR)
    img=cv2.warpAffine(pix,m,(ow,oh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return img,mask


def composite(frame,img,mask,x,y,opacity=1):
    x1=max(0,x);y1=max(0,y);x2=min(frame.shape[1],x+img.shape[1]);y2=min(frame.shape[0],y+img.shape[0])
    if x1>=x2 or y1>=y2:return
    dst=frame[y1:y2,x1:x2]; a=mask[y1-y:y2-y,x1-x:x2-x].astype(np.float32)[:,:,None]*(opacity/255)
    dst[:]=np.rint(dst*(1-a)+img[y1-y:y2-y,x1-x:x2-x]*a).astype(np.uint8)

class Choreo(Kinetic):
    def __init__(self,a,pcm,format='hd',**kw):
        super().__init__(a,pcm,format,**kw)
        self.lanes,self.attacks=rhythm_lanes(pcm); self.clock=edit_clock(STORY,30,24,self.events);self.edges=[b for _,b in self.clock]
        # Beat-relative phase uses observed low-band attacks, never an assumed BPM grid.
        ticks=sorted(set(k for k,_ in self.attacks[0]));self.phase=np.zeros(720)
        for k in range(720):
            ix=bisect_right(ticks,k)
            if ix and ix<len(ticks):self.phase[k]=math.pi*(ix-1+(k-ticks[ix-1])/(ticks[ix]-ticks[ix-1]))
            elif ix:self.phase[k]=math.pi*(ix-1)
        self.cast=[self.panels['color',0],self.panels['dyn',2],self.panels['delay',1],self.panels['tune',3]]
        self.groups={'pressure':[self.panels['dyn',2],self.panels['dyn',3]],'delay':[self.panels['delay',0],self.panels['delay',1]],'duet':[self.panels['tune',0],self.panels['approved',3]]}
        self.titlecolors=(BONE,INK,ACID,RED,PURPLE)
    def label(self,f,k,txt,fg):
        self.text(f,'SKELL AUDIO    /    SIGNAL IN MOTION',24,18,12,fg,'mono',maxw=self.W-48)
        self.rect(f,24,self.H-28,self.W-48,1,fg);self.text(f,txt,24,self.H-22,11,fg,'mono',maxw=self.W-75)
        self.text(f,f'{k//24:02d}',self.W-24,self.H-22,11,fg,'mono','right')
    def rings(self,f,x,y,k,col):
        low,mid,hi=self.lanes[k]
        for j in range(3):
            w=self.p((.18+j*.16)*self.W+40*low);h=max(1,self.p((.05+j*.038)*self.H+12*mid))
            cv2.ellipse(f,(self.p(x),self.p(y)),(max(1,w),h),0,0,360,bgr(col),max(1,self.p(1+j%2)),cv2.LINE_AA)
    def dance(self,f,im,x,y,w,h,k,j=0,style='bounce',amount=1,enter=1,base_angle=0):
        dx,dy,ang,scale=motion_pose(k,j,self.lanes,style,self.phase[k]); amount=float(amount)
        x+=dx*amount+(1-enter)*(-45 if j%2==0 else 45);y+=dy*amount+(1-enter)*35
        ang=base_angle+ang*amount;scale=(1+(scale-1)*amount)*(.92+.08*enter)
        pix,mask=rigid_sprite(im,self.p(w),self.p(h),ang,scale);xx=self.p(x)-pix.shape[1]//2;yy=self.p(y)-pix.shape[0]//2
        # Soft contact/offset shadow follows the performer; no color grading of capture pixels.
        xx=max(self.p(12),min(self.w-pix.shape[1]-self.p(12),xx)); yy=max(self.p(34),min(self.h-pix.shape[0]-self.p(31),yy))
        shadow=cv2.GaussianBlur(mask,(0,0),max(.5,self.p(4)))
        composite(f,np.zeros_like(pix),shadow,xx+self.p(6),yy+self.p(12),.28)
        composite(f,pix,mask,xx,yy)
    def headline(self,f,txt,p,k,col,x=None,y=53,size=None):
        x=self.W/2 if x is None else x;size=size or (84 if self.compact else 116)
        self.kinetic(f,txt,x,y-6*self.lanes[k,1],size,col,p,self.W-50,align='center')
    def group(self,f,images,k,p,style='bounce',formation=False):
        W,H=self.W,self.H;v=self.vertical;C=self.compact;N=len(images)
        for j,im in enumerate(images):
            ent=easeout((p-j*.055)/.20)
            if N==4 and v:
                x=W*(.27+.46*(j%2)); y=H*(.33+.34*(j//2));pw=W*.36;ph=H*.30;amt=.68
            elif N==4:
                # A wave across four modules; the last shot converges to a single line.
                q=easeout(p/.75) if formation else 0
                x=W*(.15+.233*j)+(1-q)*20*math.sin(self.phase[k]+j);y=H*(.64 if not C else .65)+(1-q)*24*math.sin(j*1.6+self.phase[k]);pw=W*.21;ph=H*.54 if not C else H*.51;amt=.57 if C else 1.0
            else:
                x=W*(.26+.48*j);y=H*(.58 if v else .64)+(12 if j else -12)*float(self.lanes[k,1]);pw=W*(.32 if C else .33);ph=H*(.65 if v else .55);amt=.64 if C else 1.25
            self.dance(f,im,x,y,pw,ph,k,j,style,amt,ent,(-4 if j%2==0 else 4)*(1-(p if formation else 0)))
    def scene(self,i,p,k):
        name=STORY[i][0];W,H=self.W,self.H;C=self.compact;v=self.vertical;low,mid,high=self.lanes[k];a=self.a;ent=easeout(p/.22)
        bg={'wake':INK,'ensemble':BONE,'pressure':ACID,'macro':BONE,'demon':RED,'reels':INK,'delay':BONE,'pitch':PURPLE,'duet':ACID,'formation':INK,'count':ACID,'hero':INK}[name]
        fg=WHITE if bg in (INK,RED,PURPLE) else INK;f=self.bg[bg].copy()
        if name=='wake':
            self.rings(f,W*.52,H*.70,k,(53,67,46));self.headline(f,'WAKE',p,k,WHITE,y=62,size=150 if not C else 118)
            self.headline(f,'THE SIGNAL.',p-.07,k,ACID,y=H*(.25 if v else .36),size=122 if not C else 84)
            self.dance(f,self.emblem,W/2,H*(.64 if v else .74),W*.24,H*.23,k,0,'solo',.65,ent)
        elif name in ('ensemble','formation'):
            self.headline(f,'SOUND IN MOTION.' if name=='ensemble' else 'BUILD YOUR CHAIN.',p,k,fg,size=90 if not C else 59)
            if name=='ensemble':self.rings(f,W*.5,H*.82,k,(190,194,177))
            else:self.rings(f,W*.5,H*.82,k,(58,80,53))
            self.group(f,self.cast,k,p,'bounce',name=='formation')
        elif name=='pressure':
            self.headline(f,'FEEL THE PRESSURE.',p,k,INK,size=84 if not C else 53)
            self.rings(f,W/2,H*.80,k,(148,185,80));self.group(f,self.groups[name],k,p,'duet')
        elif name=='macro':
            # A moving camera crop of an original capture, not a rebuilt knob.
            if C:
                self.headline(f,'EVERY DETAIL.',p,k,INK,size=70);self.dance(f,self.details['macro'],W/2,H*.56,W*.83,H*.66,k,0,'glide',.65,ent)
            else:
                self.title(f,[('EVERY',INK),('DETAIL.',INK)],p,INK,W*.57,H*.23,W*.40,116,122)
                self.dance(f,self.details['macro'],W*.28,H*.51,W*.49,H*.82,k,0,'glide',.78,ent)
        elif name in ('demon','pitch'):
            im=self.details['demon' if name=='demon' else 'skull'];words=('BREAK','THE RULES.') if name=='demon' else ('IN YOUR','KEY.')
            self.rings(f,W*(.50 if C else .27),H*.78,k,(131,52,55) if name=='demon' else (73,63,94))
            if C:
                self.headline(f,words[0],p,k,WHITE,y=52,size=85);self.headline(f,words[1],p-.05,k,ACID,y=130,size=69);self.dance(f,im,W/2,H*(.61 if v else .66),W*.82,H*(.62 if v else .50),k,0,'solo',.85,ent)
            else:
                self.title(f,[(words[0],WHITE),(words[1],ACID)],p,fg,W*.54,H*.25,W*.43,112,115)
                self.dance(f,im,W*.28,H*.52,W*.46,H*.82,k,0,'solo',1.1,ent)
        elif name=='reels':
            self.headline(f,'REPEAT.',p,k,ACID,size=105 if not C else 90)
            im=a['reels'][min(23,int(p*24))];self.dance(f,im,W/2,H*.64,W*.78,H*.55,k,0,'glide',.8,ent)
        elif name in ('delay','duet'):
            self.headline(f,'BEND TIME.' if name=='delay' else 'SET IT IN MOTION.',p,k,fg,size=92 if not C else 58)
            self.rings(f,W/2,H*.80,k,(190,194,177) if name=='delay' else (150,189,82));self.group(f,self.groups[name],k,p,'duet')
        elif name=='count':
            self.headline(f,'38',p,k,INK,y=48,size=300 if not C else 218)
            self.headline(f,'EFFECTS. ONE RACK.',p-.06,k,INK,y=H*(.48 if v else .65),size=80 if not C else 58)
        elif name=='hero':
            self.headline(f,'SKELLIERE',p,k,WHITE,size=105 if not C else 84)
            self.rings(f,W/2,H*.78,k,(50,70,48));self.dance(f,a['approved'],W/2,H*(.52 if v else .59),W*.88,H*.58,k,0,'glide',.34*(1-easeout(p/.65)),ent)
            self.text(f,'THE NOBLE ART OF SOUND',W/2,H-61,18,ACID,'mono','center',maxw=W-48)
        self.label(f,k,{'wake':'WAKE THE SIGNAL','ensemble':'FOUR SELECTED EFFECTS','pressure':'DYNAMICS','macro':'ORIGINAL HARDWARE DETAILS','demon':'DEMON / CHARACTER','reels':'TAPE ECHO / CAPTURED MOTION','delay':'DELAY / TAPE ECHO','pitch':'SKELL TUNE','duet':'CHORUS / FLANGER','formation':'MODULAR EFFECTS','count':'MODULAR EFFECT RACK','hero':'SKELL AUDIO'}[name],fg)
        return f
    def frame(self,k):
        if not isinstance(k,int) or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];p=(k-a)/max(1,b-a-1);f=self.scene(i,p,k)
        # Fast direction-changing shutter wipe; never blend or warp a captured control.
        if i and k-a<3:
            previous=self.scene(i-1,1,a-1);t=easeout((k-a+1)/3);edge=round(self.w*t)
            if i%2:f[:,edge:]=previous[:,edge:]
            else: f[:,:self.w-edge]=previous[:,:self.w-edge];edge=self.w-edge
            if 0<edge<self.w:f[:,max(0,edge-self.p(5)):min(self.w,edge+self.p(5))]=bgr(ACID)
        return f

def main():
    cv2.setNumThreads(1);p=argparse.ArgumentParser();p.add_argument('quick4');p.add_argument('catalog');p.add_argument('source');p.add_argument('target');p.add_argument('--format',choices=FORMATS,default='hd');args=p.parse_args()
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',args.source,'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-']);pcm=np.frombuffer(raw,dtype='<f4')[:480000]
    d=Choreo(load_kinetic_assets(args.quick4,args.catalog),pcm,args.format);print('attacks per band',[len(v) for v in d.attacks],'clock',d.clock,flush=True);export(d,args.source,args.target)
if __name__=='__main__':main()
