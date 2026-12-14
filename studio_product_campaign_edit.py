"""Camera-led R22 edit using only verified whole native performances.
Previous accepted movie remains unchanged outside genuine replacement windows.
"""
from pathlib import Path
import cv2,numpy as np
from studio_product_editorial import Editorial,BONE,INK,ACID,WHITE,bgr,export,probe
from studio_product_cinema import camera_view,smooth
from studio_product_performance_campaign import roi_camera

class CampaignEdit(Editorial):
    def __init__(self,source,takes,format):
        self.w,self.h={'hd':(1920,1080),'preview':(960,540)}[format];self.s=self.w/960
        self.font_dir=Path('/usr/share/fonts/opentype/inter');self.mono=Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf')
        info=next(s for s in probe(source) if s['codec_type']=='video')
        if int(info['nb_read_frames'])!=720 or info['avg_frame_rate']!='24/1' or abs(float(info['duration'])-30)>.001:raise ValueError('verified 30-second 24 fps base required')
        self.video=cv2.VideoCapture(str(source));self.pos=0;self.takes=takes
        self.shots={i:t for t in takes for i in range(t['start_frame'],t['start_frame']+96)}
        self.motion={}
        for t in takes:
            # Camera is guided by measured parameter velocity, not a fabricated display.
            v=np.array(t['automation']);motion=np.abs(np.gradient(v));m=np.convolve(motion,np.ones(9)/9,'same');self.motion[t['start_frame']]=np.clip(m/max(np.quantile(m,.95),1e-8),0,1)
    def close(self):self.video.release()
    def frame(self,k):
        if not 0<=k<720:raise ValueError('frame outside movie')
        if self.pos!=k:self.video.set(cv2.CAP_PROP_POS_FRAMES,k);self.pos=k
        ok,base=self.video.read();self.pos+=1
        if not ok:raise ValueError('base decode failed')
        if k not in self.shots:return cv2.resize(base,(self.w,self.h),interpolation=cv2.INTER_AREA)
        t=self.shots[k];i=k-t['start_frame'];j=i*30//24;p=i/95;m=t['metadata'];path=t['folder']/f'focus-{j:04d}.png'
        im=cv2.imread(str(path));assert im is not None and (im.shape[1],im.shape[0])==tuple(m['focus'])
        color=INK if m['type'] in (31,6) else BONE;fg=WHITE if color==INK else INK;f=np.full((self.h,self.w,3),bgr(color),np.uint8)
        self.text(f,t['effect'].upper()+'.',34,22,64,fg,maxw=892)
        self.rect(f,34,88,892,2,ACID if fg==WHITE else INK)
        # Full effect visible through the entire shot. First frames reveal the
        # complete panel; camera smoothly tightens around the attached control.
        self.picture(f,im,770,304,280,410,1,True)
        wide=roi_camera(m['control'],m['focus'],padding=3.6);close=roi_camera(m['control'],m['focus'],padding=1.65)
        intensity=.80*smooth(p/.27)+.20*self.motion[t['start_frame']][j]
        box=tuple(a+(b-a)*intensity for a,b in zip(wide,close))
        ww,hh=self.p(480),self.p(360);x,y=self.p(45),self.p(112)
        f[y:y+hh,x:x+ww]=camera_view(im,box,(ww,hh))
        self.text(f,t['label'].upper()+' / ACTUAL NATIVE AUTOMATION',45,489,15,fg,'mono',maxw=530)
        self.text(f,'SKELLIERE / REAL PERFORMANCE',924,520,12,fg,'mono','right',maxw=800)
        # Match-direction rectangular edge, brief, clear of the real control.
        if i<5:self.rect(f,0,0,960*(1-smooth((i+1)/5)),6,ACID)
        return f

def render_campaign(source,takes,output,format):
    d=CampaignEdit(source,takes,format)
    try:return export(d,source,output)
    finally:d.close()
