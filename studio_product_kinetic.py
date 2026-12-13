"""R17: source-faithful, soundtrack-driven editorial motion. No simulated DSP.
Retains R16 asset contract and export verification. All product imagery uses
uniform transforms of verified capture pixels; text and signal graphics are separate.
"""
from pathlib import Path
from bisect import bisect_right
from functools import lru_cache
import argparse, math, subprocess, json
import cv2
import numpy as np
from PIL import ImageFont
from zipfile import ZipFile
from studio_product_editorial import (Editorial, load_assets, read_checked, crop,
    fit_shape, bgr, export, BONE, INK, ACID, WHITE, MID, probe, audio_hash)
from studio_product_signature import transients, edit_clock

STORY=(('wake',2.5),('instrument',1.8),('pressure',2.4),('detail',2.2),
       ('color',2.4),('time',1.7),('reels',2.1),('states',1.8),
       ('pitch',2.4),('motion',2.2),('assembly',2.5),('count',1.8),('hero',4.2))
RED=(111,32,38); PURPLE=(47,36,61); BLACK=(12,16,14)
CAPTURES={'sync':('echo_sync_readout.png','8cdd7284ce8613c28947f909498c6b974aa968bc5621d8f479a502eb874ceb84'),
          'slap':('echo_slapback_readout.png','f59aa8317e6ab588a45bd930427307aac4e959e46d3c3889c5ad1bebab3abe8d')}
FORMATS={'hd':(1920,1080),'preview':(960,540),'vertical':(1080,1920),'square':(1080,1080),'uhd':(3840,2160)}

def easeout(x):return 1-(1-float(np.clip(x,0,1)))**3

def load_kinetic_assets(q,c):
    a=load_assets(q,c)
    with ZipFile(q) as z:
        for k,v in CAPTURES.items():a[k]=read_checked(z,*v)
    return a

def soundtrack_features(x):
    """Independent 24 fps RMS and spectrum, not inferred plug-in processing."""
    x=np.asarray(x,dtype=np.float32)
    if x.shape!=(480000,) or not np.isfinite(x).all():raise ValueError('expected 30s mono 16k PCM')
    rms=[]; bands=[]
    padded=np.pad(x,(512,512));freq=np.fft.rfftfreq(1024,1/16000)
    for k in range(720):
        t=round((k+.5)*16000/24);w=padded[t:t+1024];rms.append(np.sqrt(np.mean(w*w)))
        z=np.abs(np.fft.rfft(w*np.hanning(1024)))
        bands.append([np.sqrt(np.mean(z[(freq>=lo)&(freq<hi)]**2)) for lo,hi in ((40,180),(180,1000),(1000,4000),(4000,7600))])
    rms=np.asarray(rms);bands=np.asarray(bands)
    return np.clip(rms/max(np.quantile(rms,.95),1e-8),0,1), np.clip(bands/np.maximum(np.quantile(bands,.95,axis=0),1e-8),0,1)

class Kinetic(Editorial):
    def __init__(self,a,pcm,format='hd',**kwargs):
        if format not in FORMATS:raise ValueError('unknown format')
        self.events=transients(pcm);self.energy,self.bands=soundtrack_features(pcm)
        super().__init__(a,self.events,width=960,height=540,**kwargs)
        self.w,self.h=FORMATS[format]; self.s=self.w/960 if format in ('hd','preview','uhd') else self.w/540
        self.W,self.H=self.w/self.s,self.h/self.s;self.vertical=self.W<self.H;self.compact=self.W<=540
        self.clock=edit_clock(STORY,30,24,self.events);self.edges=[b for _,b in self.clock]
        self.emblem=crop(a['approved'],(17,7,53,56));self.details['macro']=crop(a['approved'],(270,386,474,634))
        self.details['meter']=crop(a['approved'],(264,220,478,360))
        self.details['sync']=crop(a['sync'],(497,113,742,768));self.details['slap']=crop(a['slap'],(497,113,742,768))
        self.bg={}
        for c in (BONE,INK,ACID,RED,PURPLE,BLACK):
            f=np.empty((self.h,self.w,3),np.uint8);f[:]=bgr(c);self.bg[c]=f
        self.pulse=np.zeros(720)
        for t,v in self.events:
            k=round(t*24)
            for j in range(k,min(720,k+5)): self.pulse[j]=max(self.pulse[j],v*math.exp(-(j-k)/1.5))
        
    def kinetic(self,f,txt,x,y,size,color,p,maxw,align='left',delay=0):
        """Staggered glyph reveal. Keep uniform type scale, glyph advances and full line anchor."""
        sprite=self.text_sprite(txt,size,color,'heavy');lim=self.p(maxw)
        if sprite.shape[1]>lim:sprite=cv2.resize(sprite,(lim,round(sprite.shape[0]*lim/sprite.shape[1])),interpolation=cv2.INTER_AREA)
        xx=self.p(x)-(sprite.shape[1]//2 if align=='center' else 0); yy=self.p(y)
        # Split the full, correctly kerned line at glyph advances. Staggered
        # vertical entrances and a short exposure trail apply only to type.
        from studio_product_editorial import resolve_font
        font=resolve_font(self.font_dir/'InterDisplay-Black.otf',max(1,self.p(size)),'heavy')
        advances=[0]+[font.getlength(txt[:i]) for i in range(1,len(txt)+1)]
        bounds=[round(v/max(advances[-1],1)*sprite.shape[1]) for v in advances]
        bounds[-1]=sprite.shape[1]
        if p>=delay+.40:self.overlay(f,sprite,xx,yy);return
        for j,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
            if hi<=lo:continue
            phase=(p-delay-j*.13/max(1,len(txt)-1))/.24
            if phase<=0:continue
            t=easeout(phase);part=sprite[:,lo:hi];shift=self.p(28*(1-t))
            if 0<phase<.70:
                trail=part.copy();trail[:,:,3]=(trail[:,:,3].astype(np.float32)*.22*(1-t)).astype(np.uint8)
                self.overlay(f,trail,xx+lo,yy+shift+self.p(6))
            self.overlay(f,part,xx+lo,yy+shift)
    def signal(self,f,k,x,y,w,h,col):
        # Actual soundtrack spectrum at this frame, never labeled a plugin meter.
        for j,v in enumerate(self.bands[k]):
            bw=w/4-5;self.rect(f,x+j*w/4,y+h*(1-v),bw,h*v,col)
    def title(self,f,lines,p,fg,x,y,w,size,spacing=None):
        for i,(txt,c) in enumerate(lines):self.kinetic(f,txt,x,y+i*(spacing or size*.94),size,c or fg,p,w,delay=i*.07)
    def edge(self,f,i,k,fg):
        W,H=self.W,self.H
        self.text(f,'SKELL AUDIO',24,18,12,fg,'mono');self.text(f,f'{i+1:02d} / {len(STORY):02d}',W-24,18,12,fg,'mono','right')
        self.rect(f,24,39,W-48,1,fg);self.rect(f,24,H-31,W-48,1,fg)
        self.rect(f,24,H-31,(W-48)*(k+1)/720,2,ACID if fg==WHITE else INK)
        self.text(f,'THE NOBLE ART OF SOUND',24,H-23,10,fg,'mono',maxw=W-120)
    def artwork(self,f,im,x,y,w,h,p,enter=0,scale=1,shadow=True):
        t=easeout((p-enter)/.32);self.picture(f,im,x+36*(1-t),y+30*(1-t),w,h,scale*(.93+.07*t),shadow)
    def scene(self,i,p,k):
        name=STORY[i][0];W,H=self.W,self.H;C=self.compact;v=self.vertical;T=easeout(p/.28);pulse=self.pulse[k];e=float(np.clip(p,0,1));a=self.a
        bg={'wake':INK,'instrument':BONE,'pressure':BONE,'detail':ACID,'color':RED,'time':BONE,'reels':INK,'states':BONE,'pitch':PURPLE,'motion':BONE,'assembly':INK,'count':ACID,'hero':INK}[name]
        fg=WHITE if bg in (INK,RED,PURPLE) else INK;f=self.bg[bg].copy();self.edge(f,i,k,fg)
        # 540x960 and 540x540 get independently arranged compositions.
        if name=='wake':
            self.rect(f,24,56,8+8*pulse,H-108,ACID)
            self.title(f,[('WAKE',WHITE),('THE',WHITE),('SIGNAL.',ACID)],p,fg,54,70,W-86,112 if C else 151,115 if C else 126)
            self.signal(f,k,W-146,H-92,118,40,ACID)
            if v:self.picture(f,self.emblem,W/2,H*.68,150,180,1+.025*pulse)
        elif name=='instrument':
            self.kinetic(f,'THE INSTRUMENT.',24,58,94 if not C else 66,fg,p,W-48)
            self.artwork(f,a['approved'],W/2,H*.58,W-52,H*.66,p,scale=1+.02*e)
        elif name=='pressure':
            if C:
                self.title(f,[('SHAPE THE',None),('PRESSURE.',None)],p,fg,24,58,W-48,66 if v else 56,65 if v else 56); cy=H*(.59 if v else .66);ph=H*(.57 if v else .48)
                for j in range(2):self.artwork(f,self.panels['dyn',j+2],W*(.29+.42*j),cy,W*.44,ph,p,j*.08,1+.025*e)
            else:
                self.title(f,[('SHAPE',None),('THE',None),('PRESSURE.',None)],p,fg,32,100,410,94,100)
                for j in range(2):self.artwork(f,self.panels['dyn',j+2],566+j*190,270,244,420,p,j*.08,1+.035*e)
        elif name=='detail':
            # Closeup crop is fixed, only camera translation/scale changes.
            if C:self.kinetic(f,'FEEL THE DETAIL.',24,58,63,fg,p,W-48);self.artwork(f,self.details['macro'],W*.5,H*.56,W*.88,H*.65,p,scale=1+.06*e)
            else:self.artwork(f,self.details['macro'],247,270,466,452,p,scale=1+.045*e);self.title(f,[('FEEL',None),('THE',None),('DETAIL.',None)],p,fg,480,100,448,106,100)
        elif name=='color':
            if C:self.title(f,[('BREAK',WHITE),('THE RULES.',ACID)],p,fg,24,57,W-48,76 if v else 61,75 if v else 60);self.artwork(f,self.details['demon'],W/2,H*(.61 if v else .68),W*.9,H*(.61 if v else .48),p,scale=1+.05*e)
            else:self.artwork(f,self.details['demon'],270,271,444,430,p,scale=1+.07*e);self.title(f,[('BREAK',WHITE),('THE',WHITE),('RULES.',ACID)],p,fg,510,94,420,106,101)
        elif name=='time':
            if C:self.title(f,[('TIME IS',None),('A TOOL.',None)],p,fg,24,55,W-48,74 if v else 58,74 if v else 58);self.artwork(f,self.panels['delay',0],W*.28,H*(.60 if v else .67),W*.43,H*(.54 if v else .48),p);self.artwork(f,self.panels['delay',1],W*.72,H*(.60 if v else .67),W*.43,H*(.54 if v else .48),p,.07)
            else:self.title(f,[('TIME',None),('IS A TOOL.',None)],p,fg,32,103,455,127,124);self.artwork(f,self.panels['delay',0],575,269,240,421,p);self.artwork(f,self.panels['delay',1],785,269,240,421,p,.08)
        elif name=='reels':
            self.kinetic(f,'REPEAT.',24,56,104 if not C else 84,ACID,p,W-48)
            # Original temporal ordering, without interpolation or invented parameter changes.
            im=a['reels'][min(23,int(p*24))];self.picture(f,im,W*.5,H*(.57 if v else .62),W*(.68 if not C else .92),H*(.65 if v else .56),1+.035*e)
            self.text(f,'TAPE ECHO / CAPTURED MOTION',W-24,H-54,12,fg,'mono','right',maxw=W-48)
        elif name=='states':
            # Two distinct native states, not continuous or synchronized DSP evidence.
            self.kinetic(f,'TWO TIME STATES.',24,54,78 if not C else 56,fg,p,W-48)
            cy=H*.57;ph=H*.62 if not C else H*.56
            for j,key in enumerate(('sync','slap')):
                self.artwork(f,self.details[key],W*(.28+.44*j),cy,W*.40,ph,p,.07*j)
                self.text(f,'SYNC' if j==0 else 'SLAPBACK',W*(.28+.44*j),H-54,15,fg,'mono','center',maxw=W*.4)
        elif name=='pitch':
            if C:self.title(f,[('IN YOUR',ACID),('KEY.',WHITE)],p,fg,24,58,W-48,86 if v else 64,84 if v else 61);self.artwork(f,self.details['skull'],W/2,H*(.62 if v else .69),W*.9,H*(.61 if v else .45),p,scale=1+.05*e)
            else:self.title(f,[('IN YOUR',ACID),('KEY.',WHITE)],p,fg,34,104,450,119,122);self.artwork(f,self.details['skull'],725,271,410,424,p,scale=1+.07*e)
        elif name=='motion':
            self.kinetic(f,'SET IT IN MOTION.',24,54,82 if not C else 58,fg,p,W-48)
            for j,im in enumerate((self.panels['tune',0],self.panels['approved',3])):self.artwork(f,im,W*(.30+.40*j),H*.56,W*.36,H*.64,p,j*.06)
            self.signal(f,k,W*.43,H-88,W*.14,35,INK)
        elif name=='assembly':
            self.kinetic(f,'BUILD YOUR CHAIN.',24,54,84 if not C else 59,fg,p,W-48)
            for j,(key,idx) in enumerate((('color',0),('dyn',1),('delay',1),('tune',3))):
                if v:x=W*(.28+.44*(j%2));y=H*(.32+.34*(j//2));pw=W*.41;ph=H*.32
                else:x=W*(.15+.233*j);y=H*.56;pw=W*.22;ph=H*.65
                self.artwork(f,self.panels[key,idx],x,y,pw,ph,p,j*.085)
        elif name=='count':
            self.kinetic(f,'38',24,58,290 if not C else 210,INK,p,W-48)
            if C:self.title(f,[('EFFECTS.',None),('ONE RACK.',None)],p,fg,28,H*.52,W-56,68,68)
            else:self.title(f,[('EFFECTS.',None),('ONE RACK.',None)],p,fg,500,120,425,84,90)
        elif name=='hero':
            self.picture(f,self.emblem,W/2,64,39,49)
            self.kinetic(f,'SKELLIERE',W/2,98,102 if not C else 72,WHITE,p,W-48,align='center')
            self.artwork(f,a['approved'],W/2,H*(.60 if v else .65),W-48,H*(.59 if v else .49),p,scale=1+.015*e,shadow=False)
            self.text(f,'MODULAR EFFECT RACK',W/2,H-60,16,ACID,'mono','center',maxw=W-48)
        return f
    def frame(self,k):
        if not isinstance(k,int) or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];p=(k-a)/max(1,b-a-1);f=self.scene(i,p,k)
        # Brief directional match wipes across scene boundaries. Pixel-accurate
        # translation and graphic-only trailing lines; never distort source controls.
        n=5
        if i and k-a<n:
            t=easeout((k-a+1)/n);prev=self.scene(i-1,1,a-1);edge=round(self.w*t)
            if i%2: f[:,edge:]=prev[:,edge:]
            else: f[:,:self.w-edge]=prev[:,:self.w-edge];edge=self.w-edge
            if 0<edge<self.w:
                f[:,max(0,edge-self.p(3)):min(self.w,edge+self.p(3))]=bgr(ACID)
        return f

def main():
    cv2.setNumThreads(1);p=argparse.ArgumentParser();p.add_argument('quick4');p.add_argument('catalog');p.add_argument('source');p.add_argument('target');p.add_argument('--format',choices=FORMATS,default='hd');p.add_argument('--font-dir',default='/usr/share/fonts/opentype/inter');p.add_argument('--mono',default='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');a=p.parse_args()
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',a.source,'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-']);pcm=np.frombuffer(raw,dtype='<f4')[:480000]
    d=Kinetic(load_kinetic_assets(a.quick4,a.catalog),pcm,a.format,font_dir=a.font_dir,mono=a.mono);print('events',len(d.events),'clock',d.clock,flush=True);export(d,a.source,a.target)
if __name__=='__main__':main()
