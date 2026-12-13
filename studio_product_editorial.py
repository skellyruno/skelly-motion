"""R16: native-capture editorial campaign. No reconstructed controls or DSP claims.
Requires reviewed Quick4 archive and effect catalog from fac3b6a. Native pixels only;
all editorial transforms are uniform in-plane scale/translation.
"""
from pathlib import Path
from zipfile import ZipFile
from bisect import bisect_right
from functools import lru_cache
import argparse, hashlib, json, subprocess, tempfile, os, math, warnings
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_product_signature import transients, edit_clock
from studio_product_trailer import RACK_CAPTURE_HASHES, ease

ASSETS={
 'approved':('approved_studio.png','c3922e302126ca2ab41d1efaad2d35dd26a018aa51d44614eb6fa55feaedebd3'),
 'color':('mixhead_switches_150.png','03101ed5eadc781bd0c218ac2caf9365794c62c8d1d57216f0e8be4676513f8c'),
 'dyn':('new_dynamics_150.png','f8905efbf4e0df34f12f08c2a1d37938e01b017f6332a0556a35ca5ab7b756b4'),
 'delay':('skellay_delay3_150.png','70277f023f5f748e22f323dbf0d985351cdb46192c5f20fc3f2a3b894d10d5b6'),
 'tune':('tune_150.png','b772fee42374cc5efbcdf47e22e34cb6b0cc13117d64c56375e2d1b7f66c9a77'),
}
STORY=(('wake',1.5),('rack',2.6),('architecture',2),('dynamics',2.3),('color',2),('time',2.2),('reels',2.4),('tone',2.2),('pitch',2),('motion',2),('chain',2.5),('count',2.5),('hero',3.8))
BONE=(233,229,214); INK=(20,24,22); ACID=(192,237,114); WHITE=(246,246,237); MID=(105,115,105)
# BGR conversion is centralized; artwork itself is never recolored.
def bgr(c): return tuple(reversed(c))
def read_checked(z,name,digest):
    b=z.read(name)
    if hashlib.sha256(b).hexdigest()!=digest: raise ValueError('unreviewed capture: '+name)
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    if im is None: raise ValueError('invalid capture')
    return im

def load_assets(quick4,catalog):
    with ZipFile(quick4) as q, ZipFile(catalog) as c:
        a={k:read_checked(q if k=='approved' else c,*v) for k,v in ASSETS.items()}
        a['reels']=tuple(read_checked(q,f'motion/tape-motion-{i}.png',RACK_CAPTURE_HASHES[f'motion/tape-motion-{i}.png']) for i in range(24))
    if a['approved'].shape[:2]!=(842,1260) or any(a[k].shape[:2]!=(1263,1890) for k in ('color','dyn','delay','tune')): raise ValueError('incorrect capture size')
    return a

def crop(im,box):
    h,w=im.shape[:2]; x1,y1,x2,y2=box
    if not (0<=x1<x2<=1260 and 0<=y1<y2<=842): raise ValueError('invalid reviewed crop')
    return im[round(y1*h/842):round(y2*h/842),round(x1*w/1260):round(x2*w/1260)].copy()

def fit_shape(im,w,h):
    scale=min(w/im.shape[1],h/im.shape[0]); return max(1,round(im.shape[1]*scale)),max(1,round(im.shape[0]*scale))

@lru_cache(maxsize=128)
def resolve_font(file,size,kind):
    # Preserve the approved font when installed. On hosts without Inter, use
    # a real platform font; Pillow's scalable embedded font is the final fallback.
    windows=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    candidates=[Path(file),windows/({'heavy':'arialbd.ttf','medium':'arial.ttf','mono':'consola.ttf'}[kind]),
        Path('/usr/share/fonts/truetype/dejavu')/({'heavy':'DejaVuSans-Bold.ttf','medium':'DejaVuSans.ttf','mono':'DejaVuSansMono.ttf'}[kind])]
    for candidate in candidates:
        try:
            font=ImageFont.truetype(str(candidate),size)
            if candidate!=Path(file):warnings.warn(f'Editorial font fallback: {candidate}',RuntimeWarning,stacklevel=2)
            return font
        except OSError:continue
    warnings.warn('Editorial font fallback: Pillow embedded font',RuntimeWarning,stacklevel=2)
    return ImageFont.load_default(size=size)

class Editorial:
    def __init__(self,a,events=(),width=1920,height=1080,font_dir='/usr/share/fonts/opentype/inter',mono='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'):
        if (width,height) not in ((960,540),(1920,1080),(3840,2160)): raise ValueError('unsupported landscape canvas')
        self.a=a;self.w=width;self.h=height;self.s=width/960;self.fps=24;self.duration=30;self.clock=edit_clock(STORY,30,24,events);self.edges=[b for _,b in self.clock]
        self.font_dir=Path(font_dir);self.mono=Path(mono)
        self.panels={}
        for name in ('approved','color','dyn','delay','tune'):
            for i,(x1,x2) in enumerate(((247,492),(497,742),(747,992),(997,1249))): self.panels[name,i]=crop(a[name],(x1,113,x2,768))
        self.details={'demon':crop(a['color'],(259,141,479,535)),'skull':crop(a['tune'],(1010,215,1239,520)),'tone':crop(a['dyn'],(506,204,733,666)),'reel':crop(a['delay'],(511,221,728,360)),'knobs':crop(a['delay'],(510,374,728,742)),'opto':crop(a['approved'],(253,143,486,530)),'jet':crop(a['approved'],(1009,208,1236,607))}
        self.bg={}
        for color in (BONE,INK,ACID):
            arr=np.empty((height,width,3),np.uint8);arr[:]=bgr(color);self.bg[color]=arr
    def p(self,x):return round(x*self.s)
    @lru_cache(maxsize=256)
    def text_sprite(self,txt,size,color,kind):
        file=self.mono if kind=='mono' else self.font_dir/('InterDisplay-Black.otf' if kind=='heavy' else 'InterDisplay-Medium.otf')
        font=resolve_font(file,max(1,self.p(size)),kind)
        b=font.getbbox(txt); im=Image.new('RGBA',(max(1,b[2]-b[0]+4),max(1,b[3]-b[1]+4)));ImageDraw.Draw(im).text((2-b[0],2-b[1]),txt,font=font,fill=(*color,255));return np.array(im)
    def text(self,f,txt,x,y,size,col=INK,kind='heavy',align='left',maxw=900):
        t=self.text_sprite(txt,size,col,kind);limit=self.p(maxw)
        if t.shape[1]>limit:
            t=cv2.resize(t,(limit,max(1,round(t.shape[0]*limit/t.shape[1]))),interpolation=cv2.INTER_AREA)
        xx=self.p(x)-(t.shape[1]//2 if align=='center' else t.shape[1] if align=='right' else 0);yy=self.p(y)
        self.overlay(f,t,xx,yy)
    @staticmethod
    def overlay(f,t,x,y):
        x1,y1=max(0,x),max(0,y);x2,y2=min(f.shape[1],x+t.shape[1]),min(f.shape[0],y+t.shape[0]);
        if x1>=x2 or y1>=y2:return
        s=t[y1-y:y2-y,x1-x:x2-x]; alpha=s[:,:,3:4].astype(np.float32)/255; dst=f[y1:y2,x1:x2];dst[:]=np.rint(s[:,:,:3][:,:,::-1]*alpha+dst*(1-alpha)).astype(np.uint8)
    def rect(self,f,x,y,w,h,c):
        x1,y1=max(0,self.p(x)),max(0,self.p(y));x2,y2=min(self.w,self.p(x+w)),min(self.h,self.p(y+h));
        if x2>x1 and y2>y1:f[y1:y2,x1:x2]=bgr(c)
    def picture(self,f,im,x,y,w,h,scale=1.,shadow=False):
        # fit without distortion; never stretch controls or synthesize their geometry.
        iw,ih=fit_shape(im,self.p(w*scale),self.p(h*scale)); xx=self.p(x)-iw//2;yy=self.p(y)-ih//2
        if shadow:
            self.rect(f,(xx+self.p(5))/self.s,(yy+self.p(7))/self.s,iw/self.s,ih/self.s,(103,105,93))
        out=cv2.resize(im,(iw,ih),interpolation=cv2.INTER_AREA if iw<im.shape[1] else cv2.INTER_CUBIC)
        x1,y1=max(0,xx),max(0,yy);x2,y2=min(self.w,xx+iw),min(self.h,yy+ih)
        if x1<x2 and y1<y2:f[y1:y2,x1:x2]=out[y1-yy:y2-yy,x1-xx:x2-xx]
    def header(self,f,i,section,col):
        self.text(f,'SKELL AUDIO / PRODUCT STUDIES',36,25,13,col,'mono');self.text(f,f'{i+1:02d}  /  {section}',924,25,13,col,'mono','right');self.rect(f,36,48,888,1,col)
    def footer(self,f,left,right,col):
        self.rect(f,36,491,888,1,col);self.text(f,left,36,503,12,col,'mono');self.text(f,right,924,503,12,col,'mono','right')
    def frame(self,k):
        if not isinstance(k,int) or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];p=(k-a)/max(1,b-a-1);e=ease(p); t=ease(min(1,p*5));name=STORY[i][0];dark=name in ('wake','color','reels','pitch','chain','hero'); bg=INK if dark else BONE;fg=WHITE if dark else INK;f=self.bg[bg].copy()
        if name=='wake':
            self.rect(f,0,0,16+8*e,540,ACID);self.text(f,'WAKE',42,77+14*(1-t),184,WHITE,maxw=880);self.text(f,'THE SIGNAL.',42,253,139,ACID,maxw=878);self.footer(f,'SKELL AUDIO','A STUDY IN SOUND',WHITE)
        elif name=='rack':
            self.header(f,i,'THE RACK',fg);self.text(f,'SKELLIERE',36,65,72,maxw=890);self.picture(f,self.a['approved'],480,310+18*(1-t),820,353,.93+.095*e,True);self.footer(f,'MODULAR EFFECT RACK','01 / THE INSTRUMENT',fg)
        elif name=='architecture':
            self.header(f,i,'MODULAR',fg); self.text(f,'MAKE',36,91,128);self.text(f,'IT YOURS.',36,220,87,maxw=450);self.text(f,'Different effects. One chain.',40,356,19,INK,'medium',maxw=425)
            for j in range(3): self.picture(f,self.panels['dyn',j],540+j*130+26*(1-ease(min(1,p*3+j*.18))),269+22*(1-ease(min(1,p*4+j*.15))),130,399,1.,True)
            self.footer(f,'LEVEL / DYNAMIC EQ / MULTIBAND','02 / ROUTING',fg)
        elif name=='dynamics':
            self.header(f,i,'DYNAMICS',fg);self.picture(f,self.panels['dyn',2],198-26*(1-t),271,260,421,1+.035*e,True);self.picture(f,self.panels['dyn',3],372-13*(1-t),271,260,421,1+.035*e,True);self.text(f,'SHAPE',508,108,94,maxw=416);self.text(f,'THE',508,209,94,maxw=416);self.text(f,'PRESSURE.',508,307,73,maxw=416);self.footer(f,'MULTIBAND / SOOTHER','03 / DYNAMICS',fg)
        elif name=='color':
            self.header(f,i,'COLOR',fg);self.picture(f,self.details['demon'],234-22*(1-t),274,370,414,1+.04*e);self.picture(f,self.panels['color',3],444,274,160,410,1+.03*e);self.text(f,'COLOR',552,126,105,ACID,maxw=365);self.text(f,'OUTSIDE',552,228,78,WHITE,maxw=365);self.text(f,'THE LINES.',552,309,67,WHITE,maxw=365);self.footer(f,'DEMON / MIXHEAD','04 / CHARACTER',fg)
        elif name=='time':
            self.header(f,i,'TIME',fg);self.text(f,'TIME',36,78,188,maxw=453);self.text(f,'IS A TOOL.',42,278,65,maxw=412);self.picture(f,self.panels['delay',0],563+18*(1-t),271,240,419,1+.02*e,True);self.picture(f,self.panels['delay',1],746+28*(1-t),271,240,419,1+.02*e,True);self.footer(f,'SKELLAY / TAPE ECHO','05 / DELAY',fg)
        elif name=='reels':
            self.header(f,i,'TAPE ECHO',fg); self.text(f,'REPEAT.',36,80,96,WHITE,maxw=314);self.text(f,'TAPE',36,231,52,ACID);self.text(f,'ECHO.',36,292,52,ACID)
            # Original Quick4 motion frames are shown in capture order, no fake knob rotation.
            im=self.a['reels'][min(23,int(p*24))]; self.picture(f,im,646+8*(1-t),270,545,404,.91+.12*e);self.text(f,'CAPTURED REEL MOTION',924,476,11,ACID,'mono','right');self.footer(f,'TAPE ECHO / ORIGINAL DISPLAY','06 / MOTION STUDY',fg)
        elif name=='tone':
            self.header(f,i,'TONE',fg);self.picture(f,self.details['tone'],242-30*(1-t),272,376,420,1+.035*e,True);self.text(f,'FIND',477,96,126,maxw=447);self.text(f,'THE',477,223,120,maxw=447);self.text(f,'DETAIL.',477,350,94,maxw=447);self.footer(f,'DYNAMIC EQ','07 / FREQUENCY',fg)
        elif name=='pitch':
            self.header(f,i,'PITCH',fg);self.picture(f,self.details['skull'],703+18*(1-t),271,375,420,.92+.12*e);self.text(f,'IN',36,78,153,ACID);self.text(f,'YOUR',36,225,117,WHITE);self.text(f,'KEY.',36,347,103,WHITE);self.footer(f,'SKELL TUNE','08 / PITCH',fg)
        elif name=='motion':
            self.header(f,i,'MOVEMENT',fg);self.text(f,'MOTION',36,76,136,maxw=515);self.picture(f,self.panels['tune',0],631+20*(1-t),319,205,306,1+.025*e,True);self.picture(f,self.panels['approved',3],794+26*(1-t),319,205,306,1+.025*e,True);self.text(f,'Twin Chorus',40,286,32,INK,'medium');self.text(f,'Jet',40,333,32,INK,'medium');self.footer(f,'CHORUS / FLANGER','09 / MODULATION',fg)
        elif name=='chain':
            self.header(f,i,'YOUR CHAIN',fg);self.text(f,'BUILD YOUR CHAIN.',480,67,69,WHITE,align='center',maxw=888)
            for j,(key,idx) in enumerate((('color',0),('dyn',1),('delay',1),('tune',3))): self.picture(f,self.panels[key,idx],210+j*180,312+35*(1-ease(min(1,p*3+j*.08))),166,330,1.)
            self.footer(f,'FOUR SELECTED EFFECTS','10 / MODULAR',fg)
        elif name=='count':
            self.header(f,i,'38 EFFECTS',fg);self.text(f,'38',36,68,306,INK,maxw=520);self.text(f,'EFFECTS.',512,128,92,INK,maxw=409);self.text(f,'ONE RACK.',512,235,86,INK,maxw=409);self.rect(f,512,346,408,38,ACID);self.text(f,'THE NOBLE ART OF SOUND',522,355,18,INK,'mono',maxw=387);self.footer(f,'SKELLIERE RACK','11 / COLLECTION',fg)
        elif name=='hero':
            self.header(f,i,'SKELLIERE',fg);self.text(f,'SKELLIERE',480,60,78,WHITE,align='center',maxw=890);self.picture(f,self.a['approved'],480,309+8*(1-e),830,355,1+.02*e);self.footer(f,'THE NOBLE ART OF SOUND','SKELL AUDIO',ACID)
        # Thin graphic entry wipe only; no exposure changes on actual UI pixels.
        if i and p<.13:
            self.rect(f,0,0,960*(1-ease(p/.13)),7,ACID)
            # A narrow sliding edge is graphic punctuation, not a relit control.
            self.rect(f,0,49,12*(1-ease(p/.13)),442,ACID)
        return f

def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(path)]))['streams']
def audio_hash(path):
    return hashlib.sha256(subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','adts','-'])).hexdigest()
def export(d,source,target):
    target=Path(target);source=Path(source)
    if target.exists():raise FileExistsError(target)
    src=probe(source);a=next(x for x in src if x['codec_type']=='audio')
    if a['codec_name']!='aac' or abs(float(a['duration'])-30)>0.001:raise ValueError('requires verified 30s AAC soundtrack source')
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        tmp=Path(td)/'out.mp4';cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{d.w}x{d.h}','-r','24','-i','-','-i',str(source),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(tmp)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for k in range(720):p.stdin.write(d.frame(k).tobytes())
            p.stdin.close()
            if p.wait(timeout=60):raise RuntimeError('encode failed')
        finally:
            if p.poll() is None:p.kill();p.wait()
        s=probe(tmp);v=next(x for x in s if x['codec_type']=='video');a=next(x for x in s if x['codec_type']=='audio')
        if int(v['nb_read_frames'])!=720 or (v['width'],v['height'])!=(d.w,d.h) or abs(float(v['duration'])-30)>0.001 or abs(float(a['duration'])-30)>0.001 or audio_hash(tmp)!=audio_hash(source):raise ValueError('export validation failed')
        os.link(tmp,target)
    return target

def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser();p.add_argument('quick4');p.add_argument('catalog');p.add_argument('source');p.add_argument('target');p.add_argument('--preview',action='store_true');p.add_argument('--font-dir',default='/usr/share/fonts/opentype/inter');p.add_argument('--mono',default='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');args=p.parse_args()
    pcm=subprocess.check_output(['ffmpeg','-v','error','-i',args.source,'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-']);ev=transients(np.frombuffer(pcm,dtype='<f4')[:480000]);a=load_assets(args.quick4,args.catalog);d=Editorial(a,ev,960 if args.preview else 1920,540 if args.preview else 1080,args.font_dir,args.mono);print('attacks',len(ev),'clock',d.clock,flush=True);export(d,args.source,args.target)
if __name__=='__main__':main()
