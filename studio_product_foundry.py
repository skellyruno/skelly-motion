"""Foundry: rebuilt product-film grammar for genuine Quick4 assets.
New storyboard and optics; reuse verified media, clock, native mesh and export primitives.
Native relief is editorial geometry, not a live plugin or an audible DSP demonstration.
"""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import math
import subprocess
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_product_assembly import AssemblyDirector, MODULES
from studio_product_signature import SignatureStage, edit_clock, transients
from studio_product_trailer import verified_asset, ease, projection
from studio_product_director import checked_export

# New sequence: identity, tactile detail, native orbit, signal art, motion, clean lockup.
STORY = (('wake',1.05),('orbit',1.60),('type',.72),('meter',1.05),
         ('tone',1.05),('signal',.90),('reels',1.45),('time',1.10),
         ('jet',1.03),('relic',.78),('assemble',1.75),('hero',2.52))
ART = {
    'wake':('motion/module-11-0.png','87198dab5c76d5e9bce69d4d9610af6d62572e29e7512f8c4037325380f74c83'),
    'signal':('motion/module-40-0.png','b33d33a8f6dfba2667feeada143c8c019ca6676ad35b1ec6eef362028d23ea19'),
    'relic':('motion/module-47-0.png','d5d137040a27ccc4f5a41018cc09dfb8a81771bd1252d001dc2db4753bb7f3c7'),
}
IVORY=(239,235,220); GREEN=(163,238,159); MUTED=(134,163,148)


def read_excerpt(source, target, start, duration, ffmpeg='ffmpeg'):
    """Bound the excerpt, preserve pitch/tempo, attenuate true-peak risk before AAC."""
    if not (math.isfinite(start) and start>=0 and math.isfinite(duration) and 6<=duration<=60):
        raise ValueError('invalid excerpt')
    subprocess.run([ffmpeg,'-nostdin','-v','error','-n','-ss',str(start),'-i',str(source),
                    '-map','0:a:0','-t',str(duration),'-af',
                    f'volume=-4dB,afade=t=in:d=0.04,afade=t=out:st={duration-.16}:d=0.16',
                    '-ar','48000','-ac','2','-c:a','pcm_s24le',str(target)],check=True,timeout=45)
    raw=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(target),'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True,timeout=45).stdout
    samples=np.frombuffer(raw,dtype='<f4')
    if abs(len(samples)-round(duration*16000))>1:raise ValueError('incomplete audio coverage')
    return transients(samples)


def crop_camera(source,w,h,center,zoom,angle=0.):
    """Subpixel fill-camera. Camera moves only over genuine source pixels."""
    sh,sw=source.shape[:2];scale=max(w/sw,h/sh)*zoom
    a=cv2.getRotationMatrix2D((center[0]*sw,center[1]*sh),angle,scale)
    a[:,2]+=np.array([w/2-center[0]*sw,h/2-center[1]*sh])
    return cv2.warpAffine(source,a,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(3,5,4))


class FoundryStage(SignatureStage):
    def __init__(self,trailer,regions):
        super().__init__(trailer,regions)
        # Build a separate machined surround for each module. The genuine
        # front-face texture and pointer positions remain untouched.
        self.lights[1].SetIntensity(2.4);self.lights[2].SetIntensity(1.3)
        for j,(group,(w,h)) in enumerate(zip(self.groups,self.sizes)):
            self.add_surround(group,w,h,j)

    def add_surround(self,group,w,h,index):
        vtk=self.vtk;pts=vtk.vtkPoints();cells=vtk.vtkCellArray()
        # Rectangular section with rounded exterior corners and a fine bevel.
        n=32
        for expand,z in ((.0005,.001),(.007,.001),(.014,-.008),(.014,-.085),(.006,-.103)):
            halfw=w/2+expand;halfh=h/2+expand;radius=min(.005+expand*.35,halfw/4,halfh/4)
            for cx,cy,start in ((halfw-radius,halfh-radius,0),(-halfw+radius,halfh-radius,90),(-halfw+radius,-halfh+radius,180),(halfw-radius,-halfh+radius,270)):
                for i in range(8):
                    t=math.radians(start+i*90/7);pts.InsertNextPoint(cx+radius*math.cos(t),cy+radius*math.sin(t),z)
        for j in range(4):
            for i in range(n):
                k=(i+1)%n;cells.InsertNextCell(4)
                for v in (j*n+i,j*n+k,(j+1)*n+k,(j+1)*n+i):cells.InsertCellPoint(v)
        poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells);normal=vtk.vtkPolyDataNormals();normal.SetInputData(poly);normal.ConsistencyOn();normal.SplittingOn();normal.SetFeatureAngle(45);normal.Update()
        finishes=((.42,.34,.24),(.24,.26,.28),(.37,.34,.27),(.31,.27,.23))
        actor=self.actor(normal.GetOutput(),color=finishes[index],metal=.82,rough=.34)
        self.renderer.RemoveActor(actor);group.AddPart(actor)

    def orbit(self,u,contract=False):
        """Distinct entrance and convergence, with camera and independent part motion."""
        if self.closed:raise RuntimeError('module stage closed')
        if not math.isfinite(u) or not 0<=u<=1:raise ValueError('invalid orbit time')
        p=ease(u); spread=(1-p if contract else .35+.65*p); portrait=self.h>self.w
        for j,g in enumerate(self.groups):
            g.VisibilityOn()
            if portrait:
                x=(j%2-.5)*(.35+.07*spread); y=(.5-j//2)*(.87+.06*spread); z=(j%2-.5)*.13*spread
            else:
                x=(j-1.5)*(.29+.09*spread); y=(1.5-j)*.055*spread; z=(j-1.5)*.16*spread
            g.SetPosition(x,y,z);g.SetOrientation(-5*spread,(j-1.5)*16*spread,(j-1.5)*2*spread)
        c=self.camera;dist=3.5;yaw=(.64*(1-p) if contract else -.75+1.35*p);pitch=.12-.23*math.sin(math.pi*p)
        c.SetFocalPoint(0,0,0);c.SetPosition(dist*math.sin(yaw)*math.cos(pitch),dist*math.sin(pitch),dist*math.cos(yaw)*math.cos(pitch))
        c.SetViewUp(0,1,0);c.Roll(3*math.sin(math.pi*p));c.SetWindowCenter(0,-.04)
        vh=(2.18 if portrait else 1.05)*(1+.14*spread);c.SetViewAngle(math.degrees(2*math.atan(vh/(2*dist))));c.SetClippingRange(.04,10.)
        self.lights[0].SetPosition(-2+4*p,1.5,3.1)
        return self.composite(p)


class FoundryDirector(AssemblyDirector):
    def __init__(self,root,w,h,duration=15,fps=24,*,events=(),font_path=None,native=False):
        if duration<6:raise ValueError('foundry requires at least six seconds')
        super().__init__(root,w,h,duration,fps,font_path=font_path,mesh_macros=False)
        self.story=STORY;self.clock=edit_clock(STORY,duration,fps,events);self.edges=[b for _,b in self.clock]
        self.events=tuple(sorted(events));self.event_times=tuple(t for t,_ in self.events)
        self.art={}
        for k,(name,digest) in ART.items():
            with Image.open(verified_asset(Path(root),{'file':name,'sha256':digest})) as im:self.art[k]=np.asarray(im.convert('RGB')).copy()
        self.head_font=font_path or 'NotoSansDisplay-ExtraCondensedBlack.ttf'
        self.small_font='DejaVuSansMono.ttf';self.native=native
        # A bounded native render target avoids the costly software-GL UHD path.
        scale=min(1.,1280/max(w,h));nw=max(128,2*round(w*scale/2));nh=max(128,2*round(h*scale/2))
        self.native_size=(nw,nh)
        if native:
            proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.plate,controls=self.controls,iw=self.iw,ih=self.ih)
            try:self.module_mesh=FoundryStage(proxy,MODULES)
            except BaseException:self.close();raise
        # Reusable fine grain and optical falloff; no stochastic frame history.
        rng=np.random.default_rng(107);self.grain=rng.integers(0,9,(max(16,h//3),max(16,w//3)),dtype=np.uint8)
        x,y=self.smallxy;self.falloff=cv2.resize(np.float32(np.clip(1.1-.75*((x-.5)**2+(y-.48)**2),.55,1)),(w,h))

    def close(self):
        self.letters.cache_clear()
        super().close()

    @lru_cache(maxsize=80)
    def letters(self,text,ht,mw,small=False,outline=False):
        font=None;size=max(9,round(ht*1.5))
        for name in ((self.small_font,'DejaVuSans.ttf') if small else (self.head_font,'DejaVuSansCondensed-Bold.ttf','DejaVuSans-Bold.ttf')):
            try:font=ImageFont.truetype(name,size);break
            except OSError:pass
        if font is None:font=ImageFont.load_default(size=size)
        stroke=max(1,round(size*.009)) if outline else 0
        x0,y0,x1,y1=font.getbbox(text,stroke_width=stroke);im=Image.new('L',(max(1,x1-x0+4),max(1,y1-y0+4)))
        ImageDraw.Draw(im).text((2-x0,2-y0),text,font=font,fill=0 if outline else 255,stroke_width=stroke,stroke_fill=255)
        s=min(ht/im.height,mw/im.width);return np.asarray(im.resize((max(1,round(im.width*s)),max(1,round(im.height*s))),Image.Resampling.LANCZOS))

    def title_at(self,out,text,xy,ht,mw,*,color=IVORY,align='left',small=False,outline=False,opacity=1.):
        if not text:return
        h,w=out.shape[:2];mask=self.letters(text,max(1,round(ht*h)),max(1,round(mw*w)),small,outline);mh,mm=mask.shape
        x=round(w*xy[0]-(mm/2 if align=='center' else mm if align=='right' else 0));y=round(h*xy[1]);x0,y0=max(0,x),max(0,y);x1,y1=min(w,x+mm),min(h,y+mh)
        if x1<=x0 or y1<=y0:return
        a=mask[y0-y:y1-y,x0-x:x1-x].astype(np.float32)[:,:,None]*(opacity/255.)
        dst=out[y0:y1,x0:x1];dst[:]=np.uint8(np.clip(dst*(1-a)+np.asarray(color)*a,0,255))

    def field(self,u,variant=0):
        x,y=self.smallxy; cx=.26+.48*ease(u);wide=np.exp(-((x-cx)**2*6+(y-.42)**2*7));rim=np.exp(-((x-.72)**2*35+(y-.25)**2*12))
        c=np.array([10.,30.,18.] if variant==0 else [30.,19.,10.]);bg=np.uint8(np.clip([2,5,4]+wide[:,:,None]*c+rim[:,:,None]*[7,13,11],0,255));return cv2.resize(bg,(self.w,self.h))

    def pulse(self,t):
        j=bisect_right(self.event_times,t)-1
        if j<0:return 0.
        dt=t-self.events[j][0];return self.events[j][1]*math.exp(-dt/.08) if dt<.3 else 0.

    def label(self,out,index,title,sub,u,side='left'):
        h,w=self.h,self.w;p=ease(min(1,u/.19));portrait=self.portrait;x=.055 if side=='left' or portrait else .945;align='left' if side=='left' or portrait else 'right';y=.77 if portrait else .78
        self.title_at(out,title,(x,y+.025*(1-p)),.115 if not portrait else .095,.88 if portrait else .72,align=align,opacity=p)
        self.title_at(out,sub,(x,.915),.025,.89 if portrait else .65,small=True,color=GREEN,align=align,opacity=p)
        self.title_at(out,f'0{index+1}' if index<9 else str(index+1),(.055,.045),.027,.15,small=True,color=MUTED)

    def shade_bottom(self,out,start=.64):
        h=self.h;v=np.clip((np.arange(h)/h-start)/(1-start),0,1);mask=np.uint8(255*(1-.86*v*v));out[:]=cv2.multiply(out,cv2.cvtColor(np.broadcast_to(mask[:,None],(h,self.w)).copy(),cv2.COLOR_GRAY2RGB),scale=1/255)

    def photo(self,source,u,center=(.5,.5),zoom=1.1,angle=0.):
        return crop_camera(source,self.w,self.h,center,zoom,angle)

    def native_frame(self,mode,u):
        p=ease(u);stage=self.module_mesh
        if stage is None:
            # Intentional CPU preview: same verified surfaces, not pretend native geometry.
            if mode in ('orbit','assemble'):
                from studio_product_assembly import panel_geometry
                out=self.field(u);order=[(*panel_geometry(self.w,self.h,self.aspect,j,u,self.portrait,mode=='assemble'),j) for j in range(4)]
                for q,b,depth,j in sorted(order,key=lambda x:-x[2]):self.slab(out,self.modules[j],q,b)
                return out
            j,focus,_,_= {'meter':(0,(.5,.26),.30,-.45),'tone':(1,(.38,.32),.30,.55),'jet':(3,(.5,.38),.40,-.45)}[mode]
            return self.photo(self.modules[j],u,focus,1.15+.22*p,(-3+6*p))
        if mode in ('orbit','assemble'):im=stage.orbit(u,mode=='assemble')
        else:
            j,focus,view,yaw={'meter':(0,(.5,.26),.30,-.52),'tone':(1,(.38,.33),.32,.55),'jet':(3,(.5,.37),.43,-.50)}[mode]
            anchor=(.5,.43) if self.portrait else (.52,.43);im=stage.render_detail(j,focus,u,anchor,view*(1.20 if self.portrait else 1),yaw)
        return cv2.resize(im,(self.w,self.h),interpolation=cv2.INTER_CUBIC) if im.shape[:2]!=(self.h,self.w) else im.copy()

    def render(self,i):
        if isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or not 0<=i<self.edges[-1]:raise IndexError('frame outside film')
        k=bisect_right(self.edges,i);a,b=self.clock[k];u=(i-a)/max(1,b-a-1);p=ease(u);mode=STORY[k][0];w,h=self.w,self.h;portrait=self.portrait
        if mode=='wake':
            out=self.photo(self.art[mode],u,(.50,.49),1.08+.24*(1-p),-2+2*p);self.shade_bottom(out,.46)
            self.title_at(out,'WOKE UP',(.5,.65),.18,.91,align='center',opacity=ease(min(1,u/.2)))
            self.title_at(out,'AS A SKELLY',(.5,.855),.051,.89,align='center',color=GREEN,small=True)
        elif mode in ('orbit','assemble'):
            out=self.native_frame(mode,u)
            self.title_at(out,'SKELL AUDIO' if mode=='orbit' else 'THE RACK',(.055,.055),.055,.85,color=IVORY)
            self.title_at(out,'01 / MODULAR FORM' if mode=='orbit' else '02 / SIGNAL CHAIN',(.945,.92),.024,.84,small=True,align='right',color=GREEN)
        elif mode=='type':
            out=self.field(u);self.title_at(out,'SOUND',(.5,.16),.34,.93,align='center',outline=True,color=MUTED)
            self.title_at(out,'REBORN',(.5,.48),.32,.93,align='center',color=GREEN,opacity=ease(min(1,u/.28)))
            self.title_at(out,'S K E L L I E R E',(.5,.89),.035,.92,align='center',small=True)
        elif mode in ('meter','tone','jet'):
            out=self.native_frame(mode,u);self.shade_bottom(out,.59)
            title,sub={'meter':('DYNAMICS','OPTO C / LEVEL'), 'tone':('TONE','BELL 73 / EQ'), 'jet':('MOTION','JET / FLANGE')}[mode]
            self.label(out,k,title,sub,u,'right' if mode=='tone' else 'left')
        elif mode in ('signal','relic'):
            # Whole genuine visual-display artwork, framed as a graphic interlude.
            out=self.field(u,mode=='signal');src=self.art[mode];sh,sw=src.shape[:2];scale=min(w*.89/sw,h*.72/sh)*(1+.04*p);dw,dh=round(sw*scale),round(sh*scale);x=(w-dw)//2;y=round(h*.09)+(round(h*.70)-dh)//2
            out[y:y+dh,x:x+dw]=cv2.resize(src,(dw,dh),interpolation=cv2.INTER_CUBIC)
            self.title_at(out,'SIGNAL IN FORM' if mode=='signal' else 'EMERALD RESERVE',(.5,.835),.085,.90,align='center',color=IVORY)
            self.title_at(out,'SKELLIERE / EFFECT ART',(.5,.945),.023,.85,small=True,align='center',color=GREEN)
        elif mode=='reels':
            # 24 unique ordered motion captures; do not loop duplicate terminal states.
            src=self.motion[min(23,int(u*24))];out=self.photo(src,u,(.5,.48),1.01+.18*p,1.8*(1-p));self.shade_bottom(out,.66);self.label(out,k,'TAPE ECHO','ANIMATED CAPTURE',u,'right')
        elif mode=='time':
            j=min(1,int(u*2));src=self.states[j];tile=src[362:499,505:731];out=self.field(u);sh,sw=tile.shape[:2]
            scale=min(w*.90/sw,h*.68/sh)*(1-.035*(1-p));dw,dh=round(sw*scale),round(sh*scale);x=(w-dw)//2;y=round(h*.08)+(round(h*.65)-dh)//2
            out[y:y+dh,x:x+dw]=cv2.resize(tile,(dw,dh),interpolation=cv2.INTER_CUBIC)
            self.title_at(out,self.state_labels[j],(.5,.78),.135,.90,align='center')
            self.title_at(out,'TAPE ECHO / CAPTURED STATE',(.5,.94),.024,.94,align='center',small=True,color=GREEN)
        else:
            out=self.field(u);src=self.rgb;sh,sw=src.shape[:2];aspect=sw/sh
            zoom=min(w*.91/sw,h*(.76 if not portrait else .58)/sh)*sh/min(w/aspect,h)*(1-.055*(1-p));anchor=(.5,.43 if not portrait else .37)
            q=projection([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],w,h,aspect,(.5,.5),zoom,-.12*(1-p),.035*(1-p),0,anchor)
            back=projection([[0,0,.045],[1,0,.045],[1,1,.045],[0,1,.045]],w,h,aspect,(.5,.5),zoom,-.12*(1-p),.035*(1-p),0,anchor)
            self.slab(out,src,q,back)
            self.title_at(out,'SKELLIERE',(.5,.81 if not portrait else .65),.125 if not portrait else .16,.93,align='center')
            self.title_at(out,'THE NOBLE ART OF SOUND',(.5,.95 if not portrait else .855),.024,.92,small=True,align='center',color=GREEN)
        # Cinematic, non-strobing onset response; avoid degrading the approved rack lockup.
        if mode!='hero':
            pulse=self.pulse(i/self.fps);out=cv2.convertScaleAbs(out,alpha=1+.04*pulse)
        # Directional optical iris on chapter cuts. A maximum of three frames,
        # no repeated flashing and no blending of incompatible parameter states.
        if k in (1,3,6,10) and i-a<3:
            progress=(i-a+1)/3.;edge=round(w*progress);width=max(1,round(w*.08));left=max(0,edge-width);right=min(w,edge+width)
            if right>left:
                v=np.linspace(1.,.55,right-left,dtype=np.float32);out[:,left:right]=np.uint8(out[:,left:right]*v[None,:,None])
            if right<w:out[:,right:]=np.uint8(out[:,right:]*.55)
        return np.ascontiguousarray(out)


def main(argv=None):
    import argparse,json,time
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path);p.add_argument('--soundtrack',required=True,type=Path);p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=int,choices=(15,30,60),default=15);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--font');a=p.parse_args(argv)
    w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='foundry-audio-') as td:
        sound=Path(td)/'excerpt.wav';events=read_excerpt(a.soundtrack,sound,a.start,a.duration);director=FoundryDirector(a.capture_dir,w,h,a.duration,24,events=events,font_path=a.font,native=a.native)
        try:
            print(json.dumps({'events':len(events),'clock':director.clock,'native_size':director.native_size if a.native else None}),flush=True)
            checked_export(director,a.output,soundtrack=sound)
        finally:director.close()
    print(json.dumps({'output':str(a.output),'elapsed':round(time.perf_counter()-start,2)}),flush=True)

if __name__=='__main__':main()
