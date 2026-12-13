"""Product Studio R4: capture-bound editorial direction and cinematic optics.
CPU preview backend. Capture textures are real; surface relief/light are editorial.
"""
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import math
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_product_trailer import (Trailer, RACK_CAPTURE_HASHES, RACK_RELIEF,
    verified_asset, projection, write_video, shot_clock, ease, load_profile)

# mode, weight, focus, zoom, yaw, headline, secondary. Original copy, not reference copy.
SHOTS=(
 ('intro',1.0,(.5,.5),1.4,-.35,'SKELL AUDIO','THE NOBLE ART OF SOUND'),
 ('type',1.0,(.5,.5),1.,0.,'SHAPE|YOUR SOUND','SKELLIERE / RACK'),
 ('reels',2.0,(.5,.5),1.1,.40,'TAPE|ECHO','01 / SPACE'),
 ('knobs',1.5,(.449,.52),4.4,-.40,'TIME','02 / CONTROL'),
 ('macro',1.5,(.30,.34),3.8,.40,'DYNAMICS','03 / OPTO C'),
 ('type',.5,(.5,.5),1.,0.,'SCULPT',''),
 ('macro',1.5,(.447,.34),4.1,-.40,'TONE','04 / BELL 73'),
 ('macro',1.5,(.88,.45),3.7,.32,'MOTION','05 / JET'),
 ('type',1.5,(.5,.5),1.,0.,'MAKE IT|YOURS','THE NOBLE ART OF SOUND'),
 ('hero',3.,(.5,.5),.76,-.26,'SKELLIERE','RACK / SKELL AUDIO'),
)


def beat_clock(shots, duration, fps, beats=()):
    """Snap internal cuts to nearby verified beats, preserving ordered positive intervals."""
    clock=shot_clock(shots,duration,fps);n=clock[-1][1]
    if len(beats)>4096 or any(isinstance(b,bool) or not isinstance(b,(int,float)) or not math.isfinite(b) or not 0<=b<duration for b in beats) or any(a>=b for a,b in zip(beats,beats[1:])):
        raise ValueError('invalid beat track')
    candidates=sorted({round(b*fps) for b in beats});edges=[0]
    for i,(_,end) in enumerate(clock[:-1]):
        lo=edges[-1]+max(1,round(fps*.24));hi=clock[i+1][1]-max(1,round(fps*.24))
        options=[v for v in candidates if lo<=v<=hi and abs(v-end)<=round(fps*.20)]
        edges.append(min(options,key=lambda v:(abs(v-end),v)) if options else end)
    edges.append(n)
    if any(a>=b for a,b in zip(edges,edges[1:])):return clock
    return tuple(zip(edges[:-1],edges[1:]))


def signed_light(shape, center, cool=False):
    """Bounded screen-space light field, calculated at reduced resolution and cached."""
    h,w=shape;y,x=np.mgrid[:h,:w].astype(np.float32);x/=max(w-1,1);y/=max(h-1,1)
    key=np.exp(-((x-center[0])**2*6+(y-center[1])**2*8))
    rim=np.exp(-((x-(1-center[0]))**2*22+(y-.15)**2*8))
    tint=np.array([.96,1.05,1.17] if cool else [1.16,1.035,.90],np.float32)
    light=(.36+.88*key)[:,:,None]*tint+rim[:,:,None]*[.11,.15,.15]
    return np.clip(light,0,1.45)


class Director(Trailer):
    def __init__(self, capture,w,h,duration=15,fps=24,*,beats=(),shots=SHOTS,mesh_macros=False,**kwargs):
        # R3 validates captures, relief, dimensions, and source texture loading.
        super().__init__(capture,w,h,duration,fps,shots=[('macro' if s[0]=='type' else s[0],*s[1:]) for s in shots],**kwargs)
        if any(len(s[5].split('|'))>2 or not all(s[5].split('|')) for s in shots):raise ValueError('one or two nonempty headline lines required')
        self.shots=tuple(shots); self.clock=beat_clock(shots,duration,fps,beats);self.edges=[b for _,b in self.clock];self.beats=tuple(beats)
        self.portrait=h>w;self._graphics=OrderedDict();self._lights=OrderedDict()
        yy,xx=np.mgrid[:max(16,h//8),:max(16,w//8)].astype(np.float32);xx/=xx.shape[1]-1;yy/=yy.shape[0]-1
        self.smallxy=(xx,yy)
        self._plate_rgba=[np.dstack((crop,alpha)) for _,_,_,_,crop,alpha in self.controls]
        self.mesh=None
        if mesh_macros:
            from studio_product_mesh import MeshStage
            self.mesh=MeshStage(self)

    def close(self):
        if self.mesh is not None:self.mesh.close()

    def graphic(self,text,height,maxw,outline=False,small=False):
        key=(text,height,maxw,outline,small)
        if key in self._graphics:
            self._graphics.move_to_end(key);return self._graphics[key]
        if not text:return np.zeros((1,1,4),np.uint8)
        size=max(10,int(height*1.42));paths=[self.font_path,'DejaVuSansCondensed-Bold.ttf','DejaVuSans-Bold.ttf']
        font=None
        for path in paths:
            if path:
                try:font=ImageFont.truetype(path,size);break
                except OSError:pass
        if font is None:font=ImageFont.load_default(size=size)
        box=font.getbbox(text,stroke_width=2 if outline else 0);tw,th=box[2]-box[0],box[3]-box[1]
        im=Image.new('RGBA',(max(1,tw+8),max(1,th+8)));d=ImageDraw.Draw(im)
        d.text((4-box[0],4-box[1]),text,font=font,fill=(0,0,0,0) if outline else ((177,210,189,255) if small else (249,247,239,255)),stroke_width=2 if outline else 0,stroke_fill=(112,152,135,185))
        scale=min(height/im.height,maxw/im.width);im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
        a=np.asarray(im).copy();self._graphics[key]=a
        if len(self._graphics)>100:self._graphics.popitem(last=False)
        return a

    def light(self,k,phase,hero=False):
        # Quantized light cache: avoids full-frame floating point math per frame.
        step=round(phase*16);key=(k,step,hero)
        if key not in self._lights:
            x,y=self.smallxy;shape=x.shape;cx=.60+.15*(step/16);cy=.24+.12*math.sin(step/16*math.pi)
            v=signed_light(shape,(cx,cy),k%3==0)
            if hero:v=.78+.22*np.minimum(v,1.0)
            else:
                lane=np.clip((y-.51)/.35,0,1) if self.portrait else np.clip((.63-x)/.50,0,1)
                v*=1-.85*lane[:,:,None]
            vign=np.clip(1.08-((x-.5)**2+(y-.48)**2)*1.05,.55,1)
            # CV multiply uses 128 as unity, preserving highlight headroom.
            self._lights[key]=np.uint8(np.clip(v*vign[:,:,None]*128,0,255))
        self._lights.move_to_end(key)
        if len(self._lights)>48:self._lights.popitem(last=False)
        return cv2.resize(self._lights[key],(self.w,self.h),interpolation=cv2.INTER_LINEAR)

    def geometry(self,out,project,phase=0.,hero=False):
        """Project individually beveled knob meshes with directional side normals."""
        for (x,y,r,rr,crop,alpha),rgba in zip(self.controls,self._plate_rgba):
            ry=r*self.aspect;depth=.029 if not hero else .017
            q=project([[x-r,y-ry,-depth],[x+r,y-ry,-depth],[x+r,y+ry,-depth],[x-r,y+ry,-depth]])
            lo=np.maximum(np.floor(q.min(0)).astype(int)-2,0);hi=np.minimum(np.ceil(q.max(0)).astype(int)+3,[self.w,self.h]);rw,rh=hi-lo
            if rw<=0 or rh<=0:continue
            theta=np.linspace(0,2*np.pi,33);ct,st=np.cos(theta),np.sin(theta)
            rings=[project(np.column_stack((x+r*s*ct,y+ry*s*st,np.full_like(ct,z)))) for s,z in ((1.07,0),(1.04,-depth*.66),(1.,-depth))]
            # Separate 3D side faces and bevels; actual knob-face pixels retain markings.
            for j in range(2):
                for i in range(32):
                    a=(theta[i]+theta[i+1])*.5;light_angle=1.0+.48*phase;diff=max(0,math.cos(a+light_angle));spec=max(0,math.cos(a+light_angle+.22))**14
                    c=round(20+44*diff+58*spec+(18 if j else 0));col=(min(255,c+8),c,max(0,c-8))
                    cv2.fillConvexPoly(out,np.int32([rings[j][i],rings[j][i+1],rings[j+1][i+1],rings[j+1][i]]),col,cv2.LINE_AA)
            m=cv2.getPerspectiveTransform(np.float32([[0,0],[2*rr,0],[2*rr,2*rr],[0,2*rr]]),q-lo.astype(np.float32))
            tile=cv2.warpPerspective(rgba,m,(int(rw),int(rh)),flags=cv2.INTER_LINEAR);self.place(out,tile,*lo)

    def render(self,frame_index):
        if not 0<=frame_index<self.edges[-1]:raise IndexError('frame outside trailer')
        k=bisect_right(self.edges,frame_index);a,b=self.clock[k];u=(frame_index-a)/max(1,b-a-1);p=ease(u)
        mode,_,focus,zoom,yaw,title,sub=self.shots[k];w,h=self.w,self.h;hero=mode=='hero';typ=mode=='type';intro=mode=='intro'
        out=self.bg.copy();aspect=self.aspect
        if typ:
            # Pure editorial punctuation, not a fake plugin scene.
            out=cv2.multiply(out,np.full_like(out,95),scale=1/255)
        elif mode in ('intro','reels') and self.motion:
            # Actual ordered reel pixels, framed as full-width macro instead of a floating thumbnail.
            src=self.motion[min(len(self.motion)-1,int(u*len(self.motion)))];sh,sw=src.shape[:2];aspect=sw/sh
            anchor=(.50,.38) if self.portrait else ((.50,.48) if intro else (.77,.45))
            z=(1.52 if intro else 1.28)*(1.08-.16*p)*(1.30 if self.portrait else 1.)
            q=projection([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],w,h,aspect,(.5,.5),z,yaw*(1-.65*p),.10*(1-p),.05*(1-p),anchor)
            H=cv2.getPerspectiveTransform(np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]]),q)
            cv2.warpPerspective(src,H,(w,h),dst=out,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        else:
            anchor=(.50,.43 if self.portrait else .405) if hero else ((.51,.34) if self.portrait else (.73,.40))
            z=zoom*(.78+.22*p) if hero else zoom*(1.11-.17*p)
            if self.portrait:z*=1.25 if hero else 1.40
            angle=yaw*(1-p) if hero else yaw*(1-.55*p)
            def project(pts):return projection(pts,w,h,self.aspect,focus,z,angle,.17*(1-p),-.045*(1-p),anchor)
            corners=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]]);q=project(corners);back=project(corners+[0,0,.075])
            if hero:
                for i,col in enumerate(((70,72,62),(33,37,33),(18,22,18),(48,54,47))):
                    j=(i+1)%4;cv2.fillConvexPoly(out,np.int32([q[i],q[j],back[j],back[i]]),col,cv2.LINE_AA)
            state=mode=='knobs' and bool(self.states)
            src=self.states[min(len(self.states)-1,int(u*len(self.states)))] if state else (self.rgb if hero else self.plate)
            if state and self.state_labels:sub=self.state_labels[min(len(self.states)-1,int(u*len(self.states)))]
            if state:
                x0,y0,x1,y1=(round(v*d) for v,d in zip(self.state_roi,(self.iw,self.ih,self.iw,self.ih)))
                if x1-x0<2 or y1-y0<2:raise ValueError('state ROI too small')
                src=src[y0:y1,x0:x1];sh,sw=src.shape[:2]
                state_quad=project([[x0/self.iw,y0/self.ih,0],[x1/self.iw,y0/self.ih,0],[x1/self.iw,y1/self.ih,0],[x0/self.iw,y1/self.ih,0]])
                H=cv2.getPerspectiveTransform(np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]]),state_quad)
            else:H=cv2.getPerspectiveTransform(self.src_quad,q)
            if self.mesh is not None and mode=='macro':
                out=self.mesh.render(focus,z,angle,.17*(1-p),-.045*(1-p),anchor,p)
            else:
                cv2.warpPerspective(src,H,(w,h),dst=out,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
                if not state and not hero:self.geometry(out,project,p)
        if not typ:
            out=cv2.multiply(out,self.light(k,p,hero),scale=1/128)
            if intro:out=cv2.multiply(out,np.full_like(out,155),scale=1/255)
        # Optical focus: soft background only, no fabricated control movement.
        if not typ and not hero and not self.portrait:
            # Downsampled blur composited into the far-left type lane.
            end=round(w*.38);roi=out[:,:end]; x,y=self.smallxy
            mask=cv2.resize(np.uint8(np.clip((.38-x)/.38,0,1)*115),(w,h))[:,:end]
            blur=cv2.resize(cv2.GaussianBlur(cv2.resize(roi,(max(1,end//4),max(1,h//4))), (5,5),0),(end,h))
            m=cv2.merge((mask,mask,mask));roi[:]=cv2.add(cv2.multiply(roi,255-m,scale=1/255),cv2.multiply(blur,m,scale=1/255))
        # Each shot has a distinct, deliberately composed typography lane.
        entrance=ease(u/.18);opacity=max(.0,entrance);slide=(1-entrance)*h*.06
        lines=title.split('|');center=typ or intro or hero or self.portrait
        ht=round(h*(.18 if typ else .125 if intro else .102 if hero else .115 if self.portrait else .16))
        mw=round(w*(.88 if center else .40));gap=round(ht*.05)
        y0=round(h*(.35 if typ else .43 if intro else (.66 if self.portrait else .82) if hero else .66 if self.portrait else .43))
        if self.portrait and len(lines)>1 and not typ:y0=round(h*.61)
        if typ:
            # Offset outline echoes behind the solid headline, using original copy only.
            ghost=self.graphic(lines[-1],ht,mw,True)
            for off in (-1,1):self.place(out,ghost,(w-ghost.shape[1])/2,y0+off*ht*.92,.52*opacity)
        baseline=y0
        for i,line in enumerate(lines):
            graphic=self.graphic(line,ht,mw);x=(w-graphic.shape[1])/2 if center else w*.055
            self.place(out,graphic,x,baseline+slide,opacity);baseline+=graphic.shape[0]+gap
        if sub:
            graphic=self.graphic(sub,round(h*.034),round(w*.85 if center else w*.40),small=True)
            y=min(h-graphic.shape[0]-round(h*.035),baseline+h*.028)
            self.place(out,graphic,(w-graphic.shape[1])/2 if center else w*.06,y,opacity)
        if not center:
            y=round(y0-h*.035);cv2.line(out,(round(w*.06),y),(round(w*(.06+.105*entrance)),y),(165,222,180),max(1,round(h*.003)),cv2.LINE_AA)
        # Authored progress ticks, not fake parameter meters.
        if not typ and not intro and not hero:
            x0=round(w*.06);y=round(h*.92);length=round(w*.14);cv2.line(out,(x0,y),(x0+length,y),(55,75,65),1,cv2.LINE_AA);cv2.line(out,(x0,y),(x0+round(length*p),y),(159,206,173),max(1,round(h*.002)),cv2.LINE_AA)
        return out


def rack_director(root,w,h,duration=15,fps=24,*,beats=(),font_path=None,mesh_macros=False):
    root=Path(root)
    for name,digest in RACK_CAPTURE_HASHES.items():verified_asset(root,{'file':name,'sha256':digest})
    return Director(root/'approved_studio.png',w,h,duration,fps,beats=beats,font_path=font_path,relief=RACK_RELIEF,motion=[root/f'motion/tape-motion-{i}.png' for i in range(28)],states=[root/'echo_sync_readout.png',root/'echo_slapback_readout.png'],state_labels=('1/8 D','120 ms'),mesh_macros=mesh_macros)


def soundtrack_beats(path,duration,ffmpeg='ffmpeg'):
    """Use the existing beat analyzer, but never extrapolate over padded or silent audio."""
    import subprocess
    from array import array
    import studio_beat
    if not 1<=duration<=60:raise ValueError('invalid duration')
    raw=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(path),'-map','0:a:0','-t',str(duration),'-ac','1','-ar',str(studio_beat.RATE),'-f','f32le','-'],capture_output=True,check=True,timeout=30).stdout
    values=np.frombuffer(raw,dtype='<f4')
    if len(values)>math.ceil(duration*studio_beat.RATE)+1024 or not np.isfinite(values).all():raise ValueError('invalid soundtrack samples')
    coverage=min(duration,len(values)/studio_beat.RATE)
    if coverage<4:return [],{'bpm':0.,'confidence':0.,'coverage':coverage}
    analysis=studio_beat.analyze(array('f',values),coverage)
    beats=[b for b in analysis['beats'] if 0<=b<coverage] if analysis['confidence']>=studio_beat.LOW_CONFIDENCE else []
    return beats,{'bpm':analysis['bpm'],'confidence':analysis['confidence'],'coverage':coverage}


def checked_export(trailer,target,*,soundtrack=None,ffmpeg='ffmpeg',ffprobe='ffprobe'):
    """Encode privately, decode/count and verify clocks before non-replacing publication."""
    import subprocess,tempfile,os
    from fractions import Fraction
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix='.product-',dir=target.parent) as temp:
        path=Path(temp)/'candidate.mp4';write_video(trailer,path,ffmpeg=ffmpeg,soundtrack=soundtrack)
        result=subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-of','json',str(path)],capture_output=True,check=True,timeout=180)
        if result.stderr:raise RuntimeError('product decode reported errors')
        streams=json.loads(result.stdout)['streams'];video=[s for s in streams if s['codec_type']=='video'];audio=[s for s in streams if s['codec_type']=='audio']
        n=trailer.edges[-1];duration=n/trailer.fps
        if len(video)!=1 or len(audio)!=int(soundtrack is not None):raise RuntimeError('unexpected product streams')
        v=video[0]
        if (v['width'],v['height'])!=(trailer.w,trailer.h) or int(v['nb_read_frames'])!=n or Fraction(v['avg_frame_rate'])!=trailer.fps or abs(float(v['duration'])-duration)>1e-4:raise RuntimeError('product video clock mismatch')
        if audio and abs(float(audio[0]['duration'])-duration)>1/trailer.fps:raise RuntimeError('product audio clock mismatch')
        os.link(path,target)
    return target


def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--duration',type=int,choices=(15,30,60),default=15);p.add_argument('--fps',type=int,choices=(24,30,60),default=24);p.add_argument('--preview',action='store_true');p.add_argument('--soundtrack',type=Path);p.add_argument('--beats',type=Path);p.add_argument('--font');p.add_argument('--profile',type=Path);p.add_argument('--mesh-macros',action='store_true')
    a=p.parse_args(argv);w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.beats:
        if a.beats.stat().st_size>128_000:raise ValueError('beat file exceeds budget')
        beats=json.loads(a.beats.read_text())
    elif a.soundtrack:
        beats,evidence=soundtrack_beats(a.soundtrack,a.duration);print(json.dumps({'soundtrack_analysis':evidence,'admitted_beats':len(beats)}))
    else:beats=[]
    if not isinstance(beats,list):raise ValueError('beat file must be a JSON list')
    if a.profile:
        capture,options=load_profile(a.capture_dir,a.profile);t=Director(capture,w,h,a.duration,a.fps,beats=beats,font_path=a.font,mesh_macros=a.mesh_macros,**options)
    else:t=rack_director(a.capture_dir,w,h,a.duration,a.fps,beats=beats,font_path=a.font,mesh_macros=a.mesh_macros)
    try:
        print(json.dumps({'shots':t.clock,'frames':t.edges[-1],'fps':t.fps,'canvas':[w,h]}));checked_export(t,a.output,soundtrack=a.soundtrack)
        if t.mesh is not None:print(json.dumps(t.mesh.capabilities()))
    finally:t.close()


if __name__=='__main__':main()
