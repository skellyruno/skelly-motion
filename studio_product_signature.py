"""Skelliere signature product cinema. Soundtrack-driven edits; no invented DSP.
Uses reviewed Quick4 surfaces and editorial reconstructed metal geometry.
"""
from bisect import bisect_right
from pathlib import Path
import math
import subprocess
import tempfile
import numpy as np
import cv2
from studio_product_assembly import AssemblyDirector, MODULES
from studio_product_trailer import shot_clock, ease
from studio_product_director import checked_export
from studio_product_module_stage import ModuleStage

STORY = (
    ('reel', 1.3, 'SKELL AUDIO', 'SIGNAL / REBIRTH'),
    ('assembly', 1.8, 'THE ASSEMBLY', 'FOUR SELECTED MODULES'),
    ('type', .85, 'DEATH / REBIRTH', 'SKELLIERE / SIGNAL IN FORM'),
    ('detail', 1.15, 'FEEL', 'OPTO C / DYNAMICS'),
    ('tone', 1.15, 'SCULPT', 'BELL 73 / TONE'),
    ('reel', 1.1, 'ECHO', 'TAPE ECHO / SPACE'),
    ('state', 1.65, 'TIME', ''),
    ('motion', 1.2, 'MOVE', 'JET / MOTION'),
    ('assembly', 1.65, 'YOUR SIGNAL', 'YOUR CHAIN'),
    ('hero', 3.15, 'SKELLIERE', 'THE NOBLE ART OF SOUND'),
)


def transients(samples, rate=16000):
    """Measured multiband positive spectral flux, not an extrapolated beat grid."""
    x=np.asarray(samples,dtype=np.float32)
    if x.ndim!=1 or not np.isfinite(x).all() or len(x)>rate*61 or rate!=16000:
        raise ValueError('invalid soundtrack PCM')
    if len(x)<2048 or np.max(np.abs(x))<1e-4:return []
    n,hop=1024,160
    windows=np.lib.stride_tricks.sliding_window_view(x,n)[::hop]
    spec=np.abs(np.fft.rfft(windows*np.hanning(n),axis=1))
    bands=[]
    for lo,hi in ((40,180),(180,2000),(2000,7600)):
        s=np.log1p(spec[:,round(lo*n/rate):round(hi*n/rate)])
        f=np.maximum(0,np.diff(s,axis=0,prepend=s[:1])).mean(axis=1)
        scale=np.quantile(f,.90)
        bands.append(np.minimum(f/max(scale,1e-7),4) if scale>1e-6 else np.zeros_like(f))
    flux=.48*bands[0]+.32*bands[1]+.20*bands[2]
    threshold=max(.30,float(np.quantile(flux,.75)))
    peaks=[i for i in range(2,len(flux)-2) if flux[i]>=threshold and flux[i]>=max(flux[i-2:i+3])]
    accepted=[]
    for i in sorted(peaks,key=lambda i:(-flux[i],i)):
        t=(i*hop+n/2)/rate
        if all(abs(t-u)>=.12 for u,_ in accepted):accepted.append((t,min(1.,float(flux[i]/3))))
    return sorted(accepted)


def edit_clock(story,duration,fps,events):
    """Global ordered assignment; select strong nearby real onsets, or retain authored cut."""
    base=shot_clock(story,duration,fps);end=base[-1][1]
    events=list(events)
    if len(events)>4096 or any(not (math.isfinite(t) and 0<=t<duration and math.isfinite(s) and 0<=s<=1) for t,s in events):raise ValueError('invalid onset evidence')
    scores={}
    for t,s in events:
        k=round(t*fps);scores[k]=max(s,scores.get(k,0.))
    radius=max(1,round(.27*fps));minimum=max(1,round(.36*fps));paths={0:(0.,[0])}
    for _,nominal in base[:-1]:
        candidates={nominal}|{f for f in scores if abs(f-nominal)<=radius}
        updated={}
        for f in sorted(candidates):
            options=[(cost+abs(f-nominal)/radius*.40-.85*scores.get(f,0),path+[f]) for prev,(cost,path) in paths.items() if f-prev>=minimum and end-f>=minimum]
            if options:updated[f]=min(options,key=lambda x:(x[0],x[1]))
        if not updated:return base
        paths=updated
    path=min(paths.values(),key=lambda x:(x[0],x[1]))[1]+[end]
    return tuple(zip(path[:-1],path[1:]))


def soundtrack_excerpt(source,target,start,duration,ffmpeg='ffmpeg'):
    """Use an explicit owned-source interval, with short fades and conservative headroom."""
    if not math.isfinite(start) or start<0 or not 1<=duration<=60:raise ValueError('invalid excerpt')
    cmd=[ffmpeg,'-nostdin','-v','error','-n','-ss',str(start),'-i',str(source),'-map','0:a:0','-t',str(duration),'-af',f'volume=-2.5dB,afade=t=in:d=0.06,afade=t=out:st={duration-.20}:d=0.20','-ar','48000','-ac','2','-c:a','pcm_s24le',str(target)]
    subprocess.run(cmd,check=True,timeout=30)
    raw=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(target),'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True,timeout=30).stdout
    x=np.frombuffer(raw,dtype='<f4')
    if abs(len(x)-round(duration*16000))>1:raise ValueError('soundtrack excerpt has incomplete coverage')
    return transients(x)


class SignatureStage(ModuleStage):
    def make_knob(self,x,y,r,crop):
        super().make_knob(x,y,r,crop)
        # Add a separate precision-machined grip band, with actual 3D ridges.
        # The top texture and pointer remain the genuine captured state.
        vtk=self.vtk;depth=min(.036,max(.016,r*.47));n=192
        pts=vtk.vtkPoints();cells=vtk.vtkCellArray()
        for z in (depth*.24,depth*.66):
            for i in range(n):
                theta=2*math.pi*i/n;radius=r*(1.045+.025*(i%4 in (1,2)))
                pts.InsertNextPoint(x+radius*math.cos(theta),y+radius*math.sin(theta),z)
        for i in range(n):
            j=(i+1)%n;cells.InsertNextCell(4)
            for v in (i,j,n+j,n+i):cells.InsertCellPoint(v)
        poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells)
        normals=vtk.vtkPolyDataNormals();normals.SetInputData(poly);normals.ConsistencyOn();normals.SplittingOn();normals.SetFeatureAngle(40);normals.Update()
        self.actor(normals.GetOutput(),color=(.29,.30,.29),metal=.84,rough=.30)

    def render_ritual(self,phase):
        if self.closed or not 0<=phase<=1:raise ValueError('invalid ritual phase')
        p=ease(phase);portrait=self.h>self.w
        for j,g in enumerate(self.groups):
            g.VisibilityOn();g.SetPosition((j-1.5)*.32,(1.5-j)*.035,(j-1.5)*.22)
            g.SetOrientation(0,(j-1.5)*12,0)
        c=self.camera;dist=3.3;yaw=.80-.59*p;pitch=-.20+.24*p
        c.SetFocalPoint(0,0,0);c.SetPosition(dist*math.sin(yaw)*math.cos(pitch),dist*math.sin(pitch),dist*math.cos(yaw)*math.cos(pitch))
        c.SetViewUp(0,1,0);c.Roll(-5*(1-p));c.SetWindowCenter(0,-.20 if portrait else -.14)
        vh=(1.55 if portrait else .88)*(1+.15*p)
        c.SetViewAngle(math.degrees(2*math.atan(vh/(2*dist))));c.SetClippingRange(.04,10.)
        self.lights[0].SetPosition(-2.+4*p,1.8,3.);return self.composite(p)


class SignatureDirector(AssemblyDirector):
    def __init__(self,root,w,h,duration=15,fps=24,*,events=(),font_path=None,mesh_macros=False):
        super().__init__(root,w,h,duration,fps,font_path=font_path,mesh_macros=False)
        self.story=STORY;self.clock=edit_clock(STORY,duration,fps,events);self.edges=[b for _,b in self.clock]
        self.events=tuple(events)
        if mesh_macros:
            try:self.module_mesh=SignatureStage(self,MODULES)
            except BaseException:self.close();raise
        # Distinct black/emerald visual identity; controlled lighting rather than a flat green wash.
        x,y=self.smallxy
        field=np.exp(-((x-.51)**2*6+(y-.37)**2*7));rim=np.exp(-((x-.83)**2*35+(y-.41)**2*8))
        bg=np.uint8(np.clip(np.array([3,5,5])+field[:,:,None]*[9,17,15]+rim[:,:,None]*[4,18,9],0,255))
        self.stage_bg=cv2.resize(bg,(w,h))

    def typography(self,out,text,sub,u,layout):
        w,h=self.w,self.h;p=ease(min(1,u/.24));portrait=self.portrait
        if layout=='title':
            # Monumental two-line title with a restrained moving reveal, not repeated product labels.
            lines=text.split(' / ');y=h*.22
            for j,line in enumerate(lines):
                g=self.graphic(line,round(h*.20),round(w*.92),outline=j==0)
                if j==1:g=g.copy();g[:,:,:3]=[185,235,178]
                reveal=ease(min(1,max(0,(u-j*.09)/.26)));g=g.copy();g[:,round(g.shape[1]*reveal):,3]=0
                self.place(out,g,(w-g.shape[1])/2,y,p);y+=g.shape[0]+h*.018
            g=self.graphic(sub,round(h*.027),round(w*.85),small=True);self.place(out,g,(w-g.shape[1])/2,y+h*.055,p)
            return
        # Reserve a distinct emerald index rule and small brand signature outside product text.
        super().typography(out,text,sub,u,layout)
        if layout not in ('hero','assembly') and p>.1:
            x=round(w*(.94 if layout=='right' and not portrait else .055));y=round(h*.058);length=round(w*.09*p)
            a=x-length if layout=='right' and not portrait else x
            cv2.line(out,(a,y),(a+length,y),(105,192,126),max(1,round(h*.002)),cv2.LINE_AA)
        if layout=='hero':
            # Keep the final rack and product lockup legible; no additional sales claims.
            y=round(h*.965);cv2.line(out,(round(w*.43),y),(round(w*.57),y),(105,192,126),max(1,round(h*.0015)),cv2.LINE_AA)

    def render(self,i):
        if not 0<=i<self.edges[-1]:raise IndexError('frame outside film')
        k=bisect_right(self.edges,i);a,b=self.clock[k];u=(i-a)/max(1,b-a-1)
        if k==0 and self.module_mesh is not None:
            out=self.module_mesh.render_ritual(u)
            # Open with the hardware filling the frame, then resolve to the independent rack.
            h,w=self.h,self.w;x,y=self.smallxy
            fade=np.clip((y-.50)/.46,0,1);mask=cv2.resize(np.uint8((1-.85*fade)*255),(w,h))
            out=cv2.multiply(out,cv2.merge((mask,mask,mask)),scale=1/255)
            self.typography(out,'SKELL AUDIO','SIGNAL / REBIRTH',u,'left')
        else:out=super().render(i)
        # Short directional shutter on selected chapter boundaries, no repeated strobe.
        # At most three frames, darkens only a narrow moving region, deterministic seeking.
        if k in (1,3,8) and 0<=i-a<3:
            p=(i-a+1)/3;w,h=self.w,self.h;center=int(w*p);half=max(1,int(w*.13*(1-p)))
            lo,hi=max(0,center-half),min(w,center+half)
            if hi>lo:
                out[:,lo:hi]=np.uint8(out[:,lo:hi].astype(np.float32)*.48)
                cv2.line(out,(lo,0),(lo,h-1),(70,135,91),max(1,w//450),cv2.LINE_AA)
        return out


def main(argv=None):
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path);p.add_argument('--soundtrack',type=Path,required=True);p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=int,choices=(15,30,60),default=15);p.add_argument('--fps',type=int,choices=(24,30,60),default=24);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--mesh-macros',action='store_true');p.add_argument('--font')
    a=p.parse_args(argv);w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    with tempfile.TemporaryDirectory(prefix='skell-score-') as temp:
        score=Path(temp)/'excerpt.wav';events=soundtrack_excerpt(a.soundtrack,score,a.start,a.duration)
        t=SignatureDirector(a.capture_dir,w,h,a.duration,a.fps,events=events,font_path=a.font,mesh_macros=a.mesh_macros)
        try:
            print(json.dumps({'onsets':len(events),'shots':t.clock,'aligned_cuts':sum(any(abs(b/a.fps-x)<=.5/a.fps for x,_ in events) for _,b in t.clock[:-1])}),flush=True)
            checked_export(t,a.output,soundtrack=score)
        finally:t.close()


if __name__=='__main__':main()
