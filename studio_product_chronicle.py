"""Chronicle: 30-second feature-led cinema with calibrated, shallow controls.
Uses genuine capture surfaces; no invented control values or live DSP claims.
"""
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace
import math, subprocess, tempfile
import cv2
import numpy as np
from studio_product_nocturne import NocturneDirector, NocturneStage
from studio_product_foundry import GREEN, MUTED, crop_camera
from studio_product_assembly import MODULES
from studio_product_signature import edit_clock, transients
from studio_product_trailer import ease
from studio_product_director import checked_export

CAPS=((314,433,33),(425,433,33),(314,563,33),(425,563,33),(370,682,24),
      (562,281,36),(562,410,36),(562,539,36),(562,667,36),
      (812,438,33),(922,438,33),(812,597,33),(922,597,33),
      (1061,459,33),(1171,459,33),(1061,631,33),(1171,631,33))
STORY=(('reel_open',1.7),('identity',1.5),('orbit',1.8),('meter',1.8),
       ('threshold',1.6),('attack',1.6),('frequency',1.8),('gain',1.5),
       ('type',1.25),('reels',2.1),('sync',1.6),('slap',1.65),
       ('depth',1.65),('feedback',1.55),('signal',1.05),('assemble',2.1),
       ('hero',3.0),('end',1.6))
DETAIL={
 'meter':(0,(.50,.26),.27,-.45,7,'DYNAMICS','OPTO C'),
 'threshold':(0,(.31,.49),.20,.42,-9,'THRESHOLD','OPTO C / COMPRESSION'),
 'attack':(0,(.52,.69),.31,-.37,4,'ATTACK / RELEASE','OPTO C / TIMING'),
 'frequency':(1,(.31,.263),.24,.50,-9,'FREQUENCY','BELL 73 / EQ'),
 'gain':(1,(.32,.458),.25,-.38,7,'GAIN','BELL 73 / TONE'),
 'depth':(3,(.53,.52),.32,-.48,8,'RATE / DEPTH','JET / FLANGE'),
 'feedback':(3,(.52,.78),.28,.38,-6,'FEEDBACK / MIX','JET / FLANGE'),
}

def calibrated_caps(rgb):
    if rgb.shape!=(842,1260,3) or rgb.dtype!=np.uint8:raise ValueError('reviewed capture required')
    mask=np.zeros(rgb.shape[:2],np.uint8);controls=[]
    for x,y,r in CAPS:
        region=next((p for p in MODULES if p[0]<x<p[2] and p[1]<y<p[3]),None)
        if region is None or not (region[0]<x-r-3<x+r+3<region[2] and region[1]<y-r-3<y+r+9<region[3]):raise ValueError('cap outside module')
        m=np.zeros_like(mask);cv2.ellipse(m,(x,y+3),(r+2,r+6),0,0,360,255,-1)
        if np.any(mask&m):raise ValueError('overlapping caps')
        mask|=m
        crop=rgb[y-r:y+r+1,x-r:x+r+1].copy();a=np.zeros(crop.shape[:2],np.uint8);cv2.circle(a,(r,r),r,255,-1,lineType=cv2.LINE_AA)
        controls.append((x/1260,y/842,r/1260,r,crop,a))
    return cv2.inpaint(rgb,mask,4,cv2.INPAINT_TELEA),controls,mask

class ChronicleStage(NocturneStage):
    def make_knob(self,x,y,r,crop):
        # Remove generic ridges and exaggerated height. Smooth turned-metal profile.
        vtk=self.vtk;n=96;theta=np.arange(n)*2*math.pi/n;depth=r*.22
        segments=[(((1.035,.0008),(1.035,depth*.18)),(.12,.115,.105),.28,.55),
                  (((1.035,depth*.18),(1.008,depth*.50),(1.004,depth*.76)),(.13,.125,.115),.55,.48),
                  (((1.004,depth*.76),(1.002,depth*.91),(1.,depth)),(.31,.285,.25),.65,.46)]
        for rings,color,metal,rough in segments:
            pts=vtk.vtkPoints();polys=vtk.vtkCellArray()
            for scale,z in rings:
                for a in theta:pts.InsertNextPoint(x+r*scale*math.cos(a),y+r*scale*math.sin(a),z)
            for j in range(len(rings)-1):
                for i in range(n):
                    k=(i+1)%n;polys.InsertNextCell(4)
                    for v in (j*n+i,j*n+k,(j+1)*n+k,(j+1)*n+i):polys.InsertCellPoint(v)
            poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(polys)
            normal=vtk.vtkPolyDataNormals();normal.SetInputData(poly);normal.ConsistencyOn();normal.SplittingOff();normal.Update()
            self.actor(normal.GetOutput(),color=color,metal=metal,rough=rough)
        pts=vtk.vtkPoints();uv=vtk.vtkFloatArray();uv.SetNumberOfComponents(2);uv.SetName('UV');pts.InsertNextPoint(x,y,depth+.00008);uv.InsertNextTuple2(.5,.5)
        for a in theta:
            c,s=math.cos(a),math.sin(a);pts.InsertNextPoint(x+r*c,y+r*s,depth+.00008);uv.InsertNextTuple2(.5+.5*c,.5+.5*s)
        cells=vtk.vtkCellArray()
        for i in range(n):
            cells.InsertNextCell(3)
            for v in (0,1+i,1+(i+1)%n):cells.InsertCellPoint(v)
        poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells);poly.GetPointData().SetTCoords(uv)
        normal=vtk.vtkPolyDataNormals();normal.SetInputData(poly);normal.ConsistencyOn();normal.SplittingOff();normal.Update()
        a=self.actor(normal.GetOutput(),self.texture(crop),metal=.1,rough=.45);a.GetProperty().SetInterpolationToPhong();a.GetProperty().LightingOff()
    def reel(self,u):
        if not self.reel_textures:raise ValueError('missing reel textures')
        self.displays[2][0].SetTexture(self.reel_textures[min(23,int(u*24))])
        return self.detail(2,(.50,.27),u,(.50,.44),.53 if self.h>self.w else .245,-.37,3,reset=False)

def opening_audio(source,target,ffmpeg='ffmpeg'):
    raw=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(source),'-map','0:a:0','-t','30','-ac','2','-ar','48000','-f','f32le','-'],capture_output=True,check=True,timeout=45).stdout
    pcm=np.frombuffer(raw,dtype='<f4')
    if len(pcm)!=30*48000*2 or not np.isfinite(pcm).all():raise ValueError('incomplete or invalid soundtrack')
    peak=float(np.max(np.abs(pcm)));gain=min(0.,20*math.log10(.58/max(peak,1e-8)))
    subprocess.run([ffmpeg,'-nostdin','-v','error','-n','-i',str(source),'-map','0:a:0','-t','30','-af',f'volume={gain:.5f}dB,afade=t=in:d=0.025,afade=t=out:st=29.76:d=0.24','-ar','48000','-ac','2','-c:a','pcm_s24le',str(target)],check=True,timeout=45)
    audio=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(target),'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True,timeout=45).stdout
    samples=np.frombuffer(audio,dtype='<f4')
    if len(samples)!=480000:raise ValueError('audio clock mismatch')
    return transients(samples),gain,peak

class ChronicleDirector(NocturneDirector):
    def __init__(self,root,w,h,duration=30,fps=24,*,events=(),font_path=None,native=False):
        if duration!=30:raise ValueError('Chronicle requires 30 seconds')
        super().__init__(root,w,h,duration,fps,events=events,font_path=font_path,native=False)
        self.story=STORY;self.clock=edit_clock(STORY,duration,fps,events);self.edges=[b for _,b in self.clock]
        self.plate,self.controls,self.cap_mask=calibrated_caps(self.rgb)
        scale=min(1.,960/max(w,h));self.native_size=(max(128,2*round(w*scale/2)),max(128,2*round(h*scale/2)))
        if native:
            nw,nh=self.native_size;proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.plate,controls=self.controls,iw=self.iw,ih=self.ih)
            try:self.module_mesh=ChronicleStage(proxy,MODULES);self.module_mesh.setup_reels(self.motion)
            except BaseException:self.close();raise
    def upscale(self,im):
        return cv2.resize(im,(self.w,self.h),interpolation=cv2.INTER_CUBIC) if im.shape[:2]!=(self.h,self.w) else im.copy()
    def control(self,mode,u):
        j,focus,view,yaw,roll,title,sub=DETAIL[mode]
        # Phone layout explicitly fits paired knobs/readouts. Landscape takes a
        # separate copy lane; the native camera never has to fit text and hardware.
        if self.portrait:
            anchor=(.5,.40);view=max(.48,view*1.55)
            if mode in ('frequency','gain'):focus=(.48,focus[1]);view=.49
        else:anchor=(.52,.43)
        if self.module_mesh is not None:hw=self.upscale(self.module_mesh.detail(j,focus,u,anchor,view,yaw,roll))
        else:hw=crop_camera(self.modules[j],self.w,self.h,focus,1.02+.12*ease(u),roll*.35)
        w,h=self.w,self.h;p=ease(min(1,u/.19))
        if self.portrait:
            out=hw;self.shade_bottom(out,.61)
            self.title_at(out,title,(.055,.81),.09,.90,opacity=p)
            self.title_at(out,sub,(.055,.942),.021,.90,small=True,color=GREEN)
        elif mode in ('meter','frequency','depth','threshold'):
            # Protected typography lane with a gradual optical edge, not a text
            # overlay over the knob. Scale the footage in its own independent grid.
            out=self.field(u);rw=round(w*.71);rh=round(h*.91);x=w-rw;y=(h-rh)//2
            # Fit a centered crop, never stretch a circular dial into an ellipse.
            cw=min(hw.shape[1],round(hw.shape[0]*rw/rh));ch=min(hw.shape[0],round(hw.shape[1]*rh/rw))
            cx=(hw.shape[1]-cw)//2;cy=(hw.shape[0]-ch)//2
            tile=cv2.resize(hw[cy:cy+ch,cx:cx+cw],(rw,rh),interpolation=cv2.INTER_AREA)
            fade=np.clip(np.arange(rw)/max(1,rw*.09),0,1).astype(np.float32)[None,:,None]
            dst=out[y:y+rh,x:];dst[:]=np.uint8(dst*(1-fade)+tile*fade)
            self.title_at(out,title,(.045,.46),.16,.28,opacity=p)
            self.title_at(out,sub,(.045,.66),.025,.27,small=True,color=GREEN)
            cv2.line(out,(round(w*.045),round(h*.41)),(round(w*(.045+.11*p)),round(h*.41)),GREEN,max(1,h//550),cv2.LINE_AA)
        else:
            out=hw;self.shade_bottom(out,.68)
            self.title_at(out,title,(.055,.81),.105,.89,opacity=p)
            self.title_at(out,sub,(.055,.942),.021,.90,small=True,color=GREEN)
        return out
    def timing(self,index,u):
        src=self.states[index];tile=src[362:499,505:731];out=self.field(u);w,h=self.w,self.h;sh,sw=tile.shape[:2];s=min(w*.88/sw,h*.62/sh)*(.97+.03*ease(u));dw,dh=round(sw*s),round(sh*s)
        x=(w-dw)//2;y=round(h*.41-dh/2);out[y:y+dh,x:x+dw]=cv2.resize(tile,(dw,dh),interpolation=cv2.INTER_CUBIC)
        self.title_at(out,'TEMPO SYNC' if index==0 else 'SLAPBACK',(.5,.765),.11,.91,align='center');self.title_at(out,self.state_labels[index],(.5,.905),.036,.9,align='center',small=True,color=GREEN);return out
    def render(self,i):
        if isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or not 0<=i<self.edges[-1]:raise IndexError('frame outside film')
        k=bisect_right(self.edges,i);a,b=self.clock[k];u=(i-a)/max(1,b-a-1);p=ease(u);mode=self.story[k][0];w,h=self.w,self.h
        if mode in DETAIL:return self.control(mode,u)
        if mode in ('reel_open','reels'):
            out=self.upscale(self.module_mesh.reel(u)) if self.module_mesh is not None else self.photo(self.motion[min(23,int(u*24))],u,(.5,.5),1.0+.12*p)
            self.shade_bottom(out,.58);self.title_at(out,'SKELL AUDIO' if mode=='reel_open' else 'TAPE ECHO',(.5,.79),.105,.92,align='center',opacity=ease(min(1,u/.20)));self.title_at(out,'THE NOBLE ART OF SOUND' if mode=='reel_open' else 'SPACE / TIME',(.5,.925),.022,.93,align='center',small=True,color=GREEN)
        elif mode=='identity':
            out=np.uint8(self.photo(self.art['wake'],u,(.50,.48),1.12+.10*p,-1.2*(1-p))*.46);self.title_at(out,'WOKE UP',(.5,.30),.20,.91,align='center',opacity=ease(min(1,u/.16)));self.title_at(out,'AS A SKELLY',(.5,.60),.065,.9,align='center',color=GREEN)
        elif mode in ('orbit','assemble'):
            out=self.native_frame(mode,u);self.title_at(out,'SKELLIERE',(.055,.055),.045,.85);self.title_at(out,'MODULAR EFFECTS RACK',(.945,.944),.022,.89,align='right',small=True,color=GREEN)
        elif mode=='type':
            out=self.field(u);self.title_at(out,'SHAPE',(.5,.14),.28,.91,align='center',outline=True,color=MUTED);self.title_at(out,'YOUR SOUND',(.5,.48),.28,.94,align='center',opacity=ease(min(1,u/.18)))
        elif mode in ('sync','slap'):out=self.timing(int(mode=='slap'),u)
        elif mode=='signal':
            out=np.uint8(self.photo(self.art['signal'],u,(.50,.50),1.06+.17*p)*.39);self.title_at(out,'SIGNAL',(.5,.33),.25,.92,align='center');self.title_at(out,'IN MOTION',(.5,.66),.09,.91,align='center',color=GREEN)
        elif mode=='hero':out=self.hero(u)
        else:
            out=self.field(u);self.title_at(out,'SKELLIERE',(.5,.31),.25,.92,align='center');self.title_at(out,'THE NOBLE ART OF SOUND',(.5,.68),.036,.94,align='center',small=True,color=GREEN)
            length=round(w*.36*p);cv2.line(out,((w-length)//2,round(h*.78)),((w+length)//2,round(h*.78)),GREEN,max(1,h//450),cv2.LINE_AA)
        if mode in ('orbit','type','assemble') and i-a<3:out=np.uint8(out*(.82+.18*(i-a+1)/3))
        return np.ascontiguousarray(out)

def main(argv=None):
    import argparse,json,time
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('captures',type=Path);p.add_argument('output',type=Path);p.add_argument('--soundtrack',type=Path,required=True);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--font');a=p.parse_args(argv)
    w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='chronicle-') as td:
        audio=Path(td)/'opening.wav';events,gain,peak=opening_audio(a.soundtrack,audio);d=ChronicleDirector(a.captures,w,h,events=events,font_path=a.font,native=a.native)
        try:
            print(json.dumps({'events':len(events),'gain_db':gain,'input_peak':peak,'clock':d.clock,'native_size':d.native_size if a.native else None}),flush=True);checked_export(d,a.output,soundtrack=audio)
        finally:d.close()
    print(json.dumps({'output':str(a.output),'elapsed':round(time.perf_counter()-t,2)}),flush=True)

if __name__=='__main__':main()
