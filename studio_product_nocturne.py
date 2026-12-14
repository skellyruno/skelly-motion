"""Nocturne product film: depth-aware native optics and a capture-bound editorial rebuild.
Hardware is reconstructed for advertising; the faceplates and control values are real Quick4 pixels.
No simulated DSP or invented parameter movement. Previous directors are unchanged.
"""
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace
import math
import tempfile
import time
import cv2
import numpy as np
from studio_product_foundry import FoundryDirector, FoundryStage, read_excerpt, crop_camera, IVORY, GREEN, MUTED
from studio_product_assembly import MODULES
from studio_product_signature import edit_clock
from studio_product_trailer import ease
from studio_product_director import checked_export

# Opening, tactile macro montage, real motion, assembly, complete actual interface.
STORY=(('wake',1.35),('orbit',1.65),('meter',1.35),('tone',1.15),
       ('type',.85),('reels',1.75),('time',1.35),('jet',1.15),
       ('assemble',1.75),('hero',2.65))


def linear_depth(z,near,far):
    """OpenGL normalized depth -> positive camera-space distance (perspective)."""
    if not 0<near<far or not np.isfinite(z).all() or np.any(z<0) or np.any(z>1):
        raise ValueError('invalid depth buffer or clipping planes')
    return near*far/(far-(far-near)*z)


def optical_focus(rgb,alpha,z,near,far,focal,aperture=.10):
    """Bounded depth-aware focus. Defocus premultiplied edges, never blur UI text added later.
    This is a screen-space lens approximation, not ray-traced bokeh.
    """
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.shape[:2]!=alpha.shape or alpha.shape!=z.shape:
        raise ValueError('depth and color dimensions differ')
    if not math.isfinite(focal) or focal<=0 or not 0<aperture<=1:
        raise ValueError('invalid focal parameters')
    depth=linear_depth(z,near,far);valid=(z<.99999)&(alpha>0)
    # Keep a generous in-focus band around the marked control. Restrict optical spread.
    radius=np.clip((np.abs(depth-focal)-aperture)/(aperture*3),0,1)
    radius=np.where(valid,radius,0).astype(np.float32)
    sigma=max(.7,min(4.0,rgb.shape[0]*.004))
    # Alpha-normalized defocus avoids dark halos along the silhouette.
    aa=alpha.astype(np.float32)/255
    smooth_a=cv2.GaussianBlur(aa,(0,0),sigma)
    smooth_rgb=cv2.GaussianBlur(rgb.astype(np.float32),(0,0),sigma)
    normalized=smooth_rgb/np.maximum(smooth_a[:,:,None],1e-4)*aa[:,:,None]
    out=rgb.astype(np.float32)*(1-radius[:,:,None])+normalized*radius[:,:,None]
    return np.uint8(np.clip(out,0,255))


class NocturneStage(FoundryStage):
    def __init__(self,trailer,regions):
        super().__init__(trailer,regions)
        self.depth_capture=self.vtk.vtkWindowToImageFilter();self.depth_capture.SetInput(self.window)
        self.depth_capture.SetInputBufferTypeToZBuffer();self.depth_capture.ReadFrontBufferOff();self.depth_capture.ShouldRerenderOff()
        self.lens=None
        self.displays={}
        # Exact capture-relative regions of the three visible meter/display assemblies.
        for j,rect in ((0,(18,108,233,252)),(2,(15,108,230,252)),(3,(14,108,230,263))):
            self.add_display(trailer,regions,j,rect)
        self.reel_textures=[]
        # Narrower, neutral highlights on the reconstructed metal only. Keep genuine
        # faceplate/pointer textures unlit; do not double-light baked capture artwork.
        for group in self.groups:
            parts=group.GetParts();parts.InitTraversal()
            while True:
                part=parts.GetNextProp3D()
                if part is None:break
                prop=part.GetProperty()
                if prop.GetLighting() and part.GetTexture() is None and prop.GetMetallic()>.6:
                    prop.SetRoughness(max(.27,min(.43,prop.GetRoughness())))
                    if hasattr(prop,'SetAnisotropy'):prop.SetAnisotropy(.22)
        self.lights[0].SetColor(1.,.94,.82);self.lights[1].SetColor(.82,.94,1.);self.lights[2].SetColor(.76,1.,.88)

    def add_display(self,trailer,regions,index,rect):
        """Raise the actual display texture and its housing, without touching its readout."""
        vtk=self.vtk;x0,y0,x1,y1=regions[index];a,b,c,d=rect;w,h=self.sizes[index]
        if not (0<=a<c<=x1-x0 and 0<=b<d<=y1-y0):raise ValueError('display outside reviewed module')
        left=(a/(x1-x0)-.5)*w;right=(c/(x1-x0)-.5)*w
        top=(.5-b/(y1-y0))*h;bottom=(.5-d/(y1-y0))*h
        z=.011;group=self.groups[index]
        body=vtk.vtkCubeSource();body.SetCenter((left+right)/2,(top+bottom)/2,z/2);body.SetXLength(right-left);body.SetYLength(top-bottom);body.SetZLength(z);body.Update()
        casing=self.actor(body.GetOutput(),color=(.18,.15,.10) if index!=3 else (.14,.16,.17),metal=.74,rough=.36)
        self.renderer.RemoveActor(casing);group.AddPart(casing)
        plane=vtk.vtkPlaneSource();plane.SetOrigin(left,bottom,z+.00015);plane.SetPoint1(right,bottom,z+.00015);plane.SetPoint2(left,top,z+.00015);plane.Update()
        tex=self.texture(trailer.plate[y0+b:y0+d,x0+a:x0+c]);actor=self.actor(plane.GetOutput(),tex)
        actor.GetProperty().SetInterpolationToPhong();actor.GetProperty().LightingOff();self.renderer.RemoveActor(actor);group.AddPart(actor)
        self.displays[index]=(actor,tex)

    def setup_reels(self,motion):
        if len(motion)<24:raise ValueError('missing captured reel frames')
        self.reel_textures=[self.texture(frame) for frame in motion[:24]]

    def reset_reel(self):
        actor,base=self.displays[2];actor.SetTexture(base)

    def reel(self,u):
        if not self.reel_textures:raise ValueError('reel textures not initialized')
        self.displays[2][0].SetTexture(self.reel_textures[min(23,int(u*24))])
        portrait=self.h>self.w
        return self.detail(2,(.285+.035*ease(u) if portrait else .50,.275),u,(.5,.43),.255 if portrait else .205,-.55,7,reset=False)

    def composite(self,p):
        self.window.Render();self.capture.Modified();self.capture.Update()
        out=self.to_numpy(self.capture.GetOutput().GetPointData().GetScalars()).reshape(self.h,self.w,4)[::-1]
        alpha=np.ascontiguousarray(out[:,:,3]);rgb=np.ascontiguousarray(out[:,:,:3])
        if self.lens is not None:
            self.depth_capture.Modified();self.depth_capture.Update()
            z=np.ascontiguousarray(self.to_numpy(self.depth_capture.GetOutput().GetPointData().GetScalars()).reshape(self.h,self.w)[::-1])
            near,far=self.camera.GetClippingRange();rgb=optical_focus(rgb,alpha,z,near,far,*self.lens)
        x,y=self.xx,self.yy
        key=np.exp(-((x-(.27+.46*p))**2*8+(y-.36)**2*8))
        strip=np.exp(-((x-.81+.15*p)**2*75+(y-.43)**2*4))
        pool=np.exp(-((x-.50)**2*7+(y-.84)**2*55))
        bg=np.uint8(np.clip(np.array([3,5,5])+key[:,:,None]*[15,25,19]+strip[:,:,None]*[6,14,9]+pool[:,:,None]*[13,17,12],0,255))
        bg=cv2.resize(bg,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        # Real silhouette projected into a soft editorial shadow; no fabricated UI states.
        small=cv2.resize(alpha,(max(16,self.w//6),max(16,self.h//6)),interpolation=cv2.INTER_AREA)
        soft=cv2.GaussianBlur(small,(0,0),2.5);soft=cv2.resize(soft,(self.w,self.h))
        offset=max(1,self.h//36);soft=np.roll(soft,offset,axis=0);soft[:offset]=0
        dark=np.uint8(255-soft*.45);bg=cv2.multiply(bg,cv2.merge((dark,dark,dark)),scale=1/255)
        mask=cv2.merge((255-alpha,255-alpha,255-alpha));return cv2.add(rgb,cv2.multiply(bg,mask,scale=1/255))

    def orbit(self,u,contract=False):
        # Disable the macro lens for full-group composition, including out-of-order seeking.
        self.lens=None
        self.reset_reel()
        return super().orbit(u,contract)

    def detail(self,index,focus,u,anchor,view_height,yaw,roll,reset=True):
        if self.closed or not 0<=index<len(self.groups) or not 0<=u<=1 or not all(0<=v<=1 for v in focus):
            raise ValueError('invalid native detail')
        if not .12<=view_height<=1.5 or abs(yaw)>1.05 or abs(roll)>25:
            raise ValueError('invalid lens')
        if reset:self.reset_reel()
        for j,g in enumerate(self.groups):
            g.SetVisibility(j==index);g.SetPosition(0,0,0);g.SetOrientation(0,0,0)
        p=ease(u);w,h=self.sizes[index]
        x=(focus[0]-.5)*w+.022*math.sin(math.pi*p);y=(.5-focus[1])*h-.028*p
        a=yaw*(1-.64*p);pitch=.20*(1-p)-.09*p;dist=1.55
        c=self.camera;c.SetFocalPoint(x,y,.020);c.SetPosition(x+dist*math.sin(a)*math.cos(pitch),y+dist*math.sin(pitch),.020+dist*math.cos(a)*math.cos(pitch));c.SetViewUp(0,1,0);c.Roll(roll*(1-.55*p))
        c.SetWindowCenter(1-2*anchor[0],2*anchor[1]-1);c.SetViewAngle(math.degrees(2*math.atan(view_height*(.95+.13*p)/(2*dist))));c.SetClippingRange(.05,6.)
        self.lights[0].SetPosition(-2.5+4.5*p,1.7,2.8);self.lens=(dist,.065)
        return self.composite(p)


class NocturneDirector(FoundryDirector):
    def __init__(self,root,w,h,duration=15,fps=24,*,events=(),font_path=None,native=False):
        super().__init__(root,w,h,duration,fps,events=events,font_path=font_path,native=False)
        self.story=STORY;self.clock=edit_clock(STORY,duration,fps,events);self.edges=[b for _,b in self.clock]
        self.native=native
        if native:
            nw,nh=self.native_size
            proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.plate,controls=self.controls,iw=self.iw,ih=self.ih)
            try:
                self.module_mesh=NocturneStage(proxy,MODULES)
                self.module_mesh.setup_reels(self.motion)
            except BaseException:self.close();raise

    def macro(self,mode,u):
        j,focus,view,yaw,roll={'meter':(0,(.49,.255),.29,-.82,12),
            'tone':(1,(.40,.34),.27,.84,-17),'jet':(3,(.48,.40),.38,-.72,9)}[mode]
        portrait=self.portrait;anchor=(.50,.45) if portrait else (.62 if mode!='tone' else .39,.49)
        if portrait and mode=='tone':focus=(.49,.34);view=.35
        if self.module_mesh is not None:
            im=self.module_mesh.detail(j,focus,u,anchor,view*(1.22 if portrait else 1),yaw,roll)
            return cv2.resize(im,(self.w,self.h),interpolation=cv2.INTER_CUBIC) if im.shape[:2]!=(self.h,self.w) else im
        return crop_camera(self.modules[j],self.w,self.h,focus,1.25+.17*ease(u),roll*.65*(1-ease(u)))

    def caption(self,out,title,sub,u,side='left'):
        p=ease(min(1,u/.16));portrait=self.portrait
        x=.065 if side=='left' or portrait else .935;align='left' if side=='left' or portrait else 'right'
        # Titles occupy a protected bottom lane. Type is independent of native lens.
        self.shade_bottom(out,.57)
        self.title_at(out,title,(x,.78+.018*(1-p)),.12 if not portrait else .09,.88 if portrait else .57,align=align,opacity=p)
        self.title_at(out,sub,(x,.928),.024,.86,small=True,align=align,color=GREEN,opacity=p)

    def hero(self,u):
        out=self.field(u);w,h=self.w,self.h;portrait=self.portrait;p=ease(u)
        src=self.rgb;sh,sw=src.shape[:2]
        # Actual undistorted interface: maximize readable size inside a dedicated grid.
        scale=min(w*(.94 if portrait else .66)/sw,h*(.51 if portrait else .88)/sh)*(.96+.04*p)
        dw,dh=round(sw*scale),round(sh*scale)
        cx=.50 if portrait else .637;cy=.455 if portrait else .50
        x=round(w*cx-dw/2);y=round(h*cy-dh/2)
        assert 0<=x and 0<=y and x+dw<=w and y+dh<=h
        tile=cv2.resize(src,(dw,dh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        cv2.rectangle(out,(max(0,x-2),max(0,y-2)),(min(w-1,x+dw+1),min(h-1,y+dh+1)),(100,113,95),-1)
        out[y:y+dh,x:x+dw]=tile
        if portrait:
            self.title_at(out,'SKELL AUDIO',(.5,.09),.028,.84,small=True,align='center',color=GREEN)
            self.title_at(out,'SKELLIERE',(.5,.73),.15,.93,align='center')
            self.title_at(out,'THE NOBLE ART OF SOUND',(.5,.875),.027,.93,align='center',small=True,color=GREEN)
        else:
            self.title_at(out,'SKELL AUDIO',(.045,.20),.029,.25,small=True,color=GREEN)
            self.title_at(out,'SKELLIERE',(.045,.37),.15,.25)
            self.title_at(out,'THE NOBLE ART',(.045,.59),.026,.25,small=True)
            self.title_at(out,'OF SOUND',(.045,.635),.026,.25,small=True)
            cv2.line(out,(round(w*.045),round(h*.71)),(round(w*.17),round(h*.71)),GREEN,max(1,h//500),cv2.LINE_AA)
        return out

    def render(self,i):
        if isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or not 0<=i<self.edges[-1]:raise IndexError('frame outside film')
        k=bisect_right(self.edges,i);a,b=self.clock[k];u=(i-a)/max(1,b-a-1);p=ease(u);mode=STORY[k][0];w,h=self.w,self.h
        if mode=='wake':
            out=self.photo(self.art['wake'],u,(.50,.48),1.13+.17*(1-p),-1.5*(1-p));self.shade_bottom(out,.47)
            self.title_at(out,'WOKE UP',(.5,.65),.17,.90,align='center',opacity=ease(min(1,u/.20)))
            self.title_at(out,'AS A SKELLY',(.5,.865),.047,.89,align='center',color=GREEN,small=True)
        elif mode in ('orbit','assemble'):
            out=self.native_frame(mode,u)
            # No headline floating over the main hardware: a small signed title in the margins.
            self.title_at(out,'SKELL AUDIO' if mode=='orbit' else 'SKELLIERE',(.055,.055),.048,.80,color=IVORY)
            self.title_at(out,'MODULAR EFFECTS RACK',(.945,.936),.023,.88,small=True,align='right',color=GREEN)
        elif mode in ('meter','tone','jet'):
            out=self.macro(mode,u)
            title,sub={'meter':('DYNAMICS','OPTO C'), 'tone':('TONE','BELL 73 / EQ'), 'jet':('MOTION','JET / FLANGE')}[mode]
            self.caption(out,title,sub,u,'right' if mode=='tone' else 'left')
        elif mode=='type':
            out=self.field(u);self.title_at(out,'SOUND',(.5,.31 if self.portrait else .18),.26,.91,align='center',outline=True,color=MUTED)
            self.title_at(out,'REBORN',(.5,.49),.30,.92,align='center',color=GREEN,opacity=ease(min(1,u/.23)))
        elif mode=='reels':
            if self.module_mesh is not None:
                out=self.module_mesh.reel(u)
                if out.shape[:2]!=(h,w):out=cv2.resize(out,(w,h),interpolation=cv2.INTER_CUBIC)
            else:
                src=self.motion[min(23,int(u*24))];out=self.photo(src,u,(.27+.35*p if self.portrait else .50,.49),1.01+.12*p,-2+4*p)
            self.caption(out,'TAPE ECHO','SPACE / TIME',u,'right')
        elif mode=='time':
            j=min(1,int(u*2));src=self.states[j];tile=src[362:499,505:620 if self.portrait else 731];out=self.field(u)
            sh,sw=tile.shape[:2];scale=min(w*.88/sw,h*.66/sh);dw,dh=round(sw*scale),round(sh*scale);x=(w-dw)//2;y=round(h*.40-dh/2)
            out[y:y+dh,x:x+dw]=cv2.resize(tile,(dw,dh),interpolation=cv2.INTER_CUBIC)
            self.title_at(out,self.state_labels[j],(.5,.78),.13,.89,align='center')
            self.title_at(out,'TAPE ECHO / TIME & SYNC',(.5,.94),.024,.94,align='center',small=True,color=GREEN)
        else:out=self.hero(u)
        # Restrained black shutter, confined to two frames on two chapter changes.
        if k in (1,8) and i-a<2:
            progress=(i-a+1)/2;edge=round(w*progress);width=max(1,round(w*.065));left=max(0,edge-width);right=min(w,edge+width)
            if right>left:out[:,left:right]=np.uint8(out[:,left:right]*np.linspace(1,.70,right-left,dtype=np.float32)[None,:,None])
            if right<w:out[:,right:]=np.uint8(out[:,right:]*.70)
        return np.ascontiguousarray(out)


def main(argv=None):
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path);p.add_argument('--soundtrack',required=True,type=Path);p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=int,choices=(15,30,60),default=15);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--font');a=p.parse_args(argv)
    w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='nocturne-audio-') as td:
        sound=Path(td)/'excerpt.wav';events=read_excerpt(a.soundtrack,sound,a.start,a.duration)
        director=NocturneDirector(a.capture_dir,w,h,a.duration,24,events=events,font_path=a.font,native=a.native)
        try:
            print(json.dumps({'source_start':a.start,'events':len(events),'clock':director.clock,'native_size':director.native_size if a.native else None}),flush=True)
            checked_export(director,a.output,soundtrack=sound)
        finally:director.close()
    print(json.dumps({'output':str(a.output),'elapsed':round(time.perf_counter()-start,2)}),flush=True)

if __name__=='__main__':main()
