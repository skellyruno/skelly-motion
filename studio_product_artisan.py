"""Source-native cap artwork and independently shaded rotating cap actors.
R10 remains the capture-faithful fallback. Artwork is supplied from pinned Skelliere source.
The film preserves reviewed capture pointer angles; no synthetic DSP movement.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import hashlib, math
import cv2
import numpy as np
from studio_product_lustre import LustreDirector, LustreStage, LUSTRE_CAPS, capture_grade
from studio_product_assembly import MODULES
from studio_product_chronicle import opening_audio
from studio_product_director import checked_export

ART_SHA='0f8a8d11a84574a79405c79c4803b647fe63f85aa2dd1eb495b9cb4d46b701b7'
# Visual pointer angles clockwise from twelve o'clock; reviewed on fac3b6a capture.
# These are editorial angle estimates, NOT parameter values or automation traces.
ANGLES=(25,-35,10,3,-103,17,0,-36,0,57,-44,3,-70,-26,55,49,-15)
# Actual visible disc centres lie slightly above the capture-derived shadow centres.
CAPS=tuple((x,y-2,r) for x,y,r in LUSTRE_CAPS)


def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)


class CapMaterial:
    """Port of the source's turned-metal and engraving math, with separate pointer.
    512px analytical surface, using original 256px artwork for the engraved mark.
    No screenshot pixels on the cap. Lighting is an analytical reflection model,
    not a ray-traced BRDF. Enclosure and sidewall use existing VTK PBR lighting.
    """
    def __init__(self,art,size=512):
        data=Path(art).read_bytes()
        if hashlib.sha256(data).hexdigest()!=ART_SHA:raise ValueError('original knob artwork digest mismatch')
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
        if img is None or img.shape!=(256,256,4) or size not in (256,512,1024):raise ValueError('invalid cap source or size')
        self.size=size;self.x,self.y=np.meshgrid((np.arange(size,dtype=np.float32)+.5)*2/size-1,(np.arange(size,dtype=np.float32)+.5)*2/size-1)
        self.r=np.hypot(self.x,self.y);self.a=np.arctan2(self.y,self.x);r=self.r
        alpha=img[:,:,3].astype(np.float32)/255
        scale=.72+.28*smooth(.29,.52,r)
        a=cv2.remap(alpha,(127.5+self.x*128*scale).astype(np.float32),(127.5+self.y*128*scale).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1)
        self.engraving=(1-smooth(.36,.46,r))*(1-smooth(.25,.93,a))
        rgb=cv2.cvtColor(img[:,:,:3],cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        lum=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_CUBIC)
        self.original=.57+(lum-.57)*smooth(.43,.59,r)*(1-smooth(.80,.93,r))*.36
        self.fade=smooth(0,.34,r);self.bevel=smooth(.84,.94,r);self.edge=smooth(.958,.995,r)
        self.grain=self.fade*(.014*np.sin(r*810)+.008*np.sin(r*1337))

    def metal(self,light=0.):
        if not math.isfinite(light) or abs(light)>.6:raise ValueError('invalid light angle')
        r,a=self.r,self.a
        direction=np.cos(2*(a+1.85+.24*(r-.55)+light));spec=np.maximum(0,direction)**1.15;az=np.cos(a+2.20+light)
        v=.38+.25*self.original+.075*(1-r*r)+self.fade*(.155*direction+.19*spec+.11*az)+self.grain
        v=v*(1-self.bevel)+self.bevel*(.46+.34*az+.13*spec)
        v=v*(1-self.edge)+self.edge*(.14+.12*np.maximum(0,az))
        return np.uint8(np.clip(v[:,:,None]*np.array([1.09,1.025,.91],dtype=np.float32)*255,0,255))

    def markings(self,angle):
        if not math.isfinite(angle) or not -135<=angle<=135:raise ValueError('angle outside source dial range')
        s=self.size;c=(s-1)/2
        # Source uses p*270deg-1.18rad, pointer uses 225..495 degrees.
        turn=angle+135-math.degrees(1.18)
        mark=cv2.warpAffine(self.engraving,cv2.getRotationMatrix2D((c,c),-turn,1),(s,s),flags=cv2.INTER_LINEAR)
        mask=np.zeros((s,s),np.uint8);a=math.radians(angle);dx,dy=math.sin(a),-math.cos(a)
        # JUCE uses a narrow straight stroke. Preserve flat ends, not a capsule.
        px,py=math.cos(a),math.sin(a);half=c*.037
        q=np.array([(c+dx*c*t+px*half*k,c+dy*c*t+py*half*k) for t,k in ((.51,-1),(.94,-1),(.94,1),(.51,1))]);cv2.fillConvexPoly(mask,np.round(q*16).astype(np.int32),255,cv2.LINE_AA,shift=4)
        return np.maximum(mark*.96,mask.astype(np.float32)/255)

    def compose(self,metal,mark):
        return np.uint8(np.clip(metal*(1-mark[:,:,None])+np.array([18,15,12],dtype=np.float32)*mark[:,:,None],0,255))

    def render(self,angle,light=0.):return self.compose(self.metal(light),self.markings(angle))


def clean_caps(rgb):
    """Remove cap interiors only. Keep original tick marks, labels and contact shadows."""
    if rgb.shape!=(842,1260,3) or rgb.dtype!=np.uint8:raise ValueError('reviewed capture required')
    mask=np.zeros(rgb.shape[:2],np.uint8)
    for x,y,r in CAPS:cv2.ellipse(mask,(x,y+1),(r+1,r+3),0,0,360,255,-1)
    return cv2.inpaint(rgb,mask,4,cv2.INPAINT_TELEA),mask


class ArtisanStage(LustreStage):
    def __init__(self,trailer,regions,material):
        self.material=material
        clean,self.clean_mask=clean_caps(trailer.plate)
        proxy=SimpleNamespace(**vars(trailer));proxy.plate=clean
        super().__init__(proxy,regions)
        self.caps=[];self.light_key=None;self.material_cache=OrderedDict()
        for j,rect in enumerate(regions):
            x0,y0,x1,y1=rect;w,h=self.sizes[j];scale=h/(y1-y0)
            # Restore the panel to its true flat surface; the individual caps now own depth.
            plane=self.vtk.vtkPlaneSource();plane.SetOrigin(-w/2,-h/2,0);plane.SetPoint1(w/2,-h/2,0);plane.SetPoint2(-w/2,h/2,0);plane.Update()
            parts=self.groups[j].GetParts();parts.InitTraversal();parts.GetNextProp3D().GetMapper().SetInputData(plane.GetOutput())
            for i,(x,y,r) in enumerate(CAPS):
                if x0<x<x1 and y0<y<y1:self.add_cap(i,j,(x-(x0+x1)/2)*scale,((y0+y1)/2-y)*scale,r*scale)

    def add_cap(self,i,j,x,y,r):
        # Continuous rounded lathe; separate sidewall and top material, no outer ring.
        vtk=self.vtk;N=128;t=np.arange(N)*2*np.pi/N;dep=r*.09
        def surface(rings):
            pts=vtk.vtkPoints();uv=vtk.vtkFloatArray();uv.SetNumberOfComponents(2);cells=vtk.vtkCellArray()
            for rr,z in rings:
                for a in t:
                    c,s=math.cos(a),math.sin(a);pts.InsertNextPoint(x+r*rr*c,y+r*rr*s,z);uv.InsertNextTuple2(.5+.5*rr*c,.5+.5*rr*s)
            for k in range(len(rings)-1):
                for m in range(N):
                    n=(m+1)%N;cells.InsertNextCell(4)
                    for v in (k*N+m,k*N+n,(k+1)*N+n,(k+1)*N+m):cells.InsertCellPoint(v)
            poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells);poly.GetPointData().SetTCoords(uv);norm=vtk.vtkPolyDataNormals();norm.SetInputData(poly);norm.ConsistencyOn();norm.SplittingOff();norm.Update();return norm.GetOutput()
        side=self.actor(surface(((1.,.0005),(1.,dep*.18),(.997,dep*.45),(.985,dep*.65))),color=(.13,.115,.10),metal=.32,rough=.66)
        mark=self.material.markings(ANGLES[i]);tex=self.texture(self.material.compose(self.material.metal(),mark))
        # Center radius is nonzero only below one source texel; the microscopic hole is
        # filled by the center triangle fan below, not a degenerate ring.
        face=surface(((.985,dep*.65),(.965,dep*.83),(.93,dep*.96),(.87,dep),(0.0001,dep)))
        # Close the tiny center with a polygon using existing vertices (diameter <0.03 pixel).
        cells=face.GetPolys();cells.InsertNextCell(N)
        for m in range(N):cells.InsertCellPoint(4*N+m)
        cells.Modified();face.Modified()
        top=self.actor(face,tex);top.GetProperty().SetInterpolationToPhong();top.GetProperty().LightingOff()
        for actor in (side,top):self.renderer.RemoveActor(actor);self.groups[j].AddPart(actor)
        self.caps.append({'index':i,'group':j,'texture':tex,'angle':ANGLES[i],'mark':mark,'key':None})

    def set_angle(self,index,angle):
        """Explicit visual angle, for a separately verified future control trace.
        Film defaults never alter source pointer positions or captured readouts."""
        c=next((c for c in self.caps if c['index']==index),None)
        if c is None:raise ValueError('unknown knob')
        mark=self.material.markings(angle);c.update(angle=angle,mark=mark,key=None)

    def composite(self,p):
        # Small continuous light sweep, shared base material for visible knobs only.
        key=round(.14*math.sin(2*math.pi*p)/.02)*.02;metal=None
        for c in self.caps:
            if not self.groups[c['group']].GetVisibility() or c['key']==key:continue
            cache_key=(c['index'],c['angle'],key)
            cached=self.material_cache.get(cache_key)
            if cached is None:
                if metal is None:metal=self.material.metal(key)
                rgb=capture_grade(self.material.compose(metal,c['mark']))
                cached=self.to_vtk(np.ascontiguousarray(rgb[::-1]).reshape(-1,3),deep=True,array_type=self.vtk.VTK_UNSIGNED_CHAR)
                self.material_cache[cache_key]=cached
                # Bound the resident source texture cache, including long angle traces.
                if len(self.material_cache)>192:self.material_cache.popitem(last=False)
            else:self.material_cache.move_to_end(cache_key)
            d=c['texture'].GetInput();d.GetPointData().SetScalars(cached);d.Modified();c['texture'].Modified();c['key']=key
        return super().composite(p)


class ArtisanDirector(LustreDirector):
    def __init__(self,root,w,h,*,art,events=(),font_path=None,material_size=512,native_limit=960):
        super().__init__(root,w,h,events=events,font_path=font_path,native=False)
        if native_limit not in (960,1280,1920):raise ValueError('invalid native limit')
        scale=min(1,native_limit/max(w,h));nw,nh=(max(128,2*round(q*scale/2)) for q in (w,h));self.native_size=(nw,nh)
        self.native=True;proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.rgb,controls=[],iw=self.iw,ih=self.ih)
        try:self.module_mesh=ArtisanStage(proxy,MODULES,CapMaterial(art,material_size));self.module_mesh.setup_reels(self.motion)
        except BaseException:self.close();raise


def main(argv=None):
    import argparse,tempfile,time,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('captures',type=Path);p.add_argument('output',type=Path);p.add_argument('--art',type=Path,required=True);p.add_argument('--soundtrack',type=Path,required=True);p.add_argument('--format',choices=('landscape','portrait'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--native-limit',type=int,choices=(960,1280,1920),default=1280);a=p.parse_args(argv)
    w,h=(1920,1080) if a.format=='landscape' else (1080,1920);w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        audio=Path(td)/'opening.wav';events,gain,peak=opening_audio(a.soundtrack,audio);d=ArtisanDirector(a.captures,w,h,art=a.art,events=events,native_limit=a.native_limit)
        try:print(json.dumps({'events':len(events),'native_size':d.native_size,'clock':d.clock}),flush=True);checked_export(d,a.output,soundtrack=audio)
        finally:d.close()
    print(json.dumps({'elapsed':time.perf_counter()-t,'output':str(a.output)}),flush=True)

if __name__=='__main__':main()
