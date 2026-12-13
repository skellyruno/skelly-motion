"""Physical Tape Echo reel geometry driven by measured Quick4 artwork phase.
Editorial reconstruction, not a DSP clock. Other R11 control assets are unchanged.
"""
import math
from types import SimpleNamespace
import cv2
import numpy as np
from studio_product_artisan import ArtisanDirector, ArtisanStage, CapMaterial
from studio_product_assembly import MODULES
from studio_product_chronicle import opening_audio
from studio_product_director import checked_export

REELS=((107,134,93,106),(322,134,92,106))

def measured_phase(frames):
    """Third angular harmonic of the three holes; unwrap modulo 120 degrees."""
    if not 2<=len(frames)<=28:raise ValueError('invalid reel frame count')
    a=np.arange(360)*2*np.pi/360;rr=np.linspace(.44,.75,22)[:,None]
    maps=[((x+rx*rr*np.cos(a)).astype('float32'),(y+ry*rr*np.sin(a)).astype('float32')) for x,y,rx,ry in REELS]
    values=[]
    for im in frames:
        if im.shape!=(280,426,3) or im.dtype!=np.uint8:raise ValueError('reviewed reel image required')
        g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);row=[]
        for mx,my in maps:
            v=cv2.remap(g,mx,my,cv2.INTER_LINEAR).mean(0);c=np.mean((v.mean()-v)*np.exp(3j*a))
            if abs(c)<12:raise ValueError('ambiguous reel phase')
            row.append(np.angle(c))
        values.append(row)
    p=np.unwrap(np.array(values),axis=0)*180/(3*np.pi)
    if np.any(np.abs(np.diff(p,axis=0))>18):raise ValueError('discontinuous reel capture')
    return p


def wheel_mesh(holes=True,n=144):
    """Closed, triangulatable three-spoke flange; real empty apertures.
    Normalized radius 1; depth is in units of radius. No coincident face layers.
    """
    if n<72 or n%12:raise ValueError('invalid tessellation')
    theta=np.arange(n)*2*np.pi/n;dist=np.abs((theta+np.pi/3)%(2*np.pi/3)-np.pi/3)
    # Taper aperture corners over two samples for a machined rather than sharp shape.
    ramp=np.clip((dist-.29)/.13,0,1);inner=.35+.22*ramp**2;outer=.84-.27*ramp**2
    radii=(np.full(n,.001),inner,outer,np.ones(n));pts=[]
    for z in (.04,0.):
        for ring in radii:
            pts.extend((r*math.cos(t),r*math.sin(t),z) for r,t in zip(ring,theta))
    faces=[];edges={}
    def add(f):
        faces.append(f)
        for a,b in zip(f,f[1:]+f[:1]):
            k=tuple(sorted((a,b)));edges[k]=edges.get(k,0)+1
    for band in range(3):
        for i in range(n):
            j=(i+1)%n
            if holes and band==1 and max(dist[i],dist[j])<.43:continue
            add((band*n+i,(band+1)*n+i,(band+1)*n+j,band*n+j))
    add(tuple(reversed(range(n))))
    top=faces.copy();offset=4*n
    for f in top:faces.append(tuple(v+offset for v in reversed(f)))
    for (a,b),count in edges.items():
        if count==1:faces.append((b,a,a+offset,b+offset))
    return np.asarray(pts,dtype=np.float32),faces


def clean_window(im):
    """Reconstruct backing only inside the old reel silhouettes. Keep original casing."""
    if im.shape!=(280,426,3):raise ValueError('reviewed reel window required')
    mask=np.zeros(im.shape[:2],np.uint8)
    for x,y,rx,ry in REELS:cv2.ellipse(mask,(x,y),(rx+2,ry+2),0,0,360,255,-1)
    yy,xx=np.indices(mask.shape);v=18+10*np.exp(-((yy-175)/85)**2)+6*np.exp(-((xx-213)/145)**2)
    backing=np.uint8(np.clip(v[:,:,None]*np.array([1.4,1.13,.82]),0,255));out=im.copy();out[mask>0]=backing[mask>0]
    return out,mask


def reel_material(kind,size=512):
    """Independent high-resolution turned metal, tape windings and dark hub."""
    y,x=np.meshgrid((np.arange(size,dtype=np.float32)+.5)*2/size-1,(np.arange(size,dtype=np.float32)+.5)*2/size-1,indexing='ij');r=np.hypot(x,y);a=np.arctan2(y,x)
    if kind=='flange':
        v=.49+.105*y+.075*x+.06*np.cos(2*a-.6)+.012*np.sin(r*280)+.006*np.sin(r*480)
        v+=.23*np.exp(-((r-.985)/.018)**2)-.075*np.exp(-((r-.91)/.025)**2)
        # Dark inside the hub and soft contact shadow around the bearing.
        v-=.14*np.exp(-((r-.37)/.085)**2)
        color=(1.12,1.02,.86)
    elif kind=='tape':
        v=.085+.045*(1-r)+.012*np.sin(r*280)+.007*np.sin(r*430);color=(1.25,1.06,.79)
    elif kind=='bearing':
        v=.48+.18*np.cos(a+.9)+.17*np.exp(-((r-.92)/.10)**2)-.18*np.exp(-((r-.7)/.08)**2);color=(1.12,1.05,.91)
    elif kind=='hub':
        v=.075+.06*np.cos(a+.8)+.06*np.exp(-((r-.9)/.13)**2);color=(1.12,1.05,.90)
    else:raise ValueError('unknown reel material')
    return np.uint8(np.clip(v[:,:,None]*np.array(color)*255,0,255))


class ReelStage(ArtisanStage):
    def _poly(self,pts,faces):
        vtk=self.vtk;points=vtk.vtkPoints();points.SetData(self.to_vtk(np.ascontiguousarray(pts),deep=True));cells=vtk.vtkCellArray()
        for f in faces:
            cells.InsertNextCell(len(f))
            for i in f:cells.InsertCellPoint(i)
        p=vtk.vtkPolyData();p.SetPoints(points);p.SetPolys(cells);p.GetPointData().SetTCoords(self.to_vtk(np.ascontiguousarray((pts[:,:2]+1)*.5),deep=True))
        norm=vtk.vtkPolyDataNormals();norm.SetInputData(p);norm.ConsistencyOn();norm.AutoOrientNormalsOn();norm.SplittingOn();norm.SetFeatureAngle(40);norm.Update();return norm.GetOutput()

    def setup_reels(self,motion):
        self.phases=measured_phase(motion[:24]);display,base=self.displays[2];clean,self.reel_mask=clean_window(motion[0]);tex=self.texture(clean);display.SetTexture(tex);self.displays[2]=(display,tex)
        l,r,b,t,z,_=display.GetBounds();self.spools=[];parent=self.groups[2];verts,faces=wheel_mesh();disk,df=wheel_mesh(False)
        wheel=self._poly(verts,faces);solid=self._poly(disk,df);self.reel_surfaces=[]
        materials={k:self.texture(reel_material(k)) for k in ("tape","bearing","hub")}
        for x,y,rx,ry in REELS:
            cx=l+(r-l)*x/426;cy=t-(t-b)*y/280;sx=(r-l)*rx/426;sy=(t-b)*ry/280
            mount=self.vtk.vtkAssembly();mount.SetPosition(cx,cy,z+.0006);mount.SetScale(sx,sy,sx);parent.AddPart(mount)
            rotor=self.vtk.vtkAssembly();mount.AddPart(rotor);self.spools.append(rotor)
            def part(poly,group,scale,depth,texture):
                a=self.actor(poly,texture);a.GetProperty().SetInterpolationToPhong();a.GetProperty().LightingOff();a.SetScale(scale,scale,scale);a.SetPosition(0,0,depth);self.renderer.RemoveActor(a);group.AddPart(a);return a
            part(solid,mount,.975,.008,materials['tape'])
            flange=self.texture(reel_material('flange'));part(wheel,rotor,1.,.10,flange);self.reel_surfaces.append(flange)
            part(solid,mount,.35,.144,materials['bearing'])
            part(solid,mount,.245,.17,materials['hub'])
            part(solid,mount,.105,.185,materials['bearing'])
        self.reset_reel()

    def reset_reel(self):
        if hasattr(self,'spools'):self.set_reel_phase(0.)
        else:super().reset_reel()

    def set_reel_phase(self,u):
        if not math.isfinite(u) or not 0<=u<=1:raise ValueError('invalid reel phase')
        x=u*(len(self.phases)-1);i=int(x);j=min(i+1,len(self.phases)-1);angles=self.phases[i]*(1-(x-i))+self.phases[j]*(x-i)
        for a,tex,p in zip(self.spools,self.reel_surfaces,angles):
            a.SetOrientation(0,0,-float(p))
            # Keep the directional material highlight fixed in the display frame,
            # not painted onto the spinning reel spokes.
            tr=self.vtk.vtkTransform();tr.Translate(.5,.5,0);tr.RotateZ(-float(p));tr.Translate(-.5,-.5,0);tex.SetTransform(tr)

    def reel(self,u):
        self.set_reel_phase(u)
        return self.detail(2,(.50,.27),u,(.50,.44),.53 if self.h>self.w else .245,-.37,3,reset=False)


class ReelDirector(ArtisanDirector):
    def __init__(self,root,w,h,*,art,events=(),native_limit=960,hires=None):
        # Reuse R11 authoring, but initialize the graphics stage exactly once.
        from studio_product_lustre import LustreDirector
        LustreDirector.__init__(self,root,w,h,events=events,native=False)
        if native_limit not in (960,1280,1920):raise ValueError('invalid native limit')
        scale=min(1,native_limit/max(w,h));nw,nh=(max(128,2*round(q*scale/2)) for q in (w,h));self.native_size=(nw,nh);self.native=True
        proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.rgb,controls=[],iw=self.iw,ih=self.ih)
        try:
            self.module_mesh=ReelStage(proxy,MODULES,CapMaterial(art));self.module_mesh.setup_reels(self.motion)
            self.hires=None
            if hires is not None:
                from studio_product_faceplates import read_faceplates,install_faceplates
                self.hires=read_faceplates(hires,self.rgb);install_faceplates(self.module_mesh,self.hires,self.rgb)
        except BaseException:self.close();raise

    def hero(self,u):
        # Keep the original capture for registration and all other scene states.
        if self.hires is None:return super().hero(u)
        base=self.rgb;self.rgb=self.hires
        try:return super().hero(u)
        finally:self.rgb=base


def main(argv=None):
    import argparse,tempfile
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('captures',type=Path);p.add_argument('output',type=Path);p.add_argument('--art',type=Path,required=True);p.add_argument('--soundtrack',type=Path,required=True);p.add_argument('--hires',type=Path);p.add_argument('--portrait',action='store_true');p.add_argument('--preview',action='store_true');p.add_argument('--native-limit',type=int,choices=(960,1280,1920),default=1280);a=p.parse_args(argv)
    w,h=(1080,1920) if a.portrait else (1920,1080);w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    with tempfile.TemporaryDirectory() as td:
        audio=Path(td)/'opening.wav';events,_,_=opening_audio(a.soundtrack,audio);d=ReelDirector(a.captures,w,h,art=a.art,events=events,native_limit=a.native_limit,hires=a.hires)
        try:checked_export(d,a.output,soundtrack=audio)
        finally:d.close()

if __name__=='__main__':main()
