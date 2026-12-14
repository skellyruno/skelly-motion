"""R13: camera-dependent turned-metal optics and layered reel glazing.
Analytical studio reflection approximation, not a ray-traced transport solver.
The existing measured reel motion and all genuine control readouts are preserved.
"""
import math
import numpy as np
import cv2
from studio_product_reels import ReelStage, ReelDirector, REELS, reel_material, clean_window
from studio_product_artisan import CapMaterial
from studio_product_assembly import MODULES
from studio_product_lustre import LustreDirector, capture_grade
from studio_product_faceplates import read_faceplates, install_faceplates
from types import SimpleNamespace


def contact_backing(image):
    """Contact occlusion beneath the reconstructed reels; preserve casing pixels."""
    out,mask=clean_window(image)
    yy,xx=np.indices(mask.shape,dtype=np.float32)
    shadow=np.ones(mask.shape,np.float32)
    for x,y,rx,ry in REELS:
        r=np.hypot((xx-x-2)/rx,(yy-y-4)/ry)
        shadow*=1-.38*np.exp(-((r-.94)/.10)**2)-.22*np.exp(-(r/.4)**2)
    out[mask>0]=np.uint8(np.clip(out[mask>0]*shadow[mask>0,None],0,255))
    return out,mask


class TurnedMetal:
    """Displaced radial normal field with view-dependent studio softbox sampling.
    Work in linear radiance, apply Schlick conductor Fresnel and display encoding.
    The micro-normal profile is an authored material, not measured BRDF data.
    """
    def __init__(self,size=512):
        if type(size)!=int or size not in (256,512,1024):raise ValueError('invalid material size')
        y,x=np.meshgrid((np.arange(size,dtype=np.float32)+.5)*2/size-1,(np.arange(size,dtype=np.float32)+.5)*2/size-1,indexing='ij')
        r=np.hypot(x,y);a=np.arctan2(y,x);self.r=r
        self.x,self.y=x,y
        # Slightly dished flange and rounded machined lip, with fine concentric cuts.
        slope=.24*(r-.46)+.54*np.exp(-((r-.976)/.023)**2)-.25*np.exp(-((r-.36)/.046)**2)
        slope+=.026*np.sin(r*295)+.012*np.sin(r*431)
        # Three matching spoke apertures: simulate chamfer normals inside the solid edge.
        dist=np.abs((a+np.pi/3)%(2*np.pi/3)-np.pi/3)
        ramp=np.clip((dist-.29)/.13,0,1)
        hole=(dist<.43)&(r>.35+.22*ramp*ramp)&(r<.84-.27*ramp*ramp)
        solid=(r<1)&~hole
        dd=cv2.distanceTransform(solid.astype(np.uint8),cv2.DIST_L2,5)
        bevel=.9*np.exp(-((dd-2.0)/2.6)**2)*solid
        gy,gx=np.gradient(dd)
        self.n=np.stack((-np.cos(a)*slope-gx*bevel,np.sin(a)*slope+gy*bevel,np.ones_like(r)),axis=-1)
        self.n/=np.linalg.norm(self.n,axis=-1,keepdims=True)
        self.grain=.003*np.sin(r*295)+.002*np.sin(r*431)
        self.size=size

    def render(self,yaw,pitch,rotation=0.):
        if not all(math.isfinite(t) and abs(t)<=1.25 for t in (yaw,pitch)) or not math.isfinite(rotation):raise ValueError('invalid view angles')
        v=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),math.cos(yaw)*math.cos(pitch)],np.float32)
        a=math.radians(rotation);c,s=math.cos(a),math.sin(a)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1]],np.float32)
        v=rot.T@v
        ndv=np.clip(np.sum(self.n*v,axis=-1),0,1);refl=2*ndv[:,:,None]*self.n-v
        # Three softboxes, sampled as anisotropic spherical Gaussian lobes.
        radiance=np.full(self.r.shape,.065,np.float32)
        for direction,power,spread in (((-.42,.33,.845),.75,8),((.50,-.37,.783),.38,12),((.03,.83,.56),.22,18)):
            l=np.array(direction,np.float32);l=rot.T@l;l/=np.linalg.norm(l)
            radiance+=power*np.exp(spread*(np.sum(refl*l,axis=-1)-1))
        fresnel=.78+.22*(1-ndv)**5
        r=self.r;rad=radiance*fresnel*(1-.35*np.exp(-((r-.36)/.08)**2))
        rad+=.18*np.exp(-((r-.986)/.017)**2)+self.grain
        rgb=np.clip(rad[:,:,None]*np.array([1.,.85,.66],np.float32),0,1)
        # IEC sRGB OETF, then normal capture-grade pipeline at texture upload.
        rgb=np.where(rgb<=.0031308,12.92*rgb,1.055*np.maximum(rgb,0)**(1/2.4)-.055)
        return np.uint8(np.clip(np.round(rgb*255),0,255))


def glass_rgba(w,h,yaw,pitch):
    """Clear optical cover reflection, transparent away from grazing softboxes.
    Thin-film reflection approximation; no refraction/caustic simulation.
    """
    if not all(type(q)==int and 16<=q<=2048 for q in (w,h)) or not all(math.isfinite(q) and abs(q)<=1.25 for q in (yaw,pitch)):raise ValueError('invalid glass')
    yy,xx=np.meshgrid(np.linspace(0,1,h,dtype=np.float32),np.linspace(0,1,w,dtype=np.float32),indexing='ij')
    line=xx+.25*yy-(.18+.64*(yaw+1.25)/2.5)
    streak=np.exp(-(line/.038)**2)*np.exp(-((yy-.32-.2*pitch)/.63)**4)
    edge=np.exp(-((yy-.023)/.015)**2)*np.exp(-((xx-.5)/.49)**8)
    fresnel=.04+.96*(1-math.cos(yaw)*math.cos(pitch))**5
    a=np.clip((streak*.105+edge*.065)*(1+fresnel*4),0,.18)
    out=np.zeros((h,w,4),np.uint8);out[:,:,:3]=[236,244,239];out[:,:,3]=np.round(a*255).astype(np.uint8)
    return out


class OpticsStage(ReelStage):
    def setup_reels(self,motion):
        super().setup_reels(motion)
        display,_=self.displays[2];clean,self.reel_mask=contact_backing(motion[0]);tex=self.texture(clean);display.SetTexture(tex);self.displays[2]=(display,tex)
        self.turned=TurnedMetal();self.view_key=None
        # A separate depth-tested transparent pane, in front of all reel geometry.
        l,r,b,t,z,_=display.GetBounds();pad=.004
        plane=self.vtk.vtkPlaneSource();plane.SetOrigin(l+pad,b+pad,z+.037);plane.SetPoint1(r-pad,b+pad,z+.037);plane.SetPoint2(l+pad,t-pad,z+.037);plane.Update()
        self.glass_texture=self.vtk.vtkTexture();data=self.vtk.vtkImageData();data.SetDimensions(426,280,1)
        self.glass_texture.SetInputData(data);self.glass_texture.InterpolateOn();self.glass_texture.RepeatOff();self.glass_texture.EdgeClampOn();self.textures.append(self.glass_texture)
        self.glass_actor=self.actor(plane.GetOutput(),self.glass_texture);self.glass_actor.GetProperty().SetInterpolationToPhong();self.glass_actor.GetProperty().LightingOff();self.glass_actor.ForceTranslucentOn();self.renderer.RemoveActor(self.glass_actor);self.groups[2].AddPart(self.glass_actor)
        self.refresh_optics(0.,0.)

    def set_reel_phase(self,u):
        super().set_reel_phase(u)
        # Parent uses a UV transform for its baked reflection. Here the normal
        # field is evaluated in rotor-local coordinates, so do not apply it twice.
        for tex in self.reel_surfaces:tex.SetTransform(None)

    def refresh_optics(self,yaw,pitch):
        # Quantized material cache avoids recomputing every frame of a slow dolly.
        key=tuple(round(x/.025)*.025 for x in (yaw,pitch))+tuple(round(a.GetOrientation()[2]/2)*2 for a in self.spools)
        if self.view_key==key:return
        for tex,angle in zip(self.reel_surfaces,key[2:]):
            rgb=capture_grade(self.turned.render(*key[:2],angle));pixels=self.to_vtk(np.ascontiguousarray(rgb[::-1]).reshape(-1,3),deep=True,array_type=self.vtk.VTK_UNSIGNED_CHAR)
            tex.SetTransform(None)
            d=tex.GetInput();d.GetPointData().SetScalars(pixels);d.Modified();tex.Modified()
        rgba=glass_rgba(426,280,*key[:2]);d=self.glass_texture.GetInput();d.GetPointData().SetScalars(self.to_vtk(np.ascontiguousarray(rgba[::-1]).reshape(-1,4),deep=True,array_type=self.vtk.VTK_UNSIGNED_CHAR));d.Modified();self.glass_texture.Modified();self.view_key=key

    def composite(self,p):
        if hasattr(self,'turned') and self.groups[2].GetVisibility():
            # Transform the actual camera direction into the articulated module's local space.
            c=np.asarray(self.camera.GetPosition())-np.asarray(self.camera.GetFocalPoint());m=self.groups[2].GetMatrix();rot=np.array([[m.GetElement(i,j) for j in range(3)] for i in range(3)])
            local=rot.T@c;local/=max(1e-8,np.linalg.norm(local));yaw=float(np.clip(math.atan2(local[0],local[2]),-1.2,1.2));pitch=float(np.clip(math.asin(np.clip(local[1],-1,1)),-1.2,1.2));self.refresh_optics(yaw,pitch)
        return super().composite(p)


class OpticsDirector(ReelDirector):
    def __init__(self,root,w,h,*,art,events=(),native_limit=960,hires=None):
        LustreDirector.__init__(self,root,w,h,events=events,native=False)
        if native_limit not in (960,1280,1920,3840):raise ValueError('invalid native limit')
        scale=min(1,native_limit/max(w,h));nw,nh=(max(128,2*round(q*scale/2)) for q in (w,h));self.native_size=(nw,nh);self.native=True
        proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.rgb,controls=[],iw=self.iw,ih=self.ih)
        try:
            self.module_mesh=OpticsStage(proxy,MODULES,CapMaterial(art));self.module_mesh.setup_reels(self.motion)
            self.hires=None
            if hires is not None:
                self.hires=read_faceplates(hires,self.rgb);install_faceplates(self.module_mesh,self.hires,self.rgb)
        except BaseException:self.close();raise
