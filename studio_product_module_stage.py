"""Native depth-tested modular rack stage using exact capture-derived textures.
Editorial separation and motion; independent reconstructed metal control geometry.
"""
import math
import numpy as np
import cv2
from studio_product_mesh import MeshStage


class ModuleStage(MeshStage):
    def __init__(self, trailer, regions):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        self.vtk=vtk;self.to_vtk=numpy_to_vtk;self.to_numpy=vtk_to_numpy
        self.w,self.h=trailer.w,trailer.h;self.aspect=trailer.aspect
        self.renderer=vtk.vtkRenderer();self.renderer.SetBackground(0,0,0);self.renderer.SetBackgroundAlpha(0.)
        self.window=vtk.vtkRenderWindow();self.window.SetOffScreenRendering(1);self.window.SetSize(self.w,self.h);self.window.SetAlphaBitPlanes(1);self.window.SetMultiSamples(4);self.window.AddRenderer(self.renderer)
        self.camera=self.renderer.GetActiveCamera();self.renderer.AutomaticLightCreationOff()
        self.textures=[];self.actors=[];self.lights=[];self.groups=[];self.sizes=[];self.closed=False
        yy,xx=np.mgrid[:max(16,self.h//8),:max(16,self.w//8)].astype(np.float32);self.xx=xx/max(1,xx.shape[1]-1);self.yy=yy/max(1,yy.shape[0]-1)
        self.make_environment()
        for x0,y0,x1,y1 in regions:
            start=len(self.actors);height=.78;width=height*(x1-x0)/(y1-y0);self.sizes.append((width,height))
            plane=vtk.vtkPlaneSource();plane.SetOrigin(-width/2,-height/2,0);plane.SetPoint1(width/2,-height/2,0);plane.SetPoint2(-width/2,height/2,0);plane.Update()
            front=self.actor(plane.GetOutput(),self.texture(trailer.plate[y0:y1,x0:x1]),metal=.1,rough=.65)
            front.GetProperty().SetInterpolationToPhong();front.GetProperty().LightingOff()
            body=vtk.vtkCubeSource();body.SetCenter(0,0,-.0505);body.SetXLength(width);body.SetYLength(height);body.SetZLength(.1);body.Update()
            self.actor(body.GetOutput(),color=(.25,.27,.25),metal=.68,rough=.33)
            for x,y,r,_,crop,_ in trailer.controls:
                px,py=x*trailer.iw,y*trailer.ih
                if x0<px<x1 and y0<py<y1:
                    scale=height/(y1-y0);self.make_knob((px-(x0+x1)/2)*scale,((y0+y1)/2-py)*scale,r*trailer.iw*scale,crop)
            group=vtk.vtkAssembly()
            for actor in self.actors[start:]:
                self.renderer.RemoveActor(actor);group.AddPart(actor)
            self.renderer.AddActor(group);self.groups.append(group)
        for color,power,pos in [((1.,.9,.72),2.1,(-2.,2.,3.)),((.69,.91,1.),1.8,(2.,.5,1.7)),((.74,1.,.87),1.0,(.2,-1.8,2.))]:
            light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetColor(*color);light.SetIntensity(power);light.SetPosition(*pos);light.SetFocalPoint(0,0,0);self.renderer.AddLight(light);self.lights.append(light)
        self.capture=vtk.vtkWindowToImageFilter();self.capture.SetInput(self.window);self.capture.SetInputBufferTypeToRGBA();self.capture.ReadFrontBufferOff();self.capture.ShouldRerenderOff()

    def render_assembly(self,phase,contract=False):
        if self.closed:raise RuntimeError('module stage closed')
        if not math.isfinite(phase) or not 0<=phase<=1:raise ValueError('invalid phase')
        p=phase*phase*(3-2*phase);spread=1-p if contract else p;portrait=self.h>self.w
        for j,g in enumerate(self.groups):
            g.VisibilityOn()
            if portrait:
                x=(j%2-.5)*(.34+.07*spread);y=(.5-j//2)*(.88+.04*spread);z=(j%2-.5)*.12*spread
            else:
                x=(j-1.5)*(.325+.09*spread);y=(1.5-j)*.055*spread;z=(j-1.5)*.19*spread
            g.SetPosition(x,y,z);g.SetOrientation(-7*spread,(j-1.5)*17*spread,(j-1.5)*2*spread)
        yaw=(.44-.44*p) if contract else (-.52+.94*p);pitch=.07+.12*math.sin(math.pi*p);dist=4.
        c=self.camera;c.SetFocalPoint(0,0,0);c.SetPosition(dist*math.sin(yaw)*math.cos(pitch),dist*math.sin(pitch),dist*math.cos(yaw)*math.cos(pitch));c.SetViewUp(0,1,0);c.SetWindowCenter(0,-.27 if portrait else -.15)
        # Fit the independently articulated group, not the source rack image.
        vh=2.52 if portrait else 1.35
        c.SetViewAngle(math.degrees(2*math.atan(vh/(2*dist))));c.SetClippingRange(.05,10.)
        self.lights[0].SetPosition(-2.+4*p,1.8,3.)
        return self.composite(p)

    def render_detail(self,index,focus,phase,anchor,view_height,yaw):
        if self.closed:raise RuntimeError('module stage closed')
        if not 0<=index<len(self.groups) or not 0<=phase<=1 or not all(0<=v<=1 for v in focus):raise ValueError('invalid detail position')
        if not .12<=view_height<=1.5 or abs(yaw)>.8:raise ValueError('invalid detail lens')
        for j,g in enumerate(self.groups):
            g.SetVisibility(j==index);g.SetPosition(0,0,0);g.SetOrientation(0,0,0)
        p=phase*phase*(3-2*phase);w,h=self.sizes[index];x=(focus[0]-.5)*w;y=(.5-focus[1])*h
        c=self.camera;angle=yaw*(1-.65*p);pitch=.11*(1-p);dist=1.8
        c.SetFocalPoint(x,y,.015);c.SetPosition(x+dist*math.sin(angle)*math.cos(pitch),y+dist*math.sin(pitch),.015+dist*math.cos(angle)*math.cos(pitch));c.SetViewUp(0,1,0);c.SetWindowCenter(1-2*anchor[0],2*anchor[1]-1)
        c.SetViewAngle(math.degrees(2*math.atan(view_height*(1+.13*p)/(2*dist))));c.SetClippingRange(.03,6.)
        self.lights[0].SetPosition(-2.+4*p,1.8,3.)
        return self.composite(p)

    def composite(self,p):
        self.window.Render();self.capture.Modified();self.capture.Update()
        out=self.to_numpy(self.capture.GetOutput().GetPointData().GetScalars()).reshape(self.h,self.w,4)[::-1]
        # Composite the real depth-tested geometry against a moving optical softbox.
        # VTK transparent render returns premultiplied RGB at multisample edges.
        a=np.ascontiguousarray(out[:,:,3]);rgb=np.ascontiguousarray(out[:,:,:3]);x,y=self.xx,self.yy
        key=np.exp(-((x-(.25+.50*p))**2*6+(y-.39)**2*5));rim=np.exp(-((x-.53)**2*10+(y-.88)**2*32))
        bg=np.uint8(np.clip(np.array([4,8,10])+key[:,:,None]*[18,33,32]+rim[:,:,None]*[9,18,13],0,255))
        bg=cv2.resize(bg,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        mask=cv2.merge((255-a,255-a,255-a));return cv2.add(rgb,cv2.multiply(bg,mask,scale=1/255))
