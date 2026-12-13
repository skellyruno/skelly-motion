"""Optional native 3D macro stage for genuine Quick4 faceplate textures.
VTK/OpenGL creates independent beveled metal geometry with depth testing and PBR
lighting. Baked texture markings remain from actual captures; this is an editorial
reconstruction, not a physically measured model of the plugin or a DSP simulator.
"""
import math
import numpy as np


class MeshStage:
    def __init__(self, trailer):
        try:
            import vtk
            from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        except ImportError as exc:
            raise RuntimeError('native 3D macro mode requires the optional VTK runtime') from exc
        self.vtk=vtk;self.to_vtk=numpy_to_vtk;self.to_numpy=vtk_to_numpy
        self.w,self.h=trailer.w,trailer.h;self.aspect=trailer.aspect
        self.renderer=vtk.vtkRenderer();self.renderer.SetBackground(.008,.015,.014)
        self.window=vtk.vtkRenderWindow();self.window.SetOffScreenRendering(1);self.window.SetSize(self.w,self.h);self.window.SetMultiSamples(4);self.window.AddRenderer(self.renderer)
        self.camera=self.renderer.GetActiveCamera();self.renderer.AutomaticLightCreationOff()
        self.textures=[];self.actors=[];self.lights=[];self.closed=False
        self.make_environment()
        self.make_plate(trailer.plate)
        for (x,y,r,rr,crop,alpha) in trailer.controls:
            self.make_knob((x-.5)*self.aspect,.5-y,r*self.aspect,crop)
        for color,power,pos in [((1.,.89,.72),2.4,(-2.,2.,4.)),((.65,.82,1.),1.8,(3.,.8,2.3)),((.76,1.,.87),.75,(.5,-2.,2.))]:
            light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetColor(*color);light.SetIntensity(power);light.SetPosition(*pos);light.SetFocalPoint(0,0,0);self.renderer.AddLight(light);self.lights.append(light)
        self.capture=vtk.vtkWindowToImageFilter();self.capture.SetInput(self.window);self.capture.SetInputBufferTypeToRGB();self.capture.ReadFrontBufferOff();self.capture.ShouldRerenderOff()

    def make_environment(self):
        # Analytic studio environment: neutral broad softboxes, tone-mapped for stable VTK upload.
        vtk=self.vtk;h,w=128,256;y,x=np.mgrid[:h,:w].astype(np.float32);x/=w;y/=h
        image=np.zeros((h,w,3),np.float32);image[:]=.055
        for cx,cy,rx,ry,power in ((.22,.34,.095,.17,2.8),(.72,.27,.035,.19,2.1),(.48,.70,.22,.06,.35)):
            dx=np.minimum(np.abs(x-cx),1-np.abs(x-cx));l=power*np.exp(-((dx/rx)**4+((y-cy)/ry)**4));image+=l[:,:,None]
        data=vtk.vtkImageData();data.SetDimensions(w,h,1);image=np.uint8(np.clip(image/(1+image)*255,0,255));data.GetPointData().SetScalars(self.to_vtk(np.ascontiguousarray(image[::-1]).reshape(-1,3),deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
        tex=vtk.vtkTexture();tex.SetInputData(data);tex.InterpolateOn();tex.MipmapOn();self.textures.append(tex)
        self.renderer.SetEnvironmentTexture(tex,False);self.renderer.UseImageBasedLightingOn()

    def texture(self,image):
        vtk=self.vtk;h,w=image.shape[:2];data=vtk.vtkImageData();data.SetDimensions(w,h,1);data.GetPointData().SetScalars(self.to_vtk(np.ascontiguousarray(image[::-1]).reshape(-1,3),deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
        tex=vtk.vtkTexture();tex.SetInputData(data);tex.InterpolateOn();tex.RepeatOff();tex.EdgeClampOn();tex.UseSRGBColorSpaceOn();self.textures.append(tex);return tex

    def actor(self,poly,texture=None,color=(.36,.34,.30),metal=.45,rough=.32):
        vtk=self.vtk;mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly);mapper.ScalarVisibilityOff();a=vtk.vtkActor();a.SetMapper(mapper)
        p=a.GetProperty();p.SetInterpolationToPBR();p.SetColor(*color);p.SetMetallic(metal);p.SetRoughness(rough)
        if texture:a.SetTexture(texture);p.SetColor(1,1,1)
        self.renderer.AddActor(a);self.actors.append(a);return a

    def make_plate(self,image):
        vtk=self.vtk;a=self.aspect/2;plane=vtk.vtkPlaneSource();plane.SetOrigin(-a,-.5,0);plane.SetPoint1(a,-.5,0);plane.SetPoint2(-a,.5,0);plane.Update()
        plate=self.actor(plane.GetOutput(),self.texture(image),metal=.10,rough=.67)
        # The source is already lit. Preserve its exact color on the printed surface;
        # all raised hardware uses real lighting and depth.
        plate.GetProperty().SetInterpolationToPhong();plate.GetProperty().LightingOff()
        box=vtk.vtkCubeSource();box.SetCenter(0,0,-.034);box.SetXLength(self.aspect);box.SetYLength(1);box.SetZLength(.066);box.Update();self.actor(box.GetOutput(),metal=.35,rough=.5)

    def make_knob(self,x,y,r,crop):
        vtk=self.vtk;n=64;depth=min(.036,max(.016,r*.47));theta=np.arange(n)*2*math.pi/n
        # Rings form a physically separate base, vertical wall and machined bevel.
        rings=((1.055,.001),(1.045,depth*.19),(1.035,depth*.70),(1.,depth))
        for j,(color,metal,rough) in enumerate((((.16,.15,.13),.38,.48),((.27,.25,.21),.67,.29),((.55,.50,.42),.78,.20))):
            pts=vtk.vtkPoints();polys=vtk.vtkCellArray()
            for scale,z in rings[j:j+2]:
                for a in theta:pts.InsertNextPoint(x+r*scale*math.cos(a),y+r*scale*math.sin(a),z)
            for i in range(n):
                k=(i+1)%n;polys.InsertNextCell(4)
                for v in (i,k,n+k,n+i):polys.InsertCellPoint(v)
            poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(polys);norm=vtk.vtkPolyDataNormals();norm.SetInputData(poly);norm.ConsistencyOn();norm.SplittingOff();norm.Update();self.actor(norm.GetOutput(),color=color,metal=metal,rough=rough)
        # Separate circular, texture-mapped face preserves the genuine pointer and markings.
        pts=vtk.vtkPoints();uv=vtk.vtkFloatArray();uv.SetNumberOfComponents(2);uv.SetName('UV');pts.InsertNextPoint(x,y,depth+.0002);uv.InsertNextTuple2(.5,.5)
        for a in theta:
            c,s=math.cos(a),math.sin(a);pts.InsertNextPoint(x+r*c,y+r*s,depth+.0002);uv.InsertNextTuple2(.5+.5*c,.5+.5*s)
        polys=vtk.vtkCellArray()
        for i in range(n):
            polys.InsertNextCell(3);polys.InsertCellPoint(0);polys.InsertCellPoint(1+i);polys.InsertCellPoint(1+(i+1)%n)
        disk=vtk.vtkPolyData();disk.SetPoints(pts);disk.SetPolys(polys);disk.GetPointData().SetTCoords(uv);norm=vtk.vtkPolyDataNormals();norm.SetInputData(disk);norm.ConsistencyOn();norm.Update()
        face=self.actor(norm.GetOutput(),self.texture(crop),metal=.12,rough=.46)
        # Preserve the genuine UI surface as a texture, avoiding double-baked lighting.
        face.GetProperty().SetInterpolationToPhong();face.GetProperty().LightingOff()

    def render(self,focus,zoom,yaw,pitch,roll,anchor,phase):
        if self.closed:raise RuntimeError('mesh stage closed')
        x=(focus[0]-.5)*self.aspect;y=.5-focus[1];distance=5*max(1.,self.aspect)
        camera=self.camera;camera.SetFocalPoint(x,y,0);camera.SetPosition(x+distance*math.sin(yaw)*math.cos(pitch),y+distance*math.sin(pitch),distance*math.cos(yaw)*math.cos(pitch));camera.SetViewUp(0,1,0);camera.Roll(math.degrees(roll))
        visible_height=self.h/(min(self.w/self.aspect,self.h)*zoom);camera.SetViewAngle(math.degrees(2*math.atan(visible_height/(2*distance))));camera.SetWindowCenter(1-2*anchor[0],2*anchor[1]-1);camera.SetClippingRange(.01,distance+5)
        self.lights[0].SetPosition(-2.+phase*3.,2.,4.)
        self.window.Render();self.capture.Modified();self.capture.Update();output=self.capture.GetOutput();a=self.to_numpy(output.GetPointData().GetScalars()).reshape(self.h,self.w,3)
        return np.ascontiguousarray(a[::-1])

    def capabilities(self):
        return {'backend':self.window.GetClassName(),'driver':next((line.split(':',1)[-1].strip() for line in self.window.ReportCapabilities().splitlines() if 'OpenGL renderer string' in line),'unknown')}

    def close(self):
        if not self.closed:self.window.Finalize();self.closed=True
