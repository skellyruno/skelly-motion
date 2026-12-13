"""Lustre: source-faithful colour and continuous rounded knob surfaces for Chronicle.
Preserves genuine capture markings and earlier film clocks. Editorial 3D, not DSP.
"""
import math
from types import SimpleNamespace
import cv2
import numpy as np
from studio_product_chronicle import ChronicleDirector, ChronicleStage, CAPS, STORY, opening_audio

# Reviewed against the 1260x842 genuine capture, not an inferred generic grid.
LUSTRE_CAPS=((315,438,33),(425,438,33),(315,568,33),(425,568,33),(370,687,24))+CAPS[5:]
from studio_product_assembly import MODULES
from studio_product_director import checked_export


def raised_surface(rect, step=2):
    """Pixel-registered module surface, with rounded cap relief at each reviewed dial.

    Preserve the actual source's surrounding ticks, rim and contact shadow in one
    continuous texture. No cutout/inpainting seam, double rim or shifted pointer.
    Coordinates are source pixels and height is in source-pixel units.
    """
    x0,y0,x1,y1=rect
    if not (0<=x0<x1<=1260 and 0<=y0<y1<=842 and 1<=step<=4):
        raise ValueError('invalid surface grid')
    xs=np.linspace(x0,x1,max(2,math.ceil((x1-x0)/step)+1),dtype=np.float32)
    ys=np.linspace(y0,y1,max(2,math.ceil((y1-y0)/step)+1),dtype=np.float32)
    xx,yy=np.meshgrid(xs,ys);zz=np.zeros_like(xx)
    for x,y,r in LUSTRE_CAPS:
        if not (x0<x<x1 and y0<y<y1):continue
        rho=np.hypot(xx-x,yy-y)/r
        crown=r*.15*(1-.10*np.minimum(rho,1)**2)
        edge=np.clip((1.105-rho)/.22,0,1)
        zz=np.maximum(zz,crown*edge*edge*(3-2*edge))
    return xx,yy,zz


def capture_grade(rgb):
    """Display-referred shadow lift, preserves black/white and RGB relationships."""
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('expected RGB8 texture')
    # Lift mids without washing out black readouts or clipping bright metal.
    lut=np.round(255*(np.arange(256,dtype=np.float64)/255)**.94).astype(np.uint8)
    return cv2.LUT(rgb,lut)


class LustreStage(ChronicleStage):
    def texture(self,image):
        # Unlit capture art is already display-referred. Upload it as such,
        # not as linearized sRGB input to the separate PBR material path.
        tex=super().texture(capture_grade(image));tex.UseSRGBColorSpaceOff()
        return tex

    def __init__(self,trailer,regions):
        super().__init__(trailer,regions)
        self.__init_subsurface(regions)
        for light,color,intensity in zip(self.lights,((1.,.96,.90),(.91,.96,1.),(1.,.98,.94)),(2.4,2.6,1.8)):
            light.SetColor(*color);light.SetIntensity(intensity)
        # Neutral fill illuminates the modeled sides without tinting the actual art.
        light=self.vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetColor(1.,.97,.92);light.SetIntensity(1.15);light.SetPosition(0,-.8,3.);light.SetFocalPoint(0,0,0);self.renderer.AddLight(light);self.lights.append(light)
        for g in self.groups:
            parts=g.GetParts();parts.InitTraversal()
            while True:
                a=parts.GetNextProp3D()
                if a is None:break
                p=a.GetProperty()
                if p.GetLighting() and a.GetTexture() is None:
                    c=np.asarray(p.GetColor());p.SetColor(*np.minimum(.68,c*.75+.14));p.SetMetallic(min(.65,p.GetMetallic()));p.SetRoughness(max(.46,p.GetRoughness()))

    def __init_subsurface(self,regions):
        for j,rect in enumerate(regions):
            x0,y0,x1,y1=rect;w,h=self.sizes[j]
            xx,yy,zz=raised_surface(rect);rows,cols=xx.shape;scale=h/(y1-y0)
            vertices=np.stack(((xx-(x0+x1)/2)*scale,((y0+y1)/2-yy)*scale,zz*scale),axis=-1).reshape(-1,3)
            uv=np.stack(((xx-x0)/(x1-x0),1-(yy-y0)/(y1-y0)),axis=-1).reshape(-1,2)
            base=(np.arange(rows-1)[:,None]*cols+np.arange(cols-1)[None,:]).ravel()
            quads=np.stack((base,base+cols,base+cols+1,base+1),axis=1).astype(np.int64)
            vtk=self.vtk;pts=vtk.vtkPoints();pts.SetData(self.to_vtk(np.ascontiguousarray(vertices),deep=True));cells=vtk.vtkCellArray()
            from vtk.util.numpy_support import numpy_to_vtkIdTypeArray
            offsets=np.arange(0,4*len(quads)+1,4,dtype=np.int64);cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),numpy_to_vtkIdTypeArray(quads.ravel(),deep=True))
            poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells);tex=self.to_vtk(np.ascontiguousarray(uv),deep=True);tex.SetName('UV');poly.GetPointData().SetTCoords(tex)
            parts=self.groups[j].GetParts();parts.InitTraversal();front=parts.GetNextProp3D();front.GetMapper().SetInputData(poly)



class LustreDirector(ChronicleDirector):
    def __init__(self,root,w,h,duration=30,fps=24,*,events=(),font_path=None,native=False):
        super().__init__(root,w,h,duration,fps,events=events,font_path=font_path,native=False)
        self.native=native
        if native:
            nw,nh=self.native_size;proxy=SimpleNamespace(w=nw,h=nh,aspect=self.aspect,plate=self.rgb,controls=[],iw=self.iw,ih=self.ih)
            try:self.module_mesh=LustreStage(proxy,MODULES);self.module_mesh.setup_reels(self.motion)
            except BaseException:self.close();raise


def main(argv=None):
    import argparse,json,time,tempfile
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('captures',type=Path);p.add_argument('output',type=Path);p.add_argument('--soundtrack',type=Path,required=True);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--native',action='store_true');p.add_argument('--font');a=p.parse_args(argv)
    w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    if a.output.exists():raise FileExistsError(a.output)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='lustre-') as td:
        audio=Path(td)/'opening.wav';events,gain,peak=opening_audio(a.soundtrack,audio);d=LustreDirector(a.captures,w,h,events=events,font_path=a.font,native=a.native)
        try:
            print(json.dumps({'events':len(events),'gain_db':gain,'clock':d.clock,'native_size':d.native_size if a.native else None}),flush=True);checked_export(d,a.output,soundtrack=audio)
        finally:d.close()
    print(json.dumps({'output':str(a.output),'elapsed':round(time.perf_counter()-t,2)}),flush=True)

if __name__=='__main__':main()
