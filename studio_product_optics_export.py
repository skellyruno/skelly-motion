"""Resumable, provenance-bound optical scene replacement for an approved product film."""
import argparse
import hashlib
import json
import math
import os
import platform
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from studio_product_optics import OpticsDirector, TurnedMetal
from studio_product_chronicle import opening_audio
from studio_product_shot_update import check_clock, digest, update_shots


class FastTurnedMetal(TurnedMetal):
    """Same analytical material as R13, without large vector intermediates."""
    def render(self, yaw, pitch, rotation=0.):
        if not all(math.isfinite(t) and abs(t)<=1.25 for t in (yaw,pitch)) or not math.isfinite(rotation):
            raise ValueError('invalid view angles')
        v=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),math.cos(yaw)*math.cos(pitch)],np.float32)
        a=math.radians(rotation);c,s=math.cos(a),math.sin(a)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1]],np.float32);v=rot.T@v
        nx,ny,nz=self.n[:,:,0],self.n[:,:,1],self.n[:,:,2]
        ndv=np.clip(nx*v[0]+ny*v[1]+nz*v[2],0,1)
        rx=2*ndv*nx-v[0];ry=2*ndv*ny-v[1];rz=2*ndv*nz-v[2]
        radiance=np.full(self.r.shape,.065,np.float32)
        for direction,power,spread in (((-.42,.33,.845),.75,8),((.50,-.37,.783),.38,12),((.03,.83,.56),.22,18)):
            l=rot.T@np.array(direction,np.float32);l/=np.linalg.norm(l)
            radiance+=power*np.exp(spread*(rx*l[0]+ry*l[1]+rz*l[2]-1))
        r=self.r;rad=radiance*(.78+.22*(1-ndv)**5)*(1-.35*np.exp(-((r-.36)/.08)**2))
        rad+=.18*np.exp(-((r-.986)/.017)**2)+self.grain
        rgb=np.clip(rad[:,:,None]*np.array([1.,.85,.66],np.float32),0,1)
        rgb=np.where(rgb<=.0031308,12.92*rgb,1.055*np.maximum(rgb,0)**(1/2.4)-.055)
        return np.uint8(np.clip(np.round(rgb*255),0,255))


class FrameCache:
    """Lossless RGB cache; identity binds render inputs, each payload has its own digest.

    Cache corruption is treated as a miss. Never publish a partial target film.
    The caller supplies the complete render identity, not merely a project name.
    """
    def __init__(self, root, identity, w, h, n):
        if not all(type(x)==int and x>0 for x in (w,h,n)) or w*h>3840*2160 or n>3600:
            raise ValueError('invalid cache geometry')
        key=hashlib.sha256(json.dumps([identity,w,h,n],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        self.path=Path(root)/key;self.path.mkdir(parents=True,exist_ok=True)
        self.w,self.h,self.n=w,h,n;self.size=w*h*3;self.hits=self.misses=0

    def get(self,i,render):
        if type(i)!=int or not 0<=i<self.n:raise IndexError('frame outside cache')
        p=self.path/f'{i:06d}.rgb'
        try:
            with p.open('rb') as f:header=f.read(32);raw=f.read(self.size+1)
            if len(raw)==self.size and hashlib.sha256(raw).digest()==header:
                self.hits+=1;return np.frombuffer(raw,np.uint8).reshape(self.h,self.w,3).copy()
        except FileNotFoundError:pass
        frame=render(i)
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.shape!=(self.h,self.w,3):
            raise ValueError('invalid render cache frame')
        raw=np.ascontiguousarray(frame).tobytes();tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path,delete=False) as f:
                tmp=Path(f.name);f.write(hashlib.sha256(raw).digest());f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
        self.misses+=1;return frame


def render_identity(base, clock, shots, captures, art, hires, soundtrack, native_limit, director):
    import PIL, vtk
    source=Path(__file__).resolve().parent
    # Conservatively invalidate on any product renderer change or capture change.
    files=sorted(source.glob('studio_product_*.py'))+[source/'studio_beat.py']
    capture_files=sorted(Path(captures).rglob('*.png'))
    return {'base':digest(base),'clock':clock,'shots':sorted(shots),'native_limit':native_limit,
            'source':[(p.name,digest(p)) for p in files],
            'captures':[(str(p.relative_to(captures)),digest(p)) for p in capture_files],
            'art':digest(art),'hires':digest(hires) if hires else None,'soundtrack':digest(soundtrack),
            'runtime':[platform.platform(),np.__version__,cv2.__version__,PIL.__version__,vtk.vtkVersion.GetVTKVersion(),director.module_mesh.capabilities()],
            'environment':{k:os.environ.get(k) for k in ('LP_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VTK_DEFAULT_OPENGL_WINDOW','LIBGL_ALWAYS_SOFTWARE')}}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('captures','base','output'):p.add_argument(name,type=Path)
    for name in ('art','soundtrack','clock','cache'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--hires',type=Path);p.add_argument('--base-sha',required=True)
    p.add_argument('--shots',nargs='+',type=int,required=True);p.add_argument('--native-limit',type=int,choices=(960,1280,1920,3840),default=960)
    p.add_argument('--warm-only',action='store_true');a=p.parse_args(argv)
    from studio_product_shot_update import probe
    if a.output.exists():raise FileExistsError(a.output)
    if digest(a.base)!=a.base_sha:raise ValueError('base film digest mismatch')
    v,_=probe(a.base,'ffprobe');w,h,n=int(v['width']),int(v['height']),int(v['nb_read_frames'])
    clock=check_clock(json.loads(a.clock.read_text()),n)
    if not a.shots or len(set(a.shots))!=len(a.shots) or any(not 0<=s<len(clock) for s in a.shots):raise ValueError('invalid shot selection')
    with tempfile.TemporaryDirectory() as td:
        events,_,_=opening_audio(a.soundtrack,Path(td)/'opening.wav')
        d=OpticsDirector(a.captures,w,h,art=a.art,events=events,native_limit=a.native_limit,hires=a.hires)
        try:
            if check_clock(d.clock,n)!=clock:raise ValueError('base and new shot clocks differ')
            d.module_mesh.turned=FastTurnedMetal();d.module_mesh.view_key=None
            key=render_identity(a.base,clock,a.shots,a.captures,a.art,a.hires,a.soundtrack,a.native_limit,d)
            cache=FrameCache(a.cache,key,w,h,n)
            for s in a.shots:
                for i in range(*clock[s]):cache.get(i,d.render)
                print(json.dumps({'completed_shot':s,'rendered':cache.misses,'reused':cache.hits}),flush=True)
            if not a.warm_only:
                proxy=SimpleNamespace(w=w,h=h,fps=d.fps,edges=d.edges,clock=d.clock,render=lambda i:cache.get(i,d.render))
                update_shots(proxy,a.base,a.output,base_sha=a.base_sha,base_clock=clock,shots=a.shots)
                print(json.dumps({'output':str(a.output),'rendered':cache.misses,'reused':cache.hits}),flush=True)
        finally:d.close()


if __name__=='__main__':main()
