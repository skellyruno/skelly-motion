"""R5 modular product-film stage. Authored geometry, genuine capture textures.
The exploded rack is an editorial visualization, not a screenshot or a DSP proof.
"""
from bisect import bisect_right
from pathlib import Path
import math
import cv2
import numpy as np
from studio_product_director import Director, beat_clock, checked_export, soundtrack_beats
from studio_product_trailer import RACK_CAPTURE_HASHES, RACK_RELIEF, verified_asset, projection, ease

# All source coordinates are bound to the reviewed, exact-hash 1260x842 capture.
MODULES=((246,111,492,773),(498,111,743,773),(747,111,992,773),(997,111,1249,773))
SHOTS=(
 ('reel',1.5,'SKELL AUDIO','THE NOBLE ART OF SOUND'),
 ('assembly',2.0,'FOUR ELEMENTS','ONE RACK'),
 ('type',1.0,'SOUND / IN FORM','SKELLIERE'),
 ('detail',1.5,'DYNAMICS','OPTO C'),
 ('tone',1.5,'TONE','BELL 73'),
 ('reel',1.5,'ECHO','TAPE ECHO'),
 ('state',2.0,'TIME',''),
 ('motion',1.5,'MOTION','JET'),
 ('assembly',2.0,'BUILD YOUR CHAIN','MODULAR EFFECTS RACK'),
 ('hero',3.5,'SKELLIERE','THE NOBLE ART OF SOUND'),
)
QUAD=np.float32([[0,0],[1,0],[1,1],[0,1]])


def panel_geometry(w,h,aspect,index,phase,portrait=False,contract=False):
    """Project all modules in a single camera coordinate system, depth-sortable."""
    if not 0<=index<4 or not 0<=phase<=1:raise ValueError('invalid assembly position')
    p=ease(phase); spread=(1-p if contract else p)
    # A narrow, tall module, independently offset and staggered in depth.
    x=(index-1.5)*(.240+.064*spread); y=(index-1.5)*.047*spread
    z=(index-1.5)*.18*spread
    if portrait:
        x=(index%2-.5)*(.30+.045*spread); y=(index//2-.5)*(.73+.06*spread); z=(index%2-.5)*.08*spread
    a=.145/aspect; b=.395; pts=np.array([[-a,-b,0],[a,-b,0],[a,b,0],[-a,b,0]],float)
    angle=(index-1.5)*.30*spread
    pts[:,0],pts[:,2]=pts[:,0]*math.cos(angle),-pts[:,0]*math.sin(angle)
    pts+=np.array([x+.5,y+.5,z])
    yaw=(-.43+.78*p) if not contract else (.36-.36*p)
    zoom=(.94 if portrait else .86)*(1-.06*spread)
    anchor=(.50,.36 if portrait else .45)
    q=projection(pts,w,h,aspect,(.5,.5),zoom,yaw,-.09+.14*p,-.035*(1-p),anchor)
    back=projection(pts+[0,0,.085],w,h,aspect,(.5,.5),zoom,yaw,-.09+.14*p,-.035*(1-p),anchor)
    return q,back,z-x*math.sin(yaw)


class AssemblyDirector(Director):
    def __init__(self,root,w,h,duration=15,fps=24,*,beats=(),font_path=None,mesh_macros=False):
        root=Path(root)
        for name,digest in RACK_CAPTURE_HASHES.items():verified_asset(root,{'file':name,'sha256':digest})
        super().__init__(root/'approved_studio.png',w,h,duration,fps,beats=beats,font_path=font_path,
            relief=RACK_RELIEF,motion=[root/f'motion/tape-motion-{i}.png' for i in range(28)],
            states=[root/'echo_sync_readout.png',root/'echo_slapback_readout.png'],state_labels=('1/8 D','120 ms'),mesh_macros=False)
        self.story=SHOTS;self.clock=beat_clock(SHOTS,duration,fps,beats);self.edges=[b for _,b in self.clock]
        if (self.iw,self.ih)!=(1260,842):raise ValueError('reviewed rack dimensions required')
        self.modules=[self.rgb[y0:y1,x0:x1].copy() for x0,y0,x1,y1 in MODULES]
        self.module_mesh=None
        if mesh_macros:
            from studio_product_module_stage import ModuleStage
            try:self.module_mesh=ModuleStage(self,MODULES)
            except BaseException:
                super().close();raise
        self.macro_specs={'detail':(0,(.50,.28),.33,-.48),'tone':(1,(.38,.30),.31,.44),'motion':(3,(.50,.43),.40,-.38)}
        # Small fields only; resize the lighting map at the final output size.
        yy,xx=self.smallxy[1],self.smallxy[0]
        self.stage_bg=np.uint8(np.clip(np.array([4.,7.,9.])+np.exp(-((xx-.51)**2*5+(yy-.38)**2*8))[:,:,None]*[13,26,25],0,255))
        self.stage_bg=cv2.resize(self.stage_bg,(w,h),interpolation=cv2.INTER_LINEAR)

    def close(self):
        try:
            if getattr(self,'module_mesh',None) is not None:self.module_mesh.close()
        finally:super().close()

    def warp(self,frame,source,quad):
        sh,sw=source.shape[:2];mat=cv2.getPerspectiveTransform(QUAD*np.float32([sw-1,sh-1]),quad)
        cv2.warpPerspective(source,mat,(self.w,self.h),dst=frame,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)

    def slab(self,frame,source,q,back,shade=1.):
        # One geometric enclosure per panel, not a single extruded rack screenshot.
        for i,col in enumerate(((78,83,77),(40,46,43),(17,23,22),(53,62,57))):
            j=(i+1)%4;cv2.fillConvexPoly(frame,np.int32([q[i],q[j],back[j],back[i]]),col,cv2.LINE_AA)
        if shade!=1.:source=cv2.convertScaleAbs(source,alpha=shade)
        self.warp(frame,source,q)
        cv2.polylines(frame,[np.int32(q)],True,(104,117,105),1,cv2.LINE_AA)

    def typography(self,out,text,sub,u,layout):
        w,h=self.w,self.h; p=ease(min(1.,u/.22));portrait=self.portrait
        if layout=='title':
            lines=text.split(' / ');y=h*.30;ht=h*.21;mw=w*.88
            for i,line in enumerate(lines):
                g=self.graphic(line,round(ht),round(mw),outline=i==0)
                self.place(out,g,(w-g.shape[1])/2+(1-p)*w*.06*(1 if i else -1),y,p);y+=g.shape[0]+h*.018
            small=self.graphic(sub,round(h*.032),round(w*.82),small=True);self.place(out,small,(w-small.shape[1])/2,y+h*.04,p)
            return
        if layout=='hero': x,y,ht,mw=w*.5,h*(.61 if portrait else .84),h*(.105 if portrait else .09),w*.90;align='center'
        elif layout=='assembly':x,y,ht,mw=w*.5,h*(.73 if portrait else .82),h*.075,w*.92;align='center'
        elif layout=='right' and not portrait:x,y,ht,mw=w*.94,h*.67,h*.14,w*.40;align='right'
        elif portrait:x,y,ht,mw=w*.06,h*.72,h*.09,w*.88;align='left'
        else:x,y,ht,mw=w*.055,h*.68,h*.145,w*.43;align='left'
        if text:
            g=self.graphic(text,round(ht),round(mw));gx=x-(g.shape[1]/2 if align=='center' else g.shape[1] if align=='right' else 0)
            self.place(out,g,gx,y+(1-p)*h*.04,p);y+=g.shape[0]+h*.018
        if sub:
            g=self.graphic(sub,round(h*.032),round(mw),small=True);gx=x-(g.shape[1]/2 if align=='center' else g.shape[1] if align=='right' else 0)
            self.place(out,g,gx,min(y,h-g.shape[0]-h*.035),p)

    def render(self,i):
        if not 0<=i<self.edges[-1]:raise IndexError('frame outside film')
        k=bisect_right(self.edges,i);a,b=self.clock[k];u=(i-a)/max(1,b-a-1);p=ease(u)
        mode,_,title,sub=self.story[k];w,h=self.w,self.h;out=self.stage_bg.copy();layout='left'
        if mode=='assembly':
            if self.module_mesh is not None:out=self.module_mesh.render_assembly(u,k==8)
            else:
                order=[(*panel_geometry(w,h,self.aspect,j,u,self.portrait,k==8),j) for j in range(4)]
                for q,back,depth,j in sorted(order,key=lambda v:-v[2]):
                    sweep=.78+.22*math.exp(-((j-3*p)/1.45)**2)
                    self.slab(out,self.modules[j],q,back,sweep)
            layout='assembly'
        elif mode=='hero':
            anchor=(.5,.38 if self.portrait else .435);z=(.74 if not self.portrait else .95)*(.92+.08*p)
            q=projection(np.c_[QUAD,np.zeros(4)],w,h,self.aspect,(.5,.5),z,-.23*(1-p),.07*(1-p),0,anchor)
            back=projection(np.c_[QUAD,np.full(4,.06)],w,h,self.aspect,(.5,.5),z,-.23*(1-p),.07*(1-p),0,anchor)
            self.slab(out,self.rgb,q,back);layout='hero'
        elif mode=='type':
            layout='title'
        elif mode=='reel':
            source=self.motion[min(len(self.motion)-1,int(u*len(self.motion)))];sh,sw=source.shape[:2]
            anchor=(.5,.37) if self.portrait else ((.53,.46) if k==0 else (.35,.43));zoom=(1.32 if self.portrait else 1.43)*(1.04-.12*p)
            q=projection(np.c_[QUAD,np.zeros(4)],w,h,sw/sh,(.5,.5),zoom,.34*(1-p),-.10,.04*(1-p),anchor)
            self.warp(out,source,q);layout='right' if k else 'left'
        elif mode=='state':
            j=min(1,int(u*2));sub=self.state_labels[j];source=self.states[j]
            focus=(.449,.52);anchor=(.50,.34) if self.portrait else (.72,.37);z=4.0 if not self.portrait else 4.8
            x0,y0,x1,y1=(round(v*d) for v,d in zip(self.state_roi,(self.iw,self.ih,self.iw,self.ih)))
            pts=np.array([[x0/self.iw,y0/self.ih,0],[x1/self.iw,y0/self.ih,0],[x1/self.iw,y1/self.ih,0],[x0/self.iw,y1/self.ih,0]])
            q=projection(pts,w,h,self.aspect,focus,z,-.20*(1-p),.07,0,anchor)
            self.warp(out,source[y0:y1,x0:x1],q)
        else:
            j,focus,lens,yaw=self.macro_specs[mode];right=mode=='tone';layout='right' if right else 'left'
            anchor=(.5,.37) if self.portrait else (.31 if right else .72,.40)
            lens*=1.10 if self.portrait else 1.
            if self.module_mesh is not None:
                out=self.module_mesh.render_detail(j,focus,u,anchor,lens,yaw)
            else:
                source=self.modules[j];sh,sw=source.shape[:2];aspect=sw/sh;zoom=.78*h/(lens*(1+.13*p)*min(w/aspect,h))
                q=projection(np.c_[QUAD,np.zeros(4)],w,h,aspect,focus,zoom,yaw*(1-.65*p),.11*(1-p),0,anchor)
                back=projection(np.c_[QUAD,np.full(4,.10/.78)],w,h,aspect,focus,zoom,yaw*(1-.65*p),.11*(1-p),0,anchor)
                self.slab(out,source,q,back)
        # Grade toward the selected focal region, preserve the distinct printed panel colors.
        if mode not in ('assembly','hero','type'):
            x,y=self.smallxy; lane=np.clip((y-.53)/.37,0,1) if self.portrait else np.clip((x-.53)/.43,0,1) if layout=='right' else np.clip((.50-x)/.42,0,1)
            field=np.clip((.60+.51*np.exp(-((x-(.32 if layout=='right' else .72))**2*5+(y-.36)**2*3)))*(1-.86*lane),0,1.15)
            grade=cv2.resize(np.uint8(field*128),(w,h));out=cv2.multiply(out,cv2.merge((grade,grade,grade)),scale=1/128)
        self.typography(out,title,sub,u,layout)
        return out


def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path);p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape');p.add_argument('--preview',action='store_true');p.add_argument('--duration',type=int,choices=(15,30,60),default=15);p.add_argument('--fps',type=int,choices=(24,30,60),default=24);p.add_argument('--soundtrack',type=Path);p.add_argument('--font');p.add_argument('--mesh-macros',action='store_true')
    a=p.parse_args(argv);w,h={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}[a.format];w,h=(w//2,h//2) if a.preview else (w,h)
    beats,_=soundtrack_beats(a.soundtrack,a.duration) if a.soundtrack else ([],{})
    t=AssemblyDirector(a.capture_dir,w,h,a.duration,a.fps,beats=beats,font_path=a.font,mesh_macros=a.mesh_macros)
    try:checked_export(t,a.output,soundtrack=a.soundtrack)
    finally:t.close()

if __name__=='__main__':main()
