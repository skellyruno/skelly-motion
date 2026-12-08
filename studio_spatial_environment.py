"""Bounded optical architecture from the recorded picture, never generated scenery."""
import cv2 as cv
import numpy as np


class Environment:
    def __init__(self,w,h):
        self.w=w;self.h=h;self.sw=min(w,480);self.sh=max(2,round(h*self.sw/w))
        self.x,self.y=np.meshgrid(np.linspace(-1,1,self.sw,dtype=np.float32),np.linspace(-1,1,self.sh,dtype=np.float32))

    def render(self,source,weights,ink,phase,motif,drive,bass):
        # Optical layers at a fixed bounded resolution, shared by every look.
        x,y=self.x,self.y;w,h=self.sw,self.sh
        small=cv.resize(source,(w,h),interpolation=cv.INTER_AREA)
        mirror=cv.flip(small,1);gray=cv.transform(small,np.array([[.0722,.7152,.2126]],np.float32))
        radius=np.sqrt((x*.84)**2+(y-.05)**2);angle=np.arctan2(y,x+.00001)
        drift=.20*np.sin(phase*2*np.pi+motif*.7)
        # Receding, soft perspective ribs; no false geometry behind the matte.
        box=np.maximum(np.abs(x)*.76,np.abs(y-.06));distance=np.log(np.maximum(box,.12))*4.5+drift
        ribs=np.exp(-((np.sin(distance*np.pi))/.18)**2)*np.clip((box-.24)*2,0,1)
        arch=np.exp(-((np.sqrt(x*x*.60+(y+.35)**2)-.78-.08*drift)/.045)**2)
        prism=np.exp(-((np.sin(8*x+2*y+drift+gray*3))/.22)**2)
        diagonal=np.exp(-((x+.54*y-.43*drift)/.075)**2)+.50*np.exp(-((x+.54*y+.68)/.12)**2)
        split=np.clip((np.abs(x)-.48)*9,0,1);reflection=cv.remap(mirror,((x+.025*np.sin(y*12+drift)+1)*.5*(w-1)).astype(np.float32),((y+1)*.5*(h-1)).astype(np.float32),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        halo=np.exp(-((radius-.65-.05*bass)/.045)**2)*(.72+.28*np.cos(angle*3+drift))
        fields=(ribs,arch,prism,diagonal,split,halo)
        # Motif reappears as a coherent change in geometry/lighting, not an
        # emblem recolor or another effect-only filter.
        field=np.zeros_like(gray)
        for j,value in enumerate(weights):
            if value>.001:field+=float(value)*fields[j]
        field=np.clip(field,0,1)
        # Stronger at structural beats but bounded in both space and time.
        texture=np.clip(.28*reflection+.30*gray[...,None]+np.asarray(ink,np.float32)*(.14+.50*field[...,None]),0,1)
        alpha=np.clip((.20+.50*field)*drive*(.75+.25*bass),0,.72)
        return cv.resize(texture,(self.w,self.h),interpolation=cv.INTER_LINEAR),cv.resize(alpha,(self.w,self.h),interpolation=cv.INTER_LINEAR)
