"""Fast, shot-based product films from actual Quick4 captures. Editorial geometry only.

No invented parameter values. The authored control relief projects the original face
pixels onto a raised plane and renders geometric side walls; no simulated DSP.
"""
import math
from pathlib import Path
from collections import OrderedDict
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Coordinates are normalized to the specific, reviewed 1260x842 rack capture.
# A different revision/layout must supply its own geometry rather than reuse these.
RACK_CAPTURE_SHA256 = "c3922e302126ca2ab41d1efaad2d35dd26a018aa51d44614eb6fa55feaedebd3"
RACK_CAPTURE_HASHES = {'approved_studio.png': 'c3922e302126ca2ab41d1efaad2d35dd26a018aa51d44614eb6fa55feaedebd3', 'echo_sync_readout.png': '8cdd7284ce8613c28947f909498c6b974aa968bc5621d8f479a502eb874ceb84', 'echo_slapback_readout.png': 'f59aa8317e6ab588a45bd930427307aac4e959e46d3c3889c5ad1bebab3abe8d', 'motion/tape-motion-0.png': '826e21f9311a8d049a9622a8d552283f7719495b6114beb45ac8b540ba6d29f1', 'motion/tape-motion-1.png': 'fb41a8ac0771e89542314ff7b640d8d8ad8ef4fb4c3725a42627162a672a9bf3', 'motion/tape-motion-2.png': '3720f237875bd55169045c0057ee852ad333e5da2a89bc6ad6af1ea6183aa877', 'motion/tape-motion-3.png': '105f3639145b88927f93038e8ef13e22dd4c3dd142f5d7b76c754be4800f4358', 'motion/tape-motion-4.png': 'dfc2107a117f893a1229394375cd4366651ae0d47a0dbb606d8ecec159f0db3b', 'motion/tape-motion-5.png': '893dc06480f10d54e09c360fcf83e95059184d7282f0b506ca5ef27b6c40b59c', 'motion/tape-motion-6.png': '73605828c99881467eb515193f96d021b798d20550e06178f74a43c832f9e6d6', 'motion/tape-motion-7.png': '7fe5d2acd3e3579f0857152196ca118b218ddf64d30341fb0a1e9123fa632464', 'motion/tape-motion-8.png': '7801eb052e1fa9cc8cd68a7bdceb4870365b3cf87789f95d6cf0919b23c3b197', 'motion/tape-motion-9.png': '1d2c9e0a10574c1dbf9dc67e2643cf3fcb3785bddaa37e36bfb76caa9400bc97', 'motion/tape-motion-10.png': '99cdce98c0cd9de1c255945a029f8c15cf8eac3c0fdcad97f9533168ebc2cf88', 'motion/tape-motion-11.png': 'f728db515d7fbaa41de6ba06cd94a8bbb4550970ad1bbf2dd722997e149f6763', 'motion/tape-motion-12.png': 'ef898208b0cc397cb3bf3751abc7b49e602bf3997cf8c03a67d95f0a8004d5eb', 'motion/tape-motion-13.png': '1ee112a6fe8471a893061c843a6edb2389ceca81f7d67dc216fa1f368868404f', 'motion/tape-motion-14.png': 'a58437e81e861227291cd4afda2a82cb11e5757dbdd8e33db991e5adcee48f95', 'motion/tape-motion-15.png': '2451cbaeb9d6062efbe5344676dc4fd155b204d4aa581e92e6e8056edfeca3f3', 'motion/tape-motion-16.png': 'bf8099e4f9b9c87d8891af3f554c482b40702f295da7ddfa6b085c45d8da649e', 'motion/tape-motion-17.png': 'bc1a4bd226e4e0883e125c2ffa0157a75918bde9813a5d89b966824a7360e713', 'motion/tape-motion-18.png': '66310314a21e2bdba717f80194b7b24c619d8a54ebbb453a766d9e0b9b1c1a9e', 'motion/tape-motion-19.png': '6dfd1c83544e17a5c8f6019ce9b195e3ac28d5c98f65b3e1f7db67c2448c0881', 'motion/tape-motion-20.png': '7d13e4c444a44769c8c7f13fae78fd9bbc7194ed5b09871c94c14b2f7e35dc04', 'motion/tape-motion-21.png': '8b9ee312c006cf4fdcb72a84f2ecf28fbef7a5252f98c982c74196e479f0adeb', 'motion/tape-motion-22.png': '937123e41fa14bae6dd05b7278efab50292403934fa9abbfcdf1f6ea6410f44b', 'motion/tape-motion-23.png': 'a38b89a1b143d63d9e5f0c01d790f7093e6307ee25f1d35bb57d290734de4f12', 'motion/tape-motion-24.png': 'd342ec07290da8c6d6dc10055973c4d53739a6e40099fc27fe0ac20a7abeca5c', 'motion/tape-motion-25.png': 'd342ec07290da8c6d6dc10055973c4d53739a6e40099fc27fe0ac20a7abeca5c', 'motion/tape-motion-26.png': 'd342ec07290da8c6d6dc10055973c4d53739a6e40099fc27fe0ac20a7abeca5c', 'motion/tape-motion-27.png': 'd342ec07290da8c6d6dc10055973c4d53739a6e40099fc27fe0ac20a7abeca5c'}
RACK_SHOTS = (
    ('intro', 1.5, (.68,.33), 3.7, -.30, 'SKELL AUDIO', 'THE NOBLE ART OF SOUND'),
    ('reels', 2.0, (.69,.34), 3.8, .29, 'TAPE ECHO', '01 / SPACE'),
    ('knobs', 2.0, (.49,.51), 3.4, -.30, 'TIME', '02 / CONTROL'),
    ('meter', 2.0, (.30,.34), 3.5, .26, 'DYNAMICS', '03 / SHAPE'),
    ('eq', 2.0, (.45,.40), 3.5, -.26, 'TONE', '04 / SCULPT'),
    ('jet', 2.0, (.87,.45), 3.0, .24, 'MOVEMENT', '05 / MODULATE'),
    ('hero', 3.5, (.5,.5), .78, -.14, 'SKELLIERE', 'RACK / SKELL AUDIO'),
)
RACK_RELIEF = ((.646,.521,.027),(.734,.521,.027),(.646,.714,.027),(.734,.714,.027),(.447,.337,.030),(.447,.491,.030),(.447,.642,.030),(.447,.796,.030),(.25,.521,.027),(.338,.521,.027),(.25,.679,.027),(.338,.679,.027),(.843,.55,.027),(.93,.55,.027))


def ease(x):
    x=max(0.,min(1.,x)); return x*x*(3-2*x)


def shot_clock(shots, duration, fps):
    if not (math.isfinite(duration) and 1 <= duration <= 60 and 1 <= fps <= 60 and int(fps)==fps):
        raise ValueError('invalid trailer clock')
    if not shots or len(shots)>64 or any(not math.isfinite(s[1]) or s[1]<=0 for s in shots):
        raise ValueError('invalid shots')
    n=round(duration*fps); total=sum(s[1] for s in shots); edges=[0]
    for s in shots:
        edges.append(round(n*sum(x[1] for x in shots[:len(edges)])/total))
    if any(b<=a for a,b in zip(edges,edges[1:])): raise ValueError('shot too short')
    return tuple(zip(edges[:-1],edges[1:]))


def projection(points, w, h, aspect, focus, zoom, yaw, pitch, roll, anchor):
    """Rigid perspective projection; z<0 is raised above the faceplate."""
    p=np.asarray(points,np.float64).copy();p[:,0]=(p[:,0]-focus[0])*aspect;p[:,1]-=focus[1]
    x,y,z=p.T; X=x*math.cos(yaw)+z*math.sin(yaw);Z=-x*math.sin(yaw)+z*math.cos(yaw)
    Y=y*math.cos(pitch)-Z*math.sin(pitch);Z=y*math.sin(pitch)+Z*math.cos(pitch)
    X,Y=X*math.cos(roll)-Y*math.sin(roll),X*math.sin(roll)+Y*math.cos(roll)
    d=5*max(1.,aspect);s=min(w/aspect,h)*zoom
    return np.column_stack((w*anchor[0]+s*d*X/(d+Z),h*anchor[1]+s*d*Y/(d+Z))).astype(np.float32)


class Trailer:
    def __init__(self, capture, w, h, duration=15, fps=24, *, shots=RACK_SHOTS, relief=(), font_path=None, motion=(), states=(), state_labels=(), state_roi=(.395,.13,.587,.91), reel_roi=(.59,.26,.79,.45), intro_roi=(.54,.20,.84,.50)):
        if not (128<=w<=3840 and 128<=h<=3840 and w*h<=3840*2160 and w%2==h%2==0):raise ValueError('invalid canvas')
        self.w,self.h,self.duration,self.fps=w,h,duration,fps;self.shots=tuple(shots);self.clock=shot_clock(self.shots,duration,fps)
        for mode,_,focus,zoom,yaw,title,sub in self.shots:
            if mode not in ('intro','reels','knobs','meter','eq','jet','hero','macro') or len(focus)!=2 or not all(math.isfinite(v) and 0<=v<=1 for v in focus) or not math.isfinite(zoom) or not .1<=zoom<=5 or not math.isfinite(yaw) or abs(yaw)>.65 or any(not isinstance(v,str) or len(v)>80 or any(ord(c)<32 for c in v) for v in (title,sub)):
                raise ValueError('invalid shot profile')
        with Image.open(capture) as im:
            if im.width*im.height>12_000_000:raise ValueError('capture too large')
            self.rgb=np.asarray(im.convert('RGB')).copy()
        self.ih,self.iw=self.rgb.shape[:2];self.aspect=self.iw/self.ih
        self.motion=[];self.states=[];self.state_labels=tuple(state_labels)
        self.state_roi,self.reel_roi,self.intro_roi=map(tuple,(state_roi,reel_roi,intro_roi))
        for roi in (self.state_roi,self.reel_roi,self.intro_roi):
            if len(roi)!=4 or not all(math.isfinite(v) for v in roi) or not (0<=roi[0]<roi[2]<=1 and 0<=roi[1]<roi[3]<=1):raise ValueError('invalid capture ROI')
        if self.state_labels and len(self.state_labels)!=len(states):raise ValueError('state label count mismatch')
        if len(motion)>120 or len(states)>8:raise ValueError('too many capture samples')
        for path in motion:
            with Image.open(path) as im:
                if im.width*im.height>1_000_000:raise ValueError('motion sample too large')
                self.motion.append(np.asarray(im.convert('RGB')).copy())
                if sum(m.nbytes for m in self.motion)>96_000_000:raise ValueError('motion decode budget exceeded')
        if self.motion and any(m.shape!=self.motion[0].shape for m in self.motion):raise ValueError('motion dimensions differ')
        for path in states:
            with Image.open(path) as im:
                if im.size!=(self.iw,self.ih):raise ValueError('state dimensions differ')
                self.states.append(np.asarray(im.convert('RGB')).copy())
                if sum(m.nbytes for m in self.states)>96_000_000:raise ValueError('state decode budget exceeded')
        self.plate=self.rgb.copy();self.controls=[];mask=np.zeros((self.ih,self.iw),np.uint8)
        if len(relief)>80:raise ValueError('too many controls')
        for x,y,r in relief:
            if not all(math.isfinite(v) for v in (x,y,r)) or not (0<r<.12 and r<x<1-r and r<y<1-r):raise ValueError('invalid relief')
            cx,cy,rr=round(x*self.iw),round(y*self.ih),round(r*self.iw)
            if min(cx-rr,cy-rr,self.iw-cx-rr,self.ih-cy-rr)<1:raise ValueError('control outside capture')
            if np.any(mask[cy-rr:cy+rr+1,cx-rr:cx+rr+1]):raise ValueError('overlapping control regions')
            crop=self.rgb[cy-rr:cy+rr+1,cx-rr:cx+rr+1].copy();a=np.zeros(crop.shape[:2],np.uint8);cv2.circle(a,(rr,rr),rr,255,-1,lineType=cv2.LINE_AA)
            cv2.circle(mask,(cx,cy),rr,255,-1)
            self.controls.append((x,y,r,rr,crop,a))
        if self.controls:self.plate=cv2.inpaint(self.rgb,mask,3,cv2.INPAINT_TELEA)
        self.font_path=font_path; self._titles=OrderedDict(); yy,xx=np.mgrid[:h,:w].astype(np.float32);xx/=w;yy/=h
        light=np.exp(-((xx-.64)**2*6+(yy-.36)**2*5));vign=np.clip(1.03-((xx-.5)**2+(yy-.5)**2)*.9,.62,1)
        self.bg=np.uint8((np.array([7,10,10],np.float32)+light[:,:,None]*[16,23,15])*vign[:,:,None])
        self.vign=np.uint8(vign*255);self.xx=xx;self.yy=yy
        self.src_quad=np.float32([[0,0],[self.iw-1,0],[self.iw-1,self.ih-1],[0,self.ih-1]])

    def title(self,text,size,sub=False):
        key=(text,size,sub)
        if key in self._titles:
            self._titles.move_to_end(key);return self._titles[key]
        maxw=round(self.w*.88);size=max(9,size)
        for n in range(size,8,-1):
            try:f=ImageFont.truetype(self.font_path or 'DejaVuSans-Bold.ttf',n)
            except OSError:f=ImageFont.load_default(size=n)
            b=f.getbbox(text);tw,th=b[2]-b[0],b[3]-b[1]
            if tw<=maxw:break
        im=Image.new('RGBA',(max(1,tw+12),max(1,th+12)));d=ImageDraw.Draw(im)
        d.text((6-b[0],6-b[1]),text,font=f,fill=(192,207,182,255) if sub else (248,244,230,255),stroke_width=0)
        self._titles[key]=np.asarray(im).copy()
        if len(self._titles)>64:self._titles.popitem(last=False)
        return self._titles[key]

    def place(self,frame,im,x,y,opacity=1.):
        x=int(x);y=int(y);h,w=im.shape[:2];x0=max(0,x);y0=max(0,y);x1=min(self.w,x+w);y1=min(self.h,y+h)
        if x1<=x0 or y1<=y0:return
        tile=im[y0-y:y1-y,x0-x:x1-x];a=tile[:,:,3:4].astype(np.float32)*(opacity/255)
        dst=frame[y0:y1,x0:x1];dst[:]=np.uint8(dst*(1-a)+tile[:,:,:3]*a)

    def render(self,frame_index):
        if not 0<=frame_index<self.clock[-1][1]:raise IndexError('frame outside trailer')
        k=next(i for i,(a,b) in enumerate(self.clock) if a<=frame_index<b);a,b=self.clock[k];u=(frame_index-a)/max(1,b-a-1);p=ease(u)
        mode,_,focus,zoom,yaw,title,sub=self.shots[k];hero=mode=='hero';intro=mode=='intro';portrait=self.h>self.w
        w,h=self.w,self.h;anchor=(.50,.44 if portrait else .40) if hero else ((.50,.40) if portrait else (.68,.43))
        z=zoom*(1.06-.12*p) if not hero else zoom*(.86+.14*p)
        if portrait:z*=1.16 if hero else 1.50
        angle=yaw*(1-.55*p) if not hero else yaw*(1-p)
        def proj(pts):return projection(pts,w,h,self.aspect,focus,z,angle,.095*(1-p),-.035*(1-p),anchor)
        corners=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]])
        front=proj(corners);back=proj(corners+np.array([0,0,.055]));out=self.bg.copy()
        if hero:
            for i,col in enumerate(((63,64,53),(32,34,30),(20,23,19),(52,54,46))):
                j=(i+1)%4;cv2.fillConvexPoly(out,np.int32([front[i],front[j],back[j],back[i]]),col,lineType=cv2.LINE_AA)
        H=cv2.getPerspectiveTransform(self.src_quad,front);src=self.rgb if hero else self.plate
        state_shot=mode=='knobs' and bool(self.states)
        if state_shot:
            state=self.states[min(len(self.states)-1,int(u*len(self.states)))];x0,y0,x1,y1=(round(v*d) for v,d in zip(self.state_roi,(self.iw,self.ih,self.iw,self.ih)))
            if x1-x0<2 or y1-y0<2:raise ValueError('state ROI too small')
            src=state[y0:y1,x0:x1];sh,sw=src.shape[:2]
            H=cv2.getPerspectiveTransform(np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]]),proj([[x0/self.iw,y0/self.ih,0],[x1/self.iw,y0/self.ih,0],[x1/self.iw,y1/self.ih,0],[x0/self.iw,y1/self.ih,0]]))
            if self.state_labels:sub=self.state_labels[min(len(self.states)-1,int(u*len(self.states)))]
        reel_shot=mode in ('reels','intro') and bool(self.motion)
        if reel_shot:
            sample=self.motion[min(len(self.motion)-1,int(u*len(self.motion)))];mh,mw=sample.shape[:2]
            # A genuine ordered capture sequence; the timing is editorial, not an inferred DSP clock.
            box=np.float32([[0,0],[mw-1,0],[mw-1,mh-1],[0,mh-1]])
            x0,y0,x1,y1=self.intro_roi if intro else self.reel_roi
            frame_quad=proj([[x0,y0,0],[x1,y0,0],[x1,y1,0],[x0,y1,0]])
            cv2.warpPerspective(sample,cv2.getPerspectiveTransform(box,frame_quad),(w,h),dst=out,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        else:
            cv2.warpPerspective(src,H,(w,h),dst=out,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        if not hero and not state_shot and not reel_shot:
            for x,y,r,rr,crop,alpha in self.controls:
                ry=r*self.aspect;depth=.022
                q=proj([[x-r,y-ry,-depth],[x+r,y-ry,-depth],[x+r,y+ry,-depth],[x-r,y+ry,-depth]])
                if q[:,0].max()<0 or q[:,0].min()>=w or q[:,1].max()<0 or q[:,1].min()>=h:continue
                theta=np.linspace(0,2*np.pi,33);ring=np.column_stack((x+r*np.cos(theta),y+ry*np.sin(theta),np.zeros_like(theta)))
                bot=proj(ring);top=proj(ring-[0,0,depth]);
                for i in range(32):
                    c=int(38+42*max(0,math.cos(theta[i]+1.2)));cv2.fillConvexPoly(out,np.int32([bot[i],bot[i+1],top[i+1],top[i]]),(c,c-3,c-9),lineType=cv2.LINE_AA)
                lo=np.maximum(np.floor(q.min(0)).astype(int)-1,0);hi=np.minimum(np.ceil(q.max(0)).astype(int)+2,[w,h]);rw,rh=hi-lo
                if rw<=0 or rh<=0:continue
                m=cv2.getPerspectiveTransform(np.float32([[0,0],[2*rr,0],[2*rr,2*rr],[0,2*rr]]),q-lo.astype(np.float32))
                rgba=np.dstack((crop,alpha));tile=cv2.warpPerspective(rgba,m,(int(rw),int(rh)),flags=cv2.INTER_LINEAR);self.place(out,tile,*lo)
        # Directional light falloff and a dark type lane; do not alter control readouts.
        if hero:shade=self.vign
        else:
            lane=np.clip((self.yy-.60)/.38,0,1) if portrait else np.clip((.60-self.xx)/.56,0,1);spot=np.exp(-((self.xx-(.63+.10*p))**2*3+(self.yy-.32)**2*2));shade=np.uint8(np.clip((.42+.58*spot)*(1-.76*lane),0,1)*255)
        out=cv2.multiply(out,cv2.merge((shade,shade,shade)),scale=1/255)
        if intro:out=np.uint8(out.astype(np.float32)*.46)
        reveal=ease(u/.14);op=reveal
        if intro or hero:
            ty=round(h*(.46 if intro else (.68 if portrait else .855)));ts=round(h*(.14 if intro else .095));im=self.title(title,ts);self.place(out,im,(w-im.shape[1])/2,ty-im.shape[0]/2+(.035*h*(1-reveal)),op)
            sm=self.title(sub,round(h*.025),True);self.place(out,sm,(w-sm.shape[1])/2,ty+h*.065,op)
        else:
            ty=round(h*(.73 if portrait else .52));ts=round(h*(.125 if not portrait else .085));im=self.title(title,ts);self.place(out,im,w*.045,ty+(.035*h*(1-reveal)),op)
            sm=self.title(sub,round(h*.025),True);self.place(out,sm,w*.061,ty+im.shape[0]+h*.015,op)
            cv2.line(out,(round(w*.06),round(ty-h*.025)),(round(w*(.06+.12*reveal)),round(ty-h*.025)),(168,184,142),max(1,round(h*.003)),cv2.LINE_AA)
        return out


def write_video(trailer, target, *, ffmpeg='ffmpeg', soundtrack=None):
    """Stream RGB directly to FFmpeg, no JPEG intermediates. Never replace output."""
    import subprocess, tempfile, os
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    fd,name=tempfile.mkstemp(suffix='.mp4',dir=target.parent);os.close(fd);tmp=Path(name)
    try:
        command=[ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{trailer.w}x{trailer.h}','-framerate',str(trailer.fps),'-i','-']
        if soundtrack is not None:
            command+=['-i',str(soundtrack),'-map','0:v:0','-map','1:a:0','-af','apad','-t',str(trailer.clock[-1][1]/trailer.fps),'-c:a','aac','-b:a','192k']
        else:command+=['-an']
        command+=['-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
        proc=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for i in range(trailer.clock[-1][1]):proc.stdin.write(trailer.render(i).tobytes())
            proc.stdin.close()
            if proc.wait(timeout=120)!=0:raise RuntimeError('FFmpeg encode failed')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
        os.link(tmp,target)
    finally:tmp.unlink(missing_ok=True)
    return target



def verified_asset(root, record):
    import hashlib
    if not isinstance(record,dict) or not isinstance(record.get('file'),str) or not isinstance(record.get('sha256'),str):raise ValueError('invalid capture record')
    root=Path(root).resolve();relative=Path(record['file']);path=(root/relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file() or path.stat().st_size>24*1024*1024:raise ValueError('capture escapes root or exceeds budget')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('capture digest mismatch')
    return path


def load_profile(root, profile):
    import json
    profile=Path(profile)
    if profile.stat().st_size>256_000:raise ValueError('profile too large')
    doc=json.loads(profile.read_text(encoding='utf-8'))
    if not isinstance(doc,dict) or doc.get('version')!=1:raise ValueError('unknown product profile')
    capture=verified_asset(root,doc.get('capture'))
    motion=doc.get('motion',[]);states=doc.get('states',[])
    if not isinstance(motion,list) or not isinstance(states,list) or len(motion)>120 or len(states)>8:raise ValueError('invalid capture sequence')
    kwargs={'shots':doc['shots'],'relief':doc.get('relief',[]),'motion':[verified_asset(root,r) for r in motion],'states':[verified_asset(root,r) for r in states],'state_labels':doc.get('state_labels',[])}
    for key in ('state_roi','reel_roi','intro_roi'):
        if key in doc:kwargs[key]=doc[key]
        elif (key=='state_roi' and states) or (key in ('reel_roi','intro_roi') and motion):raise ValueError('explicit crop required for custom capture sequence')
    return capture,kwargs

def main(argv=None):
    import argparse, hashlib
    p=argparse.ArgumentParser(description='Render a Quick4 capture-driven product film')
    p.add_argument('capture_dir',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--format',choices=('landscape','portrait','square'),default='landscape')
    p.add_argument('--duration',type=float,choices=(15,30,60),default=15)
    p.add_argument('--fps',type=int,choices=(24,30,60),default=24)
    p.add_argument('--preview',action='store_true');p.add_argument('--soundtrack',type=Path);p.add_argument('--font');p.add_argument('--profile',type=Path)
    args=p.parse_args(argv);root=args.capture_dir;capture=root/'approved_studio.png'
    if args.profile:
        try:capture,kwargs=load_profile(root,args.profile)
        except (OSError,ValueError,KeyError,TypeError) as exc:p.error(str(exc))
    else:
        # The default profile is exact-hash bound to the reviewed rack layout.
        try:
            for name,digest in RACK_CAPTURE_HASHES.items():verified_asset(root,{'file':name,'sha256':digest})
        except (OSError,ValueError) as exc:p.error(str(exc))
        motion=[root/f'motion/tape-motion-{i}.png' for i in range(28)]
        states=[root/'echo_sync_readout.png',root/'echo_slapback_readout.png']
        kwargs={'relief':RACK_RELIEF,'motion':motion,'states':states,'state_labels':('1/8 D','120 ms')}
    sizes={'landscape':(1920,1080),'portrait':(1080,1920),'square':(1080,1080)}
    w,h=sizes[args.format];w,h=(w//2,h//2) if args.preview else (w,h)
    t=Trailer(capture,w,h,args.duration,args.fps,font_path=args.font,**kwargs)
    write_video(t,args.output,soundtrack=args.soundtrack)


if __name__=='__main__':main()
