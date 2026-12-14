"""Skell Motion campaign compiler: verified showcase + individual native A/B films.
No new DSP or reconstructed controls. All media stays local. Source manifests pin
all source files; the operator must review the creative result before publication.
"""
from __future__ import annotations
from pathlib import Path
import argparse, hashlib, json, math, os, re, subprocess, tempfile
from dataclasses import dataclass
import cv2
import numpy as np
from studio_product_editorial import Editorial, BONE, INK, ACID, WHITE, bgr, probe

FPS=24
RATE=48000
SIZE=(1920,1080)

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def checked(path,sha):
    p=Path(path).resolve()
    if not p.is_file() or not isinstance(sha,str) or digest(p)!=sha:raise ValueError('source digest mismatch: '+str(p))
    return p

def audio(path,seconds):
    data=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(path),'-map','0:a:0','-t',str(seconds),'-ar',str(RATE),'-ac','2','-f','f32le','-'],timeout=90)
    x=np.frombuffer(data,dtype='<f4').reshape(-1,2).copy()
    if len(x)!=seconds*RATE or not np.isfinite(x).all() or np.max(abs(x))>1.01:raise ValueError('audio clock or peak mismatch')
    return x

def ab_audio(path):
    x=audio(path,8)
    a,b=np.split(x,2)
    if np.mean((a-b)**2)<1e-10:raise ValueError('identical A/B source')
    # A short symmetric edge fade avoids a click on the repeated phrase; it
    # does not boost, normalize or manufacture DSP differences.
    x=x.copy();n=round(.012*RATE);r=np.linspace(0,1,n,dtype='<f4')[:,None]
    for start in (0,4*RATE):
        x[start:start+n]*=r;x[start+4*RATE-n:start+4*RATE]*=r[::-1]
    return x

def valid_box(box,shape):
    if not isinstance(box,(tuple,list)) or len(box)!=4 or any(type(v)!=int for v in box):raise ValueError('invalid crop')
    x,y,w,h=box
    if min(x,y)<0 or min(w,h)<1 or x+w>shape[1] or y+h>shape[0]:raise ValueError('crop outside native source')
    return x,y,w,h

def crop(im,box):
    x,y,w,h=valid_box(box,im.shape);return im[y:y+h,x:x+w].copy()

class Frames:
    """Chronological source playback at output frame rate, not optical flow."""
    def __init__(self,path,start,count):
        self.cap=cv2.VideoCapture(str(path));self.rate=self.cap.get(cv2.CAP_PROP_FPS)
        if self.rate<=0 or start<0 or count<1:raise ValueError('invalid source clock')
        self.start,self.count,self.last,self.im=start,count,-1,None
    def frame(self,k):
        if not 0<=k<self.count:raise ValueError('frame outside take')
        target=round(self.start*self.rate)+int(k*self.rate/FPS)
        if target<self.last:raise ValueError('source must be consumed chronologically')
        if self.last<0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,target);self.last=target-1
        while self.last<target:
            ok,self.im=self.cap.read();self.last+=1
            if not ok:raise ValueError('incomplete source footage')
        return self.im
    def close(self):self.cap.release()

class Layout(Editorial):
    def __init__(self,size=SIZE,brand='SKELL AUDIO',plugin='SKELLIERE'):
        self.brand,self.plugin=brand,plugin;self.w,self.h=size;self.s=self.w/960;self.font_dir=Path('/usr/share/fonts/opentype/inter');self.mono=Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');self.bg={c:np.full((self.h,self.w,3),bgr(c),np.uint8) for c in (BONE,INK)}
    def new(self,dark):return self.bg[INK if dark else BONE].copy()
    def top(self,f,section,dark):
        fg=WHITE if dark else INK;self.text(f,self.brand.upper()+'   /   '+self.plugin.upper(),32,22,12,fg,'mono');self.text(f,section,928,22,12,fg,'mono','right');self.rect(f,32,46,896,1,ACID if dark else INK)
    def foot(self,f,label,dark,k,n):
        fg=WHITE if dark else INK;self.rect(f,32,505,896,1,fg);self.rect(f,32,505,896*(k+1)/n,3,ACID if dark else INK);self.text(f,label,32,518,11,fg,'mono',maxw=780)
    def spot(self,k,panel,name,headline,number,*,processed,notice,macro=None):
        dark=processed;fg=WHITE if dark else INK;accent=ACID if dark else INK;f=self.new(dark);self.top(f,f'EFFECT STUDIES   /   {number:02d}',dark)
        self.text(f,name.upper(),33,74,66,fg,maxw=590)
        self.text(f,headline.upper(),36,165,24,accent,maxw=560)
        self.text(f,'02' if processed else '01',32,230,94,accent)
        self.text(f,'WITH EFFECT' if processed else 'ORIGINAL MIX',38,337,36,fg,maxw=350)
        self.text(f,'SAME FOUR-SECOND PHRASE',40,395,13,fg,'mono',maxw=350)
        # Keep the entire effect visible. Never exaggerate or synthesize a knob.
        self.picture(f,panel,774,277,285,432,1.,True)
        if macro is not None:
            self.picture(f,macro,521,331,226,250,1.,True)
        self.foot(f,notice,dark,k,192);return f


def encode(output,frames,n,pcm,*,size=SIZE):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    w,h=size;duration=n/FPS
    if pcm.shape!=(round(duration*RATE),2) or not np.isfinite(pcm).all() or np.max(abs(pcm))>1.01:raise ValueError('invalid delivery audio')
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        td=Path(td);tmp=td/'film.mp4';audiofile=td/'audio.f32';pcm.astype('<f4').tofile(audiofile)
        cmd=['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(FPS),'-i','-','-f','f32le','-ar',str(RATE),'-ac','2','-i',str(audiofile),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-threads','3','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','320k','-movflags','+faststart',str(tmp)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE);count=0
        try:
            for frame in frames:
                if frame.shape!=(h,w,3) or frame.dtype!=np.uint8 or count>=n:raise ValueError('invalid frame')
                p.stdin.write(np.ascontiguousarray(frame).tobytes());count+=1
            p.stdin.close()
            if p.wait(timeout=120) or count!=n:raise RuntimeError('incomplete film')
        finally:
            if p.poll() is None:p.kill();p.wait()
        ss=probe(tmp);v=next(x for x in ss if x['codec_type']=='video');a=next(x for x in ss if x['codec_type']=='audio')
        if int(v['nb_read_frames'])!=n or (v['width'],v['height'])!=(w,h) or abs(float(v['duration'])-duration)>.001 or abs(float(a['duration'])-duration)>.001:raise ValueError('delivery verification failed')
        os.link(tmp,output)
    return {'file':output.name,'sha256':digest(output),'frames':n,'duration':duration,'resolution':[w,h],'review':'draft; visual and listening approval required'}


def spot(movie,ab,output,*,start,box,name,headline,number,notice='ACTUAL DSP / ESTIMATED AUDIO LAYER',size=SIZE,macro_box=None):
    """Recover real previously recorded effect movement, with the matching A/B."""
    source=Frames(movie,start,96);d=Layout(size)
    try:
        first_frame=source.frame(0);first=crop(first_frame,box);first_macro=crop(first_frame,macro_box) if macro_box else None
        def frames():
            for k in range(192):
                active=k>=96
                current=source.frame(k-96) if active else None
                panel=crop(current,box) if active else first
                macro=(crop(current,macro_box) if active else first_macro) if macro_box else None
                yield d.spot(k,panel,name,headline,number,processed=active,notice=notice,macro=macro)
        return encode(output,frames(),192,ab_audio(ab),size=size)
    finally:source.close()


def showcase(original,rack,panels,native,output,*,size=SIZE):
    """A visual showcase: original soundtrack only, no claim of audible processing.
    Native motion is drawn from the recorded 8–16s Opto/Chorus performances.
    Other full panels are verified captures and deliberately static artwork.
    """
    d=Layout(size);recorded=Frames(native,4,192);n=720
    def frames():
        for k in range(n):
            t=k/FPS;dark=t<2 or 8<=t<12 or 16<=t<20 or t>=26;f=d.new(dark);fg=WHITE if dark else INK;acc=ACID if dark else INK
            if t<2:
                d.top(f,'PRODUCT SHOWCASE  /  01',True);d.text(f,'WAKE',36,110,152,WHITE,maxw=880);d.text(f,'THE SIGNAL.',36,272,105,ACID,maxw=880);d.foot(f,'SKELLIERE   /   ORIGINAL SOUNDTRACK',True,k,n)
            elif t<8 or t>=26:
                d.top(f,'THE RACK',dark);d.text(f,'SKELLIERE',480,64,74,fg,align='center',maxw=896);u=(t-2)/6 if t<8 else (t-26)/4
                d.picture(f,rack,480,309,850,365,.94+.06*u,True);d.foot(f,'REAL INTERFACE   /   ORIGINAL SOUNDTRACK',dark,k,n)
            elif 8<=t<16:
                # source starts at the original Opto take; no looping or invented motion
                idx=k-192;panel=recorded.frame(idx);name='OPTO C' if t<12 else 'TWIN CHORUS';heading='CONTROL.' if t<12 else 'WIDEN.';d.top(f,'NATIVE INTERACTION',dark);d.text(f,name,36,82,75,fg,maxw=620);d.text(f,heading,36,206,108,acc,maxw=600);d.text(f,'REAL CONTROLS. REAL INTERFACE.',40,375,15,fg,'mono',maxw=570);d.picture(f,panel,772,277,285,432,1.,True);d.foot(f,'RECORDED MOVEMENT   /   ORIGINAL SOUNDTRACK',dark,k,n)
            else:
                if t<20: label='COLOR.';names=('Demon','RubyQ','MixHead');phase=(t-16)/4
                elif t<23:label='SPACE.';names=('Tape Echo','Verb','Air');phase=(t-20)/3
                else:label='SHAPE.';names=('Soother','Tune','Dynamic EQ');phase=(t-23)/3
                d.top(f,'THE EFFECT COLLECTION',dark);d.text(f,label,36,68,99,acc,maxw=896)
                for i,name in enumerate(names):
                    # Staggered gentle reveal with uniform scaling only.
                    u=np.clip((phase-i*.07)/.35,0,1);u=float(u*u*(3-2*u));d.picture(f,panels[name],210+270*i,321+12*(1-u),220,288,.94+.06*u,True);d.text(f,name.upper(),210+270*i,475,13,fg,'mono','center',maxw=220)
                d.foot(f,'ORIGINAL EFFECT ARTWORK   /   ORIGINAL SOUNDTRACK',dark,k,n)
            yield f
    try:return encode(output,frames(),n,audio(original,30),size=size)
    finally:recorded.close()


def native_spots(adapter,takes,mix,layer,output,mode,*,size=SIZE,cancel=lambda:None):
    """Create one A/B study per validated adapter take, without another capture.
    Intended as a reusable campaign stage after studio_plugin_films.capture.
    The full-mix dry/wet pair comes from the same sample-aligned mixer as the film.
    """
    from studio_plugin_films import mix_takes
    output=Path(output);output.mkdir(parents=True,exist_ok=True);results=[]
    for i,t in enumerate(takes,1):
        cancel();profile=t['profile'];off=profile.start*2000;end=off+4*RATE
        wet,_=mix_takes(mix,layer,[t]);pair=np.concatenate((mix[off:end],wet[off:end])).copy()
        if pair.shape!=(8*RATE,2) or np.mean((pair[:4*RATE]-pair[4*RATE:])**2)<1e-10:raise ValueError('inaudible or incomplete take')
        n=576;r=np.linspace(0,1,n,dtype='<f4')[:,None]
        for j in (0,4*RATE):pair[j:j+n]*=r;pair[j+4*RATE-n:j+4*RATE]*=r[::-1]
        d=Layout(size,plugin=adapter.name);folder=Path(t['folder']);first=cv2.imread(str(folder/'focus-0000.png'));control=t['metadata']['control']
        if first is None:raise ValueError('missing first native frame')
        def frames():
            for k in range(192):
                cancel();active=k>=96;frame=cv2.imread(str(folder/f'focus-{(k-96)*30//24:04d}.png')) if active else first
                if frame is None:raise ValueError('missing native frame')
                yield d.spot(k,frame,profile.effect,profile.caption,i,processed=active,notice='ACTUAL DSP / '+('ESTIMATED LAYER' if 'estimated' in mode.lower() else 'ALIGNED STEM'),macro=crop(frame,control))
        results.append({'effect':profile.effect,**encode(output/f'{i:02d}-effect.mp4',frames(),192,pair,size=size)})
    return results


def rack_ab(movie,output,*,size=SIZE):
    """An already verified full-rack proof, explicitly not an isolated effect."""
    d=Layout(size);src=Frames(movie,0,192)
    def frames():
        for k in range(192):
            active=k>=96;f=d.new(active);fg=WHITE if active else INK
            d.top(f,'EFFECT STUDIES   /   04',active);d.text(f,'DYNAMICS.',32,68,76,fg,maxw=890)
            d.text(f,'OPTO C / RACK OUTPUT',36,147,19,ACID if active else INK,'mono')
            d.picture(f,src.frame(k),480,325,865,350,1,True)
            d.foot(f,'RECORDED RACK A/B   /   '+('PROCESSED OUTPUT' if active else 'ORIGINAL INPUT'),active,k,192)
            yield f
    try:return encode(output,frames(),192,ab_audio(movie),size=size)
    finally:src.close()


def verify_pair(pair,original,processed,start):
    """Reject a mismatched recording rather than comparing unrelated music.
    AAC exports can differ slightly from original PCM; compare correlation.
    """
    a=np.asarray(pair);offset=start*RATE
    if a.shape!=(8*RATE,2) or type(start)!=int or start<0 or offset+4*RATE>len(original) or offset+4*RATE>len(processed):raise ValueError('invalid A/B pairing clock')
    scores=[]
    for x,y in ((a[:4*RATE],original[offset:offset+4*RATE]),(a[4*RATE:],processed[offset:offset+4*RATE])):
        x=x.astype(np.float64).ravel();y=y.astype(np.float64).ravel();x-=x.mean();y-=y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
        score=float(np.dot(x,y)/den) if den>1e-12 else 0.
        if not math.isfinite(score) or score<.985:raise ValueError('A/B does not match the recorded source phrase')
        scores.append(score)
    return scores


def run(manifest,out):
    """Operator-provided, hash-pinned media manifest; no browser upload execution."""
    import zipfile
    raw=json.loads(Path(manifest).read_text());base=Path(manifest).resolve().parent
    if raw.get('version')!=1:raise ValueError('invalid campaign version')
    paths={k:checked(base/v['path'],v['sha256']) for k,v in raw['sources'].items()}
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    if (out/'campaign.json').exists():raise FileExistsError(out/'campaign.json')
    reports=[];size=SIZE
    rack=cv2.imread(str(paths['rack']));panels={}
    with zipfile.ZipFile(paths['catalog']) as z:
        for name,entry in raw['panels'].items():
            data=z.read(entry['entry'])
            if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('capture digest mismatch')
            im=cv2.imdecode(np.frombuffer(data,np.uint8),1);panels[name]=crop(im,entry['box'])
    reports.append({'kind':'showcase',**showcase(paths['original'],rack,panels,paths['native'],out/'01-Skelliere-Showcase.mp4',size=size)})
    original=audio(paths['original'],30);processed=audio(paths['performance'],30)
    for i,entry in enumerate(raw['spots'],2):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',entry['ab']):raise ValueError('invalid A/B output identifier')
        verify_pair(audio(paths[entry['ab']],8),original,processed,entry['start'])
        reports.append({'kind':'native-ab', 'effect':entry['name'],**spot(paths['performance'],paths[entry['ab']],out/f'{i:02d}-{entry["ab"]}.mp4',start=entry['start'],box=entry['box'],name=entry['name'],headline=entry['headline'],number=i-1,size=size,macro_box=entry.get('macro_box'))})
    if 'rack_proof' in paths:reports.append({'kind':'rack-ab',**rack_ab(paths['rack_proof'],out/'05-Opto-C-Rack-AB.mp4',size=size)})
    report={'version':1,'draft':True,'sources':{k:v['sha256'] for k,v in raw['sources'].items()},'films':reports}
    with (out/'campaign.json').open('x') as f:json.dump(report,f,indent=2)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('output');a=p.parse_args();print(json.dumps(run(a.manifest,a.output),indent=2))
