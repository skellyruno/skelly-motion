"""R21: camera direction of verified native performances, not synthetic control motion.
A 4-second, 30-fps original take is retained on a fixed 24-fps editorial clock.
The remaining panels use registered native artwork sequences from R20. Audio for
advertisement is copied intact; separate proof uses the original dry/processed take.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, subprocess, tempfile, sys
from functools import lru_cache
from bisect import bisect_right
from pathlib import Path
import cv2
import numpy as np
from studio_product_live import (LiveEditorial, InteractionTake, find_packs,
    load_native_assets, file_hash, BONE, INK, ACID, WHITE, RED, GREEN, bgr)
from studio_product_editorial import export, probe, audio_hash
from studio_product_kinetic import easeout

# Lock the actual interaction to precisely 4 seconds, irrespective of music edits.
# Remaining cuts may snap within 5 frames of authored boundaries.
NAMES=('wake','reveal','performance','demon','drive','chorus','tune','assemble','end')
BOUNDARIES=(0,48,100,196,270,344,418,492,620,720)

def smooth(t):
    t=float(np.clip(t,0,1));return t*t*(3-2*t)

def performance_clock(events):
    scores={}
    for t,s in events:
        if not (math.isfinite(t) and 0<=t<30 and math.isfinite(s) and 0<=s<=1):raise ValueError('invalid musical event')
        k=round(t*24);scores[k]=max(scores.get(k,0),s)
    edges=list(BOUNDARIES)
    for j,k in enumerate(edges[1:-1],1):
        if j in (2,3):continue
        options=[x for x in scores if abs(x-k)<=5]
        if options:edges[j]=max(options+[k],key=lambda x:(scores.get(x,0)-.045*abs(x-k),-abs(x-k),-x))
    assert edges[3]-edges[2]==96 and min(np.diff(edges))>0
    return tuple(zip(edges[:-1],edges[1:]))

def source_pcm(source):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(source),'-map','0:a:0','-t','30','-ar','48000','-ac','2','-f','f32le','-'])
    x=np.frombuffer(raw,dtype='<f4')
    start=BOUNDARIES[2]*2000*2;out=x[start:start+384000]
    if out.shape!=(384000,) or not np.isfinite(out).all() or np.max(np.abs(out))>1 or np.mean(out*out)<1e-10:raise ValueError('invalid four-second music segment')
    return out

def evidence_names():
    return ('events.csv','dry.f32','processed.f32','producer-revision.txt','renderer-sha256.txt',
            *(f'frame-{i:04d}.png' for i in range(120)),*(f'focus-{i:04d}.png' for i in range(75)))

def seal_take(folder,source,renderer_hash,source_commit):
    from studio_product_live import REVISION
    d=Path(folder)
    if not re.fullmatch(r'[0-9a-f]{64}',renderer_hash) or not re.fullmatch(r'[0-9a-f]{40}',source_commit):raise ValueError('exact renderer SHA256 and source revision required')
    pcm=source_pcm(source)
    if not np.array_equal(pcm,np.fromfile(d/'dry.f32',dtype='<f4')):raise ValueError('capture did not use exact source audio')
    (d/'producer-revision.txt').write_text(REVISION+'\n')
    (d/'renderer-sha256.txt').write_text(renderer_hash+'\n')
    proof={'base_revision':REVISION,'source_commit':source_commit,'renderer_sha256':renderer_hash,
           'input_sha256':hashlib.sha256(pcm.tobytes()).hexdigest(),'shot_start_frame':100,'fps':30,
           'files':{name:file_hash(d/name) for name in evidence_names()}}
    with (d/'performance-provenance.json').open('x') as f:json.dump(proof,f,indent=2)
    return MusicTake(d,source)

def capture_music(source,renderer,renderer_hash,source_commit,dest):
    renderer=Path(renderer).resolve();dest=Path(dest).resolve()
    if not re.fullmatch(r'[0-9a-f]{64}',renderer_hash) or file_hash(renderer)!=renderer_hash:raise ValueError('renderer hash mismatch')
    if not re.fullmatch(r'[0-9a-f]{40}',source_commit):raise ValueError('exact source commit required')
    if dest.exists():raise FileExistsError(dest)
    data=source_pcm(source)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as td:
        pcm=Path(td)/'input.f32';data.tofile(pcm)
        cmd=[str(renderer),'--performance-film',str(pcm),str(dest)]
        if os.name!='nt':cmd=['xvfb-run','-a','-s','-screen 0 1920x1200x24',*cmd]
        subprocess.run(cmd,check=True,timeout=600)
    return seal_take(dest,source,renderer_hash,source_commit)

class MusicTake(InteractionTake):
    """Provenance and exact audio identity for the dedicated performance capture."""
    def __init__(self,folder,source):
        super().__init__(folder)
        pcm=source_pcm(source);dry=np.fromfile(self.folder/'dry.f32',dtype='<f4')
        if not np.array_equal(pcm,dry):raise ValueError('native input differs from advertisement soundtrack segment')
        self.provenance=json.loads((self.folder/'performance-provenance.json').read_text())
        if self.provenance.get('input_sha256')!=hashlib.sha256(pcm.tobytes()).hexdigest() or self.provenance.get('renderer_sha256')!=(self.folder/'renderer-sha256.txt').read_text().strip():raise ValueError('performance provenance mismatch')
        if self.provenance.get('shot_start_frame')!=100 or self.provenance.get('fps')!=30 or not re.fullmatch(r'[0-9a-f]{40}',str(self.provenance.get('source_commit',''))):raise ValueError('invalid native performance clock or revision')
        files=self.provenance.get('files',{})
        if not isinstance(files,dict) or set(files)!=set(evidence_names()) or any(file_hash(self.folder/name)!=files[name] for name in evidence_names()):raise ValueError('native evidence digest mismatch')
        if {p.name for p in self.folder.glob('focus-*.png')}!={f'focus-{i:04d}.png' for i in range(75)}:raise ValueError('missing high-resolution native effect frames')
        for i in range(75):self.focus(i)
    @lru_cache(maxsize=4)
    def focus(self,i):
        if not 0<=i<75:raise ValueError('focus outside original layout')
        f=cv2.imread(str(self.folder/f'focus-{i:04d}.png'))
        if f is None or f.shape!=(1324,490,3):raise ValueError('invalid native 2x focus frame')
        return f

def take_index(k):
    if type(k)!=int or not 0<=k<96:raise ValueError('outside interaction shot')
    return k*30//24

def camera_view(image,box,output):
    """Uniform scale camera crop with in-bounds ROI and no fabricated pixels."""
    x,y,w,h=map(float,box);ow,oh=output
    if not all(math.isfinite(v) for v in (x,y,w,h,ow,oh)) or min(w,h,ow,oh)<=0 or x<0 or y<0 or x+w>image.shape[1]+1e-6 or y+h>image.shape[0]+1e-6:raise ValueError('camera outside original frame')
    if abs(w/h-ow/oh)>1e-5:raise ValueError('camera aspect mismatch')
    # Inverse mapping at pixel centers; original pixels only, uniform magnification.
    s=w/ow; m=np.array([[s,0,x+(s-1)/2],[0,s,y+(s-1)/2]],np.float64)
    return cv2.warpAffine(image,m,(ow,oh),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)

def interpolate_box(a,b,p):return tuple(x+(y-x)*smooth(p) for x,y in zip(a,b))

class Cinema(LiveEditorial):
    def __init__(self,rack,panels,pcm,interaction,format='hd',**kwargs):
        if interaction is None:raise ValueError('native interaction take required')
        super().__init__(rack,panels,pcm,format,interaction,**kwargs)
        self.clock=performance_clock(self.events);self.edges=[b for a,b in self.clock]
        with (interaction.folder/'events.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        self.readback=np.array([float(r['normalized_knob']) for r in rows]);self.library=np.array([int(r['library_visible']) for r in rows])
        if not np.array_equal(self.library,np.r_[np.ones(75),np.zeros(25),np.ones(20)]):raise ValueError('unexpected native layout transitions')
        self.bg[WHITE]=np.full((self.h,self.w,3),bgr(WHITE),np.uint8)
    def viewport(self,f,im,box,x,y,w,h):
        ww,hh=self.p(w),self.p(h); view=camera_view(im,box,(ww,hh));xx,yy=self.p(x),self.p(y)
        f[yy:yy+hh,xx:xx+ww]=view
    def small(self,f,text,x,y,fg=INK,align='left'):
        self.text(f,text,x,y,13,fg,'mono',align,maxw=890)
    def stage_panel(self,f,key,age,x,y,w,h,scale=1):
        self.picture(f,self.panels[key].at(age),x,y,w,h,scale,True)
    def frame(self,k):
        if type(k)!=int or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];p=(k-a)/max(1,b-a-1);age=(k-a)/24;hit=float(self.beat[k]);name=NAMES[i]
        color={'wake':INK,'reveal':BONE,'performance':BONE,'demon':RED,'drive':BONE,'chorus':GREEN,'tune':BONE,'assemble':INK,'end':INK}[name]
        fg=WHITE if color in (INK,RED,GREEN) else INK;f=self.bg[color].copy()
        if name=='wake':
            q=easeout(p/.34);self.text(f,'WAKE',36,71+34*(1-q),170,WHITE,maxw=860)
            self.text(f,'THE SIGNAL.',36,239+50*(1-easeout((p-.08)/.34)),150,ACID,maxw=884)
            self.rect(f,36,440,888*smooth(p/.60),2+2*hit,ACID)
            self.small(f,'SKELLIERE  /  THE NOBLE ART OF SOUND',36,471,WHITE)
            # Rectangular shutter opens on the real rack, rather than a graphic ring.
            if p>.72:
                q=smooth((p-.72)/.28);self.rect(f,960*(1-q),0,960*q,540,BONE)
        elif name=='reveal':
            # Large native product view, with title above rather than side-by-side postage stamp.
            self.text(f,'YOUR SOUND. YOUR CHAIN.',36,22,56,INK,maxw=888)
            self.picture(f,self.rack,480,304,893,405,.95+.05*smooth(p),True)
            self.small(f,'SKELLIERE RACK',36,514);self.small(f,'01 / THE INSTRUMENT',924,514,INK,'right')
        elif name=='performance':
            j=take_index(k-a);im=self.interaction._frame(j)
            if j<75:
                # Opto C complete panel stays visible; moving macro is a camera window
                # following its actual threshold/ratio row, never a reconstructed control.
                self.text(f,'FEEL THE CONTROL.',32,20,60,INK,maxw=890)
                if isinstance(self.interaction,MusicTake):
                    focus=self.interaction.focus(j)
                    self.picture(f,focus,780,299,181,424,1,True)
                    # Genuine 2x capture; 4:3 camera window follows the attached
                    # threshold + ratio row, including the native dB labels.
                    box=interpolate_box((8,466,474,355.5),(18,526,450,337.5),(self.readback[j]-.2)/.65)
                    self.viewport(f,focus,box,55,120,476,357)
                    self.small(f,'OPTO C / REAL SIGNAL PERFORMANCE',55,493)
                    self.small(f,'RECORDED LIVE',650,493,INK,'right')
                else:
                    self.picture(f,im[113:768,247:492],780,299,181,424,1,True)
                    box=interpolate_box((250,337,240,180),(257,359,224,168),j/68)
                    self.viewport(f,im,box,55,120,476,357)
                    self.small(f,'OPTO C / RECORDED CONTROL TEST',55,493)
                self.rect(f,55,511,476*self.readback[j],3,INK)
            else:
                # When the actual library changes layout, do not reuse stale crop coordinates.
                self.text(f,'BUILT TO MOVE.',32,20,59,INK,maxw=890)
                self.picture(f,im,480,306,906,419,1,True)
                self.small(f,'NATIVE EDITOR  /  LIBRARY '+('OPEN' if self.library[j] else 'CLOSED'),32,519)
        elif name=='demon':
            # Complete effect is hero. Large brand word behind, never across the controls.
            self.stage_panel(f,'demon',age,745-20*(1-easeout(p/.30)),268,270,500,1+.018*smooth(p))
            if age<.9:
                self.text(f,'DEMON',32,90,170,WHITE,maxw=526)
                self.text(f,'COLOR',37,290,75,WHITE,maxw=500);self.text(f,'OUTSIDE.',37,369,75,ACID,maxw=500)
            else:
                self.text(f,'DEMON.',32,25,82,WHITE,maxw=600)
                # Track through a region of the complete native module, including
                # artwork and the control row; its uncut panel remains in context.
                im=self.panels['demon'].at(age);q=(age-.9)/max(.1,(b-a)/24-.9)
                box=interpolate_box((10,325,348,261),(17,430,332,249),q)
                self.viewport(f,im,box,42,127,476,357)
            self.small(f,'02 / CHARACTER',37,505,WHITE)
        elif name=='drive':
            self.text(f,'MAKE IT BITE.',32,25,73,INK,maxw=890)
            for j,key in enumerate(('drive','clip')):
                q=easeout((p-j*.06)/.26);self.stage_panel(f,key,age,331+j*297+42*(1-q),306,264,405,1+.012*hit)
            self.small(f,'WARM DRIVE',330,520,INK,'center');self.small(f,'EMERALD CLIP',627,520,INK,'center')
        elif name=='chorus':
            self.stage_panel(f,'chorus',age,156,270,216,488);self.stage_panel(f,'doubler',age,376,270,216,488)
            self.text(f,'MOVE.',514,124,119,WHITE,maxw=410)
            self.text(f,'WIDEN.',514,253,119,ACID,maxw=410)
            self.small(f,'TWIN CHORUS / DOUBLER',514,440,WHITE)
        elif name=='tune':
            self.stage_panel(f,'tune',age,750,270,268,498,1+.012*hit)
            if age<1.05:
                self.text(f,'IN YOUR',32,112,134,INK,maxw=603);self.text(f,'KEY.',32,251,165,INK,maxw=603)
            else:
                self.text(f,'IN YOUR KEY.',32,25,72,INK,maxw=578)
                im=self.panels['tune'].at(age);q=(age-1.05)/max(.1,(b-a)/24-1.05)
                box=interpolate_box((12,290,352,264),(20,413,336,252),q)
                self.viewport(f,im,box,42,127,476,357)
            self.small(f,'SKELL TUNE / NATIVE ARTWORK',35,505)
        elif name=='assemble':
            self.text(f,'ONE SIGNAL.',32,20,76,WHITE,maxw=900)
            # One coordinated assembly, on real musical attacks; final positions hold steady.
            for j,key in enumerate(('transient','demon','exciter','tune')):
                q=easeout((p-j*.055)/.32);x=137+j*229+(1-q)*(-65 if j%2==0 else 65)
                self.stage_panel(f,key,age,x,313+38*(1-q),210,400)
            self.small(f,'38 EFFECTS. ONE RACK.',32,519,ACID)
        elif name=='end':
            # Strong final lockup with genuine full rack, enough dwell time to read.
            self.text(f,'SKELLIERE',480,17,70,WHITE,align='center',maxw=900)
            self.picture(f,self.rack,480,305,910,405,.97+.03*smooth(p),False)
            self.small(f,'THE NOBLE ART OF SOUND',480,518,ACID,'center')
        return f

def load_cinema(assets,source,take,format='hd'):
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-'])
    pcm=np.frombuffer(raw,dtype='<f4')[:480000];rack,panels=load_native_assets(*find_packs(assets))
    return Cinema(rack,panels,pcm,MusicTake(take,source),format)

def export_proof(d,target):
    """Two real 4-second audio captures, identical native visuals, common headroom.
    No loudness matching or compensation; this is evidence, not a listening verdict.
    """
    if not isinstance(d.interaction,MusicTake):raise ValueError('song-driven native take required')
    target=Path(target)
    if target.exists():raise FileExistsError(target)
    dry=np.fromfile(d.interaction.folder/'dry.f32',dtype='<f4');wet=np.fromfile(d.interaction.folder/'processed.f32',dtype='<f4')
    gain=min(1.,.95/max(float(np.max(abs(dry))),float(np.max(abs(wet))),1e-8))
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        audio=Path(td)/'ab.f32';(np.concatenate((dry,wet))*np.float32(gain)).astype('<f4').tofile(audio)
        out=Path(td)/'proof.mp4';cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','30','-i','-', '-f','f32le','-ar','48000','-ac','2','-i',str(audio),'-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-movflags','+faststart',str(out)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for n in range(240):
                j=n%120;im=d.interaction._frame(j);f=np.full((540,960,3),bgr(INK),np.uint8)
                # Fit complete editor, with no cropping of individual displays.
                w,h=690,461;x,y=16,62;f[y:y+h,x:x+w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
                # d.p is 1 at preview size; proof deliberately independent of ad format.
                d.text(f,'INPUT / DRY' if n<120 else 'OUTPUT / PROCESSED',16,14,40,WHITE,maxw=915)
                d.text(f,'ACTUAL RACK',726,122,20,ACID,maxw=218)
                d.text(f,'THRESHOLD',726,175,14,WHITE,'mono',maxw=220)
                d.text(f,f'{d.readback[j]*100:05.1f}%',726,207,43,WHITE,maxw=220)
                d.text(f,f'{j/30:0.2f} SEC',726,287,15,ACID,'mono',maxw=220)
                d.text(f,'COMMON GAIN',726,359,13,WHITE,'mono',maxw=220)
                d.text(f,f'{20*math.log10(gain):+.2f} dB',726,384,25,WHITE,maxw=220)
                p.stdin.write(f.tobytes())
            p.stdin.close()
            if p.wait(timeout=60):raise RuntimeError('proof encode failed')
        finally:
            if p.poll() is None:p.kill();p.wait()
        streams=probe(out);v=next(x for x in streams if x['codec_type']=='video');a=next(x for x in streams if x['codec_type']=='audio')
        if int(v['nb_read_frames'])!=240 or abs(float(v['duration'])-8)>.001 or abs(float(a['duration'])-8)>.001:raise ValueError('incomplete proof export')
        os.link(out,target)
    return gain

class ProgressDirector:
    def __init__(self,d):self.d=d;self.w=d.w;self.h=d.h
    def frame(self,k):
        if k%120==0:print(f'Rendering frame {k}/720',flush=True)
        return self.d.frame(k)

def main():
    if sys.argv[1:]==['--gui']:
        from studio_product_cinema_workbench import launch
        launch();return
    cv2.setNumThreads(1);p=argparse.ArgumentParser(description=__doc__);p.add_argument('assets',type=Path);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--interaction',type=Path);p.add_argument('--renderer',type=Path);p.add_argument('--renderer-sha256');p.add_argument('--source-commit');p.add_argument('--capture-output',type=Path);p.add_argument('--proof',type=Path);p.add_argument('--format',choices=('hd','preview'),default='hd');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.proof and a.proof.exists():raise FileExistsError(a.proof)
    if a.renderer:
        if a.interaction or not (a.renderer_sha256 and a.source_commit and a.capture_output):raise ValueError('new capture needs renderer hash, source commit and new capture folder')
        print('Recording four-second native performance...',flush=True);capture_music(a.source,a.renderer,a.renderer_sha256,a.source_commit,a.capture_output);take=a.capture_output
    elif a.interaction:take=a.interaction
    else:raise ValueError('native take or trusted renderer required')
    d=load_cinema(a.assets,a.source,take,a.format);print('R21 camera clock:',d.clock,'music-linked:',isinstance(d.interaction,MusicTake),flush=True);export(ProgressDirector(d),a.source,a.output)
    print('Verified movie:',a.output,flush=True)
    if a.proof:
        proof=load_cinema(a.assets,a.source,take,'preview');gain=export_proof(proof,a.proof);print('Verified proof:',a.proof,'common gain',gain,flush=True)
if __name__=='__main__':main()
