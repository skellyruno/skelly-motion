"""R20: capture-first product film, with genuine motion on complete panels.
No isolated display shots, decorative rings, reconstructed controls or synthetic DSP.
The full Windows capture artifact is revision-pinned. Optional fresh interaction
capture uses the existing Skelliere test renderer and validates the trace/audio.
"""
from __future__ import annotations
import argparse, csv, hashlib, math, os, shutil, subprocess
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile
from functools import lru_cache
import cv2
import numpy as np
from studio_product_editorial import Editorial, BONE, INK, ACID, WHITE, bgr, export, read_checked
from studio_product_kinetic import soundtrack_features, easeout
from studio_product_signature import transients, edit_clock

REVISION='fac3b6a44ca9b3eb116fa86c63849874537d0ff6'
PACKS={'full':'afac655e2aa8500304f848ad829f065f63cced046a4bcc48f807fdbd49e97a71','catalog':'5965d25523ecc10fec093474087351a26b8260b664798a483b35015930ac9777'}
# Native capture's original 10 samples/sec artwork simulation; 48 ordered PNGs.
# (type, source screenshot, complete slot index, detail ROI in exact screenshot pixels)
PANEL_SPECS={
 'chorus':(6,'identity_1.png',0,(264,219,213,140)),
 'tune':(11,'tune_150.png',3,(1510,318,332,324)),
 'demon':(31,'mixhead_switches_150.png',0,(383,300,346,494)),
 'transient':(18,'identity_2.png',3,(1011,219,213,140)),
 'exciter':(40,'identity_6.png',2,(762,219,213,140)),
 'drive':(46,'identity_8.png',0,(264,219,213,140)),
 'clip':(47,'identity_8.png',1,(513,219,213,140)),
 'doubler':(39,'identity_6.png',1,(513,219,213,140)),
}
STORY=(('wake',2.1),('rack',2.8),('control',4.0),('demon',3.2),('drive',2.7),('chorus',3.0),('tune',2.6),('chain',3.8),('count',2.0),('hero',3.8))
FORMATS={'hd':(1920,1080),'preview':(960,540)}
RED=(103,31,36); GREEN=(24,54,36); GOLD=(195,170,119)

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def find_packs(folder):
    """Discover by exact bytes, not guessed filenames; reject ambiguous or absent inputs."""
    hits={}
    for p in sorted(Path(folder).glob('*.zip')):
        # These known artifact sizes avoid hashing unrelated huge archives.
        if p.stat().st_size not in (190910256,83574120):continue
        digest=file_hash(p)
        for key,value in PACKS.items():
            if digest==value:
                if key in hits:raise ValueError(f'duplicate verified {key} archive')
                hits[key]=p
    if set(hits)!=set(PACKS):raise ValueError('Both the full Quick4 animation and effect-catalog archives are required (exact verified revision).')
    return hits['full'],hits['catalog']

def read_png(z,name):
    im=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('invalid PNG: '+name)
    return im

def slot_bounds(im,slot):
    if not 0<=slot<4:raise ValueError('invalid slot')
    s=im.shape[1]/1260
    if im.shape[:2] not in ((842,1260),(1263,1890)):raise ValueError('unexpected editor size')
    x1,x2=((247,492),(497,742),(747,992),(997,1249))[slot]
    return tuple(round(v*s) for v in (x1,113,x2,768))

class NativePanel:
    def __init__(self,base,frames,roi):
        self.base=np.asarray(base); self.frames=tuple(frames);self.roi=tuple(roi)
        x,y,w,h=self.roi
        if len(self.frames)!=48 or min(x,y)<0 or min(w,h)<1 or x+w>base.shape[1] or y+h>base.shape[0]:raise ValueError('invalid native sequence registration')
        if any(f.shape!=(h,w,3) for f in self.frames):raise ValueError('mismatched frame dimensions')
        if len({hashlib.sha256(f.tobytes()).digest() for f in self.frames})<20:raise ValueError('native sequence lacks motion')
        ref=base[y:y+h,x:x+w]; score=float(cv2.matchTemplate(ref,self.frames[0],cv2.TM_CCOEFF_NORMED)[0,0])
        if not math.isfinite(score) or score<.95:raise ValueError(f'capture registration failed: {score:.4f}')
        self.score=score
    @lru_cache(maxsize=48)
    def panel(self,index):
        if not 0<=index<48:raise ValueError('capture index outside sequence')
        f=self.base.copy();x,y,w,h=self.roi;f[y:y+h,x:x+w]=self.frames[index]
        return f
    def at(self,seconds):
        if not math.isfinite(seconds) or seconds<0:raise ValueError('invalid capture time')
        return self.panel(min(47,int(seconds*10+1e-8)))

def load_native_assets(full,catalog):
    if file_hash(full)!=PACKS['full'] or file_hash(catalog)!=PACKS['catalog']:raise ValueError('unverified capture archive')
    panels={}
    with ZipFile(full) as z, ZipFile(catalog) as c:
        rack=read_png(z,'approved_studio_150.png')
        for key,(kind,name,slot,roi) in PANEL_SPECS.items():
            screen=read_png(c,name);x,y,w,h=roi;left,top,right,bottom=slot_bounds(screen,slot)
            base=screen[top:bottom,left:right].copy();frames=[]
            for k in range(48):
                src=read_png(z,f'motion/module-{kind}-{k}.png')
                frames.append(cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA))
            panels[key]=NativePanel(base,frames,(x-left,y-top,w,h))
    return rack,panels

class InteractionTake:
    """Load original full editor captures from the pinned test-only renderer.
    The demonstration processes synthetic stimulus; it is NOT synced DSP of the song.
    """
    def __init__(self,folder):
        d=Path(folder)
        if (d/'producer-revision.txt').read_text().strip()!=REVISION:raise ValueError('unverified native take revision')
        self.folder=d
        with (d/'events.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=120 or {p.name for p in d.glob('frame-*.png')}!={f'frame-{i:04d}.png' for i in range(120)}:raise ValueError('incomplete interaction take')
        v=np.array([float(r['normalized_knob']) for r in rows]);times=np.array([float(r['second']) for r in rows]);n=np.array([int(r['changed_pixels']) for r in rows]);lib=np.array([int(r['library_visible']) for r in rows])
        if [int(r['frame']) for r in rows]!=list(range(120)) or not np.isfinite(v).all() or np.max(abs(times-np.arange(120)/30))>1e-4 or np.any((v<0)|(v>1)) or np.ptp(v)<.60 or np.count_nonzero(n)<20 or len(set(lib))!=2:raise ValueError('invalid native control evidence')
        dry=np.fromfile(d/'dry.f32',dtype='<f4');wet=np.fromfile(d/'processed.f32',dtype='<f4')
        if dry.shape!=(384000,) or wet.shape!=dry.shape or not np.isfinite(dry).all() or not np.isfinite(wet).all() or np.mean((dry-wet)**2)<1e-8:raise ValueError('invalid native DSP evidence')
        self.value_range=(float(v.min()),float(v.max()));self.changed=int(np.count_nonzero(n));self.difference=float(np.mean((dry-wet)**2))
        # Decode all source frames, not just a first-frame check.
        for i in range(120):self._frame(i)
    @lru_cache(maxsize=4)
    def _frame(self,i):
        im=cv2.imread(str(self.folder/f'frame-{i:04d}.png'))
        if im is None or im.shape!=(842,1260,3):raise ValueError('invalid full editor frame')
        return im
    def at(self,seconds):return self._frame(max(0,min(119,int(seconds*30))))

def capture_interaction(renderer,expected_hash,dest,revision_file=None):
    renderer=Path(renderer).resolve();dest=Path(dest).resolve()
    if file_hash(renderer)!=expected_hash:raise ValueError('renderer hash mismatch')
    if revision_file is None or Path(revision_file).read_text().strip()!=REVISION:raise ValueError('matching renderer source revision marker required')
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    cmd=[str(renderer),'--interaction-film','--output',str(dest)]
    if os.name!='nt':cmd=['xvfb-run','-a','-s','-screen 0 1920x1200x24',*cmd]
    subprocess.run(cmd,check=True,timeout=300)
    (dest/'producer-revision.txt').write_text(REVISION+'\n')
    (dest/'renderer-sha256.txt').write_text(expected_hash+'\n')
    return InteractionTake(dest)

class LiveEditorial(Editorial):
    def __init__(self,rack,panels,pcm,format='hd',interaction=None,font_dir='/usr/share/fonts/opentype/inter',mono='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'):
        self.w,self.h=FORMATS[format];self.s=self.w/960;self.fps=24;self.duration=30
        self.font_dir=Path(font_dir);self.mono=Path(mono);self.rack=rack;self.panels=panels;self.interaction=interaction
        self.events=transients(pcm);self.energy,self.bands=soundtrack_features(pcm);self.clock=edit_clock(STORY,30,24,self.events);self.edges=[b for _,b in self.clock]
        self.beat=np.zeros(720,dtype=np.float32)
        for t,amp in self.events:
            k=round(t*24)
            for j in range(k,min(k+6,720)):self.beat[j]=max(self.beat[j],amp*math.exp(-(j-k)/2.2))
        self.bg={}
        for c in (INK,BONE,ACID,RED,GREEN):
            f=np.empty((self.h,self.w,3),np.uint8);f[:]=bgr(c);self.bg[c]=f
    def line(self,f,k,n,fg):
        self.text(f,'SKELL AUDIO',28,16,12,fg,'mono');self.text(f,f'{n:02d} / LIVE SIGNAL',932,16,12,fg,'mono','right')
        self.rect(f,28,39,904,1,fg);self.rect(f,28,508,904,1,fg);self.rect(f,28,508,904*(k+1)/720,2,ACID if fg==WHITE else INK)
    def words(self,f,words,x,y,size,w,fg,p,k,spacing=None):
        # Restrained musical accents applied to typography, not plugin pixels.
        for i,(word,col) in enumerate(words):
            q=easeout((p-.035*i)/.19); dy=17*(1-q)-2.8*self.beat[k]
            self.text(f,word,x+22*(1-q),y+i*(spacing or size*.93)+dy,size,col or fg,maxw=w)
    def full(self,f,key,k,age,x,y,w,h,amount=1,enter=1):
        # One rigid editorial transform per COMPLETE effect. No rings, no crop of a display.
        # Real native display frames are selected on their recorded simulation clock.
        im=self.panels[key].at(age);pulse=float(self.beat[k]);lo=float(self.bands[k,0]);q=easeout(enter)
        self.picture(f,im,x+17*(1-q),y+19*(1-q)-amount*(4*pulse+3*lo),w,h,1+amount*.018*pulse,True)
    def caption(self,f,txt,x,y,fg):self.text(f,txt,x,y,12,fg,'mono',maxw=890)
    def frame(self,k):
        if not isinstance(k,int) or not 0<=k<720:raise ValueError('invalid frame')
        i=bisect_right(self.edges,k);a,b=self.clock[i];age=(k-a)/24;p=(k-a)/max(1,b-a-1);e=easeout(p/.28);name=STORY[i][0]
        bg={'wake':INK,'rack':BONE,'control':BONE,'demon':RED,'drive':BONE,'chorus':GREEN,'tune':BONE,'chain':INK,'count':ACID,'hero':INK}[name];fg=WHITE if bg in (INK,RED,GREEN) else INK;f=self.bg[bg].copy()
        if name=='wake':
            # Graphic slab reveal, no concentric/spiral motifs.
            self.rect(f,0,0,12+8*self.beat[k],540,ACID)
            self.words(f,[('WAKE',WHITE),('THE SIGNAL.',ACID)],30,85,142,900,fg,p,k,155)
            self.text(f,'THE NOBLE ART OF SOUND',36,440,16,WHITE,'mono')
            self.rect(f,720,456,208*self.bands[k,0],5,ACID)
        elif name=='rack':
            self.words(f,[('YOUR',INK),('SOUND.',INK),('YOUR',INK),('CHAIN.',INK)],30,78,78,260,fg,p,k,88)
            self.picture(f,self.rack,624,272,605,422,.96+.04*e,True)
            self.caption(f,'SKELLIERE RACK',30,482,INK)
        elif name=='control':
            if self.interaction is not None:
                # Native take 0..74 retains the same visible slot geometry. Show the
                # entire Opto C and a magnified crop of its actual threshold/ratio row.
                # After the native library toggle, retain the complete editor view.
                im=self.interaction.at(age)
                if age<2.5:
                    self.text(f,'CONTROL.',30,59,114,INK,maxw=480)
                    self.picture(f,im[113:768,247:492],719,274,240,438,1,True)
                    self.picture(f,im[382:522,268:479],259,296,443,258,1,True)
                    self.caption(f,'OPTO C / REAL THRESHOLD AUTOMATION',32,465,INK)
                else:
                    self.text(f,'REAL INTERACTION.',28,51,64,INK,maxw=904)
                    self.picture(f,im,480,307,880,365,1,True)
                    self.caption(f,'ACTUAL NATIVE PARAMETER CAPTURE',28,482,INK)
            else:
                self.words(f,[('SHAPE',None),('THE',None),('PRESSURE.',None)],34,93,96,500,fg,p,k,100)
                self.full(f,'transient',k,age,721,275,225,438,.5,e);self.caption(f,'TRANSIENT SHAPER',34,442,fg)
        elif name=='demon':
            self.text(f,'DEMON.',31,51,84,WHITE,maxw=485)
            # Closeup of the SAME genuine animation, alongside the complete effect.
            # No standalone Tape Echo artwork or rebuilt control surface.
            clip=self.panels['demon'];idx=min(47,int(age*10));self.picture(f,clip.frames[idx],291,309,501,349,1+.012*self.beat[k])
            self.full(f,'demon',k,age,744,270,248,444,.55,e)
            self.caption(f,'COLOR OUTSIDE THE LINES.',32,478,ACID)
        elif name=='drive':
            self.words(f,[('MAKE',None),('IT',None),('BITE.',None)],35,83,113,428,fg,p,k,112)
            for j,key in enumerate(('drive','clip')):self.full(f,key,k,age,572+218*j,270,205,431,.65,easeout((p-j*.04)/.2))
            self.caption(f,'WARM DRIVE / EMERALD CLIP',35,454,fg)
        elif name=='chorus':
            self.full(f,'chorus',k,age,149,270,194,435,.8,e);self.full(f,'doubler',k,age,352,270,194,435,.55,easeout((p-.05)/.2))
            self.words(f,[('MOVE',WHITE),('THE',WHITE),('SOUND.',ACID)],506,93,104,424,fg,p,k,105)
            self.caption(f,'TWIN CHORUS / DOUBLER',506,444,fg)
        elif name=='tune':
            self.full(f,'tune',k,age,222,270,248,444,.55,e)
            self.text(f,'IN YOUR KEY.',410,62,82,INK,maxw=510)
            clip=self.panels['tune'];idx=min(47,int(age*10));self.picture(f,clip.frames[idx],663,305,505,342,1+.012*self.beat[k])
            self.caption(f,'SKELL TUNE / NATIVE ARTWORK MOTION',410,478,fg)
        elif name=='chain':
            self.text(f,'BUILD YOUR CHAIN.',28,55,80,WHITE,maxw=904)
            # A single staggered, beat-responsive assembly, no toy-like constant spinning.
            for j,key in enumerate(('transient','demon','exciter','tune')):
                q=easeout((p-j*.045)/.25);self.full(f,key,k,age,164+211*j,302+13*(1-q),198,314,.8,q)
            self.caption(f,'FOUR SELECTED EFFECTS / ONE SIGNAL',28,475,ACID)
        elif name=='count':
            self.words(f,[('38',INK)],31,59,300,454,fg,p,k)
            self.words(f,[('EFFECTS.',INK),('ONE RACK.',INK)],484,147,84,445,fg,p,k,98)
            self.rect(f,490,367,433,4+3*self.beat[k],INK)
        elif name=='hero':
            self.text(f,'SKELLIERE',480,48,52,WHITE,align='center',maxw=910)
            self.picture(f,self.rack,480,291,886,392,.97+.03*e)
            self.text(f,'THE NOBLE ART OF SOUND',480,493,12,ACID,'mono','center')
        self.line(f,k,i+1,fg)
        # A brief rectangular editorial cut accent; no spirals or cover over product faces.
        if i and k-a<3:self.rect(f,0,0,960*(1-easeout((k-a+1)/3)),6,ACID)
        return f

def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('assets',type=Path,help='Folder containing the two verified GitHub capture ZIPs');p.add_argument('source',type=Path,help='Existing approved 30s AAC-bearing video');p.add_argument('output',type=Path);p.add_argument('--format',choices=FORMATS,default='hd');p.add_argument('--interaction',type=Path);p.add_argument('--renderer',type=Path);p.add_argument('--renderer-sha256');p.add_argument('--renderer-revision-file',type=Path);p.add_argument('--capture-output',type=Path);p.add_argument('--font-dir',default='/usr/share/fonts/opentype/inter');p.add_argument('--mono',default='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.renderer:
        if a.interaction or not a.renderer_sha256 or not a.renderer_revision_file or not a.capture_output:raise ValueError('renderer capture requires an exact hash and fresh capture-output folder, without --interaction')
        take=capture_interaction(a.renderer,a.renderer_sha256,a.capture_output,a.renderer_revision_file)
    else:take=InteractionTake(a.interaction) if a.interaction else None
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(a.source),'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-']);pcm=np.frombuffer(raw,dtype='<f4')[:480000]
    rack,panels=load_native_assets(*find_packs(a.assets));d=LiveEditorial(rack,panels,pcm,a.format,take,a.font_dir,a.mono)
    print('Native panel registrations:',{k:round(v.score,4) for k,v in panels.items()},'clock:',d.clock,'native interaction:',take is not None,flush=True);export(d,a.source,a.output)
if __name__=='__main__':main()
