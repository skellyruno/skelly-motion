"""R26 flagship and effect studies from verified source films. No new DSP.
One selected flagship; previous versions untouched. Actual processed audio and
native performance pixels remain synchronized to their original recorded time.
The A/B/A studies use exactly the same source phrase and gain, not fake bypass.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, subprocess, tempfile, zipfile
import cv2
import numpy as np
from studio_product_editorial import BONE, INK, ACID, WHITE, bgr, audio_hash, probe, export
from studio_plugin_campaigns import Layout, Frames, checked, crop, audio, verify_pair, encode, digest
FPS=24; RATE=48000
# These are full four-second performance windows from the verified R24 movie.
# Changing the soundtrack or timing invalidates the source manifest.
WINDOWS=((7,11),(12,16),(20,24))
PROFILES=(('DEMON','DEEPER','FORMANT.',(70,22,25),(247,220,195)),
          ('SKELL VERB','OPEN','THE SPACE.',(27,47,39),(193,232,209)),
          ('TAPE ECHO','LET IT','REPEAT.',(46,39,29),(236,199,139)))

def smooth(x):
    x=float(np.clip(x,0,1));return x*x*(3-2*x)

def validate_windows(spots):
    if len(spots)!=3 or tuple((x['start'],x['start']+4) for x in spots)!=WINDOWS:
        raise ValueError('R24 performances must retain their exact clocks')
    for e in spots:
        if 'macro_box' not in e:raise ValueError('verified control crop required')
    return spots

def aba_audio(path):
    pair=audio(path,8);a,b=np.split(pair,2)
    if float(np.mean((a-b)**2))<1e-10:raise ValueError('identical audio comparison')
    # Identical gain and identical first/last phrase; edge fades only at the
    # edit boundaries, never amplify or manufacture DSP differences.
    out=np.concatenate((a,b,a)).copy();n=576;r=np.linspace(0,1,n,dtype=np.float32)[:,None]
    for k in (0,4*RATE,8*RATE):
        out[k:k+n]*=r;out[k+4*RATE-n:k+4*RATE]*=r[::-1]
    return out

class Director(Layout):
    def canvas(self,bg):
        f=np.empty((self.h,self.w,3),np.uint8);f[:]=bgr(bg);return f
    def rule(self,f,fg): self.rect(f,32,496,896,1,fg)
    def tag(self,f,left,right,fg):
        self.rule(f,fg);self.text(f,left,32,508,12,fg,'mono',maxw=680);self.text(f,right,928,508,12,fg,'mono','right',maxw=210)
    def picture_zoom(self,f,im,rect,p=0.,shadow=False):
        x,y,w,h=rect;self.picture(f,im,x,y,w,h,.96+.04*smooth(p),shadow)
    def native(self,f,panel,macro,i,p,*,study=False,stage=1):
        name,line1,line2,bg,accent=PROFILES[i]
        # Full panels are always visible, with native control-cell crops beside
        # them. Composition differs per effect; no synthetic knobs or values.
        fg=WHITE if stage==1 or not study else INK
        if i==0:
            self.picture_zoom(f,panel,(745,263,250,448),p,True)
            self.text(f,name,32,30,67,fg,maxw=570)
            self.text(f,line1+' '+line2,35,105,26,accent if stage==1 or not study else INK,maxw=570)
            self.picture_zoom(f,macro,(288,313,360,330),p,False)
            self.rect(f,510,150,2,315,accent if stage==1 or not study else INK)
        elif i==1:
            self.picture_zoom(f,panel,(204,263,262,448),p,True)
            self.text(f,name,385,28,67,fg,maxw=540)
            self.text(f,line1,385,105,47,fg,maxw=540)
            self.text(f,line2,385,157,47,accent if stage==1 or not study else INK,maxw=540)
            self.picture_zoom(f,macro,(650,351,330,270),p,False)
        else:
            self.text(f,name,32,28,66,fg,maxw=590)
            self.text(f,line1+' '+line2,34,101,30,accent if stage==1 or not study else INK,maxw=570)
            self.picture_zoom(f,panel,(742,265,245,448),p,True)
            self.picture_zoom(f,macro,(320,315,352,333),p,False)
            self.rect(f,527,153,2,318,accent if stage==1 or not study else INK)
        label=('WITH EFFECT' if stage==1 else 'ORIGINAL MIX' if stage==0 else 'ORIGINAL MIX / RETURN') if study else 'RECORDED NATIVE PERFORMANCE'
        self.tag(f,label,'SKELLIERE',fg)
        if study:
            self.rect(f,32,496,896*((stage+p)/3),3,accent if stage==1 else INK)
        return f

class Flagship(Director):
    def __init__(self,rack,panels,performance,native,spots,size=(1920,1080)):
        super().__init__(size);self.rack=rack;self.panels=panels;self.spots=validate_windows(spots)
        self.performance=Frames(performance,0,720);self.chorus=Frames(native,8,96);self.last=-1
    def close(self):self.performance.close();self.chorus.close()
    def frame(self,k):
        if k!=self.last+1 or not 0<=k<720:raise ValueError('flagship requires chronological render')
        self.last=k;t=k/FPS
        if t<1.75:
            # Product visible from the opening frame. Typography on real UI
            # artwork rather than another static black title-only sequence.
            f=self.canvas(INK);u=smooth(t/1.75)
            self.picture_zoom(f,self.rack,(689,264,488,475),u)
            self.rect(f,0,0,425,540,INK)
            self.text(f,'WAKE',30,96-18*u,104,WHITE,maxw=383)
            self.text(f,'THE',30,208-18*u,104,WHITE,maxw=383)
            self.text(f,'SIGNAL.',30,320-18*u,83,ACID,maxw=383)
            self.tag(f,'SKELL AUDIO / MODULAR EFFECT RACK','01 / SIGNAL',WHITE)
        elif t<4.75:
            f=self.canvas(BONE);u=smooth((t-1.75)/3)
            self.text(f,'YOUR',30,86,105,INK,maxw=300);self.text(f,'SOUND.',30,198,82,INK,maxw=300)
            self.text(f,'YOUR CHAIN.',33,304,32,INK,maxw=300)
            self.picture_zoom(f,self.rack,(629,264,606,438),u,True)
            self.tag(f,'SKELLIERE / REAL INTERFACE','02 / RACK',INK)
        elif t<7:
            f=self.canvas(INK);u=smooth((t-4.75)/2.25)
            # Existing true native chorus recording, not an audible chorus demo.
            panel=self.chorus.frame(k-114)
            self.picture_zoom(f,panel,(237,258,230,456),u,True)
            self.picture_zoom(f,self.panels['Soother'],(425,258,195,456),u,True)
            self.text(f,'SHAPE.',560,94,78,WHITE,maxw=370)
            self.text(f,'MOVE.',560,184,78,ACID,maxw=370)
            self.text(f,'WIDEN.',560,274,78,WHITE,maxw=370)
            self.tag(f,'TWIN CHORUS / SOOTHER','03 / MOTION',WHITE)
        elif 7<=t<11 or 12<=t<16 or 20<=t<24:
            i=0 if t<11 else 1 if t<16 else 2;e=self.spots[i];p=(t-e['start'])/4
            im=self.performance.frame(k);f=self.canvas(PROFILES[i][3]);self.native(f,crop(im,e['box']),crop(im,e['macro_box']),i,p)
        elif t<12:
            f=self.canvas(BONE);u=smooth(t-11)
            self.text(f,'COLOR',34,57,145,INK,maxw=870);self.text(f,'OUTSIDE.',34,210,125,INK,maxw=880)
            self.rect(f,32,362,896*u,7,INK)
            self.tag(f,'CHARACTER / CONTROL','04 / COLOR',INK)
        elif t<20:
            f=self.canvas(BONE);u=smooth((t-16)/4)
            self.text(f,'MAKE',32,65,112,INK,maxw=320);self.text(f,'IT YOURS.',32,202,72,INK,maxw=320)
            self.text(f,'TONE / COLOR / PITCH',34,352,14,INK,'mono',maxw=362)
            for j,name in enumerate(('RubyQ','MixHead','Tune')):
                self.picture_zoom(f,self.panels[name],(475+175*j,263,174,425),u,True)
            self.tag(f,'THREE REAL EFFECT FACEPLATES','05 / PALETTE',INK)
        elif t<26:
            f=self.canvas(ACID);u=smooth((t-24)/2)
            self.text(f,'38',32,52,225,INK,maxw=325)
            self.text(f,'EFFECTS.',36,273,61,INK,maxw=327)
            self.text(f,'ONE RACK.',36,355,51,INK,maxw=327)
            for j,name in enumerate(('Demon','Verb','Tape Echo')):
                self.picture_zoom(f,self.panels[name],(465+177*j,263,172,432),u,True)
            self.tag(f,'SKELL AUDIO / SKELLIERE','06 / COLLECTION',INK)
        else:
            f=self.canvas(INK);u=smooth((t-26)/2.2)
            self.text(f,'SKELLIERE',480,23,77,WHITE,align='center',maxw=900)
            self.picture_zoom(f,self.rack,(480,293,880,396),u,True)
            self.tag(f,'THE NOBLE ART OF SOUND','SKELL AUDIO',ACID)
        # Small editorial wipe at selected non-performance cuts only. Native
        # control pixels stay unobscured during audible performance windows.
        for start in (42,114,264,384,576,624):
            if start<=k<start+5:
                self.rect(f,0,0,960*(1-smooth((k-start)/5)),5,ACID)
        return f

def study(movie,ab,entry,i,output,size=(1920,1080)):
    d=Director(size);src=Frames(movie,entry['start'],96)
    first=src.frame(0);pcm=aba_audio(ab)
    def frames():
        for k in range(288):
            stage=k//96;p=(k%96)/95;im=src.frame(k-96) if stage==1 else first
            f=d.canvas(PROFILES[i][3] if stage==1 else BONE)
            yield d.native(f,crop(im,entry['box']),crop(im,entry['macro_box']),i,p,study=True,stage=stage)
    try:return encode(output,frames(),288,pcm,size=size)
    finally:src.close()

def run(manifest,out,*,preview=False):
    cv2.setNumThreads(1);manifest=Path(manifest);raw=json.loads(manifest.read_text());base=manifest.resolve().parent
    if raw.get('version')!=1:raise ValueError('invalid campaign manifest')
    paths={k:checked(base/v['path'],v['sha256']) for k,v in raw['sources'].items()};spots=validate_windows(raw['spots']);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'campaign.json').exists():raise FileExistsError(out/'campaign.json')
    rack=cv2.imread(str(paths['rack']));panels={}
    with zipfile.ZipFile(paths['catalog']) as z:
        for name,e in raw['panels'].items():
            data=z.read(e['entry'])
            if hashlib.sha256(data).hexdigest()!=e['sha256']:raise ValueError('capture digest mismatch')
            panels[name]=crop(cv2.imdecode(np.frombuffer(data,np.uint8),1),e['box'])
    original=audio(paths['original'],30);processed=audio(paths['performance'],30)
    # Verify every study before publishing any film.
    for e in spots:verify_pair(audio(paths[e['ab']],8),original,processed,e['start'])
    size=(960,540) if preview else (1920,1080);d=Flagship(rack,panels,paths['performance'],paths['native'],spots,size)
    target=out/'01-Skelliere-Signal.mp4'
    try:export(d,paths['performance'],target)
    finally:d.close()
    films=[{'kind':'flagship','file':target.name,'sha256':digest(target),'frames':720,'duration':30,'audio_hash':audio_hash(target),'resolution':list(size)}]
    print('flagship verified',flush=True)
    for i,e in enumerate(spots):
        film=study(paths['performance'],paths[e['ab']],e,i,out/f'{i+2:02d}-{e["ab"]}-ABA.mp4',size)
        films.append({'kind':'native-aba','effect':e['name'],**film});print(e['name'],'verified',flush=True)
    report={'version':1,'draft':True,'sources':{k:v['sha256'] for k,v in raw['sources'].items()},'films':films,'notes':'New edit only. No new native processing, no isolated stems. Flagship retains exact R24 processed AAC and corresponding capture windows. A/B/A repeats existing native recordings at same gain; return is editorial, not native bypass.'}
    with (out/'campaign.json').open('x') as f:json.dump(report,f,indent=2)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('output');p.add_argument('--preview',action='store_true');a=p.parse_args();print(json.dumps(run(a.manifest,a.output,preview=a.preview),indent=2))
