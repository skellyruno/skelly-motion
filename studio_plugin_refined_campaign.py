"""Capture-first campaign refinement. Real UI frames, measured audio, one flagship.
R26 and earlier delivery files remain immutable. Multi-control takes are accepted
only after validating the native trace, each control ROI, and dry audio identity.
"""
from pathlib import Path
import csv, json, hashlib, argparse, zipfile, math
import cv2
import numpy as np
from studio_plugin_campaigns import Layout, Frames, checked, crop, audio, verify_pair, encode, digest, valid_box
from studio_product_editorial import BONE, INK, ACID, WHITE, bgr, probe
from studio_plugin_flagship import Flagship, Director, PROFILES, smooth, validate_windows, aba_audio
RATE=48000; FPS=24
NAMES=('Demon','Verb','Tape-Echo')
CONTROL_NAMES=(('PITCH','FORMANT'),('DECAY','PRE-DELAY','MIX'),('TIME','FEEDBACK','MIX'))
PROFILES2=(('DEMON','VOICE / TRANSFORMATION',(40,19,22),(243,175,160)),('VERB','DEPTH / ATMOSPHERE',(17,34,30),(182,230,202)),('TAPE ECHO','TIME / REPEATS',(41,31,22),(241,205,145)))

# Reusable intentional gestures. Normalized values map to actual native ranges.
GESTURES=(('Demon',31,7,(0,1),((.5,.24,.15,.95,2.75,3.7),(.5,.12,.55,1.35,2.8,3.8))),
          ('Verb',45,12,(0,1,3),((.35,.88,.12,.88,3.05,3.85),(.2,.45,.5,1.15,3.05,3.85),(.1,.9,.4,1.2,2.8,3.85))),
          ('Tape-Echo',44,20,(0,1,3),((.64,.72,.12,.65,3.0,3.85),(.33,.88,.55,1.25,3.05,3.85),(.1,.9,.30,1.10,2.85,3.85))))

def ease(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)

def estimated_layer(a):
    # Same R23 harmonic-center fallback, explicitly not isolated vocals.
    from scipy import signal,ndimage
    a=np.asarray(a,dtype='<f4')
    if a.shape!=(30*RATE,2) or not np.isfinite(a).all():raise ValueError('invalid soundtrack')
    f,_,z=signal.stft(a.mean(axis=1),fs=RATE,nperseg=2048,noverlap=1536)
    mag=abs(z);h=ndimage.median_filter(mag,size=(1,17));p=ndimage.median_filter(mag,size=(17,1));mask=h*h/(h*h+p*p+1e-16)
    band=ease((f-120)/180)*(1-ease((f-4500)/3500))
    _,y=signal.istft(z*mask*band[:,None],fs=RATE,nperseg=2048,noverlap=1536)
    return np.repeat(y[:len(a),None].astype('<f4'),2,axis=1)

def gestures():
    t=np.arange(120)/30
    for name,typ,start,keys,settings in GESTURES:
        cols=[]
        for lo,hi,rise,hold,release,end in settings:
            u=ease((t-rise)/(hold-rise))*(1-ease((t-release)/(end-release)));cols.append(lo+(hi-lo)*u)
        plan=np.column_stack(cols)
        if np.max(abs(np.diff(plan,axis=0)))>.06:raise ValueError('gesture exceeds native step limit')
        yield {'name':name,'type':typ,'start':start,'keys':list(keys),'input':name+'.f32','plan':name+'.txt','folder':name+'-take'},plan

def prepare_takes(original,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);layer=estimated_layer(audio(original,30));entries=[]
    for entry,plan in gestures():
        start=entry['start']*RATE;layer[start:start+4*RATE].tofile(root/entry['input']);np.savetxt(root/entry['plan'],plan,fmt='%.8f');entries.append(entry)
    (root/'plans.json').write_text(json.dumps(entries,indent=2));return entries

def validate_take(root,entry):
    root=Path(root);folder=root/entry['folder'];m=json.loads((folder/'take.json').read_text())
    keys=entry['keys'];expected=(2,entry['type'],30,120,48000)
    if (m.get('version'),m.get('type'),m.get('fps'),m.get('frames'),m.get('sample_rate'))!=expected:raise ValueError('take clock mismatch')
    if [c['key'] for c in m['controls']]!=keys or not 2<=len(keys)<=3 or len(set(keys))!=len(keys):raise ValueError('wrong controls')
    w,h=m['focus'];lat=m['latency'];
    if type(lat)!=int or not 0<=lat<4800 or not 0<w<=4096 or not 0<h<=4096:raise ValueError('invalid native dimensions/latency')
    for c in m['controls']:valid_box(c['box'],(h,w,3))
    plan=np.loadtxt(root/entry['plan']);
    if plan.shape!=(120,len(keys)) or not np.isfinite(plan).all() or np.min(plan)<.1 or np.max(plan)>.9 or np.max(abs(np.diff(plan,axis=0)))>.06001:raise ValueError('invalid gesture')
    with (folder/'events.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=120*len(keys):raise ValueError('incomplete native trace')
    count=np.zeros(len(keys),int);previous=None
    for j in range(120):
        im=cv2.imread(str(folder/f'focus-{j:04d}.png'))
        if im is None or im.shape!=(h,w,3):raise ValueError('incomplete image sequence')
        for z,key in enumerate(keys):
            e=rows[j*len(keys)+z];v=float(e['readback']);p=float(e['requested'])
            if (int(e['frame']),int(e['sample']),int(e['key']))!=(j,j*1600,key) or not (math.isfinite(v) and math.isfinite(p)) or abs(v-p)>1.1e-4 or abs(p-plan[j,z])>1e-6:raise ValueError('readback mismatch')
            x,y,bw,bh=m['controls'][z]['box'];r=im[y:y+bh:2,x:x+bw:2];changed=0 if previous is None else int(np.count_nonzero(np.any(r!=previous[y:y+bh:2,x:x+bw:2],axis=2)))
            if changed!=int(e['changed_pixels']):raise ValueError('native image trace mismatch')
            count[z]+=changed>0
        previous=im
    if list(count)!=[c['changed_frames'] for c in m['controls']] or min(count)<4:raise ValueError('control movement not verified')
    dry=np.fromfile(folder/'dry.f32',dtype='<f4').reshape(-1,2);wet=np.fromfile(folder/'processed.f32',dtype='<f4').reshape(-1,2);inp=np.fromfile(root/entry['input'],dtype='<f4').reshape(-1,2)
    if dry.shape!=(192000,2) or wet.shape!=dry.shape or not np.array_equal(dry,inp) or not np.isfinite(wet).all():raise ValueError('native PCM mismatch')
    if abs(float(np.max(abs(wet)))-m['peak'])>1e-5 or np.mean((wet-dry)**2)<1e-10:raise ValueError('invalid processed audio')
    for k in ('first','last'):
        im=cv2.imread(str(folder/f'context-{k}.png'))
        if im is None or im.shape[:2]!=tuple(reversed(m['context'])) or im.shape[1]!=3840:raise ValueError('missing 4K context')
    return {**entry,'folder':folder,'meta':m,'dry':dry,'wet':wet,'plan_values':plan,'counts':count.tolist()}

def remix_take(original,take):
    """Process only target layer, compensate native latency, restore original edges.
    No fabricated tail or volume boost. The last latency samples have no captured
    post-roll, so fade the actual difference to zero before the missing interval.
    """
    x=np.asarray(original,np.float32);d=take['dry'];w=take['wet'];lat=take['meta']['latency']
    if x.shape!=d.shape or w.shape!=d.shape or not np.isfinite(x).all() or not np.isfinite(d).all() or not np.isfinite(w).all() or type(lat)!=int or not 0<=lat<len(d):raise ValueError('mix clock')
    n=len(d)-lat;delta=np.zeros_like(d);delta[:n]=w[lat:]-d[:n]
    t=np.arange(len(d))/RATE
    gate=np.clip(t/.16,0,1)*np.clip((n/RATE-t)/.22,0,1);gate=gate*gate*(3-2*gate)
    delta*=gate[:,None].astype(np.float32)
    # Do not boost either signal. If needed only the delta is constrained to
    # prevent clipped remixes; use a single gain, and report it.
    positive=delta>0;negative=delta<0
    allowed=np.concatenate(((.985-x[positive])/delta[positive],(-.985-x[negative])/delta[negative]))
    gain=min(1.,max(0.,float(np.min(allowed)))) if allowed.size else 1.
    if gain<.15:raise ValueError('insufficient headroom for native effect')
    mixed=x+gain*delta
    if not np.isfinite(mixed).all() or np.max(abs(mixed))>1.001:raise ValueError('clipping')
    return mixed,{'latency':lat,'difference_energy':float(np.mean((mixed-x)**2)),'delta_gain':gain,'peak':float(np.max(abs(mixed)))}

def stage_audio(a,b):
    if a.shape!=b.shape or a.shape!=(192000,2) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('A/B clock mismatch')
    out=np.concatenate((a,b,a)).copy();n=576;r=np.linspace(0,1,n,dtype=np.float32)[:,None]
    for k in (0,192000,384000):out[k:k+n]*=r;out[k+192000-n:k+192000]*=r[::-1]
    return out

class RefinedDirector(Director):
    def __init__(self,size=(1920,1080)):
        super().__init__(size);self.grad={}
    def stage(self,bg):
        if bg not in self.grad:
            yy,xx=np.ogrid[:self.h,:self.w];r=np.sqrt(((xx-self.w*.74)/(self.w*.8))**2+((yy-self.h*.38)/(self.h*.8))**2);light=(np.clip(1-r,0,1)*12).astype(np.uint8);self.grad[bg]=np.clip(np.asarray(bgr(bg),np.int16)[None,None,:]+light[:,:,None],0,255).astype(np.uint8)
        return self.grad[bg].copy()
    def top_line(self,f,section,fg):
        self.text(f,'SKELL AUDIO   /   SKELLIERE',35,23,12,fg,'mono',maxw=650);self.text(f,section,925,23,12,fg,'mono','right',maxw=230);self.rect(f,35,45,890,1,fg)
    def open_macro(self,panel,k):
        f=self.stage((13,19,17));u=smooth(k/41);h,w=panel.shape[:2]
        # Complete native artwork area, not a reconstructed control. Use a slow
        # push in the real source pixels; only first scene omits the full rack.
        x0=round(.06*w);y0=round(.08*h);x1=round(.94*w);y1=round(.69*h)
        detail=panel[y0:y1,x0:x1];self.picture(f,detail,715,265,410,460,.98+.04*u,False)
        self.rect(f,35,81,53,3,ACID);self.text(f,'WAKE',35,111-8*u,114,WHITE,maxw=457);self.text(f,'THE',35,232-8*u,105,WHITE,maxw=457);self.text(f,'SIGNAL.',35,345-8*u,86,ACID,maxw=457)
        self.tag(f,'MODULAR SOUND / ORIGINAL HARDWARE','01 / SIGNAL',WHITE);return f
    def multi(self,i,panel,boxes,p,stage=1,study=False):
        name,subtitle,bg,accent=PROFILES2[i];dark=not study or stage==1;fg=WHITE if dark else INK;accent=accent if dark else INK
        f=self.stage(bg) if dark else self.canvas(BONE);self.top_line(f,f'0{i+1} / {"EFFECT STUDY" if study else "PERFORMANCE"}',fg)
        left=318 if i==1 else 35
        self.text(f,name,left,70,77,fg,maxw=610)
        self.text(f,subtitle,left+3,146,19,accent,'mono',maxw=585)
        label=('WITH EFFECT' if stage==1 else 'ORIGINAL MIX' if stage==0 else 'ORIGINAL MIX / RETURN') if study else ('PITCH + FORMANT' if i==0 else 'DECAY + PRE-DELAY + MIX' if i==1 else 'TIME + FEEDBACK + MIX')
        self.text(f,label,left+3,184,17,accent,'medium',maxw=585)
        # Keep the entire actual faceplate visible; the reverb composition
        # reverses the stage instead of repeating the same split-screen.
        self.picture(f,panel,166 if i==1 else 789,274,240,436,.985+.015*smooth(p),False)
        self.rect(f,296 if i==1 else 650,63 if i==1 else 184,1,414 if i==1 else 294,accent)
        n=len(boxes);bw=274 if n==2 else 194;spacing=292 if n==2 else 202
        for j,box in enumerate(boxes):
            detail=crop(panel,box);cx=(318 if i==1 else 35)+bw/2+j*spacing
            self.picture(f,detail,cx,340,bw,246,.985+.015*smooth(p),False)
        self.tag(f,'ORIGINAL RECORDING / NATIVE DSP' if study else 'REAL CONTROLS / RECORDED PERFORMANCE','SKELLIERE',fg)
        if study:self.rect(f,32,496,896*((stage+p)/3),3,accent)
        return f
    def legacy(self,i,panel,macro,p,stage=1,study=False):
        name,subtitle,bg,accent=PROFILES2[i];dark=not study or stage==1;fg=WHITE if dark else INK;accent=accent if dark else INK
        f=self.stage(bg) if dark else self.canvas(BONE);self.top_line(f,f'0{i+1} / {"EFFECT STUDY" if study else "PERFORMANCE"}',fg)
        self.text(f,name,35,70,77,fg,maxw=670);self.text(f,subtitle,38,146,19,accent,'mono',maxw=650)
        self.picture(f,panel,789,274,240,436,1,False);self.rect(f,650,184,1,294,accent)
        self.picture(f,macro,342,322,560,285,.975+.025*smooth(p),False)
        label=('WITH EFFECT' if stage==1 else 'ORIGINAL MIX' if stage==0 else 'ORIGINAL MIX / RETURN') if study else 'RECORDED NATIVE PERFORMANCE'
        self.tag(f,label,'SKELLIERE',fg);return f

class NewFlagship(Flagship):
    def __init__(self,rack,panels,performance,native,spots,takes,size):
        super().__init__(rack,panels,performance,native,spots,size);self.ref=RefinedDirector(size);self.takes=takes
    def frame(self,k):
        # Parent enforces chronological source playback. Retain approved
        # layout and precise edit clock elsewhere; replace only chosen scenes.
        f=super().frame(k);t=k/FPS
        if k<42:return self.ref.open_macro(self.panels['MixHead'],k)
        for i,e in enumerate(self.spots):
            if e['start']<=t<e['start']+4:
                p=(t-e['start'])/4
                if i in self.takes:
                    take=self.takes[i];j=int((k-e['start']*24)*30/24);panel=cv2.imread(str(take['folder']/f'focus-{j:04d}.png'))
                    return self.ref.multi(i,panel,[x['box'] for x in take['meta']['controls']],p)
                im=self.performance.im
                return self.ref.legacy(i,crop(im,e['box']),crop(im,e['macro_box']),p)
        return f

def run(manifest,out,take_root=None,preview=False):
    cv2.setNumThreads(1);raw=json.loads(Path(manifest).read_text());base=Path(manifest).resolve().parent
    if raw.get('version')!=1:raise ValueError('invalid campaign')
    paths={k:checked(base/v['path'],v['sha256']) for k,v in raw['sources'].items()};spots=validate_windows(raw['spots']);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'campaign.json').exists():raise FileExistsError(out/'campaign.json')
    rack=cv2.imread(str(paths['rack']));panels={}
    with zipfile.ZipFile(paths['catalog']) as z:
        for name,e in raw['panels'].items():
            data=z.read(e['entry']);
            if hashlib.sha256(data).hexdigest()!=e['sha256']:raise ValueError('capture digest mismatch')
            panels[name]=crop(cv2.imdecode(np.frombuffer(data,np.uint8),1),e['box'])
    original=audio(paths['original'],30);processed=audio(paths['performance'],30);takes={};reports={}
    # The legacy A/B must still correspond to exact music window.
    for e in spots:verify_pair(audio(paths[e['ab']],8),original,processed,e['start'])
    if take_root:
        root=Path(take_root);entries=json.loads((root/'plans.json').read_text());layer=estimated_layer(original)
        for i,e in enumerate(spots):
            candidates=[q for q in entries if q['name']==NAMES[i] and q['start']==e['start']]
            if len(candidates)!=1:raise ValueError('missing or duplicate take')
            take=validate_take(root,candidates[0]);start=e['start']*RATE;end=start+4*RATE
            if not np.array_equal(take['dry'],layer[start:end]):raise ValueError('take does not match soundtrack layer')
            pair,report=remix_take(original[start:end],take);processed[start:end]=pair;takes[i]=take;reports[e['name']]={**report,'changed_frames':take['counts'],'keys':take['keys'],'source':'estimated harmonic center (not isolated vocal)'}
    size=(960,540) if preview else (1920,1080);d=NewFlagship(rack,panels,paths['performance'],paths['native'],spots,takes,size)
    films=[]
    try:films.append({'kind':'flagship',**encode(out/'01-Skelliere-Signal-Refined.mp4',(d.frame(k) for k in range(720)),720,processed,size=size)})
    finally:d.close()
    print('flagship verified',flush=True)
    for i,e in enumerate(spots):
        ref=RefinedDirector(size);src=Frames(paths['performance'],e['start'],96);first=src.frame(0);start=e['start']*RATE;end=start+4*RATE
        if i in takes:pcm=stage_audio(original[start:end],processed[start:end]);take=takes[i];first_native=cv2.imread(str(take['folder']/'focus-0000.png'))
        else:pcm=aba_audio(paths[e['ab']]);take=None
        def frames():
            for k in range(288):
                stage=k//96;p=(k%96)/95
                if take:
                    panel=cv2.imread(str(take['folder']/f'focus-{(k-96)*30//24:04d}.png')) if stage==1 else first_native
                    yield ref.multi(i,panel,[c['box'] for c in take['meta']['controls']],p,stage,True)
                else:
                    im=src.frame(k-96) if stage==1 else first
                    yield ref.legacy(i,crop(im,e['box']),crop(im,e['macro_box']),p,stage,True)
        try:films.append({'kind':'native-aba','effect':e['name'],**encode(out/f'{i+2:02d}-{e["ab"]}-Refined.mp4',frames(),288,pcm,size=size)})
        finally:src.close()
        print(e['name'],'verified',flush=True)
    report={'version':1,'draft':True,'films':films,'new_performances':reports,'note':'Genuine attached controls; residual original mix preserved; external return to dry, not native bypass. No extended tail beyond capture. Earlier movies untouched.'}
    with (out/'campaign.json').open('x') as f:json.dump(report,f,indent=2)
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('output');p.add_argument('--takes');p.add_argument('--preview',action='store_true');p.add_argument('--prepare-takes',action='store_true');a=p.parse_args()
    if a.prepare_takes:
        manifest=Path(a.manifest);raw=json.loads(manifest.read_text());e=raw['sources']['original'];print(json.dumps(prepare_takes(checked(manifest.resolve().parent/e['path'],e['sha256']),a.output),indent=2))
    else:print(json.dumps(run(a.manifest,a.output,a.takes,a.preview),indent=2))
