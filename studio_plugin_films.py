"""Skell Motion plugin-film feature: local registered adapters, measured performances.

A renderer adapter speaks the existing Quick4 --module-performance protocol.
No arbitrary binaries or parameter IDs are accepted from the browser. Other
plugins can register compatible adapters without changes to the director.
"""
from __future__ import annotations
import csv, hashlib, json, math, os, re, shutil, subprocess, tempfile, time, uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable
import numpy as np
from studio_product_performance_campaign import (
    RATE, FRAMES, SAMPLES, digest, renderer_manifest, segment, verify_take, roi_camera,
)

DURATION = 30
FPS = 24
STYLE = 'signal-editorial-v1'
FORMATS = {'hd': (1920,1080), 'preview': (960,540)}
ROLES = {'estimated', 'supplied', 'skell-separator'}
ID = re.compile(r'^[a-z0-9][a-z0-9_-]{0,47}$')
HEX = re.compile(r'^[a-f0-9]{64}$')

@dataclass(frozen=True)
class Performance:
    effect: str
    type: int
    knob: int
    label: str
    start: int
    rest: float
    target: float
    caption: str

    def validate(self):
        if not all(isinstance(s,str) and 0<len(s)<=80 and not any(ord(c)<32 for c in s) for s in (self.effect,self.label,self.caption)):
            raise ValueError('invalid performance names')
        if any(type(v)!=int for v in (self.type,self.knob,self.start)) or not (0<=self.type<=10000 and 0<=self.knob<=1000 and 48<=self.start<=576):
            raise ValueError('invalid performance address or window')
        if any(type(v) not in (float,int) or not math.isfinite(v) or not .1<=v<=.9 for v in (self.rest,self.target)) or abs(self.rest-self.target)<.05:
            raise ValueError('invalid normalized automation')
        return self

    def plan(self):
        """One smooth movement, extended hold, one return. Never chase transients."""
        self.validate();t=np.arange(FRAMES)/30
        def smooth(x):
            x=np.clip(x,0,1);return x*x*(3-2*x)
        return self.rest+(self.target-self.rest)*smooth((t-.22)/.85)*(1-smooth((t-2.85)/.82))

@dataclass(frozen=True)
class Adapter:
    id: str
    name: str
    manifest: Path
    profiles: tuple[Performance,...]
    hero: Path|None = None
    hero_sha256: str|None = None

    def validate(self, *, verify_binary=True):
        if not ID.fullmatch(self.id) or not isinstance(self.name,str) or not 1<=len(self.name)<=80 or not 1<=len(self.profiles)<=5:
            raise ValueError('invalid plugin adapter')
        for p in self.profiles:p.validate()
        ordered=sorted(self.profiles,key=lambda p:p.start)
        if any(b.start<a.start+96 for a,b in zip(ordered,ordered[1:])):raise ValueError('overlapping performances')
        if verify_binary:renderer_manifest(self.manifest)
        if self.hero is not None:
            if not self.hero.is_file() or not isinstance(self.hero_sha256,str) or digest(self.hero)!=self.hero_sha256:raise ValueError('hero capture digest mismatch')
        return self

# The registry is an operator-owned local file, never an uploaded browser payload.
def registry(path):
    if not path:return {}
    path=Path(path).resolve()
    if path.stat().st_size>65536:raise ValueError('plugin adapter registry too large')
    raw=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw,dict) or set(raw)!={'version','plugins'} or type(raw['version'])!=int or raw['version']!=1 or not isinstance(raw['plugins'],list) or len(raw['plugins'])>64:raise ValueError('invalid plugin adapter registry')
    result={}
    for obj in raw['plugins']:
        if not isinstance(obj,dict) or set(obj)-{'id','name','manifest','profiles','hero','hero_sha256'} or not {'id','name','manifest','profiles'}<=set(obj):raise ValueError('invalid plugin registry entry')
        if not isinstance(obj['profiles'],list) or not isinstance(obj['manifest'],str):raise ValueError('invalid adapter configuration')
        p=tuple(Performance(**x).validate() for x in obj['profiles'])
        hero=(path.parent/obj['hero']).resolve() if obj.get('hero') else None
        a=Adapter(obj['id'],obj['name'],(path.parent/obj['manifest']).resolve(),p,hero,obj.get('hero_sha256')).validate(verify_binary=False)
        if a.id in result:raise ValueError('duplicate plugin ID')
        result[a.id]=a
    return result


def decode_song(path, *, apply_headroom=True):
    # One sample clock. Do not encode/redecode before passing input to capture.
    cmd=['ffmpeg','-v','error','-nostdin','-i',str(path),'-map','0:a:0','-t','30','-ar','48000','-ac','2','-f','f32le','-']
    raw=subprocess.check_output(cmd,timeout=120);x=np.frombuffer(raw,dtype='<f4')
    if len(x)!=DURATION*RATE*2 or not np.isfinite(x).all():raise ValueError('provide at least 30 seconds of finite stereo audio')
    x=x.reshape(-1,2).copy();peak=float(np.max(abs(x)))
    if peak<1e-6:raise ValueError('silent song')
    # Fixed common input gain leaves room for actual wet effect differences.
    gain=min(1.,.89/peak) if apply_headroom else 1.
    return np.asarray(x*gain,dtype='<f4'),gain


def pick_layer(mix, supplied=None, *, separator=None,cancel=lambda:None):
    """Explicit provenance. No claim that the estimated fallback is an isolated vocal."""
    if supplied is not None:
        target=np.asarray(supplied,dtype='<f4');mode='supplied aligned layer'
    elif separator is not None:
        from studio_skell_separator import separate_stereo
        target=separate_stereo(mix,separator,cancel=cancel)['voice'];mode='Skell Separator estimated voice'
    else:
        from studio_product_audible import split
        target,_,mode=split(mix)
    if target.shape!=mix.shape or not np.isfinite(target).all() or np.max(abs(target))>1 or np.mean(target*target)<1e-10:raise ValueError('invalid aligned audio layer')
    return target,mode


def run_child(cmd,cancel=lambda:None,timeout=600):
    # Child renderer is locally registered and digest-pinned, not a browser path.
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen(list(map(str,cmd)),stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=os.name!='nt')
        try:
            end=time.monotonic()+timeout
            while p.poll() is None:
                cancel()
                if time.monotonic()>end:raise TimeoutError('native capture timed out')
                time.sleep(.15)
            if p.returncode:
                log.seek(0);raise RuntimeError('native capture failed: '+log.read()[-500:].decode(errors='replace'))
        finally:
            if p.poll() is None:
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                else:
                    import signal
                    os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()


def capture_identity(adapter,p,layer):
    r,pin=renderer_manifest(adapter.manifest)
    plan=p.plan();pcm=segment(layer,p.start)
    identity={'version':1,'adapter':adapter.id,'renderer':pin,'profile':asdict(p),'pcm':hashlib.sha256(pcm.tobytes()).hexdigest(),'plan':plan.tolist(),'scale':2}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return r,identity,key,pcm,plan


def check_take(folder,p,pcm,plan,*,decode=True):
    proof=verify_take(folder,pcm,plan,type_id=p.type,knob=p.knob,scale=2,decode=decode,context_aspect=None)
    if not 0<=proof['metadata']['latency']<=RATE//4:raise ValueError('reported native latency exceeds the supported compensation budget')
    return proof


def capture(adapter,p,layer,cache,*,cancel=lambda:None,import_take=None):
    r,identity,key,pcm,plan=capture_identity(adapter,p,layer)
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    folder=cache/key;seal=folder/'seal.json'
    if seal.is_file():
        proof=check_take(folder,p,pcm,plan,decode=False)
        if json.loads(seal.read_text())!=json.loads(json.dumps({'identity':identity,'proof':proof})):raise ValueError('cached take integrity mismatch')
    else:
        if folder.exists():raise ValueError('incomplete capture is preserved; use a clean cache')
        stage=cache/(key+'.incomplete-'+uuid.uuid4().hex[:12]);cancel()
        if import_take is not None:
            # Trusted local import only; full native verification before adoption.
            shutil.copytree(import_take,stage)
        else:
            with tempfile.TemporaryDirectory() as td:
                audio=Path(td)/'input.f32';schedule=Path(td)/'plan.txt';pcm.tofile(audio);np.savetxt(schedule,plan,fmt='%.9f')
                cmd=[r,'--module-performance',audio,schedule,stage,str(p.type),str(p.knob),'2']
                if os.name!='nt':cmd=['xvfb-run','-a','-s','-screen 0 1920x1200x24',*cmd]
                run_child(cmd,cancel=cancel)
        proof=check_take(stage,p,pcm,plan)
        renderer_manifest(adapter.manifest);cancel()
        (stage/'seal.json').write_text(json.dumps({'identity':identity,'proof':proof}))
        stage.rename(folder)
    return {'profile':p,'folder':folder,**proof}


def smooth_gate():
    # Very short edges protect the continuity; long held native settings are
    # heard at full captured strength. This is NOT actual native bypass.
    t=np.arange(SAMPLES)/RATE
    def smooth(x):
        x=np.clip(x,0,1);return x*x*(3-2*x)
    return (smooth((t-.06)/.18)*(1-smooth((t-3.75)/.22))).astype('<f4')[:,None]


def mix_takes(mix,layer,takes):
    """Sample-aligned complementary remix. No fake delay, gain boost or limiter."""
    out=np.asarray(mix,dtype='<f4').copy();report=[];last=0
    for take in sorted(takes,key=lambda t:t['profile'].start):
        p=take['profile'];off=p.start*2000;end=off+SAMPLES
        if off<last or end>len(out):raise ValueError('overlapping take')
        last=end;dry=segment(layer,p.start);wet=np.fromfile(take['folder']/'processed.f32',dtype='<f4').reshape(-1,2)
        if wet.shape!=dry.shape or not np.isfinite(wet).all() or not np.array_equal(np.fromfile(take['folder']/'dry.f32',dtype='<f4').reshape(-1,2),dry):raise ValueError('native audio source mismatch')
        # Align the plugin's reported output delay to its input sample clock.
        # The capture contains no post-roll; use original dry for the unavailable
        # final samples rather than fabricating a tail. The return envelope
        # also reaches zero before that boundary.
        latency=int(take['metadata']['latency'])
        if not 0<=latency<=RATE//4:raise ValueError('invalid latency compensation')
        aligned=wet.copy() if latency==0 else np.concatenate((wet[latency:],dry[-latency:]))
        gate=smooth_gate()
        if latency:
            endwet=SAMPLES-latency;fade=min(RATE//20,endwet)
            gate[endwet:]=0;gate[endwet-fade:endwet]*=np.linspace(1,0,fade,dtype='<f4')[:,None]
        base=mix[off:end];delta=(aligned-dry)*gate;gain=1.
        pos=delta>0;neg=delta<0
        if pos.any():gain=min(gain,float(np.min((.999-base[pos])/delta[pos])))
        if neg.any():gain=min(gain,float(np.min((-.999-base[neg])/delta[neg])))
        if gain<.05:raise ValueError('not enough mix headroom for audible demonstration')
        out[off:end]=base+delta*gain
        rms=lambda a:float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
        report.append({'effect':p.effect,'parameter':p.label,'start_seconds':p.start/24,'rest':p.rest,'target':p.target,'wet_difference_rms':rms(delta*gain),'mix_rms':rms(base),'difference_gain':gain,'reported_latency_samples':latency,'relative_delta_db':20*math.log10(max(rms(delta*gain),1e-12)/max(rms(base),1e-12)),'return':'editorial smooth return; no native bypass'})
    if not np.isfinite(out).all() or np.max(abs(out))>1.000001:raise ValueError('invalid delivery mix')
    return out,report


def render(adapter,takes,mixed,output,mode,quality='hd',*,cancel=lambda:None,progress=lambda *_:None,showcase_only=False):
    """Generic capture-first director: full native panels, precise control crop,
    calm editorial layout. No product-specific hardcoded artwork or knob geometry.
    """
    import cv2
    from studio_product_editorial import Editorial, BONE, INK, ACID, WHITE, bgr, probe
    from studio_product_cinema import camera_view
    if not takes:raise ValueError('no verified native performances')
    w,h=FORMATS[quality];output=Path(output)
    if output.exists():raise FileExistsError(output)
    takes=sorted(takes,key=lambda t:t['profile'].start)
    class Director(Editorial):
        def __init__(self):
            self.w,self.h=w,h;self.s=w/960;self.font_dir=Path('/usr/share/fonts/opentype/inter');self.mono=Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');self.windows={k:t for t in takes for k in range(t['profile'].start,t['profile'].start+96)}
            self.hero=cv2.imread(str(adapter.hero or takes[0]['folder']/'context-first.png'))
            self.panels=[cv2.imread(str(t['folder']/'focus-0000.png')) for t in takes]
            if self.hero is None or any(x is None for x in self.panels):raise ValueError('missing native imagery')
            self.bg={c:np.full((h,w,3),bgr(c),np.uint8) for c in (BONE,INK)}
        def frame(self,k):
            t=self.windows.get(k);a=k/24
            if t is not None:
                p=t['profile'];i=k-p.start;j=i*30//24;m=t['metadata'];panel=cv2.imread(str(t['folder']/f'focus-{j:04d}.png'))
                if panel is None:raise ValueError('missing native frame')
                dark=(takes.index(t)%2==0);bg=INK if dark else BONE;fg=WHITE if dark else INK;acc=ACID if dark else INK;f=self.bg[bg].copy()
                # Deliberate split with clear gutters. The complete effect remains
                # visible, macro contains the entire target control and readout.
                self.text(f,p.effect.upper(),38,32,73,fg,maxw=884);self.text(f,p.caption.upper(),40,106,19,acc,'mono',maxw=610)
                self.picture(f,panel,770,318,268,375,1.,True)
                # Use original control bounds plus modest padding, not an arbitrary
                # magnified rectangle that clips adjacent labels. Center within its
                # actual panel geometry; preserve uniform scale via aspect ratio.
                rx,ry,rw,rh=map(int,m['control']);iw,ih=m['focus']
                # Exact native cell bounds (including caption/value) are more legible
                # than a wide crop that bisects neighbouring labels.
                cell=panel[ry:ry+rh,rx:rx+rw];u=i/95
                self.picture(f,cell,280,333,470,348,.97+.03*u,True)
                # Overlay nothing on controls; the text is outside the native image.
                self.rect(f,530,159,2,348,acc);self.text(f,p.label.upper(),555,166,18,fg,'mono',maxw=100)
                phase='RISE' if i<27 else 'HOLD' if i<69 else 'RETURN'
                self.text(f,phase,555,197,14,acc,'mono',maxw=100)
                self.text(f,('RECORDED CONTROLS / ORIGINAL SOUNDTRACK' if showcase_only else 'NATIVE DSP / '+('ESTIMATED LAYER' if 'estimated' in mode.lower() else 'ALIGNED STEM')),40,519,12,fg,'mono',maxw=610);self.text(f,'SKELL MOTION',920,519,12,fg,'mono','right',maxw=180)
                # Very short edge wipe only; never obscure the control.
                if i<7:self.rect(f,0,0,960*(1-i/7),5,ACID)
                return f
            # A coherent campaign, not unrelated footage reused from an older song.
            dark=k<48 or k>=624;bg=INK if dark else BONE;fg=WHITE if dark else INK;f=self.bg[bg].copy()
            if k<48:
                self.text(f,'WAKE' if showcase_only else 'HEAR',42,78,172,WHITE,maxw=878);self.text(f,'THE SIGNAL.' if showcase_only else 'THE CHANGE.',42,259,111,ACID,maxw=878);self.text(f,adapter.name.upper(),44,462,27,WHITE,'mono',maxw=880);return f
            if k>=624:
                self.text(f,adapter.name.upper(),480,38,84,WHITE,align='center',maxw=890);self.picture(f,self.hero,480,310,865,373,1.,True);self.text(f,'SKELL AUDIO  /  REAL SOUND. REAL CONTROL.',480,519,13,ACID,'mono','center',maxw=880);return f
            if k<min(t['profile'].start for t in takes):
                self.text(f,adapter.name.upper(),40,28,72,INK,maxw=880);self.picture(f,self.hero,480,304,880,382,1.,True);self.text(f,'ACTUAL PLUGIN INTERFACE',40,519,13,INK,'mono');return f
            # Interludes: genuine complete panels as a restrained gallery, never fake dance.
            n=len(self.panels);width=min(225,620/max(1,n));center=658;gap=min(142,520/max(1,n));
            self.text(f,'SHAPE',40,145,91,fg,maxw=340);self.text(f,'YOUR',40,238,91,fg,maxw=340);self.text(f,'SOUND.',40,331,91,fg,maxw=340)
            for i,panel in enumerate(self.panels):self.picture(f,panel,center+(i-(n-1)/2)*gap,282,width,374,1.,True)
            self.text(f,'THE ORIGINAL HARDWARE. THE REAL SOUND.',40,519,12,fg,'mono',maxw=890);return f
    cv2.setNumThreads(1);d=Director();output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        tmp=Path(td)/'film.mp4';pcm=Path(td)/'mix.f32';mixed.astype('<f4').tofile(pcm)
        cmd=['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','24','-i','-','-f','f32le','-ar','48000','-ac','2','-i',str(pcm),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-threads','3','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','320k','-movflags','+faststart',str(tmp)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for k in range(720):
                cancel();p.stdin.write(d.frame(k).tobytes())
                if k%24==0:progress('rendering',60+round(37*k/720))
            p.stdin.close()
            if p.wait(timeout=120):raise RuntimeError('encode failed')
        finally:
            if p.poll() is None:p.kill();p.wait()
        ss=probe(tmp);v=next(x for x in ss if x['codec_type']=='video');a=next(x for x in ss if x['codec_type']=='audio')
        if int(v['nb_read_frames'])!=720 or (v['width'],v['height'])!=(w,h) or abs(float(v['duration'])-30)>.001 or abs(float(a['duration'])-30)>.001:raise ValueError('export verification failed')
        cancel();os.link(tmp,output)
    return output


def create(adapter,song,cache,output,*,stem=None,separator=None,quality='hd',cancel=lambda:None,progress=lambda *_:None,campaign=False):
    adapter.validate();progress('audio preparation',3);cancel();mix,gain=decode_song(song)
    supplied=None
    if stem:
        supplied,_=decode_song(stem,apply_headroom=False);supplied=np.asarray(supplied*gain,dtype='<f4')
    progress('separating audio',9);layer,mode=pick_layer(mix,supplied,separator=separator,cancel=cancel);takes=[];failures=[]
    for i,p in enumerate(adapter.profiles):
        cancel();progress('recording '+p.effect,14+int(42*i/len(adapter.profiles)))
        try:takes.append(capture(adapter,p,layer,cache,cancel=cancel))
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            cancel();failures.append({'effect':p.effect,'error':str(exc)})
    if not takes:raise RuntimeError('No verified native performance completed: '+str(failures))
    cancel();progress('mixing verified performances',57);mixed,report=mix_takes(mix,layer,takes);render(adapter,takes,mixed,output,mode,quality,cancel=cancel,progress=(lambda stage,p:progress(stage, min(p,73))) if campaign else progress)
    result={'plugin':adapter.name,'style':STYLE,'source_sha256':digest(song),'output_sha256':digest(output),'layer':mode,'input_gain':gain,'performances':report,'failures':failures}
    if campaign:
        from studio_plugin_campaigns import native_spots
        output=Path(output);folder=output.parent/'campaign';folder.mkdir(exist_ok=False)
        progress('rendering original-soundtrack showcase',74)
        visual=folder/'showcase.mp4';render(adapter,takes,mix,visual,mode,quality,cancel=cancel,progress=lambda *_:None,showcase_only=True)
        progress('rendering individual effect studies',84)
        result['campaign_films']=[{'file':visual.name,'sha256':digest(visual),'effect':'Product showcase','duration':30,'review':'draft'}]+native_spots(adapter,takes,mix,layer,folder,mode,size=FORMATS[quality],cancel=cancel)
    with Path(str(output)+'.json').open('x') as f:json.dump(result,f,indent=2)
    progress('complete',100);return result
