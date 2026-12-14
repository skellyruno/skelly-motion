"""R23: deliberate audible performances, native DSP and honest local stem routing."""
import argparse,hashlib,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
from scipy import signal,ndimage
from studio_product_performance_campaign import RATE,SAMPLES,FRAMES,source_audio,segment,verify_take,renderer_manifest,digest,roi_camera
PROFILES=[('Skell Verb',45,3,288,.78),('Skell Tape Echo',44,3,480,.72)]
def ease(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def gesture(high=.78):
    if not .2<=high<=.9:raise ValueError('invalid high setting')
    t=np.arange(120)/30;return .1+(high-.1)*ease((t-.4)/1.05)*(1-ease((t-2.55)/1.05))
def split(mix,stem=None):
    a=np.asarray(mix,dtype='<f4')
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError('invalid mix')
    if stem is not None:
        target=np.asarray(stem,dtype='<f4');mode='aligned supplied layer'
    else:
        f,_,z=signal.stft(a.mean(axis=1),fs=RATE,nperseg=2048,noverlap=1536)
        mag=abs(z);h=ndimage.median_filter(mag,size=(1,17));p=ndimage.median_filter(mag,size=(17,1));mask=h*h/(h*h+p*p+1e-16)
        band=ease((f-120)/180)*(1-ease((f-4500)/3500))
        _,y=signal.istft(z*mask*band[:,None],fs=RATE,nperseg=2048,noverlap=1536);target=np.repeat(y[:len(a),None].astype('<f4'),2,axis=1);mode='estimated harmonic center (not isolated vocal)'
    if target.shape!=a.shape or not np.isfinite(target).all() or np.max(abs(target))>1 or np.mean(target*target)<1e-10:raise ValueError('invalid target layer')
    return target,a-target,mode
def capture(layer,manifest,root,profile):
    name,typ,knob,start,high=profile;r,pin=renderer_manifest(manifest);a=segment(layer,start);plan=gesture(high)
    identity={'profile':list(profile),'renderer':pin,'pcm':hashlib.sha256(a.tobytes()).hexdigest(),'gesture':plan.tolist(),'version':1,'scale':2}
    folder=Path(root)/hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20];seal=folder/'audible-seal.json'
    if not seal.exists():
        if folder.exists():raise ValueError('incomplete take preserved; use fresh cache')
        folder.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            pcm=Path(td)/'input.f32';a.tofile(pcm);schedule=Path(td)/'plan.txt';np.savetxt(schedule,plan,fmt='%.9f')
            cmd=[str(r),'--module-performance',str(pcm),str(schedule),str(folder),str(typ),str(knob),'2']
            if os.name!='nt':cmd=['xvfb-run','-a','-s','-screen 0 1920x1200x24',*cmd]
            print('Capture',name,flush=True);subprocess.run(cmd,check=True,timeout=600)
        proof=verify_take(folder,a,plan,type_id=typ,knob=knob,scale=2)
        if proof['metadata']['latency']!=0:raise ValueError('nonzero latency needs compensation')
        seal.write_text(json.dumps({'identity':identity,'proof':proof}))
        stored=json.loads(seal.read_text())
    else:
        stored=json.loads(seal.read_text());proof=verify_take(folder,a,plan,type_id=typ,knob=knob,scale=2,decode=False)
    if stored!=json.loads(json.dumps({'identity':identity,'proof':proof})) or proof['metadata']['latency']!=0:raise ValueError('invalid capture seal')
    print('Verified',name,flush=True);return {**proof,'effect':name,'type':typ,'start':start,'high':high,'folder':folder,'plan':plan.tolist()}
def remix(mix,layer,takes):
    out=np.asarray(mix,dtype='<f4').copy();reports=[];end=0
    for t in sorted(takes,key=lambda t:t['start']):
        off=t['start']*2000;last=off+SAMPLES
        if off<end or last>len(out):raise ValueError('overlapping or out-of-range take')
        end=last;dry=segment(layer,t['start']);wet=np.fromfile(t['folder']/'processed.f32',dtype='<f4').reshape(-1,2)
        recorded=np.fromfile(t['folder']/'dry.f32',dtype='<f4').reshape(-1,2)
        if wet.shape!=dry.shape or not np.isfinite(wet).all() or not np.array_equal(recorded,dry):raise ValueError('native input mismatch')
        s=np.arange(SAMPLES)/RATE;gate=(ease((s-.20)/.35)*(1-ease((s-3.45)/.45))).astype('<f4')[:,None];delta=(wet-dry)*gate;base=mix[off:last];gain=1.
        pos=delta>0;neg=delta<0
        if pos.any():gain=min(gain,float(np.min((1-base[pos])/delta[pos])))
        if neg.any():gain=min(gain,float(np.min((-1-base[neg])/delta[neg])))
        if gain<.05:raise ValueError('insufficient headroom')
        out[off:last]=base+delta*gain;reports.append({'effect':t['effect'],'start':t['start'],'gain':gain,'delta_rms':float(np.sqrt(np.mean((delta*gain)**2))),'native_mix':[.1,t['high']],'return_to_dry':'external smooth delta crossfade'})
    if not np.isfinite(out).all() or np.max(abs(out))>1.000001:raise ValueError('invalid output')
    return out,reports
def render(base,takes,mixed,output,mode,quality='hd'):
    import cv2
    from studio_product_editorial import Editorial,BONE,INK,ACID,WHITE,bgr,probe
    from studio_product_cinema import camera_view
    w,h={'hd':(1920,1080),'preview':(960,540)}[quality];output=Path(output)
    if output.exists():raise FileExistsError(output)
    class Edit(Editorial):
        def __init__(self):
            self.w,self.h=w,h;self.s=w/960;self.font_dir=Path('/usr/share/fonts/opentype/inter');self.mono=Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf');self.vid=cv2.VideoCapture(str(base));self.windows={k:t for t in takes for k in range(t['start'],t['start']+96)}
        def frame(self,k):
            ok,im=self.vid.read()
            if not ok:raise ValueError('base decode failed')
            if k not in self.windows:return cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
            t=self.windows[k];i=k-t['start'];j=i*30//24;m=t['metadata'];panel=cv2.imread(str(t['folder']/f'focus-{j:04d}.png'))
            if panel is None:raise ValueError('missing native image')
            bg=INK if t['type']==44 else BONE;fg=WHITE if bg==INK else INK;f=np.full((h,w,3),bgr(bg),np.uint8)
            self.text(f,t['effect'].replace('Skell ','').upper()+'.',38,36,86,fg,maxw=580);self.text(f,'HEAR THE CHANGE',40,120,22,ACID if bg==INK else INK,'mono',maxw=560)
            self.picture(f,panel,752,289,278,433,1,True)
            # Fixed-aspect camera framing; real knob and readout, complete panel also visible.
            wide=roi_camera(m['control'],m['focus'],aspect=435/300,padding=3.1);close=roi_camera(m['control'],m['focus'],aspect=435/300,padding=1.12);u=float(ease((i/95-.08)/.52));box=tuple(a+(b-a)*u for a,b in zip(wide,close));x,y,ww,hh=map(self.p,(39,150,435,300));f[y:y+hh,x:x+ww]=camera_view(panel,box,(ww,hh))
            status='ORIGINAL MIX' if i<5 or i>=94 else ('RETURN TO DRY' if i>=83 else 'ACTUAL EFFECT PROCESSING')
            self.text(f,status,40,460,20,fg,'mono',maxw=550);self.text(f,'SUPPLIED ALIGNED LAYER' if mode=='aligned supplied layer' else 'HARMONIC LAYER / ESTIMATE',40,488,14,fg,'mono',maxw=550);self.rect(f,40,513,880,2,ACID if bg==INK else INK);return f
    cv2.setNumThreads(1);d=Edit()
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as td:
            tmp=Path(td)/'film.mp4';pcm=Path(td)/'mix.f32';mixed.astype('<f4').tofile(pcm)
            cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','24','-i','-','-f','f32le','-ar','48000','-ac','2','-i',str(pcm),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-c:a','aac','-b:a','320k','-movflags','+faststart',str(tmp)];p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            try:
                for k in range(720):p.stdin.write(d.frame(k).tobytes())
                p.stdin.close()
                if p.wait(timeout=90):raise RuntimeError('encode failed')
            finally:
                if p.poll() is None:p.kill();p.wait()
            ss=probe(tmp);v=next(x for x in ss if x['codec_type']=='video');a=next(x for x in ss if x['codec_type']=='audio')
            if int(v['nb_read_frames'])!=720 or (v['width'],v['height'])!=(w,h) or abs(float(v['duration'])-30)>.001 or abs(float(a['duration'])-30)>.001:raise ValueError('export verification failed')
            os.link(tmp,output)
    finally:d.vid.release()
    return output
def prepare_song(song,assets,cache,quality='hd'):
    """Create/reuse approved capture-first base directly from a new local song."""
    from studio_product_live import find_packs,load_native_assets,LiveEditorial
    from studio_product_editorial import export,probe,resolve_font
    import cv2
    song=Path(song);cache=Path(cache);packs=find_packs(assets)
    # Cache identity includes source, exact verified packs, actual fonts and director code.
    font_paths=[]
    for name,kind in (('InterDisplay-Black.otf','heavy'),('InterDisplay-Medium.otf','medium'),('DejaVuSansMono.ttf','mono')):
        fp=Path('/usr/share/fonts/truetype/dejavu')/name if kind=='mono' else Path('/usr/share/fonts/opentype/inter')/name
        font=resolve_font(fp,32,kind);path=getattr(font,'path',None)
        if isinstance(path,(str,bytes,os.PathLike)) and Path(path).is_file():font_paths.append(digest(Path(path)))
        elif getattr(font,'font_bytes',None):font_paths.append(hashlib.sha256(font.font_bytes).hexdigest())
        else:raise ValueError('cannot fingerprint actual editorial font')
    dependencies=[digest(Path(__file__).with_name(n)) for n in ('studio_product_live.py','studio_product_editorial.py','studio_product_signature.py','studio_product_kinetic.py')]
    key=hashlib.sha256(json.dumps([digest(song),*[digest(p) for p in packs],font_paths,dependencies,digest(__file__),quality]).encode()).hexdigest()[:24]
    folder=cache/'base'/key;folder.mkdir(parents=True,exist_ok=True);movie=folder/'approved-base.mp4';seal=folder/'base.sha256'
    if movie.exists() or seal.exists():
        if not movie.is_file() or not seal.is_file() or seal.read_text()!=digest(movie):raise ValueError('base cache verification failed')
        print('Reused verified editorial base',flush=True);return movie
    # Require a full finite first 30s, apply only a safety gain if decoded PCM exceeds range.
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(song),'-map','0:a:0','-t','30','-ar','48000','-ac','2','-f','f32le','-'])
    a=np.frombuffer(raw,dtype='<f4')
    if a.shape!=(RATE*30*2,) or not np.isfinite(a).all() or np.mean(a*a)<1e-10:raise ValueError('song must supply 30 finite, non-silent seconds')
    gain=min(1.,.96/max(float(np.max(abs(a))),1e-8))
    with tempfile.TemporaryDirectory() as td:
        pcm=Path(td)/'opening.f32';src=Path(td)/'opening.m4a'
        for attempt in range(4):
            (a*gain).astype('<f4').tofile(pcm)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i',str(pcm),'-c:a','aac','-b:a','320k',str(src)],check=True)
            decoded=np.frombuffer(subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(src),'-t','30','-ar','48000','-ac','2','-f','f32le','-']),dtype='<f4')
            if decoded.shape!=a.shape or not np.isfinite(decoded).all():raise ValueError('encoded opening is invalid')
            peak=float(np.max(abs(decoded)))
            if peak<=.98:break
            gain*=.94/peak
        else:raise ValueError('unable to establish AAC decode headroom')
        # A new base uses the approved R20 visual identity, not old frantic automation.
        audio=source_audio(src);mono=signal.resample_poly(audio.mean(axis=1),1,3).astype('<f4')
        rack,panels=load_native_assets(*packs);cv2.setNumThreads(1);director=LiveEditorial(rack,panels,mono,quality)
        print('Directing new 30-second editorial base',flush=True);export(director,src,movie)
    seal.write_text(digest(movie));print('Verified new base; input safety gain:',gain,flush=True);return movie

def run(base,manifest,cache,output,stem=None,quality='hd'):
    a=source_audio(base);layer,residual,mode=split(a,source_audio(stem) if stem else None);takes=[];fails=[]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[(p,pool.submit(capture,layer,manifest,cache,p)) for p in PROFILES]
        for profile,job in jobs:
            try:takes.append(job.result())
            except (ValueError,OSError,subprocess.SubprocessError) as ex:fails.append({'effect':profile[0],'error':str(ex)});print('FAILED',fails[-1],flush=True)
    if not takes:raise RuntimeError('no verified audible takes')
    mixed,report=remix(a,layer,takes);print(json.dumps({'layer':mode,'performances':report,'failures':fails}),flush=True);render(base,takes,mixed,output,mode,quality)
    with Path(str(output)+'.json').open('x') as f:json.dump({'layer':mode,'performances':report,'failures':fails,'source_sha256':digest(base),'output_sha256':digest(output)},f,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base');p.add_argument('renderer_manifest');p.add_argument('cache');p.add_argument('output');p.add_argument('--stem');p.add_argument('--song');p.add_argument('--assets');p.add_argument('--quality',choices=('hd','preview'),default='hd');a=p.parse_args();base=prepare_song(a.song,a.assets,a.cache,a.quality) if a.song and a.assets else a.base
    if bool(a.song)!=bool(a.assets):p.error('--song and --assets must be provided together')
    run(base,a.renderer_manifest,a.cache,a.output,a.stem,a.quality)
