"""Opt-in CPU Demucs analysis of the exact editorial mix. Never modify delivery audio.
Only load an explicitly trusted, SHA256-pinned LOCAL checkpoint. No model download.
"""
import hashlib,os,subprocess,sys,time,wave
from pathlib import Path
import numpy as np

ROLES=('drums','bass','vocals','other')
MAX_FRAMES=5400


def verify(path,digest):
    path=Path(path)
    if not path.is_file() or path.is_symlink() or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Configure a trusted local Demucs checkpoint and full SHA256')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Demucs checkpoint SHA256 mismatch')
    return path.resolve()


def envelopes(data,frames):
    from studio_stem_controls import tick_activity
    expected=round(frames*16000/30)
    if data.shape!=(4,expected) or data.dtype!=np.float32 or not np.isfinite(data).all() or np.max(np.abs(data))>16:raise ValueError('Invalid separated audio clock')
    tracks=[]
    for role,pcm in zip(ROLES,data):
        if role=='other':continue
        env=tick_activity(pcm,frames)
        if role!='vocals':
            rise=np.maximum(0,np.diff(env,prepend=0));scale=max(.05,float(np.percentile(rise,95)));env=np.clip(rise/scale,0,1).astype(np.float32)
            for k in range(1,len(env)):env[k]=max(env[k],env[k-1]*.72)
        tracks.append((role,0,env))
    return tracks


def separate(mix,frames,folder,cancel=lambda:None):
    name=os.environ.get('SKELLYMOTION_DEMUCS_CHECKPOINT','');sha=os.environ.get('SKELLYMOTION_DEMUCS_SHA256','')
    if not name and not sha:return [],{'status':'local separation model not configured','roles':[]},None
    if not 30<=frames<=MAX_FRAMES:return [],{'status':'outside CPU separation budget','roles':[]},None
    checkpoint=verify(name,sha);folder=Path(folder);result=folder/'separated.npy';worker=Path(os.environ.get('SKELLYMOTION_DEMUCS_WORKER',__file__))
    python=os.environ.get('SKELLYMOTION_DEMUCS_PYTHON',sys.executable if not getattr(sys,'frozen',False) else '')
    if not python or not worker.is_file():raise ValueError('Configure the local Demucs Python worker runtime')
    if result.exists() or result.is_symlink():raise FileExistsError(result)
    from studio_media_probe import stamp
    before=stamp(mix);cancel()
    with (folder/'separation.log').open('wb') as log:
        proc=subprocess.Popen([python,str(worker.resolve()),'--worker',str(checkpoint),sha,str(Path(mix).resolve()),str(frames),str(result)],stdout=log,stderr=log,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0)
        try:
            deadline=time.monotonic()+900
            while proc.poll() is None:
                cancel()
                if time.monotonic()>deadline:raise TimeoutError('Local Demucs separation timed out')
                time.sleep(.1)
            if proc.returncode:raise RuntimeError('Local Demucs separation failed; check configured runtime and checkpoint')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
    cancel()
    if stamp(mix)!=before:raise ValueError('Separation input changed')
    verify(checkpoint,sha)
    data=np.load(result,allow_pickle=False);tracks=envelopes(data,frames)
    voice=folder/'separated-vocal.wav'
    with wave.open(str(voice),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(np.rint(np.clip(data[2],-1,1)*32767).astype('<i2').tobytes())
    return tracks,{'status':'local neural separation','roles':['drums','bass','vocals'],'model_sha256':sha,'notice':'Four-source Demucs model; kick/snare/hi-hat are not separately isolated'},voice


def worker(checkpoint,sha,mix,frames,out):
    # The operator must trust this exact checkpoint: Demucs serialization is a
    # Python pickle format. Hash verification is integrity, not sandboxing.
    checkpoint=verify(checkpoint,sha);frames=int(frames)
    if not 30<=frames<=MAX_FRAMES:raise ValueError('Outside separation budget')
    import torch
    from demucs.states import load_model
    from demucs.apply import apply_model
    torch.set_num_threads(2)
    package=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=load_model(package,strict=True).eval().cpu()
    if set(model.sources)!=set(ROLES) or model.samplerate!=44100 or model.audio_channels!=2:raise ValueError('Expected 44.1kHz stereo four-source Demucs model')
    raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',mix,'-map','0:a:0','-vn','-ac','2','-ar','44100','-t',f'{frames/30:.9f}','-f','f32le','-'],timeout=90)
    samples=frames*1470;x=np.frombuffer(raw,dtype='<f4')
    if len(x)!=samples*2 or not np.isfinite(x).all():raise ValueError('Invalid separation input clock')
    mix=torch.from_numpy(x.reshape(-1,2).T.copy());ref=mix.mean(0);mean=ref.mean();std=ref.std()
    if float(std)<1e-6:result=torch.zeros((4,2,samples))
    else:
        with torch.inference_mode():result=apply_model(model,((mix-mean)/std)[None],shifts=0,split=True,overlap=.25,device='cpu',num_workers=0)[0]*std+mean
    if tuple(result.shape)!=(4,2,samples) or not bool(torch.isfinite(result).all()):raise ValueError('Invalid separated stems')
    mono=result.mean(1).numpy();out_data=[]
    for role in ROLES:
        pcm=mono[model.sources.index(role)]
        raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-f','f32le','-ar','44100','-ac','1','-i','-','-ar','16000','-f','f32le','-'],input=pcm.astype('<f4').tobytes(),timeout=60)
        data=np.frombuffer(raw,dtype='<f4');n=round(frames*16000/30)
        if abs(len(data)-n)>1:raise ValueError('Separated stem resampling clock mismatch')
        out_data.append(np.pad(data[:n],(0,max(0,n-len(data)))))
    data=np.stack(out_data).astype(np.float32);envelopes(data,frames);np.save(out,data,allow_pickle=False)


if __name__=='__main__':
    if len(sys.argv)!=7 or sys.argv[1]!='--worker':raise SystemExit('Use the configured local analysis provider')
    worker(*sys.argv[2:])
