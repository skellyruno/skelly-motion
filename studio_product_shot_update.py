"""Replace selected shots in an approved film without rendering unaffected scenes again.
Base hash and authored clock are explicit external evidence; audio is stream-copied.
"""
import hashlib,json,os,subprocess,tempfile
from fractions import Fraction
from pathlib import Path


def check_clock(clock,n):
    if not clock or len(clock)>100 or any(len(pair)!=2 or any(type(x)!=int for x in pair) for pair in clock):raise ValueError('invalid shot clock')
    if clock[0][0]!=0 or clock[-1][1]!=n or any(a>=b for a,b in clock) or any(b!=c for (_,b),(c,_) in zip(clock,clock[1:])):raise ValueError('non-contiguous shot clock')
    return tuple(tuple(pair) for pair in clock)


def probe(path,ffprobe):
    r=subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-of','json',str(path)],capture_output=True,check=True,timeout=120)
    if r.stderr:raise RuntimeError('decode error')
    s=json.loads(r.stdout)['streams'];v=[x for x in s if x['codec_type']=='video'];a=[x for x in s if x['codec_type']=='audio']
    if len(v)!=1 or len(a)!=1:raise ValueError('one video and one audio stream required')
    return v[0],a[0]


def validate_media(path,w,h,n,fps,ffprobe):
    v,a=probe(path,ffprobe);duration=n/fps
    if (v['width'],v['height'])!=(w,h) or int(v['nb_read_frames'])!=n or Fraction(v['avg_frame_rate'])!=fps or abs(float(v['duration'])-duration)>1e-4 or abs(float(a['duration'])-duration)>1/fps:raise ValueError('media clock mismatch')


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def update_shots(director,base,target,*,base_sha,base_clock,shots,ffmpeg='ffmpeg',ffprobe='ffprobe'):
    import numpy as np
    base,target=Path(base),Path(target)
    if target.exists():raise FileExistsError(target)
    if digest(base)!=base_sha:raise ValueError('base film digest mismatch')
    n=director.edges[-1];w,h,fps=director.w,director.h,director.fps;clock=check_clock(base_clock,n)
    if clock!=check_clock(director.clock,n):raise ValueError('base and new shot clocks differ')
    if not shots or any(type(s)!=int or not 0<=s<len(clock) for s in shots) or len(set(shots))!=len(shots):raise ValueError('invalid shot selection')
    selected={i for k in shots for i in range(*clock[k])};validate_media(base,w,h,n,fps,ffprobe)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.shot-update-',dir=target.parent) as td:
        out=Path(td)/'film.mp4';size=w*h*3
        decoder=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-threads','2','-i',str(base),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)
        encoder=None
        try:
            encoder=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate',str(fps),'-i','-','-i',str(base),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-threads','2','-preset','fast','-crf','17','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
            for i in range(n):
                old=decoder.stdout.read(size)
                if len(old)!=size:raise RuntimeError('incomplete base decode')
                if i in selected:
                    frame=director.render(i)
                    if frame.dtype!=np.uint8 or frame.shape!=(h,w,3):raise ValueError('invalid replacement frame')
                    old=np.ascontiguousarray(frame).tobytes()
                encoder.stdin.write(old)
            if decoder.stdout.read(1):raise RuntimeError('unexpected base frame')
            decoder.stdout.close();encoder.stdin.close()
            if decoder.wait(timeout=30) or encoder.wait(timeout=120):raise RuntimeError('shot update failed')
        finally:
            for p in (decoder,encoder):
                if p is not None and p.poll() is None:p.kill();p.wait()
        validate_media(out,w,h,n,fps,ffprobe);os.link(out,target)
    return len(selected)
