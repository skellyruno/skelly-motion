"""Offline, sample-aligned bridge to the existing Skell Separator engine.

Only explicitly registered, hash-pinned native binaries may run. The engine's
classical voice estimate is not a validated singing stem. An experimental neural
engine must retain that qualification. No model downloads or network calls.
"""
from pathlib import Path
import hashlib,json,re,subprocess,tempfile
import numpy as np

RATE=48000

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_manifest(path):
    p=Path(path).resolve()
    if p.stat().st_size>8192:raise ValueError('separator manifest too large')
    a=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(a,dict) or set(a)!={'version','binary','sha256','source_commit','engine','latency_samples'} or a['version']!=1:raise ValueError('invalid Skell Separator manifest')
    expected={'classical':1024,'tiny-neural-experimental':2880}
    if a['engine'] not in expected or a['latency_samples']!=expected[a['engine']] or not re.fullmatch(r'[a-f0-9]{40}',a['source_commit']) or not re.fullmatch(r'[a-f0-9]{64}',a['sha256']):raise ValueError('invalid separator provenance')
    b=(p.parent/a['binary']).resolve()
    if not b.is_file() or sha(b)!=a['sha256']:raise ValueError('separator binary digest mismatch')
    return b,a


def separate_stereo(mix,manifest,*,cancel=lambda:None):
    from studio_plugin_films import run_child
    binary,pin=load_manifest(manifest);x=np.asarray(mix,dtype='<f4');n=len(x);delay=pin['latency_samples']
    if x.ndim!=2 or x.shape[1]!=2 or not 1<=n<=RATE*180 or not np.isfinite(x).all() or np.max(abs(x))>1:raise ValueError('invalid separator input')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);inp=root/'mix.f32';outs=[root/(s+'.f32') for s in ('voice','ambience','reverb')]
        # Classical writes exactly its input length, while render_tiny writes
        # input length plus its own 2880-sample drain. Pad only the classical
        # input. Both outputs must have exactly n+delay frames before alignment.
        neural=pin['engine']=='tiny-neural-experimental'
        (x if neural else np.pad(x,((0,delay),(0,0)))).astype('<f4').tofile(inp)
        cmd=[binary,inp,*outs]
        if pin['engine']=='tiny-neural-experimental':cmd.append('.65')
        run_child(cmd,cancel=cancel,timeout=600);cancel();load_manifest(manifest)
        arrays=[]
        for f in outs:
            a=np.fromfile(f,dtype='<f4')
            if a.size!=(n+delay)*2 or not np.isfinite(a).all():raise ValueError('invalid native stem output clock')
            arrays.append(a.reshape(-1,2)[delay:].copy())
        error=float(np.max(abs(sum(arrays)-x)))
        if error>1e-4:raise ValueError('Skell Separator complementary reconstruction failed')
        voice,ambience,reverb=arrays
        return {'voice':voice,'ambience':ambience,'voice_reverb':reverb,'residual':x-voice,'engine':pin['engine'],'source_commit':pin['source_commit'],'latency_samples':delay,'reconstruction_max_error':error,'quality':'estimated voice, not validated vocal isolation'}


def aligned_voice(mix,manifest):
    return separate_stereo(mix,manifest)['voice']
