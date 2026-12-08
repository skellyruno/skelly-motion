"""Bounded exact-duration PCM for local ASR, independent of PyAV's file API."""
import math,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from studio_media_probe import stamp


def decode(path,duration,cancel=lambda:None):
    if type(duration) not in (int,float) or not math.isfinite(duration) or not 0<duration<=600:raise ValueError('Local ASR audio must be within 600 seconds')
    path=Path(path);before=stamp(path);expected=round(duration*16000)
    cancel()
    with tempfile.TemporaryFile() as raw,tempfile.TemporaryFile() as errors:
        proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-i',str(path.resolve()),'-map','0:a:0','-vn','-sn','-dn','-ac','1','-ar','16000','-t',f'{duration:.9f}','-c:a','pcm_s16le','-f','s16le','pipe:1'],stdin=subprocess.DEVNULL,stdout=raw,stderr=errors,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            deadline=time.monotonic()+120
            while proc.poll() is None:
                cancel()
                if time.monotonic()>deadline:raise TimeoutError('Local ASR audio decode timed out')
                time.sleep(.05)
            if proc.returncode:raise ValueError('Cannot decode local ASR audio')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
        size=raw.tell()
        # Do not pad missing audio or silently shift recognized timestamps.
        if size%2 or size==0 or abs(size//2-expected)>32:raise ValueError('Local ASR audio clock mismatch')
        raw.seek(0);pcm=np.frombuffer(raw.read(),dtype='<i2').astype(np.float32)/32768.
    cancel()
    if stamp(path)!=before:raise ValueError('Local ASR source changed during decode')
    return pcm
