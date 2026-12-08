"""Explicit offline-pack provisioning; inference never downloads models.
Only run acquisition on a trusted network-enabled development runner.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

WHISPER_REPO='Systran/faster-whisper-small'
WHISPER_REV='536b0662742c02347bc0e980a01041f333bce120'
WHISPER_SHA='3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671'
DEMUCS_FILE='955717e8-8726e21a.th'
DEMUCS_SHA='8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4'
DEMUCS_URL='https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/'+DEMUCS_FILE
DEMUCS_MIRROR='https://huggingface.co/adepusricharan/Demucs-v4/resolve/d8da960b3245f2b0d8a44d737cbc66f56123f896/'+DEMUCS_FILE


def digest(path):
    if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe model file: '+path.name)
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(folder,kind):
    folder=Path(folder)
    if kind=='whisper':
        if digest(folder/'model.bin')!=WHISPER_SHA:raise ValueError('Whisper SHA256 mismatch')
        for n in ('config.json','tokenizer.json'):
            if not isinstance(json.loads((folder/n).read_text(encoding='utf-8')),dict):raise ValueError('Invalid Whisper metadata')
        if not any((folder/n).is_file() for n in ('vocabulary.json','vocabulary.txt')):raise ValueError('Missing Whisper vocabulary')
        paths=[p for p in folder.iterdir() if p.is_file() and (p.suffix=='.json' or p.name.startswith('vocabulary.') or p.name=='model.bin') and p.name!='pack.json']
        identity={'repo':WHISPER_REPO,'revision':WHISPER_REV,'model_sha256':WHISPER_SHA}
    elif kind=='demucs':
        p=folder/DEMUCS_FILE
        if digest(p)!=DEMUCS_SHA:raise ValueError('Demucs SHA256 mismatch')
        paths=[p];identity={'upstream':DEMUCS_URL,'model_sha256':DEMUCS_SHA}
    else:raise ValueError('Unsupported audio model')
    return {'kind':kind,**identity,'files':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(paths)}}


def provision(folder,kind):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    try:report=check(folder,kind)
    except (OSError,ValueError):
        if kind=='whisper':
            from huggingface_hub import snapshot_download
            snapshot_download(WHISPER_REPO,revision=WHISPER_REV,local_dir=str(folder),allow_patterns=['config.json','tokenizer.json','vocabulary.*','model.bin'])
        elif kind=='demucs':
            # Prefer upstream; fallback to immutable mirror only when every byte
            # matches the independently pinned original checkpoint digest.
            dest=folder/DEMUCS_FILE;tmp=dest.with_suffix('.partial')
            try:
                for url in (DEMUCS_URL,DEMUCS_MIRROR):
                    try:
                        subprocess.run(['curl','--fail','--location','--proto','=https','--retry','2','--max-time','240','--max-filesize','100000000',url,'-o',str(tmp)],check=True)
                        if digest(tmp)!=DEMUCS_SHA:raise ValueError('Downloaded checkpoint SHA256 mismatch')
                        os.replace(tmp,dest);break
                    except (subprocess.SubprocessError,OSError,ValueError):tmp.unlink(missing_ok=True)
                else:raise RuntimeError('Neither pinned Demucs download passed verification')
            finally:tmp.unlink(missing_ok=True)
        report=check(folder,kind)
    (folder/'pack.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8')
    return report


def proof(folder,kind,out):
    folder=Path(folder).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    report=check(folder,kind);start=time.perf_counter();speech=out/'speech.wav'
    # Public deterministic fixture; never upload owner recordings to CI.
    subprocess.run(['espeak','-s','145','-w',str(speech),'The sound of the night. A silver mask.'],check=True,timeout=30)
    if kind=='whisper':
        from faster_whisper import WhisperModel
        from studio_sequence_vocal import measured
        import wave
        with wave.open(str(speech),'rb') as f:duration=f.getnframes()/f.getframerate()
        model=WhisperModel(str(folder),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
        from studio_asr_pcm import decode
        segments,_=model.transcribe(decode(speech,duration),language='en',word_timestamps=True,beam_size=3,best_of=1,temperature=0,vad_filter=False,condition_on_previous_text=False)
        rows=measured([{'words':[{'text':w.word.strip(),'start':float(w.start),'end':float(w.end),'probability':float(w.probability)} for w in s.words or []]} for s in segments],duration+.05)
        words=[w for r in rows for w in r['words']];heard={''.join(c for c in w['text'].lower() if c.isalpha()) for w in words if w['probability']>=.35}
        if len(words)<4 or len(heard&{'sound','night','silver','mask'})<2:raise RuntimeError('Trained Whisper failed controlled speech recognition gate')
        report.update(words=words,scope='Synthetic spoken English, not sung lyric accuracy')
    else:
        import numpy as np
        from studio_auto_stems import separate
        mix=out/'mix.wav'
        subprocess.run(['ffmpeg','-v','error','-i',str(speech),'-f','lavfi','-i','sine=f=82:r=48000:d=6','-filter_complex','[0:a]aresample=48000,apad,atrim=duration=6[v];[1:a]volume=0.20[b];[v][b]amix=inputs=2:normalize=0[a]','-map','[a]','-ac','2','-c:a','pcm_f32le',str(mix)],check=True,timeout=30)
        os.environ.update(SKELLYMOTION_DEMUCS_CHECKPOINT=str(folder/DEMUCS_FILE),SKELLYMOTION_DEMUCS_SHA256=DEMUCS_SHA)
        before=digest(mix);tracks,evidence,voice=separate(mix,180,out)
        data=np.load(out/'separated.npy',allow_pickle=False)
        if not voice.is_file() or digest(mix)!=before or len(tracks)!=3 or any(len(x[2])!=180 for x in tracks) or not np.any(data[2]):raise RuntimeError('Trained Demucs output contract failed')
        report.update(stem_evidence=evidence,rms=[float(np.sqrt(np.mean(x*x))) for x in data],scope='Synthetic voice and bass mixture; no separation-quality or song-accuracy claim')
    report.update(passed=True,seconds=round(time.perf_counter()-start,3));(out/'proof.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('provision','verify','proof'));p.add_argument('kind',choices=('whisper','demucs'));p.add_argument('folder',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.command=='proof' and a.out is None:p.error('--out required for proof')
    print(json.dumps({'provision':lambda:provision(a.folder,a.kind),'verify':lambda:check(a.folder,a.kind),'proof':lambda:proof(a.folder,a.kind,a.out)}[a.command](),indent=2))
