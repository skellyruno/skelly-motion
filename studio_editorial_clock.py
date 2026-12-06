"""Read-only editorial timing derived from the exact pre-delivery PCM mix."""
from pathlib import Path
import math


def mix_pcm(args, filters, path, frames, run, probe, cancel=lambda:None):
    if type(frames) is not int or not 1<=frames<=54000:raise ValueError('Invalid mix clock')
    path=Path(path);graph=path.with_suffix('.graph.txt')
    if path.exists() or graph.exists():raise FileExistsError(path)
    graph.write_text(';'.join(filters),encoding='utf-8')
    from studio_edit import graph_file_args
    run([*args,'-filter_complex_threads','1',*graph_file_args(str(graph)),'-map','[aout]','-vn','-c:a','pcm_f32le','-ar','48000','-ac','2',str(path)],cancel)
    cancel();ss=probe(path,'-show_streams')['streams']
    if len(ss)!=1 or ss[0].get('codec_name')!='pcm_f32le' or ss[0].get('time_base')!='1/48000' or ss[0].get('sample_rate')!='48000' or ss[0].get('channels')!=2 or int(ss[0].get('duration_ts',-1))!=frames*1600:
        raise RuntimeError('Mixed audio clock mismatch')
    return path


def phrase_points(words,total):
    """Reuse caption grouping; only return frame numbers, never lyric text."""
    if not words:return ()
    from studio_cinematic_captions import words_on_clock,groups
    try:rows=groups(words_on_clock(words,total))
    except (ValueError,TypeError):return ()
    return tuple(sorted({f for g in rows for f in (g[0]['start'],g[-1]['end']) if 0<=f<total}))


def cue_priority(frame,strength,boundaries):
    if not boundaries:return strength
    # Prefer a measured attack near a phrase boundary; never shift the attack.
    distance=min(abs(frame-f) for f in boundaries)
    return strength+.15*max(0,1-distance/6)


def plan_accents(audio,shots,boundaries,cancel=lambda:None):
    """One global sparse accent budget for every music-aware editorial shot."""
    from studio_signature_finish import measure_cues
    from studio_media_probe import stamp
    version=stamp(audio);candidates=[];plans={};caps={}
    for x in shots:
        cancel();ident=x['id'];at=x['at'];n=x['length']
        cues,evidence=measure_cues(audio,at,n,cancel);plans[ident]=([],evidence);caps[ident]=min(5,max(1,n//120))
        for c in cues:
            frame=round(c['time']*30);strength=c['strength']
            if not math.isfinite(strength) or not .45<=strength<=1 or not 36<=frame<n-24:continue
            candidates.append((cue_priority(at+frame,strength,boundaries),at+frame,ident,frame))
    used=[]
    for _,absolute,ident,local in sorted(candidates,key=lambda c:(-c[0],c[1],c[2])):
        peaks,_=plans[ident]
        if len(peaks)>=caps[ident] or any(abs(absolute-old)<72 for old in used):continue
        peaks.append(local);used.append(absolute)
    for ident,(peaks,evidence) in plans.items():
        plans[ident]=(sorted(peaks),'sequence-wide '+evidence if peaks else ('sequence-wide no qualified source attacks' if evidence=='source audio attacks' else evidence))
    cancel()
    if stamp(audio)!=version:raise ValueError('Mixed audio changed during cue analysis')
    return plans
