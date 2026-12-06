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
