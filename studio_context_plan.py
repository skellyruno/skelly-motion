"""Opt-in screen-recording reframing and conservative ASR caption review."""
from __future__ import annotations
import math
from studio_caption_consensus import timing_safe


def plan_context_keys(reader, spec, duration, kept):
    """Source-clock keys. Authored windows, sampled anchor validation, no guessed target."""
    from studio_context_reframe import stable_crop
    try:
        if not isinstance(spec, dict) or not 0 < duration <= 10800:
            return [], 0
        ref = float(spec['reference'])
        x,y,w,h = [int(v) for v in spec['anchor']]
        geom = tuple(int(v) for v in spec['geometry'])
        protect = max(0.0, float(spec.get('protect_intro', 0)))
        windows = spec['windows']
        if not math.isfinite(protect) or not 0 <= ref < duration or len(geom) != 4 or not isinstance(windows,list) or len(windows)>12:
            return [], 0
        frame=reader(ref)
        if frame is None or frame.ndim!=2:
            return [], 0
        H,W=frame.shape
        if W*9!=H*16 or min(w,h)<8 or x<0 or y<0 or x+w>W or y+h>H or w*h>W*H*.2:
            return [], 0
        template=frame[y:y+h,x:x+w].copy()
        keys=[]; accepted=0; previous=-1.0
        for a,b in sorted((float(v[0]),float(v[1])) for v in windows):
            if not (math.isfinite(a) and math.isfinite(b) and protect<=a<b<=duration and 2<=b-a<=16 and a>=previous+.5):
                continue
            if not any(s<=a and b<=e for s,e in kept):
                continue
            count=math.ceil((b-a)/.5)
            frames=[reader(a+(b-a)*i/count) for i in range(count+1)]
            crop=stable_crop(frames,template,geom,crop_height=int(H*.89))
            if crop is None:
                continue
            cx,cy,cw,ch=crop; z=W/cw; mx=(cx+cw/2)/W; my=(cy+ch/2)/H
            keys.extend([(a,1.0,.5,.5),(a+.45,z,mx,my),(b-.45,z,mx,my),(b,1.0,.5,.5)])
            previous=b;accepted+=1
        return keys,accepted
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError):
        return [],0


def context_zoom(source, spec, duration, kept):
    try:
        import cv2
    except ImportError:
        return [],0
    cap=cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():return [],0
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:return [],0
        def reader(t):
            index=round(t*fps)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):return None
            ok,f=cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-index-1)>1:return None
            return cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
        return plan_context_keys(reader,spec,duration,kept)
    except cv2.error:
        return [],0
    finally:
        cap.release()


def review_cues(cues, words, threshold=.75):
    """Withhold entire uncertain cues. Confidence is not proof of transcription accuracy."""
    def valid(w):
        p=w.get('probability')
        return isinstance(p,(int,float)) and not isinstance(p,bool) and math.isfinite(p) and threshold<=p<=1
    result=[]; withheld=0
    try:
        ws=sorted(words,key=lambda w:float(w['start']));cursor=0
        for cue in cues:
            a,b=float(cue['start']),float(cue['end'])
            if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b):
                withheld+=1;continue
            while cursor<len(ws) and float(ws[cursor]['end'])<=a:cursor+=1
            k=cursor; group=[]
            while k<len(ws) and float(ws[k]['start'])<b:
                if float(ws[k]['end'])>a:group.append(ws[k])
                k+=1
            text=' '.join(str(w.get('text','')).strip() for w in group)
            if timing_safe(group) and all(valid(w) for w in group) and ' '.join(text.split())==' '.join(str(cue['text']).split()):result.append(cue)
            else:withheld+=1
        return result,withheld
    except (TypeError,ValueError,KeyError,OverflowError):
        return [],len(cues)


def words_in_cues(words, cues):
    """Return original timed words from accepted cues, in source order.

    Keep the same accepted text out of downstream chapters, callouts, B-roll
    and metadata when recognition is uncertain. A missing cue trusts nothing.
    """
    try:
        spans = sorted((float(c['start']), float(c['end'])) for c in cues)
        if any(not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b) for a, b in spans):
            return []
        result = []
        i = 0
        for w in sorted(words, key=lambda w: float(w['start'])):
            a, b = float(w['start']), float(w['end'])
            if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b):
                continue
            while i < len(spans) and spans[i][1] < a + .0005:
                i += 1
            if i < len(spans) and spans[i][0] <= a + .0005 and b <= spans[i][1] + .0005:
                result.append(w)
        return result
    except (ValueError, TypeError, KeyError, OverflowError):
        return []


def protect_intro_segments(spec, segments, duration):
    """Preserve the authored intro on the source clock, including before cuts."""
    try:
        intro = float(spec.get('protect_intro', 0)) if isinstance(spec, dict) else 0
        if not math.isfinite(intro) or intro <= 0:
            return segments, 0.0
        intro = min(intro, duration)
        merged = []
        for a,b in sorted([(0.0, intro), *segments]):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a,b))
        return merged, intro
    except (ValueError, TypeError, OverflowError):
        return segments, 0.0


def protected_picture_ranges(intro, keys, segments):
    """Map intro and active zoom transitions into post-cut B-roll time."""
    def mapped(t):
        return sum(max(0.0, min(b,t)-a) for a,b in segments)
    ranges = [(0.0, mapped(intro))] if intro > 0 else []
    for a,b in zip(keys, keys[1:]):
        if max(a[1], b[1]) > 1.0001:
            ranges.append((mapped(a[0]), mapped(b[0])))
    return [(a,b) for a,b in ranges if b > a]
