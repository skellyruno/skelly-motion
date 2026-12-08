"""Conservative timing and same-model repeat-decode checks for speech captions.

Agreement helps triage review; it does not establish that speech is correct.
No new text or timestamps are synthesized by these checks.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import math
import re


def token(text):
    return re.sub(r"[^\w]", "", str(text).casefold(), flags=re.UNICODE)


def valid_word(word, duration=math.inf):
    try:
        a, b = float(word['start']), float(word['end'])
        p = word.get('probability')
        return (math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration
                and b-a <= 2.0 and isinstance(p, (float, int)) and not isinstance(p, bool)
                and math.isfinite(p) and 0 <= p <= 1 and bool(token(word['text'])))
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


def timing_safe(words, *, max_gap=.85):
    """Reject stretched words, discontinuous or repetitive cue groups."""
    if not words or not all(valid_word(w) for w in words):
        return False
    ts = [token(w['text']) for w in words]
    if len(ts) >= 5 and Counter(ts).most_common(1)[0][1] / len(ts) > .75:
        return False
    return all(-.12 <= float(b['start'])-float(a['end']) <= max_gap
               for a,b in zip(words, words[1:]))


def usable_segment(segment):
    try:
        lp, ns, cr = (float(segment[k]) for k in ('avg_logprob', 'no_speech_prob', 'compression_ratio'))
        if not all(math.isfinite(v) for v in (lp,ns,cr)) or lp < -.9 or ns > .65 or cr > 2.4:
            return False
        ts = [token(w['text']) for w in segment['words'] if token(w['text'])]
        return bool(ts) and not (len(ts) >= 8 and Counter(ts).most_common(1)[0][1]/len(ts) > .68)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


def agreement_words(primary, alternate, *, tolerance=.65, min_probability=.45):
    """Return matched primary indices using chronological, one-to-one word matches.

    Do not match an identical word far away in the recording or reuse an alternate
    word to endorse multiple primary words. Inputs are not modified.
    """
    if not math.isfinite(tolerance) or tolerance <= 0 or not 0 <= min_probability <= 1:
        return set()
    def midpoint(w): return (float(w['start'])+float(w['end']))/2
    other = sorted((w for w in alternate if valid_word(w)), key=midpoint)
    times = [midpoint(w) for w in other]
    matched, cursor = set(), 0
    for i, w in sorted(enumerate(primary), key=lambda pair: midpoint(pair[1]) if valid_word(pair[1]) else math.inf):
        if not valid_word(w) or w['probability'] < min_probability:
            continue
        t = midpoint(w)
        lo = max(cursor, bisect_left(times, t-tolerance))
        hi = bisect_right(times, t+tolerance)
        candidates = [j for j in range(lo,hi) if token(w['text']) == token(other[j]['text'])
                      and other[j]['probability'] >= min_probability]
        if candidates:
            j = min(candidates, key=lambda j: (abs(times[j]-t),j))
            matched.add(i)
            cursor = j+1
    return matched
