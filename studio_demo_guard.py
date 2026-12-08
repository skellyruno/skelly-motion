"""Conservative transcript-gap trimming for mixed speech and music recordings.

Only measured quiet spans intersecting requested removals may be removed.
An absent, failed, or incomplete analysis preserves the entire source.
"""
from __future__ import annotations
import math
import re
import subprocess
from pathlib import Path


def _ranges(spans, duration):
    normalized = []
    for a, b in spans:
        a, b = float(a), float(b)
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError('nonfinite interval')
        a, b = max(0.0, a), min(duration, b)
        if b > a:
            normalized.append((a, b))
    merged = []
    for a, b in sorted(normalized):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _complement(spans, duration):
    out, cursor = [], 0.0
    for a, b in spans:
        if a > cursor:
            out.append((cursor, a))
        cursor = b
    if cursor < duration:
        out.append((cursor, duration))
    return out


def guarded_keep(candidate_keep, silence, duration, pad=.35, min_cut=1.0):
    """Intersect candidate cuts with inward-padded, verified quiet spans."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('invalid duration')
    if not (math.isfinite(pad) and pad >= 0 and math.isfinite(min_cut) and min_cut > 0):
        raise ValueError('invalid guard settings')
    full = [(0.0, duration)]
    if not candidate_keep or not silence:
        return full
    try:
        kept = _ranges(candidate_keep, duration)
        if not kept:
            return full
        cuts = _complement(kept, duration)
        quiet = _ranges(silence, duration)
        accepted = []
        for a, b in cuts:
            for s, e in quiet:
                lo, hi = max(a, s + pad), min(b, e - pad)
                if hi - lo >= min_cut:
                    accepted.append((lo, hi))
        return _complement(_ranges(accepted, duration), duration) or full
    except (ValueError, TypeError, OverflowError):
        return full


_EVENT = re.compile(r'\bsilence_(start|end):\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')


def parse_silence(stderr, duration):
    """Reject malformed event order, never extrapolate an open silence."""
    spans, start = [], None
    for kind, value in _EVENT.findall(stderr):
        t = float(value)
        if not math.isfinite(t):
            return []
        if kind == 'start':
            if start is not None:
                return []
            start = t
        else:
            if start is None or t < start:
                return []
            spans.append((start, t))
            start = None
    if start is not None:
        return []
    return _ranges(spans, duration)


def detect_silence(source: Path, duration: float, *, start=0.0, timeout=180):
    """Scan the first audio stream; ffmpeg's combined-channel detector must be quiet."""
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(start) or start < 0:
        return []
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-xerror', '-nostats', '-loglevel', 'info',
           '-progress', 'pipe:1', '-ss', str(start),
           '-i', str(source), '-t', str(duration), '-map', '0:a:0', '-vn',
           '-af', 'silencedetect=noise=-50dB:d=1.5', '-f', 'null', '-']
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=timeout)
        if result.returncode != 0 or 'progress=end' not in result.stdout:
            return []
        clocks = re.findall(r'(?m)^out_time_us=(\d+)$', result.stdout)
        if not clocks or int(clocks[-1]) / 1e6 < duration - .1:
            return []
        # A partial decode must not be interpreted as a completed scan.
        if 'Error while decoding' in result.stderr or 'Invalid data found' in result.stderr:
            return []
        return parse_silence(result.stderr, duration)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def protect_mixed_audio(source, candidate_keep, duration, *, start=0.0):
    if candidate_keep == [(0.0, duration)]:
        return candidate_keep
    return guarded_keep(candidate_keep, detect_silence(source, duration, start=start), duration)
