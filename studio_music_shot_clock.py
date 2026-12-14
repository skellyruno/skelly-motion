"""Keep music-directed shot boundaries within the supported generation clock."""


def boundary(start,end,desired,anchors,lyrics):
    # A short whole section is allowed when there is no possible alternative.
    # Otherwise keep a valid 24–180 frame shot and avoid a tiny final fragment.
    if end-start<=24:return end
    upper=min(end,start+180)
    if 0<end-upper<24:upper=end-24
    target=min(upper,start+max(24,desired))
    if end-target<24 and end-start<=180:return end
    possible=[f for f in anchors if start+24<=f<=min(upper,end-24) and abs(f-target)<=12
              and not any(l['start']<f<l['end'] for l in lyrics)]
    if possible:return min(possible,key=lambda f:(abs(f-target),f))
    line=next((l for l in lyrics if l['start']<target<l['end']),None)
    if line and start+24<=line['end']<=upper and (line['end']==end or end-line['end']>=24):
        return line['end']
    return target


def improve_boundaries(cuts,anchors,lyrics,desired):
    """Coordinate all internal boundaries within a section, without extra shots.

    Search a bounded +/-30 frame neighborhood of each existing boundary. The
    original plan is feasible and retained unless lyric splits strictly fall.
    Shot duration, section endpoints and the generation clock stay protected.
    """
    if len(cuts)<3 or not lyrics:return cuts
    from bisect import bisect_right
    starts=[l['start'] for l in lyrics];ends=[l['end'] for l in lyrics]
    def split(f):
        i=bisect_right(starts,f)-1
        return int(i>=0 and starts[i]<f<ends[i])
    original=sum(split(f) for f in cuts[1:-1])
    if not original:return cuts
    anchors=set(anchors);states={cuts[0]:((0,0,0,0),())}
    for i,nominal in enumerate(cuts[1:],1):
        last=i==len(cuts)-1
        options=[nominal] if last else range(max(cuts[0]+24*i,nominal-30),min(cuts[-1]-24*(len(cuts)-1-i),nominal+30)+1)
        nxt={}
        for f in options:
            best=None
            for prev,(score,path) in states.items():
                n=f-prev
                if not 24<=n<=180:continue
                cost=(score[0]+(0 if last else split(f)),score[1]+(n-desired)**2,score[2]+int(not last and f not in anchors),score[3]+abs(f-nominal))
                item=(cost,path+(f,))
                if best is None or item<best:best=item
            if best is not None:nxt[f]=best
        states=nxt
        if not states:return cuts
    score,path=states[cuts[-1]]
    return [cuts[0],*path] if score[0]<original else cuts
