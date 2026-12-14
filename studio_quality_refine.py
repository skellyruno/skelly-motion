"""Evidence-gated picture repair and long-film campaign allocation."""
import cv2 as cv
import numpy as np


def small(x):
    return cv.resize(x,(96,54),interpolation=cv.INTER_AREA)


def refine_grade(source,styled,matte=None):
    """Accept restrained source blends only when sampled defects decrease."""
    s=small(np.clip(source,0,1));t=small(np.clip(styled,0,1))
    weights=np.array([[.0722,.7152,.2126]],np.float32)
    g=cv.transform(s,weights);mask=np.ones(g.shape,bool) if matte is None else small(matte)>.75
    if mask.sum()<32:return styled,0,0.
    edge=float(np.abs(cv.Laplacian(g,cv.CV_32F))[mask].mean())
    def loss(x):
        y=cv.transform(x,weights)
        clip=max(0.,float((x.max(2)>.985).mean()-(s.max(2)>.985).mean())-.035)
        dark=max(0.,float((g[mask]*.65-y[mask]).mean())-.025)
        detail=max(0.,edge*.50-float(np.abs(cv.Laplacian(y,cv.CV_32F))[mask].mean())) if edge>.035 else 0.
        return np.array([clip,dark,detail],np.float64)
    baseline=loss(t);base=float(baseline.sum())
    if base<.02:return styled,0,0.
    support=np.ones(g.shape,np.float32) if matte is None else small(matte).clip(0,1)
    support=np.maximum(support,np.clip((t.max(2)-.96)/.04,0,1))
    best=base;amount=0.
    for blend in (.20,.40,.60):
        trial=t+(s-t)*(support*blend)[...,None];metrics=loss(trial);score=float(metrics.sum())
        if np.all(metrics<=baseline+.002) and score<best-.005:best=score;amount=blend
        if best<.02:break
    if not amount:return styled,0,0.
    field=cv.resize(support,(source.shape[1],source.shape[0]),interpolation=cv.INTER_LINEAR)*amount
    candidate=styled+(source-styled)*field[...,None]
    actual=loss(small(np.clip(candidate,0,1)));gain=base-float(actual.sum())
    if np.any(actual>baseline+.002) or gain<=.005:return styled,0,0.
    return candidate,1,gain


def relative_key(depth,matte):
    """Image-space relative depth slopes, not calibrated surface normals."""
    if depth is None or matte is None or depth.shape!=matte.shape or not np.isfinite(depth).all() or np.ptp(depth)<.08:return None
    d=cv.GaussianBlur(small(depth),(5,5),1.)
    gx=cv.Sobel(d,cv.CV_32F,1,0,ksize=3);gy=cv.Sobel(d,cv.CV_32F,0,1,ksize=3)
    slope=np.clip(-.65*gx-.35*gy,-.12,.12)
    return cv.resize(slope,(depth.shape[1],depth.shape[0]),interpolation=cv.INTER_LINEAR)*matte


def linear_key(styled,key,strength):
    """Apply bounded exposure in linear-light approximation with highlight rolloff.

    Relative depth supplies a spatial modulation, not physical surface normals.
    Preserve the original out-of-range signal for downstream grade review.
    """
    if key is None:return styled
    key=np.asarray(key,np.float32)
    if key.shape!=styled.shape[:2] or not np.isfinite(key).all():return styled
    peak=np.clip(styled.max(axis=2),0,1)
    # Fade the key near white, and apply only a small exposure correction.
    stops=np.clip(key,-.12,.12)*float(strength)*1.1*(1-.8*peak**4)
    gain=np.exp2(stops/2.2).astype(np.float32)
    return styled*gain[...,None]


def campaign_order(candidates,limit,*,budget=None,frame_budget=900):
    """Keep small campaigns stable; spread long campaigns and reuse prior renders."""
    if len(candidates)<=6:return candidates
    recovered=[x for x in candidates if x[0]['action']=='recover'];new=[x for x in candidates if x[0]['action']!='recover']
    if not new:return recovered
    count=min(max(0,limit-len(recovered)),len(new));chosen=[];positions=[x[2] for x in new]
    for target in np.linspace(positions[0],positions[-1],count):
        chosen.append(min((i for i in range(len(new)) if i not in chosen),key=lambda i:(abs(positions[i]-target),i)))
    spread=recovered+[new[i] for i in chosen]+[x for i,x in enumerate(new) if i not in chosen]
    if budget is None:return spread
    # Only repair a budget-starved standard campaign. Preserve the normal spread
    # and immutable provenance; authored profiles never call this allocator.
    def greedy(rows):
        selected=[];frames=cost=0
        for task,cost_i,at in rows:
            n=task['frames']
            if len(selected)<limit and frames+n<=frame_budget and cost+cost_i<=budget:
                selected.append((task,cost_i,at));frames+=n;cost+=cost_i
        return selected,frames,cost
    first,_,_=greedy(spread)
    if len(first)==limit:return spread
    keep,used,cost=greedy(recovered);left=limit-len(keep);remaining=frame_budget-used;money=budget-cost
    if not left:return spread
    # Exact bounded count/frame feasibility, minimum pixel cost per state.
    # Only invoked when the usual timeline allocation cannot fill the job limit.
    states={(0,0):(0,())}
    for i,(task,c,_) in enumerate(new):
        n=task['frames']
        if c>money or n>remaining:continue
        for (k,f),(spent,ids) in list(states.items()):
            if k>=left or f+n>remaining or spent+c>money:continue
            key=(k+1,f+n);candidate=(spent+c,ids+(i,))
            if key not in states or candidate<states[key]:states[key]=candidate
    k,f=max(states,key=lambda key:(key[0],key[1]))
    if k+len(keep)<=len(first):return spread
    preferred=keep+[new[i] for i in states[k,f][1]]
    keys={x[0]['shot'] for x in preferred}
    return preferred+[x for x in spread if x[0]['shot'] not in keys]


def fragment_support(labels,ids,stats,prior):
    """Retain small disconnected components only with current and transported evidence."""
    main=(labels==ids[0]).astype(np.uint8)
    support=cv.dilate(main,np.ones((7,7),np.uint8));count=0
    if prior is None:return support,count
    near=cv.dilate(main,np.ones((19,19),np.uint8))>0
    core=int(main.sum())
    for j in ids[1:]:
        area=int(stats[j,cv.CC_STAT_AREA]);part=labels==j
        if not 8<=area<=.25*core:continue
        if float(near[part].mean())<.30 or float((prior[part]>.55).mean())<.65:continue
        support|=cv.dilate(part.astype(np.uint8),np.ones((3,3),np.uint8));count+=1
    return support,count


DEFECTS=('unexpected_black','added_clipping','detail_loss','exposure_jumps','source_darkening')


def should_retry(report):
    q=report['technical_review'];n=q['frames']
    return 24<=n<=180 and sum(q.get(k,0) for k in DEFECTS)>=max(3,.05*n)


def prefer_retry(original,candidate):
    """No trade of one technical defect for another or loss of confirmed performer coverage."""
    a=original['technical_review'];b=candidate['technical_review']
    before=original.get('scene_words',{}).get('minimum_visible_fraction')
    after=candidate.get('scene_words',{}).get('minimum_visible_fraction')
    if before is not None and (after is None or after<before-.05):return False
    if not set(original.get('scene_words',{}).get('visible_motifs',())).issubset(candidate.get('scene_words',{}).get('visible_motifs',())):return False
    if candidate.get('scene_words',{}).get('staged_frames',0)<original.get('scene_words',{}).get('staged_frames',0):return False
    if b.get('matte_discontinuities',0)>a.get('matte_discontinuities',0):return False
    if candidate.get('subject_evidence',{}).get('spatial_discontinuities',0)>original.get('subject_evidence',{}).get('spatial_discontinuities',0):return False
    return (a['frames']==b['frames'] and not candidate['codec_review']['needs_review']
            and candidate['matte_frames']>=.95*original['matte_frames']
            and candidate['original_emblem_frames']>=original['original_emblem_frames']
            and candidate.get('behind_emblem_frames',0)>=original.get('behind_emblem_frames',0)
            and candidate.get('relative_depth_frames',0)>=original.get('relative_depth_frames',0)
            and candidate.get('depth_key_frames',0)>=original.get('depth_key_frames',0)
            and candidate.get('scene_words',{}).get('visible_events',0)>=original.get('scene_words',{}).get('visible_events',0)
            and candidate.get('scene_words',{}).get('visible_frames',0)>=original.get('scene_words',{}).get('visible_frames',0)
            and candidate.get('scene_words',{}).get('depth_qualified_frames',0)>=original.get('scene_words',{}).get('depth_qualified_frames',0)
            and candidate['accent_frames']==original['accent_frames']
            and all(b.get(k,0)<=a.get(k,0) for k in DEFECTS)
            and sum(a.get(k,0)-b.get(k,0) for k in DEFECTS)>=2)
