"""Optional, contrastive CLIP matching of actual shot windows to speech cues.
No automatic download. Scores are relative evidence, not semantic certainty.
"""
import hashlib,math,os,re,subprocess,tempfile
from pathlib import Path
from studio_director_intelligence import ai_request
import studio_performance as perf
from studio_sequence_film_schedule import protected_intervals,terms
import studio_sequence as seq
import studio_timeline as tl
import studio_sequence_creative as creative
import studio_sequence_shot_scan as scout
from studio_semantic_schedule import select
from studio_narrative_finish import spread_phrases
from studio_media_probe import stamp


def cues(words,*,eligible=lambda start,end:True):
    out=[];group=[]
    for w in words:
        if group and (float(w['start'])-float(group[-1]['end'])>.55 or len(group)>=12 or float(w['end'])-float(group[0]['start'])>4.):
            out.append(group);group=[]
        group.append(w)
        if str(w['text']).endswith(('.', '?','!')):out.append(group);group=[]
    if group:out.append(group)
    return spread_phrases([(float(g[0]['start']),float(g[-1]['end']),' '.join(str(w['text']) for w in g)) for g in out if len(terms(' '.join(str(w['text']) for w in g)))>=2 and eligible(float(g[0]['start']),float(g[-1]['end']))])


def match(windows, phrases, model, request=None, *, samples=2):
    request=request or ai_request
    # Sample separated frames and reject changed source bytes.
    if samples not in (2,3):raise ValueError('Invalid semantic sample count')
    if not windows or not phrases:return []
    if len(windows)>6 or len(phrases)>16:raise ValueError('Semantic inference budget exceeded')
    with tempfile.TemporaryDirectory(prefix='semantic-shots-') as folder:
        files=[];valid=[];versions={};seen=set()
        for index,(key,path,offset,length) in enumerate(windows):
            pair=[];versions.setdefault(str(path),stamp(path))
            for frac in ((.20,.80) if samples==2 else (.15,.50,.85)):
                p=Path(folder)/f'{index}-{frac}.png'
                try:
                    r=subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-ss',f'{(offset+length*frac)/30:.6f}','-i',str(path),'-frames:v','1','-vf','scale=384:384:force_original_aspect_ratio=decrease','-threads','1',str(p)],capture_output=True,timeout=12,**perf.windows_child_options(True))
                    if r.returncode==0 and p.is_file():pair.append(str(p))
                except (OSError,subprocess.TimeoutExpired):pass
            if len(pair)==samples:
                # Aliases or repeated identical frames cannot supply independent
                # contrastive evidence. Keep the first exact decoded window.
                fingerprint=tuple(hashlib.sha256(Path(p).read_bytes()).digest() for p in pair)
                if fingerprint in seen:continue
                seen.add(fingerprint);valid.append((key,offset,length));files.extend(pair)
        if len({x[0] for x in valid})<2:return [] # require a distinct source competitor
        texts=['A relevant illustration of: '+p[2][:180] for p in phrases]+['A blank screen, unrelated decorative image, or generic background']
        scores=request({'operation':'match','model':str(Path(model).resolve()),'images':files,'texts':texts},timeout=180).get('scores')
        if not isinstance(scores,list) or len(scores)!=len(texts) or any(not isinstance(row,list) or len(row)!=len(files) or any(type(x) not in (int,float) or not math.isfinite(x) for x in row) for row in scores):raise ValueError('Invalid semantic scores')
        if any(stamp(path)!=before for path,before in versions.items()):raise ValueError('Semantic source changed during review')
    result=[]
    for i,(start,end,text) in enumerate(phrases):
        row=scores[i];ranked=sorted(((min(row[samples*j:samples*(j+1)]),j) for j in range(len(valid))),reverse=True)
        score,j=ranked[0]
        other=next(((value,k) for value,k in ranked[1:] if valid[k][0]!=valid[j][0]),None)
        if other is None:continue
        margin=score-other[0]
        negative=min(row[samples*j+k]-scores[-1][samples*j+k] for k in range(samples))
        if margin<.7 or negative<.5:continue
        if samples==3:
            # A single contradictory moment can defeat an otherwise plausible
            # window. Compare corresponding temporal samples, not just minima.
            rivals=[k for k in range(len(valid)) if valid[k][0]!=valid[j][0]]
            temporal_margin=min(row[samples*j+k]-max(row[samples*r+k] for r in rivals) for k in range(samples))
            if temporal_margin<.25:continue
        # Also reject if the same window scores better against a different cue.
        same_text=lambda p:' '.join(re.findall(r"[^\W_]+(?:['’][^\W_]+)*",p[2].casefold().replace('’',"'")))
        cue_margin=min(row[samples*j+k]-max((scores[h][samples*j+k] for h in range(len(phrases)) if h!=i and same_text(phrases[h])!=same_text(phrases[i])),default=row[samples*j+k]-1.) for k in range(samples))
        if cue_margin<.25:continue
        key,off,n=valid[j];result.append({'asset':key,'offset':off,'length':n,'start':start,'end':end,'cue':text,'competitor_margin':round(margin,3),'negative_margin':round(negative,3),'cue_margin':round(cue_margin,3),**({'temporal_margin':round(temporal_margin,3)} if samples==3 else {})})
    return result


def propose(state,assets,words,instruction,*,model=None,request=None):
    seq.validate(state,assets);total=state['base']['frames'];spoken=tl.remap_words(words,state['base'])
    model=model or os.getenv('SKELLYMOTION_VISION_MODEL','')
    def empty(reason):return {'suggestions':[],'warning':reason}
    if not model or not (Path(model)/'config.json').is_file():return empty('Install and configure the optional local vision model first. No tag-based fallback in semantic mode.')
    occupied=protected_intervals(state,spoken)
    def eligible(start,end):
        cue=round(start*30)
        # Minimum usable cutaway is 30 frames; reject only when none of the
        # scheduler's allowed starts can contain this cue outside protection.
        return any(at<=cue<at+30 and at+30<=total-15 and not any(at<hi+6 and at+36>lo for lo,hi in occupied)
                   for at in {max(15,min(total-45,cue-lead)) for lead in (0,6,12,18)})
    phrases=cues(spoken,eligible=eligible)
    if not phrases:return empty('No usable timed phrase outside protected picture regions.')
    groups=[];scanned=0
    for key,a in sorted(assets.items()):
        if scanned>=6:break
        if key=='source' or a.get('music') or not a.get('has_video') or {str(x).casefold() for x in a.get('keywords',[])}&{'finished','captioned','baked-titles','baked-subtitles','a-b-proof'}:continue
        scanned+=1
        n=min(60 if terms(instruction)&{'fast','energetic','punchy'} else 90,tl.duration_frames(a['duration']))
        if n<30:continue
        if 'approved_range' in a:
            from studio_sequence_documentary import windows
            n=min(n,a['approved_range'][1]-a['approved_range'][0])
            alternatives=windows(a,n)
            if alternatives:groups.append([(key,a['path'],off,n) for q,off in alternatives])
            continue
        if a['duration']>24:
            try:alternatives=scout.scan(a['path'],a['duration'],n)
            except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired):continue
            if alternatives:groups.append([(key,a['path'],off,n) for q,off in alternatives])
            continue
        try:v=creative.visual(a)
        except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired):continue
        q=v.get('sample_quality') or [v['quality']];count=max(1,math.ceil(n/15));ranges=[(sum(q[i:i+count])/count,i*15) for i in range(max(0,len(q)-count+1)) if i*15+n<=tl.duration_frames(a['duration']) and not any(i*.5<t<(i*15+n)/30 for t in v.get('scene_changes',[]))]
        if ranges:
            quality,off=max(ranges)
            if math.isfinite(quality) and quality>=.35:
                alternatives=[(key,a['path'],off,n)]
                for q,other in sorted(ranges,reverse=True):
                    if math.isfinite(q) and q>=.35 and abs(other-off)>=max(n,150):
                        alternatives.append((key,a['path'],other,n));break
                groups.append(alternatives)
    windows=scout.allocate(groups)
    try:matches=match(windows,phrases,model,request,samples=3)
    except (ValueError,RuntimeError,OSError,TypeError,AttributeError,subprocess.TimeoutExpired):return empty('Local semantic inference failed; original edit preserved.')
    occupied=protected_intervals(state,spoken);ids={x['id'] for x in state['layers']};actions=[];evidence=[]
    for at,row in select(matches,total,occupied,min(6,seq.MAX_LAYERS-len(state['layers']))):
        key,n=row['asset'],row['length']
        ident=next('semantic-'+str(i) for i in range(1,1000) if 'semantic-'+str(i) not in ids);ids.add(ident)
        actions.append({'op':'put','layer':{'id':ident,'kind':'visual','asset':key,'at':at,'length':n,'offset':row['offset'],'fade':3}});evidence.append({**row,'at_seconds':at/30})
    if not actions:return empty('No sufficiently distinct semantic match outside protected regions. No changes proposed.')
    action={'op':'batch','actions':sorted(actions,key=lambda a:a['layer']['at'])};candidate=seq.apply(state,action,assets)
    return {'suggestions':[{'reason':'Compose cutaways using contrastive local vision evidence from three frames per selected source window.','action':action,'preview':{'before_frames':total,'after_frames':candidate['base']['frames'],'layers':candidate['layers'],'transitions':candidate['transitions']},'evidence':sorted(evidence,key=lambda r:r['at_seconds'])}],'warning':'Local CLIP relative matches, not verified object identity or full temporal understanding. Review cue relevance and embedded text; no filename or tag matching used for selection. Long sources are sampled sparsely across four regions, not exhaustively.'}
