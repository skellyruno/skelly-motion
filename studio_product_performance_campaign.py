"""R22: real song-driven capture campaign and control-aware camera planning.
No generated UI or inferred DSP. Private capture assets remain local. The native
adapter must provide complete successful takes; incomplete directories never pass.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, subprocess, tempfile
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np

FPS=30; RATE=48000; FRAMES=120; SAMPLES=192000
# Explicit authored controls on the known rack metadata, not guessed positions.
# Other continuous controls can be addressed by type/index; native adapter checks
# actual editor attachment. Special native panels require dedicated adapters.
@dataclass(frozen=True)
class Effect:
    name:str; type:int; knob:int; label:str; band:int; center:float; span:float
EFFECTS=(Effect('Opto C (Legacy)',2,0,'Threshold',0,.53,.48),
         Effect('Demon',31,1,'Formant',1,.5,.44),
         Effect('Warm Drive',46,0,'Drive',0,.37,.34),
         Effect('Twin Chorus',6,1,'Depth',2,.48,.5),
         Effect('Tune',11,0,'Retune',1,.5,.44),
         Effect('Impact',18,0,'Attack',2,.5,.42),
         Effect('Bell 73',19,1,'Gain',1,.5,.42),
         Effect('Emerald Clip',47,0,'Drive',0,.35,.35),
         Effect('Stereo Stage',48,0,'Width',1,.54,.38))

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def source_audio(path):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:a:0','-t','30','-ar',str(RATE),'-ac','2','-f','f32le','-'])
    a=np.frombuffer(raw,dtype='<f4')
    if a.size!=30*RATE*2 or not np.isfinite(a).all() or np.max(np.abs(a))>1:raise ValueError('expected finite 30-second stereo source, peak at most one')
    return a.reshape(-1,2)

def segment(audio,start):
    if type(start)!=int or not 0<=start<=624:raise ValueError('start is an exact 24 fps frame, 0 through 624')
    a=np.asarray(audio)[start*2000:start*2000+SAMPLES]
    if a.shape!=(SAMPLES,2) or not np.isfinite(a).all() or np.max(abs(a))>1 or np.mean(a*a)<1e-10:raise ValueError('invalid capture segment')
    return np.ascontiguousarray(a,dtype='<f4')

def band_features(a):
    """120 measured spectral energies and positive spectral flux, no stem claims."""
    if np.shape(a)!=(SAMPLES,2) or not np.isfinite(a).all():raise ValueError('invalid stereo segment')
    # Stereo energy rather than mono sum avoids anti-phase cancellation.
    x=a.reshape(FRAMES,1600,2)*np.hanning(1600)[None,:,None]
    power=abs(np.fft.rfft(x,n=2048,axis=1))**2;power=power.mean(axis=2)
    hz=np.fft.rfftfreq(2048,1/RATE);out=[]
    for lo,hi in ((35,180),(180,2400),(2400,12000)):
        band=np.sqrt(np.mean(power[:,(hz>=lo)&(hz<hi)],axis=1))
        v=np.log1p(band);flux=np.maximum(0,np.diff(v,prepend=v[0]));out.append((v,flux))
    return np.array(out,dtype=np.float64)

def robust(v):
    low,high=np.quantile(v,[.1,.95]);return np.clip((v-low)/max(high-low,1e-9),0,1)

def validate_plan(v):
    a=np.asarray(v,dtype=np.float64)
    if a.shape!=(FRAMES,) or not np.isfinite(a).all() or np.any(a<.1-1e-8) or np.any(a>.9+1e-8) or np.max(abs(np.diff(a)))>.120001 or np.ptp(a)<.05:raise ValueError('invalid or motionless automation')
    return a

def musical_plan(a,effect):
    if effect.band not in (0,1,2) or not .1<=effect.center<=.9 or not 0<effect.span<=.8:raise ValueError('invalid control profile')
    energy,flux=band_features(a)[effect.band];drive=.52*robust(energy)+.48*robust(flux)
    # Offline anticipation by one capture frame, sustained releases, bounded slew.
    ahead=np.r_[drive[1:],drive[-1]];env=np.empty(FRAMES);env[0]=drive[0]
    for i in range(1,FRAMES):env[i]=max(drive[i],.84*env[i-1],.68*ahead[i])
    target=np.clip(effect.center+effect.span*(env-.5),.101,.899);out=np.empty(FRAMES);out[0]=target[0]
    for i in range(1,FRAMES):out[i]=out[i-1]+np.clip(target[i]-out[i-1],-.09,.09)
    return validate_plan(out)

def score_take(meta,readbacks,changes):
    """Rank verified visual variation, not perceived sound quality or DSP fitness."""
    r=validate_plan(readbacks);c=np.asarray(changes,dtype=np.float64)
    if c.shape!=(FRAMES,) or not np.isfinite(c).all() or np.any(c<0):raise ValueError('invalid change evidence')
    area=meta['control'][2]*meta['control'][3];motion=np.clip(np.count_nonzero(c)/119,0,1)
    density=np.clip(np.mean(c)*4/max(1,area),0,1)
    return float(.50*np.ptp(r)+.30*motion+.20*density)

def roi_camera(control,shape,aspect=4/3,padding=2.1):
    """Exact measured control bounds, uniform camera crop incl label, no guessing."""
    iw,ih=map(int,shape);x,y,w,h=map(int,control)
    if not math.isfinite(aspect) or aspect<=0 or not math.isfinite(padding) or padding<1 or min(iw,ih,w,h)<=0 or min(x,y)<0 or x+w>iw or y+h>ih:raise ValueError('invalid native geometry')
    cw=max(w*padding,h*padding*aspect);cw=min(cw,iw,ih*aspect);ch=cw/aspect
    if cw<w or ch<h:raise ValueError('control cannot fit camera aspect')
    cx=np.clip(x+w/2-cw/2,0,iw-cw);cy=np.clip(y+h/2-ch/2,0,ih-ch)
    return float(cx),float(cy),float(cw),float(ch)

def take_names():return ('take.json','events.csv','dry.f32','processed.f32','context-first.png','context-last.png',*(f'focus-{i:04d}.png' for i in range(FRAMES)))

def verify_take(folder,a,expected_plan,*,type_id,knob,scale,decode=True,context_aspect=1260/842):
    from PIL import Image
    root=Path(folder);m=json.loads((root/'take.json').read_text());expected_plan=validate_plan(expected_plan)
    for key,val in {'version':1,'type':type_id,'knob':knob,'scale':scale,'fps':30,'frames':120,'sample_rate':48000}.items():
        if m.get(key)!=val:raise ValueError('native metadata mismatch '+key)
    if len(m['context'])!=2 or m['context'][0]!=3840 or not 64<=m['context'][1]<=8192 or (context_aspect is not None and abs(m['context'][1]-3840/context_aspect)>2) or len(m['focus'])!=2 or len(m['control'])!=4 or any(not 64<=v<=8192 for v in m['focus']):raise ValueError('missing native UHD context geometry')
    roi_camera(m['control'],m['focus']);rows=list(csv.DictReader((root/'events.csv').open(newline='')))
    if len(rows)!=FRAMES or any(int(r['frame'])!=i or int(r['sample'])!=i*1600 for i,r in enumerate(rows)):raise ValueError('capture clock mismatch')
    requested=np.array([float(r['requested']) for r in rows]);readback=np.array([float(r['readback']) for r in rows]);changes=np.array([int(r['changed_pixels']) for r in rows]);validate_plan(readback)
    if not np.allclose(requested,expected_plan,atol=2e-6,rtol=0) or not np.allclose(readback,requested,atol=1e-4,rtol=0):raise ValueError('real parameter readback differs from musical plan')
    if changes[0]!=0 or np.any(changes<0) or np.count_nonzero(changes)<4 or m['changed_frames']!=np.count_nonzero(changes):raise ValueError('insufficient actual control motion')
    dry=np.fromfile(root/'dry.f32',dtype='<f4');wet=np.fromfile(root/'processed.f32',dtype='<f4');a=np.asarray(a,dtype='<f4').reshape(-1)
    if dry.shape!=(SAMPLES*2,) or wet.shape!=dry.shape or not np.array_equal(a,dry) or not np.isfinite(wet).all():raise ValueError('native audio evidence invalid')
    diff=float(np.sum((wet.astype(np.float64)-dry)**2));peak=float(np.max(abs(wet)))
    if diff<1e-6 or not math.isclose(diff,m['difference_energy'],rel_tol=1e-6,abs_tol=1e-8) or not math.isclose(peak,m['peak'],rel_tol=1e-6,abs_tol=1e-8):raise ValueError('native audio metrics mismatch')
    if type(m['latency'])!=int or m['latency']<0:raise ValueError('invalid latency')
    if {p.name for p in root.glob('focus-*.png')}!={f'focus-{i:04d}.png' for i in range(FRAMES)}:raise ValueError('incomplete native sequence')
    hashes={};previous=None;cx,cy,cw,ch=m['control'];frame=0
    for name in take_names():
        path=root/name;hashes[name]=digest(path)
        if name.endswith('.png'):
            with Image.open(path) as im:
                size=m['focus'] if name.startswith('focus') else m['context']
                if im.format!='PNG' or list(im.size)!=size:raise ValueError('native frame size mismatch')
                if decode:
                    im.load()
                    if name.startswith('focus'):
                        region=np.array(im.convert('RGBA'))[cy:cy+ch:2,cx:cx+cw:2]
                        actual=0 if previous is None else np.count_nonzero(np.any(region!=previous,axis=2))
                        if actual!=changes[frame]:raise ValueError('native pixel-change trace mismatch')
                        previous=region.copy();frame+=1
    return {'metadata':m,'files':hashes,'visual_score':score_take(m,readback,changes),'camera':roi_camera(m['control'],m['focus']),'peak':peak,'difference_energy':diff}

def renderer_manifest(path):
    p=Path(path);m=json.loads(p.read_text())
    if not isinstance(m,dict) or set(m)!={'renderer','sha256','source_commit'} or not re.fullmatch(r'[0-9a-f]{64}',m['sha256']) or not re.fullmatch(r'[0-9a-f]{40}',m['source_commit']):raise ValueError('trusted renderer manifest required')
    r=(p.parent/m['renderer']).resolve()
    if not r.is_file() or digest(r)!=m['sha256']:raise ValueError('renderer digest mismatch')
    return r,m

def capture(source,manifest,root,effect,start,scale=2):
    root=Path(root).resolve()
    if root.exists():raise FileExistsError(root)
    if type(scale)!=int or scale not in (1,2,3,4):raise ValueError('native scale 1–4 required')
    renderer,pin=renderer_manifest(manifest);a=segment(source_audio(source),start);plan=musical_plan(a,effect)
    with tempfile.TemporaryDirectory() as td:
        pcm=Path(td)/'input.f32';a.tofile(pcm);schedule=Path(td)/'automation.txt';np.savetxt(schedule,plan,fmt='%.9f')
        cmd=[str(renderer),'--module-performance',str(pcm),str(schedule),str(root),str(effect.type),str(effect.knob),str(scale)]
        if os.name!='nt':cmd=['xvfb-run','-a','-s','-screen 0 1920x1200x24',*cmd]
        subprocess.run(cmd,check=True,timeout=600)
    result=verify_take(root,a,plan,type_id=effect.type,knob=effect.knob,scale=scale)
    result.update({'source_commit':pin['source_commit'],'renderer_sha256':pin['sha256'],'start_frame':start,'effect':effect.name,'label':effect.label,'profile':asdict(effect),'input_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'automation':plan.tolist()})
    with (root/'sealed-take.json').open('x') as f:json.dump(result,f,indent=2)
    return result

def preflight(source,starts=(96,192,288,384,480)):
    """Select an explicit nonoverlapping editorial window for each of five leads."""
    import itertools
    if len(starts)!=5 or any(type(k)!=int or not 0<=k<=624 for k in starts) or any(b-a<96 for a,b in zip(starts,starts[1:])):raise ValueError('five ordered nonoverlapping four-second windows required')
    audio=source_audio(source);chosen=EFFECTS[:5];scores=np.zeros((len(chosen),len(starts)));plans={}
    for i,e in enumerate(chosen):
        for j,start in enumerate(starts):
            try:v=musical_plan(segment(audio,start),e)
            except ValueError:scores[i,j]=-1;continue
            plans[i,j]=v;scores[i,j]=np.ptp(v)+.5*np.mean(np.abs(np.diff(v)))
    order=max(itertools.permutations(range(len(chosen))),key=lambda p:sum(scores[p[j],j] for j in range(len(starts))))
    if any((i,j) not in plans for j,i in enumerate(order)):raise ValueError('song lacks suitable automation in one of the planned windows')
    return [{'effect':chosen[i].name,'type':chosen[i].type,'knob':chosen[i].knob,'label':chosen[i].label,'start_frame':starts[j],'end_frame':starts[j]+96,'normalized_min':float(min(plans[i,j])),'normalized_max':float(max(plans[i,j])),'score':float(scores[i,j]),'automation':plans[i,j].tolist()} for j,i in enumerate(order)]

def inventory(manifest):
    renderer,_=renderer_manifest(manifest)
    raw=subprocess.check_output([str(renderer),'--performance-inventory'],text=True,timeout=15)
    rows=list(csv.DictReader(raw.splitlines(),delimiter='\t'));out=[]
    if not rows:raise ValueError('empty renderer inventory')
    for r in rows:
        t,k=int(r['type']),int(r['knob']);default=float(r['default']);cat=int(r['category'])
        if not 0<t<1000 or not 0<=k<6 or not 0<=default<=1 or cat not in (1,2,3,4):raise ValueError('invalid renderer inventory')
        if int(r['available'])==1:out.append({'type':t,'knob':k,'effect':r['effect'],'label':r['label'],'default':default,'category':cat})
    if not out or len({(r['type'],r['knob']) for r in out})!=len(out):raise ValueError('invalid available inventory')
    return out

def candidate_profiles(rows):
    """One bounded continuous control per available module; verify actual bindings at capture."""
    priority=('mix','depth','amount','thresh','threshold','width','drive','attack','wet','high air','comp','retune','gain','range','input','ceiling','pan','freq')
    profiles=[]
    for t in sorted({r['type'] for r in rows}):
        options=[r for r in rows if r['type']==t]
        curated=next((e for e in EFFECTS if e.type==t and any(r['knob']==e.knob for r in options)),None)
        if curated:profiles.append(curated);continue
        def rank(r):
            label=r['label'].lower();return (priority.index(label) if label in priority else len(priority),r['knob'])
        r=min(options,key=rank);band=0 if r['category']==1 else 2 if r['category']==3 else 1
        profiles.append(Effect(r['effect'],t,r['knob'],r['label'],band,float(np.clip(r['default'],.3,.7)),.34))
    return profiles

def record_catalog(source,manifest,root,scale=2):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);audio=source_audio(source);reports=[]
    for e in candidate_profiles(inventory(manifest)):
        best=None
        for start in range(0,625,48):
            try:plan=musical_plan(segment(audio,start),e)
            except ValueError:continue
            score=float(np.ptp(plan)+.5*np.mean(abs(np.diff(plan))))
            if best is None or score>best[0]:best=(score,start)
        if best is None:reports.append({'effect':e.name,'status':'no suitable music segment'});continue
        folder=root/f'{best[1]:04d}-{e.type:02d}';print(f'Capture candidate {e.name}',flush=True)
        try:
            if folder.exists():
                verified=open_take(folder,source)
                if verified['profile']!=asdict(e) or verified['renderer_sha256']!=renderer_manifest(manifest)[1]['sha256'] or verified['metadata']['scale']!=scale:raise ValueError('existing evidence does not match requested profile')
            else:verified=capture(source,manifest,folder,e,best[1],scale)
            reports.append({'effect':e.name,'status':'verified','folder':str(folder),'visual_score':verified['visual_score']})
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as ex:
            reports.append({'effect':e.name,'status':'failed','reason':str(ex)})
        with (root/'catalog-report.json.tmp').open('w') as f:json.dump(reports,f,indent=2)
        os.replace(root/'catalog-report.json.tmp',root/'catalog-report.json')
    return reports

def open_take(root,source,*,decode=True):
    root=Path(root);seal=json.loads((root/'sealed-take.json').read_text())
    if not re.fullmatch(r'[0-9a-f]{40}',str(seal.get('source_commit',''))) or not re.fullmatch(r'[0-9a-f]{64}',str(seal.get('renderer_sha256',''))):raise ValueError('missing native provenance')
    m=seal['metadata'];e=Effect(**seal['profile'])
    if (e.type,e.knob)!=(m['type'],m['knob']) or seal['effect']!=e.name or seal['label']!=e.label:raise ValueError('unrecognized captured control')
    a=segment(source_audio(source),seal['start_frame']);plan=musical_plan(a,e)
    if seal['input_sha256']!=hashlib.sha256(a.tobytes()).hexdigest() or not np.array_equal(np.array(seal['automation']),plan):raise ValueError('take and song/automation do not match')
    proof=verify_take(root,a,plan,type_id=e.type,knob=e.knob,scale=m['scale'],decode=decode)
    if proof['files']!=seal['files'] or proof['metadata']!=m:raise ValueError('sealed native evidence changed')
    return {**seal,**proof,'folder':root}

def select_takes(takes):
    """Select highest-scoring nonoverlapping performances with distinct effects.
    Score is visual control movement, not a sound-quality or aesthetic verdict.
    """
    import functools
    if len(takes)>64:raise ValueError('choose at most 64 candidate takes per advertisement')
    ordered=sorted(takes,key=lambda x:(x['start_frame'],x['metadata']['type'],str(x.get('folder',''))))
    @functools.lru_cache(maxsize=None)
    def visit(i,until,used):
        if i==len(ordered):return 0.,()
        a=ordered[i];best=visit(i+1,until,used);t=a['metadata']['type'];start=a['start_frame']
        if start>=until and t not in used:
            value,ids=visit(i+1,start+96,tuple(sorted((*used,t))))
            proposal=(value+1.+a['visual_score'],(i,*ids))
            if proposal[0]>best[0]:best=proposal
        return best
    return [ordered[i] for i in visit(0,0,())[1]]

def record_campaign(source,manifest,root,scale=2):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    plan=preflight(source);report=[]
    for t in plan:
        e=next(x for x in EFFECTS if x.type==t['type']);folder=root/f"{t['start_frame']:04d}-{e.type:02d}"
        print(f"Recording {e.name}: {t['start_frame']/24:.2f}s",flush=True)
        if folder.exists():
            # Fail closed; don't overwrite a failed native recording.
            result=open_take(folder,source)
            if result['metadata']['scale']!=scale:raise ValueError('existing take uses different native scale')
            if result['renderer_sha256']!=renderer_manifest(manifest)[1]['sha256']:raise ValueError('existing take uses different renderer')
        else:result=capture(source,manifest,folder,e,t['start_frame'],scale)
        report.append({'folder':str(folder),'effect':e.name,'score':result['visual_score']})
        print(f"Verified {e.name} ({len(report)}/{len(plan)})",flush=True)
    return report

def export_campaign(source,root,output,format='hd'):
    """Keep all non-replaced R21 frames, author new shots only from real takes."""
    from studio_product_campaign_edit import render_campaign
    takes=select_takes([open_take(p.parent,source) for p in sorted(Path(root).glob('*/sealed-take.json'))])
    if not takes:raise ValueError('no verified native performances available')
    return render_campaign(source,takes,output,format)

def main():
    import sys
    if sys.argv[1:]==['--gui']:
        from studio_product_campaign_workbench import launch
        return launch()
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('plan');q.add_argument('source');q.add_argument('output',type=Path)
    q=sub.add_parser('capture');q.add_argument('source');q.add_argument('manifest');q.add_argument('output');q.add_argument('--effect',type=int,required=True);q.add_argument('--start',type=int,required=True);q.add_argument('--scale',type=int,default=2)
    q=sub.add_parser('record');q.add_argument('source');q.add_argument('manifest');q.add_argument('output');q.add_argument('--scale',type=int,default=2)
    q=sub.add_parser('catalog');q.add_argument('manifest')
    q=sub.add_parser('record-catalog');q.add_argument('source');q.add_argument('manifest');q.add_argument('output');q.add_argument('--scale',type=int,default=2)
    q=sub.add_parser('export');q.add_argument('source');q.add_argument('takes');q.add_argument('output');q.add_argument('--format',choices=('hd','preview'),default='hd')
    a=p.parse_args()
    if a.mode=='catalog':print(json.dumps([asdict(v) for v in candidate_profiles(inventory(a.manifest))],indent=2))
    elif a.mode=='record-catalog':
        r=record_catalog(a.source,a.manifest,a.output,a.scale)
        if any(t['status']!='verified' for t in r):raise SystemExit('Some modules did not produce verified takes; inspect catalog-report.json')
    elif a.mode=='record':record_campaign(a.source,a.manifest,a.output,a.scale)
    elif a.mode=='export':export_campaign(a.source,a.takes,a.output,a.format)
    elif a.mode=='plan':
        result=preflight(a.source)
        with a.output.open('x') as f:json.dump({'status':'planned, not captured','takes':result},f,indent=2)
        print('Prepared five proposed native performances; no native proof yet.')
    else:
        e=next((v for v in EFFECTS if v.type==a.effect),None)
        if e is None:raise ValueError('effect requires an explicit supported control profile')
        r=capture(a.source,a.manifest,a.output,e,a.start,a.scale);print(json.dumps({k:r[k] for k in ('effect','start_frame','visual_score','peak','difference_energy')}))
if __name__=='__main__':main()
