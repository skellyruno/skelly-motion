"""Shared cinematic effects and audio clock; all profiles share the same operations.
Band envelopes and estimated beats are acoustic evidence, not isolated stems.
"""
from collections import deque
from pathlib import Path
import math, subprocess
import cv2 as cv
import numpy as np

# Camera, apparition, glass, atmosphere, optical texture, editorial framing.
PROFILES={
    'liminal_echo':(.48,1.,.38,.82,.50,.45),
    'nocturnal_ritual':(.42,.55,.36,1.,.85,.48),
    'liquid_chrome':(.57,.35,1.,.45,.48,.60),
    'kinetic_underground':(1.,.48,.66,.35,.85,.78),
    'cinematic_surrealism':(.62,.80,.72,.76,.50,1.),
    'skelly_signature':(.72,.76,.65,.82,.65,.62),
    'all_fusion':(.92,.92,.92,.92,.92,.92),
}
NEW_MODES={'kinetic_underground','cinematic_surrealism','all_fusion'}
SCENE_INK={'liminal_echo':(.32,.78,.43),'nocturnal_ritual':(.18,.48,.92),'liquid_chrome':(.88,.83,.75),'kinetic_underground':(.32,.80,.72),'cinematic_surrealism':(.83,.29,.57),'skelly_signature':(.14,.90,.25),'all_fusion':(.35,.79,.58)}
CHANNELS=('beat','bass','mid','high','energy','change','phrase')
RATE_MIN=534


def clock(samples):
    from studio_cinematic_music import features,rhythm,RATE
    from studio_mv_music import cues
    y=np.asarray(samples,np.float32);n=round(len(y)*30/RATE)
    if not 1<=n<=18000:raise ValueError('Invalid shared music clock')
    controls=np.zeros((n,len(CHANNELS)),np.float32)
    if not np.isfinite(y).all():raise ValueError('Invalid shared music samples')
    if np.max(np.abs(y))<.001:return controls,{'status':'silent','beats':0,'attacks':0,'bpm':None,'confidence':0.}
    e,flux=features(y);r=rhythm(flux)
    def pulse(channel,tick,value,length):
        if 0<=tick<n:
            k=min(length,n-tick);controls[tick:tick+k,channel]=np.maximum(controls[tick:tick+k,channel],value*np.exp(-np.arange(k)/max(1,length/3)))
    for tick in r['beats']:pulse(0,tick,1.,8)
    # Existing multiband attack detector uses a 11025 Hz clock. Resample once,
    # with antialiasing before downsampling, and retain its measured timestamps.
    attacks=[]
    # The existing detector is bounded to 480 seconds. Overlap long windows
    # by one second and retain each attack once on the absolute soundtrack clock.
    step=RATE*479
    for start in range(0,len(y),step):
        piece=y[start:start+RATE*480]
        low=cv.GaussianBlur(piece.reshape(1,-1),(9,1),1.1).ravel()
        samples11=cv.resize(low.reshape(1,-1),(max(1,round(len(piece)*11025/RATE)),1),interpolation=cv.INTER_LINEAR).ravel()
        for cue in cues(samples11):
            if cue['time']>=479 and start+step<len(y):continue
            attacks.append(dict(cue,time=cue['time']+start/RATE))
    for cue in attacks:
        if cue['strength']>=.12:pulse({'bass':1,'mid':2,'high':3}[cue['band']],round(cue['time']*30),cue['strength'],{'bass':12,'mid':7,'high':4}[cue['band']])
    # Independent frequency-band onset envelopes retain simultaneous events
    # rather than assigning every attack to just one dominant band.
    band_counts={}
    for j,name,length in ((1,'bass',12),(2,'mid',7),(3,'high',4)):
        band=np.log1p(e[:,j]*200);rise=np.maximum(0,np.diff(band,prepend=band[:1]))
        threshold=max(.035,float(np.percentile(rise,93)))
        top=max(threshold+.01,float(np.percentile(rise,99)))
        hits=np.flatnonzero((rise[1:-1]>=rise[:-2])&(rise[1:-1]>rise[2:])&(rise[1:-1]>=threshold))+1
        ticks={}
        for k in hits:
            tick=round(int(k)*.3);value=float(np.clip(rise[k]/top,0,1))
            ticks[tick]=max(ticks.get(tick,0.),value)
        for tick,value in ticks.items():pulse(j,tick,value,length)
        band_counts[name]=len(ticks)
    energy=np.clip(e[:,0]/max(.015,float(np.percentile(e[:,0],90))),0,1)
    controls[:,4]=np.interp(np.arange(n)*100/30,np.arange(len(e)),energy)
    # Arrangement-scale energy rises, not inferred verse/chorus labels.
    for i in range(30,n-30,15):
        before=float(controls[i-30:i,4].mean());after=float(controls[i:i+30,4].mean())
        if after-before>.24:pulse(5,i,min(1.,(after-before)*2),24)
    return controls,{'status':'measured','beats':len(r['beats']),'attacks':len(attacks),'bpm':r['bpm'],'confidence':r['confidence'],'band_attacks':band_counts}


def decode(path,at,n,cancel):
    cancel()
    try:
        r=subprocess.run(['ffmpeg','-v','error','-nostdin','-ss',f'{at/30:.9f}','-i',str(path),'-t',f'{n/30:.9f}','-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True,timeout=30)
    except subprocess.TimeoutExpired:
        cancel();return None,{'status':'audio analysis timeout'}
    cancel()
    if r.returncode or len(r.stdout)%4 or not r.stdout:return None,{'status':'audio unavailable'}
    y=np.frombuffer(r.stdout,dtype='<f4')
    if not np.isfinite(y).all() or len(y)<RATE_MIN:return None,{'status':'incomplete or nonfinite audio'}
    return clock(y)


class MusicClock:
    """Export-local full soundtrack cache, falling back to bounded shot analysis."""
    def __init__(self):self.key=None;self.controls=None;self.evidence=None;self.stems=[];self.arc_key=None;self.arc_rows=[];self.arc_cues=[];self.stem_evidence={'status':'mixed audio only','roles':[]}
    def shot(self,path,at,n,boundaries,cancel,*,global_boundaries=(),impact_ticks=()):
        from studio_media_probe import stamp
        from studio_sequence_quality import probe
        path=Path(path);key=(str(path.resolve()),stamp(path))
        if key!=self.key:
            info=probe(path,'-show_format');duration=float(info.get('format',{}).get('duration',0) or 0)
            self.controls,self.evidence=decode(path,0,min(18000,math.ceil(duration*30)),cancel) if 0<duration<=600 else (None,{'status':'shot-local analysis'})
            self.key=key
        if self.controls is not None and len(self.controls)>=at+n-1:
            result=np.zeros((n,len(CHANNELS)),np.float32);part=self.controls[at:at+n];result[:len(part)]=part;evidence=dict(self.evidence,scope='full soundtrack')
        else:
            part,evidence=decode(path,at,n,cancel);result=np.zeros((n,len(CHANNELS)),np.float32)
            if part is not None:result[:min(n,len(part))]=part[:n]
            evidence=dict(evidence,scope='shot-local')
        # Include the tail of a phrase pulse that starts in the preceding shot.
        for f in sorted(set(boundaries)|{tick-at for tick in (*global_boundaries,*impact_ticks) if at-11<=tick<at+n}):
            lo=max(0,f);hi=min(n,f+12)
            if lo<hi:result[lo:hi,6]=np.maximum(result[lo:hi,6],np.exp(-np.arange(lo-f,hi-f)/4))
        from studio_stem_controls import overlay
        result=overlay(result,at,self.stems);evidence['stems']=self.stem_evidence
        if evidence['scope']=='full soundtrack':
            from studio_choreography import cue_events
            from studio_film_arc import chapters
            # Cache once per export-local soundtrack, aligned stem arrays and
            # exact phrase/impact clock; shot-local history never enters it.
            arc_key=(key,tuple((role,start,id(env)) for role,start,env in self.stems),tuple(global_boundaries),tuple(impact_ticks))
            if arc_key!=self.arc_key:
                global_controls=overlay(self.controls,0,self.stems)
                for tick in set(global_boundaries)|set(impact_ticks):
                    if 0<=tick<len(global_controls):
                        k=min(12,len(global_controls)-tick);global_controls[tick:tick+k,6]=np.maximum(global_controls[tick:tick+k,6],np.exp(-np.arange(k)/4))
                self.arc_cues=cue_events(global_controls,priority=impact_ticks)
                self.arc_rows=chapters(global_controls);self.arc_key=arc_key
            evidence['choreography_cues']=[[tick-at,j] for j,tick in enumerate(self.arc_cues) if at<=tick<at+n]
            evidence['film_arc']={'at':at,'chapters':[r for r in self.arc_rows if r['start']<at+n and r['end']>at]}
        cancel()
        if stamp(path)!=key[1]:raise ValueError('Music clock source changed')
        return result,evidence


def emblem_ink(palette):
    """Never derive emblem ink from an atmospheric accent palette."""
    return np.array((.94,.94,.94) if palette=='white' else (.10,.98,.27),np.float32)


class SharedEffects:
    def __init__(self,mode,w,h,seed):
        self.profile=np.array(PROFILES[mode],np.float32);self.mode=mode;self.w=w;self.h=h
        self.history=deque(maxlen=13);self.counts={k:0 for k in ('camera','apparition','glass','atmosphere','optical','editorial')}
        self.rng=np.random.default_rng(seed);self.fusion_mix=self.profile.copy();self.fusion_leaders={k:0 for k in PROFILES if k!='all_fusion'}
        self.xx,self.yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        self.x=self.xx/w;self.y=self.yy/h
        from studio_choreography import Choreography
        self.choreography=Choreography(mode,w,h)
        from studio_scene_staging import Stage
        self.stage=Stage(mode,w,h);self.subject_expected=False;self.subject_gain=1.;self.unqualified_subject_frames=0
    def apply(self,out,a,depth,controls,i,strength,budget,palette,*,cut=False):
        if cut:self.history.clear()
        w,h=self.w,self.h;beat,bass,mid,high,energy,change,phrase=map(float,controls)
        # One common budget. Different profiles prioritize different effects,
        # but no profile disables any operation. Attacks are smooth decay pulses.
        p=self.profile
        if self.mode=='all_fusion':
            # Arrangement and attack evidence mixes artistic priorities rather
            # than hard-cutting styles or enabling every effect at maximum.
            keys=('liminal_echo','nocturnal_ritual','liquid_chrome','kinetic_underground','cinematic_surrealism','skelly_signature')
            weights=np.array([.22+mid+phrase,.22+(1-energy),.22+bass+high,.22+beat+bass,.22+change+phrase,.65+energy*.4],np.float32)
            weights/=weights.sum();target=.35*self.profile+.65*(weights@np.array([PROFILES[k] for k in keys],np.float32))
            self.fusion_mix=.85*self.fusion_mix+.15*target;p=self.fusion_mix
            self.fusion_leaders[keys[int(np.argmax(weights))]]+=1
        # Scene ink follows the direction; the owner-selected palette remains
        # an influence, while the emblem has its own independent color rule.
        palette=.78*np.array(SCENE_INK[self.mode],np.float32)+.22*np.asarray(palette,np.float32)
        if self.subject_expected:
            good=.003<float((a>.5).mean())<.68
            if not good:
                self.subject_gain=0.;self.history.clear();self.choreography.history.clear();self.unqualified_subject_frames+=1
            else:self.subject_gain=min(1.,self.subject_gain+.18)
        level=float(strength)*float(budget)
        drive=np.array([max(beat,bass),max(mid,phrase,change),max(bass,high),max(energy*.30,change),max(high,beat*.35),max(phrase,change,beat*.40)],np.float32)*p*level
        drive/=max(1.,float(drive.sum())/2.6)
        camera,echo,glass,fog,optical,layout=map(float,drive)
        # Keep camera/editorial motion available, but do not treat a failed
        # person mask as permission to refract or illuminate the performer.
        echo*=self.subject_gain;glass*=self.subject_gain;fog*=self.subject_gain
        alpha=a[...,None];good=bool(np.any(a>.5)) and (not self.subject_expected or self.subject_gain>=.35);t=i/30
        if good and len(self.history)>=12 and echo>.06:
            picture,old=self.history[-12];m=np.array([[1,0,-.13*w],[0,1,0]],np.float32)
            old=cv.resize(old,(w,h),interpolation=cv.INTER_LINEAR).astype(np.float32)/255
            moved=cv.warpAffine(old,m,(w,h))
            ghost=cv.warpAffine(cv.resize(picture,(w,h),interpolation=cv.INTER_LINEAR).astype(np.float32)/255,m,(w,h),borderMode=cv.BORDER_REFLECT_101)
            # Preserve recorded texture in the double instead of painting a
            # flat colored matte. Horror can emphasize it, others stay lighter.
            ghost=np.clip(np.power(ghost,.76)*.76+palette*.24,0,1)
            out=out+(ghost-out)*(moved[...,None]*(1-alpha)*echo*(.74 if self.mode=='liminal_echo' else .50));self.counts['apparition']+=1
        if good and layout>.12:
            mirrored=cv.flip(a,1)*(1-a)*layout*.42
            out=out+(cv.flip(out,1)-out)*mirrored[...,None]
        if good:
            sw=min(w,320);sh=max(1,round(h*sw/w))
            self.history.append((np.uint8(np.clip(cv.resize(out,(sw,sh),interpolation=cv.INTER_AREA)*255,0,255)),np.uint8(np.clip(cv.resize(a,(sw,sh),interpolation=cv.INTER_AREA)*255,0,255))))
        else:self.history.clear()
        if glass>.06:
            dx=np.sin(self.y*18+t*2.2)*w*.028*glass
            dy=np.sin(self.x*12-t*1.5)*h*.009*glass
            refract=cv.remap(out,self.xx+dx,self.yy+dy,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            out=out+(refract-out)*(1-alpha*.90)*glass*.62;self.counts['glass']+=1
        if fog>.04:
            cloud=np.exp(-((self.y-.68)/.28)**2)*(.5+.5*np.sin(self.x*8+self.y*5-t*.8))
            far=np.clip(1-depth,0,1) if depth is not None else 1.
            haze=cloud*(1-a)*far*fog*.22
            out=out+(palette*.44-out)*haze[...,None];self.counts['atmosphere']+=1
        if optical>.035:
            grain=self.rng.normal(0,.024,(max(2,h//4),max(2,w//4))).astype(np.float32)
            out=out+cv.resize(grain,(w,h))[...,None]*optical
            out+=self.subject_gain*palette*(1-alpha*.8)*np.exp(-((self.x-.12)/.16)**2)[...,None]*optical*.055
            self.counts['optical']+=1
        # Unified camera/optical layout. Warp matte and depth on the same clock.
        z=1+.12*camera+.035*layout
        if camera>.035 or layout>.035:
            m=np.array([[z,0,-(z-1)*w/2],[0,z,-(z-1)*h/2]],np.float32)
            out=cv.warpAffine(out,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            a=cv.warpAffine(a,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
            if depth is not None:depth=cv.warpAffine(depth,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            self.counts['camera']+=int(camera>.035)
            if layout>.035:
                # Inherited dark editorial canvas/optical frame, never white paper.
                edge=max(1,round(h*.055*layout));out[:edge]*=1-.72*layout;out[-edge:]*=1-.72*layout
                self.counts['editorial']+=1
        out,a,depth=self.choreography.apply(out,a,depth,controls,i,strength,budget*self.subject_gain,palette,cut)
        ordinal=self.choreography.cues.get(self.choreography.start) if self.choreography.cues is not None else None
        self.stage.subject_expected=self.subject_expected
        return self.stage.apply(out,a,depth,controls,i,strength,budget,palette,ordinal=ordinal,cut=cut)
