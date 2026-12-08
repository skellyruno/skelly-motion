"""Sparse, clock-exact keyword typography. No transcript inference."""
import re
from collections import Counter

PRIORITY={'skelly','mask','skeleton','skull','ghost','nightmare','dark','death','blood','shadow','afterdark'}
STOP=set('about after again always because before being could every gonna gotta just like maybe never people really something sometimes still their them there these thing things those through wanna were what when where which while would your yours yeah know right think gonna getting going'.split())


# Common words may connect a hook, but cannot establish one alone.
FILLER=STOP|set('a an the i im ive id you youre your we were our they their he she it its is am are was be been me my mine us him her and or but if in on at of to for from by with as so do did does had have has can not no all oh uh um aye ay hey yes yo lol one two'.split())


def choose(rows,frames,*,eligible=lambda event:True,salience=lambda event:0.):
    """Select explicit motifs, recurring hooks and sparse salient unique words.

    Repeated phrases land on their final word's actual onset. Do not infer
    missing words or splice over recognition gaps. Count separated occurrences,
    not stutters, and reserve room for other motifs in a long song.
    """
    parsed=[(r,re.sub(r'[^\w]', '',r['text'].casefold())) for r in rows]
    def meaningful(t):return 4<=len(t)<=18 and t.isalpha() and t not in FILLER
    occurrences={}
    for i,(r,t) in enumerate(parsed):
        if meaningful(t):occurrences.setdefault((t,),[]).append(i)
        for n in (2,3,4):
            part=parsed[max(0,i-n+1):i+1]
            if len(part)!=n:continue
            tokens=tuple(x[1] for x in part)
            if not all(x and x.isalpha() for x in tokens) or not meaningful(tokens[-1]):continue
            if len(' '.join(tokens))>26 or part[-1][0]['end']-part[0][0]['start']>75:continue
            if any(y[0].get('phrase_break') or y[0]['start']-x[0]['end']>8 for x,y in zip(part,part[1:])):continue
            occurrences.setdefault(tokens,[]).append(i)
    recurring={}
    for key,indices in occurrences.items():
        distinct=[]
        for i in indices:
            tick=parsed[i][0]['start']
            if not distinct or tick-parsed[distinct[-1]][0]['start']>=45:distinct.append(i)
        if len(distinct)>=2:recurring[key]=len(distinct)
    candidates=[]
    def add(r,text,explicit,repeat=0,phrase=False):
        at=r['start'];end=min(frames,max(r['end'],at+18),at+30)
        if at>=frames-3:return
        event=dict(start=at,end=end,text=text.upper(),priority=bool(explicit or repeat))
        if repeat:event.update(motif=text.casefold(),occurrences=repeat,kind='phrase' if phrase else 'repeated_word')
        if not eligible(event):return
        rank=0 if explicit else 1 if repeat else 2
        candidates.append((rank,-int(phrase),-repeat,-float(salience(event)),-len(text),at,event))
    for r,t in parsed:
        if not t or len(t)>18 or not t.isalpha():continue
        explicit=t in PRIORITY or r.get('emphasis') is True
        repeat=recurring.get((t,),0)
        if explicit or repeat or (meaningful(t) and len(t)>=6):add(r,t,explicit,repeat)
    for key,count in recurring.items():
        if len(key)<2:continue
        for i in occurrences[key]:add(parsed[i][0],' '.join(key),False,count,True)
    selected=[];cap=min(30,max(1,(frames+89)//90));counts=Counter()
    # At most half the total budget goes to one repeated motif (minimum two).
    # Explicit author/brand cues retain their highest priority.
    for *_,event in sorted(candidates,key=lambda x:x[:-1]):
        if len(selected)>=cap:break
        at=event['start'];motif=event.get('motif')
        if any(abs(at-x['start'])<45 for x in selected):continue
        if motif and counts[motif]>=max(2,(cap+1)//2):continue
        selected.append(event)
        if motif:counts[motif]+=1
    return sorted(selected,key=lambda x:x['start'])


def events(rows,frames,width,height,directions=()):
    from studio_cinematic_captions import timestamp
    output=[]
    for r in choose(rows,frames):
        mode=next((x['mode'] for x in directions if x.get('kind')=='editorial' and x['at']<=r['start']<x['at']+x['length']),'skelly_signature')
        # Start on the spoken word, not on an estimated preceding beat.
        length=(r['end']-r['start'])*1000//30;enter=min(200,length//3);leave=min(180,length//3)
        size=max(8,round(min(height*.17,width*.68/(max(4,len(r['text']))*.85))))
        x,y=round(width*.5),round(height*.30)
        rotation=0;initial=126
        if mode=='liminal_echo':y=round(height*.23);initial=145;rotation=-4
        elif mode=='nocturnal_ritual':y=round(height*.70);initial=106
        elif mode=='liquid_chrome':y=round(height*.22);initial=138;rotation=3
        elif mode=='kinetic_underground':x=round(width*.5);y=round(height*.73);initial=150;rotation=-5
        elif mode=='cinematic_surrealism':y=round(height*.25);initial=86;rotation=3
        elif mode=='all_fusion':y=round(height*(.25 if r['start']//45%2 else .72));initial=142
        # All text is normalized letters; no author-controlled ASS tags.
        color='&H42FA55&' if r['priority'] else '&HFFFFFF&'
        tag=(r'{\an5'+f'\\pos({x},{y})'+f'\\fs{size}'+r'\b1\bord2\shad1'+f'\\c{color}'+f'\\fscx{initial}\\fscy{initial}\\frz{rotation}'+f'\\t(0,{enter},\\fscx100\\fscy100\\frz0)'+f'\\fad(0,{leave})'+'}')
        output.append(f"Dialogue: 1,{timestamp(r['start'])},{timestamp(r['end'])},Default,,0,0,0,,{tag}{r['text']}")
    return output
