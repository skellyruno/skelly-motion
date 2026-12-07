"""Sparse, clock-exact keyword typography. No transcript inference."""
import re
from collections import Counter

PRIORITY={'skelly','mask','skeleton','skull','ghost','nightmare','dark','death','blood','shadow','afterdark'}
STOP=set('about after again always because before being could every gonna gotta just like maybe never people really something sometimes still their them there these thing things those through wanna were what when where which while would your yours yeah know right think gonna getting going'.split())


def choose(rows,frames,*,eligible=lambda event:True,salience=lambda event:0.):
    """Keep explicit motifs and rare substantial words; no generic karaoke stream."""
    parsed=[(r,re.sub(r'[^\w]', '',r['text'].casefold())) for r in rows]
    freq=Counter(t for _,t in parsed)
    candidates=[]
    for r,t in parsed:
        if not t or len(t)>18 or not t.isalpha():continue
        explicit=t in PRIORITY or r.get('emphasis') is True
        if t in STOP and not explicit:continue
        if not explicit and (len(t)<6 or freq[t]>1):continue
        if r['start']>=frames-3:continue
        event=dict(start=r['start'],end=min(frames,max(r['end'],r['start']+18),r['start']+30),text=t.upper(),priority=explicit)
        if eligible(event):candidates.append((0 if explicit else 1,-float(salience(event)), -len(t),r['start'],r,t))
    selected=[];cap=min(30,max(1,(frames+89)//90))
    for _,_,_,at,r,t in sorted(candidates,key=lambda x:x[:4]):
        if len(selected)>=cap:break
        if any(abs(at-x['start'])<45 for x in selected):continue
        selected.append(dict(start=at,end=min(frames,max(r['end'],at+18),at+30),text=t.upper(),priority=(t in PRIORITY or r.get('emphasis') is True)))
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
