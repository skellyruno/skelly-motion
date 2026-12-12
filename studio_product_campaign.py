"""Opt-in capture-driven product camera. UI pixels are never synthesized.
A capture manifest supplies real parameter states; camera and lighting are editorial.
"""
from bisect import bisect_right
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

MAX_CAPTURE_BYTES = 24 * 1024 * 1024
MAX_CAPTURE_PIXELS = 12_000_000


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'invalid {name}')
    return float(value)


def within(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('capture path must be relative')
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('capture path escapes asset directory or is missing')
    return path


def load_capture(path, digest=None):
    if path.stat().st_size > MAX_CAPTURE_BYTES:
        raise ValueError('capture exceeds byte budget')
    data = path.read_bytes()
    if len(data) > MAX_CAPTURE_BYTES or (digest is not None and sha256(data).hexdigest() != digest):
        raise ValueError('capture byte budget or digest mismatch')
    with Image.open(BytesIO(data)) as im:
        if im.width * im.height > MAX_CAPTURE_PIXELS or getattr(im, 'n_frames', 1) != 1:
            raise ValueError('capture must be a bounded still image')
        return ImageOps.exif_transpose(im).convert('RGBA')


class CaptureTrack:
    """Timestamped immutable capture references, nearest previous genuine state."""
    def __init__(self, asset, manifest, duration, check_cancel=lambda:None):
        asset = Path(asset)
        self.base = load_capture(asset)
        self.root = asset.parent.resolve()
        self.entries = []
        self.times = []
        self.cache = OrderedDict()
        if manifest is None:
            return
        path = within(self.root, manifest)
        if path.stat().st_size > 512_000:
            raise ValueError('capture manifest too large')
        doc = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(doc, dict) or doc.get('version') != 1 or not isinstance(doc.get('captures'), list):
            raise ValueError('invalid capture manifest')
        entries = doc['captures']
        if not 1 <= len(entries) <= 1000:
            raise ValueError('invalid capture count')
        for item in entries:
            check_cancel()
            if not isinstance(item, dict):
                raise ValueError('invalid capture record')
            t = finite(item.get('time'), 'capture time')
            digest = item.get('sha256')
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('invalid capture digest')
            if not 0 <= t < duration or (self.times and t <= self.times[-1]):
                raise ValueError('capture times must be strictly increasing within shot')
            if 'parameter_id' in item or 'value' in item:
                pid = item.get('parameter_id')
                if not isinstance(pid, str) or not pid.strip() or len(pid) > 256 or not 0 <= finite(item.get('value'), 'parameter value') <= 1:
                    raise ValueError('invalid parameter record')
            candidate = within(self.root, item.get('file'))
            # Verify every input before rendering; do not admit stale/mismatched states.
            im = load_capture(candidate, digest)
            if im.size != self.base.size:
                raise ValueError('capture dimensions differ from base')
            self.times.append(t)
            self.entries.append((candidate, digest))
        if self.times[0] != 0:
            raise ValueError('capture track must start at zero')

    def at(self, t):
        if not self.times:
            return self.base
        idx = max(0, bisect_right(self.times, t) - 1)
        # Verify on cache miss, retain at most two decoded states.
        if idx not in self.cache:
            path, digest = self.entries[idx]
            im = load_capture(path, digest)
            if im.size != self.base.size:
                raise ValueError('capture dimensions changed')
            self.cache[idx] = im
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(idx)
        return self.cache[idx]


def ease(t):
    t = max(0., min(1., t))
    return t*t*t*(10+t*(-15+6*t))


def beat_energy(beats, t):
    i = bisect_right(beats, t) - 1
    if i < 0:
        return 0.
    dt = t - beats[i]
    return math.exp(-dt / .105) if dt < .45 else 0.


def geometry(w, h, aspect, t, focus, accent):
    """Perspective front and back surfaces of a shallow slab in camera space."""
    u = ease(t)
    s = min(w*.79/aspect, h*.63)*(1+.40*(1-u)+.025*accent*(1-u))
    yaw, pitch, roll = -.42*(1-u), .16*(1-u), .045*(1-u)
    depth = .055
    d = 4*max(1., aspect)
    f = s*d
    cx = w*.5+(.5-focus[0])*s*aspect*.40*(1-u)
    cy = h*.42+(.5-focus[1])*s*.32*(1-u)
    quads = []
    for z in [0., depth]:
        out = []
        for x,y in [(-aspect/2,-.5),(aspect/2,-.5),(aspect/2,.5),(-aspect/2,.5)]:
            X,Z=x*math.cos(yaw)+z*math.sin(yaw),-x*math.sin(yaw)+z*math.cos(yaw)
            Y,Z=y*math.cos(pitch)-Z*math.sin(pitch),y*math.sin(pitch)+Z*math.cos(pitch)
            X,Y=X*math.cos(roll)-Y*math.sin(roll),X*math.sin(roll)+Y*math.cos(roll)
            out.append((cx+f*X/(d+Z),cy+f*Y/(d+Z)))
        quads.append(np.asarray(out))
    return quads


def perspective(image, size, quad):
    w,h=image.size; rows=[]; target=[]
    for (x,y),(u,v) in zip(quad,[(0,0),(w,0),(w,h),(0,h)]):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        target.extend([u,v])
    coeff=np.linalg.solve(np.asarray(rows),np.asarray(target))
    return image.transform(size,Image.Transform.PERSPECTIVE,coeff,Image.Resampling.BICUBIC,fillcolor=(0,0,0,0))


def safe_text(value):
    if not isinstance(value, str) or len(value) > 160 or any(ord(c) < 32 for c in value):
        raise ValueError('invalid product title or tagline')
    return value.strip()


class CampaignStage:
    def __init__(self, asset, w, h, scene, font, check_cancel=lambda:None):
        if not 64 <= w <= 3840 or not 64 <= h <= 3840 or w*h > 3840*2160:
            raise ValueError('unsupported campaign size')
        self.w,self.h,self.font=w,h,font
        self.duration=finite(scene['end']-scene['start'], 'duration')
        if not 0 < self.duration <= 60:
            raise ValueError('campaign duration must be within 60 seconds')
        self.track=CaptureTrack(asset,scene.get('product_capture_manifest'),self.duration,check_cancel)
        self.title=safe_text(scene.get('product_title',''))
        self.tagline=safe_text(scene.get('product_tagline',''))
        self.focus=scene.get('focus_point',[.5,.5])
        if not isinstance(self.focus,(list,tuple)) or len(self.focus)!=2:
            raise ValueError('invalid focus')
        self.focus=tuple(max(0.,min(1.,finite(v,'focus'))) for v in self.focus)
        beats=scene.get('product_beats',[])
        if not isinstance(beats,list) or len(beats)>1000:
            raise ValueError('invalid beats')
        self.beats=[finite(b,'beat') for b in beats]
        if any(not 0<=b<self.duration for b in self.beats) or any(a>=b for a,b in zip(self.beats,self.beats[1:])):
            raise ValueError('beats must be strictly increasing within shot')
        y,x=np.ogrid[:h,:w]; light=np.exp(-((x/w-.68)**2*8+(y/h-.31)**2*6))
        base=np.zeros((h,w,3),np.float32);base[:]=[7,10,10];base+=light[:,:,None]*[13,27,19]
        self.background=Image.fromarray(np.uint8(base)).convert('RGBA')

    def text(self, draw, value, y, size, fill):
        if not value:
            return
        for pts in range(max(8,size),7,-1):
            font=self.font(pts,True)
            box=draw.textbbox((0,0),value,font=font)
            if box[2]-box[0]<=self.w*.86 and box[3]-box[1]<=self.h*.065:
                draw.text(((self.w-box[2]+box[0])/2-box[0],y-box[1]),value,font=font,fill=fill)
                return
        # Fail rather than silently crop or substitute an unapproved claim.
        raise ValueError('product typography exceeds safe area')

    def render(self,t):
        t=max(0.,min(self.duration,finite(t,'render time')))
        w,h=self.w,self.h; u=min(1.,t/(self.duration*.74));accent=beat_energy(self.beats,t)
        capture=self.track.at(t)
        front,back=geometry(w,h,capture.width/capture.height,u,self.focus,accent)
        face=perspective(capture,(w,h),front)
        alpha=face.getchannel('A'); bg=self.background.copy()
        if accent:
            tint=Image.new('RGBA',(w,h),(30,75,49,round(13*accent)))
            bg.alpha_composite(tint)
        shadow=Image.new('RGBA',(w,h),(0,0,0,0));shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(max(2,h*.025))).point(lambda v:v*0.68))
        bg.alpha_composite(shadow,(0,round(h*.022)))
        # Only opaque rectangular captures are physical faceplates. Preserve cutout alpha otherwise.
        if capture.getchannel('A').getextrema()==(255,255):
            d=ImageDraw.Draw(bg)
            for i,color in enumerate([(43,50,46,255),(25,30,27,255),(15,20,18,255),(52,60,55,255)]):
                j=(i+1)%4
                d.polygon([tuple(front[i]),tuple(front[j]),tuple(back[j]),tuple(back[i])],fill=color)
        bg.alpha_composite(face)
        # Separate protected end-card lane. No invented feature names or claims.
        if self.title or self.tagline:
            reveal=ease((t/self.duration-.58)/.20)
            if reveal:
                band=Image.new('RGBA',(w,h),(0,0,0,0)); d=ImageDraw.Draw(band)
                end_quad,_=geometry(w,h,capture.width/capture.height,1.,self.focus,0.)
                title_y=max(.67,min(.80,float(end_quad[:,1].max())/h+.065))
                self.text(d,self.title,round(h*title_y),round(h*.058),(232,242,235,round(255*reveal)))
                self.text(d,self.tagline,round(h*(title_y+.085)),round(h*.032),(125,193,153,round(255*reveal)))
                bg.alpha_composite(band)
        return bg.convert('RGB')
