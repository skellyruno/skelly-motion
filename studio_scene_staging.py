"""Shared source-derived stage grammar, not generated scenery or metric 3D.
The seven looks use the same compositor and differ in framing, light and texture.
No arbitrary asset synthesis; the full performer picture remains the primary panel.
"""
import cv2 as cv
import numpy as np

# scale, horizontal anchor, vertical anchor, scene light BGR, surround level
STAGES={
    'liminal_echo':(1.,.50,.50,(.25,.69,.20),.74),
    'nocturnal_ritual':(.82,.50,.50,(.12,.43,.86),.80),
    'liquid_chrome':(.98,.50,.50,(.90,.75,.58),.67),
    'kinetic_underground':(.80,.78,.50,(.22,.80,.76),.88),
    'cinematic_surrealism':(.70,.50,.50,(.74,.30,.53),.92),
    'skelly_signature':(.97,.50,.53,(.17,.82,.24),.78),
}
KEYS=tuple(STAGES)
# Different tonal identities for the main image as well as its surround.
# Gamma, contrast, saturation and BGR lift; all are blended by strength.
LOOKS=np.array([
    [.78,1.04,.65,.94,1.19,.79],
    [.76,1.02,.86,.76,1.03,1.30],
    [.70,1.10,.18,1.20,1.07,.96],
    [.70,1.20,.95,1.12,1.04,.93],
    [.78,1.03,.69,1.20,.86,1.15],
    [.74,1.08,.82,.94,1.16,.92],
],np.float32)


class Stage:
    def __init__(self,mode,w,h):
        self.mode=mode;self.w=w;self.h=h;self.counts={k:0 for k in KEYS}
        self.sw=min(w,480);self.sh=max(2,round(h*self.sw/w));self.x,self.y=np.meshgrid(np.linspace(0,1,self.sw,dtype=np.float32),np.linspace(0,1,self.sh,dtype=np.float32))
        self.pose=None;self.weights=None;self.visibility_lifts=0;self.amount=None;self.scale_sum=0.;self.frames=0
        from studio_spatial_environment import Environment
        self.environment=Environment(w,h);self.story=[];self.story_at=0;self.roles={};self.environment_frames=0;self.light_limited_frames=0;self.subject_expected=False;self.matte_gain=1.

    def apply(self,frame,matte,depth,controls,i,strength,budget,palette,*,ordinal=None,cut=False):
        beat,bass,mid,high,energy,change,phrase=map(float,controls)
        # Sustained direction-specific grammar; music changes the magnitude
        # and transitions, not whether a creative identity exists at all.
        amount=float(np.clip(strength*(.65+.35*budget),0,1))
        self.amount=amount if self.amount is None or cut else .88*self.amount+.12*amount
        amount=self.amount
        from studio_film_arc import at_tick
        chapter,arc=at_tick(self.story,self.story_at+i)
        if chapter is not None:self.roles[chapter['role']]=self.roles.get(chapter['role'],0)+1
        if amount<.025:return frame,matte,depth
        if self.mode=='all_fusion':
            scores=np.array([mid+phrase,1-energy+change,bass+high,beat+bass,change+phrase,.65+.40*energy],np.float32)
            # Fusion always contains a secondary influence rather than
            # becoming a duplicate of the leading standalone direction.
            mix=(scores+.15)/(scores+.15).sum()
            leader=int(np.argmax(scores)) if ordinal is None else ordinal%6
            goal=np.eye(6,dtype=np.float32)[leader]*.72+mix*.28
            self.weights=goal if self.weights is None or cut else .94*self.weights+.06*goal
            weights=self.weights
        else:
            weights=np.eye(6,dtype=np.float32)[KEYS.index(self.mode)]
        # Interpolate the geometry as well as colors, rather than switching
        # the entire canvas on individual beat pulses.
        props=np.asarray([[s,x,y,*c,b] for s,x,y,c,b in STAGES.values()],np.float32)
        target=weights@props;target[0]+=min(.055,bass*.055)
        if chapter is not None:
            # A gradual chapter-level reveal, not a new hard crop on every beat.
            target[0]-=.075*arc;target[1]=.5+(target[1]-.5)*(.65+.35*arc)
        if self.pose is None or cut:self.pose=target.copy()
        else:self.pose=.88*self.pose+.12*target
        scale,xpos,ypos,blue,green,red,opacity=map(float,self.pose)
        tint=np.array([blue,green,red],np.float32);t=i/30
        h,w=self.h,self.w
        # Scene light derived from actual source luminance and structure.
        # Lift only existing recorded detail, never paint replacement faces.
        source=np.clip(frame,0,1);lum=cv.transform(source,np.array([[.0722,.7152,.2126]],np.float32))
        valid=matte is not None and matte.shape==(h,w) and .003<float((matte>.5).mean())<.68
        a=np.clip(matte,0,1) if valid else np.zeros((h,w),np.float32)
        # Missing evidence is not a background mask. Do not paint over an
        # untracked performer; recover spatial lighting over several frames.
        if self.subject_expected:
            self.matte_gain=min(1.,self.matte_gain+.18) if valid else 0.
        protection=self.matte_gain if self.subject_expected else 1.
        if valid and float(np.mean(lum[a>.5]))<.20:
            lift=np.power(source,.74);source=source+(lift-source)*a[...,None]*amount*.86;self.visibility_lifts+=1
        gamma,contrast,sat,*gain=weights@LOOKS
        graded=np.power(source,gamma)
        luma=cv.transform(graded,np.array([[.0722,.7152,.2126]],np.float32))
        graded=(luma[...,None]+(graded-luma[...,None])*sat)*np.array(gain,np.float32)
        graded=np.clip(graded+(graded-.22)*(contrast-1),0,1)
        # A smaller treatment on confirmed skin/clothing preserves source detail.
        source=source+(graded-source)*((.88-.32*a)*amount)[...,None]
        # An optical surround is constructed from the recorded image, not a
        # stock backdrop. Reuse source pixels in mirrored/reflected panels.
        small=cv.resize(source,(max(2,w//8),max(2,h//8)),interpolation=cv.INTER_AREA)
        blur=cv.resize(cv.GaussianBlur(small,(0,0),1.5),(self.sw,self.sh),interpolation=cv.INTER_LINEAR)
        gray=cv.transform(blur,np.array([[.0722,.7152,.2126]],np.float32))
        # Surround optics have no native-resolution detail requirement; keep
        # the primary picture, alpha and depth at delivery resolution.
        optical=cv.resize(source,(self.sw,self.sh),interpolation=cv.INTER_AREA)
        mirror=cv.flip(optical,1);env=np.zeros_like(optical)
        for j,m in enumerate(KEYS):
            weight=float(weights[j]);self.counts[m]+=int(weight>.20)
            if weight<.001:continue
            if j==0:
                # Liminal tunnel: desaturated walls with displaced reflected texture.
                field=np.exp(-((self.x-.50)/.30)**2-((self.y-.44)/.62)**2)
                layer=mirror*.36+gray[...,None]*np.array([.28,.78,.19],np.float32)*.45+tint*field[...,None]*.15
            elif j==1:
                # Nocturnal film gate and warm, broad motivated light.
                field=np.exp(-((self.x-.68+.20*self.y)/.24)**2-((self.y-.38)/.67)**2)
                layer=blur*.24+np.array([.07,.23,.52],np.float32)*field[...,None]*.45
            elif j==2:
                # Chrome: reflected source luminance under a silver highlight band.
                stripe=(.5+.5*np.sin(14*self.x+7*self.y+.7*t+gray*5))**4
                layer=mirror*.27+gray[...,None]*.36+np.array([.80,.73,.62],np.float32)*stripe[...,None]*(.17+.20*bass)
            elif j==3:
                # Kinetic diagonals and offset full-image panel; no strobe.
                stripe=np.clip(1-np.abs(self.x+.34*self.y-.35-.14*beat)*12,0,1)
                layer=mirror*.33+tint*stripe[...,None]*(.21+.18*bass)
            elif j==4:
                # A surreal triptych, using mirrored real scene content on the sides.
                edge=np.clip((np.abs(self.x-.5)-.25)*8,0,1)
                layer=blur*.30+mirror*edge[...,None]*.48+np.array([.46,.10,.26],np.float32)*edge[...,None]*.22
            else:
                # Signature stage: saturated green backlight plus a quiet violet accent.
                beam=np.exp(-((self.x-.48-(self.y-.5)*.16)/.24)**2-((self.y-.48)/.75)**2)
                rim=np.exp(-((self.x-.12)/.16)**2)
                layer=blur*.24+np.array([.05,.68,.12],np.float32)*beam[...,None]*.43+np.array([.47,.06,.28],np.float32)*rim[...,None]*.12
            env+=layer*weight
        env=cv.resize(env,(w,h),interpolation=cv.INTER_LINEAR)
        spatial=None;opacity_map=None
        if chapter is not None:
            tick=self.story_at+i;phase=tick/210.
            u=min(1.,(tick-chapter['start'])/24.);u=u*u*(3-2*u)
            motif=(1-u)*chapter.get('previous_motif',chapter['motif'])+u*chapter['motif']
            spatial,opacity_map=self.environment.render(source,weights,tint,phase,motif,arc*amount,bass)
            env=env+(spatial-env)*opacity_map[...,None]
            self.environment_frames+=1
        # Preserve the complete source picture inside the primary composition.
        # One affine mapping for RGB/matte/depth. The optical surround is a
        # constructed far plane, not additional measured scene depth.
        z=1-(1-scale)*amount;z=float(np.clip(z,.70,1.));self.scale_sum+=z;self.frames+=1
        # Full-bleed looks use the same optical surround as spatial light in
        # the primary picture. Retain source texture and avoid painting over
        # the foreground even when the model is missing (weaker full-frame mix).
        bleed=float(weights[0]+weights[2]+weights[5])
        # Spend one optical budget on the primary image. Shape the light
        # using its actual luminance; avoid repeated diffuse washes that
        # raise the shadow floor and hide texture. Surround remains expressive.
        from studio_optical_budget import illuminate
        if bleed>.01 or spatial is not None:
            broad=np.full((h,w),amount*bleed*(.40 if valid else .18),np.float32)
            direct=opacity_map*.70 if spatial is not None and valid else np.zeros_like(broad)
            total=broad+direct
            optical=env if spatial is None else (env*broad[...,None]+spatial*direct[...,None])/np.maximum(total[...,None],1e-6)
            light=(1-a)*total*protection
            if depth is not None:light*=.55+.45*np.clip(1-depth,0,1)
            source,limited=illuminate(source,optical,light)
            self.light_limited_frames+=int(limited)
        nw=max(2,min(w,round(w*z)));nh=max(2,min(h,round(h*z)))
        left=round((w-nw)*xpos);top=round((h-nh)*ypos)
        surround=np.clip(source*(1-opacity*amount)+env*opacity*amount,0,1)
        primary=cv.resize(source,(nw,nh),interpolation=cv.INTER_AREA)
        # Soft panel edge so the staging does not read as a pasted rectangle.
        # Protect the confirmed matte all the way to the source boundary.
        # Separable edge ramps avoid two full-sized coordinate grids.
        xx=np.arange(nw,dtype=np.float32);yy=np.arange(nh,dtype=np.float32)
        border=np.minimum(np.minimum(xx,nw-1-xx)[None,:],np.minimum(yy,nh-1-yy)[:,None])
        feather=np.clip(border/max(1.,h*.013),0,1)
        resized_a=cv.resize(a,(nw,nh),interpolation=cv.INTER_AREA)
        feather=np.maximum(feather,resized_a)
        crop=surround[top:top+nh,left:left+nw];surround[top:top+nh,left:left+nw]=crop+(primary-crop)*feather[...,None]
        out_a=np.zeros_like(a);out_a[top:top+nh,left:left+nw]=resized_a
        out_d=None
        if depth is not None:
            far=float(np.percentile(depth[a<.1],25)) if np.any(a<.1) else float(depth.min())
            out_d=np.full((h,w),far,np.float32);out_d[top:top+nh,left:left+nw]=cv.resize(depth,(nw,nh),interpolation=cv.INTER_LINEAR)
        return surround,out_a,out_d
