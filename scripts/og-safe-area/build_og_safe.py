# OG-SAFE-AREA-1 (Dec 15 2026): deterministic safe-area reframe of the live social card.
# Inputs (box-local, not in the repo): live-og.png = icons/rathorai-og-canon34-1200x630.png (sha256 dc07aa68...),
# and the Canon v3.4 Master A10 (canon-v3.4-release/rathor-ai-hero-3d-v3.4-MASTER-4x-3456x4608.png), resized (Lanczos) + 48 px edge blend.
# No art is redrawn or generated: the wordmark/tagline/footer pixels are lifted from the live card (background-subtracted,
# uniformly scaled), the backdrop is the live card's own purple glow refitted, and the gold border colours are sampled from it.
# Layout: figure x 507-912 (inside the centre 630x630 square), text x 148-493 (inside a ~1.5:1 centre crop), 45 px halo headroom.

import os
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
W,H=1200,630
live=np.array(Image.open('live-og.png').convert('RGB')).astype(np.float64)
L=live.mean(2)
# text mask (dilated) in left region
tm=np.zeros((H,W),bool); tm[:, :]=False
txt=(L>40); txt[:, 705:]=True; txt[:20,:]=True; txt[-20:,:]=True; txt[:, :20]=True
tmask=np.array(Image.fromarray((txt*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)))>0
ys,xs=np.nonzero(~tmask)
sel=np.random.default_rng(0).choice(len(ys),20000,replace=False); ys,xs=ys[sel],xs[sel]
def model(p,x,y):
    cx,cy,sx,sy=p[:4]
    g=np.exp(-(((x-cx)/sx)**2+((y-cy)/sy)**2))
    return g
params={}
edge=np.array([8,6,12.]); 
best=None
Y=np.stack([live[ys,xs,c]-edge[c] for c in range(3)],1)
for cx in range(150,460,20):
  for cy in range(240,400,20):
    for sx in range(150,600,30):
      for sy in range(100,450,30):
        g=model([cx,cy,sx,sy],xs,ys)
        A=(g@Y)/(g@g)
        e=((Y-np.outer(g,A))**2).mean()
        if best is None or e<best[0]: best=(e,cx,cy,sx,sy,A)
e,cx,cy,sx,sy,A=best
p=np.array([cx,cy,sx,sy,*A]); print('fit',np.round(p,1),'rms',np.sqrt(e))
yy,xx=np.mgrid[0:H,0:W].astype(np.float64)
def bg_render(cx,cy,sx,sy):
    g=model([cx,cy,sx,sy],xx,yy)
    return np.stack([edge[c]+p[4+c]*g for c in range(3)],2)
old_bg=bg_render(*p[:4])
# text layer delta from original
x0,x1,y0,y1=60,714,168,540
delta=(live-old_bg)[y0:y1,x0:x1]
delta[np.abs(delta).max(2)<4]=0
# layout
FH=540; FW=round(FH*3456/4608); FX=912-FW; FY=(H-FH)//2
TX0,TX1=148,FX-14
s=(TX1-TX0)/(x1-x0); tw=TX1-TX0; th=round((y1-y0)*s); TY=(H-th)//2
print('figure',FX,FY,FW,FH,'text',TX0,TY,tw,th,'scale',round(s,3))
k=s/0.92
new_bg=bg_render(TX0+(p[0]-x0)*s, H/2+(p[1]-315)*1.0, p[2]*k, p[3]*max(k,0.85))
# scale delta (signed) via float images per channel
dl=np.stack([np.array(Image.fromarray(delta[...,c].astype(np.float32),mode='F').resize((tw,th),Image.LANCZOS)) for c in range(3)],2)
# the purple glow falls off to the card's own dark edge colour within 90 px of the figure box, so the box edge does not read as a step
FALL=90
dxo=np.maximum(np.maximum(FX-xx,xx-(FX+FW-1)),0); dyo=np.maximum(np.maximum(FY-yy,yy-(FY+FH-1)),0)
fall=np.clip(np.sqrt(dxo**2+dyo**2)/FALL,0,1); fall=fall*fall*(3-2*fall)
new_bg=edge+(new_bg-edge)*fall[...,None]
out=new_bg.copy()
out[TY:TY+th,TX0:TX0+tw]+=dl
# figure: approved master, resized (Lanczos) + 48 px edge blend below
MASTER_IMG=os.environ.get('RATHOR_MASTER_IMAGE','canon-v3.4-release/rathor-ai-hero-3d-v3.4-MASTER-4x-3456x4608.png')
M=Image.open(MASTER_IMG).convert('RGB').resize((FW,FH),Image.LANCZOS)
m=np.array(M).astype(np.float64)
# 48 px edge blend into the backdrop: inside the 48 px band the master is mixed with the backdrop by brightness;
# dim haze (luma < ~25) fades to the backdrop at the box edge so no box outline shows;
# bright gold (hammer, halo, lightning) stays at full strength. Beyond 48 px from the edge the master is untouched.
fe=48
yy2,xx2=np.mgrid[0:FH,0:FW]
dist=np.minimum(np.minimum(yy2,FH-1-yy2),np.minimum(xx2,FW-1-xx2)).astype(np.float64)
ramp=np.clip(dist/fe,0,1); ramp=ramp*ramp*(3-2*ramp)
luma=m.max(2)
key=np.clip((luma-25)/35.0,0,1); key=key*key*(3-2*key)
reg=out[FY:FY+FH,FX:FX+FW]
edge_mix=reg*(1-key[...,None])+m*key[...,None]
blend=edge_mix*(1-ramp[...,None])+m*ramp[...,None]
blend[dist>=fe]=m[dist>=fe]
out[FY:FY+FH,FX:FX+FW]=blend
img=Image.fromarray(np.clip(np.round(out),0,255).astype(np.uint8))
d=ImageDraw.Draw(img)
gold=tuple(int(v) for v in live[315,8]); pur=tuple(int(v) for v in live[315,13])
print('border',gold,pur)
d.rectangle([8,8,W-9,H-9],outline=gold,width=2)
d.rectangle([13,13,W-14,H-14],outline=pur,width=2)
img.save('rathorai-og-canon34-safe-1200x630.png',optimize=True)
print('edge check master corners', m[0,0],m[0,-1],m[-1,0],m[-1,-1])
