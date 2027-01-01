"""Takes the film's own soil and dust out of every frame, for the dump shot. Needs ffmpeg and a Python with numpy:

    python3 plates.py CLIP.webm OUT      # OUT/0001.png .. 0240.png, linear light, 16 bit; about two minutes

Every frame stays film. Only where soil lies or falls is it swapped: the ground for frames that show it clean, laid over
through the ground plane; the rear wheel for that of frame 1; wall and rail of the body for those of frame 1, turned with
the bed. Cameras, the bed's tilt and the clean outlines below were measured in the film (see REFERENCE.md for the clip).
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../../io/blender")]
import footage as ft
from shape import MID, floor, half_floor, half_rail, heap, rail

W, H = 1920, 1080
CAMERA, BED, VIEWS = (json.load(open(os.path.join(HERE, n + ".json"))) for n in ("camera", "bed", "views"))
FOCAL = CAMERA["focal_px"]
CLIP, OUT = sys.argv[1:3] if len(sys.argv) > 2 else (None, None)
COLOR = "scale=in_color_matrix=bt709"    # the clip does not say, and HD means this
# Frame 1 of the shot is second 14 of the clip; the film is read from second 4.


def grab(second):
    """One picture of the clip."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{second:.4f}", "-i", CLIP, "-vf", COLOR, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3)


def shot(f):
    return np.memmap(os.path.join(OUT, "film.raw"), np.uint8, "r", shape=(528, H, W, 3))[f + 239]


def pose(f):
    p = VIEWS["poses"].get(str(f)) or CAMERA["poses"][f - 1]
    return ft.matrix(p["q"]), np.array(p["p"])


def proj(X, R, P):
    c = (np.asarray(X, float) - P) @ R
    return np.stack([W / 2 + FOCAL * c[:, 0] / -c[:, 2], H / 2 - FOCAL * c[:, 1] / -c[:, 2]], 1)


LATER = {264: 0.641}      # the tilt after the shot, where the wall is clean again and in the sun down to its lower edge: fitted to its rust and hooks


def world(local, f):
    """A point of the body, in its own axes, where it is at frame f."""
    B, a = np.array(BED["axes"]), LATER.get(f) or BED["tilt"][min(max(f, 1), len(BED["tilt"])) - 1]
    k = B[:, 1] / np.linalg.norm(B[:, 1])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    # the hinge's axis is kept at its solved length, as it was when the tilt was measured
    n = np.linalg.norm(B[:, 1]) * a
    return np.array(BED["hinge"]) + (np.asarray(local, float) @ B.T) @ (np.eye(3) + np.sin(n) * K + (1 - np.cos(n)) * K @ K).T


YY,XX=np.mgrid[0:H,0:W]
def hull(p):
    p=sorted(map(tuple,p)); 
    def half(p):
        o=[]
        for q in p:
            while len(o)>1 and (o[-1][0]-o[-2][0])*(q[1]-o[-2][1])-(o[-1][1]-o[-2][1])*(q[0]-o[-2][0])<=0: o.pop()
            o.append(q)
        return o
    a,b=half(p),half(p[::-1]); return np.array(a[:-1]+b[:-1])
def inside(poly):
    poly=np.asarray(poly,float); m=np.zeros((H,W),bool); x0,y0=np.floor(poly.min(0)).astype(int).clip(0,[W,H]); x1,y1=np.ceil(poly.max(0)).astype(int).clip(0,[W-1,H-1])+1
    if x1<=x0 or y1<=y0: return m
    X,Y=XX[y0:y1,x0:x1],YY[y0:y1,x0:x1]; s=np.zeros(X.shape,bool)
    for (ax,ay),(bx,by) in zip(poly,np.roll(poly,-1,0)):
        if ay==by: continue
        s^=((ay>Y)!=(by>Y))&(X<(bx-ax)*(Y-ay)/(by-ay)+ax)
    m[y0:y1,x0:x1]=s; return m
def blur(m,r):
    m=m.astype(np.float32)
    for ax in (0,1):
        for _ in range(2):
            c=np.cumsum(np.pad(m,[(r+1,r) if a==ax else (0,0) for a in (0,1)],mode='edge'),ax,dtype=np.float64); n=m.shape[ax]
            m=((np.take(c,np.arange(2*r+1,2*r+1+n),ax)-np.take(c,np.arange(0,n),ax))/(2*r+1)).astype(np.float32)
    return m
def grow(m,r): return blur(m,r)>1e-3
def homog(a,b):
    """maps points a to b"""
    M=[]
    for (x,y),(u,v) in zip(a,b): M+=[[x,y,1,0,0,0,-u*x,-u*y,-u],[0,0,0,x,y,1,-v*x,-v*y,-v]]
    return np.linalg.svd(np.array(M))[2][-1].reshape(3,3)
def cubic(t): t=np.abs(t); return np.where(t<1,1.5*t**3-2.5*t**2+1,np.where(t<2,-.5*t**3+2.5*t**2-4*t+2,0))
def take(img,M,m):
    """pixels of `img` for the masked pixels, M maps target to source"""
    y,x=np.nonzero(m); q=np.stack([x,y,np.ones(len(x))])
    q=M@q; u,v=q[0]/q[2],q[1]/q[2]; i,j=np.floor(u).astype(int),np.floor(v).astype(int); out=np.zeros((len(x),3),np.float32)
    for b in range(-1,3):
        for a in range(-1,3): out+=img[(j+b).clip(0,H-1),(i+a).clip(0,W-1)].astype(np.float32)*(cubic(u-i-a)*cubic(v-j-b))[:,None].astype(np.float32)
    return out.clip(0,255)
def plane(P3,f,s): return homog(proj(np.array(P3,float),*pose(f)),proj(np.array(P3,float),*pose(s)))   # f to s
GROUND=[(-8,-6,0),(12,-6,0),(20,12,0),(-8,14,0)]
def canopy(f): return proj(world([(-4.36,MID-1.40,1.1),(-4.22,MID-1.42,1.63),(-4.25,MID-1.42,1.83),(-4.69,MID-.83,2.21),(-4.71,MID+.86,2.21),(-4.4,MID+1.5,1.7),(-4.4,MID+1.5,1.2),(-4.2,MID+.6,.2),(-4.2,MID-.6,.2)],f),*pose(f))
def load(f,up=.45,past=1.5):
    P=[(x,MID+s*half_rail(x),z) for x in np.linspace(-4.25,1.05+past,16) for s in (-1,1) for z in (np.interp(x,[-4.36,1.05],[1.60,1.27]),max(heap(min(x,.7),0)+up*(1 if x>-3.9 else .3),1.35))]
    return hull(proj(world(P,f),*pose(f)))
def side(f,x0,top=0.0,low=0.0,pad=0.0):
    X=np.linspace(x0,1.05+pad,8); a=[(x,MID-half_rail(x),rail(x)+top) for x in X]; b=[(x,MID-half_floor(x),floor(x)-low) for x in X]; return proj(world(a+b[::-1],f),*pose(f))
FALL=np.array([(1232,590),(1290,430),(1390,395),(1560,430),(1650,520),(1700,700),(1560,960),(1170,990),(1130,860),(1150,700)],float)   # in frame 1
LOW=np.array([(1240,470),(1430,470),(1650,540),(1700,700),(1560,960),(1170,990),(1130,860),(1150,700)],float)   # once the bed stands high: it falls from the tail only
def moved(poly,M): q=np.c_[poly,np.ones(len(poly))]@M.T; return q[:,:2]/q[:,2:]
WHEEL=[(1.05*np.cos(a)*.95+.03,-.02,.86+.98*np.sin(a)*.98) for a in np.linspace(0,2*np.pi,40)[:-1]]
WP=[(-1,0,0),(1,0,0),(1,0,1.8),(-1,0,1.8)]
LATE={'9':[(288,130),(295,150),(318,240),(340,215),(322,168),(335,165),(340,150),(560,60),(640,30),(640,0),(310,0),(310,110)],
 '11':[(240,118),(255,160),(298,270),(318,235),(283,175),(292,165),(325,210),(318,185),(345,155),(400,140),(560,60),(640,30),(640,0),(310,0),(316,120)],
 '13':[(212,118),(222,158),(244,262),(258,262),(268,250),(226,165),(222,155),(270,170),(285,158),(310,155),(320,140),(640,15),(640,0),(275,0),(262,100),(312,110),(316,135)]}
def clean():
    """the ground as frame 1 sees it, without the machine's body and load"""
    out=np.zeros((H,W,3),np.float32); done=np.zeros((H,W),bool)
    for s in (1,200,220,288,264,240,-60,-90,-110,-130):
        bad=grow(inside(hull(np.concatenate([load(max(s,1),.35 if s<130 else .1,.3 if s<130 else 0),side(max(s,1),-4.36,0,.05,.05),side(max(s,1),-2.4,0,.30,.05),canopy(max(s,1))]))),4)
        if s>1: bad|=inside(moved(LOW if s>=200 else FALL,plane(GROUND,1,s)))
        M=plane(GROUND,1,s); full=np.ones((H,W),bool); ok=(take(np.repeat((~bad)[...,None]*255,3,2),M,full)[:,0]>250).reshape(H,W); m=ok&~done
        if m.any():
            out[m]=take(shot(s),M,m); done|=m
    # Later still, once the bed is high and the truck is leaving: the sunlit sand beside it. The bulldozer has moved by
    # then, so its shadow is left out, and so is sand near it.
    for k,poly in LATE.items():
        I,M=grab(VIEWS['late'][k]['second']),np.array(VIEWS['late'][k]['from_frame_1']); good=inside(np.array(poly,float)*1.5+[760,60])&~grow(I.mean(2)<110,5)
        ok=(take(np.repeat(good[...,None]*255,3,2),M,np.ones((H,W),bool))[:,0]>250).reshape(H,W); m=ok&~done
        if m.any(): out[m]=take(I,M,m); done|=m
    # What no frame shows: sand on this side of the old pile, dark soil on the other, each from what lies beside it.
    # They meet in clods and crumbs, not along a line.
    rng=np.random.default_rng(1); ragged=sum(k*(lambda n:n/n.std())(blur(rng.standard_normal((H,W)),r)) for r,k in ((14,7),(5,4),(2,2.5)))
    dark=YY+ragged>362+0.75*(1305-XX); known=done.copy()
    for dx,dy in ((130,60),(200,40),(90,120)):
        m=~done&dark&(XX>1170)&(XX<1420)&(YY<620); y,x=np.nonzero(m); g=done[y+dy,x+dx]; y,x=y[g],x[g]; out[y,x]=out[y+dy,x+dx]; done[y,x]=True
    box=(XX>1080)&(XX<1330)&(YY>250)&(YY<520); sun=done&box&~dark&~grow(out.mean(2)<115,3)
    for r in (6,14,30,70):
        m=~done&~sun&box&~dark; w=blur(sun,r)[...,None]; m&=w[...,0]>.05; c=np.stack([blur(out[...,k]*sun,r) for k in range(3)],-1); out[m]=(c/np.maximum(w,1e-6))[m]; sun|=m; done|=m
    # The grain and tracks of the flat sand beside the parked car.
    m=box&~dark&~known; y,x=np.nonzero(m); I=shot(1).astype(np.float32); I=I-np.stack([blur(I[...,k],9) for k in range(3)],-1); out[y,x]+=I[(y+320).clip(0,H-1),x-1060].clip(-40,40)
    edge=box&~known&grow(dark,2)&grow(~dark,2); out[edge]=np.stack([blur(out[...,k],1) for k in range(3)],-1)[edge]
    for r in (8,20,50,120):
        w=blur(done,r)[...,None]; c=np.stack([blur(out[...,k]*done,r) for k in range(3)],-1); m=~done&(w[...,0]>.02); out[m]=(c/np.maximum(w,1e-6))[m]; done|=m
    return out
def one(f):
    img=shot(f).astype(np.float32); G=np.load(os.path.join(OUT,'ground.npy'),mmap_mode='r'); g=plane(GROUND,f,1); M1=np.linalg.inv(g)
    def lay(mask,src,M,soft=2):
        a=blur(mask,soft); m=a>.004; c=take(src,M,m); k=a[m][:,None]; img[m]=img[m]*(1-k)+c*k
    keep=blur(inside(canopy(f)),1)
    old=img.copy()
    # where soil lies or falls: ground, then the wheel, then the wall in front of them
    a=np.maximum(blur(inside(moved(FALL,M1)),6),blur(inside(load(f)),2)); m=a>.004; k=a[m][:,None]; img[m]=img[m]*(1-k)+take(G,g,m)*k
    # the near wall and rail ahead of the ram stay film: soil never gets there
    keep=np.maximum(keep,blur(inside(np.concatenate([side(f,-4.36,.01,.05)[:8],proj(world([(1.05,MID-1.3,.5),(-2.3,MID-1.0,.1),(-4.3,MID-.55,.2)],f),*pose(f))])),1))
    k=keep[...,None]; img=img*(1-k)+old*k
    w=inside(proj(np.array(WHEEL),*pose(f)))&(XX>np.interp(YY,[0,1080],proj(np.array([(-.35,0,2.),(-.35,0,0)]),*pose(f))[:,0].mean()*np.ones(2))); lay(w,shot(1),plane(WP,f,1),3)
    # wall and rail as in frame 1, turned with the bed
    x=np.array([-4.15,-3.4,-2.35,-1.5,-.7,.2,1.06])
    lean=lambda t:.13*np.interp(t,[-2.35,-1.5,-.7,.2,1.06],[0,.6,1,.8,0])*np.clip((150-f)/60,0,1)     # how much higher its lower edge looks than the flat wall's would, meters
    for a_,b_ in zip(x[:-1],x[1:]):
        for hi,lo in ((lambda t:(t,MID-half_rail(t),rail(t)+.03),lambda t:(t,MID-half_rail(t),rail(t)-.32)),(lambda t:(t,MID-half_rail(t),rail(t)-.32),lambda t:(t,MID-half_floor(t),floor(t)-.04)))[:2 if a_>-2.4 else 1]:
            q=[hi(a_),hi(b_),lo(b_),lo(a_)]; s,t=proj(world(q,1),*pose(1)),proj(world(q,f),*pose(f)); c=t.mean(0); m=inside(c+(t-c)*(1+1.2/np.abs(t-c).max()))
            if lo(0)[2]>1: lay(m,shot(1),homog(t,s),1); continue
            # Its lower part leans inward: in shade while the bed is down, in the sun once it is up. So it is the film's own until soil runs over it, then that of frame 264.
            up=lambda p:(p[0],p[1],p[2]+lean(p[0])); t=proj(world([hi(a_),hi(b_),up(lo(b_)),up(lo(a_))],f),*pose(f)); c=t.mean(0); m=inside(c+(t-c)*(1+1.2/np.abs(t-c).max()))
            lay(m,old,np.eye(3),1); k=np.clip((f-90)/10,0,1)
            if k>0: lay(m*np.float32(k),shot(264),homog(t,proj(world(q,264),*pose(264))),1)
    return img

def put(f):
    ft.write_png16(os.path.join(OUT, f"{f:04d}.png"), ft.undevelop(one(f).clip(0, 255).round() / 255.0) / 8)


if __name__ == "__main__":
    if not OUT: sys.exit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "4", "-i", CLIP, "-vf", "fps=24," + COLOR, "-frames:v", "528", "-f", "rawvideo", "-pix_fmt", "rgb24", os.path.join(OUT, "film.raw")], check=True)
    np.save(os.path.join(OUT, "ground.npy"), clean())
    if "ground" in sys.argv[3:]: sys.exit()
    with ProcessPoolExecutor(8) as ex: list(ex.map(put, range(1, 241)))
    os.remove(os.path.join(OUT, "film.raw")); os.remove(os.path.join(OUT, "ground.npy"))
