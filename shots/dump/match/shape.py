import numpy as np
# Hauler body in its own axes, meters: x to the tail, y to the far side, z up from the floor; the hinge is at 0, 0, 0.
MID=0.09
def half_rail(x): return np.interp(x,[-4.36,1.05],[1.40,1.30])
def half_floor(x): return np.interp(x,[-4.36,-2.6,1.05],[0.58,0.98,1.22])
def floor(x): return np.interp(x,[-4.36,-2.9,-1.6,0.9,1.05],[0.29,0.20,0.24,0.43,0.45])
def rail(x): return np.interp(x,[-4.36,1.05],[1.63,1.30])   # top of the wall
CREST = -0.2
FOOT = [(0.30, 1.20), (0.72, 0.69)]     # x and height of the load's rear face below the rail, out of sight; before it lie crumbs
def heap(x,s):
    """Height of the load; s: -1 near wall .. 1 far wall. In the film its crest lies nearer to the near wall.
    `near`, its height along the near wall, decides where it spills over the side: where it stands above the rail. In the film that is from
    2.8 to 1.2 m before the hinge; behind that the rail stays clean until the bed is half up, so there it lies below."""
    ridge=np.interp(x,[-4.4,-3.8,-3.0,-2.2,-1.2,-0.4,0.3,0.75],[2.23,2.36,2.44,2.42,2.23,1.80,1.2,0.65])
    ridge=np.where(np.asarray(x)>FOOT[0][0],np.interp(x,*np.transpose(FOOT)),ridge)
    edge=np.interp(x,[-4.4,-2.6,-1.4,-0.6,0.1,0.6],[1.3,1.6,1.565,1.3,0.9,0.42])
    near=rail(x)+np.interp(x,[-4.4,-3.4,-2.8,-2.2,-1.7,-1.2,-0.6,0.0,0.6],[-0.3,-0.05,0.08,0.18,0.13,0.0,-0.12,-0.35,-0.8])
    s=np.asarray(s,float); far=s>CREST
    u=np.where(far,(s-CREST)/(1-CREST),(CREST-s)/(1+CREST))
    side=np.where(far,edge-0.15,near)
    return side+(ridge-side)*(1-u**1.9)
LOOSE = (0.20, 1.03, 40.0, -0.70, 0.32)
def toe(x,s):
    """Height of the crumbs that rolled off the load's rear face: a slope from the lip up to it. `LOOSE` = from x, to x, degrees over the bed, where across it is highest, how much it falls off to the sides.
    The bed leans 16 degrees more in frame 1, 17 in frame 14, 27 in frame 97. In the film soil runs over the lip from frame 14 on, in one stream near the near wall."""
    a,b,up,near,off=LOOSE
    return floor(b)+0.17+(b-np.asarray(x,float))*np.tan(np.radians(up))-off*(np.asarray(s,float)-near)**2
