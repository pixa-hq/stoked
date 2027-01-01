"""Outlines of the film at clip frame 240: rough marks by eye, moved onto the strongest edge that runs along them (whole line at once), written to outlines.json.
Run with a Python that has numpy: python3 outlines.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../io/blender")
import footage
a = footage.Footage(os.path.join(HERE, "match", "camera.json")).picture(240).astype(float) * 255
R = {  # name: (reach in px, points). Order: left to right.
 "plank top": (7, [(712,518),(805,513),(1000,506),(1250,493),(1500,484)]), "plank bottom": (7, [(712,537),(800,541),(1000,533),(1250,522),(1500,501)]),
 "grey top": (9, [(1240,537),(1400,588),(1600,655),(1800,735),(1905,777)]), "grey bottom": (12, [(1180,572),(1250,607),(1400,680),(1480,715)]), "grey bottom 2": (12, [(1700,820),(1800,872),(1905,918)]),
 "orange top": (9, [(1135,715),(1250,745),(1400,790),(1600,840),(1800,890),(1905,922)]), "orange end": (9, [(1100,722),(1072,755),(1066,790),(1075,825)]),
 "red top": (5, [(1120,826),(1180,828),(1230,840),(1310,875),(1400,910),(1540,960),(1740,1003),(1905,1040)]), "red bottom": (5, [(1130,920),(1210,960),(1280,987),(1360,1007),(1440,1030),(1490,1058)]), "red end": (9, [(1105,832),(1090,860),(1100,895)]),
 "valley wall": (6, [(603,350),(615,365),(640,382),(680,420),(712,438),(736,450),(758,468)]),
 "far top": (8, [(1680,554),(1800,564),(1905,580)]), "far bottom": (8, [(1680,622),(1800,642),(1905,664)]),
 "left skyline": (12, [(5,279),(60,290),(115,318),(200,325),(300,312),(400,320),(480,328),(590,337)]),
 "right skyline": (10, [(1212,400),(1240,389),(1300,398),(1345,420),(1400,440),(1480,455),(1600,468),(1670,485)]), "far skyline": (8, [(1705,502),(1800,512),(1905,517)]),
 "right boulder": (8, [(886,425),(888,405),(915,388),(955,383),(1000,393),(1016,412),(1012,435)]), "left boulder": (8, [(648,372),(670,362),(710,361),(738,372)])}
g = a; k = np.array([1, 4, 6, 4, 1]) / 16
for ax in (0, 1): g = sum(w * np.roll(g, i - 2, ax) for i, w in enumerate(k))
def at(p): 
    x, y = np.clip(p[..., 0] - .5, 0, 1918), np.clip(p[..., 1] - .5, 0, 1078); i, j = x.astype(int), y.astype(int); u, v = (x - i)[..., None], (y - j)[..., None]
    return g[j, i] * (1-u) * (1-v) + g[j, i+1] * u * (1-v) + g[j+1, i] * (1-u) * v + g[j+1, i+1] * u * v
out = {}
for n, (reach, p) in R.items():
    p = np.array(p, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t = np.linspace(0, s[-1], max(8, int(s[-1] / 6))); q = np.stack([np.interp(t, s, p[:, i]) for i in (0, 1)], 1)
    w = np.gradient(q, axis=0); w = sum(np.roll(np.pad(w, ((3,3),(0,0)), "edge"), i, 0) for i in range(-3, 4))[3:-3]; w /= np.linalg.norm(w, axis=1)[:, None]; across = np.stack([-w[:, 1], w[:, 0]], 1)
    o = np.arange(-reach, reach + .1, .5); along = np.arange(-6, 7, 2.)
    G = q[:, None, None] + across[:, None, None] * o[None, :, None, None] + w[:, None, None] * along[None, None, :, None]
    e = np.linalg.norm((at(G + across[:, None, None] * 2) - at(G - across[:, None, None] * 2)).mean(2), axis=-1); e = e / (np.median(e.max(1)) + 1e-9); e = np.minimum(e, 1.2)
    pen = .12 * (o[:, None] - o[None]) ** 2; cost = -e[0]; back = []
    for r in e[1:]: c = cost[:, None] + pen; b = c.argmin(0); back.append(b); cost = c.min(0) - r
    i = [int(cost.argmin())]
    for b in back[::-1]: i.append(int(b[i[-1]]))
    i = i[::-1]; m = o[i]; z = q + across * m[:, None]; strong = e[np.arange(len(i)), i]
    out[n] = z.round(1).tolist(); print(f"{n:15} moved median {np.median(np.abs(m)):.1f} most {np.abs(m).max():.1f} px, at the limit {np.mean(np.abs(m) >= reach - .5):.0%}, edge kept {np.mean(strong > .5):.0%}")
json.dump(out, open(os.path.join(HERE, "outlines.json"), "w"))
