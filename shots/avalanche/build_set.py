"""Valley, gully and ridges the avalanche runs through. After `stoked match camera` and make_plate.py:
blender -b --python shots/avalanche/build_set.py        writes set.blend beside this file"""
import json, os, sys
import bpy
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D + "/../../io/blender")
from footage import Footage
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage(D + "/match/camera.json", look=D + "/avalanche.json"); F.start(1920); S = bpy.context.scene
F.backdrop(4500)
O = json.load(open(D + "/match/outlines.json"))
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def to_line(p, line):
    """Distance to a polyline, its height at the nearest point, and the side: + is right of its direction."""
    best = np.full(p.shape[:-1], 1e9); high = np.zeros_like(best); side = np.zeros_like(best)
    for a, b in zip(line[:-1], line[1:]):
        a, b = np.array(a, float), np.array(b, float); d = b[:2] - a[:2]
        t = np.clip(((p - a[:2]) @ d) / (d @ d), 0, 1); q = a[:2] + t[..., None] * d; r = np.linalg.norm(p - q, axis=-1)
        c = d[0] * (p[..., 1] - a[1]) - d[1] * (p[..., 0] - a[0])
        m = r < best; best = np.where(m, r, best); high = np.where(m, a[2] + t * (b[2] - a[2]), high); side = np.where(m, -np.sign(c), side)
    return best, high, side
# ---- The land, x right, y away from the camera, meters. Gully: from the mouth M up to the right, behind the near ridge.
M, U = np.array([30, 1610.]), np.array([340, 1830.])
xs, ys = np.arange(-460, 561, 8.), np.arange(880, 2101, 8.)
P = np.stack(np.meshgrid(xs, ys), -1); X, Y = P[..., 0], P[..., 1]
way = (U - M) / np.linalg.norm(U - M); along = (P - M) @ way; across = (P - M) @ np.array([-way[1], way[0]])   # + away from us
floor = np.where(across > -60, np.minimum(0.18 * np.sqrt(np.maximum(along, 0) ** 2 + 400) - 3.6, 34 + 0.03 * along), 0) * smooth((across + 110) / 60) * (along > 0)
# Near ridge, right: from its foot in the valley to a crest, then down into the gully.
foot = [(60, 1470, 0), (99, 1397, 0), (138, 1250, 0), (157, 1110, 0), (177, 1051, 0), (215, 880, 0)]
crest = [(72, 1455, 0), (132, 1432, 42), (174, 1410, 86), (269, 1360, 95), (560, 1200, 120)]
df, _, sf = to_line(P, foot); dc, hc, sc = to_line(P, crest)
front = (sf < 0) & (sc > 0)
near = np.where(front, hc * df / (df + dc + 1e-6), np.where(sc <= 0, hc * np.clip(1 - dc / 90, 0, 1), 0)) * (X > 60)
# Left hill: a slope that starts in line at the valley's far side and ends at the gully mouth.
left = np.clip((Y - 1627) * 0.85, 0, np.interp(X, [-460, -300, -150, -60, -15, 25], [240, 200, 125, 88, 50, 0]))
beyond = np.clip((across - 75) * 0.5, 0, 110) * smooth((along - 10) / 80)
Z = np.maximum.reduce([floor * (Y > 1400), near, left, beyond])
# Nothing may stick out above the trees seen in the film.
def cap(Z, line, where, less):
    q = np.array(line); C = F.R[0]; e = F.P[0]
    for i, j in zip(*np.nonzero(where & (Z > 0))):
        z = Z[i, j]
        for _ in range(60):
            px = F.pixel((X[i, j], Y[i, j], z)); row = np.interp(px[0], q[:, 0], q[:, 1], left=q[0, 1], right=q[-1, 1])
            if px[1] > row + less or z <= 0: break
            z -= 3
        Z[i, j] = max(z, 0)
    return Z
Z = cap(Z, O["right"], (X > 60) & (Y < 1560), 8)
Z = cap(Z, O["left"] + [[1070, 520]], X < 25, 8)
sky = [[-100, 0], [1062, 300], [1290, 300]] + [[x, max(y, 220)] for x, y in O['rear']]
Z = cap(Z, sky, (X > 0) & (Y > 1640), 10)
h, w = Z.shape; n = h * w
V = np.concatenate([np.stack([X, Y, Z], -1).reshape(-1, 3), np.stack([X, Y, Z * 0 - 20], -1).reshape(-1, 3)])
id = lambda i, j: i * w + j
faces = []
for i in range(h - 1):
    for j in range(w - 1):
        q = (id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)); faces += [q, tuple(n + k for k in q[::-1])]
rim = [id(0, j) for j in range(w)] + [id(i, w - 1) for i in range(1, h)] + [id(h - 1, j) for j in range(w - 2, -1, -1)] + [id(i, 0) for i in range(h - 2, 0, -1)]
faces += [(b, a, a + n, b + n) for a, b in zip(rim, rim[1:] + rim[:1])]
me = bpy.data.meshes.new("Land"); me.from_pydata(V.tolist(), [], faces); land = bpy.data.objects.new("Land", me); S.collection.objects.link(land)
F.on(land, shaded=True)
# ---- Tree tops: exact outlines, upright, where the ridges stand.
def trees(name, line, depth, low):
    a, b = line[0][0], line[-1][0]
    pts = [F.at(x, y, d) for (x, y), d in zip(line, np.interp([p[0] for p in line], *zip(*depth)))]
    m = len(pts); base = [F.at(x, low, d) for (x, _), d in zip(line, np.interp([p[0] for p in line], *zip(*depth)))]
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in pts + base], [], [(i, i + m, i + m + 1, i + 1) for i in range(m - 1)])
    o = bpy.data.objects.new(name, me); S.collection.objects.link(o); F.on(o); return o
def wide(line, x0, x1): return ([[x0, line[0][1]]] if x0 < line[0][0] else []) + line + ([[x1, line[-1][1]]] if x1 > line[-1][0] else [])
trees("Near trees", wide(O["right"], 1290, 2010), [(1290, 1440), (1465, 1440), (1600, 1430), (1760, 1415), (1920, 1390), (2010, 1370)], 720)
trees("Rear ridge", wide(O["rear"], 1290, 2010), [(1290, 2110), (2010, 2110)], 560)
trees("Left trees", wide(O["left"], -90, 1062), [(-90, 2060), (1062, 2060)], 560)
# Sun and sky for which the shaded face of a thick white cloud has the film's grey-violet. The sun is low and behind; 0.041 of its light gets around
# the cloud, and 0.715 of the skylight comes back from the face: both measured in our own pictures under two pairs of lights.
snow = json.load(open(D + "/snow_light.json")); SHADE, SUN = np.array([1.2, 1.12, 1.15]) * np.array(snow["shade"]), np.array(snow["sun"])
SUN = SUN / SUN.max() * float(os.environ.get("SUN", 2.6)); SKY = np.maximum(SHADE - 0.041 * SUN, .01) / .715
F.lit = {"horizon": SKY.tolist(), "zenith": SKY.tolist(), "sun": {"strength": float(np.pi * SUN.max()), "color": (SUN / SUN.max()).tolist(), "toward": [0.10, 0.90, 0.42], "width_deg": 1.0}}
print("SKY", SKY)
F.light()
bpy.ops.wm.save_as_mainfile(filepath=D + "/set.blend")
print("LAND", Z.max(), "at mouth", F.pixel((30, 1610, 0)), "upstream", F.pixel((340, 1830, 60)))
