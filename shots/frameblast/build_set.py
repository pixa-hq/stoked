"""The stripped steel frame, 9 by 3 bays and ten storeys, on the film's site. After match, align.py and make_plate.py:
Blender -b --factory-startup --python shots/frameblast/build_set.py          writes set.blend beside this file

The near corner is the origin, the long front runs along +X, the short one along +Y, ground is z = 0, the slab over the
curtain z = 8. Simulated: slabs (one a bay), columns (one a storey), the two houses on the roof. Everything thin is drawn only
and bends with them (`skins`)."""
import json, math, os, random, sys
import bpy
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D + "/../../io/blender")
from footage import Footage
random.seed(4)
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage(D + "/match/camera.json")
F.start(1920)
S = bpy.context.scene
S.frame_start, S.frame_end = 1, 300
BX, BY, NX, NY = 69.0 / 9, 28.2 / 3, 9, 3
LEVEL = [0.0, 4.0] + [8.0 + 4.02 * k for k in range(9)]       # tops of the floors; the ground first
ROOF, TOP = LEVEL[-1], 41.35


def mat(name, color, rough=0.8, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    return m


F.lit = {"horizon": [0.80, 0.80, 0.80], "zenith": [0.62, 0.70, 0.80], "sun": {"toward": [-0.86, -0.05, 0.42], "strength": 1.1, "color": [1.0, 0.86, 0.68], "width_deg": 12}}
SLAB = mat("slab", (0.52, 0.42, 0.36), 0.95)
RED = mat("red primer", (0.55, 0.15, 0.085))
POST = mat("red columns", (0.34, 0.095, 0.06))
DARK = mat("dark steel", (0.55, 0.19, 0.13))
BAR = mat("mullion", (0.70, 0.65, 0.60), 0.6)
CLAD = mat("column casing", (0.47, 0.44, 0.43), 0.5)
FASCIA = mat("fascia", (0.34, 0.25, 0.20), 0.95)
GREY = mat("panel grey", (0.30, 0.31, 0.33), 0.8)
PALE = mat("panel pale", (0.52, 0.49, 0.44), 0.85)
TAN = mat("inner wall", (0.72, 0.53, 0.35), 0.95)
MURK = mat("inner dark", (0.75, 0.57, 0.48), 0.95)
CURTAIN = mat("curtain", (0.075, 0.070, 0.072), 0.95)
ROOFING = mat("roofing", (0.42, 0.42, 0.40), 0.95)


def mesh(name, points, faces, material):
    me = bpy.data.meshes.new(name)
    me.from_pydata(points, [], faces)
    me.materials.append(material)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    return o


def solid(name, lo, hi, material):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    p = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    return mesh(name, p, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], material)


class Skin:
    """Many thin boxes in one mesh. Long ones are cut into lengths, so that they can bend."""
    def __init__(self): self.p, self.f = [], []

    def box(self, lo, hi, along=None, parts=1):
        lo, hi = np.array(lo, float), np.array(hi, float)
        if along is None:
            along = int(np.argmax(hi - lo))
        a, b = [k for k in range(3) if k != along]
        ts = np.linspace(lo[along], hi[along], parts + 1)
        ring = [(lo[a], lo[b]), (hi[a], lo[b]), (hi[a], hi[b]), (lo[a], hi[b])]
        flip = along == 1
        for i in range(4):          # each side by itself, so that edges stay sharp
            (a0, b0), (a1, b1) = ring[i], ring[(i + 1) % 4]
            base = len(self.p)
            for t in ts:
                for q in ((a0, b0), (a1, b1)):
                    v = [0, 0, 0]
                    v[along], v[a], v[b] = t, *q
                    self.p.append(tuple(v))
            for k in range(parts):
                q = (base + 2 * k, base + 2 * k + 1, base + 2 * k + 3, base + 2 * k + 2)
                self.f.append(q[::-1] if flip else q)
        for end, t in ((0, ts[0]), (1, ts[-1])):
            base = len(self.p)
            for q in ring:
                v = [0, 0, 0]
                v[along], v[a], v[b] = t, *q
                self.p.append(tuple(v))
            q = (base, base + 1, base + 2, base + 3)
            self.f.append(q if bool(end) != flip else q[::-1])

    def done(self, name, material):
        o = mesh(name, self.p, self.f, material)
        o["stoked_ignore"] = True
        return o


# ---- What is simulated.
T = 0.34
cols_x, cols_y = [i * BX for i in range(NX + 1)], [j * BY for j in range(NY + 1)]
for k, z in enumerate(LEVEL[1:], 1):
    for i in range(NX):
        for j in range(NY):
            solid(f"Slab.{k:02}.{i}.{j}", (cols_x[i], cols_y[j], z - T), (cols_x[i + 1], cols_y[j + 1], z), SLAB)
for k in range(10):
    lo, hi = LEVEL[k], LEVEL[k + 1] - T
    for i, x in enumerate(cols_x):
        for j, y in enumerate(cols_y):
            r = 0.27
            cx, cy = min(max(x, r), 69 - r), min(max(y, r), 28.2 - r)
            solid(f"Column.{k:02}.{i}.{j}", (cx - r, cy - r, lo), (cx + r, cy + r, hi), POST if k > 1 else FASCIA)
ATTIC, HOUSE = 44.3, 50.4
# The houses on the roof are light sheds: walls and roof in panels, hollow inside, so that they rack and come apart.
W = 0.3
def shed(name, xs, ys, z0, z1):
    n = 0
    for i, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
        for lo in (ys[0], ys[-1] - W): solid(f"{name}.{n:02}", (a, lo, z0), (b, lo + W, z1 - W), GREY); n += 1
        for c, d in zip(ys[:-1], ys[1:]): solid(f"{name}.{n:02}", (a, c, z1 - W), (b, d, z1), GREY); n += 1
    for c, d in zip(ys[:-1], ys[1:]):
        for lo in (xs[0], xs[-1] - W):
            solid(f"{name}.{n:02}", (lo, max(c, ys[0] + W), z0), (lo + W, min(d, ys[-1] - W), z1 - W), GREY); n += 1
shed("Attic", (20.2, 30.7, 38.3, 46, 53.7, 63.2), (4.2, 12.6, 21), ROOF, ATTIC)
shed("House", (27, 31.4, 35.9, 40.3), (6.8, 11.4, 16), ATTIC, HOUSE)

# Low machine beds left under one bay, on which the far block comes to lie.
bed = 0
for i in (6,):
    for j in range(3):
        for a, b in ((0.9, 3.5), (5.3, 1.4), (5.3, 5.6)):
            solid(f"Bed.{bed:02}", (cols_x[i] + a, cols_y[j] + b, 0), (cols_x[i] + a + 1.6, cols_y[j] + b + 2.2, 2.6), FASCIA); bed += 1

# ---- What is drawn and bends along.
bars, wide, beams, dark, fascia, scallop = Skin(), Skin(), Skin(), Skin(), Skin(), Skin()
OUT = 0.95                          # how far the short fronts stand out from their columns
short_bars = [1.1 + (28.2 - 1.1) * i / 18 for i in range(19)]
long_bars = [cols_x[i] + BX * m / 5 for i in range(NX) for m in range(1, 5)]
for k in range(2, 10):
    z0, z1 = LEVEL[k] + (2.75 if k == 2 else 0.005), LEVEL[k + 1] - 0.005
    if k == 9: z1 = TOP
    for x0 in (-OUT, 69 + OUT - .12):
        for y in short_bars:
            bars.box((x0, y - .055, z0), (x0 + .12, y + .055, z1), 2, 3)
    for y0 in (-.10, 28.2):
        for x in long_bars:
            bars.box((x - .055, y0, z0), (x + .055, y0 + .10, z1), 2, 3)
    if k == 2: continue
    for dz in (1.0, 2.75):
        z = LEVEL[k] + dz
        for x0 in (-OUT + .03, 69 + OUT - .09):
            for a, b in zip(short_bars[:-1], short_bars[1:]): bars.box((x0, a, z - .035), (x0 + .06, b, z + .035), 1)
        edge = [0] + [cols_x[i] + BX * m / 5 for i in range(NX) for m in range(1, 6)]
        for y0 in (-.07, 28.23):
            for a, b in zip(edge[:-1], edge[1:]): bars.box((a, y0, z - .035), (b, y0 + .06, z + .035), 0)
# The windows start at the first floor above the slab.
for k in range(3, 11):
    z = LEVEL[k]
    for x0 in (-OUT + .15, 69 + OUT - .4):
        for j in range(NY): beams.box((x0, cols_y[j] + .01, z - .42), (x0 + .25, cols_y[j + 1] - .01, z - .02), 1, 4)
    for y0 in (.12, 27.8):
        for i in range(NX): beams.box((cols_x[i] + .01, y0, z - .45), (cols_x[i + 1] - .01, y0 + .25, z - .02), 0, 4)
    for j in range(NY + 1):
        y = min(max(cols_y[j], .4), 27.8)
        for i in range(NX): dark.box((cols_x[i] + .3, y - .1, z - .95), (cols_x[i + 1] - .3, y + .1, z - T), 0, 2)
    for i in range(NX):
        for m in range(3):
            x = cols_x[i] + BX * m / 3 + .35
            for j in range(NY): dark.box((x - .08, cols_y[j] + .1, z - .75), (x + .08, cols_y[j + 1] - .1, z - T), 1, 2)
for x0 in (-OUT + .13, 69 + OUT - .3):
    for a, b in zip(short_bars[:-1], short_bars[1:]): fascia.box((x0, a + .01, ROOF + .02), (x0 + .15, b - .01, TOP - .05), 1)
for y0 in (.02, 28.0):
    for i in range(NX): fascia.box((cols_x[i] + .01, y0, ROOF + .02), (cols_x[i + 1] - .01, y0 + .15, TOP - .05), 0, 4)
for i, x in enumerate(cols_x):
    for y0 in (-.42, 28.2):
        for k in range(2, 10):
            w = .30 if i else .42
            a = min(max(x, .1), 68.9)
            wide.box((a - w, y0, LEVEL[k] + .005), (a + w, y0 + .42, (LEVEL[k + 1] if k < 9 else TOP) - .005), 2, 3)
for k in range(3, 11):              # sill and beam round the corner, a few steps deep
    z = LEVEL[k]
    beams.box((-OUT + .15, .05, z - .5), (-.3, .3, z - .02), 0)
fascia.box((-OUT + .13, -.3, ROOF + .02), (-.35, -.15, TOP - .05), 0); fascia.box((-OUT + .13, -.14, ROOF + .02), (-OUT + .28, 1.1, TOP - .05), 1)
bars.done("Bars", BAR); wide.done("Casings", CLAD); beams.done("Beams", RED); dark.done("Joists", DARK); fascia.done("Fascia", FASCIA)
# Inner walls: the lift shafts and a few rooms, so that the middle cannot be seen through.
tan, murk = Skin(), Skin()
for k in range(2, 10):
    a, b = LEVEL[k] + .02, LEVEL[k + 1] - .5
    for i in range(1, 7 if k > 6 else 9):
        x = cols_x[i]
        for y in (9.6, 18.6):
            if random.random() < (.85 if i > 1 else .25): murk.box((x + .3, y, a), (x + BX - .3, y + .12, b), 0, 2)
        if random.random() < .5 and i > 1: murk.box((x + .4, 9.8, a), (x + .52, 18.5, b), 1, 2)
        if k < 9 and random.random() < .55:
            w = random.uniform(1.5, 4.5); x += random.uniform(.5, 2.5)
            y = random.uniform(2.5, 8)
            tan.box((x, y, a), (x + w, y + .12, a + random.uniform(1.8, 3.0)), 0)
tan.done("Rooms", TAN); murk.done("Shafts", MURK)
# The houses on the roof: pale side to the light, a rim, windows of the attic knocked out.
side, rim, holes, lines = Skin(), Skin(), Skin(), Skin()
side.box((26.93, 6.85, ATTIC + .02), (26.99, 15.95, HOUSE - .02), 1, 2); side.box((20.13, 4.25, ROOF + 1.1), (20.19, 20.95, ATTIC - .02), 1, 2)
for x in (27.6, 33.6, 39.8): lines.box((x, 6.7, ATTIC + .1), (x + .08, 6.78, HOUSE - .1), 2, 2)
rim.box((26.8, 6.6, HOUSE), (40.5, 6.9, HOUSE + .18), 0, 2); rim.box((26.8, 6.6, HOUSE), (27.1, 16.1, HOUSE + .18), 1, 2)
rim.box((19.9, 4.0, ATTIC), (20.4, 21, ATTIC + .2), 1, 3)
for a, b in zip((20.2, 30.7, 38.3, 46, 53.7), (30.7, 38.3, 46, 53.7, 63.2)): rim.box((a + .01, 4.0, ATTIC), (b - .01, 4.35, ATTIC + .2), 0, 2)
for x0, x1 in ((23.0, 37.6), (43.2, 49.6)):
    n = int((x1 - x0) / 1.5)
    for m in range(n):
        for z0, z1 in ((ROOF + 1.25, ROOF + 2.4), (ROOF + 2.6, ROOF + 3.85)): holes.box((x0 + 1.5 * m + .1, 4.12, z0), (x0 + 1.5 * m + 1.4, 4.17, z1), 0)
for x, y, z, h in ((29, 8, HOUSE, 5), (36, 8, HOUSE, 5.5), (30.5, 14, HOUSE, 3.5), (52.5, 5, ATTIC, 7)): lines.box((x, y, z), (x + .07, y + .07, z + h), 2, 2)
side.done("Pale sides", PALE); rim.done("Rims", ROOFING); holes.done("Openings", DARK); lines.done("Masts", CLAD)

# ---- The curtain round the two lowest storeys.
p, f, tops = [], [], []
def sheet(way, n, m=10):
    """One cloth along the path: where it hangs off the slab's edge, with folds that get deeper toward the hem."""
    way = np.array(way, float); step = np.diff(way, axis=0); far = np.concatenate([[0], np.linalg.norm(step, axis=1).cumsum()])
    for i in range(n + 1):
        t = far[-1] * i / n; k = min(int(np.searchsorted(far, t, "right")) - 1, len(step) - 1); d = step[k] / np.linalg.norm(step[k])
        q0 = way[k] + d * (t - far[k]); side = np.array([d[1], -d[0]]); near = min(1.0, abs(far - t).min() / 1.5 if 0 < k or t > 1.5 else 1.0)
        for j in range(m + 1):
            fold = near * (.30 * math.sin(i * 1.6 + .9 * math.sin(i * .5)) + .1 * math.sin(i * 2.7)) * (1 - .75 * (j / m) ** 2)
            q = q0 + side * fold
            p.append((q[0], q[1], .05 + (8.15 - .05) * j / m))
            if j == m: tops.append([round(float(x), 3) for x in p[-1]])
    for i in range(n):
        for j in range(m): q = i * (m + 1) + j; f.append((q, q + m + 1, q + m + 2, q + 1))
sheet(((-.95, 28.8), (-.95, -.95), (69.6, -.95)), 130, 7)
c = mesh("Curtain", p, f, CURTAIN); c["stoked_ignore"] = True
json.dump(tops, open(D + "/curtain_tops.json", "w"))       # where make_shot.py hangs it

# ---- The site: footage on real shapes, so that dust runs round them and hides behind them.
F.backdrop(700)
g = mesh("Ground", [(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0), (-400, -400, -2), (400, -400, -2), (400, 400, -2), (-400, 400, -2)],
         [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], SLAB)
F.on(g)
def put(name, lo, hi): F.on(solid(name, lo, hi, SLAB))
put("Boxes.0", (-12.8, 40.6, 0), (-10.3, 54.0, 5.25))
put("Boxes.1", (-12.8, 27.2, 0), (-10.3, 40.6, 5.1))
W3 = [F.on_ground(x, y, z=7.8) for x, y in ((360, 815), (466, 842), (603, 898), (785, 962), (987, 1047))]
print("wall three high", [w.round(1) for w in W3])
put("Boxes.2", (-12.8, W3[-1][1], 0), (-10.3, W3[0][1], 7.8))
put("Boxes.3", (-2.0, -15.9, 0), (9.8, -13.9, 5.3))
put("Annex.0", (32.0, -20.2, 0), (65, -5.8, 6.0))
deck = [F.on_ground(x, y, z=3.0) for x, y in ((1128, 902), (1165, 893), (1200, 878), (1250, 845), (1470, 905), (1500, 960), (1400, 958))]
n = len(deck)
F.on(mesh("Deck", [(*q[:2], z) for z in (2.3, 3.0) for q in deck], [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], SLAB))
print("deck", [q.round(1).tolist() for q in deck])
front = np.load(D + "/match/front.npz")
F.front(front["light"], front["cover"])
F.light()
# With the moving mist, if moving_plate.py has made it: one picture a frame, for our renderer and for Blender.
moving = D + "/match/plate/plate_####.png"
if os.path.exists(moving.replace("####", "0300")):
    S["stoked_plate"] = json.dumps({**json.loads(S["stoked_plate"]), "image": moving})
    node = next(n for n in bpy.data.materials["Footage"].node_tree.nodes if n.type == "TEX_IMAGE")
    node.image = bpy.data.images.load(moving.replace("####", "0001"))
    node.image.source, node.image.colorspace_settings.name = "SEQUENCE", "Non-Color"
    node.image_user.frame_duration, node.image_user.frame_start, node.image_user.use_auto_refresh = 300, 1, True
bpy.ops.wm.save_as_mainfile(filepath=D + "/set.blend")
print("faces", sum(len(o.data.polygons) for o in S.objects if o.type == "MESH"))
