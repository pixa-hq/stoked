"""A wave's surge pouring over rocks into driftwood, rebuilt from the film named in REFERENCE.md.
Blender -b --factory-startup --python build_set.py -- set.blend

The camera, the light and the bare rock come from the film itself (`stoked match`, see REFERENCE.md). The rock is one
sheet drawn through points `at(px, py, d)`, with noise on top, and wears the clean plate. Whatever has an outline in the
film is made from that outline (outlines.json, read from the film by outlines.py); only the distances are judged by eye.
"""
import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, noise

random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../../io/blender")
from footage import Footage  # noqa: E402
FILM = Footage(os.path.join(HERE, "match", "camera.json"))
FILM.start(1920)
SIZE = 0.75      # Everything below was judged with the camera 1.6 m up. Falling drops and the plank say it is 1.2 m (0.6 to 0.95 of the first guess): see REFERENCE.md.
FILM.P /= SIZE
S = bpy.context.scene
S.frame_start, S.frame_end = 221, 370      # the surge, in frames of match/clip.mp4


def at(px, py, d):
    """A point d meters away, measured along the view, at a pixel of clip frame 240."""
    return Vector(FILM.at(px, py, d, 240))


LINES = {k: np.array(v) for k, v in json.load(open(os.path.join(HERE, "outlines.json"))).items()}


def row_of(p):
    """Where points are seen in clip frame 240: column, row, depth."""
    c = (np.asarray(p, float) - FILM.P[239]) @ FILM.R[239]
    f = FILM.focal[239]
    return 960 - f * c[:, 0] / c[:, 2], 540 + f * c[:, 1] / c[:, 2], -c[:, 2]


def height_at(xy, row):
    """How high a point over (x, y) must be to be seen in picture row `row`."""
    R, f = FILM.R[239], FILM.focal[239]
    a = (np.column_stack([xy, np.zeros(len(xy))]) - FILM.P[239]) @ R
    s = (540 - row) / f
    return (-s * a[:, 2] - a[:, 1]) / (R[2, 1] + s * R[2, 2])


def mat(name, color, rough=0.8, paint=False):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*color, 1), rough
    if paint:
        a = t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "paint"
        t.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


ROCK, WOOD, SKY = mat("rock", (1, 1, 1), 0.7, True), mat("wood", (1, 1, 1), 0.75, True), mat("cloud", (1, 1, 1), 1.0, True)
SEA = mat("sea", (0.10, 0.15, 0.16), 0.25)


def add(name, verts, faces, m, colors=None, ghost=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(m)
    if colors is not None:
        me.color_attributes.new("paint", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.column_stack([colors, np.ones(len(colors))]).astype("f").ravel())
    o = bpy.data.objects.new(name, me)
    if ghost:
        o["stoked_ignore"] = True
    S.collection.objects.link(o)
    return o


def fractal(p, octaves=4):
    return noise.fractal(p, 1.0, 2.0, octaves)


# ---- Rock. Pixel, pixel, meters.
LEFT = [(0, 278, 2.5), (110, 312, 2.8), (300, 316, 3.4), (450, 324, 4.0), (590, 337, 4.6), (640, 380, 4.9), (0, 500, 1.35), (0, 800, 0.95), (200, 600, 1.7), (300, 450, 2.6), (400, 590, 2.35), (500, 500, 3.0), (600, 450, 3.7),
        (700, 470, 4.3), (650, 600, 3.2), (520, 690, 2.35), (400, 800, 1.7), (200, 900, 1.1), (500, 930, 1.55), (660, 1000, 1.45), (0, 1080, 0.7), (760, 1080, 1.25)]
BED = [(780, 440, 7.2), (810, 470, 6.6), (840, 500, 6.0), (870, 545, 5.2), (905, 610, 4.5), (965, 690, 3.6), (1030, 765, 3.08), (1050, 835, 2.7)]
# The right wall of the chute is a cliff as high as the shelf above it.
RIGHT = [(985, 500, 4.85), (985, 560, 4.7), (1000, 610, 4.5), (1035, 670, 4.1), (1090, 500, 4.75), (1090, 570, 4.6), (1090, 640, 4.4), (1110, 700, 4.0), (1190, 510, 4.7), (1200, 580, 4.5), (1200, 660, 4.2), (1250, 655, 3.7), (1350, 700, 3.3), (960, 455, 5.5), (1060, 475, 5.3), (1120, 440, 6.4), (980, 430, 6.6), (1240, 375, 6.6), (1390, 405, 6.0), (1530, 460, 5.2),
         (1500, 530, 4.5), (1650, 470, 6.0), (1690, 510, 5.8), (1400, 630, 3.9), (1920, 530, 5.0), (1900, 710, 3.2), (1600, 610, 4.2), (1500, 770, 3.0), (1700, 860, 2.2), (1900, 960, 1.7)]
FLOOR = [(800, 830, 2.65), (860, 830, 2.74), (950, 890, 2.46), (1000, 970, 2.2), (1200, 970, 2.25), (1255, 1020, 2.3), (1080, 905, 2.36), (900, 1010, 1.87), (1000, 1085, 1.91), (770, 910, 2.25), (840, 1020, 1.95), (1150, 1030, 2.15), (1400, 1010, 2.6), (1300, 1085, 2.2)]
BACK = []
pts = [at(*p) for p in LEFT + BED + RIGHT + FLOOR + BACK]
# Behind the crests, where the film cannot see: lower ground, and the ledge the surge comes across.
pts += [Vector((1.5, 1.9, 0.24)), Vector((2.1, 1.8, 0.1))]      # the way out, hidden by the logs: over a sill, behind which water stands under the logs and at the foot of the chute, as in the film
pts += [at(*p) + Vector((-0.2, 1.1, -0.5)) for p in LEFT[:6]] + [at(*p) + Vector((0.4, 1.6, -0.6)) for p in RIGHT[10:15]]
pts += [Vector((x, y, 1.28 - 0.06 * (y - 7.4))) for x in (-1.5, -0.5, 0.5, 1.5) for y in (7.4, 8.4, 9.6, 11.0)] + [Vector((-3, y, 2.1)) for y in (8.6, 9.6, 11.0)] + [Vector(p) for p in ((-2.5, 5.9, 2.05), (-2.55, 6.6, 2.1), (-2.7, 7.6, 2.15), (-2.2, 6.6, 1.85), (-2.35, 7.6, 1.85))] + [Vector((x, 14, 0.3)) for x in (-9, -4, 0, 4, 9)] + [Vector((-9, 6, 1.0)), Vector((9, 6, 0.9)), Vector((0, 0.3, 0.02)), Vector((1.5, 0.4, 0.0)), Vector((-1.6, 0.2, 1.2)), Vector((5, 1.5, 0.7))]
# The foot of the left bank is low: in the film a flat bank of foam rests on water there.
def level(px, py, z):
    a, b = at(px, py, 0), at(px, py, 1)
    return a + (b - a) * ((z / SIZE - a.z) / (b.z - a.z))


# The slab left of the stream, as the film shows it: one broad face that falls to the right, so that the water leans on the right wall and leaves along the red log. Pixel, pixel, meters high.
SLAB = [(715, 540, 0.70), (752, 600, 0.60), (780, 690, 0.50), (760, 760, 0.46), (840, 600, 0.52), (850, 650, 0.46), (870, 720, 0.40), (880, 780, 0.37), (950, 720, 0.40), (980, 790, 0.28)]
# Below it a hump of dark rock, left of that a cleft where foam comes to rest, with the bank beyond, and right of it the way out.
FOOT = [(820, 830, 0.30), (920, 850, 0.27), (1010, 860, 0.22), (880, 920, 0.21), (980, 950, 0.18), (1000, 1040, 0.14), (1100, 1000, 0.13), (720, 880, 0.15), (770, 950, 0.10), (850, 1040, 0.06),
        (640, 800, 0.42), (590, 870, 0.42), (620, 950, 0.38), (700, 1020, 0.32), (770, 1080, 0.28), (1110, 860, 0.14), (1190, 930, 0.09), (1290, 1000, 0.04), (1420, 1050, 0.01)]
pts = [p for p in pts if not any((p - at(*q)).length < 1e-6 for q in FLOOR)] + [level(*p) for p in SLAB + FOOT]
P = np.array([tuple(p) for p in pts])
kernel = lambda r2: 0.5 * r2 * np.log(r2 + 1e-9)     # a thin plate bent through the points
D2 = ((P[:, None, :2] - P[None, :, :2]) ** 2).sum(-1)
A = np.block([[kernel(D2) + 0.004 * np.eye(len(P)), np.column_stack([np.ones(len(P)), P[:, :2]])], [np.vstack([np.ones(len(P)), P[:, :2].T]), np.zeros((3, 3))]])
W = np.linalg.solve(A, np.concatenate([P[:, 2], np.zeros(3)]))


def plate(xy):
    out = np.empty(len(xy))
    for i in range(0, len(xy), 20000):
        q = xy[i:i + 20000]
        out[i:i + 20000] = kernel(((q[:, None] - P[None, :, :2]) ** 2).sum(-1)) @ W[:-3] + W[-3] + q @ W[-2:]
    return out


# Rows spaced by distance and columns by angle: every patch is about as large in the picture.
ROWS, COLS = 460, 620
NOTCH = 0.3      # meters to the right
ys, us = np.geomspace(0.5, 13.5, ROWS), np.linspace(-1.55, 1.45, COLS)
xy = np.stack([(us[None] * (ys[:, None] + 0.35)).ravel(), np.repeat(ys, COLS)], 1)
z = plate(xy)
stream = np.array([tuple(at(*p))[:2] for p in BED[:8]] + [(-1.4, 7.6)])
steps = np.exp(-(((xy[:, None] - stream[None]) ** 2).sum(-1).min(1)) / 0.35)      # a stair of worn hollows: their edges tear the sheet
out = np.array([tuple(at(*p))[:2] for p in BED[6:8]] + [(0.35, 2.12), (0.6, 2.0), (0.85, 2.0), (1.15, 2.0), (1.5, 1.9), (1.9, 1.8), (2.4, 1.7)])
near = np.full(len(xy), 1e9)      # squared distance to the way out below the chute: one even gully, so that nothing stands there
for a, b in zip(out[:-1], out[1:]):
    t = np.clip(((xy - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    near = np.minimum(near, ((xy - a - t[:, None] * (b - a)) ** 2).sum(1))
wet = np.maximum(steps, 0.80 * np.exp(-near / 0.25))
# The shelf right of the chute is a shallow basin, for in the film its foam stands there to the end: a flat floor behind a rim that has one low place, over which a little falls late.
soft_step = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
X = xy * SIZE      # meters as in the finished set
notch = np.exp(-((X[:, 0] - NOTCH) / 0.07) ** 2)
ridge = 0.12 * np.exp(-((X[:, 0] + 0.36) / 0.07) ** 2) * soft_step(-X[:, 1], -6.0, -5.4)      # the boulders between the chute and the basin
hold = soft_step(X[:, 0], -0.42, -0.32) * soft_step(-X[:, 0], -1.05, -0.9) * soft_step(X[:, 1], 3.52, 3.62) * soft_step(-X[:, 1], -7.1, -6.8)
inner = soft_step(X[:, 0], -0.26, -0.14) * soft_step(-X[:, 0], -0.85, -0.7) * soft_step(X[:, 1], 3.78, 3.98) * soft_step(-X[:, 1], -6.7, -6.4)
z += hold * (1 - steps) * (((1.0 - 0.08 * notch + ridge) * (1 - inner) + 0.925 * inner) / SIZE - z)
flat = 1 - 0.75 * hold
verts, colors = [], []
for (x, y), h, w, level in zip(xy, z, wet, flat):
    p = Vector((x, y, h))
    lump = fractal(p * 1.3 + Vector((3, 1, 7)))
    dist, _ = noise.voronoi((p + 0.12 * noise.noise_vector(p * 2.2)) * Vector((1.7, 2.6, 2.2)))
    crack = max(0.0, 1 - (dist[1] - dist[0]) / 0.09)
    fine = fractal(p * 7, 5)
    rough = 0.45 if w > 0.5 else 1.0
    h -= 0.12 * w                         # the gully the water has worn
    grain = w * (0.022 * noise.noise(p * 16 + Vector((5, 2, 8))) + 0.012 * noise.noise(p * 27)) if w > 0.05 else 0.0      # knobs of 4 to 6 cm: they tear a thin sheet, and are too small to dam it
    verts.append((x, y, h + grain + rough * level * (0.07 * lump + 0.03 * fine - 0.03 * crack)))
    tone = 0.75 + 0.5 * noise.noise(p * 11) + 0.35 * noise.noise(p * 37)
    c = Vector((0.085, 0.088, 0.066)).lerp(Vector((0.115, 0.085, 0.045)), min(1, max(0, 0.5 + 0.9 * lump)))
    moss = max(0.0, min(1.0, (h - 1.1) * 1.2 + 0.7 * noise.noise(p * 2.7)))
    c = c.lerp(Vector((0.15, 0.115, 0.03)), 0.7 * moss)
    if noise.noise(p * 4 + Vector((9, 0, 0))) > 0.42:
        c = c.lerp(Vector((0.21, 0.10, 0.015)), 0.6)
    colors.append(c * 0.8 * max(0.15, tone) * (1 - 0.65 * crack) * (1 - 0.5 * w))
# Crests: nothing may stand above the film's skyline, and each crest reaches it.
verts = np.array(verts)
AIR = np.concatenate([LINES["left skyline"], LINES["valley wall"][LINES["valley wall"][:, 1] < 430], [(715, 434), (1195, 436)], LINES["right skyline"], [(1690, 497)], LINES["far skyline"]])
WALL = np.concatenate([LINES["left skyline"], LINES["valley wall"], [(790, 436)]])     # the left bank, before the ledge seen behind it
lid = lambda px, near: np.where(near & (px < 790), np.interp(px, *WALL.T), np.interp(px, *AIR.T))
for turn in range(6):
    px, row, deep = row_of(verts)
    line = lid(px, verts[:, 1] < 6.3)
    if turn < 5:
        low = (row - line).reshape(ROWS, COLS)
        low = np.where((deep.reshape(ROWS, COLS) > 1.5) & (verts[:, 1].reshape(ROWS, COLS) < 6.6), low, 1e9)
        k = low.argmin(0)
        c = np.arange(COLS)
        gap, crest, mid = low[k, c], deep.reshape(ROWS, COLS)[k, c], px.reshape(ROWS, COLS)[k, c]
        gap = np.where(((mid > -60) & (mid < 760)) | ((mid > 1205) & (mid < 1980)), np.clip(gap, 0, 60), 0)
        soft = lambda v: np.convolve(np.pad(v, 4, "edge"), np.ones(9) / 9, "valid")
        gap, crest = soft(gap), soft(crest)
        verts[:, 2] += (gap * crest / FILM.focal[239] * np.exp(-((deep.reshape(ROWS, COLS) - crest) / 0.35) ** 2)).ravel()
        px, row, deep = row_of(verts)
        line = lid(px, verts[:, 1] < 6.3)
    over = row < line
    verts[over, 2] = height_at(verts[over, :2], line[over])
faces = [(i * COLS + j, i * COLS + j + 1, (i + 1) * COLS + j + 1, (i + 1) * COLS + j) for i in range(ROWS - 1) for j in range(COLS - 1)]
add("Rock", verts, faces, ROCK, np.array([tuple(c) for c in colors]))


# ---- Driftwood, made from its two outlines: a ball that touches both lines of sight runs along the log.
def between(top, bottom, start, end, nose, tail, n):
    """Stations along a long thing from `start` (seen at pixel `nose`) to `end` meters deep (`tail`): pixels of the upper and the lower line, and the depth."""
    top, bottom, nose, tail = (np.asarray(v, float) for v in (top, bottom, nose, tail))
    way = (tail - nose) / np.linalg.norm(tail - nose)
    side = np.array([-way[1], way[0]])

    def line(p, u):
        x, y = (p - nose) @ way, (p - nose) @ side
        k = min(len(x) - 1, max(2, len(x) // 3))      # beyond the marks it goes on as its last third does
        first, last = np.polyfit(x[:k + 1], y[:k + 1], 1), np.polyfit(x[-k - 1:], y[-k - 1:], 1)
        smooth = np.polyval(np.polyfit(x, y, min(5, len(x) - 1)), u)
        return np.where(u < x[0], np.polyval(np.polyfit(x, y, min(5, len(x) - 1)), x[0]) + (u - x[0]) * first[0], np.where(u > x[-1], np.polyval(np.polyfit(x, y, min(5, len(x) - 1)), x[-1]) + (u - x[-1]) * last[0], smooth))

    def stations(first):
        u = np.linspace(first, (tail - nose) @ way, n)
        share = u / u[-1]
        deep = 1 / (1 / start + (1 / end - 1 / start) * share)       # straight in space
        return [nose + u[:, None] * way + line(p, u)[:, None] * side for p in (top, bottom)] + [deep]
    return stations, way, nose


def log(name, top, bottom, start, end, nose, tail, seed, blunt=0.35, rounds=96, rings=160):
    stations, way, tip = between(top, bottom, start, end, nose, tail, rings)
    first = 0.0
    for turn in range(5):
        T, B, deep = stations(first)
        c, r = [], []
        for t, b, d in zip(T, B, deep):
            e, u = FILM.ray(*t, 240)
            _, v = FILM.ray(*b, 240)
            u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
            m = (u + v) / np.linalg.norm(u + v)
            c.append(e + m * d / -(FILM.R[239].T @ m)[2])
            r.append(np.linalg.norm(c[-1] - e) * math.sin(0.5 * math.acos(min(1, u @ v))))
        c, r = np.array(c), np.array(r)
        along = np.gradient(c, axis=0)
        along /= np.linalg.norm(along, axis=1)[:, None]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        left = np.minimum(far, far[-1] - far) / (blunt * r)
        round_ = np.where(left < 1, np.sqrt(np.maximum(0, 1 - (1 - np.minimum(left, 1)) ** 2)), 1.0)
        vs = []
        for i in range(rings):
            side = np.cross(along[i], (0, 0, 1))
            side /= np.linalg.norm(side)
            up = np.cross(side, along[i])
            for j in range(rounds):
                f = 2 * math.pi * j / rounds
                p = Vector((far[i] * 1.2, seed * 7 + math.cos(f), math.sin(f)))
                groove = noise.noise(Vector((p.x * 1.2, p.y * 9, p.z * 9)))
                vs.append(c[i] + (side * math.cos(f) + up * math.sin(f)) * r[i] * max(round_[i], 0.02) * (1 + 0.02 * groove))
        px, row, _ = row_of(vs)
        first -= ((np.column_stack([px, row]) - tip) @ way).min()       # the near end shows where the film has it
    fs = [(i * rounds + j, (i + 1) * rounds + j, (i + 1) * rounds + (j + 1) % rounds, i * rounds + (j + 1) % rounds) for i in range(rings - 1) for j in range(rounds)]
    fs += [tuple(range(rounds)), tuple(range((rings - 1) * rounds, rings * rounds))[::-1]]
    add(name, vs, fs, WOOD, np.full((len(vs), 3), 0.08))
    print(f"{name}: {2 * SIZE * r[8]:.3f} to {2 * SIZE * r[-8]:.3f} m thick, {SIZE * far[-1]:.2f} m long as far as the picture goes")


L = LINES


def as_thick(top, thick, start, end, nose, tail):
    """The lower line of a log that hides behind another: as thick there as where it is seen."""
    top, nose, tail = np.array(top), np.array(nose, float), np.array(tail, float)
    way = (tail - nose) / np.linalg.norm(tail - nose)
    share = (top - nose) @ way / np.linalg.norm(tail - nose)
    deep = 1 / (1 / start + (1 / end - 1 / start) * share)
    return top + (thick * FILM.focal[239] / deep)[:, None] * np.array([-way[1], way[0]])

ORANGE = (2.83, 1.8, (1066, 798), (2080, 1040))
log("Orange log", L["orange top"], as_thick(L["orange top"], 0.37, *ORANGE), *ORANGE, 1, blunt=0.15)      # 0.37 m: its end, seen beside the red one
log("Red log", L["red top"], L["red bottom"], 2.5, 1.5, (1087, 865), (2080, 1140), 2)
log("Grey log", L["grey top"], np.concatenate([L["grey bottom"], L["grey bottom 2"]]), 4.5, 1.6, (1135, 548), (2060, 925), 3)
log("Far log", L["far top"], L["far bottom"], 4.0, 3.0, (1652, 590), (2080, 655), 4)

stations, _, _ = between(L["plank top"], L["plank bottom"], 3.65, 3.9, (690, 528), (1538, 491), 40)
T, B, deep = stations(0.0)
front = [[np.array(at(*q, d)) for q, d in zip(line, deep)] for line in (T, B)]
back = np.cross((0, 0, 1), front[0][-1] - front[0][0])
back *= 0.05 / np.linalg.norm(back)
back *= math.copysign(1, back[1])                                  # away from the camera
vs = [p for i in range(40) for p in (front[1][i], front[0][i], front[0][i] + back, front[1][i] + back)]
add("Plank", vs, [(4 * i + j, 4 * i + 4 + j, 4 * i + 4 + (j + 1) % 4, 4 * i + (j + 1) % 4) for i in range(39) for j in range(4)] + [(0, 1, 2, 3), (159, 158, 157, 156)], WOOD, np.full((160, 3), 0.04))
print(f"Plank: {SIZE * np.linalg.norm(front[0][20] - front[1][20]):.3f} m high, {SIZE * np.linalg.norm(front[0][-1] - front[0][0]):.2f} m long")

# ---- The boulders on the ledge: seen from the front each is its outline (columns, top, foot), and half as deep as wide.
for name, line, d, foot in (("Left boulder", L["left boulder"], 7.6, 415), ("Right boulder", L["right boulder"], 7.7, 445)):
    x0, x1 = line[:, 0].min(), line[:, 0].max()
    n, vs = 40, []
    order = line[np.argsort(line[:, 0])]
    half = 0.5 * (x1 - x0) * d / FILM.focal[239]
    for i in range(n + 1):
        px = x0 + (x1 - x0) * (0.5 - 0.5 * math.cos(math.pi * i / n))
        top = np.interp(px, *order.T)
        mid = 0.5 * (foot + top)
        for j in range(2 * n):
            f = math.pi * j / n
            p = np.array(at(px, mid - (foot - mid) * math.sin(f), d))
            vs.append(p + np.array([0, 0.5 * half * math.sin(math.pi * (i + 0.5) / (n + 1)) * math.cos(f), 0]))
    add(name, vs, [(i * 2 * n + j, (i + 1) * 2 * n + j, (i + 1) * 2 * n + (j + 1) % (2 * n), i * 2 * n + (j + 1) % (2 * n)) for i in range(n) for j in range(2 * n)], ROCK, np.ones((len(vs), 3)), ghost=True)

# ---- Everything wears the film, and what is far away is the film.
FILM.P *= SIZE
for o in list(S.collection.objects):
    if o.type == "MESH":
        o.data.transform(Matrix.Scale(SIZE, 4))
        FILM.on(o)
FILM.backdrop(900)
FILM.light()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
