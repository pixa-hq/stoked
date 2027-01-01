"""A hauler tips its load of soil, inside the film it was measured from. blender -b --python build_set.py -- set.blend

Everything that stands or drives in the picture is film (match/plates.py takes the film's own soil out, frame by frame).
What is modeled here stays out of sight: the ground, the wheels and the body of the hauler, which the soil lands on, is
held by, disappears behind and throws its shadow on. Meters; x runs back along the hauler, the near rear wheel stands
at 0, 0. The body, its hinge and its tilt in every frame were solved from the film (match/bed.json).
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "match"), os.path.join(HERE, "../../io/blender")]
from footage import Footage
from shape import FOOT, LOOSE, MID, floor, half_floor, half_rail, heap, rail, toe

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
F = Footage(os.path.join(HERE, "match/camera.json"))
F.start(1920)
F.film(os.path.join(HERE, os.environ.get("STOKED_DUMP_PLATES", "plates"), "####.png"))


def material(name, color, rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*color, 1), rough
    return m


def mesh(name, v, f, mat=None, parent=None):
    """`mat` is None for hidden shapes that show the film and catch our shadows."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, q)) for q in f])
    o = bpy.data.objects.new(name, me)
    o.parent = parent
    S.collection.objects.link(o)
    if mat:
        me.materials.append(mat)
    else:
        F.on(o, shaded=True)
    return o


def tube(rings, caps=True):
    """Faces between closed rings of points, each as long as the first. They look outward where the rings run counterclockwise, seen from the end they lead to."""
    n, m = len(rings[0]), len(rings)
    f = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(m - 1) for i in range(n)]
    if caps:
        f += [tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))]
    return [p for r in rings for p in r], f


def wheel(name, x, y0, y1, r=0.86):
    ring = lambda y, k: [(x + r * k * math.cos(t * math.tau / 40), y, r + r * k * math.sin(t * math.tau / 40)) for t in range(40)]
    mesh(name, *tube([ring(y1, 0.93), ring(y1 - 0.08, 1), ring(y0 + 0.08, 1), ring(y0, 0.93)]))


# ---- What the soil can touch besides the body.
for side, (a, b) in (("near", (0.0, 0.62)), ("far", (2.28, 2.9))):
    wheel(f"Wheel {side} middle", -1.72, a, b)
    wheel(f"Wheel {side} rear", 0.03, a, b)
box = lambda lo, hi: tube([[(x, lo[1], lo[2]), (x, hi[1], lo[2]), (x, hi[1], hi[2]), (x, lo[1], hi[2])] for x in (lo[0], hi[0])])
mesh("Rear frame", *box((-4.2, 0.75, 0.75), (0.7, 2.15, 1.15)))


def noise(x, y, size, seed):
    g = np.random.default_rng(seed).uniform(-1, 1, (256, 256))
    u, v = np.asarray(x) / size + 1000, np.asarray(y) / size + 1000
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    at = lambda p, q: g[p & 255, q & 255]
    return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b


def rough(x, y, size, octaves, seed):
    return sum(noise(x, y, size / 2 ** k, seed + k) / 2 ** k for k in range(octaves))


def solid(name, xs, ys, top, bottom, mat=None, parent=None):
    """Closed block between two height fields; dropped where they meet."""
    n, m = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    a, b = np.maximum(top(X, Y), bottom(X, Y) + 0.02), bottom(X, Y)
    v = np.concatenate([np.stack([X, Y, a], -1).reshape(-1, 3), np.stack([X, Y, b], -1).reshape(-1, 3)])
    at = lambda i, j: i * m + j
    f = []
    for i in range(n - 1):
        for j in range(m - 1):
            q = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
            f += [q, tuple(k + n * m for k in q[::-1])]
    edge = [at(i, 0) for i in range(n)] + [at(n - 1, j) for j in range(1, m)] + [at(i, m - 1) for i in range(n - 2, -1, -1)] + [at(0, j) for j in range(m - 2, 0, -1)]
    f += [(q, p, p + n * m, q + n * m) for p, q in zip(edge, edge[1:] + edge[:1])]
    return mesh(name, v, f, mat, parent)


def ground(name, xs, ys):
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    n, m = X.shape
    i = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    near = np.exp(-((X - 2) ** 2 + Y ** 2) / 60)
    Z = near * np.clip(np.minimum(np.minimum(X - xs[0], xs[-1] - X), np.minimum(Y - ys[0], ys[-1] - Y)), 0, 1) * (0.035 * rough(X, Y, 1.6, 4, 1) + 0.02 * rough(X, Y, 0.3, 2, 9))
    mesh(name, np.stack([X, Y, Z], -1).reshape(-1, 3), np.stack([i, i + m, i + m + 1, i + 1], -1))


# The whole picture lies on it: the camera looks down everywhere.
ground("Ground", np.arange(-6, 12.01, 0.06), np.arange(-7, 9.01, 0.06))
# Lapped a little under the edge of the fine piece, so that no gap shows between them.
R, LAP = ((-5.9, 11.9), (-6.9, 8.9)), -0.03
far = [(-400, -400, 0), (600, -400, 0), (600, 600, 0), (-400, 600, 0), (R[0][0], R[1][0], LAP), (R[0][1], R[1][0], LAP), (R[0][1], R[1][1], LAP), (R[0][0], R[1][1], LAP)]
mesh("Ground far", far, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
solid("Old pile", np.linspace(5.0, 10.8, 60), np.linspace(2.0, 8.2, 60), lambda x, y: 0.95 * np.exp(-((x - 8.2) / 1.7) ** 2 - ((y - 5.4) / 1.6) ** 2) * (1 + 0.3 * rough(x, y, 0.9, 5, 50)) - 0.06, lambda x, y: 0 * x - 0.3)

# ---- The body. Its axes: x to the tail, y to the far side, z up from the floor; 0, 0, 0 is the hinge.
bed = bpy.data.objects.new("Pin", None)
S.collection.objects.link(bed)
B = json.load(open(os.path.join(HERE, "match/bed.json")))
still = Matrix.Translation(B["hinge"]) @ Matrix(B["axes"]).to_4x4()
bed.rotation_mode = "QUATERNION"
for f, t in enumerate(B["tilt"], 1):
    m = still @ Matrix.Rotation(t, 4, "Y")
    bed.location, bed.rotation_quaternion = m.translation, m.to_quaternion()
    bed.keyframe_insert("location", frame=f)
    bed.keyframe_insert("rotation_quaternion", frame=f)

T = 0.16                                   # what stops soil must be thicker than two cells
X0, X1 = -4.36, 1.05


def inner(x, z):
    """Half the width inside at height z."""
    k = (z - floor(x)) / (rail(x) - floor(x))
    return half_floor(x) + (half_rail(x) - half_floor(x)) * k - T


def trough(x):
    r, f, hr, hf = rail(x), floor(x), half_rail(x), half_floor(x)
    return [(x, MID - hr, r), (x, MID - hf, f), (x, MID + hf, f), (x, MID + hr, r), (x, MID + hr - T, r), (x, MID + inner(x, f + T), f + T), (x, MID - inner(x, f + T), f + T), (x, MID - hr + T, r)]


xs = np.linspace(X0, X1, 24)
mesh("Body", *tube([trough(x) for x in xs]), None, bed)
gate = lambda x: [(x, MID - half_floor(X0), floor(X0)), (x, MID + half_floor(X0), floor(X0)), (x, MID + half_rail(X0), rail(X0)), (x, MID - half_rail(X0), rail(X0))]
mesh("Front", *tube([gate(X0), gate(X0 + T)]), None, bed)
lip = lambda dx, dz: [(-4.30 + dx, MID - 1.40, 1.5 + dz), (-4.27 + dx, MID - 1.42, 1.83 + dz), (-4.70 + dx, MID - 0.84, 2.21 + dz), (-4.70 + dx, MID + 0.84, 2.21 + dz), (-4.27 + dx, MID + 1.42, 1.83 + dz), (-4.30 + dx, MID + 1.40, 1.5 + dz)]
mesh("Canopy", *tube([lip(0.06, -0.02), lip(-0.06, 0.0)]), None, bed)
# Its inside is never clean in the film, so it is painted: steel under a skin of soil.
liner = []
for x in xs[1:]:
    h, g = rail(x) - 0.015, floor(x) + T + 0.006
    liner.append([(x, MID - inner(x, h) + 0.006, h), (x, MID - inner(x, g) + 0.006, g), (x, MID + inner(x, g) - 0.006, g), (x, MID + inner(x, h) - 0.006, h)])
v = [p for r in liner for p in r]
o = mesh("Liner", v, [(k * 4 + i, k * 4 + i + 1, k * 4 + i + 5, k * 4 + i + 4) for k in range(len(liner) - 1) for i in range(3)], material("Worn steel", (0.13, 0.083, 0.055)), bed)
o["stoked_ignore"] = True

# ---- The load, as high as in the film, and the crumbs at its foot, down to the lip.
def pile(name, xs, m, below, above, mat):
    n, v = len(xs), []
    for low in (False, True):
        for x in xs:
            for s in np.linspace(-1, 1, m):
                bottom = below(x, s)
                z = bottom if low else max(above(x, s), bottom + 0.002)
                v.append((x, MID + s * (min(inner(x, max(z, floor(x) + T + 0.03)), half_rail(x) - T) - 0.03), z))
    at = lambda i, j: i * m + j
    f = []
    for i in range(n - 1):
        for j in range(m - 1):
            q = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
            f += [q, tuple(k + n * m for k in q[::-1])]
    edge = [at(i, 0) for i in range(n)] + [at(n - 1, j) for j in range(1, m)] + [at(i, m - 1) for i in range(n - 2, -1, -1)] + [at(0, j) for j in range(m - 2, 0, -1)]
    f += [(q, p, p + n * m, q + n * m) for p, q in zip(edge, edge[1:] + edge[:1])]
    mesh(name, v, f, mat, bed)


bottom = lambda x, s: floor(x) + T + 0.03
top = lambda x, s: max(heap(x, s) + 0.05 * float(rough(np.array(x), np.array(s * 1.2), 0.8, 4, 40)) * (1 - s ** 2), bottom(x, s) + 0.05)
END = FOOT[-1][0]
soil = material("Soil", (0.06, 0.035, 0.025), 1)
pile("Load", np.linspace(X0 + T + 0.03, END, 80), 44, bottom, top, soil)
pile("Toe", np.linspace(LOOSE[0], LOOSE[1], 40), 44, lambda x, s: top(x, s) + 0.02 if x < END + 0.02 else bottom(x, s), lambda x, s: toe(x, s) + 0.02 * float(rough(np.array(x), np.array(s * 1.2), 0.3, 3, 41)), soil)

# ---- Light, as measured in the film.
l = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
l.data.energy, l.data.angle, l.data.color = 10.5, math.radians(0.53), (1, 0.93, 0.84)
l.rotation_euler = Vector((-0.477, -0.815, 0.33)).to_track_quat("Z", "Y").to_euler()
S.collection.objects.link(l)
w = bpy.data.worlds.new("World")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.68, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.075
S.world = w
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
