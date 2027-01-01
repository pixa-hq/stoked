"""Office tower implosion, rebuilt from the film named in REFERENCE.md.
Blender -b --factory-startup --python build_set.py -- set.blend

The film's 720 x 720 crop (from row 270) is the picture. The tower's near corner is the origin, the camera
looks along +Y from 215 m, 8.6 film pixels per meter at the tower. `at(px, py, d)` turns a film pixel
into a point d meters away. Everything under Tower is convex, so `fracture` can cut and glue it.
"""
import math
import random
import sys

import bmesh
import bpy
from mathutils import Vector, noise

random.seed(5)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end, S.render.fps = 1, 168, 24
S.render.resolution_x = S.render.resolution_y = 1080
F, D, CX, CZ, HORIZON = 1850.0, 215.0, 3.6, 7.2, 850.0
ROLL = math.radians(2.6)                  # the phone was held crooked


def at(px, py, d):
    dx, dy = px - 360, py - 630
    px, py = 360 + dx * math.cos(ROLL) + dy * math.sin(ROLL), 630 - dx * math.sin(ROLL) + dy * math.cos(ROLL)
    return Vector((CX + (px - 360) * d / F, d - D, CZ + (HORIZON - py) * d / F))


def mat(name, color, rough=0.8, metal=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    return m


PAINT = mat("painted", (1, 1, 1), 0.95)
_a = PAINT.node_tree.nodes.new("ShaderNodeAttribute")
_a.attribute_name = "paint"
PAINT.node_tree.links.new(_a.outputs["Color"], next(n for n in PAINT.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
CONCRETE = mat("concrete", (0.33, 0.31, 0.28), 0.95)
WHITES = [mat(f"white {i}", c, 0.7) for i, c in enumerate(((0.74, 0.74, 0.73), (0.69, 0.69, 0.67), (0.77, 0.77, 0.77), (0.63, 0.62, 0.59)))]
GLASS = [mat(f"glass {i}", c, r) for i, (c, r) in enumerate((((0.012, 0.013, 0.015), 0.16), ((0.02, 0.021, 0.023), 0.22), ((0.035, 0.036, 0.038), 0.3), ((0.008, 0.008, 0.009), 0.5)))]
BLIND, BOARD = mat("blind", (0.42, 0.42, 0.40), 0.8), mat("board", (0.55, 0.33, 0.06), 0.8)
RIBS = [mat(f"rib {i}", c, 0.55) for i, c in enumerate(((0.50, 0.50, 0.48), (0.45, 0.45, 0.44), (0.53, 0.53, 0.52)))]
INK, SIGN, REDSIGN, TEALSIGN = mat("ink", (0.02, 0.035, 0.035), 0.5), mat("sign", (0.78, 0.79, 0.78), 0.6), mat("red sign", (0.45, 0.03, 0.04), 0.6), mat("teal sign", (0.05, 0.36, 0.30), 0.6)
STEEL, DARK = mat("steel", (0.16, 0.16, 0.155), 0.6, 0.3), mat("dark", (0.02, 0.02, 0.021), 0.8)

TOWER = bpy.data.objects.new("Tower", None)
S.collection.objects.link(TOWER)


def add(name, verts, faces, m, parent=None, ghost=False, colors=None):
    c = sum((Vector(v) for v in verts), Vector()) / len(verts)
    me = bpy.data.meshes.new(name)
    me.from_pydata([Vector(v) - c for v in verts], [], faces)
    me.materials.append(m)
    if colors:
        a = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        for i, k in enumerate(colors):
            a.data[i].color = (*k, 1)
    o = bpy.data.objects.new(name, me)
    o.location, o.parent = c, parent
    if ghost:
        o["stoked_ignore"] = True
    S.collection.objects.link(o)
    return o


def prism(name, plan, z0, z1, m, parent=TOWER):
    """A convex outline, counterclockwise from above, pulled up."""
    n = len(plan)
    v = [(x, y, z0) for x, y in plan] + [(x, y, z1) for x, y in plan]
    return add(name, v, [tuple(reversed(range(n))), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)], m, parent)


def strip(p, q, a, b, near, far):
    """Outline of a bar along wall p-q (meters a to b from p), from `near` to `far` meters outside it."""
    p, q = Vector(p), Vector(q)
    u = (q - p).normalized()
    out = Vector((u.y, -u.x))
    return [tuple(p + u * s + out * t) for s, t in ((a, far), (b, far), (b, near), (a, near))]


class Heap:
    """Many small shapes in one painted mesh."""

    def __init__(self):
        self.v, self.f, self.c = [], [], []

    def shape(self, verts, faces, color):
        n = len(self.v)
        self.v += verts
        self.f += [tuple(i + n for i in f) for f in faces]
        self.c += [color] * len(verts)

    def box(self, lo, hi, color):
        v = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
        self.shape(v, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], color)

    def beam(self, a, b, w, color):
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        u = d.cross(Vector((0.31, 0.87, 0.38))).normalized() * w / 2
        t = d.cross(u)
        v = [tuple(e + p * u + q * t) for e in (a, b) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.shape(v, [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)], color)

    def chunk(self, p, r, color):
        e = Vector([random.uniform(-3, 3) for _ in range(3)])
        k = [Vector((x * random.uniform(.6, 1.1), y * random.uniform(.5, 1), z * random.uniform(.25, .7))) * r for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        from mathutils import Euler
        m = Euler(e).to_matrix()
        self.shape([tuple(Vector(p) + m @ q) for q in k], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], color)

    def blob(self, p, r, color, n=10, turn=0.0):
        """Ellipsoid with radii r."""
        v, f = [], []
        for i in range(n + 1):
            for j in range(n):
                a, b = math.pi * i / n, 2 * math.pi * j / n
                x = Vector((r[0] * math.sin(a) * math.cos(b), r[1] * math.sin(a) * math.sin(b), r[2] * math.cos(a)))
                v.append((p[0] + x.x * math.cos(turn) - x.z * math.sin(turn), p[1] + x.y, p[2] + x.x * math.sin(turn) + x.z * math.cos(turn)))
        for i in range(n):
            for j in range(n):
                f.append((i * n + j, i * n + n + j, i * n + n + (j + 1) % n, i * n + (j + 1) % n))
        self.shape(v, f, color)

    def done(self, name):
        add(name, self.v, self.f, PAINT, ghost=True, colors=self.c)


def near(c, k=0.12):
    s = 1 + random.uniform(-k, k)
    return tuple(max(0, x * s) for x in c)


# ---- The tower. Main outline and the wing left of the bend, both convex, sharing the edge B-K.
C, R, Q, K, B, L = (0, 0), (17.4, 10.5), (12, 28), (-9, 28), (-12.5, 8.6), (-19.8, 11.0)
MAIN, WING = [C, R, Q, K, B], [B, K, L]
GROUND, STOREY, FLOORS, SLAB, CROWN = 3.0, 3.4, 12, 0.3, 6.8
TOP = GROUND + FLOORS * STOREY
WALLS = [(C, R), (R, Q), (Q, K), (K, L), (L, B), (B, C)]
COLUMNS = [(0.4, 2.6), (6.2, 5.6), (12.0, 9.2), (14.6, 12.2), (-5.4, 6.2), (-10.8, 10.4), (12.4, 18.5), (10.4, 26), (3.2, 26), (-4, 26), (-8.2, 26), (-9.6, 18.5), (-18.1, 11.4)]
CORE = [((-3.0, 12.0), (7.0, 12.3)), ((-3.0, 20.7), (7.0, 21.0)), ((-3.0, 12.3), (-2.7, 20.7)), ((6.7, 12.3), (7.0, 20.7)), ((1.85, 12.3), (2.15, 20.7))]
for k in range(FLOORS + 1):
    z0 = 0 if k == 0 else GROUND + (k - 1) * STOREY
    z1 = GROUND + k * STOREY
    prism(f"Slab.{k}", MAIN, z1 - SLAB, z1, CONCRETE)
    prism(f"WingSlab.{k}", WING, z1 - SLAB, z1, CONCRETE)
    for i, (x, y) in enumerate(COLUMNS):
        prism(f"Column.{k}.{i}", [(x - .35, y - .35), (x + .35, y - .35), (x + .35, y + .35), (x - .35, y + .35)], z0, z1 - SLAB, CONCRETE)
    for i, ((x0, y0), (x1, y1)) in enumerate(CORE):
        prism(f"Core.{k}.{i}", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1 - SLAB, CONCRETE)
    if k == 0:
        continue
    odd = {2: .5, 5: .3, 9: .3}.get(k, 0.0)
    for w, (p, q) in enumerate(WALLS):
        size = (Vector(q) - Vector(p)).length
        # White panels hang on the edge of the slab below, dark windows stand on it, set back.
        n = max(1, round(size / 6.2))
        for i in range(n):
            a, b = size * i / n + (0.03 if i else 0), size * (i + 1) / n - (0.03 if i < n - 1 else 0)
            prism(f"Panel.{k}.{w}.{i}", strip(p, q, a, b, 0, 0.22), z0 - SLAB, z0 + 1.36, random.choice(WHITES[:3] if random.random() < .9 else WHITES))
        n = max(1, round(size / 1.25))
        for i in range(n):
            a, b = size * i / n + 0.035, size * (i + 1) / n - 0.035
            m = BLIND if random.random() < odd * .55 and w in (0, 5) else random.choice(GLASS)
            if k == 9 and w == 0 and i == n - 1:
                m = BOARD
            prism(f"Pane.{k}.{w}.{i}", strip(p, q, a, b, -0.24, -0.12), z0, z1 - SLAB, m)
# Crown: ribbed metal standing on the roof slab and hanging over its edge.
for w, (p, q) in enumerate(WALLS):
    size = (Vector(q) - Vector(p)).length
    n = max(1, round(size / 1.02))
    for i in range(n):
        a, b = size * i / n + 0.03, size * (i + 1) / n - 0.03
        prism(f"Rib.{w}.{i}", strip(p, q, a, b, 0, 0.3 + 0.05 * (i % 2)), TOP - SLAB - 0.55, TOP + CROWN - 0.55, random.choice(RIBS))
for w, (p, q) in enumerate(WALLS):         # the wall the ribs hang on
    size = (Vector(q) - Vector(p)).length
    prism(f"Parapet.{w}", strip(p, q, 0, size, -0.3, 0), TOP, TOP + CROWN - 0.7, CONCRETE)
prism("Attic", [(-3, 12), (7, 12), (7, 21), (-3, 21)], TOP, TOP + CROWN - 1.2, CONCRETE)

# Signs: letters built from strokes on a 4 x 6 grid; an invented name.
FONT = {"H": ["0006", "3036", "0333"], "A": ["0006", "3036", "0636", "0333"], "R": ["0006", "0636", "3336", "0333", "2030"], "B": ["0006", "0636", "0030", "0333", "3036"], "O": ["0006", "3036", "0636", "0030"], "U": ["0006", "3036", "0030"],
        "N": ["0006", "3036", "0636"], "E": ["0006", "0636", "0333", "0030"], "I": ["1016"], "L": ["0006", "0030"], "C": ["0006", "0636", "0030"], "T": ["0636", "1016"], "S": ["0636", "0306", "0333", "3033", "0030"], "D": ["0006", "3036", "0636", "0030"]}


def word(text, p, q, start, z, h, m, out):
    u = h / 6
    x = start
    for ch in text:
        for i, s in enumerate(FONT[ch]):
            x0, y0, x1, y1 = (int(c) for c in s)
            t = 0.72 * u
            prism(f"Letter.{text}.{x:.1f}.{i}", strip(p, q, x + x0 * u - t / 2, x + x1 * u + t / 2, out, out + 0.12), z + y0 * u - t / 2, z + y1 * u + t / 2, m)
        x += u * (2.4 if ch == "I" else 4.6)
    return x


def plate(name, p, q, a, b, z0, z1, m, out=0.35):
    prism(name, strip(p, q, a, b, out, out + 0.06), z0, z1, m)


LW, RW = (B, C), (C, R)      # read left to right from the camera
word("BEACON", *LW, 1.8, TOP + 1.3, 2.3, INK, 0.35)
plate("SignA", *LW, 5.6, 11.6, TOP + 4.1, TOP + 5.3, SIGN)
word("SOLENT", *LW, 6.0, TOP + 4.45, 0.62, INK, 0.41)
plate("SignB", *RW, 4.2, 13.2, TOP + 3.2, TOP + 5.2, SIGN)
word("SOLENT", *RW, 4.8, TOP + 3.85, 0.95, INK, 0.41)
plate("SignBar", *RW, 4.8, 10.8, TOP + 3.38, TOP + 3.6, TEALSIGN, 0.41)
plate("SignC", *RW, 5.4, 12.0, TOP + 1.3, TOP + 2.9, SIGN)
word("TIDE", *RW, 6.0, TOP + 1.75, 0.8, TEALSIGN, 0.41)
plate("SignD", *RW, 7.6, 10.0, TOP + 0.15, TOP + 1.05, REDSIGN)

# Roof steel: rides on the attic. Bars are convex, so they fall with it.
ROOF = TOP + CROWN - 1.2


def bar(name, a, b, w, m=STEEL):
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    u = d.cross(Vector((0, 1, 0)) if abs(d.y) < .9 else Vector((1, 0, 0))).normalized() * w / 2
    t = d.cross(u)
    v = [e + p * u + q * t for e in (a, b) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    add(name, v, [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)], m, TOWER)


LX, LY = [-3 + 1.4 * i for i in range(8)], (12.5, 16.4, 20.3)
for j, y in enumerate(LY):
    for i, x in enumerate(LX):
        bar(f"Post.{i}.{j}", (x, y, ROOF), (x, y, ROOF + 5.6), .14)
        if i:
            for h in (2.6, 4.1, 5.6):
                bar(f"Rail.{i}.{j}.{h}", (LX[i - 1], y, ROOF + h), (x, y, ROOF + h), .12)
            for h in (2.6, 4.1):
                e = (i + j) % 2
                bar(f"Brace.{i}.{j}.{h}", (LX[i - 1], y, ROOF + h + 1.5 * e), (x, y, ROOF + h + 1.5 * (1 - e)), .09)
prism("Mast", [(2.9, 16), (3.1, 16), (3.1, 16.2), (2.9, 16.2)], ROOF, ROOF + 12.5, STEEL)
for i in range(6):
    x = -2.4 + i * 1.5
    prism(f"Plant.{i}", [(x, 13), (x + 1.1, 13), (x + 1.1, 14.6), (x, 14.6)], ROOF, ROOF + random.uniform(1.2, 3.4), random.choice([STEEL, RIBS[1], CONCRETE]))

# ---- The site. A plain block the pieces land on, just under the visible, uneven ground.
add("Ground", [(x, y, z) for z in (-6, 0) for y in (-230, 500) for x in (-400, 400)], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], CONCRETE)
DIRT, GRAVEL, BRICK, WOOD = (0.15, 0.125, 0.10), (0.27, 0.225, 0.175), (0.19, 0.125, 0.095), (0.30, 0.215, 0.13)


def fbm(x, y, z=0.0, o=5):
    return noise.fractal(Vector((x, y, z)), 0.9, 2.0, o) * .8


v, c, f, nx, ny = [], [], [], 220, 170
for j in range(ny):
    for i in range(nx):
        x, y = -75 + 150 * i / (nx - 1), -165 + 190 * j / (ny - 1)
        h = 0.05 + 0.35 * max(0, fbm(x * .12, y * .12) + .4) + 0.12 * abs(fbm(x * .7, y * .7, 3))
        # Nothing may stand above the ground where the tower is.
        if y > -6 and -24 < x < 24:
            h = 0.02
        v.append((x, y, h))
        k = 0.75 + 0.5 * fbm(x * .5, y * .5, 7) + 0.25 * fbm(x * 2, y * 2, 9)
        t = min(1, max(0, 0.5 + 0.9 * fbm(x * .08, y * .08, 5)))
        c.append(tuple(max(.02, (a + (b - a) * t) * k) for a, b in zip(DIRT, GRAVEL)))
f = [(j * nx + i, j * nx + i + 1, j * nx + nx + i + 1, j * nx + nx + i) for j in range(ny - 1) for i in range(nx - 1)]
add("Dirt", v, f, PAINT, ghost=True, colors=c)
junk = Heap()
for _ in range(26000):
    y = -160 + 150 * random.random() ** .8
    x = random.gauss(0, 1) * 30
    r = 0.05 + 0.30 * random.random() ** 7
    junk.chunk((x, y, 0.25 + r * .3), r, near(random.choice((GRAVEL, GRAVEL, DIRT, BRICK, (0.42, 0.41, 0.39))), .3))
top = at(505, 886, 150)
for _ in range(26000):                         # the heap right of the tower
    a, s = random.uniform(0, 2 * math.pi), random.random() ** .55
    x, y = top.x + 10.5 * s * math.cos(a) + 1.5, top.y + 7 * s * math.sin(a)
    z = top.z * max(0, 1 - s) * (1 + .25 * fbm(x * .6, y * .6)) + .05
    r = 0.07 + 0.40 * random.random() ** 6
    junk.chunk((x, y, z), r, near(random.choice((GRAVEL, GRAVEL, (0.40, 0.37, 0.32), (0.26, 0.23, 0.19), BRICK)), .3))
for _ in range(5200):                          # broken wall at the left
    p = at(random.gauss(95, 26), 925, random.uniform(108, 140))
    junk.chunk((p.x, p.y, random.random() ** 2.2 * 2.2), 0.08 + .4 * random.random() ** 6, near(random.choice((GRAVEL, DIRT, BRICK)), .3))
for i in range(26):                            # stacks of salvaged timber and pallets
    p = at(random.uniform(125, 345), 930, random.uniform(108, 135))
    w, h = random.uniform(1.0, 2.6), random.uniform(.6, 1.9)
    base = random.choice((WOOD, BRICK, (0.33, 0.28, 0.22), (0.19, 0.15, 0.12)))
    for k in range(int(h / .16)):
        junk.box((p.x - w / 2 + random.uniform(-.06, .06), p.y - .6, .1 + k * .16), (p.x + w / 2 + random.uniform(-.06, .06), p.y + .6, .22 + k * .16), near(base, .25))
for x0, x1, d in ((-400, 400, 104),):           # site fence
    for i in range(46):
        p = at(-60 + i * 19, 960, d)
        junk.beam((p.x, p.y, 0), (p.x, p.y, 1.5), .05, (.3, .3, .3))
    junk.beam((-26, d - D, 1.5), (30, d - D, 1.5), .05, (.3, .3, .3))
W = (.62, .62, .60)
for i in range(8):
    p = at(178 + i * 17, 925, 196)
    for k in range(6):
        t0, t1 = math.pi / 2 * k / 6, math.pi / 2 * (k + 1) / 6
        junk.beam((p.x + 1.9 * math.sin(t0), p.y, 2.9 * math.cos(t0)), (p.x + 1.9 * math.sin(t1), p.y, 2.9 * math.cos(t1)), .13, (.10, .10, .10))
    junk.box((p.x - .1, p.y + .4, .1), (p.x + 1.7, p.y + .5, 1.2 + random.random()), near(W, .2))
a, b = at(150, 930, 190), at(345, 930, 190)
junk.box((a.x, a.y, 0), (b.x, a.y + .4, .9), (.42, .41, .38))
p = at(335, 905, 188)
junk.box((p.x - .9, p.y, 0), (p.x + .9, p.y + 1.2, 3.1), (.40, .38, .34))
junk.box((p.x - .5, p.y - .05, 0), (p.x + .4, p.y, 2.4), (.13, .06, .045))
for i in range(700):                           # weeds, reinforcing bars and planks poking out
    p = Vector((random.gauss(0, 22), random.uniform(-110, -25), .2))
    q = p + Vector((random.uniform(-1, 1), random.uniform(-.4, .4), random.uniform(.1, .9))) * random.uniform(.4, 2)
    junk.beam(p, q, random.choice((.03, .04, .12)), near(random.choice((WOOD, (.08, .06, .05), (.10, .10, .04))), .3))
junk.done("Rubble")

# ---- The town.
town = Heap()


def block(px0, px1, py, d, deep, color):
    a, b = at(px0, py, d), at(px1, py, d)
    town.box((a.x, a.y, 0), (b.x, a.y + deep, a.z), color)
    return a, b


def windows(a, b, step, wide, high, sill, color, bottom=3.0, out=.06):
    n = max(1, int((b.x - a.x) / step))
    z = bottom
    while z + sill + high < a.z - .5:
        for i in range(n):
            x = a.x + (b.x - a.x) * (i + .5) / n
            town.box((x - wide / 2, a.y - out, z + sill), (x + wide / 2, a.y + .1, z + sill + high), near(color, .5))
        z += 3.3


def balconies(a, b, color, rail):
    z = 3.0
    while z < a.z - 1:
        town.box((a.x + .3, a.y - .05, z + .3), (b.x - .3, a.y + .2, z + 2.6), (.025, .027, .03))
        town.box((a.x - .3, a.y - 1.4, z), (b.x + .3, a.y, z + .25), color)
        town.box((a.x - .2, a.y - 1.4, z + .25), (b.x + .2, a.y - 1.34, z + 1.0), rail)
        for i in range(5):
            x = a.x + (b.x - a.x) * i / 4
            town.box((x - .12, a.y - 1.3, z), (x + .12, a.y, z + 3.2), color)
        z += 3.2


a, b = block(130, 167, 705, 300, 20, (0.045, 0.04, 0.038))
windows(a, b, 2.2, 1.9, .9, .9, (.02, .02, .022))
a, b = block(134, 166, 768, 285, 5, (0.30, 0.29, 0.28))
for i in range(9):
    x = a.x + (b.x - a.x) * i / 8
    town.box((x - .14, a.y - .4, 0), (x + .14, a.y, a.z), (.55, .54, .52))
a, b = block(76, 126, 834, 240, 14, (0.12, 0.03, 0.028))
windows(a, b, 3.0, 2.2, 1.2, .8, (.03, .03, .03))
a, b = block(70, 128, 862, 200, 10, (0.28, 0.24, 0.22))
windows(a, b, 2.6, 1.8, 1.2, .9, (.03, .03, .035), 1.0)
a, b = block(440, 485, 810, 280, 14, (0.16, 0.16, 0.16))
balconies(a, b, (0.27, 0.27, 0.27), (0.13, 0.14, 0.145))
a, b = block(530, 604, 806, 300, 16, (0.15, 0.15, 0.15))
balconies(a, b, (0.24, 0.235, 0.23), (0.10, 0.105, 0.11))
a, b = block(604, 626, 780, 310, 16, (0.24, 0.36, 0.48))
a, b = block(624, 655, 774, 305, 16, (0.55, 0.57, 0.58))
windows(a, b, 1.9, 1.0, 1.4, .8, (.05, .06, .07))
a, b = block(650, 790, 768, 230, 20, (0.47, 0.44, 0.38))
windows(a, b, 2.6, 1.0, 1.5, .8, (.04, .04, .045))
a, b = block(566, 645, 864, 210, 12, (0.11, 0.022, 0.022))
a, b = block(524, 634, 882, 190, 14, (0.30, 0.30, 0.29))
a, b = block(655, 800, 905, 150, 3, (0.012, 0.028, 0.045))
for i in range(60):                            # low roofs and trees along the horizon
    p = at(random.uniform(-60, 800), random.uniform(858, 876), random.uniform(330, 440))
    w = random.uniform(4, 14)
    town.box((p.x - w, p.y, 0), (p.x + w, p.y + 8, max(2.0, p.z)), near((0.20, 0.20, 0.20), .5))
# Near tower block at the left edge: white frame, windows over teal panels.
d, right, y = 75, at(52, 0, 75).x, 75 - D
h = at(0, 262, d).z
town.box((right - .75, y, 0), (right, y + .9, h), (.70, .70, .69))
town.box((right - 14, y + .5, 0), (right - .75, y + .9, h), (.05, .05, .055))
town.box((right - 14, y - .1, h - 1.2), (right, y + .9, h), (.72, .72, .71))
town.box((right - 9, y + 3, h), (right - 1.6, y + 9, h + 3.1), (.60, .56, .47))
z = h - 1.2
while z > 5:
    town.box((right - 14, y + .2, z - 3.3), (right - .75, y + .5, z - 1.9), near((.012, .055, .065), .1))
    town.box((right - 14, y + .1, z - 1.95), (right - .75, y + .5, z - 1.8), (.62, .62, .6))
    for i in range(10):
        x = right - .8 - i * .62
        town.box((x - .04, y + .15, z - 1.8), (x + .04, y + .5, z), (.55, .55, .54))
        if random.random() < .5:
            town.box((x - .55, y + .42, z - 1.7), (x - .1, y + .5, z - random.uniform(.1, .9)), near((.35, .35, .33), .3))
    z -= 3.3
d = 68
a, b = at(-60, 778, d), at(79, 778, d)
town.box((a.x, a.y, a.z - 1.0), (b.x, a.y + 2, a.z), (.62, .62, .60))
town.box((a.x, a.y + .6, a.z - 3.6), (b.x - .2, a.y + 2, a.z - 1), (.02, .02, .022))
town.box((a.x, a.y, 1.0), (b.x, a.y + 2, a.z - 3.6), (.55, .54, .51))
town.box((a.x, a.y + .2, 0), (b.x - .2, a.y + 9, 1.0), (.16, .07, .05))
for i in range(9):
    x = b.x - .15 - i * .75
    town.box((x - .05, a.y + .2, a.z - 3.6), (x + .05, a.y + .4, a.z - 1), (.5, .5, .49))
for k in range(4):
    town.box((a.x, a.y - .5, a.z - 3.5 + k * .28), (b.x + .1, a.y - .46, a.z - 3.45 + k * .28), (.1, .1, .1))
for i in range(12):
    town.beam((b.x + .1 - i * .7, a.y, a.z), (b.x + .1 - i * .7, a.y, a.z + 1), .04, (.12, .12, .12))
town.beam((b.x + .1, a.y, a.z + 1), (a.x, a.y, a.z + 1), .05, (.12, .12, .12))
# Lamp posts and the crane.
for px, py, d, s in ((421, 819, 150, 1), (126, 770, 130, -1)):
    p = at(px, py, d)
    town.beam((p.x, p.y, 0), p, .16, (.33, .33, .33))
    town.beam(p, (p.x + 1.9 * s, p.y, p.z + .25), .11, (.33, .33, .33))
    town.box((p.x + 1.9 * s - .4, p.y - .15, p.z + .12), (p.x + 1.9 * s + .4, p.y + .15, p.z + .3), (.55, .55, .55))
TEAL = (.07, .20, .18)
foot, tip = at(464, 782, 330), at(541, 612, 330)
u = (tip - foot).normalized()
side = Vector((-u.z, 0, u.x)) * .75
n = 24
for i in range(n):
    p, q = foot.lerp(tip, i / n), foot.lerp(tip, (i + 1) / n)
    s0, s1 = side * (1 - .5 * i / n), side * (1 - .5 * (i + 1) / n)
    for g in (-1, 1):
        town.beam(p + s0 * g, q + s1 * g, .17, TEAL)
    town.beam(p + s0 * (1 if i % 2 else -1), q + s1 * (-1 if i % 2 else 1), .11, TEAL)
town.beam(foot, (foot.x, foot.y, 0), 1.0, TEAL)
town.beam(tip, at(541, 660, 330), .08, (.1, .1, .1))
town.beam(at(490, 658, 330), tip, .1, (.15, .2, .2))
town.done("Town")

# ---- Foreground: a tree at the right, people and a truck rail at the bottom edge.
tree = Heap()


def leaf(c):
    a = Vector([random.uniform(-1, 1) for _ in range(3)]).normalized()
    b = a.cross(Vector([random.uniform(-1, 1) for _ in range(3)])).normalized()
    r = random.uniform(.035, .075)
    tree.shape([tuple(c + a * r), tuple(c + b * r * .6 + a * r * .2), tuple(c - a * r), tuple(c - b * r * .6 + a * r * .2)], [(0, 1, 2, 3)],
               near(random.choice(((.055, .065, .02), (.035, .045, .015), (.10, .075, .022), (.075, .045, .02))), .35))


def twig(p, d, length, w, depth):
    """Bends a little at every joint, droops, and carries leaves only near its end."""
    n = 5
    for i in range(n):
        q = p + d * length / n
        tree.beam(p, q, w * (1 - .12 * i), near((.03, .025, .02), .2))
        if depth == 0:
            for _ in range(5):
                leaf(q + Vector([random.gauss(0, .055) for _ in range(3)]))
        elif i:
            for _ in range(random.choice((1, 2))):
                e = (d + Vector((random.uniform(-.5, .3), random.uniform(-.7, .7), random.uniform(-.9, .8)))).normalized()
                twig(q, e, length * random.uniform(.3, .55), w * .55, depth - 1)
        d = (d + Vector((random.uniform(-.2, .1), random.uniform(-.2, .2), random.uniform(-.28, .16)))).normalized()
        p = q


for py, reach, dz in ((455, .8, .5), (505, 1.1, .35), (560, 1.55, .3), (610, 1.9, .2), (655, 2.0, .1), (700, 1.6, -.1), (765, 1.5, .1), (815, 1.5, -.15), (850, .9, -.2)):
    twig(at(745, py, 30), Vector((-1, 0, dz)).normalized(), reach, .05, 2)
tree.done("Tree")
crowd = Heap()


def person(px, py, d, coat, hair, up=False, hat=None):
    p = at(px, py, d)                          # top of the head
    x, y, z = p.x, p.y, p.z
    k, lean = random.uniform(.92, 1.1), random.uniform(-.05, .05)
    crowd.blob((x, y, z - .125), (.078 * k, .1, .125), near(hair, .2), 16)
    if hat:
        crowd.blob((x, y, z - .115), (.095, .12, .13), near(hat, .2), 16)
        crowd.blob((x + lean, y - .02, z - .27), (.13, .12, .09), near(hat, .2), 14)
    crowd.blob((x + lean * .5, y, z - .26), (.058, .06, .09), (.26, .16, .12), 12)
    for dz, rx, rz in ((-.40, .20, .13), (-.52, .235, .2), (-.78, .225, .28), (-1.1, .215, .35)):
        crowd.blob((x + lean, y, z + dz), (rx * k, .15, rz), near(coat, .12), 18, random.uniform(-.06, .06))
    for g in (-1, 1):
        s = Vector((x + lean + .185 * g * k, y, z - .42))
        crowd.blob(s, (.085, .1, .1), near(coat, .15), 12)
        if up:
            e, h = s + Vector((.10 * g, .12, -.13)), Vector((x + .075 * g, y + .30, z - .03))
            for q0, q1, w in ((s, e, .075), (e, h, .058)):
                for t in range(25):
                    crowd.blob(q0.lerp(q1, t / 24), (w, w, w), tuple(coat), 10)
            crowd.blob(h, (.04, .05, .05), (.32, .19, .14), 10)
        else:
            for t in range(22):
                crowd.blob(s + Vector((.05 * g * t / 21, .02, -.55 * t / 21)), (.07, .08, .09), tuple(coat), 10)
    if up:
        crowd.box((x - .06, y + .30, z - .03), (x + .06, y + .312, z + .035), (.015, .015, .015))


BLACK = (.012, .012, .014)
for px, py, d, coat, hair, up, hat in ((104, 962, 22, BLACK, (.03, .02, .015), True, None), (60, 990, 20, (.02, .022, .03), (.02, .015, .01), False, (.05, .05, .055)), (14, 968, 17, (.25, .015, .02), (.03, .02, .015), True, None),
                                       (292, 958, 24, (.03, .02, .03), (.35, .20, .07), False, None), (432, 922, 19, BLACK, (.03, .025, .02), True, (.55, .53, .47)), (518, 921, 17, (.45, .62, .02), (.012, .01, .01), True, None),
                                       (614, 932, 18, (.014, .014, .015), (.015, .012, .01), False, (.018, .018, .02)), (672, 944, 18, (.02, .02, .024), (.10, .095, .09), False, None), (712, 952, 16, (.48, .64, .03), (.03, .02, .02), False, None),
                                       (212, 1003, 18, (.045, .045, .05), (.04, .04, .045), False, (.05, .05, .055)), (242, 1000, 20, (.05, .09, .17), (.30, .19, .14), False, None), (150, 1000, 21, (.02, .06, .07), (.03, .02, .02), True, None), (565, 958, 21, BLACK, (.02, .015, .01), False, None)):
    person(px, py, d, coat, hair, up, hat)
RAIL = (.74, .74, .74)
for a, b in (((416, 918), (416, 1010)), ((416, 918), (490, 918)), ((448, 918), (448, 1010)), ((488, 916), (492, 1040))):
    crowd.beam(at(*a, 15), at(*b, 15), .055, RAIL)
a, b = at(275, 984, 14.6), at(476, 984, 14.6)
crowd.box((a.x, a.y, a.z - .5), (b.x, a.y + 1.4, a.z), RAIL)
crowd.done("Crowd")

# ---- Overcast sky: a painted backdrop beyond everything, and light from all over, a little more from the left.
v, c, n = [], [], 120
for j in range(n):
    for i in range(n):
        px, py = -40 + 800 * i / (n - 1), 230 + 700 * j / (n - 1)
        v.append(tuple(at(px, py, 900)))
        k = fbm(px * .004, py * .008, 1, 3) * .55 + fbm(px * .012, py * .02, 4, 2) * .12
        row = 300 + 473 * min(1.1, max(0, (py - 300) / 473 + k * .5))
        base = Vector((0.599, 0.842, 1.351)).lerp(Vector((0.428, 0.578, 0.764)), row / 263 - 300 / 263) if row < 563 else Vector((0.428, 0.578, 0.764)).lerp(Vector((0.303, 0.38, 0.471)), (row - 563) / 210)
        c.append(tuple(base))
add("Sky", v, [(j * n + i, j * n + n + i, j * n + n + i + 1, j * n + i + 1) for j in range(n - 1) for i in range(n - 1)], PAINT, ghost=True, colors=c)
cam = bpy.data.objects.new("Phone", bpy.data.cameras.new("Phone"))
cam.data.sensor_width, cam.data.clip_end = 36, 6000
cam.data.lens = 36 * F / 720
S.collection.objects.link(cam)
cam.location = (CX, -D, CZ)
cam.rotation_euler = (math.pi / 2 + math.atan((HORIZON - 630) / F), -ROLL, 0)
S.camera = cam
l = bpy.data.lights.new("Bright cloud", "SUN")
l.energy, l.color, l.angle = 0.9, (1, .98, .95), math.radians(50)
o = bpy.data.objects.new("Bright cloud", l)
o.rotation_euler = Vector((-0.5, -0.75, 0.75)).to_track_quat("Z", "Y").to_euler()
S.collection.objects.link(o)
w = bpy.data.worlds.new("Overcast")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.78, 0.84, 0.92, 1)
w["stoked_zenith"] = (1.0, 1.03, 1.08)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
