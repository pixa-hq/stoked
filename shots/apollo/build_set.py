"""Apollo 11 on pad 39A, measured from the fixed wide shot in National Archives reel 255-S-4655
(4.94 pixels per meter at the rocket). blender -b --factory-startup --python build_set.py -- set.blend

X runs along the flame trench, the camera looks along +Y, the ground is z = 0.
Film time 255.8 s is frame 1.
"""
import math
import random
import sys

import bmesh
import bpy
from mathutils import Vector, noise

FPS, LIFTOFF, END, CLIMB = 24, 104, 336, 2.36
PAD, DECK, BASE = 16.5, 31.0, 32.0        # pad top, deck top, nozzle exits
random.seed(11)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end, S.render.fps = 1, END, FPS
S.render.resolution_x, S.render.resolution_y = 1440, 1080


def mat(name, color, rough=0.7, metal=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    return m


CONCRETE = mat("concrete", (0.40, 0.37, 0.29), 0.95)
SEAM = mat("seam", (0.25, 0.23, 0.18), 0.95)
DARK = mat("shadow", (0.045, 0.026, 0.02), 0.9)
STEEL = mat("deck steel", (0.085, 0.10, 0.10), 0.7)
GREY = mat("grey steel", (0.17, 0.18, 0.18), 0.7)
RED = mat("tower red", (0.32, 0.055, 0.038), 0.6)
WHITE = mat("rocket white", (0.78, 0.79, 0.78), 0.45)
BLACK = mat("rocket black", (0.012, 0.012, 0.014), 0.45)
SILVER = mat("silver", (0.5, 0.5, 0.5), 0.35, 0.6)
BELL = mat("bell", (0.10, 0.09, 0.08), 0.45, 0.7)
PIPE = mat("pipe", (0.6, 0.6, 0.57), 0.6)
YELLOW = mat("crane yellow", (0.55, 0.36, 0.02), 0.6)
FIELD = mat("dry grass", (0.23, 0.145, 0.05), 1)
SCRUB = mat("far scrub", (0.05, 0.065, 0.035), 1)
RIB = mat("rib steel", (0.10, 0.115, 0.112), 0.75)
WORN = mat("weathered", (1, 1, 1), 0.95)   # takes its color from the mesh
_a = WORN.node_tree.nodes.new("ShaderNodeAttribute")
_a.attribute_name = "paint"
WORN.node_tree.links.new(_a.outputs["Color"], next(n for n in WORN.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
DECAL = mat("decal red", (0.4, 0.015, 0.015), 0.6)


def finish(name, bm, m, gas=True, parent=None):
    """gas=False: drawn, but too thin for the gas to feel."""
    me = bpy.data.meshes.new(name)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    o.parent = parent
    if not gas:
        o["stoked_ignore"] = True
    return o


def bar(bm, lo, hi):
    v = [bm.verts.new((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        bm.faces.new([v[i] for i in f])


def beam(bm, a, b, w):
    """Square strut from a to b."""
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    u = d.cross(Vector((0, 1, 0)) if abs(d.y) < 0.9 else Vector((1, 0, 0))).normalized() * (w / 2)
    v = d.cross(u).normalized() * (w / 2)
    r = [[bm.verts.new(p + i * u + j * v) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))] for p in (a, b)]
    bm.faces.new(r[0]), bm.faces.new(r[1])
    for i in range(4):
        bm.faces.new((r[0][i], r[0][(i + 1) % 4], r[1][(i + 1) % 4], r[1][i]))


def box(name, lo, hi, m, gas=True):
    bm = bmesh.new()
    bar(bm, lo, hi)
    return finish(name, bm, m, gas)


def hull(name, points, m):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    return finish(name, bm, m)


def lathe(name, rings, m, parent=None, at=(0, 0), gas=False, n=64):
    bm = bmesh.new()
    loops = [[bm.verts.new((at[0] + r * math.cos(math.tau * k / n), at[1] + r * math.sin(math.tau * k / n), z)) for k in range(n)] for r, z in rings]
    for a, b in zip(loops, loops[1:]):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    bm.faces.new(loops[0]), bm.faces.new(loops[-1])
    return finish(name, bm, m, gas, parent)


def patches(name, rings, m, parent, first=13, wide=45, count=4, n=12):
    """Painted panels: sectors of a surface of revolution, `first` degrees right of the camera."""
    bm, n = bmesh.new(), n * wide // 45
    for q in range(count):
        rows = []
        for r, z in rings:
            a = [math.radians(-90 + first + q * 360 / count + wide * k / n) for k in range(n + 1)]
            rows.append([bm.verts.new(((r + .05) * math.cos(t), (r + .05) * math.sin(t), z)) for t in a])
        for a, b in zip(rows, rows[1:]):
            for k in range(n):
                bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))
    return finish(name, bm, m, False, parent)


def fbm(x, y, z=0.0, octaves=5):
    """Rough noise, about -1 to 1."""
    return noise.fractal(Vector((x, y, z)), 0.9, 2.0, octaves) * .8


def sheet(name, nu, nv, place, color):
    """A painted skin: place(u, v) and color(point) over a grid, seen but not felt."""
    pts = [place(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], [(k, k + 1, k + nu + 2, k + nu + 1) for j in range(nv) for i in range(nu) for k in (j * (nu + 1) + i,)])
    paint = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
    paint.data.foreach_set("color", [c for p in pts for c in (*(max(0.0, x) for x in color(*p)), 1.0)])
    me.materials.append(WORN)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    o["stoked_ignore"] = True


def tone(c, k, shift=(0, 0, 0)):
    return [a * k + b for a, b in zip(c, shift)]


def concrete(x, y, z):
    """Poured slabs, each its own shade, streaked by rain down the slope and stained at the foot."""
    slab = random.Random(math.floor((x + .35 * z) / 12.2) * 7 + (z > 8)).uniform(-.05, .05)
    streak = fbm(x * .55, z * .035, 3) * .10 + fbm(x * 2.3, z * .08, 5) * .05
    blotch = fbm(x * .035, z * .11, 9) * .15
    foot = .16 * math.exp(-z / 1.6) + .05 * math.exp(-(PAD - z) / .8)
    k = 1.06 + slab + streak + blotch - foot
    green = max(0, fbm(x * .05, z * .2, 20)) * .02
    return tone((.40, .375, .295), k, (-green, 0, -green))


def grass(x, y, z):
    """Dry grass in bands, greener where water stands, with a worn track along the pad."""
    k = 1 + fbm(x * .02, y * .012, 1) * .35 + fbm(x * .12, y * .05, 2) * .28 + fbm(x * .9, y * .3, 4) * .3
    wet = min(1, max(0, 1.6 * fbm(x * .012, y * .02, 7) + .15))
    c = [a + (b - a) * wet for a, b in zip((.235, .15, .058), (.125, .115, .042))]
    road = math.exp(-((y + 84 + .04 * x) / 5) ** 2)
    return tone([a + (b - a) * .6 * road for a, b in zip(c, (.29, .235, .15))], k)


# ---- Ground and pad: a concrete hill with the open trench along X.
box("Field", (-4000, -4000, -2), (4000, 4000, 0), FIELD)
box("Horizon", (-4000, 900, 0), (4000, 1000, 9), SCRUB, False)
for name, s in (("PadNear", -1), ("PadFar", 1)):
    hull(name, [(x, s * y, z) for x, y, z in ((-420, 9, 0), (-420, 9, PAD), (-420, 44, PAD), (-420, 66, 0),
                                               (76, 9, PAD), (76, 44, PAD), (128, 9, 0), (128, 66, 0))], CONCRETE)
# The trench climbs back to pad level on the left.
hull("TrenchRamp", [(x, y, z) for y in (-9, 9) for x, z in ((-62, 0), (-96, PAD), (-420, PAD), (-420, 0))], CONCRETE)
hull("Deflector", [(x, y, z) for y in (-9, 9) for x, z in ((-13, 0), (13, 0), (0, 13))], CONCRETE)
bm = bmesh.new()
slope = lambda z: -44 - 22 * (1 - z / PAD) - .08
# A few open joints, slanting as the slabs do.
for x, z0, z1 in ((-139, 0, PAD), (-104, 9, PAD), (-81, 6, PAD), (-68, 0, 7), (52, 0, PAD), (64, 3, PAD)):
    beam(bm, (x, slope(z0) - .1, z0), (x + .42 * (z1 - z0), slope(z1) - .1, z1), .15)
finish("PadSeams", bm, SEAM, False)
sheet("PadSkin", 620, 48, lambda u, v: ((-160 + 288 * u) * (1 - v) + (-160 + 236 * u) * v, slope(PAD * v), PAD * v), concrete)
sheet("FieldSkin", 460, 170, lambda u, v: ((u - .5) * 380, -66 - 360 * v ** 1.8, .03), grass)
bm = bmesh.new()   # the kerb along the top edge
bar(bm, (-160, -44.6, PAD - .1), (76, -43.8, PAD + .35))
finish("Kerb", bm, PIPE, False)
bm = bmesh.new()   # walls that run from the bay back into the slope
for x0, x1 in ((-29, -16), (41, 28)):
    v = [bm.verts.new(p) for p in ((x0, slope(0), 0), (x1, -68, 0), (x1, -68, PAD + .3), (x1, slope(PAD), PAD + .3))]
    bm.faces.new((v[0], v[1], v[2])), bm.faces.new((v[0], v[2], v[3]))
finish("BayWings", bm, CONCRETE, False)
bm = bmesh.new()   # stair and drains up the slope
for x, w in ((-55, 2.4), (-150, .5), (-34, .3), (44, .4)):
    for k in range(24):
        z0, z1 = PAD * k / 24, PAD * (k + .8) / 24
        bar(bm, (x + z0 * .45 - w / 2, slope(z0) - .25, z0), (x + z0 * .45 + w / 2, slope(z1) + .6, z1))
finish("Stair", bm, SEAM, False)
# Equipment bay in the face of the pad.
box("BayFrame", (-16, -68, 0), (28, -43, PAD + .3), CONCRETE)
box("BayDark", (-14.5, -68.3, .3), (26.5, -67.9, 13.4), DARK, False)
bm = bmesh.new()
for x in (-7, 1, 9, 12.5, 20.5):
    bar(bm, (x - .35, -68.8, .3), (x + .35, -68.2, 13.4))
finish("BayPosts", bm, CONCRETE, False)
for i, x in enumerate((-10, -8.8, -2.6, -1.3, 4.4, 5.6, 6.8, 18, 19.2, 21.8)):
    lathe(f"Bottle{i}", [(.2, 1), (.55, 1.7), (.55, 10), (.2, 11)], PIPE, at=(x, -69.3), n=16)
box("Shed", (36, -72, 0), (48, -66, 4.2), WHITE, False)
box("Doorway", (-87, -66.6, 0), (-79, -62, 5), DARK, False)
bm = bmesh.new()
beam(bm, (-99, -66.5, .2), (-87, -66.7, 5.2), .5), beam(bm, (-67, -66.5, .2), (-79, -66.7, 5.2), .5), beam(bm, (-87.2, -66.8, 5.2), (-78.8, -66.8, 5.2), .6)
finish("DoorFrame", bm, CONCRETE, False)
bm = bmesh.new()   # trucks, cabinets and lamp posts along the foot of the pad
for _ in range(26):
    x, w = random.uniform(-140, 150), random.uniform(.5, 2.5)
    bar(bm, (x, -73, 0), (x + w, -72, random.uniform(.5, 1.7)))
for x in (-120, -97, -62, -36, 49, 71, 96, 121):
    beam(bm, (x, -71, 0), (x, -71, 11), .16)
    bar(bm, (x - .7, -71.2, 10.6), (x + .7, -70.8, 11))
finish("Clutter", bm, GREY, False)
bm = bmesh.new()
for a, b in (((58, slope(PAD) - 1, PAD), (92, -70, 2.5)), ((58, slope(PAD) - 1, PAD + 1.1), (92, -70, 3.6)), ((92, -70, 2.5), (170, -70, 2.0)), ((92, -70, 3.6), (170, -70, 3.1)),
             ((28, -60, 13), (38, -70, 4)), ((-58, slope(0) - .5, 0), (-50, slope(PAD) - .5, PAD))):
    beam(bm, a, b, .55)
finish("Pipes", bm, PIPE, False)
bm = bmesh.new()
for i in range(70):
    x = -150 + i * 4.6
    beam(bm, (x, -76, 0), (x, -76, 1.8), .14)
beam(bm, (-150, -76, 1.7), (170, -76, 1.7), .1)
finish("Fence", bm, GREY, False)

# ---- Mobile launcher: a hollow-looking deck on pedestals with a square exhaust hole.
hx, hy = 7.2, 7.2
for name, lo, hi in (("DeckLeft", (-15.6, -20, 23), (-hx, 20, DECK)), ("DeckRight", (hx, -20, 23), (39, 20, DECK)),
                     ("DeckBack", (-hx, hy, 23), (hx, 20, DECK)), ("DeckFront", (-hx, -20, 23), (hx, -hy, DECK))):
    box(name, lo, hi, STEEL)
bm = bmesh.new()
for x in range(-15, 40, 3):
    bar(bm, (x - .12, -20.25, 23), (x + .12, -20, DECK))
for z in (23, 25.6, 28.3, DECK):
    bar(bm, (-15.7, -20.35, z - .18), (39.1, -20, z + .18))
for x in range(-15, 40, 2):
    beam(bm, (x, -19.9, DECK), (x, -19.9, DECK + 1.2), .09)
for z in (.6, 1.2):
    beam(bm, (-15.6, -19.9, DECK + z), (39, -19.9, DECK + z), .08)
finish("DeckRibs", bm, RIB, False)
bm = bmesh.new()   # braces from the pad to the deck's ends, boxes and gear underneath
for a, b in (((-27, -18, PAD), (-15, -18, 24)), ((-23, -14, PAD), (-15, -14, 27)), ((46, -18, PAD), (39, -18, 24)), ((18, -18, PAD), (12, -18, 23)), ((29, -18, PAD), (35, -18, 23))):
    beam(bm, a, b, .7)
for x, w, h in ((-9, 3, 1.4), (-4, 1.2, 2.6), (3.5, 4, 1.2), (20, 2, 2.2), (26, 3.5, 1.3)):
    bar(bm, (x, -19, PAD), (x + w, -17.5, PAD + h))
finish("UnderDeck", bm, RIB, False)
for i, (x, y) in enumerate(((-13, -16), (-13, 16), (12, -16), (12, 16), (35, -16), (35, 16))):
    box(f"Pedestal{i}", (x - 1.3, y - 1.3, PAD), (x + 1.3, y + 1.3, 23), GREY)


def lattice(bm, x, y, w, d, z0, z1, step, t, x2=None, w2=None):
    """Braced tower; centre and width may change from bottom to top."""
    x2, w2 = x if x2 is None else x2, w if w2 is None else w2
    levels = max(1, round((z1 - z0) / step))
    at = lambda k: (x + (x2 - x) * k / levels, w + (w2 - w) * k / levels, z0 + (z1 - z0) * k / levels)
    corner = lambda k, i: Vector((at(k)[0] + (at(k)[1] / 2) * (1 if i in (1, 2) else -1), y + (d / 2) * (1 if i > 1 else -1), at(k)[2]))
    for k in range(levels):
        for i in range(4):
            j = (i + 1) % 4
            beam(bm, corner(k, i), corner(k + 1, i), t)
            beam(bm, corner(k + 1, i), corner(k + 1, j), t * .7)
            mid = (corner(k + 1, i) + corner(k + 1, j)) / 2
            beam(bm, corner(k, i), mid, t * .45)
            beam(bm, corner(k, j), mid, t * .45)


bm = bmesh.new()   # access stair left of the rocket, and the white service structure at the deck's right end
lattice(bm, -3.6, -23, 8, 4, PAD, DECK + 3, 2.8, .35)
lattice(bm, -17.5, -14, 3, 3, PAD, DECK - 5, 2.5, .3)
finish("Stairs", bm, STEEL, False)
bm = bmesh.new()
lattice(bm, 44, -10, 8, 8, PAD, 28.5, 3, .4)
finish("ServiceStand", bm, PIPE, False)

# ---- Umbilical tower: grey flared foot, then red.
cx, foot, top = 25, DECK + 10, BASE + 121
bm = bmesh.new()
lattice(bm, 25.6, 6, 21, 17, DECK, foot, 5, 1.0, 25.4, 17)
finish("TowerFoot", bm, GREY, False)
bm = bmesh.new()
lattice(bm, 25.4, 6, 17, 14, foot, foot + 12, 6, .8, cx, 14)
lattice(bm, cx, 6, 13.5, 12.2, foot + 12, top, 6.1, .75)
lattice(bm, cx - 2.6, 6, 4.4, 5, foot, top, 3.05, .4)
for k in range(17):
    z = foot + 12 + 6.1 * k
    if z < top:
        bar(bm, (cx - 7.3, -.6, z - .22), (cx + 7.3, 12.6, z + .22))
        for h in (.6, 1.15):
            beam(bm, (cx - 7.3, -.6, z + h), (cx + 7.3, -.6, z + h), .1)
        for _ in range(2):      # cabinets and gear on every floor
            x, w = random.uniform(-6, 4), random.uniform(1, 2.6)
            bar(bm, (cx + x, .5, z), (cx + x + w, 3, z + random.uniform(1.4, 3)))
finish("Tower", bm, RED, False)
bm = bmesh.new()
for k in range(9):
    z, x = foot + 16 + 12.2 * k * .85, random.uniform(-4, 3)
    bar(bm, (cx + x, .2, z), (cx + x + 2, 2, z + 2.2))
finish("TowerGear", bm, GREY, False)
bm = bmesh.new()
for x in (cx + 7.6, cx + 8.2):
    beam(bm, (x + .3, 1, foot), (x, 1, top - 38), .32)
beam(bm, (cx + 1.6, -.8, foot + 6), (cx + 1.6, -.8, top - 24), .4)
finish("TowerPipes", bm, PIPE, False)
lathe("Crane", [(3.2, top + .5), (3.2, top + 3), (2.6, top + 5), (1.2, top + 6.4)], YELLOW, at=(cx + .3, 6), n=24)
bm = bmesh.new()
beam(bm, (cx - 1, 6, top + 5), (cx - 1, 6, top + 17), .3)
finish("Mast", bm, RED, False)

# Swing arms, heights above the nozzles; each swings clear as the rocket leaves.
for i, (h, reach, thick, go) in enumerate(((38.7, 6.2, 2.2, -10), (49, 5.6, 3.2, 0), (66, 5.6, 2.4, 2), (72.5, 4.2, 2.4, 4), (86, 4.2, 2.8, 6), (99, 3.0, 2.0, -60))):
    pivot = Vector((cx - 7.2, 1, BASE + h))
    length = pivot.x - reach
    bm, caps = bmesh.new(), bmesh.new()
    n = 6
    for y in (-1, 1):
        for z in (0, thick):
            beam(bm, (0, y, z), (-length, y, z), .32)
        for k in range(n):
            a, b = -length * k / n, -length * (k + 1) / n
            beam(bm, (a, y, 0), (b, y, thick), .2)
            beam(bm, (b, y, 0), (b, y, thick), .2)
    bar(bm, (-length, -1, -.1), (0, 1, .1))
    beam(caps, (1, -1.3, thick + .5), (-length * .55, -1.3, thick + .5), .4)
    beam(caps, (-length * .55, -1.3, thick + .5), (-length * .75, -1.3, thick - .5), .4)
    bar(caps, (-length, -1.1, .3), (-length + 1.6, 1.1, thick - .2))
    arm = finish(f"Arm{i}", bm, RED, False)
    arm.location = pivot
    pipes = finish(f"ArmPipes{i}", caps, PIPE, False, arm)
    start = LIFTOFF + 8 + go
    for f, turn in ((max(1, start), 0), (max(2, start) + 60, 95)):
        arm.rotation_euler.z = math.radians(turn)
        arm.keyframe_insert("rotation_euler", index=2, frame=f)
bm, white = bmesh.new(), bmesh.new()       # crew access arm, already parked to the right
for y in (-1, 1):
    for z in (0, 2):
        beam(bm, (cx - 7, y - 1.6, BASE + 102.4 + z), (cx + 14, y - 1.6, BASE + 102.4 + z), .35)
bar(white, (cx + 14, -3.4, BASE + 101.6), (cx + 18, .4, BASE + 105.4))
finish("AccessArm", bm, RED, False), finish("WhiteRoom", white, PIPE, False)

# ---- Saturn V. Heights above the nozzle exits.
rocket = lathe("Rocket", [(5.05, 5.5), (5.05, 48.6)], WHITE, gas=True)
lathe("SecondStage", [(5.05, 48.65), (5.05, 66.4), (3.3, 74), (3.3, 86.6), (1.95, 94.7), (1.95, 100.4), (.35, 103.2), (.33, 109.4), (.05, 110.6)], WHITE, rocket, gas=True)
patches("Paint1", [(5.05, 5.5), (5.05, 15.6)], BLACK, rocket)
patches("Paint2", [(5.05, 38), (5.05, 48.6)], BLACK, rocket)
patches("Paint3", [(5.05, 66.4), (3.75, 72.2)], BLACK, rocket)
patches("Paint4", [(3.3, 84), (3.3, 86.5)], BLACK, rocket, 0, 360, 1)
patches("Rings", [(5.05, 37.2), (5.05, 37.6)], SILVER, rocket, 0, 360, 1)
patches("Rings2", [(5.05, 50.2), (5.05, 50.5)], SILVER, rocket, 0, 360, 1)
patches("ServiceModule", [(1.95, 95), (1.95, 100.2)], SILVER, rocket, 0, 360, 1)
bm = bmesh.new()
for k in range(48):                        # corrugated intertank skin
    a = math.tau * k / 48
    for z0, z1 in ((20.5, 26), (34, 38)):
        beam(bm, (5.07 * math.cos(a), 5.07 * math.sin(a), z0), (5.07 * math.cos(a), 5.07 * math.sin(a), z1), .12)
finish("Stringers", bm, WHITE, False, rocket)
bm = bmesh.new()
for a in (math.radians(20), math.radians(200)):    # outside pipe tunnels
    beam(bm, (5.2 * math.cos(a), 5.2 * math.sin(a), 9), (5.2 * math.cos(a), 5.2 * math.sin(a), 46), .45)
finish("Tunnels", bm, WHITE, False, rocket)
bells = [(0, 0)] + [(5.0 * math.cos(math.radians(45 + 90 * k)), 5.0 * math.sin(math.radians(45 + 90 * k))) for k in range(4)]
for i, (x, y) in enumerate(bells):
    lathe(f"Bell{i}", [(1.85, 0), (1.75, .8), (1.35, 2.6), (.65, 4.6), (.65, 6)], BELL, rocket, (x, y), n=32)
    if i:
        a = math.atan2(y, x)
        lathe(f"Fairing{i}", [(2.35, 3.2), (2.25, 4.4), (.25, 13.5)], WHITE, rocket, (x * .93, y * .93), n=32)
        bm = bmesh.new()
        c, s = math.cos(a), math.sin(a)
        v = [bm.verts.new((r * c - t * s, r * s + t * c, z)) for t in (-.18, .18) for r, z in ((6.6, 3.4), (9.6, 3.4), (9.0, 5.2), (6.4, 8.5))]
        bm.faces.new(v[:4]), bm.faces.new(v[4:])
        for k in range(4):
            bm.faces.new((v[k], v[(k + 1) % 4], v[4 + (k + 1) % 4], v[4 + k]))
        finish(f"Fin{i}", bm, SILVER, False, rocket)
for k, letter in enumerate("USA"):
    t = bpy.data.curves.new(letter, "FONT")
    t.body, t.size, t.align_x, t.extrude = letter, 2.6, "CENTER", .03
    o = bpy.data.objects.new(f"Letter{letter}", t)
    S.collection.objects.link(o)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(o)
    bpy.data.objects.remove(o)
    me.materials.clear()
    me.materials.append(DECAL)
    o = bpy.data.objects.new(f"Letter{letter}", me)
    S.collection.objects.link(o)
    o.parent, o["stoked_ignore"] = rocket, True
    o.location, o.rotation_euler = (-1.3, -5.12, 13 - 2.4 * k), (math.radians(90), 0, 0)
for f in range(1, END + 1):
    t = max(0, f - LIFTOFF) / FPS
    rocket.location = (0, 0, BASE + .5 * CLIMB * t * t)
    rocket.keyframe_insert("location", frame=f)

# ---- On the deck and around the pad.
for i, a in enumerate((0, 90, 180, 270)):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    bm = bmesh.new()
    bar(bm, (8.4 * c - 1.1, 8.4 * s - 1.1, DECK), (8.4 * c + 1.1, 8.4 * s + 1.1, DECK + 4.2))
    finish(f"HoldDown{i}", bm, GREY, False)
bm = bmesh.new()
for x, y in ((11.5, -5), (12.5, 4), (-11, 7)):
    lattice(bm, x, y, 2.2, 2.2, DECK, DECK + 7, 2.3, .28)
    bar(bm, (x - 1.4, y - 1.4, DECK + 7), (x + 1.4, y + 1.4, DECK + 9.4))
finish("TailMasts", bm, GREY, False)
bm = bmesh.new()
for x, y, z in ((-62.5, -30, 40), (-56, -38, 45), (64, -30, 39), (65.5, -40, 45), (-52, 30, 28), (107, -40, 22), (130, 30, 24)):
    beam(bm, (x, y, 0), (x, y, z), .3)
    bar(bm, (x - 1.6, y - .4, z), (x + 1.6, y + .4, z + .8))
finish("LightPoles", bm, GREY, False)
bm = bmesh.new()
for x in (-64, -58, -48):
    lattice(bm, x, -20, 2.4, 2.4, PAD, PAD + random.uniform(4, 8), 2, .3)
finish("PadStands", bm, STEEL, False)
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=9.5)
bmesh.ops.translate(bm, vec=(188, 180, 14), verts=bm.verts)
finish("HydrogenTank", bm, WHITE, False)
bm = bmesh.new()
for k in range(8):
    beam(bm, (188 + 8 * math.cos(k * .785), 180 + 8 * math.sin(k * .785), 0), (188 + 9 * math.cos(k * .785), 180 + 9 * math.sin(k * .785), 13), .7)
finish("TankLegs", bm, GREY, False)

# ---- Camera, solved from the still: 4.94 px/m at the rocket, horizon at row 965 of 1080.
c = bpy.data.cameras.new("Track")
far, px = 450, 4.94
c.sensor_width, c.clip_end = 36, 20000
f_px = px * far * 1.03
c.lens = f_px * 36 / 1440
cam = bpy.data.objects.new("Track", c)
S.collection.objects.link(cam)
tilt = math.atan((965 - 540) / f_px)
cam.location = (-7 / px, -far, 8)
cam.rotation_euler = (math.radians(90) + tilt, 0, 0)
S.camera = cam

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy, sun.data.angle, sun.data.color = 1.7, 0.08, (1, 0.93, 0.8)   # hazy: soft shadows
sun.rotation_euler = Vector((-0.38, -0.74, 0.56)).to_track_quat("Z", "Y").to_euler()
S.collection.objects.link(sun)
w = bpy.data.worlds.new("Sky")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.118, 0.137, 0.164, 1)
w["stoked_zenith"] = (0.056, 0.071, 0.112)
t = w.node_tree
co, xyz, ramp, blend = (t.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange", "ShaderNodeMix"))
ramp.interpolation_type, ramp.inputs["From Max"].default_value, blend.data_type = "SMOOTHSTEP", 0.42, "RGBA"
blend.inputs[6].default_value, blend.inputs[7].default_value = (0.118, 0.137, 0.164, 1), (*w["stoked_zenith"], 1)
t.links.new(co.outputs["Generated"], xyz.inputs[0]), t.links.new(xyz.outputs[2], ramp.inputs[0])
t.links.new(ramp.outputs[0], blend.inputs[0]), t.links.new(blend.outputs[2], t.nodes["Background"].inputs[0])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
