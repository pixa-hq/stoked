"""A flag at half-staff in a strong wind, rebuilt from the film named in REFERENCE.md.
Blender -b --factory-startup --python build_set.py -- set.blend

The film's 1920 x 1080 frame is the picture. The camera stands near the pole and looks up; the flag's size (3 x 5 feet)
gives the scale. `at(px, py, depth)` turns a film pixel into a point. The flag starts flat and level, blown out from the pole.
"""
import math
import random
import sys

import bpy
from mathutils import Matrix, Vector, noise

random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end = 1, 123
S.render.fps, S.render.fps_base = 24, 1.001
S.render.resolution_x, S.render.resolution_y = 1920, 1080
VFOV, UP, ROLL = math.radians(26), math.radians(42), math.radians(-3.5)
FOCAL = 540 / math.tan(VFOV / 2)

cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
S.collection.objects.link(cam)
S.camera = cam
cam.matrix_world = Matrix.Translation((0, 0, 1.6)) @ Matrix.Rotation(math.pi / 2 + UP, 4, "X") @ Matrix.Rotation(ROLL, 4, "Z")
cam.data.angle_x = 2 * math.atan(960 / FOCAL)
bpy.context.view_layer.update()


def at(px, py, depth):
    return cam.matrix_world @ Vector(((px - 960) / FOCAL * depth, (540 - py) / FOCAL * depth, -depth))


def mat(name, color, rough=0.8, metal=0.0, paint=False, thin=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    a = None
    if paint:
        a = t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "paint"
        t.links.new(a.outputs["Color"], b.inputs["Base Color"])
    if thin:
        # The same split our preview makes: this share of the light is what falls on the other side.
        m["stoked_thin"] = thin
        through, mix = t.nodes.new("ShaderNodeBsdfTranslucent"), t.nodes.new("ShaderNodeMixShader")
        through.inputs["Color"].default_value = (*color, 1)
        if a:
            t.links.new(a.outputs["Color"], through.inputs["Color"])
        mix.inputs[0].default_value = thin
        out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
        t.links.new(b.outputs[0], mix.inputs[1])
        t.links.new(through.outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def add(name, verts, faces, m, colors=None, ghost=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(m)
    if colors:
        c = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        for i, x in enumerate(colors):
            c.data[i].color = (*x, 1)
    o = bpy.data.objects.new(name, me)
    if ghost:
        o["stoked_ignore"] = True
    S.collection.objects.link(o)
    return o


def tube(points, radii, sides=12, closed=False):
    """A round tube through the points."""
    verts, faces, n = [], [], len(points)
    side = None
    for i, p in enumerate(points):
        a, b = points[(i - 1) % n if closed else max(i - 1, 0)], points[(i + 1) % n if closed else min(i + 1, n - 1)]
        d = (b - a).normalized()
        side = (side - d * side.dot(d)).normalized() if side else d.orthogonal().normalized()
        up = d.cross(side)
        r = radii[i] if isinstance(radii, list) else radii
        verts += [p + (side * math.cos(t) + up * math.sin(t)) * r for t in (2 * math.pi * k / sides for k in range(sides))]
    for i in range(n if closed else n - 1):
        for k in range(sides):
            j = (i + 1) % n
            faces.append((i * sides + k, i * sides + (k + 1) % sides, j * sides + (k + 1) % sides, j * sides + k))
    if not closed:
        faces += [tuple(range(sides))[::-1], tuple(range((n - 1) * sides, n * sides))]
    return verts, faces


def join(parts):
    verts, faces = [], []
    for v, f in parts:
        n = len(verts)
        verts += v
        faces += [tuple(i + n for i in q) for q in f]
    return verts, faces


# ---- Pole. Its middle crosses the picture's middle row at 594; a vertical line there fixes it.
WIDE, HOIST, FLY = 0.052, 0.914, 1.524
DEPTH = 0.914 * math.cos(UP) * FOCAL / 442
foot = at(594, 540, DEPTH)
steel = mat("pole", (0.008, 0.008, 0.009), 0.7)
heights = [foot.z + (k - 20) * 0.2 for k in range(41)]
v, f = tube([Vector((foot.x, foot.y, z)) for z in heights], [WIDE * (1 - 0.035 * (z - foot.z)) for z in heights], 48)
add("Pole", v, f, steel, ghost=False)

# ---- Flag: hangs from two corners a few centimeters off the pole.
gap = 0.055


def corner(py):
    """Height on the pole of a film row."""
    a, b = at(594, py, 1) - cam.location, Vector((foot.x, foot.y, 0)) - cam.location
    return cam.location.z + a.z * math.hypot(b.x, b.y) / math.hypot(a.x, a.y)


top = corner(196)
WAY = Vector((math.cos(math.radians(35)), math.sin(math.radians(35)), 0))      # downwind, partly away from the camera
start = Vector((foot.x, foot.y, top)) + WAY * (WIDE + gap)

letters = {}


def inked(text, size, x, y, squeeze=1.0, bend=0.0):
    """Triangles of a line of text, centered on x, in the flag's own meters."""
    c = bpy.data.curves.new("t", "FONT")
    c.body, c.size, c.align_x, c.align_y = text, size, "CENTER", "CENTER"
    c.offset = size * 0.012
    o = bpy.data.objects.new("t", c)
    S.collection.objects.link(o)
    bpy.context.view_layer.update()
    me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    me.calc_loop_triangles()
    p = [(x + q.co.x * squeeze, y + q.co.y + bend * (q.co.x * squeeze) ** 2) for q in me.vertices]
    out = [[p[i] for i in t.vertices] for t in me.loop_triangles]
    bpy.data.objects.remove(o)
    return out


def star(x, y, r):
    p = [(x + (r if k % 2 == 0 else r * 0.4) * math.sin(math.pi * k / 5), y + (r if k % 2 == 0 else r * 0.4) * math.cos(math.pi * k / 5)) for k in range(10)]
    return [[(x, y), p[k], p[(k + 1) % 10]] for k in range(10)]


MX, MY = FLY * 0.5, HOIST * 0.5
shapes = inked("POW", 0.17, MX - 0.125, MY + 0.26, 0.58) + inked("MIA", 0.17, MX + 0.125, MY + 0.26, 0.58) + star(MX, MY + 0.26, 0.024)
shapes += inked("YOU ARE NOT FORGOTTEN", 0.042, MX, MY - 0.265, 0.9, 0.45)
N, M = 611, 367          # what is drawn
dx, dy = FLY / (N - 1), HOIST / (M - 1)
white = [0.0] * (N * M)


def put(x, y, inside):
    """Ink a sample point set: four by four points around each vertex."""
    n = 0
    for a in range(4):
        for b in range(4):
            n += inside(x + (a - 1.5) / 4 * dx, y + (b - 1.5) / 4 * dy)
    return n / 16


def in_triangle(t, x, y):
    (ax, ay), (bx, by), (cx, cy) = t
    d1, d2, d3 = (bx - ax) * (y - ay) - (by - ay) * (x - ax), (cx - bx) * (y - by) - (cy - by) * (x - bx), (ax - cx) * (y - cy) - (ay - cy) * (x - cx)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


for t in shapes:
    xs, ys = [p[0] for p in t], [p[1] for p in t]
    for j in range(max(0, int(min(ys) / dy) - 1), min(M, int(max(ys) / dy) + 3)):
        for i in range(max(0, int(min(xs) / dx) - 1), min(N, int(max(xs) / dx) + 3)):
            white[j * N + i] = min(1, white[j * N + i] + put(i * dx, j * dy, lambda x, y: in_triangle(t, x, y)))


HEAD = [(-0.62, -1.1), (-0.60, -0.62), (-0.42, -0.42), (-0.30, -0.28), (-0.36, -0.05), (-0.40, 0.2), (-0.34, 0.46), (-0.18, 0.66), (0.06, 0.76), (0.3, 0.72), (0.46, 0.58), (0.52, 0.4),
        (0.5, 0.26), (0.56, 0.14), (0.66, -0.04), (0.64, -0.1), (0.55, -0.11), (0.57, -0.2), (0.53, -0.25), (0.55, -0.32), (0.49, -0.37), (0.49, -0.48), (0.4, -0.55), (0.2, -0.5), (0.12, -0.6), (0.16, -0.76), (0.4, -0.94), (0.5, -1.1)]


def within(p, x, y):
    c = False
    for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            c = not c
    return c


def emblem(x, y):
    """A white disc with a dark bowed head and a watchtower, over a string of beads. A stand-in, not the flag's exact art."""
    x, y = (x - MX) / 0.19, (y - MY) / 0.19 + 0.02
    r = math.hypot(x, y)
    if r < 1:
        tx, ty = x + 0.66, y - 0.2
        tower = (abs(tx) < 0.13 and 0.12 < ty < 0.3) or (abs(tx) < 0.17 and 0.3 < ty < 0.34) or (-0.6 < ty < 0.12 and (abs(abs(tx) - 0.1) < 0.018 or abs(abs(math.fmod(ty + 2, 0.24) - 0.12) - 0.06 - tx * 0.6) < 0.014 and abs(tx) < 0.1))
        return not (within(HEAD, x, y) or tower)
    b = math.atan2(y, x)
    if -2.75 < b < -0.4:
        k = math.fmod(b + 10, 0.13) / 0.13 - 0.5
        return math.hypot(k * 0.13 * 1.13, r - 1.13) < 0.05
    return False


verts, faces, colors = [], [], []
for j in range(M):
    for i in range(N):
        x, y = i * dx, j * dy
        w = max(white[j * N + i], put(x, y, emblem) if abs(x - MX) < 0.24 and abs(y - MY) < 0.24 else 0)
        verts.append(start + WAY * x - Vector((0, 0, HOIST - y)))
        c = 0.012 + (0.9 - 0.012) * w
        colors.append((0.62, 0.62, 0.6) if x < 0.022 else (c, c, c * 1.03))
for j in range(M - 1):
    for i in range(N - 1):
        a, b, c, d = j * N + i, j * N + i + 1, (j + 1) * N + i + 1, (j + 1) * N + i
        faces += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
add("Flag", verts, faces, mat("flag", (1, 1, 1), 0.42, paint=True, thin=0.5), colors)
# What is simulated: the same sheet, coarser. The flag rides on it.
A, B = 154, 93
v = [start + WAY * (i * FLY / (A - 1)) - Vector((0, 0, HOIST - j * HOIST / (B - 1))) for j in range(B) for i in range(A)]
f = []
for j in range(B - 1):
    for i in range(A - 1):
        a, b, c, d = j * A + i, j * A + i + 1, (j + 1) * A + i + 1, (j + 1) * A + i
        f += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
add("Flag cage", v, f, mat("cage", (0.2, 0.2, 0.2), 0.8))


# ---- What it hangs from: links, a cable, a weight, and a ring of beads round the pole.
def link(a, b, r=0.0028, wide=0.009, turn=0.0):
    d, mid = (b - a), (a + b) / 2
    long = d.length / 2 + wide * 0.55
    x = d.normalized()
    y = x.orthogonal().normalized()
    y = (y * math.cos(turn) + x.cross(y) * math.sin(turn)).normalized()
    pts = []
    for k in range(20):
        t = 2 * math.pi * k / 20
        c, s = math.cos(t), math.sin(t)
        pts.append(mid + x * (math.copysign(max(long - wide, 0), c) + c * wide) + y * s * wide)
    return tube(pts, r, 6, True)


def chain(a, b, n, sag=0.0):
    p = [a.lerp(b, k / n) - Vector((0, 0, sag * 4 * k / n * (1 - k / n))) for k in range(n + 1)]
    return [link(p[k], p[k + 1], turn=1.57 * k) for k in range(n)]


high, low = start.copy(), start - Vector((0, 0, HOIST))
eye = Vector((foot.x, foot.y, 0)) + WAY * (WIDE + 0.014)
hung = Vector((eye.x, eye.y, top + 0.19))
parts = chain(hung, high + Vector((0, 0, 0.012)) - WAY * 0.012, 7)
parts.append(tube([Vector((eye.x + 0.01, eye.y, top + 0.05)), Vector((eye.x + 0.004, eye.y, low.z + 0.01))], 0.0016, 6))
ball = Vector((eye.x + 0.004, eye.y, low.z - 0.16))
parts += chain(low + WAY * 0.004, ball + Vector((0, 0, 0.055)), 4)
parts.append(tube([ball + Vector((0, 0, z)) for z in (0.055, 0.045, -0.045, -0.055)], [0.012, 0.024, 0.024, 0.012], 16))
ring = Vector((foot.x, foot.y, ball.z - 0.42))
parts += chain(ball - Vector((0, 0, 0.055)), Vector((eye.x, eye.y, ring.z + 0.16)), 6)
beads = []
for k in range(26):
    t = 2 * math.pi * k / 26
    p = ring + Vector((math.cos(t), math.sin(t), 0)) * (WIDE + 0.03) + WAY * 0.004 + Vector((0, 0, 0.15 * math.cos(t - math.atan2(WAY.y, WAY.x))))
    beads.append(tube([p + Vector((0, 0, z)) for z in (-0.012, -0.008, 0, 0.008, 0.012)], [0.004, 0.0105, 0.013, 0.0105, 0.004], 10))
v, f = join(parts + beads)
add("Rigging", v, f, mat("rigging", (0.008, 0.008, 0.008), 0.5))

# ---- Tree at the left edge: twigs with small leaves, dark against the sky.
twigs, leaves, faces = [], [], []


def leaf(p, d, size):
    side = d.cross(Vector((random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)))).normalized()
    n = len(leaves)
    leaves.extend([p, p + d * size * 0.5 + side * size * 0.28, p + d * size, p + d * size * 0.5 - side * size * 0.28])
    faces.append((n, n + 1, n + 2, n + 3))


def grow(px, py, angle, long, r, level):
    pts, x, y = [], px, py
    depth = 9 + random.uniform(-0.8, 0.8)
    for k in range(9):
        pts.append(at(x, y, depth + k * 0.02))
        angle += random.uniform(-0.16, 0.16)
        x, y = x + math.cos(angle) * long / 8, y - math.sin(angle) * long / 8
        if level < 2 and k > 1 and random.random() < 0.75:
            grow(x, y, angle + random.choice((-1, 1)) * random.uniform(0.4, 1.0), long * random.uniform(0.35, 0.55), r * 0.5, level + 1)
        if level > 0 or k > 5:
            for _ in range(5 if level else 3):
                t = random.uniform(0, 2 * math.pi)
                d = (cam.matrix_world.to_3x3() @ Vector((math.cos(t), math.sin(t), random.uniform(-0.6, 0.6)))).normalized()
                leaf(pts[-1] + d * random.uniform(0, 0.03), d, random.uniform(0.035, 0.06))
    twigs.append(tube(pts, [r * (1 - 0.09 * k) for k in range(9)], 5))


for px, py, angle, long in ((-60, 640, 0.25, 160), (-60, 760, 0.02, 230), (-70, 700, 0.5, 170), (-60, 830, -0.12, 270), (-60, 900, 0.1, 200), (-60, 960, -0.15, 250), (-60, 1030, 0.12, 330), (-60, 1090, 0.05, 280),
                           (40, 1120, 0.35, 330), (-60, 1000, 0.25, 260), (-70, 600, 0.75, 130), (-60, 1060, 0.3, 240)):
    grow(px - 40, py, angle, long * 0.62, 0.008, 0)
v, f = join(twigs)
add("Twigs", v, f, mat("bark", (0.01, 0.009, 0.008), 0.9))
add("Leaves", leaves, faces, mat("leaf", (0.006, 0.008, 0.004), 0.7, thin=0.25))

# ---- Sky: brighter toward the sun, up and to the left, with thin cloud low down. A painted sheet far away, lit by plain white light.
def linear(c):
    return tuple(((x / 255 + 0.055) / 1.055) ** 2.4 if x > 10 else x / 255 / 12.92 for x in c)


# Film colors, less what previews add to them, at the left, middle and right of the top, middle and bottom rows.
SKY = [[(151, 161, 183), (108, 126, 162), (60, 77, 99)], [(134, 153, 185), (113, 133, 166), (73, 95, 119)], [(138, 159, 193), (106, 137, 177), (79, 102, 125)]]
verts, faces, colors = [], [], []
A, B = 97, 55
for j in range(B):
    for i in range(A):
        u, w = i / (A - 1) * 1.2 - 0.1, j / (B - 1) * 1.2 - 0.1
        verts.append(at(u * 1920, w * 1080, 300))
        x, y = min(max(u, 0), 1) * 2, min(max(w, 0), 1) * 2
        a, b = min(int(x), 1), min(int(y), 1)
        c = [sum(linear(SKY[b + q][a + p])[k] * (x - a if p else 1 - x + a) * (y - b if q else 1 - y + b) for p in (0, 1) for q in (0, 1)) for k in range(3)]
        n = noise.fractal(Vector((u * 5 + 3, w * 7, 0.3)), 1.0, 2.2, 6)
        haze = max(0, n * 0.9 + 0.12) * max(0, 1 - abs(u - 0.34) * 2.6) * max(0, w * 1.6 - 0.9) + 0.25 * max(0, n) * max(0, 0.4 - u) * max(0, 0.75 - w)
        colors.append(tuple(4 * (k + (g - k) * min(haze, 0.6)) for k, g in zip(c, (0.56, 0.62, 0.72))))      # four times as bright as it should be, in a quarter of the light, so that the light does not grey what is black
for j in range(B - 1):
    for i in range(A - 1):
        a = j * A + i
        faces.append((a, a + A, a + A + 1, a + 1))
add("Sky", verts, faces, mat("sky", (1, 1, 1), 1.0, paint=True), colors)

w = bpy.data.worlds.new("World")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.92, 0.97, 1.0, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy, sun.data.angle, sun.data.color = 3.0, math.radians(0.53), (1, 0.95, 0.88)
S.collection.objects.link(sun)
toward = (at(-500, -500, 1) - cam.location).normalized()          # where it is in the picture, just out of frame
sun.matrix_world = toward.to_track_quat("Z", "Y").to_matrix().to_4x4()
S.view_settings.view_transform = "Standard"
print("held at", tuple(round(x, 4) for x in high), "and", tuple(round(x, 4) for x in low), "downwind", tuple(round(x, 4) for x in WAY), "depth", round(DEPTH, 2))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1], compress=True)
