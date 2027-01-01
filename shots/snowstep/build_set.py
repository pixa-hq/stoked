"""A boot and lower leg that take three steps through knee-deep powder, seen from close to the ground.
blender -b --python build_set.py -- OUT.blend"""
import math
import random
import sys

import bpy
from mathutils import Euler, Matrix, Vector, noise

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.fps, S.frame_start, S.frame_end = 30, 1, 132
S.render.resolution_x, S.render.resolution_y = 1920, 1080
DEEP = 0.35


def material(name, color, rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def mesh(name, v, f, mat, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(mat)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    return o


def tube(name, rings, mat):
    """Closed rings of points, laid on each other and capped."""
    n = len(rings[0])
    v = [p for r in rings for p in r]
    f = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    for k, turn in ((0, -1), (len(rings) - 1, 1)):
        v.append(tuple(sum(p[a] for p in rings[k]) / n for a in range(3)))
        f += [(k * n + i, k * n + (i + 1) % n, len(v) - 1)[::turn] for i in range(n)]
    return mesh(name, v, f, mat)


def boot(name, side, mat):
    # Origin at the ankle's foot: the sole's underside below the heel. Y is forward.
    rings, n = [], 48
    def ring(z, back, front, wide, waist):
        r = []
        for i in range(n):
            a = math.tau * i / n
            y = math.sin(a)
            t = (y + 1) / 2
            w = wide * (1 - waist * math.exp(-((t - 0.42) / 0.16) ** 2)) * (1 - 0.16 * (1 - t))
            x = math.copysign(abs(math.cos(a)) ** 0.75, math.cos(a)) * w / 2
            r.append((x + side * 0.006 * t, back + (front - back) * t, z))
        return r
    rings += [ring(0.0, -0.07, 0.225, 0.092, 0.12), ring(0.012, -0.078, 0.235, 0.104, 0.12), ring(0.03, -0.08, 0.237, 0.106, 0.1)]
    rings += [ring(0.034, -0.074, 0.23, 0.098, 0.1), ring(0.06, -0.074, 0.222, 0.1, 0.06), ring(0.085, -0.072, 0.18, 0.096, 0.0), ring(0.11, -0.07, 0.115, 0.09, 0), ring(0.15, -0.068, 0.07, 0.088, 0), ring(0.22, -0.066, 0.064, 0.096, 0), ring(0.24, -0.06, 0.058, 0.086, 0)]
    return tube(name, rings, mat)


def leg(name, seed, mat):
    rings, n = [], 64
    for k in range(60):
        z = 0.13 + k * 0.014
        t = k / 59
        wide = 0.078 + 0.012 * math.exp(-((z - 0.42) / 0.1) ** 2) + 0.012 * max(0, t - 0.55)
        r = []
        for i in range(n):
            a = math.tau * i / n
            d = Vector((math.cos(a), math.sin(a), 0))
            fold = noise.noise(Vector((d.x * 1.6, d.y * 1.6, z * 13 + d.x * 1.3 + seed))) * 0.008 + noise.noise(Vector((d.x * 3, d.y * 3, z * 26 + seed))) * 0.003
            w = wide + fold * (1.4 if z < 0.3 else 1)
            r.append((d.x * w, -0.008 + d.y * w * 1.06, z))
        rings.append(r)
    return tube(name, rings, mat)


snow, cloth, rubber = material("Snow", (0.93, 0.95, 0.97)), material("Trousers", (0.012, 0.012, 0.016)), material("Boot", (0.008, 0.008, 0.009), 0.5)


def field():
    """The snow as it lies: a closed block with gentle waves on top."""
    xs = [i * 0.05 for i in range(-80, 81)]
    ys = [-1.6 + i * 0.05 for i in range(0, 241)]
    def top(x, y):
        return 0.05 * noise.noise(Vector((x * 0.55, y * 0.4, 1.3))) + 0.012 * noise.noise(Vector((x * 2.1, y * 1.4, 7))) + 0.003 * noise.noise(Vector((x * 6, y * 4, 3)))
    nx, ny = len(xs), len(ys)
    v = [(x, y, top(x, y)) for y in ys for x in xs] + [(x, y, -DEEP) for y in ys for x in xs]
    f, m = [], nx * ny
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            f += [(a, a + 1, a + nx + 1, a + nx), (m + a, m + a + nx, m + a + nx + 1, m + a + 1)]
    for i in range(nx - 1):
        f += [(i, m + i, m + i + 1, i + 1), ((ny - 1) * nx + i, (ny - 1) * nx + i + 1, m + (ny - 1) * nx + i + 1, m + (ny - 1) * nx + i)]
    for j in range(ny - 1):
        a, b = j * nx, j * nx + nx - 1
        f += [(a, a + nx, m + a + nx, m + a), (b, m + b, m + b + nx, b + nx)]
    mesh("Snow", v, f, snow)


field()
mesh("Ground", [(-40, -5, -DEEP), (40, -5, -DEEP), (40, 60, -DEEP), (-40, 60, -DEEP)], [(0, 1, 2, 3)], snow)
mesh("Far", [(-40, 10.4, -0.02), (40, 10.4, -0.02), (40, 60, 0.6), (-40, 60, 0.6)], [(0, 1, 2, 3)], snow)
bark = material("Bark", (0.05, 0.035, 0.025))
random.seed(4)
for k in range(70):
    x, y, w = random.uniform(-6, 6), random.uniform(10.8, 17), random.uniform(0.02, 0.14)
    lean = random.uniform(-0.4, 0.4)
    tube(f"Tree {k}", [[(x + lean * z / 3 + w * math.cos(a * math.tau / 10), y + w * math.sin(a * math.tau / 10), z) for a in range(10)] for z in (-0.3, 5)], bark)

boots, legs = [boot(f"Boot{s}", d, rubber) for s, d in (("L", -1), ("R", 1))], [leg(f"Leg{s}", 3 * d, cloth) for s, d in (("L", -1), ("R", 1))]

# One foot's way from one print to the next, 0.7 m on: share of the swing, along the way, height of the heel over its print, pitch of
# the foot (toe down is below 0) and lean of the shin (forward is below 0), degrees. Timing read off the film.
WAY = [(0.0, 0.0, 0.0, 0, -14), (0.14, 0.02, 0.05, -14, -27), (0.28, 0.05, 0.2, -38, -48), (0.4, 0.13, 0.4, -62, -62), (0.52, 0.32, 0.5, -52, -52), (0.64, 0.6, 0.47, -22, -28), (0.76, 0.86, 0.36, 4, -4), (0.88, 0.97, 0.15, 6, 2), (1.0, 1.0, 0.0, 0, 3)]
STEP, SWING, TURN = 0.7, 24, 34


def between(t, k):
    t = min(max(t, 0), 1)
    i = next((i for i in range(len(WAY) - 1) if WAY[i + 1][0] >= t))
    p = [WAY[max(i - 1, 0)][k], WAY[i][k], WAY[i + 1][k], WAY[min(i + 2, len(WAY) - 1)][k]]
    f = (t - WAY[i][0]) / (WAY[i + 1][0] - WAY[i][0])
    m1, m2 = (0 if i == 0 else (p[2] - p[0]) / 2), (0 if i == len(WAY) - 2 else (p[3] - p[1]) / 2)
    return (2 * f**3 - 3 * f * f + 1) * p[1] + (f**3 - 2 * f * f + f) * m1 + (3 * f * f - 2 * f**3) * p[2] + (f**3 - f * f) * m2


for k, (x, y0, starts) in enumerate(((-0.105, 0.35, (44, 112)), (0.105, 0.0, (10, 78)))):
    for f in range(S.frame_start, S.frame_end + 1):
        done = sum(f >= s + SWING for s in starts)
        now = next(((f - s) / SWING for s in starts if s <= f < s + SWING), 0)
        y, z = y0 + STEP * (done + between(now, 1)), -0.3 + between(now, 2)
        # Standing on it, the shin tips forward until the heel leaves.
        last = max([s + SWING for s in starts if f >= s + SWING], default=-20)
        lean = between(now, 4) if now > 0 else 3 - 17 * min((f - last) / 44, 1) if f < max(starts) else 3
        foot = Matrix.Translation((x, y, z)) @ Euler((math.radians(between(now, 3)), 0, math.radians(-4 if k else 4))).to_matrix().to_4x4()
        ankle = foot @ Vector((0, 0, 0.12))
        shin = Matrix.Translation(ankle) @ Euler((math.radians(lean), 0, 0)).to_matrix().to_4x4() @ Matrix.Translation((0, 0, -0.12))
        for o, m in ((boots[k], foot), (legs[k], shin)):
            o.location, o.rotation_euler = m.to_translation(), m.to_euler()
            o.keyframe_insert("location", frame=f)
            o.keyframe_insert("rotation_euler", frame=f)

c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
c.data.lens, c.location, c.rotation_euler = 50, (-0.28, -1.75, 0.42), (math.radians(82.5), 0, math.radians(-3))
S.collection.objects.link(c)
S.camera = c
l = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
l.data.energy, l.data.angle, l.data.color = 1.6, math.radians(12), (1, 0.95, 0.88)
l.rotation_euler = Vector((0.55, -0.25, 0.62)).to_track_quat("Z", "Y").to_euler()
S.collection.objects.link(l)
w = bpy.data.worlds.new("World")
w.use_nodes = True
S.world = w
w.node_tree.nodes["Background"].inputs[0].default_value = (0.82, 0.9, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.75
bpy.ops.wm.save_as_mainfile(filepath=out)
