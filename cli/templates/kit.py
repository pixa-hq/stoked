"""Small helpers for sets made from numbers: boxes, colors, camera, light, painted ground. Meters, Z up.

Stoked reads the plain color, roughness and metal of a Principled BSDF, and a color per point (`paint`). Everything it breaks must be closed and convex: `box`."""
import math
import sys

import bpy
from mathutils import Vector, noise

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene


def start(last, size=(1920, 1080), fps=24):
    S.frame_start, S.frame_end = 1, last
    S.render.fps = fps
    S.render.resolution_x, S.render.resolution_y = size
    S.unit_settings.system = "METRIC"


def tree_of(x):
    if x.node_tree is None:
        x.use_nodes = True
    return x.node_tree


def mat(name, color, rough=0.9, metal=0.0, painted=False):
    m = bpy.data.materials.new(name)
    t = tree_of(m)
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    if painted:
        a = t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "paint"
        t.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def mesh(name, points, faces, m, paint=None, ghost=False):
    """`paint(x, y, z)` gives the color of a point. `ghost`: drawn, but smoke and water pass through it."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(points, [], faces)
    me.materials.append(m)
    if paint:
        c = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        for i, p in enumerate(points):
            c.data[i].color = (*paint(*p), 1)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    if ghost:
        o["stoked_ignore"] = True
    return o


def box(name, lo, hi, m, ghost=False):
    c = Vector([(a + b) / 2 for a, b in zip(lo, hi)])
    v = [Vector((x, y, z)) - c for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    o = mesh(name, v, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], m, ghost=ghost)
    o.location = c
    return o


def rough(x, y, size, k=0.0):
    """Smooth noise in about -1..1, bumps `size` meters wide, finer ones on top."""
    return sum(noise.noise(Vector((x, y, k)) / (size * s) + Vector((k, 0, 0))) * w for s, w in ((1, 1.0), (0.4, 0.5), (0.13, 0.25)))


def ground(name, lo, hi, cell, colors, bump=0.02, patch=3.0):
    """Painted ground with low bumps between two corners (x, y). `colors`: two or three, mixed in patches `patch` meters wide."""
    nx, ny = (max(1, round((b - a) / cell)) for a, b in zip(lo, hi))
    at = lambda i, j: (lo[0] + (hi[0] - lo[0]) * i / nx, lo[1] + (hi[1] - lo[1]) * j / ny)
    # Never below 0: what things land on lies there, and would show through in patches.
    points = [(x, y, 0.003 + bump * max(rough(x, y, 1.2), 0)) for j in range(ny + 1) for x, y in (at(i, j) for i in range(nx + 1))]
    faces = [(k, k + 1, k + nx + 2, k + nx + 1) for j in range(ny) for k in range(j * (nx + 1), j * (nx + 1) + nx)]

    def paint(x, y, z):
        t = min(max(0.5 + 0.4 * rough(x, y, patch, 7.0), 0), 0.999) * (len(colors) - 1)
        a, b = colors[int(t)], colors[int(t) + 1]
        fine = 1 + 0.18 * rough(x, y, 3 * cell, 3.0)
        return [(p + (q - p) * (t % 1)) * fine for p, q in zip(a, b)]
    return mesh(name, points, faces, mat(name, colors[0], 0.95, painted=True), paint, ghost=True)


def ridge(name, y, high, more, wide, cell, color, relief=0.25):
    """The outline of far trees or hills across the view at distance `y`: `high` meters, up to `more` higher or lower in lumps `wide` meters long."""
    half, rows = y * 1.3 + 150, 7
    n = round(2 * half / cell)
    points = []
    for j in range(rows + 1):
        t = j / rows
        for i in range(n + 1):
            x = -half + 2 * half * i / n
            top = high + more * rough(x, y, wide, 5.0) + 0.35 * more * rough(x, y, 4 * cell, 9.0)
            # Lumps stand forward and catch light, gaps lie back in shade; the further away, the less `relief`.
            points.append((x, y + 0.5 * high * t * t + relief * high * rough(x, high * t, 5 * cell, 2.0), top * t ** 0.8 - 1))
    faces = [(k, k + 1, k + n + 2, k + n + 1) for j in range(rows) for k in range(j * (n + 1), j * (n + 1) + n)]

    def paint(x, y0, z):
        return [c * (1 + 1.8 * relief * rough(x, z, 4 * cell, 4.0)) for c in color]
    return mesh(name, points, faces, mat(name, color, 1.0, painted=True), paint, ghost=True)


def camera(at, to, lens=35):
    c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    c.data.lens, c.data.clip_end = lens, 5000
    c.location = at
    c.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    S.collection.objects.link(c)
    S.camera = c


def sun(toward, power, color=(1, 0.93, 0.84), angle=0.6):
    """`toward`: from the set to the sun."""
    l = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    l.data.energy, l.data.angle, l.data.color = power, math.radians(angle), color
    l.rotation_euler = Vector(toward).to_track_quat("Z", "Y").to_euler()
    S.collection.objects.link(l)


def lamp(name, at, watts, color=(1, 0.8, 0.6), radius=0.1):
    """`watts` are Blender's. By day, with a `sun` of 3, a real 300 W LED lamp is about 1: everything is drawn 1/330 as strong as it is.
    More than that drowns a fire in the room. For a brighter room raise `exposure` instead."""
    l = bpy.data.objects.new(name, bpy.data.lights.new(name, "POINT"))
    l.data.energy, l.data.color, l.data.shadow_soft_size = watts, color, radius
    l.location = at
    S.collection.objects.link(l)


def sky(horizon, overhead, strength=1.0):
    w = bpy.data.worlds.new("Sky")
    S.world = w
    b = tree_of(w).nodes["Background"]
    b.inputs[0].default_value, b.inputs[1].default_value = (*horizon, 1), strength
    w["stoked_zenith"] = [c * strength for c in overhead]


def save():
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
