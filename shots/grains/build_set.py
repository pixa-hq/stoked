"""Sets for the grains examples. blender -b --python build_set.py -- OUT.blend pour|step"""
import math
import sys

import bpy
from mathutils import Vector

out, which = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.fps, S.frame_start = 24, 1
S.render.resolution_x, S.render.resolution_y = 1280, 720


def material(name, color, rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def box(name, lo, hi, mat):
    x, y, z = zip(lo, hi)
    v = [(x[i & 1], y[i >> 1 & 1], z[i >> 2]) for i in range(8)]
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    o = bpy.data.objects.new(name, me)
    me.materials.append(mat)
    S.collection.objects.link(o)
    return o


def camera(at, to, lens):
    c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    c.data.lens = lens
    c.location = at
    c.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    S.collection.objects.link(c)
    S.camera = c


def sun(toward, power, angle=0.53):
    l = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    l.data.energy, l.data.angle, l.data.color = power, math.radians(angle), (1, 0.93, 0.82)
    l.rotation_euler = Vector(toward).to_track_quat("Z", "Y").to_euler()
    S.collection.objects.link(l)


w = bpy.data.worlds.new("World")
w.use_nodes = True
S.world = w
w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.7, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.8

if which == "pour":
    S.frame_end = 96
    box("Floor", (-6, -6, -0.2), (6, 6, 0), material("Concrete", (0.32, 0.31, 0.29)))
    box("Block", (-0.25, -0.22, 0), (0.15, 0.18, 0.3), material("Wood", (0.35, 0.2, 0.1), 0.6))
    m = bpy.data.meshes.new("Spout")
    ring = [(0.06 * math.cos(k * math.tau / 32), 0.06 * math.sin(k * math.tau / 32)) for k in range(32)]
    m.from_pydata([(x, y, z) for z in (1.15, 1.25) for x, y in ring], [], [tuple(range(31, -1, -1)), tuple(range(32, 64))] + [(k, (k + 1) % 32, 32 + (k + 1) % 32, 32 + k) for k in range(32)])
    m.materials.append(material("Sand", (0.5, 0.38, 0.22)))
    S.collection.objects.link(bpy.data.objects.new("Spout", m))
    camera((1.5, -2.2, 1.0), (0, 0, 0.32), 40)
    sun((-0.7, -0.35, 0.7), 4)
else:
    S.frame_end = 48
    snow = material("Snow", (0.9, 0.92, 0.95))
    box("Ground", (-3, -3, -0.4), (3, 3, -0.2), snow)
    box("Snow", (-0.8, -0.8, -0.2), (0.8, 0.8, 0), snow)
    # A sole with a heel, pressed down, rolled forward and lifted.
    sole = box("Sole", (-0.055, -0.15, 0), (0.055, 0.15, 0.09), material("Rubber", (0.04, 0.04, 0.045), 0.7))
    heel = box("Heel", (-0.045, -0.15, -0.035), (0.045, -0.06, 0.0), sole.data.materials[0])
    heel.parent = sole
    for f, z, y, tilt in ((1, 0.25, -0.1, 0.35), (10, -0.05, 0, 0.1), (16, -0.09, 0, 0), (24, -0.09, 0.01, -0.1), (32, 0.12, 0.05, -0.5), (40, 0.45, 0.2, -0.6)):
        sole.location, sole.rotation_euler = (0, y, z), (tilt, 0, 0)
        sole.keyframe_insert("location", frame=f)
        sole.keyframe_insert("rotation_euler", frame=f)
    camera((0.75, -0.85, 0.55), (0, 0, -0.03), 45)
    sun((-0.8, 0.25, 0.35), 4)
bpy.ops.wm.save_as_mainfile(filepath=out)
