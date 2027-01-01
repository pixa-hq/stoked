"""Original grinder set. blender -b --factory-startup --python build_set.py -- set.blend"""
import math
import sys

import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end = 1001, 1096
S.render.fps = 24
S.render.resolution_x, S.render.resolution_y = 1280, 720
S.unit_settings.system = "METRIC"


def mat(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


CONCRETE = mat("concrete", (0.13, 0.125, 0.12), 0.32)
WALL = mat("wall", (0.10, 0.11, 0.125), 0.9)
STEEL = mat("steel", (0.42, 0.43, 0.45), 0.35, 1.0)
PAINT = mat("bench_paint", (0.05, 0.10, 0.12), 0.5)
BODY = mat("tool_body", (0.45, 0.10, 0.02), 0.45)
DISC = mat("abrasive", (0.06, 0.055, 0.05), 0.9)


def keep(name, m, parent=None):
    o = bpy.context.object
    o.name = name
    o.data.materials.append(m)
    o.parent = parent
    return o


def box(name, center, size, m, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    bpy.context.object.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    b = bpy.context.object.modifiers.new("Bevel", "BEVEL")
    b.width, b.segments = min(0.004, min(size) * 0.12), 2
    return keep(name, m, parent)


def cyl(name, center, r, depth, m, rot=(0, 0, 0), parent=None, seg=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=seg, radius=r, depth=depth, location=center, rotation=rot)
    return keep(name, m, parent)


box("Floor", (0, 0, -0.05), (14, 9, 0.1), CONCRETE)
box("Wall", (0, 2.6, 1.75), (14, 0.1, 3.5), WALL)
box("BenchTop", (-0.35, 0, 0.82), (1.3, 0.6, 0.06), PAINT)
for i, (x, y) in enumerate([(-0.93, -0.23), (0.23, -0.23), (-0.93, 0.23), (0.23, 0.23)]):
    box(f"Leg{i}", (x, y, 0.395), (0.06, 0.06, 0.79), PAINT)
box("Vise", (-0.35, 0, 0.866), (0.2, 0.11, 0.032), PAINT)
box("JawFront", (-0.35, -0.045, 0.905), (0.16, 0.035, 0.06), BODY)
box("JawBack", (-0.35, 0.045, 0.905), (0.16, 0.035, 0.06), BODY)
cyl("Screw", (-0.35, -0.13, 0.9), 0.012, 0.15, STEEL, (math.pi / 2, 0, 0))
cyl("Tommy", (-0.35, -0.2, 0.9), 0.006, 0.2, STEEL, (0, math.radians(35), 0))
BEAM_TOP = 0.96
box("Beam", (-0.1, 0, BEAM_TOP - 0.025), (0.9, 0.05, 0.05), STEEL)

# The tool origin is the disc centre. Disc spins about its local Z, which lies along world Y.
R = 0.0625
bpy.ops.object.empty_add(location=(0, 0, 0))
tool = bpy.context.object
tool.name = "Grinder"
disc = cyl("Disc", (0, 0, 0), R, 0.003, DISC, (math.pi / 2, 0, 0), tool, seg=192)
disc["stoked_spin_rps"] = 140.0
cyl("Flange", (0, -0.004, 0), 0.02, 0.012, STEEL, (math.pi / 2, 0, 0), tool)
cyl("Head", (0, -0.05, 0), 0.03, 0.07, STEEL, (math.pi / 2, 0, 0), tool)
tilt = math.radians(-72)
along = Vector((-math.cos(math.radians(18)), 0, math.sin(math.radians(18))))


def on_body(d):
    p = along * d
    return (p.x, -0.055, p.z)


cyl("Collar", on_body(0.045), 0.034, 0.05, STEEL, (0, tilt, 0), tool)
cyl("Body", on_body(0.15), 0.033, 0.17, BODY, (0, tilt, 0), tool)
cyl("Grip", on_body(0.275), 0.027, 0.09, DISC, (0, tilt, 0), tool)
cyl("SideHandle", (-0.015, -0.055, 0.085), 0.013, 0.12, DISC, (0, 0, 0), tool)
# Guard: a half ring over the top of the disc, open toward the work.
import bmesh
bm = bmesh.new()
rows = []
N = 28
for i in range(N + 1):
    a = math.radians(5 + 185 * i / N)
    c, k = math.cos(a), math.sin(a)
    rows.append([bm.verts.new((r * c, y, r * k)) for r, y in ((0.03, -0.012), (0.071, -0.012), (0.071, 0.012), (0.0725, 0.012), (0.0725, -0.0135), (0.03, -0.0135))])
for p, q in zip(rows, rows[1:]):
    for j in range(6):
        bm.faces.new((p[j], p[(j + 1) % 6], q[(j + 1) % 6], q[j]))
bm.faces.new(rows[0][::-1])
bm.faces.new(rows[-1])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("Guard")
bm.to_mesh(me)
guard = bpy.data.objects.new("Guard", me)
guard.data.materials.append(STEEL)
guard.parent = tool
S.collection.objects.link(guard)

# Background: a parts shelf, a gas bottle and a crate, so the light has something to find.
box("ShelfA", (1.35, 2.3, 1.05), (1.7, 0.4, 0.035), PAINT)
box("ShelfB", (1.35, 2.3, 1.65), (1.7, 0.4, 0.035), PAINT)
for i, x in enumerate((0.52, 2.18)):
    box(f"Upright{i}", (x, 2.3, 1.0), (0.05, 0.4, 2.0), PAINT)
for i, (x, z, r, h) in enumerate([(0.75, 1.0675, .07, .2), (0.95, 1.0675, .05, .28), (1.55, 1.0675, .09, .16), (1.9, 1.0675, .06, .3),
                                  (0.8, 1.6675, .08, .22), (1.2, 1.6675, .06, .16), (1.42, 1.6675, .06, .16), (1.95, 1.6675, .1, .25)]):
    cyl(f"Can{i}", (x, 2.27, z + h / 2), r, h, (STEEL, BODY, PAINT)[i % 3])
cyl("Bottle", (2.9, 2.2, 0.7), 0.115, 1.4, BODY)
cyl("BottleNeck", (2.9, 2.2, 1.46), 0.04, 0.12, STEEL)
box("Crate", (1.5, 1.2, 0.2), (0.6, 0.45, 0.4), PAINT)
cyl("Pipe", (0, 2.5, 2.35), 0.045, 12, STEEL, (0, math.pi / 2, 0))

TOUCH = BEAM_TOP + R - 0.0005
keys = [(1001, -0.02, 0.16), (1008, 0.02, 0.07), (1013, 0.06, 0.0), (1036, 0.17, 0.0),
        (1060, 0.27, 0.0), (1066, 0.25, 0.07), (1096, 0.12, 0.17)]
for f, x, lift in keys:
    tool.location = (x, 0, TOUCH + lift)
    tool.keyframe_insert("location", frame=f)


def curves(o):
    a = o.animation_data.action
    return [c for l in a.layers for s in l.strips for b in s.channelbags for c in b.fcurves]


# Vector handles: the disc must stay on the beam between contact keys.
for c in curves(tool):
    for k in c.keyframe_points:
        k.interpolation = "LINEAR" if c.array_index == 2 else "BEZIER"


def camera(name, keys, target, lens):
    d = bpy.data.cameras.new(name)
    d.lens = lens
    o = bpy.data.objects.new(name, d)
    S.collection.objects.link(o)
    for f, loc in keys:
        o.location = loc
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
        o.keyframe_insert("location", frame=f)
        o.keyframe_insert("rotation_quaternion", frame=f)
    return o


S.camera = camera("Track", [(1001, (0.45, -2.5, 1.22)), (1096, (0.95, -2.4, 1.16))], (0.85, 0, 0.88), 30)
camera("Reverse", [(1001, (3.4, 1.9, 1.5))], (0.4, 0, 0.7), 35)


def light(name, loc, watts, color, r):
    d = bpy.data.lights.new(name, "POINT")
    d.energy, d.color, d.shadow_soft_size = watts, color, r
    o = bpy.data.objects.new(name, d)
    o.location = loc
    S.collection.objects.link(o)


light("Key", (-2.0, -1.6, 2.7), 85, (0.55, 0.74, 1.0), 0.35)
light("Rim", (-0.9, 1.9, 2.2), 50, (0.60, 0.78, 1.0), 0.2)
light("Practical", (3.9, 1.6, 2.4), 45, (1.0, 0.70, 0.42), 0.12)
w = bpy.data.worlds.new("World")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.015, 0.02, 1)

bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
