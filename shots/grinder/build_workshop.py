"""The grinder in a furnished workshop. blender -b --factory-startup --python build_workshop.py -- workshop.blend
Then: blender -b workshop.blend --python ../../io/blender/export_scene.py -- scene_workshop.json"""
import math
import random
import sys

import bpy
from mathutils import Vector, noise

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
RUBBER = mat("rubber", (0.015, 0.015, 0.016), 0.6)
RED = mat("red_paint", (0.38, 0.022, 0.015), 0.35)
YELLOW = mat("yellow_paint", (0.55, 0.30, 0.03), 0.45)
WOOD = mat("wood", (0.27, 0.16, 0.08), 0.8)
CARD = mat("cardboard", (0.30, 0.20, 0.12), 0.9)
GALVANIZED = mat("galvanized", (0.33, 0.34, 0.35), 0.5, 1.0)


def painted(name, color, rough):
    """A material whose color comes from the points of the mesh."""
    m = mat(name, color, rough)
    a = m.node_tree.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "paint"
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def mesh(name, verts, faces, m, colors=None, parent=None):
    d = bpy.data.meshes.new(name)
    d.from_pydata([tuple(v) for v in verts], [], faces)
    d.materials.append(m)
    if colors:
        c = d.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        for i, x in enumerate(colors):
            c.data[i].color = (*x, 1)
    o = bpy.data.objects.new(name, d)
    o.parent = parent
    S.collection.objects.link(o)
    return o


def boxes(name, list_, m, parent=None):
    """Many plain boxes in one object: center and size of each."""
    v, f = [], []
    for (x, y, z), (a, b, c) in list_:
        n = len(v)
        v += [(x + i * a / 2, y + j * b / 2, z + k * c / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        f += [tuple(n + q for q in p) for p in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    return mesh(name, v, f, m, parent=parent)


def hose(name, points, r, m, parent=None, sides=10):
    """A round tube along a smooth line through the points."""
    p = [Vector(x) for x in points]
    line = []
    for i in range(len(p) - 1):
        a, b, c, d = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]
        line += [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for t in (k / 8 for k in range(8))]
    line.append(p[-1])
    v, f, side = [], [], None
    for i, x in enumerate(line):
        d = (line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]).normalized()
        side = (side - d * side.dot(d)).normalized() if side else d.orthogonal().normalized()
        up = d.cross(side)
        v += [x + (side * math.cos(t) + up * math.sin(t)) * r for t in (2 * math.pi * k / sides for k in range(sides))]
    for i in range(len(line) - 1):
        f += [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k) for k in range(sides)]
    return mesh(name, v, f, m, parent=parent)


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

# What holds the tool: a slide on a rail over the bench. The carriage goes along, the two rods go up and down in it.
boxes("Posts", [((x, 0.25, 1.17), (0.05, 0.05, 0.64)) for x in (-0.94, 0.24)] + [((x, 0.25, 0.856), (0.11, 0.09, 0.012)) for x in (-0.94, 0.24)], PAINT)
boxes("Rail", [((-0.35, 0.25, 1.46), (1.36, 0.06, 0.06)), ((-0.35, 0.215, 1.475), (1.30, 0.012, 0.012)), ((-0.35, 0.215, 1.445), (1.30, 0.012, 0.012))], GALVANIZED)
bpy.ops.object.empty_add(location=(0, 0, 0))
slide = bpy.context.object
slide.name = "Slide"
HX, HY = -0.124, 0.13
boxes("Carriage", [((HX, 0.175, 1.46), (0.17, 0.07, 0.13)), ((HX, HY - 0.005, 1.46), (0.13, 0.05, 0.10))], YELLOW, slide)
boxes("Bolts", [((HX + x, 0.135, 1.46 + z), (0.012, 0.09, 0.012)) for x in (-0.07, 0.07) for z in (-0.05, 0.05)], STEEL, slide)
for i, x in enumerate((-0.035, 0.035)):
    cyl(f"Rod{i}", (HX + x, HY, 0.47), 0.009, 0.74, STEEL, parent=tool, seg=20)
boxes("Arm", [((HX, 0.045, 0.092), (0.05, 0.21, 0.026)), ((HX, HY, 0.10), (0.11, 0.035, 0.045))], YELLOW, tool)
cyl("Clamp", on_body(0.13), 0.040, 0.045, STEEL, (0, tilt, 0), tool)
hose("Cable", [on_body(0.315), (-0.37, -0.055, 0.115), (-0.43, -0.03, 0.17), (-0.40, 0.05, 0.33), (-0.27, 0.11, 0.52), (-0.19, 0.13, 0.72), (-0.17, 0.13, 0.9)], 0.0055, RUBBER, tool)

# On and under the bench.
boxes("Drawers", [((-0.62, 0.02, 0.56), (0.46, 0.44, 0.44))], PAINT)
boxes("DrawerFronts", [((-0.62, -0.207, z), (0.43, 0.016, h)) for z, h in ((0.72, 0.09), (0.61, 0.10), (0.445, 0.19))], RED)
boxes("DrawerPulls", [((-0.62, -0.225, z), (0.14, 0.012, 0.014)) for z in (0.735, 0.63, 0.50)], STEEL)
boxes("LowShelf", [((-0.35, 0, 0.2), (1.2, 0.5, 0.025))], WOOD)
boxes("Cartons", [((-0.02, 0.03, 0.30), (0.26, 0.3, 0.17)), ((-0.04, 0.06, 0.43), (0.2, 0.22, 0.09)), ((-0.66, 0.02, 0.275), (0.3, 0.32, 0.12))], CARD)
cyl("TinA", (0.18, -0.2, 0.895), 0.036, 0.09, RED, seg=32)
cyl("TinB", (0.09, -0.24, 0.875), 0.028, 0.05, STEEL, seg=32)
cyl("Hammer", (-0.72, -0.2, 0.866), 0.013, 0.3, WOOD, (0, math.pi / 2, 0.25), seg=16)
boxes("HammerHead", [((-0.575, -0.163, 0.868), (0.028, 0.11, 0.03))], STEEL)
random.seed(4)
boxes("Swarf", [((random.gauss(0.05, 0.16), random.uniform(-0.26, 0.2), 0.8515), (random.uniform(0.002, 0.009), random.uniform(0.002, 0.006), 0.003)) for _ in range(160)], STEEL)
# Steel in stock, leaning on the wall, and offcuts on the floor.
for i, x in enumerate((0.16, 0.24, 0.31)):
    cyl(f"Stock{i}", (x - 0.03 * i, 2.42, 1.05), 0.018 + 0.004 * i, 2.15, GALVANIZED, (math.radians(-6.5), math.radians(2 + i), 0), seg=16)
boxes("Offcuts", [((0.72, 0.55, 0.02), (0.22, 0.04, 0.04)), ((0.98, 0.42, 0.015), (0.09, 0.05, 0.03)), ((0.55, 0.8, 0.02), (0.04, 0.16, 0.04))], GALVANIZED)

# The wall: blocks that stand a little proud of their joints, each of its own tone, dark with splashes near the floor.
verts, faces, colors = [], [], []
random.seed(11)
W, H = 0.40, 0.20
for row in range(18):
    for k in range(-6, 14):
        x, z = k * W + (row % 2) * W / 2, row * H
        tone, n = random.uniform(0.75, 1.2), len(verts)
        for a, b, y in ((0, 0, 2.55), (1, 0, 2.55), (1, 1, 2.55), (0, 1, 2.55), (0.018, 0.035, 2.541), (0.982, 0.035, 2.541), (0.982, 0.965, 2.541), (0.018, 0.965, 2.541)):
            p = (x + a * W, y, z + b * H)
            low = min(1, 0.45 + 0.75 * p[2])
            c = tone * low * (1 + 0.5 * noise.noise(Vector((p[0] * 0.9, 0, p[2] * 0.9))))
            # Painted to the height of a man, bare above.
            verts.append(p)
            colors.append(tuple(c * q for q in ((0.055, 0.105, 0.10) if row < 6 else (0.20, 0.19, 0.17))))
        faces += [tuple(n + q for q in f) for f in ((4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
mesh("Blocks", verts, faces, painted("blocks", (0.1, 0.1, 0.1), 0.75), colors)
# The floor: worn, stained, with a painted line and saw cuts.
verts, faces, colors = [], [], []
NX, NY, STEP = 104, 78, 0.065
for j in range(NY):
    for i in range(NX):
        x, y = -2.6 + i * STEP, -2.5 + j * STEP
        v = Vector((x, y, 0))
        c = 1 + 0.35 * noise.fractal(v * 0.8, 1, 2, 5) + 0.15 * noise.noise(v * 9)
        stain = max(0, noise.noise(v * 1.3 + Vector((7, 3, 0))) - 0.18) * 2.6
        c *= 1 - min(0.75, stain)
        if abs(y - 1.75) < 0.05 and noise.noise(v * 6) > -0.25:
            colors.append((0.42 * c, 0.27 * c, 0.05 * c))
        else:
            colors.append((0.15 * c, 0.143 * c, 0.135 * c))
        verts.append((x, y, 0.0006))
faces = [(j * NX + i, j * NX + i + 1, (j + 1) * NX + i + 1, (j + 1) * NX + i) for j in range(NY - 1) for i in range(NX - 1)]
mesh("FloorWorn", verts, faces, painted("floor_worn", (0.13, 0.125, 0.12), 0.38), colors)

# Tools on a board, a switch box with its conduit, an extinguisher.
boxes("Board", [((-0.55, 2.53, 1.55), (1.25, 0.02, 0.75))], WOOD)
hang = []
for i in range(6):
    x, long = -1.02 + 0.13 * i, 0.34 - 0.035 * i
    hang += [((x, 2.51, 1.80 - long / 2), (0.018, 0.008, long)), ((x, 2.51, 1.80), (0.042, 0.01, 0.03)), ((x, 2.51, 1.80 - long), (0.036, 0.01, 0.03))]
hang += [((-0.12, 2.505, 1.62), (0.02, 0.012, 0.42)), ((-0.12, 2.50, 1.84), (0.12, 0.02, 0.03)), ((-0.52, 2.505, 1.32), (0.6, 0.012, 0.035))]
boxes("Wrenches", hang, STEEL)
boxes("SwitchBox", [((0.42, 2.49, 1.5), (0.18, 0.1, 0.26))], GALVANIZED)
boxes("Conduit", [((0.42, 2.52, 2.4), (0.022, 0.022, 1.6)), ((0.42, 2.52, 0.75), (0.022, 0.022, 1.25))], GALVANIZED)
cyl("Extinguisher", (2.52, 2.42, 1.0), 0.075, 0.42, RED, seg=40)
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=12, radius=0.075, location=(2.52, 2.42, 1.21))
keep("ExtinguisherTop", RED)
boxes("ExtinguisherValve", [((2.52, 2.42, 1.31), (0.03, 0.03, 0.07)), ((2.52, 2.38, 1.35), (0.025, 0.13, 0.02))], RUBBER)
hose("ExtinguisherHose", [(2.52, 2.38, 1.31), (2.43, 2.33, 1.28), (2.42, 2.33, 1.1), (2.44, 2.34, 0.92)], 0.012, RUBBER)
# Boards nailed round the crate, and hoops round the drum beside it.
slats = [((1.5, 0.965, z), (0.63, 0.018, 0.11)) for z in (0.07, 0.2, 0.33)] + [((x, 0.955, 0.2), (0.07, 0.02, 0.4)) for x in (1.23, 1.77)]
slats += [((1.19, 1.2, z), (0.018, 0.47, 0.11)) for z in (0.07, 0.2, 0.33)] + [((1.18, y, 0.2), (0.02, 0.07, 0.4)) for y in (1.0, 1.4)]
boxes("Slats", slats + [((1.5, 1.2 + 0.15 * k, 0.409), (0.64, 0.13, 0.018)) for k in (-1, 0, 1)], WOOD)
cyl("Drum", (2.25, 1.55, 0.44), 0.285, 0.88, PAINT, seg=64)
for i, z in enumerate((0.02, 0.30, 0.59, 0.865)):
    cyl(f"Hoop{i}", (2.25, 1.55, z), 0.295, 0.022, PAINT, seg=64)
hose("AirLine", [(2.9, 2.15, 1.5), (2.75, 1.9, 1.2), (2.7, 1.6, 0.4), (2.4, 1.05, 0.02), (1.9, 0.75, 0.014), (1.55, 0.62, 0.014), (1.25, 0.78, 0.014), (1.0, 0.95, 0.014), (0.6, 1.3, 0.014), (0.1, 1.5, 0.014)], 0.011, YELLOW)
boxes("ShelfLoad", [((1.22, 2.27, 1.155), (0.22, 0.26, 0.17)), ((1.72, 2.25, 1.755), (0.24, 0.24, 0.17)), ((1.0, 2.28, 1.74), (0.16, 0.22, 0.14))], CARD)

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
    slide.location = (x, 0, 0)
    slide.keyframe_insert("location", frame=f)


def curves(o):
    a = o.animation_data.action
    return [c for l in a.layers for s in l.strips for b in s.channelbags for c in b.fcurves]


# Vector handles: the disc must stay on the beam between contact keys.
for c in [*curves(tool), *curves(slide)]:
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
light("Shelf lamp", (1.35, 1.95, 2.25), 16, (1.0, 0.76, 0.5), 0.05)
w = bpy.data.worlds.new("World")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.015, 0.02, 1)

bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
