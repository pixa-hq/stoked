"""Original eight-floor concrete block on a cleared lot.
Blender -b --factory-startup --python build_set.py -- set.blend

Everything under Tower is a convex block touching its neighbors face to face, so `fracture` can cut and glue it."""
import math
import sys

import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end = 1001, 1168
S.render.fps = 24
S.render.resolution_x, S.render.resolution_y = 1920, 1080
S.unit_settings.system = "METRIC"


def mat(name, color, rough):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


CONCRETE, PANEL, EARTH, STREET, FAR = (mat("concrete", (0.36, 0.34, 0.31), 0.9), mat("panel", (0.52, 0.47, 0.39), 0.85),
                                       mat("earth", (0.21, 0.17, 0.125), 1.0), mat("street", (0.09, 0.09, 0.092), 0.9), mat("far", (0.27, 0.25, 0.24), 0.9))
TOWER = bpy.data.objects.new("Tower", None)
S.collection.objects.link(TOWER)
CUBE = {}


def box(name, lo, hi, m, parent=None):
    """Real corner coordinates, no scale."""
    v = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([[p - q for p, q in zip(x, c)] for x in v], [], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    o.location, o.parent = c, parent
    S.collection.objects.link(o)


FLOORS, BAYS, DEEP, SPAN, HIGH, SLAB, COL = 8, 5, 2, 5.0, 3.2, 0.25, 0.5
W, D = BAYS * SPAN, DEEP * SPAN
for f in range(FLOORS):
    z = f * HIGH
    top = z + HIGH - SLAB
    for i in range(BAYS + 1):
        for j in range(DEEP + 1):
            x, y = i * SPAN, j * SPAN
            box(f"Column.{f}.{i}.{j}", (x - COL / 2, y - COL / 2, z), (x + COL / 2, y + COL / 2, top), CONCRETE, TOWER)
    box(f"Slab.{f}", (-0.6, -0.6, top), (W + 0.6, D + 0.6, z + HIGH), CONCRETE, TOWER)
    if f == 0:
        continue
    # Panels stand on the slab below: a sill under each window, and piers either side of it.
    for i in range(BAYS):
        a, b = i * SPAN + COL / 2, (i + 1) * SPAN - COL / 2
        for side, (y0, y1) in enumerate(((-0.12, 0.08), (D - 0.08, D + 0.12))):
            box(f"Sill.{f}.{i}.{side}", (a, y0, z), (b, y1, z + 1.0), PANEL, TOWER)
            box(f"PierA.{f}.{i}.{side}", (a, y0, z + 1.0), (a + 0.9, y1, top), PANEL, TOWER)
            box(f"PierB.{f}.{i}.{side}", (b - 0.9, y0, z + 1.0), (b, y1, top), PANEL, TOWER)
    for j in range(DEEP):
        a, b = j * SPAN + COL / 2, (j + 1) * SPAN - COL / 2
        for side, (x0, x1) in enumerate(((-0.12, 0.08), (W - 0.08, W + 0.12))):
            box(f"End.{f}.{j}.{side}", (x0, a, z), (x1, b, top), PANEL, TOWER)
box("RoofHouse", (10.3, 3.0, FLOORS * HIGH), (14.7, 7.0, FLOORS * HIGH + 2.6), PANEL, TOWER)

box("Ground", (-400, -400, -6), (400, 400, 0), EARTH)
box("Street", (-400, -31, 0), (400, -22, 0.02), STREET)
for i, (x, y, w, d, h) in enumerate(((-62, 60, 26, 14, 21), (-26, 74, 30, 16, 30), (16, 80, 22, 14, 17), (48, 66, 34, 16, 26), (92, 62, 24, 18, 36), (-105, 70, 30, 18, 28), (130, 90, 30, 18, 24))):
    box(f"Far.{i}", (x, y, 0), (x + w, y + d, h), FAR)

c = bpy.data.cameras.new("Tripod")
c.lens = 40
c.clip_end = 3000
cam = bpy.data.objects.new("Tripod", c)
S.collection.objects.link(cam)
cam.location = (-20, -56, 2.2)
cam.rotation_euler = (Vector((12.5, 5, 11.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
S.camera = cam

l = bpy.data.lights.new("Sun", "SUN")
l.energy, l.color, l.angle = 3.6, (1.0, 0.92, 0.8), math.radians(0.6)
o = bpy.data.objects.new("Sun", l)
o.rotation_euler = Vector((-0.75, -0.6, 0.62)).to_track_quat("Z", "Y").to_euler()
S.collection.objects.link(o)

w = bpy.data.worlds.new("Haze")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.60, 0.66, 0.74, 1)
w["stoked_zenith"] = (0.26, 0.38, 0.60)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
