"""Original loading bay. blender -b --factory-startup --python build_set.py -- set.blend"""
import sys

import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.frame_start, S.frame_end = 1001, 1084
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


FLOOR, WALL = mat("floor", (0.10, 0.10, 0.10), 0.3), mat("wall", (0.16, 0.15, 0.14), 0.8)


def box(name, lo, hi, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=[(a + b) / 2 for a, b in zip(lo, hi)])
    o = bpy.context.object
    o.name = name
    o.scale = [b - a for a, b in zip(lo, hi)]
    o.data.materials.append(m)


box("Floor", (-12, -14, -0.1), (12, 4.1, 0), FLOOR)
box("FrontLeft", (-12, 1.5, 0), (-2, 1.7, 5), WALL)
box("FrontRight", (2, 1.5, 0), (12, 1.7, 5), WALL)
box("Header", (-2, 1.5, 3), (2, 1.7, 5), WALL)
box("Canopy", (-2.6, -0.2, 3.2), (2.6, 1.5, 3.4), WALL)
box("BayLeft", (-2.8, 1.7, 0), (-2.6, 4, 3.4), WALL)
box("BayRight", (2.6, 1.7, 0), (2.8, 4, 3.4), WALL)
box("BayBack", (-2.8, 4, 0), (2.8, 4.1, 3.4), WALL)
box("BayRoof", (-2.8, 1.7, 3.4), (2.8, 4.1, 3.6), WALL)

c = bpy.data.cameras.new("Track")
c.lens = 28
cam = bpy.data.objects.new("Track", c)
S.collection.objects.link(cam)
cam.location = (2.6, -8.6, 1.6)
cam.rotation_euler = (Vector((0, 0.5, 2.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
S.camera = cam

for name, loc, watts, color in (("Moon", (-7, -6, 7), 900, (0.55, 0.7, 1)), ("Street", (8, -3, 6), 350, (1, 0.75, 0.5))):
    l = bpy.data.lights.new(name, "POINT")
    l.energy, l.color, l.shadow_soft_size = watts, color, 0.6
    o = bpy.data.objects.new(name, l)
    o.location = loc
    S.collection.objects.link(o)

w = bpy.data.worlds.new("Night")
S.world = w
if w.node_tree is None:
    w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.01, 0.013, 0.02, 1)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
