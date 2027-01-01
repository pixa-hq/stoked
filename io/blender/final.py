"""Put a finished effect into a copy of the open scene and render it.

blender -b set.blend --python final.py -- FOLDER

Reads FOLDER/final.cache/final.json and writes FOLDER/final.blend: the scene as it was, plus the collection
"Stoked" with the effect. Objects that broke are hidden, not removed. The file plays without Stoked; meshes,
points and smoke are read from FOLDER/final.cache, so keep the two together. FOLDER needs nothing else: draw.py draws it anywhere.
"""
import ctypes
import glob
import json
import os
import runpy
import shutil
import sys
import threading
import time

import bpy
import numpy as np
from mathutils import Vector


def live_with(parent):
    """End when the program that started this Blender ends, however it ends: nobody would wait for the pictures, and the card would stay taken."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, 9, 0, 0, 0)      # PR_SET_PDEATHSIG, SIGKILL

    def watch():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)
    if os.getppid() != parent:
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


if os.environ.get("STOKED_PARENT"):
    live_with(int(os.environ["STOKED_PARENT"]))

folder = sys.argv[sys.argv.index("--") + 1]
cache = os.path.join(folder, "final.cache")
plan = json.load(open(os.path.join(cache, "final.json")))
draw = json.load(open(os.path.join(cache, "draw.json")))
S = bpy.context.scene
start = time.time()
set_folder = os.path.dirname(bpy.data.filepath)
# Saved first, so that paths of the cache are relative to the new file and not to the scene's.
bpy.context.preferences.filepaths.save_version = 0  # no final.blend1
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "final.blend"))
home = bpy.data.collections.new("Stoked")
S.collection.children.link(home)


def tree(owner):
    if owner.node_tree is None:
        owner.use_nodes = True
    return owner.node_tree


class Nodes:
    """Geometry nodes, written as calls: n("Type", {input: value or socket}, property=value) gives the node."""

    def __init__(self, name):
        self.t = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        self.t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.given = self.t.nodes.new("NodeGroupInput").outputs[0]
        self.taken = self.t.nodes.new("NodeGroupOutput").inputs[0]

    def __call__(self, kind, inputs=(), **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in dict(inputs).items():
            s = n.inputs[k] if isinstance(k, int) else next(s for s in n.inputs if s.identifier == k)
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v
        n.location = (220 * (len(self.t.nodes) % 12), -260 * (len(self.t.nodes) // 12))
        return n

    def math(self, op, *a):
        return self("ShaderNodeMath", dict(enumerate(a)), operation=op).outputs[0]

    def whole(self, op, *a):
        return self("FunctionNodeIntegerMath", dict(enumerate(a)), operation=op).outputs[0]

    def read(self, name, kind="FLOAT"):
        return next(s for s in self("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs if s.enabled and s.name == "Attribute")

    def end(self, socket):
        self.t.links.new(socket, self.taken)


def show(name, data, nodes=None):
    o = bpy.data.objects.new(name, data)
    home.objects.link(o)
    if nodes:
        o.modifiers.new("Stoked", "NODES").node_group = nodes.t
    return o


def broken(name):
    """The scene's material, times the color of the piece: fresh breaks are not the color of the paint."""
    m = bpy.data.materials[name].copy()
    m.name = f"{name} (broken)"
    t = tree(m)
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    base = b.inputs["Base Color"]
    tint, mix = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeMix")
    tint.attribute_name = "stoked_color"
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    a, c, factor = (next(s for s in mix.inputs if s.identifier == k) for k in ("A_Color", "B_Color", "Factor_Float"))
    factor.default_value = 1
    if not base.links:
        a.default_value = base.default_value
    elif base.links[0].from_node.type == "ATTRIBUTE":
        a.default_value = (1, 1, 1, 1)  # per-point paint is lost when a thing is cut up
    else:
        t.links.new(base.links[0].from_socket, a)
    t.links.new(tint.outputs["Color"], c)
    t.links.new(next(s for s in mix.outputs if s.identifier == "Result_Color"), base)
    return m


def pieces(name, l):
    raw = open(os.path.join(cache, "pieces.bin"), "rb").read()
    at = 0

    def take(kind, *shape):
        nonlocal at
        a = np.frombuffer(raw, kind, int(np.prod(shape)), at).reshape(shape)
        at += a.nbytes
        return a

    n, points, triangles, count = l["pieces"], l["points"], l["triangles"], l["poses"]
    where, faces, owner = take("<f4", points, 3), take("<i4", triangles, 3), take("<i4", points)
    color, slot, p, q = take("<f4", points, 3), take("<i4", triangles), take("<f4", count * n, 3), take("<f4", count * n, 4)
    # q and -q are one rotation: keep the same sign from frame to frame, or pieces turn the long way round in between.
    q = q.reshape(count, n, 4).copy()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(2, keepdims=True) < 0, -1, 1), axis=0)
    me = bpy.data.meshes.new(name)
    me.vertices.add(points)
    me.vertices.foreach_set("co", where.ravel())
    me.loops.add(triangles * 3)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(triangles)
    me.polygons.foreach_set("loop_start", np.arange(triangles, dtype=np.int32) * 3)
    for m in l["materials"]:
        me.materials.append(broken(m))
    me.polygons.foreach_set("material_index", slot)
    me.attributes.new("piece", "INT", "POINT").data.foreach_set("value", owner)
    me.attributes.new("stoked_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[color, np.ones(points, "f4")].ravel())
    me.update(calc_edges=True)
    me.shade_flat()

    table = bpy.data.meshes.new(f"{name} poses")   # frame after frame, one point per piece
    table.vertices.add(count * n)
    table.vertices.foreach_set("co", p.ravel())
    table.attributes.new("turn", "QUATERNION", "POINT").data.foreach_set("value", q.ravel())
    poses = show(table.name, table)
    poses.hide_render = poses.hide_viewport = True

    g = Nodes("Stoked pieces")
    info = g("GeometryNodeObjectInfo", {"Object": poses}).outputs["Geometry"]
    frame = g("GeometryNodeInputSceneTime").outputs["Frame"]
    frame = g("ShaderNodeClamp", {0: g.math("SUBTRACT", frame, l["start"]), 1: 0, 2: count - 1}).outputs[0]
    one = g.math("FLOOR", frame)
    two = g.math("MINIMUM", g.math("ADD", one, 1), count - 1)
    piece, place = g.read("piece", "INT"), g("GeometryNodeInputPosition").outputs[0]
    turn = g.read("turn", "QUATERNION")

    def pose(f, value, kind):
        return g("GeometryNodeSampleIndex", {0: info, 1: value, 2: g.whole("ADD", g.whole("MULTIPLY", f, n), piece)}, data_type=kind).outputs[0]

    pa, pb = (pose(f, place, "FLOAT_VECTOR") for f in (one, two))
    qa, qb = (pose(f, turn, "QUATERNION") for f in (one, two))
    part = g.math("SUBTRACT", frame, one)
    # A piece that was blown to dust is far away in the next frame: it goes at once, without a streak.
    jump = g.math("GREATER_THAN", g("ShaderNodeVectorMath", {0: pa, 1: pb}, operation="DISTANCE").outputs["Value"], 400)
    part = g("ShaderNodeMix", {"Factor_Float": jump, "A_Float": part, "B_Float": g.math("ROUND", part)}).outputs[0]
    where = g("ShaderNodeMix", {"Factor_Float": part, "A_Vector": pa, "B_Vector": pb}, data_type="VECTOR")
    turned = g("ShaderNodeMix", {"Factor_Float": part, "A_Rotation": qa, "B_Rotation": qb}, data_type="ROTATION")
    result = lambda m, k: next(s for s in m.outputs if s.identifier == f"Result_{k}")
    moved = g("FunctionNodeRotateVector", {0: place, 1: result(turned, "Rotation")}).outputs[0]
    moved = g("ShaderNodeVectorMath", {0: moved, 1: result(where, "Vector")}, operation="ADD").outputs[0]
    g.end(g("GeometryNodeSetPosition", {"Geometry": g.given, "Position": moved}).outputs[0])
    show(name, me, g)


def grainy(t, b, size, lump):
    """Bumps and spots from `size` to `lump` meters on the material of `b`, moving along with the mesh."""
    new, link = t.nodes.new, t.links.new
    drift, place, start, noise, range_, mix, bump = (new(x) for x in ("ShaderNodeAttribute", "ShaderNodeNewGeometry", "ShaderNodeVectorMath", "ShaderNodeTexNoise", "ShaderNodeMapRange", "ShaderNodeVectorMath", "ShaderNodeBump"))
    drift.attribute_name, start.operation, mix.operation = "stoked_drift", "SUBTRACT", "SCALE"
    noise.inputs["Scale"].default_value = 1 / (3 * lump)
    noise.inputs["Detail"].default_value = max(1, np.log2(3 * lump / size))
    noise.inputs["Roughness"].default_value = 0.75
    for k, v in (("From Min", 0.25), ("From Max", 0.75), ("To Min", 0.65), ("To Max", 1.35)):
        range_.inputs[k].default_value = v
    bump.inputs["Distance"].default_value, bump.inputs["Strength"].default_value = lump, 0.8
    base = b.inputs["Base Color"]
    if base.links:
        link(base.links[0].from_socket, mix.inputs[0])
    else:
        mix.inputs[0].default_value = base.default_value[:3]
    for a, c in ((place.outputs["Position"], start.inputs[0]), (drift.outputs["Vector"], start.inputs[1]), (start.outputs[0], noise.inputs["Vector"]), (noise.outputs[0], range_.inputs["Value"]),
                 (range_.outputs[0], mix.inputs["Scale"]), (mix.outputs[0], base), (noise.outputs[0], bump.inputs["Height"]), (bump.outputs[0], b.inputs["Normal"])):
        link(a, c)


LOOSE = 1e8  # a chip in flight has come farther than this: it has no place of its own


def loose(t, b, lump):
    """Light goes from grain to grain through a stream, so its chips do not black out their neighbors: they are lit as one body, as in previews (`clear` in trace.metal)."""
    new, link = t.nodes.new, t.links.new

    def math(op, a, c):
        n = new("ShaderNodeMath")
        n.operation = op
        for i, x in enumerate((a, c)):
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                link(x, n.inputs[i])
        return n.outputs[0]

    drift, far, path, clear, mix = (new("ShaderNode" + k) for k in ("Attribute", "VectorMath", "LightPath", "BsdfTransparent", "MixShader"))
    drift.attribute_name, far.operation = "stoked_drift", "LENGTH"
    link(drift.outputs["Vector"], far.inputs[0])
    flies = math("GREATER_THAN", far.outputs["Value"], LOOSE)
    # A chip casts no shadow on what is close by.
    link(math("MULTIPLY", flies, math("MULTIPLY", path.outputs["Is Shadow Ray"], math("LESS_THAN", path.outputs["Ray Length"], 5 * lump))), mix.inputs[0])
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    link(b.outputs[0], mix.inputs[1])
    link(clear.outputs[0], mix.inputs[2])
    link(mix.outputs[0], out.inputs["Surface"])
    # Light also gets around to the side that faces away: each chip turns toward the sun.
    sun = max((o for o in S.objects if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render), key=lambda o: o.data.energy, default=None)
    if sun:
        faces, add, unit, pick = (new("ShaderNode" + k) for k in ("NewGeometry", "VectorMath", "VectorMath", "Mix"))
        add.inputs[1].default_value = sun.matrix_world.to_3x3().col[2].normalized() * 0.88
        unit.operation, pick.data_type = "NORMALIZE", "VECTOR"
        two = [i for i in pick.inputs if i.type == "VECTOR"][-2:]
        for a, c in ((faces.outputs["Normal"], add.inputs[0]), (add.outputs[0], unit.inputs[0]), (flies, pick.inputs[0]), (b.inputs["Normal"].links[0].from_socket, two[0]), (unit.outputs[0], two[1])):
            link(a, c)
        link(next(o for o in pick.outputs if o.type == "VECTOR"), b.inputs["Normal"])


def skin(name, l):
    if l["material"]:
        return broken(l["material"]) if l["color"] else bpy.data.materials[l["material"]]
    m = bpy.data.materials.new(f"Stoked {name}")
    t = tree(m)
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = l["roughness"]
    b.inputs["Transmission Weight"].default_value = l["transmission"]
    b.inputs["IOR"].default_value = l["ior"]
    b.inputs["Base Color"].default_value = (1, 1, 1, 1)
    if l["color"]:
        a = t.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "stoked_color"
        t.links.new(a.outputs["Color"], b.inputs["Base Color"])
    if l["deep"]:
        # Snow: light walks about inside and comes out near where it went in.
        b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Scale"].default_value = 1, l["deep"]
        b.inputs["Subsurface Radius"].default_value, b.inputs["Specular IOR Level"].default_value = (1, 1, 1), 0
        b.subsurface_method = "RANDOM_WALK"
        if l["packed"]:
            a, d = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeMath")
            a.attribute_name, d.operation, d.inputs[0].default_value = "stoked_packed", "DIVIDE", l["deep"]
            t.links.new(a.outputs["Fac"], d.inputs[1])
            t.links.new(d.outputs[0], b.inputs["Subsurface Scale"])
    if l["grain"]:
        grainy(t, b, *l["grain"])
        if l["drift"] and not l["deep"]:
            loose(t, b, l["grain"][1])
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    if l["foam"]:
        white = t.nodes.new("ShaderNodeBsdfPrincipled")
        white.inputs["Base Color"].default_value, white.inputs["Roughness"].default_value = (0.7, 0.7, 0.7, 1), 0.9
        white.inputs["Subsurface Weight"].default_value, white.inputs["Subsurface Scale"].default_value = 1, 0.015
        white.inputs["Subsurface Radius"].default_value = (1, 1, 1)
        if l["coat"]:
            # A film lies on what is below: no light walks about in it.
            a = t.nodes.new("ShaderNodeAttribute")
            a.attribute_name = "stoked_coat"
            t.links.new(a.outputs["Color"], white.inputs["Base Color"])
            white.inputs["Subsurface Weight"].default_value, white.inputs["Specular IOR Level"].default_value = 0, 0
        share, mix = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeMixShader")
        share.attribute_name = "foam"
        for a, c in ((share.outputs["Fac"], mix.inputs[0]), (b.outputs[0], mix.inputs[1]), (white.outputs[0], mix.inputs[2]), (mix.outputs[0], out.inputs["Surface"])):
            t.links.new(a, c)
    if l["clear"]:
        # What is lost per meter is partly soaked up, partly sent back: that is the color of deep water.
        lost = [1 / d for d in l["clear"]]
        sent = [min(0.95, 2.5 * c) * k for c, k in zip(l["murk"], lost)]
        kept = [k - s for k, s in zip(lost, sent)]
        soak, send, add = (t.nodes.new(x) for x in ("ShaderNodeVolumeAbsorption", "ShaderNodeVolumeScatter", "ShaderNodeAddShader"))
        most = max(kept)
        soak.inputs["Density"].default_value, soak.inputs["Color"].default_value = most, (*[1 - x / most for x in kept], 1)
        most = max(sent) or 1.0
        send.inputs["Density"].default_value, send.inputs["Color"].default_value = most, (*[x / most for x in sent], 1)
        t.links.new(soak.outputs[0], add.inputs[0])
        t.links.new(send.outputs[0], add.inputs[1])
        t.links.new(add.outputs[0], out.inputs["Volume"])
    return m


def surface(name, l):
    """A mesh or points read from one file per frame. Between frames they move on along their velocity."""
    own = scene_objects.get(l.get("object"))
    if own and (own.modifiers or own.type != "MESH" or len(own.data.vertices) != l["count"]):
        own = None
    g = Nodes(f"Stoked {name}")
    frame = g("GeometryNodeInputSceneTime").outputs["Frame"]
    near = g.math("ROUND", frame)
    number = g("FunctionNodeValueToString", {"Value": near, "Padding": 4}, data_type="INT").outputs[0]
    file = g("GeometryNodeStringJoin")
    for part in reversed((g("FunctionNodeInputString", string=f"//final.cache/{name}.").outputs[0], number, g("FunctionNodeInputString", string=".ply").outputs[0])):
        g.t.links.new(part, file.inputs["Strings"])
    got = g("GeometryNodeImportPLY", {0: file.outputs[0]}).outputs[0]
    there = g("FunctionNodeBooleanMath", {0: g("FunctionNodeCompare", {"A": near, "B": min(l["frames"])}, data_type="INT", operation="GREATER_EQUAL").outputs[0],
                                          1: g("FunctionNodeCompare", {"A": near, "B": max(l["frames"])}, data_type="INT", operation="LESS_EQUAL").outputs[0]}).outputs[0]
    got = g("GeometryNodeSwitch", {"Switch": there, "True": got}, input_type="GEOMETRY").outputs[0]
    three = lambda *a: g("ShaderNodeCombineXYZ", dict(enumerate(g.read(x) for x in a))).outputs[0]
    if l["deep"] and l["kind"] == "mesh":
        # The untouched part comes in single faces. Joined before anything moves: joined later, each moment of the shutter would number its points differently, and the blur between them draws walls.
        got = g("GeometryNodeMergeByDistance", {"Geometry": got, "Distance": 1e-5}).outputs[0]
    if l["velocity"]:
        late = g.math("DIVIDE", g.math("SUBTRACT", frame, near), S.render.fps / S.render.fps_base)
        got = g("GeometryNodeSetPosition", {"Geometry": got, "Offset": g("ShaderNodeVectorMath", {0: three("vx", "vy", "vz"), "Scale": late}, operation="SCALE").outputs[0]}).outputs[0]
    if own:
        # The mesh of the scene itself, with its materials and images: only its points are moved.
        at = g("GeometryNodeSampleIndex", {0: got, 1: g("GeometryNodeInputPosition").outputs[0], 2: g("GeometryNodeInputIndex").outputs[0]}, data_type="FLOAT_VECTOR").outputs[0]
        got = g("GeometryNodeSetPosition", {"Geometry": g.given, "Position": at}).outputs[0]
        g.end(g("GeometryNodeSetShadeSmooth", {0: got}).outputs[0])
        show(name, own.data.copy(), g)
        return
    if l["color"]:
        got = g("GeometryNodeStoreNamedAttribute", {"Geometry": got, "Name": "stoked_color", "Value": three("cr", "cg", "cb")}, data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    if l["drift"]:
        got = g("GeometryNodeStoreNamedAttribute", {"Geometry": got, "Name": "stoked_drift", "Value": three("dx", "dy", "dz")}, data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    if l["coat"]:
        got = g("GeometryNodeStoreNamedAttribute", {"Geometry": got, "Name": "stoked_coat", "Value": three("wr", "wg", "wb")}, data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    if l["packed"]:
        got = g("GeometryNodeStoreNamedAttribute", {"Geometry": got, "Name": "stoked_packed", "Value": g.read("packed")}, data_type="FLOAT", domain="POINT").outputs[0]
    if l["kind"] == "points":
        got = g("GeometryNodeMeshToPoints", {"Mesh": got, "Radius": g.read("radius")}).outputs[0]
    elif l["smooth"]:
        got = g("GeometryNodeSetShadeSmooth", {0: got}).outputs[0]
    g.end(g("GeometryNodeSetMaterial", {"Geometry": got, "Material": skin(name, l)}).outputs[0])
    show(name, bpy.data.meshes.new(name), g)


def volume(name, l):
    m = bpy.data.materials.new(f"Stoked {name}")
    t = tree(m)
    t.nodes.clear()
    out, vol = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeVolumePrincipled")
    density, glow, color = (t.nodes.new("ShaderNodeAttribute") for _ in range(3))
    density.attribute_name, glow.attribute_name, color.attribute_name = "density", "glow", "color"
    vol.inputs["Density Attribute"].default_value = ""
    vol.inputs["Color Attribute"].default_value = ""
    vol.inputs["Anisotropy"].default_value = l["forward"]
    vol.inputs["Emission Strength"].default_value = 1
    t.links.new(density.outputs["Fac"], vol.inputs["Density"])
    t.links.new(glow.outputs["Color"], vol.inputs["Emission Color"])
    t.links.new(color.outputs["Color"], vol.inputs["Color"])
    t.links.new(vol.outputs[0], out.inputs["Volume"])
    v = bpy.data.volumes.new(name)
    first, last = min(l["frames"]), max(l["frames"])
    v.filepath = f"//final.cache/{name}.{first:04}.vdb"
    v.is_sequence, v.sequence_mode = True, "CLIP"
    v.frame_start, v.frame_duration, v.frame_offset = first, last - first + 1, first - 1
    v.velocity_grid, v.velocity_unit = "velocity", "SECOND"
    # Blender takes cells below this for empty, 0.001 if left alone. What is too faint to see was left out of the files.
    v.render.clipping = 0
    v.materials.append(m)
    show(name, v)


def sky():
    """`stoked_zenith` on the world: the color overhead, where the background is the horizon."""
    w = S.world
    bg = w.node_tree.nodes.get("Background") if w and w.node_tree and "stoked_zenith" in w else None
    if not bg or bg.inputs[0].links:
        return
    w.use_fake_user = True
    new = w.copy()
    new.name = "Stoked sky"
    t = new.node_tree
    bg = t.nodes["Background"]
    k = bg.inputs[1].default_value
    low, high = [c * k for c in bg.inputs[0].default_value[:3]], list(w["stoked_zenith"])
    where, split, up, mix = (t.nodes.new(x) for x in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange", "ShaderNodeMix"))
    up.interpolation_type, up.inputs["From Max"].default_value = "SMOOTHSTEP", 0.42  # as in previews
    mix.data_type = "RGBA"
    a, b, f = (next(s for s in mix.inputs if s.identifier == i) for i in ("A_Color", "B_Color", "Factor_Float"))
    a.default_value, b.default_value = (*low, 1), (*high, 1)
    t.links.new(where.outputs["Generated"], split.inputs[0])
    t.links.new(split.outputs[2], up.inputs[0])
    t.links.new(next(s for s in mix.outputs if s.identifier == "Result_Color"), bg.inputs[0])
    bg.inputs[1].default_value = 1
    S.world = new
    if any(l.get("followed") for l in plan["layers"].values()):
        t.links.new(up.outputs[0], f)
        return
    # In the `fitted` light smoke in previews sees a sky that turns to the color overhead more slowly than the one drawn.
    ray, slow = t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMix")
    pick = lambda k: next(s for s in slow.inputs if s.identifier == k)
    t.links.new(ray.outputs["Is Volume Scatter Ray"], pick("Factor_Float"))
    t.links.new(up.outputs[0], pick("A_Float"))
    t.links.new(split.outputs[2], pick("B_Float"))
    t.links.new(slow.outputs[0], f)


# In the `fitted` light previews let dark smoke take in this many times the sky that real smoke does, next to lamps. Shots are tuned to that look.
# White smoke, and all smoke in the `followed` light, is lit as real smoke is; both count as white here. There is one sky for all, so mixed smoke gets one in between.
WHITE = plan.get("white", 0)
SKY_ON_SMOKE = 3.6 + (1 - 3.6) * WHITE
if .1 < WHITE < .9:
    print(f"NOTE {WHITE:.0%} of the smoke is white and the rest darker; under one sky the final shows the white part brighter or the dark part darker than the preview")


def sky_on_smoke():
    """Make the sky brighter for light on its way out of smoke, and for nothing else."""
    w = S.world
    for bg in [n for n in w.node_tree.nodes if n.type == "BACKGROUND"] if w and w.node_tree else ():
        t, strength = w.node_tree, bg.inputs["Strength"]
        ray, more, mul = (t.nodes.new(x) for x in ("ShaderNodeLightPath", "ShaderNodeMath", "ShaderNodeMath"))
        more.operation, mul.operation = "MULTIPLY_ADD", "MULTIPLY"
        more.inputs[1].default_value, more.inputs[2].default_value = SKY_ON_SMOKE - 1, 1
        mul.inputs[0].default_value = strength.default_value
        if strength.links:
            t.links.new(strength.links[0].from_socket, mul.inputs[0])
        from_smoke = ray.outputs["Is Volume Scatter Ray"]
        if w.get("stoked_sky_through_smoke"):
            # What footage and pieces get from under a cloud is followed as it is in previews, so that light keeps the sky's own strength; only smoke seen by the camera itself is lit by the formula.
            first, both = t.nodes.new("ShaderNodeMath"), t.nodes.new("ShaderNodeMath")
            first.operation, both.operation = "LESS_THAN", "MULTIPLY"
            first.inputs[1].default_value = .5
            t.links.new(ray.outputs["Diffuse Depth"], first.inputs[0])
            t.links.new(from_smoke, both.inputs[0])
            t.links.new(first.outputs[0], both.inputs[1])
            from_smoke = both.outputs[0]
        t.links.new(from_smoke, more.inputs[0])
        t.links.new(more.outputs[0], mul.inputs[1])
        t.links.new(mul.outputs[0], strength)
        # Cycles does not tell the sky what asks when it aims at it, only when light happens to hit it.
        w.cycles.sampling_method = "NONE"


def path(o):
    return (path(o.parent) if o.parent else "/Set") + "/" + o.name


gone = set(plan["hide"])
scene_objects = {path(o): o for o in S.objects}
for p, o in scene_objects.items():
    if p in gone:
        o.hide_render = o.hide_viewport = True
for name, l in plan["layers"].items():
    {"pieces": pieces, "mesh": surface, "points": surface, "volume": volume}[l["kind"]](name, l)
sky()
smoky = any(l["kind"] == "volume" for l in plan["layers"].values())
if smoky:
    sky_on_smoke()

R = S.render
R.engine = "CYCLES"
C = S.cycles
C.samples, C.use_denoising = draw["samples"], False  # layer by layer, further down
# Pale smoke is pale because light bounces in it dozens of times.
if smoky:
    C.volume_bounces, C.max_bounces = max(C.volume_bounces, 64), max(C.max_bounces, 64)
# Broken snow is all nooks, and white: with Blender's usual 4 bounces it goes gray.
if any(l.get("deep") for l in plan["layers"].values()):
    C.diffuse_bounces, C.max_bounces = max(C.diffuse_bounces, 32), max(C.max_bounces, 32)
R.resolution_percentage = draw["percent"]
# Kept data may save some seconds per frame, but Blender 5.3 then draws smoke of an earlier frame: all of it where nothing else in the scene moves.
R.use_persistent_data = False
# Pictures go to other people: no path of this computer in them.
R.use_stamp_filename = R.use_stamp_hostname = R.use_stamp_note = False
R.use_motion_blur, R.motion_blur_shutter = True, draw["shutter"]
R.film_transparent = True


# Footage. The effect is drawn alone, with holes where footage shows, and laid over the footage afterwards: so the denoiser never
# touches the film, and an artist gets the effect with its alpha. Light from the footage still falls on dust and pieces.
def footage_of(o):
    return next((m.material for m in o.material_slots if m.material and "stoked_plate" in m.material), None)


def for_camera(m, kind):
    """Seen by the camera as `kind`, by everything else as before."""
    t = m.node_tree
    for glow in [n for n in t.nodes if n.type == "EMISSION" and n.outputs[0].links]:
        was, into = glow.outputs[0], [l.to_socket for l in glow.outputs[0].links]
        seen, mix, ray = (t.nodes.new(k) for k in (kind, "ShaderNodeMixShader", "ShaderNodeLightPath"))
        if kind == "ShaderNodeBsdfDiffuse":
            seen.inputs["Color"].default_value = (.5, .5, .5, 1)  # any gray: only the share of light that is missing counts
        for a, b in ((ray.outputs["Is Camera Ray"], mix.inputs[0]), (was, mix.inputs[1]), (seen.outputs[0], mix.inputs[2]), *((mix.outputs[0], x) for x in into)):
            t.links.new(a, b)


def give_way(boxes, spare):
    """Footage with `before`: the camera sees it instead of anything of ours, also of what is nearer. So all of ours lets the camera
    through where its line of sight, going on behind the piece, comes through the box around such footage. `spare` are materials that stay."""
    for m in [m for m in bpy.data.materials if m.node_tree and "stoked_plate" not in m and m not in spare]:
        t = m.node_tree
        ends = [n.inputs["Surface"].links[0] for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].links]
        if not ends:
            continue

        def new(kind, *given, **props):
            n = t.nodes.new(kind)
            for k, v in props.items():
                setattr(n, k, v)
            for i, v in enumerate(given):
                if isinstance(v, bpy.types.NodeSocket):
                    t.links.new(v, n.inputs[i])
                else:
                    n.inputs[i].default_value = v
            return n.outputs[0]

        def vector(op, *a):
            return new("ShaderNodeVectorMath", *a, operation=op)

        def math(op, *a):
            return new("ShaderNodeMath", *a, operation=op)

        def of_three(v, op):
            x = t.nodes.new("ShaderNodeSeparateXYZ")
            t.links.new(v, x.inputs[0])
            return math(op, math(op, x.outputs[0], x.outputs[1]), x.outputs[2])

        here = t.nodes.new("ShaderNodeNewGeometry")
        at, back = here.outputs["Position"], here.outputs["Incoming"]
        meets = 0.0
        for low, high in boxes:
            # Along the line of sight, whose direction is minus `back`: how far it is to the two planes across each axis.
            a, b = (vector("DIVIDE", vector("SUBTRACT", at, tuple(c)), back) for c in (low, high))
            enters, leaves = of_three(vector("MINIMUM", a, b), "MAXIMUM"), of_three(vector("MAXIMUM", a, b), "MINIMUM")
            meets = math("MAXIMUM", meets, math("GREATER_THAN", leaves, math("MAXIMUM", enters, 0.0)))
        seen = t.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
        clear = t.nodes.new("ShaderNodeBsdfTransparent").outputs[0]
        for l in ends:
            was, into = l.from_socket, l.to_socket
            t.links.new(new("ShaderNodeMixShader", math("MULTIPLY", seen, meets), was, clear), into)


def collection(name, objects):
    """Copies of footage as it is, for a view layer that holds nothing else."""
    c = bpy.data.collections.new(name)
    S.collection.children.link(c)
    for o in objects:
        n = o.copy()
        n.name = f"{o.name} ({name.lower()})"
        c.objects.link(n)
        n.parent = None
        n.matrix_world = o.matrix_world
        for a, b in zip(n.material_slots, o.material_slots):
            m = b.material
            a.link = "OBJECT"
            a.material = clean.setdefault(m.name, m.copy()) if m else None
        n.constraints.clear()
        k = n.constraints.new("COPY_TRANSFORMS")  # moves as the thing it stands for
        k.target = o
    return c


def layer(name, c):
    """A view layer with collection `c` alone: no light, no smoke, few samples."""
    l = S.view_layers.new(name)
    l.samples = 16
    for child in l.layer_collection.children:
        child.exclude = child.collection != c
    l.use_pass_combined, l.use_pass_z = True, False
    return l


def exclude(l, c):
    for child in l.layer_collection.children:
        if child.collection == c:
            child.exclude = True


main = bpy.context.view_layer
L, clean = main, {}
film = [o for o in S.objects if not o.hide_render and footage_of(o)]
front = [o for o in S.objects if not o.hide_render and "stoked_front" in o]
if any(o.users_collection and S.collection in o.users_collection for o in S.objects):
    # What lies loose in the scene is part of every view layer. In a collection it can be left out.
    loose = bpy.data.collections.new("Scene")
    S.collection.children.link(loose)
    for o in list(S.collection.objects):
        loose.objects.link(o)
        S.collection.objects.unlink(o)
extra = {}
if film:
    extra["Plate"] = collection("Plate", film)
if front:
    extra["Front"] = collection("Front", front)
    for o in front:
        o.hide_render = True
    for o in extra["Front"].objects:
        o.hide_render = False
catch = False
for m in {footage_of(o).name: footage_of(o) for o in film}.values():
    # The set says which footage takes our shadows (`shaded`).
    for_camera(m, "ShaderNodeBsdfDiffuse" if m["stoked_plate"] == 2 else "ShaderNodeHoldout")
for o in film:
    if footage_of(o)["stoked_plate"] == 2:
        o.is_shadow_catcher = catch = True
hides = [o for o in film if footage_of(o).get("stoked_before")]
if hides:
    corners = [[o.matrix_world @ Vector(c) for c in o.bound_box] for o in hides]
    give_way([([min(c[i] for c in q) for i in range(3)], [max(c[i] for c in q) for i in range(3)]) for q in corners], {k.material for o in front for k in o.material_slots} | set(clean.values()))
    C.transparent_max_bounces = max(C.transparent_max_bounces, 256)  # one more surface than this, and the hole is black
for name, c in extra.items():
    l = layer(name, c)
    if name == "Plate" and catch:
        a = l.aovs.add()
        a.name, a.type = "Takes shadows", "VALUE"
        for m in clean.values():
            if m.get("stoked_plate") == 2:
                n = m.node_tree.nodes.new("ShaderNodeOutputAOV")
                n.aov_name, n.inputs["Value"].default_value = a.name, 1
    exclude(main, c)

# Layers
passes = ["diffuse_direct", "diffuse_indirect", "diffuse_color", "glossy_direct", "glossy_indirect", "glossy_color", "transmission_direct", "transmission_indirect", "transmission_color", "emit", "environment"]
for k in passes:
    setattr(L, "use_pass_" + k, True)
L.cycles.use_pass_volume_direct = L.cycles.use_pass_volume_indirect = smoky
L.cycles.use_pass_shadow_catcher = catch
L.cycles.denoising_store_passes = True
lights = {}
if draw["layers"]:
    # The same picture once more, apart by where the light comes from.
    lamps = [o for o in S.objects if o.type == "LIGHT" and not o.hide_render]
    for name, users in (("sky", [S.world] if S.world else []), ("lamps", lamps), ("fire", [o for o in home.objects if o.type == "VOLUME"]), ("plate", film)):
        if users:
            L.lightgroups.add(name=name)
            lights[name] = f"Combined_{name}"
            for u in users:
                u.lightgroup = name

T = bpy.data.node_groups.new("Stoked", "CompositorNodeTree")
S.compositing_node_group, R.use_compositing = T, True
R.compositor_precision = "FULL"


def node(kind, *given, **props):
    n = T.nodes.new(kind)
    for k, v in props.items():
        setattr(n, k, v)
    for i, v in enumerate(given):
        if isinstance(v, bpy.types.NodeSocket):
            T.links.new(v, n.inputs[i])
        elif v is not None:
            n.inputs[i].default_value = v
    n.location = (240 * (len(T.nodes) % 10), -300 * (len(T.nodes) // 10))
    return n.outputs[0]


vec = lambda op, a, b: node("ShaderNodeVectorMath", a, b, operation=op)
num = lambda op, a, b: node("ShaderNodeMath", a, b, operation=op)
total = lambda parts: parts[0] if len(parts) == 1 else vec("ADD", total(parts[:-1]), parts[-1])


def drawn(name):
    n = T.nodes.new("CompositorNodeRLayers")
    n.scene, n.layer = S, name
    return n.outputs


def calm(what, guides=(), hdr=True):
    """Without noise."""
    n = T.nodes.new("CompositorNodeDenoise")
    T.links.new(what, n.inputs["Image"])
    for k, v in zip(("Albedo", "Normal"), guides):
        T.links.new(v, n.inputs[k])
    n.inputs["HDR"].default_value = hdr
    return n.outputs[0]


P = drawn(L.name)
guides = (P["Denoising Albedo"], P["Denoising Normal"])
solid = total([vec("MULTIPLY", vec("ADD", P[f"{k} Direct"], P[f"{k} Indirect"]), P[f"{k} Color"]) for k in ("Diffuse", "Glossy", "Transmission")])
# The denoiser leaves a trace everywhere. Where no path met the effect, eight pixels around, there is nothing at all: film stays film to the last digit.
# Glow without smoke hides nothing, so alpha alone would not tell of it.
near = T.nodes.new("CompositorNodeDilateErode")
T.links.new(num("GREATER_THAN", num("ADD", P["Alpha"], P["Emission"]), 0.0), near.inputs[0])
near.inputs["Size"].default_value = 8
near = near.outputs[0]
only = lambda what: node("ShaderNodeVectorMath", what, None, None, near, operation="SCALE")
parts = {"Pieces": only(calm(solid, guides)), "Glow": only(calm(P["Emission"], guides))}
if smoky:
    parts["Dust"] = only(calm(vec("ADD", P["Volume Direct"], P["Volume Indirect"])))
effect = total(list(parts.values()))
hides = calm(P["Alpha"], guides, hdr=False)
hides = node("ShaderNodeClamp", num("MULTIPLY", hides, near), 0.0, 1.0)
behind = []
if S.world:
    behind.append(calm(P["Environment"]))
if film:
    plate = drawn("Plate")
    # Where the footage has a hole or a soft edge, what it leaves open is in `hides` already.
    lit = node("ShaderNodeVectorMath", plate["Image"], None, None, num("DIVIDE", 1.0, num("MAXIMUM", plate["Alpha"], 1e-3)), operation="SCALE")
    if catch:
        one = (1.0, 1.0, 1.0)
        change = vec("SUBTRACT", calm(P["Shadow Catcher"], guides), one)
        parts["Shadow"] = vec("ADD", node("ShaderNodeVectorMath", change, None, None, plate["Takes shadows"], operation="SCALE"), one)
        lit = vec("MULTIPLY", lit, parts["Shadow"])
    left = num("SUBTRACT", 1.0, hides)
    behind.append(node("ShaderNodeVectorMath", lit, None, None, left, operation="SCALE"))
picture = total([effect, *behind])
if front:
    F = drawn("Front")
    picture = vec("ADD", node("ShaderNodeVectorMath", picture, None, None, num("SUBTRACT", 1.0, F["Alpha"]), operation="SCALE"), F["Image"])

file = T.nodes.new("CompositorNodeOutputFile")
file.name = "Stoked pictures"
file.directory = folder
if smoky:
    # Smoke and fire alone, small and short-lived: draw.py makes sure that they move.
    watch = T.nodes.new("CompositorNodeOutputFile")
    watch.name = "Stoked smoke"
    watch.format.media_type, watch.format.file_format, watch.format.color_mode = "IMAGE", "OPEN_EXR", "RGB"
    watch.format.color_depth = "16"
    item = watch.file_output_items.new("RGBA", "Smoke")
    T.links.new(vec("ADD", parts["Dust"], parts["Glow"]), watch.inputs[item.name])
kept = {"Picture": picture}
if draw["layers"]:
    kept |= {"Effect": effect, "Alpha": hides, **parts, **({"Sky": behind[0]} if S.world else {}), **({"Plate": plate["Image"]} if film else {}),
             **({"Front": F["Image"], "FrontAlpha": F["Alpha"]} if front else {}), **{f"Light_{k}": calm(P[v], guides) for k, v in lights.items() if v in P}}
    file.format.media_type = "MULTI_LAYER_IMAGE"
    file.format.file_format = "OPEN_EXR_MULTILAYER"
else:
    file.format.media_type = "IMAGE"
    file.format.file_format, file.format.color_mode = "OPEN_EXR", "RGB"
file.format.color_depth, file.format.exr_codec = "16", "ZIP"
for name, socket in kept.items():
    item = file.file_output_items.new("FLOAT" if name.endswith("Alpha") else "RGBA", name)
    T.links.new(socket, file.inputs[item.name])

DATA = ("z", "vector", "position", "normal", "cryptomatte_object", "cryptomatte_material")


if draw["layers"]:
    ids = S.view_layers.new("Data")
    ids.use = False
    for k in DATA:
        setattr(ids, "use_pass_" + k, True)
    for c in extra.values():
        exclude(ids, c)


def moved(at):
    """Footage that is not where the scene names it: below the set's folder, by the longest end of its path, as previews look for it (`beside` in export_scene.py)."""
    parts = [x for x in at.split(os.sep) if x not in ("", ".", "..")]
    return next((q for i in range(len(parts)) if os.path.exists(q := os.path.join(set_folder, *parts[i:]))), None)


def seen_images():
    """The pictures that objects in the final show."""
    def inside(t, done):
        for n in t.nodes if t and t not in done else ():
            done.add(t)
            if getattr(n, "image", None):
                yield n.image
            yield from inside(getattr(n, "node_tree", None), done)
    return {i for o in S.objects if not o.hide_render for m in o.material_slots if m.material for i in inside(m.material.node_tree, set())} | set(inside(S.world.node_tree if S.world else None, set()))


def together():
    """Footage goes into the file or beside it: the folder can be drawn on a machine that has nothing else."""
    beside = os.path.join(cache, "footage")
    seen = seen_images()
    for i in list(bpy.data.images) + list(bpy.data.movieclips):
        at = bpy.path.abspath(i.filepath) if i.filepath else ""
        if not at or getattr(i, "packed_file", None) or os.path.realpath(at).startswith(os.path.realpath(folder) + os.sep):
            continue
        if not os.path.exists(at) and (other := moved(at)):
            at = i.filepath = other
        if not os.path.exists(at):
            # Blender would draw it pink and say nothing.
            if i in seen:
                raise SystemExit(f"NO_FOOTAGE: {i.name} is not at {at}, nor below {set_folder}. Put it back, or make it again (docs/match.md)")
            print(f"NOTE {i.name}: {at} is not there")
        elif i.source == "FILE":
            i.pack()
        else:
            home_of = os.path.join(beside, i.name.rsplit(".", 1)[0])
            os.makedirs(home_of, exist_ok=True)
            name = os.path.basename(at)
            alike = [name]
            if i.source == "SEQUENCE":
                stem, ext = os.path.splitext(name)
                stem = stem.rstrip("0123456789")
                alike = [n for n in os.listdir(os.path.dirname(at)) if n.startswith(stem) and n.endswith(ext) and n[len(stem):-len(ext)].isdigit()]
            for n in alike:
                old, new = os.path.join(os.path.dirname(at), n), os.path.join(home_of, n)
                if not os.path.exists(new) or os.path.getsize(new) != os.path.getsize(old) or os.path.getmtime(new) < os.path.getmtime(old):
                    shutil.copyfile(old, new)
            i.filepath = "//" + os.path.relpath(os.path.join(home_of, name), folder)


together()
S["stoked_main"] = main.name
for n in T.nodes:
    if n.type == "OUTPUT_FILE":
        n.directory = "//"
bpy.ops.wm.save_mainfile()
print("STOKED " + json.dumps({"build": round(time.time() - start, 1), "blend_mb": round(os.path.getsize(os.path.join(folder, "final.blend")) / 1e6, 1)}), flush=True)
if draw["frames"]:
    sys.argv = [sys.argv[0], "--"]
    runpy.run_path(os.path.join(cache, "draw.py"))
if draw["caches"]:
    # What moves, for other programs: pieces, surfaces, points and the camera in one Alembic file. Smoke is in OpenVDB files already.
    start = time.time()
    was = S.frame_start, S.frame_end
    bpy.context.window.view_layer = main
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in [*home.objects, S.camera]:
        if o.type != "VOLUME" and not o.hide_render:
            o.select_set(True)
    part = f"{folder}/part-final.abc"
    bpy.ops.wm.alembic_export(filepath=part, start=draw["caches"][0], end=draw["caches"][1], selected=True, evaluation_mode="RENDER", export_custom_properties=False, as_background_job=False)
    os.replace(part, f"{folder}/final.abc")
    print("STOKED " + json.dumps({"alembic": round(time.time() - start, 1)}), flush=True)
