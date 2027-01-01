"""Bring a Stoked USD layer into a host scene and check it arrived intact.

blender -b set.blend --python import_fx.py -- fx.usda fx.check.json [still.png frame] [save.blend]

Works on the open copy; the source .blend is not written unless you name an output.
"""
import json
import os
import sys

import bpy
import numpy as np


def positions(o, dg):
    d = o.evaluated_get(dg).data
    a = d.attributes.get("position")
    n = len(a.data) if a else 0
    out = np.zeros(n * 3, np.float32)
    if n:
        a.data.foreach_get("vector", out)
    m = np.array(o.evaluated_get(dg).matrix_world)
    return out.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def emission_material():
    m = bpy.data.materials.new("StokedSpark")
    if m.node_tree is None:
        m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    a, e, o = (t.nodes.new(k) for k in ("ShaderNodeAttribute", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
    a.attribute_name = "emission"
    e.inputs["Strength"].default_value = 1  # the layer carries radiance
    t.links.new(a.outputs["Color"], e.inputs["Color"])
    t.links.new(e.outputs[0], o.inputs[0])
    return m


def main(args):
    s = bpy.context.scene
    before = set(bpy.data.objects)
    rng = (s.frame_start, s.frame_end)
    bpy.ops.wm.usd_import(filepath=args[0], set_frame_range=False)
    new = [o for o in bpy.data.objects if o not in before]
    col = bpy.data.collections.new("StokedFX")
    s.collection.children.link(col)
    mat = emission_material()
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        if o.type in {"POINTCLOUD", "CURVES", "CURVE"}:
            o.data.materials.clear()
            o.data.materials.append(mat)
    print("IMPORTED", [(o.name, o.type, [m.type for m in o.modifiers]) for o in new])
    pts = next(o for o in new if o.type == "POINTCLOUD")
    check, ok = json.load(open(args[1])), (s.frame_start, s.frame_end) == rng
    for f, want in check["frames"].items():
        s.frame_set(int(f))
        p = positions(pts, bpy.context.evaluated_depsgraph_get())
        n = max(want["count"], 1)
        err = float(np.abs(p.sum(0, dtype=np.float64) - want["sum"]).max()) / n if len(p) else (0.0 if not want["count"] else 1e9)
        good = len(p) == want["count"] and err < 1e-5
        ok &= good
        print(f"CHECK frame {f}: {len(p)}/{want['count']} particles, mean position error {err:.2e} m", "ok" if good else "FAIL")
    pts.hide_render = True  # streaks carry the shutter; drawing both would double the light
    if len(args) > 3:
        s.render.engine = "CYCLES"
        s.cycles.samples = 32
        s.cycles.use_denoising = True
        p = bpy.context.preferences.addons["cycles"].preferences
        kinds = [k[0] for k in p.get_device_types(bpy.context)]
        for kind in ("METAL", "OPTIX", "CUDA") if not os.environ.get("STOKED_CPU") else ():
            if kind not in kinds:
                continue
            p.compute_device_type = kind
            p.get_devices()
            for d in p.devices:
                d.use = d.type == kind
            if any(d.use for d in p.devices):
                s.cycles.device = "GPU"
                break
        else:
            if not os.environ.get("STOKED_CPU"):
                raise SystemExit("NO_GPU: Blender finds no graphics card. Set STOKED_CPU=1 to draw on the processor.")
            kind, s.cycles.device = "CPU", "CPU"
        print("DEVICE", kind)
        s.render.resolution_x, s.render.resolution_y = 1280, 720
        s.frame_set(int(args[3]))
        s.render.filepath = args[2]
        bpy.ops.render.render(write_still=True)
    if len(args) > 4:
        bpy.ops.wm.save_as_mainfile(filepath=args[4], copy=True)
    print("ROUNDTRIP", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


main(sys.argv[sys.argv.index("--") + 1:])
