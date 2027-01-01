"""Bake the open Blender scene to stoked.scene/1. Reads the scene, never edits it.

blender -b set.blend --python export_scene.py -- out/scene.json

The world background is the sky; a world property `stoked_zenith` (3 numbers) gives the
color overhead when it differs from the horizon.
Footage inside the set's folder is named from there, so that the folder can move.
A base color fed by an Attribute node naming a per-vertex color attribute is kept.
A mesh whose faces use several materials becomes one object for each, named OBJECT, OBJECT:MATERIAL and so on.
Object paths come from the parent hierarchy under /Set. A custom property
`stoked_spin_rps` on a mesh declares fast rotation about its local Z axis; `stoked_ignore` marks one
as drawn but not felt by gas. Materials marked `stoked_plate` show the footage described by the
scene property of that name (see footage.py), with the value 2 also the shadows of what we add; `stoked_catch` on them is how much light of sparks and fire they throw back
per unit of light in the footage, 0 for none, and `stoked_shine`
(3 numbers) what they throw back in a color of its own, per unit of the strongest one in the footage.
`stoked_thin` on a material is the share of light it lets through (cloth, paper), `stoked_weave` the part of that which passes
between the threads and is not dyed. The Principled sheen is taken over.
"""
import glob
import json
import math
import os
import re
import sys

import bpy
from mathutils import Vector


def path(o):
    return (path(o.parent) if o.parent else "/Set") + "/" + o.name


def beside(p, folder):
    """A picture as named from the set's folder, so that the folder can move. One that is gone is looked for below the folder, by the longest
    end of its path; `find_footage` in core does the same and says so when there is none."""
    p = bpy.path.abspath(p)
    there = lambda q: glob.glob(re.sub(r"#+", lambda m: "[0-9]" * len(m[0]), glob.escape(q)))
    full = os.path.normpath(os.path.join(folder, p))
    if not there(full):
        parts = [x for x in p.split(os.sep) if x not in ("", ".", "..")]
        full = next((q for i in range(len(parts)) if there(q := os.path.join(folder, *parts[i:]))), full)
    near = os.path.relpath(full, folder)
    return full if near.startswith("..") else near


def pose(m):
    p, q, _ = m.decompose()
    return {"p": [round(x, 7) for x in p], "q": [round(x, 9) for x in (q.x, q.y, q.z, q.w)]}


def collapse(poses):
    return poses[:1] if all(p == poses[0] for p in poses) else poses


def painted(m):
    """Name of the color attribute feeding the material's base color, if one does."""
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
    links = b.inputs["Base Color"].links if b else ()
    return links[0].from_node.attribute_name if links and links[0].from_node.type == "ATTRIBUTE" else None


def material(m):
    if m.get("stoked_plate"):
        return {"base_color": [m.get("stoked_catch", 0)] * 3, "roughness": m.get("stoked_roughness", 1), "metallic": 0, "plate": True,
                **({"shaded": True} if m["stoked_plate"] == 2 else {}), **({"before": True} if m.get("stoked_before") else {}), **({"shine": list(m["stoked_shine"])} if "stoked_shine" in m else {})}
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
    if b is None:
        raise SystemExit(f"material '{m.name}' has no Principled BSDF")
    v = lambda k: b.inputs[k].default_value
    return {"base_color": [1, 1, 1] if painted(m) else [round(x, 5) for x in v("Base Color")[:3]],
            "roughness": round(v("Roughness"), 5), "metallic": round(v("Metallic"), 5),
            **({"glows": True} if v("Emission Strength") > 0 and (b.inputs["Emission Color"].links or max(v("Emission Color")[:3]) > 0) or b.inputs["Emission Strength"].links else {}),
            **({"thin": m["stoked_thin"]} if "stoked_thin" in m else {}), **({"weave": m["stoked_weave"]} if "stoked_weave" in m else {}),
            **({"sheen": [round(x * v("Sheen Weight"), 5) for x in v("Sheen Tint")[:3]], "sheen_roughness": round(v("Sheen Roughness"), 5)} if v("Sheen Weight") > 0 else {})}


def parts(o, me):
    """Name ending, material and triangles for each material the faces of a mesh use. The first keeps the object's name."""
    slots, found = o.material_slots, {}
    for t in me.loop_triangles:
        found.setdefault(min(t.material_index, len(slots) - 1), []).append(list(t.vertices))
    empty = [i for i in found if slots[i].material is None]
    if empty:
        raise SystemExit(f"'{o.name}' has faces without a material (slot {empty[0]})")
    if len(found) > 1:
        print(f"NOTE '{o.name}' has faces of {len(found)} materials and becomes {len(found)} objects. A step that breaks, bends or pours it needs one material.")
    return [("" if k == 0 else f":{slots[i].material.name}", slots[i].material, found[i]) for k, i in enumerate(sorted(found))] or [("", slots[0].material, [])]


def shift(c, w, h):
    """Lens shift in half pictures, right and up."""
    d = c.data
    k = h if d.sensor_fit == "VERTICAL" or d.sensor_fit == "AUTO" and h > w else w
    return [2 * d.shift_x * k / w, 2 * d.shift_y * k / h]


def main(out):
    s = bpy.context.scene
    meshes = [o for o in s.objects if o.type == "MESH" and not o.hide_render and not o.get("stoked_front")]
    cams = [o for o in s.objects if o.type == "CAMERA"]
    poses = {o.name: [] for o in meshes + cams}
    keep = s.frame_current
    for f in range(s.frame_start, s.frame_end + 1):
        s.frame_set(f)
        for o in meshes + cams:
            poses[o.name].append(pose(o.matrix_world))
    s.frame_set(s.frame_start)
    dg = bpy.context.evaluated_depsgraph_get()
    objects, materials = [], {}
    for o in meshes:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        me.calc_loop_triangles()
        k = o.matrix_world.to_scale()
        if not o.material_slots:
            raise SystemExit(f"'{o.name}' has no material")
        for name, m, triangles in parts(o, me):
            materials[m.name] = material(m)
            # Only the points this part uses, in their old order.
            used = sorted({v for t in triangles for v in t}) if len(triangles) < len(me.loop_triangles) else range(len(me.vertices))
            new = {v: i for i, v in enumerate(used)}
            # A mirrored object would come out inside out.
            if k[0] * k[1] * k[2] < 0:
                triangles = [t[::-1] for t in triangles]
            d = {"path": path(o) + name, "material": m.name,
                 "points": [[round(c * a, 7) for c, a in zip(me.vertices[v].co, k)] for v in used],
                 "triangles": [[new[v] for v in t] for t in triangles],
                 "poses": collapse(poses[o.name])}
            paint = painted(m) and me.color_attributes.get(painted(m))
            if paint:
                if paint.domain != "POINT":
                    raise SystemExit(f"'{o.name}': color attribute '{paint.name}' must be per vertex")
                d["colors"] = [[round(x, 4) for x in paint.data[v].color[:3]] for v in used]
            if o.get("stoked_ignore"):
                d["ghost"] = True
            if "stoked_spin_rps" in o:
                d["spin"] = {"axis_local": [0, 0, 1], "rev_per_s": o["stoked_spin_rps"]}
            objects.append(d)
        e.to_mesh_clear()
    r = s.render
    aspect = r.resolution_x / r.resolution_y
    cameras = [{"path": path(c), "vfov_rad": 2 * math.atan(math.tan(c.data.angle_x / 2) / aspect),
                "poses": collapse(poses[c.name]), **({"shift": shift(c, r.resolution_x, r.resolution_y)} if c.data.shift_x or c.data.shift_y else {})} for c in cams]
    if any(c.data.animation_data and c.data.animation_data.action for c in cams):
        print("WARNING animated lenses are not supported: the first frame's is used throughout")
    lights = [{"path": path(l), "position": list(l.matrix_world.translation), "color": list(l.data.color),
               "power_w": l.data.energy, "radius_m": l.data.shadow_soft_size}
              for l in s.objects if l.type == "LIGHT" and l.data.type == "POINT"]
    # A sun is a lamp far enough away that its rays are parallel across any set.
    far = 20000.0
    for l in s.objects:
        if l.type == "LIGHT" and l.data.type == "SUN":
            toward = l.matrix_world.to_3x3() @ Vector((0, 0, 1))
            lights.append({"path": path(l), "position": list(toward.normalized() * far), "color": list(l.data.color),
                           "power_w": 4 * math.pi * far * far * l.data.energy, "radius_m": far * math.tan(l.data.angle / 2)})
    skipped = [l.name for l in s.objects if l.type == "LIGHT" and l.data.type not in ("POINT", "SUN")]
    if skipped:
        print("WARNING unsupported lights skipped:", skipped)
    bg = s.world.node_tree.nodes.get("Background") if s.world and s.world.node_tree else None
    amb = [c * bg.inputs[1].default_value for c in bg.inputs[0].default_value[:3]] if bg else [0, 0, 0]
    num, den = r.fps, r.fps_base
    fps = [num, 1] if den == 1 else [num * 1000, round(den * 1000)]
    sky = {"zenith": list(s.world["stoked_zenith"])} if s.world and "stoked_zenith" in s.world else {}
    if s.world and s.world.get("stoked_sky_through_smoke"):
        sky["sky_through_smoke"] = True
    folder = os.path.dirname(bpy.data.filepath or os.path.abspath(out))
    plate = {"plate": json.loads(s["stoked_plate"])} if "stoked_plate" in s else {}
    if plate:
        plate["plate"]["image"] = beside(plate["plate"]["image"], folder)
    front = {"front": beside(s["stoked_front"], folder), **({"front_from": list(s["stoked_front_from"])} if "stoked_front_from" in s else {})} if "stoked_front" in s else {}
    s.frame_set(keep)
    with open(out, "w") as fh:
        json.dump({"format": "stoked.scene/1", "fps": fps, "frames": [s.frame_start, s.frame_end], "size": [r.resolution_x, r.resolution_y], "ambient": amb, **sky, **plate, **front,
                   "materials": materials, "objects": objects, "cameras": cameras, "lights": lights}, fh, separators=(",", ":"))
    print(f"WROTE {out}: {len(objects)} objects, {len(cameras)} cameras, {len(lights)} lights")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
