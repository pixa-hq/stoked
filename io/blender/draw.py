"""Draw frames of a finished effect. Needs Blender and the folder that holds final.blend, nothing else.

blender -b FOLDER/final.blend --python-exit-code 1 --python FOLDER/final.cache/draw.py -- 40-90,120

Without frames it takes those in FOLDER/final.cache/draw.json. Frames that are there are left alone when they are asked for by hand.
Pictures are linear EXR files. They are drawn on the graphics card if there is one: Apple's by Metal, NVIDIA's by OptiX or CUDA.
"""
import glob
import hashlib
import json
import os
import re
import sys
import time

import bpy
import numpy as np
import OpenImageIO

folder = os.path.dirname(bpy.data.filepath)
draw = json.load(open(os.path.join(folder, "final.cache", "draw.json")))
S = bpy.context.scene
R, C = S.render, S.cycles
R.use_persistent_data = False  # or smoke of an earlier frame may be drawn again
R.use_stamp_filename = False            # no path of this computer in the pictures
outputs = {n.name: n for n in S.compositing_node_group.nodes if n.type == "OUTPUT_FILE"}
file, watch = outputs["Stoked pictures"], outputs.get("Stoked smoke")
for n in outputs.values():
    n.directory = folder


def span(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def smoke_files(f):
    """What the smoke of this frame is made of: a mark of the files."""
    mark = hashlib.sha256()
    for v in {o.data for o in S.objects if o.type == "VOLUME" and not o.hide_render}:
        at = re.sub(r"\d{4}(?=\.vdb$)", f"{f:04}", bpy.path.abspath(v.filepath))
        if os.path.exists(at):
            with open(at, "rb") as r:
                mark.update(r.read())
    return mark.hexdigest()


def moves(f, last):
    """Stop if this frame shows the smoke of the one before although its files are others: Blender has done that. A new Blender draws it right,
    and whoever called us starts one for the frames that are left."""
    at = glob.glob(f"{folder}/smoke-{f:04}-*")
    if not at:
        return None
    r = OpenImageIO.ImageInput.open(at[0])
    seen = np.asarray(r.read_image("float"))
    r.close()
    os.remove(at[0])
    now = (seen, smoke_files(f))
    if last and seen.shape == last[0].shape and now[1] != last[1]:
        there, other = float(seen.mean()), float(np.abs(seen - last[0]).mean())
        if there > 1e-5 and other < 1e-3 * there:
            raise SystemExit(f"STALE_SMOKE: frame {f} shows the smoke of the frame before it, though its files differ. It was not kept; start again for the frames that are left.")
    return now


def works():
    """Does the card really draw? One that is listed may refuse, and with a driver too old for it Blender draws on the processor and says nothing.
    So draw a plain picture that costs a card nothing and keeps every processor core busy."""
    t = bpy.data.scenes.new("Trial")
    t.render.engine, t.cycles.device, t.cycles.use_adaptive_sampling, t.cycles.use_denoising = "CYCLES", "GPU", False, False
    t.render.resolution_x = t.render.resolution_y = 1024
    t.render.resolution_percentage, t.render.use_compositing = 100, False
    t.camera = bpy.data.objects.new("Trial", bpy.data.cameras.new("Trial"))
    t.collection.objects.link(t.camera)
    t.world = bpy.data.worlds.new("Trial")
    camera, world = t.camera, t.world
    try:
        t.cycles.samples = 1            # loading the card's programs is no measure
        bpy.ops.render.render(scene=t.name)
        t.cycles.samples = 128
        busy, start = time.process_time(), time.time()
        bpy.ops.render.render(scene=t.name)
        busy, start = time.process_time() - busy, time.time() - start
        print(f"TRIAL {start:.2f} s, processor {busy:.2f} s", flush=True)
        return busy < 6           # seconds: 1 on a card, 23 on a processor
    except RuntimeError as e:
        print("TRIAL", str(e).strip().splitlines()[-1], flush=True)
        return False
    finally:
        bpy.data.scenes.remove(t)
        bpy.data.cameras.remove(camera.data)
        bpy.data.worlds.remove(world)


def device():
    """The fastest thing Blender finds here that truly draws, and its name. The processor only if `draw["device"]` says CPU: a final must not turn a
    hundred times slower in silence."""
    p = bpy.context.preferences.addons["cycles"].preferences
    if draw["device"] == "CPU":
        p.compute_device_type = "NONE"
        C.device = R.compositor_device = R.compositor_denoise_device = "CPU"
        return "CPU", "processor"
    kinds, tried = [i[0] for i in p.get_device_types(bpy.context)], []
    for kind in ("METAL", "OPTIX", "CUDA"):
        if kind not in kinds:
            continue
        p.compute_device_type = kind
        p.get_devices()
        mine = [d for d in p.devices if d.type == kind]
        for d in p.devices:
            d.use = d.type == kind
        if mine:
            C.device = R.compositor_device = R.compositor_denoise_device = "GPU"
            if works():
                return kind, ", ".join(d.name for d in mine)
            tried.append(kind)
    raise SystemExit("NO_GPU: " + (f"Blender lists the card for {' and '.join(tried)}, but it does not draw. " if tried else "Blender finds no graphics card. ")
                     + f"Nothing was drawn. If other programs hold the card's memory (`nvidia-smi` tells), wait for them. On NVIDIA, Blender {bpy.app.version_string} needs driver 580 or newer, or NVIDIA's compatibility library in LD_LIBRARY_PATH (docs/finals.md). "
                     "To draw on the processor on purpose, set STOKED_CPU=1, or \"device\": \"CPU\" in final.cache/draw.json.")


def data(f):
    """Depth, motion, places and ids. A blurred picture has no single one of these, so they are drawn apart, sharp, and without smoke."""
    was = (C.samples, R.use_motion_blur, R.filepath)
    tree, views = S.compositing_node_group, [(l, l.use) for l in S.view_layers]
    smoke = [(o, o.hide_render) for o in S.objects if o.type == "VOLUME"]
    C.samples, R.use_motion_blur, S.compositing_node_group, R.use_compositing = 16, False, None, False
    for l in S.view_layers:
        l.use = l.name == "Data"
    for o, _ in smoke:
        o.hide_render = True
    R.image_settings.media_type = "MULTI_LAYER_IMAGE"
    R.image_settings.file_format, R.image_settings.color_depth = "OPEN_EXR_MULTILAYER", "32"
    R.filepath = f"{folder}/part-{f:04}-data.exr"
    bpy.ops.render.render(write_still=True)
    os.replace(R.filepath, f"{folder}/{f:04}.data.exr")
    C.samples, R.use_motion_blur, R.filepath = was
    S.compositing_node_group, R.use_compositing = tree, True
    for l, u in views:
        l.use = u
    for o, h in smoke:
        o.hide_render = h



asked = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
frames = [f for f in span(asked[0]) if not os.path.exists(f"{folder}/{f:04}.exr")] if asked else draw["frames"]
kind, card = device()
print("STOKED " + json.dumps({"device": kind, "card": card}), flush=True)
last = None
for f in frames:
    start, busy = time.time(), time.process_time()
    S.frame_set(f)
    file.file_name = f"part-{f:04}-"
    if watch:
        watch.file_name = f"smoke-{f:04}-"
    for old in glob.glob(f"{folder}/part-{f:04}-*") + glob.glob(f"{folder}/smoke-*"):
        os.remove(old)
    ready = time.time()
    bpy.ops.render.render(write_still=False)
    made = glob.glob(f"{folder}/part-{f:04}-*")
    drew = time.time()
    if len(made) != 1:
        raise SystemExit(f"frame {f}: Blender wrote {made or 'no picture'}")
    last = moves(f, last)
    if draw["layers"]:
        data(f)
    os.replace(made[0], f"{folder}/{f:04}.exr")
    # Denoising or loading on the processor shows here; more than a few cores all the time would mean that the card is idle.
    cores = (time.process_time() - busy) / max(time.time() - start, 1e-3)
    print("STOKED " + json.dumps({"frame": f, "cores": round(cores, 1), "seconds": round(time.time() - start, 1), "parts": {"move": round(ready - start, 1), "draw": round(drew - ready, 1), "data": round(time.time() - drew, 1)}}), flush=True)
