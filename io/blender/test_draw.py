"""Finals of moving smoke, tested with Blender alone.  python3 test_draw.py FOLDER BLENDER [cpu]

FOLDER is made anew. BLENDER is the program; its own Python makes the smoke. Run with `cpu` where there is no graphics card."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAKE = """
import bpy, sys, numpy as np, openvdb as vdb
folder = sys.argv[-1]
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
c = bpy.data.objects.new("C", bpy.data.cameras.new("C")); S.collection.objects.link(c); c.location, c.rotation_euler = (0, -4, 0), (1.5708, 0, 0); S.camera = c
S.world = bpy.data.worlds.new("W"); S.render.resolution_x, S.render.resolution_y = 96, 64
S.frame_start, S.frame_end = 1, 9
bpy.ops.wm.save_as_mainfile(filepath=folder + "/set.blend")
n, h = 40, .1
x = (np.mgrid[0:n, 0:n, 0:n].transpose(1, 2, 3, 0) + .5) * h - n * h / 2
for f, at in ((3, -1.0), (7, 1.0)):
    d = np.clip(1 - np.linalg.norm(x - np.array([at, 0, 0]), axis=-1), 0, 1).astype("f4") * 6
    grids = []
    for name, a in (("density", d), ("color", np.repeat((d > 0)[..., None] * .9, 3, -1).astype("f4")), ("glow", np.repeat((d > 5)[..., None] * .5, 3, -1).astype("f4"))):
        g = vdb.FloatGrid() if a.ndim == 3 else vdb.Vec3SGrid(); g.copyFromArray(a); g.name = name
        g.transform = vdb.createLinearTransform(h); g.transform.postTranslate([-n * h / 2 + h / 2] * 3); g.gridClass = vdb.GridClass.FOG_VOLUME; grids.append(g)
    vdb.write(f"{folder}/final.cache/puff.{f:04}.vdb", grids=grids)
"""


def blender(*args):
    return subprocess.run([BLENDER, "-b", *args], capture_output=True, text=True)


def draw(name, frames, change=None):
    """A folder of its own, drawn by a new Blender. Returns what it said."""
    out = os.path.join(ROOT, name)
    if not os.path.exists(out):
        shutil.copytree(os.path.join(ROOT, "made"), out)
        r = blender(os.path.join(out, "set.blend"), "--python-exit-code", "1", "--python", os.path.join(out, "final.cache/final.py"), "--", out)
        assert os.path.exists(os.path.join(out, "final.blend")), r.stdout[-2000:] + r.stderr[-2000:]
    code = open(os.path.join(HERE, "draw.py")).read()
    if change:
        assert change[0] in code
        code = code.replace(*change)
    open(os.path.join(out, "final.cache/draw.py"), "w").write(code)
    return blender(os.path.join(out, "final.blend"), "--python-exit-code", "1", "--python", os.path.join(out, "final.cache/draw.py"), "--", frames)


def picture(name, f):
    code = "import OpenImageIO as o,sys; i=o.ImageInput.open(sys.argv[1]); a=i.read_image('float'); import numpy as np; sys.stdout.buffer.write(np.asarray(a).astype('f4').tobytes())"
    raw = subprocess.run([PYTHON, "-c", code, os.path.join(ROOT, name, f"{f:04}.exr")], capture_output=True, check=True).stdout
    import array
    return array.array("f", raw)


def apart(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / max(sum(map(abs, b)), 1e-9)


if __name__ == "__main__":
    ROOT, BLENDER = map(os.path.abspath, sys.argv[1:3])
    import glob
    PYTHON = (glob.glob(os.path.join(os.path.dirname(BLENDER), "[0-9]*/python/bin/python3*")) + glob.glob(os.path.join(os.path.dirname(BLENDER), "../Resources/[0-9]*/python/bin/python3*")))[0]
    # Everything in the folder goes, so it must be a new or empty one, or one that this test made.
    if os.path.exists(ROOT) and not os.path.exists(ROOT + "/made_by_test_draw") and (not os.path.isdir(ROOT) or os.listdir(ROOT)):
        sys.exit(f"{ROOT} holds something this test did not make: name a new folder")
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(ROOT); open(ROOT + "/made_by_test_draw", "w").close()
    made = os.path.join(ROOT, "made")
    os.makedirs(made + "/final.cache")
    r = blender("--python-exit-code", "1", "--python-expr", MAKE, "--", made)
    assert len(os.listdir(made + "/final.cache")) == 2, r.stdout + r.stderr
    json.dump({"layers": {"puff": {"kind": "volume", "frames": [3, 7], "forward": .3}}, "hide": [], "white": 0, "kept": 2}, open(made + "/final.cache/final.json", "w"))
    json.dump({"frames": [], "samples": 16, "percent": 100, "layers": False, "caches": None, "shutter": .5, "device": "CPU" if "cpu" in sys.argv else "GPU"}, open(made + "/final.cache/draw.json", "w"))
    shutil.copy(os.path.join(HERE, "final.py"), made + "/final.cache/")

    r = draw("both", "3,7")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    r = draw("alone", "7")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    same, moved = apart(picture("both", 7), picture("alone", 7)), apart(picture("both", 7), picture("both", 3))
    print(f"frame 7 after 3 against 7 alone: {same:.6f}; against frame 3: {moved:.4f}")
    assert same < 1e-3 and moved > .05
    print("ok a frame does not depend on the one before")

    # The same frame shown twice by force: the guard must stop, keep the first and not the second.
    r = draw("stuck", "3,7", ("    S.frame_set(f)\n", "    S.frame_set(3)\n"))
    assert r.returncode != 0 and "STALE_SMOKE" in r.stdout + r.stderr, r.stdout[-2000:]
    assert os.path.exists(ROOT + "/stuck/0003.exr") and not os.path.exists(ROOT + "/stuck/0007.exr")
    r = draw("stuck", "3,7")
    assert r.returncode == 0 and apart(picture("stuck", 7), picture("alone", 7)) < 1e-3
    print("ok smoke that stands still stops the run, and the next one goes on")

    # A card that is listed but leaves the work to the processor, as with a driver too old for Blender: made up here by drawing the trial there.
    if "cpu" not in sys.argv:
        r = draw("slow", "3", ('t.cycles.device, t.cycles.use_adaptive_sampling, t.cycles.use_denoising = "CYCLES", "GPU"', 't.cycles.device, t.cycles.use_adaptive_sampling, t.cycles.use_denoising = "CYCLES", "CPU"'))
        assert r.returncode != 0 and "NO_GPU: Blender lists the card" in r.stdout + r.stderr, r.stdout[-2000:]
        assert not glob.glob(ROOT + "/slow/*.exr")
        print("ok no silent drawing on the processor")

    # Blender ends with the program that started it, even one that is killed and can clean up nothing. Many samples, so that it would draw for hours.
    out = os.path.join(ROOT, "left")
    shutil.copytree(made, out)
    job = json.load(open(out + "/final.cache/draw.json"))
    json.dump(job | {"frames": [3], "samples": 1 << 20}, open(out + "/final.cache/draw.json", "w"))
    shutil.copy(os.path.join(HERE, "draw.py"), out + "/final.cache/")
    start = f"import os,subprocess,sys; os.environ['STOKED_PARENT']=str(os.getpid()); p=subprocess.Popen(sys.argv[1:],stdout=open({out + '/said'!r},'w'),stderr=subprocess.STDOUT); print(p.pid,flush=True); p.wait()"
    parent = subprocess.Popen([sys.executable, "-c", start, BLENDER, "-b", out + "/set.blend", "--python-exit-code", "1", "--python", out + "/final.cache/final.py", "--", out], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())

    def lives():
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return False
        if sys.platform != "linux":
            return True
        try:
            return open(f"/proc/{child}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    end = time.time() + 120
    while 'STOKED {"device"' not in open(out + "/said").read() and time.time() < end and lives():
        time.sleep(.5)
    time.sleep(5)
    drew = lives()
    parent.kill()
    parent.wait()
    end = time.time() + 5
    while lives() and time.time() < end:
        time.sleep(.2)
    left = lives()
    if left:
        os.kill(child, signal.SIGKILL)
    assert drew, open(out + "/said").read()[-2000:]
    assert not left, "Blender outlived the program that started it"
    print("ok Blender ends with the program that started it")

    home = os.path.dirname(ROOT).encode()
    assert not [f for f in glob.glob(ROOT + "/*/*.exr") if home in open(f, "rb").read()]
    assert not glob.glob(ROOT + "/*/smoke-*")
    print("ok no path in the pictures")
