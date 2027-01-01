"""Checks of the footage matching mathematics on made-up clips whose answer is known.
Run with Blender's own Python: python test_match.py FOLDER BLENDER STOKED. `cargo test` does."""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import footage as F
import solve as S

SIZE = (1280, 720)
C = np.array(SIZE) / 2


def hide_outside(xy):
    out = (xy[..., 0] < 0) | (xy[..., 0] > SIZE[0]) | (xy[..., 1] < 0) | (xy[..., 1] > SIZE[1])
    return np.where(out[..., None], np.nan, xy)


def test_dome():
    """A sky is judged by the part in view. On an overcast day the low part tells how bright it is above, where most of the light comes from."""
    import match as M
    cie = lambda up: .6 * np.array([1, 1.02, 1.05]) * (1 + 2 * up[:, None]) / 3
    low, tall = np.linspace(.01, .12, 50), np.linspace(.01, .7, 50)
    horizon, zenith, known, _ = M.dome(cie(low), low, False)
    ground = F.sky_light({"horizon": horizon, "zenith": zenith}, [0, 0, 1])
    assert np.allclose(ground, .6 * np.array([1, 1.02, 1.05]) * 7 / 9, rtol=.02) and known != "seen", (ground, known)
    assert M.dome(cie(tall), tall, False)[2] == "seen"                                             # what is in view is not made up
    assert M.dome(cie(low), low, True)[2] != "worked out from the low sky in view, as on any overcast day"   # nor on a sunny day


def test_matte():
    """A dark post and twigs before a fire, seen by a camera that blurs a little, given a rough mask: put before another backdrop they show no fire at their edges."""
    h, w, k = 90, 120, 8
    yy, xx = np.mgrid[0:h * k, 0:w * k] / k
    post = (np.abs(xx - 40 - .3 * (yy - 45)) < 9) | (np.abs(yy - 70) < 6)
    small = lambda a: a.reshape(h, k, w, k, -1).mean((1, 3))
    cover = F.smooth(small(post.astype(float))[..., 0], .7)
    own, fire, night = np.array([.05, .04, .03]), np.array([6, 3, .8]), np.array([.02, .03, .3])
    seen = own * cover[..., None] + fire * (1 - cover[..., None])
    rough = np.roll(cover > .5, 1, 1)                       # drawn by hand, a pixel off
    light, got = F.matte(seen, rough, band=4)
    assert np.abs(got - cover).max() < .08, np.abs(got - cover).max()
    want = own * cover[..., None] + night * (1 - cover[..., None])
    new = lambda l, a: np.abs(l * a[..., None] + night * (1 - a[..., None]) - want).max()
    assert new(light, got) < .05 and new(seen, rough.astype(float)) > .5
    # The same color before and behind: nothing to go by but the mask, softened.
    flat, soft = F.matte(np.full((h, w, 3), .2), rough)
    assert np.abs(flat - .2).max() < 1e-6 and ((soft > .2) & (soft < .8)).any() and np.abs(soft - F.smooth(rough.astype(float), .8)).max() < .02


def test_lay():
    """A piece from a picture taken later, a little brighter and warmer, laid into a sky that gets lighter toward the ground: no line where they meet, and what the piece shows stays."""
    h, w = 120, 200
    yy, xx = np.mgrid[0:h, 0:w]
    sky = np.repeat((150 + .5 * yy)[..., None], 3, -1) + np.random.default_rng(2).normal(0, 1, (h, w, 3))
    late = sky * 1.02 + [6, 3, -2] + .03 * xx[..., None]
    late[50:60, 95:105] -= 60                               # what the piece is there for
    where = ((xx > 40) & (xx < 160) & (yy > 20)).astype(float)
    out = F.lay(sky, late, where)
    step = lambda a, x: np.abs(a[30:110, x - 6:x].mean((0, 1)) - a[30:110, x + 1:x + 7].mean((0, 1))).max()
    assert step(sky + (late - sky) * where[..., None], 41) > 5 and step(out, 41) < .6 and step(out, 160) < .6, (step(out, 41), step(out, 160))
    assert np.abs(out[:, :40] - sky[:, :40]).max() == 0 and out[52:58, 97:103].mean() < sky[52:58, 97:103].mean() - 50


def test_curve():
    r = np.random.default_rng(0)
    gray = r.random((4000, 1)) * .85 + .05
    x = np.clip(gray * (1 + .3 * (r.random((4000, 3)) - .5)), 0, .96)
    assert np.abs(F.develop(F.undevelop(x)) - x).max() < 1e-3
    assert np.abs(F.develop(F.undevelop(x, video=True), video=True) - x).max() < 1e-3
    old = {"white": [.6, 1, .86], "black": [0, .16, .11]}       # a faded print: greenish black, mint white
    shown = F.develop(F.undevelop(x), **old)
    assert np.abs(F.develop(F.undevelop(shown, **old), **old) - shown).max() < 4e-3
    assert np.allclose(F.develop([0., 0, 0], **old), old["black"], atol=1e-3) and np.allclose(F.develop([400.] * 3, **old), old["white"], atol=.02)
    shade, sun = np.array([.11, .13, .19]), np.array([2.8, 5.6, 4.7])
    snow = F.develop(shade + np.array([0, .1, .5, 1])[:, None] * sun, **old)[None]
    lit = F.relight(snow, shade, sun, old, over=(.3, .4), smooth=0)[0]
    assert np.allclose(lit[0], shade, rtol=.02) and (np.diff(lit, axis=0) > 0).all(), lit      # shade stays shade; more light, never a wrong hue
    # Tie to the renderer: these are what develop shows for flat light, without its glow.
    assert abs(float(F.develop([.18] * 3)[0]) - .546) < .01, F.develop([.18] * 3)


def test_turns():
    q = F.quat(S.from_axis(np.array([.3, -.8, .5])))
    assert np.allclose(F.matrix(q), S.from_axis(np.array([.3, -.8, .5])))
    for axis in np.eye(3):                            # half turns are where the usual formula fails
        m = S.from_axis(axis * np.pi)
        assert np.allclose(F.matrix(F.quat(m)), m, atol=1e-9)


def test_png(folder):
    for n in (3, 4):
        a = np.random.default_rng(0).random((7, 5, n)).astype(np.float32)
        F.write_png16(os.path.join(folder, "t.png"), a)
        assert np.abs(F.read_png16(os.path.join(folder, "t.png")) - a).max() < 2e-5


def turning(f, pan, T=60, n=260):
    rng = np.random.default_rng(0)
    d = F.unit(rng.normal(size=(n, 3)) * [.6, .35, 0] + [0, 0, -1])
    R = np.array([S.from_axis(np.radians([pan * .3 * np.sin(t / 20), pan * t / T, .5 * np.sin(t / 9)])) for t in range(T)])
    xy = F.pixels(np.einsum("tij,nj->nti", R, d), f, C) + rng.normal(size=(n, T, 2)) * .3
    xy[:50] += np.cumsum(rng.normal(size=(50, T, 2)), 1) * 2          # things that move by themselves
    xy = hide_outside(xy)
    return xy[np.isfinite(xy[..., 0]).sum(1) > 8], R


def test_turning_camera():
    xy, R = turning(1400, 6)
    r = S.turning_camera(xy, SIZE, 1.)
    assert abs(r["best"] / 1400 - 1) < .06 and r["low"] <= 1400 <= r["high"], r["best"]
    assert np.nanmedian(r["err"][r["still"]]) < .5
    # Hardly any turn cannot tell the lens, and must say so.
    r = S.turning_camera(turning(1400, .2)[0], SIZE, 1.)
    assert r["high"] / r["low"] > 2, (r["low"], r["high"])


def test_given_lens():
    """A lens given by hand is held against the motion where that can tell, and never called good where it cannot."""
    import match as M
    wide = turning(1400, 6)[0]
    assert M.lens_fits(wide, SIZE, 1., 1400, 0)[0] and not M.lens_fits(wide, SIZE, 1., 2800, 0)[0]
    assert M.lens_fits(turning(1400, .2)[0], SIZE, 1., 9000, 0) is None


def test_moving_camera():
    rng = np.random.default_rng(4)
    T, f = 40, 1000.
    X = rng.uniform([-12, -6, -45], [12, 6, -15], (90, 3))
    W = np.array([S.from_axis([.002 * t, .006 * t, 0]) for t in range(T)])
    P = np.stack([.25 * np.arange(T), .3 * np.sin(np.arange(T) / 8), -.05 * np.arange(T)], -1)
    xy = hide_outside(F.pixels(np.einsum("tij,ntj->nti", W, X[:, None] - P[None]), f, C) + rng.normal(size=(90, T, 2)) * .3)
    keep = np.isfinite(xy[..., 0]).sum(1) > 10
    xy, X = xy[keep], X[keep]
    # Start from a wrong lens and shaken poses.
    shaken = np.array([S.from_axis(rng.normal(size=3) * .004) @ w for w in W]).transpose(0, 2, 1)
    p = P + rng.normal(size=P.shape) * .05
    x = S.triangulate(xy, shaken, p, np.full(T, f), C)
    R, p, x, g, wrong, e = S.bundle(xy, shaken, p, x, 1120., C, 1.)
    assert abs(g / f - 1) < max(.02, 3 * wrong), (g, wrong)
    assert np.nanmedian(e) < .5
    scale = np.linalg.norm(P[-1] - P[0]) / np.linalg.norm(p[-1] - p[0])
    path = np.linalg.norm((p - p[0]) @ R[0] * scale - (P - P[0]) @ W[0].T, axis=1)
    assert path.max() < .15, path.max()
    assert (S.rigid_tracks(xy, 1.)[0] > .7).mean() > .9


def test_marks():
    f, pitch, roll = 1500., np.radians(6), np.radians(2)
    up = np.array([np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch), np.sin(pitch)])
    R = S.level_frame(up)
    eye = np.array([0, 0, 2.])
    see = lambda p: F.pixels((np.array(p, float) - eye) @ R, f, C)
    line = lambda a, b: [*see(a), *see(b)]
    A, B, D = (-3, 60, 0), (9, 67, 0), (-17, 75, 0)
    A, B, D = map(np.array, (A, B, D))
    B = A + [12, 7, 0]; D = A + [-7, 12, 0]
    z = lambda p, h: p + np.array([0, 0, h])
    hints = {"vertical": [line(z(p, 0), z(p, 20)) for p in (A, B, D)], "level": [[line(z(A, h), z(B, h)) for h in (3, 18)], [line(z(A, h), z(D, h)) for h in (3, 18)]], "square": True}
    u = S.upright(hints, SIZE, 1100., .5, noise=.3)
    assert abs(u["focal"] / f - 1) < .04, u
    assert np.degrees(np.arccos(np.clip(F.unit(u["up"]) @ up, -1, 1))) < .4
    assert abs(S.standing(see(A), see(z(A, 20)), 20., up, f, C) / -((A - eye) @ R)[2] - 1) < 1e-6
    # Storeys evenly apart and a horizon say it too; storeys alone do not, and must say so.
    even = {"even": [[see(z(A, h)).tolist() for h in range(0, 41, 4)]]}
    horizon = [*F.pixels(np.array([-.3, 1, 0]) @ R, f, C), *F.pixels(np.array([.3, 1, 0]) @ R, f, C)]
    u = S.upright({**even, "horizon": horizon}, SIZE, 1100., .5, noise=.1)
    assert abs(u["focal"] / f - 1) < .1, u
    assert S.upright(even, SIZE, 1100., .5, noise=.1)["focal_doubt"] > .3


def test_relief():
    """Footage of a ground plane with sky above gets the plane's distances, and the sky far away."""
    f, eye = 1000., np.array([0, 0, 10.])
    R = S.level_frame([0, 1, 0])
    rng = np.random.default_rng(2)
    X = np.stack([rng.uniform(-60, 60, 900), rng.uniform(25, 120, 900), np.zeros(900)], -1)

    class V:
        clip_size, points = SIZE, X
    xy = np.array([[640, 600.], [400, 560], [900, 500], [640, 60]])
    d = F.Footage.distances(V, xy, eye, R, f, C, far=3000.)
    want = 10 * f / (xy[:3, 1] - 360)
    assert (np.abs(d[:3] / want - 1) < .12).all(), (d, want)
    assert d[3] == 3000


def noise_picture(w, h, seed):
    import match as M
    rng = np.random.default_rng(seed)
    a = sum(M.box(rng.random((h, w, 1)) - .5, r) * r * 3 for r in (2, 5, 12))
    return np.clip(a / a.std() * 45 + 120, 5, 250).repeat(3, 2).astype(np.float32)


def test_whole(folder, blender, stoked):
    """A made-up panning film with a box in it: solve it, build the box by its pixels, and find it fits."""
    import match as M
    w, h, T, f = 640, 360, 40, 800.
    c = np.array([w, h]) / 2
    far = noise_picture(1500, 760, 1)
    R = [S.level_frame([0, np.cos(.05), np.sin(.05)]) @ S.from_axis(np.radians([.05 * t, -.22 * t, .02 * t])) for t in range(T)]
    yy, xx = np.mgrid[0:h, 0:w]
    eye = np.array([0, 0, 1.7])
    frames = []
    for m in R:
        d = F.rays(np.stack([xx + .5, yy + .5], -1), f, c) @ m.T
        q = F.pixels(d @ R[0], f, c)
        img = np.nan_to_num(M.sample(far, q[..., 0] + 430, q[..., 1] + 200))
        # The front of a box, 8 m wide and 6 m high, 40 m away.
        t = 40 / d[..., 1]
        p = eye + d * t[..., None]
        on = (np.abs(p[..., 0]) < 4) & (p[..., 2] > 0) & (p[..., 2] < 6)
        img[on] = [225, 215, 200]
        frames.append(img)
    film, out = os.path.join(folder, "film.mp4"), os.path.join(folder, "match")
    F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", film, data=np.array(frames).clip(0, 255).astype(np.uint8).tobytes())
    see = lambda x, z: F.pixels((np.array([x, 40, z]) - eye) @ R[0], f, c)
    line = lambda a, b: [*map(float, a), *map(float, b)]
    hints = {"vertical": [line(see(x, 0) + 1, see(x, 6) + 1) for x in (-4, 4)], "horizon": float(F.pixels(np.array([0, 1, 0]) @ R[0], f, c)[1]),
             "size": {"foot": see(-4, 0).tolist(), "top": see(-4, 6).tolist(), "meters": 6}}
    json.dump(hints, open(os.path.join(folder, "hints.json"), "w"))

    def run(*a):
        r = subprocess.run([stoked, *a], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return json.loads(r.stdout)
    r = run("match", "camera", film, "--out", out, "--hints", os.path.join(folder, "hints.json"))
    assert r["kind"] == "turning" and abs(r["focal_px"] / f - 1) < .12 and abs(r["camera_height_m"] - 1.7) < .3, r
    assert len(r["trust"]["not_tested"]) == 1 and "known size" in r["trust"]["not_tested"][0], r
    r = run("match", "plate", out, "--frames", "1-10")
    assert r["pixels"][0] > w + 50, r
    build = os.path.join(folder, "build.py")
    open(build, "w").write(f"""
import sys, bpy
sys.path.insert(0, {out!r})
from footage import Footage
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage({os.path.join(out, 'camera.json')!r}, crop=[360, 360, 140, 0]); F.start(360)
a, b = F.on_ground(*{see(-4, 0).tolist()}), F.on_ground(*{see(4, 0).tolist()})
top = F.reach(a, {float(see(-4, 6)[1])})
me = bpy.data.meshes.new("Box"); me.from_pydata([(p[0], p[1] + y, z) for z in (0, top) for y in (0, 5) for p in (a, b)], [], [(0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5), (4, 5, 7, 6)])
me.materials.append(bpy.data.materials.new("Box")); me.materials[0].use_nodes = True
bpy.context.scene.collection.objects.link(bpy.data.objects.new("Box", me))
F.backdrop(500)
bpy.ops.wm.save_as_mainfile(filepath={os.path.join(folder, 'set.blend')!r})
""")
    b = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", build], capture_output=True, text=True)
    assert b.returncode == 0, b.stdout + b.stderr
    # The crop off the middle must land where it was cut, all through the pan.
    r = run("match", "check", os.path.join(folder, "set.blend"), out, "--frames", "1,20,40")
    assert r["fits"] and r["median_px"] < 1.5, r
    # Nothing the shot holds is named by where it was made: moved, it still finds its footage.
    kept = lambda *p: open(os.path.join(folder, *p)).read()
    assert json.loads(kept("match", "source.json"))["source"]["video"] == "../film.mp4"
    assert json.loads(kept("set.scene.json"))["plate"]["image"] == "match/plate.png"
    for p in (("match", "source.json"), ("match", "camera.json"), ("match", "plate.json"), ("set.scene.json",), *(("match", "tools", f"{v}.json") for v in ("camera", "plate", "check"))):
        assert folder not in kept(*p), p
    moved = folder.rstrip("/") + "-moved"
    os.rename(folder, moved)
    try:
        os.remove(os.path.join(moved, "set.scene.json"))
        tracks = os.path.join(moved, "match", "tracks.npz")
        age = os.path.getmtime(tracks)
        r = run("match", "camera", os.path.join(moved, "film.mp4"), "--out", os.path.join(moved, "match"), "--hints", os.path.join(moved, "hints.json"))
        assert r["kind"] == "turning" and os.path.getmtime(tracks) == age, "followed the clip again though nothing changed"
        r = run("match", "check", os.path.join(moved, "set.blend"), os.path.join(moved, "match"), "--frames", "1")
        assert r["fits"], r
        assert json.load(open(os.path.join(moved, "set.scene.json")))["plate"]["image"] == "match/plate.png"
        # The clip itself as the film: it is not cut again, nor lost.
        clip = os.path.join(moved, "match", "clip.mp4")
        size = os.path.getsize(clip)
        run("match", "camera", clip, "--out", os.path.join(moved, "match"), "--hints", os.path.join(moved, "hints.json"))
        assert os.path.getsize(clip) == size and json.load(open(os.path.join(moved, "match", "source.json")))["source"]["video"] == "clip.mp4"
    finally:
        os.rename(moved, folder)
    # A set two degrees off must not pass.
    baked = json.load(open(os.path.join(folder, "set.scene.json")))
    box = next(o for o in baked["objects"] if "Box" in o["path"])
    box["poses"][0]["p"][0] += 1.4
    json.dump(baked, open(os.path.join(folder, "off.scene.json"), "w"))
    r = run("match", "check", os.path.join(folder, "off.scene.json"), out, "--frames", "1,20,40")
    assert not r["fits"], r
    # The same box as a fine mesh that wears the footage: its outline still has to fit.
    baked = json.load(open(os.path.join(folder, "set.scene.json")))
    box, film = next(o for o in baked["objects"] if "Box" in o["path"]), next(o for o in baked["objects"] if "Backdrop" in o["path"])["material"]
    points, triangles = [np.array(p) for p in box["points"]], box["triangles"]
    for _ in range(5):
        new, finer = {}, []

        def middle(a, b):
            if (min(a, b), max(a, b)) not in new:
                new[min(a, b), max(a, b)] = len(points)
                points.append((points[a] + points[b]) / 2)
            return new[min(a, b), max(a, b)]
        for a, b, c in triangles:
            p, q, r = middle(a, b), middle(b, c), middle(c, a)
            finer += [[a, p, r], [p, b, q], [r, q, c], [p, q, r]]
        triangles = finer
    box |= {"points": [p.tolist() for p in points], "triangles": triangles, "material": film}
    for name, aside, fits in (("dressed", 0, True), ("dressed_off", 1.4, False)):
        box["poses"][0]["p"][0] += aside
        json.dump(baked, open(os.path.join(folder, name + ".scene.json"), "w"))
        r = run("match", "check", os.path.join(folder, name + ".scene.json"), out, "--frames", "1,20,40")
        assert r["fits"] == fits and all(f["edges"] for f in r["frames"]), (name, r)
    # Nothing but the footage itself: that is no fit, and the check says so.
    baked["objects"].remove(box)
    json.dump(baked, open(os.path.join(folder, "empty.scene.json"), "w"))
    r = subprocess.run([stoked, "match", "check", os.path.join(folder, "empty.scene.json"), out, "--frames", "1"], capture_output=True, text=True)
    assert r.returncode != 0 and "nothing compared" in r.stdout + r.stderr, r


if __name__ == "__main__":
    folder, blender, stoked = sys.argv[1:]
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(*{0: (), 1: (folder,), 3: (folder, blender, stoked)}[f.__code__.co_argcount])
            print("ok", name)
