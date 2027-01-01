"""The work behind `stoked match`: camera, plate, light and check. Run with Blender's own Python, which has numpy.

python match.py VERB OPTIONS.json      (prints one JSON object; the tool writes the options)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import footage as F
import solve as S
from footage import Footage, pixels, rays, unit


def stop(message):
    raise SystemExit(message)


def load(path):
    try:
        return json.load(open(path)) if path else {}
    except (OSError, ValueError) as e:
        stop(f"{path}: {e}")


def options(path):
    """The tool's options. They lie in the match folder's `tools`, and what is in the shot's folder is named from the match folder."""
    o, home = load(path), os.path.dirname(os.path.dirname(os.path.abspath(path)))
    for k in ("video", "out", "hints", "dir", "edges", "clip", "picture"):
        if o.get(k):
            o[k] = os.path.normpath(os.path.join(home, o[k]))
    return o


def known_keys(d, allowed, what):
    extra = sorted(set(d) - set(allowed))
    if extra:
        stop(f"{what}: unknown {extra}; known are {sorted(allowed)}")


# ---- Camera.
def snap(img, line, px):
    """The straight edge in the picture nearest a roughly marked line, or None if there is no clear one."""
    a, b = np.array(line, float).reshape(2, 2)
    long = np.linalg.norm(b - a)
    if long < 12 * px:
        return None
    n = np.array([-(b - a)[1], (b - a)[0]]) / long
    offsets = np.arange(-7, 7.01, .5) * px
    pieces = max(4, int(long / (10 * px)))
    along = (np.arange(pieces * 10) + .5) / (pieces * 10)
    p = a + (b - a) * along[:, None]
    grid = p[:, None] + n * offsets[None, :, None]
    step = sample(img, *(np.moveaxis(grid + n * px, -1, 0) - .5)) - sample(img, *(np.moveaxis(grid - n * px, -1, 0) - .5))
    step = np.nan_to_num(step).reshape(pieces, 10, len(offsets), 3).mean(1)
    score = np.linalg.norm(step, axis=-1)
    # Every line through the band: which one has the most edge under it?
    ends = np.arange(len(offsets))
    at = (np.arange(pieces) + .5) / pieces
    i, j = np.meshgrid(ends, ends, indexing="ij")
    where = i[..., None] * (1 - at) + j[..., None] * at
    low = np.minimum(where.astype(int), len(offsets) - 2)
    part = where - low
    k = np.arange(pieces)
    # The same edge all along keeps its sign: add up steps, not their sizes.
    v = step[k, low] * (1 - part)[..., None] + step[k, low + 1] * part[..., None]
    total = np.linalg.norm(v.mean(2), axis=-1) * np.exp(-.5 * ((offsets[i] ** 2 + offsets[j] ** 2) / 2) / (4 * px) ** 2)
    best = np.unravel_index(np.argmax(total), total.shape)
    if total[best] < 4 or total[best] < 2.5 * np.median(total):
        return None
    return [*(a + n * offsets[best[0]]), *(b + n * offsets[best[1]])]


def snap_all(img, hints, px, notes):
    """Marks come from a person's or an agent's eye; the picture knows better, to a fraction of a pixel."""
    moved, kept = [], 0

    def one(line):
        nonlocal kept
        s = snap(img, line, px)
        if s is None:
            kept += 1
            return line
        moved.append(max(np.hypot(s[0] - line[0], s[1] - line[1]), np.hypot(s[2] - line[2], s[3] - line[3])))
        return s
    out = dict(hints)
    if "vertical" in hints:
        out["vertical"] = [one(l) for l in hints["vertical"]]
    if "level" in hints:
        out["level"] = [[one(m) for m in g] if np.ndim(g[0]) else one(g) for g in hints["level"]]
    if moved or kept:
        notes.append(f"{len(moved)} marked lines moved onto edges, by up to {max(moved, default=0):.1f} px; {kept} left where they were marked")
    return out


def cut_clip(o, out):
    """Our own copy of the part of the film that matters, one picture per frame. If the film is that copy already, it stays as it is."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", o["video"]], capture_output=True, text=True)
    if probe.returncode:
        stop(f"{o['video']}: {probe.stderr.strip()[-300:]}")
    a, b = (probe.stdout.strip().split(",")[0].split("/") + ["1"])[:2]
    fps = o["fps"] or float(a) / float(b)
    rate = f"{a}/{b}" if not o["fps"] else repr(o["fps"])
    if os.path.exists(out) and os.path.samefile(o["video"], out):
        if o["start"] or o["seconds"] or o["fps"] and abs(o["fps"] - float(a) / float(b)) > 1e-3:
            stop(f"{out} is the clip made from the film. To cut it again give the film itself, or leave out --start, --seconds and --fps")
        return fps
    part = ["-t", repr(o["seconds"])] if o["seconds"] else []
    F.ffmpeg("-y", "-ss", repr(o["start"]), *part, "-i", o["video"], "-map", "0:v:0", "-vf", f"fps={rate},crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0,setsar=1", "-an",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "6", "-pix_fmt", "yuv420p", "-map_metadata", "-1", out)
    return fps


def tracker(blender, *args):
    r = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.py"), "--", *map(str, args)], capture_output=True, text=True)
    return r.returncode == 0 and os.path.exists(args[2 if args[0] == "solve" else -1]), (r.stdout + r.stderr)[-600:]


def spread_out(xy, size, most):
    """The longest tracks, taking turns between parts of the picture and of the clip."""
    seen = np.isfinite(xy[..., 0])
    first = seen.argmax(1)
    at = xy[np.arange(len(xy)), first]
    cell = (at // (max(size) / 6)).astype(int)
    group = cell[:, 0] * 1000 + cell[:, 1] * 10 + first * 6 // xy.shape[1] * 100000
    rank = np.zeros(len(xy), int)
    count = {}
    for i in np.argsort(-seen.sum(1), kind="stable"):
        rank[i] = count.get(group[i], 0)
        count[group[i]] = rank[i] + 1
    return np.sort(np.lexsort((-seen.sum(1), rank))[:most])


SIZE_KEYS = "foot top a b left right ground camera_height meters again".split()


def metric_depth(size, up, f, c):
    """A pixel on the ground, how deep it is in meters, and how high the camera is above it."""
    known_keys(size, SIZE_KEYS, "hints size")
    if "top" in size:
        foot = size["foot"]
        d = S.standing(foot, size["top"], size["meters"], up, f, c)
    elif "a" in size:
        foot = size["a"]
        a, b = (rays(size[k], f, c) for k in "ab")
        if a @ up >= -1e-3 or b @ up >= -1e-3:
            stop("hints size: a and b must be on the ground, below the horizon")
        high = size["meters"] / np.linalg.norm(a / -(a @ up) - b / -(b @ up))
        d = high / -(a @ up)
    elif "left" in size:
        # A known width, square to the view, and where the ground is below it.
        foot = size["foot"]
        across = rays(size["right"], f, c) - rays(size["left"], f, c)
        d = size["meters"] / np.linalg.norm(across)
    elif "camera_height" in size:
        foot = size.get("ground")
        if foot is None:
            return None, None, float(size["camera_height"])
        d = size["camera_height"] / -(rays(foot, f, c) @ up)
    else:
        stop('hints size: give {"foot": [x, y], "top": [x, y], "meters": 12}, {"a": .., "b": .., "meters": ..} on the ground, {"left": .., "right": .., "foot": .., "meters": ..} for a known width, or {"camera_height": 1.6}')
    if not d > 0:
        stop("hints size: those pixels do not fit an upright thing in front of the camera; are foot and top swapped?")
    return foot, float(d), float(-(rays(foot, f, c) @ up) * d)


def camera(o):
    out = o["out"]
    os.makedirs(out, exist_ok=True)
    clip, tracks = os.path.join(out, "clip.mp4"), os.path.join(out, "tracks.npz")
    hints = load(o["hints"])
    known_keys(hints, "frame vertical level even square horizon size focal_px fov_deg snap".split(), "hints")
    source = {k: o[k] for k in ("video", "start", "seconds", "fps")}
    # A film kept with the shot is named from this folder, so that the shot can move; others by their full path.
    if not (near := os.path.relpath(source["video"], out)).startswith(os.path.join("..", "..")):
        source["video"] = near
    old = os.path.join(out, "source.json")
    # Following features is the slow part; new hints do not change it.
    if not (os.path.exists(tracks) and os.path.exists(old) and load(old).get("source") == source):
        for name in ("solved.npz", "camera.json"):
            if os.path.exists(os.path.join(out, name)):
                os.remove(os.path.join(out, name))
        rate = cut_clip(o, clip)
        ok, said = tracker(o["blender"], "follow", clip, tracks)
        if not ok:
            stop("Blender could not follow the clip: " + said)
        json.dump({"source": source, "fps": rate}, open(old, "w"))
    fps = load(old)["fps"]
    d = np.load(tracks)
    xy, size = d["xy"].astype(float), tuple(int(x) for x in d["size"])
    n, T = xy.shape[:2]
    ref = int(hints.get("frame", 1)) - 1
    if not 0 <= ref < T:
        stop(f"hints frame must be 1 to {T}")
    c, px = np.array(size) / 2, max(size) / 1280
    tol = 1.0 * px
    reasons, notes = [], []
    level = 0                                        # 0 good, 1 doubtful, 2 bad

    def doubt(how, why):
        nonlocal level
        level = max(level, how)
        reasons.append(why)
    seen = np.isfinite(xy[..., 0])
    alive = seen[:, :-1].sum(0)
    lost = 1 - (seen[:, :-1] & seen[:, 1:]).sum(0) / np.maximum(alive, 1)
    cuts = [int(t) + 2 for t in np.flatnonzero((lost > .7) & (alive >= 8))]
    if cuts:
        doubt(2, f"the picture changes at once at frame {cuts}: a cut? Match each shot by itself with --start and --seconds")
    given = hints.get("focal_px") or (size[0] / 2 / np.tan(np.radians(hints["fov_deg"]) / 2) if "fov_deg" in hints else None)
    long = xy[seen.sum(1) >= min(T, max(8, T // 12))]
    turn = S.turning_camera(long[spread_out(long, size, 260)], size, tol, given, ref) if len(long) >= 8 else None
    share, asked = S.rigid_tracks(long, tol) if len(long) >= 12 else (np.zeros(len(long)), np.zeros(len(long)))
    rigid = (share > .7) & (asked > 0)
    kept = spread_out(long, size, 260) if len(long) else np.zeros(0, int)
    explained = turn["still"].sum() if turn else 0
    moving = rigid[kept].sum() > 20 and explained < .6 * rigid[kept].sum()
    if o["kind"] != "auto":
        moving = o["kind"] == "moving"
    points = np.zeros((0, 3))
    if moving:
        good = np.flatnonzero(rigid)
        held, use = good[::6], np.setdiff1d(good, good[::6])
        use = use[spread_out(long[use], size, 100)]
        np.savez(os.path.join(out, "use.npz"), xy=long[use], size=size)
        # Two solves from different lenses: where they agree, the footage decided.
        guesses = [given] if given else [k * max(size) for k in (.65, 1., 1.6)]
        def attempt(guesses, name):
            files = [os.path.join(out, f"solved_{name}{i}.npz") for i in range(len(guesses))]
            for f in files:
                if os.path.exists(f):
                    os.remove(f)
            with ThreadPoolExecutor() as pool:
                done = list(pool.map(lambda a: tracker(o["blender"], "solve", clip, os.path.join(out, "use.npz"), *a), zip(files, guesses)))
            return [np.load(f) for f, ok in zip(files, done) if ok[0]]

        def settle(found):
            """Our own adjustment of everything at once; from any good start it ends in the same place."""
            done = []
            for s in found:
                P4 = s["poses"].copy()
                ok = np.isfinite(P4[:, 0, 0])
                if ok.sum() < max(8, .5 * T):
                    continue
                near = np.flatnonzero(ok)
                for t in np.flatnonzero(~ok):
                    P4[t] = P4[near[np.argmin(abs(near - t))]]
                R, P, f = P4[:, :3, :3], P4[:, :3, 3], float(s["focal"])
                R = R / np.linalg.norm(R, axis=1, keepdims=True)
                X = S.triangulate(long[use], R, P, np.full(T, f), c)
                R, P, X, f, wrong, e = S.bundle(long[use], R, P, X, f, c, tol, refine=not given)
                e = e[np.isfinite(e)]
                done.append(dict(R=R, P=P, focal=f, doubt=wrong, miss=float((np.minimum(e / tol, 3) ** 2).mean()), lost=int((~ok).sum())))
            return done
        found = settle(attempt(guesses, "a"))
        if not found:
            stop("Blender found no moving camera in this clip; try --kind turning, or a part of the clip with more to see")
        least = lambda: min(found, key=lambda s: s["miss"])
        # A start too far off can settle in a false valley; those show by their error.
        agree = lambda: [s for s in found if s["miss"] < 1.15 * least()["miss"] + .02]
        if not given and len(agree()) < 2:
            # Come at the best answer again from both sides.
            found += settle(attempt([least()["focal"] * k for k in (.85, 1.18)], "b"))
        best, same = least(), agree()
        focal, R, P = best["focal"], best["R"], best["P"]
        others = [s["focal"] for s in same]
        apart = float(np.log(max(others) / min(others)))
        focal_doubt = .03 if given else max(apart, 2 * best["doubt"], .01)
        notes.append(f"{len(same)} of {len(found)} solves from different lenses settled on this answer or one as good")
        if len(same) == 1 and not given:
            doubt(1, "only one solve reached this answer: check it against the picture or give focal_px or fov_deg")
            focal_doubt = max(focal_doubt, .15)
        if apart > .06:
            doubt(1 if apart < .2 else 2, f"equally good solves disagree: focal {min(others):.0f} to {max(others):.0f} px; the camera moves too little, or give focal_px or fov_deg")
        if best["lost"]:
            doubt(1 if best["lost"] < T / 20 else 2, f"{best['lost']} of {T} frames could not be solved at first")
        focals = np.full(T, focal)
        # Points and errors from every rigid track; the error only from those no solve has seen.
        X = S.triangulate(long[good], R, P, focals, c)
        err = np.linalg.norm(S.reproject(X, R, P, focals, c) - long[good], axis=-1)
        fine = np.nan_to_num(np.nanmedian(err, axis=1), nan=99) < 2 * tol
        points = X[fine]
        err = np.linalg.norm(S.reproject(S.triangulate(long[held], R, P, focals, c), R, P, focals, c) - long[held], axis=-1)
        used, kind = int(len(use)), "moving"
        # Rays to the same point must differ in direction, or its distance is a guess.
        rel = X[fine][:, None] - P[None]
        rel = unit(rel) * np.where(seen_in(long[good][fine]), 1, np.nan)[..., None]
        first = np.array([r[np.isfinite(r[:, 0])][[0, -1]] for r in rel])
        angle = np.degrees(np.arccos(np.clip((first[:, 0] * first[:, 1]).sum(-1), -1, 1)))
        angle = float(np.median(angle)) if len(angle) else 0.
        notes.append(f"typical point seen from directions {angle:.1f} degrees apart")
        if angle < 1:
            doubt(1 if angle > .3 else 2, f"points are seen from directions only {angle:.2f} degrees apart: distances are rough")
    else:
        if turn is None:
            if not hints:
                stop("too little to follow in this clip; mark vertical lines, a horizon and a known size in a hints file (see docs/match.md)")
            R, focals, err, used = np.repeat(np.eye(3)[None], T, 0), np.full(T, given or 1.1 * max(size)), np.array([np.nan]), 0
            focal, focal_doubt, kind = focals[0], .03 if given else .5, "still"
            doubt(1, "too little to follow: the camera is taken to stand still")
        else:
            R, focals, err, used = turn["R"], turn["focal"], turn["err"][turn["still"]], int(turn["still"].sum())
            focal, focal_doubt = turn["best"], max(np.log(turn["high"] / turn["low"]) / 3.3, .03 if given else .08)
            # Never surer than 8 percent: phones scan the picture line by line and steady it, which bends a turn.
            corner = np.array([[0, 0], [size[0], 0], size, [0, size[1]]], float)
            far = pixels(np.einsum("tij,nj->nti", R, rays(corner, focal, c)), focals[None], c) - corner[:, None]
            swing = float(np.linalg.norm(far, axis=-1).max())
            kind = "still" if swing < 1.5 * px else "turning"
            notes.append(f"the picture moves by up to {swing:.0f} px")
            if kind == "still":
                R, focals = np.repeat(np.eye(3)[None], T, 0), np.full(T, focal)
            if used < 12:
                doubt(1 if used >= 6 else 2, f"only {used} features stand still in the picture")
            at = np.nanmedian(np.where(turn["still"][:, None, None], long[kept], np.nan), axis=1)[turn["still"]]
            reach = np.ptp(at, axis=0) / size
            if reach.min() < .25:
                doubt(1, f"what stands still covers only {reach[0] * 100:.0f} by {reach[1] * 100:.0f} percent of the picture")
            if turn["held"].any():
                doubt(1, f"{int(turn['held'].sum())} frames show too little to follow; the camera is held still there")
            if turn["zoomed"]:
                doubt(1, f"the lens zooms, focal {focals.min():.0f} to {focals.max():.0f} px: Blender follows that, our own renderer keeps the first frame's")
        # R so far carries the reference frame's directions into each frame's.
        R = np.transpose(R, (0, 2, 1))
        P = np.zeros((T, 3))
    error = [float(np.nanmedian(err)), float(np.nanpercentile(err, 90))] if np.isfinite(err).any() else None
    if error and error[0] > 1.5 * px:
        doubt(1 if error[0] < 3 * px else 2, f"followed features miss by {error[0]:.1f} px at the median")
    elif error and moving and error[1] > 5 * px:
        doubt(1 if error[1] < 12 * px else 2, f"one feature in ten misses by over {error[1]:.0f} px: part of the clip did not solve")

    # What the level of trust says nothing about: it was given, and nothing in the clip speaks for or against it.
    untested = []
    if given:
        fits = lens_fits(long[kept], size, tol, given, ref) if kind == "turning" else None
        if fits is None:
            untested.append(f"the lens, {given:.0f} px, is what the hints say")
        elif not fits[0]:
            doubt(1, f"the hints give a focal of {given:.0f} px, the motion asks for {fits[1]:.0f} to {fits[2]:.0f}")
    if "size" in hints and "again" not in hints["size"]:
        untested.append("scale, distances and speeds rest on the one known size in the hints" + (": a camera that does not travel measures no distance" if not moving else ""))

    # Which way is up, and the lens once more, from what was marked.
    before = focal_doubt
    marked = any(k in hints for k in ("vertical", "level", "horizon", "even"))
    if marked and hints.get("snap", True):
        img = F.ffmpeg("-i", clip, "-vf", f"select=eq(n\\,{ref})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        hints = snap_all(box(np.frombuffer(img, np.uint8).reshape(size[1], size[0], 3).astype(np.float32), 1), hints, px, notes)
    u = S.upright(hints, size, focals[ref], focal_doubt) if marked else None
    if u and not given:
        alone = S.upright(hints, size, focals[ref], .6)
        off = abs(np.log(alone["focal"] / focals[ref]))
        if alone["focal_doubt"] < .3 and off > 2 * np.hypot(alone["focal_doubt"], focal_doubt):
            doubt(1, f"the marked lines alone ask for a focal of {alone['focal']:.0f} px, the motion for {focals[ref]:.0f}: look the lines over")
    if u:
        tilt = u["tilt_doubt"]
        worst = max(map(abs, u["misses"]))
        notes.append(f"marked lines fit to {worst:.1f} px")
        if worst > 6 * px:
            doubt(1, f"the marked lines contradict each other or the lens by {worst:.0f} px")
        if not moving:
            k = u["focal"] / focals[ref]
            if abs(np.log(k)) > .002 and turn is not None and kind == "turning":
                again = S.nodal(long[kept], u["focal"], c, tol, ref, start=(np.array([S.rescale(R.transpose(0, 2, 1), focals[ref], u["focal"])])[0], focals * k))
                if again is not None:
                    R, err = again[0].transpose(0, 2, 1), again[2][again[3]]
                    error = [float(np.nanmedian(err)), float(np.nanpercentile(err, 90))]
            focals = focals * k
            focal_doubt = u["focal_doubt"]
        up = u["up"]
    elif moving:
        # Cameras are held level, so their sideways axes all lie flat.
        _, s, vt = np.linalg.svd(R[:, :, 0])
        up = vt[2] * np.sign(vt[2] @ R[:, :, 1].mean(0)) if s[1] > .1 * s[0] else unit(R[:, :, 1].mean(0))
        up, tilt = R[ref].T @ up, 5.
        doubt(1, "which way is up is only guessed: mark vertical lines or a horizon")
    else:
        up, tilt = np.array([0, 1., 0]), 30.
        doubt(1 if kind != "still" else 2, "which way is up is only guessed: mark vertical lines or a horizon")
    if focal_doubt > .12:
        doubt(1 if focal_doubt < .3 else 2, f"the lens is uncertain by {focal_doubt * 100:.0f} percent: mark level lines in two directions, or give focal_px or fov_deg")
    if u and hints.get("square") and not given and not moving and before > .25:
        doubt(1, "the lens rests only on the claim that the two sets of level lines meet at a right angle: be sure of it, or give a second clue")
    if u and tilt > 1.5:
        doubt(1, f"tilt is uncertain by {tilt:.1f} degrees: mark more or longer lines")

    f0 = focals[ref]
    flat = S.level_frame(up)                         # reference camera to world
    turnto = flat @ R[ref].T
    R = np.einsum("ij,tjk->tik", turnto, R)
    start = P[ref].copy()
    P = (P - start) @ turnto.T
    points = (points - start) @ turnto.T
    foot = None
    if "size" in hints:
        foot, deep, high = metric_depth(hints["size"], up, f0, c)
    else:
        deep, high = None, 1.6 if not moving else None
        doubt(1, "size is only guessed: give one known size in the hints")
    if moving:
        cam = points @ flat
        q = pixels(cam, f0, c)
        if deep is not None:
            with np.errstate(invalid="ignore"):
                away = np.hypot(*(q - foot).T)
                away = np.where(np.isfinite(away), away, np.inf)
            close = np.argsort(away)[:5]
            if away[close[2]] > 90 * px and "again" not in hints["size"]:
                doubt(1, "no solved points near the known size, so the scale is rough: pick a thing with texture around its foot")
            k = deep / float(np.median(-cam[close, 2]))
            again = hints["size"].get("again")
            if again:
                # The same thing marked in another frame: no need to trust whatever was solved around it.
                known_keys(again, ["frame", "foot", "top"], "hints size again")
                which = "top" if "top" in again else "foot"
                here = hints["size"].get(which, foot)
                g = int(again["frame"]) - 1
                if not 0 <= g < T:
                    stop(f"hints size again: frame must be 1 to {T}")
                pair = np.array([[here, again[which]]], float)
                two = [ref, g]
                spot = S.triangulate(pair, R[two], P[two], focals[two], c)
                off = np.linalg.norm(S.reproject(spot, R[two], P[two], focals[two], c) - pair, axis=-1).max()
                if not off < 4 * px:
                    doubt(1, f"the known size's two sightings miss each other by {off:.0f} px")
                s = deep if which == "foot" else S.standing(foot, here, hints["size"]["meters"], up, f0, c, top_too=True)
                k = s / float(spot[0] @ (flat @ np.array([0, 0, -1.])))
        else:
            k = 100 / float(np.median(-cam[:, 2]))
            if high is not None:
                doubt(1, 'give "ground": [x, y] beside camera_height, a pixel on the ground, to set the scale of a moving camera')
        P, points = P * k, points * k
        if high is None:
            high = -float(np.percentile(points[:, 2], 5))
    origin = np.array([0, 0, -high]) + (0 if foot is None else (flat @ rays(foot, f0, c)) * deep * np.array([1, 1, 0]))
    P, points = P - origin, points - origin
    trust = {"level": ["good", "doubtful", "bad"][level], "reasons": reasons, "not_tested": untested}
    result = {
        "format": "stoked.camera/1", "kind": kind, "trust": trust,
        "error_px": error and {"median": round(error[0], 3), "p90": round(error[1], 3), "features": used, "held_out": bool(moving)},
        "doubt": {"focal_percent": round(focal_doubt * 100, 1), "tilt_deg": round(float(tilt), 2)}, "notes": notes,
        "size": size, "fps": fps, "frames": [1, T], "reference_frame": ref + 1, "source": source,
        "focal_px": round(float(f0), 3) if np.ptp(focals) < 1e-6 else [round(float(x), 3) for x in focals],
        "poses": [{"p": [round(float(x), 6) for x in p], "q": [round(float(x), 9) for x in F.quat(r)]} for p, r in zip(P, R)],
        "points": [[round(float(x), 3) for x in p] for p in points],
    }
    json.dump(result, open(os.path.join(out, "camera.json"), "w"))
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.abspath(out) != here:
        open(os.path.join(out, "footage.py"), "w").write(open(os.path.join(here, "footage.py")).read())
    tilted = R[ref][:, 2]
    say = {k: result[k] for k in ("kind", "trust", "error_px", "doubt", "notes", "size", "fps", "frames", "reference_frame")}
    say |= {"focal_px": round(float(f0), 1), "camera_height_m": round(float(P[ref][2]), 2), "pitch_deg": round(float(np.degrees(np.arcsin(-tilted[2]))), 2),
            "roll_deg": round(float(np.degrees(np.arctan2(-R[ref][2, 0], R[ref][2, 1]))), 2), "solved_points": len(points), "wrote": os.path.join(out, "camera.json")}
    return say


def lens_fits(tracks, size, tol, given, ref):
    """Does the way a turning camera moves the picture bear out the lens that was given? `None` if it cannot tell, else whether, and the range it asks for."""
    free = S.turning_camera(tracks, size, tol, None, ref)
    if free is None or free["high"] / free["low"] > 1.5:
        return None
    # Phones scan the picture line by line and steady it: never surer than this.
    low, high = free["low"] / 1.15, free["high"] * 1.15
    return low <= given <= high, low, high


def seen_in(xy):
    return np.isfinite(xy[..., 0])


# ---- Pictures of the clip.
def frames_of(V, wanted):
    """Chosen frames (counted from 1) as a dict of 8-bit pictures."""
    w, h = V.clip_size
    wanted = sorted(set(wanted))
    pick = "+".join(f"eq(n\\,{f - V.frames[0]})" for f in wanted)
    raw = F.ffmpeg("-i", os.path.join(V.folder, "clip.mp4"), "-vf", f"select='{pick}'", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return dict(zip(wanted, a))


def sample(img, x, y):
    """Bilinear, NaN outside."""
    h, w = img.shape[:2]
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    x, y = np.where(inside, x, 0), np.where(inside, y, 0)
    i, j = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    a, b = (x - i)[..., None], (y - j)[..., None]
    v = (img[j, i] * (1 - a) + img[j, i + 1] * a) * (1 - b) + (img[j + 1, i] * (1 - a) + img[j + 1, i + 1] * a) * b
    return np.where(inside[..., None], v, np.nan).astype(np.float32)


def box(a, r):
    """Three box passes along both axes, like the renderer's blur."""
    for axis in (0, 1):
        for _ in range(3):
            p = np.concatenate([np.repeat(a.take([0], axis), r + 1, axis), a, np.repeat(a.take([-1], axis), r, axis)], axis)
            s = np.cumsum(p, axis)
            n = a.shape[axis]
            a = (s.take(range(2 * r + 1, 2 * r + 1 + n), axis) - s.take(range(n), axis)) / (2 * r + 1)
    return a


def glow(light):
    """What the renderer's lens adds around bright things (render/src/lib.rs, `develop`), at 1/6 size and up."""
    h, w = light.shape[:2]
    x = np.clip(light, 0, 20)
    g = x ** 3 / (x * x + 2.25)
    th, tw = -(-h // 6), -(-w // 6)
    p = np.pad(g, ((0, th * 6 - h), (0, tw * 6 - w), (0, 0)), "edge")
    t = p.reshape(th, 6, tw, 6, 3).mean((1, 3))
    s = .07 * box(t, max(1, th // 60)) + .03 * (box(t, max(2, th // 14)) + box(t, max(3, th // 5))) + .10 * t
    yy, xx = np.mgrid[0:h, 0:w]
    return sample(s, np.clip((xx + .5) / 6 - .5, 0, tw - 1), np.clip((yy + .5) / 6 - .5, 0, th - 1))


def span(text, V):
    a, _, b = str(text).partition("-")
    try:
        a, b = int(a), int(b or a)
    except ValueError:
        stop(f"frames '{text}': write 1-24 or 12")
    if not V.frames[0] <= a <= b <= V.frames[1]:
        stop(f"frames {a}-{b} are outside the clip, {V.frames}")
    return a, b


# ---- Plate.
def keep_look(V, o):
    """The look the shot will be shown with, kept beside the camera so that set scripts take colors back the same way."""
    V.look = F.look_of({**(o.get("look") or {}), "exposure": o["exposure"]})
    json.dump(V.look, open(os.path.join(V.folder, "look.json"), "w"))
    return V.look


def plate(o):
    V = Footage(os.path.join(o["dir"], "camera.json"))
    T, c = len(V.P), V.center
    moving = V.info["kind"] == "moving"
    a, b = span(o["frames"] or (str(V.ref) if moving else f"1-{min(T, 25)}"), V)
    if moving:
        a = b = a if a == b else (a + b) // 2
    r = a - V.frames[0]
    f, w, h = V.focal[r], *V.clip_size
    # The canvas covers all the camera ever sees while it turns.
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    near = range(T) if not moving else [r]
    reach = np.concatenate([pixels((V.R[r].T @ V.R[t] @ rays(corners, V.focal[t], c).T).T, f, c) for t in near])
    reach = np.nan_to_num(reach, nan=0)
    lo = np.maximum(np.floor(reach.min(0)), [-w, -h]).astype(int)
    hi = np.minimum(np.ceil(reach.max(0)), [2 * w, 2 * h]).astype(int)
    W, H = hi - lo
    x, y = np.meshgrid(np.arange(W) + lo[0] + .5, np.arange(H) + lo[1] + .5)
    d = rays(np.stack([x, y], -1), f, c) @ V.R[r].T

    def warp(img, t):
        q = pixels(d @ V.R[t], V.focal[t], c)
        return sample(img, q[..., 0] - .5, q[..., 1] - .5)
    inside = [int(v) for v in np.unique(np.linspace(a, b, min(b - a + 1, 13 if o.get("keep") != "dark" else 40)).round())]
    # Beyond the chosen frames only to fill what they never saw, nearest in time first.
    rest = [] if moving else sorted((int(v) for v in np.unique(np.linspace(1, T, min(T, 25)).round()) if not a <= v <= b), key=lambda v: min(abs(v - a), abs(v - b)))
    pictures = frames_of(V, inside + rest)
    stack = np.stack([warp(pictures[v], v - V.frames[0]) for v in inside])
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        img = np.nanmedian(stack, axis=0)
        if o.get("keep") == "dark":
            # The camera's own exposure drifts: bring every frame to the brightness of the middle one.
            for k in stack:
                k *= np.nanmedian(np.where(img.sum(-1) > 60, img.sum(-1), np.nan) / np.maximum(k.sum(-1), 1))
            stack = np.minimum(stack, 255)
            # The whole pixel of one of the darkest frames, so that colors stay true.
            order = np.argsort(np.where(np.isfinite(stack[..., 0]), stack.sum(-1), np.inf), axis=0)
            pick = np.take_along_axis(stack, order[2:5, ..., None], axis=0).mean(0)
            img = np.where(np.isfinite(pick), pick, img)
    direct = float(np.isfinite(img[..., 0]).mean())
    for v in rest:
        gap = np.isnan(img[..., 0])
        if not gap.any():
            break
        img[gap] = warp(pictures[v], v - V.frames[0])[gap]
    gap = np.isnan(img[..., 0])
    for outline in o["erase"]:
        q = np.array(outline, float).reshape(-1, 2)
        inside_it = np.zeros(gap.shape, bool)
        for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
            if y0 != y1:
                inside_it ^= ((y >= min(y0, y1)) & (y < max(y0, y1))) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        # Blend across from what stands on both sides, row by row.
        for j in np.flatnonzero(inside_it.any(1)):
            i = np.flatnonzero(inside_it[j])
            a_, b_ = i[0], i[-1] + 1
            sides = [v for v in (img[max(0, j - 2):j + 3, max(0, a_ - 9):max(0, a_ - 2)], img[max(0, j - 2):j + 3, b_ + 2:b_ + 9]) if v.size and np.isfinite(v).all()]
            if sides:
                l, r_ = (np.median(v.reshape(-1, 3), axis=0) for v in (sides[0], sides[-1]))
                k = ((i - a_ + .5) / (b_ - a_))[:, None]
                img[j, i] = l * (1 - k) + r_ * k
    for j in np.flatnonzero(gap.any(1)):             # corners nobody saw: the nearest color in the row
        have = np.flatnonzero(~gap[j])
        if len(have):
            miss = np.flatnonzero(gap[j])
            img[j, miss] = img[j, have[np.clip(np.searchsorted(have, miss), 0, len(have) - 1)]]
    row = np.isnan(img[..., 0]).any(1)
    if row.any() and not row.all():                  # whole rows nobody saw
        whole = np.flatnonzero(~row)
        img[row] = img[whole[np.abs(whole[None] - np.flatnonzero(row)[:, None]).argmin(1)]]
    img = np.nan_to_num(img)
    look = keep_look(V, o)
    seen = F.undevelop(img / 255, **look)
    light = seen
    for _ in range(4):
        light = np.maximum(seen - o.get("glare", 1.0) * glow(light * o["exposure"]) / o["exposure"], seen * .25)
    F.write_png16(os.path.join(V.folder, "plate.png"), light / F.PLATE_SCALE)
    F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-", os.path.join(V.folder, "plate_view.png"), data=img.round().astype(np.uint8).tobytes())
    mid = (lo + hi) / 2 - c
    tan = np.array([W, H]) / 2 / f
    p = {"image": "plate.png", "frame": int(a), "p": V.P[r].tolist(), "q": F.quat(V.R[r]).tolist(), "tan": tan.tolist(), "center": [mid[0] / f / tan[0], -mid[1] / f / tan[1]]}
    json.dump(p, open(os.path.join(V.folder, "plate.json"), "w"))
    return {"plate": os.path.join(V.folder, "plate.png"), "view": os.path.join(V.folder, "plate_view.png"), "pixels": [int(W), int(H)], "frames": [a, b],
            "from_chosen_frames_percent": round(direct * 100), "never_seen_percent": round(float(gap.mean()) * 100, 1),
            "burnt_out_percent": round(float((img.max(-1) > 250).mean()) * 100, 1)}


# ---- Light.
# Color of the upper dome that lights level ground as the standard overcast sky does (7/9 pi of the light straight overhead), with a third of it at the horizon.
OVERCAST = (7 / 9 / 2 - .0265 / 3) / .4735


def dome(seen, high, sunny):
    """The whole sky from what is in view: colors `seen` at heights `high` (sines). Horizon, zenith, how the zenith is known, notes."""
    t = np.clip(high / .42, 0, 1)
    t = t * t * (3 - 2 * t)
    if not sunny and np.percentile(t, 95) < .5:
        # An overcast sky is three times as bright overhead as at the horizon and rises evenly with the sine of the height (the CIE's standard overcast sky).
        top = np.median(seen * 3 / (1 + 2 * np.clip(high, 0, 1))[:, None], axis=0)
        return top / 3, top * OVERCAST, "worked out from the low sky in view, as on any overcast day", ["only the low sky is in view: overhead is taken from the standard overcast sky. If the day was clear, set `zenith` by hand"]
    if np.ptp(t) > .15:
        # Fitted as ratios, so that no color can come out below nothing, and never far beyond what was seen.
        fit, *_ = np.linalg.lstsq(np.stack([1 - t, t], -1), np.log(np.maximum(seen, 1e-3)), rcond=None)
        horizon, zenith = np.clip(np.exp(fit), .6 * np.percentile(seen, 5, axis=0), 1.6 * np.percentile(seen, 95, axis=0))
        return horizon, zenith, "seen", []
    flat = np.median(seen, axis=0)
    return flat, flat, "guessed the same as the part in view", ["the clip shows only a narrow band of sky; overhead is a guess"]


def light(o):
    V = Footage(os.path.join(o["dir"], "camera.json"))
    hints = load(o["hints"])
    known_keys(hints, "frame sky shadow lit shade patches ground".split(), "light hints")
    frame = hints.get("frame", V.ref)
    k = V._k(frame)
    img = V.picture(frame)
    w, h = V.clip_size
    notes = []
    # Sky: marked, or whatever is smooth, above the horizon and reaches down from the top edge.
    if "sky" in hints:
        at = np.array(hints["sky"], float)
    else:
        step = max(2, max(w, h) // 200)
        small = np.stack([img[j:j + step, ::step].mean(0) for j in range(0, h - step, step)])
        yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]] * step + step / 2
        up = (rays(np.stack([xx, yy], -1), V.focal[k], V.center) @ V.R[k].T)[..., 2] > .005
        jump = np.abs(np.diff(small, axis=0, prepend=small[:1])).max(-1) + np.abs(np.diff(small, axis=1, prepend=small[:, :1])).max(-1)
        free = np.logical_and.accumulate(up & (jump < .05) & (small.max(-1) > .3), axis=0)
        at = np.stack([xx[free], yy[free]], -1)
        if len(at) < 20:
            stop('no sky found by itself: mark some in the light hints, {"sky": [[x, y], ...]}')
        notes.append(f"sky found on {free.mean() * 100:.0f} percent of the picture")
        at = at[:: max(1, len(at) // 400)]
    small = np.array([np.median(img[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4].reshape(-1, 3), axis=0) for x, y in at])
    # The lens glow around a big bright sky adds about this share of it.
    look = keep_look(V, o)
    seen = F.undevelop(small, **look)
    seen = np.maximum(seen - .23 * seen ** 3 / (seen ** 2 + 2.25), .25 * seen)
    high = unit(rays(at, V.focal[k], V.center) @ V.R[k].T)[:, 2]
    burnt = float((small.max(-1) > .975).mean())
    if burnt > .3:
        notes.append(f"{burnt * 100:.0f} percent of the sky is burnt out: it is at least this bright, maybe much more")
    horizon, zenith, known, note = dome(seen, high, "shadow" in hints)
    notes += note
    found = {"horizon": horizon.tolist(), "zenith": zenith.tolist(), "ground": hints.get("ground", .3)}
    # Known colors settle how strong the whole sky is, burnt out or not.
    patches = hints.get("patches", [])
    if patches:
        ratio = [F.undevelop(np.median(img[int(p["at"][1]) - 3:int(p["at"][1]) + 4, int(p["at"][0]) - 3:int(p["at"][0]) + 4].reshape(-1, 3), axis=0), **look)
                 / (F.sky_light(found, p.get("normal", [0, -1, 0])) * np.array(p["color"])) for p in patches]
        gain = np.exp(np.mean(np.log(np.maximum(ratio, 1e-3)), axis=0))
        found["horizon"], found["zenith"] = (horizon * gain).tolist(), (zenith * gain).tolist()
        notes.append(f"scaled by {np.round(gain, 2).tolist()} to fit the known colors" + (f", which disagree by {np.std(np.log(np.maximum(ratio, 1e-3)), axis=0).max() * 100:.0f} percent" if len(ratio) > 1 else ""))
    sun = None
    if "shadow" in hints:
        s = hints["shadow"]
        foot, tip = V.on_ground(*s["foot"], frame=frame), V.on_ground(*s["tip"], frame=frame)
        toward = foot + [0, 0, V.reach(foot, s["top"][1], frame)] - tip
        sun = {"toward": unit(toward).tolist(), "color": [1., .96, .9], "strength": 0., "width_deg": .6}
        if "lit" in hints and "shade" in hints:
            n = hints["lit"].get("normal", [0, 0, 1])
            a, b = (V.seen(*hints[x]["at"], frame=frame) for x in ("lit", "shade"))
            sky = F.sky_light(found, n)
            extra = sky * np.maximum(a / np.maximum(b, 1e-4) - 1, 0) * np.pi / max(float(unit(np.array(n, float)) @ unit(toward)), .05)
            sun["strength"] = float(extra.max())
            sun["color"] = (extra / max(extra.max(), 1e-6)).tolist()
        else:
            sun["strength"] = float(np.mean(found["horizon"]) * np.pi * 1.5)
            notes.append("how strong the sun is, is a guess: give `lit` and `shade`, the same surface in and out of the shadow")
    else:
        notes.append("no `shadow` given, so no sun: right for an overcast day")
    found |= {"format": "stoked.light/1", "sun": sun, "exposure": o["exposure"], "overhead": known, "notes": notes}
    json.dump(found, open(os.path.join(V.folder, "light.json"), "w"), indent=1)
    return {**found, "wrote": os.path.join(V.folder, "light.json")}


# ---- Check.
def check(o):
    """Edges come from the tool: per frame, straight pieces of visible edges as x1, y1, x2, y2, object, in clip pixels."""
    seen = json.load(open(o["edges"]))
    w, h = (int(v) for v in seen["size"])
    reach = max(4, int(round(o["reach"] * max(w, h) / 1280)))

    class Clip:
        clip_size, folder, frames = (w, h), os.path.dirname(os.path.abspath(o["clip"])), [1, 10 ** 9]

    def measure(smooth, a, b, length, across):
        """How far each edge is from the nearest clear one in the picture that runs along it."""
        miss = np.full(len(a), np.nan)
        for i in np.flatnonzero(length >= 16 * max(w, h) / 1280):
            along = np.linspace(.04, .96, int(min(200, length[i] / 1.5)))[:, None]
            p = a[i] + (b - a)[i] * along
            grid = p[:, None] + across[i] * offsets[None, :, None]
            v = [sample(smooth, *(np.moveaxis(grid + across[i] * s, -1, 0) - .5)) for s in (1, -1)]
            step = v[0] - v[1]
            ok = np.isfinite(step[..., 0]).all(1)
            if ok.sum() < 8:
                continue
            # Averaging along the whole edge leaves only what runs along it.
            profile = np.linalg.norm(step[ok].mean(0), axis=-1)
            peak = int(np.argmax(profile * np.exp(-.5 * (offsets / reach) ** 2)))
            if profile[peak] > 4 and profile[peak] > 2.2 * np.median(profile) and 0 < peak < len(offsets) - 1:
                l, m, r = profile[peak - 1:peak + 2]
                miss[i] = offsets[peak] + np.clip(.25 * (l - r) / (l - 2 * m + r - 1e-9), -.25, .25)
        return miss

    def middle(miss, weight, part):
        ok = np.isfinite(miss)
        order = np.argsort(np.abs(miss[ok]))
        share = np.cumsum(weight[ok][order]) / weight[ok].sum()
        return float(np.abs(miss[ok])[order][min(np.searchsorted(share, part), ok.sum() - 1)])

    def whole_shift(smooth, a, b, length, across):
        """The one move of the whole set, up to 80 px, that puts most edge under it."""
        gy, gx = np.gradient(box(smooth, 2).mean(-1))
        rng = np.random.default_rng(2)
        pick = rng.choice(len(a), 3000, p=length / length.sum())
        p, n = a[pick] + (b - a)[pick] * rng.random((3000, 1)), across[pick]
        far = int(80 * max(w, h) / 1280)

        def score(dx, dy):
            x, y = (p[:, 0] + dx).astype(int), (p[:, 1] + dy).astype(int)
            ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            return float(np.minimum(np.abs(gx[y[ok], x[ok]] * n[ok, 0] + gy[y[ok], x[ok]] * n[ok, 1]), 12).sum() / len(p))
        moves = [(score(x, y), x, y) for x in range(-far, far + 1, 3) for y in range(-far, far + 1, 3)]
        _, x0, y0 = max(moves)
        top, x0, y0 = max((score(x, y), x, y) for x in range(x0 - 2, x0 + 3) for y in range(y0 - 2, y0 + 3))
        return [x0, y0], top / max(score(0, 0), 1e-9)
    names, wanted = seen["objects"], [f["frame"] for f in seen["frames"]]
    least = 16 * max(w, h) / 1280
    if not any(np.hypot(e[2] - e[0], e[3] - e[1]) >= least for f in seen["frames"] for e in f["edges"]):
        stop("nothing compared: in none of these frames does the set show an edge long enough to look for in the footage. "
             "Dressed shapes count by their outline, unless they are cards, backdrops or marked `stoked_ignore`.")
    pictures = frames_of(Clip, wanted) if os.path.basename(o["clip"]) == "clip.mp4" else stop("expected clip.mp4")
    report, sheet, drawn, found = [], [], set(), set()
    offsets = np.arange(-reach, reach + .25, .5)
    for f in seen["frames"]:
        img = pictures[f["frame"]].astype(np.float32)
        smooth = box(img, 1)
        lines = np.array(f["edges"], float).reshape(-1, 5)
        a, b = lines[:, :2], lines[:, 2:4]
        length = np.linalg.norm(b - a, axis=1)
        across = np.stack([-(b - a)[:, 1], (b - a)[:, 0]], -1) / np.maximum(length, 1e-9)[:, None]
        miss = measure(smooth, a, b, length, across)
        sure = np.isfinite(miss)
        drawn |= set(lines[length >= least, 4].astype(int))
        found |= set(lines[sure, 4].astype(int))
        entry = {"frame": f["frame"], "edges": int((length >= 16 * max(w, h) / 1280).sum()), "matched": int(sure.sum())}
        if sure.sum() >= 3:
            entry |= {"median_px": round(middle(miss, length, .5), 2), "p90_px": round(middle(miss, length, .9), 2)}
            # The same edges put down in wrong places: what a set that does not fit would score.
            few = np.sort(np.random.default_rng(1).permutation(len(a))[:600])
            move = np.array([31, 23]) * max(w, h) / 1280
            wrong = [middle(m, length[few], .5) for k in (1, -1) if np.isfinite(m := measure(smooth, a[few] + move * k, b[few] + move * k, length[few], across[few])).sum() >= 3]
            entry["by_chance_px"] = round(float(np.mean(wrong)), 2) if wrong else reach / 2     # none matched: any distance is as likely
            shift, gain = whole_shift(smooth, a, b, length, across)
            if gain > 1.12 and np.hypot(*shift) > 3 * max(w, h) / 1280:
                entry["whole_set_off_by_px"] = [-shift[0], -shift[1]]
            by = {}
            for k in np.unique(lines[sure, 4].astype(int)):
                mine = lines[sure, 4] == k
                by[names[k]] = round(float(np.median(np.abs(miss[sure][mine]))), 1)
            entry["worst"] = dict(sorted(by.items(), key=lambda x: -x[1])[:4])
        report.append(entry)
        view = img.copy()
        colors = np.where(~sure, 0, np.where(np.abs(miss) < 2, 1, np.where(np.abs(miss) < 5, 2, 3)))
        dots = (length * 1.5).astype(int) + 2
        which = np.repeat(np.arange(len(a)), dots)
        share = (np.arange(dots.sum()) - np.repeat(np.cumsum(dots) - dots, dots)) / (dots[which] - 1)
        x, y = np.floor(a[which] + (b - a)[which] * share[:, None]).astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        for k, color in enumerate([(150, 150, 150), (60, 255, 90), (255, 220, 0), (255, 50, 40)]):
            m = ok & (colors[which] == k)
            view[y[m], x[m]] = color
        sheet.append(view.clip(0, 255).astype(np.uint8))
    x0, y0, cw, ch = (int(round(v)) for v in seen["crop"])
    x0, y0 = max(0, x0), max(0, y0)
    sheet = [s[y0:y0 + ch, x0:x0 + cw] for s in sheet]
    columns = min(len(sheet), 3)
    while len(sheet) % columns:
        sheet.append(np.zeros_like(sheet[0]))
    whole = np.concatenate([np.concatenate(sheet[i:i + columns], 1) for i in range(0, len(sheet), columns)])
    F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{whole.shape[1]}x{whole.shape[0]}", "-i", "-", o["picture"], data=whole.tobytes())
    known = [r["median_px"] for r in report if "median_px" in r]
    chance = [r["by_chance_px"] for r in report if r.get("by_chance_px")]
    fits = bool(known and chance and np.median(known) < .6 * np.median(chance) and not any("whole_set_off_by_px" in r for r in report))
    return {"median_px": round(float(np.median(known)), 2) if known else None, "by_chance_px": round(float(np.median(chance)), 2) if chance else None, "fits": fits, **({} if known else {"why": "nothing compared: the footage shows no clear edge near any of the set's"}),
            **({"not_compared": [names[k] for k in sorted(drawn - found)]} if drawn - found else {}), "frames": report, "picture": o["picture"],
            "colors": "green within 2 px, yellow within 5, red beyond, gray where the footage shows no edge to compare", "looked_within_px": reach}


if __name__ == "__main__":
    print(json.dumps({"camera": camera, "plate": plate, "light": light, "check": check}[sys.argv[1]](options(sys.argv[2]))))
