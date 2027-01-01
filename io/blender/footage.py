"""Build a Blender set on top of real footage: place things by where they are in the picture.

`stoked match camera` writes this file and `camera.json` beside each other. In a set script:

    import sys; sys.path.insert(0, "FOLDER")
    from footage import Footage
    F = Footage("FOLDER/camera.json", crop=[720, 720, 0, 270])     # crop is optional: width, height, left, top
    F.start(1080)                                                 # frames, fps, picture size and the matched camera
    foot = F.on_ground(412, 846)                                  # where the ground is seen at that pixel
    top = F.above(412, 846, 610)                                  # meters: how high a thing standing there reaches row 610
    corner = F.at(300, 500, 80)                                   # the point 80 m deep at that pixel
    edge = F.meet((1, 865, 209), (240, 687, 312))                 # a point marked in two frames, if the camera travels
    F.backdrop(400)                                               # the footage itself, 400 m away, behind everything
    F.relief()                                                    # instead, if the camera travels: as deep as the solve says
    F.card("Trees", [(0, 700), (300, 690), (300, 860), (0, 860)], foot)   # an upright cutout of the footage
    wall = F.color(520, 640, normal=(0, -1, 0))                   # base color that will look like that pixel
    F.light()                                                     # sky and sun from light.json

Pixels always count from the top left of the uncropped clip, in frame `frame` (default: the reference frame).
Meters, Z up. Real geometry is needed for whatever breaks, burns, casts or catches light; the rest can be footage.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ---- The renderer's display curve and its inverse. Keep in step with render/src/lib.rs, `develop`.
LEAK = 0.16


def curve(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def uncurve(y):
    """Light that the curve shows as `y`; the brightest few levels are held at what still differs from white."""
    y = np.clip(y, 0, 0.985)
    a, b, c = 2.51 - 2.43 * y, 0.03 - 0.59 * y, -0.14 * y
    return (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)


def to_linear(s):
    s = np.asarray(s, float)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def look_of(shot):
    """What `develop` and `undevelop` need from the `look` of a shot: exposure, video, white, black. Takes a shot's file, or the look itself."""
    look = (json.load(open(shot)).get("look", {}) if isinstance(shot, (str, os.PathLike)) else shot) or {}
    if isinstance(look.get("exposure", 1.0), list):
        print("NOTE exposure is keyed; the first value is used for the footage")
        look = {**look, "exposure": look["exposure"][0][1]}
    return {k: look[k] for k in ("exposure", "video", "white", "black") if k in look}


def burnt(v):
    """How far light, after exposure, is burnt out: `white` of the look shows by this much."""
    m = v.mean(-1, keepdims=True)
    return (m / (m + 1)) ** 3


def develop(light, exposure=1.0, video=False, white=(1, 1, 1), black=(0, 0, 0)):
    """Screen color, 0 to 1, of scene light, without the glow around bright things. The rest as in the shot's look."""
    v = np.asarray(light, float) * exposure
    white, black = to_linear(white), to_linear(black)
    if video:
        s = np.where(v <= .8, v, 1 - .2 * np.exp(-(v - .8) / .2)) * white
    else:
        m = v.mean(-1, keepdims=True)
        s = curve(v + LEAK * (m - v))
        m = s.mean(-1, keepdims=True)
        s = np.clip(m + (s - m) / (1 - LEAK), 0, 1) * (1 + burnt(v) * (white - 1))
    return to_srgb(black + (1 - black) * s)


def undevelop(screen, exposure=1.0, video=False, white=(1, 1, 1), black=(0, 0, 0)):
    """Scene light that is shown as this screen color."""
    white, black = to_linear(white), to_linear(black)
    want = np.clip((to_linear(screen) - black) / (1 - black), 0, 1)
    if video:   # the brightest few levels are held at what still differs from white
        want = np.minimum(want / white, 1)
        return np.where(want <= .8, want, .8 - .2 * np.log(np.maximum(1 - (want - .8) / .2, .02))) / exposure

    def back(want):
        s = want.mean(-1, keepdims=True) * LEAK + want * (1 - LEAK)
        y = uncurve(s)
        m = y.mean(-1, keepdims=True)
        return np.maximum((y - LEAK * m) / (1 - LEAK), 0)
    v = back(want)
    if np.any(white != 1):   # how much of `white` shows depends on the light looked for, so by steps
        for _ in range(60):
            v = .5 * v + .5 * np.minimum(back(np.minimum(want / (1 + burnt(v) * (white - 1)), .97)), 6)
    return v / exposure


def relight(screen, shade, sun, look={}, over=(.5, .8), smooth=3, most=1.6):
    """Light for a plate of one pale stuff, such as snow or sand, partly burnt out. A burnt-out pixel does not say how bright each color was, and
    a wrong guess shows as colored holes once a shadow of ours falls there. So every pixel gets the light this stuff would send: `shade` (its light under
    the sky alone) plus some of `sun` (what full sun adds), chosen by how bright it looks. Only where the screen's middle color is above `over[0]`,
    fully from `over[1]`. `smooth`: pixels to average over first, against the blocks of old tape. `most`: no more than this
    much of `sun`; lower if our shadow on the plate comes out too bright."""
    screen, shade, sun = (np.asarray(v, float) for v in (screen, shade, sun))
    k = np.concatenate([[0], np.geomspace(.004, 1, 120)])
    c = 1 if np.ndim(sun) else 0
    seen = develop(shade + k[:, None] * sun, **look)[:, c]
    g = screen[..., c]
    if smooth:
        g = .5 * g + .5 * sum(np.roll(g, (a, b), (0, 1)) for a in range(-smooth, smooth + 1) for b in range(-smooth, smooth + 1)) / (2 * smooth + 1) ** 2
    much = np.interp(g, np.maximum.accumulate(seen), k)
    # Near white one level on screen is twice the light. Evened out, or the shadow would show it.
    much = np.minimum(1.3 * np.sqrt(much), most)
    w = np.clip((screen[..., c:c + 1] - over[0]) / (over[1] - over[0]), 0, 1)
    old = undevelop(screen, **look)
    return old + (shade + much[..., None] * sun - old) * w * w * (3 - 2 * w)


def around(v, known, least=.05):
    """Colors carried from the pixels that are `known` to all others: each takes the mean of the nearest known ones."""
    v, w = v * known[..., None], known.astype(float)
    pyramid = []
    while True:         # shrink until every part of the picture has something known in it
        pyramid.append((v, w))
        if min(w.shape) < 3 or w.min() > least:
            break
        a, b = (np.pad(x, [(0, x.shape[0] % 2), (0, x.shape[1] % 2)] + [(0, 0)] * (x.ndim - 2)) for x in (v, w))
        v, w = (sum(x[i::2, j::2] for i in (0, 1) for j in (0, 1)) / 4 for x in (a, b))
    out = np.where((w > least)[..., None], v / np.maximum(w, 1e-9)[..., None], v.sum((0, 1)) / max(w.sum(), 1e-9))
    for v, w in pyramid[-2::-1]:
        h, wide = w.shape
        y, x = ((np.arange(n) + .5) / 2 - .5 for n in (h, wide))
        i, j = (np.clip(np.floor(t).astype(int), 0, n - 1) for t, n in zip((y, x), out.shape))
        i1, j1 = np.minimum(i + 1, out.shape[0] - 1), np.minimum(j + 1, out.shape[1] - 1)
        fy, fx = np.clip(y - i, 0, 1)[:, None, None], np.clip(x - j, 0, 1)[None, :, None]
        up = (out[i][:, j] * (1 - fx) + out[i][:, j1] * fx) * (1 - fy) + (out[i1][:, j] * (1 - fx) + out[i1][:, j1] * fx) * fy
        k = np.clip(w / .5, 0, 1)[..., None]
        out = k * v / np.maximum(w, 1e-9)[..., None] + (1 - k) * up
    return out


def lay(base, patch, where, reach=60):
    """`patch` put into `base` where `where` (0 to 1) says, without a seam. Pictures of one place from different times differ a little in brightness and color,
    and in a plain sky even a step of one hundredth shows as a line. What they differ by along the edge is taken off there and fades out over `reach` pixels
    inside, so that a difference at one end does not color the other. Both as they look on screen."""
    base, patch, where = (np.asarray(a, float) for a in (base, patch, where))
    inside = where > 0
    if inside.all() or not inside.any():
        return base + (patch - base) * where[..., None]
    rim = ((smooth(inside.astype(float), 2) > 1e-3) & ~inside).astype(float)[..., None]
    off, r = None, reach / 2
    while r >= 2:           # the mean difference along the edge nearby: from far around to close by, each where it has enough to go by
        n = smooth(rim, r)
        near = smooth((base - patch) * rim, r) / np.maximum(n, 1e-9)
        k = np.clip(n * r, 0, 1) if off is not None else 1
        off = near * k + (0 if off is None else off) * (1 - k)
        r /= 2
    fade = np.clip(2 * smooth((~inside).astype(float), reach / 2), 0, 1)[..., None]
    return base + (patch + off * fade * fade * (3 - 2 * fade) - base) * where[..., None]


def smooth(a, r):
    """Blurred by `r` pixels (a Gaussian's sigma)."""
    n = max(1, int(3 * r + .5))
    k = np.exp(-.5 * (np.arange(-n, n + 1) / max(r, 1e-6)) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        p = np.pad(a, [(n, n) if i == axis else (0, 0) for i in range(a.ndim)], "edge")
        a = sum(w * np.take(p, np.arange(a.shape[axis]) + i, axis) for i, w in enumerate(k))
    return a


def matte(light, stands, band=2.5, soft=.8, behind=None):
    """From a rough yes-or-no mask to what `Footage.front` wants: the thing's own light, without what shone in from behind, and how much of each pixel it covers.
    `light`: the picture as scene light (`undevelop`). `stands`: True where the thing stands. Only a rim `band` pixels wide on both sides of the mask's
    edge is decided anew (make it as wide as the mask may be off, plus the lens blur): there a pixel is a mixture of the thing's color and the color behind it, both taken from the nearest sure pixels, or
    `behind` if a picture without the thing is at hand. Where the two colors are alike, the mask, `soft` pixels blurred, decides. A camera never gives an edge harder than that."""
    light, stands = np.asarray(light, float), np.asarray(stands, bool)
    n = int(np.ceil(band))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    disk = [(a, b) for a, b in zip(y.ravel(), x.ravel()) if a * a + b * b <= band * band + 1e-6]
    pad = np.pad(stands, n, "edge")
    h, w = stands.shape
    moved = [pad[n + a:n + a + h, n + b:n + b + w] for a, b in disk]
    front, back = np.logical_and.reduce(moved), ~np.logical_or.reduce(moved)
    own = around(light, front) if front.any() else light
    rear = np.asarray(behind, float) if behind is not None else around(light, back) if back.any() else light
    # Compared as the eye does: in light, a burnt-out window would outweigh everything.
    see = lambda v: np.sqrt(np.maximum(v, 0))
    d = see(own) - see(rear)
    far = (d * d).sum(-1)
    # In light, along the line from one color to the other, each channel by how well it tells them apart.
    line = own - rear
    share = ((light - rear) * line).sum(-1) / np.maximum((line * line).sum(-1), 1e-9)
    trust = far / (far + .01)
    drawn = smooth(stands.astype(float), soft)
    cover = trust * np.clip(share, 0, 1) + (1 - trust) * drawn
    # What the picture says may move the edge, but not make islands out in the open.
    cover = np.clip(cover, drawn - .75, drawn + .75)
    cover = np.where(front, 1, np.where(back, 0, np.clip(cover, 0, 1)))
    return np.where(front[..., None], light, own), cover


# ---- Camera mathematics.
def rays(xy, f, c):
    """Directions in the camera's frame through pixels, one unit deep."""
    xy = np.asarray(xy, float)
    return np.stack([(xy[..., 0] - c[0]) / f, -(xy[..., 1] - c[1]) / f, -np.ones(xy.shape[:-1])], -1)


def pixels(p, f, c):
    """Pixels of points given in the camera's frame; NaN behind it."""
    p = np.asarray(p, float)
    z = np.where(p[..., 2] < -1e-9, -p[..., 2], np.nan)
    return np.stack([c[0] + f * p[..., 0] / z, c[1] - f * p[..., 1] / z], -1)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def quat(R):
    """x, y, z, w."""
    m = np.asarray(R)
    t = np.trace(m)
    k = np.argmax([m[0, 0], m[1, 1], m[2, 2], t])
    if k == 3:
        q = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1 + t])
    else:
        i, j, l = k, (k + 1) % 3, (k + 2) % 3
        q = np.zeros(4)
        q[i], q[j], q[l], q[3] = 1 + 2 * m[i, i] - t, m[j, i] + m[i, j], m[l, i] + m[i, l], m[l, j] - m[j, l]
    return q / np.linalg.norm(q)


def matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---- Pictures.
def ffmpeg(*args, data=None):
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin" if data is None else "-y", *args], input=data, capture_output=True)
    if r.returncode:
        said = r.stderr.decode(errors="replace")[-400:]
        if "Unrecognized option" in said or "Option not found" in said:
            first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("Copyright")[0].strip()
            raise SystemExit(f"ffmpeg: matching needs ffmpeg 5.1 or newer (for -fps_mode); the one found first is {shutil.which('ffmpeg')}, {first}. It said: {said}")
        raise SystemExit("ffmpeg: " + said)
    return r.stdout


def read_png16(path):
    """Our own 16-bit pictures only, RGB or RGBA: what write_png16 writes."""
    raw = open(path, "rb").read()
    at, data = 8, b""
    while at < len(raw):
        n, kind = struct.unpack(">I4s", raw[at:at + 8])
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", raw[at + 8:at + 18])
        elif kind == b"IDAT":
            data += raw[at + 8:at + 8 + n]
        at += 12 + n
    if depth != 16 or color not in (2, 6):
        raise SystemExit(f"{path}: expected 16-bit RGB or RGBA")
    n = 4 if color == 6 else 3
    rows = np.frombuffer(zlib.decompress(data), np.uint8).reshape(h, 1 + w * 2 * n)
    return rows[:, 1:].copy().view(">u2").reshape(h, w, n).astype(np.float32) / 65535


def write_png16(path, a):
    """RGB, or RGBA with a fourth channel."""
    h, w, n = a.shape
    body = (np.clip(a, 0, 1) * 65535 + 0.5).astype(">u2").tobytes()
    rows = b"".join(b"\0" + body[y * w * 2 * n:(y + 1) * w * 2 * n] for y in range(h))
    # Packed in parts side by side, which follow one another as one stream; this is what takes the time.
    size = len(rows) // (os.cpu_count() or 1) + 1
    parts = [rows[i:i + size] for i in range(0, len(rows), size)]

    def pack(i):
        z = zlib.compressobj(1, wbits=-15)
        return z.compress(parts[i]) + z.flush(zlib.Z_FINISH if i == len(parts) - 1 else zlib.Z_FULL_FLUSH)
    with ThreadPoolExecutor() as pool:
        packed = b"\x78\x01" + b"".join(pool.map(pack, range(len(parts)))) + struct.pack(">I", zlib.adler32(rows))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6 if n == 4 else 2, 0, 0, 0)) + part(b"IDAT", packed) + part(b"IEND", b""))


PLATE_SCALE = 8.0     # a plate stores light / 8, so that bright skies fit


def sky_light(light, normal):
    """Light falling on a matte surface from our sky and sun, per color, times 1/pi: what a white one would show."""
    n = unit(np.asarray(normal, float))
    k = 4000
    i = np.arange(k) + .5
    z = 1 - 2 * i / k
    a = np.pi * (1 + 5 ** .5) * i
    d = np.stack([np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z], -1)
    t = np.clip(z / 0.42, 0, 1)
    t = (t * t * (3 - 2 * t))[:, None]
    low, high = np.array(light["horizon"]), np.array(light["zenith"])
    sky = (low * (1 - t) + high * t) * np.where(z > 0, 1, light.get("ground", 0.3))[:, None]
    sum_ = (sky * np.maximum(d @ n, 0)[:, None]).sum(0) * 4 * np.pi / k / np.pi
    sun = light.get("sun")
    if sun:
        sum_ = sum_ + np.array(sun["color"]) * sun["strength"] * max(0, float(n @ unit(np.array(sun["toward"], float)))) / np.pi
    return sum_


def name_from_set(path, _=None):
    """While Blender saves the set: footage in its folder is named from there, so that the folder can move."""
    import bpy
    home = os.path.dirname(os.path.abspath(path))
    near = lambda p: p if (q := os.path.relpath(p, home)).startswith("..") else q
    for S in bpy.data.scenes:
        if "stoked_plate" in S and os.path.isabs((p := json.loads(S["stoked_plate"]))["image"]):
            S["stoked_plate"] = json.dumps({**p, "image": near(p["image"])})
        if "stoked_front" in S and os.path.isabs(S["stoked_front"]):
            S["stoked_front"] = near(S["stoked_front"])


class Footage:
    def __init__(self, path, crop=None, look=None):
        """`look`: the shot's file, for its exposure, video, white and black. Default: what `match plate` or `match light` was given last."""
        self.folder = os.path.dirname(os.path.abspath(path))
        kept = os.path.join(self.folder, "look.json")
        self.look = look_of(look if look is not None else json.load(open(kept)) if os.path.exists(kept) else {})
        self.info = c = json.load(open(path))
        if c.get("format") != "stoked.camera/1":
            raise SystemExit(f"{path}: expected stoked.camera/1")
        self.clip_size, self.fps, self.frames = c["size"], c["fps"], c["frames"]
        self.crop = list(crop) if crop else [*c["size"], 0, 0]
        w, h, x, y = self.crop
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > c["size"][0] or y + h > c["size"][1]:
            raise SystemExit(f"crop {self.crop} does not fit in the clip, {c['size']}")
        self.center = np.array(c["size"]) / 2
        self.R = np.array([matrix(p["q"]) for p in c["poses"]])
        self.P = np.array([p["p"] for p in c["poses"]], float)
        self.focal = np.array(c["focal_px"], float) * np.ones(len(self.P))
        self.ref = c["reference_frame"]
        self.points = np.array(c.get("points", []), float).reshape(-1, 3)
        lit = os.path.join(self.folder, "light.json")
        self.lit = json.load(open(lit)) if os.path.exists(lit) else None
        trust = c["trust"]
        if trust["level"] != "good":
            print(f"CAMERA {trust['level'].upper()}: " + "; ".join(trust["reasons"]))

    def _k(self, frame):
        f = self.ref if frame is None else frame
        if not self.frames[0] <= f <= self.frames[1]:
            raise SystemExit(f"frame {f} is outside the clip, {self.frames}")
        return f - self.frames[0]

    # ---- From picture to world.
    def ray(self, px, py, frame=None):
        """Eye and direction through a pixel; the direction is one meter deep."""
        k = self._k(frame)
        return self.P[k].copy(), self.R[k] @ rays((px, py), self.focal[k], self.center)

    def at(self, px, py, depth, frame=None):
        """The point `depth` meters deep (along the camera's axis) at a pixel."""
        p, d = self.ray(px, py, frame)
        return p + d * depth

    def on_plane(self, px, py, point, normal, frame=None):
        p, d = self.ray(px, py, frame)
        n = np.asarray(normal, float)
        t = float((np.asarray(point, float) - p) @ n) / float(d @ n)
        if not 0 < t < 1e6:
            raise SystemExit(f"pixel ({px}, {py}) does not look at that plane")
        return p + d * t

    def on_ground(self, px, py, z=0.0, frame=None):
        """Where level ground at height z is seen at a pixel, which must be below the horizon."""
        return self.on_plane(px, py, (0, 0, z), (0, 0, 1), frame)

    def above(self, px, py, row, z=0.0, frame=None):
        """Meters from the ground seen at (px, py) straight up to where the thing standing there reaches `row`."""
        foot = self.on_ground(px, py, z, frame)
        return self.reach(foot, row, frame)

    def reach(self, foot, row, frame=None):
        """How far above the world point `foot` the picture row `row` lies."""
        k = self._k(frame)
        a, u = self.R[k].T @ (np.asarray(foot, float) - self.P[k]), self.R[k].T @ np.array([0, 0, 1.0])
        s = (self.center[1] - row) / self.focal[k]       # wanted: y = s * depth
        return float((s * -a[2] - a[1]) / (u[1] + s * u[2]))

    def depth(self, point, frame=None):
        k = self._k(frame)
        return float(-(self.R[k].T @ (np.asarray(point, float) - self.P[k]))[2])

    def pixel(self, point, frame=None):
        """Where a world point is seen; NaN if behind the camera."""
        k = self._k(frame)
        return pixels(self.R[k].T @ (np.asarray(point, float) - self.P[k]), self.focal[k], self.center)

    def near(self, px, py, within=60, frame=None):
        """Median depth of the solved points seen around a pixel, or None. Only a moving camera has them."""
        if not len(self.points):
            return None
        k = self._k(frame)
        cam = (self.points - self.P[k]) @ self.R[k]
        q = pixels(cam, self.focal[k], self.center)
        with np.errstate(invalid="ignore"):
            hit = np.hypot(*(q - (px, py)).T) < within
        return float(np.median(-cam[hit, 2])) if hit.sum() >= 3 else None

    def meet(self, *sightings):
        """The world point seen at several (frame, x, y). The surest way to a distance when the camera travels."""
        A, b, eyes = np.zeros((3, 3)), np.zeros(3), []
        for frame, x, y in sightings:
            p, d = self.ray(x, y, frame)
            d = unit(d)
            m = np.eye(3) - np.outer(d, d)
            A, b = A + m, b + m @ p
            eyes.append(d)
        wide = max(math.degrees(math.acos(min(1, float(u @ v)))) for u in eyes for v in eyes)
        if wide < 0.3:
            raise SystemExit(f"meet: the views differ by only {wide:.2f} degrees; use frames further apart, or a camera that travels")
        p = np.linalg.solve(A, b)
        off = max(float(np.hypot(*(self.pixel(p, f) - (x, y)))) for f, x, y in sightings)
        if not off < 4:
            print(f"NOTE meet {sightings}: the views miss each other by {off:.1f} px; is it the same point in each?")
        return p

    # ---- Color.
    def picture(self, frame=None):
        """One frame of the clip as screen colors, 0 to 1, height x width x 3."""
        k = self._k(frame)
        w, h = self.clip_size
        raw = ffmpeg("-i", os.path.join(self.folder, "clip.mp4"), "-vf", f"select=eq(n\\,{k})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3) / 255.0

    def seen(self, px, py, size=6, frame=None):
        """Scene light at a pixel: the median of a small square, taken back through the display curve."""
        k = self._k(frame)
        if getattr(self, "_shown", (None,))[0] != k:
            self._shown = k, self.picture(frame)
        x, y, r = int(px), int(py), max(1, size // 2)
        part = self._shown[1][max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        return undevelop(np.median(part.reshape(-1, 3), axis=0), **self.look)

    def color(self, px, py, normal=(0, -1, 0), size=6, frame=None):
        """Base color for a matte surface facing `normal` that should look like this pixel. Needs light.json."""
        if self.lit is None:
            raise SystemExit("run `stoked match light` first: a color means nothing without its light")
        c = self.seen(px, py, size, frame) / np.maximum(sky_light(self.lit, normal), 1e-6)
        if c.max() > 0.95:
            print(f"NOTE ({px}, {py}) is brighter than white paint in this light; is it a lamp, a reflection or facing elsewhere?")
        return tuple(float(x) for x in np.clip(c, 0, 0.95))

    # ---- Blender.
    def start(self, size=1080):
        """Set frames, speed and picture size of the open scene and add the matched camera. `size` is the longer side."""
        import bpy
        from mathutils import Matrix
        S = bpy.context.scene
        if not any(f.__name__ == "name_from_set" for f in bpy.app.handlers.save_pre):
            bpy.app.handlers.save_pre.append(name_from_set)
        w, h, x, y = self.crop
        S.frame_start, S.frame_end = self.frames
        S.render.fps, S.render.fps_base = math.ceil(self.fps - 1e-6), math.ceil(self.fps - 1e-6) / self.fps
        k = size / max(w, h)
        S.render.resolution_x, S.render.resolution_y = (int(round(v * k / 2)) * 2 for v in (w, h))
        cam = bpy.data.objects.new("Matched", bpy.data.cameras.new("Matched"))
        S.collection.objects.link(cam)
        S.camera = cam
        d = cam.data
        d.sensor_fit, d.sensor_width, d.clip_end = "HORIZONTAL", 36, 1e5
        # A crop off the middle is a lens shift, not a turn: turning would bend upright lines.
        d.shift_x = (x + w / 2 - self.center[0]) / w
        d.shift_y = (self.center[1] - y - h / 2) / w
        cam.rotation_mode = "QUATERNION"
        still = np.ptp(self.P, axis=0).max() < 1e-9 and np.abs(self.R - self.R[0]).max() < 1e-9 and np.ptp(self.focal) < 1e-6
        last = None
        for i in range(1 if still else len(self.P)):
            m = Matrix.Translation(self.P[i]) @ Matrix(self.R[i].tolist()).to_4x4()
            q = m.to_quaternion()
            if last and q.dot(last) < 0:
                q.negate()
            last = q
            cam.location, cam.rotation_quaternion, d.lens = m.translation, q, 36 * self.focal[i] / w
            if not still:
                f = self.frames[0] + i
                cam.keyframe_insert("location", frame=f)
                cam.keyframe_insert("rotation_quaternion", frame=f)
                if np.ptp(self.focal) > 1e-6:
                    d.keyframe_insert("lens", frame=f)
        return cam

    def light(self, through_smoke=False):
        """Sky and sun measured by `stoked match light`. With `through_smoke` a cloud also dims the sky for footage dressed
        `shaded`; always wanted on an overcast day, where there is no sun to cast a shadow."""
        import bpy
        from mathutils import Vector
        if self.lit is None:
            raise SystemExit("no light.json here: run `stoked match light`")
        S = bpy.context.scene
        w = bpy.data.worlds.new("Matched sky")
        S.world = w
        if w.node_tree is None:
            w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (*self.lit["horizon"], 1)
        w["stoked_zenith"] = self.lit["zenith"]
        w["stoked_sky_through_smoke"] = through_smoke
        sun = self.lit.get("sun")
        if sun:
            l = bpy.data.lights.new("Matched sun", "SUN")
            l.energy, l.color, l.angle = sun["strength"], sun["color"], math.radians(sun.get("width_deg", 0.6))
            o = bpy.data.objects.new("Matched sun", l)
            o.rotation_euler = Vector(sun["toward"]).to_track_quat("Z", "Y").to_euler()
            S.collection.objects.link(o)

    def film(self, pattern):
        """Use one picture per frame instead of a single plate, each as the matched camera sees that frame: the film
        with only what we add taken out. `pattern` is a path with #### for the frame; pictures as from `write_plate`."""
        self.sequence = os.path.abspath(os.path.join(self.folder, pattern))

    def write_plate(self, path, screen):
        """Save screen colors (0 to 1) as a picture `film` can use."""
        write_png16(path, undevelop(screen, **self.look) / PLATE_SCALE)

    def _film(self, shaded):
        """Material for `film`: the picture where the camera sees it."""
        import bpy
        name = "Footage, shaded" if shaded else "Footage"
        if name in bpy.data.materials:
            return bpy.data.materials[name]
        S = bpy.context.scene
        S["stoked_plate"] = json.dumps({"image": self.sequence, "p": [0, 0, 0], "q": [0, 0, 0, 1], "tan": [1, 1], "center": [0, 0], "own": True})
        m = bpy.data.materials.new(name)
        m["stoked_plate"] = 2 if shaded else 1
        if m.node_tree is None:
            m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        out, glow, image, where = (t.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeEmission", "ShaderNodeTexImage", "ShaderNodeTexCoord"))
        image.image = bpy.data.images.load(self.sequence.replace("####", f"{S.frame_start:04}"))
        image.image.source, image.image.colorspace_settings.name, image.extension = "SEQUENCE", "Non-Color", "EXTEND"
        u = image.image_user
        u.frame_duration, u.frame_start, u.frame_offset, u.use_auto_refresh = S.frame_end - S.frame_start + 1, S.frame_start, S.frame_start - 1, True
        glow.inputs["Strength"].default_value = PLATE_SCALE
        for a, b in ((where.outputs["Window"], image.inputs["Vector"]), (image.outputs["Color"], glow.inputs["Color"]), (glow.outputs[0], out.inputs["Surface"])):
            t.links.new(a, b)
        return m

    def plate(self, shaded=False):
        """The material that shows the footage, unlit, as projected from where it was filmed (`stoked match plate`).
        With `shaded` it also shows the shadows of what we add, and stands in the way of our light."""
        import bpy
        if getattr(self, "sequence", None):
            return self._film(shaded)
        if shaded:
            m = self.plate()
            if "Footage, shaded" not in bpy.data.materials:
                m = m.copy()
                m.name, m["stoked_plate"] = "Footage, shaded", 2
            return bpy.data.materials["Footage, shaded"]
        if "Footage" in bpy.data.materials:
            return bpy.data.materials["Footage"]
        path = os.path.join(self.folder, "plate.json")
        if not os.path.exists(path):
            raise SystemExit("no plate.json here: run `stoked match plate`")
        p = json.load(open(path))
        S = bpy.context.scene
        S["stoked_plate"] = json.dumps({**{k: v for k, v in p.items() if k != "frame"}, "image": os.path.join(self.folder, p["image"])})
        m = bpy.data.materials.new("Footage")
        m["stoked_plate"] = True
        if m.node_tree is None:
            m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        add = t.nodes.new
        where, out, glow, image = add("ShaderNodeNewGeometry"), add("ShaderNodeOutputMaterial"), add("ShaderNodeEmission"), add("ShaderNodeTexImage")
        image.image = bpy.data.images.load(os.path.join(self.folder, p["image"]))
        image.image.colorspace_settings.name = "Non-Color"
        image.extension = "EXTEND"
        R = matrix(p["q"])

        def math_node(op, a, b=None):
            n = add("ShaderNodeMath")
            n.operation = op
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    n.inputs[i].default_value = v
                elif v is not None:
                    t.links.new(v, n.inputs[i])
            return n.outputs[0]
        away = add("ShaderNodeVectorMath")
        away.operation = "SUBTRACT"
        t.links.new(where.outputs["Position"], away.inputs[0])
        away.inputs[1].default_value = p["p"]

        def along(axis):
            n = add("ShaderNodeVectorMath")
            n.operation = "DOT_PRODUCT"
            t.links.new(away.outputs[0], n.inputs[0])
            n.inputs[1].default_value = axis
            return n.outputs["Value"]
        deep = along(-R[:, 2])
        join = add("ShaderNodeCombineXYZ")
        for i, sign in ((0, 1), (1, 1)):
            v = math_node("DIVIDE", along(R[:, i] * sign), deep)
            v = math_node("DIVIDE", v, p["tan"][i])
            v = math_node("SUBTRACT", v, p["center"][i])
            t.links.new(math_node("ADD", math_node("MULTIPLY", v, 0.5), 0.5), join.inputs[i])
        t.links.new(join.outputs[0], image.inputs["Vector"])
        t.links.new(image.outputs["Color"], glow.inputs["Color"])
        glow.inputs["Strength"].default_value = PLATE_SCALE
        if image.image.depth == 64:
            # The plate has alpha: how much the footage covers there, for soft edges of what was cut out (`matte`).
            image.image.alpha_mode = "CHANNEL_PACKED"
            clear, mix = add("ShaderNodeBsdfTransparent"), add("ShaderNodeMixShader")
            for a, b in ((image.outputs["Alpha"], mix.inputs[0]), (clear.outputs[0], mix.inputs[1]), (glow.outputs[0], mix.inputs[2]), (mix.outputs[0], out.inputs["Surface"])):
                t.links.new(a, b)
        else:
            t.links.new(glow.outputs[0], out.inputs["Surface"])
        return m

    def _mesh(self, name, points, faces):
        import bpy
        points = np.asarray(points, float)
        c = points.mean(0)
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in points - c], [], faces)
        me.materials.append(self.plate())
        o = bpy.data.objects.new(name, me)
        o.location = c
        o["stoked_ignore"] = True
        bpy.context.scene.collection.objects.link(o)
        return o

    def backdrop(self, distance, name="Backdrop"):
        """The whole plate on a sheet `distance` meters away, behind everything else. It is a little larger than the picture, or the filter of the
        outermost pixels would see past its edge; there the plate's own rim goes on."""
        p = json.load(open(os.path.join(self.folder, "plate.json"))) if self.plate() else None
        R, o = matrix(p["q"]), np.array(p["p"])
        corner = [o + R @ (np.array([p["tan"][0] * (x + p["center"][0]), p["tan"][1] * (y + p["center"][1]), -1]) * distance) for x, y in ((-1.02, -1.02), (1.02, -1.02), (1.02, 1.02), (-1.02, 1.02))]
        return self._mesh(name, corner, [(0, 1, 2, 3)])

    def distances(self, xy, eye, R, f, center, points=None, far=3000.0):
        """How deep the footage is at pixels of one view, blended from the solved points seen around each."""
        points = self.points if points is None else points
        cam = (points - eye) @ R
        q = pixels(cam, f, center)
        w, h = self.clip_size
        with np.errstate(invalid="ignore"):
            ok = (cam[:, 2] < 0) & (q[:, 0] > -.05 * w) & (q[:, 0] < 1.05 * w) & (q[:, 1] > -.05 * h) & (q[:, 1] < 1.05 * h)
        q, near = q[ok], 1 / -cam[ok, 2]
        if len(q) < 12:
            raise SystemExit("relief needs solved points: only a camera that travels has them; use backdrop and card")
        # A point far nearer or further than all around it is a slip of the solve.
        d = np.linalg.norm(q[:, None] - q[None], axis=-1)
        around = np.median(near[np.argsort(d, axis=1)[:, 1:8]], axis=1)
        fine = np.abs(np.log(near / around)) < .7
        q, near = q[fine], near[fine]
        out = np.zeros(len(xy))
        reach = max(w, h) / 1280
        for a in range(0, len(xy), 2000):
            p = xy[a:a + 2000]
            d = np.linalg.norm(p[:, None] - q[None], axis=-1)
            k = np.argsort(d, axis=1)[:, :8]
            dk = np.take_along_axis(d, k, 1)
            weight = 1 / (dk + 4 * reach) ** 2
            value = (weight * near[k]).sum(1) / weight.sum(1)
            # Nothing solved at this height or above it nearby: open sky.
            up = q[None, :, 1] - p[:, None, 1]
            side = np.abs(q[None, :, 0] - p[:, None, 0]) < 90 * reach
            sky = ~(side & (up < 6 * reach)).any(1) & (p[:, 1] < np.percentile(q[:, 1], 40))
            out[a:a + 2000] = np.where(sky, 1 / far, np.maximum(value, 1 / far))
        return 1 / out

    def relief(self, name="Relief", across=160, far=3000.0):
        """The footage on a mesh as deep as the solved points say, so that it moves rightly as the camera travels."""
        self.plate()
        p = json.load(open(os.path.join(self.folder, "plate.json")))
        R, eye = matrix(p["q"]), np.array(p["p"])
        down = max(2, int(across * p["tan"][1] / p["tan"][0]))
        x, y = np.meshgrid(np.linspace(-1, 1, across + 1), np.linspace(1, -1, down + 1))
        ray = np.stack([p["tan"][0] * (x + p["center"][0]), p["tan"][1] * (y + p["center"][1]), -np.ones_like(x)], -1).reshape(-1, 3)
        k = p["frame"] - self.frames[0]
        deep = self.distances(pixels(ray, self.focal[k], self.center), eye, R, self.focal[k], self.center, far=far)
        n = across + 1
        faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(down) for i in range(across)]
        return self._mesh(name, eye + (ray * deep[:, None]) @ R.T, faces)

    def card(self, name, outline, foot, facing=None, frame=None):
        """An upright flat cutout of the footage through the world point `foot`: `outline` lists its corners in pixels."""
        k = self._k(frame)
        n = self.P[k] - np.asarray(foot, float) if facing is None else np.asarray(facing, float)
        n = unit(np.array([n[0], n[1], 0.0]))
        points = [self.on_plane(*p, foot, n, frame) for p in outline]
        return self._mesh(name, points, [tuple(range(len(points)))])

    def front(self, light, cover, distance=5.0, name="Front"):
        """Footage before everything else, smoke included, with soft edges: twigs, leaves, grass.
        `light` is scene light (height x width x 3, what `undevelop` gives), `cover` how much each pixel hides, 0 to 1.
        Both fill the picture of the reference frame. The camera may shake and turn, but not travel; writes front.png beside camera.json."""
        import bpy
        path = os.path.join(self.folder, "front.png")
        write_png16(path, np.concatenate([np.asarray(light) / PLATE_SCALE, np.asarray(cover)[..., None]], -1))
        S = bpy.context.scene
        S["stoked_front"] = path
        S["stoked_front_from"] = [float(v) for v in quat(self.R[self._k(None)])]
        w, h, x, y = self.crop
        k = self._k(None)
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(self.at(*c, distance)) for c in ((x, y + h), (x + w, y + h), (x + w, y), (x, y))], [], [(0, 1, 2, 3)])
        uv = me.uv_layers.new()
        for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.data[i].uv = c
        m = bpy.data.materials.new(name)
        if m.node_tree is None:
            m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        image, glow, clear, mix, out = (t.nodes.new("ShaderNode" + n) for n in ("TexImage", "Emission", "BsdfTransparent", "MixShader", "OutputMaterial"))
        image.image = bpy.data.images.load(path)
        image.image.colorspace_settings.name = "Non-Color"
        image.image.alpha_mode = "CHANNEL_PACKED"
        glow.inputs["Strength"].default_value = PLATE_SCALE
        t.links.new(image.outputs["Color"], glow.inputs["Color"])
        t.links.new(image.outputs["Alpha"], mix.inputs[0])
        t.links.new(clear.outputs[0], mix.inputs[1])
        t.links.new(glow.outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], out.inputs["Surface"])
        me.materials.append(m)
        o = bpy.data.objects.new(name, me)
        o["stoked_front"] = o["stoked_ignore"] = True
        # Only the camera sees it: it must not light the smoke.
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = o.visible_shadow = False
        S.collection.objects.link(o)
        return o

    def on(self, obj, shaded=False, before=False):
        """Dress any object in the footage as seen from the plate's camera. With `shaded` it takes part in the light:
        use it for the ground and for hidden shapes that follow things in the film. With `before` the camera sees it
        instead of any piece of ours that comes down nearer than it stands, while dust still goes before it."""
        m = self.plate(shaded)
        if before:
            import bpy
            name = m.name + ", before"
            if name not in bpy.data.materials:
                m = m.copy()
                m.name, m["stoked_before"] = name, True
            m = bpy.data.materials[name]
        obj.data.materials.clear()
        obj.data.materials.append(m)
        return obj
