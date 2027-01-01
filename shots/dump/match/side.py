"""How much of the bed's rear side still shows, and how far the fall leans out past the tail: the film against a render.

    python3 side.py CLIP.webm PLATES PICTURES FRAME [FRAME ..]      # PICTURES: folder of 0097.png .. at 1920 x 1080

1 is bare paint and rail, 0 is buried. Needs ffmpeg and a Python with numpy.
"""
import os
import subprocess
import sys

import numpy as np

CLIP, PLATES, PICTURES = sys.argv[1:4] if len(sys.argv) > 4 else sys.exit(__doc__)
import plates
from plates import H, MID, W, floor, ft, half_floor, half_rail, pose, proj, rail, world

plates.CLIP = CLIP
SOIL = np.array([98.0, 62, 40])     # the film's falling soil in full sun
X0, X1, Y0, Y1 = 1060, 1540, 300, 820


def picture(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3)


def soft(a, r):
    for axis in (0, 1):
        a = np.mean([np.roll(a, k, axis) for k in range(-r, r + 1)], 0)
    return a


def wall(f, a, b):
    """Pixels of the wall's outside between a and b along the bed."""
    y, x = np.mgrid[Y0:Y1, X0:X1]
    along = np.linspace(a, b, 12)
    P = proj(world([(q, MID - half_rail(q) - 0.02, rail(q) - 0.03) for q in along] + [(q, MID - half_floor(q) - 0.02, floor(q) + 0.05) for q in along[::-1]], f), *pose(f))
    m = np.zeros(x.shape, bool)
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, 0)):
        m ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1)
    return m


def shows(im, bare, m):
    a, p = (soft(z[Y0:Y1, X0:X1].astype(float), 1)[m] for z in (im, bare))
    d = p - SOIL
    ok = np.linalg.norm(d, axis=1) > 50     # where paint and soil can be told apart
    return np.clip(((a - SOIL) * d).sum(1)[ok] / (d * d).sum(1)[ok], 0, 1).mean()


def reach(im, bare, f):
    """Pixels from the tail's near tip to the right end of the fall, a little above the ground."""
    a, p = (z[Y0:Y1, X0:X1].astype(float) for z in (im, bare))
    changed = soft(np.abs(soft(a.mean(2), 2) - soft(p.mean(2), 2)) + 0.5 * np.abs(soft(a[..., 0] - a[..., 2], 2) - soft(p[..., 0] - p[..., 2], 2)), 3) > 7
    tip = proj(world([(1.05, MID - half_rail(1.05), rail(1.05))], f), *pose(f))[0]
    c = np.nonzero((changed[int(tip[1]) + 90 - Y0:int(tip[1]) + 140 - Y0].mean(0) > 0.5) & (np.arange(X0, X1) > tip[0] - 90))[0]
    return X0 + c.max() - tip[0] if len(c) else float("nan")


print("frame | film: rear side, last meter, reach px | ours")
for f in map(int, sys.argv[4:]):
    bare = ft.develop(ft.read_png16(os.path.join(PLATES, f"{f:04d}.png")) * 8.0) * 255
    r = [f"{shows(im, bare, wall(f, -1.6, 1.0)):.2f} {shows(im, bare, wall(f, 0.0, 1.0)):.2f} {reach(im, bare, f):5.0f}" for im in (plates.grab(14 + (f - 1) / 24), picture(os.path.join(PICTURES, f"{f:04d}.png")))]
    print(f"{f:5d} | " + " | ".join(r), flush=True)
