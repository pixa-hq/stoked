"""Half floats (extinction, glow r g b) then bytes (color r g b, unused) on stdin, x fastest, to a VDB
file with `density`, `glow` and `color`. When `times` is above 1, the density comes once more after
that on a grid so many times finer, and that one is written. Density and glow up to `least` are left out.

A preview's smoke color says how bright a thick cloud looks. A path tracer wants the share of light kept
at each of many bounces instead, so `color` is converted to give the same cloud there."""
import os
import sys

import numpy as np
import openvdb as vdb

out, forward, light, nx, ny, nz, h, *origin, times, least = sys.argv[1:13]
wind = sys.argv[13:]  # a grid of its own: cells, size, corner
n, h, origin = (int(nz), int(ny), int(nx)), float(h), [float(x) for x in origin]
times, least = int(times), float(least)
SLOW = 24  # cells a second: half a cell at 24 frames a second and a shutter open half the time
raw, count = sys.stdin.buffer.read(), n[0] * n[1] * n[2]
a = np.frombuffer(raw, "<f2", count * 4).reshape(*n, 4)
color = np.frombuffer(raw, "u1", count * 4, offset=count * 8).reshape(*n, 4)[..., :3]


def kept(forward):
    """Share of light kept per bounce, for smoke colors 0 to 255: one row for dark smoke, one for white."""
    # Dark smoke whose program asks for the `fitted` light. Measured: gray heaps in sun, drawn by previews and by Cycles with a forward share of 0.35, matched in
    # brightness. Measure again if through() in smoke.metal changes. SKY_ON_SMOKE in final.py is the other half.
    # All stay clear of 1, where light bounces hundreds of times and small losses take the red out of tan smoke first.
    color = [0, 20, 40, 64, 90, 115, 140, 161, 185, 204, 220, 235, 242, 250, 255]
    share = [0, 0.065, 0.125, 0.24, 0.37, 0.48, 0.61, 0.708, 0.818, 0.885, 0.932, 0.963, 0.9715, 0.982, 0.987]
    w = np.interp(np.arange(256), color, share)
    dark = (1 - w) / (1 - 0.35 * w)
    # White smoke: what a thick cloud of this color must keep to look it (van de Hulst), as in previews.
    c = np.arange(256) / 255
    b = 1.139 + 1.17 * c
    white = np.maximum(((b - np.sqrt(b * b - 4 * .139 * (1 - c))) / .278) ** 2, 6e-4)
    # Another forward share gives the same brightness when this stays the same (van de Hulst's similarity).
    s2 = np.stack([dark, white])
    return ((1 - s2) / (1 - forward * s2)).astype("<f4")


def shares(color, forward):
    """The same for cells of three colors. The darkest one says how white the smoke is, as in smoke.metal."""
    w = np.clip((color.min(-1, keepdims=True) / 255 - .7) / .2, 0, 1)
    w = w * w * (3 - 2 * w)
    dark, white = kept(forward)
    if light == "followed":  # smoke of any color keeps what a thick cloud of it must keep to look it, as in previews
        return white[color]
    return dark[color] * (1 - w) + white[color] * w


def spread(v, there):
    """Carry colors one cell past the smoke. Blender blends neighbours, and black ones would leave soot on every edge."""
    v, n = np.pad(v * there[..., None], ((1, 1),) * 3 + ((0, 0),)), np.pad(there, 1).astype("<f4")[..., None]
    old, held = v, n[..., 0] > 0
    for axis in range(3):
        v, n = (sum(np.roll(x, k, axis) for k in (-1, 0, 1)) for x in (v, n))
    return np.where(held[..., None], old, v / np.maximum(n, 1))


def cells(h, origin=origin):
    place = vdb.createLinearTransform(voxelSize=h)
    place.postTranslate([o + h / 2 for o in origin])
    return place


density = a[..., :1]
if times > 1:
    density = np.frombuffer(raw, "<f2", count * times ** 3, offset=count * 12).reshape(*(x * times for x in n), 1)
grids = []
smoky = a[..., 0] > least
for name, part, floor in (("density", density, least), ("glow", a[..., 1:], least), ("color", color, 1e-3)):
    seen = smoky if name == "color" else part.max(axis=3) > floor
    g = vdb.FloatGrid() if name == "density" else vdb.Vec3SGrid()
    if seen.any():
        # Only the box that holds something.
        lo = [int(np.argmax(seen.any(axis=tuple(j for j in range(3) if j != i)))) for i in range(3)]
        hi = [seen.shape[i] - int(np.argmax(seen.any(axis=tuple(j for j in range(3) if j != i))[::-1])) for i in range(3)]
        v = part[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype("<f4")
        if name == "color":
            v = spread(shares(part[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], float(forward)), smoky[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype("<f4")
            lo = [x - 1 for x in lo]
        v = v.transpose(2, 1, 0, 3)
        v = np.ascontiguousarray(v[..., 0] if name == "density" else v)
        g.copyFromArray(v, ijk=(lo[2], lo[1], lo[0]), tolerance=floor if name == "density" else (floor,) * 3)
    g.name, g.gridClass, g.transform, g.saveFloatAsHalf = name, vdb.GridClass.FOG_VOLUME, cells(h / times if name == "density" else h), True
    grids.append(g)
if wind:
    # Slower than half a cell while the shutter is open: nothing to see, and blur costs time.
    m, wh, corner = [int(x) for x in wind[2::-1]], float(wind[3]), [float(x) for x in wind[4:]]
    v = np.frombuffer(raw, "<f4", offset=len(raw) - 16 * m[0] * m[1] * m[2]).reshape(*m, 4)[..., :3]
    v = np.where(np.linalg.norm(v, axis=3, keepdims=True) > SLOW * h / times, v, 0)
    if v.any():
        g = vdb.Vec3SGrid()
        g.copyFromArray(np.ascontiguousarray(v.transpose(2, 1, 0, 3)))
        g.name, g.transform, g.saveFloatAsHalf = "velocity", cells(wh, corner), True
        grids.append(g)
vdb.write(out + ".part.vdb", grids=grids)
os.replace(out + ".part.vdb", out)
