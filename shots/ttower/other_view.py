"""The place as another camera would see it: a background picture made from the film's own clean plate, for cameras that were never there.
Ground, base, containers and hall are the plate thrown on the shapes of the set. What the film never saw is its nearest neighbour, mirrored.
The row of trees stands 140 m behind the containers; the sky is the film's, spread over the wider view."""
import numpy as np


def bounce(x, lo, hi):
    """Fold numbers into lo..hi, back and forth."""
    x = np.mod(x - lo, 2 * (hi - lo)); return lo + np.minimum(x, 2 * (hi - lo) - x)


def sample(a, px, py):
    h, w = a.shape[:2]; px, py = np.clip(px, 0, w - 1.001), np.clip(py, 0, h - 1.001)
    i, j = px.astype(int), py.astype(int); u, v = (px - i)[..., None], (py - j)[..., None]
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v


def make(plate, pixel, eye, turn, tan, size, boxes):
    """`plate`: light, rows first. `pixel(points)`: where the film sees them. `turn`: the camera's axes in columns. `boxes`: (low, high) corners."""
    w, h = size; H, W = plate.shape[:2]; k = W / 1920
    x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
    d = np.stack([x * tan[0], y * tan[1], -np.ones_like(x)], -1) @ turn.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    # the sky
    side, up = np.arctan2(d[..., 0], d[..., 1]), np.arcsin(np.clip(d[..., 2], -1, 1))
    out = sample(plate, bounce(420 + side * 1300 + up * 500, 40, 1200) * k, bounce(575 - up * 1150 + side * 160, 20, 575) * k)      # askew, so that no fold shows
    # the row of trees: dark and green below its ragged top
    t = np.where(d[..., 1] > 1e-6, (140 - eye[1]) / np.maximum(d[..., 1], 1e-6), np.inf)
    far = eye + d * np.where(np.isfinite(t), t, 0)[..., None]; q = pixel(far) / k
    # what the tower, the lamps and the hall hide is mirrored from beside them
    qx = np.where((q[..., 0] > 690) & (q[..., 0] < 1255), bounce(q[..., 0], 1255, 1590), bounce(q[..., 0], 1255, 1590) * (q[..., 0] > 1590) + q[..., 0] * (q[..., 0] <= 1590)); qx = np.where(q[..., 0] < 690, bounce(q[..., 0], 1255, 1590), qx)
    tree = sample(plate, qx * k, np.where(q[..., 1] > 750, bounce(q[..., 1], 690, 750), np.maximum(q[..., 1], 0)) * k)
    dark = np.clip((.16 - tree.mean(-1)) / .06, 0, 1) * (q[..., 1] > 600) * (d[..., 1] > 1e-6); dark = np.where(q[..., 1] > 745, (d[..., 1] > 1e-6), dark)[..., None]
    out = out * (1 - dark) + tree * dark
    # solid shapes and the ground
    best = np.full(x.shape, np.inf); at = np.zeros(d.shape); ground = np.zeros(x.shape, bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lo, hi, flat in boxes:
            a, b = (lo - eye) / d, (hi - eye) / d; near, last = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            hit = (near < last) & (near > 0) & (near < best); best = np.where(hit, near, best); ground = np.where(hit, flat, ground)
    seen = np.isfinite(best) & ~(ground & (best * d[..., 1] + eye[1] > 139))
    at = eye + d * np.where(np.isfinite(best), best, 0)[..., None]; q = pixel(at) / k; px, py = q[..., 0], q[..., 1]
    g = ground
    px = np.where(g & (px < 672), bounce(px, 672, 1215), px); px = np.where(px > 1915, bounce(px, 1500, 1915), px); py = np.where((py > 1076) | (g & (py < 985)), bounce(py, 985, 1076), py)
    for c, r in ((943, 9), (1091, 9), (1351, 10), (1224, 8)): px = np.where(np.abs(px - c) < r, c + np.where(px < c, -r, r), px)
    return np.where(seen[..., None], sample(plate, px * k, py * k), out)
