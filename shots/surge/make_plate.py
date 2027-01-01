"""make_plate.py: the clean plate of this shot. Run with Blender's Python after
    stoked match plate shots/surge/match --frames 1-200 --look shots/surge/surge.json; mv shots/surge/match/plate.png shots/surge/match/middle.png
    stoked match plate shots/surge/match --frames 1-200 --keep dark --look shots/surge/surge.json
Before the sky spray is darker than what is behind it, so sky and sea come from the first of the two. The surge's foam lies on the lowest rows of the canvas, which the camera first sees once the surge is down. There the rock just above is mirrored in."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../io/blender")
import footage as F
M = os.path.join(HERE, "match"); V = F.Footage(os.path.join(M, "camera.json")); p = json.load(open(os.path.join(M, "plate.json")))
a = np.array(F.read_png16(os.path.join(M, "plate.png")), float); H, W = a.shape[:2]; f = V.focal[0]
tan, mid = np.array(p["tan"]), np.array(p["center"])
x, y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
d = np.stack([((x / W * 2 - 1) + mid[0]) * tan[0], ((1 - y / H * 2) + mid[1]) * tan[1], -np.ones_like(x)], -1) @ F.matrix(p["q"]).T
seen = np.zeros((H, W), bool)
for k in range(0, 200, 4):                       # as `match plate` chose them, about
    q = F.pixels(d @ V.R[k], V.focal[k], V.center); seen |= (q[..., 0] > 1) & (q[..., 1] > 1) & (q[..., 0] < 1919) & (q[..., 1] < 1079)
b = np.array(F.read_png16(os.path.join(M, "middle.png")), float)
line = np.interp(np.arange(W), [0, 640, 700, 1350, 1420, W], [300, 330, 440, 440, 530, 530])       # skyline, rows of the canvas
k = np.clip((np.arange(H)[:, None] - line[None]) / 16 + .5, 0, 1)[..., None]; a = a * k + b * (1 - k)
n = 0
for i in range(W):
    rows = np.flatnonzero(seen[:, i]) if seen[:, i].any() else np.flatnonzero(seen.any(1))
    last = rows[-1] - 14                          # and the frames where splashes had just reached the edge
    j = np.arange(last + 1, H); a[j, i] = a[2 * last + 1 - j, i]; n += len(j)
F.write_png16(os.path.join(M, "plate.png"), a)
view = (F.develop(a * F.PLATE_SCALE, **V.look) * 255).round().clip(0, 255).astype(np.uint8)
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-", os.path.join(M, "plate_view.png"), data=view.tobytes())
print("rows mirrored in, mean", n / W)
