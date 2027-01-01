"""The site without the building, put together from the frames that show each part best, and the parapet in front.
BLENDER_PYTHON shots/frameblast/make_plate.py      after `stoked match camera` and align.py"""
import importlib.util, json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
W, H = 1920, 1080
clip = np.frombuffer(F.ffmpeg("-i", D + "/clip.mp4", "-vf", "trim=end_frame=195", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(-1, H, W, 3)
med = lambda a, b: np.median(clip[a - 1:b], 0).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W] + .5
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rect = lambda x0, y0, x1, y1, s=5: (step(x0 - s, x0 + s, xx) * (1 - step(x1 - s, x1 + s, xx)) * step(y0 - s, y0 + s, yy) * (1 - step(y1 - s, y1 + s, yy)))[..., None]
img = med(1, 30)
clean = img.copy()
lo, hi = 520, 1436
# The ground behind the building, never seen but through the frame: field, road and grass across from left to right, dirt below.
ys = np.arange(440, 1000)
right = img[440:1000, 1436:1446].mean(1); left_ = img[440:1000, 505:518].mean(1)
right[250:] = right[235:250].mean(0); left_[330:] = left_[300:330].mean(0)
noise = np.random.default_rng(1).normal(0, 1, (560, hi - lo, 1))
for _ in range(3): noise = (noise + np.roll(noise, 1, 1) + np.roll(noise, 2, 1) + np.roll(noise, 1, 0)) / 4
for x in range(lo, hi):
    t = (x - lo) / (hi - lo)
    clean[440:1000, x] = left_ * (1 - t) + right * t
clean[440:1000, lo:hi] += noise * 14
# Trees: mirrored from what is seen at the right.
for x in range(1140, hi):
    clean[430:530, x] = img[430:530, 2 * hi - x + 6]
late, mid, end = med(171, 173), med(179, 181), med(188, 192)
def put(src, *r):
    global clean
    k = rect(*r)
    clean = clean * (1 - k) + src * k
for x0, x1, src, s0 in ((880, 1150, mid, 790),):
    t = np.abs((np.arange(x0, x1) - x0) % 160 - 80)
    clean[455:530, x0:x1] = src[455:530, s0 + t]
put(late, 470, 432, 815, 528)
put(mid, 640, 432, 890, 505)
put(end, 480, 432, 1300, 462, 4)
put(end, 470, -20, 1470, 440)
def poly(points, n=4):
    out = np.zeros((H, W))
    for j in range(n):
        for i in range(n):
            hit = np.zeros((H, W), bool)
            x, y = xx - .5 + (i + .5) / n, yy - .5 + (j + .5) / n
            q = np.array(points, float)
            for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
                if y0 != y1: hit ^= ((y >= min(y0, y1)) & (y < max(y0, y1))) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
            out += hit
    return out / n / n
# Only where the building, its curtain and what stands on its roof were.
was = poly([(522, 255), (800, 204), (940, 205), (950, 60), (1290, 60), (1290, 250), (1434, 304), (1430, 700), (1424, 738), (1330, 752), (1262, 779), (1244, 800), (1247, 842), (1190, 884), (1124, 900),
            (1120, 925), (1080, 940), (1010, 972), (985, 993), (955, 985), (808, 949), (650, 890), (640, 884), (545, 846), (536, 768), (524, 735)])[..., None]
# The later frames are a little darker in the sky than the first ones: laid in so that no line shows where they meet.
spec = importlib.util.spec_from_file_location("newest", os.path.join(D, "../../../io/blender/footage.py"))
newest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(newest)
clean = newest.lay(img, clean, was[..., 0]).clip(0, 255)
def L(x):
    """Light behind a screen color. Where the camera is burnt out the hue is a rounding error that would tint thin dust: take most of it out."""
    v = F.undevelop(np.asarray(x) / 255, video=True)
    m = v.mean(-1, keepdims=True)
    return m + (v - m) * (1 - .75 * np.clip((np.min(x, -1, keepdims=True) - 225) / 20, 0, 1))
F.write_png16(D + "/plate.png", L(clean) / F.PLATE_SCALE)
C = json.load(open(D + "/camera.json"))
f = C["focal_px"]
json.dump({"image": "plate.png", "p": C["poses"][0]["p"], "q": C["poses"][0]["q"], "tan": [W / 2 / f, H / 2 / f], "center": [0, 0], "frame": 1}, open(D + "/plate.json", "w"))
# ---- In front of everything: the parapet the camera looks over.
cover = poly([(1222, 1081), (1306, 1028), (1747, 765), (1921, 657), (1921, 1081)])
np.savez_compressed(D + "/front.npz", light=L(img).astype(np.float32), cover=cover.astype(np.float32))
np.save(D + "/clean.npy", clean.astype(np.float32))
out = clean.clip(0, 255).astype(np.uint8)
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-", "-vf", "scale=1280:-1", D + "/plate_view.png", data=out.tobytes())
