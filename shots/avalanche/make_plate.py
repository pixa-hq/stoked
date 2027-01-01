"""Plate with every cloud taken out. BLENDER_PYTHON shots/avalanche/make_plate.py, after `stoked match camera`.
Uses the first 14 frames of the film (2 s before the shot), when the cloud covers least. Writes match/plate.png, plate.json, outlines.json."""
import json, os, subprocess, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D + "/../../io/blender")
import footage as F
W, H, M = 1920, 1080, 96
film = os.environ.get("AVALANCHE_FILM", os.path.join(D, "match", json.load(open(D + "/match/source.json"))["source"]["video"]))
raw = np.frombuffer(F.ffmpeg("-i", film, "-frames:v", "14", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(-1, H, W, 3)
img = np.roll(np.median(raw, 0), (2, 1), (0, 1)).astype(float); img[:2] = img[2]; img[:, 0] = img[:, 1]
yy, xx = np.mgrid[0:H, 0:W] + .5
def inside(poly):
    p = np.array(poly, float) / 2 + [840, 60]; m = np.zeros((H, W), bool)          # corners were read off an enlarged crop
    for a, b in zip(p, np.roll(p, -1, 0)):
        if a[1] == b[1]: continue
        m ^= ((yy >= a[1]) != (yy >= b[1])) & (xx < a[0] + (yy - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
    return m
FAR = [(390,350),(850,320),(1000,200),(1230,0),(1600,0),(1700,200),(1960,185),(1930,240),(1740,300),(1690,400),(1480,395),(1350,420),(1230,480),(1010,530),(985,545),(925,770),(880,800),(870,960),(560,960),(440,820),(430,700),(380,600),(250,490),(190,450),(240,400)]
NEAR = [(880,810),(1060,750),(1230,620),(1460,580),(1520,470),(1700,430),(1830,390),(1970,260),(2170,200),(2170,690),(1960,700),(1800,640),(1715,690),(1690,870),(1480,1000),(1170,970),(1050,950),(960,830)]
def soften(m, r=3):
    m = m.astype(float)
    for ax in (0, 1): m = sum(np.roll(m, k, ax) for k in range(-r, r + 1)) / (2 * r + 1)
    return m[..., None]
sky = np.array([197, 238, 224.]) + np.clip((yy[..., None] - 230) / 80, 0, 1) * np.array([6, 15, 9.])
k = soften(inside(FAR)) * np.clip((yy[..., None] - 60) / 90, 0, 1); clean = img * (1 - k) + sky * k
k = soften(inside(NEAR)); rng = np.random.default_rng(1)
low = np.clip((yy[..., None] - 470) / 60, 0, 1)            # below: open snow in the sun, as beside the cloud
clean = clean * (1 - k) + (np.array([0, 46, 28.]) * (1 - low) + np.array([200, 250, 226.]) * low) * k
# The film's own cloud already shades the ground before the gully. Ours will shade it again, so that shade is taken off: grey snow becomes lit
# snow, and only what is darker than shaded snow (rocks, scrub) stays.
SHADE = [(-40, 940), (500, 900), (640, 905), (1000, 880), (1240, 900), (1480, 960), (1400, 1130), (1100, 1150), (500, 1130), (-40, 1010)]
k = soften(inside(SHADE), 6); much = np.clip((clean[..., 1:2] - 50) / 60, 0, 1)
clean = clean * (1 - k * much) + np.maximum(clean, np.array([200, 250, 226.])) * k * much
np.save(D + "/match/clean.npy", clean.astype(np.uint8))
def top_of(clean, x0, x1, y0, y1):
    """Highest dark pixel of each column: the tree tops."""
    out, dark = [], clean[..., 1] < 95
    for x in range(x0, x1):
        c = np.flatnonzero(dark[y0:y1, x]); out.append([x + .5, float(y0 + c[0]) if len(c) else float(y1)])
    return out
def even(line, wide=None, share=35):
    """Streaks of snow along the crest leave gaps in the outline: close them, wide ones where the crest is bare."""
    y = np.array(line)[:, 1]; return [[x, float(np.percentile(y[max(i - r, 0):i + r + 1], share))] for i, (x, _) in enumerate(line) for r in (wide or (4 if x > 950 else 22),)]
EDGE = [[1290, 690], [1452, 700], [1477, 662], [1524, 584], [1562, 566], [1610, 542], [1655, 526], [1692, 485], [1700, 430]]      # by eye: the ridge falls to the valley
json.dump({"left": even(top_of(clean, 0, 1062, 0, 560)), "rear": even(top_of(clean, 1290, 1920, 80, 480), 14, 50), "right": EDGE + top_of(img, 1722, 1920, 370, 560)}, open(D + "/match/outlines.json", "w"))
big = np.pad(clean, ((M, M), (M, M), (0, 0)), "reflect")
L = F.look_of(D + "/avalanche.json"); snow = json.load(open(D + "/snow_light.json"))      # light sent by snow in shade, and by level ground in the sun
light = F.undevelop(big / 255, **L); land = np.clip((np.arange(H + 2 * M)[:, None, None] - M - 540) / 30, 0, 1)
light += (F.relight(big / 255, snow["shade"], snow["ground"], L, most=1.0) - light) * land
F.write_png16(D + "/match/plate.png", light / F.PLATE_SCALE)
C = json.load(open(D + "/match/camera.json")); f = C["focal_px"]
json.dump({"image": "plate.png", "p": C["poses"][0]["p"], "q": C["poses"][0]["q"], "tan": [(W / 2 + M) / f, (H / 2 + M) / f], "center": [0, 0], "frame": 1}, open(D + "/match/plate.json", "w"))
back = F.develop(light, **L) * 255
print("round trip, mean levels off:", np.abs(back - big).mean((0, 1)), "worst 1%:", np.percentile(np.abs(back - big), 99))
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W+2*M}x{H+2*M}", "-i", "-", "-vf", "scale=1300:-1", D + "/match/plate_view.png", data=np.clip(back, 0, 255).astype(np.uint8).tobytes())
