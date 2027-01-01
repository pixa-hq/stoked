"""The plate without the tower, and what stands in front of the dust.
Blender's python: python3.13 shots/ttower/clean_plate.py     (after `stoked match plate` and `match light`)

The tower's upper part is painted out: its sky comes from the end of the clip, shifted smoothly to meet the first frames all
around. Writes match/plate.png and plate_view.png, and match/front.png and front_view.png: all that stands before the dust, with soft edges (front.json: where the wires run).
"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); M = H + "/match"; sys.path.insert(0, H + "/../../io/blender")
import footage as F
from match import glow
V = F.Footage(M + "/camera.json")


def frames(ks):
    return np.stack([V.picture(k) for k in ks]) * 255


first = np.median(frames([1, 2, 3, 4]), 0)
late = np.median(frames(range(190, 217, 3)), 0)
yy, xx = np.mgrid[0:1080, 0:1920]


def inside(q):
    q = np.array(q, float).reshape(-1, 2); m = np.zeros((1080, 1920), bool)
    for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
        if y0 != y1: m ^= ((yy >= min(y0, y1)) & (yy < max(y0, y1))) & (xx < x0 + (yy - y0) * (x1 - x0) / (y1 - y0))
    return m


hole = inside([622, 126, 1386, 126, 1386, 272, 622, 272])
for q in ([734, 260, 808, 260, 808, 400, 783, 400, 783, 656, 734, 656], [745, 372, 1215, 372, 1215, 482, 1105, 482, 1105, 535, 1062, 535, 1062, 628, 906, 628, 906, 500, 745, 500],
          [895, 260, 1230, 260, 1230, 400, 895, 400], [1198, 390, 1231, 390, 1231, 598, 1198, 598], [1050, 480, 1070, 480, 1070, 628, 1050, 628], [1215, 596, 1231, 596, 1231, 664, 1215, 664]):
    hole |= inside(q)
# Wires: found column by column near a rough guess, then a smooth curve.
wires = []
gray, R = first.mean(-1), 5
for guess, only in (([0, 422, 730, 377, 1240, 341, 1920, 288], None), ([0, 493, 735, 441, 1240, 400, 1915, 334], None), ([0, 540, 735, 467, 1230, 412, 1380, 392, 1540, 373, 1915, 338], None), ([0, 788, 735, 733, 1225, 690, 1700, 646, 1915, 622], None)):
    g = np.array(guess, float).reshape(-1, 2); X, Y = [], []
    for x in list(range(4, 730, 6)) + list(range(1240, int(g[-1, 0]), 6)):
        y = np.interp(x, g[:, 0], g[:, 1]); a = int(round(y)) - R
        col = gray[a:a + 2 * R + 1, x - 1:x + 2].mean(1); off = np.abs(col - np.median(col))
        if off.max() > 5: X.append(x + .5); Y.append(a + .5 + (off ** 3 @ np.arange(2 * R + 1)) / (off ** 3).sum())
    X, Y = np.array(X), np.array(Y); keep = np.ones(len(X), bool)
    for _ in range(6):
        p = np.polyfit(X[keep] / 1000, Y[keep], 3); r = np.abs(np.polyval(p, X / 1000) - Y); keep = r < max(1.0, 2.5 * np.median(r[keep]))
    print("wire", len(X), keep.sum(), "off by", np.median(r[keep]).round(2))
    wires.append([[float(x), float(np.polyval(p, x / 1000))] for x in np.linspace(0, 1920, 60)])
# Off the plate where our own take over, so that there is one wire and not two. Wires 2 and 3 nearly touch: they go together.
rows = [np.interp(xx, *np.array(q).T) for q in wires]
for a, b in ((0, 0), (1, 2), (3, 3)):
    together = b != a and xx > 1235
    for over, under in ([(a, a), (b, b)] if b != a else [(a, a)]):
        top, low = np.where(together, rows[a], rows[over]), np.where(together, rows[b], rows[under])
        band = (yy + .5 > top - 3) & (yy + .5 < low + 3)
        up, down = np.clip(np.round(top - 5).astype(int), 0, 1079), np.clip(np.round(low + 5).astype(int), 0, 1079)
        k = np.clip((yy + .5 - top + 5) / (low - top + 10), 0, 1)[..., None]
        first = np.where(band[..., None], first[up, xx] * (1 - k) + first[down, xx] * k, first)
        late = np.where(band[..., None], late[up, xx] * (1 - k) + late[down, xx] * k, late)
# Late clouds high up; below row 380 the dust hides them, so there the fill is smooth.
w = np.clip((400 - yy) / 120, 0, 1)[..., None]
base = late * w + (first * 0 + 128) * (1 - w)
diff = first - base
y0, y1, x0, x1 = 110, 680, 600, 1400
d, h = diff[y0:y1, x0:x1].copy(), hole[y0:y1, x0:x1]


def fill(d, h):
    """Smoothest surface through what surrounds the hole, coarse first."""
    if min(h.shape) > 24:
        a, b = [n // 2 * 2 for n in h.shape]; k = (~h[:a, :b]).astype(float)
        n = k.reshape(a // 2, 2, b // 2, 2).sum((1, 3)); s = (d[:a, :b] * k[..., None]).reshape(a // 2, 2, b // 2, 2, 3).sum((1, 3)) / np.maximum(n, 1)[..., None]
        up = np.repeat(np.repeat(fill(s, n == 0), 2, 0), 2, 1)
        up = np.pad(up, ((0, h.shape[0] - a), (0, h.shape[1] - b), (0, 0)), "edge")
        d = np.where(h[..., None], up, d)
    else: d = np.where(h[..., None], d[~h].mean(0), d)
    for _ in range(200):
        p = np.pad(d, ((1, 1), (1, 1), (0, 0)), "edge")
        d = np.where(h[..., None], (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, d)
    return d


# The tower below must not bleed up into the sky, so it counts as unknown too.
d = fill(d, h | ((yy > 590) & (xx > 736) & (xx < 1230))[y0:y1, x0:x1])
img = first.copy(); part = img[y0:y1, x0:x1]
rng = np.random.default_rng(1)
part[h] = (base[y0:y1, x0:x1] + d)[h] + rng.normal(0, .5, (h.sum(), 1))
# Trees behind the foot of the left leg: those just beside it.
img[626:656, 736:784] = img[626:656, 687:735]
# ---- What stands in front of the dust, with edges between the pixels: seen against the bright dust at the end of the clip.
g = frames(range(50, 217, 8)).mean(-1); g = np.sort(g, 0)[-3]; front = {"wires": wires}; cards = {}
tree = (g < 84) & (xx > 215) & (xx < 678) & (yy > 640)
# Everything under a leaf is tree.
for x in range(215, 678):
    c = np.flatnonzero(tree[:, x])
    c = c[[i for i in range(len(c) - 6) if c[i + 6] - c[i] == 6]] if len(c) > 6 else c[:0]
    if len(c): tree[c[0]:1080, x] |= x < 640


def blur(a, r):
    """Three running means one after the other, close to a Gaussian of `r` pixels."""
    n = max(1, int(round(r)))
    for axis in (0, 1) * 3:
        c = np.cumsum(np.pad(a, [(n + 1, n) if k == axis else (0, 0) for k in (0, 1)], "edge"), axis)
        a = (np.take(c, range(2 * n + 1, c.shape[axis]), axis) - np.take(c, range(0, c.shape[axis] - 2 * n - 1), axis)) / (2 * n + 1)
    return a


def around(a, known, r): return blur(a * known, r) / np.maximum(blur(known.astype(float), r), 1e-4)


# How much of a pixel is leaf: where it lies between the dark of the trees and the light of the dust beside them, in the two brightest of four moments.
near = blur(tree.astype(float), 2); sure, free = near > .93, near < .07
share, weight = [], []
for ks in (range(120, 136, 3), range(150, 166, 3), range(180, 196, 3), range(200, 217, 3)):
    I = np.median(frames(ks), 0).mean(-1); lit, dark = around(I, free, 7), around(I, sure, 4)
    share.append(np.clip((lit - I) / np.maximum(lit - dark, 1), 0, 1)); weight.append(np.clip((lit - dark - 25) / 40, 0, 1) ** 2 + 1e-6)
order = np.argsort(-np.array(weight), 0)[:2]; share, weight = np.take_along_axis(np.array(share), order, 0), np.take_along_axis(np.array(weight), order, 0)
seen_ = np.clip(weight.sum(0), 0, 1); leaf = (share * weight).sum(0) / weight.sum(0) * seen_ + blur(tree.astype(float), 1) * (1 - seen_)
deep, far = blur(tree.astype(float), 5) > .97, blur(tree.astype(float), 5) < .02
leaf = np.where(deep, 1.0, np.where(far | (xx < 215) | (yy < 654), 0.0, leaf)); leaf[yy > 1060] = np.where(tree[yy > 1060], 1.0, leaf[yy > 1060])


bar = lambda x0, y0, x1, y1, w: (lambda k: [x0 - (y1 - y0) * k, y0 + (x1 - x0) * k, x1 - (y1 - y0) * k, y1 + (x1 - x0) * k, x1 + (y1 - y0) * k, y1 - (x1 - x0) * k, x0 + (y1 - y0) * k, y0 - (x1 - x0) * k])(w / 2 / float(np.hypot(x1 - x0, y1 - y0)))
slab = lambda x0, y0, x1, y1: [x0, y0, x1, y0, x1, y1, x0, y1]
# The poles, their arms, brackets and insulators, traced by eye on the middle of frames 180 to 216, eight times enlarged.
cards["PoleA"] = [[937.7, 802.6, 943, 802.6, 949, 1080, 942, 1080], bar(919, 821.8, 961, 821.8, 1.6), [917.9, 820.4, 922.6, 820.4, 921.4, 825.8], [957.2, 820.4, 961.9, 820.4, 961.5, 825.4]]
cards["PoleB"] = [[1088.4, 782.3, 1095.7, 782.3, 1097, 1080, 1087.4, 1080], slab(1091.2, 777, 1093, 783), slab(1088.9, 776.4, 1094.8, 779.6), bar(1074.2, 805.3, 1090, 808.6, 1.8), slab(1071.8, 797.6, 1075.8, 800.8), slab(1073.5, 800, 1075.3, 806),
                           [1073.3, 804, 1076, 804.6, 1075.4, 807.6, 1073.5, 807], bar(1094, 807.6, 1107.5, 802.5, 1.8), slab(1105.3, 796, 1109, 798.6), slab(1106.4, 798, 1108.1, 803), [1106.2, 802, 1108.8, 802, 1108.6, 805, 1106.8, 804.6], bar(1084, 865, 1089, 865, 1.2), [1095, 864.8, 1100.8, 865.2, 1100.4, 866.8, 1096, 867.6]]
cards["PoleC"] = [[1348, 764.8, 1361.6, 764.8, 1355.5, 1080, 1341, 1080], slab(1353, 757, 1355.4, 766), slab(1350.5, 755, 1358, 758.9), bar(1327.7, 796.8, 1349, 803.2, 2.0), slab(1325.3, 786.2, 1332.6, 791.2), slab(1327.6, 791, 1330, 797.6), [1326.7, 796, 1330.4, 797, 1330, 800.9, 1327.4, 800.4],
                           bar(1359, 804, 1377.6, 799.2, 2.0), slab(1375, 789, 1382.3, 793.8), slab(1377.2, 793, 1380, 800), [1376.4, 799.2, 1380.2, 799, 1379.8, 803, 1376.8, 802.4], slab(1345.2, 773.6, 1349, 775.4)]
cards["Mast"] = [[1623.6, 621, 1627.2, 621, 1630, 806, 1624.6, 806]]
cards["Marker"] = [[1223, 822, 1228, 822, 1225, 1080, 1219, 1080]]
# The thin wires between the poles and on to the right: guessed by eye, then found column by column where they show (dark against dust, pale against the trees).
sag = float((V.pixel(V.at(960, 700, 200, 1), 205) - (960, 700))[1]); print("the camera has sunk by", round(sag, 2), "pixels at the end")
thin, end = [], np.median(frames(range(180, 217, 3)), 0).mean(-1); start = first.mean(-1)
for guess in ([955, 822.5, 978, 843, 1001.7, 847.5, 1020, 843, 1040, 831.7, 1056.7, 820, 1073.7, 798], [945, 853, 961.7, 864, 983, 867, 1003, 862.5, 1023, 851.7, 1040, 837.5, 1055, 821, 1072, 798], [962, 836, 978, 850, 1001.7, 861.7, 1020, 864.7, 1043, 859, 1063, 846, 1088, 820],
              [975, 917, 1001.7, 925.8, 1018, 926, 1040, 919.7, 1065, 902.5, 1088, 877.5], [1094, 777, 1116, 789, 1148, 799, 1188, 805.6, 1240, 802, 1304, 780, 1351, 756], [1096, 809.5, 1106, 814, 1140, 824.4, 1184, 827.6, 1240, 819, 1290, 802, 1327, 786.5],
              [1108, 797, 1116, 803, 1148, 820, 1180, 830, 1224, 834.4, 1280, 826, 1347, 804.5], [1357, 754.6, 1400, 751.7, 1450, 743, 1500, 730, 1557, 713, 1625, 687.5, 1710, 646, 1750, 624.5, 1776, 610],
              [1331, 786, 1360, 784, 1400, 776, 1475, 756, 1537, 733, 1625, 692.5, 1710, 647], [1381, 789, 1400, 788, 1462, 782.5, 1562.5, 761, 1625, 742.5, 1712, 708.7, 1775, 680, 1825, 656, 1912, 610]):
    q = np.array(guess, float).reshape(-1, 2); X, Y = [], []
    for x in range(int(q[0, 0]) + 2, int(q[-1, 0]) - 2):
        y = np.interp(x, *q.T); r0 = int(round(y)) - 4
        for picture_, sign, late_ in ((end, -1, sag), (start, 1, 0)):
            col = picture_[r0 - 2:r0 + 11, x - 1:x + 2].mean(1); off = sign * (col - (np.r_[col[2:], col[-1:], col[-1:]] + np.r_[col[:1], col[:1], col[:-2]]) / 2)[2:-2]
            if off.max() > 3: X.append(x + .5); Y.append(r0 + .5 + int(off.argmax()) - late_)
    X, Y = np.array(X), np.array(Y); m = (q[0, 0] + q[-1, 0]) / 2; near_ = np.interp(X, *q.T); keep = np.abs(Y - near_) < 2.6; q[:, 1] -= sag / 2; p = np.polyfit((q[:, 0] - m) / 50, q[:, 1], 3)
    if keep.sum() > 12:
        for _ in range(6):
            # The marks made by eye count a little too, for stretches where nothing shows.
            p = np.polyfit((np.r_[X[keep], q[:, 0]] - m) / 50, np.r_[Y[keep], q[:, 1]], 4, w=np.r_[np.ones(keep.sum()), np.full(len(q), 1.5)]); keep = np.abs(np.polyval(p, (X - m) / 50) - Y) < 1.2
    print("thin wire", guess[:2], int(keep.sum()), "of", len(X), "worst from the eye", round(float(np.abs(np.polyval(p, (q[:, 0] - m) / 50) - q[:, 1]).max()), 2))
    thin.append([[float(x), float(np.polyval(p, (x - m) / 50))] for x in np.linspace(q[0, 0], q[-1, 0], 40)])
front["thin"] = thin
json.dump(front, open(M + "/front.json", "w"))
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-i", "-", M + "/plate_view.png", data=np.clip(img, 0, 255).round().astype(np.uint8).tobytes())
seen = F.undevelop(np.clip(img, 0, 255) / 255); light = seen
for _ in range(4): light = np.maximum(seen - glow(light), seen * .25)
F.write_png16(M + "/plate.png", light / F.PLATE_SCALE)
# ---- All that stands in front as one picture with soft edges, front.png: what each thing sends itself, and how much of each pixel it covers.
own, cover = light.copy(), np.zeros((1080, 1920))


def lay(what, share):
    """Before what is there already."""
    global own, cover
    share = np.clip(share, 0, 1); all_ = share + cover * (1 - share)
    own = np.where((all_ > 1e-4)[..., None], (np.asarray(what) * share[..., None] + own * (cover * (1 - share))[..., None]) / np.maximum(all_, 1e-4)[..., None], own); cover = all_


def drawn(q, n=8):
    """How much of each pixel a polygon covers, from n x n points in it."""
    q = np.array(q, float).reshape(-1, 2); out = np.zeros((1080, 1920)); x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, (1920, 1080))
    X, Y = np.meshgrid(x0 + (np.arange((x1 - x0) * n) + .5) / n, y0 + (np.arange((y1 - y0) * n) + .5) / n); m = np.zeros(X.shape, bool)
    for (a, b), (c, d) in zip(q, np.roll(q, -1, 0)):
        if b != d: m ^= ((Y >= min(b, d)) & (Y < max(b, d))) & (X < a + (Y - b) * (c - a) / (d - b))
    out[y0:y1, x0:x1] = m.reshape(y1 - y0, n, x1 - x0, n).mean((1, 3)); return out


def line(path, across, most):
    """How much of each pixel a wire covers that blurs over `across` pixels to either side."""
    X, Y = np.array(path).T; mid = np.interp(xx + .5, X, Y); lean = np.interp(xx + .5, (X[1:] + X[:-1]) / 2, np.diff(Y) / np.diff(X))
    ends = np.clip((xx + .5 - X[0]) / 6, 0, 1) * np.clip((X[-1] - xx - .5) / 6, 0, 1)
    return most * ends * np.exp(-.5 * ((yy + .5 - mid) / np.sqrt(1 + lean ** 2) / across) ** 2)


drop = int(round(sag * 8)) / 8                                # traced at the end of the clip, laid in the place it has in frame 1
up = lambda a: a * (1 - drop) + np.r_[a[1:], a[-1:]] * drop
late_light = F.undevelop(np.clip(np.stack([up(np.median(frames(range(196, 217, 4)), 0)[..., c]) for c in range(3)], -1), 0, 255) / 255) / .83    # the film was exposed darker by then
lay(light, up(leaf))                                          # as the plate shows it, so that nothing changes where no dust is behind
# The containers at the right, from their upper edge down, and the ground before them: the film shows them clear of dust to the end, and the steel going down behind them. (NOTES.md)
# At the left the dust comes over them: there the cover fades out, unevenly, and so it does toward the road.
row = drawn([1130, 926.2, 1258, 926.6, 1259, 929.2, 1473, 929.6, 1474.5, 926.8, 1920, 927.6, 1920, 1080, 1130, 1080])
rng = np.random.default_rng(5); rough = np.zeros((1080, 1920))
for r in (26, 12, 6): n = blur(rng.normal(size=(1080, 1920)), r); rough += n / n.std() * r
lay(light, row * (lambda k: k * k * (3 - 2 * k))(np.clip((xx - 1266 + .7 * rough - .5 * np.clip(yy - 985, 0, 200)) / 70 + .5, 0, 1)) * np.clip((1050 - yy + .5 * rough) / 50, 0, 1))
wire_light = F.undevelop(np.array([[[108, 104, 99]]]) / 255); thin_light = F.undevelop(np.array([[[104, 100, 94]]]) / 255)
for q in thin: lay(np.broadcast_to(thin_light, light.shape), line(q, .85, .27))
for q in wires: lay(np.broadcast_to(wire_light, light.shape), line(q, .75, .85))
# The poles as they look before dust: half way between the first frames, when the sky lights them, and the last.
for name in ("Mast", "Marker", "PoleA", "PoleB", "PoleC"):
    for i, q in enumerate(cards[name]):
        q = np.array(q, float); q[1::2] -= sag; c = drawn(q); inside_ = c > .95
        look_ = light if name in ("Mast", "Marker") else late_light if i else .5 * (light + late_light)
        if inside_.sum() > 3: look_ = np.stack([np.where(inside_, look_[..., k], around(look_[..., k], inside_, 1)) for k in range(3)], -1)
        lay(look_, c)
F.write_png16(M + "/front.png", np.concatenate([np.clip(own / F.PLATE_SCALE, 0, 1), cover[..., None]], -1))
show = np.where((cover > .02)[..., None], F.develop(own) * 255 * cover[..., None] + np.array([200, 60, 160]) * (1 - cover[..., None]), np.array([200, 60, 160]))
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-i", "-", M + "/front_view.png", data=np.clip(show, 0, 255).round().astype(np.uint8).tobytes())
# The canvas is now frame 1 itself.
p = json.load(open(M + "/plate.json")); f = V.focal[0]; c = V.center
p.update(image="plate.png", tan=[960 / f, 540 / f], center=[(960 - c[0]) / 960, -(540 - c[1]) / 540]); json.dump(p, open(M + "/plate.json", "w"))
