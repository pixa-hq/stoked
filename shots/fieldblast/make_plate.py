"""Clean plate and front layer (tree and grass with soft edges) from the footage itself.
BLENDER_PYTHON shots/fieldblast/make_plate.py        after `stoked match camera ... --out shots/fieldblast/match`
Writes match/plate.png, plate.json, front.npz and check pictures."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
W, H = 1920, 1080
clip = np.frombuffer(F.ffmpeg("-i", D + "/clip.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(-1, H, W, 3)
yy, xx = np.mgrid[0:H, 0:W] + .5
smooth = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
img = np.median(clip[:3], 0).astype(float)
# The tree with sky behind its right half: only the last frames show it, when the smoke has thinned.
late = np.median(clip[-6:], 0).astype(float)
k = (smooth(795, 812, xx) * (1 - smooth(862, 880, xx)) * smooth(545, 555, yy))[..., None]
tree = img * (1 - k) + late * k
# ---- What is behind the tree and the first black dome.
clean = img.copy()
lo, hi = 733, 906
for j in range(530, 640):                      # sky, blended across; from above the trees near the horizon
    q = min(j, 598)
    a, b = img[q - 2:q + 3, lo - 14:lo - 2].reshape(-1, 3).mean(0), img[q - 2:q + 3, hi + 2:hi + 14].reshape(-1, 3).mean(0)
    t = ((np.arange(lo, hi) - lo) / (hi - lo))[:, None]
    clean[j, lo:hi] = a * (1 - t) + b * t
i = np.arange(lo, hi)
turn = np.abs((i - hi) % (2 * 84) - 84)       # far trees and the brown field: mirrored to and fro from the right
part = img[606:712, hi + 84 - turn]
top = smooth(606, 612, yy[606:712, lo:hi])[..., None]
hem = (smooth(lo, lo + 14, xx[606:712, lo:hi]) * smooth(hi, hi - 1, xx[606:712, lo:hi]))[..., None]
clean[606:712, lo:hi] = (clean[606:712, lo:hi] * (1 - top) + part * top) * hem + img[606:712, lo:hi] * (1 - hem)
# ---- Tree: seen before bright sky and before black smoke, so what it hides can be solved for.
def L(x):
    """Light behind a screen color. Where the film is burnt out its hue is a rounding error, but it would tint thin smoke: take it out."""
    v = F.undevelop(np.asarray(x) / 255)
    v = np.where(v > 1.8, 1.8 + 1.5 * np.tanh((v - 1.8) / 1.8), v)       # the last few levels before white would need five times the light
    m = v.mean(-1, keepdims=True)
    v = m + (v - m) * (1 - .65 * np.clip((m - .8) / .4, 0, 1))      # pale blue sky: the same, but little enough not to be missed
    return m + (v - m) * (1 - .9 * np.clip((np.min(x, -1, keepdims=True) - 238) / 8, 0, 1))
mean = lambda x: x.mean(-1)
early = clip[5:22].astype(float)
pick = np.argsort(early.mean(-1), 0)[:5]
black = np.take_along_axis(early, pick[..., None], 0).mean(0)
BLACK = np.array([23, 22, 25.])
A, B, S, K = L(tree), L(black), L(clean), L(BLACK)
# The sky was hazier when the right half was seen clear: its light then is the brightest nearby.
wide = np.stack([np.roll(mean(A), (dy, dx), (0, 1)) for dy in range(-12, 13, 4) for dx in range(-12, 13, 4)]).max(0)
wide = np.stack([np.roll(wide, (dy, dx), (0, 1)) for dy in range(-8, 9, 4) for dx in range(-8, 9, 4)]).mean(0)
both = np.clip(1 - mean(A - B) / np.maximum(.93 * wide - K.mean(), .05), 0, 1)
leaf = L(np.array([88, 80, 52.]))
light_key = np.clip((mean(S) - mean(A)) / (mean(S) - leaf.mean()), 0, 1)
dark_key = np.clip((mean(B) - K.mean()) / (leaf.mean() - K.mean()), 0, 1)
above = 1 - smooth(622, 630, yy)
right = smooth(775, 800, xx)
right_low = smooth(772, 790, xx)
cover = above * (light_key * (1 - right) + np.maximum(both, 0) * right) + (1 - above) * ((1 - right_low) + right_low * dark_key)
cover = np.where((xx > 733) & (xx < 868) & (yy > 545), cover, 0) * (1 - smooth(846, 862, xx)) * smooth(733, 742, xx)
cover = np.clip((cover - .08) / .92, 0, 1)
high = (1 - smooth(566, 580, yy)) * smooth(806, 814, xx)
cover = cover * (1 - high) + high * np.clip(cover * 2 - 1, 0, 1)
fore = np.where((above * (1 - right) > .5)[..., None], (A - (1 - cover[..., None]) * S) / np.maximum(cover, .15)[..., None], (B - (1 - cover[..., None]) * K) / np.maximum(cover, .15)[..., None])
fore = np.where((cover < .15)[..., None], leaf * .6, np.clip(fore, .25 * leaf, 3 * leaf))
left = 1 - smooth(790, 800, xx)[..., None]
fore = fore * (1 - left) + left * leaf / leaf.mean() * np.clip(mean(fore), .4 * leaf.mean(), 2.5 * leaf.mean())[..., None]
# Trunk and boughs are as dark as the smoke; what gives them away is being darker than what is around them later on.
around = np.stack([np.roll(mean(A), (dy, dx), (0, 1)) for dy in (-4, 0, 4) for dx in range(-12, 13, 3)]).mean(0)
bough = np.clip((around - mean(A)) / around * 2.2 - .15, 0, 1) * (1 - above) * right_low * (1 - smooth(816, 834, xx)) * (yy < 696)
fore = fore * (1 - bough[..., None]) + np.minimum(A, leaf * .5) * bough[..., None]
cover = np.maximum(cover, bough)
low_left = ((1 - above) * (1 - right_low))[..., None]
fore = np.clip(fore * (1 - low_left) + A * low_left, L(np.array([25, 22, 18.])), L(np.array([165, 160, 130.])))
# ---- Grass in front: everything below the crest.
crest = np.interp(np.arange(W) + .5, [0, 700, 750, 790, 850, 885, 920, 960, 1010, 1100, W], [H, 704, 698, 693, 691, 690, 689, 686, 684, 690, H])
g = smooth(-1.5, 1.5, yy - crest[None])
# Left of the big tree the whole hedge stands in front of the blast.
g = np.maximum(g, smooth(626, 632, yy) * (1 - smooth(733, 742, xx)))
seen = L(np.median(clip[-6:], 0))
part = np.clip(g / np.maximum(np.maximum(cover, g), 1e-6), 0, 1)[..., None]      # a half covered pixel shows whole grass, not half black
fore = fore * (1 - part) + np.where(np.isfinite(seen), seen, 0) * part
cover = np.maximum(cover, g)
F.write_png16(D + "/plate.png", S / F.PLATE_SCALE)
C = json.load(open(D + "/camera.json"))
f = C["focal_px"]
json.dump({"image": "plate.png", "p": C["poses"][0]["p"], "q": C["poses"][0]["q"], "tan": [W / 2 / f, H / 2 / f], "center": [0, 0], "frame": 1}, open(D + "/plate.json", "w"))
np.savez_compressed(D + "/front.npz", light=fore.astype(np.float32), cover=cover.astype(np.float32))
print("sky light", S[400, 870], "black wants", K)
box = np.s_[500:720, 700:1000]
c = cover[..., None]
show = [tree, clean, F.develop(fore * c + L(clean) * (1 - c)) * 255, F.develop(fore * c + K * (1 - c)) * 255, black, np.repeat(c, 3, -1) * 255]
out = np.concatenate([np.concatenate([s[box] for s in show[i:i + 3]], 1) for i in (0, 3)], 0)
F.ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out.shape[1]}x{out.shape[0]}", "-i", "-", "-vf", "scale=iw*2:-1:flags=neighbor", D + "/front_view.png", data=np.clip(out, 0, 255).astype(np.uint8).tobytes())
