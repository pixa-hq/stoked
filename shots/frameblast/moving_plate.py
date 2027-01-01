"""The backdrop, frame by frame: the film's own water jets and mist at the far left and right, for as long as no dust has
come there; then the last clean picture holds. Everything else is the still plate. Writes match/plate/plate_####.png (light / 8).
BLENDER_PYTHON shots/frameblast/moving_plate.py     after make_plate.py"""
import json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
W, H, N = 1920, 1080, 300
# How far the film's dust has come, read by eye: frame, column.
RIGHT = [(1, 1400), (90, 1430), (110, 1490), (130, 1590), (150, 1645), (180, 1660), (220, 1680), (240, 1715), (260, 1800), (280, 1850), (300, 1920)]
LEFT = [(1, 540), (110, 528), (125, 500), (130, 460), (140, 380), (150, 290), (160, 235), (180, 185), (200, 135), (240, 100), (280, 55), (300, 45)]
yy, xx = np.mgrid[0:H, 0:W] + .5
def L(x):
    v = F.undevelop(np.asarray(x) / 255, video=True)
    m = v.mean(-1, keepdims=True)
    return m + (v - m) * (1 - .75 * np.clip((np.min(x, -1, keepdims=True) - 225) / 20, 0, 1))
def mask(f):
    r, l = np.interp(f, *zip(*RIGHT)), np.interp(f, *zip(*LEFT))
    return np.maximum(np.clip((xx - r - 45) / 30, 0, 1), np.clip((l - 45 - xx) / 30, 0, 1)) * np.clip((yy - 440) / 8, 0, 1)
def write(job):
    f, pic = job
    F.write_png16(f"{D}/plate/plate_{f:04}.png", L(pic.astype(np.float32)) / F.PLATE_SCALE)
if __name__ == "__main__":
    os.makedirs(D + "/plate", exist_ok=True)
    clip = np.frombuffer(F.ffmpeg("-i", D + "/clip.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(-1, H, W, 3)
    still = np.load(D + "/clean.npy")
    held = still.copy()
    def jobs():
        global held
        for f in range(1, N + 1):
            k = mask(f)[..., None]
            held = held * (1 - k) + clip[f - 1] * k
            yield f, held.astype(np.float16)
    with ProcessPoolExecutor(4) as pool: list(pool.map(write, jobs()))
