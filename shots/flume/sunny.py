"""Clean pictures of the pad, and how much sun reaches each place on it: from the wet pad at the end (silty water of one even color) and, where it
stayed dry, from the start.   python sunny.py film.mp4: writes match/plates.npz, match/sunny.npy and .json. Run it after `stoked match camera`."""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../io/blender")
import footage
H = np.array(json.load(open(os.path.join(HERE, "grid.json")))["homography"])


def clip(frames):
    pick = "+".join(f"eq(n\\,{k - 1})" for k in frames)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-vf", f"select={pick}", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.median(np.frombuffer(raw, np.uint8).reshape(len(frames), 920, 1616, 3) / 255.0, 0)


dry, wet = clip([1, 2]), clip(range(340, 421, 8))
np.savez_compressed(os.path.join(HERE, "match", "plates.npz"), dry=dry, wet=wet)
c = 0.15
X, Y = np.arange(-3.5, 13.5, c), np.arange(-5.2, 5.2, c)
gx, gy = np.meshgrid(X, Y)
q = np.stack([10 - gx, gy + 4, np.ones_like(gx)], -1) @ H.T
u, v = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]


def at(p):
    L, out = footage.undevelop(p, video=True).mean(-1), np.full(gx.shape, np.nan)
    for j, i in np.ndindex(gx.shape):
        a, b = int(u[j, i]), int(v[j, i])
        if 8 <= a < 1608 and 8 <= b < 912:
            out[j, i] = np.median(L[b - 7:b + 8, a - 7:a + 8])
    return out


def smooth(m, r):
    k = np.exp(-np.arange(-int(3 * r), int(3 * r) + 1) ** 2 / 2 / r ** 2)
    ok = np.isfinite(m)
    a, b = np.where(ok, m, 0), ok.astype(float)
    for ax in (0, 1):
        a, b = (np.apply_along_axis(lambda z: np.convolve(z, k, "same"), ax, z) for z in (a, b))
    return np.where(b > 1e-6, a / np.maximum(b, 1e-9), np.nan)


d, w = at(dry), at(wet) / 1.8                           # the camera had opened up by 1.8
stays_dry = (w > 0.68 * d) & (d > 0.2)                  # as bright as before: no water got there
channel = (gx < 0.4) & (abs(gy) < 1.15)                 # there the wall shades, and it stands in the set
# Light that falls there, 1 lights white foam fully white: silty water gives back an eighth of it, dry concrete half. Foam passing by is as bright as that says.
light = np.where(stays_dry, 2.0 * d, 7.5 * w)
SKY, SUN = 0.44, 1.4                                   # as in build_set.py; in the channel foam in the sun is 0.43 brighter than in the wall's shade
light[channel | ((gx < 2.5) & (abs(gy) < 1.3))] = SKY + 0.31 * SUN     # foam is as bright just past the mouth as before it, and the wet pad there never comes clear
m = np.clip((np.where(np.isfinite(light), smooth(light, 0.7), 1.0) - SKY) / SUN, 0, 1)
np.save(os.path.join(HERE, "match", "sunny.npy"), m.astype("f4"))
json.dump({"min": [float(X[0]), float(Y[0])], "cell": c}, open(os.path.join(HERE, "match", "sunny.json"), "w"))
print("share of sun, 5 to 95 percent of places:", np.percentile(m, [5, 25, 50, 75, 95]).round(2))
