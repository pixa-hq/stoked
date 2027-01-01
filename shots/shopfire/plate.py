"""The clean picture, and what the set needs to know about the film.
PYTHON shots/shopfire/plate.py CLIP     (PYTHON: Blender's own; run after `stoked match camera`)

Writes into match/: plate.png + plate.json (what stays put, fire and smoke taken out), exposure.json
(how the camera closed down over the clip, read off the grey fascia), target.npy (mean scene light, to color the ground with),
clean.npy (the same without the lens's veil), late.npy (the end of the clip alone)
"""
import json, os, subprocess, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from veil import veil
W, H = 960, 720
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
film = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
light = np.stack([F.undevelop(f / 255, video=True) for f in film[:, 240:322, 30:410]]).mean((1, 2))
E = light.mean(1) / light[100:].mean()
json.dump([[i + 1, round(float(e), 3)] for i, e in enumerate(E)], open(D + "/exposure.json", "w"))
print("exposure", np.round(E[::12], 2))
mean = np.mean([F.undevelop(f / 255, e, True) for f, e in zip(film[::2], E[::2])], 0)
clean = mean.copy()
for _ in range(4):
    clean = np.maximum(mean - veil(clean), mean * .25)
np.save(D + "/target.npy", mean.astype(np.float32))
# The gaps between the rafters are plain only once the fire is up.
np.save(D + "/late.npy", np.mean([F.undevelop(f / 255, e, True) for f, e in zip(film[109:143:2], E[109:143:2])], 0).astype(np.float32))
np.save(D + "/clean.npy", clean.astype(np.float32))
F.write_png16(D + "/plate.png", clean / F.PLATE_SCALE)
F.write_png16(D + "/plate_view.png", F.develop(clean, video=True))
V = F.Footage(D + "/camera.json")
tan = [W / 2 / V.focal[0], H / 2 / V.focal[0]]
json.dump({"image": "plate.png", "frame": 1, "p": V.P[0].tolist(), "q": F.quat(V.R[0]).tolist(), "tan": tan, "center": [0, 0]}, open(D + "/plate.json", "w"))
