"""Base colors for ground, rubble and frame: whatever makes our fire's light add up to the film's mean picture.
PYTHON shots/shopfire/paint.py FOLDER   (stills at 960x720 of the set built with `-- --grey`)"""
import glob, json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from veil import veil
E = dict(json.load(open(D + "/exposure.json")))
seen = []
for f in sorted(glob.glob(sys.argv[1] + "/0*.png")):
    raw = np.frombuffer(F.ffmpeg("-i", f, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(720, 960, 3)
    seen.append(F.undevelop(raw / 255, E[int(os.path.basename(f)[:4])], True))
ours = np.mean(seen, 0)
g = veil(ours)
ours = np.maximum(ours - g, ours * .25)
film = np.load(D + "/target.npy"); film = np.maximum(film - g, film * .15)
paint = np.clip(.3 * film / np.maximum(ours, 1e-3), .004, .92)
np.save(D + "/paint.npy", paint)
for y in (662, 675, 685, 700, 715): print(y, ours[y, 215].round(3), film[y, 215].round(3), paint[y, 215].round(2))
print("share at the limit", float((paint[669:, 60:430] >= .92).mean().round(3)))
