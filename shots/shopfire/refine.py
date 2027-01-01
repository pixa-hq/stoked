"""Second pass over what stands still. PYTHON shots/shopfire/refine.py CLIP   (our clip, 960x720, 144 frames; then build_set.py again)
How much our own fire and lens add to the footage and the ground is only known once it burns. Whatever our clip has too much of,
on average over the clip, is taken off the plate and the base colors. Fire and smoke themselves are left alone."""
import json, os, subprocess, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
import footage as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from veil import veil
E = [e for _, e in json.load(open(D + "/exposure.json"))]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
ours = np.mean([F.undevelop(f / 255, e, True) for f, e in zip(np.frombuffer(raw, np.uint8).reshape(-1, 720, 960, 3)[::4], E[::4])], 0)
film, clean, paint = (np.load(D + f"/{n}.npy") for n in ("target", "clean", "paint"))
off = film - ours
np.save(D + "/clean.npy", np.clip(clean + off, 0, None).astype(np.float32))
lens = veil(ours)                          # both pictures without the glow round the fire: what is left is what the ground sends back
back = lambda x: np.maximum(x - lens, x * .15)
np.save(D + "/paint.npy", np.clip(paint * np.clip(back(film) / np.maximum(back(ours), 1e-3), .1, 4), .003, .92))
print("mean miss before", np.abs(off[150:, :]).mean((0, 1)).round(4))
