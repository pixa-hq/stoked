"""Turn and shift the matched camera so that the building's near corner is the origin, its long front runs along +X, its short
front along +Y, and the ground (8 m below the slab the camera was matched to) is z = 0. Charge boxes are square to the world, so the
building has to be too. Run once after `stoked match camera`."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match")
sys.path.insert(0, D + "/../../../io/blender")
from footage import Footage, matrix, quat
F = Footage(D + "/camera.json")
if F.info.get("aligned"): raise SystemExit("already aligned")
c, far = F.on_ground(841, 853), F.on_ground(1421, 695)
u = (far - c) / np.linalg.norm(far - c)
R = np.array([[u[0], u[1], 0], [-u[1], u[0], 0], [0, 0, 1]])
for p in F.info["poses"]:
    p["q"], p["p"] = [float(x) for x in quat(R @ matrix(p["q"]))], [float(x) for x in R @ (np.array(p["p"]) - c) + [0, 0, 8.0]]
F.info["aligned"] = True
json.dump(F.info, open(D + "/camera.json", "w"))
