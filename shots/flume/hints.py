"""Lines of the painted one-meter grid as hints for `stoked match camera`: writes hints.json from grid.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); H = np.array(json.load(open(os.path.join(HERE, "grid.json")))["homography"])
def p(x, y): q = H @ [x, y, 1]; return [round(float(v), 1) for v in q[:2] / q[2]]
json.dump({"frame": 1, "level": [[p(0, j) + p(8, j) for j in (1, 2, 5, 6)], [p(i, 1) + p(i, 6) for i in (0, 1, 2, 3, 6, 7)]], "square": True, "size": {"a": p(0, 1), "b": p(7, 1), "meters": 7.0}}, open(os.path.join(HERE, "hints.json"), "w"), indent=1)
