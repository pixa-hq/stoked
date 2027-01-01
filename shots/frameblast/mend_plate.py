"""Behind the building the film never shows the wood: continue it from the strip just right of the building. Run after make_plate.py and moving_plate.py."""
import glob, os, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)) + "/match"; W, H = 1920, 1080
def read(p): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], capture_output=True, check=True).stdout, np.uint16).reshape(H, W, 3).copy()
def write(p, a): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}", "-i", "-", "-pix_fmt", "rgb48be", p], input=a.tobytes(), check=True)
if not os.path.exists(D + "/plate_first.png"): os.rename(D + "/plate.png", D + "/plate_first.png")
a = read(D + "/plate_first.png"); new = a.astype(np.float64)
line = lambda x: 452 - 0.024 * (x - 880)          # the tops of the trees
X0, X1, S0, S1, Y1 = 760, 1318, 1318, 1436, 532
for x in range(X0, X1):
    d = (X1 - x) % (2 * (S1 - S0)); s = S0 + (d if d < S1 - S0 else 2 * (S1 - S0) - d - 1); lift = int(round(line(s) - line(x)))
    side = min(1, (x - X0) / 60)
    for y in range(int(line(x)) - 8, Y1 + 12):
        k = side * min(1, max(0, (Y1 + 12 - y) / 24)) * min(1, (y - line(x) + 9) / 5)
        new[y, x] = (1 - k) * new[y, x] + k * a[min(max(y + lift, 0), H - 1), s]
new = new.round().astype(np.uint16); write(D + "/plate.png", new)
box = (slice(430, 560), slice(X0, X1))
def one(p): b = read(p); b[box] = new[box]; write(p, b)
with ThreadPoolExecutor(6) as pool: list(pool.map(one, sorted(glob.glob(D + "/plate/plate_*.png"))))
