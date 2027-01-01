"""A warehouse front on a yard, seen from the yard. After a change: stoked set FOLDER

The wall stands between steel posts and is made of blocks that touch face to face, so that `fracture` can cut and glue them."""
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

LAST = 120                      # frames, 24 a second
BAYS, BAY, HIGH, THICK, POST = 5, 4.0, 5.6, 0.24, 0.26
HALF = BAYS * BAY / 2

start(LAST)
brick = mat("Masonry", (0.40, 0.30, 0.24))
steel = mat("Steel", (0.16, 0.17, 0.18), 0.5, 0.6)
sheet = mat("Sheet", (0.33, 0.37, 0.38), 0.6, 0.3)
inner = mat("Inside", (0.20, 0.19, 0.18))
concrete = mat("Concrete", (0.36, 0.35, 0.33))

# The wall: its outer face is at y = 0, the yard and the camera are at y < 0.
for b in range(BAYS):
    x0, x1 = -HALF + b * BAY + POST / 2, -HALF + (b + 1) * BAY - POST / 2
    a, c = x0 + 0.85, x1 - 0.85
    box(f"Wall.{b}.low", (x0, 0, 0), (x1, THICK, 2.6), brick)
    box(f"Wall.{b}.left", (x0, 0, 2.6), (a, THICK, 4.0), brick)
    box(f"Wall.{b}.right", (c, 0, 2.6), (x1, THICK, 4.0), brick)
    box(f"Wall.{b}.top", (x0, 0, 4.0), (x1, THICK, HIGH), brick)
    # Window bars: they stand clear of the wall and go with it.
    for k in range(3):
        x = a + (c - a) * (k + 0.5) / 3
        box(f"Bar.{b}.{k}", (x - 0.03, 0.09, 2.6), (x + 0.03, 0.15, 4.0), steel)

for b in range(BAYS + 1):
    x = -HALF + b * BAY
    box(f"Post.{b}", (x - POST / 2, -0.03, 0), (x + POST / 2, THICK + 0.06, HIGH), steel)
box("Beam", (-HALF - 0.2, -0.05, HIGH + 0.01), (HALF + 0.2, 0.35, HIGH + 0.35), steel)
box("Roof", (-HALF - 0.4, -0.5, HIGH + 0.36), (HALF + 0.4, 12, HIGH + 0.48), sheet)
box("SideLeft", (-HALF - 0.4, 0, 0), (-HALF - 0.14, 12, HIGH + 0.35), sheet)
box("SideRight", (HALF + 0.14, 0, 0), (HALF + 0.4, 12, HIGH + 0.35), sheet)
box("Back", (-HALF - 0.4, 12, 0), (HALF + 0.4, 12.2, HIGH + 0.35), inner)
for i, (x, y, h) in enumerate(((-6.5, 7, 2.4), (-2.6, 9, 3.0), (3.0, 8, 2.2), (7.2, 7.5, 2.8))):
    box(f"Rack.{i}", (x - 1.1, y, 0), (x + 1.1, y + 1.2, h), inner)

# What pieces land on, and the painted yard just above it.
box("Ground", (-60, -60, -1), (60, 40, 0), concrete)
ground("Yard", (-34, -30), (34, -0.06), 0.12, [(0.215, 0.20, 0.175), (0.25, 0.235, 0.205), (0.285, 0.265, 0.23)], bump=0.012, patch=6)
for i, (x, y, w, h) in enumerate(((-32, 24, 15, 9), (-15, 34, 12, 12), (17, 28, 17, 10), (36, 20, 12, 7))):
    box(f"Far.{i}", (x, y, 0), (x + w, y + 10, h), mat(f"Far.{i}", (0.30 + 0.02 * i, 0.29, 0.28)))

camera((4.6, -14.0, 1.5), (-0.6, 0, 2.7), 27)
sun((0.75, -0.62, 0.62), 3.4)
sky((0.62, 0.68, 0.75), (0.24, 0.36, 0.58))
save()
