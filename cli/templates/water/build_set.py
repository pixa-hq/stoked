"""A concrete channel with blocks and posts in it; a wall of water stands behind a gate that is gone in frame 1.
After a change: stoked set FOLDER"""
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

LAST = 96                       # frames, 24 a second
start(LAST)
wet = mat("Concrete", (0.23, 0.225, 0.21), 0.55)
dry = mat("Walls", (0.36, 0.35, 0.33), 0.85)
stone = mat("Stone", (0.19, 0.18, 0.165), 0.6)
wood = mat("Wood", (0.21, 0.125, 0.07), 0.7)

HALF, LONG, WALL = 2.0, 9.0, 1.7
box("Bed", (-HALF - 0.4, -LONG / 2 - 4, -0.4), (HALF + 0.4, LONG / 2 + 0.4, 0), wet)
box("WallLeft", (-HALF - 0.4, -LONG / 2 - 4, 0), (-HALF, LONG / 2 + 0.4, WALL), dry)
# On the camera's side the wall is low in front of the gate, and water may spill over it onto the bank.
box("WallRight", (HALF, -LONG / 2 - 4, 0), (HALF + 0.4, 1.7, 0.62), dry)
box("GateRight", (HALF, 1.7, 0), (HALF + 0.4, LONG / 2 + 0.4, WALL), dry)
box("Back", (-HALF, LONG / 2, 0), (HALF, LONG / 2 + 0.4, WALL + 0.5), dry)
# What it runs into.
for i, (x, y, w, d, h, turn) in enumerate(((-0.95, -0.1, 0.62, 0.5, 0.55, 14), (0.75, -0.75, 0.75, 0.55, 0.42, -22), (-0.1, -2.1, 0.5, 0.6, 0.35, 35))):
    o = box(f"Block.{i}", (x - w / 2, y - d / 2, 0), (x + w / 2, y + d / 2, h), stone)
    o.rotation_euler[2] = math.radians(turn)
for i, x in enumerate((-1.45, -0.45, 0.45, 1.45)):
    box(f"Post.{i}", (x - 0.07, -1.55, 0), (x + 0.07, -1.41, 1.25), wood)

# The water itself: this body turns into water at the start and is not drawn.
box("Water", (-HALF, 1.7, 0), (HALF, LONG / 2, 1.55), wet)

box("BankBody", (HALF + 0.4, -14, -1.2), (16, 16, 0.47), dry)
ground("Bank", (HALF + 0.4, -14), (16, 16), 0.05, [(0.085, 0.105, 0.04), (0.125, 0.135, 0.06), (0.165, 0.155, 0.085)], bump=0.05, patch=0.7).location.z = 0.5
ridge("Trees", 60, 5.5, 2.5, 5, 0.4, (0.050, 0.068, 0.032))
ridge("Hills", 900, 75, 40, 300, 6, (0.15, 0.19, 0.22), 0.05)
box("Earth", (-300, -300, -1.2), (300, 300, -0.45), mat("Earth", (0.15, 0.14, 0.09)))

camera((3.7, -6.2, 2.1), (-0.25, 0.1, 0.45), 32)
sun((0.55, 0.45, 0.62), 3.3)
sky((0.60, 0.68, 0.78), (0.25, 0.38, 0.62))
save()
