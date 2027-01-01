"""A small brick workshop at dusk, open inside, with a door, two windows and a hole in the roof. After a change: stoked set FOLDER"""
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

LAST = 120                      # frames, 24 a second
start(LAST)
brick = mat("Brick", (0.30, 0.15, 0.105))
trim = mat("Trim", (0.33, 0.31, 0.28))
roof = mat("Roof", (0.075, 0.072, 0.075), 0.7)
char = mat("Char", (0.035, 0.031, 0.029), 1.0)

W, D, H, T = 3.4, 4.6, 3.0, 0.3   # half the width, depth, height, thickness of the walls; the front is at y = 0
OPEN = [(-2.45, -1.15, 0.95, 2.25), (-0.55, 0.55, 0.0, 2.25), (1.15, 2.45, 0.95, 2.25)]   # x from, x to, z from, z to
x = -W
for i, (a, b, lo, hi) in enumerate(OPEN):
    box(f"Front.{i}", (x, 0, 0), (a, T, H), brick)
    if lo > 0:
        box(f"Sill.{i}", (a, 0, 0), (b, T, lo - 0.08), brick)
        box(f"Ledge.{i}", (a - 0.06, -0.07, lo - 0.08), (b + 0.06, T, lo), trim)
    box(f"Lintel.{i}", (a - 0.1, -0.03, hi), (b + 0.1, T, hi + 0.2), trim)
    box(f"Head.{i}", (a, 0, hi + 0.2), (b, T, H), brick)
    x = b
box("Front.3", (x, 0, 0), (W, T, H), brick)
box("Left", (-W, T, 0), (-W + T, D, H), brick)
box("Right", (W - T, T, 0), (W, D, H), brick)
box("Back", (-W + T, D - T, 0), (W - T, D, H), brick)
# A flat roof with a burnt-through hole on the right.
HOLE = (0.4, 2.3, 1.3, 3.2)
box("Roof.left", (-W - 0.15, -0.18, H), (HOLE[0], D + 0.15, H + 0.16), roof)
box("Roof.right", (HOLE[1], -0.18, H), (W + 0.15, D + 0.15, H + 0.16), roof)
box("Roof.front", (HOLE[0], -0.18, H), (HOLE[1], HOLE[2], H + 0.16), roof)
box("Roof.back", (HOLE[0], HOLE[3], H), (HOLE[1], D + 0.15, H + 0.16), roof)
for i, (a, b, y, z) in enumerate(((-2.7, -1.5, 2.6, 0.8), (-0.4, 0.9, 3.0, 0.6), (1.2, 2.6, 2.4, 0.9))):
    box(f"Burning.{i}", (a, y, 0), (b, y + 0.7, z), char)

box("Ground", (-300, -300, -1), (300, 300, -0.02), mat("Earth", (0.09, 0.085, 0.075)))
ground("Yard", (-16, -13), (16, -0.02), 0.09, [(0.075, 0.072, 0.066), (0.13, 0.12, 0.105), (0.17, 0.155, 0.13)], bump=0.015, patch=2.2)
ridge("Trees", 75, 7, 3, 7, 0.5, (0.030, 0.034, 0.026))
for i, (x, y, w, h) in enumerate(((-34, 38, 20, 8), (-9, 52, 16, 6.5), (12, 44, 24, 9.5))):
    box(f"Far.{i}", (x, y, 0), (x + w, y + 10, h), mat(f"Far.{i}", (0.10, 0.10, 0.105)))

camera((-3.6, -10.2, 1.6), (0.25, 1.0, 2.75), 28)
# Dusk: what light there is comes from the sky; the fire does the rest.
sky((0.30, 0.25, 0.25), (0.075, 0.105, 0.19))
save()
