"""A brick tank full of water in a yard, with crates and planks in front of it. Its front wall is too weak for the water.
After a change: stoked set FOLDER"""
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

LAST = 120                      # frames, 24 a second
start(LAST)
yard = mat("Yard", (0.25, 0.24, 0.22), 0.6)
side = mat("Walls", (0.42, 0.40, 0.37), 0.85)
brick = mat("Brick", (0.30, 0.150, 0.105), 0.9)
pine = mat("Crates", (0.46, 0.29, 0.135), 0.7)
old = mat("Planks", (0.30, 0.21, 0.13), 0.75)

HALF, BACK, TOP, THICK = 1.7, 2.6, 1.75, 0.2     # of the tank inside: half its width, its depth; height of the front wall and its thickness
DEEP = 1.5                                       # meters of water in it
OPEN = 2.35                                      # half the width of the yard in front

box("Ground", (-OPEN - 0.4, -7.6, -0.5), (OPEN + 0.4, BACK + 0.4, 0), yard)
box("TankLeft", (-OPEN - 0.4, 0, 0), (-HALF, BACK + 0.4, TOP + 0.15), side)
box("TankRight", (HALF, 0, 0), (OPEN + 0.4, BACK + 0.4, TOP + 0.15), side)
box("TankBack", (-HALF, BACK, 0), (HALF, BACK + 0.4, TOP + 0.15), side)
box("KerbLeft", (-OPEN - 0.4, -7.6, 0), (-OPEN, 0, 0.55), side)
box("KerbRight", (OPEN, -7.6, 0), (OPEN + 0.4, 0, 0.35), side)

# The wall that gives way. It stands between the sides without touching them: only the ground holds it.
box("Wall", (-HALF + 0.004, 0.02, 0), (HALF - 0.004, 0.02 + THICK, TOP), brick)

# What the water picks up. Each is one closed box; what is drawn on it rides along (`riders` in the shot).
for i, (x, y, z, w, d, h, turn) in enumerate((
        (-1.25, -1.15, 0, 0.62, 0.62, 0.62, 8), (-0.5, -1.35, 0, 0.55, 0.55, 0.55, -12), (-0.9, -1.22, 0.622, 0.5, 0.5, 0.46, 24),
        (0.75, -1.5, 0, 0.7, 0.55, 0.5, -20), (1.45, -1.2, 0, 0.5, 0.5, 0.5, 12), (0.2, -2.9, 0, 0.58, 0.58, 0.58, 30))):
    a = math.radians(turn)
    # The boards of a crate, 2.5 cm proud of a box a little smaller.
    body = box(f"Crate.{i}", (x - w / 2 + 0.02, y - d / 2 + 0.02, z + 0.004), (x + w / 2 - 0.02, y + d / 2 - 0.02, z + h - 0.004), old)
    body.rotation_euler[2] = a
    at = lambda u, v: (x + u * math.cos(a) - v * math.sin(a), y + u * math.sin(a) + v * math.cos(a))
    boards = []
    t = 0.07
    for s in (-1, 1):
        for e in (-1, 1):
            boards.append(((s * (w / 2 - t / 2), e * (d / 2 - t / 2), h / 2), (t, t, h)))
            boards.append(((0, s * (d / 2 - 0.012), h / 2 + e * (h / 2 - t / 2)), (w - 2 * t, 0.024, t)))
            boards.append(((s * (w / 2 - 0.012), 0, h / 2 + e * (h / 2 - t / 2)), (0.024, d - 2 * t, t)))
            boards.append(((0, s * (d / 2 - t / 2), h / 2 + e * (h / 2 - 0.012)), (w - 2 * t, t, 0.024)))
            boards.append(((s * (w / 2 - t / 2), 0, h / 2 + e * (h / 2 - 0.012)), (t, d - 2 * t, 0.024)))
    # The panels behind them. All of a crate that is seen rides along; the box itself is only what falls and floats.
    boards.append(((0, 0, h / 2), (w - 0.04, d - 0.04, h - 0.04)))
    points, faces = [], []
    for (cx, cy, cz), (sx, sy, sz) in boards:
        k = len(points)
        for c in range(8):
            u, v = at(cx + (c & 1) * sx - sx / 2, cy + (c >> 1 & 1) * sy - sy / 2)
            points.append((u, v, z + cz + (c >> 2) * sz - sz / 2))
        faces += [tuple(k + j for j in f) for f in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))]
    mesh(f"Boards.{i}", points, faces, pine, ghost=True)
for i, (x, y, z, turn) in enumerate(((1.35, -2.75, 0, 80), (1.5, -2.7, 0.094, 86), (1.4, -2.75, 0.188, 77), (-1.55, -2.7, 0, 95), (-1.45, -2.8, 0.094, 88))):
    o = box(f"Plank.{i}", (x - 0.75, y - 0.11, z + 0.004), (x + 0.75, y + 0.11, z + 0.092), old)
    o.rotation_euler[2] = math.radians(turn)

# The water itself: this body turns into water at the start and is not drawn.
box("Water", (-HALF, 0.02 + THICK, 0), (HALF, BACK, DEEP), yard)

box("Earth", (-300, -300, -1.2), (300, 300, -0.45), mat("Earth", (0.15, 0.14, 0.09)))
for name, lo, hi in (("GrassRight", (OPEN + 0.4, -30), (40, 40)), ("GrassLeft", (-40, -30), (-OPEN - 0.4, 40)), ("GrassBack", (-OPEN - 0.4, BACK + 0.4), (OPEN + 0.4, 40))):
    ground(name, lo, hi, 0.2, [(0.085, 0.105, 0.04), (0.125, 0.135, 0.06), (0.165, 0.155, 0.085)], bump=0.05, patch=0.9).location.z = -0.02
ridge("Trees", 45, 6.0, 2.5, 5, 0.4, (0.050, 0.068, 0.032))
ridge("Hills", 900, 75, 40, 300, 6, (0.15, 0.19, 0.22), 0.05)

camera((3.9, -7.4, 2.5), (-0.1, -0.9, 0.45), 30)
sun((0.6, -0.55, 0.62), 3.3)
sky((0.60, 0.68, 0.78), (0.25, 0.38, 0.62))
save()
