"""An open field, trees and hills behind it. After a change: stoked set FOLDER"""
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

LAST = 130                      # frames, 24 a second
start(LAST)
box("Ground", (-1500, -400, -5), (1500, 3000, -0.35), mat("Earth", (0.16, 0.15, 0.09)))
ground("Field", (-110, -152), (110, 170), 0.9, [(0.13, 0.15, 0.055), (0.20, 0.20, 0.085), (0.27, 0.235, 0.125)], bump=0.22, patch=22)
ridge("Trees", 260, 13, 5, 9, 1.6, (0.040, 0.056, 0.026))
ridge("Woods", 700, 34, 14, 60, 4, (0.075, 0.095, 0.080), 0.1)
ridge("Hills", 2300, 170, 90, 900, 14, (0.17, 0.215, 0.26), 0.05)

# The blast goes off at the middle of the set, x = y = 0.
camera((6, -135, 2.0), (3, 0, 25), 42)
sun((-0.75, -0.6, 0.55), 3.6)
sky((0.66, 0.71, 0.77), (0.28, 0.40, 0.60))
save()
