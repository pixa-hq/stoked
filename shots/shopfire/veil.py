"""The light our renderer's lens spreads round bright things, `haze` included, so that it can be taken out of the film first."""
import os, sys
import numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../io/blender"))
from match import box, sample
HAZE, GLARE = 0.3, 0.4     # the film's lens is cleaner than the one the renderer copies; the same numbers are in shopfire.json


def veil(light, haze=HAZE):
    h, w = light.shape[:2]
    x = np.clip(light, 0, 20)
    g = x ** 3 / (x * x + 2.25)
    th, tw = -(-h // 6), -(-w // 6)
    p = np.pad(g, ((0, th * 6 - h), (0, tw * 6 - w), (0, 0)), "edge")
    t = p.reshape(th, 6, tw, 6, 3).mean((1, 3))
    wide, broad = box(t, max(2, th // 14)), box(t, max(3, th // 5))
    s = .07 * box(t, max(1, th // 60)) + .03 * (wide + broad) + .10 * t
    s = s + .03 * (haze - 1) * np.array([1.65, .90, .36]) * (1.4 * wide + broad + .2 * t.mean((0, 1))).mean(-1, keepdims=True)
    yy, xx = np.mgrid[0:h, 0:w]
    return GLARE * sample(s, np.clip((xx + .5) / 6 - .5, 0, tw - 1), np.clip((yy + .5) / 6 - .5, 0, th - 1))
