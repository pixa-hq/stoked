"""A flood let out of a tank at the top of the USGS debris-flow flume, seen from above where it reaches the concrete pad.
blender -b --factory-startup --python build_set.py -- set.blend

Meters. Water runs along +x; x = 0 is the channel's mouth, y = 0 its middle, z up. The camera comes from `stoked match` on the pad's painted
one-meter grid, moved into these coordinates. Published: channel 95 m long, 2 m wide, walls 1.2 m, 31 degrees; pad 2 degrees.
Set by hand: how the slope eases into the pad (EASE, FLAT), the tank (GATE), the banks beside the pad, the direction of the sun, where the tube and sticks lay.
"""
import json
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../../io/blender")
import footage  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
F = footage.Footage(os.path.join(HERE, "match", "camera.json"), look={"video": True})
PLATES = np.load(os.path.join(HERE, "match", "plates.npz"))
FRAMES = 420

PAD, SLOPE, LONG = math.radians(2.0), math.radians(31.0), 95.0
EASE = 12.0                  # radius of the bend between slope and pad, meters
FLAT = 3.0                   # the last meters of the channel lie as flat as the pad: the film shows them
GATE = float(os.environ.get("GATE", 2.2))    # how high the water stands behind the gate, meters; about 8 m3
HALF, WALL, THICK = 1.0, 1.2, 0.2

# ---- From the matched camera's world to ours: three crossings of the painted grid.
grid = np.array(json.load(open(os.path.join(HERE, "grid.json")))["homography"])


def crossing(gx, gy):
    q = grid @ [gx, gy, 1]
    return F.on_ground(q[0] / q[2], q[1] / q[2])


mouth, down, side = crossing(10, 4), crossing(2, 4), crossing(10, 6)
ex = footage.unit(down - mouth)
ey = footage.unit(side - mouth - ex * ((side - mouth) @ ex))
k = 8.0 / np.linalg.norm(down - mouth)
tip = np.array([[math.cos(PAD), 0, math.sin(PAD)], [0, 1, 0], [-math.sin(PAD), 0, math.cos(PAD)]])
turn = tip @ np.array([ex, ey, np.cross(ex, ey)])
F.P = (F.P - mouth) @ turn.T * k
F.R = np.einsum("ij,njk->nik", turn, F.R)
print("one meter of the grid is", round(1 / k, 4), "m in the match; two across:", round(float(np.linalg.norm(side - mouth)) * k, 3), "; camera at", F.P[0].round(2), "lens", F.focal[0])

# ---- The plate: the dry pad, before the water. Exposure is 1 there.
footage.write_png16(os.path.join(HERE, "match", "plate.png"), footage.undevelop(PLATES["dry"], **F.look) / footage.PLATE_SCALE)
w, h = F.clip_size
json.dump({"image": "plate.png", "p": F.P[0].tolist(), "q": footage.quat(F.R[0]).tolist(), "tan": [w / 2 / F.focal[0], h / 2 / F.focal[0]], "center": [0, 0], "frame": 1}, open(os.path.join(HERE, "match", "plate.json"), "w"))
F.start(w)
S.frame_start, S.frame_end = 1, FRAMES       # the camera stands still; it was matched on the first frames only


def floor(x):
    """Height of the channel's floor and of the pad along the middle."""
    a, b = -FLAT, -FLAT - EASE * (math.sin(SLOPE) - math.sin(PAD))
    if x >= a:
        return -x * math.tan(PAD)
    bend = lambda x: -a * math.tan(PAD) + EASE * (math.cos(PAD) - math.sqrt(1 - ((a - x) / EASE + math.sin(PAD)) ** 2))
    return bend(x) if x >= b else bend(b) + (b - x) * math.tan(SLOPE)


def add(name, verts, faces, m, ghost=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    if ghost:
        o["stoked_ignore"] = True
    S.collection.objects.link(o)
    return o


def paint(name, color, rough=0.8):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*color, 1), rough
    return m


CONCRETE = F.plate(shaded=True)
HIDDEN = paint("concrete out of view", (0.3, 0.3, 0.3))


def on_pad(px, py):
    return np.array(F.on_plane(px, py, (0, 0, 0), (math.sin(PAD), 0, math.cos(PAD))))


# ---- Pad and the ground beside it: one sheet. Beyond the concrete's edge the gravel lies higher, or the water would run on: in the film it stops there.
edge = np.array([on_pad(*p)[:2] for p in ((1337, 398), (1330, 330), (1290, 285), (1210, 205), (1110, 118), (1070, 92), (477, 85), (372, 98), (262, 126), (150, 145), (45, 178), (0, 186), (-250, 230), (-250, 1050), (900, 1050), (930, 905), (1040, 888), (1160, 862), (1290, 835), (1355, 812), (1352, 660), (1345, 625))])
X, Y = np.arange(-4.0, 14.01, 0.05), np.arange(-5.2, 5.61, 0.05)
gx, gy = np.meshgrid(X, Y)
at = np.stack([gx.ravel(), gy.ravel()], 1)
far, inside = np.full(len(at), 1e9), np.zeros(len(at), bool)
for a, b in zip(edge, np.roll(edge, -1, 0)):
    t = np.clip(((at - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    far = np.minimum(far, np.linalg.norm(at - a - t[:, None] * (b - a), axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        inside ^= ((a[1] > at[:, 1]) != (b[1] > at[:, 1])) & (at[:, 0] < (b[0] - a[0]) * (at[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
rng = np.random.default_rng(4)
lumps = np.zeros(gx.shape)
for n, much in ((9, .5), (23, .3), (61, .2)):
    r = rng.standard_normal((n, n))
    u, v = np.linspace(0, n - 1.001, len(Y)), np.linspace(0, n - 1.001, len(X))
    i, j, fu, fv = u.astype(int), v.astype(int), (u % 1)[:, None], v % 1
    lumps += much * ((r[i][:, j] * (1 - fv) + r[i][:, j + 1] * fv) * (1 - fu) + (r[i + 1][:, j] * (1 - fv) + r[i + 1][:, j + 1] * fv) * fu)
inside |= (abs(at[:, 1]) < HALF + THICK) & (at[:, 0] < 1)      # water comes out of the channel over no sill
bank = np.where(inside, 0, np.minimum(0.01 + 0.10 * far, 0.5) * (1 + 0.25 * lumps.ravel()))
uneven = 0.0015 * lumps.ravel() * (gx.ravel() > 0.3)        # a pad cast in slabs is not flat to the millimeter
z = -gx.ravel() * math.tan(PAD) + bank + uneven      # beside the channel the yard goes on as the pad lies
n = len(X)
faces = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(len(Y) - 1) for j in range(n - 1) if not (X[j + 1] <= 0.001 and abs(Y[i]) <= HALF + THICK)]
add("Pad", np.column_stack([at, z]), faces, CONCRETE)

# ---- The channel: floor and walls in long strips; what the camera sees wears the film.
xs = np.concatenate([np.arange(0, -14, -0.25), np.linspace(-14, -LONG * math.cos(SLOPE) + 1.0, 60)])
zs = np.array([floor(x) for x in xs])


def strip(name, y0, y1, up, mat, xs, zs):
    """A bar along the channel; `up`: its height above the floor at each place."""
    v, f = [], []
    for x, z0, u in zip(xs, zs, np.broadcast_to(up, len(xs))):
        v += [(x, y0, z0 - 0.3), (x, y1, z0 - 0.3), (x, y1, z0 + u), (x, y0, z0 + u)]
    for i in range(len(xs) - 1):
        f += [(4 * i + a, 4 * i + 4 + a, 4 * i + 4 + (a + 1) % 4, 4 * i + (a + 1) % 4) for a in range(4)]
    f += [(0, 1, 2, 3), tuple(4 * (len(xs) - 1) + a for a in (3, 2, 1, 0))]
    return add(name, v, f, mat)


cut = int((xs >= -4.0).sum())
for part, keep, m in (("near", slice(0, cut), CONCRETE), ("far", slice(cut - 1, None), HIDDEN)):
    x, z0 = xs[keep], zs[keep]
    strip(f"Channel floor {part}", -HALF - THICK, HALF + THICK, 0.0, m, x, z0)
    tall = np.where(x < -LONG * math.cos(SLOPE) + 9, 3.0, WALL)      # the tank's own walls are higher
    for name, s in (("left", 1), ("right", -1)):
        strip(f"Channel wall {name} {part}", *sorted((s * HALF, s * (HALF + THICK))), tall, m, x, z0)
end = xs[-1]
strip("Tank back", -HALF - THICK, HALF + THICK, 3.0, HIDDEN, [end, end - 0.3], [zs[-1], zs[-1]])

# ---- The water behind the gate: level on top, let go all at once.
gate = end + GATE / math.tan(SLOPE)
low, high = floor(gate), floor(gate) + GATE
wedge = [(gate, y, low) for y in (-HALF, HALF)] + [(gate, y, high) for y in (-HALF, HALF)] + [(end, y, high - 0.001) for y in (-HALF, HALF)]
add("Tank water", wedge, [(0, 1, 3, 2), (2, 3, 5, 4), (0, 4, 5, 1), (0, 2, 4), (1, 5, 3)], HIDDEN, True)
print("water behind the gate:", round(GATE ** 2 / math.tan(SLOPE) * HALF, 2), "m3; gate at x =", round(gate, 1), "end", round(end, 1))


# ---- What lay in the channel: a white tube and some sticks. The front picks them up. Where they lay is out of view: a guess.
def rod(name, x, y, turned, long, r, mat, n=16):
    c, s = math.cos(turned), math.sin(turned)
    v = [(e * long * c - r * math.cos(a) * s, e * long * s + r * math.cos(a) * c, r + r * math.sin(a)) for e in (-0.5, 0.5) for a in (2 * math.pi * i / n for i in range(n))]
    o = add(name, v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))], mat)
    o.location = (x, y, floor(x) + 0.004)
    return o


WHITE = paint("white plastic", (0.85, 0.9, 0.85), 0.4)
rod("Tube", -4.4, 0.05, math.radians(78), 1.05, 0.045, WHITE)
for i, (x, y, a) in enumerate(((-4.2, -0.75, 0.3), (-4.6, 0.8, 1.9), (-4.9, -0.4, 2.7), (-4.3, 0.55, 0.9), (-5.0, 0.3, 1.2))):
    rod(f"Stick.{i}", x, y, a, 0.16, 0.013, WHITE)

# ---- Light. Lit and shaded foam and concrete give the sky; the brightest places on the pad give the sun, four times as strong; the shadow of the channel's wall gives the direction.
sun = footage.unit(np.array([math.cos(math.radians(40)), math.sin(math.radians(40)), math.tan(math.radians(37))]))
F.lit = {"horizon": [0.40, 0.43, 0.51], "zenith": [0.40, 0.43, 0.51], "sun": {"toward": sun.tolist(), "strength": 8.2, "color": [1.0, 0.95, 0.87], "width_deg": 0.6}}
F.light()

# ---- The trees that shade the pad stand outside the picture. How much sun gets through is read off the clean pad, dry and wet, and hung up as leaves
# where the sun's rays come through: they throw the film's own patches of light on whatever we add. The film's ground has them already.
sunny = np.load(os.path.join(HERE, "match", "sunny.npy"))        # share of the sun, on the pad: rows y, columns x
info = json.load(open(os.path.join(HERE, "match", "sunny.json")))
AWAY, LEAF = 12.0, info["cell"] / 3
rng = np.random.default_rng(7)
v, f = [], []
for j, i in np.ndindex(sunny.shape):
    # As many of nine left out as light gets through, or the shade would be grainy.
    for a, b in np.array(list(np.ndindex(3, 3)))[rng.permutation(9)[int(9 * sunny[j, i] + rng.random()):]]:
        x, y = info["min"][0] + (3 * i + a) * LEAF, info["min"][1] + (3 * j + b) * LEAF
        base, s = np.array([x, y, floor(x)]) + sun * AWAY / sun[2], len(v)
        v += [base, base + (LEAF, 0, 0), base + (LEAF, LEAF, 0), base + (0, LEAF, 0)]
        f.append((s, s + 1, s + 2, s + 3))
add("Leaves", v, f, CONCRETE, True)
print(len(f), "leaves")
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
