"""The shop front, built on the film. blender -b --factory-startup --python shots/shopfire/build_set.py
Real geometry: ground, rubble in the doorway, the left door reveal, the walls and the burning room behind them.
Footage: the front itself with its openings cut out, the roof edge, the tripod, the planter, the wall at the right.
The front is the plane y = 0, meters, door at the origin, camera 13.3 m out along -Y.
"""
import json, os, sys
import bpy
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D + "/../../io/blender")
from footage import Footage, rays
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage(D + "/match/camera.json")
F.start(1280)
S = bpy.context.scene
W, H = 960, 720
target = np.load(D + "/match/clean.npy")
film = np.load(D + "/match/target.npy")
px, py = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)


def inside(poly):
    q, hit = np.array(poly, float), np.zeros((H, W), bool)
    for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
        if y0 != y1:
            hit ^= ((py >= min(y0, y1)) & (py < max(y0, y1))) & (px < x0 + (py - y0) * (x1 - x0) / (y1 - y0))
    return hit


# ---- What is what in the picture.
sky = inside([(-1, -1), (869, -1), (869, 4), (811, 122.5), (700, 125), (600, 125.5), (500, 128.5), (400, 132), (300, 133.5), (200, 135), (100, 135), (22, 137), (22, 143), (-1, 143)])
door = inside([(133.5, 458), (305, 457), (305.5, 669), (131, 669)])
left_pane = inside([(313, 386), (415, 384), (415, 587), (312.5, 587)])
right_pane = inside([(419, 384), (522, 384), (523.5, 587), (419, 587)])
bright = film.max(-1)
# Rubble and the strip of ground the fire lights: dark against the fire.
row = np.clip(np.arange(W), 0, W - 1)
pile = door & (py > 640) & (film[..., 1] < 0.75)
for x in range(130, 306):          # solid from the top of the pile down
    ys = np.flatnonzero(pile[:, x])
    runs = [y for y in ys if y >= 652]
    if runs: pile[runs[0]:669, x] = door[runs[0]:669, x]
    pile[:runs[0] if runs else 669, x] = False
black = left_pane & (((px > 316) & (px < 331) & (py > 561) & (py < 584)) | ((px > 385) & (py > 577) & (film[..., 1] < 0.5)))
# Behind the tripod only what is plainly fire is an opening: two gaps between the rafters, the strip beside the post.
late = np.load(D + "/match/late.npy") if os.path.exists(D + "/match/late.npy") else film
gaps = right_pane & (((py < 446) & (late[..., 0] > 0.55)) | ((px < 436) & (py > 518) & (late[..., 0] > 0.8)))
for _ in range(1):                 # the bright rim round the gaps is fire too
    g = gaps.copy(); g[1:] |= gaps[:-1]; g[:-1] |= gaps[1:]; g[:, 1:] |= gaps[:, :-1]; g[:, :-1] |= gaps[:, 1:]; gaps = g & right_pane
hole = (door & ~pile) | (left_pane & ~black) | gaps
ground = ((py >= 669) & (px > 40) & (px < 430)) & ~pile
reveal = (px >= 127) & (px < 133.5) & (py > 459) & (py < 668)
card = ~(sky | hole | ground | pile | reveal | door)

# Beside the openings the film's pixels are half fire. Give them the darkest color within three pixels that is not.
from footage import write_png16, PLATE_SCALE
grown = hole | pile | reveal | sky | door
for _ in range(2):
    g = grown.copy(); g[1:] |= grown[:-1]; g[:-1] |= grown[1:]; g[:, 1:] |= grown[:, :-1]; g[:, :-1] |= grown[:, 1:]; grown = g
rim = grown & card & ~(ground | (py < 150))
clean = target.copy()
for y, x in zip(*np.nonzero(rim)):
    a, b = slice(max(0, y - 3), y + 4), slice(max(0, x - 3), x + 4)
    near = target[a, b][card[a, b]]
    clean[y, x] = near[near.sum(-1).argmin()]
clean[hole | door] = (.012, .008, .007)     # never the fire itself, not even where an edge is smoothed
write_png16(D + "/match/plate.png", clean / PLATE_SCALE)


# ---- Meshes from pixels.
def sheet(name, mask, where, material=None, colors=None, ignore=False):
    """A mesh with one face per picked pixel; `where` gives the world point of each pixel corner."""
    ys, xs = np.nonzero(mask)
    ids = np.stack([ys * (W + 1) + xs, (ys + 1) * (W + 1) + xs, (ys + 1) * (W + 1) + xs + 1, ys * (W + 1) + xs + 1], -1)
    used, faces = np.unique(ids, return_inverse=True)
    cy, cx = np.divmod(used, W + 1)
    points = where(cx.astype(float), cy.astype(float))
    me = bpy.data.meshes.new(name)
    me.from_pydata(points.tolist(), [], faces.reshape(-1, 4).tolist())
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    if colors is not None:
        # Corner color: mean of the picked pixels round it.
        pad, m = np.zeros((H + 1, W + 1, 3)), np.zeros((H + 1, W + 1, 1))
        for a in (0, 1):
            for b in (0, 1):
                pad[a:H + a, b:W + b] += colors * mask[..., None]; m[a:H + a, b:W + b] += mask[..., None]
        c = (pad / np.maximum(m, 1))[cy, cx]
        at = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1))], 1).ravel())
    me.materials.append(material)
    if ignore: o["stoked_ignore"] = True
    return o


def rows(name, mask, where):
    """The same for footage, which needs no colors: one face per run of picked pixels."""
    points, faces = [], []
    for y in range(H):
        e = np.flatnonzero(np.diff(np.concatenate([[0], mask[y].astype(int), [0]])))
        for a, b in e.reshape(-1, 2):
            faces.append([len(points) + i for i in range(4)])
            points += [(a, y), (a, y + 1), (b, y + 1), (b, y)]
    q = np.array(points, float)
    me = bpy.data.meshes.new(name)
    me.from_pydata(where(q[:, 0], q[:, 1]).tolist(), [], faces)
    me.materials.append(F.plate())
    o = bpy.data.objects.new(name, me)
    o["stoked_ignore"] = True
    S.collection.objects.link(o)


def plane(point, normal):
    n, eye, R, f = np.array(normal, float), F.P[0], F.R[0], F.focal[0]
    def where(x, y):
        d = rays(np.stack([x, y], -1), f, F.center) @ R.T
        return eye + d * (((np.array(point, float) - eye) @ n) / (d @ n))[:, None]
    return where


def mat(name, color, rough=.9, paint=False):
    m = bpy.data.materials.new(name)
    if m.node_tree is None: m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if paint:
        a = m.node_tree.nodes.new("ShaderNodeAttribute"); a.attribute_name = "paint"
        m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def box(name, lo, hi, m, ignore=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=[(a + b) / 2 for a, b in zip(lo, hi)])
    o = bpy.context.object
    o.name, o.scale = name, [b - a for a, b in zip(lo, hi)]
    o.data.materials.append(m)
    if ignore: o["stoked_ignore"] = True


rows("Front", card, plane((0, 0, 0), (0, -1, 0)))
# Base colors that make the fire's light give the film's mean picture: written by paint.py, grey until then.
file = D + "/match/paint.npy"
colors = np.load(file) if os.path.exists(file) and "--grey" not in sys.argv else np.full((H, W, 3), .3)
wet = mat("Wet ground", (1, 1, 1), .95, True)
sheet("Ground", ground, plane((0, 0, 0), (0, 0, 1)), wet, colors)
sheet("Rubble", pile, plane((0, 0, 0), (0, -.35, 1)), wet, colors)
sheet("Reveal", reveal, plane((-.856, 0, 0), (1, 0, 0)), mat("Frame", (.010, .006, .004), .95))
soot, char = mat("Soot", (.002, .002, .002)), mat("Char", (.004, .004, .004))
# The walls that keep the fire in, just behind the picture of them. Door 1.70 x 2.09 m, window 3.18 x 1.97 m, sill at 0.79 m;
# the holes are a little larger than that, so that their lit edges do not show round the picture.
for n, lo, hi in (("Left", (-7, .16, 0), (-.93, .34, 5.35)), ("Mid", (.875, .03, 0), (.905, .3, 2.85)), ("Under", (.875, .03, 0), (4.2, .3, .70)), ("Right", (4.2, .03, 0), (10, .3, 5.35)),
                  ("OverDoor", (-.93, .03, 2.17), (.905, .3, 5.35)), ("OverWindow", (.875, .03, 2.85), (4.2, .3, 5.35))):
    box("Wall" + n, lo, hi, soot)
box("Floor", (-3.2, .02, -.1), (6.2, 6, 0), char)
box("RoomLeft", (-1.5, .34, 0), (-1.3, 5, 3), char)
box("RoomRight", (5.2, .34, 0), (5.4, 5, 3), char)
box("RoomBack", (-1.5, 4.8, 0), (5.4, 5, 3), char)
box("Ceiling", (-1.5, .34, 2.95), (5.4, 5, 3.1), char)
w = bpy.data.worlds.new("Night"); S.world = w
if w.node_tree is None: w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
# Floodlights of the fire trucks, on the side of the smoke that faces us. They stand on the ground, so the front shades the foot of the smoke.
for name, at, watts, color in (("Flood", (6, -16, 0.2), float(os.environ.get("FLOOD", 16000)), (1, .58, .56)),):
    l = bpy.data.lights.new(name, "POINT"); l.energy, l.color, l.shadow_soft_size = watts, color, 2
    o = bpy.data.objects.new(name, l); o.location = at; S.collection.objects.link(o)
bpy.ops.wm.save_as_mainfile(filepath=D + "/set.blend")
view = np.zeros((H, W, 3))
for m, c in ((card, (.3, .3, .3)), (hole, (1, .5, 0)), (ground, (0, .6, 0)), (pile, (.8, .8, 0)), (reveal, (0, .5, 1)), (sky, (0, 0, .4))): view[m] = c
write_png16(D + "/match/parts.png", view * .6 + .4 * np.clip(target, 0, 1) ** .45)
