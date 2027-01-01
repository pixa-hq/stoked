"""NASA's T-Tower at the moment before its fall, built on the clip named in REFERENCE.md.
Blender -b --factory-startup --python shots/ttower/build_set.py      (after clean_plate.py; writes set.blend)

Everything is placed by its pixel in frame 1, `P(px, py, y)`: y is the distance behind the row of containers, meters.
Tower/*  what breaks and falls. Chord, Post, Cross, Panel, Nest and Tarp are drawn as they are: real members of the crossbeam, sheets of the
         core's cladding, a bird's nest on the crossbeam. Core, Leg and Deck are plain blocks that carry parts of Look and are not drawn.
Look/*   finer steel. Core*, Leg*Rung and Deck*Edge ride on one block; the rest are skins: every bar bends with the pieces it hangs on, and tears off.
The base, the containers and the ground are the footage itself on real shapes, so dust can hide behind and run over them.
"""
import json, math, os, random, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../../io/blender", H]
from footage import Footage, read_png16, PLATE_SCALE
random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage(H + "/match/camera.json"); F.start(1920); F.light()
S = bpy.context.scene
YF, YB = 8.0, 16.0                                         # front and back of the upper tower
P = lambda px, py, y=YF: Vector(F.on_plane(px, py, (0, y, 0), (0, 1, 0), 1))
picture = F.picture(1)


def group(name):
    o = bpy.data.objects.new(name, None); S.collection.objects.link(o); return o


TOWER, LOOK, SITE = group("Tower"), group("Look"), group("Site")


def material(name, color, rough=.85, painted=False):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    if painted:
        a = m.node_tree.nodes.new("ShaderNodeAttribute"); a.attribute_name = "paint"; m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


PAINT, PLAIN = material("Painted", (1, 1, 1), .9, True), material("Block", (.2, .2, .2))


def mesh(name, v, f, m, parent, colors=None, ghost=False):
    v = [Vector(p) for p in v]; c = sum(v, Vector()) / len(v)
    me = bpy.data.meshes.new(name); me.from_pydata([p - c for p in v], [], f); me.materials.append(m)
    if colors:
        a = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.c_[np.array(colors), np.ones(len(colors))].ravel())
    o = bpy.data.objects.new(name, me); o.location, o.parent = c, parent
    if ghost: o["stoked_ignore"] = True
    S.collection.objects.link(o); return o


BOX = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


def box(name, lo, hi, m=PLAIN, parent=TOWER, ghost=False):
    return mesh(name, [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], BOX, m, parent, ghost=ghost)


class Heap:
    """Many bars and plates in one painted mesh."""

    def __init__(self): self.v, self.f, self.c = [], [], []

    def add(self, v, f, c):
        n = len(self.v); self.v += [tuple(p) for p in v]; self.f += [tuple(i + n for i in q) for q in f]
        self.c += c if isinstance(c, list) else [c] * len(v)

    def bar(self, a, b, w, c, t=None, n=1):
        """`w` wide and `t` thick; upright bars and level ones keep square to the tower. In `n` lengths, so that it can bend."""
        a, b = Vector(a), Vector(b); d = (b - a).normalized(); t = t or w
        u = d.cross(Vector((0, 1, 0)) if abs(d.y) < .8 else Vector((1, 0, 0))).normalized(); s = d.cross(u)
        k = near(c, .4); e = near(c, .45)
        self.add([q + u * w / 2 * i + s * t / 2 * j for m in range(n + 1) for q in (a.lerp(b, m / n),) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                 [(3, 2, 1, 0), tuple(4 * n + i for i in range(4))] + [(4 * m + i, 4 * m + (i + 1) % 4, 4 * m + (i + 1) % 4 + 4, 4 * m + i + 4) for m in range(n) for i in range(4)],
                 [v for m in range(n + 1) for v in [tuple(p + (q - p) * m / n for p, q in zip(k, e))] * 4])

    def rail(self, a, b, w, c, parts=5):
        """A long thin bar in short lengths, end to end: torn off, none of them stands about as a long rod. One color, and as many random numbers as one bar."""
        a, b, before = Vector(a), Vector(b), random.getstate()
        for m in range(parts): random.setstate(before); self.bar(a.lerp(b, m / parts), a.lerp(b, (m + 1) / parts), w, c)

    def plate(self, lo, hi, c): self.add([(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], BOX, [near(c, .15) for _ in range(8)])

    def done(self, name):
        if self.v: mesh(name, self.v, self.f, PAINT, LOOK, self.c, True)


STEEL = {}


def member(name, lo, hi, c, thin=0):
    """One steel member that breaks and falls, drawn as it is."""
    c = tuple(round(float(v), 4) for v in c)                 # what breaks keeps its material but no paint: a few materials instead
    if c not in STEEL: STEEL[c] = material(f"Steel{len(STEEL)}", c, .9)
    if thin: drawn("Bar" + name, lo, hi, c, thin)
    return box(name, lo, hi, STEEL[c])


FRESH = (1.40, 1.06, .86)                                    # rust that rain and soot have not reached: on every side but the front


def drawn(name, lo, hi, c, thin):
    """What is seen of a member: a bar as thin as the film's, `thin` of the solid that carries it across, at the member's front. Its own random numbers, so that nothing else changes."""
    own = random.Random(name); c = tuple(max(.004, v * own.uniform(.8, 1.2)) for v in c); red = tuple(a * b for a, b in zip(c, FRESH)); h = Heap()
    lo, hi = Vector(lo), Vector(hi); long = max(range(3), key=lambda k: hi[k] - lo[k])
    for k in range(3):
        if k != long: m = (lo[k] + hi[k]) / 2; e = (hi[k] - lo[k]) / 2 * thin; lo[k], hi[k] = m - e, m + e
    v = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    for f in BOX: h.add([v[i] for i in f], [(0, 1, 2, 3)], c if f == (0, 1, 5, 4) else red)
    h.done(name)


def shade(c, s): return tuple(s * v for v in c)


def near(c, k): s = 1 + random.uniform(-k, k); return tuple(max(.004, x * s) for x in c)


def tone(px, py, normal=(0, -1, 0), size=6): return F.color(px, py, normal, size, 1)


RUST = tuple(np.mean([tone(x, y, size=3) for x, y in ((654, 238), (700, 238), (860, 240), (1100, 243), (1300, 243), (751, 200), (1211, 200))], 0))
RUST = (RUST[0] * .90, RUST[1] * .81, RUST[2] * .74)
DARK, PALE = tuple(.42 * x for x in RUST), tone(1120, 412)
print("RUST", RUST, "PALE", PALE)


def skin(name, x0, y0, x1, y1, y, step=1.5, parent=LOOK):
    """An upright sheet painted with the colors the film shows there, wires and noise taken out."""
    from footage import undevelop, sky_light
    nx, ny = max(1, round((x1 - x0) / step)), max(1, round((y1 - y0) / step)); v, c = [], []
    white = np.maximum(sky_light(F.lit, (0, -1, 0)), 1e-6)
    for j in range(ny + 1):
        for i in range(nx + 1):
            px, py = x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny
            v.append(P(px, py, y))
            qx, qy = min(max(px, x0 + 1), x1 - 1.5), min(max(py, y0 + 1), y1 - 1.5)
            r = 3 if any(abs(np.interp(qx, *w) - qy) < 3.5 for w in WIRES) else 0
            part = picture[max(0, int(qy) - r * 2):int(qy) + r * 2 + 1, int(qx):int(qx) + 1].reshape(-1, 3)
            c.append(tuple(np.clip(undevelop(np.median(part, 0)) / white, .003, .9)))
    n = nx + 1
    return mesh(name, v, [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(ny) for i in range(nx)], PAINT, parent, c, True)


front = json.load(open(H + "/match/front.json"))
WIRES = [np.array(w).T for w in front["wires"]]
Z = lambda py, y=YF: P(960, py, y).z
X = lambda px, y=YF: P(px, 540, y).x
# ---- The crossbeam: a box of trusses, 20 bays long.
N = 20
xs = [X(634.5 + 37.05 * i) for i in range(N + 1)]
top, low = Z(174.5), Z(247)
hi = [Vector((x, 0, 0)) for x in xs]


def at(x, y, z): return Vector((x, y, z))


mid = (YF + YB) / 2
G = .15                                                       # half as thick as the chords
hi_, lo_ = (top - 2 * G, top), (low, low + 2 * G)
end = lambda i: "End" if i >= 11 else ""                      # the right part, which the film shows folding up on the container: `ttower.json` makes it weaker
for i in range(N):                                           # chords in lengths of one bay; posts and crossbars tie them at every joint
    a, b = xs[i], xs[i + 1]
    tint = random.choice((.55, .8, 1.0, 1.3))
    for w, (z0, z1), c in (("T", hi_, tuple(tint * v for v in RUST)), ("B", lo_, tuple(tint * v for v in DARK))):
        member(f"{end(i)}Chord.{w}F.{i}", (a, YF, z0), (b, YF + 2 * G, z1), c, .62); member(f"{end(i)}Chord.{w}R.{i}", (a, YB - 2 * G, z0), (b, YB, z1), c, .62)
for i, x in enumerate(xs):
    x = min(max(x, xs[0] + .16), xs[-1] - .16); c = shade(RUST, random.choice((.5, .75, 1.0, 1.35)))
    for w, y in (("F", YF), ("R", YB - 2 * G)): member(f"{end(i)}Post.{w}.{i}", (x - .15, y + .05, lo_[1]), (x + .15, y + 2 * G - .05, hi_[0]), c, .7)
    for w, (z0, z1) in (("T", hi_), ("B", lo_)) if i % 2 == 0 or 8 <= i <= 11 else ():
        # In four lengths: on its side, with the beam's weight on it, a crossbar is a post, and one that cannot fold throws the beam up again.
        for k in range(4): y0, y1 = YF + 2 * G, YB - 2 * G; member(f"{end(i)}Cross.{w}.{i}.{k}", (x - .13, y0 + (y1 - y0) * k / 4, z0 + .06), (x + .13, y0 + (y1 - y0) * (k + 1) / 4, z1 - .06), c, .65)
for k in range(N // 2):
    h = Heap(); a, b, c = xs[2 * k], xs[2 * k + 1], xs[2 * k + 2]
    for y in (YF, YB):
        s = 1 if y == YF else -1
        for p, q in ((a, b), (b, c)):
            h.bar(at(p, y, top - 1.35), at(q, y, top - 1.35), .17, RUST); h.bar(at(p, y, low + 1.0), at(q, y, low + 1.0), .10, RUST)
        for p, q, up in ((a, b, True), (b, c, False)):
            if s < 0: up = not up
            m = (p + q) / 2; z0, z1 = (low + .2, top - .2) if up else (top - .2, low + .2)
            h.bar(at(p, y, z0), at(m, y, (z0 + z1) / 2), .17, RUST); h.bar(at(m, y, (z0 + z1) / 2), at(q, y, z1), .17, RUST)
            h.bar(at(m, y, (top + low) / 2), at(q if up else p, y, low + .2), .11, RUST)
        h.plate((b - .2, y - .06, (top + low) / 2 - .2), (b + .2, y + .06, (top + low) / 2 + .2), RUST)   # where the bars of two bays meet
        for x in (a, b):                                     # brackets under the deck
            h.add([(x - .09, y, low), (x + .09, y, low), (x + .09, y - s * .1, low - .75), (x - .09, y - s * .1, low - .75), (x - .09, y + s * .9, low), (x + .09, y + s * .9, low)], [(0, 1, 2, 3), (0, 3, 4), (1, 5, 2), (3, 2, 5, 4)], DARK)
        for p, q in ((a, b), (b, c)):                        # walkways in the bottom, one plate to a bay
            for e in (-.6, .4): h.plate((p + .02, y + s * .75 + e, low - .12), (q - .02, y + s * .75 + e + .2, low), DARK)
            for m in range(4): u = p + (q - p) * (m + .3) / 4; h.plate((u, y + s * .75 - .4, low - .06), (u + .16, y + s * .75 + .4, low - .02), DARK)   # an open grating: from above and below light comes through
            h.bar(at(p, y + s * 1.4, low + 1.0), at(q, y + s * 1.4, low + 1.0), .06, RUST)
        for i in range(5):
            x = a + (c - a) * i / 4; h.bar(at(x, y + s * 1.4, low), at(x, y + s * 1.4, low + 1.0), .05, RUST)
    for z in (top - .1, low + .1):
        # Seen from above as it tips: a square of two bays, a star of four bars and a plate where they meet.
        for p, y in ((a, YF + .2), (a, YB - .2), (c, YF + .2), (c, YB - .2), (a, mid), (c, mid)): h.bar(at(p, y, z), at(b, mid, z), .17, RUST, n=3)
        h.bar(at(b, YF + .2, z), at(b, mid, z), .15, RUST, n=3); h.bar(at(b, mid, z), at(b, YB - .2, z), .15, RUST, n=3)
        h.plate((b - .3, mid - .3, z - .06), (b + .3, mid + .3, z + .08), DARK)
    for px in (753, 1211, 1040, 654, 1364):                                 # masts, stays and cages on top
        x = X(px)
        if not a <= x < c + (.01 if k == N // 2 - 1 else 0): continue
        if px in (753, 1211):
            peak = Z(151)
            for y in (YF - .06, YB + .06):                   # two uprights laced together, with sheets where the chords cross; light shows through
                for d in (-.3, .26): h.bar(at(x + d, y, low), at(x + d, y, top + .1), .17, shade(RUST, random.choice((.6, .85, 1.1))))
                n = 9
                for m in range(n):
                    u, v = low + (top - low) * m / n, low + (top - low) * (m + 1) / n; d = .3 if m % 2 else -.3; h.bar(at(x + d, y, u), at(x - d, y, v), .07, RUST)
                for z in (low + .3, (low + top) / 2, top - .3): h.plate((x - .38, y - .02, z - .3), (x + .34, y + .02, z + .3), shade(RUST, random.choice((.55, .8, 1.15))))
            h.plate((x - .42, YF, top), (x + .42, YB, top + .35), RUST); h.plate((x - .35, YF, low - .3), (x + .35, YB, low), DARK)
            for y in (YF + .15, YB - .15):
                h.bar(at(x, y, top), at(x, y, peak), .45, RUST)
                for d in (-1, 1): h.bar(at(x, y, peak - .1), at(x + d * 2.15, y, top), .2, RUST)
            h.bar(at(x, YF + .15, peak), at(x, YF + .15, peak + 1.0), .07, DARK); h.bar(at(x, YF, peak), at(x, YB, peak), .15, RUST)
        else:
            if px == 654: h.plate((x - .9, YF, top - .1), (x - .5, YB, top + .15), RUST)
            if px == 1364:                                   # two rails and rungs
                for d in (-.3, .45): h.bar(at(x + d, YF, top + .05), at(x + d, YB, top + .05), .16, RUST, n=8)
                for m in range(9): h.bar(at(x - .3, YF + .2 + .95 * m, top + .05), at(x + .45, YF + .2 + .95 * m, top + .05), .1, RUST)
        for i in range(4):
            q = x + (i - 1.5) * .3 + (.8 if px in (753, 1211) else 0); h.bar(at(q, YF + .4, top), at(q, YF + .4, Z(152)), .06, DARK)
        for z in (Z(152), Z(161)): h.bar(at(x - .5 + (.8 if px in (753, 1211) else 0), YF + .4, z), at(x + .5 + (.8 if px in (753, 1211) else 0), YF + .4, z), .06, DARK)
    h.done(f"Truss.{k}")
# The head of the core inside the crossbeam: this is what carries it.
for i in (8, 9, 10):
    box(f"Core.Head{i}", (xs[i] + .13, YF + .8, low), (xs[i + 1] - .13, YB - .8, top - .06))
    h = Heap(); a, b = (X(925), X(1043)) if i == 9 else (xs[i] + .3, xs[i] + .4); 
    if i != 9: h.plate((a, YF + .5, low - .2), (b, YB - .5, Z(206)), tuple(.6 * v for v in RUST))
    else:                                                    # a housing of rusty sheets, no two alike
        for m in range(5):
            for n in range(4):
                za, zb = low - .2 + (Z(206) - low + .2) * n / 4, low - .2 + (Z(206) - low + .2) * (n + 1) / 4
                h.plate((a + (b - a) * m / 5, YF + .5, za), (a + (b - a) * (m + 1) / 5, YB - .5, zb), shade(RUST, random.choice((.35, .55, .8, 1.2))))
    h.done(f"CoreHead.{i}")
# A bird's nest on the rear chord, near the right end: the film shows it left behind in the air as the crossbeam drops from under it.
nx = X(1343, YB); ny = YB - .3
member("Tray", (nx - .75, ny - .6, top), (nx + .75, ny + .6, top + .08), DARK)
h = Heap(); h.bar(Vector((nx - .7, ny, top + .04)), Vector((nx + .7, ny, top + .04)), .05, DARK); h.done("RowBar.97")   # of the board itself no more is seen than its edge
# One big clod of dirt and sticks, a few small ones: flat, so that they lie where they land. (Place, half width, half thickness, how many sticks.)
for i, (dx, dy, dz, w, t, sticks) in enumerate(((.05, 0, 0, .24, .11, 11), (-.5, .15, 0, .12, .06, 5), (.55, -.1, 0, .10, .06, 5), (-.35, -.4, 0, .08, .05, 4), (.1, .05, .27, .15, .07, 7), (.45, .45, 0, .06, .05, 4))):
    q = Vector((nx + dx, ny + dy, top + .085 + t + dz)); e = Vector((w, .8 * w, t))                    # it only lies there
    member(f"Nest.{i}", q - e, q + e, (.055, .045, .035))
    h = Heap()                                               # what is seen of it: a ragged lump, and sticks, lying any way round
    for _ in range(5 if w > .1 else 2):
        c = q + Vector((random.uniform(-.55, .55) * w, random.uniform(-.4, .4) * w, random.uniform(-.4, .4) * t)); d = Vector((random.uniform(.3, .6) * w, 0, random.uniform(-.7, .7) * t)); h.bar(c - d, c + d, random.uniform(.8, 1.5) * t, (.06, .049, .038))
    for _ in range(sticks):
        d = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, .5))).normalized() * random.uniform(.5, 1.1) * w
        c = q + Vector((random.uniform(-w, w), random.uniform(-w, w), random.uniform(-t, t))) * .7; h.bar(c - d, c + d, random.uniform(.012, .03), (.065, .053, .04))
    h.done(f"Sticks.{i}")
# ---- The core, in storeys. The film's own rust and rivets, painted on at two pixels.
x0, x1 = X(917), X(1050)
rows = [250, 301, 376, 440, 497, 560, 625]
HINGE, SLOPE = float(os.environ.get('HINGE', 19.0)), float(os.environ.get('SLOPE', -.035))   # from the film's f150-170 (NOTES.md): the line it turns about, its right end lower
for i, (r0, r1) in enumerate(zip(rows, rows[1:])):
    z0, z1 = Z(r1), low if i == 0 else Z(r0)
    if i < len(rows) - 2: box(f"Core.{i}", (x0, YF + .12, z0), (x1, YB - .1, z1))
    else: mesh("Core.%d" % i, [(x, y, HINGE + SLOPE * (x - (x0 + x1) / 2) if low_end else z1) for low_end in (1, 0) for y in (YF + .12, YB - .1) for x in (x0, x1)], BOX, PLAIN, TOWER)   # down to what it turns on
    h = Heap(); side = tuple(.8 * v for v in tone(985, (r0 + r1) / 2, size=40)); e0, e1 = (X(922), X(1045)) if i == 0 else (x0, x1)
    h.plate((e0 + .03, YF + .13, z0), (e1 - .03, YB, z1), side); h.done(f"CoreBody.{i}")
    # Its front is hung with sheets, five in a row: they shake loose, and the charges throw those near the cut.
    q0, q1, m = 922 if i == 0 else 917, 1045 if i == 0 else 1050, max(1, round((r1 - r0) / 27))
    for j in range(m):
        for c in range(5):
            a, b, u, v = q0 + (q1 - q0) * c / 5, q0 + (q1 - q0) * (c + 1) / 5, r0 + (r1 - r0) * j / m, r0 + (r1 - r0) * (j + 1) / m
            box(f"Panel.{i}.{j}.{c}", (X(a) + .01, YF + .04, Z(v) + .01), (X(b) - .01, YF + .12, Z(u) - .01))
            skin(f"PanelFace.{i}.{j}.{c}", a, u, b, v, YF + .02)
# ---- Four lattice legs.
for n, (l, r, y) in enumerate(((743, 760, YF + .6), (762, 775, YB - .6), (1204.5, 1220, YF + .6), (1204, 1218, YB - .6))):
    a, b = X(l, y), X(r, y); w = b - a; zt, zb = low, Z(650, y)
    parts = 8
    for i in range(parts):
        z0, z1 = zb + (zt - zb) * i / parts, zb + (zt - zb) * (i + 1) / parts
        box(f"Leg.{n}.{i}", (a, y - w / 2, z0), (b, y + w / 2, z1))
        h = Heap()
        for x in (a + .06, b - .06):
            for q in (y - w / 2, y + w / 2): h.bar(at(x, q, z0), at(x, q, z1), .15, RUST)
        r = Heap(); r.bar(at(a, y, z0 + .1), at(b, y, z0 + .1), .08, DARK); r.done(f"LegRung.{n}.{i}")
        m = 3
        for j in range(m):
            p, q = z0 + (z1 - z0) * j / m, z0 + (z1 - z0) * (j + 1) / m
            for g in (y - w / 2, y + w / 2):
                h.bar(at(a, g, p), at(b, g, q), .07, RUST); h.bar(at(b, g, p), at(a, g, q), .07, RUST)
            for g in (a, b): h.bar(at(g, y - w / 2, p), at(g, y + w / 2, q), .07, RUST); h.bar(at(g, y + w / 2, p), at(g, y - w / 2, q), .07, RUST)
        h.done(f"LegBars.{n}.{i}")
# ---- Two work platforms with a round hole each, a lighter deck below, rails, pipes, stairs.
for n, (l, r) in enumerate(((765, 916), (1051, 1206))):
    a, b = (X(l), x0) if n == 0 else (x1, X(r)); z0, z1 = Z(436), Z(392); cx, cy, rad = (a + b) / 2 + (-.4 if n == 0 else .4), mid, 3.45
    def block(name, lo, hi):                                 # a part of the ring round the hole, carrying one edge of it
        box(f"Deck.{name}", lo, hi); e = Heap(); e.bar(((lo[0] + hi[0]) / 2 - .5, (lo[1] + hi[1]) / 2, lo[2]), ((lo[0] + hi[0]) / 2 + .5, (lo[1] + hi[1]) / 2, lo[2]), .1, DARK); e.done(f"DeckEdge.{name}")
    for w, u, v in (("L", a, a + .75), ("R", b - .75, b)):
        for i in range(2): block(f"{n}.{w}{i}", (u, YF + 1.25 + (YB - YF - 2.5) * i / 2, z0 + .1), (v, YF + 1.25 + (YB - YF - 2.5) * (i + 1) / 2, z1 - .1))
    for i in range(2):
        u, v = a + (b - a) * i / 2, a + (b - a) * (i + 1) / 2
        for w, y0, y1 in (("F", YF + .05, YF + 1.25), ("R", YB - 1.25, YB - .05)): block(f"{n}.{w}{i}", (u, y0, z0 + .1), (v, y1, z1 - .1))
        skin(f"DeckFace.{n}.{i}", l + (r - l) * i / 2, 392, l + (r - l) * (i + 1) / 2, 436, YF + .02)
        h = Heap(); col = tuple(.36 * q for q in tone((l + r) / 2, 415, size=30)); back = Heap()
        for z, t in ((z1, .12), (z0, .12)):                 # the plate around the hole: a fan from circle to rim
            m = 14; A = [math.pi * ((.5 if i == 0 else -.5) + j / m) for j in range(m + 1)]
            for g, (p, q) in enumerate(zip(A, A[1:])):
                def rim(t2):
                    dx, dy = math.cos(t2), math.sin(t2); k = min(((u if i == 0 else v) - cx) / dx if abs(dx) > 1e-6 else 1e9, ((YB if dy > 0 else YF) - cy) / dy if abs(dy) > 1e-6 else 1e9)
                    return cx + dx * k, cy + dy * k
                c0, c1, e0, e1 = (cx + rad * math.cos(p), cy + rad * math.sin(p)), (cx + rad * math.cos(q), cy + rad * math.sin(q)), rim(p), rim(q)
                into = h if math.sin((p + q) / 2) < 0 else back
                into.add([(*c0, z), (*c1, z), (*e1, z), (*e0, z), (*c0, z - t), (*c1, z - t), (*e1, z - t), (*e0, z - t)], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (2, 6, 7, 3)], near(col, .1))
                if z == z1: into.add([(*c0, z), (*c1, z), (*c1, z0), (*c0, z0)], [(0, 1, 2, 3)], near(col, .15))
        back.plate((u, YB - .12, z0), (v, YB, z1), col)
        out = u if i == 0 else v; h.plate((out - .06, YF + .05, z0), (out + .06, mid, z1), col); back.plate((out - .06, mid, z0), (out + .06, YB, z1), col)
        zl, zu, zr = Z(469), Z(447), Z(380)
        for y, into in ((YF + .1, h), (YB - .1, back)):
            into.rail(at(u, y, zl), at(v, y, zl), .16, DARK); into.rail(at(u, y, zu), at(v, y, zu), .08, PALE); into.rail(at(u, y, (zl + zu) / 2), at(v, y, (zl + zu) / 2), .06, PALE)
            into.rail(at(u, y, zr), at(v, y, zr), .06, PALE); into.rail(at(u, y, (zr + z1) / 2), at(v, y, (zr + z1) / 2), .05, PALE)
            for j in range(5):
                x = u + (v - u) * j / 4; into.bar(at(x, y, zl), at(x, y, z0), .09, PALE if j % 2 else DARK); into.bar(at(x, y, z1), at(x, y, zr), .05, PALE)
        for j in range(12):                                 # the ring of the lower deck
            p, q = [math.pi * ((.5 if i == 0 else -.5) + (j + o) / 12) for o in (0, 1)]
            (h if math.sin((p + q) / 2) < 0 else back).bar(at(cx + rad * math.cos(p), cy + rad * math.sin(p), zl), at(cx + rad * math.cos(q), cy + rad * math.sin(q), zl), .22, DARK)
        h.done(f"DeckParts.{n}.{i}"); back.done(f"DeckBackParts.{n}.{i}")
h = Heap()
for px, w in ((786, .17), (799, .2)): h.bar(at(X(px), mid - 2, Z(392)), at(X(px), mid - 2, low), w, DARK)
for px, w in ((908, .22), (914, .1)): h.bar(at(X(px), YF + .7, Z(392)), at(X(px), YF + .7, Z(285)), w, PALE)
h.done("PipesL")
h = Heap()
for py, w in ((280, .16), (295, .16), (333, .18), (347, .16)): h.bar(at(X(1062), mid - 1, Z(py)), at(X(1206), mid - 1, Z(py)), w, RUST)
h.bar(at(X(1177), mid - 1, Z(392)), at(X(1177), mid - 1, low), .14, RUST)
for i, (p, q) in enumerate(((388, 366), (366, 344), (344, 322), (322, 300), (300, 284))):
    u, v = (1062, 1086) if i % 2 == 0 else (1086, 1062)
    for y in (YF + .8, YF + 1.7): h.bar(at(X(u), y, Z(p)), at(X(v), y, Z(q)), .16, PALE); h.bar(at(X(u), y, Z(p) + .9), at(X(v), y, Z(q) + .9), .06, PALE)
    h.bar(at(X(1060), YF + 1.2, Z(q)), at(X(1088), YF + 1.2, Z(q)), .12, PALE)
for px in (1061, 1088): h.bar(at(X(px), YF + 1.2, Z(392)), at(X(px), YF + 1.2, Z(282)), .09, DARK)
h.done("StairsR")
h = Heap()                                                   # stairs and pipes low on the core
for y in (YF - .3,):
    for a, b in (((990, 488), (1030, 522)), ((1030, 522), (1092, 522)), ((1030, 508), (1092, 508)), ((990, 474), (1030, 508)), ((1092, 506), (1092, 524)), ((1072, 450), (1072, 522)), ((1086, 470), (1086, 522)), ((916, 490), (990, 490))):
        h.bar(P(*a, y), P(*b, y), .13, PALE)
h.bar(P(1057, 262, YF + 1), P(1057, 625, YF + 1), .16, DARK); h.done("StairsLow")
# ---- What it turns on: a ridge under the core, a little behind its middle. Then the site.
RIDGE, TURN = float(os.environ.get('RIDGE', 12.63)), -.02                    # a little askew: the film's falls to the left
WIDE = float(os.environ.get('WIDE', .05))                      # half of the joint's width
ridge = lambda x, d, z: (x, TURN * (x - (x0 + x1) / 2) + RIDGE + d, HINGE + SLOPE * (x - (x0 + x1) / 2) + z)
mesh("Ridge", [ridge(x, *at) for x in (x0 + .3, x1 - .3) for at in ((-1.2, -3), (1.2, -3), (WIDE, 0), (-WIDE, 0))],
     [(3, 2, 1, 0), (4, 5, 6, 7), (1, 5, 4, 0), (2, 6, 5, 1), (3, 7, 6, 2), (0, 4, 7, 3)], F.plate(), SITE, ghost=True)
plate, solid = F.plate(), F.plate(True)                     # solid: footage that takes the shadows of what we add
A, B = X(737, 6), X(1226, 6)
box("Base", (A, 6.0, 0), (B, 18.0, Z(671, 6)), solid, SITE)
box("Shed", (X(1074, 6), 8.5, Z(671, 6)), (X(1203, 6), 16.0, Z(601, 8.5)), solid, SITE)
box("Containers", (P(660, 976, 0).x, 0, 0), (P(1258, 976, 0).x, 2.44, P(950, 929, 0).z), solid, SITE)
box("Blue", (P(1259, 976, 0).x, 0, 0), (P(1460, 976, 0).x, 2.44, P(1350, 930, 0).z), solid, SITE)
# The front of the base, which the core comes to lie on: without it the foot goes down through the base, and the beam goes up again like a seesaw.
box("Row.99", (-1.5, 3.0, 0), (5.5, 7.0, 6.8)); h = Heap(); h.bar(at(2, 5, 2), at(2.02, 5, 2), .01, DARK); h.done("RowBar.99")
# And the back of the block, which still stands under the foot: or the core tips over the front edge like a seesaw, and throws the beam up again.
FOOT = float(os.environ.get("FOOT", 15.85))
if FOOT: box("Row.98", (-1.5, 11.5, 0), (5.5, 17.0, FOOT)); h = Heap(); h.bar(at(2, 14, 2), at(2.02, 14, 2), .01, DARK); h.done("RowBar.98")
# The black sheet hung over the cut in the core: a real sheet, torn up by the blast, with the dark gap behind it.
g0, g1 = P(913, 674, 5.7), P(1056, 620, 5.7)
h = Heap(); top_ = g1.z - .30                                             # where the lowest dip of the sheet's edge hides it
h.plate((g0.x + .35, 5.78, g0.z + .35), (g1.x - .3, 15.9, top_), (.05, .038, .03)); h.done("CoreGap")   # as deep as the core, so that it goes with its lowest piece
box("TarpRail", (g0.x + .3, 5.6, top_ - .1), (g1.x - .3, 5.68, top_), material("Rail", (.05, .038, .03)), SITE)   # what the sheet hangs from
BLACK = tuple(.95 * v for v in tone(985, 650, size=20))
box("Tarp", (g0.x + .25, 5.52, g0.z + .15), (g1.x - .25, 5.6, top_), material("Tarp", BLACK), TOWER)
# What is seen of it: loose cloth, its outline as in frame 1. It sags between where it is tied, bulges over the edge at the right and lies in slanting folds.
h = Heap(); N, M = 90, 26; v, c = [], []
at_ = lambda t, row: float(np.interp(t, [q[0] for q in row], [q[1] for q in row]))
top_edge = [(0, 628.5), (.12, 625.5), (.28, 625), (.5, 627.2), (.7, 625), (.92, 622.4), (.97, 626), (1, 637)]; low_edge = [(0, 666), (.1, 671), (.45, 670), (.75, 669), (1, 664)]
for j in range(M + 1):
    q = j / M
    for i in range(N + 1):
        t = i / N; px = 911 + 142 * t + (4 * (1 - t) ** 6 - 3 * t ** 8) * abs(1 - 2 * q); py = at_(t, top_edge) * (1 - q) + at_(t, low_edge) * q
        swag = math.sin(9 * q + 5.5 * (t - .3) ** 2 * 6 + 1.3) * math.exp(-((t - .33) / .2) ** 2) * q ** .6      # hanging arcs, left of the middle
        slant = max(0, math.sin(23 * (t + (.12 + .3 * t) * q) + 2.2 * math.sin(5 * t + 1))) ** 3 * (.45 + .55 * math.sin(11 * t + 2 * q))                                   # ridges from where it is tied
        out = .10 + .13 * slant * (.35 + .65 * q) + .10 * swag + .22 * math.sin(math.pi * min(1, q * 1.1)) * (.5 + .5 * math.sin(4.2 * t + .6)) + .03 * math.sin(61 * t + 9 * q)
        v.append(tuple(P(px, py, 5.5 - max(.03, out)))); c.append(tuple(x * max(.4, .55 + .6 * slant * (1 - .4 * q) + .45 * max(0, swag) + .12 * math.sin(61 * t + 9 * q)) for x in BLACK))
# In shreds, a millimeter apart: what hangs together tears off as one, and a blast leaves no whole sheet.
seeds = [(random.random() * 8.2, random.random() * 2.6) for _ in range(170)]; shreds = {}
for j in range(M):
    for i in range(N):
        x, y = 8.2 * (i + .5) / N, 2.6 * (j + .5) / M
        shreds.setdefault(min(range(len(seeds)), key=lambda k: (seeds[k][0] - x) ** 2 + (seeds[k][1] - y) ** 2), []).append((j * (N + 1) + i, (j + 1) * (N + 1) + i, (j + 1) * (N + 1) + i + 1, j * (N + 1) + i + 1))
for quads in shreds.values():
    mine = sorted({k for f in quads for k in f}); mid = sum((Vector(v[k]) for k in mine), Vector()) / len(mine); slot = {k: n for n, k in enumerate(mine)}
    h.add([tuple(Vector(v[k]) + (mid - Vector(v[k])).normalized() * .001) for k in mine], [tuple(slot[k] for k in f) for f in quads], [c[k] for k in mine])
h.done("TarpSheet")
# Behind the sheet a strip of torn lining hangs on by its middle. It lets go a little later than the blast and falls in front of the containers,
# as the film shows from frame 50 to 68: an arch 6 m wide, ragged below. What is behind it is thrown the other way.
sx, sz = X(944, 5.7), top_ - .1
# In five lengths, side by side: it comes apart in the air and on the ground. The three in the middle touch the rail; none touches the sheet, or it would ride on a shred of that.
ARCH = [sx + d for d in (-1.35, -.55, .25, 1.05, 1.85, 2.75)]
box("Lining", (sx - 1.6, 5.67, sz - 2.6), (sx + 1.6, 5.75, sz), PLAIN)
parts = [Heap() for _ in range(5)]
for layer in range(2):
    for i in range(26):
        t = (i + .5) / 26; a = math.pi * (1.04 - 1.0 * t); r = 2.5 + .35 * random.random() + (.55 if t < .3 else 0)
        c = Vector((sx + 1.05 * r * math.cos(a), 5.612 + .02 * layer, sz - 2.75 + .95 * r * math.sin(a) - (.5 if t < .2 else 0)))
        c.x = max(c.x, g0.x + .55)                         # hidden by the sheet until that is gone
        u = Vector((-math.sin(a), 0, math.cos(a))); u.rotate(Matrix.Rotation(random.uniform(-.5, .5), 3, "Y"))
        if random.random() < .12: continue
        h = parts[max(0, min(4, sum(c.x > e for e in ARCH) - 1))]
        h.bar(c - u * .28, c + u * .3, random.uniform(.18, .75 if t < .3 else .5), shade(RUST, random.choice((.3, .45, .7))), .02)
        if random.random() < .55: h.bar(c, c + Vector((random.uniform(-.5, .5), 0, -random.uniform(.3, 1.1))), random.uniform(.03, .09), DARK, .03)
mids = []
for i, h in enumerate(parts):
    z = [v[2] for v in h.v]; lo, hi = (ARCH[i], 5.604, min(z)), (ARCH[i + 1], 5.64, sz if i < 3 else max(z))
    box(f"Strip.{i}", lo, hi); mids.append((Vector(lo) + Vector(hi)) / 2); h.done(f"Strip.{i}")
for i, h in enumerate(parts):                                # each must ride on its own length, or that one is drawn as a bare block
    c = sum((Vector(v) for v in h.v), Vector()) / len(h.v)
    print("strip", i, min(range(5), key=lambda k: (mids[k] - c).length), [round(v, 2) for v in c], [round(v, 2) for v in mids[i]])
# The hall. Its left side runs along the line of sight, so that only its front is seen; smoke comes in front of it.
eye = Vector(json.load(open(H + "/match/camera.json"))["poses"][0]["p"]); v = []
for z in (0, P(1500, 789, 6).z):
    for y in (6, 22):
        for px in (1468, 2400): v.append((eye.x + (P(px, 900, 6).x - eye.x) * (y - eye.y) / (6 - eye.y), y, z))
mesh("Hall", v, BOX, solid, SITE)
box("Ground", (-400, -245, -6), (400, 700, 0), solid, SITE)
F.backdrop(1500).parent = SITE
# What stands before the dust and the steel, laid over the finished picture with soft edges: trees, poles, wires, and the containers at the right with the ground before them. The film shows the
# right end of the crossbeam going down behind the upper edge of those; by where the tower turns (NOTES.md) ours lands in front of the row at y 0, so this edge, too, comes from the picture.
own = read_png16(H + "/match/front.png"); F.front(own[..., :3] * PLATE_SCALE, own[..., 3])
print("core", x0, x1, HINGE, "beam", low, top, "base", A, B, Z(671, 6), "legs", [X(q) for q in (751, 768, 1212)], "containers", P(950, 929, 0).z)
S.frame_start, S.frame_end = 1, 216


def save(name):
    """Pictures are named from the shot's own folder, so that it can be moved. ABSOLUTE=1 writes full paths."""
    if os.environ.get("ABSOLUTE"): bpy.ops.wm.save_as_mainfile(filepath=f"{H}/{name}.blend", compress=True); return
    if os.path.isabs(S.get("stoked_front", "")): S["stoked_front"] = os.path.relpath(S["stoked_front"], H)
    q = json.loads(S["stoked_plate"]); q["image"] = os.path.relpath(q["image"], H) if os.path.isabs(q["image"]) else q["image"]; S["stoked_plate"] = json.dumps(q)
    bpy.ops.wm.save_as_mainfile(filepath=f"{H}/{name}.blend", compress=True); bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=f"{H}/{name}.blend", compress=True)


save("set")
# ---- Another camera, close and low on the open side: set_low.blend. No film was made there: its background is made from the plate, see other_view.py.
import other_view
from footage import matrix, read_png16, write_png16
p = json.load(open(H + "/match/plate.json")); film_plate = read_png16(H + "/match/plate.png") * 8.0; R, o = matrix(p["q"]), np.array(p["p"])


def film_pixel(at):
    v = (at - o) @ R; z = np.minimum(v[..., 2], -1e-6); hh, ww = film_plate.shape[:2]
    return np.stack([(v[..., 0] / -z / p["tan"][0] - p["center"][0] + 1) / 2 * ww, (1 - (v[..., 1] / -z / p["tan"][1] - p["center"][1])) / 2 * hh], -1)


def corners(name):
    q = np.array([ob.matrix_world @ v.co for ob in (bpy.data.objects[name],) for v in ob.data.vertices]); return q.min(0), q.max(0), name == "Ground"


bpy.context.view_layer.update()
boxes = [corners(n) for n in ("Ground", "Base", "Shed", "Containers", "Blue", "Hall")]
for ob in [ob for ob in S.objects if ob.name in ("Front", "Backdrop")]: bpy.data.objects.remove(ob)
for k in ("stoked_front", "stoked_front_from"): del S[k]                                  # they stand before that camera only
for name, at, aim, lens in (("low", (30, -88, 2.2), (3, 4, 22), 30),):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name)); S.collection.objects.link(cam)
    cam.location = at; cam.rotation_euler = (Vector(aim) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_width, cam.data.lens, cam.data.clip_end = 36, lens, 1e5
    bpy.data.objects.remove(S.camera); S.camera = cam; bpy.context.view_layer.update()       # one camera to a file
    turn = np.array(cam.matrix_world.to_3x3()); tan = (18 / lens, 18 / lens * 9 / 16); far = 1400
    write_png16(f"{H}/match/{name}_plate.png", other_view.make(film_plate, film_pixel, np.array(at, float), turn, tan, (1920, 1080), boxes) / 8.0)
    # The same surfaces now show that picture, pixel on pixel.
    F.sequence = f"{H}/match/{name}_plate.png"
    for old in ("Footage", "Footage, shaded"):
        bpy.data.materials[old].name = "Old " + old
    for old, shade in (("Old Footage", False), ("Old Footage, shaded", True)): bpy.data.materials[old].user_remap(F.plate(shade)); bpy.data.materials.remove(bpy.data.materials[old])
    F._mesh("Backdrop", [np.array(at) + turn @ (np.array([x * tan[0] * 1.02, y * tan[1] * 1.02, -1]) * far) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 1, 2, 3)]).parent = SITE
    save(f"set_{name}")
