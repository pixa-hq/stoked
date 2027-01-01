# Cloth, rope and soft solids

A `cloth` step takes objects of the Blender scene and lets them stretch, bend, fold, tear and catch the wind.
It runs after the `fracture` and `rigid` steps, so broken pieces can fall on it, but it does not push them back.

```json
"flag": {"do": "cloth",
    "of":   {"/Set/Flag": {"like": "nylon", "size": 0.005}, "/Set/Line": {"like": "rope", "size": 0.02}},
    "on":   ["/Set/Pole", "/Set/Tower/*"],
    "hold": [{"near": [0, 0, 5], "within": 0.02, "to": "/Set/Pole", "until": 60}],
    "wind": {"speed": [8, 0, 0], "gust": 0.25, "size": 1.5, "cling": 0.2, "from": "smoke"},
    "before": 48}
```

| name | meaning |
|---|---|
| `of` | what each object is made of; a path may end in `*`. All of them feel each other |
| `on` | objects they run into, still or moving. Anything not named is passed through |
| `hold` | points within `within` meters of `near` are held, in place or `to` an object, `until` a frame |
| `sew` | points of different objects closer than this are joined |
| `wind` | `speed` in m/s; `gust` is its unevenness as a share of the speed, in swirls `size` meters wide; `from` names a gas step whose air blows on it too. `cling`, 0 to 0.3, is how strongly the air is made to follow the cloth, 0.2 unless stated: it is what sends waves down a flag |
| `wear` | finer objects that ride on simulated cloth, which is then not drawn: `{"/Set/Flag": "/Set/Flag cage"}`. They follow its curves, not its corners. Quarter the simulated points and the picture still has clean edges and lettering. The cloth cannot be one that tears |
| `before` | frames simulated before the first, so that a flag is already flying |
| `holds_gas` | `true`: gas steps after this one meet the cloth as a moving wall, one coarse gas cell thick, that lets through what its material's `porous` says. Programs see it as `at.solid`. Without it smoke passes straight through. The gas in `wind.from` runs together with the cloth and does not feel it |
| `friction` | 0.4 unless stated |
| `grips` | `true` unless you say otherwise: what friction can hold stays where it lies. With `false` cloth and rope at rest on a slope, or pulled from the side, creep on: see [Friction that holds](#friction-that-holds) |
| `steps`, `newton`, `rounds` | 8, 2, 16: steps per frame, corrections in each, rounds of solving in each of those. Fast things get more steps by themselves |

## Materials

`rigs/src/materials.json` holds silk, cotton, nylon, wool, canvas, leather, foil, rubber sheet, rope, steel cable, soft rubber,
flesh, jelly and foam. `like` names one; anything stated beside it replaces its value.

| name | cloth | rope | solid |
|---|---|---|---|
| `weight` | kg per m² | kg per m | kg per m³ |
| `stretch` | N per m of width | N | Pa (Young's modulus) |
| `bend` | N m, of a wide sheet | N m² | follows from `stretch` |
| `thickness` | m, the gap layers keep | m | m |
| `poisson` | narrowing as it stretches, below 0.5 | not used | near 0.5 keeps its volume |
| `damp`, `damp_bend` | seconds its own friction acts over | same | `damp` only |
| `drag`, `skin` | push of the wind square on, and along | `drag` | both |
| `tear` | stretch at which it parts: 0.3 is 30% | same | cannot tear |
| `hem` | m, width of a seam along open edges: three times as heavy and hard to stretch, some twenty times as stiff | not used | not used |
| `crease` | m, radius at which a fold is twice as hard to fold on as a gentle one; sharper ones resist ever more. It keeps thin cloth from crumpling into a knot. 0.01 to 0.02 suits a flag | not used | not used |
| `sets` | m, radius below which a fold stays: see [Folds that stay](#folds-that-stay). 0, the default, springs back always; foil has 0.009 | the same for a bend | not used |
| `sets_in` | seconds it takes to set, 0 at once | same | not used |
| `size` | longest pieces, m; the mesh as it is if left out | needed | needed |
| `porous` | for `holds_gas`: share of the air's motion that gets through within a hundredth of a second. 0 is airtight, 1 no hindrance; canvas 0.03, wool 0.35. A guess to be set by eye, not a measured permeability | not used | not used |
| `velocity` | m/s at the start | same | same |

Cloth is simulated on the object's own mesh, or on that split finer. A rope is found along the middle of a long thin mesh.
A solid must be a closed surface; it is filled with tetrahedra, and the original surface rides along.

## Friction that holds

Simple friction acts on what slides, so something must slide for it to act: cloth and rope that lie on a slope, hang over an edge or are pulled from the side never stop. They creep at `friction * g * dt` times the
share of the hold that is used: 10 mm a second at half of it with 8 `steps`, whatever the material (measured: 9.8). In a fast shot nobody sees it; in a slow close one, a load at rest or a knot, everybody does.

So each contact remembers from step to step how hard it is pulled sideways, up to `friction` times its load. Below that it holds: under 0.001 mm/s, with scenery and between layers. Above it slides as
before. It costs memory (800 bytes for each point, edge and triangle) and some time: the flag takes 5% longer than before this and the mended contacts, both together. What is remembered begins anew when a point slides over to the next triangle, when cloth tears and when a `hold` lets go; each time that costs a
slip of `friction * g * dt^2`, a tenth of a millimeter. A part remembers sixteen contacts, scenery first; more than that at once hold by the rest.

**To get a take back that was made before this was the rule** (29 December 2026), say `"grips": false` in the `cloth` step. That brings back the old friction, not every digit: the direction in which contacts push was
mended on the same day. What touches nothing moves as it did.

## Folds that stay

Paper, foil, canvas, leather and wire keep a sharp bend; silk and rubber do not. `sets` is the radius at which that begins. Bent to a radius R below it, a fold keeps the share 1 - R / `sets` of its angle when it is let go:
with `sets` 0.01, a right angle bent over 2 mm keeps 72 degrees (measured 69), over 5 mm 45 (43), and over 50 mm nothing. Folding it back the other way is resisted alike. `sets_in` lets it set slowly, as cloth does that lay folded for long.

For thin metal `sets` follows from the material: thickness * stiffness / (2 * strength). Foil of 25 micrometers: 25e-6 * 70e9 / (2 * 1e8) = 0.009. For a cable take the thickness of one wire: 0.6 mm of strong steel gives 0.04. Try 0.003 for
canvas and 0.006 for leather: guesses, to be set by eye.

- **The mesh must be fine enough.** One edge between two triangles folds by at most half a turn, so with `size` above some 2 * `sets` hardly anything sets; there is a warning. Good creases want a `size` of `sets` / 2 to `sets`.
- A fold that runs askew to the triangles keeps up to a third less where it is sharp, and up to 14 degrees too much where it is hardly sharp enough.
- It costs 8% of time on the flag.
- Rope remembers how much it is bent, not which way round: it has no twist, so a bent cable held at one end may swing its free end about the first piece.

## How it works

`sim/src/soft.rs` and `soft.metal`. Each step is implicit: one or two Newton steps toward the lowest energy, each solved by
conjugate gradients on the GPU. The search also weighs groups of 8, 64, 512... neighboring points moving as one, because plain
local solvers let stiff cloth hang like rubber: with vertex block descent a rope sagged 25 cm off its curve at the same cost.
Cloth stretches after Saint Venant-Kirchhoff, folds by the angle between triangles; solids are stable neo-Hookean.

Contact follows the idea of Offset Geometric Contact (Chen et al., SIGGRAPH 2025): before a step, every pair of parts that could
meet gets a plane between them, and neither side may cross it. Nothing needs a continuous collision test. Points near moving
scenery are first carried along with it, and cloth that moves together is moved together, so that planes only hold back what
really comes closer. When too many points are held back, or an edge has crossed a surface, the frame is done again in shorter steps.
Which way a contact pushes is taken from the face or the two edges, not from the gap, which is too small a difference to tell on a big triangle: a sheet
that slides down a ground 200 m wide gains speed as theory says, within 1 %.

Wind pushes on each triangle by its own angle, and also on the sheet as a whole: where the sheet makes the passing air turn, the
air pushes back, and that push reaches as far as the sheet does. A flag of 1.5 m beats about 0.4 to 0.5 times its length per
length of wind that passes, as measured flags do. This part is explicit and unstable above a `cling` of 0.3, short of
what theory gives for a wide sheet (1): slow, heavy waves are therefore a little weak.

## Checking a result

Cloth that already goes through something, or through itself, in the first frame is named in a warning, with the place and the depth: move one of the two in the set. No setting of the solver
undoes it, for contacts hold a point on the side it began on. `stoked check SHOT` fails on it (see [instruments.md](instruments.md#check-is-the-shot-still-sound)).

The report gives `crossed`: the most edges that passed through a surface at the end of any frame. It should be 0. `dropped_contacts` had no room in the lists; the points
concerned then move less. `held_back` points wanted to go further in a step than contacts were looked for.

**Is it solved, and if not, what helps?** Each step ends when its rounds are used up, whether or not all forces are in balance. `unsolved` is the share left over the whole run, `solving` the frame that ended worst
(of those that had at least a tenth as much to do as the busiest):

| In `solving` | Meaning |
|---|---|
| `worst_frame`, `steps` | the frame, and the steps it was given |
| `left`, `left_by_round` | share of the way to balance that was left at the end, and before each round. It should fall steadily; 0.01 cannot be seen |
| `forces_changed` | share that no round can win: the forces were worked out once per correction, and have changed since. Landings and stiff cloth in long steps |
| `at`, `object`, `against` | the point with most left over: where it was when the frame ended, on what, and what it touched |
| `try` | the setting that helps, with a number; none if there is nothing to gain. Above 0.05 it is a warning too |

Tried on six scenes (swinging, stiff and patchy cloth, a hard landing, a ball into a curtain, soft balls) with 48 settings, against runs of 64 steps and 200 rounds. Where it names `steps`, 25 times, they brought the points
nearer 24 times, mostly to half the error or less; more rounds seldom did. Where it names `rounds`, 6 times, they did as much as could be had without shorter steps: stiff cloth went from 30 mm off to 4. In a landing at
8 m/s 100 `rounds` instead of 16 left 14 of 15 mm, 32 `steps` instead of 8 left 4. `forces_changed` is null where each step had only one correction: fast frames get more and shorter steps with fewer corrections, and then nobody knows.
It does not see what long steps get wrong while each is solved well: motion dies away too soon. To know, run with twice the `steps` and look for a difference.

`--final` hands the same shapes to Blender. Cloth on the scene's own mesh keeps its materials and images there; torn cloth, or cloth
made finer by `size`, keeps its material and painted colors but no images. A material property `stoked_thin` is the share of light a surface lets through;
give the Blender material a translucent part of the same size.

**How cloth takes light.** Two things keep dark cloth from looking like a cut-out. `stoked_weave` is the share of the light let through that passes between the
threads and is not dyed: 0.012 makes a black flag before the sun gray where it is one layer thick, and darker where it is folded double. The Principled *sheen* (weight, tint,
roughness) is the shimmer at a flat angle that shows the folds; both renderers draw it.
