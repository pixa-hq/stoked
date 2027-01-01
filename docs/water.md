# Water

A `water` step names one file: `"surge": {"do": "water", "program": "water.metal"}`. The file starts with a JSON
header (`stoked steps waterheader` lists every setting with its default) and may go on with Metal code.

```
/*{ "min": [-2, 0, 0], "size": [4, 6, 2], "cell": 0.02,
    "pools": ["/Set/Tank water"], "inflows": {"/Set/Pipe": [3, 0, 0]},
    "clear": [2, 6, 8], "spray": 1, "controls": {"wind": 4} }*/
static bool fill(thread float3 &v, Point at, constant Params &P)  // is there water here at the start, and how fast
static bool pour(thread float3 &v, Point at, constant Params &P)  // does water come in here now, and how fast
static void push(thread float3 &v, Point at, constant Params &P)  // change the speed of the water that is here
```

All three are optional. `at` has the place `p`, speed `v`, `time`, `dt`, `frame`, how full of water it is (`water`)
and the distance to the nearest solid (`wall`), in meters and seconds. The tools of gas programs (`noise`, `curl` and
so on) work here too. Every object in the scene that is not marked `stoked_ignore` holds water back, moving ones push it.

- A source brings in what its speed carries through its upstream side, whatever its thickness.
- Water runs too fast over rock, gravel or rubble? The solver knows only bumps larger than a cell. Let `push` hold back what runs close over the ground,
  the harder the faster: `v /= 1 + at.dt * P.rock * length(at.v) * exp(-max(at.wall, 0.0f) / 0.03);`. In `shots/surge`, over rock with bumps of a few
  centimeters, `rock` = 0.4 per meter came close to the film and 2 was far too much. Find yours by comparing when the front arrives.
- A source in view must not look like one: keep it out of sight if you can, let its depth run out to nothing at the sides and give its top noise at several sizes. Else it shows as a flat slab.
- `clear` is how far light gets; `murk` is what deep water sends back.
- White water is water with air in it: every particle carries a share of air, and the renderer scatters light in it as in a cloud.
  `aerate` is how readily churning water takes air in, `arrives` how white it is when it leaves a source, `foam` how many seconds
  the air stays. A film under some 2 cells deep loses it ten times sooner.
- `pays` (0 to 1, default 0) is the share of the lift from evening out the particles that fast water pays from its speed. Take 1 only for water that sloshes
  in a closed tank for more than half a minute: at 0 its waves grow again by themselves. Leave it at 0 where water runs over ground or a shelf (see the limits below).
- `spray` throws loose grains on top of that. Set it to 0 for one connected, smooth body of white water.
- `rests`: seconds that thick foam stays on quiet water (slower than about half a meter a second), while `foam` rules where the water runs. With `foam` 2 and `rests` 10 a chute shows thin lace soon after the wave, and the pool below it keeps its white bank.
- `wet` and `dries`: with `"wet": [0.65, 0.68, 0.72]` everything solid that the water or its drops touch keeps only that share of its light, and shines a little; a drop wets a place less than running water
  does. It dries over `dries` seconds. The account is kept by place, not by object, so what moves leaves its wetness behind: for still sets. Previews show it, Blender's finals not yet.
- Drops are smeared for as long as the shot's `shutter` is open (half a frame if it names none). Daylight films are often crisp: 0.1.
- The preview draws water in our own renderer. `--final` hands Blender the surface with its foam, the drops and the mist.
  In a preview the surface, the mist and the map of wet places stay on the graphics card from solver to picture; only the drops in the air come over to be drawn. A final brings all of it over.
- One body of water per shot so far, `water` or `sheet`. It does not yet drive gas; only its flying drops can leave mist in one (`lose` in [programs.md](programs.md)).
- **What stops it:** objects of the set, still or keyed in Blender. Pieces of a `rigid` step only if you name them: `"hits": ["/Set/Tank*"]`, the object's path with `*` for its pieces.
  They push the water; it pushes them only if their `rigid` step says so, see below. Walls should be at least two cells thick, or water gets through.
- `PRESSURE_FAILED`: the water was squeezed too hard, as between pieces that close on it. A slightly different `cell`, such as 5% larger, often gets past it; or give the water a way out of
  tight corners. Two warnings come earlier: `WATER_CROWDED` (a cell holds far too much water) and `WATER_TOO_FAST` (faster than falling, pouring in or being struck explains).
- **Falling pieces can still squeeze water to impossible speeds.** A tank that tips over and bursts reached 31 m/s, and a little water was outside before its legs gave way (cells of 5 cm). `WATER_TOO_FAST` stayed silent there, because the falling pieces raise its limit; `WATER_CROWDED` came. Look at `fastest_mps` yourself: a fall of 5 m gives 10.

## Water that pushes: floating, tanks that burst, rubble in a flood

Name the water step in the `rigid` step, and both move each other. `stoked new NAME --from tank` is a shot of it.

    "fall": {"do": "rigid", "pieces": "pieces", "pushed_by": "water", "densities": {"/Set/Crate*": 260}, ...},
    "water": {"do": "water", "program": "water.metal"}

- All pieces of that step float or sink by their density, are carried off, and dam the water up; `hits` is not needed for them. `density` holds for all, `densities` for parts by path (kg/m3: light crate 100 to 300, wood 500, brick 1900,
  concrete 2400). The water's own `density` is in its header.
- **Joints feel it.** A wall breaks when the water on it bends or shears it past `strength` and `shear`. The report says under `standing` how hard the joints are loaded before anything moves, 1 being the breaking point.
  By hand: a wall `t` thick, held at its foot, with water `H` deep is pulled there by 9810 x H^3 / t^2 pascal, less its own weight. Pressure grows with depth, that pull with its cube.
  The glue takes every joint for a square of its area, so that sum holds for a wall cut into pieces about as wide as it is thick; one long joint is stronger than it should be.
- **Fill it to the walls.** Let the body of water reach into walls and pieces: what lies inside solids is left out, and a slit left open means a blow when the water falls into it. Put flat walls on borders of cells (`min` plus whole
  `cell`s): then the load is right from the first moment; standing across cells, a test tank began 13% too low and got a blow of 1.5 times its load within the first tenth of a second.
- A piece that stands on the ground unglued is lifted by water that creeps under it (`joints` with `times` 0 if it touches): mean pressure along its edge on all of its foot, at once.
- **In the report**, `pushed`: `at_start_kn` (how hard the water presses on each object before anything moves; hold it against a sum by hand first), `most_on_one_kn`, `given_ns` and `taken_ns` (momentum the water gave and
  the pieces got; they differ by what is still on its way), `fastest_mps`, `squeezed_cells` (water shut in between
  closing pieces that had to give in: above twice the pressure of a fall through the whole `size`, or the square of the speed it comes in with, no cell presses harder, for pieces are not as rigid as the solver takes them).
- `exchanges` (4) is how often in a frame pieces and water tell each other. A push that turns round hard is taken over in smaller parts, what is held back is paid later. `PUSH_SWINGS` means that was not enough: double it. `PUSHED_TOO_THIN` means pieces under 1.5 cells: they are pushed too little.
- The water is computed twice, once with the pieces and once when the shot is drawn; the first is saved with the fall.
- One `rigid` step and one `water` step together. `sheet` does not push; its `floats` only carries things. Chunks that pieces are ground to (`hard`) neither push nor feel water, nor do bits and riders. There is no friction of water along a face,
  only its pressure, so a thin plank lying along a stream is carried a little too slowly.

**How.** The pressure that keeps water out of a piece is what pushes it: over each cell face, the closed part of the face times the pressure there, with the pressure taken as a straight line within the cell. So a body under still water loses exactly
the weight of the water it takes up, however it lies in the cells. Sums are whole numbers of 64 bits, so it repeats to the bit. Tested against sums by hand: drafts of floating blocks, load and breaking point of a dam, weight of the water in a tank. (`wall_push` in `sim/src/water.metal`, `rigs/src/pushes.rs`; tests in `rigs/src/pushes_tests.rs`.)

## Thin water: floods, runoff, puddles

The step above needs some six cells of depth. Water a few centimeters deep that runs over a yard or down a street is a job for `sheet`, which keeps
one depth and one speed for every place seen from above (shallow water). It holds a channel of a hundred meters and a film of a millimeter in one run, in about a minute.
Everything stands in the shot file; `stoked steps sheet` lists every setting and its default. `shots/flume` is an example.

    "flood": {"do": "sheet", "on": ["/Set/Pad", "/Set/Channel*"], "pools": ["/Set/Tank water"], "early": 12,
              "min": [-84, -5], "size": [97, 10], "cell": 0.015, "drawn": [[-3, -5], [13, 5]],
              "rough": 0.012, "rougher": {"/Set/Channel*": 0.02}, "wet": [0.4, 0.4, 0.4], "floats": {"/Set/Plank": 12}}

- **Cause first.** Fill a tank (`pools`, let go when the step begins, `early` seconds before the first frame) or keep a source running (`inflows`). Waves then come by themselves:
  water running faster than about twice `sqrt(9.8 x depth)` breaks up into roll waves, a widening channel throws slanting ones.
- **Speed** comes from `rough` (Manning's number): speed = depth^(2/3) x sqrt(slope) / rough. Measure the film's speed at two times, then set `rough`; the volume sets how it dies down.
- **Waves.** `uneven` says how much faster the surface runs than the bottom, against the usual profile (Chow 1959): 1 is a smooth bed, 2 to 3 suits bumps nearly as high as the water is deep.
  Low gives a few tall surges far apart, high gives many low ones close together. If the film's waves are closer than yours, raise it by halves, and stir less. `mixes` evens out speeds (Elder 1959) and rounds the smallest waves.
  `gusts` lets the drag of the bed come in bursts, `gust` meters wide, from which new waves grow; as wide as the channel, a burst sends a wave across all of it. The strength is a matter of trying.
- **White.** `aerate` is how readily churning water takes in air: from the drag of the ground, and where fast water runs into slow. It rises out at `bubbles` m/s, so thin water clears first,
  then floats for `foam` seconds and gathers where the surface closes. `whiteness` is how it looks; `clumps` (0 for even, 1 to 2 for lace) gathers it in threads along the flow, finer than the cells carry, and leaves the mean as it is.
  `skin` is how hard water must churn on steep ground to turn white: 40 by default, less keeps a chute white while it runs thin. `rim` (0 to 1) whitens the front where it runs over dry ground.
- **Eddies** (`stir`, `eddy`, `renew`) come off the rough ground and ride along. They turn the water without piling it up, and break up fronts and foam. Too much and the waves break into lumps.
- **Edges.** Still water stops creeping at a depth of `clings`. What was wet stays dark by `wet`. `clear` and `murk` are the silt: clear 0.01 hides the ground under a centimeter or two.
- `shutter` smears what the water carries, `floats` picks up still objects and carries them.
- It cannot fall free, splash or curl over. Use `water` where that is seen. One of the two per shot.

Tests in `sim/tests/sheet.rs`: still water over bumps, Ritter's dam break, Manning's speed on a 31 degree slope, roll waves and how `uneven` tames them.

How the 3D step works: eight particles per cell carry the motion (APIC blended with FLIP), a multigrid solver on the grid keeps
the volume, a second round of the same solver evens out the spacing. Sums on the grid are whole numbers, so a shot
repeats bit for bit. Spray, foam and bubbles are born where water crashes together or swirls, then move by how much
water is around them. Air enters where the surface is rough and churns (Weta, 2022; sliding along a wall does not count),
bubbles rise at 0.2 m/s to the surface and burst there six times sooner than inside the water, floating foam gathers where the surface closes and draws together, and dense foam lives longest.
The surface is built from stretched blobs (Yu and Turk, 2013), and keeps the volume to some 5 percent. Tests are in `sim/tests/water.rs`; the dam break is checked against Martin and Moyce (1952).

What the 3D step does not get right yet (cells of 5 cm in a tank 3.2 m long, over 72 s, and a dam 11 cm high in 32 cells):

- **A long slosh gains energy.** With `pays` 0, the default, the energy rose in 11 of 25 swings. `pays` 1 cures that, and has two faults of its own, which is why it is not the default:
  a thin sheet on a slope of 15 degrees runs at 0.66 m/s where it would reach 1.31 without friction, and water falling onto a shelf keeps a cell over 16 times full for 20 frames.
- **Sloshing then calms too fast.** With `pays` 1 the energy falls in every swing, but by about 3% a second. We estimate, and have not measured, about 0.3% for a real tank of that size.
- **The period of a low wave drifts**, from 2.77 to 2.90 s in twelve swings with `pays` 1 and from 2.78 to 2.86 s with 0.
- **The front of a dam break runs too fast from T = t sqrt(g/a) of about 3 on**: 5.7 lengths out where Martin and Moyce measured 5.2. Until T 2.2 it is within 0.15 of theirs. The height stays within 0.05.
