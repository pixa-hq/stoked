# Foundation

First time here? Read [start.md](start.md), then [programs.md](programs.md) if you write a gas program. This file is the reference behind them: how the engine works and why.
All settings with units and defaults: `stoked steps`.

Stoked is a headless effects engine that coding agents direct. Blender supplies the scene and the final
render. Everything between is Stoked's own: simulate, preview, compare with footage, adjust.
Measuring footage and holding a render against it is described in [footage.md](footage.md).

## A shot is a text file of steps

Each step has a name, a kind and inputs. A step may read anything an earlier step made.

    {
      "scene": "tower.blend",
      "steps": {
        "pieces": {"do": "fracture", "of": ["/Set/Tower/*"], "size": 0.8, "seed": 4},
        "fall":   {"do": "rigid", "pieces": "pieces", "on": ["/Set/Ground"], "strength": 2.5e6, "shear": 4e6,
                   "charges": [{"frame": 10, "min": [0, 0, 0], "max": [4, 4, 3], "push": 5, "crush": true}]},
        "dust":   {"do": "gas", "program": "dust.metal"}
      }
    }

A finished step is saved under a hash of its settings, its inputs and the engine version. Changing the dust
never re-runs the fall. Steps are kept in `$XDG_CACHE_HOME/stoked` or else `~/.cache/stoked` (on a Mac `~/Library/Caches/stoked`), or in the folder `STOKED_CACHE`
names: give each of several runs at once its own if results get mixed up.

How large that folder gets: `grains` keeps its newest 30 GB, the other steps together 4 GB. But what a `grains` step used within the last two hours always stays, so many drafts in a
row go past 30 GB. As a size to go by: 1.16 million grains over 180 frames take 4 GB. (Sparks keep their lit sets beside their takes, in `.stoked/cache`, up to 10 GB.) Everything in it
can be made again: delete it whenever no run is going. `stoked doctor` says where it is, how large it is, and what is free on that disk.

`stoked shoot` says on the error stream which step it is in, with frames done and time to go. Its answer on the output tells, for each step:
which objects the pieces of a `fracture` came from (`which`; every single one in `pieces.json`), `joints_too_small`, pieces without any
joint (`unjoined`), and the `cache` folder a step was read from or saved to. `programs` holds the header settings that ran, the shot's
`controls` included. Read `warnings` first. `stoked fall` runs a shot up to the rigid step only: see [match.md](match.md#the-fall-without-pictures).

## What steps pass to each other

| Kind    | Holds                                             | Example                       |
|---------|---------------------------------------------------|-------------------------------|
| points  | position plus any named values                    | sparks, spray, grit           |
| pieces  | convex solids, a pose per frame, bonds            | fractured concrete            |
| surface | triangles plus any named values per point         | water, cloth                  |
| grid    | named values per cell, stored in 8x8x8 tiles      | smoke, heat, flame            |
| events  | time, place, velocity, amount                     | a bond broke, a piece landed  |

Pieces become ordinary scene objects, so the renderer, the gas walls and Blender need nothing special.
Events are how destruction makes dust: a gas program reads those near the point it is working on.

## Finals

Options, layers and how a stopped render goes on: [finals.md](finals.md).

`stoked shoot shot.json --final` writes `final.blend` and `final.cache` beside the pictures, then renders the frames
asked for from that file. Only the frames rendered have smoke, meshes and points in the cache; leave out `--frames`
for a file that plays in full. Keep the two together. The file needs Blender only, not Stoked. The scene's own file
is never written. In the copy, the effect is in the collection "Stoked", objects that broke are hidden, and render
settings are set for finals. A world with `stoked_zenith` gets the preview's sky; the scene's own is kept.
Running again replaces `final.blend`, so save changes under another name.

`cli/src/finals.rs` is the one place where steps hand over what they made. Call these on `Final`, frame by frame:

| Call     | For                         | In Blender                                                      |
|----------|-----------------------------|-----------------------------------------------------------------|
| `pieces` | rigid pieces, once per shot | one mesh, moved by a table of poses held in the .blend          |
| `mesh`   | water, cloth                | `name.0001.ply`, read per frame; its points may change each time |
| `points` | grit, spray, sand           | the same, drawn as balls                                        |
| `volume` | smoke, fire                 | `name.0001.vdb`                                                 |

Give `mesh` and `points` a velocity and they blur with motion; pieces always do, smoke does not. Pictures get the
preview's exposure, haze, glare, film and white; the plain light is in the EXR files beside them.

A preview's smoke color says how bright a thick cloud looks. Finals convert it to light kept per bounce in `write_vdb.py`.
Smoke is lit as in nature in both. Only with `"light": "fitted"` dark and tan smoke (darkest channel below 0.7) keeps the look shots were tuned to: a measured
table, and a sky 3.6 times brighter for light that comes straight out of smoke. Delete the Light Path nodes of the world for
the physical sky. A final has one sky, so white and dark smoke in one shot get one in between; the render says so in a NOTE.

## Gas programs

A gas program is a `.metal` file: a JSON header in a comment, then `react`, `push` and `look`. `stoked steps header` explains
every setting. Worth knowing:

- Gas in a cell that a solid fills is thrown away: what a program makes there is not seen. Walls also stop the light of fire.
- Where smoke and flame are both below 0.0001, `look` is not asked and nothing shows.
- Layers do not feel each other's gas, but the fire of one lights the smoke of the others.
- Layers whose boxes overlap are drawn as one smoke: every ray walks all of them together, front to back, and their order in the file changes nothing you can see
  (`halves_of_a_cloud_look_like_the_whole`). Known limits: where two layers both burn in
  one place, that spot came out up to 5% off, and a layer gets no shade from the sky side for smoke of another that lies outside its own box (up to 11% in the worst spot).
- `frames` may begin before the shot does (`[-70, 144]`), for a fire that already burns in the first picture. `at.time` is negative until then.
- Thin smoke shows its own `glow`; a deep one converges to it if `glow = density * light`. Then `light` is the color on screen, whatever the depth.
- `heat` and `dye` mean what the program makes of them. Unused, either can carry a mark along: soot beside pale smoke, burnt gas.

**Fire.** `burn_in_air` burns where fuel meets air, `burning` says how hard, `cool` cools by the fourth power, `blackbody` gives the light
of a temperature, the same as for sparks. Use `burning(g)` as density, one multiplier on `blackbody` for the whole shot, and no other coloring:
orange, yellow and white come from how each color clips. For that set `"video": true` in the shot's `look` when the film came from a video camera.
`shots/shopfire/room.metal` is an example.

`exposure` in a look is a number, or `[[frame, value], ...]` when the camera closed down during the shot. The rest of a look: "The camera's response" in [match.md](match.md).

**`light` in the header of a gas program** names how its smoke is lit, in previews and finals alike.
Leave it out, or write `"fitted"`, for the light all shots here were tuned to: quick, but smoke darker than 0.7 comes out darker than real, and finals make up for it with a table and a
brighter sky. `"followed"` is **experimental**: it follows the light from bounce to bounce, comes much nearer to real scattering in our tests, costs more, and needs its own colors: one that looked right in the old light is
too bright in this one. A final stays within 13% of its preview: tan and
light brown smoke comes out up to 13% brighter in Blender, dark and white smoke within 4%. The default stays within 20%.
All gases of a shot name the same, or you get `TWO_LIGHTS`; powder over snow follows them, and the spray of water has a `light` of its own.

Followed smoke is lit bounce by bounce, and nothing is fitted (`smoke_followed.metal`): the first and second bounce by rays, all later ones as diffusion, which stops at walls and floors.
Its color says how bright a thick cloud of it looks under an even sky, for dark, tan and white smoke alike. Lamps, sky, ground and fire light it. All bodies of gas, up to 8,
shade each other and the ground, and are seen in reflections.

`render/src/followed_tests.rs` holds it against clouds in which every bounce is followed: sun in front, beside and behind, sky, fire, a wall, thin and thick, any `forward`.
Its tables are run by hand (`cargo test --release -p stoked-render table_of_ -- --ignored --nocapture`): `table_of_other_clouds` holds clouds nothing was tuned on,
`table_of_books` counts the light itself, `table_of_settling` shows whether the solver has come to rest.

Known limits of the followed light, as measured:

- The first bounce holds 3 to 11% too much light, because the soft edge of the smoke is counted a little too thick.
- Behind a wall smoke gets a little light that is not there: 2.6% of the lit side, where 0.3% is real.
- Light that goes on for very many bounces has not quite come to rest after the rounds a picture gets. How far off that leaves the dark side of a very thick, nearly white cloud is not measured for the present solver; with plain rounds it was 11.5%.
- On eight clouds nothing was tuned on, two of them cut from shots, it is typically off by a factor of 1.14, and 9% too dark in the middle: from 0.74 to 1.12 of real for nine places in ten. Worst with the sun behind (1.19).
- No finished shot has been drawn in it yet.

## Carrying smoke

Smoke, heat, flame and dye are carried so that none is made or lost: over 300 steps in a closed cloud every total stays within 0.5%, no cell falls below 0 or gets thicker
than the thickest was, and a ball carried once round stays sharp (`carrying_keeps_every_amount`, `a_ball_carried_round_stays_sharp`).
Each cell reads where its gas comes from, the books of what every cell gave are settled within blocks of 8 cells, and the blur of reading between cells is
taken back as flows between neighbors that are cut where they would pass the range read (flux-corrected transport, Zalesak 1979).
Smoke, flame and dye are shares of the gas: where gas swells (`g.expand`) it fills more room at the same share, so the total grows. If the gas you let out is clean, thin what is there yourself
(`g.smoke *= 1 - in`), as `shots/shopfire/room.metal` does (`swelling_gas_keeps_its_shares`).
What a program adds or takes in one step may be less than the last of the three digits that smoke is kept with. That digit is drawn by chance, in proportion, so the amount is right on average however short the steps
(`short_steps_lose_no_smoke`). Shots with `"carry": "old"` still cut it off.
What still takes smoke away: open sides, your own `react`, a moving wall that swallows a whole block, and tiles so thin that they fall asleep.

`"carry": "old"` in the header carries smoke by an older, simpler way: its correction leaves every overshoot and cuts every undershoot, which makes smoke from nothing, up to 17 times
the start in 600 steps with `churn`. It is there only for the shots here that were tuned to it; the report warns. Do not use it in new ones. Take it out when such a shot is set again, and expect less smoke:
sources that were tuned to the old way are too weak.

The wind carries itself more sharply too: a value past its range is brought back to it, not thrown away. An eddy four cells wide that drifts at 10 m/s loses 11% of its energy in a second (`small_eddies_ride_on_the_wind`).

Eddies as small as the cells need an end, too. In air they hand their energy on to smaller ones within about one turn (Kolmogorov 1941); a grid has no smaller ones. Every way of carrying wears them down a little
in each *step*, so with many short steps hardly at all, and the sharp one (the correction of MacCormack, which can make [new extremes](https://www.academia.edu/13497521/An_Unconditionally_Stable_MacCormack_Method))
even feeds them: without a cure a closed box of swirls with no source had more energy after 4 s than at the start at 16 steps a frame (34 against 24, where 0.2 is right), most of it in waves two cells long, and `curl` fed it further. So the wind now loses, each *second*, what such eddies would
pass on: the part of the wind that changes from cell to cell, times its own speed over the cell (`calm` in `sim/src/gas.rs`, 3 turns). Eddies wider than about 8 cells do not feel it. The 3 was not chosen by eye: 64 cells then hold most
nearly what 256 cells hold, averaged down, within a factor of 1.9 for each size of eddy. The same box then ends within 7% at 4, 8, 16 and 32 steps (`wind_left_alone_dies_down_at_any_step`).
Shots with `"carry": "old"` keep their old wind; with `billows` and without `churn` that one can still run away. The report warns when the wind is mostly noise of the grid (`wind_roughest` above 1.1; healthy wind stays under 1).

Small eddies need small wind cells above all: at `ratio` 1 the wind is as fine as the smoke, which gives torn small puffs where `ratio` 4 gives smooth
lobes, for 64 times the wind cells.

## How much smoke a source gives

The amount follows from what breaks, is pressed together or is let off, not from the size of the cells. A source is as wide as what it gives off (a ball that holds the air of `at.crush` or the gas of
`at.blast`, the disc of the face that tore), and it is given in full beside the ground and inside falling pieces: within 2% on five grids (`sources_give_the_same_on_every_grid`).
Keep it so in your own program:

- **No cap and no killing in `react`.** `g.smoke = min(g.smoke, 5)` makes the amount depend on how many cells the source touches: with it, wind cells half as large gave `frameblast` half the dust. Hide what must not show in `look`:
  `l.density *= 1 - smoothstep(0.6, 0.9, at.solid)` for dust inside solid pieces.
- **Say how thick the dusty air is.** `g.smoke += P.feed * at.crush * at.dt` with `feed` 3 lets out air that holds 3 units of smoke. So 1000 cubic meters pressed out give 3000 units on any grid.
- **No threshold on `at.solid_v` for a source**: which pieces share a cell changes with its size. `at.crush` counts only what packs closer together than it ever was.
- What the wind itself picks up (`length(at.v)` near the ground) does change with the grid, for a finer wind is faster in places.

## Small swirls and soft edges in gas

`wisps` adds swirls the coarse grid cannot hold, in two sizes, or three from `ratio` 4. They ride on the flow and are renewed when
it has stretched them to twice their size. `mix` spreads smoke where the air is rough, as still smaller eddies do. For dust in
the open, start with cells one or two pixels wide, `ratio` 4, `curl` 0.15 and `mix` 0.1. In `look`, a steep curve on smoke
gives every lump a rim like dough; plain density does not.

`wisps` only roughen the smoke; they do not stir the air. A big dense cloud then grows a few smooth round balls with an even, hammered skin.
`billows` puts the missing eddies into the motion itself: every size from `billow_size` (meters) down to 2.5 motion cells, strongest where smoke slides
past still air, none in calm smoke. 1 is about natural, 0 is off (the default, and then nothing changes), 3 the most. Set `billow_size` to a quarter or a
third of the cloud's height; it must be at least 4.5 motion cells (`cell` x `ratio`), and the error says so: smaller ones drive themselves and carry a front up to a fifth too far. Lower `wisps` to about 0.7 with it.
Cost: 6 ms a frame for 2 million motion cells and 3 steps, 14% of that simulation; nothing when off. If smoke still balls up, look for `g.expand`: gas that swells blows bubbles, and `billows` cannot hide it.

**Big clouds that must stay lumpy: `churn`.** `wisps` follow the spin of the moment, so they die as soon as a cloud slows down, and what is left is a few
smooth balls. `churn` 1 (natural; 0 is off, the default, and then nothing changes; 3 the most) gives the gas a memory of its small eddies: shear feeds them, the gas carries them
along, and they spend themselves over seconds, large ones last. They stir the smoke at every size from 6 motion cells down to 2.5 smoke cells. Smaller
than that no cell can hold anything, so the renderer adds *curds*: it reads the smoke from where those eddies brought it, down to 2.5 pixels.
Blender gets them as a density grid twice as fine, unless that would pass 600 million cells; then it goes without.
It takes the place of `wisps` (set 0) and needs `ratio` 2 or more. Use it with `mix` 0 and `spread` 0 or small: both blur away what churn makes. Keep `billows`; they are larger.
Cost against `wisps`: 88 to 112 ms a frame for 43 million smoke cells, 192 to 210 for 121 million (GPU shared with another job); drawing hardly changes.
It mixes more: a cloud may come out taller or run less far. Thin smoke gets no curds, or they would break it into crumbs.
Detail is not even: where the wind still drives the eddies it goes down to the smallest, and where they only die down the small ones go first, so calm faces turn smooth.
With `churn` the motion also takes the safe step in place of the loose one `billows` need: the loose one adds energy, and a cloud at rest speeds up by itself.
If your own `push` adds turbulence that grows with the gas's speed, it does the same: turn it down first when an old cloud will not calm.

**Dust that fades with age: `dusty`** (0, off, the default; 1 is the rate at which turbulence evens out what it carries; 3 the most; needs `churn`). As the small eddies turn over
they wear lumps, gaps and curds down into even haze, and spread it over the rim: crisp when young, soft when old. Smoke is neither made nor lost, haze keeps its dye, and walls stop it.
`look` sees it as smoke. Where nothing stirs, nothing fades. Too much of it makes an old cloud look like wax: compare contrast inside the cloud with the film, at several ages.
It goes within seconds where a program makes its smoke fade.

Real dust is crisp when it is thrown out and blurs as it hangs. `calms` (seconds; also read under its older name `settle`) lets the added swirls die down in old smoke, the smallest first;
`spread` (m/s) widens and blends its lumps, so that a puff is about `spread` times its age wider on every side. Start with 3 and
0.15 for a dust cloud 20 m across. With either one on, a program reads `g.age`, the seconds since the smoke there was let out:
use it, not the time of the shot, to thin and pale old dust. New smoke let out into old makes it younger.

**`push` sees neither `g.age` nor `g.dye` unless the header sets `"marks": true`.** Both are 0 there otherwise, so "old dust rises" or "earth stays low" silently
does nothing; `shoot` warns of it. With marks on, a few m/s2 of lift is plenty: 6 took a 28 m dust cloud to 40 m in three seconds, 15 made mushrooms. Brake what
rises by the square of its speed (`v.z /= 1 + v.z * at.dt / 20`), as a plume is by the air it drags along. Older shots leave it off and are unchanged.

## Rules for speed

1. Data lives on the GPU from birth to picture. The CPU submits work and reads small totals.
2. No waiting inside a step. The GPU decides its own amount of work through indirect dispatch.
3. Visit only what is alive: tiles for grids, lists for bodies.
4. Keep hot data apart from cold, and small enough that a neighbor costs one cache line.
5. Solve for small numbers. Bodies are solved for their movement within a step, not for world position.
6. The same input gives the same output, bit for bit. Nothing may depend on which thread came first.
7. Measure before and after. `STOKED_PROFILE=1` lists GPU time by pass.

## Rigid pieces

`sim/src/solid.rs` cuts convex solids into Voronoi cells and finds the faces neighbors share.
`sim/src/rigid.rs` and `rigid.metal` move them with Augmented Vertex Block Descent (Giles, Diaz, Yuksel,
SIGGRAPH 2025), written for Metal. Shared faces are glued by bonds. A bond breaks when its tension, bending
or shear exceeds the material's strength.

`sim/src/blows.rs` and `steel.metal` add what happens beyond cracking. All of it is set on the `rigid` step:

| Field     | Meaning                                                                                              |
|-----------|------------------------------------------------------------------------------------------------------|
| `stronger` | How many times stronger or weaker some parts are, by object path. Below 1 they also crush at that share of `crush` |
| `steel`   | Share of a joint that is steel, by object path: `{"/Set/Tower/Slab*": 0.01}`. The poorer side counts  |
| `joints`  | Joints unlike the parts they join: `[{"between": ["/A*", "/B*"], "times": 0.1, "steel": 0.005}]`. `times` is the strength of the concrete in the joint, in place of what `stronger` gives; `steel` is the share of bars, which take over once that concrete has cracked. Weak `times` with some `steel` is a hinge that sags; weak in both comes apart. Either side may be a support from `on` |
| `crush`   | Pressure, Pa, above which no contact pushes back: what breaks in the material as it is run into. It sets **how fast a building sinks into its own rubble**: high (3e7, concrete), and floors stop each other unless `hard` grinds them; low, and the fall goes on at a steady speed, the faster the lower. A stripped steel frame fell at a steady 9 m/s with 1.1e6 |
| `riders`  | Still objects that are only drawn: each rides on the piece nearest its middle, which is then not drawn |
| `skins`   | Still objects that are only drawn and bend with the pieces near each point: grids of thin bars, cladding, beams of floors that sag. The pieces stay in view |
| `tear`    | Stretch at which a connected part of a skin lets go and rides on one piece; 0.3 |
| `press`   | Pressure, Pa, that crushes a joint; concrete 3e7. Without it a column carries any load and never crushes |
| `stretch` | Meters a bar stretches before it tears (0.15). Longer lets slabs hang and bend further                |
| `hard`    | Impact energy, J/kg, that turns a one-meter piece to rubble. 0, the default: never                    |
| `pushed_by` | The `water` step that floats, carries and loads these pieces, `exchanges` times a frame; `densities` for parts that weigh other than the rest. See [water.md](water.md) |
| `rubble`  | How many chunks may appear in all (6000), six per piece. Pieces that find none left stay whole        |

Four bars stand near the corners of each reinforced joint and take over once its concrete cracks. They pull like
springs up to their yield force, then stretch at that force, and tear.

`World::push` is the one door for forces from outside: a force and a moment on any pieces, held until the next call, which move them and strain their joints like weight. Water uses it.

`hard` adds up over a piece's life, and smaller pieces take more (Bond's law: with one over the root of size). A fall
of 10 m is about 100 J/kg; 280 is concrete by the book. A ground piece is cut into chunks that fill exactly its space, so
no solid is lost, and a building comes to rest on its own rubble. Chunks are not ground again.

For concrete that folds and tears by itself, give it the strength it has: `strength` 4e6, `shear` 6e6, `press` and `crush`
3e7, `toughness` 0.02, slabs and columns 0.8 to 2% `steel`. Ten times that, and a tower falls as one stiff box or stops
halfway. `shots/implosion/unstaged.json` does this with blasts on columns and core only, and nothing crushed by hand.

To make a tower lean and drop, as `unstaged.json` does:

- Fire the front columns and the core first, storey after storey from the bottom, or a clean slot opens. Leave the back
  columns as a hinge (`stronger` 15, `steel` 0.04) and cut them about 1.5 s later. The block turns about them meanwhile;
  which columns stay sets the direction.
- Take out eight storeys, not two: what is left standing slows the fall. Set `stronger` of glass to 0.02, or it props up floors.
- Tie the storeys above (`stronger` 1.5 to 3, `steel` 0.03, facade included), so that they fall as one box. Their core is cut
  beforehand (`stronger` 0.3), or it punches through the roof.
- To make a wing shear off along a crease, look at which way its floors slope in the film: they hang from what still stands. In
  `unstaged.json` the wing's outer column stays, the columns along the crease go two seconds in, the wing hangs on the main
  floors by a weak joint (`times` 0.05, `steel` 0.003) and sits loosely on its column (0.1, 0.003). Ten times more steel in the
  crease drags the column down and nothing shears; half of it, and the wing slides past in one piece without its floors bending.
- Joints of one strength make a neat striped box. Draw strength and steel of crease, wing slabs and wing walls anew for every
  storey (`steel` of the crease 0.0012 to 0.008, slabs and walls a tenth of the main block's): then each floor hangs at its own
  angle and dark gaps open. To let floors sag under a crown that stays whole, also cut the columns beside the crease up there.
- Dust that should roll before it climbs: `heavy` 10, `air` 0.7. Let out more of it instead of making it lighter.
- To brake the block as rubble packs under it, leave core walls uncut in the storeys below: two of five walls in storeys 3 to 7 at
  `stronger` 0.15 and 0.8 took it from 18.9 to 12.7 m/s. Uncut columns topple and brake next to nothing. The side where walls stay
  comes down last, so they steer the lean too.
- A charge with `gas` follows the pieces whose middles lie in its box. A box that holds none stays where it is, in the open sky.
- No two charges alike: vary amount and moment, leave some out, and make one much bigger. A tidy row of puffs looks staged.

A cluster of glued pieces is rigid, so by itself it would stop anything that hits it before it cracks. When glue breaks
under more than sixteen times what it can carry, the step is therefore taken again without it, up to twelve times,
if a blow of some force landed there.
Known gap: four steps a frame take too much speed from what breaks through. A 16 t block at 20 m/s leaves a weak wall at
13.8 m/s with 4 steps, 15.0 with 16, 16.6 with 64. The likely cause, not yet tested: pieces broken loose in a step still
take the block's speed as whole, rigid lumps over that step. The test allows 2.5 m/s for it.

`STOKED_ENERGY=1` prints the energy of every frame: apart from charges and pieces coming loose from the ground, the sum
of height and motion must not grow.

Bodies are joined only where faces touch within 2 mm, over more than a thousandth of `size` squared. A slab on a thin column can fall short of
that: the report warns and counts them. Name such objects in the `fracture` step's `whole`: they are not cut, and keep small joints.
Pieces without a joint fall from the start, and 12 frames of settling come before the first frame.

**The stress solve in one launch.** On NVIDIA cards all passes of the solve run in one launch whose groups meet after every pass; the bits are those of a launch for each pass, which `STRESS_EACH=1` brings back. If a group ever fails to arrive, the run stops after about 7 s with the error `STUCK` instead of hanging. On an idle L40S this took the fall of `unstaged` to frame 130 from 41.9 to 34.9 s, and that of `collapse` to frame 1060 from 10.2 to 9.6 s. Metal has no such meeting of groups and keeps a launch for each pass.

**Only joints hold a piece.** A part on a fixed support bears its weight through its joints and nothing else. The loads in beams that hang, lean and stand out
level now match the textbook within 1% when solved finely (test `joints_of_a_beam_bear_what_the_textbook_says`); the usual target leaves an error of about 1% of a joint's strength.

**Stresses that cannot be trusted are told.** The stress solve in a `rigid` step ends in one of four ways, and the report's `stress` counts them: `solved`; `at_limit`, its rounds ran out;
`broken_down`, numbers below nothing where that cannot be; `not_a_number`. The last stops the run with `STRESS_FAILED`, naming step, frame, bond and the two objects. The other two put a warning before all
others: in how many steps, the first, and the largest error left (`worst_error`, times what is good enough). What breaks in those steps may be wrong.
`STRESS_TELL=1` prints each such step next to the exact answer.
A solve that is not done after 128 rounds, as under a blow, goes on: what is left of the load is worked out afresh from the answer, and up to 2048 more rounds follow. It counts as solved only if a
fresh look at what is left agrees. If the rounds break down twice, or that is not enough, each piece is solved alone in turn, which is slow. `mended` counts the solves that went on, `alone` those that
came to the last. The groups keep W, where W Wᵀ is the inverse of what holds them, and not the inverse: 32 bits cannot hold soft and stiff ways side by side in that, and the solve would break down.

Known limit: now and then the solve still finds no answer for a cluster in free fall. Over `unstaged`, `collapse`, `frameblast` and `ttower`, two starts each, that was 10 of 11,146 solves. It can come many steps in a row: one fall of `unstaged` had 14 within 17. The cause is not known. The report counts them, and which joints break in
those steps cannot be trusted. Another start, `density` changed by a millionth, usually does not meet the same one.

**Where the energy goes is told too.** `energy` in the report of a `rigid` step, in MJ over the whole run: `lost` by height and motion; taken by `hits` (straight in), by friction (`slid`) and by bent `steel`; `moved`,
put in by things that move on rails; and `false`, put in by push that the rounds left unanswered. Friction is part of what every impact tells as its energy. Glue takes nothing when it breaks. `balance` is all that was
taken over all there was to take, 1 when solved, and left out where nothing fell. `false_push` is the unanswered push along gravity over the weight of all loose clusters, 0 when solved; beyond 0.2 there is a warning. A small `unsolved` does not mean a small
`false_push`: pushes in a heap are far larger than its weight, and what is left of them mostly points the same way. `STOKED_ENERGY=1` prints both for every frame.

**A push gets through a heap in one round.** The sweeps alone pass it on by a layer a color, and what they left in a heap pointed down: `unstaged` was pushed down by 2.3 times its own weight more than anything
real pushed it, though only 2% of all push was unanswered. So before every round runs of 4096, 1024, 256, 64, 16 and 4 clusters, neighbors in memory, each shift as one by the push they leave unanswered (`lean`,
`shove`, `shift_by` in `rigid.metal`). A group need not touch or stay together. Long lists of contacts are read by many threads, 32 each: with one thread a cluster, the cluster that lay on 300 others made the card wait: the groups took a quarter of the whole time of `unstaged`. With it a tower of thirty blocks stands still in 10 rounds; with 8 or 6 rounds it leans, so do not go below 10 where things must stand.

**What the rounds leave over is told too.** That is about contacts, not about the glue above. `unsolved` in the report of a `rigid` step is the share of all push between the pieces that their motion does not
answer when the rounds end, over the whole run; `unsolved_worst_frame` the largest in a frame that has at least a tenth of the push of the busiest. Above 6% there is a warning. It does not see what too long steps
get wrong. For cloth, `unsolved` is the share of the energy to be gained that the rounds left, `cut_short` counts points held back by their limit, and `steps_a_frame` the steps really taken. A push or a
solve that is not a number stops the run with `BLEW_UP`, a cloth solve that breaks down with `BROKE_DOWN`.

How breaks look is set where the cutting is, in the `fracture` step, and by `debris` in the rigid one:

| Field    | Meaning                                                                                               |
|----------|-------------------------------------------------------------------------------------------------------|
| `uneven` | 0 to 1. Crowds cuts in places, cuts some pieces again, knocks off corners. 1 makes about 4 times the pieces |
| `rough`  | Relief of fresh breaks, m (0.04 for concrete). It grows with depth under the old surface, and both sides of a cut get the same, so closed cuts cannot be seen. Ends of torn bars stick out where there is `steel` |
| `debris` | `{"most": 8000, "size": [0.06, 0.7], "deep": 0.02, "gap": 0.03}`: bits that fall from joints once they open by `gap`, many small and few large. The smallest are left out first; the report gives `debris_smallest`. They land on what `on` names but pass through moving pieces |

With `debris`, dust also comes from joints as they open, not from every crack inside a wall. A gas step may set some of
its program's `controls`: `{"do": "gas", "program": "dust.metal", "controls": {"torn": 1.5}}`. More joints break at
honest strengths, so dust per joint must go down.

Every impact is an event with its place, speed and energy. Dust programs read the energy as `at.hit`, in kilowatts
per cubic meter.

For a falling building use `at.crush` instead: the air pressed out where broken material packs closer together than it ever was,
in cubic meters per cubic meter and second. Floors falling on floors give nearly all of it. Let out smoke in proportion, as `shots/implosion/surge.metal`
does, but **do not add it to `g.expand`**: falling pieces already push the air out in front of them and draw as much in behind (a slab drives out 90 to 110% of
what it sweeps). Added again, the tower blows up a bubble: 40 to 70% too much wind at the foot, a cloud a third too tall, big round heads. Some older shots here do so
and are tuned to it. `at.blast` is new gas and belongs in `g.expand`. Falling, turning and flying apart give no `crush`, nor do parts with `dusty` 0. On eight
floors squeezed together it reads 20% high.

Is the air all there? Counted over two falling buildings (`frameblast`, `implosion`), frame by frame: room lost under the sinking roof against air leaving through the sides
below it. At full speed 93 to 103% leaves; 81% over the whole fall, as the last of it leaks up through the broken pile. `at.crush` sums to 94% (implosion 73%) of the same
room: it is that air, not more. So a cloud that stays too low is not short of air. Look for lift on old dust (`marks`, above), and for a roof that sinks too slowly.

## Grains: sand, snow, mud, soil

`{"do": "grains"}` turns closed Blender objects into loose material and lets it fall, pile, crack and be pushed.

    "soil": {
      "do": "grains", "cell": 0.05, "min": [-7, -3, 0], "size": [15, 8, 7], "grip": 0.4,
      "on": ["/Set/Ground", "/Set/Bed"],
      "from": {"load": {"of": ["/Set/Load"], "is": {"like": "soil", "bond": 500}, "color": [0.12, 0.07, 0.05]}}
    }

* `is` is dry_sand, wet_sand, gravel, soil, powder_snow, packed_snow or mud, or an object with `like` and what
  differs: density kg/m3, angle and flowing (degrees, at rest and moving; flowing below angle
  makes it hold, then run), bond (Pa), brittle, uneven, lump (m),
  cap (Pa, what crushes it), harden, stick, thick (Pa s), spread (0 to 1, how readily torn material
  comes apart in the air and fans out), grain and fine (m, its coarsest and finest grains) and drag (1 is real air,
  0 none). Air holds a lone grain back by its own width: 0.1 mm falls at 0.6 m/s, 3 mm at 15, so fines trail and streak.
* `color` is what the grains look like; `inside`, a second color, shows below a dry crust `crust` meters deep, as soil
  is moist underneath. With `wears` (0.2 to 0.5, a shear) grains that tumble lose their dry color, so the top stays pale where it lies and the stream runs dark.
  `dry` (0 to 1) is the share of its bond that crust has: a loose crust runs off first, in streaks,
  and the firm inside follows. That also makes the result change smoothly with `bond` instead of tipping over.
* A source fills its object once, or keeps coming with `"pour": [first, last]` and a `speed`. The stream has the shape of
  the object; `soft` (m) thins it out toward its edge, so that it frays instead of falling as a sharp-edged bar.
* Objects in `on` that move push the grains, and so do the pieces of rigid steps. A wall must be thicker than two
  cells, or be an open sheet. A load slides on it by `grip` alone, however thin it is: `grip` 0.45 holds up to 24 degrees,
  and more in a trough, whose sides rub too. `slip`, below `grip`, is the same once it slides faster than 0.3 m/s: the load
  holds and then goes at once, piles up at the end of the trough and pours over its sides. `rubs`, `{"/Set/Bed*": {"grip": 0.6, "slip": 0.4}}`,
  is both for some of what moves: soil slides on a steel bed, but not on the ground it falls on. What stands still all rubs alike, as the step says. For a thin, fast run over a load that stays, use a loose crust (`dry` 0.2,
  `crust` 0.2) and more `grip`; with little `grip` the whole load creeps out as one thick, slow body.
* **Snow that has lain** (`powder_snow` or `packed_snow` that fills its object, no `pour` or `speed`) is only a shape until something comes near. Then grains appear there,
  and leave the GPU once they lie still. So the object can be the whole field, 100 m wide, at `cell` 0.008; leave `min` and `size` out and the box is laid around what moves.
  Name every object of the field in `of`: objects that touch become one snow without a seam. `"settled": false` turns this off, `true` turns it on for other materials that crush.
  * `cling` in `is` (Pa) is how hard snow sticks to what moves, once it was pressed on: it grows from 30 to 300 Pa times seconds, kept for each spot of the thing. It holds best in corners, under hems
    and on ledges, poorly on flat faces, not at all on sharp edges, and lets go of thick lumps first. 2000 (powder_snow) leaves caps on boots and a white hem. 0 for everything but snow. Keep `grip` low, 0.05: with 0.3 a boot drags up all the snow it touches.
  * `bond` and `brittle` decide the lumps: more gives large, smooth ones, less gives loose crumbs. `cap` and `density` decide how deep a foot sinks and how dense it packs.
  * `blocks` in `is` (m, 0 is none) is the width of the lumps it breaks into: bonds are weak along their borders and even inside, as flaws have it in old snow, clods and wind crust, so whole blocks with
    edges come away. Without it strength varies smoothly and what breaks ends as crumble. Blocks below six cells cannot hold.
  * `packs` in `is` (0 is none; **experimental**, off in every material by name) is how much closer packing strengthens it: the bond grows with this power of the density, and shearing under a load of half of what crushes it, or more,
    packs it instead of tearing it (the critical state of soil and snow mechanics). So the wall and the floor of a footprint end whole. With 0 shearing tears under any load, and every print is lined with rubble. For powder use
    `"packs": 2.4, "cap": 1000, "harden": 6`: pressed in a closed box it then has 326, 376 and 432 kg/m3 at 50, 100 and 200 kPa, measured are 380, 410 and 470.
    Not settled: how much snow a thing lifts out with it still depends on the stiffness (three times as much at 48 m/s as at 96, over five starts); what stays on after shaking does not, within the scatter.
    Such snow needs a stiffer spring than its weight asks for, or it bounces under a foot: left out, `sound` follows from `load` (Pa), the hardest that something presses on it. Leave `load` out too and it is
    the weight of the heap, and where something moves in it at least 40 kPa, a person on one foot: 46 m/s for powder_snow. A truck needs more. The report names the load and where it came from.
  * `crisp` (1 is none) makes the top `crust` meters that many times firmer, so that it breaks in plates.
  * Light goes into this snow and comes out nearby, deeper the lighter the snow is. `color` is that of deep, whole snow; real snow is `[0.97, 0.985, 0.995]`. Darker or bluer colors turn cracks a strong blue.
  * `settle` in `is` (0 to 1; 1 for snow, 0 for the rest) is how closely torn material comes to lie again: 1 is as dense as before, 0 leaves it as loose as it landed, in heaps that are too high.
  * `holds` in the step, `{"/Set/Leg*": 0.2}`, is how well a thing holds what sticks to it, against something stiff and rough (1). Cloth that moves holds less: a coat 5 mm thick on a fold
    2 cm round is stretched by a tenth, and snow breaks at less than a hundredth. Our cloth cannot bend, so say it here.
  * `pieces` in `is` (share of the grains, 0.7 for snow, 0 for the rest) fly off by themselves where the material is torn open fast, sideways too, and land in it again. No mass is made. `toss` is how fast
    against the speed at which it is torn there (1), `flat` how flat they are (0 to 0.95). A grid alone gives every blow back as a dull push, and nothing ever leaps away. It works for sand and soil if you give it to them.
  * A block that breaks off and turns over keeps its smooth top and its edges in the picture; only where grains lost their neighbors is it drawn as crumble.
  * Snow that was pressed is drawn smoother, and light goes less far into it.
* `"powder": 1` in a grains step fills the air with the fines of what is torn, for snow and dry soil alike: the engine makes the gas step, its box and its cells. Only grains that fly apart from each other give any,
  not a lump in flight or what rides on a boot. 1 is about right for dry snow, judged by eye; 5 is thick fog. For a cloud of your own use `dust` and a gas step instead.
* `program` names a Metal file with `bool emit(thread Grain &g, Point at, constant Params &P)`, which may change a
  new grain or refuse it, and `void push(thread Grain &g, Point at, constant Params &P)`, called every step.
* `dust` above 0 makes loose, fast grains and those that land give off events. A gas step in the same shot reads them as
  `at.broke`; its air is also pushed along by the grains and kept out of heaps. See `shots/dump/dust.metal`.
* A pour should be made of grains, with dust only as a thin veil. Grains in flight are drawn as streaks that hide as much as
  real ones of size `grain` would: a share 1 - exp(-1.5 x thickness if packed solid / `grain`), whatever the `cell`. A dense
  stream is opaque by itself, and a few litres a second down a wall already hide it. `solid` (kg/m3, 2650 for stone) is the
  weight of the grain material itself. Draw it without the gas step first; if it looks
  thin then, the flow is too weak, and more dust only makes it a haze.
* When a load lets go is set by `bond`; whether it crumbles or leaves in slabs, by `brittle` (small: crumbles).

`sim/src/grains.rs` and `grains.metal` hold the solver, a material point method: grains carry mass and strain, a
sparse grid carries motion. Sums on the grid are whole numbers, so a run repeats bit for bit.
A command runs for at most some 0.15 s, so that other programs get their turn. If any program locks the GPU up, macOS throws away what the others had running; the frame is then done again
from its start, up to three times, with a line that says so, and comes out the same to the last bit.

Measured: sand of 25, 33 and 40 degrees poured gently piles at 24, 33 and 35. Falling columns (Lube et al. 2004) run
5 to 26% short and end 7 to 30% low. At rest, soil and snow move under 0.1 mm in a second, dry sand 0.4 mm and mud 1 mm.
Damp soil that should hold together on a steep slope needs a `bond` of a few thousand Pa.
