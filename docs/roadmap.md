# Roadmap: what is weak, and what comes next

Written for somebody who wants to use Stoked today, or to help. Each part starts with the worst fault. Figures are from an NVIDIA L40S under Linux unless they say otherwise.

## Known limits

- Pieces that break must start as closed, convex blocks, and animated objects can't break.
- Two gases don't affect each other.
- One body of water per shot. Thin water doesn't push objects, and cloth doesn't feel water.
- Sparks have their own file format and commands, and no Blender final.
- Some shots need their source footage, which is not included. `footage.json` in the shot's folder says where to get it.

## Platforms
- Development runs on NVIDIA under Linux. The Metal path for macOS is kept in the same source and tested by hand, last on 30 December 2026 on an M5 Max: all tests that run by default passed but one, `torn_snow_throws_pieces_that_land`, where one torn piece in 8000 flies 1% faster than the test allows. Run the tests of `stoked-sim` with `--test-threads=2` there: one of them resets the card and takes others down with it.
- There is no AMD or Windows version.

## Dust, smoke and fire
- **Light.** The default light makes dark smoke too dark and fails five of nine tests against real scattering. A better one passes all nine and can be asked for as an experiment (`"light": "followed"`, see foundation.md). Before it becomes the default: tan smoke comes out up to 13% brighter in Blender than in its preview
  (Blender follows every bounce, so the preview is the one that is too dark), its solver has to be shown to come to rest, no finished shot has been drawn in it, and the effects that `stoked new` hands out need new colors for it.
- **Bursts.** A fresh charge comes out as a few round balls of one size, where film shows one body with many small heads. The puffs of `ttower` follow paths written in its program; filling
  them unevenly was tried and showed no gain. To come: charges and breaking concrete drive the air themselves, and the puffs are what that air makes of the dust.
- **Skins.** Clouds of dust turn into smooth folds with hard edges, like dough, unless `churn`, `billows` and `stir` stir them; a wind grid as fine as the smoke does not replace that. `dusty`
  softens old smoke but blurs the folds inside as much as the skin. To be tried: let it work only where the smoke meets clean air.
- **Fine wind only near the smoke.** A patch exists and is held back: its time is not measured, and nobody has shown yet that shots without it stay equal.

## Water
- **Water pushes pieces (`pushed_by`), with gaps.** Not yet: `sheet`, chunks of ground pieces, several rigid steps in one water, friction along a face, lift between two stacked pieces. Cloth and rope could push through the same door, `World::push`.
- **The glue takes every joint for a square of its area.** A foot 0.8 m long and 0.2 m thick bent across is 2 times as strong as it should be. Better: the bending strength of the face's own outline.
- **Water squeezed by moving walls** shoots out far too fast (36.9 m/s after a fall that gives about 10); there are warnings, which do not catch every case, but no cure. When the water's pressure solve fails in the
  middle of a shot, `stoked shoot` returns only the error; the frames already finished are not kept.
- **Water feels a wall one step too early.** It gets the wall's next speed before the wall has moved: in the test of a bursting tank 12% of the water was outside one frame early. Likely cure: the
  wall's mean speed over the step.
- What `water` wets stays wet by place, not by object, and only in previews: moving things and Blender's finals are to come. Spray stays white in brown water.
- **Water on rock never comes to rest.** Nothing brakes a thin sheet on its bed. Drag that grows as the water thins, as the shallow water solver (`sheet`) already has, is to come as a setting.
- A long slosh in a closed tank slowly gains energy (it rose in 11 of 25 swings). `pays` 1 cures that, and the tank then calms about 3% a second, where we estimate
  about 0.3% for a real one. But it brakes thin sheets on a slope (0.66 m/s at 15 degrees, 1.31 without friction) and lets a cell on a shelf fill up, so it is off by default.
  To come: pay only for lifts away from the ground, then make it the default.
- The front of a breaking dam runs ahead of the measurements late on (5.69 against 5.24 at time 3.08, both without units as Martin and Moyce give them).

## Buildings and steel
- **Steel frames** stretch and stay whole where film shows them bend and snap.
- **Pieces hanging together freely** now and then get no answer from the stress solve: 10 of 11,146 solves over four shots, two starts each. The cause is not known.
- **`collapse`** comes down in larger blocks since the stress solve converges. How finely it is cut, and how strong its concrete is, want another look against film.
- **Marks on whole walls.** In the shot of `stoked new --from wall` fine dark dashes show on walls that nothing has touched yet, in the preview and in the Blender final. The cause is not
  known. First suspect: `rough` of the `fracture` step, which bends cut faces that end at the outer surface.
- **`frameblast`**: the strength of its concrete was searched for against the film, not taken from the material.
- **Large falls with little time per frame.** A tower cut in 4 x 6 parts falls about a fifth too slowly against a finer solution. More `steps` help.

## Snow and grains
- **Snow (`packs`) is experimental.** Too little of it sticks to smooth faces, so few lumps are thrown up; more sticking whitens the whole boot. The law of sticking has to be found, not a number in between. The result also hangs on the spring of
  the grains, which it must not: about three times as much is lifted at 48 m/s as at 96.

## A second rigid solver: all bodies at once

**What for.** Today's solver goes from body to body a fixed number of rounds. That is fast and good for heaps and falling buildings. It is weak where a push must run through
many bodies at once: a steel frame ten storeys high, or a heavy block through a wall. The second solver finds the motion of all bodies together (Newton's method, conjugate gradients).

**Where it stands.** A prototype runs, outside this repository; it is not part of Stoked. Measured on an NVIDIA L40S with nothing else running, middle of three runs:

| Scene | Today's solver | All at once |
|---|---|---|
| 16 t block through a wall, 8 frames | 555 ms (16 steps, 24 rounds; measured in another session) | 151 ms (8 steps); the same speed afterwards within what is known, 0.1 m/s |
| Ten-storey steel frame, 24 frames | cannot do it | 490 ms |
| Tower of 4540 parts, first part of its fall | 5.5 s | 9.6 s; whether the fall comes out better is not known |

In a loose pile of 4096 blocks it took over 20 times as long for the same outcome, on an earlier version.

**Before it goes in:** the steel joints are proven against film and against a finer solution; the test of a steel frame that lands passes (it fails today); a table at equal error shows where it is
the better choice, so that nobody has to choose by hand; and it has been run on a Mac, where its present form has never been compiled.

## Speed
Where the time goes is measured before anything is changed (`stoked probe time`). Next in line, for the stress solve, which leads in shots with many breaks:
- Memory read side by side: 16% to 33% less time a solve in single runs of an older form. To be measured on today's.
- Very large groups split among several, so that one of them does not hold up the rest.
- More, shorter steps against more rounds in each: which is right at equal error is open. The default is 4 steps of 6 rounds.

Not done: steps of a shot that need nothing of each other (a gas beside the pieces, two rigs) run one after the other, though they could run side by side. Estimated from traces, not tried: `unstaged` at most 9 of 40 s; most other shots gain a second or nothing.

Tried without gain (twelve runs on an otherwise idle L40S): keeping a step's state on the card, and using inverses again that had not changed. The results are the same, and so are the times.

The first run on a machine begins with a form of the ray program that is built in seconds, and changes to the quicker one between two frames once that is built.
Open: OptiX keeps nothing of a build that was dropped, so on a machine where every run ends within a minute and nobody ran `stoked doctor`, the quicker form is never there.

## Tools for agents
- Strengths of wood and steel to begin with: `strength` is explained for concrete and masonry only.
- More starting effects for `stoked new`: collapse, dust, sparks, cloth, sand, and a fire inside a room (ceiling, door, second opening, lamps).
- `burn_in_air` with a share of soot that never burns off, for oil and rubber, and a warning when a program makes soot and hardly any is left.
- Contact sheets that show what happens: a clip picks its frames evenly and can miss a short event; it should take a list of frames too. `--final` writes no sheet.
- A cylinder in `kit.py`.
- Instruments that not only find a fault but say which setting moves a given measure, and how far.
