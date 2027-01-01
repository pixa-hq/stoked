# From words to causes

Someone says what they want to see. You change what makes it happen. Find the cause first, change one thing, look at the same frames again.

## What a sentence holds

"A warehouse wall is blown out and dust rolls toward the camera."

| Words | Cause | Where |
|---|---|---|
| warehouse wall | closed boxes that touch face to face, between posts that stay | `build_set.py` |
| is blown out | a charge: a box around that part of the wall, `push`, `gas`, a `frame`, and `from`, a place behind the wall that the pieces fly away from | `charges` of the rigid step |
| dust | what breaks (`at.broke`), lands (`at.hit`) and is blown out (`at.blast`) gives off smoke | `react` in the gas program |
| rolls | dust is heavy, sinks, meets the ground and spreads; stirred where it moves fast | `push` in the gas program |
| toward the camera | the blast pushes it out of the hole that way; a light wind helps | `from` of the charge, `drift` |

Then ask what was not said: how large, how fast, what light, how long. Choose, and say what you chose.

## What people say, and what to change

| They say | Change | Not |
|---|---|---|
| later, earlier | `frame` of that charge or `pour`; 24 frames are a second in most sets | the clip's speed |
| a larger blast | `gas` (cubic meters) and the box; then `push` a little | only `push`: pieces fly faster, and it looks smaller |
| more violent | `push`, shorter `lasts`, larger `gas` | |
| slower, heavier, huge | a larger set in meters, with the camera further back: things fall in the time their size gives them | slower playback |
| smaller pieces | `size` of the fracture step; `uneven` nearer 1 for many small and few large | |
| it breaks too easily, or not at all | `strength` and `shear` together; `press` and `crush` for columns | `toughness` first |
| more dust | the program's gains (`torn`, `blast`); in shots with `debris` its `most` | `thick`, which makes the same dust more solid |
| thicker, thinner dust | `thick` | |
| the dust hides everything | `settle` up, then `blast` and `torn` down; or a camera further back or higher | less `gas`: the blast gets smaller |
| dust hangs longer, goes faster | the `exp(-0.07 * at.dt)` that thins smoke in `react`; `heavy` | |
| dirtier, cleaner smoke | `smoke_color` and `l.color` in `look` | exposure |
| dirtier water | `clear` down, `murk` up: values below | `aerate`: that makes it white |
| more detail | a smaller `cell` with `ratio` 4 and `churn` 1; twice as fine takes many times as long | `wisps` above 1 |
| it looks like balls, dough, cotton wool | less `g.expand`, `churn` 1, a gentler curve in `look` | |
| it looks staged | no two charges alike in size and moment; leave some out | |
| fiercer fire | `feed`; then `lift` | `bright`, which only burns out the picture |
| the fire hardly lights the room | the other lights down, then `exposure` up: see below | `bright` alone |
| fire like video, or like film | `"video": true` in `look`, or not | coloring the fire |
| more water, faster water | the body it starts from; its speed where it comes in | `spray`, `aerate`: these only make it white |

**The second blast larger and later**, in a shot from `stoked new --from wall`: in the second of `charges` raise `frame` from 34 to 56, `gas` from 45 to 80, `push` from 10 to 12, and
widen its box to `min` [2.2, -0.2, 0], `max` [5.8, 0.5, 5.2]: the whole bay, but not past its posts. Leave the first charge alone, so that the two pictures can be compared up to
frame 33. Give what follows time: `LAST` in `build_set.py` from 120 to 150, then `stoked set hall`. More `gas` brings more dust as well. If it hides what it did, let it clear sooner
(`settle` in `dust.metal`) or make less of it (`blast`, `torn`).

## Values to begin with, tried in one shot

A wooden water tank on four legs that gives way on one side, tips over and bursts in the yard. The numbers were judged by eye in preview pictures, not measured or held against film.

- **Boards on a timber frame:** `strength` 3e6, `shear` 4.5e6, `toughness` 0.02, `friction` 0.5; with `stronger` 0.12 for the boards and hoops, 0.06 for the roof, 1.5 for the legs, 3 for floor
  and deck. The boards then come apart when the tank lands. They fall as whole boards; nothing splinters.
- **Weight:** dry wood is about 500 kg/m3. The tank in this shot held no water; it had `density` 2900, a rough guess, to weigh as much as if it were full. With `pushed_by` ([water.md](water.md)) real water loads the pieces.
- **To give way on one side:** a charge with `crush` and a small `push` in each leg of that side, four frames apart, and `steel` 0.009 in the other legs, which then bend. With 0.03 they were too stiff.
  `stoked fall` shows such a try in seconds.
- **Clear water in the tank:** `clear` [1.2, 2.2, 2.2], `murk` [0.025, 0.045, 0.042]. **Dirty brown:** `clear` [0.12, 0.08, 0.045], `murk` [0.13, 0.085, 0.045], `whiteness` 0.5. Foam then turns cream; fine spray stays white.

## When a fire hardly lights the room

A fire's light on walls and floor is worked out from its glow, and is right. If they stay gray, other light is too strong for it. In a trial an oil drum burned in a hall by day, with a
`sun` of 3, a `sky` of 0.8 and lamps of 330, 90 and 60 W. On a floor 2 m from the drum the fire gave 0.03 and all the rest 0.54, most of it from the lamps.

- **One scale for all lights.** A `sun` of 3 stands for some 100,000 lux, so 1 is about 33,000 lux on a surface, or 33,000 cd/m2 for what is seen. A flame of oil or wax has 5,000 to
  20,000 cd/m2, so 0.15 to 0.6; ours had 1.1, already more than real. A real 300 W LED lamp is about 1 W in `lamp`, not 300.
- **Then expose for the room.** With lamps 1/333 as strong and `exposure` 5 instead of 1.2 the walls near the fire turned warm, and the day outside the door burned out, as in photographs.
- **At dusk or night** the fire is the main light by itself.
- **Who lights what** is in a final with `--layers`: `Light_fire`, `Light_lamps`, `Light_sky` (docs/finals.md).
- **No curve on `light` in `look`,** such as `light /= 1 + light / 14`: it dims what the fire gives to the room as well. In the trial 2.6 times the `bright` gave 2.0 times the light.

## Before you say it is done

- The answer's `warnings` are empty, or you can say why one does not matter. A charge that cuts nothing is named there.
- You have seen it move: a run without `--frames`, `clip.mp4`, and every third frame of the first second after each cause.
- What was not to change has not changed: compare the same frames of the old run and the new.
- You say what still looks wrong, worst first.
