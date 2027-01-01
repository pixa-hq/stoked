# Surge
Run it: `stoked shoot shots/surge/surge.json --percent 100`. How it is built stands in REFERENCE.md.

## Known wrong, worst first
- Water where the film has none: from frame 293 on, 22 to 32 % of the water one sees lies outside the film's stream. At the peak it comes over the right cliff and runs behind the logs. Changing the ground lowered the wetted ground outside the stream (44-49 % to 37-45 %), not this share.
- The foot, lower left: the film's foam spreads there and stays, ours leaves the rock dark from frame 293 on and runs down in a narrow band.
- A smooth white patch of foam sits alone on the left rock from about frame 286 to the end. It is the first thing one sees.
- Thin water spreads over the left rock like a grey cobweb. The film's rock is dry there.
- Foam stands in a broad pool behind the orange log, where the film shows bare rock.
- The lower red log hangs 12 to 14 cm above the ground and water passes beneath it. In the film the water runs along the log and over it.
- The white is one even mass, like cotton. The film's has dark holes, torn edges and clumps of 5 to 15 cm.
- Single round white drops, some of them on the left rock, where the film has torn threads or nothing.
- The second fall, on the right, is wider than the film's thin one and comes earlier.
- In the first second and a half the film still has old foam of the wave before; ours begins nearly dry.
- The lower right is darker than the film's, which has mist there.
- The run warns of crowded water (`WATER_CROWDED`): 22 cells, at worst 297 particles where 8 are normal, in frame 324. Squeezed water loses volume.
- Finals from Blender do not show the wet rock; the preview does.

The shares and the wetted ground were measured to frame 345, one run for each set. There is no checks.json: its limits need many runs, and only single ones were made.

## Try first
Lay the logs on the ground, in `build_set.py`: `ORANGE` from (3.05, 2.2), 0.40 thick; the red log from 2.65, 1.9; its foot at (1110, 860, 0.17). Not run yet.
