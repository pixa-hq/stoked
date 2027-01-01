Reference footage (not stored here): "Crashing waves in the San Juan Islands (40007700135)", Bureau of Land Management
Oregon and Washington, 19 March 2018, public domain, from Wikimedia Commons; first published at
https://www.flickr.com/photos/blmoregon/40007700135
The surge crosses the ledge at about 8.8 s and hits the logs at 9.7 s. The camera turns a little.

Shot frame f is film time 0.5 + (f - 1) / 30 s. `match/` holds the recovered camera, the clean plate (`make_plate.py`) and the light of
the set. Outlines are read from frame 240 by `outlines.py` into `outlines.json`, and `build_set.py` makes logs, plank, boulders and crests from them.
Size: the camera stands 1.2 m up, 0.75 of the first guess of 1.6 m. Falling drops give 0.69 to 0.93, a plank of common sizes 0.72 to 0.84; 0.6 to 0.95 is possible.

The water: `water.metal` lets the surge in on the ledge at y = 7.2 m, out of a source with ragged sides, and ends the supply 2.8 s in, so that the last second drains. The rock holds back what runs close over it
(`push`, `rock` = 0.4 per meter, fitted to this film). Its speed (3.6 m/s), start and aim are set by the white area one sees, frame by frame, film and ours measured alike. Foam lasts 6 s where the water runs, or the thin water of the chute turns to glass, and rests 12 s on slow water,
everything the water touches gets darker (`wet`), and drops are as crisp as the camera's short exposure (`shutter` 0.12). Where the film's water runs the set follows the film: a slab that falls to the right, a wall as high as the shelf on its other side, a hump and a cleft at the foot (`SLAB`, `RIGHT`, `FOOT` in `build_set.py`). It also holds a shallow basin on the shelf right of the chute and low ground with a sill at the foot, for the
film shows foam standing in both.
What is still wrong stands in NOTES.md.

`build_set.py`, `make_plate.py` and `outlines.py` need the clip, which is not kept here (`footage.json` says where the film is; docs/match.md how to cut it). The shot itself needs only `set.blend`, `water.metal` and the files in `match/`.
