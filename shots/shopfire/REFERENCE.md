# Reference

- Film: a fire test by the National Institute of Standards and Technology (NIST), `smoketown.mpg`. Credit: **NIST**. The film is not part of the project, and no statement about its license was found: see `footage.json`.
- 720x480 stored, marked as square pixels but shown 4:3: work at 960x720. 29.97 fps, camera fixed.
- Used: 6.55 s to 12.55 s, 144 frames at 24 fps, each the nearest film frame.
- Tape dropouts, replaced by the frame before them (film frames from 0): 167, 193, 194, 246, 269, 274, 308, 336, 340.
- The camera closes down by half over the clip (about 2.0 to 1.0, read off the grey fascia) and jumps for ten frames near clip frame 64.

# Large files, and how to remake them

About 60 MB, made from the film and therefore not part of the project. Run from the top folder. `PY` is Blender's own Python (`stoked doctor` gives its path), `S` is `shots/shopfire`.

1. The film's six seconds: put the film at `film/06_smoketown.mp4`, then `python3 $S/cut.py film_sq.mp4`
2. `match/clip.mp4`, `tracks.npz` (and `camera.json`, which is here): `stoked match --help`, with `hints.json`. Only needed to change the camera.
3. `match/plate.png`, `target.npy`, `clean.npy`, `late.npy`: `PY $S/plate.py film_sq.mp4`
4. A grey set: `blender -b --factory-startup --python $S/build_set.py -- --grey`, then
   `stoked shoot $S/shopfire.json --percent 75 --samples 32 --frames 5,20,35,50,65,80,95,110,125,140 --out grey`
5. `match/paint.npy`, the ground's own colors: `PY $S/paint.py grey`
6. `set.blend`: `blender -b --factory-startup --python $S/build_set.py`. `set.scene.json` is baked from it by `stoked shoot`.
7. Our lens's glow off the plate again: `stoked shoot $S/shopfire.json --percent 75 --samples 16 --out out`, `PY $S/refine.py out/clip.mp4`, then step 6 again.
   It changes `clean.npy` and `paint.npy`, so after running it twice start again at step 3. The accepted clip had it run several times; a remade set differs a little.
