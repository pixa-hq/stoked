# Footage this shot copies

- Source: "MSFC BLDG 4200 Implosion", NASA Marshall Space Flight Center, public domain. Credit: NASA. The address is in `footage.json`.
- 10.0 s, 300 frames, 1920x1080, 30 frames a second. The shot uses all of our cut: frame 1 of the shot is frame 1 of the cut, no crop.
- `match/clip.mp4` is that cut (not part of the project), `match/plate/` holds the clip's own mist at the left and right edge until our dust gets there, `match/plate.png` the still
  background painted from the clip's late and early frames. No film pixels are used where the building, the flash or the dust is.

# The moving plate

`match/plate/` is not in the project (300 pictures, 1.4 GB), and `set.blend` asks for it. Either make it, from the project's root:

    python3 shots/frameblast/moving_plate.py                   # needs match/clip.mp4, numpy and ffmpeg
    blender -b --factory-startup --python shots/frameblast/build_set.py

or run only the second line: without `match/plate/` the set takes the still `match/plate.png`, and the mist at the picture's edges is missing.
