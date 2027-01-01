# Footage

"Articulated hauler dump truck.webm", Wikimedia Commons, by Wikideas1, CC0 1.0, 2023-11-13.
https://commons.wikimedia.org/wiki/File:Articulated_hauler_dump_truck.webm

The footage is not part of the project. Frame 1 of the shot is second 14 of the clip; both run at 24 frames a second
(the clip at 23.976). Machines and ground are the film itself, every frame, with its soil and dust taken out by
`match/plates.py`; the soil and dust in the picture are ours alone. The camera was solved from 180 patches of ground
(half are off by less than 0.14 pixels, nine in ten by less than 0.33), the bed's hinge and tilt from its edges (1.9 pixels).

    python3 match/plates.py CLIP.webm plates      # needs numpy
    blender -b --python build_set.py -- set.blend
    stoked shoot dump.json

The shape of the load (`heap` in `match/shape.py`) decides which way it goes: its crest lies nearer to the near wall. `grip` and `slip` in `dump.json`
decide when it goes and how fast. Build `set.blend` again after changing the shape.

`python3 match/side.py CLIP.webm plates PICTURES 97 121 145` tells how much of the bed's side shows and how far the fall leans
out, in the film and in our pictures.

**Room on disk:** the 240 pictures of the film without its soil take 1.3 GB, in `plates/` here or in the folder named by
`STOKED_DUMP_PLATES` when `set.blend` is built. The shot cannot be drawn without them. They are the film, so they are not
part of the project: make them again from the clip, and do not add them to it.
