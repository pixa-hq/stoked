# Avalanche
Rebuild: `make_plate.py`, then `build_set.py` in Blender, then `stoked shoot avalanche.json --percent 100`. About 160 s for 312 frames.
The film is not part of the project: without it `set.blend` draws as it is, and only `make_plate.py` needs it. Where it comes from: [REFERENCE.md](REFERENCE.md).

## What happens, in order (frames of the cut)
1. 1-50: a low stream of snow-laden air hugs the gully floor and comes out behind the near ridge on the right.
2. 40-170: it hits the flat valley floor, is stopped and boils up into one big dome. Its shadow falls toward us: the sun is behind it.
3. 130-312: denser snow arriving behind runs out under the dome as low lobes, left and toward the camera. The dome stops growing.

## How it is made
- `snow.metal`: a gas in 121 million cells of 1 m. Air loaded with snow is heavier than clean air (`heavy`), fast air tears more snow off the ground (`erode`, `swell`), the valley slopes toward us (`slope`), ground and forest brake (`drag`, `woods`). `billows` stirs eddies of 20 m and less where the cloud slides past still air.
- `far.metal`: the older cloud already standing behind the ridges.
- `build_set.py`: valley, gully and ridges as a mesh carrying the filmed picture; tree rows as cut-outs. `make_plate.py` paints the avalanche out of the first frames.
- `look.white`, `look.black`: the print's faded colors, fitted to the clip. `snow_light.json`: light of snow in shade and in sun, from which `build_set.py` works out sun and sky, and `make_plate.py` the ground.
- The film's own shade of the cloud on the ground is painted out of the plate, or it would be dark twice.

## Set by hand, not simulated
Place, speed and waves of the source; the denser core (`second`, `dense`) and when it leaves; the boil-up zone on the valley floor and when it works (-1 to 6.5 s); the feed falling to a fifth between 1 and 7 s; the direction of the stream; weight, chosen for low lobes, about twice what the speed alone asks for; turbulence turned down after 6 s; thin dust removed above 70 m before 1.5 s; the far cloud's shape; all land behind the cloud; how bright sunlit snow is (burnt out in the film: chosen so that our shadow on it has the film's grey).

## Guessed, cannot be told from the clip
Size: trees taken as 20 m, front speed as 30-45 m/s. Lens 24 degrees, camera height 263 m. The land hidden by snow. Real density and depth of the slide.

## Try first
1. `slam` (9) and `wide` (42 m): height and width of the dome. Above 10 it becomes one smooth ball and far too tall.
2. `second` (7.8 s before the shot): when the dense core leaves the source, and with it where the front is in the first 3 s.
3. `heavy` (28), `slope` (0.65), `drag` (170 m): how low the lobes stay, and how fast the front runs. `thick` (1.5): crisp bright rims.
Tune at full size: `--draft` cells make the front run out about a third slower.

## Known wrong, worst first
- First 2 s: a broad bright bank with small round heads in front. In the film it is one narrow grey tongue from the right, with its shadow well ahead on the snow; ours reaches hardly past its foot.
- 2 to 3 s: the dome starts as one smooth ball, because swelling gas makes it. At 5 to 7 s two thin spouts stand on it.
- From 8 s the dome sinks below the film's and falls apart into heads; the film's stays one flat grey face. The right mass stands taller than the film's.
- The left edge runs up to 8% of the picture's width ahead of the film between 6 and 10 s.
- Late lobes are low and crinkled now, but still a little softer than the film's, and their rims less sharp.
- At the mouth dark rocks and a little green painted ground show under the cloud in the first second. A small purple wisp at the left edge at 2 s.
- Stepped tree line where the avalanche was painted out. Foreground snow is less green than the film's and lost some texture. No dust spots, scratches or flicker of the print.
