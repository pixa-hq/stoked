# Frame blast: what the film shows

NASA film, 10 s at 30 frames a second, 1920 x 1080, camera still. Frames count from 1.

## Causes, in order
1. f1-40: nothing but water jets and mist at the far left and right. Stripped steel frame: 9 x 3 bays, 8 open storeys over a slab, below that two
   storeys behind a black curtain.
2. f40: first grey wisps over the curtain at the far end. Charges on the base columns run from the far end to the near one, about 11 frames a bay,
   then faster; all are hidden by the curtain except the last pair.
3. f53: the far end starts to sink (0.7 m by f61), like a blanket: floors slope, columns stay upright. The bend travels toward the camera.
   Column lines have dropped 10 px at f63, 70, 74, 83, 92, 103, 110, 114, 115, 117, 119 (far end, lines 8 to 1, near corner, left corner).
4. f105-107: the only flash in the open, at three columns of the short front, one frame at full strength (f106). White smoke then clings to those columns.
5. How it leans (392 points followed on both faces, solved as stiff blocks): the far block leans 4-6 degrees away from the long front from f70 on, is pulled
   0.8-2.1 m toward the sag and turns 1-3.5 degrees in plan by f120; the near block shifts 0.35 m toward the far end by f90, 1.5 m by f130. No use after f140.
   f110-130: the near end falls freely for one storey, then goes on at a steady 8.8 m/s. It leans to the right by 2.5 m, the far end to the left by 8 m.
   The far end slows to 1 m/s from f110 on, after 8 m.
6. Dust: a low grey hem at the far end (f60-100), a white lobe over the annex from f110, a row of round lobes along the whole long front (f130-170),
   dark brown lobes at the short front (f125 on). It stops spreading at f180 and rises: top at row 440 until f230, 300 at f300.
7. The roof house goes under at f195. By then the dust is one cloud.

## Look of the dust
Overcast, soft light. f150-170: crisp lobes of 5 to 8 m, contrast 26-34 of 255. From f190 soft: contrast 7-10, fine detail falls from 4.5 to 1.
Right part cool white (185,186,184), middle warm (192,178,158), left dark brown-grey (137,126,118).

## Scale
Bays of 25 feet assumed. Then storeys are 4.02 m, the shipping boxes 2.6 to 3.0 m (true: 2.59), and the near end falls at 11 m/s2 at first. So right within 8 percent.

## What cannot be told
What happens behind the curtain and in the dust; how the inner columns were cut; the ground behind the building.

## How ours is made
- `build_set.py` makes `set.blend`: 270 floor plates and 400 columns that fall, fine bars and cladding (`skins`) that bend with them, the curtain,
  the site as footage on simple boxes. `make_shot.py` writes `frameblast.json` from `fall.json` (all numbers of the fall) and its own text (charges, dust, look).
- Why the frame breaks sharply: each column line has a weak joint (`fuse`) to the floor on its far side and a strong one (`hold`) on its near side,
  and its own frame at which the base is cut. Columns crush under what comes down on them.
- The near column lines, and those from `block` on (the far end), are tied stiffly to their floors (`stiff`); with weak ties each storey sways its own way,
  the columns turn into an S and the bars at the far top curl. The price is
  less lean of the near corner, which came from that weakness.
- The middle lines crush at half the load of the others (`cmid`), so that the middle, with the roof house on it, goes on down into the dust.
- Lean, tried and of no use: rows cut at different times, stiff beds, stiff cross frames, a rear row at a hundredth (takes the near corner along the wrong way:
  the floors tie the ends together).
- The far end: a machine bed under it (`b6`) held it up on one side and threw the roof shed up onto the pile; it is left out. The shed's panels hold together (`panel`).
  In the film the far roof is as high at f180 as here. It is the dust that hides it there, not its depth.
- The roof houses are hollow, of panels; the long shed holds together over each length and parts between them.
- `tune_fall.py` searches `fall.json` against `tracks.json` (14 points followed in the film) with `stoked fall`: no dust, no pictures, 4 s a try.
- The curtain is cloth that holds gas (`holds_gas`), hardly porous. The base charges let out their gas at the foot, behind it, and kick up earth;
  the air finds its way out where the curtain has gone down and rolls over the boxes.
- `dust.metal`: dust comes from floors that strike hard and joints that break, and from earth swept or kicked up. Only charges push air out.
  `"marks": true` lets `push` see the age and the dye: without it `warm`, `heavy` by age and `drag` read 0 and do nothing, and the late cloud stays at the horizon. What rises is braked by the square of its speed, as a plume is by the air it drags along (`rise`), and
  the warmth is spent on the air drawn in (`cools`, seconds). It starts early (`early`): in the film the cloud climbs about 6 m/s from f130 on, while the building still falls.
- `churn` 1 keeps the old cloud torn; `wisps`, `mix` and `spread` are off for it. `steps`, `curl`, `billows` as before.
- Dust above 12-20 m: floors that crush there give `high` of what they give below; joints that break give a little (`veil`). Much more veil turns into cotton on the floors.
- The amount of dust follows from the air alone: `feed` 3 smoke for each cubic meter that `at.crush` presses out, with no cap on `g.smoke` and no
  threshold on `at.solid_v`. Those would make the amount hang on the size of the wind's cells. Dust inside solid pieces is hidden in `look`, not thrown away. `dusty` is 0: at 1 it blurred the folds of the late cloud.
- `churn`, `billows` and `stir` belong together. With all three off the same dust comes out as smooth balloons, and with 0.32 m wind as folds with hard skins.
- Air budget, measured: 82,000 m3 stand under the roof, 68,900 m3 of that are lost in the fall, 55,900 m3 leave through the sides below the roof
  (93-103% of each frame's loss up to f165). `at.crush` adds up to 64,800 m3: the same air, so it must not go into `g.expand` as well.
  The cloud at f300 is about 240,000 m3 (film, from its outline, about 270,000): most of it is clean air drawn in.
- `python3 make_shot.py bare` writes a version without the cloth, for work on the dust. Order to rebuild the plate: make_plate.py, moving_plate.py, mend_plate.py.

## Set by hand
- The frame of each cut and all joint strengths: found by search to match the film, not known from drawings.
- The three visible charges: place, frame and strength read off the film (f105, f106, f106).
- The curtain's `porous`, how strongly charges kick up earth (`kick`), and the height above which joints give no dust (12-20 m): by eye.
- Machine beds (`Bed`) under one far bay: what stood there is a guess. Browner dust at the short front is set by place. Colors by eye against the film.

## Try these three first
1. `cut` in fall.json: the frame each column line goes, near end first.
2. `fuse` against `hold` in fall.json: the further apart, the sharper the bend.
3. `feed`, `heavy`, `warm` and `rise` in dust.metal: how much dust, how low it hugs the ground, how much it climbs later.

## Measured against the film
`stoked fall shots/frameblast/frameblast.json --points shots/frameblast/tracks.json`: 14 points followed in the film, mean miss 24.5 px. Pixels the point has dropped, of 1080 (film / ours):

| point | f106 | f131 | f150 | f170 |
|---|---|---|---|---|
| roof, near corner | 3 / 2 | 63 / 68 | 180 / 190 | 300 / 345 |
| roof, left corner | -1 / 2 | 50 / 67 | 172 / 161 | 284 / 285 |
| roof, column line 5 | 39 / 52 | 136 / 113 | 175 / 180 | - / 270 |
| roof, far corner | 94 / 98 | 114 / 159 | 132 / 183 | - / 210 |
| near corner, 13.5 m below the roof | 14 / 1 | 80 / 64 | 189 / 182 | 270 / 334 |

The far end sinks too deep, the near end falls too fast from f160 on, and nothing leans enough. The first floor was never followed in the film: the curtain hides it.

## What still looks fake, worst first
Judged from previews at half size, not at every frame. No Blender final has been drawn with this dust.
1. The late cloud (f240-300) is a heap of separate round balls that rolls over the shipping boxes. The film's is one flat, soft cloud that thins at its edge, stays behind the boxes and stands higher.
2. Too little dust early: the foot of the long front and the near corner are all but clean until f140, and the curtain shows. In the film a bank runs along the whole front by f150.
   More earth from the ground (`earth` 8 instead of 3.5) changes nothing there and darkens the left end.
3. The wreck of the far roof may show through a gap in the middle of the cloud between f200 and f235, where the film has closed. In the last pictures it was covered at f205; the frames between that and f240 were not looked at.
4. Little sideways lean: neither the far end (film 87 px at f151) nor the near corner (film 52 px at f141) leans as it should.
5. The bottom storey of the short front bends at f140-155, before dust covers it. At the crease the floors tear from the roof and leave a ragged hole at f130-150.
6. The film's far end is veiled in haze from f90 on; ours is all but clean. `veil` is the control, but more of it turns into cotton on the near floors.
7. The far end sinks a little too deep: about 180 px at f151 (film 132).
8. Two small white puffs hang at the short front from f110 to f150 and hardly move.
9. The curtain is flat and passes through itself in places. The flash has no orange light on haze around it. The mast on the near roof breaks off as a stiff line.
10. A straight upright edge stands in the dust at the far right at f270 (x about 1880 of 1920). Probably the wall of the gas box: not tested. A larger `size` would show it.
11. The plate has a small dark smudge in the sky at about x 1350, y 275.

What to try for the late cloud, one at a time; none of it was drawn yet:
- Old dust that lets more light through, from 2.5 s of age on: thin it in `look` by `g.age`. It must not uncover the wreck at f205.
- Many small sources instead of few large ones.
- Less lift late (`warm`, `rise`): the balls may be single plumes. That is a guess.
