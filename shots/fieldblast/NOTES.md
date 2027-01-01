# Field blast: what the film shows

Frames count at 25 per second from 1. One pixel is 0.1 m at the blast (assumed, see Scale). Heights are above the crater.

## Causes, in order
1. Before frame 1: a buried bomb has gone off. Frame 1 already shows a black egg 7 m wide and 9 m high.
2. Frames 1-8: thrown earth, all black. The front reaches 14 m at frame 3 and 20 m at frame 6 (about 80 m/s), then the air slows it.
   Two thin spikes go straight up, others 25-45 degrees to the left, most hidden by the tree. The cone leans a little to the right.
3. Frames 6-15: gas breaks out of the earth as three round heads: top left (20 m), right (18 m), far right (13 m). From here on two things move apart.
4. Frames 12-45: the hot black cloud climbs at 15, then 10 m/s and rolls. Under it the earth cone opens: sky shows through between
   the column in the middle and the right wall. The streamers stop, widen to 3 m and turn grey.
5. Frames 45-135: the cloud is free of the ground (bottom at 17 m, later 24 m; top 37 m, later 52 m), drifts right at 1-2 m/s.
   Below it fine curtains of grains fall. The foot shrinks to a low brown-grey mound of dust.

## Look
Soot: 22-30 of 255 where thick, 45-60 on lit tops, neutral. Dust at the foot late: brown-grey, 90-150. Haze on the left: 200-235, slightly pink.
Edges are hard on the young cloud (1-2 pixels), soft on streamers. Overcast, no shadows, the sky is burnt out, so thin smoke hardly shows.

## Scale
Nothing of known size is near. Taken: 0.1 m per pixel, which makes the tree beside it 14 m and the distance 151 m, with a lens of 65 degrees.
Speeds, sizes and times fit each other at that scale to perhaps 30 percent. The falling curtains are too vague to check it.

## What cannot be told
What the tree hides; the depth of the cloud; the ground behind the grass; whether the first frame is one or four frames after the charge
(taken: 0.16 s). The lens and the height of the camera are guesses, which does no harm while the camera stands still.

## How the parts are made
- **Hot cloud**: five short jets of hot gas in `AIM`/`BODY` that break out 0 to 0.1 s apart (`LATE`), 9 to 14 m up (`up`), then rise by their heat. Let out lower they leave a black tail down to the ground.
  The middle one is the hottest, so the cloud ends in a tower; with even heat all rise alike and the cloud becomes a box.
- **First black cone and foot**: two jets of cold earth and a ring of earth thrown for half a second. The ring must carry no heat, or the foot flies off with the cloud.
  They set off 0.16 s before the first picture, and `frames` begins there too. Begun at frame 1 they are 10 m up at once, a puff without a trail.
- **Stem**: earth that still comes 0.3 s after the charge. The gas blows away what stood there before, so without this jet there is clear air between cloud and foot at frame 45.
- **Arms on the left, spike on the right**: three thin jets of warm earth (heat 0.2 to 0.25). They stand up with the cloud, lose their grains and turn pale.
- **Threads**: clods (`bits`) in bunches, one direction and many speeds per bunch (`STREAM`), slowed by the square of their speed.
  Each leaves smoke behind. Clods smaller than 10.4 mm in the table leave the pale dust around the arms, larger ones the thin black spikes. One in eight goes straight up, slowly, and falls back along the stem.
- **Veil on the left**: dust that the clods of the wide arms go on losing as they fall.
- **Falling threads**: `lose` lets cold smoke and earth fall out as grains of 3 mm that give their dust back over 35 m of way.
  With `load` 1.5 only 345 specks fell in the whole shot; with 120 m nearly all their dust reached the ground unseen.
- **Wind**: 3.4 m/s from 40 m up, falling off evenly towards the ground. The film's foot stays where it is while the cloud drifts.

The front reaches 80 m/s at the root; the numbers in `STREAM` are speeds in meters per second.
Try first: `rise` (how high the cloud climbs), `threads` (how black the streaks and the underside of the cloud are), `swell` (how fat the cloud gets).

## Measured against the film
Width of what takes more than half the light, in pixels of 0.1 m, from the sky down in steps of 6.5 m: see which height differs before turning a control.
The first version was 101 pixels wide at 13 to 20 m at frame 70, where the film has 1. With one source off at a time it showed that the trails of the clods filled it, not the gas, the ring or the jets.

## Still wrong, worst first
Judged from stills and frames in a row, 29 December 2026; nobody has watched it closely in motion, and no Blender final was made.
1. Frames 95-125: the stem leans right with the cloud, too dark and too solid. In the film a faint, upright, pale brown rest stands over the foot.
2. Frames 95-125: the arm on the left is a small dark lump, low down. In the film it is a tall, upright, pale veil.
3. Frames 45-125: the haze and the falling threads under the cloud are blots, not fine upright streaks.
4. Frames 70-125: a deep notch on the right side of the cloud, which the film does not have.
5. Frame 125: the cloud is flat dark grey. The film's has light and brown lumps.
6. Frame 45: the head is a wide ball where the film has a narrow tower. Summed by height and by column, this frame measures worse than the version before.
7. Frame 12: the arm on the left is short and thick, not long thin spikes; the spikes on the right stand apart like fingers. Frames 2-6: the burst is too small.

## Cost
All 130 frames at full size, simulated and drawn, on an NVIDIA L40S with nothing else on it: 37 s, 35 of them simulating, and at most 11.7 GiB of the card's memory (two runs: 10.0 and 11.7, looked at once a second).
