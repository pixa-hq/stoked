# T-Tower: what happens

Frames count from 1 at 0.5 s of our cut of the film ([REFERENCE.md](REFERENCE.md)), 24 a second.

1. **5.8: one blast.** Everything goes off together, 0.2 s in; nothing goes off later. Seen at 60 pictures a second:
   one picture of flame at both outer legs and behind the black sheet that hangs over the cut in the core; in the next the sheet is
   gray shreds in gray smoke, 9 m wide; two pictures on, two tan knobbly bursts come through it, side by side with a dark cleft between
   them that closes from the top by frame 24. 5 m wide each after 0.1 s, 15 m together after 0.4 s, 19 m after 1 s: fast, then ever
   slower, never at rest. The legs make dark gray stars of about ten fingers, 6 m wide after 0.1 s, torn up and thin by frame 30.
2. **10 to 14: jets.** Tan dust is shot out sideways from the legs, first left (tip 13 m out after 0.17 s, 21 m after 0.7 s), then right,
   slower and less far. The trails are pointed and thicken with age: dust shed by flying pieces, not a hose.
3. **14 to 66: the core cloud** goes on being fed. It climbs the core (to z = 33 m by frame 80) and falls in front of the base, reaching
   the ground at frame 60 to 66, where it runs outward. Grit falls out of it from frame 45.
4. **6 to 176: the tower tips toward the camera**, slowly at first: about 10 degrees at frame 90, 29 at 124, 44 at 140, 63 at 156.
   In the picture this reads as sinking upright. The proof is the crossbeam: we come to see its top, and it grows 12% wider.
   It turns as one piece on its cut foot, a falling pole with a time constant near 1.4 s.
5. **176: it lands** on the containers. Only the right end of the crossbeam shows, bent, on top of the blue container.
   No new burst: the cloud stays where it is, softens and thins into haze. Gray smoke hangs behind it at the right.
   The sky gets 10 to 15 levels of 255 darker from frame 150 to 200, up in the corners too: moving clouds, not dust.

Look: core dust warm tan, lighter on top, brown in the creases, opaque; edges crisp in the first second, soft after three. Leg smoke dark gray, then pale;
it drifts up. The far ends of the jets turn white and thin. Overcast light, no shadows.

Scale: containers are 12.19 m long and 2.59 m high. The tipping time fits a pole 27 to 30 m long, so the clip runs at true speed.

Cannot tell: how deep the tower is (8 m fits what the tipping crossbeam shows), where exactly it turns, what the base looks like behind the
dust after it is hit, how far toward the camera the cloud reaches (at least as far as the falling crossbeam, which it hides).

## How it is built

`build_set.py` makes `set.blend` (tower, sheet over the cut, plate, cards). `ttower.json` cuts the tower and lets it fall, tears the sheet,
then runs two bodies of gas: `dust.metal`, the tan dust of the core, and `sides.metal`, the smoke of the legs and the jets.
Render: `stoked shoot shots/ttower/ttower.json --percent 100 --out DIR`. `other_view.py` paints the site for a second camera from the same plate.

From the film: `match/plate.png` (the site, tower painted out), the camera, the light, the colors of the steel. Everything that moves is simulated.

The fall: the charges cut the legs and the front; the core stays tied to what it stands on by a narrow joint that bends (`Core.5` to `Ridge`,
`joints`), and the tower turns about it as one piece, to 109 degrees at frame 170. Where that line lies comes from the film alone: y 12.55, z 19,
its right end 2 degrees lower, fits the beam's corners and the rear left leg in 14 frames (150 to 170) to 3.5 px rms. The leg that seems to
stand up at frame 164 is the rear left one, seen once the tower has turned past level; nothing stops it. How strong the joint is (`steel` 0.2, 10 cm wide)
and where it lies to the centimeter (`RIDGE` 12.63) were tuned to the film's timing.

Causes, in order: charges in the four legs and the core at frame 5.8, unequal lumps of dust from the two core charges and, a moment later, from the back row above them; thrown
pieces that shed dust along their way, the more the faster; dust from the cut core and out of the open block under the tower; dust shed by
the core as it falls (`follow` in the header: the places come from the fall); dust thrown up where pieces strike (`struck`);
grit that rains out of the hanging cloud and draws dust down with it (`lose`).
Dust that gets down to the ground stays there.

The landing: in the film the beam goes down behind the upper edge of the containers and folds there from 10 m to 3 m between frames 172 and 188. Ours comes down some 20 m nearer, before them, so what is seen of the row
(right of pixel 1266, from its upper edge to the ground) is laid over the picture with a soft left end, and dust (`blown`) stands before the steel left of that. A piece that carries a rider is not drawn itself, so each hidden one has a speck for a rider.
`Row.99` is the front of the base, which the core comes to lie on, `Row.98` (15.85 m) the back of the block under its foot; without them the beam goes up again like a seesaw. The right part of the beam (`End*`) is weaker than the rest, so that it folds.

What stands in front of the dust (`match/front.png`, from `clean_plate.py`): trees, poles, insulators, wires, mast, and that row. Poles and wires are traced by hand in the film and fitted to it, the trees come from medians of dusty frames. All of it has
soft edges: the preview decides each pixel of a modelled thing before gas as a whole, so a modelled wire is dashed and a needle a stair.

The foot of the shot: `strewn` is dust that falling pieces throw up off the road (from 1.75 s, by hand: where, how much), `landing` three billows that strike the road before the containers, `veil` the curtain of grains before the base, darkened by hand because it hangs in the shade.
`tongue` keeps the white dust over the roof of the hall. The nest is shaken apart at 140 by a push of 1.6 m/s.

Set by hand besides: strength and `steel` of `Chord`, `Post`, `Cross` and the three `End*`; `struck` ends at 2 and stops where the air is full of dust (one blow of 156 MJ filled the box in one frame, a jump at 182);
the sources from 2.5 s on (three low ones in front that give dust and no gas, for with gas they swell into one smooth roll at 90 to 130; two under the beam from 5.2 s, two on and above the stump, one before the right end of the beam, one behind the right leg), and two that ride in front of the core as it comes down (4.4 s on), for from 140 on its underside hangs before the dust; the colors of old dust by height and age.

Set by hand, by looking at the film: places, sizes, times and amounts of the sources in the two lists `all`; the way and reach of the jets
and the lumps (`stream`, `gone`, `lump`); how fast dust is slowed, sinks and thins (`push`, end of `react`); how strongly
the burst churns in its first three seconds (`push`); how much grit falls out, when and from what height (`lose`); the bundles of specks the charges
throw and the specks seen in the falling grit (`shed`); the colors (`look`).

The face of the core cloud: `churn` keeps small eddies alive, and stirring in `push` feeds it a second time; too much of both makes the dust wrinkled like a brain. So the stirring
falls to 0.3 of its strength between 0.8 and 1.4 s, and `dusty` 0.3 wears old folds down. Without the strong start the burst at 24 to 34 is too smooth.

Set by hand for the width and the top: air drawn in from both sides at 0.7 to 3.8 s (`push`, 0.9), the neck from 5.7 to 8 s (3.0; without it two horns rise beside the core), two sources that bring the front
of the burst down (1.3 and 2.0 s). By hand for the light: dust below 7 to 16 m is made lighter at 4.9 to 7.5 s, for the preview gives it too little; the exposure curve; the haze and foot colors.
The leg smoke comes from seven small sources that wander (`gulp`), not from still ones, which swell into balls; the left side is thinned to 0.55.

The steel: what is drawn of the beam are thin bars (`Bar*`, 0.62 to 0.7 of the solid that falls), rusty red (`FRESH`) on all sides but the front. The torn lining over the cut (`Strip.0` to `Strip.4`) is
five jointed pieces, so that it comes apart in the air.

Try these first (in the header of `dust.metal`):
1. `settle` and `spread`: how long billows keep their detail, how fast old dust turns to haze. Lower `settle` is softer.
2. `feed`: how much dust the cut core goes on giving.
3. `lift` (8) and `heavy` (1.2): how high the column climbs, how firmly the dust sinks.
4. `slope`: how much runs along the ground toward the front.

Known to be wrong, worst first:
- 46 to 72: too little falls. The film has a torn arch, big dark pieces, sprays of dirt and a container dark with specks; ours a pale sheet of dust, small grit and one or two scraps.
- 7 to 30: the two bursts are still too smooth and too streaky, the balls of leg smoke too round and even; the film's have small crisp knobs.
- 180 to 216: the wreck lies flat but has no bent peak at its right end, and dust covers its left half more than in the film. One brace stands up from it at (1200, 830), attached, and faint in the dust.
- 40 to 216, left: the film's smoke lies over the trees out to pixel 200 and keeps a dark part above the leg; ours ends near 450 and is thin.
- 165 to 216: the left end of the row in front does not move, so the dust beside it (1240 to 1300) keeps one steep edge; the film's rolls slowly to the right.
- The tongue over the hall is more torn than the film's, which has one firm white head.
- 100 to 180: a brown shade lies between the cloud and the sheet on the road, straighter than anything in the film.
- 130 to 170: the beam is up to 25 px higher than the film's, then up to 40 px lower: ours starts more slowly and catches up.
- 90 to 130: the core cloud is a little too orange; from 180 on it is about 20 of 255 too light near the ground.
- The steel is cleaner and more even than the film's. The bent bar that flies past at 185 to 216 is missing.
- The sky is a still picture made darker as a whole; the film's clouds move.
