# What happens

Steady fire, already burning when the clip begins. No blast, nothing breaks. In order:

- 1-144: rubble alight over the whole floor inside the door. White low and left of the middle, yellow above, dull orange under the door head.
  Blown out: hardly any tongues can be told apart, the edge between yellow and orange billows slowly.
- 8-45: fire catches under the ceiling behind the broken end of the window; two gaps between rafters go from dull orange to yellow.
- 30-144: the fire behind the sooty left pane grows from orange to yellow-white at the sill. The soot hides everything above 1.5 m.
- 64-72: the whole picture jumps brighter and settles: the camera, not the fire.
- Roof: **wind.** All smoke streams to the left, about 100 px/s (of a 960 wide picture) at the left and 25 to 60 at the right, and hardly climbs in
  the picture although hot smoke rises: so it also blows away from the camera, or nearly so. A far curtain, orange at the roof edge and dark red above, lit
  by a fire that is never seen; its right edge, against black sky, moves left (column 740 to 600). In front at the left a dense mauve billow with
  a clear lumpy edge, pale and sooty in patches, lit by floodlights. A faint grey puff at the brick wall on the right. A few bright sparks.
- Wet ground, rubble and the left door reveal shine orange.

Scale: door opening taken as 2.1 m high. Nothing falls, so it cannot be checked. Lens (40 degrees) and horizon are guesses:
the picture has too few level lines at different heights to fix them. How far back the roof fire is cannot be told either (11 m used).
Not told apart: whether the haze under the door head is smoke or lit wall behind it.

# What was built, and why

- The camera was a video camera: red clips first, then green, then blue. With `video` on, Planck's light at one multiplier gives the film's run from
  orange under the door head to yellow to white at the floor. Under the film curve it came out pink.
- The door: fuel seeps from the rubble and burns where it meets air; a layer of hot soot hangs under the ceiling and lowest at the sides.
- `heat` in `roof.metal` is not heat but a shade of soot that rides along. Without it the billow is one flat color and its motion cannot be seen.
- Roof smoke is fed over its full height, not only from below: it stood there long before the clip.
- The veil and exposure of the film's lens are taken out of the plate; `refine.py` then takes off what our own lens adds.

# To rebuild

See [REFERENCE.md](REFERENCE.md).

# Try first

`fire` in room.metal (how blown out the doorway is), `feed` in room.metal (how high the fire stands), `wind_left` in roof.metal (how fast the smoke streams off).

Motion above the roof, px/s left / up, film | ours, in four strips from left to right of a 960 wide picture: 84/12 | 72/24, 48/36 | 60/36, 36/12 | 24/0, 24/0 | 24/0.
Steps of the measure are 12 px/s. Ours varies less from patch to patch than the film's (44 to 61 against 62 to 80).
