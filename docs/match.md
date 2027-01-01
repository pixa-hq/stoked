# Matching a set to footage

From a clip to a Blender set that sits on it. All of it runs without a window and off the GPU; pictures are never sent anywhere.

    stoked match camera film.mp4 --start 4.15 --seconds 7 --fps 24 --out shots/new/match   # look at clip frame 1, then:
    stoked match camera ... same ... --hints shots/new/hints.json                          # seconds: tracks are kept
    stoked match plate shots/new/match --frames 1-20 --erase "186,900,192,466,496,452,486,870"
    stoked match light shots/new/match
    blender -b --python build_set.py            # with footage.py, below; save set.blend
    stoked match check set.blend shots/new/match --frames 1,20,60

Pixels always count from the top left of the uncropped clip. Frames count from 1. Meters, Z up; the ground is z = 0.

## Camera

`match camera` cuts out the clip, follows features with Blender's motion tracker, throws out what moves by itself, and decides:

- **turning** (a phone, a tripod): only direction and lens change. Distances cannot be measured, only worked out from the ground.
- **moving**: Blender solves it from several starting lenses; each is then refined by adjusting all cameras, points and the lens together. A sixth of the tracks is held out, and `error_px` is measured on those alone.
- **still**: everything comes from the hints.

It writes `camera.json`, the clip and `footage.py` into the folder. Cut the clip so that it holds one shot, and most of it before the smoke.

### When not to trust it

`trust.level` is `good`, `doubtful` or `bad`, with the reasons and what to do about each. **Never build on `bad`.** `doubt.focal_percent` and `doubt.tilt_deg` are one standard deviation. A low `error_px` alone proves little: a camera that hardly moves fits any lens. Cuts, too few still features, solves that disagree, views less than a degree apart and marks that contradict the motion are all reported. What it cannot see: a wrong known size, a right angle that is not one, or a film that was stretched. `match check` on later frames is the real proof.

`trust.not_tested` lists what the level says nothing about, because it was given in the hints and nothing in the clip speaks for or against it: the known size, and with it every distance, and the lens if you gave it and the camera turns too little to tell. A lens that contradicts the turning is reported as a doubt.

### Hints

Mark them in frame `frame` of `clip.mp4`, by eye from an enlarged picture; lines are moved onto the nearest clear edge within a few pixels (`"snap": false` stops that). All are optional.

```json
{"frame": 1,
 "vertical": [[489, 543, 482, 794], [190, 556, 179, 792]],
 "level": [[[190, 556, 345, 521], [179, 821, 335, 817]], [[345, 521, 489, 543], [335, 817, 482, 825]]],
 "square": true,
 "even": [[[335, 817], [336, 783], [337, 750], [338, 717]]],
 "horizon": 391,
 "size": {"foot": [334, 900], "top": [344, 431], "meters": 50.6}}
```

- `vertical`: upright edges, x1, y1, x2, y2. Long ones, on both sides of the picture.
- `level`: edges that lie flat; put parallel ones in one list. `square`: the two lists meet at a right angle. Only say so if you know: it can decide the lens.
- `even`: the same sill on storey after storey, from the bottom up.
- `horizon`: a row, or two points. Only a true one: sea or a far plain, not rooftops.
- `focal_px` or `fov_deg` (across the picture), if the lens is known.
- `size` (points are pixels, `[x, y]`; a single number is an error), one of: `foot`, `top`, `meters` of something upright on the ground; `a`, `b`, `meters` between two points on the ground; `left`, `right`, `foot`, `meters` for a width square to the view; `camera_height` (with a `ground` pixel if the camera travels). For a camera that travels add `"again": {"frame": 240, "top": [688, 312]}`, the same corner in a later frame; without it the scale leans on whatever was solved nearby, which may be the bush in front.

## Building the set

`footage.py` lands beside `camera.json`:

```python
sys.path.insert(0, "shots/new/match")
from footage import Footage
F = Footage("shots/new/match/camera.json", crop=[720, 720, 0, 270])   # width, height, left, top
F.start(1080)                       # frames, speed, picture size and the matched camera, moving or not
C = F.on_ground(334, 900)           # stands on the ground at that pixel
top = F.reach(C, 431)               # how high above C the picture row 431 is
R = F.on_plane(482, 825, (0, 0, 8.7), (0, 0, 1))   # a point on a known plane
P = F.at(300, 500, 80)              # 80 m deep at that pixel
Q = F.meet((1, 865, 209), (240, 688, 312))         # one point marked in two frames: the surest, if the camera travels
F.color(420, 640, normal=(0, -1, 0))               # base color that will look like that pixel in this light
F.light()                           # sky and sun; through_smoke=True: clouds dim the sky for shaded footage
F.backdrop(900)                     # the footage behind everything
F.relief()                          # instead of a backdrop, if the camera travels
F.card("Trees", outline, foot)      # an upright cutout of it
F.on(obj)                           # any shape dressed in it
F.front(light, cover, distance)     # footage in front of everything, see-through where `cover` (0..1, one per pixel) is small: twigs, grass, wire
```

### When something moves in the footage

A still plate cannot show a machine that drives or tips. Give one picture for each frame instead, with only the filmed effect taken out:

```python
F.film("plates/####.png")           # frames by number; linear light, 16 bit: footage.write_plate(path, screen) makes them
F.on(obj, shaded=True)              # shows that film, pixel on pixel, and takes the shadows of what we add
```

Model what the effect touches, passes behind or shades (ground, wheels, the moving body), in simple shapes and moved as in the film, and dress all of it with `shaded=True`. These shapes hold grains and gas, hide what is behind them, and take our shadows but not each other's, which the film has already. Set `"glare": 0` in the shot's `look`: the film has its own. Previews and finals both show the caught shadows. `shots/dump` does all this; its `match/plates.py` shows how to take soil out of a film: other frames through the ground plane, moving parts from the first frame turned as they turn.

`F.near(px, py)` gives the depth of solved points around a pixel. Use it for the lie of the land, not for edges.

**Under a cloud on an overcast day** there is no sun, so nothing casts a shadow, yet film shows walls and ground near thick smoke turn dark: the cloud hides part of the sky. Pieces always feel this. For footage dressed `shaded` ask for it with `F.light(through_smoke=True)` (in the scene file `"sky_through_smoke": true`). It is off otherwise, because it changes the picture of every shot tuned without it. The light is followed from bounce to bounce through the smoke, with lamps or without; nothing in it is fitted. It costs about 0.05 s a frame at 1080p with 16 samples and a cloud over a third of the picture. With the switch, finals agree with previews: on five walls of `shots/ttower` at frame 60 within 5 of 255 levels. It darkens only what has shape in the set: a tower that is a flat card gets the shade of a flat card. To tell shade from thin dust in front, fit `now = a * before + b` over the pixels of one wall in linear light: `a` alone falls under shade, `b` rises with dust in between.

**A piece must fall behind something in the film, but comes down nearer:** dress that thing with `F.on(obj, shaded=True, before=True)`. The camera sees it instead of any piece of ours, whichever is nearer; dust before it stays before it. `F.front` cannot do that: it covers the dust too, and its edge shows as a line that stands still. Give the shape depth below the ground if pieces lie at its foot. Finals take the box around the object.

**What must be real geometry:** whatever breaks, burns, casts a shadow, catches firelight or is passed closely by the camera. Footage is shown unlit: unless dressed with `shaded=True`, no lamp or shadow of ours falls on it, it casts none, and gas does not feel it. The rest can be footage, and usually should be.

`match plate` takes the middle value of many frames laid over each other, which removes people and cars, and widens the picture to all the camera sees while it turns. Give it frames from before the effect, or `--keep dark` if the effect is brighter than what it covers, as white water is: a rock then shows if it was bare in a few frames. `--erase` paints out what the set builds for real, so that nothing stands behind it when it falls; it blends across, so expect a blur where the city should be. A travelling camera gets one frame; take one from the middle of the move. A flat backdrop slides against the set as the camera travels, so use `F.relief()`, which shapes the footage by the solved points, and cards for what stands clear in front. What that one frame never saw stays empty. `--erase` only blends across each row: a large hole needs filling from frames in which the place is free.

`F.card` has hard edges. For trees with sky between the twigs use `F.front`: `light` is what the tree itself sends, in scene light (`F.undevelop` turns a screen color into it), without what shines through; it is laid over the finished picture. Get both from two pictures of the tree before different backgrounds, such as bright sky and black smoke: cover = 1 - (difference of the two) / (difference of the backgrounds). `shots/fieldblast/make_plate.py` does it.

**Soft edges.** A mask of yes and no cut into geometry gives hard steps and a fringe: a pixel on the edge of a window is half fire, and keeps that color when the fire behind it is replaced. From the rough mask, `matte` makes both what is needed for a clean edge:

```python
own, cover = matte(light, stands, band=4)      # light: the plate as scene light; stands: True where the thing is
```

`own` is the light without what shone in from behind, `cover` how much of each pixel the thing hides. `band` is how far from the mask's edge a pixel is decided anew: the error of the mask plus three times the lens blur. With a picture of what is behind, give it as `behind`. Then

- `F.front(own, cover)` for what stands before everything, smoke included. It stays on its pixels of the footage while the camera shakes or turns. Use it for thin things, too:
  against smoke the preview decides each pixel of a card or a modelled wire as a whole, so their edges come out as steps and dots;
- for a cut-out with smoke both before and behind it, write the plate with alpha: `write_png16("match/plate.png", np.concatenate([own / PLATE_SCALE, cover[..., None]], -1))`. Dress a shape that reaches a few pixels past the edge. Look at the edge enlarged beside the film: on the shop fire it still leaves a grey rim.

If no frame is free of the effect, take each part of the plate from the frame that shows it best (often the last ones), blend a smooth sky across, and mirror strips of tree line.

**A burnt-out sky needs care.** Above about 240 of 255 the display curve is so steep that a trace of blue on screen becomes light with twice as much blue as red. Alone it looks right; thin smoke before it turns bright blue. Take most of the color out of the plate's light there (`L` in `make_plate.py`). To tell this from a wrong smoke color, undevelop a pixel with and without smoke and divide: if the share is the same in red, green and blue, the plate is at fault. Such a sky also hides thin smoke: it takes an optical depth of about 1.5 before it shows grey, and 5 for black.

Set `"glare": 0` in the shot's `look` when the backdrop is footage. The film already has its lens glow; a second one turns black smoke grey.

Blender has no negative frames (`frame_start` below 0 silently becomes 0). If the effect starts before the clip does, shift the clip: film frame 1 at scene frame 5, say.

## The fall, without pictures

`stoked fall` runs a shot only as far as its rigid step and says where things went. No gas and no pictures: a round takes as long as the
simulation. Get the fall right with it before making any dust.

    stoked fall shot.json --of "/Set/Roof*" --last 200                      # meters, and pixels of the picture
    stoked fall shot.json --points tracks.json --frames 60,90,120,150      # against the film

`tracks.json` holds places followed in the film, by eye or by a tracker, each beginning before it moves:

```json
{"crop": [0, 0, 1920, 1080], "shift": 0,
 "points": {"corner": {"on": "/Set/Slab.10*", "film": [[50, 612, 214], [120, 613, 231], [150, 618, 402]]}}}
```

- `film`: frame, then pixels right and down. `crop` is the part of the film the shot's picture shows, `shift` is added to film frames to get the scene's. Leave out both if they are the same.
- `on` (what it belongs to) and `at` (its place in the still set, in meters) can be left out: the piece seen at the first film pixel is taken. `set_is_off_px` and `nearest_corner_px_away` say how well the set sits there.
- The answer gives the mean miss, the worst point and frame, and for each point its way in film and ours, when each `starts`, and the miss right and down apart. All frames are in `fall.json`. Motion counts from the point's first film frame, so a set that is a few pixels off does not spoil it.
- Fix the starts first (when charges go), then the speed (`crush`), then the shape of the sag (`joints`).
- Charge boxes are square to the world. If the building stands askew in it, name what a charge cuts with `of`.

## The camera's response

How light becomes screen color is one thing for all effects: `Response` and `develop` in `render/src/lib.rs`. The `look` of a shot sets it, in take shots, step shots and gas program headers alike.

- `"white"` and `"black"` in `look` are the colors (0 to 1, as on screen) that the brightest light and the deepest shade have on an old print. Read them from burnt-out snow or sky, and from dark forest.
- `"video": true` is a video camera or phone. The light of all sources in a pixel is added up. Then red, green and blue clip apart: straight up to 0.8 of the most the sensor holds, then a short bend to 1 (`1 - 0.2 exp(-(x - 0.8) / 0.2)`), then sRGB. Black-body light at 2000 to 2300 K has far more red than green, and more green than blue. So as fire or sparks get brighter they go red-orange, orange, yellow, near white, in that order, and blurred edges of a white core turn yellow and orange by themselves.
- Without it, a film curve: channels leak into each other, so bright orange burns out to cream and never turns yellow.
- Which one? Look at a burnt-out core in the footage. A yellow or orange rim round white means `video`; an even cream or pink-white means film.
- First set `exposure` so that lit walls match, then the brightness of the fire. If a core is white where the film is yellow, there is too much light: lower the light, not the temperature. If the color is wrong at the dim edge, the temperature or `tint` is wrong.
- `color_edges`: video keeps color at half the picture's size, and cameras sharpen it. Thin bright lines then get green and pink edges. 1.5 gives about as many green pixels in a spark stream as a filmed grinder has (1.1 to 1.3%); without it there are none. It is a measured match, not a taken-apart camera. It works on the whole picture, so a backdrop from film is sharpened a second time, by about 1 of 255 on average. 0 is off.
- `shutter` (0 to 1, 0 is off) smears what moves in previews over that part of a frame, as Blender does at 0.5. It takes eight steps in time, so very fast things show them. Smoke is not smeared.
- `glare_color` tints the wide glow (many lenses glare violet); `glare` is how much, 0 when the backdrop has its own.

A backdrop must go through the same response backwards. Give the shot's file: `stoked match plate DIR --look shots/new/new.json`, and the same for `match light`. They keep it as `look.json`
beside the camera, and `Footage` takes colors back by it. In your own scripts: `L = footage.look_of("shots/new/new.json")`, then `footage.undevelop(screen, **L)`. Run `match plate` again after changing the look.

**Pale ground that is burnt out, with our shadow on it** (snow, sand, concrete): burnt-out pixels do not say how much light there was, and the shadow then shows wrong colors and the tape's blocks.
`footage.relight(screen, shade, sun, L)` gives such pixels the light this ground would send, between `shade` and `shade + sun`. Read `shade` from a shaded part. If our shadow comes out too bright, lower `most`.
Shade that the film's own effect throws on the ground must come off the plate first, or ours darkens it a second time: the ground then looks like a dark ledge under the cloud (`shots/avalanche/make_plate.py`).

`footage.py` in the match folder is a copy from the day the camera was matched. After an update of Stoked copy `io/blender/footage.py` over it.

**Moving a shot's folder** is safe: pictures in it are named from the set's folder in `set.scene.json`, and films and pictures in it from the match folder in `match/*.json`. A name that is
out of date is looked for below the folder of the set, by the longest end of its path. If nothing is there, `stoked shoot` stops with `NO_FOOTAGE` and the full name before it simulates anything.
Keep the film (or its `match/clip.mp4`) with the shot: a film elsewhere is kept by its full path.

## Light

`match light` reads the sky through the renderer's own display curve, backwards. Give what it cannot know in `--hints`:

```json
{"shadow": {"foot": [610, 840], "top": [612, 700], "tip": [700, 872]},
 "lit": {"at": [500, 900], "normal": [0, 0, 1]}, "shade": {"at": [640, 880]},
 "patches": [{"at": [420, 640], "color": [0.75, 0.75, 0.73], "normal": [0, -1, 0]}],
 "sky": [[360, 40], [500, 200]]}
```

`shadow` gives the sun's direction, `lit` and `shade` (one surface, in and out of shadow) its strength, `patches` of known color how strong the sky is when it is burnt out. A burnt-out sky without a patch is only a lower bound, and the notes say so. Its color is then a guess too, often far too blue: set `horizon` and `zenith` by hand to a nearly grey light and check with a lit surface.

**When only the low sky is in view** (its top less than about 12 degrees up), what lights the scene from overhead is not in the picture. Without a `shadow` in the hints the day counts as overcast: the sky is then taken from the standard overcast sky (CIE), three times as bright overhead as at the horizon. This lights level ground 2.3 times as much as a sky that is everywhere like its horizon. The result says so in `overhead` and in the notes. On a clear day set `zenith` by hand.

## Check

Draws the set's outlines, corners and rims over the clip and finds, for each edge at least 16 pixels long, the nearest edge in the footage that runs along it. `median_px` is the answer; `by_chance_px` is what the same edges score in wrong places, so a number near it means nothing fits. `whole_set_off_by_px` appears when one shift would fix most of it. `worst` names the objects to look at, `not_compared` those with edges of which the footage shows none. Shapes that wear the footage (`F.on`) count by their outline alone, where it stands before something farther away; cards, backdrops and dressed shapes with `stoked_ignore` do not count. If nothing at all can be compared, the check fails and says `nothing compared`. Always read the picture as well: repeating storeys can match one floor off. Before simulating, also draw the set **without what will fall**: the plate behind it shows then. Check late frames, not only the marked one: that is where a wrong depth shows.

## Limits

One lens for the whole shot in our renderer (Blender follows a zoom). No lens distortion, no rolling shutter: phones bend a little. Plain or blurred pictures, water and crowds give too little to follow. A camera that only flies straight ahead gives poor depths.

## Footage that moves, and catches light

A `#` run in a plate's name is the frame number: `plate_####.png`. `F.film` above writes one that follows the scene's own camera (`"own": true`); without that, every picture is thrown from the place given in `p` and `q`. Each file is 16-bit light divided by 8. On a footage material in Blender:

- `stoked_catch`: how much spark and fire light it throws back, in the footage's own colors. 1 is plain paint, 0 none.
- `stoked_shine`: three numbers, light it throws back in a color of its own.
- `stoked_roughness`: how glossy it is.

Take the film's own sparks, and the light they threw, out of the plate first.

## Flows that hug the ground

Avalanches, ash flows, dust fronts, cold fog: air made heavy by what it carries. `shots/avalanche/snow.metal` is an example. In the order that works:

1. **Weight, not wind.** In `push`, `v.z -= heavy * load * dt`, with `load` the smoke, capped at about 3. The front runs about as fast as `sqrt(heavy * load * depth)`: set `heavy` from the speed measured in the film.
   On a slope add the push downhill, `heavy * load * slope`, sideways.
2. **Time.** Start the gas well before the shot (`frames` from -250 or so) and let the *dense* part leave the source first. Thin gas stalls where the slope ends, and dense gas behind it then breaks through far too fast.
   Turn the film's front into meters, frame by frame (`F.on_ground(x, y)`), and compare ours at three times before touching anything else.
3. **What it picks up.** Fast air at the ground lifts more: add smoke low down where speed is high, and `g.expand` with it. Lumps in this feed must be as large as the billows you want: 50 m for billows of 30 m.
4. **Where it stops or drops onto flat ground** it climbs. Do not make the dome with `g.expand`: that blows up one smooth ball. Let the stream run into something: slow the air
   hard within some meters (`v.xy /= 1 + speed * dt / 4`) where earlier snow lies heaped up, 30 to 60 m high. It climbs about `speed² / (2 * weight * load)`, so it needs
   speed and a modest `heavy` (5 to 13). In the gully before it add the pull downhill too, or it arrives too slow and just stops.
5. **Brakes.** Divide the sideways speed by `1 + speed * dt / meters`; shorter `meters` in woods and rubble.
6. **Low crinkled sheets, not tall round balls:** `billows` 1 with `billow_size` a quarter of the cloud's height, `wisps` 0.7; or `churn` 1 with `wisps` 0 and `mix` 0, best when the cloud lives for more than a few seconds. Dust that goes soft as it ages: add `dusty` 1. Weight decides between sheets and towers:
   if the lobes stand too high, raise `heavy` and hold the speed with 5. Gas that swells (`g.expand`, 3 and 4) makes smooth balls: use as little as the shape allows, and stop it early.
   Thin bright rims need dense smoke: raise the density in `look` before touching the light.
7. **Contact.** The ground must be real geometry in the set, `F.on(land, shaded=True)`, or the cloud floats. The floor of the box lies on it.
8. `--draft` makes the front about a third slower. Tune speed with full cells at `--percent 50`.

## Scenes with no known size

1. Take a guess from something alive or built: a grown conifer 15 to 25 m, a storey 3 m, a person 1.7 m, a car 4.5 m.
2. Check it by time, which cannot be faked: a free fall drops 4.9 t² meters; a lump thrown up comes down after 2 v / 9.8 s; large billows turn over slowly, about their size divided by their speed.
3. If only the camera's height is open, everything scales together: twice the size needs twice the speeds, and `heavy` twice as large.
4. Write the guess, what it rests on and how far it may be off into `NOTES.md`.

## Lights for a cloud in the film's colors

Measure, do not guess. Render one frame, take the median color of the cloud's shaded face in film and in ours, both back to light with `undevelop`. Shade is a sum: so much of the sky, so little of the sun (a white cloud lets 3 to 4% of
the light of sunlit ground around to its dark side). Two renders with different suns give both shares; then solve for the sky's color.
