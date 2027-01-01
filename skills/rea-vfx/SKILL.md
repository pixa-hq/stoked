---
name: rea-vfx
description: Recreate a visual effect from a video clip with the Stoked engine and Blender. Use when given footage of an explosion, collapse, fire, smoke, dust, launch, water, snow or sparks and asked to rebuild it as an editable 3D effect. Without footage use the skill `stoked`.
---

# Reverse engineer an effect from footage

You get a clip. You deliver a folder `shots/NAME/` that rebuilds it: a Blender set, a shot file, effect programs, and a clip
of film and render side by side. The effect must come from simulated causes, so that someone can change them afterwards.

Tools: `stoked` (`study`, `match`, `fall`, `shoot`, `side`, `compare`), Blender without a window, `ffmpeg`. Read `docs/rebuild.md` first: one page, from the clip to the first picture. It and the table in
`docs/start.md` (which shot to copy) are enough to begin. Open `docs/match.md` up to "Building the set" when you match, and before writing a gas program
`docs/programs.md`, the answer of `stoked steps program`, and the program of the *one* closest shot.

If runs side by side mix up results, give each its own `STOKED_CACHE` folder.

## 1. See what happens, before building anything

First make the clip fit to work with: old video is often stored with pixels that are not square (`ffprobe`, or 720x480 shown as 4:3). Make a square-pixel
clip at the shot's frame rate, replace tape dropouts by the frame before, and use only that. If the whole picture jumps brighter or darker, that is the
camera: key `exposure` later, do not change the fire.

Run `stoked study` (with `--crop` if the effect fills less than a third of the picture, or it says little). Then pull frames every 2 to 4 and enlarge the place where things begin. Write `shots/NAME/NOTES.md`:

- **Causes, in order, with frame numbers.** What moves first? What does it set off? Most bad copies get the order wrong.
  Step through the first burst at the film's full frame rate and list everything that goes off, with its frame. Nothing may go off in yours that is not in that list.
  `stoked study` can miss a first burst that covers under 1% of the picture. In a slow failure read `subject.starts`: which part goes when.
- **What the effect destroys**: sheets, windows, signs. Build them; do not leave them in the plate.
- **Sinking or tipping**: a falling thing that grows, or whose top comes into view, tips toward the camera.
- **Each separate effect**: where it is born, how big in its first frames, how fast it grows, when it stops being fed,
  what it rides on, how it ends. Real blasts start small and are fed for a while; they never appear at full size.
- **Look**: color where thin and where thick, lit side and dark side, soft or hard edge, size of the lumps, what shows through.
- **Streaming**: which way smoke, water or fire travels in each part of the picture, and how fast (`streams` in `stoked study`). Follow three lumps by eye
  over half a second to check. Smoke that moves sideways, or that fills the picture without rising, means wind; write down its direction. Hot smoke that hardly climbs is blown toward or away from the camera.
- **Scale**: one known size, checked against falling things: a free fall drops 4.9 t² meters. If it does not fit, the clip is slowed or the size is wrong.
  Slowed: find by how much from something of known acceleration, check it with the drift of the cloud, and build in real time with `"slow"` in the `look`.
- **What moves but is not the effect** (water, trees, people): it needs a plate for every frame, and has to stay out of the measuring (`--part`).
- **What you cannot tell.** Say so; do not make it up silently.

## 2. Match camera, light and set

Use `stoked match`; read `trust.not_tested` as well as the level. If the camera is still or only turns, keep the real picture as the backdrop (`match plate`, `F.backdrop`)
and build only what breaks, burns, casts shadows, hides the effect or is hidden by it. Things in front of the effect (trees, poles) must be
in front of it: `F.card` for solid things, `F.front` for twigs and grass. If the sky is burnt out, or no frame is free of the effect, read those parts of
`docs/match.md` first. Decide before making the plate whether film or a video camera took the pictures: fire that goes orange, yellow, white means `"video": true`,
and then the plate needs `F.undevelop(..., video=True)`. A plate made for one is wrong for the other. If your own fire lights the footage, the film's fire light must
come off the plate first: render the set once in plain grey, divide the footage by that light, and repeat once when the effect is final (`shots/shopfire/paint.py`, `refine.py`). Run `match check`, and look at the overlay. Then render one
frame with everything gone that will fall: the plate shows there later. Fix set and plate before simulating.

## 3. Build causes, then effects

A shot file has steps: `fracture`, `rigid`, `gas`, `water` (`stoked steps` lists every setting).

- Pieces break and fall by themselves. Charges start things: `frame`, box `min`/`max` (where pieces stood at the start), `of` (which objects),
  `crush`, `push`, `dust`, `gas` (cubic meters let off), `lasts` (seconds it keeps pouring, riding on the pieces).
- Read `warnings` in the answer of `shoot` first: joints lost, pieces that hang on nothing, charges that cut nothing.
- Dust comes from events: `at.broke`, `at.hit`, `at.blast`, and `at.crush` for buildings that fall onto themselves.
- An effect that already runs in the first frame: let the gas start early (`frames` from a negative number), and feed standing smoke over its full height, not only from below. Tune this past until frame 1 fits, before anything later.
- **Density goes with the size of the shot.** Raise it until the edge of a lump is as many pixels wide as in the film, about one from far away. Too little of it reads as fog, and no other setting cures that.
- Give flat smoke some sooty and some pale patches. Without them neither the eye nor `compare` can see it move.
- `push` sees `g.age` and `g.dye` only with `"marks": true` in the header; without it they are 0, and lift or weight that depends on them does nothing. Read the report's warnings.
- Texture must travel with the smoke: mark it in `dye` when it is born. Noise fixed in space makes smoke boil.
- A source that lasts starts small, inside smoke that is already there, and grows. One that switches on at full size reads as a new explosion.
- Light and dark smoke mix. If `dye` is set at birth and nothing evens it out, the first puffs stay flat, bright balls: draw it toward a middle value over the first second.
- A thing the pieces land on, but the eye should not see, needs `ghost=True` and its name in the `rigid` step's `on`. Otherwise it is a wall for the smoke and cuts it off in a straight line.
- **Avalanche, ash flow, dust front:** follow "Flows that hug the ground" in `docs/match.md`. No known size: "Scenes with no known size", same file.
- `--draft` coarsens the gas and changes how it moves: fronts run about a third slower. Tune speeds with `--percent 50` instead.
- Big clouds that live more than a few seconds and turn into smooth balls: `churn` 1 with `wisps` 0, `mix` 0 and `spread` 0 (docs/foundation.md).
- White smoke, steam and snow need `smoke_color` 0.92 to 0.97 and no `glow`: their light is right by itself.
- Dust is heavier than air: it falls, meets the ground and runs outward. Hot smoke rises and cools. Stir where things move fast, not everywhere.
- **Thrown earth, sparks with smoke, rockets, falling grit**: gas cannot hold anything thinner than two cells. Throw `bits` (`shed`, `fly`) in bunches: one direction
  per bunch, many speeds and sizes, `hurl` for drag. The bunch draws out into a thread by itself. Set `b.trail` in `fly` to leave smoke behind.
  Sum it up first: `trail` x meters flown x number of bits x density per smoke = square meters painted black. Ten times too much makes brushes, not threads.
- **An explosion is two things**: cold earth that is thrown, slows and falls, and hot gas that keeps climbing. Give them separate jets. Let the jets break out a frame or two apart.

### A building that goes bay after bay

(For a tower that leans and folds, see "To make a tower lean and drop" in `docs/foundation.md`, under "Rigid pieces".)

Get the fall right first, against 10 or so points followed in the film, with `stoked fall SHOT --points tracks.json` (`docs/match.md`): seconds a
round, no pictures. One change at a time:

1. **When** each part goes: cut the columns about two lines ahead of the sag. A bay sinks only once the line behind it is cut too.
2. **How fast** it sinks: `crush`. Lower is faster. It makes the steady speed; the first storey is a free fall.
3. **How the bend travels**: weak slab to slab `joints` let it through, stiff ones make the roof sink as a board. Weak slab to column joints let the
   near corner tip up before it falls; strong ones hold bays out in the air. `times` is the concrete, `steel` the bars that hold on after it cracks.
4. **Where it stops**: something low has to stand under it. Look at what the film leaves.
5. Thin bars and cladding that bend along are `skins`, not pieces. A curtain is a `cloth` step with `"holds_gas": true`.
6. **Dust**: let the gas expand where dust is born (`g.expand` in proportion to new smoke, a little; never `at.crush`, whose air the pieces move themselves). That gives lobes their height, and too much of it
   makes tall round balls.

## 4. Loop

1. Few frames first: `stoked shoot SHOT --percent 50 --frames 40,60,90 --out DIR`. Then `stoked side pairs` puts film and render next to each other, cropped and enlarged. Judge by that sheet. In the first two seconds look at every third frame: stills far apart hide things that pop up. (`--frames` gives pictures but no clip; a full run gives a clip but no pictures.)
   As soon as place and size are about right, draw one frame with `--final` and judge by that from then on, every few rounds: density, color and light look different there.
2. Measure what can be counted: `stoked side curves` gives contrast, area, width and height per frame, film against ours. It catches wrong size and timing in seconds.
   Name the open sky with `--sky`, or moving clouds count as smoke.
3. Fix the largest fault only, in this order: **timing, place, size, motion, density, color, fine detail**.
   Smoke in the wrong place: against the clean plate, measure how much light it takes at each height, film and ours, and note the height that differs most.
   Then switch off one source at a time (each jet, ring, trail, `lose`), measure that height again, and change only the source whose absence cures it.
4. When the frames hold up, render the full clip, put it beside the film and look at frame pairs every few frames.
   Do so after every change to a source: it can uncover something two seconds later.
5. **Nothing is matched before its motion is.** Run `stoked compare` on the full clip and read `streams`, which comes first: in every place and half second
   where the film streams, direction within about 20 degrees, speed within about a quarter. Then watch both clips play. `stoked side motion` measures a few frames or one part.
6. Read `outline` for a cloud: where its left, right, top and foot are over time, film against ours, and where that cannot be told. Fix the front's place at three times before its look.
7. Read the rest of `stoked compare`; `shimmer` in a final of slow smoke is cured by `--calm` (`docs/finals.md`). It cannot say whether something looks real: trust your eyes over it when they disagree, and say so.

Then ask: covering the labels, which one is fake, and what gives it away? Write that down as the next fault. Stop when the answer
is small, or when the engine cannot do it; then name the missing ability instead of faking it for this one shot.

## Rules

- Never change the engine to suit one shot. Never put film pixels where the effect itself is.
- Keep old versions; compare the new one with the last, not only with the film. When someone approves a part, save its frames and hold every later version against them.
- If the footage's license is unknown, keep it out of the project folder and say so.

## Hand over

`shots/NAME/`: `build_set.py`, `set.blend`, `NAME.json`, programs, `NOTES.md`, `REFERENCE.md` (source, license, start, crop, frame rate).
Plus the side by side clip, what still looks fake (worst first), and which three controls someone should try first.
