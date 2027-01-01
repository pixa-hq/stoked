# From a clip to a first picture, and what decides after it

For whoever rebuilds an effect from footage with the skill [rea-vfx](../skills/rea-vfx/SKILL.md). This page is enough to begin; it says which other page to open when.

## The first hour

    stoked study film.mp4 --start 4 --seconds 8                        # what happens where; out/study/moments.png
    stoked match camera film.mp4 --start 4 --seconds 8 --fps 24 --out shots/new/match
    stoked match camera ... --hints shots/new/hints.json               # one known size, upright and level lines: match.md, "Hints"
    stoked match plate shots/new/match --frames 1-20                   # the picture without the effect
    stoked match light shots/new/match
    stoked set shots/new                                               # build_set.py: match.md, "Building the set"
    stoked match check shots/new/set.blend shots/new/match --frames 1,60
    stoked shoot shots/new/new.json --percent 50 --frames 10,40,80 --out out/new_1
    stoked side pairs clip.mp4 out/new_1 out/new_1/pairs.png --frames 10,40,80
    stoked shoot shots/new/new.json --final --percent 100 --frames 40 --out out/new_1_final

`clip.mp4` is the one that `match camera` cut out, in `shots/new/match`: its frame 1 is the shot's frame 1. The program of the effect starts as a copy of the nearest shot in [start.md](start.md#which-shot-to-copy).

**Draw a final frame as soon as place and size are about right**, in the first hour and not at the end. It takes a minute or two. Smoke, thin steel and light look better in it than in a preview, so tuning
density, color or light on previews alone cures faults that are not there. After that, one final frame for every few rounds of previews.

## Scale and speed, before the first program

One known size gives meters a pixel. Then find out whether the clip is slowed. Take something whose acceleration you know: a thing that falls or was thrown (9.8 m/s²), a rocket whose thrust and weight are published.
Follow it over as many frames as you can, fit `place = a/2 · t²` with `t` in seconds of the film, and turn `a` into meters. The clip is slowed `sqrt(true a / measured a)` times. Check with something else, such as how fast lumps of the cloud climb.

A slowed clip is built in real time: scene frames a second = those of the film times the slowing (120 for a clip of 30 that is slowed 4 times), and `"look": {"slow": 4}` in the shot. Gravity, speeds and motion blur are then right, and `clip.mp4` plays as slowly as the film.

## How dense smoke must be

A thick cloud at a distance shows crisp lumps, not because its smoke is sharp but because light gets no farther into it than a pixel or two. What counts is therefore density in proportion to the size of a pixel, and a value that is right for a room is fog on a cloud 200 m wide, or the other way round.
Raise the density in `look` until the edge of a lump fades over as many pixels as in the film: about one for steam and thick dust seen from far away. `stoked rim film.png ours.png --box ...` counts them ([footage.md](footage.md#the-rim-of-a-cloud-stoked-rim)).
As a start: density per meter = 3 / meters that a pixel covers. Try three values a factor of two apart before touching lumps, light or color. An edge cannot be finer than a cell: if it stays soft whatever the density, make `cell` smaller.

A thin sheet of haze or glow is the opposite case. Let it fade in and out over at least four cells across its depth; a hard slab shows the steps of the ray as a pattern. `size` is rounded up to whole blocks of cells, so end such a layer in the program, in meters.

## An effect that is there in the first frame

`study` cannot tell it from the scenery. Start the gas before the shot (`"frames": [-200, 240]` in its header; `at.time` is negative there) and judge frame 1 alone until its outline fits: what it looks like was decided in its past, by when and how hard the sources ran.
Only then look at what follows. In `compare`, everything that waits for a beginning means little then; read `streams`, `outline` and `shimmer`.

## Footage that moves and is not the effect

Water, trees in the wind, people. A still plate freezes them.

- **In the picture:** give a plate for every frame, `F.film` ([match.md](match.md#when-something-moves-in-the-footage)), with the filmed effect taken out of it. Where nothing of the effect was, the film's own frame will do.
- **In the numbers:** `stoked compare ... --part x,y,w,h` cuts the same part out of film and render. Without it the outline of the cloud follows the waves.

A camera that only turns is no obstacle: backdrop and `F.front` are pinned to directions, so soft trees stay in their place in front of the smoke while the picture pans. Rendering with a still camera and adding the pan afterwards is not needed.

## Seen in motion

- Steel thinner than a pixel is jagged in previews. `--percent 200`, scaled down by half, cures it; finals do not have the fault.
- Smoke that drifts slowly shimmers in finals, because every frame is freed of noise by itself. No single frame shows it. `stoked compare` does (`shimmer`), and `--final --layers --calm` takes it out: [finals.md](finals.md#shimmer).
