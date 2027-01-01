---
name: stoked
description: Make or change a simulated effect with the Stoked engine from a description in words - an explosion, a wall blown out, a collapse, dust, smoke, fire, water, sand, snow, cloth, sparks. Use when asked for such an effect without footage to copy, or to change one ("later", "bigger", "more dust"). With footage use rea-vfx.
---

# Make or change an effect

You get words. You deliver a shot folder that runs, a clip, and what still looks wrong. The effect comes from simulated causes, so that the next change is one number.

## 1. Begin

`stoked doctor` once on a machine; cure what is missing. Then read `docs/start.md`, and `docs/effects.md` for how words become causes. Nothing else yet.

- wall, blast in the ground, fire, water, a tank that bursts: `stoked new NAME --from wall|blast|fire|water|tank`.
- Anything else: copy the shot that the table in `docs/start.md` names into a folder of your own.
- Changing a shot that is there: save its pictures of the frames that matter first. Every later version is held against them.

Write down before you touch anything: what moves first, what it sets off, when, how large in meters, from where it is lit. What you were not told, choose, and say so.

## 2. Look, change, look

1. `stoked shoot SHOT --percent 50 --frames A,B,C,D --out out/NAME_1`: the first frames after each cause, and two later ones. A folder for each version; to keep the shot too, copy its .json under another name.
2. Read `warnings` in the answer. A charge that cuts nothing, pieces that hang on nothing, a program that gives no number: cure these before you look.
3. Look at the pictures at full size (`--frames` writes them; a clip run keeps only clip and sheet), not only at `sheet.png`. Name the largest fault in this order: timing, place, size, motion, density, color, fine detail.
4. Change its cause: one thing at a time. `NOTES.md` of the shot and `docs/effects.md` say which number; `stoked steps NAME` gives unit, range and default.
5. Look at the same frames again. If something else moved too, find out why. `stoked check FOLDER` says in numbers whether the change broke something: 0 all holds, 1 the lines that fail, each with the setting to try first.
   A limit you moved on purpose belongs changed in `checks.json`; a shot of your own deserves one (`docs/instruments.md`, "check").

A cause, not a trick: no footage or painted pictures where the effect should be, no `glow` to brighten white smoke, no slower playback for size.
If what is asked needs a new program, `docs/programs.md`. If the engine cannot do it, say so; do not fake it for one shot.

## 3. See it move

`stoked shoot SHOT --percent 50 --out out/NAME_n` without `--frames` makes `clip.mp4`. Look at every third frame of the second after each cause:
`ffmpeg -i clip.mp4 -vf "select='between(n,10,40)*not(mod(n,3))',tile=4x3" -fps_mode passthrough row.png`. Things that pop, slide or stand still show only there.

## 4. Hand over

- The final if it was asked for: `--final --layers --percent 100` (`docs/finals.md`). Try one frame first.
- Where the shot, clip and pictures are. What you changed, from what to what. What you chose without being told. What still looks wrong, worst first. What you did not check.
