# Start here

**The idea.** A shot is a folder: a Blender file with set, camera and light, and a text file of steps (`fracture`, `rigid`, `gas`, `water`, `sheet`, `grains`, `cloth`).
You write down causes, such as a charge, a wind, a pour. They are simulated, and the picture follows.

## The first shot

    stoked doctor                                                        # is everything here? each fault comes with its cure
    stoked new hall --from wall                                          # or: blast, fire, water, tank
    stoked shoot hall/hall.json --percent 50 --frames 14,36,60,90 --out out/hall

Look at `out/hall/sheet.png`. The answer is JSON: read `warnings` first, and `pictures`; the other numbers help when something is wrong. The first run of a shot is slower, because its programs are compiled for your card.
`stoked doctor` also builds the ray tracer's program ahead: about a minute and a half (91 and 103 s on an L40S), once for a card, driver and version of Stoked, with busy processor cores and an idle card. It is not a hang. With `--quick` it leaves that out;
runs then begin with a form of the program that is built in seconds and draws more slowly, build the quicker one beside their work, and change over between two frames. The pictures are the same. A run that ends before drops the build.
`hall/NOTES.md` says what to change for what. Then

    stoked shoot hall/hall.json --out out/hall                           # every frame: clip.mp4 and a sheet of the six frames that differ most; single pictures only with --frames
    stoked shoot hall/hall.json --final --layers --percent 100 --out out/hall_final     # Blender: see finals.md

**Is it sound?** `stoked check hall` measures what `hall/checks.json` lists, without pictures, names the first setting to try for what fails, and says which objects cut into each other from the start.
Its limits are those of the template: where you change the shot on purpose, change them too. How to write your own: [instruments.md](instruments.md#check-is-the-shot-still-sound).

**Drafts.** `--percent 50` and few frames. `--draft` also makes cells coarser, and coarse gas moves differently: fronts run out about a third slower. Do not
tune speeds with it. Steel thinner than a pixel looks jagged in a preview; `--percent 200`, scaled down by half, cures that.

**The set.** `build_set.py` makes `set.blend`; after a change run `stoked set hall`. Or make the set by hand in Blender and leave the
script. Stoked reads the .blend whenever it is newer than `set.scene.json` beside it. Everything that breaks must be closed and convex; boxes that touch face
to face are glued there. What is closed is solid inside: faces that look into it are turned when the set is read, and `warnings` names the object. A
room that things happen in needs walls with a thickness. An object with the custom property `stoked_ignore` is drawn, but gas and water pass through it.

Previews show a material's color, roughness and metal, not its Emission: `warnings` says so. A lamp is drawn by both.

**What can be set.** `stoked steps` lists everything, `stoked steps rigid` one step, `stoked steps strength` finds one setting.

**A gas program** is one `.metal` file: a JSON header, then three functions. `react` makes smoke, heat and flame; `push` changes the wind; `look` says
what is seen. More in [programs.md](programs.md).

## Which shot to copy

| Effect | Begin with | Read as well |
|---|---|---|
| A wall blown out, dust | `stoked new NAME --from wall` | [effects.md](effects.md) |
| Blast in the ground | `stoked new NAME --from blast` | "Thrown earth" in the skill `rea-vfx` |
| Fire in a building | `stoked new NAME --from fire` | "Fire" in [programs.md](programs.md) |
| Water with depth: a surge, a pour, splashes | `stoked new NAME --from water` | [water.md](water.md) |
| Water that bursts a tank, floats things or carries them off | `stoked new NAME --from tank` | [water.md](water.md#water-that-pushes-floating-tanks-that-burst-rubble-in-a-flood) |
| Thin water: flood, runoff, puddle, wet ground | the step `sheet` in a set of your own | [water.md](water.md#thin-water-floods-runoff-puddles); `shots/flume` |
| Dust of a falling building | copy `shots/collapse`; harder: `shots/implosion` | foundation.md, "Rigid pieces" |
| Avalanche, ash flow, dust front, anything that hugs the ground | the recipe in [match.md](match.md#flows-that-hug-the-ground) | |
| Rocket, steam | copy `shots/apollo`; `stoked shoot apollo/liftoff.metal --percent 50 --frames 20,60,120 --out out/apollo` | `shots/apollo/NOTES.md` |
| Sand, soil | copy `shots/grains` | foundation.md, "Grains" |
| Snow that lies: footsteps, holes, lumps | copy `shots/snowstep` | foundation.md, "Grains", "Snow that has lain" |
| Cloth, curtains and sheets that hold dust or smoke back (`holds_gas`) | copy `shots/flag` | [cloth.md](cloth.md) |
| Sparks | copy `shots/grinder` | below |

Shots matched to footage (`frameblast`, `ttower`, `fieldblast`, `shopfire`, `surge`, `avalanche`, `dump`, `flume`) are there to read. Some need their film to be drawn: `footage.json` in the shot's folder says so.

**Sparks** have a format and commands of their own, and no Blender final:

    stoked run shot.json --as a                                          # keeps a "take", which never changes
    stoked patch a --as b --set /effects/sparks/cone_deg=20              # a new one, with a change
    stoked review a b --quality review                                   # 1920x1080; --quality final is 3840x2160 and is their final picture
    stoked export b                                                      # USD points and streaks

The same grinder in a furnished workshop: `stoked run shots/grinder/workshop.json --as w`, then `stoked review w --quality review`. Everything in it is modeled by `build_workshop.py`, without footage or pictures.

## Four rules that save a day

**Sizes.** One cell per one or two pixels in the final picture, `ratio` 4, and a box no larger than the effect gets. A box is made of blocks of 16 x `ratio` x `cell` and `size` is rounded up to them; `warnings` says when it grew by more than a quarter.

**Memory.** Finished frames wait on the disk, so a long shot needs no more memory than a short one; finer cells need more. Stoked stops with `OUT_OF_MEMORY` before it
holds 85 % of the computer's memory, or when several runs together have used it up. `STOKED_MEMORY_GB=24` sets a limit of your own.

**Colors of smoke.** `smoke_color` is what a thick cloud of it looks like in white light: soot 0.05 to 0.2, building dust 0.6 to 0.8, steam and snow 0.92 to 0.97.
The light follows from that: a white cloud is as bright as white ground in the sun, dark and even where the sun is behind it. Do not add `glow` to help it.
Only soot, dust and tan smoke below 0.7 are drawn darker than real; shots are tuned to that.

**When it looks wrong**, cure in this order: timing, place, size, motion, density, color, fine detail.

The other pages: [README.md](README.md). Do not read the engine's source for a shot; if a setting is not explained, search for it.
