---
name: debug-effect
description: Find out why a Stoked simulation is wrong or slow - it explodes, things vanish or creep, a building will not fall, two runs differ, a cloud has the wrong edge or falls behind the film. Use before changing engine code or guessing at settings.
---

# Which question to ask first

A picture shows a fault long after it began. Ask numbers, in this order, and stop at the first question that finds something.

**1. Is it the shot, not the solver?** Most faults are here, and these answers cost seconds.

| Seen | Ask |
|---|---|
| Nothing works | `stoked doctor` |
| It was good once, or came from `stoked new` | `stoked check FOLDER`: which number left its limits, things that cross from the start, and the first setting to try |
| A change shows no effect | the answer of `stoked shoot`: `programs` holds the settings that ran |
| Pieces fall from the start, hang, or a charge does nothing | `warnings` in the same answer |
| Something falls too early, too slowly, or not | `stoked fall SHOT --frames A,B`, for one part `--of '/Set/Roof*'`; against points followed in film `--points tracks.json` |
| Holes, black or white specks in smoke or fire | `stoked shoot SHOT --check ...`: answers of your program that are no number, by function and frame |

**2. Is it only unlike the film?** Then nothing is broken: `stoked compare CLIP FILM` for motion (`streams` first, then `outline`), `stoked rim FILM.png RENDER.png --box ... --from top`
for soft edges. See `docs/footage.md`.

**3. Is it the solver?** Say what is wrong in a number: which value, where, from which frame. Set `STOKED_CACHE` to an empty folder, or stored steps hide everything. Then

| Seen | First command |
|---|---|
| Two runs, builds or settings end differently | `stoked spread SHOT --last FRAME`: it may be chance |
| Anything else: explodes, vanishes, exactly 0, creeps | `stoked probe first -- COMMAND`, then `probe why` with the name it gives |
| `first` finds nothing, or the question is another one, such as "why is it slow" | the table at the top of `docs/instruments.md` |

`COMMAND` is any command that uses the card, such as `stoked shoot SHOT --frames 40 --out out/x`. `probe` needs an NVIDIA card. How to read each answer, and what it
cannot see: `docs/instruments.md`, the section of that command. Read that section before you trust a result.

# Symptom, first try, cost

One setting at a time. Keep a change only if its number got better and `stoked check` finds nothing else worse. The numbers are those of `stoked check SHOT --values --last FRAME`; `fall`, `flag` stand for
the name of your step. Costs are of that step alone, reckoned from what it does, not timed.

| Symptom | Its number | First try | Then | Cost |
|---|---|---|---|---|
| **Pieces** fall before anything pushes them | `fall/standing/over` above 0, or a warning about pieces without a joint | the part that `standing` names: `stronger` for it, `strength` of the real material | a gap: faces must meet within 2 mm, supports stand in `on` | none |
| It stands though the charges went off | `breaks amount` hardly grows | the box of the charge must reach past the joints (`min`, `max`) | fire more storeys; less `steel` | none |
| Comes down in blocks too large | few `breaks amount` | `size` smaller | `uneven` | half the size: 8 times the pieces |
| Blows take too much or too little, pieces sink in | `fall/unsolved` above 0.06 | `rounds` twice | `steps` twice, if below 8 | each up to twice the time |
| **Cloth** goes through something | `flag/crossed` above 0 | the line of the first frame in `stoked check`: move it in the set | `steps` twice; then `thickness` | steps: up to twice; thickness: more contacts |
| Cloth stretches like rubber, or sags | `flag/unsolved` | `rounds` twice | `steps`; then `stretch` of the material | each up to twice |
| Cloth slides off, or creeps | `cloth height` falls | `friction` | hold it (`hold`); under a load it always creeps a little | none |
| **Water** shoots out or loses volume | `water/fullest_cell` above 128 | walls at least two cells thick, a way out where pieces close on it | `cell` smaller | half the cell: about 16 times the work |
| Thin water comes too early or too late | `sheet wet` in one frame | `rough` | volume of the pool | none |
| **Gas** gives nothing | `gas X.metal amount` 0 | is the source in the box, on in these frames, wider than a cell? | `stoked shoot --check` | none |
| Gas runs wild | `gas/X.metal/wind_roughest` above 1.1 | `curl` less | `steps` | none |
| **Grains** vanish | `sand/left` above 0 | `size` of the box larger, or leave out `min` and `size` | let them fall onto ground inside the box | memory grows with the box |
| Grains run too flat or stand too steep | `grains height` | `angle` of the material | `bond` | none |

# Before you change anything

- Go back until what goes into a kernel is right and what comes out is not. That is the place; where it shows is not.
- Make a control run: copy the shot, switch the suspect off (`"churn": 0`, no `debris`, `"gust": 0`), look again.
- Cure the cause. Never loosen a test, clamp a value or add friction to hide it.
- Prove the cure with the same instrument, and with `spread` before and after. One run against one run proves nothing.
- `FAILED`, `UNFINISHED` and `NOTHING CHECKED` mean that nothing was found out, not that nothing is wrong. Say what you did not check.
