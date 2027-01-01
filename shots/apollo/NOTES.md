# Apollo 11 lifts off

Five engines fire through the launcher onto the deflector, and the trench throws the fire out both ways. Matched to a film of the National Archives (reel 255-S-4655), which is not here and not needed.

This shot has no `.json`: it is three gas programs and a set, and nothing breaks. `stoked shoot` takes the first program, whose header names the set (`scene`) and the others (`layers`).

    stoked shoot shots/apollo/liftoff.metal --percent 50 --frames 20,60,120 --out out/apollo

| File | What it does |
|---|---|
| `liftoff.metal` | exhaust, the two jets out of the trench, the steam and dust they raise; `throttle` is the thrust over time |
| `ignition.metal` | the dirty fireballs of the first second, on a grid three times finer |
| `frost.metal` | cold vapor and ice coming off the tank |
| `build_set.py` | rocket, launcher and ground. The rocket's climb is its animation; `follow` in the header tells the gas where it is |

To make a shot of steps of it, for a rocket that also breaks or floods something, name each program in a step of its own: `{"scene": "set.blend", "look": {...}, "steps": {"exhaust": {"do": "gas", "program": "liftoff.metal"}, ...}}`; `layers` and the settings of the picture then move from the header to the shot.

**In your copy** take `"carry": "old"` out of all three headers. It keeps an older way of carrying smoke, for this finished shot only, that makes smoke from nothing. Without it there is less smoke: set `dust` and `thickness` in `controls` again.

Change first: `speed` and `life` (exhaust), `dust` and `thickness` (how much steam, how dense), `fire`. For a larger or farther rocket see "How dense smoke must be" in `docs/rebuild.md`.
