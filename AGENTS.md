# For agents

Stoked makes simulated effects for film shots: text files in, pictures out, no window. To install it: [docs/install.md](docs/install.md).

| You are asked to | Follow |
|---|---|
| make an effect from a description, or change one | `skills/stoked/SKILL.md` |
| rebuild an effect from a clip | `skills/rea-vfx/SKILL.md` |
| find out why a simulation is wrong | `skills/debug-effect/SKILL.md` |
| work on the engine | `CONTRIBUTING.md`, `docs/foundation.md`, then `nvidia/PORTING.md` |

The short way: `stoked doctor`; `stoked new NAME --from wall` (or blast, fire, water, tank); `stoked shoot NAME/NAME.json --percent 50 --frames 14,36,60,90 --out out/NAME`; look at
`out/NAME/sheet.png`; change one cause; look again; `stoked check NAME` says whether it is still sound. `stoked` is `target/final/stoked` after `cargo build --profile final`.

**Rules**
- An effect comes from causes that are simulated. Do not paint it on, and never change the engine to suit one shot.
- Say plainly what still looks wrong and what you did not test. `docs/roadmap.md` lists what the engine is weak at: do not promise those.
- `stoked steps` lists every setting with unit, range and default; `stoked steps program` what a gas program may use. No need to read the source for that.
- Do not change the shots in `shots/`; copy them.
- Footage often has a license. Keep film, and pictures made from it, out of the repository unless `footage.json` beside the shot records it as public domain.

**On the engine:** `.metal` files are the one source for both kinds of card. `cargo test --release` must stay
green, and no tolerance is loosened to get there.
