# Contributing

Faults and ideas are welcome as issues. For a fault, give the command, its answer, and what `stoked doctor` says. Before a large change, open an issue first and say what you have in mind.

## Build and test

You need Rust (built and tested with 1.101) and a graphics card: an NVIDIA card with its driver under Linux, or a Mac with Apple silicon.
Blender 5.3.1 is needed for sets and finals, ffmpeg for clips. No CUDA toolkit has to be linked: `nvidia/` loads what it needs when it starts.

    cargo build --release                                        # the program is target/release/stoked
    cargo build --profile final                                  # to use it and not change it: slower to build, a little faster to run: target/final/stoked
    cargo test --release -p stoked-core -p stoked-measure        # processor only, a few minutes
    cargo test --release --workspace                             # everything; needs a card, Blender and ffmpeg
    cargo fmt --all
    cargo clippy --workspace --all-targets                       # no warnings, please

Tests marked `#[ignore]` print tables for people who tune something; they do not judge.
`.github/workflows/check.yml` runs what is possible without a card. It cannot see whether a picture or a motion is right: say in your change what you ran, and on which card.

## Where things are

| Folder | What it holds |
|---|---|
| `core` | shots, scenes, errors, random numbers: what every other part talks about |
| `sim` | the solvers (rigid pieces, steel, gas, water, grains, cloth), each a `.rs` file with its `.metal` file |
| `rigs` | the steps of a shot: they turn plain settings into runs of the solvers |
| `render` | the preview renderer |
| `io` | files, and everything that talks to Blender (`io/blender/*.py`) |
| `measure` | what is measured in footage and clips |
| `cli` | the program `stoked` |
| `nvidia` | the part of Apple's Metal interface that Stoked uses, on NVIDIA cards. Read `nvidia/PORTING.md` before you change it |
| `shots` | sets, shot files and gas programs that serve as examples |

[docs/foundation.md](docs/foundation.md) describes what steps pass to each other, and how the solvers work. What is weak today: [docs/roadmap.md](docs/roadmap.md).

## What a change should look like

- One matter per change. A mended fault comes with a test that failed before.
- The `.metal` files are the only source for both kinds of card. Do not write a second version of a solver.
- The same shot with the same seed gives the same bits on the same machine. If your change alters results, say so, and say by how much.
  If it is not meant to alter them, compare before and after.
- Do not widen a tolerance to make a test pass.
- A setting belongs in the shot file or in the header of its program, not in the code. No code for one shot only.
- A faster version comes with numbers taken on an otherwise idle card, and names the card.
- Errors say what is wrong and, where it can be told, what to do about it. They are `Diagnostic`s (`core/src/diag.rs`) with a short code,
  because agents read them: do not rename a code without a reason.
- Comments say why, in plain English.

## Footage

Do not add film clips, photographs or pictures made from them, unless they are in the public domain or your own.
Write source, license and checksum into `footage.json` beside the shot instead, as the shots here do, so that others can fetch the clip themselves.

## License

Stoked is under the Apache License 2.0, see [LICENSE](LICENSE). What you contribute comes under the same license.
