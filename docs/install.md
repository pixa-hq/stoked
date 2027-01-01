# Install

You need:

- Rust 1.88 or newer
- [Blender 5.3](https://www.blender.org/download/)
- `ffmpeg`
- Linux with an NVIDIA card, or a Mac with Apple silicon

Then:

    git clone https://github.com/pixa-hq/stoked && cd stoked
    cargo build --profile final && export PATH=$PWD/target/final:$PATH
    stoked doctor

`doctor` lists anything missing and how to fix it. The first time, it also spends a minute or two building the ray tracer for your card.

## NVIDIA setup

Developed on Ubuntu 22.04 and 24.04 with L40S cards. Other cards are untested.

1. **Driver** 580 or newer. Previews also work with 570.
2. **CUDA toolkit 12.8** in `/usr/local/cuda`, or set `CUDA_HOME`. With 13.0, cloth simulations don't repeat exactly.
3. **OptiX 9.0 headers:** `git clone --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev ~/optix-dev`, or set `OPTIX_HOME`.
4. **Blender** unpacked in your home folder, on your `PATH`, or named in `STOKED_BLENDER`. Use the official download; distribution packages lack the Python that Stoked needs.

## macOS

Tested on an M5 Max on 31 December 2026: simulation, previews and Blender finals. Blender is looked for in `/Applications`. Windows is not supported.
