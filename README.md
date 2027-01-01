# Stoked - VFX Engine for Agents

**Give your agent a VFX studio.** Ask for a rocket launch, a crashing wave or a falling tower. Stoked simulates it on your GPU and hands back the shot.

![A Saturn V climbing off the pad on a column of fire](docs/pictures/launch.jpg)

| ![A wave crashing over a rock ledge](docs/pictures/surge.jpg) | ![A steel tower collapsing into its own dust](docs/pictures/tower.jpg) |
| --- | --- |
| Water by Stoked, over Bureau of Land Management footage | Tower, dust and debris by Stoked, over NASA footage |

- **Fast.** Bring down a building of 6,220 pieces in 27 seconds on one NVIDIA L40S. Change your mind and go again. ([timings](docs/speed.md))
- **Agent first.** No node graphs, no sliders. Shots are text, and every run tells your agent what went wrong and where to fix it.
- **Metal and CUDA.** Runs on Apple silicon and NVIDIA GPUs.
- **Free and open source.** No license fees, no seats, no watermarks. Apache 2.0.

## REA-VFX: show it a video, get the effect back

> Rebuild the effect in tower.mp4.

![Real footage of a tower demolition on the left, the version rebuilt with Stoked on the right](docs/pictures/rea-vfx.jpg)

*Left: NASA footage. Right: rebuilt with Stoked.*

REA-VFX is a skill that teaches your agent to reverse engineer an effect from footage:

1. **Watch.** It works out what happens, in what order, and what sets it off.
2. **Rebuild.** It matches the camera, builds the set in Blender, and simulates the causes.
3. **Compare.** It puts its version beside the film, measures what's off, fixes the biggest problem and goes again.

You get a Blender scene and a shot file. Double the blast, change the wind, run it again. [Read the skill](skills/rea-vfx/SKILL.md).

## Blow it up, burn it down, flood it

![Rocket launch, grinder sparks, a wall blown out, a burst tank, a warehouse fire, poured sand](docs/pictures/effects.jpg)

- **Destruction:** walls, buildings and steel towers that crack, break and collapse
- **Fire, smoke and dust:** explosions, rocket launches, burning buildings
- **Water:** waves, floods, foam, spray and the debris they carry
- **Sand, soil and snow:** pours, landslides, footprints
- **Cloth and sparks:** flags in the wind, grinders and saws

It all works together. The blast breaks the wall, the wall sheds dust, the water carries off the pieces.

## Direct it in plain words

> Make the second blast larger and later.

Your agent changes one line. The wall, the rubble and the dust all follow.

Bring your Blender scene, and take EXR layers, OpenVDB, Alembic or a `.blend` file into your comp.

## Get started

On a Mac with Apple silicon, or Linux with an NVIDIA card ([requirements](docs/install.md)):

    git clone https://github.com/pixa-hq/stoked && cd stoked
    cargo build --profile final && export PATH=$PWD/target/final:$PATH
    stoked doctor

Then open your agent in this folder and ask:

> Blow out a warehouse wall and roll the dust toward the camera.

Or run it yourself:

    stoked new hall --from wall
    stoked shoot hall/hall.json --out out/hall

There are templates for `wall`, `blast`, `fire`, `water` and `tank`.

## Documentation

- [Your first shot](docs/start.md)
- [Manual](docs/README.md)
- [REA-VFX: rebuild an effect from footage](skills/rea-vfx/SKILL.md)
- [Finals and compositing](docs/finals.md)
- [Limits and roadmap](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md)

Version 0.1. [Apache 2.0](LICENSE); some footage has [its own terms](NOTICE).
