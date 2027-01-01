# Finals

`stoked shoot shot.json --final --percent 100 --out DIR` simulates, builds `DIR/final.blend` and renders it in Blender (Cycles). Previews are for the loop; a final is for the last look and for hand-off.

| Option | |
|---|---|
| `--frames 40,90-120` | single frames and ranges; all of them if left out |
| `--samples 64` | paths per pixel. In the thick cloud of frameblast 32, 64 and 128 flicker alike once noise is removed; the time grows with the number |
| `--at-most 6` | draw so many new frames, then stop. The answer's `blender.left` says how many remain |
| `--layers` | every layer apart, for compositing |
| `--calm` | with `--layers`: takes the shimmer out of slow smoke, see [Shimmer](#shimmer) |
| `--prepare` | simulate and write the folder, draw nothing |

**Going on after a stop.** Run the same command again. If it was stopped while drawing, nothing is simulated again. If it was stopped while simulating, the simulation runs once more from its first frame, but smoke files that are whole are not written again. All this holds as long as the tool, the set, the shot and the programs it names are the same; the look only develops pictures and may change. Finished frames are not drawn again. Every file is written under another name first, so a file that is there is whole. If Blender falls over it is started again for what is left, and given up on after two tries without a new frame. If it was stopped, or finds no card, it is not started again. When `stoked` ends, however it ends, its Blender ends too. To share the GPU, take turns:

    while told=$(stoked shoot shot.json --final --at-most 6 --out DIR) && ! grep -q '"left": 0' <<< "$told"; do :; done

**Time, disk and memory.** For large smoke, writing takes longer than simulating: 5 to 20 s of one processor core and 50 to 100 MB for each frame of 100 million cells, six files at a time. All smoke files of the frames asked for are on the disk before the first is drawn.
If they do not fit, ask for a part of the frames (`--frames 1-40`), delete `final.cache/*.vdb` when it is drawn, and ask for the next part with the same `--out`; at the end the command with all frames makes the clip. Each part simulates from the beginning.
`gpu_mb` in the answer says what the simulation held on the card (NVIDIA only); it is held while Blender draws, whose own need comes on top.

**What a final shows that a preview does not:** the Emission of a material, which a preview warns of. Everything else is meant to look the same. Smoke and glow are left out of the files where even the longest way through the box would add less than 0.0001 to the light; a wide faint veil stays.

**Sparks have no Blender final.** Shots in the format of `stoked run` (`shots/grinder`) are finished by our own renderer:
`stoked run shot.json --as t`, then `stoked review t --quality review` (1920x1080) or `--quality final` (3840x2160). For work in other programs, `stoked export t` writes USD points and streaks.

## Drawing somewhere else

`DIR` needs nothing but Blender 5.3.1: footage, smoke and pieces are in `final.blend` and `final.cache`, by relative paths. There:

    blender -b DIR/final.blend --python-exit-code 1 --python DIR/final.cache/draw.py -- 40-90,120

Frames whose EXR is there are left alone. Turning the light in the EXR files into pictures (exposure, curve, film) is the one step that needs `stoked`: the same command as at first, without `--prepare`.

`draw.py` takes Metal, then OptiX, then CUDA, and says which (`STOKED {"device": ...}`). **If no card draws, it stops with `NO_GPU` and draws nothing.** It tries each card with a plain picture first, because Blender does not complain when a driver is too old: it lists the card and draws on the processor, ten to thirty times slower. The processor is used only when asked for: `STOKED_CPU=1`, or `"device": "CPU"` in `final.cache/draw.json`.

**NVIDIA.** Blender 5.3 needs driver 580 or newer. Where the driver has to stay older, NVIDIA's compatibility library does for CUDA on data-center cards, not for OptiX. Nothing is installed:

    # cuda-compat-13-0 from developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64; compare its SHA-256 with the one in Packages.gz
    dpkg-deb -x cuda-compat-13-0_580*.deb ~/cuda-compat
    LD_LIBRARY_PATH=$(ls -d ~/cuda-compat/usr/local/cuda-*/compat) blender -b ...

## How the picture is put together

The effect is rendered alone, over nothing. Footage leaves a hole where the camera sees it, but still lights dust and pieces. Then

    picture = front over (dust + pieces + glow + sky + plate * shadow * (1 - alpha))

- The film never goes through the denoiser: where there is no effect, the pixel is the plate's.
- Footage dressed with `F.on(obj, shaded=True)` takes the shadows of dust and pieces, and light they throw back. Plain footage takes none.
- Dust, pieces and glow are freed of noise one by one, and the picture is their sum. Lines of steel do not smear into the dust behind them.

## Shimmer

Each frame is freed of noise by itself, and what the denoiser leaves differs from frame to frame. In smoke that hardly moves, or in slow motion, the eye sees it: the cloud seems to simmer. A still never shows it; `stoked compare` measures it. More samples help little for their price.

`--final --layers --calm` replaces what the effect adds and hides in each pixel by the mean over up to four frames before and after, as far as the surroundings of the pixel look the same there. What moves has changed, and stays nearly as it was drawn. Film is not averaged, so its grain stays.
Against the same frames with 1024 samples, a slow cloud came 6 to 16% closer and lost 5% of its finest contrast; a blast stayed as far off as before, in its fastest parts 1 to 6% farther.
It works on frames that lie in a row, takes a second or two for each, and changes only the pictures and the clip: the EXR files keep what was drawn. So it can be added to a finished final, or taken away, without drawing again. Leave it off for blasts and other fast things: there it has nothing to do.

## Layers

With `--layers`, `0106.exr` holds, in scene-linear Rec.709, half floats:

| Layer | |
|---|---|
| `Picture` | the finished light, before exposure, curve and film |
| `Effect`, `Alpha` | what we add, premultiplied, and how much it hides |
| `Dust`, `Pieces`, `Glow` | add up to `Effect` |
| `Shadow` | multiply the plate with it. Only if some footage is dressed `shaded` |
| `Plate`, `Front`, `FrontAlpha` | the footage, and what of it stands before everything |
| `Sky` | the world, where no footage covers it |
| `Light_sky`, `Light_lamps`, `Light_fire`, `Light_plate` | the same effect again, apart by where the light comes from. They add up to `Effect + Sky` within a few percent: each is denoised by itself |

`0106.data.exr` (32 bit, no smoke, no motion blur): `Depth`, `Vector`, `Position`, `Normal`, Cryptomatte by object and material. Surfaces that get new points every frame, such as water, have no motion vectors.

`final.abc` (Alembic): pieces, surfaces, points and the camera, when the frames asked for are in a row. `final.cache/*.vdb` (OpenVDB): smoke as `density`, `color` and `glow`, one file per frame.

`cli/src/finals.rs` holds the test: layers add up, the plate comes through untouched, a stopped run goes on.
