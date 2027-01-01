# Stoked on NVIDIA cards: how it works, how to port a solver

## What is where
- `nvidia/` (crate `stoked-nvidia`, Linux only) offers the names and methods of `objc2`, `objc2-foundation`, `objc2-metal` that sim and render use.
  `sim/src/lib.rs` and `render/src/lib.rs` take it in with `extern crate stoked_nvidia as objc2;` and so on (Cargo refuses one dependency name with two sources).
- `lib.rs` the API; `cuda.rs` driver and NVRTC, opened at run time; `rewrite.rs` Metal text to CUDA C++; `metal.h` types and functions of the Metal language;
  `compile.rs` compiling, cache (`~/.cache/stoked-nvidia` or `STOKED_SHADERS`), error lines; `rays.rs`, `rays.h` OptiX.
- The `.metal` files stay the only source. Solver files should need no change besides `cfg` gates.

## How a program is compiled
NVRTC. `metal.h` has vector classes with swizzles as union members (only those the program uses are generated). `rewrite.rs` changes what a header cannot:
kernel signatures (a wrapper `mk_run_NAME` takes one argument block), samplers (become a number), `constant` at file level, `f` behind plain decimals, `threadgroup` locals.
Lines keep their numbers. Options: ftz, exact division and root, fmad on; off for a source that holds `contract(off)` (rigid.metal), as exact sums need it.
`STOKED_KEEP_SHADERS=DIR` writes the CUDA text there, to read what the compiler saw.
A program is compiled in up to 16 pieces side by side, each the whole text with some of the kernels; NVRTC allows that since 12.3 (its guide, "Thread Safety"). So kernels of one
program sit in different modules: a variable at file level that a kernel writes is not shared with the others. `STOKED_NV_PARTS=1` compiles in one piece, to compare;
`STOKED_TELL_COMPILE=1` prints how long each piece took, and OptiX.
Ray programs come in two forms (forms.rs). OptiX lays every function that searches into each of the nine places of `trace` that ask: a minute or more to build. With the search as one function,
`__optix_enabled__mk_follow` in rays.h, it is seconds, and drawing is slower. A run begins with the called form, a thread beside it builds the laid-in one, and the change comes between two frames.
- Frames overlap (`stoked shoot` draws four at once), so nobody may count on a pause: once a change is due, new frames wait until those under way are done.
- Both must give the same bits, or a picture would tell when the change came: so ray programs are compiled with `-fmad=false`. Fused, the compiler joins multiply and add in other places in each form.
- Such a function must return by value: through a pointer shopfire's smoke came out too bright, cause unknown. Compare shopfire after any change there.
- `optixProgramGroupGetStackSize` does not count its stack. It goes to `optixPipelineSetStackSize` as direct stack (`CALLED`), or a run may end with CUDA error 700.
- OptiX cannot be told to stop. A process that ends while it builds must leave with `_exit`: taking OptiX apart under its own thread gave a segmentation fault every time. It keeps nothing of a build that was
  dropped (after eight dropped ones the next still took 78 s).
- `STOKED_NV_RAYS=called`, `laid` or `after:N` settles the form, for tests and timing. A file `laid-*` in the store says that a form was built for this card and driver; the form itself is in OptiX's store.

## Meaning of things
- Shared buffers are managed memory (processor and card see the same address), pooled when freed. Private ones are card memory. All new buffers and textures are zeroed when made, as Metal does it: the driver and the pool leave old numbers in them (test `new_memory_is_empty`).
- Work is recorded and given to the card at `commit`. A SIMD group is a warp of 32. Threads past the grid's edge do nothing; `simd_*` leave them out.
- Indirect dispatch: CUDA has none, so `run` waits and reads the size buffer, once per command, until a kernel that may write there runs.
  `const` marks in a kernel's signature therefore count: never cast them away. `STOKED_EACH=1` waits after each kernel, so that a fault names it.
- Rays: a kernel with an `instance_acceleration_structure` is left out of the CUDA module and compiled as an OptiX ray generation program (`rewrite(.., true)`).

## Porting a solver
1. `cargo test --release -p stoked-sim NAME`, on a machine with a card. Compile errors name file and line of the Metal source.
   `cargo run --release -p stoked-nvidia --example check -- FILE.metal ...` only compiles files, put one behind the other, and names their kernels; `--rays` first for a ray program.
2. What is missing in `metal.h`: add it there as a plain overload (no template, or swizzles will not convert).
3. Wrong numbers: compare the first step with the processor's reference, before chaos grows. Never touch a tolerance.

## Traps met
- Do not "correct" this: writes to 16-bit float textures round toward zero (metal.h, `mk_half`), `half(x)` rounds to nearest. The Metal language
  leaves texture writes to the hardware; that Apple's cards round toward zero is inferred, not measured. Evidence, frame 40 of `fieldblast` at 50%
  against the same frame from a Mac: to nearest SSIM 0.9970, cloud a pixel higher, thin smoke denser; toward zero 0.9992, equal means, no shift.
- CUDA stops at reads past the end of an array that Metal lets pass, also when the value is multiplied by 0 (water at its outermost faces). Run the ignored speed tests too.
- Compound operators must take `const V &`, or NVRTC 12.8 writes broken code ("Call parameter type does not match function signature").
- Metal's words `constant` and `device` are macros here and reach into CUDA's own `__constant__` and `__device__`; metal.h redefines both.
- SIMD-group operations count the threads still at work, as in Metal; those that returned have signed out in the wrapper. Such an operation must stand where every
  thread that has not returned comes by: inside an `if` that only some enter, the card would wait for ever.
- Division and root are exact for all. The fast ones changed what a wall lets through (10.9 instead of 13.8 m/s).
- To compare two builds or machines use `rigs/examples/bits.rs` (raw state of every solver, frame by frame) before looking at pictures.
- A picture that looks the same is not enough: look whether the difference is one-sided (an error) or goes both ways (rounding, chaos). Metal and NVIDIA each repeat bit for bit.
- The instruments of `stoked probe` run changed variants of each program. `STOKED_PROBE_SOURCES=FOLDER` with any instrument on writes the programs there, and
  `cargo run --release -p stoked-nvidia --example variants -- FOLDER` tells whether their variants compile.

## The check on a Mac
Last done on 30 December 2026. On a Mac with Apple silicon, from the top folder:

    cargo check --release --workspace --all-targets && cargo test --release --workspace

The first half needs no graphics card and shows whether the gates are right; the second runs everything on Metal.
