//! Metal backend for `gas`. Same discretization, single precision. Pressure uses
//! conjugate gradients preconditioned by a symmetric multigrid V-cycle, warm
//! started, with every scalar kept on the GPU.
use crate::gas::{AXES, Gas, Grid, Params, Solve, Source, Walls, not_a_number};
use crate::program::{Asked, Moment, Pipeline, Program};
use half::f16;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use rayon::prelude::*;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ptr::NonNull,
};
use stoked_core::Diagnostic;

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

/// One grid of the pressure solve. All of them lie in the same three buffers, each from number `at` on; the finest from
/// 0.
struct Level {
    n: [usize; 3],
    links: Buffer,
    x: Buffer,
    b: Buffer,
    at: usize,
}
/// Levels of no more cells of one color than this are solved by one group of threads in one launch.
const SMALL: usize = 2048;

pub struct GpuGas {
    pub grid: Grid,
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    /// u, v, w, soot, heat, flame; the second set is scratch for advection.
    pub(crate) now: Vec<Buffer>,
    next: Vec<Buffer>,
    once: Vec<Buffer>,
    open: i32,
    /// Coarse cells the program put something in, one byte each.
    pub(crate) made: Buffer,
    /// What the processor looks at after each step, all in one place: from 0 the two `faults`, at PEAK the fastest
    /// speed, from SCALARS on the numbers of the pressure solve.
    pub(crate) faults: Buffer,
    /// What `max_speed` says.
    fastest: Cell<f64>,
    /// Face openings from the walls alone; those in use also count the pieces, unless `leaky`.
    walled: Buffer,
    /// 6-bit open-face mask per Level-0 cell (1 B/cell) used whenever `narrow` is inactive.
    open0: Buffer,
    pub(crate) leaky: bool,
    pub(crate) solid: Buffer,
    closed: Buffer,
    wall: Vec<Buffer>,
    source: Buffer,
    s: Buffer,
    q: Buffer,
    r: Buffer,
    d: Buffer,
    ad: Buffer,
    dots: Buffer,
    sums: [Buffer; 3],
    /// Between two steps `inform` leaves the dye in it for `mark`.
    pub(crate) omega: Buffer,
    levels: Vec<Level>,
    /// See `SMALL`.
    small: usize,
    /// GPU seconds of the last step.
    pub seconds: Cell<f64>,
    /// When set, every kernel runs alone and its GPU seconds are added up here.
    pub profile: RefCell<Option<HashMap<String, (f64, u32)>>>,
    /// Pressure one step back, and the lengths of the last two steps.
    old: Buffer,
    past: [f64; 2],
    pub trend: f64,
    pub sweeps: usize,
    /// When set, a program replaces the built-in burning, lift and turbulence.
    pub(crate) asked: Option<std::sync::Arc<Asked>>,
    pub(crate) program: Option<(Pipeline, Pipeline, Moment, [Retained<ProtocolObject<dyn MTLTexture>>; 4])>,
    /// Iterations to submit before checking: what the last step needed.
    guess: usize,
}

/// Counters that kernels raise: cells of the coarse fields and of the fine ones that are no number. Nothing writes to
/// them while all is well.
pub(crate) fn sound(faults: &Buffer) -> Result<(), Diagnostic> {
    // SAFETY: two numbers that only ever grow; one that comes a moment late is seen at the next look.
    no_faults(unsafe { copied::<[u32; 2]>(faults, 1) }[0])
}
fn no_faults(k: [u32; 2]) -> Result<(), Diagnostic> {
    match k {
        [0, 0] => Ok(()),
        [0, _] => Err(not_a_number("the fine smoke")),
        _ => Err(not_a_number("the gas")),
    }
}

/// The first `n` things in a buffer. On an NVIDIA card a mere look would bring the memory over and send it back, and
/// that takes longer than many a kernel. # Safety
/// The buffer holds that many of them, and no command that writes them is running.
pub(crate) unsafe fn copied<T: Copy>(b: &Buffer, n: usize) -> Vec<T> {
    #[cfg(target_os = "linux")]
    return b.copied(n);
    #[cfg(not(target_os = "linux"))]
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<T>(), n) }.to_vec()
}
const PEAK: usize = 2;
const SCALARS: usize = 8;

fn bytes<T>(x: &T) -> (NonNull<std::ffi::c_void>, usize) {
    (NonNull::from(x).cast(), size_of::<T>())
}

const NAMES: [&str; 46] = [
    "rough",
    "advect_first_3",
    "advect_second_3",
    "carry_second_burn",
    "swirl_lift_walls",
    "advect_strict",
    "advect_loose",
    "slip",
    "billow",
    "narrow",
    "widen",
    "guess",
    "stir",
    "carry_first",
    "carry_second",
    "relax_zero",
    "advect_first",
    "advect_second",
    "burn",
    "lift",
    "curl",
    "swirl",
    "set_walls",
    "residual_start",
    "residual_start_fast",
    "subtract",
    "subtract_fast",
    "clear",
    "prepare_mg",
    "prepare_mg_fast",
    "relax",
    "relax_fast",
    "restrict_residual",
    "restrict_fast",
    "prolong",
    "prolong_fast",
    "apply",
    "apply_fast",
    "product_first",
    "products",
    "small_tiers",
    "advance",
    "direction",
    "reduce",
    "reduce_last",
    "still",
];

// SAFETY: Metal objects may be used from any thread, and a `GpuGas` is only ever used by one at a time.
unsafe impl Send for GpuGas {}

impl GpuGas {
    pub fn new(grid: Grid, walls: &Walls) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(grid, walls))
    }

    fn build(grid: Grid, walls: &Walls) -> Result<Self, Diagnostic> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(include_str!("gas.metal")), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let mut kernels = HashMap::new();
        for name in NAMES {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            kernels.insert(
                name,
                device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| fail(name, e.localizedDescription()))?,
            );
        }
        let size = |n: [usize; 3]| n.iter().map(|x| x + 2).product::<usize>();
        let halves = |n: [usize; 3]| 2 * (n[0].div_ceil(2) + 2) * (n[1] + 2) * (n[2] + 2);
        let (total, pair) = (size(grid.n), halves(grid.n));
        let zero = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let private = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let fields = || (0..6).map(|_| zero(total * 4)).collect::<Result<Vec<_>, _>>();
        let private_fields = || (0..6).map(|_| private(total * 4)).collect::<Result<Vec<_>, _>>();
        let mut sizes = vec![grid.n];
        while let Some(n) = sizes.last().filter(|n| !n.iter().any(|x| x % 2 == 1 || *x <= 4)).copied() {
            sizes.push(n.map(|x| x / 2));
        }
        let all_elems = sizes.iter().map(|n| halves(*n)).sum::<usize>();
        let (links, x, b) = (zero(all_elems * 4)?, private(all_elems * 2)?, private(all_elems * 2)?);
        let levels: Vec<Level> = sizes
            .iter()
            .scan(0, |next, n| {
                let at = *next;
                *next += halves(*n);
                Some(Level { n: *n, links: links.clone(), x: x.clone(), b: b.clone(), at })
            })
            .collect();
        let mut gas = Self {
            grid,
            now: fields()?,
            next: fields()?,
            once: private_fields()?,
            open: 0,
            made: private(grid.cells())?,
            fastest: Cell::default(),
            faults: zero(64)?,
            walled: zero(pair * 4)?,
            open0: zero(pair)?,
            leaky: false,
            solid: zero(total)?,
            closed: zero(total)?,
            wall: AXES.iter().map(|_| zero(total * 4)).collect::<Result<_, _>>()?,
            source: zero(grid.cells() * 16)?,
            s: private(total * 4)?,
            q: zero(pair * 4)?,
            r: private(pair * 4)?,
            d: private(pair * 4)?,
            ad: private(pair * 4)?,
            dots: private(total * 4)?,
            sums: [private((total / 256 + 64) * 4)?, private((total / 65536 + 64) * 4)?, private(256)?],
            omega: private(total * 16)?,
            old: private(pair * 4)?,
            past: [0.0; 2],
            trend: 0.5,
            sweeps: 2,
            levels,
            small: SMALL,
            kernels,
            device,
            queue,
            seconds: Cell::default(),
            profile: RefCell::default(),
            program: None,
            asked: None,
            guess: 4,
        };
        gas.set_walls(walls);
        Ok(gas)
    }

    pub fn device_limits(&self) -> String {
        let p = &self.kernels["relax"];
        format!(
            "{}: threadgroup memory {} B, simd width {}, max threads {}, max buffer {:.1} GiB, 32-bit filtering {}",
            self.device.name(),
            self.device.maxThreadgroupMemoryLength(),
            p.threadExecutionWidth(),
            p.maxTotalThreadsPerThreadgroup(),
            self.device.maxBufferLength() as f64 / (1u64 << 30) as f64,
            self.device.supports32BitFloatFiltering()
        )
    }

    /// SAFETY of all CPU access: no command buffer is in flight outside `step`, which waits.
    #[allow(clippy::mut_from_ref)]
    fn view<T>(b: &Buffer) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast(), b.length() / size_of::<T>()) }
    }
    fn at(n: [usize; 3], c: [usize; 3]) -> usize {
        ((c[2] + 1) * (n[1] + 2) + c[1] + 1) * (n[0] + 2) + c[0] + 1
    }

    /// Index in the pressure arrays, which hold the two checkerboard colors apart.
    fn spot(n: [usize; 3], c: [usize; 3]) -> usize {
        let row = n[0].div_ceil(2) + 2;
        let slab = row * (n[1] + 2);
        (c[0] + c[1] + c[2]) % 2 * slab * (n[2] + 2) + (c[2] + 1) * slab + (c[1] + 1) * row + c[0] / 2 + 1
    }
    fn half(n: [usize; 3]) -> [usize; 3] {
        [n[0].div_ceil(2), n[1], n[2]]
    }
    fn both(n: [usize; 3]) -> [usize; 3] {
        [n[0].div_ceil(2), n[1], 2 * n[2]]
    }
    /// How strong the wind's finest waves are against those twice as long, as energy. Below 1 in a wind that is solved:
    /// eddies weaken with their size. Above it is noise of the grid.
    pub fn roughness(&self) -> Result<f64, Diagnostic> {
        autoreleasepool(|_| {
            let n = self.grid.n;
            #[repr(C)]
            struct Dims {
                n: [i32; 4],
                h: f32,
                open: i32,
                pad: [f32; 2],
            }
            let dims = Dims {
                n: [n[0] as i32, n[1] as i32, n[2] as i32, 0],
                h: self.grid.h as f32,
                open: self.open,
                pad: [0.0; 2],
            };
            // `sum` counts for the pressure's arrays, which are half as wide and twice as deep: what this leaves out
            // must be 0. And 0 again behind it: at the rim of the grid the pressure's own sums leave places out, too.
            let clear = |enc: &Encoder| self.run(enc, "clear", [self.dots.length() / 4, 1, 1], &[], &[&self.dots]);
            self.encode(|enc| {
                for (wide, slot) in [(1i32, 6), (2, 7)] {
                    clear(enc);
                    self.run(
                        enc,
                        "rough",
                        n,
                        &[bytes(&dims), bytes(&wide)],
                        &[&self.now[0], &self.now[1], &self.now[2], &self.dots],
                    );
                    self.sum(enc, &[slot]);
                    clear(enc);
                }
            })?;
            let (k, _) = self.told();
            Ok(if k[7] > 0.0 { k[6] as f64 / k[7] as f64 } else { 0.0 })
        })
    }
    /// Fastest face speed, m/s.
    /// Fails once the solver's own fields hold something that is no number, even where a program or a `max` has since
    /// hidden it.
    pub(crate) fn sound(&self) -> Result<(), Diagnostic> {
        sound(&self.faults)
    }
    pub fn max_speed(&self) -> f64 {
        self.fastest.get()
    }
    /// The scalars of the pressure solve and the two `faults`; takes note of the fastest speed as well. No command may
    /// be in flight.
    fn told(&self) -> ([f32; 8], [u32; 2]) {
        // SAFETY: sixteen numbers, and the card is done.
        let all: Vec<f32> = unsafe { copied(&self.faults, 16) };
        self.fastest.set(all[PEAK] as f64);
        (std::array::from_fn(|i| all[SCALARS + i]), [all[0].to_bits(), all[1].to_bits()])
    }

    fn copy(&self, flat: &[f64], size: [usize; 3], to: &Buffer) {
        let out = Self::view::<f32>(to);
        for (i, v) in flat.iter().enumerate() {
            out[Self::at(self.grid.n, [i % size[0], i / size[0] % size[1], i / (size[0] * size[1])])] = *v as f32;
        }
    }

    pub fn set_walls(&mut self, walls: &Walls) {
        self.open = walls.open.iter().enumerate().map(|(i, o)| (*o as i32) << i).sum();
        let n = self.grid.n;
        let (solid, closed) = (Self::view::<u8>(&self.solid), Self::view::<u8>(&self.closed));
        for i in 0..self.grid.cells() {
            solid[Self::at(n, self.grid.cell(i))] = walls.solid[i] as u8;
        }
        let links = &mut Self::view::<u32>(&self.levels[0].links)[..self.walled.length() / 4];
        links.fill(0);
        closed.fill(0);
        for a in AXES {
            let size = self.grid.face_n(a);
            self.copy(&walls.wall_u[a], size, &self.wall[a]);
            for i in 0..size.iter().product() {
                let c = [i % size[0], i / size[0] % size[1], i / (size[0] * size[1])];
                let mut below = c;
                let low = if c[a] > 0 {
                    below[a] -= 1;
                    !walls.solid[self.grid.at(below)]
                } else {
                    walls.open[2 * a]
                };
                let high = if c[a] < n[a] { !walls.solid[self.grid.at(c)] } else { walls.open[2 * a + 1] };
                if !(low && high) {
                    closed[Self::at(n, c)] |= 1 << a;
                    continue;
                }
                if c[a] > 0 {
                    links[Self::spot(n, below)] |= 16 << (5 * (2 * a + 1));
                }
                if c[a] < n[a] {
                    links[Self::spot(n, c)] |= 16 << (5 * 2 * a);
                }
            }
        }
        Self::view::<u32>(&self.walled).copy_from_slice(links);
        let open0 = Self::view::<u8>(&self.open0);
        for (dst, &k) in open0.iter_mut().zip(links.iter()) {
            let mut m = 0u8;
            for f in 0..6 {
                if ((k >> (5 * f)) & 31) == 16 {
                    m |= 1 << f;
                }
            }
            *dst = m;
        }
        // A coarse face is as open as the average of the four fine faces it covers.
        for l in 1..self.levels.len() {
            let (fine, coarse) = (&self.levels[l - 1], &self.levels[l]);
            let (from, to) = Self::view::<u32>(&fine.links)[fine.at..].split_at_mut(coarse.at - fine.at);
            let m = coarse.n;
            for z in 0..m[2] {
                for y in 0..m[1] {
                    for x in 0..m[0] {
                        let mut k = 0;
                        for a in AXES {
                            for side in 0..2 {
                                let sum: u32 = (0..4)
                                    .map(|e| {
                                        let mut c = [2 * x, 2 * y, 2 * z];
                                        c[a] += side;
                                        c[(a + 1) % 3] += e & 1;
                                        c[(a + 2) % 3] += e >> 1;
                                        from[Self::spot(fine.n, c)] >> (5 * (2 * a + side)) & 31
                                    })
                                    .sum();
                                k |= (sum / 4) << (5 * (2 * a + side));
                            }
                        }
                        to[Self::spot(m, [x, y, z])] = k;
                    }
                }
            }
        }
    }

    /// Whether the answers of the program are looked at from now on, if `Program::check` was called. That runs it
    /// twice.
    pub fn ask(&self, on: bool) {
        if let Some(a) = &self.asked {
            a.on.store(on, std::sync::atomic::Ordering::Relaxed);
        }
    }
    /// How many answers were no number since the last call, by `ASKED`. No GPU work may be in flight.
    pub fn answers(&self) -> [u32; 5] {
        self.asked.as_ref().map_or([0; 5], |a| a.take())
    }
    pub fn set_program(&mut self, p: &Program) {
        self.asked = p.asked.clone();
        self.program = Some((
            p.react.clone(),
            p.push.clone(),
            Moment::default(),
            [p.random.clone(), p.matter.filled.clone(), p.matter.harm.clone(), p.marks.clone()],
        ));
    }
    /// Time, step and values for the next `step`.
    pub fn set_moment(&mut self, m: &Moment) {
        if let Some(p) = &mut self.program {
            p.2 = m.clone();
        }
    }
    /// Still, empty air. No GPU work may be in flight.
    pub fn reset(&mut self) {
        for b in self.now.iter().chain(&self.next).chain([&self.q, &self.source]) {
            Self::view::<f32>(b).fill(0.0);
        }
        let _ = self.encode(|enc| {
            for b in [&self.old, &self.d] {
                self.dispatch(enc, "clear", [b.length() / 4, 1, 1], &[], &[b]);
            }
        });
        (self.past, self.guess) = ([0.0; 2], 4);
    }
    pub fn load(&mut self, gas: &Gas) {
        for a in AXES {
            self.copy(&gas.u[a], self.grid.face_n(a), &self.now[a]);
        }
        for (f, b) in [&gas.soot, &gas.heat, &gas.flame].into_iter().zip(&self.now[3..]) {
            self.copy(f, self.grid.n, b);
        }
    }
    pub fn read(&self) -> Gas {
        let get = |b: &Buffer, size: [usize; 3]| -> Vec<f64> {
            let v = Self::view::<f32>(b);
            (0..size.iter().product())
                .map(|i| v[Self::at(self.grid.n, [i % size[0], i / size[0] % size[1], i / (size[0] * size[1])])] as f64)
                .collect()
        };
        let n = self.grid.n;
        Gas {
            grid: self.grid,
            u: AXES.map(|a| get(&self.now[a], self.grid.face_n(a))),
            soot: get(&self.now[3], n),
            heat: get(&self.now[4], n),
            flame: get(&self.now[5], n),
        }
    }
    /// Smoke density and flame per cell, x fastest: all a picture needs.
    pub fn picture(&self) -> Vec<[f16; 2]> {
        let n = self.grid.n;
        let (soot, flame) = (&*Self::view::<f32>(&self.now[3]), &*Self::view::<f32>(&self.now[5]));
        let mut out = vec![[f16::ZERO; 2]; self.grid.cells()];
        out.par_chunks_exact_mut(n[0]).enumerate().for_each(|(k, row)| {
            let start = Self::at(n, [0, k % n[1], k / n[1]]);
            for (i, v) in row.iter_mut().enumerate() {
                *v = [f16::from_f32(soot[start + i]), f16::from_f32(flame[start + i])];
            }
        });
        out
    }
    pub fn set_source(&mut self, src: &Source) {
        let out = Self::view::<[f32; 4]>(&self.source);
        out.par_iter_mut().enumerate().for_each(|(i, out)| {
            *out = [src.soot[i] as f32, src.heat[i] as f32, src.flame[i] as f32, src.expansion[i] as f32]
        });
    }

    /// Run `work` in the shared encoder, or by itself when profiling.
    fn timed(&self, enc: &Encoder, name: &str, work: impl FnOnce(&Encoder)) {
        if self.profile.borrow().is_none() {
            return work(enc);
        }
        let t = self.encode(work).expect("profiled kernel");
        let mut p = self.profile.borrow_mut();
        let e = p.as_mut().unwrap().entry(name.into()).or_default();
        e.0 += t;
        e.1 += 1;
    }
    fn run(
        &self,
        enc: &Encoder,
        name: &str,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[&Buffer],
    ) {
        let size = if n[0] >= 64 { "" } else { " (coarse)" };
        self.timed(enc, &format!("{name}{size}"), |enc| self.dispatch(enc, name, n, values, buffers));
    }
    fn run_at(
        &self,
        enc: &Encoder,
        name: &str,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[(&Buffer, usize)],
    ) {
        self.timed(enc, &format!("{name}{}", if n[0] >= 64 { "" } else { " (coarse)" }), |enc| {
            self.launch_at(enc, &self.kernels[name], n, values, buffers)
        });
    }
    fn run_bytes(
        &self,
        enc: &Encoder,
        name: &str,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[(&Buffer, usize)],
    ) {
        self.timed(enc, &format!("{name}{}", if n[0] >= 64 { "" } else { " (coarse)" }), |enc| {
            self.launch_bytes(enc, &self.kernels[name], n, values, buffers)
        });
    }
    fn dispatch(
        &self,
        enc: &Encoder,
        name: &str,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[&Buffer],
    ) {
        self.launch(enc, &self.kernels[name], n, values, buffers);
    }
    fn launch(
        &self,
        enc: &Encoder,
        kernel: &Pipeline,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[&Buffer],
    ) {
        self.launch_bytes(enc, kernel, n, values, &buffers.iter().map(|b| (*b, 0)).collect::<Vec<_>>());
    }
    /// Each buffer from one of its 4-byte numbers on.
    fn launch_at(
        &self,
        enc: &Encoder,
        kernel: &Pipeline,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[(&Buffer, usize)],
    ) {
        let bytes_bufs: Vec<(&Buffer, usize)> = buffers.iter().map(|&(b, at)| (b, at * 4)).collect();
        self.launch_bytes(enc, kernel, n, values, &bytes_bufs);
    }
    /// Each buffer from an explicit byte offset on.
    fn launch_bytes(
        &self,
        enc: &Encoder,
        kernel: &Pipeline,
        n: [usize; 3],
        values: &[(NonNull<std::ffi::c_void>, usize)],
        buffers: &[(&Buffer, usize)],
    ) {
        enc.setComputePipelineState(kernel);
        unsafe {
            for (i, (p, len)) in values.iter().enumerate() {
                enc.setBytes_length_atIndex(*p, *len, i);
            }
            for (i, (b, byte_off)) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), *byte_off, values.len() + i);
            }
        }
        let t = |x: usize, m: usize| x.clamp(1, m);
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: n[0], height: n[1], depth: n[2] },
            MTLSize { width: t(n[0], 32), height: t(n[1], 4), depth: t(n[2], 2) },
        );
    }

    /// Sum `dots` into scalar `slots[0]`, and with a second slot what lies behind it (`SUM_TOO`) into that.
    fn sum(&self, enc: &Encoder, slots: &[usize]) {
        self.timed(enc, "sum", |enc| self.sum_inner(enc, slots));
    }
    fn sum_inner(&self, enc: &Encoder, slots: &[usize]) {
        let n = Self::both(self.grid.n);
        let sums = slots.len();
        let mut count = n[0].div_ceil(32) * n[1].div_ceil(4) * n[2].div_ceil(2) * 8;
        let chain = [&self.dots, &self.sums[0], &self.sums[1], &self.sums[2]];
        let mut i = 0;
        let go = |kernel: &str, values: [u32; 4], buffers: [&Buffer; 2], groups: usize| {
            enc.setComputePipelineState(&self.kernels[kernel]);
            // SAFETY: the values outlive the call, and the bindings are those of the two kernels.
            unsafe {
                for (b, at) in buffers.iter().zip([0, 1]) {
                    enc.setBuffer_offset_atIndex(Some(b), 0, at);
                }
                enc.setBuffer_offset_atIndex(Some(&self.faults), SCALARS * 4, 3);
                enc.setBytes_length_atIndex(NonNull::from(&values).cast(), 16, 2);
                enc.setThreadgroupMemoryLength_atIndex(256 * 4, 0);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: groups, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        };
        loop {
            let (groups, size) =
                (count.div_ceil(256), [count as u32, sums as u32, slots[0] as u32, slots[sums - 1] as u32]);
            if groups <= 8 {
                return go("reduce_last", size, [chain[i], chain[i + 1]], 1);
            }
            go("reduce", size, [chain[i], chain[i + 1]], groups);
            count = groups;
            i += 1;
        }
    }

    /// Symmetric V-cycle: `self.r` (fp32) in, `levels[0].x` (scaled fp16) out.
    fn precondition(&self, enc: &Encoder, narrowed: bool) {
        let depth = self.levels.len();
        // The smallest level is swept until it is solved.
        const ROUNDS: i32 = 22;
        let small =
            self.levels.iter().position(|l| Self::half(l.n).iter().product::<usize>() <= self.small).unwrap_or(depth);
        let dims = |l: usize| {
            let n = self.levels[l].n.map(|x| x as i32);
            [n[0], n[1], n[2], 0]
        };
        let top = &self.levels[0];
        // Scale fp32 residual into fp16 mg_b[0] and fuse color-0 relax_zero into mg_x[0].
        if narrowed {
            self.run_bytes(
                enc,
                "prepare_mg",
                Self::both(top.n),
                &[bytes(&dims(0))],
                &[(&self.faults, SCALARS * 4), (&self.r, 0), (&top.links, 0), (&top.b, 0), (&top.x, 0)],
            );
        } else {
            self.run_bytes(
                enc,
                "prepare_mg_fast",
                Self::both(top.n),
                &[bytes(&dims(0))],
                &[(&self.faults, SCALARS * 4), (&self.r, 0), (&self.open0, 0), (&top.b, 0), (&top.x, 0)],
            );
        }
        // The colors take turns, 1 first.
        let relax = |l: usize, times: i32| {
            let v = &self.levels[l];
            for i in 0..times {
                if l == 0 && !narrowed {
                    self.run_bytes(
                        enc,
                        "relax_fast",
                        Self::half(v.n),
                        &[bytes(&dims(l)), bytes(&(1 - i % 2))],
                        &[(&v.x, 0), (&v.b, 0), (&self.open0, 0)],
                    );
                } else {
                    self.run_bytes(
                        enc,
                        "relax",
                        Self::half(v.n),
                        &[bytes(&dims(l)), bytes(&(1 - i % 2))],
                        &[(&v.x, v.at * 2), (&v.b, v.at * 2), (&v.links, v.at * 4)],
                    );
                }
            }
        };
        let sweeps = self.sweeps as i32;
        for l in 0..small.min(depth) {
            let v = &self.levels[l];
            if l > 0 {
                self.run_bytes(
                    enc,
                    "relax_zero",
                    Self::half(v.n),
                    &[bytes(&dims(l))],
                    &[(&v.x, v.at * 2), (&v.b, v.at * 2), (&v.links, v.at * 4)],
                );
            }
            if l + 1 == depth {
                relax(l, ROUNDS);
                break;
            }
            relax(l, 2 * sweeps - 1);
            let next = &self.levels[l + 1];
            if l == 0 && !narrowed {
                self.run_bytes(
                    enc,
                    "restrict_fast",
                    next.n,
                    &[bytes(&dims(l))],
                    &[(&v.x, 0), (&v.b, 0), (&self.open0, 0), (&next.b, next.at * 2)],
                );
            } else {
                self.run_bytes(
                    enc,
                    "restrict_residual",
                    next.n,
                    &[bytes(&dims(l))],
                    &[(&v.x, v.at * 2), (&v.b, v.at * 2), (&v.links, v.at * 4), (&next.b, next.at * 2)],
                );
            }
        }
        if small < depth {
            let tiers: Vec<[i32; 8]> = (small..depth)
                .map(|l| {
                    let n = dims(l);
                    [n[0], n[1], n[2], 0, self.levels[l].at as i32, 0, 0, 0]
                })
                .collect();
            let flags = ((small == 0) as i32) | (((!narrowed && small == 0) as i32) << 1);
            let (plan, kernel) = ([(depth - small) as i32, sweeps, ROUNDS, flags], &self.kernels["small_tiers"]);
            let width = kernel.maxTotalThreadsPerThreadgroup().min(1024);
            self.timed(enc, "small_tiers", |enc| {
                enc.setComputePipelineState(kernel);
                // SAFETY: the values outlive the call, and the bindings are those of the kernel.
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::from(tiers.as_slice()).cast(),
                        size_of_val(tiers.as_slice()),
                        0,
                    );
                    enc.setBytes_length_atIndex(NonNull::from(&plan).cast(), 16, 1);
                    for (i, b) in [&top.x, &top.b, &top.links, &self.open0].into_iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, 2 + i);
                    }
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: 1, height: 1, depth: 1 },
                    MTLSize { width, height: 1, depth: 1 },
                );
            });
        }
        for l in (0..small.min(depth - 1)).rev() {
            let (v, next) = (&self.levels[l], &self.levels[l + 1]);
            if l == 0 && !narrowed {
                self.run_bytes(
                    enc,
                    "prolong_fast",
                    Self::half(v.n),
                    &[bytes(&dims(l))],
                    &[(&v.x, 0), (&next.x, next.at * 2), (&self.open0, 0), (&next.links, next.at * 4)],
                );
            } else {
                self.run_bytes(
                    enc,
                    "prolong",
                    Self::half(v.n),
                    &[bytes(&dims(l))],
                    &[(&v.x, v.at * 2), (&next.x, next.at * 2), (&v.links, v.at * 4), (&next.links, next.at * 4)],
                );
            }
            relax(l, 2 * sweeps);
        }
    }

    pub fn step(&mut self, p: &Params, dt: f64, tolerance: f64) -> Result<Solve, Diagnostic> {
        autoreleasepool(|_| self.step_inner(p, dt, tolerance))
    }

    fn encode(&self, work: impl FnOnce(&Encoder)) -> Result<f64, Diagnostic> {
        let c = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = c.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        work(&enc);
        enc.endEncoding();
        c.commit();
        c.waitUntilCompleted();
        match c.error() {
            Some(e) => Err(fail("command buffer", e.localizedDescription())),
            None => Ok(c.GPUEndTime() - c.GPUStartTime()),
        }
    }

    fn step_inner(&mut self, p: &Params, dt: f64, tolerance: f64) -> Result<Solve, Diagnostic> {
        let n = self.grid.n;
        #[repr(C)]
        struct Dims {
            n: [i32; 4],
            h: f32,
            open: i32,
            pad: [f32; 2],
        }
        let dims = Dims {
            n: [n[0] as i32, n[1] as i32, n[2] as i32, 0],
            h: self.grid.h as f32,
            open: self.open,
            pad: [0.0; 2],
        };
        let step = [
            dt,
            p.lift,
            p.weight,
            p.cooling,
            p.fade,
            p.flame_life,
            p.burn_heat,
            p.burn_soot,
            p.burn_expansion,
            p.curl,
            p.turbulence,
            p.eddy,
            p.time,
        ]
        .map(|x| x as f32);
        let size = |a: usize| if a < 3 { self.grid.face_n(a) } else { n };
        let field = |a: usize| {
            let s = size(a);
            [s[0] as i32, s[1] as i32, s[2] as i32, 0, a.min(3) as i32, (p.calm as f32).to_bits() as i32, 0, 0]
        };
        let t = dt as f32;
        let nn = [n[0] as i32, n[1] as i32, n[2] as i32, 0];
        let both = Self::both(n);
        let top = &self.levels[0];
        let (z, r) = (&top.x, &self.r);
        let narrowed = self.program.as_ref().is_some_and(|p| p.3[1].width() > 1 && !self.leaky);
        let transport = |enc: &Encoder| {
            let (now, f, o) = (&self.now, &self.next, &self.once);
            let [u, v, w] = [&now[0], &now[1], &now[2]];
            let faces = n.map(|x| x + 1);
            self.run(enc, "advect_first_3", faces, &[bytes(&dims), bytes(&t)], &[u, v, w, &o[0], &o[1], &o[2]]);
            let second = if p.keen {
                "advect_strict"
            } else if p.billows > 0.0 && !p.steady {
                "advect_loose"
            } else {
                "advect_second"
            };
            for a in AXES {
                self.run(
                    enc,
                    second,
                    size(a),
                    &[bytes(&dims), bytes(&t), bytes(&field(a))],
                    &[u, v, w, &now[a], &o[a], &f[a], &self.solid],
                );
            }
            self.run(
                enc,
                "carry_first",
                n,
                &[bytes(&dims), bytes(&t)],
                &[u, v, w, &now[3], &now[4], &now[5], &o[3], &o[4], &o[5]],
            );
            if let Some((react, push, m, given)) = &self.program {
                self.run(
                    enc,
                    "carry_second",
                    n,
                    &[bytes(&dims), bytes(&t)],
                    &[u, v, w, &now[3], &now[4], &now[5], &o[3], &o[4], &o[5], &f[3], &f[4], &f[5], &self.solid],
                );
                let (env, values) = (m.env(self.grid.origin, n, self.grid.h, 1), m.values());
                let values = (NonNull::from(values.as_slice()).cast(), size_of_val(values.as_slice()));
                self.timed(enc, "program", |enc| {
                    // SAFETY: slots 5 to 7 hold the random numbers and the pieces in every program kernel.
                    for (t, i) in given.iter().zip([5, 6, 7, 11]) {
                        unsafe {
                            enc.setTexture_atIndex(Some(t), i);
                        }
                    }
                    let asked = self.asked.as_ref().filter(|a| a.on());
                    if let Some(k) = asked {
                        self.launch(
                            enc,
                            &k.react,
                            n,
                            &[bytes(&env), values],
                            &[&f[3], &f[4], &f[5], &self.solid, &f[0], &f[1], &f[2], &k.bad],
                        );
                    }
                    self.launch(
                        enc,
                        react,
                        n,
                        &[bytes(&env), values],
                        &[&f[3], &f[4], &f[5], &self.s, &self.solid, &f[0], &f[1], &f[2], &self.made, &self.faults],
                    );
                    for a in AXES {
                        if let Some(k) = asked {
                            self.launch(
                                enc,
                                &k.push,
                                size(a),
                                &[bytes(&env), values, bytes(&(a as i32))],
                                &[&f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &k.bad],
                            );
                        }
                        self.launch(
                            enc,
                            push,
                            size(a),
                            &[bytes(&env), values, bytes(&(a as i32))],
                            &[&f[0], &f[1], &f[2], &f[3], &f[4], &f[5]],
                        );
                    }
                });
                if p.billows > 0.0 {
                    let o = self.grid.origin;
                    let (origin, b) = (
                        [o.x as f32, o.y as f32, o.z as f32, 0.0],
                        [p.billows as f32, p.billow_size as f32, t, m.time as f32],
                    );
                    self.run(
                        enc,
                        "slip",
                        n,
                        &[bytes(&dims), bytes(&b)],
                        &[&f[0], &f[1], &f[2], &f[3], &f[5], &self.omega],
                    );
                    self.timed(enc, "billow", |enc| {
                        // SAFETY: slot 5 holds the random numbers.
                        unsafe {
                            enc.setTexture_atIndex(Some(&given[0]), 5);
                        }
                        for a in AXES {
                            self.dispatch(
                                enc,
                                "billow",
                                size(a),
                                &[bytes(&dims), bytes(&b), bytes(&field(a)), bytes(&origin)],
                                &[&f[a], &self.omega],
                            );
                        }
                    });
                }
            } else {
                self.run(
                    enc,
                    "carry_second_burn",
                    n,
                    &[bytes(&dims), bytes(&step)],
                    &[
                        u,
                        v,
                        w,
                        &now[3],
                        &now[4],
                        &now[5],
                        &o[3],
                        &o[4],
                        &o[5],
                        &f[3],
                        &f[4],
                        &f[5],
                        &self.s,
                        &self.source,
                        &self.solid,
                    ],
                );
                if p.turbulence > 0.0 {
                    let o = self.grid.origin;
                    let origin = [o.x as f32, o.y as f32, o.z as f32, 0.0];
                    for a in AXES {
                        self.run(
                            enc,
                            "stir",
                            size(a),
                            &[bytes(&dims), bytes(&step), bytes(&field(a)), bytes(&origin)],
                            &[&f[a], &f[4], &f[5]],
                        );
                    }
                }
            }
            if p.curl > 0.0 {
                self.run(enc, "curl", n, &[bytes(&dims)], &[&f[0], &f[1], &f[2], &self.omega]);
            }
            let flags = ((p.curl > 0.0) as u32) | ((self.program.is_none() as u32) << 1);
            self.run(
                enc,
                "swirl_lift_walls",
                n.map(|x| x + 1),
                &[bytes(&dims), bytes(&step), bytes(&flags)],
                &[
                    &self.omega,
                    &f[0],
                    &f[1],
                    &f[2],
                    &f[3],
                    &f[4],
                    &self.wall[0],
                    &self.wall[1],
                    &self.wall[2],
                    &self.closed,
                ],
            );
        };
        let begin = |enc: &Encoder| {
            let f = &self.next;
            // The arrays hold pressure times dt, so rescale as dt changes.
            let [d1, d0] = self.past;
            if d1 > 0.0 {
                let a = if d0 > 0.0 { self.trend * dt / d1 } else { 0.0 };
                let k = [(dt / d1 * (1.0 + a)) as f32, if d0 > 0.0 { (a * dt / d0) as f32 } else { 0.0 }];
                self.run(enc, "guess", [self.q.length() / 4, 1, 1], &[bytes(&k)], &[&self.q, &self.old]);
            }
            if let Some((_, _, _, given)) = self.program.as_ref().filter(|p| p.3[1].width() > 1 && !self.leaky) {
                // SAFETY: slot 6 holds the pieces.
                unsafe {
                    enc.setTexture_atIndex(Some(&given[1]), 6);
                }
                let rate = (1200.0 * dt) as f32;
                self.dispatch(enc, "narrow", both, &[bytes(&dims), bytes(&rate)], &[&self.walled, &top.links]);
                for l in self.levels.windows(2) {
                    let [n, m] = [l[0].n, l[1].n].map(|n| [n[0] as i32, n[1] as i32, n[2] as i32, 0]);
                    self.launch_at(
                        enc,
                        &self.kernels["widen"],
                        Self::both(l[1].n),
                        &[bytes(&n), bytes(&m)],
                        &[(&l[0].links, l[0].at), (&l[1].links, l[1].at)],
                    );
                }
            }
            if narrowed {
                self.run(
                    enc,
                    "residual_start",
                    both,
                    &[bytes(&dims)],
                    &[&f[0], &f[1], &f[2], &self.s, &top.links, &self.q, r, &self.dots, &self.solid],
                );
            } else {
                self.run(
                    enc,
                    "residual_start_fast",
                    both,
                    &[bytes(&dims)],
                    &[&f[0], &f[1], &f[2], &self.s, &self.open0, &self.q, r, &self.dots, &self.solid],
                );
            }
            self.sum(enc, &[4, 3]);
            self.precondition(enc, narrowed);
            self.run(enc, "product_first", both, &[bytes(&nn)], &[r, z, &self.d, &self.dots]);
            self.sum(enc, &[0]);
        };
        // The last iteration skips the preconditioner, whose result nobody would read
        // unless the solve continues, in which case `resume` runs it first.
        let resume = |enc: &Encoder| {
            self.precondition(enc, narrowed);
            self.run(enc, "products", both, &[bytes(&nn)], &[r, &self.ad, z, &self.dots]);
            self.sum(enc, &[0, 5]);
            self.run_at(enc, "direction", both, &[bytes(&nn)], &[(&self.faults, SCALARS), (&self.d, 0), (z, 0)]);
        };
        let iterate = |enc: &Encoder, count: usize| {
            for i in 0..count {
                if i > 0 {
                    resume(enc);
                }
                if narrowed {
                    self.run(enc, "apply", both, &[bytes(&nn)], &[&self.d, &top.links, &self.ad, &self.dots]);
                } else {
                    self.run(enc, "apply_fast", both, &[bytes(&nn)], &[&self.d, &self.open0, &self.ad, &self.dots]);
                }
                self.sum(enc, &[1]);
                self.run_at(
                    enc,
                    "advance",
                    both,
                    &[bytes(&nn)],
                    &[(&self.faults, SCALARS), (&self.q, 0), (r, 0), (&self.d, 0), (&self.ad, 0), (&self.dots, 0)],
                );
                self.sum(enc, &[3]);
            }
        };
        // The speeds that count are those left by the last correction.
        let correct = |enc: &Encoder, sign: f32| {
            self.run_at(enc, "still", [1, 1, 1], &[], &[(&self.faults, PEAK)]);
            let u = &self.next;
            if narrowed {
                self.run_at(
                    enc,
                    "subtract",
                    n.map(|x| x + 1),
                    &[bytes(&dims), bytes(&sign)],
                    &[
                        (&u[0], 0),
                        (&u[1], 0),
                        (&u[2], 0),
                        (&self.q, 0),
                        (&self.closed, 0),
                        (&self.faults, PEAK),
                        (&top.links, 0),
                    ],
                );
            } else {
                self.run_at(
                    enc,
                    "subtract_fast",
                    n.map(|x| x + 1),
                    &[bytes(&dims), bytes(&sign)],
                    &[(&u[0], 0), (&u[1], 0), (&u[2], 0), (&self.q, 0), (&self.closed, 0), (&self.faults, PEAK)],
                );
            }
        };
        // One submission for the usual case, assuming this step needs what the last one did.
        let mut iterations = self.guess;
        let mut time = self.encode(|enc| {
            transport(enc);
            begin(enc);
            iterate(enc, iterations);
            correct(enc, 1.0);
        })?;
        let (mut k, mut faults) = self.told();
        let before = (k[4] as f64).sqrt();
        let first = (k[3] as f64).sqrt();
        let mut at_limit = false;
        // Written so that what is not a number is not taken for solved.
        while !((k[3] as f64).sqrt() <= tolerance * before) {
            if !(k[3].is_finite() && k[4].is_finite()) {
                return Err(self.sound().err().unwrap_or_else(|| not_a_number("the pressure")));
            }
            // Air that hardly stirs is solved as well as these numbers can: what is left moves nothing.
            if iterations >= 60 && (k[3] as f64).sqrt() < 1e-4 {
                at_limit = true;
                break;
            }
            if iterations >= 60 {
                return Err(Diagnostic::error(
                    if k[1] > 0.0 { "PRESSURE_STALLED" } else { "PRESSURE_BROKE_DOWN" },
                    "project",
                    format!("residual {:.2e} of {before:.2e} after {iterations} iterations", (k[3] as f64).sqrt()),
                ));
            }
            // Undo the early correction, improve the pressure, correct again.
            time += self.encode(|enc| {
                correct(enc, -1.0);
                resume(enc);
                iterate(enc, 1);
                correct(enc, 1.0);
            })?;
            iterations += 1;
            (k, faults) = self.told();
        }
        let after = (k[3] as f64).sqrt();
        self.seconds.set(time);
        no_faults(faults)?;
        // Speeds that the correction itself spoiled, or that no cell's sum contains.
        if !(after.is_finite() && self.max_speed().is_finite()) {
            return Err(not_a_number("the speed of the gas"));
        }
        // Ease off when the guess overshot by a wide margin.
        self.guess = if iterations == self.guess && first < 0.1 * tolerance * before {
            iterations.max(2) - 1
        } else {
            iterations
        };
        self.past = [dt, self.past[0]];
        std::mem::swap(&mut self.now, &mut self.next);
        let h2 = self.grid.h * self.grid.h;
        Ok(Solve { iterations, before: before / h2, after: after / h2, at_limit })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gas::{CALM, ROUGH};
    use stoked_core::DVec3;
    use stoked_core::math::Same;

    fn setup(n: usize) -> (Grid, Walls, Source, Params) {
        let k = n / 32;
        let g =
            Grid { n: [n, n, 3 * n / 2], h: 1.0 / (24 * k) as f64, origin: DVec3::new(-2.0 / 3.0, -2.0 / 3.0, 0.0) };
        let mut walls = Walls { open: [true, true, true, true, false, true], ..Walls::none(&g) };
        let mut src = Source::none(&g);
        for i in 0..g.cells() {
            let c = g.cell(i);
            walls.solid[i] = (28 * k..30 * k).contains(&c[2])
                && (10 * k..22 * k).contains(&c[0])
                && (10 * k..22 * k).contains(&c[1]);
            if (g.center(c) - DVec3::new(0.03, 0.0, 0.2)).length() < 0.14 {
                src.flame[i] = 1.0;
                src.soot[i] = 2.0;
                src.heat[i] = 3.0;
            }
        }
        let p = Params {
            lift: 9.0,
            weight: 0.4,
            cooling: 0.3,
            fade: 0.1,
            flame_life: 0.4,
            burn_heat: 6.0,
            burn_soot: 4.0,
            burn_expansion: 2.0,
            curl: 4.0,
            turbulence: 6.0,
            eddy: 0.3,
            time: 0.37,
            billows: 0.0,
            billow_size: 0.0,
            steady: false,
            keen: false,
            calm: 0.0,
        };
        (g, walls, src, p)
    }
    /// One bad number anywhere must end the run, and never count as solved.
    #[test]
    fn what_is_no_number_is_never_solved() {
        let run = |programmed: bool, spoil: &dyn Fn(&mut GpuGas)| {
            let (g, walls, src, p) = setup(32);
            let mut gas = GpuGas::new(g, &walls).unwrap();
            gas.set_source(&src);
            for _ in 0..3 {
                let s = gas.step(&p, 0.02, 1e-3).unwrap();
                assert!(!s.at_limit && s.after <= 1e-3 * s.before);
            }
            // With a program too, whose `push` makes 0 of what is no number.
            if programmed {
                let program = Program::compile(&gas, "void react(thread Gas &g, Point at, constant Params &P) {} void push(thread float3 &v, Gas g, Point at, constant Params &P) { v.z += 0.1 * g.heat * at.dt; } void look(thread Look &l, Gas g, Point at, constant Params &P) {}", &[], 0, false).unwrap();
                gas.set_program(&program);
                gas.set_moment(&Moment { time: 0.0, dt: 0.02, frame: 1.0, params: vec![], color: [1.0; 3] });
            }
            spoil(&mut gas);
            (0..3).find_map(|_| gas.step(&p, 0.02, 1e-3).err()).map(|e| e.code.to_string())
        };
        for programmed in [false, true] {
            assert_eq!(run(programmed, &|_| ()), None);
            for bad in [f32::NAN, f32::INFINITY] {
                // The middle of the grid: velocity, heat, pressure.
                for (what, k) in [("speed", 0), ("heat", 4), ("pressure", 9)] {
                    let end = run(programmed, &|gas: &mut GpuGas| {
                        let b = if k == 9 { &gas.q } else { &gas.now[k] };
                        let v = GpuGas::view::<f32>(b);
                        let at = GpuGas::at(gas.grid.n, [16, 16, 12]);
                        v[if k == 9 {
                            let n = gas.grid.n;
                            (13 * (n[1] + 2) + 17) * (n[0].div_ceil(2) + 2) + 9
                        } else {
                            at
                        }] = bad;
                    });
                    println!("{bad} in the {what}, program {programmed}: {end:?}");
                    assert_eq!(end.as_deref(), Some("NOT_A_NUMBER"), "{bad} in the {what}");
                }
            }
        }
    }
    /// The small levels of the pressure in one launch of one group: the same numbers as with a launch for each sweep.
    #[test]
    fn one_group_solves_as_many_launches_do() {
        for n in [32, 64] {
            let run = |small: usize| {
                let (g, walls, src, p) = setup(n);
                let mut gas = GpuGas::new(g, &walls).unwrap();
                gas.small = small;
                gas.set_source(&src);
                let rounds: Vec<usize> = (0..4).map(|_| gas.step(&p, 0.02, 1e-5).unwrap().iterations).collect();
                let x = gas.read();
                (rounds, x.u.iter().flatten().chain(&x.soot).map(|x| x.to_bits()).collect::<Vec<_>>())
            };
            let apart = run(0);
            assert!(apart.1.iter().any(|x| *x != 0));
            for small in [600, SMALL, 1 << 20] {
                assert!(run(small) == apart, "{n} cells wide, up to {small} in one group");
            }
        }
    }
    /// So many cells that their sums take a launch more (from 16.8 million on).
    #[test]
    fn a_very_large_cloud_is_solved() {
        let g = Grid { n: [256, 256, 264], h: 1.0 / 192.0, origin: DVec3::new(-2.0 / 3.0, -2.0 / 3.0, 0.0) };
        let mut src = Source::none(&g);
        for i in 0..g.cells() {
            if (g.center(g.cell(i)) - DVec3::new(0.03, 0.0, 0.2)).length() < 0.14 {
                src.heat[i] = 3.0;
            }
        }
        let mut gas = GpuGas::new(g, &Walls { open: [true; 6], ..Walls::none(&g) }).unwrap();
        gas.set_source(&src);
        for _ in 0..2 {
            let s = gas.step(&Params { lift: 9.0, ..Params::default() }, 0.005, 1e-3).unwrap();
            println!("{s:?}");
            assert!(!s.at_limit && (1..40).contains(&s.iterations));
        }
    }
    /// Air that hardly stirs, asked for more digits than there are: not solved, and it says so.
    #[test]
    fn the_limit_of_the_numbers_is_told() {
        let (g, walls, ..) = setup(32);
        let mut gas = GpuGas::new(g, &walls).unwrap();
        let v = GpuGas::view::<f32>(&gas.now[0]);
        for (i, v) in v.iter_mut().enumerate() {
            *v = 1e-7 * ((i * 7919) % 13) as f32;
        }
        // Nothing is below less than 0.
        let s = gas.step(&Params::default(), 0.02, -1.0).unwrap();
        println!("{s:?}");
        assert!(s.at_limit && s.iterations == 60);
    }
    fn off(a: &[f64], b: &[f64]) -> f64 {
        (a.iter().zip(b).map(|(x, y)| (x - y).powi_(2)).sum::<f64>() / b.iter().map(|x| x * x).sum::<f64>().max(1e-30))
            .sqrt()
    }

    #[test]
    fn metal_matches_the_reference() {
        let (g, walls, src, p) = setup(32);
        let mut cpu = Gas::new(g);
        let mut gpu = GpuGas::new(g, &walls).unwrap();
        gpu.set_source(&src);
        for i in 0..20 {
            cpu.step(&walls, &src, &p, 0.02).unwrap();
            gpu.step(&p, 0.02, 1e-5).unwrap();
            let x = gpu.read();
            let e = [
                off(&x.u[2], &cpu.u[2]),
                off(&x.u[0], &cpu.u[0]),
                off(&x.soot, &cpu.soot),
                off(&x.heat, &cpu.heat),
                off(&x.flame, &cpu.flame),
            ];
            if i % 5 == 4 {
                println!("step {i}: {:?}", e.map(|x| format!("{x:.1e}")));
            }
            assert!(e.iter().all(|x| *x < 0.01), "step {i}: {e:?}");
        }
        assert!(
            cpu.soot.iter().sum::<f64>() > 1.0 && cpu.max_speed() > 0.1,
            "the comparison must not be of empty fields"
        );
        assert!(gpu.read().divergence_error(&walls, &vec![0.0; g.cells()]).iter().all(|x| x.is_finite()));
    }

    /// What a program's `react` makes of still gas in one step, along x.
    fn react(body: &str, steps: usize) -> [Vec<f64>; 3] {
        let g = Grid { n: [32; 3], h: 0.1, origin: DVec3::ZERO };
        let mut gas = GpuGas::new(g, &Walls { open: [true; 6], ..Walls::none(&g) }).unwrap();
        let code = format!(
            "void react(thread Gas &g, Point at, constant Params &P) {{ {body} }} void push(thread float3 &v, Gas g, Point at, constant Params &P) {{ v = 0; }} void look(thread Look &l, Gas g, Point at, constant Params &P) {{}}"
        );
        let p = crate::program::Program::compile(&gas, &code, &[], 0, false).unwrap();
        gas.set_program(&p);
        for i in 0..steps {
            gas.set_moment(&Moment {
                time: i as f64 * 0.01,
                dt: 0.01,
                frame: i as f64,
                params: vec![],
                color: [1.0; 3],
            });
            gas.step(&Params::default(), 0.01, 1e-3).unwrap();
        }
        let x = gas.read();
        let row = |f: &[f64]| (0..32).map(|i| f[(16 * 32 + 16) * 32 + i]).collect();
        [row(&x.soot), row(&x.heat), row(&x.flame)]
    }
    #[test]
    fn a_black_body_is_as_bright_as_planck_says() {
        // Red, green, blue; the temperature is 1000 K plus 1000 K per meter.
        let [r, g, b] =
            react("float3 c = blackbody(1000 + 1000 * at.p.x); g.smoke = c.x; g.heat = c.y; g.flame = c.z;", 1);
        // Planck's law at three wavelengths, as `glow` in the renderer has it, at 1350, 1850, 2450 and 2950 K.
        for (cell, want) in [
            (3, [0.00133, 0.00031, 2e-5]),
            (8, [0.156, 0.0613, 0.01207]),
            (14, [3.634, 2.0193, 0.7257]),
            (19, [18.837, 12.544, 6.1715]),
        ] {
            for (have, want) in [r[cell], g[cell], b[cell]].into_iter().zip(want) {
                assert!((have - want).abs() < 0.01 * want + 1e-5, "cell {cell}: {have} for {want}");
            }
        }
    }
    #[test]
    fn fire_burns_only_where_fuel_meets_air() {
        // Pure fuel on the left, pure air on the right, mixed over the middle. No part of it moves.
        let mix = "if (at.time <= 0) { g.flame = smoothstep(2.2, 1.0, at.p.x); g.smoke = g.heat = 0; }";
        let [soot, heat, fuel] = react(&format!("{mix} burn_in_air(g, at.dt, 0.1, 1, 0.5, 0);"), 20);
        assert!(fuel[4] > 0.99 && heat[4] < 0.01 && heat[28] < 0.01, "fuel inside and air outside stay cold");
        let hot = heat.iter().cloned().fold(0.0, f64::max);
        assert!(hot > 0.2 && (11..21).any(|i| heat[i] == hot), "{heat:?}");
        assert!(
            soot.iter().all(|s| (0.0..0.5).contains(s))
                && soot[11..16].iter().sum::<f64>() > soot[17..22].iter().sum::<f64>(),
            "soot comes on the rich side: {soot:?}"
        );
        // And the bright cools before the dull.
        let [_, h, _] =
            react("if (at.time <= 0) g.heat = at.p.x > 1.6 ? 1.0 : 0.3; cool(g, at.dt, 0.2); g.smoke = 1;", 20);
        assert!(h[28] < 0.65 && h[4] > 0.27, "{} {}", h[28], h[4]);
    }

    /// A slab falling at 10 m/s, 3 m above the ground, must drive out from under it all the air it sweeps up.
    #[test]
    fn falling_slab_drives_the_air_out() {
        let g = Grid { n: [64, 64, 32], h: 0.75, origin: DVec3::new(-24.0, -24.0, 0.0) };
        let walls = Walls { open: [true, true, true, true, false, true], ..Walls::none(&g) };
        let out = |leaky: bool, share: f32, twice: bool| {
            let mut gas = GpuGas::new(g, &walls).unwrap();
            gas.leaky = leaky;
            let code = "void react(thread Gas &g, Point at, constant Params &P) { g.expand += at.crush; } void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) {}";
            let p = crate::program::Program::compile(&gas, code, &[], 0, true).unwrap();
            gas.set_program(&p);
            let under = |i: usize| {
                let c = g.cell(i);
                c[2] < 4 && (16..48).contains(&c[0]) && (16..48).contains(&c[1])
            };
            // `twice`: a program that also gives off, as new gas, the air the slab presses out.
            let none: Vec<[f32; 4]> = (0..g.cells())
                .map(|i| [0.0, 0.0, 0.0, if twice && under(i) { (10.0 / (4.0 * g.h)) as f32 } else { 0.0 }])
                .collect();
            let filled: Vec<[f32; 4]> = (0..g.cells())
                .map(|i| {
                    let c = g.cell(i);
                    if c[2] == 4 && (16..48).contains(&c[0]) && (16..48).contains(&c[1]) {
                        [0.0, 0.0, -10.0 * share, share]
                    } else {
                        [0.0; 4]
                    }
                })
                .collect();
            p.matter.set(&filled, &none, &[], 1);
            let dt = 1.0 / 96.0;
            let mut rounds = 0;
            for i in 0..48 {
                gas.set_moment(&Moment { time: i as f64 * dt, dt, frame: 1.0, params: vec![], color: [1.0; 3] });
                rounds = gas.step(&Params::default(), dt, 1e-3).unwrap().iterations;
            }
            let x = gas.read();
            let face = |a: usize, c: [usize; 3]| {
                let n = g.face_n(a);
                x.u[a][(c[2] * n[1] + c[1]) * n[0] + c[0]]
            };
            let mut sum = 0.0;
            for z in 0..4 {
                for k in 16..48 {
                    sum += face(0, [48, k, z]) - face(0, [16, k, z]) + face(1, [k, 48, z]) - face(1, [k, 16, z]);
                }
            }
            let part = sum * g.h * g.h / (10.0 * 24.0 * 24.0);
            println!("leaky {leaky}, share {share}: {:.0}% of the air driven out, {rounds} iterations", part * 100.0);
            part
        };
        out(true, 0.4, false);
        let x = out(false, 1.0, true);
        assert!(x > 1.5, "{x}: `crush` in `expand` should count the air twice");
        for share in [0.4, 1.0] {
            let x = out(false, share, false);
            assert!((0.9..1.1).contains(&x), "{x}");
        }
    }

    /// A boot goes down into the wind and up again, over and over. In the cells inside of it nothing is solved: what the
    /// solver leaves there must not add up, or it is the pressure of the air as soon as the boot is gone.
    #[test]
    fn nothing_adds_up_inside_what_moves() {
        let g = Grid { n: [64, 64, 48], h: 1.0 / 64.0, origin: DVec3::ZERO };
        let walls = |i: usize| {
            let mut w = Walls { open: [true, true, true, true, false, true], ..Walls::none(&g) };
            let low = 12 + (i % 40).abs_diff(20) / 2;
            for c in 0..g.cells() {
                let at = g.cell(c);
                w.solid[c] = (20..38).contains(&at[0]) && (24..36).contains(&at[1]) && (low..low + 14).contains(&at[2]);
            }
            w
        };
        let mut gas = GpuGas::new(g, &walls(0)).unwrap();
        let code = "void react(thread Gas &g, Point at, constant Params &P) {} void push(thread float3 &v, Gas g, Point at, constant Params &P) { v.x += at.dt * 40 * sin(9 * at.time + 20 * at.p.y); v.z += at.dt * 30 * sin(7 * at.time + 31 * at.p.x); } void look(thread Look &l, Gas g, Point at, constant Params &P) {}";
        let p = crate::program::Program::compile(&gas, code, &[], 0, false).unwrap();
        gas.set_program(&p);
        let (mut top, mut rounds) = ([0f32; 2], 0);
        for i in 0..160 {
            let dt = 1.0 / 60.0;
            gas.set_walls(&walls(i));
            gas.set_moment(&Moment { time: i as f64 * dt, dt, frame: 1.0, params: vec![], color: [1.0; 3] });
            rounds = rounds.max(gas.step(&Params::default(), dt, 1e-3).unwrap().iterations);
            let most = GpuGas::view::<f32>(&gas.q).iter().fold(0f32, |a, x| a.max(x.abs()));
            top[i / 80] = top[i / 80].max(most);
        }
        println!("most in the first half {:.3e}, in the second {:.3e}; {rounds} rounds", top[0], top[1]);
        assert!(top[1] < 5.0 * top[0] && top[0] < 100.0 && rounds < 15, "{top:?}, {rounds} rounds");
    }

    /// Where a step's time goes: `cargo test --release -p stoked-sim profile -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn profile() {
        let (g, walls, src, p) = setup(160);
        let mut gpu = GpuGas::new(g, &walls).unwrap();
        gpu.set_source(&src);
        for _ in 0..20 {
            gpu.step(&p, 0.004, 1e-3).unwrap();
        }
        *gpu.profile.borrow_mut() = Some(HashMap::new());
        let steps = 10;
        let iters: usize = (0..steps).map(|_| gpu.step(&p, 0.004, 1e-3).unwrap().iterations).sum();
        let map = gpu.profile.take().unwrap();
        let mut all: Vec<_> = map.into_iter().collect();
        all.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        println!("{:.1}M cells, {:.1} iterations", g.cells() as f64 / 1e6, iters as f64 / steps as f64);
        for (k, (t, n)) in all {
            println!(
                "{k:28} {:6.2} ms/step  {:5.1} calls  {:6.3} ms each",
                t * 1e3 / steps as f64,
                n as f64 / steps as f64,
                t * 1e3 / n as f64
            );
        }
    }

    /// Not a pass/fail test: `cargo test --release -p stoked-sim bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench() {
        for n in [64, 128, 192] {
            let (g, walls, src, p) = setup(n);
            let mut gpu = GpuGas::new(g, &walls).unwrap();
            if n == 64 {
                println!("{}", gpu.device_limits());
            }
            gpu.set_source(&src);
            let (mut t, mut iters, steps) = (0.0, 0, 40);
            let wall = std::time::Instant::now();
            for _ in 0..steps {
                iters += gpu.step(&p, 0.02 * 32.0 / n as f64, 1e-3).unwrap().iterations;
                t += gpu.seconds.get();
            }
            let ms = |x: f64| x * 1e3 / steps as f64;
            println!(
                "{:?} = {:.1}M cells: gpu {:.2} ms ({:.1} iterations), wall {:.2} ms per step",
                g.n,
                g.cells() as f64 / 1e6,
                ms(t),
                iters as f64 / steps as f64,
                ms(wall.elapsed().as_secs_f64())
            );
        }
    }

    /// Eddies of 6 to 40 cells in a closed box of 64, as strong as in turbulence (speed grows with the cube root of
    /// size), 5 m/s on average.
    fn swirls() -> GpuGas {
        let g = Grid { n: [64; 3], h: 0.1, origin: DVec3::ZERO };
        let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
        let mut x = gas.read();
        let mut seed = 7u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut dir = || DVec3::new(r() - 0.5, r() - 0.5, r() - 0.5).normalize();
        let waves: Vec<_> = (0..60)
            .map(|i| {
                let size = 6.0 * (40.0f64 / 6.0).powf_(i as f64 / 59.0);
                let d = dir();
                (d * (std::f64::consts::TAU / size), d.cross(dir()).normalize() * size.cbrt_(), i as f64 * 2.4)
            })
            .collect();
        for a in AXES {
            let m = g.face_n(a);
            for (i, v) in x.u[a].iter_mut().enumerate() {
                let p = DVec3::new((i % m[0]) as f64, (i / m[0] % m[1]) as f64, (i / (m[0] * m[1])) as f64) + 0.5
                    - 0.5 * [DVec3::X, DVec3::Y, DVec3::Z][a];
                *v = waves.iter().map(|(k, e, f)| e.to_array()[a] * (k.dot(p) + f).sin_()).sum();
            }
        }
        let k = 5.0 / motion(&x).sqrt();
        for v in x.u.iter_mut().flatten() {
            *v *= k;
        }
        gas.load(&x);
        gas
    }
    /// `roughness` borrows a buffer of the pressure solve. Asking for it must not change the wind, least of all on a
    /// grid whose sides fill no whole blocks.
    #[test]
    fn asking_how_rough_changes_nothing() {
        let run = |ask: bool| {
            let g = Grid { n: [50, 37, 30], h: 0.1, origin: DVec3::ZERO };
            let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
            let mut x = gas.read();
            for a in AXES {
                for (i, v) in x.u[a].iter_mut().enumerate() {
                    *v = ((i * 7919) % 101) as f64 / 25.0 - 2.0;
                }
            }
            gas.load(&x);
            let mut rounds = vec![];
            for _ in 0..8 {
                rounds.push(
                    gas.step(&Params { keen: true, calm: CALM, ..Params::default() }, 0.01, 1e-4).unwrap().iterations,
                );
                if ask {
                    gas.roughness().unwrap();
                }
            }
            (rounds, gas.read().u)
        };
        let (a, b) = (run(false), run(true));
        assert_eq!(a.0, b.0);
        assert!(a.1 == b.1, "the wind differs");
    }
    /// Speed squared, on average over the cells.
    fn motion(x: &Gas) -> f64 {
        x.u.iter().flatten().map(|v| v * v).sum::<f64>() / x.grid.cells() as f64
    }
    /// Wind left alone dies down, and at the same pace however short the steps are. Without `calm` it does neither:
    /// with 16 steps a frame its energy grew from 4 to 30 between the first second and the second, all of it in waves
    /// two cells long, and `roughness` is what tells.
    #[test]
    fn wind_left_alone_dies_down_at_any_step() {
        let run = |steps: usize, calm: f64| {
            let mut gas = swirls();
            let p = Params { keen: true, calm, ..Params::default() };
            gas.step(&p, 1e-6, 1e-4).unwrap();
            let mut e = vec![motion(&gas.read())];
            for _ in 0..4 {
                for _ in 0..12 * steps {
                    gas.step(&p, 1.0 / (24 * steps) as f64, 1e-3).unwrap();
                }
                e.push(motion(&gas.read()));
            }
            (e, gas.roughness().unwrap())
        };
        let all = [4, 8, 16, 32].map(|s| run(s, CALM));
        let wild = run(16, 0.0);
        println!(
            "energy each half second at 4, 8, 16, 32 steps a frame, then how rough: {all:.3?}; without the sink at 16: {wild:.3?}"
        );
        for (e, rough) in &all {
            assert!(e.windows(2).all(|w| w[1] < 0.8 * w[0]), "it must die down: {e:?}");
            assert!(*rough < ROUGH, "{rough}");
        }
        for k in [2, 4] {
            let v = all.each_ref().map(|a| a.0[k]);
            let (lo, hi) = v.iter().fold((f64::MAX, 0f64), |a, x| (a.0.min(*x), a.1.max(*x)));
            assert!(hi / lo < 1.1, "after {k} half seconds the energy hangs on the steps: {v:?}");
        }
        assert!(wild.0[4] > wild.0[2] && wild.1 > ROUGH, "{wild:?}");
    }
}
