//! Thin water over ground: floods, puddles, runoff, sheets on a slope. One depth and one speed in every column (shallow
//! water), so a film of millimeters and a street of a hundred meters fit in one run. See `sheet.metal` for the method.
use crate::program::Pipeline;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use stoked_core::Diagnostic;
use stoked_core::math::Same;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}
const TILE: usize = 16;
/// Steps between looks at which tiles hold water. None may carry it further than a tile.
const BATCH: usize = 16;
/// Share of a cell the fastest signal crosses in a step. Above a quarter thin cells could be drained below nothing.
const REACH: f64 = 0.25;
pub const SOURCE: &str = include_str!("sheet.metal");

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Depth at which still water stops creeping onto dry ground, meters.
    pub clings: f64,
    /// How readily churning water takes in air, how fast that rises out of it, m/s, and how many seconds foam floats.
    pub aerate: f64,
    pub bubbles: f64,
    pub foam: f64,
    /// How white air and foam look.
    pub whiteness: f64,
    /// Strength of the eddies the ground stirs up, the widest of them, meters, and how many seconds one lasts.
    pub stir: f64,
    pub eddy: f64,
    pub renew: f64,
    /// How strongly turbulence evens out speeds, in depths times the drag speed of the bed: 0.15 across a stream, up
    /// to 6 along it.
    pub mixes: f64,
    /// How unevenly fast the water is from the bed up, against the usual profile: 1 as theory has it, more over bumps
    /// as high as the water is deep. It tames roll waves.
    pub uneven: f64,
    /// How much bubbles gather in clumps and threads as fine as the cells can show.
    pub clumps: f64,
    /// How much the drag of the bed comes and goes in bursts, as a share of it. New waves grow from them.
    pub gusts: f64,
    /// How wide a burst is, meters; 0: as wide as the eddies. A burst as wide as a channel sends a wave across all of
    /// it.
    pub gust: f64,
    /// How hard water must churn on steep ground before it takes in air, as a Weber number. Less keeps a chute white
    /// for longer.
    pub skin: f64,
    /// How much air a front takes in where it runs over dry ground, 0 to 1.
    pub rim: f64,
    /// Fastest the water may go, m/s.
    pub most: f64,
    pub seed: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            clings: 0.003,
            aerate: 1.0,
            bubbles: 0.1,
            foam: 0.5,
            whiteness: 1.0,
            stir: 1.0,
            eddy: 0.6,
            renew: 0.4,
            mixes: 0.5,
            uneven: 1.0,
            clumps: 1.0,
            gusts: 0.0,
            gust: 0.0,
            skin: 40.0,
            rim: 0.0,
            most: 30.0,
            seed: 1,
        }
    }
}

/// Matches `Sheet` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Info {
    n: [i32; 2],
    across: i32,
    stage: i32,
    cell: f32,
    dt: f32,
    time: f32,
    clings: f32,
    aerate: f32,
    bubbles: f32,
    foam: f32,
    stir: f32,
    eddy: f32,
    renew: f32,
    most: f32,
    whiteness: f32,
    share: f32,
    seed: u32,
    mixes: f32,
    uneven: f32,
    clumps: f32,
    gusts: f32,
    gust: f32,
    skin: f32,
    rim: f32,
}

pub struct Sheet {
    pub n: [usize; 2],
    pub cell: f64,
    pub settings: Settings,
    pub time: f64,
    pub steps: usize,
    /// GPU seconds so far.
    pub seconds: f64,
    /// Fastest signal yet, m/s.
    pub peak: f64,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: [Pipeline; 5],
    state: [Buffer; 3],
    foam: [Buffer; 3],
    bed: Buffer,
    ground: Buffer,
    wet: Buffer,
    eddies: Buffer,
    moved: [Buffer; 4],
    fastest: Buffer,
    seen: Buffer,
    source: Option<Buffer>,
    tiles: Buffer,
    live: Vec<bool>,
    count: usize,
}
// SAFETY: Metal objects may be used from any thread, and a `Sheet` is only ever used by one at a time.
unsafe impl Send for Sheet {}

/// What water looked like while a shutter was open: mean depth in meters and mean whiteness, 0 to 1, of every cell, and
/// where the ground is or was wet.
pub struct Seen<'a> {
    pub depth_white: &'a [[f32; 2]],
    pub wet: &'a [f32],
}

impl Sheet {
    /// `bed`: height of the ground in the middle of every cell, x fastest. `rough`: Manning's number there, s/m^(1/3):
    /// 0.012 smooth concrete, 0.03 gravel.
    pub fn new(n: [usize; 2], cell: f64, bed: &[f32], rough: &[f32], settings: Settings) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| {
            let cells = n[0] * n[1];
            assert!(bed.len() == cells && rough.len() == cells && cells > 0);
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
            let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
            let lib = device
                .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
                .map_err(|e| fail("shader", e.localizedDescription()))?;
            let make = |name: &str| -> Result<Pipeline, Diagnostic> {
                let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
                device.newComputePipelineStateWithFunction_error(&f).map_err(|e| fail(name, e.localizedDescription()))
            };
            let kernels = [make("step")?, make("carry")?, make("scan")?, make("feed")?, make("expose")?];
            let tiles = n.map(|x| x.div_ceil(TILE));
            // A fresh buffer is all zeros.
            let buffer = |bytes: usize| {
                device
                    .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| fail("buffer", "out of memory"))
            };
            let three = |bytes: usize| -> Result<[Buffer; 3], Diagnostic> {
                Ok([buffer(bytes)?, buffer(bytes)?, buffer(bytes)?])
            };
            let s = Self {
                n,
                cell,
                settings,
                time: 0.0,
                steps: 0,
                seconds: 0.0,
                peak: 0.0,
                kernels,
                state: three(cells * 16)?,
                foam: three(cells * 4)?,
                bed: buffer(cells * 4)?,
                ground: buffer(cells * 8)?,
                wet: buffer(cells * 4)?,
                eddies: buffer(cells * 16)?,
                moved: [buffer(cells * 8)?, buffer(cells * 8)?, buffer(cells * 8)?, buffer(cells * 8)?],
                fastest: buffer(tiles[0] * tiles[1] * 4)?,
                seen: buffer(cells * 8)?,
                source: None,
                tiles: buffer(tiles[0] * tiles[1] * 4)?,
                live: vec![false; tiles[0] * tiles[1]],
                count: 0,
                device: device.clone(),
                queue,
            };
            view_mut::<f32>(&s.bed)[..cells].copy_from_slice(bed);
            // On a slope only part of gravity presses water onto the ground. The gentler side counts, so that a wall
            // does not make the ground beside it steep.
            let at = |x: isize, y: isize| {
                bed[y.clamp(0, n[1] as isize - 1) as usize * n[0] + x.clamp(0, n[0] as isize - 1) as usize] as f64
            };
            let gentle = |a: f64, b: f64| if a * b <= 0.0 { 0.0 } else { a.abs().min(b.abs()) / cell };
            for (i, g) in view_mut::<[f32; 2]>(&s.ground).iter_mut().enumerate().take(cells) {
                let (x, y) = ((i % n[0]) as isize, (i / n[0]) as isize);
                let m = at(x, y);
                let (sx, sy) = (gentle(m - at(x - 1, y), at(x + 1, y) - m), gentle(m - at(x, y - 1), at(x, y + 1) - m));
                *g = [rough[i], (9.81 / (1.0 + sx * sx + sy * sy)) as f32];
            }
            Ok(s)
        })
    }
    /// Set the water: depth, speed along x and y. Wakes what is wet.
    pub fn fill(&mut self, water: impl Fn(usize) -> Option<[f32; 3]>) {
        let tiles = self.n[0].div_ceil(TILE);
        for i in 0..self.n[0] * self.n[1] {
            if let Some([h, u, v]) = water(i).filter(|w| w[0] > 0.0) {
                view_mut::<[f32; 4]>(&self.state[0])[i] = [h, h * u, h * v, 0.0];
                view_mut::<f32>(&self.wet)[i] = 1.0;
                self.live[i / self.n[0] / TILE * tiles + i % self.n[0] / TILE] = true;
            }
        }
        self.wake();
    }
    /// Water that keeps coming: depth, speed along x and y of cells to hold so.
    pub fn feed(&mut self, water: impl Fn(usize) -> Option<[f32; 3]>) -> Result<(), Diagnostic> {
        let cells = self.n[0] * self.n[1];
        let b = self
            .device
            .newBufferWithLength_options(cells * 16, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("buffer", "out of memory"))?;
        for (i, b) in view_mut::<[f32; 4]>(&b).iter_mut().enumerate() {
            if let Some([h, u, v]) = water(i) {
                *b = [h, u, v, 0.0];
            }
        }
        self.source = Some(b);
        self.fill(water);
        Ok(())
    }
    /// Tiles with water and those around them take part from now on.
    fn wake(&mut self) {
        let t = self.n.map(|x| x.div_ceil(TILE));
        let was = self.live.clone();
        let fast = view::<f32>(&self.fastest);
        for y in 0..t[1] {
            for x in 0..t[0] {
                let i = y * t[0] + x;
                if was[i] && (self.steps == 0 || fast[i] >= 0.0) {
                    for b in y.saturating_sub(1)..(y + 2).min(t[1]) {
                        for a in x.saturating_sub(1)..(x + 2).min(t[0]) {
                            self.live[b * t[0] + a] = true;
                        }
                    }
                }
            }
        }
        let list = view_mut::<u32>(&self.tiles);
        self.count = 0;
        for (i, _) in self.live.iter().enumerate().filter(|l| *l.1) {
            list[self.count] = i as u32;
            self.count += 1;
        }
    }
    /// Go on for `span` seconds. In the last `open` of them the shutter gathers what is seen. `watch` is called every
    /// few steps with the water and the time since the last call.
    pub fn advance(&mut self, span: f64, open: f64, mut watch: impl FnMut(&Self, f64)) -> Result<(), Diagnostic> {
        if open > 0.0 {
            view_mut::<[f32; 2]>(&self.seen).fill([0.0; 2]);
        }
        let (end, open) = (self.time + span, open.min(span));
        let shut = end - open;
        while end - self.time > 1e-9 {
            // Stop where the shutter opens. Then look at least eight times.
            let left = if self.time < shut - 1e-9 { shut - self.time } else { end - self.time };
            let quick = self.fastest().max(1.0) * 1.15 + 0.02;
            let gather = self.time >= shut - 1e-9 && open > 0.0;
            let mut most = REACH * self.cell / quick;
            if gather {
                most = most.min(open / 8.0);
            }
            let all = (left / most).ceil().max(1.0) as usize;
            let steps = all.min(BATCH);
            let dt = left / all as f64;
            self.batch(steps, dt, gather.then_some(dt / open))?;
            self.time += dt * steps as f64;
            self.steps += steps;
            self.wake();
            watch(self, dt * steps as f64);
        }
        Ok(())
    }
    fn fastest(&self) -> f64 {
        if self.steps > 0 {
            return view::<f32>(&self.fastest).iter().fold(0f32, |m, v| m.max(*v)) as f64;
        }
        self.water()
            .iter()
            .map(|a| if a[0] > 0.0 { (9.81 * a[0]).sqrt() + a[1].hypot_(a[2]) / a[0] } else { 0.0 })
            .fold(0.0, f32::max) as f64
    }
    fn batch(&mut self, steps: usize, dt: f64, share: Option<f64>) -> Result<(), Diagnostic> {
        autoreleasepool(|_| {
            if self.count == 0 {
                return Ok(());
            }
            let s = self.settings;
            let mut info = Info {
                n: self.n.map(|x| x as i32),
                across: self.n[0].div_ceil(TILE) as i32,
                stage: 0,
                cell: self.cell as f32,
                dt: dt as f32,
                time: self.time as f32,
                clings: s.clings as f32,
                aerate: s.aerate as f32,
                bubbles: s.bubbles as f32,
                foam: s.foam as f32,
                stir: s.stir as f32,
                eddy: s.eddy as f32,
                renew: s.renew as f32,
                most: s.most as f32,
                whiteness: s.whiteness as f32,
                share: share.unwrap_or(0.0) as f32,
                seed: s.seed,
                mixes: s.mixes as f32,
                uneven: s.uneven as f32,
                clumps: s.clumps as f32,
                gusts: s.gusts as f32,
                gust: s.gust as f32,
                skin: s.skin as f32,
                rim: s.rim as f32,
            };
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let groups = MTLSize { width: self.count, height: 1, depth: 1 };
            let each = MTLSize { width: TILE, height: TILE, depth: 1 };
            // SAFETY: buffers hold a value for every cell or tile, as the kernels expect.
            let run = |k: usize, info: &Info, buffers: &[&Buffer]| unsafe {
                enc.setComputePipelineState(&self.kernels[k]);
                enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<Info>(), 0);
                enc.setBuffer_offset_atIndex(Some(&self.tiles), 0, 1);
                for (i, b) in buffers.iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i + 2);
                }
                if k == 2 {
                    enc.setThreadgroupMemoryLength_atIndex(TILE * TILE * 4, 0);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(groups, each);
            };
            let whole = Info { dt: (dt * steps as f64) as f32, ..info };
            run(
                1,
                &whole,
                &[
                    &self.state[0],
                    &self.moved[0],
                    &self.moved[1],
                    &self.moved[2],
                    &self.moved[3],
                    &self.eddies,
                    &self.ground,
                ],
            );
            self.moved.rotate_left(2);
            for done in 1..=steps {
                for stage in 0..2 {
                    info.stage = stage as i32;
                    let (from, to) = (stage, stage + 1);
                    run(
                        0,
                        &info,
                        &[
                            &self.state[from],
                            &self.foam[from],
                            &self.bed,
                            &self.ground,
                            &self.state[0],
                            &self.foam[0],
                            &self.state[to],
                            &self.foam[to],
                            &self.wet,
                            &self.eddies,
                        ],
                    );
                }
                self.state.swap(0, 2);
                self.foam.swap(0, 2);
                if let Some(b) = &self.source {
                    run(3, &info, &[&self.state[0], b]);
                }
                if share.is_some() {
                    run(
                        4,
                        &Info { dt: (dt * done as f64 - dt * steps as f64) as f32, ..info },
                        &[&self.state[0], &self.foam[0], &self.seen, &self.moved[0], &self.moved[1], &self.ground],
                    );
                }
            }
            run(2, &info, &[&self.state[0], &self.fastest, &self.ground]);
            enc.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if let Some(e) = command.error() {
                return Err(fail("thin water", e.localizedDescription()));
            }
            self.seconds += command.GPUEndTime() - command.GPUStartTime();
            self.peak = self.peak.max(view::<f32>(&self.fastest).iter().fold(0f32, |m, v| m.max(*v)) as f64);
            Ok(())
        })
    }
    /// Depth, depth times speed along x and y, and depth times share of air, of every cell.
    pub fn water(&self) -> &[[f32; 4]] {
        view(&self.state[0])
    }
    pub fn bed(&self) -> &[f32] {
        view(&self.bed)
    }
    pub fn seen(&self) -> Seen<'_> {
        Seen { depth_white: view(&self.seen), wet: view(&self.wet) }
    }
    /// Cubic meters.
    pub fn volume(&self) -> f64 {
        self.water().iter().map(|a| a[0] as f64).sum::<f64>() * self.cell * self.cell
    }
}
// SAFETY of both: the buffers are shared, hold plain numbers, and no command is running while they are used.
fn view<T>(b: &Buffer) -> &[T] {
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<T>(), b.length() / size_of::<T>()) }
}
#[allow(clippy::mut_from_ref)]
fn view_mut<T>(b: &Buffer) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<T>(), b.length() / size_of::<T>()) }
}
