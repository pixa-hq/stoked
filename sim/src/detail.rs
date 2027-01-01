//! Fine smoke on a coarse flow. Pressure and momentum are smooth, so they are solved on
//! the `GpuGas` grid; soot, heat and flame ride that flow on a grid `ratio` times finer,
//! stirred by divergence-free swirls sized by how hard the coarse flow is spinning.
use crate::{
    gas::{Grid, Walls},
    gas_gpu::{GpuGas, copied, sound},
    program::{Moment, Program},
};
use half::f16;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use stoked_core::math::Same;
use stoked_core::{
    Diagnostic,
    rng::{hash_name, uniform_by},
};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Eddies smaller than this many motion cells are smoothed away by the solver itself, so `churn` stands in for them.
const EDDY: f64 = 6.0;
/// The passes of a step, in the order they run.
const ORDER: [&str; 41] = [
    "centers",
    "centers_swell",
    "rouse",
    "renew",
    "carry",
    "weigh",
    "renew_softly",
    "carry_curds",
    "weigh_curds",
    "grow",
    "reach_out",
    "seek",
    "start_list",
    "wake",
    "near_by",
    "weigh_near",
    "forget",
    "move_first",
    "move_second",
    "blend",
    "trace",
    "give",
    "settle",
    "limits",
    "sharpen",
    "check_react_fine",
    "react_fine",
    "trails",
    "lose",
    "strew",
    "due",
    "spare",
    "tally",
    "rank",
    "fill",
    "drop",
    "check_bits",
    "bits",
    "inform",
    "dilute",
    "mark",
];

fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    coarse: [i32; 4],
    fine: [i32; 4],
    origin: [f32; 4],
    v: [f32; 4],
    reach: i32,
    mix: f32,
    settle: f32,
    spread: f32,
    churn: f32,
    eddy: f32,
    most: f32,
    haze: f32,
}

/// What carrying needs besides the smoke: how much of each cell was taken, where each cell's gas comes from, and how
/// much of the flows between cells may pass.
struct Books {
    given: Buffer,
    way: Texture,
    up: Texture,
    down: Texture,
    swell: Texture,
}

pub struct Detail {
    given: [Texture; 3],
    events: Buffer,
    pub fine: Grid,
    ratio: usize,
    /// Strength of the added swirls; 0 leaves only the coarse flow.
    pub swirl: f64,
    /// Carry as before, which makes smoke from nothing: only for shots finished with it. See `move_first`.
    pub old: bool,
    /// Spreading by eddies too small for any grid, in proportion to how hard the flow is spinning; 1 is about natural,
    /// 0 is off.
    pub mix: f64,
    /// Seconds in which the smallest swirls added to new smoke die down, larger ones up to 2.6 times that; 0 keeps
    /// them up.
    pub settle: f64,
    /// Meters per second at which lumps of smoke widen and blend as they age; 0 is off.
    pub spread: f64,
    /// Strength of eddies too small for the motion grid that the gas carries along until they are spent, instead of
    /// `swirl`; 1 is natural, 0 is off.
    pub churn: f64,
    /// Fine dust the small eddies shed, share of the smoke each time they turn over: the haze round an old cloud.
    pub haze: f64,
    /// When set, every pass runs alone and its GPU seconds are added up here.
    pub profile: Option<std::collections::HashMap<String, (f64, u32)>>,
    /// GPU seconds spent so far.
    pub seconds: f64,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    inform: Pipeline,
    reach: Pipeline,
    near: Pipeline,
    far: Buffer,
    start: Pipeline,
    args: Buffer,
    list: Buffer,
    wipe: Buffer,
    wake: Pipeline,
    forget: Pipeline,
    seek: Pipeline,
    held: Buffer,
    awake: Buffer,
    tiles: [usize; 3],
    centers: Pipeline,
    first: Pipeline,
    second: Pipeline,
    react: Pipeline,
    look: Pipeline,
    bits: Pipeline,
    count: usize,
    specks: Buffer,
    trails: Option<Pipeline>,
    left: Buffer,
    fallen: Option<Fallen>,
    renew: Pipeline,
    carry: Pipeline,
    weigh: Pipeline,
    worn_out: Buffer,
    rides: [[Texture; 2]; 2],
    worn: [Texture; 2],
    renew_softly: Pipeline,
    carry_curds: Pipeline,
    weigh_curds: Pipeline,
    curds_out: Buffer,
    curd_rides: [[Texture; 2]; 2],
    curds: [Texture; 2],
    grow: Pipeline,
    dilute: Pipeline,
    mark: Pipeline,
    marks: Texture,
    ages: [Texture; 2],
    fresh: Buffer,
    lay_out: Pipeline,
    refine: Pipeline,
    rouse: Pipeline,
    churns: [Texture; 2],
    hues: [Texture; 2],
    big: Texture,
    noise: Texture,
    now: Texture,
    once: Texture,
    next: Texture,
    blend: Pipeline,
    trace: Pipeline,
    swell: Pipeline,
    give: Pipeline,
    share: Pipeline,
    limits: Pipeline,
    sharpen: Pipeline,
    books: Option<Books>,
    solid: Buffer,
    /// The picture, and whether someone still reads it.
    shown: Buffer,
    tint: Buffer,
    lent: std::sync::Arc<()>,
    faults: Buffer,
    asked: Option<std::sync::Arc<crate::program::Asked>>,
    pending: Vec<Command>,
}

/// What falls out of the smoke; see program_fall.metal.
struct Fallen {
    bodies: Buffer,
    count: usize,
    since: f64,
    kernels: [Pipeline; 8],
    most: usize,
    groups: [usize; 2],
    cells: usize,
    block: usize,
    load: f64,
    step: i32,
    bits: Buffer,
    loads: Buffer,
    owed: Buffer,
    flags: Buffer,
    sums: Buffer,
    before: Buffer,
    ends: Buffer,
}
/// Matches `EngineFall`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FallInfo {
    unit: f32,
    load: f32,
    cells: i32,
    most: i32,
    groups: [i32; 2],
    step: i32,
    block: i32,
    bodies: i32,
    since: f32,
}
/// Something that moves and may lose dust or grit: where it is when the frame begins, its radius, speed, how many like
/// it it stands for, what it is (`PIECE` and so on in program_head.metal), a number of its own and its cubic meters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Body {
    pub p: [f32; 3],
    pub size: f32,
    pub v: [f32; 3],
    pub weight: f32,
    pub kind: f32,
    pub id: f32,
    pub holds: f32,
    pub pad: f32,
}
/// Where the smoke is that `lose` took out, cubic meters at smoke 1: waiting for a speck, carried by one, on the
/// ground, out of the box; and how many specks were born, how many fall now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fell {
    pub waits: f64,
    pub carried: f64,
    pub landed: f64,
    pub gone: f64,
    /// What bodies gave, and what they would have given but for solid things all around.
    pub strewn: f64,
    pub stuck: f64,
    pub born: u64,
    pub falling: usize,
}

/// Curl of smooth random noise on a repeating 64-cube, scaled to unit RMS speed.
pub fn swirls() -> Vec<[f32; 4]> {
    const N: usize = 64;
    let names = ["a", "b", "c"].map(hash_name);
    let at = |x: usize, y: usize, z: usize| (z % N * N + y % N) * N + x % N;
    let mut p: Vec<[f32; 3]> = (0..N * N * N).map(|i| names.map(|k| uniform_by(i as u64, k) as f32 - 0.5)).collect();
    // Two binomial passes per axis: wavelengths of a few texels survive.
    for _ in 0..2 {
        for step in [1, N, N * N] {
            let old = p.clone();
            for (z, y, x) in (0..N).flat_map(|z| (0..N).flat_map(move |y| (0..N).map(move |x| (z, y, x)))) {
                let (d, i) = ([(step == 1) as usize, (step == N) as usize, (step == N * N) as usize], at(x, y, z));
                let (a, b) = (old[at(x + d[0], y + d[1], z + d[2])], old[at(x + N - d[0], y + N - d[1], z + N - d[2])]);
                p[i] = std::array::from_fn(|c| 0.5 * old[i][c] + 0.25 * (a[c] + b[c]));
            }
        }
    }
    let mut v = vec![[0f32; 4]; N * N * N];
    for (z, y, x) in (0..N).flat_map(|z| (0..N).flat_map(move |y| (0..N).map(move |x| (z, y, x)))) {
        let d = |c: usize, a: usize| {
            let e = [(a == 0) as usize, (a == 1) as usize, (a == 2) as usize];
            p[at(x + e[0], y + e[1], z + e[2])][c] - p[at(x + N - e[0], y + N - e[1], z + N - e[2])][c]
        };
        v[at(x, y, z)] = [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1), 0.0];
    }
    let rms = (v.iter().flatten().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    for x in v.iter_mut().flatten() {
        *x /= rms;
    }
    v
}

/// What it takes to draw lumps smaller than the smoke's cells: how far the pattern of small eddies has been carried
/// (two sets, each with its weight), and how fast they turn, for every cell of the motion grid. `curds.metal` turns it
/// into a shift of the smoke.
pub struct Curds {
    pub grid: Grid,
    pub rides: [Vec<[f32; 4]>; 2],
    pub speed: Vec<f32>,
    pub churn: f64,
    pub eddy: f64,
    pub cell: f64,
}
pub const CURDS: &str = include_str!("curds.metal");
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CurdsInfo {
    lo: [f32; 4],
    inv: [f32; 4],
    churn: f32,
    eddy: f32,
    size: f32,
    cell: f32,
}
impl Curds {
    /// As `curds.metal` reads it. The largest curds are those that a grid of cells soon blurs: five cells wide.
    pub fn info(&self) -> CurdsInfo {
        let (o, n) = (self.grid.origin.as_vec3(), self.grid.n.map(|n| 1.0 / (n as f64 * self.grid.h) as f32));
        CurdsInfo {
            lo: [o.x, o.y, o.z, 0.0],
            inv: [n[0], n[1], n[2], 0.0],
            churn: self.churn as f32,
            eddy: self.eddy as f32,
            size: (5.0 * self.cell) as f32,
            cell: self.cell as f32,
        }
    }
}

/// Extinction and glow, then color, for every cell; and the specks alive.
#[derive(Default)]
pub struct Picture {
    pub curds: Option<Curds>,
    pub cells: Laid<[f16; 4]>,
    pub color: Laid<[u8; 4]>,
    pub bits: Vec<Bit>,
}
/// A list that a solver left in the GPU's memory, where the renderer reads it. The processor may use it as a slice, and
/// gets a copy of its own the first time it does. Or one that the processor made.
#[derive(Clone)]
pub struct Laid<T: Copy> {
    n: usize,
    there: Option<(Buffer, std::sync::Arc<()>)>,
    here: std::sync::OnceLock<Vec<T>>,
}
// SAFETY: Metal lets any thread use its buffers, and `Detail` writes no buffer that is lent out.
unsafe impl<T: Copy + Send> Send for Laid<T> {}
unsafe impl<T: Copy + Sync> Sync for Laid<T> {}
impl<T: Copy> Laid<T> {
    /// Where it lies in the GPU's memory, if it does.
    pub fn there(&self) -> Option<&Buffer> {
        self.there.as_ref().map(|t| &t.0)
    }
    /// `n` things in a buffer that nobody writes while a clone of `lent` lives.
    pub(crate) fn lent(n: usize, there: Buffer, lent: std::sync::Arc<()>) -> Self {
        Self { n, there: Some((there, lent)), here: Default::default() }
    }
    /// A list of the processor's, laid into the GPU's memory as if a solver had left it there; for tests.
    pub fn sent(v: &[T]) -> Option<Self> {
        let d = MTLCreateSystemDefaultDevice()?;
        let b = d.newBufferWithLength_options(size_of_val(v).max(16), MTLResourceOptions::StorageModeShared)?;
        // SAFETY: plain numbers, into memory made with that size just now.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), b.contents().as_ptr().cast(), size_of_val(v));
        }
        Some(Self { n: v.len(), there: Some((b, Default::default())), here: Default::default() })
    }
    /// How long it is; needs no copy, nor does `is_empty`.
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}
impl<T: Copy> std::ops::Deref for Laid<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.here.get_or_init(|| match &self.there {
            None => vec![],
            // SAFETY: made by `picture`, which had waited for all that writes it, and nothing does while it is lent
            // out; it holds that many plain numbers.
            Some((b, _)) => unsafe { copied(b, self.n) },
        })
    }
}
impl<T: Copy> From<Vec<T>> for Laid<T> {
    fn from(v: Vec<T>) -> Self {
        Self { n: v.len(), there: None, here: v.into() }
    }
}
impl<T: Copy> Default for Laid<T> {
    fn default() -> Self {
        vec![].into()
    }
}
impl<T: Copy> FromIterator<T> for Laid<T> {
    fn from_iter<I: IntoIterator<Item = T>>(i: I) -> Self {
        i.into_iter().collect::<Vec<T>>().into()
    }
}
impl<T: Copy + Send> rayon::iter::FromParallelIterator<T> for Laid<T> {
    fn from_par_iter<I: rayon::iter::IntoParallelIterator<Item = T>>(i: I) -> Self {
        Vec::from_par_iter(i).into()
    }
}
impl<'a, T: Copy> IntoIterator for &'a Laid<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
/// A lit speck. The fourth numbers are its radius, age and life.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bit {
    pub p: [f32; 4],
    pub v: [f32; 4],
    pub color: [f32; 4],
}

// SAFETY: Metal objects may be used from any thread, and a `Detail` is only ever used by one at a time.
unsafe impl Send for Detail {}

impl Detail {
    /// `walls` are on the fine grid.
    pub fn new(gas: &GpuGas, ratio: usize, walls: &Walls, program: &Program) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(gas, ratio, walls, program))
    }

    fn build(gas: &GpuGas, ratio: usize, walls: &Walls, program: &Program) -> Result<Self, Diagnostic> {
        let g = gas.grid;
        let fine = Grid { n: g.n.map(|x| x * ratio), h: g.h / ratio as f64, origin: g.origin };
        assert_eq!(walls.solid.len(), fine.cells());
        let device = &gas.device;
        let text = include_str!("detail.metal").replacen(
            "using namespace metal;",
            &format!("using namespace metal;\n{CURDS}"),
            1,
        );
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(&text), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let compile = |name: &str| -> Result<Pipeline, Diagnostic> {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            device.newComputePipelineStateWithFunction_error(&f).map_err(|e| fail(name, e.localizedDescription()))
        };
        let texture = |n: [usize; 3], format: MTLPixelFormat| -> Result<Texture, Diagnostic> {
            let t = MTLTextureDescriptor::new();
            t.setTextureType(MTLTextureType::Type3D);
            t.setPixelFormat(format);
            t.setUsage(MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0));
            t.setStorageMode(MTLStorageMode::Shared);
            unsafe {
                t.setWidth(n[0]);
                t.setHeight(n[1]);
                t.setDepth(n[2]);
            }
            device.newTextureWithDescriptor(&t).ok_or_else(|| fail("texture", "out of memory"))
        };
        let buffer = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let region = |n: [usize; 3]| MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: n[0], height: n[1], depth: n[2] },
        };
        let noise = texture([64; 3], MTLPixelFormat::RGBA32Float)?;
        let v = swirls();
        // SAFETY: `v` holds 64^3 texels of 16 bytes, as described.
        unsafe {
            noise.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region([64; 3]),
                0,
                0,
                NonNull::from(v.as_slice()).cast(),
                64 * 16,
                64 * 64 * 16,
            );
        }
        let (now, once, next) = (
            texture(fine.n, MTLPixelFormat::RGBA16Float)?,
            texture(fine.n, MTLPixelFormat::RGBA16Float)?,
            texture(fine.n, MTLPixelFormat::RGBA16Float)?,
        );

        let tiles = fine.n.map(|x| x.div_ceil(8));
        let ride = || texture(g.n, MTLPixelFormat::RGBA32Float);
        let solid = buffer(fine.cells())?;
        // SAFETY: freshly made, one byte per cell, not yet seen by the GPU.
        unsafe { std::slice::from_raw_parts_mut(solid.contents().as_ptr().cast::<u8>(), fine.cells()) }
            .iter_mut()
            .zip(&walls.solid)
            .for_each(|(a, b)| *a = *b as u8);
        let mut d = Self {
            faults: gas.faults.clone(),
            asked: program.asked.clone(),
            given: [program.random.clone(), program.matter.filled.clone(), program.matter.harm.clone()],
            events: program.matter.events.clone(),
            fine,
            old: false,
            books: None,
            blend: compile("blend")?,
            trace: compile("trace")?,
            swell: compile("centers_swell")?,
            give: compile("give")?,
            share: compile("settle")?,
            limits: compile("limits")?,
            sharpen: compile("sharpen")?,
            swirl: 0.35,
            mix: 0.0,
            settle: 0.0,
            spread: 0.0,
            churn: 0.0,
            haze: 0.0,
            seconds: 0.0,
            profile: None,
            queue: gas.queue.clone(),
            inform: compile("inform")?,
            reach: compile("reach_out")?,
            near: compile("near_by")?,
            far: buffer(tiles.iter().product())?,
            start: compile("start_list")?,
            args: buffer(16)?,
            list: buffer(tiles.iter().product::<usize>() * 4)?,
            wipe: buffer(tiles.iter().product())?,
            wake: compile("wake")?,
            forget: compile("forget")?,
            held: buffer(tiles.iter().product::<usize>() * 4)?,
            awake: buffer(tiles.iter().product())?,
            tiles,
            centers: compile("centers")?,
            first: compile("move_first")?,
            second: compile("move_second")?,
            seek: program.seek.clone(),
            react: program.react_fine.clone(),
            look: program.look.clone(),
            bits: program.bits.clone(),
            count: program.count,
            specks: buffer(program.count.max(1) * size_of::<Bit>())?,
            trails: program.trails.clone(),
            fallen: match &program.fall {
                None => None,
                Some(f) => {
                    let groups = [g.cells().div_ceil(4096), f.most.div_ceil(4096)];
                    let all = groups[0] + groups[1];
                    Some(Fallen {
                        bodies: buffer(size_of::<Body>())?,
                        count: 0,
                        since: 0.0,
                        kernels: f.kernels.clone(),
                        most: f.most,
                        groups,
                        cells: g.cells(),
                        block: 1,
                        load: 0.05 * g.h.powi_(3),
                        step: 0,
                        bits: buffer(f.most * size_of::<Bit>())?,
                        loads: buffer(f.most * 16)?,
                        owed: buffer(g.cells() * 64)?,
                        flags: buffer(all * 4096)?,
                        sums: buffer(all * 4)?,
                        before: buffer((all + 2) * 4)?,
                        ends: buffer(16)?,
                    })
                }
            },
            left: buffer(if program.trails.is_some() || program.fall.is_some() { fine.cells() * 8 } else { 8 })?,
            ratio,
            big: texture(g.n, MTLPixelFormat::RGBA32Float)?,
            noise,
            renew: compile("renew")?,
            worn_out: buffer(48)?,
            carry: compile("carry")?,
            weigh: compile("weigh")?,
            rides: [[ride()?, ride()?], [ride()?, ride()?]],
            worn: [ride()?, ride()?],
            renew_softly: compile("renew_softly")?,
            carry_curds: compile("carry_curds")?,
            weigh_curds: compile("weigh_curds")?,
            curds_out: buffer(48)?,
            curd_rides: [[ride()?, ride()?], [ride()?, ride()?]],
            curds: [ride()?, ride()?],
            grow: compile("grow")?,
            dilute: compile("dilute")?,
            mark: compile("mark")?,
            marks: program.marks.clone(),
            ages: [texture(g.n, MTLPixelFormat::R32Float)?, texture(g.n, MTLPixelFormat::R32Float)?],
            fresh: buffer(g.cells() * 4)?,
            lay_out: compile("lay_out")?,
            refine: compile("refine")?,
            rouse: compile("rouse")?,
            churns: [texture(g.n, MTLPixelFormat::RGBA32Float)?, texture(g.n, MTLPixelFormat::RGBA32Float)?],
            hues: [texture(g.n, MTLPixelFormat::RG32Float)?, texture(g.n, MTLPixelFormat::RG32Float)?],
            now,
            once,
            next,
            solid,
            shown: buffer(fine.cells() * 8)?,
            tint: buffer(fine.cells() * 4)?,
            lent: Default::default(),
            pending: vec![],
        };
        d.reset()?;
        Ok(d)
    }

    fn ages_kept(&self) -> bool {
        self.settle > 0.0 || self.spread > 0.0
    }
    /// Wait for all work under way.
    pub fn finish(&mut self) -> Result<(), Diagnostic> {
        for c in self.pending.drain(..) {
            c.waitUntilCompleted();
            if let Some(e) = c.error() {
                return Err(fail("command buffer", e.localizedDescription()));
            }
            self.seconds += c.GPUEndTime() - c.GPUStartTime();
        }
        sound(&self.faults)
    }
    /// Solid cells of the fine grid, for when things move.
    pub fn set_walls(&mut self, walls: &Walls) -> Result<(), Diagnostic> {
        self.finish()?;
        assert_eq!(walls.solid.len(), self.fine.cells());
        // SAFETY: nothing is in flight, and the buffer holds a byte per cell.
        unsafe { std::slice::from_raw_parts_mut(self.solid.contents().as_ptr().cast::<u8>(), self.fine.cells()) }
            .iter_mut()
            .zip(&walls.solid)
            .for_each(|(a, b)| *a = *b as u8);
        Ok(())
    }
    /// Share of the fine tiles visited by the last step.
    pub fn busy(&mut self) -> Result<f64, Diagnostic> {
        self.finish()?;
        // SAFETY: nothing is in flight.
        Ok(unsafe { *self.args.contents().as_ptr().cast::<u32>() } as f64 / self.tiles.iter().product::<usize>() as f64)
    }
    /// Cubic meters of smoke 1 that one speck takes down, about; and the count of what fell. None without `lose`.
    /// It gathers in blocks of the motion grid that hold four times as much where smoke is 1, so that it comes together
    /// soon. Call it before the first step.
    pub fn set_load(&mut self, load: f64) {
        let n = [self.big.width(), self.big.height(), self.big.depth()];
        let Some(f) = &mut self.fallen else { return };
        let h = self.fine.h * self.ratio as f64;
        f.load = load;
        f.block = (((4.0 * load).cbrt_() / h).ceil() as usize).clamp(1, 64);
        f.cells = n.iter().map(|n| n.div_ceil(f.block)).product();
        f.groups[0] = f.cells.div_ceil(4096);
    }
    pub fn loses(&self) -> bool {
        self.fallen.is_some()
    }
    /// What moves in the coming frame, which begins at `since` seconds.
    pub fn set_bodies(&mut self, bodies: &[Body], since: f64) -> Result<(), Diagnostic> {
        self.finish()?;
        let device = self.queue.device();
        let Some(f) = &mut self.fallen else { return Ok(()) };
        let bytes = size_of_val(bodies);
        if f.bodies.length() < bytes {
            f.bodies = device
                .newBufferWithLength_options(bytes * 5 / 4, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))?;
        }
        // SAFETY: nothing is in flight, and there is room.
        unsafe { std::slice::from_raw_parts_mut(f.bodies.contents().as_ptr().cast::<Body>(), bodies.len()) }
            .copy_from_slice(bodies);
        (f.count, f.since) = (bodies.len(), since);
        Ok(())
    }
    pub fn fell(&mut self) -> Result<Option<Fell>, Diagnostic> {
        self.finish()?;
        let Some(f) = &self.fallen else { return Ok(None) };
        let unit = f.load / 65536.0;
        let cells = f.owed.length() / 64;
        // SAFETY: nothing is in flight; the buffers hold sixteen whole numbers a coarse cell, four numbers a speck, and
        // four counts.
        let (owed, loads, ends) = unsafe {
            (copied::<[i32; 16]>(&f.owed, cells), copied::<[f32; 4]>(&f.loads, f.most), copied::<u32>(&f.ends, 4))
        };
        Ok(Some(Fell {
            waits: owed.iter().map(|x| x[8] as f64 * f.load + (x[0] + x[9]) as f64 * unit).sum(),
            born: owed.iter().map(|x| x[7] as u64).sum(),
            carried: loads.iter().map(|x| x[0] as f64).sum(),
            falling: loads.iter().filter(|x| x[0] > 0.0).count(),
            landed: ends[0] as f64 * f.load / 256.0,
            gone: ends[1] as f64 * f.load / 256.0,
            strewn: ends[2] as f64 * f.load / 256.0,
            stuck: ends[3] as f64 * f.load / 256.0,
        }))
    }
    /// Has anything been given off in any cell since the start?
    pub fn used(&mut self) -> Result<bool, Diagnostic> {
        self.finish()?;
        // SAFETY: nothing is in flight; four numbers, the last set by `wake`.
        Ok(unsafe { *self.args.contents().as_ptr().cast::<u32>().add(3) } != 0)
    }
    /// Clean air everywhere.
    pub fn reset(&mut self) -> Result<(), Diagnostic> {
        self.finish()?;
        let n = self.fine.n;
        // SAFETY: nothing is in flight; the buffer is a whole number of u32.
        unsafe { std::slice::from_raw_parts_mut(self.held.contents().as_ptr().cast::<u32>(), self.held.length() / 4) }
            .fill(0);
        // Every tile may hold something: wipe them all on the next two steps.
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.wipe.contents().as_ptr().cast::<u8>(), self.wipe.length()) }
            .fill(2);
        // SAFETY: as above; see `used`.
        unsafe {
            *self.args.contents().as_ptr().cast::<u32>().add(3) = 0;
        }
        // SAFETY: as above.
        if let Some(f) = &mut self.fallen {
            f.step = 0;
            for b in [&f.bits, &f.loads, &f.owed, &f.ends] {
                unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<u8>(), b.length()) }.fill(0);
            }
        }
        // Nor is any tile awake.
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.awake.contents().as_ptr().cast::<u8>(), self.awake.length()) }
            .fill(0);
        // Both sets of swirls start in full.
        // SAFETY: as above; twelve numbers, laid out as `Worn` in detail.metal.
        for b in [&self.worn_out, &self.curds_out] {
            unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<u32>(), 12) }.copy_from_slice(&[
                0,
                0,
                0,
                0,
                0,
                1f32.to_bits(),
                1f32.to_bits(),
                0,
                1f32.to_bits(),
                1f32.to_bits(),
                1,
                1,
            ]);
        }
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.specks.contents().as_ptr().cast::<u8>(), self.specks.length()) }
            .fill(0);
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.left.contents().as_ptr().cast::<u8>(), self.left.length()) }
            .fill(0);
        let c = [self.big.width(), self.big.height(), self.big.depth()];
        let still = vec![[0f32; 4]; c.iter().product()];
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: c[0], height: c[1], depth: c[2] },
        };
        // SAFETY: `still` holds one texel of 16 bytes per coarse cell.
        for t in self.rides.iter().chain(&self.curd_rides).flatten() {
            unsafe {
                t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    all,
                    0,
                    0,
                    NonNull::from(still.as_slice()).cast(),
                    c[0] * 16,
                    c[0] * c[1] * 16,
                );
            }
        }
        // SAFETY: as above; one number of 4 bytes per coarse cell.
        for t in self.ages.iter() {
            unsafe {
                t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    all,
                    0,
                    0,
                    NonNull::from(still.as_slice()).cast(),
                    c[0] * 4,
                    c[0] * c[1] * 4,
                );
            }
        }
        // SAFETY: as above; two numbers per coarse cell.
        for t in &self.hues {
            unsafe {
                t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    all,
                    0,
                    0,
                    NonNull::from(still.as_slice()).cast(),
                    c[0] * 8,
                    c[0] * c[1] * 8,
                );
            }
        }
        // SAFETY: as above; four numbers per coarse cell.
        for t in &self.churns {
            unsafe {
                t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    all,
                    0,
                    0,
                    NonNull::from(still.as_slice()).cast(),
                    c[0] * 16,
                    c[0] * c[1] * 16,
                );
            }
        }
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.fresh.contents().as_ptr().cast::<u8>(), self.fresh.length()) }
            .fill(0);
        let zero = vec![0u64; n[0] * n[1]];
        for z in 0..n[2] {
            let slice = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z },
                size: MTLSize { width: n[0], height: n[1], depth: 1 },
            };
            // SAFETY: `zero` is one slice of eight-byte texels.
            unsafe {
                self.now.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    slice,
                    0,
                    0,
                    NonNull::from(zero.as_slice()).cast(),
                    n[0] * 8,
                    n[0] * n[1] * 8,
                );
            }
        }
        Ok(())
    }

    /// Carry the fine fields through the flow `gas` holds now, then run the program on
    /// them. Returns without waiting for the GPU.
    pub fn step(&mut self, gas: &GpuGas, m: &Moment) -> Result<(), Diagnostic> {
        if !self.old && self.books.is_none() {
            let texture = |n: [usize; 3], format: MTLPixelFormat| -> Result<Texture, Diagnostic> {
                let t = MTLTextureDescriptor::new();
                t.setTextureType(MTLTextureType::Type3D);
                t.setPixelFormat(format);
                t.setStorageMode(MTLStorageMode::Private);
                t.setUsage(MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0));
                unsafe {
                    t.setWidth(n[0]);
                    t.setHeight(n[1]);
                    t.setDepth(n[2]);
                }
                gas.device.newTextureWithDescriptor(&t).ok_or_else(|| fail("texture", "out of memory"))
            };
            self.books = Some(Books {
                given: gas
                    .device
                    .newBufferWithLength_options(self.fine.cells() * 4, MTLResourceOptions::StorageModePrivate)
                    .ok_or_else(|| fail("buffer", "out of memory"))?,
                way: texture(self.fine.n, MTLPixelFormat::RGBA32Float)?,
                up: texture(self.fine.n, MTLPixelFormat::RGBA8Unorm)?,
                down: texture(self.fine.n, MTLPixelFormat::RGBA8Unorm)?,
                swell: texture(gas.grid.n, MTLPixelFormat::R32Float)?,
            });
        }
        autoreleasepool(|_| {
            let (c, f, o) = (gas.grid.n.map(|x| x as i32), self.fine.n.map(|x| x as i32), gas.grid.origin.as_vec3());
            // Swirls add at most half the local speed plus 0.2 m/s; see `flow`. Interpolation needs one cell more.
            let far = (1.5 * gas.max_speed() + 0.2) * 1.75 * m.dt / self.fine.h + 2.0;
            let info = Info {
                coarse: [c[0], c[1], c[2], 0],
                fine: [f[0], f[1], f[2], 0],
                origin: [o.x, o.y, o.z, gas.grid.h as f32],
                v: [m.dt, m.time, self.swirl, self.fine.h].map(|x| x as f32),
                reach: (far / 8.0).ceil() as i32,
                mix: self.mix as f32,
                settle: self.settle as f32,
                spread: self.spread as f32,
                churn: self.churn as f32,
                eddy: (EDDY * gas.grid.h) as f32,
                most: (0.5 * gas.max_speed() + 0.2) as f32,
                haze: self.haze as f32,
            };
            let (mut env, values) = (m.env(gas.grid.origin, gas.grid.n, gas.grid.h, self.ratio), m.values());
            env.ages = self.ages_kept() as i32;
            let tile = MTLSize { width: 8, height: 8, depth: 8 };
            let flat =
                |n: usize| (MTLSize { width: n, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
            let block = |n: [usize; 3]| {
                (MTLSize { width: n[0], height: n[1], depth: n[2] }, MTLSize { width: 8, height: 8, depth: 4 })
            };
            // How many threads: a fixed number, or one group for each listed tile.
            let listed = None;
            let u = &gas.now;
            let place: [(NonNull<std::ffi::c_void>, usize); 1] = [(NonNull::from(&info).cast(), size_of::<Info>())];
            let program: [(NonNull<std::ffi::c_void>, usize); 2] = [
                (NonNull::from(&env).cast(), size_of_val(&env)),
                (NonNull::from(values.as_slice()).cast(), size_of_val(values.as_slice())),
            ];
            // Without `lose` its passes do not run; anything may stand in their places.
            if let Some(f) = &mut self.fallen {
                f.step += 1;
            }
            let (b, none) = (&self.bits, &self.held);
            let (fk, fb, fg, fi) = match &self.fallen {
                None => (
                    [b; 8],
                    [none; 8],
                    [1, 1],
                    FallInfo {
                        unit: 1.0,
                        load: 1.0,
                        cells: 0,
                        most: 0,
                        groups: [0; 2],
                        step: 0,
                        block: 1,
                        bodies: 0,
                        since: 0.0,
                    },
                ),
                Some(f) => (
                    std::array::from_fn(|i| &f.kernels[i]),
                    [&f.bits, &f.loads, &f.owed, &f.flags, &f.sums, &f.before, &f.ends, &f.bodies],
                    f.groups,
                    FallInfo {
                        unit: (f.load / 65536.0) as f32,
                        load: f.load as f32,
                        cells: f.cells as i32,
                        most: f.most as i32,
                        groups: f.groups.map(|x| x as i32),
                        step: f.step,
                        block: f.block as i32,
                        bodies: f.count as i32,
                        since: f.since as f32,
                    },
                ),
            };
            let [falls, loads, owed, flags, sums, before, ends, bodies] = fb;
            let count = fi.bodies.max(1) as usize;
            let falling: [(NonNull<std::ffi::c_void>, usize); 3] =
                [program[0], program[1], (NonNull::from(&fi).cast(), size_of::<FallInfo>())];
            let asked = self.asked.as_deref().filter(|a| a.on());
            let bad = asked.map_or(&self.fresh, |a| &a.bad);
            // The old way has no books, and its passes do not run then.
            let (given, way, up, down, swell) =
                self.books.as_ref().map_or((&self.held, &self.big, &self.big, &self.big, &self.big), |b| {
                    (&b.given, &b.way, &b.up, &b.down, &b.swell)
                });
            let blends = self.mix > 0.0 || self.spread > 0.0;
            let from = if blends { &self.next } else { &self.now };
            let which = [0i32, 1];
            let sets = [0, 1]
                .map(|k| [(NonNull::from(&info).cast(), size_of::<Info>()), (NonNull::from(&which[k]).cast(), 4)]);
            #[allow(clippy::type_complexity)]
            let passes: [(
                &'static str,
                &Pipeline,
                &[(NonNull<std::ffi::c_void>, usize)],
                &[(usize, &Buffer)],
                &[&Texture],
                Option<(MTLSize, MTLSize)>,
            ); 43] = [
                (
                    "centers",
                    &self.centers,
                    &place,
                    &[(1, &u[0]), (2, &u[1]), (3, &u[2])],
                    &[&self.big],
                    Some(block(gas.grid.n)),
                ),
                (
                    "centers_swell",
                    &self.swell,
                    &place,
                    &[(1, &u[0]), (2, &u[1]), (3, &u[2])],
                    &[&self.big, swell],
                    Some(block(gas.grid.n)),
                ),
                (
                    "reach_out",
                    &self.reach,
                    &place,
                    &[(2, &self.held), (9, &self.far)],
                    &[&self.big],
                    Some((
                        MTLSize { width: 4 * self.tiles[0], height: 4 * self.tiles[1], depth: 4 * self.tiles[2] },
                        MTLSize { width: 4, height: 4, depth: 4 },
                    )),
                ),
                ("start_list", &self.start, &place, &[(6, &self.args)], &[], Some(flat(1))),
                (
                    "wake",
                    &self.wake,
                    &place,
                    &[
                        (2, &self.held),
                        (3, &self.awake),
                        (5, &gas.made),
                        (6, &self.args),
                        (7, &self.list),
                        (8, &self.wipe),
                        (9, &self.far),
                    ],
                    &[],
                    Some(block(self.tiles)),
                ),
                ("near_by", &self.near, &place, &[(3, &self.awake), (9, &self.far)], &[], Some(block(self.tiles))),
                ("forget", &self.forget, &place, &[(2, &self.held)], &[], Some(flat(self.tiles.iter().product()))),
                (
                    "move_first",
                    &self.first,
                    &place,
                    &[(3, &self.awake), (7, &self.list)],
                    &[&self.big, &self.noise, &self.now, &self.once],
                    listed,
                ),
                (
                    "move_second",
                    &self.second,
                    &place,
                    &[(2, &self.solid), (3, &self.awake), (7, &self.list), (9, &self.faults)],
                    &[&self.big, &self.noise, &self.now, &self.once, &self.next],
                    listed,
                ),
                (
                    "react_fine",
                    &self.react,
                    &program,
                    &[(2, &self.solid), (3, &self.awake), (4, &self.held), (7, &self.list), (8, &self.fresh)],
                    &[&self.big, &self.next],
                    listed,
                ),
                (
                    "trails",
                    self.trails.as_ref().unwrap_or(&self.bits),
                    &program,
                    &[(2, &self.solid), (3, &self.awake), (4, &self.held), (5, &self.left), (7, &self.list)],
                    &[&self.next],
                    listed,
                ),
                (
                    "bits",
                    &self.bits,
                    &program,
                    &[(2, &self.specks), (3, &self.events), (4, &self.left), (5, &self.held)],
                    &[&self.big],
                    Some(flat(self.count)),
                ),
                (
                    "inform",
                    &self.inform,
                    &place,
                    &[(1, &u[3]), (2, &u[4]), (3, &u[5]), (4, &self.faults), (8, &self.wipe), (9, &gas.omega)],
                    &[&self.next],
                    Some(block(gas.grid.n)),
                ),
                ("renew", &self.renew, &place, &[(1, &self.worn_out)], &[], Some(flat(1))),
                (
                    "carry",
                    &self.carry,
                    &place,
                    &[(1, &self.worn_out)],
                    &[&self.big, &self.rides[0][0], &self.rides[1][0], &self.rides[0][1], &self.rides[1][1]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "weigh",
                    &self.weigh,
                    &place,
                    &[(1, &self.worn_out), (2, &u[3]), (3, &u[4]), (4, &u[5]), (9, &self.far)],
                    &[&self.big, &self.rides[0][1], &self.rides[1][1], &self.worn[0], &self.worn[1]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "weigh_near",
                    &self.weigh,
                    &place,
                    &[(1, &self.worn_out), (2, &u[3]), (3, &u[4]), (4, &u[5]), (9, &self.far)],
                    &[&self.big, &self.rides[0][1], &self.rides[1][1], &self.worn[0], &self.worn[1]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "grow",
                    &self.grow,
                    &place,
                    &[(1, &u[3])],
                    &[&self.big, &self.ages[0], &self.ages[1]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "dilute",
                    &self.dilute,
                    &place,
                    &[(1, &u[3]), (2, &self.fresh)],
                    &[&self.ages[1], &self.ages[0]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "mark",
                    &self.mark,
                    &place,
                    &[(1, &gas.omega)],
                    &[&self.ages[0], &self.marks],
                    Some(block(gas.grid.n)),
                ),
                (
                    "rouse",
                    &self.rouse,
                    &place,
                    &[(1, &u[3]), (2, &gas.solid), (3, &self.faults)],
                    &[&self.big, &self.churns[0], &self.churns[1], &self.now, &self.hues[0], &self.hues[1]],
                    Some(block(gas.grid.n)),
                ),
                ("renew_softly", &self.renew_softly, &place, &[(1, &self.curds_out)], &[], Some(flat(1))),
                (
                    "carry_curds",
                    &self.carry_curds,
                    &sets[0],
                    &[(2, &self.curds_out)],
                    &[&self.big, &self.curd_rides[0][0], &self.curd_rides[0][1], &self.noise],
                    Some(block(gas.grid.n)),
                ),
                (
                    "carry_curds",
                    &self.carry_curds,
                    &sets[1],
                    &[(2, &self.curds_out)],
                    &[&self.big, &self.curd_rides[1][0], &self.curd_rides[1][1], &self.noise],
                    Some(block(gas.grid.n)),
                ),
                (
                    "weigh_curds",
                    &self.weigh_curds,
                    &sets[0],
                    &[(2, &self.curds_out), (3, &u[3])],
                    &[&self.big, &self.curd_rides[0][1], &self.curds[0]],
                    Some(block(gas.grid.n)),
                ),
                (
                    "weigh_curds",
                    &self.weigh_curds,
                    &sets[1],
                    &[(2, &self.curds_out), (3, &u[3])],
                    &[&self.big, &self.curd_rides[1][1], &self.curds[1]],
                    Some(block(gas.grid.n)),
                ),
                // The same bindings as `react_fine` and `bits`, but the counts are all they write.
                (
                    "check_react_fine",
                    asked.map_or(&self.react, |a| &a.react_fine),
                    &program,
                    &[(2, &self.solid), (3, &self.awake), (7, &self.list), (8, bad)],
                    &[&self.big, &self.next],
                    listed,
                ),
                (
                    "check_bits",
                    asked.map_or(&self.bits, |a| &a.bits),
                    &program,
                    &[(2, &self.specks), (3, &self.events), (4, bad)],
                    &[&self.big],
                    Some(flat(self.count)),
                ),
                (
                    "blend",
                    &self.blend,
                    &place,
                    &[(2, &self.solid), (3, &self.awake), (7, &self.list)],
                    &[&self.big, &self.now, &self.next],
                    listed,
                ),
                (
                    "trace",
                    &self.trace,
                    &place,
                    &[(1, given), (2, &self.solid), (3, &self.awake), (7, &self.list)],
                    &[&self.big, &self.noise, way],
                    listed,
                ),
                (
                    "give",
                    &self.give,
                    &place,
                    &[(1, given), (2, &self.solid), (3, &self.awake), (7, &self.list)],
                    &[way],
                    listed,
                ),
                (
                    "settle",
                    &self.share,
                    &place,
                    &[(1, given), (2, &self.solid), (3, &self.awake), (7, &self.list), (9, &self.faults)],
                    &[from, way, &self.once, swell],
                    listed,
                ),
                (
                    "limits",
                    &self.limits,
                    &place,
                    &[(2, &self.solid), (3, &self.awake), (7, &self.list)],
                    &[from, &self.once, way, up, down],
                    listed,
                ),
                (
                    "sharpen",
                    &self.sharpen,
                    &place,
                    &[(2, &self.solid), (3, &self.awake), (7, &self.list)],
                    &[&self.once, way, up, down, &self.next],
                    listed,
                ),
                (
                    "seek",
                    &self.seek,
                    &program,
                    &[(2, &self.solid), (3, &self.awake), (4, &gas.made)],
                    &[&self.big],
                    Some(block(gas.grid.n)),
                ),
                (
                    "lose",
                    fk[0],
                    &falling,
                    &[(3, &self.awake), (4, owed), (5, &self.solid), (7, &self.list)],
                    &[&self.big, &self.next],
                    listed,
                ),
                (
                    "strew",
                    fk[7],
                    &falling,
                    &[(3, &self.solid), (4, owed), (5, &self.left), (7, bodies), (8, &self.held), (9, ends)],
                    &[&self.big],
                    Some(flat(count)),
                ),
                ("due", fk[1], &falling, &[(4, owed), (8, flags)], &[], Some(flat(fg[0] * 4096))),
                ("spare", fk[2], &falling, &[(3, loads), (8, flags)], &[], Some(flat(fg[1] * 4096))),
                ("tally", fk[3], &falling, &[(8, flags), (9, sums)], &[], Some(flat(fg[0] + fg[1]))),
                ("rank", fk[4], &falling, &[(9, sums), (10, before)], &[], Some(flat(1))),
                (
                    "fill",
                    fk[5],
                    &falling,
                    &[(3, loads), (4, owed), (5, falls), (8, flags), (10, before)],
                    &[],
                    Some(flat(fg[0] * 4096)),
                ),
                (
                    "drop",
                    fk[6],
                    &falling,
                    &[(3, loads), (4, &self.left), (5, &self.held), (7, &self.solid), (8, ends), (9, falls)],
                    &[&self.big],
                    Some(flat(fg[1] * 4096)),
                ),
            ];
            let launch = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, p: usize| {
                let (_, kernel, bytes, buffers, textures, size) = &passes[p];
                enc.setComputePipelineState(kernel);
                // SAFETY: slots 5 to 7 are the program's random numbers and the pieces; the other kernels ignore them.
                for (i, t) in self.given.iter().enumerate() {
                    unsafe {
                        enc.setTexture_atIndex(Some(t), 5 + i);
                    }
                }
                // SAFETY: slots 8 and 9 are the carried swirls, for the passes that move things.
                for (i, t) in self.worn.iter().enumerate() {
                    unsafe {
                        enc.setTexture_atIndex(Some(t), 8 + i);
                    }
                }
                // SAFETY: slot 10 is how old the smoke is, for the passes that ask.
                unsafe {
                    enc.setTexture_atIndex(Some(&self.ages[1]), 10);
                }
                // SAFETY: slot 11 is how fast the small eddies turn, for the passes that ask.
                unsafe {
                    enc.setTexture_atIndex(Some(&self.churns[1]), 11);
                }
                // SAFETY: the values outlive the call, and each kernel's bindings match its signature.
                unsafe {
                    for (i, (at, len)) in bytes.iter().enumerate() {
                        enc.setBytes_length_atIndex(*at, *len, i);
                    }
                    for (i, b) in buffers.iter() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, *i);
                    }
                    for (i, t) in textures.iter().enumerate() {
                        enc.setTexture_atIndex(Some(t), i);
                    }
                    match size {
                        Some((n, group)) => enc.dispatchThreads_threadsPerThreadgroup(*n, *group),
                        None => enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &self.args, 0, tile,
                        ),
                    }
                }
            };
            let runs = |name: &str| match name {
                "centers" | "move_first" | "move_second" => self.old,
                "centers_swell" | "trace" | "give" | "settle" | "limits" | "sharpen" => !self.old,
                "blend" => !self.old && blends,
                "renew" | "carry" => self.swirl > 0.0 || self.churn > 0.0,
                // With `churn` the curds ask at once, and everywhere.
                "weigh" => self.churn > 0.0,
                "near_by" | "weigh_near" => self.swirl > 0.0 && self.churn <= 0.0,
                "rouse" | "renew_softly" | "carry_curds" | "weigh_curds" => self.churn > 0.0,
                "grow" | "dilute" => self.ages_kept(),
                "mark" => self.marks.width() > 1,
                "trails" => self.trails.is_some(),
                "bits" => self.count > 0,
                "check_bits" => asked.is_some() && self.count > 0,
                "check_react_fine" => asked.is_some(),
                "lose" | "strew" | "due" | "spare" | "tally" | "rank" | "fill" | "drop" => self.fallen.is_some(),
                _ => true,
            };
            let wanted: Vec<usize> = ORDER
                .iter()
                .filter(|name| runs(name))
                .flat_map(|name| (0..passes.len()).filter(|p| passes[*p].0 == *name))
                .collect();
            for group in if self.profile.is_some() {
                wanted.iter().map(std::slice::from_ref).collect::<Vec<_>>()
            } else {
                vec![&wanted[..]]
            } {
                let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                for p in group {
                    launch(&enc, *p);
                }
                enc.endEncoding();
                command.commit();
                if let Some(times) = &mut self.profile {
                    command.waitUntilCompleted();
                    let e = times.entry(passes[group[0]].0.into()).or_insert((0.0, 0));
                    e.0 += command.GPUEndTime() - command.GPUStartTime();
                    e.1 += 1;
                } else {
                    self.pending.push(command);
                }
            }
            std::mem::swap(&mut self.now, &mut self.next);
            for r in self.rides.iter_mut().chain(&mut self.curd_rides) {
                r.swap(0, 1);
            }
            self.churns.swap(0, 1);
            self.hues.swap(0, 1);
            Ok(())
        })
    }

    /// Extinction per meter on a grid `times` finer, with the curds in it: for renderers that cannot add them. Call it
    /// right after `picture`. None without `churn`.
    pub fn refined(&mut self, picture: &Picture, times: usize) -> Result<Option<Vec<f16>>, Diagnostic> {
        let Some(curds) = &picture.curds else { return Ok(None) };
        self.finish()?;
        autoreleasepool(|_| {
            let (n, info) = (self.fine.n, curds.info());
            let shape = [n[0] as i32, n[1] as i32, n[2] as i32, times as i32];
            let t = MTLTextureDescriptor::new();
            t.setTextureType(MTLTextureType::Type3D);
            t.setPixelFormat(MTLPixelFormat::R16Float);
            t.setUsage(MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0));
            t.setStorageMode(MTLStorageMode::Private);
            unsafe {
                t.setWidth(n[0]);
                t.setHeight(n[1]);
                t.setDepth(n[2]);
            }
            let device = self.queue.device();
            let gas = device.newTextureWithDescriptor(&t).ok_or_else(|| fail("texture", "out of memory"))?;
            let area = n[0] * times * n[1] * times;
            let slice = device
                .newBufferWithLength_options(area * n[2] * times * 2, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))?;
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            // SAFETY: every binding matches its kernel, and each slice stays within the buffer.
            unsafe {
                enc.setComputePipelineState(&self.lay_out);
                enc.setBytes_length_atIndex(NonNull::from(&shape).cast(), 16, 0);
                enc.setBuffer_offset_atIndex(Some(&self.shown), 0, 1);
                enc.setTexture_atIndex(Some(&gas), 0);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: n[0], height: n[1], depth: n[2] },
                    MTLSize { width: 8, height: 8, depth: 4 },
                );
                enc.setComputePipelineState(&self.refine);
                enc.setBytes_length_atIndex(NonNull::from(&info).cast(), size_of::<CurdsInfo>(), 1);
                for (i, t) in [&self.churns[0], &self.curds[0], &self.curds[1], &self.noise].into_iter().enumerate() {
                    enc.setTexture_atIndex(Some(t), 1 + i);
                }
                for z in 0..n[2] * times {
                    let k = z as i32;
                    enc.setBytes_length_atIndex(NonNull::from(&k).cast(), 4, 2);
                    enc.setBuffer_offset_atIndex(Some(&slice), z * area * 2, 3);
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize { width: n[0] * times, height: n[1] * times, depth: 1 },
                        MTLSize { width: 32, height: 8, depth: 1 },
                    );
                }
            }
            enc.endEncoding();
            command.commit();
            self.pending.push(command);
            self.finish()?;
            // SAFETY: the GPU is done; the buffer holds one half float per cell.
            Ok(Some(unsafe { copied(&slice, area * n[2] * times) }))
        })
    }
    /// Buffers for the next picture: other ones if someone still reads the last.
    fn anew(&mut self) -> Result<(), Diagnostic> {
        if std::sync::Arc::strong_count(&self.lent) == 1 {
            return Ok(());
        }
        let device = self.queue.device();
        let n = self.fine.cells();
        let buffer = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        (self.shown, self.tint, self.lent) = (buffer(n * 8)?, buffer(n * 4)?, Default::default());
        Ok(())
    }
    /// Extinction and glow (red, green, blue) per meter, and smoke color, for every fine cell, x fastest. Waits for the
    /// GPU. It stays in the GPU's memory.
    pub fn picture(&mut self, gas: &GpuGas, m: &Moment) -> Result<Picture, Diagnostic> {
        self.anew()?;
        autoreleasepool(|_| {
            let (mut env, values) = (m.env(gas.grid.origin, gas.grid.n, gas.grid.h, self.ratio), m.values());
            env.ages = self.ages_kept() as i32;
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let n = self.fine.n;
            unsafe {
                enc.setComputePipelineState(&self.look);
                for (i, t) in self.given.iter().enumerate() {
                    enc.setTexture_atIndex(Some(t), 5 + i);
                }
                enc.setBytes_length_atIndex(NonNull::from(&env).cast(), size_of_val(&env), 0);
                enc.setBytes_length_atIndex(NonNull::from(values.as_slice()).cast(), size_of_val(values.as_slice()), 1);
                enc.setBuffer_offset_atIndex(Some(&self.shown), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&self.tint), 0, 3);
                enc.setTexture_atIndex(Some(&self.now), 0);
                enc.setTexture_atIndex(Some(&self.ages[0]), 10);
                enc.setTexture_atIndex(Some(&self.churns[0]), 11);
                enc.setTexture_atIndex(Some(&self.hues[0]), 12);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: n[0], height: n[1], depth: n[2] },
                MTLSize { width: 8, height: 8, depth: 4 },
            );
            if let Some(a) = self.asked.as_ref().filter(|a| a.on()) {
                enc.setComputePipelineState(&a.look);
                // SAFETY: the same places as `look`, but the counts are all it writes.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&a.bad), 0, 2);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: n[0], height: n[1], depth: n[2] },
                    MTLSize { width: 8, height: 8, depth: 4 },
                );
            }
            enc.endEncoding();
            command.commit();
            self.pending.push(command);
            self.finish()?;
            let n = self.fine.cells();
            let curds = (self.churn > 0.0).then(|| {
                let g = gas.grid;
                let mut both = vec![[0f32; 4]; g.cells()];
                let mut rides = [vec![[0f32; 4]; g.cells()], vec![[0f32; 4]; g.cells()]];
                let all = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: g.n[0], height: g.n[1], depth: g.n[2] },
                };
                let read = |t: &Texture, to: NonNull<std::ffi::c_void>, wide: usize| {
                    // SAFETY: nothing is in flight, and `to` has room for `wide` bytes per motion cell.
                    unsafe {
                        t.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                            to,
                            g.n[0] * wide,
                            g.n[0] * g.n[1] * wide,
                            all,
                            0,
                            0,
                        );
                    }
                };
                read(&self.churns[0], NonNull::from(both.as_mut_slice()).cast(), 16);
                let speed = both.iter().map(|x| x[0]).collect();
                for (t, to) in self.curds.iter().zip(&mut rides) {
                    read(t, NonNull::from(to.as_mut_slice()).cast(), 16);
                }
                Curds { grid: g, rides, speed, churn: self.churn, eddy: EDDY * g.h, cell: self.fine.h }
            });
            // SAFETY: every command that writes these buffers has finished; both hold plain numbers.
            Ok(unsafe {
                Picture {
                    curds,
                    cells: Laid { n, there: Some((self.shown.clone(), self.lent.clone())), here: Default::default() },
                    color: Laid { n, there: Some((self.tint.clone(), self.lent.clone())), here: Default::default() },
                    bits: {
                        let mut b = copied::<Bit>(&self.specks, self.count);
                        b.retain(|b| b.v[3] < b.color[3]);
                        b
                    },
                }
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::DVec3;
    use stoked_core::math::Same;
    /// One bad cell in the fine smoke ends the run, though `max` and the program would both have made it 0.
    #[test]
    fn a_bad_fine_cell_is_not_hidden() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(0, 0, 2), 0.7); } void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        for (mix, spoil) in [(0.0, false), (1.0, false), (0.0, true), (1.0, true)] {
            let g = Grid { n: [16, 16, 16], h: 0.25, origin: DVec3::new(-2.0, -2.0, 0.0) };
            let fine = Grid { n: [32; 3], h: 0.125, origin: g.origin };
            let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &program).unwrap();
            d.mix = mix;
            let mut end = None;
            for i in 0..6 {
                let m = Moment { time: (i + 1) as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
                if i == 3 && spoil {
                    d.finish().unwrap();
                    let bad = [f16::NAN; 4];
                    // SAFETY: nothing is in flight; one texel of 8 bytes in the middle of the smoke.
                    unsafe {
                        d.now.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                            MTLRegion {
                                origin: MTLOrigin { x: 16, y: 16, z: 16 },
                                size: MTLSize { width: 1, height: 1, depth: 1 },
                            },
                            0,
                            0,
                            NonNull::from(&bad).cast(),
                            8,
                            8,
                        );
                    }
                }
                gas.set_moment(&m);
                end = gas
                    .step(&Default::default(), 0.01, 1e-3)
                    .and_then(|_| d.step(&gas, &m))
                    .and_then(|_| d.picture(&gas, &m).map(|_| ()))
                    .err();
                if end.is_some() {
                    break;
                }
            }
            println!("mix {mix}, spoiled {spoil}: {:?}", end.as_ref().map(|e| &e.code));
            assert_eq!(end.map(|e| e.code.to_string()), spoil.then(|| "NOT_A_NUMBER".to_string()));
        }
    }
    /// Totals of smoke, heat, flame and dye in the fine cells, and the lowest and highest of any.
    fn amounts(d: &mut Detail) -> ([f64; 4], f64, f64) {
        d.finish().unwrap();
        let n = d.fine.n;
        let mut x = vec![[f16::ZERO; 4]; d.fine.cells()];
        let all = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: n[0], height: n[1], depth: n[2] },
        };
        // SAFETY: nothing is in flight; room for one texel of 8 bytes per cell.
        unsafe {
            d.now.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                NonNull::from(x.as_mut_slice()).cast(),
                n[0] * 8,
                n[0] * n[1] * 8,
                all,
                0,
                0,
            );
        }
        let each = || x.iter().flatten().map(|v| v.to_f64());
        (
            [0, 1, 2, 3].map(|c| x.iter().map(|v| v[c].to_f64()).sum()),
            each().fold(f64::INFINITY, f64::min),
            each().fold(0.0, f64::max),
        )
    }
    /// Wind moves smoke, heat, flame and dye about and makes none of them, takes none away, and leaves no cell thicker
    /// than the thickest was: with and without small eddies, with mixing, and against a wall.
    #[test]
    fn carrying_keeps_every_amount() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) { g.smoke = 2 * ball(at.p, float3(0), 1.2); g.heat = 0.5 * g.smoke; g.flame = 0.25 * g.smoke; g.dye = g.smoke; } }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { if (at.time < 0.4) v = 4 * turbulence(at.p, 0, 1.5); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let grid = Grid { n: [64; 3], h: 0.25, origin: DVec3::splat(-8.0) };
        let fine = Grid { n: [128; 3], h: 0.125, origin: grid.origin };
        let mut bad = vec![];
        for (name, churn, mix, spread, wall, old) in [
            ("the old way", 1.0, 0.0, 0.0, false, true),
            ("plain", 0.0, 0.0, 0.0, false, false),
            ("churn", 1.0, 0.0, 0.0, false, false),
            ("mix", 0.0, 1.0, 0.0, false, false),
            ("spread", 0.0, 0.0, 0.3, false, false),
            ("churn and a wall", 1.0, 0.0, 0.0, true, false),
        ] {
            let walls = |g: &Grid| {
                let mut w = Walls::none(g);
                if wall {
                    for (i, s) in w.solid.iter_mut().enumerate() {
                        let p = g.center(g.cell(i));
                        *s = p.x > 1.5 && p.x < 2.5 && p.y.abs() < 3.0;
                    }
                }
                w
            };
            let mut gas = GpuGas::new(grid, &walls(&grid)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &walls(&fine), &program).unwrap();
            (d.swirl, d.churn, d.mix, d.spread, d.old) = (0.0, churn, mix, spread, old);
            let mut start = [0.0; 4];
            for i in 1..=600 {
                let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                if ![1, 40, 100, 300, 600].contains(&i) {
                    continue;
                }
                let (all, low, high) = amounts(&mut d);
                if i == 1 {
                    start = all;
                }
                let share = [0, 1, 2, 3].map(|c| all[c] / start[c]);
                println!("steps: {name}, {i}: {share:.4?} of the start, {low:.4} to {high:.4}");
                if share.iter().any(|x| (x - 1.0).abs() > 0.005) || low < 0.0 || high > 2.0 {
                    bad.push((name, i));
                }
            }
        }
        assert!(
            bad.iter().any(|b| b.0 == "the old way"),
            "the old way makes smoke: if this does not see it, it sees nothing"
        );
        assert!(bad.iter().all(|b| b.0 == "the old way"), "{bad:?}");
    }
    /// Gas that swells keeps its shares and fills more room: smoke in the middle of swelling smoke does not get
    /// thinner, and grows by just what was let out.
    #[test]
    fn swelling_gas_keeps_its_shares() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(0), 2.0); if (at.time > 0.105 && at.time < 0.305) g.expand += 3 * ball(at.p, float3(0), 1.0); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let grid = Grid { n: [32; 3], h: 0.25, origin: DVec3::splat(-4.0) };
        let fine = Grid { n: [64; 3], h: 0.125, origin: grid.origin };
        let mut gas = GpuGas::new(grid, &Walls::none(&grid)).unwrap();
        let program = Program::compile(&gas, code, &[], 0, false).unwrap();
        gas.set_program(&program);
        let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &program).unwrap();
        d.swirl = 0.0;
        let (mut before, mut let_out) = (0.0, 0.0);
        for i in 1..=60 {
            let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
            gas.set_moment(&m);
            gas.step(&crate::gas::Params::default(), 0.01, 1e-4).unwrap();
            d.step(&gas, &m).unwrap();
            let (all, _, _) = amounts(&mut d);
            if i == 10 {
                before = all[0];
            }
            // Air driven out wherever smoke is, times the smoke there, in fine cells.
            let (x, n) = (gas.read(), grid.n);
            if i > 10 {
                for c in 0..grid.cells() {
                    let p = grid.cell(c);
                    let of = |a: usize, on: bool| {
                        let m = grid.face_n(a);
                        let mut q = p;
                        q[a] += on as usize;
                        x.u[a][(q[2] * m[1] + q[1]) * m[0] + q[0]]
                    };
                    if (0..3).all(|a| p[a] > n[a] / 4 && p[a] < 3 * n[a] / 4) {
                        let_out += [0, 1, 2].map(|a| of(a, true) - of(a, false)).iter().sum::<f64>() / grid.h
                            * 0.01
                            * 8.0
                            * x.soot[c];
                    }
                }
            }
        }
        let (all, _, high) = amounts(&mut d);
        let mid = {
            let p =
                d.picture(&gas, &Moment { time: 0.6, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] }).unwrap();
            p.cells[fine.at([32; 3])][0].to_f64()
        };
        println!(
            "steps: swelling: {before:.0} of smoke grew by {:.1}, {:.1} was let out; the middle holds {mid:.3}, the most is {high:.3}",
            all[0] - before,
            let_out
        );
        assert!(
            let_out > 0.05 * before && (all[0] - before - let_out).abs() < 0.005 * before && mid > 1.95 && high <= 2.0
        );
    }
    /// Smoke goes as far as the wind blows, creeping air and blasts alike, near the origin and far from it: in even
    /// wind, and as the front of gas that swells against a wall.
    #[test]
    fn smoke_goes_as_far_as_the_wind() {
        let look = "void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let blow = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(P.off - 1, 0, 0), 1.2); } void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = float3(P.speed, 0, 0); }";
        let swell = "void react(thread Gas &g, Point at, constant Params &P) { if (at.p.x < -3) { g.smoke = max(g.smoke, 1.0f); g.expand += P.speed; } } void push(thread float3 &v, Gas g, Point at, constant Params &P) {}";
        let mut bad = vec![];
        for (old, speed, off, front) in [true, false].into_iter().flat_map(|old| {
            [(0.0101f32, 0.0), (0.1, 0.0), (0.6, 0.0), (2.4, 0.0), (0.0101, 3000.0), (143.3, 0.0)]
                .into_iter()
                .flat_map(move |(speed, off)| [false, true].map(|front| (old, speed, off, front)))
        }) {
            // A blast crosses the box in a few steps; no front is that fast, and the front's program stands at the
            // origin.
            if front && (speed > 100.0 || off > 0.0) {
                continue;
            }
            let last = if speed > 100.0 { 3 } else { 101 };
            let grid = Grid { n: [32, 16, 16], h: 0.25, origin: DVec3::new(-4.0 + off, -2.0, -2.0) };
            let fine = Grid { n: [64, 32, 32], h: 0.125, origin: grid.origin };
            let walls = |g: &Grid| Walls { open: [!front, true, false, false, false, false], ..Walls::none(g) };
            let mut gas = GpuGas::new(grid, &walls(&grid)).unwrap();
            let program = Program::compile(
                &gas,
                &format!("{}{look}", if front { swell } else { blow }),
                &["speed", "off"],
                0,
                false,
            )
            .unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &walls(&fine), &program).unwrap();
            (d.swirl, d.old) = (0.0, old);
            let (mut at, mut blown) = (vec![], 0.0);
            for i in 1..=last {
                let m = Moment {
                    time: i as f64 * 0.01,
                    dt: 0.01,
                    frame: 1.0,
                    params: vec![speed, off as f32],
                    color: [1.0; 3],
                };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-4).unwrap();
                d.step(&gas, &m).unwrap();
                if i > 1 {
                    let x = gas.read();
                    let n = grid.face_n(0);
                    blown += 0.01 * x.u[0][(8 * n[1] + 8) * n[0] + 8];
                }
                if i == 1 || i == last {
                    let p = d.picture(&gas, &m).unwrap();
                    let (mut all, mut far) = (0.0, 0.0);
                    for (i, c) in p.cells.iter().enumerate() {
                        let s = c[0].to_f64();
                        all += s;
                        far += s * (fine.center(fine.cell(i)).x - off);
                    }
                    at.push(if front { all * fine.h.powi_(3) / 16.0 } else { far / all });
                }
            }
            let gone = at[1] - at[0];
            println!(
                "steps: {} {} {speed}, {off} m away: gone {gone:.4} m, blown {blown:.4} m",
                if old { "old" } else { "new" },
                if front { "front, swelling at" } else { "ball, wind of" }
            );
            if !old && (gone / blown - 1.0).abs() > if front { 0.04 } else { 0.01 } {
                bad.push((front, speed, gone, blown));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }
    /// A ball carried once round comes back as sharp as it left.
    #[test]
    fn a_ball_carried_round_stays_sharp() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(3, 0, 0), 1.2); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = 2.0943951 * float3(-at.p.y, at.p.x, 0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let grid = Grid { n: [64; 3], h: 0.25, origin: DVec3::splat(-8.0) };
        let fine = Grid { n: [128; 3], h: 0.125, origin: grid.origin };
        // Total and sum of squares against the start, and how much of it is in the wrong place.
        let [old, new] = [true, false].map(|old| {
            let mut gas = GpuGas::new(grid, &Walls::none(&grid)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &program).unwrap();
            (d.swirl, d.old) = (0.0, old);
            let mut start = vec![];
            for i in 1..=301 {
                let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                if i == 1 {
                    start = d.picture(&gas, &m).unwrap().cells.iter().map(|c| c[0].to_f64()).collect::<Vec<_>>();
                }
                if i == 301 {
                    let x: Vec<f64> = d.picture(&gas, &m).unwrap().cells.iter().map(|c| c[0].to_f64()).collect();
                    let sum = |v: &[f64], p: i32| v.iter().map(|a| a.powi_(p)).sum::<f64>();
                    return [
                        sum(&x, 1) / sum(&start, 1),
                        sum(&x, 2) / sum(&start, 2),
                        x.iter().zip(&start).map(|(a, b)| (a - b).abs()).sum::<f64>() / sum(&start, 1),
                    ];
                }
            }
            unreachable!()
        });
        println!("steps: once round, total, squares, difference: old {old:.3?}, new {new:.3?}");
        assert!(
            (new[0] - 1.0).abs() < 0.005 && new[1] >= old[1] && new[1] < 1.0 && new[2] < 0.5 * old[2],
            "old {old:?}, new {new:?}"
        );
    }
    /// Rough air spreads smoke outward without making or losing any; still air leaves it alone.
    #[test]
    fn smoke_spreads_where_the_air_is_rough() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(0, 0, 2), 0.7); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = P.turn * float3(-at.p.y, at.p.x, 0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        // Total, and mean squared distance from the middle.
        let run = |turn: f32, mix: f64| {
            let grid = Grid { n: [16; 3], h: 0.25, origin: DVec3::new(-2.0, -2.0, 0.0) };
            let fine = Grid { n: [32; 3], h: 0.125, origin: grid.origin };
            let open = [true; 6];
            let mut gas = GpuGas::new(grid, &Walls { open, ..Walls::none(&grid) }).unwrap();
            let program = Program::compile(&gas, code, &["turn"], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls { open, ..Walls::none(&fine) }, &program).unwrap();
            (d.swirl, d.mix) = (0.0, mix);
            let m =
                |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![turn], color: [1.0; 3] };
            for i in 1..40 {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let p = d.picture(&gas, &m(40)).unwrap();
            let (mut all, mut wide) = (0.0, 0.0);
            for (i, c) in p.cells.iter().enumerate() {
                let s = c[0].to_f64();
                all += s;
                wide += s * (fine.center(fine.cell(i)) - DVec3::Z * 2.0).length_squared();
            }
            (all, wide / all)
        };
        let ((a, still), (b, still_mixed), (c, rough), (e, rough_mixed)) =
            (run(0.0, 0.0), run(0.0, 2.0), run(4.0, 0.0), run(4.0, 2.0));
        println!("{a} {still}, {b} {still_mixed}, {c} {rough}, {e} {rough_mixed}");
        assert!((still_mixed / still - 1.0).abs() < 0.01, "still air: {still} became {still_mixed}");
        assert!(rough_mixed > 1.1 * rough, "rough air: {rough} became {rough_mixed}");
        // Moving smoke through a grid changes its total a little by itself. Spreading must not add to that.
        assert!(
            (b / a - 1.0).abs() < 0.01 && (e - a).abs() <= (c - a).abs() + 0.01 * a,
            "smoke was made or lost: {a} {b}, {c} {e}"
        );
    }
    /// Smoke knows how long ago it was let out, new smoke makes it younger, a lump widens at the speed asked for, and
    /// swirls die down.
    #[test]
    fn smoke_grows_old() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015 || P.more > 0) g.smoke += (at.time < 0.015 ? 2 : 2 * P.more * at.dt) * ball(at.p, float3(0, 0, 2), 0.8); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = P.turn * float3(-at.p.y, at.p.x, 0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; l.glow = float3(g.age * g.smoke, 0, 0); }";
        // Mean age, mean squared distance from the middle, and the picture.
        let run = |turn: f32, more: f32, swirl: f64, settle: f64, spread: f64| {
            let grid = Grid { n: [16; 3], h: 0.25, origin: DVec3::new(-2.0, -2.0, 0.0) };
            let fine = Grid { n: [32; 3], h: 0.125, origin: grid.origin };
            let open = [true; 6];
            let mut gas = GpuGas::new(grid, &Walls { open, ..Walls::none(&grid) }).unwrap();
            let program = Program::compile(&gas, code, &["turn", "more"], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls { open, ..Walls::none(&fine) }, &program).unwrap();
            (d.swirl, d.settle, d.spread) = (swirl, settle, spread);
            let m = |i: usize| Moment {
                time: i as f64 * 0.01,
                dt: 0.01,
                frame: 1.0,
                params: vec![turn, more],
                color: [1.0; 3],
            };
            for i in 1..=101 {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let p = d.picture(&gas, &m(101)).unwrap();
            let (mut all, mut old, mut wide) = (0.0, 0.0, 0.0);
            for (i, c) in p.cells.iter().enumerate() {
                let s = c[0].to_f64();
                all += s;
                old += c[1].to_f64();
                wide += s * (fine.center(fine.cell(i)) - DVec3::Z * 2.0).length_squared();
            }
            (old / all, wide / all, p.cells.iter().map(|c| c[0].to_f64()).collect::<Vec<_>>())
        };
        let (age, still, _) = run(0.0, 0.0, 0.0, 1.0, 0.0);
        assert!((age - 1.0).abs() < 0.03, "after a second the smoke says {age}");
        // As much again, evenly over the second: half is a second old, the other half on average half a second.
        let fed = run(0.0, 1.0, 0.0, 1.0, 0.0).0;
        assert!((fed - 0.75).abs() < 0.05, "fed smoke says {fed}, not 0.75");
        // Each axis gains (speed * time)^2.
        let gain = run(0.0, 0.0, 0.0, 0.0, 0.3).1 - still;
        assert!((gain / (3.0 * 0.3 * 0.3) - 1.0).abs() < 0.15, "widened by {gain}, not 0.27");
        let away = |settle: f64| {
            let (a, b) = (run(4.0, 0.0, 1.0, settle, 0.0).2, run(4.0, 0.0, 0.0, 0.0, 0.0).2);
            a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f64>()
        };
        let (kept, died) = (away(0.0), away(0.1));
        assert!(died < 0.6 * kept, "swirls did not die down: {died} of {kept}");
    }
    /// Small eddies take their strength from shear, keep it when the shear is over, and spend it at the pace turbulence
    /// does: 1 / speed grows evenly. The finer density for Blender holds as much smoke as the coarse one.
    #[test]
    fn churn_outlives_the_wind_that_made_it() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(0, 0, 2), 1.2); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = at.time < P.until ? float3(5 * (at.p.z - 2), 0, 0) : float3(0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let run = |churn: f64, until: f32, steps: usize| {
            let grid = Grid { n: [16; 3], h: 0.25, origin: DVec3::new(-2.0, -2.0, 0.0) };
            let fine = Grid { n: [32; 3], h: 0.125, origin: grid.origin };
            let open = [true; 6];
            let mut gas = GpuGas::new(grid, &Walls { open, ..Walls::none(&grid) }).unwrap();
            let program = Program::compile(&gas, code, &["until"], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls { open, ..Walls::none(&fine) }, &program).unwrap();
            (d.swirl, d.churn) = (0.0, churn);
            let m =
                |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![until], color: [1.0; 3] };
            for i in 1..=steps {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let p = d.picture(&gas, &m(steps)).unwrap();
            let fine = d.refined(&p, 2).unwrap().map(|x| x.iter().map(|x| x.to_f64()).sum::<f64>() / 8.0);
            let middle = p.curds.as_ref().map(|c| c.speed[c.grid.at([8; 3])] as f64);
            (middle, p.cells.iter().map(|c| c[0].to_f64()).sum::<f64>(), fine)
        };
        let (off, _, none) = run(0.0, 0.5, 60);
        assert!(off.is_none() && none.is_none());
        let still = run(1.0, 0.0, 60).0.unwrap();
        assert!(still < 0.01, "still air churns at {still} m/s");
        let (a, _, _) = run(1.0, 0.5, 60);
        let (b, all, fine) = run(1.0, 0.5, 160);
        let (a, b, fine) = (a.unwrap(), b.unwrap(), fine.unwrap());
        println!("{a} m/s, a second later {b}; {all} of smoke, {fine} in the finer grid");
        assert!(a > 0.3 && b < a, "{a} then {b}");
        let pace = (1.0 / b - 1.0 / a) * EDDY * 0.25 / 0.465;
        assert!((pace - 1.0).abs() < 0.02, "lost at {pace} times the pace of turbulence");
        assert!((fine / all - 1.0).abs() < 0.03, "{all} became {fine}");
    }
    /// What a program gives off, and what it lets fade, does not hang on how short the steps are. With the last digit
    /// cut off in every step a source of two seconds would give 11% less in 32 steps a frame than in 4.
    #[test]
    fn short_steps_lose_no_smoke() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 1.001) g.smoke += (0.5 + 0.1 * at.p.x) * at.dt; else g.smoke *= exp(-0.5 * at.dt); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = 0; } void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let run = |steps: usize| {
            let grid = Grid { n: [16; 3], h: 0.25, origin: DVec3::ZERO };
            let fine = Grid { n: [32; 3], h: 0.125, origin: grid.origin };
            let mut gas = GpuGas::new(grid, &Walls::none(&grid)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &program).unwrap();
            d.swirl = 0.0;
            let mut out = vec![];
            for i in 1..=2 * steps {
                let m = Moment {
                    time: i as f64 / steps as f64,
                    dt: 1.0 / steps as f64,
                    frame: 1.0,
                    params: vec![],
                    color: [1.0; 3],
                };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), m.dt, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                if i % steps == 0 {
                    out.push(d.picture(&gas, &m).unwrap().cells.iter().map(|c| c[0].to_f64()).sum::<f64>() / 32768.0);
                }
            }
            out
        };
        let all = [32, 96, 384, 768].map(run);
        println!("given off in a second, and left after one of fading: {all:.4?}");
        for a in &all {
            assert!((a[0] / 0.7 - 1.0).abs() < 0.01 && (a[1] / a[0] / (-0.5f64).exp_() - 1.0).abs() < 0.01, "{all:?}");
        }
    }
    /// Eddies left alone slow down. `billows` loosen the step that carries motion, which can feed them instead;
    /// `steady` and `keen` do not.
    #[test]
    fn steady_motion_dies_down() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { g.smoke = 1; }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { if (at.time < 0.045) v = 3 * turbulence(at.p, 0, 1.5); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let run = |steady: bool, keen: bool, steps: usize| {
            let grid = Grid { n: [32; 3], h: 0.25, origin: DVec3::new(-4.0, -4.0, -4.0) };
            let mut gas = GpuGas::new(grid, &Walls::none(&grid)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            for i in 1..=steps {
                gas.set_moment(&Moment {
                    time: i as f64 * 0.02,
                    dt: 0.02,
                    frame: 1.0,
                    params: vec![],
                    color: [1.0; 3],
                });
                gas.step(
                    &crate::gas::Params {
                        billows: 1e-6,
                        billow_size: 1.5,
                        steady,
                        keen,
                        calm: crate::gas::CALM,
                        ..Default::default()
                    },
                    0.02,
                    1e-4,
                )
                .unwrap();
            }
            let x = gas.read();
            (x.u.iter().flatten().map(|v| v * v).sum::<f64>() / grid.cells() as f64).sqrt()
        };
        let [a, b, c] = [2, 50, 200].map(|n| run(true, false, n));
        let loose = [2, 50, 200].map(|n| run(false, false, n));
        let keen = [2, 50, 200].map(|n| run(false, true, n));
        println!("steady {a} {b} {c}, loose {loose:?}, keen {keen:?}");
        assert!(a > 0.5 && b < a && c < b && c < loose[2], "{a} {b} {c}, loose {loose:?}");
        assert!(keen[1] < keen[0] && keen[2] < keen[1] && keen[2] > c, "keen {keen:?} against {a} {b} {c}");
    }
    /// A round eddy four cells wide drifts with the wind, which is where the grid takes most from small ones. `keen`
    /// must take at most two thirds of what the plain step does, and never add any.
    #[test]
    fn small_eddies_ride_on_the_wind() {
        let (h, dt, speed, drift) = (1.28, 1.0 / 90.0, 6.0, 10.0);
        let code = format!("void react(thread Gas &g, Point at, constant Params &P) {{ g.smoke = 1; }} void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = 0; }}
            void push(thread float3 &v, Gas g, Point at, constant Params &P) {{ if (at.time < {:.6}) {{ float2 q = (at.p.xz - float2(33.2, 40.7)) / 2.56; float s = {speed:.3} * exp(0.5 * (1 - dot(q, q))); v = float3({drift:.3} - q.y * s, 0, q.x * s); }} }}", 1.5 * dt);
        let run = |keen: bool| {
            let grid = Grid { n: [96, 16, 64], h, origin: DVec3::ZERO };
            let walls = Walls { open: [true, true, false, false, false, false], ..Walls::none(&grid) };
            let mut gas = GpuGas::new(grid, &walls).unwrap();
            let program = Program::compile(&gas, &code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let (mut gone, mut e) = (0.0, vec![]);
            for i in 1..=181 {
                gas.set_moment(&Moment { time: i as f64 * dt, dt, frame: 1.0, params: vec![], color: [1.0; 3] });
                gas.step(
                    &crate::gas::Params { steady: true, keen, calm: crate::gas::CALM, ..Default::default() },
                    dt,
                    1e-3,
                )
                .unwrap();
                if (i - 1) % 90 != 0 {
                    continue;
                }
                // Air that comes in from outside is still, so the stream slows. Every slice across it carries the same,
                // which is taken off.
                let x = gas.read();
                let mean = x.u[0].iter().sum::<f64>() / x.u[0].len() as f64;
                let mid = (33.2 + gone) / h;
                let mut sum = 0.0;
                for axis in 0..3 {
                    let m = grid.face_n(axis);
                    for (k, v) in x.u[axis].iter().enumerate() {
                        if ((k % m[0]) as f64 - mid).abs() < 12.8 {
                            let v = v - if axis == 0 { mean } else { 0.0 };
                            sum += v * v;
                        }
                    }
                }
                e.push(sum);
                gone += mean * 90.0 * dt;
            }
            [e[1] / e[0], e[2] / e[0]]
        };
        let (plain, keen) = (run(false), run(true));
        println!("energy left after 1 and 2 s: plain {plain:?}, keen {keen:?}");
        assert!(
            1.0 - keen[0] < 0.67 * (1.0 - plain[0]) && keen[1] < keen[0] && keen[0] < 1.0,
            "plain {plain:?}, keen {keen:?}"
        );
    }
    /// Fine dust: once the wind stops, the cloud gets a soft rim. Without `haze` the picture has none of it, it adds no
    /// smoke, and it does not outlast the smoke.
    #[test]
    fn haze_grows_round_an_old_cloud_and_goes_with_it() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(0, 0, 2), 0.8); if (at.time > P.gone) g.smoke = 0; }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = at.time < 0.4 ? float3(5 * (at.p.z - 2), 0, 0) : float3(0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        // All that is drawn, and how much of it is thin.
        let run = |haze: f64, gone: f32, steps: usize| {
            let grid = Grid { n: [24; 3], h: 0.25, origin: DVec3::new(-3.0, -3.0, -1.0) };
            let fine = Grid { n: [48; 3], h: 0.125, origin: grid.origin };
            let open = [true; 6];
            let mut gas = GpuGas::new(grid, &Walls { open, ..Walls::none(&grid) }).unwrap();
            let program = Program::compile(&gas, code, &["gone"], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls { open, ..Walls::none(&fine) }, &program).unwrap();
            (d.swirl, d.churn, d.haze) = (0.0, 1.0, haze);
            let m =
                |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![gone], color: [1.0; 3] };
            for i in 1..=steps {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let cells: Vec<f64> = d.picture(&gas, &m(steps)).unwrap().cells.iter().map(|c| c[0].to_f64()).collect();
            (cells.iter().sum::<f64>(), cells.iter().filter(|x| (0.004..0.1).contains(*x)).count())
        };
        let (clean, dusty) = (run(0.0, 99.0, 300), run(0.5, 99.0, 300));
        println!("off {clean:?}, on {dusty:?}");
        assert!(dusty.1 as f64 > 1.3 * clean.1 as f64 && (dusty.0 / clean.0 - 1.0).abs() < 0.05, "{clean:?} {dusty:?}");
        let (at_once, later) = (run(0.5, 3.0, 303).0, run(0.5, 3.0, 1500).0);
        println!("smoke gone: {at_once}, then {later}");
        assert!(later < 0.3 * at_once.max(1e-9), "haze hangs on: {at_once} then {later}");
    }
    /// Haze is made out of lumps, not added to them: they fade as the cloud ages, all the smoke stays, and still air
    /// wears nothing down.
    #[test]
    fn lumps_fade_into_haze() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 1 + 0.9 * sin(9 * at.p.x) * sin(9 * at.p.y) * sin(9 * at.p.z); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = at.time < 0.4 ? float3(P.wind * (at.p.z - 2), 0, 0) : float3(0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        // All the smoke, and how lumpy it is in the middle.
        let run = |haze: f64, wind: f32, steps: usize| {
            let grid = Grid { n: [24; 3], h: 0.25, origin: DVec3::new(-3.0, -3.0, -1.0) };
            let fine = Grid { n: [96; 3], h: 0.0625, origin: grid.origin };
            let mut gas = GpuGas::new(grid, &Walls::none(&grid)).unwrap();
            let program = Program::compile(&gas, code, &["wind"], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 4, &Walls::none(&fine), &program).unwrap();
            (d.swirl, d.churn, d.haze) = (0.0, 1.0, haze);
            let m =
                |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![wind], color: [1.0; 3] };
            for i in 1..=steps {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let cells = d.picture(&gas, &m(steps)).unwrap().cells;
            // Against the mean of blocks half a meter wide: the shape of the whole is no lump.
            let mut blocks = vec![(0.0, 0.0); 216];
            for i in 0..fine.cells() {
                let c = fine.cell(i);
                if c.iter().all(|c| (24..72).contains(c)) {
                    let b = c.map(|c| (c - 24) / 8);
                    let x = cells[i][0].to_f64();
                    let b = &mut blocks[(b[2] * 6 + b[1]) * 6 + b[0]];
                    b.0 += x / 512.0;
                    b.1 += x * x / 512.0;
                }
            }
            (
                cells.iter().map(|c| c[0].to_f64()).sum::<f64>() / fine.cells() as f64,
                (blocks.iter().map(|b| b.1 - b.0 * b.0).sum::<f64>() / 216.0).sqrt(),
            )
        };
        let (off, soon, late, still) = (run(0.0, 8.0, 250), run(1.0, 8.0, 60), run(1.0, 8.0, 250), run(1.0, 0.0, 250));
        let calm = run(0.0, 0.0, 250);
        println!("mean, lumps: without {off:?}, with {late:?}, soon {soon:?}; still air {still:?}, without {calm:?}");
        assert!(late.1 < 0.5 * off.1 && late.1 < soon.1, "lumps stay: {late:?} against {off:?}");
        assert!((late.0 / off.0 - 1.0).abs() < 0.05, "smoke made or lost: {late:?} against {off:?}");
        assert!((still.1 / calm.1 - 1.0).abs() < 0.02, "still air wears lumps down: {still:?} against {calm:?}");
    }
    /// A closed wall one cell thick keeps haze on its own side.
    #[test]
    fn haze_does_not_pass_walls() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(-0.5, 0, 2), 0.8) * step(at.p.x, 0.5f); }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = at.time < 0.4 ? float3(0, 5 * (at.p.z - 2), 0) : float3(0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        let run = |wall: bool| {
            let grid = Grid { n: [24; 3], h: 0.25, origin: DVec3::new(-3.0, -3.0, -1.0) };
            let fine = Grid { n: [48; 3], h: 0.125, origin: grid.origin };
            let walls = |g: &Grid| {
                let mut w = Walls { open: [true; 6], ..Walls::none(g) };
                if wall {
                    for i in 0..g.cells() {
                        w.solid[i] = (0.5..0.75).contains(&g.center(g.cell(i)).x);
                    }
                }
                w
            };
            let mut gas = GpuGas::new(grid, &walls(&grid)).unwrap();
            let program = Program::compile(&gas, code, &[], 0, false).unwrap();
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &walls(&fine), &program).unwrap();
            (d.swirl, d.churn, d.haze) = (0.0, 1.0, 1.0);
            let m = |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
            for i in 1..=300 {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let cells = d.picture(&gas, &m(300)).unwrap().cells;
            (0..fine.cells()).filter(|i| fine.center(fine.cell(*i)).x > 0.75).map(|i| cells[i][0].to_f64()).sum::<f64>()
        };
        let (open, closed) = (run(false), run(true));
        println!("beyond the wall: {closed}, without one {open}");
        assert!(open > 1.0 && closed < 0.01 * open, "{closed} got through, {open} without a wall");
    }
    /// `push` lifts dyed smoke once it is half a second old: only a program that keeps marks sees either, and then at
    /// the right time.
    #[test]
    fn push_sees_dye_and_age_when_asked() {
        let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) { g.smoke += 2 * ball(at.p, float3(0, 0, 1), 0.7); g.dye += P.dyed * g.smoke; } }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = g.age > 0.5 && g.dye > 0.5 * g.smoke && g.smoke > 0.01 ? float3(0, 0, 1) : float3(0); }
            void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
        // Mean height of the smoke after so many steps of 0.01 s.
        let run = |marks: bool, dyed: f32, steps: usize| {
            let grid = Grid { n: [16; 3], h: 0.25, origin: DVec3::new(-2.0, -2.0, 0.0) };
            let fine = Grid { n: [32; 3], h: 0.125, origin: grid.origin };
            let open = [true; 6];
            let mut gas = GpuGas::new(grid, &Walls { open, ..Walls::none(&grid) }).unwrap();
            let mut program = Program::compile(&gas, code, &["dyed"], 0, false).unwrap();
            if marks {
                program.keep_marks(&gas).unwrap();
            }
            gas.set_program(&program);
            let mut d = Detail::new(&gas, 2, &Walls { open, ..Walls::none(&fine) }, &program).unwrap();
            (d.swirl, d.settle) = (0.0, 1.0);
            let m =
                |i: usize| Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![dyed], color: [1.0; 3] };
            for i in 1..=steps {
                gas.set_moment(&m(i));
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m(i)).unwrap();
            }
            let p = d.picture(&gas, &m(steps)).unwrap();
            let (all, up) =
                p.cells.iter().enumerate().fold((0.0, 0.0), |a, (i, c)| {
                    (a.0 + c[0].to_f64(), a.1 + c[0].to_f64() * fine.center(fine.cell(i)).z)
                });
            up / all
        };
        let start = run(true, 1.0, 2);
        let (young, old, plain, blind) =
            (run(true, 1.0, 48), run(true, 1.0, 130), run(true, 0.0, 130), run(false, 1.0, 130));
        println!("start {start:.3}, young {young:.3}, old {old:.3}, not dyed {plain:.3}, without marks {blind:.3}");
        assert!(
            [young, plain, blind].iter().all(|x| (x - start).abs() < 0.01) && old > start + 0.2,
            "{start} {young} {old} {plain} {blind}"
        );
    }
    /// A source narrower than a coarse cell, between the middles of the coarse cells, gives all it says from its first
    /// step on; and one that no fine cell sees is known to have given nothing.
    #[test]
    fn a_source_narrower_than_a_coarse_cell_is_found() {
        let g = Grid { n: [16; 3], h: 0.25, origin: DVec3::ZERO };
        for (ratio, wide, old) in [(2, 0.1, false), (4, 0.05, false), (4, 0.05, true), (4, 0.02, false)] {
            let fine = Grid { n: [16 * ratio; 3], h: g.h / ratio as f64, origin: g.origin };
            // A thread from z 1 to 3 round the middle of the fine cell nearest to the corner of four coarse ones; the
            // last is thinner than the way to any middle.
            let x = 2.0 + if wide > 0.03 { 0.5 * fine.h } else { 0.0 };
            let code = format!("{}void react(thread Gas &g, Point at, constant Params &P) {{ if (at.time > 0.025 && at.p.z > 1 && at.p.z < 3 && length(at.p.xy - float2({x:.5})) < {wide:.3}) g.smoke += 100 * at.dt; }}
                void push(thread float3 &v, Gas g, Point at, constant Params &P) {{}} void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = g.smoke; }}", if old { "\n#define ENGINE_CUT\n" } else { "" });
            let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
            let p = Program::compile(&gas, &code, &[], 0, false).unwrap();
            gas.set_program(&p);
            let mut d = Detail::new(&gas, ratio, &Walls::none(&fine), &p).unwrap();
            (d.swirl, d.old) = (0.0, old);
            let cells = (0..fine.cells())
                .filter(|i| {
                    let c = fine.center(fine.cell(*i));
                    c.z > 1.0 && c.z < 3.0 && (c.x - x).hypot(c.y - x) < wide
                })
                .count() as f64;
            let mut before = 0.0;
            for i in 1..=16 {
                let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                let (all, want) = (amounts(&mut d).0[0], cells * (i as f64 - 2.0).max(0.0));
                // Found at most eight steps late; from then on it gives all it should.
                let least = cells * (i as f64 - 10.0).max(0.0);
                let grown = all - before;
                before = all;
                assert!(
                    all >= 0.998 * least && all <= 1.002 * want,
                    "ratio {ratio}, {wide} m, step {i}: {all}, not from {least} to {want}"
                );
                assert!(
                    i < 12 || (grown - cells).abs() <= 0.02 * cells,
                    "ratio {ratio}, {wide} m, step {i}: {grown} more, not {cells}"
                );
                if i > 10 {
                    assert_eq!(d.used().unwrap(), want > 0.0);
                }
            }
            assert_eq!(cells > 0.0, wide > 0.03);
        }
    }
    /// What falls out of smoke stays the same amount: in the air, waiting, carried, on the ground. It goes down, the
    /// same way every time, and with too few specks it waits.
    #[test]
    fn what_falls_out_of_smoke_is_not_lost() {
        let code = |rate: &str| {
            "void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.015) { g.smoke = 2 * ball(at.p, float3(8, 8, 12), 2.0); g.dye = 0.5 * g.smoke; } }
            void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }
            Loss lose(Parent w, Point at, constant Params &P) { return Loss{0, w.kind == SMOKE ? RATE * w.holds : 0.0f, 0.0005, 6, 0}; }".replace("RATE", rate)
        };
        let g = Grid { n: [32; 3], h: 0.5, origin: DVec3::ZERO };
        let fine = Grid { n: [64; 3], h: 0.25, origin: DVec3::ZERO };
        let walls = |g: &Grid| Walls { open: [true, true, true, true, false, true], ..Walls::none(g) };
        let play = |most: usize, rate: &str| {
            let mut gas = GpuGas::new(g, &walls(&g)).unwrap();
            let p = Program::compile_with(&gas, &code(rate), &[], 0, most, false).unwrap();
            gas.set_program(&p);
            let mut d = Detail::new(&gas, 2, &walls(&fine), &p).unwrap();
            d.swirl = 0.0;
            d.set_load(0.02);
            let mut told = vec![];
            let mut m = Moment::default();
            let mut start = 0.0;
            for i in 1..=240 {
                m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                if i != 1 && i % 60 != 0 {
                    continue;
                }
                let air = amounts(&mut d).0;
                let f = d.fell().unwrap().unwrap();
                let room = fine.h.powi_(3);
                // What trails left in this step joins the air in the next.
                // SAFETY: `fell` waited for the GPU; two whole numbers a fine cell.
                let left =
                    unsafe { copied::<[u32; 2]>(&d.left, fine.cells()) }.iter().map(|x| x[0] as f64).sum::<f64>()
                        / 65536.0;
                let all = (air[0] + left) * room + f.waits + f.carried + f.landed + f.gone;
                if i == 1 {
                    start = all;
                }
                println!("most {most}, step {i}: {all:.4} of {start:.4}; in the air {:.4}, {f:?}", air[0] * room);
                assert!((all / start - 1.0).abs() < 0.005, "{all} for {start}");
                told.push((air[0], air[3], f));
            }
            // Weighed by their loads, the specks are as large and give back over as many meters as the program says:
            // also where a cell loses next to nothing in a step.
            let f = d.fallen.as_ref().unwrap();
            // SAFETY: `fell` above waited for the GPU.
            let (bits, loads) = unsafe { (copied::<Bit>(&f.bits, most), copied::<[f32; 4]>(&f.loads, most)) };
            let mut sum = [0.0; 3];
            for (b, l) in bits.iter().zip(&loads).filter(|x| x.1[0] > 0.0) {
                let w = l[3] as f64;
                sum = [sum[0] + w, sum[1] + w * b.p[3] as f64, sum[2] + w * l[1] as f64];
            }
            let (size, back) = (sum[1] / sum[0], sum[2] / sum[0]);
            println!("lost {rate} a second: {size:.6} m, given back over {back:.3} m");
            assert!((size / 0.0005 - 1.0).abs() < 0.05 && (back / 6.0 - 1.0).abs() < 0.05, "{size} {back}");
            (told, d.picture(&gas, &m).unwrap())
        };
        let ((a, x), (b, y)) = (play(20000, "1.5f"), play(20000, "1.5f"));
        play(20000, "0.02f");
        assert!(
            x.cells.iter().zip(&y.cells).all(|(p, q)| p.map(|v| v.to_bits()) == q.map(|v| v.to_bits()))
                && x.bits.iter().zip(&y.bits).all(|(p, q)| p.p.map(f32::to_bits) == q.p.map(f32::to_bits)),
            "twice, not the same"
        );
        assert_eq!(a.last().unwrap().2.born, b.last().unwrap().2.born);
        // Half is dyed, and stays so.
        assert!((a.last().unwrap().1 / a.last().unwrap().0 - 0.5).abs() < 0.02);
        let low =
            x.cells.iter().enumerate().filter(|(i, _)| fine.cell(*i)[2] < 32).map(|(_, c)| c[0].to_f64()).sum::<f64>();
        let all = x.cells.iter().map(|c| c[0].to_f64()).sum::<f64>();
        println!("{:.3} of the smoke is below 8 m, where none was", low / all);
        assert!(low > 0.2 * all);
        let few = play(50, "1.5f").0;
        assert!(few.iter().all(|f| f.2.falling <= 50) && few[2].2.waits > 2.0 * a[2].2.waits);
    }
    /// Far too few specks for tiny loads: an account waits with hundreds of them, longer than the whole numbers of one
    /// step could count. Nothing is lost, and what goes at last goes as far as it should.
    #[test]
    fn a_long_wait_forgets_nothing() {
        let g = Grid { n: [16; 3], h: 0.5, origin: DVec3::ZERO };
        let fine = Grid { n: [32; 3], h: 0.25, origin: DVec3::ZERO };
        let (size, back) = (0.02, 1000.0);
        let code = format!("void react(thread Gas &g, Point at, constant Params &P) {{ if (at.time < 0.015) g.smoke = 2 * ball(at.p, float3(4, 4, 4), 2.0); }}
            void push(thread float3 &v, Gas g, Point at, constant Params &P) {{}} void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = g.smoke; }}
            Loss lose(Parent w, Point at, constant Params &P) {{ return Loss{{0, w.kind == SMOKE ? 3 * w.holds : 0.0f, {size:.3}, {back:.1}, 0}}; }}");
        let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
        let p = Program::compile_with(&gas, &code, &[], 0, 20, false).unwrap();
        gas.set_program(&p);
        let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &p).unwrap();
        d.swirl = 0.0;
        d.set_load(0.0002);
        let (mut start, mut long, mut late) = (0.0, 0.0f64, 0);
        for i in 1..=100 {
            let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: 1.0, params: vec![], color: [1.0; 3] };
            gas.set_moment(&m);
            gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
            d.step(&gas, &m).unwrap();
            if i > 1 && i % 5 != 0 {
                continue;
            }
            let (air, f, room) = (amounts(&mut d).0[0], d.fell().unwrap().unwrap(), fine.h.powi_(3));
            // SAFETY: `fell` waited for the GPU.
            let (left, bits, loads) = unsafe {
                let of = d.fallen.as_ref().unwrap();
                (
                    copied::<[u32; 2]>(&d.left, fine.cells()),
                    copied::<Bit>(&of.bits, 20),
                    copied::<[f32; 4]>(&of.loads, 20),
                )
            };
            let all = (air + left.iter().map(|x| x[0] as f64).sum::<f64>() / 65536.0) * room
                + f.waits
                + f.carried
                + f.landed
                + f.gone;
            if i == 1 {
                start = all;
            }
            assert!((all / start - 1.0).abs() < 0.005, "step {i}: {all} of {start}");
            for (b, l) in bits.iter().zip(&loads).filter(|x| x.1[0] > 0.0) {
                long = long.max(l[3] as f64 / 0.0002);
                if l[3] > 0.0002 * 131.0 {
                    late += 1;
                }
                assert!(
                    (b.p[3] as f64 / size - 1.0).abs() < 0.05 && (l[1] as f64 / back - 1.0).abs() < 0.05,
                    "step {i}: {} m and {} m in a speck of {} loads",
                    b.p[3],
                    l[1],
                    l[3] / 0.0002
                );
            }
        }
        println!("the largest speck carried {long:.0} loads, {late} times more than 131");
        assert!(late > 0);
    }
    /// One speck crossing the box must leave what it says for each meter, on its path and nowhere else, however fast it
    /// goes.
    #[test]
    fn a_flying_speck_leaves_its_smoke_behind() {
        let g = Grid { n: [32; 3], h: 1.0, origin: DVec3::ZERO };
        let fine = Grid { n: [64; 3], h: 0.5, origin: DVec3::ZERO };
        let walls = |g: &Grid| Walls { open: [true, true, true, true, false, true], ..Walls::none(g) };
        for speed in [5.0, 60.0] {
            let mut gas = GpuGas::new(g, &walls(&g)).unwrap();
            let code = format!("void react(thread Gas &g, Point at, constant Params &P) {{}}
                void push(thread float3 &v, Gas g, Point at, constant Params &P) {{}}
                void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = g.smoke; l.glow = float3(g.dye, 0, 0); }}
                bool shed(thread Bit &b, uint i, Point at, constant Params &P) {{ if (at.time > 0.015) return false; b.p = float3(4, 16.2, 16.3); b.v = float3({speed:.1}, 0, 0); b.life = 100; return true; }}
                void fly(thread Bit &b, float3 air, Point at, constant Params &P) {{ b.trail = 0.5; b.dye = 0.25; }}");
            let p = Program::compile(&gas, &code, &[], 1, false).unwrap();
            gas.set_program(&p);
            let mut d = Detail::new(&gas, 2, &walls(&fine), &p).unwrap();
            let (dt, steps) = (0.01, 34);
            let mut m = Moment::default();
            for i in 0..steps {
                m = Moment { time: (i + 1) as f64 * dt, dt, frame: 1.0, params: vec![], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.step(&crate::gas::Params::default(), dt, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
            }
            let picture = d.picture(&gas, &m).unwrap();
            let sum = |c: usize| picture.cells.iter().map(|x| x[c].to_f64()).sum::<f64>() * fine.h.powi_(3);
            // Born in the first step; what the last one leaves is not in the gas yet.
            let (left, want) = (sum(0), 0.5 * speed * dt * (steps - 2) as f64);
            assert!((left / want - 1.0).abs() < 0.02, "{left} for {want}");
            assert!((sum(1) / left - 0.25).abs() < 0.01);
            let far = |i: usize| {
                (DVec3::new(0.0, (i / 64 % 64) as f64 + 0.5, (i / 4096) as f64 + 0.5) * 0.5
                    - DVec3::new(0.0, 16.2, 16.3))
                .length()
            };
            assert!(picture.cells.iter().enumerate().all(|(i, x)| x[0].to_f64() == 0.0 || far(i) < 1.0));
        }
    }
    /// Every part of a program that answers with no number is counted, in its own place; and looking changes nothing.
    #[test]
    fn bad_answers_of_a_program_are_counted_and_change_nothing() {
        let g = Grid { n: [32; 3], h: 1.0, origin: DVec3::ZERO };
        let fine = Grid { n: [64; 3], h: 0.5, origin: DVec3::ZERO };
        // `P.none` is 0, and the root of -1 is no number (0 / 0 a fast compiler takes for 1); the other cells and specks do as they should.
        let code = |bad: usize| {
            let is = |k: usize| if k == bad { "true" } else { "false" };
            format!("bool wrong(Point at) {{ return at.p.x > 10 && at.p.x < 14 && at.p.y > 15 && at.p.y < 17; }}
            void react(thread Gas &g, Point at, constant Params &P) {{ g.smoke = max(g.smoke, 0.5 * smoothstep(5, 3, length(at.p - 16))); if ({} && wrong(at)) g.heat = sqrt(P.none - 1); }}
            void push(thread float3 &v, Gas g, Point at, constant Params &P) {{ v.z += g.smoke * at.dt; if ({} && wrong(at)) v.y = sqrt(P.none - 1); }}
            void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = g.smoke; if ({} && wrong(at)) l.glow = float3(0, sqrt(P.none - 1), 0); }}
            bool shed(thread Bit &b, uint i, Point at, constant Params &P) {{ b.p = float3(16, 16, 4); b.v = float3(0, 0, 5); b.life = 100; return true; }}
            void fly(thread Bit &b, float3 air, Point at, constant Params &P) {{ if ({} && b.p.z > 4) b.v.x = sqrt(P.none - 1); }}", is(0), is(1), is(2), is(3))
        };
        let run = |bad: usize, ask: bool| {
            let mut gas = GpuGas::new(g, &Walls::none(&g)).unwrap();
            let code = code(bad);
            let mut p = Program::compile(&gas, &code, &["none"], 8, false).unwrap();
            p.check(&gas, &code, &["none"]).unwrap();
            gas.set_program(&p);
            let mut d = Detail::new(&gas, 2, &Walls::none(&fine), &p).unwrap();
            let mut picture = Picture::default();
            for i in 0..30 {
                let m = Moment { time: i as f64 * 0.01, dt: 0.01, frame: i as f64, params: vec![0.0], color: [1.0; 3] };
                gas.set_moment(&m);
                gas.ask(ask && i >= 28);
                gas.step(&crate::gas::Params::default(), 0.01, 1e-3).unwrap();
                d.step(&gas, &m).unwrap();
                if i == 29 {
                    picture = d.picture(&gas, &m).unwrap();
                }
            }
            let state = gas.read();
            (
                gas.answers(),
                gas.answers(),
                picture.cells.iter().map(|c| c.map(|x| x.to_bits())).collect::<Vec<_>>(),
                state.u.iter().flatten().chain(&state.heat).map(|x| x.to_bits()).collect::<Vec<_>>(),
            )
        };
        for bad in 0..5 {
            let (a, b) = (run(bad, true), run(bad, false));
            println!("{bad}: {:?}", a.0);
            assert!(b.0 == [0; 5] && a.1 == [0; 5], "counted unasked, or twice");
            assert!(a.2 == b.2 && a.3 == b.3, "{bad}: looking changed the gas");
            let real = |v: &u16| half::f16::from_bits(*v).is_finite();
            assert!(a.2.iter().flatten().all(real), "{bad}: a bad number is in the picture");
            // Two steps are looked at: a speck with a bad place dies, and is born again in the step after. 4 x 2 x 32
            // coarse cells hold bad heat.
            let want: [bool; 5] = [bad == 0, bad == 1, bad == 0, bad == 2, bad == 3];
            for k in 0..5 {
                assert_eq!(a.0[k] > 0, want[k], "{bad}: {:?}", a.0);
            }
            if bad == 0 {
                assert_eq!(a.0[0], 2 * 4 * 2 * 32);
            }
        }
    }
}
