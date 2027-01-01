//! Water: particles that carry the motion (APIC with a share of FLIP) and a grid that keeps it
//! from compressing, all on the GPU. See `water.metal` for the layout.
use crate::gas::Grid;
use crate::program::Pipeline;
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
    ffi::c_void,
    ptr::NonNull,
};
use stoked_core::math::Same;
use stoked_core::{
    DVec3, Diagnostic,
    rng::scramble,
    scene::{Object, Pose},
    time::Clock,
};

pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
/// The solver as text, for results that are kept.
pub const SOURCE: &str = concat!(
    include_str!("water.rs"),
    include_str!("water.metal"),
    include_str!("water_program.rs"),
    include_str!("water_head.metal"),
    include_str!("water_tail.metal"),
    include_str!("program_tools.metal")
);
/// Rounds of the pressure solve before it is told to stop.
const MOST_ROUNDS: usize = 200;
/// How a solve ended. At its limit it is usable, but what is left has to be told; the last two leave nothing to go on
/// with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ended {
    Solved,
    AtLimit,
    BrokenDown,
    NotANumber,
}
/// Judges the sums of the conjugate gradients: 0 r.z, 1 d.Ad, 2 next r.z, 3 |r|^2, 4 |b|^2, 5 z.Ad. Also says how much
/// of the error is left. Written so that a NaN fails every question.
fn judge(k: &[f32], tolerance: f32) -> (Ended, f64) {
    if !k[..6].iter().all(|x| x.is_finite()) {
        return (Ended::NotANumber, f64::NAN);
    }
    let left = if k[3] == 0.0 { 0.0 } else { (k[3] as f64 / k[4] as f64).sqrt() };
    // Below this the water is at rest to the last digit: there is nothing left to solve, and 32 bits cannot say how
    // well it is solved.
    if k[3] <= tolerance * tolerance * k[4] || k[3] < 1e-20 {
        return (Ended::Solved, if left.is_finite() { left } else { 0.0 });
    }
    // No direction left to search in, or an answer no better than none.
    if !(k[1] > 0.0 && left < 1.0) {
        return (Ended::BrokenDown, left);
    }
    (Ended::AtLimit, left)
}
/// The larger one, or NaN if either is: `f64::max` would drop it.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}
fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

const NAMES: [&str; 53] = [
    "give_in",
    "under",
    "piece_move",
    "solid_who",
    "who_none",
    "wall_push",
    "scan_sum",
    "scan_spread",
    "find_full",
    "find_live",
    "make_list",
    "coarse_list",
    "coarse_unlist",
    "zero_args",
    "forget",
    "forget_top",
    "solid_start",
    "solid_move",
    "solid_faces",
    "gather",
    "settle",
    "settle_edge",
    "fall",
    "init_diag",
    "connect",
    "connect_coarse",
    "residual_start",
    "shift_start",
    "relax",
    "small_tiers",
    "restrict_residual",
    "prolong",
    "apply",
    "direction_product_first",
    "products_2",
    "advance",
    "direction",
    "reduce",
    "reduce_last",
    "reduce_2",
    "reduce_last_2",
    "loop_args",
    "check",
    "subtract",
    "subtract_edge",
    "spread",
    "move",
    "pour",
    "feed_wall",
    "arrange",
    "clear_counts",
    "shed",
    "drift",
];

/// Matches `Sea`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Sea {
    n: [i32; 4],
    nb: [i32; 4],
    h: f32,
    dt: f32,
    lively: f32,
    scale: f32,
    open: i32,
    step: u32,
    count: u32,
    white: u32,
    origin: [f32; 4],
    gravity: [f32; 4],
    spray: f32,
    foam: f32,
    bubbles: f32,
    room_left: f32,
    time: f32,
    frame: f32,
    aerate: f32,
    arrives: f32,
    froth: [f32; 4],
    more: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Solid {
    rows: [[f32; 4]; 3],
    spin: [f32; 4],
    speed: [f32; 4],
    turn: [f32; 4],
    n: [i32; 4],
    lo: [i32; 4],
    hi: [i32; 4],
    low: [f32; 4],
}

/// One particle: place in cells from the corner of the grid, and a number that stays with it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spot {
    pub x: [f32; 3],
    pub id: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    pub v: [f32; 3],
    pub air: f32,
}
/// A grain of spray, foam or a bubble. `life`: seconds left.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct White {
    pub x: [f32; 3],
    pub life: f32,
    pub v: [f32; 3],
    pub id: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Whether water may leave through each side: -x, +x, -y, +y, -z, +z.
    pub open: [bool; 6],
    pub gravity: DVec3,
    /// 0: smooth and heavy; 1: every drop keeps its own motion.
    pub lively: f64,
    /// Share of the work of spreading crowded water that lively water pays from its speed, 0 to 1. For water that
    /// sloshes in a closed tank for more than half a minute: at 0 its waves grow again. Not for water that runs down
    /// over ground: at 1 a thin sheet on a slope runs at half speed.
    pub pays: f64,
    /// Whitewater: how much is made, how many seconds foam lasts, how hard bubbles rise.
    pub spray: f64,
    pub foam: f64,
    pub bubbles: f64,
    pub white_room: usize,
    /// How readily rushing water turns white with bubbles, and how white it is when it comes out of a source, 0 to 1.
    pub aerate: f64,
    pub arrives: f64,
    /// Lumps of froth: their size in meters, how deep they are (0 to 1), and seconds until their pattern is laid out
    /// anew.
    pub froth: f64,
    pub relief: f64,
    pub renew: f64,
    /// Seconds that thick foam rests where the water under it is quiet, as in a pool; 0: no longer than `foam`.
    pub rests: f64,
    /// Seconds until a solid that water has touched is dry again; 0 to keep no account of it. See `soaked`.
    pub dries: f64,
    /// Cells the fastest water may cross in one step.
    pub reach: f64,
    pub tolerance: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            open: [false, false, false, false, false, true],
            gravity: DVec3::new(0.0, 0.0, -9.81),
            lively: 0.95,
            pays: 0.0,
            spray: 0.0,
            foam: 4.0,
            bubbles: 3.0,
            white_room: 0,
            aerate: 1.0,
            arrives: 0.0,
            froth: 0.08,
            relief: 1.0,
            rests: 0.0,
            dries: 0.0,
            renew: 0.7,
            reach: 2.5,
            tolerance: 1e-3,
        }
    }
}

#[cfg(target_os = "linux")]
const WHOLE: &str = include_str!("water_whole.metal");
#[cfg(not(target_os = "linux"))]
const WHOLE: &str = "";

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WaterWhole {
    n: [[i32; 4]; 8],
    nb: [[i32; 4]; 8],
    at: [u32; 8],
    list_at: [u32; 8],
    depth: u32,
    small_start: u32,
    max_rounds: u32,
    pad: u32,
    tolerance: f32,
    pad2: [u32; 3],
}

struct Level {
    n: [i32; 4],
    nb: [i32; 4],
    at: usize,
    list_at: usize,
    args: Buffer,
    flag: Buffer,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Tiers {
    n: [[i32; 4]; 8],
    at: [u32; 8],
    count: u32,
    pad: [u32; 3],
}
struct Mover {
    object: usize,
    own: Buffer,
    n: [usize; 3],
    low: DVec3,
    h: f64,
}
/// A piece that the water also pushes. `poses`: where it is at the beginning and after each beat, a beat being the time
/// between two exchanges with whatever moves it.
#[derive(Clone, Debug)]
pub struct Carried {
    pub solid: crate::solid::Solid,
    pub poses: Vec<Pose>,
    /// Its center of mass, in the space of `solid`.
    pub middle: DVec3,
}
/// What water did to a piece since it was last asked: impulse, N s, and its moment about the center of mass, N m s.
pub type Push = [DVec3; 2];
/// Water coming in: cells to keep full, and how fast it goes.
#[derive(Clone, Debug, Default)]
pub struct Feed {
    pub cells: Vec<usize>,
    pub speed: DVec3,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub particles: usize,
    pub white: usize,
    pub iterations: usize,
    pub steps: usize,
    pub seconds: f64,
    pub peak: f64,
    /// How much of the pressure error was left.
    pub left: f64,
    /// Steps whose pressure solve ran out of rounds.
    pub unfinished: usize,
    pub live: usize,
    /// Most particles in one cell (8 fill it), and cells with more than 64: water that piles up where it should flow.
    pub fullest: usize,
    pub crowded: usize,
}

/// How wet the solids are, by cell, x fastest: 255 where water stands on them or just did, 0 where they are dry. It
/// belongs to places, not to objects: what moves leaves its wetness behind. `keeps` is the share of its light that
/// soaked ground sends back, by color.
#[derive(Clone)]
pub struct Soaked {
    pub grid: Grid,
    pub cells: crate::detail::Laid<u8>,
    pub keeps: [f64; 3],
}

pub(crate) enum Arg<'a> {
    B(&'a Buffer),
    At(&'a Buffer, usize),
    V(NonNull<c_void>, usize),
}
pub(crate) fn val<T>(x: &T) -> Arg<'_> {
    Arg::V(NonNull::from(x).cast(), size_of::<T>())
}
pub(crate) fn b(x: &Buffer) -> Arg<'_> {
    Arg::B(x)
}
pub(crate) enum Size<'a> {
    Threads([usize; 3]),
    Groups(usize, [usize; 3]),
    Listed(&'a Buffer, usize, [usize; 3]),
}
const CELLS: [usize; 3] = [8, 4, 4];
const HALF: [usize; 3] = [4, 4, 4];

pub struct Water {
    pub grid: Grid,
    pub settings: Settings,
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Pipeline>,
    nb: [usize; 3],
    blocks: usize,
    slots: usize,
    spot: [Buffer; 2],
    motion: [Buffer; 2],
    swirl: [Buffer; 2],
    place: Buffer,
    room: usize,
    pub count: usize,
    pub(crate) white: [Buffer; 2],
    pub whites: usize,
    start: Buffer,
    sums: Vec<Buffer>,
    flag: Buffer,
    flag_sums: Vec<Buffer>,
    live: Buffer,
    live_args: Buffer,
    pub(crate) soaked: Option<Buffer>,
    pub(crate) loose: RefCell<crate::water_loose::Loose>,
    bubbly: Buffer,
    bend: Buffer,
    sum: Buffer,
    u: Buffer,
    old: Buffer,
    shift: Buffer,
    pub(crate) rho: Buffer,
    layer: Buffer,
    wet: Buffer,
    crash: Buffer,
    still: Buffer,
    dist: Buffer,
    push: Buffer,
    gate: Buffer,
    movers: Vec<Mover>,
    /// Pieces it pushes, see `carry`, and seconds between their poses.
    pub carried: Vec<Carried>,
    beat: f64,
    who: Buffer,
    middle: Buffer,
    pushes: Buffer,
    /// Planes of the faces of `carried`: normal, and distance from the origin in cells; and which are whose.
    planes: Buffer,
    sides: Vec<[usize; 2]>,
    lifts: Buffer,
    /// Fastest that water comes in, m/s; cells that had to give in, and how many of them just now.
    swift: f64,
    pub gave_in: u64,
    giving: Buffer,
    pub still_dist: Vec<f32>,
    levels: Vec<Level>,
    mg_list: Buffer,
    mg_x: Buffer,
    mg_b: Buffer,
    mg_links: Buffer,
    mg_diag: Buffer,
    #[cfg(target_os = "linux")]
    mg_part: Buffer,
    #[cfg(target_os = "linux")]
    mg_gate: Buffer,
    #[cfg(target_os = "linux")]
    mgpcg_groups: usize,
    small_start: usize,
    tiers: Tiers,
    q: Buffer,
    d: Buffer,
    ad: Buffer,
    slack: Buffer,
    dots: [Buffer; 2],
    dots_stride: [u32; 2],
    k: Buffer,
    loop_args: Buffer,
    free_args: Buffer,
    tally: Buffer,
    feed: Buffer,
    feeds: usize,
    pub(crate) skin: RefCell<Option<Skin>>,
    pub(crate) mesher: RefCell<Option<crate::mesher::Mesher>>,
    pub(crate) program: Option<crate::water_program::Hooks>,
    pub time: f64,
    pub frame: f64,
    steps: u32,
    guess: usize,
    most_rounds: usize,
    peak: f64,
    fullest: u32,
    fresh: bool,
    pub profile: RefCell<Option<HashMap<&'static str, (f64, u32)>>>,
    pub last: Cell<Report>,
}
pub(crate) struct Fields<'a> {
    pub u: &'a Buffer,
    pub layer: &'a Buffer,
    pub rho: &'a Buffer,
    pub dist: &'a Buffer,
}
pub(crate) struct Skin {
    pub ratio: usize,
    pub sum: Buffer,
    pub a: Buffer,
    pub b: Buffer,
    pub foam: Buffer,
    pub milk: Buffer,
    pub band_a: Buffer,
    pub band_b: Buffer,
    pub band_inner: Buffer,
    pub band_near4: Buffer,
    pub picked: Buffer,
    pub pick_args: Buffer,
    pub lens: Buffer,
    pub lens_room: usize,
}
// SAFETY: Metal objects may be used from any thread, and a `Water` is only ever used by one at a time.
unsafe impl Send for Water {}

fn four(n: [usize; 3]) -> [i32; 4] {
    [n[0] as i32, n[1] as i32, n[2] as i32, 0]
}
fn v4(v: DVec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

/// Signed distance from a mesh at the corners of `n` cells, in cells, cut off at 4. Inside is negative: where a
/// line going up crosses the surface an odd number of times. That also makes the ground below an open terrain solid.
pub fn distances(o: &Object, pose: &Pose, n: [usize; 3], h: f64, origin: DVec3) -> Vec<f32> {
    let m = n.map(|x| x + 1);
    let far = 4.0;
    let (lo, hi) = o
        .points
        .iter()
        .map(|p| pose.point(*p))
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
    let slack = far * h;
    // All columns of one y together, layer by layer: then a layer of the field is put together from whole rows.
    let sheets: Vec<Vec<f32>> = (0..m[1])
        .into_par_iter()
        .map(|y| {
            let mut sheet = vec![far as f32; m[0] * m[2]];
            for x in 0..m[0] {
                let foot = origin + DVec3::new(x as f64, y as f64, 0.0) * h;
                if foot.x < lo.x - slack || foot.x > hi.x + slack || foot.y < lo.y - slack || foot.y > hi.y + slack {
                    continue;
                }
                // Off-center by a hair, so lines never run exactly along an edge.
                let at = foot + DVec3::new(1.3e-5, 0.7e-5, 0.0) * h;
                let low = lo.z - 1.0;
                let cuts = o.bvh.crossings(pose.local(DVec3::new(at.x, at.y, low)), pose.q.conjugate() * DVec3::Z);
                // One cell up, the surface is at most one cell farther than it was, and mostly still nearest at the
                // same triangle: both spare most of the search.
                let (mut reach, mut last) = (slack, None);
                for i in 0..m[2] {
                    let p = foot + DVec3::new(0.0, 0.0, i as f64 * h);
                    let t = if p.z < lo.z - slack || p.z > hi.z + slack {
                        None
                    } else {
                        o.bvh.distance_from(pose.local(p), reach, &mut last)
                    };
                    reach = t.map_or(slack, |t| (t + 1.001 * h).min(slack));
                    let inside = cuts.iter().filter(|c| low + **c > p.z).count() % 2 == 1;
                    let d = t.map_or(far, |t| t / h);
                    sheet[i * m[0] + x] = if inside { -d } else { d } as f32;
                }
            }
            sheet
        })
        .collect();
    let mut out = vec![0.0; m[0] * m[1] * m[2]];
    out.par_chunks_mut(m[0] * m[1]).enumerate().for_each(|(z, slab)| {
        for (row, sheet) in slab.chunks_exact_mut(m[0]).zip(&sheets) {
            row.copy_from_slice(&sheet[z * m[0]..][..m[0]]);
        }
    });
    out
}

/// Whether a closed mesh with a tree holds a point: a line going up from it leaves an odd number of times.
pub fn holds(o: &Object, pose: &Pose, p: DVec3) -> bool {
    let (mut from, mut odd) = (p, false);
    let top = o.points.iter().map(|x| pose.point(*x).z).fold(f64::NEG_INFINITY, f64::max) + 1.0;
    while from.z < top {
        let Some(c) = o.bvh.segment(pose.local(from), pose.local(DVec3::new(p.x, p.y, top))) else { break };
        odd = !odd;
        from.z = pose.point(c.point).z.max(from.z) + 1e-6;
    }
    odd
}
/// Cells whose centers are inside a closed mesh.
pub fn inside(o: &Object, pose: &Pose, g: &Grid) -> Vec<usize> {
    let mut w = crate::gas::Walls::none(g);
    let mut still = o.clone();
    still.ghost = false;
    still.poses = vec![*pose];
    still.offset_frames = 0.0;
    w.add(g, &still, &Clock { fps: stoked_core::time::Fps(24, 1), start: 1 }, 0.0);
    w.solid.iter().enumerate().filter(|(_, s)| **s).map(|(i, _)| i).collect()
}

/// Bytes per particle of `Spot`, `Motion` and `Swirl` in water.metal, which checks them too.
const RECORDS: [usize; 3] = [16, 16, 32];
impl Water {
    /// `grid.n` must be multiples of 16.
    pub fn new(grid: Grid, settings: Settings) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(grid, settings))
    }
    fn build(grid: Grid, settings: Settings) -> Result<Self, Diagnostic> {
        assert!(grid.n.iter().all(|x| x % 16 == 0 && *x > 0), "cells must come in multiples of 16");
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let source = if WHOLE.is_empty() {
            include_str!("water.metal").to_string()
        } else {
            format!("{}\n{WHOLE}", include_str!("water.metal"))
        };
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let mut kernels = HashMap::new();
        for name in NAMES
            .into_iter()
            .chain([
                "curve",
                "skin_band_seed",
                "skin_band_dilate",
                "skin_band_bubble",
                "skin_pick",
                "skin_pack",
                "skin_add",
                "skin_lens",
                "skin_foam",
                "skin_shape",
                "skin_smooth",
                "skin_white",
                "gather_args",
                "clear_shift",
                "soak",
                "soak_drops",
                "fly",
                "mist",
                "paint",
                "dry",
            ])
            .chain((!WHOLE.is_empty()).then_some("mgpcg_whole"))
        {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            kernels.insert(
                name,
                device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| fail(name, e.localizedDescription()))?,
            );
        }
        #[cfg(target_os = "linux")]
        let mgpcg_groups = if std::env::var_os("STOKED_NO_WHOLE").is_some() {
            0
        } else {
            kernels["mgpcg_whole"].groups_that_meet(256).min(device.processors().max(1) * 2)
        };
        let zero = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let gpu_only = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let size = |n: [usize; 3]| n.iter().map(|x| x + 2).product::<usize>();
        let nb = [grid.n[0] / 8, grid.n[1] / 4, grid.n[2] / 4];
        let (total, blocks) = (size(grid.n), nb.iter().product::<usize>());
        let slots = blocks * 128 + 1;
        // A particle on the outermost face has the value one layer farther out read as well, with no weight: keep that
        // layer, or the read goes past the end. CUDA stops at it, Metal lets it pass. Not yet tested on a Mac.
        let faces = total + (grid.n[0] + 2) * (grid.n[1] + 2);
        let tower = |mut count: usize| {
            let mut v = vec![];
            loop {
                count = count.div_ceil(1024);
                v.push(gpu_only(count * 4)?);
                if count == 1 {
                    break Ok::<_, Diagnostic>(v);
                }
            }
        };
        let mut levels = vec![];
        let mut n = grid.n;
        let mut mg_total = 0usize;
        let mut list_total = 0usize;
        loop {
            let nb = [n[0].div_ceil(8), n[1].div_ceil(4), n[2].div_ceil(4)];
            let c = nb.iter().product::<usize>();
            let at = mg_total;
            let list_at = list_total;
            // Align each level offset to 4 floats/uints (16 bytes) for Arg::At buffer binding.
            mg_total += size(n).next_multiple_of(4);
            list_total += c.next_multiple_of(4);
            let l = Level { n: four(n), nb: four(nb), at, list_at, args: gpu_only(16)?, flag: gpu_only(c * 4 + 4)? };
            levels.push(l);
            if n.iter().any(|x| x % 2 == 1 || *x <= 4) {
                break;
            }
            n = n.map(|x| x / 2);
        }
        let mg_list = gpu_only(list_total * 4)?;
        let mg_x = gpu_only(mg_total * 4)?;
        let mg_b = gpu_only(mg_total * 4)?;
        let mg_links = gpu_only(mg_total * 4)?;
        let mg_diag = gpu_only(mg_total * 4)?;
        #[cfg(target_os = "linux")]
        let (mg_part, mg_gate) = (gpu_only(2048 * 4)?, zero(64)?);
        // Fuse all coarse levels with <= 2048 cells into one `small_tiers` threadgroup launch (keeps 32x16x12 parallel).
        let small_start = levels
            .iter()
            .position(|l| l.n[0] as usize * l.n[1] as usize * l.n[2] as usize <= 2048)
            .unwrap_or(levels.len());
        let mut tiers = Tiers::default();
        for (i, l) in levels[small_start..].iter().enumerate() {
            tiers.n[i] = l.n;
            tiers.at[i] = l.at as u32;
        }
        tiers.count = (levels.len() - small_start) as u32;
        let pair = |bytes: usize| -> Result<[Buffer; 2], Diagnostic> { Ok([zero(bytes)?, zero(bytes)?]) };
        let d0_stride = (blocks * 4).max(16);
        let d1_stride = (d0_stride.div_ceil(256)).max(16);
        let dots = [gpu_only(d0_stride * 8)?, gpu_only(d1_stride * 8)?];
        let dots_stride = [d0_stride as u32, d1_stride as u32];
        let w = Self {
            nb,
            blocks,
            slots,
            spot: pair(RECORDS[0])?,
            motion: pair(RECORDS[1])?,
            swirl: pair(RECORDS[2])?,
            place: gpu_only(16)?,
            room: 0,
            count: 0,
            white: pair(settings.white_room * 32)?,
            whites: 0,
            loose: Default::default(),
            soaked: if settings.dries > 0.0 {
                let s = zero(grid.cells() * 4)?;
                Self::view::<f32>(&s).fill(-1e9);
                Some(s)
            } else {
                None
            },
            start: zero(slots * 4)?,
            sums: tower(slots)?,
            flag: gpu_only(blocks * 4 + 4)?,
            flag_sums: tower(blocks + 1)?,
            live: gpu_only(blocks * 4)?,
            live_args: zero(16)?,
            bubbly: gpu_only(total * 4)?,
            bend: gpu_only(total * 4)?,
            sum: gpu_only(total * 32)?,
            u: gpu_only(faces * 12)?,
            old: gpu_only(faces * 12)?,
            shift: gpu_only(faces * 12)?,
            rho: zero(total * 4)?,
            layer: zero(faces * 3)?,
            wet: zero(total)?,
            crash: gpu_only(total * 4)?,
            still: zero(total * 4)?,
            dist: zero(total * 4)?,
            push: gpu_only(total * 12)?,
            gate: gpu_only(total * 4)?,
            movers: vec![],
            carried: vec![],
            beat: 1.0,
            who: gpu_only(16)?,
            middle: zero(16)?,
            pushes: zero(16)?,
            planes: zero(16)?,
            sides: vec![],
            lifts: zero(16)?,
            swift: 0.0,
            gave_in: 0,
            giving: zero(16)?,
            still_dist: vec![4.0; grid.n.iter().map(|x| x + 1).product()],
            q: zero(total * 4)?,
            d: gpu_only(total * 4)?,
            ad: gpu_only(total * 4)?,
            slack: gpu_only(total * 4)?,
            dots,
            dots_stride,
            k: zero(64)?,
            loop_args: gpu_only((levels.len() + 2) * 12)?,
            free_args: gpu_only((levels.len() + 2) * 12)?,
            tally: zero(64)?,
            feed: zero(16)?,
            feeds: 0,
            levels,
            mg_list,
            mg_x,
            mg_b,
            mg_links,
            mg_diag,
            #[cfg(target_os = "linux")]
            mg_part,
            #[cfg(target_os = "linux")]
            mg_gate,
            #[cfg(target_os = "linux")]
            mgpcg_groups,
            small_start,
            tiers,
            skin: RefCell::default(),
            mesher: RefCell::default(),
            program: None,
            time: 0.0,
            frame: 0.0,
            steps: 0,
            guess: 8,
            most_rounds: MOST_ROUNDS,
            peak: 0.0,
            fullest: 0,
            fresh: true,
            profile: RefCell::default(),
            last: Cell::default(),
            kernels,
            device,
            queue,
            grid,
            settings,
        };
        Self::view::<u8>(&w.layer).fill(255);
        Self::view::<f32>(&w.still).fill(4.0);
        // Initialize closed ghost boundaries of mg_diag on the GPU (keeps mg_diag StorageModePrivate).
        let open_sides: i32 = settings.open.iter().enumerate().map(|(i, o)| (*o as i32) << i).sum();
        w.encode(|enc| {
            for l in &w.levels {
                let g = [l.n[0] as usize + 2, l.n[1] as usize + 2, l.n[2] as usize + 2];
                w.run(
                    enc,
                    "init_diag",
                    Size::Threads(g),
                    &[val(&l.n), val(&open_sides), Arg::At(&w.mg_diag, l.at * 4)],
                );
            }
        })?;
        Ok(w)
    }

    /// SAFETY of all CPU access: no command buffer is in flight outside the calls that wait for it.
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn view<T>(b: &Buffer) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast(), b.length() / size_of::<T>()) }
    }
    pub(crate) fn buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }
    fn private_buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }

    /// Objects water runs into. Those with one pose are measured once; the others move with `clock`.
    pub fn set_solids(&mut self, objects: &[Object], which: &[usize], clock: &Clock) -> Result<(), Diagnostic> {
        let g = self.grid;
        let m = g.n.map(|x| x + 1);
        for &i in which {
            let o = &objects[i];
            if o.poses.len() == 1 {
                let d = distances(o, &o.poses[0], g.n, g.h, g.origin);
                self.still_dist.iter_mut().zip(&d).for_each(|(a, b)| *a = a.min(*b));
                continue;
            }
            let m = self.mover(o, i)?;
            self.movers.push(m);
        }
        let still = Self::view::<f32>(&self.still);
        let (row, slab) = (g.n[0] + 2, (g.n[0] + 2) * (g.n[1] + 2));
        for (i, d) in self.still_dist.iter().enumerate() {
            still[(i / (m[0] * m[1]) + 1) * slab + (i / m[0] % m[1] + 1) * row + i % m[0] + 1] = *d;
        }
        self.fresh = true;
        self.place_solids(objects, clock, 0.0)?;
        Ok(())
    }
    fn mover(&self, o: &Object, object: usize) -> Result<Mover, Diagnostic> {
        let g = self.grid;
        let (lo, hi) = o.points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        let h = g.h.max((hi - lo).max_element() / 200.0);
        let low = lo - 3.5 * h;
        let n = ((hi - lo) / h).to_array().map(|x| x.ceil() as usize + 8);
        // Distances in the cells of the water's grid, whatever the size of these.
        let own: Vec<f32> = distances(o, &Pose { p: DVec3::ZERO, q: Default::default() }, n, h, low)
            .iter()
            .map(|d| d * (h / g.h) as f32)
            .collect();
        let to = self.buffer(own.len() * 4)?;
        Self::view::<f32>(&to)[..own.len()].copy_from_slice(&own);
        Ok(Mover { object, own: to, n: n.map(|x| x + 1), low, h })
    }
    /// Pieces that the water runs into and pushes; what it does to them adds up until `take_pushes`. `beat`: seconds
    /// from one of their poses to the next; more poses may be added to `carried` as they come to be known, one beat
    /// ahead of the water. Call after `set_solids` and before `fill`: no water is put inside them.
    pub fn carry(
        &mut self,
        pieces: Vec<Carried>,
        beat: f64,
        clock: &Clock,
        objects: &[Object],
    ) -> Result<(), Diagnostic> {
        let mut planes: Vec<[f32; 4]> = vec![];
        self.sides = pieces
            .iter()
            .map(|c| {
                let first = planes.len();
                planes.extend(c.solid.sides.iter().filter(|s| !s.points.is_empty()).map(|s| {
                    let far =
                        s.points.iter().map(|p| (*p - c.middle).dot(s.normal)).sum::<f64>() / s.points.len() as f64;
                    [s.normal.x as f32, s.normal.y as f32, s.normal.z as f32, (far / self.grid.h) as f32]
                }));
                [first, planes.len()]
            })
            .collect();
        self.planes = self.buffer(planes.len().max(1) * 16)?;
        Self::view::<[f32; 4]>(&self.planes)[..planes.len()].copy_from_slice(&planes);
        (self.beat, self.carried) = (beat, pieces);
        self.who = self.private_buffer(self.grid.n.iter().map(|x| x + 2).product::<usize>() * 4)?;
        self.middle = self.buffer((self.carried.len() + 1) * 16)?;
        self.pushes = self.buffer((self.carried.len() + 1) * 48)?;
        self.lifts = self.buffer((self.carried.len() + 1) * 64)?;
        self.fresh = true;
        self.place_solids(objects, clock, 0.0)
    }
    /// What the water did to each of `carried` since the last call, and before them to everything else it stands
    /// against. `density` of the water, kg/m3.
    pub fn take_pushes(&mut self, density: f64) -> Vec<Push> {
        let unit = density * self.grid.h.powi_(3);
        let all = Self::view::<[u32; 2]>(&self.pushes);
        let out = all[..(self.carried.len() + 1) * 6]
            .chunks_exact(6)
            .map(|w| {
                let x = |k: usize, unit: f64| ((w[k][1] as u64) << 32 | w[k][0] as u64) as i64 as f64 * unit;
                [
                    DVec3::new(x(0, 1.0), x(1, 1.0), x(2, 1.0)) * (unit / 1048576.0),
                    DVec3::new(x(3, 1.0), x(4, 1.0), x(5, 1.0)) * (unit * self.grid.h / 4096.0),
                ]
            })
            .collect();
        all.fill([0; 2]);
        out
    }
    /// How water that creeps under them would have lifted each of `carried` since the last call, if it can: the mean
    /// pressure along the edge of where they stand on the ground, on all of that ground. It comes on top of the push.
    pub fn take_lifts(&mut self, density: f64) -> Vec<Push> {
        let (h, all) = (self.grid.h, Self::view::<[u32; 2]>(&self.lifts));
        let out = all[..(self.carried.len() + 1) * 8]
            .chunks_exact(8)
            .skip(1)
            .map(|w| {
                let x = |k: usize| ((w[k][1] as u64) << 32 | w[k][0] as u64) as i64 as f64;
                if x(7) <= 0.0 {
                    return Push::default();
                }
                let press = x(6) / 1048576.0 / (x(7) / 65536.0) * density * h.powi_(3);
                [DVec3::new(x(0), x(1), x(2)) * (press / 65536.0), DVec3::new(x(3), x(4), x(5)) * (press * h / 4096.0)]
            })
            .collect();
        all.fill([0; 2]);
        out
    }
    /// Where a carried piece is at `t`, its speed and its spin: of the beat that ends then or later, so that nothing
    /// beyond it need be known.
    fn ride(&self, piece: usize, t: f64) -> (Pose, DVec3, DVec3) {
        let poses = &self.carried[piece].poses;
        let f = t / self.beat;
        let i = ((f - 1e-9).ceil() - 1.0).max(0.0) as usize;
        let (a, b) = (&poses[i.min(poses.len() - 1)], &poses[(i + 1).min(poses.len() - 1)]);
        let k = (f - i as f64).clamp(0.0, 1.0);
        let pose = if k > 1.0 - 1e-9 { *b } else { Pose::lerp(a, b, k) };
        let mut dq = b.q * a.q.conjugate();
        if dq.w < 0.0 {
            dq = -dq;
        }
        (pose, (b.p - a.p) / self.beat, dq.to_scaled_axis() / self.beat)
    }
    fn place_solids(&mut self, objects: &[Object], clock: &Clock, t: f64) -> Result<(), Diagnostic> {
        if self.movers.is_empty() && self.carried.is_empty() && !self.fresh {
            return Ok(());
        }
        self.fresh = false;
        let (g, sea) = (self.grid, self.sea(0.0));
        let all = [g.n[0] + 1, g.n[1] + 1, g.n[2] + 1];
        let total = g.n.iter().map(|x| x + 2).product();
        let moves: Vec<(Solid, [usize; 3], &Buffer)> = self
            .movers
            .iter()
            .filter_map(|m| {
                let o = &objects[m.object];
                let pose = o.pose(clock, t);
                let v = o.velocity(clock, t, pose.p);
                let w = [DVec3::X, DVec3::Y, DVec3::Z]
                    .map(|x| x.cross(o.velocity(clock, t, pose.p + x) - v))
                    .iter()
                    .sum::<DVec3>()
                    * 0.5;
                let size = DVec3::from_array(m.n.map(|x| (x - 1) as f64)) * m.h;
                let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
                for k in 0..8 {
                    let p = (pose
                        .point(m.low + size * DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64))
                        - g.origin)
                        / g.h;
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let (lo, hi) = (
                    [0, 1, 2].map(|a| lo[a].ceil().max(0.0) as i32),
                    [0, 1, 2].map(|a| hi[a].floor().min(g.n[a] as f64) as i32),
                );
                if (0..3).any(|a| lo[a] > hi[a]) {
                    return None;
                }
                // Grid corner to the object's own grid.
                let inv = pose.q.conjugate();
                let (ex, ey, ez) = (inv * DVec3::X * g.h / m.h, inv * DVec3::Y * g.h / m.h, inv * DVec3::Z * g.h / m.h);
                let e = (pose.local(g.origin) - m.low) / m.h;
                let rows = [0, 1, 2].map(|a| [ex[a] as f32, ey[a] as f32, ez[a] as f32, e[a] as f32]);
                let s = Solid {
                    rows,
                    spin: v4(pose.p),
                    speed: v4(v),
                    turn: v4(w),
                    n: [m.n[0] as i32, m.n[1] as i32, m.n[2] as i32, 0],
                    lo: [lo[0], lo[1], lo[2], 0],
                    hi: [hi[0], hi[1], hi[2], 0],
                    low: [0.0; 4],
                };
                Some((s, [0, 1, 2].map(|a| (hi[a] - lo[a] + 1) as usize), &m.own))
            })
            .collect();
        let rides: Vec<(Solid, [usize; 3])> = self
            .carried
            .iter()
            .zip(&self.sides)
            .enumerate()
            .filter_map(|(i, (c, side))| {
                let (pose, v, w) = self.ride(i, t);
                let (lo, hi) = c
                    .solid
                    .points()
                    .map(|p| (pose.point(p) - g.origin) / g.h)
                    .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
                // As far out as speeds are told.
                let (lo, hi) = (
                    [0, 1, 2].map(|a| (lo[a] - 3.0).ceil().max(0.0) as i32),
                    [0, 1, 2].map(|a| (hi[a] + 3.0).floor().min(g.n[a] as f64) as i32),
                );
                if (0..3).any(|a| lo[a] > hi[a]) {
                    return None;
                }
                let inv = pose.q.conjugate();
                let (ex, ey, ez, e) =
                    (inv * DVec3::X, inv * DVec3::Y, inv * DVec3::Z, (pose.local(g.origin) - c.middle) / g.h);
                let rows = [0, 1, 2].map(|a| [ex[a] as f32, ey[a] as f32, ez[a] as f32, e[a] as f32]);
                let s = Solid {
                    rows,
                    spin: v4(pose.p),
                    speed: v4(v),
                    turn: v4(w),
                    n: [0, 0, 0, i as i32 + 1],
                    lo: [lo[0], lo[1], lo[2], side[0] as i32],
                    hi: [hi[0], hi[1], hi[2], side[1] as i32],
                    low: [0.0; 4],
                };
                Some((s, [0, 1, 2].map(|a| (hi[a] - lo[a] + 1) as usize)))
            })
            .collect();
        for (i, c) in self.carried.iter().enumerate() {
            Self::view::<[f32; 4]>(&self.middle)[i + 1] = v4((self.ride(i, t).0.point(c.middle) - g.origin) / g.h);
        }
        self.encode(|enc| {
            self.run(
                enc,
                "solid_start",
                Size::Threads([total, 1, 1]),
                &[val(&sea), b(&self.still), b(&self.dist), b(&self.push)],
            );
            if !self.carried.is_empty() {
                self.run(enc, "who_none", Size::Threads([total, 1, 1]), &[b(&self.who)]);
                for (s, n, own) in &moves {
                    self.run(
                        enc,
                        "solid_who",
                        Size::Threads(*n),
                        &[val(&sea), val(s), b(own), b(&self.dist), b(&self.push), b(&self.who)],
                    );
                }
                for (s, n) in &rides {
                    self.run(
                        enc,
                        "piece_move",
                        Size::Threads(*n),
                        &[val(&sea), val(s), b(&self.planes), b(&self.dist), b(&self.push), b(&self.who)],
                    );
                }
            } else {
                for (s, n, own) in &moves {
                    self.run(
                        enc,
                        "solid_move",
                        Size::Threads(*n),
                        &[val(&sea), val(s), b(own), b(&self.dist), b(&self.push)],
                    );
                }
            }
            self.run(enc, "solid_faces", Size::Threads(all), &[val(&sea), b(&self.dist), b(&self.gate)]);
        })
        .map(|_| ())
    }

    fn grow(&mut self, need: usize) -> Result<(), Diagnostic> {
        if need <= self.room {
            return Ok(());
        }
        let room = need + need / 4 + 4096;
        for (which, size) in RECORDS.into_iter().enumerate() {
            for side in 0..2 {
                let new = self.buffer(room * size)?;
                let old = match which {
                    0 => &mut self.spot[side],
                    1 => &mut self.motion[side],
                    _ => &mut self.swirl[side],
                };
                if side == 0 {
                    Self::view::<u8>(&new)[..self.count * size]
                        .copy_from_slice(&Self::view::<u8>(old)[..self.count * size]);
                }
                *old = new;
            }
        }
        self.place = self.private_buffer(room * 8)?;
        self.room = room;
        Ok(())
    }
    /// Fill cells with water moving at `v`, eight particles each, leaving out solids. Call before the first step.
    pub fn fill(&mut self, cells: &[usize], v: impl Fn(DVec3) -> Option<DVec3> + Sync) -> Result<(), Diagnostic> {
        let g = self.grid;
        let m = g.n.map(|x| x + 1);
        // Pieces it carries take up room from the start.
        let around: Vec<f32> = if self.carried.is_empty() {
            vec![]
        } else {
            let (all, row, slab) = (Self::view::<f32>(&self.dist), g.n[0] + 2, (g.n[0] + 2) * (g.n[1] + 2));
            (0..self.still_dist.len())
                .map(|i| all[(i / (m[0] * m[1]) + 1) * slab + (i / m[0] % m[1] + 1) * row + i % m[0] + 1])
                .collect()
        };
        let dist = if around.is_empty() { &self.still_dist } else { &around };
        // Distance to solids at `x` in cells, a point of cell `c`.
        let away = |c: [usize; 3], x: [f64; 3]| -> f64 {
            let f = [0, 1, 2].map(|a| x[a] - c[a] as f64);
            (0..8)
                .map(|e| {
                    let w: f64 = (0..3).map(|a| if e >> a & 1 == 1 { f[a] } else { 1.0 - f[a] }).product();
                    w * dist[((c[2] + (e >> 2)) * m[1] + c[1] + (e >> 1 & 1)) * m[0] + c[0] + (e & 1)] as f64
                })
                .sum()
        };
        let carries = !self.carried.is_empty();
        let new: Vec<(Spot, Motion)> = cells
            .par_iter()
            .flat_map_iter(|&i| {
                let c = g.cell(i);
                let (v, away) = (&v, &away);
                let drop = move |x: [f64; 3], r: u64| {
                    let v = v(g.origin + DVec3::from_array(x) * g.h)?;
                    Some((
                        Spot { x: x.map(|x| x as f32), id: (r ^ r >> 32) as u32 },
                        Motion { v: v.as_vec3().to_array(), air: 0.0 },
                    ))
                };
                // One in each eighth of the cell.
                let whole = (0..8u64).filter_map(move |k| {
                    let r = scramble((i as u64) * 8 + k);
                    let x = [0, 1, 2].map(|a| {
                        c[a] as f64
                            + 0.5 * ((k >> a & 1) as f64 + 0.1 + 0.8 * ((r >> (16 * a) & 0xffff) as f64 / 65536.0))
                    });
                    if away(c, x) < 0.1 {
                        return None;
                    }
                    drop(x, r)
                });
                // Where something it pushes takes up a part of the cell, chance would leave some cells so empty that
                // they count as air, and water would fall into them. So there: as many as the room is worth, spread
                // evenly over it.
                let cut =
                    carries && (0..8).any(|e| away(c, [0, 1, 2].map(|a| c[a] as f64 + (e >> a & 1) as f64)) < 0.1);
                let parted: Vec<(Spot, Motion)> = if !cut {
                    vec![]
                } else {
                    let (mut room, mut free) = (0, vec![]);
                    for k in 0..512u64 {
                        let r = scramble((i as u64) * 512 + k);
                        let x = [0, 1, 2].map(|a| {
                            c[a] as f64
                                + 0.125
                                    * ((k >> (3 * a) & 7) as f64
                                        + 0.1
                                        + 0.8 * ((r >> (16 * a) & 0xffff) as f64 / 65536.0))
                        });
                        let d = away(c, x);
                        if d <= 0.0 {
                            continue;
                        }
                        let Some(made) = drop(x, r) else { continue };
                        room += 1;
                        if d >= 0.1 {
                            free.push(made);
                        }
                    }
                    let n = ((room as f64 / 64.0).round() as usize).min(free.len());
                    (0..n).map(|k| free[(2 * k + 1) * free.len() / (2 * n)]).collect()
                };
                whole.filter(move |_| !cut).chain(parted)
            })
            .collect();
        let first = self.count;
        self.grow(first + new.len())?;
        let (s, m) = (Self::view::<Spot>(&self.spot[0]), Self::view::<Motion>(&self.motion[0]));
        for (i, (a, b)) in new.iter().enumerate() {
            s[first + i] = *a;
            m[first + i] = *b;
            self.peak = b.v.iter().fold(self.peak, |p, v| larger(p, v.abs() as f64));
        }
        self.swift = self.swift.max(self.peak);
        self.count += new.len();
        self.sort()
    }
    /// Cells to keep full from now on.
    pub fn set_feeds(&mut self, feeds: &[Feed]) -> Result<(), Diagnostic> {
        self.swift = feeds.iter().map(|f| f.speed.length()).fold(self.swift, f64::max);
        let mut all: Vec<[f32; 4]> = feeds
            .iter()
            .flat_map(|f| {
                f.cells.iter().map(|c| {
                    let v = f.speed.as_vec3();
                    [v.x, v.y, v.z, f32::from_bits(*c as u32)]
                })
            })
            .collect();
        // Where two overlap, the first one counts.
        all.sort_by_key(|f| f[3].to_bits());
        all.dedup_by_key(|f| f[3].to_bits());
        if self.feed.length() < all.len() * 16 {
            self.feed = self.buffer(all.len() * 16)?;
        }
        Self::view::<[f32; 4]>(&self.feed)[..all.len()].copy_from_slice(&all);
        self.feeds = all.len();
        for f in feeds {
            for v in f.speed.to_array() {
                self.peak = larger(self.peak, v.abs());
            }
        }
        Ok(())
    }
    /// Put particles in the order of their cells, on the CPU: only for those just added.
    fn sort(&mut self) -> Result<(), Diagnostic> {
        let nb = self.nb;
        let n = self.grid.n;
        let key = move |x: &[f32; 3]| {
            let c = [0, 1, 2].map(|a| (x[a] as usize).min(n[a] - 1));
            let b = [c[0] / 8, c[1] / 4, c[2] / 4];
            (((b[2] * nb[1] + b[1]) * nb[0] + b[0]) * 128 + (c[2] % 4 * 4 + c[1] % 4) * 8 + c[0] % 8) as u32
        };
        let (s, m) = (Self::view::<Spot>(&self.spot[0]), Self::view::<Motion>(&self.motion[0]));
        let mut order: Vec<(u32, u32)> =
            s[..self.count].par_iter().enumerate().map(move |(i, s)| (key(&s.x), i as u32)).collect();
        order.par_sort_unstable();
        let (s2, m2): (Vec<Spot>, Vec<Motion>) = order.iter().map(|(_, i)| (s[*i as usize], m[*i as usize])).unzip();
        s[..self.count].copy_from_slice(&s2);
        m[..self.count].copy_from_slice(&m2);
        let start = Self::view::<u32>(&self.start);
        start.fill(0);
        for (k, _) in &order {
            start[*k as usize + 1] += 1;
        }
        self.fullest = start.iter().copied().max().unwrap_or(0);
        for i in 1..self.slots {
            start[i] += start[i - 1];
        }
        Ok(())
    }

    pub(crate) fn sea(&self, dt: f64) -> Sea {
        let s = &self.settings;
        // The largest power of two that leaves room for 256 particles at one node.
        let scale = 2f64.powi_((2f64.powi_(30) / (self.peak.max(1.0) * 1.5 * 256.0)).log2_().floor() as i32);
        // The weights reaching a node add up to at most 8 cells' worth. Where cells are crowded both units shrink with
        // them, so that no sum can wrap round.
        let finer = |most: f64| 2f64.powi_((self.fullest as f64 / most).max(1.0).log2_().ceil() as i32);
        let (scale, unit) = (scale / finer(64.0), 2f64.powi_(20) / finer(255.0));
        Sea {
            n: four(self.grid.n),
            nb: four(self.nb),
            h: self.grid.h as f32,
            dt: dt as f32,
            lively: s.lively as f32,
            scale: scale as f32,
            open: s.open.iter().enumerate().map(|(i, o)| (*o as i32) << i).sum(),
            step: self.steps,
            count: self.count as u32,
            white: self.whites as u32,
            origin: v4(self.grid.origin),
            gravity: {
                let mut g = v4(s.gravity);
                g[3] = s.pays as f32;
                g
            },
            spray: s.spray as f32,
            foam: s.foam as f32,
            bubbles: s.bubbles as f32,
            room_left: (4.0 * (1.0 - self.whites as f64 / s.white_room.max(1) as f64)).clamp(0.0, 1.0) as f32,
            time: self.time as f32,
            frame: self.frame as f32,
            aerate: s.aerate as f32,
            arrives: s.arrives as f32,
            froth: [s.froth / self.grid.h, s.relief, s.renew, unit].map(|x| x as f32),
            more: [s.rests, s.dries, 0.0, 0.0].map(|x| x as f32),
        }
    }

    pub(crate) fn encode(&self, work: impl FnOnce(&Encoder)) -> Result<f64, Diagnostic> {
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
    pub(crate) fn run(&self, enc: &Encoder, name: &'static str, size: Size, args: &[Arg]) {
        self.launch(enc, name, &self.kernels[name], size, args, 0);
    }
    /// `scratch`: threadgroup memory, bytes. When profiling, every kernel runs alone and is timed.
    fn launch(&self, enc: &Encoder, name: &'static str, kernel: &Pipeline, size: Size, args: &[Arg], scratch: usize) {
        self.launch_with(enc, name, kernel, size, args, scratch, &|_| ());
    }
    #[allow(clippy::too_many_arguments)]
    fn launch_with(
        &self,
        enc: &Encoder,
        name: &'static str,
        kernel: &Pipeline,
        size: Size,
        args: &[Arg],
        scratch: usize,
        bind: &dyn Fn(&Encoder),
    ) {
        let work = |enc: &Encoder| {
            enc.setComputePipelineState(kernel);
            bind(enc);
            // SAFETY: arguments are listed in the order of the kernel's buffer slots, and outlive the encoding.
            unsafe {
                for (i, a) in args.iter().enumerate() {
                    match a {
                        Arg::B(x) => enc.setBuffer_offset_atIndex(Some(x), 0, i),
                        Arg::At(x, o) => enc.setBuffer_offset_atIndex(Some(x), *o, i),
                        Arg::V(p, n) => enc.setBytes_length_atIndex(*p, *n, i),
                    }
                }
                if scratch > 0 {
                    enc.setThreadgroupMemoryLength_atIndex(scratch, 0);
                }
            }
            let s = |n: [usize; 3]| MTLSize { width: n[0], height: n[1], depth: n[2] };
            match size {
                Size::Threads(n) => {
                    if n.iter().all(|x| *x > 0) {
                        enc.dispatchThreads_threadsPerThreadgroup(
                            s(n),
                            s(if n[1] == 1 { [256, 1, 1] } else { [16, 4, 2] }),
                        )
                    }
                }
                Size::Groups(n, t) => enc.dispatchThreadgroups_threadsPerThreadgroup(s([n, 1, 1]), s(t)),
                Size::Listed(args, offset, t) => unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        args,
                        offset,
                        s(t),
                    )
                },
            }
        };
        if self.profile.borrow().is_none() {
            return work(enc);
        }
        let t = self.encode(work).expect("profiled kernel");
        let mut p = self.profile.borrow_mut();
        let e = p.as_mut().unwrap().entry(name).or_default();
        e.0 += t;
        e.1 += 1;
    }
    /// Replace every entry by the sum of those before it.
    fn scan(&self, enc: &Encoder, x: &Buffer, count: usize, tower: &[Buffer]) {
        let mut counts = vec![count];
        while *counts.last().unwrap() > 1024 {
            counts.push(counts.last().unwrap().div_ceil(1024));
        }
        let at = |i: usize| if i == 0 { x } else { &tower[i - 1] };
        let depth = counts.len();
        for (i, c) in counts.iter().enumerate().take(depth - 1) {
            self.launch(
                enc,
                "scan",
                &self.kernels["scan_sum"],
                Size::Groups(c.div_ceil(1024), [256, 1, 1]),
                &[b(at(i)), b(at(i + 1)), val(&(*c as u32))],
                64,
            );
        }
        for (i, c) in counts.iter().enumerate().rev() {
            self.launch(
                enc,
                "scan",
                &self.kernels["scan_spread"],
                Size::Groups(c.div_ceil(1024), [256, 1, 1]),
                &[b(at(i)), b(&tower[i.min(tower.len() - 1)]), val(&(*c as u32)), val(&((i + 1 == depth) as u32))],
                64,
            );
        }
    }
    /// Sum `dots` into scalar `slot` in 2 stages (second stage skips if converged).
    fn total(&self, enc: &Encoder, slot: usize, args: &Buffer) {
        let (at, one_at, full) = (self.levels.len() * 12, (self.levels.len() + 1) * 12, &self.levels[0].args);
        self.launch(
            enc,
            "sum",
            &self.kernels["reduce"],
            Size::Listed(args, at, [256, 1, 1]),
            &[b(&self.dots[0]), b(&self.dots[1]), b(full)],
            64,
        );
        self.launch(
            enc,
            "sum_last",
            &self.kernels["reduce_last"],
            Size::Listed(args, one_at, [256, 1, 1]),
            &[b(&self.dots[1]), Arg::At(&self.k, slot * 4), Arg::At(args, at)],
            64,
        );
    }
    /// Sum two halves of `dots[0]` into `k[slots[0]]` and `k[slots[1]]` in 2 stages.
    fn total_2(&self, enc: &Encoder, slots: [u32; 2], args: &Buffer) {
        let (at, one_at, full) = (self.levels.len() * 12, (self.levels.len() + 1) * 12, &self.levels[0].args);
        self.launch(
            enc,
            "sum_2",
            &self.kernels["reduce_2"],
            Size::Listed(args, at, [256, 1, 1]),
            &[b(&self.dots[0]), b(&self.dots[1]), b(full), val(&self.dots_stride)],
            128,
        );
        self.launch(
            enc,
            "sum_last_2",
            &self.kernels["reduce_last_2"],
            Size::Listed(args, one_at, [256, 1, 1]),
            &[b(&self.dots[1]), b(&self.k), Arg::At(args, at), val(&self.dots_stride[1]), val(&slots)],
            128,
        );
    }
    /// One multigrid V-cycle: levels[0].b in, levels[0].x out. Level 0 x is already relax_zero'd by caller.
    fn cycle(&self, enc: &Encoder, args: &Buffer) {
        let depth = self.levels.len();
        let on = |l: usize, t: [usize; 3]| Size::Listed(args, l * 12, t);
        let at_list = |l: usize| Arg::At(&self.mg_list, self.levels[l].list_at * 4);
        let at_x = |l: usize| Arg::At(&self.mg_x, self.levels[l].at * 4);
        let at_b = |l: usize| Arg::At(&self.mg_b, self.levels[l].at * 4);
        let at_links = |l: usize| Arg::At(&self.mg_links, self.levels[l].at * 4);
        let at_diag = |l: usize| Arg::At(&self.mg_diag, self.levels[l].at * 4);
        let relax = |l: usize, colors: &[i32]| {
            for c in colors {
                let v = &self.levels[l];
                self.run(
                    enc,
                    "relax",
                    on(l, HALF),
                    &[at_list(l), val(&v.n), val(&v.nb), val(c), at_x(l), at_b(l), at_links(l), at_diag(l)],
                );
            }
        };
        let split = self.small_start;
        for l in 0..split.min(depth - 1) {
            relax(l, &[1, 0, 1]);
            let (v, m) = (&self.levels[l], &self.levels[l + 1]);
            self.run(
                enc,
                "restrict_residual",
                on(l + 1, CELLS),
                &[
                    at_list(l + 1),
                    val(&v.n),
                    val(&m.n),
                    val(&m.nb),
                    at_x(l),
                    at_b(l),
                    at_links(l),
                    at_diag(l),
                    at_b(l + 1),
                    at_x(l + 1),
                    at_diag(l + 1),
                ],
            );
        }
        if split < depth {
            self.run(
                enc,
                "small_tiers",
                Size::Listed(args, (depth + 1) * 12, [512, 1, 1]),
                &[val(&self.tiers), b(args), b(&self.mg_x), b(&self.mg_b), b(&self.mg_links), b(&self.mg_diag)],
            );
        } else {
            relax(depth - 1, &[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]);
        }
        for l in (0..split.min(depth - 1)).rev() {
            let (v, m) = (&self.levels[l], &self.levels[l + 1]);
            self.run(
                enc,
                "prolong",
                on(l, HALF),
                &[
                    at_list(l),
                    val(&v.n),
                    val(&v.nb),
                    val(&m.n),
                    at_x(l),
                    at_diag(l),
                    at_x(l + 1),
                    at_links(l + 1),
                    at_diag(l + 1),
                ],
            );
            relax(l, &[1, 0, 1, 0]);
        }
    }
    #[cfg(target_os = "linux")]
    fn use_whole(&self) -> bool {
        self.mgpcg_groups > 0 && self.profile.borrow().is_none()
    }
    #[cfg(not(target_os = "linux"))]
    fn use_whole(&self) -> bool {
        false
    }
    #[cfg(target_os = "linux")]
    fn solve_whole(&self, enc: &Encoder, sea: &Sea, q: &Buffer, max_rounds: usize, tolerance: f32) {
        let mut w = WaterWhole {
            depth: self.levels.len() as u32,
            small_start: self.small_start as u32,
            max_rounds: max_rounds as u32,
            tolerance,
            ..Default::default()
        };
        for (i, l) in self.levels.iter().enumerate() {
            w.n[i] = l.n;
            w.nb[i] = l.nb;
            w.at[i] = l.at as u32;
            w.list_at[i] = l.list_at as u32;
        }
        self.run(
            enc,
            "mgpcg_whole",
            Size::Groups(self.mgpcg_groups, [256, 1, 1]),
            &[
                val(sea),
                val(&w),
                b(&self.free_args),
                b(&self.mg_list),
                b(&self.mg_x),
                b(&self.mg_b),
                b(&self.mg_links),
                b(&self.mg_diag),
                b(q),
                b(&self.d),
                b(&self.ad),
                b(&self.dots[0]),
                b(&self.mg_part),
                b(&self.k),
                b(&self.mg_gate),
                val(&self.dots_stride[0]),
            ],
        );
    }
    #[cfg(not(target_os = "linux"))]
    fn solve_whole(&self, _: &Encoder, _: &Sea, _: &Buffer, _: usize, _: f32) {}
    /// The right-hand side is in levels[0].b and its size in `dots`.
    fn solve_begin(&self, enc: &Encoder, sea: &Sea) {
        let free = &self.free_args;
        let full = || Size::Listed(free, 0, CELLS);
        self.total(enc, 4, free);
        self.cycle(enc, free);
        self.run(
            enc,
            "direction_product_first",
            full(),
            &[b(&self.mg_list), val(sea), b(&self.d), b(&self.mg_b), b(&self.mg_x), b(&self.dots[0])],
        );
        self.total(enc, 0, free);
    }
    fn solve_round(&self, enc: &Encoder, sea: &Sea, q: &Buffer, tolerance: f32) {
        let (args, levels) = (&self.loop_args, self.levels.len() as u32);
        let full = || Size::Listed(args, 0, CELLS);
        let one_at = (self.levels.len() + 1) * 12;
        self.run(
            enc,
            "apply",
            full(),
            &[
                b(&self.mg_list),
                val(sea),
                b(&self.d),
                b(&self.mg_links),
                b(&self.mg_diag),
                b(&self.ad),
                b(&self.dots[0]),
            ],
        );
        self.total(enc, 1, args);
        self.run(
            enc,
            "advance",
            full(),
            &[
                b(&self.mg_list),
                val(sea),
                b(&self.k),
                b(q),
                b(&self.mg_b),
                b(&self.d),
                b(&self.ad),
                b(&self.dots[0]),
                b(&self.mg_diag),
                b(&self.mg_x),
            ],
        );
        self.total(enc, 3, args);
        self.run(
            enc,
            "check",
            Size::Listed(args, one_at, [1, 1, 1]),
            &[val(&levels), val(&tolerance), b(&self.k), b(args)],
        );
        self.cycle(enc, args);
        self.run(
            enc,
            "products_2",
            full(),
            &[
                b(&self.mg_list),
                val(sea),
                b(&self.mg_x),
                b(&self.ad),
                b(&self.mg_b),
                b(&self.dots[0]),
                val(&self.dots_stride[0]),
            ],
        );
        self.total_2(enc, [5, 0], args);
        self.run(
            enc,
            "direction",
            full(),
            &[b(&self.mg_list), val(sea), val(&0i32), b(&self.k), b(&self.d), b(&self.mg_x)],
        );
    }
    fn arm(&self, enc: &Encoder, out: &Buffer) {
        self.run(
            enc,
            "loop_args",
            Size::Threads([1, 1, 1]),
            &[val(&(self.levels.len() as u32)), b(&self.free_args), b(out)],
        );
    }

    /// Move on by `seconds`, in as many steps as the fastest water needs.
    pub fn advance(&mut self, seconds: f64, objects: &[Object], clock: &Clock) -> Result<Report, Diagnostic> {
        if !self.peak.is_finite() {
            return Err(Diagnostic::error(
                "NOT_A_NUMBER",
                format!("t={:.4}", self.time),
                "water is put in with a speed that is not a number",
            ));
        }
        let mut sum = Report::default();
        let mut left = seconds;
        while left > 1e-9 {
            // Falling water speeds up within the step too.
            let fast = self.peak + self.settings.gravity.length() * left.min(0.02);
            let most = self.settings.reach * self.grid.h / fast.max(1e-6);
            let dt = left / (left / most).ceil().max(1.0);
            let r = autoreleasepool(|_| self.step(dt, objects, clock))?;
            left -= dt;
            sum = Report {
                iterations: sum.iterations + r.iterations,
                steps: sum.steps + 1,
                seconds: sum.seconds + r.seconds,
                left: sum.left.max(r.left),
                unfinished: sum.unfinished + r.unfinished,
                fullest: sum.fullest.max(r.fullest),
                crowded: sum.crowded.max(r.crowded),
                ..r
            };
        }
        self.last.set(sum);
        Ok(sum)
    }

    fn step(&mut self, dt: f64, objects: &[Object], clock: &Clock) -> Result<Report, Diagnostic> {
        if !self.movers.is_empty() || !self.carried.is_empty() {
            self.place_solids(objects, clock, self.time + dt)?;
        }
        self.grow(self.count)?;
        let sea = self.sea(dt);
        let (n, nb, blocks) = (self.grid.n, self.nb, self.blocks);
        let levels = self.levels.len();
        let top = &self.levels[0];
        let (full, live) = (|| Size::Listed(&top.args, 0, CELLS), || Size::Listed(&self.live_args, 0, CELLS));
        let one = || Size::Threads([1, 1, 1]);
        let spot = &self.spot[0];
        let motion = &self.motion[0];
        let swirl = &self.swirl[0];
        let edge =
            |a: usize, pad: usize, deep: usize| Size::Threads([n[(a + 1) % 3] + pad, n[(a + 2) % 3] + pad, deep]);
        let program = self.program.as_ref();
        let before = |enc: &Encoder| {
            // Last step's blocks go back to being air, then this step's are listed.
            for l in &self.levels {
                self.run(
                    enc,
                    "forget",
                    Size::Listed(&l.args, 0, CELLS),
                    &[
                        Arg::At(&self.mg_list, l.list_at * 4),
                        val(&l.n),
                        val(&l.nb),
                        Arg::At(&self.mg_x, l.at * 4),
                        Arg::At(&self.mg_diag, l.at * 4),
                        Arg::At(&self.mg_links, l.at * 4),
                    ],
                );
            }
            self.run(
                enc,
                "forget_top",
                live(),
                &[
                    b(&self.live),
                    val(&top.n),
                    val(&top.nb),
                    b(&self.crash),
                    b(&self.d),
                    b(&self.wet),
                    b(&self.rho),
                    b(&self.layer),
                ],
            );
            for l in &self.levels[1..] {
                self.run(
                    enc,
                    "coarse_unlist",
                    Size::Listed(&l.args, 0, [1; 3]),
                    &[Arg::At(&self.mg_list, l.list_at * 4), b(&l.flag)],
                );
                self.run(enc, "zero_args", one(), &[b(&l.args), val(&1u32)]);
            }
            self.run(enc, "clear_counts", Size::Threads([8, 1, 1]), &[b(&self.tally)]);
            for (find, list, args) in
                [("find_full", &self.mg_list, &top.args), ("find_live", &self.live, &self.live_args)]
            {
                self.run(
                    enc,
                    find,
                    if find == "find_full" { Size::Threads([blocks, 1, 1]) } else { Size::Threads(nb) },
                    &[val(&sea), b(&self.start), b(&self.flag)],
                );
                self.scan(enc, &self.flag, blocks + 1, &self.flag_sums);
                self.run(
                    enc,
                    "make_list",
                    Size::Threads([blocks + 1, 1, 1]),
                    &[b(&self.flag), b(list), b(args), val(&(blocks as u32))],
                );
            }
            for l in 1..levels {
                let (v, m) = (&self.levels[l - 1], &self.levels[l]);
                self.run(
                    enc,
                    "coarse_list",
                    Size::Listed(&v.args, 0, [1; 3]),
                    &[
                        Arg::At(&self.mg_list, v.list_at * 4),
                        val(&v.nb),
                        val(&m.nb),
                        b(&m.flag),
                        Arg::At(&self.mg_list, m.list_at * 4),
                        b(&m.args),
                    ],
                );
            }
            // Work sizes of all levels in one place.
            let at = |l: usize| b(&self.levels[l.min(levels - 1)].args);
            self.run(
                enc,
                "gather_args",
                one(),
                &[val(&(levels as u32)), b(&self.free_args), at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)],
            );
            // Particles to grid, then everything that pushes.
            self.launch(
                enc,
                "gather",
                &self.kernels["gather"],
                Size::Listed(&top.args, 0, [256, 1, 1]),
                &[b(&self.mg_list), val(&sea), b(&self.start), b(spot), b(motion), b(swirl), b(&self.sum)],
                360 * 8 * 4,
            );
            self.run(
                enc,
                "settle",
                live(),
                &[
                    b(&self.live),
                    val(&sea),
                    b(&self.sum),
                    b(&self.u),
                    b(&self.old),
                    b(&self.rho),
                    b(&self.layer),
                    b(&self.gate),
                    b(&self.wet),
                    b(&self.start),
                    b(&self.bubbly),
                ],
            );
            for a in 0..3 {
                self.run(
                    enc,
                    "settle_edge",
                    edge(a, 2, 2),
                    &[val(&sea), val(&(a as i32)), b(&self.sum), b(&self.u), b(&self.old), b(&self.layer)],
                );
            }
            self.run(enc, "fall", live(), &[b(&self.live), val(&sea), b(&self.u), b(&self.layer)]);
            if let Some(p) = program {
                p.push(self, enc, dt);
            }
            for high in [0i32, 1] {
                let wall = |feed: &Buffer, size, counted: bool, args: &Buffer| {
                    self.run(
                        enc,
                        "feed_wall",
                        size,
                        &[
                            val(&sea),
                            b(feed),
                            b(&self.u),
                            b(&self.layer),
                            b(&self.wet),
                            val(&high),
                            val(&counted),
                            b(args),
                            b(&self.gate),
                            b(&self.crash),
                            b(&self.dist),
                        ],
                    )
                };
                if self.feeds > 0 {
                    wall(&self.feed, Size::Threads([self.feeds, 1, 1]), false, &self.feed);
                }
                if let Some((list, args)) = program.and_then(|p| p.sources()) {
                    wall(list, Size::Listed(args, 0, [64, 1, 1]), true, args);
                }
            }
            // The matrix, on every level.
            self.run(
                enc,
                "connect",
                full(),
                &[
                    b(&self.mg_list),
                    val(&sea),
                    b(&self.gate),
                    b(&self.wet),
                    b(&self.rho),
                    b(&self.mg_links),
                    b(&self.mg_diag),
                    b(&self.q),
                    b(&self.d),
                    b(&self.push),
                ],
            );
            for l in 1..levels {
                let (v, m) = (&self.levels[l - 1], &self.levels[l]);
                self.run(
                    enc,
                    "connect_coarse",
                    Size::Listed(&m.args, 0, CELLS),
                    &[
                        Arg::At(&self.mg_list, m.list_at * 4),
                        val(&v.n),
                        val(&m.n),
                        val(&m.nb),
                        Arg::At(&self.mg_links, v.at * 4),
                        Arg::At(&self.mg_diag, v.at * 4),
                        Arg::At(&self.mg_links, m.at * 4),
                        Arg::At(&self.mg_diag, m.at * 4),
                    ],
                );
            }
            let whole = self.use_whole();
            // Even out the spacing first: it shares the matrix, and needs only a rough answer.
            if !whole {
                self.arm(enc, &self.loop_args);
            }
            self.run(
                enc,
                "shift_start",
                full(),
                &[
                    b(&self.mg_list),
                    val(&sea),
                    b(&self.rho),
                    b(&self.mg_links),
                    b(&self.mg_diag),
                    b(&self.slack),
                    b(&self.mg_b),
                    b(&self.dots[0]),
                    b(&self.mg_x),
                ],
            );
            if whole {
                self.solve_whole(enc, &sea, &self.slack, 2, 0.05);
            } else {
                self.solve_begin(enc, &sea);
                for _ in 0..2 {
                    self.solve_round(enc, &sea, &self.slack, 0.05);
                }
            }
            self.run(enc, "clear_shift", live(), &[b(&self.live), val(&sea), b(&self.shift)]);
            self.subtract(enc, &sea, &self.shift, &self.slack, 1);
            // Now the pressure, starting from the last step's.
            self.run(enc, "clear_counts", Size::Threads([16, 1, 1]), &[b(&self.k)]);
            if !whole {
                self.arm(enc, &self.loop_args);
            }
            self.run(
                enc,
                "residual_start",
                full(),
                &[
                    b(&self.mg_list),
                    val(&sea),
                    b(&self.u),
                    b(&self.gate),
                    b(&self.push),
                    b(&self.mg_links),
                    b(&self.mg_diag),
                    b(&self.q),
                    b(&self.mg_b),
                    b(&self.dots[0]),
                    b(&self.crash),
                    b(&self.wet),
                    b(&self.mg_x),
                ],
            );
            if !whole {
                self.solve_begin(enc, &sea);
            }
        };
        // Submit about as many rounds as the last step needed; more only if that falls short.
        let k = Self::view::<f32>(&self.k);
        let tolerance = self.settings.tolerance as f32;
        let whole = self.use_whole();
        let mut rounds = self.guess.min(self.most_rounds);
        let mut seconds = self.encode(|enc| {
            before(enc);
            if whole {
                self.solve_whole(enc, &sea, &self.q, self.most_rounds, tolerance);
            } else {
                for _ in 0..rounds {
                    self.solve_round(enc, &sea, &self.q, tolerance);
                }
            }
        })?;
        #[cfg(target_os = "linux")]
        if whole && Self::view::<u32>(&self.mg_gate)[2] != 0 {
            return Err(fail("mgpcg_whole", "cooperative grid_barrier timed out"));
        }
        if !whole {
            while k[3] > tolerance * tolerance * k[4] && rounds < self.most_rounds {
                seconds += self.encode(|enc| {
                    for _ in 0..6 {
                        self.solve_round(enc, &sea, &self.q, tolerance);
                    }
                })?;
                rounds += 6;
            }
        }
        let iterations = k[6] as usize;
        let (ended, left) = judge(k, tolerance);
        match ended {
            Ended::Solved | Ended::AtLimit => {}
            Ended::BrokenDown => {
                return Err(Diagnostic::error(
                    "PRESSURE_FAILED",
                    format!("t={:.4}", self.time),
                    format!(
                        "the pressure solve broke down after {iterations} rounds with {left:.2} of the error left. A slightly different `cell`, such as 5% larger, often gets past it"
                    ),
                ));
            }
            Ended::NotANumber => {
                return Err(Diagnostic::error(
                    "PRESSURE_FAILED",
                    format!("t={:.4}", self.time),
                    format!(
                        "the pressure is not a number after {iterations} rounds: look at the forces and at the speeds of sources and moving solids"
                    ),
                ));
            }
        }
        if !self.carried.is_empty() {
            // Twice the pressure of water that has fallen through the whole box, as when it is thrown back, or comes in
            // that fast.
            let fall: f64 = (0..3).map(|a| self.settings.gravity[a].abs() * self.grid.n[a] as f64 * self.grid.h).sum();
            let most = (dt * (2.0 * fall + self.swift * self.swift) / self.grid.h) as f32;
            for _ in 0..4 {
                let top = &self.levels[0];
                Self::view::<u32>(&self.giving)[0] = 0;
                seconds += self.encode(|enc| {
                    self.run(enc, "clear_counts", Size::Threads([16, 1, 1]), &[b(&self.k)]);
                    self.run(
                        enc,
                        "give_in",
                        Size::Listed(&top.args, 0, CELLS),
                        &[
                            b(&self.mg_list),
                            val(&sea),
                            val(&most),
                            b(&self.mg_diag),
                            b(&self.q),
                            b(&self.mg_b),
                            b(&self.giving),
                            b(&self.dots[0]),
                            b(&self.mg_x),
                        ],
                    );
                })?;
                let gave = Self::view::<u32>(&self.giving)[0];
                if gave == 0 {
                    break;
                }
                self.gave_in += gave as u64;
                seconds += self.encode(|enc| {
                    for l in 1..levels {
                        let (v, m) = (&self.levels[l - 1], &self.levels[l]);
                        self.run(
                            enc,
                            "connect_coarse",
                            Size::Listed(&m.args, 0, CELLS),
                            &[
                                Arg::At(&self.mg_list, m.list_at * 4),
                                val(&v.n),
                                val(&m.n),
                                val(&m.nb),
                                Arg::At(&self.mg_links, v.at * 4),
                                Arg::At(&self.mg_diag, v.at * 4),
                                Arg::At(&self.mg_links, m.at * 4),
                                Arg::At(&self.mg_diag, m.at * 4),
                            ],
                        );
                    }
                    if whole {
                        self.solve_whole(enc, &sea, &self.q, 12, 0.02);
                    } else {
                        self.arm(enc, &self.loop_args);
                        self.solve_begin(enc, &sea);
                        for _ in 0..12 {
                            self.solve_round(enc, &sea, &self.q, 0.02);
                        }
                    }
                })?;
                let (ended, _) = judge(Self::view::<f32>(&self.k), 0.02);
                if !matches!(ended, Ended::Solved | Ended::AtLimit) {
                    return Err(Diagnostic::error(
                        "PRESSURE_FAILED",
                        format!("t={:.4}", self.time),
                        "the pressure solve broke down where pieces close on water",
                    ));
                }
            }
        }
        // Room for what the sources may bring: how many cells they have is known by now.
        let made = self.feeds
            + self
                .program
                .as_ref()
                .and_then(|p| p.sources())
                .map_or(0, |(_, args)| Self::view::<u32>(args)[3] as usize);
        self.grow(self.count + made * 24)?;
        let [spot, spot2] = &self.spot;
        let [motion, motion2] = &self.motion;
        let [swirl, swirl2] = &self.swirl;
        let live = || Size::Listed(&self.live_args, 0, CELLS);
        let after = |enc: &Encoder| {
            if !self.carried.is_empty() {
                let top = &self.levels[0];
                self.run(
                    enc,
                    "wall_push",
                    Size::Listed(&top.args, 0, CELLS),
                    &[
                        b(&self.mg_list),
                        val(&sea),
                        b(&self.gate),
                        b(&self.dist),
                        b(&self.mg_diag),
                        b(&self.q),
                        b(&self.wet),
                        b(&self.rho),
                        b(&self.who),
                        b(&self.middle),
                        b(&self.pushes),
                    ],
                );
                self.run(
                    enc,
                    "under",
                    Size::Threads(n),
                    &[
                        val(&sea),
                        b(&self.gate),
                        b(&self.dist),
                        b(&self.mg_diag),
                        b(&self.q),
                        b(&self.who),
                        b(&self.middle),
                        b(&self.lifts),
                    ],
                );
            }
            self.subtract(enc, &sea, &self.u, &self.q, 0);
            for r in 1..=5i32 {
                self.run(enc, "spread", live(), &[b(&self.live), val(&sea), val(&r), b(&self.u), b(&self.layer)]);
            }
            if self.settings.spray > 0.0 && self.settings.white_room > 0 {
                let room = self.settings.white_room as u32;
                self.run(
                    enc,
                    "drift",
                    Size::Threads([self.whites, 1, 1]),
                    &[
                        val(&sea),
                        b(&self.white[0]),
                        b(&self.white[1]),
                        Arg::At(&self.tally, 8),
                        b(&self.u),
                        b(&self.rho),
                        b(&self.layer),
                        b(&self.dist),
                    ],
                );
                self.run(
                    enc,
                    "shed",
                    Size::Threads([self.count, 1, 1]),
                    &[
                        val(&sea),
                        b(spot),
                        b(motion),
                        b(&self.rho),
                        b(&self.white[1]),
                        Arg::At(&self.tally, 8),
                        val(&room),
                    ],
                );
            }
            self.run(enc, "curve", live(), &[b(&self.live), val(&sea), b(&self.rho), b(&self.bend)]);
            self.run(enc, "clear_counts", Size::Threads([self.slots, 1, 1]), &[b(&self.start)]);
            self.run(
                enc,
                "move",
                Size::Threads([self.count, 1, 1]),
                &[
                    val(&sea),
                    b(spot),
                    b(motion),
                    b(swirl),
                    b(&self.u),
                    b(&self.old),
                    b(&self.shift),
                    b(&self.layer),
                    b(&self.rho),
                    b(&self.dist),
                    b(&self.push),
                    b(&self.start),
                    b(&self.place),
                    Arg::At(&self.tally, 0),
                    b(&self.crash),
                    b(&self.gate),
                    b(&self.bubbly),
                    b(&self.bend),
                ],
            );
            if let Some(soaked) = &self.soaked {
                if self.settings.spray > 0.0 && self.whites > 0 {
                    self.run(
                        enc,
                        "soak_drops",
                        Size::Threads([self.whites, 1, 1]),
                        &[val(&sea), b(&self.white[0]), b(&self.dist), b(soaked)],
                    );
                }
                self.run(
                    enc,
                    "soak",
                    Size::Threads([self.count, 1, 1]),
                    &[val(&sea), b(spot), b(&self.dist), b(soaked)],
                );
            }
            let room = (self.room - self.count) as u32;
            for flowing in [0i32, 1] {
                let pour = |feed: &Buffer, size, counted: bool, args: &Buffer| {
                    self.run(
                        enc,
                        "pour",
                        size,
                        &[
                            val(&sea),
                            b(feed),
                            b(spot),
                            b(motion),
                            b(swirl),
                            b(&self.start),
                            b(&self.place),
                            Arg::At(&self.tally, 4),
                            val(&room),
                            b(&self.dist),
                            b(&self.wet),
                            b(&self.gate),
                            val(&counted),
                            b(args),
                            val(&flowing),
                        ],
                    )
                };
                if self.feeds > 0 {
                    pour(&self.feed, Size::Threads([self.feeds, 1, 1]), false, &self.feed);
                }
                if let Some((list, args)) = self.program.as_ref().and_then(|p| p.sources()) {
                    pour(list, Size::Listed(args, 0, [64, 1, 1]), true, args);
                }
            }
            self.scan(enc, &self.start, self.slots, &self.sums);
            self.run(
                enc,
                "arrange",
                Size::Threads([self.room, 1, 1]),
                &[
                    val(&sea),
                    b(&self.start),
                    b(&self.place),
                    b(spot),
                    b(motion),
                    b(swirl),
                    b(spot2),
                    b(motion2),
                    b(swirl2),
                    Arg::At(&self.tally, 4),
                ],
            );
        };
        seconds += self.encode(after)?;
        let t = Self::view::<u32>(&self.tally);
        let (peak, lost) = (larger(f32::from_bits(t[0]) as f64, self.feed_peak()), t[5]);
        let whites = (t[2] as usize).min(self.settings.white_room);
        self.guess = iterations + 1;
        self.fullest = t[3];
        self.count = Self::view::<u32>(&self.start)[self.slots - 1] as usize;
        (self.whites, self.peak) = (whites, peak);
        if lost > 0 {
            return Err(Diagnostic::error(
                "NOT_A_NUMBER",
                format!("t={:.4}", self.time),
                format!(
                    "the place or speed of {lost} particles of water is not a number: look at the forces of the shot's program"
                ),
            ));
        }
        // Nothing in a scene of meters moves this fast; say where it happened while the place is still known.
        if !(self.peak < 2000.0) {
            let (spots, moves) = self.particles();
            let speed = |i: usize| {
                let v = moves[i].v.iter().map(|x| x * x).sum::<f32>();
                if v.is_finite() { v } else { f32::MAX }
            };
            let at = (0..spots.len()).max_by(|a, b| speed(*a).total_cmp(&speed(*b))).map_or(String::new(), |i| {
                let p = self.grid.origin + DVec3::from_array(spots[i].x.map(f64::from)) * self.grid.h;
                format!(" near ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z)
            });
            return Err(Diagnostic::error(
                "DIVERGED",
                format!("t={:.4}", self.time),
                format!(
                    "the water ran away{at}: look for forces or speeds that are far too large, or a source shut in by solids"
                ),
            ));
        }
        for p in [&mut self.spot, &mut self.motion, &mut self.swirl, &mut self.white] {
            p.swap(0, 1);
        }
        self.time += dt;
        self.steps += 1;
        Ok(Report {
            particles: self.count,
            white: self.whites,
            iterations,
            steps: 1,
            seconds,
            peak: self.peak,
            left,
            unfinished: (ended == Ended::AtLimit) as usize,
            fullest: self.fullest as usize,
            crowded: t[4] as usize,
            live: Self::view::<u32>(&self.live_args)[0] as usize * 128,
        })
    }
    fn feed_peak(&self) -> f64 {
        Self::view::<[f32; 4]>(&self.feed)[..self.feeds]
            .iter()
            .fold(0.0, |p, f| f[..3].iter().fold(p, |p: f64, v| larger(p, v.abs() as f64)))
    }
    fn subtract(&self, enc: &Encoder, sea: &Sea, u: &Buffer, q: &Buffer, kind: i32) {
        self.run(
            enc,
            "subtract",
            Size::Listed(&self.live_args, 0, CELLS),
            &[
                b(&self.live),
                val(sea),
                b(u),
                b(&self.gate),
                b(&self.push),
                b(q),
                b(&self.wet),
                b(&self.rho),
                b(&self.layer),
                val(&kind),
            ],
        );
        let n = self.grid.n;
        for a in 0..3 {
            self.run(
                enc,
                "subtract_edge",
                Size::Threads([n[(a + 1) % 3], n[(a + 2) % 3], 1]),
                &[
                    val(sea),
                    val(&(a as i32)),
                    b(u),
                    b(&self.gate),
                    b(q),
                    b(&self.wet),
                    b(&self.rho),
                    b(&self.layer),
                    val(&kind),
                ],
            );
        }
    }

    pub fn set_program(&mut self, p: crate::water_program::Hooks) {
        self.program = Some(p);
    }
    /// Values of the program's `P`, in order, and the frame it is.
    pub fn set_values(&mut self, values: &[f32], frame: f64) {
        self.frame = frame;
        if let Some(p) = &mut self.program {
            p.values = values.to_vec();
        }
    }
    /// Cells the program fills at the start.
    pub fn filled(&self) -> Result<Vec<(usize, DVec3)>, Diagnostic> {
        self.program.as_ref().map_or(Ok(vec![]), |p| p.filled(self))
    }
    /// How full of water it is around `x`, in cells: 0 in the air, 1 inside. For one place; `flying` asks it for all
    /// drops on the GPU.
    pub fn wetness(&self, x: [f32; 3]) -> f32 {
        let n = self.grid.n;
        let rho = Self::view::<f32>(&self.rho);
        let p = [0, 1, 2].map(|a| (x[a] - 0.5).clamp(0.0, (n[a] - 1) as f32));
        let c = p.map(|p| p as usize);
        let i = ((c[2] + 1) * (n[1] + 2) + c[1] + 1) * (n[0] + 2) + c[0] + 1;
        (0..8)
            .map(|k| {
                let e = [k & 1, k >> 1 & 1, k >> 2];
                let w: f32 = (0..3)
                    .map(|a| {
                        let f = p[a] - c[a] as f32;
                        if e[a] == 1 { f } else { 1.0 - f }
                    })
                    .product();
                w * rho[i + e[0] + (e[1] + e[2] * (n[1] + 2)) * (n[0] + 2)]
            })
            .sum()
    }
    pub(crate) fn step_number(&self) -> u32 {
        self.steps
    }
    fn fields(&self) -> Fields<'_> {
        Fields { u: &self.u, layer: &self.layer, rho: &self.rho, dist: &self.dist }
    }
    /// Ways for a program's own kernels to run: on live blocks, on every cell, on what it made, and by themselves.
    pub(crate) fn on_live<'a>(
        &'a self,
        enc: &Encoder,
        name: &'static str,
        kernel: &Pipeline,
        bind: &dyn Fn(&Encoder),
        args: impl FnOnce(&'a Buffer, Fields<'a>) -> Vec<Arg<'a>>,
    ) {
        self.launch_with(
            enc,
            name,
            kernel,
            Size::Listed(&self.live_args, 0, CELLS),
            &args(&self.live, self.fields()),
            0,
            bind,
        );
    }
    pub(crate) fn on_all<'a>(
        &'a self,
        enc: &Encoder,
        name: &'static str,
        kernel: &Pipeline,
        bind: &dyn Fn(&Encoder),
        args: impl FnOnce(Fields<'a>) -> Vec<Arg<'a>>,
        tally: &Buffer,
    ) {
        self.run(enc, "zero_args", Size::Threads([1, 1, 1]), &[b(tally), val(&1u32)]);
        self.launch_with(enc, name, kernel, Size::Threads(self.grid.n), &args(self.fields()), 0, bind);
    }
    pub(crate) fn on_one(&self, enc: &Encoder, name: &'static str, kernel: &Pipeline, args: &Buffer) {
        self.launch(enc, name, kernel, Size::Threads([1, 1, 1]), &[b(args)], 0);
    }
    pub(crate) fn once<'a>(
        &'a self,
        kernel: &Pipeline,
        bind: &dyn Fn(&Encoder),
        n: [usize; 3],
        args: impl FnOnce(Fields<'a>) -> Vec<Arg<'a>>,
    ) -> Result<(), Diagnostic> {
        self.encode(|enc| {
            self.launch_with(enc, "program fill", kernel, Size::Threads(n), &args(self.fields()), 0, bind)
        })
        .map(|_| ())
    }

    /// Distance from the water in fine cells, below 0 inside, and grains of foam, at the corners of a grid `ratio`
    /// times finer. `size`: how far the surface lies outside the outermost particles, in cells. `smooth`: rounds of
    /// smoothing.
    pub(crate) fn shape(&self, ratio: usize, size: f64, smooth: usize) -> Result<f64, Diagnostic> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Shape {
            n: [i32; 4],
            ratio: f32,
            reach: f32,
            size: f32,
            pad: f32,
        }
        let n = self.grid.n.map(|x| x * ratio);
        let total = n.iter().map(|x| x + 1).product::<usize>();
        let coarse_total = self.grid.n.iter().map(|x| x + 2).product::<usize>();
        let need_lens = self.count.max(1);
        let mut skin_ref = self.skin.borrow_mut();
        if skin_ref.as_ref().is_none_or(|s| s.ratio != ratio) {
            *skin_ref = Some(Skin {
                ratio,
                sum: self.private_buffer(total * 4)?,
                a: self.buffer(total * 4)?,
                b: self.private_buffer(total * 4)?,
                foam: self.buffer(total * 4)?,
                milk: self.buffer(total * 4)?,
                band_a: self.private_buffer(coarse_total)?,
                band_b: self.private_buffer(coarse_total)?,
                band_inner: self.private_buffer(coarse_total)?,
                band_near4: self.private_buffer(coarse_total)?,
                picked: self.private_buffer(need_lens * 4)?,
                pick_args: self.private_buffer(16)?,
                lens: self.private_buffer(need_lens * 48)?,
                lens_room: need_lens,
            });
        } else if let Some(s) = skin_ref.as_mut()
            && s.lens_room < need_lens
        {
            s.picked = self.private_buffer(need_lens * 4)?;
            s.lens = self.private_buffer(need_lens * 48)?;
            s.lens_room = need_lens;
        }
        let skin = skin_ref.as_ref().unwrap();
        let k = Shape {
            n: four(n),
            ratio: ratio as f32,
            reach: 1.25 * ratio as f32,
            size: (size * ratio as f64) as f32,
            pad: 0.0,
        };
        let sea = self.sea(0.0);
        let gn = self.grid.n;
        let r_shape = ((2 * smooth).div_ceil(ratio)).max(1) as i32;
        let dilate = |enc: &Encoder, src: &Buffer, tmp: &Buffer, dst: &Buffer, rad: i32| {
            self.run(enc, "skin_band_dilate", Size::Threads(gn), &[val(&sea), val(&[0i32, rad]), b(src), b(tmp)]);
            self.run(enc, "skin_band_dilate", Size::Threads(gn), &[val(&sea), val(&[1i32, rad]), b(tmp), b(dst)]);
            self.run(enc, "skin_band_dilate", Size::Threads(gn), &[val(&sea), val(&[2i32, rad]), b(dst), b(tmp)]);
            // Swap so final result is in `tmp`; caller knows output buffer.
        };
        autoreleasepool(|_| {
            self.encode(|enc| {
                // 1. Build surface band on coarse grid: seed air/solid/boundary, dilate by r_shape (+ bubble depth 4), then +2 for splat.
                self.run(
                    enc,
                    "skin_band_seed",
                    Size::Threads(gn),
                    &[val(&sea), b(&self.rho), b(&self.gate), b(&skin.band_a)],
                );
                // band_inner = dilate(band_a, r_shape)
                dilate(enc, &skin.band_a, &skin.band_inner, &skin.band_b, r_shape);
                // If r_shape < 4, also include bubbly cells within 4 coarse cells of surface (for skin_white's 4-cell inward march).
                if r_shape < 4 {
                    dilate(enc, &skin.band_a, &skin.band_near4, &skin.band_b, 4);
                    self.run(
                        enc,
                        "skin_band_bubble",
                        Size::Threads(gn),
                        &[val(&sea), b(&skin.band_near4), b(&self.bubbly), b(&skin.band_inner)],
                    );
                }
                // band_a = splat band = dilate(band_inner, 2)
                dilate(enc, &skin.band_inner, &skin.band_a, &skin.band_b, 2);
                self.run(enc, "clear_counts", Size::Threads([4, 1, 1]), &[b(&skin.pick_args)]);
                self.run(
                    enc,
                    "skin_pick",
                    Size::Threads([self.count, 1, 1]),
                    &[val(&sea), b(&self.spot[0]), b(&skin.band_a), b(&skin.picked), b(&skin.pick_args)],
                );
                self.run(enc, "skin_pack", Size::Threads([1, 1, 1]), &[b(&skin.pick_args)]);
                self.run(enc, "clear_counts", Size::Threads([total, 1, 1]), &[b(&skin.milk)]);
                self.run(
                    enc,
                    "skin_lens",
                    Size::Listed(&skin.pick_args, 0, [256, 1, 1]),
                    &[
                        val(&sea),
                        val(&k),
                        b(&self.spot[0]),
                        b(&self.swirl[0]),
                        b(&self.start),
                        b(&skin.lens),
                        b(&skin.picked),
                        b(&skin.pick_args),
                    ],
                );
                self.run(
                    enc,
                    "skin_add",
                    Size::Listed(&skin.pick_args, 0, [256, 1, 1]),
                    &[val(&sea), val(&k), b(&skin.lens), b(&skin.sum), b(&skin.milk), b(&skin.pick_args)],
                );
                self.run(
                    enc,
                    "skin_shape",
                    Size::Threads(n.map(|x| x + 1)),
                    &[val(&sea), val(&k), b(&skin.sum), b(&skin.a), b(&skin.milk), b(&skin.band_inner)],
                );
                for i in 0..smooth * 2 {
                    let (from, to) = if i % 2 == 0 { (&skin.a, &skin.b) } else { (&skin.b, &skin.a) };
                    self.run(
                        enc,
                        "skin_smooth",
                        Size::Threads(n.map(|x| x + 1)),
                        &[val(&sea), val(&k), val(&0.5f32), b(from), b(to), b(&skin.band_inner)],
                    );
                }
                self.run(enc, "clear_counts", Size::Threads([total, 1, 1]), &[b(&skin.foam)]);
                if self.whites > 0 {
                    self.run(
                        enc,
                        "skin_foam",
                        Size::Threads([self.whites, 1, 1]),
                        &[val(&sea), val(&k), b(&self.white[0]), b(&skin.foam)],
                    );
                }
            })
        })
    }
    /// How white each point of the drawn surface is, written beside its normal.
    pub(crate) fn whiten(
        &self,
        skin: &Skin,
        mesh: &crate::mesher::Mesh,
        places: &crate::mesher::Places,
        foam: f64,
    ) -> Result<f64, Diagnostic> {
        if mesh.count[0] == 0 {
            return Ok(0.0);
        }
        let n = four(self.grid.n.map(|x| x * skin.ratio));
        let look = [skin.ratio as f32, foam as f32];
        autoreleasepool(|_| {
            self.encode(|enc| {
                self.run(
                    enc,
                    "skin_white",
                    Size::Threads([mesh.count[0], 1, 1]),
                    &[
                        val(&n),
                        val(&look),
                        b(&skin.milk),
                        b(&skin.foam),
                        b(&places.cells),
                        b(&places.place),
                        b(&mesh.normals),
                    ],
                )
            })
        })
    }
    /// Particles, in the order of their cells.
    pub fn particles(&self) -> (&[Spot], &[Motion]) {
        (&Self::view(&self.spot[0])[..self.count], &Self::view(&self.motion[0])[..self.count])
    }
    /// Spray, foam and bubbles, in an order that is the same in every run.
    pub fn whitewater(&self) -> Vec<White> {
        // SAFETY: that many are there, and every step waits for the GPU.
        let mut w: Vec<White> = unsafe { crate::gas_gpu::copied(&self.white[0], self.whites) };
        w.par_sort_unstable_by_key(|w| (w.id, w.x.map(f32::to_bits)));
        w
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    /// More room must keep every byte of what each particle carries.
    /// Far more particles in a cell than 32 bits of weight were made for: the grid must still count them all.
    #[test]
    fn crowded_cells_do_not_wrap_the_sums() {
        let grid = Grid { n: [16, 16, 16], h: 0.05, origin: DVec3::ZERO };
        let mut w = Water::new(grid, Settings { gravity: DVec3::ZERO, ..Default::default() }).unwrap();
        w.set_solids(&[], &[], &stoked_core::time::Clock { fps: stoked_core::time::Fps(24, 1), start: 1 }).unwrap();
        let cells: Vec<usize> =
            (0..grid.cells()).filter(|i| grid.cell(*i).iter().all(|c| (7..9).contains(c))).collect();
        for _ in 0..500 {
            w.fill(&cells, |_| Some(DVec3::new(1.0, 0.0, 0.0))).unwrap();
        }
        let r =
            w.advance(0.001, &[], &stoked_core::time::Clock { fps: stoked_core::time::Fps(24, 1), start: 1 }).unwrap();
        let rho = Water::view::<f32>(&w.rho);
        let (least, all) =
            (rho.iter().fold(0.0f32, |a, b| a.min(*b)), rho.iter().map(|x| *x as f64).sum::<f64>() * 8.0);
        println!(
            "{} in the fullest cell, {} crowded, least density {least}, {all:.0} of {} counted",
            r.fullest, r.crowded, w.count
        );
        assert!(r.fullest > 2048 && r.crowded >= 8, "the report does not say that cells are crowded");
        assert!(
            least >= 0.0 && (all / w.count as f64 - 1.0).abs() < 1e-3,
            "{all} of {} particles counted, least density {least}",
            w.count
        );
    }
    fn still() -> Water {
        let grid = Grid { n: [32, 32, 32], h: 0.05, origin: DVec3::ZERO };
        let mut w = Water::new(grid, Settings::default()).unwrap();
        w.set_solids(&[], &[], &TICK).unwrap();
        // A column that falls over, so that there is something to solve.
        let cells: Vec<usize> = (0..grid.cells())
            .filter(|i| {
                let c = grid.cell(*i);
                c[0] < 12 && c[2] < 24
            })
            .collect();
        w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
        w
    }
    const TICK: stoked_core::time::Clock = stoked_core::time::Clock { fps: stoked_core::time::Fps(24, 1), start: 1 };
    #[test]
    fn the_sums_of_a_solve_are_judged() {
        let good = [1.0, 1.0, 1.0, 1e-8, 1.0, 1.0f32];
        assert_eq!(judge(&good, 1e-3).0, Ended::Solved);
        assert_eq!(judge(&[0.0; 6], 1e-3), (Ended::Solved, 0.0));
        for i in 0..6 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut k = good;
                k[i] = bad;
                assert_eq!(judge(&k, 1e-3).0, Ended::NotANumber, "{bad} at {i}");
            }
        }
        let short = [1.0, 1.0, 1.0, 0.01, 1.0, 1.0];
        let (e, left) = judge(&short, 1e-3);
        assert!(e == Ended::AtLimit && (left - 0.1).abs() < 1e-6);
        for (i, v) in [(1, 0.0), (1, -1.0), (3, 1.5), (4, 0.0)] {
            let mut k = short;
            k[i] = v;
            assert_eq!(judge(&k, 1e-3).0, Ended::BrokenDown, "{v} at {i}");
        }
    }
    /// The loop takes a NaN for solved, and what is no number used to leave the box like water that ran out.
    #[test]
    fn what_is_not_a_number_stops_the_water() {
        let mut w = still();
        for _ in 0..3 {
            let r = w.advance(1.0 / 24.0, &[], &TICK).unwrap();
            assert_eq!(r.unfinished, 0);
        }
        let i = w.grid.cells() / 32 * 4 + 32 * 8 + 4;
        assert!(Water::view::<u8>(&w.wet)[i] > 0, "no water where the NaN goes");
        Water::view::<f32>(&w.q)[i] = f32::NAN;
        let e = w.advance(1.0 / 24.0, &[], &TICK).unwrap_err();
        println!("{e:?}");
        assert!(e.code == "PRESSURE_FAILED" && e.message.contains("not a number"), "{e:?}");
        for x in [f32::NAN, f32::INFINITY] {
            let mut w = still();
            w.advance(1.0 / 24.0, &[], &TICK).unwrap();
            Water::view::<Motion>(&w.motion[0])[100].v[1] = x;
            let e = w.advance(1.0 / 24.0, &[], &TICK).unwrap_err();
            println!("{x} in one particle: {e:?}");
            assert!(["NOT_A_NUMBER", "PRESSURE_FAILED", "DIVERGED"].contains(&e.code), "{e:?}");
        }
        let mut w = still();
        w.set_feeds(&[Feed { cells: vec![0], speed: DVec3::new(f64::NAN, 0.0, 1.0) }]).unwrap();
        assert_eq!(w.advance(1.0 / 24.0, &[], &TICK).unwrap_err().code, "NOT_A_NUMBER");
    }
    /// Too few rounds: with a usable answer the step is counted and says how much is left.
    #[test]
    fn a_solve_that_runs_out_of_rounds_is_counted() {
        let mut full = still();
        let r = full.advance(1.0 / 24.0, &[], &TICK).unwrap();
        assert!(r.unfinished == 0 && r.left <= 1.01 * full.settings.tolerance, "{r:?}");
        let mut w = still();
        w.most_rounds = 2;
        let r = w.advance(1.0 / 24.0, &[], &TICK).unwrap();
        println!("2 rounds: {} of {} steps unfinished, {:.3} left", r.unfinished, r.steps, r.left);
        assert!(r.unfinished > 0 && r.left > w.settings.tolerance && r.left < 1.0, "{r:?}");
    }
    /// Two boxes in one mesh, one on the other: in both is inside, below them is outside. The faces where they touch
    /// once counted as one, and all below was taken for inside.
    #[test]
    fn boxes_that_touch_are_solid_and_nothing_below_them() {
        let sides = [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ];
        let points: Vec<DVec3> = [-0.3, 0.0]
            .iter()
            .flat_map(|z| {
                (0..8).map(move |k| {
                    DVec3::new((k & 1) as f64 - 0.5, (k >> 1 & 1) as f64 - 0.5, (k >> 2) as f64 * 0.3 + z)
                })
            })
            .collect();
        let triangles: Vec<[u32; 3]> =
            [0, 8].iter().flat_map(|from| sides.map(|t: [u32; 3]| t.map(|k| k + from))).collect();
        let here = Pose { p: DVec3::ZERO, q: Default::default() };
        let o = Object {
            path: "/Set/Boxes".into(),
            material: "m".into(),
            bvh: stoked_core::scene::Bvh::build(&points, &triangles),
            shapes: vec![],
            points,
            triangles,
            colors: vec![],
            poses: vec![here],
            spin: None,
            ghost: false,
            offset_frames: 0.0,
        };
        let d = distances(&o, &here, [16; 3], 0.1, DVec3::new(-0.8, -0.8, -0.85));
        for (z, inside) in
            [(1, false), (4, false), (6, true), (8, true), (9, true), (11, true), (12, false), (15, false)]
        {
            let d = d[(z * 17 + 8) * 17 + 8];
            assert!((d < 0.0) == inside, "layer {z}: {d}");
        }
    }
    /// A wall that is pushed holds water from the first step on, up to its edges: pressure is depth, all the way to it.
    #[test]
    fn a_pushed_wall_holds_from_the_first_step() {
        let grid = Grid { n: [32, 16, 32], h: 0.05, origin: DVec3::ZERO };
        let mut w = Water::new(grid, Settings::default()).unwrap();
        w.set_solids(&[], &[], &TICK).unwrap();
        let wall = crate::solid::Solid::block(DVec3::new(1.0, 0.001, 0.0), DVec3::new(1.2, 0.799, 1.2));
        w.carry(
            vec![Carried {
                middle: wall.mass().center,
                solid: wall,
                poses: vec![Pose { p: DVec3::ZERO, q: Default::default() }],
            }],
            0.01,
            &TICK,
            &[],
        )
        .unwrap();
        let cells: Vec<usize> = (0..grid.cells())
            .filter(|i| {
                let c = grid.cell(*i);
                c[0] < 20 && c[2] < 20
            })
            .collect();
        w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
        w.advance(0.002, &[], &TICK).unwrap();
        let at = |x: usize, y: usize, z: usize| ((z + 1) * 18 + y + 1) * 34 + x + 1;
        for (x, y) in [(0, 8), (10, 8), (19, 8), (19, 0), (19, 15)] {
            let head = Water::view::<f32>(&w.q)[at(x, y, 0)] / 0.01962;
            println!("{x} {y}: {head:.3} cells of head at the bottom, 19.5 is right");
            assert!((head - 19.5).abs() < 0.2);
        }
        let p = w.take_pushes(1000.0)[1][0] / 0.002;
        println!("on the wall {p:.0} N, by hand {:.0}", 1000.0 * 9.81 * 0.5 * 0.8);
        assert!((p.x / 3924.0 - 1.0).abs() < 0.03, "{p}");
    }
    #[test]
    fn growing_keeps_records() {
        let mut w = Water::new(Grid { n: [16, 16, 16], h: 0.1, origin: DVec3::ZERO }, Settings::default()).unwrap();
        w.count = w.room.min(1000);
        let used = |w: &Water| [&w.spot[0], &w.motion[0], &w.swirl[0]].map(|b| b.clone());
        let write = |b: &Buffer, len: usize| {
            unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut u8, len) }
                .iter_mut()
                .enumerate()
                .for_each(|(i, x)| *x = (i * 7 % 251) as u8)
        };
        for (b, size) in used(&w).iter().zip(RECORDS) {
            write(b, w.count * size);
        }
        let need = w.room + 1;
        w.grow(need).unwrap();
        for (b, size) in used(&w).iter().zip(RECORDS) {
            assert!(
                Water::view::<u8>(b)[..w.count * size].iter().enumerate().all(|(i, x)| *x == (i * 7 % 251) as u8),
                "a record of {size} bytes was cut"
            );
            assert!(Water::view::<u8>(b).len() >= w.room * size, "no room for records of {size} bytes");
        }
    }
}
