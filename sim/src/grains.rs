//! Sand, snow, mud and soil on the GPU: a material point method whose materials are plain data.
use crate::{grains_program::Hooks, program::Pipeline};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, HashMap},
    ptr::NonNull,
};
use stoked_core::math::Same;
use stoked_core::{DMat3, DVec3, Diagnostic, scene::Pose};

pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
pub(crate) fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}
/// The solver's shader; part of the key of saved results.
pub const SOURCE: &str = include_str!("grains.metal");
const DEAD: u32 = u32::MAX;
/// Set in `Trait::kind` of a grain that bears on others but does not move.
pub const HELD: u32 = 1 << 31;
/// Set as well in one that is frozen to the ground and is never let go.
pub const ROOT: u32 = 1 << 30;
/// Pascals times seconds of pressing from which snow begins to stick, and at which it holds in full.
const PRESSED: [f32; 2] = [30.0, 300.0];

/// What a material is like. Pressures in Pa, angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Matter {
    /// Weight of a cubic meter as it lies, kg.
    pub density: f64,
    /// Weight of a cubic meter of what the grains themselves are made of, kg: with `density` it says how much of the
    /// heap is air.
    pub solid: f64,
    /// Steepest slope it holds without sticking together, and that angle when it flows: a larger one is
    /// reached with speed, a smaller one as it tears, so that it holds and then runs.
    pub angle: f64,
    pub flowing: f64,
    /// Shear stress it takes with nothing pressing on it: 0 is dry sand.
    pub bond: f64,
    /// Strain after which its bonds are mostly gone; and how unevenly bonds are spread (0 to 1), in lumps this wide,
    /// meters.
    pub brittle: f64,
    pub uneven: f64,
    pub lump: f64,
    /// Width of the blocks it breaks into, meters, 0 for none: bonds are weak along their borders and even within
    /// them, so that whole blocks come away.
    pub blocks: f64,
    /// Pressure that crushes it for good, 0 for never; how fast that hardens it; and how much crushing mends its
    /// bonds.
    pub cap: f64,
    pub harden: f64,
    pub stick: f64,
    /// Thickness when flowing, Pa s.
    pub thick: f64,
    /// Share of still air's real hold on grains that fly alone, each by its own width: 1 is on Earth, 0 is a vacuum.
    pub drag: f64,
    /// How readily it comes apart in the air, 0 to 1: grains stray to the side.
    pub spread: f64,
    /// Width of the coarsest grains, and of the finest, meters; as much of it is of each size between, by ratio.
    /// `fine` 0: all alike.
    pub grain: f64,
    pub fine: f64,
    /// Pull it takes to tear it off things that move, Pa: what it takes along and lets go of when they speed up. 0:
    /// nothing sticks.
    pub cling: f64,
    /// How closely torn material comes to lie again, 0 to 1: 1 is as dense as before, as disturbed snow does; 0 leaves
    /// it as loose as it landed.
    pub settle: f64,
    /// Share of the grains that fly off as pieces of their own when the material is torn open fast, 0 to 1, and how
    /// fast against the speed at which it is torn there.
    pub pieces: f64,
    pub toss: f64,
    /// How flat the pieces are that it breaks into, 0 to 0.95: 0 is lumps, 0.7 is plates 0.3 times as thick as wide.
    /// Flat ones fall slower.
    pub flat: f64,
    /// How much closer packing strengthens it: its bond grows with this power of its density, 2.4 for snow, and
    /// shearing it under a load that nearly crushes it packs it instead of tearing it. 0: shearing tears it under any
    /// load, and packing adds no bond.
    pub packs: f64,
}
impl Default for Matter {
    fn default() -> Self {
        Self::named("dry_sand").unwrap()
    }
}
impl Matter {
    /// The least speed of a push through the heap, m/s, at which it still packs under this load, Pa, and does not
    /// bounce on it: packing raises the pressure by `harden` times itself for each part it gets denser, and the spring
    /// has to be stiffer than that. 46 for powder under 40 kPa. 0 for what does not strengthen as it packs.
    pub fn least_sound(&self, load: f64) -> f64 {
        if self.packs > 0.0 && self.cap > 0.0 { (1.8 * self.harden * load / self.density).sqrt() } else { 0.0 }
    }
    pub const NAMES: [&'static str; 7] =
        ["dry_sand", "wet_sand", "gravel", "soil", "powder_snow", "packed_snow", "mud"];
    pub fn named(name: &str) -> Option<Self> {
        let sand = Self {
            density: 1600.0,
            solid: 2650.0,
            angle: 33.0,
            flowing: 38.0,
            bond: 0.0,
            brittle: 0.1,
            uneven: 0.0,
            lump: 0.1,
            blocks: 0.0,
            cap: 0.0,
            harden: 0.0,
            stick: 0.0,
            thick: 0.0,
            drag: 1.0,
            spread: 0.1,
            grain: 0.0005,
            fine: 0.0002,
            cling: 0.0,
            settle: 0.0,
            pieces: 0.0,
            toss: 0.5,
            flat: 0.0,
            packs: 0.0,
        };
        Some(match name {
            "dry_sand" => sand,
            "wet_sand" => {
                Self { density: 1900.0, angle: 36.0, flowing: 40.0, bond: 1200.0, brittle: 0.12, uneven: 0.5, ..sand }
            }
            "gravel" => Self { density: 1700.0, angle: 40.0, flowing: 45.0, grain: 0.015, fine: 0.004, ..sand },
            "soil" => Self {
                density: 1400.0,
                angle: 34.0,
                flowing: 38.0,
                bond: 2000.0,
                brittle: 0.08,
                uneven: 0.8,
                lump: 0.12,
                spread: 0.3,
                grain: 0.003,
                fine: 0.0001,
                ..sand
            },
            "powder_snow" => Self {
                density: 200.0,
                solid: 917.0,
                angle: 34.0,
                flowing: 34.0,
                bond: 4000.0,
                brittle: 0.03,
                uneven: 0.9,
                lump: 0.07,
                cap: 2500.0,
                harden: 5.0,
                stick: 1.0,
                spread: 0.3,
                grain: 0.012,
                fine: 0.0005,
                cling: 2000.0,
                settle: 1.0,
                flat: 0.35,
                pieces: 0.7,
                toss: 1.0,
                ..sand
            },
            "packed_snow" => Self {
                density: 350.0,
                solid: 917.0,
                angle: 32.0,
                flowing: 35.0,
                bond: 4000.0,
                brittle: 0.04,
                uneven: 0.7,
                lump: 0.25,
                cap: 40000.0,
                harden: 10.0,
                stick: 1.0,
                spread: 0.4,
                grain: 0.008,
                fine: 0.0003,
                cling: 400.0,
                settle: 1.0,
                flat: 0.35,
                pieces: 0.7,
                toss: 1.0,
                ..sand
            },
            "mud" => Self {
                density: 1700.0,
                angle: 1.0,
                flowing: 1.0,
                bond: 250.0,
                brittle: 1e9,
                thick: 15.0,
                spread: 0.0,
                grain: 0.004,
                fine: 0.0,
                ..sand
            },
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    /// The box material may be in; what leaves it is gone.
    pub min: DVec3,
    pub size: DVec3,
    /// Between grid nodes, meters. Grains start half of this apart.
    pub cell: f64,
    pub gravity: DVec3,
    /// Speed of a push through the material, m/s: more is stiffer and slower to compute.
    pub sound: f64,
    /// Steps are this share of the longest that could be stable.
    pub safety: f64,
    /// How much surfaces rub once something slides on them faster than 0.3 m/s; as at rest if left out.
    pub slip: Option<f64>,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            min: DVec3::ZERO,
            size: DVec3::ONE,
            cell: 0.02,
            gravity: DVec3::new(0.0, 0.0, -9.81),
            sound: 30.0,
            safety: 0.4,
            slip: None,
        }
    }
}

/// A new grain: where, how fast, of which material, how strong against its fellows, and how far into the coming frame
/// (0 to 1) it appears.
#[derive(Clone, Copy, Debug)]
pub struct Seat {
    pub p: DVec3,
    pub v: DVec3,
    pub kind: u32,
    pub vary: f32,
    pub late: f32,
}
/// Signed distance to a solid thing on its own grid, in meters.
#[derive(Clone)]
pub struct Solid {
    pub n: [usize; 3],
    pub h: f64,
    pub origin: DVec3,
    pub dist: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Spot {
    pub x: [f32; 3],
    pub id: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Motion {
    pub v: [f32; 3],
    pub q: [f32; 9],
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct State {
    pub e: [f32; 6],
    pub gap: f32,
    pub harm: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Trait {
    pub born: u32,
    pub vary: f32,
    pub dense: f32,
    pub kind: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Bed {
    pub nb: [i32; 4],
    pub origin: [f32; 4],
    pub gravity: [f32; 4],
    pub h: f32,
    pub dt: f32,
    pub mass: f32,
    pub pad: f32,
    pub step: u32,
    pub count: u32,
    pub room: u32,
    pub kinds: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoverInfo {
    rows: [[f32; 4]; 3],
    center: [f32; 4],
    speed: [f32; 4],
    turn: [f32; 4],
    pressed: [f32; 4],
    n: [i32; 4],
    lo: [i32; 4],
    hi: [i32; 4],
    grip: f32,
    scale: f32,
    slip: f32,
    cling: f32,
}

/// All there is to know about a grain. Its place is in nodes from the corner of the box.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Whole {
    pub spot: Spot,
    pub motion: Motion,
    pub state: State,
    pub traits: Trait,
}
/// A grain as others see it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Grain {
    pub p: [f32; 3],
    pub v: [f32; 3],
    pub id: u32,
    pub kind: u32,
    /// 1 where packed, near 0 when alone.
    pub dense: f32,
    pub harm: f32,
    /// It flies as a piece of its own.
    pub free: bool,
}
/// A grain that left the grid as a piece of its own.
pub(crate) const FREE: u32 = 1 << 29;
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub steps: usize,
    pub sorts: usize,
    pub left: usize,
    pub fastest: f64,
    pub seconds: f64,
    /// How often the frame had to be done again because the GPU was reset under it.
    pub again: usize,
}

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
/// The most GPU seconds one command should take.
const LONGEST: f64 = 0.15;
struct Mover {
    n: [usize; 3],
    h: f64,
    origin: DVec3,
    dist: Buffer,
    grip: f64,
    slip: f32,
    last: Option<(MoverInfo, Pose)>,
    marks: usize,
    /// Share of the pull it holds snow with, against something stiff.
    hold: f64,
}
pub struct Grains {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Pipeline>,
    pub settings: Settings,
    kinds: Vec<Matter>,
    pub(crate) bed: Bed,
    b: HashMap<&'static str, Buffer>,
    movers: Vec<Mover>,
    grip: f64,
    room: usize,
    fastest: f64,
    live_blocks: usize,
    pub(crate) made: u32,
    pub(crate) held: bool,
    sum_dirty: bool,
    /// GPU seconds a step takes.
    pace: f64,
    saved: Vec<Vec<u8>>,
    /// For tests: how many of the next tries fail as if the GPU had been reset.
    pub(crate) fail_next: usize,
    pub hooks: Option<Hooks>,
    pub time: f64,
    pub frame: f64,
    pub profile: Option<BTreeMap<&'static str, (f64, usize)>>,
}
// SAFETY: Metal devices, queues, pipelines and buffers may be used from any thread; `&mut self` keeps their use in
// turn.
unsafe impl Send for Grains {}

/// Distances around a mesh, on nodes `h` apart, exact within three nodes of it and `far` elsewhere outside.
/// An open sheet keeps things on the side its faces point to; a closed thing keeps them out, whichever way its faces
/// point.
pub fn distances(points: &[DVec3], triangles: &[[u32; 3]], n: [usize; 3], h: f64, origin: DVec3) -> Vec<f32> {
    let band = 3.0 * h;
    let slab = n[0] * n[1];
    let mut sides: HashMap<(u32, u32), i32> = HashMap::new();
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *sides.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let closed = sides.values().all(|s| *s == 2);
    // A closed thing built inside out would be solid everywhere but inside.
    let turned = closed && {
        let o = points.first().copied().unwrap_or_default();
        triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| points[k as usize] - o);
                a.dot(b.cross(c))
            })
            .sum::<f64>()
            < 0.0
    };
    // Each triangle once per layer it is near.
    let mut layers: Vec<Vec<u32>> = vec![vec![]; n[2]];
    for (i, t) in triangles.iter().enumerate() {
        let z = t.map(|k| points[k as usize].z);
        let (lo, hi) = (z[0].min(z[1]).min(z[2]) - band, z[0].max(z[1]).max(z[2]) + band);
        let (a, b) = (((lo - origin.z) / h).ceil().max(0.0), ((hi - origin.z) / h).floor().min(n[2] as f64 - 1.0));
        if a <= b {
            for l in &mut layers[a as usize..=b as usize] {
                l.push(i as u32);
            }
        }
    }
    let mut out = vec![1e9f32; slab * n[2]];
    out.par_chunks_mut(slab).enumerate().for_each(|(z, out)| {
        // How squarely the nearest face looks at each node: decides between faces that share an edge.
        let mut square = vec![0f32; slab];
        for t in &layers[z] {
            let [a, b, c] = triangles[*t as usize].map(|k| points[k as usize]);
            let up = (b - a).cross(c - a).normalize_or_zero() * if turned { -1.0 } else { 1.0 };
            if up == DVec3::ZERO {
                continue;
            }
            let (lo, hi) = ((a.min(b).min(c) - band - origin) / h, (a.max(b).max(c) + band - origin) / h);
            for y in lo.y.ceil().max(0.0) as usize..(hi.y.floor() + 1.0).clamp(0.0, n[1] as f64) as usize {
                for x in lo.x.ceil().max(0.0) as usize..(hi.x.floor() + 1.0).clamp(0.0, n[0] as f64) as usize {
                    let p = origin + DVec3::new(x as f64, y as f64, z as f64) * h;
                    let away = p - closest(p, a, b, c);
                    let d = away.length();
                    if d > band {
                        continue;
                    }
                    let (i, look) = (y * n[0] + x, if d > 1e-9 { away.dot(up) / d } else { 1.0 });
                    let old = out[i].abs() as f64;
                    if d < old - 1e-6 * h || (d < old + 1e-6 * h && look.abs() as f32 > square[i]) {
                        out[i] = if look < 0.0 { -d } else { d } as f32;
                        square[i] = look.abs() as f32;
                    }
                }
            }
        }
    });
    // The inside of a closed thing is solid all the way through.
    if closed {
        out.par_chunks_mut(n[0]).for_each(|row| {
            let mut inside = false;
            for d in row {
                if *d < 1e8 {
                    inside = *d < 0.0;
                } else if inside {
                    *d = -band as f32;
                }
            }
        });
    }
    out
}
/// The point of a triangle nearest to `p`.
pub fn closest(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    // Ericson, Real-Time Collision Detection, 5.1.5.
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let k = 1.0 / (va + vb + vc);
    a + ab * (vb * k) + ac * (vc * k)
}
impl Solid {
    /// Whether a place, in the space of the mesh, is inside.
    pub fn holds(&self, p: DVec3) -> bool {
        let c = ((p - self.origin) / self.h).round();
        (0..3).all(|a| c[a] >= 0.0 && c[a] < self.n[a] as f64)
            && self.dist[(c.z as usize * self.n[1] + c.y as usize) * self.n[0] + c.x as usize] < 0.0
    }
    /// From a mesh, no finer than `h` and coarser if it is big.
    pub fn new(points: &[DVec3], triangles: &[[u32; 3]], h: f64) -> Self {
        let [lo, hi] = points.iter().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], p| [a.min(*p), b.max(*p)]);
        let mut h = h;
        loop {
            let n = ((hi - lo) / h).to_array().map(|x| x.ceil() as usize + 7);
            if n.iter().product::<usize>() > 24_000_000 {
                h *= 1.25;
                continue;
            }
            let origin = lo - 3.0 * h;
            return Self { dist: distances(points, triangles, n, h, origin), n, h, origin };
        }
    }
}

fn bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast(), size_of::<T>()) }
}
/// How many threadgroups or threads a pass takes.
enum Size {
    Threads([usize; 3]),
    Listed(usize),
}

impl Grains {
    pub fn new(settings: Settings, kinds: &[Matter]) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(settings, kinds))
    }
    fn build(settings: Settings, kinds: &[Matter]) -> Result<Self, Diagnostic> {
        let nb = settings.size.to_array().map(|x| (x / settings.cell / 4.0).ceil().max(2.0) as usize);
        let blocks: usize = nb.iter().product();
        if blocks > 8_000_000 {
            return Err(Diagnostic::error(
                "TOO_BIG",
                "grains",
                format!(
                    "a box of {} x {} x {} nodes is too big; use a larger cell or a smaller box",
                    nb[0] * 4,
                    nb[1] * 4,
                    nb[2] * 4
                ),
            ));
        }
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let mut kernels = HashMap::new();
        for name in [
            "decide",
            "zero",
            "bin",
            "scan_up",
            "scan_down",
            "order",
            "shuffle",
            "put_back",
            "mark",
            "list",
            "sizes",
            "name",
            "clear",
            "scatter",
            "solve",
            "gather",
            "fold",
            "lift",
            "put",
            "stamp",
            "hold",
        ] {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            kernels.insert(
                name,
                device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| fail(name, e.localizedDescription()))?,
            );
        }
        let (o, g, n) = (settings.min.as_vec3(), settings.gravity.as_vec3(), nb.map(|x| x as i32));
        let bed = Bed {
            nb: [n[0], n[1], n[2], blocks as i32],
            origin: [o.x, o.y, o.z, 0.0],
            gravity: [g.x, g.y, g.z, 0.0],
            h: settings.cell as f32,
            mass: kinds.iter().map(|k| k.density).fold(0.0, f64::max) as f32,
            kinds: kinds.len() as u32,
            ..Default::default()
        };
        let mut s = Self {
            device,
            queue,
            kernels,
            settings,
            kinds: kinds.to_vec(),
            bed,
            b: HashMap::new(),
            movers: vec![],
            grip: 0.6,
            room: 0,
            fastest: 0.0,
            live_blocks: 0,
            made: 0,
            held: false,
            sum_dirty: true,
            pace: 0.0,
            saved: vec![],
            fail_next: 0,
            hooks: None,
            time: 0.0,
            frame: 0.0,
            profile: std::env::var_os("STOKED_PROFILE").map(|_| Default::default()),
        };
        let sums = (blocks + 2).div_ceil(256) * 4;
        // Zeroed in runs of 256.
        let per_block = (blocks + 2).next_multiple_of(256) * 4;
        for (name, size, private) in [
            ("stats", 32, false),
            ("args", 96, false),
            ("start", per_block, true),
            ("used", per_block, true),
            ("raw", per_block, true),
            ("batches", per_block, true),
            ("slot", per_block, true),
            ("live", per_block, true),
            ("sums1", sums, true),
            ("sums2", sums.div_ceil(256) * 4 + 4, true),
            ("kinds", kinds.len() * size_of::<[f32; 21]>(), false),
            ("press", 16, false),
            ("fresh", 16, false),
            ("dist", blocks * 256, false),
            ("still", blocks * 256, false),
            ("who", blocks * 128, false),
            ("movers", size_of::<MoverInfo>(), false),
        ] {
            let b = if private { s.private_buffer(size)? } else { s.buffer(size)? };
            s.b.insert(name, b);
        }
        Self::view::<f32>(&s.b["dist"]).fill(1e9);
        Self::view::<f32>(&s.b["still"]).fill(1e9);
        let c2 = s.settings.sound.powi_(2);
        for (to, k) in Self::view::<[f32; 21]>(&s.b["kinds"]).iter_mut().zip(kinds) {
            // Poisson's ratio 0.25: sound^2 density = bulk + 4/3 shear, with shear = 0.6 bulk.
            let bulk = c2 * k.density / 1.8;
            // Drucker and Prager's cone through the strength a cylinder of sand of this angle has when pressed from
            // above.
            let slope = |a: f64| {
                let s = a.to_radians().sin_();
                2.0 * 3f64.sqrt() * s / (3.0 - s)
            };
            *to = [
                k.density,
                bulk,
                0.6 * bulk,
                slope(k.angle),
                slope(k.flowing),
                0.279,
                k.bond,
                k.brittle.max(1e-6),
                k.cap,
                k.harden,
                k.stick,
                k.thick,
                k.drag,
                k.grain,
                k.spread,
                if k.fine > 0.0 { k.fine.min(k.grain) } else { k.grain },
                k.settle,
                k.pieces,
                k.flat,
                k.toss,
                k.packs,
            ]
            .map(|x| x as f32);
        }
        s.set_movers(&[])?;
        Ok(s)
    }
    pub(crate) fn buffer(&self, size: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(size.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }
    pub(crate) fn private_buffer(&self, size: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(size.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }
    // SAFETY of the views: shared buffers of plain numbers, only touched while no GPU work is in flight.
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn view<T>(b: &Buffer) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast(), b.length() / size_of::<T>()) }
    }
    pub(crate) fn part(&self, name: &str) -> &Buffer {
        &self.b[name]
    }
    /// The spare arrays become the grains.
    pub(crate) fn swap(&mut self) {
        for (a, b) in [("spot", "spot2"), ("motion", "motion2"), ("state", "state2"), ("trait", "trait2")] {
            let (x, y) = (self.b.remove(a).unwrap(), self.b.remove(b).unwrap());
            self.b.insert(a, y);
            self.b.insert(b, x);
        }
    }
    /// So many grains there are now, and they are to be sorted before anything else.
    pub(crate) fn sorted_anew(&mut self, count: u32) {
        self.bed.count = count;
        Self::view::<u32>(&self.b["stats"])[0] = 1;
    }
    pub fn len(&self) -> usize {
        self.bed.count as usize
    }
    pub fn is_empty(&self) -> bool {
        self.bed.count == 0
    }
    pub fn nodes(&self) -> [usize; 3] {
        [0, 1, 2].map(|a| self.bed.nb[a] as usize * 4)
    }

    fn slip(&self, grip: f64) -> f32 {
        self.settings.slip.map_or(grip, |s| s.min(grip)) as f32
    }
    /// Things that never move, as distances on this grid; `grip` is how much their surfaces rub.
    pub fn set_still(&mut self, meshes: &[(Vec<DVec3>, &[[u32; 3]])], grip: f64) {
        let still = Self::view::<f32>(&self.b["still"]);
        still.fill(1e9);
        for (p, t) in meshes {
            for (to, d) in still.iter_mut().zip(distances(p, t, self.nodes(), self.settings.cell, self.settings.min)) {
                if d.min(*to) == d {
                    *to = d;
                }
            }
        }
        // SAFETY: both hold `blocks * 64` floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.b["still"].contents().as_ptr().cast::<u8>(),
                self.b["dist"].contents().as_ptr().cast(),
                self.b["still"].length(),
            );
        }
        self.grip = grip;
        let slip = self.slip(grip);
        let m = &mut Self::view::<MoverInfo>(&self.b["movers"])[0];
        (m.grip, m.slip) = (grip as f32, slip);
    }
    /// Whether a place is free of still things.
    pub fn free(&self, p: DVec3) -> bool {
        self.clear(p) > 0.0
    }
    /// How far a place is from still things, meters; very large beyond three cells, 0 outside the box.
    pub fn clear(&self, p: DVec3) -> f64 {
        let c = ((p - self.settings.min) / self.settings.cell).round();
        let n = self.nodes();
        if c.min_element() < 0.0 || (0..3).any(|a| c[a] >= n[a] as f64) {
            return 0.0;
        }
        Self::view::<f32>(&self.b["still"])[(c.z as usize * n[1] + c.y as usize) * n[0] + c.x as usize] as f64
    }
    /// Things that move, each with how much it rubs. Poses come with `advance`.
    pub fn set_movers(&mut self, solids: &[(Solid, f64)]) -> Result<(), Diagnostic> {
        if solids.len() >= u16::MAX as usize {
            return Err(Diagnostic::error("TOO_MANY", "grains", "at most 65534 moving objects"));
        }
        let info = self.buffer((solids.len() + 1) * size_of::<MoverInfo>())?;
        Self::view::<MoverInfo>(&info).fill(MoverInfo {
            grip: self.grip as f32,
            slip: self.slip(self.grip),
            ..Default::default()
        });
        self.b.insert("movers", info);
        let mut marks = 0;
        let starts: Vec<usize> = solids
            .iter()
            .map(|s| {
                marks += s.0.dist.len();
                marks - s.0.dist.len()
            })
            .collect();
        let press = self.buffer(marks * 4)?;
        Self::view::<u32>(&press).fill(0);
        self.b.insert("press", press);
        let fresh = self.buffer(marks * 4)?;
        Self::view::<u32>(&fresh).fill(0);
        self.b.insert("fresh", fresh);
        self.movers = solids
            .iter()
            .zip(starts)
            .map(|((s, grip), marks)| {
                let dist = self.buffer(s.dist.len() * 4)?;
                Self::view::<f32>(&dist)[..s.dist.len()].copy_from_slice(&s.dist);
                Ok(Mover {
                    n: s.n,
                    h: s.h,
                    origin: s.origin,
                    dist,
                    grip: *grip,
                    slip: self.slip(*grip),
                    last: None,
                    marks,
                    hold: 1.0,
                })
            })
            .collect::<Result<_, Diagnostic>>()?;
        Ok(())
    }
    /// How much each mover rubs, and how much once something slides on it, if that is less.
    pub fn set_rubs(&mut self, rubs: &[(f64, Option<f64>)]) {
        for (m, (grip, slip)) in self.movers.iter_mut().zip(rubs) {
            (m.grip, m.slip) = (*grip, slip.map_or(*grip, |s| s.min(*grip)) as f32);
        }
    }
    /// How well each mover holds what sticks to it: 1 like something stiff and rough, 0 not at all.
    pub fn set_holds(&mut self, hold: &[f64]) {
        for (m, h) in self.movers.iter_mut().zip(hold) {
            m.hold = *h;
        }
    }
    /// How hard and long each node of a mover's own grid has been pressed on by what sticks, Pa s.
    pub fn pressed(&self, mover: usize) -> Vec<f32> {
        let m = &self.movers[mover];
        Self::view::<u32>(&self.b["press"])[m.marks..m.marks + m.n.iter().product::<usize>()]
            .iter()
            .map(|x| *x as f32 / 1024.0)
            .collect()
    }
    /// Put grains into the coming frame.
    pub fn add(&mut self, seats: &[Seat], frame_seconds: f64) -> Result<(), Diagnostic> {
        if seats.is_empty() {
            return Ok(());
        }
        // Before anything grows: new buffers with nothing sorted into them would leave the grains that are here
        // standing still.
        if let Some(s) = seats.iter().find(|s| !(s.p.is_finite() && s.v.is_finite())) {
            return Err(Diagnostic::error(
                "BLEW_UP",
                "grains",
                format!("a grain is put in at {} with speed {}, which is not a number", s.p, s.v),
            ));
        }
        let have = self.len();
        let need = have + seats.len();
        self.grow(need)?;
        self.fastest = seats.iter().map(|s| s.v.length()).fold(self.fastest, f64::max);
        let steps = self.steps(frame_seconds) as f64;
        let (spot, motion, state, traits) = (
            Self::view::<Spot>(&self.b["spot"]),
            Self::view::<Motion>(&self.b["motion"]),
            Self::view::<State>(&self.b["state"]),
            Self::view::<Trait>(&self.b["trait"]),
        );
        let far = DVec3::from_array(self.nodes().map(|n| n as f64)) - 3.0;
        for (i, s) in seats.iter().enumerate() {
            let (x, k) = ((s.p - self.settings.min) / self.settings.cell, have + i);
            let fits = x.cmpgt(DVec3::splat(2.0)).all() && x.cmplt(far).all() && s.p.is_finite();
            spot[k] = Spot { x: if fits { x.as_vec3().to_array() } else { [3.0; 3] }, id: self.made + i as u32 };
            motion[k] = Motion { v: s.v.as_vec3().to_array(), q: [0.0; 9] };
            state[k] = State::default();
            traits[k] = Trait {
                born: if fits { self.bed.step + 1 + (s.late as f64 * steps) as u32 } else { DEAD },
                vary: s.vary,
                dense: 1.0,
                kind: s.kind,
            };
        }
        self.bed.count = need as u32;
        self.made += seats.len() as u32;
        Self::view::<u32>(&self.b["stats"])[0] = 1;
        if let Some(h) = &self.hooks
            && h.emits()
        {
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            h.run(self, &enc, 0.0, have, true);
            enc.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if let Some(e) = command.error() {
                return Err(fail("program emit", e.localizedDescription()));
            }
            self.fastest = Self::view::<Motion>(&self.b["motion"])[have..need]
                .iter()
                .map(|m| m.v.iter().map(|x| x * x).sum::<f32>().sqrt() as f64)
                .fold(self.fastest, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
            if !self.fastest.is_finite() {
                return Err(Diagnostic::error(
                    "BLEW_UP",
                    "grains",
                    "the shot's program gives new grains a speed that is not a number",
                ));
            }
        }
        Ok(())
    }
    fn grow(&mut self, need: usize) -> Result<(), Diagnostic> {
        let have = self.len();
        if need > self.room {
            self.room = need.max(self.room * 3 / 2);
            for (a, b, size) in
                [("spot", "spot2", 16), ("motion", "motion2", 48), ("state", "state2", 32), ("trait", "trait2", 16)]
            {
                let new = self.buffer(self.room * size)?;
                if have > 0 {
                    Self::view::<u8>(&new)[..have * size].copy_from_slice(&Self::view::<u8>(&self.b[a])[..have * size]);
                }
                self.b.insert(a, new);
                let spare = self.buffer(self.room * size)?;
                self.b.insert(b, spare);
            }
            for a in ["of", "to"] {
                let new = self.private_buffer(self.room * 4)?;
                self.b.insert(a, new);
            }
            let new = self.private_buffer((self.room.div_ceil(256) + self.bed.nb[3] as usize) * 12)?;
            self.b.insert("batch", new);
        }
        Ok(())
    }
    /// Look at every grain, and change it if need be; those for which `stays` says no are taken out and given back.
    /// This is what `stir` and `rest` do on the GPU, one by one: tests compare them.
    #[cfg(test)]
    pub fn sift(&mut self, stays: impl Fn(&mut Whole) -> bool + Sync) -> Vec<Whole> {
        let n = self.len();
        if n == 0 {
            return vec![];
        }
        let (spot, motion, state, traits) = (
            Self::view::<Spot>(&self.b["spot"]),
            Self::view::<Motion>(&self.b["motion"]),
            Self::view::<State>(&self.b["state"]),
            Self::view::<Trait>(&self.b["trait"]),
        );
        const RUN: usize = 1 << 14;
        // Each run packs itself to its front; then the runs are pushed together.
        let parts: Vec<(usize, Vec<Whole>)> = spot[..n]
            .par_chunks_mut(RUN)
            .zip(motion[..n].par_chunks_mut(RUN))
            .zip(state[..n].par_chunks_mut(RUN))
            .zip(traits[..n].par_chunks_mut(RUN))
            .map(|(((a, b), c), d)| {
                let (mut k, mut out) = (0, vec![]);
                for i in 0..a.len() {
                    if d[i].born == DEAD {
                        continue;
                    }
                    let mut w = Whole { spot: a[i], motion: b[i], state: c[i], traits: d[i] };
                    if stays(&mut w) {
                        (a[k], b[k], c[k], d[k]) = (w.spot, w.motion, w.state, w.traits);
                        k += 1;
                    } else {
                        out.push(w);
                    }
                }
                (k, out)
            })
            .collect();
        let mut to = 0;
        let mut out = vec![];
        for (r, (k, v)) in parts.into_iter().enumerate() {
            let from = r * RUN;
            if from != to {
                spot.copy_within(from..from + k, to);
                motion.copy_within(from..from + k, to);
                state.copy_within(from..from + k, to);
                traits.copy_within(from..from + k, to);
            }
            to += k;
            out.extend(v);
        }
        self.bed.count = to as u32;
        Self::view::<u32>(&self.b["stats"])[0] = 1;
        self.held = traits[..to].par_iter().any(|t| t.kind & HELD != 0);
        out
    }
    /// What `wanted` counts on the GPU.
    #[cfg(test)]
    pub(crate) fn wanted_one_by_one(&self) -> usize {
        let nb = self.bed.nb;
        let mut on = vec![false; nb[3] as usize];
        for (s, t) in
            Self::view::<Spot>(&self.b["spot"])[..self.len()].iter().zip(Self::view::<Trait>(&self.b["trait"]))
        {
            if t.born != DEAD {
                let c = s.x.map(|x| (x - 0.5) as i32 / 4);
                on[((c[2] * nb[1] + c[1]) * nb[0] + c[0]) as usize] = true;
            }
        }
        let near = |i: usize| {
            let i = i as i32;
            let c = [i % nb[0], i / nb[0] % nb[1], i / (nb[0] * nb[1])];
            (0..27).any(|k| {
                let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
                (0..3).all(|a| q[a] >= 0 && q[a] < nb[a]) && on[((q[2] * nb[1] + q[1]) * nb[0] + q[0]) as usize]
            })
        };
        (0..on.len()).filter(|i| near(*i)).count()
    }
    /// Put whole grains in, as `rest` gave them or as `whole` made them.
    pub fn put(&mut self, all: &[Whole]) -> Result<(), Diagnostic> {
        if all.is_empty() {
            return Ok(());
        }
        let have = self.len();
        self.grow(have + all.len())?;
        let (spot, motion, state, traits) = (
            Self::view::<Spot>(&self.b["spot"]),
            Self::view::<Motion>(&self.b["motion"]),
            Self::view::<State>(&self.b["state"]),
            Self::view::<Trait>(&self.b["trait"]),
        );
        let end = have + all.len();
        spot[have..end]
            .par_iter_mut()
            .zip(&mut motion[have..end])
            .zip(&mut state[have..end])
            .zip(&mut traits[have..end])
            .zip(all)
            .for_each(|((((a, b), c), d), w)| (*a, *b, *c, *d) = (w.spot, w.motion, w.state, w.traits));
        self.bed.count = end as u32;
        Self::view::<u32>(&self.b["stats"])[0] = 1;
        self.held = true;
        Ok(())
    }
    /// A grain that has lain long at `p`, `deep` meters below the top of its heap: it bears what lies on it. Its number
    /// is counted on.
    pub fn whole(&mut self, p: DVec3, kind: u32, vary: f32, deep: f64) -> Whole {
        let k = &self.kinds[kind as usize];
        let (weight, c2) = (k.density * -self.settings.gravity.z * deep, self.settings.sound.powi_(2));
        let bulk = c2 * k.density / 1.8;
        let shear = 0.6 * bulk;
        let sin = k.angle.to_radians().sin_();
        let slope = 2.0 * 3f64.sqrt() * sin / (3.0 - sin);
        // Pressed from above with its sides held, unless friction cannot carry that.
        let side = (weight * (2.0 / 3.0) * shear / (bulk + 4.0 / 3.0 * shear))
            .min((k.bond * vary as f64 + slope * weight) / (3f64.sqrt() + 2.0 * slope) * 0.95);
        let press = weight - 2.0 * side;
        let (mid, s) = (-press / bulk / 3.0, side / (2.0 * shear));
        let cap = k.cap * vary as f64;
        let gap = if k.cap > 0.0 && press > 0.95 * cap && k.harden > 0.0 {
            -(press / (0.95 * cap)).ln_() / k.harden
        } else {
            0.0
        };
        self.made += 1;
        // The lowest layer has too little below it to rest on: frozen to the ground, it does not sink in.
        let kind = if self.clear(p) < 1.5 * self.settings.cell { kind | HELD | ROOT } else { kind };
        Whole {
            spot: Spot { x: ((p - self.settings.min) / self.settings.cell).as_vec3().to_array(), id: self.made - 1 },
            motion: Motion::default(),
            state: State {
                e: [(mid + s) as f32, (mid + s) as f32, (mid - 2.0 * s) as f32, 0.0, 0.0, 0.0],
                gap: gap as f32,
                harm: 0.0,
            },
            traits: Trait { born: 0, vary, dense: 1.0, kind },
        }
    }
    fn steps(&self, seconds: f64) -> usize {
        // Fast flow must not cross a node in one step; thick mud spreads speed like heat does.
        let h = self.settings.cell;
        (seconds * (self.settings.sound + 1.25 * self.fastest + 2.0) / (self.settings.safety * h)).ceil().max(1.0)
            as usize
    }
    fn pass(
        &self,
        enc: &Encoder,
        name: &'static str,
        size: &Size,
        group: [usize; 3],
        values: &[&[u8]],
        buffers: &[&Buffer],
        shared: usize,
    ) {
        enc.setComputePipelineState(&self.kernels[name]);
        // SAFETY: every kernel takes its values first, then its buffers, in this order; both outlive the encoder.
        unsafe {
            for (i, v) in values.iter().enumerate() {
                enc.setBytes_length_atIndex(NonNull::from(*v).cast(), v.len(), i);
            }
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, values.len() + i);
            }
            if shared > 0 {
                enc.setThreadgroupMemoryLength_atIndex(shared, 0);
            }
            let m = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
            match size {
                Size::Threads(n) => enc.dispatchThreads_threadsPerThreadgroup(m(*n), m(group)),
                Size::Listed(k) => enc
                    .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &self.b["args"],
                        k * 12,
                        m(group),
                    ),
            }
        }
    }
    /// Where every mover is, laid into the grid; only what moved since last time is touched.
    fn stamp(&mut self, enc: &Encoder, poses: &[Pose], before: &[Pose], seconds: f64) {
        let (n, h) = (self.nodes(), self.settings.cell);
        let mut infos = vec![];
        for (k, m) in self.movers.iter().enumerate() {
            let (a, b) = (before[k], poses[k]);
            if m.last.is_some_and(|(i, p)| {
                p.p == b.p && p.q == b.q && i.speed == [0.0; 4] && i.turn == [0.0; 4] && a.p == b.p
            }) {
                infos.push(None);
                continue;
            }
            let mut turn = b.q * a.q.conjugate();
            if turn.w < 0.0 {
                turn = -turn;
            }
            let (v, w) = if seconds > 0.0 {
                ((b.p - a.p) / seconds, turn.to_scaled_axis() / seconds)
            } else {
                Default::default()
            };
            let r = DMat3::from_quat(b.q);
            let back = r.transpose();
            // Nodes of the big grid to nodes of its own.
            let at = (back * (self.settings.min - b.p) - m.origin) / m.h;
            let k2 = h / m.h;
            let row = |a: usize| {
                let c = back.row(a) * k2;
                [c.x as f32, c.y as f32, c.z as f32, at[a] as f32]
            };
            let size = DVec3::new(m.n[0] as f64 - 1.0, m.n[1] as f64 - 1.0, m.n[2] as f64 - 1.0) * m.h;
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for c in 0..8 {
                let p = (b.point(m.origin + size * DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64))
                    - self.settings.min)
                    / h;
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let cut = |x: DVec3, k: usize| x[k].clamp(-1.0, n[k] as f64) as i32;
            let (lo, hi) = (
                [0, 1, 2].map(|k| cut(lo.ceil(), k).max(0)),
                [0, 1, 2].map(|k| cut(hi.floor(), k).min(n[k] as i32 - 1)),
            );
            let f = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32, 0.0];
            infos.push(Some((
                MoverInfo {
                    rows: [row(0), row(1), row(2)],
                    center: f(b.p),
                    speed: f(v),
                    turn: f(w),
                    pressed: [PRESSED[0], PRESSED[1], 0.0, 0.0],
                    n: [m.n[0] as i32, m.n[1] as i32, m.n[2] as i32, m.marks as i32],
                    lo: [lo[0], lo[1], lo[2], 0],
                    hi: [hi[0], hi[1], hi[2], 0],
                    grip: m.grip as f32,
                    scale: 1.0,
                    slip: m.slip,
                    cling: (self.kinds.iter().map(|k| k.cling).fold(0.0, f64::max) * m.hold) as f32,
                },
                b,
            )));
        }
        if infos.iter().all(|i| i.is_none()) {
            return;
        }
        let extent = |i: &MoverInfo| {
            let e = [0, 1, 2].map(|k| i.hi[k] - i.lo[k] + 1);
            if e.iter().all(|x| *x > 0) { Some(e.map(|x| x as usize)) } else { None }
        };
        let nb = bytes(&self.bed.nb).to_vec();
        // Lifting one may uncover a neighbor that stayed: lay all of them down again.
        for (m, i) in self.movers.iter().zip(&infos) {
            if let (Some(_), Some((old, _))) = (i, &m.last) {
                if let Some(e) = extent(old) {
                    self.pass(
                        enc,
                        "lift",
                        &Size::Threads(e),
                        [4, 4, 4],
                        &[&nb, bytes(old)],
                        &[&self.b["still"], &self.b["dist"], &self.b["who"]],
                        0,
                    );
                }
            }
        }
        for (m, i) in self.movers.iter_mut().zip(infos) {
            if i.is_some() {
                m.last = i;
            }
        }
        for (k, m) in self.movers.iter().enumerate() {
            let i = &m.last.unwrap().0;
            self.device_info(enc, k, i);
            if let Some(e) = extent(i) {
                self.pass_stamp(enc, &nb, i, m, e, k as u32 + 1);
            }
        }
    }
    fn pass_stamp(&self, enc: &Encoder, nb: &[u8], i: &MoverInfo, m: &Mover, e: [usize; 3], index: u32) {
        enc.setComputePipelineState(&self.kernels["stamp"]);
        // SAFETY: matches `stamp`.
        unsafe {
            for (k, v) in [(0, nb), (1, bytes(i)), (5, bytes(&index))] {
                enc.setBytes_length_atIndex(NonNull::from(v).cast(), v.len(), k);
            }
            for (k, b) in [(2, &m.dist), (3, &self.b["dist"]), (4, &self.b["who"])] {
                enc.setBuffer_offset_atIndex(Some(b), 0, k);
            }
        }
        let s = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        enc.dispatchThreads_threadsPerThreadgroup(s(e), s([4, 4, 4]));
    }
    /// How a mover moves changes between steps of one command, so the GPU writes it.
    fn device_info(&self, enc: &Encoder, k: usize, i: &MoverInfo) {
        let (words, at) = ((size_of::<MoverInfo>() / 4) as u32, ((k + 1) * size_of::<MoverInfo>()) as u32 / 4);
        self.pass(
            enc,
            "put",
            &Size::Threads([words as usize, 1, 1]),
            [40, 1, 1],
            &[bytes(i), bytes(&at)],
            &[&self.b["movers"]],
            0,
        );
    }
    fn sum(&self, enc: &Encoder, x: &str) {
        let n = self.bed.nb[3] as u32 + 2;
        let (one, two) = (n.div_ceil(256), n.div_ceil(256).div_ceil(256));
        let (yes, no) = (1u32, 0u32);
        self.pass(enc, "scan_up", &Size::Listed(1), [256, 1, 1], &[bytes(&n)], &[&self.b[x], &self.b["sums1"]], 128);
        self.pass(
            enc,
            "scan_up",
            &Size::Listed(2),
            [256, 1, 1],
            &[bytes(&one)],
            &[&self.b["sums1"], &self.b["sums2"]],
            128,
        );
        // Up to 256^3 blocks: the last level fits one group.
        self.pass(
            enc,
            "scan_down",
            &Size::Listed(3),
            [256, 1, 1],
            &[bytes(&two), bytes(&yes)],
            &[&self.b["sums2"], &self.b["sums2"]],
            128,
        );
        self.pass(
            enc,
            "scan_down",
            &Size::Listed(2),
            [256, 1, 1],
            &[bytes(&one), bytes(&no)],
            &[&self.b["sums1"], &self.b["sums2"]],
            128,
        );
        self.pass(
            enc,
            "scan_down",
            &Size::Listed(1),
            [256, 1, 1],
            &[bytes(&n), bytes(&no)],
            &[&self.b[x], &self.b["sums1"]],
            128,
        );
    }
    /// Move on by `seconds`. `pose(mover, share)` says where movers are at a share (0 to 1) of that time.
    pub fn advance(&mut self, seconds: f64, pose: impl Fn(usize, f64) -> Pose) -> Result<Report, Diagnostic> {
        autoreleasepool(|_| {
            // The GPU belongs to every program at once. When one of them locks it up, macOS resets it and throws away
            // what the others had running too. That is no fault of this frame, so it is done again, from what was there
            // before it; the result is the same to the last bit. Only macOS does that. After a launch that NVIDIA's
            // driver broke off, a program can launch nothing more; and there the copy would pull every page down to the
            // processor and up again.
            if cfg!(target_os = "macos") || self.fail_next > 0 {
                self.save();
            }
            let (bed, held, live, fastest) = (self.bed, self.held, self.live_blocks, self.fastest);
            for again in 0.. {
                match self.advance_inner(seconds, &pose) {
                    Err(e) if e.code == "GPU_RESET" && again < 3 => {
                        eprintln!(
                            "grains: frame {} is done again, the GPU was reset under it: {}",
                            self.frame, e.message
                        );
                        (self.bed, self.held, self.live_blocks, self.fastest) = (bed, held, live, fastest);
                        self.restore()?;
                        // A queue that lost work may refuse more. Smaller bites from now on.
                        self.queue = self.device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
                        self.pace = self.pace.max(LONGEST / 4.0);
                    }
                    Ok(r) => return Ok(Report { again, ..r }),
                    Err(e) => return Err(e),
                }
            }
            unreachable!()
        })
    }
    /// What a frame changes and cannot be worked out again.
    const KEPT: [(&str, usize); 6] =
        [("spot", 16), ("motion", 48), ("state", 32), ("trait", 16), ("press", 0), ("stats", 0)];
    fn save(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let mut saved = std::mem::take(&mut self.saved);
        saved.resize(Self::KEPT.len(), vec![]);
        for (to, (name, size)) in saved.iter_mut().zip(Self::KEPT) {
            let from = Self::view::<u8>(&self.b[name]);
            let from = if size > 0 { &from[..n * size] } else { &from[..] };
            to.resize(from.len(), 0);
            to.par_chunks_mut(1 << 20).zip(from.par_chunks(1 << 20)).for_each(|(a, b)| a.copy_from_slice(b));
        }
        self.saved = saved;
    }
    fn restore(&mut self) -> Result<(), Diagnostic> {
        for (from, (name, _)) in self.saved.iter().zip(Self::KEPT) {
            Self::view::<u8>(&self.b[name])[..from.len()].copy_from_slice(from);
        }
        // The rest may have been left half written: sort again, and lay the movers down on a clean grid.
        Self::view::<u32>(&self.b["stats"])[0] = 1;
        Self::view::<u32>(&self.b["fresh"]).fill(0);
        Self::view::<u16>(&self.b["who"]).fill(0);
        Self::view::<f32>(&self.b["dist"]).copy_from_slice(Self::view::<f32>(&self.b["still"]));
        for m in &mut self.movers {
            m.last = None;
        }
        self.sum_dirty = true;
        Ok(())
    }
    /// Wait for the first of several commands. If it failed, none of the others is running any more either once this
    /// returns.
    fn first(&self, running: &mut std::collections::VecDeque<Command>) -> Result<f64, Diagnostic> {
        let c = running.pop_front().unwrap();
        self.finish(&c).inspect_err(|_| {
            for c in running {
                c.waitUntilCompleted();
            }
        })
    }
    /// Wait for a command and give the seconds it ran.
    fn finish(&self, c: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<f64, Diagnostic> {
        c.waitUntilCompleted();
        let Some(e) = c.error() else { return Ok(c.GPUEndTime() - c.GPUStartTime()) };
        let why = e.localizedDescription().to_string();
        let reset = ["Hang", "InnocentVictim", "Timeout", "SubmissionsIgnored"].iter().any(|x| why.contains(x));
        Err(Diagnostic::error(if reset { "GPU_RESET" } else { "GPU_FAILED" }, "grains", why))
    }
    fn advance_inner(&mut self, seconds: f64, pose: &dyn Fn(usize, f64) -> Pose) -> Result<Report, Diagnostic> {
        let steps = self.steps(seconds);
        if self.is_empty() {
            self.bed.step += steps as u32;
            self.time += seconds;
            self.frame += 1.0;
            return Ok(Report::default());
        }
        self.bed.dt = (seconds / steps as f64) as f32;
        // Room for the nodes: blocks near grains now, and as many again.
        let used = if self.live_blocks == 0 || Self::view::<u32>(&self.b["stats"])[0] != 0 {
            self.wanted()?
        } else {
            self.live_blocks
        };
        let room = (used * 2 + 8192).min(self.bed.nb[3] as usize);
        if room > self.bed.room as usize {
            for (name, size) in [("sum", 1024), ("speed", 1024)] {
                let b = self.private_buffer(room * size)?;
                self.b.insert(name, b);
            }
            self.bed.room = room as u32;
            self.sum_dirty = true;
        }
        let stats = |s: &Self, i: usize| Self::view::<u32>(&s.b["stats"])[i] as usize;
        let sorts = stats(self, 1);
        let left = stats(self, 3);
        {
            let s = Self::view::<u32>(&self.b["stats"]);
            s[2] = 0;
            s[5] = 0;
        }
        // Lay movers down again whenever one may have come half a node further.
        let ends: Vec<_> = (0..self.movers.len()).map(|k| (pose(k, 0.0), pose(k, 1.0))).collect();
        let far = self
            .movers
            .iter()
            .zip(&ends)
            .map(|(m, (a, b))| {
                let size = DVec3::from_array(m.n.map(|x| x as f64)) * m.h;
                (0..8)
                    .map(|c| {
                        let p = m.origin + size * DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64);
                        a.point(p).distance(b.point(p))
                    })
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        let stamps = ((far / (0.5 * self.settings.cell)).ceil() as usize).clamp(1, steps);
        let mut spent = 0.0;
        let marks = self.movers.iter().map(|m| m.n.iter().product::<usize>()).sum::<usize>();
        let sticks = marks > 0 && self.kinds.iter().any(|k| k.cling > 0.0);
        let mut profile = self.profile.take();
        let mut running = std::collections::VecDeque::new();
        let mut in_it = 0;
        let bite = if self.pace > 0.0 { ((LONGEST / self.pace) as usize).clamp(8, 32) } else { 8 };
        let mut command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let mut enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        if self.held {
            let s = self.bed;
            self.pass(
                &enc,
                "hold",
                &Size::Threads([self.len(), 1, 1]),
                [256, 1, 1],
                &[bytes(&s)],
                &["motion", "state", "trait", "kinds"].map(|b| &self.b[b]),
                0,
            );
        }
        for step in 0..steps {
            macro_rules! done {
                ($name:expr) => {
                    if let Some(times) = &mut profile {
                        enc.endEncoding();
                        command.commit();
                        self.finish(&command)?;
                        let e = times.entry($name).or_default();
                        let t = command.GPUEndTime() - command.GPUStartTime();
                        e.0 += t;
                        e.1 += 1;
                        spent += t;
                        command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                        enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                    }
                };
            }
            if !self.movers.is_empty() {
                let k = step * stamps / steps;
                if step == 0 || k != (step - 1) * stamps / steps {
                    let (a, b) = (k as f64 / stamps as f64, (k + 1) as f64 / stamps as f64);
                    let (from, to): (Vec<_>, Vec<_>) = (0..self.movers.len()).map(|m| (pose(m, a), pose(m, b))).unzip();
                    self.stamp(&enc, &to, &from, seconds / stamps as f64);
                    done!("movers");
                }
            }
            self.bed.step += 1;
            let s = self.bed;
            let s = bytes(&s);
            macro_rules! go { ($name:expr, $size:expr, $group:expr, [$($b:expr),*], $shared:expr) => { self.pass(&enc, $name, &$size, [$group, 1, 1], &[s], &[$(&self.b[$b]),*], $shared) } }
            // Programs push grains before their motion goes to the grid.
            if let Some(h) = &self.hooks
                && h.pushes()
            {
                h.run(self, &enc, (step as f64 + 0.5) / steps as f64 * seconds, 0, false);
                done!("program push");
            }
            go!("decide", Size::Threads([1, 1, 1]), 1, ["stats", "args"], 0);
            for x in ["start", "used"] {
                self.pass(&enc, "zero", &Size::Listed(1), [256, 1, 1], &[], &[&self.b[x]], 0);
            }
            go!("bin", Size::Listed(0), 256, ["spot", "trait", "start", "of"], 0);
            self.sum(&enc, "start");
            go!("order", Size::Listed(0), 256, ["of", "start", "used", "to"], 0);
            go!(
                "shuffle",
                Size::Listed(0),
                256,
                ["to", "spot", "motion", "state", "trait", "spot2", "motion2", "state2", "trait2"],
                0
            );
            go!(
                "put_back",
                Size::Listed(0),
                256,
                ["spot2", "motion2", "state2", "trait2", "spot", "motion", "state", "trait"],
                0
            );
            go!("mark", Size::Listed(1), 256, ["start", "raw", "batches"], 0);
            self.sum(&enc, "raw");
            self.sum(&enc, "batches");
            go!("list", Size::Listed(4), 256, ["start", "raw", "batches", "live", "batch"], 0);
            go!("sizes", Size::Listed(3), 1, ["raw", "batches", "args", "stats"], 0);
            go!("name", Size::Listed(4), 256, ["live", "raw", "args", "slot"], 0);
            done!("sort");
            if self.sum_dirty {
                self.pass(
                    &enc,
                    "clear",
                    &Size::Threads([self.bed.room as usize * 64, 1, 1]),
                    [64, 1, 1],
                    &[],
                    &[&self.b["sum"]],
                    0,
                );
                self.sum_dirty = false;
                done!("clear");
            }
            go!("scatter", Size::Listed(5), 256, ["batch", "spot", "motion", "trait", "kinds", "slot", "sum"], 8192);
            done!("scatter");
            go!("solve", Size::Listed(6), 64, ["live", "sum", "speed", "dist", "who", "movers", "press", "fresh"], 0);
            if sticks {
                self.pass(
                    &enc,
                    "fold",
                    &Size::Threads([marks, 1, 1]),
                    [256, 1, 1],
                    &[],
                    &[&self.b["press"], &self.b["fresh"]],
                    0,
                );
            }
            done!("solve");
            go!(
                "gather",
                Size::Listed(5),
                256,
                ["batch", "spot", "motion", "state", "trait", "kinds", "slot", "speed", "stats", "dist"],
                8192
            );
            done!("gather");
            // Keep the GPU fed, but in short bites: other programs, and the screen, wait for each one.
            in_it += 1;
            if in_it >= bite && profile.is_none() {
                in_it = 0;
                enc.endEncoding();
                command.commit();
                running.push_back(command);
                if running.len() > 5 {
                    spent += self.first(&mut running)?;
                }
                command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            }
        }
        enc.endEncoding();
        command.commit();
        running.push_back(command);
        while !running.is_empty() {
            spent += self.first(&mut running)?;
        }
        if self.fail_next > 0 {
            self.fail_next -= 1;
            return Err(Diagnostic::error("GPU_RESET", "grains", "a test says so"));
        }
        // What another program's work adds to it does not count: smaller bites would only wait for their turn more
        // often.
        let now = spent / steps as f64;
        self.pace = if self.pace > 0.0 { now.min(self.pace * 1.1) } else { now };
        self.profile = profile;
        self.time += seconds;
        self.frame += 1.0;
        self.live_blocks = stats(self, 2);
        if self.live_blocks > self.bed.room as usize {
            return Err(Diagnostic::error(
                "BLEW_UP",
                "grains",
                format!(
                    "material spread over {} blocks within a frame, more than the {} set aside",
                    self.live_blocks, self.bed.room
                ),
            ));
        }
        self.fastest = stats(self, 5) as f64 / 1024.0;
        if !self.fastest.is_finite() || self.fastest > 1e5 {
            return Err(Diagnostic::error("BLEW_UP", "grains", "a grain has no sensible speed any more"));
        }
        Ok(Report {
            steps,
            sorts: stats(self, 1) - sorts,
            left: stats(self, 3) - left,
            fastest: self.fastest,
            seconds: spent,
            again: 0,
        })
    }
    /// Every grain that is out and still here, in the order they came. Looks into the solver's own memory; `told`
    /// leaves that on the GPU.
    pub fn grains(&self) -> Vec<Grain> {
        let n = self.len();
        if n == 0 {
            return vec![];
        }
        let (spot, motion, state, traits) = (
            &Self::view::<Spot>(&self.b["spot"])[..n],
            Self::view::<Motion>(&self.b["motion"]),
            Self::view::<State>(&self.b["state"]),
            Self::view::<Trait>(&self.b["trait"]),
        );
        let (o, h, now) = (self.settings.min, self.settings.cell, self.bed.step + 1);
        let mut out: Vec<Grain> = spot
            .par_iter()
            .zip(&*motion)
            .zip(&*state)
            .zip(&*traits)
            .filter(|x| x.1.born <= now)
            .map(|(((s, m), e), t)| Grain {
                p: [0, 1, 2].map(|a| (o[a] + s.x[a] as f64 * h) as f32),
                v: m.v,
                id: s.id,
                kind: t.kind & 0xffff,
                dense: t.dense,
                harm: e.harm,
                free: t.kind & FREE != 0,
            })
            .collect();
        out.par_sort_unstable_by_key(|g| g.id);
        out
    }
    /// Mass in kg, momentum in kg m/s and moving energy in J of all grains.
    pub fn totals(&self) -> (f64, DVec3, f64) {
        let v = (self.settings.cell / 2.0).powi_(3);
        self.grains().iter().fold((0.0, DVec3::ZERO, 0.0), |(m, p, e), g| {
            let (k, s) = (self.kinds[g.kind as usize].density * v, DVec3::from(g.v.map(f64::from)));
            (m + k, p + s * k, e + 0.5 * k * s.length_squared())
        })
    }
}
/// Grains ready to be drawn: a skin over what lies together, and small chips for what flies alone.
#[derive(Clone, Default)]
pub struct Grit {
    pub points: Vec<[f32; 3]>,
    /// How fast each point moves, m/s, for motion blur; empty if it is not known.
    pub speed: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Share of light reflected at each point.
    pub colors: Vec<[f32; 3]>,
    /// How far the material at each point has come, so that its fine look moves along.
    pub drift: Vec<[f32; 3]>,
    /// How many times as dense as it fell the material is there; light gets that much less far. Empty: 1 everywhere.
    pub packed: Vec<f32>,
    /// Width of one real grain, and of the finest shape in the mesh, meters.
    pub grain: f32,
    pub gap: f32,
    /// How far light goes in it before it has turned around, meters; 0 if none gets in.
    /// Then the length of a normal tells how broken the surface is there, from 1 to 2.
    pub deep: f32,
}

#[cfg(test)]
#[path = "grains_tests.rs"]
mod tests;
