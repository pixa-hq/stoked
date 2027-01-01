//! Cloth, rope and soft solids on the GPU: they stretch, bend, fold, tear, catch the wind, and never pass through
//! each other. See `soft.metal` for the method.
use crate::{
    program::Pipeline,
    soft_mesh::{cluster, volume},
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{
    collections::{BTreeMap, HashMap},
    ptr::NonNull,
};
use stoked_core::math::Same;
use stoked_core::{DMat3, DVec3, Diagnostic, scene::Pose};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

/// What something is made of.
#[derive(Clone, Copy, Debug)]
pub struct Stuff {
    /// Mass per square meter of cloth, per meter of rope, per cubic meter of solid.
    pub weight: f64,
    /// Force to double its length: per meter of width for cloth, in all for rope, per square meter for a solid.
    pub stretch: f64,
    /// How much it narrows as it stretches; 0.5 keeps its area or volume.
    pub poisson: f64,
    /// Resistance to bending: N m for cloth, N m^2 for rope. Solids bend as their stretch says.
    pub bend: f64,
    pub thickness: f64,
    /// Seconds over which its own friction eats stretching, and bending.
    pub damp: f64,
    pub damp_bend: f64,
    /// Push of the wind square on, and along the surface.
    pub drag: f64,
    pub skin: f64,
    /// Stretch at which it tears, 0.3 being 30% longer. Infinite never tears. Cloth and rope.
    pub tear: f64,
    /// Width in meters of a seam along the open edges of cloth, folded over twice: three times as heavy and hard to
    /// stretch, and some twenty times as stiff.
    pub hem: f64,
    /// Radius in meters at which a fold of cloth is twice as hard to fold on as a gentle one; it resists sharper ones
    /// ever more. 0: no such thing.
    pub crease: f64,
    /// Radius in meters below which a fold of cloth, or a bend of rope, does not spring back all the way: it keeps
    /// what it was bent beyond that. 0: it always springs back.
    pub sets: f64,
    /// Seconds it takes to set.
    pub sets_in: f64,
}
impl Default for Stuff {
    fn default() -> Self {
        Self {
            weight: 0.2,
            stretch: 2000.0,
            poisson: 0.3,
            bend: 1e-4,
            thickness: 1e-3,
            damp: 1e-3,
            damp_bend: 0.01,
            drag: 1.2,
            skin: 0.05,
            tear: f64::INFINITY,
            hem: 0.0,
            crease: 0.0,
            sets: 0.0,
            sets_in: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Shape {
    Sheet(Vec<[u32; 3]>),
    Line(Vec<[u32; 2]>),
    Solid { tets: Vec<[u32; 4]>, faces: Vec<[u32; 3]> },
}
#[derive(Clone, Debug)]
pub struct Part {
    pub points: Vec<DVec3>,
    pub shape: Shape,
    pub stuff: Stuff,
    pub velocity: DVec3,
}

/// Something soft things run into. One pose, or one per frame.
#[derive(Clone, Debug)]
pub struct Scenery {
    pub points: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    pub poses: Vec<Pose>,
}

/// Holds a point, counted over all parts, to a piece of scenery or in place, until a frame.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub point: u32,
    pub to: Option<usize>,
    pub until: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub gravity: DVec3,
    pub friction: f64,
    /// What lies on something and is pulled at less than friction can hold stays where it is. Without it, it creeps
    /// on.
    pub grips: bool,
    /// Steps per frame, Newton steps in each, and rounds of solving in each of those.
    pub steps: usize,
    pub newton: usize,
    pub rounds: usize,
    /// Wind, m/s; `gust` is its unevenness as a share of its speed, in swirls `gust_size` meters wide.
    pub wind: DVec3,
    pub gust: f64,
    pub gust_size: f64,
    /// Density of the air, kg/m^3. Zero is a vacuum.
    pub air: f64,
    /// How strongly the air is made to follow sheets, which is what makes flags wave: 0 not at all, 1 as beside a
    /// sheet without end.
    pub cling: f64,
    /// Frames that go by before the scenery starts to move.
    pub before: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            gravity: DVec3::new(0.0, 0.0, -9.81),
            friction: 0.4,
            grips: true,
            steps: 8,
            newton: 2,
            rounds: 16,
            wind: DVec3::ZERO,
            gust: 0.0,
            gust_size: 1.0,
            air: 1.2,
            cling: 0.0,
            before: 0,
        }
    }
}

/// What has happened so far. `crossed` edges pass through a surface at the end of the last frame. `lost` contacts had
/// no room, the furthest first; `held` points wanted to move further than contacts were looked for; `cut` ones stopped
/// short because the search for contacts ran out of rounds. `begun` and `left` are the energies the last solve of each
/// step started from and ended with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub steps: u32,
    pub crossed: u32,
    pub lost: u32,
    pub held: u32,
    pub again: u32,
    pub torn: u32,
    pub stalled: u32,
    pub cut: u32,
    pub begun: f64,
    pub left: f64,
}
impl Stats {
    /// Share of the way to the balance of forces that the rounds left over, 0 to 1.
    pub fn share(&self) -> f64 {
        if self.begun > 0.0 { (self.left / self.begun).max(0.0).sqrt() } else { 0.0 }
    }
}

/// Something a point lay against: a piece of scenery, or a soft point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Touch {
    Thing(usize),
    Soft(u32),
}

/// How the solves of one frame went, summed over its steps; energies are of the last solve of each step, if nothing
/// else is said.
#[derive(Clone, Debug)]
pub struct Told {
    /// Frames done when it ended, and steps taken in it.
    pub frame: usize,
    pub steps: usize,
    /// Energy still to win at the start and the end; the same at the start of the first solve of each step and at the
    /// end of the one before the last, 0 where a step has only one.
    pub begun: f64,
    pub left: f64,
    pub first: f64,
    pub before: f64,
    /// The same before each round, and after the last.
    pub course: Vec<f32>,
    /// Where most was left, where that was when the frame ended, and what it lay against.
    pub point: Option<u32>,
    pub at: DVec3,
    pub touches: Option<Touch>,
}
/// What would leave less over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum More {
    /// Nothing: so little is left that it does not show.
    Enough,
    /// This many `rounds`.
    Rounds(usize),
    /// This many `steps`: the solves end, but on forces that have changed meanwhile, or so slowly that rounds would
    /// cost more.
    Steps(usize),
}
/// Shares of what a step sets out to win that may be left without anyone seeing it.
const LITTLE: f64 = 0.01;
impl Told {
    fn whole(&self) -> f64 {
        self.first.max(self.begun).max(1e-300)
    }
    /// Shares of the way that are left because the rounds ended, and because the corrections did. How far off the last
    /// correction is, nobody has measured: it is taken to shrink as it did from the first to the last.
    pub fn shares(&self) -> [f64; 2] {
        [
            (self.left.max(0.0) / self.whole()).sqrt(),
            if self.first > 0.0 { (self.begun - self.before).max(0.0) / self.whole() } else { 0.0 },
        ]
    }
    /// The same after each round.
    pub fn by_round(&self) -> Vec<f64> {
        self.course.iter().map(|c| (c.max(0.0) as f64 / self.whole()).sqrt()).collect()
    }
    /// What to change, where the shot asks for so many `steps` a frame and `rounds` in each correction.
    pub fn more(&self, steps: usize, rounds: usize) -> More {
        let ([linear, bent], n) = (self.shares(), self.course.len() - 1);
        if linear.max(bent) <= LITTLE {
            return More::Enough;
        }
        let longer = More::Steps((2 * self.steps).min(MOST_STEPS));
        // Where a step has only one correction nobody knows what a second would find; there shorter steps did better
        // than rounds in every trial.
        if bent > linear || self.first == 0.0 || n < 4 {
            return longer;
        }
        let a_round = (self.course[n] as f64 / self.course[n - 4] as f64).max(0.0).powf_(0.25);
        let a_round = if n < 12 { a_round.min(0.64) } else { a_round }; // too few to tell the pace by: the usual one
        if a_round >= 1.0 {
            return longer;
        }
        let need = n as f64 + 2.0 * (0.5 * LITTLE / linear).ln_() / a_round.ln_().min(-1e-9);
        if need > 4.0 * n as f64 {
            return longer;
        }
        // Shorter steps than asked for get fewer rounds.
        More::Rounds(((need * self.steps as f64 / steps as f64).ceil() as usize).max(rounds + 1))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Step {
    verts: u32,
    edges: u32,
    parts: u32,
    leaves: u32,
    moving: u32,
    objects: u32,
    substep: u32,
    level_from: u32,
    level_to: u32,
    level_count: u32,
    levels: u32,
    soft: u32,
    dt: f32,
    slack: f32,
    friction: f32,
    hard: f32,
    keep: f32,
    air: f32,
    wind_on: f32,
    time: f32,
    gravity: [f32; 3],
    wind: [f32; 3],
    gust: f32,
    gust_size: f32,
    field_at: [f32; 3],
    field_size: [f32; 3],
    tops: [u32; 8],
    cling: f32,
    grips: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Matter {
    mu: f32,
    lam: f32,
    alpha: f32,
    damp: f32,
    drag: f32,
    skin: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Tri {
    v: [u32; 3],
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Skin {
    u: [f32; 2],
    v: [f32; 2],
    area: f32,
    matter: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Hinge {
    v: [u32; 4],
    rest: f32,
    stiff: f32,
    damp: f32,
    crease: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Tet {
    v: [u32; 4],
    g: [[f32; 3]; 3],
    volume: f32,
    matter: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Spring {
    v: [u32; 2],
    length: f32,
    stiff: f32,
    damp: f32,
    wide: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Arch {
    v: [u32; 3],
    stiff: f32,
    damp: f32,
    rest: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Crease {
    limit: f32,
    time: f32,
    beside: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Drive {
    vertex: u32,
    object: u32,
    at: [f32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Way {
    p: [f32; 4],
    q: [f32; 4],
}

pub const SOURCE: &str = concat!(include_str!("soft.rs"), include_str!("soft_mesh.rs"), include_str!("soft.metal"));
const SLOTS: usize = 32;
/// Contacts of one part whose pull is remembered.
const HOLDS: usize = 16;
/// Three sets of them: as the frame found them, in case it is done over, and two to go from step to step.
const GRIPS: [[&str; 2]; 3] = [["gripped 0", "grip 0"], ["gripped 1", "grip 1"], ["gripped 2", "grip 2"]];
/// How far a point may stray from where contacts were looked for, as a share of the edges around it.
const LOOSE: f64 = 0.1;
/// How far things may move in a step, in slacks.
const FAST: f64 = 2.0;
const MOST_STEPS: usize = 128;
/// Room for what is left before each round and after the last.
const COURSE: usize = 512;
const NAMES: [&str; 61] = [
    "clear_frame",
    "brace_creases",
    "crease_open",
    "crease_curl",
    "crease_folds",
    "crease_rope",
    "creases_kept",
    "grip_on",
    "tell",
    "against",
    "peak",
    "carry",
    "crest",
    "turning",
    "patch_up",
    "patches",
    "judge",
    "wipe",
    "drift",
    "steepest",
    "sweep",
    "aim_there",
    "predict",
    "wrap",
    "climb_first",
    "climb_top",
    "find_vert",
    "find_edge",
    "find_tri",
    "start",
    "decide",
    "press",
    "pack_hits",
    "apart",
    "settle",
    "crossings",
    "zero",
    "brace_cloth",
    "brace_folds",
    "brace_solid",
    "brace_rope",
    "brace_arch",
    "gather",
    "weigh",
    "pool_first",
    "pool_top",
    "flow_cloth",
    "flow_folds",
    "flow_cloth_folds",
    "flow_solid",
    "flow_rope",
    "flow_arch",
    "flow_hits",
    "multiply",
    "set_step",
    "set_blend",
    "ease_coarsen",
    "coarsen_top",
    "relax",
    "aim_on",
    "step_on",
];

/// The shapes as the solver sees them, before they are laid out for the GPU. Tearing changes these.
#[derive(Clone)]
struct Shapes {
    /// Soft triangles; `rope` ones have two corners.
    tris: Vec<[u32; 3]>,
    skins: Vec<Skin>,
    rope: Vec<bool>,
    tears: Vec<f64>,
    /// Two triangles, and the corner of each that is not on the fold.
    folds: Vec<([u32; 2], [u8; 2], Hinge, Crease)>,
    tets: Vec<Tet>,
    springs: Vec<(Spring, f64)>,
    arches: Vec<(Arch, Crease)>,
    matter: Vec<Matter>,
    /// Mass each corner of a triangle, end of a spring or corner of a tet brings.
    tri_mass: Vec<f64>,
    spring_mass: Vec<f64>,
    tet_mass: Vec<f64>,
    radius: Vec<f32>,
    home: Vec<DVec3>,
}

#[cfg(target_os = "linux")]
const WHOLE: &str = include_str!("soft_whole.metal");
#[cfg(not(target_os = "linux"))]
const WHOLE: &str = "";

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct CgWhole {
    rounds: u32,
    folds: u32,
    tets: u32,
    springs: u32,
    arches: u32,
    before: u32,
    last_newton: u32,
    solve: u32,
}

pub struct World {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Pipeline>,
    #[cfg(target_os = "linux")]
    cg_groups: usize,
    b: HashMap<&'static str, Buffer>,
    field: Retained<ProtocolObject<dyn MTLTexture>>,
    shapes: Shapes,
    scenery: Vec<Scenery>,
    pins: Vec<Pin>,
    step: Step,
    settings: Settings,
    frame_seconds: f64,
    frame: usize,
    /// Groups of 8, 64, 512... points: where each size starts, and how many there are.
    groups: Vec<(usize, usize)>,
    /// Where each point given at the start is now: neighbors are kept together.
    place: Vec<u32>,
    /// The point each was torn from, by where they are kept.
    parent: Vec<u32>,
    /// Whether any fold can set, and any bend of rope.
    sets: [bool; 2],
    /// Which of `GRIPS` the frame began with.
    held: usize,
    /// And the one it ended with.
    holds: usize,
    last_steps: usize,
    strained: bool,
    boxed: bool,
    patch: usize,
    pub stats: Stats,
    told: Vec<Told>,
    pub seconds: f64,
    /// When set, every pass runs alone and its GPU seconds are added up here.
    pub profile: Option<BTreeMap<&'static str, (f64, u32)>>,
}
// SAFETY: Metal objects may be used from any thread, and a `World` is only ever used by one at a time.
unsafe impl Send for World {}

fn v3(v: DVec3) -> [f32; 3] {
    v.as_vec3().to_array()
}
fn v4(v: DVec3, w: f64) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}
fn at(p: &[f32; 4]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}
fn pose(s: &Scenery, f: f64) -> Pose {
    let f = f.clamp(0.0, (s.poses.len() - 1) as f64);
    let (i, t) = (f.floor() as usize, f.fract());
    if t == 0.0 {
        return s.poses[i];
    }
    let (a, b) = (s.poses[i], s.poses[i + 1]);
    Pose { p: a.p.lerp(b.p, t), q: a.q.slerp(b.q, t) }
}
fn upload<T: Copy>(d: &ProtocolObject<dyn MTLDevice>, data: &[T], room: usize) -> Result<Buffer, Diagnostic> {
    let b = d
        .newBufferWithLength_options(
            (data.len().max(room) * size_of::<T>()).max(16),
            MTLResourceOptions::StorageModeShared,
        )
        .ok_or_else(|| fail("buffer", "out of memory"))?;
    // SAFETY: the buffer is at least as long as the data, which is plain numbers.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast(), size_of_val(data));
    }
    Ok(b)
}
fn gpu_buf<T: Copy>(d: &ProtocolObject<dyn MTLDevice>, room: usize) -> Result<Buffer, Diagnostic> {
    d.newBufferWithLength_options((room * size_of::<T>()).max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| fail("buffer", "out of memory"))
}
/// The buffer's numbers, to read and write. The caller sees to it that no kernel runs on it and that no other view of
/// it is in use.
#[allow(clippy::mut_from_ref)] // a buffer is shared memory: that it is borrowed says nothing about its contents
fn view<T>(b: &Buffer) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast(), b.length() / size_of::<T>()) }
}
/// Read-only view of a GPU buffer. On CUDA/Linux, uses explicit DMA (`copied`) so GPU-resident managed pages never
/// fault to CPU; on Metal/macOS, returns a zero-copy slice of unified memory.
#[cfg(target_os = "linux")]
fn read_slice<T: Copy>(b: &Buffer) -> std::borrow::Cow<'_, [T]> {
    std::borrow::Cow::Owned(b.copied(b.length() / size_of::<T>()))
}
#[cfg(not(target_os = "linux"))]
fn read_slice<T: Copy>(b: &Buffer) -> std::borrow::Cow<'_, [T]> {
    std::borrow::Cow::Borrowed(view::<T>(b))
}

impl Shapes {
    fn new(parts: &[Part], sewn: &[[u32; 2]]) -> Self {
        let mut s = Shapes {
            tris: vec![],
            skins: vec![],
            rope: vec![],
            tears: vec![],
            folds: vec![],
            tets: vec![],
            springs: vec![],
            arches: vec![],
            matter: vec![],
            tri_mass: vec![],
            spring_mass: vec![],
            tet_mass: vec![],
            radius: vec![],
            home: vec![],
        };
        for part in parts {
            let (base, m, q) = (s.home.len() as u32, s.matter.len() as u32, &part.stuff);
            s.home.extend(&part.points);
            let solid = matches!(part.shape, Shape::Solid { .. });
            let nu = q.poisson.clamp(0.0, 0.495);
            s.matter.push(if solid {
                let (mu, lam) = (q.stretch / (2.0 * (1.0 + nu)), q.stretch * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)));
                let lam = lam + mu; // in this form of the energy (Smith et al. 2018)
                Matter {
                    mu: mu as f32,
                    lam: lam as f32,
                    alpha: (1.0 + mu / lam) as f32,
                    damp: q.damp as f32,
                    drag: 0.0,
                    skin: 0.0,
                }
            } else {
                Matter {
                    mu: (q.stretch / (2.0 * (1.0 + nu))) as f32,
                    lam: (q.stretch * nu / (1.0 - nu * nu)) as f32,
                    alpha: 0.0,
                    damp: q.damp as f32,
                    drag: q.drag as f32,
                    skin: q.skin as f32,
                }
            });
            let mut outside = vec![solid; part.points.len()];
            let mut sheet = |s: &mut Shapes, tris: &[[u32; 3]], m: u32, tear: f64, weight: f64| {
                for t in tris {
                    let [a, b, c] = t.map(|i| part.points[i as usize]);
                    for i in t {
                        outside[*i as usize] = false;
                    }
                    let (n, x) = ((b - a).cross(c - a), (b - a).normalize());
                    let y = n.normalize().cross(x);
                    let (bx, cx, cy) = ((b - a).length(), (c - a).dot(x), (c - a).dot(y));
                    s.skins.push(Skin {
                        u: [1.0 / bx, -cx / (bx * cy)].map(|x| x as f32),
                        v: [0.0, (1.0 / cy) as f32],
                        area: (n.length() / 2.0) as f32,
                        matter: m,
                    });
                    s.tris.push(t.map(|i| i + base));
                    s.rope.push(false);
                    s.tears.push(tear);
                    s.tri_mass.push(n.length() / 6.0 * weight);
                }
            };
            match &part.shape {
                Shape::Sheet(tris) => {
                    let first = s.tris.len() as u32;
                    let mut sides: BTreeMap<[u32; 2], Vec<(u32, u8)>> = BTreeMap::new();
                    for (i, t) in tris.iter().enumerate() {
                        for k in 0..3 {
                            let (a, b) = (t[(k + 1) % 3], t[(k + 2) % 3]);
                            sides.entry([a.min(b), a.max(b)]).or_default().push((i as u32, k as u8));
                        }
                    }
                    // The seam: whatever lies close to an open edge.
                    let open: Vec<[DVec3; 2]> = if q.hem > 0.0 {
                        sides.iter().filter(|x| x.1.len() == 1).map(|x| x.0.map(|i| part.points[i as usize])).collect()
                    } else {
                        vec![]
                    };
                    let seam = |p: DVec3| {
                        open.iter().any(|[a, b]| {
                            let d = *b - *a;
                            p.distance_squared(*a + d * ((p - *a).dot(d) / d.length_squared()).clamp(0.0, 1.0))
                                < q.hem * q.hem
                        })
                    };
                    if !open.is_empty() {
                        let c = s.matter[m as usize];
                        s.matter.push(Matter { mu: c.mu * 3.0, lam: c.lam * 3.0, ..c });
                    }
                    for t in tris {
                        let hem = seam(t.iter().map(|i| part.points[*i as usize]).sum::<DVec3>() / 3.0);
                        sheet(
                            &mut s,
                            std::slice::from_ref(t),
                            m + hem as u32,
                            q.tear,
                            if hem { 3.0 * q.weight } else { q.weight },
                        );
                    }
                    for (_, two) in sides {
                        let [(t1, k1), (t2, k2)] = two[..] else { continue };
                        let (f, g) = (tris[t1 as usize], tris[t2 as usize]);
                        let v = [f[(k1 as usize + 1) % 3], f[(k1 as usize + 2) % 3], f[k1 as usize], g[k2 as usize]];
                        let [a, b, c, d] = v.map(|i| part.points[i as usize]);
                        let (n1, n2, e) = ((c - a).cross(c - b), (d - b).cross(d - a), b - a);
                        let rest = n1.cross(n2).dot(e.normalize()).atan2_(n1.dot(n2));
                        let stiff = if seam((a + b) / 2.0) { 20.0 } else { 1.0 } * q.bend * e.length_squared()
                            / ((n1.length() + n2.length()) / 2.0);
                        s.folds.push((
                            [t1 + first, t2 + first],
                            [k1, k2],
                            Hinge {
                                v: v.map(|i| i + base),
                                rest: rest as f32,
                                stiff: stiff as f32,
                                damp: q.damp_bend as f32,
                                crease: (q.crease * e.length() / ((n1.length() + n2.length()) / 2.0)).powi_(2) as f32,
                            },
                            Crease {
                                limit: if q.sets > 0.0 { 1.0 / q.sets } else { 0.0 } as f32,
                                time: q.sets_in as f32,
                                beside: [(t1 + first) << 2 | k1 as u32, (t2 + first) << 2 | k2 as u32],
                            },
                        ));
                    }
                }
                Shape::Line(ends) => {
                    let mut next: Vec<Vec<u32>> = vec![vec![]; part.points.len()];
                    for e in ends {
                        next[e[0] as usize].push(e[1]);
                        next[e[1] as usize].push(e[0]);
                        for i in e {
                            outside[*i as usize] = false;
                        }
                        let l = part.points[e[0] as usize].distance(part.points[e[1] as usize]);
                        let v = e.map(|i| i + base);
                        s.springs.push((
                            Spring {
                                v,
                                length: l as f32,
                                stiff: (q.stretch / l) as f32,
                                damp: q.damp as f32,
                                wide: (q.drag * q.thickness) as f32,
                            },
                            q.tear,
                        ));
                        s.spring_mass.push(l * q.weight / 2.0);
                        s.tris.push([v[0], v[1], v[1]]);
                        s.rope.push(true);
                        s.tears.push(f64::INFINITY);
                        s.tri_mass.push(0.0);
                        s.skins.push(Skin { u: [0.0; 2], v: [0.0; 2], area: 0.0, matter: m });
                    }
                    for (i, n) in next.iter().enumerate() {
                        if let [a, b] = n[..] {
                            let l = 0.5
                                * (part.points[a as usize].distance(part.points[i])
                                    + part.points[b as usize].distance(part.points[i]));
                            s.arches.push((
                                Arch {
                                    v: [a + base, i as u32 + base, b + base],
                                    stiff: (q.bend / l.powi_(3)) as f32,
                                    damp: q.damp_bend as f32,
                                    rest: 0.0,
                                },
                                Crease {
                                    limit: if q.sets > 0.0 { l * l / q.sets } else { 0.0 } as f32,
                                    time: q.sets_in as f32,
                                    beside: [0; 2],
                                },
                            ));
                        }
                    }
                }
                Shape::Solid { tets, faces } => {
                    s.matter.push(Matter {
                        mu: 0.0,
                        lam: 0.0,
                        alpha: 0.0,
                        damp: 0.0,
                        drag: q.drag as f32,
                        skin: q.skin as f32,
                    });
                    sheet(&mut s, faces, m + 1, f64::INFINITY, 0.0);
                    for t in tets {
                        let v = volume(&part.points, *t);
                        let [a, b, c, d] = t.map(|i| part.points[i as usize]);
                        let g = DMat3::from_cols(b - a, c - a, d - a).inverse().transpose();
                        s.tets.push(Tet {
                            v: t.map(|i| i + base),
                            g: [g.x_axis, g.y_axis, g.z_axis].map(v3),
                            volume: v as f32,
                            matter: m,
                            pad: 0,
                        });
                        s.tet_mass.push(v * q.weight / 4.0);
                    }
                }
            }
            s.radius.extend(outside.iter().map(|inner| if *inner { -1.0 } else { (q.thickness / 2.0) as f32 }));
        }
        // Sewing is as stiff as what it joins.
        for v in sewn {
            let k = s.matter.iter().map(|m| m.mu).filter(|m| *m > 0.0).fold(1000.0, f32::max).min(1e5);
            s.springs.push((Spring { v: *v, length: 0.0, stiff: k, damp: 1e-3, wide: 0.0 }, f64::INFINITY));
            s.spring_mass.push(0.0);
        }
        s
    }
    fn reorder(&mut self, order: &[u32], place: &[u32]) {
        let to = |v: &mut u32| *v = place[*v as usize];
        self.tris.iter_mut().flatten().for_each(to);
        self.folds.iter_mut().flat_map(|f| &mut f.2.v).for_each(to);
        self.tets.iter_mut().flat_map(|t| &mut t.v).for_each(to);
        self.springs.iter_mut().flat_map(|t| &mut t.0.v).for_each(to);
        self.arches.iter_mut().flat_map(|t| &mut t.0.v).for_each(to);
        self.home = order.iter().map(|i| self.home[*i as usize]).collect();
        self.radius = order.iter().map(|i| self.radius[*i as usize]).collect();
    }
    fn masses(&self) -> Vec<f64> {
        let mut m = vec![0.0; self.home.len()];
        for (t, w) in self.tris.iter().zip(&self.tri_mass) {
            for i in t {
                m[*i as usize] += w;
            }
        }
        for (t, w) in self.springs.iter().zip(&self.spring_mass) {
            for i in t.0.v {
                m[i as usize] += w;
            }
        }
        for (t, w) in self.tets.iter().zip(&self.tet_mass) {
            for i in t.v {
                m[i as usize] += w;
            }
        }
        m
    }
}

impl World {
    pub fn new(
        parts: &[Part],
        sewn: &[[u32; 2]],
        scenery: Vec<Scenery>,
        mut pins: Vec<Pin>,
        settings: Settings,
        frame_seconds: f64,
    ) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
            let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
            let source = if WHOLE.is_empty() {
                include_str!("soft.metal").to_string()
            } else {
                format!("{}\n{WHOLE}", include_str!("soft.metal"))
            };
            let lib = device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
                .map_err(|e| fail("shader", e.localizedDescription()))?;
            let mut kernels = HashMap::new();
            for name in NAMES.into_iter().chain((!WHOLE.is_empty()).then_some("cg_whole")) {
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| fail("shader", format!("missing {name}")))?;
                kernels.insert(
                    name,
                    device
                        .newComputePipelineStateWithFunction_error(&f)
                        .map_err(|e| fail(name, e.localizedDescription()))?,
                );
            }
            #[cfg(target_os = "linux")]
            let cg_groups = if std::env::var_os("STOKED_NO_WHOLE").is_some() {
                0
            } else {
                kernels["cg_whole"].groups_that_meet(256)
            };
            let mut shapes = Shapes::new(parts, sewn);
            // Neighbors go side by side in memory, which is quicker to read and makes the groups.
            let order = cluster(&shapes.home, 0..shapes.home.len() as u32);
            let mut place = vec![0u32; order.len()];
            for (new, old) in order.iter().enumerate() {
                place[*old as usize] = new as u32;
            }
            shapes.reorder(&order, &place);
            let given: Vec<DVec3> =
                parts.iter().flat_map(|p| std::iter::repeat_n(p.velocity, p.points.len())).collect();
            for p in &mut pins {
                p.point = place[p.point as usize];
            }
            let field = Self::texture(&device, [1; 3])?;
            let (x, v) = (
                shapes.home.iter().map(|p| v4(*p, 0.0)).collect::<Vec<_>>(),
                order.iter().map(|i| v4(given[*i as usize], 0.0)).collect::<Vec<_>>(),
            );
            let step = Step {
                dt: (frame_seconds / settings.steps as f64) as f32,
                friction: settings.friction as f32,
                grips: settings.grips as u32,
                hard: 1.0,
                keep: 1.0,
                air: settings.air as f32,
                cling: settings.cling as f32,
                gravity: v3(settings.gravity),
                wind: v3(settings.wind),
                gust: settings.gust as f32,
                gust_size: settings.gust_size.max(1e-3) as f32,
                ..Default::default()
            };
            let parent = (0..x.len() as u32).collect();
            let mut w = Self {
                device,
                queue,
                kernels,
                #[cfg(target_os = "linux")]
                cg_groups,
                b: HashMap::new(),
                field,
                shapes,
                scenery,
                pins,
                step,
                settings,
                frame_seconds,
                frame: 0,
                groups: vec![],
                place,
                parent,
                sets: [false; 2],
                held: 0,
                holds: 0,
                last_steps: 0,
                strained: false,
                boxed: false,
                patch: 64,
                stats: Stats::default(),
                told: vec![],
                seconds: 0.0,
                profile: None,
            };
            w.lay_out(&x, &v)?;
            Ok(w)
        })
    }

    fn texture(
        device: &ProtocolObject<dyn MTLDevice>,
        n: [usize; 3],
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, Diagnostic> {
        let t = MTLTextureDescriptor::new();
        t.setTextureType(MTLTextureType::Type3D);
        t.setPixelFormat(MTLPixelFormat::RGBA32Float);
        t.setUsage(MTLTextureUsage::ShaderRead);
        // SAFETY: plain sizes.
        unsafe {
            t.setWidth(n[0]);
            t.setHeight(n[1]);
            t.setDepth(n[2]);
        }
        device.newTextureWithDescriptor(&t).ok_or_else(|| fail("texture", "out of memory"))
    }
    /// Air that moves differently from place to place, on top of the wind: speeds at the centers of the cells of a box.
    pub fn blow(&mut self, n: [usize; 3], corner: DVec3, size: DVec3, speeds: &[[f32; 4]]) -> Result<(), Diagnostic> {
        assert_eq!(speeds.len(), n.iter().product::<usize>());
        self.field = Self::texture(&self.device, n)?;
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: n[0], height: n[1], depth: n[2] },
        };
        // SAFETY: the slice holds exactly the region described, sixteen bytes per cell.
        unsafe {
            self.field.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                NonNull::from(speeds).cast(),
                n[0] * 16,
                n[0] * n[1] * 16,
            );
        }
        self.step.wind_on = 1.0;
        self.step.field_at = v3(corner);
        self.step.field_size = v3(size);
        Ok(())
    }

    /// Everything the GPU needs to know about the shapes, from scratch.
    fn lay_out(&mut self, x: &[[f32; 4]], v: &[[f32; 4]]) -> Result<(), Diagnostic> {
        let (s, n) = (&self.shapes, self.shapes.home.len());
        let masses = s.masses();
        let mut points: Vec<[f32; 4]> = x.iter().zip(&masses).map(|(p, m)| [p[0], p[1], p[2], *m as f32]).collect();
        // Air that moves along with sheets, as heavy as it takes to step the rest of it safely.
        let mut heft = vec![0f32; n];
        if self.settings.cling > 0.0 {
            let mut area = vec![0.0; n];
            for (t, q) in s.tris.iter().zip(&s.skins) {
                if s.matter[q.matter as usize].mu > 0.0 {
                    for i in t {
                        area[*i as usize] += q.area as f64 / 3.0;
                    }
                }
            }
            let each = 1.2
                * self.settings.cling
                * self.settings.air
                * (area.iter().sum::<f64>() / std::f64::consts::PI).sqrt();
            for i in 0..n {
                heft[i] = (each * area[i]) as f32;
                points[i][3] += heft[i];
            }
        }
        self.patch = 8;
        while n.div_ceil(self.patch) > 1024 {
            self.patch *= 8;
        }
        let mut home: Vec<[f32; 4]> = s.home.iter().map(|p| v4(*p, 0.0)).collect();
        let mut radius = s.radius.clone();
        let (mut stands, mut tris, mut drives) = (vec![false; n], Vec::<Tri>::new(), vec![]);
        // Every edge and corner belongs to the first triangle that has it.
        let mut edges: Vec<[u32; 2]> = vec![];
        // For grips: what each edge is called by others, and the edges of each triangle as parts.
        let (mut key, mut sides) = (vec![], vec![]);
        let mut seen = HashMap::new();
        for (t, rope) in s.tris.iter().zip(&s.rope) {
            let (mut flags, mut of) = (if *rope { 64 } else { 0 }, [0u32; 3]);
            for k in 0..if *rope { 2 } else { 3 } {
                if !std::mem::replace(&mut stands[t[k] as usize], true) {
                    flags |= 1 << k;
                }
            }
            for k in 0..if *rope { 1 } else { 3 } {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let e = *seen.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                    flags |= 8 << k;
                    key.push((tris.len() << 2 | k) as u32);
                    edges.push([a, if *rope { b | 1 << 31 } else { b }]);
                    edges.len() - 1
                });
                of[k] = (n + e) as u32;
            }
            sides.push(of);
            tris.push(Tri { v: *t, flags });
        }
        let (soft_edges, soft) = (edges.len(), tris.len());
        for (o, thing) in self.scenery.iter().enumerate() {
            let (base, moving, p) = (
                points.len() as u32,
                thing.poses.len() > 1,
                pose(thing, self.frame as f64 - self.settings.before as f64),
            );
            for (i, q) in thing.points.iter().enumerate() {
                points.push(v4(p.point(*q), 0.0));
                home.push(v4(thing.poses[0].point(*q), 0.0));
                if moving {
                    drives.push(Drive { vertex: base + i as u32, object: o as u32, at: v3(*q) });
                }
            }
            radius.resize(points.len(), 0.0);
            let (mut stands, mut seen) = (vec![false; thing.points.len()], std::collections::HashSet::new());
            for t in &thing.triangles {
                let mut flags = 128 | (o as u32) << 8;
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if !std::mem::replace(&mut stands[a as usize], true) {
                        flags |= 1 << k;
                    }
                    if seen.insert([a.min(b), a.max(b)]) {
                        flags |= 8 << k;
                        edges.push([a + base, b + base]);
                    }
                }
                tris.push(Tri { v: t.map(|i| i + base), flags });
            }
        }
        for p in self.pins.iter().filter(|p| p.until > self.frame) {
            points[p.point as usize][3] = 0.0;
            if let Some(o) = p.to.filter(|o| self.scenery[*o].poses.len() > 1) {
                drives.push(Drive {
                    vertex: p.point,
                    object: o as u32,
                    at: v3(self.scenery[o].poses[0].local(s.home[p.point as usize])),
                });
            }
        }
        // What each point is part of.
        let folds: Vec<Hinge> = s.folds.iter().map(|f| f.2).collect();
        let arches: Vec<Arch> = s.arches.iter().map(|x| x.0).collect();
        let creases: [Vec<Crease>; 2] = [s.folds.iter().map(|f| f.3).collect(), s.arches.iter().map(|x| x.1).collect()];
        self.sets = creases.each_ref().map(|c| c.iter().any(|c| c.limit > 0.0));
        let mut across = vec![u32::MAX; if self.sets[0] { 3 * s.tris.len() } else { 0 }];
        if self.sets[0] {
            for (e, f) in s.folds.iter().enumerate() {
                for (t, k) in f.0.iter().zip(f.1) {
                    across[3 * *t as usize + k as usize] = e as u32;
                }
            }
        }
        let springs: Vec<Spring> = s.springs.iter().map(|x| x.0).collect();
        let mut uses: Vec<Vec<u32>> = vec![vec![]; n];
        let mut add = |kind: u32, e: usize, v: &[u32]| {
            for (k, i) in v.iter().enumerate() {
                uses[*i as usize].push(kind << 29 | (k as u32) << 27 | e as u32);
            }
        };
        for (i, t) in s.tris.iter().enumerate() {
            if !s.rope[i] {
                add(0, i, t);
            }
        }
        for (i, t) in folds.iter().enumerate() {
            add(1, i, &t.v);
        }
        for (i, t) in s.tets.iter().enumerate() {
            add(2, i, &t.v);
        }
        for (i, t) in springs.iter().enumerate() {
            add(3, i, &t.v);
        }
        for (i, t) in s.arches.iter().enumerate() {
            add(4, i, &t.0.v);
        }
        let mut parts: Vec<Vec<u32>> = vec![vec![]; n];
        for (i, e) in edges[..soft_edges].iter().enumerate() {
            for (k, v) in [e[0], e[1] & 0x7fffffff].into_iter().enumerate() {
                parts[v as usize].push((k as u32) << 30 | (n + i) as u32);
            }
        }
        for (i, t) in s.tris.iter().enumerate() {
            if !s.rope[i] {
                for (k, v) in t.iter().enumerate() {
                    parts[*v as usize].push((k as u32) << 30 | (n + soft_edges + i) as u32);
                }
            }
        }
        let flat = |v: &[Vec<u32>]| {
            let mut first = vec![0u32];
            for x in v {
                first.push(first.last().unwrap() + x.len() as u32);
            }
            (first, v.concat())
        };
        let ((first, uses), (part_first, parts)) = (flat(&uses), flat(&parts));
        let (mut wide, mut at_group) = (n.div_ceil(8), 0);
        self.groups.clear();
        while self.groups.len() < 6 {
            self.groups.push((at_group, wide));
            at_group += wide;
            if wide <= 1 {
                break;
            }
            wide = wide.div_ceil(8);
        }
        // Boxes.
        let centers: Vec<DVec3> =
            tris.iter().map(|t| t.v.iter().map(|i| at(&points[*i as usize])).sum::<DVec3>() / 3.0).collect();
        let edge_centers: Vec<DVec3> = edges[..soft_edges]
            .iter()
            .map(|e| (at(&points[e[0] as usize]) + at(&points[(e[1] & 0x7fffffff) as usize])) * 0.5)
            .collect();
        let edge_order = cluster(&edge_centers, 0..soft_edges as u32);
        let skin_uv: Vec<[f32; 4]> = s.skins.iter().map(|q| [q.u[0], q.u[1], q.v[0], q.v[1]]).collect();
        let mut leaf = cluster(&centers, 0..soft as u32);
        leaf.extend(cluster(&centers, soft as u32..tris.len() as u32));
        let (mut tops, mut level, mut boxes, mut levels) = ([0u32; 8], tris.len(), 0, 0);
        loop {
            tops[levels] = boxes as u32;
            boxes += level;
            levels += 1;
            if level <= 1 {
                break;
            }
            level = level.div_ceil(8);
        }
        // Which boxes hold any scenery: soft triangles come first.
        let mut solid = vec![0u8; boxes];
        let mut size = tris.len();
        for l in 0..levels {
            for k in 0..size {
                let reach = (k + 1).saturating_mul(8usize.pow(l as u32)).min(tris.len());
                solid[tops[l] as usize + k] = (reach > soft) as u8;
            }
            size = size.div_ceil(8);
        }
        let grid = (2 * n).next_power_of_two().max(4096);
        // Contacts are looked for a little beyond where they must be.
        let mut lengths: Vec<f64> = edges[..soft_edges]
            .iter()
            .map(|e| s.home[e[0] as usize].distance(s.home[(e[1] & 0x7fffffff) as usize]))
            .collect();
        let mid = lengths.len() / 2;
        let typical = if lengths.is_empty() { 0.01 } else { *lengths.select_nth_unstable_by(mid, f64::total_cmp).1 };
        // How far each point may stray from where it was headed: less where the mesh is fine.
        let mut around = vec![(0.0, 0.0); points.len()];
        for e in &edges[..soft_edges] {
            let (a, b) = (e[0] as usize, (e[1] & 0x7fffffff) as usize);
            let l = s.home[a].distance(s.home[b]);
            for i in [a, b] {
                around[i].0 += l;
                around[i].1 += 1.0;
            }
        }
        let reach: Vec<[f32; 2]> = radius[..]
            .iter()
            .zip(&around)
            .map(|(r, (l, k))| [*r, (LOOSE * if *k > 0.0 { (l / k).min(typical) } else { typical }) as f32])
            .collect();
        let count = n + soft_edges + soft;
        self.step = Step {
            verts: n as u32,
            edges: soft_edges as u32,
            parts: count as u32,
            leaves: tris.len() as u32,
            moving: drives.len() as u32,
            objects: self.scenery.len() as u32,
            levels: levels as u32,
            tops,
            soft: soft as u32,
            slack: (0.2 * typical) as f32,
            ..self.step
        };
        let mut speed = v.to_vec();
        speed.resize(points.len(), [0.0; 4]);
        let d = &self.device;
        for (name, b) in [
            ("x", upload(d, &points, 0)?),
            ("x0", upload(d, &points, 0)?),
            ("base", upload(d, &points, 0)?),
            ("y", upload(d, &points, 0)?),
            ("aim", upload(d, &points, 0)?),
            ("from", upload(d, &points, 0)?),
            ("vel", upload(d, &speed, 0)?),
            ("gain", upload(d, &vec![[0f32; 4]; n], 0)?),
            ("home", upload(d, &home, 0)?),
            ("radius", upload(d, &reach, 0)?),
            ("heft", upload(d, &heft, 0)?),
            ("facing", gpu_buf::<[f32; 4]>(d, n)?),
            ("lean", gpu_buf::<[f32; 4]>(d, n)?),
            ("patch", gpu_buf::<[f32; 8]>(d, n.div_ceil(8))?),
            ("turned", gpu_buf::<[f32; 8]>(d, 2 * n + 8)?),
            ("tri", upload(d, &tris, 0)?),
            ("skin", upload(d, &s.skins, 0)?),
            ("skin_uv", upload(d, &skin_uv, 0)?),
            ("matter", upload(d, &s.matter, 0)?),
            ("hinge", upload(d, &folds, 0)?),
            ("tet", upload(d, &s.tets, 0)?),
            ("spring", upload(d, &springs, 0)?),
            ("arch", upload(d, &arches, 0)?),
            ("crease", upload(d, &creases[0], 0)?),
            ("bends", upload(d, &creases[1], 0)?),
            ("opens", gpu_buf::<f32>(d, if self.sets[0] { folds.len() } else { 0 })?),
            ("curl", gpu_buf::<[f32; 3]>(d, if self.sets[0] { soft } else { 0 })?),
            ("across", upload(d, &across, 0)?),
            ("rests", gpu_buf::<f32>(d, if self.sets.contains(&true) { folds.len() + arches.len() } else { 0 })?),
            ("drive", upload(d, &drives, 0)?),
            ("way", upload::<Way>(d, &[], self.scenery.len() * (MOST_STEPS + 1))?),
            ("first", upload(d, &first, 0)?),
            ("uses", upload(d, &uses, 0)?),
            ("part_first", upload(d, &part_first, 0)?),
            ("parts", upload(d, &parts, 0)?),
            ("leaf", upload(d, &leaf, 0)?),
            ("things", upload(d, &solid, 0)?),
            ("grid", gpu_buf::<[i32; 4]>(d, grid)?),
            ("steep", gpu_buf::<u32>(d, 4)?),
            ("box", gpu_buf::<[f32; 6]>(d, boxes)?),
            ("edge", upload(d, &edges, 0)?),
            ("edge_order", upload(d, &edge_order, 0)?),
            ("near", gpu_buf::<[f32; 6]>(d, count * SLOTS)?),
            ("count", gpu_buf::<u32>(d, count)?),
            ("room", gpu_buf::<f32>(d, count)?),
            ("hits", gpu_buf::<u32>(d, count)?),
            ("hit_list", gpu_buf::<u32>(d, count)?),
            ("hit_args", gpu_buf::<u32>(d, 4)?),
            ("has_hit", gpu_buf::<u8>(d, n)?),
            ("hit", gpu_buf::<[u32; 13]>(d, count * SLOTS)?),
            ("touch", gpu_buf::<[f32; 3]>(d, count * SLOTS)?),
            ("taut", gpu_buf::<[f32; 11]>(d, soft)?),
            ("cloth", gpu_buf::<[f32; 6]>(d, soft)?),
            ("bent", gpu_buf::<[f32; 14]>(d, folds.len())?),
            ("fold", gpu_buf::<f32>(d, folds.len())?),
            ("firm", gpu_buf::<[f32; 14]>(d, s.tets.len())?),
            ("solid", gpu_buf::<[f32; 9]>(d, s.tets.len())?),
            ("rope", gpu_buf::<[f32; 8]>(d, springs.len())?),
            ("tug", gpu_buf::<[f32; 3]>(d, springs.len())?),
            ("arched", gpu_buf::<[f32; 3]>(d, s.arches.len())?),
            ("rest", gpu_buf::<[f32; 4]>(d, n)?),
            ("go", gpu_buf::<[f32; 4]>(d, n)?),
            ("z", gpu_buf::<[f32; 4]>(d, n)?),
            ("p", gpu_buf::<[f32; 4]>(d, points.len())?),
            ("q", gpu_buf::<[f32; 4]>(d, n)?),
            ("own", gpu_buf::<[f32; 6]>(d, n)?),
            ("each", gpu_buf::<[f32; 6]>(d, n)?),
            ("groups", gpu_buf::<[f32; 6]>(d, at_group + wide)?),
            ("heap", gpu_buf::<[f32; 6]>(d, at_group + wide)?),
            ("left", gpu_buf::<[f32; 4]>(d, at_group + wide)?),
            ("some", gpu_buf::<f32>(d, n.div_ceil(256))?),
            ("k", gpu_buf::<f32>(d, 8)?),
            ("told", upload(d, &[0f32; 4], 0)?),
            ("course", upload(d, &[0f32; COURSE], 0)?),
            ("peaks", gpu_buf::<[u32; 2]>(d, n.div_ceil(256))?),
            ("worst", upload(d, &[0u32; 4], 0)?),
            ("tally", upload(d, &[0u32; 4], 0)?),
            ("lost", upload(d, &[0u32; 4], 0)?),
            ("held", upload(d, &[0u32; 4], 0)?),
            ("bad", upload(d, &[0u32; 4], 0)?),
            ("folded", upload(d, &[0u32; 4], 0)?),
            ("again", upload(d, &[0u32; 4], 0)?),
            ("args", gpu_buf::<u32>(d, 32)?),
            ("gate", upload(d, &[0u32; 16], 0)?),
            ("want", gpu_buf::<[f32; 4]>(d, n)?),
        ] {
            self.b.insert(name, b);
        }
        // Laid out anew, every grip begins anew: that costs a slip of friction * gravity * step^2, about a tenth of a
        // millimeter.
        let grips = self.step.grips > 0;
        self.held = 0;
        if !grips {
            (key, sides) = (vec![], vec![]);
        }
        let (key, sides) = (upload(d, &key, 0)?, upload(d, &sides, 0)?);
        self.b.insert("key", key);
        self.b.insert("sides", sides);
        for [count_of, pulls] in GRIPS {
            self.b.insert(count_of, gpu_buf::<u32>(d, if grips { count } else { 0 })?);
            self.b.insert(pulls, gpu_buf::<[u32; 4]>(d, if grips { count * HOLDS } else { 0 })?);
        }
        Ok(())
    }

    /// Where a point of the caller's is kept; those that tearing added stay put.
    fn slot(&self, i: usize) -> usize {
        self.place.get(i).map_or(i, |x| *x as usize)
    }
    /// Soft points, over all parts, then any that tearing added.
    pub fn len(&self) -> usize {
        self.shapes.home.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn points(&self) -> Vec<DVec3> {
        let x = read_slice::<[f32; 4]>(&self.b["x"]);
        (0..self.len()).map(|i| at(&x[self.slot(i)])).collect()
    }
    pub fn speeds(&self) -> Vec<DVec3> {
        let x = read_slice::<[f32; 4]>(&self.b["vel"]);
        (0..self.len()).map(|i| at(&x[self.slot(i)])).collect()
    }
    pub fn masses(&self) -> Vec<f64> {
        let m = self.shapes.masses();
        (0..m.len()).map(|i| m[self.slot(i)]).collect()
    }
    /// Triangles of all parts in the order given, with corners as they are after any tearing. Rope counts too, one per
    /// piece.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        let mut back = self.place.clone();
        for (i, p) in self.place.iter().enumerate() {
            back[*p as usize] = i as u32;
        }
        self.shapes.tris.iter().map(|t| t.map(|v| back.get(v as usize).copied().unwrap_or(v))).collect()
    }
    /// The point each point was torn from, itself if it was there from the start.
    pub fn parents(&self) -> Vec<u32> {
        let mut back = self.place.clone();
        for (i, p) in self.place.iter().enumerate() {
            back[*p as usize] = i as u32;
        }
        (0..self.len())
            .map(|i| {
                if i < self.place.len() {
                    i as u32
                } else {
                    let p = self.parent[i];
                    back.get(p as usize).copied().unwrap_or(p)
                }
            })
            .collect()
    }
    /// The frame whose solves left the largest share, among those that had at least a tenth as much to do as the
    /// busiest.
    pub fn told(&self) -> Option<Told> {
        let most = self.told.iter().map(Told::whole).fold(0.0, f64::max);
        let worst = |t: &&Told| {
            let [a, b] = t.shares();
            a.max(b)
        };
        let mut t = self
            .told
            .iter()
            .filter(|t| t.begun > 0.0 && t.whole() >= 0.1 * most)
            .max_by(|a, b| worst(a).total_cmp(&worst(b)))?
            .clone();
        let given = |p: u32| self.place.iter().position(|x| *x == p).map_or(p, |i| i as u32);
        t.point = t.point.map(given);
        if let Some(Touch::Soft(p)) = &mut t.touches {
            *p = given(*p);
        }
        Some(t)
    }
    pub fn slack(&self) -> f64 {
        self.step.slack as f64
    }

    fn pass(&self, enc: &Encoder, name: &'static str, s: &Step, n: usize, buffers: &[&str]) {
        if n == 0 {
            return;
        }
        enc.setComputePipelineState(&self.kernels[name]);
        // SAFETY: `s` outlives the call, and each kernel's bindings match its signature.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(s).cast(), size_of::<Step>(), 0);
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 1);
            }
            if name == "predict" || name == "crest" {
                enc.setTexture_atIndex(Some(&self.field), 0);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: n, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
    }
    fn pass_groups(
        &self,
        enc: &Encoder,
        name: &'static str,
        s: &Step,
        groups: usize,
        threads: usize,
        scratch: usize,
        buffers: &[&str],
    ) {
        if groups == 0 {
            return;
        }
        enc.setComputePipelineState(&self.kernels[name]);
        // SAFETY: `s` outlives the call, and each kernel's bindings match its signature.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(s).cast(), size_of::<Step>(), 0);
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 1);
            }
            if scratch > 0 {
                enc.setThreadgroupMemoryLength_atIndex(scratch, 0);
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: groups, height: 1, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
    }

    /// One frame. Fails if a number went bad.
    pub fn advance(&mut self) -> Result<(), Diagnostic> {
        autoreleasepool(|_| self.advance_inner())
    }
    fn advance_inner(&mut self) -> Result<(), Diagnostic> {
        if self.pins.iter().any(|p| p.until == self.frame && p.until > 0) {
            self.keep_creases();
            self.relay()?;
        }
        // Should the steps turn out too long, the frame is done over with shorter ones.
        // Read `vel` once and reuse it for both `enough` and retry backup.
        let kept_vel = read_slice::<[f32; 4]>(&self.b["vel"]);
        let mut steps = self.enough(&kept_vel);
        let kept = [
            ("x", read_slice::<[f32; 4]>(&self.b["x"]).into_owned()),
            ("vel", kept_vel.into_owned()),
            ("gain", read_slice::<[f32; 4]>(&self.b["gain"]).into_owned()),
        ];
        let tears =
            self.shapes.tears.iter().any(|t| t.is_finite()) || self.shapes.springs.iter().any(|t| t.1.is_finite());
        if tears {
            self.keep_creases();
        }
        let shapes = if tears { Some((self.shapes.clone(), self.parent.clone())) } else { None };
        let torn = self.stats.torn;
        let mut back = false; // whether the creases the frame began with must be fetched back
        loop {
            self.attempt(steps, tears, back)?;
            let held = read_slice::<u32>(&self.b["held"])[0] as usize;
            let crossed = read_slice::<u32>(&self.b["bad"])[0];
            if steps >= MOST_STEPS || (held <= self.len() * steps / 100 && crossed <= self.stats.crossed) {
                break;
            }
            back = self.stats.torn == torn;
            if self.stats.torn > torn {
                let (s, p) = shapes.clone().unwrap();
                (self.shapes, self.parent) = (s, p);
                self.stats.torn = torn;
                let n = self.len();
                self.lay_out(&kept[0].1[..n], &kept[1].1[..n])?;
            }
            for (n, b) in &kept {
                view::<[f32; 4]>(&self.b[n])[..b.len()].copy_from_slice(b);
            }
            self.boxed = false;
            self.stats.steps += steps as u32;
            steps = (steps * 2).min(MOST_STEPS);
        }
        self.frame += 1;
        self.held = self.holds;
        let sum = |n: &str| read_slice::<u32>(&self.b[n])[0];
        let ([broken, unreal, cut, _], [begun, left, first, before]) =
            (read_slice::<[u32; 4]>(&self.b["tally"])[0], read_slice::<[f32; 4]>(&self.b["told"])[0]);
        let course: Vec<f32> = read_slice::<f32>(&self.b["course"])[..=self.effort().1].to_vec();
        let [[_, worst], [_, other]] = read_slice::<[[u32; 2]; 2]>(&self.b["worst"])[0];
        if unreal > 0 {
            return Err(Diagnostic::error(
                "BLEW_UP",
                "cloth",
                format!("frame {}: {unreal} solves met a number that is not one", self.frame),
            )
            .with(["more `steps`", "less `stretch` or `bend`"]));
        }
        if broken > 0 {
            return Err(Diagnostic::error(
                "BROKE_DOWN",
                "cloth",
                format!("frame {}: {broken} solves broke down: the stiffness is not positive any more", self.frame),
            )
            .with(["more `steps`", "less `stretch` or `bend`"]));
        }
        let held_count = sum("held");
        self.stats = Stats {
            steps: self.stats.steps + steps as u32,
            crossed: sum("bad"),
            lost: self.stats.lost + sum("lost"),
            held: self.stats.held + held_count,
            again: self.stats.again + read_slice::<u32>(&self.b["again"])[1],
            torn: self.stats.torn,
            stalled: self.stats.stalled + read_slice::<u32>(&self.b["folded"])[1],
            cut: self.stats.cut + cut,
            begun: self.stats.begun + begun as f64,
            left: self.stats.left + left as f64,
        };
        let x_now = read_slice::<[f32; 4]>(&self.b["x"]);
        let point = Some(worst).filter(|p| begun > 0.0 && (*p as usize) < self.len());
        self.told.push(Told {
            frame: self.frame,
            steps,
            begun: begun as f64,
            left: left as f64,
            first: first as f64,
            before: before as f64,
            course,
            point,
            at: point.map_or(DVec3::ZERO, |p| at(&x_now[p as usize])),
            touches: point.and_then(|_| self.whose(other as usize)),
        });
        (self.last_steps, self.strained) = (steps, held_count as usize > self.len() * steps / 200);
        if x_now[..self.len()].iter().any(|p| !(p[0] + p[1] + p[2]).is_finite()) {
            return Err(Diagnostic::error("BLEW_UP", "cloth", "a point has no finite place any more")
                .with(["more `steps`", "less `stretch` or `bend`"]));
        }
        Ok(())
    }

    fn attempt(&mut self, steps: usize, tears: bool, back: bool) -> Result<(), Diagnostic> {
        self.step.dt = (self.frame_seconds / steps as f64) as f32;
        let o = self.scenery.len();
        let mut stirs = vec![false; steps];
        if o > 0 {
            let ways = view::<Way>(&self.b["way"]);
            let mut prev = vec![Way { p: [0.0; 4], q: [0.0; 4] }; o];
            for k in 0..=steps {
                for (i, s) in self.scenery.iter().enumerate() {
                    let p = pose(s, self.frame as f64 - self.settings.before as f64 + k as f64 / steps as f64);
                    let w = Way { p: v4(p.p, 0.0), q: p.q.as_quat().to_array() };
                    ways[k * o + i] = w;
                    if k > 0 && (prev[i].p != w.p || prev[i].q != w.q) {
                        stirs[k - 1] = true;
                    }
                    prev[i] = w;
                }
            }
        }
        // Tearing changes the shapes, so it is looked at a few times a frame, and only where something can tear.
        let run = if tears { steps.div_ceil(4) } else { steps };
        let mut k = 0;
        let mut held = self.held;
        if self.sets.contains(&true) {
            self.put_by(back)?;
        }
        while k < steps {
            let to = (k + run).min(steps);
            self.run(k..to, to == steps, &mut held, &stirs)?;
            k = to;
            if tears && self.tear()? {
                held = self.held;
            }
        }
        self.holds = held;
        Ok(())
    }

    /// Steps the coming frame needs: more while things move fast, so that nothing outruns the search for contacts.
    fn enough(&self, vel: &[[f32; 4]]) -> usize {
        let f = self.frame as f64 - self.settings.before as f64;
        let thing = self
            .scenery
            .iter()
            .filter(|s| s.poses.len() > 1)
            .map(|s| {
                let (a, b) = (pose(s, f), pose(s, f + 1.0));
                s.points.iter().map(|p| a.point(*p).distance_squared(b.point(*p))).fold(0.0, f64::max).sqrt()
            })
            .fold(0.0, f64::max);
        let soft =
            vel[..self.len()].iter().map(|v| at(v).length_squared()).fold(0.0, f64::max).sqrt() * self.frame_seconds;
        let slack = self.step.slack as f64;
        // Points that wanted further than contacts were looked for say the last steps were too long; relax again
        // slowly.
        let calm = if self.strained { self.last_steps * 2 } else { self.last_steps * 3 / 4 };
        ((thing / (FAST * slack)).max(soft / (5.0 * slack)).ceil() as usize)
            .max(calm)
            .clamp(self.settings.steps, MOST_STEPS)
    }

    /// What stays bent, put by before a frame or fetched back.
    fn put_by(&self, back: bool) -> Result<(), Diagnostic> {
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        let (folds, arches) = (self.shapes.folds.len(), self.shapes.arches.len());
        self.pass(
            &enc,
            "creases_kept",
            &Step { level_from: back as u32, level_count: folds as u32, ..self.step },
            folds + arches,
            &["hinge", "arch", "rests"],
        );
        enc.endEncoding();
        command.commit();
        Ok(())
    }
    /// The shapes learn what has set, before they are laid out anew.
    fn keep_creases(&mut self) {
        if self.sets[0] {
            for (f, h) in self.shapes.folds.iter_mut().zip(view::<Hinge>(&self.b["hinge"]).iter()) {
                f.2.rest = h.rest;
            }
        }
        if self.sets[1] {
            for (f, h) in self.shapes.arches.iter_mut().zip(view::<Arch>(&self.b["arch"]).iter()) {
                f.0.rest = h.rest;
            }
        }
    }
    /// Corrections in each step and rounds in each of those: shorter steps are easier to solve.
    fn effort(&self) -> (usize, usize) {
        let easier = self.settings.steps as f64 * self.step.dt as f64 / self.frame_seconds;
        (
            (self.settings.newton as f64 * easier).ceil() as usize,
            (self.settings.rounds as f64 * easier).ceil().max(6.0) as usize,
        )
    }
    /// What a point is, by its number among all: a soft one, or on which piece of scenery.
    fn whose(&self, v: usize) -> Option<Touch> {
        let n = self.step.verts as usize;
        if v == u32::MAX as usize {
            return None;
        }
        if v < n {
            return Some(Touch::Soft(v as u32));
        }
        let mut past = v - n;
        for (o, thing) in self.scenery.iter().enumerate() {
            if past < thing.points.len() {
                return Some(Touch::Thing(o));
            }
            past -= thing.points.len();
        }
        None
    }

    fn run(
        &mut self,
        which: std::ops::Range<usize>,
        last: bool,
        held: &mut usize,
        stirs_at: &[bool],
    ) -> Result<(), Diagnostic> {
        let (n, leaves) = (self.step.verts as usize, self.step.leaves as usize);
        let (newton, rounds) = self.effort();
        let mut profile = self.profile.take();
        let (mut command, mut seconds) =
            (self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?, 0.0);
        let mut enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        macro_rules! mark {
            ($name:expr) => {
                if let Some(times) = &mut profile {
                    enc.endEncoding();
                    command.commit();
                    command.waitUntilCompleted();
                    let (e, t) = (times.entry($name).or_default(), command.GPUEndTime() - command.GPUStartTime());
                    e.0 += t;
                    e.1 += 1;
                    seconds += t;
                    command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                    enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                }
            };
        }
        macro_rules! go { ($name:expr, $s:expr, $n:expr, [$($b:expr),*]) => {{ self.pass(&enc, $name, $s, $n, &[$($b),*]); mark!($name); }} }
        macro_rules! go_grp { ($name:expr, $s:expr, $g:expr, $t:expr, $sc:expr, [$($b:expr),*]) => {{ self.pass_groups(&enc, $name, $s, $g, $t, $sc, &[$($b),*]); mark!($name); }} }
        macro_rules! boxes {
            ($s:expr, $a:expr, $b:expr) => {{
                go!("wrap", $s, leaves, [$a, $b, "radius", "tri", "leaf", "box"]);
                if self.step.levels >= 2 {
                    go_grp!("climb_first", $s, leaves.div_ceil(64), 64, 72 * 24, ["box"]);
                }
                if self.step.levels >= 4 {
                    go_grp!("climb_top", &Step { level_from: 0, ..*$s }, 1, 256, 0, ["box", "args"]);
                }
            }};
        }
        // Only if the last `decide` found reason to. Its sizes: parts, points, leaves, climb_first.
        macro_rules! maybe { ($name:expr, $s:expr, $size:expr, [$($b:expr),*]) => {{
            enc.setComputePipelineState(&self.kernels[$name]);
            // SAFETY: as in `pass`; `args` holds sets of three sizes.
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from($s).cast(), size_of::<Step>(), 0);
                for (i, b) in [$($b),*].iter().enumerate() { enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 1); }
                enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&self.b["args"], $size * 12, MTLSize { width: 64, height: 1, depth: 1 });
            }
            mark!($name);
        }} }
        macro_rules! maybe_scratch { ($name:expr, $s:expr, $size:expr, $t:expr, $sc:expr, [$($b:expr),*]) => {{
            enc.setComputePipelineState(&self.kernels[$name]);
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from($s).cast(), size_of::<Step>(), 0);
                for (i, b) in [$($b),*].iter().enumerate() { enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 1); }
                if $sc > 0 { enc.setThreadgroupMemoryLength_atIndex($sc, 0); }
                enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&self.b["args"], $size * 12, MTLSize { width: $t, height: 1, depth: 1 });
            }
            mark!($name);
        }} }
        // Find contacts around the aims, and go there as far as they allow. Whoever cannot has a new aim, so it is done
        // over; from round `sure` on, taking no chances.
        macro_rules! search {
            ($s:expr, $rounds:expr, $sure:expr) => {{
                for round in $rounds {
                    let s = &Step { level_from: (round >= $sure) as u32, ..*$s };
                    if round == 0 {
                        boxes!(s, "base", "aim");
                        go!(
                            "find_vert",
                            s,
                            n,
                            [
                                "base", "aim", "radius", "tri", "leaf", "box", "near", "count", "home", "lost", "room",
                                "again"
                            ]
                        );
                        go!(
                            "find_edge",
                            s,
                            s.edges as usize,
                            [
                                "base",
                                "aim",
                                "radius",
                                "tri",
                                "leaf",
                                "box",
                                "edge",
                                "near",
                                "count",
                                "home",
                                "lost",
                                "room",
                                "again",
                                "edge_order"
                            ]
                        );
                        go!(
                            "find_tri",
                            s,
                            s.soft as usize,
                            [
                                "base", "aim", "radius", "tri", "leaf", "box", "near", "count", "home", "lost", "room",
                                "again"
                            ]
                        );
                        go!(
                            "start",
                            s,
                            n,
                            [
                                "x",
                                "base",
                                "aim",
                                "part_first",
                                "parts",
                                "count",
                                "near",
                                "from",
                                "again",
                                "room",
                                "radius",
                                "tally"
                            ]
                        );
                    } else {
                        maybe!("wrap", s, 2, ["base", "aim", "radius", "tri", "leaf", "box"]);
                        if self.step.levels >= 2 {
                            maybe_scratch!("climb_first", s, 3, 64, 72 * 24, ["box"]);
                        }
                        if self.step.levels >= 4 {
                            maybe_scratch!("climb_top", &Step { level_from: 1, ..*s }, 6, 256, 0, ["box", "args"]);
                        }
                        maybe!(
                            "find_vert",
                            s,
                            1,
                            [
                                "base", "aim", "radius", "tri", "leaf", "box", "near", "count", "home", "lost", "room",
                                "again"
                            ]
                        );
                        maybe!(
                            "find_edge",
                            s,
                            4,
                            [
                                "base",
                                "aim",
                                "radius",
                                "tri",
                                "leaf",
                                "box",
                                "edge",
                                "near",
                                "count",
                                "home",
                                "lost",
                                "room",
                                "again",
                                "edge_order"
                            ]
                        );
                        maybe!(
                            "find_tri",
                            s,
                            5,
                            [
                                "base", "aim", "radius", "tri", "leaf", "box", "near", "count", "home", "lost", "room",
                                "again"
                            ]
                        );
                        maybe!(
                            "start",
                            s,
                            1,
                            [
                                "x",
                                "base",
                                "aim",
                                "part_first",
                                "parts",
                                "count",
                                "near",
                                "from",
                                "again",
                                "room",
                                "radius",
                                "tally"
                            ]
                        );
                    }
                    if round + 1 < $rounds.end {
                        if round == 0 {
                            go!("decide", s, 1, ["again", "args"]);
                        } else {
                            maybe_scratch!("decide", s, 6, 1, 0, ["again", "args"]);
                        }
                    } else {
                        go!("zero", s, 1, ["again"]);
                    }
                }
            }};
        }
        if which.start == 0 {
            go_grp!(
                "clear_frame",
                &Step { level_count: COURSE as u32, ..self.step },
                1,
                256,
                0,
                ["tally", "told", "course", "worst", "lost", "held", "bad", "folded", "again"]
            );
        }
        for k in which {
            let s = Step {
                substep: k as u32,
                time: ((self.frame as f64 + k as f64 * self.step.dt as f64 / self.frame_seconds) * self.frame_seconds)
                    as f32,
                ..self.step
            };
            go!("carry", &s, s.moving as usize, ["x", "x0", "y", "vel", "drive", "way", "aim", "base"]);
            let p = Step { level_count: n.div_ceil(self.patch) as u32, ..s };
            if s.cling > 0.0 {
                go!("crest", &s, n, ["x", "vel", "first", "uses", "tri", "matter", "skin", "facing", "lean", "gain"]);
                go!(
                    "turning",
                    &s,
                    n,
                    ["x", "facing", "lean", "first", "uses", "tri", "matter", "skin", "gain", "turned"]
                );
                let (mut from, mut count) = (0, n);
                for size in std::iter::successors(Some(8), |size| Some(size * 8)).take_while(|size| *size < self.patch)
                {
                    let to = from + count;
                    go!(
                        "patch_up",
                        &Step { level_from: from as u32, level_count: count as u32, level_to: to as u32, ..s },
                        n.div_ceil(size),
                        ["turned", "turned"]
                    );
                    (from, count) = (to, n.div_ceil(size));
                }
                go!(
                    "patches",
                    &Step { level_from: from as u32, level_count: count as u32, ..s },
                    p.level_count as usize,
                    ["turned", "patch"]
                );
            }
            go!(
                "predict",
                &p,
                n,
                [
                    "x", "x0", "y", "vel", "first", "uses", "tri", "skin", "matter", "aim", "spring", "gain", "base",
                    "heft", "facing", "patch"
                ]
            );
            let stirs = stirs_at[k];
            // Boxes of things at rest are still right from the step before.
            if stirs || !std::mem::replace(&mut self.boxed, true) {
                boxes!(&s, "x0", "aim");
            }
            let cells = self.b["grid"].length() / 16;
            let g = Step { level_count: cells as u32, ..s };
            go!("wipe", &g, cells, ["grid"]);
            go!("zero", &g, 1, ["steep"]);
            go!("drift", &g, n, ["x0", "aim", "grid"]);
            go!("steepest", &g, n, ["x0", "grid", "steep"]);
            go!(
                "sweep",
                &Step { level_to: 1, ..g },
                n,
                ["x0", "base", "tri", "leaf", "box", "way", "things", "grid", "steep"]
            );
            let tight = Step { slack: 0.0, level_from: 1, ..s };
            boxes!(&tight, "base", "base");
            go!(
                "crossings",
                &tight,
                self.b["edge"].length() / 8,
                ["base", "tri", "leaf", "box", "edge", "folded", "edge_order"]
            );
            go!("judge", &s, 1, ["folded", "again"]);
            go!("decide", &s, 1, ["again", "args"]);
            maybe!(
                "sweep",
                &Step { level_to: 0, ..g },
                1,
                ["x0", "base", "tri", "leaf", "box", "way", "things", "grid", "steep"]
            );
            go!("zero", &s, 1, ["again"]);
            search!(&s, 0..9u32, 7);
            for solve in 0..newton {
                let (tris, folds, tets, springs, arches) = (
                    s.soft as usize,
                    self.shapes.folds.len(),
                    self.shapes.tets.len(),
                    self.shapes.springs.len(),
                    self.shapes.arches.len(),
                );
                go!("zero", &s, 1, ["hit_args"]);
                go!(
                    "press",
                    &s,
                    s.parts as usize,
                    [
                        "x",
                        "x0",
                        "tri",
                        "edge",
                        "count",
                        "near",
                        "hits",
                        "hit",
                        GRIPS[*held][0],
                        GRIPS[*held][1],
                        "key",
                        "sides",
                        "hit_list",
                        "hit_args"
                    ]
                );
                go!("pack_hits", &s, 1, ["hit_args"]);
                go!("brace_cloth", &s, tris, ["x", "x0", "tri", "skin", "matter", "taut", "cloth"]);
                go!(
                    if self.sets[0] { "brace_creases" } else { "brace_folds" },
                    &s,
                    folds,
                    ["x", "x0", "hinge", "bent"]
                );
                go!("brace_solid", &s, tets, ["x", "x0", "tet", "matter", "firm", "solid"]);
                go!("brace_rope", &s, springs, ["x", "x0", "spring", "rope"]);
                go!("brace_arch", &s, arches, ["x", "x0", "arch", "arched"]);
                go!(
                    "gather",
                    &s,
                    n,
                    [
                        "x",
                        "y",
                        "first",
                        "uses",
                        "skin_uv",
                        "cloth",
                        "bent",
                        "tet",
                        "solid",
                        "rope",
                        "arched",
                        "part_first",
                        "parts",
                        "hits",
                        "hit",
                        "rest",
                        "go",
                        "has_hit"
                    ]
                );
                let levels = self.groups.len();
                let mut tops = [0; 8];
                for (t, g) in tops.iter_mut().zip(&self.groups) {
                    *t = g.0 as u32;
                }
                let wide = Step { tops, level_count: levels as u32, ..s };
                for l in 0..=levels {
                    go!(
                        "weigh",
                        &Step { level_from: l as u32, ..s },
                        n,
                        [
                            "x",
                            "tri",
                            "first",
                            "uses",
                            "skin_uv",
                            "taut",
                            "bent",
                            "hinge",
                            "tet",
                            "firm",
                            "spring",
                            "rope",
                            "arch",
                            "part_first",
                            "parts",
                            "hits",
                            "hit",
                            "edge",
                            if l == 0 { "own" } else { "each" },
                            "has_hit"
                        ]
                    );
                    if l > 0 {
                        let p_step =
                            Step { level_from: l as u32, level_to: if l <= 2 { tops[l - 1] } else { tops[1] }, ..wide };
                        go_grp!(
                            "pool_first",
                            &p_step,
                            n.div_ceil(64),
                            64,
                            72 * 24,
                            ["each", if l <= 2 { "groups" } else { "heap" }]
                        );
                        if l >= 3 {
                            go_grp!("pool_top", &p_step, 1, 256, 0, ["heap", "groups"]);
                        }
                    }
                }
                let sums = n.div_ceil(256);
                #[allow(unused_mut)]
                let mut used_whole = false;
                #[cfg(target_os = "linux")]
                if profile.is_none() && self.cg_groups > 0 && sums > 0 {
                    let cw = CgWhole {
                        rounds: rounds as u32,
                        folds: folds as u32,
                        tets: tets as u32,
                        springs: springs as u32,
                        arches: arches as u32,
                        before: (solve + 1 < newton) as u32,
                        last_newton: (solve + 2 == newton) as u32,
                        solve: solve as u32,
                    };
                    let want_groups = (tris + folds).div_ceil(256).max(tets.div_ceil(256)).max(sums).max(1);
                    let cg_g = self.cg_groups.min(self.device.processors().max(1)).min(want_groups);
                    enc.setComputePipelineState(&self.kernels["cg_whole"]);
                    // SAFETY: `wide` and `cw` outlive the command encoding; buffer order matches `cg_whole`.
                    unsafe {
                        enc.setBytes_length_atIndex(NonNull::from(&wide).cast(), size_of::<Step>(), 0);
                        enc.setBytes_length_atIndex(NonNull::from(&cw).cast(), size_of::<CgWhole>(), 1);
                        for (i, b) in [
                            "x",
                            "p",
                            "q",
                            "go",
                            "rest",
                            "z",
                            "tri",
                            "skin_uv",
                            "taut",
                            "cloth",
                            "hinge",
                            "bent",
                            "fold",
                            "tet",
                            "firm",
                            "solid",
                            "spring",
                            "rope",
                            "tug",
                            "arch",
                            "arched",
                            "edge",
                            "hits",
                            "hit",
                            "touch",
                            "hit_list",
                            "hit_args",
                            "first",
                            "uses",
                            "part_first",
                            "parts",
                            "has_hit",
                            "own",
                            "left",
                            "groups",
                            "some",
                            "k",
                            "told",
                            "tally",
                            "course",
                            "peaks",
                            "worst",
                            "gate",
                        ]
                        .iter()
                        .enumerate()
                        {
                            enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 2);
                        }
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: cg_g, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                    used_whole = true;
                }
                if !used_whole {
                    for round in 0..=rounds {
                        if round > 0 {
                            if tris > 0 && folds > 0 {
                                go!(
                                    "flow_cloth_folds",
                                    &s,
                                    tris + folds,
                                    ["p", "tri", "skin_uv", "taut", "cloth", "hinge", "bent", "fold"]
                                );
                            } else {
                                go!("flow_cloth", &s, tris, ["p", "tri", "skin_uv", "taut", "cloth"]);
                                go!("flow_folds", &s, folds, ["p", "hinge", "bent", "fold"]);
                            }
                            go!("flow_solid", &s, tets, ["p", "tet", "firm", "solid"]);
                            go!("flow_rope", &s, springs, ["p", "spring", "rope", "tug"]);
                            go!("flow_arch", &s, arches, ["p", "arch", "arched", "x"]);
                            {
                                enc.setComputePipelineState(&self.kernels["flow_hits"]);
                                unsafe {
                                    enc.setBytes_length_atIndex(NonNull::from(&s).cast(), size_of::<Step>(), 0);
                                    for (i, b) in ["p", "tri", "edge", "hits", "hit", "touch", "hit_list", "hit_args"]
                                        .iter()
                                        .enumerate()
                                    {
                                        enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, i + 1);
                                    }
                                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                    &self.b["hit_args"],
                                    0,
                                    MTLSize { width: 64, height: 1, depth: 1 },
                                );
                                }
                                mark!("flow_hits");
                            }
                            go_grp!(
                                "multiply",
                                &s,
                                sums,
                                256,
                                64,
                                [
                                    "x",
                                    "p",
                                    "q",
                                    "first",
                                    "uses",
                                    "skin_uv",
                                    "cloth",
                                    "bent",
                                    "fold",
                                    "tet",
                                    "solid",
                                    "tug",
                                    "arched",
                                    "part_first",
                                    "parts",
                                    "hits",
                                    "hit",
                                    "touch",
                                    "some",
                                    "has_hit"
                                ]
                            );
                            go_grp!("set_step", &s, 1, 256, 64, ["some", "k"]);
                        }
                        go_grp!(
                            "ease_coarsen",
                            &Step { level_from: (round > 0) as u32, ..wide },
                            n.div_ceil(64),
                            64,
                            72 * 16,
                            ["k", "go", "rest", "p", "q", "left"]
                        );
                        if levels > 2 {
                            go_grp!("coarsen_top", &wide, 1, 256, 0, ["left"]);
                        }
                        go_grp!("relax", &wide, sums, 256, 64, ["x", "rest", "own", "left", "groups", "z", "some"]);
                        if round == rounds {
                            let before = (solve + 1 < newton) as u32;
                            if before == 0 {
                                go_grp!("peak", &s, sums, 256, 256 * 8, ["z", "peaks"]);
                            }
                            go_grp!(
                                "tell",
                                &Step {
                                    level_from: before,
                                    level_to: rounds as u32,
                                    level_count: (solve + 2 == newton) as u32,
                                    substep: solve as u32,
                                    ..s
                                },
                                1,
                                256,
                                256 * 8,
                                ["some", "k", "told", "tally", "course", "peaks", "worst"]
                            );
                            break;
                        }
                        go_grp!(
                            "set_blend",
                            &Step {
                                level_from: (round == 0) as u32,
                                level_to: round as u32,
                                level_count: (solve + 1 == newton) as u32,
                                ..s
                            },
                            1,
                            256,
                            64,
                            ["some", "k", "course"]
                        );
                        go!("aim_on", &s, n, ["k", "z", "p"]);
                    }
                }
                go!("step_on", &s, n, ["x", "go"]);
                go!(
                    "apart",
                    &Step { level_from: (solve + 1 < newton) as u32, ..s },
                    n,
                    [
                        "x",
                        "base",
                        "aim",
                        "part_first",
                        "parts",
                        "count",
                        "near",
                        "from",
                        "held",
                        "room",
                        "radius",
                        "want",
                        "again"
                    ]
                );
                if solve + 1 < newton {
                    go!("decide", &s, 1, ["again", "args"]);
                    maybe!("aim_there", &s, 1, ["want", "aim"]);
                    search!(&s, 1..5u32, 3);
                }
            }
            if s.grips > 0 {
                let next = (0..3).find(|i| *i != *held && *i != self.held).unwrap();
                go!(
                    "grip_on",
                    &s,
                    s.parts as usize,
                    [
                        "x",
                        "x0",
                        "tri",
                        "edge",
                        "count",
                        "near",
                        GRIPS[*held][0],
                        GRIPS[*held][1],
                        GRIPS[next][0],
                        GRIPS[next][1],
                        "key",
                        "sides"
                    ]
                );
                *held = next;
            }
            if self.sets[0] {
                let folds = self.shapes.folds.len();
                go!("crease_open", &s, folds, ["x", "hinge", "opens"]);
                go!("crease_curl", &s, s.soft as usize, ["skin", "across", "opens", "curl"]);
                go!("crease_folds", &s, folds, ["hinge", "crease", "opens", "curl", "skin"]);
            }
            if self.sets[1] {
                go!("crease_rope", &s, self.shapes.arches.len(), ["x", "arch", "bends"]);
            }
            go!("settle", &s, n, ["x", "x0", "vel", "gain"]);
        }
        if last {
            go!("against", &self.step, 1, ["part_first", "parts", "hits", "hit", "tri", "worst"]);
            let s = Step { slack: 0.0, ..self.step };
            boxes!(&s, "x", "x");
            let all = self.b["edge"].length() / 8;
            go!("crossings", &s, all, ["x", "tri", "leaf", "box", "edge", "bad", "edge_order"]);
        }
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if let Some(e) = command.error() {
            return Err(fail("command buffer", e.localizedDescription()));
        }
        #[cfg(target_os = "linux")]
        if self.cg_groups > 0 && read_slice::<u32>(&self.b["gate"])[2] != 0 {
            return Err(fail("cg_whole", "cooperative grid_barrier timed out"));
        }
        self.seconds += seconds + command.GPUEndTime() - command.GPUStartTime();
        self.profile = profile;
        Ok(())
    }

    /// Lay everything out again as it stands now.
    fn relay(&mut self) -> Result<(), Diagnostic> {
        let n = self.len();
        let (x, v) = (view::<[f32; 4]>(&self.b["x"])[..].to_vec(), view::<[f32; 4]>(&self.b["vel"])[..].to_vec());
        let kept = ["lost", "held", "bad", "again", "way", "folded", "told", "course", "worst", "tally"]
            .map(|b| (b, self.b[b].clone()));
        let old = self.step.verts as usize;
        let from = |i: usize| if i < old { i } else { self.parent[i] as usize };
        let (x, v): (Vec<_>, Vec<_>) = (0..n).map(|i| (x[from(i)], v[from(i)])).unzip();
        let things = self.b["x"].clone();
        self.lay_out(&x, &v)?;
        self.boxed = false;
        // Scenery stays where it is, part way through a frame.
        for name in ["x", "x0", "base", "y", "aim", "from"] {
            view::<[f32; 4]>(&self.b[name])[n..].copy_from_slice(&view::<[f32; 4]>(&things)[old..]);
        }
        for (n, b) in kept {
            self.b.insert(n, b);
        }
        Ok(())
    }

    /// Part cloth at the points where it is stretched too far, across the pull; true if it did. The new edges start
    /// where the old point was.
    fn tear(&mut self) -> Result<bool, Diagnostic> {
        let x: Vec<DVec3> = read_slice::<[f32; 4]>(&self.b["x"])[..self.len()].iter().map(at).collect();
        let s = &mut self.shapes;
        let mut worst: BTreeMap<u32, (f64, DVec3)> = BTreeMap::new();
        for (t, (q, limit)) in s.tris.iter().zip(s.skins.iter().zip(&s.tears)) {
            if !limit.is_finite() {
                continue;
            }
            let [a, b, c] = t.map(|i| x[i as usize]);
            let (u, v) = (q.u.map(|x| x as f64), q.v.map(|x| x as f64));
            let (f0, f1) = ((b - a) * u[0] + (c - a) * v[0], (b - a) * u[1] + (c - a) * v[1]);
            // The greatest stretch, and which way it pulls.
            let (xx, yy, xy) = (f0.length_squared(), f1.length_squared(), f0.dot(f1));
            let angle = 0.5 * (2.0 * xy).atan2_(xx - yy);
            let pull = f0 * angle.cos_() + f1 * angle.sin_();
            let over = (pull.length() - 1.0) / limit;
            if over > 1.0 {
                for i in t {
                    let w = worst.entry(*i).or_insert((0.0, DVec3::X));
                    if over > w.0 {
                        *w = (over, pull.normalize());
                    }
                }
            }
        }
        let snapped: Vec<usize> = s
            .springs
            .iter()
            .enumerate()
            .filter(|(_, (q, limit))| {
                q.length > 0.0 && x[q.v[0] as usize].distance(x[q.v[1] as usize]) / q.length as f64 - 1.0 > *limit
            })
            .map(|x| x.0)
            .collect();
        if worst.is_empty() && snapped.is_empty() {
            return Ok(false);
        }
        let mut order: Vec<(u32, f64, DVec3)> = worst.into_iter().map(|(i, (w, p))| (i, w, p)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut around: HashMap<u32, Vec<u32>> = order.iter().map(|w| (w.0, vec![])).collect();
        for (k, t) in s.tris.iter().enumerate() {
            for i in t {
                if let Some(v) = around.get_mut(i) {
                    v.push(k as u32);
                }
            }
        }
        self.keep_creases();
        let s = &mut self.shapes; // while folds and ropes still have their old numbers
        let mut shift: Vec<(usize, DVec3)> = vec![];
        // Neighbors do not part together: once one gives, the pull on the next changes.
        let mut done = std::collections::HashSet::new();
        for (i, _, pull) in order {
            let list = &around[&i];
            if list.iter().any(|t| s.tris[*t as usize].iter().any(|v| done.contains(v))) {
                continue;
            }
            let here = x[i as usize];
            let side = |t: u32| {
                let v = s.tris[t as usize];
                (v.iter().map(|k| x[*k as usize]).sum::<DVec3>() / 3.0 - here).dot(pull) > 0.0
            };
            let (go, stay): (Vec<u32>, Vec<u32>) = list.iter().partition(|t| side(**t));
            if go.is_empty() || stay.is_empty() {
                continue;
            }
            done.extend(list.iter().flat_map(|t| s.tris[*t as usize]));
            let new = s.home.len() as u32;
            s.home.push(s.home[i as usize]);
            s.radius.push(s.radius[i as usize]);
            self.parent.push(i);
            self.stats.torn += 1;
            // The two sides start a hair apart, each within its own cloth, so that it stays clear which is which.
            for (point, side) in [(i, &stay), (new, &go)] {
                let middle = side.iter().flat_map(|t| s.tris[*t as usize]).map(|v| x[v as usize]).sum::<DVec3>()
                    / (3 * side.len()) as f64;
                shift.push((point as usize, here.lerp(middle, 0.005)));
            }
            for t in go {
                for v in &mut s.tris[t as usize] {
                    if *v == i {
                        *v = new;
                    }
                }
            }
        }
        for k in snapped.iter().rev() {
            // A rope parts at one end of the piece that gave.
            let i = s.springs[*k].0.v[1];
            let new = s.home.len() as u32;
            if s.springs.iter().filter(|q| q.0.length > 0.0 && q.0.v.contains(&i)).count() < 2 {
                continue;
            }
            let a = s.springs[*k].0.v[0];
            s.springs[*k].0.v[1] = new;
            for t in &mut s.tris {
                if t[2] == t[1] && t[..2] == [a, i] {
                    *t = [a, new, new];
                }
            }
            s.arches.retain(|(q, _)| q.v[1] != i && !(q.v.contains(&a) && q.v.contains(&i) && q.v[1] == i));
            for (q, _) in &mut s.arches {
                if q.v[1] == a {
                    for v in &mut q.v {
                        if *v == i {
                            *v = new;
                        }
                    }
                }
            }
            s.home.push(s.home[i as usize]);
            s.radius.push(s.radius[i as usize]);
            self.parent.push(i);
            self.stats.torn += 1;
        }
        // A fold lives as long as both its triangles still share the edge.
        let tris = &s.tris;
        s.folds.retain_mut(|([t1, t2], [k1, k2], h, _)| {
            let (f, g, k1, k2) = (tris[*t1 as usize], tris[*t2 as usize], *k1 as usize, *k2 as usize);
            let (a, b, c, d) = (f[(k1 + 1) % 3], f[(k1 + 2) % 3], g[(k2 + 1) % 3], g[(k2 + 2) % 3]);
            h.v = [a, b, f[k1], g[k2]];
            (a, b) == (d, c) || (a, b) == (c, d)
        });
        self.relay()?;
        let x = view::<[f32; 4]>(&self.b["x"]);
        for (i, p) in shift {
            x[i] = v4(p, x[i][3] as f64);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soft_mesh::fill;
    const FRAME: f64 = 1.0 / 24.0;
    fn usual() -> Settings {
        Settings::default()
    }

    /// A sheet of `n` by `m` squares in the plane of `u` and `v`.
    fn sheet(n: usize, m: usize, corner: DVec3, u: DVec3, v: DVec3) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let points = (0..(n + 1) * (m + 1))
            .map(|i| corner + u * ((i % (n + 1)) as f64 / n as f64) + v * ((i / (n + 1)) as f64 / m as f64))
            .collect();
        let tris = (0..n * m)
            .flat_map(|i| {
                let a = (i / n * (n + 1) + i % n) as u32;
                let (b, c, d) = (a + 1, a + n as u32 + 1, a + n as u32 + 2);
                if (i % n + i / n).is_multiple_of(2) { [[a, b, d], [a, d, c]] } else { [[a, b, c], [b, d, c]] }
            })
            .collect();
        (points, tris)
    }
    fn still(points: Vec<DVec3>, triangles: Vec<[u32; 3]>) -> Scenery {
        Scenery { points, triangles, poses: vec![Pose { p: DVec3::ZERO, q: stoked_core::DQuat::IDENTITY }] }
    }
    fn cube(half: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        (
            (0..8)
                .map(|i| DVec3::new((i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64) * 2.0 * half - half)
                .collect(),
            vec![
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
            ],
        )
    }
    fn ball(r: f64, n: usize) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let mut p = vec![DVec3::Z * r];
        for i in 1..n {
            for j in 0..2 * n {
                let (a, b) = (std::f64::consts::PI * i as f64 / n as f64, std::f64::consts::PI * j as f64 / n as f64);
                p.push(DVec3::new(a.sin_() * b.cos_(), a.sin_() * b.sin_(), a.cos_()) * r);
            }
        }
        p.push(-DVec3::Z * r);
        let at = |i: usize, j: usize| (1 + (i - 1) * 2 * n + j % (2 * n)) as u32;
        let mut t = vec![];
        for j in 0..2 * n {
            t.push([0, at(1, j), at(1, j + 1)]);
            t.push([p.len() as u32 - 1, at(n - 1, j + 1), at(n - 1, j)]);
            for i in 1..n - 1 {
                t.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                t.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        (p, t)
    }
    fn bulk(p: &[DVec3], faces: &[[u32; 3]]) -> f64 {
        faces
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| p[i as usize]);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn the_shader_compiles() {
        World::new(&[], &[], vec![], vec![], usual(), FRAME).map_err(|d| eprintln!("{}", d.message)).unwrap();
    }

    #[test]
    fn a_hanging_rope_is_a_catenary() {
        for grips in [false, true] {
            // 3 m of rope between points 2 m apart. The sag follows from the length alone.
            let (n, long, wide) = (60, 3.0, 2.0);
            let points: Vec<DVec3> = (0..=n)
                .map(|i| {
                    let t = i as f64 / n as f64;
                    DVec3::new(wide * t, 0.0, -(long * long - wide * wide).sqrt() / 2.0 * (1.0 - (2.0 * t - 1.0).abs()))
                })
                .collect();
            let part = Part {
                points,
                shape: Shape::Line((0..n as u32).map(|i| [i, i + 1]).collect()),
                stuff: Stuff {
                    weight: 0.1,
                    stretch: 5000.0,
                    bend: 0.0,
                    thickness: 0.01,
                    damp: 0.01,
                    drag: 20.0,
                    ..Default::default()
                },
                velocity: DVec3::ZERO,
            };
            let mut w = World::new(
                &[part],
                &[],
                vec![],
                vec![Pin { point: 0, to: None, until: 1 << 30 }, Pin { point: n as u32, to: None, until: 1 << 30 }],
                Settings { grips, ..usual() },
                FRAME,
            )
            .unwrap();
            for _ in 0..240 {
                w.advance().unwrap();
            }
            let mut a = 1.0f64;
            for _ in 0..200 {
                a = wide / 2.0 / (long / (2.0 * a)).asinh_();
            }
            let p = w.points();
            let worst = p
                .iter()
                .map(|p| (p.z - a * (((p.x - wide / 2.0) / a).cosh_() - (wide / 2.0 / a).cosh_())).abs())
                .fold(0.0, f64::max);
            eprintln!("length {}", p.windows(2).map(|q| q[0].distance(q[1])).sum::<f64>());
            eprintln!(
                "grips {grips}, furthest from the catenary: {:.2} mm of {:.0} mm sag, {:?}",
                worst * 1e3,
                -p[n / 2].z * 1e3,
                w.stats
            );
            assert!(worst < 0.006, "{worst}");
        }
    }

    #[test]
    fn a_hanging_sheet_stretches_as_it_should() {
        // Its own weight stretches a hanging sheet by weight * g * length^2 / (2 * stiffness).
        let (points, tris) = sheet(20, 40, DVec3::ZERO, DVec3::X, -DVec3::Z * 2.0);
        let stuff = Stuff { weight: 0.3, stretch: 300.0, poisson: 0.0, damp: 0.01, drag: 0.0, ..Default::default() };
        let mut w = World::new(
            &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }],
            &[],
            vec![],
            (0..=20).map(|point| Pin { point, to: None, until: 1 << 30 }).collect(),
            usual(),
            FRAME,
        )
        .unwrap();
        let mut sum = 0.0;
        for f in 0..192 {
            w.advance().unwrap();
            if f >= 96 {
                sum += -w.points()[21 * 40 + 10].z / 96.0;
            }
        }
        let (got, want) = (sum - 2.0, 0.3 * 9.81 * 4.0 / 2.0 / 300.0);
        eprintln!("stretched {:.2} mm, theory {:.2} mm", got * 1e3, want * 1e3);
        assert!((got / want - 1.0).abs() < 0.08);
    }

    /// Cloth over a taut line: with `crease` it folds in a wider curve, and hangs as before away from it.
    #[test]
    fn sharp_folds_resist_more_than_gentle_ones() {
        let hung = |crease: f64| {
            let (points, tris) = sheet(6, 40, DVec3::ZERO, DVec3::X * 0.06, DVec3::Y * 0.4);
            let pins = (0..7).map(|i| Pin { point: 20 * 7 + i, to: None, until: 1 << 30 }).collect();
            let stuff = Stuff {
                weight: 0.13,
                stretch: 4000.0,
                bend: 2e-5,
                damp_bend: 0.05,
                drag: 0.0,
                crease,
                ..Default::default()
            };
            let mut w = World::new(
                &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }],
                &[],
                vec![],
                pins,
                usual(),
                FRAME,
            )
            .unwrap();
            for _ in 0..120 {
                w.advance().unwrap();
            }
            let p = w.points();
            (p[22 * 7 + 3].distance(p[18 * 7 + 3]), -p[3].z)
        };
        let ((sharp, deep), (wide, low)) = (hung(0.0), hung(0.03));
        assert!(wide > 1.15 * sharp && (low / deep - 1.0).abs() < 0.06, "{sharp} {wide} {deep} {low}");
    }
    #[test]
    fn beams_bend_as_theory_says() {
        // A stiff strip held along one edge: the tip drops by weight * g * L^4 / (8 * bend * (1 - nu^2)). `bend` is
        // that of a wide sheet; a narrow one also curls across, and folds along the edges of triangles do so as a plate
        // of nu = 1/3 would.
        let (long, bend) = (0.3, 0.06);
        let (points, tris) = sheet(4, 24, DVec3::ZERO, DVec3::X * 0.05, DVec3::Y * long);
        let pins = (0..10).map(|point| Pin { point, to: None, until: 1 << 30 }).collect(); // two rows: held level up to half a square beyond the second
        let stuff = Stuff {
            weight: 0.2,
            stretch: 3000.0,
            poisson: 0.0,
            bend,
            damp_bend: 0.05,
            drag: 0.0,
            ..Default::default()
        };
        let mut w = World::new(
            &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }],
            &[],
            vec![],
            pins,
            usual(),
            FRAME,
        )
        .unwrap();
        for _ in 0..120 {
            w.advance().unwrap();
        }
        let l = long * 23.5 / 24.0;
        let (got, want) = (-w.points()[24 * 5 + 2].z, 0.2 * 9.81 * l.powi_(4) / 8.0 / bend * 9.0 / 8.0);
        eprintln!("sheet: tip {:.2} mm, theory {:.2} mm", got * 1e3, want * 1e3);
        assert!((got / want - 1.0).abs() < 0.12);
        // The same for a solid bar: weight * g * L^4 / (8 E I) + shear.
        let (p, t) = cube(0.5);
        let p: Vec<DVec3> = p.iter().map(|p| (*p + 0.5) * DVec3::new(0.05, 0.4, 0.05)).collect();
        let f = fill(&p, &t, 0.05 / 6.0).unwrap();
        let pins = f
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.y < 1e-6)
            .map(|(i, _)| Pin { point: i as u32, to: None, until: 1 << 30 })
            .collect();
        let stuff = Stuff { weight: 1000.0, stretch: 5e6, poisson: 0.0, damp: 0.02, drag: 0.0, ..Default::default() };
        let mut w = World::new(
            &[Part {
                points: f.points.clone(),
                shape: Shape::Solid { tets: f.tets, faces: f.faces },
                stuff,
                velocity: DVec3::ZERO,
            }],
            &[],
            vec![],
            pins,
            usual(),
            FRAME,
        )
        .unwrap();
        for _ in 0..72 {
            w.advance().unwrap();
        }
        let now = w.points();
        let tip: Vec<f64> =
            f.points.iter().zip(&now).filter(|(a, _)| a.y > 0.4 - 1e-6).map(|(a, b)| a.z - b.z).collect();
        let (got, want) = (
            tip.iter().sum::<f64>() / tip.len() as f64,
            1000.0 * 9.81 * 0.4f64.powi_(4) / (8.0 * 5e6 * 0.05f64.powi_(2) / 12.0),
        );
        eprintln!("solid bar: tip {:.2} mm, theory {:.2} mm", got * 1e3, want * 1e3);
        assert!((got / want - 1.0).abs() < 0.12);
    }

    fn hard_drop() -> World {
        hard_drop_in(FRAME, usual())
    }
    fn hard_drop_in(frame: f64, settings: Settings) -> World {
        // A falling sheet at 8 m/s onto a cube on the ground, folding over itself.
        let (points, tris) =
            sheet(90, 90, DVec3::new(-0.9, -0.8, 0.9), DVec3::new(1.8, 0.1, 0.05), DVec3::new(-0.1, 1.8, 0.0));
        let (p, t) = cube(0.25);
        let ground = still(
            vec![
                DVec3::new(-9.0, -9.0, 0.0),
                DVec3::new(9.0, -9.0, 0.0),
                DVec3::new(-9.0, 9.0, 0.0),
                DVec3::new(9.0, 9.0, 0.0),
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        );
        let stuff = Stuff { weight: 0.15, stretch: 500.0, bend: 1e-5, thickness: 0.004, ..Default::default() };
        World::new(
            &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::Z * -8.0 }],
            &[],
            vec![ground, still(p.iter().map(|p| *p + DVec3::Z * 0.26).collect(), t)],
            vec![],
            settings,
            frame,
        )
        .unwrap()
    }
    /// More rounds leave less over, and the report says so.
    #[test]
    fn what_the_rounds_leave_over_is_told() {
        let after = |rounds: usize| {
            let mut w = hard_drop();
            w.settings.rounds = rounds;
            for _ in 0..12 {
                w.advance().unwrap();
            }
            w.stats
        };
        let (few, usual, many) = (after(6), after(16), after(128));
        eprintln!("left over: 6 rounds {:.2e}, 16 {:.2e}, 128 {:.2e}", few.share(), usual.share(), many.share());
        assert!(few.share() > 2.0 * usual.share() && usual.share() > 2.0 * many.share());
    }

    /// A number that is none stops the run, though the points themselves would stay put and look sound.
    #[test]
    fn a_number_gone_bad_stops_the_run() {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut w = hard_drop();
            w.advance().unwrap();
            let i = w.len() / 2;
            view::<[f32; 4]>(&w.b["vel"])[i][0] = bad;
            let e = (0..3).find_map(|_| w.advance().err());
            assert!(e.as_ref().is_some_and(|e| e.code == "BLEW_UP"), "{bad}: {e:?}");
        }
    }

    #[test]
    fn a_hard_drop_passes_through_nothing_and_repeats_exactly() {
        let (mut a, mut b) = (hard_drop(), hard_drop());
        for f in 0..60 {
            a.advance().unwrap();
            b.advance().unwrap();
            assert_eq!(a.stats.crossed, 0, "frame {f}: {:?}", a.stats);
            assert!(a.points() == b.points(), "frame {f} differs");
        }
        let low = a.points().iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        assert!(low > 0.0, "{low}");
    }

    fn balls(frame: f64, settings: Settings) -> (World, crate::soft_mesh::Filled) {
        let (p, t) = ball(0.2, 12);
        let f = fill(&p, &t, 0.04).unwrap();
        let stuff = Stuff {
            weight: 1000.0,
            stretch: 5e4,
            poisson: 0.49,
            damp: 0.003,
            thickness: 0.004,
            drag: 0.5,
            ..Default::default()
        };
        let parts: Vec<Part> = (0..3)
            .map(|i| Part {
                points: f
                    .points
                    .iter()
                    .map(|p| *p + DVec3::new(0.03 * i as f64, 0.0, 0.25 + 0.45 * i as f64))
                    .collect(),
                shape: Shape::Solid { tets: f.tets.clone(), faces: f.faces.clone() },
                stuff,
                velocity: DVec3::Z * -4.0,
            })
            .collect();
        let ground = still(
            vec![
                DVec3::new(-9.0, -9.0, 0.0),
                DVec3::new(9.0, -9.0, 0.0),
                DVec3::new(-9.0, 9.0, 0.0),
                DVec3::new(9.0, 9.0, 0.0),
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        );
        let w = World::new(&parts, &[], vec![ground], vec![], settings, frame).unwrap();
        (w, f)
    }
    fn curtain(frame: f64, settings: Settings) -> World {
        // A ball swings into a curtain at 6 m/s.
        let (points, tris) = sheet(60, 60, DVec3::new(-0.75, 0.0, 2.0), DVec3::X * 1.5, -DVec3::Z * 1.5);
        let (p, t) = ball(0.25, 16);
        let poses = (0..(2.5 / frame) as usize)
            .map(|f| Pose {
                p: DVec3::new(0.05, -1.0 + (6.0 * f as f64 * frame).min(2.0), 1.0),
                q: stoked_core::DQuat::IDENTITY,
            })
            .collect();
        World::new(
            &[Part {
                points,
                shape: Shape::Sheet(tris),
                stuff: Stuff { thickness: 0.004, ..Default::default() },
                velocity: DVec3::ZERO,
            }],
            &[],
            vec![Scenery { points: p, triangles: t, poses }],
            (0..61).map(|point| Pin { point, to: None, until: 1 << 30 }).collect(),
            settings,
            frame,
        )
        .unwrap()
    }
    #[test]
    fn a_ball_through_a_curtain_and_soft_solids_that_keep_their_volume() {
        let mut w = curtain(FRAME, usual());
        for f in 0..40 {
            w.advance().unwrap();
            assert_eq!(w.stats.crossed, 0, "frame {f}: {:?}", w.stats);
        }
        eprintln!("curtain {:?}", w.stats);
        // Three soft balls dropped on each other.
        let (mut w, f) = balls(FRAME, usual());
        let (n, full) = (f.points.len(), bulk(&f.points, &f.faces));
        let mut worst: f64 = 0.0;
        for k in 0..60 {
            w.advance().unwrap();
            assert_eq!(w.stats.crossed, 0, "frame {k}: {:?}", w.stats);
            for b in w.points().chunks(n) {
                worst = worst.max((bulk(b, &f.faces) / full - 1.0).abs());
            }
        }
        eprintln!("volume off by at most {:.2}%, {:?}", worst * 100.0, w.stats);
        assert!(worst < 0.05);
    }

    fn pierced(tear: f64) -> World {
        let (points, tris) = sheet(30, 30, DVec3::new(-0.5, 0.0, 2.0), DVec3::X, -DVec3::Z);
        let (p, t) = ball(0.12, 12);
        let poses = (0..40)
            .map(|f| Pose {
                p: DVec3::new(0.0, (-0.3 + 4.0 * f as f64 * FRAME).min(0.1), 1.5),
                q: stoked_core::DQuat::IDENTITY,
            })
            .collect();
        let pins =
            (0..31).flat_map(|i| [i, 30 * 31 + i]).map(|point| Pin { point, to: None, until: 1 << 30 }).collect();
        World::new(
            &[Part {
                points,
                shape: Shape::Sheet(tris),
                stuff: Stuff { tear, stretch: 800.0, ..Default::default() },
                velocity: DVec3::ZERO,
            }],
            &[],
            vec![Scenery { points: p, triangles: t, poses }],
            pins,
            usual(),
            FRAME,
        )
        .unwrap()
    }
    #[test]
    fn cloth_tears_where_it_is_pulled_too_far_and_not_before() {
        for (tear, torn) in [(2.0, false), (0.1, true)] {
            let mut w = pierced(tear);
            let weight: f64 = w.masses().iter().sum();
            for _ in 0..12 {
                w.advance().unwrap();
            }
            eprintln!("{tear}: {:?}", w.stats);
            assert_eq!(w.stats.torn > 0, torn);
            assert_eq!(w.stats.crossed, 0);
            assert!((w.masses().iter().sum::<f64>() - weight).abs() < 1e-9);
        }
    }

    /// A flag of 1.5 by 0.9 m held at two corners. Prints how it sags and beats.
    #[test]
    fn a_flag_beats_with_the_wind() {
        for speed in [4.0, 8.0] {
            let (nx, ny) = (50usize, 30usize);
            let (points, tris) = sheet(nx as _, ny as _, DVec3::new(0.0, 0.0, 0.9), DVec3::X * 1.5, -DVec3::Z * 0.9);
            let pins = [0, ny * (nx + 1)].map(|point| Pin { point: point as _, to: None, until: 1 << 30 }).to_vec();
            let stuff = Stuff {
                weight: 0.13,
                stretch: 4000.0,
                poisson: 0.2,
                bend: 6e-5,
                damp: 5e-4,
                damp_bend: 0.005,
                skin: 0.03,
                drag: 1.2,
                hem: 0.0,
                ..Default::default()
            };
            let mut w = World::new(
                &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }],
                &[],
                vec![],
                pins,
                Settings { wind: DVec3::X * speed, gust: 0.2, gust_size: 1.5, cling: 0.2, ..usual() },
                FRAME,
            )
            .unwrap();
            let mut tip = vec![];
            let mut fast: f64 = 0.0;
            for f in 0..240 {
                w.advance().unwrap();
                let p = w.points();
                fast = fast.max(w.speeds().iter().map(|v| v.length()).fold(0.0, f64::max));
                if f >= 72 {
                    tip.push((0..=ny).map(|j| p[j * (nx + 1) + nx]).sum::<DVec3>() / (ny + 1) as f64);
                }
            }
            let mean = tip.iter().sum::<DVec3>() / tip.len() as f64;
            let turns = tip.windows(2).filter(|t| t[0].y < mean.y && t[1].y >= mean.y).count();
            let swing = (tip.iter().map(|t| (t.y - mean.y).powi_(2)).sum::<f64>() / tip.len() as f64).sqrt();
            eprintln!(
                "{speed} m/s: sags {:.0} degrees, beats {:.2} a second (f L / U {:.2}), swings {:.2} m, fastest {fast:.1} m/s, {:?}",
                (0.45 - mean.z).atan2_(mean.x).to_degrees(),
                turns as f64 / (tip.len() as f64 * FRAME),
                turns as f64 / (tip.len() as f64 * FRAME) * 1.5 / speed,
                swing * 2f64.sqrt(),
                w.stats
            );
            // Measured flags: 0.40 to 0.55 (arXiv 2602.06237).
            let beat = turns as f64 / (tip.len() as f64 * FRAME) * 1.5 / speed;
            assert!((0.3..0.7).contains(&beat) && w.stats.crossed == 0, "{beat}");
        }
    }

    /// Sheets of 0.3 m on each other, and a rope beside them, on ground that is tilted: gravity pulls along it with
    /// `ratio` times what friction can hold.
    fn slope(ratio: f64, layers: usize, settings: Settings) -> World {
        let angle = (ratio * settings.friction).atan_();
        let gravity = 9.81 * DVec3::new(angle.sin_(), 0.0, -angle.cos_());
        let ground = still(
            vec![
                DVec3::new(-99.0, -99.0, 0.0),
                DVec3::new(99.0, -99.0, 0.0),
                DVec3::new(-99.0, 99.0, 0.0),
                DVec3::new(99.0, 99.0, 0.0),
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        );
        let stuff = Stuff {
            weight: 0.15,
            stretch: 2000.0,
            poisson: 0.2,
            bend: 1e-5,
            thickness: 0.0015,
            drag: 0.0,
            skin: 0.0,
            ..Default::default()
        };
        let mut parts: Vec<Part> = (0..layers)
            .map(|i| {
                let (points, tris) =
                    sheet(20, 20, DVec3::new(0.0, 0.0, 0.00075 + 0.0015 * i as f64), DVec3::X * 0.3, DVec3::Y * 0.3);
                Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }
            })
            .collect();
        // It lies along the pull, or it would roll: rope has no turn of its own.
        parts.push(Part {
            points: (0..=20).map(|i| DVec3::new(0.015 * i as f64, 0.5, 0.005)).collect(),
            shape: Shape::Line((0..20).map(|i| [i, i + 1]).collect()),
            stuff: Stuff { weight: 0.08, stretch: 4000.0, bend: 2e-3, thickness: 0.01, ..stuff },
            velocity: DVec3::ZERO,
        });
        World::new(&parts, &[], vec![ground], vec![], Settings { gravity, ..settings }, FRAME).unwrap()
    }
    #[test]
    fn friction_holds_what_it_can_and_lets_the_rest_slide() {
        let layers = 2;
        let settings = usual();
        assert!(settings.grips);
        // Where the middle of each of them is along the slope.
        let middles = |w: &World| {
            let p = w.points();
            p.chunks(441).map(|p| p.iter().map(|p| p.x).sum::<f64>() / p.len() as f64).collect::<Vec<_>>()
        };
        // What slides, slides as theory says, with and without. The ground is 200 m wide: numbers are coarse out there,
        // and must not tilt what it pushes with.
        let mut slides = vec![];
        let mut gains = vec![];
        let bare = {
            let mut w = slope(1.25, layers, Settings { grips: false, ..usual() });
            let mut x = vec![middles(&w)];
            for _ in 0..48 {
                w.advance().unwrap();
                x.push(middles(&w));
            }
            (0..x[0].len())
                .map(|k| {
                    gains.push((x[48][k] - 2.0 * x[36][k] + x[24][k]) * 4.0);
                    (x[48][k] - x[36][k]) * 2.0
                })
                .collect::<Vec<_>>()
        };
        for ratio in [0.5, 0.9, 1.25] {
            let mut w = slope(ratio, layers, settings);
            let mut x = vec![middles(&w)];
            for _ in 0..48 {
                w.advance().unwrap();
                x.push(middles(&w));
            }
            for (k, name) in ["sheet below", "sheet on it", "rope"].iter().enumerate() {
                let (speed, gained) = ((x[48][k] - x[36][k]) * 2.0, (x[48][k] - 2.0 * x[36][k] + x[24][k]) * 4.0);
                let angle = (ratio * settings.friction).atan_();
                let free = 9.81 * (angle.sin_() - settings.friction * angle.cos_());
                println!(
                    "pull {ratio} of what holds, {name}: {:.5} mm/s in the last half second, {:.4} mm in all; gains {gained:.4} m/s2, {free:.4} by theory",
                    speed * 1e3,
                    (x[48][k] - x[0][k]) * 1e3
                );
                if ratio < 1.0 {
                    assert!(speed.abs() < 1e-5 && (x[48][k] - x[0][k]).abs() < 1e-3);
                } else {
                    slides.push(speed);
                    gains.push(gained);
                }
            }
            assert_eq!(w.stats.crossed, 0);
        }
        println!("sliding at {slides:.3?} m/s, {bare:.3?} without grips");
        let free = 9.81 * {
            let a = (1.25 * settings.friction).atan_();
            a.sin_() - settings.friction * a.cos_()
        };
        println!("gains {gains:.4?} m/s2, {free:.4} by theory");
        for a in gains {
            assert!((a / free - 1.0).abs() < 0.015, "{a}");
        } // 1.0 % at most, measured on NVIDIA, without grips
        for (a, b) in slides.iter().zip(&bare) {
            assert!((a / b - 1.0).abs() < 0.02);
        }
    }
    /// The pull is remembered once for two soft parts. If they did not agree on it, they would set each other in
    /// motion.
    #[test]
    fn grips_push_both_sides_alike() {
        let part = |n: usize, z: f64, velocity: DVec3| {
            let (points, tris) = sheet(n, n, DVec3::new(0.0, 0.0, z), DVec3::X * 0.3, DVec3::new(0.02, 0.3, 0.0));
            Part {
                points,
                shape: Shape::Sheet(tris),
                stuff: Stuff { thickness: 0.003, drag: 0.0, skin: 0.0, ..Default::default() },
                velocity,
            }
        };
        let mut w = World::new(
            &[part(20, 0.0, DVec3::ZERO), part(17, 0.01, DVec3::new(0.3, 0.1, -1.0))],
            &[],
            vec![],
            vec![],
            Settings { gravity: DVec3::ZERO, air: 0.0, grips: true, ..usual() },
            FRAME,
        )
        .unwrap();
        let sum = |w: &World| w.speeds().iter().zip(w.masses()).map(|(v, m)| *v * m).sum::<DVec3>();
        let (before, old) = (sum(&w), w.speeds()[..441].iter().sum::<DVec3>());
        for _ in 0..24 {
            w.advance().unwrap();
        }
        let (after, dragged) = (sum(&w), w.speeds()[..441].iter().sum::<DVec3>() / 441.0);
        println!(
            "momentum {before:.6} before, {after:.6} after; the lower one is dragged along at {dragged:.3} m/s, {:?}",
            w.stats
        );
        assert!(
            old == DVec3::ZERO
                && dragged.x > 0.02
                && (after - before).length() < 1e-3 * before.length()
                && w.stats.crossed == 0
        );
    }
    /// Frames of it are done over in shorter steps, each time with the grips it began with.
    #[test]
    fn a_hard_drop_with_grips_repeats_exactly() {
        let drop = || hard_drop_in(FRAME, Settings { grips: true, ..usual() });
        let (mut a, mut b) = (drop(), drop());
        for f in 0..30 {
            a.advance().unwrap();
            b.advance().unwrap();
            assert!(a.stats.crossed == 0 && a.points() == b.points(), "frame {f}: {:?}", a.stats);
        }
    }
    /// A strip, or a rope, held bent to `radius` over `turn` radians for a few frames and let go; what is left of the
    /// turn. `askew`: the fold runs that far from square across it.
    fn let_go(rope: bool, long: f64, edge: f64, radius: f64, turn: f64, askew: f64, stuff: Stuff) -> f64 {
        let n = (long / edge).round() as usize;
        let wide = if rope { 0 } else { 6 };
        let (points, shape) = if rope {
            (
                (0..=n).map(|i| DVec3::Y * long * i as f64 / n as f64).collect::<Vec<_>>(),
                Shape::Line((0..n as u32).map(|i| [i, i + 1]).collect()),
            )
        } else {
            let (p, t) = sheet(wide, n, DVec3::ZERO, DVec3::X * edge * wide as f64, DVec3::Y * long);
            (p, Shape::Sheet(t))
        };
        let pins = (0..points.len() as u32).map(|point| Pin { point, to: None, until: 3 }).collect();
        let mut w = World::new(
            &[Part {
                points: points.clone(),
                shape,
                stuff: Stuff { thickness: edge / 10.0, drag: 0.0, skin: 0.0, ..stuff },
                velocity: DVec3::ZERO,
            }],
            &[],
            vec![],
            pins,
            Settings { gravity: DVec3::ZERO, air: 0.0, ..usual() },
            FRAME,
        )
        .unwrap();
        let (across, along) =
            (DVec3::new(askew.cos_(), askew.sin_(), 0.0), DVec3::new(-askew.sin_(), askew.cos_(), 0.0));
        let middle = DVec3::new(edge * wide as f64 / 2.0, long / 2.0, 0.0);
        for (i, p) in points.iter().enumerate() {
            let (d, s) = (*p - middle, radius * turn / 2.0);
            let (a, u) = (d.dot(across), d.dot(along));
            let t = u.clamp(-s, s) / radius;
            let q = middle
                + across * a
                + along * (radius * t.sin_() + (u - radius * t) * t.cos_())
                + DVec3::Z * (radius * (1.0 - t.cos_()) + (u - radius * t) * t.sin_());
            let k = w.slot(i);
            let x = &mut view::<[f32; 4]>(&w.b["x"])[k];
            *x = v4(q, x[3] as f64);
        }
        // Until the fold is at rest; as a whole it may drift, with nothing around it to stop that.
        let angle = |w: &World| {
            let p = w.points();
            let row = |j: usize| (0..=wide).map(|i| p[j * (wide + 1) + i]).sum::<DVec3>() / (wide + 1) as f64;
            (row(1) - row(0)).angle_between(row(n) - row(n - 1))
        };
        let mut turns: Vec<f64> = vec![];
        while turns.len() < 48 || turns[turns.len() - 12..].iter().any(|a| (a - turns[turns.len() - 1]).abs() > 0.002) {
            w.advance().unwrap();
            turns.push(angle(&w));
            assert!(turns.len() < 240, "it still moves: {:.3?}", &turns[228..]);
        }
        turns[turns.len() - 1]
    }
    /// Bent to a radius R over an angle, cloth that sets at S keeps 1 - R / S of the angle, and all of it springs back
    /// if R is above S.
    #[test]
    fn folds_sharper_than_it_can_take_stay() {
        let (s, right) = (0.01, std::f64::consts::FRAC_PI_2);
        let stuff = Stuff { weight: 0.07, stretch: 2e4, bend: 1e-4, damp_bend: 0.02, sets: s, ..Default::default() };
        let fold = |radius: f64, turn: f64, edge: f64, askew: f64, stuff: Stuff| {
            let left = let_go(false, 0.024, edge, radius, turn, askew, stuff).to_degrees();
            println!(
                "folded to {:.0} mm over {:.0} degrees, {askew} askew, edges of {:.1} mm: {left:.1} left, {:.1} by the formula",
                radius * 1e3,
                turn.to_degrees(),
                edge * 1e3,
                (turn * (1.0 - radius / s).max(0.0)).to_degrees()
            );
            left
        };
        let (sharp, coarse) = (fold(0.002, right, 0.0005, 0.0, stuff), fold(0.002, right, 0.001, 0.0, stuff));
        assert!((sharp / 72.0 - 1.0).abs() < 0.1 && (coarse / sharp - 1.0).abs() < 0.1);
        assert!((fold(0.005, right, 0.0005, 0.0, stuff) / 45.0 - 1.0).abs() < 0.1);
        // Whichever way the triangles lie.
        assert!((fold(0.005, right, 0.0005, 0.6, stuff) / 45.0 - 1.0).abs() < 0.1);
        assert!(fold(0.05, 0.4, 0.0005, 0.0, stuff).abs() < 2.0);
        // Slow to set: let go after an eighth of a second it keeps little; and cloth that does not set keeps nothing.
        let slow = fold(0.002, right, 0.001, 0.0, Stuff { sets_in: 1.0, ..stuff });
        assert!(slow > 1.0 && slow < 0.3 * coarse);
        assert!(fold(0.002, right, 0.001, 0.0, Stuff { sets: 0.0, ..stuff }).abs() < 2.0);
    }
    #[test]
    fn bent_cable_stays_bent() {
        let (s, right) = (0.1, std::f64::consts::FRAC_PI_2);
        let stuff = Stuff { weight: 0.4, stretch: 1e5, bend: 0.05, damp_bend: 0.01, sets: s, ..Default::default() };
        let bend = |radius: f64, turn: f64, edge: f64| {
            let left = let_go(true, 0.24, edge, radius, turn, 0.0, stuff).to_degrees();
            println!(
                "cable bent to {:.0} mm over {:.0} degrees, pieces of {:.1} mm: {left:.1} left, {:.1} by the formula",
                radius * 1e3,
                turn.to_degrees(),
                edge * 1e3,
                (turn * (1.0 - radius / s).max(0.0)).to_degrees()
            );
            left
        };
        for (radius, want) in [(0.02, 72.0), (0.05, 45.0)] {
            let (fine, coarse) = (bend(radius, right, 0.005), bend(radius, right, 0.01));
            assert!((fine / want - 1.0f64).abs() < 0.1 && (coarse / fine - 1.0).abs() < 0.12);
        }
        assert!(bend(0.5, 0.4, 0.01).abs() < 2.0);
    }
    /// Cloth held at two corners that falls from level. `patch`: a strip of it is that much harder to stretch.
    fn swing(stretch: f64, patch: f64, s: Settings) -> World {
        let (points, tris) = sheet(30, 30, DVec3::ZERO, DVec3::X, DVec3::Y);
        let pins = vec![Pin { point: 0, to: None, until: 1 << 30 }, Pin { point: 30, to: None, until: 1 << 30 }];
        let mut w = World::new(
            &[Part {
                points,
                shape: Shape::Sheet(tris),
                stuff: Stuff { stretch, drag: 0.0, skin: 0.0, ..Default::default() },
                velocity: DVec3::ZERO,
            }],
            &[],
            vec![],
            pins,
            s,
            FRAME,
        )
        .unwrap();
        if patch != 1.0 {
            let hard = w.shapes.matter[0];
            w.shapes.matter.push(Matter { mu: hard.mu * patch as f32, lam: hard.lam * patch as f32, ..hard });
            for (t, q) in w.shapes.tris.iter().zip(&mut w.shapes.skins) {
                let y = t.iter().map(|i| w.shapes.home[*i as usize].y).sum::<f64>() / 3.0;
                if (0.3..0.5).contains(&y) {
                    q.matter = 1;
                }
            }
            let (x, v) = (view::<[f32; 4]>(&w.b["x"]).to_vec(), view::<[f32; 4]>(&w.b["vel"]).to_vec());
            w.lay_out(&x, &v).unwrap();
        }
        w
    }
    /// Spoiled three ways: the report must say what would help, and where most was left.
    #[test]
    fn the_report_says_what_would_help_and_where() {
        let go = |s: Settings, frames: usize, make: &dyn Fn(Settings) -> World| {
            let mut w = make(s);
            for _ in 0..frames {
                w.advance().unwrap();
            }
            w
        };
        let off = |a: &World, b: &World| {
            let (p, q) = (a.points(), b.points());
            (p.iter().zip(&q).map(|(a, b)| a.distance_squared(*b)).sum::<f64>() / p.len() as f64).sqrt()
        };
        let told = |name: &str, w: &World, s: Settings| {
            let t = w.told().unwrap();
            let m = t.more(s.steps, s.rounds);
            println!(
                "{name}: frame {} of {} steps, shares {:.4?}, {m:?}, at {:.2} by {:?}",
                t.frame,
                t.steps,
                t.shares(),
                t.at,
                t.touches
            );
            (t, m)
        };
        // Nothing wrong.
        let (s, soft, stiff) = (usual(), |s| swing(2000.0, 1.0, s), |s| swing(1e5, 1.0, s));
        assert_eq!(told("as usual", &go(s, 8, &soft), s).1, More::Enough);
        // Stiff cloth, and too few rounds for it: those it asks for bring it to where many more would.
        let s = Settings { rounds: 6, ..usual() };
        let w = go(s, 8, &stiff);
        let (t, more) = told("few rounds", &w, s);
        let More::Rounds(rounds) = more else { panic!("{more:?}") };
        assert!(rounds <= 40 && t.course.len() > 6 && t.by_round().last().unwrap() == &t.shares()[0]);
        let best = go(Settings { rounds: 100, ..s }, 8, &stiff);
        let (bad, good) = (off(&w, &best), off(&go(Settings { rounds, ..s }, 8, &stiff), &best));
        println!("   {:.2} mm off, {:.2} with {rounds} rounds", bad * 1e3, good * 1e3);
        assert!(good < 0.25 * bad);
        // A landing in steps too long for it: more rounds change nothing, the steps it asks for do.
        let s = usual();
        let w = go(s, 5, &|s| hard_drop_in(FRAME, s));
        let (_, more) = told("long steps", &w, s);
        let More::Steps(steps) = more else { panic!("{more:?}") };
        let drop = |s| go(s, 5, &|s| hard_drop_in(FRAME, s));
        let best = drop(Settings { steps: 64, ..s });
        let (bad, rounds, good) = (
            off(&w, &best),
            off(&drop(Settings { rounds: 100, ..s }), &best),
            off(&drop(Settings { steps: steps.min(64), ..s }), &best),
        );
        println!(
            "   {:.2} mm off, {:.2} with 100 rounds, {:.2} with {steps} steps",
            bad * 1e3,
            rounds * 1e3,
            good * 1e3
        );
        assert!(good < 0.5 * bad && good < 0.5 * rounds);
        // One strip a hundred times as stiff: most is left on it, or within an edge of it.
        let s = Settings { rounds: 6, ..usual() };
        let w = go(s, 8, &|s| swing(1000.0, 100.0, s));
        let (t, more) = told("stiff strip", &w, s);
        let y = w.shapes.home[w.slot(t.point.unwrap() as usize)].y;
        println!("   that point is {y:.3} from the held edge; the strip lies from 0.3 to 0.5");
        assert!(more != More::Enough && y > 0.3 - 0.034 && y < 0.5 + 0.034);
    }
    #[test]
    #[ignore]
    fn bench() {
        let max_n: usize = std::env::var("STOKED_BENCH_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
        for n in [100, 200, 320, 500].into_iter().filter(|&n| n <= max_n) {
            let (points, tris) = sheet(n, n, DVec3::new(-1.0, -1.0, 1.05), DVec3::X * 2.0, DVec3::Y * 2.0);
            let (p, t) = ball(0.5, 24);
            let ground = still(
                vec![
                    DVec3::new(-9.0, -9.0, 0.0),
                    DVec3::new(9.0, -9.0, 0.0),
                    DVec3::new(-9.0, 9.0, 0.0),
                    DVec3::new(9.0, 9.0, 0.0),
                ],
                vec![[0, 1, 2], [1, 3, 2]],
            );
            let stuff = Stuff { thickness: 0.4 / n as f64, ..Default::default() };
            let mut w = World::new(
                &[Part { points, shape: Shape::Sheet(tris), stuff, velocity: DVec3::ZERO }],
                &[],
                vec![ground, still(p.iter().map(|p| *p + DVec3::Z * 0.5).collect(), t)],
                vec![],
                usual(),
                FRAME,
            )
            .unwrap();
            if std::env::var_os("STOKED_PROFILE").is_some() {
                w.profile = Some(Default::default());
            }
            let start = std::time::Instant::now();
            for _ in 0..48 {
                w.advance().unwrap();
            }
            println!(
                "{:8} points: {:7.2} ms a frame, {:7.2} on the GPU, {:?}",
                w.len(),
                start.elapsed().as_secs_f64() / 48.0 * 1e3,
                w.seconds / 48.0 * 1e3,
                w.stats
            );
            if let Some(p) = w.profile.take() {
                for (k, (s, c)) in p {
                    println!("    {k:<12}{:8.2} ms a frame, {} runs", s / 48.0 * 1e3, c / 48);
                }
            }
        }
    }
}
