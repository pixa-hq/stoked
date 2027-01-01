//! Rigid convex pieces on the GPU: they fall, collide, rub, and hold together until their bonds break.
//! See `rigid.metal` for the method.
use crate::{
    layers::{self, Layers, Tie},
    program::Pipeline,
    solid::{Mass, Seam, Solid, overlaps},
    strain,
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use rayon::prelude::*;
use std::{collections::HashMap, ptr::NonNull};
use stoked_core::math::Same;
#[path = "blows.rs"]
mod blows;
pub use blows::{Ground, Impact, Ledger, spares, split};
use stoked_core::{DMat3, DQuat, DVec3, Diagnostic, rng::uniform, scene::Pose};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

/// One rigid body. A density of zero makes it immovable by others; it then keeps its own velocity.
#[derive(Clone, Debug)]
pub struct Body {
    pub solid: Solid,
    pub density: f64,
    pub velocity: DVec3,
    pub spin: DVec3,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub gravity: DVec3,
    pub friction: f64,
    /// Steps per frame, and rounds of solving in each.
    pub steps: usize,
    pub rounds: usize,
    /// Pull and shear a bond survives, Pa; each varies by up to `spread` either way.
    pub strength: f64,
    pub shear: f64,
    pub spread: f64,
    /// Pressure a bond survives, Pa, bending included. Infinite, the default: glue is never crushed, and columns carry
    /// any load.
    pub press: f64,
    /// Overload times seconds a bond survives: 0 is glass, 0.02 concrete, more is reinforced.
    pub toughness: f64,
    /// Pressure at which a piece crushes, Pa: no contact pushes harder, so a blow does not shake a whole building
    /// apart.
    pub crush: f64,
    /// Meters a steel bar stretches before it tears.
    pub stretch: f64,
    /// Energy of impacts, J/kg, that turns a one-meter piece into rubble; smaller pieces take more. 0: pieces never
    /// grind.
    pub hard: f64,
    /// How many of the last bodies given are chunks held back to become that rubble.
    pub spares: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            gravity: DVec3::new(0.0, 0.0, -9.81),
            friction: 0.6,
            steps: 4,
            rounds: 6,
            strength: 2.5e6,
            shear: 5e6,
            press: f64::INFINITY,
            spread: 0.2,
            toughness: 0.02,
            crush: 3e7,
            stretch: 0.12,
            hard: 0.0,
            spares: 0,
        }
    }
}

/// A bond that just broke; `bond` counts in the order the seams were given.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Break {
    pub bond: u32,
    pub p: [f32; 3],
    pub v: [f32; 3],
    pub area: f32,
}

/// What the last frame did. `lost` pairs or `clashes` above zero mean results got worse.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Stats {
    pub pairs: u32,
    pub lost: u32,
    pub clashes: u32,
    pub broke: u32,
    pub touching: u32,
    pub colors: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Step {
    bodies: u32,
    bigs: u32,
    bonds: u32,
    table: u32,
    pairs: u32,
    colors: u32,
    dt: f32,
    cell: f32,
    alpha: f32,
    gamma: f32,
    beta: f32,
    stiffest: f32,
    keep: f32,
    friction: f32,
    gravity: [f32; 3],
    breaking: u32,
    step: u32,
    tough: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    point: u32,
    face: u32,
    edge: u32,
    corner: u32,
    counts: u32,
    radius: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Glue {
    a: u32,
    b: u32,
    area: f32,
    stiff: f32,
    la: [f32; 3],
    strength: f32,
    lb: [f32; 3],
    shear: f32,
    n: [f32; 3],
    press: f32,
}

/// The solver as text: saved results are good only for the solver that made them.
pub const SOURCE: &str = concat!(
    include_str!("rigid.rs"),
    include_str!("rigid.metal"),
    include_str!("glue_whole.metal"),
    include_str!("layers.rs"),
    include_str!("blows.rs"),
    include_str!("steel.metal"),
    include_str!("push.metal")
);

/// When a bond breaks under more than this many times what it can carry, the step is taken again without it, up to
/// `AGAIN` times.
const OVERDONE: f32 = 16.0;
const AGAIN: usize = 12;
/// Only where a blow landed, though: the cluster took this much energy in the step for each kilogram of the pieces that
/// came loose, J/kg. What gives way under its own weight may as well do so a step later. At 50 a heavy block no longer
/// gets through a weak wall as it should.
const KNOCK: f64 = 25.0;
const SLOTS: usize = 48;
const COLORS: usize = 32;
/// Most rounds of the stress solve per step; it goes on from where the last step ended.
static EASE: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| std::env::var("EASE").ok().and_then(|x| x.parse().ok()).unwrap_or(128));
/// The solve ends early once the energy of the error is about this part of what a weak bond holds when it breaks, or
/// the second part of all energy in the glue, which is as far as the numbers go.
static ENOUGH: std::sync::LazyLock<f32> =
    std::sync::LazyLock::new(|| std::env::var("ENOUGH").ok().and_then(|x| x.parse().ok()).unwrap_or(1e-3));
const LEAST: f32 = 1e-9;
/// Rounds more for a stress solve that ran out of them, as under a blow: 1e5 times the usual load takes some hundreds.
/// Half of them on the way it went, half from what is then truly left. And as many again with each piece alone in place
/// of the sweep, if it broke down or that was not enough.
const MENDING: usize = 2048;
/// After this many rounds the CPU looks whether that is so: passes with nothing to do still take time. The answer is
/// the same.
const LOOK: usize = 16;
/// On NVIDIA cards the whole stress solve is one launch of a group for each processor of the card, which meet after
/// every pass: the same numbers in the same order as with a launch for each pass, and nothing waits in between.
/// `STRESS_EACH=1` takes a launch for each pass, as Metal always does.
#[cfg(target_os = "linux")]
const WHOLE: &str = include_str!("glue_whole.metal");
#[cfg(not(target_os = "linux"))]
const WHOLE: &str = "";
/// Threads of such a group.
const CREW: usize = 64;
/// `STRESS_CHECK=100-120` compares the stresses in those steps to an exact answer, which takes long. See `World::check`
/// for when to believe it.
static CHECK: std::sync::LazyLock<std::ops::Range<u32>> = std::sync::LazyLock::new(|| {
    std::env::var("STRESS_CHECK")
        .ok()
        .and_then(|x| {
            let (a, b) = x.split_once('-')?;
            Some(a.parse().ok()?..b.parse::<u32>().ok()? + 1)
        })
        .unwrap_or(0..0)
});
/// Groups that move as one before a round, as powers of two of clusters in a row: see `lean`.
const GROUPS: [usize; 6] = [12, 10, 8, 6, 4, 2];
const NAMES: [&str; 66] = [
    "push_sum",
    "push_on",
    "push_off",
    "push_load",
    "count_bites",
    "hand_bites",
    "lean",
    "shove_shift_wide",
    "shove_shift_small",
    "owe",
    "owe_some",
    "owe_all",
    "spend_some",
    "spend_all",
    "zero",
    "scan_up",
    "scan_down",
    "bound",
    "settle",
    "find",
    "pack",
    "touch",
    "link",
    "order",
    "paint",
    "tally",
    "plan",
    "sort_out",
    "begin",
    "solve",
    "press_on",
    "finish",
    "follow",
    "load",
    "weigh",
    "peak",
    "net",
    "share",
    "recall",
    "spring",
    "halve",
    "calm",
    "calm_up",
    "hand_up",
    "leave",
    "add_up",
    "part_sum",
    "part_rz",
    "part_pq",
    "part_tot",
    "settle_all",
    "start_all",
    "part_ease",
    "part_aim",
    "keep_rz",
    "keep_pq",
    "ease",
    "alone",
    "anew",
    "aim_on",
    "test",
    "tear",
    "tie",
    "tie_link",
    "tie_load",
    "knock",
];

/// How the stress solve ended, step by step: solved; at its limit of rounds; broken down, its numbers being below
/// nothing where they cannot be; or not a number, which stops the run. `first`: step, round and end of the first that
/// was not solved. `worst`: largest error left at its limit or on breaking down, times what is good enough. `turned`:
/// solves that met a direction that cost nothing or less, and went on in a new one. `mended`: solves that did not end
/// well in the usual rounds and got more; `alone`: those of them that went on with each piece alone in place of the
/// sweep. They count by how they ended then.
#[derive(Default, Clone, Copy, Debug)]
pub struct Stress {
    pub steps: usize,
    pub most_rounds: usize,
    pub solved: usize,
    pub at_limit: usize,
    pub broken_down: usize,
    pub not_a_number: usize,
    pub turned: usize,
    pub mended: usize,
    pub alone: usize,
    pub first: Option<(u32, u32, &'static str)>,
    pub worst: f64,
}

pub struct World {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Pipeline>,
    b: HashMap<&'static str, Buffer>,
    step: Step,
    settings: Settings,
    frame_seconds: f64,
    /// Given number of each body in GPU order, and the reverse.
    given: Vec<u32>,
    slot: Vec<u32>,
    masses: Vec<Mass>,
    reach: f64,
    /// Pieces of each cluster that has more than one, by its name; and what each piece is glued to.
    members: HashMap<u32, Vec<u32>>,
    held: Vec<Vec<[u32; 2]>>,
    cuts: Vec<u32>,
    /// The pieces in groups, and the bonds that broke since they were formed.
    layers: Layers,
    gone: Vec<u32>,
    /// Energy in a bond about to break, for one of the weaker ones.
    weak: f32,
    /// Rounds of every stress solve so far.
    pub solves: Vec<u32>,
    /// Most rounds of the stress solve; how it did so far; the bond nearest to breaking after the last good step; and
    /// where it failed.
    ease: usize,
    mending: usize,
    stress: Stress,
    nearest: usize,
    failed_at: Option<usize>,
    /// Joints with steel in them.
    ties: usize,
    mill: blows::Mill,
    painted: bool,
    pub stats: Stats,
    pub seconds: f64,
    /// Per frame: the push the rounds left unanswered, and all push, both in N s.
    owed: Vec<[f32; 2]>,
    ledger: Vec<Ledger>,
    /// Groups that do the stress solve in one launch, 0 for a launch for each pass; and, for a test, the one of them
    /// that never comes.
    whole: usize,
    absent: usize,
    /// Cached energy and peak speed from the end of the last frame (invalidated on external edits).
    last_energy: Option<[f64; 3]>,
    last_speed: Option<f32>,
    /// When set, every pass runs alone and its GPU seconds are added up here.
    pub profile: Option<HashMap<&'static str, (f64, u32)>>,
}

/// How many threads a pass gets.
enum Size<'a> {
    N(usize),
    Listed(&'a Buffer, usize),
    Groups(usize, usize),
}
#[derive(Clone, Copy)]
enum Launch {
    N(usize),
    Groups(usize, usize),
    Listed(&'static str, usize),
}

// SAFETY: Metal objects may be used from any thread, and a `World` is only ever used by one at a time.
unsafe impl Send for World {}

fn v3(v: DVec3) -> [f32; 3] {
    v.as_vec3().to_array()
}
fn v4(v: DVec3, w: f64) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}
fn q4(q: DQuat) -> [f32; 4] {
    q.as_quat().to_array()
}

/// Mass and tensor about the center, along world axes, of one body.
fn tensor(m: &Mass, density: f64) -> (f64, DMat3) {
    let r = DMat3::from_quat(m.q);
    (m.volume * density, r * DMat3::from_diagonal(m.moment * density) * r.transpose())
}
fn packed(mass: f64, t: DMat3) -> [[f32; 4]; 2] {
    [v4(DVec3::new(t.x_axis.x, t.y_axis.y, t.z_axis.z), mass), v4(DVec3::new(t.y_axis.x, t.z_axis.x, t.z_axis.y), 0.0)]
}

/// Points, faces, corners and edges of one solid in body axes.
struct Hull {
    points: Vec<[f32; 3]>,
    faces: Vec<[f32; 4]>,
    spans: Vec<u32>,
    corners: Vec<u8>,
    edges: Vec<[u8; 4]>,
    radius: f64,
}
fn hull(s: &Solid, m: &Mass) -> Option<Hull> {
    let local = |p: DVec3| m.q.conjugate() * (p - m.center);
    let radius = s.points().map(|p| p.distance(m.center)).fold(0.0, f64::max);
    let mut points: Vec<DVec3> = vec![];
    let mut loops: Vec<(DVec3, Vec<u8>)> = vec![];
    for side in &s.sides {
        let mut ring: Vec<u8> = vec![];
        for p in side.points.iter().map(|p| local(*p)) {
            // Slivers from cutting: corners this close are one corner.
            let i = points.iter().position(|q| q.distance(p) < 1e-4 * radius).unwrap_or_else(|| {
                points.push(p);
                points.len() - 1
            });
            let i = u8::try_from(i).ok()?;
            if !ring.contains(&i) {
                ring.push(i);
            }
        }
        if ring.len() >= 3 {
            loops.push((m.q.conjugate() * side.normal, ring));
        }
    }
    let (mut faces, mut spans, mut corners, mut edges) = (vec![], vec![], vec![], vec![]);
    let mut open: HashMap<(u8, u8), u8> = HashMap::new();
    for (f, (n, ring)) in loops.iter().enumerate() {
        faces.push(v4(*n, ring.iter().map(|i| n.dot(points[*i as usize])).fold(f64::NEG_INFINITY, f64::max)));
        spans.push((ring.len() as u32) << 16 | corners.len() as u32);
        corners.extend(ring);
        for (k, &a) in ring.iter().enumerate() {
            let b = ring[(k + 1) % ring.len()];
            // The neighbor runs along the same edge the other way.
            if let Some(g) = open.remove(&(b, a)) {
                edges.push([b, a, g, f as u8]);
            } else {
                open.insert((a, b), f as u8);
            }
        }
    }
    (points.len() < 256 && faces.len() < 256 && faces.len() >= 4).then(|| Hull {
        points: points.into_iter().map(v3).collect(),
        faces,
        spans,
        corners,
        edges,
        radius,
    })
}

fn spread_bits(x: u32) -> u64 {
    (0..16).map(|i| ((x >> i & 1) as u64) << (3 * i)).sum()
}

impl World {
    /// `seams` glue bodies together where they start.
    pub fn new(bodies: &[Body], seams: &[Seam], settings: Settings, frame_seconds: f64) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(bodies, seams, settings, frame_seconds))
    }

    fn build(bodies: &[Body], seams: &[Seam], settings: Settings, frame_seconds: f64) -> Result<Self, Diagnostic> {
        let n = bodies.len();
        if n == 0 {
            return Err(Diagnostic::error("NO_PIECES", "rigid", "there is nothing to move"));
        }
        let masses: Vec<Mass> = bodies.par_iter().map(|b| b.solid.mass()).collect();
        let hulls = bodies
            .par_iter()
            .zip(&masses)
            .enumerate()
            .map(|(i, (b, m))| {
                hull(&b.solid, m).filter(|_| m.volume > 0.0).ok_or_else(|| {
                    Diagnostic::error(
                        "BAD_PIECE",
                        format!("piece {i}"),
                        "a piece needs volume, and at most 255 corners and sides",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Bodies far wider than most are tested against everything; the rest go in a grid. Neighbors in space are
        // neighbors in memory.
        let mut sizes: Vec<f64> = hulls.iter().take((n - settings.spares.min(n)).max(1)).map(|h| h.radius).collect();
        sizes.sort_by(f64::total_cmp);
        let limit = 4.0 * sizes[(sizes.len() - 1) * 3 / 4].min(sizes[sizes.len() / 2] * 2.0);
        let (lo, hi) =
            masses.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), m| (a.min(m.center), b.max(m.center)));
        let grain = (hi - lo).max_element().max(1e-9) / 65535.0;
        let key = |i: &u32| {
            let i = *i as usize;
            let c = (masses[i].center - lo) / grain;
            (
                hulls[i].radius <= limit,
                spread_bits(c.x as u32) | spread_bits(c.y as u32) << 1 | spread_bits(c.z as u32) << 2,
                i,
            )
        };
        let mut given: Vec<u32> = (0..n as u32).collect();
        given.sort_by_key(key);
        let bigs = hulls.iter().filter(|h| h.radius > limit).count();
        let reach = hulls.iter().map(|h| h.radius).filter(|r| *r <= limit).fold(0.0, f64::max);
        let mut slot = vec![0u32; n];
        for (s, g) in given.iter().enumerate() {
            slot[*g as usize] = s as u32;
        }

        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    &[include_str!("rigid.metal"), WHOLE, include_str!("steel.metal"), include_str!("push.metal")]
                        .concat(),
                ),
                None,
            )
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let mut kernels = HashMap::new();
        for name in NAMES.into_iter().chain((!WHOLE.is_empty()).then_some("glue_whole")) {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            kernels.insert(
                name,
                device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| fail(name, e.localizedDescription()))?,
            );
        }
        let blank = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes.max(64), MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let private = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes.max(64), MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let dt = frame_seconds / settings.steps as f64;
        let table = (2 * n).next_power_of_two().max(1024);
        let pairs = 20 * n + 1024;
        let ties = blows::ties(seams, bodies, &settings);
        let groups = pairs + ties.len();
        let mut b: HashMap<&'static str, Buffer> = HashMap::new();
        for (name, bytes, gpu_only) in [
            ("body", n * 32, false),
            ("mass", n * 32, false),
            ("seat", n * 32, false),
            ("load", n * 24, false),
            ("net", n * 48, true),
            ("most", n * 4, true),
            ("u", n * 32, false),
            ("low", n * 32, false),
            ("p", n * 32, true),
            ("q", n * 32, true),
            ("dots", n * 8, true),
            ("some", (n / 256 + 2) * 8, true),
            ("owed", n * 16, true),
            ("book", 8, false),
            ("spent", n * 32, true),
            ("leans", (n + groups / 16 + 1) * 36, true),
            ("whose", (n + groups / 16 + 1) * 8, true),
            ("bites", (n + 1) * 4, true),
            ("bite_args", 16, true),
            ("spent_some", (n / 256 + 2) * 32, true),
            ("ledger", 32, false),
            ("k", 64, false),
            ("gate", 64, false),
            ("all", 240, false),
            ("now", 240, false),
            ("near", seams.len() * 4, false),
            ("harm", seams.len() * 4, false),
            ("motion", n * 32, false),
            ("before", n * 32, false),
            ("move", n * 32, true),
            ("aim", n * 32, true),
            ("box", n * 32, true),
            ("sorted", n * 32, true),
            ("cell", n * 4, true),
            ("cells", (table + 1) * 4, true),
            ("cell_used", (table + 1) * 4, true),
            ("slots", n * SLOTS * 4, true),
            ("start", (n + 1) * 4, true),
            ("old_start", (n + 1) * 4, true),
            ("pairs", pairs * 8, true),
            ("args", 16, true),
            ("heads", groups * 36, true),
            ("old_heads", groups * 36, true),
            ("touches", groups * 192, true),
            ("old_touches", groups * 192, true),
            ("toll", n * 16, false),
            ("last", n * 32, true),
            ("felt", pairs * 48, true),
            ("degree", (n + 1) * 4, true),
            ("used", (n + 1) * 4, true),
            ("links", groups * 16, true),
            ("color", n, true),
            ("color2", n, true),
            ("counts", COLORS * 4, true),
            ("plans", COLORS * 16, true),
            ("color_used", COLORS * 4, true),
            ("groups", COLORS * 12, true),
            ("list", n * 4, true),
            ("sums1", ((n.max(table) + 1) / 256 + 2) * 4, true),
            ("sums2", ((n.max(table) + 1) / 65536 + 2) * 4, true),
            ("stats", size_of::<Stats>(), false),
            ("broke", (seams.len() + 1) * 32, false),
        ] {
            b.insert(name, if gpu_only { private(bytes)? } else { blank(bytes)? });
        }
        let mut put = |name: &'static str, bytes: &[u8]| -> Result<(), Diagnostic> {
            let x = blank(bytes.len())?;
            Self::view::<u8>(&x)[..bytes.len()].copy_from_slice(bytes);
            b.insert(name, x);
            Ok(())
        };
        fn raw<T: Copy>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
        }

        let (mut points, mut faces, mut edges): (Vec<[f32; 3]>, Vec<[f32; 4]>, Vec<[u8; 4]>) = Default::default();
        let (mut spans, mut corners, mut shapes): (Vec<u32>, Vec<u8>, Vec<Shape>) = Default::default();
        let (mut poses, mut own, mut motion) = (vec![], vec![], vec![]);
        for g in given.iter().map(|g| *g as usize) {
            let (h, m, body) = (&hulls[g], &masses[g], &bodies[g]);
            shapes.push(Shape {
                point: points.len() as u32,
                face: faces.len() as u32,
                edge: edges.len() as u32,
                corner: corners.len() as u32,
                counts: (h.points.len() | h.faces.len() << 8 | h.edges.len() << 16) as u32,
                radius: h.radius as f32,
            });
            points.extend(&h.points);
            faces.extend(&h.faces);
            spans.extend(&h.spans);
            corners.extend(&h.corners);
            edges.extend(&h.edges);
            if g >= n - settings.spares.min(n) {
                let [a, b, c, d] = blows::ROOM;
                points.resize(points.len() + a, [0.0; 3]);
                faces.resize(faces.len() + b, [0.0; 4]);
                spans.resize(spans.len() + b, 0);
                corners.resize(corners.len() + c, 0);
                edges.resize(edges.len() + d, [0; 4]);
            }
            poses.push([v4(m.center, 0.0), q4(m.q)]);
            let (w, t) = tensor(m, body.density);
            own.push(packed(w, t));
            motion.push([v4(body.velocity, 0.0), v4(body.spin, 0.0)]);
        }
        put("ties", raw(&ties))?;
        put("bars", raw(&vec![blows::Bars::default(); ties.len()]))?;
        put("points", raw(&points))?;
        put("faces", raw(&faces))?;
        put("spans", raw(&spans))?;
        put("corners", raw(&corners))?;
        put("edges", raw(&edges))?;
        put("shapes", raw(&shapes))?;
        put("pose", raw(&poses))?;
        put("own", raw(&own))?;
        put("speed", raw(&motion))?;
        put(
            "bears",
            raw(&given
                .iter()
                .map(|g| {
                    if bodies[*g as usize].density > 0.0 {
                        (settings.crush * masses[*g as usize].volume.powf_(2.0 / 3.0)) as f32
                    } else {
                        f32::INFINITY
                    }
                })
                .collect::<Vec<_>>()),
        )?;
        put("owner", raw(&(0..n as u32).collect::<Vec<_>>()))?;

        let mut fits = vec![vec![]; n];
        for (s, deep) in overlaps(&bodies.iter().map(|b| &b.solid).collect::<Vec<_>>()) {
            let (a, b) = (slot[s.a as usize], slot[s.b as usize]);
            fits[a.min(b) as usize].push((a.max(b), deep as f32));
        }
        let mut fit_start = vec![0u32];
        for f in &fits {
            fit_start.push(fit_start.last().unwrap() + f.len() as u32);
        }
        put("fit_start", raw(&fit_start))?;
        put("fits", raw(&fits.concat()))?;
        let (mut glue, mut held) = (vec![], vec![vec![]; n]);
        for (i, s) in seams.iter().enumerate() {
            let (ga, gb) = (s.a as usize, s.b as usize);
            let (ma, mb) = (&masses[ga], &masses[gb]);
            let vary = |k: &str| 1.0 + settings.spread * (2.0 * uniform(i as u64, k) - 1.0);
            glue.push(Glue {
                a: slot[ga],
                b: slot[gb],
                area: s.area as f32, /* No shorter than a tenth of its width: where a center lies in the plane of the
                                      * joint, no number could hold the force. */
                stiff: (s.area
                    / (s.center - ma.center)
                        .dot(s.normal)
                        .abs()
                        .max((mb.center - ma.center).dot(s.normal).abs())
                        .max(0.1 * s.area.sqrt())) as f32,
                la: v3(s.center - ma.center),
                strength: (settings.strength * s.times * vary("pull")) as f32,
                lb: v3(s.center - mb.center),
                shear: (settings.shear * s.times * vary("shear")) as f32,
                n: v3(s.normal),
                press: (1.0 / (settings.press * s.times * vary("press"))) as f32,
            });
            for (me, other, side) in [(ga, gb, 0u32), (gb, ga, 1)] {
                held[slot[me] as usize].push([i as u32 * 2 + side, slot[other]]);
            }
        }
        let mut first = vec![0u32];
        for h in &held {
            first.push(first.last().unwrap() + h.len() as u32);
        }
        let holds = seams
            .iter()
            .zip(&glue)
            .map(|(s, g)| Tie {
                a: g.a,
                b: g.b,
                stiff: g.stiff as f64,
                at: s.center,
                turn: DMat3::IDENTITY * (g.stiff as f64 * g.area as f64 / 12.0),
            })
            .collect();
        let layers = Layers::new(
            given.iter().map(|g| masses[*g as usize].center).collect(),
            given.iter().map(|g| bodies[*g as usize].density == 0.0).collect(),
            holds,
        );
        let mut limits: Vec<f32> = glue
            .iter()
            .map(|g| (g.strength.min(g.shear) * g.area).powi_(2) / g.stiff)
            .filter(|x| x.is_finite())
            .collect();
        limits.sort_by(f32::total_cmp);
        let weak = limits.get(limits.len() / 4).copied().unwrap_or(0.0);
        put("glue", raw(&glue))?;
        put("alive", raw(&vec![1u32; seams.len()]))?;
        put("first", raw(&first))?;
        put("held", raw(&held.concat()))?;

        let step = Step {
            bodies: n as u32,
            bigs: bigs as u32,
            bonds: seams.len() as u32,
            table: table as u32,
            pairs: pairs as u32,
            colors: COLORS as u32,
            dt: dt as f32,
            cell: 0.0,
            alpha: 0.95,
            gamma: 0.99,
            beta: 100.0,
            stiffest: 30.0,
            keep: 0.99,
            friction: settings.friction as f32,
            gravity: v3(settings.gravity),
            breaking: 1,
            step: 0,
            tough: settings.toughness as f32,
        };
        #[cfg(target_os = "linux")]
        let whole = if std::env::var_os("STRESS_EACH").is_some()
            || kernels["glue_whole"].groups_that_meet(CREW) < device.processors()
        {
            0
        } else {
            device.processors()
        };
        #[cfg(not(target_os = "linux"))]
        let whole = 0;
        let mut w = Self {
            queue,
            kernels,
            b,
            step,
            settings,
            frame_seconds,
            given,
            slot,
            masses,
            reach,
            members: HashMap::new(),
            held,
            cuts: vec![],
            layers,
            gone: vec![],
            weak,
            solves: vec![],
            ease: *EASE,
            mending: MENDING,
            stress: Stress::default(),
            nearest: 0,
            failed_at: None,
            ties: ties.len(),
            mill: Default::default(),
            painted: false,
            stats: Stats::default(),
            seconds: 0.0,
            ledger: vec![],
            owed: vec![],
            whole,
            absent: 0,
            last_energy: None,
            last_speed: None,
            profile: None,
        };
        // Every piece starts as its own cluster, along world axes; then glued ones join.
        for i in 0..n {
            let (pose, own, m) = (
                Self::view::<[[f32; 4]; 2]>(&w.b["pose"])[i],
                Self::view::<[[f32; 4]; 2]>(&w.b["own"])[i],
                Self::view::<[[f32; 4]; 2]>(&w.b["speed"])[i],
            );
            Self::view::<[[f32; 4]; 2]>(&w.b["body"])[i] = [pose[0], [0.0, 0.0, 0.0, 1.0]];
            Self::view::<[[f32; 4]; 2]>(&w.b["seat"])[i] = [[0.0; 4], pose[1]];
            Self::view::<[[f32; 4]; 2]>(&w.b["mass"])[i] = own;
            for k in ["motion", "before"] {
                Self::view::<[[f32; 4]; 2]>(&w.b[k])[i] = m;
            }
        }
        let all: Vec<u32> = (0..n as u32).filter(|i| !w.held[*i as usize].is_empty()).collect();
        w.regroup(&all);
        w.layer(&[])?;
        w.set_up(bodies, &ties);
        Ok(w)
    }
    /// Group the pieces anew after these bonds broke, and hand the GPU what changed.
    fn layer(&mut self, broken: &[u32]) -> Result<(), Diagnostic> {
        if self.step.bonds == 0 {
            return Ok(());
        }
        self.layers.update(broken);
        let l = &self.layers;
        let mut brood = vec![[0u32; 2]; l.nodes.len()];
        for x in l.nodes.iter().filter(|x| x.parent != layers::NONE) {
            brood[x.parent as usize] = [x.first, x.count];
        }
        fn put<T: Copy>(
            w: &mut HashMap<&'static str, Buffer>,
            queue: &ProtocolObject<dyn MTLCommandQueue>,
            name: &'static str,
            data: &[T],
            room: usize,
        ) -> Result<(), Diagnostic> {
            let (have, need) = (w.get(name).map_or(0, |b| b.length()), room.max(data.len()).max(8) * size_of::<T>());
            if have < need {
                let new = queue
                    .device()
                    .newBufferWithLength_options(need * 5 / 4 / 64 * 64 + 64, MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| fail("buffer", "out of memory"))?;
                World::view::<u8>(&new).fill(0);
                if let Some(old) = w.get(name) {
                    World::view::<u8>(&new)[..have].copy_from_slice(World::view::<u8>(old));
                }
                w.insert(name, new);
            }
            World::view::<T>(&w[name])[..data.len()].copy_from_slice(data);
            Ok(())
        }
        let mut sizes = [self.step.bodies as usize, (self.step.bodies as usize).div_ceil(256), 1]
            .into_iter()
            .chain(l.layers.iter().skip(1).map(|x| x.1))
            .map(|n| [n.div_ceil(64) as u32, 1, 1])
            .collect::<Vec<_>>();
        // Behind the room for 14 layers: the blocks of the parts, the parts, and what adds them up.
        sizes.resize(16, [0, 1, 1]);
        sizes.extend([l.parts[1], l.parts[0], l.parts[0].div_ceil(64)].map(|n| [n.div_ceil(64), 1, 1]));
        sizes.resize(20, [0, 1, 1]);
        let (b, q) = (&mut self.b, &*self.queue);
        put(b, q, "all", &sizes, 20)?;
        put::<[u32; 3]>(b, q, "now", &[], 20)?;
        put(b, q, "nodes", &l.nodes, 0)?;
        put(b, q, "kin", &l.kin, 0)?;
        put(b, q, "brood", &brood, 0)?;
        put(b, q, "starts", &l.starts, 0)?;
        put(b, q, "holds", &l.holds, 0)?;
        put(b, q, "sag", &l.sag, 0)?;
        put(b, q, "parts", &l.parts, 0)?;
        put::<[f32; 12]>(b, q, "kp", &[], l.parts[0] as usize)?;
        fn put_private<T>(
            w: &mut HashMap<&'static str, Buffer>,
            queue: &ProtocolObject<dyn MTLCommandQueue>,
            name: &'static str,
            room: usize,
        ) -> Result<(), Diagnostic> {
            let (have, need) = (w.get(name).map_or(0, |b| b.length()), room.max(8) * size_of::<T>());
            if have < need {
                let new = queue
                    .device()
                    .newBufferWithLength_options(need * 5 / 4 / 64 * 64 + 64, MTLResourceOptions::StorageModePrivate)
                    .ok_or_else(|| fail("buffer", "out of memory"))?;
                w.insert(name, new);
            }
            Ok(())
        }
        put_private::<[f32; 2]>(b, q, "some", l.parts[1] as usize)?;
        put_private::<[f32; 8]>(b, q, "tot", (l.parts[0] as usize).div_ceil(64))?;
        for name in ["r", "z", "t", "y"] {
            put_private::<[f32; 8]>(b, q, name, l.nodes.len())?;
        }
        put::<f32>(b, q, "undo", &[], l.room())?;
        let undo = Self::view::<f32>(&b["undo"]);
        for (at, m) in &l.fresh {
            undo[*at as usize..*at as usize + m.len()].copy_from_slice(m);
        }
        Ok(())
    }

    /// Sort `pieces`, which hold everything they are glued to, into clusters. Motion carries over piece by piece.
    fn regroup(&mut self, pieces: &[u32]) {
        type Pair = [[f32; 4]; 2];
        let (owner, alive) = (Self::view::<u32>(&self.b["owner"]), &*Self::view::<u32>(&self.b["alive"]));
        let [body, mass, seat, own, motion, before] =
            ["body", "mass", "seat", "own", "motion", "before"].map(|k| Self::view::<Pair>(&self.b[k]));
        let d = |v: [f32; 4]| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        // Where each piece is within its present cluster, before anything is overwritten.
        let now: HashMap<u32, (DVec3, u32)> =
            pieces.iter().map(|p| (*p, (d(seat[*p as usize][0]), owner[*p as usize]))).collect();
        let was: HashMap<u32, (Pair, Pair, Pair)> =
            now.values().map(|(_, c)| (*c, (body[*c as usize], motion[*c as usize], before[*c as usize]))).collect();
        for c in was.keys() {
            self.members.remove(c);
        }
        let mut done: std::collections::HashSet<u32> = Default::default();
        let mut sorted = pieces.to_vec();
        sorted.sort_unstable();
        for start in sorted {
            if !done.insert(start) {
                continue;
            }
            let (mut group, mut k) = (vec![start], 0);
            while k < group.len() {
                for [item, other] in &self.held[group[k] as usize] {
                    if alive[*item as usize / 2] != 0 && done.insert(*other) {
                        group.push(*other);
                    }
                }
                k += 1;
            }
            // Axes and motion of the cluster the first piece came from. On joining, every piece starts out as given:
            // same axes for all.
            let (frame, m, b) = was[&now[&start].1];
            let q = DQuat::from_array(frame[1].map(f64::from));
            let place = |p: u32| {
                let (at, c) = now[&p];
                let o = was[&c].0;
                at + q.conjugate() * (d(o[0]) - d(frame[0]))
            };
            let fixed = group.iter().any(|p| own[*p as usize][0][3] == 0.0);
            let total: f64 = group.iter().map(|p| own[*p as usize][0][3] as f64).sum();
            let center = if fixed {
                DVec3::ZERO
            } else {
                group.iter().map(|p| place(*p) * own[*p as usize][0][3] as f64).sum::<DVec3>() / total
            };
            let mut t = DMat3::ZERO;
            for p in &group {
                let ([a, o], r) = (own[*p as usize], place(*p) - center);
                let w = a[3] as f64;
                t += DMat3::from_cols(
                    DVec3::new(a[0] as f64, o[0] as f64, o[1] as f64),
                    DVec3::new(o[0] as f64, a[1] as f64, o[2] as f64),
                    DVec3::new(o[1] as f64, o[2] as f64, a[2] as f64),
                ) + (DMat3::IDENTITY * r.length_squared() - DMat3::from_cols(r * r.x, r * r.y, r * r.z)) * w;
                seat[*p as usize][0] = v4(r, 0.0);
                owner[*p as usize] = start;
            }
            let (s, shift) = (start as usize, q * center);
            body[s] = [v4(d(frame[0]) + shift, 0.0), frame[1]];
            mass[s] = if fixed { [[0.0; 4]; 2] } else { packed(total, t) };
            mass[s][1][3] = self.step.step as f32;
            let moved = |m: Pair| if fixed { [[0.0; 4]; 2] } else { [v4(d(m[0]) + d(m[1]).cross(shift), 0.0), m[1]] };
            (motion[s], before[s]) = (moved(m), moved(b));
            if group.len() > 1 {
                self.members.insert(start, group);
            }
        }
    }
    /// Split the clusters that these bonds held together.
    fn crack(&mut self, bonds: &[u32]) {
        let (glue, owner) = (Self::view::<Glue>(&self.b["glue"]), Self::view::<u32>(&self.b["owner"]));
        let mut hit: Vec<u32> = bonds.iter().map(|b| owner[glue[*b as usize].a as usize]).collect();
        hit.sort_unstable();
        hit.dedup();
        // Pieces set free have no colors yet.
        (self.painted, self.step.colors) = (false, COLORS as u32);
        for c in hit {
            if let Some(m) = self.members.get(&c).cloned() {
                self.regroup(&m);
            }
        }
        self.gone.extend(bonds);
    }
    /// Bodies that move on their own: clusters of glued pieces, and loose pieces.
    pub fn clusters(&self) -> usize {
        let o = Self::view::<u32>(&self.b["owner"]);
        (0..self.len()).filter(|i| o[*i] == *i as u32).count()
    }

    /// SAFETY of all CPU access: `advance` waits for its work before returning.
    #[allow(clippy::mut_from_ref)]
    fn view<T>(b: &Buffer) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast(), b.length() / size_of::<T>()) }
    }
    pub fn len(&self) -> usize {
        self.given.len()
    }
    pub fn is_empty(&self) -> bool {
        self.given.is_empty()
    }

    /// How far each body has moved from where it was given: apply to its original points.
    pub fn poses(&self) -> Vec<Pose> {
        let at = Self::view::<[f32; 4]>(&self.b["pose"]);
        self.slot
            .iter()
            .zip(&self.masses)
            .map(|(s, m)| {
                let (p, q) = (at[*s as usize * 2], at[*s as usize * 2 + 1]);
                let q = (DQuat::from_array(q.map(f64::from)) * m.q.conjugate()).normalize();
                Pose { p: DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64) - q * m.center, q }
            })
            .collect()
    }
    pub fn centers(&self) -> Vec<DVec3> {
        let at = Self::view::<[f32; 4]>(&self.b["pose"]);
        self.slot
            .iter()
            .map(|s| {
                let p = at[*s as usize * 2];
                DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
            })
            .collect()
    }
    /// Velocity and spin of each body.
    pub fn motions(&self) -> Vec<[DVec3; 2]> {
        let m = Self::view::<[f32; 4]>(&self.b["speed"]);
        self.slot
            .iter()
            .map(|s| {
                [0, 1].map(|k| {
                    let v = m[*s as usize * 2 + k];
                    DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
                })
            })
            .collect()
    }
    /// Bonds broken during the last frame.
    pub fn breaks(&self) -> Vec<Break> {
        let mut v = Self::view::<Break>(&self.b["broke"])[..self.stats.broke as usize].to_vec();
        v.sort_by_key(|b| b.bond);
        v
    }
    /// Bonds still holding.
    pub fn holding(&self) -> usize {
        Self::view::<u32>(&self.b["alive"])[..self.step.bonds as usize].iter().filter(|b| **b != 0).count()
    }
    /// Whether a bond still holds.
    pub fn holds(&self, bond: usize) -> bool {
        Self::view::<u32>(&self.b["alive"])[bond] != 0
    }
    /// Cut a bond, as an explosive charge would.
    pub fn cut(&mut self, bond: usize) {
        self.last_energy = None;
        self.last_speed = None;
        Self::view::<u32>(&self.b["alive"])[bond] = 0;
        self.cuts.push(bond as u32);
        self.snip(bond as u32);
    }
    /// A body of weaker stuff than the rest crushes at this many times the pressure `crush`: glass props up no floors.
    pub fn soften(&mut self, body: usize, times: f64) {
        let i = self.slot[body] as usize;
        Self::view::<f32>(&self.b["bears"])[i] *= times as f32;
    }
    /// Throw loose bodies outward from their common center, mostly sideways; or away from the place `from`, the nearest
    /// fastest. Bonds cut before this count as cut.
    pub fn throw(&mut self, bodies: &[usize], speed: f64, from: Option<DVec3>) {
        let cuts = std::mem::take(&mut self.cuts);
        if !cuts.is_empty() {
            self.crack(&cuts);
        }
        let at = self.centers();
        let middle = bodies.iter().map(|b| at[*b]).sum::<DVec3>() / bodies.len().max(1) as f64;
        let nearest = from.map(|f| bodies.iter().map(|b| at[*b].distance(f)).fold(f64::MAX, f64::min));
        for b in bodies {
            if self.members.contains_key(&self.slot[*b])
                || Self::view::<u32>(&self.b["owner"])[self.slot[*b] as usize] != self.slot[*b]
            {
                continue;
            }
            let u = |k: &str| 2.0 * uniform(*b as u64, k) - 1.0;
            let (out, speed, stray) = match (from, nearest) {
                (Some(f), Some(n)) => {
                    let out = at[*b] - f;
                    (out, speed * (n / out.length().max(1e-6)).min(1.0), 0.2)
                }
                _ => ((at[*b] - middle) * DVec3::new(1.0, 1.0, 0.3), speed, 0.4),
            };
            self.drive(
                *b,
                (out.normalize_or_zero() + DVec3::new(u("x"), u("y"), u("z")) * stray)
                    * speed
                    * (0.6 + 0.4 * u("s").abs()),
                DVec3::new(u("p"), u("q"), u("r")) * speed,
            );
        }
    }
    /// Take loose bodies out of the world: they end up out of reach below, and never move again.
    /// Tells how many of them could not go, because they are still glued to something.
    pub fn remove(&mut self, bodies: &[usize]) -> usize {
        self.last_energy = None;
        self.last_speed = None;
        let mut kept = 0;
        let cuts = std::mem::take(&mut self.cuts);
        if !cuts.is_empty() {
            self.crack(&cuts);
        }
        type Pair = [[f32; 4]; 2];
        for b in bodies {
            let i = self.slot[*b] as usize;
            if self.members.contains_key(&(i as u32)) || Self::view::<u32>(&self.b["owner"])[i] != i as u32 {
                kept += 1;
                continue;
            }
            for [item, _] in self.held[i].clone() {
                self.snip(item / 2);
            }
            for k in ["body", "pose"] {
                Self::view::<Pair>(&self.b[k])[i][0][2] -= 1000.0;
            }
            for k in ["motion", "before", "speed", "mass"] {
                Self::view::<Pair>(&self.b[k])[i] = [[0.0; 4]; 2];
            }
        }
        kept
    }
    /// Set the velocity and spin of a body that is not glued to another. This is also how immovable bodies are steered.
    pub fn drive(&mut self, body: usize, velocity: DVec3, spin: DVec3) {
        self.last_energy = None;
        self.last_speed = None;
        let i = self.slot[body] as usize;
        for k in ["motion", "before", "speed"] {
            Self::view::<[[f32; 4]; 2]>(&self.b[k])[i] = [v4(velocity, 0.0), v4(spin, 0.0)];
        }
    }
    /// Push bodies from outside: force, N, and moment about each body's center of mass, N m, along world axes. It
    /// holds, frame after frame, until the next call, which replaces all of them: whoever has several pushes adds them
    /// up first. Glue feels it as it feels contacts.
    pub fn push(&mut self, on: &[(usize, DVec3, DVec3)]) -> Result<(), Diagnostic> {
        if let Some((i, ..)) = on.iter().find(|p| !(p.1.is_finite() && p.2.is_finite())) {
            return Err(Diagnostic::error(
                "NOT_A_NUMBER",
                format!("piece {i}"),
                "the push on it from outside is not a number",
            ));
        }
        let n = self.len();
        if !self.b.contains_key("push") {
            if on.is_empty() {
                return Ok(());
            }
            for (name, bytes) in [("push", n * 32), ("pushed", n * 24), ("gain", n * 32)] {
                self.b.insert(
                    name,
                    self.queue
                        .device()
                        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                        .ok_or_else(|| fail("buffer", "out of memory"))?,
                );
            }
        }
        let all = Self::view::<[[f32; 4]; 2]>(&self.b["push"]);
        all.fill([[0.0; 4]; 2]);
        for (i, f, m) in on {
            all[self.slot[*i] as usize] = [v4(*f, 0.0), v4(*m, 0.0)];
        }
        Ok(())
    }
    /// For each body the cluster it is part of, and whether that is free to move.
    pub fn parts(&self) -> Vec<(u32, bool)> {
        let (owner, mass) = (Self::view::<u32>(&self.b["owner"]), Self::view::<[[f32; 4]; 2]>(&self.b["mass"]));
        self.slot
            .iter()
            .map(|s| {
                let c = owner[*s as usize];
                (c, mass[c as usize][0][3] > 0.0)
            })
            .collect()
    }
    /// Like `rest`, but what nothing holds is put back where it stood: a block that floats must not rise or sink before
    /// the shot begins.
    pub fn rest_in_place(&mut self, frames: usize) -> Result<(), Diagnostic> {
        type Pair = [[f32; 4]; 2];
        const ALL: [&str; 5] = ["body", "motion", "before", "pose", "speed"];
        let was = ALL.map(|k| Self::view::<Pair>(&self.b[k])[..self.len()].to_vec());
        self.rest(frames)?;
        let (owner, mass) = (Self::view::<u32>(&self.b["owner"]), Self::view::<Pair>(&self.b["mass"]));
        for (k, was) in ALL.iter().zip(&was) {
            let now = Self::view::<Pair>(&self.b[k]);
            for i in 0..self.len() {
                if mass[owner[i] as usize][0][3] > 0.0 {
                    now[i] = was[i];
                }
            }
        }
        self.last_energy = None;
        self.last_speed = None;
        Ok(())
    }
    /// Let bonds take up the load without breaking, then put everything back at rest.
    pub fn rest(&mut self, frames: usize) -> Result<(), Diagnostic> {
        self.step.breaking = 0;
        for _ in 0..frames {
            self.advance()?;
        }
        self.step.breaking = 1;
        Ok(())
    }

    fn pass(&self, enc: &Encoder, name: &str, size: &Size, values: &[&[u8]], buffers: &[&'static str]) {
        enc.setComputePipelineState(&self.kernels[name]);
        // SAFETY: the values outlive the call, and each kernel's bindings match its signature.
        unsafe {
            for (i, v) in values.iter().enumerate() {
                enc.setBytes_length_atIndex(NonNull::from(*v).cast(), v.len(), i);
            }
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(&self.b[b]), 0, values.len() + i);
            }
            match size {
                Size::Groups(g, t) => enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: *g, height: 1, depth: 1 },
                    MTLSize { width: *t, height: 1, depth: 1 },
                ),
                Size::N(n) => enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: *n, height: 1, depth: 1 },
                    MTLSize { width: 64.min(*n), height: 1, depth: 1 },
                ),
                Size::Listed(args, at) => enc
                    .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        args,
                        *at,
                        MTLSize { width: if name == "solve" { 32 } else { 64 }, height: 1, depth: 1 },
                    ),
            }
        }
    }

    /// Share of the push between the pieces that the rounds of solving left unanswered: over all frames, and in the
    /// worst frame of those with at least a tenth of the push of the busiest. This much of every blow is wrong.
    pub fn unsolved(&self) -> [f64; 2] {
        let most = self.owed.iter().map(|x| x[1]).fold(0.0, f32::max) as f64;
        if most == 0.0 {
            return [0.0; 2];
        }
        let all = self.owed.iter().fold([0.0; 2], |a, x| [a[0] + x[0] as f64, a[1] + x[1] as f64]);
        [
            all[0] / all[1],
            self.owed
                .iter()
                .filter(|x| x[1] as f64 >= 0.1 * most)
                .map(|x| x[0] as f64 / x[1] as f64)
                .fold(0.0, f64::max),
        ]
    }

    /// Where the energy went, frame by frame.
    pub fn ledger(&self) -> &[Ledger] {
        &self.ledger
    }

    /// One frame. Fails if a number went bad.
    pub fn advance(&mut self) -> Result<(), Diagnostic> {
        autoreleasepool(|_| self.advance_inner())
    }
    #[cfg(target_os = "linux")]
    pub(super) fn read_slice<T: Copy>(
        b: &HashMap<&'static str, Buffer>,
        name: &str,
        n: usize,
    ) -> std::borrow::Cow<'static, [T]> {
        std::borrow::Cow::Owned(b[name].copied::<T>(n))
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) fn read_slice<'a, T: Copy>(
        b: &'a HashMap<&'static str, Buffer>,
        name: &str,
        n: usize,
    ) -> std::borrow::Cow<'a, [T]> {
        std::borrow::Cow::Borrowed(&Self::view::<T>(&b[name])[..n])
    }
    fn peak_speed(&self, speed: &[[[f32; 4]; 2]]) -> f32 {
        speed
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let v = m[0][0].hypot_(m[0][1]).hypot_(m[0][2]);
                if i < self.step.bigs as usize && v.is_finite() { 0.0 } else { v }
            })
            // `max` would pass over what is not a number.
            .fold(0f32, |a, v| if a.is_finite() && v.is_finite() { a.max(v) } else { f32::NAN })
    }
    fn advance_inner(&mut self) -> Result<(), Diagnostic> {
        let speed = match self.last_speed {
            Some(s) => s,
            None => {
                let s = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "speed", self.len());
                self.peak_speed(&s)
            }
        };
        if !speed.is_finite() {
            return Err(Diagnostic::error("BLEW_UP", "rigid", "a piece has no finite speed any more"));
        }
        // Wide enough for any piece in a grid cell, however far it moves in a step.
        self.step.cell = (2.2 * self.reach
            + 2.0 * (speed as f64 + self.settings.gravity.length() * self.frame_seconds) * self.step.dt as f64)
            .max(1e-6) as f32;
        self.make_room()?;
        Self::view::<u8>(&self.b["stats"]).fill(0);
        Self::view::<u8>(&self.b["book"]).fill(0);
        Self::view::<u8>(&self.b["ledger"]).fill(0);
        // A few more colors than last needed: every color costs a dispatch per round, even if empty.
        self.step.colors = if self.painted { (self.stats.colors as usize + 4).min(COLORS) } else { COLORS } as u32;
        let cuts = std::mem::take(&mut self.cuts);
        if !cuts.is_empty() {
            self.crack(&cuts);
            self.last_energy = None;
        }
        let had = self.last_energy.unwrap_or_else(|| self.energy());
        let (mut seen, mut spent) = (0, 0.0);
        let mut profile = self.profile.take();
        let mut command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let mut enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        // Clear per-frame impact tolls on the GPU to avoid pulling `toll` pages to the host.
        self.pass(&enc, "zero", &Size::N(self.len() * 4), &[], &["toll"]);
        let (mut left, mut again) = (self.settings.steps, 0);
        while left > 0 {
            let gone = std::mem::take(&mut self.gone);
            if !gone.is_empty() {
                self.layer(&gone)?;
            }
            // On taking a step again, the step before it is still the one before.
            if again == 0 {
                for (a, b) in [("start", "old_start"), ("heads", "old_heads"), ("touches", "old_touches")] {
                    let (x, y) = (self.b.remove(a).unwrap(), self.b.remove(b).unwrap());
                    self.b.insert(a, y);
                    self.b.insert(b, x);
                }
                self.step.step += 1;
                if self.step.bonds > 0 {
                    self.remember()?;
                }
            }
            let mut good = false;
            for (name, size, values, buffers) in self.plan(self.whole) {
                if name == "look" {
                    if good {
                        continue;
                    }
                    enc.endEncoding();
                    command.commit();
                    command.waitUntilCompleted();
                    spent += command.GPUEndTime() - command.GPUStartTime();
                    good = Self::view::<f32>(&self.b["k"])[6] > 0.0;
                    command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                    enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                    continue;
                }
                if name == "test" {
                    // `good` is that it ended, which may be by breaking down.
                    if !good || Self::view::<f32>(&self.b["k"])[6] != 1.0 {
                        enc.endEncoding();
                        command.commit();
                        command.waitUntilCompleted();
                        spent += command.GPUEndTime() - command.GPUStartTime() + self.mend()?;
                        command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                        enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                    }
                    good = false;
                }
                if good {
                    continue;
                }
                let size = match size {
                    Launch::Groups(g, t) => Size::Groups(g, t),
                    Launch::N(n) => Size::N(n),
                    Launch::Listed(b, at) => Size::Listed(&self.b[b], at),
                };
                if matches!(size, Size::N(0) | Size::Groups(0, _)) {
                    continue;
                }
                self.pass(&enc, name, &size, &values.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &buffers);
                if let Some(times) = &mut profile {
                    enc.endEncoding();
                    command.commit();
                    command.waitUntilCompleted();
                    let e = times.entry(name).or_default();
                    e.0 += command.GPUEndTime() - command.GPUStartTime();
                    e.1 += 1;
                    command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                    enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                }
            }
            self.painted = true;
            if self.step.bonds > 0 {
                enc.endEncoding();
                command.commit();
                command.waitUntilCompleted();
                spent += command.GPUEndTime() - command.GPUStartTime();
                let broke = Self::view::<Stats>(&self.b["stats"])[0].broke as usize;
                self.met()?;
                self.judge(seen)?;
                if CHECK.contains(&self.step.step) {
                    self.check(seen);
                }
                if broke > seen {
                    let new: Vec<u32> =
                        Self::view::<Break>(&self.b["broke"])[seen..broke].iter().map(|b| b.bond).collect();
                    // Glue that was asked for far more than it can carry has stopped or thrown something it could not
                    // have.
                    let overdone = again < AGAIN && {
                        let near = Self::view::<f32>(&self.b["near"]);
                        self.was_hit(new.iter().filter(|b| near[**b as usize] > OVERDONE))
                    };
                    if overdone {
                        self.go_back()?;
                        again += 1;
                        self.mill.again += 1;
                    } else {
                        again = 0;
                    }
                    self.crack(&new);
                    seen = broke;
                    // Clusters have other names and centers now: going back once more must lead to these.
                    if overdone {
                        self.remember()?;
                    }
                } else {
                    again = 0;
                }
                command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
                enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            }
            if again == 0 {
                left -= 1;
            }
        }
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if let Some(e) = command.error() {
            return Err(fail("command buffer", e.localizedDescription()));
        }
        self.seconds += spent + command.GPUEndTime() - command.GPUStartTime();
        self.profile = profile;
        self.stats = Self::view::<Stats>(&self.b["stats"])[0];
        let owed = Self::view::<[f32; 2]>(&self.b["book"])[0];
        if !owed.iter().all(|x| x.is_finite()) {
            return Err(Diagnostic::error(
                "BLEW_UP",
                "rigid",
                "the push of the contacts is not a finite number any more",
            )
            .with(["more `steps`"]));
        }
        self.owed.push(owed);
        let n = self.len();
        let (now, next_speed, worn) = {
            let pose = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "pose", n);
            let own = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "own", n);
            let speed_buf = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "speed", n);
            let mass = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "mass", n);
            let body = Self::read_slice::<[[f32; 4]; 2]>(&self.b, "body", n);
            let owner = Self::read_slice::<u32>(&self.b, "owner", n);
            let now = self.energy_from(&pose, &own, &speed_buf, &mass, &body, &owner);
            let next_speed = self.peak_speed(&speed_buf);
            let worn = Self::collect_impacts(
                &mut self.mill,
                &self.b,
                &self.given,
                self.step.breaking,
                self.settings.spares,
                self.settings.hard,
                &pose,
                &own,
                &speed_buf,
            );
            (now, next_speed, worn)
        };
        let x = Self::view::<[f32; 8]>(&self.b["ledger"])[0].map(f64::from);
        self.ledger.push(Ledger {
            lost: had[0] + had[1] - now[0] - now[1],
            hits: x[0] * 1e-6,
            slid: x[1] * 1e-6,
            steel: x[2] * 1e-6,
            moved: x[3] * 1e-6,
            false_work: x[4] * 1e-6,
            false_push: x[5],
            weight: x[6],
        });
        if !worn.is_empty() {
            self.grind(&worn);
            self.last_energy = None;
            self.last_speed = None;
        } else {
            self.last_energy = Some(now);
            self.last_speed = Some(next_speed);
        }
        Ok(())
    }

    /// Some passes of a step, by themselves; returns the seconds the card took. `anew`: then take the answer from the
    /// load they leave in `r`, and start to solve for the rest.
    #[allow(clippy::type_complexity)]
    fn run(
        &self,
        passes: &[(&'static str, Launch, Vec<Vec<u8>>, Vec<&'static str>)],
        anew: bool,
    ) -> Result<f64, Diagnostic> {
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        // SAFETY: plain numbers without padding.
        let s = unsafe { std::slice::from_raw_parts((&raw const self.step).cast::<u8>(), size_of::<Step>()) };
        let anew_now = || {
            if anew {
                self.pass(
                    &enc,
                    "anew",
                    &Size::N(self.step.bodies as usize),
                    &[s],
                    &["first", "held", "glue", "alive", "sag", "nodes", "u", "low", "r"],
                );
            }
        };
        let whole = passes.last().is_some_and(|x| x.0 == "glue_whole");
        for (name, size, values, buffers) in passes {
            let size = match *size {
                Launch::Groups(g, t) => {
                    if *name == "glue_whole" {
                        anew_now();
                    }
                    Size::Groups(g, t)
                }
                Launch::N(n) => Size::N(n),
                Launch::Listed(b, at) => Size::Listed(&self.b[b], at),
            };
            if matches!(size, Size::N(0) | Size::Groups(0, _)) {
                continue;
            }
            self.pass(&enc, name, &size, &values.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), buffers);
        }
        if !whole {
            anew_now();
        }
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if let Some(e) = command.error() {
            return Err(fail("command buffer", e.localizedDescription()));
        }
        if anew && !whole {
            let k = Self::view::<f32>(&self.b["k"]);
            k[1] = 0.0;
            k[6] = 0.0; // no direction to start from
            for k in Self::view::<[f32; 12]>(&self.b["kp"]).iter_mut() {
                (k[1], k[6]) = (0.0, 0.0);
            }
            let all = Self::view::<u32>(&self.b["all"]);
            let n = all.len().min(60);
            Self::view::<u32>(&self.b["now"])[..n].copy_from_slice(&all[..n]);
        }
        Ok(command.GPUEndTime() - command.GPUStartTime())
    }
    /// Whether the groups of the one launch all came to every meeting.
    fn met(&self) -> Result<(), Diagnostic> {
        let gate = Self::view::<u32>(&self.b["gate"]);
        if gate[2] == 0 {
            return Ok(());
        }
        gate[..3].fill(0);
        Err(Diagnostic::error(
            "STUCK",
            "rigid",
            format!("step {}: the groups of the stress solve waited for each other in vain", self.step.step),
        )
        .with(["`STRESS_EACH=1` takes a launch for each pass, which cannot wait like that"]))
    }
    /// Go on with a stress solve that broke down or ran out of rounds, from the answer it has, before anything is
    /// judged by it.
    fn mend(&mut self) -> Result<f64, Diagnostic> {
        self.met()?;
        let end = Self::view::<f32>(&self.b["k"])[6];
        // What the rounds carry along is right up to rounding only: a long solve has to show it by what is truly left.
        let far = Self::view::<f32>(&self.b["k"])[7] as usize > self.ease;
        if (end == 1.0 && !far) || end == 3.0 || self.mending == 0 {
            return Ok(0.0);
        }
        self.stress.mended += 1;
        let mut spent = 0.0;
        {
            // From what is truly left, the rounds between two looks, over and over. It is solved if that shows at once
            // in what is truly left then.
            let plan = self.plan(0);
            let place = |what: &str, from: usize| {
                plan[from.min(plan.len())..].iter().position(|x| x.0 == what).map(|x| x + from)
            };
            let (weigh, recall) = (place("weigh", 0).unwrap(), place("recall", 0).unwrap());
            let look = place("look", recall);
            // The same in one launch: the count of rounds tells how many blocks it would have been.
            let whole = self.plan(self.whole);
            if let Some(at) = whole.iter().position(|x| x.0 == "glue_whole") {
                let from = whole.iter().position(|x| x.0 == "weigh").unwrap();
                let mut passes = whole[from..=at].to_vec();
                let (mut done, mut fell) = (self.mending / 2, 0);
                while done < self.mending {
                    let last = passes.last_mut().unwrap();
                    last.2[0][8..12].copy_from_slice(&((self.mending - done) as u32).to_ne_bytes());
                    last.2[0][16..20].copy_from_slice(&1u32.to_ne_bytes());
                    let before = Self::view::<f32>(&self.b["k"])[7];
                    spent += self.run(&passes, true)?;
                    self.met()?;
                    let k = Self::view::<f32>(&self.b["k"]);
                    let (end, rounds) = (k[6], (k[7] - before) as usize);
                    let blocks = if end == 0.0 { (self.mending - done).div_ceil(LOOK) } else { rounds / LOOK + 1 };
                    done += blocks * LOOK;
                    if std::env::var_os("STRESS_TELL").is_some() {
                        eprintln!(
                            "  mending step {}: {done} rounds more, end {end}, r.z {:.3e}, energy {:.3e}",
                            self.step.step, k[0], k[5]
                        );
                    }
                    if end == 3.0 || (end == 1.0 && (blocks == 1 || done >= self.mending)) {
                        return Ok(spent);
                    }
                    fell += (end == 2.0) as u32;
                    if fell > 1 {
                        break;
                    }
                }
            } else if let Some((look, next)) = look.and_then(|a| Some((a, place("look", a + 1)?))) {
                let (mut done, mut fell) = (0, 0);
                // The rounds that the one launch has left by now.
                while done < self.mending / 2 && Self::view::<f32>(&self.b["k"])[6] == 0.0 {
                    spent += self.run(&plan[look + 1..next], false)?;
                    done += LOOK;
                }
                if Self::view::<f32>(&self.b["k"])[6] == 3.0 {
                    return Ok(spent);
                }
                done = self.mending / 2;
                while done < self.mending {
                    spent += self.run(&plan[weigh..recall], true)?;
                    let mut blocks = 0;
                    while done < self.mending && Self::view::<f32>(&self.b["k"])[6] == 0.0 {
                        spent += self.run(&plan[look + 1..next], false)?;
                        done += LOOK;
                        blocks += 1;
                    }
                    let k = Self::view::<f32>(&self.b["k"]);
                    let end = k[6];
                    if std::env::var_os("STRESS_TELL").is_some() {
                        eprintln!(
                            "  mending step {}: {done} rounds more, end {end}, r.z {:.3e}, energy {:.3e}",
                            self.step.step, k[0], k[5]
                        );
                    }
                    if end == 3.0 || (end == 1.0 && (blocks == 1 || done >= self.mending)) {
                        return Ok(spent);
                    }
                    fell += (end == 2.0) as u32;
                    if fell > 1 {
                        break;
                    }
                }
            }
        }
        self.stress.alone += 1;
        let plan = self.plan(0);
        let place = |what: &str| plan.iter().position(|x| x.0 == what).unwrap();
        spent += self.run(&plan[place("weigh")..place("recall")], true)?;
        let (n, mut done) = (self.step.bodies as usize, 0);
        let u = |x: usize| (x as u32).to_ne_bytes().to_vec();
        // SAFETY: plain numbers without padding.
        let s = unsafe { std::slice::from_raw_parts((&raw const self.step).cast::<u8>(), size_of::<Step>()) }.to_vec();
        // For pieces alone r.z is far less than the energy of the error: a long beam bends by what each of its pieces
        // hardly feels.
        let enough = [(*ENOUGH * self.weak * 1e-6).to_ne_bytes(), (LEAST * 1e-3).to_ne_bytes()].concat();
        while done < self.mending && Self::view::<f32>(&self.b["k"])[6] == 0.0 {
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let (all, sums, one) = ((0, "now"), (12, "now"), (24, "now"));
            let go = |name: &'static str, at: (usize, &'static str), values: &[&[u8]], buffers: &[&'static str]| {
                self.pass(&enc, name, &Size::Listed(&self.b[at.1], at.0), values, buffers)
            };
            let some = u(n.div_ceil(256));
            for _ in 0..64 {
                go("alone", all, &[&s], &["first", "held", "glue", "alive", "sag", "nodes", "r", "z", "q", "dots"]);
                go("add_up", sums, &[&u(n)], &["dots", "some"]);
                go("keep_rz", one, &[&some, &enough], &["some", "k", "all", "now"]);
                go("aim_on", all, &[&u(n)], &["k", "z", "p"]);
                go("spring", all, &[&s], &["first", "held", "glue", "alive", "sag", "nodes", "p", "q", "dots", "r"]);
                go("add_up", sums, &[&u(n)], &["dots", "some"]);
                go("keep_pq", one, &[&some], &["some", "k"]);
                go("ease", all, &[&u(n)], &["k", "u", "r", "p", "q", "low"]);
            }
            enc.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if let Some(e) = command.error() {
                return Err(fail("command buffer", e.localizedDescription()));
            }
            spent += command.GPUEndTime() - command.GPUStartTime();
            done += 64;
        }
        Ok(spent)
    }
    /// Whether the stresses of this step can be trusted: counts how the solve ended, and stops the run if they are not
    /// numbers. `seen` bonds had broken before it. In `k`: 0 what is left (r.z), 1 p.Ap, 5 energy of the answer, 6 how
    /// it ended (0 not yet, 1 solved, 2 broken down, 3 not a number), 7 rounds, 8 to 10 the first p.Ap not above 0.
    fn judge(&mut self, seen: usize) -> Result<(), Diagnostic> {
        let k: [f32; 11] = Self::view::<f32>(&self.b["k"])[..11].try_into().unwrap();
        let near = Self::view::<f32>(&self.b["near"]);
        let hardest = || (0..self.step.bonds as usize).max_by(|a, b| near[*a].total_cmp(&near[*b])).unwrap_or(0);
        let (enough, round) = ((*ENOUGH * self.weak).max(LEAST * k[5]), k[7] as u32);
        // Written so that what is not a number fails.
        let sound = k[..6].iter().all(|x| x.is_finite());
        let end = if !sound || k[6] == 3.0 {
            "not a number"
        } else if k[6] == 2.0 {
            "broken down"
        } else if k[6] == 1.0 {
            "solved"
        } else {
            "at its limit"
        };
        self.solves.push(k[7] as u32);
        let all = &mut self.stress;
        all.steps += 1;
        all.most_rounds = all.most_rounds.max(k[7] as usize);
        all.turned += (k[8] > 0.0) as usize;
        *match end {
            "solved" => &mut all.solved,
            "at its limit" => &mut all.at_limit,
            "broken down" => &mut all.broken_down,
            _ => &mut all.not_a_number,
        } += 1;
        if end != "solved" && all.first.is_none() {
            all.first = Some((self.step.step, round, end));
        }
        if end != "not a number" {
            if end != "solved" {
                all.worst = all.worst.max((k[0].abs() / enough) as f64);
            }
            // `STRESS_TELL=1` prints every solve that did not come to its end, next to the exact answer, which takes
            // long.
            if (end != "solved" || k[8] > 0.0) && std::env::var_os("STRESS_TELL").is_some() {
                eprintln!(
                    "stress step {} {end}, round {round}: r.z {:.3e}, allowed {enough:.3e}, energy {:.3e}, a weak bond {:.3e}; first p.Ap not above 0 in round {}: {:.3e} with p.r {:.3e}",
                    self.step.step, k[0], k[5], self.weak, k[8], k[9], k[10]
                );
                self.check(seen);
            }
            self.nearest = hardest();
            return Ok(());
        }
        // A W (`layers::halve`) that went bad says where. Once a number is none, all are; then what was nearest to
        // breaking before says more.
        let undo = Self::view::<f32>(&self.b["undo"]);
        let bad = self.layers.nodes[..self.len()].iter().position(|n| {
            n.count > 0 && undo[n.undo as usize..][..36 * (n.count * n.count) as usize].iter().any(|x| !x.is_finite())
        });
        let bond = bad.filter(|p| !self.held[*p].is_empty()).map_or(self.nearest, |p| self.held[p][0][0] as usize / 2);
        self.failed_at = Some(bond);
        let g = Self::view::<Glue>(&self.b["glue"])[bond];
        let c = Self::view::<u32>(&self.b["owner"])[g.a as usize];
        Err(Diagnostic::error(
            "STRESS_FAILED",
            "rigid",
            format!(
                "step {}: the stresses in the glue are not a number from round {round} on (r.z {:.3e}, p.Ap {:.3e}); {} is bond {bond} between pieces {} and {}, in a cluster of {} around piece {}",
                self.step.step,
                k[0],
                k[1],
                if bad.is_some() {
                    "the inverse for its group is not finite; there"
                } else {
                    "hardest loaded before that"
                },
                self.given[g.a as usize],
                self.given[g.b as usize],
                self.members.get(&c).map_or(1, |m| m.len()),
                self.given[c as usize]
            ),
        ))
    }
    pub fn stress(&self) -> Stress {
        self.stress
    }
    /// How near each bond is to breaking, 1 being there, as of the last step.
    pub fn loads(&self) -> Vec<f32> {
        Self::view::<f32>(&self.b["near"])[..self.step.bonds as usize].to_vec()
    }
    /// The bond at which the stress solve failed.
    pub fn failed_at(&self) -> Option<usize> {
        self.failed_at
    }
    /// Print how far this step's stresses are from exact, and return the worst. `seen` bonds had broken before it.
    /// The exact answer comes from plain conjugate gradients in 64 bits. Believe it only if its own residual, printed
    /// at the end, is small: on clusters with glue of very unlike stiffness 40,000 rounds are not enough, and the two
    /// answers then say nothing about each other.
    fn check(&self, seen: usize) -> f64 {
        type Pair = [[f32; 4]; 2];
        let d = |v: [f32; 3]| DVec3::from(v.map(f64::from));
        let d4 = |v: [f32; 4]| d([v[0], v[1], v[2]]);
        let [body, mass, seat, own, motion, before, u] =
            ["body", "mass", "seat", "own", "motion", "before", "u"].map(|k| &*Self::view::<Pair>(&self.b[k]));
        let (owner, load) = (Self::view::<u32>(&self.b["owner"]), Self::view::<[[i32; 3]; 2]>(&self.b["load"]));
        let mut alive = Self::view::<u32>(&self.b["alive"])[..self.step.bonds as usize].to_vec();
        for b in &Self::view::<Break>(&self.b["broke"])[seen..Self::view::<Stats>(&self.b["stats"])[0].broke as usize] {
            alive[b.bond as usize] = 1;
        }
        let bonds = Self::view::<Glue>(&self.b["glue"])
            .iter()
            .zip(&alive)
            .map(|(g, alive)| strain::Bond {
                a: g.a as usize,
                b: g.b as usize,
                area: g.area as f64,
                stiff: g.stiff as f64,
                la: d(g.la),
                lb: d(g.lb),
                n: d(g.n),
                strength: g.strength as f64,
                shear: g.shear as f64,
                press: g.press as f64,
                alive: *alive != 0,
            })
            .collect();
        let net = strain::Net::new(bonds, &own.iter().map(|m| m[0][3] > 0.0).collect::<Vec<_>>());
        let tensor = |i: usize| {
            let [a, o] = own[i].map(d4);
            DMat3::from_cols(DVec3::new(a.x, o.x, o.y), DVec3::new(o.x, a.y, o.z), DVec3::new(o.y, o.z, a.z))
        };
        let mut loads: Vec<strain::Six> = (0..self.len())
            .map(|i| {
                if !net.on[i] {
                    return [0.0; 6];
                }
                let (c, m, dt) = (owner[i] as usize, own[i][0][3] as f64, self.step.dt as f64);
                let w = d4(motion[c][1]);
                strain::Ride {
                    q: DQuat::from_array(body[c][1].map(f64::from)).normalize(),
                    at: d4(seat[i][0]),
                    mass: m,
                    tensor: tensor(i),
                    force: d(load[i][0].map(|x| x as f32)) * m * 0.01,
                    twist: d(load[i][1].map(|x| x as f32)) * m * 0.01,
                    gravity: d(self.step.gravity),
                    gain: (mass[c][0][3] > 0.0)
                        .then(|| [(d4(motion[c][0]) - d4(before[c][0])) / dt, (w - d4(before[c][1])) / dt, w]),
                }
                .load()
            })
            .collect();
        for m in self.members.values().filter(|m| mass[owner[m[0] as usize] as usize][0][3] > 0.0) {
            strain::balance(
                &m.iter()
                    .map(|i| {
                        (*i as usize, own[*i as usize][0][3] as f64, tensor(*i as usize), d4(seat[*i as usize][0]))
                    })
                    .collect::<Vec<_>>(),
                &mut loads,
            );
        }
        let have: Vec<strain::Six> = u.iter().map(|u| std::array::from_fn(|k| u[k / 3][k % 3] as f64)).collect();
        let (u, rounds, flat) = net.solve_told(&loads, have.clone(), 40000);
        let (exact, told) = (net.near(&u), Self::view::<f32>(&self.b["near"]));
        let free = self.members.values().filter(|m| mass[owner[m[0] as usize] as usize][0][3] > 0.0).count();
        let (mut worst, mut sum, mut wrong) = (0f64, 0.0, 0);
        for (x, y) in exact.iter().zip(told) {
            let e = (x - *y as f64).abs();
            worst = worst.max(e);
            sum += e * e;
            wrong += ((*x > 1.0) != (*y > 1.0)) as u32;
        }
        let over = exact.iter().filter(|x| **x > 1.0).count();
        eprintln!(
            "step {:4}: {} rounds, residual {:.2e}, near off by {worst:.4} at worst, {:.5} rms, largest {:.3}; {over} over the limit, {wrong} judged wrongly; exact: {rounds} rounds, residual {:.1e}, p.Ap not above 0 in {flat}; {free} parts of several pieces without support, {} with",
            self.step.step,
            Self::view::<f32>(&self.b["k"])[7],
            net.left(&loads, &have),
            (sum / exact.len() as f64).sqrt(),
            exact.iter().fold(0.0, |a: f64, b| a.max(*b)),
            net.left(&loads, &u),
            self.members.len() - free
        );
        worst
    }

    /// Every pass of one step, in order: kernel, size (or place in a buffer of sizes), values, buffers.
    #[allow(clippy::type_complexity)]
    fn plan(&self, whole: usize) -> Vec<(&'static str, Launch, Vec<Vec<u8>>, Vec<&'static str>)> {
        let mut out: Vec<(&'static str, Launch, Vec<Vec<u8>>, Vec<&'static str>)> = vec![];
        let (n, table, bonds) = (self.step.bodies as usize, self.step.table as usize, self.step.bonds as usize);
        // SAFETY: plain numbers without padding.
        let s = unsafe { std::slice::from_raw_parts((&raw const self.step).cast::<u8>(), size_of::<Step>()) }.to_vec();
        let u = |x: usize| (x as u32).to_ne_bytes().to_vec();
        let touching = Launch::Listed("args", 4);
        macro_rules! go { ($name:expr, $size:expr, [$($v:expr),*], [$($b:expr),*]) => { out.push(($name, $size, vec![$($v),*], vec![$($b),*])) } }
        // Running totals: x becomes the sum of all before it.
        macro_rules! total {
            ($x:expr, $len:expr) => {{
                let len: usize = $len;
                let (one, two) = (len.div_ceil(256), len.div_ceil(65536));
                out.push(("scan_up", Launch::Groups(one, 256), vec![], vec![$x, "sums1"]));
                out.push(("scan_up", Launch::Groups(two, 256), vec![], vec!["sums1", "sums2"]));
                out.push(("scan_down", Launch::Groups(1, 256), vec![], vec!["sums2", "sums2"]));
                out.push(("scan_down", Launch::Groups(two, 256), vec![], vec!["sums1", "sums2"]));
                out.push(("scan_down", Launch::Groups(one, 256), vec![], vec![$x, "sums1"]));
                let at = out.len() - 5;
                for (k, (len, top)) in
                    [(len, None), (one, None), (two, Some(1)), (one, Some(0)), (len, Some(0))].into_iter().enumerate()
                {
                    out[at + k].2 = std::iter::once(u(len)).chain(top.map(u)).collect();
                }
            }};
        }
        go!("zero", Launch::N(table + 1), [], ["cells"]);
        go!("zero", Launch::N(table + 1), [], ["cell_used"]);
        go!("zero", Launch::N(n + 1), [], ["start"]);
        go!("zero", Launch::N(n + 1), [], ["degree"]);
        go!("zero", Launch::N(n + 1), [], ["used"]);
        go!("zero", Launch::N(COLORS), [], ["counts"]);
        go!("bound", Launch::N(n), [s.clone()], ["pose", "speed", "shapes", "points", "box", "cells", "cell"]);
        total!("cells", table + 1);
        go!("settle", Launch::N(n), [s.clone()], ["box", "sorted", "cells", "cell_used", "cell"]);
        go!("find", Launch::N(n), [s.clone()], ["box", "sorted", "cells", "slots", "start", "mass", "owner", "stats"]);
        total!("start", n + 1);
        go!(
            "pack",
            Launch::N(n),
            [s.clone()],
            ["slots", "start", "pairs", "stats", "args", "box", "sorted", "cells", "mass", "owner"]
        );
        go!(
            "touch",
            touching,
            [s.clone()],
            [
                "pairs",
                "pose",
                "speed",
                "shapes",
                "points",
                "faces",
                "spans",
                "corners",
                "edges",
                "heads",
                "touches",
                "mass",
                "old_start",
                "old_heads",
                "old_touches",
                "degree",
                "args",
                "stats",
                "owner",
                "body",
                "fit_start",
                "fits",
                "bears"
            ]
        );
        let ties = self.ties;
        if ties > 0 {
            go!(
                "tie",
                Launch::N(ties),
                [s.clone()],
                ["ties", "bars", "glue", "alive", "pose", "body", "owner", "mass", "heads", "touches", "degree"]
            );
        }
        total!("degree", n + 1);
        go!("link", touching, [], ["args", "heads", "mass", "degree", "used", "links"]);
        if ties > 0 {
            go!("tie_link", Launch::N(ties), [s.clone()], ["heads", "mass", "degree", "used", "links"]);
        }
        go!("order", Launch::N(n), [], ["degree", "links"]);
        let rounds = if self.painted { 8 } else { 32 };
        for k in 0..rounds {
            let (from, to) = if k % 2 == 0 { ("color", "color2") } else { ("color2", "color") };
            out.push((
                "paint",
                Launch::N(n),
                vec![s.clone(), u((k + 1 == rounds) as usize)],
                vec!["degree", "links", from, to, "mass", "owner", "stats"],
            ));
        }
        go!("tally", Launch::N(n), [], ["color", "counts"]);
        go!("plan", Launch::N(1), [], ["counts", "plans", "color_used", "groups", "stats"]);
        go!("sort_out", Launch::N(n), [], ["color", "plans", "color_used", "list"]);
        let pushed = self.b.contains_key("push");
        if pushed {
            go!("zero", Launch::N(n * 6), [], ["pushed"]);
            go!("push_sum", Launch::N(n), [], ["push", "owner", "mass", "body", "seat", "pushed"]);
            go!("push_on", Launch::N(n), [s.clone()], ["pushed", "owner", "mass", "body", "motion", "gain"]);
        }
        go!("begin", Launch::N(n), [s.clone()], ["motion", "mass", "move", "aim", "before", "owner", "body"]);
        go!("count_bites", Launch::N(n + 1), [u(n)], ["degree", "owner", "mass", "bites"]);
        total!("bites", n + 1);
        go!("hand_bites", Launch::N(n), [u(n)], ["degree", "links", "bites", "whose", "bite_args"]);
        for round in 0..self.settings.rounds {
            for shift in GROUPS.into_iter().filter(|x| n >> x > 0) {
                go!(
                    "lean",
                    Launch::Listed("bite_args", 0),
                    [s.clone(), u(shift)],
                    ["mass", "move", "aim", "degree", "links", "heads", "touches", "bites", "whose", "leans"]
                );
                let ng = n.div_ceil(1 << shift);
                if shift >= 4 {
                    let tg = if shift >= 10 {
                        256
                    } else if shift >= 6 {
                        128
                    } else {
                        32
                    };
                    go!(
                        "shove_shift_wide",
                        Launch::Groups(ng, tg),
                        [s.clone(), u(shift)],
                        ["bites", "leans", "owner", "mass", "move"]
                    );
                } else {
                    go!(
                        "shove_shift_small",
                        Launch::N(ng),
                        [s.clone(), u(shift)],
                        ["bites", "leans", "owner", "mass", "move"]
                    );
                }
            }
            for c in 0..self.step.colors as usize {
                go!(
                    "solve",
                    Launch::Listed("groups", c * 12),
                    [s.clone(), u(c)],
                    ["plans", "list", "body", "mass", "move", "aim", "degree", "links", "heads", "touches", "last"]
                );
            }
            if round + 1 == self.settings.rounds {
                go!(
                    "knock",
                    touching,
                    [s.clone()],
                    [
                        "args", "heads", "touches", "move", "motion", "own", "pose", "body", "shapes", "toll", "last",
                        "color", "felt"
                    ]
                );
            }
            go!("press_on", touching, [s.clone()], ["args", "heads", "touches", "move", "mass"]);
        }
        go!(
            "owe",
            Launch::N(n),
            [s.clone()],
            ["mass", "move", "aim", "degree", "links", "heads", "touches", "owner", "owed", "motion", "body", "spent"]
        );
        go!("owe_some", Launch::N(n.div_ceil(256)), [s.clone()], ["owed", "some"]);
        go!("owe_all", Launch::N(1), [s.clone()], ["some", "book"]);
        go!("spend_some", Launch::N(n.div_ceil(256)), [s.clone()], ["spent", "spent_some"]);
        go!("spend_all", Launch::N(1), [s.clone()], ["spent_some", "ledger"]);
        go!("finish", Launch::N(n), [s.clone()], ["move", "body", "motion", "before", "owner", "mass", "aim"]);
        if pushed {
            go!("push_off", Launch::N(n), [], ["gain", "owner", "before"]);
        }
        go!("follow", Launch::N(n), [], ["body", "motion", "owner", "seat", "pose", "speed"]);
        if bonds == 0 {
            return out;
        }
        go!("zero", Launch::N(n * 6), [], ["load"]);
        go!(
            "load",
            touching,
            [s.clone()],
            ["args", "heads", "touches", "first", "own", "pose", "body", "load", "felt"]
        );
        if ties > 0 {
            go!(
                "tie_load",
                Launch::N(ties),
                [s.clone()],
                ["heads", "touches", "move", "first", "own", "pose", "body", "load"]
            );
        }
        if pushed {
            go!("push_load", Launch::N(n), [], ["push", "first", "own", "load"]);
        }
        let free = Self::view::<[[f32; 4]; 2]>(&self.b["mass"]);
        let free = self.members.keys().any(|c| free[*c as usize][0][3] > 0.0);
        macro_rules! level {
            ($drift:expr, $x:expr) => {
                if free {
                    go!("zero", Launch::N(n), [], ["most"]);
                    go!("zero", Launch::N(n * 12), [], ["net"]);
                    go!("peak", Launch::N(n), [u($drift)], ["nodes", "owner", "mass", "seat", "own", $x, "most"]);
                    for name in ["net", "share"] {
                        go!(
                            name,
                            Launch::N(n),
                            [u($drift)],
                            ["nodes", "owner", "mass", "seat", "own", $x, "most", "net"]
                        );
                    }
                }
            };
        }
        level!(1, "u");
        go!(
            "weigh",
            Launch::N(n),
            [s.clone()],
            ["nodes", "own", "owner", "body", "motion", "before", "mass", "seat", "load", "r"]
        );
        level!(0, "r");
        let layers = &self.layers.layers;
        let at = |k: usize, up: usize| [u(n), u(layers[k].0), u(layers[k].1), u(up)].concat();
        // Once the answer is good, `settle_all` sets these sizes to nothing: pieces, sums, one, then each layer above,
        // then the parts.
        let (all, one, blocks, parts, chunks, layer) = (
            Launch::Listed("now", 0),
            Launch::Listed("now", 24),
            Launch::Listed("now", 192),
            Launch::Listed("now", 204),
            Launch::Listed("now", 216),
            |k: usize| Launch::Listed("now", if k == 0 { 0 } else { 24 + 12 * k }),
        );
        if whole > 0 && layers.len() <= 12 {
            let l = |k: usize| layers.get(k).map_or((0, 0), |l| (l.0 as u32, l.1 as u32));
            let mut w = [
                u(n),
                u(layers.len()),
                u(self.ease + self.mending / 2),
                u(self.absent),
                u(0),
                u(0),
                (*ENOUGH * self.weak).to_ne_bytes().to_vec(),
                LEAST.to_ne_bytes().to_vec(),
            ]
            .concat();
            for k in 0..12 {
                let l = l(k);
                w.extend(l.0.to_ne_bytes());
                w.extend(l.1.to_ne_bytes());
            }
            go!(
                "glue_whole",
                Launch::Groups(whole, CREW),
                [w],
                [
                    "first", "held", "glue", "alive", "sag", "nodes", "starts", "holds", "kin", "brood", "undo", "y",
                    "r", "z", "t", "p", "q", "u", "low", "dots", "some", "k", "parts", "kp", "gate", "tot"
                ]
            );
        } else {
            // Along `p`: how far to go, and there.
            macro_rules! spring {
                () => {
                    out.push((
                        "spring",
                        all,
                        vec![s.clone()],
                        vec!["first", "held", "glue", "alive", "sag", "nodes", "p", "q", "dots", "r"],
                    ));
                };
            }
            macro_rules! go_on {
                () => {
                    go!("part_sum", blocks, [u(n)], ["parts", "dots", "some"]);
                    go!("part_pq", parts, [u(n)], ["parts", "some", "kp"]);
                    go!("part_ease", all, [u(n)], ["parts", "kp", "u", "r", "p", "q", "low"]);
                };
            }
            go!("recall", Launch::N(n), [], ["nodes", "u", "r", "p", "dots", "low", "z"]);
            go!("start_all", Launch::N(1), [], ["k", "all", "now"]);
            go!("part_sum", blocks, [u(n)], ["parts", "dots", "some"]);
            go!("part_rz", parts, [u(n), [(-1f32).to_ne_bytes(), [0; 4]].concat()], ["parts", "some", "k", "kp"]);
            spring!();
            go_on!();
            for round in 0..self.ease {
                if round > 0 && round % LOOK == 0 {
                    go!("look", Launch::N(0), [], []);
                }
                macro_rules! leave {
                    ($k:expr, $up:expr) => {
                        out.push((
                            "leave",
                            layer($k),
                            vec![at($k, $up)],
                            vec!["first", "held", "glue", "alive", "sag", "nodes", "starts", "holds", "r", "z", "t"],
                        ))
                    };
                }
                for k in 0..layers.len() {
                    go!("halve", layer(k), [at(k, 0)], ["nodes", "kin", "undo", "r", "y"]);
                    go!("calm", layer(k), [at(k, 0)], ["nodes", "kin", "undo", "y", "z"]);
                    if k + 1 < layers.len() {
                        leave!(k, 0);
                        go!("hand_up", layer(k + 1), [at(k + 1, 0)], ["nodes", "kin", "brood", "t", "r"]);
                    }
                }
                for k in (0..layers.len()).rev() {
                    if k + 1 < layers.len() {
                        leave!(k, 1);
                        go!("halve", layer(k), [at(k, 1)], ["nodes", "kin", "undo", "t", "y"]);
                    }
                    if k == 0 || k + 1 < layers.len() {
                        go!("calm_up", layer(k), [at(k, 0)], ["nodes", "kin", "undo", "r", "z", "y", "dots", "q"]);
                    }
                }
                let enough = [(*ENOUGH * self.weak).to_ne_bytes(), LEAST.to_ne_bytes()].concat();
                go!("part_sum", blocks, [u(n)], ["parts", "dots", "some"]);
                go!("part_rz", parts, [u(n), enough.clone()], ["parts", "some", "k", "kp"]);
                go!("part_aim", all, [u(n)], ["parts", "kp", "z", "p"]);
                go!("part_tot", chunks, [], ["parts", "kp", "tot"]);
                spring!();
                go!("settle_all", one, [enough], ["parts", "tot", "k", "now"]);
                go_on!();
            }
        }
        go!("test", Launch::N(bonds), [], ["glue", "alive", "u", "near", "low"]);
        if self.step.breaking > 0 {
            go!(
                "tear",
                Launch::N(bonds),
                [s.clone()],
                ["glue", "alive", "near", "first", "held", "owner", "body", "pose", "speed", "broke", "stats", "harm"]
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solid::seams;
    const G: f64 = 9.81;
    fn block(at: [f64; 3], half: [f64; 3], density: f64) -> Body {
        let (c, h) = (DVec3::from(at), DVec3::from(half));
        Body { solid: Solid::block(c - h, c + h), density, velocity: DVec3::ZERO, spin: DVec3::ZERO }
    }
    fn ground() -> Body {
        block([0.0, 0.0, -5.0], [200.0, 200.0, 5.0], 0.0)
    }
    fn run(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.advance().unwrap();
            assert_eq!((w.stats.lost, w.stats.clashes), (0, 0), "{:?}", w.stats);
        }
    }

    /// As shots have them: 8 steps, 10 rounds.
    fn like_a_shot() -> Settings {
        Settings { steps: 8, rounds: 10, crush: 1e12, ..Default::default() }
    }
    fn shaken(i: u32, k: &str) -> f64 {
        stoked_core::rng::uniform(i as u64, k) - 0.5
    }
    fn fastest(w: &World) -> f64 {
        w.motions()[1..].iter().map(|m| m[0].length()).fold(0.0, f64::max)
    }
    /// Thirty blocks on each other, or nine with one 300 times heavier or lighter on top, stand for ten seconds without
    /// leaning. With plain sweeps the thirty lean by 6 cm and go on.
    #[test]
    fn towers_stand_still() {
        for (n, under, last) in [(30, 2400.0, 2400.0), (10, 2400.0, 720000.0), (10, 720000.0, 2400.0)] {
            let mut all = vec![ground()];
            for i in 0..n {
                all.push(block([0.0, 0.0, i as f64 + 0.5], [0.5; 3], if i + 1 == n { last } else { under }));
            }
            let mut w = World::new(&all, &[], like_a_shot(), 1.0 / 24.0).unwrap();
            run(&mut w, 240);
            let top = *w.centers().last().unwrap();
            println!(
                "{n} blocks, {last} on {under}: aside {:.5}, down {:.4} m",
                top.truncate().length(),
                n as f64 - 0.5 - top.z
            );
            assert!(top.truncate().length() < 0.005 && (n as f64 - 0.5 - top.z).abs() < 0.06, "{top}");
        }
    }
    /// Shifting groups must not lock what should slide: 400 blocks side by side on a slope go as fast as one does, or
    /// stay.
    #[test]
    fn groups_slide_as_their_blocks_do() {
        for degrees in [30.0f64, 32.0, 40.0] {
            let (s, c) = degrees.to_radians().sin_cos_();
            let mut all = vec![ground()];
            for i in 0..400 {
                all.push(block([(i % 20) as f64 * 1.3, (i / 20) as f64 * 1.3, 0.5], [0.5; 3], 2400.0));
            }
            let mut w = World::new(
                &all,
                &[],
                Settings { gravity: DVec3::new(9.81 * s, 0.0, -9.81 * c), ..like_a_shot() },
                1.0 / 24.0,
            )
            .unwrap();
            run(&mut w, 48);
            let want = (2.0 * 9.81 * (s - 0.6 * c)).max(0.0);
            for m in &w.motions()[1..] {
                assert!((m[0].x - want).abs() < 0.01, "{degrees}: {} of {want}", m[0].x);
            }
        }
    }
    /// A small heap lands as it does when every step is solved to the end, block by block.
    #[test]
    fn a_heap_lands_where_a_full_solve_puts_it() {
        let go = |rounds: usize| {
            let mut all = vec![ground()];
            for i in 0..125u32 {
                let r = |k| 0.1 * shaken(i, k);
                all.push(block(
                    [
                        (i % 5) as f64 * 1.1 + r("x"),
                        (i / 5 % 5) as f64 * 1.1 + r("y"),
                        2.5 + (i / 25) as f64 * 1.1 + r("z"),
                    ],
                    [0.5; 3],
                    2400.0,
                ));
            }
            let mut w = World::new(&all, &[], Settings { rounds, ..like_a_shot() }, 1.0 / 24.0).unwrap();
            run(&mut w, 36);
            w.centers()
        };
        let far = (go(10).iter().zip(go(256)).map(|(a, b)| a.distance_squared(b)).sum::<f64>() / 125.0).sqrt();
        println!("apart by {far:.5} m");
        assert!(far < 0.004, "{far}");
    }
    /// A loose column of 864 blocks: in the air all fall as one block does; when it lands and slumps, nothing pushes it
    /// down but its weight, and its energy is found again. Plain sweeps push it down by 12% more.
    #[test]
    fn a_falling_heap_is_pushed_by_its_weight_alone() {
        let mut all = vec![ground()];
        for i in 0..864u32 {
            let (z, r) = (i / 36, |k| 0.12 * shaken(i, k));
            all.push(Body {
                velocity: DVec3::new(if z > 11 { 3.0 } else { 0.0 }, 0.0, 0.0),
                ..block(
                    [(i % 6) as f64 * 1.15 + r("x"), (i / 6 % 6) as f64 * 1.15 + r("y"), 3.0 + z as f64 * 1.13],
                    [0.5, 0.5, 0.5 + 0.5 * r("h")],
                    2400.0,
                )
            });
        }
        let mut w = World::new(&all, &[], like_a_shot(), 1.0 / 24.0).unwrap();
        run(&mut w, 12);
        for m in &w.motions()[1..] {
            assert!((m[0].z + 9.81 / 2.0).abs() < 0.03, "{}", m[0]);
        }
        run(&mut w, 36);
        let x = blows::Ledger::sum(&w.ledger()[12..]);
        println!(
            "{x:.3?}: false push {:.4}, balance {:.3}, fastest {:.1}",
            x.heavier(),
            x.balance().unwrap(),
            fastest(&w)
        );
        assert!(x.heavier().abs() < 0.02 && (x.balance().unwrap() - 1.0).abs() < 0.06, "{x:?}");
    }
    /// A group whose blocks part: every other column flies up and comes down again among those that stay. In the air
    /// none is held back by those it began beside.
    #[test]
    fn a_group_may_scatter() {
        let mut all = vec![ground()];
        for i in 0..512u32 {
            let (x, y, z) = (i % 8, i / 8 % 8, i / 64);
            let up = (x + y) % 2 == 0;
            all.push(Body {
                velocity: DVec3::Z * if up { 18.0 } else { 0.0 },
                ..block([x as f64 * 0.9, y as f64 * 0.9, 0.5 + z as f64 * 0.9], [0.3; 3], 2400.0)
            });
        }
        let mut w = World::new(&all, &[], like_a_shot(), 1.0 / 24.0).unwrap();
        run(&mut w, 31);
        let (mut flying, t) = (0, 31.0 / 24.0);
        for (m, b) in w.motions().iter().zip(&all).skip(1).filter(|x| x.1.velocity.z > 0.0) {
            flying += 1;
            assert!((m[0].z - (18.0 - 9.81 * t)).abs() < 1e-3 && b.density > 0.0, "{}", m[0]);
        }
        run(&mut w, 137);
        let x = blows::Ledger::sum(w.ledger());
        println!("{flying} flew; false push {:.4}, balance {:.3}", x.heavier(), x.balance().unwrap());
        assert!(flying == 256 && x.heavier().abs() < 0.02 && (x.balance().unwrap() - 1.0).abs() < 0.05, "{x:?}");
    }
    #[test]
    fn loose_pieces_that_start_overlapping_do_not_burst() {
        let all = [
            ground(),
            block([0.0, 0.0, 0.25], [0.5, 0.5, 0.25], 2400.0),
            block([0.6, 0.0, 0.25], [0.5, 0.5, 0.25], 2400.0),
        ];
        let mut w = World::new(&all, &[], Settings::default(), 1.0 / 24.0).unwrap();
        for _ in 0..48 {
            w.advance().unwrap();
        }
        let c = w.centers();
        assert!((c[2].x - c[1].x - 0.6).abs() < 0.02 && (c[1].z - 0.25).abs() < 0.01, "{c:?}");
    }
    #[test]
    fn free_fall_and_spin() {
        let mut b = block([0.0, 0.0, 100.0], [0.5, 0.5, 0.5], 1000.0);
        b.velocity = DVec3::new(3.0, 0.0, 0.0);
        b.spin = DVec3::new(0.0, 0.0, 2.0);
        let mut w = World::new(&[b], &[], Settings::default(), 1.0 / 24.0).unwrap();
        run(&mut w, 24);
        let (c, m) = (w.centers()[0], w.motions()[0]);
        assert!((c.x - 3.0).abs() < 1e-3 && (c.z - (100.0 - G / 2.0)).abs() < 0.06, "{c}");
        assert!((m[0].z + G).abs() < 1e-3 && (m[1].z - 2.0).abs() < 1e-3, "{m:?}");
        let turned = w.poses()[0].q.to_scaled_axis().z;
        assert!((turned - 2.0).abs() < 2e-3, "{turned}");
    }
    /// A free plate spun about its middle axis turns over again and again (as a racket thrown up does); about its
    /// longest or shortest it spins on. Neither its energy nor its angular momentum changes, however few steps a frame
    /// has.
    #[test]
    fn a_plate_spun_about_its_middle_axis_tumbles() {
        for steps in [4, 16] {
            for (axis, tumbles) in [(DVec3::X, false), (DVec3::Y, true), (DVec3::Z, false)] {
                let mut plate = block([0.0, 0.0, 50.0], [1.0, 0.5, 0.1], 2400.0);
                plate.spin = axis * 10.0 + DVec3::splat(0.05);
                let mut w = World::new(
                    &[plate],
                    &[],
                    Settings { gravity: DVec3::ZERO, steps, ..Default::default() },
                    1.0 / 24.0,
                )
                .unwrap();
                let inertia = DVec3::new(0.25 + 0.01, 1.0 + 0.01, 1.0 + 0.25); // times a third of the mass
                let now = |w: &World| {
                    let q = w.poses()[0].q;
                    let spin = q.conjugate() * w.motions()[0][1];
                    (q * (spin * inertia), (spin * spin).dot(inertia), (q * axis).dot(axis))
                };
                let first = now(&w);
                let (mut side, mut turns, mut off, mut lost) = (1.0, 0, 0f64, 0f64);
                for _ in 0..240 {
                    w.advance().unwrap();
                    let x = now(&w);
                    lost = lost.max((x.0 - first.0).length() / first.0.length());
                    off = off.max((x.1 / first.1 - 1.0).abs());
                    if x.2 * side < -0.5 {
                        side = -side;
                        turns += 1;
                    }
                }
                println!(
                    "{steps} steps, about {axis}: turned over {turns} times, angular momentum off by {lost:.1e}, energy by {off:.1e}"
                );
                assert!(lost < 1e-3 && off < 0.01 && if tumbles { turns >= 4 } else { turns == 0 });
            }
        }
    }
    #[test]
    fn a_stack_stands() {
        let mut all = vec![ground()];
        for i in 0..10 {
            all.push(block([0.0, 0.0, 0.5 + i as f64], [0.5; 3], 2400.0));
        }
        let mut w = World::new(&all, &[], Settings::default(), 1.0 / 24.0).unwrap();
        run(&mut w, 120);
        for (i, c) in w.centers()[1..].iter().enumerate() {
            assert!(c.distance(DVec3::new(0.0, 0.0, 0.5 + i as f64)) < 0.05, "{i}: {c}");
        }
        let fast = w.motions()[1..].iter().map(|m| m[0].length()).fold(0.0, f64::max);
        assert!(fast < 0.02, "{fast}");
    }
    #[test]
    fn friction_holds_below_its_angle_and_slides_above() {
        for (slope, slides) in [(0.45f64, false), (0.8, true)] {
            let a = slope.atan_();
            let s =
                Settings { gravity: DVec3::new(G * a.sin_(), 0.0, -G * a.cos_()), friction: 0.6, ..Default::default() };
            let mut w =
                World::new(&[ground(), block([0.0, 0.0, 0.25], [0.5, 0.5, 0.25], 2400.0)], &[], s, 1.0 / 24.0).unwrap();
            run(&mut w, 24);
            let (x, want) = (w.centers()[1].x, 0.5 * G * (a.sin_() - 0.6 * a.cos_()));
            if slides {
                assert!((x - want).abs() < 0.1 * want, "{x} {want}");
            } else {
                assert!(x.abs() < 0.02, "{x}");
            }
        }
    }
    /// A beam of glued blocks sticking out of a wall: the bending stress at the wall is 3 rho g L^2 / h.
    /// A beam of `count` cubes held at both ends, strong enough to stay whole.
    fn held_beam(count: u32) -> World {
        let mut all: Vec<Body> = (0..count)
            .map(|i| block([i as f64, 0.0, 50.0], [0.5; 3], if i == 0 || i + 1 == count { 0.0 } else { 2400.0 }))
            .collect();
        all.push(ground());
        let glue: Vec<Seam> = (1..count)
            .map(|i| Seam {
                a: i - 1,
                b: i,
                center: DVec3::new(i as f64 - 0.5, 0.0, 50.0),
                normal: DVec3::X,
                area: 1.0,
                times: 1.0,
                steel: 0.0,
            })
            .collect();
        World::new(&all, &glue, Settings { strength: 1e9, shear: 1e9, spread: 0.0, ..Default::default() }, 1.0 / 24.0)
            .unwrap()
    }
    fn sound_beam() -> World {
        let mut w = held_beam(60);
        for _ in 0..2 {
            w.advance().unwrap();
        }
        let s = w.stress();
        assert!(s.solved == s.steps && s.turned == 0 && s.first.is_none(), "{s:?}");
        w
    }
    /// In one launch, of however many groups, or in one for each pass: the same to the last bit, for a tower that
    /// breaks as it lands.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_stress_solve_in_one_launch_gives_the_same_bits() {
        let run = |whole: usize| {
            let mut all = vec![ground()];
            let mut glue = vec![];
            let at = |x: u32, y: u32, z: u32| 1 + x + 4 * (y + 4 * z);
            for z in 0..12u32 {
                for y in 0..4u32 {
                    for x in 0..4u32 {
                        let mut b = block([x as f64, y as f64, z as f64 + 1.5], [0.5; 3], 2400.0);
                        b.velocity = DVec3::new(2.0, 0.0, -6.0);
                        all.push(b);
                        let c = DVec3::new(x as f64, y as f64, z as f64 + 1.5);
                        for (on, o, n) in
                            [(x < 3, (1, 0, 0), DVec3::X), (y < 3, (0, 1, 0), DVec3::Y), (z < 11, (0, 0, 1), DVec3::Z)]
                        {
                            if on {
                                glue.push(Seam {
                                    a: at(x, y, z),
                                    b: at(x + o.0, y + o.1, z + o.2),
                                    center: c + n * 0.5,
                                    normal: n,
                                    area: 1.0,
                                    times: 1.0,
                                    steel: 0.0,
                                });
                            }
                        }
                    }
                }
            }
            let mut w =
                World::new(&all, &glue, Settings { strength: 4e5, shear: 8e5, ..Default::default() }, 1.0 / 24.0)
                    .unwrap();
            w.whole = whole;
            let mut broke = 0;
            for _ in 0..16 {
                w.advance().unwrap();
                broke += w.breaks().len();
            }
            let bits: Vec<u32> = ["pose", "speed", "u", "low"]
                .iter()
                .flat_map(|b| World::view::<u32>(&w.b[b])[..all.len() * 8].to_vec())
                .collect();
            (bits, broke, w.stress())
        };
        let each = run(0);
        assert!(each.1 > 20 && each.1 < 300, "{}", each.1);
        for whole in [1, 3, 64] {
            let it = run(whole);
            assert!(
                it.0 == each.0 && it.1 == each.1,
                "{whole} groups: {} broke, not {}; {:?} {:?}",
                it.1,
                each.1,
                it.2,
                each.2
            );
        }
    }
    /// A group that never comes ends the run with an error instead of a hang, and the card goes on working.
    /// `STUCK_TIMES` repeats it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_group_that_never_comes_ends_the_run() {
        for _ in 0..std::env::var("STUCK_TIMES").map_or(1, |x| x.parse().unwrap()) {
            let sound = |whole: usize| {
                let mut w = held_beam(60);
                w.whole = whole;
                for _ in 0..2 {
                    w.advance().unwrap();
                }
                World::view::<u32>(&w.b["u"]).to_vec()
            };
            let mut w = held_beam(60);
            w.whole = 64;
            w.absent = 7;
            let clock = std::time::Instant::now();
            let e = w.advance().unwrap_err();
            let took = clock.elapsed().as_secs_f64();
            println!("{}: {} after {took:.1} s", e.code, e.message);
            assert!(e.code == "STUCK" && took < 60.0, "{e:?}");
            assert!(sound(64) == sound(0), "after it the card gives other numbers");
        }
    }
    /// Stresses that were not a number used to count as good: nothing ever broke again, and nobody was told.
    #[test]
    fn stresses_that_are_not_a_number_stop_the_run() {
        for k in 0..2 {
            let mut w = sound_beam();
            if k == 0 {
                World::view::<f32>(&w.b["undo"])[..36].fill(f32::NAN);
            } else {
                World::view::<Glue>(&w.b["glue"])[7].stiff = f32::NAN;
            }
            let e = w.advance().expect_err("went on");
            assert!(
                e.code == "STRESS_FAILED"
                    && w.failed_at().is_some()
                    && w.stress().first.map(|f| f.2) == Some("not a number"),
                "{e:?}"
            );
            println!("{}", e.message);
        }
    }
    /// A sweep that gives back less than nothing: the solve goes on with each piece alone and comes to the right
    /// stresses. Without that it is told.
    #[test]
    fn a_stress_solve_that_breaks_down_goes_on_another_way() {
        // Glue a thousand times as stiff as the sweep takes it for. The stresses in a beam do not change by that.
        // Energies do, a thousandfold, and with them what is good enough.
        let stiffened = |mending: usize| {
            let mut w = sound_beam();
            w.mending = mending;
            w.weak *= 1e-8;
            for g in World::view::<Glue>(&w.b["glue"]).iter_mut() {
                g.stiff *= 1e3;
            }
            World::view::<[[f32; 4]; 2]>(&w.b["u"]).fill([[0.0; 4]; 2]);
            w.advance().unwrap();
            w
        };
        let mut fine = sound_beam();
        fine.weak *= 1e-5;
        fine.advance().unwrap();
        let near = |w: &World| World::view::<f32>(&w.b["near"])[..59].iter().fold(0f32, |a, x| a.max(*x));
        let (w, cut) = (stiffened(MENDING), stiffened(0));
        println!("{:?} {:?}; hardest loaded {} against {}", w.stress(), cut.stress(), near(&w), near(&fine));
        assert!(
            w.stress().alone > 0
                && w.stress().solved == w.stress().steps
                && (near(&w) / near(&fine) - 1.0).abs() < 0.01
        );
        assert!(cut.stress().broken_down > 0 && cut.stress().first.map(|f| f.2) == Some("broken down"));
        let mut w = sound_beam();
        for g in World::view::<Glue>(&w.b["glue"]).iter_mut() {
            g.stiff = -g.stiff;
        }
        w.advance().unwrap();
        assert!(w.stress().turned > 0, "{:?}", w.stress());
    }
    /// So is one that runs out of rounds.
    #[test]
    fn a_stress_solve_cut_short_is_told() {
        // The beam is so strong that nearly any answer would do. Ask for as much as a building of concrete does.
        let beam = |ease: Option<usize>| {
            let mut w = held_beam(60);
            w.weak *= 1e-5;
            if let Some(e) = ease {
                (w.ease, w.mending) = (e, 0);
            }
            w.advance().unwrap();
            w.stress()
        };
        let (full, cut) = (beam(None), beam(Some(1)));
        assert!(full.solved == full.steps && cut.at_limit > 0 && cut.worst > 1e3, "{full:?} {cut:?}");
    }
    /// A beam held at one end against the textbook: joint at its foot against exact, and the worst joint's error as a
    /// part of the load of the hardest loaded one. `lean`: how far from hanging (0) to level (1).
    fn held_at_one_end(count: u32, lean: f64, tight: f32) -> (f64, f64, bool, usize) {
        const STRENGTH: f64 = 3e6;
        // Joints square to a beam that leans: the pieces are cubes along the axes, only their places and joints lean,
        // which is all the glue knows of.
        let along = DVec3::new(lean, 0.0, -(1.0 - lean * lean).sqrt());
        let at = |x: f64| DVec3::new(0.0, 0.0, 2.0 * count as f64 + 50.0) + along * x * 2.0;
        let mut all: Vec<Body> = (0..=count)
            .map(|i| {
                let p = at(i as f64);
                block([p.x, p.y, p.z], [0.5; 3], if i == 0 { 0.0 } else { 2400.0 })
            })
            .collect();
        all.push(ground());
        let glue: Vec<Seam> = (1..=count)
            .map(|i| Seam {
                a: i - 1,
                b: i,
                center: at(i as f64 - 0.5),
                normal: along,
                area: 1.0,
                times: 1.0,
                steel: 0.0,
            })
            .collect();
        let mut w = World::new(
            &all,
            &glue,
            Settings { strength: STRENGTH, shear: 1e12, spread: 0.0, ..Default::default() },
            1.0 / 24.0,
        )
        .unwrap();
        w.step.breaking = 0;
        w.weak *= tight;
        w.advance().unwrap();
        let weight = 2400.0 * G;
        let near = World::view::<f32>(&w.b["near"])[..count as usize].to_vec();
        // Joint k (from 0) bears the pieces beyond it: their pull along the beam, and their moment, on a square bar of
        // 1 m.
        let exact: Vec<f64> = (0..count)
            .map(|k| {
                let n = (count - k) as f64;
                (n * weight * -along.z + 6.0 * weight * n * n * lean) / STRENGTH
            })
            .collect();
        let s = w.stress();
        let off = exact.iter().zip(&near).map(|(e, x)| (*x as f64 - e).abs()).fold(0.0, f64::max) / exact[0];
        (near[0] as f64 / exact[0], off, s.solved == s.steps, s.most_rounds)
    }
    /// Slender parts bear what they weigh: hanging, leaning and level.
    #[test]
    fn joints_of_a_beam_bear_what_the_textbook_says() {
        for lean in [0.0, 0.5, 1.0] {
            for n in [10, 60, 200] {
                // The solve itself, with a target fine enough to show it.
                let (foot, off, solved, _) = held_at_one_end(n, lean, 1e-2);
                println!(
                    "lean {lean}, {n} pieces: foot {foot:.4} of exact, worst joint off by {off:.4} of the foot's load"
                );
                assert!(
                    solved && (foot - 1.0).abs() < 0.01 && off < 0.01,
                    "lean {lean}, {n} pieces: {foot} {off} {solved}"
                );
                // The usual target asks for so much of a joint's strength, not of its load: joints far from breaking
                // are known less well. 1: about to break.
                let (_, off, solved, rounds) = held_at_one_end(n, lean, 1.0);
                let foot = 2400.0 * G * (n as f64 * (1.0 - lean * lean).sqrt() + 6.0 * (n * n) as f64 * lean) / 3e6;
                println!(
                    "    at the usual target off by {:.4} of the strength, foot at {foot:.2}, {rounds} rounds",
                    off * foot
                );
                assert!(solved && off * foot < 0.02 * foot.max(1.0), "lean {lean}, {n} pieces: {off} {foot} {solved}");
            }
        }
    }
    /// A push from outside moves a free body as Newton says, floats it if it is as large as its weight, and strains
    /// glue as weight of the same size does.
    #[test]
    fn a_push_from_outside_moves_and_strains() {
        // Two pieces glued to one body and pushed at one end: the middle goes off with force over mass, and it turns
        // about it.
        let pair = [
            block([0.0, 0.0, 50.0], [0.5; 3], 1000.0),
            block([1.0, 0.0, 50.0], [0.5; 3], 1000.0),
            block([9.0, 0.0, 50.0], [0.5; 3], 700.0),
        ];
        let mut w = World::new(
            &pair,
            &[Seam {
                a: 0,
                b: 1,
                center: DVec3::new(0.5, 0.0, 50.0),
                normal: DVec3::X,
                area: 1.0,
                times: 1.0,
                steel: 0.0,
            }],
            Settings { strength: 1e9, shear: 1e9, ..Default::default() },
            1.0 / 24.0,
        )
        .unwrap();
        let up = DVec3::new(0.0, 0.0, 1000.0 * G);
        w.push(&[
            (0, up, DVec3::ZERO),
            (1, up + DVec3::new(0.0, 200.0, 0.0), DVec3::ZERO),
            (2, up * 0.7 + DVec3::new(70.0, 0.0, 0.0), DVec3::new(0.0, 0.0, 70.0 / 6.0)),
        ])
        .unwrap();
        for _ in 0..24 {
            w.advance().unwrap();
        }
        let (v, at) = (w.motions(), w.centers());
        let spin = 200.0 * 0.5 / (1000.0 / 6.0 * 2.0 + 1000.0 * 0.5);
        println!("pair {:?} at {:?}, alone {:?} at {:?}; spin should be {spin:.4}", v[0], at[0], v[2], at[2]);
        assert!(
            ((v[0][0] + v[1][0]) / 2.0 - DVec3::new(0.0, 0.1, 0.0)).length() < 1e-3
                && (v[0][1] - DVec3::new(0.0, 0.0, spin)).length() < 1e-3
        );
        assert!(
            (v[2][0] - DVec3::new(0.1, 0.0, 0.0)).length() < 1e-3
                && (v[2][1] - DVec3::new(0.0, 0.0, 0.1)).length() < 1e-3
                && (at[2].z - 50.0).abs() < 1e-3
        );
        // Gone when it is taken off.
        w.push(&[]).unwrap();
        w.advance().unwrap();
        assert!((w.motions()[2][0].z + G / 24.0).abs() < 1e-3);
        // A level beam, held at one end, with its own weight upon it once more, and then held up all along.
        let near = |times: f64| {
            let mut all: Vec<Body> = (0..=10)
                .map(|i| block([2.0 * i as f64, 0.0, 50.0], [0.5; 3], if i == 0 { 0.0 } else { 2400.0 }))
                .collect();
            all.push(ground());
            let glue: Vec<Seam> = (1..=10)
                .map(|i| Seam {
                    a: i - 1,
                    b: i,
                    center: DVec3::new(2.0 * i as f64 - 1.0, 0.0, 50.0),
                    normal: DVec3::X,
                    area: 1.0,
                    times: 1.0,
                    steel: 0.0,
                })
                .collect();
            let mut w = World::new(
                &all,
                &glue,
                Settings { strength: 1e8, shear: 1e12, spread: 0.0, ..Default::default() },
                1.0 / 24.0,
            )
            .unwrap();
            w.weak *= 1e-2;
            w.push(&(1..=10).map(|i| (i, DVec3::new(0.0, 0.0, -times * 2400.0 * G), DVec3::ZERO)).collect::<Vec<_>>())
                .unwrap();
            w.advance().unwrap();
            w.loads()[0]
        };
        let [bare, twice, held] = [near(0.0), near(1.0), near(-1.0)];
        println!("foot at {bare}, with its weight once more {twice}, held up {held}");
        assert!((twice / bare - 2.0).abs() < 0.01 && held.abs() < 0.01 * bare);
    }
    /// A block of `n` pieces of 1 m each way under a held piece, joined to it at one corner by one joint of this area,
    /// `off` its middle; `weak`: strength of that joint against the rest; `more`: areas of further joints there.
    fn hung_block(n: u32, area: f64, off: DVec3, weak: f64, more: &[f64]) -> World {
        let at = |x: u32, y: u32, z: u32| x + n * y + n * n * z;
        let top = 100.0;
        let (mut all, mut glue) = (vec![], vec![]);
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let p = DVec3::new(x as f64, y as f64, top - (n - z) as f64);
                    all.push(block([p.x, p.y, p.z], [0.5; 3], 2400.0));
                    for (d, o) in [(DVec3::X, (x + 1, y, z)), (DVec3::Y, (x, y + 1, z)), (DVec3::Z, (x, y, z + 1))] {
                        if o.0 < n && o.1 < n && o.2 < n {
                            glue.push(Seam {
                                a: at(x, y, z),
                                b: at(o.0, o.1, o.2),
                                center: p + d * 0.5,
                                normal: d,
                                area: 1.0,
                                times: 1.0,
                                steel: 0.0,
                            });
                        }
                    }
                }
            }
        }
        all.push(block([0.0, 0.0, top], [0.5; 3], 0.0));
        all.push(ground());
        let mut hold = |area: f64, off: DVec3, times: f64| {
            glue.push(Seam {
                a: at(0, 0, n - 1),
                b: n * n * n,
                center: DVec3::new(0.0, 0.0, top - 0.5) + off,
                normal: DVec3::Z,
                area,
                times,
                steel: 0.0,
            })
        };
        for a in more {
            hold(*a, -off, 1.0);
        }
        hold(area, off, weak);
        World::new(&all, &glue, Settings { strength: 1e8, shear: 1e8, spread: 0.0, ..Default::default() }, 1.0 / 24.0)
            .unwrap()
    }
    /// Nothing but joints holds a piece. The solve stays sound however little that is, and as it ends. `break_most`
    /// makes no joint below a thousandth of a piece's size squared; here they go down to a hundredth of that. At 1e-6
    /// the numbers of the GPU run out.
    #[test]
    fn what_hangs_by_little_is_still_solved() {
        let sound = |w: &World, what: &str| {
            let s = w.stress();
            println!("{what}: last joint at {:.3e} of its strength, {s:?}", w.loads().last().unwrap());
            assert!(s.solved == s.steps && s.broken_down == 0 && s.not_a_number == 0, "{what}: {s:?}");
        };
        let corner = DVec3::new(0.4, 0.4, 0.0);
        for (what, n, area, off, more) in [
            ("one joint", 4, 1.0, DVec3::ZERO, vec![]),
            ("one joint at a corner", 4, 1e-2, corner, vec![]),
            ("a hundredth of the smallest joint", 4, 1e-5, corner, vec![]),
            ("the smallest joint holds 4096 pieces", 16, 1e-3, corner, vec![]),
            ("next to nothing beside a strong one", 4, 1e-5, corner, vec![0.5]),
        ] {
            let mut w = hung_block(n, area, off, 1.0, &more);
            w.rest(3).unwrap();
            sound(&w, what);
            assert!(*w.loads().last().unwrap() > 0.0, "{what}: the joint feels nothing");
        }
        // The last joint gives in the first step in which it may: from then on the block falls free, and the solve goes
        // on for it.
        let mut w = hung_block(4, 1.0, DVec3::ZERO, 1e-4, &[]);
        w.rest(3).unwrap();
        let before = w.centers()[0].z;
        for _ in 0..12 {
            w.advance().unwrap();
        }
        sound(&w, "the last joint breaks");
        let fell = before - w.centers()[0].z;
        println!("fell {fell:.3} m");
        assert!((fell / (0.5 * G * 0.25) - 1.0).abs() < 0.05, "{fell}");
    }
    /// More rounds, taken over and over from the same list, lead to the same stresses as one long list: those of the
    /// textbook.
    #[test]
    fn a_stress_solve_that_ran_out_goes_on() {
        // Level, held at one end: what each joint bears follows from the weight beyond it alone, however stiff the glue
        // is.
        let (count, weight, strength) = (40usize, 2400.0 * G, 3e6);
        let mut all: Vec<Body> =
            (0..=count).map(|i| block([i as f64, 0.0, 50.0], [0.5; 3], if i == 0 { 0.0 } else { 2400.0 })).collect();
        all.push(ground());
        let glue: Vec<Seam> = (1..=count as u32)
            .map(|i| Seam {
                a: i - 1,
                b: i,
                center: DVec3::new(i as f64 - 0.5, 0.0, 50.0),
                normal: DVec3::X,
                area: 1.0,
                times: 1.0,
                steel: 0.0,
            })
            .collect();
        let off = |ease: usize| {
            let mut w = World::new(
                &all,
                &glue,
                Settings { strength, shear: 1e12, spread: 0.0, ..Default::default() },
                1.0 / 24.0,
            )
            .unwrap();
            w.step.breaking = 0;
            w.ease = ease;
            World::view::<f32>(&w.b["sag"]).fill(0.0);
            // Joints up to ten thousand times softer than the sweep takes them for: that makes it slow, not wrong.
            for (i, g) in World::view::<Glue>(&w.b["glue"]).iter_mut().enumerate() {
                g.stiff *= 10f32.powf_(-4.0 * (i * 37 % 59) as f32 / 59.0);
            }
            w.advance().unwrap();
            let near = World::view::<f32>(&w.b["near"]);
            let exact = |k: usize| 3.0 * weight * ((count - k) as f64).powi_(2) / strength;
            ((0..count).map(|k| (near[k] as f64 - exact(k)).abs()).fold(0.0, f64::max) / exact(0), w.stress())
        };
        let (long, short) = (off(2048), off(2 * LOOK + 1));
        println!("one list {long:?}; begun again {short:?}");
        assert!(long.1.solved == long.1.steps && long.1.mended == 0, "{long:?}");
        assert!(short.1.mended > 0 && short.1.alone == 0 && short.1.solved == short.1.steps, "{short:?}");
        // Of the load at the foot.
        assert!(long.0 < 0.01 && short.0 < 0.01, "{} {}", long.0, short.0);
    }
    /// Level beams side by side, each held at one end by a piece of its own; the joints of beam k are up to
    /// 10^`soft[k]` times softer than the sweep takes them for, which makes it slow. Nothing breaks.
    fn beams(soft: &[f32], tight: f32) -> World {
        let (count, mut all, mut glue) = (40u32, vec![], vec![]);
        for k in 0..soft.len() as u32 {
            let (y, base) = (k as f64 * 5.0, k * (count + 1));
            for i in 0..=count {
                all.push(block([i as f64, y, 50.0], [0.5; 3], if i == 0 { 0.0 } else { 2400.0 }));
            }
            for i in 1..=count {
                glue.push(Seam {
                    a: base + i - 1,
                    b: base + i,
                    center: DVec3::new(i as f64 - 0.5, y, 50.0),
                    normal: DVec3::X,
                    area: 1.0,
                    times: 1.0,
                    steel: 0.0,
                });
            }
        }
        all.push(ground());
        let mut w = World::new(
            &all,
            &glue,
            Settings { strength: 3e6, shear: 1e12, spread: 0.0, ..Default::default() },
            1.0 / 24.0,
        )
        .unwrap();
        w.step.breaking = 0;
        w.weak *= tight;
        for (i, g) in World::view::<Glue>(&w.b["glue"])[..glue.len()].iter_mut().enumerate() {
            g.stiff *= 10f32.powf_(-soft[i / count as usize] * (i % count as usize * 37 % 59) as f32 / 59.0);
        }
        w
    }
    /// Beams that do not touch each other take no more rounds together than the slowest of them alone: each part has
    /// its own step lengths.
    #[test]
    fn separate_parts_do_not_slow_each_other() {
        let rounds = |soft: &[f32]| {
            let mut w = beams(soft, 1e-2);
            w.advance().unwrap();
            let s = w.stress();
            assert!(s.solved == s.steps, "{s:?}");
            s.most_rounds
        };
        let kinds = [0.0, 1.0, 2.0, 2.5, 3.0];
        let alone: Vec<usize> = kinds.iter().map(|k| rounds(&[*k])).collect();
        let (slowest, all) = (*alone.iter().max().unwrap(), rounds(&kinds));
        println!("alone {alone:?}, together {all}");
        assert!(all <= slowest + slowest / 10 + 2, "alone {alone:?}, together {all}");
    }
    /// A solve that needs more rounds than one list holds, and the look at what is truly left after it, give the same
    /// bits in one launch and with a launch for each pass.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_long_solve_gives_the_same_bits_in_one_launch() {
        let run = |whole: usize| {
            let mut w = beams(&[0.0, 3.0, 4.0], 1e-2);
            w.whole = whole;
            w.ease = 2 * LOOK + 1;
            for _ in 0..2 {
                w.advance().unwrap();
            }
            let s = w.stress();
            assert!(s.mended > 0 && s.solved == s.steps, "{s:?}");
            (
                ["u", "low", "near"]
                    .iter()
                    .flat_map(|b| World::view::<u32>(&w.b[b])[..100].to_vec())
                    .collect::<Vec<_>>(),
                s.most_rounds,
            )
        };
        let each = run(0);
        println!("{} rounds", each.1);
        for whole in [1, 64] {
            assert!(run(whole) == each, "{whole} groups");
        }
    }
    /// A speed that is not a number stops the run, whichever piece has it.
    #[test]
    fn a_speed_that_is_not_a_number_stops_the_run() {
        for i in 0..4 {
            let mut w = World::new(
                &[
                    ground(),
                    block([0.0, 0.0, 9.0], [0.5; 3], 2400.0),
                    block([3.0, 0.0, 9.0], [0.5; 3], 2400.0),
                    block([6.0, 0.0, 9.0], [0.5; 3], 2400.0),
                ],
                &[],
                Settings::default(),
                1.0 / 24.0,
            )
            .unwrap();
            World::view::<[[f32; 4]; 2]>(&w.b["speed"])[i][0][1] = f32::NAN;
            assert_eq!(w.advance().unwrap_err().code, "BLEW_UP", "piece {i}");
        }
    }
    /// So does a push that is none, in the same frame: the speeds are looked at only when the next one starts, and
    /// after the last there is no next.
    #[test]
    fn a_push_that_is_not_a_number_stops_the_run() {
        let mut w = World::new(
            &[ground(), block([0.0, 0.0, 0.5], [0.5; 3], 2400.0), block([3.0, 0.0, 0.5], [0.5; 3], 2400.0)],
            &[],
            Settings::default(),
            1.0 / 24.0,
        )
        .unwrap();
        w.advance().unwrap();
        World::view::<[[f32; 4]; 2]>(&w.b["motion"])[2][0][1] = f32::NAN;
        let e = w.advance().unwrap_err();
        assert!(e.code == "BLEW_UP" && e.message.contains("push"), "{e:?}");
    }
    #[test]
    fn a_beam_breaks_only_if_too_weak() {
        let count = 6;
        for (factor, breaks) in [(1.1, false), (0.9, true)] {
            let mut all = vec![block([-0.5, 0.0, 50.0], [0.5; 3], 0.0)];
            let mut glue = vec![];
            for i in 0..count {
                all.push(block([i as f64 + 0.5, 0.0, 50.0], [0.5; 3], 2400.0));
                glue.push(Seam {
                    a: i,
                    b: i + 1,
                    center: DVec3::new(i as f64, 0.0, 50.0),
                    normal: DVec3::X,
                    area: 1.0,
                    times: 1.0,
                    steel: 0.0,
                });
            }
            let stress = 3.0 * 2400.0 * G * (count * count) as f64;
            let s = Settings { strength: stress * factor, shear: 1e9, spread: 0.0, ..Default::default() };
            let mut w = World::new(&all, &glue, s, 1.0 / 24.0).unwrap();
            run(&mut w, 24);
            let tip = w.centers()[count as usize].z;
            assert_eq!(w.holding() < count as usize, breaks, "factor {factor}, tip {tip}");
            if !breaks {
                assert!((tip - 50.0).abs() < 1e-4, "{tip}");
            }
        }
    }
    /// Ten blocks on top of each other weigh ten blocks: the lowest joint bears that pressure or is crushed.
    #[test]
    fn a_column_is_crushed_by_its_weight_when_it_should_be() {
        for (factor, breaks) in [(1.1, false), (0.9, true)] {
            let mut all = vec![block([0.0, 0.0, -0.5], [0.5; 3], 0.0)];
            let mut glue = vec![];
            for i in 0..10u32 {
                all.push(block([0.0, 0.0, i as f64 + 0.5], [0.5; 3], 2400.0));
                glue.push(Seam {
                    a: i,
                    b: i + 1,
                    center: DVec3::Z * i as f64,
                    normal: DVec3::Z,
                    area: 1.0,
                    times: 1.0,
                    steel: 0.0,
                });
            }
            let mut w = World::new(
                &all,
                &glue,
                Settings { press: 10.0 * 2400.0 * G * factor, spread: 0.0, ..Default::default() },
                1.0 / 24.0,
            )
            .unwrap();
            run(&mut w, 12);
            assert_eq!(w.holding() < 10, breaks, "factor {factor}: {} of 10 joints hold", w.holding());
        }
    }
    /// Four posts under a 77 t block bear it; of stuff a thousand times weaker they do not.
    #[test]
    fn weak_posts_are_crushed_under_a_load() {
        let top = |times: f64| {
            let mut all =
                vec![block([0.0, 0.0, -0.5], [10.0, 10.0, 0.5], 0.0), block([0.0, 0.0, 3.0], [2.0, 2.0, 1.0], 2400.0)];
            for (x, y) in [(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)] {
                all.push(block([x, y, 1.0], [0.2, 0.2, 1.0], 2400.0));
            }
            let mut w = World::new(&all, &[], Settings::default(), 1.0 / 24.0).unwrap();
            for i in 2..6 {
                w.soften(i, times);
            }
            run(&mut w, 24);
            w.centers()[1].z
        };
        let (firm, weak) = (top(1.0), top(0.001));
        assert!((firm - 3.0).abs() < 0.02 && weak < 1.5, "{firm} {weak}");
    }
    fn rubble(n: usize) -> Vec<Body> {
        let mut all = vec![ground()];
        let side = (n as f64 / 4.0).cbrt_().ceil() as usize;
        for i in 0..n {
            let (x, y, z) = (i % side, i / side % side, i / (side * side));
            let u = |k| uniform(i as u64, k);
            let mut b = block(
                [x as f64 * 1.1, y as f64 * 1.1, 0.6 + z as f64 * 1.1],
                [0.25 + 0.25 * u("a"), 0.25 + 0.25 * u("b"), 0.25 + 0.25 * u("c")],
                2400.0,
            );
            b.velocity = DVec3::new(u("d") - 0.5, u("e") - 0.5, 0.0);
            b.spin = DVec3::new(u("f"), u("g"), u("h")) * 2.0;
            all.push(b);
        }
        all
    }
    #[test]
    fn rubble_repeats_exactly_and_nothing_sinks() {
        let go = || {
            let mut w = World::new(&rubble(3000), &[], Settings::default(), 1.0 / 24.0).unwrap();
            run(&mut w, 72);
            w.centers()
        };
        let (a, b) = (go(), go());
        assert!(a == b, "two runs differ");
        let low = a[1..].iter().map(|c| c.z).fold(f64::INFINITY, f64::min);
        assert!(low > 0.2, "{low}");
    }
    #[test]
    fn a_shattered_block_holds_then_falls_apart() {
        let seeds: Vec<DVec3> =
            (0..150).map(|i| DVec3::new(uniform(i, "x") * 4.0, uniform(i, "y"), 1.0 + uniform(i, "z") * 3.0)).collect();
        let cut = Solid::block(DVec3::new(0.0, 0.0, 1.0), DVec3::new(4.0, 1.0, 4.0)).shatter(&seeds);
        let glue = seams(&cut);
        let mut all: Vec<Body> = cut
            .into_iter()
            .map(|s| Body { solid: s.unwrap(), density: 2400.0, velocity: DVec3::ZERO, spin: DVec3::ZERO })
            .collect();
        all.push(ground());
        for (strength, whole) in [(1e9, true), (1e4, false)] {
            let mut w =
                World::new(&all, &glue, Settings { strength, shear: strength, ..Default::default() }, 1.0 / 24.0)
                    .unwrap();
            run(&mut w, 48);
            if whole {
                assert_eq!(w.holding(), glue.len());
            } else {
                assert!(w.holding() < glue.len() * 9 / 10, "{} of {}", w.holding(), glue.len());
            }
        }
    }
    /// A heavy shattered block on two thin legs, one of them cut: the hardest kind of load to follow through the glue.
    fn on_one_leg(strength: f64) -> World {
        let seeds: Vec<DVec3> = (0..400)
            .map(|i| DVec3::new(uniform(i, "x") * 6.0, uniform(i, "y") * 3.0, 4.0 + uniform(i, "z") * 8.0))
            .collect();
        let mut cut: Vec<Option<Solid>> =
            Solid::block(DVec3::new(0.0, 0.0, 4.0), DVec3::new(6.0, 3.0, 12.0)).shatter(&seeds);
        for x in [0.0, 5.7] {
            for k in 0..10 {
                let at = DVec3::new(x, 1.3, 0.4 * k as f64);
                cut.push(Some(Solid::block(at, at + DVec3::new(0.3, 0.3, 0.4))));
            }
        }
        cut.push(Some(Solid::block(DVec3::new(-50.0, -50.0, -5.0), DVec3::new(50.0, 50.0, 0.0))));
        let glue = seams(&cut);
        let last = cut.len() - 1;
        let all: Vec<Body> = cut
            .into_iter()
            .enumerate()
            .map(|(i, s)| Body {
                solid: s.unwrap(),
                density: if i == last { 0.0 } else { 2400.0 },
                velocity: DVec3::ZERO,
                spin: DVec3::ZERO,
            })
            .collect();
        let mut w =
            World::new(&all, &glue, Settings { strength, shear: strength, ..Default::default() }, 1.0 / 24.0).unwrap();
        w.rest(2).unwrap();
        for (i, g) in glue.iter().enumerate() {
            if g.a.max(g.b) as usize == last && g.center.x > 3.0 {
                w.cut(i);
            }
        }
        w
    }
    #[test]
    fn stresses_are_right_on_one_leg_and_in_the_air() {
        let mut w = on_one_leg(1e12);
        for _ in 0..2 {
            w.advance().unwrap();
            let e = w.check(0);
            assert!(e < 1e-3, "{e}");
        }
        let feet: Vec<usize> = (0..w.step.bonds as usize)
            .filter(|b| {
                let g = World::view::<Glue>(&w.b["glue"])[*b];
                w.holds(*b)
                    && [g.a, g.b].iter().any(|p| World::view::<[[f32; 4]; 2]>(&w.b["own"])[*p as usize][0][3] == 0.0)
            })
            .collect();
        for b in feet {
            w.cut(b);
        }
        for _ in 0..2 {
            w.advance().unwrap();
            let e = w.check(0);
            assert!(e < 1e-3, "{e}");
        }
    }
    #[test]
    fn breaking_repeats_exactly() {
        let go = || {
            let mut w = on_one_leg(2e5);
            let mut broke = vec![];
            for _ in 0..24 {
                w.advance().unwrap();
                broke.extend(w.breaks());
            }
            (w.centers(), broke)
        };
        let (a, b) = (go(), go());
        assert!(a.1.len() > 20, "{}", a.1.len());
        assert!(a == b, "two runs differ");
    }
    /// cargo test --release -p stoked-sim rigid::tests::bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench() {
        for n in [20_000, 110_000] {
            let mut w = World::new(&rubble(n), &[], Settings::default(), 1.0 / 24.0).unwrap();
            for _ in 0..48 {
                w.advance().unwrap();
            }
            let (t, g) = (std::time::Instant::now(), w.seconds);
            for _ in 0..12 {
                w.advance().unwrap();
            }
            println!(
                "{n}: {:.2} ms a step, {:.2} on the GPU, {:?}",
                t.elapsed().as_secs_f64() * 1e3 / 48.0,
                (w.seconds - g) * 1e3 / 48.0,
                w.stats
            );
            w.profile = Some(HashMap::new());
            w.advance().unwrap();
            let mut p: Vec<_> = w.profile.take().unwrap().into_iter().collect();
            p.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (s, c)) in p.iter().take(12) {
                println!("  {k:<10} {:7.3} ms a step, {} runs", s * 1e3 / 4.0, c / 4);
            }
        }
    }
}
