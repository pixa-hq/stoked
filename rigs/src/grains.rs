//! The `grains` step: sand, snow, mud and soil from the objects of a Blender scene.
use crate::{
    field::{Bed, Body, Field, Spot3},
    steps::{Event, matching},
};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use stoked_core::math::Same;
use stoked_core::{
    DVec3, Diagnostic,
    rng::{hash_name, uniform_by},
    scene::{Object, Pose, Scene},
    time::Clock,
};
use stoked_sim::{
    grains::{Grains, Matter, SOURCE, Seat, Settings, Solid, distances},
    grains_program::Hooks,
};

fn half() -> f64 {
    0.5
}
fn brown() -> [f64; 3] {
    [0.42, 0.33, 0.22]
}
/// Where grains come from.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Closed objects to turn into grains. They are not drawn any more.
    pub of: Vec<String>,
    /// A material by name, or one like it: {"like": "soil", "bond": 500}.
    pub is: serde_json::Value,
    /// Speed they start with, m/s, along the axes of the object.
    #[serde(default)]
    pub speed: DVec3,
    /// Keep coming, from the first of these frames to the last, as fast as `speed` carries them out. Otherwise the
    /// objects are filled once, at the first frame.
    #[serde(default)]
    pub pour: Option<[i32; 2]>,
    /// Share of light the grains reflect.
    #[serde(default = "brown")]
    pub color: [f64; 3],
    /// The same below its dry crust, if it is moist inside, and how deep that crust goes, meters.
    #[serde(default)]
    pub inside: Option<[f64; 3]>,
    #[serde(default = "crust")]
    pub crust: f64,
    /// How far it must be sheared until its dry skin has rubbed off and it shows `inside`: 0.3 is a slip by a third of
    /// its own width. Left out, a grain keeps its color.
    #[serde(default)]
    pub wears: Option<f64>,
    /// Share of its bond the crust has left: below 1 it runs off first and the inside follows.
    #[serde(default = "one")]
    pub dry: f64,
    /// Over how many meters from its surface inward the source thins out to nothing: a stream with a frayed edge. 0 is
    /// a sharp one.
    #[serde(default)]
    pub soft: f64,
    /// It has lain long: it bears its own weight from the start and costs nothing until something comes near, however
    /// wide it is. Snow does if this is left out, unless it pours or moves.
    #[serde(default)]
    pub settled: Option<bool>,
    /// How many times as strong its top is, down to `crust` meters: a crisp skin that breaks into plates.
    #[serde(default = "one")]
    pub crisp: f64,
}
fn crust() -> f64 {
    0.1
}
fn one() -> f64 {
    1.0
}
/// How much a surface rubs, and once something slides on it (`grip` again if left out).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rub {
    pub grip: f64,
    #[serde(default)]
    pub slip: Option<f64>,
}

/// The `heap` step: snow, sand or soil that falls and piles up.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Heap {
    pub from: BTreeMap<String, Source>,
    /// Width of a grid cell, meters; grains start half of that apart.
    pub cell: f64,
    /// The box they stay in; whatever leaves it is gone. Left out, it is laid around what moves through a source that
    /// has lain long.
    #[serde(default)]
    pub min: DVec3,
    #[serde(default)]
    pub size: DVec3,
    /// What they land on and are pushed by: object paths. Everything but gas-proof decoration (`stoked_ignore`) if
    /// left out.
    #[serde(default)]
    pub on: Option<Vec<String>>,
    /// How much those surfaces rub.
    #[serde(default = "half")]
    pub grip: f64,
    /// How well some of what moves holds the snow that sticks to it, by object path, against something stiff and
    /// rough, which is 1. Cloth that moves holds less: a coat 5 mm thick on a fold 2 cm round is stretched by a tenth,
    /// and snow breaks at less than a hundredth.
    #[serde(default)]
    pub holds: BTreeMap<String, f64>,
    /// The same once something slides, below `grip`: a load that holds and then goes all at once.
    #[serde(default)]
    pub slip: Option<f64>,
    /// Some of what moves rubs otherwise than the rest, by object path: a steel bed that soil slides out of, onto
    /// ground on which it does not slide.
    #[serde(default)]
    pub rubs: BTreeMap<String, Rub>,
    /// Speed of a push through the heap, m/s: more is stiffer and slower. Worked out from the size of the heap if left
    /// out.
    #[serde(default)]
    pub sound: Option<f64>,
    /// The hardest that something presses on it, Pa: what strengthens as it packs must be stiff enough for that. Left
    /// out, it is the weight of the heap itself, and where something moves in it at least 40 kPa, a person on one
    /// foot.
    #[serde(default)]
    pub load: Option<f64>,
    /// Program with `emit` and `push`, and the values it sees as P.name.
    #[serde(default)]
    pub program: Option<String>,
    #[serde(default)]
    pub controls: BTreeMap<String, f64>,
    /// Dust given off into gas steps by loose, fast grains and by those that land, 0 for none.
    #[serde(default)]
    pub dust: f64,
    /// Fine powder that grains torn apart at speed leave hanging in the air: 1 is about natural for dry snow, 0 is
    /// none. It makes its own gas step.
    #[serde(default)]
    pub powder: f64,
}

/// A grain material: a name, or a name with some of its numbers changed. `at` is where the shot has it, for errors.
pub fn matter(v: &serde_json::Value, at: &str) -> Result<Matter, Diagnostic> {
    let named = |n: &str| {
        Matter::named(n)
            .ok_or_else(|| Diagnostic::error("NO_MATERIAL", at, format!("no grain material {n}")).with(Matter::NAMES))
    };
    match v {
        serde_json::Value::String(n) => named(n),
        serde_json::Value::Object(o) => {
            let mut all = serde_json::to_value(match o.get("like") {
                Some(serde_json::Value::String(n)) => named(n)?,
                None => Matter::default(),
                _ => return Err(Diagnostic::error("BAD_SHOT", at, "`like` must be the name of a material")),
            })
            .unwrap();
            for (k, x) in o {
                if k != "like" {
                    all[k] = x.clone();
                }
            }
            let m: Matter = serde_json::from_value(all)
                .map_err(|e| Diagnostic::error("BAD_SHOT", at, stoked_core::diag::plainly("", &e)))?;
            if !(m.density > 0.0
                && (0.0..80.0).contains(&m.angle)
                && (0.0..80.0).contains(&m.flowing)
                && m.bond >= 0.0
                && m.brittle > 0.0
                && (0.0..=1.0).contains(&m.uneven)
                && m.lump > 0.0
                && (0.0..=100.0).contains(&m.blocks)
                && m.cap >= 0.0
                && m.thick >= 0.0
                && (0.0..=1.0).contains(&m.spread)
                && m.grain > 0.0
                && m.drag >= 0.0
                && m.cling >= 0.0
                && (0.0..=1.0).contains(&m.settle)
                && (0.0..=1.0).contains(&m.pieces)
                && m.toss >= 0.0
                && (0.0..=10.0).contains(&m.packs)
                && (0.0..=0.95).contains(&m.flat)
                && (0.0..=m.grain).contains(&m.fine))
            {
                return Err(Diagnostic::error("BAD_SHOT", at, "a value of the material is out of range"));
            }
            Ok(m)
        }
        _ => Err(Diagnostic::error(
            "BAD_SHOT",
            at,
            "`is` is a material's name, or an object with `like` and what differs",
        )),
    }
}

/// Grains of one frame, as saved: 16 bits for each part of the place within the box.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Saved {
    pub p: [u16; 3],
    pub v: [half::f16; 3],
    pub id: u32,
    pub kind: u8,
    pub dense: u8,
    pub harm: u8,
    /// 1: it flies as a piece of its own.
    pub free: u8,
}
/// A simulated heap: its frames are on disk, read when drawn.
pub struct Pile {
    pub folder: PathBuf,
    pub first: i32,
    pub last: i32,
    pub min: DVec3,
    pub size: DVec3,
    /// Between grains when packed, meters.
    pub gap: f64,
    /// Seconds in a frame.
    pub span: f64,
    pub colors: Vec<[[f64; 3]; 2]>,
    /// How deep the dry crust of each material goes, meters.
    pub crust: Vec<f64>,
    /// The shear that rubs its dry skin off; infinite if nothing does.
    pub wears: Vec<f64>,
    pub grain: Vec<f64>,
    /// Optical depth of a meter of it as it lies: 1.5 times the share of space its grains fill, over their width.
    pub hides: Vec<f64>,
    /// How lumpy each material looks when it lies: near 0 for dry sand, 1 for clods.
    pub rough: Vec<f64>,
    /// Where each grain was when it came, so that its look can stick to it.
    /// And how far below its source's top.
    pub home: Vec<[f32; 4]>,
    /// Objects that became grains.
    pub gone: Vec<String>,
    /// What lies in a field that wakes only where it is touched; it is drawn as snow is.
    pub field: Option<Lying>,
    /// How much fine powder it leaves in the air, and what a cubic meter of it weighs, kg.
    pub powder: f64,
    pub density: f64,
}
/// The parts of a field that stay the same or change once.
pub struct Lying {
    pub beds: Vec<Bed>,
    /// Width of a chunk of it, meters.
    pub wide: f64,
    /// Chunks that became grains, and at which frame.
    pub made: HashMap<Spot3, i32>,
    /// Grains at rest outside the files of the frames: from which frame on, and until which.
    pub rest: Vec<Resting>,
    pub look: Look,
    pub shape: crate::snow::Shape,
}
/// How a material that lets light in looks.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// How far light goes before it has turned around, meters, as it lies.
    pub deep: f64,
    /// Width of its largest crumbs and its finest, meters.
    pub grain: [f64; 2],
    /// How flat they are.
    pub flat: f64,
    /// Weight as it lies and of a crumb, kg/m3.
    pub density: f64,
}
/// A grain that lies still from one frame until before another.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resting {
    pub grain: Saved,
    pub from: i32,
    pub to: i32,
}
impl Pile {
    /// All grains there at `frame`.
    pub fn load(&self, frame: i32) -> Result<Vec<Saved>, Diagnostic> {
        let mut out = self.live(frame)?;
        if let Some(l) = &self.field {
            out.par_extend(l.rest.par_iter().filter(|r| (r.from..r.to).contains(&frame)).map(|r| r.grain));
        }
        Ok(out)
    }
    /// Without those that lie still in a field.
    pub fn live(&self, frame: i32) -> Result<Vec<Saved>, Diagnostic> {
        let path = self.folder.join(format!("{frame:04}"));
        let bad = |e: String| Diagnostic::error("BAD_FILE", path.display().to_string(), e);
        let mut f = std::fs::File::open(&path).map_err(|e| bad(e.to_string()))?;
        let n = f.metadata().map_err(|e| bad(e.to_string()))?.len() as usize / size_of::<Saved>();
        let mut out = vec![Saved::default(); n];
        // SAFETY: `Saved` is plain numbers without padding.
        f.read_exact(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * size_of::<Saved>()) })
            .map_err(|e| bad(e.to_string()))?;
        Ok(out)
    }
    /// The gas step that carries its powder, laid around all places where any is given off.
    pub fn airborne(&self, events: &[Event]) -> Option<crate::gas::Effect> {
        if self.powder <= 0.0 {
            return None;
        }
        let [lo, hi] = events
            .iter()
            .filter(|e| e.what.area > 0.0 && e.what.bond == u32::MAX)
            .map(|e| DVec3::from(e.what.p.map(f64::from)))
            .filter(|p| p.cmpge(self.min).all() && p.cmple(self.min + self.size).all())
            .fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], p| [a.min(p), b.max(p)]);
        if lo.x > hi.x {
            return None;
        }
        let (lo, hi) = (lo - DVec3::new(0.4, 0.4, 0.1), hi + DVec3::new(0.4, 0.4, 0.3));
        let size = hi - lo;
        // Finer than some two million cells of motion shows no more.
        let cell = (self.gap * 3.2).max((size.element_product() / 16e6).cbrt_());
        // Five parts in a thousand of what tears, in flakes of 0.06 mm: each kilogram hides 27 square meters. The share
        // is judged by eye, not measured.
        let much = self.powder * 0.005 * self.density * self.gap * 27.0 / 10.0;
        let header = serde_json::json!({"min": lo.to_array(), "size": size.to_array(), "open": [true, true, true, true, false, true], "cell": cell, "ratio": 2, "steps": 2, "curl": 0.25, "wisps": 0.4,
            "smoke_color": self.colors[0][0].map(|c| c.powf_(0.3)), "forward": 0.6, "controls": {"much": much, "fades": 4.0, "falls": 0.3}});
        Some(crate::gas::Effect {
            header: serde_json::from_value(header).expect("a header the engine wrote"),
            code: include_str!("airborne.metal").into(),
            file: "powder.metal".into(),
        })
    }
    /// Where a saved grain is, in meters.
    pub fn place(&self, s: &Saved) -> DVec3 {
        self.min + self.size * DVec3::from(s.p.map(|x| x as f64 / 65535.0))
    }
}

/// Strength of a grain against its fellows, in lumps about `lump` wide.
fn vary(m: &Matter, seed: u64, p: DVec3, gap: f64) -> f32 {
    let noise = |p: DVec3, k: u64| {
        let b = p.floor();
        let f = p - b;
        let f = f * f * (3.0 - 2.0 * f);
        (0..8u64)
            .map(|c| {
                let o = DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64);
                let q = (b + o).as_i64vec3();
                let w = (0..3).map(|a| if o[a] > 0.0 { f[a] } else { 1.0 - f[a] }).product::<f64>();
                w * (2.0
                    * uniform_by(
                        (q.x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            ^ (q.y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                            ^ (q.z as u64).wrapping_mul(0x1656_67b1_9e37_79f9),
                        seed ^ k,
                    )
                    - 1.0)
            })
            .sum::<f64>()
    };
    if m.uneven <= 0.0 {
        return 1.0;
    }
    let even =
        (1.0 + 1.6 * m.uneven * (0.65 * noise(p / m.lump, 1) + 0.35 * noise(p / m.lump * 2.3, 2))).clamp(0.02, 3.0);
    if m.blocks > 0.0 { (even.powf_(0.4) * crate::field::seams(p, m.blocks, seed, gap)) as f32 } else { even as f32 }
}

/// Places half a cell apart in a closed object, in its own space, each shifted a little. The number says which place it
/// is.
struct Places {
    soft: f64,
    gap: f64,
    origin: DVec3,
    n: [usize; 3],
    dist: Vec<f32>,
    seed: u64,
    loose: f64,
}
impl Places {
    fn new(o: &Object, gap: f64, pours: bool, soft: f64, at: &str) -> Result<Self, Diagnostic> {
        let [lo, hi] = o.points.iter().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], p| [a.min(*p), b.max(*p)]);
        let (n, origin) = (((hi - lo) / gap).to_array().map(|x| x.ceil() as usize + 5), lo - 2.0 * gap);
        if n.iter().product::<usize>() > 400_000_000 {
            return Err(Diagnostic::error(
                "TOO_BIG",
                at,
                format!("{} holds too many grains; use a larger cell", o.path),
            ));
        }
        Ok(Self {
            soft,
            gap,
            origin,
            n,
            dist: distances(&o.points, &o.triangles, n, gap, origin),
            seed: hash_name(&o.path),
            loose: if pours { 1.2 } else { 0.6 },
        })
    }
    fn holds(&self, p: DVec3) -> bool {
        let c = ((p - self.origin) / self.gap).round();
        (0..3).all(|a| c[a] >= 0.0 && c[a] < self.n[a] as f64)
            && self.dist[(c.z as usize * self.n[1] + c.y as usize) * self.n[0] + c.x as usize] < 0.0
    }
    /// How far `up` one may go from `p` before leaving the object, up to `far`.
    fn below(&self, p: DVec3, up: DVec3, far: f64) -> f64 {
        let mut k = 0.0;
        while k < far && self.holds(p + up * k) {
            k += self.gap * 0.5;
        }
        k
    }
    /// Whether a place is filled: near a soft edge only some are. What moves through the source at `v` has edges only
    /// beside its way.
    fn filled(&self, p: DVec3, v: DVec3, id: u64) -> bool {
        if self.soft <= 0.0 {
            return true;
        }
        let ways: Vec<DVec3> = if v.length() > 0.0 {
            let a = v.normalize().any_orthonormal_vector();
            let b = v.normalize().cross(a);
            (0..12)
                .map(|k| {
                    let t = k as f64 * std::f64::consts::TAU / 12.0;
                    a * t.cos_() + b * t.sin_()
                })
                .collect()
        } else {
            (0..27)
                .filter(|k| *k != 13)
                .map(|k| DVec3::new((k % 3) as f64 - 1.0, (k / 3 % 3) as f64 - 1.0, (k / 9) as f64 - 1.0).normalize())
                .collect()
        };
        let t = ways.iter().map(|w| self.below(p, *w, self.soft)).fold(self.soft, f64::min) / self.soft;
        uniform_by(id, self.seed ^ 37) < t * t * (3.0 - 2.0 * t)
    }
    fn shift(&self, id: u64) -> DVec3 {
        (DVec3::new(uniform_by(id, self.seed), uniform_by(id, self.seed ^ 11), uniform_by(id, self.seed ^ 23)) - 0.5)
            * self.loose
            * self.gap
    }
    fn all(&self) -> impl Iterator<Item = DVec3> + '_ {
        self.dist
            .iter()
            .enumerate()
            .filter(|(_, d)| **d < 0.0)
            .map(|(i, _)| {
                self.origin
                    + DVec3::new(
                        (i % self.n[0]) as f64,
                        (i / self.n[0] % self.n[1]) as f64,
                        (i / (self.n[0] * self.n[1])) as f64,
                    ) * self.gap
                    + self.shift(i as u64)
            })
            .enumerate()
            .filter(|(i, p)| self.filled(*p, DVec3::ZERO, *i as u64))
            .map(|x| x.1)
    }
    /// What crosses into the object while a stream of places moves through it at `v`, from `t0` to `t1` seconds: where,
    /// and at which share of that time.
    fn entering(&self, v: DVec3, t0: f64, t1: f64) -> Vec<(DVec3, f64)> {
        let parts = ((v.length() * (t1 - t0) / self.gap * 2.0).ceil() as usize).max(1);
        let mut out = vec![];
        let hi = self.origin + DVec3::from(self.n.map(|x| x as f64)) * self.gap;
        for k in 0..parts {
            let (a, b) = (t0 + (t1 - t0) * k as f64 / parts as f64, t0 + (t1 - t0) * (k + 1) as f64 / parts as f64);
            // Places now inside that were outside a moment ago.
            let (lo, hi) = (
                ((self.origin - v * b) / self.gap).floor().as_i64vec3(),
                ((hi - v * b) / self.gap).ceil().as_i64vec3(),
            );
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let id = (x as u64 & 0x1f_ffff) | (y as u64 & 0x1f_ffff) << 21 | (z as u64) << 42;
                        let p = DVec3::new(x as f64, y as f64, z as f64) * self.gap + self.shift(id);
                        if self.holds(p + v * b) && !self.holds(p + v * a) && self.filled(p + v * b, v, id) {
                            out.push((p + v * b, (b - t0) / (t1 - t0)));
                        }
                    }
                }
            }
        }
        out
    }
}

fn cache() -> PathBuf {
    crate::cache("grains").unwrap_or_else(|| std::env::temp_dir().join("grains"))
}

impl Heap {
    /// Finds settings that cannot work. `name` is the step's, for the error.
    pub fn check(&self, name: &str) -> Result<(), Diagnostic> {
        let bad = |m: &str| Err(Diagnostic::error("BAD_SHOT", format!("steps/{name}"), m));
        if self.from.is_empty() {
            return bad("name at least one source in `from`");
        }
        if !(self.cell > 0.0
            && self.size.min_element() >= 0.0
            && (self.size == DVec3::ZERO || self.size.min_element() > 0.0))
        {
            return bad("cell and size must be positive");
        }
        if self.load.is_some_and(|l| !(0.0..=1e8).contains(&l)) {
            return bad("load is a pressure in pascals, from 0 to 1e8");
        }
        if self.sound.is_some_and(|s| !(s > 0.0 && s < 5000.0))
            || !(self.grip >= 0.0)
            || !(0.0..=100.0).contains(&self.powder)
            || self.slip.is_some_and(|s| !(s >= 0.0))
        {
            return bad("sound, grip, slip or powder is out of range");
        }
        if self.rubs.values().any(|r| !(r.grip >= 0.0 && r.slip.is_none_or(|s| s >= 0.0))) {
            return Err(Diagnostic::error("BAD_SHOT", format!("steps/{name}/rubs"), "grip and slip are 0 or more"));
        }
        for (k, s) in &self.from {
            matter(&s.is, &format!("steps/{name}/from/{k}/is"))?;
            if !(s.crisp > 0.0 && s.crisp <= 50.0) {
                return bad("crisp must be above 0 and at most 50: how many times as strong the top is");
            }
            if s.settled == Some(true) && (s.pour.is_some() || s.speed != DVec3::ZERO) {
                return bad("what is settled lies still: leave out `pour` and `speed`, or set `settled` to false");
            }
            if !(s.crust > 0.0 && (0.0..=1.0).contains(&s.dry)) {
                return bad("crust must be above 0, dry from 0 to 1");
            }
            if s.wears.is_some_and(|w| !(w > 0.0 && w <= 1.0)) {
                return bad("wears is a shear above 0, at most 1");
            }
            if s.wears.is_some() && s.inside.is_none() {
                return bad("wears needs `inside`: the color that comes out");
            }
            if s.pour.is_some() && s.speed.length() < 1e-3 {
                return bad("what pours needs a speed");
            }
        }
        Ok(())
    }

    /// Simulate up to frame `last`, or read what an earlier run saved. `rubble`: places in the scene of the pieces of
    /// rigid steps.
    pub fn run(
        &self,
        name: &str,
        folder: &Path,
        scene: &mut Scene,
        rubble: &HashSet<usize>,
        last: i32,
    ) -> Result<(Pile, serde_json::Value, Vec<Event>, Vec<String>), Diagnostic> {
        self.run_in(&cache(), name, folder, scene, rubble, last)
    }
    /// The same with the folder that keeps finished runs: a test has one of its own, without changing the environment
    /// under the tests beside it.
    fn run_in(
        &self,
        kept: &Path,
        name: &str,
        folder: &Path,
        scene: &mut Scene,
        rubble: &HashSet<usize>,
        last: i32,
    ) -> Result<(Pile, serde_json::Value, Vec<Event>, Vec<String>), Diagnostic> {
        let start = std::time::Instant::now();
        let at = |k: &str| format!("steps/{name}/{k}");
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let span = clock.frame_seconds();
        let kinds: Vec<Matter> =
            self.from.iter().map(|(k, s)| matter(&s.is, &at(&format!("from/{k}/is")))).collect::<Result<_, _>>()?;
        let sources: Vec<Vec<usize>> = self
            .from
            .iter()
            .map(|(k, s)| matching(scene, &s.of, &at(&format!("from/{k}/of"))))
            .collect::<Result<_, _>>()?;
        let gone: HashSet<usize> = sources.iter().flatten().copied().collect();
        let solids: Vec<usize> = match &self.on {
            Some(on) => matching(scene, on, &at("on"))?,
            None => (0..scene.objects.len()).filter(|i| !scene.objects[*i].ghost || rubble.contains(i)).collect(),
        }
        .into_iter()
        .filter(|i| !gone.contains(i))
        .collect();
        let program = match &self.program {
            Some(p) => {
                let f = folder.join(p);
                Some(
                    std::fs::read_to_string(&f)
                        .map_err(|e| Diagnostic::error("BAD_FILE", f.display().to_string(), e.to_string()))?,
                )
            }
            None => None,
        };
        let settled: Vec<bool> = self
            .from
            .values()
            .zip(&sources)
            .zip(&kinds)
            .map(|((s, o), k)| {
                s.settled.unwrap_or(
                    k.cap > 0.0
                        && k.density < 900.0
                        && s.pour.is_none()
                        && s.speed == DVec3::ZERO
                        && s.soft == 0.0
                        && o.iter().all(|i| scene.objects[*i].poses.len() == 1 && scene.objects[*i].shapes.is_empty()),
                )
            })
            .collect();
        for ((s, o), k) in settled.iter().zip(&sources).zip(self.from.keys()) {
            if let Some(i) =
                o.iter().find(|i| *s && (scene.objects[**i].poses.len() > 1 || !scene.objects[**i].shapes.is_empty()))
            {
                return Err(Diagnostic::error(
                    "BAD_SHOT",
                    at(&format!("from/{k}")),
                    format!("{} moves, so it cannot have lain long: set `settled` to false", scene.objects[*i].path),
                ));
            }
        }
        let (min, size) = if self.size == DVec3::ZERO {
            self.around(name, scene, &sources, &settled, &solids, scene.frames[1])?
        } else {
            (self.min, self.size)
        };
        let gap = self.cell / 2.0;
        let mut beds = vec![];
        for (k, ((s, objects), from)) in settled.iter().zip(&sources).zip(self.from.values()).enumerate() {
            if *s {
                for i in objects {
                    let o = &scene.objects[*i];
                    beds.push(Bed {
                        body: Body::new(
                            o.points.iter().map(|p| o.poses[0].point(*p)).collect(),
                            &o.triangles,
                            3.0 * gap,
                            &o.path,
                        )?,
                        kind: k as u32,
                        matter: kinds[k],
                        seed: hash_name(&o.path),
                        crust: from.crust,
                        crisp: from.crisp,
                    });
                }
            }
        }
        Body::join(&mut beds);
        // How deep the heap may get decides how stiff it must be not to sag under its own weight.
        let mut deep = sources
            .iter()
            .zip(&settled)
            .filter(|x| !x.1)
            .flat_map(|x| x.0)
            .map(|i| {
                let o = &scene.objects[*i];
                let z: Vec<f64> = o.points.iter().map(|p| o.poses[0].point(*p).z).collect();
                z.iter().fold(f64::MIN, |a, b| a.max(*b)) - z.iter().fold(f64::MAX, |a, b| a.min(*b))
            })
            .fold(0.05, f64::max);
        // A field may climb a hill: there it is the snow above any one spot that counts.
        for b in &beds {
            let [lo, hi] = b.body.bounds().map(|p| p.clamp(min, min + size));
            for k in 0..1600 {
                let t = DVec3::new((k % 40) as f64 + 0.5, (k / 40) as f64 + 0.5, 0.0) / 40.0;
                let p = lo + (hi - lo) * t;
                let c = b.body.plumb(p.x, p.y);
                deep = c.chunks_exact(2).map(|c| c[1].min(min.z + size.z) - c[0].max(min.z)).fold(deep, f64::max);
            }
        }
        let weight = kinds.iter().map(|k| k.density).fold(0.0, f64::max) * 9.81 * deep;
        let stirred = solids.iter().any(|i| scene.objects[*i].poses.len() > 1);
        let (load, whence) = match self.load {
            Some(l) => (l, "the shot"),
            None if stirred && weight < 40e3 => (40e3, "a guess: a person on one foot"),
            None => (weight, "the weight of the heap"),
        };
        let sound = self.sound.unwrap_or_else(|| {
            ((2.0 * 9.81 * deep).sqrt() * 9.0)
                .max(12.0)
                .max(kinds.iter().map(|k| k.least_sound(load)).fold(0.0, f64::max))
        });
        let settings = Settings { min, size, cell: self.cell, sound, slip: self.slip, ..Default::default() };

        let mut key = blake3::Hasher::new();
        key.update(SOURCE.as_bytes());
        key.update(b"3");
        if settled.contains(&true) {
            key.update(include_str!("field.rs").as_bytes());
        }
        // Colors change nothing that is saved.
        let mut plain = self.clone();
        for s in plain.from.values_mut() {
            s.color = [0.0; 3];
            s.inside = s.inside.map(|_| [0.0; 3]);
            s.wears = None;
        }
        if plain.powder > 0.0 {
            plain.powder = 1.0;
        }
        // What was saved before there was `rubs` and `wears` still counts.
        let plain = format!("{plain:?}").replace(", rubs: {}", "").replace(", wears: None", "");
        key.update(format!("{plain} {kinds:?} {settings:?} {:?} {:?}", scene.fps, scene.frames).as_bytes());
        key.update(program.as_deref().unwrap_or("").as_bytes());
        for i in
            gone.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().chain(solids.iter().copied())
        {
            let o = &scene.objects[i];
            key.update(o.path.as_bytes());
            for p in &o.points {
                for x in p.to_array() {
                    key.update(&x.to_le_bytes());
                }
            }
            for t in o.triangles.iter().flatten() {
                key.update(&t.to_le_bytes());
            }
            for p in &o.poses {
                for x in p.p.to_array().into_iter().chain(p.q.to_array()) {
                    key.update(&x.to_le_bytes());
                }
            }
        }
        let place = kept.join(&key.finalize().to_hex()[..32]);
        let mut pile = Pile {
            folder: place.clone(),
            first: scene.frames[0],
            last,
            min,
            size,
            gap,
            span,
            colors: self.from.values().map(|s| [s.color, s.inside.unwrap_or(s.color)]).collect(),
            crust: self.from.values().map(|s| s.crust).collect(),
            wears: self.from.values().map(|s| s.wears.unwrap_or(f64::INFINITY)).collect(),
            grain: kinds.iter().map(|k| k.grain).collect(),
            hides: kinds.iter().map(|k| 1.5 * (k.density / k.solid).min(1.0) / k.grain.max(1e-5)).collect(),
            rough: kinds
                .iter()
                .map(|k| (k.grain / gap * 2.0).max(if k.bond > 0.0 { k.uneven } else { 0.0 }).clamp(0.05, 1.0))
                .collect(),
            home: vec![],
            gone: gone.iter().map(|i| scene.objects[*i].path.clone()).collect(),
            field: None,
            powder: self.powder,
            density: kinds.iter().map(|k| k.density).fold(0.0, f64::max),
        };
        let look = kinds.iter().zip(&settled).find(|x| *x.1).map(|(k, _)| Look {
            deep: if k.solid < 1000.0 { 0.45 / k.density } else { 0.0 },
            grain: [k.grain, if k.fine > 0.0 { k.fine } else { k.grain }],
            flat: k.flat,
            density: k.density,
        });
        let wide = self.cell * crate::field::CHUNK as f64;
        let done = |scene: &mut Scene| {
            let mut i = 0;
            scene.objects.retain(|_| {
                i += 1;
                !gone.contains(&(i - 1))
            });
        };
        if let Some((home, events, mut report)) = Self::saved(&place, last) {
            pile.home = home;
            if let Some(look) = look {
                let (made, rest) = Self::lying(&place)?;
                pile.field = Some(Lying { beds, wide, made, rest, look, shape: Default::default() });
            }
            done(scene);
            report["saved"] = true.into();
            report["cache"] = place.display().to_string().into();
            return Ok((pile, report, events, vec![]));
        }
        let mut says = stoked_core::progress::Progress::new(format!("{name}: grains"));
        let io = |e: std::io::Error| Diagnostic::error("BAD_FILE", place.display().to_string(), e.to_string());
        let part = place.with_extension(std::process::id().to_string());
        std::fs::create_dir_all(&part).map_err(io)?;

        let mut g = Grains::new(settings, &kinds)?;
        if let Some(code) = &program {
            let names: Vec<&str> = self.controls.keys().map(|k| k.as_str()).collect();
            let mut h = Hooks::compile(&g, code, &names)?;
            for (to, v) in h.values.iter_mut().zip(self.controls.values()) {
                *to = *v as f32;
            }
            h.frame_seconds = span;
            g.hooks = Some(h);
        }
        let (still, moving): (Vec<usize>, Vec<usize>) =
            solids.iter().partition(|i| scene.objects[**i].poses.len() == 1);
        g.set_still(
            &still
                .iter()
                .map(|i| {
                    let o = &scene.objects[*i];
                    (o.points.iter().map(|p| o.poses[0].point(*p)).collect(), o.triangles.as_slice())
                })
                .collect::<Vec<_>>(),
            self.grip,
        );
        let shapes: Vec<(Solid, f64)> = moving
            .iter()
            .map(|i| (Solid::new(&scene.objects[*i].points, &scene.objects[*i].triangles, self.cell), self.grip))
            .collect();
        g.set_movers(&shapes)?;
        let mut hold = vec![1.0; moving.len()];
        for (what, x) in &self.holds {
            if !(0.0..=1.0).contains(x) {
                return Err(Diagnostic::error("BAD_SHOT", format!("steps/{name}/holds"), "a share from 0 to 1"));
            }
            for i in matching(scene, std::slice::from_ref(what), &format!("steps/{name}/holds"))? {
                if let Some(k) = moving.iter().position(|m| *m == i) {
                    hold[k] = *x;
                }
            }
        }
        g.set_holds(&hold);
        let mut rub = vec![(self.grip, self.slip); moving.len()];
        for (what, r) in &self.rubs {
            for i in matching(scene, std::slice::from_ref(what), &at("rubs"))? {
                // What stands still is one surface to the solver.
                if still.contains(&i) {
                    return Err(Diagnostic::error(
                        "BAD_SHOT",
                        at("rubs"),
                        format!(
                            "{} does not move: `rubs` is for what moves; all that stands still rubs as the step's `grip` and `slip` say",
                            scene.objects[i].path
                        ),
                    ));
                }
                if let Some(k) = moving.iter().position(|m| *m == i) {
                    rub[k] = (r.grip, r.slip);
                }
            }
        }
        g.set_rubs(&rub);
        let mut field = if beds.is_empty() { None } else { Some(Field::new(beds, &g)) };
        let places: Vec<Vec<Places>> = sources
            .iter()
            .zip(self.from.values())
            .zip(&settled)
            .map(|((s, from), lies)| {
                s.iter()
                    .filter(|_| !*lies)
                    .map(|i| Places::new(&scene.objects[*i], gap, from.pour.is_some(), from.soft, name))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let pose = |i: usize, f: f64| scene.objects[i].pose(&clock, clock.seconds(f));
        let (mut warnings, mut fastest, mut left, mut steps, mut gpu, mut home, mut most) =
            (vec![], 0f64, 0, 0, 0.0, vec![], 0);
        // A frame that is done is saved, and its dust found, while the GPU works on the next. The next waits until the
        // one before is done, so no more than two lists are in memory.
        let (hand, frames) = std::sync::mpsc::sync_channel::<(i32, stoked_sim::News)>(0);
        let keeper = {
            let (heap, part, first) = (self.clone(), part.clone(), scene.frames[0]);
            std::thread::spawn(move || {
                let (mut speeds, mut events) = (vec![], vec![]);
                for (f, news) in frames {
                    let now = news.grains();
                    heap.keep(&part, f, &now, min, size)?;
                    if (heap.dust > 0.0 || heap.powder > 0.0) && f > first {
                        heap.shed(f, &now, gap, &mut speeds, &mut events);
                    }
                }
                Ok::<_, std::io::Error>(events)
            })
        };
        for f in scene.frames[0]..=last {
            says.at((f - scene.frames[0]) as usize, (last - scene.frames[0] + 1) as usize);
            // Frame `f` shows the moment it begins; the first one shows everything where it starts.
            if f > scene.frames[0] {
                if let Some(l) = &mut field {
                    l.wake(&mut g, f, span, &shapes, &mut home, |m, s| pose(moving[m], f as f64 - 1.0 + s))?;
                }
                let r = g.advance(span, |m, s| pose(moving[m], f as f64 - 1.0 + s))?;
                fastest = fastest.max(r.fastest);
                left += r.left;
                steps += r.steps;
                gpu += r.seconds;
            }
            if let Some(h) = &mut g.hooks {
                h.frame = f as f64;
            }
            let (mut seats, mut deep) = (vec![], vec![]);
            let there: Vec<Pose> = moving.iter().map(|m| pose(*m, f as f64)).collect();
            for (k, ((s, objects), places)) in self.from.values().zip(&sources).zip(&places).enumerate() {
                for (i, all) in objects.iter().zip(places) {
                    let mut put = |at: Pose, local: DVec3, rest: DVec3, late: f64| {
                        let p = at.point(local);
                        let v = at.q * s.speed + scene.objects[*i].velocity(&clock, clock.seconds(f as f64 + late), p);
                        if g.free(p) && !shapes.iter().zip(&there).any(|((s, _), at)| s.holds(at.local(p))) {
                            let below = if s.inside.is_some() || s.dry < 1.0 {
                                all.below(local, at.q.inverse() * DVec3::Z, s.crust * 3.0)
                            } else {
                                0.0
                            };
                            let firm = if s.dry < 1.0 {
                                s.dry + (1.0 - s.dry) * (below / s.crust - 0.5).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            seats.push(Seat {
                                p,
                                v,
                                kind: k as u32,
                                vary: vary(&kinds[k], all.seed, rest, gap) * firm as f32,
                                late: late as f32,
                            });
                            deep.push(below as f32);
                        }
                    };
                    match s.pour {
                        None => {
                            if f == scene.frames[0] {
                                for p in all.all() {
                                    put(pose(*i, f as f64), p, p, 0.0);
                                }
                            }
                        }
                        Some([a, b]) => {
                            if (a..=b).contains(&f) {
                                let t = (f - a) as f64 * span;
                                for (p, late) in all.entering(s.speed, t, t + span) {
                                    put(pose(*i, f as f64 + late), p, p - s.speed * (t + late * span), late);
                                }
                            }
                        }
                    }
                }
            }
            if f == scene.frames[0]
                && field.is_none()
                && seats.is_empty()
                && self.from.values().all(|s| s.pour.is_none())
            {
                return Err(Diagnostic::error(
                    "EMPTY",
                    format!("steps/{name}/from"),
                    "the sources hold no grains: are they closed, wider than a cell and clear of solid things?",
                ));
            }
            home.extend(seats.iter().zip(&deep).map(|(s, d)| [s.p.x as f32, s.p.y as f32, s.p.z as f32, *d]));
            if g.len() + seats.len() > 40_000_000 {
                return Err(Diagnostic::error(
                    "TOO_MANY",
                    format!("steps/{name}"),
                    "more than 40 million grains; use a larger cell",
                ));
            }
            g.add(&seats, span)?;
            let now = g.told()?;
            #[cfg(test)]
            {
                let same = |a: &stoked_sim::grains::Grain| {
                    (
                        a.p.map(f32::to_bits),
                        a.v.map(f32::to_bits),
                        a.id,
                        a.kind,
                        a.dense.to_bits(),
                        a.harm.to_bits(),
                        a.free,
                    )
                };
                let (old, now) = (g.grains(), now.grains());
                assert!(
                    old.len() == now.len() && old.iter().zip(&now).all(|(a, b)| same(a) == same(b)),
                    "grains came down changed"
                );
            }
            most = most.max(now.len());
            // It takes no more only if it failed: why, it says below.
            if hand.send((f, now)).is_err() {
                break;
            }
        }
        drop(hand);
        let events = keeper.join().unwrap_or_else(|e| std::panic::resume_unwind(e)).map_err(|e| {
            let _ = std::fs::remove_dir_all(&part);
            io(e)
        })?;
        if left > 0 {
            warnings.push(format!("{name}: {left} grains left the box"));
        }
        let mut report = serde_json::json!({"grains": most, "sound": (sound * 10.0).round() / 10.0, "load_kpa": (load / 100.0).round() / 10.0, "load_from": if self.sound.is_some() { "not used: the shot names `sound`" } else { whence }, "steps_a_frame": steps / (last - scene.frames[0]).max(1) as usize, "fastest_mps": (fastest * 10.0).round() / 10.0, "left": left, "gpu_seconds": (gpu * 10.0).round() / 10.0, "seconds": (start.elapsed().as_secs_f64() * 10.0).round() / 10.0});
        if let Some(l) = &field {
            if l.edge {
                warnings.push(format!("{name}: snow or soil stirred near the rim of the box, where it holds still; make `size` larger, or leave out `min` and `size`"));
            }
            let mut out: Vec<u8> = (l.made.len() as u64).to_le_bytes().to_vec();
            let mut made: Vec<_> = l.made.iter().collect();
            made.sort();
            for (c, f) in made {
                for x in c.iter().chain([f]) {
                    out.extend(x.to_le_bytes());
                }
            }
            let kept: Vec<Resting> = l
                .rest
                .par_iter()
                .filter(|r| r.1 < r.2)
                .map(|(w, a, b)| Resting {
                    grain: Saved {
                        p: [0, 1, 2].map(|k| {
                            ((w.spot.x[k] as f64 * self.cell / size[k]).clamp(0.0, 1.0) * 65535.0).round() as u16
                        }),
                        v: Default::default(),
                        id: w.spot.id,
                        kind: w.traits.kind as u8,
                        dense: (w.traits.dense * 128.0).clamp(0.0, 255.0) as u8,
                        harm: (w.state.harm * 255.0).clamp(0.0, 255.0) as u8,
                        free: 0,
                    },
                    from: *a,
                    to: *b,
                })
                .collect();
            // SAFETY: plain numbers without padding.
            out.extend(unsafe { std::slice::from_raw_parts(kept.as_ptr().cast::<u8>(), size_of_val(kept.as_slice())) });
            std::fs::write(part.join("field"), out).map_err(io)?;
            report["touched"] = serde_json::json!(home.len());
            report["box"] = serde_json::json!({"min": min.to_array(), "size": size.to_array()});
        }
        if let Some(p) = g.profile.take() {
            for (k, (s, n)) in p {
                eprintln!("  {k:<14}{:9.1} ms {n:6} runs", s * 1e3);
            }
        }
        let mut head = serde_json::json!({"last": last, "report": report, "home": home.len(), "events": events.len(), "warnings": warnings}).to_string().into_bytes();
        head.push(b'\n');
        for x in home.iter().flatten() {
            head.extend(x.to_le_bytes());
        }
        for e in &events {
            let e: &Event = e;
            for x in [e.frame as f32].into_iter().chain(e.what.p).chain(e.what.v).chain([e.what.area]) {
                head.extend(x.to_le_bytes());
            }
        }
        std::fs::File::create(part.join("about")).and_then(|mut f| f.write_all(&head)).map_err(io)?;
        let _ = std::fs::remove_dir_all(&place);
        std::fs::rename(&part, &place).map_err(io)?;
        Self::tidy(kept);
        pile.home = home;
        if let (Some(l), Some(look)) = (field, look) {
            let (made, rest) = Self::lying(&place)?;
            pile.field = Some(Lying { beds: l.beds, wide, made, rest, look, shape: Default::default() });
        }
        done(scene);
        report["cache"] = place.display().to_string().into();
        Ok((pile, report, events, warnings))
    }

    /// What a run saved of its field.
    fn lying(place: &Path) -> Result<(HashMap<Spot3, i32>, Vec<Resting>), Diagnostic> {
        let path = place.join("field");
        let bad = |e: &dyn ToString| Diagnostic::error("BAD_FILE", path.display().to_string(), e.to_string());
        let all = std::fs::read(&path).map_err(|e| bad(&e))?;
        let n = all
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| bad(&"cut short"))?;
        let body = all.get(8 + n * 16..).ok_or_else(|| bad(&"cut short"))?;
        let int = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap());
        let made = all[8..8 + n * 16]
            .chunks_exact(16)
            .map(|b| ([int(&b[..4]), int(&b[4..8]), int(&b[8..12])], int(&b[12..])))
            .collect();
        // SAFETY: `Resting` is plain numbers, and every pattern of bits is one.
        Ok((
            made,
            body.par_chunks_exact(size_of::<Resting>())
                .map(|b| unsafe { std::ptr::read_unaligned(b.as_ptr().cast::<Resting>()) })
                .collect(),
        ))
    }
    /// A box around everything that moves through what lies, with room beside it and for what is thrown up.
    fn around(
        &self,
        name: &str,
        scene: &Scene,
        sources: &[Vec<usize>],
        settled: &[bool],
        solids: &[usize],
        last: i32,
    ) -> Result<(DVec3, DVec3), Diagnostic> {
        let at = format!("steps/{name}");
        let bounds = |i: usize, f: Option<i32>| {
            let o = &scene.objects[i];
            let clock = Clock { fps: scene.fps, start: scene.frames[0] };
            let p = f.map_or(o.poses[0], |f| o.pose(&clock, clock.seconds(f as f64)));
            o.points.iter().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], x| {
                let x = p.point(*x);
                [a.min(x), b.max(x)]
            })
        };
        let join = |[a, b]: [DVec3; 2], [c, d]: [DVec3; 2]| [a.min(c), b.max(d)];
        let none = [DVec3::INFINITY, DVec3::NEG_INFINITY];
        if !settled.iter().all(|s| *s) {
            return Err(Diagnostic::error(
                "BAD_SHOT",
                at,
                "give `min` and `size`, the box the grains stay in: it can only be left out if everything in `from` has lain long (`settled`)",
            ));
        }
        let lies = sources.iter().flatten().map(|i| bounds(*i, None)).fold(none, join);
        let moves = solids
            .iter()
            .filter(|i| scene.objects[**i].poses.len() > 1)
            .flat_map(|i| (scene.frames[0]..=last).step_by(2).chain([last]).map(|f| bounds(*i, Some(f))))
            .filter(|[a, b]| a.cmple(lies[1]).all() && b.cmpge(lies[0]).all())
            .fold(none, join);
        if moves[0].x > moves[1].x {
            return Err(Diagnostic::error(
                "BAD_SHOT",
                at,
                "nothing that moves in `on` touches what lies, so there is nothing to simulate; or give `min` and `size`",
            ));
        }
        let edge = self.cell * 10.0;
        let mut a = moves[0] - 0.45;
        let mut b = moves[1] + 0.45;
        a.z = lies[0].z - edge;
        b.z = lies[1].z + 0.9;
        Ok((a, b - a))
    }

    /// One frame's file.
    fn keep(
        &self,
        part: &Path,
        f: i32,
        now: &[stoked_sim::grains::Grain],
        min: DVec3,
        size: DVec3,
    ) -> std::io::Result<()> {
        let small: Vec<Saved> = now
            .par_iter()
            .map(|g| Saved {
                p: [0, 1, 2].map(|a| (((g.p[a] as f64 - min[a]) / size[a]).clamp(0.0, 1.0) * 65535.0).round() as u16),
                v: g.v.map(half::f16::from_f32),
                id: g.id,
                kind: g.kind as u8,
                dense: (g.dense * 128.0).clamp(0.0, 255.0) as u8,
                harm: (g.harm * 255.0).clamp(0.0, 255.0) as u8,
                free: g.free as u8,
            })
            .collect();
        // SAFETY: plain numbers without padding.
        std::fs::write(part.join(format!("{f:04}")), unsafe {
            std::slice::from_raw_parts(small.as_ptr().cast::<u8>(), size_of_val(small.as_slice()))
        })
    }
    /// Dust from loose, fast grains: those of each patch a few cells wide act as one.
    fn shed(
        &self,
        frame: i32,
        now: &[stoked_sim::grains::Grain],
        gap: f64,
        before: &mut Vec<f32>,
        events: &mut Vec<Event>,
    ) {
        if self.dust <= 0.0 {
            return self.tear(frame, now, gap, events);
        }
        let wide = (self.cell * 4.0) as f32;
        let mut patches: BTreeMap<[i32; 3], ([f32; 7], u32)> = BTreeMap::new();
        for g in now {
            let speed = g.v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let k = g.id as usize;
            if before.len() <= k {
                before.resize(k + 1, 0.0);
            }
            let stopped = before[k] - speed;
            before[k] = speed;
            let loose =
                (1.0 - g.dense).max(0.0) * (speed - 0.3).clamp(0.0, 8.0) + 2.0 * (stopped - 0.8).clamp(0.0, 8.0);
            if loose <= 0.02 {
                continue;
            }
            let e = patches.entry(g.p.map(|x| (x / wide).floor() as i32)).or_default();
            for a in 0..3 {
                e.0[a] += g.p[a] * loose;
                e.0[a + 3] += g.v[a] * loose;
            }
            e.0[6] += loose;
            e.1 += 1;
        }
        for (p, _) in patches.values() {
            let w = p[6];
            events.push(Event {
                frame,
                gas: 0.0,
                energy: 0.0,
                what: stoked_sim::rigid::Break {
                    bond: u32::MAX,
                    p: [p[0] / w, p[1] / w, p[2] / w],
                    v: [p[3] / w, p[4] / w, p[5] / w],
                    area: w * (gap * gap) as f32 * self.dust as f32,
                },
            });
        }
    }

    /// Powder from grains that are torn apart: what counts is how fast they part from each other, so a lump in flight
    /// or snow that rides along on a boot gives none.
    fn tear(&self, frame: i32, now: &[stoked_sim::grains::Grain], gap: f64, events: &mut Vec<Event>) {
        let wide = (self.cell * 2.0) as f32;
        let mut patches: BTreeMap<[i32; 3], ([f32; 7], f32)> = BTreeMap::new();
        for g in now.iter().filter(|g| g.dense < 1.0 && g.v.iter().any(|v| v.abs() > 0.1)) {
            let w = 1.0 - g.dense.max(0.0);
            let e = patches.entry(g.p.map(|x| (x / wide).floor() as i32)).or_default();
            for a in 0..3 {
                e.0[a] += g.p[a] * w;
                e.0[a + 3] += g.v[a] * w;
                e.1 += g.v[a] * g.v[a] * w;
            }
            e.0[6] += w;
        }
        for (p, square) in patches.values() {
            let w = p[6];
            let v: [f32; 3] = std::array::from_fn(|a| p[a + 3] / w);
            let apart = (square / w - v.iter().map(|v| v * v).sum::<f32>()).max(0.0).sqrt() - 0.1;
            if apart <= 0.0 {
                continue;
            }
            events.push(Event {
                frame,
                gas: 0.0,
                energy: 0.0,
                what: stoked_sim::rigid::Break {
                    bond: u32::MAX,
                    p: std::array::from_fn(|a| p[a] / w),
                    v,
                    area: 4.0 * w * apart * (gap * gap) as f32,
                },
            });
        }
    }

    #[allow(clippy::type_complexity)]
    fn saved(place: &Path, last: i32) -> Option<(Vec<[f32; 4]>, Vec<Event>, serde_json::Value)> {
        let all = std::fs::read(place.join("about")).ok()?;
        let cut = all.iter().position(|b| *b == b'\n')?;
        let head: serde_json::Value = serde_json::from_slice(&all[..cut]).ok()?;
        let (n, e) = (head["home"].as_u64()? as usize, head["events"].as_u64()? as usize);
        let body = &all[cut + 1..];
        if (head["last"].as_i64()? as i32) < last || body.len() != n * 16 + e * 32 {
            return None;
        }
        let x: Vec<f32> = body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        // Used just now: keep it longer.
        let _ = std::fs::File::open(place.join("about")).and_then(|f| f.set_modified(std::time::SystemTime::now()));
        Some((
            x[..n * 4].chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect(),
            x[n * 4..]
                .chunks_exact(8)
                .map(|c| Event {
                    frame: c[0] as i32,
                    gas: 0.0,
                    energy: 0.0,
                    what: stoked_sim::rigid::Break {
                        bond: u32::MAX,
                        p: [c[1], c[2], c[3]],
                        v: [c[4], c[5], c[6]],
                        area: c[7],
                    },
                })
                .collect(),
            head["report"].clone(),
        ))
    }
    /// Keep the newest 30 GB of heaps this tool saved, and whatever was used in the last two hours: another run may be
    /// reading it.
    fn tidy(kept: &Path) {
        let size = |d: &Path| {
            std::fs::read_dir(d)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|f| f.metadata().ok())
                .map(|m| m.len())
                .sum::<u64>()
        };
        let mut all: Vec<_> = std::fs::read_dir(kept)
            .into_iter()
            .flatten()
            .flatten()
            .map(|d| d.path())
            .filter_map(|p| Some((std::fs::metadata(p.join("about")).ok()?.modified().ok()?, p)))
            .collect();
        all.sort_by_key(|f| std::cmp::Reverse(f.0));
        let mut sum = 0;
        for (used, p) in all {
            sum += size(&p);
            if sum > 30 << 30 && used.elapsed().is_ok_and(|t| t.as_secs() > 7200) {
                let _ = std::fs::remove_dir_all(p);
            }
        }
    }
}
#[cfg(test)]
#[path = "grains_tests.rs"]
mod tests;
