//! The `cloth` step: cloth, rope and soft solids among the objects of the scene.
use crate::{
    gas::{Effect, Run},
    steps::{Made, matching},
};
use glam::Vec3;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use stoked_core::{
    DQuat, DVec3, Diagnostic,
    math::Same,
    scene::{Bvh, Pose, Scene},
    time::Clock,
};
use stoked_sim::{
    soft::{More, Part, Pin, Scenery, Settings, Shape, Stuff, Touch, World},
    soft_mesh::{Tie, fill, finer, middle},
};

/// Share left by the solves of a frame from which on a warning says so.
const SHOWS: f64 = 0.05;
/// Ready-made materials, by name.
const MATERIALS: &str = include_str!("materials.json");

/// What sort of thing it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Cloth,
    Rope,
    Solid,
}

/// A material: units depend on the kind, see docs/cloth.md. Whatever is left out comes from the one named in `like`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub like: Option<String>,
    pub kind: Option<Kind>,
    pub weight: Option<f64>,
    pub stretch: Option<f64>,
    pub poisson: Option<f64>,
    pub bend: Option<f64>,
    pub thickness: Option<f64>,
    pub damp: Option<f64>,
    pub damp_bend: Option<f64>,
    pub drag: Option<f64>,
    pub skin: Option<f64>,
    pub tear: Option<f64>,
    /// Share of the air before it that passes through in a hundredth of a second, 0 to 1, for `holds_gas`.
    pub porous: Option<f64>,
    /// Width of the stiff seam along the open edges of cloth, meters.
    pub hem: Option<f64>,
    /// Radius of the fold at which cloth gets twice as hard to fold on, meters.
    pub crease: Option<f64>,
    /// Radius below which a fold, or a bend of rope, does not spring back all the way, meters; and seconds it takes to
    /// set.
    pub sets: Option<f64>,
    pub sets_in: Option<f64>,
    /// Longest side of the pieces it is simulated in, meters; the mesh as it is if left out. Solids and ropes need
    /// one.
    pub size: Option<f64>,
    /// Meters per second at the start.
    pub velocity: Option<DVec3>,
}

/// Hold every point within `within` meters of `near`, as the scene stands in its first frame.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hold {
    pub near: DVec3,
    pub within: f64,
    /// What to hold; all of the step's objects if left out.
    #[serde(default)]
    pub of: Vec<String>,
    /// Object it is held to and moves with; held in place if left out.
    #[serde(default)]
    pub to: Option<String>,
    /// Frame at which it lets go.
    #[serde(default)]
    pub until: Option<i32>,
}

/// Air that blows on cloth.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wind {
    /// Meters per second.
    #[serde(default)]
    pub speed: DVec3,
    /// Unevenness, as a share of the speed, in swirls `size` meters wide.
    #[serde(default)]
    pub gust: f64,
    #[serde(default = "one")]
    pub size: f64,
    /// A gas step whose moving air blows on this too.
    #[serde(default)]
    pub from: Option<String>,
    /// How strongly the air follows the cloth: 0 to 0.3; more is not stable. Flags wave because of it.
    #[serde(default = "cling")]
    pub cling: f64,
}

impl Default for Wind {
    fn default() -> Self {
        Self { speed: DVec3::ZERO, gust: 0.0, size: one(), from: None, cling: cling() }
    }
}
fn one() -> f64 {
    1.0
}
fn cling() -> f64 {
    0.2
}
fn grip() -> f64 {
    0.4
}
fn steps() -> usize {
    8
}
fn newton() -> usize {
    2
}
fn rounds() -> usize {
    16
}
fn grips() -> bool {
    true
}
/// The `cloth` step as the shot has it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cloth {
    /// What each object is made of, by path, which may end in `*`: {"/Set/Flag": {"like": "nylon"}}.
    pub of: BTreeMap<String, Material>,
    /// Finer objects that ride on simulated cloth, which itself is then not drawn: {"/Set/Flag": "/Set/Flag cage"}.
    /// They follow its curves, not its corners.
    #[serde(default)]
    pub wear: BTreeMap<String, String>,
    /// Objects these run into, still or moving; every other one passes through.
    #[serde(default)]
    pub on: Vec<String>,
    #[serde(default)]
    pub hold: Vec<Hold>,
    #[serde(default)]
    pub wind: Wind,
    /// Points of different objects closer than this at the start are sewn together, meters.
    #[serde(default)]
    pub sew: f64,
    #[serde(default = "grip")]
    pub friction: f64,
    /// What lies on something and is pulled at less than `friction` can hold stays where it is; with `false` it creeps
    /// on, 2 cm a second at worst.
    #[serde(default = "grips")]
    pub grips: bool,
    /// The gas steps after this one meet the cloth as a wall that moves and lets through as much as its material is
    /// `porous`.
    #[serde(default)]
    pub holds_gas: bool,
    /// Frames simulated before the first one, with the scene standing still.
    #[serde(default)]
    pub before: usize,
    /// Steps per frame, corrections in each, and rounds of solving in each of those. More is stiffer and slower.
    #[serde(default = "steps")]
    pub steps: usize,
    #[serde(default = "newton")]
    pub newton: usize,
    #[serde(default = "rounds")]
    pub rounds: usize,
}

impl Material {
    /// Itself, with what it leaves out filled in from the material it is like.
    fn whole(&self, at: &str) -> Result<(Kind, Stuff, Self), Diagnostic> {
        let all: BTreeMap<String, Material> = serde_json::from_str(MATERIALS).expect("materials.json");
        let name = self.like.clone().unwrap_or_else(|| {
            match self.kind.unwrap_or_default() {
                Kind::Cloth => "cotton",
                Kind::Rope => "rope",
                Kind::Solid => "soft rubber",
            }
            .into()
        });
        let base = all.get(&name).ok_or_else(|| {
            Diagnostic::error("NO_MATERIAL", at, format!("no material called {name}")).with(all.keys())
        })?;
        let d = Stuff::default();
        let pick = |f: fn(&Material) -> Option<f64>, or: f64| f(self).or(f(base)).unwrap_or(or);
        let kind = base.kind.unwrap_or_default();
        if self.kind.is_some_and(|k| k != kind) {
            return Err(Diagnostic::error("BAD_MATERIAL", at, format!("{name} is not that kind"))
                .with(all.iter().filter(|m| m.1.kind == self.kind).map(|m| m.0)));
        }
        let s = Stuff {
            weight: pick(|m| m.weight, d.weight),
            stretch: pick(|m| m.stretch, d.stretch),
            poisson: pick(|m| m.poisson, d.poisson),
            bend: pick(|m| m.bend, d.bend),
            thickness: pick(|m| m.thickness, d.thickness),
            damp: pick(|m| m.damp, d.damp),
            damp_bend: pick(|m| m.damp_bend, d.damp_bend),
            drag: pick(|m| m.drag, d.drag),
            skin: pick(|m| m.skin, d.skin),
            tear: pick(|m| m.tear, f64::INFINITY),
            hem: pick(|m| m.hem, 0.0),
            crease: pick(|m| m.crease, 0.0),
            sets: pick(|m| m.sets, 0.0),
            sets_in: pick(|m| m.sets_in, 0.0),
        };
        if !(s.weight > 0.0
            && s.stretch > 0.0
            && (0.0..0.5).contains(&s.poisson)
            && s.bend >= 0.0
            && s.thickness > 0.0
            && s.damp >= 0.0
            && s.damp_bend >= 0.0
            && s.drag >= 0.0
            && s.skin >= 0.0
            && s.tear > 0.0
            && s.hem >= 0.0
            && s.crease >= 0.0
            && s.sets >= 0.0
            && s.sets_in >= 0.0)
            || self.size.is_some_and(|x| x <= 0.0)
        {
            return Err(Diagnostic::error(
                "BAD_MATERIAL",
                at,
                "weight, stretch, thickness, tear and size must be positive, poisson 0 to 0.499, the rest not negative",
            ));
        }
        let porous = pick(|m| m.porous, 0.05);
        if !(0.0..=1.0).contains(&porous) {
            return Err(Diagnostic::error("BAD_MATERIAL", at, "porous goes from 0, airtight, to 1, no hindrance"));
        }
        if kind == Kind::Solid && s.sets > 0.0 {
            return Err(Diagnostic::error("BAD_MATERIAL", at, "only cloth and rope can stay bent; leave `sets` out"));
        }
        if kind == Kind::Solid && s.tear.is_finite() {
            return Err(Diagnostic::error("BAD_MATERIAL", at, "solids cannot tear; leave `tear` out"));
        }
        Ok((kind, s, Self { porous: Some(porous), ..self.clone() }))
    }
}

/// How an object of the scene follows the simulated points, which start at `first`.
struct Follow {
    object: usize,
    first: usize,
    count: usize,
    kind: Kind,
    triangles: std::ops::Range<usize>,
    ties: Vec<Tie>,
    colors: Vec<[f32; 3]>,
    shapes: Vec<Vec<[f32; 3]>>,
    porous: f64,
}

/// Where a point of a finer mesh sits on a triangle: weights of its corners, and height above it.
struct Bind {
    triangle: u32,
    weight: [f32; 3],
    up: f32,
}

/// Points that ride on a mesh as if it were smoothly curved: Phong tessellation (Boubekeur and Alexa 2008).
fn ride(x: &[[f32; 3]], triangles: &[[u32; 3]], binds: &[Bind]) -> Vec<[f32; 3]> {
    let at = |i: u32| Vec3::from(x[i as usize]);
    let mut normals = vec![Vec3::ZERO; x.len()];
    for t in triangles {
        let n = (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0]));
        for i in t {
            normals[*i as usize] += n;
        }
    }
    for n in &mut normals {
        *n = n.normalize_or_zero();
    }
    binds
        .iter()
        .map(|b| {
            let t = triangles[b.triangle as usize];
            let sum = |f: &dyn Fn(u32) -> Vec3| (0..3).map(|k| f(t[k]) * b.weight[k]).sum::<Vec3>();
            let flat = sum(&at);
            let round = sum(&|i| {
                let n = normals[i as usize];
                flat - n * (flat - at(i)).dot(n)
            });
            (flat + (round - flat) * 0.75 + sum(&|i| normals[i as usize]).normalize_or_zero() * b.up).to_array()
        })
        .collect()
}

impl Cloth {
    /// Finds settings that cannot work.
    pub fn check(&self) -> Result<(), String> {
        if self.of.is_empty() {
            return Err("`of` names no object".into());
        }
        if !((1..=64).contains(&self.steps) && (1..=16).contains(&self.newton) && (1..=500).contains(&self.rounds)) {
            return Err("steps go from 1 to 64, newton to 16, rounds to 500".into());
        }
        if !(0.0..=0.3).contains(&self.wind.cling) {
            return Err("the wind's cling goes from 0 to 0.3".into());
        }
        if !(self.friction >= 0.0 && self.sew >= 0.0 && self.wind.gust >= 0.0 && self.wind.size > 0.0) {
            return Err("friction, sew and gust cannot be negative; the wind's size must be positive".into());
        }
        for (path, m) in &self.of {
            m.whole(path).map_err(|d| format!("{path}: {}", d.message))?;
        }
        Ok(())
    }

    /// Simulate up to frame `last`. `gas` finds a gas step by name.
    pub fn run(
        &self,
        name: &str,
        scene: &mut Scene,
        made: &mut Made,
        last: i32,
        gas: impl Fn(&str) -> Result<Effect, Diagnostic>,
    ) -> Result<(), Diagnostic> {
        let at = |k: &str| format!("steps/{name}/{k}");
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let (mut parts, mut follows, mut taken, mut rests): (Vec<Part>, Vec<Follow>, Vec<usize>, Vec<Vec<DVec3>>) =
            Default::default();
        let (mut first, mut triangle) = (0, 0);
        for (path, m) in &self.of {
            let (kind, stuff, m) = m.whole(&at(&format!("of/{path}")))?;
            for i in matching(scene, std::slice::from_ref(path), &at("of"))? {
                let o = &scene.objects[i];
                let bad = |why: String| Diagnostic::error("BAD_OBJECT", at("of"), format!("{}: {why}", o.path));
                if taken.contains(&i) {
                    return Err(bad("named twice".into()));
                }
                if !o.shapes.is_empty() {
                    return Err(bad("already bent by another step".into()));
                }
                taken.push(i);
                let p: Vec<DVec3> = o.points.iter().map(|p| o.poses[0].point(*p)).collect();
                let need = || m.size.ok_or_else(|| bad("needs a `size` for its pieces, in meters".into()));
                let mut colors = o.colors.clone();
                let (points, shape, ties, count) = match kind {
                    Kind::Cloth => {
                        let (points, tris) = match m.size {
                            Some(size) => finer(&p, &o.triangles, &mut colors, size).map_err(bad)?,
                            None => (p, o.triangles.clone()),
                        };
                        if tris.iter().any(|t| {
                            let [a, b, c] = t.map(|i| points[i as usize]);
                            (b - a).cross(c - a).length() < 1e-12
                        }) {
                            return Err(bad("has triangles without area".into()));
                        }
                        let mut used = vec![false; points.len()];
                        for i in tris.iter().flatten() {
                            used[*i as usize] = true;
                        }
                        if used.contains(&false) {
                            return Err(bad("has loose points that belong to no triangle".into()));
                        }
                        let n = tris.len();
                        (points, Shape::Sheet(tris), vec![], n)
                    }
                    Kind::Rope => {
                        let (line, _, ties) = middle(&p, &o.triangles, need()?).map_err(bad)?;
                        let n = line.len() - 1;
                        (line, Shape::Line((0..n as u32).map(|i| [i, i + 1]).collect()), ties, n)
                    }
                    Kind::Solid => {
                        let f = fill(&p, &o.triangles, need()?).map_err(bad)?;
                        let n = f.faces.len();
                        (f.points, Shape::Solid { tets: f.tets, faces: f.faces }, f.ties, n)
                    }
                };
                // Where a fold is one edge between two triangles, it bends no sharper than half a turn over their
                // width.
                if stuff.sets > 0.0 {
                    let long: Vec<f64> = match &shape {
                        Shape::Sheet(t) => t
                            .iter()
                            .flat_map(|t| {
                                (0..3).map(|k| points[t[k] as usize].distance(points[t[(k + 1) % 3] as usize]))
                            })
                            .collect(),
                        Shape::Line(e) => {
                            e.iter().map(|e| points[e[0] as usize].distance(points[e[1] as usize])).collect()
                        }
                        Shape::Solid { .. } => vec![],
                    };
                    let edge = long.iter().sum::<f64>() / long.len().max(1) as f64;
                    if edge > 2.0 * stuff.sets {
                        made.warnings.push(format!("{name}: {} is simulated in pieces of {edge:.3} m, too coarse to keep folds that set at {} m; give it a `size` of {} or less", o.path, stuff.sets, stuff.sets));
                    }
                }
                follows.push(Follow {
                    object: i,
                    first,
                    count: points.len(),
                    kind,
                    triangles: triangle..triangle + count,
                    ties,
                    colors,
                    shapes: vec![],
                    porous: m.porous.unwrap_or(0.0),
                });
                first += points.len();
                triangle += count;
                rests.push(points.clone());
                parts.push(Part { points, shape, stuff, velocity: m.velocity.unwrap_or_default() });
            }
        }
        let mut riders = vec![];
        for (path, cage) in &self.wear {
            let bad = |why: &str| Diagnostic::error("BAD_OBJECT", at("wear"), format!("{path} on {cage}: {why}"));
            let (i, k) = (
                matching(scene, std::slice::from_ref(path), &at("wear"))?,
                matching(scene, std::slice::from_ref(cage), &at("wear"))?,
            );
            let ([i], [k]) = (&i[..], &k[..]) else { return Err(bad("each must name one object")) };
            let Some(f) = follows.iter().position(|f| f.object == *k && f.kind == Kind::Cloth) else {
                return Err(bad("the second must be cloth of this step"));
            };
            if taken.contains(i) || !scene.objects[*i].shapes.is_empty() {
                return Err(bad("the first is already bent itself"));
            }
            if parts[f].stuff.tear.is_finite() {
                return Err(bad("cloth that can tear cannot carry another mesh yet"));
            }
            let Shape::Sheet(tris) = &parts[f].shape else { unreachable!() };
            let (o, rest, near) = (&scene.objects[*i], &rests[f], Bvh::build(&rests[f], tris));
            let size = rest.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
            let far = (size.1 - size.0).length() * 0.05;
            let binds = o
                .points
                .par_iter()
                .map(|p| {
                    let p = o.poses[0].point(*p);
                    near.closest(p, far).map(|h| {
                        let [a, b, c] = tris[h.triangle as usize].map(|v| rest[v as usize]);
                        let (n, d) = ((b - a).cross(c - a), p - a);
                        let nn = n.length_squared();
                        // Not cut off at the edges: a point a little outside keeps its place beside the cage.
                        let (v, w) = (d.cross(c - a).dot(n) / nn, (b - a).cross(d).dot(n) / nn);
                        Bind {
                            triangle: h.triangle,
                            weight: [1.0 - v - w, v, w].map(|x| x as f32),
                            up: (d.dot(n) / nn.sqrt()) as f32,
                        }
                    })
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| bad("they must lie on each other in the first frame"))?;
            riders.push((*i, *k, binds));
        }
        let things = if self.on.is_empty() { vec![] } else { matching(scene, &self.on, &at("on"))? };
        if let Some(i) = things.iter().find(|i| taken.contains(i) || !scene.objects[**i].shapes.is_empty()) {
            return Err(Diagnostic::error(
                "BAD_OBJECT",
                at("on"),
                format!("{} is soft; soft things of one step already feel each other", scene.objects[*i].path),
            ));
        }
        let through = crate::crossing::soft(&scene.objects, &taken, &things, self.sew);
        for c in through.iter().take(4) {
            made.warnings.push(format!("{name}: {}. Cloth that starts on both sides of a surface never comes free: move one of them in the set", crate::crossing::said(c)));
        }
        // Held things need their holder's motion even if nothing collides with it.
        let mut scenery: Vec<Scenery> = things
            .iter()
            .map(|i| {
                let o = &scene.objects[*i];
                Scenery { points: o.points.clone(), triangles: o.triangles.clone(), poses: o.poses.clone() }
            })
            .collect();
        let mut pins: Vec<Pin> = vec![];
        for h in &self.hold {
            let of = if h.of.is_empty() { taken.clone() } else { matching(scene, &h.of, &at("hold"))? };
            let to = match &h.to {
                None => None,
                Some(path) => {
                    let i = matching(scene, std::slice::from_ref(path), &at("hold"))?[0];
                    Some(things.iter().position(|t| *t == i).unwrap_or_else(|| {
                        scenery.push(Scenery {
                            points: vec![],
                            triangles: vec![],
                            poses: scene.objects[i].poses.clone(),
                        });
                        scenery.len() - 1
                    }))
                }
            };
            let until = h.until.map_or(usize::MAX, |f| (f - scene.frames[0]).max(0) as usize + self.before);
            let had = pins.len();
            for (f, rest) in follows.iter().zip(&rests).filter(|(f, _)| of.contains(&f.object)) {
                for (k, p) in rest.iter().enumerate() {
                    if p.distance(h.near) <= h.within && !pins.iter().any(|q| q.point as usize == f.first + k) {
                        pins.push(Pin { point: (f.first + k) as u32, to, until });
                    }
                }
            }
            if pins.len() == had {
                let near = follows
                    .iter()
                    .zip(&rests)
                    .filter(|(f, _)| of.contains(&f.object))
                    .flat_map(|x| x.1)
                    .map(|p| p.distance(h.near))
                    .fold(f64::INFINITY, f64::min);
                return Err(Diagnostic::error(
                    "NOTHING_HELD",
                    at("hold"),
                    format!("no free point within {} m of {}; the nearest is {near:.3} m away", h.within, h.near),
                ));
            }
        }
        let mut sewn = vec![];
        if self.sew > 0.0 {
            for (i, a) in rests.iter().enumerate() {
                for (j, b) in rests.iter().enumerate().skip(i + 1) {
                    for (k, p) in a.iter().enumerate() {
                        if let Some((l, _)) = b
                            .iter()
                            .enumerate()
                            .map(|(l, q)| (l, p.distance(*q)))
                            .filter(|x| x.1 <= self.sew)
                            .min_by(|x, y| x.1.total_cmp(&y.1))
                        {
                            sewn.push([(follows[i].first + k) as u32, (follows[j].first + l) as u32]);
                        }
                    }
                }
            }
        }
        let settings = Settings {
            friction: self.friction,
            grips: self.grips,
            steps: self.steps,
            newton: self.newton,
            rounds: self.rounds,
            wind: self.wind.speed,
            gust: self.wind.gust,
            gust_size: self.wind.size,
            before: self.before,
            cling: if self.wind.speed != DVec3::ZERO || self.wind.from.is_some() { self.wind.cling } else { 0.0 },
            ..Default::default()
        };
        let start = std::time::Instant::now();
        let mut world = World::new(&parts, &sewn, scenery, pins, settings, clock.frame_seconds())?;
        if std::env::var_os("STOKED_PROFILE").is_some() {
            world.profile = Some(Default::default());
        }
        let mut air = match &self.wind.from {
            Some(step) => Some(gas(step)?),
            None => None,
        };
        if let Some(e) = &mut air {
            e.header.cell *= e.header.ratio as f64;
            e.header.ratio = 1;
        } // only its motion matters here
        let mut air = match &air {
            Some(e) => Some(Run::new(scene, made, e)?),
            None => None,
        };
        let mut says = stoked_core::progress::Progress::new(format!(
            "{name}: {first} points of cloth{}",
            if air.is_some() { ", with the gas that blows on it" } else { "" }
        ));
        let frames_in_all = self.before + (last - scene.frames[0]).max(0) as usize;
        let mut crossed = 0;
        for k in 0..self.before {
            says.at(k, frames_in_all);
            world.advance()?;
            crossed = crossed.max(world.stats.crossed);
        }
        let mut frames = vec![world.points()];
        if let Some(a) = &mut air {
            a.at(scene.frames[0], false)?;
        }
        for f in scene.frames[0] + 1..=last {
            says.at(self.before + (f - scene.frames[0] - 1) as usize, frames_in_all);
            if let Some(a) = &mut air {
                a.at(f, false)?;
                let (g, v) = a.wind();
                world.blow(g.n, g.origin, DVec3::new(g.n[0] as f64, g.n[1] as f64, g.n[2] as f64) * g.h, &v)?;
            }
            world.advance()?;
            crossed = crossed.max(world.stats.crossed);
            frames.push(world.points());
        }
        drop(air);
        drop(says);
        let (s, count) = (world.stats, (last - scene.frames[0]).max(0) as usize + self.before);
        let round = |x: f64| (x * 100.0).round() / 100.0;
        made.report.insert(name.into(), serde_json::json!({"points": first, "scenery_points": things.iter().map(|i| scene.objects[*i].points.len()).sum::<usize>(), "seconds": round(start.elapsed().as_secs_f64()), "gpu_ms_a_frame": round(world.seconds * 1e3 / count.max(1) as f64),
            "fastest_mps": round(world.speeds().iter().map(|v| v.length()).fold(0.0, f64::max)), "torn": s.torn, "crossed": crossed, "dropped_contacts": s.lost, "held_back": s.held, "cut_short": s.cut, "unsolved": (s.share() * 1e4).round() / 1e4, "steps_a_frame": round(s.steps as f64 / count.max(1) as f64)}));
        // Where the solves left most to do, and what would help.
        if let Some(t) = world.told() {
            let parents = world.parents();
            let whose = |mut i: usize| {
                while parents[i] as usize != i {
                    i = parents[i] as usize;
                }
                follows
                    .iter()
                    .find(|f| (f.first..f.first + f.count).contains(&i))
                    .map(|f| scene.objects[f.object].path.clone())
            };
            let digits = |x: f64| {
                if x > 0.0 {
                    let k = 10f64.powi(2 - x.log10_().floor() as i32);
                    (x * k).round() / k
                } else {
                    0.0
                }
            };
            let (object, against) = (
                t.point.and_then(|p| whose(p as usize)),
                t.touches.and_then(|x| match x {
                    Touch::Thing(i) => things.get(i).map(|i| scene.objects[*i].path.clone()),
                    Touch::Soft(p) => whose(p as usize),
                }),
            );
            let more = match t.more(self.steps, self.rounds) {
                More::Enough => None,
                More::Rounds(n) => Some(if n <= 500 { format!("`rounds` {n}") } else { "`rounds` 500".into() }),
                More::Steps(n) => Some(if t.steps < 64 {
                    format!("`steps` {}", n.min(64))
                } else {
                    "less `stretch`, or a coarser mesh: `steps` end at 64".into()
                }),
            };
            let [linear, bent] = t.shares();
            let frame = scene.frames[0] + t.frame as i32 - self.before as i32;
            made.report.get_mut(name).expect("just put there")["solving"] = serde_json::json!({"worst_frame": frame, "left": digits(linear), "left_by_round": t.by_round().into_iter().map(digits).collect::<Vec<_>>(), "forces_changed": (t.first > 0.0).then(|| digits(bent)), "steps": t.steps, "at": t.at.to_array().map(|x| (x * 1e3).round() / 1e3), "object": object, "against": against, "try": more});
            if let (Some(more), true) = (&more, linear.max(bent) > SHOWS) {
                made.warnings.push(format!("{name}: the solves of frame {frame} ended {:.0}% short of the balance of forces, most of it on {} at {:.2}: try {more}", 100.0 * linear.max(bent), object.unwrap_or_default(), t.at));
            }
        }
        if !through.is_empty() {
            made.report.get_mut(name).expect("just put there")["crossing"] = through.into();
        }
        if crossed > 0 {
            made.warnings.push(format!(
                "{name}: {} edges ended up through a surface; try more `steps`, or a greater `thickness`",
                crossed
            ));
        }
        if s.lost > 0 {
            made.warnings.push(format!("{name}: {} contacts were dropped, because a part of the cloth had too many others around it; what they belong to was held back instead. A coarser mesh or a smaller `thickness` has fewer in reach", s.lost));
        }
        if s.cut > 0 {
            made.warnings.push(format!("{name}: the search for contacts ended {} times before a point was where it was meant to go, and the point stopped short; try more `steps`", s.cut));
        }
        if let Some(p) = world.profile.take() {
            let mut p: Vec<_> = p.into_iter().collect();
            p.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (s, c)) in p.iter().take(24) {
                eprintln!(
                    "  {k:<12}{:9.2} ms a frame {:5} runs",
                    s * 1e3 / count.max(1) as f64,
                    *c as usize / count.max(1)
                );
            }
        }
        // Points made by tearing were part of their parents until then.
        let (parents, n) = (world.parents(), world.len());
        for x in &mut frames {
            for i in x.len()..n {
                let p = x[parents[i] as usize];
                x.push(p);
            }
        }
        let triangles = world.triangles();
        let f32s = |p: DVec3| p.as_vec3().to_array();
        for mut f in follows {
            let o = &mut scene.objects[f.object];
            let range = f.first..f.first + f.count;
            if f.kind == Kind::Cloth {
                let mut mine: Vec<usize> = range.clone().collect();
                let root = |mut i: usize| {
                    while parents[i] as usize != i {
                        i = parents[i] as usize;
                    }
                    i
                };
                mine.extend((first..n).filter(|i| range.contains(&root(*i))));
                let spot = |i: u32| {
                    if (i as usize) < first {
                        i - f.first as u32
                    } else {
                        mine.binary_search(&(i as usize)).unwrap() as u32
                    }
                };
                o.triangles = triangles[f.triangles.clone()].iter().map(|t| t.map(spot)).collect();
                if !f.colors.is_empty() {
                    o.colors = mine.iter().map(|i| f.colors[root(*i) - f.first]).collect();
                }
                f.shapes = frames.iter().map(|x| mine.iter().map(|i| f32s(x[*i])).collect()).collect();
                if self.holds_gas {
                    made.sheets.push(crate::steps::Sheet {
                        triangles: o.triangles.clone(),
                        shapes: f.shapes.clone(),
                        porous: f.porous,
                    });
                }
            } else {
                f.shapes =
                    frames.iter().map(|x| f.ties.iter().map(|t| f32s(t.place(&x[range.clone()]))).collect()).collect();
            }
            o.points = f.shapes[0].iter().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
            o.poses = vec![Pose { p: DVec3::ZERO, q: DQuat::IDENTITY }];
            (o.shapes, o.ghost) = (f.shapes, true);
        }
        let mut worn: Vec<usize> = vec![];
        for (i, k, binds) in riders {
            let (cage, still) = (&scene.objects[k], vec![Pose { p: DVec3::ZERO, q: DQuat::IDENTITY }]);
            let shapes: Vec<Vec<[f32; 3]>> = cage.shapes.par_iter().map(|x| ride(x, &cage.triangles, &binds)).collect();
            let o = &mut scene.objects[i];
            o.points = shapes[0].iter().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
            (o.shapes, o.ghost, o.poses) = (shapes, true, still);
            worn.push(k);
        }
        let mut k = 0;
        scene.objects.retain(|_| {
            k += 1;
            !worn.contains(&(k - 1))
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use stoked_core::math::Same;

    fn grid(n: usize, wide: f64, z: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let at = |i: usize| wide * (i as f64 / n as f64 - 0.5);
        (
            (0..=n).flat_map(|j| (0..=n).map(move |i| [at(i), at(j), z])).collect(),
            (0..n * n)
                .flat_map(|k| {
                    let a = k / n * (n + 1) + k % n;
                    [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
                })
                .collect(),
        )
    }
    fn block(half: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        (
            (0..8).map(|i| [i & 1, i >> 1 & 1, i >> 2].map(|b| if b == 0 { -half } else { half })).collect(),
            [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
                .iter()
                .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
                .collect(),
        )
    }
    /// A sheet at 0.5 m over a block that rises 1 cm a frame, and a soft cube off to the side over nothing.
    fn scene() -> Scene {
        let ((p, t), (q, u), (f, g)) = (grid(20, 0.6, 0.5), block(0.1), grid(80, 0.6, 0.5));
        let still = json!([{"p": [0, 0, 0], "q": [0, 0, 0, 1]}]);
        let rise: Vec<_> =
            (0..13).map(|f| json!({"p": [0.0, 0.0, 0.2 + 0.01 * f as f64], "q": [0, 0, 0, 1]})).collect();
        serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 13], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
            {"path": "/Set/Sheet", "material": "m", "points": p, "triangles": t, "poses": still}, {"path": "/Set/Block", "material": "m", "points": q, "triangles": u, "poses": rise},
            {"path": "/Set/Cube", "material": "m", "points": q, "triangles": u, "poses": [{"p": [2, 0, 1], "q": [0, 0, 0, 1]}]}, {"path": "/Set/Cover", "material": "m", "points": f, "triangles": g, "poses": still}]})).unwrap()
    }
    fn play(step: serde_json::Value) -> Result<(Scene, Made), Diagnostic> {
        play_in(scene(), step)
    }
    fn play_in(mut s: Scene, step: serde_json::Value) -> Result<(Scene, Made), Diagnostic> {
        let mut made = Made::default();
        let c: Cloth = serde_json::from_value(step).unwrap();
        c.check().map_err(|e| Diagnostic::error("BAD", "step", e))?;
        c.run("test", &mut s, &mut made, 13, |n| Err(Diagnostic::error("NO_STEP", n, "no such step")))?;
        Ok((s, made))
    }

    /// The middle of the sheet lies in folds that still move after it has bounced, so one run says little: with the
    /// start shaken by a millimeter or less, 2 of 37 single runs came out more than 0.02 m too high (0.420 to 0.442,
    /// NVIDIA L40S). The median of five starts shaken by 0.01 mm counts. It guards against gross faults only: cloth 50
    /// mm thick or a block that stands still turn it red, a doubled thickness (under a millimeter) does not.
    #[test]
    fn a_sheet_lands_on_a_moving_block_and_a_soft_cube_falls() {
        let mut middles: Vec<f32> = (1..=5u32).map(|shake| {
            let mut scene = scene(); let mut r = shake.wrapping_mul(0x9e3779b9);
            for p in &mut scene.objects[0].points { r = r.wrapping_mul(1664525).wrapping_add(1013904223); p.z += 1e-5 * ((r >> 8) as f64 / 8388608.0 - 1.0); }
            let (s, made) = play_in(scene, json!({"of": {"/Set/Sheet": {"like": "cotton"}, "/Set/Cube": {"like": "soft rubber", "size": 0.1}}, "on": ["/Set/Block"]})).unwrap();
            let (sheet, cube) = (&s.objects[0], &s.objects[2]);
            assert_eq!((sheet.shapes.len(), cube.shapes.len(), sheet.shapes[12].len(), made.report["test"]["crossed"].as_u64()), (13, 13, 441, Some(0)));
            assert!(sheet.shapes[12][0][2] < 0.3);
            let fell = 1.0 - cube.shapes[12].iter().map(|p| p[2]).sum::<f32>() / 8.0; assert!((fell - 1.226).abs() < 0.08, "{fell}");
            sheet.shapes[12][220][2]
        }).collect();
        // Half a second of falling would be 1.2 m; the block's top is at 0.42 m by then.
        middles.sort_by(f32::total_cmp);
        println!("middles {middles:?}");
        assert!((middles[2] - 0.42).abs() < 0.02, "{middles:?}");
    }
    /// How high every point of a cotton sheet lies over a wider block, both still, once it has come to rest: in meters,
    /// lowest first.
    fn gaps(thickness: f64) -> Vec<f64> {
        let mut s = scene();
        let ((p, t), (q, u)) = (grid(20, 0.6, 0.402), block(0.4));
        let still = json!([{"p": [0, 0, 0], "q": [0, 0, 0, 1]}]);
        s.objects.truncate(2);
        s.frames[1] = 49;
        for (o, (points, triangles)) in s.objects.iter_mut().zip([(p, t), (q, u)]) {
            *o = serde_json::from_value(
                json!({"path": o.path, "material": "m", "points": points, "triangles": triangles, "poses": still}),
            )
            .unwrap();
        }
        let c: Cloth = serde_json::from_value(
            json!({"of": {"/Set/Sheet": {"like": "cotton", "thickness": thickness}}, "on": ["/Set/Block"]}),
        )
        .unwrap();
        c.run("test", &mut s, &mut Made::default(), 49, |n| Err(Diagnostic::error("NO_STEP", n, "no such step")))
            .unwrap();
        let shapes = &s.objects[0].shapes;
        let (last, before) = (&shapes[48], &shapes[47]);
        let moved = last
            .iter()
            .zip(before)
            .map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max))
            .fold(0.0, f32::max);
        let mut g: Vec<f64> = last.iter().map(|p| p[2] as f64 - 0.4).collect();
        g.sort_by(f64::total_cmp);
        println!(
            "{:.2} mm thick: {} points, gap {:.3} to {:.3} mm, middle {:.3}, moved {:.4} mm in the last frame",
            1e3 * thickness,
            g.len(),
            1e3 * g[0],
            1e3 * g[g.len() - 1],
            1e3 * g[g.len() / 2],
            1e3 * moved
        );
        assert!(moved < 2e-5, "it still moves: {moved}");
        g
    }
    /// Cloth at rest lies half its thickness over what carries it, less what its weight presses in: contacts are
    /// springs of m / dt^2 a point, so that is g dt^2, 0.27 mm with 8 steps a frame. Where edges meet several contacts
    /// share the weight, and it is less.
    #[test]
    fn a_sheet_at_rest_lies_half_its_thickness_over_a_block() {
        let (half, sunk) = (COTTON / 2.0, 9.81 * (1.0f64 / 24.0 / steps() as f64).powi_(2));
        let g = gaps(COTTON);
        assert!(
            g.len() == 441 && g[0] > half - sunk - 5e-5 && g[440] < half + 5e-5,
            "{:?} to {:?}, not {} to {half}",
            g[0],
            g[440],
            half - sunk
        );
    }
    const COTTON: f64 = 0.0015;
    #[test]
    fn a_corner_follows_its_holder_until_it_is_let_go() {
        let (s, made) = play(json!({"holds_gas": true, "of": {"/Set/Sheet": {"like": "silk"}}, "hold": [{"near": [-0.3, -0.3, 0.5], "within": 0.01, "to": "/Set/Block", "until": 7}]})).unwrap();
        assert!(
            made.sheets.len() == 1 && made.sheets[0].porous == 0.3 && made.sheets[0].shapes == s.objects[0].shapes,
            "the gas gets the sheet as it moved"
        );
        let z = |f: usize| s.objects[0].shapes[f][0][2];
        assert!((z(5) - 0.55).abs() < 1e-3, "{}", z(5));
        assert!(z(12) < 0.5, "{}", z(12));
    }
    #[test]
    fn a_fine_mesh_follows_the_curve_of_a_coarse_one() {
        // A coarse arc of 0.5 m radius, and points along it four times as dense.
        let arc = |a: f32| [0.5 * a.sin_(), 0.0, 0.5 * a.cos_()];
        let x: Vec<[f32; 3]> = (0..=8)
            .flat_map(|i| {
                [0.0f32, 1.0].map(|y| {
                    let p = arc(i as f32 * 0.2);
                    [p[0], y, p[2]]
                })
            })
            .collect();
        let tris: Vec<[u32; 3]> =
            (0..8u32).flat_map(|i| [[2 * i, 2 * i + 2, 2 * i + 1], [2 * i + 1, 2 * i + 2, 2 * i + 3]]).collect();
        let binds: Vec<Bind> = (4..12)
            .flat_map(|t| {
                [0.25f32, 0.5].map(|w| Bind { triangle: t, weight: [1.0 - 2.0 * w * 0.9, w * 0.9, w * 0.9], up: 0.0 })
            })
            .collect();
        let worst = |p: Vec<[f32; 3]>| p.iter().map(|p| (p[0].hypot_(p[2]) - 0.5).abs()).fold(0.0, f32::max);
        let flat = worst(
            binds
                .iter()
                .map(|b| {
                    let t = tris[b.triangle as usize];
                    std::array::from_fn(|c| (0..3).map(|k| x[t[k] as usize][c] * b.weight[k]).sum())
                })
                .collect(),
        );
        let got = worst(ride(&x, &tris, &binds));
        assert!(got < 0.4 * flat, "{got} {flat}");
        // Worn by a falling sheet, it lands with it, and the cage is gone.
        let (s, _) = play(json!({"of": {"/Set/Sheet": {"like": "cotton"}}, "on": ["/Set/Block"], "wear": {"/Set/Cover": "/Set/Sheet"}})).unwrap();
        assert!(s.objects.iter().all(|o| o.path != "/Set/Sheet"));
        let c = s.objects.iter().find(|o| o.path == "/Set/Cover").unwrap();
        let p = c.shapes[12][40 * 81 + 40];
        assert!((p[2] - 0.42).abs() < 0.02 && c.shapes.len() == 13, "{p:?}");
    }
    #[test]
    fn the_report_names_the_place_where_solving_fell_short() {
        // Six rounds are too few for stiff cloth hung up by a corner.
        let (_, made) = play(json!({"of": {"/Set/Sheet": {"like": "canvas", "stretch": 1e6}}, "on": ["/Set/Block"], "hold": [{"near": [-0.3, -0.3, 0.5], "within": 0.01}], "rounds": 1})).unwrap();
        let s = &made.report["test"]["solving"];
        println!("{s} {:?}", made.warnings);
        assert!(
            s["object"] == "/Set/Sheet"
                && s["left"].as_f64().unwrap() > 0.0
                && s["left_by_round"].as_array().unwrap().len() > 6
                && s["try"].as_str().unwrap().contains('`')
                && (2..=13).contains(&s["worst_frame"].as_i64().unwrap())
        );
    }
    #[test]
    fn a_mesh_too_coarse_for_its_folds_is_told() {
        let said = |of: serde_json::Value| {
            let (_, made) = play(json!({"of": {"/Set/Sheet": of}})).unwrap();
            made.warnings.iter().any(|w| w.contains("too coarse to keep folds"))
        };
        assert!(said(json!({"like": "foil"})) && !said(json!({"like": "foil", "size": 0.015})));
    }
    #[test]
    fn mistakes_are_named() {
        for (step, code) in [
            (json!({"of": {"/Set/Nothing": {}}}), None),
            (json!({"of": {"/Set/Sheet": {"like": "lead"}}}), Some("BAD")),
            (json!({"of": {"/Set/Cube": {"kind": "solid"}}}), Some("BAD_OBJECT")),
            (json!({"of": {"/Set/Sheet": {}}, "hold": [{"near": [9, 9, 9], "within": 0.1}]}), Some("NOTHING_HELD")),
            (json!({"of": {"/Set/Sheet": {}}, "on": ["/Set/Sheet"]}), Some("BAD_OBJECT")),
            (json!({"of": {"/Set/Sheet": {"porous": 2}}}), Some("BAD")),
            (json!({"of": {"/Set/Cube": {"like": "jelly", "size": 0.1, "sets": 0.01}}}), Some("BAD")),
            (json!({"of": {"/Set/Sheet": {}}, "wind": {"cling": 2.0}}), Some("BAD")),
            (json!({"of": {"/Set/Sheet": {}}, "wear": {"/Set/Block": "/Set/Sheet"}}), Some("BAD_OBJECT")),
            (json!({"of": {"/Set/Sheet": {}}, "wind": {"from": "smoke"}}), Some("NO_STEP")),
        ] {
            let e = play(step.clone()).err().unwrap_or_else(|| panic!("{step} was taken"));
            if let Some(c) = code {
                assert_eq!(e.code, c, "{step}: {}", e.message);
            }
        }
    }
}
