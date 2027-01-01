//! Thin water in a shot: the ground it runs over, where it stands at first or keeps coming from, how it looks, and what
//! floats on it.
use crate::{steps::matching, water::Shown};
use glam::DVec2;
use half::f16;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use stoked_core::math::Same;
use stoked_core::{
    DQuat, DVec3, Diagnostic,
    progress::Progress,
    scene::{Object, Pose, Scene},
    spool::Spool,
    time::Clock,
};
use stoked_sim::{
    sheet::{SOURCE, Settings, Sheet},
    water_surface::{Drawn, Surface},
};

fn concrete() -> f64 {
    0.012
}
fn unit() -> f64 {
    1.0
}
fn clings() -> f64 {
    Settings::default().clings
}
fn bubbles() -> f64 {
    Settings::default().bubbles
}
fn foam() -> f64 {
    Settings::default().foam
}
fn eddy() -> f64 {
    Settings::default().eddy
}
fn renew() -> f64 {
    Settings::default().renew
}
fn skin() -> f64 {
    Settings::default().skin
}
fn mixes() -> f64 {
    Settings::default().mixes
}
fn soaked() -> [f64; 3] {
    [0.55, 0.55, 0.55]
}
fn clear() -> [f64; 3] {
    [2.0, 6.0, 8.0]
}
fn murk() -> [f64; 3] {
    [0.01, 0.035, 0.04]
}

/// The `flood` step: thin water that runs over ground.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flood {
    /// Objects the water runs over, seen from above: ground, walls, channels. A * at the end stands for any ending.
    pub on: Vec<String>,
    /// Corner and size of the area, meters along x and y. Water that leaves it is gone.
    pub min: DVec2,
    pub size: DVec2,
    /// Meters. Waves need some eight cells.
    pub cell: f64,
    /// Only this part of the area is drawn: least x and y, then most.
    #[serde(default)]
    pub drawn: Option<[DVec2; 2]>,
    /// Objects that hold water at the start, up to their top; let go when the step begins. They are not drawn.
    #[serde(default)]
    pub pools: Vec<String>,
    /// Objects water keeps coming from, as deep as they are high, and its speed along x and y, m/s. Not drawn either.
    #[serde(default)]
    pub inflows: BTreeMap<String, DVec2>,
    /// Seconds the water runs before the first frame.
    #[serde(default)]
    pub early: f64,
    /// Roughness of the ground (Manning's number): 0.010 steel or glass, 0.012 smooth concrete, 0.016 rough concrete,
    /// 0.03 gravel; and of some objects by path.
    #[serde(default = "concrete")]
    pub rough: f64,
    #[serde(default)]
    pub rougher: BTreeMap<String, f64>,
    /// Depth at which still water stops creeping onto dry ground, meters.
    #[serde(default = "clings")]
    pub clings: f64,
    /// How readily churning water turns white, how fast the air rises out of it, m/s, how many seconds foam floats,
    /// and how white both look.
    #[serde(default = "unit")]
    pub aerate: f64,
    #[serde(default = "bubbles")]
    pub bubbles: f64,
    #[serde(default = "foam")]
    pub foam: f64,
    #[serde(default = "unit")]
    pub whiteness: f64,
    /// Strength of the eddies the ground stirs up, the widest, meters, and the seconds one lasts.
    #[serde(default = "unit")]
    pub stir: f64,
    #[serde(default = "eddy")]
    pub eddy: f64,
    #[serde(default = "renew")]
    pub renew: f64,
    /// How much bubbles gather in clumps and threads.
    #[serde(default = "unit")]
    pub clumps: f64,
    /// How much the drag of the bed comes in bursts, 0 to 1 or 2. New waves grow from them.
    #[serde(default)]
    pub gusts: f64,
    /// How wide such a burst is, meters; 0: as wide as the eddies.
    #[serde(default)]
    pub gust: f64,
    /// How hard water must churn on steep ground to turn white (a Weber number).
    #[serde(default = "skin")]
    pub skin: f64,
    /// How white a front gets where it runs over dry ground.
    #[serde(default)]
    pub rim: f64,
    /// How strongly turbulence evens out speeds side by side, and how much faster water runs on top than at the bed,
    /// against the usual profile. More `uneven` means lower, denser roll waves; less, a few big surges.
    #[serde(default = "mixes")]
    pub mixes: f64,
    #[serde(default = "unit")]
    pub uneven: f64,
    #[serde(default)]
    pub seed: Option<u32>,
    /// Share of a frame the shutter is open: what the water carries is smeared over it.
    #[serde(default)]
    pub shutter: f64,
    /// Depth at which red, green and blue light fall to a third, meters, the color of deep water in white light, and
    /// the share of its light the ground keeps when wet.
    #[serde(default = "clear")]
    pub clear: [f64; 3],
    #[serde(default = "murk")]
    pub murk: [f64; 3],
    #[serde(default = "soaked")]
    pub wet: [f64; 3],
    /// Still objects that the water picks up and carries, and what they weigh over the area they cover, kg/m2:
    /// {"/Set/Plank": 12}.
    #[serde(default)]
    pub floats: BTreeMap<String, f64>,
}

/// What came of it: depth and whiteness in every frame, of the part that is drawn.
pub struct Flooded {
    from: [usize; 2],
    n: [usize; 2],
    cell: f64,
    min: DVec2,
    bed: Vec<f32>,
    frames: Spool,
    clear: [f64; 3],
    murk: [f64; 3],
    wet: [f64; 3],
}

/// Highest point of some objects over the middle of every cell, and which of them it is.
fn heights(objects: &[&Object], clock: &Clock, n: [usize; 2], cell: f64, min: DVec2) -> Vec<Option<(f32, usize)>> {
    let mut out: Vec<Option<(f32, usize)>> = vec![None; n[0] * n[1]];
    // Cells whose middle lies between two numbers.
    let run =
        |lo: f64, hi: f64, n: usize| (lo.ceil().max(0.0) as usize)..((hi.floor() + 1.0).clamp(0.0, n as f64) as usize);
    for (k, o) in objects.iter().enumerate() {
        let pose = o.pose(clock, 0.0);
        let p: Vec<DVec3> = o
            .points
            .iter()
            .map(|p| {
                let q = pose.point(*p);
                DVec3::new((q.x - min.x) / cell - 0.5, (q.y - min.y) / cell - 0.5, q.z)
            })
            .collect();
        for t in &o.triangles {
            let [a, b, c] = t.map(|i| p[i as usize]);
            let area = (b - a).truncate().perp_dot((c - a).truncate());
            if area.abs() < 1e-12 {
                continue;
            }
            let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
            for y in run(lo.y, hi.y, n[1]) {
                for x in run(lo.x, hi.x, n[0]) {
                    let q = DVec2::new(x as f64, y as f64) - a.truncate();
                    let (u, v) = (q.perp_dot((c - a).truncate()) / area, (b - a).truncate().perp_dot(q) / area);
                    if u < -1e-9 || v < -1e-9 || u + v > 1.0 + 1e-9 {
                        continue;
                    }
                    let z = (a.z + u * (b.z - a.z) + v * (c.z - a.z)) as f32;
                    let at = &mut out[y * n[0] + x];
                    if at.is_none_or(|w| w.0 < z) {
                        *at = Some((z, k));
                    }
                }
            }
        }
    }
    out
}

/// Something the water carries, as points spread over it. It keeps its shape and lies on the water.
struct Float {
    object: usize,
    points: Vec<DVec2>,
    middle: DVec3,
    weight: f64,
    narrow: f64,
    thick: f64,
    p: DVec2,
    v: DVec2,
    turn: f64,
    spin: f64,
    poses: Vec<Pose>,
}
impl Float {
    fn new(object: usize, o: &Object, clock: &Clock, weight: f64) -> Self {
        let pose = o.pose(clock, 0.0);
        let p: Vec<DVec3> = o.points.iter().map(|p| pose.point(*p)).collect();
        let (lo, hi) = p.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), q| (a.min(*q), b.max(*q)));
        let middle = DVec3::new(0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), lo.z);
        // Its width is measured across its long way.
        let (mut xx, mut xy, mut yy) = (0.0f64, 0.0f64, 0.0f64);
        for q in &p {
            let d = (*q - middle).truncate();
            xx += d.x * d.x;
            xy += d.x * d.y;
            yy += d.y * d.y;
        }
        let long = DVec2::from_angle(0.5 * (2.0 * xy).atan2_(xx - yy));
        let span = |a: DVec2| p.iter().map(|q| (*q - middle).truncate().dot(a).abs()).fold(0.0, f64::max);
        let (l, w) = (span(long), span(long.perp()));
        let points = (0..9)
            .flat_map(|i| (-1..=1).map(move |j| (i, j)))
            .map(|(i, j)| long * l * (i as f64 / 4.0 - 1.0) + long.perp() * w * j as f64 * 0.7)
            .collect();
        Self {
            object,
            points,
            middle,
            weight,
            narrow: 2.0 * l.min(w),
            thick: hi.z - lo.z,
            p: middle.truncate(),
            v: DVec2::ZERO,
            turn: 0.0,
            spin: 0.0,
            poses: vec![],
        }
    }
    fn go(&mut self, s: &Sheet, min: DVec2, dt: f64) {
        let turn = DVec2::from_angle(self.turn);
        let count = self.points.len() as f64;
        let sinks = self.weight / 1000.0;
        let cell = |p: DVec2| {
            let c = (p - min) / s.cell;
            (c.cmpge(DVec2::ZERO).all() && c.x < s.n[0] as f64 && c.y < s.n[1] as f64)
                .then(|| c.y as usize * s.n[0] + c.x as usize)
        };
        let (mut v, mut arms) = (vec![], 0.0);
        for q in &self.points {
            let r = turn.rotate(*q);
            let mut own = self.v + r.perp() * self.spin;
            arms += r.length_squared();
            if let Some(i) = cell(self.p + r) {
                let a = s.water()[i];
                let h = a[0] as f64;
                if h > 1e-4 {
                    let d = DVec2::new(a[1] as f64, a[2] as f64) / h - own;
                    own += d
                        * (1.0
                            - (-0.6 * 1000.0 * h.min(self.thick) * d.length() / (self.weight * self.narrow) * dt)
                                .exp_());
                }
                // What the water does not lift drags over the ground.
                let lies = (1.0 - h / sinks).clamp(0.0, 1.0);
                let fast = own.length();
                if fast > 0.0 {
                    own *= (1.0 - 0.5 * 9.81 * lies * dt / fast).max(0.0);
                }
            }
            v.push((r, own));
        }
        self.v = v.iter().map(|x| x.1).sum::<DVec2>() / count;
        self.spin = v.iter().map(|(r, own)| r.perp_dot(*own - self.v)).sum::<f64>() / arms;
        // It stops at what stands more than a hand's width above where it is. Off the area it goes on as it went.
        let to = self.p + self.v * dt;
        if let (Some(a), Some(b)) = (cell(self.p), cell(to)) {
            if s.bed()[b] - s.bed()[a] > 0.15 {
                self.v = DVec2::ZERO;
            }
        }
        self.p += self.v * dt;
        self.turn += self.spin * dt;
    }
    /// Lies on the water or the ground, tilted as they are.
    fn pose(&self, o: &Object, clock: &Clock, s: &Sheet, min: DVec2) -> Pose {
        let turn = DVec2::from_angle(self.turn);
        let (mut z, mut m) = (0.0f64, [0.0f64; 5]);
        for q in &self.points {
            let r = turn.rotate(*q);
            let c =
                ((self.p + r - min) / s.cell).clamp(DVec2::ZERO, DVec2::new(s.n[0] as f64 - 1.0, s.n[1] as f64 - 1.0));
            let i = c.y as usize * s.n[0] + c.x as usize;
            let up = s.bed()[i] as f64 + (s.water()[i][0] as f64 - self.weight / 1000.0).max(0.0);
            z += up;
            m[0] += r.x * r.x;
            m[1] += r.x * r.y;
            m[2] += r.y * r.y;
            m[3] += r.x * up;
            m[4] += r.y * up;
        }
        let d = m[0] * m[2] - m[1] * m[1];
        let (dx, dy) = if d.abs() < 1e-12 {
            (0.0, 0.0)
        } else {
            (((m[3] * m[2] - m[4] * m[1]) / d).clamp(-1.0, 1.0), ((m[4] * m[0] - m[3] * m[1]) / d).clamp(-1.0, 1.0))
        };
        let q = DQuat::from_rotation_arc(DVec3::Z, DVec3::new(-dx, -dy, 1.0).normalize())
            * DQuat::from_rotation_z(self.turn);
        let was = o.pose(clock, 0.0);
        Pose {
            p: DVec3::new(self.p.x, self.p.y, z / self.points.len() as f64) + q * (was.p - self.middle),
            q: (q * was.q).normalize(),
        }
    }
}

impl Flood {
    /// Finds settings that cannot work.
    pub fn check(&self) -> Result<(), String> {
        if !(self.cell > 0.0 && self.size.min_element() > 0.0 && self.early >= 0.0) {
            return Err("cell and size must be positive, early 0 or more".into());
        }
        if self.on.is_empty() {
            return Err("`on` must name the ground".into());
        }
        if self.pools.is_empty() && self.inflows.is_empty() {
            return Err("name `pools` or `inflows`: there is no water".into());
        }
        if self.clear.iter().any(|c| *c <= 0.0)
            || self.rough < 0.0
            || self.renew <= 0.0
            || self.skin <= 0.0
            || self.foam <= 0.0
            || self.eddy <= 0.0
            || self.floats.values().any(|w| *w <= 0.0)
        {
            return Err(
                "clear, renew, skin, foam, eddy and the weight of what floats must be positive, rough 0 or more".into(),
            );
        }
        Ok(())
    }
    pub(crate) fn run(
        &self,
        name: &str,
        scene: &mut Scene,
        last: i32,
    ) -> Result<(Flooded, serde_json::Value), Diagnostic> {
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let at = |k: &str| format!("steps/{name}/{k}");
        let n = [self.size.x, self.size.y].map(|m| (m / self.cell).round().max(1.0) as usize);
        let cells = n[0] * n[1];
        if cells > 200_000_000 {
            return Err(Diagnostic::error(
                "TOO_BIG",
                at("cell"),
                format!("{} million cells; use larger cells or a smaller area", cells / 1_000_000),
            ));
        }
        let ground = matching(scene, &self.on, &at("on"))?;
        let mut rough = vec![self.rough; scene.objects.len()];
        for (p, r) in &self.rougher {
            for i in matching(scene, std::slice::from_ref(p), &at("rougher"))? {
                rough[i] = *r;
            }
        }
        let of = |list: &[usize]| {
            heights(&list.iter().map(|i| &scene.objects[*i]).collect::<Vec<_>>(), &clock, n, self.cell, self.min)
        };
        let top = of(&ground);
        // Nothing below: water falls off the edge of the ground.
        let low = top.iter().flatten().map(|t| t.0).fold(f32::INFINITY, f32::min);
        if low == f32::INFINITY {
            return Err(Diagnostic::error("NO_GROUND", at("on"), "none of these objects lies in the area"));
        }
        let bed: Vec<f32> = top.iter().map(|t| t.map_or(low - 1.0, |t| t.0)).collect();
        let grip: Vec<f32> = top.iter().map(|t| t.map_or(self.rough, |t| rough[ground[t.1]]) as f32).collect();
        let pools = matching(scene, &self.pools, &at("pools"))?;
        let stands = of(&pools);
        let flows: Vec<(Vec<usize>, DVec2)> = self
            .inflows
            .iter()
            .map(|(p, v)| Ok((matching(scene, std::slice::from_ref(p), &at("inflows"))?, *v)))
            .collect::<Result<_, Diagnostic>>()?;
        let settings = Settings {
            clings: self.clings,
            aerate: self.aerate,
            bubbles: self.bubbles,
            foam: self.foam,
            whiteness: self.whiteness,
            stir: self.stir,
            eddy: self.eddy,
            renew: self.renew,
            mixes: self.mixes,
            uneven: self.uneven,
            clumps: self.clumps,
            gusts: self.gusts,
            gust: self.gust,
            skin: self.skin,
            rim: self.rim,
            seed: self.seed.unwrap_or(1),
            ..Settings::default()
        };
        let mut floats = vec![];
        for (p, w) in &self.floats {
            for i in matching(scene, std::slice::from_ref(p), &at("floats"))? {
                floats.push(Float::new(i, &scene.objects[i], &clock, *w));
            }
        }
        // The part that is drawn.
        let (lo, hi) = self.drawn.map_or((DVec2::ZERO, self.size), |[a, b]| (a - self.min, b - self.min));
        let from = [lo.x, lo.y].map(|m| (m / self.cell).max(0.0) as usize);
        let to = [(hi.x, n[0]), (hi.y, n[1])].map(|(m, n)| ((m / self.cell).ceil().max(0.0) as usize).min(n));
        if from[0] + 2 > to[0] || from[1] + 2 > to[1] {
            return Err(Diagnostic::error("BAD_SHOT", at("drawn"), "lies outside the area"));
        }
        let part = [to[0] - from[0], to[1] - from[1]];
        let here = |i: usize| (i / part[0] + from[1]) * n[0] + i % part[0] + from[0];

        let mut s = Sheet::new(n, self.cell, &bed, &grip, settings)?;
        s.fill(|i| stands[i].filter(|t| t.0 > bed[i]).map(|t| [t.0 - bed[i], 0.0, 0.0]));
        let started = s.volume();
        if !flows.is_empty() {
            let all: Vec<_> = flows.iter().map(|(o, v)| (of(o), *v)).collect();
            s.feed(|i| {
                all.iter()
                    .find_map(|(t, v)| t[i].filter(|t| t.0 > bed[i]).map(|t| [t.0 - bed[i], v.x as f32, v.y as f32]))
            })?;
        } else if started == 0.0 {
            return Err(Diagnostic::error(
                "NO_WATER",
                at("pools"),
                "none of these objects reaches above the ground inside the area",
            ));
        }
        let mut says = Progress::new(format!("{name}: water running"));
        let (span, first) = (clock.frame_seconds(), scene.frames[0]);
        let ahead = (self.early / span).ceil() as i32;
        // Where nothing may be kept, next to the other temporary files.
        let folder = crate::cache("frames").filter(|p| std::fs::create_dir_all(p).is_ok());
        let frames = Spool::new(&folder.unwrap_or_else(std::env::temp_dir), part[0] * part[1] * 4).map_err(no_room)?;
        for f in first - ahead..=last {
            says.at((f - first + ahead) as usize, (last - first + ahead + 1) as usize);
            // The shutter closes at the frame.
            let open = if f >= first { (self.shutter.clamp(0.0, 1.0) * span).max(span / 64.0) } else { 0.0 };
            if f > first - ahead {
                s.advance(span, open, |s, dt| {
                    for x in &mut floats {
                        x.go(s, self.min, dt);
                    }
                })?;
            }
            if f < first {
                continue;
            }
            let (seen, water, ran) = (s.seen(), s.water(), s.steps > 0);
            let now: Vec<[[u8; 2]; 2]> = (0..part[0] * part[1])
                .into_par_iter()
                .map(|i| {
                    let i = here(i);
                    let [h, w] = if ran { seen.depth_white[i] } else { [water[i][0], 0.0] };
                    // Ground that was wet stays so: too thin a film to flow.
                    [f16::from_f32(if seen.wet[i] > 0.0 { h.max(1e-4) } else { 0.0 }), f16::from_f32(w)]
                        .map(f16::to_le_bytes)
                })
                .collect();
            frames.put(f, now.as_flattened().as_flattened()).map_err(no_room)?;
            for x in &mut floats {
                let pose = x.pose(&scene.objects[x.object], &clock, &s, self.min);
                x.poses.push(pose);
            }
        }
        drop(says);
        let round = |x: f64, k: f64| (x * k).round() / k;
        let report = serde_json::json!({"cells": n, "started_with_m3": round(started, 1000.0), "left_m3": round(s.volume(), 1000.0), "steps": s.steps, "gpu_seconds": round(s.seconds, 10.0), "fastest_mps": round(s.peak, 10.0), "source": blake3::hash(SOURCE.as_bytes()).to_hex()[..8].to_string()});
        let out = Flooded {
            from,
            n: part,
            cell: self.cell,
            min: self.min,
            bed: (0..part[0] * part[1]).map(|i| bed[here(i)]).collect(),
            frames,
            clear: self.clear,
            murk: self.murk,
            wet: self.wet,
        };
        // Beyond the last frame that was run they lie still.
        for mut x in floats {
            while x.poses.len() < (scene.frames[1] - first + 1) as usize {
                x.poses.push(*x.poses.last().expect("a frame ran"));
            }
            scene.objects[x.object].poses = x.poses;
        }
        let gone: Vec<usize> = pools.iter().chain(flows.iter().flat_map(|f| &f.0)).copied().collect();
        let mut i = 0;
        scene.objects.retain(|_| {
            i += 1;
            !gone.contains(&(i - 1))
        });
        Ok((out, report))
    }
}

fn no_room(e: std::io::Error) -> Diagnostic {
    Diagnostic::error("IO", "sheet", format!("the frames of the water cannot be kept: {e}"))
}
impl Flooded {
    /// Depth and whiteness in a frame that was run.
    fn at(&self, frame: i32) -> Option<Vec<[f16; 2]>> {
        let bytes = self.frames.get(frame).ok()?;
        Some(bytes.as_chunks::<2>().0.as_chunks::<2>().0.iter().map(|x| x.map(f16::from_le_bytes)).collect())
    }
    /// Cubic meters of water in the part that is drawn, and square meters of it that are wet, in a frame.
    pub fn amount(&self, frame: i32) -> Option<[f64; 2]> {
        let f = self.at(frame)?;
        let cell = self.cell * self.cell;
        // A film of a tenth of a millimeter is ground that was wet once.
        Some([
            f.iter().map(|c| c[0].to_f64()).filter(|h| *h > 1.5e-4).sum::<f64>() * cell,
            f.iter().filter(|c| c[0] > f16::ZERO).count() as f64 * cell,
        ])
    }
    /// The top of the water, and of the ground it has wetted, in a frame.
    pub fn look(&self, frame: i32) -> Option<Shown> {
        let f = self.at(frame)?;
        let n = self.n;
        let deep = |i: usize| f[i][0].to_f32();
        let wet = |i: usize| f[i][0] > f16::ZERO;
        let mut index = vec![u32::MAX; f.len()];
        let mut list = vec![];
        for (i, at) in index.iter_mut().enumerate() {
            if wet(i) {
                *at = list.len() as u32;
                list.push(i);
            }
        }
        // A hair above the ground, so that rays find the water first.
        let top = |i: usize| self.bed[i] + deep(i).max(5e-4);
        let made: Vec<([f32; 3], [f32; 3])> = list.par_iter().map(|&i| {
            let (x, y) = (i % n[0], i / n[0]);
            let slope = |low: Option<usize>, high: Option<usize>| match (low.filter(|j| wet(*j)), high.filter(|j| wet(*j))) { (Some(a), Some(b)) => 0.5 * (top(b) - top(a)), (Some(a), None) => top(i) - top(a), (None, Some(b)) => top(b) - top(i), _ => 0.0 } / self.cell as f32;
            let (dx, dy) = (slope((x > 0).then(|| i - 1), (x + 1 < n[0]).then_some(i + 1)), slope((y > 0).then(|| i - n[0]), (y + 1 < n[1]).then_some(i + n[0])));
            let l = (dx * dx + dy * dy + 1.0).sqrt();
            let p = self.min + (DVec2::new((x + self.from[0]) as f64, (y + self.from[1]) as f64) + 0.5) * self.cell;
            ([p.x as f32, p.y as f32, top(i)], [-dx / l, -dy / l, 1.0 / l])
        }).collect();
        let triangles = (0..n[1] - 1)
            .into_par_iter()
            .flat_map_iter(|y| {
                let index = &index;
                (0..n[0] - 1).flat_map(move |x| {
                    let i = y * n[0] + x;
                    let q = [i, i + 1, i + n[0] + 1, i + n[0]].map(|i| index[i]);
                    // Cut corners keep the edge from going in steps.
                    let two = match q.map(|k| k != u32::MAX) {
                        [true, true, true, true] => [Some([0, 1, 2]), Some([0, 2, 3])],
                        [false, true, true, true] => [Some([1, 2, 3]), None],
                        [true, false, true, true] => [Some([0, 2, 3]), None],
                        [true, true, false, true] => [Some([0, 1, 3]), None],
                        [true, true, true, false] => [Some([0, 1, 2]), None],
                        _ => [None, None],
                    };
                    two.into_iter().flatten().map(move |t: [usize; 3]| t.map(|k| q[k]))
                })
            })
            .collect();
        let (points, normals) = made.into_iter().unzip();
        Some(Shown {
            surface: Drawn::Here(Surface {
                points,
                normals,
                foam: list.iter().map(|&i| f[i][1].to_f32()).collect(),
                triangles,
                seconds: 0.0,
            }),
            depth: list.iter().map(|&i| deep(i)).collect(),
            spray: None,
            clear: self.clear,
            murk: self.murk,
            thin: Some(self.wet),
            soaked: None,
        })
    }
}

#[cfg(test)]
#[path = "sheet_tests.rs"]
mod tests;
