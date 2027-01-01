//! Water in a shot: a program file saying where water stands, comes in and is pushed, under a JSON
//! header naming the Blender objects that hold it and how it should look.
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use stoked_core::math::Same;
use stoked_core::{
    DVec3, Diagnostic,
    scene::{Object, Scene},
    time::Clock,
};
use stoked_sim::{
    detail::{Bit, Picture},
    gas::Grid,
    water::{Carried, Feed, Settings, Soaked, Water, White, holds, inside},
    water_program::Hooks,
    water_surface::Drawn,
};

fn unit() -> f64 {
    1.0
}
fn four() -> f64 {
    4.0
}
fn lively() -> f64 {
    0.95
}
fn fresh() -> f64 {
    1000.0
}
fn detail() -> usize {
    2
}
fn open() -> [bool; 6] {
    [false, false, false, false, false, true]
}
fn dries() -> f64 {
    120.0
}
fn clear() -> [f64; 3] {
    [2.0, 6.0, 8.0]
}
fn murk() -> [f64; 3] {
    [0.01, 0.035, 0.04]
}
/// Where a drop is, meters.
fn place(g: &Grid, w: &White) -> [f32; 3] {
    (g.origin + DVec3::from_array(w.x.map(f64::from)) * g.h).as_vec3().to_array()
}
/// Few drops are large.
fn drop_size(size: f32, id: u32) -> f32 {
    size * (0.4 + 2.2 * ((id >> 8 & 0xff) as f32 / 255.0).powi_(4))
}
/// The JSON at the top of a water program.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// Box the water may be in, meters. Water that leaves through an open side is gone: -x +x -y +y -z +z.
    pub min: DVec3,
    pub size: DVec3,
    #[serde(default = "open")]
    pub open: [bool; 6],
    /// Cell of the motion, meters. Eight particles fill one.
    pub cell: f64,
    /// How many times finer the surface is.
    #[serde(default = "detail")]
    pub detail: usize,
    /// Objects full of water at the start. They are not drawn and hold nothing back.
    #[serde(default)]
    pub pools: Vec<String>,
    /// Objects water keeps coming out of, and its speed, m/s: {"/Set/Pipe": [3, 0, 0]}. Not drawn either.
    #[serde(default)]
    pub inflows: BTreeMap<String, DVec3>,
    /// Objects the water would otherwise ignore but must run into, by path or `path*`: pieces of a `rigid` step, and
    /// objects marked `stoked_ignore`. The water does not push them.
    #[serde(default)]
    pub hits: Vec<String>,
    /// Kilograms in a cubic meter: how hard it pushes the pieces of a `rigid` step that names it in `pushed_by`. The
    /// sea has 1025, a mudflow up to 2000. Its own motion does not depend on it.
    #[serde(default = "fresh")]
    pub density: f64,
    /// 0 for smooth, heavy water, 1 to let every drop keep its own motion.
    #[serde(default = "lively")]
    pub lively: f64,
    /// How much of the lift that evening out the particles gives rushing water it pays from its speed, 0 to 1. Take 1
    /// only for water that sloshes in a tank for more than half a minute, or its waves grow again. It halves the speed
    /// of a thin sheet on a slope.
    #[serde(default)]
    pub pays: f64,
    /// Whitewater: how much there is (0 for none), how many seconds foam lasts, how hard bubbles rise, and the most
    /// grains at once.
    #[serde(default = "unit")]
    pub spray: f64,
    #[serde(default = "four")]
    pub foam: f64,
    #[serde(default = "four")]
    pub bubbles: f64,
    #[serde(default)]
    pub grains: Option<usize>,
    /// How readily rushing water turns white with bubbles, and how white it already is when it comes out of a source,
    /// 0 to 1.
    #[serde(default = "unit")]
    pub aerate: f64,
    #[serde(default)]
    pub arrives: f64,
    /// Lumps of froth: their size in meters (four cells if not given) and how deep they are, 0 to 1.
    #[serde(default)]
    pub froth: Option<f64>,
    #[serde(default = "unit")]
    pub relief: f64,
    /// Seconds until the pattern of the froth is laid out anew.
    #[serde(default)]
    pub renew: Option<f64>,
    /// How its spray is lit, as smoke is: `followed` or `fitted` (see the header of a gas program). Water and all
    /// gases of a shot name the same.
    #[serde(default)]
    pub light: crate::gas::Light,
    /// How white floating foam looks, how thick the finest spray hangs in the air, and the radius of a drop, meters.
    #[serde(default = "unit")]
    pub whiteness: f64,
    #[serde(default = "unit")]
    pub mist: f64,
    #[serde(default)]
    pub drop: Option<f64>,
    /// Depth at which red, green and blue light fall to a third, meters, and the color of deep water.
    #[serde(default = "clear")]
    pub clear: [f64; 3],
    #[serde(default = "murk")]
    pub murk: [f64; 3],
    /// Seconds that thick foam rests on quiet water, as in a pool below a fall, while it fades after `foam` where the
    /// water runs. 0: `foam` everywhere.
    #[serde(default)]
    pub rests: f64,
    /// Share of its light that the ground keeps where water touched it, by color: 0.4 to 0.6 for wood, earth and
    /// concrete. It shines there too. Left out, everything stays dry.
    #[serde(default)]
    pub wet: Option<[f64; 3]>,
    /// Seconds until wet ground is dry again.
    #[serde(default = "dries")]
    pub dries: f64,
    /// `name: object path`. The program sees where the object is as P.name_x, P.name_y, P.name_z.
    #[serde(default)]
    pub follow: BTreeMap<String, String>,
    /// Values the program sees as P.name.
    #[serde(default)]
    pub controls: BTreeMap<String, f64>,
}
/// A water program: its header, and its whole text.
#[derive(Clone)]
pub struct Effect {
    pub header: Header,
    pub code: String,
    pub file: PathBuf,
}
impl Effect {
    /// What it ran with, for the report.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn settings(&self) -> serde_json::Value {
        crate::gas::settings(&self.code, self.header.cell, &self.header.controls)
    }
    /// Reads one program and checks its header.
    pub fn load(file: &Path) -> Result<Self, Diagnostic> {
        let bad = |m: String| Diagnostic::error("BAD_EFFECT", file.display().to_string(), m);
        let code = std::fs::read_to_string(file).map_err(|e| bad(e.to_string()))?;
        let head = code
            .strip_prefix("/*")
            .and_then(|c| c.split_once("*/"))
            .ok_or_else(|| bad("start with a header: /*{ \"min\": ... }*/".into()))?
            .0;
        let header: Header =
            serde_json::from_str(head).map_err(|e| bad(format!("header, {}", stoked_core::diag::plainly(head, &e))))?;
        if !(header.cell > 0.0 && header.size.min_element() > 0.0 && (1..=4).contains(&header.detail)) {
            return Err(bad("cell and size must be positive, detail 1 to 4".into()));
        }
        if !(header.density > 0.0) {
            return Err(bad("density must be positive".into()));
        }
        if header.clear.iter().any(|c| *c <= 0.0) {
            return Err(bad("clear must be positive".into()));
        }
        if header.dries <= 0.0 {
            return Err(bad("dries must be positive; leave `wet` out for a dry set".into()));
        }
        Ok(Self { header, code, file: file.into() })
    }
}
/// A body of water with the objects that feed it, taken out of the scene.
pub struct Basin {
    pub effect: Effect,
    pub pools: Vec<Object>,
    pub inflows: Vec<(Object, DVec3)>,
    /// Numbers of the objects it runs into.
    pub hits: Vec<String>,
    /// Pieces it pushes, as the `rigid` step that took part found their way.
    pub carried: Option<Load>,
}
/// Pieces that water pushes, with their poses `beats` times a frame: what the two exchange, they exchange that often.
#[derive(Clone)]
pub struct Load {
    pub pieces: Vec<Carried>,
    pub beats: usize,
}

/// Objects water runs into, by path, without those it carries.
pub fn walls<'a>(scene: &'a Scene, basin: &'a Basin) -> impl Iterator<Item = &'a str> {
    scene.objects.iter().filter(|o| !o.ghost || basin.hits.contains(&o.path)).map(|o| &*o.path)
}

/// What a frame of water looks like.
pub struct Shown {
    pub surface: Drawn,
    /// Of a sheet: meters down to the ground under each point.
    pub depth: Vec<f32>,
    pub spray: Option<(Grid, Picture)>,
    pub clear: [f64; 3],
    pub murk: [f64; 3],
    /// For a sheet: the share of its light the ground below keeps, for being wet. See `sheet.rs`.
    pub thin: Option<[f64; 3]>,
    /// Where the set is wet, if the water keeps account of it.
    pub soaked: Option<Soaked>,
}

/// A water program at work in a scene.
pub struct Run<'a> {
    scene: &'a Scene,
    clock: Clock,
    basin: &'a Basin,
    pub water: Water,
    follow: Vec<usize>,
    beats: usize,
    next: i32,
    pub started: usize,
    /// Of all steps so far.
    pub steps: usize,
    pub iterations: usize,
    pub seconds: f64,
    pub drawing: f64,
    pub fastest: f64,
    pub left: f64,
    /// Steps whose pressure solve ran out of rounds, and the frame of the first.
    pub unfinished: usize,
    pub unfinished_at: i32,
    /// Most particles in one cell, the frame it was in, and the most cells with over 64: see `Report`.
    pub fullest: usize,
    pub fullest_at: i32,
    pub crowded: usize,
    /// More than falling, pouring in or being struck explains, m/s; infinite if the program moves water. And the first
    /// frame that was faster, or had a cell too full.
    fair: f64,
    rushed_at: Option<i32>,
    packed_at: Option<i32>,
}
/// Particles in a cell where water is no longer spread as it should be: eight are normal, 64 are seen where it is
/// squeezed.
const PACKED: usize = 128;
impl<'a> Run<'a> {
    /// What the water has to say for itself: steps left unsolved, and water that is too fast or too crowded to be
    /// believed.
    pub fn warnings(&self) -> Vec<Diagnostic> {
        let say = |code: &'static str, what: String| {
            Diagnostic::warning(code, self.basin.effect.file.display().to_string(), what)
        };
        let cure = "Usual causes: walls thinner than two cells, or pieces that close on water with no way out. Use smaller cells, thicker walls, or leave a gap";
        let mut out = vec![];
        if self.unfinished > 0 {
            out.push(say("PRESSURE_UNFINISHED", format!("the pressure solve ran out of rounds in {} of {} steps, first in frame {}; at worst {:.1}% of the error was left", self.unfinished, self.steps, self.unfinished_at, 100.0 * self.left)));
        }
        if let Some(f) = self.rushed_at {
            out.push(say("WATER_TOO_FAST", format!("water reaches {:.1} m/s, first over {:.1} m/s in frame {f}: more than falling through the box or being struck explains. {cure}", self.fastest, self.fair)));
        }
        if let Some(f) = self.packed_at {
            out.push(say("WATER_CROWDED", format!("one cell holds {} particles in frame {}, where 8 are normal; first over {PACKED} in frame {f}. Water squeezed like this loses volume and can shoot out. {cure}", self.fullest, self.fullest_at)));
        }
        out
    }
    /// Sets it up on the graphics card, before its first frame.
    pub fn new(scene: &'a Scene, basin: &'a Basin) -> Result<Self, Diagnostic> {
        let (h, clock) = (&basin.effect.header, Clock { fps: scene.fps, start: scene.frames[0] });
        // Multiples of 16 keep the multigrid deep.
        let grid = Grid {
            n: h.size.to_array().map(|m| ((m / h.cell / 16.0).ceil() * 16.0).max(16.0) as usize),
            h: h.cell,
            origin: h.min,
        };
        if grid.cells() > 400_000_000 {
            return Err(Diagnostic::error(
                "TOO_BIG",
                "cell",
                format!("{} million cells; use larger cells or a smaller box", grid.cells() / 1_000_000),
            ));
        }
        let mut water = Water::new(
            grid,
            Settings {
                open: h.open,
                lively: h.lively,
                pays: h.pays,
                spray: h.spray,
                foam: h.foam,
                bubbles: h.bubbles,
                aerate: h.aerate,
                arrives: h.arrives,
                rests: h.rests,
                dries: if h.wet.is_some() { h.dries } else { 0.0 },
                froth: h.froth.unwrap_or(4.0 * h.cell).max(0.1 * h.cell),
                relief: h.relief,
                renew: h.renew.unwrap_or(Settings::default().renew),
                white_room: if h.spray > 0.0 { h.grains.unwrap_or(2_000_000) } else { 0 },
                ..Settings::default()
            },
        )?;
        let walls: Vec<usize> = scene
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.ghost || basin.hits.contains(&o.path))
            .map(|x| x.0)
            .collect();
        water.set_solids(&scene.objects, &walls, &clock)?;
        let beats = basin.carried.as_ref().map_or(1, |c| c.beats);
        if let Some(c) = &basin.carried {
            water.carry(c.pieces.clone(), clock.frame_seconds() / beats as f64, &clock, &scene.objects)?;
        }
        let mut follow = vec![];
        for (name, path) in &h.follow {
            follow.push(scene.objects.iter().position(|o| &o.path == path).ok_or_else(|| {
                Diagnostic::error("NO_OBJECT", format!("follow/{name}"), format!("no object {path}"))
                    .with(scene.objects.iter().map(|o| &o.path))
            })?);
        }
        if std::env::var_os("STOKED_PROFILE").is_some() {
            *water.profile.borrow_mut() = Some(Default::default());
        }
        let mut run = Self {
            scene,
            clock,
            basin,
            water,
            follow,
            beats,
            next: scene.frames[0],
            started: 0,
            steps: 0,
            iterations: 0,
            seconds: 0.0,
            drawing: 0.0,
            fastest: 0.0,
            left: 0.0,
            unfinished: 0,
            unfinished_at: 0,
            fullest: 0,
            fullest_at: 0,
            crowded: 0,
            fair: f64::INFINITY,
            rushed_at: None,
            packed_at: None,
        };
        let body = basin.effect.code.split_once("*/").map_or("", |c| c.1);
        if [" fill(", " pour(", " push("].iter().any(|f| body.contains(f)) {
            let names: Vec<String> = h
                .follow
                .keys()
                .flat_map(|k| ["x", "y", "z"].map(|a| format!("{k}_{a}")))
                .chain(h.controls.keys().cloned())
                .collect();
            let hooks =
                Hooks::compile(&run.water, &basin.effect.code, &names.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
            run.water.set_program(hooks);
            run.tell(0.0);
        } else {
            // The fastest that a corner of anything it runs into moves from one frame to the next.
            let struck = walls
                .iter()
                .map(|i| &scene.objects[*i])
                .filter(|o| o.poses.len() > 1)
                .map(|o| {
                    let (lo, hi) = o
                        .points
                        .iter()
                        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
                    o.poses
                        .windows(2)
                        .flat_map(|w| [lo, hi].map(|p| w[0].point(p).distance(w[1].point(p))))
                        .fold(0.0, f64::max)
                })
                .fold(0.0, f64::max)
                / clock.frame_seconds();
            let pours = basin.inflows.iter().map(|(_, v)| v.length()).fold(0.0, f64::max);
            let struck = basin
                .carried
                .iter()
                .flat_map(|c| &c.pieces)
                .map(|p| {
                    p.poses.windows(2).map(|w| w[0].point(p.middle).distance(w[1].point(p.middle))).fold(0.0, f64::max)
                })
                .fold(0.0, f64::max)
                * beats as f64
                / clock.frame_seconds()
                + struck;
            run.fair = 1.5 * ((2.0 * 9.81 * h.size.z).sqrt().max(pours) + struck);
        }
        let mut cells: BTreeMap<usize, DVec3> = run.water.filled()?.into_iter().collect();
        for p in &basin.pools {
            for i in inside(p, &p.pose(&clock, 0.0), &grid) {
                cells.entry(i).or_insert(DVec3::ZERO);
            }
        }
        if basin.carried.is_some() {
            // Water loads what it stands against from the first moment, so it must stand against it: filled to the
            // point, not by whole cells. Else it falls into the slits and strikes several times as hard as it weighs.
            let pose: Vec<_> = basin.pools.iter().map(|p| p.pose(&clock, 0.0)).collect();
            let made: BTreeMap<usize, DVec3> = run.water.filled()?.into_iter().collect();
            for i in cells.keys().filter(|i| !made.contains_key(i)).copied().collect::<Vec<_>>() {
                let c = grid.cell(i);
                for k in 0..27 {
                    let near = [k % 3, k / 3 % 3, k / 9];
                    if (0..3).all(|a| c[a] + near[a] >= 1 && c[a] + near[a] <= grid.n[a]) {
                        cells.entry(grid.at([0, 1, 2].map(|a| c[a] + near[a] - 1))).or_insert(DVec3::ZERO);
                    }
                }
            }
            let list: Vec<usize> = cells.keys().copied().collect();
            run.water.fill(&list, |p| {
                let c = (p - grid.origin) / grid.h;
                made.get(&grid.at([0, 1, 2].map(|a| (c[a].max(0.0) as usize).min(grid.n[a] - 1))))
                    .copied()
                    .or_else(|| basin.pools.iter().zip(&pose).any(|(o, at)| holds(o, at, p)).then_some(DVec3::ZERO))
            })?;
        } else {
            // A block of cells with one speed each: the program may give every cell its own.
            let list: Vec<usize> = cells.keys().copied().collect();
            run.water.fill(&list, |p| {
                let c = (p - grid.origin) / grid.h;
                Some(cells[&grid.at([0, 1, 2].map(|a| (c[a].max(0.0) as usize).min(grid.n[a] - 1)))])
            })?;
        }
        run.started = run.water.count;
        if run.started == 0 && basin.inflows.is_empty() && !body.contains(" pour(") {
            return Err(Diagnostic::error(
                "NO_WATER",
                basin.effect.file.display().to_string(),
                "nothing fills or pours any water inside the box",
            ));
        }
        Ok(run)
    }
    fn tell(&mut self, time: f64) {
        let at = self.follow.iter().flat_map(|i| self.scene.objects[*i].pose(&self.clock, time).p.to_array());
        let values: Vec<f32> =
            at.chain(self.basin.effect.header.controls.values().copied()).chain([0.0]).map(|x| x as f32).collect();
        self.water.set_values(&values, self.clock.frame(time));
    }
    fn feed(&mut self, time: f64) -> Result<(), Diagnostic> {
        if self.basin.inflows.is_empty() {
            return Ok(());
        }
        // A still inflow needs measuring only once.
        if time > 0.0 && self.basin.inflows.iter().all(|(o, _)| o.poses.len() == 1) {
            return Ok(());
        }
        let feeds: Vec<Feed> = self
            .basin
            .inflows
            .iter()
            .map(|(o, v)| {
                let pose = o.pose(&self.clock, time);
                Feed { cells: inside(o, &pose, &self.water.grid), speed: pose.q * *v }
            })
            .collect();
        self.water.set_feeds(&feeds)
    }
    /// One of the `beats` that lead to the coming frame. The last one makes it the frame that is here.
    pub fn beat(&mut self, beat: usize) -> Result<(), Diagnostic> {
        // The frame the scene begins with is only stood on, not come to.
        if self.next == self.scene.frames[0] {
            self.next += 1;
        }
        if beat == 0 {
            let time = self.clock.seconds(self.next as f64 - 1.0);
            self.feed(time)?;
            self.tell(time);
        }
        let r = self.water.advance(self.clock.frame_seconds() / self.beats as f64, &self.scene.objects, &self.clock)?;
        self.steps += r.steps;
        self.iterations += r.iterations;
        self.seconds += r.seconds;
        self.fastest = self.fastest.max(r.peak);
        self.left = self.left.max(r.left);
        if self.unfinished == 0 && r.unfinished > 0 {
            self.unfinished_at = self.next;
        }
        self.unfinished += r.unfinished;
        if r.fullest > self.fullest {
            (self.fullest, self.fullest_at) = (r.fullest, self.next);
        }
        self.crowded = self.crowded.max(r.crowded);
        if r.peak > self.fair {
            self.rushed_at.get_or_insert(self.next);
        }
        if r.fullest > PACKED {
            self.packed_at.get_or_insert(self.next);
        }
        if beat + 1 == self.beats {
            self.next += 1;
        }
        Ok(())
    }
    /// Bring the water to frame `f`; call for every frame in turn. With `show`, also what it looks like.
    pub fn at(&mut self, f: i32, show: bool) -> Result<Option<Shown>, Diagnostic> {
        while self.next <= f {
            if self.next > self.scene.frames[0] {
                for beat in 0..self.beats {
                    self.beat(beat)?;
                }
            } else {
                self.next += 1;
            }
        }
        if show { self.show().map(Some) } else { Ok(None) }
    }
    /// The grains of spray in the air now: place, speed, number and radius, meters.
    pub fn flying(&self) -> Result<Vec<([f32; 3], [f32; 3], u32, f32)>, Diagnostic> {
        let (g, size) = (self.water.grid, self.basin.effect.header.drop.unwrap_or(self.water.grid.h * 0.06) as f32);
        Ok(self.water.flying()?.par_iter().map(|w| (place(&g, w), w.v, w.id, drop_size(size, w.id))).collect())
    }
    fn show(&mut self) -> Result<Shown, Diagnostic> {
        let h = &self.basin.effect.header;
        let start = std::time::Instant::now();
        let surface = self.water.skin(h.detail, 2, h.whiteness * 0.35)?;
        let g = self.water.grid;
        let size = h.drop.unwrap_or(g.h * 0.06) as f32;
        let mut spray = None;
        if h.spray > 0.0 {
            // Grains in the air: each a drop, and together a mist that light has to get through. One grain a cell dims
            // light by a tenth over a cell, whatever the size of the cells.
            let (drops, cells, color) = self.water.spray((0.1 * h.mist / g.h) as f32, [242, 246, 250, 255])?;
            let bits = drops
                .par_iter()
                .map(|w| {
                    let [x, y, z] = place(&g, w);
                    Bit {
                        p: [x, y, z, drop_size(size, w.id)],
                        v: [w.v[0], w.v[1], w.v[2], 0.1],
                        color: [0.85, 0.88, 0.9, 10.0],
                    }
                })
                .collect();
            spray = Some((g, Picture { curds: None, cells, color, bits }));
        }
        self.drawing += start.elapsed().as_secs_f64();
        Ok(Shown {
            surface,
            depth: vec![],
            spray,
            clear: h.clear,
            murk: h.murk,
            thin: None,
            soaked: h.wet.map_or(Ok(None), |w| self.water.soaked(w))?,
        })
    }
}
