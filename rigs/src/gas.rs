//! Runs an effect file: shader code saying what gas is released, what drives it and how it
//! looks, under a JSON header naming the Blender scene it belongs to.
use crate::{
    pour::{ball, one as at_one, pour},
    steps::{Exposure, Made},
};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use stoked_core::math::Same;
use stoked_core::{DVec3, Diagnostic, scene::Scene, time::Clock};
use stoked_sim::{
    detail::{Detail, Picture},
    gas::{Grid, Params, Walls},
    gas_gpu::GpuGas,
    program::{EVENTS, Matter, Moment, Program},
};

fn one() -> usize {
    4
}
fn white() -> [f64; 3] {
    [0.9; 3]
}
fn forward() -> f64 {
    0.3
}
fn unit() -> f64 {
    1.0
}
fn pure() -> [f64; 3] {
    [1.0; 3]
}
fn two() -> usize {
    2
}
/// How the smoke is lit, in previews and finals. Same names as `stoked_render::SmokeLight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Light {
    /// Experimental: from bounce to bounce.
    Followed,
    /// By a formula.
    #[default]
    Fitted,
}

/// How many grains, and how many drops, are asked in a frame at most.
const SAMPLE: usize = 100_000;
/// The JSON at the top of a gas program.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// Blender file, relative to the effect. A layer uses the scene of the effect that names it.
    #[serde(default)]
    pub scene: String,
    /// Other effect files played in the same shot, each on its own grid. They do not feel each other's gas.
    #[serde(default)]
    pub layers: Vec<String>,
    /// First and last frame this effect exists; the whole shot if left out. It may begin before the shot does, so that
    /// a fire is already burning in the first picture; `at.time` is negative until then.
    #[serde(default)]
    pub frames: Option<[i32; 2]>,
    /// Most lit specks alive at once; above 0 the program must define `shed` and `fly`.
    #[serde(default)]
    pub bits: usize,
    /// Most specks that fall out of the smoke at once; above 0 the program must define `lose`, which says how much
    /// falls. They give the smoke back as threads on their way down.
    #[serde(default)]
    pub falling: usize,
    /// Smoke one of them takes down, about, cubic meters at smoke 1: more makes fewer, darker threads. A twentieth of
    /// a motion cell when left out.
    #[serde(default)]
    pub load: Option<f64>,
    /// Box the gas may fill, meters.
    pub min: DVec3,
    pub size: DVec3,
    /// Sides open to the air: -x +x -y +y -z +z.
    pub open: [bool; 6],
    /// Smoke cell, meters. Motion is solved `ratio` times coarser.
    pub cell: f64,
    #[serde(default = "two")]
    pub ratio: usize,
    /// Solver steps per frame.
    #[serde(default = "one")]
    pub steps: usize,
    /// Keeps rolling motion alive, and small swirls added to the fine smoke.
    #[serde(default)]
    pub curl: f64,
    #[serde(default)]
    pub wisps: f64,
    /// `exact`, or `old`: smoke carried as it was before 2026-12-29, which makes smoke from nothing. Only for shots
    /// finished with it; goes away when they are set again.
    #[serde(default)]
    pub carry: Carry,
    /// Softens edges where the air is rough, as eddies too small for the cells do; 1 is about natural.
    #[serde(default)]
    pub mix: f64,
    /// Smoke grows old: seconds in which the small swirls in it die down, and meters per second at which its lumps
    /// widen and blend. Either one makes `g.age` known to the program. 0 is off.
    #[serde(default, alias = "settle")]
    pub calms: f64,
    #[serde(default)]
    pub spread: f64,
    /// `push`, and `react` on the motion grid, also see `g.dye` and, with `calms` or `spread`, `g.age`. Otherwise both
    /// are 0 there.
    #[serde(default)]
    pub marks: bool,
    /// Rough billows, as big clouds have them: eddies of every size stirred up where the smoke slides past still air.
    /// 1 is about natural, 0 is off. `billow_size`: the largest of them, meters; a quarter to a third of the cloud's
    /// height looks right.
    #[serde(default)]
    pub billows: f64,
    #[serde(default)]
    pub billow_size: f64,
    /// Eddies too small for the motion grid, carried along by the gas and spent over seconds, as in real clouds:
    /// detail at every size down to the smoke's cells, also when the cloud is old and slow. 1 is natural, 0 is off.
    /// Takes the place of `wisps`.
    #[serde(default)]
    pub churn: f64,
    /// How fast the eddies of `churn` even the smoke out: lumps, gaps and rims of a cloud fade as it ages. 0 is off, 1
    /// the rate of real turbulence.
    #[serde(default)]
    pub dusty: f64,
    /// Share of light smoke scatters, and how much of that goes forward, -1 to 1.
    #[serde(default = "white")]
    pub smoke_color: [f64; 3],
    #[serde(default = "forward")]
    pub forward: f64,
    /// `followed`, bounce by bounce as in real smoke, or `fitted` (when left out), quicker, in which dark smoke comes
    /// out too dark. All gases of a shot name the same.
    #[serde(default)]
    pub light: Light,
    /// One number, or `[[frame, value], ...]`.
    #[serde(default)]
    pub exposure: Exposure,
    /// Glow of bright things in the lens. 0 when the backdrop is footage, which has its own.
    #[serde(default = "unit")]
    pub glare: f64,
    /// Veil of light over the whole picture, 1 for a clean lens.
    #[serde(default = "unit")]
    pub haze: f64,
    /// Each color clips on its own, as in a video camera: fire burns out from orange over yellow to white.
    #[serde(default)]
    pub video: bool,
    /// Color of the glow that spreads wide in the lens.
    #[serde(default = "pure")]
    pub glare_color: [f64; 3],
    #[serde(default)]
    pub color_edges: f64,
    /// Color the brightest light burns out to on this film, 0 to 1.
    #[serde(default = "pure")]
    pub white: [f64; 3],
    /// Color of the deepest shade on this film, 0 to 1: the black of an old print is green or brown.
    #[serde(default)]
    pub black: [f64; 3],
    /// Softness and grain of a film print, 0 to 1.
    #[serde(default)]
    pub film: f64,
    /// `name: object path`. The program sees where the object is as P.name_x, P.name_y, P.name_z.
    #[serde(default)]
    pub follow: BTreeMap<String, String>,
    /// Values the program sees as P.name.
    #[serde(default)]
    pub controls: BTreeMap<String, f64>,
}
/// How smoke, heat, flame and dye are carried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Carry {
    #[default]
    Exact,
    Old,
}
/// A gas program: its header, and its whole text.
pub struct Effect {
    pub header: Header,
    pub code: String,
    pub file: PathBuf,
}

impl Effect {
    /// Reads one program and checks its header.
    pub fn load(file: &Path) -> Result<Self, Diagnostic> {
        let bad = |m: String| Diagnostic::error("BAD_EFFECT", file.display().to_string(), m);
        let code = std::fs::read_to_string(file).map_err(|e| bad(e.to_string()))?;
        let head = code
            .strip_prefix("/*")
            .and_then(|c| c.split_once("*/"))
            .ok_or_else(|| bad("start with a header: /*{ \"scene\": ... }*/".into()))?
            .0;
        let header: Header =
            serde_json::from_str(head).map_err(|e| bad(format!("header, {}", stoked_core::diag::plainly(head, &e))))?;
        if !(header.cell > 0.0
            && header.size.min_element() > 0.0
            && (1..=8).contains(&header.ratio)
            && (1..=64).contains(&header.steps))
        {
            return Err(bad("cell and size must be positive, ratio 1 to 8, steps 1 to 64".into()));
        }
        if !(0.0..=3.0).contains(&header.billows) {
            return Err(bad("billows go from 0, off, over 1, natural, to 3".into()));
        }
        // Below 4.3 cells `slip` cannot average the eddies' own motion away: they drive themselves, and a front runs a
        // fifth too far.
        let least = if header.carry == Carry::Old { 4.0 } else { 4.5 };
        if header.billows > 0.0 && header.billow_size < least * header.cell * header.ratio as f64 {
            let m = header.cell * header.ratio as f64;
            return Err(bad(format!(
                "billow_size {} is too small to follow: motion is solved in cells of cell x ratio = {m} m, and the largest billows need {least} of them. Set billow_size to {} or more, about a quarter of the cloud's height, or make ratio or cell smaller",
                header.billow_size,
                least * m
            )));
        }
        if !(0.0..=3.0).contains(&header.churn) {
            return Err(bad("churn goes from 0, off, over 1, natural, to 3".into()));
        }
        if !(0.0..=3.0).contains(&header.dusty) {
            return Err(bad("dusty goes from 0, off, over 1, natural, to 3".into()));
        }
        if header.dusty > 0.0 && header.churn == 0.0 {
            return Err(bad(
                "dusty is how fast the small eddies of churn even smoke out: set churn to 1, or leave out dusty".into(),
            ));
        }
        if header.churn > 0.0 && header.wisps > 0.0 {
            return Err(bad("churn takes the place of wisps: set wisps to 0, or leave out churn".into()));
        }
        if header.churn > 0.0 && header.ratio < 2 {
            return Err(bad(
                "churn stirs smoke in cells finer than the motion's: set ratio to 2 or more, 4 is usual".into()
            ));
        }
        if !header.open.contains(&true) {
            return Err(bad("at least one side must be open".into()));
        }
        if header.bits > 5_000_000 {
            return Err(bad("at most 5000000 bits".into()));
        }
        if header.falling > 5_000_000 {
            return Err(bad("at most 5000000 falling".into()));
        }
        if header.load.is_some_and(|x| !(x > 0.0 && x.is_finite())) {
            return Err(bad("load must be above 0".into()));
        }
        Ok(Self { header, code, file: file.into() })
    }
    /// This effect, then its layers.
    pub fn load_all(file: &Path) -> Result<Vec<Self>, Diagnostic> {
        let mut all = vec![Self::load(file)?];
        if all[0].header.scene.is_empty() {
            return Err(Diagnostic::error(
                "BAD_EFFECT",
                file.display().to_string(),
                "name the Blender file in `scene`",
            ));
        }
        for name in all[0].header.layers.clone() {
            let layer = Self::load(&file.with_file_name(&name))?;
            if !layer.header.layers.is_empty() {
                return Err(Diagnostic::error("BAD_EFFECT", name, "a layer cannot have layers"));
            }
            all.push(layer);
        }
        Ok(all)
    }
}

/// The settings a program ran with: what its header says, as changed by the shot, and a mark of its code that changes
/// with every edit.
pub(crate) fn settings(code: &str, cell: f64, controls: &BTreeMap<String, f64>) -> serde_json::Value {
    let (head, body) = code.strip_prefix("/*").and_then(|c| c.split_once("*/")).unwrap_or(("{}", code));
    let mut v: serde_json::Value = serde_json::from_str(head).unwrap_or_default();
    if let Some(m) = v.as_object_mut() {
        m.remove("scene");
        m.remove("layers");
    }
    v["cell"] = cell.into();
    if !controls.is_empty() {
        v["controls"] = serde_json::json!(controls);
    }
    v["code"] = blake3::hash(body.as_bytes()).to_hex()[..8].into();
    v
}

/// A gas program at work in a scene.
pub struct Run<'a> {
    made: &'a Made,
    matter: Matter,
    scene: &'a Scene,
    clock: Clock,
    header: Header,
    gas: GpuGas,
    detail: Detail,
    follow: Vec<usize>,
    /// Walls of everything that stays put, on the coarse and fine grids.
    still: [Walls; 2],
    last: Option<Vec<bool>>,
    /// The coarse cells no gas may enter, now.
    shut: Vec<bool>,
    next: i32,
    /// What `feel` will tell in the next frame, if that is known already; room to work out another; and how far each
    /// piece reaches from its center.
    ahead: Option<Felt>,
    room: [Vec<[f32; 4]>; 2],
    reach: Vec<f64>,
    /// The grid that `frame` returns.
    pub grid: Grid,
    pub iterations: usize,
    pub fastest: f64,
    /// Pressure solves; how many ended at the limit of the numbers, and the most that one of these left, as a share.
    pub solves: usize,
    pub at_limit: usize,
    pub left: f64,
    /// Of every sixth frame, those whose wind was noise of the grid more than eddies, the first of them, and the
    /// roughest (`GpuGas::roughness`).
    pub noisy: usize,
    pub noisy_from: i32,
    pub roughest: f64,
    /// The program's name; and for each frame in which it gave answers that are no number, which the engine takes as
    /// 0: the frame, and how many by `ASKED`.
    pub name: String,
    pub odd: Vec<(i32, [u32; 5])>,
    asks: bool,
    /// The program names smoke, heat or flame and has given off none in any cell up to the last picture.
    pub nothing: bool,
    gives: bool,
    /// Why the program is slower on this card than it need be (`Program::slow`).
    pub slow: Option<String>,
    /// What fell out of the smoke, up to the last picture; and the most that ever waited for a speck.
    pub fell: Option<stoked_sim::detail::Fell>,
    pub waited: f64,
    drops: Vec<([f32; 3], [f32; 3], u32, f32)>,
    /// Look at the answers in every step, not only in the last one before each picture. The program then runs twice
    /// throughout.
    pub check: bool,
}

impl Effect {
    /// Shots finished before the carrying was made exact.
    pub fn dated(&self) -> Option<String> {
        (self.header.carry == Carry::Old).then(|| format!("{}: carries smoke the old way, which makes smoke. Take \"carry\": \"old\" out of the header when the shot is set again", self.file.file_name().unwrap_or_default().to_string_lossy()))
    }
    /// The box as it is solved: whole blocks of cells, so it is seldom exactly as large as `size`.
    fn motion(&self) -> Grid {
        let (h, big) = (&self.header, self.header.cell * self.header.ratio as f64);
        // Multiples of 16 keep the multigrid deep.
        Grid {
            n: h.size.to_array().map(|m| ((m / big / 16.0).ceil() * 16.0).max(16.0) as usize),
            h: big,
            origin: h.min,
        }
    }
    /// A box that became much larger than was asked for: a program that fills it to the edge then makes more than meant.
    pub fn grown(&self) -> Option<String> {
        let (g, asked) = (self.motion(), self.header.size.to_array());
        let got = g.n.map(|n| (n as f64 * g.h * 1e3).round() / 1e3);
        (0..3).any(|a| got[a] > 1.25 * asked[a]).then(|| {
            format!(
                "{}: the box is {got:?} m, not {asked:?}: it is made of blocks of 16 x ratio x cell = {} m. The gas fills all of it. Give `size` in whole blocks, take a smaller `cell` or `ratio`, or let the program end what it makes at a place in meters",
                self.file.file_name().unwrap_or_default().to_string_lossy(),
                (16.0 * g.h * 1e3).round() / 1e3
            )
        })
    }
    /// What the program reads but will only ever see as 0.
    pub fn blind(&self) -> Option<String> {
        let push = &self.code[self.code.find("void push(")?..];
        let mut deep = 0;
        let end = push
            .char_indices()
            .find(|(_, c)| {
                deep += i32::from(*c == '{') - i32::from(*c == '}');
                *c == '}' && deep == 0
            })
            .map_or(push.len(), |x| x.0);
        let push = &push[..end];
        let (dye, age) = (push.contains("g.dye"), push.contains("g.age"));
        let (h, name) = (&self.header, self.file.file_name()?.to_string_lossy().into_owned());
        if (dye || age) && !h.marks {
            return Some(format!(
                "{name}: push() reads g.dye or g.age, which are 0 there unless the header sets \"marks\": true"
            ));
        }
        (age && h.calms <= 0.0 && h.spread <= 0.0)
            .then(|| format!("{name}: push() reads g.age, which is 0 unless the header sets `calms` or `spread`"))
    }
    /// What it ran with, for the report.
    pub fn settings(&self) -> serde_json::Value {
        settings(&self.code, self.header.cell, &self.header.controls)
    }
    /// Change some of the program's controls.
    pub fn with(mut self, controls: &BTreeMap<String, f64>) -> Result<Self, Diagnostic> {
        for (k, x) in controls {
            match self.header.controls.get_mut(k) {
                Some(old) => *old = *x,
                None => {
                    return Err(Diagnostic::error(
                        "NO_CONTROL",
                        format!("controls/{k}"),
                        format!(
                            "{} has no control `{k}`{} It has: {}",
                            self.file.display(),
                            stoked_core::diag::perhaps(k, self.header.controls.keys().map(|k| k.as_str())),
                            self.header.controls.keys().cloned().collect::<Vec<_>>().join(", ")
                        ),
                    )
                    .with(self.header.controls.keys()));
                }
            }
        }
        Ok(self)
    }
}

impl<'a> Run<'a> {
    /// Sets it up on the graphics card, before its first frame.
    pub fn new(scene: &'a Scene, made: &'a Made, e: &Effect) -> Result<Self, Diagnostic> {
        let (h, clock) = (e.header.clone(), Clock { fps: scene.fps, start: scene.frames[0] });
        let g = e.motion();
        let grid = Grid { n: g.n.map(|x| x * h.ratio), h: h.cell, origin: g.origin };
        let mut follow = vec![];
        for (name, path) in &h.follow {
            follow.push(scene.objects.iter().position(|o| &o.path == path).ok_or_else(|| {
                Diagnostic::error("NO_OBJECT", format!("follow/{name}"), format!("no object {path}"))
                    .with(scene.objects.iter().map(|o| &o.path))
            })?);
        }
        let still = [g, grid].map(|g| {
            let mut w = Walls { open: h.open, ..Walls::none(&g) };
            for o in scene.objects.iter().filter(|o| o.poses.len() == 1) {
                w.add(&g, o, &clock, 0.0);
            }
            w
        });
        let mut gas = GpuGas::new(g, &still[0])?;
        let names: Vec<String> = h
            .follow
            .keys()
            .flat_map(|k| ["x", "y", "z"].map(|a| format!("{k}_{a}")))
            .chain(h.controls.keys().cloned())
            .collect();
        // Last, so that messages keep the program's line numbers. See `engine_drawn` in program_tail.metal.
        let code = if h.carry == Carry::Old { format!("{}\n#define ENGINE_CUT\n", e.code) } else { e.code.clone() };
        let mut program = Program::compile_with(
            &gas,
            &code,
            &names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
            h.bits,
            h.falling,
            !(made.rubble.is_empty() && made.events.is_empty() && made.piles.is_empty() && made.sheets.is_empty()),
        )?;
        program.check(&gas, &e.code, &names.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
        if h.marks {
            program.keep_marks(&gas)?;
        }
        gas.set_program(&program);
        let mut detail = Detail::new(&gas, h.ratio, &still[1], &program)?;
        detail.swirl = h.wisps;
        if let Some(x) = h.load {
            detail.set_load(x);
        }
        (detail.mix, detail.churn, detail.haze) = (h.mix, h.churn, h.dusty);
        (detail.settle, detail.spread, detail.old) = (h.calms, h.spread, h.carry == Carry::Old);
        if std::env::var_os("STOKED_PROFILE").is_some() {
            detail.profile = Some(Default::default());
            *gas.profile.borrow_mut() = Some(Default::default());
        }
        let reach =
            made.rubble.par_iter().map(|r| r.points.iter().map(|p| p.distance(r.center)).fold(0.0, f64::max)).collect();
        Ok(Self {
            shut: still[0].solid.clone(),
            ahead: None,
            room: Default::default(),
            reach,
            made,
            matter: program.matter.clone(),
            scene,
            clock,
            gas,
            detail,
            follow,
            still,
            last: None,
            next: h.frames.map_or(scene.frames[0], |f| f[0]),
            header: h,
            grid,
            iterations: 0,
            fastest: 0.0,
            solves: 0,
            at_limit: 0,
            left: 0.0,
            noisy: 0,
            noisy_from: 0,
            roughest: 0.0,
            odd: vec![],
            nothing: false,
            slow: program.slow.clone(),
            fell: None,
            waited: 0.0,
            drops: vec![],
            gives: ["g.smoke", "g.heat", "g.flame"].iter().any(|x| e.code.contains(x)),
            check: false,
            asks: std::env::var_os("STOKED_NO_CHECK").is_none(),
            name: e.file.file_name().unwrap_or_default().to_string_lossy().into_owned(),
        })
    }
    fn moment(&self, time: f64, dt: f64) -> Moment {
        let at = self.follow.iter().flat_map(|i| self.scene.objects[*i].pose(&self.clock, time).p.to_array());
        Moment {
            time,
            dt,
            frame: self.clock.frame(time),
            params: at.chain(self.header.controls.values().copied()).map(|x| x as f32).collect(),
            color: self.header.smoke_color,
        }
    }
    /// Density with the lumps smaller than a cell in it, on a grid so many times finer, for Blender. Call it right
    /// after `at`.
    pub fn refined(&mut self, p: &Picture) -> Result<Option<(usize, Vec<half::f16>)>, Diagnostic> {
        // Twice as fine, unless that is more than Blender can be asked to hold.
        if 8 * self.grid.cells() > 600_000_000 {
            return Ok(None);
        }
        Ok(self.detail.refined(p, 2)?.map(|x| (2, x)))
    }
    /// The first frame to call `at` for.
    pub fn first(&self) -> i32 {
        self.next
    }
    /// Bring this effect to frame `f`, if it exists then. Call for every frame in turn.
    pub fn at(&mut self, f: i32, show: bool) -> Result<Option<Picture>, Diagnostic> {
        if f < self.next || self.header.frames.is_some_and(|x| f > x[1]) {
            return Ok(None);
        }
        self.frame(show).map(Some)
    }
    /// How the air moves now, at the center of every coarse cell.
    pub fn wind(&self) -> (Grid, Vec<[f32; 4]>) {
        let (g, gas) = (self.gas.grid, self.gas.read());
        let at = |axis: usize, c: [usize; 3]| {
            let n = g.face_n(axis);
            let i = |c: [usize; 3]| (c[2] * n[1] + c[1]) * n[0] + c[0];
            let mut d = c;
            d[axis] += 1;
            (0.5 * (gas.u[axis][i(c)] + gas.u[axis][i(d)])) as f32
        };
        (
            g,
            (0..g.cells())
                .map(|i| {
                    let c = [i % g.n[0], i / g.n[0] % g.n[1], i / (g.n[0] * g.n[1])];
                    [at(0, c), at(1, c), at(2, c), 0.0]
                })
                .collect(),
        )
    }
    /// Whether the program wants to know what moves, and so what flies off the water: see `drops`.
    pub fn loses(&self) -> bool {
        self.detail.loses()
    }
    /// Drops in the air when the coming frame begins, from `water::Run::flying`.
    pub fn drops(&mut self, drops: Vec<([f32; 3], [f32; 3], u32, f32)>) {
        self.drops = drops;
    }
    /// For `lose`: everything that moves by itself during the coming frame, each piece and bit, and of grains and drops
    /// a sample in which each stands for as many as it takes.
    fn strew(&mut self) -> Result<(), Diagnostic> {
        use stoked_sim::detail::Body;
        if !self.detail.loses() {
            return Ok(());
        }
        const STILL: f64 = 0.05; // m/s
        let (span, f) = (self.clock.frame_seconds(), (self.next - self.scene.frames[0]).max(0) as usize);
        let g = self.gas.grid;
        let (low, high) = (g.origin, g.origin + DVec3::from(g.n.map(|n| n as f64)) * g.h);
        let inside = |p: DVec3| p.cmpge(low).all() && p.cmplt(high).all();
        let whole = |kind: f32, i: usize, volume: f64, a: DVec3, b: DVec3| {
            let v = (b - a) / span;
            (inside(a) && v.length() > STILL && v.length() < 500.0).then(|| Body {
                p: a.as_vec3().to_array(),
                size: (volume * 3.0 / (4.0 * std::f64::consts::PI)).cbrt_() as f32,
                v: v.as_vec3().to_array(),
                weight: 1.0,
                kind,
                id: i as f32,
                holds: volume as f32,
                pad: 0.0,
            })
        };
        let at = |poses: &[stoked_core::scene::Pose], c: DVec3| {
            [f.saturating_sub(1), f].map(|k| poses[k.min(poses.len() - 1)].point(c))
        };
        let made = self.made;
        let mut all: Vec<Body> = made
            .rubble
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let [a, b] = at(&r.poses, r.center);
                whole(1.0, i, r.volume, a, b)
            })
            .collect();
        all.extend(made.crumbs.iter().enumerate().filter_map(|(i, (volume, poses))| {
            let [a, b] = at(poses, DVec3::ZERO);
            whole(2.0, i + made.rubble.len(), *volume, a, b)
        }));
        // A number of its own decides whether a grain is asked, so that the same ones are from frame to frame and their
        // trails hang together.
        let pick = |list: Vec<(DVec3, DVec3, u32, f64, f64)>, kind: f32| -> Vec<Body> {
            let list: Vec<_> = list.into_iter().filter(|x| inside(x.0) && x.1.length() > STILL).collect();
            let share = (SAMPLE as f64 / list.len().max(1) as f64).min(1.0);
            list.into_iter()
                .filter(|x| share >= 1.0 || stoked_core::rng::uniform(x.2 as u64, "strewn") < share)
                .map(|(p, v, id, size, holds)| Body {
                    p: p.as_vec3().to_array(),
                    size: size as f32,
                    v: v.as_vec3().to_array(),
                    weight: (1.0 / share) as f32,
                    kind,
                    id: (id & 0xffffff) as f32,
                    holds: holds as f32,
                    pad: 0.0,
                })
                .collect()
        };
        for pile in made.piles.iter().filter(|p| (p.first..=p.last).contains(&(self.next - 1))) {
            let volume = 0.6 * pile.gap.powi_(3);
            all.extend(pick(
                pile.live(self.next - 1)?
                    .iter()
                    .map(|s| (pile.place(s), DVec3::from(s.v.map(f64::from)), s.id, 0.5 * pile.gap, volume))
                    .collect(),
                3.0,
            ));
        }
        let round = |r: f64| 4.0 / 3.0 * std::f64::consts::PI * r.powi_(3);
        all.extend(pick(
            std::mem::take(&mut self.drops)
                .into_iter()
                .map(|(p, v, id, r)| {
                    (DVec3::from(p.map(f64::from)), DVec3::from(v.map(f64::from)), id, r as f64, round(r as f64))
                })
                .collect(),
            4.0,
        ));
        self.detail.set_bodies(&all, self.clock.seconds(self.next as f64) - span)
    }
    fn feels(&self) -> bool {
        !(self.made.rubble.is_empty()
            && self.made.events.is_empty()
            && self.made.piles.is_empty()
            && self.made.sheets.is_empty())
    }
    fn feeling<'b>(&self, reach: &'b [f64], shut: &'b [bool]) -> Feel<'b>
    where
        'a: 'b,
    {
        Feel {
            made: self.made,
            grid: self.gas.grid,
            span: self.clock.frame_seconds(),
            start: self.scene.frames[0],
            old: self.header.carry == Carry::Old,
            reach,
            shut,
        }
    }
    /// Tell the gas what the pieces do during the coming frame.
    fn feel(&mut self) -> Result<(), Diagnostic> {
        if !self.feels() {
            return Ok(());
        }
        // Mostly it is there already: see `frame`.
        let felt = match self.ahead.take() {
            Some(x) if x.frame == self.next => x,
            x => self.feeling(&self.reach, &self.shut).felt(self.next, x.map(|x| x.fields).unwrap_or_default())?,
        };
        self.detail.finish()?;
        self.matter.set(&felt.fields[0], &felt.fields[1], &felt.events, self.header.bits);
        self.room = felt.fields;
        Ok(())
    }
    /// Simulate the next frame. What each cell looks like, if `show`.
    pub fn frame(&mut self, show: bool) -> Result<Picture, Diagnostic> {
        self.begin()?;
        // While the card works on this frame, the other cores work out what the pieces do in the next one.
        let coming = self.next + 1;
        if !self.feels() || coming > self.header.frames.map_or(self.scene.frames[1], |x| x[1].min(self.scene.frames[1]))
        {
            return self.play(show);
        }
        let (room, reach, shut) =
            (std::mem::take(&mut self.room), std::mem::take(&mut self.reach), std::mem::take(&mut self.shut));
        let feel = self.feeling(&reach, &shut);
        let (played, felt) = std::thread::scope(|s| {
            let next = s.spawn(|| feel.felt(coming, room));
            (self.play(show), next.join().expect("the pieces' part of the next frame"))
        });
        // What went wrong ahead is said when that frame is asked for, which will try it again.
        (self.reach, self.shut, self.ahead) = (reach, shut, felt.ok());
        played
    }
    /// What has to be told to the card before a frame.
    fn begin(&mut self) -> Result<(), Diagnostic> {
        let start = self.clock.seconds(self.next as f64);
        let moving: Vec<_> = self.scene.objects.iter().filter(|o| o.poses.len() > 1 && !o.ghost).collect();
        if !moving.is_empty() {
            let [coarse, fine] = std::array::from_fn(|i| {
                let (g, mut w) = (if i == 0 { self.gas.grid } else { self.grid }, self.still[i].clone());
                for o in &moving {
                    w.add(&g, o, &self.clock, start);
                }
                w
            });
            // Nothing to do unless something crossed into another cell.
            if self.last.as_ref().is_none_or(|l| *l != fine.solid) {
                // After a frame without a picture `rouse` may still be reading the coarse walls.
                self.detail.finish()?;
                self.gas.set_walls(&coarse);
                self.detail.set_walls(&fine)?;
                // What was worked out ahead went by the old ones.
                if self.shut != coarse.solid {
                    self.ahead = None;
                    self.shut = coarse.solid;
                }
                self.last = Some(fine.solid);
            }
        }
        self.feel()?;
        self.strew()
    }
    /// The card's part of a frame.
    fn play(&mut self, show: bool) -> Result<Picture, Diagnostic> {
        let (span, start) = (self.clock.frame_seconds(), self.clock.seconds(self.next as f64));
        let dt = span / self.header.steps as f64;
        let p = Params {
            curl: self.header.curl,
            billows: self.header.billows,
            billow_size: self.header.billow_size,
            steady: self.header.churn > 0.0,
            keen: self.header.carry == Carry::Exact,
            calm: stoked_sim::gas::CALM,
            ..Params::default()
        };
        for i in 0..self.header.steps {
            let m = self.moment(start + (i as f64 + 1.0 - self.header.steps as f64) * dt, dt);
            self.gas.set_moment(&m);
            self.gas.ask(self.check || show && i + 1 == self.header.steps && self.asks);
            let s = self.gas.step(&p, dt, 1e-3)?;
            (self.iterations, self.solves) = (self.iterations + s.iterations, self.solves + 1);
            if s.at_limit {
                (self.at_limit, self.left) = (self.at_limit + 1, self.left.max(s.after / s.before));
            }
            self.detail.step(&self.gas, &m)?;
        }
        self.fastest = self.fastest.max(self.gas.max_speed());
        // Every sixth frame: asking costs as much as a tenth of a step, and the wind takes longer than that to run
        // away.
        if self.next % 6 == 0 {
            let rough = self.gas.roughness()?;
            self.roughest = self.roughest.max(rough);
            if rough > stoked_sim::gas::ROUGH {
                if self.noisy == 0 {
                    self.noisy_from = self.next;
                }
                self.noisy += 1;
            }
        }
        // `inform` is still writing the coarse smoke when `step` returns: wait, or the totals may be torn.
        if let Some(to) = std::env::var_os("STOKED_TOTALS") {
            self.detail.finish()?;
            self.totals(std::path::Path::new(&to))?;
        }
        self.next += 1;
        if !show && !self.check {
            return Ok(Picture::default());
        }
        let m = self.moment(start, dt);
        let made = if show {
            self.detail.picture(&self.gas, &m)?
        } else {
            self.detail.finish()?;
            Picture::default()
        };
        let odd = self.gas.answers();
        self.gas.ask(false);
        if odd != [0; 5] {
            self.odd.push((self.next - 1, odd));
        }
        if show {
            self.nothing = self.gives && !self.detail.used()?;
            self.fell = self.detail.fell()?;
            self.waited = self.fell.map_or(0.0, |f| self.waited.max(f.waits));
        }
        Ok(made)
    }
    /// With STOKED_TOTALS=FOLDER: a line of totals a frame, and what each block of 8 x 8 x 8 cells holds, so that two
    /// machines can be compared long before a picture shows anything. One pair of files per grid: NXxNYxNZ.txt (frame,
    /// smoke, heat, flame, speed squared) and .f32 (smoke, heat, flame).
    fn totals(&self, to: &std::path::Path) -> Result<(), Diagnostic> {
        use std::io::Write;
        let (gas, n) = (self.gas.read(), self.gas.grid.n);
        let failed = |e: std::io::Error| Diagnostic::error("NO_TOTALS", to.display().to_string(), e.to_string());
        let sum = |v: &Vec<f64>| v.iter().sum::<f64>();
        let motion: f64 = gas.u.iter().flatten().map(|v| v * v).sum();
        std::fs::create_dir_all(to).map_err(failed)?;
        let open = |kind: &str| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(to.join(format!("{}x{}x{}.{kind}", n[0], n[1], n[2])))
                .map_err(failed)
        };
        writeln!(
            open("txt")?,
            "{} {:.9e} {:.9e} {:.9e} {:.9e}",
            self.next,
            sum(&gas.soot),
            sum(&gas.heat),
            sum(&gas.flame),
            motion
        )
        .map_err(failed)?;
        let m = n.map(|x| x.div_ceil(8));
        let mut blocks = vec![0f64; 3 * m[0] * m[1] * m[2]];
        for (k, field) in [&gas.soot, &gas.heat, &gas.flame].into_iter().enumerate() {
            for (i, v) in field.iter().enumerate() {
                let c = [i % n[0] / 8, i / n[0] % n[1] / 8, i / (n[0] * n[1]) / 8];
                blocks[((k * m[2] + c[2]) * m[1] + c[1]) * m[0] + c[0]] += v;
            }
        }
        open("f32")?
            .write_all(&blocks.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect::<Vec<_>>())
            .map_err(failed)
    }
}

/// With STOKED_PROFILE set: where the GPU's time went, worst first.
impl Drop for Run<'_> {
    fn drop(&mut self) {
        let Some(mut all) = self.detail.profile.take() else { return };
        for (k, v) in self.gas.profile.take().unwrap_or_default() {
            let e = all.entry(k).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        eprintln!(
            "grid {:?}, {:.0}% of fine tiles busy, {:.2} s on the GPU",
            self.grid.n,
            100.0 * self.detail.busy().unwrap_or(0.0),
            all.iter().map(|x| x.1.0).sum::<f64>()
        );
        for (name, (s, n)) in all.iter().take(14) {
            eprintln!("  {name:<28}{:8.1} ms {n:6} runs {:8.3} ms each", s * 1e3, s * 1e3 / *n as f64);
        }
    }
}

/// What the pieces do to the gas during a frame: how full each cell is and how that moves, what is given off there, and
/// where debris starts.
struct Felt {
    frame: i32,
    fields: [Vec<[f32; 4]>; 2],
    events: Vec<Spot>,
}
/// All that this hangs on. It is apart from `Run`, so that it can be worked out for the next frame while the card is
/// busy with this one.
struct Feel<'a> {
    made: &'a Made,
    grid: Grid,
    span: f64,
    start: i32,
    old: bool,
    reach: &'a [f64],
    shut: &'a [bool],
}
impl Feel<'_> {
    /// All of it for frame `next`, in the room that is handed over.
    fn felt(&self, next: i32, room: [Vec<[f32; 4]>; 2]) -> Result<Felt, Diagnostic> {
        let (g, span, f) = (self.grid, self.span, (next - self.start).max(0) as usize);
        let ([mut filled, mut harm], mut events) = (room, vec![]);
        for v in [&mut filled, &mut harm] {
            v.resize(g.cells(), [0.0; 4]);
            v.par_iter_mut().for_each(|c| *c = [0.0; 4]);
        }
        let (low, high) = (g.origin, g.origin + DVec3::from(g.n.map(|n| n as f64)) * g.h);
        let cell = g.h.powi_(3);
        let (made, reach) = (self.made, self.reach);
        pour(&g, &mut filled, made.rubble.len(), |i, put| {
            let r = &made.rubble[i];
            let pose = |k: usize| r.poses[k.min(r.poses.len() - 1)];
            let (a, b) = (pose(f.saturating_sub(1)), pose(f));
            // Out of the gas's reach.
            let (m, far) = ((a.point(r.center) + b.point(r.center)) / 2.0, DVec3::splat(reach[i] + 2.0 * g.h));
            if (m + far).cmplt(low).any() || (m - far).cmpgt(high).any() {
                return;
            }
            // Crushed: gone from the scene.
            if (0..3).any(|k| pose(f.saturating_sub(k)).point(r.center).z < r.center.z - 500.0) {
                return;
            }
            let share = r.volume / r.points.len() as f64 / cell;
            for p in &r.points {
                let (x, y) = (a.point(*p), b.point(*p));
                let v = (y - x) / span * share;
                put((x + y) / 2.0, [v.x, v.y, v.z, share]);
            }
        });
        // Grains take the air with them, and heaps are in its way.
        for pile in self.made.piles.iter().filter(|p| (p.first..=p.last).contains(&next)) {
            let share = 0.6 * pile.gap.powi_(3) / cell;
            let live = pile.live(next)?;
            pour(&g, &mut filled, live.len(), |i, put| {
                let g = &live[i];
                let v = g.v.map(|x| f64::from(x) * share);
                put(pile.place(g), [v[0], v[1], v[2], share]);
            });
        }
        // Cloth is a wall one cell thick. The solver closes a face by exp(-1200 dt share), and a sheet gives its faces
        // half its share or more.
        for s in &self.made.sheets {
            let full = if s.porous > 0.0 { (-2.0 * s.porous.ln_() / 12.0).min(1.0) } else { 1.0 };
            if full <= 0.0 {
                continue;
            }
            let [a, b] = [f.saturating_sub(1), f].map(|k| &s.shapes[k.min(s.shapes.len() - 1)]);
            pour(&g, &mut filled, s.triangles.len(), |i, put| {
                let t = &s.triangles[i];
                let at = |x: &Vec<[f32; 3]>| t.map(|i| DVec3::from(x[i as usize].map(f64::from)));
                let (a, b) = (at(a), at(b));
                let [u, v] = [b[1] - b[0], b[2] - b[0]];
                let m = ((u.length().max(v.length()).max((v - u).length()) / (0.5 * g.h)).ceil() as usize).clamp(1, 64);
                let share = full * 0.5 * u.cross(v).length() / (m * m) as f64 / (g.h * g.h);
                // The middles of m x m small triangles, half of them upside down.
                for i in 0..m {
                    for j in 0..m - i {
                        for up in 0..=usize::from(i + j + 1 < m) {
                            let k = (1.0 + up as f64) / 3.0;
                            let (p, q) = ((i as f64 + k) / m as f64, (j as f64 + k) / m as f64);
                            let on = |x: [DVec3; 3]| x[0] + (x[1] - x[0]) * p + (x[2] - x[0]) * q;
                            let (x, y) = (on(a), on(b));
                            let v = (y - x) / span * share;
                            put((x + y) / 2.0, [v.x, v.y, v.z, share]);
                        }
                    }
                }
            });
        }
        // A source is as wide as what it gives off: a ball that holds the air pressed out or the gas let off, a disc as
        // large as the face that tore. The grid only has to show it, so its amount and its shape do not hang on the
        // size of the cells. Before, every source filled eight cells, however large they were.
        let (old, shut) = (self.old, self.shut);
        let mut give = |p: [f32; 3], volume: f64, area: f64, x: [f64; 4]| {
            let p = DVec3::from(p.map(f64::from));
            if old {
                return at_one(&g, &mut harm, p, x);
            }
            // 1.64 and 1.5: a ball that thins out toward its edge is as dense in the middle as an even one of radius 1,
            // or an even disc.
            let wide = (1.64 * (volume * 3.0 / (4.0 * std::f64::consts::PI)).cbrt_())
                .max(1.5 * (area / std::f64::consts::PI).sqrt());
            ball(&g, &mut harm, |i| if shut[i] { 0.0 } else { 1.0 - f64::from(filled[i][3]).min(1.0) }, p, wide, x)
        };
        for (_, p, x) in self.made.pressed.iter().filter(|x| x.0 == next) {
            give(*p, *x as f64, 0.0, [0.0, 0.0, 0.0, *x as f64 / span / cell]);
        }
        for e in self.made.events.iter().filter(|e| e.frame == next && e.gas > 0.0) {
            give(e.what.p, e.gas as f64, 0.0, [0.0, 0.0, e.gas as f64 / span / cell, 0.0]);
        }
        for e in self.made.events.iter().filter(|e| e.frame == next && e.energy > 0.0) {
            // Crushing concrete to gravel takes some fifty kilojoules per square meter of fresh surface.
            let area = e.energy as f64 / 5e4;
            give(e.what.p, 0.0, area, [0.0, e.energy as f64 / 1000.0 / span / cell, 0.0, 0.0]);
            events.push((e.what.p, e.what.v, (area / span) as f32, (area.sqrt() as f32).clamp(0.1, 1.0)));
        }
        for e in self.made.events.iter().filter(|e| e.frame == next && e.what.area > 0.0) {
            let w = e.what.area as f64 / span;
            give(e.what.p, 0.0, e.what.area as f64, [w / cell, 0.0, 0.0, 0.0]);
            events.push((e.what.p, e.what.v, w as f32, e.what.area.sqrt().min(1.0)));
        }
        // Everything saturates in a fully packed cell.
        filled.par_iter_mut().for_each(|c| {
            if c[3] > 1.0 {
                let k = 1.0 / c[3];
                for x in c {
                    *x *= k;
                }
            }
        });
        Ok(Felt { frame: next, fields: [filled, harm], events: merged(events, EVENTS, g.h) })
    }
}

type Spot = ([f32; 3], [f32; 3], f32, f32);
/// At most `most` places where debris starts: when there are more, those close together become one, as heavy as all.
fn merged(mut events: Vec<Spot>, most: usize, mut near: f64) -> Vec<Spot> {
    while events.len() > most {
        let mut by: BTreeMap<[i32; 3], Spot> = Default::default();
        for (p, v, w, size) in events {
            let to = by.entry(p.map(|x| (x as f64 / near).floor() as i32)).or_insert(([0.0; 3], [0.0; 3], 0.0, 0.0));
            let all = to.2 + w;
            let share = if all > 0.0 { w / all } else { 1.0 };
            for a in 0..3 {
                to.0[a] += (p[a] - to.0[a]) * share;
                to.1[a] += (v[a] - to.1[a]) * share;
            }
            (to.2, to.3) = (all, to.3.max(size).max(near as f32 / 2.0));
        }
        events = by.into_values().collect();
        near *= 2.0;
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_report_shows_what_ran() {
        let e = |code: &str| {
            Effect { header: serde_json::from_str(r#"{"min": [0, 0, 0], "size": [1, 1, 1], "open": [true, true, true, true, true, true], "cell": 0.1, "wisps": 0.4, "controls": {"lift": 1}}"#).unwrap(), code: format!("/*{{\"cell\": 0.1, \"wisps\": 0.4, \"controls\": {{\"lift\": 1}}}}*/{code}"), file: "a.metal".into() }
        };
        let mut a = e("one").with(&[("lift".to_string(), 3.0)].into()).unwrap();
        a.header.cell *= 2.0;
        let (a, b) = (a.settings(), e("two").settings());
        assert!(a["cell"] == 0.2 && a["wisps"] == 0.4 && a["controls"]["lift"] == 3.0 && a["code"] != b["code"], "{a}");
    }
    /// Floors much thinner than a cell come down on each other. What leaves through the sides must be the room lost
    /// between them: most of it, for the floors carry the air along (thin ones leak a little), and `crush` is that same
    /// air: a program that lets it out as well has half as much again too much.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn closing_floors_push_out_the_room_between_them() {
        use stoked_core::{DQuat, scene::Pose};
        let scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [30, 1], "frames": [1, 40], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": []})).unwrap();
        // Panels of 2 x 2 x 0.2 m, each going down at a speed of its own.
        let panel = |c: DVec3, speed: f64| crate::steps::Rubble {
            volume: 0.8,
            center: c,
            points: (0..64)
                .map(|i| c + DVec3::new((i % 8) as f64 * 0.25 - 0.875, (i / 8) as f64 * 0.25 - 0.875, 0.0))
                .collect(),
            poses: (0..40)
                .map(|k| Pose { p: DVec3::new(0.0, 0.0, -speed * k as f64 / 30.0), q: DQuat::IDENTITY })
                .collect(),
        };
        // Air that leaves the block x, y in 14..34 below `top` in one second, as a share of `real`.
        let play = |rubble: Vec<crate::steps::Rubble>, twice: bool, top: &dyn Fn(f64) -> f64, real: f64| {
            let made = Made {
                pressed: crate::breaks::pressed(&rubble, &|_| true, 40)
                    .into_iter()
                    .map(|(k, p, x)| (1 + k as i32, p.as_vec3().to_array(), x as f32))
                    .collect(),
                rubble,
                ..Made::default()
            };
            let header = serde_json::from_value(serde_json::json!({"min": [0, 0, 0], "size": [48, 48, 32], "cell": 0.5, "ratio": 2, "steps": 3, "open": [true, true, true, true, false, true], "controls": {"twice": f64::from(u8::from(twice))}})).unwrap();
            let code = "void react(thread Gas &g, Point at, constant Params &P) { g.expand += P.twice * at.crush; } void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) {}";
            let mut run = Run::new(&scene, &made, &Effect { header, code: code.into(), file: "test".into() }).unwrap();
            let mut sum = 0.0;
            for k in 0..30 {
                run.frame(false).unwrap();
                let (g, x, top) = (run.gas.grid, run.gas.read(), top(k as f64 / 30.0));
                let face = |a: usize, c: [usize; 3]| {
                    let n = g.face_n(a);
                    x.u[a][(c[2] * n[1] + c[1]) * n[0] + c[0]]
                };
                for z in 0..g.n[2] {
                    let share = (top - z as f64).clamp(0.0, 1.0);
                    for i in 14..34 {
                        sum += share
                            * (face(0, [34, i, z]) - face(0, [14, i, z]) + face(1, [i, 34, z]) - face(1, [i, 14, z]))
                            / 30.0;
                    }
                }
            }
            sum / real
        };
        // Five floors 4 m apart and 20 m wide, the lowest on the ground, each gap closing at 3 m/s: 4 gaps x 400 m2 x 3
        // m.
        let floors = || {
            (0..500)
                .map(|i| {
                    panel(
                        DVec3::new(
                            15.0 + 2.0 * (i % 10) as f64,
                            15.0 + 2.0 * (i / 10 % 10) as f64,
                            0.6 + 4.0 * (i / 100) as f64,
                        ),
                        3.0 * (i / 100) as f64,
                    )
                })
                .collect::<Vec<_>>()
        };
        let top = |t: f64| 16.6 - 12.0 * t;
        let (once, twice) = (play(floors(), false, &top, 4800.0), play(floors(), true, &top, 4800.0));
        println!("closing floors: {once:.2} of the room lost, with `crush` added to `expand` {twice:.2}");
        assert!((0.7..1.1).contains(&once) && twice > once + 0.5, "{once} {twice}");
        // Panels far apart that fall through open air press nothing together: there is no air to let out.
        let loose: Vec<_> = (0..9)
            .map(|i| panel(DVec3::new(16.0 + 8.0 * (i % 3) as f64, 16.0 + 8.0 * (i / 3) as f64, 18.0), 10.0))
            .collect();
        let sum = crate::breaks::pressed(&loose, &|_| true, 40).iter().map(|x| x.2).sum::<f64>();
        assert!(sum < 0.02 * 9.0 * 4.0 * 13.0, "{sum} m3 pressed out of open air");
    }
    /// What breaks, is pressed together and is let off decides how much dust there is, not how fine the grid is: beside
    /// the ground, inside a falling slab thicker than a cell, large and small. Every total within 2% of what was asked
    /// for.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn sources_give_the_same_on_every_grid() {
        use stoked_core::{DQuat, scene::Pose};
        let scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [30, 1], "frames": [1, 40], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": []})).unwrap();
        let play = |cell: f64, ratio: usize| {
            // A slab of 6 x 6 x 1 m comes down at 6 m/s, and everything happens in it, under it and at its edge.
            let slab = crate::steps::Rubble {
                volume: 36.0,
                center: DVec3::new(6.4, 6.4, 8.0),
                points: (0..60 * 60 * 10)
                    .map(|i| {
                        DVec3::new(
                            3.45 + 0.1 * (i % 60) as f64,
                            3.45 + 0.1 * (i / 60 % 60) as f64,
                            7.55 + 0.1 * (i / 3600) as f64,
                        )
                    })
                    .collect(),
                poses: (0..40).map(|k| Pose { p: DVec3::new(0.0, 0.0, -0.2 * k as f64), q: DQuat::IDENTITY }).collect(),
            };
            let mut made = Made { rubble: vec![slab], ..Made::default() };
            for k in 0..60 {
                let r = |s: u64| ((k * 7 + s) as f64 * 0.618034).fract();
                let frame = 2 + (k % 20) as i32;
                let p = [
                    (3.0 + 7.0 * r(1)) as f32,
                    (3.0 + 7.0 * r(2)) as f32,
                    if k % 3 == 0 { 0.02 } else { (8.0 - 0.2 * f64::from(frame) + r(3) - 0.5) as f32 },
                ];
                let what = |area: f32| stoked_sim::rigid::Break { bond: 0, p, v: [0.0; 3], area };
                let size = (0.02 * 200f64.powf_(r(4))) as f32;
                match k % 4 {
                    0 | 1 => made.pressed.push((frame, p, size)),
                    2 => {
                        made.events.push(crate::steps::Event { frame, what: what(size), gas: 0.0, energy: 5e4 * size })
                    }
                    _ => made.events.push(crate::steps::Event { frame, what: what(0.0), gas: size, energy: 0.0 }),
                }
            }
            let ask: f64 = made.pressed.iter().map(|x| 3.0 * f64::from(x.2)).sum::<f64>()
                + made
                    .events
                    .iter()
                    .map(|e| f64::from(e.what.area) + f64::from(e.gas) + 0.01 * f64::from(e.energy) / 1000.0)
                    .sum::<f64>();
            let header = serde_json::from_value(serde_json::json!({"min": [0, 0, 0], "size": [12.8, 12.8, 12.8], "cell": cell, "ratio": ratio, "steps": 3, "open": [false, false, false, false, false, true]})).unwrap();
            let code = "void react(thread Gas &g, Point at, constant Params &P) { g.smoke += (3 * at.crush + at.broke + at.blast + 0.01 * at.hit) * at.dt; } void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) {}";
            let mut run = Run::new(&scene, &made, &Effect { header, code: code.into(), file: "test".into() }).unwrap();
            for _ in 0..24 {
                run.frame(false).unwrap();
            }
            run.detail.finish().unwrap();
            run.gas.read().soot.iter().sum::<f64>() * run.gas.grid.h.powi_(3) / ask
        };
        let got = [(0.2, 1), (0.2, 2), (0.2, 4), (0.4, 1), (0.8, 1)].map(|(c, r)| (c, r, play(c, r)));
        println!("sources: cell, ratio, given of what was asked for: {got:?}");
        assert!(got.iter().all(|x| (x.2 - 1.0).abs() < 0.02), "{got:?}");
    }
    #[test]
    fn a_box_that_became_larger_is_told() {
        let boxed = |size: [f64; 3], cell: f64| {
            let header = serde_json::from_value(serde_json::json!({"min": [0, 0, 0], "size": size, "cell": cell, "ratio": 1, "open": [true, true, true, true, true, true]})).unwrap();
            Effect { header, code: String::new(), file: "veil.metal".into() }.grown()
        };
        // Blocks of 128 m: a layer 24 m deep becomes five times as deep.
        let told = boxed([1024.0, 24.0, 512.0], 8.0).unwrap();
        assert!(told.contains("veil.metal: the box is [1024.0, 128.0, 512.0] m, not [1024.0, 24.0, 512.0]"), "{told}");
        assert!(told.contains("= 128 m"), "{told}");
        assert_eq!(boxed([1024.0, 128.0, 512.0], 8.0), None);
        assert_eq!(boxed([1000.0, 120.0, 500.0], 8.0), None);
    }
    #[test]
    fn a_push_that_reads_nothing_is_told() {
        let e = |head: &str, push: &str| {
            Effect { header: serde_json::from_str(&format!(r#"{{"min": [0, 0, 0], "size": [1, 1, 1], "open": [true, true, true, true, true, true], "cell": 0.1{head}}}"#)).unwrap(), code: format!("void react(thread Gas &g) {{ g.dye += 1; }}\nvoid push(thread float3 &v, Gas g) {{ {push} }}\nvoid look() {{ g.age; }}"), file: "a.metal".into() }.blind()
        };
        assert!(e("", "v.z += g.smoke;").is_none() && e("", "v.z += g.dye;").unwrap().contains("marks"));
        assert!(
            e(r#", "marks": true"#, "v.z += g.dye;").is_none()
                && e(r#", "marks": true"#, "v.z += g.age;").unwrap().contains("calms")
        );
        // `settle` is its old name.
        for name in ["calms", "settle"] {
            assert!(e(&format!(r#", "marks": true, "{name}": 3"#), "v.z += g.age;").is_none());
        }
    }
    /// Gas pours out on one side of a sheet that spans a box from wall to wall. Tight cloth keeps the smoke there, open
    /// cloth lets it by, and a sheet that moves pushes the air ahead of it.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn cloth_holds_back_gas() {
        let scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 40], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": []})).unwrap();
        // How much smoke is beyond the sheet, as a share of all, and the air's speed along x just ahead of it.
        let play = |porous: Option<f64>, speed: f64, source: f64| {
            let mut made = Made::default();
            let quad =
                |x: f64| [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]].map(|p| [x as f32, p[0], p[1]]).to_vec();
            if let Some(porous) = porous {
                made.sheets.push(crate::steps::Sheet {
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                    shapes: (0..40).map(|k| quad(4.1 + speed * k as f64 / 24.0)).collect(),
                    porous,
                });
            }
            let header = serde_json::from_value(serde_json::json!({"min": [0, 0, 0], "size": [8, 8, 8], "cell": 0.25, "steps": 4, "open": [true, true, false, false, false, false], "controls": {"flow": source}})).unwrap();
            let code = "void react(thread Gas &g, Point at, constant Params &P) { if (at.p.x > 1 && at.p.x < 2) { g.smoke = max(g.smoke, 1.0f); g.expand += P.flow; } } void push(thread float3 &v, Gas g, Point at, constant Params &P) {} void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
            let mut run = Run::new(&scene, &made, &Effect { header, code: code.into(), file: "test".into() }).unwrap();
            for _ in 0..36 {
                run.frame(false).unwrap();
            }
            let (g, gas, (_, wind)) = (run.gas.grid, run.gas.read(), run.wind());
            let ahead = 4.1 + speed * 1.5;
            let (mut beyond, mut all, mut v, mut n) = (0.0, 0.0, 0.0, 0);
            for i in 0..g.cells() {
                let x = g.center(g.cell(i)).x;
                all += gas.soot[i];
                if x > ahead + 0.5 {
                    beyond += gas.soot[i];
                }
                if (ahead + 0.5..ahead + 1.0).contains(&x) {
                    v += f64::from(wind[i][0]);
                    n += 1;
                }
            }
            (beyond / all.max(1e-9), v / f64::from(n))
        };
        // Air in the box starts slowly, for all of it must be set going: at a flow of 6 the front has not reached the
        // line behind the sheet after 36 frames. The old carrying passed only because it smeared the front. 8 brings it
        // there, and presses harder on the tight sheet.
        let (free, tight, open) = (play(None, 0.0, 8.0), play(Some(0.0), 0.0, 8.0), play(Some(0.8), 0.0, 8.0));
        println!("beyond the sheet: none {free:?}, tight {tight:?}, open {open:?}");
        assert!(free.0 > 0.02 && tight.0 < 1e-3 * free.0, "{free:?} {tight:?}");
        assert!(tight.1 < 0.02 * free.1 && (0.1..0.6).contains(&(open.1 / free.1)), "{free:?} {tight:?} {open:?}");
        let (pushed, porous) = (play(Some(0.0), 1.0, 0.0), play(Some(0.9), 1.0, 0.0));
        println!("ahead of a sheet at 1 m/s: tight {pushed:?}, open {porous:?}");
        assert!((pushed.1 - 1.0).abs() < 0.15, "{pushed:?}");
    }
    /// What moves leaves just what the program says, along its way and nowhere else: a falling piece and a bit of
    /// debris each their own, and of too many drops a sample that stands for all.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn things_that_move_leave_what_the_program_says() {
        use stoked_core::{DQuat, scene::Pose};
        let scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [25, 1], "frames": [1, 40], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": []})).unwrap();
        // 5 m/s down, from 14 m.
        let poses = |x: f64| {
            (0..40)
                .map(|k| Pose { p: DVec3::new(x, 8.0, 14.0 - 0.2 * k as f64), q: DQuat::IDENTITY })
                .collect::<Vec<_>>()
        };
        let made = Made {
            rubble: vec![crate::steps::Rubble {
                volume: 0.1,
                center: DVec3::ZERO,
                points: vec![DVec3::ZERO],
                poses: poses(4.0),
            }],
            crumbs: vec![(0.001, poses(12.0))],
            ..Made::default()
        };
        let run = |code: &str, drops: usize| {
            let header = serde_json::from_value(serde_json::json!({"min": [0, 0, 0], "size": [16, 16, 16], "cell": 0.25, "ratio": 2, "steps": 2, "falling": 1000, "load": 0.05, "open": [true, true, true, true, true, true]})).unwrap();
            let code = format!(
                "void react(thread Gas &g, Point at, constant Params &P) {{}} void push(thread float3 &v, Gas g, Point at, constant Params &P) {{}} void look(thread Look &l, Gas g, Point at, constant Params &P) {{ l.density = g.smoke; }} Loss lose(Parent w, Point at, constant Params &P) {{ {code} }}"
            );
            let mut run = Run::new(&scene, &made, &Effect { header, code, file: "test".into() }).unwrap();
            let mut last = None;
            for k in 0..22 {
                if k < 20 {
                    run.drops(
                        (0..drops)
                            .map(|i| {
                                let u = |n: &str| stoked_core::rng::uniform(i as u64, n) as f32;
                                (
                                    [2.0 + 12.0 * u("x"), 1.0 + 2.0 * u("y"), 2.0 + 12.0 * u("z")],
                                    [1.0, 0.0, 0.0],
                                    i as u32,
                                    0.002,
                                )
                            })
                            .collect(),
                    );
                }
                last = Some(run.frame(k == 21).unwrap());
            }
            (last.unwrap(), run.fell.unwrap(), run.grid)
        };
        let room = 0.25f64.powi_(3);
        let sum = |p: &Picture, g: &Grid, on: &dyn Fn(DVec3) -> bool| {
            p.cells
                .iter()
                .enumerate()
                .filter(|(i, _)| on(g.center(g.cell(*i))))
                .map(|(_, c)| c[0].to_f64())
                .sum::<f64>()
                * room
        };
        // 21 frames in motion, the first of the 22 having none before it; what the last step left is not in the gas
        // yet.
        let (p, f, g) = run("return Loss{w.kind == PIECE ? 0.5f : w.kind == DEBRIS ? 0.1f : 0.0f, 0, 0, 0, 0};", 0);
        let (piece, debris, all) = (
            sum(&p, &g, &|c| (c.x - 4.0).hypot(c.y - 8.0) < 1.5),
            sum(&p, &g, &|c| (c.x - 12.0).hypot(c.y - 8.0) < 1.0),
            sum(&p, &g, &|_| true),
        );
        println!("piece {piece:.4}, debris {debris:.4}, all {all:.4}, {f:?}");
        let time = 20.5 * 0.04;
        assert!(
            (piece / (0.5 * time) - 1.0).abs() < 0.03
                && (debris / (0.1 * time) - 1.0).abs() < 0.03
                && (all - piece - debris).abs() < 0.02 * all,
            "{piece} {debris} {all}"
        );
        // Three times as many drops as are asked.
        let (p, f, g) = run("return Loss{w.kind == DROP ? 1e-5f : 0.0f, 0, 0, 0, 0};", 300_000);
        let (all, want) = (sum(&p, &g, &|c| c.y < 5.0), 300_000.0 * 1e-5 * 20.0 * 0.04);
        println!("drops {all:.4} for {want:.4}, {f:?}");
        assert!((all / want - 1.0).abs() < 0.02, "{all} for {want}");
        // Grit goes to specks, and all of it is somewhere.
        let (p, f, g) = run("return Loss{0, w.kind == PIECE ? 0.5f : 0.0f, 0.0005, 5, 0};", 0);
        let there = sum(&p, &g, &|_| true) + f.waits + f.carried + f.landed + f.gone;
        println!("grit {there:.4}, {f:?}");
        assert!(
            f.born > 3 && (there / f.strewn - 1.0).abs() < 0.03 && (f.strewn / (0.5 * 21.0 * 0.04) - 1.0).abs() < 0.03
        );
    }
    #[test]
    fn too_many_events_are_merged_and_none_is_lost() {
        let all: Vec<Spot> = (0..5000)
            .map(|i| ([(i % 71) as f32 * 0.3, (i % 53) as f32 * 0.4, 1.0], [1.0, 0.0, 0.0], 1.0 + (i % 3) as f32, 0.1))
            .collect();
        let weight = |v: &[Spot]| v.iter().map(|e| e.2 as f64).sum::<f64>();
        let few = merged(all.clone(), 300, 0.5);
        assert!(
            few.len() <= 300
                && (weight(&few) - weight(&all)).abs() < 0.1
                && few.iter().all(|e| (e.1[0] - 1.0).abs() < 1e-5)
        );
    }
}
