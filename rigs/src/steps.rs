//! Runs a shot file: named steps, each a kind of simulation, that read what earlier steps made.
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};
use stoked_core::math::Same;
use stoked_core::{
    DVec3, Diagnostic,
    progress::Progress,
    scene::{Object, Pose, Scene},
};
use stoked_sim::{
    rigid::{Body, Break, Ledger, Settings, Stats, World, spares, split},
    solid::{Piece, Seam, Solid, break_most, joints},
};

/// Share of the push between pieces that may stay unsolved. A 16 t block through a wall (`through_a_wall`) keeps its
/// right speed within 2% with 8 or more steps a frame below this, and is 3% to 10% too slow from 7% up.
const UNSOLVED: f64 = 0.06;
/// How much of its own weight a heap may be pushed down by nothing at all, over the whole run, before the shot is told.
const FALSE_PUSH: f64 = 0.2;

fn unit() -> f64 {
    1.0
}
fn pure() -> [f64; 3] {
    [1.0; 3]
}
/// How open the camera is: one number, or `[frame, value]` pairs in order, as when a video camera adjusts itself.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Exposure {
    Fixed(f64),
    Keys(Vec<[f64; 2]>),
}
impl Default for Exposure {
    fn default() -> Self {
        Self::Fixed(1.0)
    }
}
impl Exposure {
    /// Straight lines between keys; the first and last hold outside them.
    pub fn at(&self, frame: i32) -> f64 {
        let (keys, f) = match self {
            Self::Fixed(x) => return *x,
            Self::Keys(k) => (k, f64::from(frame)),
        };
        let n = keys.partition_point(|k| k[0] <= f);
        match (n.checked_sub(1).map(|i| keys[i]), keys.get(n)) {
            (Some(a), Some(b)) => a[1] + (b[1] - a[1]) * (f - a[0]) / (b[0] - a[0]),
            (Some(k), None) => k[1],
            (None, Some(k)) => k[1],
            (None, None) => 1.0,
        }
    }
}

/// How the picture is finished.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Look {
    #[serde(default)]
    pub exposure: Exposure,
    /// Glow of bright things in the lens. 0 when the backdrop is footage, which has its own.
    #[serde(default = "unit")]
    pub glare: f64,
    #[serde(default = "unit")]
    pub haze: f64,
    #[serde(default)]
    pub film: f64,
    #[serde(default = "pure")]
    pub white: [f64; 3],
    /// Color of the deepest shade on this film.
    #[serde(default)]
    pub black: [f64; 3],
    /// Each color clips on its own, as in a video camera: fire and sparks burn out from orange over yellow to white.
    /// See docs/match.md.
    #[serde(default)]
    pub video: bool,
    /// Color of the glow that spreads wide in the lens.
    #[serde(default = "pure")]
    pub glare_color: [f64; 3],
    #[serde(default)]
    pub color_edges: f64,
    /// Part of a frame that the shutter stays open in previews, 0 to 1: what moves is smeared, as in film. 0.5 is
    /// usual; Blender always does it.
    #[serde(default)]
    pub shutter: f64,
    /// Slow motion: how many times slower the clip plays than things happened. The set runs at the speed of the camera
    /// that filmed it, 120 frames a second say, and with 4 the clip shows 30 of them a second.
    #[serde(default = "unit")]
    pub slow: f64,
}
impl Look {
    /// Frames a second at which the clip of a set with this speed plays.
    pub fn plays(&self, fps: stoked_core::time::Fps) -> stoked_core::time::Fps {
        stoked_core::time::Fps(fps.0 * 1000, (f64::from(fps.1) * 1000.0 * self.slow).round() as u32)
    }
}
impl Default for Look {
    fn default() -> Self {
        Self {
            exposure: Exposure::default(),
            glare: 1.0,
            haze: 1.0,
            film: 0.0,
            white: [1.0; 3],
            black: [0.0; 3],
            video: false,
            glare_color: [1.0; 3],
            color_edges: 0.0,
            shutter: 0.0,
            slow: 1.0,
        }
    }
}

/// A shot made of steps, as its file has it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    /// Blender file, relative to the shot.
    pub scene: String,
    #[serde(default)]
    pub look: Look,
    pub steps: BTreeMap<String, Step>,
    /// Where the shot file is.
    #[serde(skip)]
    pub folder: std::path::PathBuf,
    /// Water that pushes pieces is to be as coarse as `--draft` draws it.
    #[serde(skip)]
    pub draft: bool,
}

/// At `frame`, every bond inside the box is cut and its pieces are thrown outward at `push` m/s. With `crush` the
/// pieces turn to grit and dust instead, as concrete does around a real charge.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Charge {
    pub frame: i32,
    /// Object paths it cuts, such as ["/Set/Tower/Column*"]; everything inside the box if left out.
    #[serde(default)]
    pub of: Option<Vec<String>>,
    /// The box is where the pieces stood at the start, however far they have moved since.
    pub min: DVec3,
    pub max: DVec3,
    #[serde(default)]
    pub push: f64,
    #[serde(default)]
    pub crush: bool,
    /// The place the pieces fly away from, the nearest ones fastest, as from a blast there: behind a wall, and it
    /// flies out. Left out: from their own middle, which scatters a block but only squeezes a flat wall sideways.
    #[serde(default)]
    pub from: Option<DVec3>,
    /// Share of the crushed pieces' dust that gets out: near 0 for a charge deep inside, 1 for one on an open face.
    #[serde(default = "full")]
    pub dust: f64,
    /// Cubic meters of hot gas it lets off inside the box; `at.blast` in a gas program.
    #[serde(default)]
    pub gas: f64,
    /// Seconds the gas keeps coming, most of it first. It pours from the pieces in the box, wherever they have got to.
    #[serde(default = "burst")]
    pub lasts: f64,
}

fn burst() -> f64 {
    1.0 / 6.0
}

/// How a charge's gas is shared among the frames it lasts: strongest at first, dying away evenly, adding up to one.
fn fading(frames: f64) -> Vec<f64> {
    let n = frames.round().max(1.0) as usize;
    (0..n).map(|i| (2 * (n - i) - 1) as f64 / (n * n) as f64).collect()
}

/// How strong the joints between two groups of objects are, whatever the objects are made of. Paths may end in `*`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub between: [String; 2],
    /// Times `strength` and `shear`.
    #[serde(default)]
    pub times: Option<f64>,
    /// Share of the joint that is steel.
    #[serde(default)]
    pub steel: Option<f64>,
}

fn full() -> f64 {
    1.0
}
fn concrete() -> f64 {
    2400.0
}
fn crush() -> f64 {
    3e7
}
fn grip() -> f64 {
    0.6
}
fn steps() -> usize {
    4
}
fn rounds() -> usize {
    6
}
fn exchanges() -> usize {
    4
}
fn spread() -> f64 {
    0.2
}
fn toughness() -> f64 {
    0.02
}
fn stretch() -> f64 {
    0.15
}
fn rubble() -> usize {
    6000
}
fn tear() -> f64 {
    0.3
}
/// One step of a shot; `do` in the file says which.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "do", rename_all = "lowercase", deny_unknown_fields)]
pub enum Step {
    /// Cut convex objects into pieces about `size` meters wide, glued where they touch. A path may end in `*`.
    Fracture {
        of: Vec<String>,
        size: f64,
        #[serde(default)]
        seed: u64,
        /// 0 to 1: how much the sizes differ. 0 cuts evenly; 1 leaves some large pieces, many small ones, and loose
        /// corners.
        #[serde(default)]
        uneven: f64,
        /// Multiplies the material's color on fresh breaks.
        #[serde(default = "pure")]
        inside: [f64; 3],
        /// How rough fresh breaks are, m: 0.04 for concrete. Closed cuts still fit and cannot be seen. Torn bars stick
        /// out where there is steel. 0: flat.
        #[serde(default)]
        rough: f64,
        /// Objects among `of` that stay in one piece whatever the size, and keep every joint they have.
        #[serde(default)]
        whole: Vec<String>,
    },
    /// Let pieces fall and collide. `on`: convex objects that never move; pieces touching them at the start are glued
    /// to them.
    Rigid {
        pieces: String,
        #[serde(default)]
        on: Vec<String>,
        #[serde(default = "concrete")]
        density: f64,
        /// Density of some parts where it differs, kg/m3, by object path: {"/Set/Crate*": 500}. What is lighter than
        /// water floats, if water pushes it.
        #[serde(default)]
        densities: BTreeMap<String, f64>,
        /// Pull and shear a bond survives, Pa.
        strength: f64,
        shear: f64,
        /// Pressure a bond survives, Pa. Without it, glue is never crushed and a column carries any load. Concrete:
        /// 3e7.
        #[serde(default)]
        press: Option<f64>,
        #[serde(default = "spread")]
        spread: f64,
        /// Overload times seconds a bond survives: 0 is glass, 0.02 concrete, more is reinforced.
        #[serde(default = "toughness")]
        toughness: f64,
        #[serde(default = "grip")]
        friction: f64,
        /// Pressure at which pieces crush, Pa.
        #[serde(default = "crush")]
        crush: f64,
        #[serde(default = "steps")]
        steps: usize,
        #[serde(default = "rounds")]
        rounds: usize,
        /// How many times stronger or weaker than `strength` some parts are, by object path: {"/Set/Tower/Pane*":
        /// 0.05}.
        #[serde(default)]
        stronger: BTreeMap<String, f64>,
        /// How dusty some parts are when they break, by object path; the rest are 1: {"/Set/Tower/Pane*": 0}.
        #[serde(default)]
        dusty: BTreeMap<String, f64>,
        /// Share of a joint that is steel, by object path; the rest have none: {"/Set/Tower/Slab*": 0.01}.
        /// When the concrete cracks the bars go on holding: they bend, stretch, and tear. The poorer side counts.
        #[serde(default)]
        steel: BTreeMap<String, f64>,
        /// Joints between two parts that differ from what the parts themselves say, such as a cold joint: [{"between":
        /// ["/Set/Wing*", "/Set/Tower*"], "times": 0.1, "steel": 0.005}]. The last that fits counts.
        #[serde(default)]
        joints: Vec<Joint>,
        /// Meters a bar stretches before it tears.
        #[serde(default = "stretch")]
        stretch: f64,
        /// Impacts that add up to this many J/kg turn a one-meter piece to rubble; smaller ones take more. Concrete:
        /// 280. 0: never.
        #[serde(default)]
        hard: f64,
        /// How many chunks of rubble may appear in all, six from each piece; what finds none left stays whole.
        #[serde(default = "rubble")]
        rubble: usize,
        /// Bits that fall out of joints as they open: {"most": 6000}. Dust then comes from opening joints too, not
        /// from every crack.
        #[serde(default)]
        debris: Option<crate::breaks::Debris>,
        #[serde(default)]
        charges: Vec<Charge>,
        /// Still objects that are only drawn: each rides on the piece nearest to its middle, and a piece that carries
        /// any is not drawn itself. So fine or thin things, of any shape and painted, can follow a fall worked out
        /// with a few plain blocks. The gas feels the blocks.
        #[serde(default)]
        riders: Vec<String>,
        /// Still objects that are only drawn and bend with the pieces: every point follows the pieces nearest to it.
        /// For grids of thin bars, cladding, beams under floors that sag. The pieces stay in view, and the gas feels
        /// them alone.
        #[serde(default)]
        skins: Vec<String>,
        /// Stretch at which a connected part of a skin lets go and rides on one piece from then on: 0.3 is 30%.
        #[serde(default = "tear")]
        tear: f64,
        /// The name of the `water` step that pushes these pieces: they float, are carried off, and their joints feel
        /// the water, so a tank can burst from what is in it. They hold it back and push it in turn, with or without
        /// `hits`.
        #[serde(default)]
        pushed_by: Option<String>,
        /// How often in a frame pieces and water tell each other, with `pushed_by`.
        #[serde(default = "exchanges")]
        exchanges: usize,
    },
    /// Cloth, rope and soft solids: they stretch, fold, tear and catch the wind. Runs after the rigid steps.
    Cloth(Box<crate::soft::Cloth>),
    /// Smoke, fire, dust: an effect program, which feels every piece and sees what breaks.
    Gas {
        program: String,
        /// Values for some of the program's `controls`: one program, many shots.
        #[serde(default)]
        controls: BTreeMap<String, f64>,
    },
    /// Pools, inflows, waves, spray: see `water.rs` for the program's header.
    Water { program: String },
    /// Thin water over ground: floods, runoff, puddles. See `sheet.rs` for every setting.
    Sheet(Box<crate::sheet::Flood>),
    /// Sand, snow, mud, soil: closed objects turned into grains that flow, pile up and stick together as their material
    /// does.
    Grains(crate::grains::Heap),
}

/// Something that happened to a piece, in seconds from the start of the shot.
#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub frame: i32,
    pub what: Break,
    /// Cubic meters of gas let off here.
    pub gas: f32,
    /// Joules lost in an impact here.
    pub energy: f32,
}

/// Cloth that stands in the way of gas: its triangles and its points in every frame, in the world.
pub struct Sheet {
    pub triangles: Vec<[u32; 3]>,
    pub shapes: Vec<Vec<[f32; 3]>>,
    pub porous: f64,
}

/// What the steps made, beyond the changes to the scene.
#[derive(Default)]
pub struct Made {
    /// Cloth that holds back gas.
    pub sheets: Vec<Sheet>,
    /// Air pressed out of rubble: frame, place, cubic meters.
    pub pressed: Vec<(i32, [f32; 3], f32)>,
    pub rubble: Vec<Rubble>,
    /// Debris that fell out of joints: cubic meters, and where each is in every frame.
    pub crumbs: Vec<(f64, Vec<Pose>)>,
    pub events: Vec<Event>,
    pub report: BTreeMap<String, serde_json::Value>,
    pub warnings: Vec<String>,
    pub basins: Vec<crate::water::Basin>,
    pub floods: Vec<crate::sheet::Flooded>,
    pub piles: Vec<crate::grains::Pile>,
    /// For each fracture step, the objects it cut, in order, with the numbers of the first and last piece of each. A
    /// piece is `/Path/of/object/number` in the scene.
    pub numbers: BTreeMap<String, Vec<(String, [usize; 2])>>,
}

/// How the pieces of a rigid step moved: for each its object, its shape before the fall, and its pose in every frame.
pub struct Fall {
    pub step: String,
    pub pieces: Vec<(String, Solid)>,
    pub poses: Vec<Vec<Pose>>,
}
/// Crushed or ground up: such pieces are parked far below.
pub fn gone(at: &Pose, middle: DVec3) -> bool {
    at.point(middle).z < middle.z - 500.0
}

/// `/Set/Slab.03.1` and its likes are one group, `/Set/Slab*`.
pub(crate) fn group(path: &str) -> String {
    let (folder, name) = path.rsplit_once('/').unwrap_or(("", path));
    match name.find(|c: char| c == '.' || c.is_ascii_digit()) {
        Some(k) => format!("{folder}/{}*", &name[..k]),
        None => path.into(),
    }
}
/// Which pieces are which, short enough to read: alike names together. `list` holds an object and one of its pieces
/// each.
fn told(list: impl IntoIterator<Item = (String, usize)>) -> serde_json::Value {
    let mut all: BTreeMap<String, (std::collections::BTreeSet<String>, std::collections::BTreeSet<usize>)> =
        BTreeMap::new();
    for (path, i) in list {
        let g = all.entry(group(&path)).or_default();
        g.0.insert(path);
        g.1.insert(i);
    }
    let mut out = serde_json::Map::new();
    for (name, (objects, pieces)) in all {
        let mut runs: Vec<[usize; 2]> = vec![];
        for i in &pieces {
            match runs.last_mut() {
                Some(r) if r[1] + 1 == *i => r[1] = *i,
                _ => runs.push([*i, *i]),
            }
        }
        let mut say: Vec<String> =
            runs.iter().take(4).map(|[a, b]| if a == b { a.to_string() } else { format!("{a}-{b}") }).collect();
        if runs.len() > 4 {
            say.push("...".into());
        }
        let name = if objects.len() == 1 { objects.first().unwrap().clone() } else { name };
        out.insert(
            name,
            serde_json::json!({"objects": objects.len(), "pieces": pieces.len(), "numbers": say.join(" ")}),
        );
    }
    out.into()
}

/// A moving piece as the gas feels it: where its volume is, before it moved, and its pose in every frame.
pub struct Rubble {
    pub volume: f64,
    pub center: DVec3,
    pub points: Vec<DVec3>,
    pub poses: Vec<Pose>,
}

/// Pieces that a water step pushed: how they went, what they were cut from, and what else stood in the water's way.
struct Carrying {
    load: crate::water::Load,
    whole: Vec<String>,
    met: Vec<String>,
}
struct Cut {
    pieces: Vec<Piece>,
    seams: Vec<Seam>,
    from: Vec<usize>,
    inside: [f64; 3],
    parts: Vec<Solid>,
    rough: f64,
}

pub(crate) fn matching<'a>(scene: &'a Scene, wanted: &[String], at: &str) -> Result<Vec<usize>, Diagnostic> {
    let mut out = vec![];
    for w in wanted {
        let hits: Vec<usize> = scene
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| match w.strip_suffix('*') {
                Some(p) => o.path.starts_with(p),
                None => &o.path == w,
            })
            .map(|x| x.0)
            .collect();
        if hits.is_empty() {
            return Err(Diagnostic::error(
                "NO_OBJECT",
                at,
                format!(
                    "no object of the set matches {w}{}",
                    stoked_core::diag::perhaps(w, scene.objects.iter().map(|o| o.path.as_str()))
                ),
            )
            .with(scene.objects.iter().map(|o: &'a Object| &o.path)));
        }
        out.extend(hits);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}
fn solid(o: &Object, at: &str) -> Result<Solid, Diagnostic> {
    if o.poses.len() > 1 {
        return Err(Diagnostic::error(
            "BAD_OBJECT",
            at,
            format!("{} is animated; only still objects can be used here", o.path),
        ));
    }
    Solid::from_mesh(&o.points.iter().map(|p| o.poses[0].point(*p)).collect::<Vec<_>>(), &o.triangles)
        .map_err(|why| Diagnostic::error("BAD_OBJECT", at, format!("{}: {why}", o.path)))
}

/// How far a point lies outside a solid, measured to the plane of its furthest side; negative inside.
fn outside(s: &Solid, p: DVec3) -> f64 {
    s.sides.iter().map(|f| (p - f.points[0]).dot(f.normal)).fold(f64::NEG_INFINITY, f64::max)
}

impl Shot {
    /// Reads a shot file.
    pub fn load(file: &Path) -> Result<Self, Diagnostic> {
        let bad = |m: String| Diagnostic::error("BAD_SHOT", file.display().to_string(), m);
        let mut shot: Self = {
            let text = std::fs::read_to_string(file).map_err(|e| bad(e.to_string()))?;
            serde_json::from_str(&text).map_err(|e| bad(stoked_core::diag::plainly(&text, &e)))?
        };
        if !(1.0..=1000.0).contains(&shot.look.slow) {
            return Err(bad("look/slow goes from 1, as fast as it happened, to 1000 times slower".into()));
        }
        for (name, s) in &shot.steps {
            match s {
                Step::Rigid { tear, .. } if !(*tear > 0.0) => {
                    return Err(bad(format!("steps/{name}: tear must be positive")));
                }
                Step::Fracture { size, .. } if *size <= 0.0 => {
                    return Err(bad(format!("steps/{name}: size must be positive")));
                }
                Step::Rigid { density, strength, shear, steps, rounds, .. }
                    if !(*density > 0.0
                        && *strength > 0.0
                        && *shear > 0.0
                        && (1..=64).contains(steps)
                        && (1..=64).contains(rounds)) =>
                {
                    return Err(bad(format!(
                        "steps/{name}: density, strength and shear must be positive, steps and rounds 1 to 64"
                    )));
                }
                Step::Rigid { exchanges, .. } if !(1..=32).contains(exchanges) => {
                    return Err(bad(format!("steps/{name}: exchanges must be 1 to 32")));
                }
                Step::Rigid { densities, .. } if densities.values().any(|d| !(*d > 0.0)) => {
                    return Err(bad(format!("steps/{name}: densities must be positive")));
                }
                Step::Grains(h) => h.check(name)?,
                Step::Sheet(s) => s.check().map_err(|why| bad(format!("steps/{name}: {why}")))?,
                Step::Cloth(c) => c.check().map_err(|why| bad(format!("steps/{name}: {why}")))?,
                _ => {}
            }
        }
        shot.folder = file.parent().map(Into::into).unwrap_or_default();
        Ok(shot)
    }

    /// Run every step up to frame `last`. Broken objects are replaced in the scene by their moving pieces.
    pub fn run(&self, scene: &mut Scene, last: i32) -> Result<Made, Diagnostic> {
        self.play(scene, last, None)
    }

    /// Only drop the pieces, up to frame `last`: no dust, no pictures. The scene loses what broke and gets nothing for
    /// it.
    pub fn fall(&self, scene: &mut Scene, last: i32) -> Result<(Vec<Fall>, Made), Diagnostic> {
        let mut falls = vec![];
        let made = self.play(scene, last, Some(&mut falls))?;
        if falls.is_empty() {
            return Err(Diagnostic::error("NO_STEP", "steps", "this shot has no rigid step, so nothing falls")
                .with(self.steps.keys()));
        }
        Ok((falls, made))
    }

    /// The water of a step, taken out of the set with the objects that feed it. `whole`: what the pieces it pushes were
    /// cut from; those are in its way by themselves, whatever `hits` says.
    fn basin(
        &self,
        name: &str,
        program: &str,
        scene: &mut Scene,
        whole: &[String],
    ) -> Result<crate::water::Basin, Diagnostic> {
        let effect = crate::water::Effect::load(&self.folder.join(program))?;
        let (pools, inflows) = (
            matching(scene, &effect.header.pools, &format!("steps/{name}/pools"))?,
            effect
                .header
                .inflows
                .iter()
                .map(|(p, v)| Ok((matching(scene, std::slice::from_ref(p), &format!("steps/{name}/inflows"))?, *v)))
                .collect::<Result<Vec<_>, Diagnostic>>()?,
        );
        let pushed = |path: &str| {
            whole
                .iter()
                .any(|w| path.strip_prefix(w.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('/')))
        };
        let wanted: Vec<String> = effect
            .header
            .hits
            .iter()
            .filter(|h| {
                !whole.iter().any(|w| match h.strip_suffix('*') {
                    Some(p) => w.starts_with(p) || p.starts_with(&format!("{w}/")),
                    None => pushed(h),
                }) || scene.objects.iter().any(|o| {
                    !pushed(&o.path)
                        && match h.strip_suffix('*') {
                            Some(p) => o.path.starts_with(p),
                            None => &o.path == *h,
                        }
                })
            })
            .cloned()
            .collect();
        let mut hits = matching(scene, &wanted, &format!("steps/{name}/hits"))?;
        hits.retain(|i| !pushed(&scene.objects[*i].path));
        let gone: Vec<usize> = pools.iter().chain(inflows.iter().flat_map(|i| &i.0)).copied().collect();
        // Pieces are made without a tree, for a scene can have 50,000 of them and most meet no water. These do.
        let wet: std::collections::HashSet<usize> = hits.iter().chain(&gone).copied().collect();
        scene.objects.par_iter_mut().enumerate().filter(|(i, _)| wet.contains(i)).for_each(|(_, o)| o.grow_tree());
        let hits = hits.iter().map(|i| scene.objects[*i].path.clone()).collect();
        let basin = crate::water::Basin {
            effect,
            hits,
            carried: None,
            pools: pools.iter().map(|i| scene.objects[*i].clone()).collect(),
            inflows: inflows.iter().flat_map(|(o, v)| o.iter().map(|i| (scene.objects[*i].clone(), *v))).collect(),
        };
        let mut i = 0;
        scene.objects.retain(|_| {
            i += 1;
            !gone.contains(&(i - 1))
        });
        Ok(basin)
    }

    fn play(&self, scene: &mut Scene, last: i32, mut falls: Option<&mut Vec<Fall>>) -> Result<Made, Diagnostic> {
        let (mut made, mut cuts): (Made, HashMap<&str, Cut>) = Default::default();
        let mut carried: HashMap<&str, Carrying> = HashMap::new();
        made.warnings.extend(scene.inside_out().map(|d| d.message));
        for (name, s) in &self.steps {
            if let Step::Fracture { of, size, seed, uneven, inside, rough, whole } = s {
                let _says = Progress::new(format!("{name}: cutting"));
                let at = format!("steps/{name}/of");
                let from = matching(scene, of, &at)?;
                let parts = from.iter().map(|i| solid(&scene.objects[*i], &at)).collect::<Result<Vec<_>, _>>()?;
                let keep =
                    if whole.is_empty() { vec![] } else { matching(scene, whole, &format!("steps/{name}/whole"))? };
                if let Some(i) = keep.iter().find(|i| !from.contains(i)) {
                    return Err(Diagnostic::error(
                        "BAD_OBJECT",
                        format!("steps/{name}/whole"),
                        format!("{} is not among the objects in `of`", scene.objects[*i].path),
                    ));
                }
                let keep: Vec<bool> = from.iter().map(|i| keep.contains(i)).collect();
                let b = break_most(&parts, &keep, *size, *seed, uneven.clamp(0.0, 1.0));
                let (pieces, seams) = (b.pieces, b.seams);
                let path = |part: usize| &scene.objects[from[part]].path;
                let mut report = serde_json::json!({"parts": parts.len(), "pieces": pieces.len(), "bonds": seams.len(), "which": told(pieces.iter().enumerate().map(|(i, p)| (path(p.part).clone(), i)))});
                let mut numbers: Vec<(String, [usize; 2])> = vec![];
                for (i, p) in pieces.iter().enumerate() {
                    match numbers.last_mut() {
                        Some(n) if n.0 == *path(p.part) => n.1[1] = i,
                        _ => numbers.push((path(p.part).clone(), [i, i])),
                    }
                }
                made.numbers.insert(name.clone(), numbers);
                // Touching objects that are now held by nothing, though the joint was a fair part of the smaller one.
                let pair = |s: &Seam| {
                    let (a, b) = (pieces[s.a as usize].part, pieces[s.b as usize].part);
                    [a.min(b), a.max(b)]
                };
                let held: std::collections::HashSet<[usize; 2]> = seams.iter().map(pair).collect();
                let mut lost: BTreeMap<[usize; 2], f64> = BTreeMap::new();
                for s in b.dropped.iter().filter(|s| !held.contains(&pair(s))) {
                    *lost.entry(pair(s)).or_default() += s.area;
                }
                lost.retain(|p, area| {
                    *area
                        > 0.02
                            * p.map(|k| parts[k].mass().volume.powf_(2.0 / 3.0))
                                .into_iter()
                                .fold(f64::INFINITY, f64::min)
                });
                if !b.dropped.is_empty() {
                    report["joints_too_small"] = b.dropped.len().into();
                }
                if let Some(most) = lost.values().copied().max_by(f64::total_cmp) {
                    let mut kinds: BTreeMap<[String; 2], usize> = BTreeMap::new();
                    for p in lost.keys() {
                        let mut g = p.map(|k| group(path(k)));
                        g.sort();
                        *kinds.entry(g).or_default() += 1;
                    }
                    let say: Vec<String> = kinds.iter().take(4).map(|([a, b], n)| format!("{a} to {b}: {n}")).collect();
                    made.warnings.push(format!("{name}: {} pairs of objects touch but are not joined, because with `size` {size} a joint needs more than {:.3} m2 and these have at most {most:.3} ({}{}). Make `size` smaller, or name the objects that should not be cut in `whole`: those keep their joints", lost.len(), 1e-3 * size * size, say.join(", "), if kinds.len() > 4 { ", ..." } else { "" }));
                }
                made.report.insert(name.clone(), report);
                cuts.insert(name, Cut { pieces, seams, from, inside: *inside, parts, rough: rough.clamp(0.0, 0.3) });
            }
        }
        for (name, s) in &self.steps {
            if let Step::Rigid {
                pieces,
                on,
                density,
                strength,
                shear,
                press,
                spread,
                toughness,
                friction,
                crush,
                steps,
                rounds,
                stronger,
                dusty,
                steel,
                joints: special,
                stretch,
                hard,
                rubble,
                debris,
                charges,
                riders,
                skins,
                tear,
                pushed_by,
                exchanges,
                densities,
            } = s
            {
                let Some(Cut { mut pieces, mut seams, from, inside, parts: wholes, rough }) =
                    cuts.remove(pieces.as_str())
                else {
                    return Err(Diagnostic::error(
                        "NO_STEP",
                        format!("steps/{name}/pieces"),
                        format!("no unused fracture step called {pieces}"),
                    )
                    .with(self.steps.keys()));
                };
                let count = pieces.len();
                let floor = matching(scene, on, &format!("steps/{name}/on"))?;
                for i in &floor {
                    pieces.push(Piece {
                        part: usize::MAX - i,
                        solid: solid(&scene.objects[*i], &format!("steps/{name}/on"))?,
                    });
                }
                let crossing = {
                    let names: Vec<&str> = from.iter().chain(&floor).map(|i| scene.objects[*i].path.as_str()).collect();
                    let solids: Vec<&Solid> = wholes.iter().chain(pieces[count..].iter().map(|p| &p.solid)).collect();
                    crate::crossing::rigid(&names, &solids, floor.len())
                };
                seams.extend(
                    joints(&pieces)
                        .into_iter()
                        .filter(|s| s.a.max(s.b) as usize >= count && (s.a.min(s.b) as usize) < count),
                );
                let mut times: HashMap<usize, f64> = HashMap::new();
                let mut powder: HashMap<usize, f64> = HashMap::new();
                let mut weighs: HashMap<usize, f64> = HashMap::new();
                for (what, x) in densities {
                    for i in matching(scene, std::slice::from_ref(what), &format!("steps/{name}/densities"))? {
                        weighs.insert(i, *x);
                    }
                }
                let dense = |part: usize| weighs.get(&from[part]).copied().unwrap_or(*density);
                for (what, x) in dusty {
                    for i in matching(scene, std::slice::from_ref(what), &format!("steps/{name}/dusty"))? {
                        powder.insert(i, *x);
                    }
                }
                for (what, x) in stronger {
                    for i in matching(scene, std::slice::from_ref(what), &format!("steps/{name}/stronger"))? {
                        times.insert(i, *x);
                    }
                }
                let mut iron: HashMap<usize, f64> = HashMap::new();
                for (what, x) in steel {
                    for i in matching(scene, std::slice::from_ref(what), &format!("steps/{name}/steel"))? {
                        iron.insert(i, *x);
                    }
                }
                for s in &mut seams {
                    s.steel = [s.a, s.b]
                        .iter()
                        .map(|i| *i as usize)
                        .filter(|i| *i < count)
                        .map(|i| iron.get(&from[pieces[i].part]).copied().unwrap_or(0.0))
                        .fold(f64::INFINITY, f64::min);
                }
                // Chunks held back for pieces that get ground up come last.
                let extra = if *hard > 0.0 { spares(*rubble) } else { vec![] };
                // A joint is as strong as the weaker side.
                for s in &mut seams {
                    s.times *= [s.a, s.b]
                        .iter()
                        .map(|i| *i as usize)
                        .map(|i| {
                            if i < count {
                                times.get(&from[pieces[i].part]).copied().unwrap_or(1.0)
                            } else {
                                f64::INFINITY
                            }
                        })
                        .fold(f64::INFINITY, f64::min);
                }
                for j in special {
                    let [x, y] = &j.between;
                    let at = format!("steps/{name}/joints");
                    let (x, y) = (
                        matching(scene, std::slice::from_ref(x), &at)?,
                        matching(scene, std::slice::from_ref(y), &at)?,
                    );
                    let mut found = 0;
                    for s in &mut seams {
                        // What stands in `on` counts its place in the scene from the end.
                        let [a, b] = [s.a, s.b].map(|i| {
                            let p = pieces[i as usize].part;
                            from.get(p).copied().unwrap_or(usize::MAX - p)
                        });
                        if a == b || !((x.contains(&a) && y.contains(&b)) || (x.contains(&b) && y.contains(&a))) {
                            continue;
                        }
                        found += 1;
                        if let Some(t) = j.times {
                            s.times = t;
                        }
                        if let Some(t) = j.steel {
                            s.steel = t;
                        }
                    }
                    if found == 0 {
                        made.warnings.push(format!("{at}: nothing of {} touches {}", j.between[0], j.between[1]));
                    }
                }
                let mut free = vec![true; count];
                for i in seams.iter().flat_map(|s| [s.a, s.b]) {
                    if let Some(f) = free.get_mut(i as usize) {
                        *f = false;
                    }
                }
                let free: Vec<usize> = (0..count).filter(|i| free[*i]).collect();
                let unjoined = told(free.iter().map(|i| (scene.objects[from[pieces[*i].part]].path.clone(), *i)));
                if !free.is_empty() {
                    let kinds: Vec<&String> = unjoined.as_object().unwrap().keys().collect();
                    made.warnings.push(format!("{name}: {} of {count} pieces have no joint at all and are falling already when the shot begins (12 frames settle the rest first): {}{}. If they should hold, their faces must touch another piece or something in `on` within 2 mm", free.len(), kinds.iter().take(6).map(|k| k.as_str()).collect::<Vec<_>>().join(", "), if kinds.len() > 6 { ", ..." } else { "" }));
                }
                let bodies: Vec<Body> = pieces
                    .iter()
                    .enumerate()
                    .map(|(i, p)| Body {
                        solid: p.solid.clone(),
                        density: if i < count { dense(p.part) } else { 0.0 },
                        velocity: DVec3::ZERO,
                        spin: DVec3::ZERO,
                    })
                    .chain(extra.iter().map(|solid| Body {
                        solid: solid.clone(),
                        density: *density,
                        velocity: DVec3::ZERO,
                        spin: DVec3::ZERO,
                    }))
                    .collect();
                // Of `bodies`, those that move: the pieces, then the chunks.
                let movers: Vec<usize> = (0..count).chain(pieces.len()..bodies.len()).collect();
                // With water both take turns within the frame: a frame of the solver is then one such turn.
                let beats = if pushed_by.is_some() { *exchanges } else { 1 };
                let settings = Settings {
                    friction: *friction,
                    steps: steps.div_ceil(beats),
                    rounds: *rounds,
                    strength: *strength,
                    shear: *shear,
                    press: press.unwrap_or(f64::INFINITY),
                    spread: *spread,
                    toughness: *toughness,
                    crush: *crush,
                    stretch: *stretch,
                    hard: *hard,
                    spares: extra.len(),
                    ..Default::default()
                };
                let frame_seconds = stoked_core::time::Clock { fps: scene.fps, start: scene.frames[0] }.frame_seconds();
                let beat_seconds = frame_seconds / beats as f64;
                let start = std::time::Instant::now();
                // Which pieces each charge may touch.
                let mut picks: Vec<Vec<bool>> = vec![];
                for c in charges {
                    let named = match &c.of {
                        Some(of) => Some(matching(scene, of, &format!("steps/{name}/charges"))?),
                        None => None,
                    };
                    picks.push(
                        pieces
                            .iter()
                            .take(count)
                            .map(|p| named.as_ref().is_none_or(|n| n.contains(&from[p.part])))
                            .collect(),
                    );
                }
                // The gas moves no pieces, so changing it must not mean another fall.
                let firm: Vec<Charge> = charges.iter().map(|c| Charge { gas: 0.0, lasts: 0.0, ..c.clone() }).collect();
                // Weaker parts are crushed more easily too.
                let soft: Vec<f64> =
                    pieces.iter().take(count).map(|p| times.get(&from[p.part]).copied().unwrap_or(1.0)).collect();
                let key = Saved::key(&bodies, &seams, &soft, &settings, &firm, &picks, beat_seconds, scene.frames);
                // What the water meets: the set as it is now, with these pieces in place of what they were cut from.
                let names: Vec<String> =
                    pieces.iter().take(count).map(|p| scene.objects[from[p.part]].path.clone()).collect();
                let mut pushing = match pushed_by {
                    None => None,
                    Some(water) => {
                        if carried.contains_key(water.as_str()) {
                            return Err(Diagnostic::error(
                                "NOT_YET",
                                format!("steps/{name}/pushed_by"),
                                format!(
                                    "another rigid step is pushed by {water} already; put all pieces that water pushes into one rigid step, with `densities` where they differ"
                                ),
                            ));
                        }
                        let Some(Step::Water { program }) = self.steps.get(water) else {
                            return Err(Diagnostic::error(
                                "NO_STEP",
                                format!("steps/{name}/pushed_by"),
                                format!("no water step called {water}"),
                            )
                            .with(self.steps.iter().filter(|s| matches!(s.1, Step::Water { .. })).map(|s| s.0)));
                        };
                        let mut set = scene.clone();
                        let load = if riders.is_empty() {
                            vec![]
                        } else {
                            matching(scene, riders, &format!("steps/{name}/riders"))?
                        };
                        let mut i = 0;
                        set.objects.retain(|_| {
                            i += 1;
                            !from.contains(&(i - 1))
                                && !load.contains(&(i - 1))
                                && !cuts.values().any(|c| c.from.contains(&(i - 1)))
                        });
                        let whole: Vec<String> = from.iter().map(|i| scene.objects[*i].path.clone()).collect();
                        let mut basin = self.basin(water, program, &mut set, &whole)?;
                        if self.draft {
                            basin.effect.header.cell *= 2.0;
                        }
                        let solids: Vec<&Solid> = pieces.iter().take(count).map(|p| &p.solid).collect();
                        basin.carried = Some(crate::pushes::load(
                            &solids,
                            vec![vec![Pose { p: DVec3::ZERO, q: glam::DQuat::IDENTITY }]; count],
                            beats,
                        ));
                        if *hard > 0.0 {
                            made.warnings.push(format!(
                                "{name}: chunks that pieces are ground to (`hard`) neither push {water} nor feel it"
                            ));
                        }
                        Some((set, basin, water, whole))
                    }
                };
                let key = match &pushing {
                    Some((set, basin, ..)) => {
                        blake3::hash([key, crate::pushes::mark(set, basin, beats)].concat().as_bytes()).to_hex()[..32]
                            .to_string()
                    }
                    None => key,
                };
                let saved = if let Some(s) = Saved::load(&key, last, movers.len()) {
                    s
                } else {
                    let mut ground = 0;
                    let (mut events, mut came): (Vec<Event>, Vec<[u32; 3]>) = Default::default();
                    let mut says = Progress::new(format!("{name}: {count} pieces falling"));
                    let mut world = World::new(&bodies, &seams, settings, beat_seconds)?;
                    if std::env::var_os("STOKED_PROFILE").is_some() {
                        world.profile = Some(Default::default());
                    }
                    for (i, x) in soft.iter().enumerate().filter(|(_, x)| **x < 1.0) {
                        world.soften(i, *x);
                    }
                    // Let the load settle into the structure before anything may break.
                    let mut flow = match &mut pushing {
                        None => {
                            world.rest(12)?;
                            None
                        }
                        Some((set, basin, ..)) => {
                            let solids: Vec<&Solid> = pieces.iter().take(count).map(|p| &p.solid).collect();
                            let first = crate::pushes::feel(set, basin, &world.parts()[..count])?;
                            crate::pushes::press(&mut world, [&first[0], &first[1]])?;
                            world.rest_in_place(12 * beats)?;
                            for (c, p) in basin.carried.iter_mut().flat_map(|c| &mut c.pieces).zip(world.poses()) {
                                c.poses = vec![p];
                            }
                            Some(crate::pushes::Flow::new(
                                set,
                                basin,
                                &solids,
                                (0..count).map(|i| bodies[i].density * bodies[i].solid.mass().volume).collect(),
                                names.clone(),
                                first,
                            )?)
                        }
                    };
                    // How hard each joint is loaded by weight alone, 1 being all it can bear.
                    let standing: Vec<f32> = world.loads();
                    let hardest: Vec<serde_json::Value> = {
                        // Pieces that only carry others belong to no part.
                        let name = |p: u32| {
                            pieces
                                .get(p as usize)
                                .and_then(|p| from.get(p.part))
                                .map_or("a support".to_string(), |i| scene.objects[*i].path.clone())
                        };
                        let mut all: Vec<usize> = (0..standing.len()).collect();
                        all.sort_by(|a, b| standing[*b].total_cmp(&standing[*a]));
                        all.iter()
                            .take(5)
                            .map(|i| serde_json::json!([name(seams[*i].a), name(seams[*i].b), standing[*i]]))
                            .collect()
                    };
                    // `STOKED_JOINTS=FILE`: these, then how many break in each frame, then the rounds of each stress
                    // solve.
                    let mut joints = std::env::var_os("STOKED_JOINTS").map(|p| {
                        (p, standing.iter().enumerate().map(|(i, x)| format!("joint {i} {x:e}\n")).collect::<String>())
                    });
                    let start_poses = world.poses();
                    let mut poses: Vec<Vec<Pose>> = movers.iter().map(|i| vec![start_poses[*i]]).collect();
                    let mut fine: Vec<Vec<Pose>> = if flow.is_some() { poses[..count].to_vec() } else { vec![] };
                    let (mut worst, mut broke) = (Stats::default(), 0);
                    let centers = world.centers();
                    // Charges that did not do what they say: which one, pieces in its box, and how many of those
                    // stayed.
                    let mut duds: Vec<[usize; 3]> = vec![];
                    for f in scene.frames[0] + 1..=scene.frames[1] {
                        if f <= last {
                            says.at((f - scene.frames[0] - 1) as usize, (last - scene.frames[0]) as usize);
                            for (n, (c, pick)) in
                                charges.iter().zip(&picks).enumerate().filter(|(_, (c, _))| c.frame == f)
                            {
                                let within = |p: DVec3| p.cmpge(c.min).all() && p.cmple(c.max).all();
                                let mut cuts = 0;
                                for (i, s) in seams.iter().enumerate() {
                                    if within(s.center)
                                        && [s.a, s.b].iter().any(|p| pick.get(*p as usize) == Some(&true))
                                    {
                                        world.cut(i);
                                        cuts += 1;
                                    }
                                }
                                let inside: Vec<usize> =
                                    (0..count).filter(|i| pick[*i] && within(centers[*i])).collect();
                                if inside.is_empty() && cuts == 0 && c.gas <= 0.0 {
                                    duds.push([n, 0, 0]);
                                }
                                if !c.crush {
                                    world.throw(&inside, c.push, c.from);
                                    continue;
                                }
                                let now = world.centers();
                                let middle = inside.iter().map(|i| now[*i]).sum::<DVec3>() / inside.len().max(1) as f64;
                                let kept = world.remove(&inside);
                                if kept > 0 {
                                    duds.push([n, inside.len(), kept]);
                                }
                                for i in inside {
                                    // Gravel a hand wide has about this much fresh surface.
                                    let volume = pieces[i].solid.mass().volume;
                                    let out = (now[i] - middle).normalize_or_zero() * c.push;
                                    events.push(Event {
                                        frame: f,
                                        what: Break {
                                            bond: u32::MAX,
                                            p: now[i].as_vec3().to_array(),
                                            v: out.as_vec3().to_array(),
                                            area: (volume * 30.0 * c.dust) as f32,
                                        },
                                        gas: 0.0,
                                        energy: 0.0,
                                    });
                                }
                            }
                            let (mut cracked, mut grounds) = (0, vec![]);
                            for beat in 0..beats {
                                world.advance().map_err(|mut e| {
                                    if let Some(b) = world.failed_at() {
                                        let name = |p: u32| {
                                            pieces.get(p as usize).map_or("the ground".to_string(), |p| {
                                                scene.objects[from[p.part]].path.clone()
                                            })
                                        };
                                        e.message +=
                                            &format!("; frame {f}, {} and {}", name(seams[b].a), name(seams[b].b));
                                    }
                                    e
                                })?;
                                if std::env::var_os("STOKED_ENERGY").is_some() {
                                    let [still, moving, up] = world.energy();
                                    eprintln!(
                                        "energy {f} height {still:.1} motion {moving:.1} MJ, fastest rise {up:.1} m/s, retaken {} loose {}",
                                        world.retaken(),
                                        world.clusters()
                                    );
                                    if let Some(x) = world.ledger().last() {
                                        eprintln!(
                                            "ledger {f} lost {:.2} hits {:.2} slid {:.2} steel {:.2} moved {:.2} false {:.2} MJ, false push {:.0} of {:.0} N s",
                                            x.lost,
                                            x.hits,
                                            x.slid,
                                            x.steel,
                                            x.moved,
                                            x.false_work,
                                            x.false_push,
                                            x.weight
                                        );
                                    }
                                }
                                let now = world.stats;
                                worst = Stats {
                                    pairs: worst.pairs.max(now.pairs),
                                    lost: worst.lost + now.lost,
                                    clashes: worst.clashes + now.clashes,
                                    broke: 0,
                                    touching: 0,
                                    colors: worst.colors.max(now.colors),
                                };
                                cracked += now.broke;
                                events.extend(world.breaks().into_iter().map(|what| Event {
                                    frame: f,
                                    what,
                                    gas: 0.0,
                                    energy: 0.0,
                                }));
                                events.extend(world.impacts().iter().map(|i| Event {
                                    frame: f,
                                    what: Break { bond: i.body, p: i.p, v: i.v, area: 0.0 },
                                    gas: 0.0,
                                    energy: i.joules,
                                }));
                                grounds.extend_from_slice(world.ground());
                                if let Some(flow) = &mut flow {
                                    let now = world.poses();
                                    for (all, now) in fine.iter_mut().zip(&now) {
                                        all.push(*now);
                                    }
                                    flow.follow(&mut world, &now[..count], beat, f).map_err(|mut e| {
                                        e.message += &format!("; frame {f}, while the water pushes {name}");
                                        e
                                    })?;
                                }
                            }
                            broke += cracked;
                            if let Some((_, text)) = &mut joints {
                                *text += &format!("frame {f} {cracked}\n");
                            }
                            let now = world.poses();
                            for (all, i) in poses.iter_mut().zip(&movers) {
                                all.push(now[*i]);
                            }
                            for g in &grounds {
                                ground += 1;
                                for (which, i) in g.into.iter().enumerate() {
                                    let i = *i - pieces.len() as u32;
                                    came.push([i, g.body, which as u32]);
                                    // So that nothing streaks in from where the chunks were parked: a frame ago it was
                                    // still in the piece.
                                    let k = poses[0].len() - 2;
                                    poses[count + i as usize][k] = poses[g.body as usize][k];
                                }
                            }
                        } else {
                            for all in &mut poses {
                                all.push(*all.last().unwrap());
                            }
                        }
                    }
                    if let Some((p, text)) = &joints {
                        let _ = std::fs::write(
                            p,
                            world.solves.iter().fold(text.clone(), |a, r| a + &format!("solve {r}\n")),
                        );
                    }
                    // What still stands, and on which feet: the first question when something does not fall.
                    let at = world.centers();
                    let mut feet: BTreeMap<String, usize> = BTreeMap::new();
                    for s in seams
                        .iter()
                        .enumerate()
                        .filter(|(i, s)| world.holds(*i) && s.a.max(s.b) as usize >= count)
                        .map(|x| x.1)
                    {
                        *feet
                            .entry(scene.objects[from[pieces[s.a.min(s.b) as usize].part]].path.clone())
                            .or_default() += 1;
                    }
                    let still = (0..count).filter(|i| at[*i].distance(centers[*i]) < 0.05).count();
                    if std::env::var_os("STOKED_FEET").is_some() {
                        eprintln!("still {still} of {count}; feet {feet:?}");
                    }
                    let sum: f64 = world.seconds;
                    let all = Ledger::sum(world.ledger());
                    let mj = |x: f64| (x * 1e3).round() / 1e3;
                    let mut energy = serde_json::json!({"lost": mj(all.lost), "hits": mj(all.hits), "slid": mj(all.slid), "steel": mj(all.steel), "moved": mj(all.moved), "false": mj(all.false_work), "false_push": mj(all.heavier())});
                    if let Some(x) = all.balance() {
                        energy["balance"] = mj(x).into();
                    }
                    let report = serde_json::json!({"seconds": (start.elapsed().as_secs_f64() * 10.0).round() / 10.0, "gpu_seconds": (sum * 10.0).round() / 10.0, "broke": broke, "bonds": seams.len(), "loose": world.clusters(), "ground": ground, "kept_whole": world.kept_whole(), "retaken": world.retaken(), "chunks": came.len(), "duds": duds, "bars_holding": world.bars()[0], "bars_torn": world.bars()[1], "most_pairs": worst.pairs, "clashes": worst.clashes, "colors": worst.colors, "unsolved": (world.unsolved()[0] * 1e4).round() / 1e4, "unsolved_worst_frame": (world.unsolved()[1] * 1e4).round() / 1e4, "energy": energy,
"standing": {"hardest": standing.iter().fold(0f32, |a, x| a.max(*x)), "over": standing.iter().filter(|x| **x > 1.0).count(), "joints": hardest},
"stress": {"steps": world.stress().steps, "most_rounds": world.stress().most_rounds, "solved": world.stress().solved, "at_limit": world.stress().at_limit, "broken_down": world.stress().broken_down, "not_a_number": world.stress().not_a_number, "turned": world.stress().turned, "mended": world.stress().mended, "alone": world.stress().alone, "worst_error": world.stress().worst,
                    "first_unsolved": world.stress().first.map(|(step, round, end)| serde_json::json!({"step": step, "round": round, "end": end}))}});
                    if let Some(p) = world.profile.take() {
                        let mut p: Vec<_> = p.into_iter().collect();
                        p.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                        for (k, (s, c)) in p.iter().take(14) {
                            eprintln!("  {k:<10}{:9.1} ms {c:7} runs", s * 1e3);
                        }
                    }
                    let mut report = report;
                    if let (Some(flow), Some(water)) = (&flow, pushed_by) {
                        report["pushed"] = flow.report(water, beats);
                    }
                    let s = Saved { last, lost: worst.lost, report, events, poses, fine, came };
                    s.store(&key);
                    s
                };
                let Saved { lost, mut report, mut events, mut poses, fine, came, .. } = saved;
                if let Some(said) = report
                    .get_mut("pushed")
                    .and_then(|p| p.as_object_mut())
                    .and_then(|p| p.remove("said"))
                    .and_then(|s| serde_json::from_value::<Vec<String>>(s).ok())
                {
                    made.warnings.extend(said.into_iter().map(|s| format!("{name}: {s}")));
                }
                if let Some((set, basin, water, whole)) = &pushing {
                    let solids: Vec<&Solid> = pieces.iter().take(count).map(|p| &p.solid).collect();
                    carried.insert(
                        water.as_str(),
                        Carrying {
                            load: crate::pushes::load(&solids, fine, beats),
                            whole: whole.clone(),
                            met: crate::water::walls(set, basin).map(String::from).collect(),
                        },
                    );
                }
                report["cache"] = Saved::folder().map(|f| f.join(&key).display().to_string()).into();
                if !free.is_empty() {
                    report["unjoined"] = unjoined;
                }
                // Parts modeled into each other are joined there, so this is told, but no warning.
                if !crossing.is_empty() {
                    report["crossing"] = crossing.into();
                }
                let loose = poses.split_off(count);
                // Before a fall alone leaves: it must hear them too.
                let duds: Vec<[usize; 3]> = report
                    .as_object_mut()
                    .and_then(|r| r.remove("duds"))
                    .and_then(|d| serde_json::from_value(d).ok())
                    .unwrap_or_default();
                if let Some([n, all, kept]) = duds.first() {
                    let what = if *all == 0 {
                        "has no piece and no joint of those it may touch in its box".to_string()
                    } else {
                        format!(
                            "left {kept} of the {all} pieces in its box standing, because they are still joined to something outside the box; a box must reach past both ends of what it crushes, to where the joints are"
                        )
                    };
                    made.warnings.push(format!(
                        "{name}: charge {} (frame {}) {what}{}",
                        n + 1,
                        charges[*n].frame,
                        if duds.len() > 1 { format!(". {} charges did so", duds.len()) } else { String::new() }
                    ));
                }
                if report["standing"]["over"].as_u64().unwrap_or(0) > 0 {
                    made.warnings.push(format!("{name}: {} joints cannot bear {} and break as soon as they may, before any charge; hardest is {} to {}, at {:.2} times its strength",
                report["standing"]["over"], if pushing.is_some() { "the weight and the water on them" } else { "the weight on them" }, report["standing"]["joints"][0][0], report["standing"]["joints"][0][1], report["standing"]["hardest"].as_f64().unwrap_or(0.0)));
                }
                if let Some(first) = report["stress"]["first_unsolved"].as_object() {
                    made.warnings.insert(0, format!("{name}: STRESSES NOT SOLVED in {} of {} steps, so what broke there may be wrong: {} ran out of rounds, {} broke down; first in step {}, round {} ({}); largest error left {:.1e} times what is good enough",
                report["stress"]["steps"].as_u64().unwrap_or(0) - report["stress"]["solved"].as_u64().unwrap_or(0), report["stress"]["steps"], report["stress"]["at_limit"], report["stress"]["broken_down"], first["step"], first["round"], first["end"].as_str().unwrap_or(""), report["stress"]["worst_error"].as_f64().unwrap_or(0.0)));
                }
                if report["clashes"].as_u64().unwrap_or(0) > 0 {
                    made.warnings.push(format!(
                        "{name}: a piece touched too many others at once; another run may differ slightly"
                    ));
                }
                if let Some(share) = report["unsolved"].as_f64().filter(|x| *x > UNSOLVED) {
                    made.warnings.push(format!("{name}: {:.0}% of the push between the pieces was left unsolved, so blows take too much or too little; double `rounds` until it is under {:.0}%, and with fewer than 8 `steps` double those too: what long steps get wrong does not show in this number", share * 100.0, UNSOLVED * 100.0));
                }
                if let Some(share) = report["energy"]["false_push"].as_f64().filter(|x| x.abs() > FALSE_PUSH) {
                    made.warnings.push(format!("{name}: pieces that lie or fall in heaps were pushed {} by {:.0}% of their weight more than anything real pushes them, because their contacts were not solved to the end{}. Heaps come down too {} and give off the wrong amount of dust; more `rounds` make it less", if share > 0.0 { "down" } else { "up" }, share.abs() * 100.0, report["energy"]["balance"].as_f64().map_or(String::new(), |x| format!("; hits, friction and steel together took {x} times the energy that was lost")), if share > 0.0 { "fast" } else { "slowly" }));
                }
                if report["kept_whole"].as_u64().unwrap_or(0) > 0 {
                    made.warnings.push(format!("{name}: {} pieces were hit hard enough to be ground but stayed whole, mostly because `rubble` ran out; raise it from {}", report["kept_whole"], extra.len()));
                }
                if lost > 0 {
                    made.warnings.push(format!("{name}: {lost} contacts were dropped; pieces may overlap"));
                }
                if let Some(falls) = &mut falls {
                    let of = pieces
                        .iter()
                        .take(count)
                        .map(|p| (scene.objects[from[p.part]].path.clone(), p.solid.clone()))
                        .collect();
                    falls.push(Fall { step: name.clone(), pieces: of, poses });
                    made.report.insert(name.clone(), report);
                    for i in cuts.values_mut().flat_map(|c| &mut c.from) {
                        *i -= (0..*i).filter(|g| from.contains(g)).count();
                    }
                    let mut i = 0;
                    scene.objects.retain(|_| {
                        i += 1;
                        !from.contains(&(i - 1))
                    });
                    continue;
                }
                let frames = poses.first().map_or(0, |p| p.len());
                let place = |i: u32, k: usize| {
                    if (i as usize) < count {
                        poses[i as usize][k]
                    } else {
                        Pose { p: DVec3::ZERO, q: glam::DQuat::IDENTITY }
                    }
                };
                let first = scene.frames[0];
                let opened = debris.as_ref().map(|d| {
                    crate::breaks::openings(
                        &events,
                        &seams,
                        first,
                        d.gap,
                        &place,
                        frames.min((last - first + 1).max(1) as usize),
                    )
                });
                if let Some(o) = &opened {
                    crate::breaks::dust(&mut events, &seams, o, first, frame_seconds);
                }
                // A broken joint gives off as much dust as its less dusty side.
                let powdery = |i: usize| powder.get(&from[pieces[i].part]).copied().unwrap_or(1.0);
                for e in &mut events {
                    if e.energy > 0.0 {
                        if (e.what.bond as usize) < count {
                            e.energy *= powdery(e.what.bond as usize) as f32;
                        }
                    } else if let Some(s) = seams.get(e.what.bond as usize) {
                        e.what.area *= [s.a, s.b]
                            .iter()
                            .map(|i| *i as usize)
                            .filter(|i| *i < count)
                            .map(powdery)
                            .fold(f64::INFINITY, f64::min) as f32;
                    }
                }
                report["wait"] = serde_json::json!((start.elapsed().as_secs_f64() * 10.0).round() / 10.0);
                let mut crumbs = vec![];
                if let (Some(d), Some(o)) = (debris, &opened) {
                    let share = |i: usize| {
                        [seams[i].a, seams[i].b]
                            .iter()
                            .map(|i| *i as usize)
                            .filter(|i| *i < count)
                            .map(powdery)
                            .fold(1.0, f64::min)
                            .max(0.0)
                            .sqrt()
                    };
                    let solid = |i: u32| pieces[i as usize].solid.clone();
                    let floor: Vec<Solid> = pieces[count..].iter().map(|p| p.solid.clone()).collect();
                    let (bits, wanted) =
                        crate::breaks::bits(d, &seams, o, &share, &solid, &place, &floor, frames, frame_seconds);
                    report["opened"] = o.len().into();
                    report["debris"] = bits.len().into();
                    report["debris_wanted"] = wanted.into();
                    report["debris_smallest"] = serde_json::json!(
                        (bits.iter().map(|b| b.across).fold(f64::INFINITY, f64::min) * 1000.0).round() / 1000.0
                    );
                    let tint = inside.map(|x| x as f32);
                    if self.steps.values().any(|s| matches!(s, Step::Gas { .. })) {
                        made.crumbs.extend(bits.iter().map(|b| (b.solid.mass().volume, b.poses.clone())));
                    }
                    crumbs.extend(bits.into_iter().enumerate().map(|(k, b)| {
                        let s = &seams[b.joint];
                        let whole = &scene.objects[from[pieces[s.a.min(s.b) as usize].part]];
                        let (points, triangles, colors) = crate::breaks::skin(&b.solid, &b.solid, 0.0, tint);
                        Object {
                            path: format!("{}/bit{k}", whole.path),
                            material: whole.material.clone(),
                            points,
                            triangles,
                            colors,
                            shapes: vec![],
                            poses: b.poses,
                            spin: None,
                            ghost: true,
                            bvh: Default::default(),
                            offset_frames: 0.0,
                        }
                    }));
                }
                made.report.insert(name.clone(), report);
                made.events.extend(events);
                // Gas goes off at uneven spots in the box, carried along with the pieces that started there.
                let middles: Vec<DVec3> = bodies.iter().take(count).map(|b| b.solid.mass().center).collect();
                for (n, c) in charges.iter().enumerate().filter(|(_, c)| c.gas > 0.0) {
                    let near: Vec<usize> = (0..count)
                        .filter(|i| middles[*i].cmpge(c.min).all() && middles[*i].cmple(c.max).all())
                        .collect();
                    let spot = |i: usize, k: u64| {
                        let h = blake3::hash(
                            &[(n as u64).to_le_bytes(), (i as u64).to_le_bytes(), k.to_le_bytes()].concat(),
                        );
                        u32::from_le_bytes(h.as_bytes()[..4].try_into().unwrap()) as f64 / u32::MAX as f64
                    };
                    let shares: Vec<f64> = (0..24).map(|i| 0.1 + spot(i, 3).powi_(3)).collect();
                    let total: f64 = shares.iter().sum();
                    let mut moved = DVec3::ZERO;
                    for (age, part) in
                        fading(c.lasts * stoked_core::time::Clock { fps: scene.fps, start: 0 }.frame_seconds().recip())
                            .into_iter()
                            .enumerate()
                    {
                        // Follow the heavy pieces; a pane that drops out does not take the leak with it.
                        let k = (c.frame - scene.frames[0]).max(1) as usize - 1 + age;
                        let sum = near
                            .iter()
                            .map(|i| {
                                (
                                    poses[*i][k.min(poses[*i].len() - 1)].point(middles[*i]) - middles[*i],
                                    bodies[*i].solid.mass().volume,
                                )
                            })
                            .filter(|d| d.0.length() < 200.0)
                            .fold((DVec3::ZERO, 0.0), |a, d| (a.0 + d.0 * d.1, a.1 + d.1));
                        if sum.1 > 0.0 {
                            moved = sum.0 / sum.1;
                        }
                        for (i, share) in shares.iter().enumerate() {
                            let p = c.min + (c.max - c.min) * DVec3::new(spot(i, 0), spot(i, 1), spot(i, 2)) + moved;
                            made.events.push(Event {
                                frame: c.frame + age as i32,
                                what: Break { bond: u32::MAX, p: p.as_vec3().to_array(), v: [0.0; 3], area: 0.0 },
                                gas: (c.gas * part * share / total) as f32,
                                energy: 0.0,
                            });
                        }
                    }
                }
                let mut ground: Vec<u32> = came.iter().map(|c| c[1]).collect();
                ground.sort_unstable();
                ground.dedup();
                let parts: HashMap<u32, Vec<Solid>> =
                    ground.into_par_iter().map(|body| (body, split(&pieces[body as usize].solid, body))).collect();
                let broken: Vec<Solid> =
                    came.iter().map(|[_, body, which]| parts[body][*which as usize].clone()).collect();
                made.rubble.par_extend(pieces[..count].par_iter().zip(&poses).map(|(p, poses)| {
                    let m = p.solid.mass();
                    Rubble { volume: m.volume, center: m.center, points: p.solid.fill(0.35), poses: poses.clone() }
                }));
                made.rubble.par_extend(came.par_iter().zip(&broken).map(|([i, ..], s)| {
                    let poses = &loose[*i as usize];
                    let m = s.mass();
                    Rubble { volume: m.volume, center: m.center, points: s.fill(0.35), poses: poses.clone() }
                }));
                if self.steps.values().any(|s| matches!(s, Step::Gas { .. })) {
                    // What gives no dust, such as steel and glass, presses out next to no air either.
                    let hard = |i: usize| i < count && powdery(i) <= 0.0;
                    let new = made.rubble.len() - count - came.len();
                    let out = crate::breaks::pressed(
                        &made.rubble[new..],
                        &|i| !hard(i),
                        frames.min((last - first + 1).max(1) as usize),
                    );
                    made.pressed
                        .extend(out.into_iter().map(|(k, p, x)| (first + k as i32, p.as_vec3().to_array(), x as f32)));
                }
                let inside = inside.map(|x| x as f32);
                let chunks: Vec<Object> = came
                    .par_iter()
                    .zip(&broken)
                    .map(|([i, parent, _], solid)| {
                        let whole = &scene.objects[from[pieces[*parent as usize].part]];
                        let (points, triangles, colors) =
                            crate::breaks::skin(solid, &wholes[pieces[*parent as usize].part], rough, inside);
                        Object {
                            path: format!("{}/{parent}/chunk{i}", whole.path),
                            material: whole.material.clone(),
                            points,
                            triangles,
                            colors,
                            shapes: vec![],
                            poses: loose[*i as usize].clone(),
                            spin: None,
                            ghost: true,
                            bvh: Default::default(),
                            offset_frames: 0.0,
                        }
                    })
                    .collect();
                // Who rides on what, before the pieces are used up.
                let load =
                    if riders.is_empty() { vec![] } else { matching(scene, riders, &format!("steps/{name}/riders"))? };
                let mut carries = vec![false; count];
                let mut carried: Vec<Object> = vec![];
                for &i in &load {
                    let o = &scene.objects[i];
                    let at = format!("steps/{name}/riders");
                    if o.poses.len() > 1 {
                        return Err(Diagnostic::error(
                            "BAD_OBJECT",
                            at,
                            format!("{} is animated; only still objects can ride", o.path),
                        ));
                    }
                    if from.contains(&i) || floor.contains(&i) {
                        return Err(Diagnostic::error(
                            "BAD_OBJECT",
                            at,
                            format!("{} is part of the simulation; it cannot also ride", o.path),
                        ));
                    }
                    let rest = o.poses[0];
                    let middle = o.points.iter().map(|p| rest.point(*p)).sum::<DVec3>() / o.points.len().max(1) as f64;
                    let Some(on) = (0..count).min_by(|a, b| {
                        outside(&pieces[*a].solid, middle).total_cmp(&outside(&pieces[*b].solid, middle))
                    }) else {
                        continue;
                    };
                    carries[on] = true;
                    carried.push(Object {
                        path: format!("{}/rides", o.path),
                        ghost: true,
                        bvh: Default::default(),
                        poses: poses[on].iter().map(|m| Pose { p: m.point(rest.p), q: m.q * rest.q }).collect(),
                        ..o.clone()
                    });
                }
                if !skins.is_empty() {
                    let at = format!("steps/{name}/skins");
                    let _says = Progress::new(format!("{name}: bending skins"));
                    let solids: Vec<&Solid> = pieces.iter().take(count).map(|p| &p.solid).collect();
                    for i in matching(scene, skins, &at)? {
                        let o = &mut scene.objects[i];
                        let bad =
                            |why: &str| Err(Diagnostic::error("BAD_OBJECT", at.clone(), format!("{} {why}", o.path)));
                        if o.poses.len() > 1 || !o.shapes.is_empty() {
                            return bad("moves already; only still objects can bend with the pieces");
                        }
                        if from.contains(&i) || floor.contains(&i) {
                            return bad("is part of the simulation; it cannot also be a skin");
                        }
                        if load.contains(&i) {
                            return bad("is among the riders; it cannot also be a skin");
                        }
                        crate::skins::bend(o, &solids, &poses, *tear);
                    }
                }
                let mut skins: Vec<crate::breaks::Mesh> = {
                    pieces[..count]
                        .par_iter()
                        .map(|p| crate::breaks::skin(&p.solid, &wholes[p.part], rough, inside))
                        .collect()
                };
                if rough > 0.0 {
                    for (i, s) in seams.iter().enumerate().filter(|(_, s)| {
                        s.steel > 0.0
                            && (s.a.max(s.b) as usize) < count
                            && pieces[s.a as usize].part == pieces[s.b as usize].part
                    }) {
                        for (me, other, out) in [(s.a, s.b, s.normal), (s.b, s.a, -s.normal)] {
                            crate::breaks::stubs(
                                &mut skins[me as usize],
                                &pieces[me as usize].solid,
                                &pieces[other as usize].solid,
                                s,
                                out,
                                (i as u64) << 1 | (me == s.b) as u64,
                            );
                        }
                    }
                }
                let mut fresh: Vec<Object> = pieces
                    .into_iter()
                    .take(count)
                    .zip(poses)
                    .enumerate()
                    .map(|(i, (p, poses))| {
                        let whole = &scene.objects[from[p.part]];
                        let (points, triangles, colors) = std::mem::take(&mut skins[i]);
                        let still = poses
                            .iter()
                            .all(|q| q.p.distance(poses[0].p) < 1e-6 && q.q.dot(poses[0].q).abs() > 1.0 - 1e-12);
                        Object {
                            path: format!("{}/{i}", whole.path),
                            material: whole.material.clone(),
                            points,
                            triangles,
                            colors,
                            poses: if still { vec![poses[0]] } else { poses },
                            spin: None,
                            ghost: true,
                            bvh: Default::default(),
                            offset_frames: 0.0,
                            shapes: vec![],
                        }
                    })
                    .collect();
                // What later rigid steps will break has moved up in the list.
                for i in cuts.values_mut().flat_map(|c| &mut c.from) {
                    *i -= (0..*i).filter(|g| from.contains(g) || load.contains(g)).count();
                }
                let mut i = 0;
                scene.objects.retain(|_| {
                    i += 1;
                    !from.contains(&(i - 1)) && !load.contains(&(i - 1))
                });
                let mut i = 0;
                fresh.retain(|_| {
                    i += 1;
                    !carries[i - 1]
                });
                // Pieces stay last: grains and gas look for them there.
                scene.objects.extend(crumbs);
                scene.objects.append(&mut fresh);
                scene.objects.append(&mut carried);
                scene.objects.extend(chunks);
            }
        }
        if falls.is_some() {
            return Ok(made);
        }
        for (name, s) in &self.steps {
            if let Step::Water { program } = s {
                let basin = match carried.remove(name.as_str()) {
                    None => self.basin(name, program, scene, &[])?,
                    Some(c) => {
                        let mut basin = self.basin(name, program, scene, &c.whole)?;
                        basin.carried = Some(c.load);
                        // Both runs must meet the same set, or the water drawn is not the water that pushed.
                        let now: Vec<&str> = crate::water::walls(scene, &basin).collect();
                        let odd: Vec<&str> = now
                            .iter()
                            .copied()
                            .filter(|w| !c.met.iter().any(|m| m == w))
                            .chain(c.met.iter().map(|m| m.as_str()).filter(|m| !now.contains(m)))
                            .take(4)
                            .collect();
                        if !odd.is_empty() {
                            made.warnings.push(format!("{name}: the water that is drawn runs around other things than the water that pushed the pieces: {}. Pieces of another rigid step can stand in its way only if that step comes first by name", odd.join(", ")));
                        }
                        basin
                    }
                };
                made.basins.push(basin);
            }
        }
        for (name, s) in &self.steps {
            if let Step::Sheet(s) = s {
                let (flood, report) = s.run(name, scene, last)?;
                made.floods.push(flood);
                made.report.insert(name.clone(), report);
            }
        }
        // Pieces of rigid steps are the last objects of the scene.
        for (name, s) in &self.steps {
            if let Step::Grains(h) = s {
                let rubble = (scene.objects.len() - made.rubble.len()..scene.objects.len()).collect();
                let (pile, report, events, warnings) = h.run(name, &self.folder, scene, &rubble, last)?;
                made.piles.push(pile);
                made.report.insert(name.clone(), report);
                made.events.extend(events);
                made.warnings.extend(warnings);
            }
        }
        for (name, s) in &self.steps {
            if let Step::Cloth(c) = s {
                let known = made.warnings.len();
                let ran = c.run(name, scene, &mut made, last, |gas| match self.steps.get(gas) {
                    Some(Step::Gas { program, controls }) => {
                        crate::gas::Effect::load(&self.folder.join(program))?.with(controls)
                    }
                    _ => Err(Diagnostic::error(
                        "NO_STEP",
                        format!("steps/{name}/wind/from"),
                        format!("no gas step called {gas}"),
                    )
                    .with(self.steps.iter().filter(|s| matches!(s.1, Step::Gas { .. })).map(|s| s.0))),
                });
                // What was wrong from the start is why it fails, more likely than not.
                ran.map_err(|mut e| {
                    for w in &made.warnings[known..] {
                        e.message += &format!("\n{w}");
                    }
                    e
                })?;
            }
        }
        for left in cuts.keys() {
            made.warnings.push(format!("{left}: no step uses these pieces"));
        }
        Ok(made)
    }
}

/// A finished rigid step on disk, so that changing the dust does not mean dropping the building again.
struct Saved {
    last: i32,
    lost: u32,
    report: serde_json::Value,
    events: Vec<Event>,
    poses: Vec<Vec<Pose>>,
    /// The pieces again, several poses a frame, if water pushed them.
    fine: Vec<Vec<Pose>>,
    /// Each chunk that appeared, the piece it came from, and which part of it.
    came: Vec<[u32; 3]>,
}
impl Saved {
    /// Everything the result depends on, including the solver itself.
    fn key(
        bodies: &[Body],
        seams: &[Seam],
        soft: &[f64],
        settings: &Settings,
        charges: &[Charge],
        picks: &[Vec<bool>],
        span: f64,
        frames: [i32; 2],
    ) -> String {
        let mut h = blake3::Hasher::new();
        h.update(stoked_sim::rigid::SOURCE.as_bytes());
        h.update(
            format!("{settings:?} {charges:?} {picks:?} {span:?} {frames:?} {:?}", std::env::var("EASE")).as_bytes(),
        );
        for b in bodies {
            h.update(&b.density.to_le_bytes());
            for p in b.solid.points() {
                for x in p.to_array() {
                    h.update(&x.to_le_bytes());
                }
            }
        }
        for x in soft {
            h.update(&x.to_le_bytes());
        }
        for s in seams {
            h.update(&s.a.to_le_bytes());
            h.update(&s.b.to_le_bytes());
            for x in [s.area, s.times, s.steel].into_iter().chain(s.center.to_array()) {
                h.update(&x.to_le_bytes());
            }
        }
        h.finalize().to_hex()[..32].to_string()
    }
    /// `STOKED_CACHE` names another place, so that runs side by side do not get mixed up.
    fn folder() -> Option<std::path::PathBuf> {
        crate::cache("steps")
    }
    /// Usable if it ran at least to frame `last`. Anything odd about the file means simulating again.
    fn load(key: &str, last: i32, count: usize) -> Option<Self> {
        let all = std::fs::read(Self::folder()?.join(key)).ok()?;
        let cut = all.iter().position(|b| *b == b'\n')?;
        let head: serde_json::Value = serde_json::from_slice(&all[..cut]).ok()?;
        let n = |k: &str| head[k].as_i64();
        let (events, frames) = (n("events")? as usize, n("frames")? as usize);
        let body = &all[cut + 1..];
        let [many, long] = [n("fine_pieces").unwrap_or(0) as usize, n("fine_poses").unwrap_or(0) as usize];
        if (n("last")? as i32) < last || frames == 0 || body.len() != events * 40 + (count * frames + many * long) * 56
        {
            return None;
        }
        let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let events = body[..events * 40]
            .chunks_exact(40)
            .map(|c| {
                let w = |i: usize| word(&c[i * 4..i * 4 + 4]);
                let f = |i| f32::from_bits(w(i));
                Event {
                    frame: w(0) as i32,
                    what: Break { bond: w(1), p: [f(2), f(3), f(4)], v: [f(5), f(6), f(7)], area: f(8) },
                    gas: 0.0,
                    energy: f(9),
                }
            })
            .collect::<Vec<_>>();
        let read = |b: &[u8], frames: usize| -> Vec<Vec<Pose>> {
            if frames == 0 {
                return vec![];
            }
            b.chunks_exact(frames * 56)
                .map(|c| {
                    c.chunks_exact(56)
                        .map(|c| {
                            let x = |i: usize| f64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
                            Pose { p: DVec3::new(x(0), x(1), x(2)), q: glam::DQuat::from_xyzw(x(3), x(4), x(5), x(6)) }
                        })
                        .collect()
                })
                .collect()
        };
        let (poses, fine) = body[events.len() * 40..].split_at(count * frames * 56);
        let (poses, fine) = (read(poses, frames), read(fine, long));
        let mut report = head["report"].clone();
        report["saved"] = true.into();
        Some(Self {
            last: n("last")? as i32,
            lost: n("lost")? as u32,
            report,
            events,
            poses,
            fine,
            came: serde_json::from_value(head["came"].clone()).ok()?,
        })
    }
    /// Failing to save costs time later, nothing else.
    fn store(&self, key: &str) {
        let Some(folder) = Self::folder() else { return };
        let mut head = serde_json::json!({"last": self.last, "lost": self.lost, "report": self.report, "came": self.came, "events": self.events.len(), "frames": self.poses.first().map_or(0, |p| p.len())});
        if let Some(p) = self.fine.first() {
            (head["fine_pieces"], head["fine_poses"]) = (self.fine.len().into(), p.len().into());
        }
        let mut out = head.to_string().into_bytes();
        out.push(b'\n');
        for e in &self.events {
            for w in [e.frame as u32, e.what.bond]
                .into_iter()
                .chain(e.what.p.iter().chain(&e.what.v).chain([&e.what.area, &e.energy]).map(|x| x.to_bits()))
            {
                out.extend(w.to_le_bytes());
            }
        }
        for p in self.poses.iter().chain(&self.fine).flatten() {
            for x in p.p.to_array().into_iter().chain(p.q.to_array()) {
                out.extend(x.to_le_bytes());
            }
        }
        let _ = std::fs::create_dir_all(&folder);
        let part = folder.join(format!("{key}.{}", std::process::id()));
        if std::fs::write(&part, out).is_ok() {
            let _ = std::fs::rename(&part, folder.join(key));
        }
        // Keep the newest few gigabytes.
        let mut all: Vec<_> = std::fs::read_dir(&folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|f| {
                let m = f.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), f.path()))
            })
            .collect();
        all.sort_by_key(|f| std::cmp::Reverse(f.0));
        let mut sum = 0;
        for (_, size, path) in all {
            sum += size;
            if sum > 4 << 30 {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exposure_moves_between_keys_and_holds_outside_them() {
        let e: Exposure = serde_json::from_str("[[10, 1.0], [20, 2.0]]").unwrap();
        assert_eq!([0, 10, 15, 20, 99].map(|f| e.at(f)), [1.0, 1.0, 1.5, 2.0, 2.0]);
        assert_eq!(serde_json::from_str::<Exposure>("0.7").unwrap().at(5), 0.7);
    }
    #[test]
    fn a_rider_belongs_to_the_block_it_stands_in() {
        let cube = |x: f64| {
            let c: Vec<DVec3> =
                (0..8).map(|k| DVec3::new(x + (k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64)).collect();
            Solid::from_mesh(
                &c,
                &[
                    [0, 2, 3],
                    [0, 3, 1],
                    [4, 5, 7],
                    [4, 7, 6],
                    [0, 1, 5],
                    [0, 5, 4],
                    [2, 6, 7],
                    [2, 7, 3],
                    [0, 4, 6],
                    [0, 6, 2],
                    [1, 3, 7],
                    [1, 7, 5],
                ],
            )
            .unwrap()
        };
        let p = DVec3::new(1.2, 0.5, 0.5);
        assert!((outside(&cube(0.0), p) - 0.2).abs() < 1e-9 && outside(&cube(1.0), p) < 0.0);
    }
    /// Each step breaks its own objects, whatever an earlier one took out of the scene.
    #[test]
    fn two_rigid_steps_in_one_shot() {
        let cube = |name: &str, x: f64| {
            serde_json::json!({"path": name, "material": "m", "poses": [{"p": [x, 0.0, 5.0], "q": [0.0, 0.0, 0.0, 1.0]}],
            "points": (0..8).map(|k| [(k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64]).collect::<Vec<_>>(),
            "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 3], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [],
            "objects": [cube("/A", 0.0), cube("/B", 10.0), cube("/Stays", 20.0), cube("/C", 30.0)]})).unwrap();
        let fall = |of: &str| serde_json::json!({"do": "rigid", "pieces": of, "strength": 1e6, "shear": 1e6});
        let cut = |of: &str| serde_json::json!({"do": "fracture", "of": [of], "size": 5});
        let shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"a": cut("/A"), "c": cut("/C"), "fall_a": fall("a"), "fall_c": fall("c")}})).unwrap();
        shot.run(&mut scene, 3).unwrap();
        let mut left: Vec<&str> = scene.objects.iter().map(|o| &o.path[..2]).collect();
        left.sort();
        assert_eq!(left, ["/A", "/B", "/C", "/S"]);
    }
    /// A slab breaks over a sill. The pieces it is cut into are the same to the last bit on every system; where they
    /// come to lie, on every Linux with an NVIDIA card and compiler 12.8. Written down on 29 December 2026 (how they
    /// lie anew on 31 December, when the sums of the solver changed order): a change that moves digits has to move these too, on
    /// purpose. Red on one machine only? It asks the system for something.
    #[test]
    fn a_small_fall_lies_the_same_everywhere() {
        let block = |name: &str, lo: [f64; 3], hi: [f64; 3], turn: f64| {
            serde_json::json!({"path": name, "material": "m", "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, (turn / 2.0).sin_(), (turn / 2.0).cos_()]}],
            "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
            "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 60], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [],
            "objects": [block("/Ground", [-9.0, -9.0, -1.0], [9.0, 9.0, 0.0], 0.0), block("/Sill", [-0.2, -3.0, 0.0], [0.2, 3.0, 0.6], 0.3), block("/Slab", [-2.0, -1.5, 3.0], [2.5, 1.5, 3.25], 0.7)]})).unwrap();
        let shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"cut": {"do": "fracture", "of": ["/Slab"], "size": 0.35, "seed": 3, "rough": 0.03},
            "fall": {"do": "rigid", "pieces": "cut", "on": ["/Ground", "/Sill"], "density": 2400, "strength": 2e6, "shear": 3e6, "toughness": 0.02, "friction": 0.6}}})).unwrap();
        let made = shot.run(&mut scene, 60).unwrap();
        let (mut cut, mut lie) = (blake3::Hasher::new(), blake3::Hasher::new());
        let mut all: Vec<_> = scene.objects.iter().filter(|o| o.path.starts_with("/Slab")).collect();
        all.sort_by(|a, b| a.path.cmp(&b.path));
        for o in &all {
            for x in o.points.iter().flat_map(|p| p.to_array()) {
                cut.update(&x.to_bits().to_le_bytes());
            }
            for x in o.poses.iter().flat_map(|p| p.p.to_array().into_iter().chain(p.q.to_array())) {
                lie.update(&x.to_bits().to_le_bytes());
            }
        }
        let got = [cut, lie].map(|h| h.finalize().to_hex()[..16].to_string());
        println!("{} pieces, {} events, {got:?}", all.len(), made.events.len());
        assert!(all.len() > 50 && made.events.len() > 20);
        assert_eq!(got[0], "dcd93888fa7f9732");
        if cfg!(target_os = "linux") {
            assert_eq!(got[1], "42c6207fe702e3fd");
        }
    }
    /// A plank held by a wall in `on`: the joint between the two can be named like any other. Weak, it lets go; weak
    /// with steel, the plank hangs down on it as on a hinge.
    #[test]
    fn a_joint_with_a_support_can_be_named() {
        let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| {
            serde_json::json!({"path": name, "material": "m", "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}],
            "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
            "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        // Where the ends of the plank are after two seconds: at the wall, and the far one.
        let play = |joints: serde_json::Value| {
            let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 48], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [],
                "objects": [block("/Wall", [-1.0, -1.0, 0.0], [0.0, 1.0, 20.0]), block("/Plank", [0.0, -0.5, 15.0], [2.0, 0.5, 15.2])]})).unwrap();
            let shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"cut": {"do": "fracture", "of": ["/Plank"], "size": 40, "whole": ["/Plank"]},
                "fall": {"do": "rigid", "pieces": "cut", "on": ["/Wall"], "strength": 5e6, "shear": 5e6, "stretch": 1.0, "joints": joints}}})).unwrap();
            let made = shot.run(&mut scene, 48).unwrap();
            assert!(!made.warnings.iter().any(|w| w.contains("touches")), "{:?}", made.warnings);
            let end = *scene.objects.iter().find(|o| o.path.starts_with("/Plank")).unwrap().poses.last().unwrap();
            [0.0, 2.0].map(|x| end.point(DVec3::new(x, 0.0, 15.1)).z - 15.1)
        };
        let named = |steel: f64| serde_json::json!([{"between": ["/Plank", "/Wall"], "times": 1e-4, "steel": steel}]);
        let (firm, hinge, loose) = (play(serde_json::json!([])), play(named(2e-4)), play(named(0.0)));
        assert!(firm[1].abs() < 0.02, "{firm:?}");
        assert!(hinge[0].abs() < 0.3 && hinge[1] < -1.0, "{hinge:?}");
        assert!(loose[0] < -5.0, "{loose:?}");
    }
    /// A plate on four posts, with a strip of cladding that is only drawn. Cut too coarsely the posts lose their
    /// joints: the report says so, and `whole` keeps them. The cladding goes down with the plate.
    #[test]
    fn a_report_names_pieces_and_lost_joints_and_skins_follow() {
        let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| {
            serde_json::json!({"path": name, "material": "m", "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}],
            "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
            "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        let mut all = vec![
            block("/Set/Ground", [-9.0, -9.0, -1.0], [9.0, 9.0, 0.0]),
            block("/Set/Plate", [-3.0, -3.0, 3.0], [3.0, 3.0, 3.2]),
            block("/Set/Strip", [-1.0, -3.06, 3.05], [1.0, -3.01, 3.15]),
        ];
        for (i, (x, y)) in [(-2.5, -2.5), (2.5, -2.5), (-2.5, 2.5), (2.5, 2.5)].into_iter().enumerate() {
            all.push(block(&format!("/Set/Post.{i}"), [x - 0.15, y - 0.15, 0.0], [x + 0.15, y + 0.15, 3.0]));
        }
        let play = |cut: serde_json::Value, skins: &[&str], top: f64| {
            let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 25], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": all})).unwrap();
            let mut cut = cut;
            (cut["do"], cut["of"]) = ("fracture".into(), serde_json::json!(["/Set/Plate", "/Set/Post*"]));
            let shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"cut": cut, "fall": {"do": "rigid", "pieces": "cut", "on": ["/Set/Ground"], "strength": 5e6, "shear": 5e6, "skins": skins,
                "charges": [{"frame": 3, "min": [-9, -9, -0.1], "max": [9, 9, top], "of": ["/Set/Post*"], "crush": true}]}}})).unwrap();
            shot.run(&mut scene, 25).map(|made| (scene, made))
        };
        let (_, coarse) = play(serde_json::json!({"size": 40}), &[], 3.1).unwrap();
        assert!(
            coarse
                .warnings
                .iter()
                .any(|w| w.contains("4 pairs of objects touch but are not joined") && w.contains("`whole`")),
            "{:?}",
            coarse.warnings
        );
        let (scene, made) = play(serde_json::json!({"size": 40, "whole": ["/Set/P*"]}), &["/Set/Strip"], 3.1).unwrap();
        assert!(made.warnings.is_empty(), "{:?}", made.warnings);
        assert_eq!(
            made.report["cut"]["which"]["/Set/Post*"],
            serde_json::json!({"objects": 4, "pieces": 4, "numbers": "1-4"})
        );
        assert_eq!(made.numbers["cut"][0], ("/Set/Plate".to_string(), [0, 0]));
        assert_eq!(made.report["cut"]["bonds"], 4);
        // The strip bends in place in the scene, and falls as far as the plate.
        let strip = scene.objects.iter().find(|o| o.path == "/Set/Strip").unwrap();
        let plate = scene.objects.iter().find(|o| o.path == "/Set/Plate/0").unwrap();
        let fell = |k: usize| plate.poses[k].point(DVec3::new(0.0, -3.0, 3.1)).z - 3.1;
        let hung = |k: usize| strip.shapes[k].iter().map(|p| f64::from(p[2])).sum::<f64>() / 8.0 - 3.1;
        assert!(
            fell(24) < -1.5 && (fell(24) - hung(24)).abs() < 0.1 && hung(1).abs() < 0.01,
            "{} {}",
            fell(24),
            hung(24)
        );
        // A box that ends below the plate leaves the posts hanging on it.
        let (_, short) = play(serde_json::json!({"size": 40, "whole": ["/Set/P*"]}), &[], 2.9).unwrap();
        assert!(
            short.warnings.len() == 1 && short.warnings[0].contains("left 4 of the 4 pieces"),
            "{:?}",
            short.warnings
        );
        for wrong in ["/Set/Plate", "/Set/Ground"] {
            assert_eq!(play(serde_json::json!({"size": 40}), &[wrong], 3.1).err().unwrap().code, "BAD_OBJECT");
        }
        assert_eq!(
            play(serde_json::json!({"size": 40, "whole": ["/Set/Strip"]}), &[], 3.1).err().unwrap().code,
            "BAD_OBJECT"
        );
    }
    /// A charge behind a wall throws the wall forward, all of it; one without `from` only spreads it sideways.
    #[test]
    fn a_wall_flies_away_from_the_charge() {
        let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| {
            serde_json::json!({"path": name, "material": "m", "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}],
            "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
            "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        let forward = |from: Option<[f64; 3]>| {
            let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 13], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [],
                "objects": [block("/Set/Ground", [-20.0, -20.0, -1.0], [20.0, 20.0, 0.0]), block("/Set/Wall", [-2.0, 0.0, 0.0], [2.0, 0.24, 3.0])]})).unwrap();
            let mut charge = serde_json::json!({"frame": 3, "min": [-9, -9, -1], "max": [9, 9, 9], "push": 10});
            if let Some(f) = from {
                charge["from"] = serde_json::json!(f);
            }
            let shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"cut": {"do": "fracture", "of": ["/Set/Wall"], "size": 0.8, "seed": 2},
                "fall": {"do": "rigid", "pieces": "cut", "on": ["/Set/Ground"], "strength": 5e5, "shear": 8e5, "charges": [charge]}}})).unwrap();
            shot.run(&mut scene, 13).unwrap();
            let went: Vec<f64> = scene
                .objects
                .iter()
                .filter(|o| o.path.starts_with("/Set/Wall/"))
                .map(|o| o.poses[0].p.y - o.poses[12].p.y)
                .collect();
            assert!(went.len() > 8);
            (went.iter().sum::<f64>() / went.len() as f64, went.iter().copied().fold(f64::MAX, f64::min))
        };
        let (mean, least) = forward(Some([0.0, 3.0, 1.5]));
        assert!(mean > 1.5 && least > 0.2, "{mean} {least}");
        let (mean, _) = forward(None);
        assert!(mean.abs() < 1.0, "{mean}");
    }
    /// A tank of loose plates holds its water until a charge throws the plates apart. Pieces come without a tree over
    /// their triangles; the water needs one.
    #[test]
    fn water_stays_in_a_tank_until_its_pieces_part() {
        let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| {
            serde_json::json!({"path": name, "material": "m", "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
            "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}], "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
        };
        let mut scene: Scene = serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 36], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": [
            block("/Set/Ground", [-3.0, -3.0, -0.5], [3.0, 3.0, 0.0]), block("/Set/Tank.floor", [-0.6, -0.6, 0.0], [0.6, 0.6, 0.15]),
            block("/Set/Tank.a", [-0.6, -0.6, 0.15], [-0.45, 0.6, 0.9]), block("/Set/Tank.b", [0.45, -0.6, 0.15], [0.6, 0.6, 0.9]),
            block("/Set/Tank.c", [-0.45, -0.6, 0.15], [0.45, -0.45, 0.9]), block("/Set/Tank.d", [-0.45, 0.45, 0.15], [0.45, 0.6, 0.9]), block("/Set/Water", [-0.45, -0.45, 0.15], [0.45, 0.45, 0.7])]})).unwrap();
        for o in &mut scene.objects {
            o.grow_tree();
        }
        let folder = std::env::temp_dir().join(format!("stoked-tank-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("water.metal"), r#"/*{"min": [-1.6, -1.6, 0], "size": [3.2, 3.2, 1.6], "open": [true, true, true, true, false, true], "cell": 0.05, "pools": ["/Set/Water"], "hits": ["/Set/Tank*"], "spray": 0}*/"#).unwrap();
        let mut shot: Shot = serde_json::from_value(serde_json::json!({"scene": "", "steps": {"cut": {"do": "fracture", "of": ["/Set/Tank*"], "size": 5, "whole": ["/Set/Tank*"]},
            "fall": {"do": "rigid", "pieces": "cut", "on": ["/Set/Ground"], "strength": 5e6, "shear": 5e6, "charges": [{"frame": 12, "min": [-2, -2, 0.1], "max": [2, 2, 2], "push": 3, "from": [0, 0, 0.5]}]},
            "water": {"do": "water", "program": "water.metal"}}})).unwrap();
        shot.folder = folder.clone();
        let made = shot.run(&mut scene, 36).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(made.basins[0].hits.len(), 5, "{:?}", made.basins[0].hits);
        let mut run = crate::water::Run::new(&scene, &made.basins[0]).unwrap();
        let mut within = vec![];
        for f in 1..=36 {
            run.at(f, false).unwrap();
            let (g, (spots, _)) = (run.water.grid, run.water.particles());
            let at: Vec<DVec3> = spots.iter().map(|s| g.origin + DVec3::from_array(s.x.map(f64::from)) * g.h).collect();
            assert!(at.iter().all(|p| p.is_finite()));
            within.push(
                at.iter().filter(|p| p.x.abs() < 0.5 && p.y.abs() < 0.5 && p.z > 0.1).count() as f64
                    / run.started as f64,
            );
        }
        // Whole up to the last frame in which no plate has moved by a millimeter. In that one the water already starts:
        // a wall pushes it with the speed it leaves the frame with.
        let whole = (0..36)
            .take_while(|k| {
                scene
                    .objects
                    .iter()
                    .filter(|o| o.path.starts_with("/Set/Tank") && o.poses.len() > 1)
                    .all(|o| o.poses[*k].p.distance(o.poses[0].p) < 1e-3)
            })
            .count();
        println!(
            "whole for {whole} frames, share of the water in the tank {within:.3?}, fastest {:.1} of {:?}",
            run.fastest,
            run.warnings()
        );
        assert!(
            run.started > 10_000 && whole >= 9 && within[..whole - 1].iter().all(|x| *x > 0.99),
            "it runs out of a whole tank: {within:.3?}"
        );
        assert!(within[35] < 0.5, "it stays where no wall is left: {within:.3?}");
    }
    #[test]
    fn a_leak_dies_away_and_lets_off_all_its_gas() {
        for frames in [0.0, 1.0, 4.0, 24.0] {
            let parts = fading(frames);
            assert_eq!(parts.len(), frames.max(1.0) as usize);
            assert!((parts.iter().sum::<f64>() - 1.0).abs() < 1e-9 && parts.windows(2).all(|w| w[0] > w[1]));
        }
    }
}
