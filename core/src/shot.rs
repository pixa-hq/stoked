//! The authored shot. Unknown fields are rejected at load time.
use crate::{
    Diagnostic,
    time::{Clock, Fps},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What the `format` field of a shot must say.
pub const FORMAT: &str = "stoked.shot/1";

/// A shot of sparks, as its file has it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub format: String,
    pub id: String,
    /// Baked scene, relative to the shot file.
    pub scene: String,
    pub camera: String,
    pub check_camera: Option<String>,
    pub fps: Fps,
    /// Inclusive host frame range.
    pub frames: [i32; 2],
    pub shutter_frames: [f64; 2],
    pub seed: u64,
    pub colliders: Vec<String>,
    /// Host animation retimes, in frames, keyed by object path.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub offset_frames: BTreeMap<String, f64>,
    pub effects: BTreeMap<String, Sparks>,
    /// Retakes across all effects together, after each effect's own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thin: Vec<Thin>,
    #[serde(default)]
    pub look: Look,
}

/// A constant, or keyframes `[[frame, value], ...]` with linear interpolation,
/// held at both ends and sampled at each birth.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged, expecting = "expected a number or keyframes [[frame, value], ...]")]
pub enum Curve {
    Constant(f64),
    Keys(Vec<[f64; 2]>),
}

impl Curve {
    /// The value at a frame, which may lie between two.
    pub fn at(&self, frame: f64) -> f64 {
        match self {
            Curve::Constant(v) => *v,
            Curve::Keys(k) => {
                let i = k.partition_point(|x| x[0] <= frame);
                if i == 0 {
                    return k[0][1];
                }
                if i == k.len() {
                    return k[i - 1][1];
                }
                let (a, b) = (k[i - 1], k[i]);
                a[1] + (b[1] - a[1]) * (frame - a[0]) / (b[0] - a[0])
            }
        }
    }
    fn valid(&self, lo: f64, hi: f64) -> bool {
        let ok = |v: f64| v >= lo && v <= hi;
        match self {
            Curve::Constant(v) => ok(*v),
            Curve::Keys(k) => {
                !k.is_empty()
                    && k.iter().all(|x| x[0].is_finite() && ok(x[1]))
                    && k.windows(2).all(|w| w[0][0] < w[1][0])
            }
        }
    }
}

/// `builtin/sparks@1`: hot fragments thrown off a moving contact. What a shot leaves out comes from its `kind`
/// in sparks.json, where all kinds are plain data.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sparks {
    pub rig: String,
    pub kind: String,
    /// The moving surface and what it touches. Contact is found from geometry.
    pub source: String,
    pub against: String,
    pub contact_distance_m: f64,
    /// `[first frame, last frame, exact births]`; births fall only on contact.
    pub birth_windows: Vec<[i64; 3]>,
    /// Fraction of the source's surface velocity the spark inherits.
    pub inherit: Curve,
    /// Speed off the surface that does not come from its motion, m/s, for a spark of middle size; goes with size to
    /// the power `eject_power`.
    pub eject_mps: [f64; 2],
    pub eject_power: f64,
    /// How far a spinning source carries chips along before it lets go, degrees, on average.
    pub carry_deg: Curve,
    /// Size of the contact, meters: along the way the source moves, and across it. Sparks start all over it, so they
    /// cross. 0: at the point found.
    pub patch_m: [f64; 2],
    /// Share of sparks that leave in bunches, as grit tears off a chip and its crumbs together: near each other in
    /// time, place and direction. Some bunches are far bigger than others. `bunch_hz` is how many come in a second.
    pub bunch: Curve,
    pub bunch_hz: f64,
    pub cone_deg: Curve,
    /// Rotates the fan about the contact normal and lifts it off the surface.
    pub yaw_deg: Curve,
    pub lift_deg: Curve,
    pub speed_scale: [f64; 2],
    /// True size of the glowing drop. Its drag, warming, burning and light follow from it.
    pub radius_m: [f64; 2],
    /// How much rarer big ones are: 1 is an even spread.
    pub radius_power: f64,
    pub density: f64,
    /// 1 is air.
    pub drag_scale: f64,
    /// How strongly uneven grains swerve. 0: never.
    pub swerve: f64,
    /// Kelvin at birth, and the range of what they burn at.
    pub start_k: [f64; 2],
    pub peak_k: [f64; 2],
    pub wobble_k: f64,
    /// A drop burns for its radius squared over this, m2/s, give or take `burn_spread`.
    pub burn_m2_per_s: f64,
    pub burn_spread: f64,
    /// Percent of carbon: 0 never bursts, 0.1 mild steel, 1 tool steel.
    pub carbon: Curve,
    /// Speed of the pieces of a burst, m/s.
    pub burst_mps: [f64; 2],
    pub restitution: f64,
    pub friction: f64,
    pub wind_mps: [f64; 3],
    pub emission_ev: Curve,
    /// Color on top of the black-body light: what a camera or a metal other than iron adds.
    pub tint: [f64; 3],
    /// Extra stops of light cast on the set only.
    pub cast_light_ev: Curve,
    /// Per-particle program: attribute name to bounded expression.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub program: BTreeMap<String, String>,
    /// Retakes. Applied to births, after IDs are assigned.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thin: Vec<Thin>,
}

/// How the picture is developed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Look {
    pub exposure: f64,
    pub haze: f64,
    pub film: f64,
    pub white: [f64; 3],
    /// Softness of lens and sensor: the width of a point of light, in pixels of a picture 1080 high.
    pub soft_px: f64,
    /// Each color clips on its own, as in a video camera, instead of rolling off like film. Bright orange goes yellow,
    /// then white.
    pub video: bool,
    /// The glow around bright things, 0 for none, and the color of the part that spreads wide: coated lenses often
    /// glare violet.
    pub glare: f64,
    pub glare_color: [f64; 3],
    /// Video color, kept at half size and sharpened: green and pink edges on thin bright lines. 0: none.
    pub color_edges: f64,
}
impl Default for Look {
    fn default() -> Self {
        Self {
            exposure: 2.2,
            haze: 1.0,
            film: 0.0,
            white: [1.0; 3],
            soft_px: 0.375,
            video: false,
            glare: 1.0,
            glare_color: [1.0; 3],
            color_edges: 0.0,
        }
    }
}

/// Fill in what each effect leaves out from its kind, "grinding" if it names none.
fn fill_kinds(doc: &mut serde_json::Value) -> Result<(), Diagnostic> {
    let kinds: serde_json::Value = serde_json::from_str(include_str!("sparks.json")).expect("sparks.json");
    let Some(effects) = doc.get_mut("effects").and_then(|e| e.as_object_mut()) else { return Ok(()) };
    for (name, e) in effects {
        let Some(e) = e.as_object_mut() else { continue };
        let kind = e.entry("kind").or_insert("grinding".into()).clone();
        let Some(data) = kind.as_str().and_then(|k| kinds.get(k)).and_then(|k| k.as_object()) else {
            return Err(Diagnostic::error("UNKNOWN_KIND", format!("/effects/{name}/kind"), format!("no kind {kind}"))
                .with(kinds.as_object().unwrap().keys().cloned()));
        };
        let base = kinds["grinding"].as_object().unwrap();
        for (k, v) in data.iter().chain(base) {
            if !e.contains_key(k) {
                e.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(())
}

/// Remove exactly `floor(N * remove_fraction)` of the births from a frame on.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thin {
    pub born_from_frame: f64,
    pub remove_fraction: f64,
}

impl Shot {
    /// Reads and checks a shot; gives everything that is wrong at once.
    pub fn parse(text: &str) -> Result<Self, Vec<Diagnostic>> {
        let bad = |e: serde_json::Error| {
            vec![Diagnostic::error("BAD_SHOT", format!("line {}", e.line()), crate::diag::plainly(text, &e))]
        };
        let mut doc = serde_json::from_str(text).map_err(bad)?;
        fill_kinds(&mut doc).map_err(|d| vec![d])?;
        let shot: Self = serde_json::from_value(doc)
            .map_err(|e| vec![Diagnostic::error("BAD_SHOT", "/", crate::diag::plainly(text, &e))])?;
        let found = shot.validate();
        if found.is_empty() { Ok(shot) } else { Err(found) }
    }
    /// Its frames in seconds.
    pub fn clock(&self) -> Clock {
        Clock { fps: self.fps, start: self.frames[0] }
    }

    fn validate(&self) -> Vec<Diagnostic> {
        let mut out = vec![];
        let mut check = |ok: bool, path: String, message: &str| {
            if !ok {
                out.push(Diagnostic::error("OUT_OF_RANGE", path, message));
            }
        };
        check(self.format == FORMAT, "/format".into(), "expected stoked.shot/1");
        check(self.fps.0 > 0 && self.fps.1 > 0, "/fps".into(), "both terms must be positive");
        check(self.frames[0] <= self.frames[1], "/frames".into(), "first frame is after last frame");
        check(
            self.shutter_frames[0] <= self.shutter_frames[1],
            "/shutter_frames".into(),
            "shutter closes before it opens",
        );
        for (i, t) in self.thin.iter().enumerate() {
            check((0.0..=1.0).contains(&t.remove_fraction), format!("/thin/{i}/remove_fraction"), "must be in [0, 1]");
        }
        for (name, e) in &self.effects {
            let at = |f: &str| format!("/effects/{name}/{f}");
            let range = |r: [f64; 2], min: f64| r[0] >= min && r[0] <= r[1] && r[1].is_finite();
            check(e.rig == "builtin/sparks@1", at("rig"), "unknown rig; available: builtin/sparks@1");
            check(e.contact_distance_m > 0.0, at("contact_distance_m"), "must be positive");
            check(range(e.radius_m, 1e-6), at("radius_m"), "needs 0.000001 <= min <= max meters");
            check(range(e.speed_scale, 0.0), at("speed_scale"), "needs 0 <= min <= max");
            check(range(e.eject_mps, 0.0), at("eject_mps"), "needs 0 <= min <= max");
            check(range(e.burst_mps, 0.0), at("burst_mps"), "needs 0 <= min <= max");
            check(
                range(e.start_k, 0.0) && range(e.peak_k, 300.0) && e.peak_k[1] <= 6000.0,
                at("peak_k"),
                "temperatures need min <= max, in kelvin, at most 6000",
            );
            for (v, f) in [
                (e.drag_scale, "drag_scale"),
                (e.swerve, "swerve"),
                (e.wobble_k, "wobble_k"),
                (e.patch_m[0], "patch_m"),
                (e.patch_m[1], "patch_m"),
            ] {
                check(v >= 0.0 && v.is_finite(), at(f), "must not be negative");
            }
            for (v, f) in [
                (e.density, "density"),
                (e.burn_m2_per_s, "burn_m2_per_s"),
                (e.radius_power, "radius_power"),
                (e.bunch_hz, "bunch_hz"),
            ] {
                check(v > 0.0 && v.is_finite(), at(f), "must be positive");
            }
            check((0.0..1.0).contains(&e.burn_spread), at("burn_spread"), "must be in [0, 1)");
            check((0.0..=1.0).contains(&e.restitution), at("restitution"), "must be in [0, 1]");
            check((0.0..=1.0).contains(&e.friction), at("friction"), "must be in [0, 1]");
            let keyed = [
                (&e.inherit, "inherit", 0.0, 10.0),
                (&e.cone_deg, "cone_deg", 0.0, 90.0),
                (&e.yaw_deg, "yaw_deg", -360.0, 360.0),
                (&e.lift_deg, "lift_deg", -90.0, 90.0),
                (&e.carbon, "carbon", 0.0, 5.0),
                (&e.carry_deg, "carry_deg", 0.0, 3600.0),
                (&e.bunch, "bunch", 0.0, 1.0),
                (&e.emission_ev, "emission_ev", -20.0, 20.0),
                (&e.cast_light_ev, "cast_light_ev", -20.0, 20.0),
            ];
            for (c, name, lo, hi) in keyed {
                check(
                    c.valid(lo, hi),
                    at(name),
                    &format!("must stay in [{lo}, {hi}], with keyframes in increasing frame order"),
                );
            }
            let mut last = i64::MIN;
            for (i, w) in e.birth_windows.iter().enumerate() {
                check(
                    w[0] <= w[1] && w[2] >= 0 && w[0] > last,
                    at(&format!("birth_windows/{i}")),
                    "windows must be ordered, disjoint and have a nonnegative count",
                );
                last = w[1];
            }
            for (i, t) in e.thin.iter().enumerate() {
                check(
                    (0.0..=1.0).contains(&t.remove_fraction),
                    at(&format!("thin/{i}/remove_fraction")),
                    "must be in [0, 1]",
                );
            }
        }
        out
    }
}
