//! `builtin/sparks@1`: find where a moving surface touches another, throw hot
//! fragments along the surface velocity there.
#[cfg(test)]
mod billows;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod breaks;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod crossing;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod field;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod gas;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod grains;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod heap;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod inside_out_tests;
mod pour;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod pushes;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod pushes_tests;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod sheet;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod skins;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod snow;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod soft;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod steps;
pub mod water;
use rayon::prelude::*;
use serde::Serialize;
use stoked_core::math::Same;
use stoked_core::{
    DQuat, DVec3, Diagnostic,
    expr::Expr,
    rng::{self, Stream},
    scene::{Object, Scene},
    shot::{Shot, Sparks, Thin},
    time::Clock,
};
use stoked_sim::{Birth, Drag, Heat, Track};

/// Names of the ready-made materials of a `grains` step.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub const GRAIN_MATERIALS: [&str; 7] = stoked_sim::grains::Matter::NAMES;
/// Where finished steps of one kind are kept: in `STOKED_CACHE`, or else in the user's own cache folder.
pub(crate) fn cache(kind: &str) -> Option<std::path::PathBuf> {
    Some(kept()?.join(kind))
}
/// The folder all of them share.
pub fn kept() -> Option<std::path::PathBuf> {
    place(cfg!(target_os = "macos"), |k| std::env::var_os(k))
}
fn place(mac: bool, env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    let env = |k: &str| env(k).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    env("STOKED_CACHE").or_else(|| {
        if mac {
            env("HOME").map(|h| h.join("Library/Caches/stoked"))
        } else {
            env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache"))).map(|h| h.join("stoked"))
        }
    })
}

#[cfg(test)]
#[test]
fn the_store_lies_where_the_system_wants_it() {
    // Told, not set: the real folder and the environment stay untouched.
    let at = |mac: bool, set: &[(&str, &str)]| {
        place(mac, |k| set.iter().find(|s| s.0 == k).map(|s| s.1.into())).map(|p| p.display().to_string())
    };
    let home = ("HOME", "/h");
    assert_eq!(at(false, &[home]).as_deref(), Some("/h/.cache/stoked"));
    assert_eq!(at(false, &[home, ("XDG_CACHE_HOME", "/x")]).as_deref(), Some("/x/stoked"));
    assert_eq!(at(true, &[home, ("XDG_CACHE_HOME", "/x")]).as_deref(), Some("/h/Library/Caches/stoked"));
    for mac in [false, true] {
        assert_eq!((at(mac, &[home, ("STOKED_CACHE", "/s")]).as_deref(), at(mac, &[])), (Some("/s"), None));
    }
}

const SCANS_PER_FRAME: usize = 8;
/// Names a per-particle program may read. All are the rig's own values.
pub const INPUTS: &[&str] = &[
    "u0",
    "u1",
    "u2",
    "u3",
    "frame",
    "contact_age_s",
    "surface_speed_mps",
    "speed_mps",
    "burn_s",
    "radius_m",
    "drag_scale",
    "yaw_deg",
    "lift_deg",
    "gain",
    "restitution",
    "carbon",
    "peak_k",
];
/// Names it may write. Each expression sees the rig's values, never another's result.
pub const OUTPUTS: &[&str] = &[
    "speed_mps",
    "burn_s",
    "radius_m",
    "drag_scale",
    "yaw_deg",
    "lift_deg",
    "gain",
    "restitution",
    "carbon",
    "peak_k",
];
/// `"let.k": "..."` names a shared value that every output expression can use as `k`.
const LET: &str = "let.";

/// What came of an emitter: for the metrics of a take.
#[derive(Clone, Debug, Serialize)]
pub struct BirthReport {
    pub requested: usize,
    pub born: usize,
    pub thinned: usize,
    /// Host frames `[first, last)` during which the surfaces touch, within the windows.
    pub contact_frames: Vec<[f64; 2]>,
    /// What each `thin` entry did.
    pub thins: Vec<ThinReport>,
    /// The stream over time, after thinning, in four-frame bins.
    pub timeline: Vec<Bin>,
}
/// What thinning took away.
#[derive(Clone, Debug, Serialize)]
pub struct ThinReport {
    pub born_from_frame: f64,
    pub eligible: usize,
    pub removed: usize,
}
/// Some frames in a row, and the sparks born in them.
#[derive(Clone, Debug, Serialize)]
pub struct Bin {
    pub frames: [i64; 2],
    pub births: usize,
    pub mean_speed_mps: f64,
    /// Mean angle from the bin's average direction.
    pub spread_deg: f64,
    pub mean_gain: f64,
    pub mean_life_s: f64,
}

/// The births of a take in stretches of a few frames.
pub fn timeline(births: &[Birth], clock: &Clock) -> Vec<Bin> {
    let mut bins = std::collections::BTreeMap::<i64, Vec<&Birth>>::new();
    for b in births {
        bins.entry((clock.frame(b.time) + 1e-9).floor() as i64 / 4 * 4).or_default().push(b);
    }
    bins.into_iter()
        .map(|(f, b)| {
            let n = b.len() as f64;
            let mean = |g: &dyn Fn(&Birth) -> f64| (b.iter().map(|x| g(x)).sum::<f64>() / n * 1000.0).round() / 1000.0;
            let axis = b.iter().map(|x| x.velocity.normalize_or_zero()).sum::<DVec3>().normalize_or_zero();
            Bin {
                frames: [f, f + 3],
                births: b.len(),
                mean_speed_mps: mean(&|x| x.velocity.length()),
                spread_deg: mean(&|x| x.velocity.normalize_or_zero().dot(axis).clamp(-1.0, 1.0).acos_().to_degrees()),
                mean_gain: mean(&|x| x.gain),
                mean_life_s: mean(&|x| x.life),
            }
        })
        .collect()
}

struct Touch {
    point: DVec3,
    normal: DVec3,
    velocity: DVec3,
}

fn touches(source: &Object, against: &Object, clock: &Clock, t: f64, reach: f64) -> Vec<Touch> {
    let (ps, pa) = (source.pose(clock, t), against.pose(clock, t));
    source
        .points
        .iter()
        .filter_map(|p| {
            let world = ps.point(*p);
            let h = against.bvh.closest(pa.local(world), reach)?;
            let velocity = source.velocity(clock, t, world) - against.velocity(clock, t, world);
            Some(Touch { point: pa.point(h.point), normal: pa.q * h.normal, velocity })
        })
        .collect()
}

/// All sparks an emitter gives off, with a report and warnings.
pub fn births(
    name: &str,
    e: &Sparks,
    shot: &Shot,
    scene: &Scene,
) -> Result<(Vec<Birth>, BirthReport, Vec<Diagnostic>), Diagnostic> {
    let at = |f: &str| format!("/effects/{name}/{f}");
    let clock = shot.clock();
    let source = scene.object(&e.source, &at("source"))?;
    let against = scene.object(&e.against, &at("against"))?;
    let (mut lets, mut names) = (vec![], INPUTS.to_vec());
    for (key, text) in &e.program {
        let Some(name) = key.strip_prefix(LET) else { continue };
        let path = at(&format!("program/{key}"));
        if INPUTS.contains(&name) || name.is_empty() {
            return Err(Diagnostic::error("BAD_NAME", path, "a let needs a new, nonempty name"));
        }
        lets.push(Expr::parse(text, INPUTS, &path)?);
        names.push(name);
    }
    let mut program = vec![];
    for (key, text) in e.program.iter().filter(|p| !p.0.starts_with(LET)) {
        let path = at(&format!("program/{key}"));
        let Some(k) = OUTPUTS.iter().position(|o| o == key) else {
            return Err(Diagnostic::error("UNKNOWN_ATTRIBUTE", path, format!("cannot write '{key}'"))
                .with(OUTPUTS.iter().copied()));
        };
        program.push((k, Expr::parse(text, &names, &path)?, path));
    }
    let stream = Stream::new(shot.seed, name);
    let bunches = Stream::new(shot.seed, &format!("{name}/bunches"));
    let (mut out, mut notes, mut spans) = (vec![], vec![], Vec::<[f64; 2]>::new());
    let (mut ordinal, mut requested) = (0u64, 0);
    let scan = 1.0 / SCANS_PER_FRAME as f64;
    for (wi, &[first, last, count]) in e.birth_windows.iter().enumerate() {
        requested += count as usize;
        // Window [first, last] covers host time [first, last + 1).
        let cells: Vec<f64> = (0..(last + 1 - first) as usize * SCANS_PER_FRAME)
            .map(|i| first as f64 + i as f64 * scan)
            .filter(|f| {
                !touches(source, against, &clock, clock.seconds(f + 0.5 * scan), e.contact_distance_m).is_empty()
            })
            .collect();
        for &c in &cells {
            match spans.last_mut() {
                Some(s) if (s[1] - c).abs() < 1e-9 => s[1] = c + scan,
                _ => spans.push([c, c + scan]),
            }
        }
        if cells.is_empty() {
            if count > 0 {
                notes.push(
                    Diagnostic::warning(
                        "NO_CONTACT",
                        at(&format!("birth_windows/{wi}")),
                        format!(
                            "'{}' never comes within {} m of '{}' in frames {first}-{last}; {count} births dropped",
                            e.source, e.contact_distance_m, e.against
                        ),
                    )
                    .with([
                        "move the window",
                        "raise contact_distance_m",
                        "retime the source with offset_frames",
                    ]),
                );
            }
            ordinal += count as u64;
            continue;
        }
        let from = ordinal;
        ordinal += count as u64;
        let made: Vec<Result<Birth, Diagnostic>> = (0..count as u64)
            .into_par_iter()
            .map(|i| {
                let id = stream.id(from + i);
                let u = |a: &str| rng::uniform(id, a);
                let mut place = (i as f64 + u("time")) / count as f64 * cells.len() as f64;
                // A bunch is itself a birth of sorts, with draws of its own that all its sparks share. The biggest of a
                // few picks wins, so sizes differ widely.
                let bunch = (u("bunched") < e.bunch.at(first as f64 + place * scan)).then(|| {
                    let many = (cells.len() as f64 * scan * (clock.seconds(1.0) - clock.seconds(0.0)) * e.bunch_hz)
                        .ceil()
                        .max(1.0);
                    let pick = |k: &str| bunches.id(((wi as u64) << 40) + (u(k) * many) as u64);
                    let b = ["bunch0", "bunch1", "bunch2"]
                        .map(pick)
                        .into_iter()
                        .max_by(|a, b| rng::uniform(*a, "size").total_cmp(&rng::uniform(*b, "size")))
                        .unwrap();
                    // It crumbles away over a fifth of the time to the next.
                    place =
                        (rng::uniform(b, "time") + -(1.0 - u("time")).ln_() * 0.2 / many).fract() * cells.len() as f64;
                    b
                });
                // Shared by the bunch, and close to it.
                let near = |a: &'static str, own: f64| match bunch {
                    Some(b) => {
                        let x = (rng::uniform(b, a) + own * (u(a) - 0.5)).abs();
                        x.min(2.0 - x)
                    }
                    None => u(a),
                };
                let cell = (place as usize).min(cells.len() - 1);
                let frame = cells[cell] + (place - cell as f64).clamp(0.0, 1.0 - 1e-9) * scan;
                let mut time = clock.seconds(frame);
                let mut patch = touches(source, against, &clock, time, e.contact_distance_m);
                if patch.is_empty() {
                    time = clock.seconds(cells[cell] + 0.5 * scan);
                    patch = touches(source, against, &clock, time, e.contact_distance_m);
                }
                let hit = &patch[((u("patch") * patch.len() as f64) as usize).min(patch.len() - 1)];
                let surface_speed = hit.velocity.length();
                let lerp = |r: [f64; 2], t: f64| r[0] + (r[1] - r[0]) * t;
                // Many small fragments, few large ones.
                let radius = lerp(e.radius_m, u("size").powf_(e.radius_power));
                let speed = surface_speed * e.inherit.at(frame) * lerp(e.speed_scale, u("speed"));
                let peak = lerp(e.peak_k, u("peak"));
                let burn = |r: f64| r * r / e.burn_m2_per_s * (1.0 + e.burn_spread * (2.0 * u("burn") - 1.0));
                let onset = spans.iter().rev().find(|s| s[0] <= frame).map_or(frame, |s| s[0]);
                let mut a = [
                    speed,
                    burn(radius),
                    radius,
                    e.drag_scale,
                    e.yaw_deg.at(frame),
                    e.lift_deg.at(frame),
                    1.0,
                    e.restitution,
                    e.carbon.at(frame),
                    peak,
                ];
                let mut inputs = vec![
                    u("u0"),
                    u("u1"),
                    u("u2"),
                    u("u3"),
                    frame,
                    clock.seconds(frame) - clock.seconds(onset),
                    surface_speed,
                ];
                inputs.extend(a);
                for l in &lets {
                    let v = l.eval(&inputs[..INPUTS.len()]);
                    inputs.push(v);
                }
                for (k, expr, path) in &program {
                    let v = expr.eval(&inputs);
                    let ok = v.is_finite()
                        && match OUTPUTS[*k] {
                            "burn_s" => v > 0.0 && v < 1e4,
                            "radius_m" => v > 0.0,
                            "restitution" => (0.0..=1.0).contains(&v),
                            "peak_k" => (300.0..=6000.0).contains(&v),
                            "yaw_deg" | "lift_deg" => true,
                            _ => v >= 0.0,
                        };
                    if !ok {
                        return Err(Diagnostic::error(
                            "BAD_PROGRAM_VALUE",
                            path,
                            format!("produced {v} for birth ordinal {}", from + i),
                        ));
                    }
                    a[*k] = v;
                }
                let [speed, mut burnt, radius, thick, yaw, lift, gain, restitution, carbon, peak] = a;
                // A program that changes the size changes how long it burns, unless it sets that too.
                if !program.iter().any(|p| OUTPUTS[p.0] == "burn_s") {
                    burnt = burn(radius);
                }
                let (mut n, mut at, mut moving) = (hit.normal, hit.point, hit.velocity);
                // Chips lodge in a spinning wheel, ride along and let go further round.
                let ride = -(1.0 - near("carry", 0.25).min(0.999)).ln_() * e.carry_deg.at(frame).to_radians();
                if ride > 0.0
                    && let Some(spin) = source.spin
                {
                    let pose = source.pose(&clock, time);
                    let q =
                        DQuat::from_axis_angle(pose.q * spin.axis_local.normalize(), ride * spin.rev_per_s.signum());
                    (n, at, moving) = (q * n, pose.p + q * (at - pose.p), q * moving);
                }
                let flat = (moving - n * moving.dot(n)).try_normalize().unwrap_or_else(|| n.any_orthonormal_vector());
                let axis = DQuat::from_axis_angle(n, yaw.to_radians())
                    * (DQuat::from_axis_angle(flat.cross(n), lift.to_radians()) * flat);
                // Dense in the middle and thin at the edges: a bell curve with six in seven inside the cone, none
                // beyond twice its angle.
                let bell = |cone: f64, u: f64| cone.to_radians() * (-0.5 * (1.0 - u).ln_()).sqrt().min(2.0);
                // A bunch leaves in a narrower cone of its own, somewhere in the whole one.
                let tilt = bell(e.cone_deg.at(frame) * if bunch.is_some() { 0.5 } else { 1.0 }, u("cone"));
                let axis = match bunch {
                    Some(b) => {
                        let (tilt, turn) = (
                            bell(e.cone_deg.at(frame) * 0.866, rng::uniform(b, "cone")),
                            rng::uniform(b, "around") * std::f64::consts::TAU,
                        );
                        axis * tilt.cos_()
                            + DQuat::from_axis_angle(axis, turn) * axis.any_orthonormal_vector() * tilt.sin_()
                    }
                    None => axis,
                };
                if e.patch_m != [0.0; 2] {
                    at += flat * (e.patch_m[0] * (near("along", 0.2) - 0.5))
                        + n.cross(flat) * (e.patch_m[1] * (near("across", 0.2) - 0.5));
                }
                let fan = |axis: DVec3| {
                    let around = DQuat::from_axis_angle(axis, u("around") * std::f64::consts::TAU)
                        * axis.any_orthonormal_vector();
                    let dir = axis * tilt.cos_() + around * tilt.sin_();
                    // Fragments cannot start into the surface that shed them.
                    if dir.dot(n) < 0.0 { dir - n * (2.0 * dir.dot(n)) } else { dir }
                };
                let eject = lerp(e.eject_mps, u("eject"))
                    * (radius / (0.5 * (e.radius_m[0] + e.radius_m[1]))).powf_(e.eject_power);
                let velocity = fan(axis) * speed + if eject > 0.0 { fan(n) * eject } else { DVec3::ZERO };
                let mut drag = Drag::ball(radius, e.density);
                (drag.slow, drag.fast) = (drag.slow * thick, drag.fast * thick);
                // Most grains are nearly round; a few swerve hard.
                let uneven = (-2.0 * (1.0 - u("uneven")).ln_()).sqrt() * (u("uneven_b") * std::f64::consts::TAU).cos_();
                if let Some(d) = velocity.try_normalize()
                    && e.swerve > 0.0
                {
                    drag.curl = DQuat::from_axis_angle(d, u("curl") * std::f64::consts::TAU)
                        * d.any_orthonormal_vector()
                        * (e.swerve * uneven * uneven.abs().min(2.0));
                }
                let warm = warms_in(radius, e.density, velocity.length());
                // Bare iron burns fastest, so it heats up quicker than it can cool once its skin of oxide is thick.
                let heat = Heat {
                    start: lerp(e.start_k, u("start")),
                    peak,
                    rise: 0.4 * warm,
                    burn: burnt,
                    cool: warm,
                    wobble: e.wobble_k,
                };
                let mut b = Birth {
                    id,
                    time,
                    position: at + n * 1e-4,
                    velocity,
                    life: 0.0,
                    radius,
                    drag,
                    restitution,
                    friction: e.friction,
                    heat,
                    gain: gain * e.emission_ev.at(frame).exp2_(),
                    tint: DVec3::from_array(e.tint),
                    carbon,
                    cast: e.cast_light_ev.at(frame).exp2_(),
                };
                b.life = lasts(&b);
                Ok(b)
            })
            .collect();
        for b in made {
            out.push(b?);
        }
    }
    let born = out.len();
    let thins = e.thin.iter().map(|t| thin_all(std::slice::from_mut(&mut out), &clock, t)).collect();
    let report = BirthReport {
        requested,
        born,
        thinned: born - out.len(),
        contact_frames: spans,
        thins,
        timeline: timeline(&out, &clock),
    };
    Ok((out, report, notes))
}

/// Seconds in which hot gas flowing past warms or cools a drop of metal or char most of the way.
fn warms_in(radius: f64, density: f64, speed: f64) -> f64 {
    let d = 2.0 * radius;
    // It slows down soon, so half the speed stands for the flight.
    let nusselt = 2.0 + 0.55 * (0.5 * speed * d * 1.2 / 1.8e-5).sqrt();
    density * 800.0 * d * d / (6.0 * nusselt * 0.08)
}

/// 0 to 1: how much gas a drop makes. It takes carbon, and the smallest burn away before gas can gather in them.
fn enough(b: &Birth) -> f64 {
    ((b.radius - 7e-6) / 10e-6).clamp(0.0, 1.0) * (1.0 - (-b.carbon / 0.25).exp_())
}

/// Gas from burning carbon tears a drop apart once oxygen has reached its middle.
fn bursts(b: &Birth) -> bool {
    rng::uniform(b.id, "burst") < enough(b)
}

/// A drop that bursts ends there, at its brightest; others go on until too cold to see.
fn lasts(b: &Birth) -> f64 {
    const DARK: f64 = 1000.0;
    if bursts(b) {
        return b.heat.burn;
    }
    b.heat.burn + b.heat.cool * ((b.heat.at(b.heat.burn) - 300.0) / (DARK - 300.0)).max(1.0).ln_()
}

/// Pieces thrown out where drops burst, with the ID of the drop each came from. Call it again on the solved pieces for
/// second bursts. Pieces derive their IDs from the parent, so removing a parent removes exactly its own.
/// Sizes, speeds and times after Kimura and Inoue (2022) and US Bureau of Standards spark tests (1933).
pub fn forks(parents: &[Track], speeds: [f64; 2], end: f64) -> Vec<(u64, Birth)> {
    parents
        .par_iter()
        .flat_map_iter(|t| {
            let (b, id) = (&t.birth, t.birth.id);
            // When and how many: puffs of gas on the way, any time once it is molten, that throw a few rays and leave
            // the drop flying on; then the burst that ends it.
            let mut when = vec![];
            for k in 0..(rng::uniform(id, "puffs") + 3.0 * enough(b)) as u64 {
                let u = |a: &str| rng::uniform(Stream::new(id, "puff").id(k), a);
                let molten = b.heat.rise.min(0.5 * b.heat.burn);
                when.push((molten + (0.95 * b.heat.burn - molten) * u("when"), 1 + (u("count") * 4.0) as u64));
            }
            if bursts(b) {
                let most = 4.0 + 16.0 * (b.carbon / 0.6).min(1.0);
                when.push((b.heat.burn, 3 + (rng::uniform(id, "pieces") * most) as u64));
            }
            let mut out = vec![];
            for (j, (age, n)) in when.into_iter().enumerate() {
                let time = b.time + age - 1e-9;
                if time >= end || t.resting || t.unresolved {
                    continue;
                }
                let Some(s) = t.at(time) else { continue };
                for k in 0..n {
                    let child = Stream::new(id, "fork").id(j as u64 * 1000 + k);
                    let u = |a: &str| rng::uniform(child, a);
                    let (z, turn) = (2.0 * u("z") - 1.0, u("around") * std::f64::consts::TAU);
                    let dir = DVec3::new((1.0 - z * z).sqrt() * turn.cos_(), (1.0 - z * z).sqrt() * turn.sin_(), z);
                    // Big drops throw more pieces, not bigger ones.
                    // Most are tiny and gone at once, a few go on three times as far: rays of one length look like an
                    // arrow.
                    let share = (0.05 + 0.17 * u("radius").powi_(2)) * (18e-6 / b.radius).min(1.0);
                    let warm = share.powf_(1.6);
                    // Fresh metal meets the air: it cools for a moment, then burns hotter than the drop did.
                    let heat = Heat {
                        start: 1750.0,
                        peak: b.heat.peak + 250.0 + 350.0 * u("peak"),
                        rise: b.heat.rise * warm,
                        burn: b.heat.burn * share * share * (0.5 + 0.9 * u("burn")),
                        cool: b.heat.cool * warm,
                        wobble: b.heat.wobble,
                    };
                    let mut piece = Birth {
                        id: child,
                        time,
                        position: s.position,
                        velocity: s.velocity + dir * (speeds[0] + (speeds[1] - speeds[0]) * u("speed").powf_(1.5)),
                        radius: b.radius * share,
                        drag: Drag {
                            slow: b.drag.slow / (share * share),
                            fast: b.drag.fast / share,
                            curl: dir.any_orthonormal_vector() * (0.5 * (u("curl") - 0.5)),
                        },
                        heat,
                        carbon: 0.7 * b.carbon,
                        ..b.clone()
                    };
                    piece.life = lasts(&piece);
                    out.push((id, piece));
                }
            }
            out
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Late {
    effect: usize,
    id: u64,
}

/// Thin across every effect at once, with a single floor over the total.
pub fn thin_all(births: &mut [Vec<Birth>], clock: &Clock, t: &Thin) -> ThinReport {
    let from = clock.seconds(t.born_from_frame) - 1e-9;
    let mut late: Vec<Late> = births
        .iter()
        .enumerate()
        .flat_map(|(effect, b)| b.iter().filter(|b| b.time >= from).map(move |b| Late { effect, id: b.id }))
        .collect();
    let eligible = late.len();
    late.sort_by_key(|l| (rng::bits(l.id, "thin"), l.id));
    late.truncate((eligible as f64 * t.remove_fraction + 1e-9).floor() as usize);
    for (i, b) in births.iter_mut().enumerate() {
        let gone: std::collections::HashSet<u64> = late.iter().filter(|l| l.effect == i).map(|l| l.id).collect();
        b.retain(|b| !gone.contains(&b.id));
    }
    ThinReport { born_from_frame: t.born_from_frame, eligible, removed: late.len() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::scene::Scene;

    fn shot(extra: &str) -> (Shot, Scene) {
        let text = include_str!("../../shots/grinder/shot.json");
        let mut doc: serde_json::Value = serde_json::from_str(text).unwrap();
        let edits: serde_json::Value = serde_json::from_str(extra).unwrap();
        for (k, v) in edits.as_object().unwrap() {
            doc["effects"]["sparks"][k] = v.clone();
        }
        (Shot::parse(&doc.to_string()).unwrap(), Scene::parse(include_str!("../../shots/grinder/scene.json")).unwrap())
    }
    fn born(extra: &str) -> Vec<Birth> {
        let (shot, scene) = shot(extra);
        births("sparks", &shot.effects["sparks"], &shot, &scene).unwrap().0
    }
    fn flown(b: Vec<Birth>) -> Vec<Track> {
        let clock = stoked_core::time::Clock { fps: stoked_core::time::Fps(24, 1), start: 1001 };
        stoked_sim::World {
            clock,
            colliders: vec![],
            wind: DVec3::ZERO,
            gravity: stoked_sim::GRAVITY,
            end: 1e9,
            max_dt: 1.0 / 240.0,
        }
        .solve(&b)
    }

    /// Real grinding sparks are 10 to 120 micrometers across, 30 on average, and burn 10 ms at 20 and 60 ms at 50
    /// (Kimura and Inoue 2022).
    #[test]
    fn sizes_and_burning_times_are_real() {
        let b = born("{}");
        let mean = 2.0 * b.iter().map(|b| b.radius).sum::<f64>() / b.len() as f64;
        assert!((25e-6..45e-6).contains(&mean), "{mean}");
        for b in &b {
            let expect = b.radius * b.radius / 1e-8;
            assert!((b.heat.burn / expect - 1.0).abs() < 0.41 && b.heat.start < 1400.0 && b.heat.rise < 0.05, "{b:?}");
        }
    }
    /// Pure iron never bursts; mild steel in single sprigs; tool steel almost always, and in tufts.
    #[test]
    fn carbon_decides_the_bursts() {
        let count = |carbon: f64| {
            let t = flown(born(&format!(r#"{{"carbon": {carbon}, "radius_m": [2e-5, 4e-5]}}"#)));
            let f = forks(&t, [1.0, 12.0], 1e9);
            let parents: std::collections::HashSet<u64> = f.iter().map(|x| x.0).collect();
            (parents.len() as f64 / t.len() as f64, f.len() as f64 / parents.len().max(1) as f64, f, t)
        };
        let (none, mild, tool) = (count(0.0), count(0.1), count(1.0));
        assert_eq!(none.2.len(), 0);
        // One sprig or so a drop at 0.1 percent.
        assert!(mild.0 > 0.5 && (1.0..6.0).contains(&mild.1), "{} {}", mild.0, mild.1);
        assert!(tool.0 > 0.95 && tool.1 > 12.0, "{} {}", tool.0, tool.1);
        // Some pieces leave on the way and some at the end, and all are hair-thin and short-lived.
        let parents: std::collections::HashMap<u64, &Track> = mild.3.iter().map(|t| (t.birth.id, t)).collect();
        for (id, b) in &mild.2 {
            let p = parents[id];
            assert!(
                b.time <= p.death() && b.radius < 0.23 * p.birth.radius && b.radius < 4e-6 && b.life < 3.6e-3,
                "{b:?}"
            );
        }
        let way = |f: &[(u64, Birth)], p: &std::collections::HashMap<u64, &Track>| {
            f.iter().filter(|(id, b)| b.time < 0.96 * p[id].birth.time + 0.04 * p[id].death()).count()
        };
        assert!(way(&mild.2, &parents) > 0);
    }
    /// A puff on the way throws its rays and the drop flies on for a good while, as film shows.
    #[test]
    fn puffs_leave_the_drop_flying() {
        let t = flown(born(r#"{"carbon": 0.35, "radius_m": [2e-5, 3e-5]}"#));
        let parents: std::collections::HashMap<u64, &Track> = t.iter().map(|t| (t.birth.id, t)).collect();
        let mut puffs = std::collections::HashMap::<(u64, u64), usize>::new();
        for (id, b) in forks(&t, [6.0, 35.0], 1e9) {
            let p = &parents[&id].birth;
            if b.time > p.time + p.heat.burn - 1e-6 {
                continue;
            }
            assert!(
                b.time >= p.time + 0.9 * p.heat.rise.min(0.5 * p.heat.burn) && b.time <= p.time + 0.951 * p.heat.burn
            );
            *puffs.entry((id, b.time.to_bits())).or_default() += 1;
        }
        // About two a drop, of one to four rays.
        let each = puffs.len() as f64 / t.len() as f64;
        assert!((1.7..2.8).contains(&each) && puffs.values().all(|n| (1..=4).contains(n)), "{each}");
    }
    /// A contact with a size starts sparks all over it and leaves their directions alone.
    #[test]
    fn a_contact_has_a_size() {
        let (point, wide) = (born("{}"), born(r#"{"patch_m": [0.02, 0.01]}"#));
        assert_eq!(point.len(), wide.len());
        let moved: Vec<f64> = point
            .iter()
            .zip(&wide)
            .map(|(a, b)| {
                assert!((a.velocity - b.velocity).length() < 1e-9);
                (a.position - b.position).length()
            })
            .collect();
        let far = moved.iter().fold(0.0f64, |a, b| a.max(*b));
        assert!(
            (0.009..0.0112).contains(&far) && moved.iter().filter(|x| **x > 0.003).count() > moved.len() / 2,
            "{far}"
        );
    }
    /// Bunches change how sparks are spread in time, not how many there are.
    #[test]
    fn sparks_leave_in_bunches() {
        let uneven = |extra: &str| {
            let b = born(extra);
            let mut times: Vec<f64> = b.iter().map(|b| b.time).collect();
            times.sort_by(f64::total_cmp);
            let (first, bin) = (times[0], (times[times.len() - 1] - times[0]) / 40.0);
            let mut counts = [0f64; 41];
            for t in &times {
                counts[((t - first) / bin) as usize] += 1.0;
            }
            let mean = b.len() as f64 / 40.0;
            (b.len(), (counts[..40].iter().map(|c| (c - mean).powi_(2)).sum::<f64>() / 40.0).sqrt() / mean)
        };
        let (even, bunched) = (uneven("{}"), uneven(r#"{"bunch": 0.9, "bunch_hz": 60}"#));
        assert_eq!(even.0, bunched.0);
        assert!(bunched.1 > 2.0 * even.1, "{even:?} {bunched:?}");
    }
    /// Every kind is data that stands on its own, and spatter follows the measured speeds: 13 m/s at 0.1 mm, 4.4 at
    /// 0.3, 1.3 at 1 mm.
    #[test]
    fn kinds_are_data() {
        for kind in ["grinding", "stainless", "cast_iron", "tool_steel", "spatter", "ember"] {
            assert!(!born(&format!(r#"{{"kind": "{kind}", "inherit": 0.1}}"#)).is_empty(), "{kind}");
        }
        let b = born(r#"{"kind": "spatter", "inherit": 0}"#);
        // The fastest of each size.
        let top = |d: f64| {
            b.iter()
                .filter(|b| (0.85 * d..1.15 * d).contains(&(2.0 * b.radius)))
                .map(|b| b.velocity.length())
                .fold(0.0, f64::max)
        };
        for (d, v) in [(0.13e-3, 10.0), (0.3e-3, 4.4), (0.9e-3, 1.45)] {
            assert!((0.7..1.4).contains(&(top(d) / v)), "{d}: {} m/s, measured {v}", top(d));
        }
    }
}
