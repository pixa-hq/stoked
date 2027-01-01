//! Particle solver. Each particle is independent, so a trajectory depends only on
//! its own birth and the animated set: removing one never moves another.
// On NVIDIA cards one crate offers the parts of Metal that are used here, under the same names.
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2;
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2_foundation;
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2_metal;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod detail;
pub mod gas;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod gas_gpu;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod heap;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod layers;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod mesher;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod program;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod rigid;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod shape;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod sheet;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod snow;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod soft;
pub mod soft_mesh;
pub mod solid;
mod stir;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod strain;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod water;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod water_loose;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod water_program;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod water_surface;
pub use stir::Rest;
mod told;
pub use told::News;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod grains;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod grains_program;
use rayon::prelude::*;
use stoked_core::math::Same;
use stoked_core::{DVec3, scene::Object, time::Clock};

pub const GRAVITY: DVec3 = DVec3::new(0.0, 0.0, -9.81);
/// Gap kept between a particle and a surface after a contact.
const SKIN: f64 = 1e-5;
const MAX_CONTACTS_PER_STEP: usize = 8;

#[derive(Clone, Debug)]
pub struct Birth {
    pub id: u64,
    pub time: f64,
    pub position: DVec3,
    pub velocity: DVec3,
    pub life: f64,
    pub radius: f64,
    pub drag: Drag,
    pub restitution: f64,
    pub friction: f64,
    pub heat: Heat,
    /// Multiplies emitted light.
    pub gain: f64,
    pub tint: DVec3,
    /// Percent of carbon in the metal: what makes it burst.
    pub carbon: f64,
    /// Multiplies only the light thrown on the set.
    pub cast: f64,
}

/// Slowing by the air: `slow` per second, as for a drop in honey, plus `fast` per meter, as for a thrown ball.
/// `curl`: what an uneven, spinning grain adds. Its path turns about this axis by its length, in radians, each time the
/// grain slows by a factor of e.
#[derive(Clone, Copy, Debug, Default)]
pub struct Drag {
    pub slow: f64,
    pub fast: f64,
    pub curl: DVec3,
}

/// Air at room temperature: density, kg/m3, and viscosity, Pa s.
const AIR: (f64, f64) = (1.2, 1.8e-5);
impl Drag {
    pub const NONE: Drag = Drag { slow: 0.0, fast: 0.0, curl: DVec3::ZERO };
    /// A ball in still air with a drag coefficient of 24 / Re + 1, as measured on grinding sparks (Kimura and Inoue
    /// 2022).
    pub fn ball(radius: f64, density: f64) -> Drag {
        Drag {
            slow: 4.5 * AIR.1 / (density * radius * radius),
            fast: 0.375 * AIR.0 / (density * radius),
            curl: DVec3::ZERO,
        }
    }
    /// Per second, at this speed through the air.
    pub fn rate(&self, speed: f64) -> f64 {
        self.slow + self.fast * speed
    }
}

/// Temperature over a grain's life, kelvin and seconds. It is born at `start`, burns toward `peak` within about `rise`,
/// and once the metal is used up, at `burn`, it cools within about `cool`. `wobble`: how far its heat strays, some
/// hundred times a second.
#[derive(Clone, Copy, Debug)]
pub struct Heat {
    pub start: f64,
    pub peak: f64,
    pub rise: f64,
    pub burn: f64,
    pub cool: f64,
    pub wobble: f64,
}
impl Heat {
    pub fn at(&self, age: f64) -> f64 {
        let hot = |t: f64| self.peak + (self.start - self.peak) * (-t / self.rise).exp_();
        if age < self.burn {
            hot(age)
        } else {
            300.0 + (hot(self.burn) - 300.0) * (-(age - self.burn) / self.cool).exp_()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub time: f64,
    pub position: DVec3,
    pub velocity: DVec3,
}

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub particle: u64,
    pub bounce: u32,
    pub time: f64,
    pub position: DVec3,
    pub normal: DVec3,
    /// Incoming relative normal speed.
    pub normal_speed: f64,
    pub object: usize,
}

#[derive(Clone, Debug)]
pub struct Track {
    pub birth: Birth,
    pub path: Vec<Sample>,
    pub contacts: Vec<Contact>,
    pub resting: bool,
    pub unresolved: bool,
}

impl Track {
    pub fn death(&self) -> f64 {
        self.birth.time + self.birth.life
    }
    /// Position and velocity while alive.
    pub fn at(&self, t: f64) -> Option<Sample> {
        if t < self.birth.time || t >= self.death() {
            return None;
        }
        let i = self.path.partition_point(|s| s.time <= t);
        let a = self.path[i - 1];
        let Some(b) = self.path.get(i) else { return Some(Sample { time: t, ..a }) };
        let k = (t - a.time) / (b.time - a.time);
        Some(Sample { time: t, position: a.position.lerp(b.position, k), velocity: a.velocity.lerp(b.velocity, k) })
    }
}

pub struct World<'a> {
    pub clock: Clock,
    pub colliders: Vec<&'a Object>,
    pub wind: DVec3,
    pub gravity: DVec3,
    pub end: f64,
    pub max_dt: f64,
}

/// Motion under gravity and drag in a constant wind. Exact without gravity, and for steady drag with it; otherwise good
/// while `rate * t` is small.
pub fn advance(x: DVec3, v: DVec3, g: DVec3, wind: DVec3, drag: &Drag, t: f64) -> (DVec3, DVec3) {
    let rel = v - wind;
    let speed = rel.length();
    // Share of the speed that is left, and the way made on it.
    let (left, way) = if drag.slow * t < 1e-9 {
        let q = drag.fast * speed * t;
        (1.0 / (1.0 + q), if q < 1e-6 { t * (1.0 - 0.5 * q) } else { q.ln_1p_() / (drag.fast * speed) })
    } else {
        let (e, lost) = ((-drag.slow * t).exp_(), -(-drag.slow * t).exp_m1_());
        let q = drag.fast * speed / drag.slow;
        (
            e / (1.0 + q * lost),
            if q * lost < 1e-6 { lost / drag.slow } else { (q * lost).ln_1p_() / (drag.fast * speed) },
        )
    };
    // What gravity adds, slowed at the mean rate of the step.
    let k = if t > 0.0 { -left.ln_() / t } else { 0.0 };
    let (fall, sink) = if k * t < 1e-6 { (t, 0.5 * t * t) } else { ((1.0 - left) / k, (t - (1.0 - left) / k) / k) };
    let (mut along, mut out) = (rel, rel);
    if drag.curl != DVec3::ZERO {
        let turn = -left.ln_();
        along = stoked_core::DQuat::from_scaled_axis(drag.curl * (0.5 * turn)) * rel;
        out = stoked_core::DQuat::from_scaled_axis(drag.curl * turn) * rel;
    }
    (x + wind * t + along * way + g * sink, wind + out * left + g * fall)
}

struct Strike {
    fraction: f64,
    object: usize,
    point: DVec3,
    normal: DVec3,
}

impl World<'_> {
    pub fn solve(&self, births: &[Birth]) -> Vec<Track> {
        births.par_iter().map(|b| self.track(b)).collect()
    }

    /// Sweep in each collider's own moving frame.
    fn sweep(&self, a: DVec3, b: DVec3, t0: f64, t1: f64) -> Option<Strike> {
        let mut best: Option<Strike> = None;
        for (i, o) in self.colliders.iter().enumerate() {
            let (p0, p1) = (o.pose(&self.clock, t0), o.pose(&self.clock, t1));
            let (la, lb) = (p0.local(a), p1.local(b));
            if let Some(h) = o.bvh.segment(la, lb)
                && best.as_ref().is_none_or(|s| h.t < s.fraction)
            {
                let pose = o.pose(&self.clock, t0 + (t1 - t0) * h.t);
                let n = if h.normal.dot(lb - la) > 0.0 { -h.normal } else { h.normal };
                best = Some(Strike { fraction: h.t, object: i, point: pose.point(h.point), normal: pose.q * n });
            }
        }
        best
    }

    fn track(&self, birth: &Birth) -> Track {
        let mut out = Track { birth: birth.clone(), path: vec![], contacts: vec![], resting: false, unresolved: false };
        let end = out.death().min(self.end);
        let (mut t, mut x, mut v) = (birth.time, birth.position, birth.velocity);
        out.path.push(Sample { time: t, position: x, velocity: v });
        let h = self.clock.frame_seconds();
        let mut in_step = 0;
        let mut sliding = false;
        while t < end - 1e-12 {
            // Never step across a host frame: poses change velocity there.
            let next_frame = ((t / h + 1e-9).floor() + 1.0) * h;
            // Short steps while the air slows it hard, so that the path is a curve and not a few sticks.
            let brisk = 0.2 / birth.drag.rate((v - self.wind).length()).max(1e-9);
            let t1 = (t + self.max_dt.min(brisk)).min(next_frame).min(end);
            let (nx, nv) = advance(x, v, self.gravity, self.wind, &birth.drag, t1 - t);
            let Some(s) = self.sweep(x, nx, t, t1) else {
                (t, x, v) = (t1, nx, nv);
                in_step = 0;
                sliding = false;
                out.path.push(Sample { time: t, position: x, velocity: v });
                continue;
            };
            let hit = t + (t1 - t) * s.fraction;
            let (_, vh) = advance(x, v, self.gravity, self.wind, &birth.drag, hit - t);
            let wall = self.colliders[s.object].velocity(&self.clock, hit, s.point);
            let rel = vh - wall;
            let vn = rel.dot(s.normal).min(0.0);
            let tangent = rel - s.normal * rel.dot(s.normal);
            // Coulomb impulse, capped so friction never reverses sliding.
            let slide = tangent.length();
            let keep = if slide > 0.0 {
                (1.0 - birth.friction * (1.0 + birth.restitution) * -vn / slide).max(0.0)
            } else {
                0.0
            };
            // Below this speed a bounce is shorter than a step.
            let settle = -vn < 2.0 * self.gravity.length() * self.max_dt;
            let e = if settle { 0.0 } else { birth.restitution };
            // A settled particle grazes the surface every step; report only the first.
            if !(settle && sliding) {
                out.contacts.push(Contact {
                    particle: birth.id,
                    bounce: out.contacts.len() as u32,
                    time: hit,
                    position: s.point,
                    normal: s.normal,
                    normal_speed: -vn,
                    object: s.object,
                });
            }
            sliding = settle;
            out.path.push(Sample { time: hit, position: s.point, velocity: vh });
            v = wall + tangent * keep - s.normal * (vn * e);
            x = s.point + s.normal * SKIN;
            t = hit;
            out.path.push(Sample { time: t, position: x, velocity: v });
            if settle {
                if s.normal.z > 0.7 && (v - wall).length() < 0.05 && wall.length() < 1e-9 {
                    out.resting = true;
                    v = DVec3::ZERO;
                    out.path.push(Sample { time: end.max(t), position: x, velocity: v });
                    break;
                }
                // Carry the particle along the surface for the rest of the step.
                let to = x + v * (t1 - t);
                if t1 > t && self.sweep(x, to, t, t1).is_none() {
                    (t, x) = (t1, to);
                    in_step = 0;
                    out.path.push(Sample { time: t, position: x, velocity: v });
                    continue;
                }
            }
            in_step += 1;
            if in_step > MAX_CONTACTS_PER_STEP {
                out.unresolved = true;
                break;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::{
        DQuat,
        scene::{Bvh, Pose},
        time::Fps,
    };
    const CLOCK: Clock = Clock { fps: Fps(24, 1), start: 1001 };
    const HEAT: Heat = Heat { start: 1100.0, peak: 2200.0, rise: 0.003, burn: 0.06, cool: 0.003, wobble: 0.0 };

    /// A 40 m square whose height follows `z(frame)`.
    fn plane(z: impl Fn(f64) -> f64, frames: usize) -> Object {
        let points = vec![
            DVec3::new(-20., -20., 0.),
            DVec3::new(20., -20., 0.),
            DVec3::new(20., 20., 0.),
            DVec3::new(-20., 20., 0.),
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        Object {
            path: "/p".into(),
            material: "m".into(),
            ghost: false,
            colors: vec![],
            bvh: Bvh::build(&points, &triangles),
            points,
            triangles,
            poses: (0..frames).map(|f| Pose { p: DVec3::Z * z(f as f64), q: DQuat::IDENTITY }).collect(),
            spin: None,
            offset_frames: 0.0,
            shapes: vec![],
        }
    }
    fn birth(x: DVec3, v: DVec3, drag: f64) -> Birth {
        Birth {
            id: 1,
            time: 0.0,
            position: x,
            velocity: v,
            life: 10.0,
            radius: 1e-3,
            drag: Drag { slow: drag, ..Drag::NONE },
            restitution: 0.5,
            friction: 0.0,
            gain: 1.0,
            tint: DVec3::ONE,
            carbon: 0.0,
            cast: 1.0,
            heat: HEAT,
        }
    }
    fn world(colliders: Vec<&Object>, end: f64) -> World<'_> {
        World { clock: CLOCK, colliders, wind: DVec3::ZERO, gravity: GRAVITY, end, max_dt: 1.0 / 240.0 }
    }

    #[test]
    fn vacuum_is_analytic() {
        let v = DVec3::new(3.0, -2.0, 5.0);
        let p = world(vec![], 1.0).solve(&[birth(DVec3::ZERO, v, 0.0)])[0].path.last().unwrap().position;
        assert!(p.distance(v + GRAVITY * 0.5) < 1e-9);
    }
    #[test]
    fn drag_in_wind_is_analytic() {
        let (k, wind, v) = (2.0, DVec3::new(4.0, 1.0, 0.0), DVec3::new(0.0, 0.0, 6.0));
        let w = World { wind, ..world(vec![], 1.0) };
        let p = w.solve(&[birth(DVec3::ZERO, v, k)])[0].path.last().unwrap().position;
        let vt = wind + GRAVITY / k;
        assert!(p.distance(vt + (v - vt) * (1.0 - (-k).exp_()) / k) < 1e-9);
    }
    /// Sizes and speeds of real grinding sparks (Kimura and Inoue 2022): diameter, way made and speed after 10 ms.
    #[test]
    fn air_stops_small_sparks() {
        let fly = |d: f64, t: f64| {
            let b = Birth { drag: Drag::ball(0.5 * d, 7800.0), life: t, ..birth(DVec3::ZERO, DVec3::X * 30.0, 0.0) };
            let w = World { gravity: DVec3::ZERO, ..world(vec![], 9.0) };
            *w.solve(&[b])[0].path.last().unwrap()
        };
        let (soon, late) = (fly(50e-6, 0.01), fly(50e-6, 1.0));
        assert!((soon.velocity.x - 16.0).abs() < 1.0, "{soon:?}");
        assert!((late.position.x - 0.7).abs() < 0.05, "{late:?}");
        let big = fly(120e-6, 5.0);
        assert!((big.position.x - 2.3).abs() < 0.2, "{big:?}");
    }
    /// One long step, or many short ones, must end in the same place.
    #[test]
    fn steps_do_not_change_the_flight() {
        let drag = Drag { curl: DVec3::new(0.0, 0.4, 0.0), ..Drag::ball(20e-6, 7800.0) };
        let (mut x, mut v) = (DVec3::ZERO, DVec3::X * 40.0);
        for _ in 0..200 {
            (x, v) = advance(x, v, GRAVITY, DVec3::Y, &drag, 1e-4);
        }
        let b = Birth { drag, life: 0.02, ..birth(DVec3::ZERO, DVec3::X * 40.0, 0.0) };
        let w = World { wind: DVec3::Y, ..world(vec![], 9.0) };
        let end = *w.solve(&[b])[0].path.last().unwrap();
        assert!(
            end.position.distance(x) < 0.01 * x.length() && end.velocity.distance(v) < 0.02 * 40.0,
            "{end:?} {x} {v}"
        );
        assert!(x.z < -0.02, "a grain that curls leaves its line: {x}");
    }
    #[test]
    fn sparks_swell_and_go_out() {
        assert!(HEAT.at(0.0) < 1101.0 && HEAT.at(0.02) > 2190.0 && HEAT.at(0.06) > 2190.0 && HEAT.at(0.064) < 900.0);
    }
    #[test]
    fn first_hit_on_a_moving_plane() {
        // Plane rises at 1.2 m/s and meets a particle dropped from 1 m.
        let o = plane(|f| 1.2 * f / 24.0, 25);
        let tr = &world(vec![&o], 1.0).solve(&[birth(DVec3::Z, DVec3::ZERO, 0.0)])[0];
        let expect = (-1.2 + (1.2f64 * 1.2 + 2.0 * 9.81).sqrt()) / 9.81;
        let c = tr.contacts[0];
        assert!((c.time - expect).abs() * 24.0 < 0.01, "{} vs {expect}", c.time);
        assert!((c.normal_speed - (9.81 * expect + 1.2)).abs() < 0.01);
    }
    #[test]
    fn no_tunneling_or_sinking() {
        let o = plane(|f| 0.1 * (f * 0.7).sin_(), 49);
        let births: Vec<_> = (0..500)
            .map(|i| {
                let a = i as f64;
                Birth {
                    id: i,
                    friction: 0.3,
                    ..birth(DVec3::new(0.0, 0.0, 0.5), DVec3::new(a.sin_() * 4.0, a.cos_() * 4.0, 5.0 - 0.13 * a), 0.4)
                }
            })
            .collect();
        for tr in world(vec![&o], 2.0).solve(&births) {
            assert!(!tr.unresolved);
            for s in &tr.path {
                assert!(s.position.z > o.pose(&CLOCK, s.time).p.z - 1e-4, "sank at {s:?}");
            }
        }
    }
    #[test]
    fn removing_particles_keeps_the_rest_identical() {
        let o = plane(|_| 0.0, 1);
        let all: Vec<_> = (0..50).map(|i| Birth { id: i, ..birth(DVec3::Z, DVec3::X * i as f64, 1.0) }).collect();
        let some: Vec<_> = all.iter().filter(|b| b.id % 3 != 0).cloned().collect();
        let (w, bits) = (world(vec![&o], 1.0), |t: &Track| {
            t.path.iter().flat_map(|s| s.position.to_array().map(f64::to_bits)).collect::<Vec<_>>()
        });
        let full = w.solve(&all);
        for t in w.solve(&some) {
            assert_eq!(bits(&t), bits(&full[t.birth.id as usize]));
        }
    }
}
