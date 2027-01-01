//! Fast preview: ray-traced direct light on the set, spark streaks integrated
//! over the shutter with depth holdout, and light from the sparks onto the set.
//! Approximations: no bounce light, no reflections of sparks, spark light comes
//! from a few cluster centers sampled at mid-shutter.
// On NVIDIA cards one crate offers the parts of Metal that are used here, under the same names.
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2;
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2_foundation;
#[cfg(target_os = "linux")]
extern crate stoked_nvidia as objc2_metal;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod gpu;
use rayon::prelude::*;
use std::f64::consts::PI;
use stoked_core::{
    DVec3, rng,
    scene::{Camera, Material, Object, Scene},
    time::Clock,
};
use stoked_sim::{Birth, Track};

/// Sparks are drawn finer than the output and tone mapped before averaging down, so
/// even a clipped white core keeps a smooth edge.
pub const SS: usize = 2;

/// Scene-linear radiance of iron at 2300 K, where 1 is about a white card in a lit room.
pub const SPARK_RADIANCE: f64 = 2e4;

/// Size and quality of a picture.
#[derive(Clone, Copy)]
pub struct Settings {
    pub width: usize,
    pub height: usize,
    pub samples: usize,
    pub shutter: [f64; 2],
    /// GPU only: indirect bounces, shutter time slices, and the indirect light clamp.
    pub bounces: usize,
    pub slices: usize,
    pub clamp: f32,
    pub denoise: bool,
}

/// Light is additive, so the set lit by its own lamps and the light cast by sparks
/// can be traced apart and summed. Only the second depends on the take.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    All,
    Set,
    Sparks,
}

/// Smoke and fire at one instant. `cells` holds extinction, then glow in red, green and
/// blue, all per meter, x fastest.
pub struct Smoke {
    pub grid: stoked_sim::gas::Grid,
    pub cells: stoked_sim::detail::Laid<[half::f16; 4]>,
    /// Share of light the smoke scatters rather than absorbs, by color.
    pub color: stoked_sim::detail::Laid<[u8; 4]>,
    pub look: SmokeLook,
    /// Lit specks: ice, grit, droplets.
    pub bits: Vec<stoked_sim::detail::Bit>,
    /// Lumps smaller than the cells.
    pub curds: Option<stoked_sim::detail::Curds>,
}

/// Water in the picture. `clear`: meters over which red, green and blue fall to a third; `murk`: the color of deep
/// water. `thin`: a sheet, not a body: only its top is there, foam covers a part of it, and the ground below keeps this
/// share of its light, by color, for being wet.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub struct Water<'a> {
    pub surface: &'a stoked_sim::water_surface::Drawn,
    pub clear: [f64; 3],
    pub murk: [f64; 3],
    pub thin: Option<[f64; 3]>,
    /// Of a thin sheet: meters down to the ground under each point.
    pub depth: &'a [f32],
    /// Where the set is wet, and how that looks.
    pub soaked: Option<&'a stoked_sim::water::Soaked>,
}

/// How smoke is lit. All smoke of a picture is lit in one way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmokeLight {
    /// Experimental: bounce by bounce, as in real smoke (`smoke_followed.metal`).
    Followed,
    /// By a formula, quicker, in which smoke darker than 0.7 comes out darker than real (`smoke.metal`).
    #[default]
    Fitted,
}

/// How smoke throws light on.
#[derive(Clone, Copy, Debug)]
pub struct SmokeLook {
    /// Forward scattering, -1 to 1.
    pub phase: f64,
    /// Which way its light is worked out.
    pub light: SmokeLight,
}

/// Fire as small area lights, one per block of four cells a side (position and
/// intensity), their squared radius, and the box around everything visible.
#[cfg(any(target_os = "macos", target_os = "linux"))]
type Fire = (Vec<(glam::Vec3, [f32; 3])>, f32, [glam::Vec3; 2]);
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn fire_lights(s: &Smoke, there: Option<&gpu::Fires>) -> Result<Fire, stoked_core::Diagnostic> {
    use glam::Vec3;
    const B: usize = 4;
    // Positive half floats sort like their bits.
    // What one cell adds, not one meter: a scene may be a room or a mile wide.
    let (faint, dark) =
        (half::f16::from_f32(5e-6 / s.grid.h as f32).to_bits(), half::f16::from_f32(5e-4 / s.grid.h as f32).to_bits());
    let n = s.grid.n;
    let blocks = n.map(|x| x.div_ceil(B));
    let h = s.grid.h as f32;
    let volume = h.powi(3);
    let origin = s.grid.origin.as_vec3();
    let cells: &[[half::f16; 4]] = if there.is_some() { &[] } else { &s.cells };
    // In the GPU's memory the same is done there (lay.metal); keep them in step.
    let slabs: Vec<(Vec<(Vec3, [f32; 3])>, [Vec3; 2])> = if let Some(f) = there {
        let (sums, span) = f.find(s.grid.n, [faint, dark], volume)?;
        vec![(
            sums.into_iter().map(|x| (origin + Vec3::new(x[3], x[4], x[5]) / x[6] * h, [x[0], x[1], x[2]])).collect(),
            span,
        )]
    } else {
        (0..blocks[2])
            .into_par_iter()
            .map(|bz| {
                let mut sums = vec![([0f32; 3], Vec3::ZERO, 0f32); blocks[0] * blocks[1]];
                let mut span = [Vec3::INFINITY, Vec3::NEG_INFINITY];
                for z in bz * B..((bz + 1) * B).min(n[2]) {
                    for y in 0..n[1] {
                        let row = &cells[(z * n[1] + y) * n[0]..][..n[0]];
                        // Most rows are empty, and this test is vectorized.
                        if row.iter().fold(0, |m, c| c.iter().fold(m, |m, v| m.max(v.to_bits()))) <= faint {
                            continue;
                        }
                        let seen = |c: &[half::f16; 4]| c.iter().any(|v| v.to_bits() > faint);
                        let (a, b) = (row.iter().position(seen).unwrap(), row.iter().rposition(seen).unwrap());
                        span[0] = span[0].min(Vec3::new(a as f32, y as f32, z as f32));
                        span[1] = span[1].max(Vec3::new(b as f32, y as f32, z as f32));
                        for (x, c) in row
                            .iter()
                            .enumerate()
                            .take(b + 1)
                            .skip(a)
                            .filter(|c| c.1[1..].iter().any(|v| v.to_bits() > dark))
                        {
                            let glow = [c[1], c[2], c[3]].map(|v| v.to_f32());
                            let (f, to) = (glow.iter().sum::<f32>(), &mut sums[y / B * blocks[0] + x / B]);
                            for j in 0..3 {
                                to.0[j] += glow[j] * volume;
                            }
                            to.1 += Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) * f;
                            to.2 += f;
                        }
                    }
                }
                (sums.into_iter().filter(|x| x.2 > 0.0).map(|(i, at, w)| (origin + at / w * h, i)).collect(), span)
            })
            .collect()
    };
    let mut span = [Vec3::INFINITY, Vec3::NEG_INFINITY];
    let mut fire = vec![];
    for (f, [a, b]) in slabs {
        fire.extend(f);
        span = [span[0].min(a), span[1].max(b)];
    }
    // Interpolation reaches one cell past the last visible one.
    let top = Vec3::from_array(n.map(|x| x as f32));
    let (from, to) = ((span[0] - 1.0).max(Vec3::ZERO), (span[1] + 2.0).min(top));
    let bounds = if from.x < to.x { [origin + from * h, origin + to * h] } else { [origin; 2] };
    Ok((fire, (0.5 * B as f32 * h).powi(2), bounds))
}

/// Draw lit specks over a finished picture. `fires` are lights in the scene, position and intensity. `veiled` says how
/// much smoke stands between each point and the camera (`Gpu::veiled`).
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn draw_bits(
    out: &mut [[f32; 3]],
    depth: &[f32],
    scene: &Scene,
    clock: Clock,
    camera: &Camera,
    frame: i32,
    s: &Settings,
    smoke: &[Smoke],
    fires: &[(glam::Vec3, glam::Vec3)],
    veiled: &dyn Fn(&[[f32; 4]], glam::Vec3) -> Result<Vec<f32>, stoked_core::Diagnostic>,
) -> Result<(), stoked_core::Diagnostic> {
    use glam::Vec3;
    let (w, h) = (s.width, s.height);
    let view = View { camera, clock, tan: (camera.vfov_rad * 0.5).tan(), w: w as f64, h: h as f64 };
    let (t, eye) = (clock.seconds(frame as f64), camera.pose(&clock, clock.seconds(frame as f64)).p.as_vec3());
    // Light on a small white ball seen from any side, on average.
    let sky = Vec3::from_array(scene.ambient.map(|x| x as f32))
        .lerp(Vec3::from_array(scene.zenith.unwrap_or(scene.ambient).map(|x| x as f32)), 0.5);
    let lamps: Vec<(Vec3, Vec3)> = scene
        .lights
        .iter()
        .map(|l| (l.position.as_vec3(), Vec3::from_array(l.color.map(|c| (c * l.power_w / (4.0 * PI)) as f32))))
        .chain(fires.iter().copied())
        .collect();
    // As long as the shot's shutter is open. Where it names none, half a frame, as a film camera has it.
    let open =
        (if s.shutter[1] > s.shutter[0] { s.shutter[1] - s.shutter[0] } else { 0.5 } * clock.frame_seconds()) as f32;
    // Those in the picture, and from where to where they fly in it.
    let inside: Vec<_> = smoke
        .par_iter()
        .flat_map(|m| m.bits.par_iter())
        .filter_map(|b| {
            let (p, v) = (Vec3::from_slice(&b.p), Vec3::from_slice(&b.v));
            let (a, c) =
                (view.project(t, (p - 0.5 * open * v).as_dvec3())?, view.project(t, (p + 0.5 * open * v).as_dvec3())?);
            if a.0.max(c.0) < -4.0
                || a.1.max(c.1) < -4.0
                || a.0.min(c.0) > w as f64 + 4.0
                || a.1.min(c.1) > h as f64 + 4.0
            {
                return None;
            }
            Some((b, a, c))
        })
        .collect();
    let thick = veiled(&inside.par_iter().map(|(b, ..)| [b.p[0], b.p[1], b.p[2], 0.0]).collect::<Vec<_>>(), eye)?;
    let marks: Vec<([f64; 2], [f64; 2], f64, f64, f32, Vec3)> = inside
        .into_par_iter()
        .zip(thick)
        .filter_map(|((b, a, c), thick)| {
            let (p, seen) = (Vec3::from_slice(&b.p), if thick > 6.0 { 0.0 } else { (-thick).exp() });
            if seen < 0.01 {
                return None;
            }
            let light = lamps.iter().fold(sky, |sum, (at, i)| sum + *i * (0.21 / ((*at - p).length_squared() + 4.0)));
            // It fades in and out rather than popping.
            let fade = (b.v[3] / 0.08).min((b.color[3] - b.v[3]) / 0.15).clamp(0.0, 1.0);
            Some((
                [a.0, a.1],
                [c.0, c.1],
                0.5 * (a.2 + c.2),
                b.p[3] as f64 * view.h / (2.0 * a.2 * view.tan),
                seen * fade,
                light * Vec3::from_slice(&b.color),
            ))
        })
        .collect();
    for (a, c, z, r, seen, light) in marks {
        let steps = (((c[0] - a[0]).hypot(c[1] - a[1]) / 0.6).ceil() as usize).clamp(1, 200);
        let var = 0.45 * 0.45 + 0.25 * r * r;
        let reach = (2.6 * var.sqrt()).ceil().min(24.0) as i64;
        for j in 0..steps {
            let f = (j as f64 + 0.5) / steps as f64;
            let (x, y) = (a[0] + (c[0] - a[0]) * f, a[1] + (c[1] - a[1]) * f);
            let (cx, cy) = (x.floor() as i64, y.floor() as i64);
            for py in (cy - reach).max(0)..=(cy + reach).min(h as i64 - 1) {
                for px in (cx - reach).max(0)..=(cx + reach).min(w as i64 - 1) {
                    let i = py as usize * w + px as usize;
                    if z > depth[i] as f64 {
                        continue;
                    }
                    let g = (-((px as f64 + 0.5 - x).powi(2) + (py as f64 + 0.5 - y).powi(2)) / (2.0 * var)).exp()
                        / (2.0 * PI * var);
                    let k = ((PI * r * r * g) as f32 / steps as f32).min(1.0) * seen;
                    for (o, l) in out[i].iter_mut().zip(light.to_array()) {
                        *o += (l - *o) * k;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Everything the `Set` layer of one frame depends on, as a cache key.
pub fn set_key(scene: &Scene, clock: Clock, camera: &Camera, frame: i32, s: &Settings) -> String {
    let mut h = blake3::Hasher::new();
    h.update(include_bytes!("trace.metal")).update(include_bytes!("gpu.rs"));
    let mut put = |v: &[f64]| {
        for x in v {
            h.update(&x.to_bits().to_le_bytes());
        }
    };
    put(&[
        s.width as f64,
        s.height as f64,
        s.samples as f64,
        s.bounces as f64,
        s.slices as f64,
        s.clamp as f64,
        s.denoise as u8 as f64,
        camera.vfov_rad,
    ]);
    put(&scene.ambient);
    put(&camera.shift);
    if let Some(p) = &scene.plate {
        put(&p.p.to_array());
        put(&p.q.to_array());
        put(&p.tan);
        put(&p.center);
        if p.own {
            put(&[1.0]);
        }
        if scene.sky_through_smoke {
            put(&[2.0]);
        }
    }
    for l in &scene.lights {
        put(&l.position.to_array());
        put(&l.color);
        put(&[l.power_w, l.radius_m]);
    }
    for o in &scene.objects {
        let m = &scene.materials[&o.material];
        put(&m.base_color);
        put(&m.shine);
        put(&m.sheen);
        put(&[
            m.roughness,
            m.metallic,
            m.plate as u8 as f64 + m.shaded as u8 as f64 + 4.0 * m.before as u8 as f64,
            m.thin,
            m.weave,
            m.sheen_roughness,
            o.points.len() as f64,
            o.triangles.len() as f64,
        ]);
        for p in &o.points {
            put(&p.to_array());
        }
        for t in &o.triangles {
            put(&t.map(f64::from));
        }
        for c in &o.colors {
            put(&c.map(f64::from));
        }
    }
    let slices = s.slices.clamp(1, s.samples);
    for k in 0..slices {
        let f = s.shutter[0] + (s.shutter[1] - s.shutter[0]) * (k as f64 + 0.5) / slices as f64;
        let t = clock.seconds(frame as f64 + f);
        for p in scene.objects.iter().map(|o| o.pose(&clock, t)).chain([camera.pose(&clock, t)]) {
            put(&p.p.to_array());
            put(&p.q.to_array());
        }
    }
    if let Some(p) = &scene.plate {
        h.update(&std::fs::read(p.file(frame)).unwrap_or_default());
    }
    if let Some(p) = &scene.front {
        h.update(&std::fs::read(p).unwrap_or_default());
    }
    h.finalize().to_hex()[..32].to_string()
}

/// `fx` is stored at `SS` times the resolution of `set` in each direction.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub set: Vec<[f32; 3]>,
    pub fx: Vec<[f32; 3]>,
    pub depth: Vec<f32>,
}

/// Light of a glowing body by temperature, green being 1 at 2300 K: black-body light seen by a camera set for daylight.
/// It falls steeply: a fifth at 2000 K, a three-hundredth at 1500 K. So a cooling spark goes out rather than fading to
/// red.
pub fn glow(kelvin: f64) -> DVec3 {
    static TABLE: std::sync::OnceLock<Vec<DVec3>> = std::sync::OnceLock::new();
    const STEP: f64 = 20.0;
    let table = TABLE.get_or_init(|| {
        const WAVES: [f64; 3] = [0.605, 0.545, 0.465];
        let planck = |w: f64, t: f64| 1.0 / ((14388.0 / (w * t.max(1.0))).min(600.0).exp() - 1.0);
        let raw = |t: f64| WAVES.map(|w| planck(w, t) / planck(w, 5500.0));
        let one = raw(2300.0)[1];
        (0..=300).map(|i| DVec3::from_array(raw(i as f64 * STEP).map(|x| x / one))).collect()
    });
    let x = (kelvin / STEP).clamp(0.0, 299.999);
    let i = x as usize;
    table[i].lerp(table[i + 1], x - i as f64)
}

/// Radiance of a spark's surface at a moment of its life.
pub fn spark_radiance(b: &Birth, t: f64) -> DVec3 {
    let k = b.heat.at(t - b.time);
    if k < 900.0 {
        return DVec3::ZERO;
    }
    glow(k + b.heat.wobble * stray(b.id, t)) * b.tint * (SPARK_RADIANCE * b.gain)
}

struct View<'a> {
    camera: &'a Camera,
    clock: Clock,
    tan: f64,
    w: f64,
    h: f64,
}
impl View<'_> {
    fn ray(&self, t: f64, x: f64, y: f64) -> (DVec3, DVec3) {
        let p = self.camera.pose(&self.clock, t);
        let [sx, sy] = self.camera.shift;
        let d = DVec3::new(
            (2.0 * x / self.w - 1.0 + sx) * self.tan * self.w / self.h,
            (1.0 - 2.0 * y / self.h + sy) * self.tan,
            -1.0,
        );
        (p.p, p.q * d)
    }
    /// Pixel position and depth along the view axis.
    fn project(&self, t: f64, x: DVec3) -> Option<(f64, f64, f64)> {
        let l = self.camera.pose(&self.clock, t).local(x);
        let z = -l.z;
        (z > 0.02).then(|| {
            (
                (l.x / (z * self.tan * self.w / self.h) + 1.0 - self.camera.shift[0]) * 0.5 * self.w,
                (1.0 - l.y / (z * self.tan) + self.camera.shift[1]) * 0.5 * self.h,
                z,
            )
        })
    }
}

/// The plate on the processor: size, light per pixel.
struct Film {
    w: usize,
    h: usize,
    light: Vec<[f32; 3]>,
}
impl Film {
    fn load(p: &stoked_core::scene::Plate, frame: i32) -> Option<Film> {
        let mut png =
            png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p.file(frame)).ok()?)).read_info().ok()?;
        let mut raw = vec![0; png.output_buffer_size()?];
        let got = png.next_frame(&mut raw).ok()?;
        if (got.color_type, got.bit_depth) != (png::ColorType::Rgb, png::BitDepth::Sixteen) {
            return None;
        }
        let light = raw
            .chunks_exact(6)
            .map(|c| [0, 2, 4].map(|i| u16::from_be_bytes([c[i], c[i + 1]]) as f32 / 65535.0 * 8.0))
            .collect();
        Some(Film { w: got.width as usize, h: got.height as usize, light })
    }
    /// Light at a point of the scene, as the footage saw it.
    fn at(&self, p: &stoked_core::scene::Plate, x: DVec3) -> DVec3 {
        let l = p.q.conjugate() * (x - p.p);
        let at = [0, 1].map(|i| l[i] / (-l.z).max(1e-6) / p.tan[i] - p.center[i]);
        let c = bilinear(
            &self.light,
            self.w,
            self.h,
            ((0.5 + 0.5 * at[0]) * self.w as f64) as f32,
            ((0.5 - 0.5 * at[1]) * self.h as f64) as f32,
        );
        DVec3::from_array(c.map(|x| x as f64))
    }
}

struct Hit<'a> {
    t: f64,
    point: DVec3,
    normal: DVec3,
    object: &'a Object,
}

struct Posed<'a> {
    object: &'a Object,
    pose: stoked_core::scene::Pose,
}

fn trace<'a>(set: &[Posed<'a>], a: DVec3, b: DVec3) -> Option<Hit<'a>> {
    let mut best: Option<Hit> = None;
    for o in set {
        if let Some(h) = o.object.bvh.segment(o.pose.local(a), o.pose.local(b))
            && best.as_ref().is_none_or(|x| h.t < x.t)
        {
            best = Some(Hit { t: h.t, point: o.pose.point(h.point), normal: o.pose.q * h.normal, object: o.object });
        }
    }
    best
}

struct Lamp {
    position: DVec3,
    intensity: DVec3,
    radius: f64,
}

fn shade(m: &Material, n: DVec3, v: DVec3, l: DVec3) -> DVec3 {
    let nl = n.dot(l);
    if nl <= 0.0 {
        return DVec3::ZERO;
    }
    let base = DVec3::from_array(m.base_color);
    let h = (v + l).normalize();
    let (nv, nh, vh) = (n.dot(v).max(1e-3), n.dot(h), v.dot(h).max(0.0));
    let a2 = m.roughness.max(0.05).powi(4);
    let d = a2 / (PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let vis = 0.5 / (nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt());
    let f0 = DVec3::splat(0.04).lerp(base, m.metallic);
    let f = f0 + (DVec3::ONE - f0) * (1.0 - vh).powi(5);
    let fuzz = if m.sheen == [0.0; 3] {
        DVec3::ZERO
    } else {
        let (nv, k) = (n.dot(v).max(1e-3), 1.0 / (m.sheen_roughness * m.sheen_roughness).max(0.02));
        DVec3::from_array(m.sheen)
            * ((2.0 + k) * (1.0 - nh * nh).max(1e-6).powf(0.5 * k) / (8.0 * PI * (nl + nv - nl * nv)))
    };
    (base * ((1.0 - m.metallic) / PI) + f * (d * vis) + fuzz) * nl
}

/// One straight piece of a spark's path inside the shutter. `intensity` (per
/// steradian) is already weighted by the share of the shutter it covers.
pub struct Segment {
    pub a: DVec3,
    pub b: DVec3,
    pub intensity: DVec3,
}

/// The paths of all sparks while the shutter is open, in straight pieces.
pub fn spark_segments(tracks: &[Track], shutter: [f64; 2]) -> Vec<Segment> {
    let open = (shutter[1] - shutter[0]).max(1e-9);
    tracks
        .par_iter()
        .flat_map_iter(move |tr| {
            cuts(tr, shutter)
                .windows(2)
                .filter_map(|c| {
                    let (p, q) = (tr.at(c[0])?, tr.at((c[1] - 1e-9).max(c[0]))?);
                    let light = spark_radiance(&tr.birth, 0.5 * (c[0] + c[1]));
                    if light.x < 1e-3 * SPARK_RADIANCE {
                        return None;
                    }
                    Some(Segment {
                        a: p.position,
                        b: q.position,
                        intensity: light * (tr.birth.cast * PI * tr.birth.radius.powi(2) * (c[1] - c[0]) / open),
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Shutter interval of a track, split at path vertices so nothing cuts a bounce corner.
fn cuts(tr: &Track, shutter: [f64; 2]) -> Vec<f64> {
    let (a, b) = (shutter[0].max(tr.birth.time), shutter[1].min(tr.death()));
    if a >= b {
        return vec![];
    }
    let mut cuts = vec![a];
    cuts.extend(tr.path.iter().map(|p| p.time).filter(|t| *t > a && *t < b));
    cuts.push(b);
    cuts
}

/// Group sparks into cells so their light on the set stays cheap and stable.
fn spark_lamps(tracks: &[Track], t: f64) -> Vec<Lamp> {
    // Finer cells for a small stream, so that what it lies close to is lit along it.
    let mut span = [DVec3::INFINITY, DVec3::NEG_INFINITY];
    for s in tracks.iter().filter_map(|tr| tr.at(t)) {
        span = [span[0].min(s.position), span[1].max(s.position)];
    }
    let cell = ((span[1] - span[0]).max_element() / 8.0).clamp(0.03, 0.35);
    let mut cells = std::collections::BTreeMap::<[i64; 3], (DVec3, DVec3, f64)>::new();
    for tr in tracks {
        let Some(s) = tr.at(t) else { continue };
        let i = spark_radiance(&tr.birth, t) * (tr.birth.cast * PI * tr.birth.radius.powi(2));
        let w = i.element_sum();
        let e = cells.entry((s.position / cell).floor().to_array().map(|x| x as i64)).or_insert((
            DVec3::ZERO,
            DVec3::ZERO,
            0.0,
        ));
        e.0 += s.position * w;
        e.1 += i;
        e.2 += w;
    }
    let mut out: Vec<Lamp> = cells
        .into_values()
        .filter(|c| c.2 > 0.0)
        .map(|(p, i, w)| Lamp { position: p / w, intensity: i, radius: 0.15 * cell })
        .collect();
    out.sort_by(|a, b| b.intensity.element_sum().total_cmp(&a.intensity.element_sum()));
    out.truncate(16);
    out
}

/// The picture worked out on the processor: slow, and the measure for the one from the graphics card.
pub fn render(
    scene: &Scene,
    clock: Clock,
    camera: &Camera,
    tracks: &[Track],
    frame: i32,
    s: &Settings,
    soft: f64,
) -> Image {
    let (w, h) = (s.width, s.height);
    let view = View { camera, clock, tan: (camera.vfov_rad * 0.5).tan(), w: w as f64, h: h as f64 };
    let shutter = [clock.seconds(frame as f64 + s.shutter[0]), clock.seconds(frame as f64 + s.shutter[1])];
    let mid = 0.5 * (shutter[0] + shutter[1]);
    let times: Vec<f64> =
        (0..s.samples).map(|i| shutter[0] + (shutter[1] - shutter[0]) * (i as f64 + 0.5) / s.samples as f64).collect();
    let sets: Vec<Vec<Posed>> = times
        .iter()
        .map(|t| scene.objects.iter().map(|o| Posed { object: o, pose: o.pose(&clock, *t) }).collect())
        .collect();
    // Footage casts no shadow, on itself or on others.
    let solid: Vec<Vec<Posed>> = times
        .iter()
        .map(|t| {
            scene
                .objects
                .iter()
                .filter(|o| !scene.materials[&o.material].plate)
                .map(|o| Posed { object: o, pose: o.pose(&clock, *t) })
                .collect()
        })
        .collect();
    let mut lamps: Vec<Lamp> = scene
        .lights
        .iter()
        .map(|l| Lamp {
            position: l.position,
            intensity: DVec3::from_array(l.color) * (l.power_w / (4.0 * PI)),
            radius: l.radius_m,
        })
        .collect();
    lamps.extend(spark_lamps(tracks, mid));
    let own = scene.lights.len();
    let ambient = DVec3::from_array(scene.ambient);
    let film = scene.plate.as_ref().and_then(|p| Some((p, Film::load(p, frame)?)));
    let shaded: Vec<([f32; 3], f32)> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut sum = DVec3::ZERO;
            let mut depth = f64::INFINITY;
            for (k, t) in times.iter().enumerate() {
                // Fixed per-pixel noise: grain must not shimmer between takes.
                let id = (i * s.samples + k) as u64;
                let u = |a| rng::uniform(id, a);
                let (o, d) = view.ray(*t, (i % w) as f64 + u("px"), (i / w) as f64 + u("py"));
                let Some(hit) = trace(&sets[k], o, o + d * 100.0) else {
                    sum += ambient;
                    continue;
                };
                if k == s.samples / 2 {
                    depth = hit.t * 100.0;
                }
                let mut m = scene.materials[&hit.object.material].clone();
                let v = -d.normalize();
                let n = if hit.normal.dot(v) < 0.0 { -hit.normal } else { hit.normal };
                let start = hit.point + n * 1e-4;
                if m.plate {
                    let seen = film.as_ref().map_or(DVec3::ZERO, |(p, f)| f.at(p, hit.point));
                    sum += seen;
                    // Only what we add to the scene lights it: its own light is in the footage already.
                    m.base_color = (seen * DVec3::from_array(m.base_color)
                        + DVec3::from_array(m.shine) * seen.max_element())
                    .min(DVec3::splat(0.9))
                    .to_array();
                    if m.base_color == [0.0; 3] {
                        continue;
                    }
                } else {
                    sum += ambient * DVec3::from_array(m.base_color) * (0.75 + 0.25 * n.z);
                }
                let (z, phi) = (2.0 * u("lz") - 1.0, u("lp") * 2.0 * PI);
                let r = (1.0 - z * z).sqrt();
                let jitter = DVec3::new(r * phi.cos(), r * phi.sin(), z);
                for lamp in &lamps[if m.plate { own } else { 0 }..] {
                    let to = lamp.position - start;
                    let d2 = to.length_squared() + lamp.radius * lamp.radius;
                    let c = shade(&m, n, v, to.normalize()) * lamp.intensity / d2;
                    if c.max_element() < 2e-4 {
                        continue;
                    }
                    if trace(&solid[k], start, start + (to + jitter * lamp.radius) * 0.995).is_none() {
                        sum += c;
                    }
                }
            }
            ((sum / s.samples as f64).as_vec3().to_array(), depth as f32)
        })
        .collect();
    let (set, depth): (Vec<_>, Vec<_>) = shaded.into_iter().unzip();

    let fx = streaks(clock, camera, tracks, frame, s, soft, &depth);
    Image { width: w, height: h, set, fx, depth }
}

/// Shutter blades take time to open and close, which gives streaks soft ends.
/// Unit area over `[0, 1]`.
fn shutter_weight(x: f64) -> f64 {
    const RAMP: f64 = 0.3;
    (x.min(1.0 - x) / RAMP).clamp(0.0, 1.0) / (1.0 - RAMP)
}

/// Burning metal boils and tumbles, so its heat strays. Smooth noise over time, from -1.5 to 1.5.
fn stray(id: u64, t: f64) -> f64 {
    // Two speeds: a slow swell over some milliseconds, and a quick flutter within a streak.
    let wave = |rate: f64, salt: u64| {
        let x = t * rate + rng::uniform_by(id, salt) * 64.0;
        let at = |i: f64| rng::uniform_by(id ^ (i as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), salt);
        let (i, f) = (x.floor(), x - x.floor());
        2.0 * (at(i) + (at(i + 1.0) - at(i)) * f * f * (3.0 - 2.0 * f)) - 1.0
    };
    wave(260.0, 0x51AB) + 0.5 * wave(1300.0, 0xC3D7)
}

/// A short straight piece of a streak on the picture: ends, depth and the light there, per pixel of length.
#[derive(Clone, Copy)]
struct Dash {
    a: [f32; 3],
    b: [f32; 3],
    from: [f32; 3],
    to: [f32; 3],
    length: f32,
    sigma: f32,
}

/// Close to the error function, off by less than 0.0004.
fn erf(x: f32) -> f32 {
    let a = x.abs();
    let d = 1.0 + a * (0.278_393 + a * (0.230_389 + a * (0.000_972 + a * 0.078_108)));
    let y = 1.0 - 1.0 / (d * d * d * d);
    if x < 0.0 { -y } else { y }
}

/// Noise-free spark streaks integrated over the shutter, held out by `depth`. The light of a spark counts, not its
/// width, which is far below a pixel: each is a line as wide as lens and sensor make it, `soft` pixels at 1080 lines.
pub fn streaks(
    clock: Clock,
    camera: &Camera,
    tracks: &[Track],
    frame: i32,
    s: &Settings,
    soft: f64,
    depth: &[f32],
) -> Vec<[f32; 3]> {
    let (w, h) = (s.width * SS, s.height * SS);
    let view = View { camera, clock, tan: (camera.vfov_rad * 0.5).tan(), w: w as f64, h: h as f64 };
    let shutter = [clock.seconds(frame as f64 + s.shutter[0]), clock.seconds(frame as f64 + s.shutter[1])];
    let open = (shutter[1] - shutter[0]).max(1e-9);
    let blur = (soft * h as f64 / 1080.0).max(0.6);
    let dashes: Vec<Dash> = tracks
        .par_iter()
        .flat_map_iter(|tr| {
            let mut out = vec![];
            for c in cuts(tr, shutter).windows(2) {
                let (Some(p), Some(q)) = (tr.at(c[0]), tr.at((c[1] - 1e-9).max(c[0]))) else { continue };
                let (Some(s0), Some(s1)) = (view.project(c[0], p.position), view.project(c[1], q.position)) else {
                    continue;
                };
                // Skip pieces wholly off screen, and never walk an absurd distance.
                if s0.0.max(s1.0) < -8.0
                    || s0.1.max(s1.1) < -8.0
                    || s0.0.min(s1.0) > view.w + 8.0
                    || s0.1.min(s1.1) > view.h + 8.0
                {
                    continue;
                }
                let long = (s1.0 - s0.0).hypot(s1.1 - s0.1);
                let steps = ((long / 14.0).ceil().max((c[1] - c[0]) / 2.5e-4) as usize).clamp(1, 2000);
                let dt = (c[1] - c[0]) / steps as f64;
                let length = (long / steps as f64).max(0.5);
                // Place, depth and light at a share of this piece.
                let point = |f: f64| {
                    let (z, t) = (s0.2 + (s1.2 - s0.2) * f, c[0] + (c[1] - c[0]) * f);
                    let size = tr.birth.radius * view.h / (2.0 * z * view.tan);
                    let light = spark_radiance(&tr.birth, t)
                        * (PI * size * size * dt / open * shutter_weight((t - shutter[0]) / open) / length);
                    (
                        [(s0.0 + (s1.0 - s0.0) * f) as f32, (s0.1 + (s1.1 - s0.1) * f) as f32, z as f32],
                        light.as_vec3().to_array(),
                        size,
                    )
                };
                let mut last = point(0.0);
                for j in 1..=steps {
                    let next = point(j as f64 / steps as f64);
                    if last.1[0].max(next.1[0]) > 1e-5 {
                        out.push(Dash {
                            a: last.0,
                            b: next.0,
                            from: last.1,
                            to: next.1,
                            length: length as f32,
                            sigma: (blur * blur + 0.25 * next.2 * next.2).sqrt() as f32,
                        });
                    }
                    last = next;
                }
            }
            out
        })
        .collect();
    // Bands of rows are drawn side by side, each with the pieces that touch it, always in the same order.
    const BAND: usize = 32;
    let reach = |d: &Dash| (2.8 * d.sigma).min(60.0);
    let mut bands: Vec<Vec<u32>> = vec![vec![]; h.div_ceil(BAND)];
    for (i, d) in dashes.iter().enumerate() {
        let (top, bottom) = ((d.a[1].min(d.b[1]) - reach(d)).max(0.0) as usize, d.a[1].max(d.b[1]) + reach(d));
        if bottom < 0.0 {
            continue;
        }
        for b in top / BAND..=(bottom as usize / BAND) {
            if let Some(b) = bands.get_mut(b) {
                b.push(i as u32);
            }
        }
    }
    let mut fx = vec![[0f32; 3]; w * h];
    fx.par_chunks_mut(w * BAND).zip(&bands).enumerate().for_each(|(n, (rows, list))| {
        let first = n * BAND;
        for d in list.iter().map(|i| &dashes[*i as usize]) {
            let r = reach(d);
            let (dx, dy) = (d.b[0] - d.a[0], d.b[1] - d.a[1]);
            let long = dx.hypot(dy);
            let (ux, uy) = if long > 1e-3 { (dx / long, dy / long) } else { (1.0, 0.0) };
            let (k, norm) =
                (1.0 / (std::f32::consts::SQRT_2 * d.sigma), 1.0 / ((2.0 * std::f32::consts::PI).sqrt() * d.sigma));
            let y0 = ((d.a[1].min(d.b[1]) - r).max(first as f32)) as usize;
            let y1 = ((d.a[1].max(d.b[1]) + r + 1.0).max(0.0) as usize).min(first + rows.len() / w);
            let (x0, x1) =
                ((d.a[0].min(d.b[0]) - r).max(0.0) as usize, ((d.a[0].max(d.b[0]) + r + 1.0).max(0.0) as usize).min(w));
            for y in y0..y1 {
                let ry = y as f32 + 0.5 - d.a[1];
                for x in x0..x1 {
                    let rx = x as f32 + 0.5 - d.a[0];
                    let across = rx * uy - ry * ux;
                    if across.abs() > r {
                        continue;
                    }
                    let along = rx * ux + ry * uy;
                    let share = 0.5 * (erf(along * k) - erf((along - d.length) * k));
                    if share < 1e-3 {
                        continue;
                    }
                    let f = (along / d.length).clamp(0.0, 1.0);
                    if d.a[2] + (d.b[2] - d.a[2]) * f > depth[y / SS * s.width + x / SS] * 1.001 + 0.001 {
                        continue;
                    }
                    let g = share * norm * (-(across * k) * (across * k)).exp();
                    let to = &mut rows[(y - first) * w + x];
                    for ch in 0..3 {
                        to[ch] += g * (d.from[ch] + (d.to[ch] - d.from[ch]) * f);
                    }
                }
            }
        }
    });
    fx
}

/// Average blocks of `n` by `n` pixels.
fn shrink(src: &[[f32; 3]], w: usize, h: usize, n: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let (tw, th) = (w.div_ceil(n), h.div_ceil(n));
    let mut out = vec![[0f32; 3]; tw * th];
    let k = 1.0 / (n * n) as f32;
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                out[y / n * tw + x / n][c] += src[y * w + x][c] * k;
            }
        }
    }
    (out, tw, th)
}
fn bilinear(src: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let (x, y) = ((x - 0.5).clamp(0.0, (w - 1) as f32), (y - 0.5).clamp(0.0, (h - 1) as f32));
    let (i, j) = (x as usize, y as usize);
    let (fx, fy) = (x - i as f32, y - j as f32);
    let (i1, j1) = ((i + 1).min(w - 1), (j + 1).min(h - 1));
    std::array::from_fn(|c| {
        (src[j * w + i][c] * (1.0 - fx) + src[j * w + i1][c] * fx) * (1.0 - fy)
            + (src[j1 * w + i][c] * (1.0 - fx) + src[j1 * w + i1][c] * fx) * fy
    })
}

/// How a camera turns light into a picture. Every way to a picture goes through here, so one look means the same
/// everywhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response {
    pub exposure: f32,
    /// Scales the glow around bright things, 0 for none.
    pub glare: f32,
    /// Color of the glow that spreads wide: coated lenses often glare violet.
    pub glare_color: [f32; 3],
    /// Scales the wide veil of light that bright things throw over the whole picture.
    pub haze: f32,
    /// Softness and grain of a film print, 0 to 1; the grain changes with the frame.
    pub film: f32,
    /// The color the brightest light burns out to; few film prints reach pure white.
    pub white: [f32; 3],
    /// Color of the deepest shade on this film: an old print's black is green or brown.
    pub black: [f32; 3],
    /// A video camera: each color clips on its own at the brightest the sensor holds, so fire and sparks burn out from
    /// orange over yellow to white. Otherwise a film curve, which pulls bright color toward cream.
    pub video: bool,
    /// Video keeps color at half the picture's size and sharpens it: thin bright lines get faint green and pink edges.
    /// 0 for none.
    pub color_edges: f32,
}
impl Default for Response {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            glare: 1.0,
            glare_color: [1.0; 3],
            haze: 1.0,
            film: 0.0,
            white: [1.0; 3],
            black: [0.0; 3],
            video: false,
            color_edges: 0.0,
        }
    }
}

/// Brightness stays as it is; color goes to half size, is sharpened there, and comes back.
fn sharpen_color(out: &mut [u8], w: usize, h: usize, amount: f32) {
    let luma = |p: &[u8]| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
    let color: Vec<[f32; 3]> = out
        .chunks_exact(3)
        .map(|p| {
            let y = luma(p);
            [p[0] as f32 - y, p[1] as f32 - y, p[2] as f32 - y]
        })
        .collect();
    let (half, hw, hh) = shrink(&color, w, h, 2);
    // Not `blur`: that is for light, stops at zero and takes the outside for black.
    let sharp: Vec<[f32; 3]> = (0..half.len())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % hw, i / hw);
            let mut near = [0f32; 3];
            for v in 0..5 {
                for u in 0..5 {
                    let c = half[(y + v).saturating_sub(2).min(hh - 1) * hw + (x + u).saturating_sub(2).min(hw - 1)];
                    for k in 0..3 {
                        near[k] += c[k] / 25.0;
                    }
                }
            }
            std::array::from_fn(|k| half[i][k] + amount * (half[i][k] - near[k]))
        })
        .collect();
    for (i, p) in out.chunks_exact_mut(3).enumerate() {
        let (y, c) = (luma(p), bilinear(&sharp, hw, hh, ((i % w) as f32 + 0.5) / 2.0, ((i / w) as f32 + 0.5) / 2.0));
        for k in 0..3 {
            p[k] = (y + c[k] + 0.5) as u8;
        }
    }
}

/// Fixed review transform: exposure, lens halo from the sparks, filmic curve, sRGB.
pub fn display(img: &Image, exposure: f32) -> Vec<u8> {
    develop(img, &Response { exposure, ..Default::default() }, 0)
}
/// The picture a camera with this response makes.
pub fn develop(img: &Image, response: &Response, frame: i32) -> Vec<u8> {
    let Response { exposure, glare, glare_color, haze, film, white, black, video, color_edges } = *response;
    let (w, h) = (img.width, img.height);
    // A tight halo hugs each core; two faint wide ones carry the glare of the whole fan.
    let (mut small, sw, sh) = shrink(&img.fx, w * SS, h * SS, SS);
    // Whatever burns out the film glares too: fire, lamps, a sunlit bell.
    for (g, s) in small.iter_mut().zip(&img.set) {
        for c in 0..3 {
            g[c] += {
                let x = (exposure * s[c]).clamp(0.0, 20.0);
                x * x * x / (x * x + 2.25) / exposure
            };
        }
    }
    let tight = blur(&small, sw, sh, (h / 500).max(1));
    let (tiny, tw, th) = shrink(&small, sw, sh, 6);
    let mid = blur(&tiny, tw, th, (th / 60).max(1));
    let wide = blur(&tiny, tw, th, (th / 14).max(2));
    let broad = blur(&tiny, tw, th, (th / 5).max(3));
    // Light scattered so often inside the lens and the film that it covers the picture evenly.
    let even: [f32; 3] = std::array::from_fn(|c| tiny.iter().map(|p| p[c]).sum::<f32>() / tiny.len() as f32);
    // Curve per channel after pulling very bright color toward white, as film does.
    let curve = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    let srgb = |x: f32| if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    // Straight up to 0.8, then a short bend to 1.
    let clip = |x: f32| if x <= 0.8 { x } else { 1.0 - 0.2 * (-(x - 0.8) / 0.2).exp() };
    let linear = |x: f32| if x <= 0.040_45 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
    let (linear_white, fog) = (white.map(linear), black.map(linear));
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (u, v) = ((x as f32 + 0.5) / 6.0, (y as f32 + 0.5) / 6.0);
            let (m, g, b) =
                (bilinear(&mid, tw, th, u, v), bilinear(&wide, tw, th, u, v), bilinear(&broad, tw, th, u, v));
            // Less than one step of brightness, so smooth skies do not show bands.
            let grain = (52.982_919 * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract()).fract() - 0.5;
            // Film layers leak into each other, so bright orange burns out to cream, not lemon.
            const LEAK: f32 = 0.16;
            // Light that spreads far spreads mostly in the red layer, so the glow is warm whatever the fire's color.
            const WARM: [f32; 3] = [1.65, 0.90, 0.36];
            let veil = (0..3).map(|c| 1.4 * g[c] + b[c] + 0.2 * even[c]).sum::<f32>() / 3.0;
            let base: [f32; 3] = std::array::from_fn(|c| {
                img.set[i][c]
                    + glare
                        * (0.10 * tight[i][c]
                            + glare_color[c] * (0.07 * m[c] + 0.03 * (g[c] + b[c]))
                            + 0.03 * (haze - 1.0) * WARM[c] * veil)
            });
            if video {
                for c in 0..3 {
                    // The sensor sums the light of a whole pixel before it clips.
                    let fx = (0..SS * SS).map(|k| img.fx[(y * SS + k / SS) * w * SS + x * SS + k % SS][c]).sum::<f32>()
                        / (SS * SS) as f32;
                    out.push(
                        (srgb(fog[c] + (1.0 - fog[c]) * clip(exposure * (base[c] + fx)) * linear_white[c]) * 255.0
                            + 0.5
                            + grain) as u8,
                    );
                }
                continue;
            }
            let (mut sum, mut burnt) = ([0f32; 3], 0f32);
            for sy in 0..SS {
                for sx in 0..SS {
                    let fx = img.fx[(y * SS + sy) * w * SS + x * SS + sx];
                    let v: [f32; 3] = std::array::from_fn(|c| exposure * (base[c] + fx[c]));
                    let mean = (v[0] + v[1] + v[2]) / 3.0;
                    burnt += (mean / (mean + 1.0)).powi(3);
                    for c in 0..3 {
                        sum[c] += curve(v[c] + LEAK * (mean - v[c]));
                    }
                }
            }
            let mean = sum.iter().sum::<f32>() / 3.0;
            for ((s, white), fog) in sum.into_iter().zip(linear_white).zip(fog) {
                // Undo the leak where nothing burnt out.
                let s = ((mean + (s - mean) / (1.0 - LEAK)) / (SS * SS) as f32).clamp(0.0, 1.0)
                    * (1.0 + burnt / (SS * SS) as f32 * (white - 1.0));
                let s = fog + (1.0 - fog) * s;
                out.push((srgb(s) * 255.0 + 0.5 + grain) as u8);
            }
        }
    }
    if color_edges > 0.0 {
        sharpen_color(&mut out, w, h, color_edges);
    }
    if film > 0.0 {
        finish(&mut out, w, h, film, frame);
    }
    out
}

/// A film print: slightly soft, with grain a pixel or two wide that shows most in the middle tones.
fn finish(rgb: &mut [u8], w: usize, h: usize, film: f32, frame: i32) {
    // Sized for a picture 1080 lines high.
    let spread = 0.24 * film * (h as f32 / 1080.0).min(1.0);
    let k = [spread, 1.0 - 2.0 * spread, spread];
    let src = rgb.to_vec();
    let name = rng::hash_name("grain");
    let speck = |x: usize, y: usize, c: u64| {
        rng::uniform_by(((frame as u64) << 40) ^ ((y as u64) << 20) ^ (x as u64) ^ (c << 60), name) as f32 - 0.5
    };
    rgb.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            // Mostly shared by the three layers, a little of each its own.
            let g = |c| {
                0.25 * (speck(x / 2, y / 2, c)
                    + speck(x.div_ceil(2), y / 2, c)
                    + speck(x / 2, y.div_ceil(2), c)
                    + speck(x, y, c + 4))
            };
            let shared = g(0);
            for c in 0..3 {
                let mut v = 0.0;
                for (j, kj) in k.iter().enumerate() {
                    for (i, ki) in k.iter().enumerate() {
                        let (yy, xx) = ((y + j).clamp(1, h) - 1, (x + i).clamp(1, w) - 1);
                        v += kj * ki * src[(yy * w + xx) * 3 + c] as f32;
                    }
                }
                let tone = v / 255.0;
                row[x * 3 + c] = (v
                    + 13.0 * film * (0.25 + tone * (1.0 - tone) * 3.0) * (0.8 * shared + 0.3 * g(c as u64 + 1))
                    + 0.5)
                    .clamp(0.0, 255.0) as u8;
            }
        }
    });
}

/// Three box passes, close to a Gaussian. Both directions walk memory in row order.
fn blur(src: &[[f32; 3]], w: usize, h: usize, r: usize) -> Vec<[f32; 3]> {
    let (mut a, mut b) = (src.to_vec(), vec![[0f32; 3]; w * h]);
    let norm = 1.0 / (2 * r + 1) as f32;
    let step = |sum: &mut [f32; 3], x: &[f32; 3], k: f32| {
        for c in 0..3 {
            sum[c] += x[c] * k;
        }
    };
    for _ in 0..3 {
        for (from, to) in a.chunks_exact(w).zip(b.chunks_exact_mut(w)) {
            let mut sum = [0f32; 3];
            for x in &from[..(r + 1).min(w)] {
                step(&mut sum, x, norm);
            }
            for i in 0..w {
                to[i] = sum;
                if i + r + 1 < w {
                    step(&mut sum, &from[i + r + 1], norm);
                }
                if i >= r {
                    step(&mut sum, &from[i - r], -norm);
                }
            }
        }
        let mut sums = vec![[0f32; 3]; w];
        for y in 0..(r + 1).min(h) {
            for (s, x) in sums.iter_mut().zip(&b[y * w..]) {
                step(s, x, norm);
            }
        }
        for y in 0..h {
            a[y * w..(y + 1) * w].copy_from_slice(&sums);
            if y + r + 1 < h {
                for (s, x) in sums.iter_mut().zip(&b[(y + r + 1) * w..]) {
                    step(s, x, norm);
                }
            }
            if y >= r {
                for (s, x) in sums.iter_mut().zip(&b[(y - r) * w..]) {
                    step(s, x, -norm);
                }
            }
        }
    }
    // Running sums can leave a hair below zero.
    for x in a.iter_mut().flatten() {
        *x = x.max(0.0);
    }
    a
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    /// Two independent implementations must agree on direct light.
    #[test]
    fn gpu_matches_cpu_direct_light() {
        let mut scene = Scene::parse(include_str!("../../shots/grinder/scene.json")).unwrap();
        scene.ambient = [0.0; 3];
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let s = Settings {
            width: 160,
            height: 90,
            samples: 256,
            shutter: [0.0, 0.0],
            bounces: 0,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let cpu = render(&scene, clock, &scene.cameras[0], &[], 1030, &s, 0.375);
        let (gpu, depth) =
            gpu::Gpu::new(&scene).unwrap().render(&scene, clock, &scene.cameras[0], &[], 1030, Layer::All, &s).unwrap();
        let mean = |v: &[[f32; 3]]| v.iter().flatten().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        let (a, b) = (mean(&cpu.set), mean(&gpu));
        assert!((a / b - 1.0).abs() < 0.01, "cpu {a} gpu {b}");
        let off = cpu.set.iter().zip(&gpu).map(|(x, y)| (x[1] - y[1]).abs() as f64).sum::<f64>() / cpu.set.len() as f64;
        let g = gpu.iter().map(|x| x[1] as f64).sum::<f64>() / gpu.len() as f64;
        assert!(off / g < 0.03, "mean pixel difference {}", off / g);
        let i = 80 * 160 + 80;
        assert!((cpu.depth[i] / depth[i] - 1.0).abs() < 0.05, "{} {}", cpu.depth[i], depth[i]);
    }

    /// Black cloth before a lamp is gray by what passes between its threads, and its sheen is brightest where it is
    /// seen at a flat angle, the same on both renderers.
    #[test]
    fn cloth_shimmers_and_lets_light_between_its_threads() {
        // Sheets of cloth side by side, 100 m apart, each with a camera 4 m before it and a lamp: its material, how far
        // it is turned.
        let see = |list: &[(&str, f64)], lamp: [f64; 3]| -> Vec<[f32; 2]> {
            let all = |f: &dyn Fn(usize, f64, &str, f64) -> String| {
                list.iter()
                    .enumerate()
                    .map(|(i, (m, turned))| f(i, 100.0 * i as f64, m, *turned))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],"materials":{{{}}},"objects":[{}],"cameras":[{}],"lights":[{}]}}"#,
                all(&|i, _, m, _| format!(r#""m{i}":{{"base_color":[0,0,0],"roughness":1,"metallic":0{m}}}"#)),
                all(&|i, x, _, turned| { let (c, s) = (0.8 * turned.cos(), 0.8 * turned.sin());
                    format!(r#"{{"path":"/Set/Cloth{i}","material":"m{i}","points":[[{0},{1},-1],[{c},{s},-1],[{c},{s},1],[{0},{1},1]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[{x},4,0],"q":[0,0,0,1]}}]}}"#, -c, -s) }),
                all(&|i, x, _, _| format!(r#"{{"path":"/Set/Camera{i}","vfov_rad":0.02,"poses":[{{"p":[{x},0,0],"q":[0.7071067811865476,0,0,0.7071067811865476]}}]}}"#)),
                all(&|i, x, _, _| format!(r#"{{"path":"/Set/Lamp{i}","position":[{},{},{}],"color":[1,1,1],"power_w":1000,"radius_m":0.01}}"#, x + lamp[0], lamp[1], lamp[2])))).unwrap();
            let s = Settings {
                width: 8,
                height: 8,
                samples: 512,
                shutter: [0.0, 0.0],
                bounces: 0,
                slices: 1,
                clamp: 1e9,
                denoise: false,
            };
            let (clock, gpu) = (Clock { fps: scene.fps, start: 1 }, gpu::Gpu::new(&scene).unwrap());
            let mean = |p: &[[f32; 3]]| p.iter().map(|x| x[1]).sum::<f32>() / p.len() as f32;
            scene
                .cameras
                .iter()
                .map(|c| {
                    [
                        mean(&gpu.render(&scene, clock, c, &[], 1, Layer::All, &s).unwrap().0),
                        mean(&render(&scene, clock, c, &[], 1, &s, 0.4).set),
                    ]
                })
                .collect()
        };
        let behind = see(&[(r#","thin":0.5"#, 0.0), (r#","thin":0.5,"weave":0.1"#, 0.0)], [0.0, 8.0, 0.0]);
        // 1000 W from 4 m, half of it let through, a tenth of that undyed.
        let due = (1000.0 / (4.0 * std::f64::consts::PI) / 16.0 * 0.05 / std::f64::consts::PI) as f32;
        assert!(behind[0][0] < 0.02 * due && (behind[1][0] / due - 1.0).abs() < 0.15, "{behind:?}, not {due}");
        let sheen = r#","sheen":[1,1,1],"sheen_roughness":0.4"#;
        let front = see(&[(sheen, 0.0), ("", 0.0), (sheen, 1.2), ("", 1.2)], [0.0, 0.0, 0.5]);
        for [gpu, cpu] in &front {
            assert!((gpu / cpu - 1.0).abs() < 0.03, "{front:?}");
        }
        let (square, flat) = (front[0][0] - front[1][0], front[2][0] - front[3][0]);
        assert!(square >= 0.0 && flat > 5.0 * square.max(1e-6), "{front:?}");
    }

    /// Footage on a sheet shows up exactly where it was filmed, through a shifted lens too, and casts no shadow.
    #[test]
    fn plate_lands_where_it_was_filmed() {
        let file = std::env::temp_dir().join(format!("stoked-plate-{}.png", std::process::id()));
        // Left half red, right half green, top half twice as bright.
        let (w, h) = (64u32, 32u32);
        let raw: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v: u16 = if i / w < h / 2 { 16384 } else { 8192 };
                let [r, g] = if i % w < w / 2 { [v, 0] } else { [0, v] };
                [r, g, 0].map(u16::to_be_bytes).concat()
            })
            .collect();
        let mut e = png::Encoder::new(std::fs::File::create(&file).unwrap(), w, h);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Sixteen);
        e.write_header().unwrap().write_image_data(&raw).unwrap();
        let pose = r#"{"p":[0,0,2],"q":[0.7071067811865476,0,0,0.7071067811865476]}"#; // looks along +Y
        let sheet = r#""triangles":[[0,1,2],[0,2,3]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]"#;
        let text = format!(
            r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],
            "plate":{{"image":{:?},"p":[0,0,2],"q":[0.7071067811865476,0,0,0.7071067811865476],"tan":[1.0,0.5],"center":[0,0]}},
            "materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true}},"floor":{{"base_color":[1,1,1],"roughness":1,"metallic":0}}}},
            "objects":[{{"path":"/Set/Sheet","material":"m","points":[[-60,50,-60],[60,50,-60],[60,50,60],[-60,50,60]],{sheet}}},
                       {{"path":"/Set/Floor","material":"floor","points":[[-60,1,0],[60,1,0],[60,49,0],[-60,49,0]],{sheet}}}],
            "cameras":[{{"path":"/Set/A","vfov_rad":0.4,"poses":[{pose}]}},{{"path":"/Set/B","vfov_rad":0.4,"shift":[0.5,0.5],"poses":[{pose}]}}],
            "lights":[{{"path":"/Set/Sun","position":[0,2000,500],"color":[1,1,1],"power_w":50000000,"radius_m":1}}]}}"#,
            file.display().to_string()
        );
        let scene = Scene::parse(&text).unwrap();
        let clock = Clock { fps: scene.fps, start: 1 };
        let s = Settings {
            width: 80,
            height: 80,
            samples: 16,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let gpu = gpu::Gpu::new(&scene).unwrap();
        let see = |c: usize| gpu.render(&scene, clock, &scene.cameras[c], &[], 1, Layer::All, &s).unwrap().0;
        let (plain, shifted) = (see(0), see(1));
        std::fs::remove_file(&file).unwrap();
        let near = |a: [f32; 3], b: [f32; 3]| {
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.02), "{a:?} is not {b:?}")
        };
        let at = |p: &[[f32; 3]], x: usize, y: usize| p[y * 80 + x];
        near(at(&plain, 20, 20), [2.0, 0.0, 0.0]);
        near(at(&plain, 60, 20), [0.0, 2.0, 0.0]);
        // Half a half picture right and up: the middle has moved to a quarter from the left and from the bottom.
        near(at(&shifted, 15, 30), [2.0, 0.0, 0.0]);
        near(at(&shifted, 25, 30), [0.0, 2.0, 0.0]);
        let view = View { camera: &scene.cameras[1], clock, tan: 0.2f64.tan(), w: 80.0, h: 80.0 };
        let (x, y, _) = view.project(0.0, DVec3::new(0.0, 50.0, 2.0)).unwrap();
        assert!((x - 20.0).abs() < 1e-6 && (y - 60.0).abs() < 1e-6, "{x} {y}");
        // The lamp stands behind the sheet, and still lights the floor.
        let floor = at(&plain, 20, 78);
        assert!(floor[0] > 0.01, "{floor:?}");
    }

    /// A backdrop just as large as the picture, with a far brighter sky behind it: no pixel at the rim may see past its
    /// edge.
    #[test]
    fn nothing_shows_past_the_edge_of_a_backdrop() {
        let file = std::env::temp_dir().join(format!("stoked-rim-{}.png", std::process::id()));
        let mut e = png::Encoder::new(std::fs::File::create(&file).unwrap(), 8, 8);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Sixteen);
        e.write_header()
            .unwrap()
            .write_image_data(&vec![4096u16; 8 * 8 * 3].iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>())
            .unwrap();
        let q = "[0.7071067811865476,0,0,0.7071067811865476]";
        // 90 degrees wide, ten meters away: twenty meters each way.
        let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[5,5,5],"plate":{{"image":{:?},"p":[0,0,0],"q":{q},"tan":[1,1],"center":[0,0]}},
            "materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true}}}},
            "objects":[{{"path":"/Set/Backdrop","material":"m","points":[[-10,10,-10],[10,10,-10],[10,10,10],[-10,10,10]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}],"ghost":true}}],
            "cameras":[{{"path":"/Set/A","vfov_rad":1.5707963267948966,"poses":[{{"p":[0,0,0],"q":{q}}}]}}],"lights":[]}}"#, file.display().to_string())).unwrap();
        let s = Settings {
            width: 40,
            height: 40,
            samples: 32,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let seen = gpu::Gpu::new(&scene)
            .unwrap()
            .render(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], 1, Layer::All, &s)
            .unwrap()
            .0;
        std::fs::remove_file(&file).unwrap();
        for (i, p) in seen.iter().enumerate() {
            assert!(p.iter().all(|x| (x - 0.5).abs() < 0.03), "pixel {} {}: {p:?}", i % 40, i / 40);
        }
    }

    /// A cut-out with soft edges at its own place in the scene: a plate with alpha hides what is behind it as much as
    /// it covers, near things and sky alike.
    #[test]
    fn footage_with_alpha_covers_in_part() {
        let file = std::env::temp_dir().join(format!("stoked-cut-{}.png", std::process::id()));
        // Four stripes that cover all, three quarters, a quarter and nothing, each of light 2.
        let raw: Vec<u8> = (0..64 * 32u32)
            .flat_map(|i| {
                [16384u16, 0, 0, [65535, 49151, 16384, 0][(i % 64 / 16) as usize]].map(u16::to_be_bytes).concat()
            })
            .collect();
        let mut e = png::Encoder::new(std::fs::File::create(&file).unwrap(), 64, 32);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Sixteen);
        e.write_header().unwrap().write_image_data(&raw).unwrap();
        let sheet = |name: &str, m: &str, y: f64, low: f64| {
            format!(
                r#"{{"path":"/Set/{name}","material":"{m}","points":[[-60,{y},{low}],[60,{y},{low}],[60,{y},60],[-60,{y},60]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}"#
            )
        };
        let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,1,0],"zenith":[0,1,0],
            "plate":{{"image":{:?},"p":[0,0,2],"q":[0.7071067811865476,0,0,0.7071067811865476],"tan":[0.2,0.2],"center":[0,0]}},
            "materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true}},"black":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
            "objects":[{},{}],"cameras":[{{"path":"/Set/A","vfov_rad":0.39479111969976155,"poses":[{{"p":[0,0,2],"q":[0.7071067811865476,0,0,0.7071067811865476]}}]}}],"lights":[]}}"#, file.display().to_string(), sheet("Cut", "m", 20.0, -60.0), sheet("Wall", "black", 30.0, 2.0))).unwrap();
        let s = Settings {
            width: 64,
            height: 64,
            samples: 256,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let p = gpu::Gpu::new(&scene)
            .unwrap()
            .render(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], 1, Layer::All, &s)
            .unwrap()
            .0;
        std::fs::remove_file(&file).unwrap();
        for (k, cover) in [1.0f32, 0.75, 0.25, 0.0].into_iter().enumerate() {
            let mean = |y0: usize, c: usize| {
                (y0..y0 + 8)
                    .flat_map(|y| (16 * k + 5..16 * k + 11).map(move |x| (x, y)))
                    .map(|(x, y)| p[y * 64 + x][c])
                    .sum::<f32>()
                    / 48.0
            };
            let (wall, sky) = ([mean(8, 0), mean(8, 1)], [mean(48, 0), mean(48, 1)]);
            for (got, want) in [(wall[0], 2.0 * cover), (sky[0], 2.0 * cover), (wall[1], 0.0), (sky[1], 1.0 - cover)] {
                assert!((got - want).abs() < 0.06, "cover {cover}: before the wall {wall:?}, before the sky {sky:?}");
            }
        }
    }

    /// A picture for each frame lies pixel on pixel, and what stands for things in it takes our shadows but not its
    /// own.
    #[test]
    fn film_of_each_frame_takes_our_shadows() {
        let dir = std::env::temp_dir().join(format!("stoked-film-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in 1..=2u32 {
            // Fine stripes that any blur would mix, brighter in frame 2.
            let raw: Vec<u8> = (0..80 * 80u32)
                .flat_map(|i| {
                    let v = if i % 80 % 2 == 0 { 2000 * f as u16 } else { 6000 * f as u16 };
                    [v, v, v].map(u16::to_be_bytes).concat()
                })
                .collect();
            let mut e = png::Encoder::new(std::fs::File::create(dir.join(format!("{f:04}.png"))).unwrap(), 80, 80);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Sixteen);
            e.write_header().unwrap().write_image_data(&raw).unwrap();
        }
        // Looking down on a ground with two posts under a lamp straight above: one stands in the film, one is ours.
        let roof = |name: &str, m: &str, x: f64| {
            format!(
                r#"{{"path":"/Set/{name}","material":"{m}","points":[[{a},-1,3],[{b},-1,3],[{b},1,3],[{a},1,3]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}"#,
                a = x - 1.0,
                b = x + 1.0
            )
        };
        let text = |posts: &str| {
            format!(
                r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,2],"ambient":[0.02,0.02,0.02],
            "plate":{{"image":{:?},"p":[0,0,20],"q":[0,0,0,1],"tan":[0.2,0.2],"center":[0,0],"own":true}},
            "materials":{{"film":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true,"shaded":true}},"ours":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
            "objects":[{{"path":"/Set/Ground","material":"film","points":[[-60,-60,0],[60,-60,0],[60,60,0],[-60,60,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}{posts}],
            "cameras":[{{"path":"/Set/A","vfov_rad":{},"poses":[{{"p":[0,0,20],"q":[0,0,0,1]}}]}}],
            "lights":[{{"path":"/Set/Lamp","position":[0,1000,1000],"color":[1,1,1],"power_w":50000000,"radius_m":1}}]}}"#,
                dir.join("####.png").display().to_string(),
                2.0 * 0.2f64.atan()
            )
        };
        let see = |posts: String, frame: i32| {
            let scene = Scene::parse(&text(&posts)).unwrap();
            let clock = Clock { fps: scene.fps, start: 1 };
            let s = Settings {
                width: 80,
                height: 80,
                samples: 64,
                shutter: [0.0, 0.0],
                bounces: 1,
                slices: 1,
                clamp: 1e9,
                denoise: false,
            };
            gpu::Gpu::new(&scene)
                .unwrap()
                .render(&scene, clock, &scene.cameras[0], &[], frame, Layer::All, &s)
                .unwrap()
                .0
        };
        for f in 1..=2 {
            let p = see(String::new(), f);
            for x in 30..34 {
                let right = if x % 2 == 0 { 2000.0 } else { 6000.0 } * f as f32 / 8192.0;
                assert!(
                    (p[40 * 80 + x][0] / right - 1.0).abs() < 0.01,
                    "frame {f}: {} is not {right}",
                    p[40 * 80 + x][0]
                );
            }
        }
        // The lamp stands at 45 degrees, so the shadows fall 3 m toward the bottom of the picture: 10 pixels a meter.
        let p = see(format!(",{},{}", roof("Theirs", "film", -2.0), roof("Ours", "ours", 2.0)), 1);
        let row = 40 + 30;
        let (theirs, open, ours) = (p[row * 80 + 20][0], p[row * 80 + 40][0], p[row * 80 + 60][0]);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!((theirs / open - 1.0).abs() < 0.03, "the film's own shadow was cast again: {theirs} beside {open}");
        assert!(ours < open * 0.2, "ours casts no shadow on the film: {ours} beside {open}");
    }

    /// Black-body light: a spark 300 K cooler is a fifth as bright, one 800 K cooler all but gone, and hotter means
    /// less red.
    #[test]
    fn sparks_go_out_rather_than_fade_to_red() {
        let y = |k: f64| {
            let c = glow(k);
            0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
        };
        let hot = y(2300.0);
        assert!(
            (0.17..0.26).contains(&(y(2000.0) / hot))
                && (0.03..0.09).contains(&(y(1800.0) / hot))
                && y(1500.0) / hot < 0.008,
            "{} {} {}",
            y(2000.0) / hot,
            y(1800.0) / hot,
            y(1500.0) / hot
        );
        let c = glow(2300.0);
        assert!(c.x > 1.4 * c.y && c.y > 2.0 * c.z && glow(1800.0).y / glow(1800.0).x < c.y / c.x);
    }

    /// A spark far thinner than a pixel must give the same light at every size of picture, whichever way it flies.
    #[test]
    fn a_streak_keeps_its_light_at_any_resolution() {
        use stoked_sim::{Birth, Drag, Heat, Sample};
        let scene = Scene::parse(include_str!("../../shots/grinder/scene.json")).unwrap();
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let (cam, t) = (&scene.cameras[0], clock.seconds(1030.0));
        let pose = cam.pose(&clock, t);
        let sum = |h: usize, turn: f64, speed: f64| {
            let v = pose.q * DVec3::new(turn.cos(), turn.sin(), 0.0) * speed;
            let p = pose.point(DVec3::new(0.0, 0.0, -2.0));
            let birth = Birth {
                id: 3,
                time: t - 0.05,
                position: p - v * 0.05,
                velocity: v,
                life: 0.5,
                radius: 15e-6,
                drag: Drag::NONE,
                restitution: 0.0,
                friction: 0.0,
                gain: 1.0,
                tint: DVec3::ONE,
                carbon: 0.0,
                cast: 1.0,
                heat: Heat { start: 2200.0, peak: 2200.0, rise: 1.0, burn: 1.0, cool: 1.0, wobble: 0.0 },
            };
            let path =
                [t - 0.05, t + 0.45].map(|at| Sample { time: at, position: p + v * (at - t), velocity: v }).to_vec();
            let track = Track { path, birth, contacts: vec![], resting: false, unresolved: false };
            let w = h * 16 / 9;
            let s = Settings {
                width: w,
                height: h,
                samples: 1,
                shutter: [-0.05, 0.05],
                bounces: 0,
                slices: 1,
                clamp: 1e9,
                denoise: false,
            };
            let fx = streaks(clock, cam, &[track], 1030, &s, 0.4, &vec![f32::INFINITY; w * h]);
            // Light per share of the picture.
            fx.iter().map(|p| p[1] as f64).sum::<f64>() / fx.len() as f64
        };
        let one = sum(270, 0.0, 20.0);
        assert!(one > 0.0);
        for (h, turn, speed) in [(540, 0.0, 20.0), (1080, 0.7, 20.0), (540, 1.5, 5.0), (1080, 0.3, 0.01)] {
            let got = sum(h, turn, speed);
            assert!((got / one - 1.0).abs() < 0.04, "{h} lines, {speed} m/s: {}", got / one);
        }
    }

    /// The processor's renderer shows footage, and lights it with sparks, as the GPU does.
    #[test]
    fn footage_catches_spark_light_on_both_renderers() {
        use stoked_sim::{Birth, Drag, Heat, Sample};
        let dir = std::env::temp_dir().join(format!("stoked-moving-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (frame, v) in [(1, 800u16), (2, 1600)] {
            let mut e = png::Encoder::new(std::fs::File::create(dir.join(format!("p{frame:04}.png"))).unwrap(), 8, 8);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Sixteen);
            e.write_header()
                .unwrap()
                .write_image_data(&(0..8 * 8 * 3).flat_map(|_| v.to_be_bytes()).collect::<Vec<u8>>())
                .unwrap();
        }
        let q = "[0.7071067811865476,0,0,0.7071067811865476]";
        let text = format!(
            r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,2],"ambient":[0,0,0],"plate":{{"image":{:?},"p":[0,0,0],"q":{q},"tan":[0.5,0.5],"center":[0,0]}},
            "materials":{{"m":{{"base_color":[2,2,2],"roughness":1,"metallic":0,"plate":true,"shine":[1,0,3]}}}},
            "objects":[{{"path":"/Set/Sheet","material":"m","points":[[-9,2,-9],[9,2,-9],[9,2,9],[-9,2,9]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
            "cameras":[{{"path":"/Set/A","vfov_rad":0.9272952180016122,"poses":[{{"p":[0,0,0],"q":{q}}}]}}],"lights":[]}}"#,
            dir.join("p####.png").display().to_string()
        );
        let scene = Scene::parse(&text).unwrap();
        let clock = Clock { fps: scene.fps, start: 1 };
        let birth = Birth {
            id: 1,
            time: 0.0,
            position: DVec3::new(0.0, 1.5, 0.0),
            velocity: DVec3::ZERO,
            life: 1.0,
            radius: 1e-3,
            drag: Drag::NONE,
            restitution: 0.0,
            friction: 0.0,
            gain: 30.0,
            tint: DVec3::ONE,
            carbon: 0.0,
            cast: 1.0,
            heat: Heat { start: 2300.0, peak: 2300.0, rise: 1.0, burn: 1.0, cool: 1.0, wobble: 0.0 },
        };
        let path = [0.0, 1.0].map(|time| Sample { time, position: birth.position, velocity: DVec3::ZERO }).to_vec();
        let spark = [Track { birth, path, contacts: vec![], resting: false, unresolved: false }];
        let s = Settings {
            width: 32,
            height: 32,
            samples: 64,
            shutter: [0.0, 0.2],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let gpu = gpu::Gpu::new(&scene).unwrap();
        let mean = |v: &[[f32; 3]]| [0, 1, 2].map(|c| v.iter().map(|p| p[c] as f64).sum::<f64>() / v.len() as f64);
        for (frame, light) in [(1, 800.0), (2, 1600.0)] {
            let light = light / 65535.0 * 8.0;
            let dark = mean(&gpu.render(&scene, clock, &scene.cameras[0], &[], frame, Layer::All, &s).unwrap().0);
            assert!(dark.iter().all(|x| (x / light - 1.0).abs() < 0.01), "frame {frame}: {dark:?} is not {light}");
            let a = mean(&render(&scene, clock, &scene.cameras[0], &spark, frame, &s, 0.375).set);
            let b = mean(&gpu.render(&scene, clock, &scene.cameras[0], &spark, frame, Layer::All, &s).unwrap().0);
            for c in 0..3 {
                assert!(
                    a[c] > 1.2 * dark[c] && (a[c] / b[c] - 1.0).abs() < 0.05,
                    "frame {frame}: cpu {a:?} gpu {b:?} dark {dark:?}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A video camera burns out hot metal from orange over yellow to near white, and gives back what is not burnt out
    /// unchanged.
    #[test]
    fn video_clips_each_color_on_its_own() {
        let shown = |light: [f32; 3]| {
            let image = Image {
                width: 8,
                height: 8,
                set: vec![light; 64],
                fx: vec![[0.0; 3]; 64 * SS * SS],
                depth: vec![1.0; 64],
            };
            let out = develop(&image, &Response { video: true, glare: 0.0, ..Default::default() }, 0);
            [0, 1, 2].map(|c| out.chunks_exact(3).map(|p| p[c] as f64).sum::<f64>() / 64.0)
        };
        // sRGB of 0.18 is 117.6 of 255.
        assert!(shown([0.18; 3]).iter().all(|x| (x - 117.6).abs() < 1.0), "{:?}", shown([0.18; 3]));
        let hot = glow(2200.0) / glow(2200.0).y;
        let at = |k: f64| shown((hot * k).as_vec3().to_array());
        let (orange, yellow, white) = (at(0.3), at(1.2), at(12.0));
        assert!(orange[0] > 1.25 * orange[1] && orange[1] > 1.4 * orange[2], "{orange:?}");
        assert!(yellow[0] > 250.0 && yellow[1] > 235.0 && yellow[2] < 200.0, "{yellow:?}");
        assert!(white.iter().all(|x| *x > 235.0), "{white:?}");
    }

    /// Sharpened color rings green beside a thin orange line, and leaves brightness and even areas alone.
    #[test]
    fn sharpened_color_puts_green_edges_on_thin_lines() {
        let mut image = Image {
            width: 32,
            height: 32,
            set: vec![[0.06, 0.1, 0.3]; 1024],
            fx: vec![[0.0; 3]; 1024 * SS * SS],
            depth: vec![1.0; 1024],
        };
        for y in 0..32 {
            for x in 15..17 {
                image.set[y * 32 + x] = [1.6, 0.5, 0.15];
            }
        }
        let shown =
            |color_edges| develop(&image, &Response { video: true, glare: 0.0, color_edges, ..Default::default() }, 0);
        let (plain, edged) = (shown(0.0), shown(1.2));
        let green = |out: &[u8]| (16 * 32..17 * 32).map(|i| out[i * 3 + 1] as i32 - out[i * 3] as i32).max().unwrap();
        assert!(green(&edged) >= green(&plain) + 5, "{} {}", green(&plain), green(&edged));
        assert!((0..3).all(|c| plain[16 * 96 + 6 + c].abs_diff(edged[16 * 96 + 6 + c]) <= 1));
    }

    /// The split that lets takes share set lighting must not change the picture.
    #[test]
    fn layers_add_up() {
        use stoked_sim::{Birth, Sample};
        let scene = Scene::parse(include_str!("../../shots/grinder/scene.json")).unwrap();
        let clock = Clock { fps: scene.fps, start: scene.frames[0] };
        let t = clock.seconds(1030.0);
        let tracks: Vec<Track> = (0..40)
            .map(|i| {
                let (p, v) = (DVec3::new(0.3 + 0.03 * i as f64, -0.2, 0.7), DVec3::X * 5.0);
                let birth = Birth {
                    id: i,
                    time: t - 0.05,
                    position: p,
                    velocity: v,
                    life: 0.5,
                    radius: 0.0003,
                    drag: stoked_sim::Drag::NONE,
                    restitution: 0.0,
                    friction: 0.0,
                    gain: 3.0,
                    tint: DVec3::ONE,
                    carbon: 0.0,
                    cast: 1.0,
                    heat: stoked_sim::Heat {
                        start: 2200.0,
                        peak: 2200.0,
                        rise: 1.0,
                        burn: 1.0,
                        cool: 1.0,
                        wobble: 0.0,
                    },
                };
                Track {
                    path: vec![
                        Sample { time: t - 0.05, position: p, velocity: v },
                        Sample { time: t + 0.45, position: p + v * 0.5, velocity: v },
                    ],
                    birth,
                    contacts: vec![],
                    resting: false,
                    unresolved: false,
                }
            })
            .collect();
        let s = Settings {
            width: 160,
            height: 90,
            samples: 512,
            shutter: [-0.25, 0.25],
            bounces: 2,
            slices: 4,
            clamp: 1e9,
            denoise: false,
        };
        let g = gpu::Gpu::new(&scene).unwrap();
        let draw = |l| g.render(&scene, clock, &scene.cameras[0], &tracks, 1030, l, &s).unwrap().0;
        let (all, set, sparks) = (draw(Layer::All), draw(Layer::Set), draw(Layer::Sparks));
        let mean = |v: &[[f32; 3]]| v.iter().flatten().map(|x| *x as f64).sum::<f64>();
        assert!(mean(&sparks) > 0.05 * mean(&set), "sparks must matter in this test");
        assert!(
            ((mean(&set) + mean(&sparks)) / mean(&all) - 1.0).abs() < 0.01,
            "{} + {} vs {}",
            mean(&set),
            mean(&sparks),
            mean(&all)
        );
    }

    /// A wall in front of a box of clean air, and of one with smoke far behind the wall, looks as it does with the
    /// box out of view: as smooth, and without a line where the box ends.
    #[test]
    fn a_wall_before_the_smoke_looks_the_same() {
        // Lit by the sky alone, so that a few samples are noisy. The box covers the left two thirds of the view.
        let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.4,0.4,0.4],
            "materials":{"m":{"base_color":[0.6,0.5,0.4],"roughness":0.8,"metallic":0}},
            "objects":[{"path":"/Set/Wall","material":"m","points":[[-20,10,-20],[20,10,-20],[-20,10,20],[20,10,20]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]},
                {"path":"/Set/Floor","material":"m","points":[[-20,-9,-3],[20,-9,-3],[-20,10,-3],[20,10,-3]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
            "cameras":[{"path":"/Set/Camera","vfov_rad":0.7,"poses":[{"p":[0,0,0],"q":[0.7071067811865476,0,0,0.7071067811865476]}]}],"lights":[]}"#).unwrap();
        let (clock, gpu) = (Clock { fps: scene.fps, start: 1 }, gpu::Gpu::new(&scene).unwrap());
        let s = Settings {
            width: 160,
            height: 90,
            samples: 16,
            shutter: [0.0, 0.0],
            bounces: 3,
            slices: 1,
            clamp: 1e9,
            denoise: true,
        };
        // Any smoke at all changes the random numbers, so the picture to compare with has a box as well, behind the
        // camera.
        let look = |density: f32, y: f64| {
            let n = 16;
            let grid = stoked_sim::gas::Grid { n: [n; 3], h: 1.0, origin: DVec3::new(-12.0, y, -8.0) };
            let smoke = Smoke {
                curds: None,
                grid,
                look: SmokeLook { phase: 0.2, light: Default::default() },
                bits: vec![],
                cells: vec![
                    [half::f16::from_f32(density), half::f16::ZERO, half::f16::ZERO, half::f16::ZERO];
                    n * n * n
                ]
                .into(),
                color: vec![[200; 4]; n * n * n].into(),
            };
            gpu.render_smoke(&scene, clock, &scene.cameras[0], &[], &[smoke], 1, &s).unwrap().0
        };
        let bare = look(0.0, -60.0);
        for density in [0.0, 2.0] {
            let worst = look(density, 14.0)
                .iter()
                .zip(&bare)
                .enumerate()
                .map(|(i, (a, b))| ((a[1] / b[1] - 1.0).abs(), i % 160, i / 160))
                .fold((0.0, 0, 0), |a, b| if b.0 > a.0 { b } else { a });
            assert!(
                worst.0 < 0.02,
                "with smoke of density {density} the wall is off by {} at {} {}",
                worst.0,
                worst.1,
                worst.2
            );
        }
    }

    /// The black of a print is what unlit parts show, and it leaves the brightest light alone.
    #[test]
    fn film_black_lifts_only_the_dark() {
        let show = |v: f32, black| {
            develop(
                &Image {
                    width: 8,
                    height: 8,
                    set: vec![[v; 3]; 64],
                    fx: vec![[0.0; 3]; 64 * SS * SS],
                    depth: vec![1.0; 64],
                },
                &Response { glare: 0.0, black, ..Default::default() },
                0,
            )[..3]
                .to_vec()
        };
        let print = [0.0, 0.2, 0.1];
        let dark = show(0.0, print);
        assert!(dark[0] == 0 && dark[1].abs_diff(51) <= 1 && dark[2].abs_diff(26) <= 1, "{dark:?}");
        assert!(show(1000.0, print).iter().zip(show(1000.0, [0.0; 3])).all(|(a, b)| a.abs_diff(b) <= 1));
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod cloud_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod fire_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod followed_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod road_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod snow_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod together_tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod wet_tests;
