//! Clouds lit by our formula beside the same clouds with every bounce of light followed.
use crate::*;
use glam::DVec3;

const N: usize = 72;
const H: f32 = 0.25;
const SIZE: f32 = N as f32 * H;
/// Pixels along a side of the picture, how much it sees, and from how far.
const W: usize = 72;
const TAN: f32 = 0.16;
const BACK: f32 = 60.0;
/// Extinction inside, per meter.
const THICK: f32 = 4.0;

type Picture = Vec<Option<f32>>;
#[derive(Clone, Copy)]
enum Light {
    Sky,
    Sun([f32; 3]),
}

/// A dome covered in balls 1.2 to 3.6 m wide.
///
/// What its cells hold, the most of it, and the share of light that goes on forward at each bounce.
struct Cloud(Vec<f32>, f32, f32);
impl Cloud {
    fn new() -> Self {
        Self::thick(THICK)
    }
    fn thick(most: f32) -> Self {
        let mut seed = 7u32;
        let mut dice = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let mut balls = vec![[SIZE / 2.0, SIZE / 2.0, 1.0, 5.6]];
        for _ in 0..260 {
            let (a, z, r) = (dice() * std::f32::consts::TAU, dice(), 5.4 + 0.9 * dice());
            let s = (1.0 - 0.96 * z * z).sqrt();
            balls.push([
                SIZE / 2.0 + r * s * a.cos(),
                SIZE / 2.0 + r * s * a.sin(),
                1.0 + (r + 2.7) * z,
                0.6 + 1.2 * dice(),
            ]);
        }
        Self(
            (0..N * N * N)
                .into_par_iter()
                .map(|i| {
                    let p = [i % N, i / N % N, i / N / N].map(|x| (x as f32 + 0.5) * H);
                    let inside = balls
                        .iter()
                        .map(|b| b[3] - (0..3).map(|k| (p[k] - b[k]).powi(2)).sum::<f32>().sqrt())
                        .fold(f32::MIN, f32::max);
                    let f = ((inside + 0.2) / 0.4).clamp(0.0, 1.0);
                    most * f * f * (3.0 - 2.0 * f)
                })
                .collect(),
            most,
            0.0,
        )
    }
    fn at(&self, p: [f32; 3]) -> f32 {
        let q = p.map(|x| x / H - 0.5);
        let i = q.map(|x| x.floor());
        if i.iter().any(|x| *x < 0.0 || *x >= (N - 1) as f32) {
            return 0.0;
        }
        (0..8)
            .map(|c| {
                let k = [c & 1, c >> 1 & 1, c >> 2];
                let w: f32 = (0..3)
                    .map(|j| {
                        let f = q[j] - i[j];
                        if k[j] == 1 { f } else { 1.0 - f }
                    })
                    .product();
                w * self.0[((i[2] as usize + k[2]) * N + i[1] as usize + k[1]) * N + i[0] as usize + k[0]]
            })
            .sum()
    }
    /// The set is next to nothing, under a sky three times as bright overhead as at the horizon, or in the sun alone.
    fn ours(&self, color: f32, light: Light) -> Vec<f32> {
        let (sky, lamps) = match light {
            Light::Sky => (r#""ambient":[0.33333,0.33333,0.33333],"zenith":[1,1,1]"#, String::new()),
            // So far off that it is as good as parallel; a white surface facing it is as bright as 1: pi watts per
            // square meter.
            Light::Sun(d) => (r#""ambient":[0,0,0]"#, {
                let p = [0, 1, 2].map(|k| SIZE / 2.0 + 4000.0 * d[k]);
                format!(
                    r#"{{"path":"/Set/Sun","position":[{},{},{}],"color":[1,1,1],"power_w":{},"radius_m":1}}"#,
                    p[0],
                    p[1],
                    p[2],
                    4000.0f64.powi(2) * 4.0 * std::f64::consts::PI.powi(2)
                )
            }),
        };
        let text = format!(
            r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],{sky},
            "materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
            "objects":[{{"path":"/Set/Dot","material":"m","points":[[0,900,-900],[1,900,-900],[0,901,-900]],"triangles":[[0,1,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
            "cameras":[{{"path":"/Set/Camera","vfov_rad":{},"poses":[{{"p":[{},{},7],"q":[0.7071067811865476,0,0,0.7071067811865476]}}]}}],"lights":[{lamps}]}}"#,
            2.0 * TAN.atan(),
            SIZE / 2.0,
            -BACK
        );
        let scene = Scene::parse(&text).unwrap();
        let smoke = Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [N; 3], h: H as f64, origin: DVec3::ZERO },
            look: SmokeLook {
                phase: if matches!(light, Light::Sky) { 0.2 } else { self.2 as f64 },
                light: SmokeLight::Fitted,
            },
            bits: vec![],
            cells: self
                .0
                .iter()
                .map(|d| [half::f16::from_f32(*d), half::f16::ZERO, half::f16::ZERO, half::f16::ZERO])
                .collect(),
            color: vec![[(color * 255.0).round() as u8; 4]; N * N * N].into(),
        };
        let s = Settings {
            width: W,
            height: W,
            samples: 1,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        gpu::Gpu::new(&scene)
            .unwrap()
            .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[smoke], 1, &s)
            .unwrap()
            .0
            .iter()
            .map(|p| p[1])
            .collect()
    }
    /// Real scattering, one bounce at a time. `kept` is per bounce if light went alike in all directions; the forward
    /// share needs more to look the same.
    fn real(&self, kept: f32, light: Light, paths: usize) -> Picture {
        let g = self.2;
        let lost = 1.0 - kept;
        let kept = (1.0 - lost) / (1.0 - g * lost);
        let phase = move |c: f32| (1.0 - g * g) / (1.0 + g * g - 2.0 * g * c).powf(1.5) / (4.0 * std::f32::consts::PI);
        let sky = |up: f32| {
            let x = (up / 0.42).clamp(0.0, 1.0);
            (1.0 + 2.0 * x * x * (3.0 - 2.0 * x)) / 3.0
        };
        (0..W * W)
            .into_par_iter()
            .map(|i| {
                let mut seed = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut dice = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / (1 << 24) as f32
                };
                let (mut sum, mut hits) = (0.0, 0);
                for _ in 0..paths {
                    let u = |x: f32| (x / W as f32 * 2.0 - 1.0) * TAN;
                    let mut d = [u((i % W) as f32 + dice()), 1.0, -u((i / W) as f32 + dice())];
                    let l = d.iter().map(|x| x * x).sum::<f32>().sqrt();
                    d = d.map(|x| x / l);
                    let mut p = [SIZE / 2.0 + d[0] / d[1] * BACK, 0.001, 7.0 + d[2] / d[1] * BACK];
                    let (mut share, mut hit, mut landed) = (1.0f32, false, false);
                    loop {
                        if !landed {
                            let far = -(1.0 - dice()).ln() / self.1;
                            for k in 0..3 {
                                p[k] += far * d[k];
                            }
                        }
                        landed = false;
                        // The ground is a matte plane that keeps a quarter, also outside the box.
                        if p[2] <= 0.0 && d[2] < 0.0 {
                            for k in 0..2 {
                                p[k] -= d[k] / d[2] * p[2];
                            }
                            p[2] = 1e-3;
                            if !hit {
                                break;
                            }
                            share *= 0.25;
                            if let Light::Sun(to) = light {
                                if self.open(p, to, &mut dice) {
                                    sum += share * to[2];
                                }
                            }
                            let (u, a) = (dice(), dice() * std::f32::consts::TAU);
                            d = [u.sqrt() * a.cos(), u.sqrt() * a.sin(), (1.0 - u).sqrt()];
                            continue;
                        }
                        // Outside the box nothing is in the way: straight on to the ground, however level the way
                        // there.
                        if p.iter().any(|x| *x <= 0.0 || *x >= SIZE) {
                            if d[2] < -1e-6 {
                                let far = p[2] / -d[2] * 1.0001 + 1e-4;
                                for k in 0..3 {
                                    p[k] += far * d[k];
                                }
                                landed = true;
                                continue;
                            }
                            if let (true, Light::Sky) = (hit, light) {
                                sum += share * sky(d[2]);
                            }
                            break;
                        }
                        if dice() * self.1 < self.at(p) {
                            if !hit {
                                hit = true;
                                hits += 1;
                            }
                            share *= kept;
                            if share < 0.05 {
                                if dice() > 0.5 {
                                    break;
                                }
                                share *= 2.0;
                            }
                            if let Light::Sun(to) = light {
                                if self.open(p, to, &mut dice) {
                                    sum += std::f32::consts::PI * share * phase((0..3).map(|k| d[k] * to[k]).sum());
                                }
                            }
                            let (u, a) = (dice(), dice() * std::f32::consts::TAU);
                            let z = if g < 1e-3 {
                                1.0 - 2.0 * u
                            } else {
                                let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
                                (1.0 + g * g - q * q) / (2.0 * g)
                            };
                            let r = (1.0 - z * z).max(0.0).sqrt();
                            // Around the old direction.
                            let up = if d[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                            let cross = |a: [f32; 3], b: [f32; 3]| {
                                [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
                            };
                            let x = cross(up, d);
                            let l = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                            let x = x.map(|v| v / l);
                            let y = cross(d, x);
                            d = std::array::from_fn(|k| r * a.cos() * x[k] + r * a.sin() * y[k] + z * d[k]);
                            let l = d.iter().map(|v| v * v).sum::<f32>().sqrt();
                            d = d.map(|v| v / l);
                        }
                    }
                }
                (hits > paths * 95 / 100).then_some(sum / hits as f32)
            })
            .collect()
    }
    /// Whether a ray gets out of the cloud, by chance.
    fn open(&self, mut p: [f32; 3], d: [f32; 3], dice: &mut impl FnMut() -> f32) -> bool {
        loop {
            let far = -(1.0 - dice()).ln() / self.1;
            for k in 0..3 {
                p[k] += far * d[k];
            }
            if p.iter().any(|x| *x <= 0.0 || *x >= SIZE) {
                return true;
            }
            if dice() * self.1 < self.at(p) {
                return false;
            }
        }
    }
}

/// What our formula makes of a lamp on smoke of this color, as a share of real: shots with darker smoke were tuned to
/// that.
fn tuned(color: f32) -> f32 {
    let w = ((color - 0.7) / 0.2).clamp(0.0, 1.0);
    let w = w * w * (3.0 - 2.0 * w);
    0.62 * color.powf(1.25) * (1.0 - w) + w
}

/// Share of light kept per bounce by a thick cloud that looks this bright under an even sky (van de Hulst).
fn kept(color: f32) -> f32 {
    let b = 1.139 + 1.17 * color;
    let s = (b - (b * b - 4.0 * 0.139 * (1.0 - color)).sqrt()) / 0.278;
    1.0 - s * s
}

fn round(v: &[Option<f32>], x: usize, y: usize, r: i32) -> f32 {
    let near: Vec<f32> = (-r..=r)
        .flat_map(|j| (-r..=r).map(move |i| (x as i32 + i, y as i32 + j)))
        .filter(|(x, y)| (0..W as i32).contains(x) && (0..W as i32).contains(y))
        .filter_map(|(x, y)| v[y as usize * W + x as usize])
        .collect();
    near.iter().sum::<f32>() / near.len() as f32
}
fn soft(v: &[Option<f32>]) -> Picture {
    (0..W * W).map(|i| v[i].map(|_| round(v, i % W, i / W, 1))).collect()
}
fn like(ours: Vec<f32>, real: &Picture) -> Picture {
    ours.into_iter().zip(real).map(|(o, r)| r.map(|_| o)).collect()
}
/// Brightness below which this share of the cloud lies.
fn level(v: &Picture, share: f32) -> f32 {
    let mut all: Vec<f32> = v.iter().flatten().copied().collect();
    all.sort_by(f32::total_cmp);
    all[((all.len() - 1) as f32 * share) as usize]
}
/// How far each spot is from its surroundings about 3 m wide.
fn contrast(v: &Picture) -> f32 {
    let off: Vec<f32> =
        (0..W * W).filter_map(|i| v[i].map(|x| (x / round(v, i % W, i / W, 5) - 1.0).powi(2))).collect();
    (off.iter().sum::<f32>() / off.len() as f32).sqrt()
}

/// Smoke is lit by a formula, not by following light. On a small lumpy cloud under an overcast sky it must show
/// as much contrast between lumps as the real thing. It does not match real brightness: this cloud comes out a third
/// too dark. Every shot was tuned at that level, so the test holds it there instead.
#[test]
fn smoke_light_is_close_to_real_scattering() {
    let cloud = Cloud::new();
    let real = cloud.real(0.963, Light::Sky, 256);
    let (ours, real) = (soft(&like(cloud.ours(0.6, Light::Sky), &real)), soft(&real));
    let ((bright, contrast), (real_bright, real_contrast)) =
        ((level(&ours, 0.5), contrast(&ours)), (level(&real, 0.5), contrast(&real)));
    println!("brightness {bright} against {real_bright}, contrast {contrast} against {real_contrast}");
    assert!((0.75..1.25).contains(&(contrast / real_contrast)), "contrast {contrast}, really {real_contrast}");
    assert!(
        (0.55..0.72).contains(&(bright / real_bright)),
        "brightness {bright}, really {real_bright}: tuned shots will change"
    );
}

/// A thick cloud with the sun behind it, white or grey, is dark over its whole face with a bright rim, and with the sun
/// in front bright with darker hollows: as bright and as uneven as the real thing. A sum of bounces alone lets white
/// clouds glow through.
#[test]
fn sun_on_clouds_is_close_to_real_scattering() {
    let cloud = Cloud::new();
    let l = 1.0 / 1.25f32.sqrt();
    for color in [0.6, 0.97] {
        for (name, light) in [("front", Light::Sun([0.0, -l, 0.5 * l])), ("behind", Light::Sun([0.0, l, 0.5 * l]))] {
            let real = cloud.real(kept(color), light, 64);
            let (ours, real) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
            println!(
                "{color} {name}: middle {} against {}, bright end {} against {}",
                level(&ours, 0.5),
                level(&real, 0.5),
                level(&ours, 0.95),
                level(&real, 0.95)
            );
            let off = level(&ours, 0.5) / level(&real, 0.5) / tuned(color);
            assert!(
                if name == "front" { (0.8..1.25).contains(&off) } else { (0.5..1.5).contains(&off) },
                "{color} {name}: {off} of real"
            );
            if name == "behind" {
                assert!(level(&ours, 0.97) > 3.0 * level(&ours, 0.5), "no bright rim");
            }
        }
    }
}
/// Smoke that sends light on forward is no darker for it: light that bounced often has forgotten where it came from.
#[test]
fn forward_smoke_is_as_bright_as_real() {
    let mut cloud = Cloud::new();
    cloud.2 = 0.5;
    let l = 1.0 / 1.25f32.sqrt();
    for color in [0.25, 0.95] {
        for (name, light) in [("front", Light::Sun([0.0, -l, 0.5 * l])), ("side", Light::Sun([l, 0.0, 0.5 * l]))] {
            let real = cloud.real(kept(color), light, 64);
            let off =
                level(&soft(&like(cloud.ours(color, light), &real)), 0.5) / level(&soft(&real), 0.5) / tuned(color);
            assert!((0.75..1.35).contains(&off), "{color} {name}: {off} of real");
        }
    }
}

/// However thick a cloud, some sun gets around it: its dark side does not go on to black.
#[test]
fn thick_clouds_do_not_turn_black() {
    let (cloud, l) = (Cloud::thick(24.0), 1.0 / 1.25f32.sqrt());
    let light = Light::Sun([0.0, l, 0.5 * l]);
    let real = cloud.real(kept(0.95), light, 64);
    let off = level(&soft(&like(cloud.ours(0.95, light), &real)), 0.5) / level(&soft(&real), 0.5);
    assert!((0.7..1.4).contains(&off), "{off} of real");
}

/// White clouds in skylight have their real brightness and hollows as grey.
#[test]
fn white_clouds_have_grey_hollows() {
    let cloud = Cloud::new();
    let real = cloud.real(kept(0.95), Light::Sky, 128);
    let (ours, real) = (soft(&like(cloud.ours(0.95, Light::Sky), &real)), soft(&real));
    let (b, c) = (level(&ours, 0.5) / level(&real, 0.5), contrast(&ours) / contrast(&real));
    assert!((0.8..1.2).contains(&b) && (0.7..1.4).contains(&c), "brightness {b}, contrast {c} of real");
}

/// Every body of smoke throws its shadow on the ground and on the other bodies, whatever their order.
#[test]
fn all_bodies_cast_shadows() {
    let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],
        "materials":{"m":{"base_color":[0.5,0.5,0.5],"roughness":1,"metallic":0}},
        "objects":[{"path":"/Set/Floor","material":"m","points":[[-40,-40,0],[40,-40,0],[-40,40,0],[40,40,0]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Set/Camera","vfov_rad":0.7,"poses":[{"p":[0,-50,10],"q":[0.6427876,0,0,0.7660444]}]}],
        "lights":[{"path":"/Set/Sun","position":[0,0,5000],"color":[1,1,1],"power_w":1e9,"radius_m":1}]}"#).unwrap();
    let body = |x: f64, z: f64, density: f32| {
        let n = 16;
        Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [n; 3], h: 0.5, origin: DVec3::new(x - 4.0, -4.0, z) },
            look: SmokeLook { phase: 0.0, light: SmokeLight::Fitted },
            bits: vec![],
            cells: vec![[half::f16::from_f32(density), half::f16::ZERO, half::f16::ZERO, half::f16::ZERO]; n * n * n]
                .into(),
            color: vec![[230; 4]; n * n * n].into(),
        }
    };
    let s = Settings {
        width: 96,
        height: 96,
        samples: 64,
        shutter: [0.0, 0.0],
        bounces: 1,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    };
    let gpu = gpu::Gpu::new(&scene).unwrap();
    let shot = |smoke: &[Smoke]| {
        gpu.render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], smoke, 1, &s).unwrap().0
    };
    // Both hang above the view; where each one's shadow falls, and the middle between them.
    let at = |p: &[[f32; 3]], x: usize| {
        (50..53).flat_map(|y| (x - 2..x + 3).map(move |x| (x, y))).map(|(x, y)| p[y * 96 + x][1]).sum::<f32>()
    };
    let (left, right) = (|| body(-10.0, 30.0, 1.0), || body(10.0, 30.0, 1.0));
    for p in [shot(&[left(), right()]), shot(&[right(), left()])] {
        let (a, open, b) = (at(&p, 22), at(&p, 48), at(&p, 74));
        assert!(a < 0.2 * open && b < 0.2 * open, "left {a}, between {open}, right {b}");
    }
    // A thin body in view under a thick one, alone and shaded.
    let (alone, shaded) = (
        at(&shot(&[body(0.0, 1.0, 0.3), body(20.0, 30.0, 1.0)]), 48),
        at(&shot(&[body(0.0, 1.0, 0.3), body(0.0, 30.0, 1.0)]), 48),
    );
    assert!(shaded < 0.2 * alone, "{shaded} under another cloud, {alone} without");
}

/// Smoke on one floor of a building sees the floor above, not the sky: it is darker than in the open. A floor under it
/// that the sky reaches changes little.
#[test]
fn smoke_under_a_roof_is_dark() {
    let look = |plates: &[(f64, f64)]| {
        let objects = plates.iter().enumerate().map(|(i, (z, r))| format!(r#"{{"path":"/Set/Plate{i}","material":"m","points":[[-{r},-{r},{z}],[{r},-{r},{z}],[-{r},{r},{z}],[{r},{r},{z}]],"triangles":[[0,1,3],[0,3,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}"#)).collect::<Vec<_>>().join(",");
        let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.5,0.5,0.5],"zenith":[1,1,1],
            "materials":{{"m":{{"base_color":[0.3,0.3,0.3],"roughness":1,"metallic":0}}}},"objects":[{objects}],
            "cameras":[{{"path":"/Set/Camera","vfov_rad":0.05,"poses":[{{"p":[0,-50,2],"q":[0.7071068,0,0,0.7071068]}}]}}],"lights":[]}}"#)).unwrap();
        let n = 16;
        let smoke = Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [n; 3], h: 0.1875, origin: DVec3::new(-1.5, -1.5, 0.5) },
            look: SmokeLook { phase: 0.0, light: SmokeLight::Fitted },
            bits: vec![],
            cells: vec![[half::f16::from_f32(4.0), half::f16::ZERO, half::f16::ZERO, half::f16::ZERO]; n * n * n]
                .into(),
            color: vec![[230; 4]; n * n * n].into(),
        };
        let s = Settings {
            width: 32,
            height: 32,
            samples: 16,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let p = gpu::Gpu::new(&scene)
            .unwrap()
            .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[smoke], 1, &s)
            .unwrap()
            .0;
        (14..18).flat_map(|y| (14..18).map(move |x| (x, y))).map(|(x, y)| p[y * 32 + x][1]).sum::<f32>() / 16.0
    };
    // A plate far below stands for no ground at all.
    let (open, ground, indoors) = (look(&[(-400.0, 1.0)]), look(&[(0.0, 40.0)]), look(&[(0.0, 40.0), (4.0, 40.0)]));
    println!("in the open {open}, on the ground {ground}, under a roof {indoors}");
    assert!((ground / open - 1.0).abs() < 0.02, "{ground} on the ground, {open} without one");
    assert!(indoors < 0.4 * open, "{indoors} under a roof, {open} in the open");
}

/// Rays from inside smoke meet what is there: sky and floor through a roof with a gap, a lamp and a fire behind a wall.
/// The stored numbers are those of the ray program with the search laid into every place that asks. Guards rays.h: a
/// search that gave its answer through a pointer lost hits (OptiX, driver 570.133), and gave 1.89572 in the open.
/// NVIDIA only.
#[cfg(target_os = "linux")]
#[test]
fn rays_from_smoke_meet_the_walls() {
    let plate = |name: &str, p: [[f64; 3]; 4]| {
        format!(
            r#"{{"path":"/Set/{name}","material":"m","points":{p:?},"triangles":[[0,1,3],[0,3,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}"#
        )
    };
    let set = |walls: bool| {
        let mut o = vec![plate("Floor", [[-40., -40., 0.], [40., -40., 0.], [-40., 40., 0.], [40., 40., 0.]])];
        if walls {
            o.push(plate("Roof", [[-40., -40., 4.], [1., -40., 4.], [-40., 40., 4.], [1., 40., 4.]]));
            o.push(plate("Wall", [[2., -40., 0.], [2., 40., 0.], [2., -40., 9.], [2., 40., 9.]]));
        }
        Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.5,0.5,0.5],"zenith":[1,1,1],
            "materials":{{"m":{{"base_color":[0.3,0.3,0.3],"roughness":1,"metallic":0}}}},"objects":[{}],
            "cameras":[{{"path":"/Set/Camera","vfov_rad":0.05,"poses":[{{"p":[0,-30,2],"q":[0.7071068,0,0,0.7071068]}}]}}],
            "lights":[{{"path":"/Set/Lamp","position":[9,0,3],"color":[1,1,1],"power_w":4000,"radius_m":0.1}}]}}"#, o.join(","))).unwrap()
    };
    let body = |x: f64, glow: f32| {
        let n = 16;
        Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [n; 3], h: 0.1875, origin: DVec3::new(x - 1.5, -1.5, 0.5) },
            look: SmokeLook { phase: 0.0, light: SmokeLight::Fitted },
            bits: vec![],
            cells: vec![[2.0, glow, 0.4 * glow, 0.1 * glow].map(half::f16::from_f32); n * n * n].into(),
            color: vec![[230; 4]; n * n * n].into(),
        }
    };
    let s = Settings {
        width: 32,
        height: 32,
        samples: 64,
        shutter: [0.0, 0.0],
        bounces: 1,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    };
    let look = |walls: bool| {
        let scene = set(walls);
        let p = gpu::Gpu::new(&scene)
            .unwrap()
            .render_smoke(
                &scene,
                Clock { fps: scene.fps, start: 1 },
                &scene.cameras[0],
                &[],
                &[body(0.0, 0.0), body(6.0, 20.0)],
                1,
                &s,
            )
            .unwrap()
            .0;
        p[14 * 32..18 * 32].iter().map(|c| c[0]).sum::<f32>() / 128.0
    };
    let (open, inside) = (look(false), look(true));
    println!("in the open {open}, behind the wall {inside}");
    for (is, was) in [(open, 1.894_097_6_f32), (inside, 0.168_576_97)] {
        assert!((is / was - 1.0).abs() < 3e-4, "{is}, stored {was}");
    }
}

/// OptiX does not count the stack of functions that are called, not laid in: the engine passes a fixed size. What they
/// need stands in OptiX's own compile log, read here from a build with an empty cache. Neither its validation nor its
/// overflow exception named the fault when the size was 0, so the numbers are compared.
#[cfg(target_os = "linux")]
#[test]
fn the_called_search_has_its_stack() {
    let cache = std::env::temp_dir().join(format!("stoked-stack-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let o = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cloud_tests::rays_from_smoke_meet_the_walls", "--nocapture"])
        .env("STOKED_CHECK_RAYS", "1")
        .env("STOKED_NV_RAYS", "called")
        .env("OPTIX_CACHE_PATH", &cache)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&cache);
    let said = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && !said.contains("optix 1 ") && !said.contains("optix 2 "), "{said}");
    let needs: Vec<u32> = said
        .split("Function properties for __optix_enabled__")
        .skip(1)
        .filter_map(|f| f.lines().find(|l| l.contains("direct stack size"))?.rsplit(':').next()?.trim().parse().ok())
        .collect();
    println!("called functions need {needs:?} bytes of stack, {} are there", stoked_nvidia::CALLED);
    assert!(!needs.is_empty(), "OptiX's log no longer tells the stack of called functions:\n{said}");
    assert!(
        needs.iter().all(|n| 2 * n <= stoked_nvidia::CALLED),
        "{needs:?} bytes needed, {} there",
        stoked_nvidia::CALLED
    );
}

/// Three frames of walls, a mirror, a lamp and smoke, as numbers, and the form of the ray programs that each was drawn
/// with. Only for the test below, which runs it in a process of its own.
#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn frames_and_their_form() {
    let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,3],"ambient":[0.4,0.5,0.7],"zenith":[1,1,1],
        "materials":{"m":{"base_color":[0.5,0.4,0.3],"roughness":0.7,"metallic":0},"g":{"base_color":[0.9,0.9,0.9],"roughness":0.05,"metallic":1}},
        "objects":[{"path":"/Set/Floor","material":"m","points":[[-40,-40,0],[40,-40,0],[-40,40,0],[40,40,0]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]},
            {"path":"/Set/Wall","material":"g","points":[[-6,5,0],[6,7,0],[-6,5,8],[6,7,8]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Set/Camera","vfov_rad":0.7,"poses":[{"p":[0,-18,4],"q":[0.7071068,0,0,0.7071068]}]}],
        "lights":[{"path":"/Set/Lamp","position":[4,-3,7],"color":[1,0.9,0.8],"power_w":3000,"radius_m":0.4}]}"#).unwrap();
    let n = 24;
    let smoke = || Smoke {
        curds: None,
        grid: stoked_sim::gas::Grid { n: [n; 3], h: 0.2, origin: DVec3::new(-3.4, -2.4, 0.3) },
        look: SmokeLook { phase: 0.3, light: SmokeLight::Fitted },
        bits: vec![],
        cells: (0..n * n * n)
            .map(|i| [((i * 7919 % 97) as f32) / 60.0, 0.0, 0.0, 0.0].map(half::f16::from_f32))
            .collect(),
        color: vec![[210, 190, 170, 255]; n * n * n].into(),
    };
    let s = Settings {
        width: 192,
        height: 128,
        samples: 16,
        shutter: [-0.2, 0.2],
        bounces: 3,
        slices: 2,
        clamp: 4.0,
        denoise: true,
    };
    let gpu = gpu::Gpu::new(&scene).unwrap();
    let draw = |f: i32| {
        let p = gpu
            .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[smoke()], f, &s)
            .unwrap();
        let bits: Vec<u8> = p.0.iter().flatten().chain(&p.1).flat_map(|x| x.to_bits().to_le_bytes()).collect();
        println!("FRAME {f} {} {:?}", blake3::hash(&bits).to_hex(), stoked_nvidia::forms())
    };
    // As `stoked shoot` draws: four at once, without a pause between them.
    if std::env::var_os("STOKED_TEST_FOUR").is_some() {
        std::thread::scope(|t| {
            for k in 0..4 {
                let draw = &draw;
                t.spawn(move || {
                    for i in 0..10 {
                        draw((i + k) % 3 + 1);
                    }
                });
            }
        });
    } else {
        for f in 1..=3 {
            draw(f);
        }
    }
}

/// The renderer changes to the quicker form of its ray programs between two frames, whenever that is built. No frame
/// may show it: a run that changes after the first frame, one that never does and one that has it from the start give
/// the same bits. Takes a minute the first time on a machine, while OptiX builds.
#[cfg(target_os = "linux")]
#[test]
fn the_change_of_form_does_not_show() {
    let run = |how: &str, four: bool| {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "cloud_tests::frames_and_their_form", "--ignored", "--nocapture"])
            .env("STOKED_NV_RAYS", how)
            .env_remove("STOKED_TEST_FOUR");
        if four {
            c.env("STOKED_TEST_FOUR", "1");
        }
        let o = c.output().unwrap();
        let said = String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{how}: {said}");
        said.lines()
            .filter_map(|l| {
                l.split("FRAME ")
                    .nth(1)?
                    .split_once(' ')?
                    .1
                    .split_once(' ')
                    .map(|(bits, form)| (bits.to_string(), form.to_string()))
            })
            .collect::<Vec<_>>()
    };
    let (never, changed, ever) = (run("called", false), run("after:1", false), run("laid", false));
    let form = |r: &[(String, String)]| r.iter().map(|x| x.1.as_str()).collect::<Vec<_>>().join(" ");
    println!("never: {}; after the first frame: {}; from the start: {}", form(&never), form(&changed), form(&ever));
    assert_eq!(
        (form(&never), form(&changed), form(&ever)),
        ("(2, 0) (2, 0) (2, 0)".into(), "(2, 0) (0, 2) (0, 2)".into(), "(0, 2) (0, 2) (0, 2)".into())
    );
    for i in 0..3 {
        assert!(
            never[i].0 == changed[i].0 && never[i].0 == ever[i].0,
            "frame {}: {} {} {}",
            i + 1,
            never[i].0,
            changed[i].0,
            ever[i].0
        );
    }
    assert!(never[0].0 != never[1].0, "all frames alike: the test sees nothing");
    // Forty frames from four threads, a change due after the fifth: it comes although they overlap, and shows in none.
    let four = run("after:5", true);
    let laid = four.iter().filter(|x| x.1 == "(0, 2)").count();
    println!("four at once: {laid} of {} frames ended with the quicker form", four.len());
    assert!(four.len() == 40 && laid >= 30, "{}", form(&four));
    assert!(four.iter().all(|x| never.iter().any(|n| n.0 == x.0)), "a frame drawn beside others differs");
}

/// Prints ours beside the truth for clouds of several colors, for whoever changes the formula.
#[test]
#[ignore]
fn table_of_cloud_light() {
    let cloud = Cloud::new();
    let l = 1.0 / 1.25f32.sqrt();
    for color in [0.2, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98] {
        for (name, light) in [
            ("sky", Light::Sky),
            ("front", Light::Sun([0.0, -l, 0.5 * l])),
            ("side", Light::Sun([l, 0.0, 0.5 * l])),
            ("behind", Light::Sun([0.0, l, 0.5 * l])),
        ] {
            let real = cloud.real(kept(color), light, 192);
            let (o, r) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
            let q = |v: &Picture| [0.05, 0.25, 0.5, 0.75, 0.95].map(|s| level(v, s));
            println!(
                "{color:4} {name:6} ours {:.4?} x{:.2} | real {:.4?} x{:.2}",
                q(&o),
                contrast(&o),
                q(&r),
                contrast(&r)
            );
        }
    }
}

/// The same in the sun, for smoke that sends more light on forward.
#[test]
#[ignore]
fn table_of_forward_light() {
    let l = 1.0 / 1.25f32.sqrt();
    for g in [0.0, 0.35, 0.6] {
        let mut cloud = Cloud::new();
        cloud.2 = g;
        for color in [0.25, 0.6, 0.95] {
            for (name, light) in [
                ("front", Light::Sun([0.0, -l, 0.5 * l])),
                ("side", Light::Sun([l, 0.0, 0.5 * l])),
                ("behind", Light::Sun([0.0, l, 0.5 * l])),
            ] {
                let real = cloud.real(kept(color), light, 96);
                let (o, r) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
                let q = |v: &Picture| [0.05, 0.25, 0.5, 0.75, 0.95].map(|s| level(v, s));
                println!("g {g:4} {color:4} {name:6} ours {:.4?} | real {:.4?}", q(&o), q(&r));
            }
        }
    }
}

/// The same with the sun behind, for clouds from thin to very thick.
#[test]
#[ignore]
fn table_of_depths() {
    let l = 1.0 / 1.25f32.sqrt();
    for thick in [1.0, 4.0, 12.0, 32.0] {
        let cloud = Cloud::thick(thick);
        for color in [0.6, 0.9, 0.97] {
            let light = Light::Sun([0.0, l, 0.5 * l]);
            let real = cloud.real(kept(color), light, 128);
            let (o, r) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
            let q = |v: &Picture| [0.05, 0.25, 0.5, 0.75, 0.95].map(|s| level(v, s));
            println!("{thick:4} {color:4} ours {:.4?} | real {:.4?}", q(&o), q(&r));
        }
    }
}
