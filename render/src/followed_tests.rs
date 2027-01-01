//! Clouds in the `followed` light beside the same clouds with every bounce of light followed.
use crate::*;
use glam::DVec3;
#[cfg(target_os = "macos")]
use objc2_metal::MTLBuffer;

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
    Even,
    Sun([f32; 3]),
    /// A ball of fire half a meter wide there, as bright as 1 one meter away.
    Fire([f32; 3]),
}

/// A dome covered in balls 1.2 to 3.6 m wide.
///
/// What its cells hold, the most of it, the share of light that goes on forward at each bounce, and whether a wall that
/// gives back a quarter cuts it in two halves, left and right of the camera.
struct Cloud(Vec<f32>, f32, f32, bool);
const FIRE: f32 = 0.25;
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
            false,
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
            Light::Even => (r#""ambient":[1,1,1],"zenith":[1,1,1]"#, String::new()),
            Light::Fire(p) => (
                r#""ambient":[0,0,0]"#,
                format!(
                    r#"{{"path":"/Set/Fire","position":[{},{},{}],"color":[1,1,1],"power_w":{},"radius_m":{FIRE}}}"#,
                    p[0],
                    p[1],
                    p[2],
                    4.0 * std::f64::consts::PI
                ),
            ),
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
        // Seen edge on, so it hides nothing.
        let (c, e) = (SIZE / 2.0, SIZE);
        let wall = if self.3 {
            format!(
                r#",{{"path":"/Set/Wall","material":"m","points":[[{c},-{e},-{e}],[{c},{},-{e}],[{c},-{e},{}],[{c},{},{}]],"triangles":[[0,1,3],[0,3,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}"#,
                3.0 * e,
                3.0 * e,
                3.0 * e,
                3.0 * e
            )
        } else {
            String::new()
        };
        let text = format!(
            r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],{sky},
            "materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
            "objects":[{{"path":"/Set/Dot","material":"m","points":[[0,900,-900],[1,900,-900],[0,901,-900]],"triangles":[[0,1,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}{wall}],
            "cameras":[{{"path":"/Set/Camera","vfov_rad":{},"poses":[{{"p":[{},{},7],"q":[0.7071067811865476,0,0,0.7071067811865476]}}]}}],"lights":[{lamps}]}}"#,
            2.0 * TAN.atan(),
            SIZE / 2.0,
            -BACK
        );
        let scene = Scene::parse(&text).unwrap();
        let smoke = Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [N; 3], h: H as f64, origin: DVec3::ZERO },
            look: SmokeLook { phase: self.2 as f64, light: SmokeLight::Followed },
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
        self.bounced(kept, light, paths, 0)
    }
    /// Only the light that bounced `only` times in the smoke; 0 for all of it.
    fn bounced(&self, kept: f32, light: Light, paths: usize, only: u32) -> Picture {
        let counts = |n: u32| if only == 0 || only == n { 1.0 } else { 0.0 };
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
                let mut seed = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ if paths % 2 == 1 { 0x5DEE_CE66_D1CE_4E5B } else { 0 }; // an odd number of paths is another throw of the dice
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
                    let (mut share, mut hit, mut landed, mut n) = (1.0f32, false, false, 0);
                    loop {
                        if !landed {
                            let (far, before) = (-(1.0 - dice()).ln() / self.1, p[0] - SIZE / 2.0);
                            for k in 0..3 {
                                p[k] += far * d[k];
                            }
                            if self.3 && before * (p[0] - SIZE / 2.0) < 0.0 {
                                // Back to the wall, which sends a quarter on, more of it straight than aslant.
                                let back = (p[0] - SIZE / 2.0) / d[0];
                                for k in 0..3 {
                                    p[k] -= back * d[k];
                                }
                                p[0] = SIZE / 2.0 + 1e-3 * before.signum();
                                if !hit {
                                    break;
                                }
                                share *= 0.25;
                                sum +=
                                    counts(n) * share * self.falls_on(p, [before.signum(), 0.0, 0.0], light, &mut dice);
                                let (u, a) = (dice(), dice() * std::f32::consts::TAU);
                                d = [before.signum() * (1.0 - u).sqrt(), u.sqrt() * a.cos(), u.sqrt() * a.sin()];
                                continue;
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
                            sum += counts(n) * share * self.falls_on(p, [0.0, 0.0, 1.0], light, &mut dice);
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
                                sum += counts(n) * share * sky(d[2]);
                            }
                            break;
                        }
                        if dice() * self.1 < self.at(p) {
                            if !hit {
                                hit = true;
                                hits += 1;
                            }
                            share *= kept;
                            n += 1;
                            if only > 0 && n > only {
                                break;
                            }
                            if share < 0.05 {
                                if dice() > 0.5 {
                                    break;
                                }
                                share *= 2.0;
                            }
                            if let Some((to, bright)) = self.lamp(p, light, &mut dice) {
                                sum += counts(n) * share * bright * phase((0..3).map(|k| d[k] * to[k]).sum());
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
    /// Where a lamp is from here and the light it sends here, by chance.
    fn lamp(&self, p: [f32; 3], light: Light, dice: &mut impl FnMut() -> f32) -> Option<([f32; 3], f32)> {
        let (to, bright, most) = match light {
            Light::Sun(to) => (to, std::f32::consts::PI, f32::MAX),
            Light::Fire(at) => {
                let to: [f32; 3] = std::array::from_fn(|k| at[k] - p[k]);
                let d = to.iter().map(|x| x * x).sum::<f32>().sqrt();
                (to.map(|x| x / d), 1.0 / (d * d + FIRE * FIRE), d)
            }
            _ => return None,
        };
        self.open(p, to, most, dice).then_some((to, bright))
    }
    /// What a white surface there shows in the light of a lamp.
    fn falls_on(&self, p: [f32; 3], face: [f32; 3], light: Light, dice: &mut impl FnMut() -> f32) -> f32 {
        self.lamp(p, light, dice).map_or(0.0, |(to, bright)| {
            bright * (0..3).map(|k| to[k] * face[k]).sum::<f32>().max(0.0) / std::f32::consts::PI
        })
    }
    /// Whether a ray gets that far, or out of the cloud, by chance.
    fn open(&self, mut p: [f32; 3], d: [f32; 3], most: f32, dice: &mut impl FnMut() -> f32) -> bool {
        let mid = SIZE / 2.0;
        if self.3 {
            let x = (mid - p[0]) / d[0];
            if x > 0.0 && x < most {
                return false;
            }
        }
        let mut gone = 0.0;
        loop {
            let far = -(1.0 - dice()).ln() / self.1;
            gone += far;
            if gone >= most {
                return true;
            }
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

/// Previews do not follow light from bounce to bounce. On a small lumpy cloud under an overcast sky it must show
/// as much contrast between lumps as the real thing, and be as bright.
#[test]
fn smoke_light_is_close_to_real_scattering() {
    let cloud = Cloud::new();
    let real = cloud.real(kept(0.6), Light::Sky, 256);
    let (ours, real) = (soft(&like(cloud.ours(0.6, Light::Sky), &real)), soft(&real));
    let ((bright, contrast), (real_bright, real_contrast)) =
        ((level(&ours, 0.5), contrast(&ours)), (level(&real, 0.5), contrast(&real)));
    println!("brightness {bright} against {real_bright}, contrast {contrast} against {real_contrast}");
    assert!((0.75..1.25).contains(&(contrast / real_contrast)), "contrast {contrast}, really {real_contrast}");
    assert!((0.8..1.25).contains(&(bright / real_bright)), "brightness {bright}, really {real_bright}");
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
            let off = level(&ours, 0.5) / level(&real, 0.5);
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

/// The lumpy cloud over the share of light each bounce keeps, under a sky and in the sun, against real clouds. The
/// least share shows light that bounced once and as good as no other. In the thin cloud no skin is thinner than the
/// cells.
#[test]
#[ignore]
fn table_of_lumpy_clouds() {
    let l = 1.0 / 1.25f32.sqrt();
    for (thick, share) in
        [0.06, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98].map(|s| (THICK, s)).into_iter().chain([(1.0, 0.06f32), (1.0, 0.95)])
    {
        let (cloud, color) = (Cloud::thick(thick), grey(share, 0.0) as f32 / 255.0);
        for (name, light) in [
            ("sky", Light::Sky),
            ("front", Light::Sun([0.0, -l, 0.5 * l])),
            ("side", Light::Sun([l, 0.0, 0.5 * l])),
            ("behind", Light::Sun([0.0, l, 0.5 * l])),
        ] {
            let real = cloud.real(kept(color), light, 256);
            let (ours, real) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
            let of = |at: f32| level(&ours, at) / level(&real, at);
            println!(
                "LUMPY {thick} share {:.3} color {color:.3} {name:6}: of real, dark end {:.2}, middle {:.2}, bright end {:.2}; contrast {:.3} / {:.3}",
                kept(color),
                of(0.1),
                of(0.5),
                of(0.95),
                contrast(&ours),
                contrast(&real)
            );
        }
    }
}
/// Which bounce is short: light that bounced once, twice and three times in the lumpy cloud, averaged over it, as if
/// each bounce kept all of it. Ours comes from three dark clouds, whose brightness is a sum of the powers of their
/// share.
#[test]
#[ignore]
fn table_of_bounces() {
    let l = 1.0 / 1.25f32.sqrt();
    for thick in [THICK, 1.0] {
        let cloud = Cloud::thick(thick);
        for (name, light) in [
            ("sky", Light::Sky),
            ("front", Light::Sun([0.0, -l, 0.5 * l])),
            ("side", Light::Sun([l, 0.0, 0.5 * l])),
            ("behind", Light::Sun([0.0, l, 0.5 * l])),
        ] {
            let real = [1, 2, 3].map(|n| cloud.bounced(1.0, light, 256, n));
            let mean = |v: &[f32]| {
                let on: Vec<f32> = v.iter().zip(&real[0]).filter(|(_, r)| r.is_some()).map(|(o, _)| *o).collect();
                on.iter().sum::<f32>() / on.len() as f32
            };
            let [a, b, c] = real.each_ref().map(|r| mean(&r.iter().map(|x| x.unwrap_or(0.0)).collect::<Vec<_>>()));
            let dark = [0.06, 0.15, 0.3].map(|s| {
                let color = grey(s, 0.0) as f32 / 255.0;
                let w = kept(color);
                (w, mean(&cloud.ours(color, light)) / w)
            });
            // Through three points goes one curve x + y w + z w w.
            let [(p, i), (q, j), (r, k)] = dark;
            let z = ((k - i) / (r - p) - (j - i) / (q - p)) / (r - q);
            let y = (j - i) / (q - p) - z * (p + q);
            let x = i - y * p - z * p * p;
            println!(
                "BOUNCE {thick} {name:6}: once {x:.5} / {a:.5} = {:.2}, twice {y:.5} / {b:.5} = {:.2}, three times and a little of the rest {z:.5} / {c:.5}",
                x / a,
                y / b
            );
        }
    }
}
/// Clouds that nothing was tuned on, set down before any was looked at. What is in them, by name; from files too, 72 x
/// 72 x 72 cells of extinction per meter, if STOKED_CLOUDS names a folder: frames of real shots.
fn other_clouds() -> Vec<(String, Cloud)> {
    let made = |name: &str, most: f32, inside: &(dyn Fn([f32; 3]) -> f32 + Sync)| {
        let cells = (0..N * N * N)
            .into_par_iter()
            .map(|i| {
                let q = [i % N, i / N % N, i / N / N];
                if q.iter().any(|x| *x == 0 || *x == N - 1) {
                    return 0.0;
                }
                let f = inside(q.map(|x| (x as f32 + 0.5) * H)).clamp(0.0, 1.0);
                most * f * f * (3.0 - 2.0 * f)
            })
            .collect();
        (name.to_string(), Cloud(cells, most, 0.0, false))
    };
    let lumps = |mut seed: u32,
                 count: usize,
                 small: f32,
                 large: f32,
                 place: &dyn Fn(&mut dyn FnMut() -> f32) -> [f32; 3]|
     -> Vec<[f32; 4]> {
        let mut dice = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        (0..count)
            .map(|_| {
                let p = place(&mut dice);
                [p[0], p[1], p[2], small + (large - small) * dice()]
            })
            .collect()
    };
    let deep = |balls: &[[f32; 4]], p: [f32; 3]| {
        balls.iter().map(|b| b[3] - (0..3).map(|k| (p[k] - b[k]).powi(2)).sum::<f32>().sqrt()).fold(f32::MIN, f32::max)
    };
    let dome = |r: f32| {
        move |dice: &mut dyn FnMut() -> f32| {
            let (a, z) = (dice() * std::f32::consts::TAU, dice());
            let s = (1.0 - z * z).sqrt();
            [9.0 + r * s * a.cos(), 9.0 + r * s * a.sin(), 1.0 + 1.4 * r * z]
        }
    };
    let hash = |x: i32, y: i32, z: i32| {
        let mut h = (x as u32).wrapping_mul(0x8DA6B343)
            ^ (y as u32).wrapping_mul(0xD8163841)
            ^ (z as u32).wrapping_mul(0xCB1AB31F);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5BD1E995);
        h ^= h >> 15;
        (h >> 8) as f32 / (1 << 24) as f32
    };
    let noise = move |p: [f32; 3], size: f32| -> f32 {
        let q = p.map(|x| x / size);
        let i = q.map(|x| x.floor());
        let f: [f32; 3] = std::array::from_fn(|k| {
            let t = q[k] - i[k];
            t * t * (3.0 - 2.0 * t)
        });
        (0..8)
            .map(|c| {
                let o = [c & 1, c >> 1 & 1, c >> 2];
                (0..3).map(|k| if o[k] == 1 { f[k] } else { 1.0 - f[k] }).product::<f32>()
                    * hash(i[0] as i32 + o[0], i[1] as i32 + o[1], i[2] as i32 + o[2])
            })
            .sum()
    };
    let (fine, coarse) = (lumps(11, 700, 0.3, 0.8, &dome(5.0)), lumps(23, 40, 1.5, 3.0, &dome(4.0)));
    let tower = lumps(5, 160, 0.5, 1.3, &|dice| {
        let a = dice() * std::f32::consts::TAU;
        [9.0 + 1.6 * a.cos(), 9.0 + 1.6 * a.sin(), 0.5 + 14.5 * dice()]
    });
    let mut all = vec![
        made("small lumps", 2.0, &|p| {
            (deep(&fine, p)
                .max(4.8 - ((p[0] - 9.0).powi(2) + (p[1] - 9.0).powi(2) + ((p[2] - 1.0) / 1.4).powi(2)).sqrt())
                + 0.2)
                / 0.4
        }),
        made("large lumps", 6.0, &|p| (deep(&coarse, p) + 0.2) / 0.4),
        made("layer", 3.0, &|p| (1.6 + 1.4 * noise(p, 2.5) - p[2]) / 0.5),
        made("column", 4.0, &|p| {
            (deep(&tower, p).max(if p[2] < 15.0 {
                1.5 - ((p[0] - 9.0).powi(2) + (p[1] - 9.0).powi(2)).sqrt()
            } else {
                -1.0
            }) + 0.2)
                / 0.4
        }),
        made("hollow shell", 4.0, &|p| {
            let r = (0..3).map(|k| (p[k] - 9.0).powi(2)).sum::<f32>().sqrt();
            (0.7 - (r - 6.0).abs()).min(if p[2] > 12.0 {
                ((p[0] - 9.0).powi(2) + (p[1] - 9.0).powi(2)).sqrt() - 2.5
            } else {
                1.0
            }) / 0.4
        }),
        made("wisps", 5.0, &|p| {
            let r = (0..3).map(|k| (p[k] - 9.0).powi(2)).sum::<f32>().sqrt();
            (noise(p, 2.0) * 0.5 + noise(p, 0.9) * 0.3 + noise(p, 0.4) * 0.2 - 0.42 - 0.3 * (r / 7.0 - 0.6).max(0.0))
                / 0.2
                * if r < 7.5 { 1.0 } else { 0.0 }
        }),
    ];
    if let Some(at) = std::env::var_os("STOKED_CLOUDS") {
        let mut files: Vec<_> = std::fs::read_dir(at)
            .unwrap()
            .flatten()
            .map(|f| f.path())
            .filter(|p| p.extension().is_some_and(|e| e == "f32"))
            .collect();
        files.sort();
        for f in files {
            let cells: Vec<f32> =
                std::fs::read(&f).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            assert_eq!(cells.len(), N * N * N);
            let most = cells.iter().copied().fold(0.0, f32::max);
            all.push((f.file_stem().unwrap().to_string_lossy().into(), Cloud(cells, most, 0.0, false)));
        }
    }
    all
}

/// The clouds nothing was tuned on, against real ones: the middle, and how far single places scatter around it.
/// `noise`: the same between two runs of the real light.
#[test]
#[ignore]
fn table_of_other_clouds() {
    let l = 1.0 / 1.25f32.sqrt();
    let mut whole = std::collections::BTreeMap::<String, Vec<f32>>::new();
    for (cloud_name, cloud) in other_clouds() {
        for (name, light) in [
            ("sky", Light::Sky),
            ("front", Light::Sun([0.0, -l, 0.5 * l])),
            ("side", Light::Sun([l, 0.0, 0.5 * l])),
            ("behind", Light::Sun([0.0, l, 0.5 * l])),
        ] {
            for share in [0.8f32, 0.95, 0.98] {
                let color = grey(share, 0.0) as f32 / 255.0;
                let real = cloud.real(kept(color), light, 512);
                let again = soft(&cloud.real(kept(color), light, 257));
                let ours = soft(&like(cloud.ours(color, light), &real));
                let real = soft(&real);
                let floor = 0.02 * level(&real, 0.95);
                let ratio = |a: &Picture| {
                    let mut v: Vec<f32> = a
                        .iter()
                        .zip(&real)
                        .filter_map(|(a, b)| match (a, b) {
                            (Some(a), Some(b)) if *b > floor => Some(a.max(1e-9) / b),
                            _ => None,
                        })
                        .collect();
                    v.sort_by(f32::total_cmp);
                    v
                };
                let (r, n) = (ratio(&ours), ratio(&again));
                let at = |v: &[f32], s: f32| v[((v.len() - 1) as f32 * s) as usize];
                let off = |v: &[f32]| (v.iter().map(|x| x.ln().abs()).sum::<f32>() / v.len() as f32).exp();
                println!(
                    "OTHER {cloud_name:14} {name:6} {share:.2}: middle {:.2}, from {:.2} to {:.2} (5 and 95 of 100), typical factor off {:.2}, noise {:.2}, {} places",
                    at(&r, 0.5),
                    at(&r, 0.05),
                    at(&r, 0.95),
                    off(&r),
                    off(&n),
                    r.len()
                );
                for key in
                    [format!("all {name}"), format!("all {share:.2}"), format!("cloud {cloud_name}"), "all".into()]
                {
                    whole.entry(key).or_default().extend(&r);
                }
            }
        }
    }
    for (key, mut v) in whole {
        v.sort_by(f32::total_cmp);
        let at = |s: f32| v[((v.len() - 1) as f32 * s) as usize];
        let off = (v.iter().map(|x| x.ln().abs()).sum::<f32>() / v.len() as f32).exp();
        println!(
            "OTHER sum {key:20}: middle {:.2}, 5 to 95 of 100: {:.2} to {:.2}, typical factor off {off:.2}, off by more than 1.25: {:.0} of 100",
            at(0.5),
            at(0.05),
            at(0.95),
            v.iter().filter(|x| x.ln().abs() > 1.25f32.ln()).count() as f32 * 100.0 / v.len() as f32
        );
    }
}

/// When does the solver of the later bounces stop changing the picture? How far lit places are from the answer after
/// very many rounds: the middle, 99 of 100, and the share of places still off by more than half a percent. Rounds on
/// wide cells, on half cells, and over-relaxation.
#[test]
#[ignore]
fn table_of_settling() {
    let l = 1.0 / 1.25f32.sqrt();
    let clouds = other_clouds().into_iter().filter(|c| c.0 == "fieldblast" || c.0 == "column");
    for (cloud_name, cloud) in clouds {
        for (name, light) in [("behind", Light::Sun([0.0, l, 0.5 * l]))] {
            for share in [0.95f32, 0.9985] {
                let color = grey(share, 0.0) as f32 / 255.0;
                let with = |wide: usize, half: usize, over: f32| {
                    let was = gpu::SOLVE.with(|s| s.replace(Some((wide, half, over))));
                    let p = cloud.ours(color, light);
                    gpu::SOLVE.with(|s| s.set(was));
                    p
                };
                let last = with(4, 400, 1.0);
                let mut lit = last.clone();
                lit.sort_by(f32::total_cmp);
                let floor = 0.02 * lit[lit.len() * 95 / 100];
                let off = |p: Vec<f32>| {
                    let mut v: Vec<f32> =
                        p.iter().zip(&last).filter(|(_, b)| **b > floor).map(|(a, b)| (a / b - 1.0).abs()).collect();
                    v.sort_by(f32::total_cmp);
                    format!(
                        "{:.1}/{:.1}/{:.0}",
                        v[v.len() / 2] * 100.0,
                        v[v.len() * 99 / 100] * 100.0,
                        v.iter().filter(|x| **x > 0.005).count() as f32 * 100.0 / v.len() as f32
                    )
                };
                println!(
                    "SETTLE {cloud_name:14} {name:6} {share:.4}: {}",
                    [
                        (2, 10, 1.0),
                        (4, 40, 1.0),
                        (4, 5, 1.7),
                        (4, 10, 1.5),
                        (4, 10, 1.7),
                        (4, 10, 1.85),
                        (4, 20, 1.7),
                        (4, 20, 1.85),
                        (2, 10, 1.7)
                    ]
                    .map(|(w, n, o)| format!("{w},{n} x{o}: {}", off(with(w, n, o))))
                    .join("  ")
                );
            }
        }
    }
}

/// The books of light, without a picture: how much is scattered for the first time, how much of that a second time, and
/// how often what bounced twice goes on bouncing before it is out. Followed light against what the cells hold. The sun
/// stands a little below level, so that no ground shines back.
#[test]
#[ignore]
fn table_of_books() {
    let mut clouds = vec![
        ("lumpy 1".to_string(), Cloud::thick(1.0)),
        ("lumpy 4".into(), Cloud::thick(4.0)),
        ("lumpy 24".into(), Cloud::thick(24.0)),
    ];
    clouds.extend(other_clouds());
    let to = {
        let l = 1.0 / 1.04f32.sqrt();
        [0.0, -l, -0.2 * l]
    };
    for (name, cloud) in clouds {
        gpu::BOOKS.with(|b| *b.borrow_mut() = Some(vec![]));
        cloud.ours(1.0, Light::Sun(to));
        let books: Vec<Vec<[f32; 4]>> = gpu::BOOKS
            .with(|b| b.borrow_mut().take())
            .unwrap()
            .iter()
            .map(|b| {
                unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<[f32; 4]>(), (N / 2).pow(3)) }.to_vec()
            })
            .collect();
        let (volume, w) = ((2.0 * H as f64).powi(3), kept(1.0).min(1.0 - 6e-4) as f64);
        let sum = |f: &dyn Fn(usize) -> f64| (0..(N / 2).pow(3)).map(f).sum::<f64>() * volume;
        // Scattered once; of that light, met again; hits after that.
        let [first, second, later] = [
            sum(&|i| books[0][i][1] as f64 / w),
            sum(&|i| books[1][i][1] as f64 * books[0][i][3] as f64),
            sum(&|i| books[2][i][1] as f64 * books[0][i][3] as f64),
        ];
        // A sheet of sunlight wide enough for the box, followed.
        let paths = 400_000u64;
        let wide = SIZE * 1.8;
        let (one, two, more) = (0..paths)
            .into_par_iter()
            .map(|i| {
                let mut seed = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut dice = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / (1 << 24) as f32
                };
                let side = [1.0f32, 0.0, 0.0];
                let up = [0.0, -to[2], to[1]];
                let (a, b) = ((dice() - 0.5) * wide, (dice() - 0.5) * wide);
                let mut d = to.map(|x| -x);
                let mut p: [f32; 3] =
                    std::array::from_fn(|k| SIZE / 2.0 + to[k] * SIZE * 1.8 + a * side[k] + b * up[k]);
                let mut hits = 0u32;
                'on: loop {
                    loop {
                        // Straight to the box if it is still ahead.
                        let (mut near, mut far) = (0.0f32, f32::MAX);
                        for k in 0..3 {
                            if d[k].abs() < 1e-9 {
                                if p[k] < 0.0 || p[k] > SIZE {
                                    break 'on;
                                }
                                continue;
                            }
                            let (x, y) = ((0.0 - p[k]) / d[k], (SIZE - p[k]) / d[k]);
                            near = near.max(x.min(y));
                            far = far.min(x.max(y));
                        }
                        if near >= far {
                            break 'on;
                        }
                        let go = near + 1e-4 - (1.0 - dice()).ln() / cloud.1;
                        if go > far {
                            break 'on;
                        }
                        for k in 0..3 {
                            p[k] += go * d[k];
                        }
                        if dice() * cloud.1 < cloud.at(p) {
                            break;
                        }
                    }
                    hits += 1;
                    if hits > 1 && dice() as f64 > w {
                        break;
                    }
                    let z = 1.0 - 2.0 * dice();
                    let (r, a) = ((1.0 - z * z).max(0.0).sqrt(), dice() * std::f32::consts::TAU);
                    d = [r * a.cos(), r * a.sin(), z];
                }
                ((hits > 0) as u64, (hits > 1) as u64, hits.saturating_sub(2) as u64)
            })
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let real = [one, two, more].map(|x| x as f64 / paths as f64 * (wide as f64).powi(2) * std::f64::consts::PI);
        println!(
            "BOOKS {name:14}: scattered {first:.1} / {:.1} = {:.3}, of it again {:.3} / {:.3}, then each on average {:.2} / {:.2} times more",
            real[0],
            first / real[0],
            second / first,
            real[1] / real[0],
            later / second,
            real[2] / real[1]
        );
    }
}

/// A fire inside a cloud, and a wall through the middle of it: each half shows its own light, and as good as nothing
/// comes through the wall.
#[test]
fn fires_and_walls_in_clouds_are_close_to_real() {
    for (name, wall, light) in [
        ("fire", false, Light::Fire([SIZE / 2.0 - 2.5, 5.0, 6.0])),
        ("fire beside a wall", true, Light::Fire([SIZE / 2.0 - 2.5, 5.0, 6.0])),
        ("sun beside a wall", true, Light::Sun([-0.8, -0.3, 0.52])),
    ] {
        for color in [0.15, 0.6] {
            let mut cloud = Cloud::thick(1.0);
            cloud.3 = wall;
            let real = cloud.real(kept(color), light, 1024);
            let (ours, real) = (soft(&like(cloud.ours(color, light), &real)), soft(&real));
            // Pixels beside the wall see both halves.
            let half = |v: &Picture, left: bool| {
                (0..W * W)
                    .filter(|i| if left { i % W < W / 2 - 3 } else { i % W > W / 2 + 2 })
                    .filter_map(|i| v[i])
                    .collect::<Vec<_>>()
            };
            let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
            let [left, right] = [true, false].map(|l| (mean(&half(&ours, l)), mean(&half(&real, l))));
            println!(
                "FIRE {name} {color}: near side {:.5} / {:.5}, far side {:.5} / {:.5}",
                left.0, left.1, right.0, right.1
            );
            assert!((0.75..1.33).contains(&(left.0 / left.1)), "{name} {color}: near side {} of real", left.0 / left.1);
            if wall {
                assert!(
                    (right.0 - right.1).abs() < 0.05 * left.1,
                    "{name} {color}: {} comes through the wall, really {}",
                    right.0,
                    right.1
                );
            } else {
                assert!(
                    (0.67..1.5).contains(&(right.0 / right.1)),
                    "{name} {color}: far side {} of real",
                    right.0 / right.1
                );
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
            let off = level(&soft(&like(cloud.ours(color, light), &real)), 0.5) / level(&soft(&real), 0.5);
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
            look: SmokeLook { phase: 0.0, light: SmokeLight::Followed },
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
    // The sunlit floor around the shadow gives back a quarter from below, up to 0.29 of what a thin body has with the
    // sun.
    assert!(shaded < 0.3 * alone, "{shaded} under another cloud, {alone} without");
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
            look: SmokeLook { phase: 0.0, light: SmokeLight::Followed },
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

/// The grey whose thick cloud keeps this share of the light at each bounce: `kept` the other way round, for smoke that
/// sends a share `g` on forward.
fn grey(share: f32, g: f32) -> u8 {
    let s = ((1.0 - share) / (1.0 - g * share)).sqrt();
    ((1.0 - s) * (1.0 - 0.139 * s) / (1.0 + 1.17 * s) * 255.0).round() as u8
}

/// Thin and thick slabs in the sun, against Cycles with up to 1024 bounces: greys that keep 0.24, 0.48 and 0.726 of the
/// light at each bounce. Veils used to be up to five times too bright, and dense smoke lost its bright skin between the
/// cells.
#[test]
fn slabs_in_the_sun_are_as_bright_as_real() {
    let real: [(&str, f32, [f32; 3]); 15] = [
        ("front", 0.02, [0.000428, 0.000853, 0.001319]),
        ("front", 0.5, [0.008070, 0.020047, 0.038133]),
        ("front", 2.0, [0.014632, 0.042973, 0.106707]),
        ("front", 8.0, [0.015068, 0.045884, 0.123720]),
        ("front60", 0.02, [0.000576, 0.001166, 0.001804]),
        ("front60", 0.5, [0.009012, 0.021695, 0.040099]),
        ("front60", 2.0, [0.012629, 0.034188, 0.078391]),
        ("front60", 8.0, [0.012988, 0.035428, 0.083363]),
        ("side", 0.02, [0.000715, 0.001458, 0.002242]),
        ("side", 0.5, [0.006457, 0.014995, 0.027119]),
        ("side", 2.0, [0.006724, 0.016543, 0.033352]),
        ("side", 8.0, [0.006951, 0.016882, 0.034361]),
        ("behind60", 0.02, [0.001520, 0.003054, 0.004659]),
        ("behind60", 0.5, [0.020444, 0.045861, 0.078479]),
        ("behind60", 2.0, [0.012140, 0.033551, 0.077777]),
    ];
    let (mut off, mut worst) = (0.0f32, (1.0f32, String::new()));
    for (light, deep, want) in &real {
        let to = match *light {
            "front" => [0.0, -1.0, 0.0],
            "front60" => [0.8660254, -0.5, 0.0],
            "side" => [0.9848078, -0.1736482, 0.0],
            _ => [0.8660254, 0.5, 0.0],
        };
        let cells = (0..N * N * N)
            .map(|i| {
                let p = [i % N, i / N % N, i / N / N];
                if (32..40).contains(&p[1]) && [p[0], p[2]].iter().all(|x| (2..N - 2).contains(x)) {
                    deep / 2.0
                } else {
                    0.0
                }
            })
            .collect();
        let cloud = Cloud(cells, deep / 2.0, 0.35, false);
        for (color, want) in [0.24, 0.48, 0.726].map(|w| grey(w, 0.35)).into_iter().zip(want) {
            let all = cloud.ours(color as f32 / 255.0, Light::Sun(to));
            let seen = (31..41).flat_map(|y| (31..41).map(move |x| y * W + x)).map(|i| all[i]).sum::<f32>() / 100.0;
            let x = seen / want;
            off += x.ln().abs();
            if x.ln().abs() > worst.0.ln().abs() {
                worst = (x, format!("{light}, {deep} deep, grey {color}"));
            }
            assert!((0.6..1.67).contains(&x), "{light}, {deep} deep, grey {color}: {x} of real");
        }
    }
    let typical = (off / (3 * real.len()) as f32).exp();
    println!("typical factor off {typical}, worst {} at {}", worst.0, worst.1);
    assert!(typical < 1.2, "typically off by a factor of {typical}");
}

/// What an even slab of thin smoke gives back can be worked out by hand: light bounces once, so it is sunlight times
/// the share kept, the phase and a short integral. Prints the share that our formula stands for, which in nature is
/// never above 1, for four greys, six depths and six lights.
#[test]
#[ignore]
fn table_of_slabs() {
    use std::f32::consts::PI;
    let g = 0.35f32;
    for (name, to) in [
        ("sky", None),
        ("front", Some([0.0, -1.0, 0.0f32])),
        ("front60", Some([0.8660254, -0.5, 0.0])),
        ("behind60", Some([0.8660254, 0.5, 0.0])),
        ("side", Some([0.9848078, -0.1736482, 0.0])),
        ("behind", Some([0.1736482, 0.9848078, 0.0])),
    ] {
        for color in [64u8, 115, 165, 230] {
            for deep in [0.02f32, 0.1, 0.5, 2.0, 8.0, 30.0] {
                let cells = (0..N * N * N)
                    .map(|i| {
                        let p = [i % N, i / N % N, i / N / N];
                        if (32..40).contains(&p[1]) && [p[0], p[2]].iter().all(|x| (2..N - 2).contains(x)) {
                            deep / 2.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let all =
                    Cloud(cells, deep / 2.0, g, false).ours(color as f32 / 255.0, to.map_or(Light::Even, Light::Sun));
                let seen = (31..41).flat_map(|y| (31..41).map(move |x| y * W + x)).map(|i| all[i]).sum::<f32>() / 100.0;
                let exact = match to {
                    // Half of what a level look scatters toward us comes from above, half from ground that gives back a
                    // quarter.
                    None => 0.625 * (1.0 - (-deep).exp()),
                    Some(d) => {
                        let (c, m) = (d[1], d[1].abs());
                        let k = 1.0 + g * g - 2.0 * g * c;
                        PI * (1.0 - g * g) / (4.0 * PI * k * k.sqrt())
                            * if c < 0.0 {
                                (1.0 - (-deep * (1.0 + 1.0 / m)).exp()) / (1.0 + 1.0 / m)
                            } else {
                                ((-deep).exp() - (-deep / m).exp()) / (1.0 / m - 1.0)
                            }
                    }
                };
                println!("SLAB preview {name} {color} {deep} {seen:.6} {:.4}", seen / exact);
            }
        }
    }
}

/// Shapes that no number was fitted to: a soft ball and a slab with holes. Writes the light of every pixel for
/// comparing with Blender, with STOKED_SHAPES naming the folder.
#[test]
#[ignore]
fn pictures_of_shapes() {
    let Some(out) = std::env::var_os("STOKED_SHAPES").map(std::path::PathBuf::from) else { return };
    let ease = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    for (shape, deep) in [("ball", 1.0f32), ("ball", 4.0), ("ball", 16.0), ("holes", 0.5), ("holes", 4.0)] {
        let cells: Vec<f32> = (0..N * N * N)
            .map(|i| {
                let q = [i % N, i / N % N, i / N / N];
                let p = q.map(|x| (x as f32 + 0.5) * H - SIZE / 2.0);
                if shape == "ball" {
                    deep / 4.0 * (1.0 - ease(p.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.5))
                } else if (32..40).contains(&q[1]) && [q[0], q[2]].iter().all(|x| (2..N - 2).contains(x)) {
                    let wave = |x: f32| (x * std::f32::consts::TAU / 6.0).sin();
                    deep / 2.0 * ease((wave(p[0]) * wave(p[2]) + 0.3) / 0.6)
                } else {
                    0.0
                }
            })
            .collect();
        let most = cells.iter().copied().fold(0.0, f32::max);
        let cloud = Cloud(cells, most, 0.35, false);
        for (light, to) in [
            ("sky", None),
            ("front60", Some([0.8660254, -0.5, 0.0f32])),
            ("side", Some([0.9848078, -0.1736482, 0.0])),
            ("behind", Some([0.1736482, 0.9848078, 0.0])),
        ] {
            let to = to.map_or(Light::Even, Light::Sun);
            // Black smoke gives what shines through.
            let through = if light == "sky" { cloud.ours(0.0, to) } else { vec![0.0; W * W] };
            for (color, share) in [(90, 0.37), (140, 0.61)] {
                let seen: Vec<u8> = cloud
                    .ours(grey(share, 0.35) as f32 / 255.0, to)
                    .iter()
                    .zip(&through)
                    .flat_map(|(a, b)| (a - b).to_le_bytes())
                    .collect();
                std::fs::write(out.join(format!("{shape}_{deep}_{light}_{color}.f32")), seen).unwrap();
            }
        }
    }
}
