//! From grains to something to look at. A grain of the simulation stands for a pinch of real ones: where they lie
//! together they get one rough skin, and where they fly each breaks up into chips.
use crate::grains::{Pile, Saved};
use glam::Vec3;
use rayon::prelude::*;
use stoked_core::math::Same;
use stoked_core::{Diagnostic, rng::scramble};
use stoked_sim::grains::Grit;

/// Reach of a grain's share of the skin, in gaps between grains.
const REACH: f32 = 1.8;
/// A grain alone gives 1 at its middle and packed ones about 3.7 together.
const SKIN: f32 = 1.25;
/// Chips of a grain on its own, of one at the edge of the skin, and most in all. Fewer chips are larger, so that as
/// much stays hidden behind them.
const EACH: [f32; 2] = [48.0, 4.0];
const CHIPS: usize = 6_000_000;
/// Widest chip of a flying grain, in gaps between grains.
const WIDE: f32 = 0.6;

fn part(h: u64, k: u32) -> f32 {
    ((h >> (k * 10)) & 1023) as f32 / 1023.0
}
fn chance(id: u32, k: u64) -> u64 {
    scramble((id as u64) << 8 | k)
}

struct Bins {
    n: [usize; 3],
    lo: Vec3,
    s: f32,
    start: Vec<u32>,
    p: Vec<Vec3>,
    who: Vec<u32>,
    big: Vec<f32>,
}
impl Bins {
    fn new(all: &[(Vec3, u32)], ids: &[Saved], rough: &[f64], s: f32) -> Self {
        let [lo, hi] = all
            .par_iter()
            .map(|x| [x.0, x.0])
            .reduce(|| [Vec3::INFINITY, Vec3::NEG_INFINITY], |a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        let lo = lo - 3.0 * s;
        let n = ((hi - lo) / s).to_array().map(|x| x.ceil() as usize + 4);
        let at = |p: Vec3| {
            let c = (p - lo) / s;
            (c.z as usize * n[1] + c.y as usize) * n[0] + c.x as usize
        };
        let mut order: Vec<(u32, u32)> = all.par_iter().enumerate().map(|(i, x)| (at(x.0) as u32, i as u32)).collect();
        order.par_sort_unstable();
        let cells = n.iter().product::<usize>();
        let mut start = vec![0u32; cells + 1];
        for (c, _) in &order {
            start[*c as usize + 1] += 1;
        }
        for i in 0..cells {
            start[i + 1] += start[i];
        }
        // Unequal sizes make the skin rough. What falls apart in the air, less than half packed, has no skin.
        let firm = |g: &Saved| {
            let t = ((g.dense as f32 / 128.0 - 0.3) / 0.25).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        Self {
            n,
            lo,
            s,
            start,
            p: order.par_iter().map(|o| all[o.1 as usize].0).collect(),
            who: order.par_iter().map(|o| all[o.1 as usize].1).collect(),
            big: order
                .par_iter()
                .map(|o| {
                    let g = &ids[all[o.1 as usize].1 as usize];
                    firm(g) * (1.0 + rough[g.kind as usize] as f32 * 0.9 * (part(chance(g.id, 1), 0) - 0.5))
                })
                .collect(),
        }
    }
    /// Grains within reach of `x`, by their number here, and how near they are (1 to 0).
    fn near(&self, x: Vec3, mut f: impl FnMut(usize, f32)) {
        let r = REACH * self.s;
        let k = 1.0 / (r * r);
        let (a, b) = (((x - r - self.lo) / self.s).max(Vec3::ZERO), (x + r - self.lo) / self.s);
        for z in a.z as usize..=(b.z.max(0.0) as usize).min(self.n[2] - 1) {
            for y in a.y as usize..=(b.y.max(0.0) as usize).min(self.n[1] - 1) {
                let row = (z * self.n[1] + y) * self.n[0];
                let (i, j) = (
                    self.start[row + (a.x as usize).min(self.n[0] - 1)],
                    self.start[row + (b.x.max(0.0) as usize).min(self.n[0] - 1) + 1],
                );
                for i in i as usize..j as usize {
                    let t = 1.0 - self.p[i].distance_squared(x) * k;
                    if t > 0.0 {
                        f(i, t);
                    }
                }
            }
        }
    }
    /// What heap.metal does, on the processor: every heap a test draws is held against it, to the last bit on NVIDIA;
    /// Metal's own compiler may round otherwise.
    #[cfg(test)]
    fn full(&self, x: Vec3) -> f32 {
        let mut sum = 0.0;
        self.near(x, |i, t| sum += t * t * t * self.big[i]);
        sum
    }
    #[cfg(test)]
    fn check(&self, full: &[f32], around: &[f32]) {
        let node = |i: usize| {
            self.lo
                + Vec3::new(
                    (i % self.n[0]) as f32,
                    (i / self.n[0] % self.n[1]) as f32,
                    (i / (self.n[0] * self.n[1])) as f32,
                ) * self.s
        };
        let off = full
            .par_iter()
            .enumerate()
            .map(|(i, f)| (self.full(node(i)), *f))
            .chain(self.p.par_iter().zip(around).map(|(p, f)| (self.full(*p), *f)))
            .filter(|(a, b)| if cfg!(target_os = "linux") { a.to_bits() != b.to_bits() } else { (a - b).abs() > 1e-4 })
            .count();
        println!("heap: {} nodes, {} grains, {off} differ", full.len(), around.len());
        assert_eq!(off, 0);
    }
}

impl Pile {
    /// Which of its two colors a grain shows: 0 dry, 1 that of the inside.
    pub(crate) fn wet(&self, g: &Saved) -> f32 {
        let k = g.kind as usize;
        let wet = (self.home[g.id as usize][3] / self.crust[k] as f32 - 0.5 + 0.8 * (part(chance(g.id, 2), 1) - 0.5))
            .clamp(0.0, 1.0);
        // `harm` is the shear it has been through: what tumbles is mixed, and shows what was inside.
        if self.wears[k].is_finite() {
            1.0 - (1.0 - wet) * (-(g.harm as f32 / 255.0) / self.wears[k] as f32).exp_()
        } else {
            wet
        }
    }
    /// The heap at `frame`; `None` if nothing is there.
    pub fn look(&self, frame: i32) -> Result<Option<Grit>, Diagnostic> {
        if let Some(l) = &self.field {
            return self.snow(l, frame).map(Some);
        }
        let marks = std::env::var_os("STOKED_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let told = |what: &str| {
            if marks {
                eprintln!("  heap {frame} {what:<8}{:7.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        };
        let ids = self.load(frame)?;
        if ids.is_empty() {
            return Ok(None);
        }
        told("read");
        let all: Vec<(Vec3, u32)> =
            ids.par_iter().enumerate().map(|(i, g)| (self.place(g).as_vec3(), i as u32)).collect();
        let s = self.gap as f32;
        let b = Bins::new(&all, &ids, &self.rough, s);
        let n = b.n;
        let node = |x: usize, y: usize, z: usize| b.lo + Vec3::new(x as f32, y as f32, z as f32) * s;
        told("sort");
        let places: Vec<[f32; 3]> = b.p.iter().map(|p| p.to_array()).collect();
        let [full, around] = stoked_sim::heap::full(n, b.lo.to_array(), s, REACH, &b.start, &places, &b.big)?;
        #[cfg(test)]
        b.check(&full, &around);
        told("field");
        // Surface nets: one point in each cell the skin passes through, a quad across each edge it cuts.
        let at = |x: usize, y: usize, z: usize| (z * n[1] + y) * n[0] + x;
        let layers: Vec<Vec<(u32, Vec3)>> = (0..n[2] - 1)
            .into_par_iter()
            .map(|z| {
                let mut out = vec![];
                for y in 0..n[1] - 1 {
                    for x in 0..n[0] - 1 {
                        let v: [f32; 8] =
                            std::array::from_fn(|c| full[at(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2))] - SKIN);
                        let inside = v.iter().filter(|v| **v > 0.0).count();
                        if inside == 0 || inside == 8 {
                            continue;
                        }
                        let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                        for (a, c) in [
                            (0, 1),
                            (2, 3),
                            (4, 5),
                            (6, 7),
                            (0, 2),
                            (1, 3),
                            (4, 6),
                            (5, 7),
                            (0, 4),
                            (1, 5),
                            (2, 6),
                            (3, 7),
                        ] {
                            if (v[a] > 0.0) != (v[c] > 0.0) {
                                let corner = |c: usize| Vec3::new((c & 1) as f32, (c >> 1 & 1) as f32, (c >> 2) as f32);
                                sum += corner(a).lerp(corner(c), v[a] / (v[a] - v[c]));
                                count += 1.0;
                            }
                        }
                        out.push((at(x, y, z) as u32, node(x, y, z) + sum / count * s));
                    }
                }
                out
            })
            .collect();
        let first: Vec<u32> = layers
            .iter()
            .scan(0, |a, l| {
                let x = *a;
                *a += l.len() as u32;
                Some(x)
            })
            .collect();
        let find = |x: usize, y: usize, z: usize| {
            let k = at(x, y, z) as u32;
            first[z] + layers[z].binary_search_by_key(&k, |v| v.0).expect("a cell the skin passes through") as u32
        };
        let mut triangles: Vec<[u32; 3]> = (1..n[2] - 1)
            .into_par_iter()
            .flat_map_iter(|z| {
                let mut out = vec![];
                for y in 1..n[1] - 1 {
                    for x in 1..n[0] - 1 {
                        let here = full[at(x, y, z)] > SKIN;
                        let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
                            if flip { out.extend([[a, c, b], [a, d, c]]) } else { out.extend([[a, b, c], [a, c, d]]) }
                        };
                        if here != (full[at(x + 1, y, z)] > SKIN) {
                            quad(find(x, y - 1, z - 1), find(x, y, z - 1), find(x, y, z), find(x, y - 1, z), !here);
                        }
                        if here != (full[at(x, y + 1, z)] > SKIN) {
                            quad(find(x - 1, y, z - 1), find(x - 1, y, z), find(x, y, z), find(x, y, z - 1), !here);
                        }
                        if here != (full[at(x, y, z + 1)] > SKIN) {
                            quad(find(x - 1, y - 1, z), find(x, y - 1, z), find(x, y, z), find(x - 1, y, z), !here);
                        }
                    }
                }
                out
            })
            .collect();
        told("mesh");
        // Fine material lies smooth: draw each point toward its neighbors.
        let mut place: Vec<Vec3> = layers.par_iter().flatten().map(|v| v.1).collect();
        let calm = 1.0
            - ids.iter().step_by(ids.len().div_ceil(1000)).map(|g| self.rough[g.kind as usize]).sum::<f64>() as f32
                / ids.iter().step_by(ids.len().div_ceil(1000)).count() as f32;
        for turn in 0..(calm * calm * 24.0).round() as usize {
            let k = if turn % 2 == 0 { 0.6 } else { -0.45 + 0.3 * calm * calm };
            let mut sum = vec![(Vec3::ZERO, 0f32); place.len()];
            for t in &triangles {
                for i in 0..3 {
                    let (a, b) = (t[i] as usize, t[(i + 1) % 3] as usize);
                    sum[a].0 += place[b];
                    sum[a].1 += 1.0;
                }
            }
            place.par_iter_mut().zip(&sum).for_each(|(p, (s, n))| {
                if *n > 0.0 {
                    *p = p.lerp(*s / *n, k);
                }
            });
        }
        told("smooth");
        // Dry on top, moist below, with an uneven edge between.
        let tint = |g: &Saved| {
            let [dry, moist] = self.colors[g.kind as usize];
            let k = 0.88 + 0.24 * part(chance(g.id, 2), 0);
            let wet = self.wet(g);
            [0, 1, 2].map(|a| (dry[a] as f32 * (1.0 - wet) + moist[a] as f32 * wet) * k)
        };
        let far = |g: &Saved, now: Vec3| {
            let h = self.home[g.id as usize];
            now - Vec3::new(h[0], h[1], h[2])
        };
        // Color of all grains near a point; how far it came from the nearest one alone.
        type Point = ([f32; 3], [f32; 3], [f32; 3], [f32; 3]);
        let mut skin: Vec<Point> = place
            .par_iter()
            .map(|p| {
                let (mut up, mut color, mut sum, mut best) = (Vec3::ZERO, Vec3::ZERO, 0.0, (0.0, 0));
                b.near(*p, |i, t| {
                    let w = t * t * b.big[i];
                    up += (*p - b.p[i]) * w;
                    color += Vec3::from(tint(&ids[b.who[i] as usize])) * w;
                    sum += w;
                    if t > best.0 {
                        best = (t, i);
                    }
                });
                let g = &ids[b.who[best.1] as usize];
                (
                    p.to_array(),
                    up.normalize_or(Vec3::Z).to_array(),
                    (color / sum.max(1e-9)).to_array(),
                    if sum > 0.0 { far(g, b.p[best.1]) } else { Vec3::ZERO }.to_array(),
                )
            })
            .collect();
        told("colors");
        // Chips: many for a grain on its own, a few on the skin so that its edge is not a smooth line.
        let grains: Vec<(u32, bool)> = around
            .par_iter()
            .enumerate()
            .filter_map(|(i, f)| {
                let f = *f;
                if f < SKIN * 1.02 {
                    Some((i as u32, true))
                } else if f < SKIN * 1.9 {
                    Some((i as u32, false))
                } else {
                    None
                }
            })
            .collect();
        let (loose, edge) = (grains.iter().filter(|g| g.1).count(), grains.iter().filter(|g| !g.1).count());
        let budget = (CHIPS as f32 / (loose as f32 * EACH[0] + edge as f32 * EACH[1]).max(1.0)).min(1.0);
        let grown = budget.powf_(-0.5).min(3.0);
        let grain = self.grain.iter().copied().fold(0.0, f64::max) as f32;
        let chips: Vec<([Point; 4], [f32; 3])> = grains
            .par_iter()
            .flat_map_iter(|(i, alone)| {
                let (p, g) = (b.p[*i as usize], &ids[b.who[*i as usize] as usize]);
                let want = if *alone { EACH[0] } else { EACH[1] } * budget;
                let count = want as usize + (part(chance(g.id, 3), 1) < want.fract()) as usize;
                let (tint, far, big, rough) = (
                    tint(g),
                    far(g, p).to_array(),
                    self.grain[g.kind as usize] as f32,
                    self.rough[g.kind as usize] as f32,
                );
                // The pinch fills its share of space, which grows as its surroundings thin, and blends with those of
                // its neighbors.
                let apart = (1.0 / (g.dense as f32 / 128.0).max(0.008)).cbrt_().max(1.0);
                // While the shutter is open, half a frame, a flying chip is smeared along its way.
                let way = Vec3::from(g.v.map(f32::from)) * self.span as f32 * 0.5;
                let long = way.length();
                // Its real grains hide a fixed area among them, however far apart they are and however many of them it
                // stands for. The chips share that, and are pointed, so they need a quarter more.
                let each = 1.24 * self.hides[g.kind as usize] as f32 * s * s * s / want.max(1.0);
                // Light falls on a stream as on one soft body: its chips face mostly out of it.
                let mut out = Vec3::ZERO;
                if *alone {
                    b.near(p, |i, t| out += (p - b.p[i]) * t);
                }
                let out = out.normalize_or_zero();
                (0..count).map(move |k| {
                    let h = chance(g.id, 10 + k as u64);
                    let q = chance(g.id, 1060 + k as u64);
                    let r = |a| 2.0 * part(h, a) - 1.0;
                    let t = |a| 2.0 * part(q, a) - 1.0;
                    // Mostly small ones, few large.
                    // Now and then a clod.
                    let clod = if *alone && k == 0 && rough > 0.3 {
                        (part(chance(g.id, 5), 0) - 0.8).max(0.0) * 5.0
                    } else {
                        0.0
                    };
                    let size = (s * grown * (0.045 + (0.04 + 0.2 * rough) * part(h, 3).powi_(4))).max(big * 0.5);
                    let mid = p + if *alone {
                        Vec3::new(r(0) + t(0), r(1) + t(1), r(2) + t(2)) * 0.7 * s * apart
                    } else {
                        Vec3::new(r(0), r(1), r(2)) * s * 0.75
                    };
                    if *alone {
                        // As wide as its share asks for, but a chip and no slab. Unequal, so that the fall has thick
                        // and thin threads.
                        let share = each * (0.4 + 1.8 * part(h, 3).powi_(2));
                        let wide = (2.0 * share / (long * long + 2.0 * share).sqrt()).min(WIDE * s)
                            + 0.9 * s * clod * clod * rough;
                        let a = way.normalize_or(Vec3::new(t(0), t(1), t(2)).normalize_or(Vec3::X));
                        let c = Vec3::new(t(0), t(1), t(2)).cross(a).normalize_or(a.any_orthonormal_vector());
                        let d = a.cross(c);
                        let k = 0.88 + 0.24 * part(h, 4);
                        let color = tint.map(|x| x * k);
                        let half = 0.5 * (long + wide);
                        let far = [1e9; 3]; // loose: hardly shades its neighbors
                        let corner = |along: f32, side: Vec3| {
                            (
                                (mid + a * along * half + side * 0.5 * wide).to_array(),
                                (side * 0.8 + a * 0.3 * along + out).normalize_or(Vec3::Z).to_array(),
                                color,
                                far,
                            )
                        };
                        return (
                            [
                                corner(1.0, c * 0.2),
                                corner(-1.0, c),
                                corner(-0.8, d * 0.8 - c * 0.5),
                                corner(-0.9, -d * 0.9 - c * 0.45),
                            ],
                            [0.0; 3],
                        );
                    }
                    let a = Vec3::new(t(0), t(1), t(2)).normalize_or(Vec3::X);
                    let c = a.any_orthonormal_vector();
                    let d = a.cross(c);
                    let k = 0.75 + 0.5 * part(h, 4);
                    let color = tint.map(|x| x * k);
                    let corner =
                        |v: Vec3| ((mid + v * size).to_array(), v.normalize_or(Vec3::Z).to_array(), color, far);
                    (
                        [
                            corner(a),
                            corner(c * 0.94 - a * 0.33),
                            corner(d * 0.8 - c * 0.5 - a * 0.33),
                            corner(-d * 0.9 - c * 0.45 - a * 0.3),
                        ],
                        g.v.map(f32::from),
                    )
                })
            })
            .collect();
        told("chips");
        // What flows in one body smears while the shutter is open, and so do the chips on its skin. Those in flight are
        // drawn smeared already.
        let mut speed: Vec<[f32; 3]> = place
            .par_iter()
            .map(|p| {
                let (mut v, mut sum) = (Vec3::ZERO, 0.0);
                b.near(*p, |i, t| {
                    let w = t * t * b.big[i];
                    v += Vec3::from(ids[b.who[i] as usize].v.map(f32::from)) * w;
                    sum += w;
                });
                (v / sum.max(1e-9)).to_array()
            })
            .collect();
        speed.par_extend(chips.par_iter().flat_map_iter(|c| [c.1; 4]));
        let base = skin.len() as u32;
        triangles.par_extend(chips.par_iter().enumerate().flat_map_iter(|(i, _)| {
            let i = base + i as u32 * 4;
            [[i, i + 1, i + 2], [i, i + 2, i + 3], [i, i + 3, i + 1], [i + 1, i + 3, i + 2]]
        }));
        skin.par_extend(chips.par_iter().flat_map_iter(|c| c.0));
        if marks {
            eprintln!(
                "  heap {frame} {} grains, {} nodes, {} points of the skin, {} chips",
                ids.len(),
                full.len(),
                base,
                chips.len()
            );
        }
        told("all");
        Ok(Some(Grit {
            packed: vec![],
            points: skin.par_iter().map(|p| p.0).collect(),
            normals: skin.par_iter().map(|p| p.1).collect(),
            colors: skin.par_iter().map(|p| p.2).collect(),
            drift: skin.par_iter().map(|p| p.3).collect(),
            triangles,
            grain,
            gap: s,
            deep: 0.0,
            speed,
        }))
    }
}
