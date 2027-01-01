//! What lies in a field, drawn. Where nothing came near, the shape it was given stays as it is. Grains that moved but
//! kept their neighbors carry that smooth surface along with them, so a dent stays smooth; only where neighbors parted
//! does the surface follow the grains themselves, and break up. What flies or lies alone becomes crumbs of its own
//! width.
use crate::{
    field::{CHUNK, Spot3},
    grains::{Lying, Pile},
};
#[cfg(test)]
use glam::Mat3;
use glam::{Quat, Vec3};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, RwLock},
};
use stoked_core::math::Same;
use stoked_core::{DVec3, Diagnostic, rng::scramble};
use stoked_sim::{
    grains::Grit,
    snow::{BINS, Grain, Place, Skin, Snow, Tile},
};

/// Reach of a grain, in gaps between grains, and what packed ones add up to at any place.
const REACH: f32 = 1.8;
const FULL: f32 = 3.72;
/// Cells of the skin per gap, along a chunk, and nodes with two to spare on each side.
const FINE: usize = 2;
/// The skin is made in tiles, this many chunks along a side.
const TILE: i32 = 2;
const CELLS: usize = (CHUNK * TILE) as usize * 2 * FINE;
const CRUMBS: f32 = 700_000.0;

/// Corners of an icosahedron, and its faces.
#[allow(clippy::approx_constant)] // The golden ratio; the standard library's own came after the oldest Rust we build with.
fn corners() -> [Vec3; 12] {
    let t = 1.618_034f32;
    [
        [-1., t, 0.],
        [1., t, 0.],
        [-1., -t, 0.],
        [1., -t, 0.],
        [0., -1., t],
        [0., 1., t],
        [0., -1., -t],
        [0., 1., -t],
        [t, 0., -1.],
        [t, 0., 1.],
        [-t, 0., -1.],
        [-t, 0., 1.],
    ]
    .map(|p| Vec3::from(p).normalize())
}
const FACES: [[u32; 3]; 20] = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
];

/// Distances to the shape a field was given, kept by chunk once worked out.
#[derive(Default)]
pub struct Shape {
    chunks: RwLock<HashMap<Spot3, Arc<Vec<f32>>>>,
    /// How many grains each chunk began with.
    born: std::sync::OnceLock<HashMap<Spot3, usize>>,
    /// Grains that lie still, by tile, from the frame on in which they came to rest.
    runs: std::sync::OnceLock<Vec<Rest>>,
    /// Tiles whose grains all lie still look the same in every frame.
    sheets: RwLock<HashMap<Spot3, (u64, Arc<Sheet>)>>,
    /// What makes them, with the given shape as far as it was asked for.
    card: Mutex<Option<Snow>>,
}
struct Rest {
    tile: Spot3,
    at: std::ops::Range<usize>,
    from: i32,
    to: i32,
    /// How many are where they began.
    calm: usize,
    /// Tiles beside its own that its skin reaches into.
    over: Vec<Spot3>,
}
/// The grains of one tile: those that move, and runs of those at rest.
#[derive(Default)]
struct Group<'a> {
    live: &'a [(Spot3, Bit)],
    rest: Vec<u32>,
}
const SIDE: usize = (CHUNK * TILE) as usize * 2 + 1;
thread_local! { static LAST: RefCell<Option<(usize, Spot3, Arc<Vec<f32>>)>> = const { RefCell::new(None) }; }
struct Given<'a> {
    lying: &'a Lying,
    min: DVec3,
    gap: f64,
    wide: f64,
}
impl Given<'_> {
    /// Work out these chunks, all at once, unless they are known.
    fn fill(&self, all: impl IntoIterator<Item = Spot3>) -> Result<(), Diagnostic> {
        let mut new: Vec<Spot3> = {
            let known = self.lying.shape.chunks.read().unwrap();
            all.into_iter().filter(|c| !known.contains_key(c)).collect()
        };
        new.sort_unstable();
        new.dedup();
        if new.is_empty() {
            return Ok(());
        }
        let band = 3.0 * self.gap;
        let mut out = vec![vec![band as f32; SIDE.pow(3)]; new.len()];
        let low = |c: &Spot3| self.min + DVec3::from(c.map(f64::from)) * self.wide;
        for b in &self.lying.beds {
            let [a, z] = b.body.bounds();
            let (at, corners): (Vec<usize>, Vec<DVec3>) = new
                .iter()
                .map(low)
                .enumerate()
                .filter(|(_, lo)| !((*lo + self.wide + band).cmplt(a).any() || (*lo - band).cmpgt(z).any()))
                .unzip();
            if at.is_empty() {
                continue;
            }
            for (i, far) in at.iter().zip(b.body.cubes(&corners, SIDE, self.gap)?.chunks_exact(SIDE.pow(3))) {
                for (o, d) in out[*i].iter_mut().zip(far) {
                    *o = o.min(*d);
                }
            }
            #[cfg(test)]
            tests::check_cubes(b, &corners, self.gap);
        }
        self.lying.shape.chunks.write().unwrap().extend(new.into_iter().zip(out.into_iter().map(Arc::new)));
        Ok(())
    }
    fn chunk(&self, c: Spot3) -> Result<Arc<Vec<f32>>, Diagnostic> {
        self.fill([c])?;
        Ok(self.lying.shape.chunks.read().unwrap()[&c].clone())
    }
    /// Signed distance at a place, no further than three gaps.
    fn at(&self, p: Vec3) -> f32 {
        let q = (p - self.min.as_vec3()) / self.wide as f32;
        let f = q.floor();
        let c = [f.x as i32, f.y as i32, f.z as i32];
        let me = std::ptr::from_ref(self.lying) as usize;
        LAST.with_borrow_mut(|l| {
            if !l.as_ref().is_some_and(|l| l.0 == me && l.1 == c) {
                *l = Some((me, c, self.chunk(c).unwrap_or_else(|e| panic!("{}", e.message))));
            }
            let v = &l.as_ref().unwrap().2;
            let x = (q - f) * (SIDE - 1) as f32;
            let i = x.floor().min(Vec3::splat((SIDE - 2) as f32));
            let t = x - i;
            let at = (i.z as usize * SIDE + i.y as usize) * SIDE + i.x as usize;
            let row = |k: usize| v[k] + (v[k + 1] - v[k]) * t.x;
            let slab = |k: usize| {
                let (a, b) = (row(k), row(k + SIDE));
                a + (b - a) * t.y
            };
            let (a, b) = (slab(at), slab(at + SIDE * SIDE));
            a + (b - a) * t.z
        })
    }
}

#[derive(Clone, Copy)]
struct Bit {
    p: Vec3,
    u: Vec3,
    v: Vec3,
    id: u32,
    dense: f32,
    kind: u8,
    /// Whether it flies as one of a clump, 0 to 1.
    clump: f32,
    /// Whether there are enough around it for a lump at all.
    many: f32,
    free: bool,
}
impl Bit {
    /// How much of it belongs to a skin, 0 to 1: what flies in twos and threes is crumbs, or each pair of grains would
    /// become a round white bead.
    fn whole(&self, gap: f32) -> f32 {
        if self.free {
            0.0
        } else if self.u.length_squared() < gap * gap {
            1.0
        } else if self.v.length_squared() < 0.0025 {
            smooth(0.08, 0.2, self.dense)
        } else {
            smooth(0.18, 0.4, self.dense).max(self.clump) * self.many
        }
    }
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn part(h: u64, k: u32) -> f32 {
    ((h >> (k * 10)) & 1023) as f32 / 1023.0
}
/// A grain's own width between the finest and the coarsest: the same lot that the solver draws for its hold on the air.
pub fn width(id: u32, [most, least]: [f64; 2], piece: bool) -> f64 {
    let mut h = id.wrapping_mul(0xc2b2_ae3d).wrapping_add(3);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    let u = h as f64 / 4294967296.0;
    if piece { most * (1.0 - 0.75 * u) } else { most * (least / most).powf_(u) }
}
/// How far the snow at a place came, from the sums over the grains around it, and how much they lost their order, in
/// gaps. A block that turns over has grains that went very different ways, and is as whole as before. So what fits one
/// turn and one stretch is told apart from the rest (Falk and Langer's measure for glass and sand); the turn is free,
/// the stretch counts. The card does this too (`came` in snow.metal); this one is what the tests hold it against.
#[cfg(test)]
fn came(n: &[f32; 27], gap: f32) -> (Vec3, f32) {
    let w = 1.0 / n[0];
    let (u, d) = (Vec3::new(n[1], n[2], n[3]) * w, Vec3::new(n[9], n[10], n[11]) * w);
    let [x, y, z] = [0, 1, 2].map(|a| Vec3::new(n[18 + a * 3], n[19 + a * 3], n[20 + a * 3]) * w - u * d[a]);
    let c = Mat3::from_cols(x, y, z);
    let (xy, yz, zx) = (n[15] * w - d.x * d.y, n[16] * w - d.y * d.z, n[17] * w - d.z * d.x);
    let m = Mat3::from_cols(
        Vec3::new(n[12] * w - d.x * d.x, xy, zx),
        Vec3::new(xy, n[13] * w - d.y * d.y, yz),
        Vec3::new(zx, yz, n[14] * w - d.z * d.z),
    );
    // Held back a little, or two or three grains would say how all space turns.
    let g = c * (m + Mat3::from_diagonal(Vec3::splat(0.03 * gap * gap))).inverse();
    let dot = |a: Mat3, b: Mat3| a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis) + a.z_axis.dot(b.z_axis);
    let left = (n[4] * w - u.length_squared() - 2.0 * dot(g, c) + dot(g * m, g)).max(0.0);
    let f = Mat3::IDENTITY - g;
    let e = (f.transpose() * f - Mat3::IDENTITY) * 0.5;
    let strain = 2.0 * dot(e, e);
    (u - g * d, (left / (gap * gap) + 0.3 * strain).sqrt())
}
/// Grains that go the same way close together are a lump, however thin: a coat on a boot, a flake in the air. Told
/// apart in cells two gaps wide.
fn clumps(all: &mut [(Spot3, Bit)], min: Vec3, gap: f32, wide: f32) {
    all.par_chunk_by_mut(|a, b| a.0 == b.0).for_each(|v| {
        let lo = min + Vec3::from(v[0].0.map(|x| x as f32)) * wide;
        let n = (wide / (2.0 * gap)).round() as usize;
        let at = |b: &Bit| {
            let q = ((b.p - lo) / (2.0 * gap)).floor().clamp(Vec3::ZERO, Vec3::splat(n as f32 - 1.0));
            (q.z as usize * n + q.y as usize) * n + q.x as usize
        };
        let mut sum = vec![(0f32, Vec3::ZERO, 0f32); n * n * n];
        for (_, b) in v.iter() {
            let s = &mut sum[at(b)];
            s.0 += 1.0;
            s.1 += b.v;
            s.2 += b.v.length_squared();
        }
        for (_, b) in v.iter_mut() {
            let s = sum[at(b)];
            let mean = s.1 / s.0;
            let apart = (s.2 / s.0 - mean.length_squared()).max(0.0).sqrt();
            b.many = smooth(1.5, 3.5, s.0);
            b.clump = smooth(1.5, 4.0, s.0) * (1.0 - smooth(0.1, 0.3, apart / (0.5 + mean.length())));
        }
    });
}
#[cfg(test)]
/// Cracks wider than `wide`: how many edges have a face on one side only and no other such edge along them, and where
/// some are. Light falls into those.
pub(crate) fn cracks(g: &Grit, wide: f32) -> (usize, Vec<[f32; 3]>) {
    let mut names: HashMap<[i32; 3], u32> = HashMap::new();
    let name: Vec<u32> = g
        .points
        .iter()
        .map(|p| {
            let n = names.len() as u32;
            *names.entry(p.map(|x| (x * 2e4).round() as i32)).or_insert(n)
        })
        .collect();
    let mut sides: HashMap<(u32, u32), (i32, u32, u32)> = HashMap::new();
    for t in &g.triangles {
        let q = t.map(|i| name[i as usize]);
        if q[0] == q[1] || q[1] == q[2] || q[2] == q[0] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (q[k], q[(k + 1) % 3]);
            let e = sides.entry((a.min(b), a.max(b))).or_insert((0, t[k], t[(k + 1) % 3]));
            e.0 += if a < b { 1 } else { -1 };
        }
    }
    // In an order of their own, not that of the map, which is another one in each run.
    let mut open: Vec<_> = sides.into_iter().filter(|s| s.1.0 != 0).collect();
    open.sort_unstable_by_key(|s| s.0);
    let open: Vec<[Vec3; 2]> = open.iter().map(|(_, s)| [s.1, s.2].map(|i| Vec3::from(g.points[i as usize]))).collect();
    // Each open edge in the boxes it runs through.
    let size = 0.02f32;
    let mut near: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    for (i, [a, b]) in open.iter().enumerate() {
        let (lo, hi) = (((a.min(*b) - wide) / size).floor(), ((a.max(*b) + wide) / size).floor());
        if (hi - lo).element_product() > 1e5 {
            continue;
        }
        for z in lo.z as i32..=hi.z as i32 {
            for y in lo.y as i32..=hi.y as i32 {
                for x in lo.x as i32..=hi.x as i32 {
                    near.entry([x, y, z]).or_default().push(i as u32);
                }
            }
        }
    }
    let bad: Vec<[f32; 3]> = open
        .par_iter()
        .enumerate()
        .filter(|(i, [a, b])| {
            let m = (*a + *b) * 0.5;
            let c = (m / size).floor();
            a.distance(*b) > wide
                && !near.get(&[c.x as i32, c.y as i32, c.z as i32]).is_some_and(|v| {
                    v.iter().any(|j| {
                        *j as usize != *i && {
                            let [p, q] = open[*j as usize];
                            let d = q - p;
                            let t = ((m - p).dot(d) / d.length_squared().max(1e-20)).clamp(0.0, 1.0);
                            m.distance(p + d * t) < wide
                        }
                    })
                })
        })
        .map(|(_, [a, b])| ((*a + *b) * 0.5).to_array())
        .collect();
    (bad.len(), bad.into_iter().take(6).collect())
}
#[derive(Default)]
struct Sheet {
    points: Vec<Vec3>,
    speed: Vec<Vec3>,
    normals: Vec<Vec3>,
    drift: Vec<Vec3>,
    packed: Vec<f32>,
    triangles: Vec<[u32; 3]>,
    loose: Vec<Bit>,
}

impl Pile {
    pub(crate) fn snow(&self, l: &Lying, frame: i32) -> Result<Grit, Diagnostic> {
        let gap = self.gap as f32;
        let broad = l.wide * TILE as f64;
        let wide = broad as f32;
        let min = self.min.as_vec3();
        let given = Given { lying: l, min: self.min, gap: self.gap, wide: broad };
        let spot = |p: Vec3| {
            let c = ((p - min) / wide).floor();
            [c.x as i32, c.y as i32, c.z as i32]
        };
        // The tiles beside `c` into which the skin of these grains reaches.
        let over = |c: Spot3, all: &mut dyn Iterator<Item = Vec3>| -> Vec<Spot3> {
            let lo = min + Vec3::from(c.map(|x| x as f32)) * wide;
            let reach = (REACH + 0.5) * gap;
            let mut hit = 0u32;
            for p in all {
                let q = p - lo;
                let side = |x: f32| {
                    if x < reach {
                        0b011u32
                    } else if x > wide - reach {
                        0b110
                    } else {
                        0b010
                    }
                };
                let (x, y, z) = (side(q.x), side(q.y), side(q.z));
                if x & y & z == 0b010 && x | y | z == 0b010 {
                    continue;
                }
                for k in 0..27 {
                    if x >> (k % 3) & 1 != 0 && y >> (k / 3 % 3) & 1 != 0 && z >> (k / 9) & 1 != 0 {
                        hit |= 1 << k;
                    }
                }
            }
            (0..27i32)
                .filter(|k| *k != 13 && hit >> k & 1 != 0)
                .map(|k| [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])
                .collect()
        };
        let marks = std::env::var_os("STOKED_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let told = |what: &str| {
            if marks {
                eprintln!("  snow {frame} {what:<8}{:7.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        };
        let runs = l.shape.runs.get_or_init(|| {
            let mut out: Vec<Rest> = vec![];
            let tiles: Vec<Spot3> = l.rest.par_iter().map(|r| spot(self.place(&r.grain).as_vec3())).collect();
            let mut a = 0;
            while a < tiles.len() {
                let (t, from, to) = (tiles[a], l.rest[a].from, l.rest[a].to);
                let mut b = a + 1;
                while b < tiles.len() && tiles[b] == t && l.rest[b].from == from && l.rest[b].to == to {
                    b += 1;
                }
                out.push(Rest { tile: t, at: a..b, from, to, calm: 0, over: vec![] });
                a = b;
            }
            out.par_iter_mut().for_each(|r| {
                r.over = over(r.tile, &mut l.rest[r.at.clone()].iter().map(|g| self.place(&g.grain).as_vec3()));
                r.calm = l.rest[r.at.clone()]
                    .iter()
                    .filter(|g| self.bit(&g.grain).u.length_squared() < (0.03 * gap).powi_(2))
                    .count();
            });
            out
        });
        let found: Vec<(Spot3, Bit)> = self
            .live(frame)?
            .par_iter()
            .map(|g| {
                let b = self.bit(g);
                (spot(b.p), b)
            })
            .collect();
        told("read");
        let mut order: Vec<(Spot3, u32)> = found.par_iter().enumerate().map(|(i, g)| (g.0, i as u32)).collect();
        order.par_sort_unstable();
        let mut all: Vec<(Spot3, Bit)> = order.par_iter().map(|o| found[o.1 as usize]).collect();
        drop(found);
        clumps(&mut all, min, gap, wide);
        let mut groups: HashMap<Spot3, Group> = HashMap::new();
        for g in all.chunk_by(|a, b| a.0 == b.0) {
            groups.entry(g[0].0).or_default().live = g;
        }
        for (i, r) in runs.iter().enumerate().filter(|r| (r.1.from..r.1.to).contains(&frame)) {
            groups.entry(r.tile).or_default().rest.push(i as u32);
        }
        let made: HashSet<Spot3> = l.made.iter().filter(|m| *m.1 <= frame).map(|m| *m.0).collect();
        // Where all grains are still in their places, the shape as it was given will do.
        let born = l.shape.born.get_or_init(|| {
            let mut n = HashMap::new();
            for h in &self.home {
                *n.entry(spot(Vec3::new(h[0], h[1], h[2]))).or_insert(0usize) += 1;
            }
            n
        });
        let mut tiles: Vec<Spot3> =
            groups.keys().copied().chain(made.iter().map(|c| c.map(|x| x.div_euclid(TILE)))).collect();
        tiles.par_sort_unstable();
        tiles.dedup();
        let calm = |c: &Spot3| {
            let n = born.get(c).copied().unwrap_or(0);
            groups.get(c).map_or(0, |g| {
                if g.live.len() + g.rest.iter().map(|r| runs[*r as usize].at.len()).sum::<usize>() == n {
                    g.live.iter().filter(|g| g.1.u.length_squared() < (0.03 * gap).powi_(2)).count()
                        + g.rest.iter().map(|r| runs[*r as usize].calm).sum::<usize>()
                } else {
                    usize::MAX
                }
            }) == n
        };
        let total = tiles.len();
        let stirred: Vec<Spot3> = tiles.into_par_iter().filter(|c| !calm(c)).collect();
        // A surface that sank may have crossed into the tile next door: those near the old surface are drawn anew as
        // well.
        let mut work: Vec<Spot3> = stirred
            .par_iter()
            .flat_map_iter(|c| {
                let c = *c;
                (0..27).map(move |k| [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])
            })
            .collect();
        work.par_sort_unstable();
        work.dedup();
        let known: HashSet<Spot3> = stirred.iter().copied().collect();
        // Every fourth of a chunk's places along each side.
        let near = |c: &Spot3| {
            let known = l.shape.chunks.read().unwrap();
            let v = &known[c];
            (0..125).any(|k| v[((k / 25 * SIDE + k / 5 % 5) * SIDE + k % 5) * (SIDE - 1) / 4].abs() < 2.9 * gap)
        };
        given.fill(work.iter().filter(|c| !known.contains(*c)).copied())?;
        work = work.into_par_iter().filter(|c| known.contains(c) || near(c)).collect();
        // And those into which what was stirred bulges, however far from the old surface.
        let into: Vec<Spot3> = stirred
            .par_iter()
            .flat_map_iter(|c| {
                let g = groups.get(c);
                let live = g.map_or(vec![], |g| over(*c, &mut g.live.iter().map(|g| g.1.p)));
                live.into_iter().chain(
                    g.into_iter().flat_map(|g| g.rest.iter().flat_map(|r| runs[*r as usize].over.iter().copied())),
                )
            })
            .collect();
        work.extend(into);
        work.par_sort_unstable();
        work.dedup();
        // The seam may not run where the surface passes from one tile to the one above: both or none.
        let have: HashSet<Spot3> = work.iter().copied().collect();
        let mut more: Vec<Spot3> = work
            .par_iter()
            .flat_map_iter(|c| [[c[0], c[1], c[2] - 1], [c[0], c[1], c[2] + 1]])
            .filter(|c| !have.contains(c))
            .collect();
        given.fill(more.iter().copied())?;
        more = more.into_par_iter().filter(|c| near(c)).collect();
        work.extend(more);
        work.par_sort_unstable();
        work.dedup();
        told("sort");
        let cut: HashSet<Spot3> = work.iter().copied().collect();
        let sheets = self.sheets(&given, &groups, &made, &cut, &work)?;
        told("skin");
        #[cfg(test)]
        tests::check(self, &given, &groups, &made, &cut, &work, &sheets);
        let mut out =
            Grit { gap, grain: l.look.grain[1].max(0.0002) as f32, deep: l.look.deep as f32, ..Default::default() };
        let tint = self.colors[l.beds[0].kind as usize][0].map(|x| x as f32);
        let skin = sheets.iter().fold((0, 0), |a, s| (a.0 + s.points.len(), a.1 + s.triangles.len()));
        let loose: Vec<Bit> = sheets.iter().flat_map(|s| s.loose.iter().copied()).collect();
        for v in [&mut out.points, &mut out.normals, &mut out.drift] {
            v.reserve(skin.0);
        }
        out.triangles.reserve(skin.1);
        for s in &sheets {
            let base = out.points.len() as u32;
            out.points.extend(s.points.iter().map(|p| p.to_array()));
            out.speed.extend(s.speed.iter().map(|p| p.to_array()));
            out.normals.extend(s.normals.iter().map(|p| p.to_array()));
            out.drift.extend(s.drift.iter().map(|p| p.to_array()));
            out.packed.extend(&s.packed);
            out.triangles.extend(s.triangles.iter().map(|t| t.map(|i| i + base)));
        }
        self.rest_of(l, &cut, broad, &mut out);
        out.colors = vec![tint; out.points.len()];
        self.crumbs(l, &loose, &mut out);
        out.speed.resize(out.points.len(), [0.0; 3]);
        out.packed.resize(out.points.len(), 1.0);
        told(&format!("all, {} of {total} tiles, {} loose, {} faces", work.len(), loose.len(), out.triangles.len()));
        Ok(out)
    }
    fn bit(&self, g: &crate::grains::Saved) -> Bit {
        let p = self.place(g).as_vec3();
        let h = self.home[g.id as usize];
        Bit {
            p,
            u: p - Vec3::new(h[0], h[1], h[2]),
            v: Vec3::from(g.v.map(f32::from)),
            id: g.id,
            dense: g.dense as f32 / 128.0,
            kind: g.kind,
            clump: 0.0,
            many: 1.0,
            free: g.free != 0,
        }
    }
    /// The skins of these tiles, and the grains outside of them; each as it was last time if nothing near it changed.
    fn sheets(
        &self,
        given: &Given,
        groups: &HashMap<Spot3, Group>,
        made: &HashSet<Spot3>,
        cut: &HashSet<Spot3>,
        work: &[Spot3],
    ) -> Result<Vec<Arc<Sheet>>, Diagnostic> {
        let shape = &given.lying.shape;
        let around = |c: Spot3, k: i32| [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
        struct Job {
            known: [bool; 216],
            ends: [bool; 6],
            key: Option<u64>,
            had: Option<Arc<Sheet>>,
        }
        let jobs: Vec<Job> = work
            .par_iter()
            .map(|c| {
                let c = *c;
                let known: [bool; 216] = std::array::from_fn(|k| {
                    let k = k as i32;
                    made.contains(&[
                        c[0] * TILE - TILE + k % 6,
                        c[1] * TILE - TILE + k / 6 % 6,
                        c[2] * TILE - TILE + k / 36,
                    ])
                });
                // Sides beyond which the shape as it was given goes on: first the lower ones, then the upper.
                let ends: [bool; 6] = std::array::from_fn(|k| {
                    let mut n = c;
                    n[k % 3] += if k < 3 { -1 } else { 1 };
                    !cut.contains(&n)
                });
                let near = |k: i32| groups.get(&around(c, k));
                if (0..27).any(|k| near(k).is_some_and(|g| !g.live.is_empty())) {
                    return Job { known, ends, key: None, had: None };
                }
                let mut key = 1u64;
                for x in known.iter().chain(&ends) {
                    key = scramble(key ^ *x as u64 ^ 0x51);
                }
                for k in 0..27 {
                    key = scramble(key ^ 0x77);
                    if let Some(g) = near(k) {
                        for r in &g.rest {
                            key = scramble(key ^ (*r as u64 + 1));
                        }
                    }
                }
                let had = shape.sheets.read().unwrap().get(&c).filter(|s| s.0 == key).map(|s| s.1.clone());
                Job { known, ends, key: Some(key), had }
            })
            .collect();
        // The grains of every tile that one to be made looks at, sorted by bins two gaps wide.
        let gap = self.gap as f32;
        let wide = given.wide as f32;
        let runs = shape.runs.get().unwrap();
        let mut spots: Vec<Spot3> = work
            .iter()
            .zip(&jobs)
            .filter(|j| j.1.had.is_none())
            .flat_map(|(c, _)| (0..27).map(|k| around(*c, k)))
            .filter(|c| groups.contains_key(c))
            .collect();
        spots.par_sort_unstable();
        spots.dedup();
        struct Bin {
            all: Vec<Bit>,
            /// Where each of them lies among the sorted ones.
            to: Vec<u32>,
            start: Vec<u32>,
            whole: Vec<f32>,
        }
        let bins: Vec<Bin> = spots
            .par_iter()
            .map(|c| {
                let g = &groups[c];
                let lo = self.min.as_vec3() + Vec3::from(c.map(|x| x as f32)) * wide;
                let all: Vec<Bit> = g
                    .live
                    .iter()
                    .map(|g| g.1)
                    .chain(
                        g.rest
                            .iter()
                            .flat_map(|r| given.lying.rest[runs[*r as usize].at.clone()].iter())
                            .map(|g| self.bit(&g.grain)),
                    )
                    .collect();
                let of: Vec<usize> = all
                    .iter()
                    .map(|b| {
                        let q = ((b.p - lo) / (2.0 * gap)).floor().clamp(Vec3::ZERO, Vec3::splat(BINS as f32 - 1.0));
                        (q.z as usize * BINS + q.y as usize) * BINS + q.x as usize
                    })
                    .collect();
                let mut start = vec![0u32; BINS.pow(3) + 1];
                let mut whole = vec![0f32; BINS.pow(3)];
                for (b, k) in all.iter().zip(&of) {
                    start[k + 1] += 1;
                    whole[*k] += b.whole(gap);
                }
                for k in 0..BINS.pow(3) {
                    start[k + 1] += start[k];
                }
                let mut next = start.clone();
                let to = of
                    .iter()
                    .map(|k| {
                        let i = next[*k];
                        next[*k] += 1;
                        i
                    })
                    .collect();
                Bin { all, to, start, whole }
            })
            .collect();
        let slot: HashMap<Spot3, u32> = spots.iter().enumerate().map(|(i, c)| (*c, i as u32)).collect();
        let first: Vec<u32> = bins
            .iter()
            .scan(0, |a, b| {
                let x = *a;
                *a += b.all.len() as u32;
                Some(x)
            })
            .collect();
        let grains: Vec<Grain> = bins
            .par_iter()
            .flat_map_iter(|b| {
                let mut out = vec![Grain::default(); b.all.len()];
                for (g, i) in b.all.iter().zip(&b.to) {
                    out[*i as usize] = Grain {
                        p: g.p.to_array(),
                        much: g.whole(gap),
                        u: g.u.to_array(),
                        dense: g.dense,
                        v: g.v.to_array(),
                        pad: 0.0,
                    };
                }
                out
            })
            .collect();
        let starts: Vec<u32> = bins.iter().zip(&first).flat_map(|(b, f)| b.start.iter().map(move |s| s + f)).collect();
        let own = |k: &[bool; 216]| (0..8).all(|i| k[2 + i % 2 + (2 + i / 2 % 2) * 6 + (2 + i / 4) * 36]);
        // Which of them have a skin at all. Where no grains are, the given shape says it.
        given.fill(
            work.iter()
                .zip(&jobs)
                .filter(|(c, j)| {
                    j.had.is_none() && own(&j.known) && (0..27).all(|k| !slot.contains_key(&around(**c, k)))
                })
                .flat_map(|(c, _)| (0..27).map(|k| around(*c, k))),
        )?;
        let ask: Vec<Option<(Tile, Vec<u32>)>> = work
            .par_iter()
            .zip(&jobs)
            .map(|(c, j)| {
                if j.had.is_some() {
                    return None;
                }
                let near: [u32; 27] =
                    std::array::from_fn(|k| slot.get(&around(*c, k as i32)).copied().unwrap_or(u32::MAX));
                // Full to the brim and its surroundings too: no skin here.
                let n = BINS as i32;
                let full = (0..(n + 2).pow(3)).all(|i| {
                    let q = [i % (n + 2) - 1, i / (n + 2) % (n + 2) - 1, i / (n + 2).pow(2) - 1];
                    let t = q.map(|x| x.div_euclid(n) + 1);
                    let l = q.map(|x| x.rem_euclid(n));
                    let s = near[(t[0] + t[1] * 3 + t[2] * 9) as usize];
                    s != u32::MAX && bins[s as usize].whole[((l[2] * n + l[1]) * n + l[0]) as usize] >= 6.0
                });
                if full {
                    return None;
                }
                if near.iter().all(|s| *s == u32::MAX) && own(&j.known) {
                    let mid = self.min.as_vec3() + (Vec3::from(c.map(|x| x as f32)) + 0.5) * wide;
                    let half = [-0.5f32, 0.0, 0.5];
                    if !(0..27).any(|k| {
                        given.at(mid + Vec3::new(half[k % 3], half[k / 3 % 3], half[k / 9]) * wide * 1.125) < 0.0
                    }) {
                        return None;
                    }
                }
                let mut known = [0u32; 7];
                for (k, x) in j.known.iter().enumerate() {
                    known[k / 32] |= (*x as u32) << (k % 32);
                }
                let ends = j.ends.iter().enumerate().map(|(k, x)| (*x as u32) << k).sum();
                let mine = near[13];
                Some((
                    Tile { at: *c, ends, near, known, pad: [0; 2] },
                    if mine == u32::MAX {
                        vec![]
                    } else {
                        bins[mine as usize].to.iter().map(|i| i + first[mine as usize]).collect()
                    },
                ))
            })
            .collect();
        let (tiles, asks): (Vec<Tile>, Vec<Vec<u32>>) = ask.iter().flatten().cloned().unzip();
        let skins = {
            let mut card = shape.card.lock().unwrap();
            if card.is_none() {
                let size = (self.size / given.wide).ceil().as_ivec3() + 6;
                *card = Some(Snow::new(Place {
                    min: self.min.as_vec3().to_array(),
                    gap,
                    wide,
                    reach: REACH * gap,
                    full: FULL,
                    band: (3.0 * self.gap) as f32,
                    cells: CELLS,
                    chunk: SIDE,
                    from: [-3; 3],
                    size: size.to_array().map(|x| x.max(1) as usize),
                })?);
            }
            card.as_mut().unwrap().skins(&tiles, &grains, &starts, &asks, &|all| {
                given.fill(all.iter().copied())?;
                let band = (3.0 * self.gap) as f32;
                all.iter()
                    .map(|c| {
                        let v = given.chunk(*c)?;
                        Ok(v.iter().any(|x| *x != band).then_some(v))
                    })
                    .collect()
            })?
        };
        let mut skins = skins.into_iter();
        Ok(work
            .iter()
            .zip(jobs)
            .zip(ask)
            .map(|((c, j), asked)| {
                if let Some(s) = j.had {
                    return s;
                }
                let Skin { points, triangles, asked } =
                    if asked.is_some() { skins.next().expect("a skin for each") } else { Skin::default() };
                let all = slot.get(c).map_or(&[][..], |s| &bins[*s as usize].all[..]);
                let loose = asked
                    .iter()
                    .zip(all)
                    .filter(|(d, g)| {
                        **d > 0.0 && (g.whole(gap) < 0.5 || **d > 0.8 * gap || g.v.length_squared() > 0.04)
                    })
                    .map(|x| *x.1)
                    .collect();
                let v = |f: fn(&stoked_sim::snow::Point) -> [f32; 3]| points.iter().map(|p| Vec3::from(f(p))).collect();
                let s = Arc::new(Sheet {
                    points: v(|p| p.p),
                    normals: v(|p| p.normal),
                    drift: v(|p| p.drift),
                    speed: v(|p| p.speed),
                    packed: points.iter().map(|p| p.packed).collect(),
                    triangles,
                    loose,
                });
                if let Some(key) = j.key {
                    shape.sheets.write().unwrap().insert(*c, (key, s.clone()));
                }
                s
            })
            .collect())
    }
    /// The shape as it was given, without the chunks drawn otherwise.
    fn rest_of(&self, l: &Lying, cut: &HashSet<Spot3>, wide: f64, out: &mut Grit) {
        type Corner = (DVec3, Vec3);
        let [lo, hi] = cut.iter().fold([[i32::MAX; 3], [i32::MIN; 3]], |[a, b], c| {
            [std::array::from_fn(|k| a[k].min(c[k])), std::array::from_fn(|k| b[k].max(c[k] + 1))]
        });
        let plane = |a: usize, k: i32| self.min[a] + k as f64 * wide;
        // Both parts of a polygon, below and above a plane.
        fn split(p: &[Corner], a: usize, at: f64) -> [Vec<Corner>; 2] {
            let mut out = [vec![], vec![]];
            for i in 0..p.len() {
                let (x, y) = (p[i], p[(i + 1) % p.len()]);
                let (d, e) = (x.0[a] - at, y.0[a] - at);
                if d <= 0.0 {
                    out[0].push(x);
                }
                if d >= 0.0 {
                    out[1].push(x);
                }
                if d * e < 0.0 {
                    let t = d / (d - e);
                    let m = (x.0.lerp(y.0, t), x.1.lerp(y.1, t as f32));
                    out[0].push(m);
                    out[1].push(m);
                }
            }
            out.map(|p| if p.len() < 3 { vec![] } else { p })
        }
        for b in &l.beds {
            let normals = b.body.normals();
            let polys: Vec<Vec<Corner>> = b
                .body
                .triangles
                .par_iter()
                .enumerate()
                .filter(|t| b.body.shown(t.0))
                .flat_map_iter(|(_, t)| {
                    let mut done: Vec<Vec<Corner>> = vec![];
                    let mut left: Vec<Vec<Corner>> = vec![t.map(|i| (b.body.point(i), normals[i as usize])).to_vec()];
                    if !cut.is_empty() {
                        for a in 0..3 {
                            for (k, keep) in [(lo[a], 1), (hi[a], 0)] {
                                left = left
                                    .into_iter()
                                    .flat_map(|p| {
                                        let mut q = split(&p, a, plane(a, k));
                                        let away = std::mem::take(&mut q[1 - keep]);
                                        if !away.is_empty() {
                                            done.push(away);
                                        }
                                        Some(std::mem::take(&mut q[keep])).filter(|p| !p.is_empty())
                                    })
                                    .collect();
                            }
                        }
                        for a in 0..3 {
                            let mut next = vec![];
                            for p in left {
                                let (x, y) =
                                    p.iter().fold((f64::MAX, f64::MIN), |(x, y), c| (x.min(c.0[a]), y.max(c.0[a])));
                                let mut p = p;
                                for k in ((x - self.min[a]) / wide).floor() as i32 + 1
                                    ..=((y - self.min[a]) / wide).ceil() as i32 - 1
                                {
                                    let [u, v] = split(&p, a, plane(a, k));
                                    if !u.is_empty() {
                                        next.push(u);
                                    }
                                    p = v;
                                    if p.is_empty() {
                                        break;
                                    }
                                }
                                if !p.is_empty() {
                                    next.push(p);
                                }
                            }
                            left = next;
                        }
                        left.retain(|p| {
                            let m = p.iter().map(|c| c.0).sum::<DVec3>() / p.len() as f64;
                            let c = ((m - self.min) / wide).floor();
                            !cut.contains(&[c.x as i32, c.y as i32, c.z as i32])
                        });
                    }
                    done.extend(left);
                    done
                })
                .collect();
            for p in polys {
                let base = out.points.len() as u32;
                for c in &p {
                    out.points.push(c.0.as_vec3().to_array());
                    out.normals.push(c.1.to_array());
                    out.drift.push([0.0; 3]);
                    out.speed.push([0.0; 3]);
                }
                for k in 1..p.len() as u32 - 1 {
                    out.triangles.push([base, base + k, base + k + 1]);
                }
            }
        }
    }
    fn crumbs(&self, l: &Lying, loose: &[Bit], out: &mut Grit) {
        let gap = self.gap as f32;
        let least = gap * 0.08;
        // Pieces are denser than the heap they lie in, as the solver has it for their hold on the air.
        const DENSE: f32 = 1.0 / 0.6;
        // A grain stands for as much snow as it did where it lay: many small crumbs, or now and then a big one.
        let many = |g: &Bit| {
            let flat = if g.free { l.look.flat as f32 } else { 0.0 };
            let volume = gap.powi_(3) / if g.free { DENSE } else { 1.0 };
            let w = width(g.id, l.look.grain, g.free) as f32;
            let w = w.max(least);
            (
                w,
                (volume / (0.52 * (1.0 - flat) * w.powi_(3)))
                    .clamp(0.02, if g.v.length_squared() < 0.0025 { 3.0 } else { 48.0 }),
            )
        };
        // Summed in order: the sum of short numbers depends on how threads share them out.
        let want: f32 = loose.par_iter().map(|g| many(g).1).collect::<Vec<_>>().iter().sum();
        let share = (CRUMBS / want.max(1.0)).min(1.0);
        let v = corners();
        let all: Vec<([Vec3; 12], [Vec3; 12], [f32; 3], f32, Vec3)> = loose
            .par_iter()
            .flat_map_iter(|g| {
                let (w, n) = many(g);
                let flat = if g.free { l.look.flat as f32 } else { 0.0 };
                let n = n * share;
                let n = n as usize + (part(scramble((g.id as u64) << 8 | 3), 1) < n.fract()) as usize;
                let g = *g;
                let apart = (1.0 / g.dense.max(0.01)).cbrt_().clamp(1.0, 4.0);
                let color = self.colors[g.kind as usize][0].map(|x| x as f32);
                (0..n).map(move |k| {
                    let h = scramble((g.id as u64) << 8 | (10 + k as u64));
                    let q = scramble(h);
                    let r = |a| 2.0 * part(h, a) - 1.0;
                    let t = |a| 2.0 * part(q, a) - 1.0;
                    let w = if k == 0 { w } else { w * (0.6 + 0.8 * part(h, 4)) };
                    let mid = g.p
                        + if n > 1 {
                            (Vec3::new(r(0) + t(0), r(1) + t(1), r(2) + t(2))) * 0.5 * gap * apart
                        } else {
                            Vec3::ZERO
                        };
                    // Splinters, plates and lumps, no two alike, lying any way round.
                    let y = scramble(q);
                    let c = |k| 2.0 * part(y, k) - 1.0;
                    let turn = Quat::from_xyzw(c(0), c(1), c(2), 1.2 * part(y, 3) + 0.05).normalize();
                    // Plates roll over about once in five widths of their way.
                    let turn = if g.free {
                        Quat::from_axis_angle(Vec3::new(c(3), c(4), c(5) + 0.01).normalize(), g.u.length() / w * 1.2)
                            * turn
                    } else {
                        turn
                    };
                    let shape = Vec3::new(
                        1.35 - 0.35 * part(h, 0),
                        1.0 - 0.4 * part(q, 1),
                        if g.free { (1.0 - flat) * (0.7 + 0.6 * part(h, 2)) } else { 0.85 - 0.5 * part(h, 2) },
                    );
                    let q: [Vec3; 12] =
                        std::array::from_fn(|i| v[i] * shape * (0.6 + 0.65 * part(scramble(h ^ (i as u64 * 977)), 2)));
                    // The shutter blurs them as they fly: a stretched crumb is a hard white needle, a blurred one hides
                    // what is behind it only for a moment.
                    let p: [Vec3; 12] = std::array::from_fn(|i| mid + turn * q[i] * 0.5 * w);
                    let normals = std::array::from_fn(|i| (turn * (v[i] / shape)).normalize());
                    (p, normals, color, if g.free { DENSE } else { 1.0 }, g.v)
                })
            })
            .collect();
        out.speed.resize(out.points.len(), [0.0; 3]);
        out.packed.resize(out.points.len(), 1.0);
        for (p, n, c, d, v) in all {
            let base = out.points.len() as u32;
            out.points.extend(p.map(|p| p.to_array()));
            out.normals.extend(n.map(|p| p.to_array()));
            out.colors.extend([c; 12]);
            out.drift.extend([[1e9; 3]; 12]);
            out.packed.extend([d; 12]);
            out.speed.extend([v.to_array(); 12]);
            out.triangles.extend(FACES.map(|f| f.map(|i| i + base)));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::noise;
    const NODES: usize = CELLS + 5;
    /// Distances from the GPU against those worked out place by place: on the same side, and as far but for a
    /// thousandth of a gap.
    pub fn check_cubes(b: &crate::field::Bed, corners: &[DVec3], gap: f64) {
        let corners = &corners[..corners.len().min(60)];
        let far = b.body.cubes(corners, SIDE, gap).unwrap();
        let mut off = 0f64;
        for (i, d) in far.iter().enumerate() {
            let k = i % SIDE.pow(3);
            let p = corners[i / SIDE.pow(3)] + DVec3::new((k % SIDE) as f64, (k / SIDE % SIDE) as f64, 0.0) * gap;
            let want = b.body.signed(p + DVec3::Z * (k / SIDE.pow(2)) as f64 * gap, &b.body.plumb(p.x, p.y));
            assert!((want < 0.0) == (*d < 0.0) || want.abs() < 1e-3 * gap, "{want} {d}");
            off = off.max((want - *d as f64).abs());
        }
        assert!(off < 1e-3 * gap, "distances are {off} m off, gaps are {gap} m");
    }
    /// Every skin a test draws. Tiles beside each other meet to the last bit, those kept from an earlier frame too;
    /// where the shape as it was given goes on, the skin ends right on that side. And it is the skin the processor made
    /// before the card did (`skin` below).
    pub fn check(
        pile: &Pile,
        given: &Given,
        groups: &HashMap<Spot3, Group>,
        made: &HashSet<Spot3>,
        cut: &HashSet<Spot3>,
        work: &[Spot3],
        sheets: &[Arc<Sheet>],
    ) {
        let gap = pile.gap as f32;
        let (min, wide) = (pile.min.as_vec3(), given.wide as f32);
        // Edges with a face on one side only: all; those not on a side beyond which nothing is drawn this way; and of
        // these the ones with drawn tiles all around, where nothing excuses them. The others lie at corners where such
        // a side begins: there one tile's point went onto the side and the other's did not. `cracks` looks whether
        // light falls in.
        let seams = |sheets: &[&Sheet]| -> [usize; 4] {
            let mut names: HashMap<[u32; 3], u32> = HashMap::new();
            let mut at: Vec<Vec3> = vec![];
            let mut sides: HashMap<(u32, u32), (i32, usize)> = HashMap::new();
            for (i, s) in sheets.iter().enumerate() {
                let own: Vec<u32> = s
                    .points
                    .iter()
                    .map(|p| {
                        *names.entry(p.to_array().map(|x| (x + 0.0).to_bits())).or_insert_with(|| {
                            at.push(*p);
                            at.len() as u32 - 1
                        })
                    })
                    .collect();
                for t in &s.triangles {
                    let q = t.map(|k| own[k as usize]);
                    if q[0] == q[1] || q[1] == q[2] || q[2] == q[0] {
                        continue;
                    }
                    for k in 0..3 {
                        let (a, b) = (q[k], q[(k + 1) % 3]);
                        let e = sides.entry((a.min(b), a.max(b))).or_insert((0, i));
                        e.0 += if a < b { 1 } else { -1 };
                    }
                }
            }
            let mut n = [sides.len(), 0, 0, 0];
            for ((a, b), (faces, i)) in sides {
                if faces == 0 {
                    continue;
                }
                n[1] += 1;
                let c = work[i];
                let (a, b) = (at[a as usize], at[b as usize]);
                if (0..6).any(|k| {
                    let mut o = c;
                    o[k % 3] += if k < 3 { -1 } else { 1 };
                    let x = min[k % 3] + (c[k % 3] + (k / 3) as i32) as f32 * wide;
                    !cut.contains(&o) && (a[k % 3] - x).abs().max((b[k % 3] - x).abs()) < 1e-3 * gap
                }) {
                    continue;
                }
                n[2] += 1;
                let m = (a + b) * 0.5;
                if (0..8).all(|k| {
                    let q = ((m + Vec3::new((k & 1) as f32 - 0.5, (k >> 1 & 1) as f32 - 0.5, (k >> 2) as f32 - 0.5)
                        * 2.1
                        * gap
                        - min)
                        / wide)
                        .floor();
                    cut.contains(&[q.x as i32, q.y as i32, q.z as i32])
                }) {
                    n[3] += 1;
                }
            }
            n
        };
        // The way it was made before.
        let before: Vec<Sheet> = work
            .par_iter()
            .map(|c| {
                let c = *c;
                let known: [bool; 216] = std::array::from_fn(|k| {
                    let k = k as i32;
                    made.contains(&[
                        c[0] * TILE - TILE + k % 6,
                        c[1] * TILE - TILE + k / 6 % 6,
                        c[2] * TILE - TILE + k / 36,
                    ])
                });
                let ends: [bool; 6] = std::array::from_fn(|k| {
                    let mut n = c;
                    n[k % 3] += if k < 3 { -1 } else { 1 };
                    !cut.contains(&n)
                });
                pile.skin(given, groups, &known, ends, c)
            })
            .collect();
        let size = 0.5 * gap;
        let count = |f: fn(&Sheet) -> usize| [before.iter().map(f).sum::<usize>(), sheets.iter().map(|s| f(s)).sum()];
        let (points, faces, loose) =
            (count(|s| s.points.len()), count(|s| s.triangles.len()), count(|s| s.loose.len()));
        // Each point's distance to the nearest one of before in its tile, how far its normal turned, and how much its
        // brokenness changed.
        let mut off: Vec<[f32; 4]> = before
            .par_iter()
            .zip(sheets)
            .flat_map_iter(|(a, b)| {
                let mut near: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
                let cell = |p: Vec3| (p / size).floor().to_array().map(|x| x as i32);
                for (i, p) in a.points.iter().enumerate() {
                    near.entry(cell(*p)).or_default().push(i as u32);
                }
                b.points
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let c = cell(*p);
                        let best = (0..27)
                            .filter_map(|k| near.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1]))
                            .flatten()
                            .min_by(|x, y| {
                                a.points[**x as usize].distance(*p).total_cmp(&a.points[**y as usize].distance(*p))
                            });
                        best.map_or([9.0; 4], |j| {
                            let j = *j as usize;
                            let (m, n) = (a.normals[j], b.normals[i]);
                            [
                                a.points[j].distance(*p) / gap,
                                m.normalize().distance(n.normalize()),
                                (m.length() - n.length()).abs(),
                                a.drift[j].distance(b.drift[i]) / gap,
                            ]
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let most: Vec<String> = (0..4)
            .map(|k| {
                off.sort_unstable_by(|a, b| a[k].total_cmp(&b[k]));
                if off.is_empty() {
                    return String::new();
                }
                format!(
                    "{:.1e}/{:.1e}/{:.1e}",
                    off[off.len() / 2][k],
                    off[off.len() * 999 / 1000][k],
                    off[off.len() - 1][k]
                )
            })
            .collect();
        let far = off.iter().filter(|o| o[0] > 0.02).count();
        let broken = [
            before.iter().flat_map(|s| &s.normals).map(|n| n.length() as f64 - 1.0).sum::<f64>(),
            sheets.iter().flat_map(|s| &s.normals).map(|n| n.length() as f64 - 1.0).sum::<f64>(),
        ];
        let (old, new) =
            (seams(&before.iter().collect::<Vec<_>>()), seams(&sheets.iter().map(|s| &**s).collect::<Vec<_>>()));
        println!(
            "skins: {} tiles, points {points:?}, faces {faces:?}, loose {loose:?}, broken {broken:.1?}; off by (half of them, all but a thousandth, most) {most:?}, {far} by more than a fiftieth of a gap; edges, open, off the sides, torn: before {old:?}, now {new:?}",
            work.len()
        );
        assert!(new[3] == 0, "tiles do not meet: {new:?}");
        if off.is_empty() {
            return;
        }
        let near = |[a, b]: [usize; 2]| a.abs_diff(b) * 1000 <= a + 1000;
        assert!(
            near(points) && near(faces) && near(loose) && (broken[0] - broken[1]).abs() <= 1e-3 * broken[0] + 0.1,
            "{points:?} {faces:?} {loose:?} {broken:?}"
        );
        assert!(far * 500 <= off.len() + 1000, "{far} of {} points moved", off.len());
    }
    /// A block that turned over without breaking is whole and lies where it lay before; one whose grains went anywhere
    /// is not.
    #[test]
    fn a_block_that_turns_stays_whole() {
        let gap = 0.004f32;
        let turn = Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 2.0);
        let at = Vec3::new(0.0015, -0.001, 0.0005);
        let sums = |stray: f32| {
            let mut n = [0f32; 27];
            let mut k = 0u64;
            for x in -4..5 {
                for y in -4..5 {
                    for z in -4..5 {
                        k += 1;
                        let home = Vec3::new(x as f32, y as f32, z as f32) * gap;
                        let h = scramble(k);
                        let p = turn * home
                            + Vec3::new(0.1, 0.0, 0.3)
                            + (Vec3::new(part(h, 0), part(h, 1), part(h, 2)) - 0.5) * stray * gap;
                        let node = turn * at + Vec3::new(0.1, 0.0, 0.3);
                        let d = p - node;
                        let u = p - home;
                        let t = 1.0 - d.length_squared() / (REACH * gap).powi_(2);
                        if t <= 0.0 {
                            continue;
                        }
                        let w = t * t * t;
                        let e = d * w;
                        n[0] += w;
                        for a in 0..3 {
                            n[1 + a] += w * u[a];
                            n[9 + a] += e[a];
                            n[12 + a] += e[a] * d[a];
                            n[15 + a] += e[a] * d[(a + 1) % 3];
                            for b in 0..3 {
                                n[18 + a * 3 + b] += e[a] * u[b];
                            }
                        }
                        n[4] += w * u.length_squared();
                    }
                }
            }
            n
        };
        let (u, apart) = came(&sums(0.0), gap);
        let home = turn * at + Vec3::new(0.1, 0.0, 0.3) - u;
        assert!(apart < 0.35 && home.distance(at) < 0.2 * gap, "{apart} {}", home.distance(at) / gap);
        assert!(came(&sums(6.0), gap).1 > 1.2);
    }
    /// A crumb's faces look out, or light would never find its way through.
    #[test]
    fn crumbs_look_out() {
        for f in FACES {
            let [a, b, c] = f.map(|i| corners()[i as usize]);
            assert!((b - a).cross(c - a).dot(a + b + c) > 0.0);
        }
    }
    impl Pile {
        fn skin(
            &self,
            given: &Given,
            groups: &HashMap<Spot3, Group>,
            known: &[bool; 216],
            ends: [bool; 6],
            c: Spot3,
        ) -> Sheet {
            let gap = self.gap as f32;
            let s = gap / FINE as f32;
            let wide = given.wide as f32;
            let mut out = Sheet::default();
            // Tiles share nodes: both must find the very same place and values there, or the skin tears where it lies
            // along the seam. So places come from whole numbers counted through the entire field.
            let place = |n: [usize; 3]| {
                (self.min
                    + DVec3::from(std::array::from_fn(|a| (c[a] as i64 * CELLS as i64 + n[a] as i64 - 2) as f64))
                        * (self.gap / FINE as f64))
                    .as_vec3()
            };
            let lo = place([0; 3]);
            let hi = lo + (NODES - 1) as f32 * s;
            let reach = REACH * gap;
            let runs = given.lying.shape.runs.get().unwrap();
            let still = |r: &u32| given.lying.rest[runs[*r as usize].at.clone()].iter();
            let within = |p: Vec3| p.cmpge(lo - reach).all() && p.cmple(hi + reach).all();
            let around: Vec<Bit> = (0..27)
                .filter_map(|k| groups.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1]))
                .flat_map(|g| {
                    g.live.iter().map(|g| g.1).filter(|g| within(g.p)).chain(
                        g.rest
                            .iter()
                            .flat_map(still)
                            .filter(|g| within(self.place(&g.grain).as_vec3()))
                            .map(|g| self.bit(&g.grain)),
                    )
                })
                .collect();
            // Full to the brim and its surroundings too: no skin here.
            const B: usize = 10;
            let mut count = [0f32; B * B * B];
            for g in &around {
                let q = ((g.p - (lo + 2.0 * s)) / (2.0 * gap)).floor() + 1.0;
                if q.cmpge(Vec3::ZERO).all() && q.cmplt(Vec3::splat(B as f32)).all() {
                    count[(q.z as usize * B + q.y as usize) * B + q.x as usize] += g.whole(gap);
                }
            }
            if count.iter().all(|n| *n >= 6.0) {
                return out;
            }
            const PER: i32 = CELLS as i32 / TILE;
            // Whether the chunk is made in which a node lies, or a place `off` tenths of a node from it.
            let whole = |n: [usize; 3], off: [i32; 3]| {
                let q: [usize; 3] = std::array::from_fn(|a| {
                    ((n[a] as i32 - 2) * 10 + off[a]).div_euclid(PER * 10).clamp(-TILE, 2 * TILE - 1).wrapping_add(TILE)
                        as usize
                });
                known[q[0] + q[1] * 6 + q[2] * 36]
            };
            let own = (0..8).all(|k| known[2 + k % 2 + (2 + k / 2 % 2) * 6 + (2 + k / 4) * 36]);
            if around.is_empty() && own {
                let mid = [0.0, 0.5, 1.0];
                let near = (0..27).any(|k| {
                    given
                        .at((lo + hi) * 0.5
                            + Vec3::new(mid[k % 3] - 0.5, mid[k / 3 % 3] - 0.5, mid[k / 9] - 0.5) * wide)
                        < 0.0
                });
                if !near {
                    return out;
                }
            }
            // Weight; mean and spread of how far they came; speed; packing; and how all that changes from one side of
            // the place to the other.
            let mut sum = vec![[0f32; 27]; NODES.pow(3)];
            let r2 = 1.0 / (reach * reach);
            for g in &around {
                let a = ((g.p - reach - lo) / s).ceil().max(Vec3::ZERO);
                let b = ((g.p + reach - lo) / s).floor().min(Vec3::splat((NODES - 1) as f32));
                if b.cmplt(a).any() {
                    continue;
                }
                let much = g.whole(gap);
                if much <= 0.0 {
                    continue;
                }
                for z in a.z as usize..=b.z as usize {
                    for y in a.y as usize..=b.y as usize {
                        for x in a.x as usize..=b.x as usize {
                            let d = g.p - (lo + Vec3::new(x as f32, y as f32, z as f32) * s);
                            let t = 1.0 - d.length_squared() * r2;
                            if t <= 0.0 {
                                continue;
                            }
                            let w = much * t * t * t;
                            let n = &mut sum[(z * NODES + y) * NODES + x];
                            n[0] += w;
                            n[1] += w * g.u.x;
                            n[2] += w * g.u.y;
                            n[3] += w * g.u.z;
                            n[4] += w * g.u.length_squared();
                            n[5] += w * g.v.x;
                            n[6] += w * g.v.y;
                            n[7] += w * g.v.z;
                            n[8] += w * g.dense;
                            let e = d * w;
                            n[9] += e.x;
                            n[10] += e.y;
                            n[11] += e.z;
                            n[12] += e.x * d.x;
                            n[13] += e.y * d.y;
                            n[14] += e.z * d.z;
                            n[15] += e.x * d.y;
                            n[16] += e.y * d.z;
                            n[17] += e.z * d.x;
                            for a in 0..3 {
                                n[18 + a * 3] += e[a] * g.u.x;
                                n[19 + a * 3] += e[a] * g.u.y;
                                n[20 + a * 3] += e[a] * g.u.z;
                            }
                        }
                    }
                }
            }
            // At a surface half of what is around is air.
            let packed = |n: &[f32; 27]| if n[0] > 0.0 { (2.0 * n[8] / n[0]).clamp(1.0, 4.0) } else { 1.0 };
            let mut torn = vec![0f32; NODES.pow(3)];
            let alone = known.iter().any(|k| !k);
            let rim = |n: [usize; 3], p: Vec3| {
                alone
                    && [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]].iter().any(|a| {
                        !whole(n, a.map(|x| x * (REACH * FINE as f32 * 10.0) as i32))
                            && given.at(p + Vec3::from(a.map(|x| x as f32)) * reach) < 0.0
                    })
            };
            let field: Vec<f32> = sum
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    let node = [i % NODES, i / NODES % NODES, i / (NODES * NODES)];
                    let p = place(node);
                    let mine = whole(node, [0; 3]);
                    let full = n[0] / FULL;
                    if !mine {
                        let there = given.at(p);
                        return if n[0] > 0.0 { there.min((0.4 - full) * 1.6 * gap) } else { there };
                    }
                    if n[0] < 0.02 {
                        return 1.6 * 0.4 * gap;
                    }
                    let (u, apart) = came(n, gap);
                    let d = smooth(0.7, 1.6, apart);
                    torn[i] = d;
                    // Next to what is no grains yet some are missing, but not the snow.
                    let kept = if d < 1.0 {
                        let g = given.at(p - u);
                        if rim(node, p) { g } else { g.max((0.2 - full) * 1.6 * gap) }
                    } else {
                        0.0
                    };
                    // Broken faces are rough at every scale down to the finest the skin can show; what was pressed is
                    // smooth.
                    let loose = if d > 0.0 {
                        (0.4 - full) * 1.6 * gap
                            + if (0.1..0.9).contains(&full) {
                                let q = (p - u * 0.98).as_dvec3() / gap as f64;
                                gap * (0.08 * noise(q / 1.4, 5) + 0.2 * noise(q / 3.7, 6)) as f32 / packed(n).powi_(2)
                            } else {
                                0.0
                            }
                    } else {
                        0.0
                    };
                    kept + (loose - kept) * d
                })
                .map(|d| (d / (1e-3 * gap)).round() * (1e-3 * gap))
                .collect();
            let at = |x: usize, y: usize, z: usize| (z * NODES + y) * NODES + x;
            let sample = |v: &[f32], p: Vec3| {
                let q = ((p - lo) / s).clamp(Vec3::ZERO, Vec3::splat(NODES as f32 - 1.001));
                let i = q.floor();
                let t = q - i;
                let k = at(i.x as usize, i.y as usize, i.z as usize);
                (0..8)
                    .map(|c| {
                        let o = Vec3::new((c & 1) as f32, (c >> 1 & 1) as f32, (c >> 2) as f32);
                        let w = Vec3::ONE - t + o * (2.0 * t - 1.0);
                        w.x * w.y * w.z * v[k + (c & 1) + (c >> 1 & 1) * NODES + (c >> 2) * NODES * NODES]
                    })
                    .sum::<f32>()
            };
            // Surface nets on the cells of this chunk and one row before them.
            let mut name = vec![u32::MAX; NODES.pow(3)];
            for z in 1..CELLS + 3 {
                for y in 1..CELLS + 3 {
                    for x in 1..CELLS + 3 {
                        let v: [f32; 8] =
                            std::array::from_fn(|c| field[at(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2))]);
                        let inside = v.iter().filter(|v| **v < 0.0).count();
                        if inside == 0 || inside == 8 {
                            continue;
                        }
                        let (mut mid, mut n) = (Vec3::ZERO, 0.0);
                        let corner = |c: usize| Vec3::new((c & 1) as f32, (c >> 1 & 1) as f32, (c >> 2) as f32);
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
                            if (v[a] < 0.0) != (v[c] < 0.0) {
                                mid += corner(a).lerp(corner(c), v[a] / (v[a] - v[c]));
                                n += 1.0;
                            }
                        }
                        let mut p = lo + (Vec3::new(x as f32, y as f32, z as f32) + mid / n) * s;
                        name[at(x, y, z)] = out.points.len() as u32;
                        let e = 0.9 * s;
                        let up = Vec3::new(
                            sample(&field, p + Vec3::X * e) - sample(&field, p - Vec3::X * e),
                            sample(&field, p + Vec3::Y * e) - sample(&field, p - Vec3::Y * e),
                            sample(&field, p + Vec3::Z * e) - sample(&field, p - Vec3::Z * e),
                        )
                        .normalize_or(Vec3::Z);
                        // There the seam runs exactly along the side: the point goes onto it, along the surface.
                        for (a, i) in [x, y, z].into_iter().enumerate() {
                            let to = if i == 1 && ends[a] {
                                2
                            } else if i == CELLS + 2 && ends[a + 3] {
                                CELLS + 2
                            } else {
                                continue;
                            };
                            p[a] = lo[a] + to as f32 * s;
                            let mut way = up;
                            way[a] = 0.0;
                            if way.length_squared() > 0.1 {
                                p -= way * (sample(&field, p) / way.length_squared()).clamp(-s, s);
                            }
                        }
                        let k = at(
                            x + (mid.x / n).round() as usize,
                            y + (mid.y / n).round() as usize,
                            z + (mid.z / n).round() as usize,
                        );
                        let m = &sum[k];
                        // The length of the normal says how broken the surface is there.
                        out.packed.push(packed(m));
                        out.points.push(p);
                        out.normals.push(up * (1.0 + torn[k]));
                        out.drift.push(if m[0] > 0.0 { came(m, gap).0 } else { Vec3::ZERO });
                        out.speed.push(if m[0] > 0.0 { Vec3::new(m[5], m[6], m[7]) / m[0] } else { Vec3::ZERO });
                    }
                }
            }
            // A quad lies half a cell before its node: where the next chunk is drawn otherwise, one more row closes the
            // gap.
            let last = [3, 4, 5].map(|k| CELLS + 2 + ends[k] as usize);
            for z in 2..last[2] {
                for y in 2..last[1] {
                    for x in 2..last[0] {
                        let here = field[at(x, y, z)] < 0.0;
                        let mut quad = |a: usize, b: usize, c: usize, d: usize, flip: bool| {
                            let [a, b, c, d] = [a, b, c, d].map(|k| name[k]);
                            if flip {
                                out.triangles.extend([[a, c, b], [a, d, c]])
                            } else {
                                out.triangles.extend([[a, b, c], [a, c, d]])
                            }
                        };
                        if here != (field[at(x + 1, y, z)] < 0.0) {
                            quad(at(x, y - 1, z - 1), at(x, y, z - 1), at(x, y, z), at(x, y - 1, z), !here);
                        }
                        if here != (field[at(x, y + 1, z)] < 0.0) {
                            quad(at(x - 1, y, z - 1), at(x - 1, y, z), at(x, y, z), at(x, y, z - 1), !here);
                        }
                        if here != (field[at(x, y, z + 1)] < 0.0) {
                            quad(at(x - 1, y - 1, z), at(x, y - 1, z), at(x, y, z), at(x - 1, y, z), !here);
                        }
                    }
                }
            }
            if let Some(g) = groups.get(&c) {
                out.loose = g
                    .live
                    .iter()
                    .map(|g| g.1)
                    .chain(g.rest.iter().flat_map(still).map(|g| self.bit(&g.grain)))
                    .filter(|g| {
                        let d = sample(&field, g.p);
                        d > 0.0 && (g.whole(gap) < 0.5 || d > 0.8 * gap || g.v.length_squared() > 0.04)
                    })
                    .collect();
            }
            out
        }
    }
}
