//! Snow, sand or soil that has lain long and lies far wider than anything reaches. It is a plain shape until something
//! comes near: then the patch around that turns into grains which already bear the weight above them, moves, and goes
//! back to sleep where it comes to rest. Cost goes with what moves, not with the size of the field.
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use stoked_core::math::Same;
use stoked_core::{DVec3, Diagnostic, rng::uniform_by, scene::Pose};
use stoked_sim::{
    Rest,
    grains::{Grains, HELD, Matter, ROOT, Solid, Whole},
};

/// Nodes along a side of a chunk, the piece that wakes and sleeps as one.
pub const CHUNK: i32 = 4;
/// Slower than this is at rest, m/s.
const CALM: f32 = 0.04;
/// Share of the usual packing below which a grain counts as loose.
const LOOSE: f32 = 0.35;
/// Frames of calm before a chunk sleeps.
const QUIET: u8 = 3;
/// A chunk of the grid, counted along x, y and z.
pub type Spot3 = [i32; 3];

/// A closed mesh at rest in the world, sorted into columns so that a place can be tested quickly.
#[derive(Clone)]
pub struct Body {
    points: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    lo: DVec3,
    hi: DVec3,
    side: f64,
    n: [usize; 2],
    bins: Vec<Vec<u32>>,
    band: f64,
    /// Faces that lie against another body of the same snow and so are no surface.
    hidden: Vec<bool>,
}
impl Body {
    /// `band`: how far from the surface distances are told apart.
    pub fn new(points: Vec<DVec3>, triangles: &[[u32; 3]], band: f64, name: &str) -> Result<Self, Diagnostic> {
        let mut sides: HashMap<(u32, u32), i32> = HashMap::new();
        for t in triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *sides.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        if triangles.is_empty() || sides.values().any(|s| *s != 2) {
            return Err(Diagnostic::error(
                "OPEN_MESH",
                name,
                "snow, sand or soil that lies must be a closed mesh: in Blender, give the surface a bottom and sides, and merge points that lie on each other",
            ));
        }
        // Faces look out, whichever way they were made.
        let volume: f64 = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| points[k as usize] - points[0]);
                a.dot(b.cross(c))
            })
            .sum();
        let turned: Vec<[u32; 3]>;
        let triangles = if volume < 0.0 {
            turned = triangles.iter().map(|t| [t[0], t[2], t[1]]).collect();
            &turned[..]
        } else {
            triangles
        };
        let [lo, hi] = points.iter().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], p| [a.min(*p), b.max(*p)]);
        let side = ((hi - lo).truncate().max_element() / 400.0).max(band * 4.0);
        let n = [0, 1].map(|a| ((hi[a] - lo[a] + 2.0 * band) / side) as usize + 1);
        let mut b = Self {
            points,
            triangles: triangles.to_vec(),
            lo,
            hi,
            side,
            n,
            bins: vec![vec![]; n[0] * n[1]],
            band,
            hidden: vec![false; triangles.len()],
        };
        for (i, t) in triangles.iter().enumerate() {
            let p = t.map(|k| b.points[k as usize]);
            let (a, c) = (p[0].min(p[1]).min(p[2]) - band, p[0].max(p[1]).max(p[2]) + band);
            let ([x0, y0], [x1, y1]) = (b.bin(a), b.bin(c));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    b.bins[y * n[0] + x].push(i as u32);
                }
            }
        }
        Ok(b)
    }
    fn bin(&self, p: DVec3) -> [usize; 2] {
        [0, 1].map(|a| (((p[a] - self.lo[a] + self.band) / self.side).max(0.0) as usize).min(self.n[a] - 1))
    }
    fn near(&self, p: DVec3) -> &[u32] {
        let [x, y] = self.bin(p);
        &self.bins[y * self.n[0] + x]
    }
    /// Heights at which a plumb line passes the surface, from below, and how far up the face there looks.
    pub fn plumb(&self, x: f64, y: f64) -> Vec<f64> {
        // A hair to the side, so that no line runs along an edge.
        let (x, y) = (x + 1.37e-7, y + 2.11e-7);
        if x < self.lo.x || y < self.lo.y || x > self.hi.x || y > self.hi.y {
            return vec![];
        }
        let mut out: Vec<f64> = self
            .near(DVec3::new(x, y, 0.0))
            .iter()
            .filter_map(|t| {
                let [a, b, c] = self.triangles[*t as usize].map(|k| self.points[k as usize]);
                let cross = |p: DVec3, q: DVec3| (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
                let (u, v, w) = (cross(b, c), cross(c, a), cross(a, b));
                if !((u > 0.0 && v > 0.0 && w > 0.0) || (u < 0.0 && v < 0.0 && w < 0.0)) {
                    return None;
                }
                Some((a.z * u + b.z * v + c.z * w) / (u + v + w))
            })
            .collect();
        out.sort_by(f64::total_cmp);
        out
    }
    /// How deep below the surface a place in this column is, or `None` outside.
    pub fn under(column: &[f64], z: f64) -> Option<f64> {
        let above = column.iter().filter(|c| **c > z).count();
        (above % 2 == 1).then(|| column[column.len() - above] - z)
    }
    /// Distances to the surface, negative inside, no further than the band: a cube of `side` places along x, y and z
    /// for each of `corners`, `gap` apart from there on. `under` tells the sides apart, the GPU how far it is.
    pub fn cubes(&self, corners: &[DVec3], side: usize, gap: f64) -> Result<Vec<f32>, Diagnostic> {
        let mut start = vec![0u32];
        let mut list = vec![];
        for b in &self.bins {
            list.extend(b.iter().filter(|t| !self.hidden[**t as usize]));
            start.push(list.len() as u32);
        }
        let columns: Vec<(u32, Vec<f64>)> = corners
            .par_iter()
            .flat_map_iter(|c| {
                (0..side * side).map(move |k| {
                    let p = *c + DVec3::new((k % side) as f64, (k / side) as f64, 0.0) * gap;
                    let [x, y] = self.bin(p);
                    ((y * self.n[0] + x) as u32, self.plumb(p.x, p.y))
                })
            })
            .collect();
        let bins: Vec<u32> = columns.iter().map(|c| c.0).collect();
        let mut far = stoked_sim::shape::far(
            &self.points,
            &self.triangles,
            [&start, &list],
            corners,
            &bins,
            side,
            gap,
            self.band,
        )?;
        far.par_chunks_mut(side.pow(3)).zip(corners).zip(columns.par_chunks(side * side)).for_each(
            |((far, c), columns)| {
                for (i, d) in far.iter_mut().enumerate() {
                    let column = &columns[i % (side * side)].1;
                    if !column.is_empty() && Self::under(column, c.z + (i / (side * side)) as f64 * gap).is_some() {
                        *d = -*d;
                    }
                }
            },
        );
        Ok(far)
    }
    /// One place, on the processor: what the tests hold `cubes` against.
    #[cfg(test)]
    pub fn signed(&self, p: DVec3, column: &[f64]) -> f64 {
        let far = self
            .near(p)
            .iter()
            .filter(|t| !self.hidden[**t as usize])
            .map(|t| {
                let [a, b, c] = self.triangles[*t as usize].map(|k| self.points[k as usize]);
                p.distance_squared(stoked_sim::grains::closest(p, a, b, c))
            })
            .fold(f64::INFINITY, f64::min)
            .sqrt()
            .min(self.band);
        if Self::under(column, p.z).is_some() { -far } else { far }
    }
    /// Smooth normals, one for each point; faces that meet at a sharp edge share theirs with none.
    pub fn normals(&self) -> Vec<glam::Vec3> {
        let mut out = vec![DVec3::ZERO; self.points.len()];
        for (t, _) in self.triangles.iter().zip(&self.hidden).filter(|x| !x.1) {
            let [a, b, c] = t.map(|k| self.points[k as usize]);
            let n = (b - a).cross(c - a);
            for k in t {
                out[*k as usize] += n;
            }
        }
        out.into_iter().map(|n| n.normalize_or_zero().as_vec3()).collect()
    }
    /// Least and greatest corner.
    pub fn bounds(&self) -> [DVec3; 2] {
        [self.lo, self.hi]
    }
    /// A corner of its mesh.
    pub fn point(&self, i: u32) -> DVec3 {
        self.points[i as usize]
    }
    /// Is this triangle drawn?
    pub fn shown(&self, t: usize) -> bool {
        !self.hidden[t]
    }
    /// Bodies laid side by side are one: find the faces where they touch.
    pub fn join(all: &mut [Bed]) {
        let found: Vec<Vec<bool>> = (0..all.len())
            .map(|k| {
                let b = &all[k].body;
                b.triangles
                    .par_iter()
                    .map(|t| {
                        let [x, y, z] = t.map(|i| b.points[i as usize]);
                        let p = (x + y + z) / 3.0 + (y - x).cross(z - x).normalize_or_zero() * 0.1 * b.band;
                        all.iter()
                            .enumerate()
                            .any(|(j, o)| j != k && Body::under(&o.body.plumb(p.x, p.y), p.z).is_some())
                    })
                    .collect()
            })
            .collect();
        for (b, h) in all.iter_mut().zip(found) {
            b.body.hidden = h;
        }
    }
}

/// One source that lies.
pub struct Bed {
    pub body: Body,
    pub kind: u32,
    pub matter: Matter,
    pub seed: u64,
    /// How deep its crust goes, meters, and how many times as strong it is.
    pub crust: f64,
    pub crisp: f64,
}
/// Strength of a grain against its fellows: lumps in lumps, down to a few grains, so that it breaks into pieces of
/// every size.
fn vary(m: &Matter, seed: u64, p: DVec3, gap: f64) -> f64 {
    if m.uneven <= 0.0 {
        return 1.0;
    }
    let (mut wide, mut sum, mut all, mut k) = (m.lump, 0.0, 0.0, 0);
    while wide > 2.5 * gap && k < 6 {
        let w = 0.8f64.powi_(k);
        sum += w * noise(p / wide + k as f64 * 7.3, seed ^ k as u64);
        all += w * w;
        wide *= 0.45;
        k += 1;
    }
    // Even in ratio: weak seams cut through strong lumps.
    let even = if all == 0.0 { 1.0 } else { (2.6 * m.uneven * sum / all.sqrt()).exp_().clamp(0.03, 6.0) };
    if m.blocks > 0.0 { even.powf_(0.4) * seams(p, m.blocks, seed, gap) } else { even }
}
/// Share of the bond left at a place in material that lies in blocks about `wide` across: a tenth on the borders
/// between them, a third on those between the parts of a block, all of it inside. A border is two grains thick, the
/// least that the grid can tell from a strong bond.
pub(crate) fn seams(p: DVec3, wide: f64, seed: u64, gap: f64) -> f64 {
    let one = |p: DVec3, wide: f64, seed: u64| {
        // Borders are not quite flat.
        let q = p / wide
            + 0.12
                * DVec3::new(
                    noise(p / wide * 3.1, seed ^ 91),
                    noise(p / wide * 3.1, seed ^ 92),
                    noise(p / wide * 3.1, seed ^ 93),
                );
        let b = q.floor();
        let mut near = [(f64::MAX, DVec3::ZERO); 2];
        for c in 0..27 {
            let o = b + DVec3::new((c % 3) as f64, (c / 3 % 3) as f64, (c / 9) as f64) - 1.0;
            let i = o.as_i64vec3();
            let id = (i.x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (i.y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                ^ (i.z as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
            let at = o
                + 0.1
                + 0.8 * DVec3::new(uniform_by(id, seed ^ 71), uniform_by(id, seed ^ 72), uniform_by(id, seed ^ 73));
            let d = at.distance_squared(q);
            if d < near[0].0 {
                near[1] = near[0];
                near[0] = (d, at);
            } else if d < near[1].0 {
                near[1] = (d, at);
            }
        }
        let [(_, a), (_, c)] = near;
        ((a + c) * 0.5 - q).dot((c - a).normalize()) * wide
    };
    let weak = |d: f64, left: f64| left + (1.0 - left) * ((d / gap - 0.7) / 0.8).clamp(0.0, 1.0);
    weak(one(p, wide, seed), 0.1).min(if wide > 16.0 * gap { weak(one(p, wide * 0.42, seed ^ 5), 0.35) } else { 1.0 })
}
/// Smooth noise, -1 to 1, that changes over about one meter.
pub fn noise(p: DVec3, seed: u64) -> f64 {
    let b = stoked_core::math::low3(p);
    let f = p - b;
    let f = f * f * (3.0 - 2.0 * f);
    (0..8u64)
        .map(|c| {
            let o = DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64);
            let q = (b + o).as_i64vec3();
            let w = (0..3).map(|a| if o[a] > 0.0 { f[a] } else { 1.0 - f[a] }).product::<f64>();
            w * (2.0
                * uniform_by(
                    (q.x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ (q.y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                        ^ (q.z as u64).wrapping_mul(0x1656_67b1_9e37_79f9),
                    seed,
                )
                - 1.0)
        })
        .sum()
}

struct Stored {
    grains: Vec<Whole>,
    first: usize,
}
/// The chunks of a box.
#[derive(Clone, Copy)]
struct Rows {
    n: [i32; 3],
    wide: f64,
    min: DVec3,
}
impl Rows {
    fn at(&self, c: Spot3) -> Option<usize> {
        (0..3).all(|a| c[a] >= 0 && c[a] < self.n[a]).then(|| ((c[2] * self.n[1] + c[1]) * self.n[0] + c[0]) as usize)
    }
    fn of(&self, w: &Whole) -> Option<usize> {
        self.at(w.spot.x.map(|x| (x / CHUNK as f32).floor() as i32))
    }
    fn spot(&self, i: usize) -> Spot3 {
        let i = i as i32;
        [i % self.n[0], i / self.n[0] % self.n[1], i / (self.n[0] * self.n[1])]
    }
    fn low(&self, c: Spot3) -> DVec3 {
        self.min + DVec3::from(c.map(f64::from)) * self.wide
    }
    /// Chunks at the rim of the box hold still, or the rest of the field would push against nothing.
    fn rim(&self, c: Spot3) -> bool {
        (0..3).any(|a| c[a] < 1 || c[a] >= self.n[a] - 1)
    }
}
/// Everything that lies in the box of a heap: what sleeps as a shape and what is awake as grains.
pub struct Field {
    pub beds: Vec<Bed>,
    rows: Rows,
    gap: f64,
    awake: HashMap<usize, u8>,
    held: HashSet<usize>,
    stored: HashMap<usize, Stored>,
    /// Chunks that are grains now, and since which frame.
    pub made: HashMap<Spot3, i32>,
    /// Grains put to rest, the frame from which on they are, and the one at which they left again.
    pub rest: Vec<(Whole, i32, i32)>,
    /// Something reached the rim of the box.
    pub edge: bool,
    /// Most grains on the GPU at once, and all ever made.
    pub most: usize,
}

impl Field {
    /// All of it asleep.
    pub fn new(beds: Vec<Bed>, g: &Grains) -> Self {
        let cell = g.settings.cell;
        Self {
            beds,
            rows: Rows { n: g.nodes().map(|n| n as i32 / CHUNK), wide: cell * CHUNK as f64, min: g.settings.min },
            gap: cell / 2.0,
            awake: HashMap::new(),
            held: HashSet::new(),
            stored: HashMap::new(),
            made: HashMap::new(),
            rest: vec![],
            edge: false,
            most: 0,
        }
    }
    /// Grains of a chunk that nothing has touched yet.
    fn grow(&self, c: Spot3, solids: &[(Solid, f64)], there: &[Pose]) -> Vec<(DVec3, u32, f64, f64)> {
        let (lo, wide) = (self.rows.low(c), self.rows.wide);
        let n = 2 * CHUNK;
        let mut out = vec![];
        for b in &self.beds {
            let [a, z] = b.body.bounds();
            if (lo + wide).cmplt(a).any() || lo.cmpgt(z).any() {
                continue;
            }
            for y in 0..n {
                for x in 0..n {
                    let mid = lo + (DVec3::new(x as f64, y as f64, 0.0) + 0.5) * self.gap;
                    let column = b.body.plumb(mid.x, mid.y);
                    if column.is_empty() {
                        continue;
                    }
                    for z in 0..n {
                        let id = ((c[2] as u64 * 16 + z as u64) << 42)
                            ^ ((c[1] as u64 * 16 + y as u64) << 21)
                            ^ (c[0] as u64 * 16 + x as u64);
                        // Shifted just enough to hide the rows: more would make the ground it rests on uneven.
                        let p = mid
                            + (DVec3::new(
                                uniform_by(id, b.seed),
                                uniform_by(id, b.seed ^ 11),
                                uniform_by(id, b.seed ^ 23),
                            ) - 0.5)
                                * 0.4
                                * self.gap
                            + DVec3::Z * z as f64 * self.gap;
                        let Some(deep) = Body::under(&column, p.z) else { continue };
                        if solids.iter().zip(there).any(|((s, _), at)| s.holds(at.local(p))) {
                            continue;
                        }
                        let firm = 1.0 + (b.crisp - 1.0) * (1.5 - deep / b.crust.max(1e-6)).clamp(0.0, 1.0);
                        out.push((p, b.kind, vary(&b.matter, b.seed, p, self.gap) * firm, deep));
                    }
                }
            }
        }
        out
    }
    /// Get ready for the way from one frame to the next, the one numbered `f`. `way` tells where movers are at a share
    /// of it.
    pub fn wake(
        &mut self,
        g: &mut Grains,
        f: i32,
        span: f64,
        solids: &[(Solid, f64)],
        home: &mut Vec<[f32; 4]>,
        way: impl Fn(usize, f64) -> Pose,
    ) -> Result<(), Diagnostic> {
        let rows = self.rows;
        let still = Rest { calm: CALM, loose: LOOSE };
        let [fast, near] = g.stir(span, still)?;
        let mut awake: HashMap<usize, u8> = HashMap::new();
        for (c, n) in fast.iter().enumerate() {
            if *n < 12 {
                continue;
            }
            awake.insert(c, 0);
            // What moves wakes all around it, or it would break along the edges of what sleeps.
            let s = rows.spot(c);
            for k in 0..27 {
                if let Some(c) = rows.at([s[0] + k % 3 - 1, s[1] + k / 3 % 3 - 1, s[2] + k / 9 - 1]) {
                    awake.entry(c).or_insert(0);
                }
            }
        }
        for (c, q) in &self.awake {
            if q + 1 < QUIET {
                awake.entry(*c).or_insert(q + 1);
            }
        }
        for (m, (s, _)) in solids.iter().enumerate() {
            let at = [0.0, 0.25, 0.5, 0.75, 1.0].map(|t| way(m, t));
            if at.iter().all(|p| p.p.distance(at[0].p) < 1e-7 && p.q.dot(at[0].q).abs() > 1.0 - 1e-12) {
                continue;
            }
            // The solid's own box, and a hand's breadth of cells around it.
            let more = 7.0 * g.settings.cell + rows.wide * 0.5;
            let (lo, hi) =
                (s.origin + 3.0 * s.h - more, s.origin + DVec3::from(s.n.map(|x| x as f64 - 4.0)) * s.h + more);
            for at in at {
                let (mut a, mut b) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
                for k in 0..8 {
                    let p = at.point(DVec3::new(
                        if k & 1 == 0 { lo.x } else { hi.x },
                        if k & 2 == 0 { lo.y } else { hi.y },
                        if k & 4 == 0 { lo.z } else { hi.z },
                    ));
                    a = a.min(p);
                    b = b.max(p);
                }
                let (a, b) = (((a - rows.min) / rows.wide).floor(), ((b - rows.min) / rows.wide).floor());
                let c = |v: f64, k: usize| (v as i32).clamp(0, rows.n[k] - 1);
                for z in c(a.z, 2)..=c(b.z, 2) {
                    for y in c(a.y, 1)..=c(b.y, 1) {
                        for x in c(a.x, 0)..=c(b.x, 0) {
                            let p = at.local(rows.low([x, y, z]) + 0.5 * rows.wide);
                            if p.cmpge(lo).all() && p.cmple(hi).all() {
                                awake.insert(rows.at([x, y, z]).unwrap(), 0);
                            }
                        }
                    }
                }
            }
        }
        // Empty air needs no waking, and the rim none either.
        let beds: Vec<[DVec3; 2]> = self.beds.iter().map(|b| b.body.bounds()).collect();
        let filled = |c: Spot3| {
            let lo = rows.low(c);
            beds.iter().any(|[a, z]| (lo + rows.wide).cmpge(*a).all() && lo.cmple(*z).all())
        };
        let mut edge = false;
        awake.retain(|c, _| {
            let s = rows.spot(*c);
            let there = filled(s) || self.stored.contains_key(c) || fast[*c] > 0 || self.held.contains(c);
            if there && rows.rim(s) {
                edge |= filled(s) && s[2] > 0 && s[2] < rows.n[2] - 1;
                return false;
            }
            there
        });
        self.edge |= edge;
        let mut held: HashSet<usize> = near.iter().enumerate().filter(|x| *x.1 > 0).map(|x| x.0).collect();
        for c in awake.keys() {
            let s = rows.spot(*c);
            for k in 0..27 {
                if let Some(c) = rows.at([s[0] + k % 3 - 1, s[1] + k / 3 % 3 - 1, s[2] + k / 9 - 1]) {
                    held.insert(c);
                }
            }
        }
        held.retain(|c| !awake.contains_key(c) && !rows.rim(rows.spot(*c)));
        let free = |w: &mut Whole| {
            if w.traits.kind & ROOT == 0 {
                w.traits.kind &= !HELD
            }
        };
        // Those that came to rest leave the GPU, unless something near still leans on them.
        let mut place = vec![0u32; near.len()];
        for c in &held {
            place[*c] = 2;
        }
        for c in awake.keys() {
            place[*c] = 1;
        }
        let mut out = g.rest(&place, still)?;
        let chunk = |w: &Whole| rows.of(w).unwrap();
        out.par_sort_by_key(|w| (chunk(w), w.spot.id));
        for v in out.chunk_by(|a, b| chunk(a) == chunk(b)) {
            let c = chunk(&v[0]);
            let first = self.rest.len();
            self.rest.extend(v.iter().map(|w| (*w, f, i32::MAX)));
            // Something may have come to rest there before: keep all of it together.
            if let Some(old) = self.stored.remove(&c) {
                for r in &mut self.rest[old.first..old.first + old.grains.len()] {
                    r.2 = f;
                }
                let more: Vec<_> = old.grains.iter().map(|w| (*w, f, i32::MAX)).collect();
                self.rest.extend(more);
                self.stored.insert(c, Stored { grains: v.iter().chain(&old.grains).copied().collect(), first });
            } else {
                self.stored.insert(c, Stored { grains: v.to_vec(), first });
            }
        }
        // And those that are needed come back, or come to be.
        let mut want: Vec<usize> = awake.keys().chain(&held).copied().collect();
        want.sort_unstable();
        let mut back = vec![];
        for c in &want {
            if let Some(s) = self.stored.remove(c) {
                for r in &mut self.rest[s.first..s.first + s.grains.len()] {
                    r.2 = f;
                }
                back.extend(s.grains);
            }
        }
        let there: Vec<Pose> = (0..solids.len()).map(|m| way(m, 0.0)).collect();
        let new: Vec<Spot3> =
            want.iter().map(|c| rows.spot(*c)).filter(|s| filled(*s) && !self.made.contains_key(s)).collect();
        let fresh: Vec<Vec<_>> = new.par_iter().map(|s| self.grow(*s, solids, &there)).collect();
        for (s, v) in new.iter().zip(fresh) {
            self.made.insert(*s, f);
            for (p, kind, vary, deep) in v {
                if !g.free(p) {
                    continue;
                }
                back.push(g.whole(p, kind, vary as f32, deep));
                home.push([p.x as f32, p.y as f32, p.z as f32, deep as f32]);
            }
        }
        for w in &mut back {
            if awake.contains_key(&chunk(w)) {
                free(w);
            } else {
                w.traits.kind |= HELD;
            }
        }
        g.put(&back)?;
        self.most = self.most.max(g.len());
        (self.awake, self.held) = (awake, held);
        Ok(())
    }
    /// How many chunks are awake.
    pub fn awake(&self) -> usize {
        self.awake.len()
    }
}
#[cfg(test)]
mod seam_tests {
    use super::*;
    /// Weak borders, strong insides, and blocks as wide as asked for.
    #[test]
    fn blocks_are_as_wide_as_asked() {
        let (gap, wide) = (0.004, 0.09);
        let mut lengths = vec![];
        let (mut weak, mut all) = (0, 0);
        for k in 0..400 {
            let a = DVec3::new(uniform_by(k, 1), uniform_by(k, 2), uniform_by(k, 3)) * 5.0;
            let mut run = 0.0;
            for i in 0..250 {
                let s = seams(a + DVec3::X * i as f64 * gap, wide, 7, gap);
                all += 1;
                if s < 0.2 {
                    weak += 1;
                    if run > 3.0 * gap {
                        lengths.push(run);
                    }
                    run = 0.0;
                } else {
                    run += gap;
                }
            }
        }
        let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
        let share = weak as f64 / all as f64;
        assert!(mean > 0.4 * wide && mean < 1.1 * wide, "{mean}");
        assert!(share > 0.03 && share < 0.25, "{share}");
    }
}
