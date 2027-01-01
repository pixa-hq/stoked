//! Convex solids: cutting, Voronoi fracture, mass, and what the collision code needs to know.
use glam::DMat3;
use rayon::prelude::*;
use stoked_core::math::Same;
use stoked_core::{DQuat, DVec3};

/// A flat side. `neighbor` is the piece on the other side of a cut, if there is one.
#[derive(Clone, Debug)]
pub struct Side {
    pub points: Vec<DVec3>,
    pub normal: DVec3,
    pub neighbor: Option<u32>,
}

/// Convex solid in world space. Sides wind counterclockwise seen from outside.
#[derive(Clone, Debug)]
pub struct Solid {
    pub sides: Vec<Side>,
}

/// Two pieces sharing a face.
#[derive(Clone, Copy, Debug)]
pub struct Seam {
    pub a: u32,
    pub b: u32,
    pub center: DVec3,
    /// From a to b.
    pub normal: DVec3,
    pub area: f64,
    /// Times the strength of the material.
    pub times: f64,
    /// Share of the area that is steel: 0.01 is ordinary reinforced concrete.
    pub steel: f64,
}

/// Where a solid's mass is. `q` turns body axes, along which `moment` is measured, into world axes.
#[derive(Clone, Copy, Debug)]
pub struct Mass {
    pub volume: f64,
    pub center: DVec3,
    pub q: DQuat,
    /// Per unit density.
    pub moment: DVec3,
}

fn area2(p: &[DVec3]) -> DVec3 {
    (1..p.len().max(2) - 1).map(|i| (p[i] - p[0]).cross(p[i + 1] - p[0])).sum()
}

impl Solid {
    pub fn block(lo: DVec3, hi: DVec3) -> Self {
        let p = |i: usize| {
            DVec3::new(
                if i & 1 > 0 { hi.x } else { lo.x },
                if i & 2 > 0 { hi.y } else { lo.y },
                if i & 4 > 0 { hi.z } else { lo.z },
            )
        };
        let side = |i: [usize; 4]| {
            let points: Vec<_> = i.map(p).to_vec();
            Side { normal: area2(&points).normalize(), points, neighbor: None }
        };
        Self {
            sides: [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]
                .map(side)
                .to_vec(),
        }
    }
    pub fn points(&self) -> impl Iterator<Item = DVec3> + '_ {
        self.sides.iter().flat_map(|s| s.points.iter().copied())
    }
    pub fn bounds(&self) -> [DVec3; 2] {
        self.points().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], p| [a.min(p), b.max(p)])
    }

    /// Keep the part where `normal . x <= offset`. None if nothing is left.
    pub fn cut(&self, normal: DVec3, offset: f64, neighbor: Option<u32>) -> Option<Self> {
        let [lo, hi] = self.bounds();
        let eps = 1e-9 * (hi - lo).length();
        if self.points().all(|p| normal.dot(p) - offset <= eps) {
            return Some(self.clone());
        }
        if self.points().all(|p| normal.dot(p) - offset >= -eps) {
            return None;
        }
        let (mut sides, mut rim) = (vec![], vec![]);
        for s in &self.sides {
            let mut kept = vec![];
            for (i, &a) in s.points.iter().enumerate() {
                let b = s.points[(i + 1) % s.points.len()];
                let (da, db) = (normal.dot(a) - offset, normal.dot(b) - offset);
                if da <= eps {
                    kept.push(a);
                }
                if da.abs() <= eps {
                    rim.push(a);
                }
                if (da < -eps && db > eps) || (da > eps && db < -eps) {
                    let x = a + (b - a) * (da / (da - db));
                    kept.push(x);
                    rim.push(x);
                }
            }
            if kept.len() >= 3 && area2(&kept).length() > eps * eps {
                sides.push(Side { points: kept, ..s.clone() });
            }
        }
        if rim.len() < 3 {
            return None;
        }
        let center = rim.iter().sum::<DVec3>() / rim.len() as f64;
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        let mut round: Vec<(f64, DVec3)> =
            rim.into_iter().map(|p| ((p - center).dot(v).atan2_((p - center).dot(u)), p)).collect();
        round.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut points: Vec<DVec3> = vec![];
        for (_, p) in round {
            if points.last().is_none_or(|q| q.distance(p) > 4.0 * eps) {
                points.push(p);
            }
        }
        while points.len() > 1 && points[0].distance(points[points.len() - 1]) <= 4.0 * eps {
            points.pop();
        }
        if points.len() >= 3 {
            sides.push(Side { points, normal, neighbor });
        }
        (sides.len() >= 4).then_some(Self { sides })
    }

    /// One piece around each seed; seeds must lie inside. Piece i belongs to seed i, and is None if too thin to exist.
    pub fn shatter(&self, seeds: &[DVec3]) -> Vec<Option<Self>> {
        seeds
            .par_iter()
            .enumerate()
            .map(|(i, &s)| {
                let mut near: Vec<(f64, u32)> = seeds
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(j, t)| (t.distance_squared(s), j as u32))
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut piece = self.clone();
                let mut reach = piece.points().map(|p| p.distance_squared(s)).fold(0.0, f64::max);
                for (d2, j) in near {
                    // A seed twice as far as the farthest corner cannot cut anything any more.
                    if d2 > 4.0 * reach {
                        break;
                    }
                    let t = seeds[j as usize];
                    let n = (t - s).normalize_or_zero();
                    if n == DVec3::ZERO {
                        if (j as usize) < i {
                            return None;
                        } else {
                            continue;
                        }
                    }
                    piece = piece.cut(n, n.dot(s + t) / 2.0, Some(j))?;
                    reach = piece.points().map(|p| p.distance_squared(s)).fold(0.0, f64::max);
                }
                Some(piece)
            })
            .collect()
    }

    pub fn mass(&self) -> Mass {
        let o = self.sides[0].points[0];
        let (mut six, mut first, mut second) = (0.0, DVec3::ZERO, DMat3::ZERO);
        for s in &self.sides {
            for i in 1..s.points.len() - 1 {
                let t = [s.points[0] - o, s.points[i] - o, s.points[i + 1] - o];
                let v = t[0].dot(t[1].cross(t[2]));
                let sum = t[0] + t[1] + t[2];
                six += v;
                first += sum * v;
                for p in t.into_iter().chain([sum]) {
                    second += DMat3::from_cols(p * p.x, p * p.y, p * p.z) * v;
                }
            }
        }
        let volume = six / 6.0;
        let c = first / (4.0 * six);
        let m = second * (1.0 / 120.0) - DMat3::from_cols(c * c.x, c * c.y, c * c.z) * volume;
        let (q, d) = principal(m);
        // From spread along each axis to resistance around it.
        Mass { volume, center: o + c, q, moment: DVec3::new(d.y + d.z, d.z + d.x, d.x + d.y) }
    }
}

/// Eigenvectors, as a rotation, and eigenvalues of a symmetric matrix, by Jacobi rotations.
fn principal(m: DMat3) -> (DQuat, DVec3) {
    let (mut a, mut r) = (m, DMat3::IDENTITY);
    for k in 0..24 {
        let (p, q) = [(0, 1), (0, 2), (1, 2)][k % 3];
        let off = a.col(q)[p];
        if off.abs() < 1e-14 * (a.x_axis.x + a.y_axis.y + a.z_axis.z).abs() {
            continue;
        }
        let t = 0.5 * (2.0 * off).atan2_(a.col(q)[q] - a.col(p)[p]);
        let mut j = DMat3::IDENTITY;
        j.col_mut(p)[p] = t.cos_();
        j.col_mut(q)[q] = t.cos_();
        j.col_mut(q)[p] = t.sin_();
        j.col_mut(p)[q] = -t.sin_();
        a = j.transpose() * a * j;
        r *= j;
    }
    (DQuat::from_mat3(&r).normalize(), DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z))
}

/// Faces shared by the pieces of one shattering, each found once.
pub fn seams(pieces: &[Option<Solid>]) -> Vec<Seam> {
    let mut out = vec![];
    for (a, p) in pieces.iter().enumerate() {
        for s in p.iter().flat_map(|p| &p.sides) {
            let Some(b) = s.neighbor.filter(|b| (a as u32) < *b && pieces[*b as usize].is_some()) else { continue };
            let area = area2(&s.points).length() / 2.0;
            let (mut c, mut w) = (DVec3::ZERO, 0.0);
            for i in 1..s.points.len() - 1 {
                let k = (s.points[i] - s.points[0]).cross(s.points[i + 1] - s.points[0]).length();
                c += (s.points[0] + s.points[i] + s.points[i + 1]) / 3.0 * k;
                w += k;
            }
            if w > 0.0 {
                out.push(Seam { a: a as u32, b, center: c / w, normal: s.normal, area, times: 1.0, steel: 0.0 });
            }
        }
    }
    out
}

impl Solid {
    /// The solid a closed convex mesh encloses, or why it is not one.
    pub fn from_mesh(points: &[DVec3], triangles: &[[u32; 3]]) -> Result<Self, String> {
        let (lo, hi) = points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        let eps = 1e-5 * (hi - lo).length();
        let mut sides: Vec<Side> = vec![];
        for t in triangles {
            let p = t.map(|i| points[i as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            if n == DVec3::ZERO
                || sides.iter().any(|s| s.normal.dot(n) > 1.0 - 1e-6 && s.normal.dot(p[0] - s.points[0]).abs() < eps)
            {
                continue;
            }
            if points.iter().any(|q| n.dot(*q - p[0]) > eps) {
                return Err("it is not convex; build it from convex parts".into());
            }
            let mut flat: Vec<DVec3> = vec![];
            for q in points.iter().filter(|q| n.dot(**q - p[0]).abs() < eps) {
                if flat.iter().all(|x| x.distance(*q) > eps) {
                    flat.push(*q);
                }
            }
            let c = flat.iter().sum::<DVec3>() / flat.len() as f64;
            let u = n.any_orthonormal_vector();
            let v = n.cross(u);
            flat.sort_by(|a, b| {
                (*a - c).dot(v).atan2_((*a - c).dot(u)).total_cmp(&(*b - c).dot(v).atan2_((*b - c).dot(u)))
            });
            sides.push(Side { points: flat, normal: n, neighbor: None });
        }
        if sides.len() < 4 {
            return Err("it encloses no volume".into());
        }
        Ok(Self { sides })
    }
    /// Points spread evenly through the inside, about `gap` apart; at least one.
    pub fn fill(&self, gap: f64) -> Vec<DVec3> {
        let [lo, hi] = self.bounds();
        let n = ((hi - lo) / gap).ceil().max(DVec3::ONE);
        let step = (hi - lo) / n;
        let [x, y, z] = n.to_array().map(|v| v as usize);
        let mut out: Vec<DVec3> = (0..x * y * z)
            .map(|i| lo + step * (DVec3::new((i % x) as f64, (i / x % y) as f64, (i / (x * y)) as f64) + 0.5))
            .filter(|p| self.holds(*p))
            .collect();
        if out.is_empty() {
            out.push(self.mass().center);
        }
        out
    }
    pub fn holds(&self, p: DVec3) -> bool {
        self.sides.iter().all(|s| s.normal.dot(p - s.points[0]) <= 0.0)
    }
}

/// A piece of part `part`. Sides with a neighbor are fresh breaks.
#[derive(Clone, Debug)]
pub struct Piece {
    pub part: usize,
    pub solid: Solid,
}

/// Cut every part into pieces about `size` wide, and find all shared faces, within parts and where parts touch.
/// A part thinner than `size` is cut across its thickness only.
/// `uneven`, 0 to 1: crowds the cuts in some places and spaces them out in others, cuts a share of the pieces again and
/// again, and knocks off corners, which hold only half as well. 0 gives pieces of much the same size.
pub fn break_up(parts: &[Solid], size: f64, seed: u64, uneven: f64) -> (Vec<Piece>, Vec<Seam>) {
    let b = break_most(parts, &[], size, seed, uneven);
    (b.pieces, b.seams)
}

/// What `break_most` makes. `dropped`: joints between two parts that were too small to count, though these touch.
pub struct Broken {
    pub pieces: Vec<Piece>,
    pub seams: Vec<Seam>,
    pub dropped: Vec<Seam>,
}

/// As `break_up`, but parts marked true in `whole` stay in one piece. It may be shorter than `parts`; the rest are cut.
pub fn break_most(parts: &[Solid], whole: &[bool], size: f64, seed: u64, uneven: f64) -> Broken {
    use stoked_core::rng::uniform;
    let kept = |k: usize| whole.get(k) == Some(&true);
    let cut: Vec<(Vec<Solid>, Vec<Seam>)> = parts
        .par_iter()
        .enumerate()
        .map(|(k, part)| {
            if kept(k) {
                return (vec![part.clone()], vec![]);
            }
            let [lo, hi] = part.bounds();
            let d = hi - lo;
            let volume: f64 = d.to_array().iter().map(|x| x.min(size)).product();
            let want = (part.mass().volume / volume).round().max(1.0) as usize;
            let id = |i: u64| (seed << 48) ^ ((k as u64) << 24) ^ i;
            // Best of a few tries keeps pieces from being all alike or slivers.
            let mut seeds: Vec<DVec3> = vec![];
            let mut i = 0u64;
            while seeds.len() < want && i < want as u64 * 200 {
                // Seeds count as closer together where the pieces should be large.
                let wide = |p: DVec3| {
                    if uneven > 0.0 { (1.6 * uneven * (swell(p / (2.5 * size), seed) - 0.5)).exp_() } else { 1.0 }
                };
                let best = (0..if uneven > 0.0 { 6 } else { 3 })
                    .filter_map(|t| {
                        let j = id(i * if uneven > 0.0 { 6 } else { 4 } + t);
                        let p = lo + d * DVec3::new(uniform(j, "x"), uniform(j, "y"), uniform(j, "z"));
                        part.holds(p).then_some(p)
                    })
                    .max_by(|a, b| {
                        let f = |p: &DVec3| {
                            seeds.iter().map(|s| s.distance_squared(*p)).fold(f64::INFINITY, f64::min)
                                / wide(*p).powi_(2)
                        };
                        f(a).total_cmp(&f(b))
                    });
                seeds.extend(best);
                i += 1;
            }
            let pieces = if seeds.len() < 2 { vec![Some(part.clone())] } else { part.shatter(&seeds) };
            if uneven > 0.0 {
                let mut all: Vec<(Solid, bool)> = vec![];
                for (i, p) in pieces.into_iter().flatten().enumerate() {
                    all.extend(recut(p, size, uneven, id((1 << 23) + i as u64 * 64)));
                }
                let (solids, chips): (Vec<Solid>, Vec<bool>) = all.into_iter().unzip();
                let one: Vec<Piece> = solids.into_iter().map(|solid| Piece { part: k, solid }).collect();
                let mut glue = meeting(&one, true);
                for s in &mut glue {
                    if chips[s.a as usize] || chips[s.b as usize] {
                        s.times = 0.5;
                    }
                }
                return (one.into_iter().map(|p| p.solid).collect(), glue);
            }
            if seeds.len() < 2 {
                return (vec![part.clone()], vec![]);
            }
            let glue = seams(&pieces);
            // Close the gaps left by pieces too thin to exist.
            let mut new = vec![u32::MAX; pieces.len()];
            let mut kept = vec![];
            for (i, p) in pieces.into_iter().enumerate() {
                if let Some(p) = p {
                    new[i] = kept.len() as u32;
                    kept.push(p);
                }
            }
            (kept, glue.into_iter().map(|s| Seam { a: new[s.a as usize], b: new[s.b as usize], ..s }).collect())
        })
        .collect();
    let (mut pieces, mut glue) = (vec![], vec![]);
    for (part, (solids, inner)) in cut.into_iter().enumerate() {
        let base = pieces.len() as u32;
        glue.extend(inner.into_iter().map(|s| Seam { a: s.a + base, b: s.b + base, ..s }));
        pieces.extend(solids.into_iter().map(|solid| Piece { part, solid }));
    }
    glue.extend(joints(&pieces));
    // Slivers of contact carry nothing and only confuse the stress. What counts as one goes by the width of the pieces,
    // and for a part kept whole by its own.
    let own: Vec<f64> =
        (0..parts.len()).map(|k| if kept(k) { parts[k].mass().volume.cbrt_().min(size) } else { size }).collect();
    let part = |i: u32| pieces[i as usize].part;
    let (seams, dropped): (Vec<Seam>, Vec<Seam>) = glue.into_iter().partition(|s| {
        let wide = own[part(s.a)].min(own[part(s.b)]);
        s.area > 1e-3 * wide * wide
    });
    let dropped = dropped.into_iter().filter(|s| part(s.a) != part(s.b)).collect();
    Broken { pieces, seams, dropped }
}

/// Smooth noise, 0 to 1, one swell per unit.
fn swell(p: DVec3, seed: u64) -> f64 {
    let b = stoked_core::math::low3(p);
    let f = p - b;
    let f = f * f * (3.0 - 2.0 * f);
    (0..8u64)
        .map(|k| {
            let o = DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64);
            let c = (b + o).to_array().map(|x| x as i64 as u64 & 0xffff);
            let w = (DVec3::ONE - (o - f).abs()).element_product();
            w * stoked_core::rng::uniform(seed.rotate_left(48) ^ c[0] ^ c[1] << 16 ^ c[2] << 32, "swell")
        })
        .sum()
}

/// Cut a piece again a random number of times, each time the largest part left, so that a few stay big and many are
/// small; then knock corners off some. True marks a chip.
fn recut(piece: Solid, size: f64, uneven: f64, id: u64) -> Vec<(Solid, bool)> {
    use stoked_core::rng::uniform;
    let least = (0.12 * size).powi_(3);
    let mut n = 0u64;
    let mut dice = |k: &str| {
        n += 1;
        uniform(id ^ n << 52, k)
    };
    // Half widths along a piece's own axes: a plate is cut across, not split into thinner plates.
    let widths = |m: &Mass| {
        let [x, y, z] = (m.moment / m.volume).to_array();
        DVec3::new(y + z - x, z + x - y, x + y - z).max(DVec3::ZERO) * 1.5
    };
    let mut out = vec![(piece, false)];
    let mut chance = 0.6 * uneven;
    while out.len() < 7 && dice("again") < chance {
        chance = 0.45 + 0.3 * uneven;
        // Mostly the largest, sometimes the one cut off last.
        let k = if dice("which") < 0.65 {
            (0..out.len()).max_by(|a, b| out[*a].0.mass().volume.total_cmp(&out[*b].0.mass().volume)).unwrap()
        } else {
            out.len() - 1
        };
        let m = out[k].0.mass();
        let w = widths(&m);
        let n = m.q * ((DVec3::new(dice("x"), dice("y"), dice("z")) - 0.5) * w).normalize_or(DVec3::X);
        let reach = out[k].0.points().map(|p| n.dot(p - m.center)).fold(0.0, f64::max);
        let at = n.dot(m.center) + (dice("off") - 0.5) * reach;
        if let (Some(a), Some(b)) = (out[k].0.cut(n, at, Some(0)), out[k].0.cut(-n, -at, Some(0))) {
            if a.mass().volume > least && b.mass().volume > least {
                out[k].0 = a;
                out.push((b, false));
            }
        }
    }
    for k in 0..out.len() {
        if dice("chip") > 0.45 * uneven {
            continue;
        }
        let m = out[k].0.mass();
        let w = widths(&m);
        let corners: Vec<DVec3> = out[k].0.points().collect();
        let c = corners[(dice("corner") * corners.len() as f64) as usize % corners.len()];
        let n = m.q * ((m.q.conjugate() * (c - m.center)) * w).normalize_or(DVec3::X);
        let at = n.dot(c) - (0.12 + 0.2 * dice("deep")) * n.dot(c - m.center).max(0.0) * 2.0;
        if let (Some(a), Some(b)) = (out[k].0.cut(n, at, Some(0)), out[k].0.cut(-n, -at, Some(0))) {
            if b.mass().volume > least * 0.3 && b.mass().volume < 0.5 * a.mass().volume {
                out[k].0 = a;
                out.push((b, true));
            }
        }
    }
    out
}

/// Faces of different parts that lie against each other.
pub fn joints(pieces: &[Piece]) -> Vec<Seam> {
    // Parts modeled into each other are one structure too.
    let mut out: Vec<Seam> = overlaps(&pieces.iter().map(|p| &p.solid).collect::<Vec<_>>())
        .into_iter()
        .filter(|(s, _)| pieces[s.a as usize].part != pieces[s.b as usize].part)
        .map(|x| x.0)
        .collect();
    out.extend(meeting(pieces, false));
    out
}

/// Every pair that shares space, as a seam where they do, and how deep.
pub fn overlaps(solids: &[&Solid]) -> Vec<(Seam, f64)> {
    const LEAST: f64 = 2e-3;
    let mut all: Vec<(DVec3, DVec3, u32)> = solids
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let [lo, hi] = s.bounds();
            (lo, hi, i as u32)
        })
        .collect();
    all.sort_by(|a, b| a.0.x.total_cmp(&b.0.x).then(a.2.cmp(&b.2)));
    all.par_iter()
        .enumerate()
        .flat_map_iter(|(k, a)| {
            let near = all[k + 1..]
                .iter()
                .take_while(move |b| b.0.x < a.1.x - LEAST)
                .filter(move |b| (a.1.min(b.1) - a.0.max(b.0)).min_element() > LEAST);
            near.filter_map(move |b| {
                let (i, j) = (a.2.min(b.2), a.2.max(b.2));
                let (p, q) = (solids[i as usize], solids[j as usize]);
                let least = |p: &Solid, q: &Solid| {
                    let mut best = (f64::INFINITY, DVec3::Z);
                    for s in &p.sides {
                        let d = s.normal.dot(s.points[0])
                            - q.points().map(|x| s.normal.dot(x)).fold(f64::INFINITY, f64::min);
                        if d < best.0 {
                            best = (d, s.normal);
                            if d <= LEAST {
                                break;
                            }
                        }
                    }
                    best
                };
                let x = least(p, q);
                if x.0 <= LEAST {
                    return None;
                }
                let y = least(q, p);
                if y.0 <= LEAST {
                    return None;
                }
                let (depth, normal) = if x.0 <= y.0 { x } else { (y.0, -y.1) };
                let mut shared = p.clone();
                for s in &q.sides {
                    shared = shared.cut(s.normal, s.normal.dot(s.points[0]), None)?;
                }
                let m = shared.mass();
                (m.volume > 1e-9).then_some((
                    Seam { a: i, b: j, center: m.center, normal, area: m.volume / depth, times: 1.0, steel: 0.0 },
                    depth,
                ))
            })
            .collect::<Vec<_>>()
        })
        .collect()
}

/// Seams where faces of different parts lie against each other; with `inside`, where the cuts within one part do.
fn meeting(pieces: &[Piece], inside: bool) -> Vec<Seam> {
    struct Outer<'a> {
        piece: u32,
        part: usize,
        side: &'a Side,
        lo: DVec3,
        hi: DVec3,
    }
    let mut all: Vec<Outer> = pieces
        .iter()
        .enumerate()
        .flat_map(|(i, p)| {
            p.solid.sides.iter().filter(move |s| s.neighbor.is_some() == inside).map(move |side| {
                let (lo, hi) =
                    side.points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
                Outer { piece: i as u32, part: p.part, side, lo: lo - 1e-3, hi: hi + 1e-3 }
            })
        })
        .collect();
    all.sort_by(|a, b| a.lo.x.total_cmp(&b.lo.x).then(a.piece.cmp(&b.piece)));
    // Huge faces, like the ground, would make every sweep long; look from the small ones to those.
    let wide = |o: &Outer| o.hi.x - o.lo.x > 50.0;
    let huge: Vec<usize> = (0..all.len()).filter(|i| wide(&all[*i])).collect();
    (0..all.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let a = &all[i];
            let after = all[i + 1..].iter().take_while(move |b| b.lo.x <= a.hi.x).filter(|b| !wide(b));
            let near: Vec<&Outer> = if wide(a) { vec![] } else { after.chain(huge.iter().map(|k| &all[*k])).collect() };
            near.into_iter()
                .filter(move |b| if inside { b.piece != a.piece } else { b.part != a.part })
                .filter(move |b| {
                    a.lo.cmple(b.hi).all() && b.lo.cmple(a.hi).all() && a.side.normal.dot(b.side.normal) < -0.9999
                })
                .filter_map(move |b| {
                    let n = a.side.normal;
                    if n.dot(b.side.points[0] - a.side.points[0]).abs() > 2e-3 {
                        return None;
                    }
                    // Trim one face by the edges of the other.
                    let mut poly = a.side.points.clone();
                    for k in 0..b.side.points.len() {
                        let (p, q) = (b.side.points[k], b.side.points[(k + 1) % b.side.points.len()]);
                        let out = (q - p).cross(b.side.normal);
                        let mut next = vec![];
                        for m in 0..poly.len() {
                            let (x, y) = (poly[m], poly[(m + 1) % poly.len()]);
                            let (dx, dy) = (out.dot(x - p), out.dot(y - p));
                            if dx <= 0.0 {
                                next.push(x);
                            }
                            if (dx < 0.0) != (dy < 0.0) && dx != dy {
                                next.push(x + (y - x) * (dx / (dx - dy)));
                            }
                        }
                        poly = next;
                        if poly.len() < 3 {
                            return None;
                        }
                    }
                    let area = area2(&poly).length() / 2.0;
                    let (mut c, mut w) = (DVec3::ZERO, 0.0);
                    for k in 1..poly.len() - 1 {
                        let t = (poly[k] - poly[0]).cross(poly[k + 1] - poly[0]).length();
                        c += (poly[0] + poly[k] + poly[k + 1]) / 3.0 * t;
                        w += t;
                    }
                    (w > 1e-9).then(|| Seam {
                        a: a.piece,
                        b: b.piece,
                        center: c / w,
                        normal: n,
                        area,
                        times: 1.0,
                        steel: 0.0,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::rng::uniform;
    #[test]
    fn crossing_bars_are_one_structure() {
        let bar = |lo: [f64; 3], hi: [f64; 3], part| Piece { part, solid: Solid::block(lo.into(), hi.into()) };
        let all = [
            bar([-1.0, -0.1, 0.0], [1.0, 0.1, 0.2], 0),
            bar([-0.1, -1.0, 0.05], [0.1, 1.0, 0.25], 1),
            bar([3.0, 0.0, 0.0], [4.0, 1.0, 1.0], 2),
        ];
        let got = joints(&all);
        assert_eq!(got.len(), 1);
        assert!(
            (got[0].area - 0.04).abs() < 1e-9
                && got[0].center.distance(DVec3::new(0.0, 0.0, 0.125)) < 1e-9
                && got[0].normal.z > 0.99,
            "{:?}",
            got[0]
        );
    }
    #[test]
    fn parts_are_glued_where_they_touch() {
        let post = Solid::block(DVec3::new(-0.25, -0.25, 0.0), DVec3::new(0.25, 0.25, 3.0));
        let slab = Solid::block(DVec3::new(-3.0, -3.0, 3.0), DVec3::new(3.0, 3.0, 3.2));
        let ground = Solid::block(DVec3::new(-100.0, -100.0, -1.0), DVec3::new(100.0, 100.0, 0.0));
        let (pieces, glue) = break_up(&[post, slab], 0.7, 1, 0.0);
        let across: f64 =
            glue.iter().filter(|s| pieces[s.a as usize].part != pieces[s.b as usize].part).map(|s| s.area).sum();
        assert!((across - 0.25).abs() < 1e-3, "{across}");
        let mut all = pieces.clone();
        all.push(Piece { part: 9, solid: ground });
        let under: f64 = joints(&all)
            .iter()
            .filter(|s| all[s.a as usize].part == 9 || all[s.b as usize].part == 9)
            .map(|s| s.area)
            .sum();
        assert!((under - 0.25).abs() < 1e-6, "{under}");
    }
    /// With pieces 40 m wide a post's foot is a sliver, and the post falls; kept whole it stands, and the slab is still
    /// cut.
    #[test]
    fn a_part_kept_whole_keeps_its_joints() {
        let post = Solid::block(DVec3::new(-0.25, -0.25, 0.0), DVec3::new(0.25, 0.25, 3.0));
        let slab = Solid::block(DVec3::new(-3.0, -3.0, 3.0), DVec3::new(3.0, 3.0, 3.2));
        let wide = break_up(&[post.clone(), slab.clone()], 40.0, 1, 0.0);
        assert!(wide.1.is_empty());
        let told = break_most(&[post.clone(), slab.clone()], &[], 40.0, 1, 0.0);
        assert!(told.dropped.len() == 1 && (told.dropped[0].area - 0.25).abs() < 1e-3);
        let b = break_most(&[post, slab], &[true], 0.2, 1, 0.0);
        assert!(b.pieces.iter().filter(|p| p.part == 0).count() == 1 && b.pieces.len() > 100);
        let held: f64 =
            b.seams.iter().filter(|s| b.pieces[s.a as usize].part != b.pieces[s.b as usize].part).map(|s| s.area).sum();
        assert!((held - 0.25).abs() < 0.01, "{held}");
        // Whole parts alone: the size no longer matters.
        let all = break_most(
            &[Solid::block(DVec3::ZERO, DVec3::ONE), Solid::block(DVec3::Z, DVec3::new(1.0, 1.0, 2.0))],
            &[true, true],
            40.0,
            1,
            0.0,
        );
        assert!(all.pieces.len() == 2 && all.seams.len() == 1 && all.dropped.is_empty());
    }
    #[test]
    fn uneven_pieces_fill_the_part_hold_together_and_vary_in_size() {
        let wall = Solid::block(DVec3::new(100.0, -3.0, 40.0), DVec3::new(130.0, -2.7, 60.0));
        let spread = |uneven: f64| {
            let (pieces, glue) = break_up(std::slice::from_ref(&wall), 1.7, 1, uneven);
            let mut v: Vec<f64> = pieces.iter().map(|p| p.solid.mass().volume).collect();
            assert!((v.iter().sum::<f64>() - 180.0).abs() < 1e-6, "{}", v.iter().sum::<f64>());
            // Every fresh face is glued to what lies behind it.
            let fresh: f64 = pieces
                .iter()
                .flat_map(|p| &p.solid.sides)
                .filter(|s| s.neighbor.is_some())
                .map(|s| area2(&s.points).length() / 2.0)
                .sum();
            let held: f64 = 2.0 * glue.iter().map(|s| s.area).sum::<f64>();
            assert!((held / fresh - 1.0).abs() < 0.01, "{held} of {fresh}");
            v.sort_by(f64::total_cmp);
            let at = |x: f64| v[(x * (v.len() - 1) as f64) as usize];
            println!(
                "uneven {uneven}: {} pieces, {} joints, volume {:.4} {:.4} {:.4} {:.4} {:.4}",
                v.len(),
                glue.len(),
                at(0.0),
                at(0.1),
                at(0.5),
                at(0.9),
                at(1.0)
            );
            at(0.9) / at(0.1)
        };
        let (even, uneven) = (spread(0.0), spread(1.0));
        assert!(uneven > 4.0 * even, "{even} {uneven}");
    }
    #[test]
    fn pieces_fill_the_block_and_seams_match() {
        let (lo, hi) = (DVec3::new(10.0, -3.0, 2.0), DVec3::new(14.0, -2.0, 5.0));
        let seeds: Vec<DVec3> =
            (0..200).map(|i| lo + (hi - lo) * DVec3::new(uniform(i, "x"), uniform(i, "y"), uniform(i, "z"))).collect();
        let block = Solid::block(lo, hi);
        let whole = block.mass();
        assert!((whole.volume - 12.0).abs() < 1e-9 && whole.center.distance((lo + hi) / 2.0) < 1e-9);
        // Solid block: I = m (b^2 + c^2) / 12, in some order of axes.
        let mut m = whole.moment.to_array();
        m.sort_by(f64::total_cmp);
        for (got, want) in m.iter().zip([1.0 + 9.0, 1.0 + 16.0, 9.0 + 16.0]) {
            assert!((got - want).abs() < 1e-9, "{m:?}");
        }
        let pieces = block.shatter(&seeds);
        let parts: Vec<Mass> = pieces.iter().flatten().map(|p| p.mass()).collect();
        assert!((parts.iter().map(|m| m.volume).sum::<f64>() - 12.0).abs() < 1e-6);
        let seams = seams(&pieces);
        // Every seam must be found from its other side too, with the same area.
        for s in &seams {
            let back = pieces[s.b as usize].as_ref().unwrap().sides.iter().find(|t| t.neighbor == Some(s.a));
            if s.area > 1e-4 {
                assert!((area2(&back.unwrap().points).length() / 2.0 - s.area).abs() < 1e-6);
            }
        }
        assert!(seams.len() > 600, "{}", seams.len());
    }
}
