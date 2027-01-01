//! Shapes for soft things: filling a closed surface with tetrahedra, finding the middle line of a rope, and
//! carrying the original, finer surface along with either.
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use stoked_core::{DMat3, DQuat, DVec3, scene::Bvh};

/// How one point of the original surface follows the simulated points.
#[derive(Clone, Copy, Debug)]
pub enum Tie {
    /// It is one of them.
    Same(u32),
    /// Weights of the corners of a tetrahedron.
    Inside([u32; 4], [f64; 4]),
    /// Beside a rope: segment, how far along, and the offset across it at rest, with the rest direction.
    Beside([u32; 2], f64, DVec3, DVec3),
}

impl Tie {
    pub fn place(&self, x: &[DVec3]) -> DVec3 {
        match self {
            Tie::Same(i) => x[*i as usize],
            Tie::Inside(v, w) => (0..4).map(|k| x[v[k] as usize] * w[k]).sum(),
            Tie::Beside([a, b], t, off, along) => {
                let (a, b) = (x[*a as usize], x[*b as usize]);
                a + (b - a) * *t + DQuat::from_rotation_arc(*along, (b - a).normalize_or(*along)) * *off
            }
        }
    }
}

pub fn volume(p: &[DVec3], t: [u32; 4]) -> f64 {
    let [a, b, c, d] = t.map(|i| p[i as usize]);
    (b - a).dot((c - a).cross(d - a)) / 6.0
}

/// A closed surface filled with tetrahedra.
pub struct Filled {
    pub points: Vec<DVec3>,
    pub tets: Vec<[u32; 4]>,
    pub faces: Vec<[u32; 3]>,
    pub ties: Vec<Tie>,
}

/// Fill a closed surface with tetrahedra about `size` wide, their outside pulled onto the surface.
pub fn fill(points: &[DVec3], triangles: &[[u32; 3]], size: f64) -> Result<Filled, String> {
    let bvh = Bvh::build(points, triangles);
    let (lo, hi) = points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    // A whole number of cells along each side where that is close enough, so that a box is filled exactly.
    let n = ((hi - lo) / size).round().max(DVec3::ONE).as_uvec3().to_array().map(|x| x as usize);
    let h = (hi - lo) / DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
    let count: usize = n.iter().product();
    if count > 20_000_000 {
        return Err(format!("size {size} makes {count} cells; use a larger one"));
    }
    let node = |i: usize, j: usize, k: usize| ((k * (n[1] + 1) + j) * (n[0] + 1) + i) as u32;
    let place = |v: u32| {
        let v = v as usize;
        let (a, b) = (n[0] + 1, n[1] + 1);
        lo + h * DVec3::new((v % a) as f64, (v / a % b) as f64, (v / a / b) as f64)
    };
    // Each cell splits into six around its long diagonal; neighbors match.
    const PATHS: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]];
    let mut tets: Vec<[u32; 4]> = (0..count)
        .into_par_iter()
        .flat_map_iter(|c| {
            let at = [c % n[0], c / n[0] % n[1], c / n[0] / n[1]];
            PATHS
                .into_iter()
                .enumerate()
                .filter_map(|(k, path)| {
                    let (mut p, mut t) = (at, [node(at[0], at[1], at[2]); 4]);
                    for (s, a) in path.into_iter().enumerate() {
                        p[a] += 1;
                        t[s + 1] = node(p[0], p[1], p[2]);
                    }
                    if k >= 3 {
                        t.swap(2, 3);
                    }
                    bvh.holds(t.iter().map(|v| place(*v)).sum::<DVec3>() / 4.0).then_some(t)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    if tets.is_empty() {
        return Err("nothing inside: the surface must be closed, and larger than `size`".into());
    }
    let mut names: Vec<u32> = tets.iter().flatten().copied().collect();
    names.sort_unstable();
    names.dedup();
    let mut p: Vec<DVec3> = names.iter().map(|v| place(*v)).collect();
    for t in &mut tets {
        for v in t {
            *v = names.binary_search(v).unwrap() as u32;
        }
    }
    let least = 0.12 * h.element_product() / 6.0;
    let mut around = vec![vec![]; p.len()];
    for (i, t) in tets.iter().enumerate() {
        for v in t {
            around[*v as usize].push(i as u32);
        }
    }
    let faces = outside(&tets);
    let mut rim: Vec<u32> = faces.iter().flatten().copied().collect();
    rim.sort_unstable();
    rim.dedup();
    let mut on_rim = vec![false; p.len()];
    for v in &rim {
        on_rim[*v as usize] = true;
    }
    for _ in 0..4 {
        let go = |v: usize, to: DVec3, p: &mut Vec<DVec3>| {
            let was = p[v];
            for t in [1.0, 0.5, 0.25, 0.1] {
                p[v] = was.lerp(to, t);
                if around[v].iter().all(|t| volume(p, tets[*t as usize]) > least) {
                    return;
                }
            }
            p[v] = was;
        };
        for v in &rim {
            let v = *v as usize;
            if let Some(c) = bvh.closest(p[v], 3.0 * h.max_element()) {
                go(v, c.point, &mut p);
            }
        }
        for v in 0..p.len() {
            if !on_rim[v] {
                let (mut sum, mut k) = (DVec3::ZERO, 0.0);
                for t in &around[v] {
                    for w in tets[*t as usize] {
                        if w as usize != v {
                            sum += p[w as usize];
                            k += 1.0;
                        }
                    }
                }
                go(v, p[v].lerp(sum / k, 0.3), &mut p);
            }
        }
    }
    let centers: Vec<DVec3> = tets.iter().map(|t| t.iter().map(|v| p[*v as usize]).sum::<DVec3>() / 4.0).collect();
    let cell = 2.0 * h.max_element();
    let key = |x: DVec3| ((x - lo) / cell).floor().as_ivec3().to_array();
    let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    for (i, c) in centers.iter().enumerate() {
        grid.entry(key(*c)).or_default().push(i as u32);
    }
    let ties = points
        .par_iter()
        .map(|x| {
            let weigh = |t: u32| {
                let [a, b, c, d] = tets[t as usize].map(|v| p[v as usize]);
                let w = DMat3::from_cols(b - a, c - a, d - a).inverse() * (*x - a);
                [1.0 - w.element_sum(), w.x, w.y, w.z]
            };
            let k = key(*x);
            for r in 1..6 {
                // The tetrahedron it is in, or least outside of.
                let best = (0..(2 * r + 1i32).pow(3))
                    .filter_map(|i| {
                        let s = 2 * r + 1;
                        grid.get(&[k[0] + i % s - r, k[1] + i / s % s - r, k[2] + i / s / s - r])
                    })
                    .flatten()
                    .map(|t| {
                        let w = weigh(*t);
                        (w.iter().copied().fold(f64::INFINITY, f64::min), *t, w)
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
                if let Some((_, t, w)) = best {
                    return Tie::Inside(tets[t as usize], w);
                }
            }
            Tie::Inside(tets[0], weigh(0))
        })
        .collect();
    Ok(Filled { points: p, tets, faces, ties })
}

/// Triangles that belong to one tetrahedron only, facing out.
fn outside(tets: &[[u32; 4]]) -> Vec<[u32; 3]> {
    let mut seen: BTreeMap<[u32; 3], (u32, [u32; 3])> = BTreeMap::new();
    for [a, b, c, d] in tets {
        for f in [[*a, *c, *b], [*a, *b, *d], [*b, *c, *d], [*a, *d, *c]] {
            let mut k = f;
            k.sort_unstable();
            seen.entry(k).or_insert((0, f)).0 += 1;
        }
    }
    seen.into_values().filter(|x| x.0 == 1).map(|x| x.1).collect()
}

/// Middle line of a long thin mesh, in steps of about `size`; its radius; and how its surface follows.
pub fn middle(points: &[DVec3], triangles: &[[u32; 3]], size: f64) -> Result<(Vec<DVec3>, f64, Vec<Tie>), String> {
    let mut next: Vec<Vec<(u32, f64)>> = vec![vec![]; points.len()];
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let l = points[a as usize].distance(points[b as usize]);
            next[a as usize].push((b, l));
            next[b as usize].push((a, l));
        }
    }
    let walk = |start: usize| -> Vec<f64> {
        let mut d = vec![f64::INFINITY; points.len()];
        let mut open = std::collections::BTreeSet::from([(0u64, start as u32)]);
        d[start] = 0.0;
        while let Some((_, v)) = open.pop_first() {
            for (w, l) in &next[v as usize] {
                let x = d[v as usize] + l;
                if x < d[*w as usize] {
                    d[*w as usize] = x;
                    open.insert((x.to_bits(), *w));
                }
            }
        }
        d
    };
    let furthest = |d: &[f64]| d.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0;
    let end = furthest(&walk(0));
    let d = walk(end);
    let whole = d[furthest(&d)];
    if !whole.is_finite() {
        return Err("a rope must be one connected mesh".into());
    }
    let n = (whole / size).round().max(1.0) as usize;
    let mut sums = vec![(DVec3::ZERO, 0.0); n + 1];
    for (p, d) in points.iter().zip(&d) {
        let s = &mut sums[(d / whole * n as f64).round() as usize];
        s.0 += *p;
        s.1 += 1.0;
    }
    let line: Vec<DVec3> = sums.iter().filter(|s| s.1 > 0.0).map(|s| s.0 / s.1).collect();
    if line.len() < 2 {
        return Err("too short for its `size`".into());
    }
    let nearest = |x: DVec3| {
        (0..line.len() - 1)
            .map(|i| {
                let (a, b) = (line[i], line[i + 1]);
                let t = ((x - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                (x.distance(a.lerp(b, t)), i, t)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    };
    let all: Vec<_> = points.par_iter().map(|x| nearest(*x)).collect();
    let radius = all.iter().map(|a| a.0).sum::<f64>() / all.len() as f64;
    let ties = points
        .iter()
        .zip(&all)
        .map(|(x, (_, i, t))| {
            let (a, b) = (line[*i], line[i + 1]);
            Tie::Beside([*i as u32, *i as u32 + 1], *t, *x - a.lerp(b, *t), (b - a).normalize())
        })
        .collect();
    Ok((line, radius, ties))
}

/// A surface with every triangle split in four until its sides are at most `size` long on average, with its colors.
#[allow(clippy::type_complexity)]
pub fn finer(
    points: &[DVec3],
    triangles: &[[u32; 3]],
    colors: &mut Vec<[f32; 3]>,
    size: f64,
) -> Result<(Vec<DVec3>, Vec<[u32; 3]>), String> {
    let (mut p, mut t) = (points.to_vec(), triangles.to_vec());
    loop {
        let mean = t
            .iter()
            .map(|t| (0..3).map(|k| p[t[k] as usize].distance(p[t[(k + 1) % 3] as usize])).sum::<f64>())
            .sum::<f64>()
            / (3 * t.len()) as f64;
        if mean <= size {
            return Ok((p, t));
        }
        if t.len() > 5_000_000 {
            return Err(format!("size {size} makes more than 20 million triangles"));
        }
        let mut halves: HashMap<[u32; 2], u32> = HashMap::new();
        let mut out = Vec::with_capacity(t.len() * 4);
        for f in &t {
            let m = [0, 1, 2].map(|k| {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                *halves.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                    p.push((p[a as usize] + p[b as usize]) / 2.0);
                    if !colors.is_empty() {
                        let (x, y) = (colors[a as usize], colors[b as usize]);
                        colors.push([0, 1, 2].map(|c| (x[c] + y[c]) / 2.0));
                    }
                    p.len() as u32 - 1
                })
            });
            out.extend([[f[0], m[0], m[2]], [f[1], m[1], m[0]], [f[2], m[2], m[1]], m]);
        }
        t = out;
    }
}

/// Triangles in an order that keeps neighbors together, for boxes around runs of eight.
pub fn cluster(centers: &[DVec3], all: std::ops::Range<u32>) -> Vec<u32> {
    fn split(c: &[DVec3], v: &mut [u32]) {
        if v.len() <= 1 {
            return;
        }
        let (lo, hi) = v
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), i| (a.min(c[*i as usize]), b.max(c[*i as usize])));
        let d = (hi - lo).to_array();
        let axis = (0..3).max_by(|a, b| d[*a].total_cmp(&d[*b]).then(b.cmp(a))).unwrap();
        v.sort_unstable_by(|a, b| c[*a as usize][axis].total_cmp(&c[*b as usize][axis]).then(a.cmp(b)));
        // Cut where a run of eight, sixty-four and so on ends.
        let mut run = 1;
        while run * 8 < v.len() {
            run *= 8;
        }
        let at = (v.len().div_ceil(run) / 2).max(1) * run;
        let (a, b) = v.split_at_mut(if at >= v.len() { v.len() / 2 } else { at });
        if v_len(a) + v_len(b) > 32768 {
            rayon::join(|| split(c, a), || split(c, b));
        } else {
            split(c, a);
            split(c, b);
        }
    }
    fn v_len(v: &[u32]) -> usize {
        v.len()
    }
    let mut v: Vec<u32> = all.collect();
    split(centers, &mut v);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Two boxes in one mesh, one on the other: both are filled, and nothing beside them.
    #[test]
    fn boxes_that_touch_are_both_filled() {
        let points: Vec<DVec3> = [0.0, 1.0]
            .iter()
            .flat_map(|z| (0..8).map(move |k| DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64 + z)))
            .collect();
        let sides = [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ];
        let triangles: Vec<[u32; 3]> =
            [0, 8].iter().flat_map(|from| sides.map(|t: [u32; 3]| t.map(|k| k + from))).collect();
        let f = fill(&points, &triangles, 0.25).unwrap();
        let all: f64 = f.tets.iter().map(|t| volume(&f.points, *t)).sum();
        assert!((all - 2.0).abs() < 1e-9, "{all}");
    }
}
