//! Shares amounts among the cells of a grid on all cores, to the last bit as one core would do it in order.
//! The points go into bins by height, each bin in the order of the points; then every layer is summed by one core
//! alone.
use rayon::prelude::*;
use stoked_core::{DVec3, math::low3};
use stoked_sim::gas::Grid;

/// Cells in the height of a layer.
const DEEP: usize = 4;
type Share = (DVec3, [f64; 4]);

/// The eight cells around a point get what is theirs, if they are among layers `from..to`; `cells` begins with layer
/// `from`.
fn share(g: &Grid, cells: &mut [[f32; 4]], [from, to]: [usize; 2], (c, x): &Share) {
    let b = low3(*c);
    // All eight are there, as for nearly every point: no question asked eight times.
    if b.min_element() >= 0.0
        && b.x + 1.0 < g.n[0] as f64
        && b.y + 1.0 < g.n[1] as f64
        && b.z >= from as f64
        && b.z + 1.0 < to as f64
    {
        let [wx, wy, wz] = [0, 1, 2].map(|a| [0.0, 1.0].map(|o| 1.0 - (c[a] - (b[a] + o)).abs()));
        let first = ((b.z as usize - from) * g.n[1] + b.y as usize) * g.n[0] + b.x as usize;
        for (z, wz) in wz.iter().enumerate() {
            for (y, wy) in wy.iter().enumerate() {
                let row: &mut [[f32; 4]] = &mut cells[first + (z * g.n[1] + y) * g.n[0]..][..2];
                for (cell, wx) in row.iter_mut().zip(&wx) {
                    let w = wx * wy * wz;
                    for (c, x) in cell.iter_mut().zip(x) {
                        *c += (x * w) as f32;
                    }
                }
            }
        }
        return;
    }
    for k in 0..8 {
        let at = b + DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64);
        if at.min_element() < 0.0 || (0..3).any(|a| at[a] >= g.n[a] as f64) || !(from..to).contains(&(at.z as usize)) {
            continue;
        }
        let w = (DVec3::ONE - (c - at).abs()).element_product();
        let cell = &mut cells[((at.z as usize - from) * g.n[1] + at.y as usize) * g.n[0] + at.x as usize];
        for (c, x) in cell.iter_mut().zip(x) {
            *c += (x * w) as f32;
        }
    }
}
/// One point.
pub fn one(g: &Grid, cells: &mut [[f32; 4]], p: DVec3, x: [f64; 4]) {
    share(g, cells, [0, g.n[2]], &((p - g.origin) / g.h - 0.5, x));
}
/// What a source gives off, spread over a ball as wide as the source itself, so that it is the same source on every
/// grid that can show it. The amount is always given in full: what would fall outside the grid, or into cells with no
/// `room` left in them, goes to the other cells of the ball.
pub fn ball(g: &Grid, cells: &mut [[f32; 4]], room: impl Fn(usize) -> f64, p: DVec3, wide: f64, x: [f64; 4]) {
    let c = (p - g.origin) / g.h - 0.5;
    // A center further out than this is none of this grid's business.
    if (0..3).any(|a| c[a] < -0.5 || c[a] > g.n[a] as f64 - 0.5) {
        return;
    }
    let r = (wide / g.h).max(1.0);
    let [lo, hi] = [c - r, c + r].map(|v| v.to_array());
    let from: [usize; 3] = std::array::from_fn(|a| lo[a].ceil().max(0.0) as usize);
    let to: [usize; 3] = std::array::from_fn(|a| (hi[a].floor() as usize).min(g.n[a] - 1));
    let mut found: Vec<(usize, f64, f64)> = vec![];
    for z in from[2]..=to[2] {
        for y in from[1]..=to[1] {
            for x in from[0]..=to[0] {
                let near = 1.0 - (DVec3::new(x as f64, y as f64, z as f64) - c).length_squared() / (r * r);
                if near > 0.0 {
                    let i = (z * g.n[1] + y) * g.n[0] + x;
                    found.push((i, near * near, near * near * room(i).max(0.0)));
                }
            }
        }
    }
    let [all, free] = [found.iter().map(|f| f.1).sum::<f64>(), found.iter().map(|f| f.2).sum()];
    // Shut in on all sides: it comes out where it is.
    let shut = free < 1e-3 * all;
    for (i, w, open) in found {
        let w = if shut { w / all } else { open / free };
        for (c, x) in cells[i].iter_mut().zip(&x) {
            *c += (x * w) as f32;
        }
    }
}
/// All points of things 0..`count`: `make` hands over those of one thing, in order.
pub fn pour(
    g: &Grid,
    cells: &mut [[f32; 4]],
    count: usize,
    make: impl Fn(usize, &mut dyn FnMut(DVec3, [f64; 4])) + Sync,
) {
    let some = count.div_ceil(64).max(1);
    let bins: Vec<Vec<Vec<Share>>> = (0..count.div_ceil(some))
        .into_par_iter()
        .map(|k| {
            let mut bins = vec![vec![]; g.n[2].div_ceil(DEEP)];
            for i in k * some..((k + 1) * some).min(count) {
                make(i, &mut |p, x| {
                    let c = (p - g.origin) / g.h - 0.5;
                    let b = low3(c);
                    if (0..3).any(|a| b[a] < -1.0 || b[a] >= g.n[a] as f64) {
                        return;
                    }
                    let [lo, hi] = [b.z, b.z + 1.0].map(|z| (z.max(0.0) as usize).min(g.n[2] - 1) / DEEP);
                    bins[lo].push((c, x));
                    if hi != lo {
                        bins[hi].push((c, x));
                    }
                });
            }
            bins
        })
        .collect();
    let wide = g.n[0] * g.n[1];
    cells.par_chunks_mut(wide * DEEP).enumerate().for_each(|(s, cells)| {
        let layers = [s * DEEP, s * DEEP + cells.len() / wide];
        for b in &bins {
            for x in &b[s] {
                share(g, cells, layers, x);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Nothing of a source is lost: not at an edge, not in a corner, not beside a wall, and whatever the size of the
    /// cells.
    #[test]
    fn a_ball_is_given_in_full() {
        for h in [0.2, 0.4, 0.8, 1.6] {
            for (p, wide) in
                [([4.0, 4.0, 4.0], 1.3), ([0.01, 4.0, 0.02], 2.0), ([7.99, 7.99, 0.0], 0.1), ([3.3, 2.2, 1.1], 0.0)]
            {
                for full in [false, true] {
                    let g = Grid { n: [(8.0 / h) as usize; 3], h, origin: DVec3::ZERO };
                    let mut cells = vec![[0f32; 4]; g.cells()];
                    ball(
                        &g,
                        &mut cells,
                        |i| if full && i % 3 > 0 { 0.0 } else { 1.0 },
                        DVec3::from(p),
                        wide,
                        [1.0, 2.0, 0.0, 4.0],
                    );
                    let sum = |k: usize| cells.iter().map(|c| c[k] as f64).sum::<f64>();
                    assert!(
                        (sum(0) - 1.0).abs() < 1e-5 && (sum(1) - 2.0).abs() < 1e-5 && (sum(3) - 4.0).abs() < 1e-5,
                        "{h} {p:?} {full}: {} {} {}",
                        sum(0),
                        sum(1),
                        sum(3)
                    );
                }
            }
        }
    }
    /// Against one core that takes point after point: equal bit for bit, also at the edges, outside, and where
    /// thousands of points share a cell.
    #[test]
    fn all_cores_give_what_one_gives() {
        for n in [[13, 9, 11], [5, 4, 3], [40, 30, 32]] {
            let g = Grid { n, h: 0.37, origin: DVec3::new(-1.0, 2.0, -0.5) };
            let size = DVec3::from(n.map(|x| x as f64 * g.h));
            let points = |i: usize| {
                (0..i % 7 * 40).map(move |k| {
                    let mut r = (i * 977 + k) as u64;
                    let mut next = || {
                        r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (r >> 40) as f64 / (1u64 << 24) as f64
                    };
                    let p = DVec3::new(next(), next(), next()) * if i.is_multiple_of(5) { 0.1 } else { 1.3 } - 0.15;
                    (g.origin + p * size, [next() - 0.5, next() * 1e3, next() * 1e-6, next()])
                })
            };
            let (mut one, mut all) = (vec![[0.25f32; 4]; g.cells()], vec![[0.25f32; 4]; g.cells()]);
            for i in 0..500 {
                for (p, x) in points(i) {
                    super::one(&g, &mut one, p, x);
                }
            }
            pour(&g, &mut all, 500, |i, put| {
                for (p, x) in points(i) {
                    put(p, x);
                }
            });
            let bits = |v: &[[f32; 4]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(bits(&one) == bits(&all) && one.iter().any(|c| c[1] > 1e3), "{n:?}");
            pour(&g, &mut all, 0, |_, _| ());
            assert!(bits(&one) == bits(&all));
        }
    }
}
