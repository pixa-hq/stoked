//! Taking camera motion out, and lining two clips up in the picture and in time.
use super::{Gray, Sim, clip::Clip, middle, seek};
use rayon::prelude::*;

const R: i32 = 7;

/// How the camera moved: `at[k]` takes a point of the first frame to where it is in frame k.
pub struct Path {
    pub at: Vec<Sim>,
    /// Share of the tracked background that agreed, per frame.
    pub agreed: Vec<f32>,
    pub points: usize,
}
impl Path {
    pub fn still(n: usize) -> Self {
        Self { at: vec![Sim::NONE; n], agreed: vec![1.0; n], points: 0 }
    }
}

struct Mark {
    x: f32,
    y: f32,
    patch: Vec<f32>,
    trust: f32,
}

fn marks(g: &Gray, still: Option<[f32; 4]>, doubt: &[(f32, f32)]) -> Vec<Mark> {
    let step = 14;
    let edge = R as usize + 2;
    let mut all = vec![];
    for y in (edge..g.h.saturating_sub(edge)).step_by(step) {
        for x in (edge..g.w.saturating_sub(edge)).step_by(step) {
            let (fx, fy) = (x as f32 / g.w as f32, y as f32 / g.h as f32);
            if still.is_some_and(|s| fx < s[0] || fy < s[1] || fx > s[0] + s[2] || fy > s[1] + s[3]) {
                continue;
            }
            if g.corner(x, y, R as usize) < 12.0 {
                continue;
            }
            let Some(patch) = g.patch(x as f32, y as f32, R, (1.0, 0.0)) else { continue };
            // What the shot is about is usually near the middle; what stands still is around it.
            let out = ((fx - 0.5).abs().max((fy - 0.5).abs()) * 2.0).powi(2);
            let near = doubt.iter().any(|d| (d.0 - x as f32).hypot(d.1 - y as f32) < step as f32 * 1.5);
            all.push(Mark {
                x: x as f32,
                y: y as f32,
                patch,
                trust: if still.is_some() { 1.0 } else { (0.15 + out) * if near { 0.05 } else { 1.0 } },
            });
        }
    }
    all
}

/// Follow the background. `still` (x, y, w, h as shares of the picture) names a part known to stand still.
pub fn follow(clip: &Clip, still: Option<[f32; 4]>) -> Option<Path> {
    let grays: Vec<Gray> = (0..clip.frames.len()).into_par_iter().map(|k| clip.gray(k)).collect();
    let mut set = marks(&grays[0], still, &[]);
    if set.len() < 4 {
        return None;
    }
    let points = set.len();
    let (mut base, mut now, mut speed) = (Sim::NONE, Sim::NONE, (0.0, 0.0));
    let mut path = Path { at: vec![Sim::NONE], agreed: vec![1.0], points };
    for g in &grays[1..] {
        let guess = Sim { tx: now.tx + speed.0, ty: now.ty + speed.1, ..now };
        let found: Vec<Option<(f32, f32, f32)>> = set
            .par_iter()
            .map(|m| {
                let (x, y) = guess.at(m.x, m.y);
                seek(g, &m.patch, R, x, y, 5, 0.002, None).filter(|f| f.2 > 0.7)
            })
            .collect();
        let points: Vec<_> =
            set.iter().zip(&found).filter_map(|(m, f)| f.map(|f| (m.x, m.y, f.0, f.1, m.trust))).collect();
        let total: f32 = set.iter().map(|m| m.trust).sum();
        let mut share = 0.0;
        if let Some((s, off)) = (points.len() >= 4).then(|| Sim::fit(&points, Some(guess), 0.8)).flatten()
            && (0.9..1.1).contains(&(s.zoom() / now.zoom()))
        {
            speed = (0.6 * (s.tx - now.tx) + 0.4 * speed.0, 0.6 * (s.ty - now.ty) + 0.4 * speed.1);
            now = s;
            let mut off = off.into_iter();
            for (m, f) in set.iter_mut().zip(&found) {
                let good = f.is_some() && off.next().unwrap() < 1.2;
                if good {
                    share += m.trust;
                }
                // Something that has gone its own way is not background, even if it later agrees.
                m.trust *= if good {
                    1.0
                } else if f.is_some() {
                    0.75
                } else {
                    0.97
                };
            }
        } else {
            speed = (0.0, 0.0);
        }
        path.agreed.push(share / total.max(1e-6));
        path.at.push(now.after(&base));
        // Start again from this frame when most of the old background has left the picture.
        let seen = set
            .iter()
            .filter(|m| {
                let (x, y) = now.at(m.x, m.y);
                x > 8.0 && y > 8.0 && x < g.w as f32 - 8.0 && y < g.h as f32 - 8.0
            })
            .count();
        if seen * 2 < set.len() && still.is_none() {
            let doubt: Vec<_> = set.iter().filter(|m| m.trust < 0.05).map(|m| now.at(m.x, m.y)).collect();
            let new = marks(g, None, &doubt);
            if new.len() >= 4 {
                base = now.after(&base);
                now = Sim::NONE;
                set = new;
            }
        }
    }
    // A hand shakes, but a jitter of a tenth of a pixel is only measuring error.
    let steady = path
        .at
        .iter()
        .all(|s| s.tx.abs() < 0.6 && s.ty.abs() < 0.6 && (s.zoom() - 1.0).abs() < 0.004 && s.degrees().abs() < 0.15);
    if steady {
        path.at.fill(Sim::NONE);
    }
    Some(path)
}

/// Every frame seen through `map(k)`, which takes a point of the result to a point of frame k. Also which pixels were
/// in the picture.
pub fn redraw(clip: &Clip, map: impl Fn(usize) -> Sim + Sync) -> (Clip, Vec<Vec<bool>>) {
    let (w, h) = (clip.w, clip.h);
    let made: Vec<_> = clip
        .frames
        .par_iter()
        .enumerate()
        .map(|(k, f)| {
            let s = map(k);
            if s == Sim::NONE {
                return (f.clone(), vec![true; w * h]);
            }
            let (mut out, mut seen) = (vec![0u8; w * h * 3], vec![false; w * h]);
            for y in 0..h {
                for x in 0..w {
                    let (u, v) = s.at(x as f32, y as f32);
                    let i = y * w + x;
                    seen[i] = u >= 0.0 && v >= 0.0 && u <= w as f32 - 1.0 && v <= h as f32 - 1.0;
                    let (u, v) = (u.clamp(0.0, w as f32 - 1.001), v.clamp(0.0, h as f32 - 1.001));
                    let (a, b) = (u as usize, v as usize);
                    let (fx, fy, j) = (u - a as f32, v - b as f32, (b * w + a) * 3);
                    for c in 0..3 {
                        let p = |o: usize| f[j + o + c] as f32;
                        out[i * 3 + c] = ((p(0) * (1.0 - fx) + p(3) * fx) * (1.0 - fy)
                            + (p(w * 3) * (1.0 - fx) + p(w * 3 + 3) * fx) * fy
                            + 0.5) as u8;
                    }
                }
            }
            (out, seen)
        })
        .collect();
    let (frames, seen) = made.into_iter().unzip();
    (Clip { w, h, fps: clip.fps, frames }, seen)
}

/// Edges by direction, evened out over neighbourhoods, so a render and a film of the same place look alike.
struct Edges {
    w: usize,
    h: usize,
    v: Vec<[f32; 4]>,
}
impl Edges {
    fn new(g: &Gray, step: usize) -> Self {
        let (w, h) = (g.w / step, g.h / step);
        let mut v = vec![[0f32; 4]; w * h];
        for y in 1..h * step - 1 {
            for x in 1..w * step - 1 {
                let k = y * g.w + x;
                let (gx, gy) = (g.v[k + 1] - g.v[k - 1], g.v[k + g.w] - g.v[k - g.w]);
                let size = gx.hypot(gy);
                if size < 6.0 {
                    continue;
                }
                let turn = gy.atan2(gx).rem_euclid(std::f32::consts::PI) / std::f32::consts::PI * 4.0;
                v[y / step * w + x / step][(turn + 0.5) as usize % 4] += size.min(60.0);
            }
        }
        for c in &mut v {
            let s = c.iter().sum::<f32>();
            for x in c {
                *x /= s + 40.0;
            }
        }
        Self { w, h, v }
    }
}
/// How to shift and zoom `film` to lay it over `render`: takes render points to film points. Also how alike they are
/// before and after.
pub fn frame(render: &Gray, film: &Gray) -> (Sim, f32, f32) {
    let step = 4;
    let (a, b) = (Edges::new(render, step), Edges::new(film, step));
    let score = |z: f32, dx: f32, dy: f32| {
        let (cx, cy) = (a.w as f32 / 2.0, a.h as f32 / 2.0);
        let (mut dot, mut p, mut q) = (0.0f32, 1e-6f32, 1e-6f32);
        for y in 0..a.h {
            for x in 0..a.w {
                let (u, v) = ((x as f32 - cx) * z + cx + dx, (y as f32 - cy) * z + cy + dy);
                if u < 0.0 || v < 0.0 {
                    continue;
                }
                let (i, j) = ((u + 0.5) as usize, (v + 0.5) as usize);
                if i >= b.w || j >= b.h {
                    continue;
                }
                let (s, t) = (&a.v[y * a.w + x], &b.v[j * b.w + i]);
                for c in 0..4 {
                    dot += s[c] * t[c];
                    p += s[c] * s[c];
                    q += t[c] * t[c];
                }
            }
        }
        dot / (p * q).sqrt()
    };
    let before = score(1.0, 0.0, 0.0);
    let reach = (a.w.max(a.h) as f32 * 0.12) as i32;
    let mut all = vec![];
    for z in -4..=4 {
        for dy in (-reach..=reach).step_by(2) {
            for dx in (-reach..=reach).step_by(2) {
                all.push((1.0 + z as f32 * 0.03, dx as f32, dy as f32));
            }
        }
    }
    // A small preference for leaving things as they are.
    let judge = |t: (f32, f32, f32)| {
        (score(t.0, t.1, t.2) - 0.02 * ((t.1.hypot(t.2) / reach as f32) + (t.0 - 1.0).abs() * 6.0), t)
    };
    let mut best = all.into_par_iter().map(judge).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    for size in [1.0f32, 0.5] {
        let near: Vec<_> = (0..125)
            .map(|i| {
                (
                    best.1.0 + (i / 25 - 2) as f32 * 0.01 * size,
                    best.1.1 + (i / 5 % 5 - 2) as f32 * 0.6 * size,
                    best.1.2 + (i % 5 - 2) as f32 * 0.6 * size,
                )
            })
            .collect();
        best = near.into_par_iter().map(judge).chain([best]).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    }
    let (z, dx, dy) = best.1;
    let (cx, cy, k) = (render.w as f32 / 2.0, render.h as f32 / 2.0, step as f32);
    (Sim { a: z, b: 0.0, tx: cx - z * cx + dx * k, ty: cy - z * cy + dy * k }, before, score(z, dx, dy))
}

/// Cells along each side of the grid that `stir` and `cells` lay over the picture.
pub const GRID: usize = 20;
/// How much each cell of a grid is changing at each moment.
pub fn stir(clip: &Clip) -> Vec<Vec<f32>> {
    let gap = (clip.fps * 0.25).round().max(1.0) as usize;
    let n = clip.frames.len();
    (0..n)
        .into_par_iter()
        .map(|k| {
            let (a, b) = if k >= gap { (k, k - gap) } else { ((k + gap).min(n - 1), k) };
            let change = super::study::change(clip, a, b);
            cells(&change, clip.w, clip.h)
        })
        .collect()
}
/// The mean of a picture in each cell.
pub fn cells(v: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; GRID * GRID];
    let mut n = vec![0f32; GRID * GRID];
    for y in 0..h {
        for x in 0..w {
            let c = y * GRID / h * GRID + x * GRID / w;
            out[c] += v[y * w + x];
            n[c] += 1.0;
        }
    }
    out.iter().zip(n).map(|(a, n)| a / n.max(1.0)).collect()
}
/// Which start in the film fits best: (frame, likeness), and the likeness at every start tried. `film` and `render`
/// come from `stir`.
pub fn when(render: &[Vec<f32>], film: &[Vec<f32>]) -> Vec<(i32, f32)> {
    let tame = |all: &[Vec<f32>]| -> Vec<Vec<f32>> {
        let top = middle(all.iter().flatten().copied().collect(), 0.98).max(1.0);
        let low: Vec<f32> = (0..GRID * GRID).map(|c| middle(all.iter().map(|f| f[c]).collect(), 0.1)).collect();
        all.iter()
            .map(|f| f.iter().zip(&low).map(|(x, l)| ((x - l).max(0.0) / top).min(1.0).sqrt()).collect())
            .collect()
    };
    let (r, f) = (tame(render), tame(film));
    let (n, m) = (r.len() as i32, f.len() as i32);
    let least = (n * 3 / 5).min(m * 3 / 5).max(1);
    (least - n..=m - least)
        .into_par_iter()
        .map(|s| {
            let (mut dot, mut p, mut q) = (0f64, 1e-9f64, 1e-9f64);
            for k in 0..n {
                let j = k + s;
                for c in 0..GRID * GRID {
                    let a = r[k as usize][c] as f64;
                    p += a * a;
                    if j >= 0 && j < m {
                        let b = f[j as usize][c] as f64;
                        dot += a * b;
                        q += b * b;
                    }
                }
            }
            (s, (dot / (p * q).sqrt()) as f32)
        })
        .collect()
}
