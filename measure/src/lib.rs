//! How a rendered clip differs from real footage, in numbers an agent can act on.
//!
//! `clip` reads video, `camera` takes out camera motion and lines the pictures up, `study` measures
//! one clip by itself, and `report` compares two studies, with the footage against itself as the noise level.
//! `outline` follows the ends of a cloud and says where they cannot be told.
//! `rim` measures how softly a cloud ends in one picture.
//! `alone` tells what there is to see in footage before anything has been made.
pub mod alone;
pub mod camera;
pub mod clip;
pub mod outline;
pub mod report;
pub mod rim;
pub mod study;

/// Turn, zoom and shift: x' = a x - b y + tx, y' = b x + a y + ty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sim {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}
impl Sim {
    /// Nothing moves.
    pub const NONE: Sim = Sim { a: 1.0, b: 0.0, tx: 0.0, ty: 0.0 };
    /// Only a shift.
    pub fn shift(tx: f32, ty: f32) -> Self {
        Self { tx, ty, ..Self::NONE }
    }
    /// Where this point goes.
    pub fn at(&self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x - self.b * y + self.tx, self.b * x + self.a * y + self.ty)
    }
    /// This one after `first`.
    pub fn after(&self, first: &Sim) -> Sim {
        let (tx, ty) = self.at(first.tx, first.ty);
        Sim { a: self.a * first.a - self.b * first.b, b: self.b * first.a + self.a * first.b, tx, ty }
    }
    /// The way back.
    pub fn back(&self) -> Sim {
        let d = self.a * self.a + self.b * self.b;
        let r = Sim { a: self.a / d, b: -self.b / d, tx: 0.0, ty: 0.0 };
        let (x, y) = r.at(self.tx, self.ty);
        Sim { tx: -x, ty: -y, ..r }
    }
    /// The same motion on a picture `k` times as large.
    pub fn scaled(&self, k: f32) -> Sim {
        Sim { tx: self.tx * k, ty: self.ty * k, ..*self }
    }
    /// How much larger it makes things; 1 is none.
    pub fn zoom(&self) -> f32 {
        self.a.hypot(self.b)
    }
    /// How far it turns.
    pub fn degrees(&self) -> f32 {
        self.b.atan2(self.a).to_degrees()
    }

    /// Weighted best fit of `to` from `from`.
    fn least(p: &[(f32, f32, f32, f32, f32)]) -> Option<Sim> {
        let w: f32 = p.iter().map(|q| q.4).sum();
        if w < 1e-6 {
            return None;
        }
        let mean = |f: fn(&(f32, f32, f32, f32, f32)) -> f32| p.iter().map(|q| f(q) * q.4).sum::<f32>() / w;
        let (x, y, u, v) = (mean(|q| q.0), mean(|q| q.1), mean(|q| q.2), mean(|q| q.3));
        let (mut d, mut a, mut b) = (0.0, 0.0, 0.0);
        for q in p {
            let (px, py, qx, qy) = (q.0 - x, q.1 - y, q.2 - u, q.3 - v);
            d += q.4 * (px * px + py * py);
            a += q.4 * (px * qx + py * qy);
            b += q.4 * (px * qy - py * qx);
        }
        let (a, b) = if d / w < 100.0 { (1.0, 0.0) } else { (a / d, b / d) };
        Some(Sim { a, b, tx: u - a * x + b * y, ty: v - b * x - a * y })
    }
    /// Fit that ignores points going elsewhere: (x, y, x', y', weight) in, misfit per point out. `near` is a first
    /// guess.
    pub fn fit(points: &[(f32, f32, f32, f32, f32)], near: Option<Sim>, slack: f32) -> Option<(Sim, Vec<f32>)> {
        let off = |s: &Sim| {
            points
                .iter()
                .map(|q| {
                    let (x, y) = s.at(q.0, q.1);
                    (x - q.2).hypot(y - q.3)
                })
                .collect::<Vec<_>>()
        };
        let mut now = match near {
            Some(s) => s,
            None => {
                // Start from the shift most points agree on.
                let best = points
                    .iter()
                    .map(|q| {
                        let (dx, dy) = (q.2 - q.0, q.3 - q.1);
                        (
                            points
                                .iter()
                                .map(|r| if (r.2 - r.0 - dx).hypot(r.3 - r.1 - dy) < slack * 2.0 { r.4 } else { 0.0 })
                                .sum::<f32>(),
                            dx,
                            dy,
                        )
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0))?;
                Sim::shift(best.1, best.2)
            }
        };
        for k in 0..10 {
            let limit = slack * (4.0 - k as f32 * 0.5).max(1.0);
            let held: Vec<_> = points
                .iter()
                .zip(off(&now))
                .filter(|(_, e)| *e < limit)
                .map(|(q, e)| {
                    let r = 1.0 - (e / limit).powi(2);
                    (q.0, q.1, q.2, q.3, q.4 * r * r)
                })
                .collect();
            if held.len() < 3 {
                return None;
            }
            now = Sim::least(&held)?;
        }
        Some((now, off(&now)))
    }
}

/// One channel of a picture.
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}
impl Gray {
    /// The value between pixels; at the rim, that of the rim.
    pub fn at(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (x.clamp(0.0, self.w as f32 - 1.001), y.clamp(0.0, self.h as f32 - 1.001));
        let (i, j) = (x as usize, y as usize);
        let (fx, fy, k) = (x - i as f32, y - j as f32, j * self.w + i);
        (self.v[k] * (1.0 - fx) + self.v[k + 1] * fx) * (1.0 - fy)
            + (self.v[k + self.w] * (1.0 - fx) + self.v[k + self.w + 1] * fx) * fy
    }
    /// A square patch of side 2 r + 1 turned by `turn`, brightness and contrast taken out. None if featureless or off
    /// the picture.
    pub fn patch(&self, x: f32, y: f32, r: i32, turn: (f32, f32)) -> Option<Vec<f32>> {
        let e = r as f32 + 1.0;
        if x < e || y < e || x > self.w as f32 - e || y > self.h as f32 - e {
            return None;
        }
        let mut p = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
        for j in -r..=r {
            for i in -r..=r {
                let (i, j) = (i as f32, j as f32);
                p.push(self.at(x + turn.0 * i - turn.1 * j, y + turn.1 * i + turn.0 * j));
            }
        }
        level(p)
    }
    /// Texture that pins a patch down in both directions, as the weaker of the two.
    pub fn corner(&self, x: usize, y: usize, r: usize) -> f32 {
        self.grip(x, y, r).0
    }
    /// Texture across the weaker and the stronger direction, and the weaker direction itself.
    pub fn grip(&self, x: usize, y: usize, r: usize) -> (f32, f32, (f32, f32)) {
        let (mut a, mut b, mut c) = (0.0f32, 0.0f32, 0.0f32);
        for j in y - r..=y + r {
            for i in x - r..=x + r {
                let k = j * self.w + i;
                let (gx, gy) = (self.v[k + 1] - self.v[k - 1], self.v[k + self.w] - self.v[k - self.w]);
                a += gx * gx;
                b += gy * gy;
                c += gx * gy;
            }
        }
        let n = ((2 * r + 1) * (2 * r + 1)) as f32;
        let gap = (((a - b) / 2.0).powi(2) + c * c).sqrt();
        let turn = 0.5 * (2.0 * c).atan2(a - b) + std::f32::consts::FRAC_PI_2;
        (((a + b) / 2.0 - gap) / n, ((a + b) / 2.0 + gap) / n, (turn.cos(), turn.sin()))
    }
}
fn level(mut p: Vec<f32>) -> Option<Vec<f32>> {
    let mean = p.iter().sum::<f32>() / p.len() as f32;
    for x in &mut p {
        *x -= mean;
    }
    let size = p.iter().map(|x| x * x).sum::<f32>().sqrt();
    if size < 2.0 * (p.len() as f32).sqrt() {
        return None;
    }
    for x in &mut p {
        *x /= size;
    }
    Some(p)
}
/// Where near (x, y) `patch` fits best, to a fraction of a pixel, and how well (1 = the same).
/// `pull` favors staying near (x, y); `loose` is a direction the patch says nothing about, as along stripes, and must
/// not slide in.
pub fn seek(
    g: &Gray,
    patch: &[f32],
    r: i32,
    x: f32,
    y: f32,
    reach: i32,
    pull: f32,
    loose: Option<(f32, f32)>,
) -> Option<(f32, f32, f32)> {
    let (cx, cy) = (x.round(), y.round());
    let side = 2 * reach + 1;
    let score = |dx: i32, dy: i32| {
        let (px, py) = (cx as i32 + dx, cy as i32 + dy);
        if px < r || py < r || px + r >= g.w as i32 || py + r >= g.h as i32 {
            return -1.0f32;
        }
        // Eight running sums at a time, so the compiler can use wide registers.
        let wide = (2 * r + 1) as usize;
        let (mut d, mut u, mut q) = ([0f32; 8], [0f32; 8], [0f32; 8]);
        for (j, held) in patch.chunks_exact(wide).enumerate() {
            let row = &g.v[(py - r) as usize * g.w + j * g.w + (px - r) as usize..][..wide];
            let (a, b) = (row.chunks_exact(8), held.chunks_exact(8));
            for (x, p) in a.remainder().iter().zip(b.remainder()) {
                d[0] += x * p;
                u[0] += x;
                q[0] += x * x;
            }
            for (x, p) in a.zip(b) {
                for i in 0..8 {
                    d[i] += x[i] * p[i];
                    u[i] += x[i];
                    q[i] += x[i] * x[i];
                }
            }
        }
        let (dot, sum, sq) = (d.iter().sum::<f32>(), u.iter().sum::<f32>(), q.iter().sum::<f32>());
        let n = patch.len() as f32;
        dot / (sq - sum * sum / n).max(4.0 * n).sqrt()
    };
    let off = |i: i32| {
        let (dx, dy) = (cx + (i % side - reach) as f32 - x, cy + (i / side - reach) as f32 - y);
        (dx * dx + dy * dy) * pull + loose.map_or(0.0, |l| (dx * l.0 + dy * l.1).powi(2) * 0.2)
    };
    // Mostly it is where expected; look further only if one of the places next to that fits better.
    let mut all = vec![-1.0f32; (side * side) as usize];
    let mid = (reach * side + reach) as usize;
    for j in -1..=1 {
        for i in -1..=1 {
            all[((reach + j) * side + reach + i) as usize] = score(i, j);
        }
    }
    let judged = |i: usize| all[i] - off(i as i32);
    let settled = all[mid] > 0.8
        && (-1..=1)
            .flat_map(|j| (-1..=1).map(move |i| ((reach + j) * side + reach + i) as usize))
            .all(|i| judged(i) <= judged(mid));
    if !settled {
        for (i, a) in all.iter_mut().enumerate() {
            let (x, y) = (i as i32 % side - reach, i as i32 / side - reach);
            if x.abs() > 1 || y.abs() > 1 {
                *a = score(x, y);
            }
        }
    }
    let (best, s) = all
        .iter()
        .enumerate()
        .max_by(|a, b| (a.1 - off(a.0 as i32)).total_cmp(&(b.1 - off(b.0 as i32))))
        .map(|(i, s)| (i as i32, *s))?;
    if s < 0.0 {
        return None;
    }
    let (i, j) = (best % side, best / side);
    let bend = |a: f32, b: f32| {
        if a < -0.9 || b < -0.9 || a + b - 2.0 * s > -1e-6 {
            0.0
        } else {
            (0.5 * (a - b) / (a + b - 2.0 * s)).clamp(-0.5, 0.5)
        }
    };
    let fx = if i > 0 && i + 1 < side { bend(all[(best - 1) as usize], all[(best + 1) as usize]) } else { 0.0 };
    let fy = if j > 0 && j + 1 < side { bend(all[(best - side) as usize], all[(best + side) as usize]) } else { 0.0 };
    let (mut u, mut v) = (cx + (i - reach) as f32 + fx, cy + (j - reach) as f32 + fy);
    if let Some(l) = loose {
        let d = (u - x) * l.0 + (v - y) * l.1;
        u -= d * l.0;
        v -= d * l.1;
    }
    Some((u, v, s))
}
pub(crate) fn middle(mut v: Vec<f32>, q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let k = ((v.len() - 1) as f32 * q).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}
