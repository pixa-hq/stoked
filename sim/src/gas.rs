//! Low-speed gas on a staggered grid: the double-precision CPU reference.
//! Constant reference density. Expansion is an authored divergence target, so the
//! projection keeps it instead of erasing it. Fast backends are tested against this.
use rayon::prelude::*;
use stoked_core::math::Same;
use stoked_core::{DVec3, Diagnostic};
use stoked_core::{
    scene::{Object, Scene},
    time::Clock,
};

pub const AXES: [usize; 3] = [0, 1, 2];

/// Cell counts, cell size and the world position of the low corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub n: [usize; 3],
    pub h: f64,
    pub origin: DVec3,
}

impl Grid {
    pub fn cells(&self) -> usize {
        self.n.iter().product()
    }
    pub fn at(&self, c: [usize; 3]) -> usize {
        (c[2] * self.n[1] + c[1]) * self.n[0] + c[0]
    }
    pub fn cell(&self, i: usize) -> [usize; 3] {
        [i % self.n[0], i / self.n[0] % self.n[1], i / (self.n[0] * self.n[1])]
    }
    /// Size of the face array normal to `a`.
    pub fn face_n(&self, a: usize) -> [usize; 3] {
        let mut n = self.n;
        n[a] += 1;
        n
    }
    pub fn center(&self, c: [usize; 3]) -> DVec3 {
        self.origin + DVec3::from_array(c.map(|x| x as f64 + 0.5)) * self.h
    }
    pub fn face(&self, a: usize, c: [usize; 3]) -> DVec3 {
        let mut p = c.map(|x| x as f64 + 0.5);
        p[a] -= 0.5;
        self.origin + DVec3::from_array(p) * self.h
    }
}

fn index(n: [usize; 3], c: [usize; 3]) -> usize {
    (c[2] * n[1] + c[1]) * n[0] + c[0]
}
fn unindex(n: [usize; 3], i: usize) -> [usize; 3] {
    [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])]
}

/// Trilinear sample at a position in array units; also the range of the eight inputs.
fn sample(f: &[f64], n: [usize; 3], p: DVec3) -> (f64, f64, f64) {
    let (mut lo, mut t, mut hi) = ([0; 3], [0.0; 3], [0; 3]);
    for a in AXES {
        let x = p[a].clamp(0.0, (n[a] - 1) as f64);
        lo[a] = (x as usize).min(n[a].saturating_sub(2));
        hi[a] = (lo[a] + 1).min(n[a] - 1);
        t[a] = x - lo[a] as f64;
    }
    let (row, slab) = (n[0], n[0] * n[1]);
    let (x, y, z) = ([lo[0], hi[0]], [lo[1] * row, hi[1] * row], [lo[2] * slab, hi[2] * slab]);
    let (mut sum, mut min, mut max) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
    for (k, wz) in [1.0 - t[2], t[2]].into_iter().enumerate() {
        for (j, wy) in [1.0 - t[1], t[1]].into_iter().enumerate() {
            let line = z[k] + y[j];
            let (a, b) = (f[line + x[0]], f[line + x[1]]);
            sum += (a + (b - a) * t[0]) * wy * wz;
            min = min.min(a.min(b));
            max = max.max(a.max(b));
        }
    }
    (sum, min, max)
}

/// Solid walls. A face is open or closed; closed faces move with the wall.
#[derive(Clone, Debug)]
pub struct Walls {
    pub solid: Vec<bool>,
    pub wall_u: [Vec<f64>; 3],
    /// Whether gas may leave through each side: -x, +x, -y, +y, -z, +z.
    pub open: [bool; 6],
}

impl Walls {
    /// Cells whose centers lie inside a closed mesh, with the set posed at time `t`.
    pub fn from_scene(g: &Grid, scene: &Scene, clock: &Clock, t: f64, open: [bool; 6]) -> Self {
        let mut walls = Self { open, ..Self::none(g) };
        for o in &scene.objects {
            walls.add(g, o, clock, t);
        }
        walls
    }
    /// Fill in one object, looking only at the columns it covers.
    pub fn add(&mut self, g: &Grid, o: &Object, clock: &Clock, t: f64) {
        if o.ghost {
            return;
        }
        let pose = o.pose(clock, t);
        let (lo, hi) = o
            .points
            .iter()
            .map(|p| pose.point(*p))
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
        let [nx, ny, nz] = g.n;
        let cell = |x: f64, a: usize| ((x - g.origin[a]) / g.h).clamp(0.0, g.n[a] as f64);
        let span = |a: usize| cell(lo[a], a).floor() as usize..cell(hi[a], a).ceil() as usize;
        let (xs, ys) = (span(0), span(1));
        if xs.is_empty() || ys.is_empty() || span(2).is_empty() {
            return;
        }
        let low = lo.z - 1.0;
        let filled: Vec<(usize, Vec<[f64; 2]>)> = ys
            .into_par_iter()
            .flat_map_iter(|y| xs.clone().map(move |x| y * nx + x))
            .filter_map(|k| {
                // Off-center by a hair, so columns never run exactly along an edge.
                let foot = g.center([k % nx, k / nx, 0]) + DVec3::new(1.3e-5, 0.7e-5, 0.0) * g.h;
                let cuts = o.bvh.crossings(pose.local(DVec3::new(foot.x, foot.y, low)), pose.q.conjugate() * DVec3::Z);
                let runs: Vec<[f64; 2]> = cuts.chunks_exact(2).map(|c| [low + c[0], low + c[1]]).collect();
                (!runs.is_empty()).then_some((k, runs))
            })
            .collect();
        for (k, runs) in filled {
            for [a, b] in runs {
                for i in (cell(a, 2) - 0.5).max(0.0).floor() as usize..nz {
                    let z = g.origin.z + (i as f64 + 0.5) * g.h;
                    if z >= b {
                        break;
                    }
                    if z > a {
                        self.solid[i * nx * ny + k] = true;
                    }
                }
            }
        }
    }
    pub fn none(g: &Grid) -> Self {
        Self {
            solid: vec![false; g.cells()],
            wall_u: AXES.map(|a| vec![0.0; g.face_n(a).iter().product()]),
            open: [true; 6],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Gas {
    pub grid: Grid,
    pub u: [Vec<f64>; 3],
    pub soot: Vec<f64>,
    pub heat: Vec<f64>,
    pub flame: Vec<f64>,
}

/// Rates applied over a step, per cell.
#[derive(Clone, Debug)]
pub struct Source {
    pub soot: Vec<f64>,
    pub heat: Vec<f64>,
    /// Refreshed by maximum, not added.
    pub flame: Vec<f64>,
    pub expansion: Vec<f64>,
}
impl Source {
    pub fn none(g: &Grid) -> Self {
        let z = vec![0.0; g.cells()];
        Self { soot: z.clone(), heat: z.clone(), flame: z.clone(), expansion: z }
    }
}

/// How fast eddies as small as the cells hand their energy on to smaller ones, in turns: 64 cells then hold most nearly
/// what 256 hold, averaged down (within a factor of 1.9 for each size, 1 to 4 s after the start; 2 to 5 fit almost as
/// well).
pub const CALM: f64 = 3.0;
/// Above this `roughness` the wind is noise of the grid.
pub const ROUGH: f64 = 1.1;
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    /// Upward acceleration per unit heat, downward per unit soot, m/s².
    pub lift: f64,
    pub weight: f64,
    /// Cooling and soot loss, 1/s, and the life of active flame, s.
    pub cooling: f64,
    pub fade: f64,
    pub flame_life: f64,
    /// Burning flame's output per second: heat, soot and expansion.
    pub burn_heat: f64,
    pub burn_soot: f64,
    pub burn_expansion: f64,
    /// Vorticity confinement strength.
    pub curl: f64,
    /// Random push inside hot gas, m/s², with the size of its largest eddies in meters.
    pub turbulence: f64,
    pub eddy: f64,
    /// Seconds since the start of the shot; moves the turbulence along.
    pub time: f64,
    /// Eddies pushed into the motion where smoke slides past still air, 1 for as strong as natural, and the size of
    /// the largest, m. Only on the GPU, and only with a program.
    pub billows: f64,
    pub billow_size: f64,
    /// Carry motion without letting it overshoot. `billows` loosen that to keep their small eddies, and pay for it: a
    /// resting cloud then speeds up by itself. With small eddies from elsewhere (`Detail::churn`) there is no need to.
    pub steady: bool,
    /// Bring a wind that carrying took past its range back to it, instead of falling back to the blurred one. Then
    /// `steady` says nothing more: this never overshoots. GPU only.
    pub keen: bool,
    /// With `keen`: how fast eddies as small as the cells spend their energy, in turns. 0: only by the error of
    /// carrying, which small steps make small. GPU only.
    pub calm: f64,
}

/// Smooth noise in [-1, 1] for one axis: three octaves over space, each evolving in time.
/// The Metal version hashes the same integers.
pub fn eddies(p: DVec3, time: f64, axis: usize) -> f64 {
    let hash = |x: i32, y: i32, z: i32, t: i32, k: u32| {
        let mut h = (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (z as u32).wrapping_mul(0xcb1a_b31f)
            ^ (t as u32).wrapping_mul(0x1656_67b1)
            ^ (k * 3 + axis as u32).wrapping_mul(0x9e37_79b9);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        (h >> 8) as f64 / 8_388_608.0 - 1.0
    };
    let mut sum = 0.0;
    for k in 0..3u32 {
        let (q, t) = (p * (1 << k) as f64, time * 4.0 * (1 << k) as f64);
        let (c, i) = (q.floor(), t.floor());
        let f = q - c;
        let w = f * f * (DVec3::splat(3.0) - 2.0 * f);
        for e in 0..16i32 {
            let bit = |b: i32| e >> b & 1;
            let pick = |b: i32, w: f64| if bit(b) == 1 { w } else { 1.0 - w };
            sum += pick(0, w.x)
                * pick(1, w.y)
                * pick(2, w.z)
                * pick(3, t - i)
                * hash(c.x as i32 + bit(0), c.y as i32 + bit(1), c.z as i32 + bit(2), i as i32 + bit(3), k);
        }
    }
    sum
}

pub(crate) fn not_a_number(what: &str) -> Diagnostic {
    Diagnostic::error(
        "NOT_A_NUMBER",
        "gas",
        format!("{what} is no longer a finite number; nothing after this can be trusted"),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct Solve {
    pub iterations: usize,
    /// L2 divergence error before and after.
    pub before: f64,
    pub after: f64,
    /// Not solved to the tolerance, but as well as these numbers can.
    pub at_limit: bool,
}

/// State of a face normal to `a`: closed, or open with the fluid cells on each side.
enum Face {
    Closed,
    Open(Option<usize>, Option<usize>),
}

impl Walls {
    fn face(&self, g: &Grid, a: usize, c: [usize; 3]) -> Face {
        let side = |inside: bool, cell: [usize; 3], door: usize| -> Option<Option<usize>> {
            if inside {
                let i = g.at(cell);
                (!self.solid[i]).then_some(Some(i))
            } else {
                self.open[door].then_some(None)
            }
        };
        let mut below = c;
        let has_below = c[a] > 0;
        if has_below {
            below[a] -= 1;
        }
        match (side(has_below, below, 2 * a), side(c[a] < g.n[a], c, 2 * a + 1)) {
            (Some(x), Some(y)) => Face::Open(x, y),
            _ => Face::Closed,
        }
    }
}

impl Gas {
    pub fn new(grid: Grid) -> Self {
        let z = vec![0.0; grid.cells()];
        Self {
            grid,
            u: AXES.map(|a| vec![0.0; grid.face_n(a).iter().product()]),
            soot: z.clone(),
            heat: z.clone(),
            flame: z,
        }
    }

    /// Velocity in m/s at a world position.
    pub fn velocity(&self, x: DVec3) -> DVec3 {
        let p = (x - self.grid.origin) / self.grid.h;
        DVec3::from_array(AXES.map(|a| {
            let mut q = p - 0.5;
            q[a] += 0.5;
            sample(&self.u[a], self.grid.face_n(a), q).0
        }))
    }
    pub fn max_speed(&self) -> f64 {
        self.u.iter().flatten().fold(0.0, |m, x| x.abs().max(m))
    }

    /// Second-order backtrace with a bounded MacCormack correction.
    pub fn advect(
        &self,
        f: &[f64],
        n: [usize; 3],
        place: impl Fn([usize; 3]) -> DVec3 + Sync,
        walls: &Walls,
        dt: f64,
    ) -> Vec<f64> {
        let g = &self.grid;
        let base = place([0; 3]);
        let to_index = |x: DVec3| (x - base) / g.h;
        let trace = |x: DVec3, dt: f64| x - self.velocity(x - self.velocity(x) * (0.5 * dt)) * dt;
        let blocked = |x: DVec3| {
            let p = (x - g.origin) / g.h;
            let c = AXES.map(|a| (p[a].max(0.0) as usize).min(g.n[a] - 1));
            walls.solid[g.at(c)]
        };
        // Air drawn in through an open side was still and clean out there. Without this it
        // copies the gas at the edge, and the draft feeds itself.
        // The fade starts at the outermost sample, or slow drafts would never reach clean air.
        let edge = (place([0; 3]) - g.origin) / g.h;
        let still = |x: DVec3| {
            let p = (x - g.origin) / g.h;
            AXES.iter()
                .map(|&a| {
                    let low = if walls.open[2 * a] { edge[a] - p[a] } else { 0.0 };
                    let high = if walls.open[2 * a + 1] { p[a] - g.n[a] as f64 + edge[a] } else { 0.0 };
                    1.0 - low.max(high).clamp(0.0, 1.0)
                })
                .product::<f64>()
        };
        let first: Vec<(f64, f64, f64)> =
            (0..f.len()).into_par_iter().map(|i| sample(f, n, to_index(trace(place(unindex(n, i)), dt)))).collect();
        let once: Vec<f64> = first.iter().map(|x| x.0).collect();
        (0..f.len())
            .into_par_iter()
            .map(|i| {
                let x = place(unindex(n, i));
                let (v, lo, hi) = first[i];
                let keep = still(trace(x, dt));
                if keep < 1.0 {
                    return v * keep;
                }
                // Near walls the reverse trace is meaningless, so keep the first-order value.
                if blocked(trace(x, dt)) || blocked(trace(x, -dt)) {
                    return v;
                }
                let back = sample(&once, n, to_index(trace(x, -dt))).0;
                let better = v + 0.5 * (f[i] - back);
                if better < lo || better > hi { v } else { better }
            })
            .collect()
    }

    pub fn step(&mut self, walls: &Walls, src: &Source, p: &Params, dt: f64) -> Result<Solve, Diagnostic> {
        let g = self.grid;
        let center = |c| g.center(c);
        let u = AXES.map(|a| self.advect(&self.u[a], g.face_n(a), |c| g.face(a, c), walls, dt));
        let [mut soot, mut heat, mut flame] =
            [&self.soot, &self.heat, &self.flame].map(|f| self.advect(f, g.n, center, walls, dt));
        let mut s = vec![0.0; g.cells()];
        for i in 0..g.cells() {
            // Flame is remaining life in [0, 1]. Integrate its output over the time it
            // actually burns, so the total does not depend on the number of substeps.
            let start = flame[i].max(src.flame[i]).min(1.0);
            let burned = (dt / p.flame_life).min(start);
            let burn = burned * p.flame_life;
            flame[i] = start - burned;
            heat[i] = (heat[i] + src.heat[i] * dt + p.burn_heat * burn) * (-p.cooling * dt).exp_();
            soot[i] = (soot[i] + src.soot[i] * dt + p.burn_soot * burn) * (-p.fade * dt).exp_();
            s[i] = if walls.solid[i] { 0.0 } else { src.expansion[i] + p.burn_expansion * burn / dt };
        }
        (self.u, self.soot, self.heat, self.flame) = (u, soot, heat, flame);
        self.forces(p, dt);
        self.project(walls, &s, 1e-6)
    }

    fn forces(&mut self, p: &Params, dt: f64) {
        let g = self.grid;
        let n = g.face_n(2);
        let mean = |f: &[f64], c: [usize; 3]| {
            let up = g.at([c[0], c[1], c[2].min(g.n[2] - 1)]);
            let down = g.at([c[0], c[1], c[2].saturating_sub(1)]);
            0.5 * (f[up] + f[down])
        };
        if p.turbulence > 0.0 {
            for a in AXES {
                let n = g.face_n(a);
                let (heat, flame) = (&self.heat, &self.flame);
                self.u[a].par_iter_mut().enumerate().for_each(|(i, u)| {
                    let c = unindex(n, i);
                    let (mut hi, mut lo) = (c, c);
                    hi[a] = c[a].min(g.n[a] - 1);
                    lo[a] = c[a].saturating_sub(1);
                    let (hi, lo) = (g.at(hi), g.at(lo));
                    let hot = (0.5 * (heat[hi] + heat[lo] + flame[hi] + flame[lo])).min(1.0);
                    if hot > 1e-3 {
                        *u += dt * p.turbulence * hot * eddies(g.face(a, c) / p.eddy, p.time, a);
                    }
                });
            }
        }
        let push = if p.curl > 0.0 { Some(self.confinement(p.curl)) } else { None };
        for i in 0..self.u[2].len() {
            let c = unindex(n, i);
            self.u[2][i] += dt * (p.lift * mean(&self.heat, c) - p.weight * mean(&self.soot, c));
        }
        let Some(push) = push else { return };
        for a in AXES {
            let n = g.face_n(a);
            for i in 0..self.u[a].len() {
                let c = unindex(n, i);
                let (mut hi, mut lo) = (c, c);
                hi[a] = c[a].min(g.n[a] - 1);
                lo[a] = c[a].saturating_sub(1);
                self.u[a][i] += 0.5 * dt * (push[g.at(hi)][a] + push[g.at(lo)][a]);
            }
        }
    }

    /// Fedkiw's confinement: push along N x omega to restore small eddies.
    fn confinement(&self, strength: f64) -> Vec<DVec3> {
        let g = self.grid;
        let near = |c: [usize; 3], a: usize, d: i64| {
            let mut c = c;
            c[a] = (c[a] as i64 + d).clamp(0, g.n[a] as i64 - 1) as usize;
            g.at(c)
        };
        let v: Vec<DVec3> = (0..g.cells())
            .into_par_iter()
            .map(|i| {
                let c = g.cell(i);
                DVec3::from_array(AXES.map(|a| {
                    let mut d = c;
                    d[a] += 1;
                    let n = g.face_n(a);
                    0.5 * (self.u[a][index(n, c)] + self.u[a][index(n, d)])
                }))
            })
            .collect();
        let slope = |c, a| (v[near(c, a, 1)] - v[near(c, a, -1)]) / (2.0 * g.h);
        let w: Vec<DVec3> = (0..g.cells())
            .into_par_iter()
            .map(|i| {
                let c = g.cell(i);
                let [x, y, z] = AXES.map(|a| slope(c, a));
                DVec3::new(y.z - z.y, z.x - x.z, x.y - y.x)
            })
            .collect();
        (0..g.cells())
            .into_par_iter()
            .map(|i| {
                let c = g.cell(i);
                let grad = DVec3::from_array(
                    AXES.map(|a| (w[near(c, a, 1)].length() - w[near(c, a, -1)].length()) / (2.0 * g.h)),
                );
                grad.normalize_or_zero().cross(w[i]) * (strength * g.h)
            })
            .collect()
    }

    /// Divergence including moving walls, minus the requested expansion.
    pub fn divergence_error(&self, walls: &Walls, s: &[f64]) -> Vec<f64> {
        let g = self.grid;
        (0..g.cells())
            .into_par_iter()
            .map(|i| {
                if walls.solid[i] {
                    return 0.0;
                }
                let c = g.cell(i);
                let mut d = 0.0;
                for a in AXES {
                    let n = g.face_n(a);
                    let mut e = c;
                    e[a] += 1;
                    for (f, sign) in [(c, -1.0), (e, 1.0)] {
                        let k = index(n, f);
                        d += sign
                            * match walls.face(&g, a, f) {
                                Face::Closed => walls.wall_u[a][k],
                                Face::Open(..) => self.u[a][k],
                            };
                    }
                }
                d / g.h - s[i]
            })
            .collect()
    }

    /// Solve `-D G q = s - (D u* + b)`, then `u = u* - G q`.
    pub fn project(&mut self, walls: &Walls, s: &[f64], tolerance: f64) -> Result<Solve, Diagnostic> {
        let g = self.grid;
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let error = self.divergence_error(walls, s);
        let before = norm(&error);
        let mut b: Vec<f64> = error.iter().map(|x| -x).collect();
        // A pocket with no way out has no reference pressure and cannot expand.
        let pockets = self.sealed(walls);
        for pocket in &pockets {
            let sum: f64 = pocket.iter().map(|i| b[*i]).sum();
            let size: f64 = pocket.iter().map(|i| b[*i].abs()).sum();
            if sum.abs() > 1e-6 * size.max(1e-9) {
                let c = g.center(g.cell(pocket[0]));
                return Err(Diagnostic::error(
                    "SEALED_EXPANSION",
                    format!("near ({:.2}, {:.2}, {:.2})", c.x, c.y, c.z),
                    format!(
                        "a closed pocket of {} cells is asked to change volume by {:.3e} m3/s",
                        pocket.len(),
                        sum * g.h.powi_(3)
                    ),
                )
                .with([
                    "open a gap in the geometry",
                    "move the source out of the pocket",
                    "remove its expansion",
                ]));
            }
        }
        let center = |v: &mut [f64]| {
            for p in &pockets {
                let mean = p.iter().map(|i| v[*i]).sum::<f64>() / p.len() as f64;
                for i in p {
                    v[*i] -= mean;
                }
            }
        };
        center(&mut b);
        let k = 1.0 / (g.h * g.h);
        // Each open face couples two cells, or one cell to outside air at zero pressure.
        let links: Vec<([usize; 6], usize, f64)> = (0..g.cells())
            .into_par_iter()
            .map(|i| {
                let (mut to, mut n, mut diag) = ([0; 6], 0, 0.0);
                if walls.solid[i] {
                    return (to, 0, 0.0);
                }
                let c = g.cell(i);
                for a in AXES {
                    let mut e = c;
                    e[a] += 1;
                    for f in [c, e] {
                        if let Face::Open(x, y) = walls.face(&g, a, f) {
                            diag += k;
                            for j in [x, y].into_iter().flatten().filter(|j| *j != i) {
                                to[n] = j;
                                n += 1;
                            }
                        }
                    }
                }
                (to, n, diag)
            })
            .collect();
        let apply = |v: &[f64]| -> Vec<f64> {
            links
                .par_iter()
                .enumerate()
                .map(|(i, (to, n, d))| d * v[i] - k * to[..*n].iter().map(|j| v[*j]).sum::<f64>())
                .collect()
        };
        let scale = |r: &[f64]| -> Vec<f64> {
            r.iter().zip(&links).map(|(r, l)| if l.2 > 0.0 { r / l.2 } else { 0.0 }).collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (mut q, mut r) = (vec![0.0; g.cells()], b);
        let stop = (tolerance * before).max(1e-12);
        let mut z = scale(&r);
        center(&mut z);
        let mut d = z.clone();
        let mut rz = dot(&r, &z);
        let mut iterations = 0;
        // Written so that what is not a number is not taken for solved.
        while !(norm(&r) <= stop) {
            if !norm(&r).is_finite() {
                return Err(not_a_number("the pressure"));
            }
            if iterations == 5000 {
                return Err(Diagnostic::error(
                    "PRESSURE_STALLED",
                    "project",
                    format!("residual {:.2e} of {before:.2e} after {iterations} iterations", norm(&r)),
                ));
            }
            iterations += 1;
            let ad = apply(&d);
            let alpha = rz / dot(&d, &ad);
            for i in 0..q.len() {
                q[i] += alpha * d[i];
                r[i] -= alpha * ad[i];
            }
            z = scale(&r);
            center(&mut z);
            let next = dot(&r, &z);
            for i in 0..d.len() {
                d[i] = z[i] + next / rz * d[i];
            }
            rz = next;
        }
        for a in AXES {
            let n = g.face_n(a);
            for i in 0..self.u[a].len() {
                match walls.face(&g, a, unindex(n, i)) {
                    Face::Closed => self.u[a][i] = walls.wall_u[a][i],
                    Face::Open(x, y) => self.u[a][i] -= (y.map_or(0.0, |j| q[j]) - x.map_or(0.0, |j| q[j])) / g.h,
                }
            }
        }
        Ok(Solve { iterations, before, after: norm(&self.divergence_error(walls, s)), at_limit: false })
    }

    /// Connected groups of gas cells with no open boundary.
    fn sealed(&self, walls: &Walls) -> Vec<Vec<usize>> {
        let g = self.grid;
        let mut seen = walls.solid.clone();
        let mut out = vec![];
        for start in 0..g.cells() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let (mut group, mut next, mut vent) = (vec![start], 0, false);
            while next < group.len() {
                let c = g.cell(group[next]);
                next += 1;
                for a in AXES {
                    let mut e = c;
                    e[a] += 1;
                    for f in [c, e] {
                        let Face::Open(x, y) = walls.face(&g, a, f) else { continue };
                        vent |= x.is_none() || y.is_none();
                        for j in [x, y].into_iter().flatten() {
                            if !seen[j] {
                                seen[j] = true;
                                group.push(j);
                            }
                        }
                    }
                }
            }
            if !vent {
                out.push(group);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CALM: Params = Params {
        lift: 0.0,
        weight: 0.0,
        cooling: 0.0,
        fade: 0.0,
        flame_life: 0.5,
        burn_heat: 0.0,
        burn_soot: 0.0,
        burn_expansion: 0.0,
        curl: 0.0,
        turbulence: 0.0,
        calm: 0.0,
        eddy: 1.0,
        time: 0.0,
        billows: 0.0,
        billow_size: 0.0,
        steady: false,
        keen: false,
    };
    fn grid(n: usize) -> Grid {
        Grid { n: [n; 3], h: 1.0 / n as f64, origin: DVec3::splat(-0.5) }
    }
    fn stir(gas: &mut Gas) {
        for a in AXES {
            for (i, u) in gas.u[a].iter_mut().enumerate() {
                *u = stoked_core::rng::uniform(i as u64, ["x", "y", "z"][a]) - 0.5;
            }
        }
    }

    /// Two boxes in one mesh, one on the other: both are solid, and nothing else. The faces where they touch once
    /// counted as one, and the upper box was left out.
    #[test]
    fn boxes_that_touch_are_both_solid() {
        let points: Vec<DVec3> = [-0.4, 0.0]
            .iter()
            .flat_map(|z| {
                (0..8).map(move |k| {
                    DVec3::new((k & 1) as f64 * 0.5 - 0.25, (k >> 1 & 1) as f64 * 0.5 - 0.25, (k >> 2) as f64 * 0.4 + z)
                })
            })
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
        let o = Object {
            path: "/Set/Boxes".into(),
            material: "m".into(),
            bvh: stoked_core::scene::Bvh::build(&points, &triangles),
            shapes: vec![],
            points,
            triangles,
            colors: vec![],
            poses: vec![stoked_core::scene::Pose { p: DVec3::ZERO, q: Default::default() }],
            spin: None,
            ghost: false,
            offset_frames: 0.0,
        };
        let g = grid(20);
        let mut w = Walls::none(&g);
        w.add(&g, &o, &Clock { fps: stoked_core::time::Fps(24, 1), start: 1 }, 0.0);
        for (i, solid) in w.solid.iter().enumerate() {
            let p = g.center(g.cell(i));
            assert_eq!(*solid, p.x.abs() < 0.25 && p.y.abs() < 0.25 && p.z.abs() < 0.4, "{p:?}");
        }
    }
    #[test]
    fn projection_meets_its_contract_around_a_moving_wall() {
        let g = grid(24);
        let mut walls = Walls::none(&g);
        for i in 0..g.cells() {
            let c = g.cell(i);
            walls.solid[i] = (8..14).contains(&c[0]) && (6..18).contains(&c[1]) && (10..13).contains(&c[2]);
        }
        walls.wall_u[0].fill(1.5);
        let mut gas = Gas::new(g);
        stir(&mut gas);
        let mut s = vec![0.0; g.cells()];
        s[g.at([4, 4, 4])] = 20.0;
        let r = gas.project(&walls, &s, 1e-6).unwrap();
        assert!(r.after <= 1e-5 * r.before, "{r:?}");
        // The wall face itself carries exactly the wall's speed.
        assert_eq!(gas.u[0][index(g.face_n(0), [14, 10, 11])], 1.5);
    }
    #[test]
    fn expansion_leaves_through_the_open_sides() {
        let g = grid(16);
        let (walls, mut gas) = (Walls::none(&g), Gas::new(g));
        let mut s = vec![0.0; g.cells()];
        for i in 0..g.cells() {
            if g.center(g.cell(i)).length() < 0.2 {
                s[i] = 3.0;
            }
        }
        gas.project(&walls, &s, 1e-10).unwrap();
        let made = s.iter().sum::<f64>() * g.h.powi_(3);
        let mut out = 0.0;
        for a in AXES {
            let n = g.face_n(a);
            for (i, u) in gas.u[a].iter().enumerate() {
                let c = unindex(n, i);
                if c[a] == 0 {
                    out -= u;
                } else if c[a] == g.n[a] {
                    out += u;
                }
            }
        }
        assert!((out * g.h * g.h / made - 1.0).abs() < 1e-6);
    }
    #[test]
    fn a_sealed_room_refuses_to_expand_but_can_be_stirred() {
        let g = grid(12);
        let walls = Walls { open: [false; 6], ..Walls::none(&g) };
        let mut gas = Gas::new(g);
        let mut s = vec![0.0; g.cells()];
        s[g.at([5, 5, 5])] = 1.0;
        assert_eq!(gas.project(&walls, &s, 1e-6).unwrap_err().code, "SEALED_EXPANSION");
        stir(&mut gas);
        let r = gas.project(&walls, &vec![0.0; g.cells()], 1e-6).unwrap();
        assert!(r.after <= 1e-5 * r.before);
    }
    #[test]
    fn rotating_dye_converges_without_new_extrema() {
        let error = |n: usize| {
            let g = grid(n);
            let mut gas = Gas::new(g);
            for a in 0..2 {
                for i in 0..gas.u[a].len() {
                    let p = g.face(a, unindex(g.face_n(a), i));
                    gas.u[a][i] = if a == 0 { -p.y } else { p.x } * std::f64::consts::TAU;
                }
            }
            let dye = |p: DVec3| (-(p - DVec3::new(0.2, 0.0, 0.0)).length_squared() / 0.02).exp_();
            let exact: Vec<f64> = (0..g.cells()).map(|i| dye(g.center(g.cell(i)))).collect();
            let (mut f, walls, steps) = (exact.clone(), Walls::none(&g), 4 * n);
            for _ in 0..steps {
                f = gas.advect(&f, g.n, |c| g.center(c), &walls, 1.0 / steps as f64);
            }
            let top = exact.iter().fold(0.0f64, |a, b| a.max(*b));
            assert!(f.iter().all(|x| *x >= -1e-12 && *x <= top + 1e-12));
            (f.iter().zip(&exact).map(|(a, b)| (a - b).powi_(2)).sum::<f64>() / g.cells() as f64).sqrt()
        };
        let e = [20, 40, 80].map(error);
        println!("dye error {e:?}, ratios {:.2} {:.2}", e[0] / e[1], e[1] / e[2]);
        // The limiter drops to first order at the peak, so between first and second overall.
        assert!(e[1] < 0.45 * e[0] && e[2] < 0.35 * e[1], "{e:?}");
    }
    #[test]
    fn flame_output_does_not_depend_on_substeps() {
        let total = |steps: usize| {
            let g = grid(6);
            let (mut gas, walls) = (Gas::new(g), Walls::none(&g));
            gas.flame.fill(0.8);
            let p = Params { burn_soot: 2.0, ..CALM };
            for _ in 0..steps {
                gas.step(&walls, &Source::none(&g), &p, 0.6 / steps as f64).unwrap();
            }
            gas.soot[g.at([3, 3, 3])]
        };
        assert!((total(3) - 0.8).abs() < 1e-9 && (total(17) - 0.8).abs() < 1e-9);
    }
    #[test]
    fn open_sides_let_in_only_clean_air() {
        // Heavy smoke touching the open top sinks. What replaces it is clean, still air:
        // copying the smoke at the edge instead would feed the fall forever.
        let g = grid(16);
        let (walls, mut gas) = (Walls::none(&g), Gas::new(g));
        for i in 0..g.cells() {
            let c = g.cell(i);
            if c[2] >= 11 && (5..11).contains(&c[0]) && (5..11).contains(&c[1]) {
                gas.soot[i] = 1.0;
            }
        }
        let start: f64 = gas.soot.iter().sum();
        let p = Params { weight: 10.0, ..CALM };
        let (mut most, mut top) = (start, 0.0f64);
        for _ in 0..160 {
            gas.step(&walls, &Source::none(&g), &p, 0.02).unwrap();
            most = most.max(gas.soot.iter().sum());
            top = top.max(gas.max_speed());
        }
        let (left, end) = (gas.soot.iter().sum::<f64>(), gas.max_speed());
        println!("smoke: start {start:.1}, most {most:.1}, left {left:.2}; speed: peak {top:.2}, end {end:.2}");
        assert!(most < 1.25 * start && left < 0.1 * start, "smoke came in from outside");
        assert!(end < 0.5 * top, "the draft feeds itself");
    }
    #[test]
    fn hot_gas_rises_and_splits_around_a_canopy() {
        let g = Grid { n: [32, 32, 48], h: 1.0 / 24.0, origin: DVec3::new(-2.0 / 3.0, -2.0 / 3.0, 0.0) };
        let mut walls = Walls { open: [true, true, true, true, false, true], ..Walls::none(&g) };
        for i in 0..g.cells() {
            let c = g.cell(i);
            walls.solid[i] = (28..30).contains(&c[2]) && (10..22).contains(&c[0]) && (10..22).contains(&c[1]);
        }
        let (mut gas, mut src) = (Gas::new(g), Source::none(&g));
        for i in 0..g.cells() {
            if (g.center(g.cell(i)) - DVec3::new(0.0, 0.0, 0.2)).length() < 0.14 {
                src.heat[i] = 8.0;
                src.soot[i] = 8.0;
            }
        }
        let p = Params { lift: 9.0, weight: 0.4, cooling: 0.3, curl: 0.2, ..CALM };
        for _ in 0..50 {
            assert!(gas.step(&walls, &src, &p, 0.03).unwrap().after < 1e-3);
        }
        let sum =
            |f: &dyn Fn([usize; 3]) -> bool| (0..g.cells()).filter(|i| f(g.cell(*i))).map(|i| gas.soot[i]).sum::<f64>();
        let (left, right, above) = (sum(&|c| c[0] < 10), sum(&|c| c[0] >= 22), sum(&|c| c[2] >= 30));
        assert!(left > 1.0 && right > 1.0 && above > 1.0, "{left} {right} {above}");
        assert!((left / right - 1.0).abs() < 0.05, "a symmetric setup should split evenly: {left} {right}");
        assert_eq!(sum(&|c| walls.solid[g.at(c)]).max(1e-9), 1e-9, "smoke leaked into the canopy");
    }
}
