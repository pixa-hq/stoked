//! The elastic problem inside clusters, worked out on the CPU in double precision: what the GPU's answer is checked
//! against.
use rayon::prelude::*;
use stoked_core::{DMat3, DQuat, DVec3};

pub type Six = [f64; 6];
#[derive(Clone, Copy)]
pub struct Bond {
    pub a: usize,
    pub b: usize,
    pub area: f64,
    pub stiff: f64,
    pub la: DVec3,
    pub lb: DVec3,
    pub n: DVec3,
    pub strength: f64,
    pub shear: f64,
    /// One over the pressure it bears.
    pub press: f64,
    pub alive: bool,
}
pub struct Net {
    pub bonds: Vec<Bond>,
    pub held: Vec<Vec<u32>>,
    pub on: Vec<bool>,
    pub undo: Vec<[Six; 6]>,
}

fn two(v: &Six) -> (DVec3, DVec3) {
    (DVec3::new(v[0], v[1], v[2]), DVec3::new(v[3], v[4], v[5]))
}
fn six(a: DVec3, b: DVec3) -> Six {
    [a.x, a.y, a.z, b.x, b.y, b.z]
}
pub fn dot(a: &[Six], b: &[Six]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (0..6).map(|k| a[k] * b[k]).sum::<f64>()).sum()
}
/// The inverse of a symmetric positive 6x6 matrix.
fn invert(mut a: [Six; 6]) -> [Six; 6] {
    for k in 0..6 {
        let d = 1.0 / a[k][k];
        let row = a[k];
        for i in 0..6 {
            if i != k {
                let l = a[i][k] * d;
                for j in 0..6 {
                    if j != k {
                        a[i][j] -= l * row[j];
                    }
                }
                a[i][k] = -l;
            }
        }
        for j in 0..6 {
            a[k][j] = if j == k { d } else { row[j] * d };
        }
    }
    a
}

impl Net {
    pub fn new(bonds: Vec<Bond>, free: &[bool]) -> Self {
        let n = free.len();
        let mut held = vec![vec![]; n];
        for (i, b) in bonds.iter().enumerate().filter(|b| b.1.alive) {
            held[b.a].push(i as u32);
            held[b.b].push(i as u32);
        }
        let mut w = Self { bonds, held, on: vec![false; n], undo: vec![[[0.0; 6]; 6]; n] };
        for i in 0..n {
            let stiff: f64 = w.held[i].iter().map(|b| w.bonds[*b as usize].stiff).sum();
            if stiff == 0.0 || !free[i] {
                continue;
            }
            w.on[i] = true;
            let mut one = [[0.0; 6]; 6];
            for (k, column) in one.iter_mut().enumerate() {
                let mut e = [0.0; 6];
                e[k] = 1.0;
                *column = w.pull(i, &e, |_| [0.0; 6]);
            }
            w.undo[i] = invert(one);
        }
        w
    }
    fn pull(&self, i: usize, me: &Six, it: impl Fn(usize) -> Six) -> Six {
        let (x, r) = two(me);
        let (mut f, mut m) = (DVec3::ZERO, DVec3::ZERO);
        for b in &self.held[i] {
            let b = &self.bonds[*b as usize];
            let (o, arm, far) = if b.a == i { (b.b, b.la, b.lb) } else { (b.a, b.lb, b.la) };
            let (y, s) = two(&it(o));
            let force = (x + r.cross(arm) - y - s.cross(far)) * b.stiff;
            f += force;
            m += arm.cross(force) + (r - s) * (b.stiff * b.area / 12.0);
        }
        six(f, m)
    }
    pub fn apply(&self, u: &[Six]) -> Vec<Six> {
        (0..u.len())
            .into_par_iter()
            .map(|i| if self.on[i] { self.pull(i, &u[i], |o| u[o]) } else { [0.0; 6] })
            .collect()
    }
    fn soften(&self, r: &[Six]) -> Vec<Six> {
        r.par_iter()
            .zip(&self.undo)
            .map(|(r, m)| std::array::from_fn(|i| (0..6).map(|j| m[i][j] * r[j]).sum()))
            .collect()
    }
    /// Length of what is left of the load, as part of the load.
    pub fn left(&self, load: &[Six], u: &[Six]) -> f64 {
        let r: Vec<Six> = load.iter().zip(self.apply(u)).map(|(b, a)| std::array::from_fn(|k| b[k] - a[k])).collect();
        (dot(&r, &self.soften(&r)) / dot(load, &self.soften(load)).max(1e-300)).sqrt()
    }
    /// Plain conjugate gradients from `u`; also the rounds it took, and in how many p.Ap was not above 0.
    pub fn solve_told(&self, load: &[Six], mut u: Vec<Six>, rounds: usize) -> (Vec<Six>, usize, usize) {
        let mut told = (0, 0);
        let mut r: Vec<Six> =
            load.iter().zip(self.apply(&u)).map(|(b, a)| std::array::from_fn(|k| b[k] - a[k])).collect();
        let mut p = self.soften(&r);
        let mut rz = dot(&r, &p);
        let end = 1e-20 * dot(load, &self.soften(load));
        for _ in 0..rounds {
            if rz <= end {
                break;
            }
            let q = self.apply(&p);
            let pq = dot(&p, &q);
            let a = rz / pq;
            told = (told.0 + 1, told.1 + !(pq > 0.0) as usize);
            for i in 0..u.len() {
                for k in 0..6 {
                    u[i][k] += a * p[i][k];
                    r[i][k] -= a * q[i][k];
                }
            }
            let z = self.soften(&r);
            let now = dot(&r, &z);
            for i in 0..u.len() {
                for k in 0..6 {
                    p[i][k] = z[i][k] + now / rz * p[i][k];
                }
            }
            rz = now;
        }
        (u, told.0, told.1)
    }
    /// How close each bond is to failing, as kernel `test` has it.
    pub fn near(&self, u: &[Six]) -> Vec<f64> {
        self.bonds
            .iter()
            .map(|g| {
                if !g.alive {
                    return 0.0;
                }
                let ((x, r), (y, s)) = (two(&u[g.a]), two(&u[g.b]));
                let (f, m) = ((x + r.cross(g.la) - y - s.cross(g.lb)) * g.stiff, (r - s) * (g.stiff * g.area / 12.0));
                let (w, pull) = (g.area.sqrt(), -f.dot(g.n) / g.area);
                let bend = 6.0 * (m - g.n * m.dot(g.n)).length() / (g.area * w);
                let slip = (f - g.n * f.dot(g.n)).length() / g.area + 4.8 * m.dot(g.n).abs() / (g.area * w);
                ((pull + bend) / g.strength).max((bend - pull) * g.press).max(slip / (g.shear + 0.6 * (-pull).max(0.0)))
            })
            .collect()
    }
}

/// What a piece's glue must carry, as kernel `weigh` has it: contact, weight and inertia, along the cluster's axes.
pub struct Ride {
    pub q: DQuat,
    pub at: DVec3,
    pub mass: f64,
    pub tensor: DMat3,
    pub force: DVec3,
    pub twist: DVec3,
    pub gravity: DVec3,
    pub gain: Option<[DVec3; 3]>,
}
impl Ride {
    pub fn load(&self) -> Six {
        let (o, mut f, mut t) = (self.q * self.at, self.force + self.gravity * self.mass, self.twist);
        if let Some([speed, spin, w]) = self.gain {
            f -= (speed + spin.cross(o) + w.cross(w.cross(o))) * self.mass;
            t -= self.q * (self.tensor * (self.q.conjugate() * spin));
        }
        six(self.q.conjugate() * f, self.q.conjugate() * t)
    }
}
/// Take from the loads of a free cluster what would only speed it up as a whole. Its pieces: number, mass, tensor,
/// place.
pub fn balance(pieces: &[(usize, f64, DMat3, DVec3)], loads: &mut [Six]) {
    let (mut force, mut twist, mut mass, mut tensor) = (DVec3::ZERO, DVec3::ZERO, 0.0, DMat3::ZERO);
    for (i, m, t, o) in pieces {
        let (f, g) = two(&loads[*i]);
        force += f;
        twist += g + o.cross(f);
        mass += m;
        tensor += *t + (DMat3::IDENTITY * o.length_squared() - DMat3::from_cols(*o * o.x, *o * o.y, *o * o.z)) * *m;
    }
    let (a, w) = (force / mass, tensor.inverse() * twist);
    for (i, m, t, o) in pieces {
        let (f, g) = two(&loads[*i]);
        loads[*i] = six(f - (a + w.cross(*o)) * *m, g - *t * w);
    }
}
