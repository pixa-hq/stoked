//! What a break looks like up close: rough faces that still fit together, ends of bars, and the bits that fall out.
use crate::steps::{Event, Rubble};
use rayon::prelude::*;
use serde::Deserialize;
use stoked_core::math::{Same, low3};
use stoked_core::{
    DQuat, DVec3,
    rng::{hash_name, uniform, uniform_by},
    scene::Pose,
};
use stoked_sim::{
    rigid::Break,
    solid::{Seam, Solid},
};

/// Bits that come off the faces of a joint as it opens: many small, few large.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Debris {
    /// How many at most. The smallest are left out first; the report says how small they got.
    pub most: usize,
    /// Meters across: the smallest and the largest.
    #[serde(default = "sizes")]
    pub size: [f64; 2],
    /// Thickness of concrete that crumbles off each joint, m.
    #[serde(default = "deep")]
    pub deep: f64,
    /// How far a joint must open before it lets go of dust and bits, m.
    #[serde(default = "gap")]
    pub gap: f64,
}
fn sizes() -> [f64; 2] {
    [0.06, 0.7]
}
fn deep() -> f64 {
    0.02
}
fn gap() -> f64 {
    0.03
}

/// Counts above a size fall with its 2.5th power, as in crushed concrete.
const STEEP: f64 = 2.5;
/// Volume of a bit one meter across.
const BULK: f64 = 0.35;

/// A bit that fell out of joint number `joint`, `across` meters wide, and where it is in each frame.
pub struct Bit {
    pub joint: usize,
    pub across: f64,
    pub solid: Solid,
    pub poses: Vec<Pose>,
}

/// When each broken joint really opened: joint, frame index, how fast its middle moved, and where it was. A joint may
/// break and stay shut for long.
pub fn openings(
    events: &[Event],
    seams: &[Seam],
    first: i32,
    gap: f64,
    pose: &(dyn Fn(u32, usize) -> Pose + Sync),
    frames: usize,
) -> Vec<(usize, usize, DVec3, DVec3)> {
    let gone = |p: DVec3| p.z < -500.0;
    events
        .par_iter()
        .filter(|e| e.energy == 0.0 && e.gas == 0.0 && (e.what.bond as usize) < seams.len())
        .filter_map(|e| {
            let (i, s) = (e.what.bond as usize, &seams[e.what.bond as usize]);
            (((e.frame - first).max(1) as usize)..frames)
                .find_map(|k| {
                    let [a, b] = [s.a, s.b].map(|x| pose(x, k).point(s.center));
                    if gone(a) || gone(b) {
                        return Some(None);
                    }
                    (a.distance(b) > gap).then_some(Some((i, k, (a + b) / 2.0)))
                })
                .flatten()
        })
        .map(|(i, k, at)| {
            let s = &seams[i];
            let was = [s.a, s.b].map(|x| pose(x, k - 1).point(s.center));
            (i, k, at - (was[0] + was[1]) / 2.0, at)
        })
        .collect()
}

/// Dust comes from the joints that opened, when they did.
pub fn dust(events: &mut Vec<Event>, seams: &[Seam], opened: &[(usize, usize, DVec3, DVec3)], first: i32, span: f64) {
    events.retain(|e| e.energy != 0.0 || e.gas != 0.0 || e.what.bond as usize >= seams.len());
    // A cloud, not a flash: most at once, the rest within a fifth of a second.
    let lasts = ((0.2 / span).round() as usize).max(1);
    let total: f64 = (0..lasts).map(|k| (lasts - k) as f64).sum();
    for (i, k, step, at) in opened {
        for late in 0..lasts {
            let p = *at + *step * late as f64;
            events.push(Event {
                frame: first + (k + late) as i32,
                what: Break {
                    bond: *i as u32,
                    p: p.as_vec3().to_array(),
                    v: (*step / span).as_vec3().to_array(),
                    area: (seams[*i].area * (lasts - late) as f64 / total) as f32,
                },
                gas: 0.0,
                energy: 0.0,
            });
        }
    }
    events.sort_by_key(|e| e.frame);
}

stoked_core::wide! {
    /// Every value becomes a quarter of the two `step` before and after it and half of itself, as they were; the first and last `step` values stay.
    fn blur(x: &mut [f64], step: usize) {
        const LINE: usize = 256;
        if step < 4 {
            // Neighbors in memory: a copy of a short stretch at a time, so that all of it can be worked on at once.
            let mut old = [0.0f64; LINE + 8]; let mut i = step; let end = x.len().saturating_sub(step); old[..step].copy_from_slice(&x[..step]);
            while i < end {
                let some = LINE.min(end - i); old[step..some + 2 * step].copy_from_slice(&x[i..i + some + step]);
                for (k, x) in x[i..i + some].iter_mut().enumerate() { *x = 0.25 * (old[k] + 2.0 * old[k + step] + old[k + 2 * step]); }
                old.copy_within(some..some + step, 0); i += some;
            }
            return;
        }
        // Row by row, each remembered as it was until the next one has used it.
        let mut before = x[..step].to_vec(); let mut i = step;
        while i + step < x.len() {
            let some = step.min(x.len() - step - i); let (row, after) = x[i..].split_at_mut(step);
            for ((x, before), after) in row[..some].iter_mut().zip(&mut before).zip(&*after) { let old = *x; *x = 0.25 * (*before + 2.0 * old + after); *before = old; }
            i += some;
        }
    }
}

/// Air pressed out as broken material packs together: frame index, place, cubic meters. Only what packs a piece closer
/// than it ever was counts, so shaking and falling apart give nothing. How closely it is packed is measured over a
/// storey or so around it. `counts`: whether a piece is thick enough to matter; the others still take up room.
pub fn pressed(rubble: &[Rubble], counts: &dyn Fn(usize) -> bool, frames: usize) -> Vec<(usize, DVec3, f64)> {
    const CELL: f64 = 1.2;
    /// Pieces scattered more thinly than this let the air slip past.
    const OPEN: f64 = 0.04;
    /// A lesser rise is the grid's own noise, which would add up over the frames.
    const RISE: f64 = 1.2;
    let gone = |r: &Rubble, k: usize| r.poses[k].point(r.center).z < r.center.z - 500.0;
    let mut packed: Vec<Vec<f64>> = (0..frames)
        .into_par_iter()
        .map(|k| {
            // The points of all pieces in one row, and where those of each end.
            let (mut points, mut ends) = (Vec::with_capacity(rubble.iter().map(|r| r.points.len()).sum()), vec![]);
            for r in rubble {
                let k = k.min(r.poses.len() - 1);
                if !gone(r, k) {
                    let pose = r.poses[k];
                    points.extend(r.points.iter().map(|p| pose.point(*p) / CELL));
                }
                ends.push(points.len());
            }
            let (lo, hi) = points.iter().fold((DVec3::MAX, DVec3::MIN), |a, p| (a.0.min(*p), a.1.max(*p)));
            if lo.x > hi.x {
                return vec![0.0; rubble.len()];
            }
            // Stray pieces must not make the grid huge: what is outside counts as alone.
            let lo = lo.max(rubble[0].center / CELL - 100.0).floor() - 3.0;
            let n = ((hi - lo).ceil() + 4.0).min(DVec3::splat(220.0)).max(DVec3::ONE).to_array().map(|x| x as usize);
            // Each point has a share in eight cells: the first of them, and the weights along each axis. A corner
            // outside the grid weighs nothing.
            let wide = n[0] * n[1];
            let steps = [0, 1, n[0], n[0] + 1, wide, wide + 1, wide + n[0], wide + n[0] + 1];
            let spots: Vec<(usize, [[f64; 2]; 3])> = points
                .iter()
                .map(|p| {
                    let c = *p - lo;
                    let b = low3(c);
                    if b.min_element() >= 0.0 && (0..3).all(|a| b[a] + 1.0 < n[a] as f64) {
                        return (
                            (b.z as usize * n[1] + b.y as usize) * n[0] + b.x as usize,
                            [0, 1, 2].map(|a| [0.0, 1.0].map(|o| 1.0 - (c[a] - (b[a] + o)).abs())),
                        );
                    }
                    (usize::MAX, [[0.0; 2]; 3])
                })
                .collect();
            let at_rim = |p: DVec3| {
                let c = p - lo;
                let b = c.floor();
                (0..8).filter_map(move |i| {
                    let at = b + DVec3::new((i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64);
                    (at.min_element() >= 0.0 && (0..3).all(|a| at[a] < n[a] as f64)).then(|| {
                        (
                            (at.z as usize * n[1] + at.y as usize) * n[0] + at.x as usize,
                            (DVec3::ONE - (c - at).abs()).element_product(),
                        )
                    })
                })
            };
            let weights = |w: &[[f64; 2]; 3]| -> [f64; 8] {
                std::array::from_fn(|i| w[0][i & 1] * w[1][i >> 1 & 1] * w[2][i >> 2])
            };
            let mut full = vec![0.0; n[0] * n[1] * n[2]];
            let mut from = 0;
            for (r, end) in rubble.iter().zip(&ends) {
                let share = r.volume / r.points.len() as f64 / CELL.powi_(3);
                for k in from..*end {
                    let (first, w) = &spots[k];
                    if *first == usize::MAX {
                        for (i, w) in at_rim(points[k]) {
                            full[i] += share * w;
                        }
                    } else {
                        let w = weights(w);
                        for c in 0..8 {
                            full[first + steps[c]] += share * w[c];
                        }
                    }
                }
                from = *end;
            }
            for _ in 0..3 {
                for step in [1, n[0], wide] {
                    blur(&mut full, step);
                }
            }
            let mut from = 0;
            rubble
                .iter()
                .zip(&ends)
                .map(|(_, end)| {
                    let all = (from..*end)
                        .map(|k| {
                            let (first, w) = &spots[k];
                            if *first == usize::MAX {
                                at_rim(points[k]).map(|(i, w)| full[i] * w).sum::<f64>()
                            } else {
                                let w = weights(w);
                                (0..8).map(|c| full[first + steps[c]] * w[c]).sum::<f64>()
                            }
                        })
                        .sum::<f64>();
                    let count = end - from;
                    from = *end;
                    all / count.max(1) as f64
                })
                .collect()
        })
        .collect();
    let mut out = vec![];
    let mut most = if frames > 0 { std::mem::take(&mut packed[0]) } else { vec![] };
    for (k, now) in packed.iter().enumerate().skip(1) {
        for (i, r) in rubble.iter().enumerate() {
            let (x, was) = (now[i], most[i].max(OPEN));
            if most[i] == 0.0 {
                most[i] = x;
            }
            if x <= RISE * was || !counts(i) {
                continue;
            }
            // Another part of the piece each time, or all of a slab's dust would come from its middle.
            let p = r.points
                [(uniform(((k as u64) << 32) + i as u64, "vent") * r.points.len() as f64) as usize % r.points.len()];
            out.push((k, r.poses[k.min(r.poses.len() - 1)].point(p), r.volume * (1.0 / was - 1.0 / x)));
            most[i] = x;
        }
    }
    out
}

/// The bits, each with a pose per frame; far below the ground before it is born. They fall and land on `floor`, but
/// pass through moving pieces.
pub fn bits(
    d: &Debris,
    seams: &[Seam],
    opened: &[(usize, usize, DVec3, DVec3)],
    share: &dyn Fn(usize) -> f64,
    piece: &(dyn Fn(u32) -> Solid + Sync),
    pose: &(dyn Fn(u32, usize) -> Pose + Sync),
    floor: &[Solid],
    frames: usize,
    span: f64,
) -> (Vec<Bit>, usize) {
    let [lo, hi] = d.size;
    // Mean volume of one bit, for how many make up the crumbled concrete.
    let k = STEEP;
    let mean =
        BULK * k * lo.powf_(k) / (1.0 - (lo / hi).powf_(k)) * (hi.powf_(3.0 - k) - lo.powf_(3.0 - k)) / (3.0 - k);
    let mut all: Vec<(f64, usize, u64)> = vec![];
    for (o, (i, ..)) in opened.iter().enumerate() {
        let want = seams[*i].area * d.deep * share(*i) / mean;
        let id = (*i as u64) << 24;
        let n = want.floor() as u64 + (uniform(id, "one more") < want.fract()) as u64;
        for j in 0..n.min(1 << 20) {
            let u = uniform(id + j, "size");
            all.push((lo * (1.0 - u * (1.0 - (lo / hi).powf_(k))).powf_(-1.0 / k), o, id + j));
        }
    }
    let wanted = all.len();
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
    all.truncate(d.most);
    let away = Pose { p: DVec3::new(0.0, 0.0, -2000.0), q: DQuat::IDENTITY };
    let bits = all
        .into_par_iter()
        .filter_map(|(across, o, id)| {
            let (i, opens, ..) = opened[o];
            let s = &seams[i];
            let u = |k: &str| uniform(id, k);
            let (x, r) = (s.normal.any_orthonormal_vector(), (s.area / std::f64::consts::PI).sqrt() * 1.6);
            let y = s.normal.cross(x);
            let (a, b) = (piece(s.a), piece(s.b));
            let spot = (0..12)
                .map(|t| {
                    let v = |k: &str| 2.0 * uniform(id ^ (t + 1) << 56, k) - 1.0;
                    s.center + (x * v("x") + y * v("y")) * r
                })
                .find(|p| a.holds(*p - s.normal * 0.01) && b.holds(*p + s.normal * 0.01))
                .unwrap_or(s.center);
            // Some hang on for a moment.
            let born = opens + (u("late").powi_(2) * 0.3 / span) as usize;
            if born + 1 >= frames {
                return None;
            }
            let at = |k: usize| (pose(s.a, k).point(spot) + pose(s.b, k).point(spot)) / 2.0;
            let mut p = at(born);
            if p.z < -500.0 || at(born - 1).z < -500.0 {
                return None;
            }
            let mut v = (p - at(born - 1)) / span + (DVec3::new(u("vx"), u("vy"), u("vz")) - 0.5) * 2.5;
            let axis = (DVec3::new(u("ax"), u("ay"), u("az")) - 0.5).normalize_or(DVec3::X);
            let mut spin = (1.0 + 5.0 * u("spin")) / across.max(0.15).sqrt();
            let mut q = DQuat::from_axis_angle(
                (DVec3::new(u("bx"), u("by"), u("bz")) - 0.5).normalize_or(DVec3::Y),
                6.0 * u("turn"),
            );
            // Slabs shed strips; the rest are lumps.
            let long = if across > 0.15 && u("strip") < 0.35 {
                DVec3::new(1.0, 0.28, 0.16)
            } else {
                DVec3::new(1.0, 0.55 + 0.4 * u("wide"), 0.35 + 0.4 * u("thick"))
            };
            let half = long * across / 2.0;
            let mut solid = Solid::block(-half, half);
            for c in 0..4u64 {
                let g = |k: &str| uniform(id ^ (c + 1) << 57, k) - 0.5;
                let n = (DVec3::new(g("nx"), g("ny"), g("nz")) / long).normalize_or(DVec3::X);
                let reach = solid.points().map(|p| n.dot(p)).fold(0.0, f64::max);
                if let Some(cut) = solid.cut(n, reach * (0.55 + 0.35 * u("deep")), Some(0)) {
                    solid = cut;
                }
            }
            for s in &mut solid.sides {
                s.neighbor = Some(0);
            }
            let low = half.z;
            let mut poses = vec![away; born - 1];
            // So that it does not streak in from below.
            poses.push(Pose { p, q });
            const STEPS: usize = 4;
            let dt = span / STEPS as f64;
            let mut rests = false;
            while poses.len() < frames {
                poses.push(Pose { p, q });
                if rests {
                    continue;
                }
                for _ in 0..STEPS {
                    let was = p;
                    v.z -= 9.81 * dt;
                    v *= 1.0 - (0.0006 * v.length() / across * dt).min(0.5);
                    p += v * dt;
                    q = (DQuat::from_axis_angle(axis, spin * dt) * q).normalize();
                    let ground = floor
                        .iter()
                        .filter_map(|f| top(f, p))
                        .filter(|z| *z < was.z + 0.05)
                        .fold(f64::NEG_INFINITY, f64::max);
                    if p.z < ground + low {
                        p.z = ground + low;
                        v = DVec3::new(v.x * 0.45, v.y * 0.45, -v.z * 0.22);
                        spin *= 0.4;
                        if v.length() < 0.5 {
                            rests = true;
                            break;
                        }
                    }
                }
            }
            Some(Bit { joint: i, across, solid, poses })
        })
        .collect();
    (bits, wanted)
}

/// How high a solid reaches straight above or below `p`.
fn top(s: &Solid, p: DVec3) -> Option<f64> {
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for f in &s.sides {
        let (d, n) = (f.normal.dot(f.points[0] - DVec3::new(p.x, p.y, 0.0)), f.normal.z);
        if n > 1e-9 {
            hi = hi.min(d / n);
        } else if n < -1e-9 {
            lo = lo.max(d / n);
        } else if d < 0.0 {
            return None;
        }
    }
    (lo < hi).then_some(hi)
}

/// Points, triangles, and the color of each point.
pub type Mesh = (Vec<DVec3>, Vec<[u32; 3]>, Vec<[f32; 3]>);

/// Noise, -1 to 1 in each direction, about one swell per unit.
fn swirl(p: DVec3, k: u64) -> DVec3 {
    // Hashing a name costs far more than all the rest, and this runs many times a point.
    static NAMES: std::sync::LazyLock<[u64; 3]> = std::sync::LazyLock::new(|| ["x", "y", "z"].map(hash_name));
    let names = *NAMES;
    let b = low3(p);
    let f = p - b;
    let f = f * f * (3.0 - 2.0 * f);
    (0..8u64)
        .map(|c| {
            let o = DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64);
            let i = (b + o).to_array().map(|x| x as i64 as u64 & 0xfffff);
            let id = i[0] | i[1] << 20 | i[2] << 40 ^ k << 60;
            (DVec3::from_array(names.map(|n| uniform_by(id, n))) * 2.0 - 1.0)
                * (DVec3::ONE - (o - f).abs()).element_product()
        })
        .sum()
}

/// Where a point of a cut goes. It depends on nothing but the place, so that both sides of a cut, and all that meet
/// there, still fit. The old surface of `part` stays as it was: nothing moves through it, and relief grows with depth
/// below it.
pub fn roughen(part: &Solid, p: DVec3, rough: f64) -> DVec3 {
    let mut d = (swirl(p / 0.45, 1) + swirl(p / 0.2, 2) * 0.45) * rough * 1.4;
    for s in &part.sides {
        let depth = s.normal.dot(s.points[0] - p).max(0.0);
        let out = s.normal.dot(d);
        d -= s.normal * out * (1.0 - (depth / (3.0 * rough)).min(1.0));
    }
    // Two old faces that do not meet at a right angle undo each other's work a little.
    for s in &part.sides {
        let room = s.normal.dot(s.points[0] - p).max(0.0);
        let out = s.normal.dot(d);
        if out > room {
            d -= s.normal * (out - room);
        }
    }
    for s in &part.sides {
        if s.normal.dot(s.points[0] - p).abs() < 1e-6 {
            d -= s.normal * s.normal.dot(d);
        }
    }
    if part.sides.iter().filter(|s| s.normal.dot(s.points[0] - p).abs() < 1e-6).count() > 1 {
        d = DVec3::ZERO;
    }
    p + d
}

/// A piece as it is drawn: flat where the part was, rough and tinted by `inside` where it was cut.
pub fn skin(piece: &Solid, part: &Solid, rough: f64, inside: [f32; 3]) -> Mesh {
    let (mut points, mut triangles, mut colors): Mesh = Default::default();
    const STEP: f64 = 0.2;
    for s in &piece.sides {
        let cut = s.neighbor.is_some();
        let base = points.len() as u32;
        if rough <= 0.0 {
            points.extend(&s.points);
            colors.resize(points.len(), if cut { inside } else { [1.0; 3] });
            triangles.extend((1..s.points.len() as u32 - 1).map(|k| [base, base + k, base + k + 1]));
            continue;
        }
        let mut rim: Vec<DVec3> = vec![];
        for (k, a) in s.points.iter().enumerate() {
            let b = s.points[(k + 1) % s.points.len()];
            let n = (a.distance(b) / STEP).ceil().clamp(1.0, 24.0);
            // Counted from the same end on both sides of the edge, to the last digit.
            let back = b.to_array().partial_cmp(&a.to_array()) == Some(std::cmp::Ordering::Less);
            rim.extend((0..n as usize).map(|i| {
                if i == 0 {
                    *a
                } else if back {
                    b + (*a - b) * ((n - i as f64) / n)
                } else {
                    *a + (b - *a) * (i as f64 / n)
                }
            }));
        }
        let middle = s.points.iter().sum::<DVec3>() / s.points.len() as f64;
        let reach = s.points.iter().map(|p| p.distance(middle)).fold(0.0, f64::max);
        let rings = if cut { (reach / (1.5 * STEP)).ceil().clamp(1.0, 6.0) as usize } else { 1 };
        let n = rim.len() as u32;
        for r in 0..rings {
            let k = 1.0 - r as f64 / rings as f64;
            points.extend(rim.iter().map(|p| roughen(part, middle + (*p - middle) * k, rough)));
        }
        points.push(roughen(part, middle, rough));
        // Gravel shows in a fresh break: light and dark spots.
        colors.extend(points[base as usize..].iter().map(|p| {
            if cut {
                let g = 1.0 + 0.28 * swirl(*p / 0.11, 5).x as f32 + 0.15 * swirl(*p / 0.5, 6).x as f32;
                inside.map(|c| c * g)
            } else {
                [1.0; 3]
            }
        }));
        for r in 0..rings as u32 {
            for i in 0..n {
                let (a, b) = (base + r * n + i, base + r * n + (i + 1) % n);
                if r + 1 == rings as u32 {
                    triangles.push([a, b, base + rings as u32 * n]);
                } else {
                    triangles.extend([[a, b, b + n], [a, b + n, a + n]]);
                }
            }
        }
    }
    (points, triangles, colors)
}

/// Ends of torn bars standing out of a face. While the joint is shut they are inside the other piece.
pub fn stubs(mesh: &mut Mesh, me: &Solid, other: &Solid, s: &Seam, out: DVec3, id: u64) {
    let (x, r) = (s.normal.any_orthonormal_vector(), (s.area / std::f64::consts::PI).sqrt());
    let y = s.normal.cross(x);
    for k in 0..((s.area.sqrt() / 0.25) as u64).clamp(1, 6) {
        let u = |n: &str| uniform(id ^ (k + 1) << 50, n);
        // Bars tear on one side or the other.
        if u("side") < 0.5 {
            continue;
        }
        let p = s.center + (x * (2.0 * u("x") - 1.0) + y * (2.0 * u("y") - 1.0)) * r;
        let mut long = 0.08 + 0.4 * u("long").powi_(2);
        if !me.holds(p - out * 0.08) {
            continue;
        }
        while long > 0.05 && !other.holds(p + out * long) {
            long *= 0.7;
        }
        if long <= 0.05 {
            continue;
        }
        let bend = (x * (u("bx") - 0.5) + y * (u("by") - 0.5)) * long * 0.7;
        let tip = if other.holds(p + out * long + bend) { p + out * long + bend } else { p + out * long };
        let thick = 0.011;
        let base = mesh.0.len() as u32;
        for at in [p - out * 0.08, (p + out * long * 0.5) + (tip - p - out * long) * 0.2, tip] {
            mesh.0.extend([x + y, y - x, -x - y, x - y].map(|c| at + c * thick));
        }
        mesh.2.resize(mesh.0.len(), [0.30, 0.17, 0.11]);
        // Seen from outside whichever way the bar points.
        let turn = x.cross(y).dot(out) > 0.0;
        let mut add = |t: [u32; 3]| mesh.1.push(if turn { t } else { [t[0], t[2], t[1]] });
        for ring in 0..2 {
            for i in 0..4 {
                let (a, b) = (base + ring * 4 + i, base + ring * 4 + (i + 1) % 4);
                add([a, b, b + 4]);
                add([a, b + 4, a + 4]);
            }
        }
        add([base + 8, base + 9, base + 10]);
        add([base + 8, base + 10, base + 11]);
        add([base, base + 2, base + 1]);
        add([base, base + 3, base + 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use stoked_sim::solid::break_up;
    fn wall() -> Solid {
        Solid::block(DVec3::new(20.0, 1.0, 10.0), DVec3::new(26.0, 1.3, 14.0))
    }
    /// The same number to the last bit as with every name hashed anew.
    #[test]
    fn swirl_is_what_its_names_say() {
        let slow = |p: DVec3, k: u64| -> DVec3 {
            let (b, f) = (p.floor(), p - p.floor());
            let f = f * f * (3.0 - 2.0 * f);
            (0..8u64)
                .map(|c| {
                    let o = DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64);
                    let i = (b + o).to_array().map(|x| x as i64 as u64 & 0xfffff);
                    let id = i[0] | i[1] << 20 | i[2] << 40 ^ k << 60;
                    (DVec3::new(uniform(id, "x"), uniform(id, "y"), uniform(id, "z")) * 2.0 - 1.0)
                        * (DVec3::ONE - (o - f).abs()).element_product()
                })
                .sum()
        };
        let at: Vec<DVec3> = (0..20_000)
            .map(|i| DVec3::new(uniform(i, "a"), uniform(i, "b"), uniform(i, "c")) * 400.0 - 200.0)
            .collect();
        let time = |f: &dyn Fn(DVec3, u64) -> DVec3| {
            let t = std::time::Instant::now();
            let v: Vec<_> =
                at.iter().enumerate().map(|(i, p)| f(*p, i as u64 % 7).to_array().map(f64::to_bits)).collect();
            (v, t.elapsed().as_secs_f64())
        };
        let ((a, old), (b, new)) = (time(&slow), time(&swirl));
        println!("20000 points: names hashed anew {:.1} ms, once {:.1} ms", old * 1e3, new * 1e3);
        assert!(a == b);
    }
    #[test]
    fn rough_faces_close_and_leave_the_old_surface_alone() {
        let (part, rough) = (wall(), 0.05);
        let (pieces, _) = break_up(std::slice::from_ref(&part), 1.2, 3, 0.5);
        let (mut sum, mut moved) = (0.0, 0.0f64);
        for p in &pieces {
            let (points, triangles, colors) = skin(&p.solid, &part, rough, [0.5; 3]);
            assert_eq!(points.len(), colors.len());
            let key = |i: u32| (points[i as usize] * 1e6).round().to_array().map(|x| x as i64);
            let mut edges: HashMap<_, i32> = HashMap::new();
            for t in &triangles {
                for k in 0..3 {
                    let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                    if a != b {
                        *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
                    }
                }
                let [a, b, c] = t.map(|i| points[i as usize] - part.sides[0].points[0]);
                sum += a.dot(b.cross(c)) / 6.0;
            }
            assert!(edges.values().all(|n| *n == 0), "a hole in the skin");
            for q in &points {
                for s in &part.sides {
                    assert!(s.normal.dot(*q - s.points[0]) < 1e-6, "sticks out of the wall");
                }
            }
            for s in &p.solid.sides {
                for q in &s.points {
                    moved = moved.max(roughen(&part, *q, rough).distance(*q));
                }
            }
        }
        // What one side of a cut gains the other loses.
        assert!((sum / 7.2 - 1.0).abs() < 5e-3, "{sum}");
        assert!(moved > 0.02, "{moved}");
    }
    #[test]
    fn bits_start_when_the_joint_opens_move_with_it_and_stay_above_ground() {
        let (a, b) = (
            Solid::block(DVec3::new(0.0, 0.0, 5.0), DVec3::new(1.0, 1.0, 6.0)),
            Solid::block(DVec3::new(1.0, 0.0, 5.0), DVec3::new(2.0, 1.0, 6.0)),
        );
        let seams = [Seam {
            a: 0,
            b: 1,
            center: DVec3::new(1.0, 0.5, 5.5),
            normal: DVec3::X,
            area: 1.0,
            times: 1.0,
            steel: 0.0,
        }];
        // Broken in frame 3, shut until 10, then the right one leaves at 2 m/s.
        let pose = |i: u32, k: usize| Pose {
            p: DVec3::X * if i == 1 { 2.0 / 24.0 * k.saturating_sub(9) as f64 } else { 0.0 },
            q: DQuat::IDENTITY,
        };
        let mut events = vec![Event {
            frame: 4,
            what: Break { bond: 0, p: [1.0, 0.5, 5.5], v: [0.0; 3], area: 1.0 },
            gas: 0.0,
            energy: 0.0,
        }];
        let opened = openings(&events, &seams, 1, 0.03, &pose, 72);
        assert_eq!((opened.len(), opened[0].1), (1, 10));
        let floor = [Solid::block(DVec3::new(-50.0, -50.0, -1.0), DVec3::new(50.0, 50.0, 0.5))];
        let d = Debris { most: 300, size: sizes(), deep: 0.5, gap: 0.03 };
        let (bits, wanted) = bits(
            &d,
            &seams,
            &opened,
            &|_| 1.0,
            &|i| if i == 0 { a.clone() } else { b.clone() },
            &pose,
            &floor,
            72,
            1.0 / 24.0,
        );
        assert!(wanted > 300 && bits.len() > 250, "{wanted} {}", bits.len());
        for b in &bits {
            assert_eq!(b.poses.len(), 72);
            assert!(
                b.poses[..9].iter().all(|p| p.p.z < -500.0) && b.poses[71].p.z > 0.5 && b.poses[71].p.z < 1.5,
                "{:?}",
                b.poses[71]
            );
        }
        let near = |x: f64| bits.iter().filter(|b| b.across > x).count();
        assert!(near(0.12) > 3 * near(0.24), "{} {}", near(0.12), near(0.24));
        dust(&mut events, &seams, &opened, 1, 1.0 / 24.0);
        assert!(events[0].frame == 11 && (events.iter().map(|e| e.what.area).sum::<f32>() - 1.0).abs() < 1e-5);
    }
    /// Floors `gap` apart, each of many tiles; `at` says where a tile of floor `k` is in every frame.
    fn floors(gap: f64, at: impl Fn(usize, DVec3) -> Vec<Pose>) -> Vec<Rubble> {
        let mut all = vec![];
        for k in 0..8 {
            for x in 0..10 {
                for y in 0..10 {
                    let c = DVec3::new(x as f64 * 2.0, y as f64 * 2.0, k as f64 * gap);
                    let points = (0..125)
                        .map(|i| {
                            c + DVec3::new(
                                (i % 5) as f64 * 0.4 - 0.8,
                                (i / 5 % 5) as f64 * 0.4 - 0.8,
                                (i / 25) as f64 * 0.08 - 0.16,
                            )
                        })
                        .collect();
                    all.push(Rubble { volume: 2.0 * 2.0 * 0.4, center: c, points, poses: at(k, c) });
                }
            }
        }
        all
    }
    #[test]
    fn floors_that_close_up_press_the_air_out() {
        // Eight floors 3.4 m apart sink until they are 0.8 m apart: seven gaps of 400 m2 lose 2.6 m each.
        let all = floors(3.4, |k, _| {
            (0..40)
                .map(|f| Pose { p: DVec3::new(0.0, 0.0, -2.6 * k as f64 * f as f64 / 39.0), q: DQuat::IDENTITY })
                .collect()
        });
        let out = pressed(&all, &|_| true, 40);
        let (sum, real) = (out.iter().map(|x| x.2).sum::<f64>(), 7.0 * 400.0 * 2.6);
        println!("{sum:.0} m3, by hand {real:.0}");
        assert!((sum / real - 1.0).abs() < 0.35, "{sum} against {real}");
    }
    #[test]
    fn falling_turning_and_flying_apart_press_nothing_out() {
        let turn = |f: usize| DQuat::from_rotation_y(f as f64 * 0.012);
        let whole = floors(3.4, |_, _| {
            (0..40).map(|f| Pose { p: DVec3::new(f as f64 * 0.13, 0.0, -0.01 * (f * f) as f64), q: turn(f) }).collect()
        });
        let apart = floors(3.4, |_, c| {
            (0..40).map(|f| Pose { p: (c - DVec3::splat(9.0)) * (f as f64 * 0.05), q: DQuat::IDENTITY }).collect()
        });
        for (what, all) in [("falling", whole), ("flying apart", apart)] {
            let sum = pressed(&all, &|_| true, 40).iter().map(|x| x.2).sum::<f64>();
            println!("{what}: {sum:.1} m3");
            assert!(sum < 80.0, "{what}: {sum}");
        }
    }
}
