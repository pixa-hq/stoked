//! Drawn things that bend with the pieces under them. A frame that sags does not move as stiff blocks: floors slope
//! while the bars between them stay upright. Each point of a skin follows the pieces nearest to it, the nearer the
//! more, so it stays whole while they shift a little; a part stretched too far lets go and rides on one piece from then
//! on.
use crate::steps::gone;
use glam::DVec3;
use rayon::prelude::*;
use std::collections::HashMap;
use stoked_core::math::Same;
use stoked_core::{
    DQuat,
    scene::{Object, Pose},
};
use stoked_sim::solid::Solid;

const NEAR: usize = 4;

/// Bend `o` along with `pieces`, whose `poses` start at rest. `tear`: stretch at which a part lets go, 0.3 for 30%.
pub fn bend(o: &mut Object, pieces: &[&Solid], poses: &[Vec<Pose>], tear: f64) {
    let rest: Vec<DVec3> = o.points.iter().map(|p| o.poses[0].point(*p)).collect();
    let middles: Vec<DVec3> = pieces.iter().map(|s| s.mass().center).collect();
    let far = |s: &Solid, p: DVec3| {
        s.sides.iter().map(|f| (p - f.points[0]).dot(f.normal)).fold(f64::NEG_INFINITY, f64::max).max(0.0)
    };
    let ties: Vec<Vec<(usize, f64)>> = rest
        .par_iter()
        .map(|p| {
            let mut near: Vec<(usize, f64)> = pieces.iter().enumerate().map(|(i, s)| (i, far(s, *p))).collect();
            let order = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
            if near.len() > NEAR {
                near.select_nth_unstable_by(NEAR, order);
                near.truncate(NEAR);
            }
            near.sort_unstable_by(order);
            for n in &mut near {
                n.1 = (n.1 + 0.02).powi_(-2);
            }
            let sum: f64 = near.iter().map(|n| n.1).sum();
            for n in &mut near {
                n.1 /= sum;
            }
            near
        })
        .collect();
    // Parts: triangles that share a corner, also where the mesh has it twice.
    let mut root: Vec<usize> = (0..rest.len()).collect();
    fn top(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut seen: HashMap<[i64; 3], usize> = HashMap::new();
    for (i, p) in rest.iter().enumerate() {
        let k = *seen.entry((*p * 2000.0).round().to_array().map(|x| x as i64)).or_insert(i);
        let (a, b) = (top(&mut root, i), top(&mut root, k));
        root[a.max(b)] = a.min(b);
    }
    for t in &o.triangles {
        for k in 1..3 {
            let (a, b) = (top(&mut root, t[0] as usize), top(&mut root, t[k] as usize));
            root[a.max(b)] = a.min(b);
        }
    }
    let mut parts: HashMap<usize, (Vec<usize>, Vec<[usize; 2]>)> = HashMap::new();
    for i in 0..rest.len() {
        let r = top(&mut root, i);
        parts.entry(r).or_default().0.push(i);
    }
    for t in &o.triangles {
        let r = top(&mut root, t[0] as usize);
        for k in 0..3 {
            parts.get_mut(&r).unwrap().1.push([t[k] as usize, t[(k + 1) % 3] as usize]);
        }
    }
    let frames = poses.first().map_or(1, Vec::len);
    let parts: Vec<_> = parts.into_values().collect();
    let bent: Vec<Vec<Vec<DVec3>>> = parts
        .par_iter()
        .map(|(mine, edges)| {
            let slot: HashMap<usize, usize> = mine.iter().enumerate().map(|(k, i)| (*i, k)).collect();
            let edges: Vec<[usize; 2]> = edges.iter().map(|e| e.map(|i| slot[&i])).collect();
            let long: Vec<f64> = edges.iter().map(|[a, b]| rest[mine[*a]].distance(rest[mine[*b]])).collect();
            let blend = |f: usize| -> Vec<DVec3> {
                mine.iter().map(|i| ties[*i].iter().map(|(k, w)| poses[*k][f].point(rest[*i]) * *w).sum()).collect()
            };
            let mut held: Vec<usize> =
                mine.iter().flat_map(|i| ties[*i].iter().filter(|t| t.1 > 0.05).map(|t| t.0)).collect();
            held.sort_unstable();
            held.dedup();
            let mut out: Vec<Vec<DVec3>> = vec![blend(0)];
            let mut loose: Option<(usize, Vec<DVec3>)> = None;
            for f in 1..frames {
                if loose.is_none() {
                    let now = blend(f);
                    // Short edges bend sharply without anything being torn, so a few centimeters are always allowed.
                    // What hung on a piece that was blown away has lost its hold, too.
                    let torn = held.iter().any(|k| gone(&poses[*k][f], middles[*k]))
                        || edges
                            .iter()
                            .zip(&long)
                            .any(|([a, b], l)| (now[*a].distance(now[*b]) - l).abs() > tear * l + 0.05);
                    if !torn {
                        out.push(now);
                        continue;
                    }
                    let mut pull: HashMap<usize, f64> = HashMap::new();
                    for i in mine {
                        for (k, w) in &ties[*i] {
                            *pull.entry(*k).or_default() += w;
                        }
                    }
                    let mut pull: Vec<_> = pull.into_iter().collect();
                    pull.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    let on = pull.iter().find(|p| !gone(&poses[p.0][f], middles[p.0])).or(pull.first()).unwrap().0;
                    loose = Some((on, out[f - 1].iter().map(|p| poses[on][f - 1].local(*p)).collect()));
                }
                let (on, local) = loose.as_ref().unwrap();
                out.push(local.iter().map(|p| poses[*on][f].point(*p)).collect());
            }
            out
        })
        .collect();
    let mut shapes = vec![vec![[0f32; 3]; rest.len()]; frames];
    for ((mine, _), bent) in parts.iter().zip(&bent) {
        for (f, now) in bent.iter().enumerate() {
            for (i, p) in mine.iter().zip(now) {
                shapes[f][*i] = p.as_vec3().to_array();
            }
        }
    }
    (o.points, o.poses, o.shapes, o.ghost) = (rest, vec![Pose { p: DVec3::ZERO, q: DQuat::IDENTITY }], shapes, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cube(z: f64) -> Solid {
        let p: Vec<DVec3> =
            (0..8).map(|i| DVec3::new((i & 1) as f64, (i >> 1 & 1) as f64, z + (i >> 2) as f64)).collect();
        let t: Vec<[u32; 3]> = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
            .iter()
            .flat_map(|q: &[u32; 4]| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        Solid::from_mesh(&p, &t).unwrap()
    }
    /// A strip from one block to the next: it slants when the upper one slides, and lets go when it is carried off.
    #[test]
    fn a_strip_bends_between_two_blocks_and_then_tears() {
        let (a, b) = (cube(0.0), cube(3.0));
        let points: Vec<DVec3> =
            (0..=8).flat_map(|k| [0.0, 0.1].map(|x| DVec3::new(x, 0.0, 0.5 + 3.0 * k as f64 / 8.0))).collect();
        let triangles =
            (0..8u32).flat_map(|k| [[2 * k, 2 * k + 1, 2 * k + 2], [2 * k + 1, 2 * k + 3, 2 * k + 2]]).collect();
        let at = |x: f64| Pose { p: DVec3::new(x, 0.0, 0.0), q: DQuat::IDENTITY };
        let mut o = Object {
            path: "/s".into(),
            material: "m".into(),
            points,
            triangles,
            colors: vec![],
            poses: vec![at(0.0)],
            spin: None,
            ghost: false,
            bvh: Default::default(),
            offset_frames: 0.0,
            shapes: vec![],
        };
        bend(&mut o, &[&a, &b], &[vec![at(0.0); 4], vec![at(0.0), at(0.2), at(9.0), at(9.0)]], 0.3);
        let x = |f: usize, k: usize| o.shapes[f][2 * k][0];
        assert_eq!((x(1, 0), o.shapes.len()), (o.shapes[1][0][0], 4));
        assert!(x(1, 0).abs() < 0.01 && (x(1, 4) - 0.1).abs() < 0.01 && (x(1, 8) - 0.2).abs() < 0.01);
        // Torn: the whole strip keeps its last shape on one of the two.
        assert!((x(2, 8) - x(2, 0) - 0.2).abs() < 0.02 && x(3, 0) == x(2, 0));
    }
}
