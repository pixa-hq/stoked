//! What already cuts into something else in the first frame, before any solver runs. A solver cannot cure that: cloth
//! that begins on both sides of a wall has contacts that hold the wrong side, and pieces that share space weigh twice
//! there and are joined through it.
use crate::steps::group;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use stoked_core::{
    DVec3,
    scene::{Bvh, Object},
};
use stoked_sim::solid::{Solid, overlaps};

/// Less than this, in meters, is touching. Things that lie against each other touch.
const LEAST: f64 = 2e-4;

/// Two things that cross: how deep, and where that is.
struct Pair {
    names: [String; 2],
    deep: f64,
    at: DVec3,
}

/// Alike names together, the deepest first: `{"between": ["/Set/Slab*", "/Set/Column*"], "pairs": 3, "deep_m": 0.12,
/// "worst": [..], "at": [x, y, z]}`.
fn told(pairs: Vec<Pair>) -> Vec<Value> {
    let mut kinds: BTreeMap<[String; 2], Vec<Pair>> = BTreeMap::new();
    for p in pairs {
        let mut k = p.names.clone().map(|n| group(&n));
        k.sort();
        kinds.entry(k).or_default().push(p);
    }
    let short = |x: f64| (x * 1e4).round() / 1e4;
    let mut out: Vec<(f64, Value)> = kinds.into_iter().map(|(k, v)| {
        let worst = v.iter().max_by(|a, b| a.deep.total_cmp(&b.deep)).expect("no kind is empty");
        (worst.deep, json!({"between": if v.len() == 1 { &worst.names } else { &k }, "pairs": v.len(), "deep_m": short(worst.deep), "worst": worst.names, "at": worst.at.to_array().map(short)}))
    }).collect();
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.into_iter().map(|x| x.1).collect()
}
/// One of `told` in words.
pub fn said(c: &Value) -> String {
    let n = c["pairs"].as_u64().unwrap_or(0);
    format!(
        "{} and {} share space in the first frame, {} m deep at {}{}",
        c["worst"][0].as_str().unwrap_or("?"),
        c["worst"][1].as_str().unwrap_or("?"),
        c["deep_m"],
        c["at"],
        if n > 1 {
            format!(
                " (the deepest of {n} such pairs of {} and {})",
                c["between"][0].as_str().unwrap_or("?"),
                c["between"][1].as_str().unwrap_or("?")
            )
        } else {
            String::new()
        }
    )
}

/// Objects of a rigid step, before they are cut. The last `fixed` never move, and how they lie in each other does not
/// matter.
pub fn rigid(names: &[&str], solids: &[&Solid], fixed: usize) -> Vec<Value> {
    let moving = solids.len() - fixed;
    told(
        overlaps(solids)
            .into_iter()
            .filter(|(s, _)| (s.a.min(s.b) as usize) < moving)
            .map(|(s, deep)| Pair { names: [s.a, s.b].map(|i| names[i as usize].to_string()), deep, at: s.center })
            .collect(),
    )
}

/// A mesh in the world, cut down to the part near something else.
struct Mesh {
    points: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    tree: Bvh,
    lo: DVec3,
    hi: DVec3,
    closed: bool,
}
impl Mesh {
    fn new(o: &Object, near: Option<[DVec3; 2]>) -> Option<Self> {
        let points: Vec<DVec3> = o.points.iter().map(|p| o.poses[0].point(*p)).collect();
        let mut sides: Vec<[u32; 2]> = o
            .triangles
            .iter()
            .flat_map(|t| {
                (0..3).map(move |k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    [a.min(b), a.max(b)]
                })
            })
            .collect();
        sides.par_sort_unstable();
        let closed = sides.chunk_by(|a, b| a == b).all(|c| c.len() == 2);
        // Closed ones stay whole: what lies inside is told by all their faces.
        let triangles: Vec<[u32; 3]> = match near {
            Some([lo, hi]) if !closed => o
                .triangles
                .iter()
                .copied()
                .filter(|t| {
                    let p = t.map(|i| points[i as usize]);
                    p[0].min(p[1]).min(p[2]).cmple(hi).all() && p[0].max(p[1]).max(p[2]).cmpge(lo).all()
                })
                .collect(),
            _ => o.triangles.clone(),
        };
        if triangles.is_empty() {
            return None;
        }
        sides.dedup();
        let (lo, hi) = points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        Some(Self { tree: Bvh::build(&points, &triangles), triangles, edges: sides, points, lo, hi, closed })
    }
    fn meets(&self, lo: DVec3, hi: DVec3) -> bool {
        self.lo.cmple(hi).all() && self.hi.cmpge(lo).all()
    }
    /// Where the line from `p` to `q` goes through the surface, as shares of its length.
    fn hits(&self, p: DVec3, q: DVec3) -> Vec<f64> {
        let (way, mut out, mut from) = (q - p, vec![], 0.0);
        let step = 1e-7 / way.length().max(1e-7);
        while out.len() < 1000 && from < 1.0 {
            let Some(h) = self.tree.segment(p + way * from, q) else { break };
            let t = from + h.t * (1.0 - from);
            out.push(t);
            from = t + step;
        }
        out
    }
    fn holds(&self, p: DVec3) -> bool {
        // Odd directions, so that lines seldom run along edges; most of them decide.
        let far = (self.hi - self.lo).length() * 2.0 + 1.0;
        self.closed
            && [
                DVec3::new(0.9341, 0.2917, 0.2059),
                DVec3::new(-0.2713, 0.8891, 0.3677),
                DVec3::new(0.1931, -0.3389, 0.9207),
            ]
            .iter()
            .filter(|w| self.hits(p, p + **w * far).len() % 2 == 1)
            .count()
                >= 2
    }
    /// How far an edge has come through this surface, and where. Lying on it or touching it does not count: on either
    /// side of the hit the edge must be clear of it.
    fn pierced(&self, p: DVec3, q: DVec3) -> Option<(f64, DVec3)> {
        if !self.meets(p.min(q), p.max(q)) {
            return None;
        }
        let hits = self.hits(p, q);
        if hits.is_empty() {
            return None;
        }
        let ends: Vec<f64> = std::iter::once(0.0).chain(hits.iter().copied()).chain([1.0]).collect();
        let (way, reach) = (q - p, (q - p).length());
        let clear: Vec<f64> = ends
            .windows(2)
            .map(|w| {
                if (w[1] - w[0]) * reach < LEAST {
                    0.0
                } else {
                    // The end of the edge itself is its deepest point as a rule; between two hits the middle is.
                    let at = |t: f64| self.tree.distance(p + way * t, reach).unwrap_or(reach);
                    let (a, b) = (w[0], w[1]);
                    at(0.5 * (a + b)).max(if a == 0.0 { at(0.0) } else { 0.0 }).max(if b == 1.0 {
                        at(1.0)
                    } else {
                        0.0
                    })
                }
            })
            .collect();
        // Past a corner of something closed the edge may only brush it: then neither side of the hit is inside.
        let inside = |i: usize| self.holds(p + way * (0.5 * (ends[i] + ends[i + 1])));
        (0..hits.len())
            .map(|i| (clear[i].min(clear[i + 1]), i))
            .filter(|x| x.0 > LEAST && (!self.closed || inside(x.1) != inside(x.1 + 1)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(deep, i)| (deep, p + way * hits[i]))
    }
    /// The same for the mesh and itself: here every edge lies on its own faces, so the planes of the others count.
    fn folded(&self) -> Option<(f64, DVec3)> {
        self.edges
            .par_iter()
            .filter_map(|e| {
                let [p, q] = e.map(|i| self.points[i as usize]);
                let (way, step, mut from) = (q - p, 1e-7 / (q - p).length().max(1e-7), 0.0);
                let mut best: Option<(f64, DVec3)> = None;
                for _ in 0..1000 {
                    let Some(h) = self.tree.segment(p + way * from, q) else { break };
                    let deep = (p - h.point).dot(h.normal).abs().min((q - h.point).dot(h.normal).abs());
                    if deep > LEAST
                        && !self.triangles[h.triangle as usize].iter().any(|v| e.contains(v))
                        && best.is_none_or(|b| deep > b.0)
                    {
                        best = Some((deep, h.point));
                    }
                    from += h.t * (1.0 - from) + step;
                    if from >= 1.0 {
                        break;
                    }
                }
                best
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }
}
fn deepest(a: &Mesh, b: &Mesh) -> Option<(f64, DVec3)> {
    a.edges
        .par_iter()
        .filter_map(|e| b.pierced(a.points[e[0] as usize], a.points[e[1] as usize]))
        .max_by(|x, y| x.0.total_cmp(&y.0))
}

/// Soft things (`soft`, by place in the scene) through each other, through themselves and through what they run into
/// (`on`). What is sewn may reach `sewn` meters through.
pub fn soft(objects: &[Object], soft: &[usize], on: &[usize], sewn: f64) -> Vec<Value> {
    let own: Vec<(usize, Mesh)> = soft.iter().filter_map(|i| Some((*i, Mesh::new(&objects[*i], None)?))).collect();
    if own.is_empty() {
        return vec![];
    }
    let (lo, hi) = own.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), m| (a.min(m.1.lo), b.max(m.1.hi)));
    let others: Vec<(usize, Mesh)> =
        on.iter().filter_map(|i| Some((*i, Mesh::new(&objects[*i], Some([lo, hi]))?))).collect();
    let mut out = vec![];
    let name = |i: usize| objects[i].path.clone();
    for (k, (i, a)) in own.iter().enumerate() {
        if let Some((deep, at)) = a.folded() {
            out.push(Pair { names: [name(*i), name(*i)], deep, at });
        }
        for (j, b, least) in
            own[k + 1..].iter().map(|(j, b)| (*j, b, sewn)).chain(others.iter().map(|(j, b)| (*j, b, 0.0)))
        {
            if !b.meets(a.lo, a.hi) {
                continue;
            }
            let hit = [deepest(a, b), deepest(b, a)].into_iter().flatten().max_by(|x, y| x.0.total_cmp(&y.0));
            // No edge goes through, but one may lie wholly inside the other.
            let within = |x: &Mesh, y: &Mesh| {
                let p = y.points[y.triangles[0][0] as usize];
                x.holds(p).then(|| (x.tree.distance(p, f64::MAX).unwrap_or(0.0), p)).filter(|h| h.0 > LEAST)
            };
            if let Some((deep, at)) = hit.or_else(|| within(b, a)).or_else(|| within(a, b)).filter(|h| h.0 > least) {
                out.push(Pair { names: [name(*i), name(j)], deep, at });
            }
        }
    }
    told(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::math::Same;
    fn mesh(path: &str, points: Vec<[f64; 3]>, triangles: Vec<[u32; 3]>) -> Object {
        serde_json::from_value(json!({"path": path, "material": "m", "points": points, "triangles": triangles, "poses": [{"p": [0, 0, 0], "q": [0, 0, 0, 1]}]})).unwrap()
    }
    fn block(path: &str, lo: [f64; 3], hi: [f64; 3]) -> Object {
        mesh(
            path,
            (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect(),
            vec![
                [0, 2, 3],
                [0, 3, 1],
                [4, 5, 7],
                [4, 7, 6],
                [0, 1, 5],
                [0, 5, 4],
                [2, 6, 7],
                [2, 7, 3],
                [0, 4, 6],
                [0, 6, 2],
                [1, 3, 7],
                [1, 7, 5],
            ],
        )
    }
    /// 10 by 10 cells over a square of 1 m; `up` gives the height.
    fn sheet(path: &str, up: impl Fn(f64, f64) -> f64) -> Object {
        mesh(
            path,
            (0..121)
                .map(|i| {
                    let (x, y) = ((i % 11) as f64 * 0.1, (i / 11) as f64 * 0.1);
                    [x, y, up(x, y)]
                })
                .collect(),
            (0..100u32)
                .flat_map(|k| {
                    let a = k / 10 * 11 + k % 10;
                    [[a, a + 1, a + 12], [a, a + 12, a + 11]]
                })
                .collect(),
        )
    }
    fn names(v: &[Value]) -> Vec<String> {
        v.iter().map(|c| format!("{} {}", c["worst"][0].as_str().unwrap(), c["worst"][1].as_str().unwrap())).collect()
    }

    #[test]
    fn cloth_through_a_block_is_named_and_cloth_that_lies_on_it_is_not() {
        for (what, z, crosses) in
            [("over it", 0.51, false), ("on it", 0.5, false), ("through it", 0.42, true), ("under it", -0.01, false)]
        {
            let all = [
                sheet("/Set/Flag", |_, _| z),
                block("/Set/Pole", [0.23, 0.31, 0.0], [0.61, 0.72, 0.5]),
                block("/Set/Far", [5.0; 3], [6.0; 3]),
            ];
            let v = soft(&all, &[0], &[1, 2], 0.0);
            assert_eq!(names(&v), if crosses { vec!["/Set/Flag /Set/Pole"] } else { vec![] }, "{what}: {v:?}");
        }
        // Narrower than a cell of the sheet, so that only edges of the block go through.
        let v = soft(
            &[sheet("/Set/Flag", |_, _| 0.42), block("/Set/Pin", [0.43, 0.41, 0.0], [0.46, 0.43, 0.5])],
            &[0],
            &[1],
            0.0,
        );
        assert!(
            names(&v) == ["/Set/Flag /Set/Pin"]
                && (v[0]["deep_m"].as_f64().unwrap() - 0.08).abs() < 1e-3
                && (v[0]["at"][2].as_f64().unwrap() - 0.42).abs() < 1e-3,
            "{v:?}"
        );
        assert!(
            said(&v[0]).starts_with("/Set/Flag and /Set/Pin share space in the first frame, 0.08 m deep at "),
            "{}",
            said(&v[0])
        );
        // Wholly inside: no edge goes through anything.
        let v = soft(&[sheet("/Set/Flag", |_, _| 0.42), block("/Set/Tomb", [-1.0; 3], [2.0; 3])], &[0], &[1], 0.0);
        assert_eq!(names(&v), ["/Set/Flag /Set/Tomb"]);
    }
    #[test]
    fn sheets_through_each_other_and_through_themselves_are_named() {
        let flat = || sheet("/Set/A", |_, _| 0.0);
        assert_eq!(
            names(&soft(&[flat(), sheet("/Set/B", |x, _| 0.21 * (x - 0.47))], &[0, 1], &[], 0.0)),
            ["/Set/A /Set/B"]
        );
        assert!(soft(&[flat(), sheet("/Set/B", |x, y| 0.01 + 0.03 * x * y)], &[0, 1], &[], 0.0).is_empty());
        // Sewn along a seam: their points there are the same, or nearly.
        assert!(soft(&[flat(), sheet("/Set/B", |x, _| 0.3 * x - 0.002)], &[0, 1], &[], 0.003).is_empty());
        assert!(
            soft(&[sheet("/Set/A", |x, y| 0.1 * (9.0 * x).sin_() * (7.0 * y).cos_())], &[0], &[], 0.0).is_empty(),
            "wavy, but not through itself"
        );
        // One corner pulled down through the middle of the sheet.
        let mut own = flat();
        own.points[0] = DVec3::new(0.52, 0.47, -0.2);
        own.points[1] = DVec3::new(0.55, 0.44, 0.2);
        let v = soft(&[own], &[0], &[], 0.0);
        assert_eq!(names(&v), ["/Set/A /Set/A"]);
    }
    #[test]
    fn solids_that_share_space_are_named_by_kind() {
        let s = |lo: [f64; 3], hi: [f64; 3]| Solid::block(lo.into(), hi.into());
        let (a, b, c, ground, under) = (
            s([0.0; 3], [1.0; 3]),
            s([1.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
            s([1.9, 0.0, 0.0], [3.0, 1.0, 1.0]),
            s([-9.0, -9.0, -1.0], [9.0, 9.0, 0.0]),
            s([-9.0, -9.0, -3.0], [9.0, 9.0, -0.5]),
        );
        let v = rigid(
            &["/Set/Slab.1", "/Set/Slab.2", "/Set/Slab.3", "/Set/Ground", "/Set/Rock"],
            &[&a, &b, &c, &ground, &under],
            2,
        );
        // Face to face is how a set is built; the ground and the rock never move.
        assert!(
            names(&v) == ["/Set/Slab.2 /Set/Slab.3"] && (v[0]["deep_m"].as_f64().unwrap() - 0.1).abs() < 1e-9,
            "{v:?}"
        );
        let v = rigid(
            &["/Set/Slab.1", "/Set/Slab.2", "/Set/Slab.3", "/Set/Ground"],
            &[&a, &b, &c, &s([-9.0, -9.0, -1.0], [9.0, 9.0, 0.02])],
            1,
        );
        assert!(v.len() == 2 && v[1]["between"] == json!(["/Set/Ground", "/Set/Slab*"]) && v[1]["pairs"] == 3, "{v:?}");
    }
}
