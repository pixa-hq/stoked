//! Which way the faces of a mesh look. What has an inside is solid there, so its faces must look out. In a set some
//! look in: after mirroring, or because it was built that way. Whoever then asks a face for the way out is told that
//! all the world is solid.
use crate::scene::Bvh;
use glam::DVec3;
use std::collections::BTreeMap;

/// The first of the group `i` belongs to, and whether `i` is wound the other way than that one.
fn root(up: &mut [(u32, bool)], i: u32) -> (u32, bool) {
    let (mut at, mut other) = (i, false);
    while up[at as usize].0 != at {
        let (next, flip) = up[at as usize];
        at = next;
        other ^= flip;
    }
    // The next one who asks finds it at once.
    let (mut k, mut left) = (i, other);
    while up[k as usize].0 != at {
        let (next, flip) = up[k as usize];
        up[k as usize] = (at, left);
        k = next;
        left ^= flip;
    }
    (at, other)
}

struct Shell {
    faces: Vec<u32>,
    lo: DVec3,
    hi: DVec3,
    /// Its faces as they are look in, more or less.
    inward: bool,
    /// Once all are wound like the first, they look in.
    first_inward: bool,
    tree: Option<Bvh>,
}

impl Shell {
    fn holds(&self, p: DVec3) -> bool {
        self.tree.as_ref().is_some_and(|t| t.holds(p))
    }
}

/// Turns every face of a closed part that looks into it, and says how many it turned. A hollow inside a part stays one:
/// its faces look into the hollow. Open parts stay as they are, for theirs may look either way, and so do parts that
/// enclose nothing.
pub fn turn_out(points: &[DVec3], triangles: &mut [[u32; 3]]) -> usize {
    let corner = |i: u32| points[i as usize];
    // Every edge, once for each face that has it.
    let mut edges: Vec<(u32, u32, u32, bool)> = triangles
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            (0..3).map(move |k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                (a.min(b), a.max(b), i as u32, a < b)
            })
        })
        .collect();
    edges.sort_unstable();
    let mut up: Vec<(u32, bool)> = (0..triangles.len() as u32).map(|i| (i, false)).collect();
    let mut open = vec![false; triangles.len()];
    for faces in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let pair = faces.len() == 2 && faces[0].0 != faces[0].1;
        if !pair {
            for f in faces {
                open[f.2 as usize] = true;
            }
        }
        for w in faces.windows(2) {
            let ((a, x), (b, y)) = (root(&mut up, w[0].2), root(&mut up, w[1].2));
            // Two faces wound alike run along their edge in opposite directions.
            let apart = x ^ y ^ (w[0].3 == w[1].3);
            if a != b {
                up[b as usize] = (a, apart);
            } else if apart && pair {
                open[a as usize] = true;
            }
        }
    }
    drop(edges);
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for i in 0..triangles.len() as u32 {
        groups.entry(root(&mut up, i).0).or_default().push(i);
    }
    let mut shells: Vec<Shell> = groups
        .into_values()
        .filter(|g| g.iter().all(|i| !open[*i as usize]))
        .filter_map(|faces| {
            let from = corner(triangles[faces[0] as usize][0]);
            let (mut lo, mut hi, mut own, mut alike) = (from, from, 0.0, 0.0);
            for i in &faces {
                let [a, b, c] = triangles[*i as usize].map(corner);
                for p in [a, b, c] {
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let v = (a - from).dot((b - from).cross(c - from));
                own += v;
                alike += if up[*i as usize].1 { -v } else { v };
            }
            (alike.abs() > 1e-9 * (hi - lo).length().powi(3)).then_some(Shell {
                faces,
                lo,
                hi,
                inward: own < 0.0,
                first_inward: alike < 0.0,
                tree: None,
            })
        })
        .collect();
    let fine = |s: &Shell| !s.inward && s.faces.iter().all(|i| up[*i as usize].1 == s.first_inward);
    if shells.iter().all(fine) {
        return 0;
    }
    // The outermost shell around each, itself if none is.
    let around: Vec<usize> = (0..shells.len())
        .map(|i| {
            let mut out = i;
            for k in 0..shells.len() {
                if k == i
                    || shells[k].lo.cmpgt(shells[i].lo).any()
                    || shells[k].hi.cmplt(shells[i].hi).any()
                    || (shells[k].hi - shells[k].lo).length() <= (shells[out].hi - shells[out].lo).length()
                {
                    continue;
                }
                if shells[k].tree.is_none() {
                    let t: Vec<[u32; 3]> = shells[k].faces.iter().map(|f| triangles[*f as usize]).collect();
                    shells[k].tree = Some(Bvh::build(points, &t));
                }
                let f = &shells[i].faces;
                if f.iter().step_by(f.len().div_ceil(8)).all(|f| shells[k].holds(corner(triangles[*f as usize][0]))) {
                    out = k;
                }
            }
            out
        })
        .collect();
    let mut turned = 0;
    for (s, a) in shells.iter().zip(around) {
        // What lies in a body keeps its way against that body: it is a hollow if it looks the other way.
        let inward = s.inward != shells[a].inward;
        for i in &s.faces {
            if up[*i as usize].1 ^ s.first_inward ^ inward {
                triangles[*i as usize].swap(1, 2);
                turned += 1;
            }
        }
    }
    turned
}

#[cfg(test)]
mod tests {
    use super::*;
    type Mesh = (Vec<DVec3>, Vec<[u32; 3]>);
    fn cube(half: f64, at: DVec3) -> Mesh {
        (
            (0..8)
                .map(|i| at + (DVec3::new((i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64) * 2.0 - 1.0) * half)
                .collect(),
            vec![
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
            ],
        )
    }
    fn turned(mut m: Mesh) -> Mesh {
        for t in &mut m.1 {
            t.swap(1, 2);
        }
        m
    }
    fn both(a: Mesh, b: Mesh) -> Mesh {
        let n = a.0.len() as u32;
        (
            a.0.into_iter().chain(b.0).collect(),
            a.1.into_iter().chain(b.1.into_iter().map(|t| t.map(|i| i + n))).collect(),
        )
    }
    fn volume(m: &Mesh) -> f64 {
        m.1.iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| m.0[k as usize]);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }
    /// How many were turned, and what is enclosed after.
    fn cured(mut m: Mesh) -> (usize, f64) {
        let n = turn_out(&m.0, &mut m.1);
        (n, volume(&m))
    }
    fn near(a: (usize, f64), b: (usize, f64)) {
        assert!(a.0 == b.0 && (a.1 - b.1).abs() < 1e-9, "{a:?}, not {b:?}");
    }

    #[test]
    fn what_looks_in_is_turned_and_nothing_else() {
        let (o, x) = (DVec3::ZERO, DVec3::X * 5.0);
        near(cured(cube(1.0, x)), (0, 8.0));
        near(cured(turned(cube(1.0, x))), (12, 8.0));
        // One face the wrong way, whichever it is, and all but one.
        for k in 0..12 {
            let mut m = cube(1.0, x);
            m.1[k].swap(1, 2);
            near(cured(m.clone()), (1, 8.0));
            near(cured(turned(m)), (11, 8.0));
        }
        // Two bodies in one object, one of them inside out.
        near(cured(both(cube(1.0, o), turned(cube(1.0, x)))), (12, 16.0));
        // Bodies that only overlap are no hollow in each other.
        near(cured(both(cube(1.0, o), turned(cube(0.5, DVec3::X * 0.9)))), (12, 9.0));
    }
    #[test]
    fn a_hollow_stays_hollow() {
        let tank = || both(cube(1.0, DVec3::ZERO), turned(cube(0.9, DVec3::ZERO)));
        let room = 8.0 - 8.0 * 0.729;
        near(cured(tank()), (0, room));
        near(cured(turned(tank())), (24, room));
        near(cured(both(turned(cube(0.5, DVec3::X * 9.0)), tank())), (12, room + 1.0));
    }
    #[test]
    fn what_has_no_inside_is_left_alone() {
        let lid_off = |m: Mesh| (m.0, m.1[..10].to_vec());
        for m in [
            lid_off(cube(1.0, DVec3::ZERO)),
            lid_off(turned(cube(1.0, DVec3::ZERO))),
            (cube(1.0, DVec3::ZERO).0, vec![[0, 1, 3], [0, 3, 1]]),
            (vec![], vec![]),
        ] {
            let mut t = m.1.clone();
            assert_eq!(turn_out(&m.0, &mut t), 0);
            assert_eq!(t, m.1);
        }
    }
}
