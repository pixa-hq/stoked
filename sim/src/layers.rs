//! Pieces in groups, groups in groups, and so on: what lets the stress solve in `rigid.metal` see a whole building at
//! once. A group moves as one rigid body, and the glue between two groups is again glue: one spring at its center of
//! stiffness, and a resistance to turning. Bonds only ever break, so a group stays as it is until it comes apart.
//! This side runs on the CPU, after bonds have broken: `update` forms the groups, and works out for each what undoes
//! the hold of its glue (`halve`). The kernels `halve`, `calm`, `leave`, `hand_up` and `calm_up` then sweep over the
//! layers in every round.
use std::sync::{Arc, Mutex};
use stoked_core::{DMat3, DVec3, wide::add_rows};

pub const NONE: u32 = u32::MAX;
/// Members a group aims for, and may have at most. With 8 to 24 a hard solve now and then found no end; with 32 none
/// did, in the four falls it was measured on (29 December 2026), and it takes the fewest rounds. The price: a group's W
/// takes 36 numbers for each pair of members, on the card some 5 KB for each piece.
const SIZE: usize = 32;
const MOST: usize = 48;

/// Glue between two nodes, or between one and the ground if `b` is NONE. `stiff`: force per length it gives way by, all
/// as shares of the material's modulus (area over length, m); `at`: where, m; `turn`: resistance to turning about `at`.
#[derive(Clone, Copy)]
pub struct Tie {
    pub a: u32,
    pub b: u32,
    pub stiff: f64,
    pub at: DVec3,
    pub turn: DMat3,
}

/// As the GPU sees it. A node is a piece or a group. `first` and `count`: where the members of the group it is in stand
/// in `kin`; `slot`: which of them it is; `undo`: where W of that group starts (see `halve`); `parent`: that group as a
/// node, or NONE; `arm`: from the parent's center, m.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Node {
    pub first: u32,
    pub count: u32,
    pub undo: u32,
    pub slot: u32,
    pub parent: u32,
    pub arm: [f32; 3],
}
/// A tie as one of its two groups sees it. `other`: the node at its far end; `arm`, `far`: from the centers of the two
/// to the tie, m; `turn`: xx yy zz xy xz yz.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Hold {
    pub other: u32,
    pub stiff: f32,
    pub arm: [f32; 3],
    pub far: [f32; 3],
    pub turn: [f32; 6],
}

/// Several ties added up: their stiffness, and its first and second moments over place. `tie` makes one tie of them
/// that holds two rigid groups alike.
#[derive(Clone, Copy)]
struct Sum {
    k: f64,
    kp: DVec3,
    kpp: DMat3,
    turn: DMat3,
}
fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}
impl Sum {
    const ZERO: Self = Self { k: 0.0, kp: DVec3::ZERO, kpp: DMat3::ZERO, turn: DMat3::ZERO };
    fn add(&mut self, t: &Tie) {
        self.k += t.stiff;
        self.kp += t.at * t.stiff;
        self.kpp += outer(t.at, t.at) * t.stiff;
        self.turn += t.turn;
    }
    fn tie(&self, a: u32, b: u32) -> Tie {
        let at = self.kp / self.k;
        let s = self.kpp - outer(at, at) * self.k;
        Tie { a, b, stiff: self.k, at, turn: DMat3::IDENTITY * (s.x_axis.x + s.y_axis.y + s.z_axis.z) - s + self.turn }
    }
}

/// Room in one long list of numbers, handed out by size: 36 numbers for each pair of members. What is given back goes
/// to the next group of that size.
#[derive(Default)]
struct Pool {
    free: Vec<Vec<u32>>,
    end: usize,
}
impl Pool {
    fn take(&mut self, count: usize) -> u32 {
        if self.free.len() <= count {
            self.free.resize(count + 1, vec![]);
        }
        self.free[count].pop().unwrap_or_else(|| {
            self.end += 36 * count * count;
            (self.end - 36 * count * count) as u32
        })
    }
    fn give(&mut self, count: usize, at: u32) {
        self.free[count].push(at);
    }
}

/// `undo`: where its W starts, NONE before it has one. `stale`: its glue changed, W has to be worked out again.
#[derive(Clone, Default)]
struct Group {
    members: Vec<u32>,
    undo: u32,
    stale: bool,
}

/// A group of groups, and what its W was worked out from.
struct Above {
    held: Arc<Held>,
    undo: u32,
}

#[derive(Default)]
pub struct Layers {
    home: Vec<DVec3>,
    fixed: Vec<bool>,
    bonds: Vec<Tie>,
    held: Vec<Vec<u32>>,
    alive: Vec<bool>,
    group: Vec<u32>,
    groups: Vec<Group>,
    spare: Vec<u32>,
    above: Vec<Above>,
    pool: Pool,
    /// First node and number of nodes of each layer. Node number `pieces` never moves: it is the ground.
    pub layers: Vec<(usize, usize)>,
    pub nodes: Vec<Node>,
    pub kin: Vec<u32>,
    pub starts: Vec<u32>,
    pub holds: Vec<Hold>,
    pub sag: Vec<f32>,
    /// Parts: pieces that hang together, by what can move; between two parts nothing acts. For the card: number of
    /// parts, number of blocks, two unused; the part of each piece; the pieces, part after part; for each block of up
    /// to 256 pieces of one part where it starts there and how many it has; for each part its first block, and the
    /// end.
    pub parts: Vec<u32>,
    /// Halves of inverses that changed: where they go, and their numbers.
    pub fresh: Vec<(u32, Vec<f32>)>,
}

/// Collect nodes without a group into groups of strongly tied ones. Scraps join a neighbor that has room. `on`: whether
/// a node takes part; `near`: calls back with each neighbor of a node and the stiffness between them; `wanted`: nodes
/// to start from. Ties of equal strength go by number, so that it repeats.
fn grow(
    on: impl Fn(usize) -> bool,
    near: impl Fn(usize, &mut dyn FnMut(u32, f64)),
    group: &mut [u32],
    groups: &mut Vec<Group>,
    spare: &mut Vec<u32>,
    wanted: &[u32],
) {
    let mut ties: Vec<(u32, f64)> = vec![];
    for &start in wanted {
        if group[start as usize] != NONE || !on(start as usize) {
            continue;
        }
        let g = spare.pop().unwrap_or_else(|| {
            groups.push(Group::default());
            groups.len() as u32 - 1
        });
        let (mut members, mut last) = (vec![start], start);
        group[start as usize] = g;
        ties.clear();
        loop {
            if members.len() == SIZE {
                break;
            }
            near(last as usize, &mut |o, k| {
                if group[o as usize] == NONE {
                    if let Some(t) = ties.iter_mut().find(|t| t.0 == o) {
                        t.1 += k;
                    } else {
                        ties.push((o, k));
                    }
                }
            });
            let Some(best) =
                (0..ties.len()).max_by(|a, b| ties[*a].1.total_cmp(&ties[*b].1).then(ties[*b].0.cmp(&ties[*a].0)))
            else {
                break;
            };
            last = ties.swap_remove(best).0;
            group[last as usize] = g;
            members.push(last);
        }
        if members.len() <= SIZE / 3 {
            ties.clear();
            for m in &members {
                near(*m as usize, &mut |o, k| {
                    let o = group[o as usize];
                    if o != NONE && o != g && groups[o as usize].members.len() + members.len() <= MOST {
                        if let Some(t) = ties.iter_mut().find(|t| t.0 == o) {
                            t.1 += k;
                        } else {
                            ties.push((o, k));
                        }
                    }
                });
            }
            if let Some((to, _)) = ties.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))) {
                for m in &members {
                    group[*m as usize] = *to;
                }
                let to = &mut groups[*to as usize];
                to.members.extend(members);
                to.stale = true;
                spare.push(g);
                continue;
            }
        }
        groups[g as usize] = Group { members, undo: NONE, stale: true };
    }
}

stoked_core::wide! {
    /// Of a symmetric `m` with `n` rows, in its place: W, the inverse of Lt, where m = L Lt. Both from Lt, whole rows at a time, four rows in one go; each number is the same sum in the same order as one by one.
    /// No pivot may sink into what 64 bits cannot tell from nothing.
    fn undo(m: &mut [f64], n: usize) {
        let mut l = vec![0.0f64; n * n]; for i in 0..n { for j in 0..=i { l[j * n + i] = m[i * n + j]; } }
        let mut d = vec![0.0f64; n];
        for j in 0..n {
            let (above, row) = l.split_at_mut(j * n); let row = &mut row[j..n]; let d = &mut d[j..]; d.fill(0.0);
            let mut fours = above.chunks_exact(4 * n);
            for up in &mut fours { add_rows(d, up, n, j, &[up[j], up[n + j], up[2 * n + j], up[3 * n + j]]); }
            for up in fours.remainder().chunks(n) { add_rows(d, up, n, j, &[up[j]]); }
            let pivot = (row[0] - d[0]).max(1e-12 * row[0]).sqrt();
            row[0] = pivot; for (x, d) in row.iter_mut().zip(d.iter()).skip(1) { *x = (*x - d) / pivot; }
        }
        // Lt W = 1, from the bottom up. Row k of W begins at its place k, so of each four rows the first few places go one by one.
        m.fill(0.0);
        for i in (0..n).rev() {
            let (row, below) = m[i * n..].split_at_mut(n); let f = &l[i * n..][..n]; d[i..].fill(0.0);
            let mut k = i + 1;
            while k + 4 <= n {
                let w = &below[(k - i - 1) * n..];
                for q in k..k + 4 { add_rows(&mut d[q..k + 4], &w[(q - k) * n..], n, q, &[f[q]]); }
                add_rows(&mut d[k + 4..], w, n, k + 4, &[f[k], f[k + 1], f[k + 2], f[k + 3]]); k += 4;
            }
            for q in k..n { add_rows(&mut d[q..], &below[(q - i - 1) * n..], n, q, &[f[q]]); }
            for c in i..n { row[c] = ((i == c) as u32 as f64 - d[c]) / f[i]; }
        }
    }
}

/// All that `halve` asks about a group: where its members are, and their glue, member by member: which member, which
/// one at the other end (NONE: outside the group), and stiffness, place and resistance to turning as in `Tie`.
/// Two groups alike in this have the same W to the last bit.
#[derive(PartialEq)]
struct Held {
    home: Vec<DVec3>,
    ties: Vec<(u32, u32, f64, DVec3, DMat3)>,
}
impl Held {
    fn new<'a>(members: &[u32], home: impl Fn(u32) -> DVec3, ties: impl Fn(u32, &mut dyn FnMut(&'a Tie))) -> Self {
        let mut all = vec![];
        for (i, me) in members.iter().enumerate() {
            ties(*me, &mut |t| {
                let other = if t.a == *me { t.b } else { t.a };
                all.push((
                    i as u32,
                    members.iter().position(|x| *x == other).map_or(NONE, |j| j as u32),
                    t.stiff,
                    t.at,
                    t.turn,
                ));
            });
        }
        Self { home: members.iter().map(|m| home(*m)).collect(), ties: all }
    }
}

/// Half of the inverse of what holds a group, 6 numbers to each member (move, turn), all else standing still: W, where
/// W Wt is that inverse. If nothing else holds them, it leaves out their motion as one: the first is held in place, and
/// what moves all alike is then taken out again. Never the inverse itself: glue differs a millionfold in stiffness, the
/// soft ways then fill the 32 bits of each number, what is left for the stiff ones is rounding, and the inverse gives
/// back less than nothing there. W Wt cannot, however W is rounded.
fn halve(held: &Held) -> Vec<f32> {
    let home = &held.home;
    let n = home.len() * 6;
    let mut m = vec![0.0f64; n * n];
    let loose = held.ties.iter().all(|t| t.1 != NONE);
    let skew = |r: DVec3| [[0.0, -r.z, r.y], [r.z, 0.0, -r.x], [-r.y, r.x, 0.0]];
    for &(i, j, stiff, at, turn) in &held.ties {
        // Force F = k (x + r × a - ...), moment a × F + turn r.
        let i = i as usize;
        let a = skew(at - home[i]);
        let mut put = |j: usize, b: [[f64; 3]; 3], sign: f64| {
            for p in 0..3 {
                m[(i * 6 + p) * n + j * 6 + p] += sign * stiff;
                for q in 0..3 {
                    m[(i * 6 + p) * n + j * 6 + 3 + q] -= sign * stiff * b[p][q];
                    m[(i * 6 + 3 + p) * n + j * 6 + q] += sign * stiff * a[p][q];
                    m[(i * 6 + 3 + p) * n + j * 6 + 3 + q] +=
                        sign * (turn.col(q)[p] - stiff * (0..3).map(|k| a[p][k] * b[k][q]).sum::<f64>());
                }
            }
        };
        put(i, a, 1.0);
        if j != NONE {
            put(j as usize, skew(at - home[j as usize]), -1.0);
        }
    }
    if loose {
        for p in 0..6 {
            m[p * n + p] *= 2.0;
        }
    }
    undo(&mut m, n);
    if loose {
        // Six ways to move as one, made square to each other.
        let middle = home.iter().sum::<DVec3>() / home.len() as f64;
        let size = home.iter().map(|x| x.distance_squared(middle)).sum::<f64>().sqrt().max(1e-9) / home.len() as f64;
        let mut ways: Vec<Vec<f64>> = vec![];
        for k in 0..6 {
            let axis = DVec3::AXES[k % 3];
            let mut v: Vec<f64> = home
                .iter()
                .flat_map(|x| {
                    if k < 3 {
                        [axis.x, axis.y, axis.z, 0.0, 0.0, 0.0]
                    } else {
                        let s = axis.cross(*x - middle) / size;
                        [s.x, s.y, s.z, axis.x / size, axis.y / size, axis.z / size]
                    }
                })
                .collect();
            for _ in 0..2 {
                for w in &ways {
                    let d: f64 = v.iter().zip(w).map(|(a, b)| a * b).sum();
                    for (a, b) in v.iter_mut().zip(w) {
                        *a -= d * b;
                    }
                }
            }
            let l = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            for a in &mut v {
                *a /= l;
            }
            ways.push(v);
        }
        for w in &ways {
            let mut d = vec![0.0f64; n];
            for (row, w) in m.chunks(n).zip(w) {
                for (d, x) in d.iter_mut().zip(row) {
                    *d += x * w;
                }
            }
            for (row, w) in m.chunks_mut(n).zip(w) {
                for (d, x) in d.iter().zip(row) {
                    *x -= d * w;
                }
            }
        }
    }
    m.iter().map(|x| *x as f32).collect()
}

impl Layers {
    pub fn new(home: Vec<DVec3>, fixed: Vec<bool>, bonds: Vec<Tie>) -> Self {
        let mut held = vec![vec![]; home.len()];
        for (i, t) in bonds.iter().enumerate() {
            held[t.a as usize].push(i as u32);
            held[t.b as usize].push(i as u32);
        }
        Self {
            group: vec![NONE; home.len()],
            alive: vec![true; bonds.len()],
            home,
            fixed,
            bonds,
            held,
            ..Default::default()
        }
    }
    /// Take out bonds that broke, and set everything up anew where it matters.
    pub fn update(&mut self, broken: &[u32]) {
        let n = self.home.len();
        let (home, fixed, bonds, held) = (&self.home, &self.fixed, &self.bonds, &self.held);
        for b in broken {
            self.alive[*b as usize] = false;
        }
        let alive = &self.alive;
        let whole = |i: usize| held[i].iter().filter(|b| alive[**b as usize]).map(|b| &bonds[*b as usize]);
        let other = |t: &Tie, i: usize| if t.a as usize == i { t.b } else { t.a };
        let on = |i: usize| !fixed[i] && whole(i).next().is_some();
        // Groups that lost a bond: those that came apart, or are down to scraps, are formed again.
        let mut hit: Vec<u32> = broken
            .iter()
            .flat_map(|b| [bonds[*b as usize].a, bonds[*b as usize].b])
            .map(|p| self.group[p as usize])
            .filter(|g| *g != NONE)
            .collect();
        hit.sort_unstable();
        hit.dedup();
        let mut homeless: Vec<u32> = if self.layers.is_empty() { (0..n as u32).collect() } else { vec![] };
        for g in hit {
            let group = &mut self.groups[g as usize];
            let (mut seen, mut k) = (vec![group.members[0]], 0);
            while k < seen.len() {
                let i = seen[k] as usize;
                for t in whole(i) {
                    let o = other(t, i);
                    if self.group[o as usize] == g && !seen.contains(&o) {
                        seen.push(o);
                    }
                }
                k += 1;
            }
            if seen.len() == group.members.len() && seen.len() > SIZE / 3 {
                group.stale = true;
                continue;
            }
            if group.undo != NONE {
                self.pool.give(group.members.len(), group.undo);
            }
            for m in &group.members {
                self.group[*m as usize] = NONE;
            }
            homeless.append(&mut group.members);
            *group = Group::default();
            self.spare.push(g);
        }
        homeless.sort_unstable();
        // A group that takes in scraps changes size: note where its old W was.
        let before: Vec<(usize, u32)> = self.groups.iter().map(|g| (g.members.len(), g.undo)).collect();
        grow(
            on,
            |i, f| {
                for t in whole(i) {
                    let o = other(t, i);
                    if !fixed[o as usize] {
                        f(o, t.stiff);
                    }
                }
            },
            &mut self.group,
            &mut self.groups,
            &mut self.spare,
            &homeless,
        );
        for (g, (count, undo)) in self.groups.iter_mut().zip(before) {
            if undo != NONE && g.undo == undo && g.members.len() != count {
                self.pool.give(count, undo);
                g.undo = NONE;
            }
        }

        for g in &mut self.groups {
            if g.stale && g.undo == NONE {
                g.undo = self.pool.take(g.members.len());
            }
        }

        // The inverses are most of the work: the other cores begin with them as soon as it is known what holds a group,
        // while this one goes on.
        let (jobs, mut above) = (Mutex::new(vec![]), vec![]);
        rayon::scope(|cores| {
            for g in self.groups.iter().filter(|g| g.stale) {
                let jobs = &jobs;
                cores.spawn(move |_| {
                    let w = halve(&Held::new(
                        &g.members,
                        |i| home[i as usize],
                        |i, f| {
                            for t in whole(i as usize) {
                                f(t);
                            }
                        },
                    ));
                    jobs.lock().unwrap().push((g.undo, w));
                });
            }

            // The parts.
            let mut up: Vec<u32> = (0..n as u32).collect();
            fn root(up: &mut [u32], mut i: u32) -> u32 {
                while up[i as usize] != i {
                    up[i as usize] = up[up[i as usize] as usize];
                    i = up[i as usize];
                }
                i
            }
            for (t, _) in
                bonds.iter().zip(alive).filter(|(t, alive)| **alive && !fixed[t.a as usize] && !fixed[t.b as usize])
            {
                let (a, b) = (root(&mut up, t.a), root(&mut up, t.b));
                up[a.max(b) as usize] = a.min(b);
            }
            let (mut name, mut members): (Vec<u32>, Vec<Vec<u32>>) = (vec![NONE; n], vec![]);
            let mut part = vec![0u32; n];
            for i in (0..n).filter(|i| on(*i)) {
                let r = root(&mut up, i as u32) as usize;
                if name[r] == NONE {
                    name[r] = members.len() as u32;
                    members.push(vec![]);
                }
                part[i] = name[r];
                members[name[r] as usize].push(i as u32);
            }
            let (mut order, mut blocks, mut firsts): (Vec<u32>, Vec<u32>, Vec<u32>) = (vec![], vec![], vec![0]);
            for m in &members {
                for c in m.chunks(256) {
                    blocks.extend([order.len() as u32, c.len() as u32]);
                    order.extend(c);
                }
                firsts.push(blocks.len() as u32 / 2);
            }
            order.resize(n, 0);
            self.parts =
                [vec![members.len() as u32, blocks.len() as u32 / 2, 0, 0], part, order, blocks, firsts].concat();

            // Everything above is few, and made from scratch; only the inverses, which take longest, are kept where
            // nothing changed.
            let mut old = std::mem::take(&mut self.above);
            (self.nodes, self.kin, self.holds) = (
                vec![Node { first: 0, count: 0, undo: 0, slot: 0, parent: NONE, arm: [0.0; 3] }; n + 1],
                vec![],
                vec![],
            );
            self.starts = vec![0; n + 2];
            self.layers = vec![(0, n)];
            // Nothing but its joints holds a piece. A weak spring for each piece of a cluster that is held would look
            // like nothing and take 95% of the moment from the foot of a level beam of 60 pieces: a slender part gives
            // way to its joints a million times more than one piece does.
            self.sag = vec![0.0; n];
            let mut ties: Vec<Tie> = bonds
                .iter()
                .enumerate()
                .filter(|(i, _)| alive[*i])
                .map(|(_, t)| *t)
                .filter(|t| !(fixed[t.a as usize] && fixed[t.b as usize]))
                .map(|t| {
                    if fixed[t.a as usize] {
                        Tie { a: t.b, b: NONE, ..t }
                    } else if fixed[t.b as usize] {
                        Tie { b: NONE, ..t }
                    } else {
                        t
                    }
                })
                .filter(|t| t.b == NONE || self.group[t.a as usize] != self.group[t.b as usize])
                .collect(); // what lies within a group is in its W already
            let (mut at, mut group, mut groups) = (self.home.clone(), self.group.clone(), self.groups.clone());
            let mut base = 0;
            loop {
                // Groups that nothing ties to another are solved here; the rest are the nodes of the next layer.
                let mut up = vec![false; groups.len()];
                for t in ties.iter().filter(|t| t.b != NONE) {
                    let (a, b) = (group[t.a as usize] as usize, group[t.b as usize] as usize);
                    if a != b {
                        (up[a], up[b]) = (true, true);
                    }
                }
                // The GPU has room for 14 layers, far more than any scene needs.
                if self.layers.len() == 14 {
                    up.fill(false);
                }
                let next = self.nodes.len();
                let (mut name, mut center) = (vec![NONE; groups.len()], vec![]);
                for (g, x) in groups.iter().enumerate().filter(|(_, x)| !x.members.is_empty()) {
                    let middle = x.members.iter().map(|m| at[*m as usize]).sum::<DVec3>() / x.members.len() as f64;
                    if up[g] {
                        name[g] = center.len() as u32;
                        center.push(middle);
                    }
                    let first = self.kin.len() as u32;
                    for (slot, m) in x.members.iter().enumerate() {
                        self.nodes[base + *m as usize] = Node {
                            first,
                            count: x.members.len() as u32,
                            undo: x.undo,
                            slot: slot as u32,
                            parent: if up[g] { (next + center.len() - 1) as u32 } else { NONE },
                            arm: (at[*m as usize] - middle).as_vec3().to_array(),
                        };
                        self.kin.push((base + *m as usize) as u32);
                    }
                }
                if center.is_empty() {
                    break;
                }
                let count = center.len();
                self.nodes.resize(next + count, self.nodes[n]);
                self.layers.push((next, count));
                // Add up the ties between each two groups, and between each and the ground.
                let mut sums: Vec<Vec<(u32, Sum)>> = vec![vec![]; count];
                for t in &ties {
                    let a = name[group[t.a as usize] as usize];
                    if a == NONE {
                        continue;
                    }
                    let b = if t.b == NONE { NONE } else { name[group[t.b as usize] as usize] };
                    if a == b {
                        continue;
                    }
                    let (a, b) = (a.min(b), a.max(b));
                    let list = &mut sums[a as usize];
                    let k = list.iter().position(|x| x.0 == b).unwrap_or_else(|| {
                        list.push((b, Sum::ZERO));
                        list.len() - 1
                    });
                    list[k].1.add(t);
                }
                ties = sums
                    .iter()
                    .enumerate()
                    .flat_map(|(a, l)| l.iter().map(move |(b, s)| s.tie(a as u32, *b)))
                    .collect();
                let mut held: Vec<Vec<u32>> = vec![vec![]; count];
                for (i, t) in ties.iter().enumerate() {
                    held[t.a as usize].push(i as u32);
                    if t.b != NONE {
                        held[t.b as usize].push(i as u32);
                    }
                }
                for (i, l) in held.iter().enumerate() {
                    for t in l.iter().map(|t| &ties[*t as usize]) {
                        let o = if t.a as usize == i { t.b } else { t.a };
                        let c = t.turn.as_mat3();
                        self.holds.push(Hold {
                            other: if o == NONE { n as u32 } else { next as u32 + o },
                            stiff: t.stiff as f32,
                            arm: (t.at - center[i]).as_vec3().to_array(),
                            far: if o == NONE { [0.0; 3] } else { (t.at - center[o as usize]).as_vec3().to_array() },
                            turn: [c.x_axis.x, c.y_axis.y, c.z_axis.z, c.y_axis.x, c.z_axis.x, c.z_axis.y],
                        });
                    }
                    self.starts.push(self.holds.len() as u32);
                }
                (group, groups) = (vec![NONE; count], vec![]);
                let mut spare = vec![];
                grow(
                    |_| true,
                    |i, f| {
                        for t in held[i].iter().map(|t| &ties[*t as usize]).filter(|t| t.b != NONE) {
                            f(if t.a as usize == i { t.b } else { t.a }, t.stiff);
                        }
                    },
                    &mut group,
                    &mut groups,
                    &mut spare,
                    &(0..count as u32).collect::<Vec<_>>(),
                );
                for g in groups.iter_mut().filter(|g| !g.members.is_empty()) {
                    let new = Held::new(
                        &g.members,
                        |i| center[i as usize],
                        |i, f| {
                            for t in &held[i as usize] {
                                f(&ties[*t as usize]);
                            }
                        },
                    );
                    if let Some(k) = old.iter().position(|o| *o.held == new) {
                        g.undo = old[k].undo;
                        above.push(old.swap_remove(k));
                        continue;
                    }
                    g.undo = self.pool.take(g.members.len());
                    let (new, undo, jobs) = (Arc::new(new), g.undo, &jobs);
                    above.push(Above { held: new.clone(), undo });
                    cores.spawn(move |_| {
                        let w = halve(&new);
                        jobs.lock().unwrap().push((undo, w));
                    });
                }
                (at, base) = (center, next);
            }
            for o in old {
                self.pool.give(o.held.home.len(), o.undo);
            }
        });
        for g in &mut self.groups {
            g.stale = false;
        }
        (self.above, self.fresh) = (above, jobs.into_inner().unwrap());
    }
    /// Numbers all inverses take.
    pub fn room(&self) -> usize {
        self.pool.end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoked_core::math::Same;
    /// A row of pieces, stiff glue between them and a thread to the outside: the inverse kept in 32 bits gives back
    /// less than nothing to some loads, its halves never do, and they undo the hold.
    #[test]
    fn halves_of_an_inverse_stay_sound() {
        for soft in [1.0, 1e-3, 1e-6, 1e-9, 0.0] {
            let tie = |a: u32, b: u32, k: f64, x: f64| Tie {
                a,
                b,
                stiff: k,
                at: DVec3::new(x, 0.1, 0.0),
                turn: DMat3::IDENTITY * (k * 0.01),
            };
            let mut ties: Vec<Tie> =
                (0..7).map(|i| tie(i, i + 1, 1e9 * 3f64.powi_(i as i32 % 3), i as f64 + 0.5)).collect();
            if soft > 0.0 {
                ties.push(tie(7, 8, 1e9 * soft, 7.5));
            }
            let members: Vec<u32> = (0..8).collect();
            let home = |i: u32| DVec3::new(i as f64, 0.0, 0.0);
            let w = halve(&Held::new(&members, home, |i, f| {
                for t in ties.iter().filter(|t| t.a == i || t.b == i) {
                    f(t);
                }
            }));
            let n = 48;
            // A load by pulling neighbors apart: only the stiff glue works. What it gives back is known: 1 / stiffness
            // for the pull, and as much again since the glue sits 0.1 off the line and turns: 0.1 x 0.1 / (0.01
            // stiffness).
            let pull = |r: &dyn Fn(usize) -> f32| -> f64 {
                (0..n).map(|c| (0..n).map(|i| w[i * n + c] * r(i)).sum::<f32>() as f64).map(|x| x * x).sum()
            };
            let line = pull(&|i| {
                if i == 6 {
                    -1.0
                } else if i == 12 {
                    1.0
                } else {
                    0.0
                }
            });
            let whole: Vec<f32> = (0..n * n)
                .map(|k| (0..n).map(|c| w[k / n * n + c] as f64 * w[k % n * n + c] as f64).sum::<f64>() as f32)
                .collect();
            let kept = (whole[6 * n + 6] - whole[6 * n + 12] - whole[12 * n + 6] + whole[12 * n + 12]) as f64;
            println!(
                "soft {soft:.0e}: by halves {line:.4e}, by the inverse in 32 bits {kept:.4e}, exact {:.4e}",
                2.0 / 3e9
            );
            assert!((line * 3e9 / 2.0 - 1.0).abs() < 0.02, "soft {soft}: {line}");
        }
    }
    /// Four rows in one go, four numbers at once: the same bits as the sums written out one by one.
    #[test]
    fn undo_in_fours_is_undo_one_by_one() {
        for n in [6usize, 7, 8, 9, 48, 102] {
            let x: Vec<f64> = (0..n * n).map(|i| stoked_core::rng::uniform(i as u64, "undo") - 0.5).collect();
            let mut m: Vec<f64> = (0..n * n)
                .map(|k| {
                    let (i, j) = (k / n, k % n);
                    (0..n).map(|c| x[i * n + c] * x[j * n + c]).sum::<f64>() + if i == j { 1.0 } else { 0.0 }
                })
                .collect();
            let (mut l, mut w) = (vec![0.0f64; n * n], vec![0.0f64; n * n]);
            for j in 0..n {
                for c in j..n {
                    let d = (0..j).fold(0.0, |d, k| d + l[k * n + c] * l[k * n + j]);
                    l[j * n + c] = if c == j {
                        (m[j * n + j] - d).max(1e-12 * m[j * n + j]).sqrt()
                    } else {
                        (m[c * n + j] - d) / l[j * n + j]
                    };
                }
            }
            for i in (0..n).rev() {
                for c in i..n {
                    let d = (i + 1..=c).fold(0.0, |d, k| d + l[i * n + k] * w[k * n + c]);
                    w[i * n + c] = ((i == c) as u32 as f64 - d) / l[i * n + i];
                }
            }
            undo(&mut m, n);
            assert!(m.iter().zip(&w).all(|(a, b)| a.to_bits() == b.to_bits()), "{n} rows");
        }
    }
}
