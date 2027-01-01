//! What happens to pieces beyond moving and cracking: steel that holds cracked joints, the energy of every impact,
//! and pieces ground to rubble by it. The kernels are in `steel.metal`.
use super::*;
use stoked_core::math::Same;

/// Where energy went, MJ, in one frame or added up. `lost` is what height and motion of all pieces have less than
/// before, but for what a charge throws or takes away between frames. `hits` (straight in, crushing) and `slid` (along
/// the face, friction) are both in what `impacts` tells; `steel` is what bent bars took. Breaking glue takes nothing:
/// pieces go on as they were. `moved` is what things on rails put in. `false_work` is what the push that the rounds
/// left unanswered put in: nothing real does that. `false_push` is the same as an impulse along gravity and `weight`
/// that of the weight of all loose clusters, N s: a heap with a `false_push` of half its `weight` comes down as if
/// gravity were half as strong again.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ledger {
    pub lost: f64,
    pub hits: f64,
    pub slid: f64,
    pub steel: f64,
    pub moved: f64,
    pub false_work: f64,
    pub false_push: f64,
    pub weight: f64,
}
impl Ledger {
    pub fn sum(all: &[Self]) -> Self {
        all.iter().fold(Self::default(), |a, b| Self {
            lost: a.lost + b.lost,
            hits: a.hits + b.hits,
            slid: a.slid + b.slid,
            steel: a.steel + b.steel,
            moved: a.moved + b.moved,
            false_work: a.false_work + b.false_work,
            false_push: a.false_push + b.false_push,
            weight: a.weight + b.weight,
        })
    }
    /// All that hits, friction and steel took, as a part of all there was to take. 1 if the solve is right; nothing if
    /// less than a joule was lost.
    pub fn balance(&self) -> Option<f64> {
        let all = self.lost + self.moved;
        (all.abs() > 1e-6).then_some((self.hits + self.slid + self.steel) / all)
    }
    /// The false push as a part of the weight. 0 if the solve is right.
    pub fn heavier(&self) -> f64 {
        if self.weight > 0.0 { self.false_push / self.weight } else { 0.0 }
    }
}

/// What one piece took in impacts during a frame, wherever it was hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    pub body: u32,
    pub joules: f32,
    pub p: [f32; 3],
    pub v: [f32; 3],
}
/// A body that was ground up, and the spare bodies that took its place.
#[derive(Clone, Debug, PartialEq)]
pub struct Ground {
    pub body: u32,
    /// In the order of `split`.
    pub into: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Tie {
    bond: u32,
    force: f32,
    stiff: f32,
    stretch: f32,
    u: [f32; 3],
    v: [f32; 3],
}
pub(super) type Bars = [[f32; 4]; 4];
/// Chunks a piece breaks into; and the most points, sides, corners and edges a chunk may have.
const PARTS: usize = 6;
pub(super) const ROOM: [usize; 4] = [48, 32, 160, 80];
const YIELD: f64 = 5e8;
const SPRING: f64 = 2e11;

/// The grinding side of a world.
#[derive(Default)]
pub(super) struct Mill {
    /// By GPU order: J/kg taken so far, and cube root of volume.
    taken: Vec<f64>,
    size: Vec<f64>,
    solids: Vec<Solid>,
    density: Vec<f64>,
    /// Spare bodies not used yet, as given; and pieces that stayed whole because too few were left.
    spare: Vec<u32>,
    whole: usize,
    pub(super) impacts: Vec<Impact>,
    pub(super) ground: Vec<Ground>,
    tie_of: HashMap<u32, u32>,
    /// The state before the present step, in the order of `STATE`, and how many steps were taken again.
    kept: Vec<Buffer>,
    pub(super) again: usize,
}

/// A joint seen as a rectangle: half its sides, as vectors. Its thickness is that of the thinner piece.
fn shape(s: &Seam, bodies: &[Body]) -> [DVec3; 2] {
    let x = s.normal.cross(if s.normal.z.abs() < 0.7 { DVec3::Z } else { DVec3::X }).normalize();
    let y = s.normal.cross(x);
    let (wide, dir) = (0..12)
        .map(|k| {
            let dir = DQuat::from_axis_angle(s.normal, k as f64 * std::f64::consts::PI / 12.0) * x;
            let wide = [s.a, s.b].map(|i| {
                let (lo, hi) = bodies[i as usize]
                    .solid
                    .points()
                    .map(|p| p.dot(dir))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
                hi - lo
            });
            (wide[0].min(wide[1]), dir)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((1.0, y));
    let thick = wide.min(s.area.sqrt());
    [dir * thick / 2.0, s.normal.cross(dir) * s.area / thick / 2.0]
}
pub(super) fn ties(seams: &[Seam], bodies: &[Body], settings: &Settings) -> Vec<Tie> {
    seams
        .iter()
        .enumerate()
        .filter(|(_, s)| s.steel > 0.0)
        .map(|(i, s)| {
            let bar = s.area * s.steel / 4.0;
            let [u, v] = shape(s, bodies);
            // Bars lie a little inside the concrete, and come loose from it about a thickness to each side of the
            // crack.
            Tie {
                bond: i as u32,
                force: (bar * YIELD) as f32,
                stiff: (bar * SPRING / (4.0 * u.length()).max(0.05)) as f32,
                stretch: settings.stretch as f32,
                u: v3(u * 0.7),
                v: v3(v * 0.6),
            }
        })
        .collect()
}

impl World {
    pub(super) fn set_up(&mut self, bodies: &[Body], ties: &[Tie]) {
        let n = bodies.len();
        self.mill.size = self.given.iter().map(|g| self.masses[*g as usize].volume.cbrt_()).collect();
        self.mill.taken = vec![0.0; n];
        self.mill.tie_of = ties.iter().enumerate().map(|(k, t)| (t.bond, k as u32)).collect();
        let spares = self.settings.spares.min(n);
        if spares == 0 {
            return;
        }
        self.mill.solids = bodies.iter().map(|b| b.solid.clone()).collect();
        self.mill.density = bodies.iter().map(|b| b.density).collect();
        self.mill.spare = (n - spares..n).rev().map(|i| i as u32).collect();
        self.remove(&(n - spares..n).collect::<Vec<_>>());
    }
    /// What each piece took in impacts during the last frame.
    pub fn impacts(&self) -> &[Impact] {
        &self.mill.impacts
    }
    /// Pieces hit hard enough to be ground, which stayed whole because too few spare bodies were left.
    pub fn kept_whole(&self) -> usize {
        self.mill.whole
    }
    /// Bodies ground up at the end of the last frame.
    pub fn ground(&self) -> &[Ground] {
        &self.mill.ground
    }
    /// Bars that have cracked concrete around them and still hold, bars that tore or were cut, and all bars.
    pub fn bars(&self) -> [usize; 3] {
        let (ties, alive) = (Self::view::<Tie>(&self.b["ties"]), Self::view::<u32>(&self.b["alive"]));
        let mut out = [0, 0, self.ties * 4];
        for (t, b) in ties.iter().zip(Self::view::<Bars>(&self.b["bars"])).take(self.ties) {
            for e in b {
                if e[3] < 0.0 {
                    out[1] += 1;
                } else if alive[t.bond as usize] == 0 {
                    out[0] += 1;
                }
            }
        }
        out
    }
    /// Steps taken again so far, because something broke that could not have carried its load.
    pub fn retaken(&self) -> usize {
        self.mill.again
    }
    /// Everything a step changes that carries over to the next, but not what broke.
    const STATE: [&'static str; 11] =
        ["book", "body", "motion", "before", "pose", "speed", "bars", "toll", "harm", "fits", "ledger"];
    /// The card copies it, which nothing waits for: through the processor all of it would cross over and back in every
    /// step. Two things have to hold where it is called. Every pass that changes the state is committed, for the copy
    /// sees what was committed before it: each step of glued pieces ends with a wait and a new command. And until the
    /// next wait the processor writes none of `STATE`: `layer` fills only the buffers of the stress solve, the pick of
    /// passes only reads, `mend` comes after a wait, and `crack` before the call.
    pub(super) fn remember(&mut self) -> Result<(), Diagnostic> {
        if self.mill.kept.len() != Self::STATE.len()
            || self.mill.kept.iter().zip(Self::STATE).any(|(to, k)| to.length() != self.b[k].length())
        {
            self.mill.kept = Self::STATE
                .iter()
                .map(|k| {
                    self.queue
                        .device()
                        .newBufferWithLength_options(self.b[k].length(), MTLResourceOptions::StorageModeShared)
                        .ok_or_else(|| fail("buffer", "out of memory"))
                })
                .collect::<Result<_, _>>()?;
        }
        self.copy_state(false)?;
        Ok(())
    }
    /// Waits, since the processor goes on with what it gets back.
    pub(super) fn go_back(&mut self) -> Result<(), Diagnostic> {
        let command = self.copy_state(true)?;
        command.waitUntilCompleted();
        command.error().map_or(Ok(()), |e| Err(fail("command buffer", e.localizedDescription())))
    }
    fn copy_state(&self, back: bool) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, Diagnostic> {
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.blitCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        for (kept, k) in self.mill.kept.iter().zip(Self::STATE) {
            let (from, to) = if back { (kept, &self.b[k]) } else { (&self.b[k], kept) };
            // SAFETY: both are of that length.
            unsafe {
                enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(from, 0, to, 0, kept.length());
            }
        }
        enc.endEncoding();
        command.commit();
        Ok(command)
    }
    /// Whether a cluster that held some of these bonds was hit since `remember`, hard enough to knock the pieces they
    /// held.
    pub(super) fn was_hit<'a>(&self, bonds: impl Iterator<Item = &'a u32>) -> bool {
        let (glue, owner, own) = (
            Self::view::<Glue>(&self.b["glue"]),
            Self::view::<u32>(&self.b["owner"]),
            Self::view::<[[f32; 4]; 2]>(&self.b["own"]),
        );
        // For each cluster: the mass of the pieces that came loose, and the energy the blow took.
        let mut held: std::collections::BTreeMap<u32, [f64; 2]> = Default::default();
        let mut seen = std::collections::BTreeSet::new();
        for b in bonds {
            let g = &glue[*b as usize];
            for p in [g.a, g.b] {
                let sum = held.entry(owner[p as usize]).or_default();
                if seen.insert(p) {
                    sum[0] += own[p as usize][0][3] as f64;
                }
            }
        }
        if held.is_empty() {
            return false;
        }
        let old = Self::view::<u8>(&self.mill.kept[Self::STATE.iter().position(|k| *k == "toll").unwrap()]);
        let e = |all: &[u8], i: usize| u32::from_le_bytes(all[i * 16..i * 16 + 4].try_into().unwrap());
        let now = Self::view::<u8>(&self.b["toll"]);
        for i in 0..self.len() {
            if let Some(sum) = held.get_mut(&owner[i]) {
                sum[1] += e(now, i).saturating_sub(e(old, i)) as f64 / 100.0 * own[i][0][3] as f64;
            }
        }
        held.values().any(|[mass, joules]| *joules > KNOCK * mass)
    }
    /// Megajoules of height and of motion in everything that moves, and the fastest rise, m/s. Their sum can only
    /// shrink unless something is thrown or removed.
    pub fn energy(&self) -> [f64; 3] {
        type Pair = [[f32; 4]; 2];
        let n = self.len();
        let pose = Self::read_slice::<Pair>(&self.b, "pose", n);
        let own = Self::read_slice::<Pair>(&self.b, "own", n);
        let speed = Self::read_slice::<Pair>(&self.b, "speed", n);
        let mass = Self::read_slice::<Pair>(&self.b, "mass", n);
        let body = Self::read_slice::<Pair>(&self.b, "body", n);
        let owner = Self::read_slice::<u32>(&self.b, "owner", n);
        self.energy_from(&pose, &own, &speed, &mass, &body, &owner)
    }
    pub(super) fn energy_from(
        &self,
        pose: &[[[f32; 4]; 2]],
        own: &[[[f32; 4]; 2]],
        speed: &[[[f32; 4]; 2]],
        mass: &[[[f32; 4]; 2]],
        body: &[[[f32; 4]; 2]],
        owner: &[u32],
    ) -> [f64; 3] {
        let g = self.settings.gravity;
        let d = |v: [f32; 4]| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        let mut out = [0.0f64; 3];
        // Piece by piece, so that one that comes loose from the ground does not bring its height along as something
        // new.
        for i in (0..self.len()).filter(|i| own[*i][0][3] > 0.0) {
            let c = owner[i] as usize;
            // Taken out of the world, or never put in.
            if c == i && mass[c][0][3] == 0.0 {
                continue;
            }
            let (m, v, [a, o]) = (own[i][0][3] as f64, d(speed[i][0]), own[i].map(d));
            let w = DQuat::from_array(body[c][1].map(f64::from)).conjugate() * d(speed[i][1]);
            let t = DMat3::from_cols(DVec3::new(a.x, o.x, o.y), DVec3::new(o.x, a.y, o.z), DVec3::new(o.y, o.z, a.z));
            out[0] -= m * g.dot(d(pose[i][0])) * 1e-6;
            out[1] += 0.5 * (m * v.length_squared() + w.dot(t * w)) * 1e-6;
            if mass[c][0][3] > 200.0 {
                out[2] = out[2].max(-v.dot(g.normalize_or_zero()));
            }
        }
        out
    }
    /// Cut the steel of a joint.
    pub(super) fn snip(&mut self, bond: u32) {
        if let Some(k) = self.mill.tie_of.get(&bond) {
            for e in &mut Self::view::<Bars>(&self.b["bars"])[*k as usize] {
                e[3] = -1.0;
            }
        }
    }

    /// After a frame: read the impacts, and return indices of bodies worn enough to grind.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_impacts(
        mill: &mut Mill,
        b: &HashMap<&'static str, Buffer>,
        given: &[u32],
        breaking: u32,
        spares: usize,
        hard: f64,
        pose: &[[[f32; 4]; 2]],
        own: &[[[f32; 4]; 2]],
        speed: &[[[f32; 4]; 2]],
    ) -> Vec<u32> {
        (mill.impacts, mill.ground) = (vec![], vec![]);
        if breaking == 0 {
            return vec![];
        }
        let n = given.len();
        let toll = Self::read_slice::<[i32; 4]>(b, "toll", n);
        let mut worn = vec![];
        let mut shape_opt: Option<std::borrow::Cow<'_, [Shape]>> = None;
        for i in 0..n {
            let (e, [mass, ..]) = (toll[i][0] as u32, [own[i][0][3]]);
            // A fifth of a joule per kilogram is a fall of two centimeters: pieces settling.
            if e < 20 {
                continue;
            }
            let shape = shape_opt.get_or_insert_with(|| Self::read_slice::<Shape>(b, "shapes", n));
            let p = std::array::from_fn(|a| pose[i][0][a] + toll[i][a + 1] as f32 / e as f32 * shape[i].radius);
            mill.impacts.push(Impact {
                body: given[i],
                joules: e as f32 * 0.01 * mass,
                p,
                v: std::array::from_fn(|a| speed[i][0][a]),
            });
            mill.taken[i] += e as f64 * 0.01;
            // Chunks are as fine as solid pieces get: they stay, and carry what lies on them.
            if given[i] as usize >= n - spares.min(n) {
                continue;
            }
            if hard > 0.0 && mill.taken[i] > hard / mill.size[i].sqrt() {
                worn.push(i as u32);
            }
        }
        mill.impacts.sort_by_key(|i| i.body);
        worn
    }
    /// Break pieces, by GPU order, into rubble: chunks that fill the same space, so that nothing vanishes. A piece for
    /// which no spare bodies are left stays whole.
    pub(super) fn grind(&mut self, worn: &[u32]) {
        let split: Vec<(usize, Vec<(Solid, Mass, Hull)>)> = worn
            .par_iter()
            .map(|i| {
                let g = self.given[*i as usize];
                let parts = split(&self.mill.solids[g as usize], g)
                    .into_iter()
                    .map(|s| {
                        let m = s.mass();
                        let h = hull(&s, &m)?;
                        Some((s, m, h))
                    })
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_default();
                let fits = |h: &Hull| {
                    h.points.len() <= ROOM[0]
                        && h.faces.len() <= ROOM[1]
                        && h.corners.len() <= ROOM[2]
                        && h.edges.len() <= ROOM[3]
                        && h.radius <= self.reach
                };
                (*i as usize, if parts.iter().all(|p| fits(&p.2)) { parts } else { vec![] })
            })
            .collect();
        let mut free = self.mill.spare.len();
        let split: Vec<_> = split
            .into_iter()
            .filter(|(i, parts)| {
                let ok = !parts.is_empty() && parts.len() <= free;
                if ok {
                    free -= parts.len();
                } else {
                    self.mill.whole += 1;
                    self.mill.taken[*i] = f64::NEG_INFINITY;
                }
                ok
            })
            .collect();
        if split.is_empty() {
            return;
        }
        let mut cuts = vec![];
        for (i, _) in &split {
            for [item, _] in self.held[*i].clone() {
                let bond = item / 2;
                let alive = &mut Self::view::<u32>(&self.b["alive"])[bond as usize];
                if *alive != 0 {
                    *alive = 0;
                    cuts.push(bond);
                }
                self.snip(bond);
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        if !cuts.is_empty() {
            self.crack(&cuts);
        }
        type Pair = [[f32; 4]; 2];
        let d = |v: [f32; 4]| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        for (i, parts) in split {
            let g = self.given[i] as usize;
            let (pose, speed) = (Self::view::<Pair>(&self.b["pose"])[i], Self::view::<Pair>(&self.b["speed"])[i]);
            let (q, center) =
                (DQuat::from_array(pose[1].map(f64::from)) * self.masses[g].q.conjugate(), self.masses[g].center);
            let mut into = vec![];
            let whole = Self::view::<f32>(&self.b["bears"])[self.slot[g] as usize];
            for (_, m, h) in parts {
                let s = self.mill.spare.pop().unwrap();
                let c = self.slot[s as usize] as usize;
                self.shape(c, &h);
                let r = q * (m.center - center);
                let v = d(speed[0]) + d(speed[1]).cross(r);
                let (w, t) = tensor(&m, self.mill.density[g]);
                Self::view::<Pair>(&self.b["body"])[c] = [v4(d(pose[0]) + r, 0.0), [0.0, 0.0, 0.0, 1.0]];
                Self::view::<Pair>(&self.b["pose"])[c] = [v4(d(pose[0]) + r, 0.0), q4(q * m.q)];
                // A cluster's axes are the world's when it is made, and its piece is turned within it.
                let turned = {
                    let r = DMat3::from_quat(q);
                    r * t * r.transpose()
                };
                Self::view::<Pair>(&self.b["mass"])[c] = packed(w, turned);
                Self::view::<Pair>(&self.b["own"])[c] = packed(w, turned);
                Self::view::<Pair>(&self.b["seat"])[c] = [[0.0; 4], q4(q * m.q)];
                for k in ["motion", "before", "speed"] {
                    Self::view::<Pair>(&self.b[k])[c] = [v4(v, 0.0), speed[1]];
                }
                Self::view::<f32>(&self.b["bears"])[c] =
                    whole * (m.volume / self.masses[g].volume).powf_(2.0 / 3.0) as f32;
                self.masses[s as usize] = m;
                into.push(s);
            }
            self.remove(&[g]);
            self.mill.taken[i] = f64::NEG_INFINITY;
            self.mill.ground.push(Ground { body: g as u32, into });
        }
        self.painted = false;
    }
    /// Give a spare body its shape.
    fn shape(&mut self, at: usize, h: &Hull) {
        let shape = &mut Self::view::<Shape>(&self.b["shapes"])[at];
        shape.counts = (h.points.len() | h.faces.len() << 8 | h.edges.len() << 16) as u32;
        shape.radius = h.radius as f32;
        fn put<T: Copy>(b: &Buffer, at: u32, data: &[T]) {
            World::view::<T>(b)[at as usize..][..data.len()].copy_from_slice(data);
        }
        put(&self.b["points"], shape.point, &h.points);
        put(&self.b["faces"], shape.face, &h.faces);
        put(&self.b["spans"], shape.face, &h.spans);
        put(&self.b["corners"], shape.corner, &h.corners);
        put(&self.b["edges"], shape.edge, &h.edges);
    }

    /// Contacts are never dropped for want of room if the frame before gave warning: a crowded frame doubles the space.
    pub(super) fn make_room(&mut self) -> Result<(), Diagnostic> {
        let (had, want) = (self.step.pairs as usize, self.stats.pairs as usize + self.stats.lost as usize);
        if want * 10 < had * 7 {
            return Ok(());
        }
        let pairs = (2 * had).max(2 * want);
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.blitCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        let mut old_kept = vec![];
        for (name, each) in [
            ("pairs", 8),
            ("heads", 36),
            ("old_heads", 36),
            ("touches", 192),
            ("old_touches", 192),
            ("links", 16),
            ("felt", 48),
        ] {
            let old = self.b.remove(name).unwrap();
            let new = self
                .queue
                .device()
                .newBufferWithLength_options((pairs + self.ties) * each, MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| fail("buffer", "out of memory"))?;
            let bytes = had * each;
            // SAFETY: both buffers are at least `bytes` long.
            unsafe {
                enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&old, 0, &new, 0, bytes);
            }
            old_kept.push(old);
            self.b.insert(name, new);
        }
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        drop(old_kept);
        if let Some(e) = command.error() {
            return Err(fail("command buffer", e.localizedDescription()));
        }
        self.step.pairs = pairs as u32;
        Ok(())
    }
}

/// Small blocks for `Settings::spares`, parked far below everything until they are given the shape of a chunk.
pub fn spares(count: usize) -> Vec<Solid> {
    (0..count)
        .map(|i| {
            let lo = DVec3::new((i % 128) as f64, (i / 128) as f64, -2000.0);
            Solid::block(lo, lo + 0.1)
        })
        .collect()
}
/// The chunks that body number `body` breaks into, where it stood at the start: always the same ones. Together they
/// fill it.
pub fn split(solid: &Solid, body: u32) -> Vec<Solid> {
    let ([lo, hi], volume) = (solid.bounds(), solid.mass().volume);
    for salt in 0..8u64 {
        let mut seeds = vec![];
        for i in 0..400 {
            let u = |k| uniform((body as u64 * 8 + salt) * 400 + i, k);
            let p = lo + (hi - lo) * DVec3::new(u("cx"), u("cy"), u("cz"));
            if solid.holds(p) {
                seeds.push(p);
                if seeds.len() == PARTS {
                    break;
                }
            }
        }
        let out: Vec<Solid> = solid.shatter(&seeds).into_iter().flatten().collect();
        // Slivers make poor bodies.
        if out.len() == PARTS && out.iter().all(|s| s.mass().volume > 0.05 * volume) {
            return out;
        }
    }
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;
    fn block(at: [f64; 3], half: [f64; 3], density: f64) -> Body {
        let (c, h) = (DVec3::from(at), DVec3::from(half));
        Body { solid: Solid::block(c - h, c + h), density, velocity: DVec3::ZERO, spin: DVec3::ZERO }
    }
    fn ground() -> Body {
        block([0.0, 0.0, -5.0], [200.0, 200.0, 5.0], 0.0)
    }
    /// A slab of four 2 m pieces sticking out of a wall, whose concrete cannot carry it.
    fn slab(steel: f64, stretch: f64) -> World {
        let mut all = vec![block([-0.5, 0.0, 50.0], [0.5, 1.0, 0.5], 0.0)];
        let mut glue = vec![];
        for i in 0..4u32 {
            all.push(block([i as f64 * 2.0 + 1.0, 0.0, 50.0], [1.0, 1.0, 0.15], 2400.0));
            glue.push(Seam {
                a: i,
                b: i + 1,
                center: DVec3::new(i as f64 * 2.0, 0.0, 50.0),
                normal: DVec3::X,
                area: 0.6,
                times: 1.0,
                steel,
            });
        }
        let mut w =
            World::new(&all, &glue, Settings { strength: 1e5, shear: 1e5, stretch, ..Default::default() }, 1.0 / 24.0)
                .unwrap();
        for k in 0..120 {
            w.advance().unwrap();
            if k % 12 == 0 {
                print!("{:.2} ", w.centers()[4].z);
            }
        }
        println!();
        w
    }
    #[test]
    fn steel_holds_what_the_concrete_drops() {
        let tip = |w: &World| w.centers()[4];
        let [bare, tied, brittle] = [slab(0.0, 0.1), slab(0.01, 1.5), slab(0.01, 0.01)];
        println!(
            "bare {} tied {} {:?} brittle {} {:?} moving {:?}",
            tip(&bare),
            tip(&tied),
            tied.bars(),
            tip(&brittle),
            brittle.bars(),
            tied.motions()[4]
        );
        assert!(tip(&bare).z < 0.0);
        // It hangs from the wall by its bent bars.
        assert!(tied.holding() < 4 && tip(&tied).z > 40.0 && tip(&tied).z < 48.0, "{}", tip(&tied));
        assert!(brittle.bars()[1] > 0 && tip(&brittle).z < 0.0);
    }
    /// The books of a heap balance: what hits, friction and steel take, less what the unanswered push puts in, is what
    /// height and motion lose. True however far the heap is from solved. It comes in from the side and lands half on a
    /// step, so that it slides and its bars bend.
    #[test]
    fn a_heap_can_say_where_its_energy_went() {
        for steel in [0.0, 0.0005] {
            let (mut all, mut glue) = (vec![ground(), block([4.0, 2.5, 1.0], [2.0, 6.0, 1.0], 0.0)], vec![]);
            for i in 0..216u32 {
                let (x, y, z) = (i % 6, i / 6 % 6, i / 36);
                let at = DVec3::new(x as f64 * 1.01, y as f64 * 1.01, 5.0 + z as f64 * 1.01);
                all.push(Body { velocity: DVec3::X * 6.0, ..block(at.to_array(), [0.5; 3], 2400.0) });
                if steel > 0.0 && x < 5 {
                    glue.push(Seam {
                        a: i + 2,
                        b: i + 3,
                        center: at + DVec3::X * 0.505,
                        normal: DVec3::X,
                        area: 1.0,
                        times: 0.005,
                        steel,
                    });
                }
            }
            let mut w = World::new(&all, &glue, Settings { stretch: 0.5, ..Default::default() }, 1.0 / 24.0).unwrap();
            for _ in 0..60 {
                w.advance().unwrap();
            }
            let x = Ledger::sum(w.ledger());
            let told = x.hits + x.slid + x.steel - x.moved - x.false_work;
            println!(
                "steel {steel}: {x:.3?}, balance {:.3?}, false push {:.3} of the weight, bars {:?}",
                x.balance(),
                x.heavier(),
                w.bars()
            );
            assert!(x.lost > 10.0 && (told / x.lost - 1.0).abs() < 0.03, "{told} of {}", x.lost);
            assert!(x.hits > 0.1 * x.lost && x.slid > 0.02 * x.lost, "{x:?}");
            assert!(if steel > 0.0 { x.steel > 0.01 * x.lost } else { x.steel == 0.0 }, "{x:?}");
        }
    }
    /// Where nothing falls there is nothing to share out.
    #[test]
    fn the_books_of_a_scene_at_rest_stay_empty() {
        assert_eq!(Ledger::default().balance(), None);
        let mut w = World::new(&[ground()], &[], Settings::default(), 1.0 / 24.0).unwrap();
        w.advance().unwrap();
        let x = Ledger::sum(w.ledger());
        assert!(x == Ledger::default() && x.balance().is_none() && x.heavier() == 0.0, "{x:?}");
    }
    /// All the energy of a fall is found in the impact.
    #[test]
    fn impacts_carry_the_energy_of_the_fall() {
        for height in [1.0, 5.0, 20.0] {
            let mut w = World::new(
                &[ground(), block([0.0, 0.0, height + 0.5], [0.5; 3], 2400.0)],
                &[],
                Settings::default(),
                1.0 / 24.0,
            )
            .unwrap();
            let mut sum = 0.0;
            for _ in 0..120 {
                w.advance().unwrap();
                sum += w.impacts().iter().map(|i| i.joules as f64).sum::<f64>();
            }
            let want = 2400.0 * 9.81 * height;
            println!("{height} m: {sum:.0} of {want:.0} J");
            assert!((sum / want - 1.0).abs() < 0.1, "{height} m: {sum} of {want}");
        }
    }
    /// One block lands on another, which stands on the ground: all of it is found, and both take part.
    #[test]
    fn a_blow_is_shared_by_two_that_can_move() {
        let mut w = World::new(
            &[ground(), block([0.0, 0.0, 0.5], [0.5; 3], 2400.0), block([0.0, 0.0, 6.5], [0.5; 3], 2400.0)],
            &[],
            Settings::default(),
            1.0 / 24.0,
        )
        .unwrap();
        let mut sum = [0.0; 3];
        for _ in 0..96 {
            w.advance().unwrap();
            for i in w.impacts() {
                sum[i.body as usize] += i.joules as f64;
            }
        }
        let want = 2400.0 * 9.81 * 5.0;
        println!("two blocks: {sum:.0?} of {want:.0} J");
        assert!(
            ((sum[1] + sum[2]) / want - 1.0).abs() < 0.15 && sum[2] > 0.2 * want && sum[1] > 0.2 * want,
            "{sum:?} of {want}"
        );
    }
    #[test]
    fn a_hard_blow_grinds_and_a_soft_one_does_not() {
        for (height, breaks) in [(2.0, false), (60.0, true)] {
            let mut all = vec![ground(), block([0.0, 0.0, height + 0.5], [0.5; 3], 2400.0)];
            all.extend(spares(40).into_iter().map(|solid| Body {
                solid,
                density: 2400.0,
                velocity: DVec3::ZERO,
                spin: DVec3::ZERO,
            }));
            let mut w =
                World::new(&all, &[], Settings { hard: 280.0, spares: 40, ..Default::default() }, 1.0 / 24.0).unwrap();
            let mut ground = vec![];
            for _ in 0..144 {
                w.advance().unwrap();
                ground.extend(w.ground().to_vec());
            }
            assert_eq!(!ground.is_empty(), breaks, "{height}: {ground:?}");
            if breaks {
                let c = w.centers();
                println!("{:?} at {:?}", ground, ground[0].into.iter().map(|i| c[*i as usize]).collect::<Vec<_>>());
                assert!(ground[0].body == 1 && ground[0].into.len() == PARTS && c[1].z < -900.0);
                let volume: f64 = ground[0].into.iter().map(|i| w.masses[*i as usize].volume).sum();
                assert!((volume - 1.0).abs() < 1e-9, "{volume}");
                for i in &ground[0].into {
                    let p = c[*i as usize];
                    assert!(p.z > 0.0 && p.z < 1.5 && p.length() < 20.0, "{p}");
                }
            }
        }
    }
    /// A reinforced floor dropped flat: the harder it lands, the smaller what is left of it. From low down it stays in
    /// one sheet.
    #[test]
    fn a_floor_breaks_smaller_the_farther_it_falls() {
        let drop = |height: f64, steel: f64| {
            let mut all = vec![ground()];
            let mut glue = vec![];
            for i in 0..25u32 {
                let (x, y) = (i % 5, i / 5);
                all.push(block([x as f64, y as f64, height + 0.125], [0.5, 0.5, 0.125], 2400.0));
                for (on, d, next) in [(x < 4, DVec3::X, 1), (y < 4, DVec3::Y, 5)] {
                    if on {
                        glue.push(Seam {
                            a: i + 1,
                            b: i + 1 + next,
                            center: DVec3::new(x as f64, y as f64, height + 0.125) + d * 0.5,
                            normal: d,
                            area: 0.25,
                            times: 1.0,
                            steel,
                        });
                    }
                }
            }
            all.extend(spares(300).into_iter().map(|solid| Body {
                solid,
                density: 2400.0,
                velocity: DVec3::ZERO,
                spin: DVec3::ZERO,
            }));
            let mut w = World::new(
                &all,
                &glue,
                Settings { strength: 3e6, shear: 4e6, hard: 280.0, spares: 300, ..Default::default() },
                1.0 / 24.0,
            )
            .unwrap();
            let (mut gone, mut sum) = (0, 0.0);
            for _ in 0..100 {
                w.advance().unwrap();
                gone += w.ground().len();
                sum += w.impacts().iter().map(|i| i.joules as f64).sum::<f64>();
            }
            let found = sum / (25.0 * 600.0) / (9.81 * height);
            println!("{height} m: {found:.3} of the energy");
            // Many contacts on one body: the force stored at the end of a step may be nothing, the blow is not.
            assert!((found - 1.0).abs() < 0.1, "{height} m: {found}");
            (gone, w.holding())
        };
        let all: Vec<_> = [3.0, 10.0, 60.0].map(|h| drop(h, 0.01)).into();
        println!("ground up and joints left, from 3, 10 and 60 m: {all:?}");
        assert!(all[0].0 == 0 && all[1].0 == 0 && all[2].0 > 12);
    }
    /// A block of 16 t at 20 m/s through a glued wall: what speed it keeps. `shift`: last places the weight of the wall
    /// is moved by.
    fn through_a_wall(steps: usize, shift: i32) -> f64 {
        let heavy = 2400.0 * (1.0 + shift as f64 * 2f64.powi_(-23));
        let mut all = vec![ground()];
        let mut glue = vec![];
        for i in 0..24u32 {
            let (x, z) = (i % 4, i / 4);
            all.push(block([x as f64, 0.0, z as f64 + 0.5], [0.5, 0.15, 0.5], heavy));
            for (on, d, next) in [(x < 3, DVec3::X, 1), (z < 5, DVec3::Z, 4)] {
                if on {
                    glue.push(Seam {
                        a: i + 1,
                        b: i + 1 + next,
                        center: DVec3::new(x as f64, 0.0, z as f64 + 0.5) + d * 0.5,
                        normal: d,
                        area: 0.3,
                        times: if next == 4 { 0.01 } else { 1.0 },
                        steel: 0.0,
                    });
                }
            }
            if z == 0 {
                glue.push(Seam {
                    a: 0,
                    b: i + 1,
                    center: DVec3::new(x as f64, 0.0, 0.0),
                    normal: DVec3::Z,
                    area: 0.3,
                    times: 0.01,
                    steel: 0.0,
                });
            }
        }
        let mut ball = block([1.5, -1.5, 4.6], [1.6, 0.4, 0.4], 7800.0);
        ball.velocity = DVec3::Y * 20.0;
        all.push(ball);
        let mut w = World::new(&all, &glue, Settings { steps, ..Default::default() }, 1.0 / 24.0).unwrap();
        // Breaking takes motion away and never adds any.
        let mut last = w.energy();
        for _ in 0..8 {
            w.advance().unwrap();
            let now = w.energy();
            assert!(now[1] < last[1] * 1.001 + 0.05, "{last:?} {now:?}");
            last = now;
        }
        println!(
            "{steps} steps: {:.2} m/s left, {} of {} joints, {} steps taken again, unsolved {:.4?}",
            w.motions()[25][0].y,
            w.holding(),
            glue.len(),
            w.retaken(),
            w.unsolved()
        );
        w.motions()[25][0].y
    }
    /// A 16 t block meets a wall it should go through: a wall must not take more momentum than its joints can hold,
    /// however few steps a frame has, even though it stands on the ground as one piece until it breaks.
    #[test]
    fn a_heavy_block_goes_through_a_weak_wall() {
        let (few, many) = (through_a_wall(4, 0), through_a_wall(16, 0));
        // 13.2, 13.8, 15.1, 15.0, 16.0 and 16.6 m/s with 2, 4, 8 ... 64 steps: few steps take too much from the block,
        // by a sixth.
        assert!(few > 12.0 && few < 19.0 && (few - many).abs() < 2.5, "{few} {many}");
    }
    /// The last digit of a weight must not decide what breaks.
    #[test]
    fn a_wall_breaks_the_same_whatever_the_last_digit() {
        let left = SHIFTS.map(|k| through_a_wall(4, k));
        let (lo, hi) = left.iter().fold((f64::MAX, f64::MIN), |a, b| (a.0.min(*b), a.1.max(*b)));
        assert!(hi - lo < 0.1, "{left:?}");
    }
    const SHIFTS: [i32; 9] = [0, 1, -1, 2, -2, 3, -3, 5, -7];
    /// An open contact adds neither force nor stiffness sideways, whether its two sides move exactly alike or not
    /// quite. A closed one sticks.
    #[test]
    fn open_contacts_do_not_grip() {
        let text = concat!(include_str!("rigid.metal"), include_str!("steel.metal"), "
kernel void try_press(device const Head *heads [[buffer(0)]], device const Touch *touches [[buffer(1)]], device const packed_float3 *moved [[buffer(2)]], device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float grip, hold; float3 F = press(heads[0], touches[i], float3(moved[i]), 0.6, grip, hold);
    out[i * 5] = F.x; out[i * 5 + 1] = F.y; out[i * 5 + 2] = F.z; out[i * 5 + 3] = grip; out[i * 5 + 4] = hold;
}");
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let queue = device.newCommandQueue().unwrap();
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(text), None)
            .map_err(|e| e.localizedDescription().to_string())
            .unwrap();
        let kernel = device
            .newComputePipelineStateWithFunction_error(
                &lib.newFunctionWithName(&NSString::from_str("try_press")).unwrap(),
            )
            .map_err(|e| e.localizedDescription().to_string())
            .unwrap();
        // The gap, how far the sides moved against each other, and whether it should grip.
        let cases: [(f32, [f32; 3], f32); 6] = [
            (0.01, [0.0; 3], 0.0),
            (0.01, [1e-9, 0.0, 0.0], 0.0),
            (0.01, [0.0, -1e-9, 0.0], 0.0),
            (0.0, [0.0; 3], 0.0),
            (-0.01, [0.0; 3], 1.0),
            (-0.01, [1e-9, 0.0, 0.0], 1.0),
        ];
        let head: Vec<u32> = [0, 1, 0, 1, 0, 0, 1f32.to_bits(), 1, 1e9f32.to_bits()].into();
        let k = [1.4e7f32, f32::from_bits(1.4e7f32.to_bits() + 1)];
        let touches: Vec<[f32; 12]> =
            k.iter().flat_map(|k| cases.map(|c| [0.0, 0.0, 0.0, *k, 0.0, 0.0, 0.0, *k, 0.0, 0.0, 0.0, c.0])).collect();
        let moved: Vec<[f32; 3]> = k.iter().flat_map(|_| cases.map(|c| c.1)).collect();
        fn raw<T: Copy>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
        }
        let put = |bytes: &[u8]| {
            let b = device.newBufferWithLength_options(bytes.len(), MTLResourceOptions::StorageModeShared).unwrap();
            World::view::<u8>(&b)[..bytes.len()].copy_from_slice(bytes);
            b
        };
        let buffers = [put(raw(&head)), put(raw(&touches)), put(raw(&moved)), put(&vec![0; moved.len() * 20])];
        let command = queue.commandBuffer().unwrap();
        let enc = command.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&kernel);
        for (i, b) in buffers.iter().enumerate() {
            unsafe {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: moved.len(), height: 1, depth: 1 },
            MTLSize { width: 1, height: 1, depth: 1 },
        );
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert!(command.error().is_none());
        for (i, got) in World::view::<[f32; 5]>(&buffers[3]).iter().take(moved.len()).enumerate() {
            let (gap, by, grip) = cases[i % cases.len()];
            assert_eq!(got[3], grip, "gap {gap} moved {by:?}: {got:?}");
            if gap >= 0.0 {
                assert_eq!(got[..3], [0.0; 3], "gap {gap} moved {by:?}");
            } else {
                assert!(got[2] < 0.0);
            }
        }
    }
    /// A glued block far from the origin breaks up as it lands turned: steps are taken again and again, each time with
    /// other clusters. No piece may jump: none gets farther in a frame than the fastest could.
    #[test]
    fn pieces_stay_where_they_are_when_steps_are_taken_again() {
        let turn = DQuat::from_euler(glam::EulerRot::XYZ, 0.5, 0.3, 0.2);
        let (mut all, mut glue) = (vec![ground()], vec![]);
        for i in 0..64u32 {
            let (x, y, z) = (i % 4, i / 4 % 4, i / 16);
            let at = DVec3::new(60.0 + x as f64, -40.0 + y as f64, 4.0 + z as f64);
            all.push(Body { velocity: turn * DVec3::new(0.0, 0.0, -40.0), ..block(at.to_array(), [0.5; 3], 2400.0) });
            for (on, d, next) in [(x < 3, DVec3::X, 1), (y < 3, DVec3::Y, 4), (z < 3, DVec3::Z, 16)] {
                if on {
                    glue.push(Seam {
                        a: i + 1,
                        b: i + 1 + next,
                        center: at + d * 0.5,
                        normal: d,
                        area: 1.0,
                        times: 1.0,
                        steel: 0.0,
                    });
                }
            }
        }
        let mut w =
            World::new(&all, &glue, Settings { strength: 3e5, shear: 3e5, ..Default::default() }, 1.0 / 24.0).unwrap();
        let first = w.energy();
        let mut worst = 0f64;
        for _ in 0..36 {
            let (was, before) = (w.centers(), w.motions());
            w.advance().unwrap();
            let fastest = before.iter().chain(&w.motions()).map(|v| v[0].length()).fold(0.0, f64::max);
            worst = was.iter().zip(w.centers()).map(|(a, b)| a.distance(b) - fastest / 24.0).fold(worst, f64::max);
        }
        let last = w.energy();
        println!(
            "{} steps taken again, {} of {} joints left, farthest jump {worst:.3} m, energy {first:.2?} to {last:.2?}",
            w.retaken(),
            w.holding(),
            glue.len()
        );
        assert!(w.retaken() > 3 && w.holding() < glue.len() / 2);
        assert!(worst < 0.1, "{worst}");
        assert!(last[0] + last[1] < first[0] + first[1]);
    }
    /// A wall under a strong, steady push from the side: every joint cracks; with steel it stays tied, without it the
    /// pieces part.
    #[test]
    fn a_reinforced_wall_holds_together_where_a_plain_one_parts() {
        let push = |steel: f64| {
            let mut all = vec![ground()];
            let mut glue = vec![];
            for i in 0..24u32 {
                let (x, z) = (i % 4, i / 4);
                let b = block([x as f64, 0.0, z as f64 + 0.5], [0.5, 0.15, 0.5], 2400.0);
                all.push(b);
                for (on, d, next) in [(x < 3, DVec3::X, 1), (z < 5, DVec3::Z, 4)] {
                    if on {
                        glue.push(Seam {
                            a: i + 1,
                            b: i + 1 + next,
                            center: DVec3::new(x as f64, 0.0, z as f64 + 0.5) + d * 0.5,
                            normal: d,
                            area: 0.3,
                            times: if next == 4 { 0.01 } else { 1.0 },
                            steel,
                        });
                    }
                }
                if z == 0 {
                    glue.push(Seam {
                        a: 0,
                        b: i + 1,
                        center: DVec3::new(x as f64, 0.0, 0.0),
                        normal: DVec3::Z,
                        area: 0.3,
                        times: 0.01,
                        steel,
                    });
                }
            }
            let mut w = World::new(
                &all,
                &glue,
                Settings { stretch: 1.0, gravity: DVec3::new(0.0, 6.0, -9.81), ..Default::default() },
                1.0 / 24.0,
            )
            .unwrap();
            for _ in 0..96 {
                w.advance().unwrap();
            }
            println!("steel {steel}: {} of {} joints, top {}", w.holding(), glue.len(), w.centers()[24]);
            // The widest gap that opened between rows that were joined, center to center.
            let c = w.centers();
            (0..20).map(|i| c[i + 1].distance(c[i + 5])).fold(0.0, f64::max)
        };
        let (plain, tied) = (push(0.0), push(0.01));
        println!("widest gap: plain {plain:.2} m, tied {tied:.2} m");
        // Centers start 1 m apart, and bars stretch by up to 1 m.
        assert!(tied < 2.1 && plain > tied + 0.5, "plain {plain} tied {tied}");
    }
    /// The pairs of the last step. They live on the card alone, so they are copied out first.
    fn pairs(w: &World) -> Vec<[u32; 2]> {
        let n = w.stats.pairs as usize;
        let to = w.queue.device().newBufferWithLength_options(n.max(1) * 8, MTLResourceOptions::StorageModeShared);
        let (to, command) = (to.unwrap(), w.queue.commandBuffer().unwrap());
        let enc = command.blitCommandEncoder().unwrap();
        // SAFETY: both are at least that long.
        unsafe { enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&w.b["pairs"], 0, &to, 0, n * 8) };
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert!(command.error().is_none());
        World::view::<[u32; 2]>(&to)[..n].to_vec()
    }
    /// More neighbors than there are slots: small stones on plates. Nothing dropped, and always the same.
    #[test]
    fn crowds_are_kept_whole_and_repeat_exactly() {
        let go = || {
            let mut all = vec![ground()];
            // Plates just small enough to live in the grid, under a heap of small stones. Blocks off to the side make
            // the grid that coarse.
            for i in 0..9 {
                all.push(block([(i % 3) as f64 * 1.42, (i / 3) as f64 * 1.42, 0.1], [0.7, 0.7, 0.1], 2400.0));
            }
            for i in 0..1700 {
                all.push(block([10.0 + (i % 40) as f64 * 0.5, (i / 40) as f64 * 0.5, 0.15], [0.15; 3], 2400.0));
            }
            for i in 0..1458 {
                let u = |k| 0.004 * uniform(i, k);
                all.push(block(
                    [
                        (i % 27) as f64 * 0.125 - 0.5 + u("x"),
                        (i / 27 % 27) as f64 * 0.125 - 0.5 + u("y"),
                        0.27 + (i / 729) as f64 * 0.13,
                    ],
                    [0.058, 0.058, 0.058 + u("a")],
                    2400.0,
                ));
            }
            let mut w = World::new(&all, &[], Settings { hard: 280.0, ..Default::default() }, 1.0 / 24.0).unwrap();
            let (mut lost, mut crowd) = (0, 0);
            for _ in 0..60 {
                w.advance().unwrap();
                lost += w.stats.lost;
                let mut each: HashMap<u32, usize> = HashMap::new();
                for [a, _] in pairs(&w) {
                    *each.entry(a).or_default() += 1;
                }
                crowd = crowd.max(each.into_values().max().unwrap_or(0));
            }
            println!("most neighbors: {crowd}");
            assert!(crowd > SLOTS, "{crowd}");
            (w.centers(), w.impacts().to_vec(), lost, w.stats)
        };
        let (a, b) = (go(), go());
        println!("{:?}", a.3);
        assert_eq!(a.2, 0);
        assert!(a.0 == b.0 && a.1 == b.1, "two runs differ");
    }
}
