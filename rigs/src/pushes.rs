//! Water and the pieces of a rigid step moving each other: `pushed_by`.
//!
//! Many times a frame (`exchanges`) the pieces move under the push the water had on them last, then the water moves
//! around where they have got to, and its pressure on them is their next push. The water is computed again when the
//! shot is drawn, around the finished poses; it gives the same bits, for both go through `water::Run` in the same
//! beats.
//!
//! Water that has to make way for a piece adds to its mass. Handed over one beat late, that swings: each exchange turns
//! the error round and multiplies it by the mass of that water over the mass of the piece. So only a part of what is
//! new is taken over at once, 1 / (1 + that ratio) along each axis of the piece: a guess of that mass from its outline,
//! which for a body on its own comes to the same as moving water and piece together (Causin, Gerbeau and Nobile 2005 on
//! why it swings). In rest it changes nothing. Between a piece and the ground, or two pieces that close on each other,
//! far more water has to make way than the outline tells. That shows: the push turns round. How hard says how much less
//! to take over (Aitken's method). What is held back so is owed to the piece and paid over the next exchanges: no
//! momentum is lost.
use crate::water::{Basin, Load, Run};
use serde_json::json;
use std::collections::BTreeMap;
use stoked_core::math::Same;
use stoked_core::{
    DVec3, Diagnostic,
    scene::{Object, Pose, Scene},
};
use stoked_sim::{
    rigid::World,
    solid::Solid,
    water::{Carried, Push},
};

/// Water that moves with a plate, over density x short side squared x long side: 0.79 K, with K from 0.58 (square) to 1
/// (long strip); 0.67 for a cube (Brennen 1982, table of added masses).
const DRAGGED: f64 = 0.6;
/// Seconds of the steps that find how the water presses at the start. The third is taken: the first takes care of
/// speeds the water may be given.
const FEEL: f64 = 0.002;
/// So many exchanges in a row must turn a push round, by half the weight of what is pushed or more, before it is called
/// swinging.
const TURNS: usize = 6;
/// Share of what is owed that is paid at each exchange.
const PAID: f64 = 0.1;

/// How often in a row what is new has turned round without getting much smaller: then it feeds itself. Less than half
/// the weight of what is pushed does not matter.
pub(crate) fn turned(turns: usize, now: DVec3, last: DVec3, weight: f64) -> usize {
    if now.dot(last) < -0.8 * last.length_squared() && now.length() > 0.5 * weight { turns + 1 } else { 0 }
}

/// What a run depends on beyond the pieces, for its place among saved ones.
pub fn mark(scene: &Scene, basin: &Basin, beats: usize) -> String {
    let mut h = blake3::Hasher::new();
    for s in [stoked_sim::water::SOURCE, include_str!("pushes.rs"), include_str!("water.rs"), &basin.effect.code] {
        h.update(s.as_bytes());
    }
    h.update(format!("{:?} {beats} {:?}", basin.effect.header, basin.hits).as_bytes());
    let followed: Vec<&String> = basin.effect.header.follow.values().collect();
    let mut add = |o: &Object| {
        h.update(o.path.as_bytes());
        h.update(format!("{:?} {}", o.spin, o.offset_frames).as_bytes());
        for x in o
            .points
            .iter()
            .flat_map(|p| p.to_array())
            .chain(o.poses.iter().flat_map(|p| p.p.to_array().into_iter().chain(p.q.to_array())))
        {
            h.update(&x.to_le_bytes());
        }
        for i in o.triangles.iter().flatten() {
            h.update(&i.to_le_bytes());
        }
    };
    for o in scene.objects.iter().filter(|o| !o.ghost || basin.hits.contains(&o.path) || followed.contains(&&o.path)) {
        add(o);
    }
    for o in &basin.pools {
        add(o);
    }
    for (o, v) in &basin.inflows {
        add(o);
        let _ = v;
    }
    h.finalize().to_hex()[..32].into()
}

/// Pieces of one cluster: along the axes the set was built in, how much of a new push it takes at once, and of a new
/// moment.
struct Part {
    members: Vec<usize>,
    eager: DVec3,
    turning: f64,
    weight: f64,
    last: DVec3,
    turns: usize,
    /// Share of `eager` that proved right, and the moments that were new last.
    ease: f64,
    spun: DVec3,
    /// Half its middle side, m.
    wide: f64,
}

/// How the water presses on the pieces before anything has moved. In a run of its own: the real one must begin
/// untouched, as it does when the shot is drawn. Then the lift of water under those that stand on the ground without
/// being joined to it. `parts`: of the pieces, from `World::parts`.
pub fn feel(scene: &Scene, basin: &Basin, parts: &[(u32, bool)]) -> Result<[Vec<Push>; 2], Diagnostic> {
    let (mut run, density) = (Run::new(scene, basin)?, basin.effect.header.density);
    let clock = stoked_core::time::Clock { fps: scene.fps, start: scene.frames[0] };
    for _ in 0..2 {
        run.water.advance(FEEL, &scene.objects, &clock)?;
    }
    run.water.take_pushes(density);
    run.water.take_lifts(density);
    run.water.advance(FEEL, &scene.objects, &clock)?;
    let rate = |p: &Push| p.map(|x| x / FEEL);
    let push = run.water.take_pushes(density)[1..].iter().map(rate).collect();
    Ok([
        push,
        run.water
            .take_lifts(density)
            .iter()
            .zip(parts)
            .map(|(p, (_, free))| if *free { rate(p) } else { Push::default() })
            .collect(),
    ])
}
/// Hand a push to the pieces.
pub fn press(world: &mut World, [push, lift]: [&[Push]; 2]) -> Result<(), Diagnostic> {
    world.push(
        &push
            .iter()
            .zip(lift)
            .map(|(a, b)| [a[0] + b[0], a[1] + b[1]])
            .enumerate()
            .filter(|(_, p)| p[0] != DVec3::ZERO || p[1] != DVec3::ZERO)
            .map(|(i, p)| (i, p[0], p[1]))
            .collect::<Vec<_>>(),
    )
}

pub struct Flow<'a> {
    run: Run<'a>,
    density: f64,
    beat: f64,
    at: i32,
    names: Vec<String>,
    mass: Vec<f64>,
    bounds: Vec<[DVec3; 2]>,
    /// Force and moment on each piece now.
    push: Vec<Push>,
    /// What lifts those that only stand on the ground, on top of it.
    lift: Vec<Push>,
    /// Push that was held back, times exchanges.
    owed: Vec<Push>,
    /// What the pieces are pushed with, that paid back included.
    held: Vec<Push>,
    grouped: Vec<(u32, bool)>,
    parts: Vec<Part>,
    pub start: Vec<Push>,
    given: DVec3,
    taken: DVec3,
    thin: Vec<usize>,
    most_dragged: f64,
    /// `STOKED_PUSHES=1`: every push of every part, one line each.
    trace: bool,
    swings: Option<(usize, usize, i32)>,
    most: f64,
}
impl<'a> Flow<'a> {
    /// `basin` carries the pieces as they stand; `mass` and `names` are theirs, and `start` how they are pushed now,
    /// from `feel`.
    pub fn new(
        scene: &'a Scene,
        basin: &'a Basin,
        solids: &[&Solid],
        mass: Vec<f64>,
        names: Vec<String>,
        [start, lift]: [Vec<Push>; 2],
    ) -> Result<Self, Diagnostic> {
        let density = basin.effect.header.density;
        let load = basin.carried.as_ref().expect("a flow has pieces to push");
        let beat = scene.fps.1 as f64 / scene.fps.0 as f64 / load.beats as f64;
        let cell = basin.effect.header.cell;
        let width = |s: &Solid| {
            s.sides
                .iter()
                .map(|f| s.points().map(|p| (f.points[0] - p).dot(f.normal)).fold(0.0, f64::max))
                .fold(f64::INFINITY, f64::min)
        };
        let thin = (0..solids.len()).filter(|i| width(solids[*i]) < 1.5 * cell).collect();
        Ok(Self {
            run: Run::new(scene, basin)?,
            density,
            beat,
            at: scene.frames[0],
            names,
            bounds: solids.iter().map(|s| s.bounds()).collect(),
            push: start.clone(),
            held: start.clone(),
            lift,
            owed: vec![Push::default(); mass.len()],
            grouped: vec![],
            parts: vec![],
            mass,
            given: start.iter().map(|p| p[0]).sum::<DVec3>() * beat,
            taken: DVec3::ZERO,
            start,
            thin,
            most_dragged: 0.0,
            trace: std::env::var_os("STOKED_PUSHES").is_some(),
            swings: None,
            most: 0.0,
        })
    }
    /// The pieces have moved on by one beat, the `beat`th of the way to `frame`, and stand at `poses`: let the water
    /// follow, and push them anew.
    pub fn follow(&mut self, world: &mut World, poses: &[Pose], beat: usize, frame: i32) -> Result<(), Diagnostic> {
        self.at = frame;
        for (c, p) in self.run.water.carried.iter_mut().zip(poses) {
            c.poses.push(*p);
        }
        self.taken += self.held.iter().map(|p| p[0]).sum::<DVec3>() * self.beat;
        self.run.beat(beat)?;
        let got: Vec<Push> = self.run.water.take_pushes(self.density)[1..].to_vec();
        let lifts = self.run.water.take_lifts(self.density);
        self.given += got.iter().map(|p| p[0]).sum::<DVec3>();
        self.group(world);
        for part in &mut self.parts {
            let (q, free) = (poses[part.members[0]].q, part.weight > 0.0);
            let (mut off, mut spin, mut size) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
            for &i in &part.members {
                let new = got[i].map(|x| x / self.beat);
                off += new[0] - self.push[i][0];
                spin += new[1] - self.push[i][1];
                size += new[0];
            }
            self.most = self.most.max(size.length());
            // Turned round, and by enough to matter against its weight: so much too much was taken over last time.
            let over = |now: DVec3, last: DVec3, much: f64| {
                if now.dot(last) < 0.0 && now.length() > 0.5 * much {
                    let d = now - last;
                    -last.dot(d) / d.length_squared()
                } else {
                    1.25
                }
            };
            part.ease = if free {
                (part.ease * over(off, part.last, part.weight).min(over(spin, part.spun, part.weight * part.wide)))
                    .clamp(0.02, 1.0)
            } else {
                1.0
            };
            let (eager, turning) = (part.eager * part.ease, part.turning * part.ease);
            let blend = |old: Push, new: Push| {
                [old[0] + q * ((q.conjugate() * (new[0] - old[0])) * eager), old[1] + (new[1] - old[1]) * turning]
            };
            for &i in &part.members {
                let new = got[i].map(|x| x / self.beat);
                self.push[i] = blend(self.push[i], new);
                // All that is not handed over now is owed, so no momentum is made or lost. Something light is paid
                // slower, for what it is paid moves the water too.
                for k in 0..2 {
                    self.owed[i][k] += new[k] - self.push[i][k];
                    let pay = self.owed[i][k] * (PAID * part.turning);
                    self.owed[i][k] -= pay;
                    self.held[i][k] = self.push[i][k] + pay;
                }
                self.lift[i] =
                    if free { blend(self.lift[i], lifts[i].map(|x| x / self.beat)) } else { Push::default() };
            }
            if free {
                part.turns = turned(part.turns, off, part.last, part.weight);
                (part.last, part.spun) = (off, spin);
                if part.turns >= TURNS
                    && !part.members.iter().all(|i| self.thin.contains(i))
                    && self.swings.is_none_or(|s| part.turns > s.1)
                {
                    self.swings = Some((part.members[0], part.turns, frame));
                }
            }
            if self.trace {
                let (i, c) = (part.members[0], self.run.water.carried[part.members[0]].middle);
                let v = |p: &Push| p[0].to_array();
                eprintln!(
                    "push {frame}.{beat} {} #{i} of {}, {:.2} kg at {:.3?} turned {:.3?}: water gives {:.1?} N, handed over {:.1?}, owed {:.1?}, lift {:.1?}, moment {:.2?}, ease {:.2}",
                    self.names[i],
                    part.members.len(),
                    part.weight / 9.81,
                    poses[i].point(c).to_array(),
                    poses[i].q.to_scaled_axis().to_array(),
                    size.to_array(),
                    v(&self.held[i]),
                    v(&self.owed[i]),
                    v(&self.lift[i]),
                    self.push[i][1].to_array(),
                    part.ease
                );
            }
        }
        press(world, [&self.held, &self.lift])
    }
    /// Who hangs together now. Only looked at again when that has changed.
    fn group(&mut self, world: &World) {
        let now = &world.parts()[..self.mass.len()];
        if now == self.grouped {
            return;
        }
        self.grouped = now.to_vec();
        let mut all: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, (c, _)) in now.iter().enumerate() {
            all.entry(*c).or_default().push(i);
        }
        let old: BTreeMap<usize, (DVec3, usize, f64, DVec3)> =
            self.parts.iter().map(|p| (p.members[0], (p.last, p.turns, p.ease, p.spun))).collect();
        self.parts = all
            .into_values()
            .map(|members| {
                let (last, turns, ease, spun) =
                    old.get(&members[0]).copied().unwrap_or((DVec3::ZERO, 0, 1.0, DVec3::ZERO));
                if !now[members[0]].1 {
                    return Part {
                        members,
                        eager: DVec3::ONE,
                        turning: 1.0,
                        weight: 0.0,
                        last,
                        turns,
                        ease,
                        spun,
                        wide: 0.0,
                    };
                }
                let [lo, hi] = members.iter().fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |[a, b], i| {
                    [a.min(self.bounds[*i][0]), b.max(self.bounds[*i][1])]
                });
                let (d, mass) = (hi - lo, members.iter().map(|i| self.mass[*i]).sum::<f64>());
                let dragged = DVec3::from_array([0, 1, 2].map(|a| {
                    let (x, y) = (d[(a + 1) % 3], d[(a + 2) % 3]);
                    DRAGGED * self.density * x.min(y).powi_(2) * x.max(y) / mass
                }));
                self.most_dragged = self.most_dragged.max(dragged.max_element());
                Part {
                    members,
                    eager: DVec3::ONE / (DVec3::ONE + dragged),
                    turning: 1.0 / (1.0 + dragged.max_element()),
                    weight: 9.81 * mass,
                    last,
                    turns,
                    ease,
                    spun,
                    wide: 0.5 * (d.x + d.y + d.z - d.max_element() - d.min_element()),
                }
            })
            .collect();
    }
    /// Numbers to judge it by, for the report. `at_start`: how hard the water presses on each object before anything
    /// moves, kN: the first thing to hold against a sum by hand.
    pub fn report(&self, by: &str, beats: usize) -> serde_json::Value {
        let round = |v: DVec3| v.to_array().map(|x| (x * 10.0).round() / 10.0);
        let mut all: BTreeMap<&str, DVec3> = BTreeMap::new();
        for (n, p) in self.names.iter().zip(&self.start) {
            *all.entry(n).or_default() += p[0] / 1000.0;
        }
        let mut all: Vec<(&str, DVec3)> = all.into_iter().filter(|x| x.1.length() > 0.0).collect();
        all.sort_by(|a, b| b.1.length().total_cmp(&a.1.length()));
        json!({"by": by, "exchanges": beats, "at_start_kn": all.iter().take(8).map(|(n, f)| (n.to_string(), json!(f.to_array().map(|x| (x * 1000.0).round() / 1000.0)))).collect::<serde_json::Map<_, _>>(),
            "most_on_one_kn": (self.most / 10.0).round() / 100.0, "given_ns": round(self.given), "taken_ns": round(self.taken), "most_dragged_along": (self.most_dragged * 100.0).round() / 100.0,
            "squeezed_cells": self.run.water.gave_in, "thin": self.thin.len(), "water_seconds": (self.run.seconds * 10.0).round() / 10.0, "fastest_mps": (self.run.fastest * 10.0).round() / 10.0,
            "said": self.said(by)})
    }
    /// Warnings.
    fn said(&self, by: &str) -> Vec<String> {
        let mut out = vec![];
        if let Some(i) = self.thin.first() {
            out.push(format!("PUSHED_TOO_THIN: {} pieces, such as {}, are thinner than 1.5 cells of {by} ({} m): water gets through them and pushes them too little. Use a `cell` of half their thickness, or thicker pieces", self.thin.len(), self.names[*i], self.run.water.grid.h));
        }
        if let Some((i, turns, frame)) = self.swings {
            out.push(format!("PUSH_SWINGS: the push of {by} on {} turned round in {turns} exchanges in a row, in frame {frame}, and hardly got smaller: it feeds itself. Double `exchanges` (and `steps`); very light or wide, flat pieces in deep water are the usual cause", self.names[i]));
        }
        out
    }
}

/// The pieces as the water meets them: their plain shapes, standing at `poses`.
pub fn load(solids: &[&Solid], poses: Vec<Vec<Pose>>, beats: usize) -> Load {
    Load {
        pieces: solids
            .iter()
            .zip(poses)
            .map(|(s, poses)| Carried { solid: (*s).clone(), poses, middle: s.mass().center })
            .collect(),
        beats,
    }
}
