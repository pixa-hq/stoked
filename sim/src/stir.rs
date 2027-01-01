//! What a field asks of its grains before every frame: where they stir, and which of them wake, sleep or leave. The
//! grains stay in the GPU's memory; only those that leave come down.
use crate::{
    grains::{Grains, Whole},
    heap::Kit,
    mesher::read,
    told::with_words,
};
use stoked_core::Diagnostic;

/// Matches `Ask` in stir.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Ask {
    n: [i32; 4],
    ahead: f32,
    calm: f32,
    loose: f32,
    count: u32,
    block: u32,
    pad: [u32; 3],
}
/// What tells rest from motion: slower than `calm`, m/s, is at rest; less than `loose` of the usual packing is loose.
#[derive(Clone, Copy)]
pub struct Rest {
    pub calm: f32,
    pub loose: f32,
}
/// Grains a thread looks after.
const BLOCK: usize = 256;

fn kit() -> Result<&'static Kit, Diagnostic> {
    static KIT: std::sync::OnceLock<Result<Kit, Diagnostic>> = std::sync::OnceLock::new();
    KIT.get_or_init(|| {
        Kit::new(
            &with_words(include_str!("stir.metal")),
            &["stir", "choose", "count_marks", "part", "clear_blocks", "mark_blocks", "count_blocks"],
        )
    })
    .as_ref()
    .map_err(Clone::clone)
}
impl Grains {
    fn ask(&self, ahead: f32, r: Rest) -> Ask {
        Ask {
            n: self.bed.nb,
            ahead,
            calm: r.calm,
            loose: r.loose,
            count: self.len() as u32,
            block: BLOCK as u32,
            pad: [0; 3],
        }
    }
    /// For each chunk of 4 x 4 x 4 nodes: how many packed grains move in it, and whether something on its way within
    /// `seconds` may need it to land in.
    pub fn stir(&self, seconds: f64, r: Rest) -> Result<[Vec<u32>; 2], Diagnostic> {
        let (kit, all) = (kit()?, self.bed.nb[3] as usize);
        if self.is_empty() {
            return Ok([vec![0; all], vec![0; all]]);
        }
        let (fast, near) = (kit.upload(&vec![0u32; all])?, kit.upload(&vec![0u32; all])?);
        kit.run(
            &self.ask((seconds / self.settings.cell) as f32, r),
            &[(0, self.len(), &[self.part("spot"), self.part("motion"), self.part("trait"), &fast, &near])],
        )?;
        Ok([read(&fast, all), read(&near, all)])
    }
    /// How many blocks of nodes the grains need: those they are in, and all around these.
    pub(crate) fn wanted(&self) -> Result<usize, Diagnostic> {
        let (kit, all) = (kit()?, self.bed.nb[3] as usize);
        let (on, wanted) = (kit.private(all * 4)?, kit.upload(&[0u32; 4])?);
        kit.run(
            &self.ask(0.0, Rest { calm: 0.0, loose: 0.0 }),
            &[
                (4, all, &[&on]),
                (5, self.len(), &[self.part("spot"), self.part("trait"), &on]),
                (6, all, &[&on, &wanted]),
            ],
        )?;
        Ok(read::<u32>(&wanted, 1)[0] as usize)
    }
    /// Wake the grains in chunks with 1 in `place`; hold those that have come to rest elsewhere, and give back those of
    /// them that are in no chunk with 2.
    pub fn rest(&mut self, place: &[u32], r: Rest) -> Result<Vec<Whole>, Diagnostic> {
        let n = self.len();
        assert_eq!(place.len(), self.bed.nb[3] as usize);
        if n == 0 {
            return Ok(vec![]);
        }
        let (kit, a, blocks) = (kit()?, self.ask(0.0, r), n.div_ceil(BLOCK));
        let (place, mark, count) = (kit.upload(place)?, kit.private(n * 4)?, kit.buffer(blocks * 12)?);
        let [spot, motion, state, traits] = ["spot", "motion", "state", "trait"].map(|k| self.part(k));
        kit.run(&a, &[(1, n, &[spot, motion, traits, &place, &mark]), (2, blocks, &[traits, &mark, &count])])?;
        let mut first: Vec<u32> = read(&count, blocks * 3);
        let mut sum = [0; 3];
        for c in first.chunks_exact_mut(3) {
            for (c, s) in c.iter_mut().zip(&mut sum) {
                *s += std::mem::replace(c, *s);
            }
        }
        let mut out = vec![];
        // Nothing gone, nothing leaves: they are where they should be.
        if sum[0] as usize != n {
            let (first, gone) = (kit.upload(&first)?, kit.buffer(sum[1] as usize * size_of::<Whole>())?);
            kit.run(
                &a,
                &[(
                    3,
                    blocks,
                    &[
                        spot,
                        motion,
                        state,
                        traits,
                        &mark,
                        &first,
                        self.part("spot2"),
                        self.part("motion2"),
                        self.part("state2"),
                        self.part("trait2"),
                        &gone,
                    ],
                )],
            )?;
            out = read(&gone, sum[1] as usize);
            self.swap();
        }
        self.sorted_anew(sum[0]);
        self.held = sum[2] > 0;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::grains::{HELD, Matter, Motion, ROOT, Settings, Spot, State, Trait};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use stoked_core::DVec3;
    /// Grains of every sort in one half of a box, some of them gone: the GPU answers as a plain walk through the list
    /// does, to the last bit and in the same order.
    #[test]
    fn grains_wake_and_sleep_as_they_would_one_by_one() {
        let make = || {
            let mut g = Grains::new(
                Settings { size: DVec3::new(1.3, 0.9, 0.7), cell: 0.02, ..Default::default() },
                &[Matter::default()],
            )
            .unwrap();
            let top = g.nodes().map(|n| n as f64);
            let all: Vec<Whole> = (0..70_001u64)
                .map(|i| {
                    let u = |k| stoked_core::rng::uniform_by(i, k) as f32;
                    let kind = if u(9) < 0.3 { HELD } else { 0 } | if u(10) < 0.1 { ROOT } else { 0 };
                    Whole {
                        spot: Spot {
                            x: [0, 1, 2].map(|a| u(a as u64) * top[a] as f32 * if a == 0 { 0.5 } else { 1.0 }),
                            id: i as u32,
                        },
                        motion: Motion {
                            v: [3, 4, 5].map(|k| (u(k) - 0.5) * if u(6) < 0.5 { 0.08 } else { 3.0 }),
                            q: [u(7); 9],
                        },
                        state: State { harm: u(8), ..Default::default() },
                        traits: Trait { born: if u(11) < 0.05 { u32::MAX } else { 0 }, vary: 1.0, dense: u(12), kind },
                    }
                })
                .collect();
            g.put(&all).unwrap();
            g
        };
        let r = Rest { calm: 0.04, loose: 0.35 };
        let (mut a, mut b) = (make(), make());
        let nb = a.bed.nb;
        let ahead = (1.0 / 24.0 / a.settings.cell) as f32;
        let chunk = |x: [f32; 3]| {
            let c = x.map(|x| (x / 4.0).floor() as i32);
            (0..3).all(|a| c[a] >= 0 && c[a] < nb[a]).then(|| ((c[2] * nb[1] + c[1]) * nb[0] + c[0]) as usize)
        };
        let speed = |w: &Whole| w.motion.v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let zeros = || (0..nb[3]).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        let (fast, near) = (zeros(), zeros());
        let [f, n] = b.stir(1.0 / 24.0, r).unwrap();
        a.sift(|w| {
            if w.traits.kind & HELD == 0 {
                let v = speed(w);
                if v > r.calm
                    && w.traits.dense > r.loose
                    && let Some(c) = chunk(w.spot.x)
                {
                    fast[c].fetch_add(1, Relaxed);
                }
                if v > r.calm || w.traits.dense < r.loose {
                    for k in 0..24 {
                        let t = (k >> 3) as f32 * 0.5 * ahead;
                        if let Some(c) = chunk(
                            [0, 1, 2]
                                .map(|a| w.spot.x[a] + w.motion.v[a] * t + if k >> a & 1 == 1 { 4.0 } else { -4.0 }),
                        ) {
                            near[c].store(1, Relaxed);
                        }
                    }
                }
            }
            true
        });
        let plain = |v: Vec<AtomicU32>| v.into_iter().map(|x| x.into_inner()).collect::<Vec<_>>();
        let (fast, near) = (plain(fast), plain(near));
        assert!(fast.iter().sum::<u32>() > 1000 && near.contains(&0) && near.contains(&1));
        assert!(f == fast && n == near);
        let place: Vec<u32> = (0..nb[3] as u64).map(|c| (stoked_core::rng::uniform_by(c, 77) * 3.0) as u32).collect();
        let mut old = a.sift(|w| {
            let c = chunk(w.spot.x).unwrap_or(usize::MAX);
            let at = place.get(c).copied().unwrap_or(0);
            if at == 1 {
                if w.traits.kind & ROOT == 0 {
                    w.traits.kind &= !HELD;
                }
                return true;
            }
            if w.traits.kind & HELD == 0 {
                if speed(w) > r.calm || w.traits.dense < r.loose || c == usize::MAX {
                    return true;
                }
                w.traits.kind |= HELD;
            }
            at == 2
        });
        let mut new = b.rest(&place, r).unwrap();
        let bits = |w: &Whole| -> [u32; 28] {
            let w = *w;
            let mut o = [0; 28];
            for (o, x) in o.iter_mut().zip(
                w.spot
                    .x
                    .iter()
                    .chain([&f32::from_bits(w.spot.id)])
                    .chain(&w.motion.v)
                    .chain(&w.motion.q)
                    .chain(&w.state.e)
                    .chain([
                        &w.state.gap,
                        &w.state.harm,
                        &f32::from_bits(w.traits.born),
                        &w.traits.vary,
                        &w.traits.dense,
                        &f32::from_bits(w.traits.kind),
                    ]),
            ) {
                *o = x.to_bits();
            }
            o
        };
        assert_eq!(a.wanted().unwrap(), a.wanted_one_by_one());
        assert_eq!(b.wanted().unwrap(), b.wanted_one_by_one());
        for v in [&mut old, &mut new] {
            v.sort_by_key(|w| w.spot.id);
        }
        assert!(old.len() > 1000 && a.len() > 1000 && a.len() == b.len() && a.held == b.held);
        assert!(old.iter().map(bits).eq(new.iter().map(bits)));
        let (left, kept) = (a.sift(|_| false), b.sift(|_| false));
        assert!(left.iter().map(bits).eq(kept.iter().map(bits)));
    }
}
