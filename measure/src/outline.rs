//! Where a cloud ends, frame by frame: left, right, top and foot. For soft clouds and grainy film, and only where it
//! can be told.
//!
//! The picture is judged in blocks of 4 x 4 pixels, evened out over five frames, so grain does not count. A block
//! belongs to the cloud if it looks unlike the first pictures. An end is doubtful if the scenery beyond it looks like
//! the cloud itself (snow behind snow), if the cloud thins out so slowly that its end depends on the threshold, or, for
//! the foot, if the lowest part shows no shapes of its own: it may be the cloud's shadow.
use super::{clip::Clip, middle};
use rayon::prelude::*;

/// The names of the ends, in the order used everywhere.
pub const ENDS: [&str; 4] = ["left", "right", "top", "foot"];
const B: usize = 4;
/// Share of the picture by which an end may be vague and still count.
const VAGUE: f32 = 0.05;

/// Why an end may be wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Doubt {
    None,
    NoCloud,
    OutOfPicture,
    LikeScenery,
    Vague,
    MaybeShadow,
}
impl Doubt {
    /// The same in words.
    pub fn say(self) -> &'static str {
        match self {
            Doubt::None => "clear",
            Doubt::NoCloud => "no cloud, or none that has grown past where it was in the first picture",
            Doubt::OutOfPicture => "the cloud reaches the edge of the picture",
            Doubt::LikeScenery => {
                "the scenery beyond it has the cloud's own color, so the cloud may go on there unseen"
            }
            Doubt::Vague => "the cloud fades out too slowly to say where it ends",
            Doubt::MaybeShadow => {
                "the lowest part is even and has no shapes of its own: it may be the cloud's shadow, not the cloud"
            }
        }
    }
}
/// One end in one frame: share of the picture from the left or top, how far off it may be, and why it may be wrong.
#[derive(Clone, Copy, Debug)]
pub struct End {
    pub at: f32,
    pub slack: f32,
    pub doubt: Doubt,
}
impl End {
    /// Can it be used?
    pub fn known(&self) -> bool {
        self.at.is_finite() && matches!(self.doubt, Doubt::None | Doubt::OutOfPicture)
    }
}
/// The four ends in every frame, in the order of `ENDS`.
pub struct Outline {
    pub ends: Vec<[End; 4]>,
}

type Cells = Vec<[f32; 3]>;
fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
}
fn gray(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}
fn around(x: usize, y: usize, w: usize, h: usize, r: usize) -> impl Iterator<Item = usize> {
    (y.saturating_sub(r)..(y + r + 1).min(h))
        .flat_map(move |j| (x.saturating_sub(r)..(x + r + 1).min(w)).map(move |i| j * w + i))
}
/// What at least half of the neighbors are.
fn settle(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    (0..w * h)
        .map(|i| {
            let (mut a, mut n) = (0, 0);
            for j in around(i % w, i / w, w, h, 1) {
                a += m[j] as usize;
                n += 1;
            }
            a * 2 > n
        })
        .collect()
}
/// The largest piece, and others at least a quarter as large.
fn pieces(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut of = vec![0usize; w * h];
    let mut sizes = vec![0usize];
    for i in 0..w * h {
        if !m[i] || of[i] != 0 {
            continue;
        }
        let (id, mut todo, mut n) = (sizes.len(), vec![i], 0);
        of[i] = id;
        while let Some(j) = todo.pop() {
            n += 1;
            for k in around(j % w, j / w, w, h, 1) {
                if m[k] && of[k] == 0 {
                    of[k] = id;
                    todo.push(k);
                }
            }
        }
        sizes.push(n);
    }
    let most = *sizes.iter().max().unwrap();
    of.iter().map(|o| *o != 0 && sizes[*o] * 4 >= most && sizes[*o] * 200 >= w * h).collect()
}
/// Where 1.5% of the mask lies beyond, on each side, in blocks.
fn ends(m: &[bool], w: usize, h: usize) -> Option<[f32; 4]> {
    let (mut xs, mut ys, mut n) = (vec![0usize; w], vec![0usize; h], 0);
    for (i, b) in m.iter().enumerate() {
        if *b {
            xs[i % w] += 1;
            ys[i / w] += 1;
            n += 1;
        }
    }
    if n * 200 < w * h {
        return None;
    }
    let first = |v: &[usize], back: bool| {
        let (mut s, l) = (0, v.len());
        (0..l)
            .find(|i| {
                s += v[if back { l - 1 - i } else { *i }];
                s as f32 > n as f32 * 0.015
            })
            .unwrap_or(0) as f32
    };
    Some([first(&xs, false), w as f32 - first(&xs, true), first(&ys, false), h as f32 - first(&ys, true)])
}

/// `seen`: what the camera saw, by pixel. `only`: where the cloud can be at all, if something else moves too.
pub fn of(clip: &Clip, seen: &[Vec<bool>], only: Option<&[Vec<bool>]>) -> Outline {
    let (w, h, n) = (clip.w / B, clip.h / B, clip.frames.len());
    let raw: Vec<Cells> = clip
        .frames
        .par_iter()
        .map(|f| {
            (0..w * h)
                .map(|i| {
                    let mut s = [0f32; 3];
                    for y in 0..B {
                        let o = ((i / w * B + y) * clip.w + i % w * B) * 3;
                        for p in f[o..o + B * 3].chunks_exact(3) {
                            for c in 0..3 {
                                s[c] += p[c] as f32;
                            }
                        }
                    }
                    s.map(|x| x / (B * B) as f32)
                })
                .collect()
        })
        .collect();
    let near = |k: usize, r: usize| k.saturating_sub(r)..(k + r + 1).min(n);
    let even: Vec<Cells> = (0..n)
        .into_par_iter()
        .map(|k| {
            (0..w * h)
                .map(|i| std::array::from_fn(|c| middle(near(k, 2).map(|j| raw[j][i][c]).collect(), 0.5)))
                .collect()
        })
        .collect();
    let base = &even[0];
    // Grain that is left, from the calmer part of the picture.
    let left = middle(
        (1..n / 3)
            .flat_map(|k| (0..w * h).step_by(3).map(move |i| (k, i)))
            .map(|(k, i)| apart(even[3 * k][i], even[3 * k - 3][i]))
            .collect(),
        0.3,
    );
    let least = (4.0 * if left.is_finite() { left } else { 0.0 }).clamp(6.0, 30.0);
    // Brightness against the neighbors inside the mask, whose own edge is not a shape.
    let own = |c: &Cells, m: &[bool], i: usize| {
        let (mut s, mut n) = (0.0, 0.0);
        for j in around(i % w, i / w, w, h, 1).filter(|j| m[*j]) {
            s += gray(c[j]);
            n += 1.0f32;
        }
        (gray(c[i]) - s / n.max(1.0), s / n.max(1.0))
    };
    let ends = (0..n)
        .into_par_iter()
        .map(|k| {
            let cells = &even[k];
            let may: Vec<bool> = (0..w * h)
                .map(|i| {
                    let p = (i / w * B + B / 2) * clip.w + i % w * B + B / 2;
                    seen[k][p] && only.is_none_or(|o| o[k][p])
                })
                .collect();
            let mask = |t: f32| {
                pieces(
                    &settle(&(0..w * h).map(|i| may[i] && apart(cells[i], base[i]) > t).collect::<Vec<_>>(), w, h),
                    w,
                    h,
                )
            };
            let m = mask(least);
            let none = [End { at: f32::NAN, slack: 0.0, doubt: Doubt::NoCloud }; 4];
            let Some(at) = ends(&m, w, h) else { return none };
            // With twice the threshold a clear edge stays where it is.
            let strict = ends(&mask(2.0 * least), w, h);
            // The lowest row where the picture has shapes that were not there before. Blocks half in, half out would
            // look like one.
            let shapes: Vec<bool> = (0..w * h)
                .map(|i| {
                    let ((a, am), (b, bm)) = (own(cells, &m, i), own(base, &m, i));
                    around(i % w, i / w, w, h, 2).all(|j| m[j])
                        && (a - b * (am / bm.max(1.0)).min(1.5)).abs() > 0.35 * least
                })
                .collect();
            let shaped = {
                let busy: Vec<bool> = (0..w * h)
                    .map(|i| m[i] && around(i % w, i / w, w, h, 1).filter(|j| shapes[*j]).count() >= 3)
                    .collect();
                self::ends(&busy, w, h)
            };
            std::array::from_fn(|e| {
                let long = if e < 2 { w } else { h } as f32;
                let back = e % 2 == 1;
                let edge = at[e];
                let slack = strict.map_or(1.0, |s| (s[e] - edge).abs() / long);
                let end = |slack: f32, doubt: Doubt| End { at: edge / long, slack, doubt };
                if if back { edge >= long - 1.0 } else { edge <= 1.0 } {
                    return end(0.0, Doubt::OutOfPicture);
                }
                // Steps from the end into the cloud, negative beyond it.
                let depth = |i: usize| {
                    let p = if e < 2 { i % w } else { i / w } as f32 + 0.5;
                    if back { edge - p } else { p - edge }
                };
                let reach = (long * 0.12).max(3.0);
                let inside: Vec<[f32; 3]> =
                    (0..w * h).filter(|i| m[*i] && (0.0..reach).contains(&depth(*i))).map(|i| cells[i]).collect();
                // Only beside the outermost part, or a sky far from it would speak for snow next to it.
                let over = |i: usize| if e < 2 { i / w } else { i % w };
                let tip: Vec<usize> =
                    (0..w * h).filter(|i| m[*i] && (0.0..reach / 2.0).contains(&depth(*i))).map(over).collect();
                let (lo, hi) = (tip.iter().min().copied().unwrap_or(0), tip.iter().max().copied().unwrap_or(0));
                let beyond: Vec<[f32; 3]> = (0..w * h)
                    .filter(|i| (-reach..0.0).contains(&depth(*i)) && (lo..=hi).contains(&over(*i)))
                    .map(|i| base[i])
                    .collect();
                if inside.is_empty() || beyond.is_empty() {
                    return end(slack, Doubt::Vague);
                }
                let hidden = beyond
                    .iter()
                    .filter(|b| inside.iter().filter(|c| apart(**b, **c) <= least).count() * 4 > inside.len())
                    .count();
                if hidden * 3 > beyond.len() {
                    return end(slack.max(VAGUE), Doubt::LikeScenery);
                }
                if slack > VAGUE {
                    return end(slack, Doubt::Vague);
                }
                if e == 3 {
                    let gap = shaped.map_or(1.0, |s| (edge - s[3]) / long);
                    if gap > VAGUE.max(2.5 / long) {
                        return end(gap, Doubt::MaybeShadow);
                    }
                }
                end(slack, Doubt::None)
            })
        })
        .collect::<Vec<[End; 4]>>();
    // Steady over a third of a second.
    let r = (clip.fps / 6.0).round() as usize;
    let ends = (0..n)
        .map(|k| {
            std::array::from_fn(|e| {
                let v: Vec<f32> = near(k, r).map(|j| ends[j][e].at).filter(|x| x.is_finite()).collect();
                End { at: if ends[k][e].at.is_finite() { middle(v, 0.5) } else { f32::NAN }, ..ends[k][e] }
            })
        })
        .collect();
    Outline { ends }
}

impl Outline {
    /// The commonest reason why an end cannot be told, and in what share of the frames with a cloud it cannot.
    pub fn doubts(&self, e: usize) -> Option<(Doubt, f32)> {
        let there: Vec<&End> = self.ends.iter().map(|x| &x[e]).filter(|x| x.at.is_finite()).collect();
        if there.is_empty() {
            return Some((Doubt::NoCloud, 1.0));
        }
        let bad: Vec<Doubt> = there.iter().filter(|x| !x.known()).map(|x| x.doubt).collect();
        let most = [Doubt::LikeScenery, Doubt::Vague, Doubt::MaybeShadow]
            .into_iter()
            .max_by_key(|d| bad.iter().filter(|b| *b == d).count())?;
        (!bad.is_empty()).then_some((most, bad.len() as f32 / there.len() as f32))
    }
}
