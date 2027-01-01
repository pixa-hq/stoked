//! What happens in one clip: what moves, what new material appears, and how it looks.
use super::{
    Gray, Sim,
    camera::{GRID, cells},
    clip::Clip,
    middle, seek,
};
use rayon::prelude::*;

const R: i32 = 8;
/// Sizes at which detail is measured, as pixels of a picture 640 wide.
pub const SIZES: [usize; 4] = [1, 3, 7, 15];

/// How far each pixel of frame `a` is outside the range of colors around the same spot in frame `b`, so that
/// half a pixel of jitter along an edge does not count.
pub fn change(clip: &Clip, a: usize, b: usize) -> Vec<f32> {
    against(&clip.frames[a], &spread(&clip.frames[b], clip.w, clip.h), clip.w, clip.h)
}
struct Spread {
    lo: Vec<u8>,
    hi: Vec<u8>,
}
fn spread(f: &[u8], w: usize, h: usize) -> Spread {
    let run = |pick: fn(u8, u8) -> u8| {
        let mut a = f.to_vec();
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let i = (y * w + x) * 3 + c;
                    if x > 0 {
                        a[i] = pick(a[i], f[i - 3]);
                    }
                    if x + 1 < w {
                        a[i] = pick(a[i], f[i + 3]);
                    }
                }
            }
        }
        let mut b = a.clone();
        for y in 0..h {
            if y > 0 {
                for i in y * w * 3..(y + 1) * w * 3 {
                    b[i] = pick(b[i], a[i - w * 3]);
                }
            }
            if y + 1 < h {
                for i in y * w * 3..(y + 1) * w * 3 {
                    b[i] = pick(b[i], a[i + w * 3]);
                }
            }
        }
        b
    };
    Spread { lo: run(u8::min), hi: run(u8::max) }
}
fn against(f: &[u8], s: &Spread, w: usize, h: usize) -> Vec<f32> {
    let raw: Vec<f32> = (0..w * h)
        .map(|i| {
            (0..3)
                .map(|c| {
                    let k = i * 3 + c;
                    f[k].saturating_sub(s.hi[k]).max(s.lo[k].saturating_sub(f[k]))
                })
                .max()
                .unwrap() as f32
        })
        .collect();
    blur(&raw, w, h, 1)
}
/// The least or most of each pixel and the eight around it.
fn reach(v: &[f32], w: usize, h: usize, pick: fn(f32, f32) -> f32) -> Vec<f32> {
    let mut a = v.to_vec();
    for y in 0..h {
        let row = y * w;
        for x in 1..w - 1 {
            a[row + x] = pick(pick(v[row + x - 1], v[row + x]), v[row + x + 1]);
        }
    }
    let mut b = a.clone();
    for i in w..w * (h - 1) {
        b[i] = pick(pick(a[i - w], a[i]), a[i + w]);
    }
    b
}
/// Box blur of side 2 r + 1.
pub fn blur(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return v.to_vec();
    }
    let mut a = vec![0f32; w * h];
    for y in 0..h {
        let row = &v[y * w..(y + 1) * w];
        let mut s: f32 = row[..r.min(w)].iter().sum();
        for x in 0..w {
            if x + r < w {
                s += row[x + r];
            }
            if x > r {
                s -= row[x - r - 1];
            }
            a[y * w + x] = s / ((x + r).min(w - 1) - x.saturating_sub(r) + 1) as f32;
        }
    }
    let mut b = vec![0f32; w * h];
    let mut s = vec![0f32; w];
    for y in 0..r.min(h) {
        for x in 0..w {
            s[x] += a[y * w + x];
        }
    }
    for y in 0..h {
        if y + r < h {
            for x in 0..w {
                s[x] += a[(y + r) * w + x];
            }
        }
        if y > r {
            for x in 0..w {
                s[x] -= a[(y - r - 1) * w + x];
            }
        }
        let n = ((y + r).min(h - 1) - y.saturating_sub(r) + 1) as f32;
        for x in 0..w {
            b[y * w + x] = s[x] / n;
        }
    }
    b
}
/// Grow (share small) or shrink (share near 1) a mask by about `r`.
fn grow(m: &[bool], w: usize, h: usize, r: usize, share: f32) -> Vec<bool> {
    let f: Vec<f32> = m.iter().map(|b| *b as u8 as f32).collect();
    blur(&f, w, h, r).into_iter().map(|x| x > share).collect()
}

/// A patch of the first picture followed through the clip: where it is in each frame, while it can be seen.
pub struct Track {
    pub x: f32,
    pub y: f32,
    pub at: Vec<Option<(f32, f32)>>,
}
/// A place where new material came up on its own, not by spreading from material already there.
#[derive(Clone, Debug, PartialEq)]
pub struct Burst {
    pub frame: usize,
    pub x: f32,
    pub y: f32,
    pub size: f32,
}
/// How the material looks in one frame. Brightness 0-255; `detail` is contrast at each of SIZES as percent of
/// brightness.
#[derive(Clone, Debug)]
pub struct Skin {
    pub frame: usize,
    pub dark: f32,
    pub mid: f32,
    pub light: f32,
    pub rgb: [f32; 3],
    pub detail: [f32; 4],
    pub edge: f32,
}
/// How far a named or automatic region has moved, as shares of the picture.
pub struct Region {
    pub name: String,
    pub frame: [f32; 4],
    pub at: Vec<Option<(f32, f32)>>,
}

/// All that is measured in one clip.
pub struct Study {
    pub fps: f64,
    pub n: usize,
    w: usize,
    h: usize,
    /// All that was followed, and which of it belongs to the subject.
    pub tracks: Vec<Track>,
    is_body: Vec<bool>,
    /// The largest thing that moves as one: turn in degrees and shift of its middle, per frame.
    pub body: Vec<Option<(f32, f32, f32)>>,
    pub body_box: Option<[f32; 4]>,
    /// When a good part of it is on its way.
    pub moves: Option<usize>,
    /// When and where the first small part of it goes, four patches or more side by side. A slow failure begins there
    /// long before `moves`.
    pub begins: Option<(usize, [f32; 4])>,
    /// In each cell of `STREAMS`, when what is there of the subject starts.
    pub starts: Vec<Option<usize>>,
    pub regions: Vec<Region>,
    /// Share of the picture under new material, and its left, right and top ends.
    pub area: Vec<f32>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub top: Vec<f32>,
    pub bursts: Vec<Burst>,
    pub cover: Vec<Vec<f32>>,
    /// First frame in which each grid cell changed for good, by motion or by material.
    pub first: Vec<Option<usize>>,
    pub skin: Vec<Skin>,
    /// Average color of nine parts of the picture, every LOOKS frames.
    pub parts: Vec<[[f32; 3]; 9]>,
    pub flicker: f32,
    /// In each cell of `STREAMS`, how much single places jump back and forth, 0 to 255: leftover noise of a render.
    pub shimmer: Vec<f32>,
    pub noise: f32,
    /// How the picture streams in each cell of `STREAMS`, row by row: what smoke, water and crowds do that never hold
    /// a shape for long.
    pub streams: Vec<Option<Stream>>,
    /// The same in stretches of `WINDOW` seconds.
    pub windows: Vec<Window>,
    /// Where the new material is, half size, every frame.
    pub masks: Vec<Vec<bool>>,
}
/// Frames from one look at `parts` to the next.
pub const LOOKS: usize = 4;
/// Columns and rows.
pub const STREAMS: [usize; 2] = [5, 5];
/// The middle velocity in shares of the picture's width and height a second, how far single patches stray from it in
/// shares of the width, and how many there were.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    pub right: f32,
    pub down: f32,
    pub spread: f32,
    pub patches: usize,
}

/// How far brightness strays from its mean in a square around a place.
fn contrast(g: &Gray, x: usize, y: usize, r: usize) -> f32 {
    let (mut a, mut b, n) = (0.0, 0.0, ((2 * r + 1) * (2 * r + 1)) as f32);
    for j in y - r..=y + r {
        for v in &g.v[j * g.w + x - r..=j * g.w + x + r] {
            a += v;
            b += v * v;
        }
    }
    (b / n - (a / n) * (a / n)).max(0.0).sqrt()
}
/// How the picture streams from frame `from` to before frame `to`, cell by cell.
#[derive(Clone, Debug)]
pub struct Window {
    pub from: usize,
    pub to: usize,
    pub cells: Vec<Option<Stream>>,
}
/// Seconds in a window, unless asked for otherwise.
pub const WINDOW: f64 = 0.5;
/// Streams in one stretch of time after the other. Over a whole clip an event that comes and goes averages to nothing.
pub fn windows(clip: &Clip, seconds: f64) -> Vec<Window> {
    windowed(&(0..clip.frames.len()).into_par_iter().map(|k| clip.gray(k)).collect::<Vec<_>>(), clip.fps, seconds)
}
fn windowed(grays: &[Gray], fps: f64, seconds: f64) -> Vec<Window> {
    let (n, long) = (grays.len(), ((seconds * fps).round() as usize).max(6));
    // A last stretch too short to say anything joins the one before.
    (0..(n / long).max(1))
        .map(|i| {
            let (from, to) = (i * long, if i + 1 >= n / long { n } else { (i + 1) * long });
            // What stands still is told from a stretch three times as long, so that slow smoke is not taken for
            // scenery.
            let around = from.saturating_sub(long)..(to + long).min(n);
            Window { from, to, cells: within(&grays[around.clone()], fps, from - around.start..to - around.start) }
        })
        .collect()
}
/// How the picture streams over the whole clip.
pub fn streams(grays: &[Gray], fps: f64) -> Vec<Option<Stream>> {
    within(grays, fps, 0..grays.len())
}
/// Each patch of a cell is sought again a moment later, all through `during`. Places that never change are scenery and
/// do not count.
fn within(grays: &[Gray], fps: f64, during: std::ops::Range<usize>) -> Vec<Option<Stream>> {
    // Fainter patches than this follow the still blocks of video compression, not the smoke: they read as standing.
    const FAINT: f32 = 4.0;
    let Some(first) = grays.first() else { return vec![] };
    let r = (first.w as i32 / 40).clamp(8, 12);
    let (w, h, gap) = (first.w, first.h, (fps / 6.0).round().max(1.0) as usize);
    // Scenery behind and beside the smoke would hold every patch it reaches into: take out what stays the same all
    // through.
    let mut still = vec![0f32; w * h];
    for g in grays {
        for (s, v) in still.iter_mut().zip(&g.v) {
            *s += v / grays.len() as f32;
        }
    }
    let moving: Vec<Gray> =
        grays.par_iter().map(|g| Gray { w, h, v: g.v.iter().zip(&still).map(|(v, s)| v - s).collect() }).collect();
    let grays = &moving[..];
    let edge = r as usize + 2;
    if w < 3 * edge || h < 3 * edge || grays.len() < 3 * gap {
        return vec![None; STREAMS[0] * STREAMS[1]];
    }
    let places: Vec<(f32, f32)> = (edge..h - edge)
        .step_by(9)
        .flat_map(|y| (edge..w - edge).step_by(9).map(move |x| (x as f32, y as f32)))
        .collect();
    let found: Vec<(usize, Vec<(f32, f32)>)> = places
        .par_iter()
        .filter_map(|&(x, y)| {
            let (mut held, mut went) = (vec![], vec![]);
            for k in (during.start..during.end.min(grays.len() - gap)).step_by((gap / 2).max(1)) {
                if contrast(&grays[k], x as usize, y as usize, r as usize) < FAINT {
                    continue;
                }
                let Some(p) = grays[k].patch(x, y, r, (1.0, 0.0)) else { continue };
                held.push(
                    grays[k + gap]
                        .patch(x, y, r, (1.0, 0.0))
                        .map_or(0.0, |q| p.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>()),
                );
                if let Some((u, v, s)) = seek(&grays[k + gap], &p, r, x, y, r + 3, 1e-4, None)
                    && s > 0.85
                    && (u - x).abs().max((v - y).abs()) < (r + 3) as f32 - 0.6
                {
                    went.push((u - x, v - y));
                }
            }
            (went.len() >= 3 && middle(held, 0.5) < 0.97)
                .then(|| ((y as usize * STREAMS[1] / h) * STREAMS[0] + x as usize * STREAMS[0] / w, went))
        })
        .collect();
    (0..STREAMS[0] * STREAMS[1])
        .map(|c| {
            let v: Vec<(f32, f32)> = found.iter().filter(|f| f.0 == c).flat_map(|f| f.1.iter().copied()).collect();
            if v.len() < 12 {
                return None;
            }
            let (x, y) = (middle(v.iter().map(|p| p.0).collect(), 0.5), middle(v.iter().map(|p| p.1).collect(), 0.5));
            let stray = middle(v.iter().map(|p| (p.0 - x).hypot(p.1 - y)).collect(), 0.5);
            let k = fps as f32 / gap as f32;
            Some(Stream {
                right: x * k / w as f32,
                down: y * k / h as f32,
                spread: stray * k / w as f32,
                patches: v.len(),
            })
        })
        .collect()
}

impl Study {
    /// `big` is what detail is measured on and `small` is half of it; `seen` says which small pixels were in the
    /// picture.
    pub fn new(big: &Clip, small: &Clip, seen: &[Vec<bool>], regions: &[(String, [f32; 4])]) -> Self {
        let (w, h, n) = (small.w, small.h, small.frames.len());
        let q = (small.fps * 0.25).round().max(1.0) as usize;
        // The picture before anything happens.
        let calm = Clip {
            frames: vec![
                (0..w * h * 3)
                    .into_par_iter()
                    .map(|i| {
                        let mut v: Vec<u8> = (0..5.min(n)).map(|k| small.frames[k][i]).collect();
                        v.sort();
                        v[v.len() / 2]
                    })
                    .collect(),
            ],
            ..Clip { w, h, fps: small.fps, frames: vec![] }
        };
        let start = spread(&calm.frames[0], w, h);
        let noise = middle(
            (0..4.min(n - 1))
                .flat_map(|k| against(&small.frames[k + 1], &spread(&small.frames[k], w, h), w, h))
                .collect(),
            0.99,
        );
        let limit = (2.0 * noise).clamp(9.0, 24.0);

        // Exposure that drifts as a whole is taken out first.
        let changed: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|k| {
                let by: [i32; 3] = std::array::from_fn(|c| {
                    let d: Vec<f32> = (0..w * h)
                        .step_by(7)
                        .map(|i| small.frames[k][i * 3 + c] as f32 - calm.frames[0][i * 3 + c] as f32)
                        .collect();
                    middle(d, 0.5).clamp(-40.0, 40.0) as i32
                });
                if by.iter().all(|b| b.abs() < 2) {
                    return against(&small.frames[k], &start, w, h);
                }
                let f: Vec<u8> = small.frames[k]
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (*x as i32 - by[i % 3]).clamp(0, 255) as u8)
                    .collect();
                against(&f, &start, w, h)
            })
            .collect();
        // Leaves in the wind and people in front move from the start; leave those places out.
        let restless: Vec<bool> = {
            let m: Vec<f32> =
                (0..w * h).into_par_iter().map(|i| (1..q.min(n)).map(|k| changed[k][i]).fold(0.0, f32::max)).collect();
            grow(&m.iter().map(|x| *x > limit).collect::<Vec<_>>(), w, h, 3, 0.15)
        };

        // ---- Things that move.
        let grays: Vec<Gray> = (0..n).into_par_iter().map(|k| small.gray(k)).collect();
        let first_gray = calm.gray(0);
        let step = 9;
        let spots: Vec<(usize, usize)> = (R as usize + 2..h - R as usize - 2)
            .step_by(step)
            .flat_map(|y| (R as usize + 2..w - R as usize - 2).step_by(step).map(move |x| (x, y)))
            .collect();
        let spots: Vec<_> = spots
            .into_iter()
            .filter(|(x, y)| {
                let g = first_gray.grip(*x, *y, R as usize);
                g.0 > 10.0 || g.1 > 120.0
            })
            .collect();
        // Stripes, such as rows of windows, pin a patch down across but not along them.
        let loose: Vec<Option<(f32, f32)>> = spots
            .iter()
            .map(|(x, y)| {
                let g = first_gray.grip(*x, *y, R as usize);
                (g.0 < 0.12 * g.1).then_some(g.2)
            })
            .collect();
        let mut tracks: Vec<Track> =
            spots.iter().map(|(x, y)| Track { x: *x as f32, y: *y as f32, at: Vec::with_capacity(n) }).collect();
        let mut speed = vec![(0f32, 0f32); tracks.len()];
        let mut lost = vec![0usize; tracks.len()];
        let mut patches: Vec<Option<Vec<f32>>> =
            spots.iter().map(|(x, y)| first_gray.patch(*x as f32, *y as f32, R, (1.0, 0.0))).collect();
        let (mut turn, mut fit): (f32, Option<Sim>) = (0.0, None);
        let far = |t: &Track, p: (f32, f32)| (p.0 - t.x).hypot(p.1 - t.y);
        let mut turned = 0.0f32;
        // `old`: the fit one frame before `fit`. `with`: went along with it last time. `along`: how often.
        let (mut old, mut with, mut along): (Option<Sim>, Vec<bool>, Vec<u32>) =
            (None, vec![false; tracks.len()], vec![0; tracks.len()]);
        let mut held: Vec<f32> = vec![0.0; tracks.len()];
        for (k, g) in grays.iter().enumerate() {
            let found: Vec<Option<(f32, f32, f32)>> = tracks
                .par_iter()
                .enumerate()
                .with_min_len(100)
                .map(|(i, t)| {
                    if lost[i] > q {
                        return None;
                    }
                    let last = t.at.iter().rev().find_map(|p| *p).unwrap_or((t.x, t.y));
                    let mut p = (last.0 + speed[i].0, last.1 + speed[i].1);
                    // Patches that move with the rest are expected where the rest is going.
                    if let Some(s) = &fit
                        && loose[i].is_some()
                    {
                        p = s.at(t.x, t.y);
                        if (p.0 - last.0).hypot(p.1 - last.1) > 6.0 + 2.0 * speed[i].0.hypot(speed[i].1) {
                            return None;
                        }
                    } else if let Some(s) = &fit
                        && with[i]
                    {
                        let (now, was) = (s.at(t.x, t.y), old.unwrap_or(*s).at(t.x, t.y));
                        p = (last.0 + now.0 - was.0, last.1 + now.1 - was.1);
                    }
                    seek(g, patches[i].as_ref()?, R, p.0, p.1, 3, 0.008, loose[i]).filter(|f| f.2 > 0.6)
                })
                .collect();
            for (i, f) in found.iter().enumerate() {
                let t = &mut tracks[i];
                if let Some(f) = f {
                    if let Some(Some(p)) = t.at.last() {
                        speed[i] = (0.5 * speed[i].0 + 0.5 * (f.0 - p.0), 0.5 * speed[i].1 + 0.5 * (f.1 - p.1));
                    }
                    lost[i] = 0;
                } else {
                    lost[i] += 1;
                }
                t.at.push(f.map(|f| (f.0, f.1)));
            }
            // Its turn as a whole tells how to hold the patches in the next frame.
            let moved: Vec<_> = tracks
                .iter()
                .zip(&loose)
                .filter(|(t, l)| l.is_none() && !restless[t.y as usize * w + t.x as usize])
                .map(|t| t.0)
                .filter_map(|t| t.at[k].filter(|p| far(t, *p) > 1.5).map(|p| (t.x, t.y, p.0, p.1, 1.0)))
                .collect();
            old = fit;
            // The last fit carried on, or a fresh one, whichever explains more motion; few points that merely jitter do
            // not win.
            let try_from = |near: Option<Sim>| {
                Sim::fit(&moved, near, 2.0)
                    .filter(|(s, _)| (0.7..1.4).contains(&s.zoom()) && s.degrees().abs() < 80.0)
                    .map(|(s, off)| {
                        let with: Vec<f32> = off
                            .iter()
                            .zip(&moved)
                            .filter(|(o, _)| **o < 3.0)
                            .map(|(_, m)| (m.2 - m.0).hypot(m.3 - m.1).min(12.0))
                            .collect();
                        (with.iter().sum::<f32>(), with.len(), s)
                    })
                    .filter(|x| x.1 >= 8 && x.1 * 4 >= moved.len())
            };
            fit = if moved.len() < 8 {
                None
            } else {
                let (a, b) = (fit.and_then(|f| try_from(Some(f))), try_from(None));
                match (a, b) {
                    (Some(a), Some(b)) => Some(if b.0 > a.0 * 1.3 { b.2 } else { a.2 }),
                    (a, b) => a.or(b).map(|x| x.2),
                }
            };
            if let Some(s) = fit {
                turn = s.degrees();
            }
            // Without the body to say how far along the stripes they went, striped patches that move say nothing.
            for (i, t) in tracks.iter_mut().enumerate() {
                if loose[i].is_none() {
                    continue;
                }
                if let Some(p) = t.at[k] {
                    let ok = match &fit {
                        Some(s) => {
                            let q = s.at(t.x, t.y);
                            far(t, p) <= 1.0 || (q.0 - p.0).hypot(q.1 - p.1) < 3.0
                        }
                        None => far(t, p) <= 1.0,
                    };
                    if !ok {
                        t.at[k] = None;
                    }
                }
            }
            for (i, t) in tracks.iter().enumerate() {
                with[i] = false;
                let (Some(s), Some(p), Some(f)) = (&fit, t.at[k], found[i]) else { continue };
                let q = s.at(t.x, t.y);
                with[i] = far(t, p) > 1.0 && (q.0 - p.0).hypot(q.1 - p.1) < 3.0;
                if !with[i] {
                    continue;
                }
                if far(t, p) > 1.5 {
                    along[i] += 1;
                }
                // Its look changes slowly as it tips; take a new picture of it while it still goes with the rest.
                if f.2 < 0.8
                    && (q.0 - p.0).hypot(q.1 - p.1) < 2.0
                    && let Some(new) = g.patch(p.0, p.1, R, (1.0, 0.0))
                {
                    patches[i] = Some(new);
                    held[i] = turn;
                }
            }
            if (turn - turned).abs() > 1.5 {
                turned = turn;
                for (i, (x, y)) in spots.iter().enumerate() {
                    if held[i] != 0.0 {
                        continue;
                    }
                    // Seen straight on again, a patch turned by `turn` is the first picture read along axes turned
                    // back.
                    let c = (turn.to_radians().cos(), -turn.to_radians().sin());
                    patches[i] = first_gray.patch(*x as f32, *y as f32, R, c);
                }
            }
        }
        // Only what ends up well away from where it began counts as moving.
        let mut is_body: Vec<bool> = tracks
            .iter()
            .zip(&along)
            .enumerate()
            .map(|(i, (t, a))| {
                (loose[i].is_none() || *a as usize >= q)
                    && (loose[i].is_none()
                        || *a as usize * 2 > t.at.iter().flatten().filter(|p| far(t, **p) > 1.5).count())
                    && !restless[t.y as usize * w + t.x as usize]
                    && t.at.iter().flatten().filter(|p| far(t, **p) > 0.02 * h as f32).count() >= q
            })
            .collect();
        // Of several separate groups, the subject is the one with the most motion in it.
        let mut groups: Vec<(f32, Vec<usize>)> = vec![];
        let mut done: Vec<bool> = is_body.iter().map(|b| !b).collect();
        for i in 0..tracks.len() {
            if done[i] {
                continue;
            }
            done[i] = true;
            let (mut set, mut k) = (vec![i], 0);
            while k < set.len() {
                let (x, y) = (tracks[set[k]].x, tracks[set[k]].y);
                for j in 0..tracks.len() {
                    if !done[j] && (tracks[j].x - x).hypot(tracks[j].y - y) < step as f32 * 2.3 {
                        done[j] = true;
                        set.push(j);
                    }
                }
                k += 1;
            }
            groups.push((
                set.iter()
                    .map(|j| tracks[*j].at.iter().flatten().map(|p| far(&tracks[*j], *p)).fold(0.0, f32::max))
                    .sum(),
                set,
            ));
        }
        is_body.fill(false);
        if let Some(g) = groups.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
            // Neighbors that only drift a little as the camera moves do not belong to it.
            let most = |j: usize| tracks[j].at.iter().flatten().map(|p| far(&tracks[j], *p)).fold(0.0, f32::max);
            let usual = middle(g.1.iter().map(|j| most(*j)).collect(), 0.75);
            for j in &g.1 {
                is_body[*j] = most(*j) > 0.25 * usual;
            }
        }
        let goes: Vec<&Track> = tracks.iter().zip(&is_body).filter(|t| *t.1).map(|t| t.0).collect();
        // Its motion again, from its own patches alone.
        let mut near = None;
        let fits: Vec<Option<Sim>> = (0..n)
            .map(|k| {
                let p: Vec<_> = goes.iter().filter_map(|t| t.at[k].map(|p| (t.x, t.y, p.0, p.1, 1.0))).collect();
                let s = (p.len() >= 6 && p.len() * 8 >= goes.len())
                    .then(|| Sim::fit(&p, near, 2.5).or_else(|| Sim::fit(&p, None, 2.5)))
                    .flatten()
                    .filter(|(s, off)| {
                        off.iter().filter(|o| **o < 4.0).count() * 2 >= p.len() && (0.6..1.6).contains(&s.zoom())
                    })
                    .map(|x| x.0);
                near = s;
                s
            })
            .collect();
        // Its turn is only told while a good part of it is in sight.
        let body: Vec<Option<(f32, f32, f32)>> = fits
            .iter()
            .enumerate()
            .map(|(k, f)| {
                f.filter(|_| goes.iter().filter(|t| t.at[k].is_some()).count() * 5 >= goes.len() * 2)
                    .map(|s| (s.degrees(), s.tx, s.ty))
            })
            .collect();
        // From where a patch is clearly on its way, back to when it last stood nearly still; slow drift before that is
        // not the start.
        let onset = |t: &Track| {
            let most = t.at.iter().flatten().map(|p| far(t, *p)).fold(0.0, f32::max);
            let away = (0..n).find(|k| t.at[*k].is_some_and(|p| far(t, p) > (0.15 * most).clamp(2.0, 12.0)))?;
            let e = (q / 2).max(1);
            Some((e..=away).rev().find(|k| matches!((t.at[*k], t.at[*k - e]), (Some(a), Some(b)) if (a.0 - b.0).hypot(a.1 - b.1) < 0.35)).unwrap_or(0))
        };
        let mut each: Vec<(usize, &Track)> = goes.iter().filter_map(|t| Some((onset(t)?, *t))).collect();
        each.sort_by_key(|e| e.0);
        let starts: Vec<usize> = each.iter().map(|e| e.0).collect();
        // Single patches are fooled by a passing cloud or a leaf; neighbors that start together are not.
        let begins = each.iter().enumerate().find_map(|(i, (_, me))| {
            let soon: Vec<&(usize, &Track)> = each[i..].iter().take_while(|e| e.0 <= each[i].0 + q).collect();
            let (mut set, mut k) = (vec![*me], 0);
            while k < set.len() {
                for (_, t) in &soon {
                    if (t.x - set[k].x).hypot(t.y - set[k].y) < step as f32 * 2.3
                        && !set.iter().any(|s| std::ptr::eq(*s, *t))
                    {
                        set.push(t);
                    }
                }
                k += 1;
            }
            if set.len() < 4 {
                return None;
            }
            let e = |f: fn(&Track) -> f32, pick: fn(f32, f32) -> f32| set.iter().map(|t| f(t)).reduce(pick).unwrap();
            let (x0, y0, x1, y1) = (
                e(|t| t.x, f32::min) - 8.0,
                e(|t| t.y, f32::min) - 8.0,
                e(|t| t.x, f32::max) + 8.0,
                e(|t| t.y, f32::max) + 8.0,
            );
            // The second of them: one alone may have been early by chance.
            let mut when: Vec<usize> =
                soon.iter().filter(|e| set.iter().any(|s| std::ptr::eq(*s, e.1))).map(|e| e.0).collect();
            when.sort();
            Some((when[1], [x0 / w as f32, y0 / h as f32, (x1 - x0) / w as f32, (y1 - y0) / h as f32]))
        });
        let by_cell = (0..STREAMS[0] * STREAMS[1])
            .map(|c| {
                let v: Vec<f32> = each
                    .iter()
                    .filter(|(_, t)| (t.y as usize * STREAMS[1] / h) * STREAMS[0] + t.x as usize * STREAMS[0] / w == c)
                    .map(|e| e.0 as f32)
                    .collect();
                (v.len() >= 3).then(|| middle(v, 0.25) as usize)
            })
            .collect();
        let moves = (goes.len() >= 5).then(|| starts.get(starts.len() / 4).copied()).flatten();
        let body_box = (goes.len() >= 5).then(|| {
            let e = |f: fn(&Track) -> f32, q| middle(goes.iter().map(|t| f(t)).collect(), q);
            [
                e(|t| t.x, 0.02) / w as f32,
                e(|t| t.y, 0.02) / h as f32,
                e(|t| t.x, 0.98) / w as f32,
                e(|t| t.y, 0.98) / h as f32,
            ]
        });
        let center = body_box.map(|b| ((b[0] + b[2]) / 2.0 * w as f32, (b[1] + b[3]) / 2.0 * h as f32));
        let body: Vec<_> = body
            .into_iter()
            .map(|b| {
                let (d, tx, ty) = b?;
                let c = center?;
                let (s, co) = (d.to_radians().sin(), d.to_radians().cos());
                Some((d, (co * c.0 - s * c.1 + tx - c.0) / w as f32, (s * c.0 + co * c.1 + ty - c.1) / h as f32))
            })
            .collect();

        // ---- New material: changed for good, churning, and not a part that merely moved.
        // What is probably behind the subject: the picture on either side of it, joined up.
        let (behind, was): (Vec<u8>, Vec<bool>) = {
            let mut m = vec![false; w * h];
            for t in &goes {
                for j in (t.y as usize).saturating_sub(10)..(t.y as usize + 11).min(h) {
                    for i in (t.x as usize).saturating_sub(10)..(t.x as usize + 11).min(w) {
                        m[j * w + i] = true;
                    }
                }
            }
            let m: Vec<bool> = {
                let g = grow(&m, w, h, 5, 0.02);
                let mut g = grow(&g, w, h, 4, 0.9);
                // Fill it in: what has some of the subject on all four sides belongs to it.
                let ends = |v: &mut dyn Iterator<Item = usize>| {
                    let mut e: Option<(usize, usize)> = None;
                    for i in v {
                        e = Some(e.map_or((i, i), |e| (e.0, i)));
                    }
                    e
                };
                let rows: Vec<_> = (0..h).map(|y| ends(&mut (0..w).filter(|x| g[y * w + x]))).collect();
                let cols: Vec<_> = (0..w).map(|x| ends(&mut (0..h).filter(|y| g[y * w + x]))).collect();
                for y in 0..h {
                    for x in 0..w {
                        if rows[y].is_some_and(|e| e.0 <= x && x <= e.1)
                            && cols[x].is_some_and(|e| e.0 <= y && y <= e.1)
                        {
                            g[y * w + x] = true;
                        }
                    }
                }
                g
            };
            let mut f = calm.frames[0].clone();
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    if !m[y * w + x] {
                        x += 1;
                        continue;
                    }
                    let a = x;
                    while x < w && m[y * w + x] {
                        x += 1;
                    }
                    for i in a..x {
                        for c in 0..3 {
                            let side = |p: Option<usize>| p.map(|p| f[(y * w + p) * 3 + c] as f32);
                            let (l, u) = (side(a.checked_sub(1)), side((x < w).then_some(x)));
                            let q = (i - a + 1) as f32 / (x - a + 1) as f32;
                            f[(y * w + i) * 3 + c] = match (l, u) {
                                (Some(l), Some(u)) => l * (1.0 - q) + u * q,
                                (Some(l), None) => l,
                                (None, Some(u)) => u,
                                _ => 0.0,
                            } as u8;
                        }
                    }
                }
            }
            (f, m)
        };
        // Churn is judged on lumps and edges alone: a sky that slowly brightens does not churn.
        let lumps: Vec<Vec<f32>> =
            grays.par_iter().map(|g| g.v.iter().zip(blur(&g.v, w, h, 6)).map(|(a, b)| a - b).collect()).collect();
        let jump = |a: usize, b: usize| -> Vec<f32> {
            let (lo, hi) = (reach(&lumps[b], w, h, f32::min), reach(&lumps[b], w, h, f32::max));
            blur(
                &lumps[a]
                    .iter()
                    .zip(lo.iter().zip(&hi))
                    .map(|(x, (l, u))| (x - u).max(l - x).max(0.0))
                    .collect::<Vec<_>>(),
                w,
                h,
                3,
            )
        };
        // How busy the picture is around each point: smoke in front of windows blots them out, a wall that tips keeps
        // them.
        let busy: Vec<Vec<f32>> =
            lumps.par_iter().map(|l| blur(&l.iter().map(|x| x.abs()).collect::<Vec<_>>(), w, h, 5)).collect();
        let shape = grow(&was, w, h, 7, 0.03);
        // Where the subject is; for a moment after it is lost from sight, where it last was.
        let (mut last, mut age) = (Some(Sim::NONE), 0);
        let at_k: Vec<Option<Sim>> = fits
            .iter()
            .map(|f| {
                if f.is_some() {
                    (last, age) = (*f, 0);
                } else if last != Some(Sim::NONE) {
                    age += 1;
                    if age > 2 * q {
                        last = None;
                    }
                }
                last.map(|s: Sim| s.back())
            })
            .collect();
        let still = middle((0..4.min(n - 1)).flat_map(|k| jump(k + 1, k)).collect(), 0.98);
        let stirs = (3.0 * still).clamp(1.2, 5.0);
        let raw: Vec<(Vec<bool>, Vec<bool>)> = (0..n)
            .into_par_iter()
            .map(|k| {
                let far = [q, 2 * q].map(|d| if k + d < n { k + d } else { k.saturating_sub(d) });
                let (a, b) = (jump(k, far[0]), jump(k, far[1]));
                let moving = moves.is_some_and(|m| k + q >= m);
                // From which point of the first picture each point of the subject came: by the patch beside it, or else
                // by the subject as a whole.
                let mut from = vec![usize::MAX; w * h];
                if moving {
                    if let Some(s) = &at_k[k] {
                        for i in 0..w * h {
                            let (x, y) = s.at((i % w) as f32, (i / w) as f32);
                            if x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32 {
                                from[i] = y as usize * w + x as usize;
                            }
                        }
                    }
                    for t in &goes {
                        if let Some(p) = t.at[k] {
                            let (dx, dy, r) = ((t.x - p.0).round() as i32, (t.y - p.1).round() as i32, 8);
                            for y in (p.1 as i32 - r).max(0)..(p.1 as i32 + r + 1).min(h as i32) {
                                for x in (p.0 as i32 - r).max(0)..(p.0 as i32 + r + 1).min(w as i32) {
                                    let (u, v) = (x + dx, y + dy);
                                    if u >= 0 && v >= 0 && u < w as i32 && v < h as i32 {
                                        from[y as usize * w + x as usize] = v as usize * w + u as usize;
                                    }
                                }
                            }
                        }
                    }
                }
                let body: Vec<bool> = from
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| {
                        j != usize::MAX && shape[j] && !(busy[0][j] > 6.0 && busy[k][i] < 0.45 * busy[0][j] && was[j])
                    })
                    .collect();
                let may: Vec<bool> = (0..w * h)
                    .map(|i| {
                        (changed[k][i] > limit || busy[0][i] > 4.0 && busy[k][i] < 0.5 * busy[0][i])
                            && !restless[i]
                            && seen[k][i]
                            && !body[i]
                            && !(was[i]
                                && (0..3).all(|c| {
                                    small.frames[k][i * 3 + c].abs_diff(behind[i * 3 + c])
                                        < if busy[k][i] < 1.5 { 36 } else { 20 }
                                }))
                    })
                    .collect();
                ((0..w * h).map(|i| may[i] && a[i].max(b[i]) > stirs).collect(), may)
            })
            .collect();
        // Slow smoke stays smoke for a while after it last churned; a wall or sky laid bare stops at once and drops
        // out.
        let mut since = vec![u16::MAX; w * h];
        let kept: Vec<Vec<bool>> = raw
            .iter()
            .map(|(churns, may)| {
                (0..w * h)
                    .map(|i| {
                        since[i] = if churns[i] { 0 } else { since[i].saturating_add(1) };
                        may[i] && since[i] as usize <= 8 * q
                    })
                    .collect()
            })
            .collect();
        // Fill pinholes, then drop specks and thin lines.
        let masks: Vec<Vec<bool>> = kept
            .par_iter()
            .map(|m| {
                let m = grow(m, w, h, 3, 0.4);
                grow(&m, w, h, 3, 0.6)
            })
            .collect();
        let area: Vec<f32> = masks
            .iter()
            .zip(seen)
            .map(|(m, s)| m.iter().filter(|b| **b).count() as f32 / s.iter().filter(|b| **b).count().max(1) as f32)
            .collect();
        let ends: Vec<[f32; 3]> = masks
            .par_iter()
            .map(|m| {
                let (mut xs, mut ys, mut total) = (vec![0usize; w], vec![0usize; h], 0);
                for y in 0..h {
                    for x in 0..w {
                        if m[y * w + x] {
                            xs[x] += 1;
                            ys[y] += 1;
                            total += 1;
                        }
                    }
                }
                if total < w * h / 66 {
                    return [f32::NAN; 3];
                }
                let end = |v: &[usize], back: bool| {
                    let mut s = 0;
                    let n = v.len();
                    (0..n)
                        .map(|i| if back { n - 1 - i } else { i })
                        .find(|i| {
                            s += v[*i];
                            s * 20 >= total
                        })
                        .unwrap_or(0) as f32
                        / n as f32
                };
                [end(&xs, false), end(&xs, true), end(&ys, false)]
            })
            .collect();
        let cover: Vec<Vec<f32>> =
            masks.par_iter().map(|m| cells(&m.iter().map(|b| *b as u8 as f32).collect::<Vec<_>>(), w, h)).collect();
        let restless = cells(&restless.iter().map(|b| *b as u8 as f32).collect::<Vec<_>>(), w, h);

        // ---- Where it comes up.
        let mut had = vec![false; GRID * GRID];
        let mut bursts = vec![];
        let near = |c: usize| {
            let (x, y) = ((c % GRID) as i32, (c / GRID) as i32);
            (-1..=1)
                .flat_map(move |j| (-1..=1).map(move |i| (x + i, y + j)))
                .filter(|p| p.0 >= 0 && p.1 >= 0 && p.0 < GRID as i32 && p.1 < GRID as i32)
                .map(|p| p.1 as usize * GRID + p.0 as usize)
        };
        for k in 0..n {
            let last = (k + q).min(n);
            let new: Vec<bool> = (0..GRID * GRID)
                .map(|c| !had[c] && restless[c] < 0.3 && cover[k][c] > 0.25 && (k..last).all(|j| cover[j][c] > 0.12))
                .collect();
            let mut done = vec![false; GRID * GRID];
            for c in 0..GRID * GRID {
                if !new[c] || done[c] {
                    continue;
                }
                let (mut set, mut i) = (vec![c], 0);
                done[c] = true;
                while i < set.len() {
                    for d in near(set[i]) {
                        if new[d] && !done[d] {
                            done[d] = true;
                            set.push(d);
                        }
                    }
                    i += 1;
                }
                if set.iter().any(|c| near(*c).any(|d| had[d])) {
                    continue;
                }
                let m = set.len() as f32;
                bursts.push(Burst {
                    frame: k,
                    x: set.iter().map(|c| (c % GRID) as f32 + 0.5).sum::<f32>() / m / GRID as f32,
                    y: set.iter().map(|c| (c / GRID) as f32 + 0.5).sum::<f32>() / m / GRID as f32,
                    size: m / (GRID * GRID) as f32,
                });
            }
            for c in 0..GRID * GRID {
                if new[c] {
                    had[c] = true;
                }
            }
        }
        let first = {
            let all: Vec<Vec<f32>> = changed
                .par_iter()
                .map(|c| cells(&c.iter().map(|x| (*x > limit) as u8 as f32).collect::<Vec<_>>(), w, h))
                .collect();
            (0..GRID * GRID)
                .map(|c| {
                    if restless[c] >= 0.3 {
                        None
                    } else {
                        (0..n.saturating_sub(q)).find(|k| (*k..*k + q).all(|j| all[j][c] > 0.2))
                    }
                })
                .collect()
        };

        // ---- Named regions, or the four quarters of what moves.
        let quarters = body_box
            .map(|b| {
                let (x, y) = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
                [
                    ("upper left of what moves", [b[0], b[1], x - b[0], y - b[1]]),
                    ("upper right of what moves", [x, b[1], b[2] - x, y - b[1]]),
                    ("lower left of what moves", [b[0], y, x - b[0], b[3] - y]),
                    ("lower right of what moves", [x, y, b[2] - x, b[3] - y]),
                ]
                .map(|(n, r)| (n.to_string(), r))
                .to_vec()
            })
            .unwrap_or_default();
        let named = if regions.is_empty() { &quarters[..] } else { regions };
        let regions = named
            .iter()
            .map(|(name, r)| Region { name: name.clone(), frame: *r, at: follow(&tracks, &is_body, *r, w, h, n) })
            .collect();

        // ---- How it looks.
        let skin = (0..n)
            .into_par_iter()
            .step_by(LOOKS)
            .filter(|k| area[*k] > 0.012)
            .filter_map(|k| skin(big, k, &masks[k], w, h))
            .collect();
        let parts = (0..n)
            .into_par_iter()
            .step_by(LOOKS)
            .map(|k| {
                let (mut s, mut m) = ([[0f32; 3]; 9], [0f32; 9]);
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        if seen[k][i] {
                            let p = y * 3 / h * 3 + x * 3 / w;
                            m[p] += 1.0;
                            for c in 0..3 {
                                s[p][c] += small.frames[k][i * 3 + c] as f32;
                            }
                        }
                    }
                }
                std::array::from_fn(|p| s[p].map(|x| x / m[p].max(1.0)))
            })
            .collect();
        // Flicker: brightness of large patches jumping back and forth.
        let light: Vec<Vec<f32>> = grays.par_iter().map(|g| cells(&g.v, w, h)).collect();
        let flicker = middle(
            (1..n - 1)
                .flat_map(|k| {
                    let l = &light;
                    (0..GRID * GRID).map(move |c| (l[k][c] - 0.5 * (l[k - 1][c] + l[k + 1][c])).abs())
                })
                .collect(),
            0.9,
        );
        Self {
            fps: small.fps,
            n,
            w,
            h,
            tracks,
            is_body,
            body,
            body_box,
            moves,
            begins,
            starts: by_cell,
            regions,
            area,
            left: ends.iter().map(|e| e[0]).collect(),
            right: ends.iter().map(|e| e[1]).collect(),
            top: ends.iter().map(|e| e[2]).collect(),
            bursts,
            cover,
            first,
            skin,
            parts,
            flicker,
            shimmer: shimmer(&grays, w, h),
            noise,
            masks,
            streams: streams(&grays, small.fps),
            windows: windowed(&grays, small.fps, WINDOW),
        }
    }
}

/// How strong noise is that differs from frame to frame, by cell of `STREAMS`. Noise that rose falls again in the next
/// frame, so one step times the next is negative; what travels or grows goes on, and what stands takes no step. The
/// middle over time: something quick with a fine pattern looks like noise too, but it passes.
fn shimmer(grays: &[Gray], w: usize, h: usize) -> Vec<f32> {
    let back = grays
        .par_windows(3)
        .map(|g| {
            let mut sum = [[0f32; 2]; STREAMS[0] * STREAMS[1]];
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let s = &mut sum[y * STREAMS[1] / h * STREAMS[0] + x * STREAMS[0] / w];
                    s[0] += (g[0].v[i] - g[1].v[i]) * (g[2].v[i] - g[1].v[i]);
                    s[1] += 1.0;
                }
            }
            sum.map(|[s, n]| s / n.max(1.0))
        })
        .collect::<Vec<_>>();
    (0..STREAMS[0] * STREAMS[1]).map(|c| middle(back.iter().map(|b| b[c]).collect(), 0.5).max(0.0).sqrt()).collect()
}

/// The middle motion of the patches that began inside `r`, while enough of them can be seen.
/// Those of the subject, if there are any there.
fn follow(tracks: &[Track], is_body: &[bool], r: [f32; 4], w: usize, h: usize, n: usize) -> Vec<Option<(f32, f32)>> {
    let mut inside: Vec<(&Track, bool)> = tracks
        .iter()
        .zip(is_body.iter().copied())
        .filter(|(t, _)| {
            let (x, y) = (t.x / w as f32, t.y / h as f32);
            x >= r[0] && y >= r[1] && x <= r[0] + r[2] && y <= r[1] + r[3]
        })
        .collect();
    if inside.iter().filter(|t| t.1).count() >= 3 {
        inside.retain(|t| t.1);
    }
    let inside: Vec<&Track> = inside.into_iter().map(|t| t.0).collect();
    // Once most of it has been out of sight for a while, the few that turn up later are strangers.
    let (mut began, mut gone) = (false, 0);
    (0..n)
        .map(|k| {
            if gone > 6 {
                return None;
            }
            let d: Vec<(f32, f32)> = inside.iter().filter_map(|t| t.at[k].map(|p| (p.0 - t.x, p.1 - t.y))).collect();
            let enough = d.len() >= 3 && d.len() * 5 >= inside.len() * 2;
            began |= enough;
            if enough {
                gone = 0;
            } else if began {
                gone += 1;
            }
            enough.then(|| {
                (
                    middle(d.iter().map(|p| p.0).collect(), 0.5) / w as f32,
                    middle(d.iter().map(|p| p.1).collect(), 0.5) / h as f32,
                )
            })
        })
        .collect()
}
impl Study {
    /// Frame `k` with the material tinted green and followed patches drawn as trails: red for the subject, yellow for
    /// others that moved, blue for still ones.
    pub fn marked(&self, big: &Clip, k: usize) -> Vec<u8> {
        let mut f = big.frames[k].clone();
        for y in 0..big.h {
            for x in 0..big.w {
                if self.masks[k][(y / 2).min(self.h - 1) * self.w + (x / 2).min(self.w - 1)] {
                    let p = &mut f[(y * big.w + x) * 3..][..3];
                    for (c, t) in p.iter_mut().zip([0u16, 230, 90]) {
                        *c = ((*c as u16 * 3 + t * 2) / 5) as u8;
                    }
                }
            }
        }
        for (t, own) in self.tracks.iter().zip(&self.is_body) {
            let Some(p) = t.at[k] else { continue };
            let far = (p.0 - t.x).hypot(p.1 - t.y);
            let color = if *own {
                [255, 50, 40]
            } else if far > 1.5 {
                [255, 190, 40]
            } else {
                [70, 120, 255]
            };
            let steps = (far * 2.0) as i32 + 1;
            for i in 0..=steps {
                let q = i as f32 / steps as f32;
                let (x, y) = (((t.x + (p.0 - t.x) * q) * 2.0) as usize, ((t.y + (p.1 - t.y) * q) * 2.0) as usize);
                let r = if i == steps { 2 } else { 0 };
                for j in y.saturating_sub(r)..(y + r + 1).min(big.h) {
                    for i in x.saturating_sub(r)..(x + r + 1).min(big.w) {
                        f[(j * big.w + i) * 3..][..3].copy_from_slice(&color);
                    }
                }
            }
        }
        f
    }
    /// How far what is in this box has moved, frame by frame.
    pub fn moved(&self, r: [f32; 4]) -> Vec<Option<(f32, f32)>> {
        follow(&self.tracks, &self.is_body, r, self.w, self.h, self.n)
    }
}

fn skin(big: &Clip, k: usize, mask: &[bool], sw: usize, sh: usize) -> Option<Skin> {
    let (w, h) = (big.w, big.h);
    let g = big.gray(k);
    let inner = grow(mask, sw, sh, 4, 0.97);
    let on = |m: &[bool], x: usize, y: usize| m[(y / 2).min(sh - 1) * sw + (x / 2).min(sw - 1)];
    let inside: Vec<usize> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|(x, y)| on(&inner, *x, *y))
        .map(|(x, y)| y * w + x)
        .collect();
    if inside.len() < w * h / 200 {
        return None;
    }
    let m = inside.len() as f32;
    let light: Vec<f32> = inside.iter().map(|i| g.v[*i]).collect();
    let mean = light.iter().sum::<f32>() / m;
    let rgb = std::array::from_fn(|c| inside.iter().map(|i| big.frames[k][i * 3 + c] as f32).sum::<f32>() / m);
    // Contrast between one size of blur and the next.
    let mut detail = [0f32; 4];
    let mut last = g.v.clone();
    for (d, r) in detail.iter_mut().zip(SIZES) {
        let next = blur(&blur(&g.v, w, h, r), w, h, r);
        *d = (inside.iter().map(|i| (last[*i] - next[*i]).powi(2)).sum::<f32>() / m).sqrt() / mean.max(8.0) * 100.0;
        last = next;
    }
    // Width of the edge, from 20% to 80% of the step in brightness across it.
    let soft = blur(&mask.iter().map(|b| *b as u8 as f32).collect::<Vec<_>>(), sw, sh, 3);
    let mut widths = vec![];
    for y in (6..sh - 6).step_by(2) {
        for x in (6..sw - 6).step_by(2) {
            let i = y * sw + x;
            if (soft[i] - 0.5).abs() > 0.12 {
                continue;
            }
            let (gx, gy) = (soft[i + 1] - soft[i - 1], soft[i + sw] - soft[i - sw]);
            let s = gx.hypot(gy);
            if s < 0.05 {
                continue;
            }
            let line: Vec<f32> = (-20..=20)
                .map(|t| {
                    let t = t as f32;
                    g.at(x as f32 * 2.0 + t * gx / s, y as f32 * 2.0 + t * gy / s)
                })
                .collect();
            let (a, b) = (line[..6].iter().sum::<f32>() / 6.0, line[35..].iter().sum::<f32>() / 6.0);
            if (b - a).abs() < 22.0 {
                continue;
            }
            let at = |q: f32| line.iter().position(|v| (v - a) / (b - a) > q).unwrap_or(40) as f32;
            // The last time it is still nearly outside, to the first time after that it is nearly inside.
            let hi = at(0.8);
            let lo = line[..hi as usize].iter().rposition(|v| (v - a) / (b - a) < 0.2).unwrap_or(0) as f32;
            widths.push(hi - lo);
        }
    }
    let edge = if widths.len() >= 12 { middle(widths, 0.5) / w as f32 } else { f32::NAN };
    Some(Skin {
        frame: k,
        dark: middle(light.clone(), 0.1),
        mid: middle(light.clone(), 0.5),
        light: middle(light, 0.9),
        rgb,
        detail,
        edge,
    })
}
