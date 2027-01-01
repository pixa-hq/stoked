//! `stoked fall`: only the rigid step of a shot, and how things moved in it, alone or against points followed in film.
use crate::{Res, io_err, shoot::export};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};
use stoked_core::{
    DVec3, Diagnostic,
    scene::{Pose, Scene},
    time::Clock,
};
use stoked_rigs::steps::{Fall, Shot, gone};
use stoked_sim::solid::Solid;

#[derive(clap::Args)]
pub struct How {
    /// The shot file.
    pub shot: PathBuf,
    /// Points followed in film, as JSON: how far ours are from them.
    #[arg(long)]
    points: Option<PathBuf>,
    /// Objects to tell about, by path, which may end in `*`. Repeatable. Default: all that fall.
    #[arg(long)]
    of: Vec<String>,
    /// Frames to print, e.g. `60,80,100`. Every frame is in OUT/fall.json.
    #[arg(long, value_delimiter = ',')]
    frames: Vec<i32>,
    /// Last frame to simulate. Default: the last one printed or followed in film, or else the scene's.
    #[arg(long)]
    last: Option<i32>,
    /// Folder for fall.json.
    #[arg(long, default_value = "out/fall")]
    out: PathBuf,
}

impl How {
    /// Against points followed in film, up to frame `last`.
    pub fn against(shot: &std::path::Path, points: PathBuf, last: i32, out: &std::path::Path) -> Self {
        Self { shot: shot.into(), points: Some(points), of: vec![], frames: vec![], last: Some(last), out: out.into() }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tracks {
    /// Part of the film that the shot's picture shows: x, y, width, height in film pixels. Default: a film of the
    /// picture's own size.
    #[serde(default)]
    crop: Option<[f64; 4]>,
    /// Added to the film's frame numbers to give the scene's.
    #[serde(default)]
    shift: i32,
    points: BTreeMap<String, Track>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Names {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Track {
    /// Object it sits on, or several: then it goes with the middle of them, as a point on a crack between two does.
    /// Default: whatever is seen there.
    #[serde(default)]
    on: Option<Names>,
    /// Where it is before the fall, in meters. Default: what the camera sees at the film's first place.
    #[serde(default)]
    at: Option<DVec3>,
    /// Frame, x, y in film pixels from the top left. Frames may be left out.
    #[serde(default)]
    film: Vec<[f64; 3]>,
}

/// One place on one piece.
struct Spot {
    piece: usize,
    at: DVec3,
}
/// All pieces of all rigid steps.
struct Heap {
    pieces: Vec<(String, Solid)>,
    middles: Vec<DVec3>,
    poses: Vec<Vec<Pose>>,
}

fn fits(path: &str, name: &str) -> bool {
    name.strip_suffix('*').map_or(path == name, |p| path.starts_with(p))
}
fn outside(s: &Solid, p: DVec3) -> f64 {
    s.sides.iter().map(|f| (p - f.points[0]).dot(f.normal)).fold(f64::NEG_INFINITY, f64::max)
}
/// How far along a line a convex solid begins.
fn hit(s: &Solid, from: DVec3, way: DVec3) -> Option<f64> {
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for f in &s.sides {
        let (down, off) = (way.dot(f.normal), (f.points[0] - from).dot(f.normal));
        if down.abs() < 1e-12 {
            if off < 0.0 {
                return None;
            }
        } else if down < 0.0 {
            near = near.max(off / down);
        } else {
            far = far.min(off / down);
        }
    }
    (near < far).then_some(near)
}
fn round(x: f64, k: i32) -> f64 {
    let p = 10f64.powi(k);
    (x * p).round() / p + 0.0
}

impl Heap {
    fn new(falls: Vec<Fall>) -> Self {
        let (mut pieces, mut poses) = (vec![], vec![]);
        for f in falls {
            pieces.extend(f.pieces);
            poses.extend(f.poses);
        }
        Self { middles: pieces.iter().map(|p| p.1.mass().center).collect(), pieces, poses }
    }
    fn named(&self, name: &str) -> Res<Vec<usize>> {
        let v: Vec<usize> = (0..self.pieces.len()).filter(|i| fits(&self.pieces[*i].0, name)).collect();
        if !v.is_empty() {
            return Ok(v);
        }
        let mut all: Vec<&String> = self.pieces.iter().map(|p| &p.0).collect();
        all.dedup();
        Err(vec![
            Diagnostic::error("NO_OBJECT", name, "nothing that falls is called that").with(all.into_iter().take(40)),
        ])
    }
    /// Where a place on a piece is after `k` frames; None once the piece was crushed.
    fn place(&self, s: &Spot, k: usize) -> Option<DVec3> {
        let at = &self.poses[s.piece][k];
        (!gone(at, self.middles[s.piece])).then(|| at.point(s.at))
    }
    /// The mean of several, while any is left.
    fn mean(&self, spots: &[Spot], k: usize) -> Option<DVec3> {
        let v: Vec<DVec3> = spots.iter().filter_map(|s| self.place(s, k)).collect();
        (!v.is_empty()).then(|| v.iter().sum::<DVec3>() / v.len() as f64)
    }
    /// What the camera sees at a pixel, among `of`. If the line passes everything by, the closest corner, and how many
    /// pixels away that is.
    fn seen(&self, scene: &Scene, frame: i32, pixel: [f64; 2], of: &[usize]) -> Option<(Spot, f64)> {
        let k = (frame - scene.frames[0]) as usize;
        let [from, way] = scene.sight(f64::from(frame), pixel)?;
        let struck = of
            .iter()
            .filter_map(|&i| {
                let m = &self.poses[i][k];
                let (a, b) = (m.local(from), m.q.conjugate() * way);
                hit(&self.pieces[i].1, a, b).map(|t| (i, t, a + b * t))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((piece, _, at)) = struck {
            return Some((Spot { piece, at }, 0.0));
        }
        of.iter()
            .flat_map(|&i| self.pieces[i].1.points().map(move |p| (i, p)))
            .filter_map(|(i, p)| {
                let now = self.poses[i][k].point(p);
                let q = scene.pixel(f64::from(frame), now)?;
                Some((i, p, (q[0] - pixel[0]).hypot(q[1] - pixel[1]), now.distance(from)))
            })
            .min_by(|a, b| (a.2 + 1e-3 * a.3).total_cmp(&(b.2 + 1e-3 * b.3)))
            .map(|(piece, at, d, _)| (Spot { piece, at }, d))
    }
}

pub fn run(how: &How) -> Res<Value> {
    let begun = std::time::Instant::now();
    let bad = |at: String, m: String| vec![Diagnostic::error("BAD_POINTS", at, m)];
    let shot = Shot::load(&how.shot).map_err(|d| vec![d])?;
    fs::create_dir_all(&how.out).map_err(io_err(&how.out))?;
    let baked = export(&how.shot.with_file_name(&shot.scene), &how.out)?;
    let mut scene = Scene::parse(&fs::read_to_string(&baked).map_err(io_err(&baked))?).map_err(|d| vec![d])?;
    let mut tracks: Option<Tracks> = match &how.points {
        None => None,
        Some(f) => Some(
            serde_json::from_str(&fs::read_to_string(f).map_err(io_err(f))?)
                .map_err(|e| bad(f.display().to_string(), e.to_string()))?,
        ),
    };
    let [first, end] = scene.frames;
    let mut unused = 0;
    if let Some(t) = &mut tracks {
        if scene.cameras.is_empty() {
            return Err(vec![Diagnostic::error(
                "NO_CAMERA",
                "scene",
                "the scene has no camera, so film cannot be compared",
            )]);
        }
        if t.points.is_empty() {
            return Err(bad("points".into(), "name at least one point".into()));
        }
        for (name, p) in &mut t.points {
            if p.film.iter().flatten().any(|x| !x.is_finite()) {
                return Err(bad(
                    format!("points/{name}/film"),
                    "every entry is [frame, x, y], three plain numbers".into(),
                ));
            }
            for f in &mut p.film {
                f[0] = (f[0] + f64::from(t.shift)).round();
            }
            let all = p.film.len();
            p.film.retain(|f| (f64::from(first)..=f64::from(end)).contains(&f[0]));
            unused += all - p.film.len();
            p.film.sort_by(|a, b| a[0].total_cmp(&b[0]));
            if p.film.is_empty() && (p.at.is_none() || all > 0) {
                return Err(bad(
                    format!("points/{name}"),
                    format!(
                        "no film place within the scene's frames {first} to {end}{}",
                        if all > 0 { "; `shift` is added to the film's frame numbers" } else { ", and no `at`" }
                    ),
                ));
            }
        }
    }
    if let Some(f) = how.frames.iter().chain(&how.last).find(|f| !(first..=end).contains(f)) {
        return Err(vec![Diagnostic::error(
            "BAD_FRAME",
            f.to_string(),
            format!("the scene has frames {first} to {end}"),
        )]);
    }
    let filmed = tracks.iter().flat_map(|t| t.points.values()).filter_map(|p| p.film.last()).map(|f| f[0] as i32).max();
    let last = how
        .last
        .unwrap_or_else(|| how.frames.iter().copied().chain(filmed).max().unwrap_or(end))
        .max(first + 1)
        .min(end);
    let (falls, made) = shot.fall(&mut scene, last).map_err(|d| vec![d])?;
    let heap = Heap::new(falls);
    let count = (last - first + 1) as usize;
    let clock = Clock { fps: scene.fps, start: first };
    // From the scene's picture to film pixels, and back.
    let crop = tracks.as_ref().and_then(|t| t.crop).unwrap_or([0.0, 0.0, scene.size[0] as f64, scene.size[1] as f64]);
    if !(crop[2] > 0.0 && crop[3] > 0.0) {
        return Err(bad("crop".into(), "x, y, width, height, the last two above 0".into()));
    }
    let scale = [crop[2] / scene.size[0] as f64, crop[3] / scene.size[1] as f64];
    let film = |p: [f64; 2]| [crop[0] + p[0] * scale[0], crop[1] + p[1] * scale[1]];
    let ours = |p: [f64; 2]| [(p[0] - crop[0]) / scale[0], (p[1] - crop[1]) / scale[1]];

    // ---- What to follow.
    struct Row {
        name: String,
        on: String,
        spots: Vec<Spot>,
        film: Vec<[f64; 3]>,
        aside: f64,
    }
    let mut rows: Vec<Row> = vec![];
    let mut warnings = made.warnings.clone();
    if unused > 0 {
        warnings
            .push(format!("{unused} film places lie outside the scene's frames {first} to {end} and were left out"));
    }
    if let Some(t) = &tracks {
        for (name, p) in &t.points {
            let groups: Vec<Vec<usize>> = match &p.on {
                None => vec![(0..heap.pieces.len()).collect()],
                Some(Names::One(n)) => vec![heap.named(n)?],
                Some(Names::Many(v)) => v.iter().map(|n| heap.named(n)).collect::<Res<_>>()?,
            };
            let mut aside: f64 = 0.0;
            let mut spots = vec![];
            for of in groups {
                if let Some(at) = p.at {
                    let piece = of
                        .into_iter()
                        .min_by(|a, b| outside(&heap.pieces[*a].1, at).total_cmp(&outside(&heap.pieces[*b].1, at)))
                        .unwrap();
                    let far = outside(&heap.pieces[piece].1, at);
                    if far > 2.0 {
                        warnings.push(format!(
                            "points/{name}: `at` lies {far:.1} m outside {}, the nearest piece",
                            heap.pieces[piece].0
                        ));
                    }
                    spots.push(Spot { piece, at });
                } else {
                    let f = p.film[0];
                    let (spot, off) = heap
                        .seen(&scene, f[0] as i32, ours([f[1], f[2]]), &of)
                        .ok_or_else(|| bad(format!("points/{name}"), "the camera sees nothing that falls".into()))?;
                    aside = aside.max(off * scale[0]);
                    spots.push(spot);
                }
            }
            if aside > 0.02 * crop[2] {
                warnings.push(format!("points/{name}: nothing that falls is seen there; the nearest corner, {aside:.0} px away, is followed instead. Check the place, or name the object in `on`"));
            }
            let mut on: Vec<String> = spots.iter().map(|s| format!("{}/{}", heap.pieces[s.piece].0, s.piece)).collect();
            on.dedup();
            rows.push(Row { name: name.clone(), on: on.join(" + "), spots, film: p.film.clone(), aside });
        }
    }
    if tracks.is_none() || !how.of.is_empty() {
        let wanted: Vec<usize> = if how.of.is_empty() {
            (0..heap.pieces.len()).collect()
        } else {
            how.of.iter().map(|n| heap.named(n)).collect::<Res<Vec<_>>>()?.concat()
        };
        let mut by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for i in wanted {
            let v = by.entry(&heap.pieces[i].0).or_default();
            if !v.contains(&i) {
                v.push(i);
            }
        }
        for (path, v) in by {
            rows.push(Row {
                name: path.into(),
                on: format!("{} piece{}", v.len(), if v.len() == 1 { "" } else { "s" }),
                spots: v.into_iter().map(|piece| Spot { piece, at: heap.middles[piece] }).collect(),
                film: vec![],
                aside: 0.0,
            });
        }
    }

    // ---- How it went.
    let picks: Vec<i32> = if how.frames.is_empty() {
        let from = rows.iter().filter_map(|r| r.film.first()).map(|f| f[0] as i32).min().unwrap_or(first);
        let n = 12.min(last - from).max(1);
        (0..=n).map(|i| from + (last - from) * i / n).collect()
    } else {
        how.frames.clone()
    };
    // A start is a move up or down by a hundredth of the picture's height, or by 10 cm any way if there is no film to
    // be compared with.
    let least = 0.01 * crop[3];
    let (mut told, mut every) = (serde_json::Map::new(), serde_json::Map::new());
    let mut misses: Vec<(f64, &str, i32)> = vec![];
    for r in &rows {
        let meters: Vec<Option<DVec3>> = (0..count).map(|k| heap.mean(&r.spots, k)).collect();
        let pixels: Vec<Option<[f64; 2]>> =
            (0..count).map(|k| scene.pixel(f64::from(first) + k as f64, meters[k]?).map(film)).collect();
        // Both count from the film's first frame, so that a set a few pixels off does not look like a wrong fall.
        let base = r.film.first().map_or(0, |f| (f[0] as i32 - first) as usize);
        let moved = |k: usize| Some((meters[k]? - meters[base]?).to_array().map(|x| round(x, 2)));
        let went = |k: usize| {
            let (a, b) = (pixels[k]?, pixels[base]?);
            Some([a[0] - b[0], a[1] - b[1]])
        };
        let filmed: BTreeMap<i32, [f64; 2]> =
            r.film.iter().map(|f| (f[0] as i32, [f[1] - r.film[0][1], f[2] - r.film[0][2]])).collect();
        let at = |f: i32| (f - first) as usize;
        let row = |a: usize, of: &dyn Fn(i32) -> Option<[f64; 2]>| {
            picks.iter().map(|f| of(*f).map(|p| p[a].round() as i64)).collect::<Vec<_>>()
        };
        let here = |f: i32| (f >= first && at(f) < count).then(|| went(at(f))).flatten();
        let mine: Vec<(i32, [f64; 2])> = filmed
            .iter()
            .filter(|f| at(*f.0) > base)
            .filter_map(|(f, p)| here(*f).map(|q| (*f, [q[0] - p[0], q[1] - p[1]])))
            .collect();
        misses.extend(mine.iter().map(|(f, m)| (m[0].hypot(m[1]), r.name.as_str(), *f)));
        let lines: Vec<Value> = (0..count).map(|k| {
            let f = first + k as i32;
            let mut v = json!({"frame": f, "moved_m": moved(k), "px": pixels[k].map(|p| p.map(|x| round(x, 1))), "moved_px": went(k).map(|p| p.map(|x| round(x, 1)))});
            if let Some(p) = filmed.get(&f) { v["film_moved_px"] = json!(p.map(|x| round(x, 1))); v["miss_px"] = json!(went(k).map(|q| round((p[0] - q[0]).hypot(p[1] - q[1]), 1))); }
            v
        }).collect();
        every.insert(r.name.clone(), json!({"on": r.on, "frames": lines}));
        let mut v = json!({"on": r.on});
        let vanished = (0..count).find(|k| meters[*k].is_none());
        if let Some(k) = vanished {
            v["crushed_at"] = json!(first + k as i32);
        }
        if r.film.is_empty() {
            let far = |k: usize| meters[k].zip(meters[0]).map(|(a, b)| a.distance(b));
            v["starts"] = json!((0..count).find(|k| far(*k).is_some_and(|d| d > 0.1)).map(|k| first + k as i32));
            for (a, axis) in ["x_m", "y_m", "z_m"].into_iter().enumerate() {
                v[axis] = json!(
                    picks
                        .iter()
                        .map(|f| (*f >= first && at(*f) < count).then(|| moved(at(*f))).flatten().map(|m| m[a]))
                        .collect::<Vec<_>>()
                );
            }
            if !scene.cameras.is_empty() {
                (v["right_px"], v["down_px"]) = (json!(row(0, &here)), json!(row(1, &here)));
            }
            v["fastest_mps"] = json!(round(
                (1..count).filter_map(|k| Some(meters[k]?.distance(meters[k - 1]?))).fold(0.0, f64::max)
                    / clock.frame_seconds(),
                1
            ));
        } else {
            let mean = |of: &dyn Fn(&[f64; 2]) -> f64| {
                (!mine.is_empty()).then(|| round(mine.iter().map(|m| of(&m.1)).sum::<f64>() / mine.len() as f64, 1))
            };
            v["mean_miss_px"] = json!({"right": mean(&|m| m[0].abs()), "down": mean(&|m| m[1].abs()), "both": mean(&|m| m[0].hypot(m[1]))});
            let start = |p: Option<[f64; 2]>| p.is_some_and(|p| p[1].abs() > least);
            v["starts"] = json!({"film": filmed.iter().find(|f| start(Some(*f.1))).map(|f| *f.0), "ours": (base..count).find(|k| start(went(*k))).map(|k| first + k as i32)});
            // The film may skip frames; the nearest one within two stands in.
            let near = |f: i32| filmed.range(f - 2..=f + 2).min_by_key(|x| (x.0 - f).abs()).map(|x| *x.1);
            for (a, way) in ["right", "down"].into_iter().enumerate() {
                v[format!("{way}_film")] = json!(row(a, &near));
                v[format!("{way}_ours")] = json!(row(a, &here));
            }
            let off = pixels[base].map(|p| [round(p[0] - r.film[0][1], 0), round(p[1] - r.film[0][2], 0)]);
            if off.is_some_and(|o| o[0].hypot(o[1]) >= 3.0) {
                v["set_is_off_px"] = json!(off);
            }
            if r.aside > 1.0 {
                v["nearest_corner_px_away"] = json!(round(r.aside, 0));
            }
        }
        told.insert(r.name.clone(), v);
    }
    let file = how.out.join("fall.json");
    fs::write(&file, json!({"about": "moved_m: right-handed meters, Z up. px: pixels right and down of the picture. Movement counts from the scene's first frame, or the film's first place if there is film.", "points": every}).to_string()).map_err(io_err(&file))?;
    let all = told.len();
    if all > 24 && how.points.is_none() {
        // Too many to read: some from all over, and the file for the rest.
        let keep: Vec<String> =
            told.keys().enumerate().filter(|(i, _)| i * 24 / all != (i + 1) * 24 / all).map(|x| x.1.clone()).collect();
        told.retain(|k, _| keep.contains(k));
        warnings.push(format!(
            "{all} objects fell; 24 of them are shown, all are in {}. Name some with --of",
            file.display()
        ));
    }
    let mut out = json!({"frames": picks, "points": told, "warnings": warnings, "steps": made.report, "file": file, "seconds": round(begun.elapsed().as_secs_f64(), 1),
        "units": "one value for each of `frames`; px are right and down in the picture or film, m along X, Y, Z, all counted from the first frame"});
    if let Some(worst) = misses.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
        // A mean over points and frames, sideways and down together.
        out["mean_miss_px"] = json!(round(misses.iter().map(|m| m.0).sum::<f64>() / misses.len() as f64, 1));
        out["worst"] = json!({"point": worst.1, "frame": worst.2, "miss_px": round(worst.0, 1)});
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_line_finds_the_front_of_a_block() {
        let s = Solid::block(DVec3::ZERO, DVec3::ONE);
        assert_eq!(hit(&s, DVec3::new(0.5, -2.0, 0.5), DVec3::Y), Some(2.0));
        assert_eq!(hit(&s, DVec3::new(1.5, -2.0, 0.5), DVec3::Y), None);
        assert_eq!(hit(&s, DVec3::new(0.5, 2.0, 0.5), DVec3::Y), None);
    }
}
