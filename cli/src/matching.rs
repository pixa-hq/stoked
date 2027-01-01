//! `stoked match`: find a clip's camera, and check a set against the clip.
//! The mathematics are in io/blender/match.py, run with Blender's own Python.
use crate::{
    Res,
    blender::{program, python},
    io_err,
    shoot::export,
};
use clap::Subcommand;
use glam::{DVec2, DVec3};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use stoked_core::{
    Diagnostic,
    scene::{Camera, Object, Scene},
    time::Clock,
};

#[derive(Subcommand)]
pub enum Match {
    /// Solve lens, position and motion of a clip's camera with Blender's motion tracker, and say how far to trust it.
    #[command(
        after_help = "Example:\n  stoked match camera film.mp4 --start 4.15 --seconds 7 --out shots/new/match --hints shots/new/hints.json\nHints (all optional, pixels from the top left): docs/match.md"
    )]
    Camera {
        video: PathBuf,
        /// Folder for camera.json, our copy of the clip and footage.py, the helper for set scripts.
        #[arg(long)]
        out: PathBuf,
        /// Seconds into the film.
        #[arg(long, default_value_t = 0.0)]
        start: f64,
        #[arg(long)]
        seconds: Option<f64>,
        /// Frames per second of the shot; the film's own if left out.
        #[arg(long)]
        fps: Option<f64>,
        /// JSON file with vertical and level lines, a horizon and one known size.
        #[arg(long)]
        hints: Option<PathBuf>,
        #[arg(long, default_value = "auto", value_parser = ["auto", "turning", "moving"])]
        kind: String,
    },
    /// Make the clean picture that `backdrop`, `card` and `on` in footage.py show: moving things removed, taken back
    /// through our display curve.
    Plate {
        dir: PathBuf,
        /// Frames to build it from, before the effect starts, e.g. `1-24`; one frame if the camera travels.
        #[arg(long)]
        frames: Option<String>,
        /// Which of the frames to keep at each pixel: `middle`, or `dark` when what passes in front is brighter than
        /// what stands behind it, as with white water, snow or steam.
        #[arg(long, default_value = "middle", value_parser = ["middle", "dark"])]
        keep: String,
        /// Outline of something to paint out, `x,y,x,y,...`: whatever the set builds for real. Repeatable.
        #[arg(long, value_name = "OUTLINE")]
        erase: Vec<String>,
        /// The shot's file: its `look` says how light becomes color (exposure, glare, video, white, black).
        #[arg(long)]
        look: Option<PathBuf>,
        /// Exposure of the shot's look, if --look is not given.
        #[arg(long)]
        exposure: Option<f64>,
        /// `glare` of the shot's look, if --look is not given.
        #[arg(long)]
        glare: Option<f64>,
    },
    /// Measure sky and sun, for `F.light()` and `F.color()`.
    Light {
        dir: PathBuf,
        #[arg(long)]
        hints: Option<PathBuf>,
        /// The shot's file: its `look` says how light becomes color (exposure, glare, video, white, black).
        #[arg(long)]
        look: Option<PathBuf>,
        #[arg(long)]
        exposure: Option<f64>,
    },
    /// Draw a set's edges over the clip and measure how far off they are, in pixels.
    Check {
        /// The set: a .blend file, or a baked .scene.json.
        set: PathBuf,
        /// Folder made by `match camera`.
        dir: PathBuf,
        #[arg(long, value_delimiter = ',')]
        frames: Vec<i32>,
        /// Part of the clip the set's picture shows: width,height,left,top. Worked out from the camera if left out.
        #[arg(long, value_delimiter = ',')]
        crop: Vec<f64>,
        /// How far to look for the real edge, pixels in a picture 1280 wide.
        #[arg(long, default_value_t = 14.0)]
        reach: f64,
        /// Leave out objects whose path contains this. Repeatable.
        #[arg(long)]
        skip: Vec<String>,
        /// Overlay picture; default DIR/check.png.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn script(dir: &Path, verb: &str, options: &Value) -> Res<Value> {
    let tools = dir.join("tools");
    fs::create_dir_all(&tools).map_err(io_err(&tools))?;
    for (name, text) in [
        ("match.py", include_str!("../../io/blender/match.py")),
        ("solve.py", include_str!("../../io/blender/solve.py")),
        ("track.py", include_str!("../../io/blender/track.py")),
        ("footage.py", include_str!("../../io/blender/footage.py")),
    ] {
        fs::write(tools.join(name), text).map_err(io_err(&tools))?;
    }
    let file = tools.join(format!("{verb}.json"));
    // The options stay beside the pictures: what lies in the shot's folder is named from here, so that the folder can
    // move.
    let mut options = options.clone();
    for v in options.as_object_mut().into_iter().flat_map(|o| o.values_mut()) {
        if let Some(near) = v.as_str().and_then(|p| from_match(Path::new(p), dir)) {
            *v = json!(near);
        }
    }
    fs::write(&file, options.to_string()).map_err(io_err(&file))?;
    let fail = |m: String| vec![Diagnostic::error("MATCH_FAILED", verb, m)];
    let out = Command::new(python()?)
        .args(["-W", "ignore"])
        .arg(tools.join("match.py"))
        .arg(verb)
        .arg(&file)
        .output()
        .map_err(|e| fail(e.to_string()))?;
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<&str> = text.trim().lines().collect();
        return Err(fail(lines[lines.len().saturating_sub(4)..].join("\n")));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(text.lines().last().unwrap_or("")).map_err(|e| fail(format!("{e}: {text}")))
}

/// A full path inside the shot's folder, which holds the match folder `dir`, as seen from `dir`. None if it is
/// elsewhere.
fn from_match(p: &Path, dir: &Path) -> Option<PathBuf> {
    if !p.is_absolute() {
        return None;
    }
    if let Ok(x) = p.strip_prefix(dir) {
        return Some(if x.as_os_str().is_empty() { ".".into() } else { x.into() });
    }
    p.strip_prefix(dir.parent().filter(|d| d.parent().is_some())?).ok().map(|x| Path::new("..").join(x))
}

fn whole(p: &Path) -> Res<PathBuf> {
    fs::canonicalize(p).map_err(io_err(p))
}
fn maybe(p: &Option<PathBuf>) -> Res<Option<PathBuf>> {
    p.as_deref().map(whole).transpose()
}

/// The `look` of a shot's file.
fn look_of(shot: &Option<PathBuf>) -> Res<stoked_rigs::steps::Look> {
    let Some(p) = shot else { return Ok(Default::default()) };
    let mut v: Value = serde_json::from_str(&fs::read_to_string(p).map_err(io_err(p))?)
        .map_err(|e| vec![Diagnostic::error("BAD_SHOT", p.display().to_string(), e.to_string())])?;
    let look: stoked_rigs::steps::Look = match v["look"].take() {
        Value::Null => Default::default(),
        l => serde_json::from_value(l)
            .map_err(|e| vec![Diagnostic::error("BAD_LOOK", p.display().to_string(), e.to_string())])?,
    };
    Ok(look)
}

pub fn run(what: Match) -> Res<Value> {
    match what {
        Match::Camera { video, out, start, seconds, fps, hints, kind } => {
            fs::create_dir_all(&out).map_err(io_err(&out))?;
            let out = whole(&out)?;
            script(
                &out,
                "camera",
                &json!({"video": whole(&video)?, "out": out, "start": start, "seconds": seconds, "fps": fps, "hints": maybe(&hints)?, "kind": kind, "blender": program()?}),
            )
        }
        Match::Plate { dir, frames, keep, erase, look, exposure, glare } => {
            let look = look_of(&look)?;
            let (exposure, glare) = (exposure.unwrap_or(look.exposure.at(1)), glare.unwrap_or(look.glare));
            let dir = whole(&dir)?;
            let erase = erase
                .iter()
                .map(|e| match e.split(',').map(|v| v.trim().parse()).collect::<Result<Vec<f64>, _>>() {
                    Ok(v) if v.len() >= 6 && v.len() % 2 == 0 => Ok(v),
                    _ => Err(vec![Diagnostic::error(
                        "BAD_OUTLINE",
                        "--erase",
                        format!("'{e}': expected at least three corners as x,y,x,y,x,y"),
                    )]),
                })
                .collect::<Result<Vec<_>, _>>()?;
            script(
                &dir,
                "plate",
                &json!({"dir": dir, "frames": frames, "keep": keep, "erase": erase, "exposure": exposure, "glare": glare, "look": {"video": look.video, "white": look.white, "black": look.black}}),
            )
        }
        Match::Light { dir, hints, look, exposure } => {
            let (dir, look) = (whole(&dir)?, look_of(&look)?);
            script(
                &dir,
                "light",
                &json!({"dir": dir, "hints": maybe(&hints)?, "exposure": exposure.unwrap_or(look.exposure.at(1)), "look": {"video": look.video, "white": look.white, "black": look.black}}),
            )
        }
        Match::Check { set, dir, frames, crop, reach, skip, out } => {
            let (set, dir) = (whole(&set)?, whole(&dir)?);
            let baked = if set.extension().is_some_and(|e| e == "json") { set } else { export(&set, &dir)? };
            let scene = Scene::parse(&fs::read_to_string(&baked).map_err(io_err(&baked))?).map_err(|d| vec![d])?;
            let camera = scene
                .cameras
                .first()
                .ok_or_else(|| vec![Diagnostic::error("NO_CAMERA", "scene", "the scene has no camera")])?;
            let file = dir.join("camera.json");
            let solved: Value = serde_json::from_str(&fs::read_to_string(&file).map_err(io_err(&file))?)
                .map_err(|e| vec![Diagnostic::error("BAD_CAMERA", file.display().to_string(), e.to_string())])?;
            let num = |v: &Value| v.as_f64().unwrap_or(0.0);
            let size = [num(&solved["size"][0]), num(&solved["size"][1])];
            let crop: [f64; 4] = match crop.len() {
                0 => {
                    // The set's camera is the clip's, shifted and cropped.
                    let focal =
                        num(if solved["focal_px"].is_array() { &solved["focal_px"][0] } else { &solved["focal_px"] });
                    let h = 2.0 * (0.5 * camera.vfov_rad).tan() * focal;
                    let w = h * scene.size[0] as f64 / scene.size[1] as f64;
                    [w, h, 0.5 * (size[0] + camera.shift[0] * w - w), 0.5 * (size[1] - camera.shift[1] * h - h)]
                }
                4 => [crop[0], crop[1], crop[2], crop[3]],
                _ => return Err(vec![Diagnostic::error("BAD_CROP", "--crop", "expected width,height,left,top")]),
            };
            let last = scene.frames[1].min(solved["frames"][1].as_i64().unwrap_or(i64::from(scene.frames[1])) as i32);
            let frames = if frames.is_empty() {
                (0..3).map(|i| scene.frames[0] + (last - scene.frames[0]) * i / 2).collect()
            } else {
                frames
            };
            if let Some(f) = frames.iter().find(|f| **f < scene.frames[0] || **f > last) {
                return Err(vec![Diagnostic::error(
                    "BAD_FRAME",
                    f.to_string(),
                    format!("set and clip share frames {} to {last}", scene.frames[0]),
                )]);
            }
            let names: Vec<&String> = scene.objects.iter().map(|o| &o.path).collect();
            let clock = Clock { fps: scene.fps, start: scene.frames[0] };
            let seen: Vec<Value> = frames
                .iter()
                .map(|f| {
                    let place = |p: DVec2| [crop[2] + p.x * crop[0], crop[3] + p.y * crop[1]];
                    let lines: Vec<Value> =
                        edges(&scene, &clock, camera, *f, &skip, crop[0], 16.0 * size[0].max(size[1]) / 1280.0)
                            .into_iter()
                            .map(|(a, b, k)| {
                                let (a, b) = (place(a), place(b));
                                json!([a[0], a[1], b[0], b[1], k])
                            })
                            .collect();
                    json!({"frame": f, "edges": lines})
                })
                .collect();
            let list = dir.join("edges.json");
            fs::write(
                &list,
                json!({"size": size, "crop": [crop[2], crop[3], crop[0], crop[1]], "objects": names, "frames": seen})
                    .to_string(),
            )
            .map_err(io_err(&list))?;
            let picture = match out {
                Some(p) => std::path::absolute(&p).map_err(io_err(&p))?,
                None => dir.join("check.png"),
            };
            script(
                &dir,
                "check",
                &json!({"edges": list, "clip": dir.join("clip.mp4"), "reach": reach, "picture": picture}),
            )
        }
    }
}

/// Visible pieces of the edges a person would draw, as shares of the picture: outlines, corners and rims. What wears
/// the footage is compared too, but only where its outline stands before something farther away: the footage on it
/// hides its corners. Cards, backdrops and others that are dressed and ghosts are the footage itself, and say nothing.
/// `wide` and `least`: pixels across the picture, and of the shortest edge worth looking for.
pub fn edges(
    scene: &Scene,
    clock: &Clock,
    camera: &Camera,
    frame: i32,
    skip: &[String],
    wide: f64,
    least: f64,
) -> Vec<(DVec2, DVec2, usize)> {
    let t = clock.seconds(f64::from(frame));
    let view = camera.pose(clock, t);
    let tan = (0.5 * camera.vfov_rad).tan();
    let aspect = scene.size[0] as f64 / scene.size[1] as f64;
    let see = |p: DVec3| {
        let l = view.local(p);
        (l.z < -1e-3).then(|| {
            DVec2::new(
                0.5 * (l.x / (-l.z * tan * aspect) + 1.0 - camera.shift[0]),
                0.5 * (1.0 - l.y / (-l.z * tan) + camera.shift[1]),
            )
        })
    };
    let dressed = |o: &Object| scene.materials[&o.material].plate;
    let shown: Vec<_> = scene
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| !(dressed(o) && o.ghost))
        .map(|(k, o)| (k, o, o.pose(clock, t)))
        .collect();
    // A ball around each object, so that most of them can be passed over at once.
    let balls: Vec<(DVec3, f64)> = shown
        .iter()
        .map(|(_, o, pose)| {
            let (lo, hi) =
                o.points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
            (pose.point(0.5 * (lo + hi)), 0.5 * lo.distance(hi))
        })
        .collect();
    // How deep the first thing lies in the direction of a place in the picture.
    let depth = |at: DVec2| {
        let far = view.point(
            DVec3::new(
                (2.0 * at.x - 1.0 + camera.shift[0]) * tan * aspect,
                (1.0 + camera.shift[1] - 2.0 * at.y) * tan,
                -1.0,
            ) * 1e4,
        );
        let way = (far - view.p).normalize();
        shown
            .iter()
            .zip(&balls)
            .filter(|(_, (c, r))| {
                let t = (*c - view.p).dot(way).max(0.0);
                (view.p + way * t).distance_squared(*c) <= r * r
            })
            .filter_map(|((_, o, pose), _)| o.bvh.segment(pose.local(view.p), pose.local(far)))
            .map(|h| h.t * 1e4)
            .fold(f64::INFINITY, f64::min)
    };
    shown
        .par_iter()
        .filter(|(_, o, _)| !skip.iter().any(|s| o.path.contains(s)))
        .flat_map_iter(|(k, o, pose)| {
            let mut out = vec![];
            let points: Vec<DVec3> = o.points.iter().map(|p| pose.point(*p)).collect();
            // Corners split for shading are one corner here.
            let mut same: HashMap<[i64; 3], u32> = HashMap::new();
            let id: Vec<u32> = o
                .points
                .iter()
                .enumerate()
                .map(|(i, p)| *same.entry([p.x, p.y, p.z].map(|x| (x * 1e4).round() as i64)).or_insert(i as u32))
                .collect();
            let mut sides: HashMap<[u32; 2], Vec<DVec3>> = HashMap::new();
            for tri in &o.triangles {
                let c = tri.map(|i| id[i as usize]);
                let n = (points[c[1] as usize] - points[c[0] as usize])
                    .cross(points[c[2] as usize] - points[c[0] as usize])
                    .normalize_or_zero();
                if n == DVec3::ZERO {
                    continue;
                }
                for (a, b) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])] {
                    sides.entry([a.min(b), a.max(b)]).or_default().push(n);
                }
            }
            let mut list: Vec<_> = sides.into_iter().collect();
            list.sort_by_key(|e| e.0);
            for ([a, b], n) in list {
                let (a, b) = (points[a as usize], points[b as usize]);
                let facing = |n: &DVec3| n.dot(view.p - a) > 0.0;
                let drawn = n.len() != 2 || n[0].dot(n[1]) < 0.9 || facing(&n[0]) != facing(&n[1]);
                if !drawn {
                    continue;
                }
                let (Some(pa), Some(pb)) = (see(a), see(b)) else { continue };
                if pa.max(pb).min_element() < 0.0 || pa.min(pb).max_element() > 1.0 {
                    continue;
                }
                if dressed(o) {
                    let (m, d) = (0.5 * (pa + pb), (pb - pa) * DVec2::new(1.0, 1.0 / aspect));
                    let side = DVec2::new(-d.y, d.x * aspect).normalize_or_zero() * 2.0 / wide;
                    let own = -0.5 * (view.local(a).z + view.local(b).z);
                    if depth(m + side).max(depth(m - side)) < 1.03 * own {
                        continue;
                    }
                }
                // Walk it in steps of about four pixels and keep the pieces nothing hides.
                let steps =
                    ((((pb - pa) * DVec2::new(1.0, 1.0 / aspect)).length() * wide / 4.0).ceil() as usize).clamp(1, 600);
                let clear = |f: f64| {
                    let p = a.lerp(b, f);
                    let Some(q) = see(p) else { return false };
                    if q.min_element() < 0.0 || q.max_element() > 1.0 {
                        return false;
                    }
                    let near = view.p.lerp(p, 0.998);
                    let (way, long) = ((near - view.p).normalize(), near.distance(view.p));
                    shown.iter().zip(&balls).all(|((_, o, pose), (at, r))| {
                        let t = (*at - view.p).dot(way).clamp(0.0, long);
                        (view.p + way * t).distance_squared(*at) > r * r
                            || o.bvh.segment(pose.local(view.p), pose.local(near)).is_none()
                    })
                };
                let mut from = None;
                for i in 0..=steps {
                    let open = i < steps && clear((i as f64 + 0.5) / steps as f64);
                    match (open, from) {
                        (true, None) => from = Some(i),
                        (false, Some(s)) => {
                            if let (Some(x), Some(y)) =
                                (see(a.lerp(b, s as f64 / steps as f64)), see(a.lerp(b, i as f64 / steps as f64)))
                            {
                                out.push((x, y, *k));
                            }
                            from = None;
                        }
                        _ => {}
                    }
                }
            }
            join(out, wide, aspect, least)
        })
        .collect()
}

/// Fine meshes have edges shorter than `least` pixels, too short to be found in a picture `wide` pixels wide. This
/// links short pieces that meet, and draws each run anew with pieces as long as it stays straight.
fn join(pieces: Vec<(DVec2, DVec2, usize)>, wide: f64, aspect: f64, least: f64) -> Vec<(DVec2, DVec2, usize)> {
    let size = DVec2::new(wide, wide / aspect);
    let (mut out, short): (Vec<_>, Vec<_>) =
        pieces.into_iter().partition(|(a, b, _)| ((*b - *a) * size).length() >= least);
    let key = |p: DVec2| [p.x, p.y].map(|v| (v * 1e7).round() as i64);
    let mut ends: HashMap<[i64; 2], Vec<usize>> = HashMap::new();
    for (i, (a, b, _)) in short.iter().enumerate() {
        ends.entry(key(*a)).or_default().push(i);
        ends.entry(key(*b)).or_default().push(i);
    }
    let mut used = vec![false; short.len()];
    for i in 0..short.len() {
        if std::mem::replace(&mut used[i], true) {
            continue;
        }
        let mut run = std::collections::VecDeque::from([short[i].0, short[i].1]);
        for forward in [true, false] {
            loop {
                let n = run.len();
                let (tip, before) = if forward { (run[n - 1], run[n - 2]) } else { (run[0], run[1]) };
                let way = ((tip - before) * size).normalize_or_zero();
                // The straightest way on, or the end if each turns by more than 60 degrees.
                let next = ends[&key(tip)]
                    .iter()
                    .filter(|j| !used[**j])
                    .map(|j| {
                        let to = if key(short[*j].0) == key(tip) { short[*j].1 } else { short[*j].0 };
                        (((to - tip) * size).normalize_or_zero().dot(way), *j, to)
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                match next {
                    Some((c, j, to)) if c > 0.5 => {
                        used[j] = true;
                        if forward { run.push_back(to) } else { run.push_front(to) }
                    }
                    _ => break,
                }
            }
        }
        let mut from = 0;
        while from + 1 < run.len() {
            let straight = |to: usize| {
                let d = ((run[to] - run[from]) * size).normalize_or_zero();
                (from + 1..to).all(|m| {
                    let v = (run[m] - run[from]) * size;
                    (v.x * d.y - v.y * d.x).abs() < least / 13.0 && v.dot(d) >= 0.0
                })
            };
            let mut to = from + 1;
            while to + 1 < run.len() && straight(to + 1) {
                to += 1;
            }
            out.push((run[from], run[to], short[i].2));
            from = to;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_pieces_become_long_straight_ones() {
        let p =
            |i: usize| DVec2::new(0.1 + 0.004 * i as f64, if i <= 50 { 0.5 } else { 0.5 + 0.004 * (i - 50) as f64 });
        let mut short: Vec<_> =
            (0..100).map(|i| if i % 3 == 0 { (p(i + 1), p(i), 7) } else { (p(i), p(i + 1), 7) }).collect();
        short.swap(3, 90);
        let long = join(short, 1000.0, 1.0, 12.5);
        assert_eq!(long.len(), 2, "{long:?}");
        assert!(long.iter().all(|(a, b, k)| *k == 7 && a.distance(*b) > 0.19), "{long:?}");
        assert_eq!(join(vec![(p(0), p(40), 1), (p(40), p(80), 1)], 1000.0, 1.0, 12.5).len(), 2);
    }
    #[test]
    fn what_the_shot_holds_is_named_from_its_match_folder() {
        let near = |p: &str| from_match(Path::new(p), Path::new("/work/shot/match")).map(|p| p.display().to_string());
        assert_eq!(near("/work/shot/match/clip.mp4").as_deref(), Some("clip.mp4"));
        assert_eq!(near("/work/shot/match").as_deref(), Some("."));
        assert_eq!(near("/work/shot/hints.json").as_deref(), Some("../hints.json"));
        assert_eq!((near("/work/film.mp4"), near("auto")), (None, None));
    }
}
