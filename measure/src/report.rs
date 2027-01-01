//! Two studies side by side: what differs, when, where, and by how much more than the footage differs from itself.
use super::{
    Sim, camera,
    clip::{Clip, Source},
    middle,
    outline::{self, Doubt, ENDS, Outline},
    study::{Burst, LOOKS, SIZES, STREAMS, Skin, Stream, Study},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use stoked_core::Diagnostic;

/// What to compare, and how.
pub struct Ask {
    pub render: PathBuf,
    pub footage: PathBuf,
    /// Second of the footage where the render begins; found by itself if left out.
    pub start: Option<f64>,
    /// x, y, w, h in footage pixels.
    pub crop: Option<[usize; 4]>,
    /// Compare this part only, of render and footage alike: x, y, w, h as shares of the render's picture.
    pub part: Option<[f32; 4]>,
    /// Shares of the picture, or of `part` if there is one: x, y, w, h.
    pub still: Option<[f32; 4]>,
    pub regions: Vec<(String, [f32; 4])>,
    /// Do not shift or zoom the crop to fit the render better.
    pub keep_crop: bool,
    /// Speed of a frame folder.
    pub fps: f64,
    /// Seconds in each stretch of time in which streams are compared.
    pub window: f64,
}

/// One difference. `size` is how many times the smallest change a viewer would likely notice; `noise` is what the same
/// measure gives for the footage against a worn copy of itself.
#[derive(Clone, Debug, Serialize)]
pub struct Finding {
    pub what: &'static str,
    pub say: String,
    pub at_s: f64,
    pub place: String,
    pub film: f64,
    pub render: f64,
    pub unit: &'static str,
    pub noise: f64,
    pub size: f64,
    #[serde(skip)]
    pub area: Option<[f32; 4]>,
}

/// Film and render at one moment, lined up.
pub struct Pair {
    pub seconds: f64,
    pub film: Vec<u8>,
    pub render: Vec<u8>,
    pub label: String,
    pub boxes: Vec<[f32; 4]>,
}
/// What was found: for reading, as curves, and as pictures of `w` by `h` pixels.
pub struct Answer {
    pub value: Value,
    pub curves: Value,
    pub pairs: Vec<Pair>,
    /// What was taken for motion and material, at even times.
    pub marked: Vec<Pair>,
    pub w: usize,
    pub h: usize,
}

const LONGEST: f64 = 20.0;
fn s_of(k: usize, fps: f64) -> f64 {
    k as f64 / fps
}
fn round(x: f64, k: i32) -> f64 {
    let p = 10f64.powi(k);
    (x * p).round() / p
}

/// The part `p` (shares) of a box of pixels.
fn part_of(b: [usize; 4], p: [f32; 4]) -> [usize; 4] {
    let at = |n: usize, share: f32| ((n as f32 * share).round() as usize).min(n);
    let (x, y) = (at(b[2], p[0]), at(b[3], p[1]));
    [b[0] + x, b[1] + y, at(b[2], p[0] + p[2]) - x, at(b[3], p[1] + p[3]) - y]
}

/// Compares a render with footage.
pub fn run(ask: &Ask) -> Result<Answer, Diagnostic> {
    let clock = std::time::Instant::now();
    let (render, film) = (Source::open(&ask.render, ask.fps)?, Source::open(&ask.footage, ask.fps)?);
    let mut notes: Vec<String> = vec![];
    let fps = render.fps.min(30.0);
    let mut seconds = render.seconds;
    if seconds > LONGEST {
        notes.push(format!("only the first {LONGEST} s of the render were measured"));
        seconds = LONGEST;
    }
    let shape = render.w as f64 / render.h as f64;
    let crop = match ask.crop {
        Some([x, y, w, h]) => {
            if w == 0 || h == 0 || x + w > film.w || y + h > film.h {
                return Err(Diagnostic::error(
                    "BAD_CROP",
                    "--crop",
                    format!("{x},{y},{w},{h} does not fit in the footage, which is {} x {}", film.w, film.h),
                ));
            }
            if ((w as f64 / h as f64) / shape - 1.0).abs() > 0.02 {
                return Err(Diagnostic::error(
                    "BAD_CROP",
                    "--crop",
                    format!(
                        "the crop is {:.2} wide for its height and the render {shape:.2}; pictures would be stretched",
                        w as f64 / h as f64
                    ),
                )
                .with([format!("{x},{y},{w},{}", (w as f64 / shape).round())]));
            }
            [x, y, w, h]
        }
        None => {
            let (w, h) = if film.w as f64 / film.h as f64 > shape {
                ((film.h as f64 * shape).round() as usize, film.h)
            } else {
                (film.w, (film.w as f64 / shape).round() as usize)
            };
            [(film.w - w) / 2, (film.h - h) / 2, w, h]
        }
    };
    // From here on the part is the whole picture, in both clips.
    let whole = [0, 0, render.w, render.h];
    let (view, crop) = ask.part.map_or((whole, crop), |p| (part_of(whole, p), part_of(crop, p)));
    if ask.part.is_some() && view[2].min(view[3]).min(crop[2]).min(crop[3]) < 64 {
        return Err(Diagnostic::error(
            "BAD_PART",
            "--part",
            format!(
                "only {}x{} pixels of the render and {}x{} of the footage; at least 64 each way are needed",
                view[2], view[3], crop[2], crop[3]
            ),
        ));
    }
    let shape = view[2] as f64 / view[3] as f64;
    if let Some(s) = ask.start
        && !(0.0..film.seconds).contains(&s)
    {
        return Err(Diagnostic::error("BAD_START", "--start", format!("the footage lasts {:.2} s", film.seconds)));
    }
    // Never larger than either picture, or detail would be compared with blur of our own making.
    let long = 640.min(view[2].max(view[3])).min(crop[2].max(crop[3]));
    let even = |x: f64| ((x / 4.0).round() as usize * 4).max(32);
    let (w, h) = if shape >= 1.0 {
        (even(long as f64), even(long as f64 / shape))
    } else {
        (even(long as f64 * shape), even(long as f64))
    };

    // First look: the render in full, and a small copy of the film around where it may start.
    let (from, span) = match ask.start {
        Some(s) => {
            let a = (s - 4.0).max(0.0);
            (a, s - a + seconds + 4.0)
        }
        None => (0.0, film.seconds.min(60.0)),
    };
    if ask.start.is_none() && film.seconds > 60.0 {
        notes.push(
            "the start was looked for in the first 60 s of the footage; name it with --start if it is later".into(),
        );
    }
    let (big, scout) = rayon::join(
        || render.read(0.0, seconds, fps, view, w, h, false),
        || film.read(from, span, fps, crop, w / 2, h / 2, false),
    );
    let (big, scout) = (big?, scout?);
    let small = big.half();
    let (path, scouted) = rayon::join(|| camera::follow(&small, None), || camera::follow(&scout, ask.still));
    if ask.still.is_some() && scouted.is_none() {
        return Err(Diagnostic::error("NO_BACKGROUND", "--still", "nothing with enough texture to follow there")
            .with(["name a part with edges, such as a building behind", "leave --still out"]));
    }
    let own = path.unwrap_or(camera::Path::still(small.frames.len()));
    let (big, small) = if own.at.iter().all(|s| *s == Sim::NONE) {
        (big, small)
    } else {
        (camera::redraw(&big, |k| own.at[k].scaled(2.0)).0, camera::redraw(&small, |k| own.at[k]).0)
    };

    let scouted = scouted.unwrap_or(camera::Path::still(scout.frames.len()));
    let calm_film = camera::redraw(&scout, |k| scouted.at[k]).0;
    let tries = camera::when(&camera::stir(&small), &camera::stir(&calm_film));
    let best = tries.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    let second = tries.iter().filter(|t| (t.0 - best.0).abs() as f64 > 0.6 * fps).map(|t| t.1).fold(0.0, f32::max);
    let found = from + best.0 as f64 / fps;
    let start = ask.start.unwrap_or(found);
    let here = tries.iter().min_by_key(|t| (t.0 - ((start - from) * fps).round() as i32).abs()).unwrap().1;
    // The film may begin after the render does; then the render's opening has nothing to be held against.
    let skip = if start < 0.0 { (-start * fps).ceil() as usize } else { 0 };
    let start = start.max(0.0);
    let cut = |c: Clip| Clip { frames: c.frames.into_iter().skip(skip).collect(), ..c };
    let (big, small) = (cut(big), cut(small));
    let long = big.frames.len() as f64 / fps;

    // The film itself, and a worn copy: one frame later, cut 1% tighter all round, squeezed hard: any difference
    // between the two is not a real one.
    let tight =
        [crop[0] + crop[2] / 100, crop[1] + crop[3] / 100, crop[2] - crop[2] / 100 * 2, crop[3] - crop[3] / 100 * 2];
    let (real, worn) = rayon::join(
        || film.read(start, long, fps, crop, w, h, false),
        || film.read(start + 1.0 / fps, long, fps, tight, w, h, true),
    );
    let (real, worn) = (real?, worn?);
    let n = real.frames.len().min(big.frames.len());
    if n < big.frames.len() {
        notes.push(format!("the footage ends {:.1} s before the render does", (big.frames.len() - n) as f64 / fps));
    }
    let trim = |mut c: Clip, n: usize| {
        c.frames.truncate(n);
        c
    };
    let (big, small, real) = (trim(big, n), trim(small, n), trim(real, n));
    let (real_small, worn_small) = (real.half(), worn.half());
    let (a, b) = rayon::join(|| camera::follow(&real_small, ask.still), || camera::follow(&worn_small, ask.still));
    let (a, b) = (a.unwrap_or(camera::Path::still(n)), b.unwrap_or(camera::Path::still(worn.frames.len())));
    let (fit, before, after) = camera::frame(&small.gray(0), &real_small.gray(0));
    let used = !ask.keep_crop && after > before + 0.03;
    let fit = if used { fit } else { Sim::NONE };
    let loosen = {
        let (z, x, y) = (
            crop[2] as f32 / tight[2] as f32,
            (tight[0] - crop[0]) as f32 / crop[2] as f32 * (w / 2) as f32,
            (tight[1] - crop[1]) as f32 / crop[3] as f32 * (h / 2) as f32,
        );
        Sim { a: z, b: 0.0, tx: -x * z, ty: -y * z }
    };
    let place = |c: &Clip, p: &camera::Path, k: f32| {
        let own = std::ptr::eq(p, &b);
        camera::redraw(c, |i| p.at[i].after(&if own { loosen.after(&fit) } else { fit }).scaled(k))
    };
    let ((real, _), (real_small, seen)) = rayon::join(|| place(&real, &a, 2.0), || place(&real_small, &a, 1.0));
    let ((worn, _), (worn_small, worn_seen)) = rayon::join(|| place(&worn, &b, 2.0), || place(&worn_small, &b, 1.0));
    let (mut f, (mut r, mut z)) = rayon::join(
        || Study::new(&real, &real_small, &seen, &ask.regions),
        || {
            rayon::join(
                || Study::new(&big, &small, &seen, &ask.regions),
                || Study::new(&worn, &worn_small, &worn_seen, &ask.regions),
            )
        },
    );

    if (ask.window - super::study::WINDOW).abs() > 1e-6 {
        for (s, c) in [(&mut f, &real_small), (&mut r, &small), (&mut z, &worn_small)] {
            s.windows = super::study::windows(c, ask.window);
        }
    }

    // Outside what the camera saw there is nothing to compare: gray it out in both.
    let dim = |c: &Clip, k: usize| {
        let mut p = c.frames[k].clone();
        for y in 0..h {
            for x in 0..w {
                if !seen[k][(y / 2).min(h / 2 - 1) * (w / 2) + (x / 2).min(w / 2 - 1)] {
                    p[(y * w + x) * 3..][..3].fill(60);
                }
            }
        }
        p
    };
    // ---- What to be careful about.
    let held = middle(a.agreed.clone(), 0.1);
    let drift = a.at.iter().map(|s| s.tx.hypot(s.ty)).fold(0.0, f32::max) * 2.0 / w as f32;
    if drift > 0.01 && held < 0.35 {
        notes.push(format!("camera motion is uncertain: at worst only {:.0}% of the background agreed on it; name a part that stands still with --still x,y,w,h", held * 100.0));
    }
    if after < 0.45 {
        notes.push(format!("the first frames look little alike ({after:.2} of 1), so places may not correspond; check --crop and --start in the sheet"));
    }
    if best.1 - second < 0.02 && ask.start.is_none() {
        notes.push("several starts fit about equally well; check the sheet and give --start".into());
    }
    if best.1 < 0.65 && ask.start.is_none() {
        notes.push(format!("the start was a weak guess ({:.2} of 1); check it in the sheet and give --start", best.1));
    }
    if let Some(c) = super::alone::cuts(&real_small).first() {
        notes.push(format!(
            "the footage cuts to another shot {:.2} s in; choose --start so that it stays in one shot",
            s_of(*c, fps)
        ));
    }
    for (st, name) in [(&f, "footage"), (&r, "render")] {
        if st.moves.is_some_and(|m| (m as f64) < 0.3 * fps) {
            notes.push(format!("the {name} is already moving when the clip begins, so what is new and what was there cannot be told apart well there; begin earlier if you can"));
        }
    }
    // Something solid that moves changes the picture too; then only what churns counts as cloud.
    let edges = |c: &Clip, seen: &[Vec<bool>], s: &Study| outline::of(c, seen, s.moves.map(|_| s.masks.as_slice()));
    let (of, (or, oz)) = rayon::join(
        || edges(&real_small, &seen, &f),
        || rayon::join(|| edges(&small, &seen, &r), || edges(&worn_small, &worn_seen, &z)),
    );
    let mut findings = findings(&f, &r, &z, (view[2] as f32, view[3] as f32));
    findings.retain(|f| f.what != "outline");
    findings.extend(outlines(&of, &or, &oz, fps));
    let (mut real_ones, mut minor): (Vec<Finding>, Vec<Finding>) =
        findings.into_iter().partition(|f| f.size >= 1.0 && (f.film - f.render).abs() > 2.0 * f.noise);
    real_ones.sort_by(|a, b| b.size.total_cmp(&a.size));
    minor.retain(|f| f.size < 1.0 || f.noise > 0.0);
    let near: Vec<&'static str> = {
        let mut v = vec![];
        for f in &minor {
            if !v.contains(&f.what) && !real_ones.iter().any(|g| g.what == f.what) {
                v.push(f.what);
            }
        }
        v
    };

    // ---- Pictures of the worst moments, no two close together.
    let mut pairs: Vec<Pair> = vec![];
    for (i, d) in real_ones.iter().enumerate() {
        if let Some(p) = pairs.iter_mut().find(|p| (p.seconds - d.at_s).abs() < 0.35) {
            if p.label.len() < 24 {
                p.label += &format!("/{}", i + 1);
                p.boxes.extend(d.area);
            }
            continue;
        }
        if pairs.len() >= 6 {
            continue;
        }
        let k = ((d.at_s * fps).round() as usize).min(n - 1);
        pairs.push(Pair {
            seconds: d.at_s,
            film: dim(&real, k),
            render: dim(&big, k),
            label: format!("{:.2}S NO.{}", d.at_s, i + 1),
            boxes: d.area.into_iter().collect(),
        });
    }
    if pairs.is_empty() {
        for k in [n / 4, n / 2, n * 3 / 4] {
            pairs.push(Pair {
                seconds: k as f64 / fps,
                film: dim(&real, k),
                render: dim(&big, k),
                label: format!("{:.2}S", k as f64 / fps),
                boxes: vec![],
            });
        }
    }
    pairs.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));

    let turned: Vec<Value> = real_ones
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut v = json!({"no": i + 1, "film_s": round(f.at_s + start, 2)});
            for (k, x) in serde_json::to_value(f).unwrap().as_object().unwrap() {
                v[k] = x.clone();
            }
            v
        })
        .collect();
    let events = |s: &Study| {
        let mut e: Vec<(usize, String)> = s
            .bursts
            .iter()
            .filter(|b| b.size >= 0.0075)
            .map(|b| {
                (b.frame, format!("new material at the {}, {:.1}% of the picture", spot(b.x, b.y), b.size * 100.0))
            })
            .collect();
        if let Some((k, b)) = s.begins {
            e.push((
                k,
                format!(
                    "a first small part of the subject starts to move, at the {}",
                    spot(b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)
                ),
            ));
        }
        if let Some(k) = s.moves {
            e.push((k, "a quarter of the subject is on its way".into()));
        }
        e.sort();
        e.into_iter().take(12).map(|(k, t)| format!("{:.2} s: {t}", k as f64 / fps)).collect::<Vec<_>>()
    };
    let value = json!({
        "differences": turned,
        "alike_or_within_noise": near,
        "streams": streaming(&f, &r, &z, (view[2] as f32, view[3] as f32)),
        "outline": outline_table(&of, &or, fps),
        "events": {"film": events(&f), "render": events(&r)},
        "lined_up": {"footage_start_s": round(start, 2), "best_start_s": round(found, 2), "likeness_here": round(here as f64, 2), "likeness_at_best": round(best.1 as f64, 2), "likeness_elsewhere": round(second as f64, 2),
            "crop": crop, "framing": if used { json!({"shift_percent": [round(((fit.at(w as f32 / 4.0, 0.0).0 - w as f32 / 4.0) * 200.0 / w as f32) as f64, 1), round(((fit.at(0.0, h as f32 / 4.0).1 - h as f32 / 4.0) * 200.0 / h as f32) as f64, 1)], "zoom": round(fit.a as f64, 3)}) } else { json!("as cropped") }, "first_frame_likeness": round(if used { after } else { before } as f64, 2), "likeness_as_cropped": round(before as f64, 2),
            "camera_drift_percent": round(drift as f64 * 100.0, 1), "background_agreeing": round(held as f64, 2), "seconds": round(n as f64 / fps, 2), "size": [w, h]},
        "careful": notes,
        "cannot_judge": ["whether it looks real: no difference listed is not proof of a match", "shape and style of the smoke, debris or water beyond size, edges and contrast", "depth, and motion toward the camera", "which cause made a difference: smoke, people and leaves all count as things that change", "`size` compares unlike things by rule of thumb; read the differences, do not add them up"],
        "took_s": round(clock.elapsed().as_secs_f64(), 1),
    });
    let line = |v: &[f32]| {
        v.iter()
            .step_by(2)
            .map(|x| if x.is_finite() { json!(round(*x as f64, 3)) } else { Value::Null })
            .collect::<Vec<_>>()
    };
    let one = |s: &Study| {
        json!({
            "material_share": line(&s.area), "material_left": line(&s.left), "material_right": line(&s.right), "material_top": line(&s.top),
            "turn_deg": line(&s.body.iter().map(|b| b.map_or(f32::NAN, |b| b.0)).collect::<Vec<_>>()), "regions": s.regions.iter().map(|g| json!({"name": g.name, "box": g.frame, "right": line(&g.at.iter().map(|p| p.map_or(f32::NAN, |p| p.0)).collect::<Vec<_>>()), "down": line(&g.at.iter().map(|p| p.map_or(f32::NAN, |p| p.1)).collect::<Vec<_>>())})).collect::<Vec<_>>(),
            "look": s.skin.iter().map(|k| json!({"s": round(k.frame as f64 / fps, 2), "dark": k.dark.round(), "mid": k.mid.round(), "light": k.light.round(), "rgb": k.rgb.map(|x| x.round()), "detail_percent": k.detail.map(|x| round(x as f64, 1)), "edge_percent": if k.edge.is_finite() { json!(round(k.edge as f64 * 100.0, 2)) } else { Value::Null }})).collect::<Vec<_>>(),
            "flicker": round(s.flicker as f64, 2), "shimmer": s.shimmer.iter().map(|x| round(*x as f64, 2)).collect::<Vec<_>>(), "patches_followed": s.tracks.len(), "picture_noise": s.noise,
        })
    };
    let curves = json!({"seconds_between_values": 2.0 / fps, "about": "shares of the picture, from its left and top; `look` is the new material only", "film": one(&f), "render": one(&r), "film_worn_copy": one(&z),
        "outline": {"about": "ends of the cloud as shares of the picture from its left and top, null where they cannot be told", "film": outline_line(&of), "render": outline_line(&or)}});
    let marked = (1..=6)
        .map(|i| (i * n / 6).min(n - 1))
        .map(|k| Pair {
            seconds: s_of(k, fps),
            film: f.marked(&real, k),
            render: r.marked(&big, k),
            label: format!("{:.2}S", s_of(k, fps)),
            boxes: vec![],
        })
        .collect();
    Ok(Answer { value, curves, pairs, marked, w, h })
}

/// A place in the picture in words, from shares of its width and height.
pub fn spot(x: f32, y: f32) -> String {
    let (c, r) = (
        ["left", "center", "right"][(x * 3.0).clamp(0.0, 2.0) as usize],
        ["top", "middle", "bottom"][(y * 3.0).clamp(0.0, 2.0) as usize],
    );
    match (r, c) {
        ("middle", "center") => "middle".into(),
        ("middle", c) => c.into(),
        (r, "center") => r.into(),
        (r, c) => format!("{r} {c}"),
    }
}
fn thirds(p: usize) -> [f32; 4] {
    [(p % 3) as f32 / 3.0, (p / 3) as f32 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
}

/// The part of the picture a cell of `STREAMS` covers.
pub fn cell(c: usize) -> [f32; 4] {
    let (x, y) = (1.0 / STREAMS[0] as f32, 1.0 / STREAMS[1] as f32);
    [(c % STREAMS[0]) as f32 * x, (c / STREAMS[0]) as f32 * y, x, y]
}
/// A box in the picture in words.
pub fn spot_of(b: [f32; 4]) -> String {
    format!(
        "{:.0}-{:.0}% from the left, {:.0}-{:.0}% from the top",
        b[0] * 100.0,
        (b[0] + b[2]) * 100.0,
        b[1] * 100.0,
        (b[1] + b[3]) * 100.0
    )
}
fn flow(s: &Stream, px: (f32, f32)) -> (f32, f32) {
    (s.right * px.0, s.down * px.1)
}
fn heads(v: (f32, f32)) -> String {
    let speed = v.0.hypot(v.1);
    if speed < 3.0 {
        return "nowhere on the whole".into();
    }
    // Clock-like words for eight directions.
    let way = ["right", "down and right", "down", "down and left", "left", "up and left", "up", "up and right"]
        [((v.1.atan2(v.0) / std::f32::consts::FRAC_PI_4).round() as i32).rem_euclid(8) as usize];
    format!("{way} at {speed:.0} px/s")
}
/// One cell in one stretch of time where the film streams. `size` and `hum` as in a `Finding`, in pixels a second.
struct Heading {
    window: usize,
    cell: usize,
    film: Stream,
    render: Option<Stream>,
    apart: f32,
    least: f32,
    hum: f32,
}
impl Heading {
    fn differs(&self) -> bool {
        self.apart > self.least && self.apart > 2.0 * self.hum
    }
}
fn headings(f: &Study, r: &Study, z: &Study, px: (f32, f32)) -> Vec<Heading> {
    f.windows
        .iter()
        .zip(&r.windows)
        .enumerate()
        .flat_map(|(window, (a, b))| {
            a.cells.iter().zip(&b.cells).enumerate().filter_map(move |(cell, (film, render))| {
                let film = (*film)?;
                let v = flow(&film, px);
                let far = |s: &Stream| {
                    let w = flow(s, px);
                    (v.0 - w.0).hypot(v.1 - w.1)
                };
                let fast = v.0.hypot(v.1);
                // A viewer notices a quarter more or less speed, or a turn of about 20 degrees, once things move at a
                // fair pace. In half a second there are few patches to go by, so what strays from the common way counts
                // as doubt too.
                let hum = z
                    .windows
                    .get(window)
                    .and_then(|w| w.cells[cell])
                    .map_or(0.5 * fast, |s| far(&s))
                    .max(0.25 * film.spread * px.0);
                Some(Heading {
                    window,
                    cell,
                    film,
                    render: *render,
                    apart: render.as_ref().map_or(0.0, far),
                    least: (0.3 * fast).max(0.012 * px.0),
                    hum,
                })
            })
        })
        .collect()
}
/// Both clips' streams, one stretch of time after the other, in the render's pixels.
fn streaming(f: &Study, r: &Study, z: &Study, px: (f32, f32)) -> Value {
    let all = headings(f, r, z, px);
    let two = |s: &Stream| {
        let v = flow(s, px);
        [v.0.round() as i64, -v.1.round() as i64]
    };
    let when = |w: usize| [round(s_of(f.windows[w].from, f.fps), 2), round(s_of(f.windows[w].to, f.fps), 2)];
    let row = |h: &Heading| {
        let turn = h.render.map(|r| {
            let (a, b) = (flow(&h.film, px), flow(&r, px));
            (a.0 * b.1 - a.1 * b.0).atan2(a.0 * b.0 + a.1 * b.1).abs().to_degrees().round() as i64
        });
        json!({"s": when(h.window), "place": spot_of(cell(h.cell)), "film": two(&h.film), "render": h.render.as_ref().map(two), "degrees_apart": turn, "strays": (h.film.spread * px.0).round() as i64})
    };
    let mut worst: Vec<&Heading> = all.iter().filter(|h| h.differs()).collect();
    worst.sort_by(|a, b| (b.apart / b.least).total_cmp(&(a.apart / a.least)));
    let by_window: Vec<Value> = (0..f.windows.len().min(r.windows.len())).filter_map(|w| {
        let mine: Vec<&Heading> = all.iter().filter(|h| h.window == w).collect();
        let both: Vec<&&Heading> = mine.iter().filter(|h| h.render.is_some()).collect();
        let only = r.windows[w].cells.iter().zip(&f.windows[w].cells).filter(|(r, f)| r.is_some() && f.is_none()).count();
        (!mine.is_empty() || only > 0).then(|| json!({"s": when(w), "both": both.len(), "differ": both.iter().filter(|h| h.differs()).count(), "film_only": mine.len() - both.len(), "render_only": only}))
    }).collect();
    json!({
        "about": "[right, up] in the render's px/s. `both`: places of 5 by 5 that stream in both clips at that time, `differ`: how many of those clearly go another way or at another speed; `film_only`, `render_only`: the other clip stands still there, or has nothing that could be followed",
        "by_window": by_window, "worst": worst.iter().map(|h| row(h)).collect::<Vec<_>>(), "every_place": all.iter().map(row).collect::<Vec<_>>(),
    })
}

/// The frame where two curves are furthest apart for a while, with both values there.
fn apart(a: &[f32], b: &[f32]) -> Option<(usize, f32, f32)> {
    let n = a.len().min(b.len());
    let flat = |v: &[f32], k: usize| {
        let p: Vec<f32> = v[k.saturating_sub(2)..(k + 3).min(n)].iter().copied().filter(|x| x.is_finite()).collect();
        (p.len() >= 3).then(|| middle(p, 0.5))
    };
    (0..n)
        .filter_map(|k| Some((k, flat(a, k)?, flat(b, k)?)))
        .max_by(|x, y| (x.1 - x.2).abs().total_cmp(&(y.1 - y.2).abs()))
}
/// How far apart two curves get that should be the same: as a rule, and at their worst.
fn hum(a: &[f32], b: &[f32]) -> f32 {
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).filter(|x| x.is_finite()).collect();
    if d.is_empty() { 0.0 } else { middle(d, 0.9).max(apart(a, b).map_or(0.0, |x| (x.1 - x.2).abs() * 0.75)) }
}
fn vivid(c: [f32; 3]) -> f32 {
    let (a, b) = (c.iter().copied().fold(0.0, f32::max), c.iter().copied().fold(255.0, f32::min));
    if a < 1.0 { 0.0 } else { (a - b) / a * 100.0 }
}

fn known(e: &outline::End) -> Value {
    if e.known() { json!((e.at * 100.0).round()) } else { Value::Null }
}
fn outline_line(o: &Outline) -> Value {
    Value::Object(
        ENDS.iter()
            .enumerate()
            .map(|(e, name)| {
                (
                    name.to_string(),
                    o.ends
                        .iter()
                        .step_by(2)
                        .map(|x| if x[e].known() { json!(round(x[e].at as f64, 3)) } else { Value::Null })
                        .collect(),
                )
            })
            .collect(),
    )
}
/// The ends of the cloud at even times, film against render, and in plain words what could not be told.
fn outline_table(f: &Outline, r: &Outline, fps: f64) -> Value {
    let n = f.ends.len().min(r.ends.len());
    let at: Vec<Value> = (1..=8)
        .map(|i| (i * n / 8).min(n - 1))
        .map(|k| {
            let mut v = json!({"s": round(s_of(k, fps), 2)});
            for (e, name) in ENDS.iter().enumerate() {
                v[*name] = json!([known(&f.ends[k][e]), known(&r.ends[k][e])]);
            }
            v
        })
        .collect();
    let mut doubts = vec![];
    for (who, o) in [("film", f), ("render", r)] {
        let all: Vec<_> = (0..4).map(|e| o.doubts(e)).collect();
        if all.iter().all(|d| matches!(d, Some((Doubt::NoCloud, _)))) {
            doubts.push(format!("{who}: {}", Doubt::NoCloud.say()));
            continue;
        }
        for (e, d) in all.iter().enumerate() {
            if let Some((d, share)) = d
                && *share > 0.1
            {
                doubts.push(format!("{who}, {} end, {:.0}% of the time: {}", ENDS[e], share * 100.0, d.say()));
            }
        }
    }
    json!({"about": "ends of the cloud in percent of the picture from its left and top, [film, render]; null = cannot be told; 0 or 100 = it leaves the picture", "at": at, "cannot_tell": doubts})
}
/// The worst moment of each end, held for a sixth of a second, where it is known in both.
pub fn outlines(f: &Outline, r: &Outline, z: &Outline, fps: f64) -> Vec<Finding> {
    let n = f.ends.len().min(r.ends.len());
    let hold = ((fps / 6.0) as usize).max(2);
    ENDS.iter().enumerate().filter_map(|(e, name)| {
        let gap = |a: &Outline, b: &Outline, k: usize| (a.ends[k][e].known() && b.ends[k][e].known()).then(|| (b.ends[k][e].at - a.ends[k][e].at) * 100.0);
        // The gap that is there through the whole stretch, not the peak of a jump.
        let (k, _) = (0..n.saturating_sub(hold)).filter_map(|k| { let g: Option<Vec<f32>> = (k..k + hold).map(|j| gap(f, r, j)).collect(); let g = g?; let same = g.iter().all(|x| x.signum() == g[0].signum()); Some((k, if same { g.iter().map(|x| x.abs()).fold(f32::MAX, f32::min) } else { 0.0 })) }).max_by(|a, b| a.1.total_cmp(&b.1))?;
        let (a, b) = (f.ends[k][e], r.ends[k][e]);
        let hum = middle((0..n.min(z.ends.len())).filter_map(|k| gap(f, z, k)).map(f32::abs).collect(), 0.8);
        let noise = if hum.is_finite() { hum } else { 0.0 }.max((a.slack.max(b.slack)) * 50.0);
        let (x, y, from) = (a.at * 100.0, b.at * 100.0, if e < 2 { "left" } else { "top" });
        let (lo, d) = (x.min(y) / 100.0, (x - y).abs() / 100.0);
        Some(Finding { what: "outline", say: format!("At {:.2} s the {name}{} of the cloud is {x:.0}% from the {from} in the film and {y:.0}% in the render.", s_of(k, fps), if e < 2 { " end" } else { "" }), at_s: round(s_of(k, fps), 2), place: format!("{name} of the cloud"),
            film: round(x as f64, 2), render: round(y as f64, 2), unit: if e < 2 { "% from the left" } else { "% from the top" }, noise: round(noise as f64, 2), size: round((d * 100.0 / 4.0) as f64, 1), area: Some(if e < 2 { [lo, 0.3, d, 0.7] } else { [0.0, lo, 1.0, d] }) })
    }).collect()
}

/// All comparisons, noticeable or not. `z` is the worn copy of the film, `px` the render's own size.
pub fn findings(f: &Study, r: &Study, z: &Study, px: (f32, f32)) -> Vec<Finding> {
    let fps = f.fps;
    let s = |k: usize| k as f64 / fps;
    let mut out: Vec<Finding> = vec![];
    let mut add = |what: &'static str,
                   k: usize,
                   place: String,
                   film: f32,
                   render: f32,
                   unit: &'static str,
                   noise: f32,
                   least: f32,
                   area: Option<[f32; 4]>,
                   say: String| {
        if !film.is_finite() || !render.is_finite() {
            return;
        }
        out.push(Finding {
            what,
            say,
            at_s: round(s(k), 2),
            place,
            film: round(film as f64, 2),
            render: round(render as f64, 2),
            unit,
            noise: round(noise as f64, 2),
            size: round(((film - render).abs() / least) as f64, 1),
            area,
        });
    };

    // ---- Order and time.
    let out_at = |s: &Study| s.area.iter().position(|a| *a > 0.012);
    // Material that creeps up has no sharp beginning: how long it takes from half to twice the amount says how unsure
    // the time is.
    let vague = |st: &Study| {
        let t = |a: f32| st.area.iter().position(|x| *x > a).unwrap_or(st.n);
        (t(0.024) - t(0.006)) as f32 / 2.0 / fps as f32
    };
    let unsure = |given: f32| given.max(vague(f)).max(vague(r)).max(1.0 / fps as f32);
    let area_at = |s: &Study, k: usize| {
        let v = &s.area[k.saturating_sub(1)..(k + 2).min(s.n)];
        v.iter().sum::<f32>() / v.len() as f32 * 100.0
    };
    match (f.moves, r.moves) {
        (Some(a), Some(b)) => {
            let hum = z.moves.map_or(0.0, |c| (s(a) - s(c)).abs().max(1.0 / fps) as f32);
            add(
                "start of motion",
                a.min(b),
                "what moves".into(),
                s(a) as f32,
                s(b) as f32,
                "s",
                hum,
                0.15,
                f.body_box.map(wide),
                format!("The subject starts to move at {:.2} s in the film and {:.2} s in the render.", s(a), s(b)),
            );
            // Which comes first, motion or material, and by how long.
            let lead = |s_: &Study| Some(s(s_.moves?) as f32 - s(out_at(s_)?) as f32);
            if let (Some(p), Some(q)) = (lead(f), lead(r)) {
                let tell = |v: f32| {
                    if v.abs() < 0.06 {
                        "at the same time as".to_string()
                    } else {
                        format!("{:.2} s {}", v.abs(), if v > 0.0 { "before" } else { "after" })
                    }
                };
                add(
                    "order",
                    b.min(out_at(r).unwrap()),
                    "whole picture".into(),
                    p,
                    q,
                    "s before the motion",
                    unsure(lead(z).map_or(0.0, |c| (p - c).abs())),
                    0.15,
                    None,
                    format!(
                        "New material (smoke, dust, water) comes up {} the subject starts to move in the film and {} in the render. By then it covers {:.1}% and {:.1}% of the picture.",
                        tell(p),
                        tell(q),
                        area_at(f, a),
                        area_at(r, b)
                    ),
                );
            }
        }
        (Some(a), None) => add(
            "start of motion",
            a,
            "what moves".into(),
            1.0,
            0.0,
            "moves",
            0.0,
            0.1,
            f.body_box.map(wide),
            format!(
                "In the film the subject starts to move at {:.2} s; nothing that could be followed moves in the render.",
                s(a)
            ),
        ),
        (None, Some(b)) => add(
            "start of motion",
            b,
            "what moves".into(),
            0.0,
            1.0,
            "moves",
            0.0,
            0.1,
            r.body_box.map(wide),
            format!(
                "In the render something starts to move at {:.2} s; nothing that could be followed moves in the film.",
                s(b)
            ),
        ),
        _ => {}
    }
    match (out_at(f), out_at(r)) {
        (Some(a), Some(b)) => {
            let hum = unsure(out_at(z).map_or(0.0, |c| (s(a) - s(c)).abs() as f32));
            add(
                "start of material",
                a.min(b),
                "whole picture".into(),
                s(a) as f32,
                s(b) as f32,
                "s",
                hum,
                0.15,
                None,
                format!(
                    "New material first covers 1% of the picture at {:.2} s in the film and {:.2} s in the render.",
                    s(a),
                    s(b)
                ),
            )
        }
        (Some(a), None) => add(
            "start of material",
            a,
            "whole picture".into(),
            1.0,
            0.0,
            "appears",
            0.0,
            0.1,
            None,
            format!("New material comes up at {:.2} s in the film and never in the render.", s(a)),
        ),
        (None, Some(b)) => add(
            "start of material",
            b,
            "whole picture".into(),
            0.0,
            1.0,
            "appears",
            0.0,
            0.1,
            None,
            format!("New material comes up at {:.2} s in the render and never in the film.", s(b)),
        ),
        _ => {}
    }
    // Where parts of the picture first change.
    for p in 0..9 {
        let t = |st: &Study| {
            let v: Vec<f32> = (0..400)
                .filter(|c| c / 20 * 3 / 20 * 3 + c % 20 * 3 / 20 == p)
                .filter_map(|c| st.first[c].map(|k| s(k) as f32))
                .collect();
            (v.len() >= 6).then(|| middle(v, 0.25))
        };
        if let (Some(a), Some(b)) = (t(f), t(r)) {
            let b9 = thirds(p);
            let place = spot(b9[0] + 0.1, b9[1] + 0.1);
            add(
                "time of first change",
                (a.min(b) as f64 * fps) as usize,
                place.clone(),
                a,
                b,
                "s",
                t(z).map_or(0.0, |c| (a - c).abs().max(1.0 / fps as f32)),
                0.25,
                Some(b9),
                format!(
                    "The {place} of the picture starts to change at {a:.2} s in the film and {b:.2} s in the render."
                ),
            );
        }
    }
    // Bursts with no counterpart.
    let alone = |a: &Study, b: &Study| -> Vec<Burst> {
        a.bursts
            .iter()
            .filter(|p| {
                p.size >= 0.0075
                    && !b
                        .bursts
                        .iter()
                        .any(|q| (p.x - q.x).hypot(p.y - q.y) < 0.15 && (s(p.frame) - s(q.frame)).abs() < 0.4)
            })
            .cloned()
            .collect()
    };
    for (a, b, own, other) in [(f, r, "film", "render"), (r, f, "render", "film")] {
        let v = alone(a, b);
        let Some(top) = v.iter().max_by(|p, q| p.size.total_cmp(&q.size)) else { continue };
        let total = a.bursts.iter().filter(|p| p.size >= 0.0075).count();
        let noise = if own == "film" { alone(f, z).len() } else { alone(z, f).len() } as f32;
        let (x, y) = (v.len() as f32, 0.0);
        let list = v
            .iter()
            .take(4)
            .map(|p| format!("{} at {:.2} s", spot(p.x, p.y), s(p.frame)))
            .collect::<Vec<_>>()
            .join(", ");
        let e = top.size.sqrt().max(0.08);
        add(
            "places where material comes up",
            top.frame,
            spot(top.x, top.y),
            if own == "film" { x } else { y },
            if own == "film" { y } else { x },
            "places",
            noise.max(0.5),
            1.0,
            Some([top.x - e / 2.0, top.y - e / 2.0, e, e]),
            format!(
                "{} of {total} places where material comes up in the {own} have none in the {other} nearby within 0.4 s: {list}.",
                v.len()
            ),
        );
    }

    // ---- Motion.
    let pick = |s: &Study, i: usize| -> Vec<f32> {
        s.body.iter().map(|b| b.map_or(f32::NAN, |b| [b.0, b.1, b.2][i])).collect()
    };
    if let Some((k, a, b)) = apart(&pick(f, 0), &pick(r, 0)) {
        add(
            "turn",
            k,
            "what moves".into(),
            a,
            b,
            "degrees",
            hum(&pick(f, 0), &pick(z, 0)),
            2.5,
            f.body_box.map(wide),
            format!("At {:.2} s the subject has turned {} in the film and {} in the render.", s(k), tilt(a), tilt(b)),
        );
    }
    for g in &f.regions {
        let of = |s: &Study| s.regions.iter().find(|x| x.name == g.name).unwrap().at.clone();
        let (a, b, c) = (of(f), r.moved(g.frame), z.moved(g.frame));
        // Smoothed over a moment, the time they are furthest apart.
        let one = |v: &[Option<(f32, f32)>], i: usize| {
            v.iter().map(|p| p.map_or(f32::NAN, |p| if i == 0 { p.0 * px.0 } else { p.1 * px.1 })).collect::<Vec<f32>>()
        };
        let (ax, ay, bx, by) = (one(&a, 0), one(&a, 1), one(&b, 0), one(&b, 1));
        let at = |v: &[f32], k: usize| {
            let p: Vec<f32> =
                v[k.saturating_sub(2)..(k + 3).min(v.len())].iter().copied().filter(|x| x.is_finite()).collect();
            if p.len() < 3 { f32::NAN } else { middle(p, 0.5) }
        };
        let Some((k, d)) = (0..a.len().min(b.len()))
            .map(|k| (k, (at(&ax, k) - at(&bx, k)).hypot(at(&ay, k) - at(&by, k))))
            .filter(|x| x.1.is_finite())
            .max_by(|x, y| x.1.total_cmp(&y.1))
        else {
            continue;
        };
        let way = |x: f32, y: f32| {
            let mut v = vec![];
            if y.abs() >= 1.0 {
                v.push(format!("{:.0} px {}", y.abs(), if y > 0.0 { "down" } else { "up" }));
            }
            if x.abs() >= 1.0 {
                v.push(format!("{:.0} px {}", x.abs(), if x > 0.0 { "right" } else { "left" }));
            }
            if v.is_empty() { "nowhere".into() } else { v.join(" and ") }
        };
        let (p, q) = ((at(&ax, k), at(&ay, k)), (at(&bx, k), at(&by, k)));
        let hum = hum(&ax, &one(&c, 0)).hypot(hum(&ay, &one(&c, 1)));
        let main = (p.0 - q.0).abs() < (p.1 - q.1).abs();
        let (u, v) = if main { (p.1, q.1) } else { (p.0, q.0) };
        add(
            "motion",
            k,
            g.name.clone(),
            u,
            v,
            if main { "px down" } else { "px right" },
            hum,
            (0.015 * px.1 * (u - v).abs() / d.max(1e-3)).max(1e-3),
            Some(g.frame),
            format!(
                "By {:.2} s the {} has moved {} in the film and {} in the render.",
                s(k),
                g.name,
                way(p.0, p.1),
                way(q.0, q.1)
            ),
        );
    }

    // ---- Which way the picture streams, cell by cell. Stills cannot show this.
    // For each cell the stretch of time in which the two differ most: over the whole clip a passing event averages to
    // nothing.
    let heads_apart = headings(f, r, z, px);
    for c in 0..STREAMS[0] * STREAMS[1] {
        let worst = |sure: bool| {
            heads_apart
                .iter()
                .filter(|h| h.cell == c && h.render.is_some() && (!sure || h.differs()))
                .max_by(|a, b| (a.apart / a.least).total_cmp(&(b.apart / b.least)))
        };
        let Some(h) = worst(true).or_else(|| worst(false)) else { continue };
        let (w, place, b) = (&f.windows[h.window], spot_of(cell(c)), h.render.unwrap());
        add(
            "streaming",
            (w.from + w.to) / 2,
            place.clone(),
            0.0,
            h.apart,
            "px/s apart",
            h.hum,
            h.least,
            Some(cell(c)),
            format!(
                "From {:.1} to {:.1} s, at {place}, the picture streams {} in the film and {} in the render.",
                s(w.from),
                s(w.to),
                heads(flow(&h.film, px)),
                heads(flow(&b, px))
            ),
        );
    }

    // ---- Size and outline of the new material.
    let cent = |v: &[f32]| v.iter().map(|x| x * 100.0).collect::<Vec<_>>();
    if let Some((k, a, b)) = apart(&cent(&f.area), &cent(&r.area)) {
        add(
            "amount of material",
            k,
            "whole picture".into(),
            a,
            b,
            "% of picture",
            hum(&cent(&f.area), &cent(&z.area)),
            3.0,
            None,
            format!(
                "At {:.2} s new material covers {a:.0}% of the picture in the film and {b:.0}% in the render.",
                s(k)
            ),
        );
    }
    for (name, a, b, c) in [
        ("left end", &f.left, &r.left, &z.left),
        ("right end", &f.right, &r.right, &z.right),
        ("top", &f.top, &r.top, &z.top),
    ] {
        if let Some((k, x, y)) = apart(&cent(a), &cent(b)) {
            let box_ = match name {
                "left end" => [x.min(y) / 100.0, 0.3, (x - y).abs() / 100.0, 0.7],
                "right end" => [x.min(y) / 100.0, 0.3, (x - y).abs() / 100.0, 0.7],
                _ => [0.0, x.min(y) / 100.0, 1.0, (x - y).abs() / 100.0],
            };
            add(
                "outline",
                k,
                format!("{name} of the material"),
                x,
                y,
                if name == "top" { "% from the top" } else { "% from the left" },
                hum(&cent(a), &cent(c)),
                4.0,
                Some(box_),
                format!(
                    "At {:.2} s the {name} of the material is {x:.0}% from the {} in the film and {y:.0}% in the render.",
                    s(k),
                    if name == "top" { "top" } else { "left" }
                ),
            );
        }
    }

    // ---- Its look, over the frames where all three have enough of it.
    let same = |a: &Study, b: &Study| -> Vec<(Skin, Skin)> {
        a.skin
            .iter()
            .filter_map(|p| b.skin.iter().find(|q| q.frame == p.frame).map(|q| (p.clone(), q.clone())))
            .collect()
    };
    let (pr, pz) = (same(f, r), same(f, z));
    if pr.len() >= 3 {
        type Of = Box<dyn Fn(&Skin) -> f32>;
        let list: Vec<(&'static str, &'static str, &'static str, bool, f32, Of)> = vec![
            ("material brightness", "brightness (0-255) of the material", "0-255", false, 8.0, Box::new(|k| k.mid)),
            (
                "material shadows",
                "brightness of its dark creases, as a share of its middle brightness,",
                "%",
                false,
                5.0,
                Box::new(|k| k.dark / k.mid.max(1.0) * 100.0),
            ),
            (
                "material color strength",
                "color strength (0 = gray) of the material",
                "%",
                false,
                4.0,
                Box::new(|k| vivid(k.rgb)),
            ),
            (
                "material warmth",
                "red over blue in the material",
                "ratio",
                true,
                1.06,
                Box::new(|k| k.rgb[0] / k.rgb[2].max(1.0)),
            ),
            (
                "detail",
                "contrast of the finest detail in the material (1-2 pixels of 640)",
                "% of brightness",
                true,
                1.3,
                Box::new(|k| k.detail[0]),
            ),
            (
                "detail",
                "contrast of small detail in the material (3-6 pixels of 640)",
                "% of brightness",
                true,
                1.25,
                Box::new(|k| k.detail[1]),
            ),
            (
                "detail",
                "contrast of medium lumps in the material (7-14 pixels of 640)",
                "% of brightness",
                true,
                1.25,
                Box::new(|k| k.detail[2]),
            ),
            (
                "detail",
                "contrast of large lumps in the material (15-30 pixels of 640)",
                "% of brightness",
                true,
                1.25,
                Box::new(|k| k.detail[3]),
            ),
            ("edge softness", "width of the material's edge", "% of width", true, 1.3, Box::new(|k| k.edge * 100.0)),
        ];
        debug_assert_eq!(SIZES.len(), 4);
        for (what, name, unit, ratio, least, of) in &list {
            // Halves of the clip apart, so a look that is right early and wrong late is not averaged away.
            let split = pr[pr.len() / 2].0.frame;
            let mut worst: Option<(f32, usize, f32, f32, f32, &str)> = None;
            for (half, late) in [("early on", false), ("later on", true)] {
                let mean = |v: &[(Skin, Skin)], second: bool| {
                    let x: Vec<f32> = v
                        .iter()
                        .filter(|p| (p.0.frame >= split) == late)
                        .map(|p| of(if second { &p.1 } else { &p.0 }))
                        .filter(|x| x.is_finite())
                        .collect();
                    if x.len() < 2 { f32::NAN } else { x.iter().sum::<f32>() / x.len() as f32 }
                };
                let (a, b, a2, c) = (mean(&pr, false), mean(&pr, true), mean(&pz, false), mean(&pz, true));
                if !a.is_finite() || !b.is_finite() {
                    continue;
                }
                let gap = |a: f32, b: f32| {
                    if *ratio { (a.max(1e-3) / b.max(1e-3)).ln().abs() / least.ln() } else { (a - b).abs() / least }
                };
                let g = gap(a, b);
                if worst.is_none_or(|w| g > w.0) {
                    let k = pr
                        .iter()
                        .filter(|p| (p.0.frame >= split) == late)
                        .max_by(|p, q| gap(of(&p.0), of(&p.1)).total_cmp(&gap(of(&q.0), of(&q.1))))
                        .unwrap()
                        .0
                        .frame;
                    worst = Some((g, k, a, b, if c.is_finite() { (a2 - c).abs() } else { 0.0 }, half));
                }
            }
            let Some((g, k, a, b, hum, half)) = worst else { continue };
            let d = if *ratio { 2 } else { 0 };
            // `least` scaled so that `size` comes out as the gap above.
            add(
                what,
                k,
                "the material".into(),
                a,
                b,
                unit,
                hum,
                (a - b).abs().max(1e-6) / g.max(1e-6),
                None,
                format!(
                    "The {name} is {a:.d$} in the film and {b:.d$} in the render, {half} (worst at {:.2} s).",
                    s(k)
                ),
            );
        }
    }

    // ---- The rest of the picture, before anything happens.
    let first = |s: &Study, p: usize| s.parts[0][p];
    if let Some((p, gap)) = (0..9).map(|p| (p, dist(first(f, p), first(r, p)))).max_by(|a, b| a.1.total_cmp(&b.1)) {
        let b9 = thirds(p);
        let place = spot(b9[0] + 0.1, b9[1] + 0.1);
        let (a, b) = (first(f, p), first(r, p));
        let show = |c: [f32; 3]| format!("({:.0}, {:.0}, {:.0})", c[0], c[1], c[2]);
        add(
            "scenery color",
            0,
            place.clone(),
            0.0,
            gap,
            "color distance (0-442)",
            dist(a, first(z, p)),
            14.0,
            Some(b9),
            format!(
                "Before anything happens the {place} of the picture averages {} in the film and {} in the render.",
                show(a),
                show(b)
            ),
        );
    }
    let bright = |s: &Study| -> Vec<f32> {
        s.parts
            .iter()
            .map(|p| p.iter().map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).sum::<f32>() / 9.0)
            .collect()
    };
    if let Some((k, a, b)) = apart(&bright(f), &bright(r)) {
        add(
            "picture brightness",
            k * LOOKS,
            "whole picture".into(),
            a,
            b,
            "0-255",
            hum(&bright(f), &bright(z)),
            10.0,
            None,
            format!(
                "At {:.2} s the whole picture averages {a:.0} of 255 in the film and {b:.0} in the render.",
                s(k * LOOKS)
            ),
        );
    }
    add(
        "flicker",
        0,
        "whole picture".into(),
        f.flicker,
        r.flicker,
        "0-255",
        (f.flicker - z.flicker).abs(),
        0.8,
        None,
        format!(
            "Brightness of large patches jumps by {:.2} from frame to frame in the film and {:.2} in the render.",
            f.flicker, r.flicker
        ),
    );
    // Where the two differ most. Motion hides grain, so no place counts less than the middle one of its clip.
    let level = |s: &Study, c: usize| s.shimmer[c].max(middle(s.shimmer.clone(), 0.5));
    let apart = |c: usize| (level(f, c) - level(r, c)).abs();
    let c = (0..f.shimmer.len()).max_by(|a, b| apart(*a).total_cmp(&apart(*b))).unwrap_or(0);
    let (a, b) = (level(f, c), level(r, c));
    add(
        "shimmer",
        0,
        spot_of(cell(c)),
        a,
        b,
        "0-255",
        (a - level(z, c)).abs(),
        0.4,
        Some(cell(c)),
        format!(
            "At {} single places jump back and forth by {a:.2} from frame to frame in the film and {b:.2} in the render.",
            spot_of(cell(c))
        ),
    );
    out
}
fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt()
}
fn tilt(d: f32) -> String {
    if d.abs() < 0.5 {
        "not at all".into()
    } else {
        format!("{:.0} degrees {}", d.abs(), if d > 0.0 { "clockwise" } else { "counterclockwise" })
    }
}
fn wide(b: [f32; 4]) -> [f32; 4] {
    [b[0], b[1], b[2] - b[0], b[3] - b[1]]
}
