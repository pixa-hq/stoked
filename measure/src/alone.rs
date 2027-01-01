//! Footage by itself, for someone who has not seen it: shots, camera, what moves, what comes up, when and where.
use super::{
    Sim,
    camera::{self, GRID},
    clip::{Clip, Source},
    middle,
    report::spot,
    study::Study,
};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::PathBuf;
use stoked_core::Diagnostic;

/// What to look at.
pub struct Ask {
    pub footage: PathBuf,
    pub start: Option<f64>,
    pub seconds: Option<f64>,
    /// x, y, w, h in footage pixels.
    pub crop: Option<[usize; 4]>,
    pub still: Option<[f32; 4]>,
    pub regions: Vec<(String, [f32; 4])>,
    pub fps: f64,
}
/// One picture of the footage, plain and with what was found drawn in.
pub struct Moment {
    pub seconds: f64,
    pub plain: Vec<u8>,
    pub marked: Vec<u8>,
    pub label: String,
}
/// What was found: for reading, as curves, and as pictures of `w` by `h` pixels.
pub struct Answer {
    pub value: Value,
    pub curves: Value,
    pub moments: Vec<Moment>,
    pub w: usize,
    pub h: usize,
}

const LONGEST: f64 = 20.0;
fn round(x: f64, k: i32) -> f64 {
    let p = 10f64.powi(k);
    (x * p).round() / p
}

/// Frames where another shot begins: the whole picture changes at once, far more than just before and after.
pub fn cuts(clip: &Clip) -> Vec<usize> {
    let n = clip.frames.len();
    // Brightness spread and place both change at a cut; a flash changes the first but leaves edges where they were.
    let small: Vec<Vec<f32>> = (0..n).into_par_iter().map(|k| camera::cells(&clip.gray(k).v, clip.w, clip.h)).collect();
    let level = |v: &[f32]| {
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>()).sqrt().max(1.0);
        v.iter().map(|x| (x - m) / s).collect::<Vec<_>>()
    };
    let flat: Vec<Vec<f32>> = small.iter().map(|v| level(v)).collect();
    let unlike: Vec<f32> =
        (1..n).map(|k| 1.0 - flat[k].iter().zip(&flat[k - 1]).map(|(a, b)| a * b).sum::<f32>()).collect();
    (0..unlike.len())
        .filter(|&i| {
            let near: Vec<f32> =
                (i.saturating_sub(6)..(i + 7).min(unlike.len())).filter(|j| *j != i).map(|j| unlike[j]).collect();
            // A flash goes back to what was there; a cut does not.
            let back =
                i >= 1 && (i + 4 < n) && flat[i - 1].iter().zip(&flat[i + 4]).map(|(a, b)| a * b).sum::<f32>() > 0.8;
            unlike[i] > 0.25 && unlike[i] > 5.0 * middle(near, 0.8) && !back
        })
        .map(|i| i + 1)
        .collect()
}

/// Pan, zoom and shake of the picture in plain words and numbers. `w` and `h` are what `path` was measured on.
fn camera_says(path: &camera::Path, w: f32, h: f32, full: f32, fps: f64) -> Value {
    let n = path.at.len();
    let mid = |k: usize| {
        let (x, y) = path.at[k].at(w / 2.0, h / 2.0);
        ((x - w / 2.0) / w * full, (y - h / 2.0) / w * full)
    };
    let at: Vec<(f32, f32)> = (0..n).map(mid).collect();
    let end = at[n - 1];
    // Shake is what is left when a half-second average is taken away.
    let r = (fps * 0.25) as usize + 1;
    let shake: Vec<f32> = (r..n.saturating_sub(r))
        .map(|k| {
            let s = &at[k - r..=k + r];
            let m = s.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
            (at[k].0 - m.0 / s.len() as f32).hypot(at[k].1 - m.1 / s.len() as f32)
        })
        .collect();
    let shake = if shake.is_empty() { 0.0 } else { middle(shake, 0.9) };
    let far = at.iter().map(|p| p.0.hypot(p.1)).fold(0.0, f32::max);
    let zoom = path.at[n - 1].zoom();
    let kind = if far < 0.004 * full && (zoom - 1.0).abs() < 0.01 {
        "stands still"
    } else if shake > 0.0008 * full {
        "moves, by hand or shaken"
    } else {
        "moves smoothly"
    };
    json!({"says": format!("The camera {kind}. By the end the background has shifted {:.0} px {} and {:.0} px {} and is {:.2} times as large.", end.0.abs(), if end.0 >= 0.0 { "right" } else { "left" }, end.1.abs(), if end.1 >= 0.0 { "down" } else { "up" }, zoom),
        "background_shift_px": [end.0.round(), end.1.round()], "farthest_px": far.round(), "zoom": round(zoom as f64, 3), "turn_deg": round(path.at[n - 1].degrees() as f64, 2), "shake_px": round(shake as f64, 1), "background_agreeing": round(middle(path.agreed.clone(), 0.1) as f64, 2)})
}

/// Studies footage by itself.
pub fn run(ask: &Ask) -> Result<Answer, Diagnostic> {
    let clock = std::time::Instant::now();
    let film = Source::open(&ask.footage, ask.fps)?;
    let mut notes: Vec<String> = vec![];
    let crop = ask.crop.unwrap_or([0, 0, film.w, film.h]);
    if crop[2] == 0 || crop[3] == 0 || crop[0] + crop[2] > film.w || crop[1] + crop[3] > film.h {
        return Err(Diagnostic::error(
            "BAD_CROP",
            "--crop",
            format!("{crop:?} does not fit in the footage, which is {} x {}", film.w, film.h),
        ));
    }
    if let Some(s) = ask.start
        && !(0.0..film.seconds).contains(&s)
    {
        return Err(Diagnostic::error("BAD_START", "--start", format!("the footage lasts {:.2} s", film.seconds)));
    }
    let fps = film.fps.min(30.0);

    // Every shot in it, from a tiny copy.
    let whole = film.seconds.min(600.0);
    if film.seconds > whole {
        notes.push("shots were looked for in the first 10 minutes only".into());
    }
    let tiny = film.read(0.0, whole, fps, [0, 0, film.w, film.h], 96, 96, false)?;
    let mut edges: Vec<f64> = cuts(&tiny).into_iter().map(|k| k as f64 / fps).collect();
    edges.insert(0, 0.0);
    edges.push(tiny.frames.len() as f64 / fps);
    let shots: Vec<(f64, f64)> = edges.windows(2).map(|w| (w[0], w[1])).collect();
    let longest = shots.iter().copied().fold((0.0, 0.0), |a, b| if b.1 - b.0 > a.1 - a.0 { b } else { a });
    let shot = match ask.start {
        Some(s) => shots.iter().copied().find(|x| s < x.1).unwrap_or(longest),
        None => longest,
    };
    let start = ask.start.unwrap_or(shot.0);
    let mut seconds = shot.1 - start;
    if let Some(s) = ask.seconds {
        seconds = seconds.min(s);
    }
    if seconds > LONGEST {
        notes.push(format!(
            "only {LONGEST} s from {start:.2} s on were measured; use --start and --seconds for the rest"
        ));
        seconds = LONGEST;
    }
    if shots.len() > 1 && ask.start.is_none() {
        notes.push(format!("there are {} shots; the longest was measured. Name another with --start", shots.len()));
    }

    let long = 640.min(crop[2].max(crop[3])) as f64;
    let shape = crop[2] as f64 / crop[3] as f64;
    let even = |x: f64| ((x / 4.0).round() as usize * 4).max(32);
    let (w, h) = if shape >= 1.0 { (even(long), even(long / shape)) } else { (even(long * shape), even(long)) };
    let raw = film.read(start, seconds, fps, crop, w, h, false)?;
    let small = raw.half();
    let n = raw.frames.len();
    let followed = camera::follow(&small, ask.still);
    if ask.still.is_some() && followed.is_none() {
        return Err(Diagnostic::error("NO_BACKGROUND", "--still", "nothing with enough texture to follow there")
            .with(["name a part with edges, such as a building behind", "leave --still out"]));
    }
    if followed.is_none() {
        notes.push("no background with enough texture to follow; the camera was taken to stand still".into());
    }
    let path = followed.unwrap_or(camera::Path::still(n));
    let held = middle(path.agreed.clone(), 0.1);
    let full = crop[2] as f32;
    let camera = camera_says(&path, small.w as f32, small.h as f32, full, fps);
    if held < 0.35 && path.at.iter().any(|s| *s != Sim::NONE) {
        notes.push(format!("camera motion is uncertain: at worst only {:.0}% of the background agreed on it; name a part that stands still with --still x,y,w,h", held * 100.0));
    }
    let ((big, _), (small, seen)) =
        rayon::join(|| camera::redraw(&raw, |k| path.at[k].scaled(2.0)), || camera::redraw(&small, |k| path.at[k]));
    let s = Study::new(&big, &small, &seen, &ask.regions);

    let t = |k: usize| round(start + k as f64 / fps, 2);
    let (px, py) = (crop[2] as f32, crop[3] as f32);
    let boxed = |b: [f32; 4]| [(b[0] * px).round(), (b[1] * py).round(), (b[2] * px).round(), (b[3] * py).round()];

    // ---- What happens, in order.
    let mut events: Vec<(usize, String, Value)> = vec![];
    let slow = s.begins.zip(s.moves).filter(|(b, m)| (m.saturating_sub(b.0)) as f64 > 0.25 * fps).map(|x| x.0);
    if let Some((k, b)) = slow {
        events.push((k, format!("a first small part of the subject, at the {}, starts to move; the rest follows bit by bit, see `subject.starts`", spot(b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)), json!(boxed(b))));
    }
    if let (Some(k), Some(b), Some(_)) = (s.moves, s.body_box, slow) {
        events.push((
            k,
            "a quarter of the subject is on its way".into(),
            json!(boxed([b[0], b[1], b[2] - b[0], b[3] - b[1]])),
        ));
    } else if let (Some(k), Some(b)) = (s.moves, s.body_box) {
        events.push((
            k,
            format!("the subject, at the {}, starts to move", spot((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)),
            json!(boxed([b[0], b[1], b[2] - b[0], b[3] - b[1]])),
        ));
    }
    for b in s.bursts.iter().filter(|b| b.size >= 0.0075) {
        let e = b.size.sqrt();
        events.push((
            b.frame,
            format!("something new comes up at the {}, covering {:.1}% of the picture", spot(b.x, b.y), b.size * 100.0),
            json!(boxed([(b.x - e / 2.0).max(0.0), (b.y - e / 2.0).max(0.0), e, e])),
        ));
    }
    let most = s.area.iter().copied().fold(0.0, f32::max);
    if most > 0.02 {
        for (share, word) in [
            (0.1, "a tenth of its largest extent"),
            (0.5, "half its largest extent"),
            (0.98, "nearly its largest extent"),
        ] {
            if let Some(k) = s.area.iter().position(|a| *a >= share * most) {
                events.push((
                    k,
                    format!("the new material reaches {word}: {:.0}% of the picture", s.area[k] * 100.0),
                    Value::Null,
                ));
            }
        }
    }
    let lost = s
        .regions
        .iter()
        .filter(|_| ask.regions.is_empty())
        .filter_map(|r| r.at.iter().rposition(|p| p.is_some()))
        .max();
    if let Some(k) = lost.filter(|k| *k + 8 < n) {
        events.push((
            k,
            "the subject can no longer be followed: hidden, broken up or out of the picture".into(),
            Value::Null,
        ));
    }
    let light: Vec<f32> = s
        .parts
        .iter()
        .map(|p| p.iter().map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).sum::<f32>() / 9.0)
        .collect();
    let step = super::study::LOOKS;
    if let Some((i, by)) = (2..light.len())
        .map(|i| (i, light[i] - light[i - 2]))
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .filter(|x| x.1.abs() > 6.0)
    {
        events.push((
            (i - 1) * step,
            format!(
                "the whole picture turns {} fastest, by {:.0} of 255 in {:.2} s",
                if by > 0.0 { "brighter" } else { "darker" },
                by.abs(),
                (2 * step) as f64 / fps
            ),
            Value::Null,
        ));
    }
    events.sort_by_key(|e| e.0);

    // ---- Which parts change and which never do.
    let names = |pick: &dyn Fn(Option<usize>) -> bool| -> Vec<Value> {
        (0..9).filter_map(|p| {
            let c: Vec<Option<usize>> = (0..GRID * GRID).filter(|c| c / GRID * 3 / GRID * 3 + c % GRID * 3 / GRID == p).map(|c| s.first[c]).collect();
            let share = c.iter().filter(|x| pick(**x)).count() as f32 / c.len() as f32;
            (share > 0.4).then(|| {
                let when: Vec<f32> = c.iter().flatten().map(|k| *k as f32).collect();
                let place = spot((p % 3) as f32 / 3.0 + 0.1, (p / 3) as f32 / 3.0 + 0.1);
                if pick(None) { json!({"place": place, "share": round(share as f64, 2)}) } else { json!({"place": place, "share": round(share as f64, 2), "from_s": t(middle(when, 0.25) as usize)}) }
            })
        }).collect()
    };
    let still = names(&|x| x.is_none());
    let moving = names(&|x| x.is_some());

    // ---- Motion of the parts, at even times.
    let at: Vec<usize> = (0..=10).map(|i| i * (n - 1) / 10).collect();
    let motion: Vec<Value> = s.regions.iter().map(|r| {
        let speed = (3..n - 3).filter_map(|k| { let (a, b) = (r.at[k - 3]?, r.at[k + 3]?); Some((k, ((b.0 - a.0) * px).hypot((b.1 - a.1) * py) * fps as f32 / 6.0)) }).max_by(|a, b| a.1.total_cmp(&b.1));
        json!({"part": r.name, "box_px": boxed(r.frame), "right_down_px": at.iter().map(|k| r.at[*k].map(|p| [(p.0 * px).round(), (p.1 * py).round()])).collect::<Vec<_>>(), "fastest": speed.map(|(k, v)| json!({"px_per_s": v.round(), "at_s": t(k)}))})
    }).collect();
    let hex = |c: [f32; 3]| format!("#{:02x}{:02x}{:02x}", c[0] as u8, c[1] as u8, c[2] as u8);
    let looks: Vec<Value> = [0.1, 0.5, 0.9].iter().filter_map(|q| s.skin.get(((s.skin.len() as f64 - 1.0) * q).round().max(0.0) as usize)).map(|k| json!({"at_s": t(k.frame), "color": hex(k.rgb), "dark_mid_light": [k.dark.round(), k.mid.round(), k.light.round()], "contrast_percent_by_size": k.detail.map(|x| round(x as f64, 1)), "edge_percent_of_width": if k.edge.is_finite() { json!(round(k.edge as f64 * 100.0, 2)) } else { Value::Null }})).collect();

    // ---- Pictures at the events, and evenly in between.
    let mut picks: Vec<(usize, String)> = vec![(0, "START".into())];
    for (k, _, _) in &events {
        let k = (*k + 2).min(n - 1);
        if picks.len() < 7 && picks.iter().all(|p| p.0.abs_diff(k) as f64 > 0.3 * fps) {
            picks.push((k, "EVENT".into()));
        }
    }
    for i in 1..=8 {
        let k = (i * n / 8).min(n - 1);
        if picks.len() < 8 && picks.iter().all(|p| p.0.abs_diff(k) as f64 > 0.4 * fps) {
            picks.push((k, String::new()));
        }
    }
    picks.sort();
    let moments = picks
        .into_iter()
        .map(|(k, l)| Moment {
            seconds: t(k),
            plain: raw.frames[k].clone(),
            marked: s.marked(&big, k),
            label: format!("{:.2}S {l}", t(k)).trim_end().to_string(),
        })
        .collect();
    let body = s.body.iter().enumerate().rev().find_map(|(k, b)| b.map(|b| (k, b.0)));
    if s.moves.is_some_and(|m| (m as f64) < 0.3 * fps) {
        notes.push("something is already moving at the start, so what is new and what was there cannot be told apart well; begin earlier if you can".into());
    }
    if s.moves.is_none() {
        notes.push("nothing solid was seen to move on its own; `motion` may be empty".into());
    }

    let mut order: Vec<(usize, usize)> = s.starts.iter().enumerate().filter_map(|(c, k)| Some(((*k)?, c))).collect();
    order.sort();
    let order: Vec<Value> =
        order.into_iter().map(|(k, c)| json!([t(k), super::report::spot_of(super::report::cell(c))])).collect();

    let value = json!({
        "footage": {"size": [film.w, film.h], "fps": round(film.fps, 3), "seconds": round(film.seconds, 2), "shots_s": shots.iter().take(40).map(|s| [round(s.0, 2), round(s.1, 2)]).collect::<Vec<_>>()},
        "measured": {"from_s": round(start, 2), "to_s": t(n), "crop_px": crop, "times": "seconds of the footage; places in pixels of the crop, from its top left, in the first frame"},
        "camera": camera,
        "events": events.iter().map(|(k, what, b)| { let mut v = json!({"at_s": t(*k), "what": what}); if !b.is_null() { v["box_px"] = b.clone(); } v }).collect::<Vec<_>>(),
        "subject": s.body_box.map(|b| json!({"box_px": boxed([b[0], b[1], b[2] - b[0], b[3] - b[1]]), "turned_deg": body.map(|b| round(b.1 as f64, 1)), "turned_by_s": body.map(|b| t(b.0)),
            "starts": order})),
        "motion": {"at_s": at.iter().map(|k| t(*k)).collect::<Vec<_>>(), "parts": motion},
        // For each cell the stretch of time in which it streams fastest: over the whole clip a passing event averages to nothing.
        "streams": (0..s.streams.len()).filter_map(|c| s.windows.iter().filter_map(|w| Some((w, w.cells[c]?))).max_by(|a, b| { let v = |x: &super::study::Stream| (x.right * full).hypot(x.down * py); v(&a.1).total_cmp(&v(&b.1)) }).map(|(w, x)| json!({"place": super::report::spot_of(super::report::cell(c)), "fastest_from_s": t(w.from), "right_px_per_s": (x.right * full).round() as i64, "up_px_per_s": (-x.down * py).round() as i64, "strays": (x.spread * full).round() as i64}))).collect::<Vec<_>>(),
        "material": {"covers_percent": at.iter().map(|k| (s.area[*k] * 100.0).round()).collect::<Vec<_>>(), "looks": looks},
        "stays_still": still, "changes": moving,
        "colors_3x3_at_start": (0..3).map(|r| (0..3).map(|c| hex(s.parts[0][r * 3 + c])).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "careful": notes,
        "cannot_judge": ["what anything is: `subject` is the largest thing that moves as a group, `material` is whatever newly covers the picture and churns, be it smoke, fire, water or a crowd", "depth, real sizes and motion toward the camera; camera is picture motion only", "very small or faint things, and material that looks like what it covers"],
        "took_s": 0.0,
    });
    let mut value = value;
    value["took_s"] = json!(round(clock.elapsed().as_secs_f64(), 1));
    let line = |v: &mut dyn Iterator<Item = Option<f32>>| {
        v.map(|x| x.filter(|x| x.is_finite()).map_or(Value::Null, |x| json!(round(x as f64, 1)))).collect::<Vec<_>>()
    };
    let curves = json!({"from_s": start, "seconds_between_values": 1.0 / fps, "about": "motion in pixels of the crop; material as percent of the picture, ends from its left and top",
        "parts": s.regions.iter().map(|r| json!({"part": r.name, "right_px": line(&mut r.at.iter().map(|p| p.map(|p| p.0 * px))), "down_px": line(&mut r.at.iter().map(|p| p.map(|p| p.1 * py)))})).collect::<Vec<_>>(),
        "streams": {"about": "in stretches of half a second: from_s, then for each cell of 5 by 5, row by row from the top left, [right, up, strays] in pixels a second, or null", "stretches": s.windows.iter().map(|w| json!([t(w.from), w.cells.iter().map(|c| c.map(|x| [(x.right * px).round() as i64, (-x.down * py).round() as i64, (x.spread * px).round() as i64])).collect::<Vec<_>>()])).collect::<Vec<_>>()},
        "turn_deg": line(&mut s.body.iter().map(|b| b.map(|b| b.0))),
        "material_percent": line(&mut s.area.iter().map(|x| Some(x * 100.0))), "material_left": line(&mut s.left.iter().map(|x| Some(x * 100.0))), "material_right": line(&mut s.right.iter().map(|x| Some(x * 100.0))), "material_top": line(&mut s.top.iter().map(|x| Some(x * 100.0))),
        "camera_shift_px": path.at.iter().map(|c| { let (x, y) = c.at(small.w as f32 / 2.0, small.h as f32 / 2.0); let k = full / small.w as f32; [round(((x - small.w as f32 / 2.0) * k) as f64, 1), round(((y - small.h as f32 / 2.0) * k) as f64, 1)] }).collect::<Vec<_>>()});
    Ok(Answer { value, curves, moments, w, h })
}
