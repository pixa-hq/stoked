//! `stoked study` and `stoked compare`: real footage by itself, and against a render.
use crate::{Res, io_err, label, take};
use serde_json::{Value, json};
use std::path::PathBuf;
use stoked_core::Diagnostic;
use stoked_measure::{
    alone,
    clip::Still,
    report::{Ask, run},
    rim::{self, From},
};

#[derive(clap::Args)]
pub struct How {
    /// Second of the footage where the render begins. Found by itself if left out.
    #[arg(long)]
    start: Option<f64>,
    /// Part of the footage to use, as x,y,w,h in its pixels. Default: as much of the middle as has the render's shape.
    #[arg(long)]
    crop: Option<String>,
    /// Compare this part only, x,y,w,h as shares of the render's picture (0-1): cut from render and footage alike.
    /// Leaves out what moves and is not the effect. --still and --region then count within it.
    #[arg(long)]
    part: Option<String>,
    /// Use the crop exactly, without shifting or zooming it a little to fit the render's first frame.
    #[arg(long)]
    keep_crop: bool,
    /// A part of the footage that stands still, as x,y,w,h shares of the picture (0-1), to take camera motion out by.
    #[arg(long)]
    still: Option<String>,
    /// A part to follow, as name=x,y,w,h shares of the render's first frame. Repeatable. Default: the four quarters of
    /// what moves.
    #[arg(long)]
    region: Vec<String>,
    /// Frames per second of a folder of pictures.
    #[arg(long, default_value_t = 24.0)]
    fps: f64,
    /// Folder for the sheet and the curves.
    #[arg(long, default_value = "out/against")]
    out: PathBuf,
    /// How many differences to print. All are in differences.json in the same folder.
    #[arg(long, default_value_t = 8)]
    most: usize,
    /// Seconds in each stretch of time in which streams are compared.
    #[arg(long, default_value_t = 0.5)]
    window: f64,
    /// Print everything, not only the short answer.
    #[arg(long)]
    full: bool,
}

#[derive(clap::Args)]
pub struct Watch {
    /// Second to begin at. Default: the start of the longest shot.
    #[arg(long)]
    start: Option<f64>,
    /// How long to look, at most 20 s. Default: to the end of the shot.
    #[arg(long)]
    seconds: Option<f64>,
    /// Part of the footage to use, as x,y,w,h in its pixels. Default: all.
    #[arg(long)]
    crop: Option<String>,
    /// A part that stands still, as x,y,w,h shares of the picture (0-1), to take camera motion out by.
    #[arg(long)]
    still: Option<String>,
    /// A part to follow, as name=x,y,w,h shares of the first frame. Repeatable. Default: the four quarters of what
    /// moves.
    #[arg(long)]
    region: Vec<String>,
    /// Frames per second of a folder of pictures.
    #[arg(long, default_value_t = 24.0)]
    fps: f64,
    /// Folder for the sheet and the curves.
    #[arg(long, default_value = "out/study")]
    out: PathBuf,
}

#[derive(clap::Args)]
pub struct Edge {
    /// Where to look, as x,y,w,h shares of the picture. It must begin in the background and end well inside the cloud,
    /// and hold one rim only.
    #[arg(long = "box")]
    area: String,
    /// The side the background is on.
    #[arg(long, value_parser = ["top", "left", "right", "bottom"], default_value = "top")]
    from: String,
    /// Pixels one smoke cell covers there. Then the answer is in cells too, and tells whether the grid could hold a
    /// finer rim.
    #[arg(long)]
    cell_px: Option<f32>,
    /// Folder for the marked pictures.
    #[arg(long, default_value = "out/rim")]
    out: PathBuf,
}

pub fn rim(pictures: &[PathBuf], how: &Edge) -> Res<Value> {
    let area = share("--box", &how.area)?;
    if how.cell_px.is_some_and(|c| !(c > 0.0)) {
        return Err(vec![Diagnostic::error("BAD_CELL", "--cell-px", "must be more than 0")]);
    }
    let from = match how.from.as_str() {
        "left" => From::Left,
        "right" => From::Right,
        "bottom" => From::Bottom,
        _ => From::Top,
    };
    std::fs::create_dir_all(&how.out).map_err(io_err(&how.out))?;
    let (mut rows, mut careful, mut size) = (vec![], vec![], None);
    for (k, path) in pictures.iter().enumerate() {
        let mut p = Still::read(path).map_err(|d| vec![d])?;
        let first = *size.get_or_insert((p.w, p.h));
        if first != (p.w, p.h) {
            return Err(vec![Diagnostic::error(
                "SIZES_DIFFER",
                path.display().to_string(),
                format!(
                    "is {}x{}, the first picture {}x{}: widths in pixels cannot be compared",
                    p.w, p.h, first.0, first.1
                ),
            )]);
        }
        let r = rim::of(&p, area, from);
        if r.width(0.5).is_none() {
            careful.push(format!("{}: no width can be told. Only {} of {} lines have an edge with an even color on both sides; on {} brightness goes on changing: a fade longer than the box, or shading of the cloud", path.display(), r.lines.len(), r.tried, r.long));
        }
        if let (Some(low), Some(high)) = (r.width(0.25), r.width(0.75)) {
            if high > 3.0 * low.max(1.0) {
                careful.push(format!("{}: the lines disagree, a quarter below {low:.0} and a quarter above {high:.0} pixels: the median says little. Look at the marked picture and take a box with one rim only", path.display()));
            }
        }
        let step = {
            let mut s: Vec<f32> = r.lines.iter().map(|l| l.step).collect();
            s.sort_by(f32::total_cmp);
            s.get(s.len() / 2).copied()
        };
        let px = |q: f32| r.width(q).map(|v| v.round());
        rows.push(json!({"picture": path, "width_px": px(0.5), "middle_half_px": [px(0.25), px(0.75)], "cells": how.cell_px.and_then(|c| r.width(0.5).map(|v| (v / c * 10.0).round() / 10.0)), "lines": {"edge": r.lines.len(), "no_flat_side": r.long, "tried": r.tried}, "color_step": step.map(f32::round)}));
        for l in &r.lines {
            let n = l.width.max(1.0) as usize;
            for i in 0..=n {
                let t = i as f32 / n as f32;
                let (x, y) = (
                    (l.start.0 + (l.end.0 - l.start.0) * t) as usize,
                    (l.start.1 + (l.end.1 - l.start.1) * t) as usize,
                );
                p.rgb[(y * p.w + x) * 3..][..3].copy_from_slice(&[255, 40, 40]);
            }
        }
        take::sheet(&how.out.join(format!("rim-{k}.png")), &[p.rgb], p.w, p.h, 1)?;
    }
    Ok(
        json!({"rims": rows, "careful": careful, "marked": how.out, "marked_shows": "red = the rim as measured on each line; where red lies on trees, walls or inside the cloud, the numbers mean nothing: change --box"}),
    )
}

fn named(regions: &[String]) -> Res<Vec<(String, [f32; 4])>> {
    regions
        .iter()
        .map(|r| {
            let (name, at) = r.split_once('=').ok_or_else(|| {
                vec![
                    Diagnostic::error("BAD_BOX", "--region", format!("'{r}' needs a name"))
                        .with(["roof=0.2,0.1,0.4,0.1"]),
                ]
            })?;
            Ok((name.to_string(), share("--region", at)?))
        })
        .collect()
}

pub fn study(footage: &str, how: &Watch) -> Res<Value> {
    if !(1.0..=240.0).contains(&how.fps) {
        return Err(vec![Diagnostic::error("BAD_FPS", "--fps", "must be from 1 to 240")]);
    }
    let ask = alone::Ask {
        footage: footage.into(),
        start: how.start,
        seconds: how.seconds,
        crop: how.crop.as_deref().map(|c| four("--crop", c)).transpose()?,
        still: how.still.as_deref().map(|c| share("--still", c)).transpose()?,
        regions: named(&how.region)?,
        fps: how.fps,
    };
    let mut got = alone::run(&ask).map_err(|d| vec![d])?;
    std::fs::create_dir_all(&how.out).map_err(io_err(&how.out))?;
    let (w, h) = (got.w, got.h);
    // A row of plain pictures, and under it the same with what was measured.
    let mut cells = vec![];
    for four in got.moments.chunks_mut(4) {
        for m in four.iter_mut() {
            label::draw(&mut m.plain, w, h, &m.label);
            cells.push(std::mem::take(&mut m.plain));
        }
        for _ in four.len()..4 {
            cells.push(vec![0; w * h * 3]);
        }
        for m in four.iter_mut() {
            label::draw(&mut m.marked, w, h, &format!("MARKED {:.2}S", m.seconds));
            cells.push(std::mem::take(&mut m.marked));
        }
        for _ in four.len()..4 {
            cells.push(vec![0; w * h * 3]);
        }
    }
    let (sheet, curves) = (how.out.join("moments.png"), how.out.join("curves.json"));
    take::sheet(&sheet, &cells, w, h, 4)?;
    std::fs::write(&curves, got.curves.to_string()).map_err(io_err(&curves))?;
    got.value["files"] = json!({"sheet": sheet, "sheet_shows": MARKS, "curves": curves});
    let all = how.out.join("study.json");
    std::fs::write(&all, serde_json::to_string_pretty(&got.value).unwrap()).map_err(io_err(&all))?;
    Ok(got.value)
}
const MARKS: &str = "green = taken for new material, red = the subject with its trails, yellow = other patches that moved, blue = still; distrust the numbers where this is wrong";

fn four<T: std::str::FromStr>(flag: &str, text: &str) -> Res<[T; 4]> {
    let v: Vec<T> = text.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    <[T; 4]>::try_from(v)
        .map_err(|_| vec![Diagnostic::error("BAD_BOX", flag, format!("'{text}' is not four numbers x,y,w,h"))])
}
fn share(flag: &str, text: &str) -> Res<[f32; 4]> {
    let r: [f32; 4] = four(flag, text)?;
    if r[2] <= 0.0 || r[3] <= 0.0 || r[0] < 0.0 || r[1] < 0.0 || r[0] + r[2] > 1.001 || r[1] + r[3] > 1.001 {
        return Err(vec![Diagnostic::error(
            "BAD_BOX",
            flag,
            format!("'{text}' must lie inside the picture, as shares from 0 to 1"),
        )]);
    }
    Ok(r)
}

pub fn footage(a: &str, b: &str, how: &How) -> Res<Value> {
    let regions = named(&how.region)?;
    if !(1.0..=240.0).contains(&how.fps) {
        return Err(vec![Diagnostic::error("BAD_FPS", "--fps", "must be from 1 to 240")]);
    }
    if !(0.2..=20.0).contains(&how.window) {
        return Err(vec![Diagnostic::error("BAD_WINDOW", "--window", "must be from 0.2 to 20 seconds")]);
    }
    let ask = Ask {
        render: a.into(),
        footage: b.into(),
        start: how.start,
        crop: how.crop.as_deref().map(|c| four("--crop", c)).transpose()?,
        part: how.part.as_deref().map(|c| share("--part", c)).transpose()?,
        still: how.still.as_deref().map(|c| share("--still", c)).transpose()?,
        regions,
        keep_crop: how.keep_crop,
        fps: how.fps,
        window: how.window,
    };
    let mut got = run(&ask).map_err(|d| vec![d])?;
    std::fs::create_dir_all(&how.out).map_err(io_err(&how.out))?;
    let (w, h) = (got.w, got.h);
    let draw = |file: &str, pairs: Vec<stoked_measure::report::Pair>| -> Res<PathBuf> {
        let cells: Vec<Vec<u8>> = pairs
            .into_iter()
            .flat_map(|p| {
                let mut two = [p.film, p.render];
                for (rgb, name) in two.iter_mut().zip(["FILM", "RENDER"]) {
                    for b in &p.boxes {
                        outline(rgb, w, h, *b);
                    }
                    label::draw(rgb, w, h, &format!("{name} {}", p.label));
                }
                two
            })
            .collect();
        let path = how.out.join(file);
        take::sheet(&path, &cells, w, h, if cells.len() > 2 { 4 } else { 2 })?;
        Ok(path)
    };
    let (sheet, marked) = (draw("worst-moments.png", got.pairs)?, draw("what-was-measured.png", got.marked)?);
    let (curves, all) = (how.out.join("curves.json"), how.out.join("differences.json"));
    std::fs::write(&curves, got.curves.to_string()).map_err(io_err(&curves))?;
    std::fs::write(&all, serde_json::to_string_pretty(&got.value).unwrap()).map_err(io_err(&all))?;
    if !how.full {
        let v = &mut got.value;
        let list = v["differences"].as_array_mut().unwrap();
        v["differences_in_all"] = json!(list.len());
        let list = v["differences"].as_array_mut().unwrap();
        // The sentence says what, where, when and how much. Streams have had their own lines.
        *list = list
            .iter()
            .filter(|d| d["what"] != "streaming")
            .take(how.most)
            .map(|d| json!({"no": d["no"], "size": d["size"], "say": d["say"], "film_s": d["film_s"]}))
            .collect();
        let streams = v["streams"].as_object_mut().unwrap();
        streams.remove("every_place");
        let worst = streams["worst"].as_array_mut().unwrap();
        worst.truncate(6);
        let l = v["lined_up"].clone();
        v["lined_up"] =
            json!({"footage_start_s": l["footage_start_s"], "likeness_here": l["likeness_here"], "crop": l["crop"]});
        for k in ["cannot_judge", "events"] {
            v.as_object_mut().unwrap().remove(k);
        }
    }
    got.value["files"] = json!({"sheet": sheet, "sheet_shows": "film left, render right, the numbers are the differences seen there; those not printed here are streams", "measured": marked, "measured_shows": MARKS, "curves": curves, "everything": all, "everything_holds": "every place in every stretch of time, events in both clips, how the clips were lined up, what this cannot judge"});
    Ok(got.value)
}

fn outline(rgb: &mut [u8], w: usize, h: usize, b: [f32; 4]) {
    let at = |v: f32, n: usize| (v.clamp(0.0, 1.0) * (n - 1) as f32) as usize;
    let (x0, y0, x1, y1) = (at(b[0], w), at(b[1], h), at(b[0] + b[2], w), at(b[1] + b[3], h));
    let mut dot = |x: usize, y: usize| rgb[(y * w + x) * 3..][..3].copy_from_slice(&[255, 60, 40]);
    for x in x0..=x1 {
        dot(x, y0);
        dot(x, y1);
    }
    for y in y0..=y1 {
        dot(x0, y);
        dot(x1, y);
    }
}
