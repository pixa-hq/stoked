//! `stoked shoot`: simulate an effect among the objects of its Blender scene and picture it,
//! quickly with our own renderer or, for finals, in Blender.
use crate::{
    Res,
    blender::program,
    finals::{Draw, Final, Mesh, Points, Skin},
    io_err,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{Mutex, mpsc::sync_channel},
    time::Instant,
};
use stoked_core::{Diagnostic, progress::Progress, scene::Scene, spool::Spool, time::Clock};
use stoked_render::{Image, SS, Settings, Smoke, SmokeLight, SmokeLook, Water, develop, gpu::Gpu};
use stoked_rigs::{
    gas::{Effect, Light, Run},
    steps::{Look, Made, Shot, Step},
    water,
};
use stoked_sim::detail::{Bit, Picture};

pub(crate) fn fail(at: &str, m: impl ToString) -> Vec<Diagnostic> {
    vec![Diagnostic::error("BLENDER", at, m.to_string())]
}
pub(crate) fn blender(blend: &Path, script: &str, dir: &Path, args: &[String]) -> Res<String> {
    let file = dir.join("blender_script.py");
    fs::write(&file, script).map_err(io_err(&file))?;
    let out = Command::new(program()?)
        .arg("-b")
        .arg(blend)
        .args(["--python-exit-code", "1", "--python"])
        .arg(&file)
        .arg("--")
        .args(args)
        .output()
        .map_err(|e| fail("start", e))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        return Ok(text);
    }
    let lines: Vec<&str> = text.lines().collect();
    Err(fail("script", lines[lines.len().saturating_sub(12)..].join("\n")))
}

/// Bake a Blender set to the scene file beside it, unless that is up to date.
pub fn export(blend: &Path, dir: &Path) -> Res<PathBuf> {
    bake(blend, |to| {
        let _says = Progress::new("set: reading it out of Blender");
        blender(blend, include_str!("../../io/blender/export_scene.py"), dir, &[to.display().to_string()]).map(|_| ())
    })
}
/// `make` writes to a name of its own, which takes the scene file's place only when it is whole: several runs may share
/// a set.
fn bake(blend: &Path, make: impl FnOnce(&Path) -> Res<()>) -> Res<PathBuf> {
    let baked = blend.with_extension("scene.json");
    let age = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    if age(&baked).is_none() || age(&baked) < age(blend) {
        let part = blend.with_extension(format!("{}.part", std::process::id()));
        let done = make(&part).and_then(|_| fs::rename(&part, &baked).map_err(io_err(&baked)));
        if done.is_err() {
            let _ = fs::remove_file(&part);
        }
        done?;
    }
    Ok(baked)
}

/// A mark of all that a simulation comes from: this tool, the set, the shot with every file it names, but not its look,
/// which only develops pictures.
fn key(file: &Path, baked: &Path, effects: &[Effect], draft: bool, layers: bool) -> Res<String> {
    let mut h = blake3::Hasher::new();
    let mut put = |p: &Path| -> Res<()> {
        h.update(blake3::hash(&fs::read(p).map_err(io_err(p))?).as_bytes());
        Ok(())
    };
    // While working on this tool itself: keep what an earlier build simulated.
    if std::env::var_os("STOKED_KEEP_SIMULATED").is_none() {
        let me = std::env::current_exe().map_err(io_err(file))?;
        put(&me)?;
    }
    put(baked)?;
    let text = fs::read_to_string(file).map_err(io_err(file))?;
    let mut shot: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if let Some(s) = shot.as_object_mut() {
        s.remove("look");
    }
    let mut open = vec![&shot];
    while let Some(v) = open.pop() {
        match v {
            Value::String(s) if s.ends_with(".metal") || s.ends_with(".json") => {
                let p = file.with_file_name(s);
                if p.is_file() {
                    put(&p)?;
                }
            }
            Value::Array(a) => open.extend(a),
            Value::Object(o) => open.extend(o.values()),
            _ => {}
        }
    }
    h.update(shot.to_string().as_bytes());
    for e in effects {
        h.update(e.settings().to_string().as_bytes());
    }
    h.update(&[draft as u8, layers as u8]);
    Ok(h.finalize().to_hex()[..16].into())
}

pub struct Way {
    /// Look at every answer of a gas program.
    pub check: bool,
    pub draft: bool,
    /// Render in Blender.
    pub last: bool,
    /// Finals only: keep every layer apart.
    pub layers: bool,
    /// Finals with layers only: even out leftover noise over time.
    pub calm: bool,
    /// Finals only: stop after so many new frames.
    pub most: usize,
    /// Finals only: everything but the drawing.
    pub prepare: bool,
    pub samples: usize,
    pub percent: usize,
}
pub fn shoot(file: &Path, frames: &[i32], out: &Path, way: &Way) -> Res<Value> {
    let Way { draft, last, layers, calm, most, prepare, samples, percent, check } = *way;
    let mut shot =
        if file.extension().is_some_and(|e| e == "json") { Some(Shot::load(file).map_err(|d| vec![d])?) } else { None };
    if let Some(s) = &mut shot {
        s.draft = draft;
    }
    let mut effects = if let Some(s) = &shot {
        s.steps
            .values()
            .filter_map(|s| match s {
                Step::Gas { program, controls } => {
                    Some(Effect::load(&file.with_file_name(program)).and_then(|e| e.with(controls)))
                }
                _ => None,
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|d| vec![d])?
    } else {
        Effect::load_all(file).map_err(|d| vec![d])?
    };
    let look = match &shot {
        Some(s) => s.look.clone(),
        None => {
            let h = &effects[0].header;
            Look {
                shutter: 0.0,
                slow: 1.0,
                exposure: h.exposure.clone(),
                glare: h.glare,
                haze: h.haze,
                film: h.film,
                white: h.white,
                black: h.black,
                video: h.video,
                color_edges: h.color_edges,
                glare_color: h.glare_color,
            }
        }
    };
    fs::create_dir_all(out).map_err(io_err(out))?;
    let blend = file.with_file_name(shot.as_ref().map_or_else(|| &effects[0].header.scene, |s| &s.scene));
    let baked = export(&blend, out)?;
    let mut scene = Scene::parse(&fs::read_to_string(&baked).map_err(io_err(&baked))?).map_err(|d| vec![d])?;
    let wanted: BTreeSet<i32> = if frames.is_empty() {
        (scene.frames[0]..=scene.frames[1]).collect()
    } else {
        frames.iter().copied().collect()
    };
    if let Some(f) = wanted.iter().find(|f| **f < scene.frames[0] || **f > scene.frames[1]) {
        return Err(vec![Diagnostic::error(
            "BAD_FRAME",
            f.to_string(),
            format!("the scene has frames {} to {}", scene.frames[0], scene.frames[1]),
        )]);
    }
    scene.find_footage(baked.parent().unwrap(), &wanted.iter().copied().collect::<Vec<_>>()).map_err(|d| vec![d])?;
    // Finals are drawn by Blender.
    let _warm = (!last).then(stoked_render::gpu::warm);
    let start = Instant::now();
    let (list, fps): (Vec<i32>, _) = (wanted.iter().copied().collect(), scene.fps);
    let hand = if last { Some(Final::new(out, &key(file, &baked, &effects, draft, layers)?)?) } else { None };
    let picture = |hand: Final, mut told: Value, simulated: f64| -> Res<Value> {
        let start = Instant::now();
        let _says = Progress::new(format!("Blender: rendering {} frames", list.len()));
        let drawn =
            hand.finish(&blend, &Draw { look: &look, frames: &list, samples, percent, layers, calm, most, prepare })?;
        told.as_object_mut().unwrap().extend(drawn.as_object().unwrap().clone());
        told["seconds"] = json!({"simulate_and_write": (simulated * 10.0).round() / 10.0, "blender": (start.elapsed().as_secs_f64() * 10.0).round() / 10.0});
        if told["blender"]["left"] == 0
            && (frames.is_empty() || list.len() > 1 && list.windows(2).all(|w| w[1] == w[0] + 1))
        {
            let clip = out.join("clip.mp4");
            if clip_of(out, list[0], list.len(), look.plays(fps), &clip) {
                told["clip"] = json!(clip);
            }
        }
        Ok(told)
    };
    if let Some(told) = hand.as_ref().filter(|h| wanted.is_subset(&h.made())).and_then(|h| h.told()) {
        eprintln!("simulated by an earlier run: drawing what is left");
        return picture(hand.unwrap(), told, 0.0);
    }
    // Frames kept from an earlier run may lie further on, and need their pieces too.
    let end = hand.iter().flat_map(|h| h.made()).chain(wanted.last().copied()).max().unwrap();
    let before: Vec<String> = scene.objects.iter().map(|o| o.path.clone()).collect();
    let mut made: Made = match &shot {
        Some(s) => s.run(&mut scene, end).map_err(|d| vec![d])?,
        None => Made { warnings: scene.inside_out().map(|d| d.message).into_iter().collect(), ..Default::default() },
    };
    let named = effects.len();
    effects.extend(made.piles.iter().filter_map(|p| p.airborne(&made.events)));
    let light = light_of(
        effects
            .iter()
            .take(named)
            .map(|e| (e.header.light, &*e.file))
            .chain(made.basins.iter().map(|b| (b.effect.header.light, &*b.effect.file))),
    )?;
    if draft {
        for e in &mut effects {
            e.header.cell *= 2.0;
        }
        for b in &mut made.basins {
            b.effect.header.cell *= 2.0;
        }
    }
    made.warnings.extend(effects.iter().take(named).filter_map(Effect::grown));
    if !last {
        made.warnings.extend(unlit(&scene));
    }
    let (scene, made) = (scene, made);
    let mut runs =
        effects.iter().map(|e| Run::new(&scene, &made, e)).collect::<Result<Vec<_>, _>>().map_err(|d| vec![d])?;
    for r in &mut runs {
        r.check = check;
    }
    let mut seas =
        made.basins.iter().map(|b| water::Run::new(&scene, b)).collect::<Result<Vec<_>, _>>().map_err(|d| vec![d])?;
    if seas.len() + made.floods.len() > 1 {
        return Err(vec![Diagnostic::error("NOT_YET", "steps", "only one body of water per shot so far")]);
    }
    if !last {
        let mut told = preview(
            &scene,
            &made,
            &look,
            light,
            &effects,
            runs,
            &mut seas,
            &wanted,
            frames.is_empty(),
            out,
            samples,
            percent,
        )?;
        report(&mut told, shot.as_ref(), &effects, &made, out)?;
        if let Some(w) = seas.first() {
            told["water"] = wet_report(w);
        }
        warn(&mut told, &seas);
        return Ok(told);
    }
    let mut hand = hand.unwrap();
    // Frames kept from an earlier run need not be written again.
    let kept = hand.made();
    if wanted.iter().any(|f| kept.contains(f)) {
        eprintln!("simulating again, but {} frames are written already", wanted.intersection(&kept).count());
    }
    hand.pieces(&before, &scene)?;
    // Motion vectors compare a frame with the ones before and after it.
    let beside: BTreeSet<i32> = if layers {
        wanted.iter().flat_map(|f| [f - 1, *f, f + 1]).filter(|f| (scene.frames[0]..=end).contains(f)).collect()
    } else {
        wanted.clone()
    };
    hand.bent(&before, &scene, &beside)?;
    let mut names: Vec<String> = vec![];
    for e in &effects {
        let stem = e.file.file_stem().map_or("gas".into(), |s| s.to_string_lossy().into_owned());
        names.push(if names.contains(&stem) { format!("{stem}-{}", names.len()) } else { stem });
    }
    let mut says = frames_said(&effects, &seas, "written for Blender");
    let (from, to) = (first(&runs, &scene), *wanted.last().unwrap());
    for f in from..=to {
        says.at((f - from) as usize, (to - from + 1) as usize);
        let show = wanted.contains(&f) && !kept.contains(&f);
        strewn(&mut runs, &seas).map_err(|d| vec![d])?;
        let shown = each(&mut runs, |run| run.at(f, show));
        for (((run, e), name), p) in runs.iter_mut().zip(&effects).zip(&names).zip(shown) {
            let Some(p) = p.map_err(|d| vec![d])? else { continue };
            if !p.cells.is_empty() {
                let fine = run.refined(&p).map_err(|d| vec![d])?;
                hand.volume(
                    name,
                    f,
                    &run.grid,
                    &p,
                    fine.as_ref(),
                    Some(&run.wind()),
                    SmokeLook { phase: e.header.forward, light },
                )?;
            }
            let three = |x: &[f32; 4]| [x[0], x[1], x[2]];
            // Specks fade in and out in previews; here they grow and shrink.
            let bits = |g: &dyn Fn(&Bit) -> [f32; 3]| p.bits.iter().map(g).collect::<Vec<_>>();
            let radius: Vec<f32> = p
                .bits
                .iter()
                .map(|b| b.p[3] * (b.v[3] / 0.08).min((b.color[3] - b.v[3]) / 0.15).clamp(0.0, 1.0).sqrt())
                .collect();
            hand.points(
                &format!("{name}-bits"),
                f,
                &Points {
                    points: &bits(&|b| three(&b.p)),
                    radius: &radius,
                    velocity: &bits(&|b| three(&b.v)),
                    color: &bits(&|b| three(&b.color)),
                },
                &Skin::default(),
            )?;
        }
        for (k, pile) in made.piles.iter().enumerate().filter(|_| show) {
            let Some(g) = pile.look(f).map_err(|d| vec![d])? else { continue };
            // Flying grains are already smeared along their way and have no velocity.
            hand.mesh(
                &format!("grains-{k}"),
                f,
                &Mesh {
                    points: &g.points,
                    triangles: &g.triangles,
                    color: &g.colors,
                    drift: &g.drift,
                    packed: &g.packed,
                    velocity: &g.speed,
                    ..Mesh::default()
                },
                &Skin {
                    roughness: 0.95,
                    smooth: true,
                    grain: (g.deep == 0.0).then(|| [g.grain.into(), g.gap.into()]),
                    deep: g.deep.into(),
                    ..Skin::default()
                },
            )?;
        }
        for (k, flood) in made.floods.iter().enumerate().filter(|_| show) {
            let Some(w) = flood.look(f) else { continue };
            let (s, soak) = (w.surface.here(), w.thin.unwrap_or([1.0; 3]));
            // As in previews: foam and silt cover a share, and light that gets past them comes back from ground
            // darkened by being wet. Blender takes the root of a color where light goes in.
            let (mut cover, mut coat, mut tint) = (vec![], vec![], vec![]);
            for (foam, deep) in s.foam.iter().zip(&w.depth) {
                let cloudy = w.clear.map(|c| 1.0 - (-(*deep as f64) / c).exp());
                let often = cloudy.iter().fold(1e-6, |a: f64, b| a.max(*b));
                let foam = *foam as f64;
                let all = foam + (1.0 - foam) * often;
                cover.push(all as f32);
                coat.push(std::array::from_fn(|c| ((0.95 * foam + (1.0 - foam) * cloudy[c] * w.murk[c]) / all) as f32));
                tint.push(std::array::from_fn(|c| {
                    (soak[c] * (1.0 - cloudy[c]) / (1.0 - often).max(1e-3)).powi(2) as f32
                }));
            }
            hand.mesh(
                &format!("sheet-{k}"),
                f,
                &Mesh {
                    points: &s.points,
                    triangles: &s.triangles,
                    foam: &cover,
                    color: &tint,
                    coat: &coat,
                    ..Mesh::default()
                },
                &Skin { roughness: 0.03, transmission: 1.0, ior: 1.33, smooth: true, ..Skin::default() },
            )?;
        }
        for (sea, b) in seas.iter_mut().zip(&made.basins).filter(|_| f >= scene.frames[0]) {
            let Some(w) = sea.at(f, show).map_err(|d| vec![d])? else { continue };
            let (name, s) =
                (b.effect.file.file_stem().map_or("water".into(), |s| s.to_string_lossy()), w.surface.here());
            hand.mesh(
                &format!("{name}-surface"),
                f,
                &Mesh { points: &s.points, triangles: &s.triangles, foam: &s.foam, ..Mesh::default() },
                &Skin {
                    roughness: 0.03,
                    transmission: 1.0,
                    ior: 1.33,
                    smooth: true,
                    clear: Some(w.clear),
                    murk: w.murk,
                    ..Skin::default()
                },
            )?;
            let Some((grid, p)) = w.spray else { continue };
            let list = |g: &dyn Fn(&Bit) -> [f32; 4]| {
                p.bits
                    .iter()
                    .map(|b| {
                        let x = g(b);
                        [x[0], x[1], x[2]]
                    })
                    .collect::<Vec<[f32; 3]>>()
            };
            hand.points(
                &format!("{name}-drops"),
                f,
                &Points {
                    points: &list(&|b| b.p),
                    radius: &p.bits.iter().map(|b| b.p[3]).collect::<Vec<_>>(),
                    velocity: &list(&|b| b.v),
                    color: &list(&|b| b.color),
                },
                &Skin { roughness: 0.2, transmission: 0.5, ior: 1.33, ..Skin::default() },
            )?;
            hand.volume(&format!("{name}-mist"), f, &grid, &p, None, None, SmokeLook { phase: 0.5, light })?;
        }
        if show {
            hand.frame(f)?;
        }
    }
    drop(says);
    let simulated = start.elapsed().as_secs_f64();
    hand.close()?;
    let mut told = json!({});
    if let Some(w) = seas.first() {
        told["water"] = wet_report(w);
    }
    told["cells"] = json!(cells(&runs));
    told["fastest_mps"] = json!(fastest(&runs));
    told["gas"] = ends(&runs);
    told["gpu_mb"] = json!(on_the_card());
    report(&mut told, shot.as_ref(), &effects, &made, out)?;
    warn(&mut told, &seas);
    hand.tell(&told)?;
    picture(hand, told, simulated)
}

/// Memory of the card in MB. Known on NVIDIA cards only.
#[derive(serde::Serialize)]
struct Held {
    this_run: u64,
    others: u64,
    card: u64,
}
fn on_the_card() -> Option<Held> {
    let ask = |what: &str| {
        let out = Command::new("nvidia-smi").args([what, "--format=csv,noheader,nounits"]).output().ok()?;
        out.status.success().then(|| held_lines(&String::from_utf8_lossy(&out.stdout)))
    };
    let [used, card] = *ask("--query-gpu=memory.used,memory.total")?.first()?;
    let me = u64::from(std::process::id());
    let this_run = ask("--query-compute-apps=pid,used_memory")?.iter().find(|l| l[0] == me)?[1];
    Some(Held { this_run, others: used.saturating_sub(this_run), card })
}
/// Two numbers a line.
fn held_lines(text: &str) -> Vec<[u64; 2]> {
    text.lines()
        .filter_map(|l| {
            let (a, b) = l.split_once(',')?;
            Some([a.trim().parse().ok()?, b.trim().parse().ok()?])
        })
        .collect()
}
/// `out of memory` alone does not say whether the shot is too large or the card is taken.
pub fn who_has_it(errors: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let held = if errors.iter().any(|e| e.message == "out of memory") { on_the_card() } else { None };
    errors.into_iter().map(|e| explained(e, held.as_ref())).collect()
}
fn explained(mut e: Diagnostic, held: Option<&Held>) -> Diagnostic {
    if e.message == "out of memory" {
        if let Some(h) = held {
            e.message += &format!(": the card has {} MB, and other programs hold {} of them", h.card, h.others);
        }
        e.message += ". What a shot takes stands in the answer of a run that fits, as `gpu_mb`; twice the `cell` takes an eighth";
    }
    e
}

/// Numbered pictures in a row as a clip.
fn clip_of(folder: &Path, first: i32, count: usize, fps: stoked_core::time::Fps, clip: &Path) -> bool {
    Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            &format!("{}/{}", fps.0, fps.1),
            "-start_number",
            &first.to_string(),
            "-i",
        ])
        .arg(folder.join("%04d.png"))
        .args(["-frames:v", &count.to_string()])
        .args(crate::take::H264)
        .arg(clip)
        .status()
        .is_ok_and(|s| s.success())
}

/// What every step did and every program ran with, so that nobody has to guess whether an edit took effect.
fn report(told: &mut Value, shot: Option<&Shot>, effects: &[Effect], made: &Made, out: &Path) -> Res<()> {
    let mut programs: BTreeMap<String, Value> = BTreeMap::new();
    for (file, v) in effects
        .iter()
        .map(|e| (&e.file, e.settings()))
        .chain(made.basins.iter().map(|b| (&b.effect.file, b.effect.settings())))
    {
        let name = file.display().to_string();
        // One program may run twice, with other controls.
        let name = (1..)
            .map(|n| if n == 1 { name.clone() } else { format!("{name} ({n})") })
            .find(|n| !programs.contains_key(n))
            .unwrap();
        programs.insert(name, v);
    }
    if !programs.is_empty() {
        told["programs"] = json!(programs);
    }
    let doubts = doubts(told);
    if shot.is_none() {
        let all: Vec<&String> = made.warnings.iter().chain(&doubts).collect();
        if !all.is_empty() {
            told["warnings"] = json!(all);
        }
        return Ok(());
    }
    (told["steps"], told["warnings"]) = (
        json!(made.report),
        json!(
            made.warnings
                .iter()
                .cloned()
                .chain(effects.iter().filter_map(Effect::blind))
                .chain(effects.iter().filter_map(Effect::dated))
                .chain(doubts)
                .collect::<Vec<_>>()
        ),
    );
    if !made.numbers.is_empty() {
        let file = out.join("pieces.json");
        let list: BTreeMap<&String, serde_json::Map<String, Value>> = made
            .numbers
            .iter()
            .map(|(step, v)| (step, v.iter().map(|(path, n)| (path.clone(), json!(n))).collect()))
            .collect();
        fs::write(&file, json!(list).to_string()).map_err(io_err(&file))?;
        told["pieces"] = json!(file);
    }
    Ok(())
}

/// Numbers an agent needs to judge a body of water and what it cost.
pub(crate) fn wet_report(w: &water::Run) -> Value {
    let round = |x: f64, k: f64| (x * k).round() / k;
    json!({"cells": w.water.grid.n, "particles": w.water.count, "started_with": w.started, "grains": w.water.whites, "steps": w.steps, "solver_rounds": w.iterations, "gpu_seconds": round(w.seconds, 100.0), "surface_seconds": round(w.drawing, 100.0), "fastest_mps": round(w.fastest, 10.0), "worst_pressure_error": w.left, "pressure_unfinished_steps": w.unfinished, "fullest_cell": w.fullest, "fullest_at_frame": w.fullest_at, "crowded_cells": w.crowded})
}
/// What the water has to say for itself, next to the other warnings.
fn warn(told: &mut Value, seas: &[water::Run]) {
    let more: Vec<Value> = seas.iter().flat_map(water::Run::warnings).map(|d| json!(d)).collect();
    if more.is_empty() {
        return;
    }
    match told["warnings"].as_array_mut() {
        Some(all) => all.extend(more),
        None => told["warnings"] = json!(more),
    }
}
/// How the smoke of a shot is lit: as its gas programs say, all of them the same. What the engine makes itself, powder
/// and spray, follows them.
fn light_of<'a>(mut named: impl Iterator<Item = (Light, &'a Path)>) -> Res<SmokeLight> {
    let Some((light, first)) = named.next() else { return Ok(SmokeLight::Fitted) };
    if let Some((other, file)) = named.find(|n| n.0 != light) {
        return Err(vec![Diagnostic::error(
            "TWO_LIGHTS",
            file.display().to_string(),
            format!(
                "smoke is lit in one way per shot, but this names `\"light\": \"{}\"` and {} names `\"{}\"`; name the same in all",
                said(other),
                first.display(),
                said(light)
            ),
        )]);
    }
    Ok(match light {
        Light::Followed => SmokeLight::Followed,
        Light::Fitted => SmokeLight::Fitted,
    })
}
fn said(l: Light) -> &'static str {
    match l {
        Light::Followed => "followed",
        Light::Fitted => "fitted",
    }
}

/// Where to begin: with the scene, or earlier for effects that warm up before it.
fn first(runs: &[Run], scene: &Scene) -> i32 {
    runs.iter().map(Run::first).fold(scene.frames[0], i32::min)
}
fn cells(runs: &[Run]) -> Vec<[usize; 3]> {
    runs.iter().map(|r| r.grid.n).collect()
}
/// Surfaces that shine in Blender and stay dark in a preview.
fn unlit(scene: &Scene) -> Option<String> {
    let names: BTreeSet<&str> = scene
        .objects
        .iter()
        .filter(|o| scene.materials.get(&o.material).is_some_and(|m| m.glows))
        .map(|o| &*o.material)
        .collect();
    (!names.is_empty()).then(|| {
        format!(
            "previews do not draw the Emission of a material: {} will be brighter in a final. Judge it with --final --frames N, or put a lamp there, which both draw",
            names.into_iter().collect::<Vec<_>>().join(", ")
        )
    })
}
/// How the pressure solves of every gas ended. One that broke down or was no number has stopped the shot before this.
pub(crate) fn ends(runs: &[Run]) -> Value {
    runs.iter().map(|r| {
        let mut v = json!({"program": r.name, "solves": r.solves, "at_limit": r.at_limit, "worst_left": r.left, "rounds": r.iterations, "wind_roughest": (r.roughest * 100.0).round() / 100.0, "answers_checked": if r.check { "in every step" } else { "in the last step before each picture" }});
        // By part of the program: how many answers in all pictures were no number, and in which frames.
        let odd: serde_json::Map<String, Value> = stoked_sim::program::ASKED.iter().enumerate().filter_map(|(k, name)| {
            let at: Vec<_> = r.odd.iter().filter(|o| o.1[k] > 0).collect();
            (!at.is_empty()).then(|| (name.to_string(), json!({"cells": at.iter().map(|o| o.1[k] as u64).sum::<u64>(), "frames": at.iter().map(|o| o.0).collect::<Vec<_>>()})))
        }).collect();
        if !odd.is_empty() { v["not_a_number"] = Value::Object(odd); }
        if let Some(f) = r.fell { let k = |x: f64| (x * 100.0).round() / 100.0; v["fell_out_m3"] = json!({"waits": k(f.waits), "most_waited": k(r.waited), "carried": k(f.carried), "landed": k(f.landed), "left_the_box": k(f.gone), "given_by_things_that_move": k(f.strewn), "shut_in": k(f.stuck), "specks_born": f.born, "falling": f.falling}); }
        if r.nothing { v["gave_nothing"] = json!(r.grid.h); }
        if let Some(s) = &r.slow { v["slow_memory"] = json!(s); }
        if r.noisy > 0 { v["noisy_wind"] = json!({"frames": r.noisy, "first": r.noisy_from}); }
        v
    }).collect()
}
/// What of that an agent should look into.
pub(crate) fn doubts(told: &Value) -> Vec<String> {
    let all = || told["gas"].as_array().into_iter().flatten().enumerate();
    let odd = all().flat_map(|(i, g)| g["not_a_number"].as_object().into_iter().flatten().map(move |(part, x)| {
        let frames = x["frames"].as_array().map_or(&[][..], |f| f);
        format!("gas {}, {}: `{part}` gave {} answers that are no number (a division by zero, or a root or power of something negative), first in frame {}, in {} frames in all; the engine took them as 0. Looked at {}{}",
            i + 1, g["program"].as_str().unwrap_or("program"), x["cells"], frames.first().unwrap_or(&Value::Null), frames.len(), g["answers_checked"].as_str().unwrap_or(""),
            if g["answers_checked"] == "in every step" { "" } else { ": there may be more between; --check looks at every step" })
    }));
    let noisy = all().filter(|(_, g)| g["noisy_wind"].is_object()).map(|(i, g)|
        format!("gas {}, {}: in {} of the frames looked at (every sixth), the first being {}, the wind is mostly noise one cell wide, not eddies. Something feeds it more than it spends: try less `curl`, or fewer `steps` if the header says `\"carry\": \"old\"` with `billows`",
            i + 1, g["program"].as_str().unwrap_or("program"), g["noisy_wind"]["frames"], g["noisy_wind"]["first"]));
    let nothing = all().filter(|(_, g)| g["gave_nothing"].is_number()).map(|(i, g)|
        format!("gas {}, {}: no cell gave off smoke, heat or flame up to the last picture. Is the source inside the box, not in a solid, and on in these frames? One narrower than a cell ({} m) can lie between their middles: make it wider or the cells smaller",
            i + 1, g["program"].as_str().unwrap_or("program"), g["gave_nothing"]));
    let slow = all().filter_map(|(i, g)| {
        Some(format!(
            "gas {}, {}: slower than it need be: {}",
            i + 1,
            g["program"].as_str().unwrap_or("program"),
            g["slow_memory"].as_str()?
        ))
    });
    odd.chain(noisy).chain(nothing).chain(slow).chain(all().filter(|(_, g)| g["at_limit"].as_u64() > Some(0)).map(|(i, g)|
        format!("gas {}: {} of {} pressure solves ended at the limit of the numbers, unsolved by up to {:.1e} of what they began with", i + 1, g["at_limit"], g["solves"], g["worst_left"].as_f64().unwrap_or(0.0)))).collect()
}
fn fastest(runs: &[Run]) -> f64 {
    runs.iter().map(|r| r.fastest).fold(0.0, f64::max).round()
}

fn frames_said(effects: &[Effect], seas: &[water::Run], then: &str) -> Progress {
    let names: Vec<String> = effects
        .iter()
        .map(|e| e.file.file_name().unwrap_or_default().to_string_lossy().into_owned())
        .chain(seas.iter().map(|_| "water".into()))
        .collect();
    Progress::new(if names.is_empty() {
        format!("frames {then}")
    } else {
        format!("{} simulated, frames {then}", names.join(", "))
    })
}

/// Do `work` on every item at once, a thread each.
/// The spray in the air goes to the gases that ask what moves.
fn strewn(runs: &mut [Run], seas: &[water::Run]) -> Result<(), Diagnostic> {
    if let Some(w) = seas.first() {
        for r in runs.iter_mut().filter(|r| r.loses()) {
            r.drops(w.flying()?);
        }
    }
    Ok(())
}
fn each<T: Send, R: Send>(items: &mut [T], work: impl Fn(&mut T) -> R + Sync) -> Vec<R> {
    std::thread::scope(|s| {
        let all: Vec<_> = items.iter_mut().map(|x| s.spawn(|| work(x))).collect();
        all.into_iter().map(|t| t.join().expect("worker")).collect()
    })
}

/// Simulate and draw at the same time, without Blender.
#[allow(clippy::too_many_arguments)]
fn preview(
    scene: &Scene,
    made: &Made,
    look: &Look,
    light: SmokeLight,
    effects: &[Effect],
    mut runs: Vec<Run>,
    seas: &mut [water::Run],
    wanted: &BTreeSet<i32>,
    clip: bool,
    out: &Path,
    samples: usize,
    percent: usize,
) -> Res<Value> {
    let start = Instant::now();
    let camera = scene
        .cameras
        .first()
        .ok_or_else(|| vec![Diagnostic::error("NO_CAMERA", "scene", "the scene has no camera")])?;
    let (w, h) = (scene.size[0] * percent / 100 / 2 * 2, scene.size[1] * percent / 100 / 2 * 2);
    let renderer = Gpu::new(scene).map_err(|d| vec![d])?;
    let settings = Settings {
        width: w,
        height: h,
        samples,
        shutter: [-0.5, 0.5].map(|x: f64| x * look.shutter.clamp(0.0, 1.0)),
        bounces: 2,
        slices: if look.shutter > 0.0 { 8 } else { 1 },
        clamp: 4.0,
        denoise: true,
    };
    let clock = Clock { fps: scene.fps, start: scene.frames[0] };
    let done = Spool::new(out, w * h * 3).map_err(io_err(out))?;
    let thumbs: Mutex<BTreeMap<i32, Vec<f32>>> = Mutex::default();
    let (send, receive) = sync_channel::<(i32, Vec<Smoke>, Option<water::Shown>)>(2);
    let receive = Mutex::new(receive);
    let mut simulated = 0.0;
    std::thread::scope(|threads| -> Result<(), Diagnostic> {
        let artists: Vec<_> = (0..4)
            .map(|_| {
                threads.spawn(|| -> Result<(), Diagnostic> {
                    loop {
                        let Ok((frame, smoke, wet)) = ({
                            let r = receive.lock().unwrap();
                            r.recv()
                        }) else {
                            return Ok(());
                        };
                        // On failure keep draining, so the simulation never waits for a dead thread.
                        let heaps =
                            made.piles.iter().filter_map(|p| p.look(frame).transpose()).collect::<Result<Vec<_>, _>>();
                        match heaps.and_then(|heaps| {
                            renderer.render_made(
                                scene,
                                clock,
                                camera,
                                &smoke,
                                &heaps,
                                wet.as_ref()
                                    .map(|w| Water {
                                        surface: &w.surface,
                                        clear: w.clear,
                                        murk: w.murk,
                                        thin: w.thin,
                                        depth: &w.depth,
                                        soaked: w.soaked.as_ref(),
                                    })
                                    .as_ref(),
                                frame,
                                &settings,
                            )
                        }) {
                            Ok((set, depth)) => {
                                let image =
                                    Image { width: w, height: h, set, fx: vec![[0.0; 3]; w * h * SS * SS], depth };
                                let rgb = develop(&image, &response(look, frame), frame);
                                thumbs.lock().unwrap().insert(frame, thumb(&rgb, w, h));
                                if let Err(e) = done.put(frame, &rgb) {
                                    while receive.lock().unwrap().recv().is_ok() {}
                                    return Err(io_err(out)(e).remove(0));
                                }
                            }
                            Err(d) => {
                                while receive.lock().unwrap().recv().is_ok() {}
                                return Err(d);
                            }
                        }
                    }
                })
            })
            .collect();
        let (from, to) = (first(&runs, scene), *wanted.last().unwrap());
        let mut says = frames_said(effects, seas, "drawn");
        let result = (from..=to).try_for_each(|f| {
            says.at((f - from) as usize, (to - from + 1) as usize);
            let t = Instant::now();
            let show = wanted.contains(&f);
            let (mut smoke, floods) = (vec![], &made.floods);
            // Layers do not touch each other: side by side they keep the GPU busy.
            strewn(&mut runs, seas)?;
            let made = each(&mut runs, |run| run.at(f, show));
            for ((run, e), made) in runs.iter().zip(effects).zip(made) {
                if let Some(Picture { curds, cells, color, bits }) = made? {
                    smoke.push(Smoke {
                        curds,
                        grid: run.grid,
                        cells,
                        color,
                        bits,
                        look: SmokeLook { phase: e.header.forward, light },
                    });
                }
            }
            let mut wet = None;
            for w in seas.iter_mut().filter(|_| f >= scene.frames[0]) {
                wet = w.at(f, show)?;
            }
            if let Some(w) = floods.first().filter(|_| show) {
                wet = w.look(f);
            }
            if let Some((grid, p)) = wet.as_mut().and_then(|w| w.spray.take()) {
                smoke.push(Smoke {
                    curds: None,
                    grid,
                    cells: p.cells,
                    color: p.color,
                    bits: p.bits,
                    look: SmokeLook { phase: 0.5, light },
                });
            }
            simulated += t.elapsed().as_secs_f64();
            if show {
                let _ = send.send((f, smoke, wet));
            }
            Ok(())
        });
        drop(send);
        for a in artists {
            a.join().expect("drawing thread")?;
        }
        result
    })
    .map_err(|d| vec![d])?;
    // One sheet of up to six frames, so a whole shot can be judged from one picture.
    let all = done.frames();
    let drawn = all.len().max(1);
    let small: Vec<Vec<f32>> = thumbs.into_inner().unwrap().into_values().collect();
    let picks: Vec<i32> = telling(&small, 6).into_iter().map(|i| all[i]).collect();
    let count = picks.len();
    let (across, down) = (count.min(3), count.div_ceil(3));
    let mut sheet = vec![0u8; across * down * w * h * 3];
    for (i, f) in picks.iter().enumerate() {
        let rgb = done.get(*f).map_err(io_err(out))?;
        for y in 0..h {
            let to = ((i / 3 * h + y) * across * w + i % 3 * w) * 3;
            sheet[to..to + w * 3].copy_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
        }
    }
    let path = out.join("sheet.png");
    stoked_io::write_png(&path, across * w, down * h, &sheet).map_err(io_err(&path))?;
    let mut pictures = json!({"sheet": path, "sheet_frames": picks});
    if clip {
        let path = out.join("clip.mp4");
        if crate::take::encode(&path, w, h, look.plays(scene.fps), &done) {
            pictures["clip"] = json!(path);
        }
    } else {
        for f in all {
            let path = out.join(format!("{f:04}.png"));
            stoked_io::write_png(&path, w, h, &done.get(f).map_err(io_err(&path))?).map_err(io_err(&path))?;
        }
    }
    // Lighting the smoke and tracing the set go into one command, so they count together.
    let ms = |k: usize| {
        (renderer.busy[k].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e5 / drawn as f64).round() / 10.0
    };
    let gpu = json!({"set_and_smoke_light": ms(0), "denoise": ms(1), "smoke": ms(2)});
    Ok(json!({"pictures": pictures, "cells": cells(&runs), "fastest_mps": fastest(&runs), "gas": ends(&runs),
        "seconds": {"simulating": (simulated * 10.0).round() / 10.0, "total": (start.elapsed().as_secs_f64() * 10.0).round() / 10.0},
        "gpu_ms_a_frame": gpu, "gpu_mb": on_the_card()}))
}

/// A picture in 32 by 18 fields.
fn thumb(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut sum = vec![[0f32; 2]; 32 * 18 * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let s = &mut sum[(y * 18 / h * 32 + x * 32 / w) * 3 + c];
                s[0] += rgb[(y * w + x) * 3 + c] as f32;
                s[1] += 1.0;
            }
        }
    }
    sum.iter().map(|s| s[0] / s[1].max(1.0)).collect()
}
/// The pictures that tell most, in order: the first, the last, and again and again the one least like all those chosen.
/// Evenly spaced ones miss a blast.
fn telling(small: &[Vec<f32>], most: usize) -> Vec<usize> {
    if small.len() <= most {
        return (0..small.len()).collect();
    }
    // To the fourth power, so that a small bright flash counts for more than thin dust everywhere.
    let apart = |a: usize, b: usize| small[a].iter().zip(&small[b]).map(|(x, y)| (x - y).powi(4)).sum::<f32>();
    let mut picks = vec![0, small.len() - 1];
    while picks.len() < most {
        let least = |i: usize| picks.iter().map(|&p| apart(i, p)).fold(f32::MAX, f32::min);
        let next = (0..small.len())
            .filter(|i| !picks.contains(i))
            .fold((0, -1.0), |best, i| {
                let l = least(i);
                if l > best.1 { (i, l) } else { best }
            })
            .0;
        picks.push(next);
    }
    picks.sort_unstable();
    picks
}

/// The camera a shot's look describes, at a frame.
pub fn response(l: &Look, frame: i32) -> stoked_render::Response {
    stoked_render::Response {
        exposure: l.exposure.at(frame) as f32,
        glare: l.glare as f32,
        glare_color: l.glare_color.map(|x| x as f32),
        haze: l.haze as f32,
        film: l.film as f32,
        white: l.white.map(|x| x as f32),
        black: l.black.map(|x| x as f32),
        video: l.video,
        color_edges: l.color_edges as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_shot_is_lit_in_one_way() {
        let gas = |file: &'static str, light: &str| {
            let h: stoked_rigs::gas::Header = serde_json::from_str(&format!(r#"{{"min": [0, 0, 0], "size": [1, 1, 1], "open": [true, true, true, true, true, true], "cell": 0.1{light}}}"#)).unwrap();
            (h.light, Path::new(file))
        };
        let (new, old) = (gas("new.metal", r#", "light": "followed""#), gas("old.metal", ""));
        // One that names nothing is lit as ever, and so is a shot without gas of its own.
        assert_eq!(light_of([new, new].into_iter()).unwrap(), SmokeLight::Followed);
        assert_eq!(light_of([old].into_iter()).unwrap(), SmokeLight::Fitted);
        assert_eq!(light_of([].into_iter()).unwrap(), SmokeLight::Fitted);
        let e = light_of([old, new].into_iter()).unwrap_err();
        assert!(
            e[0].code == "TWO_LIGHTS"
                && e[0].path == "new.metal"
                && e[0].message.contains("fitted")
                && e[0].message.contains("followed"),
            "{:?}",
            e[0]
        );
    }
    #[test]
    fn a_full_card_says_who_fills_it() {
        assert_eq!(held_lines("12, 40000\n345, 900\n[N/A], x\n"), [[12, 40000], [345, 900]]);
        let full = |m: &str| Diagnostic::error("GPU_FAILED", "texture", m);
        let held = Held { this_run: 900, others: 40000, card: 46068 };
        let told = explained(full("out of memory"), Some(&held)).message;
        assert!(told.contains("has 46068 MB, and other programs hold 40000"), "{told}");
        assert!(explained(full("out of memory"), None).message.contains("`gpu_mb`"));
        assert_eq!(explained(full("no such kernel"), Some(&held)).message, "no such kernel");
    }
    /// 240 frames of a camera at 120 a second, shown four times slower: a clip of 8 seconds.
    #[test]
    fn slow_motion_plays_slowly() {
        use stoked_core::time::Fps;
        let look: Look = serde_json::from_value(json!({"slow": 4})).unwrap();
        let clip = std::env::temp_dir().join(format!("stoked-slow-{}.mp4", std::process::id()));
        let grey = Spool::new(&std::env::temp_dir(), 64 * 64 * 3).unwrap();
        (0..240).for_each(|f| grey.put(f, &[90; 64 * 64 * 3]).unwrap());
        assert!(crate::take::encode(&clip, 64, 64, look.plays(Fps(120, 1)), &grey));
        let ask = ["-v", "error", "-show_entries", "stream=avg_frame_rate,duration", "-of", "csv=p=0"];
        let said = Command::new("ffprobe").args(ask).arg(&clip).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&said.stdout).trim(), "30/1,8.000000");
        fs::remove_file(&clip).unwrap();
        assert_eq!(Look::default().plays(Fps(24000, 1001)), Fps(24_000_000, 1_001_000));
    }
    /// From a Blender file to the warning of a preview.
    #[test]
    fn a_surface_that_shines_is_told() {
        program().expect("this test needs Blender");
        let dir = std::env::temp_dir().join(format!("stoked-shines-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let set = dir.join("set.blend");
        let bay = Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend");
        blender(
            &bay,
            r#"
import bpy, sys
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
for name, strength in (("lava", 2), ("rock", 0)):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"].inputs
    b["Emission Color"].default_value, b["Emission Strength"].default_value = (1, .3, .1, 1), strength
    me = bpy.data.meshes.new(name); me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)]); me.materials.append(m)
    S.collection.objects.link(bpy.data.objects.new(name, me))
S.frame_start, S.frame_end = 1, 1
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"#,
            &dir,
            &[set.display().to_string()],
        )
        .unwrap();
        let scene = Scene::parse(&fs::read_to_string(export(&set, &dir).unwrap()).unwrap()).unwrap();
        let told = unlit(&scene).unwrap();
        assert!(told.contains("a material: lava will"), "{told}");
        fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn a_sheet_shows_the_flash() {
        let mut small = vec![vec![10.0; 6]; 100];
        small[37][1] = 110.0;
        for s in &mut small[60..] {
            s.fill(40.0);
        }
        let picks = telling(&small, 6);
        assert_eq!((picks.len(), picks[0], picks[5]), (6, 0, 99));
        assert!(picks.contains(&37), "{picks:?}");
        assert!(picks.windows(2).all(|p| p[0] < p[1]), "{picks:?}");
        assert_eq!(telling(&small[..4], 6), [0, 1, 2, 3]);
    }
    #[test]
    fn a_set_being_baked_is_never_seen_half_written() {
        let dir = std::env::temp_dir().join(format!("stoked-bake-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (blend, baked) = (dir.join("set.blend"), dir.join("set.scene.json"));
        fs::write(&baked, "old").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&blend, "set").unwrap();
        // While the new one is written, another run still reads the old one whole.
        let made = bake(&blend, |to| {
            fs::write(to, "ne").unwrap();
            assert_eq!(fs::read_to_string(&baked).unwrap(), "old");
            fs::write(to, "new").unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!((made, fs::read_to_string(&baked).unwrap()), (baked.clone(), "new".to_string()));
        // Up to date: not made again.
        bake(&blend, |_| panic!("made twice")).unwrap();
        // A bake that fails leaves nothing behind and the old one in place.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&blend, "set 2").unwrap();
        assert!(
            bake(&blend, |to| {
                fs::write(to, "bro").unwrap();
                Err(fail("script", "stopped"))
            })
            .is_err()
        );
        assert_eq!(fs::read_to_string(&baked).unwrap(), "new");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }
}
