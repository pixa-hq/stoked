//! The program `stoked`: reads the command line and hands each command to its module. Nearly every command answers in
//! JSON; what goes wrong is told as diagnostics that say what could be done instead.
mod against;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod blender;
mod cache;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod calm;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod check;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod doctor;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod fall;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod finals;
mod guard;
mod label;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod matching;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod new;
mod probe;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod settings;
mod shoot;
mod spread;
mod take;
mod time;
use clap::{Args, Parser, Subcommand};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use stoked_core::{Diagnostic, Severity, scene::Scene, shot::Shot};
use take::{Store, Take};

type Res<T> = Result<T, Vec<Diagnostic>>;
pub(crate) fn io_err(p: &Path) -> impl Fn(std::io::Error) -> Vec<Diagnostic> + '_ {
    move |e| vec![Diagnostic::error("IO", p.display().to_string(), e.to_string())]
}

const START: &str = "To begin:
  stoked doctor                     is everything here?
  stoked new first --from wall      a folder with a shot that runs as it is
  stoked shoot first/first.json --frames 14,36,60,90 --out out/first
  stoked steps rigid                what can be set, with units and defaults

Sparks of grinders and saws have a file format and commands of their own, from `run` on. `stoked COMMAND --help` says more about each; docs/README.md is the way into the manual.";

#[derive(Parser)]
#[command(name = "stoked", version, about = "Simulated effects for film shots: text in, pictures out.", after_help = START)]
struct Cli {
    /// Folder for takes; sparks only.
    #[arg(long, global = true, default_value = ".stoked", hide = true)]
    store: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
pub(crate) struct Look {
    /// sketch (960x540), review (1920x1080) or final (3840x2160).
    #[arg(long, default_value = "sketch")]
    pub quality: String,
    /// `track`, `check`, a camera path, or several: `track,check`.
    #[arg(long, default_value = "track")]
    camera: String,
    /// auto takes the graphics card, or the processor if there is none; metal insists on the card, NVIDIA cards too;
    /// cpu is slow.
    #[arg(long, default_value = "auto", value_parser = ["auto", "metal", "cpu"])]
    pub device: String,
    /// Samples per pixel for spark light, overriding the preset. Set lighting gets four times as many.
    #[arg(long)]
    pub samples: Option<usize>,
    /// Bounces of indirect light.
    #[arg(long, default_value_t = 2)]
    pub bounces: usize,
}

#[derive(Subcommand)]
enum Cmd {
    /// Is everything here that Stoked needs: card, driver, compiler, OptiX, Blender, ffmpeg? Every fault comes with its
    /// cure.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Doctor {
        /// Do not build the ray tracing program ahead. It takes about a minute, once for this card, driver and version
        /// of Stoked; without it the first runs draw more slowly.
        #[arg(long)]
        quick: bool,
    },
    /// Make a folder with a shot that runs as it is, to change from there. Needs no footage.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(after_help = format!("Effects:\n{}\n\nExample:\n  stoked new hall --from wall --in shots\n\nFor sand, snow, cloth, sparks, a falling building or a rocket, copy a shot from the table in docs/start.md.", new::list()))]
    New {
        /// Name of the folder and the shot.
        name: String,
        /// The effect to begin with: wall, blast, fire or water.
        #[arg(long, value_name = "EFFECT")]
        from: String,
        /// Folder to make it in.
        #[arg(long = "in", value_name = "FOLDER", default_value = ".")]
        within: PathBuf,
    },
    /// Make `set.blend` again after a change to `build_set.py`, with the Blender that `stoked doctor` found.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(after_help = "Example:\n  stoked set hall")]
    Set {
        /// The folder of the shot, or a file in it.
        shot: PathBuf,
    },
    /// Simulate a shot and show it: pictures, a contact sheet, and without --frames a clip. With --final it is drawn in
    /// Blender.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Shoot {
        /// The shot, a .json file; or a gas program that names its set in `scene`.
        effect: PathBuf,
        /// Frames to render, e.g. `40,90,150-160`. Leave out for all of them.
        #[arg(long, value_delimiter = ',', value_parser = span)]
        frames: Vec<Span>,
        /// Folder for pictures, and with --final a Blender file holding the effect.
        #[arg(long, default_value = "out/shoot")]
        out: PathBuf,
        /// Double the cell size: about eight times less work, but gas then moves differently. To save time without
        /// that, use --percent and --frames.
        #[arg(long)]
        draft: bool,
        /// Render in Blender instead: slow, for finished shots.
        #[arg(long = "final")]
        last: bool,
        /// With --final: EXR files with every layer apart for compositing (docs/finals.md), not only the picture.
        #[arg(long, requires = "last")]
        layers: bool,
        /// With --final --layers: take the shimmer of leftover noise out of slow smoke, by averaging each frame of the
        /// effect with up to 4 on either side where nothing moves. Changes the pictures, not the EXR files.
        #[arg(long, requires = "layers")]
        calm: bool,
        /// With --final: draw no more than this many new frames, then stop. The same command again goes on from there;
        /// `left` in the answer says how many remain.
        #[arg(long, requires = "last")]
        at_most: Option<usize>,
        /// With --final: simulate and write final.blend with all it needs, and draw nothing. Any machine with Blender
        /// can draw the folder (docs/finals.md).
        #[arg(long, requires = "last")]
        prepare: bool,
        /// Look at every answer of a gas program for numbers that are none, in every step; without it only in the last
        /// step before each picture. Changes nothing, takes longer.
        #[arg(long)]
        check: bool,
        /// Default 16, or 64 with --final.
        #[arg(long)]
        samples: Option<usize>,
        /// Picture size, percent of the scene's.
        #[arg(long, default_value_t = 50)]
        percent: usize,
    },
    /// Every step and setting a shot can have, with unit, range, default and meaning.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(
        after_help = "Examples:\n  stoked steps\n  stoked steps rigid\n  stoked steps strength\n  stoked steps program     what a gas program sees and the functions it may use"
    )]
    Steps {
        /// A step, a group or a setting. Leave out for a list.
        name: Option<String>,
    },
    /// Run a shot only as far as its rigid step and tell how things fell, in meters and in pixels, or how far that is
    /// from points followed in film. No dust, no pictures: a round of tuning takes as long as the simulation alone.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(
        after_help = "Examples:\n  stoked fall shot.json --of '/Set/Roof*' --frames 40,60,80\n  stoked fall shot.json --points tracks.json\ntracks.json (docs/match.md, \"The fall, without pictures\"):\n  {\"points\": {\"corner\": {\"on\": \"/Set/Slab.10*\", \"film\": [[1, 838, 226], [110, 839, 240], [120, 840, 291]]}}}"
    )]
    Fall(fall::How),
    /// Is a shot still as it should be? Runs it as far as needed, without pictures, and holds its numbers against the
    /// limits in `checks.json` beside it. Names the first setting to try for each that fails, and things that cut into
    /// each other from the start.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Check(check::Ask),
    /// Look at real footage before making anything: shots, camera, what moves, what comes up, when and where, with a
    /// sheet of the key moments.
    #[command(
        after_help = "Examples:\n  stoked study film.mp4\n  stoked study film.mp4 --start 4.15 --seconds 7 --crop 0,270,720,720 --region roof=0.2,0.1,0.4,0.1"
    )]
    Study {
        /// The footage: a video or a folder of numbered pictures.
        footage: String,
        #[command(flatten)]
        how: against::Watch,
    },
    /// Match a Blender set to real footage: camera, clean plate, light, and a check in pixels.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(subcommand)]
    Match(matching::Match),
    /// Compare a rendered clip with real footage: what differs, when, where and by how much. Or two takes, particle by
    /// particle.
    #[command(
        after_help = "Examples:\n  stoked compare out/shot/clip.mp4 film.mp4\n  stoked compare out/shot film.mp4 --start 4.15 --crop 0,270,720,720 --region roof=0.2,0.1,0.4,0.1\n  stoked compare t1 t2"
    )]
    Compare {
        /// The render: a video or a folder of numbered pictures. Or a take.
        a: String,
        /// The footage. Or another take.
        b: String,
        #[command(flatten)]
        how: against::How,
    },
    /// Film and render side by side: `pairs` as a sheet of pictures, `curves` and `motion` in numbers, for any frames and
    /// any part of the picture.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[command(
        after_help = "Examples:\n  stoked side pairs film.mp4 out/shot sheet.png --frames 6,12,20 --crop 0.2,0.3,0.4,0.4\n  stoked side curves film.mp4 out/shot/clip.mp4 --frames 1-60\n  stoked side motion film.mp4 out/shot/clip.mp4 --frames 60-200\n`stoked side pairs --help` tells all options."
    )]
    Side {
        /// pairs, curves or motion, then the film and the render.
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        what: Vec<String>,
    },
    /// How softly a cloud ends: the width of its rim in pixels, in a film frame and in renders of the same view.
    #[command(
        after_help = "Examples:\n  stoked rim film.png render.png --box 0.33,0.18,0.52,0.52 --from top\n  stoked rim film.png render.png --box 0.2,0.57,0.37,0.32 --from left --cell-px 2"
    )]
    Rim {
        /// Pictures of the same size, the film first.
        #[arg(required = true)]
        pictures: Vec<PathBuf>,
        #[command(flatten)]
        how: against::Edge,
    },
    /// List objects, cameras, lights and frame range of a set, as Stoked sees it: the `.scene.json` file that `shoot`
    /// writes beside the .blend.
    Inspect { scene: PathBuf },
    /// For debugging: put an instrument on any command that uses the card. Answers in a few lines, with the next
    /// question to ask.
    Probe(probe::Ask),
    /// For debugging: the same shot or test many times, each with the last digit rounded otherwise. How far apart do
    /// equal runs end, and where do they part? Ask this before you call a difference between two runs a finding, or a
    /// change a cure.
    Spread(spread::Ask),
    /// One run of `spread`.
    #[command(hide = true)]
    Record(spread::Record),
    /// Sparks: what can be set, and what a program for each particle sees. RIG is builtin/sparks@1.
    Describe { rig: String },
    /// Sparks: solve a shot and keep it as a take, which never changes.
    Run {
        shot: PathBuf,
        /// Name for the new take, e.g. `--as t1`.
        #[arg(long = "as", visible_alias = "name")]
        alias: String,
    },
    /// Sparks: make a new take from an old one with some things changed. The old one stays.
    #[command(
        after_help = "Examples:\n  stoked patch t1 --as t2 --set /effects/sparks/cone_deg=20 --set /effects/sparks/life_s='[0.1,0.5]'\n  stoked patch t1 --as t2 --set /effects/sparks/program=@burst.json\n  stoked patch t2 --as t3 --thin sparks:1041:0.5"
    )]
    Patch {
        take: String,
        /// `/path=value`. The value is JSON, a bare string, or `@file.json`. Repeatable.
        #[arg(long)]
        set: Vec<String>,
        /// `effect:from_frame:fraction`, or `*` for all effects together. Removes exactly floor(N * fraction) of the
        /// sparks born from that frame.
        #[arg(long)]
        thin: Vec<String>,
        /// Name for the new take.
        #[arg(long = "as", visible_alias = "name")]
        alias: String,
    },
    /// Sparks: draw takes as a clip with a contact sheet, or stills with `--frames`. This is also their final:
    /// --quality final is 3840x2160.
    #[command(
        after_help = "Several takes or cameras make one A/B sheet, a row each:\n  stoked review t1 t2 --camera track,check --frames 1014,1022,1050"
    )]
    Review {
        #[arg(required = true)]
        takes: Vec<String>,
        /// Still frames, e.g. `1014,1022,1050`. Leave out for a full clip.
        #[arg(long, value_delimiter = ',')]
        frames: Vec<i32>,
        #[command(flatten)]
        look: Look,
        /// Output folder; each take gets a subfolder.
        #[arg(long, default_value = "out")]
        out: PathBuf,
    },
    /// Sparks: solve a take again and check that it is what was kept.
    Verify { take: String },
    /// Sparks: write a take as a USD layer with points, streaks and stable IDs.
    Export {
        take: String,
        #[arg(long, default_value = "out")]
        out: PathBuf,
    },
    /// Sparks: make a built-in example from start to end.
    Demo {
        #[arg(value_parser = ["grinder"])]
        name: String,
        #[command(flatten)]
        look: Look,
        #[arg(long, default_value = "out/grinder")]
        out: PathBuf,
    },
}

/// The answer. Who has read enough, as `| head` does, may leave: that is no fault.
fn say(text: &str) {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    if let Err(e) = out.write_all(text.as_bytes()).and_then(|()| out.flush())
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        eprintln!("cannot write the answer: {e}");
        std::process::exit(1);
    }
}

fn main() {
    let cli = Cli::parse();
    guard::watch();
    // Its answer is lines to read, not JSON.
    if let Cmd::Probe(a) = &cli.cmd {
        if let Err(d) = probe::run(a) {
            for x in &d {
                eprintln!("{x}");
            }
            std::process::exit(1);
        }
        return;
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Cmd::Check(a) = &cli.cmd {
        std::process::exit(match check::run(a) {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(d) => {
                for x in &d {
                    eprintln!("{x}");
                }
                2
            }
        });
    }
    if let Some(Err(d)) = match &cli.cmd {
        Cmd::Spread(a) => Some(spread::run(a)),
        Cmd::Record(a) => Some(spread::record(a)),
        _ => None,
    } {
        for x in &d {
            eprintln!("{x}");
        }
        std::process::exit(1);
    }
    if matches!(cli.cmd, Cmd::Spread(_) | Cmd::Record(_)) {
        return;
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Cmd::Steps { name } = &cli.cmd {
        match settings::told(name.as_deref()) {
            Ok(t) => say(&t),
            Err(d) => {
                for x in &d {
                    eprintln!("{x}");
                }
                std::process::exit(1);
            }
        }
        return;
    }
    // Speaks for itself, in tables.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Cmd::Side { what } = &cli.cmd {
        match blender::python() {
            Ok(python) => {
                let ended = std::process::Command::new(&python)
                    .args(["-I", "-c", include_str!("../../skills/rea-vfx/side.py")])
                    .args(what)
                    .status();
                std::process::exit(ended.ok().and_then(|s| s.code()).unwrap_or(1));
            }
            Err(d) => {
                for x in &d {
                    eprintln!("{x}");
                }
                std::process::exit(1);
            }
        }
    }
    match run(cli) {
        Ok(v) => {
            say(&(compact(&v, 0) + "\n"));
            if v["state"] == "not ready" {
                std::process::exit(1);
            }
        }
        Err(d) => {
            for x in &d {
                eprintln!("{x}");
            }
            say(&(serde_json::to_string_pretty(&json!({"state": "failed", "diagnostics": d})).unwrap() + "\n"));
            std::process::exit(1);
        }
    }
}

const FIRST: [&str; 8] = ["warnings", "streams", "careful", "differences", "mean_miss_px", "worst", "frames", "points"];
/// Valid JSON that keeps anything short on one line, so replies stay readable and small.
fn compact(v: &Value, depth: usize) -> String {
    let flat = v.to_string();
    if flat.len() + depth * 2 <= 150 {
        return flat;
    }
    let (pad, end) = ("  ".repeat(depth + 1), "  ".repeat(depth));
    match v {
        Value::Array(a) => format!(
            "[\n{}\n{end}]",
            a.iter().map(|x| format!("{pad}{}", compact(x, depth + 1))).collect::<Vec<_>>().join(",\n")
        ),
        // What should be read first comes first; the rest by name.
        Value::Object(m) => format!(
            "{{\n{}\n{end}}}",
            {
                let mut all: Vec<_> = m.iter().collect();
                if depth == 0 {
                    all.sort_by_key(|x| FIRST.iter().position(|k| k == x.0).unwrap_or(FIRST.len()));
                }
                all
            }
            .into_iter()
            .map(|(k, x)| format!("{pad}{}: {}", Value::from(k.as_str()), compact(x, depth + 1)))
            .collect::<Vec<_>>()
            .join(",\n")
        ),
        _ => flat,
    }
}

fn set_path(doc: &mut Value, spec: &str) -> Res<()> {
    let bad = |m: String| vec![Diagnostic::error("BAD_EDIT", spec, m)];
    let (path, text) = spec.split_once('=').ok_or_else(|| bad("expected /path=value".into()))?;
    let file;
    let text = match text.strip_prefix('@') {
        Some(p) => {
            file = std::fs::read_to_string(p).map_err(io_err(Path::new(p)))?;
            &file
        }
        None => text,
    };
    let value: Value = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()));
    let (parent, key) = path.rsplit_once('/').ok_or_else(|| bad("path must start with /".into()))?;
    // `program` and `offset_frames` are optional maps, so create them on first use.
    if doc.pointer(parent).is_none()
        && let Some((up, k)) = parent.rsplit_once('/')
        && let Some(Value::Object(m)) = doc.pointer_mut(up)
    {
        m.insert(k.into(), json!({}));
    }
    let key = key.replace("~1", "/");
    match doc.pointer_mut(parent) {
        Some(Value::Object(m)) => {
            m.insert(key, value);
            Ok(())
        }
        Some(Value::Array(a)) => {
            let n = a.len();
            *key.parse::<usize>()
                .ok()
                .and_then(|i| a.get_mut(i))
                .ok_or_else(|| bad(format!("index must be below {n}")))? = value;
            Ok(())
        }
        _ => Err(bad(format!("'{parent}' does not exist"))),
    }
}

fn patch(store: &Store, from: &str, set: &[String], thin: &[String], alias: &str) -> Res<Take> {
    let base = store.load(from)?;
    let mut doc = serde_json::to_value(&base.shot).unwrap();
    for s in set {
        set_path(&mut doc, s)?;
    }
    let mut shot = Shot::parse(&doc.to_string())?;
    for t in thin {
        let bad = || vec![Diagnostic::error("BAD_EDIT", t, "expected effect:from_frame:fraction")];
        let p: Vec<_> = t.split(':').collect();
        let [name, frame, fraction] = p[..] else { return Err(bad()) };
        let names: Vec<String> = shot.effects.keys().cloned().collect();
        let list = if name == "*" {
            &mut shot.thin
        } else {
            &mut shot
                .effects
                .get_mut(name)
                .ok_or_else(|| {
                    vec![
                        Diagnostic::error("UNKNOWN_EFFECT", t, format!("no effect '{name}'"))
                            .with(names.into_iter().chain(["*".into()])),
                    ]
                })?
                .thin
        };
        list.push(stoked_core::shot::Thin {
            born_from_frame: frame.parse().map_err(|_| bad())?,
            remove_fraction: fraction.parse().map_err(|_| bad())?,
        });
    }
    let shot = Shot::parse(&serde_json::to_string(&shot).unwrap())?;
    store.solve(shot, &base.scene_text, Some(base.id), alias)
}

fn review(store: &Store, takes: &[String], frames: &[i32], look: &Look, out: &Path) -> Res<Value> {
    let cameras: Vec<&str> = look.camera.split(',').collect();
    let solo = takes.len() * cameras.len() == 1;
    let (mut views, mut cells, mut size) = (vec![], vec![], (0, 0, 0));
    for name in takes {
        let take = store.load(name)?;
        for camera in &cameras {
            let (mut v, strip) = take.review(store, look, camera, frames, &out.join(name), name, solo)?;
            v["take"] = json!(name);
            v["camera"] = json!(camera);
            size = (strip.width, strip.height, strip.cells.len());
            cells.extend(strip.cells);
            views.push(v);
        }
    }
    if solo {
        return Ok(views.remove(0));
    }
    let path =
        out.join(format!("compare-{}-{}-{}.png", takes.join("-"), cameras.join("-").replace('/', "_"), look.quality));
    take::sheet(&path, &cells, size.0, size.1, size.2)?;
    Ok(json!({"sheet": path, "rows": "one per take and camera, in order", "views": views}))
}

/// Is this the format of `run`?
fn sparks(file: &Path) -> bool {
    std::fs::read_to_string(file)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .is_some_and(|v| v["format"] == stoked_core::shot::FORMAT)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
/// A shot that is not there, or a folder: name the shots that were probably meant.
fn there(file: &Path) -> Res<()> {
    if file.is_file() {
        return Ok(());
    }
    let (dir, whole) = if file.is_dir() {
        (file, true)
    } else {
        (file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")), false)
    };
    let mut near: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|e| e == "json" || e == "metal") && !p.to_string_lossy().ends_with(".scene.json")
        })
        .map(|p| p.strip_prefix("./").unwrap_or(&p).display().to_string())
        .collect();
    near.sort_by_key(|p| (p.ends_with(".metal"), p.clone()));
    let name = file.display().to_string();
    let why = if whole {
        "this is a folder; name the shot in it, a .json file".to_string()
    } else if !dir.is_dir() {
        format!("there is no folder {}; `stoked new` makes one with a shot", dir.display())
    } else {
        format!("there is no such file{}", stoked_core::diag::perhaps(&name, near.iter().map(|s| s.as_str())))
    };
    Err(vec![Diagnostic::error(
        "NO_SHOT",
        name,
        if near.is_empty() || !dir.is_dir() { why } else { format!("{why}\nThere: {}", near.join(", ")) },
    )])
}

type Span = std::ops::RangeInclusive<i32>;
/// One frame, or `from-to`.
fn span(s: &str) -> Result<Span, String> {
    let whole = |s: &str| s.trim().parse::<i32>().map_err(|e| format!("'{s}': {e}; write frames as 40,90,150-160"));
    match s.get(1..).and_then(|r| r.find('-')) {
        Some(i) => {
            let (a, b) = (whole(&s[..i + 1])?, whole(&s[i + 2..])?);
            if a <= b { Ok(a..=b) } else { Err(format!("'{s}' runs backwards")) }
        }
        None => whole(s).map(|f| f..=f),
    }
}

/// What a scene holds, in short.
fn inspect(scene: &Path) -> Res<Value> {
    let s = Scene::parse(&std::fs::read_to_string(scene).map_err(io_err(scene))?).map_err(|d| vec![d])?;
    Ok(json!({"frames": s.frames, "fps": s.fps, "units": "m, Z up", "turned": s.turned,
        "animated": s.objects.iter().filter(|o| o.poses.len() > 1).map(|o| json!({"path": o.path, "triangles": o.triangles.len(), "spin_rev_per_s": o.spin.map(|x| x.rev_per_s), "material": o.material})).collect::<Vec<_>>(),
        "static": s.objects.iter().filter(|o| o.poses.len() == 1).map(|o| &*o.path).collect::<Vec<_>>().join(" "),
        "cameras": s.cameras.iter().map(|c| &c.path).collect::<Vec<_>>(), "lights": s.lights.iter().map(|c| &c.path).collect::<Vec<_>>()}))
}
/// Solves a shot of sparks and keeps it as a take.
fn run_shot(store: &Store, shot: &Path, alias: &str) -> Res<Value> {
    let text = std::fs::read_to_string(shot).map_err(io_err(shot))?;
    let parsed = Shot::parse(&text)?;
    let scene = shot.parent().unwrap_or(Path::new(".")).join(&parsed.scene);
    let mut text = std::fs::read_to_string(&scene).map_err(io_err(&scene))?;
    // Takes are kept elsewhere, so they hold the full path of footage that the scene names from its own folder.
    let mut found = Scene::parse(&text).map_err(|d| vec![d])?;
    let named = found.plate.clone().map(|p| p.image);
    found
        .find_footage(std::path::absolute(&scene).map_err(io_err(&scene))?.parent().unwrap(), &[])
        .map_err(|d| vec![d])?;
    if let (Some(old), Some(new)) = (named, found.plate.map(|p| p.image)) {
        let quoted = |p: &Path| serde_json::to_string(p).unwrap();
        text = text.replacen(&quoted(&old), &quoted(&new), 1);
    }
    Ok(store.solve(parsed, &text, None, alias)?.summary())
}
/// The grinder from first take to second retake, each checked and drawn: what a supervisor's two notes come to.
fn demo(store: &Store, look: &Look, out: &Path) -> Res<Value> {
    let shot = Shot::parse(include_str!("../../shots/grinder/shot.json"))?;
    let a = store.solve(shot, include_str!("../../shots/grinder/scene.json"), None, "a")?;
    // Note 1: swing the fan toward camera and touch down four frames later.
    let b = patch(
        store,
        "a",
        &[
            "/effects/sparks/yaw_deg=-24".into(),
            "/effects/sparks/lift_deg=16".into(),
            "/offset_frames/~1Set~1Grinder=4".into(),
            "/effects/sparks/birth_windows=[[1017,1040,2800],[1041,1068,2001]]".into(),
        ],
        &[],
        "b",
    )?;
    // Note 2: halve the late sparks, keep every survivor.
    let c = patch(store, "b", &[], &["sparks:1041:0.5".into()], "c")?;
    let mut takes = vec![];
    for (n, t) in [("a", &a), ("b", &b), ("c", &c)] {
        takes.push(json!({"name": n, "take": t.summary(), "verify": t.verify()?, "review": t.review(store, look, &look.camera, &[], &out.join(n), n, true)?.0, "export": t.export(&out.join(n))?}));
    }
    let diff = b.compare(&c);
    if ["sparks", "forks"].iter().any(|k| diff[k]["changed"] != 0 || diff[k]["added"] != 0) {
        return Err(vec![Diagnostic {
            severity: Severity::Error,
            ..Diagnostic::error("RETAKE_DRIFT", "c", diff.to_string())
        }]);
    }
    Ok(json!({"state": "done", "takes": takes, "thinning": diff}))
}

fn run(cli: Cli) -> Res<Value> {
    let store = Store(cli.store);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    match &cli.cmd {
        Cmd::Shoot { effect, .. } => there(effect)?,
        Cmd::Fall(how) => there(&how.shot)?,
        _ => (),
    }
    Ok(match cli.cmd {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Doctor { quick } => doctor::run(quick),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::New { name, from, within } => new::new(&name, &from, &within)?,
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Set { shot } => new::again(&shot)?,
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Steps { .. } | Cmd::Check(_) | Cmd::Side { .. } => unreachable!("answered in main"),
        Cmd::Inspect { scene } => inspect(&scene)?,
        Cmd::Describe { rig } => {
            if !rig.starts_with("builtin/sparks") {
                return Err(vec![Diagnostic::error("UNKNOWN_RIG", &rig, "no such rig").with(["builtin/sparks@1"])]);
            }
            serde_json::from_str(include_str!("sparks.json")).unwrap()
        }
        Cmd::Run { shot, alias } => run_shot(&store, &shot, &alias)?,
        Cmd::Patch { take, set, thin, alias } => {
            let t = patch(&store, &take, &set, &thin, &alias)?;
            json!({"take": t.summary(), "against_parent": store.load(&take)?.compare(&t)})
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Shoot { effect, .. } if sparks(&effect) => {
            return Err(vec![Diagnostic::error(
                "SPARKS",
                effect.display().to_string(),
                format!(
                    "this is a sparks shot, which has commands of its own: `stoked run {} --as a`, then `stoked review a --quality review`",
                    effect.display()
                ),
            )]);
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Shoot { effect, frames, out, draft, last, layers, calm, at_most, prepare, check, samples, percent } => {
            shoot::shoot(
                &effect,
                &frames.into_iter().flatten().collect::<Vec<_>>(),
                &out,
                &shoot::Way {
                    check,
                    draft,
                    last,
                    layers,
                    calm,
                    most: at_most.unwrap_or(usize::MAX),
                    prepare,
                    samples: samples.unwrap_or(if last { 64 } else { 16 }),
                    percent,
                },
            )
            .map_err(shoot::who_has_it)?
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Fall(how) => fall::run(&how)?,
        Cmd::Compare { a, b, how } if [&a, &b].iter().any(|p| Path::new(p).exists() || p.contains(['/', '.'])) => {
            against::footage(&a, &b, &how)?
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        Cmd::Match(what) => matching::run(what)?,
        Cmd::Rim { pictures, how } => against::rim(&pictures, &how)?,
        Cmd::Study { footage, how } => against::study(&footage, &how)?,
        Cmd::Compare { a, b, .. } => store.load(&a)?.compare(&store.load(&b)?),
        Cmd::Probe(_) | Cmd::Spread(_) | Cmd::Record(_) => unreachable!("answered in main"),
        Cmd::Verify { take } => store.load(&take)?.verify()?,
        Cmd::Review { takes, frames, look, out } => review(&store, &takes, &frames, &look, &out)?,
        Cmd::Export { take, out } => store.load(&take)?.export(&out.join(&take))?,
        Cmd::Demo { look, out, .. } => demo(&store, &look, &out)?,
    })
}
