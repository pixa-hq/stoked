//! `stoked spread`: the same shot or command many times, each with another rounding of the last digit, and what that
//! does to the outcome. One run is one draw: a number of it says little until the range is known. See
//! docs/instruments.md.
use crate::{Res, io_err};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
};
use stoked_core::Diagnostic;

const NEXT: &str = "Examples:\n  stoked spread shots/collapse/collapse.json --last 1040 --seeds 8 --as before\n  stoked spread shots/collapse/collapse.json --last 1040 --seeds 8 --as after --against before --must 'touch:most > 0 && len <= most'\n  stoked spread --watch 'stands ([0-9.]+)' --seeds 8 -- cargo test --release volume_is_kept -- --nocapture\nHow to read the answer: docs/instruments.md";
#[derive(clap::Args)]
#[command(after_help = NEXT)]
pub struct Ask {
    /// A shot with any kinds of steps. Leave out to run a command, given after `--`.
    shot: Option<PathBuf>,
    /// Stop the shot after this frame; it should be past the event you ask about.
    #[arg(long)]
    last: Option<i32>,
    /// How many runs. 8 show a range, 16 begin to show groups.
    #[arg(long, default_value_t = 8)]
    seeds: usize,
    /// For a shot: only numbers whose name holds this, `breaks`. For a command: a pattern with one group in brackets,
    /// whose last match is the number.
    #[arg(long)]
    watch: Option<String>,
    /// Keep the runs under this name, to go on with more seeds or to compare later.
    #[arg(long = "as", default_value = "last")]
    name: String,
    /// Another set, by its name: where do the two differ?
    #[arg(long)]
    against: Option<String>,
    /// A number from elsewhere, another card or a film: `breaks=8143`. Repeatable.
    #[arg(long)]
    other: Vec<String>,
    /// As for `stoked probe`: the program that runs a kernel must hold this text or option, or the run stops. Put it
    /// on every variant.
    #[arg(long)]
    must: Vec<String>,
    /// For a shot: leave out what takes long and is not asked about, `gas` or `water`. Repeatable.
    #[arg(long, value_parser = ["gas", "water"])]
    skip: Vec<String>,
    /// How many runs at a time.
    #[arg(long, default_value_t = 1)]
    lanes: usize,
    /// Put before the command of every single run, such as the queue of a shared machine: `--by 'python3 slot.py
    /// --name me --'`.
    #[arg(long, allow_hyphen_values = true)]
    by: Option<String>,
    /// Where sets are kept.
    #[arg(long, default_value = "out/spread")]
    out: PathBuf,
    #[arg(last = true)]
    command: Vec<String>,
}
#[derive(Serialize, Deserialize, Default, Clone)]
pub struct Run {
    pub seed: usize,
    /// The compiled program behind each kernel.
    pub marks: BTreeMap<String, String>,
    pub frames: Vec<i32>,
    /// By name, a value for each of `frames`.
    #[serde(deserialize_with = "with_gaps")]
    pub numbers: BTreeMap<String, Vec<f64>>,
    /// What each step says of itself, as in the answer of `stoked shoot`, and its warnings; for `stoked check`.
    #[serde(default)]
    pub report: serde_json::Value,
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Kinds that are in the shot and were not run.
    #[serde(default)]
    pub skipped: Vec<String>,
    /// By kind of thing, then for each frame how many stand in each block of space.
    pub blocks: BTreeMap<String, Vec<BTreeMap<String, f64>>>,
    pub block: f64,
}
/// JSON has no word for what is not a number and writes null.
fn with_gaps<'a, D: serde::Deserializer<'a>>(d: D) -> Result<BTreeMap<String, Vec<f64>>, D::Error> {
    Ok(BTreeMap::<String, Vec<Option<f64>>>::deserialize(d)?
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect()))
        .collect())
}
/// What one run comes to: the highest a `fastest` ever was, and all else at the end.
pub fn end(r: &Run, k: &str) -> Option<f64> {
    let v = r.numbers.get(k)?;
    if k.ends_with("fastest") {
        v.iter().copied().reduce(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) })
    } else {
        v.last().copied()
    }
}
#[derive(Serialize, Deserialize, Default)]
struct Set {
    what: String,
    runs: Vec<Run>,
}

/// What a shot made, as numbers: by frame, and by block of space.
#[derive(clap::Args)]
pub struct Record {
    shot: PathBuf,
    last: i32,
    out: PathBuf,
    /// Leave out what takes long: gas, water.
    #[arg(long)]
    skip: Vec<String>,
}
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn record(a: &Record) -> Res<()> {
    use stoked_core::scene::Scene;
    use stoked_rigs::{
        gas,
        steps::{Shot, Step},
        water,
    };
    let one = |d: Diagnostic| vec![d];
    let shot = Shot::load(&a.shot).map_err(one)?;
    let baked = a.shot.with_file_name(&shot.scene).with_extension("scene.json");
    let mut scene = Scene::parse(&std::fs::read_to_string(&baked).map_err(io_err(&baked))?).map_err(one)?;
    let from = scene.frames[0];
    if a.last <= from || a.last > scene.frames[1] {
        return Err(vec![Diagnostic::error(
            "BAD_FRAME",
            "--last",
            format!("the scene has frames {from} to {}", scene.frames[1]),
        )]);
    }
    let checks = crate::check::Checks::beside(&a.shot)?;
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let fps = f64::from(scene.fps.0) / f64::from(scene.fps.1);
    let made = shot.run(&mut scene, a.last).map_err(one)?;
    let (mut more, mut gases) = (vec![], serde_json::Map::new());
    // Pieces that stand where they stood have one pose, and count all the same.
    let broken: std::collections::HashSet<&str> = made.numbers.values().flatten().map(|x| x.0.as_str()).collect();
    let piece = |path: &str| {
        path.rsplit_once('/').is_some_and(|(whole, n)| broken.contains(whole) && n.bytes().all(|b| b.is_ascii_digit()))
    };
    // Blocks an eighth of what moves is wide, the same for every run: from where things stand at the start.
    let moving: Vec<usize> = (0..scene.objects.len())
        .filter(|i| {
            scene.objects[*i].poses.len() > 1 || !scene.objects[*i].shapes.is_empty() || piece(&scene.objects[*i].path)
        })
        .collect();
    for i in if moving.is_empty() { (0..scene.objects.len()).collect() } else { moving.clone() } {
        let o = &scene.objects[i];
        for p in o.points.iter().map(|p| o.poses[0].point(*p)) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let block = ((0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max).clamp(0.1, 1000.0) / 8.0 * 10.0).ceil() / 10.0;
    let every = ((a.last - from) / 60).max(1);
    let mut frames: Vec<i32> = (from..=a.last).filter(|f| (a.last - f) % every == 0).collect();
    // And those that the shot's checks ask for.
    for f in checks.iter().flat_map(|c| c.frames()).filter(|f| *f <= a.last) {
        if f < from {
            return Err(vec![Diagnostic::error(
                "BAD_FRAME",
                f.to_string(),
                format!("checks.json asks for it, but the scene starts at frame {from}"),
            )]);
        }
        frames.push(f);
    }
    frames.sort_unstable();
    frames.dedup();
    let mut out = Run { frames: frames.clone(), block, warnings: made.warnings.clone(), ..Run::default() };
    let mut report: serde_json::Map<String, serde_json::Value> = made.report.clone().into_iter().collect();
    let skip = |kind: &str| a.skip.iter().any(|s| s == kind);
    let mut put = |kind: &str, what: Vec<([f64; 3], f64)>, fast: Option<f64>, count: bool| {
        let mut b = BTreeMap::new();
        let (mut sum, mut high) = (0.0, 0.0);
        for (p, w) in &what {
            *b.entry(format!(
                "{:.0},{:.0},{:.0}",
                (p[0] / block).floor(),
                (p[1] / block).floor(),
                (p[2] / block).floor()
            ))
            .or_insert(0.0) += w;
            sum += w;
            high += w * p[2];
        }
        out.blocks.entry(kind.into()).or_default().push(b);
        let mut n = |k: &str, x: f64| out.numbers.entry(format!("{kind} {k}")).or_default().push(x);
        n("height", if sum > 0.0 { high / sum } else { 0.0 });
        if count {
            n("amount", sum);
        }
        if let Some(f) = fast {
            n("fastest", f);
        }
    };
    let mut moved = vec![];
    let far = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
    let rigid: Vec<usize> = moving.iter().copied().filter(|i| scene.objects[*i].shapes.is_empty()).collect();
    let soft: Vec<usize> = moving.iter().copied().filter(|i| !scene.objects[*i].shapes.is_empty()).collect();
    for f in &frames {
        let k = (f - from) as usize;
        if !rigid.is_empty() {
            let at = |i: usize, k: usize| {
                let o = &scene.objects[i];
                let m =
                    o.points.iter().fold([0.0; 3], |s, p| std::array::from_fn(|j| s[j] + p[j] / o.points.len() as f64));
                o.poses[k.min(o.poses.len() - 1)].point(m.into()).to_array()
            };
            let all: Vec<_> = rigid
                .iter()
                .map(|i| (at(*i, k), at(*i, k.saturating_sub(1))))
                .filter(|p| p.0[2] > lo[2] - 500.0 && p.1[2] > lo[2] - 500.0)
                .collect();
            put(
                "pieces",
                all.iter().map(|p| (p.0, 1.0)).collect(),
                Some(all.iter().map(|p| far(p.0, p.1) * fps).fold(0.0, f64::max)),
                true,
            );
            moved.push(rigid.iter().filter(|i| far(at(**i, k), at(**i, 0)) > 0.05).count() as f64);
        }
        if !soft.is_empty() {
            let at = |k: usize| {
                soft.iter()
                    .flat_map(|i| {
                        let o = &scene.objects[*i];
                        o.shapes[k.min(o.shapes.len() - 1)].iter().map(|p| p.map(f64::from))
                    })
                    .collect::<Vec<[f64; 3]>>()
            };
            let (now, old) = (at(k), at(k.saturating_sub(1)));
            put(
                "cloth",
                now.iter().map(|p| (*p, 1.0)).collect(),
                Some(now.iter().zip(&old).map(|p| far(*p.0, *p.1) * fps).fold(0.0, f64::max)),
                false,
            );
        }
        if !made.events.is_empty() {
            let breaks = made
                .events
                .iter()
                .filter(|e| e.frame <= *f && e.energy == 0.0 && e.what.bond != u32::MAX)
                .map(|e| (e.what.p.map(f64::from), 1.0))
                .collect();
            put("breaks", breaks, None, true);
        }
        for p in made.piles.iter().filter(|p| (p.first..=p.last).contains(f)) {
            let g = p.live(*f).map_err(one)?;
            put(
                "grains",
                g.iter()
                    .map(|g| (std::array::from_fn(|j| p.min[j] + f64::from(g.p[j]) / 65535.0 * p.size[j]), 1.0))
                    .collect(),
                None,
                true,
            );
        }
    }
    // Thin water: cubic meters in the part that is drawn, and square meters of ground that it has wetted.
    let mut thin: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for f in &frames {
        let all: Vec<[f64; 2]> = made.floods.iter().filter_map(|w| w.amount(*f)).collect();
        if !all.is_empty() {
            for (k, name) in ["sheet amount", "sheet wet"].into_iter().enumerate() {
                thin.entry(name.into()).or_default().push(all.iter().map(|x| x[k]).sum());
            }
        }
    }
    for s in shot.steps.values() {
        let Step::Gas { program, controls } = s else { continue };
        if skip("gas") {
            continue;
        }
        let e = gas::Effect::load(&a.shot.with_file_name(program)).and_then(|e| e.with(controls)).map_err(one)?;
        let mut run = gas::Run::new(&scene, &made, &e).map_err(one)?;
        let name = format!("gas {program}");
        for f in run.first()..=a.last {
            let show = frames.contains(&f);
            if let Some(p) = run.at(f, show).map_err(one)?.filter(|_| show) {
                let (g, wind) = run.wind();
                let r = (p.cells.len() as f64 / g.cells() as f64).cbrt().round() as usize;
                let g = stoked_sim::gas::Grid { n: g.n.map(|n| n * r), h: g.h / r as f64, origin: g.origin };
                let what = p
                    .cells
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c[0].to_f32() > 0.0)
                    .map(|(i, c)| {
                        let c3 = [i % g.n[0], i / g.n[0] % g.n[1], i / g.n[0] / g.n[1]];
                        (
                            std::array::from_fn(|k| g.origin[k] + (c3[k] as f64 + 0.5) * g.h),
                            f64::from(c[0].to_f32()) * g.h.powi(3),
                        )
                    })
                    .collect();
                let wind = wind
                    .iter()
                    .map(|w| w[..3].iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
                    .fold(0.0, f64::max);
                put(&name, what, Some(wind), true);
            } else if show {
                put(&name, vec![], Some(0.0), true);
            }
        }
        let told = crate::shoot::ends(std::slice::from_ref(&run));
        more.extend(crate::shoot::doubts(&serde_json::json!({"gas": told})));
        gases.insert(program.clone(), told[0].clone());
    }
    for b in made.basins.iter().filter(|_| !skip("water")) {
        let mut run = water::Run::new(&scene, b).map_err(one)?;
        let g = run.water.grid;
        for f in from..=a.last {
            run.at(f, false).map_err(one)?;
            if !frames.contains(&f) {
                continue;
            }
            let (x, v) = run.water.particles();
            put(
                "water",
                x.iter().map(|x| (std::array::from_fn(|k| g.origin[k] + f64::from(x.x[k]) * g.h), 1.0)).collect(),
                Some(
                    v.iter().map(|v| v.v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max),
                ),
                true,
            );
        }
        report.insert("water".into(), crate::shoot::wet_report(&run));
        more.extend(run.warnings().into_iter().map(|d| d.message));
    }
    if !gases.is_empty() {
        report.insert("gas".into(), gases.into());
    }
    if !moved.is_empty() {
        out.numbers.insert("pieces moved".into(), moved);
    }
    out.numbers.extend(thin);
    out.warnings.extend(more);
    if skip("gas") && shot.steps.values().any(|s| matches!(s, Step::Gas { .. })) {
        out.skipped.push("gas".into());
    }
    if skip("water") && !made.basins.is_empty() {
        out.skipped.push("water".into());
    }
    if let Some(p) = checks.as_ref().and_then(|c| c.points()) {
        let folder = a.out.with_extension("fall");
        let mut film =
            crate::fall::run(&crate::fall::How::against(&a.shot, a.shot.with_file_name(p), a.last, &folder))?;
        let _ = std::fs::remove_dir_all(&folder);
        // The steps are told already.
        if let Some(m) = film.as_object_mut() {
            for k in ["steps", "file", "warnings", "units", "frames", "seconds"] {
                m.remove(k);
            }
        }
        report.insert("film".into(), film);
    }
    out.report = report.into();
    std::fs::write(&a.out, serde_json::to_string(&out).unwrap()).map_err(io_err(&a.out))
}

fn seed_run(a: &Ask, seed: usize, folder: &Path) -> Res<Run> {
    let fail = |m: String| vec![Diagnostic::error("SPREAD", format!("seed {seed}"), m)];
    let (cache, told, kept) = (
        folder.join(format!("cache{seed}")),
        folder.join(format!("marks{seed}.txt")),
        folder.join(format!("run{seed}.json")),
    );
    let _ = std::fs::remove_dir_all(&cache);
    let me = std::env::current_exe().map_err(io_err(folder))?;
    let mut c = match &a.shot {
        Some(s) => {
            let mut c = Command::new(me);
            c.arg("record").arg(s).arg(a.last.unwrap().to_string()).arg(&kept);
            for k in &a.skip {
                c.args(["--skip", k]);
            }
            c
        }
        None => {
            let mut c = Command::new(&a.command[0]);
            c.args(&a.command[1..]);
            c
        }
    };
    if let Some(by) = &a.by {
        let w: Vec<&str> = by.split_whitespace().collect();
        let Some(first) = w.first() else { return Err(fail("--by is empty".into())) };
        let mut q = Command::new(first);
        q.args(&w[1..]).arg(c.get_program()).args(c.get_args());
        c = q;
    }
    c.env("STOKED_PROBE", "nudge")
        .env("STOKED_PROBE_SEED", seed.to_string())
        .env("STOKED_PROBE_OUT", &told)
        .env("STOKED_CACHE", &cache);
    if !a.must.is_empty() {
        c.env("STOKED_PROBE_MUST", a.must.join("&&&"));
    }
    let o = c.output().map_err(|e| fail(e.to_string()))?;
    let _ = std::fs::remove_dir_all(&cache);
    let marks = std::fs::read_to_string(&told).unwrap_or_default();
    let said = format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    if let Some(l) = marks.lines().find(|l| !l.starts_with("MARK ") && !l.starts_with("NUDGED ")) {
        return Err(fail(l.into()));
    }
    if seed > 0
        && !marks.lines().any(|l| l.strip_prefix("NUDGED ").and_then(|n| n.parse::<u64>().ok()).is_some_and(|n| n > 0))
    {
        return Err(fail("no number was changed, so this run is no other draw than seed 0".into()));
    }
    let mut run = match &a.shot {
        Some(_) => {
            if !o.status.success() {
                return Err(fail(format!(
                    "the run failed: {}",
                    said.trim().lines().rev().take(4).collect::<Vec<_>>().join(" | ")
                )));
            }
            serde_json::from_str::<Run>(&std::fs::read_to_string(&kept).map_err(io_err(&kept))?)
                .map_err(|e| fail(e.to_string()))?
        }
        // A test may fail and still have said its number.
        None => {
            let x = found(a.watch.as_deref().unwrap(), &said).ok_or_else(|| {
                fail(format!(
                    "the pattern of --watch met no number; the command said last: {}",
                    said.trim().lines().rev().take(3).collect::<Vec<_>>().join(" | ")
                ))
            })?;
            Run { frames: vec![0], numbers: [("number".to_string(), vec![x])].into(), ..Run::default() }
        }
    };
    let _ = std::fs::remove_file(&kept);
    if let Some((k, v)) = run.numbers.iter().find(|(_, v)| v.iter().any(|x| !x.is_finite())) {
        return Err(fail(format!(
            "`{k}` is no number in frame {}. That is a fault, not chance: ask `stoked probe first` where it began",
            v.iter().position(|x| !x.is_finite()).and_then(|i| run.frames.get(i)).copied().unwrap_or(0)
        )));
    }
    run.seed = seed;
    run.marks = marks
        .lines()
        .filter_map(|l| {
            let mut w = l.split(' ').skip(1);
            Some((w.next()?.into(), w.next()?.into()))
        })
        .collect();
    Ok(run)
}
/// The last number that stands where the pattern has `([...]+)`: the pattern is plain text before and after it.
fn found(pattern: &str, said: &str) -> Option<f64> {
    let open = pattern.find('(')?;
    let close = pattern.rfind(')')?;
    let (before, after) = (&pattern[..open], &pattern[close + 1..]);
    if before.is_empty() && after.is_empty() {
        return None;
    }
    let digits = |c: char| c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | '+');
    if before.is_empty() {
        return said
            .match_indices(after)
            .filter_map(|(i, _)| {
                let s = &said[..i];
                s[s.rfind(|c| !digits(c)).map_or(0, |k| k + 1)..].parse().ok()
            })
            .last();
    }
    said.match_indices(before)
        .filter_map(|(i, _)| {
            let s = said[i + before.len()..].trim_start();
            let end = s.find(|c| !digits(c)).unwrap_or(s.len());
            s[end..].starts_with(after).then(|| s[..end].trim_end_matches('.').parse().ok())?
        })
        .last()
}

pub fn short(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e7 {
        format!("{x}")
    } else if x.abs() >= 1000.0 {
        format!("{x:.0}")
    } else if x.abs() >= 0.01 {
        format!("{x:.3}")
    } else {
        format!("{x:.2e}")
    }
}
fn sorted(v: &[f64]) -> Vec<f64> {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v
}
/// Plain repeatable chance.
struct Dice(u64);
impl Dice {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut x = self.0;
        x = (x ^ x >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ x >> 27).wrapping_mul(0x94D049BB133111EB);
        ((x ^ x >> 31) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bell(&mut self) -> f64 {
        (-2.0 * (1.0 - self.next()).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
    fn mix<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() * (i + 1) as f64) as usize;
            v.swap(i, j);
        }
    }
}
/// The widest gap that leaves two or more on each side, against the whole range; and after which value.
fn gap(v: &[f64]) -> (f64, usize) {
    let range = v[v.len() - 1] - v[0];
    if v.len() < 5 || range <= 0.0 {
        return (0.0, 0);
    }
    (2..v.len() - 1).map(|i| ((v[i] - v[i - 1]) / range, i)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
}
/// How often a single bell-shaped heap of `n` values shows a gap at least this wide.
fn chance_of_gap(n: usize, g: f64) -> f64 {
    let mut d = Dice(7);
    (0..4000)
        .filter(|_| {
            let v = sorted(&(0..n).map(|_| d.bell()).collect::<Vec<_>>());
            gap(&v).0 >= g
        })
        .count() as f64
        / 4000.0
}
/// How often a random deal of the same values into two sets differs at least as much, in `how`.
fn chance(a: &[f64], b: &[f64], how: impl Fn(&[f64], &[f64]) -> f64) -> f64 {
    let seen = how(a, b);
    let mut all: Vec<f64> = a.iter().chain(b).copied().collect();
    let mut d = Dice(11);
    (0..4000)
        .filter(|_| {
            d.mix(&mut all);
            how(&all[..a.len()], &all[a.len()..]) >= seen * (1.0 - 1e-12)
        })
        .count() as f64
        / 4000.0
}
fn middle(v: &[f64]) -> f64 {
    let v = sorted(v);
    let n = v.len();
    0.5 * (v[n / 2] + v[(n - 1) / 2])
}

/// Blocks and frames in which one group lies wholly above the other from that frame to the last. Earliest first.
fn split(runs: &[&Run], first: &[bool]) -> Vec<(i32, String, String, [f64; 4])> {
    let mut out = vec![];
    let frames = &runs[0].frames;
    let mut tell = |kind: &str, place: &str, at: &dyn Fn(&Run, usize) -> f64| {
        let mut best = None;
        for k in (0..frames.len()).rev() {
            let (mut a, mut b) = ([f64::INFINITY, f64::NEG_INFINITY], [f64::INFINITY, f64::NEG_INFINITY]);
            for (r, f) in runs.iter().zip(first) {
                let x = at(r, k);
                let g = if *f { &mut a } else { &mut b };
                g[0] = g[0].min(x);
                g[1] = g[1].max(x);
            }
            if a[1] < b[0] || b[1] < a[0] {
                best = Some((frames[k], kind.to_string(), place.to_string(), [a[0], a[1], b[0], b[1]]));
            } else {
                break;
            }
        }
        out.extend(best);
    };
    for (kind, by) in &runs[0].blocks {
        let places: std::collections::BTreeSet<&String> =
            runs.iter().filter_map(|r| r.blocks.get(kind)).flat_map(|b| b.iter().flat_map(|m| m.keys())).collect();
        for p in places {
            if by.len() == frames.len() {
                tell(kind, p, &|r, k| {
                    r.blocks.get(kind).and_then(|b| b.get(k)).and_then(|m| m.get(p)).copied().unwrap_or(0.0)
                });
            }
        }
    }
    out.sort_by(|a, b| {
        a.0.cmp(&b.0).then(
            (b.3[2] - b.3[1])
                .abs()
                .max((b.3[0] - b.3[3]).abs())
                .total_cmp(&(a.3[2] - a.3[1]).abs().max((a.3[0] - a.3[3]).abs())),
        )
    });
    out
}
fn told(runs: &[&Run], first: &[bool], names: [&str; 2]) {
    let hits = split(runs, first);
    let block = runs[0].block;
    let n = first.iter().filter(|x| **x).count();
    if runs[0].blocks.is_empty() {
        println!("  Where they part is not known: a command gives only its number. Give the shot itself for that.");
        return;
    }
    // The same search among groups dealt at random: with thousands of blocks something always parts them.
    let mut d = Dice(3);
    let mut deal: Vec<bool> = first.to_vec();
    let mut by_chance = vec![];
    for _ in 0..200 {
        d.mix(&mut deal);
        if deal == first || deal.iter().zip(first).all(|(a, b)| a != b) {
            continue;
        }
        by_chance.push(split(runs, &deal).len());
    }
    let more = by_chance.iter().filter(|x| **x >= hits.len()).count();
    println!(
        "  Blocks of {block} m that tell {} ({n}) from {} ({}) by themselves, from a frame on to the end: {}. Groups dealt at random reach as many in {more} of {} deals{}",
        names[0],
        names[1],
        first.len() - n,
        hits.len(),
        by_chance.len(),
        if more * 20 > by_chance.len() { ": NO PROOF of a place, too few runs" } else { "" }
    );
    for (f, kind, p, v) in hits.iter().take(5) {
        let c: Vec<f64> = p.split(',').map(|x| x.parse::<f64>().unwrap_or(0.0) * block).collect();
        println!(
            "    from frame {f}: {kind} in x {:.1} to {:.1}, y {:.1} to {:.1}, z {:.1} to {:.1}: {} to {} against {} to {}",
            c[0],
            c[0] + block,
            c[1],
            c[1] + block,
            c[2],
            c[2] + block,
            short(v[0]),
            short(v[1]),
            short(v[2]),
            short(v[3])
        );
    }
}

/// How far a shot runs, and a mark of the files it comes from.
fn mark(s: &Path, last: i32) -> Res<String> {
    let mut h = blake3::Hasher::new();
    let dir = s.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut all: Vec<_> = std::fs::read_dir(dir)
        .map_err(io_err(dir))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name() == s.file_name()
                || p.extension().is_some_and(|x| x == "metal")
                || p.to_string_lossy().ends_with(".scene.json")
        })
        .collect();
    all.sort();
    for p in all {
        h.update(&std::fs::read(&p).map_err(io_err(&p))?);
    }
    Ok(format!("to frame {last} {}", &h.finalize().to_hex()[..8]))
}
/// The runs kept under a name, if they are of this shot as it is now. `again` makes them.
pub fn kept(out: &Path, name: &str, shot: &Path, last: i32, again: &str) -> Res<Vec<Run>> {
    let file = out.join(name).join("set.json");
    let fail = |m: String| vec![Diagnostic::error("SPREAD", file.display().to_string(), m)];
    if !file.is_file() {
        return Err(fail(format!("there are no runs of that name. `{again}` makes them, on an NVIDIA machine")));
    }
    let set: Set = serde_json::from_str(&std::fs::read_to_string(&file).map_err(io_err(&file))?)
        .map_err(|e| fail(e.to_string()))?;
    let now = mark(shot, last)?;
    if !set.what.contains(&format!(" {now}")) {
        return Err(fail(format!(
            "these runs are of \"{}\", and the shot is now \"{now}\": it was changed since, or run to another frame. `{again}` makes them anew",
            set.what
        )));
    }
    Ok(set.runs)
}

pub fn run(a: &Ask) -> Res<()> {
    let fail = |m: String| vec![Diagnostic::error("SPREAD", "", m)];
    if !cfg!(target_os = "linux") {
        return Err(fail("the other rounding is made in the layer for NVIDIA cards; under Metal there is none yet. Run this on the NVIDIA machine.".into()));
    }
    match (&a.shot, a.command.is_empty()) {
        (Some(_), true) if a.last.is_some() => {}
        (None, false) if a.watch.is_some() => {}
        _ => return Err(fail("give a shot with --last, or --watch with a command after `--`".into())),
    }
    let folder = a.out.join(&a.name);
    std::fs::create_dir_all(&folder).map_err(io_err(&folder))?;
    let file = folder.join("set.json");
    let load = |f: &Path| -> Res<Set> {
        serde_json::from_str(&std::fs::read_to_string(f).map_err(io_err(f))?)
            .map_err(|e| fail(format!("{}: {e}", f.display())))
    };
    // The question, with all that it hangs on: a kept set is only gone on with if this is the same.
    let what = match &a.shot {
        Some(s) => format!("{} {}", s.display(), mark(s, a.last.unwrap())?),
        None => format!("{} [{}]", a.command.join(" "), a.watch.as_ref().unwrap()),
    };
    let build = {
        let me = std::env::current_exe().map_err(io_err(&folder))?;
        blake3::hash(&std::fs::read(&me).map_err(io_err(&me))?).to_hex()[..8].to_string()
    };
    let what = format!(
        "{what}, build {build}{}",
        std::env::var("STOKED_NV_DEFINES").map(|d| format!(", options {d}")).unwrap_or_default()
    );
    let mut set = if file.exists() { load(&file)? } else { Set::default() };
    if set.what != what {
        set = Set { what: what.clone(), runs: vec![] };
    }
    let todo: Vec<usize> = (0..a.seeds).filter(|s| !set.runs.iter().any(|r| r.seed == *s)).collect();
    let begun = std::time::Instant::now();
    for some in todo.chunks(a.lanes.max(1)) {
        let got: Vec<Res<Run>> = std::thread::scope(|t| {
            some.iter()
                .map(|s| t.spawn(|| seed_run(a, *s, &folder)))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        for r in got {
            set.runs.push(r?);
        }
        set.runs.sort_by_key(|r| r.seed);
        std::fs::write(&file, serde_json::to_string(&set).unwrap()).map_err(io_err(&file))?;
    }
    let runs: Vec<&Run> = set.runs.iter().filter(|r| r.seed < a.seeds).collect();
    let n = runs.len();
    if n < 3 {
        return Err(fail("at least 3 seeds".into()));
    }
    if runs[0].marks.is_empty() {
        return Err(fail("no kernel was launched, so no run differs from another: a result from a cache?".into()));
    }
    if a.shot.is_some()
        && runs.iter().any(|r| r.skipped != runs[0].skipped || r.skipped.iter().any(|k| !a.skip.contains(k)))
    {
        return Err(fail(
            "the kept runs of this name left out something else (--skip): take another name with --as".into(),
        ));
    }
    // Runs of one set must be the same program, and a variant must be another one.
    if let Some(r) = runs.iter().find(|r| r.marks != runs[0].marks) {
        let k = runs[0].marks.iter().find(|(k, v)| r.marks.get(*k) != Some(v)).map_or("?", |x| x.0);
        return Err(fail(format!(
            "seeds 0 and {} ran different programs for `{k}`: this set is mixed. Take another name with --as.",
            r.seed
        )));
    }
    let old = a.against.as_ref().map(|o| load(&a.out.join(o).join("set.json"))).transpose()?;
    println!(
        "SPREAD {what}\n  {n} runs that differ only in the last digit of what each kernel's first 3 launches wrote (seed 0: untouched){}",
        if todo.is_empty() {
            String::new()
        } else {
            format!("; {} new, {:.0} s", todo.len(), begun.elapsed().as_secs_f64())
        }
    );
    if let Some(o) = &old {
        let changed: Vec<&String> =
            runs[0].marks.iter().filter(|(k, v)| o.runs[0].marks.get(*k) != Some(v)).map(|x| x.0).collect();
        if changed.is_empty() && o.what.split(", build").next() == what.split(", build").next() {
            return Err(fail(format!(
                "STOPPED: every kernel ran the same program as in `{}`, on the same shot. The variant did not run, so there is nothing to compare.",
                a.against.as_ref().unwrap()
            )));
        }
        println!(
            "  against `{}`: {} of {} kernels run another program{}{}",
            a.against.as_ref().unwrap(),
            changed.len(),
            runs[0].marks.len(),
            if changed.is_empty() { "; the shot differs" } else { ": " },
            changed.iter().take(6).map(|x| x.as_str()).collect::<Vec<_>>().join(" ")
        );
    }
    let mut grouped: Option<(Vec<bool>, String)> = None;
    let mut shown = 0;
    let mut calm = vec![];
    for k in runs[0].numbers.keys() {
        if a.shot.is_some() && a.watch.as_ref().is_some_and(|w| !k.contains(w.as_str())) {
            continue;
        }
        let v: Vec<f64> = runs.iter().filter_map(|r| end(r, k)).collect();
        let s = sorted(&v);
        let m = middle(&s);
        if v.len() < n {
            continue;
        }
        if (s[n - 1] - s[0]).abs() <= 1e-3 * m.abs() && a.other.is_empty() && old.is_none() {
            calm.push(format!("{k} {}", short(m)));
            continue;
        }
        if shown >= 8 {
            continue;
        }
        shown += 1;
        println!(
            "{k} ({}): {}   middle {}, range {:.0} % of it; the plain run {} is number {}",
            if k.ends_with("fastest") {
                "highest ever"
            } else if a.shot.is_some() {
                "at the end"
            } else {
                "found"
            },
            s.iter().take(24).map(|x| short(*x)).collect::<Vec<_>>().join(" "),
            short(m),
            100.0 * (s[n - 1] - s[0]) / m.abs().max(1e-300),
            short(v[0]),
            s.iter().filter(|x| **x < v[0]).count() + 1
        );
        let (g, at) = gap(&s);
        if g > 0.0 {
            let c = chance_of_gap(n, g);
            if c < 0.1 {
                println!(
                    "  TWO GROUPS, perhaps: {} below {} and {} above {}. One heap of {n} values shows such a gap in {:.1} % of cases.",
                    at,
                    short(0.5 * (s[at - 1] + s[at])),
                    n - at,
                    short(s[at - 1]),
                    100.0 * c
                );
                if grouped.is_none() {
                    let cut = 0.5 * (s[at - 1] + s[at]);
                    grouped = Some((v.iter().map(|x| *x < cut).collect(), k.clone()));
                }
            }
        }
        for o in &a.other {
            let Some((name, x)) = o.split_once('=').and_then(|(k, x)| Some((k, x.parse::<f64>().ok()?))) else {
                return Err(fail(format!("--other {o}: expected NAME=NUMBER")));
            };
            if !k.contains(name) {
                continue;
            }
            if name == "breaks" && k != "breaks amount" {
                continue;
            }
            let below = s.iter().filter(|y| **y < x).count();
            println!(
                "  the other run's {}: {}",
                short(x),
                if below == 0 || below == n {
                    format!(
                        "OUTSIDE all {n}. One more run of the same kind falls outside in {:.0} % of cases",
                        200.0 / (n + 1) as f64
                    )
                } else {
                    format!(
                        "inside, {below} of {n} are lower. That does not show it is right, only that this number cannot tell"
                    )
                }
            );
        }
        if let Some(o) = &old {
            let w: Vec<f64> = o.runs.iter().filter_map(|r| end(r, k)).collect();
            if w.len() < 3 {
                continue;
            }
            let t = sorted(&w);
            let off = |v: &[f64]| {
                let m = middle(v);
                v.iter().map(|x| (x - m).abs()).sum::<f64>() / v.len() as f64
            };
            let (p, q) = (
                chance(&v, &w, |a, b| (middle(a) - middle(b)).abs()),
                chance(&v, &w, |a, b| (off(a).max(1e-300) / off(b).max(1e-300)).ln().abs()),
            );
            println!(
                "  `{}`: {}   middle {}. Middles differ: {}. Width {} against {}: {}",
                a.against.as_ref().unwrap(),
                t.iter().take(24).map(|x| short(*x)).collect::<Vec<_>>().join(" "),
                short(middle(&t)),
                said(p),
                short(off(&v)),
                short(off(&w)),
                said(q)
            );
        }
    }
    if shown == 0 && calm.is_empty() {
        return Err(fail(format!(
            "no number to show: --watch met none of {}",
            runs[0].numbers.keys().cloned().collect::<Vec<_>>().join(", ")
        )));
    }
    if let Some(o) = a.other.iter().find(|o| {
        let name = o.split('=').next().unwrap();
        !runs[0].numbers.keys().any(|k| k.contains(name))
    }) {
        return Err(fail(format!(
            "--other {o} fits none of {}",
            runs[0].numbers.keys().cloned().collect::<Vec<_>>().join(", ")
        )));
    }
    if runs[0].numbers.iter().all(|(k, v)| runs.iter().all(|r| r.numbers.get(k) == Some(v))) {
        println!(
            "CARE all runs are alike to the last digit: nothing that was changed reaches these numbers, so this shows no range"
        );
    }
    if !calm.is_empty() {
        println!("The same within 0.1 %: {}", calm.iter().take(8).cloned().collect::<Vec<_>>().join(", "));
    }
    if let Some((first, k)) = &grouped {
        println!("Where the two groups of `{k}` part:");
        told(&runs, first, ["the lower", "the upper"]);
    }
    if let Some(o) = &old
        && !runs[0].blocks.is_empty()
        && o.runs[0].frames == runs[0].frames
        && o.runs[0].block == runs[0].block
    {
        println!("Where the two sets part:");
        let all: Vec<&Run> = runs.iter().copied().chain(&o.runs).collect();
        let first: Vec<bool> = (0..all.len()).map(|i| i < n).collect();
        told(&all, &first, [&a.name, a.against.as_ref().unwrap()]);
    }
    println!(
        "DOES NOT PROVE that any of these is right: a fault present in every run moves them all alike. {n} runs miss an outcome that comes once in {} runs half the time.\nKept in {}; more seeds go on from there.",
        (n as f64 / 0.693).round(),
        file.display()
    );
    if grouped.is_some() || old.is_some() {
        println!(
            "NEXT stoked probe jumps, in the steps before the frame named above, for the kernel that turns a last digit into another outcome"
        );
    }
    Ok(())
}
fn said(p: f64) -> String {
    if p > 0.05 {
        format!("not shown (chance alone does as much in {:.0} %)", 100.0 * p)
    } else {
        format!("yes (chance alone does as much in {:.1} %)", 100.0 * p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(seed: usize, at: [f64; 3], n: f64) -> Run {
        Run {
            seed,
            frames: vec![1, 2, 3],
            numbers: [("breaks amount".into(), vec![0.0, n / 2.0, n])].into(),
            blocks: [(
                "breaks".into(),
                (0..3)
                    .map(|k| {
                        (0..60)
                            .map(|p| (format!("{p},0,0"), ((seed * 7919 + p * 104729 + k * 31) % 97) as f64))
                            .chain([("0,0,9".into(), at[k])])
                            .collect()
                    })
                    .collect(),
            )]
            .into(),
            block: 2.0,
            ..Run::default()
        }
    }
    #[test]
    fn a_planted_place_is_found_and_a_random_deal_is_not() {
        let runs: Vec<Run> =
            (0..16).map(|i| run(i, if i % 4 == 0 { [0.0, 50.0, 60.0] } else { [0.0, 2.0, 3.0] }, 0.0)).collect();
        let r: Vec<&Run> = runs.iter().collect();
        let hits = split(&r, &(0..16).map(|i| i % 4 == 0).collect::<Vec<_>>());
        assert_eq!((hits[0].0, hits[0].2.as_str()), (2, "0,0,9"));
        assert!(!split(&r, &(0..16).map(|i| i < 4).collect::<Vec<_>>()).iter().any(|h| h.2 == "0,0,9"));
    }
    #[test]
    fn groups_need_a_gap_that_chance_does_not_make() {
        // The collapse, 16 runs: its own three low ones. And the same without them.
        let v = [
            4323.0, 5207.0, 5235.0, 7167.0, 7632.0, 7715.0, 7781.0, 7783.0, 7798.0, 7801.0, 7850.0, 7985.0, 8615.0,
            8786.0, 8938.0, 10036.0,
        ];
        let (g, at) = gap(&v);
        println!("gap {g} after {at}, chance {}", chance_of_gap(16, g));
        assert_eq!(at, 3);
        assert!(chance_of_gap(16, g) < 0.1);
        let (g, _) = gap(&v[3..]);
        assert!(chance_of_gap(13, g) > 0.05);
    }
    #[test]
    fn a_shift_is_told_from_chance() {
        let a: Vec<f64> = (0..8).map(f64::from).collect();
        let b: Vec<f64> = a.iter().map(|x| x + 20.0).collect();
        let d = |a: &[f64], b: &[f64]| (middle(a) - middle(b)).abs();
        assert!(chance(&a, &b, d) < 0.01 && chance(&a, &a, d) > 0.9);
    }
    #[test]
    fn a_number_is_found_in_text() {
        assert_eq!(found("stands ([0-9.]+) m", "stands 3 m, then stands 0.31 m high"), Some(0.31));
        assert_eq!(found("peak ([0-9.]+)", "RUN peak 64.78\n"), Some(64.78));
        assert_eq!(found("([0-9.]+) m/s", "was 5.5 m/s"), Some(5.5));
    }
}
