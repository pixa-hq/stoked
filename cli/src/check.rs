//! `stoked check`: is this shot still as it should be? The limits lie beside the shot in `checks.json`; the numbers are
//! those that `stoked record` writes for `stoked spread` too, so one run and the spread of many are measured alike. No
//! pictures. See docs/instruments.md.
use crate::{
    Res, io_err,
    shoot::export,
    spread::{self, Run},
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};
use stoked_core::{
    Diagnostic,
    diag::{perhaps, plainly},
};
use stoked_rigs::{crossing, steps::Shot};

const FILE: &str = "checks.json";
const NEXT: &str = "Ends with 0 if every check holds, with 1 if one does not, with 2 if it could not be told: no checks, a wrong name, a run that failed.

Examples:
  stoked check shots/flag
  stoked check shots/flag/flag.json --values --last 60     every name a check can use, with its number
  stoked spread shots/flag/flag.json --last 60 --as flag   then
  stoked check shots/flag --runs flag                      do the limits fit 8 runs? What should they be?

checks.json, beside the shot:
  {\"shot\": \"flag.json\", \"last\": 60, \"checks\": [
    {\"what\": \"the flag never goes through itself\", \"value\": \"flag/crossed\", \"max\": 0, \"from\": \"physics\", \"if_not\": \"more `steps`\"},
    {\"what\": \"it flies\", \"value\": \"cloth height\", \"frame\": 40, \"min\": 4.1, \"max\": 4.6, \"from\": \"spread\", \"if_not\": \"`speed` of `wind`\"}]}";
#[derive(clap::Args)]
#[command(after_help = NEXT)]
pub struct Ask {
    /// The folder of the shot, or the shot file.
    shot: PathBuf,
    /// Hold the checks against runs that `stoked spread` kept under this name, not against a new one, and say which
    /// limits they allow.
    #[arg(long, value_name = "SET")]
    runs: Option<String>,
    /// Where `spread` keeps its sets.
    #[arg(long, value_name = "FOLDER", default_value = "out/spread")]
    out: PathBuf,
    /// Print every name that a check can use, with its number. Judges nothing.
    #[arg(long)]
    values: bool,
    /// With --values: leave out what takes long, `gas` or `water`. Repeatable.
    #[arg(long, requires = "values", value_parser = ["gas", "water"])]
    skip: Vec<String>,
    /// With --values: the last frame to run. Without it the one in checks.json.
    #[arg(long, requires = "values")]
    last: Option<i32>,
}

/// Where a limit comes from.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum From {
    Film,
    Physics,
    Spread,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct One {
    /// In plain words what holds.
    what: String,
    value: String,
    /// The value in this frame; else at the end, or the highest ever of a `fastest`.
    #[serde(default)]
    frame: Option<i32>,
    #[serde(default)]
    min: Option<f64>,
    #[serde(default)]
    max: Option<f64>,
    from: From,
    /// The first setting to try.
    if_not: String,
}
/// `checks.json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checks {
    shot: String,
    last: i32,
    /// Pairs of paths, which may end in `*`, that are modeled into each other on purpose.
    #[serde(default)]
    may_cross: Vec<[String; 2]>,
    /// Points followed in film, for `stoked fall`: its answer is then found under `film/`.
    #[serde(default)]
    points: Option<String>,
    checks: Vec<One>,
}

impl Checks {
    fn parse(text: &str, at: &str) -> Res<Self> {
        let bad = |m: String| vec![Diagnostic::error("BAD_CHECKS", at, m)];
        let c: Self = serde_json::from_str(text).map_err(|e| bad(plainly(text, &e)))?;
        if c.checks.is_empty() {
            return Err(bad("`checks` is empty, so nothing would be checked".into()));
        }
        for o in &c.checks {
            let bad = |m: &str| Err(bad(format!("\"{}\": {m}", o.what)));
            if o.min.is_none() && o.max.is_none() {
                return bad("give `min`, `max` or both, or it can never fail");
            }
            if let (Some(a), Some(b)) = (o.min, o.max)
                && a > b
            {
                return bad("`min` is above `max`, so it can never hold");
            }
            if o.frame.is_some_and(|f| f > c.last) {
                return bad("its `frame` comes after `last`, where the run ends");
            }
            if o.what.trim().is_empty() || o.if_not.trim().is_empty() {
                return bad("say in `what` what holds, and in `if_not` which setting to try first");
            }
        }
        Ok(c)
    }
    /// Those that lie beside a shot, if they are for this one.
    pub fn beside(shot: &Path) -> Res<Option<Self>> {
        let file = shot.with_file_name(FILE);
        if !file.is_file() {
            return Ok(None);
        }
        let c = Self::parse(&std::fs::read_to_string(&file).map_err(io_err(&file))?, &file.display().to_string())?;
        Ok(shot.file_name().is_some_and(|n| n.to_string_lossy() == c.shot).then_some(c))
    }
    /// Frames that must be measured.
    pub fn frames(&self) -> impl Iterator<Item = i32> + '_ {
        self.checks.iter().filter_map(|c| c.frame)
    }
    pub fn points(&self) -> Option<&str> {
        self.points.as_deref()
    }
    /// Does a check ask for this kind of number? Gas and water take long to run.
    fn wants(&self, kind: &str) -> bool {
        self.checks.iter().any(|c| c.value.starts_with(kind))
    }
    fn allows(&self, c: &Value) -> bool {
        let name = |k: usize| c["between"][k].as_str().unwrap_or("");
        // What is told may itself stand for several, as `/Set/Slab*`.
        let fits = |pattern: &str, name: &str| {
            pattern.strip_suffix('*').map_or(pattern == name, |p| name.trim_end_matches('*').starts_with(p))
        };
        self.may_cross.iter().any(|[a, b]| fits(a, name(0)) && fits(b, name(1)) || fits(a, name(1)) && fits(b, name(0)))
    }
}

/// A check's number in one run; an error if there is no such number.
fn value(run: &Run, c: &One) -> Result<f64, String> {
    if let Some(v) = run.numbers.get(&c.value) {
        let Some(f) = c.frame else { return Ok(spread::end(run, &c.value).unwrap_or(f64::NAN)) };
        let k = run.frames.iter().position(|x| *x == f).ok_or_else(|| format!("frame {f} was not measured"))?;
        // Some kinds are there in a part of the frames only.
        return if v.len() == run.frames.len() {
            Ok(v[k])
        } else {
            Err(format!("`{}` is not there in every frame, so leave out `frame`: then its last value counts", c.value))
        };
    }
    if c.value == "warnings" {
        return Ok(run.warnings.len() as f64);
    }
    let mut at = &run.report;
    for k in c.value.split('/') {
        at = match at {
            Value::Object(m) => m.get(k),
            Value::Array(a) => k.parse::<usize>().ok().and_then(|i| a.get(i)),
            _ => None,
        }
        .ok_or_else(|| {
            let all = names(run);
            format!(
                "there is no number `{}`{}. `--values` prints them all",
                c.value,
                perhaps(&c.value, all.iter().map(|x| x.0.as_str()))
            )
        })?;
    }
    if c.frame.is_some() {
        return Err(format!("`{}` is told for the whole run, so leave out `frame`", c.value));
    }
    Ok(match at {
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Array(a) => a.len() as f64,
        Value::Null => f64::NAN,
        Value::Object(_) | Value::String(_) => return Err(format!("`{}` is no number", c.value)),
    })
}
/// Every name that `value` knows, with its number.
fn names(run: &Run) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> =
        run.numbers.keys().map(|k| (k.clone(), spread::end(run, k).unwrap_or(f64::NAN))).collect();
    out.push(("warnings".into(), run.warnings.len() as f64));
    fn walk(at: &str, v: &Value, out: &mut Vec<(String, f64)>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    walk(&if at.is_empty() { k.clone() } else { format!("{at}/{k}") }, x, out);
                }
            }
            Value::Number(n) => out.push((at.into(), n.as_f64().unwrap_or(f64::NAN))),
            Value::Bool(b) => out.push((at.into(), f64::from(u8::from(*b)))),
            Value::Array(a) => out.push((at.into(), a.len() as f64)),
            _ => {}
        }
    }
    walk("", &run.report, &mut out);
    out
}
fn holds(c: &One, x: f64) -> bool {
    x.is_finite() && c.min.is_none_or(|m| x >= m) && c.max.is_none_or(|m| x <= m)
}
fn short(x: f64) -> String {
    if x.is_finite() {
        let s = spread::short(x);
        if s.contains('.') && !s.contains('e') { s.trim_end_matches('0').trim_end_matches('.').into() } else { s }
    } else {
        "no number".into()
    }
}
fn limits(c: &One) -> String {
    match (c.min, c.max) {
        (Some(a), Some(b)) if a == b => format!("must be {a}"),
        (Some(a), Some(b)) => format!("must lie in {a} to {b}"),
        (Some(a), None) => format!("must be {a} or more"),
        (_, b) => format!("must be {} or less", b.unwrap_or(f64::NAN)),
    }
}
fn source(f: From) -> &'static str {
    match f {
        From::Film => "film",
        From::Physics => "physics",
        From::Spread => "spread",
    }
}
/// What a set of runs allows: their range, widened by half of it to either side, and by a hundredth of the value where
/// they are all alike: another card rounds otherwise.
fn allowed(v: &[f64]) -> [f64; 2] {
    let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
    let pad = (0.5 * (hi - lo)).max(0.01 * lo.abs().max(hi.abs()));
    if pad == 0.0 {
        return [lo, hi];
    }
    // Rounded outward, to numbers one can write down.
    let digits = (1.0 - pad.log10().floor()).clamp(-9.0, 12.0) as i32;
    let unit = 10f64.powi(digits.abs());
    let to = |x: f64, up: bool| {
        let y = if digits >= 0 { x * unit } else { x / unit };
        let y = if up { y.ceil() } else { y.floor() };
        if digits >= 0 { y / unit } else { y * unit }
    };
    [
        if lo >= 0.0 { to(lo - pad, false).max(0.0) } else { to(lo - pad, false) },
        if hi <= 0.0 { to(hi + pad, true).min(0.0) } else { to(hi + pad, true) },
    ]
}

/// What crosses in the first frame, by step.
fn crossings(run: &Run) -> Vec<&Value> {
    run.report.as_object().into_iter().flatten().filter_map(|(_, r)| r.get("crossing")?.as_array()).flatten().collect()
}

/// The verdict on one run: the lines to print, how many checks failed, how many could not be made.
struct Verdict {
    lines: Vec<String>,
    checks: usize,
    failed: usize,
    unknown: usize,
}
fn judge(c: &Checks, run: &Run) -> Verdict {
    let mut v = Verdict { lines: vec![], checks: c.checks.len() + 2, failed: 0, unknown: 0 };
    // Two that every shot has.
    let (known, new): (Vec<&Value>, Vec<&Value>) = crossings(run).into_iter().partition(|x| c.allows(x));
    if new.is_empty() {
        v.lines.push(format!(
            "ok    nothing that breaks or bends crosses anything in the first frame{}",
            if known.is_empty() {
                String::new()
            } else {
                format!(", but {} kinds of pairs that `may_cross`", known.len())
            }
        ));
    } else {
        v.failed += 1;
        for x in new.iter().take(6) {
            v.lines.push(format!("FAIL  {}", crossing::said(x)));
        }
        if new.len() > 6 {
            v.lines.push(format!("      and {} more kinds of pairs", new.len() - 6));
        }
        v.lines.push("      FIRST TRY move one of them in the set, until they touch or stand apart. If two parts are one structure on purpose, name them in `may_cross` of checks.json".into());
    }
    let wrong: Vec<String> = run
        .numbers
        .iter()
        .filter_map(|(k, x)| {
            let i = x.iter().position(|x| !x.is_finite())?;
            Some(if x.len() == run.frames.len() { format!("{k} in frame {}", run.frames[i]) } else { k.clone() })
        })
        .collect();
    if wrong.is_empty() {
        v.lines.push("ok    every number is a number".into());
    } else {
        v.failed += 1;
        v.lines.push(format!(
            "FAIL  no number: {}\n      FIRST TRY `stoked probe first`: it names the step in which that began",
            wrong.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    for o in &c.checks {
        let place = format!("{}{}", o.value, o.frame.map_or(String::new(), |f| format!(" in frame {f}")));
        match value(run, o) {
            Err(why) => {
                v.unknown += 1;
                v.lines.push(format!("?     {}: {why}", o.what));
            }
            Ok(x) if holds(o, x) => {
                v.lines.push(format!("ok    {}: {place} is {}, {} ({})", o.what, short(x), limits(o), source(o.from)))
            }
            Ok(x) => {
                v.failed += 1;
                v.lines.push(format!(
                    "FAIL  {}: {place} is {}, {} ({})\n      FIRST TRY {}",
                    o.what,
                    short(x),
                    limits(o),
                    source(o.from),
                    o.if_not
                ));
            }
        }
    }
    v
}

/// The shot file that was meant, and its checks.
fn find(a: &Ask) -> Res<(PathBuf, Option<Checks>)> {
    let shot = if a.shot.is_dir() {
        let file = a.shot.join(FILE);
        if !file.is_file() {
            return Err(vec![Diagnostic::error(
                "NO_CHECKS",
                file.display().to_string(),
                format!(
                    "this shot has no checks yet, so nothing says when it is broken. Print what can be checked with `stoked check {}/SHOT.json --values --last FRAME`, then write the file; `stoked check --help` shows one",
                    a.shot.display()
                ),
            )]);
        }
        a.shot.join(
            Checks::parse(&std::fs::read_to_string(&file).map_err(io_err(&file))?, &file.display().to_string())?.shot,
        )
    } else {
        a.shot.clone()
    };
    crate::there(&shot)?;
    if crate::sparks(&shot) {
        return Err(vec![Diagnostic::error(
            "SPARKS",
            shot.display().to_string(),
            "this is a sparks shot; `stoked verify TAKE` checks those",
        )]);
    }
    let checks = Checks::beside(&shot)?;
    if checks.is_none() && !a.values {
        return Err(vec![Diagnostic::error(
            "NO_CHECKS",
            shot.display().to_string(),
            format!(
                "no {FILE} beside it names this shot in `shot`, so nothing says when it is broken. `stoked check --help` shows one"
            ),
        )]);
    }
    Ok((shot, checks))
}
/// One run, measured as `spread` does. It simulates anew each time: a stored step may have run on to a later frame, and
/// its report would count that too.
fn measure(shot: &Path, last: i32, skip: &[&str]) -> Res<Run> {
    let fail = |m: String| vec![Diagnostic::error("NOT_CHECKED", shot.display().to_string(), m)];
    let loaded = Shot::load(shot).map_err(|d| vec![d])?;
    let store = stoked_rigs::kept().unwrap_or_else(std::env::temp_dir);
    // What a check that was ended from outside left behind.
    for old in std::fs::read_dir(&store).into_iter().flatten().flatten().filter(|e| {
        e.file_name().to_string_lossy().starts_with("check-")
            && e.metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|t| t.as_secs() > 86400)
    }) {
        let _ = std::fs::remove_dir_all(old.path());
    }
    let own = store.join(format!("check-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&own);
    std::fs::create_dir_all(&own).map_err(io_err(&own))?;
    let out = own.join("run.json");
    let run = export(&shot.with_file_name(&loaded.scene), &own).and_then(|_| {
        let mut c = Command::new(std::env::current_exe().map_err(io_err(shot))?);
        c.arg("record").arg(shot).arg(last.to_string()).arg(&out).env("STOKED_CACHE", &own);
        for kind in skip {
            c.args(["--skip", kind]);
        }
        // Its progress and its complaints go straight to whoever waits.
        if !c.status().map_err(io_err(shot))?.success() {
            return Err(fail("the run failed, as said above, so nothing was checked".into()));
        }
        serde_json::from_str::<Run>(&std::fs::read_to_string(&out).map_err(io_err(&out))?)
            .map_err(|e| fail(e.to_string()))
    });
    let _ = std::fs::remove_dir_all(&own);
    run
}

/// True if every check holds.
pub fn run(a: &Ask) -> Res<bool> {
    let begun = std::time::Instant::now();
    let (shot, checks) = find(a)?;
    let fail = |m: String| vec![Diagnostic::error("NOT_CHECKED", shot.display().to_string(), m)];
    if a.values {
        let last = a
            .last
            .or(checks.as_ref().map(|c| c.last))
            .ok_or_else(|| fail("give --last FRAME: there is no checks.json that says how far to run".into()))?;
        let r = measure(&shot, last, &a.skip.iter().map(String::as_str).collect::<Vec<_>>())?;
        let lines: Vec<String> = names(&r).into_iter().map(|(k, x)| format!("  {k} = {}\n", short(x))).collect();
        let said: String = r
            .warnings
            .iter()
            .map(|w| format!("WARNING of the run: {w}\n"))
            .chain(crossings(&r).into_iter().map(|x| format!("FIRST FRAME: {}\n", crossing::said(x))))
            .collect();
        crate::say(&format!(
            "VALUES {} to frame {last}, {:.0} s\n{}{said}The first ones, without `/`, can also be asked for in one frame. One run sets no limit: `stoked spread {} --last {last} --as NAME`, then `stoked check {} --runs NAME`\n",
            shot.display(),
            begun.elapsed().as_secs_f64(),
            lines.concat(),
            shot.display(),
            shot.display()
        ));
        return Ok(true);
    }
    let c = checks.expect("`find` gives them unless --values");
    if let Some(name) = &a.runs {
        return against_runs(a, &shot, &c, name);
    }
    let unasked: Vec<&str> = ["gas", "water"].into_iter().filter(|k| !c.wants(k)).collect();
    let r = measure(&shot, c.last, &unasked)?;
    let v = judge(&c, &r);
    let mut say = format!(
        "CHECK {} to frame {}: {} checks, {:.0} s\n{}\n",
        shot.display(),
        c.last,
        v.checks,
        begun.elapsed().as_secs_f64(),
        v.lines.join("\n")
    );
    if v.failed > 0 {
        say += &format!(
            "FAILED {} of {}. Change one setting, then check again; keep the change only if this got better and nothing else worse. More cures by symptom: skills/debug-effect/SKILL.md\n",
            v.failed, v.checks
        );
        if !r.warnings.is_empty() {
            say += &format!(
                "WARNINGS of the run: {}\n",
                r.warnings.iter().take(4).cloned().collect::<Vec<_>>().join("\n  ")
            );
        }
    } else if v.unknown == 0 {
        say += &format!("PASSED {}\n", v.checks);
    }
    if v.unknown > 0 {
        say += &format!("NOT CHECKED {} of {}: mend these lines of checks.json. No pass\n", v.unknown, v.checks);
    }
    crate::say(&format!(
        "{say}NOT LOOKED AT: the picture{}\n",
        r.skipped.iter().map(|k| format!(", the {k}, which no check names")).collect::<String>()
    ));
    if v.unknown > 0 {
        return Err(vec![]);
    }
    Ok(v.failed == 0)
}

fn against_runs(a: &Ask, shot: &Path, c: &Checks, name: &str) -> Res<bool> {
    let fail = |m: String| vec![Diagnostic::error("NOT_CHECKED", name, m)];
    let again = format!("stoked spread {} --last {} --as {name}", shot.display(), c.last);
    let runs = spread::kept(&a.out, name, shot, c.last, &again)?;
    if runs.len() < 8 {
        return Err(fail(format!("{} runs are too few to set a limit by; `{again}` goes on to 8", runs.len())));
    }
    let mut say = format!("CHECK {} against the {} runs of `{name}` to frame {}\n", shot.display(), runs.len(), c.last);
    let (mut bad, mut unknown) = (0, 0);
    for o in &c.checks {
        let place = format!("{}{}", o.value, o.frame.map_or(String::new(), |f| format!(" in frame {f}")));
        let v = match runs.iter().map(|r| value(r, o)).collect::<Result<Vec<f64>, String>>() {
            Ok(v) => v,
            Err(why) => {
                unknown += 1;
                say += &format!(
                    "?     {}: {why}. A frame that is new in checks.json needs new runs, under another name\n",
                    o.what
                );
                continue;
            }
        };
        let mut sorted = v.clone();
        sorted.sort_by(f64::total_cmp);
        let pass = v.iter().filter(|x| holds(o, **x)).count();
        let [lo, hi] = allowed(&v);
        let narrow = o.from == From::Spread && (o.min.is_some_and(|m| m > lo) || o.max.is_some_and(|m| m < hi));
        let word = if pass < v.len() {
            "FAIL  "
        } else if narrow {
            "NARROW"
        } else {
            "ok    "
        };
        if word != "ok    " {
            bad += 1;
        }
        say += &format!(
            "{word}{}: {place} is {} to {}; {pass} of {} hold; {} ({}){}\n",
            o.what,
            short(sorted[0]),
            short(sorted[sorted.len() - 1]),
            v.len(),
            limits(o),
            source(o.from),
            if o.from == From::Spread {
                format!(
                    ". These runs allow {}",
                    [
                        o.min.or(o.max.is_none().then_some(0.0)).map(|_| format!("min {lo}")),
                        o.max.map(|_| format!("max {hi}"))
                    ]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            } else {
                String::new()
            }
        );
    }
    say += &format!(
        "{}What they allow is their range, widened by half of it to either side\n",
        if bad > 0 {
            format!("FAILED {bad} of {}: a good shot would be called broken. ", c.checks.len())
        } else if unknown == 0 {
            "PASSED: every run holds every limit. ".into()
        } else {
            String::new()
        }
    );
    crate::say(&say);
    if unknown > 0 {
        return Err(vec![]);
    }
    Ok(bad == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn checks(v: Value) -> Res<Checks> {
        Checks::parse(&v.to_string(), "checks.json")
    }
    fn one(value: &str, frame: Option<i32>, min: Option<f64>, max: Option<f64>) -> Checks {
        checks(json!({"shot": "a.json", "last": 3, "may_cross": [["/Set/Beam*", "/Set/Slab*"]], "checks": [{"what": "it stands", "value": value, "frame": frame, "min": min, "max": max, "from": "physics", "if_not": "`strength`"}]})).unwrap()
    }
    fn made() -> Run {
        Run {
            frames: vec![1, 2, 3],
            numbers: [
                ("pieces height".into(), vec![5.0, 4.0, 3.0]),
                ("pieces fastest".into(), vec![0.0, 9.0, 2.0]),
                ("grains amount".into(), vec![7.0]),
            ]
            .into(),
            report: json!({"fall": {"broke": 12, "standing": {"hardest": 0.7}, "duds": [], "nothing": null, "crossing": [{"between": ["/Set/Beam*", "/Set/Slab*"], "pairs": 2, "deep_m": 0.1, "worst": ["/Set/Beam.1", "/Set/Slab.2"], "at": [1, 2, 3]}]}}),
            ..Run::default()
        }
    }

    #[test]
    fn each_kind_of_number_is_found_and_can_fail() {
        for (name, frame, x) in [
            ("pieces height", None, 3.0),
            ("pieces height", Some(2), 4.0),
            ("pieces fastest", None, 9.0),
            ("grains amount", None, 7.0),
            ("fall/broke", None, 12.0),
            ("fall/standing/hardest", None, 0.7),
            ("fall/duds", None, 0.0),
            ("warnings", None, 0.0),
        ] {
            for (min, max, failed) in [(Some(x), Some(x), 0), (Some(x + 0.1), None, 1), (None, Some(x - 0.1), 1)] {
                let v = judge(&one(name, frame, min, max), &made());
                assert_eq!((v.failed, v.unknown), (failed, 0), "{name}: {:?}", v.lines);
                assert_eq!(v.lines.concat().contains("FIRST TRY `strength`"), failed == 1);
            }
        }
        // Something that never came is a failure, never a pass.
        assert_eq!(judge(&one("fall/nothing", None, None, Some(1e9)), &made()).failed, 1);
    }
    #[test]
    fn what_cannot_be_checked_is_no_pass() {
        for (name, frame, say) in [
            ("piece height", None, "did you mean `pieces height`"),
            ("fall/broken", None, "no number `fall/broken`"),
            ("fall/broke", Some(2), "leave out `frame`"),
            ("grains amount", Some(2), "not there in every frame"),
            ("fall/standing", None, "is no number"),
        ] {
            let v = judge(&one(name, frame, Some(0.0), None), &made());
            assert!(v.unknown == 1 && v.lines.concat().contains(say), "{name}: {:?}", v.lines);
        }
        let with = |k: &str, x: Value| {
            let mut v = json!({"shot": "a.json", "last": 3, "checks": [{"what": "w", "value": "v", "max": 1, "from": "film", "if_not": "s"}]});
            if k == "checks" {
                v[k] = x;
            } else {
                v["checks"][0][k] = x;
            }
            checks(v).err().map(|d| d[0].message.clone()).unwrap_or_default()
        };
        assert_eq!(with("max", json!(2)), "");
        for (k, x, say) in [
            ("max", Value::Null, "never fail"),
            ("min", json!(2), "never hold"),
            ("frame", json!(4), "after `last`"),
            ("if_not", json!(" "), "setting to try"),
            ("from", json!("a guess"), "there is no `a guess`"),
            ("checks", json!([]), "nothing would be checked"),
            ("mx", json!(1), "did you mean `max`"),
        ] {
            let e = with(k, x);
            assert!(e.contains(say), "{k}: {e}");
        }
    }
    #[test]
    fn what_crosses_fails_unless_it_may_and_so_does_what_is_no_number() {
        let (c, mut r) = (one("fall/broke", None, None, Some(99.0)), made());
        assert_eq!(judge(&c, &r).failed, 0);
        r.report["fall"]["crossing"][0]["between"] = json!(["/Set/Slab*", "/Set/Wall.3"]);
        let v = judge(&c, &r);
        assert!(v.failed == 1 && v.lines[0].contains("/Set/Beam.1 and /Set/Slab.2 share space"), "{:?}", v.lines);
        let mut r = made();
        r.numbers.get_mut("pieces height").unwrap()[1] = f64::NAN;
        let v = judge(&c, &r);
        assert!(v.failed == 1 && v.lines.concat().contains("pieces height in frame 2"), "{:?}", v.lines);
        // As it goes through the file that `record` writes.
        let r: Run = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(judge(&c, &r).failed, 1);
    }
    #[test]
    fn runs_allow_their_range_and_half_of_it_more() {
        assert_eq!(allowed(&[4.0, 5.0, 4.2]), [3.5, 5.5]);
        assert_eq!(allowed(&[0.1, 0.9]), [0.0, 1.3]);
        assert_eq!(allowed(&[0.0, 0.0]), [0.0, 0.0]);
        // All alike: a hundredth, for another card.
        assert_eq!(allowed(&[200.0, 200.0]), [198.0, 202.0]);
        assert_eq!(allowed(&[5200.0, 7800.0]), [3900.0, 9100.0]);
        let v = [4.3171, 4.3662];
        let [a, b] = allowed(&v);
        assert!(a <= 4.3171 - 0.0245 && b >= 4.3662 + 0.0245 && a > 4.26 && b < 4.42, "{a} {b}");
    }
    /// What lies in `shots/` and in the templates names only shots that are there and settings that exist.
    #[test]
    fn the_checks_that_come_with_stoked_are_whole() {
        let top = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut seen = 0;
        let mut all: Vec<PathBuf> = [top.join("../shots"), top.join("templates")]
            .iter()
            .flat_map(std::fs::read_dir)
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join(FILE).is_file())
            .collect();
        all.sort();
        for dir in all {
            let c = Checks::parse(
                &std::fs::read_to_string(dir.join(FILE)).unwrap().replace("NAME.json", "shot.json"),
                &dir.display().to_string(),
            )
            .unwrap();
            seen += 1;
            assert!(dir.join(&c.shot).is_file(), "{}: no {}", dir.display(), c.shot);
            let text: String = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .filter(|e| {
                    e.path().extension().is_some_and(|x| x == "json" || x == "metal" || x == "py")
                        && e.file_name() != FILE
                })
                .map(|e| std::fs::read_to_string(e.path()).unwrap())
                .collect();
            for o in &c.checks {
                let named: Vec<&str> = o.if_not.split('`').skip(1).step_by(2).collect();
                assert!(!named.is_empty(), "{}: `if_not` of \"{}\" names no setting", dir.display(), o.what);
                for w in named {
                    assert!(
                        text.contains(w) || crate::settings::told(Some(w)).is_ok(),
                        "{}: `{w}` is neither in the shot nor a setting",
                        dir.display()
                    );
                }
            }
        }
        assert!(seen >= 4, "only {seen} found");
    }
}
