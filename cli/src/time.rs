//! `stoked probe time`: where every second of a command goes. Runs it bare, then once more under nsys, which writes
//! down what the card does, with a small library (time_sampler.c) that notes where each of its threads is. time.py puts
//! both together. Needs no rights beyond the user's own.
use crate::{Res, io_err};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use stoked_core::Diagnostic;

const NEEDS: &str = "`time` needs nsys (NVIDIA Nsight Systems), cc, addr2line (binutils) and python3 on the PATH";

fn fail(m: impl Into<String>) -> Vec<Diagnostic> {
    vec![Diagnostic::error("PROBE", "time", m)]
}

/// The program itself, for the sampler and for the names of its functions.
fn program(name: &str) -> Option<PathBuf> {
    if name.contains('/') {
        return std::fs::canonicalize(name).ok();
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|p| p.join(name))
        .find(|p| p.is_file())
        .and_then(|p| std::fs::canonicalize(p).ok())
}

/// How many programs hold the card now.
fn on_the_card() -> usize {
    let said = Command::new("nvidia-smi").args(["--query-compute-apps=pid", "--format=csv,noheader"]).output();
    said.map_or(0, |o| String::from_utf8_lossy(&o.stdout).lines().filter(|l| !l.trim().is_empty()).count())
}

pub fn run(command: &[String], first: bool) -> Res<()> {
    let dir = std::env::temp_dir().join(format!("stoked-time-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(io_err(&dir))?;
    let program = program(&command[0]).ok_or_else(|| fail(format!("no program {}", command[0])))?;
    let (sampler, code, reader) = (dir.join("sampler.so"), dir.join("sampler.c"), dir.join("time.py"));
    for (to, text) in [(&code, include_str!("time_sampler.c")), (&reader, include_str!("time.py"))] {
        std::fs::write(to, text).map_err(io_err(to))?;
    }
    let quietly = |c: &mut Command| -> Res<()> {
        let o = c
            .stdin(Stdio::null())
            .output()
            .map_err(|e| fail(format!("{}: {e}. {NEEDS}", c.get_program().to_string_lossy())))?;
        if o.status.success() {
            Ok(())
        } else {
            Err(fail(format!(
                "{} failed: {}",
                c.get_program().to_string_lossy(),
                String::from_utf8_lossy(&o.stderr).trim()
            )))
        }
    };
    quietly(
        Command::new("cc").args(["-O2", "-shared", "-fPIC", "-o"]).arg(&sampler).arg(&code).args(["-ldl", "-lrt"]),
    )?;
    quietly(Command::new("nsys").arg("--version"))?;

    // Each run starts with an empty store of results: a result that is only fetched shows nothing. Compiled kernels
    // stay, unless the first start is asked for.
    let store = dir.join("results");
    let timed = |what: &str, mut c: Command| -> Res<f64> {
        let _ = std::fs::remove_dir_all(&store);
        let log = dir.join(format!("{what}.txt"));
        let out = std::fs::File::create(&log).map_err(io_err(&log))?;
        let err = out.try_clone().map_err(io_err(&log))?;
        c.stdin(Stdio::null()).stdout(out).stderr(err).env("STOKED_CACHE", &store);
        if first {
            c.env("STOKED_SHADERS", dir.join("kernels"));
        }
        let start = Instant::now();
        let end = c.status().map_err(|e| fail(format!("{}: {e}. {NEEDS}", c.get_program().to_string_lossy())))?;
        if !end.success() {
            return Err(fail(format!("the command failed ({end}) in the {what} run; its output: {}", log.display())));
        }
        Ok(start.elapsed().as_secs_f64() * 1e3)
    };
    let bare = || {
        let mut c = Command::new(&command[0]);
        c.args(&command[1..]);
        c
    };
    let mut others = on_the_card();
    let first_ms = if first { Some(timed("first", bare())?) } else { None };
    let plain_ms = timed("plain", bare())?;
    others = others.max(on_the_card());
    let (trace, samples) = (dir.join("trace"), dir.join("samples.bin"));
    // Left while OptiX still built: nsys has lost part of its list. Let OptiX finish once, then trace anew.
    let left = dir.join("samples.bin.left");
    let traced = || -> Result<bool, Vec<Diagnostic>> {
        let _ = std::fs::remove_file(&left);
        let mut c = Command::new("nsys");
        c.args(["profile", "-t", "cuda", "-s", "none", "--force-overwrite", "true", "-e"])
            .arg(format!(
                "SAMPLES={},SAMPLES_OF={},LD_PRELOAD={}",
                samples.display(),
                program.display(),
                sampler.display()
            ))
            .arg("-o")
            .arg(&trace)
            .arg(&program)
            .args(&command[1..]);
        timed("traced", c)?;
        Ok(!left.exists())
    };
    if !traced()? {
        eprintln!(
            "the command ended while OptiX was still building its program, so the trace is cut short; waiting for OptiX once, about a minute, then tracing again"
        );
        let mut c = bare();
        c.env("STOKED_NV_RAYS", "laid");
        timed("waiting", c)?;
        if !traced()? {
            return Err(fail(
                "the command still ends before OptiX has built its program: run `stoked doctor` once, then try again",
            ));
        }
    }
    others = others.max(on_the_card());
    let _ = std::fs::remove_dir_all(&store);
    if !samples.exists() {
        return Err(fail(format!(
            "{} left no samples: name the program itself, not a script that starts it",
            program.display()
        )));
    }
    let runs = dir.join("runs.json");
    std::fs::write(&runs, serde_json::json!({ "command": command, "program": program, "first_ms": first_ms, "plain_ms": plain_ms, "others": others }).to_string()).map_err(io_err(&runs))?;
    let file = |end: &str| -> PathBuf { Path::new(&trace).with_extension(end) };
    quietly(
        Command::new("nsys")
            .args(["export", "--type", "sqlite", "--force-overwrite", "true", "-o"])
            .arg(file("sqlite"))
            .arg(file("nsys-rep")),
    )?;
    let end =
        Command::new("python3").arg(&reader).arg(&dir).status().map_err(|e| fail(format!("python3: {e}. {NEEDS}")))?;
    if end.success() { Ok(()) } else { Err(fail("the trace could not be read")) }
}
