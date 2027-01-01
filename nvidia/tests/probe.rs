//! Known faults, each put before the instrument that should find it, and a healthy run that must stay silent.
#![cfg(target_os = "linux")]
use std::process::Command;
fn ask(mode: &str, fault: &str, more: &[(&str, &str)]) -> String {
    let exe = std::env::current_exe().unwrap();
    let build =
        exe.ancestors().find(|p| p.ends_with("release") || p.ends_with("debug")).unwrap().join("examples/planted");
    let mut c = Command::new(&build);
    c.arg(fault).env("STOKED_PROBE", mode);
    for (k, v) in more {
        c.env(format!("STOKED_PROBE_{k}"), v);
    }
    let o = c.output().unwrap_or_else(|e| {
        panic!("{}: {e}; build it with `cargo build --release -p stoked-nvidia --example planted`", build.display())
    });
    let s = String::from_utf8_lossy(&o.stderr).into_owned();
    println!("--- {mode} on {fault}\n{s}");
    s
}
#[test]
fn healthy_runs_stay_silent() {
    for m in ["first", "repeat", "jumps", "outside", "races", "wide", "own", "unset"] {
        let s = ask(m, "healthy", &[]);
        assert!(s.contains("0 findings") && (!s.contains("MAYBE") || s.contains("MAYBE none")), "{m}: {s}");
    }
}
#[test]
fn a_sum_past_its_limit() {
    let s = ask("first", "sum", &[]);
    assert!(
        s.contains("whole-number sum")
            && s.contains("add/sum")
            && s.contains("number 51 of `add`")
            && s.contains("16 threads"),
        "{s}"
    );
}
#[test]
fn a_buffer_not_cleared() {
    let s = ask("first", "stale", &[]);
    assert!(s.contains("whole-number sum") && s.contains("add/sum") && !s.contains("number 1 of `add`"), "{s}");
}
#[test]
fn a_wrong_sign_and_what_it_was_read_from() {
    let s = ask("first", "sign", &[]);
    assert!(
        s.contains("not a number")
            && s.contains("mean/out")
            && s.contains("number 51 of `mean`")
            && s.contains("`sum` (int)"),
        "{s}"
    );
    // One question further back: who wrote the negative sum.
    let at = s.lines().find(|l| l.contains("`sum` (int)")).unwrap().split_whitespace().next().unwrap().to_string();
    let n = s.split("launch ").nth(1).unwrap().split(',').next().unwrap().to_string();
    let w = ask("why", "sign", &[("AT", &format!("{at}@{n}"))]);
    assert!(w.contains("number 51 of `add`") && w.contains("16 threads"), "{w}");
}
/// Launched twice this race gives the same bits on an L40S: `repeat` alone would clear it. Only `races` is asked for
/// it.
#[test]
fn threads_that_race() {
    let s = ask("races", "race", &[]);
    assert!(s.contains("RACE next/x"), "{s}");
}
#[test]
fn a_read_past_the_end() {
    let s = ask("outside", "outside", &[]);
    assert!(s.contains("OUTSIDE `sum`") && s.contains("element 25") && s.contains("holds 256"), "{s}");
}
#[test]
fn memory_nobody_wrote() {
    let s = ask("first", "unwritten", &[("FILL", "255")]);
    assert!(s.contains("not a number") && s.contains("use/out"), "{s}");
}
#[test]
fn a_test_on_the_edge() {
    let s = ask("jumps", "edge", &[]);
    assert!(s.contains("JUMPS wall/out"), "{s}");
}
/// A small number added to a large one and taken out again: the same bits every time, on every card, and wrong.
#[test]
fn digits_that_are_lost() {
    let s = ask("wide", "digits", &[]);
    assert!(s.contains("IMPRECISE") && s.contains("lost/out"), "{s}");
}
#[test]
fn the_wrong_program_stops_the_run() {
    let s = ask("first", "healthy", &[("MUST", "add:bead[i].m * share&&&mean:-prec-div=true")]);
    assert!(s.contains("0 findings") && !s.contains("WRONG"), "{s}");
    for m in ["add:bead[i].m * 2", "mean:-prec-div=false", "gone:x"] {
        let s = ask("first", "healthy", &[("MUST", m)]);
        assert!(s.contains("WRONG PROGRAM"), "{m}: {s}");
    }
}
/// "No finding" must never mean "did not run".
#[test]
fn silence_is_told_from_not_looking() {
    for what in ["first", "jumps", "repeat", "outside", "races", "wide"] {
        let s = ask(what, "healthy", &[]);
        assert!(s.contains("LOOKED AT ") && !s.contains("NOTHING"), "{what}: {s}");
    }
    for what in ["first", "outside", "wide"] {
        let s = ask(what, "healthy", &[("KERNELS", "nobody")]);
        assert!(s.contains("NOTHING CHECKED") && s.contains("no kernel `nobody`"), "{what}: {s}");
        let s = ask(what, "healthy", &[("WINDOW", "add:100000-100001")]);
        assert!(s.contains("NOTHING CHECKED") && s.contains("never began"), "{what}: {s}");
    }
}
/// Another build of the same program: last digits are no finding, one wrong element is.
#[test]
fn two_builds_of_one_kernel() {
    let s = ask("builds", "healthy", &[("WITH", "--Ofast-compile=max")]);
    assert!(s.contains("0 findings") && s.contains("LOOKED AT ") && s.contains("BUILDS compiler"), "{s}");
    let s = ask("builds", "healthy", &[("WITH", "-DOTHER_BUILD")]);
    assert!(
        s.contains("BUILDS DIFFER mean/out")
            && s.contains("element 77")
            && s.contains("1 finding:") | s.contains("1 finding\n"),
        "{s}"
    );
    // Its own test on the edge is no fault of the other build.
    let s = ask("builds", "edge", &[("WITH", "-fmad=false")]);
    assert!(!s.contains("BUILDS DIFFER"), "{s}");
    let s = ask("builds", "healthy", &[("WITH", "-w")]);
    assert!(s.contains("very same build"), "{s}");
}
/// A thread that reads its own memory before it writes there may find the same every time: `repeat` alone would clear
/// it.
#[test]
fn own_memory_read_too_early() {
    let s = ask("own", "own", &[]);
    assert!(s.contains("OWN MEMORY") && s.contains("own/out"), "{s}");
}
