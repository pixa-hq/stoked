//! `stoked probe`: put an instrument on any command that uses the card. The instruments live in nvidia/src/probe.rs and
//! are told by the environment; here is only the asking and the answer. See docs/instruments.md.
use crate::{Res, io_err};
use stoked_core::Diagnostic;

const NEXT: &str = "Examples:\n  stoked probe launches -- stoked shoot room.metal --draft\n  stoked probe time -- stoked shoot room.metal --draft\n  stoked probe first --go -- stoked shoot room.metal --draft\n  stoked probe why --at m402+400576:16@64578 -- (the same command)\n  stoked probe jumps --window bound:185-188 --kernels touch,solve -- stoked fall shot.json\nCaches hide launches: point STOKED_CACHE at an empty folder. How to read the answers: docs/instruments.md";
#[derive(clap::Args)]
#[command(after_help = NEXT)]
pub struct Ask {
    /// first: the first number out of the ordinary, who wrote it and from what. why: who wrote an element last, and
    /// from what. jumps: outputs that change by far more than the last digit when the inputs change by it. repeat:
    /// launches that leave other results the second time (same bits twice do not clear a race). wide: outputs that
    /// come out otherwise when reckoned in double from the same floats. races: words that one thread changes while
    /// another touches them. outside: who reads or writes past the ends of a buffer. own: outputs that depend on what
    /// lay in the threads' own memory before they wrote there. launches: what runs, and how often. builds: the same
    /// launch by two builds of its kernel (--with), and where they differ by more than rounding. unset: by the
    /// compiled text alone, kernels that may read their own memory before they write it (memory only, not values in
    /// registers); with --with, those that only one build has. time: where every second of the command goes, on the
    /// card and beside it. Runs it twice, with an empty store of results each time.
    #[arg(value_parser = ["first", "why", "jumps", "repeat", "wide", "outside", "races", "trail", "launches", "time", "builds", "own", "unset"])]
    what: String,
    /// Look only from the A-th to the B-th launch of a kernel, `settle:330-340`, then stop. Count steps by a kernel
    /// that runs once a step.
    #[arg(long)]
    window: Option<String>,
    /// For `launches`: count the rounds of every loop between two launches of this kernel.
    #[arg(long)]
    per: Option<String>,
    /// For `builds` and `unset`: the other build. The path of another libnvrtc.so, or compiler options in one word
    /// group, `--with='--Ofast-compile=max'`, or both.
    #[arg(long, required_if_eq("what", "builds"), allow_hyphen_values = true)]
    with: Option<String>,
    /// Look only at the first N launches of each kernel, then at number 8, 16, 32 and so on. For the slow ones: jumps,
    /// repeat, wide, builds.
    #[arg(long)]
    thin: Option<usize>,
    /// Look only at these kernels.
    #[arg(long, value_delimiter = ',')]
    kernels: Vec<String>,
    /// Go past findings already known, by the name printed: `gather/sum`.
    #[arg(long, value_delimiter = ',')]
    skip: Vec<String>,
    /// For `why`: element and launch as printed, mSERIAL+BYTE:SIZE@LAUNCH.
    #[arg(long, required_if_eq("what", "why"))]
    at: Option<String>,
    /// For `why`: how many launches back to look.
    #[arg(long, default_value_t = 3000)]
    back: usize,
    /// For `first`: do not stop at the first finding; one of each kind, to the end.
    #[arg(long)]
    go: bool,
    /// Fill new private memory with this byte. 255 makes numbers that are none, so that `first` finds who reads what
    /// nobody wrote.
    #[arg(long)]
    fill: Option<u8>,
    /// The program that runs a kernel must hold this text or compiler option, or the run stops: `touch:most > 0 && len
    /// <= most`, `touch:-prec-div=false`. Put it on every run of a variant. Repeatable.
    #[arg(long)]
    must: Vec<String>,
    /// For `time`: one more run before the others, with no kernel compiled yet, as on a new machine.
    #[arg(long)]
    first: bool,
    /// The command to watch.
    #[arg(last = true, required = true)]
    command: Vec<String>,
}
pub fn run(a: &Ask) -> Res<()> {
    let fail = |m: String| vec![Diagnostic::error("PROBE", a.what.clone(), m)];
    if !cfg!(target_os = "linux") {
        return Err(fail("the instruments sit in the layer for NVIDIA cards; under Metal there is none yet. Run this on the NVIDIA machine.".into()));
    }
    if a.what == "time" {
        return crate::time::run(&a.command, a.first);
    }
    let dir = std::env::temp_dir().join(format!("stoked-probe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(io_err(&dir))?;
    let (answer, log) = (dir.join("answer.txt"), dir.join("output.txt"));
    let file = std::fs::File::create(&log).map_err(io_err(&log))?;
    let other = file.try_clone().map_err(io_err(&log))?;
    let mut c = std::process::Command::new(&a.command[0]);
    c.args(&a.command[1..])
        .stdout(file)
        .stderr(other)
        .env("STOKED_PROBE", &a.what)
        .env("STOKED_PROBE_OUT", &answer)
        .env("STOKED_PROBE_BACK", a.back.to_string());
    for (k, v) in [
        ("PER", a.per.clone()),
        ("WITH", a.with.clone()),
        ("THIN", a.thin.map(|x| x.to_string())),
        ("WINDOW", a.window.clone()),
        ("KERNELS", Some(a.kernels.join(","))),
        ("SKIP", Some(a.skip.join(","))),
        ("AT", a.at.clone()),
        ("MUST", Some(a.must.join("&&&"))),
        ("GO", a.go.then(|| "1".into())),
        ("FILL", a.fill.map(|x| x.to_string())),
    ] {
        if let Some(v) = v.filter(|v| !v.is_empty()) {
            c.env(format!("STOKED_PROBE_{k}"), v);
        }
    }
    let end = c.status().map_err(|e| fail(format!("{}: {e}", a.command[0])))?;
    let said = std::fs::read_to_string(&answer).unwrap_or_default();
    let lines: Vec<&str> = said.lines().collect();
    if lines.is_empty() {
        let log = std::fs::read_to_string(&log).unwrap_or_default();
        let tail: Vec<&str> = log.lines().rev().take(8).collect();
        return Err(fail(format!(
            "no launch reached the card ({end}). The command said last:\n{}",
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        )));
    }
    // Never more than fits a glance; the end holds the count and what was not checked.
    let (head, tail) =
        if lines.len() > 64 { (&lines[..52], &lines[lines.len() - 11..]) } else { (&lines[..], &lines[..0]) };
    for l in head {
        println!("{l}");
    }
    if !tail.is_empty() {
        println!("... {} lines left out, all in {}", lines.len() - 63, answer.display());
        for l in tail {
            println!("{l}");
        }
    }
    if matches!(end.code(), Some(4 | 5))
        || said.contains("WRONG PROGRAM")
        || said.contains("NOTHING CHECKED")
        || said.contains("NOTHING RAN")
    {
        return Err(fail("no result".into()));
    }
    if !matches!(end.code(), Some(3..=5))
        && a.what != "launches"
        && !lines.iter().any(|l| l.starts_with("DONE") || l.starts_with("NOTHING"))
    {
        return Err(fail(format!(
            "UNFINISHED: the command ended ({end}) before the instrument could say what it had looked at. No finding means nothing here."
        )));
    }
    // The instrument itself ends the command with 3 once it has its answer.
    if !end.success() && !matches!(end.code(), Some(3..=5)) {
        println!("CARE the command itself failed ({end}); its output: {}", log.display());
    }
    Ok(())
}
