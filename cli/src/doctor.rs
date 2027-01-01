//! `stoked doctor`: is everything here that Stoked needs? Each fault comes with its cure.
use crate::blender;
use serde_json::{Value, json};
use std::{path::Path, process::Command};

/// One thing looked at. `need`: without it nothing works; otherwise only what `cure` says is missing.
struct Seen {
    what: &'static str,
    state: &'static str,
    found: String,
    cure: String,
}
fn good(what: &'static str, found: impl Into<String>) -> Seen {
    Seen { what, state: "ok", found: found.into(), cure: String::new() }
}
fn weak(what: &'static str, found: impl Into<String>, cure: impl Into<String>) -> Seen {
    Seen { what, state: "warning", found: found.into(), cure: cure.into() }
}
fn bad(what: &'static str, found: impl Into<String>, cure: impl Into<String>) -> Seen {
    Seen { what, state: "missing", found: found.into(), cure: cure.into() }
}

/// The first line a program says.
fn says(program: &Path, words: &[&str]) -> Result<String, String> {
    let out = Command::new(program).args(words).output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        Ok(text.lines().next().unwrap_or("").to_string())
    } else {
        Err(text.lines().last().unwrap_or("it stopped at once").to_string())
    }
}
/// Numbers in front of a version, `5.3` in "Blender 5.3.1".
fn version(said: &str) -> Option<(u32, u32)> {
    let word = said.split_whitespace().find(|w| w.starts_with(|c: char| c.is_ascii_digit()))?;
    let mut n = word.split('.').map(|x| x.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok());
    Some((n.next()??, n.next().flatten().unwrap_or(0)))
}
fn a_blender(all: &mut Vec<Seen>) {
    let get = "get Blender 5.3 from https://www.blender.org/download/, unpack it, and set STOKED_BLENDER to its folder";
    match blender::program() {
        Err(d) => all.push(bad("Blender", d[0].message.clone(), get)),
        Ok(p) => {
            let at = p.display();
            all.push(match says(&p, &["--version"]) {
                Err(e) => bad("Blender", format!("{at} does not start: {e}"), "run it by hand; if a library is missing, install it with your system's package manager (Blender needs libxkbcommon, libsm6, libxi6, libgl1 even without a window)"),
                Ok(v) => match version(&v) { Some((5, 3)) => good("Blender", format!("{v}, {at}")), _ => weak("Blender", format!("{v}, {at}"), format!("Stoked is tested with 5.3 only: {get}")) },
            });
            match blender::python() {
                Ok(p) => all.push(
                    match says(
                        &p,
                        &[
                            "-I",
                            "-c",
                            "import numpy, sys; print(sys.version.split()[0], 'with numpy', numpy.__version__)",
                        ],
                    ) {
                        Ok(v) => good("Blender's Python", format!("{v}, {}", p.display())),
                        Err(e) => bad("Blender's Python", e, get),
                    },
                ),
                Err(d) => all.push(bad("Blender's Python", d[0].message.clone(), get)),
            }
        }
    }
}
fn room(what: &'static str, dir: &Path, cure: &str) -> Seen {
    let file = dir.join(format!(".stoked-doctor-{}", std::process::id()));
    match std::fs::create_dir_all(dir)
        .and_then(|_| std::fs::write(&file, "x"))
        .and_then(|_| std::fs::remove_file(&file))
    {
        Ok(()) => good(what, dir.display().to_string()),
        Err(e) => bad(what, format!("{}: {e}", dir.display()), cure),
    }
}

const GB: f64 = (1u64 << 30) as f64;
/// Bytes of all files below a folder. Links are not followed.
fn size(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}
/// Free bytes on the disk of a folder, from what `df -Pk` prints.
fn free(df: &str) -> Option<u64> {
    df.lines().nth(1)?.split_whitespace().rev().nth(2)?.parse::<u64>().ok().map(|kb| kb * 1024)
}
/// The store: where it is, how large, and what is left on its disk.
fn store(dir: &Path) -> Seen {
    const WHAT: &str = "store for simulations";
    let there = room(WHAT, dir, "set STOKED_CACHE to a folder you may write in");
    if there.state != "ok" {
        return there;
    }
    let said = Command::new("df")
        .arg("-Pk")
        .arg(dir)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    filled(WHAT, dir, size(dir), free(&said))
}
fn filled(what: &'static str, dir: &Path, size: u64, free: Option<u64>) -> Seen {
    let held = format!("{}: {:.1} GB", dir.display(), size as f64 / GB);
    match free.map(|f| f as f64 / GB) {
        None => good(what, held + ", free space unknown"),
        Some(f) if f < 10.0 => weak(
            what,
            format!("{held}, {f:.1} GB free"),
            "long shots with sand or snow keep some GB for each draft. While nothing runs this folder may be deleted, or set STOKED_CACHE to a larger disk",
        ),
        Some(f) => good(what, format!("{held}, {f:.0} GB free")),
    }
}

#[cfg(target_os = "linux")]
fn card(all: &mut Vec<Seen>) {
    use stoked_nvidia::doctor as nv;
    let card = nv::card();
    match &card {
        Err(e) => all.push(bad("card", e.clone(), "Stoked needs an NVIDIA card and its driver. If `nvidia-smi` fails too, install the driver (580 or newer, with OptiX) and start the machine anew")),
        Ok(c) => all.push(if c.arch.0 < 7 { weak("card", format!("{}, {} GB", c.name, c.gigabytes), "older than any card Stoked was tried on") } else { good("card", format!("{}, {} GB", c.name, c.gigabytes)) }),
    }
    if card.is_ok() {
        let v = std::fs::read_to_string("/sys/module/nvidia/version").unwrap_or_default().trim().to_string();
        let major: u32 = v.split('.').next().and_then(|x| x.parse().ok()).unwrap_or(0);
        all.push(if major >= 580 { good("driver", v) } else { weak("driver", if v.is_empty() { "version unknown".into() } else { v }, "previews work, but Blender 5.3 draws finals on the card only with driver 580 or newer; docs/finals.md, \"NVIDIA\", has a way around") });
    }
    all.push(match nv::compiler() {
        Err(e) => bad("compiler (NVRTC)", e, "install the CUDA toolkit 12.8 (https://developer.nvidia.com/cuda-toolkit-archive); if it is not in /usr/local/cuda, set CUDA_HOME to its folder"),
        Ok((12, m)) => good("compiler (NVRTC)", format!("12.{m}")),
        Ok((v, m)) => weak("compiler (NVRTC)", format!("{v}.{m}"), "with 13.0 cloth does not repeat itself from run to run. Install the toolkit 12.8 beside it and set CUDA_HOME to that"),
    });
    all.push(match nv::rays() { Ok(()) => good("OptiX", nv::headers().unwrap_or_default()), Err(e) => bad("OptiX", e, "pictures need it. Headers: git clone --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev ~/optix-dev, then set OPTIX_HOME to ~/optix-dev. The library itself (libnvoptix.so.1) comes with the driver; in a container start it with the capability `graphics`") });
    if card.is_ok() && all.iter().all(|s| s.state != "missing") {
        all.push(match nv::trial() { Ok(()) => good("a small program on the card", "compiled, ran, and gave the right numbers"), Err(e) => bad("a small program on the card", e, "card, driver and compiler are there but do not work together: check that the driver is at least as new as the toolkit") });
    }
}
/// The ray tracing program in the form that draws fastest, which takes OptiX about a minute.
#[cfg(target_os = "linux")]
fn ahead(quick: bool) -> Seen {
    const WHAT: &str = "ray tracing program";
    if quick {
        return good(
            WHAT,
            "not built ahead (--quick): runs begin with a slower form and build this one beside their work",
        );
    }
    match stoked_render::gpu::build_ahead() {
        Ok(s) if s < 0.5 => good(WHAT, "built and stored"),
        Ok(s) => good(WHAT, format!("built in {s:.0} s and stored: once for this card, driver and version of Stoked")),
        Err(d) => weak(
            WHAT,
            d.message,
            "pictures may still work, more slowly; run `stoked doctor` again, and tell us what it says",
        ),
    }
}
#[cfg(target_os = "macos")]
fn card(all: &mut Vec<Seen>) {
    all.push(good("card", "Metal"));
}
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn card(all: &mut Vec<Seen>) {
    all.push(bad("system", std::env::consts::OS, "Stoked runs on Linux with an NVIDIA card and on macOS"));
}

pub fn run(quick: bool) -> Value {
    let mut all = vec![];
    card(&mut all);
    #[cfg(target_os = "linux")]
    if all.iter().all(|s| s.state != "missing") {
        all.push(ahead(quick));
    }
    #[cfg(not(target_os = "linux"))]
    let _ = quick;
    a_blender(&mut all);
    for (name, why) in [("ffmpeg", "clips"), ("ffprobe", "`study`, `match` and `compare`")] {
        all.push(match says(Path::new(name), &["-version"]) {
            Ok(v) => good(name, v.split(" Copyright").next().unwrap_or(&v).to_string()),
            Err(e) => weak(
                name,
                e,
                format!(
                    "{why} need it; pictures do not. Install it with your package manager, such as: apt install ffmpeg"
                ),
            ),
        });
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    match stoked_rigs::kept() {
        Some(d) => all.push(store(&d)),
        None => all.push(weak(
            "store for simulations",
            "none",
            "HOME is not set, so nothing is kept between runs; set STOKED_CACHE to a folder",
        )),
    }
    all.push(room("this folder", Path::new("."), "run stoked in a folder you may write in, or name one with --out"));
    let faults = all.iter().filter(|s| s.state == "missing").count();
    json!({"state": if faults == 0 { "ready" } else { "not ready" }, "seen": all.iter().map(|s| { let mut v = json!({"what": s.what, "state": s.state, "found": s.found}); if !s.cure.is_empty() { v["cure"] = json!(s.cure); } v }).collect::<Vec<_>>(),
        "next": if faults == 0 { "stoked new first --from wall" } else { "cure what is missing, then ask again" }})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn versions_are_read() {
        assert_eq!(
            (version("Blender 5.3.1"), version("ffmpeg version 6.1.1-3ubuntu5 Copyright"), version("none")),
            (Some((5, 3)), Some((6, 1)), None)
        );
    }
    #[test]
    fn a_full_disk_is_told() {
        let df =
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/vda1 128894896 96000000 9000000 75% /\n";
        assert_eq!((free(df), free("")), (Some(9_000_000 * 1024), None));
        let state = |free| filled("x", Path::new("/s"), 3 << 30, free).state;
        assert_eq!((state(free(df)), state(Some(11 << 30)), state(None)), ("warning", "ok", "ok"));
        let dir = std::env::temp_dir().join(format!("stoked-size-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::write(dir.join("a/one"), [0; 700]).unwrap();
        std::fs::write(dir.join("two"), [0; 50]).unwrap();
        assert_eq!(size(&dir), 750);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn a_folder_that_cannot_be_written_is_told() {
        assert_eq!(room("x", Path::new("/proc/nowhere"), "c").state, "missing");
    }
}
