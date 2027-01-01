//! Stoked stops before it takes the computer down with it. A box a thousand times too large, or a fault of ours, would
//! otherwise fill memory and then the disk until nothing answers any more.
use std::time::Duration;
use stoked_core::diag::Diagnostic;

const GB: f64 = (1u64 << 30) as f64;
/// Share of the computer's memory that Stoked and the programs it started may hold.
const MOST: f64 = 0.85;
/// With less than this left for everybody, whoever holds a `LARGE` share has to go: several runs at once, each within
/// its own bounds, can fill a computer too.
const LEFT: f64 = 0.05;
const LARGE: f64 = 0.25;

/// Why to stop, if so. Bytes: held by us, the computer's, free for everybody, and how much the user allows.
fn verdict(held: f64, total: f64, free: f64, allowed: Option<f64>) -> Option<String> {
    let most = allowed.unwrap_or(MOST * total);
    let all = total / GB;
    if held > most {
        Some(format!(
            "Stoked holds {:.0} GB of memory; it may hold {:.0} of this computer's {all:.0}",
            held / GB,
            most / GB
        ))
    } else if held > LARGE * total && free < LEFT * total {
        Some(format!(
            "Stoked holds {:.0} GB of memory and the computer has next to none left of its {all:.0}",
            held / GB
        ))
    } else {
        None
    }
}

/// Look five times a second, for as long as the program runs.
pub fn watch() {
    let allowed = std::env::var("STOKED_MEMORY_GB").ok().and_then(|x| x.parse::<f64>().ok()).map(|x| x * GB);
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let family = family();
            let held: f64 = family.iter().map(|p| system::held(*p)).sum();
            let Some((total, free)) = system::memory() else { return };
            let Some(why) = verdict(held, total, free, allowed) else { continue };
            let why = format!(
                "{why}. Take larger `cell`s, a smaller box or a smaller --percent, or run fewer at a time; STOKED_MEMORY_GB=N allows N GB"
            );
            eprintln!("{}", Diagnostic::error("OUT_OF_MEMORY", "memory", why));
            for p in family.iter().filter(|p| **p != std::process::id()) {
                // SAFETY: only programs that this one started.
                unsafe { kill(*p as i32, 9) };
            }
            // Nothing is tidied up: what hangs on to the memory may be what would have to answer.
            // SAFETY: it ends the program, whatever its other threads do.
            unsafe { _exit(1) };
        }
    });
}

unsafe extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
    fn _exit(code: i32) -> !;
}

#[cfg(target_os = "macos")]
mod system {
    use std::ffi::{CStr, c_char, c_int, c_void};
    unsafe extern "C" {
        fn proc_pid_rusage(pid: c_int, kind: c_int, to: *mut c_void) -> c_int;
        fn proc_listchildpids(parent: c_int, to: *mut c_void, size: c_int) -> c_int;
        fn sysctlbyname(name: *const c_char, to: *mut c_void, size: *mut usize, new: *mut c_void, len: usize) -> c_int;
    }
    /// What Activity Monitor calls its memory: compressed, swapped out and the graphics card's included.
    pub fn held(pid: u32) -> f64 {
        // rusage_info_v0: a uuid of 16 bytes, then numbers of 8; ri_phys_footprint is the eighth of them.
        let mut told = [0u64; 12];
        // SAFETY: the structure has 96 bytes.
        if unsafe { proc_pid_rusage(pid as c_int, 0, told.as_mut_ptr().cast()) } == 0 { told[9] as f64 } else { 0.0 }
    }
    pub fn children(pid: u32) -> Vec<u32> {
        let mut told = [0i32; 64];
        // SAFETY: it writes no more than it is told there is room for.
        let n = unsafe { proc_listchildpids(pid as c_int, told.as_mut_ptr().cast(), size_of_val(&told) as c_int) };
        told.iter().take(n.max(0) as usize).filter(|p| **p > 0).map(|p| *p as u32).collect()
    }
    fn number<T: Default>(name: &CStr) -> Option<T> {
        let (mut x, mut size) = (T::default(), size_of::<T>());
        // SAFETY: `size` says how much room `x` has.
        let r = unsafe { sysctlbyname(name.as_ptr(), (&raw mut x).cast(), &mut size, std::ptr::null_mut(), 0) };
        (r == 0).then_some(x)
    }
    /// The computer's memory, and how much of it is free or can be freed without harm.
    pub fn memory() -> Option<(f64, f64)> {
        let total = number::<u64>(c"hw.memsize")? as f64;
        Some((total, number::<i32>(c"kern.memorystatus_level").map_or(total, |x| x as f64 / 100.0 * total)))
    }
}
#[cfg(not(target_os = "macos"))]
mod system {
    fn kilobytes(file: &str, names: &[&str]) -> Option<f64> {
        let text = std::fs::read_to_string(file).ok()?;
        let of = |l: &str| l.split_whitespace().nth(1).and_then(|x| x.parse::<f64>().ok());
        Some(text.lines().filter(|l| names.iter().any(|n| l.starts_with(n))).filter_map(of).sum::<f64>() * 1024.0)
    }
    pub fn held(pid: u32) -> f64 {
        // Files others have open too, and the card's memory mapped here, are not ours to count.
        kilobytes(&format!("/proc/{pid}/status"), &["RssAnon:", "VmSwap:"]).unwrap_or(0.0)
    }
    pub fn children(pid: u32) -> Vec<u32> {
        let Ok(threads) = std::fs::read_dir(format!("/proc/{pid}/task")) else { return vec![] };
        let told = threads.flatten().filter_map(|t| std::fs::read_to_string(t.path().join("children")).ok());
        told.flat_map(|t| t.split_whitespace().filter_map(|x| x.parse().ok()).collect::<Vec<u32>>()).collect()
    }
    pub fn memory() -> Option<(f64, f64)> {
        let of = |n: &str| kilobytes("/proc/meminfo", &[n]);
        Some((of("MemTotal:").filter(|x| *x > 0.0)?, of("MemAvailable:")?))
    }
}

/// This program and all it started, and what those started.
fn family() -> Vec<u32> {
    let mut all = vec![std::process::id()];
    let mut k = 0;
    while k < all.len() && all.len() < 256 {
        all.extend(system::children(all[k]));
        k += 1;
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stops_in_time_and_not_before() {
        let v = |held: f64, free: f64, allowed| verdict(held * GB, 64.0 * GB, free * GB, allowed).is_some();
        assert!(!v(40.0, 10.0, None) && v(56.0, 10.0, None));
        // Two runs of 30 GB each: both are too much together. One that holds little is not to blame.
        assert!(v(30.0, 2.0, None) && !v(4.0, 2.0, None));
        assert!(v(9.0, 50.0, Some(8.0 * GB)) && !v(58.0, 50.0, Some(60.0 * GB)));
    }
    #[test]
    fn it_sees_what_is_held_here_and_by_children() {
        let before = system::held(std::process::id());
        let block = vec![1u8; 300 << 20];
        let now = system::held(std::process::id());
        assert!(now - before > 0.25 * GB, "{before} {now}");
        assert_eq!(std::hint::black_box(&block)[7], 1);
        let (total, free) = system::memory().unwrap();
        assert!(total > GB && free > 0.0 && free <= total, "{total} {free}");
        let mut child = std::process::Command::new("sleep").arg("20").spawn().unwrap();
        assert!(family().contains(&child.id()));
        // SAFETY: a program of ours.
        unsafe { kill(child.id() as i32, 9) };
        child.wait().unwrap();
    }
}
