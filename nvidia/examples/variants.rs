//! `variants FOLDER`: do the instruments' variants of these Metal programs compile? STOKED_PROBE_SOURCES=FOLDER with
//! any instrument on writes them there.
#[cfg(target_os = "linux")]
fn main() {
    let folder = std::env::args().nth(1).expect("a folder");
    let mut all: Vec<_> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()).collect();
    all.sort();
    for f in all {
        let s = std::fs::read_to_string(&f).unwrap();
        let k = s.split("kernel void ").nth(1).and_then(|k| k.split('(').next()).unwrap_or("?");
        for (name, r) in ["seen", "wide"].iter().zip(stoked_nvidia::check_variants(&s)) {
            match r {
                Ok(()) => println!("{name} ok {k}"),
                Err(e) => println!(
                    "{name} FAILS {k} {}\n{}",
                    f.display(),
                    e.lines().filter(|l| l.contains("error")).take(12).collect::<Vec<_>>().join("\n")
                ),
            }
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
