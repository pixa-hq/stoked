//! `stoked study` and `stoked compare` on a small clip made here.
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run(args: &[&str]) -> (bool, Value) {
    let o = Command::new(env!("CARGO_BIN_EXE_stoked")).args(args).output().unwrap();
    (
        o.status.success(),
        serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&o.stderr))),
    )
}
/// A checkered block that slides right from frame 12 on, before a speckled wall.
fn clip(dir: &Path, speed: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let (w, h) = (240, 160);
    for k in 0..40usize {
        let x0 = 60 + k.saturating_sub(12) * speed;
        let f: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let inside = x >= x0 && x < x0 + 60 && (50..110).contains(&y);
                let c = if inside {
                    let (u, v) = ((x - x0) / 8, y / 8);
                    60 + (u * 37 + v * 91 + u * v * 13) % 180
                } else {
                    90 + (x / 6 * 53 + y / 6 * 97 + (x / 6) * (y / 6) * 7) % 50
                };
                [c as u8; 3]
            })
            .collect();
        stoked_io::write_png(&dir.join(format!("{:03}.png", k)), w, h, &f).unwrap();
    }
}

#[test]
fn a_render_is_held_against_footage() {
    let d = Folder(std::env::temp_dir().join(format!("stoked-footage-{}", std::process::id())));
    let (a, b, out) = (d.0.join("render"), d.0.join("film"), d.0.join("out"));
    clip(&a, 1);
    clip(&b, 2);
    let (a, b, out) = (a.to_str().unwrap(), b.to_str().unwrap(), out.to_str().unwrap());
    let (ok, v) = run(&["compare", a, b, "--start", "0", "--region", "block=0.25,0.31,0.25,0.38", "--out", out]);
    assert!(ok, "{v}");
    // The answer is short: sentences, and streams in stretches of time. The file, and `--full`, have the numbers.
    assert!(
        v["differences"].as_array().unwrap().iter().all(|d| d["say"].is_string() && d.get("noise").is_none())
            && v["streams"].get("every_place").is_none()
            && v["streams"]["by_window"].is_array(),
        "{v:#}"
    );
    let short = v.to_string().len();
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(v["files"]["everything"].as_str().unwrap()).unwrap()).unwrap();
    assert!(v["streams"]["every_place"].is_array() && v["events"].is_object());
    let m = v["differences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["what"] == "motion" && f["place"] == "block")
        .unwrap_or_else(|| panic!("{v:#}"));
    assert!(
        (m["film"].as_f64().unwrap() / m["render"].as_f64().unwrap() - 2.0).abs() < 0.2 && m["unit"] == "px right",
        "{m}"
    );
    let (ok, v) = run(&["compare", a, b, "--start", "0", "--full", "--window", "0.4", "--out", out]);
    assert!(ok && v.to_string().len() > short && v["streams"]["every_place"].is_array(), "{v}");
    let (ok, wrong) = run(&["compare", a, b, "--window", "0"]);
    assert!(!ok && wrong.to_string().contains("BAD_WINDOW"), "{wrong}");
    for k in ["sheet", "measured", "curves", "everything"] {
        assert!(Path::new(v["files"][k].as_str().unwrap()).exists());
    }

    let (ok, v) = run(&["study", b, "--out", out]);
    assert!(ok, "{v}");
    assert_eq!(v["footage"]["size"], serde_json::json!([240, 160]));
    let e = v["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["what"].as_str().unwrap().contains("starts to move"))
        .unwrap();
    assert!((e["at_s"].as_f64().unwrap() - 0.5).abs() < 0.15, "{e}");
    assert!(Path::new(v["files"]["sheet"].as_str().unwrap()).exists());

    let (ok, v) = run(&["compare", a, "/nowhere/film.mp4"]);
    assert!(!ok && v.to_string().contains("NO_CLIP"), "{v}");
    let (ok, v) = run(&["study", b, "--region", "0,0,1,1"]);
    assert!(!ok && v.to_string().contains("needs a name"), "{v}");
}

/// `stoked side` needs no Python of one's own: film and render go the same way at different speeds, and it says so.
#[test]
fn film_and_render_side_by_side() {
    let d = Folder(std::env::temp_dir().join(format!("stoked-side-{}", std::process::id())));
    for (name, speed) in [("film", 1), ("render", 0)] {
        clip(&d.0.join(name), speed);
        for k in 1..40 {
            let at = |digits: usize| d.0.join(name).join(format!("{k:0digits$}.png"));
            std::fs::rename(at(3), at(4)).unwrap();
        }
        std::fs::remove_file(d.0.join(name).join("000.png")).unwrap();
    }
    let side = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_stoked")).arg("side").args(args).current_dir(&d.0).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    assert!(side(&["pairs", "film", "render", "sheet.png", "--frames", "14,20"]).contains("sheet.png"));
    assert!(d.0.join("sheet.png").exists());
    // A pixel of 240 a frame is 96 of 960 a second.
    let told = side(&["motion", "film", "render", "--frames", "14,18", "--grid", "1x1"]);
    let row = told.lines().last().unwrap();
    let right: f64 = row.split('|').nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
    assert!((right - 96.0).abs() < 8.0 && row.ends_with("nothing moves"), "{told}");
}
