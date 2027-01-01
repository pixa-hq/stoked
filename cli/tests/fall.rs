//! `stoked fall` on a block that drops freely, against film places worked out by hand.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use serde_json::{Value, json};
use std::{path::PathBuf, process::Command};

struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_falling_block_is_held_against_film() {
    let d = Folder(std::env::temp_dir().join(format!("stoked-fall-{}", std::process::id())));
    std::fs::create_dir_all(&d.0).unwrap();
    let put = |name: &str, v: &Value| {
        let p = d.0.join(name);
        std::fs::write(&p, v.to_string()).unwrap();
        p.display().to_string()
    };
    let block = |path: &str, at: [f64; 3], half: [f64; 3]| {
        json!({"path": path, "material": "m", "poses": [{"p": at, "q": [0, 0, 0, 1]}],
        "points": (0..8).map(|k| [[-half[0], half[0]][k & 1], [-half[1], half[1]][k >> 1 & 1], [-half[2], half[2]][k >> 2]]).collect::<Vec<_>>(),
        "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
    };
    // The camera looks along +Y from 20 m away. 1000 rows show 20 m there, so 1 m is 50 px at the middle of the block,
    // and 51.28 at its front.
    let h = 0.5f64.sqrt();
    put(
        "set.scene.json",
        &json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 25], "size": [1600, 1000], "ambient": [1, 1, 1], "materials": {"m": {"base_color": [1, 1, 1], "roughness": 1, "metallic": 0}},
        "cameras": [{"path": "/Camera", "vfov_rad": 2.0 * 0.5f64.atan(), "poses": [{"p": [0, -20, 10], "q": [h, 0, 0, h]}]}], "lights": [], "objects": [block("/Set/Rock.1", [0.0, 0.0, 14.0], [0.5; 3]), block("/Set/Rock.2", [4.0, 0.0, 14.0], [0.5; 3]), block("/Set/Loose", [-6.0, 0.0, 14.0], [0.5; 3]),
            block("/Set/Stand.1", [0.0, 0.0, 6.75], [0.4, 0.4, 6.75]), block("/Set/Stand.2", [4.0, 0.0, 6.75], [0.4, 0.4, 6.75]), block("/Set/Ground", [0.0, 0.0, -1.0], [30.0, 30.0, 1.0])]}),
    );
    let shot = put(
        "shot.json",
        &json!({"scene": "set.blend", "steps": {"cut": {"do": "fracture", "of": ["/Set/Rock*", "/Set/Stand*", "/Set/Loose"], "size": 20}, "drop": {"do": "rigid", "pieces": "cut", "on": ["/Set/Ground"], "strength": 5e7, "shear": 5e7,
        "charges": [{"frame": 2, "min": [-9, -9, -1], "max": [9, 9, 13.6], "of": ["/Set/Stand*"], "crush": true}]}}}),
    );
    let (g, k) = (9.81, 1000.0 / 19.5);
    let down = |frame: i32| 0.5 * g * (f64::from(frame - 1) / 24.0).powi(2);
    // The film is twice as large and shows the picture from (100, 40) on. Its second rock falls half as fast.
    let film = |x: f64, slow: f64| {
        (1..=25)
            .step_by(4)
            .map(|f| json!([f + 10, 100.0 + 2.0 * (800.0 + x * k), 40.0 + 2.0 * (500.0 - (4.0 - slow * down(f)) * k)]))
            .collect::<Vec<_>>()
    };
    let points = put(
        "tracks.json",
        &json!({"crop": [100, 40, 3200, 2000], "shift": -10, "points": {"left": {"film": film(0.0, 1.0)}, "right": {"on": "/Set/Rock.2", "at": [4, -0.5, 14], "film": film(4.0, 0.5)}}}),
    );
    let out = d.0.join("out").display().to_string();
    let run = |args: &[&str]| -> Value {
        let o = Command::new(env!("CARGO_BIN_EXE_stoked"))
            .arg("fall")
            .arg(&shot)
            .args(args)
            .args(["--out", &out])
            .env("STOKED_CACHE", d.0.join("cache"))
            .output()
            .unwrap();
        serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&o.stderr)))
    };
    let v = run(&["--points", &points, "--frames", "1,13,25"]);
    let (left, right) = (&v["points"]["left"], &v["points"]["right"]);
    // Found by its place in the picture alone.
    assert_eq!(left["on"], "/Set/Rock.1/0", "{v:#}");
    // The solver takes a frame in four steps, which is good to a few percent of a second's fall.
    assert!(
        left["mean_miss_px"]["both"].as_f64().unwrap() < 15.0 && left["mean_miss_px"]["right"].as_f64().unwrap() < 0.1,
        "{left}"
    );
    let want = 2.0 * k * (0.0 + down(25));
    assert!((left["down_ours"][2].as_f64().unwrap() / want - 1.0).abs() < 0.05, "{left}, {want}");
    // Half as fast in the film: at the end it is off by half the fall.
    let end: Value = serde_json::from_str(&std::fs::read_to_string(v["file"].as_str().unwrap()).unwrap()).unwrap();
    let miss = end["points"]["right"]["frames"][24]["miss_px"].as_f64().unwrap();
    assert!((miss / (want / 2.0) - 1.0).abs() < 0.1, "{miss}");
    assert!(
        v["worst"]["point"] == "right"
            && v["worst"]["frame"] == 25
            && right["starts"]["film"].as_i64() >= right["starts"]["ours"].as_i64()
    );
    // Without film: meters, and the finished step is used again.
    let v = run(&["--of", "/Set/Rock.2", "--frames", "1,25"]);
    let p = &v["points"]["/Set/Rock.2"];
    assert!(
        (p["z_m"][1].as_f64().unwrap() + down(25)).abs() < 0.25 && p["x_m"][1].as_f64().unwrap().abs() < 0.01,
        "{p}"
    );
    assert!(v["points"].as_object().unwrap().len() == 1 && v["steps"]["drop"]["saved"] == true, "{v:#}");
    assert!(v["steps"]["drop"]["cache"].as_str().unwrap().contains("cache/steps/"));
    // One was loose from the start, and the report says so.
    assert!(v["warnings"][0].as_str().unwrap().contains("1 of 5 pieces have no joint"), "{v:#}");
    assert!(run(&["--of", "/Set/Nothing"]).to_string().contains("NO_OBJECT"));
}
