//! Matching a set to footage, on made-up clips whose answer is known. Needs Blender and ffmpeg.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use std::process::Command;
#[path = "../src/blender.rs"]
mod blender;

#[test]
fn finds_the_camera_and_fits_the_set() {
    let (blender, python) =
        (blender::program().expect("this test needs Blender"), blender::python().expect("Blender's Python"));
    let dir = std::env::temp_dir().join(format!("stoked-match-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(python)
        .args(["-W", "ignore", "-B", concat!(env!("CARGO_MANIFEST_DIR"), "/../io/blender/test_match.py")])
        .arg(&dir)
        .arg(blender)
        .arg(env!("CARGO_BIN_EXE_stoked"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}
