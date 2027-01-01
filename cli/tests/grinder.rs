//! End-to-end checks through the real binary.
use serde_json::Value;
use std::{path::PathBuf, process::Command};

struct Bench(PathBuf);
impl Bench {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("stoked-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    fn run(&self, args: &[&str]) -> (bool, Value) {
        let o = Command::new(env!("CARGO_BIN_EXE_stoked")).arg("--store").arg(&self.0).args(args).output().unwrap();
        (
            o.status.success(),
            serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&o.stderr))),
        )
    }
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
const SHOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../shots/grinder/shot.json");

#[test]
fn thinning_removes_exactly_half_and_moves_nothing() {
    let b = Bench::new("thin");
    assert!(b.run(&["run", SHOT, "--as", "a"]).0);
    let (ok, v) = b.run(&["patch", "a", "--thin", "sparks:1041:0.5", "--as", "b"]);
    assert!(ok);
    let d = &v["against_parent"];
    assert_eq!((d["sparks"]["removed"].as_i64(), d["sparks"]["identical"].as_i64()), (Some(1000), Some(3801)));
    for k in ["sparks", "forks"] {
        assert_eq!((d[k]["changed"].as_i64(), d[k]["added"].as_i64()), (Some(0), Some(0)));
    }
    assert!(d["first_affected_birth_frame"].as_f64().unwrap() >= 1041.0);
    assert!(b.run(&["verify", "b"]).0);
}
#[test]
fn retiming_the_tool_moves_the_contact() {
    let b = Bench::new("shift");
    b.run(&["run", SHOT, "--as", "a"]);
    let (ok, v) = b.run(&["patch", "a", "--set", "/offset_frames/~1Set~1Grinder=4", "--as", "b"]);
    assert!(ok);
    // The disc drops 14 mm per frame to 0.5 mm below the surface at 1017, so it
    // comes within the 2 mm contact distance 2.5 / 14 of a frame earlier.
    let first = v["take"]["metrics"]["effects"]["sparks"]["births"]["contact_frames"][0][0].as_f64().unwrap();
    assert!((first - (1017.0 - 2.5 / 14.0)).abs() <= 0.125, "{first}");
}
#[test]
fn mistakes_name_the_valid_choices() {
    let b = Bench::new("err");
    b.run(&["run", SHOT, "--as", "a"]);
    for (set, code) in [
        ("/effects/sparks/yaw=3", "BAD_SHOT"),
        ("/effects/sparks/restitution=2", "OUT_OF_RANGE"),
        ("/effects/sparks/source=/Set/Nope", "UNKNOWN_PRIM"),
        ("/effects/sparks/program/yaw_deg=u9 * 3", "BAD_EXPRESSION"),
    ] {
        let (ok, v) = b.run(&["patch", "a", "--set", set, "--as", "x"]);
        assert!(!ok);
        assert_eq!(v["diagnostics"][0]["code"], code, "{v}");
    }
}

#[test]
fn keyframes_shape_the_stream_and_leave_later_sparks_alone() {
    let b = Bench::new("keys");
    b.run(&["run", SHOT, "--as", "a"]);
    let shot: Value = serde_json::from_str(&std::fs::read_to_string(SHOT).unwrap()).unwrap();
    let own = &shot["effects"]["sparks"]["cone_deg"];
    let (ok, v) =
        b.run(&["patch", "a", "--set", &format!("/effects/sparks/cone_deg=[[1013,45],[1021,{own}]]"), "--as", "b"]);
    assert!(ok, "{v}");
    let t = &v["take"]["metrics"]["effects"]["sparks"]["births"]["timeline"];
    assert!(t[0]["spread_deg"].as_f64() > t[4]["spread_deg"].as_f64().map(|x| 2.0 * x), "{t}");
    // After the last key the value equals the original, so nothing there may move.
    let d = &v["against_parent"]["sparks"];
    assert!(d["identical"].as_i64().unwrap() > 3900 && d["changed"].as_i64().unwrap() > 500, "{d}");
}
#[test]
fn thinning_all_effects_uses_one_exact_count() {
    let b = Bench::new("all");
    b.run(&["run", SHOT, "--as", "a"]);
    let shot: Value = serde_json::from_str(&std::fs::read_to_string(SHOT).unwrap()).unwrap();
    let mut second = shot["effects"]["sparks"].clone();
    second["birth_windows"] = serde_json::json!([[1041, 1050, 7]]);
    assert!(b.run(&["patch", "a", "--set", &format!("/effects/more={second}"), "--as", "b"]).0);
    let (ok, v) = b.run(&["patch", "b", "--thin", "*:1041:0.5", "--as", "c"]);
    assert!(ok, "{v}");
    let t = &v["take"]["metrics"]["thins"][0];
    assert_eq!((t["eligible"].as_i64(), t["removed"].as_i64()), (Some(2008), Some(1004)));
    assert_eq!(v["against_parent"]["sparks"]["removed"], 1004);
}
