//! `stoked check` on small shots, each sound first and then broken on purpose: the right line must fail, name its
//! setting, and end with 1.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use serde_json::{Value, json};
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
impl Folder {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("stoked-check-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    fn put(&self, name: &str, v: &Value) {
        std::fs::write(self.0.join(name), v.to_string()).unwrap();
    }
    fn set(&self, objects: Vec<Value>) {
        self.put("set.scene.json", &json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 25], "size": [160, 100], "ambient": [1, 1, 1], "materials": {"m": {"base_color": [1, 1, 1], "roughness": 1, "metallic": 0}}, "cameras": [], "lights": [], "objects": objects}));
    }
    /// The exit code, and all that was said.
    fn check(&self, more: &[&str]) -> (i32, String) {
        let o = Command::new(env!("CARGO_BIN_EXE_stoked"))
            .arg("check")
            .arg(&self.0)
            .args(more)
            .env("STOKED_CACHE", self.0.join("cache"))
            .output()
            .unwrap();
        (
            o.status.code().unwrap(),
            String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr),
        )
    }
    fn expect(&self, what: &str, code: i32, says: &[&str]) {
        let (c, said) = self.check(&[]);
        assert_eq!(c, code, "{what}:\n{said}");
        for s in says {
            assert!(said.contains(s), "{what}, no \"{s}\":\n{said}");
        }
        assert!(code == 0 || !said.contains("PASSED"), "{what}:\n{said}");
    }
}
fn thing(path: &str, points: Value, triangles: Value) -> Value {
    json!({"path": path, "material": "m", "poses": [{"p": [0, 0, 0], "q": [0, 0, 0, 1]}], "points": points, "triangles": triangles})
}
fn block(path: &str, lo: [f64; 3], hi: [f64; 3]) -> Value {
    thing(
        path,
        json!(
            (0..8)
                .map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]])
                .collect::<Vec<_>>()
        ),
        json!([
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 6, 7],
            [2, 7, 3],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5]
        ]),
    )
}
fn sheet(path: &str, z: f64) -> Value {
    thing(
        path,
        json!((0..121).map(|i| [(i % 11) as f64 * 0.1, (i / 11) as f64 * 0.1, z]).collect::<Vec<_>>()),
        json!(
            (0..100)
                .flat_map(|k| {
                    let a = k / 10 * 11 + k % 10;
                    [[a, a + 1, a + 12], [a, a + 12, a + 11]]
                })
                .collect::<Vec<_>>()
        ),
    )
}
fn check(what: &str, value: &str, frame: Option<i32>, min: Option<f64>, max: Option<f64>, cure: &str) -> Value {
    json!({"what": what, "value": value, "frame": frame, "min": min, "max": max, "from": "physics", "if_not": cure})
}

#[test]
fn a_shelf_that_breaks_or_starts_in_its_wall_is_named() {
    let d = Folder::new("shelf");
    let ground = || block("/Set/Ground", [-9.0, -9.0, -1.0], [9.0, 9.0, 0.0]);
    let set = |from: f64| {
        d.set(vec![
            block("/Set/Post", [0.0, 0.0, 0.0], [0.4, 0.4, 2.0]),
            block("/Set/Shelf", [from, 0.0, 1.6], [1.4, 0.4, 2.0]),
            ground(),
        ])
    };
    let shot = |strength: f64| {
        d.put("shelf.json", &json!({"scene": "set.blend", "steps": {"cut": {"do": "fracture", "of": ["/Set/Post", "/Set/Shelf"], "size": 5}, "fall": {"do": "rigid", "pieces": "cut", "on": ["/Set/Ground"], "strength": strength, "shear": strength}}}))
    };
    let checks = |first: &str, may: Value| {
        d.put("checks.json", &json!({"shot": "shelf.json", "last": 13, "may_cross": may, "checks": [
        check("nothing is loaded beyond its strength", first, None, None, Some(1.0), "`strength`"), check("the shelf stays up", "pieces moved", Some(13), None, Some(0.0), "`shear`")]}))
    };
    set(0.4);
    shot(5e6);
    checks("fall/standing/hardest", json!([]));
    d.expect("sound", 0, &["PASSED 4"]);
    shot(2e3);
    d.expect(
        "too weak",
        1,
        &[
            "FAIL  nothing is loaded beyond its strength",
            "FIRST TRY `strength`",
            "FAIL  the shelf stays up",
            "FAILED 2 of 4",
        ],
    );
    shot(5e6);
    set(0.3);
    d.expect(
        "modeled into the post",
        1,
        &["FAIL  /Set/Post and /Set/Shelf share space in the first frame, 0.1 m deep", "FAILED 1 of 4"],
    );
    checks("fall/standing/hardest", json!([["/Set/Sh*", "/Set/Post"]]));
    d.expect("on purpose", 0, &["PASSED 4", "1 kinds of pairs that `may_cross`"]);
    // What cannot be told is no pass, and no failure either.
    checks("fall/standing/hard", json!([]));
    d.expect("a wrong name", 2, &["did you mean `fall/standing/hardest`", "NOT CHECKED 1 of 4"]);
    shot(-1.0);
    d.expect("a shot that does not run", 2, &["must be positive"]);
    std::fs::remove_file(d.0.join("checks.json")).unwrap();
    d.expect("no checks", 2, &["NO_CHECKS", "--values --last"]);
}

#[test]
fn cloth_that_starts_through_something_is_named() {
    let d = Folder::new("cloth");
    d.put("cloth.json", &json!({"scene": "set.blend", "steps": {"sheet": {"do": "cloth", "of": {"/Set/Sheet": {"like": "cotton"}}, "on": ["/Set/Table"]}}}));
    d.put("checks.json", &json!({"shot": "cloth.json", "last": 13, "checks": [check("no edge goes through a surface", "sheet/crossed", None, None, Some(0.0), "`steps`"), check("it comes to lie on the table", "cloth fastest", None, None, Some(6.0), "`friction`")]}));
    let set = |z: f64| d.set(vec![sheet("/Set/Sheet", z), block("/Set/Table", [0.23, 0.22, 0.0], [0.77, 0.78, 0.5])]);
    set(0.52);
    d.expect("above the table", 0, &["PASSED 4"]);
    set(0.4);
    d.expect(
        "through the table",
        1,
        &["FAIL  /Set/Sheet and /Set/Table share space in the first frame, 0.1 m deep", "move one of them in the set"],
    );
    let (_, all) = d.check(&["--values"]);
    assert!(all.contains("cloth height = ") && all.contains("sheet/crossed = "), "{all}");
}

#[test]
fn a_shot_that_is_not_there_is_no_pass() {
    let o = Command::new(env!("CARGO_BIN_EXE_stoked")).args(["check", "nowhere/at/all"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(
        Command::new(env!("CARGO_BIN_EXE_stoked"))
            .args(["check", Path::new(env!("CARGO_MANIFEST_DIR")).to_str().unwrap()])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
}

/// Sand that is all there is in a shot: its source is gone once it runs. `record`, which `spread` uses too, once ended
/// here.
#[test]
fn sand_is_counted_and_sand_that_leaves_is_named() {
    let d = Folder::new("sand");
    d.set(vec![
        block("/Set/Heap", [-0.1, -0.1, 0.1], [0.1, 0.1, 0.3]),
        block("/Set/Ground", [-1.0, -1.0, -0.2], [1.0, 1.0, 0.0]),
    ]);
    let shot = |low: f64| {
        d.put("sand.json", &json!({"scene": "set.blend", "steps": {"sand": {"do": "grains", "cell": 0.02, "min": [-0.6, -0.6, low], "size": [1.2, 1.2, 0.8], "from": {"heap": {"of": ["/Set/Heap"], "is": "dry_sand"}}}}}))
    };
    d.put("checks.json", &json!({"shot": "sand.json", "last": 13, "checks": [check("no grain is lost", "sand/left", None, None, Some(0.0), "`size`"), check("it lies on the ground", "grains height", Some(13), Some(0.005), Some(0.2), "`min`")]}));
    shot(-0.1);
    d.expect("in its box", 0, &["PASSED 4"]);
    // The box ends in the air over the ground.
    shot(0.05);
    let (code, said) = d.check(&[]);
    assert!(code == 1 && said.contains("FAIL  "), "{code}\n{said}");
}

/// A pond of 1 x 1 x 0.1 m let go on a flat yard; with a bed as rough as a forest it does not get as far.
#[test]
fn thin_water_that_is_too_slow_is_named() {
    let d = Folder::new("sheet");
    d.set(vec![
        block("/Set/Yard", [-4.0, -4.0, -0.5], [4.0, 4.0, 0.0]),
        block("/Set/Pond", [-0.5, -0.5, 0.0], [0.5, 0.5, 0.1]),
    ]);
    let shot = |rough: f64| {
        d.put("yard.json", &json!({"scene": "set.blend", "steps": {"flood": {"do": "sheet", "on": ["/Set/Yard"], "pools": ["/Set/Pond"], "min": [-3, -3], "size": [6, 6], "cell": 0.03, "rough": rough}}}))
    };
    d.put("checks.json", &json!({"shot": "yard.json", "last": 13, "checks": [check("no water is lost", "sheet amount", Some(13), Some(0.09), Some(0.11), "`size`"), check("it spreads", "sheet wet", Some(13), Some(3.0), None, "`rough`")]}));
    shot(0.012);
    d.expect("smooth", 0, &["PASSED 4"]);
    shot(0.5);
    d.expect("rough", 1, &["FAIL  it spreads", "FIRST TRY `rough`", "ok    no water is lost"]);
}
