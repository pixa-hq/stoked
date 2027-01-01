//! What Blender sets turn into. Needs Blender.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use std::process::Command;
#[allow(dead_code)]
#[path = "../src/blender.rs"]
mod blender;

/// Runs `make` in an empty Blender file and exports it: what was said, and the scene.
fn export(name: &str, make: &str) -> (bool, String, serde_json::Value) {
    let app = blender::program().expect("this test needs Blender");
    let dir = std::env::temp_dir().join(format!("stoked-export-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (set, out) = (dir.join("set.blend"), dir.join("set.scene.json"));
    let blender = || {
        let mut c = Command::new(&app);
        c.args(["-b", "--python-exit-code", "1"]);
        c
    };
    let made = blender()
        .args([
            "--python-expr",
            &format!(
                "import bpy\nS = bpy.context.scene\n{make}\nbpy.ops.wm.save_as_mainfile(filepath={:?})",
                set.display().to_string()
            ),
        ])
        .output()
        .unwrap();
    assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
    let said = blender()
        .arg(&set)
        .args(["--python", concat!(env!("CARGO_MANIFEST_DIR"), "/../io/blender/export_scene.py"), "--"])
        .arg(&out)
        .output()
        .unwrap();
    let scene = std::fs::read_to_string(&out).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    (
        said.status.success(),
        format!("{}{}", String::from_utf8_lossy(&said.stdout), String::from_utf8_lossy(&said.stderr)),
        scene,
    )
}
/// Blender's first cube with its top face in a material of its own.
const CUBE: &str = "o = bpy.data.objects['Cube']
red, blue = bpy.data.materials.new('Red'), bpy.data.materials.new('Blue')
o.data.materials.clear(); o.data.materials.append(red); o.data.materials.append(blue)
top = max(o.data.polygons, key=lambda p: p.center.z); top.material_index = 1
S.frame_end = 2";

#[test]
fn faces_keep_their_materials() {
    let (fine, said, scene) = export("two", CUBE);
    assert!(fine && said.contains("NOTE 'Cube' has faces of 2 materials"), "{said}");
    let of = |m: &str| {
        let all: Vec<_> = scene["objects"].as_array().unwrap().iter().filter(|o| o["material"] == m).collect();
        assert_eq!(all.len(), 1, "{m}");
        all[0].clone()
    };
    let (red, blue) = (of("Red"), of("Blue"));
    let count =
        |o: &serde_json::Value| (o["points"].as_array().unwrap().len(), o["triangles"].as_array().unwrap().len());
    assert_eq!((count(&red), count(&blue)), ((8, 10), (4, 2)));
    assert!(blue["points"].as_array().unwrap().iter().all(|p| p[2].as_f64().unwrap() > 0.9), "the top is the blue one");
    assert!(blue["path"].as_str().unwrap().ends_with("Cube:Blue"));
}
#[test]
fn a_face_without_material_is_named() {
    let (fine, said, _) = export("none", &format!("{CUBE}\no.data.materials[1] = None"));
    assert!(!fine || said.contains("faces without a material"), "{said}");
    assert!(said.contains("'Cube' has faces without a material (slot 1)"), "{said}");
}
/// Mirrored in Blender, an object still looks out: its faces enclose as much as before, and not less than nothing.
#[test]
fn a_mirrored_object_is_not_inside_out() {
    let volume = |scale: &str| {
        let (fine, said, scene) = export(
            &scale.replace([',', ' ', '-', '.'], ""),
            &format!("{CUBE}\no.data.materials.pop()\ntop.material_index = 0\no.scale = ({scale})"),
        );
        assert!(fine, "{said}");
        let o = &scene["objects"][0];
        let p = |i: &serde_json::Value| -> Vec<f64> {
            o["points"][i.as_u64().unwrap() as usize].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        o["triangles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let (a, b, c) = (p(&t[0]), p(&t[1]), p(&t[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum::<f64>()
    };
    for scale in ["1, 2, 3", "-1, 2, 3", "-1, -2, 3", "-1, -2, -3"] {
        let v = volume(scale);
        assert!((v - 48.0).abs() < 1e-4, "{scale}: {v}");
    }
}
