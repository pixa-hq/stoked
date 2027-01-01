use super::*;
use serde_json::json;

fn cube(path: &str, lo: [f64; 3], hi: [f64; 3]) -> serde_json::Value {
    let points: Vec<[f64; 3]> =
        (0..8).map(|c| [0, 1, 2].map(|a| if c >> a & 1 == 1 { hi[a] } else { lo[a] })).collect();
    json!({"path": path, "material": "m", "points": points, "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}],
        "triangles": [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]})
}

/// A tank let go over a dry floor: the front takes a stick along, no water is lost, and what was wet stays wet.
#[test]
fn a_flood_carries_and_wets() {
    let mut scene: Scene = serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 25], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
        cube("/Floor", [-2.0, -1.0, -0.2], [6.0, 1.0, 0.0]), cube("/Back", [-2.0, -1.0, 0.0], [-1.9, 1.0, 1.0]), cube("/Left", [-2.0, 0.9, 0.0], [6.0, 1.0, 1.0]), cube("/Right", [-2.0, -1.0, 0.0], [6.0, -0.9, 1.0]),
        cube("/Water", [-1.9, -0.9, 0.0], [0.0, 0.9, 0.3]), cube("/Stick", [0.5, -0.2, 0.0], [0.53, 0.2, 0.03])]})).unwrap();
    let flood: Flood = serde_json::from_value(json!({"on": ["/Floor", "/Back", "/Left", "/Right"], "pools": ["/Water"], "min": [-2.0, -1.0], "size": [8.0, 2.0], "cell": 0.02, "floats": {"/Stick": 10.0}})).unwrap();
    flood.check().unwrap();
    let (seen, report) = flood.run("s", &mut scene, 25).unwrap();
    let (had, left) = (report["started_with_m3"].as_f64().unwrap(), report["left_m3"].as_f64().unwrap());
    assert!((had - 1.9 * 1.8 * 0.3).abs() < 0.03 && (left - had).abs() < 0.01, "{had} {left}");
    assert!(scene.objects.iter().all(|o| o.path != "/Water"), "what stood for the water is gone");
    let stick = scene.objects.iter().find(|o| o.path == "/Stick").unwrap();
    let x = |f: usize| stick.poses[f].p.x;
    // The front of a dam break runs at up to 2 sqrt(g h) = 3.4 m/s, less with friction.
    assert!(stick.poses.len() == 25 && x(0).abs() < 1e-3 && x(24) > 0.8 && x(24) < 2.6, "{} {}", x(0), x(24));
    assert!(stick.poses.iter().all(|p| p.p.z > -0.01 && p.p.z < 0.3));
    let ends = |f| {
        let w = seen.look(f).unwrap();
        let s = w.surface.here();
        assert!(w.depth.len() == s.points.len() && s.foam.len() == w.depth.len());
        s.points.iter().fold(-9f32, |a, p| a.max(p[0]))
    };
    assert!(ends(1) < 0.1 && ends(13) > 0.8 && ends(25) > ends(13), "{} {} {}", ends(1), ends(13), ends(25));
}

#[test]
fn nonsense_is_refused() {
    let try_ = |more: serde_json::Value| {
        let mut j = json!({"on": ["/Floor"], "min": [0, 0], "size": [1, 1], "cell": 0.1});
        for (k, v) in more.as_object().unwrap() {
            j[k] = v.clone();
        }
        serde_json::from_value::<Flood>(j).unwrap().check()
    };
    assert!(try_(json!({"pools": ["/W"]})).is_ok());
    for bad in [
        json!({"on": []}),
        json!({"cell": 0}),
        json!({"foam": 0}),
        json!({"clear": [0, 1, 1]}),
        json!({"floats": {"/Stick": 0}}),
    ] {
        assert!(try_(bad.clone()).is_err(), "{bad}");
    }
}
