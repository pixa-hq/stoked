//! Does a very long, thin box shadow itself? Metal finds its long triangles again where a shadow ray has just left them
//! (see `meet` in trace.metal). A road 800 m long, 9 m wide and 2 cm thick, as one box and cut into 89 tiles, in the
//! sun of shots/collapse.
use crate::*;
fn road(tiles: usize, long: f64) -> String {
    let (mut p, mut t) = (vec![], vec![]);
    for k in 0..tiles {
        let (a, b) = (long * (k as f64 / tiles as f64 - 0.5), long * ((k + 1) as f64 / tiles as f64 - 0.5));
        let i = p.len();
        for z in [-0.01, 0.01] {
            for (x, y) in [(a, -4.5), (b, -4.5), (b, 4.5), (a, 4.5)] {
                p.push(format!("[{x},{y},{z}]"));
            }
        }
        for q in [[4, 5, 6, 7], [3, 2, 1, 0], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] {
            let q = q.map(|j| j + i);
            t.push(format!("[{},{},{}],[{},{},{}]", q[0], q[1], q[2], q[0], q[2], q[3]));
        }
    }
    format!(
        r#"{{"path":"/Street","material":"street","points":[{}],"triangles":[{}],"poses":[{{"p":[0,-26.5,0.01],"q":[0,0,0,1]}}]}}"#,
        p.join(","),
        t.join(",")
    )
}
#[test]
fn a_long_road_is_as_bright_as_its_tiles() {
    let seen = |tiles: usize, long: f64| {
        let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],"zenith":[0,0,0],"materials":{{"street":{{"base_color":[0.09,0.09,0.092],"roughness":0.9,"metallic":0}},"earth":{{"base_color":[0.21,0.17,0.125],"roughness":1,"metallic":0}}}},
          "objects":[{},{{"path":"/Ground","material":"earth","points":[[-400,-400,0],[400,-400,0],[400,400,0],[-400,400,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
          "cameras":[{{"path":"/Camera","vfov_rad":0.1,"poses":[{{"p":[-20,-56,2.2],"q":[0.6737,0,0,0.7390]}}]}}],
          "lights":[{{"path":"/Sun","position":[-13121.09,-10496.87,10846.77],"color":[1,0.92,0.8],"power_w":18095573205.3,"radius_m":104.72}}]}}"#, road(tiles, long))).unwrap();
        let s = Settings {
            width: 64,
            height: 36,
            samples: 1024,
            shutter: [0.0, 0.0],
            bounces: 0,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let clock = Clock { fps: scene.fps, start: 1 };
        let card =
            gpu::Gpu::new(&scene).unwrap().render(&scene, clock, &scene.cameras[0], &[], 1, Layer::All, &s).unwrap().0;
        let own = render(&scene, clock, &scene.cameras[0], &[], 1, &Settings { samples: 64, ..s }, 0.375).set;
        [card, own].map(|p| [2usize, 10, 18, 26, 34].map(|y| (0..64).map(|x| p[y * 64 + x][1]).sum::<f32>() / 64.0))
    };
    for (long, tiles) in [(800.0, 89), (3000.0, 333)] {
        let ([whole, own], [tiled, _]) = (seen(1, long), seen(tiles, long));
        println!(
            "{long} m. rows 2 10 18 26 34, green: card, one box {whole:?}\n  card, tiles {tiled:?}\n  processor, one box {own:?}"
        );
        let off = |a: [f32; 5], b: [f32; 5]| std::array::from_fn::<f32, 5, _>(|i| a[i] / b[i]);
        println!("one box / tiles {:?}\none box / processor {:?}", off(whole, tiled), off(whole, own));
        for (i, r) in off(whole, tiled).into_iter().chain(off(whole, own)).enumerate() {
            assert!((r - 1.0).abs() < 0.02, "{i}: {r}");
        }
    }
}
/// Objects of one form share one structure of the ray tracer. An unused point keeps two forms apart, and the picture
/// must not know the difference.
#[test]
fn sharing_a_form_changes_nothing() {
    let seen = |apart: bool| {
        let cube = |name: &str, material: &str, pose: &str, more: &str| {
            format!(
                r#"{{"path":"/{name}","material":"{material}","points":[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]{more}],"triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],"poses":[{pose}]}}"#
            )
        };
        let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.1,0.1,0.1],"zenith":[0.1,0.1,0.1],"materials":{{"red":{{"base_color":[0.6,0.1,0.1],"roughness":0.9,"metallic":0}},"blue":{{"base_color":[0.1,0.1,0.7],"roughness":0.4,"metallic":0}}}},
          "objects":[{},{},{}],"cameras":[{{"path":"/Camera","vfov_rad":0.9,"poses":[{{"p":[0,0,12],"q":[0,0,0,1]}}]}}],"lights":[{{"path":"/Sun","position":[20,30,40],"color":[1,1,1],"power_w":60000,"radius_m":1}}]}}"#,
            cube("A", "red", r#"{"p":[-2,0,0],"q":[0,0,0,1]}"#, ""), cube("B", "blue", r#"{"p":[2,0,0],"q":[0.2588,0,0,0.9659]}"#, if apart { ",[0,0,0]" } else { "" }), cube("C", "red", r#"{"p":[0,2.5,-1],"q":[0,0.3827,0,0.9239]}"#, if apart { ",[0,0,0],[0,0,0]" } else { "" }))).unwrap();
        let s = Settings {
            width: 96,
            height: 64,
            samples: 16,
            shutter: [0.0, 0.0],
            bounces: 2,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        gpu::Gpu::new(&scene)
            .unwrap()
            .render(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], 1, Layer::All, &s)
            .unwrap()
    };
    let ((one, depth), (apart, deep)) = (seen(false), seen(true));
    let count = |k: usize| one.iter().filter(|p| p[k] > 2.0 * p[2 - k] && p[k] > 0.01).count();
    assert!(count(0) > 100 && count(2) > 100, "{} {}", count(0), count(2));
    assert!(one == apart && depth == deep);
}
