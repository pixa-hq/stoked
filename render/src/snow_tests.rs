//! Light in snow: measured on closed blocks whose answer is known.
use crate::*;
use stoked_sim::grains::Grit;

/// How bright the middle of a block `thick` meters thick looks from above, in red, green and blue. `sky`: white light
/// from everywhere, else a lamp right under it.
fn seen(thick: f32, deep: f32, color: [f32; 3], sky: bool) -> [f32; 3] {
    let (ambient, lamp) = if sky {
        (1, "")
    } else {
        (0, r#"{"path":"/Lamp","position":[0,0,-2],"color":[1,1,1],"power_w":1000,"radius_m":0.1}"#)
    };
    let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[{ambient},{ambient},{ambient}],"zenith":[{ambient},{ambient},{ambient}],"materials":{{"m":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
        "objects":[{{"path":"/Dot","material":"m","points":[[0,900,-900],[1,900,-900],[0,901,-900]],"triangles":[[0,1,2]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
        "cameras":[{{"path":"/Camera","vfov_rad":0.05,"poses":[{{"p":[0,0,3],"q":[0,0,0,1]}}]}}],"lights":[{lamp}]}}"#)).unwrap();
    let mut g = Grit { gap: 0.004, grain: 0.0002, deep, ..Default::default() };
    for (axis, way) in (0..3).flat_map(|a| [(a, -1f32), (a, 1.0)]) {
        let base = g.points.len() as u32;
        let half = [0.5, 0.5, 0.5 * thick];
        for (u, v) in [(-1f32, -1f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let mut p = [0f32; 3];
            p[axis] = way;
            p[(axis + 1) % 3] = u;
            p[(axis + 2) % 3] = v;
            let mut n = [0f32; 3];
            n[axis] = way;
            g.points.push([p[0] * half[0], p[1] * half[1], p[2] * half[2]]);
            g.normals.push(n);
            g.drift.push([1e9; 3]);
            g.colors.push(color);
        }
        g.triangles.extend(
            if way > 0.0 { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] }
                .map(|t: [u32; 3]| t.map(|i| i + base)),
        );
    }
    let s = Settings {
        width: 32,
        height: 32,
        samples: 256,
        shutter: [0.0, 0.0],
        bounces: 3,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    };
    let p = gpu::Gpu::new(&scene)
        .unwrap()
        .render_made(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[g], None, 1, &s)
        .unwrap()
        .0;
    std::array::from_fn(|k| p.iter().map(|p| p[k]).sum::<f32>() / p.len() as f32)
}
#[test]
fn snow_gives_back_its_color_and_thin_snow_nearly_everything() {
    let color = [0.7, 0.85, 0.96];
    let (whole, crumb) = (seen(0.5, 0.0025, color, true), seen(0.004, 0.0025, color, true));
    println!("deep snow of {color:?} looks {whole:?}, 4 mm of it {crumb:?}");
    for k in 0..3 {
        assert!((whole[k] - color[k]).abs() < 0.03, "{whole:?}");
        assert!(crumb[k] > 0.93 && crumb[k] < 1.01, "{crumb:?}");
    }
}
#[test]
fn light_from_behind_shines_through_thin_snow_only() {
    let [thin, more, thick] = [0.005, 0.02, 0.2].map(|t| seen(t, 0.0025, [0.96; 3], false)[1]);
    println!("lit from below: 5 mm {thin:.3}, 2 cm {more:.3}, 20 cm {thick:.4}");
    assert!(thin > 2.0 * more && more > 20.0 * thick, "{thin} {more} {thick}");
}
