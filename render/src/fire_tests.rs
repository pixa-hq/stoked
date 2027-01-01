//! Does a fire light what stands around it as much as a lamp of its strength would?
use crate::*;
use glam::DVec3;
use half::f16;
/// Light the ground sends up at some places, 1 m and more from the foot of a glowing cube 32 cm wide that hangs 1 m
/// over it. `glow`: of the cube, per meter. `lamp`: watts of a lamp in its place. `thick`: extinction of a slab of
/// smoke between the two.
fn ground(glow: f32, lamp: f64, thick: f32) -> [f32; 3] {
    let scene = Scene::parse(&format!(r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],"zenith":[0,0,0],"materials":{{"m":{{"base_color":[0.5,0.5,0.5],"roughness":1,"metallic":0}}}},
        "objects":[{{"path":"/Ground","material":"m","points":[[-9,-9,0],[9,-9,0],[9,9,0],[-9,9,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
        "cameras":[{{"path":"/Camera","vfov_rad":0.2,"poses":[{{"p":[0,0,20],"q":[0,0,0,1]}}]}}],
        "lights":[{{"path":"/Lamp","position":[0,0,1],"color":[1,1,1],"power_w":{lamp},"radius_m":0.16}}]}}"#)).unwrap();
    let (n, h) = (32usize, 0.04f64);
    let grid = stoked_sim::gas::Grid { n: [n; 3], h, origin: DVec3::new(-0.64, -0.64, 0.36) };
    let cells = (0..n * n * n)
        .map(|i| {
            let at = [i % n, i / n % n, i / n / n];
            let light = f16::from_f32(if at.iter().all(|k| (12..20).contains(k)) { glow } else { 0.0 });
            [f16::from_f32(if (2..6).contains(&at[2]) { thick } else { 0.0 }), light, light, light]
        })
        .collect();
    let smoke = Smoke {
        grid,
        cells,
        color: vec![[0; 4]; n * n * n].into(),
        look: SmokeLook { phase: 0.0, light: Default::default() },
        bits: vec![],
        curds: None,
    };
    let s = Settings {
        width: 90,
        height: 90,
        samples: 1024,
        shutter: [0.0, 0.0],
        bounces: 0,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    };
    let set = gpu::Gpu::new(&scene)
        .unwrap()
        .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[smoke], 1, &s)
        .unwrap()
        .0;
    // Beside the cube as seen from above, 4 cm by 4 cm to a pixel.
    let wide = 2.0 * 20.0 * 0.1f64.tan();
    [1.0, 1.4, 1.8].map(|x| {
        let c = ((x / wide + 0.5) * 90.0) as usize;
        (c - 1..=c + 1).flat_map(|x| (43..47).map(move |y| (x, y))).map(|(x, y)| set[y * 90 + x][0]).sum::<f32>() / 12.0
    })
}
#[test]
fn a_fire_lights_the_ground_like_a_lamp_of_its_strength() {
    // What the cube sends out per steradian: glow times volume. A lamp spreads its watts over 4 pi.
    let sends = |glow: f32| glow as f64 * 0.32f64.powi(3);
    let lamp = |glow: f32| 4.0 * std::f64::consts::PI * sends(glow);
    for glow in [1.0f32, 400.0] {
        let (fire, bulb) = (ground(glow, 0.0, 0.0), ground(0.0, lamp(glow), 0.0));
        let law = [1.0f64, 1.4, 1.8].map(|x| 0.5 / std::f64::consts::PI * sends(glow) / (1.0 + x * x).powf(1.5));
        println!("glow {glow}: fire {fire:?}, lamp {bulb:?}, by the inverse square law {law:?}");
        for i in 0..3 {
            assert!(
                (fire[i] / bulb[i] - 1.0).abs() < 0.05 && (fire[i] as f64 / law[i] - 1.0).abs() < 0.1,
                "{i}: {fire:?} {bulb:?} {law:?}"
            );
        }
    }
    // A slab of smoke 16 cm thick takes the same share of both.
    let (fire, bulb) = (ground(400.0, 0.0, 3.0), ground(0.0, lamp(400.0), 3.0));
    println!("behind smoke: fire {fire:?}, lamp {bulb:?}");
    for i in 0..3 {
        assert!((fire[i] / bulb[i] - 1.0).abs() < 0.08, "{i}: {fire:?} {bulb:?}");
    }
}

/// Smoke that a solver left in the GPU's memory gives the same lamps, box and picture, to the last bit, as the same
/// numbers in the processor's.
#[test]
fn smoke_in_the_gpus_memory_is_the_same_smoke() {
    use rayon::prelude::*;
    let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.1,0.1,0.1],"zenith":[0.1,0.2,0.3],"materials":{"m":{"base_color":[0.5,0.5,0.5],"roughness":1,"metallic":0}},
        "objects":[{"path":"/Ground","material":"m","points":[[-9,-9,0],[9,-9,0],[9,9,0],[-9,9,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Camera","vfov_rad":0.5,"poses":[{"p":[0,1,12],"q":[0,0,0,1]}]}],
        "lights":[{"path":"/Lamp","position":[3,0,5],"color":[1,1,1],"power_w":500,"radius_m":0.16}]}"#).unwrap();
    let gpu = gpu::Gpu::new(&scene).unwrap();
    for (n, seed) in [([37usize, 22, 51], 1u64), ([64, 64, 64], 2), ([5, 3, 2], 3)] {
        let all = n.iter().product::<usize>();
        let h = 0.05;
        let grid = stoked_sim::gas::Grid { n, h, origin: DVec3::new(-0.5 * n[0] as f64 * h, 0.3, 0.1) };
        let r = |i: usize, k: u64| stoked_core::rng::uniform_by(i as u64, seed * 64 + k) as f32;
        // Mostly empty, with thin wisps, negative zeros and glows from too faint to bright.
        let cells: Vec<[f16; 4]> = (0..all)
            .into_par_iter()
            .map(|i| {
                let (x, z) = (i % n[0], i / (n[0] * n[1]));
                if n[0] > 20 && (!(6..=30).contains(&x) || z < 4) {
                    return [0.0, if i % 977 == 0 { 1e-6 } else { 0.0 }, 0.0, 0.0].map(f16::from_f32);
                }
                let on = |k: u64, share: f32| {
                    if r(i, k) < share {
                        10f32.powf(8.0 * r(i, k + 8) - 6.0)
                    } else if r(i, k + 16) < 0.1 && seed != 1 {
                        -0.0
                    } else {
                        0.0
                    }
                };
                [on(1, 0.5), on(2, 0.2), on(3, 0.15), on(4, 0.1)].map(f16::from_f32)
            })
            .collect();
        let color: Vec<[u8; 4]> = (0..all).map(|i| [1, 2, 3, 4].map(|k| (r(i, 30 + k) * 255.9) as u8)).collect();
        let look = SmokeLook { phase: 0.2, light: Default::default() };
        let make = |card: bool| Smoke {
            grid,
            look,
            bits: vec![],
            curds: None,
            cells: if card { stoked_sim::detail::Laid::sent(&cells).unwrap() } else { cells.clone().into() },
            color: if card { stoked_sim::detail::Laid::sent(&color).unwrap() } else { color.clone().into() },
        };
        let (here, there) = (make(false), make(true));
        assert!(there.cells.there().is_some() && here.cells.there().is_none());
        let bits = |f: &crate::Fire| {
            (
                f.0.iter().map(|(p, i)| (p.to_array().map(f32::to_bits), i.map(f32::to_bits))).collect::<Vec<_>>(),
                f.1.to_bits(),
                f.2.map(|p| p.to_array().map(f32::to_bits)),
            )
        };
        let (a, b) = (crate::fire_lights(&here, None).unwrap(), gpu.fire_there(&there).unwrap());
        println!("{n:?}: {} lamps, box {:?}", a.0.len(), a.2);
        assert!(!a.0.is_empty());
        if cfg!(target_os = "linux") {
            assert_eq!(bits(&a), bits(&b));
        }
        // Metal's compiler may take sums in another order, `contract(off)` or not.
        assert!(
            a.0.len() == b.0.len()
                && a.2 == b.2
                && a.0.iter().zip(&b.0).all(|((p, i), (q, j))| p.distance(*q) < 1e-5
                    && (0..3).all(|k| (i[k] - j[k]).abs() <= 1e-5 * i[k].abs()))
        );
        let s = Settings {
            width: 64,
            height: 64,
            samples: 8,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let [a, b] = [&here, &there].map(|m| {
            gpu.render_smoke(
                &scene,
                Clock { fps: scene.fps, start: 1 },
                &scene.cameras[0],
                &[],
                std::slice::from_ref(m),
                1,
                &s,
            )
            .unwrap()
            .0
        });
        assert!(
            a.iter().zip(&b).all(|(x, y)| (0..3).all(|k| x[k].to_bits() == y[k].to_bits()
                || !cfg!(target_os = "linux") && (x[k] - y[k]).abs() < 1e-3 * (1.0 + x[k].abs()))),
            "another picture"
        );
        assert!(
            there.cells.iter().zip(&cells).all(|(x, y)| x.map(f16::to_bits) == y.map(f16::to_bits))
                && there.color[..] == color[..]
        );
    }
}
