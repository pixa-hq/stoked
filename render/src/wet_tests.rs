//! Ground that water touched, and drops in flight.
use crate::*;
use glam::DVec3;

const W: usize = 96;
/// Seen straight down from 4 m: a gray floor under an even sky.
fn floor() -> Scene {
    Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[1,1,1],"zenith":[1,1,1],"materials":{"m":{"base_color":[0.4,0.4,0.4],"roughness":1,"metallic":0}},
        "objects":[{"path":"/Set/Floor","material":"m","points":[[-9,-9,0],[9,-9,0],[-9,9,0],[9,9,0]],"triangles":[[0,1,3],[0,3,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Set/Camera","vfov_rad":0.5,"poses":[{"p":[0,0,4],"q":[0,0,0,1]}]}],"lights":[]}"#).unwrap()
}
fn settings(open: f64) -> Settings {
    Settings {
        width: W,
        height: W,
        samples: 32,
        shutter: [-0.5 * open, 0.5 * open],
        bounces: 1,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    }
}

/// Wet ground keeps the share of its light that it was told to, and a little sky on top; dry ground beside it looks as
/// if there were no map.
#[test]
fn wet_ground_is_darker_and_dry_ground_stays() {
    let scene = floor();
    let gpu = gpu::Gpu::new(&scene).unwrap();
    let clock = Clock { fps: scene.fps, start: 1 };
    let grid = stoked_sim::gas::Grid { n: [32, 32, 8], h: 0.1, origin: DVec3::new(-1.6, -1.6, -0.4) };
    let soaked = stoked_sim::water::Soaked {
        grid,
        cells: (0..grid.cells()).map(|i| if grid.cell(i)[0] < 16 { 255 } else { 0 }).collect(),
        keeps: [0.5; 3],
    };
    // One small triangle far below the floor stands for the water.
    let surface = stoked_sim::water_surface::Drawn::Here(stoked_sim::water_surface::Surface {
        points: vec![[0.0, 0.0, -5.0], [0.01, 0.0, -5.0], [0.0, 0.01, -5.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        foam: vec![0.0; 3],
        triangles: vec![[0, 1, 2]],
        seconds: 0.0,
    });
    let draw = |soaked: Option<&stoked_sim::water::Soaked>| {
        gpu.render_made(
            &scene,
            clock,
            &scene.cameras[0],
            &[],
            &[],
            Some(&Water { surface: &surface, clear: [1.0; 3], murk: [0.0; 3], thin: None, depth: &[], soaked }),
            1,
            &settings(0.0),
        )
        .unwrap()
        .0
    };
    let (dry, wet) = (draw(None), draw(Some(&soaked)));
    let mean = |p: &[[f32; 3]], from: usize, to: usize| {
        (30..66).flat_map(|y| (from..to).map(move |x| p[y * W + x][1])).sum::<f32>() / (36 * (to - from)) as f32
    };
    let (left, right) = (mean(&wet, 10, 40) / mean(&dry, 10, 40), mean(&wet, 56, 86) / mean(&dry, 56, 86));
    println!("WET ground {left:.3} of the dry one's light, dry ground beside it {right:.3}");
    assert!(left > 0.45 && left < 0.65, "wet ground gives {left}");
    assert!((right - 1.0).abs() < 0.02, "dry ground changed to {right}");
}

/// A drop's streak is as long as the shot's shutter is open; half a frame where the shot names none.
#[test]
fn drops_smear_as_long_as_the_shutter_is_open() {
    let scene = floor();
    let gpu = gpu::Gpu::new(&scene).unwrap();
    let clock = Clock { fps: scene.fps, start: 1 };
    let long = |open: f64| {
        let smoke = Smoke {
            curds: None,
            grid: stoked_sim::gas::Grid { n: [16; 3], h: 0.1, origin: DVec3::new(-0.8, -0.8, 1.0) },
            look: SmokeLook { phase: 0.0, light: Default::default() },
            cells: vec![[half::f16::ZERO; 4]; 4096].into(),
            color: vec![[255; 4]; 4096].into(),
            bits: vec![stoked_sim::detail::Bit {
                p: [0.0, 0.0, 1.0, 0.02],
                v: [24.0, 0.0, 0.0, 1.0],
                color: [9.0, 9.0, 9.0, 2.0],
            }],
        };
        let p = gpu.render_smoke(&scene, clock, &scene.cameras[0], &[], &[smoke], 1, &settings(open)).unwrap().0;
        let row: Vec<f32> =
            (0..W).map(|x| (W / 2 - 3..W / 2 + 3).map(|y| p[y * W + x][1]).fold(0.0, f32::max)).collect();
        let usual = row[2];
        row.iter().filter(|v| **v > usual * 1.3).count()
    };
    let (short, half, unsaid) = (long(0.1), long(0.5), long(0.0));
    println!("DROP streak {short} px at a tenth of a frame, {half} at half, {unsaid} where none is named");
    assert!(half > 3 * short / 2 && short >= 2 && unsaid == half);
}

/// The smoke in front of a drop is counted on the GPU, wherever its cells lie: the same numbers as stride by stride
/// here.
#[test]
fn smoke_before_a_drop_is_counted_as_on_the_processor() {
    use glam::Vec3;
    let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.1,0.1,0.1],"materials":{"m":{"base_color":[0.5,0.5,0.5],"roughness":1,"metallic":0}},
        "objects":[{"path":"/Ground","material":"m","points":[[-9,-9,0],[9,-9,0],[9,9,0]],"triangles":[[0,1,2]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Camera","vfov_rad":0.5,"poses":[{"p":[0,1,12],"q":[0,0,0,1]}]}],"lights":[]}"#).unwrap();
    let gpu = gpu::Gpu::new(&scene).unwrap();
    let r = |i: usize, k: u64| stoked_core::rng::uniform_by(i as u64, k) as f32;
    let puff = |n: [usize; 3], h: f64, origin: DVec3, thick: f32, card: bool| {
        let grid = stoked_sim::gas::Grid { n, h, origin };
        let cells: Vec<[half::f16; 4]> =
            (0..grid.cells()).map(|i| [r(i, 1).powi(3) * thick, 0.0, 0.0, 0.0].map(half::f16::from_f32)).collect();
        let color = vec![[200u8; 4]; cells.len()];
        crate::Smoke {
            grid,
            curds: None,
            bits: vec![],
            look: SmokeLook { phase: 0.0, light: Default::default() },
            cells: if card { stoked_sim::detail::Laid::sent(&cells).unwrap() } else { cells.into() },
            color: color.into(),
        }
    };
    // Two that overlap, one of each kind; the second is thick enough to hide things.
    let smoke = [
        puff([40, 30, 50], 0.05, DVec3::new(-1.0, -0.7, 0.2), 0.8, true),
        puff([20, 25, 10], 0.1, DVec3::new(-0.5, -1.0, 1.0), 9.0, false),
    ];
    let eye = Vec3::new(0.3, -4.0, 2.5);
    let points: Vec<[f32; 4]> =
        (0..20_000).map(|i| [r(i, 2) * 3.0 - 1.5, r(i, 3) * 3.0 - 1.5, r(i, 4) * 3.0, 0.0]).collect();
    let count = |p: Vec3| {
        let mut thick = 0f32;
        for m in &smoke {
            let (step, o, n) = (1.5 * m.grid.h as f32, m.grid.origin.as_vec3(), m.grid.n);
            let d = (eye - p).normalize() * step;
            for k in 1..160 {
                let c = (p + d * (k as f32 + 0.5) - o) / m.grid.h as f32;
                if c.min_element() < 0.0 || c.x >= n[0] as f32 || c.y >= n[1] as f32 || c.z >= n[2] as f32 {
                    break;
                }
                thick += m.cells[(c.z as usize * n[1] + c.y as usize) * n[0] + c.x as usize][0].to_f32() * step;
                if thick > 6.0 {
                    return 7.0;
                }
            }
        }
        thick
    };
    let own: Vec<f32> = points.iter().map(|p| count(Vec3::from_slice(p))).collect();
    let got: Vec<f32> =
        gpu.veiled(&points, eye, &smoke).unwrap().into_iter().map(|t| if t > 6.0 { 7.0 } else { t }).collect();
    let (behind, hidden, other) = (
        own.iter().filter(|t| **t > 0.0).count(),
        own.iter().filter(|t| **t > 6.0).count(),
        own.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
    );
    println!("VEIL {behind} of {} behind smoke, {hidden} hidden, {other} counted otherwise", points.len());
    assert!(behind > 5000 && hidden > 100 && hidden < behind);
    // Apple's compiler may round a quotient otherwise, and a point at the edge of a cell then falls into the next.
    #[cfg(target_os = "linux")]
    assert_eq!(other, 0);
    let far = own.iter().zip(&got).filter(|(a, b)| (*a - *b).abs() > 1e-4 * a.max(1.0)).count();
    assert!(far < points.len() / 200, "{far} are far off");
}
