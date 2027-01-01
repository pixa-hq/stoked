//! A small smoke shot from Rust, without the program `stoked` and without Blender: a set made in code, a gas program,
//! two seconds of simulation, one picture.
//!
//!     cargo run --release -p stoked-cli --example smoke -- smoke.png
//!
//! It needs a graphics card, like everything that simulates.
use std::path::Path;
use stoked_core::{Diagnostic, scene::Scene, time::Clock};
use stoked_render::{Image, SS, Settings, Smoke, SmokeLook, display, gpu::Gpu};
use stoked_rigs::{gas, steps::Made};
use stoked_sim::detail::Picture;

/// A closed box between two corners, as the scene format wants it: points in meters, triangles seen from outside.
fn block(path: &str, material: &str, lo: [f64; 3], hi: [f64; 3]) -> serde_json::Value {
    let points: Vec<[f64; 3]> =
        (0..8).map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 1 { hi[k] } else { lo[k] })).collect();
    let sides = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let triangles: Vec<[u32; 3]> = sides.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]]).collect();
    serde_json::json!({"path": path, "material": material, "points": points, "triangles": triangles, "poses": [{"p": [0, 0, 0], "q": [0, 0, 0, 1]}]})
}

fn main() -> Result<(), Diagnostic> {
    let picture = std::env::args().nth(1).unwrap_or_else(|| "smoke.png".into());

    // The set. From a .blend file `stoked` makes the same text with io/blender/export_scene.py.
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let scene = Scene::parse(
        &serde_json::json!({
            "format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 48], "size": [960, 540],
            "ambient": [0.5, 0.6, 0.8],
            "materials": {"ground": {"base_color": [0.3, 0.28, 0.25], "roughness": 0.9, "metallic": 0.0}, "stone": {"base_color": [0.5, 0.45, 0.4], "roughness": 0.8, "metallic": 0.0}},
            "objects": [block("/Set/Ground", "ground", [-20.0, -10.0, -0.5], [20.0, 30.0, 0.0]), block("/Set/Stone", "stone", [-0.6, -0.6, 1.8], [0.9, 0.6, 2.2])],
            // Seen from 9 m away, level, along +Y.
            "cameras": [{"path": "/Set/Camera", "vfov_rad": 0.6, "poses": [{"p": [0.0, -9.0, 2.2], "q": [half, 0.0, 0.0, half]}]}],
            "lights": [{"path": "/Set/Lamp", "position": [-6.0, -5.0, 7.0], "color": [1.0, 0.9, 0.8], "power_w": 3000.0, "radius_m": 0.5}]
        })
        .to_string(),
    )?;

    // The effect: settings and shader code, from the file beside this one.
    let effect = gas::Effect::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/smoke.metal"))?;
    // What earlier steps made: pieces, cloth, events. Here nothing.
    let made = Made::default();
    let mut run = gas::Run::new(&scene, &made, &effect)?;

    // Frame by frame up to the last one; only that one is worth a picture.
    let last = scene.frames[1];
    let mut seen = None;
    for frame in run.first()..=last {
        seen = run.at(frame, frame == last)?;
    }
    let Picture { curds, cells, color, bits } = seen.expect("the last frame was asked for");
    let smoke = Smoke {
        curds,
        grid: run.grid,
        cells,
        color,
        bits,
        look: SmokeLook {
            phase: effect.header.forward,
            light: match effect.header.light {
                stoked_rigs::gas::Light::Followed => stoked_render::SmokeLight::Followed,
                stoked_rigs::gas::Light::Fitted => stoked_render::SmokeLight::Fitted,
            },
        },
    };

    // Drawing: light on the set and in the smoke first, then the camera's response.
    let [width, height] = scene.size;
    let settings =
        Settings { width, height, samples: 32, shutter: [0.0, 0.0], bounces: 2, slices: 1, clamp: 4.0, denoise: true };
    let clock = Clock { fps: scene.fps, start: scene.frames[0] };
    let (set, depth) =
        Gpu::new(&scene)?.render_smoke(&scene, clock, &scene.cameras[0], &[], &[smoke], last, &settings)?;
    let image = Image { width, height, set, fx: vec![[0.0; 3]; width * height * SS * SS], depth };
    stoked_io::write_png(Path::new(&picture), width, height, &display(&image, 1.0))
        .map_err(|e| Diagnostic::error("IO", &picture, e.to_string()))?;
    println!("{picture}: frame {last}, {:?} cells, gas up to {:.1} m/s", run.grid.n, run.fastest);
    Ok(())
}
