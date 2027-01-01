//! A cloud handed over in parts must look like the cloud in one piece.
use crate::*;
use glam::DVec3;
use half::f16;
const N: usize = 48;
const H: f64 = 0.25;
const W: usize = 96;
/// Smoke, dark and pale, with a fire in it; densest off the middle.
fn cloud(p: DVec3) -> ([f32; 4], [f32; 3]) {
    let r = (p - DVec3::new(0.5, 0.0, 6.0)).length();
    let lumps = 0.8 * ((1.7 * p.x).sin() * (1.3 * p.y + 1.0).sin() + (2.1 * p.z).sin() * (1.1 * p.x).cos());
    let d = 1.5 * (4.2 + lumps - r).clamp(0.0, 1.0) as f32;
    let hot = (1.2 - (p - DVec3::new(-2.0, -2.5, 5.0)).length()).clamp(0.0, 1.0) as f32;
    ([d, 3.0 * hot, 1.2 * hot, 0.3 * hot], [0.8, 0.7, 0.6])
}
/// A part of it: the grid begins `from` cells in and has `n` cells; `share` of what is there.
fn part(light: SmokeLight, from: [usize; 3], n: [usize; 3], share: impl Fn(DVec3) -> f32) -> Smoke {
    let origin = DVec3::new(-6.0, -6.0, 0.25) + H * DVec3::from_array(from.map(|x| x as f64));
    let grid = stoked_sim::gas::Grid { n, h: H, origin };
    let at = |i: usize| {
        origin + H * DVec3::new((i % n[0]) as f64 + 0.5, (i / n[0] % n[1]) as f64 + 0.5, (i / n[0] / n[1]) as f64 + 0.5)
    };
    let all = n.iter().product();
    Smoke {
        grid,
        cells: (0..all)
            .map(|i| {
                let p = at(i);
                let s = share(p);
                cloud(p).0.map(|v| f16::from_f32(s * v))
            })
            .collect(),
        color: (0..all)
            .map(|i| {
                let c = cloud(at(i)).1.map(|v| (v * 255.0) as u8);
                [c[0], c[1], c[2], 255]
            })
            .collect(),
        look: SmokeLook { phase: 0.2, light },
        bits: vec![],
        curds: None,
    }
}
fn seen(smoke: &[Smoke]) -> Vec<[f32; 3]> {
    let scene = Scene::parse(r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.3,0.35,0.4],"zenith":[0.2,0.3,0.5],"materials":{"m":{"base_color":[0.4,0.4,0.4],"roughness":1,"metallic":0}},
        "objects":[{"path":"/Ground","material":"m","points":[[-40,-40,0],[40,-40,0],[40,40,0],[-40,40,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]},
            {"path":"/Post","material":"m","points":[[1,-9,0],[2,-9,0],[2,9,14],[1,9,14]],"triangles":[[0,1,2],[0,2,3]],"poses":[{"p":[0,0,0],"q":[0,0,0,1]}]}],
        "cameras":[{"path":"/Camera","vfov_rad":0.7,"poses":[{"p":[0,-24,6],"q":[0.7071067811865476,0,0,0.7071067811865476]}]}],
        "lights":[{"path":"/Sun","position":[-3000,-2000,2500],"color":[1,0.95,0.85],"power_w":5e8,"radius_m":20}]}"#).unwrap();
    let s = Settings {
        width: W,
        height: W,
        samples: 64,
        shutter: [0.0, 0.0],
        bounces: 2,
        slices: 1,
        clamp: 1e9,
        denoise: true,
    };
    gpu::Gpu::new(&scene)
        .unwrap()
        .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], smoke, 1, &s)
        .unwrap()
        .0
}
/// Mean and worst difference in blocks of 8 by 8 pixels, as shares of the whole picture's mean light.
fn off(a: &[[f32; 3]], b: &[[f32; 3]]) -> [f32; 2] {
    let mean = b.iter().flatten().sum::<f32>() / (3 * b.len()) as f32;
    let mut d = vec![];
    for y in (0..W).step_by(8) {
        for x in (0..W).step_by(8) {
            for c in 0..3 {
                let m = |p: &[[f32; 3]]| (0..64).map(|k| p[(y + k / 8) * W + x + k % 8][c]).sum::<f32>() / 64.0;
                d.push((m(a) - m(b)).abs() / mean);
            }
        }
    }
    [d.iter().sum::<f32>() / d.len() as f32, d.iter().copied().fold(0.0, f32::max)]
}
#[test]
fn halves_of_a_cloud_look_like_the_whole() {
    let mut bad = vec![];
    for light in [SmokeLight::Fitted, SmokeLight::Followed] {
        let all = [N; 3];
        let whole = seen(&[part(light, [0; 3], all, |_| 1.0)]);
        // Cut through along x, with a soft edge or a hard one, or the same share of every cell.
        let soft = |p: DVec3| ((p.x + 1.0) / 2.0).clamp(0.0, 1.0) as f32;
        let hard = |p: DVec3| if p.x > 0.0 { 1.0 } else { 0.0 };
        // Two bodies that burn in one place are picked from as twice as many fires of half the strength, which lights
        // the smoke right beside them a little differently. Each body's light is worked out in its own box, so beyond
        // it the shade of the rest of the cloud under the sky is missing: up to a tenth in single places.
        for (name, a, b, most) in [
            (
                "a third and two thirds",
                part(light, [0; 3], all, |_| 0.33),
                part(light, [0; 3], all, |_| 0.67),
                [0.002, 0.06],
            ),
            ("soft cut", part(light, [0; 3], all, soft), part(light, [0; 3], all, |p| 1.0 - soft(p)), [0.001, 0.01]),
            (
                "front and back",
                part(light, [0; 3], all, |p| if p.y > 0.0 { 1.0 } else { 0.0 }),
                part(light, [0; 3], all, |p| if p.y > 0.0 { 0.0 } else { 1.0 }),
                [0.001, 0.01],
            ),
            (
                "own boxes",
                part(light, [20, 0, 0], [28, N, N], hard),
                part(light, [0; 3], [28, N, N], |p| 1.0 - hard(p)),
                [0.01, 0.15],
            ),
        ] {
            let (ab, ba) = (seen(&[again(&a), again(&b)]), seen(&[b, a]));
            let (o, turned) = (off(&ab, &whole), off(&ab, &ba));
            println!("{light:?}, {name}: mean and worst off {o:?}, in the other order {turned:?}");
            if o[0] > most[0] || o[1] > most[1] || turned[1] > 0.01 {
                bad.push(format!("{light:?} {name}: {o:?} {turned:?}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
fn again(s: &Smoke) -> Smoke {
    Smoke { grid: s.grid, cells: s.cells.clone(), color: s.color.clone(), look: s.look, bits: vec![], curds: None }
}

/// On an overcast day nothing casts a sharp shadow, but a cloud hides much of the sky and sends light of its own. Under
/// a cloud nothing was tuned on, ground and walls in the footage must come out as in the light that `followed` works out
/// in another way (rays for the first bounces, diffusion for the rest), and under a black one as geometry says.
/// Nothing in either is fitted to these clouds.
struct Shape(&'static str, fn(DVec3) -> f64);
const SHAPES: [Shape; 5] = [
    Shape("the lumpy ball", |p| cloud(p).0[0] as f64),
    // Clear of the camera before the wall, which would see the smoke itself.
    Shape("thin and low", |p| {
        let q = (p - DVec3::new(0.0, 0.0, 3.6)).abs();
        0.25 * (3.0 - 0.3 * q.x - 0.3 * q.y - 1.2 * q.z).clamp(0.0, 1.0) * (4.6 - p.y).clamp(0.0, 1.0)
    }),
    Shape("a thick slab, high up", |p| {
        5.0 * (1.5 * (1.4 - (p.z - 9.0).abs() + 0.4 * (1.7 * p.x).sin())).clamp(0.0, 1.0)
            * (5.4 - p.x.abs().max(p.y.abs())).clamp(0.0, 1.0)
    }),
    Shape("a tall uneven column off to one side", |p| {
        let r = ((p.x - 2.4).powi(2) + (p.y - 1.0).powi(2)).sqrt();
        3.0 * (1.5 * (2.2 + 0.7 * (1.3 * p.z).sin() + 0.4 * (2.9 * p.y).cos() - r)).clamp(0.0, 1.0)
            * (p.z - 1.4).clamp(0.0, 1.0)
    }),
    Shape("two puffs, one thin", |p| {
        3.0 * (1.8 - (p - DVec3::new(-2.5, 1.0, 4.0)).length()).clamp(0.0, 1.0)
            + 0.5 * (2.6 - (p - DVec3::new(2.4, -0.5, 6.0)).length()).clamp(0.0, 1.0)
    }),
];
fn painted(light: SmokeLight, shape: &Shape, c: u8) -> Smoke {
    let whole = part(light, [0; 3], [N; 3], |_| 1.0);
    let g = &whole.grid;
    let cells: Vec<_> = (0..g.cells())
        .map(|i| {
            let at = DVec3::new((i % N) as f64 + 0.5, (i / N % N) as f64 + 0.5, (i / N / N) as f64 + 0.5);
            [f16::from_f64(shape.1(g.origin + H * at)), f16::ZERO, f16::ZERO, f16::ZERO]
        })
        .collect();
    let color = vec![[c, c, c, 255]; cells.len()];
    Smoke { cells: cells.into(), color: color.into(), ..whole }
}
/// Mean light of grey footage under or beside the smoke: a floor seen from 0.9 m up, or a wall behind the smoke.
fn footage_light(ask: bool, wall: bool, lamp: f64, smoke: &[Smoke]) -> f32 {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let film = std::env::temp_dir().join(format!("stoked-sky-through-smoke-{}-{n}.png", std::process::id()));
    let mut e = png::Encoder::new(std::fs::File::create(&film).unwrap(), 8, 8);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Sixteen);
    e.write_header().unwrap().write_image_data(&[0x20u8, 0].repeat(8 * 8 * 3)).unwrap();
    let ask = if ask { r#""sky_through_smoke":true,"# } else { "" };
    let (p, q) =
        if wall { ("[0,5.2,4]", "[0.7071067811865476,0,0,0.7071067811865476]") } else { ("[0,0,0.9]", "[0,0,0,1]") };
    let (foot, head) = if wall { (0.0, 40.0) } else { (-90.0, -80.0) };
    let lights = if lamp > 0.0 {
        // As far off as the sun; at 1 a surface that faces it gets as much as from the whole sky.
        format!(
            r#"{{"path":"/Sun","position":[-1500,-2000,2500],"color":[1,0.95,0.85],"power_w":{},"radius_m":20}}"#,
            lamp * 0.5 * 1.25e7 * 4.0 * std::f64::consts::PI.powi(2)
        )
    } else {
        String::new()
    };
    let scene = Scene::parse(&format!(
        r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.4,0.4,0.4],"zenith":[0.6,0.6,0.6],{ask}
        "plate":{{"image":{:?},"p":{p},"q":{q},"tan":[1,1],"center":[0,0]}},
        "materials":{{"film":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true,"shaded":true}}}},
        "objects":[{{"path":"/Ground","material":"film","points":[[-60,-60,0],[60,-60,0],[60,60,0],[-60,60,0]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}},
            {{"path":"/Wall","material":"film","points":[[-60,6.1,{foot}],[60,6.1,{foot}],[60,6.1,{head}],[-60,6.1,{head}]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
        "cameras":[{{"path":"/Camera","vfov_rad":0.9,"poses":[{{"p":{p},"q":{q}}}]}}],"lights":[{lights}]}}"#,
        film.display().to_string(),
    ))
    .unwrap();
    let s = Settings {
        width: 32,
        height: 32,
        samples: 256,
        shutter: [0.0, 0.0],
        bounces: 1,
        slices: 1,
        clamp: 1e9,
        denoise: false,
    };
    let p = gpu::Gpu::new(&scene)
        .unwrap()
        .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], smoke, 1, &s)
        .unwrap()
        .0;
    std::fs::remove_file(&film).unwrap();
    p.iter().flatten().sum::<f32>() / (3 * p.len()) as f32
}
/// Share of the sky's light on a floor that gets past the smoke, by adding up the density in many directions.
fn sky_left(shape: &Shape) -> f64 {
    let (n, mut left, mut whole) = (64, 0.0, 0.0);
    for i in 0..n * n {
        let (u, a) = (((i / n) as f64 + 0.5) / n as f64, std::f64::consts::TAU * ((i % n) as f64 + 0.5) / n as f64);
        let to = DVec3::new(u.sqrt() * a.cos(), u.sqrt() * a.sin(), (1.0 - u).sqrt());
        let up = (to.z / 0.42).min(1.0);
        let sky = 0.4 + 0.2 * up * up * (3.0 - 2.0 * up);
        let deep: f64 = (0..700)
            .map(|k| to * (0.03 * (k as f64 + 0.5)))
            .filter(|p| p.x.abs().max(p.y.abs()) < 6.0 && p.z > 0.25 && p.z < 12.25)
            .map(|p| 0.03 * shape.1(p))
            .sum();
        left += sky * (-deep).exp();
        whole += sky;
    }
    left / whole
}
#[test]
fn a_cloud_dims_the_sky_for_shaded_footage() {
    let (mut worst, mut sum, mut n) = (0f32, 0f32, 0);
    for shape in &SHAPES {
        let black = footage_light(true, false, 0.0, &[painted(SmokeLight::Fitted, shape, 0)])
            / footage_light(true, false, 0.0, &[]);
        let free = sky_left(shape);
        println!("{:38} floor, black: {black:.3}, by geometry {free:.3}", shape.0);
        assert!((black as f64 - free).abs() < 0.04, "{}: {black} of the light, {free} of the sky", shape.0);
        for wall in [false, true] {
            for lamp in [0.0, 0.02, 3.0] {
                let clear = footage_light(true, wall, lamp, &[]);
                for c in [90, 235] {
                    let see = |ask, light| footage_light(ask, wall, lamp, &[painted(light, shape, c)]) / clear;
                    let (off, ours, followed) = (
                        see(false, SmokeLight::Fitted),
                        see(true, SmokeLight::Fitted),
                        see(true, SmokeLight::Followed),
                    );
                    let what = if wall { "wall " } else { "floor" };
                    println!(
                        "{:38} {what} lamp {lamp:4} color {c:3}: off {off:.3} now {ours:.3} followed {followed:.3} apart {:+.3}",
                        shape.0,
                        ours - followed
                    );
                    if lamp == 0.0 {
                        assert!((off - 1.0).abs() < 0.02, "{}: changed without being asked, {off}", shape.0);
                    }
                    worst = worst.max((ours - followed).abs());
                    sum += (ours - followed).abs();
                    n += 1;
                }
            }
        }
    }
    println!("apart {:.3} on average, {worst:.3} at worst, of the light without smoke", sum / n as f32);
    assert!(worst < 0.06 && sum / (n as f32) < 0.02);
}

/// A thing in the film that stands `before` our pieces is seen instead of a nearer piece, only where it stands, and smoke
/// goes on before it.
#[test]
fn footage_before_our_pieces_hides_them_but_not_the_smoke() {
    let film = std::env::temp_dir().join(format!("stoked-before-{}.png", std::process::id()));
    let mut e = png::Encoder::new(std::fs::File::create(&film).unwrap(), 8, 8);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Sixteen);
    e.write_header().unwrap().write_image_data(&[0x20u8, 0].repeat(8 * 8 * 3)).unwrap();
    let see = |before: bool, smoke: &[Smoke]| {
        // A wide black piece 8 m before a row that fills the left half of the picture; a backdrop far behind.
        let scene = Scene::parse(&format!(
            r#"{{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0.3,0.3,0.3],
            "plate":{{"image":{:?},"p":[0,-24,6],"q":[0.7071067811865476,0,0,0.7071067811865476],"tan":[1,1],"center":[0,0]}},
            "materials":{{"row":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true,"shaded":true,"before":{before}}},"film":{{"base_color":[0,0,0],"roughness":1,"metallic":0,"plate":true}},"ours":{{"base_color":[0,0,0],"roughness":1,"metallic":0}}}},
            "objects":[{{"path":"/Row","material":"row","points":[[-40,2,-40],[0,2,-40],[0,2,40],[-40,2,40]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}},
                {{"path":"/Backdrop","material":"film","points":[[-90,50,-90],[90,50,-90],[90,50,90],[-90,50,90]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}},
                {{"path":"/Beam","material":"ours","points":[[-40,-6.5,5],[40,-6.5,5],[40,-6.5,7],[-40,-6.5,7]],"triangles":[[0,1,2],[0,2,3]],"poses":[{{"p":[0,0,0],"q":[0,0,0,1]}}]}}],
            "cameras":[{{"path":"/Camera","vfov_rad":0.7,"poses":[{{"p":[0,-24,6],"q":[0.7071067811865476,0,0,0.7071067811865476]}}]}}],"lights":[]}}"#,
            film.display().to_string()
        ))
        .unwrap();
        let s = Settings {
            width: 64,
            height: 64,
            samples: 16,
            shutter: [0.0, 0.0],
            bounces: 1,
            slices: 1,
            clamp: 1e9,
            denoise: false,
        };
        let p = gpu::Gpu::new(&scene)
            .unwrap()
            .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], smoke, 1, &s)
            .unwrap()
            .0;
        [24, 40].map(|x| p[32 * 64 + x][0])
    };
    let smoke = [painted(SmokeLight::Fitted, &SHAPES[0], 0)];
    let (plain, over, dusty) = (see(false, &[]), see(true, &[]), see(true, &smoke));
    std::fs::remove_file(&film).unwrap();
    assert!(plain[0] < 0.1 && plain[1] < 0.1, "the beam is nearer than both: {plain:?}");
    // The beam still takes a little of the sky from the row.
    assert!(over[0] > 0.85, "the row does not hide the beam: {over:?}");
    assert!(over[1] < 0.1, "beside the row the beam is gone too: {over:?}");
    assert!(dusty[0] < 0.7, "the row hides the black smoke before it: {dusty:?}");
}
