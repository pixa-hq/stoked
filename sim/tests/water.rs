//! Water against what is known about water.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use stoked_core::{
    DVec3,
    time::{Clock, Fps},
};
use stoked_sim::{
    gas::Grid,
    water::{Settings, Water},
};

const CLOCK: Clock = Clock { fps: Fps(24, 1), start: 1 };
fn tank(n: [usize; 3], h: f64, settings: Settings, wet: impl Fn([usize; 3]) -> bool) -> Water {
    let grid = Grid { n, h, origin: DVec3::ZERO };
    let mut w = Water::new(grid, settings).unwrap();
    w.set_solids(&[], &[], &CLOCK).unwrap();
    let cells: Vec<usize> = (0..grid.cells()).filter(|i| wet(grid.cell(*i))).collect();
    w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
    w
}
/// Mean height of the water, and the fastest particle.
fn state(w: &Water) -> (f64, f64) {
    let (s, m) = w.particles();
    (
        s.iter().map(|s| s.x[2] as f64).sum::<f64>() / s.len() as f64 * w.grid.h,
        m.iter().map(|m| m.v.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max),
    )
}

#[test]
fn still_water_stays_still() {
    let mut w = tank([32, 32, 32], 0.05, Settings::default(), |c| c[2] < 16);
    let (before, _) = state(&w);
    let (mut fast, mut usual) = (0.0f64, 0.0f64);
    let mut body = 0.0f64;
    for i in 0..96 {
        let r = w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        let ((z, v), m) = (state(&w), w.particles().1);
        let typical = (m.iter().map(|m| m.v.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sum::<f64>()
            / m.len() as f64)
            .sqrt();
        if i % 8 == 0 {
            println!(
                "{i}: height {z:.4} m, fastest {v:.4} m/s, typical {typical:.5}, {} rounds in {} steps",
                r.iterations, r.steps
            );
        }
        let mut all: Vec<f64> = m.iter().map(|m| m.v.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt()).collect();
        let k = all.len() - 1 - all.len() / 1000;
        body = body.max(*all.select_nth_unstable_by(k, f64::total_cmp).1);
        (fast, usual) = (fast.max(v), usual.max(typical));
    }
    let (after, _) = state(&w);
    assert!((after - before).abs() < 0.01 * before, "mean height went from {before} to {after}");
    // Over the whole run, not just at its end. Waves one cell long travel at 0.7 m/s.
    assert!(usual < 0.01, "still water moves at {usual} m/s");
    println!("worst: typical {usual:.4}, 999 of 1000 below {body:.4}, single drop {fast:.4} m/s");
    assert!(body < 0.15, "one particle in a thousand moves at {body} m/s");
    // A drop that falls half a cell reaches 0.7 m/s; none may do worse.
    assert!(fast < 0.7, "still water moves at {fast} m/s");
}

/// Martin and Moyce 1952, table 1: square column, a = 4.5 in, mean of three runs. T is set to 0.80 where Z = 1.44, as
/// in the paper.
const FRONT: [[f64; 2]; 12] = [
    [1.44, 0.80],
    [1.89, 1.19],
    [2.56, 1.66],
    [3.0, 1.94],
    [3.44, 2.17],
    [3.89, 2.38],
    [4.56, 2.85],
    [5.0, 3.19],
    [5.5, 3.37],
    [6.0, 3.67],
    [6.5, 3.99],
    [7.0, 4.29],
];
#[test]
fn dam_break_matches_measurements() {
    let a = 0.1143;
    let cells = 32;
    let mut w = tank([256, 16, 48], a / cells as f64, Settings { lively: 0.95, ..Settings::default() }, |c| {
        c[0] < cells && c[2] < cells
    });
    let (mut path, dt) = (vec![[1.0, 0.0]], 0.002);
    while path.last().unwrap()[0] < 7.2 && path.len() < 400 {
        w.advance(dt, &[], &CLOCK).unwrap();
        // The front: past it lies a cell's width of water one cell deep in total, not one stray drop.
        let mut x: Vec<f32> = w.particles().0.iter().map(|s| s.x[0]).collect();
        let k = x.len() - 1 - 16 * 8;
        x.select_nth_unstable_by(k, f32::total_cmp);
        path.push([x[k] as f64 / cells as f64, w.time * (9.81 / a).sqrt()]);
    }
    let when = |z: f64| {
        let i = path.iter().position(|p| p[0] >= z).expect("front never got there");
        let (p, q) = (path[i - 1], path[i]);
        p[1] + (q[1] - p[1]) * (z - p[0]) / (q[0] - p[0])
    };
    let shift = 0.80 - when(1.44);
    let mut worst = 0.0f64;
    for [z, t] in FRONT {
        let ours = when(z) + shift;
        println!("Z {z:.2}: measured T {t:.2}, ours {ours:.2} ({:+.1}%)", 100.0 * (ours / t - 1.0));
        worst = worst.max((ours / t - 1.0).abs());
    }
    assert!(worst < 0.12, "off by {:.0}% somewhere", worst * 100.0);
}

#[test]
fn repeats_exactly() {
    let run = || {
        let mut w =
            tank([48, 32, 32], 0.05, Settings { spray: 1.0, white_room: 200_000, ..Settings::default() }, |c| {
                c[0] < 16 && c[2] < 28
            });
        for _ in 0..30 {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        }
        let (s, m) = w.particles();
        let mut all: Vec<_> =
            s.iter().zip(m).map(|(s, m)| (s.id, s.x.map(f32::to_bits), m.v.map(f32::to_bits))).collect();
        all.sort_unstable();
        (all, w.whitewater().iter().map(|w| (w.id, w.x.map(f32::to_bits), w.life.to_bits())).collect::<Vec<_>>())
    };
    let (a, b) = (run(), run());
    println!("{} particles, {} grains", a.0.len(), a.1.len());
    assert!(a.1.len() > 100, "no whitewater");
    assert!(a == b, "two runs differ");
}

/// The GPU picks the drops that are in the air, and adds them up to a mist, as the processor would. A picture that is
/// still being read is not written over.
#[test]
fn drops_and_mist_are_what_the_processor_finds() {
    let mut w = tank([48, 32, 32], 0.05, Settings { spray: 3.0, white_room: 200_000, ..Settings::default() }, |c| {
        c[0] < 16 && c[2] < 28
    });
    let (none, clear, _) = w.spray(0.3, [1, 2, 3, 4]).unwrap();
    assert!(none.is_empty() && clear.iter().all(|c| c.iter().all(|x| x.to_f32() == 0.0)));
    for _ in 0..24 {
        w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
    }
    let (g, each) = (w.grid, 0.3f32);
    let (drops, mist, tint) = w.spray(each, [1, 2, 3, 4]).unwrap();
    let list = |v: &[stoked_sim::water::White]| {
        v.iter().map(|w| (w.id, w.x.map(f32::to_bits), w.v.map(f32::to_bits), w.life.to_bits())).collect::<Vec<_>>()
    };
    let own: Vec<_> = w.whitewater().into_iter().filter(|d| w.wetness(d.x) <= 0.25).collect();
    println!("{} of {} grains fly", drops.len(), w.whites);
    assert!(own.len() > 100 && own.len() < w.whites);
    assert!(list(&drops) == list(&own) && list(&w.flying().unwrap()) == list(&own), "other drops");
    let mut air = vec![0f64; g.cells()];
    for d in &own {
        let x = DVec3::from_array(d.x.map(f64::from)) - 0.5;
        let b = x.floor();
        for k in 0..8 {
            let e = DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64);
            let q = b + e;
            if q.cmpge(DVec3::ZERO).all() && q.cmplt(DVec3::from_array(g.n.map(|x| x as f64))).all() {
                let t = DVec3::ONE - (x - q).abs();
                air[g.at([q.x as usize, q.y as usize, q.z as usize])] += t.x * t.y * t.z;
            }
        }
    }
    let before = mist.to_vec();
    let thick = before.iter().filter(|m| m[0].to_f32() > 0.0).count();
    let far = air
        .iter()
        .zip(&before)
        .map(|(a, m)| {
            let want = (a * each as f64).min(60.0);
            ((m[0].to_f32() as f64 - want).abs() - want * 5e-4).max(0.0)
        })
        .fold(0.0, f64::max);
    println!("{thick} cells with mist, off by {far:.1e} beside the rounding of a half float");
    assert!(thick > 100 && far < 2e-5 && mist.len() == g.cells());
    assert!(
        before.iter().all(|m| m[1..].iter().all(|x| x.to_f32() == 0.0))
            && tint.len() == g.cells()
            && tint.iter().all(|c| *c == [1, 2, 3, 4])
    );
    // `held` is read only after the water has gone on and other pictures were made.
    let (_, held, _) = w.spray(each, [1, 2, 3, 4]).unwrap();
    for _ in 0..3 {
        w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
    }
    let later = w.spray(each, [1, 2, 3, 4]).unwrap().1;
    assert!(held[..] == before[..], "a picture in use was written over");
    assert!(later[..] != before[..]);
}

/// The drawn surface too: particles lie in memory in another order in every run, so sums over them must not depend on
/// it.
#[test]
fn foamy_surface_repeats_exactly() {
    let run = || {
        let mut w =
            tank([48, 32, 32], 0.05, Settings { aerate: 1.0, ..Settings::default() }, |c| c[0] < 16 && c[2] < 28);
        for _ in 0..20 {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        }
        w.surface(2, 2, 1.0).unwrap()
    };
    let (a, b) = (run(), run());
    let bits = |v: &[[f32; 3]]| v.iter().map(|x| x.map(f32::to_bits)).collect::<Vec<_>>();
    assert!(a.points.len() > 1000);
    assert!(
        a.triangles == b.triangles
            && bits(&a.points) == bits(&b.points)
            && bits(&a.normals) == bits(&b.normals)
            && a.foam.iter().map(|f| f.to_bits()).eq(b.foam.iter().map(|f| f.to_bits())),
        "two runs draw different surfaces"
    );
}

#[test]
fn surface_is_closed_and_the_right_size() {
    let mut w = tank([32, 32, 32], 0.05, Settings::default(), |c| {
        (8..24).contains(&c[0]) && (8..24).contains(&c[1]) && (8..24).contains(&c[2])
    });
    let s = w.surface(2, 2, 1.0).unwrap();
    // Every edge is used once each way, and the volume enclosed is that of the block of water.
    let mut edges = std::collections::HashMap::new();
    for t in &s.triangles {
        for k in 0..3 {
            *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    assert!(edges.iter().all(|((a, b), n)| edges.get(&(*b, *a)) == Some(n)), "the mesh has holes");
    let p = |i: u32| DVec3::from_array(s.points[i as usize].map(f64::from));
    let volume: f64 = s.triangles.iter().map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0).sum();
    println!("{} triangles, volume {volume:.4}, water {:.4}", s.triangles.len(), 0.8f64.powi(3));
    assert!((volume / 0.8f64.powi(3) - 1.0).abs() < 0.06, "surface holds {volume} m3");
    for _ in 0..12 {
        w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
    }
    assert_eq!(w.surface(2, 2, 1.0).unwrap().triangles.len() % 2, 0);
}

/// `cargo test --release -p stoked-sim --test water speed -- --ignored --nocapture`, with the GPU to itself.
/// STOKED_PROFILE=1 splits it by kernel.
#[test]
#[ignore]
fn speed() {
    let mut w =
        tank([256, 128, 96], 0.05, Settings { spray: 1.0, white_room: 2_000_000, ..Settings::default() }, |c| {
            c[0] < 80 && c[2] < 64
        });
    for _ in 0..12 {
        w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
    }
    if std::env::var("STOKED_PROFILE").is_ok() {
        *w.profile.borrow_mut() = Some(Default::default());
    }
    let (t, mut gpu, mut steps, mut rounds, mut last) = (std::time::Instant::now(), 0.0, 0, 0, Default::default());
    for _ in 0..24 {
        let r = w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        gpu += r.seconds;
        steps += r.steps;
        rounds += r.iterations;
        last = r;
    }
    println!(
        "{} cells, {} steps, {rounds} rounds, {:.1} ms a frame ({:.1} on the GPU), {:.2} ms a step; {last:?}",
        w.grid.cells(),
        steps,
        t.elapsed().as_secs_f64() / 24.0 * 1e3,
        gpu / 24.0 * 1e3,
        gpu / steps as f64 * 1e3
    );
    let t = std::time::Instant::now();
    for ratio in [1, 2] {
        let s = w.surface(ratio, 2, 1.0).unwrap();
        println!(
            "surface x{ratio}: {} triangles, {:.1} ms, {:.1} on the GPU",
            s.triangles.len(),
            t.elapsed().as_secs_f64() * 1e3,
            s.seconds * 1e3
        );
    }
    if let Some(p) = w.profile.borrow().as_ref() {
        let mut p: Vec<_> = p.iter().collect();
        p.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (name, (t, n)) in p.iter().take(22) {
            println!("{name:>20} {:7.3} ms a step, {:4.1} runs", t / steps as f64 * 1e3, *n as f64 / steps as f64);
        }
    }
}

fn block(size: DVec3, poses: Vec<stoked_core::scene::Pose>) -> stoked_core::scene::Object {
    use stoked_core::scene::{Bvh, Object};
    let points: Vec<DVec3> = (0..8)
        .map(|k| DVec3::new((k & 1) as f64 - 0.5, (k >> 1 & 1) as f64 - 0.5, (k >> 2) as f64 - 0.5) * size)
        .collect();
    let triangles = vec![
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    Object {
        path: "/Set/Block".into(),
        material: "m".into(),
        bvh: Bvh::build(&points, &triangles),
        shapes: vec![],
        points,
        triangles,
        colors: vec![],
        poses,
        spin: None,
        ghost: false,
        offset_frames: 0.0,
    }
}

/// A plunger pushed into a tank lifts the water by exactly the volume it takes up, and no water gets into it.
#[test]
fn moving_block_pushes_water_aside() {
    use stoked_core::scene::Pose;
    let grid = Grid { n: [32, 32, 32], h: 0.05, origin: DVec3::ZERO };
    let mut w = Water::new(grid, Settings::default()).unwrap();
    let poses = (0..49)
        .map(|f| Pose { p: DVec3::new(0.8, 0.8, 1.2 - 0.6 * (f as f64 / 24.0).min(1.0)), q: Default::default() })
        .collect();
    let objects = [block(DVec3::new(0.8, 0.8, 0.8), poses)];
    w.set_solids(&objects, &[0], &CLOCK).unwrap();
    w.fill(&(0..grid.cells()).filter(|i| grid.cell(*i)[2] < 14).collect::<Vec<_>>(), |_| Some(DVec3::ZERO)).unwrap();
    let (before, count) = (state(&w).0, w.count);
    for _ in 0..48 {
        w.advance(1.0 / 24.0, &objects, &CLOCK).unwrap();
    }
    // The block ends with its bottom at 0.2 m. Water stands at 0.7 m over 2.56 m2, then higher around the block.
    let within = w
        .particles()
        .0
        .iter()
        .filter(|s| (0..2).all(|a| (s.x[a] * 0.05 - 0.8).abs() < 0.39) && s.x[2] * 0.05 > 0.21)
        .count();
    let top = {
        let mut z: Vec<f32> = w.particles().0.iter().map(|s| s.x[2] * 0.05).collect();
        let k = z.len() * 99 / 100;
        *z.select_nth_unstable_by(k, f32::total_cmp).1
    };
    let level = (0.7 * 2.56 - 0.2 * 0.64) / (2.56 - 0.64);
    println!(
        "mean height {before:.3} to {:.3}, level {top:.3}, expected {level:.3}, {within} inside the block, {} of {count} left",
        state(&w).0,
        w.count
    );
    assert_eq!(w.count, count);
    assert!(within * 1000 < count, "{within} particles are inside the block");
    assert!((top as f64 / level - 1.0).abs() < 0.05, "water stands at {top}, should be {level}");
}

/// A solid is wet where water ran over it, dry where none came, and dries evenly once the water is gone; without
/// `dries` no account is kept.
#[test]
fn ground_is_wet_where_water_ran() {
    use stoked_core::scene::Pose;
    let grid = Grid { n: [32, 32, 16], h: 0.05, origin: DVec3::ZERO };
    let still = |p| vec![Pose { p, q: Default::default() }];
    // A shelf 0.3 m high; water dropped on its left end runs off at x = 0 and leaves the box.
    let shelf = [block(DVec3::new(1.4, 1.8, 0.3), still(DVec3::new(0.8, 0.8, 0.15)))];
    let run = |dries: f64| {
        let mut w =
            Water::new(grid, Settings { open: [true, false, false, false, true, true], dries, ..Default::default() })
                .unwrap();
        w.set_solids(&shelf, &[0], &CLOCK).unwrap();
        w.fill(
            &(0..grid.cells())
                .filter(|i| {
                    let c = grid.cell(*i);
                    c[0] >= 3 && c[0] < 6 && c[1] >= 8 && c[1] < 24 && c[2] >= 7 && c[2] < 10
                })
                .collect::<Vec<_>>(),
            |_| Some(DVec3::new(-1.5, 0.0, 0.0)),
        )
        .unwrap();
        w
    };
    let top = |w: &Water, x: usize| w.soaked([0.5; 3]).unwrap().unwrap().cells[(6 * 32 + 16) * 32 + x];
    let mut w = run(2.0);
    for _ in 0..6 {
        w.advance(1.0 / 24.0, &shelf, &CLOCK).unwrap();
    }
    let (under, far) = (top(&w, 4), top(&w, 28));
    println!("WET after 6 frames {under} under the water, {far} at the other end");
    assert!(under > 200 && far == 0);
    for _ in 0..90 {
        w.advance(1.0 / 24.0, &shelf, &CLOCK).unwrap();
    }
    println!("WET after 4 s {} under the water, {} particles left", top(&w, 4), w.count);
    assert!(top(&w, 4) == 0, "it never dries");
    assert!(run(0.0).soaked([0.5; 3]).unwrap().is_none());
    let twice = [(); 2].map(|_| {
        let mut w = run(2.0);
        for _ in 0..12 {
            w.advance(1.0 / 24.0, &shelf, &CLOCK).unwrap();
        }
        w.soaked([0.5; 3]).unwrap().unwrap().cells
    });
    assert!(twice[0][..] == twice[1][..], "the map differs between two runs");
}

/// Foam poured onto a pool stays there for as long as `rests` says once the water is quiet, and goes as fast as `foam`
/// says without it.
#[test]
fn foam_rests_on_a_quiet_pool() {
    use stoked_sim::water::Feed;
    let white = |rests: f64| {
        let mut w =
            tank([32, 32, 32], 0.03, Settings { foam: 1.5, rests, arrives: 1.0, ..Default::default() }, |c| c[2] < 10);
        let cells = (0..w.grid.cells())
            .filter(|i| {
                let c = w.grid.cell(*i);
                c[2] >= 10 && c[2] < 13 && c[0] >= 4 && c[0] < 28 && c[1] >= 4 && c[1] < 28
            })
            .collect();
        w.set_feeds(&[Feed { cells, speed: DVec3::ZERO }]).unwrap();
        for _ in 0..8 {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        }
        w.set_feeds(&[]).unwrap();
        let mean = |w: &Water| {
            let s = w.surface(1, 2, 1.0).unwrap();
            s.foam.iter().map(|f| *f as f64).sum::<f64>() / s.foam.len() as f64
        };
        let first = mean(&w);
        for _ in 0..96 {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        }
        (first, mean(&w))
    };
    let (gone, stays) = (white(0.0), white(20.0));
    println!("FOAM share of white before and 4 s later: {gone:.3?} without a rest, {stays:.3?} with 20 s");
    assert!(gone.0 > 0.03 && stays.0 > 0.03, "the feed brings no foam");
    assert!(stays.1 > 0.4 * stays.0 && gone.1 < 0.1 * stays.1);
}

/// A program can fill, pour and push; an inflow delivers what its size and speed say.
#[test]
fn programs_and_inflows() {
    use stoked_sim::{water::Feed, water_program::Hooks};
    let code = "static bool fill(thread float3 &v, Point at, constant Params &P) { return at.p.z < P.level; }\nstatic void push(thread float3 &v, Point at, constant Params &P) { v.x += at.dt * P.wind; }";
    let mut w = tank([32, 32, 32], 0.05, Settings::default(), |_| false);
    let hooks = Hooks::compile(&w, code, &["level", "wind"]).unwrap();
    w.set_program(hooks);
    w.set_values(&[0.4, 4.905, 0.0], 1.0);
    let cells: Vec<usize> = w.filled().unwrap().into_iter().map(|c| c.0).collect();
    assert_eq!(cells.len(), 32 * 32 * 8);
    w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
    for _ in 0..240 {
        w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
    }
    // Pushed sideways at half of gravity, the surface tilts one in two around the same middle, until the low side runs
    // dry.
    let half = |right: bool| {
        let z: Vec<f32> = w.particles().0.iter().filter(|s| (s.x[0] > 16.0) == right).map(|s| s.x[2]).collect();
        z.len() as f64 / 8.0 / (16.0 * 32.0) * 0.05
    };
    println!("mean depth {:.3} left, {:.3} right", half(false), half(true));
    assert!((half(true) - half(false) - 0.4).abs() < 0.08, "tilt is wrong");
    let bad = Hooks::compile(
        &w,
        "static bool fill(thread float3 &v, Point at, constant Params &P) {\n return at.depth < 1; }",
        &[],
    )
    .err()
    .unwrap();
    assert!(bad.code == "BAD_PROGRAM" && bad.path.starts_with("program:2"), "{bad:?}");

    // A pipe 0.3 m square at 2 m/s for one second brings 0.18 m3.
    for poured in [false, true] {
        let mut w = tank([48, 32, 32], 0.05, Settings::default(), |_| false);
        let g = w.grid;
        if poured {
            let hooks = Hooks::compile(&w, "static bool pour(thread float3 &v, Point at, constant Params &P) { v = float3(2, 0, 0); return at.p.x < 0.1 && all(abs(at.p.yz - float2(0.8, 0.8)) < 0.15); }", &[]).unwrap();
            w.set_program(hooks);
        } else {
            let cells = (0..g.cells())
                .filter(|i| {
                    let p = g.center(g.cell(*i));
                    p.x < 0.1 && (p.y - 0.8).abs() < 0.15 && (p.z - 0.8).abs() < 0.15
                })
                .collect();
            w.set_feeds(&[Feed { cells, speed: DVec3::new(2.0, 0.0, 0.0) }]).unwrap();
        }
        for _ in 0..24 {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
        }
        let volume = w.count as f64 / 8.0 * 0.05f64.powi(3);
        println!("poured {volume:.3} m3, expected 0.18 to 0.19");
        assert!((volume / 0.185 - 1.0).abs() < 0.12, "poured {volume} m3");
        // Falling 0.95 m at most, it can reach 4.8 m/s, and splashes a little more.
        let fastest = w.particles().1.iter().map(|m| m.v.iter().map(|x| x * x).sum::<f32>().sqrt()).fold(0.0, f32::max);
        println!("poured water expected near 4.8, reaches {fastest:.2} m/s");
        assert!(fastest < 7.0, "{fastest} m/s");
    }
}

/// Water with nowhere to go under a plunger that keeps coming must not blow up.
#[test]
fn trapped_water_does_not_explode() {
    use stoked_core::scene::Pose;
    let grid = Grid { n: [32, 32, 32], h: 0.05, origin: DVec3::ZERO };
    let mut w = Water::new(grid, Settings { open: [false; 6], ..Default::default() }).unwrap();
    let poses =
        (0..49).map(|f| Pose { p: DVec3::new(0.8, 0.8, 1.5 - 0.02 * f as f64), q: Default::default() }).collect();
    let objects = [block(DVec3::new(2.0, 2.0, 1.0), poses)];
    w.set_solids(&objects, &[0], &CLOCK).unwrap();
    w.fill(&(0..grid.cells()).filter(|i| grid.cell(*i)[2] < 14).collect::<Vec<_>>(), |_| Some(DVec3::ZERO)).unwrap();
    let mut peak: f64 = 0.0;
    for f in 0..40 {
        let r = w.advance(1.0 / 24.0, &objects, &CLOCK).unwrap();
        println!("surface {f}: peak {:.2} rounds {} steps {} left {:.1e}", r.peak, r.iterations, r.steps, r.left);
        peak = peak.max(r.peak);
    }
    println!("fastest expected below 20, is {peak:.2} m/s");
    assert!(peak < 20.0, "{peak} m/s");
}

/// A source pouring for seconds over rock full of cracks narrower than a cell stays calm.
#[test]
fn source_over_cracks_stays_calm() {
    use stoked_core::scene::Pose;
    use stoked_sim::water::Feed;
    let grid = Grid { n: [48, 32, 32], h: 0.02, origin: DVec3::ZERO };
    for (width, gap) in [(0.071, 0.011), (0.093, 0.016), (0.052, 0.007)] {
        let mut w = Water::new(grid, Settings { open: [false, true, false, false, false, true], ..Default::default() })
            .unwrap();
        // Rows of tilted slabs, their tops at about 0.2 m.
        let slabs: Vec<_> = (0..12)
            .map(|k| {
                block(
                    DVec3::new(width, 0.8, 0.4),
                    vec![Pose {
                        p: DVec3::new(k as f64 * (width + gap), 0.32, 0.005 * (k % 3) as f64),
                        q: stoked_core::DQuat::from_rotation_y(0.05 * (k % 4) as f64 - 0.07),
                    }],
                )
            })
            .collect();
        w.set_solids(&slabs, &(0..12).collect::<Vec<_>>(), &CLOCK).unwrap();
        let cells = (0..grid.cells())
            .filter(|i| {
                let p = grid.center(grid.cell(*i));
                p.x < 0.3 && p.z < 0.3
            })
            .collect();
        w.set_feeds(&[Feed { cells, speed: DVec3::new(1.5, 0.1, -0.1) }]).unwrap();
        let mut peak: f64 = 0.0;
        for _ in 0..96 {
            peak = peak.max(w.advance(1.0 / 24.0, &slabs, &CLOCK).unwrap().peak);
        }
        println!("fastest expected below 12, is {peak:.2} m/s with {} particles", w.count);
        assert!(peak < 12.0, "{peak} m/s");
    }
}

/// A thin sheet on a slope that cuts through the cells speeds up as gravity says, less what a rough wall takes. It must
/// not stick.
#[test]
fn thin_sheet_slides_down_a_slope() {
    use stoked_core::scene::Pose;
    let (h, tilt) = (0.02, 0.27f64);
    let grid = Grid { n: [128, 16, 64], h, origin: DVec3::ZERO };
    let mut w =
        Water::new(grid, Settings { open: [true, true, false, false, true, true], ..Default::default() }).unwrap();
    // The top of the slab falls from 0.9 m at x = 0 towards +x.
    let down = DVec3::new(tilt.cos(), 0.0, -tilt.sin());
    let up = DVec3::new(tilt.sin(), 0.0, tilt.cos());
    let slab = [block(
        DVec3::new(6.0, 2.0, 1.0),
        vec![Pose {
            p: DVec3::new(0.0, 0.16, 0.9) + down * 1.0 - up * 0.5,
            q: stoked_core::DQuat::from_rotation_y(tilt),
        }],
    )];
    w.set_solids(&slab, &[0], &CLOCK).unwrap();
    let above = |p: DVec3| (p - DVec3::new(0.0, 0.0, 0.9)).dot(up);
    let cells: Vec<usize> = (0..grid.cells())
        .filter(|i| {
            let p = grid.center(grid.cell(*i));
            p.x > 0.3 && p.x < 0.9 && above(p) > 0.0 && above(p) < 0.06
        })
        .collect();
    w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
    for _ in 0..12 {
        w.advance(1.0 / 24.0, &slab, &CLOCK).unwrap();
    }
    let m = w.particles().1;
    let v = m.iter().map(|m| m.v[0] as f64 * down.x + m.v[2] as f64 * down.z).sum::<f64>() / m.len() as f64;
    let free = 9.81 * tilt.sin() * 0.5;
    println!("{} particles slide at {v:.3} m/s, free fall along the slope {free:.3}", m.len());
    assert!(m.len() > 1000 && v > 0.75 * free && v < 1.05 * free, "slides at {v} m/s, {free} without friction");
}

/// Water piles up where a cell keeps far more than the 8 that fill it, or goes on filling. A breaking front crowds
/// cells too, but moves on. Returns the longest stay of a cell over 16 times full, in frames; the most ever in a cell;
/// the share of the water in cells over 4 times full, in the second half; and how much fuller the fullest cell is in
/// the last third than in the middle one, both averaged.
fn piles(w: &mut Water, solids: &[stoked_core::scene::Object], frames: usize) -> (u32, u32, f64, f64) {
    let n = w.grid.n;
    let mut stay = vec![0u32; w.grid.cells()];
    let (mut longest, mut most, mut share, mut full) = (0, 0, 0.0, vec![]);
    for f in 0..frames {
        w.advance(1.0 / 24.0, solids, &CLOCK).unwrap();
        let mut count = vec![0u32; stay.len()];
        for s in w.particles().0 {
            let c = [0, 1, 2].map(|a| (s.x[a] as usize).min(n[a] - 1));
            count[(c[2] * n[1] + c[1]) * n[0] + c[0]] += 1;
        }
        for (s, c) in stay.iter_mut().zip(&count) {
            *s = if *c > 128 { *s + 1 } else { 0 };
            longest = longest.max(*s);
        }
        full.push(*count.iter().max().unwrap() as f64);
        most = most.max(*count.iter().max().unwrap());
        if f >= frames / 2 {
            share += count.iter().filter(|c| **c > 32).sum::<u32>() as f64
                / w.count.max(1) as f64
                / (frames - frames / 2) as f64;
        }
    }
    let third = |k: usize| full[frames * k / 3..frames * (k + 1) / 3].iter().sum::<f64>() / (frames / 3) as f64;
    (longest, most, share, third(2) / third(1))
}

/// Wherever a shelf's top lies between two planes of the grid, flat or tilted, water runs over it and does not drain
/// into slivers of cells no particle fits into.
#[test]
fn water_does_not_pile_up_on_a_shelf() {
    use stoked_core::{DQuat, scene::Pose};
    use stoked_sim::water::Feed;
    let grid = Grid { n: [48, 16, 32], h: 0.02, origin: DVec3::ZERO };
    let (mut worst, mut most, mut share, mut grows) = (0, 0, 0.0f64, 0.0f64);
    for tilt in [0.0, 0.03, -0.1] {
        let mut line = vec![];
        for k in 0..16 {
            let mut w =
                Water::new(grid, Settings { open: [false, true, false, false, false, true], ..Default::default() })
                    .unwrap();
            let shelf = [block(
                DVec3::new(1.2, 0.8, 0.2),
                vec![Pose { p: DVec3::new(0.5, 0.16, 0.1 + k as f64 / 16.0 * 0.02), q: DQuat::from_rotation_y(tilt) }],
            )];
            w.set_solids(&shelf, &[0], &CLOCK).unwrap();
            let cells = (0..grid.cells())
                .filter(|i| {
                    let p = grid.center(grid.cell(*i));
                    p.x < 0.1 && p.z > 0.32 && p.z < 0.4
                })
                .collect();
            w.set_feeds(&[Feed { cells, speed: DVec3::new(1.0, 0.0, 0.0) }]).unwrap();
            let (l, m, s, g) = piles(&mut w, &shelf, 96);
            line.push(format!("{l}/{m}/{:.1}%/{g:.2}", 100.0 * s));
            (worst, most, share, grows) = (worst.max(l), most.max(m), share.max(s), grows.max(g));
        }
        println!(
            "SHELF tilt {tilt}: frames over 128 / most / share over 32 / growth, for 16 heights: {}",
            line.join(" ")
        );
    }
    println!("SHELF worst: {worst} frames, {most} in a cell, {:.2}%, growth {grows:.2}", 100.0 * share);
    assert!(worst <= 3, "a cell stayed over 16 times full for {worst} frames");
    assert!(share < 0.01, "{:.1}% of the water stands in crowded cells", 100.0 * share);
    assert!(grows < 2.0, "the fullest cell goes on filling, {grows:.2} times from the middle third to the last");
}

/// The water of a tank, taken apart. Per frame: mean height, the height it would have packed 8 to a cell in its
/// columns, energy of motion per mass.
struct Look {
    height: f64,
    packed: f64,
    motion: f64,
    mode: f64,
}
fn look(places: &[[f64; 3]], motion: f64, n: [usize; 3], h: f64) -> Look {
    let mut column = vec![0.0f64; n[0] * n[1]];
    for x in places {
        column[(x[1] as usize).min(n[1] - 1) * n[0] + (x[0] as usize).min(n[0] - 1)] += h / 8.0;
    }
    let all: f64 = column.iter().sum();
    let mode = column
        .iter()
        .enumerate()
        .map(|(i, c)| c * (std::f64::consts::PI * ((i % n[0]) as f64 + 0.5) / n[0] as f64).cos())
        .sum::<f64>()
        * 2.0
        / column.len() as f64;
    Look {
        height: places.iter().map(|x| x[2]).sum::<f64>() / places.len() as f64 * h,
        packed: column.iter().map(|c| c * c / 2.0).sum::<f64>() / all,
        motion,
        mode,
    }
}
fn places(w: &Water) -> Vec<[f64; 3]> {
    w.particles().0.iter().map(|s| s.x.map(f64::from)).collect()
}
fn watch(w: &Water) -> Look {
    let m = w.particles().1;
    look(
        &places(w),
        m.iter().map(|m| m.v.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sum::<f64>() / m.len() as f64 / 2.0,
        w.grid.n,
        w.grid.h,
    )
}
/// Seconds of the first sideways mode in a tank `l` long with water `d` deep, for small waves.
fn period(l: f64, d: f64) -> f64 {
    let k = std::f64::consts::PI / l;
    2.0 * std::f64::consts::PI / (9.81 * k * (k * d).tanh()).sqrt()
}
fn mean(l: &[Look], f: impl Fn(&Look) -> f64) -> f64 {
    l.iter().map(f).sum::<f64>() / l.len() as f64
}
/// How much too loosely the water stands, as a share of its height.
fn loose(l: &[Look], ideal: f64) -> f64 {
    mean(l, |l| l.height - l.packed) / ideal
}

/// Slosh hard, then ask over whole periods of the wave: does the water take the room it should, does it stand as high
/// as its motion says, does it calm down?
#[test]
fn sloshing_keeps_volume_and_loses_energy() {
    let (n, h, ideal, g) = ([64, 32, 48], 0.05, 0.3, 9.81);
    let mut w =
        tank(n, h, Settings { lively: 0.8, open: [false; 6], ..Settings::default() }, |c| c[0] < 24 && c[2] < 32);
    let count = w.count;
    let all: Vec<Look> = (0..480)
        .map(|_| {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
            watch(&w)
        })
        .collect();
    assert_eq!(w.count, count, "water vanished or appeared in a closed tank");
    let turn = (period(3.2, 2.0 * ideal) * 24.0).round() as usize;
    let last = &all[480 - 2 * turn..];
    let l = loose(last, ideal);
    // In a wave the mean energy of motion equals that of height, but for terms of the order of its steepness squared:
    // that sets the limit.
    let (height, wave) = (mean(last, |l| l.height) / ideal - 1.0, mean(last, |l| l.motion) / g / ideal);
    let steep = (std::f64::consts::PI / 3.2).powi(2) * 4.0 * 2.0 * ideal * wave * ideal;
    println!(
        "loose {:+.2}%, height {:+.2}%, of that wave by its motion {:+.2}%, rest allowed {:.2}%",
        100.0 * l,
        100.0 * height,
        100.0 * wave,
        100.0 * (0.01 + steep * wave)
    );
    assert!(l.abs() < 0.01, "the water stands {:.2}% too loosely", 100.0 * l);
    assert!(
        (height - wave).abs() < 0.01 + steep * wave,
        "{:.2}% higher than its motion explains",
        100.0 * (height - wave)
    );
    let energy: Vec<f64> =
        all[24..].chunks_exact(turn).map(|c| mean(c, |l| g * (l.height - ideal) + l.motion)).collect();
    println!("energy by period, J/kg: {energy:.3?}");
    assert!(energy.windows(2).all(|e| e[1] < e[0]), "the wave gains energy: {energy:.3?}");
    // The measure has to see a fault: water missing, pressed together, or spread apart, by 1.5% each.
    let now = places(&w);
    let still = |p: &[[f64; 3]]| loose(&[look(p, 0.0, n, h)], ideal);
    let missing: Vec<_> = now.iter().enumerate().filter(|(i, _)| i % 200 >= 3).map(|x| *x.1).collect();
    let scaled = |k: f64| now.iter().map(|x| [x[0], x[1], x[2] * k]).collect::<Vec<_>>();
    let seen = [still(&now), still(&missing), still(&scaled(0.985)), still(&scaled(1.015))];
    println!("loose as it is, 1.5% missing, pressed, spread: {:.4?}", seen);
    assert!(seen[0].abs() < 0.01 && seen[1..].iter().all(|x| x.abs() > 0.01), "the measure is blind: {seen:?}");
}

/// Spreading crowded water lifts it. Unpaid, that work makes a wave grow again after half a minute, in a tank nothing
/// drives. The same swing without paying has to show it, or the measure is blind.
#[test]
fn a_wave_does_not_grow_by_itself() {
    let swing = |pays: f64| {
        let mut w =
            tank([64, 32, 48], 0.05, Settings { lively: 0.8, pays, open: [false; 6], ..Settings::default() }, |c| {
                c[0] < 24 && c[2] < 32
            });
        let turn = (period(3.2, 0.6) * 24.0).round() as usize;
        let e: Vec<f64> = (0..1728)
            .map(|_| {
                w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
                let l = watch(&w);
                9.81 * (l.height - 0.3) + l.motion
            })
            .collect();
        e[24..].chunks_exact(turn).map(|c| c.iter().sum::<f64>() / turn as f64).collect::<Vec<_>>()
    };
    // How far the energy climbs above the lowest it has been, J/kg.
    let climb = |e: &[f64]| e.iter().fold((f64::INFINITY, 0.0f64), |(low, most), e| (low.min(*e), most.max(e - low))).1;
    let (free, paid) = (swing(0.0), swing(1.0));
    println!(
        "energy by period, J/kg, unpaid {free:.3?} climbs {:.3}; paid {paid:.3?} climbs {:.3}",
        climb(&free),
        climb(&paid)
    );
    assert!(climb(&free) > 0.05, "the measure is blind: {free:.3?}");
    assert!(climb(&paid) < 0.02, "the wave gains energy: {paid:.3?}");
}

/// A low wave in the same tank swings as fast as theory says.
#[test]
fn small_wave_has_the_known_period() {
    let (n, h) = ([64, 16, 32], 0.05);
    let mut w = tank(n, h, Settings { open: [false; 6], ..Settings::default() }, |c| {
        c[2] < if c[0] < 21 {
            13
        } else if c[0] < 43 {
            12
        } else {
            11
        }
    });
    let mode: Vec<f64> = (0..240)
        .map(|_| {
            w.advance(1.0 / 24.0, &[], &CLOCK).unwrap();
            watch(&w).mode
        })
        .collect();
    let cross: Vec<f64> = (1..240)
        .filter(|i| mode[i - 1] * mode[*i] < 0.0)
        .map(|i| i as f64 + mode[i - 1] / (mode[i - 1] - mode[i]))
        .collect();
    let (ours, known) = (2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64 / 24.0, period(3.2, 0.6));
    println!(
        "period {ours:.3} s from {} crossings, known {known:.3} s ({:+.1}%)",
        cross.len(),
        100.0 * (ours / known - 1.0)
    );
    assert!((ours / known - 1.0).abs() < 0.03, "{ours} s instead of {known}");
}
