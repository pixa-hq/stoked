use super::*;
use stoked_core::math::Same;
use stoked_core::rng::uniform;

const FRAME: f64 = 1.0 / 24.0;
fn still(_: usize, _: f64) -> Pose {
    Pose { p: DVec3::ZERO, q: stoked_core::DQuat::IDENTITY }
}
fn floor(min: DVec3, size: DVec3, z: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let (a, b) = (min - size, min + size * 2.0);
    (
        vec![DVec3::new(a.x, a.y, z), DVec3::new(b.x, a.y, z), DVec3::new(b.x, b.y, z), DVec3::new(a.x, b.y, z)],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}
/// Grains half a cell apart, a little off their places, wherever `inside` says.
fn fill(cell: f64, lo: DVec3, hi: DVec3, v: DVec3, inside: impl Fn(DVec3) -> bool) -> Vec<Seat> {
    let gap = cell / 2.0;
    let n = ((hi - lo) / gap).to_array().map(|x| x.round() as usize);
    let mut out = vec![];
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let id = ((z * n[1] + y) * n[0] + x) as u64;
                let p = lo
                    + (DVec3::new(x as f64, y as f64, z as f64)
                        + 0.5
                        + DVec3::new(uniform(id, "x") - 0.5, uniform(id, "y") - 0.5, uniform(id, "z") - 0.5) * 0.5)
                        * gap;
                if inside(p) {
                    out.push(Seat { p, v, kind: 0, vary: 1.0, late: 0.0 });
                }
            }
        }
    }
    out
}
fn run(g: &mut Grains, frames: usize) -> Report {
    let mut all = Report::default();
    for _ in 0..frames {
        let r = g.advance(FRAME, still).unwrap();
        all = Report {
            steps: all.steps + r.steps,
            sorts: all.sorts + r.sorts,
            left: all.left + r.left,
            fastest: r.fastest,
            seconds: all.seconds + r.seconds,
            again: all.again + r.again,
        };
    }
    all
}

#[test]
fn mass_and_momentum_are_kept() {
    for name in Matter::NAMES {
        let s = Settings { size: DVec3::splat(1.2), cell: 0.02, gravity: DVec3::ZERO, ..Default::default() };
        let mut g = Grains::new(s, &[Matter::named(name).unwrap()]).unwrap();
        // Two balls meet off center.
        let (a, b) = (DVec3::new(0.45, 0.6, 0.6), DVec3::new(0.75, 0.65, 0.6));
        let mut seats = fill(0.02, DVec3::splat(0.2), DVec3::splat(1.0), DVec3::ZERO, |p| {
            p.distance(a) < 0.12 || p.distance(b) < 0.12
        });
        for s in &mut seats {
            s.v = if s.p.distance(a) < 0.12 { DVec3::new(1.5, 0.0, 0.0) } else { DVec3::new(-1.0, 0.0, 0.2) };
        }
        g.add(&seats, FRAME).unwrap();
        let (m0, p0, e0) = g.totals();
        run(&mut g, 4);
        let (m1, p1, e1) = g.totals();
        assert_eq!(m0, m1, "{name}");
        // Grains that fly alone leave the shared motion, which costs a little.
        assert!((p1 - p0).length() < 0.02 * m0, "{name}: {p0} became {p1} of {m0} kg");
        assert!(e1 < e0, "{name}: energy grew from {e0} to {e1}");
    }
}
#[test]
fn free_fall_is_exact() {
    let mut g = Grains::new(
        Settings { size: DVec3::splat(1.6), cell: 0.02, ..Default::default() },
        &[Matter { drag: 0.0, ..Matter::default() }],
    )
    .unwrap();
    g.add(&fill(0.02, DVec3::splat(1.2), DVec3::splat(1.4), DVec3::ZERO, |_| true), FRAME).unwrap();
    let mean = |g: &Grains| {
        let v = g.grains();
        v.iter().map(|g| g.p[2] as f64).sum::<f64>() / v.len() as f64
    };
    let z = mean(&g);
    run(&mut g, 8);
    let (fell, right) = (z - mean(&g), 0.5 * 9.81 * (8.0 * FRAME).powi_(2));
    assert!((fell / right - 1.0).abs() < 0.01, "fell {fell} instead of {right}");
}
#[test]
fn runs_repeat_exactly() {
    let go = || {
        let (min, size) = (DVec3::ZERO, DVec3::new(1.0, 1.0, 0.8));
        let mut g = Grains::new(Settings { size, cell: 0.02, ..Default::default() }, &[Matter::named("soil").unwrap()])
            .unwrap();
        let (p, t) = floor(min, size, 0.1);
        g.set_still(&[(p, &t)], 0.6);
        let ball: Vec<DVec3> =
            (0..8).map(|c| DVec3::new((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2) as f64) * 0.2 - 0.1).collect();
        let sides = [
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
        g.set_movers(&[(Solid::new(&ball, &sides, 0.02), 0.5)]).unwrap();
        g.add(&fill(0.02, DVec3::new(0.3, 0.3, 0.1), DVec3::new(0.7, 0.7, 0.5), DVec3::ZERO, |_| true), FRAME).unwrap();
        for f in 0..10 {
            g.advance(FRAME, |_, s| Pose {
                p: DVec3::new(0.05 + 0.05 * (f as f64 + s), 0.5, 0.25),
                q: stoked_core::DQuat::from_rotation_z(0.1 * (f as f64 + s)),
            })
            .unwrap();
        }
        g.grains()
            .iter()
            .flat_map(|g| g.p.iter().chain(&g.v).map(|x| x.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let (a, b) = (go(), go());
    assert!(!a.is_empty() && a == b);
    // The box went through: nothing is left where it stands.
    let inside = a
        .chunks(6)
        .filter(|g| {
            let p = [0, 1, 2].map(|k| f32::from_bits(g[k]));
            (p[0] - 0.55).abs() < 0.07 && (p[1] - 0.5).abs() < 0.07 && (p[2] - 0.25).abs() < 0.07
        })
        .count();
    assert_eq!(inside, 0);
}
#[test]
fn what_rests_stays_at_rest() {
    for name in Matter::NAMES {
        let (min, size) = (DVec3::ZERO, DVec3::new(1.2, 1.2, 0.6));
        let mut g =
            Grains::new(Settings { size, cell: 0.02, ..Default::default() }, &[Matter::named(name).unwrap()]).unwrap();
        let (p, t) = floor(min, size, 0.1);
        g.set_still(&[(p, &t)], 0.7);
        // A cone down to nothing at its rim, well below the angle any of them slides at; mud lies flatter.
        let rise = if name == "mud" { 0.1 } else { 0.3 };
        g.add(
            &fill(0.02, DVec3::new(0.1, 0.1, 0.1), DVec3::new(1.1, 1.1, 0.4), DVec3::ZERO, |p| {
                p.z - 0.1 < rise * (0.4 - p.truncate().distance(DVec3::splat(0.6).truncate()))
            }),
            FRAME,
        )
        .unwrap();
        run(&mut g, 12);
        let a = g.grains();
        run(&mut g, 24);
        let b = g.grains();
        assert_eq!(a.len(), b.len());
        let mut moved: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| DVec3::from(a.p.map(f64::from)).distance(DVec3::from(b.p.map(f64::from))))
            .collect();
        moved.sort_by(f64::total_cmp);
        let (mid, most) = (moved[moved.len() / 2], moved[moved.len() * 99 / 100]);
        println!("{name}: in a second half moved {:.3} mm, 99% under {:.2} mm", mid * 1e3, most * 1e3);
        // Mud keeps creeping a little.
        assert!(mid < if name == "mud" { 0.0015 } else { 0.0005 } && most < 0.006, "{name}: {mid} {most}");
    }
}
/// Round columns of dry sand let go at once. Gives how far the front runs and how high the middle ends, in first radii.
fn column(a: f64, cell: f64, angle: f64, flowing: f64) -> (f64, f64) {
    let r0 = 0.1;
    let tall = a * r0;
    let size = DVec3::new(1.0, 1.0, tall + 0.16);
    let mut g = Grains::new(
        Settings { size, cell, sound: (2.0 * 9.81 * tall).sqrt() * 12.0, ..Default::default() },
        &[Matter { angle, flowing, ..Default::default() }],
    )
    .unwrap();
    let (p, t) = floor(DVec3::ZERO, size, 0.05);
    g.set_still(&[(p, &t)], 0.6);
    let mid = DVec3::new(0.5, 0.5, 0.0).truncate();
    g.add(
        &fill(cell, DVec3::new(0.3, 0.3, 0.05), DVec3::new(0.7, 0.7, 0.05 + tall), DVec3::ZERO, |p| {
            p.truncate().distance(mid) < r0
        }),
        FRAME,
    )
    .unwrap();
    run(&mut g, 24);
    let v = g.grains();
    let away = |g: &Grain| DVec3::from(g.p.map(f64::from)).truncate().distance(mid);
    let mut far: Vec<f64> = v.iter().map(away).collect();
    far.sort_by(f64::total_cmp);
    // The front is where the sheet ends, not where the last lone grain rolled.
    let front = far[far.len() * 999 / 1000];
    let mut top: Vec<f64> = v.iter().filter(|g| away(g) < 0.02).map(|g| g.p[2] as f64 - 0.05).collect();
    top.sort_by(f64::total_cmp);
    ((front - r0) / r0, (top[top.len() * 98 / 100] + cell / 4.0) / r0)
}
/// Lube et al. 2004 (J. Fluid Mech. 508): runs 1.24 a up to a = 1.7 and 1.6 a^1/2 beyond; ends a high up to a = 1 and
/// 0.88 a^1/6 from 1.7 to 10, near 1 between.
fn lube(a: f64) -> (f64, f64) {
    (if a < 1.7 { 1.24 * a } else { 1.6 * a.sqrt() }, if a < 1.7 { a.min(1.0) } else { 0.88 * a.powf_(1.0 / 6.0) })
}
#[test]
#[ignore]
fn column_study() {
    for (cell, angle, flowing) in [(0.005, 30.0, 30.0), (0.005, 30.0, 33.0), (0.005, 25.0, 25.0), (0.005, 25.0, 30.0)] {
        for a in [0.6, 1.0, 3.0] {
            let ((run, high), (want, want_high)) = (column(a, cell, angle, flowing), lube(a));
            println!(
                "cell {cell} angles {angle} {flowing}, a {a}: runs {run:.2} (measured {want:.2}), ends {high:.2} high (measured {want_high:.2})"
            );
        }
    }
}
/// Sand of 30 degrees, as in the paper. We come out shorter, and lower in the middle, by up to a third.
#[test]
fn columns_collapse_as_measured() {
    for a in [0.6, 1.0, 3.0] {
        let ((run, high), (want, want_high)) = (column(a, 0.005, 30.0, 30.0), lube(a));
        println!("a {a}: runs {run:.2} (measured {want:.2}), ends {high:.2} high (measured {want_high:.2})");
        assert!(
            (run / want - 1.0).abs() < 0.32 && (high / want_high - 1.0).abs() < 0.32,
            "a {a}: {run} for {want}, {high} for {want_high}"
        );
    }
}
/// Sand poured on a spot piles up at its angle of repose, and a steeper material piles steeper.
#[test]
fn poured_piles_have_the_right_slope() {
    let mut last = 0.0;
    for angle in [25.0, 33.0, 40.0] {
        let (size, cell) = (DVec3::new(1.2, 1.2, 0.7), 0.0125);
        let mut g = Grains::new(
            Settings { size, cell, ..Default::default() },
            &[Matter { angle, flowing: angle, ..Default::default() }],
        )
        .unwrap();
        let (p, t) = floor(DVec3::ZERO, size, 0.05);
        g.set_still(&[(p, &t)], 1.0);
        let mid = DVec3::splat(0.6).truncate();
        for f in 0..120 {
            let (v, high) = (0.6, 0.27);
            if f < 96 {
                let mut s = fill(
                    cell,
                    DVec3::new(0.5, 0.5, high),
                    DVec3::new(0.7, 0.7, high + v * FRAME),
                    DVec3::new(0.0, 0.0, -v),
                    |p| p.truncate().distance(mid) < 0.07,
                );
                for s in &mut s {
                    s.late = ((s.p.z - high) / (v * FRAME)) as f32;
                    s.p.z = high;
                }
                g.add(&s, FRAME).unwrap();
            }
            g.advance(FRAME, still).unwrap();
        }
        // Height of the surface by ring, and the slope of the middle of the flank.
        let mut top = [0f64; 24];
        for g in g.grains() {
            let p = DVec3::from(g.p.map(f64::from));
            let k = (p.truncate().distance(mid) / 0.025) as usize;
            if k < 24 {
                top[k] = top[k].max(p.z - 0.05);
            }
        }
        let (lo, hi) = (0.25 * top[0], 0.75 * top[0]);
        let flank: Vec<(f64, f64)> =
            top.iter().enumerate().filter(|(_, h)| **h > lo && **h < hi).map(|(k, h)| (k as f64 * 0.025, *h)).collect();
        let n = flank.len() as f64;
        let (mx, my) = (flank.iter().map(|p| p.0).sum::<f64>() / n, flank.iter().map(|p| p.1).sum::<f64>() / n);
        let slope = -(flank.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
            / flank.iter().map(|p| (p.0 - mx).powi_(2)).sum::<f64>())
        .atan_()
        .to_degrees();
        println!("{angle} degrees: pile {:.3} high, flank {slope:.1} degrees, {} grains", top[0], g.len());
        assert!((slope - angle).abs() < 6.0 && slope > last, "{angle}: {slope}");
        last = slope;
    }
}
#[test]
fn programs_push_and_choose() {
    let mut g = Grains::new(
        Settings { size: DVec3::splat(1.0), cell: 0.02, gravity: DVec3::ZERO, ..Default::default() },
        &[Matter::default()],
    )
    .unwrap();
    g.hooks = Some(Hooks::compile(&g, "bool emit(thread Grain &g, Point at, constant Params &P) { g.v.y = 0.5; return at.p.x < 0.5; }\nvoid push(thread Grain &g, Point at, constant Params &P) { g.v.x += P.wind * at.dt; }", &["wind"]).unwrap());
    g.hooks.as_mut().unwrap().values[0] = 2.0;
    g.add(&fill(0.02, DVec3::splat(0.4), DVec3::splat(0.6), DVec3::ZERO, |_| true), FRAME).unwrap();
    run(&mut g, 6);
    let v = g.grains();
    assert_eq!(v.len(), 4000);
    let mean = v.iter().fold(DVec3::ZERO, |a, g| a + DVec3::from(g.v.map(f64::from))) / v.len() as f64;
    assert!((mean - DVec3::new(0.5, 0.5, 0.0)).length() < 0.02, "{mean}");
    assert!(
        matches!(Hooks::compile(&g, "void push(thread Grain &g, Point at, constant Params &P) { g.w = 1; }", &[]), Err(e) if e.code == "BAD_PROGRAM")
    );
}
/// Speed: `cargo test --release -p stoked-sim -- --ignored grains_speed --nocapture`, alone on the GPU.
#[test]
#[ignore]
fn grains_speed() {
    let max_n: usize = std::env::var("STOKED_BENCH_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    for (cell, side) in [(0.02f64, 1.0f64), (0.01, 1.0), (0.01, 1.6)] {
        if ((side / cell).round() as usize).pow(3) * 8 > max_n {
            continue;
        }
        let size = DVec3::new(2.4 * side, 2.4 * side, 1.2);
        let mut g = Grains::new(Settings { size, cell, ..Default::default() }, &[Matter::default()]).unwrap();
        let (p, t) = floor(DVec3::ZERO, size, 0.1);
        g.set_still(&[(p, &t)], 0.6);
        let mid = size.x / 2.0;
        g.add(
            &fill(
                cell,
                DVec3::new(mid - side / 2.0, mid - side / 2.0, 0.1),
                DVec3::new(mid + side / 2.0, mid + side / 2.0, 0.9),
                DVec3::ZERO,
                |_| true,
            ),
            FRAME,
        )
        .unwrap();
        run(&mut g, 4);
        g.profile = None;
        let r = run(&mut g, 8);
        println!(
            "{} grains: {:.3} ms a step, {} steps a frame, {:.2} s a frame, {:.0} million grain steps a second, sorted {} of {} steps",
            g.len(),
            r.seconds * 1e3 / r.steps as f64,
            r.steps / 8,
            r.seconds / 8.0,
            g.len() as f64 * r.steps as f64 / r.seconds / 1e6,
            r.sorts,
            r.steps
        );
        g.profile = Some(Default::default());
        run(&mut g, 1);
        for (k, (s, n)) in g.profile.take().unwrap() {
            println!("    {k:<10}{:8.3} ms x {n}", s * 1e3 / n as f64);
        }
    }
}
/// A wide layer on a slope: below its angle it stays, above it slides as fast as friction allows.
fn layer(angle: f64, tilt: f64, cell: f64, sound: f64, safety: f64, wide: f64, say: bool) -> f64 {
    let t = f64::to_radians(tilt);
    let size = DVec3::new(3.6, wide + 0.6, 0.4);
    let mut g = Grains::new(
        Settings {
            size,
            cell,
            sound,
            safety,
            gravity: DVec3::new(9.81 * t.sin_(), 0.0, -9.81 * t.cos_()),
            ..Default::default()
        },
        &[Matter { angle, flowing: angle, ..Default::default() }],
    )
    .unwrap();
    let (p, tr) = floor(DVec3::ZERO, size, 0.05);
    g.set_still(&[(p, &tr)], 1.2);
    let mid = size.y / 2.0;
    g.add(&fill(cell, DVec3::new(0.2, 0.3, 0.05), DVec3::new(2.8, 0.3 + wide, 0.25), DVec3::ZERO, |_| true), FRAME)
        .unwrap();
    let mut last = 0.0;
    for f in 0..9 {
        g.advance(FRAME, still).unwrap();
        if f % 4 == 0 {
            let v: Vec<Grain> = g
                .grains()
                .into_iter()
                .filter(|g| (g.p[0] - 1.4).abs() < 0.2 && (g.p[1] as f64 - mid).abs() < 0.1)
                .collect();
            let bin = |k: usize| {
                let x: Vec<f64> =
                    v.iter().filter(|g| ((g.p[2] - 0.05) / 0.05) as usize == k).map(|g| g.v[0] as f64).collect();
                x.iter().sum::<f64>() / x.len().max(1) as f64
            };
            last = bin(3);
            if say {
                let (st, sp) = (Grains::view::<State>(&g.b["state"]), Grains::view::<Spot>(&g.b["spot"]));
                let tr = Grains::view::<Trait>(&g.b["trait"]);
                let bulk = sound.powi_(2) * 1600.0 / 1.8;
                let (mut e, mut n, mut gap, mut dense, mut noise) = ([0f64; 6], 0.0, 0.0, 0.0, 0.0);
                for i in 0..g.len() {
                    let x = sp[i].x.map(|x| x as f64 * cell);
                    if (x[0] - 1.4).abs() < 0.2 && (x[1] - mid).abs() < 0.1 && x[2] < 0.13 && x[2] > 0.11 {
                        for k in 0..6 {
                            e[k] += st[i].e[k] as f64;
                        }
                        let v = (st[i].e[0] + st[i].e[1] + st[i].e[2]) as f64 * bulk;
                        noise += v * v;
                        n += 1.0;
                        gap += st[i].gap as f64;
                        dense += tr[i].dense as f64;
                    }
                }
                let e = e.map(|x| x / n);
                let vol = e[0] + e[1] + e[2];
                let mean = bulk * vol;
                let sig = [0, 1, 2].map(|k| bulk * vol + 1.2 * bulk * (e[k] - vol / 3.0));
                println!(
                    "  frame {f}: speeds {:.4} {:.4} {:.4} {:.4}; stress xx {:.0} yy {:.0} zz {:.0} zx {:.0} (should be zz {:.0}, zx {:.0}); pressure noise {:.0}, gap {:.4}, dense {:.4}",
                    bin(0),
                    bin(1),
                    bin(2),
                    bin(3),
                    sig[0],
                    sig[1],
                    sig[2],
                    1.2 * bulk * e[5],
                    -1600.0 * 9.81 * t.cos_() * 0.13,
                    1600.0 * 9.81 * t.sin_() * 0.13,
                    (noise / n - mean * mean).max(0.0).sqrt(),
                    gap / n,
                    dense / n
                );
            }
        }
    }
    last
}
#[test]
fn layers_slide_only_above_their_angle() {
    // A wide layer gives way a little later than a pile does: at the slope of the cone, 37.6 degrees for sand of 33.
    let s = 33f64.to_radians().sin_();
    let rub = 2.0 * 3f64.sqrt() * s / (3.0 - s);
    assert!(layer(33.0, 30.0, 0.02, 30.0, 0.4, 1.6, false).abs() < 0.02);
    for tilt in [45f64, 50.0] {
        let t = tilt.to_radians();
        let want = 9.81 * (t.sin_() - rub * t.cos_()) * 0.375;
        let v = layer(33.0, tilt, 0.02, 30.0, 0.4, 1.6, false);
        println!("at {tilt} slides at {v:.3}, a block would at {want:.3}");
        assert!(v > 0.7 * want && v < 1.6 * want, "{v} {want}");
    }
}
#[test]
#[ignore]
fn layer_study() {
    for (what, tilt, cell, sound, safety, wide) in [
        ("flat", 0.0, 0.02, 30.0, 0.4, 0.6),
        ("base", 24.0, 0.02, 30.0, 0.4, 0.6),
        ("small steps", 24.0, 0.02, 30.0, 0.1, 0.6),
        ("stiff", 24.0, 0.02, 90.0, 0.4, 0.6),
        ("fine", 24.0, 0.01, 30.0, 0.4, 0.6),
        ("wide", 24.0, 0.02, 30.0, 0.4, 1.6),
    ] {
        println!("{what}");
        layer(33.0, tilt, cell, sound, safety, wide, true);
    }
}
#[test]
fn loose_soil_spreads_in_the_air_and_firm_soil_does_not() {
    // A block thrown so that it is torn apart from top to bottom on its way; how wide it gets, and how far it strays to
    // one side.
    let throw = |spread: f64, tear: f64| {
        let m = Matter { spread, bond: 2000.0, ..Matter::named("soil").unwrap() };
        let mut g =
            Grains::new(Settings { size: DVec3::new(1.6, 1.6, 6.4), cell: 0.02, ..Default::default() }, &[m]).unwrap();
        let mut seats = fill(0.02, DVec3::new(0.7, 0.7, 4.7), DVec3::new(0.9, 0.9, 4.9), DVec3::ZERO, |_| true);
        for s in &mut seats {
            s.v = DVec3::new(0.0, 0.0, -2.0 + (s.p.z - 4.8) * tear);
        }
        g.add(&seats, FRAME).unwrap();
        run(&mut g, 10);
        let v = g.grains();
        let mean = v.iter().map(|g| g.p[0] as f64).sum::<f64>() / v.len() as f64;
        ((v.iter().map(|g| (g.p[0] as f64 - mean).powi_(2)).sum::<f64>() / v.len() as f64).sqrt(), mean - 0.8)
    };
    let (none, some, whole) = (throw(0.0, 25.0), throw(0.8, 25.0), throw(0.8, 0.0));
    assert!(some.0 > none.0 * 1.1, "{none:?} {some:?}");
    assert!(some.1.abs() < 0.005, "the cloud drifts to one side: {some:?}");
    assert!((whole.0 / 0.0577 - 1.0).abs() < 0.03, "a whole block came apart: {whole:?}");
}
#[test]
fn lone_grains_fall_as_fast_as_measured() {
    // Quartz grains in still air at 20 degrees: fall speeds of balls, m/s, from the standard drag curve (Clift, Grace
    // and Weber).
    for (wide, right) in [(0.0001, 0.58), (0.0002, 1.45), (0.0005, 4.0), (0.001, 7.2)] {
        let m = Matter { density: 2650.0 * 0.6, grain: wide, fine: 0.0, spread: 0.0, ..Matter::default() };
        let mut g =
            Grains::new(Settings { size: DVec3::new(1.6, 1.6, 6.4), cell: 0.04, ..Default::default() }, &[m]).unwrap();
        // Far apart, and already near their final speed.
        let seats: Vec<Seat> = (0..9)
            .map(|i| Seat {
                p: DVec3::new(0.4 + 0.4 * (i % 3) as f64, 0.4 + 0.4 * (i / 3) as f64, 6.0),
                v: DVec3::Z * -0.95 * right,
                kind: 0,
                vary: 1.0,
                late: 0.0,
            })
            .collect();
        g.add(&seats, FRAME).unwrap();
        run(&mut g, 16);
        for g in g.grains() {
            assert!(
                (-g.v[2] as f64 / right - 1.0).abs() < 0.12,
                "{wide} m falls at {} instead of {right} m/s",
                -g.v[2]
            );
        }
    }
}
#[test]
fn air_sorts_grains_by_size() {
    let m = Matter { grain: 0.003, fine: 0.0001, spread: 0.0, ..Matter::default() };
    let mut g =
        Grains::new(Settings { size: DVec3::new(3.2, 3.2, 6.4), cell: 0.04, ..Default::default() }, &[m]).unwrap();
    let seats: Vec<Seat> = (0..196)
        .map(|i| Seat {
            p: DVec3::new(0.3 + 0.2 * (i % 14) as f64, 0.3 + 0.2 * (i / 14) as f64, 6.0),
            v: DVec3::ZERO,
            kind: 0,
            vary: 1.0,
            late: 0.0,
        })
        .collect();
    g.add(&seats, FRAME).unwrap();
    run(&mut g, 20);
    let mut fell: Vec<f64> = g.grains().iter().map(|g| 6.0 - g.p[2] as f64).collect();
    fell.sort_by(f64::total_cmp);
    assert!(fell[195] > 2.8 && fell[5] < 0.8 && fell[98] > fell[5] * 2.0, "{} {} {}", fell[5], fell[98], fell[195]);
}
#[test]
fn torn_material_keeps_the_friction_of_its_flowing_angle() {
    // A heap a little steeper than it can hold: with less friction once torn it runs much farther.
    let reach = |flowing: f64| {
        let m = Matter {
            angle: 38.0,
            flowing,
            bond: 300.0,
            brittle: 0.02,
            uneven: 0.0,
            spread: 0.0,
            drag: 0.0,
            ..Matter::named("soil").unwrap()
        };
        let (min, size) = (DVec3::ZERO, DVec3::new(2.4, 0.4, 1.0));
        let mut g = Grains::new(Settings { size, cell: 0.02, ..Default::default() }, &[m]).unwrap();
        let (p, t) = floor(min, size, 0.1);
        g.set_still(&[(p, &t)], 0.8);
        g.add(&fill(0.02, DVec3::new(0.9, 0.1, 0.1), DVec3::new(1.5, 0.3, 0.7), DVec3::ZERO, |_| true), FRAME).unwrap();
        run(&mut g, 24);
        let mut x: Vec<f32> = g.grains().iter().map(|g| (g.p[0] - 1.2).abs()).collect();
        x.sort_by(f32::total_cmp);
        x[x.len() * 95 / 100]
    };
    let (firm, weak) = (reach(38.0), reach(20.0));
    assert!(weak > firm * 1.15, "{firm} {weak}");
}
/// A layer on a steel plate slides as fast as the plate's friction allows, however thin the plate is.
fn on_plate(cells: f64, tilt: f64, grip: f64) -> (f64, f64, f64) {
    let cell = 0.02;
    let size = DVec3::new(3.0, 0.4, 0.6);
    let t = tilt.to_radians();
    let mut g = Grains::new(
        Settings {
            size,
            cell,
            gravity: DVec3::new(t.sin_(), 0.0, -t.cos_()) * 9.81,
            sound: 30.0,
            ..Default::default()
        },
        &[Matter::named("dry_sand").unwrap()],
    )
    .unwrap();
    let (lo, hi) = (DVec3::new(-1.0, -1.0, 0.25 - cells * cell), DVec3::new(4.0, 1.4, 0.25));
    let p: Vec<DVec3> =
        (0..8).map(|i| DVec3::new([lo.x, hi.x][i & 1], [lo.y, hi.y][i >> 1 & 1], [lo.z, hi.z][i >> 2])).collect();
    let tr = [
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
    g.set_still(&[(p, &tr)], grip);
    g.add(&fill(cell, DVec3::new(0.1, 0.02, 0.25), DVec3::new(1.1, 0.38, 0.4), DVec3::ZERO, |_| true), FRAME).unwrap();
    let before = g.totals().0;
    run(&mut g, 12);
    let (m, p, _) = g.totals();
    assert!(g.grains().iter().all(|g| g.p[2] > 0.25 - 0.5 * cell as f32), "some sank in");
    (p.x / m, 9.81 * (t.sin_() - grip * t.cos_()) * 12.0 * FRAME, m / before)
}
#[test]
fn layers_slide_on_thin_plates_as_on_thick_ones() {
    for grip in [0.1, 0.3] {
        let thick = on_plate(8.0, 28.0, grip);
        for cells in [2.2, 3.0] {
            let (v, want, left) = on_plate(cells, 28.0, grip);
            println!("plate {cells} cells, grip {grip}: slides at {v:.3}, a block would at {want:.3}");
            // Some runs off the open sides, the same on both.
            assert!(
                (v / want - 1.0).abs() < 0.12 && (left - thick.2).abs() < 0.02,
                "{v} {want}, left {left} {}",
                thick.2
            );
        }
    }
}
/// What slides rubs less than what rests: the same slope holds a layer that lies and lets go of one that moves.
#[test]
fn a_load_holds_and_then_goes() {
    let speed = |push: f64| {
        let t = 28f64.to_radians();
        let size = DVec3::new(3.0, 0.4, 0.6);
        let mut g = Grains::new(
            Settings {
                size,
                cell: 0.02,
                gravity: DVec3::new(t.sin_(), 0.0, -t.cos_()) * 9.81,
                sound: 30.0,
                slip: Some(0.2),
                ..Default::default()
            },
            &[Matter { angle: 45.0, flowing: 45.0, ..Default::default() }],
        )
        .unwrap();
        let (p, tr) = floor(DVec3::ZERO, size, 0.25);
        g.set_still(&[(p, &tr)], 0.7);
        g.add(
            &fill(0.02, DVec3::new(0.1, 0.02, 0.25), DVec3::new(1.1, 0.38, 0.4), DVec3::new(push, 0.0, 0.0), |_| true),
            FRAME,
        )
        .unwrap();
        run(&mut g, 10);
        // Its middle: the free ends slump by themselves.
        let far = push * 10.0 * FRAME + if push > 0.0 { 0.5 * 2.9 * (10.0 * FRAME).powi_(2) } else { 0.0 };
        let v: Vec<f64> = g
            .grains()
            .iter()
            .filter(|g| (g.p[0] as f64 - 0.6 - far).abs() < 0.12 && (g.p[1] - 0.2).abs() < 0.08)
            .map(|g| g.v[0] as f64)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let want = 0.6 + 9.81 * (28f64.to_radians().sin_() - 0.2 * 28f64.to_radians().cos_()) * 10.0 * FRAME;
    let (rest, moving) = (speed(0.0), speed(0.6));
    println!("lying {rest:.3}, pushed {moving:.3}, a block would go at {want:.3}");
    assert!(rest < 0.1 && (moving / want - 1.0).abs() < 0.15, "{rest} {moving} {want}");
}

// ---- Snow that has lain long.
fn boxed(half: DVec3) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    (
        (0..8)
            .map(|c| {
                DVec3::new((c & 1) as f64 * 2.0 - 1.0, (c >> 1 & 1) as f64 * 2.0 - 1.0, (c >> 2) as f64 * 2.0 - 1.0)
                    * half
            })
            .collect(),
        vec![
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
        ],
    )
}
/// A bed of `m`, `deep` meters thick, on a floor and between walls at rest: only what `inside` says is there.
/// Powder with the packing law switched on, as docs/foundation.md gives it.
fn packing() -> Matter {
    Matter { packs: 2.4, cap: 1000.0, harden: 6.0, ..Matter::named("powder_snow").unwrap() }
}
fn bed(m: Matter, cell: f64, size: DVec3, deep: f64, inside: impl Fn(DVec3) -> bool) -> Grains {
    bed_at(m.least_sound(40e3).max(24.0), m, cell, size, deep, inside)
}
fn bed_at(sound: f64, m: Matter, cell: f64, size: DVec3, deep: f64, inside: impl Fn(DVec3) -> bool) -> Grains {
    let mut g = Grains::new(Settings { size, cell, sound, ..Default::default() }, &[m]).unwrap();
    let low = 4.0 * cell;
    let (p, t) = floor(DVec3::ZERO, size, low);
    g.set_still(&[(p, &t)], 0.6);
    let seats =
        fill(cell, DVec3::new(low, low, low), DVec3::new(size.x - low, size.y - low, low + deep), DVec3::ZERO, inside);
    let mut all: Vec<Whole> = seats.iter().map(|s| g.whole(s.p, 0, 1.0, low + deep - s.p.z)).collect();
    // The outermost grains stand for the rest of the field.
    for (w, s) in all.iter_mut().zip(&seats) {
        if s.p.truncate().min_element() < 2.0 * low || s.p.x > size.x - 2.0 * low || s.p.y > size.y - 2.0 * low {
            w.traits.kind |= HELD;
        }
    }
    g.put(&all).unwrap();
    g
}
#[test]
fn a_hole_in_snow_keeps_its_wall_and_one_in_sand_does_not() {
    let sag = |m: Matter| {
        let size = DVec3::new(0.7, 0.3, 0.5);
        let mut g = bed(m, 0.01, size, 0.3, |p| p.x < 0.4);
        let edge = |g: &Grains| {
            let v = g.grains();
            let mut z: Vec<f32> = v
                .iter()
                .filter(|g| g.p[0] > 0.36 && g.p[0] < 0.4 && (g.p[1] - 0.15).abs() < 0.03)
                .map(|g| g.p[2])
                .collect();
            z.sort_by(f32::total_cmp);
            z[z.len() * 98 / 100] as f64
        };
        let a = edge(&g);
        run(&mut g, 24);
        a - edge(&g)
    };
    let (snow, sand) = (sag(Matter::named("powder_snow").unwrap()), sag(Matter::named("dry_sand").unwrap()));
    println!("a wall 30 cm high sank by {:.1} mm in snow, {:.1} mm in sand", snow * 1e3, sand * 1e3);
    assert!(snow < 0.006 && sand > 0.05, "{snow} {sand}");
}
#[test]
fn what_has_lain_long_does_not_stir() {
    for name in ["powder_snow", "packed_snow", "dry_sand"] {
        let mut g = bed(Matter::named(name).unwrap(), 0.01, DVec3::new(0.4, 0.4, 0.5), 0.35, |_| true);
        let a = g.grains();
        run(&mut g, 12);
        let b = g.grains();
        // Not the lowest: a few grains by the floor find a better place.
        let mut far: Vec<f64> = a
            .iter()
            .zip(&b)
            .filter(|(a, _)| a.p[2] > 0.1)
            .map(|(a, b)| DVec3::from(a.p.map(f64::from)).distance(DVec3::from(b.p.map(f64::from))))
            .collect();
        far.sort_by(f64::total_cmp);
        let most = far[far.len() * 999 / 1000];
        println!("{name}: moved {:.3} mm", most * 1e3);
        assert!(a.len() == b.len() && most < 0.0005, "{name}: {most}");
    }
}
/// A sole pressed 24 cm into 35 cm of powder. Powder as it comes, and with the packing law. The springs are named here,
/// so that a change of `least_sound` cannot move them unseen.
#[test]
fn powder_packs_under_a_boot_and_stays_where_it_is_beside_it() {
    for (sound, m) in [(24.0, Matter::named("powder_snow").unwrap()), (48.0, packing())] {
        // Wide enough that a crumb broken off by the edge of the sole lands in the box again.
        let size = DVec3::new(0.9, 0.9, 0.8);
        let cell = 0.01;
        let low = 4.0 * cell;
        let mut g = bed_at(sound, m, cell, size, 0.35, |_| true);
        let (p, t) = boxed(DVec3::new(0.05, 0.12, 0.05));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.3)]).unwrap();
        let (m0, ..) = g.totals();
        let top = low + 0.35;
        let at = |z: f64| Pose { p: DVec3::new(0.45, 0.45, z + 0.05), q: stoked_core::DQuat::IDENTITY };
        for f in 0..12 {
            g.advance(FRAME, |_, s| at(top + 0.02 - 0.26 * (f as f64 + s) / 12.0)).unwrap();
        }
        let sole = top - 0.24;
        let v = g.grains();
        let (m1, ..) = g.totals();
        let packed = v
            .iter()
            .filter(|g| (g.p[0] - 0.45).abs() < 0.04 && (g.p[1] - 0.45).abs() < 0.1 && (g.p[2] as f64) < sole)
            .count() as f64
            * (cell / 2.0).powi_(3)
            * 180.0
            / (0.08 * 0.2 * (sole - low));
        let beside = v
            .iter()
            .filter(|g| (g.p[0] - 0.45).abs() > 0.13 && (g.p[0] - 0.45).abs() < 0.2)
            .map(|g| g.p[2] as f64)
            .fold(0.0, f64::max)
            - top;
        println!("{packed:.0} kg/m3 under the sole, from 180; 8 cm beside it the top rose {:.1} mm", beside * 1e3);
        assert_eq!(m0, m1);
        assert!((260.0..620.0).contains(&packed), "{packed}");
        assert!(beside < 0.02, "{beside}");
    }
}
/// What presses on a thing is a force over an area for a time, however stiff the snow is reckoned and however short the
/// steps are: a floor that lies still under 26 cm of snow bears its weight times that time. It covers the whole box: a
/// smaller plate takes some of the load of the snow beside it, which settles while the plate does not.
#[test]
fn what_is_pressed_on_a_thing_is_pressure_times_time() {
    for sound in [24.0, 48.0, 96.0] {
        let size = DVec3::new(0.6, 0.6, 0.7);
        let cell = 0.01;
        let low = 4.0 * cell;
        let middle = DVec3::new(0.3, 0.3, low + 0.02);
        let mut g = bed_at(sound, packing(), cell, size, 0.30, |p| {
            !((p - middle).abs().cmplt(DVec3::new(0.40, 0.40, 0.02)).all())
        });
        let (p, t) = boxed(DVec3::new(0.40, 0.40, 0.02));
        let s = Solid::new(&p, &t, cell);
        let (n, origin, h) = (s.n, s.origin, s.h);
        g.set_movers(&[(s, 0.05)]).unwrap();
        // It swings at first; the 10 frames after the 24th count.
        let mut before = vec![];
        for f in 0..34 {
            if f == 24 {
                before = g.pressed(0);
            }
            g.advance(FRAME, |_, _| Pose { p: middle, q: stoked_core::DQuat::IDENTITY }).unwrap();
        }
        let all: Vec<f32> = g.pressed(0).iter().zip(&before).map(|(a, b)| a - b).collect();
        let (mut sum, mut spots) = (0.0, 0);
        for y in 0..n[1] {
            for x in 0..n[0] {
                let q = origin + DVec3::new(x as f64, y as f64, 0.0) * h;
                if q.x.abs() < 0.055 && q.y.abs() < 0.055 {
                    spots += 1;
                    sum += (n[2] / 2..n[2]).map(|z| all[(z * n[1] + y) * n[0] + x] as f64).sum::<f64>();
                }
            }
        }
        let (got, want) = (sum / spots as f64, 200.0 * 9.81 * 0.26 * 10.0 * FRAME);
        println!("at {sound} m/s: {got:.0} Pa s on the plate, {want:.0} wanted");
        assert!((got / want - 1.0).abs() < 0.15, "at {sound}: {got} against {want}");
    }
}
/// The same plate, looked at frame by frame, and the whole push on it against the weight over it; then what sticks
/// under a collar over several starts.
#[test]
#[ignore = "a study"]
fn what_presses_and_what_sticks() {
    let part = std::env::var("ONLY").unwrap_or_default();
    if part != "2" {
        for sound in [24.0, 48.0, 96.0] {
            let size = DVec3::new(0.6, 0.6, 0.7);
            let cell = 0.01;
            let low = 4.0 * cell;
            let middle = DVec3::new(0.3, 0.3, low + 0.02);
            let mut g = bed_at(sound, packing(), cell, size, 0.30, |p| {
                !((p - middle).abs().cmplt(DVec3::new(0.10, 0.10, 0.02)).all())
            });
            let (p, t) = boxed(DVec3::new(0.10, 0.10, 0.02));
            let s = Solid::new(&p, &t, cell);
            let (n, origin, h) = (s.n, s.origin, s.h);
            g.set_movers(&[(s, 0.05)]).unwrap();
            let mut was = vec![0.0; n.iter().product::<usize>()];
            let mut line = String::new();
            let mut steps = 0;
            for f in 0..15 {
                steps += g.advance(FRAME, |_, _| Pose { p: middle, q: stoked_core::DQuat::IDENTITY }).unwrap().steps;
                let all: Vec<f64> = g.pressed(0).iter().map(|x| *x as f64).collect();
                let (mut mid, mut spots, mut total, mut layers) = (0.0, 0, 0.0, vec![0.0; n[2]]);
                for z in 0..n[2] {
                    for y in 0..n[1] {
                        for x in 0..n[0] {
                            let i = (z * n[1] + y) * n[0] + x;
                            let q = origin + DVec3::new(x as f64, y as f64, z as f64) * h;
                            let d = (all[i] - was[i]) / FRAME;
                            if q.z > 0.0 {
                                total += d * h * h;
                                if q.x.abs() < 0.055 && q.y.abs() < 0.055 {
                                    mid += d;
                                    layers[z] += d;
                                    if z == 0 || z == n[2] / 2 + 1 {
                                        spots += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let spots = spots.max(1) as f64;
                was = all;
                if f % 3 == 2 || f == 0 {
                    line += &format!(" {f}: {:.0} Pa, all {:.1} N;", mid / spots, total);
                }
                if f == 14 {
                    line += &format!(" by layer {:?}", layers.iter().map(|l| (l / spots).round()).collect::<Vec<_>>());
                }
            }
            println!("PRESS {sound} m/s, {} steps a frame, weight 510 Pa, {:.1} N:{line}", steps / 15, 510.0 * 0.04);
        }
    }
    if part != "1" {
        for sound in [48.0, 96.0] {
            for cling in [0.0, 2000.0] {
                let all: Vec<(usize, usize)> = (0..5)
                    .map(|k| {
                        let size = DVec3::new(0.6, 0.6, 1.1);
                        let cell = 0.01;
                        let mut g = bed_at(
                            sound,
                            Matter { cling, ..Matter::named("powder_snow").unwrap() },
                            cell,
                            size,
                            0.3,
                            |_| true,
                        );
                        let (mut p, mut t) = boxed(DVec3::new(0.04, 0.04, 0.15));
                        let (q, u) = boxed(DVec3::new(0.09, 0.09, 0.03));
                        let n = p.len() as u32;
                        p.extend(q.iter().map(|q| *q + DVec3::Z * 0.06));
                        t.extend(u.iter().map(|t| t.map(|i| i + n)));
                        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
                        let (dx, dy) = (0.0013 * k as f64, 0.0021 * (k * 3 % 5) as f64);
                        let way = move |f: f64| Pose {
                            p: DVec3::new(
                                0.3 + dx + if f > 34.0 { 0.1 * ((f - 34.0) * 2.5).sin_() } else { 0.0 },
                                0.3 + dy,
                                0.52 - 0.26 * (f / 8.0).min(1.0) + 0.48 * ((f - 11.0) / 12.0).clamp(0.0, 1.0),
                            ),
                            q: stoked_core::DQuat::IDENTITY,
                        };
                        let mut on = vec![];
                        for f in 0..46 {
                            g.advance(FRAME, |_, s| way(f as f64 + s)).unwrap();
                            if f == 33 || f == 45 {
                                let c = way(f as f64 + 1.0).p;
                                on.push(
                                    g.grains()
                                        .iter()
                                        .filter(|g| {
                                            let d = DVec3::from(g.p.map(f64::from)) - c;
                                            d.x.abs() < 0.11 && d.y.abs() < 0.11 && d.z > -0.17 && d.z < 0.03
                                        })
                                        .count(),
                                );
                            }
                        }
                        (on[0], on[1])
                    })
                    .collect();
                println!("STICK {sound} m/s, cling {cling}: carried, left {all:?}");
            }
        }
    }
}
/// A thing pressed into snow and pulled out brings some along, under its ledge more than on its flat sides, and loses
/// it when it is jerked.
#[test]
fn snow_sticks_where_it_was_pressed_and_is_let_go() {
    // What comes along scatters widely from start to start, so four starts are added up.
    let once = |m: Matter, sound: f64, hold: f64, start: usize| {
        let size = DVec3::new(0.6, 0.6, 1.1);
        let cell = 0.01;
        let mut g = bed_at(sound, m, cell, size, 0.3, |_| true);
        let (dx, dy) = (0.0013 * start as f64, 0.0021 * (start * 3 % 5) as f64);
        // A post with a wide collar, like a cuff over a boot.
        let (mut p, mut t) = boxed(DVec3::new(0.04, 0.04, 0.15));
        let (q, u) = boxed(DVec3::new(0.09, 0.09, 0.03));
        let n = p.len() as u32;
        p.extend(q.iter().map(|q| *q + DVec3::Z * 0.06));
        t.extend(u.iter().map(|t| t.map(|i| i + n)));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
        g.set_holds(&[hold]);
        // Down, a rest, up, a rest in which what is loose falls off, then to and fro.
        let way = move |f: f64| Pose {
            p: DVec3::new(
                0.3 + dx + if f > 34.0 { 0.1 * ((f - 34.0) * 2.5).sin_() } else { 0.0 },
                0.3 + dy,
                0.52 - 0.26 * (f / 8.0).min(1.0) + 0.48 * ((f - 11.0) / 12.0).clamp(0.0, 1.0),
            ),
            q: stoked_core::DQuat::IDENTITY,
        };
        let mut on = vec![];
        for f in 0..46 {
            g.advance(FRAME, |_, s| way(f as f64 + s)).unwrap();
            if f == 33 || f == 45 {
                let c = way(f as f64 + 1.0).p;
                on.push(
                    g.grains()
                        .iter()
                        .filter(|g| {
                            let d = DVec3::from(g.p.map(f64::from)) - c;
                            d.x.abs() < 0.11 && d.y.abs() < 0.11 && d.z > -0.17 && d.z < 0.03
                        })
                        .count(),
                );
            }
        }
        (on[0], on[1])
    };
    let powder = Matter::named("powder_snow").unwrap();
    let carried = |cling: f64, hold: f64| {
        (0..4).map(|k| once(Matter { cling, ..powder }, 24.0, hold, k)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    };
    // The jerks pull at a few centimeters of snow with some 1 to 5 kPa.
    let (slick, weak, sticky) = (carried(0.0, 1.0), carried(300.0, 1.0), carried(2000.0, 1.0));
    let first = |cling: f64, hold: f64| once(Matter { cling, ..powder }, 24.0, hold, 0);
    println!(
        "grains carried up under a collar and left after shaking: {slick:?} without cling, {weak:?} with little, {sticky:?} as powder has it"
    );
    assert!(sticky.0 > 200 && sticky.0 > 3 * slick.0 && weak.1 * 2 < sticky.1, "{slick:?} {weak:?} {sticky:?}");
    // What holds a share as well is like less cling, for this mover alone.
    assert_eq!(first(2000.0, 0.15), first(300.0, 1.0));
}
/// Snow that was thrown about comes to lie as closely as before; without `settle` it lands as a heap that is half air.
#[test]
fn thrown_snow_settles() {
    let lies = |settle: f64| {
        let size = DVec3::new(0.3, 0.3, 1.0);
        let cell = 0.01;
        let gap = cell / 2.0;
        // One grain in three, high up, already loose.
        let mut g = bed(
            Matter { settle, bond: 0.0, cap: 0.0, ..Matter::named("powder_snow").unwrap() },
            cell,
            size,
            0.6,
            |p| {
                p.z > 0.1
                    && p.x > 0.085
                    && p.x < 0.215
                    && p.y > 0.085
                    && p.y < 0.215
                    && ((p.x * 7919.0 + p.y * 6841.0 + p.z * 7307.0).sin_() * 43758.5).rem_euclid(1.0) < 0.33
            },
        );
        for _ in 0..30 {
            g.advance(FRAME, |_, _| unreachable!()).unwrap();
        }
        let mut z: Vec<f64> = g
            .grains()
            .iter()
            .filter(|g| (g.p[0] - 0.15).abs() < 0.03 && (g.p[1] - 0.15).abs() < 0.03)
            .map(|g| g.p[2] as f64)
            .collect();
        z.sort_by(f64::total_cmp);
        z.len() as f64 * gap.powi_(3) / (0.06 * 0.06 * (z[z.len() * 98 / 100] - 4.0 * cell + gap / 2.0))
    };
    let (loose, close) = (lies(0.0), lies(1.0));
    println!("share of its old density in which thrown snow lies: {loose:.2} without settling, {close:.2} with it");
    assert!(close > 0.8 && close < 1.15 && loose < close - 0.1, "{loose} {close}");
}

/// What sticks depends on where and how hard it was pressed. That must repeat too, and a frame lost to a reset of the
/// GPU must leave no trace.
#[test]
fn sticking_repeats_exactly_even_when_the_gpu_is_reset() {
    let go = |fail_at: Option<usize>| {
        let size = DVec3::new(0.5, 0.5, 0.8);
        let cell = 0.01;
        let mut g = bed(Matter::named("powder_snow").unwrap(), cell, size, 0.25, |_| true);
        let (p, t) = boxed(DVec3::new(0.06, 0.06, 0.1));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
        let mut again = 0;
        for f in 0..16 {
            if fail_at == Some(f) {
                g.fail_next = 2;
            }
            again += g
                .advance(FRAME, |_, s| {
                    let x = f as f64 + s;
                    Pose {
                        p: DVec3::new(
                            0.25,
                            0.25,
                            0.40 - 0.18 * (x / 6.0).min(1.0) + 0.25 * ((x - 8.0) / 8.0).clamp(0.0, 1.0),
                        ),
                        q: stoked_core::DQuat::from_rotation_z(0.02 * x),
                    }
                })
                .unwrap()
                .again;
        }
        (
            again,
            g.grains()
                .iter()
                .flat_map(|g| g.p.iter().chain(&g.v).map(|x| x.to_bits()).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
        )
    };
    let ((_, a), (_, b), (n, c)) = (go(None), go(None), go(Some(9)));
    assert!(a == b, "two runs differ");
    assert_eq!(n, 2);
    assert!(a == c, "a frame done again differs");
}

/// Snow torn open fast throws pieces to the side; none are made or lost, they are not faster than what tore them, and
/// they lie down again. Sand has no pieces.
#[test]
fn torn_snow_throws_pieces_that_land() {
    let go = |m: Matter| {
        let size = DVec3::new(0.6, 0.6, 0.9);
        let cell = 0.01; // A plate lies 10 cm under the top.
        let mut g = bed(m, cell, size, 0.3, |p| {
            (p.x - 0.3).abs() > 0.085 || (p.y - 0.3).abs() > 0.085 || (p.z - 0.18).abs() > 0.025
        });
        let n = g.len();
        let (p, t) = boxed(DVec3::new(0.08, 0.08, 0.02));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
        // A rest, out at 2 m/s, and a long wait.
        let way = |f: f64| Pose {
            p: DVec3::new(0.3, 0.3, 0.18 + 0.45 * ((f - 2.0) / 5.4).clamp(0.0, 1.0)),
            q: stoked_core::DQuat::IDENTITY,
        };
        let (mut most, mut wide, mut fast) = (0, 0f32, 0f32);
        for f in 0..40 {
            g.advance(FRAME, |_, s| way(f as f64 + s)).unwrap();
            let all = g.grains();
            let free: Vec<_> = all.iter().filter(|g| g.free).collect();
            most = most.max(free.len());
            for g in &free {
                wide = wide.max((g.p[0] - 0.3).abs());
                fast = fast.max(g.v[0].hypot_(g.v[1]));
            }
        }
        assert_eq!(g.len(), n, "grains were made or lost");
        (most, wide, fast, g.grains().iter().filter(|g| g.free).count())
    };
    let snow = Matter::named("powder_snow").unwrap();
    let (with, without, sand) = (go(snow), go(Matter { pieces: 0.0, ..snow }), go(Matter::named("dry_sand").unwrap()));
    println!(
        "pieces in the air at most, how far to the side, how fast to the side, still in the air at the end: {with:?}"
    );
    assert!(with.0 > 50 && with.1 > 0.1 && with.2 < 3.0 && with.3 * 20 < with.0.max(20), "{with:?}");
    assert_eq!((without.0, sand.0), (0, 0));
}

/// The sums on the grid take what is no number for nothing, so that it vanished without a word.
#[test]
fn what_is_not_a_number_stops_the_grains() {
    for x in [f32::NAN, f32::INFINITY] {
        for part in ["speed", "stress"] {
            let mut g =
                Grains::new(Settings { size: DVec3::ONE, cell: 0.05, ..Default::default() }, &[Matter::default()])
                    .unwrap();
            let seat = |p: DVec3, v: DVec3| Seat { p, v, kind: 0, vary: 1.0, late: 0.0 };
            let block: Vec<Seat> = (0..512)
                .map(|i| {
                    seat(
                        DVec3::splat(0.4) + 0.025 * DVec3::new((i % 8) as f64, (i / 8 % 8) as f64, (i / 64) as f64),
                        DVec3::ZERO,
                    )
                })
                .collect();
            g.add(&block, FRAME).unwrap();
            g.advance(FRAME, still).unwrap();
            assert_eq!(
                g.add(&[seat(DVec3::splat(0.5), DVec3::new(0.0, x as f64, 0.0))], FRAME).unwrap_err().code,
                "BLEW_UP"
            );
            assert!(g.advance(FRAME, still).unwrap().fastest > 0.5, "what was refused stops those that are here");
            let m = &mut Grains::view::<Motion>(&g.b["motion"])[100];
            if part == "speed" {
                m.v[2] = x
            } else {
                m.q[4] = x
            }
            let e = g.advance(FRAME, still).unwrap_err();
            println!("{x} as {part}: {e:?}");
            assert_eq!(e.code, "BLEW_UP");
        }
    }
}
/// Snow that clings: what sticks depends on where and how hard it was pressed, and that has to repeat as well.
#[test]
fn clinging_repeats_exactly() {
    let go = || {
        let size = DVec3::new(0.5, 0.5, 0.8);
        let cell = 0.01;
        let mut g = bed(Matter::named("powder_snow").unwrap(), cell, size, 0.25, |_| true);
        let (p, t) = boxed(DVec3::new(0.06, 0.06, 0.1));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
        for f in 0..16 {
            g.advance(FRAME, |_, s| {
                let x = f as f64 + s;
                Pose {
                    p: DVec3::new(
                        0.25,
                        0.25,
                        0.40 - 0.18 * (x / 6.0).min(1.0) + 0.25 * ((x - 8.0) / 8.0).clamp(0.0, 1.0),
                    ),
                    q: stoked_core::DQuat::from_rotation_z(0.02 * x),
                }
            })
            .unwrap();
        }
        assert!(g.pressed(0).iter().any(|p| *p > 0.0), "nothing was pressed on");
        g.grains()
            .iter()
            .flat_map(|g| g.p.iter().chain(&g.v).map(|x| x.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let first = go();
    let differ = (1..5).filter(|_| go() != first).count();
    println!("{differ} of 4 further runs differ from the first");
    assert_eq!(differ, 0);
}
/// How much clings to a post with a collar, and how high it stands on it, over several starts.
#[test]
#[ignore = "a study"]
fn how_much_clings() {
    let mut all = vec![];
    for seed in 0..8 {
        let size = DVec3::new(0.6, 0.6, 1.1);
        let cell = 0.01;
        let m = Matter::named("powder_snow").unwrap();
        let mut g = bed(m, cell, size, 0.3, |_| true);
        let each = 200.0 * (cell / 2.0).powi_(3);
        let (mut p, mut t) = boxed(DVec3::new(0.04, 0.04, 0.15));
        let (q, u) = boxed(DVec3::new(0.09, 0.09, 0.03));
        let n = p.len() as u32;
        p.extend(q.iter().map(|q| *q + DVec3::Z * 0.06));
        t.extend(u.iter().map(|t| t.map(|i| i + n)));
        g.set_movers(&[(Solid::new(&p, &t, cell), 0.05)]).unwrap();
        let (dx, dy, yaw) = (0.0013 * seed as f64, 0.0021 * (seed * 3 % 8) as f64, 0.11 * seed as f64);
        let way = move |f: f64| Pose {
            p: DVec3::new(
                0.29 + dx + if f > 34.0 { 0.1 * ((f - 34.0) * 2.5).sin_() } else { 0.0 },
                0.29 + dy,
                0.52 - 0.26 * (f / 8.0).min(1.0) + 0.48 * ((f - 11.0) / 12.0).clamp(0.0, 1.0),
            ),
            q: stoked_core::DQuat::from_rotation_z(yaw),
        };
        let mut line = vec![];
        for f in 0..46 {
            g.advance(FRAME, |_, s| way(f as f64 + s)).unwrap();
            if f == 33 || f == 45 {
                let c = way(f as f64 + 1.0).p;
                let mut z: Vec<f64> = g
                    .grains()
                    .iter()
                    .filter_map(|g| {
                        let d = DVec3::from(g.p.map(f64::from)) - c;
                        (d.x.hypot_(d.y) < 0.15 && d.z > -0.17 && d.z < 0.16).then_some(d.z)
                    })
                    .collect();
                z.sort_by(f64::total_cmp);
                let at = |q: f64| if z.is_empty() { 0.0 } else { z[((z.len() - 1) as f64 * q) as usize] };
                line.extend([z.len() as f64 * each * 1000.0, (at(0.98) - at(0.02)) * 100.0]);
            }
        }
        println!(
            "CLING seed {seed}: carried {:.1} g over {:.1} cm, after shaking {:.1} g over {:.1} cm",
            line[0], line[1], line[2], line[3]
        );
        all.push(line);
    }
    let stat = |k: usize| {
        let m = all.iter().map(|l| l[k]).sum::<f64>() / all.len() as f64;
        (m, (all.iter().map(|l| (l[k] - m).powi_(2)).sum::<f64>() / (all.len() - 1) as f64).sqrt())
    };
    for (k, n) in ["carried g", "carried cm", "shaken g", "shaken cm"].iter().enumerate() {
        let (m, s) = stat(k);
        println!("CLING {n}: mean {m:.2}, spread {s:.2}");
    }
}

/// The law of a material by itself, without a grid: one piece of it, all alike, pressed, sheared and pulled as the test
/// says. Each of `ask` is a load in Pa and what is done with it: 0 presses it in a closed box until that load stands on
/// it, 1 puts the load on from all sides, shears it by a half, takes the load off and pulls it apart. Back come the
/// highest and the last shear stress, its density, how torn it is, and the pull at which it parted.
fn drill(m: Matter, ask: &[[f32; 2]]) -> Vec<[f32; 8]> {
    const TEXT: &str = r#"
static float mean(thread const float *s) { return -(s[0] + s[1] + s[2]) / 3; }
kernel void drill(constant Kind &k [[buffer(0)]], device const float2 *ask [[buffer(1)]], device float4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    State p; for (int a = 0; a < 6; a++) p.e[a] = 0; p.gap = p.harm = 0;
    float stress[6]; float dt = 1e-5f, load = ask[i].x, close = 0, peak = 0, end = 0, pull = 0; float3x3 c = float3x3(0); yield(k, p, 1, dt, c, stress);
    if (ask[i].y == 0) { for (int n = 0; n < 40000 && -stress[2] < load; n++) { c[2][2] = -5e-5f / dt; close += 5e-5f; yield(k, p, 1, dt, c, stress); } }
    else for (int n = 0; n < 70000; n++) {
        // On goes the load, 20000 steps; shear, 20000; off, 20000; pull.
        float want = n < 40000 ? load : 0, d = n < 60000 ? clamp(0.5f * (mean(stress) - want) / k.bulk, -1e-4f, 1e-4f) : 1e-5f;
        c = float3x3(0); c[0][0] = c[1][1] = c[2][2] = d / 3 / dt; if (n >= 20000 && n < 40000) c[0][2] = 2.5e-5f / dt;
        if (n < 40000) close -= d;
        yield(k, p, 1, dt, c, stress);
        if (n >= 20000 && n < 40000) { peak = max(peak, stress[5]); end = stress[5]; }
        if (n == 39999) out[i * 2 + 1] = float4(0, p.harm, 0, 0);
        if (n >= 60000) pull = max(pull, -mean(stress));
    }
    out[i * 2] = float4(peak, end, k.density * exp(close), p.harm); out[i * 2 + 1].x = pull;
}
"#;
    objc2::rc::autoreleasepool(|_| {
        // Stiffer than a scene can afford, so that what gives is the law and not the spring in it.
        let g = Grains::new(Settings { sound: 200.0, ..Default::default() }, &[m]).unwrap();
        let text = format!("{SOURCE}{TEXT}");
        let lib = g
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&text), None)
            .map_err(|e| e.localizedDescription().to_string())
            .unwrap();
        let pipe = g
            .device
            .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("drill")).unwrap())
            .unwrap();
        let (a, o) = (g.buffer(ask.len() * 8).unwrap(), g.buffer(ask.len() * 32).unwrap());
        Grains::view::<[f32; 2]>(&a)[..ask.len()].copy_from_slice(ask);
        let command = g.queue.commandBuffer().unwrap();
        let enc = command.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipe);
        unsafe {
            for (i, b) in [&g.b["kinds"], &a, &o].into_iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: ask.len(), height: 1, depth: 1 },
            MTLSize { width: 1, height: 1, depth: 1 },
        );
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        Grains::view::<[f32; 8]>(&o)[..ask.len()].to_vec()
    })
}
/// Snow of 200 to 220 kg/m3 pressed in a closed box: 380 kg/m3 at 50 kPa, 410 at 100, 470 at 200 (Abele and Gow 1975,
/// as given in CRREL TR-01-16).
#[test]
fn snow_packs_as_measured() {
    let want = [(50e3, 380.0), (100e3, 410.0), (200e3, 470.0)];
    let got = drill(packing(), &want.map(|w| [w.0, 0.0]));
    for (w, g) in want.iter().zip(&got) {
        println!("{:.0} kPa: {:.0} kg/m3, measured {:.0}", w.0 / 1e3, g[2], w.1);
    }
    for (w, g) in want.iter().zip(&got) {
        assert!((g[2] / w.1 - 1.0).abs() < 0.15, "{} Pa: {} against {}", w.0, g[2], w.1);
    }
}
/// Sheared under little load, snow weakens; under a load that nearly crushes it, it packs and stays whole, and holds
/// better afterwards. Without `packs` shearing tears it in any case.
#[test]
fn snow_sheared_under_load_packs_and_does_not_tear() {
    let snow = packing();
    let loads = [100.0, 500.0, 1250.0, 2500.0, 10000.0, 30000.0];
    let ask = loads.map(|l| [l, 1.0]);
    let (new, old) = (drill(snow, &ask), drill(Matter { packs: 0.0, ..snow }, &ask));
    for (name, all) in [("packs", &new), ("before", &old)] {
        for (l, g) in loads.iter().zip(all.iter()) {
            println!(
                "{name:>7}, load {:5.1} kPa: shear stress at most {:6.2}, at last {:6.2} kPa, {:.0} kg/m3, bond left {:3.0}%, then parts at {:.2} kPa",
                l / 1e3,
                g[0] / 1e3,
                g[1] / 1e3,
                g[2],
                100.0 * (-g[5] as f64 / snow.brittle).exp_(),
                g[4] / 1e3
            );
        }
    }
    let left = |g: &[f32; 8]| (-g[5] as f64 / snow.brittle).exp_();
    assert!(left(&new[0]) < 0.1 && new[0][1] < 0.6 * new[0][0], "it should weaken under little load: {:?}", new[0]);
    assert!(new[3..].iter().all(|g| left(g) > 0.9 && g[1] > 0.95 * g[0]), "it should not tear under much: {new:?}");
    assert!(old.iter().all(|g| left(g) < 0.1), "{old:?}");
    // Pull strength grows with the 2.4th power of density (Jamieson and Johnston 1990; cohesion in Huo et al. 2026 with
    // the 2.3rd).
    let [a, b] = [&new[4], &new[5]];
    let power = (b[4] as f64 / a[4] as f64).ln_() / (b[2] as f64 / a[2] as f64).ln_();
    println!("pull grows with density to the power {power:.2}");
    assert!((1.9..2.9).contains(&power), "{power}");
}

/// Where the work goes that a sole does on snow: 24 cm down in 12 frames, a rest of 2, up in 6, a rest of 4. J: `done`
/// on the snow from inside (stress times how fast it is strained, summed over 32 slices of a frame), of that stored in
/// its springs, lost in tearing and packing, and what it has as motion. The grid's own loss is not in it. Then how much
/// of its way the floor of the print came back up, meters, and the fastest grain on the way down and on the way up.
fn books(m: Matter, sound: f64, say: &str) -> [f64; 5] {
    let size = DVec3::new(0.6, 0.6, 0.8);
    let cell = 0.01;
    let low = 4.0 * cell;
    let mut g = bed(m, cell, size, 0.35, |_| true);
    let was = g.settings.sound;
    g.settings.sound = sound;
    let (bulk, room) = (sound * sound * m.density / 1.8, (cell / 2.0).powi_(3));
    let shear = 0.6 * bulk;
    // `bed` made it for a speed of its own: the numbers of the material on the card, and the strain it lies in, follow
    // the new speed.
    let row = &mut Grains::view::<[f32; 21]>(&g.b["kinds"])[0];
    (row[1], row[2]) = (bulk as f32, shear as f32);
    let n = g.len();
    for s in &mut Grains::view::<State>(&g.b["state"])[..n] {
        for e in &mut s.e {
            *e *= ((was / sound) * (was / sound)) as f32;
        }
    }
    let (p, t) = boxed(DVec3::new(0.05, 0.12, 0.05));
    g.set_movers(&[(Solid::new(&p, &t, cell), 0.3)]).unwrap();
    let top = low + 0.35;
    let sole = |f: f64| top + 0.02 - 0.26 * (f / 12.0).min(1.0) + 0.30 * ((f - 14.0) / 6.0).clamp(0.0, 1.0);
    let stress = |s: &State| {
        let e = s.e.map(f64::from);
        let v = e[0] + e[1] + e[2];
        let d = |x: f64| 2.0 * shear * (x - v / 3.0) + bulk * v;
        [d(e[0]), d(e[1]), d(e[2]), 2.0 * shear * e[3], 2.0 * shear * e[4], 2.0 * shear * e[5]]
    };
    let look = |g: &Grains| {
        let n = g.len();
        let (st, mo, tr) = (
            &Grains::view::<State>(&g.b["state"])[..n],
            Grains::view::<Motion>(&g.b["motion"]),
            Grains::view::<Trait>(&g.b["trait"]),
        );
        let push = 4.0 * g.bed.dt as f64 / (cell * cell * m.density);
        st.par_iter()
            .zip(&*mo)
            .zip(&*tr)
            .filter(|x| x.1.kind & HELD == 0 && x.1.born != DEAD)
            .map(|((s, q), _)| {
                let e = s.e.map(f64::from);
                let v = e[0] + e[1] + e[2];
                let d = [0, 1, 2].map(|i| e[i] - v / 3.0);
                let w = stress(s);
                let c = q.q.map(f64::from);
                let up = 0.5 * bulk * v * v
                    + shear * (d.iter().map(|x| x * x).sum::<f64>() + 2.0 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]));
                // Rows of c without the push of the stress, times the stress.
                let r = [w[0], w[3], w[5], w[3], w[1], w[4], w[5], w[4], w[2]];
                let power: f64 = (0..9).map(|i| (c[i] + push * r[i]) * r[i]).sum();
                (
                    up * room,
                    power * room,
                    0.5 * m.density * room * q.v.iter().map(|x| (*x as f64).powi_(2)).sum::<f64>(),
                )
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
    };
    let floor = |g: &Grains| {
        let mut z: Vec<f32> = g
            .grains()
            .iter()
            .filter(|g| (g.p[0] - 0.3).abs() < 0.03 && (g.p[1] - 0.3).abs() < 0.08)
            .map(|g| g.p[2])
            .collect();
        z.sort_by(f32::total_cmp);
        z[z.len() * 95 / 100] as f64
    };
    let (mut done, first, mut fast, mut deep) = (0.0, look(&g).0, [0f64; 2], 0.0);
    for f in 0..24 {
        for k in 0..32 {
            let r = g
                .advance(FRAME / 32.0, |_, s| Pose {
                    p: DVec3::new(0.3, 0.3, sole(f as f64 + (k as f64 + s) / 32.0) + 0.05),
                    q: stoked_core::DQuat::IDENTITY,
                })
                .unwrap();
            done += look(&g).1 * FRAME / 32.0;
            let i = (f >= 14) as usize;
            fast[i] = fast[i].max(r.fastest);
        }
        let (up, _, moves) = look(&g);
        if f == 13 {
            deep = floor(&g);
        }
        if [0, 1, 3, 6, 11, 13, 14, 16, 19, 23].contains(&f) {
            println!(
                "BOOKS {say} frame {:2}: done {done:7.2} J, stored {:7.2}, lost {:7.2}, moving {moves:6.3}; fastest so far {:.2} down {:.2} up",
                f + 1,
                up - first,
                done - (up - first),
                fast[0],
                fast[1]
            );
        }
    }
    let back = floor(&g) - deep;
    println!("BOOKS {say}: the floor of the print came back {:.1} mm of 240, {:.1}%", back * 1e3, back / 0.0024);
    [done, back, fast[0], fast[1], g.len() as f64]
}
#[test]
#[ignore = "a study"]
fn where_the_work_goes() {
    let snow = packing();
    let only = std::env::var("ONLY").unwrap_or_default();
    for (say, packs, sound, cap, harden) in [
        ("1 as it was", 0.0, 24.0, 2500.0, 5.0),
        ("2 packs", 2.4, 24.0, 2500.0, 5.0),
        ("3 packs, cap 1000", 2.4, 24.0, 1000.0, 6.0),
        ("4 packs, cap 1000, sound 48", 2.4, 48.0, 1000.0, 6.0),
        ("5 packs, cap 1000, sound 96", 2.4, 96.0, 1000.0, 6.0),
    ] {
        if only.is_empty() || say.starts_with(&only) {
            books(Matter { packs, cap, harden, ..snow }, sound, say);
        }
    }
}

/// A closed thing whose faces point inward keeps grains out of itself, and nowhere else: neither beside it nor in the
/// rows behind it.
#[test]
fn a_thing_built_inside_out_is_solid_only_inside() {
    let p: Vec<DVec3> = (0..8).map(|i| DVec3::new((i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64)).collect();
    let right: Vec<[u32; 3]> = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        .iter()
        .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
        .collect();
    let wrong: Vec<[u32; 3]> = right.iter().map(|t| [t[0], t[2], t[1]]).collect();
    let (n, h, low) = ([40, 20, 20], 0.1, DVec3::splat(-0.47));
    let [a, b] = [&right, &wrong].map(|t| distances(&p, t, n, h, low));
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6));
    for (i, d) in b.iter().enumerate() {
        let at = low + DVec3::new((i % n[0]) as f64, (i / n[0] % n[1]) as f64, (i / n[0] / n[1]) as f64) * h;
        assert_eq!(*d < 0.0, at.cmpgt(DVec3::ZERO).all() && at.cmplt(DVec3::ONE).all(), "{at}: {d}");
    }
}
