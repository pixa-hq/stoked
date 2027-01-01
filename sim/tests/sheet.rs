//! Thin water against what is known about thin water.
#![cfg(any(target_os = "macos", target_os = "linux"))]
use stoked_sim::sheet::{Settings, Sheet};

fn calm() -> Settings {
    Settings { clings: 0.0, stir: 0.0, aerate: 0.0, ..Settings::default() }
}
fn at(n: [usize; 2], f: impl Fn(usize, usize) -> f64) -> Vec<f32> {
    (0..n[0] * n[1]).map(|i| f(i % n[0], i / n[0]) as f32).collect()
}

#[test]
fn still_water_stays_still_over_uneven_ground() {
    let n = [128, 64];
    // A bowl with bumps in it and a wall through it.
    let bed = at(n, |x, y| {
        0.6 * ((x as f64 - 64.0).hypot(1.5 * (y as f64 - 32.0)) / 48.0).powi(2)
            + 0.06 * ((x as f64 * 0.4).sin() * (y as f64 * 0.5).cos())
            + if x == 50 && y > 20 { 2.0 } else { 0.0 }
    });
    let mut s = Sheet::new(n, 0.02, &bed, &at(n, |_, _| 0.01), calm()).unwrap();
    s.fill(|i| {
        let (x, y) = (i % n[0], i / n[0]);
        ((x as f64 - 64.0).hypot(1.5 * (y as f64 - 32.0)) < 40.0 && bed[i] < 0.25).then_some([0.25 - bed[i], 0.0, 0.0])
    });
    let before = s.volume();
    s.advance(3.0, 0.0, |_, _| {}).unwrap();
    let fast = s.water().iter().filter(|a| a[0] > 1e-4).map(|a| a[1].hypot(a[2]) / a[0]).fold(0.0, f32::max);
    println!("fastest {fast} m/s, {before} m3 before, {} after", s.volume());
    assert!(before > 0.0 && fast < 1e-3 && (s.volume() / before - 1.0).abs() < 1e-3);
}

/// Ritter 1892: a dam breaks on level, smooth, dry ground.
#[test]
fn dam_break_follows_ritter() {
    for turned in [false, true] {
        let n = if turned { [32, 1024] } else { [1024, 32] };
        let along = |i: usize| if turned { i / n[0] } else { i % n[0] };
        let mut s = Sheet::new(n, 0.01, &at(n, |_, _| 0.0), &at(n, |_, _| 0.0), calm()).unwrap();
        s.fill(|i| (along(i) < 512).then_some([0.4, 0.0, 0.0]));
        let t = 0.8;
        s.advance(t, 0.0, |_, _| {}).unwrap();
        let c = (9.81f64 * 0.4).sqrt();
        let (mut off, mut count) = (0.0, 0);
        for k in 200..900 {
            let i = if turned { k * n[0] + 16 } else { 16 * n[0] + k };
            let x = (k as f64 - 511.5) * 0.01 / t;
            let real = if x < -c {
                0.4
            } else if x > 2.0 * c {
                0.0
            } else {
                (2.0 * c - x).powi(2) / 9.0 / 9.81
            };
            off += (s.water()[i][0] as f64 - real).abs();
            count += 1;
        }
        println!("mean miss {:.5} m of 0.4", off / count as f64);
        assert!(off / (count as f64) < 0.002);
    }
}

/// Down an even slope water settles at the speed Manning's law gives, measured along the ground.
#[test]
fn slope_gives_mannings_speed() {
    let n = [512, 32];
    let (tilt, rough, deep) = (31f64.to_radians(), 0.015, 0.05);
    let bed = at(n, |x, y| -(x as f64) * 0.02 * tilt.tan() + if !(4..28).contains(&y) { 3.0 } else { 0.0 });
    let mut s = Sheet::new(n, 0.02, &bed, &at(n, |_, _| rough), calm()).unwrap();
    // Fed at the depth it should keep, but too slowly.
    let across = deep / tilt.cos();
    s.feed(|i| (i % n[0] < 4 && (4..28).contains(&(i / n[0]))).then_some([across as f32, 7.0, 0.0])).unwrap();
    s.advance(4.0, 0.0, |_, _| {}).unwrap();
    let a = s.water()[16 * n[0] + 480];
    let (h, v) = (a[0] as f64 * tilt.cos(), (a[1] / a[0]) as f64 / tilt.cos());
    let real = h.powf(2.0 / 3.0) * tilt.sin().sqrt() / rough;
    println!("depth {h:.4} m, speed {v:.3} m/s, Manning says {real:.3}");
    assert!((v / real - 1.0).abs() < 0.03);
}

/// Fast thin flow on a steep slope breaks up into waves by itself (Froude number above 2); slow flow does not.
#[test]
fn roll_waves_grow_only_in_fast_water() {
    let ripple = |tilt: f64, rough: f64, uneven: f64| {
        let n = [2048, 32];
        let bed = at(n, |x, _| -(x as f64) * 0.02 * tilt);
        let mut s = Sheet::new(n, 0.02, &bed, &at(n, |_, _| rough), Settings { stir: 0.3, uneven, ..calm() }).unwrap();
        let deep = 0.02f64;
        let v = deep.powf(2.0 / 3.0) * tilt.sqrt() / rough;
        s.feed(|i| (i % n[0] < 4).then_some([deep as f32, v as f32, 0.0])).unwrap();
        s.advance(41.0 / v * 1.5, 0.0, |_, _| {}).unwrap();
        let row: Vec<f64> = (1500..2000).map(|x| s.water()[16 * n[0] + x][0] as f64).collect();
        let mean = row.iter().sum::<f64>() / row.len() as f64;
        let r = (row.iter().map(|h| (h - mean).powi(2)).sum::<f64>() / row.len() as f64).sqrt() / mean;
        println!("Froude number {:.1}, uneven {uneven}: depth varies by {:.0}%", v / (9.81 * deep).sqrt(), r * 100.0);
        r
    };
    let (fast, slow) = (ripple(0.3, 0.01, 1.0), ripple(0.002, 0.01, 1.0));
    assert!(fast > 0.15 && slow < 0.1 && fast > 5.0 * slow, "{fast} {slow}");
    // A surface that runs much faster than the bottom holds the waves down.
    let (even, uneven) = (ripple(0.3, 0.01, 0.0), ripple(0.3, 0.01, 5.0));
    assert!(uneven < 0.7 * even, "{even} {uneven}");
}

#[test]
fn a_puddle_keeps_its_edge_and_the_shutter_its_mean() {
    let n = [96, 96];
    let mut s = Sheet::new(
        n,
        0.01,
        &at(n, |_, _| 0.0),
        &at(n, |_, _| 0.012),
        Settings { clings: 0.003, stir: 0.0, aerate: 0.0, ..Settings::default() },
    )
    .unwrap();
    s.fill(|i| ((i % 96) as f64 - 48.0).hypot((i / 96) as f64 - 48.0).lt(&15.0).then_some([0.01, 0.0, 0.0]));
    let volume = s.volume();
    s.advance(3.0, 0.0, |_, _| {}).unwrap();
    let wide = s.seen().wet.iter().filter(|w| **w > 0.0).count();
    s.advance(1.0, 0.02, |_, _| {}).unwrap();
    let later = s.seen().wet.iter().filter(|w| **w > 0.0).count();
    let deep = volume / (later as f64 * 1e-4);
    println!("{wide} wet cells, a second later {later}; {deep:.4} m deep");
    assert!(later as f64 <= wide as f64 * 1.02 && deep > 0.0015 && deep < 0.0045);
    assert!((s.volume() / volume - 1.0).abs() < 1e-3);
    let mean: f64 = s.seen().depth_white.iter().map(|a| a[0] as f64).sum::<f64>() * 1e-4;
    assert!((mean / volume - 1.0).abs() < 0.01, "the shutter saw {mean} m3 of {volume}");
}

#[test]
fn repeats_exactly() {
    let run = || {
        let n = [160, 64];
        let mut s =
            Sheet::new(n, 0.02, &at(n, |x, _| -(x as f64) * 0.006), &at(n, |_, _| 0.015), Settings::default()).unwrap();
        s.fill(|i| (i % n[0] < 40).then_some([0.1, 0.0, 0.0]));
        s.advance(1.0, 0.02, |_, _| {}).unwrap();
        (
            s.water().iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
            s.seen().depth_white.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
        )
    };
    assert!(run() == run(), "two runs differ");
}
