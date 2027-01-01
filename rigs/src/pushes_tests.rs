//! Water and pieces that move each other, against sums done by hand.
use crate::steps::{Made, Shot};
use serde_json::{Value, json};
use stoked_core::{DVec3, math::Same, scene::Scene};

fn block(name: &str, lo: [f64; 3], hi: [f64; 3]) -> Value {
    json!({"path": name, "material": "m", "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}],
        "points": (0..8).map(|k| [[lo[0], hi[0]][k & 1], [lo[1], hi[1]][k >> 1 & 1], [lo[2], hi[2]][k >> 2]]).collect::<Vec<_>>(),
        "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]})
}
fn set(objects: Vec<Value>, last: i32) -> Scene {
    let mut s: Scene = serde_json::from_value(json!({"format": "test", "fps": [24, 1], "frames": [1, last], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": objects})).unwrap();
    for o in &mut s.objects {
        o.grow_tree();
    }
    s
}
/// `fall` is the rigid step without what is alike in all tests; everything called /Set/P... is pushed.
fn play(scene: &mut Scene, last: i32, water: &str, fall: Value) -> Made {
    let folder =
        std::env::temp_dir().join(format!("stoked-pushes-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("water.metal"), format!("/*{water}*/")).unwrap();
    let mut step = json!({"do": "rigid", "pieces": "cut", "strength": 5e6, "shear": 5e6, "pushed_by": "water"});
    for (k, v) in fall.as_object().unwrap() {
        step[k] = v.clone();
    }
    let mut shot: Shot = serde_json::from_value(json!({"scene": "", "steps": {"cut": {"do": "fracture", "of": ["/Set/P*"], "size": 50, "whole": ["/Set/P*"]}, "fall": step, "water": {"do": "water", "program": "water.metal"}}})).unwrap();
    shot.folder = folder.clone();
    let made = shot.run(scene, last);
    std::fs::remove_dir_all(&folder).unwrap();
    made.unwrap()
}
/// Height of a point of a piece in every frame.
fn heights(s: &Scene, path: &str, x: DVec3) -> Vec<f64> {
    let o = s.objects.iter().find(|o| o.path == path).unwrap();
    o.poses.iter().map(|p| p.point(x).z).collect()
}
/// Where the surface stands, m, seen where `there` holds, away from walls: as many particles as there are, over how
/// many a meter of depth holds. The bottom is at `floor`.
fn level(run: &crate::water::Run, floor: f64, there: impl Fn(DVec3) -> bool) -> f64 {
    let g = run.water.grid;
    let mut z: Vec<f64> = run
        .water
        .particles()
        .0
        .iter()
        .map(|s| g.origin + DVec3::from_array(s.x.map(f64::from)) * g.h)
        .filter(|p| there(*p))
        .map(|p| p.z - floor)
        .collect();
    z.sort_by(f64::total_cmp);
    let top = z[z.len() * 9 / 10];
    let (a, b) = (z.partition_point(|z| *z < 0.25 * top), z.partition_point(|z| *z < 0.75 * top));
    z.len() as f64 / ((b - a) as f64 / (0.5 * top))
}
/// Ground and four walls around a square tank `wide` inside, outside of the box of water.
fn yard(wide: f64) -> Vec<Value> {
    let (o, w) = (0.4, wide);
    vec![
        block("/Set/Ground", [-o, -o, -o], [w + o, w + o, 0.0]),
        block("/Set/Side.a", [-o, -o, 0.0], [0.0, w + o, 1.6]),
        block("/Set/Side.b", [w, -o, 0.0], [w + o, w + o, 1.6]),
        block("/Set/Side.c", [0.0, -o, 0.0], [w, 0.0, 1.6]),
        block("/Set/Side.d", [0.0, w, 0.0], [w, w + o, 1.6]),
    ]
}

/// Let go at another depth than its own, a block comes to rest as deep as its density says. Archimedes: draft = height
/// x density / 1000.
#[test]
fn blocks_float_as_deep_as_they_should() {
    for density in [300.0, 500.0, 800.0] {
        // 0.48 m wide and 0.24 m high, which floats upright at any density, in a tank of 1.6 m with 0.8 m of water;
        // cells of 4 cm.
        let (high, bottom) = (0.24, 0.8 - 0.24 * density / 1000.0 + 0.07);
        let mut set_ = yard(1.6);
        set_.extend([
            block("/Set/Water", [0.0; 3], [1.6, 1.6, 0.8]),
            block("/Set/P", [0.57, 0.55, bottom], [1.05, 1.03, bottom + high]),
        ]);
        let mut s = set(set_, 240);
        let made = play(
            &mut s,
            240,
            r#"{"min": [0, 0, 0], "size": [1.6, 1.6, 1.28], "cell": 0.04, "pools": ["/Set/Water"], "spray": 0}"#,
            json!({"density": density, "on": ["/Set/Ground", "/Set/Side*"]}),
        );
        let middle = DVec3::new(0.81, 0.79, bottom + high / 2.0);
        let at = heights(&s, "/Set/P/0", middle);
        let mut run = crate::water::Run::new(&s, &made.basins[0]).unwrap();
        let (mut water, ideal) = (0.0, high * density / 1000.0);
        for f in 217..=240 {
            run.at(f, false).unwrap();
            let p = s.objects.iter().find(|o| o.path == "/Set/P/0").unwrap().poses[f as usize - 1].point(middle);
            water +=
                level(&run, 0.0, |x| (x - p).truncate().length() > 0.45 && x.x.min(x.y) > 0.1 && x.x.max(x.y) < 1.5)
                    / 24.0;
        }
        let rest = |r: std::ops::Range<usize>| {
            let v = &at[r];
            (
                v.iter().sum::<f64>() / v.len() as f64,
                v.iter().fold(f64::MIN, |a, b| a.max(*b)) - v.iter().fold(f64::MAX, |a, b| a.min(*b)),
            )
        };
        let ((mean, swing), (_, early)) = (rest(216..240), rest(0..48));
        let draft = water - (mean - high / 2.0);
        let up = s.objects.iter().find(|o| o.path == "/Set/P/0").unwrap().poses[239].q * DVec3::Z;
        println!(
            "swing by two seconds: {:.4?}",
            at.chunks(48)
                .map(|v| v.iter().fold(f64::MIN, |a, b| a.max(*b)) - v.iter().fold(f64::MAX, |a, b| a.min(*b)))
                .collect::<Vec<_>>()
        );
        println!(
            "density {density}: draft {draft:.4} m, should be {ideal:.4} ({:+.1}%); water {water:.4}; swing {early:.3} m at first, {swing:.4} at last; tilt {:.2} degrees; {}",
            100.0 * (draft / ideal - 1.0),
            up.z.acos_().to_degrees(),
            made.report["fall"]["pushed"]
        );
        assert!(
            (draft / ideal - 1.0).abs() < 0.05
                && at[192..].iter().all(|z| (z - mean).abs() < 0.35 * early)
                && !made.warnings.iter().any(|w| w.contains("PUSH")),
            "{:?}",
            made.warnings
        );
    }
}
/// A light block that stands on dry ground is lifted when water comes around it, and one heavier than water stays down.
#[test]
fn a_flood_lifts_what_stands_on_the_ground() {
    let mut all = yard(1.6);
    all.extend([
        block("/Set/Water", [0.0, 0.0, 0.0], [0.4, 1.6, 1.2]),
        block("/Set/P.light", [0.9, 0.3, 0.003], [1.2, 0.6, 0.18]),
        block("/Set/P.heavy", [0.9, 1.0, 0.003], [1.2, 1.3, 0.18]),
    ]);
    let mut s = set(all, 120);
    let made = play(
        &mut s,
        120,
        r#"{"min": [0, 0, 0], "size": [1.6, 1.6, 1.6], "cell": 0.05, "pools": ["/Set/Water"], "spray": 0}"#,
        json!({"density": 2200.0, "densities": {"/Set/P.light": 300.0}, "on": ["/Set/Ground", "/Set/Side*"]}),
    );
    let [light, heavy] = ["/Set/P.light", "/Set/P.heavy"].map(|p| {
        let o = s.objects.iter().find(|o| o.path.starts_with(p)).unwrap();
        let m = o.points.iter().sum::<DVec3>() / o.points.len() as f64;
        o.poses.last().unwrap().point(m).z
    });
    println!("light at {light:.3}, heavy at {heavy:.3} m; {:?} {}", made.warnings, made.report["fall"]["pushed"]);
    assert!(light > 0.2 && heavy < 0.17);
}

/// A closed tank of five plates, full: what the water does to all of them together is its own weight, straight down,
/// and each side bears what the depth says.
#[test]
fn still_water_presses_on_its_tank_with_its_weight() {
    let mut s = set(
        vec![
            block("/Set/Ground", [-1.0, -1.0, -0.5], [2.5, 2.5, 0.0]),
            block("/Set/Water", [0.23, 0.21, 0.22], [1.23, 1.21, 1.02]),
            block("/Set/P.floor", [0.03, 0.01, 0.0], [1.43, 1.41, 0.22]),
            block("/Set/P.a", [0.03, 0.01, 0.22], [0.23, 1.41, 1.3]),
            block("/Set/P.b", [1.23, 0.01, 0.22], [1.43, 1.41, 1.3]),
            block("/Set/P.c", [0.23, 0.01, 0.22], [1.23, 0.21, 1.3]),
            block("/Set/P.d", [0.23, 1.21, 0.22], [1.23, 1.41, 1.3]),
        ],
        48,
    );
    let made = play(
        &mut s,
        48,
        r#"{"min": [-0.05, -0.05, -0.05], "size": [1.6, 1.6, 1.6], "cell": 0.05, "pools": ["/Set/Water"], "spray": 0}"#,
        json!({"on": ["/Set/Ground"]}),
    );
    let told = &made.report["fall"]["pushed"];
    println!("{told}");
    let mut run = crate::water::Run::new(&s, &made.basins[0]).unwrap();
    let (h, g) = (run.water.grid.h, 9.81);
    for f in 1..=24 {
        run.at(f, false).unwrap();
    }
    run.water.take_pushes(1000.0);
    for f in 25..=48 {
        run.at(f, false).unwrap();
    }
    let got = run.water.take_pushes(1000.0);
    let all = got.iter().map(|p| p[0]).sum::<DVec3>();
    let weight = run.water.count as f64 / 8.0 * h.powi_(3) * 1000.0 * g;
    println!("all of them {all:?} N, water weighs {weight:.1} N ({:+.2}%)", 100.0 * (-all.z / weight - 1.0));
    assert!((-all.z / weight - 1.0).abs() < 0.02 && all.truncate().length() < 0.02 * weight);
    // On a side: density x g x depth^2 / 2 x width.
    let first: DVec3 = serde_json::from_value(told["at_start_kn"]["/Set/P.floor"].clone()).unwrap();
    println!("on the floor before anything moves {:.0} N, should be {:.0}", -first.z * 1000.0, 1000.0 * g * 0.8); // Its walls stand across the cells, which leaves little holes at first (-13%); on their borders it is within 1%, see the dam.
    assert!((-first.z / 7.848 - 1.0).abs() < 0.15);
    let deep = level(&run, 0.22, |p| p.x > 0.4 && p.x < 1.06 && p.y > 0.4 && p.y < 1.0);
    let side = 1000.0 * g * deep * deep / 2.0;
    for (i, a) in [(2, -1.0), (3, 1.0)] {
        let f = got[i][0].x * a;
        println!("side {i}: {f:.0} N, should be {side:.0} ({:+.1}%)", 100.0 * (f / side - 1.0));
        assert!((f / side - 1.0).abs() < 0.05);
    }
    assert!(got[0][0].length() < 0.01 * weight, "something else is pushed: {:?}", got[0][0]);
}

/// What the water gives to the pieces it loses itself: its momentum changes by weight less all pushes, while a block
/// drops in. And the pieces are handed all of what it gives, up to what is still on its way.
#[test]
fn momentum_given_is_momentum_taken() {
    let mut s = set(
        vec![block("/Set/Water", [0.0; 3], [1.6, 1.6, 0.8]), block("/Set/P", [0.5, 0.6, 0.85], [1.0, 1.0, 1.15])],
        36,
    );
    let made = play(
        &mut s,
        36,
        r#"{"min": [0, 0, 0], "size": [1.6, 1.6, 1.6], "cell": 0.05, "pools": ["/Set/Water"], "spray": 0}"#,
        json!({"density": 500.0}),
    );
    let told = &made.report["fall"]["pushed"];
    println!("{told}");
    let mut run = crate::water::Run::new(&s, &made.basins[0]).unwrap();
    run.at(1, false).unwrap();
    let drop = run.water.grid.h.powi_(3) / 8.0 * 1000.0;
    let carry = |run: &crate::water::Run| {
        run.water.particles().1.iter().map(|m| DVec3::from_array(m.v.map(f64::from))).sum::<DVec3>() * drop
    };
    let (mut off, mut size, mut block, start) = (0f64, 0f64, DVec3::ZERO, carry(&run));
    let mut sum = DVec3::ZERO;
    for f in 2..=36 {
        run.at(f, false).unwrap();
        let got = run.water.take_pushes(1000.0);
        let push = got.iter().map(|p| p[0]).sum::<DVec3>();
        block += got[1][0];
        sum += DVec3::new(0.0, 0.0, -9.81 * drop * run.water.count as f64 / 24.0) - push;
        let now = carry(&run) - start;
        off = off.max((now - sum).length());
        size = size.max(block.length());
        if f % 5 == 0 {
            println!(
                "frame {f}: water has {now:.2?} N s, weight less pushes {sum:.2?}, on the block so far {block:.2?}"
            );
        }
    }
    let [given, taken] = ["given_ns", "taken_ns"].map(|k| serde_json::from_value::<DVec3>(told[k].clone()).unwrap());
    println!("largest gap {off:.2} of {size:.2} N s; given {given:?}, taken {taken:?}");
    assert!((given - block).length() < 0.2, "the drawn water is not the one that pushed");
    // The block has got just that, and its weight: 30 kg over 35 frames.
    let at = heights(&s, "/Set/P/0", DVec3::new(0.75, 0.8, 1.0));
    let v = |k: usize| (at[k] - at[k - 1]) * 24.0;
    let (had, got) = (30.0 * (v(35) - v(1)), taken.z - 30.0 * 9.81 * 34.0 / 24.0);
    println!("the block went from {:.2} to {:.2} m/s: {had:.1} N s, water less weight {got:.1}", v(1), v(35));
    assert!((given - taken).length() < 0.02 * size, "{given} {taken}");
}

/// A plate that dams water up, held only at its foot: it breaks at the head the textbook says. It is cut in four, for
/// the glue takes every joint for a square of its area. Bending at the foot: density x g x head^3 / 6 a meter of width,
/// over thickness^2 / 6, less its own weight.
#[test]
fn a_dam_breaks_at_the_head_it_should() {
    let run = |strength: f64, last: i32| {
        let mut s = set(
            vec![
                block("/Set/Ground", [-1.0, -1.0, -0.5], [3.5, 1.8, 0.0]),
                block("/Set/Water", [0.0, 0.0, 0.0], [1.0, 0.8, 1.0]),
                block("/Set/P.0", [1.0, 0.001, 0.0], [1.2, 0.2, 1.2]),
                block("/Set/P.1", [1.0, 0.2, 0.0], [1.2, 0.4, 1.2]),
                block("/Set/P.2", [1.0, 0.4, 0.0], [1.2, 0.6, 1.2]),
                block("/Set/P.3", [1.0, 0.6, 0.0], [1.2, 0.799, 1.2]),
            ],
            last,
        );
        let made = play(
            &mut s,
            last,
            r#"{"min": [0, 0, 0], "size": [3.2, 0.8, 1.6], "open": [false, true, false, false, false, true], "cell": 0.05, "pools": ["/Set/Water"], "spray": 0}"#,
            json!({"on": ["/Set/Ground"], "strength": strength, "shear": 1e8, "spread": 0.0, "toughness": 0.0}),
        );
        let tip = s
            .objects
            .iter()
            .find(|o| o.path.starts_with("/Set/P.1"))
            .unwrap()
            .poses
            .last()
            .unwrap()
            .point(DVec3::new(1.1, 0.4, 1.2));
        (made, tip.x - 1.1)
    };
    let pull = 1000.0 * 9.81 / 0.04 * 1.0 - 2400.0 * 9.81 * 1.2;
    let (held, moved) = run(1.12 * pull, 120);
    let near = held.report["fall"]["standing"]["hardest"].as_f64().unwrap() * 1.12;
    println!(
        "pull at the foot by hand {pull:.0} Pa; at the start {near:.3} times that; head at which it breaks {:.3} of what is worked out; at 1.12 times it moved {moved:.4} m in 5 s; {}",
        near.powf_(-1.0 / 3.0),
        held.report["fall"]["pushed"]
    );
    assert!((near - 1.0).abs() < 0.08 && moved.abs() < 0.01);
    let (broke, moved) = run(0.88 * pull, 48);
    println!("at 0.88 times it moved {moved:.2} m in 2 s; {:?}", broke.warnings);
    println!("{} joints broke", broke.report["fall"]["broke"]);
    assert!(moved > 0.3 && broke.report["fall"]["broke"].as_u64() >= Some(4));
}

/// Two runs, and the water drawn afterwards, agree to the last bit.
#[test]
fn pushed_pieces_repeat_exactly() {
    let run = |n: u32| {
        let mut s = set(
            vec![
                block("/Set/Ground", [-1.0, -1.0, -0.5], [3.5, 1.8, 0.0]),
                block("/Set/Water", [0.0, 0.0, 0.0], [0.8, 0.8, 0.8]),
                block("/Set/P.0", [1.1, 0.1, 0.004], [1.4, 0.4, 0.3]),
                block("/Set/P.1", [1.1, 0.45, 0.004], [1.3, 0.7, 0.2]),
                block("/Set/P.2", [1.15, 0.2, 0.304], [1.35, 0.5, 0.42]),
            ],
            40,
        );
        // Another remark in the program, and the second run cannot take the first one's result from the store.
        let made = play(
            &mut s,
            40,
            &format!(
                r#"{{"min": [0, 0, 0], "size": [3.2, 0.8, 1.6], "open": [false, true, false, false, false, true], "cell": 0.05, "pools": ["/Set/Water"], "spray": 0}}*/ /* {n} {} "#,
                std::process::id()
            ),
            json!({"on": ["/Set/Ground"], "density": 600.0 }),
        );
        let poses: Vec<u64> = s
            .objects
            .iter()
            .filter(|o| o.path.starts_with("/Set/P"))
            .flat_map(|o| {
                o.poses
                    .iter()
                    .flat_map(|p| p.p.to_array().into_iter().chain(p.q.to_array()))
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut run = crate::water::Run::new(&s, &made.basins[0]).unwrap();
        run.at(40, false).unwrap();
        let given = run.water.take_pushes(1000.0)[1..].iter().map(|p| p[0]).sum::<DVec3>();
        let told: DVec3 = serde_json::from_value(made.report["fall"]["pushed"]["given_ns"].clone()).unwrap();
        let mut wet: Vec<[u32; 4]> = run
            .water
            .particles()
            .0
            .iter()
            .map(|s| [s.id, s.x[0].to_bits(), s.x[1].to_bits(), s.x[2].to_bits()])
            .collect();
        wet.sort_unstable();
        assert!((given - told).abs().max_element() < 0.051, "drawn {given}, pushed {told}");
        let far = s
            .objects
            .iter()
            .filter(|o| o.path.starts_with("/Set/P"))
            .map(|o| o.poses.last().unwrap().p.x)
            .fold(0.0, f64::max);
        (poses, wet, made.report["fall"]["saved"].as_bool(), far)
    };
    let (a, b) = (run(1), run(2));
    println!("carried {:.2} m; second run saved: {:?}", a.3, b.2);
    assert!(a.2.is_none() && b.2.is_none());
    assert!(a.3 > 0.3 && a.0 == b.0 && a.1 == b.1);
}

/// Plates thinner than the water's cells can feel are told by name; so is a push that swings and does not calm down.
#[test]
fn what_is_pushed_badly_is_told() {
    let mut all = yard(1.6);
    all.extend([block("/Set/Water", [0.0; 3], [1.6, 1.6, 0.8]), block("/Set/P", [0.2, 0.2, 0.86], [1.4, 1.4, 0.91])]);
    let told = play(
        &mut set(all, 6),
        6,
        r#"{"min": [0, 0, 0], "size": [1.6, 1.6, 1.28], "cell": 0.04, "pools": ["/Set/Water"], "spray": 0}"#,
        json!({"density": 500.0, "on": ["/Set/Ground", "/Set/Side*"]}),
    )
    .warnings
    .join(" ");
    assert!(told.contains("PUSHED_TOO_THIN: 1 pieces, such as /Set/P,") && !told.contains("PUSH_SWINGS"), "{told}");
    let count = |shrinks: f64| {
        (1..10)
            .fold((0, 100.0f64), |(n, last), _| {
                let now = -shrinks * last;
                (crate::pushes::turned(n, DVec3::Z * now, DVec3::Z * last, 50.0), now)
            })
            .0
    };
    assert_eq!([count(1.1), count(0.95), count(0.5)], [9, 9, 0]);
}
