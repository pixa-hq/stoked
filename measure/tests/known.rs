//! Clips made here, so what happens in them is known exactly.
use std::path::{Path, PathBuf};
use stoked_measure::{
    alone,
    clip::Clip,
    report::{self, Ask, Finding},
    study::Study,
};

const W: usize = 320;
const H: usize = 240;
#[derive(Clone, Copy)]
struct Scene {
    move_at: f32,
    smoke_at: f32,
    turn: f32,
    pale: f32,
    pan: f32,
    seed: u32,
    n: usize,
}
const PLAIN: Scene = Scene { move_at: 1.0, smoke_at: 1.5, turn: 20.0, pale: 130.0, pan: 0.0, seed: 1, n: 72 };

fn hash(x: i32, y: i32, s: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E3779B1) ^ (y as u32).wrapping_mul(0x85EBCA77) ^ s.wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65535.0
}
fn smooth(x: f32, y: f32, s: u32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let (u, v) = (x - i, y - j);
    let (u, v) = (u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v));
    let g = |a: i32, b: i32| hash(i as i32 + a, j as i32 + b, s);
    (g(0, 0) * (1.0 - u) + g(1, 0) * u) * (1.0 - v) + (g(0, 1) * (1.0 - u) + g(1, 1) * u) * v
}
/// A block with a pattern falls and turns before a textured wall; smoke wells up at the bottom right.
fn make(s: Scene) -> Vec<Vec<u8>> {
    (0..s.n)
        .map(|k| {
            let t = k as f32 / 24.0;
            let fall = (t - s.move_at).max(0.0);
            let (down, turn) = (18.0 * fall * fall, (s.turn * (fall / 1.5).min(1.0)).to_radians());
            let puff = (t - s.smoke_at).max(0.0);
            let mut f = Vec::with_capacity(W * H * 3);
            for y in 0..H {
                for x in 0..W {
                    let (px, py) = (x as f32 + s.pan * t, y as f32);
                    let mut c = 60.0 + 70.0 * smooth(px / 7.0, py / 7.0, 5) + 30.0 * smooth(px / 2.5, py / 2.5, 6);
                    let (dx, dy) = (px - 130.0, py - 80.0 - down);
                    let (u, v) = (dx * turn.cos() + dy * turn.sin(), -dx * turn.sin() + dy * turn.cos());
                    if u.abs() < 45.0 && v.abs() < 35.0 {
                        c = 40.0 + 190.0 * smooth(u / 5.0 + 50.0, v / 5.0 + 50.0, 9);
                    }
                    let r = 45.0 * (puff * 1.6).min(1.0) + 10.0 * puff;
                    let edge = r - (px - 265.0).hypot(py - 190.0)
                        + 12.0 * (smooth(px / 14.0, py / 14.0 + 2.0 * t, 11 + s.seed) - 0.5);
                    if puff > 0.0 && edge > 0.0 {
                        let a = (edge / 5.0).min(1.0);
                        c = c * (1.0 - a)
                            + a * (s.pale + 70.0 * (smooth(px / 9.0, py / 9.0 + 3.0 * t, 20 + s.seed) - 0.5));
                    }
                    c += 3.0 * (hash(x as i32, y as i32, 1000 + k as u32 * 7 + s.seed) - 0.5);
                    f.extend([c.clamp(0.0, 255.0) as u8; 3]);
                }
            }
            f
        })
        .collect()
}
/// A numbered-frame folder. Removed when dropped.
struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn save(name: &str, frames: &[Vec<u8>]) -> Folder {
    let dir = std::env::temp_dir().join(format!("stoked-measure-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (k, f) in frames.iter().enumerate() {
        stoked_io::write_png(&dir.join(format!("{:04}.png", k + 1)), W, H, f).unwrap();
    }
    Folder(dir)
}
fn ask(render: &Path, footage: &Path) -> Ask {
    Ask {
        render: render.into(),
        footage: footage.into(),
        start: Some(0.0),
        crop: None,
        part: None,
        still: None,
        regions: vec![],
        keep_crop: false,
        fps: 24.0,
        window: 0.5,
    }
}
fn list(a: &report::Answer) -> Vec<serde_json::Value> {
    a.value["differences"].as_array().unwrap().clone()
}
fn study(s: Scene) -> Study {
    let big = Clip { w: W, h: H, fps: 24.0, frames: make(s) };
    let small = big.half();
    let seen = vec![vec![true; small.w * small.h]; s.n];
    Study::new(&big, &small, &seen, &[])
}
fn found(s: Scene) -> Vec<Finding> {
    let (f, r, z) = (study(PLAIN), study(s), study(Scene { seed: 2, ..PLAIN }));
    report::findings(&f, &r, &z, (W as f32, H as f32))
        .into_iter()
        .filter(|f| f.size >= 1.0 && (f.film - f.render).abs() > 2.0 * f.noise)
        .collect()
}

/// Clouds that go left for a second and then right as fast: over the clip they stand, window by window they do not.
fn turning(way: f32) -> Study {
    let frames = (0..48)
        .map(|k| {
            let t = k as f32 / 24.0;
            let at = way * if t < 1.0 { -60.0 * t } else { -60.0 + 60.0 * (t - 1.0) };
            let mut f = vec![];
            for y in 0..H {
                for x in 0..W {
                    let (x, y) = (x as f32, y as f32);
                    f.extend(
                        [(40.0
                            + 150.0 * smooth((x - at) / 13.0 + 90.0, y / 13.0 + 90.0, 3)
                            + 3.0 * hash(x as i32, y as i32, 900 + k)) as u8; 3],
                    );
                }
            }
            f
        })
        .collect();
    let big = Clip { w: W, h: H, fps: 24.0, frames };
    let small = big.half();
    Study::new(&big, &small, &vec![vec![true; small.w * small.h]; 48], &[])
}
#[test]
fn streams_are_told_apart_in_time() {
    let film = turning(1.0);
    assert_eq!(film.windows.len(), 4);
    let ways: Vec<f32> = film.windows.iter().map(|w| w.cells[12].unwrap().right * W as f32).collect();
    assert!((ways[0] + 60.0).abs() < 6.0 && (ways[3] - 60.0).abs() < 6.0, "{ways:?}");
    let list = report::findings(&film, &turning(-1.0), &film, (W as f32, H as f32));
    let f = list.iter().filter(|f| f.what == "streaming").max_by(|a, b| a.size.total_cmp(&b.size)).unwrap();
    assert!(
        f.size > 3.0 && f.say.contains("left at") && f.say.contains("right at") && f.say.starts_with("From"),
        "{}",
        f.say
    );
    assert!(
        !report::findings(&film, &turning(1.0), &film, (W as f32, H as f32))
            .iter()
            .any(|f| f.what == "streaming" && f.size >= 1.0)
    );
}
/// A wall of 12 bays that sinks bay after bay from the right end, a quarter of a second apart.
#[test]
fn a_slow_failure_is_found_where_it_begins() {
    let frames: Vec<Vec<u8>> = (0..96)
        .map(|k| {
            let t = k as f32 / 24.0;
            let mut f = vec![];
            for y in 0..H {
                for x in 0..W {
                    let (px, py) = (x as f32, y as f32);
                    let bay = ((px - 40.0) / 20.0).floor();
                    let fell = (t - 1.0 - 0.25 * (11.0 - bay)).max(0.0);
                    let v = py - 60.0 - 12.0 * fell * fell;
                    let c = if (0.0..12.0).contains(&bay) && (0.0..100.0).contains(&v) {
                        30.0 + 200.0 * smooth(px / 5.0, v / 5.0 + 50.0, 9)
                    } else {
                        60.0 + 70.0 * smooth(px / 7.0, py / 7.0, 5)
                    };
                    f.extend([(c + 3.0 * (hash(x as i32, y as i32, 1000 + k * 7) - 0.5)).clamp(0.0, 255.0) as u8; 3]);
                }
            }
            f
        })
        .collect();
    let big = Clip { w: W, h: H, fps: 24.0, frames };
    let small = big.half();
    let s = Study::new(&big, &small, &vec![vec![true; small.w * small.h]; 96], &[]);
    let (k, b) = s.begins.expect("it begins");
    assert!((k as f64 / 24.0 - 1.1).abs() < 0.35 && b[0] + b[2] / 2.0 > 0.7, "{k} {b:?}");
    assert!(s.moves.unwrap() as f64 / 24.0 > 1.3, "{:?}", s.moves);
    // Cells of the middle row, right to left.
    let row: Vec<usize> = s.starts[10..15].iter().rev().flatten().copied().collect();
    assert!(row.len() >= 3 && row.is_sorted() && row[row.len() - 1] > row[0] + 24, "{row:?}");
}
#[test]
fn one_clip_is_measured_as_it_was_made() {
    let s = study(PLAIN);
    let start = s.moves.expect("it moves") as f64 / 24.0;
    assert!((start - 1.0).abs() < 0.3, "starts at {start}");
    let b = s.body_box.unwrap();
    assert!((b[0] - 0.27).abs() < 0.08 && (b[2] - 0.55).abs() < 0.08, "{b:?}");
    let turn = s.body[52].expect("still in sight").0;
    let true_turn = 20.0 * (52.0 / 24.0 - 1.0) / 1.5;
    assert!((turn - true_turn).abs() < 3.0, "{turn} is not {true_turn}");
    let up = s.bursts.iter().max_by(|a, b| a.size.total_cmp(&b.size)).expect("smoke");
    assert!(up.x > 0.7 && up.y > 0.6 && (up.frame as f64 / 24.0 - 1.5).abs() < 0.35, "{up:?}");
}
#[test]
fn each_change_is_found_with_its_direction() {
    let early = found(Scene { smoke_at: 0.5, ..PLAIN });
    let o = early.iter().find(|f| f.what == "order").expect("order");
    assert!(o.film < 0.0 && o.render > 0.0, "{o:?}");
    let lean = found(Scene { turn: 0.0, ..PLAIN });
    let t = lean.iter().find(|f| f.what == "turn").expect("turn");
    assert!(t.film > 8.0 && t.render.abs() < 3.0, "{t:?}");
    let pale = found(Scene { pale: 200.0, ..PLAIN });
    let p = pale.iter().find(|f| f.what == "material brightness").expect("brightness");
    assert!((p.render - p.film - 70.0).abs() < 15.0, "{p:?}");
    assert!(
        !pale.iter().any(|f| ["turn", "start of motion", "order"].contains(&f.what)),
        "only the smoke changed: {pale:#?}"
    );
}
#[test]
fn a_clip_against_itself_has_no_differences() {
    let (a, b) = (save("same-a", &make(PLAIN)), save("same-b", &make(Scene { seed: 1, ..PLAIN })));
    let got = report::run(&ask(&a.0, &b.0)).unwrap();
    assert!(list(&got).is_empty(), "{:#}", got.value["differences"]);
    assert!(!got.pairs.is_empty());
}
/// The smoke comes a second late, at the bottom right. Cut to a part, both clips are cut: a part without the smoke holds
/// no difference, and one around it does.
#[test]
fn a_part_is_cut_from_both() {
    let (film, late) = (save("part-a", &make(PLAIN)), save("part-b", &make(Scene { smoke_at: 2.5, ..PLAIN })));
    let part = |p: [f32; 4]| list(&report::run(&Ask { part: Some(p), ..ask(&late.0, &film.0) }).unwrap());
    let (left, right) = (part([0.0, 0.0, 0.5, 1.0]), part([0.5, 0.4, 0.5, 0.6]));
    assert!(left.is_empty(), "{left:#?}");
    assert!(!right.is_empty());
}
/// Blotches that are new in every frame, at the bottom right only, shimmer. Twice the speed does not.
#[test]
fn shimmer_is_told_from_motion() {
    let clip = |noisy: f32, speed: usize| {
        let mut frames = make(Scene { n: 72 * speed, ..PLAIN });
        frames = frames.into_iter().step_by(speed).collect();
        for (k, f) in frames.iter_mut().enumerate() {
            for i in 0..W * H {
                let (x, y) = (i % W, i / W);
                if x > W / 2 && y > H / 2 {
                    let d = noisy * (smooth(x as f32 / 4.0, y as f32 / 4.0, 5000 + k as u32) - 0.5);
                    f[i * 3..i * 3 + 3].iter_mut().for_each(|c| *c = (*c as f32 + d).clamp(0.0, 255.0) as u8);
                }
            }
        }
        let big = Clip { w: W, h: H, fps: 24.0, frames };
        let small = big.half();
        Study::new(&big, &small, &vec![vec![true; small.w * small.h]; 72], &[])
    };
    let (film, noisy, fast) = (clip(0.0, 1), clip(16.0, 1), clip(0.0, 2));
    let told = |r: &Study| {
        let all = report::findings(&film, r, &film, (W as f32, H as f32));
        all.into_iter().find(|f| f.what == "shimmer" && f.size >= 1.0)
    };
    let f = told(&noisy).expect("shimmer");
    assert!(f.render > f.film + 1.0 && f.area.is_some_and(|a| a[0] >= 0.5 && a[1] >= 0.4), "{f:?}");
    assert!(told(&fast).is_none(), "{:?}", told(&fast));
}
#[test]
fn the_start_is_found_and_a_pan_is_taken_out() {
    let film = make(Scene { pan: 6.0, ..PLAIN });
    let render = make(Scene { move_at: 0.5, smoke_at: 1.0, n: 48, ..PLAIN });
    let (a, b) = (save("late-a", &render), save("late-b", &film));
    let got = report::run(&Ask { start: None, ..ask(&a.0, &b.0) }).unwrap();
    let at = got.value["lined_up"]["best_start_s"].as_f64().unwrap();
    assert!((at - 0.5).abs() < 0.13, "found {at}");
    let alone = alone::run(&alone::Ask {
        footage: b.0.clone(),
        start: None,
        seconds: None,
        crop: None,
        still: None,
        regions: vec![],
        fps: 24.0,
    })
    .unwrap();
    let x = alone.value["camera"]["background_shift_px"][0].as_f64().unwrap();
    assert!((x + 6.0 * 71.0 / 24.0).abs() < 2.0, "{x}");
    assert!(
        (alone.value["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["what"].as_str().unwrap().contains("starts to move"))
            .unwrap()["at_s"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 0.3
    );
}
#[test]
fn cuts_are_found_and_flashes_are_not() {
    let mut frames = make(Scene { n: 30, ..PLAIN });
    for x in &mut frames[12] {
        *x = x.saturating_add(120);
    }
    let other: Vec<Vec<u8>> = (0..30)
        .map(|k| {
            (0..H * W)
                .flat_map(|i| {
                    [(255.0 * smooth((i % W) as f32 / 60.0 + k as f32 * 0.01, (i / W) as f32 / 60.0, 77)) as u8; 3]
                })
                .collect()
        })
        .collect();
    frames.extend(other);
    assert_eq!(alone::cuts(&Clip { w: W, h: H, fps: 24.0, frames }), [30]);
}
#[test]
fn mistakes_are_explained() {
    let a = save("bad-a", &make(Scene { n: 24, ..PLAIN }));
    let code = |r: Result<report::Answer, stoked_core::Diagnostic>| {
        serde_json::to_value(r.err().expect("an error")).unwrap()["code"].as_str().unwrap().to_string()
    };
    assert_eq!(code(report::run(&ask(Path::new("/nowhere/x.mp4"), &a.0))), "NO_CLIP");
    assert_eq!(code(report::run(&Ask { crop: Some([0, 0, 900, 900]), ..ask(&a.0, &a.0) })), "BAD_CROP");
    assert_eq!(code(report::run(&Ask { start: Some(50.0), ..ask(&a.0, &a.0) })), "BAD_START");
    std::fs::remove_file(a.0.join("0010.png")).unwrap();
    assert_eq!(code(report::run(&ask(&a.0, &a.0))), "FRAMES_MISSING");
}
/// Clouds that fill the upper half drift; the lower half stands still.
fn drifting(right: f32, down: f32) -> Study {
    let frames = (0..48)
        .map(|k| {
            let t = k as f32 / 24.0;
            let mut f = vec![];
            for y in 0..H {
                for x in 0..W {
                    let (x, y) = (x as f32, y as f32);
                    let c = if y < 120.0 {
                        40.0 + 150.0 * smooth((x - right * t) / 13.0 + 90.0, (y - down * t) / 13.0 + 90.0, 3)
                    } else {
                        60.0 + 90.0 * smooth(x / 7.0, y / 7.0, 5)
                    };
                    f.extend([(c + 3.0 * hash(x as i32, y as i32, 900 + k)) as u8; 3]);
                }
            }
            f
        })
        .collect();
    let big = Clip { w: W, h: H, fps: 24.0, frames };
    let small = big.half();
    Study::new(&big, &small, &vec![vec![true; small.w * small.h]; 48], &[])
}
#[test]
fn streaming_is_measured_and_a_wrong_direction_is_named() {
    let (film, render) = (drifting(-40.0, -10.0), drifting(0.0, -40.0));
    let s = film.streams[2].unwrap();
    assert!((s.right * W as f32 + 40.0).abs() < 4.0 && (s.down * H as f32 + 10.0).abs() < 4.0, "{s:?}");
    assert!(film.streams[22].is_none(), "scenery does not stream");
    let list = report::findings(&film, &render, &drifting(-40.0, -10.0), (W as f32, H as f32));
    let f = list.iter().find(|f| f.what == "streaming").unwrap();
    assert!(f.size > 1.0 && f.say.contains("left") && f.say.contains("render"), "{}", f.say);
    let list = report::findings(&film, &drifting(-42.0, -10.0), &film, (W as f32, H as f32));
    assert!(
        !list.iter().any(|f| f.what == "streaming" && f.size >= 1.0),
        "{:?}",
        list.iter().map(|f| &f.say).collect::<Vec<_>>()
    );
}

/// A soft white cloud with lumps rolls to the right over a hillside, on grainy film. `behind`: brightness of the
/// scenery right of the middle; `shade`: rows of even shadow under it.
fn rolling(speed: f32, behind: f32, shade: f32, grain: f32) -> stoked_measure::outline::Outline {
    let frames = (0..72)
        .map(|k| {
            let t = k as f32 / 24.0;
            let mut f = Vec::with_capacity(W * H * 3);
            for y in 0..H {
                for x in 0..W {
                    let (px, py) = (x as f32, y as f32);
                    let mut c = if px > 160.0 { behind } else { 70.0 } + 8.0 * smooth(px / 9.0, py / 9.0, 5);
                    let (from, to) = (40.0, 60.0 + speed * t);
                    if px > from && px < to && py > 170.0 && py < 170.0 + shade {
                        c *= 0.5;
                    }
                    // Rounded at the front, soft over 8 pixels.
                    let inside = (px - from).min(to - px).min(py - 90.0).min(170.0 - py)
                        + 6.0 * (smooth(px / 12.0, py / 12.0 + t, 8) - 0.5);
                    let a = (inside / 8.0 + 0.5).clamp(0.0, 1.0);
                    c = c * (1.0 - a)
                        + a * (195.0 + 60.0 * (smooth((px - speed * t) / 10.0 + 50.0, py / 10.0, 9) - 0.5));
                    c += grain
                        * (hash(x as i32, y as i32, 3000 + k as u32) + hash(x as i32, y as i32, 5000 + k as u32) - 1.0);
                    f.extend([c.clamp(0.0, 255.0) as u8; 3]);
                }
            }
            f
        })
        .collect();
    let small = Clip { w: W, h: H, fps: 24.0, frames }.half();
    stoked_measure::outline::of(&small, &vec![vec![true; small.w * small.h]; 72], None)
}
/// 960 x 540, brightness along the way from one side given by `at`, with grain.
fn picture(from: stoked_measure::rim::From, at: impl Fn(f32) -> f32) -> stoked_measure::clip::Still {
    use stoked_measure::rim::From;
    let (w, h) = (960usize, 540usize);
    stoked_measure::clip::Still {
        w,
        h,
        rgb: (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let a = at(match from {
                    From::Top => y,
                    From::Bottom => h - 1 - y,
                    From::Left => x,
                    From::Right => w - 1 - x,
                } as f32);
                let grain = 12.0 * (hash(x as i32, y as i32, 3) - 0.5);
                [90.0, 120.0, 160.0].map(|c| (c + a + grain) as u8)
            })
            .collect(),
    }
}
#[test]
fn the_width_of_a_rim_is_measured_from_every_side() {
    use stoked_measure::rim::{self, From};
    // Pictures are half of 1080 lines high, so 5 to 75 pixels stand for 10 to 150.
    for from in [From::Top, From::Bottom, From::Left, From::Right] {
        let half = if matches!(from, From::Top | From::Bottom) { 270.0 } else { 480.0 };
        for wide in [5.0f32, 10.0, 20.0, 42.0, 50.0, 75.0] {
            if wide > 50.0 && half < 300.0 {
                continue;
            } // these pictures are not high enough for flat sides
            let r = rim::of(
                &picture(from, |at| 60.0 * ((at - half) / (wide / 0.6) + 0.5).clamp(0.0, 1.0)),
                [0.0, 0.0, 1.0, 1.0],
                from,
            );
            let got = r.width(0.5).unwrap_or_else(|| panic!("{from:?} {wide}: {} of {}", r.lines.len(), r.tried));
            assert!((got - wide).abs() <= 2.0 + 0.06 * wide, "{from:?}: {got} for {wide}");
        }
    }
}
#[test]
fn a_long_ramp_has_no_rim() {
    use stoked_measure::rim::{self, From};
    for (long, up) in [(960.0f32, 90.0), (960.0, 60.0), (700.0, 90.0), (400.0, 90.0)] {
        let r = rim::of(&picture(From::Left, |at| up * (at / long).min(1.0)), [0.0, 0.0, 1.0, 1.0], From::Left);
        assert!(
            r.width(0.5).is_none(),
            "a ramp over {long} pixels: {:?}, {} of {}",
            r.width(0.5),
            r.lines.len(),
            r.tried
        );
        assert!(r.long * 2 > r.tried, "a ramp over {long} is seen as one: {} of {}", r.long, r.tried);
    }
    // 200 pixels at 1080 lines is at the limit: right or not told, never short.
    let r = rim::of(
        &picture(From::Left, |at| 60.0 * ((at - 480.0) / (100.0 / 0.6) + 0.5).clamp(0.0, 1.0)),
        [0.0, 0.0, 1.0, 1.0],
        From::Left,
    );
    assert!(r.width(0.5).is_none_or(|w| w > 85.0), "{:?}", r.width(0.5));
    let r = rim::of(&picture(From::Top, |_| 0.0), [0.0, 0.0, 1.0, 1.0], From::Top);
    assert!(r.lines.is_empty() && r.long == 0);
}
#[test]
fn a_soft_cloud_is_outlined_through_grain() {
    use stoked_measure::{outline::Doubt, report::outlines};
    let (a, worn) = (rolling(60.0, 70.0, 0.0, 40.0), rolling(60.0, 70.0, 0.0, 60.0));
    for k in [36, 60] {
        let e = a.ends[k];
        assert!(e.iter().skip(1).all(|e| e.known()), "{k} {e:?}");
        for (i, want) in [(1, (60.0 + 60.0 * k as f32 / 24.0) / 320.0), (2, 90.0 / 240.0), (3, 170.0 / 240.0)] {
            assert!((e[i].at - want).abs() < 0.045, "{k} end {i}: {} for {want}", e[i].at);
        }
    }
    let off = |r| {
        outlines(&a, &r, &worn, 24.0)
            .into_iter()
            .filter(|f| f.size >= 1.0 && (f.film - f.render).abs() > 2.0 * f.noise)
            .collect::<Vec<_>>()
    };
    assert!(off(rolling(60.0, 70.0, 0.0, 0.0)).is_empty(), "grain alone is no difference");
    let slow = off(rolling(35.0, 70.0, 0.0, 0.0));
    assert!(
        slow.len() == 1 && slow[0].place == "right of the cloud" && slow[0].render < slow[0].film - 10.0,
        "{slow:?}"
    );
    // Over snow of its own brightness the front cannot be told, and it says so; the top still can.
    let snow = rolling(60.0, 193.0, 0.0, 40.0);
    assert!(snow.ends[60][1].doubt == Doubt::LikeScenery && snow.ends[60][2].known(), "{:?}", snow.ends[60]);
    assert!(snow.doubts(1).unwrap().1 > 0.3);
    // An even shadow under the cloud is not taken for its foot.
    let shaded = rolling(60.0, 70.0, 40.0, 10.0);
    assert!(shaded.ends[60][3].doubt == Doubt::MaybeShadow, "{:?}", shaded.ends[60]);
}
