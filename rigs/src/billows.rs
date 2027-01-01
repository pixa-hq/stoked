//! What a cloud's surface looks like, in numbers: whether a heavy cloud runs out as crinkled sheets or stacks up as
//! smooth balls. One small shot without a set: snow-laden air, heavier than clean air, pours into a box over flat
//! ground.
use crate::{
    gas::{Effect, Run},
    steps::Made,
};
use stoked_core::math::Same;
use stoked_core::scene::Scene;
use stoked_sim::gas::Grid;

const FRONT: &str = include_str!("billows.metal");

/// The surface where a cloud of this density turns opaque, seen from above and from ahead: meters from the ground and
/// from the far end.
struct Surface {
    n: [usize; 2],
    cell: f64,
    far: Vec<f32>,
}
impl Surface {
    /// `axis` 2: from above. 0: from the +x end.
    fn new(g: &Grid, density: impl Fn(usize) -> f32, axis: usize) -> Self {
        let (a, b) = if axis == 2 { (0, 1) } else { (1, 2) };
        let n = [g.n[a], g.n[b]];
        let far = (0..n[0] * n[1])
            .map(|i| {
                let (mut depth, mut c) = (0.0, [0; 3]);
                (c[a], c[b]) = (i % n[0], i / n[0]);
                for k in (0..g.n[axis]).rev() {
                    c[axis] = k;
                    let d = density(g.at(c)) * g.h as f32;
                    if depth + d >= 1.0 {
                        return (k as f32 + (1.0 - (1.0 - depth) / d)) * g.h as f32;
                    }
                    depth += d;
                }
                0.0
            })
            .collect();
        Self { n, cell: g.h, far }
    }
    /// Averages over a square `r` cells to each side, counting only where there is cloud.
    fn soft(&self, r: usize) -> Vec<f32> {
        let (w, h) = (self.n[0], self.n[1]);
        let mut t = vec![[0f64; 2]; (w + 1) * (h + 1)];
        for y in 0..h {
            for x in 0..w {
                let v = self.far[y * w + x] as f64;
                for k in 0..2 {
                    let one = if v > 0.0 { [v, 1.0][k] } else { 0.0 };
                    t[(y + 1) * (w + 1) + x + 1][k] =
                        one + t[y * (w + 1) + x + 1][k] + t[(y + 1) * (w + 1) + x][k] - t[y * (w + 1) + x][k];
                }
            }
        }
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let (a, b, c, d) = (x.saturating_sub(r), (x + r + 1).min(w), y.saturating_sub(r), (y + r + 1).min(h));
                let s = |k: usize| {
                    t[d * (w + 1) + b][k] - t[c * (w + 1) + b][k] - t[d * (w + 1) + a][k] + t[c * (w + 1) + a][k]
                };
                if s(1) > 0.0 { (s(0) / s(1)) as f32 } else { 0.0 }
            })
            .collect()
    }
    /// Relief in meters of lumps about 3, 6, 12, 25 and 50 cells across: how far the surface departs, typically, from
    /// itself smoothed further. Medians, so that the few cliffs between one billow and the next do not count.
    fn relief(&self) -> [f64; 5] {
        let s: Vec<Vec<f32>> = [0, 1, 3, 6, 12, 25].map(|r| self.soft(r)).into();
        std::array::from_fn(|k| {
            let mut d: Vec<f32> =
                (0..self.far.len()).filter(|i| self.far[*i] > 0.0).map(|i| (s[k][i] - s[k + 1][i]).abs()).collect();
            if d.is_empty() {
                return 0.0;
            }
            d.sort_by(f32::total_cmp);
            d[d.len() / 2] as f64 * 1.48
        })
    }
}
/// Height that 95% of the cloud's top stays under, how far it got, and its relief from above and from ahead.
struct Billows {
    high: f64,
    reach: f64,
    top: [f64; 5],
    front: [f64; 5],
    seconds: f64,
}
impl Billows {
    /// Fine lumps against big ones, seen from above: larger is more crinkled, small is a smooth ball.
    fn crinkle(&self) -> f64 {
        let f = |x: &[f64; 5]| (x[1] + x[2]) / (x[3] + x[4]);
        0.5 * (f(&self.top) + f(&self.front))
    }
}

fn scene() -> Scene {
    serde_json::from_value(serde_json::json!({"format": "test", "fps": [24, 1], "frames": [1, 400], "ambient": [1.0, 1.0, 1.0], "materials": {}, "cameras": [], "lights": [], "objects": []})).unwrap()
}
/// Change `"key": value` in the header of the test shot.
fn changed(code: &str, change: &str) -> String {
    let mut code = code.to_string();
    for kv in change.split_whitespace() {
        let (k, v) = kv.split_once('=').unwrap();
        let at = code.find(&format!("\"{k}\":")).unwrap_or_else(|| panic!("no {k}")) + k.len() + 3;
        let end = at + code[at..].find([',', '}']).unwrap();
        code.replace_range(at..end, &format!(" {v}"));
    }
    code
}
fn play(change: &str, frames: usize, save: Option<&str>) -> Billows {
    let (scene, made, code) = (scene(), Made::default(), changed(FRONT, change));
    let header = serde_json::from_str(code.strip_prefix("/*").unwrap().split_once("*/").unwrap().0).unwrap();
    let mut run = Run::new(&scene, &made, &Effect { header, code, file: "billows".into() }).unwrap();
    let start = std::time::Instant::now();
    for _ in 1..frames {
        run.frame(false).unwrap();
    }
    let p = run.frame(true).unwrap();
    let seconds = start.elapsed().as_secs_f64() / frames as f64;
    let g = run.grid;
    let [top, front] = [2, 0].map(|a| Surface::new(&g, |i| p.cells[i][0].to_f32(), a));
    let mut tall: Vec<f32> = top.far.iter().copied().filter(|x| *x > 0.0).collect();
    tall.sort_by(f32::total_cmp);
    let reach = (0..top.far.len()).filter(|i| top.far[*i] > 0.0).map(|i| i % top.n[0]).max().unwrap_or(0) as f64 * g.h;
    if let Some(name) = save {
        for (s, v) in [("top", &top), ("front", &front)] {
            let bytes: Vec<u8> = [v.n[0] as f32, v.n[1] as f32, v.cell as f32]
                .iter()
                .chain(&v.far)
                .flat_map(|x| x.to_le_bytes())
                .collect();
            std::fs::write(format!("{name}_{s}.f32"), bytes).unwrap();
        }
    }
    Billows {
        high: tall.get(tall.len() * 95 / 100).copied().unwrap_or(0.0) as f64,
        reach,
        top: top.relief(),
        front: front.relief(),
        seconds,
    }
}

/// A heavy front comes out crinkled instead of smooth, and otherwise the same: as far, about as high, and at triple
/// strength still whole.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn billows_make_a_smooth_front_rough() {
    let [smooth, rough, most] = ["wisps=0", "wisps=0 billows=1", "wisps=0 billows=3"].map(|x| play(x, 130, None));
    println!(
        "crinkle {:.3} {:.3} {:.3}, reach {} {} {}, high {:.0} {:.0} {:.0}",
        smooth.crinkle(),
        rough.crinkle(),
        most.crinkle(),
        smooth.reach,
        rough.reach,
        most.reach,
        smooth.high,
        rough.high,
        most.high
    );
    assert!(rough.crinkle() > 1.6 * smooth.crinkle());
    assert!((rough.reach / smooth.reach - 1.0).abs() < 0.12 && (rough.high / smooth.high - 1.0).abs() < 0.3);
    assert!((most.reach / smooth.reach - 1.0).abs() < 0.35 && most.high < 1.5 * smooth.high);
}
/// Smoke drifting along with the wind slides past nothing, so nothing stirs it.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn wind_alone_makes_no_billows() {
    let code = FRONT.split_once("*/").unwrap().0.to_string() + "*/ void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.05) g.smoke = ball(at.p, float3(100, 96, 64), 40); }
        void push(thread float3 &v, Gas g, Point at, constant Params &P) { v = at.time < 0.05 ? float3(20, 0, 0) : v; } void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }";
    let flow = |billows: &str| {
        let code = changed(&code, billows)
            .replace("[true, true, false,", "[true, true, true,")
            .replace("false, false, true]", "true, true, true]");
        let header = serde_json::from_str(code.strip_prefix("/*").unwrap().split_once("*/").unwrap().0).unwrap();
        let (scene, made) = (scene(), Made::default());
        let mut run = Run::new(&scene, &made, &Effect { header, code, file: "wind".into() }).unwrap();
        for _ in 0..48 {
            run.frame(false).unwrap();
        }
        run.wind()
    };
    let ((g, still), (_, stirred)) = (flow("billows=0"), flow("billows=1"));
    // The smoke has reached x = 140 by now.
    let worst = (0..g.cells())
        .filter(|i| (g.center(g.cell(*i)) - stoked_core::DVec3::new(140.0, 96.0, 64.0)).length() < 40.0)
        .map(|i| (0..3).map(|a| (stirred[i][a] - still[i][a]).powi_(2)).sum::<f32>().sqrt())
        .fold(0.0, f32::max);
    println!("off by at most {worst} m/s");
    assert!(worst < 0.5);
}
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn billows_too_fine_and_churn_that_cannot_work_are_refused() {
    let file = std::env::temp_dir().join(format!("stoked-billows-{}.metal", std::process::id()));
    let load = |change: &str| {
        std::fs::write(&file, changed(FRONT, change)).unwrap();
        let e = Effect::load(&file);
        std::fs::remove_file(&file).unwrap();
        e.map(|_| ()).map_err(|e| e.message)
    };
    assert!(load("billows=1").is_ok() && load("billow_size=0").is_ok());
    let e = load("billows=1 billow_size=10").unwrap_err();
    assert!(e.contains("18 or more"), "{e}");
    assert!(load("billows=7").unwrap_err().contains("0"));
    assert!(load("wisps=0 churn=1").is_ok());
    assert!(load("churn=1").unwrap_err().contains("wisps"));
    assert!(load("wisps=0 churn=1 ratio=1").unwrap_err().contains("ratio"));
    assert!(load("wisps=0 churn=4").unwrap_err().contains("3"));
}

/// `BILLOWS="name: key=value key=value; name: ..." cargo test --release -p stoked-rigs table_of_billows -- --ignored
/// --nocapture` changes one thing at a time and prints what it does to the surface. `BILLOWS_OUT` saves the surfaces.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore]
fn table_of_billows() {
    let list = std::env::var("BILLOWS").unwrap_or("as it is:".into());
    let out = std::env::var("BILLOWS_OUT").ok();
    let frames = std::env::var("BILLOWS_FRAMES").ok().map_or(168, |x| x.parse().unwrap());
    println!(
        "{:<26}{:>6}{:>7}{:>9}   relief from above, m: 3 6 12 25 50 cells   from ahead                        ms/frame",
        "", "high", "reach", "crinkle"
    );
    for one in list.split(';').filter(|x| !x.trim().is_empty()) {
        let (name, change) = one.split_once(':').unwrap();
        let b = play(change, frames, out.as_ref().map(|o| format!("{o}/{}", name.trim().replace(' ', "_"))).as_deref());
        let row = |x: &[f64; 5]| x.map(|x| format!("{x:6.2}")).join("");
        println!(
            "{:<26}{:6.0}{:7.0}{:9.3}   {}          {}   {:6.0}",
            name.trim(),
            b.high,
            b.reach,
            b.crinkle(),
            row(&b.top),
            row(&b.front),
            b.seconds * 1e3
        );
    }
}
