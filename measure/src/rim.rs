//! How softly a cloud ends: the width of its rim in one picture, for holding a render against film.
use crate::clip::Still;

/// The side from which a line comes to the cloud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum From {
    Top,
    Left,
    Right,
    Bottom,
}

/// One line across the rim: the pixels at which 20% and 80% of the way from background to cloud are reached (in the
/// whole picture), how far they are apart, and how far apart the two colors are, of 255.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub start: (f32, f32),
    pub end: (f32, f32),
    pub width: f32,
    pub step: f32,
}

/// `tried` lines; on `long` of them brightness changes, but nowhere with a flat side before and after: a ramp longer
/// than the line can show, or shading of the cloud. No width can be told there, and none is given.
#[derive(Clone, Debug)]
pub struct Rim {
    pub lines: Vec<Line>,
    pub tried: usize,
    pub long: usize,
}
impl Rim {
    /// The value a share `q` of the lines stays below. None if fewer than half of the lines have an edge: the few would
    /// speak for the rest.
    pub fn width(&self, q: f32) -> Option<f32> {
        let mut w: Vec<f32> = self.lines.iter().map(|l| l.width).collect();
        w.sort_by(f32::total_cmp);
        (w.len() * 2 >= self.tried && !w.is_empty()).then(|| w[((w.len() - 1) as f32 * q).round() as usize])
    }
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// How far a line drifts from one end to the other: least squares.
fn drift(v: &[f32]) -> f32 {
    let (n, m) = (v.len() as f32, v.iter().sum::<f32>() / v.len() as f32);
    let (mut a, mut b) = (0.0, 0.0);
    for (i, y) in v.iter().enumerate() {
        let x = i as f32 - (n - 1.0) / 2.0;
        a += x * (y - m);
        b += x * x;
    }
    a / b * n
}

/// Follows lines from outside into the cloud within `area` (x, y, w, h, shares of the picture). An edge is a place with
/// an even color on both sides. The sides are looked for close by first, then farther and farther out, to 360 pixels
/// (at 1080 lines; other sizes in proportion), until both are flat to an eighth of the step between them. Colors must
/// be 18 of 255 apart. Told reliably: widths of 10 to 150 pixels.
pub fn of(p: &Still, area: [f32; 4], from: From) -> Rim {
    let k = p.h as f32 / 1080.0;
    let n = |v: f32| ((v * k).round() as usize).max(1);
    let (x0, y0) = ((area[0] * p.w as f32) as usize, (area[1] * p.h as f32) as usize);
    let (w, h) = (((area[2] * p.w as f32) as usize).min(p.w - x0), ((area[3] * p.h as f32) as usize).min(p.h - y0));
    let down = matches!(from, From::Top | From::Bottom);
    let (long, wide) = if down { (h, w) } else { (w, h) };
    let place = |i: usize, across: usize| match from {
        From::Top => (x0 + across, y0 + i),
        From::Bottom => (x0 + across, y0 + h - 1 - i),
        From::Left => (x0 + i, y0 + across),
        From::Right => (x0 + w - 1 - i, y0 + across),
    };
    let mut rim = Rim { lines: vec![], tried: 0, long: 0 };
    let (aside, along) = (n(4.0) as i32, n(2.0) as i32);
    for across in (0..wide).step_by(n(8.0)) {
        rim.tried += 1;
        // Evened out over 9 pixels aside and 5 along, so that grain does not count.
        let raw: Vec<[f32; 3]> = (0..long)
            .map(|i| {
                let (x, y) = place(i, across);
                let mut sum = [0.0f32; 3];
                for s in -aside..=aside {
                    let (x, y) = if down {
                        ((x as i32 + s).clamp(0, p.w as i32 - 1) as usize, y)
                    } else {
                        (x, (y as i32 + s).clamp(0, p.h as i32 - 1) as usize)
                    };
                    for c in 0..3 {
                        sum[c] += p.rgb[(y * p.w + x) * 3 + c] as f32;
                    }
                }
                sum.map(|v| v / (2 * aside + 1) as f32)
            })
            .collect();
        let line: Vec<[f32; 3]> = (0..long as i32)
            .map(|i| {
                std::array::from_fn(|c| {
                    (-along..=along).map(|d| raw[(i + d).clamp(0, long as i32 - 1) as usize][c]).sum::<f32>()
                        / (2 * along + 1) as f32
                })
            })
            .collect();
        let middle = |r: std::ops::Range<usize>| -> [f32; 3] {
            std::array::from_fn(|c| median(&mut line[r.clone()].iter().map(|v| v[c]).collect::<Vec<_>>()))
        };
        let (mut changes, mut found) = (false, None);
        for far in [0.25f32, 0.5, 1.0, 2.0, 4.0] {
            let (gap, side) = (n(40.0 * far), n(50.0 * far).max(5));
            let reach = gap + side;
            if long < 2 * reach + 4 {
                break;
            }
            for at in (reach..long - reach).step_by(n(4.0 * far)) {
                let (out, cloud) = (middle(at - reach..at - gap), middle(at + gap..at + reach));
                let d: [f32; 3] = std::array::from_fn(|c| cloud[c] - out[c]);
                let step2 = d.iter().map(|v| v * v).sum::<f32>();
                if step2 < 18.0 * 18.0 {
                    continue;
                }
                changes = true;
                // Share of the way from one color to the other.
                let way: Vec<f32> = line[at - reach..at + reach]
                    .iter()
                    .map(|v| (0..3).map(|c| (v[c] - out[c]) * d[c]).sum::<f32>() / step2)
                    .collect();
                if drift(&way[..side]).abs() > 0.12 || drift(&way[way.len() - side..]).abs() > 0.12 {
                    continue;
                }
                let Some(hi) = way.iter().position(|v| *v >= 0.8) else { continue };
                let Some(lo) = way[..hi].iter().rposition(|v| *v <= 0.2) else { continue };
                // The edge must lie between the sides, not reach into them.
                if (hi - lo) as f32 > 1.2 * gap as f32
                    || ((hi + lo) as f32 / 2.0 - reach as f32).abs() > 0.5 * gap as f32
                {
                    continue;
                }
                let point = |i: usize| {
                    let (x, y) = place(at - reach + i, across);
                    (x as f32, y as f32)
                };
                found = Some(Line { start: point(lo), end: point(hi), width: (hi - lo) as f32, step: step2.sqrt() });
                break;
            }
            if found.is_some() {
                break;
            }
        }
        match found {
            Some(l) => rim.lines.push(l),
            None if changes => rim.long += 1,
            None => {}
        }
    }
    rim
}
