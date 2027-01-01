//! Adapters: PNG, OpenUSD text layers and canonical state hashes.
use std::{fmt::Write as _, io, path::Path};
use stoked_core::{DVec3, time::Clock};
use stoked_sim::{Birth, Track};

/// Writes a picture of 8-bit red, green and blue, rows from the top.
pub fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> io::Result<()> {
    let mut e = png::Encoder::new(io::BufWriter::new(std::fs::File::create(path)?), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    e.write_header()?.write_image_data(rgb)?;
    Ok(())
}

/// Hash of everything that defines one particle's motion and light.
pub fn track_hash(t: &Track) -> String {
    let mut h = blake3::Hasher::new();
    let mut put = |x: f64| {
        h.update(&x.to_bits().to_le_bytes());
    };
    let b = &t.birth;
    for x in [
        b.time,
        b.life,
        b.radius,
        b.drag.slow,
        b.drag.fast,
        b.restitution,
        b.friction,
        b.gain,
        b.carbon,
        b.cast,
        b.heat.start,
        b.heat.peak,
        b.heat.rise,
        b.heat.burn,
        b.heat.cool,
        b.heat.wobble,
        b.tint.x,
        b.tint.y,
        b.tint.z,
    ] {
        put(x);
    }
    for s in &t.path {
        put(s.time);
        s.position.to_array().into_iter().chain(s.velocity.to_array()).for_each(&mut put);
    }
    h.finalize().to_hex()[..16].to_string()
}

fn join<T>(items: impl IntoIterator<Item = T>, f: impl Fn(&mut String, T)) -> String {
    let mut s = String::new();
    for (i, x) in items.into_iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        f(&mut s, x);
    }
    s
}
fn v3(s: &mut String, v: DVec3) {
    write!(s, "({:.6}, {:.6}, {:.6})", v.x, v.y, v.z).unwrap();
}

/// Points at each frame center and streaks across each shutter, both with stable IDs.
/// `emission` is scene-linear radiance. A streak spreads the spark's energy over its
/// tube, so a host that draws it still gets the right brightness and cast light.
pub fn usd_layer(
    name: &str,
    tracks: &[Track],
    clock: Clock,
    frames: [i32; 2],
    shutter: [f64; 2],
    radiance: impl Fn(&Birth, f64) -> DVec3,
) -> String {
    let mut ch: [String; 10] = Default::default();
    for f in frames[0]..=frames[1] {
        let t = clock.seconds(f as f64);
        let live: Vec<_> = tracks.iter().filter_map(|k| k.at(t).map(|s| (k, s))).collect();
        let glow = |k: &Track| radiance(&k.birth, t.max(k.birth.time));
        let rows = [
            join(&live, |s, (_, p)| v3(s, p.position)),
            join(&live, |s, (_, p)| v3(s, p.velocity)),
            join(&live, |s, (k, _)| write!(s, "{}", k.birth.id as i64).unwrap()),
            join(&live, |s, (k, _)| write!(s, "{:.6}", 2.0 * k.birth.radius).unwrap()),
            join(&live, |s, (k, _)| v3(s, glow(k))),
        ];
        for (c, r) in ch.iter_mut().zip(rows) {
            writeln!(c, "            {f}: [{r}],").unwrap();
        }
        let (o, c) = (clock.seconds(f as f64 + shutter[0]), clock.seconds(f as f64 + shutter[1]));
        let streaks: Vec<(&Track, Vec<DVec3>)> = tracks
            .iter()
            .filter_map(|k| {
                let (a, b) = (o.max(k.birth.time), c.min(k.death() - 1e-9));
                if a >= b {
                    return None;
                }
                let mut p = vec![k.at(a)?.position];
                p.extend(k.path.iter().filter(|s| s.time > a && s.time < b).map(|s| s.position));
                p.push(k.at(b)?.position);
                Some((k, p))
            })
            .collect();
        let rows = [
            join(streaks.iter().flat_map(|s| &s.1), |s, p| v3(s, *p)),
            join(&streaks, |s, k| write!(s, "{}", k.1.len()).unwrap()),
            join(&streaks, |s, k| write!(s, "{}", k.0.birth.id as i64).unwrap()),
            join(streaks.iter().flat_map(|k| std::iter::repeat_n(k.0, k.1.len())), |s, k| {
                write!(s, "{:.6}", 2.0 * k.birth.radius).unwrap()
            }),
            join(&streaks, |s, (k, p)| {
                let length: f64 = p.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>().max(2.0 * k.birth.radius);
                let open = (c.min(k.death()) - o.max(k.birth.time)) / (c - o).max(1e-9);
                v3(s, glow(k) * (2.0 * k.birth.radius / length * open));
            }),
        ];
        for (c, r) in ch[5..].iter_mut().zip(rows) {
            writeln!(c, "            {f}: [{r}],").unwrap();
        }
    }
    let fps = clock.fps.0 as f64 / clock.fps.1 as f64;
    let [p, v, i, w, c, cp, cn, ci, cw, cc] = ch;
    format!(
        r#"#usda 1.0
(
    defaultPrim = "{name}"
    metersPerUnit = 1
    upAxis = "Z"
    startTimeCode = {a}
    endTimeCode = {b}
    timeCodesPerSecond = {fps}
    framesPerSecond = {fps}
)

def Xform "{name}"
{{
    def Points "Particles"
    {{
        point3f[] points.timeSamples = {{
{p}        }}
        vector3f[] velocities.timeSamples = {{
{v}        }}
        int64[] ids.timeSamples = {{
{i}        }}
        float[] widths.timeSamples = {{
{w}        }}
        uniform token widthsInterpolation = "vertex"
        color3f[] primvars:emission (
            interpolation = "vertex"
        )
        color3f[] primvars:emission.timeSamples = {{
{c}        }}
    }}

    def BasisCurves "Streaks"
    {{
        uniform token type = "linear"
        point3f[] points.timeSamples = {{
{cp}        }}
        int[] curveVertexCounts.timeSamples = {{
{cn}        }}
        int64[] primvars:particle_id (
            interpolation = "uniform"
        )
        int64[] primvars:particle_id.timeSamples = {{
{ci}        }}
        float[] widths (
            interpolation = "vertex"
        )
        float[] widths.timeSamples = {{
{cw}        }}
        color3f[] primvars:emission (
            interpolation = "uniform"
        )
        color3f[] primvars:emission.timeSamples = {{
{cc}        }}
    }}
}}
"#,
        a = frames[0],
        b = frames[1]
    )
    .replace("        uniform token widthsInterpolation = \"vertex\"\n", "")
}
