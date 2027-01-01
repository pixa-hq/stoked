//! Finals in Blender. Steps hand over what they made here, one frame at a time, as meshes, points or
//! volumes; `finish` writes `final.blend`, a copy of the scene with all of it in a collection of its own
//! that plays without this tool, and renders the frames asked for. What was simulated and what was rendered is kept
//! with a mark of everything it was made from, so that a run that was stopped goes on where it stood.
use crate::{
    Res,
    blender::{program, python},
    calm::{self, Drawn},
    io_err,
    shoot::fail,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
};
use stoked_core::{
    DVec3, Diagnostic,
    progress::Progress,
    scene::{Object, Scene},
};
use stoked_render::{Image, SS, SmokeLight, SmokeLook, develop};
use stoked_rigs::steps::Look;
use stoked_sim::{detail::Picture, gas::Grid};

/// Everything per point except `points`; leave out what the surface does not have.
#[derive(Default)]
pub struct Mesh<'a> {
    pub points: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    /// Meters per second, for motion blur.
    pub velocity: &'a [[f32; 3]],
    /// Share of light reflected.
    pub color: &'a [[f32; 3]],
    /// 0 for clear water, 1 for white foam.
    pub foam: &'a [f32],
    /// How far each point has come, so that `Skin::grain` moves along with the material.
    pub drift: &'a [[f32; 3]],
    /// How many times as dense as usual: `Skin::deep` is divided by it.
    pub packed: &'a [f32],
    /// Color of what `foam` covers, where it is not plain white: silt in thin water.
    pub coat: &'a [[f32; 3]],
}
#[derive(Default)]
pub struct Points<'a> {
    pub points: &'a [[f32; 3]],
    /// Meters.
    pub radius: &'a [f32],
    pub velocity: &'a [[f32; 3]],
    pub color: &'a [[f32; 3]],
}
/// How a mesh or points look in Blender. An artist can swap the material in `final.blend`.
#[derive(Clone, Debug)]
pub struct Skin {
    /// A material of the scene to use as it is; otherwise one is made from the numbers below.
    pub material: Option<String>,
    pub roughness: f64,
    /// 1 for water and glass.
    pub transmission: f64,
    pub ior: f64,
    /// Smooth shading.
    pub smooth: bool,
    /// For a closed body that light goes through: meters over which red, green and blue fall to a third, and the color
    /// it sends back.
    pub clear: Option<[f64; 3]>,
    pub murk: [f64; 3],
    /// Fine bumps and spots, from the width of a grain to that of a lump, meters.
    pub grain: Option<[f64; 2]>,
    /// How far light goes inside before it has turned around, meters, as in snow; 0 if none gets in.
    pub deep: f64,
}
impl Default for Skin {
    fn default() -> Self {
        Self {
            material: None,
            roughness: 0.9,
            transmission: 0.0,
            ior: 1.5,
            smooth: false,
            clear: None,
            murk: [0.0; 3],
            grain: None,
            deep: 0.0,
        }
    }
}

pub struct Final {
    out: PathBuf,
    cache: PathBuf,
    tool: PathBuf,
    python: PathBuf,
    layers: BTreeMap<String, Value>,
    /// Objects of the scene that something here takes the place of.
    hide: Vec<String>,
    /// The frame each one writes.
    writers: VecDeque<(i32, Child)>,
    /// Mark of the shot, the set and this tool.
    key: String,
    /// Frames that were handed over whole. Their last files may still be with a writer.
    made: BTreeSet<i32>,
    /// Smoke drawn in each frame, and how much of it is white.
    smoke: BTreeMap<i32, [f64; 2]>,
}

/// How a final is drawn.
pub struct Draw<'a> {
    pub look: &'a Look,
    pub frames: &'a [i32],
    pub samples: usize,
    pub percent: usize,
    /// Keep every layer apart in the EXR files.
    pub layers: bool,
    /// Even out leftover noise over time. Needs the layers.
    pub calm: bool,
    /// Draw no more new frames than this, then stop: the next run goes on from there.
    pub most: usize,
    /// Build `final.blend` and its cache, and draw nothing: `draw.py` does that, anywhere.
    pub prepare: bool,
}

/// Write a file under another name first: whoever finds `path` finds it whole, whenever the run was stopped.
fn whole<T>(path: &Path, make: impl FnOnce(&Path) -> std::io::Result<T>) -> Res<T> {
    let part = path.with_extension("part");
    let done = make(&part).map_err(io_err(&part))?;
    fs::rename(&part, path).map_err(io_err(path))?;
    Ok(done)
}
fn read(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Smoke or glow up to this much per meter is left out of files. What a ray meets of it on its way through the box adds
/// up, so the limit goes down as the box grows: even along its longest side no more than this share of light is lost,
/// a third of the smallest step on a screen.
fn faint(grid: &Grid) -> f64 {
    1e-4 / (grid.h * *grid.n.iter().max().unwrap() as f64)
}
/// Corners of the box of cells that hold more smoke or glow than `least`, two cells wider, within `n`. One cell if there
/// is none.
fn filled(n: [usize; 3], cells: &[[half::f16; 4]], least: f64) -> [[usize; 3]; 2] {
    use rayon::prelude::*;
    let none = ([usize::MAX; 3], [0; 3]);
    let least = half::f16::from_f64(least);
    let (lo, hi) = cells
        .par_chunks(n[0] * n[1])
        .enumerate()
        .map(|(z, slice)| {
            slice.chunks(n[0]).enumerate().fold(none, |(mut lo, mut hi), (y, row)| {
                let some = |c: &[half::f16; 4]| c.iter().any(|x| *x > least);
                if let (Some(a), Some(b)) = (row.iter().position(some), row.iter().rposition(some)) {
                    for (k, (a, b)) in [(a, b), (y, y), (z, z)].into_iter().enumerate() {
                        lo[k] = lo[k].min(a);
                        hi[k] = hi[k].max(b + 1);
                    }
                }
                (lo, hi)
            })
        })
        .reduce(
            || none,
            |a, b| (std::array::from_fn(|k| a.0[k].min(b.0[k])), std::array::from_fn(|k| a.1[k].max(b.1[k]))),
        );
    if hi[0] == 0 {
        return [[0; 3], n.map(|x| x.min(1))];
    }
    [lo.map(|x| x.saturating_sub(2)), std::array::from_fn(|k| (hi[k] + 2).min(n[k]))]
}
/// The rows of a box of cells.
fn rows<T>(all: &[T], n: [usize; 3], [lo, hi]: [[usize; 3]; 2]) -> impl Iterator<Item = &[T]> {
    (lo[2]..hi[2]).flat_map(move |z| {
        (lo[1]..hi[1]).map(move |y| {
            let r = (z * n[1] + y) * n[0];
            &all[r + lo[0]..r + hi[0]]
        })
    })
}

/// Is it worth starting Blender again? Not if somebody stopped it, or the system for want of memory, and not if it
/// found no card to draw on or no footage.
fn worth_another_try(ended: &std::process::ExitStatus, said: &str) -> bool {
    use std::os::unix::process::ExitStatusExt;
    !matches!(ended.signal(), Some(1 | 2 | 3 | 9 | 15)) && !said.contains("NO_GPU:") && !said.contains("NO_FOOTAGE:")
}
fn wait(w: Option<Child>) -> Res<()> {
    match w.map(|w| w.wait_with_output()) {
        Some(Ok(o)) if !o.status.success() => Err(fail("write_vdb", String::from_utf8_lossy(&o.stderr))),
        Some(Err(e)) => Err(fail("write_vdb", e)),
        _ => Ok(()),
    }
}

/// Width and light of the next picture that read_exr.py sends, with `channels` numbers for each pixel.
fn light(pipe: &mut impl Read, channels: usize) -> Res<(usize, Vec<f32>)> {
    let mut head = [0u8; 8];
    pipe.read_exact(&mut head).map_err(|e| fail("read_exr", e))?;
    let [w, h] = [0, 4].map(|i| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as usize);
    let mut all = vec![0f32; w * h * channels];
    pipe.read_exact(bytemuck::cast_slice_mut(&mut all)).map_err(|e| fail("read_exr", e))?;
    Ok((w, all))
}

/// Binary PLY: x y z, then one float per named column, then triangles.
fn ply(points: &[[f32; 3]], columns: &[(&str, &[f32], usize)], triangles: &[[u32; 3]]) -> Vec<u8> {
    let mut head = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n",
        points.len()
    );
    for (names, ..) in columns {
        for n in names.split(' ') {
            head += &format!("property float {n}\n");
        }
    }
    if !triangles.is_empty() {
        head += &format!("element face {}\nproperty list uchar int vertex_indices\n", triangles.len());
    }
    let mut out = (head + "end_header\n").into_bytes();
    for (i, p) in points.iter().enumerate() {
        for x in p {
            out.extend(x.to_le_bytes());
        }
        for (_, data, n) in columns {
            for x in &data[i * n..(i + 1) * n] {
                out.extend(x.to_le_bytes());
            }
        }
    }
    for t in triangles {
        out.push(3);
        for i in t {
            out.extend(i.to_le_bytes());
        }
    }
    out
}

impl Final {
    /// `key` marks all that the effect is made from. What an earlier run with the same key made is kept, everything
    /// else in the cache goes.
    pub fn new(out: &Path, key: &str) -> Res<Self> {
        fs::create_dir_all(out).map_err(io_err(out))?;
        let out = fs::canonicalize(out).map_err(io_err(out))?;
        let cache = out.join("final.cache");
        fs::create_dir_all(&cache).map_err(io_err(&cache))?;
        let plan = cache.join("final.json");
        let old = read(&plan).filter(|p| p["key"] == key);
        let layers: BTreeMap<String, Value> =
            old.as_ref().and_then(|p| serde_json::from_value(p["layers"].clone()).ok()).unwrap_or_default();
        let hide = old.as_ref().and_then(|p| serde_json::from_value(p["hide"].clone()).ok()).unwrap_or_default();
        let smoke = old.as_ref().and_then(|p| serde_json::from_value(p["smoke"].clone()).ok()).unwrap_or_default();
        let made = old.as_ref().and_then(|p| serde_json::from_value(p["made"].clone()).ok()).unwrap_or_default();
        // Frames of another run would play along with this one.
        if old.is_none() {
            for f in fs::read_dir(&cache).map_err(io_err(&cache))?.flatten() {
                if f.path().extension().is_some_and(|e| ["ply", "vdb", "part", "json", "bin"].iter().any(|x| e == *x)) {
                    fs::remove_file(f.path()).map_err(io_err(&f.path()))?;
                }
            }
        }
        let tool = out.join("write_vdb.py");
        fs::write(&tool, include_str!("../../io/blender/write_vdb.py")).map_err(io_err(&tool))?;
        Ok(Self {
            out,
            cache,
            tool,
            python: python()?,
            layers,
            hide,
            writers: VecDeque::new(),
            made,
            smoke,
            key: key.into(),
        })
    }
    /// Frames an earlier run has simulated already.
    pub fn made(&self) -> BTreeSet<i32> {
        self.made.clone()
    }
    /// What was told about the simulation, if one came to its end.
    pub fn told(&self) -> Option<Value> {
        read(&self.cache.join("told.json"))
    }
    pub fn tell(&self, told: &Value) -> Res<()> {
        whole(&self.cache.join("told.json"), |p| fs::write(p, told.to_string()))
    }
    fn layer(&mut self, name: &str, frame: i32, about: impl FnOnce() -> Value) {
        let l = self.layers.entry(name.into()).or_insert_with(about);
        if l["frames"].is_null() {
            l["frames"] = json!([]);
        }
        let all = l["frames"].as_array_mut().unwrap();
        if !all.contains(&json!(frame)) {
            all.push(json!(frame));
        }
    }
    fn surface(
        &mut self,
        kind: &str,
        name: &str,
        frame: i32,
        skin: &Skin,
        columns: Vec<(&str, &[f32], usize)>,
        points: &[[f32; 3]],
        triangles: &[[u32; 3]],
    ) -> Res<()> {
        if let Some((n, ..)) = columns.iter().find(|(_, d, n)| d.len() != points.len() * n) {
            return Err(vec![Diagnostic::error(
                "BAD_LAYER",
                name,
                format!("frame {frame}: {n} needs one value per point"),
            )]);
        }
        self.layer(name, frame, || json!({"kind": kind, "color": columns.iter().any(|c| c.0 == "cr cg cb"), "velocity": columns.iter().any(|c| c.0 == "vx vy vz"), "material": skin.material,
            "roughness": skin.roughness, "transmission": skin.transmission, "ior": skin.ior, "smooth": skin.smooth, "clear": skin.clear, "murk": skin.murk, "foam": columns.iter().any(|c| c.0 == "foam"),
            "drift": columns.iter().any(|c| c.0 == "dx dy dz"), "packed": columns.iter().any(|c| c.0 == "packed"), "coat": columns.iter().any(|c| c.0 == "wr wg wb"), "grain": skin.grain, "deep": skin.deep}));
        let path = self.cache.join(format!("{name}.{frame:04}.ply"));
        whole(&path, |p| fs::write(p, ply(points, &columns, triangles)))
    }
    /// A surface whose points may be different ones every frame, such as water. Give every frame the same columns.
    pub fn mesh(&mut self, name: &str, frame: i32, m: &Mesh, skin: &Skin) -> Res<()> {
        let mut columns: Vec<(&str, &[f32], usize)> =
            [("vx vy vz", m.velocity), ("cr cg cb", m.color), ("dx dy dz", m.drift), ("wr wg wb", m.coat)]
                .into_iter()
                .filter(|c| !c.1.is_empty())
                .map(|(n, d)| (n, d.as_flattened(), 3))
                .collect();
        if !m.foam.is_empty() {
            columns.push(("foam", m.foam, 1));
        }
        if !m.packed.is_empty() {
            columns.push(("packed", m.packed, 1));
        }
        self.surface("mesh", name, frame, skin, columns, m.points, m.triangles)
    }
    /// Balls: grit, droplets, grains.
    pub fn points(&mut self, name: &str, frame: i32, p: &Points, skin: &Skin) -> Res<()> {
        if p.points.is_empty() {
            return Ok(());
        }
        let mut columns = vec![("radius", p.radius, 1)];
        columns.extend(
            [("vx vy vz", p.velocity), ("cr cg cb", p.color)]
                .into_iter()
                .filter(|c| !c.1.is_empty())
                .map(|(n, d)| (n, d.as_flattened(), 3)),
        );
        self.surface("points", name, frame, skin, columns, p.points, &[])
    }
    /// Smoke and fire. `fine`: the density again on a grid so many times finer. `wind`: how the air moves, meters per
    /// second, for motion blur. `look`: how much of the scattered light goes on ahead, -1 to 1, and how the smoke is
    /// lit.
    pub fn volume(
        &mut self,
        name: &str,
        frame: i32,
        grid: &Grid,
        p: &Picture,
        fine: Option<&(usize, Vec<half::f16>)>,
        wind: Option<&(Grid, Vec<[f32; 4]>)>,
        look: SmokeLook,
    ) -> Res<()> {
        let (forward, fitted) = (look.phase, look.light == SmokeLight::Fitted);
        // Most of a large box is empty air. Only the part with something in it goes on, two cells wider.
        let n = grid.n;
        let least = faint(grid);
        let [lo, hi] = filled(n, &p.cells, least);
        let (part, times) = ([0, 1, 2].map(|a| hi[a] - lo[a]), fine.map_or(1, |f| f.0));
        let grid = Grid { n: part, h: grid.h, origin: grid.origin + DVec3::from(lo.map(|x| x as f64)) * grid.h };
        let whole = [lo, hi].map(|e| e.map(|x| x * times));
        if self.writers.len() >= 6 {
            self.written()?;
        }
        let vdb = self.cache.join(format!("{name}.{frame:04}.vdb"));
        let mut w = Command::new(&self.python)
            .arg("-I")
            .arg(&self.tool)
            .arg(&vdb)
            .arg(forward.to_string())
            .arg(if fitted { "fitted" } else { "followed" })
            .args(grid.n.map(|x| x.to_string()))
            .arg(grid.h.to_string())
            .args(grid.origin.to_array().map(|x| x.to_string()))
            .arg(times.to_string())
            .arg(least.to_string())
            .args(wind.map_or(vec![], |(g, _)| {
                [g.n.map(|x| x.to_string()).as_slice(), &[g.h.to_string()], &g.origin.to_array().map(|x| x.to_string())]
                    .concat()
            }))
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| fail("write_vdb", e))?;
        let smoke = self.smoke.entry(frame).or_default();
        for (c, k) in p.cells.iter().zip(&p.color).step_by(7) {
            let (d, w) = (c[0].to_f64(), ((*k[..3].iter().min().unwrap() as f64 / 255.0 - 0.7) / 0.2).clamp(0.0, 1.0));
            // Followed smoke of any color is lit as white smoke is: by the sky there is.
            smoke[0] += d;
            smoke[1] += if fitted { d * w * w * (3.0 - 2.0 * w) } else { d };
        }
        let mut pipe = w.stdin.take().unwrap();
        // SAFETY: half floats are plain data.
        fn plain<T>(x: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), size_of_val(x)) }
        }
        let sent = rows(&p.cells, n, [lo, hi])
            .try_for_each(|r| pipe.write_all(plain(r)))
            .and_then(|_| rows(&p.color, n, [lo, hi]).try_for_each(|r| pipe.write_all(r.as_flattened())))
            .and_then(|_| {
                fine.map_or(Ok(()), |f| {
                    rows(&f.1, n.map(|x| x * times), whole).try_for_each(|r| pipe.write_all(plain(r)))
                })
            })
            .and_then(|_| wind.map_or(Ok(()), |w| pipe.write_all(plain(&w.1))));
        drop(pipe);
        if let Err(e) = sent {
            wait(Some(w))?;
            return Err(fail("write_vdb", e));
        }
        self.writers.push_back((frame, w));
        self.layer(name, frame, || json!({"kind": "volume", "forward": forward, "followed": !fitted}));
        Ok(())
    }
    /// Rigid pieces that replaced objects of the scene: `before` holds the paths there were. One mesh for all of them,
    /// and a table of poses that Blender looks the pieces up in.
    pub fn pieces(&mut self, before: &[String], scene: &Scene) -> Res<()> {
        let (old, new): (HashSet<&str>, HashSet<&str>) =
            (before.iter().map(|s| s.as_str()).collect(), scene.objects.iter().map(|o| o.path.as_str()).collect());
        self.hide = before.iter().filter(|p| !new.contains(p.as_str())).cloned().collect();
        let fresh: Vec<&Object> =
            scene.objects.iter().filter(|o| !old.contains(o.path.as_str()) && o.shapes.is_empty()).collect();
        if fresh.is_empty() {
            return Ok(());
        }
        let mut names: Vec<&str> = vec![];
        let mut slot: HashMap<&str, u32> = HashMap::new();
        let (mut points, mut triangles, mut owner, mut color, mut material) = (vec![], vec![], vec![], vec![], vec![]);
        // Each piece turns about its own middle. About the origin of the scene, a piece far from it would swing out
        // between frames.
        let middle: Vec<DVec3> =
            fresh.iter().map(|o| o.points.iter().sum::<DVec3>() / o.points.len().max(1) as f64).collect();
        for (k, o) in fresh.iter().enumerate() {
            let base = points.len() as u32;
            points.extend(o.points.iter().map(|&p| (p - middle[k]).as_vec3().to_array()));
            triangles.extend(o.triangles.iter().map(|t| t.map(|i| i + base)));
            owner.resize(points.len(), k as u32);
            if o.colors.is_empty() {
                color.resize(points.len(), [1f32; 3]);
            } else {
                color.extend(&o.colors);
            }
            let m = *slot.entry(&o.material).or_insert_with(|| {
                names.push(&o.material);
                names.len() as u32 - 1
            });
            material.resize(triangles.len(), m);
        }
        let count = fresh.iter().map(|o| o.poses.len()).max().unwrap();
        let mut out: Vec<u8> = vec![];
        for x in points.as_flattened() {
            out.extend(x.to_le_bytes());
        }
        for x in triangles.as_flattened().iter().chain(&owner) {
            out.extend(x.to_le_bytes());
        }
        for x in color.as_flattened() {
            out.extend(x.to_le_bytes());
        }
        for x in &material {
            out.extend(x.to_le_bytes());
        }
        let pose = |o: &Object, f: usize| o.poses[f.min(o.poses.len() - 1)];
        for f in 0..count {
            for (o, &m) in fresh.iter().zip(&middle) {
                let at = pose(o, f);
                for x in (at.p + at.q * m).as_vec3().to_array() {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        for f in 0..count {
            for o in &fresh {
                let q = pose(o, f).q.as_quat();
                for x in [q.w, q.x, q.y, q.z] {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        let path = self.cache.join("pieces.bin");
        whole(&path, |p| fs::write(p, out))?;
        self.layers.insert("pieces".into(), json!({"kind": "pieces", "pieces": fresh.len(), "points": points.len(), "triangles": triangles.len(), "poses": count, "start": scene.frames[0], "materials": names}));
        Ok(())
    }
    /// Things that bend: cloth, rope, soft solids. One that still has all its points keeps its own mesh and materials
    /// in Blender, only moved; one that was torn or made finer takes its material and the color of its points along,
    /// but no images.
    pub fn bent(&mut self, before: &[String], scene: &Scene, wanted: &BTreeSet<i32>) -> Res<()> {
        let step =
            stoked_core::time::Clock { fps: scene.fps, start: scene.frames[0] }.seconds(scene.frames[0] as f64 + 1.0);
        for (k, o) in scene.objects.iter().enumerate().filter(|(_, o)| !o.shapes.is_empty()) {
            let name = format!("{}-{k}", o.path.rsplit('/').next().unwrap());
            let old = before.contains(&o.path);
            if old {
                self.hide.push(o.path.clone());
            }
            let color = if o.colors.is_empty() { vec![[1.0; 3]; o.points.len()] } else { o.colors.clone() };
            for &f in wanted {
                let last = o.shapes.len() - 1;
                let i = ((f - scene.frames[0]).max(0) as usize).min(last);
                let (a, b) = (i.saturating_sub(1), (i + 1).min(last));
                let velocity: Vec<[f32; 3]> = o.shapes[a]
                    .iter()
                    .zip(&o.shapes[b])
                    .map(|(p, q)| std::array::from_fn(|c| (q[c] - p[c]) / ((b - a).max(1) as f64 * step) as f32))
                    .collect();
                self.mesh(
                    &name,
                    f,
                    &Mesh {
                        points: &o.shapes[i],
                        triangles: &o.triangles,
                        velocity: &velocity,
                        color: &color,
                        ..Mesh::default()
                    },
                    &Skin { material: Some(o.material.clone()), smooth: true, ..Skin::default() },
                )?;
            }
            if let Some(l) = self.layers.get_mut(&name) {
                l["count"] = json!(o.points.len());
                if old {
                    l["object"] = json!(o.path);
                }
            }
        }
        Ok(())
    }
    /// Waits for the oldest writer.
    fn written(&mut self) -> Res<()> {
        wait(self.writers.pop_front().map(|w| w.1))
    }
    /// All of this frame has been handed over. Once its files are on disk, a run that was stopped does not write them
    /// again.
    pub fn frame(&mut self, frame: i32) -> Res<()> {
        self.made.insert(frame);
        while self.writers.front_mut().is_some_and(|w| !matches!(w.1.try_wait(), Ok(None))) {
            self.written()?;
        }
        self.save()
    }
    /// All that was simulated is on disk: from here on a run that is stopped can go on without simulating again.
    pub fn close(&mut self) -> Res<()> {
        while !self.writers.is_empty() {
            self.written()?;
        }
        self.save()
    }
    fn save(&self) -> Res<()> {
        let there = |f: &i32| !self.writers.iter().any(|w| w.0 == *f);
        let made: BTreeSet<i32> = self.made.iter().copied().filter(there).collect();
        let smoke: BTreeMap<i32, [f64; 2]> =
            self.smoke.iter().filter(|s| made.contains(s.0)).map(|(f, s)| (*f, *s)).collect();
        let [all, white] = smoke.values().fold([0.0; 2], |a, s| [a[0] + s[0], a[1] + s[1]]);
        whole(&self.cache.join("final.json"), |p| {
            fs::write(p, json!({"key": self.key, "made": made, "layers": self.layers, "hide": self.hide, "smoke": smoke, "white": white / all.max(1e-9)}).to_string())
        })
    }
    /// Write `final.blend` and render the frames that are not there yet. Pictures get the same exposure, curve and film
    /// as previews; the light itself is kept in EXR files. Blender stays open from frame to frame; if it falls over, it
    /// is started again for what is left.
    pub fn finish(self, blend: &Path, d: &Draw) -> Res<Value> {
        let script = self.cache.join("final.py");
        let code = concat!(
            include_str!("../../io/blender/final.py"),
            "\n# ---- draw.py\n",
            include_str!("../../io/blender/draw.py")
        );
        for (name, text) in [
            ("final.py", include_str!("../../io/blender/final.py")),
            ("draw.py", include_str!("../../io/blender/draw.py")),
        ] {
            let at = self.cache.join(name);
            fs::write(&at, text).map_err(io_err(&at))?;
        }
        let _ = fs::remove_file(&self.tool);
        let hash = |x: &Value| blake3::hash(format!("{x}{code}").as_bytes()).to_hex()[..16].to_string();
        let shutter = if d.look.shutter > 0.0 { d.look.shutter.min(0.98) } else { 0.5 };
        let light = hash(&json!([self.key, d.samples, d.percent, d.layers, shutter]));
        let marks = self.cache.join("drawn.json");
        let mut drawn: BTreeMap<String, String> =
            read(&marks).and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
        let exr = |f: i32| self.out.join(format!("{f:04}.exr"));
        let mut told = json!({"build": null, "render": {}});
        let (mut tries, mut from) = (0, usize::MAX);
        let mut later = None;
        loop {
            let mut left: Vec<i32> = d
                .frames
                .iter()
                .copied()
                .filter(|&f| drawn.get(&f.to_string()) != Some(&light) || !exr(f).exists())
                .collect();
            // What this run will leave to the next.
            let later = *later.get_or_insert(left.len().saturating_sub(d.most));
            told["left"] = json!(later);
            left.truncate(left.len() - later);
            if left.is_empty() {
                break;
            }
            self.nothing_gone(&left)?;
            // Twice without a single new frame: it is not chance.
            if left.len() < from {
                (tries, from) = (0, left.len());
            } else {
                tries += 1;
            }
            // Moving things for other programs, once the last frame is there; only for frames in a row, or some would
            // have no file.
            let (a, b) = (d.frames.iter().min().unwrap(), d.frames.iter().max().unwrap());
            let caches = (d.layers && later == 0 && (b - a) as usize + 1 == d.frames.len()).then_some([a, b]);
            let job = self.cache.join("draw.json");
            fs::write(&job, json!({"frames": if d.prepare { vec![] } else { left.clone() }, "light": light, "samples": d.samples, "percent": d.percent, "layers": d.layers, "caches": caches, "shutter": shutter, "device": if std::env::var_os("STOKED_CPU").is_some() { "CPU" } else { "GPU" }}).to_string()).map_err(io_err(&job))?;
            // Started and waited for in this one thread, and it has to stay so: with STOKED_PARENT set, Linux ends
            // Blender when the THREAD that started it ends, not the process (PR_SET_PDEATHSIG in final.py). From a
            // thread that ends sooner, Blender would die for no visible reason.
            let mut child = Command::new(program()?)
                .arg("-b")
                .arg(blend)
                .args(["--python-exit-code", "1", "--python"])
                .arg(&script)
                .arg("--")
                .arg(&self.out)
                .env("STOKED_PARENT", std::process::id().to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::from(fs::File::create(self.cache.join("blender.err")).map_err(io_err(&self.cache))?))
                .spawn()
                .map_err(|e| fail("start", e))?;
            let mut tail: VecDeque<String> = VecDeque::new();
            let mut worry = None;
            for line in
                std::io::BufRead::lines(std::io::BufReader::new(child.stdout.take().unwrap())).map_while(Result::ok)
            {
                if let Some(v) = line.strip_prefix("STOKED ").and_then(|l| serde_json::from_str::<Value>(l).ok()) {
                    if let Some(f) = v["frame"].as_i64() {
                        drawn.insert(f.to_string(), light.clone());
                        if let Err(e) = whole(&marks, |p| fs::write(p, json!(drawn).to_string()))
                            .and_then(|_| self.develop(&[f as i32], d.look))
                        {
                            worry.get_or_insert(e);
                        }
                        eprintln!(
                            "frame {f}: {} s, {} of {} drawn",
                            v["seconds"],
                            d.frames.iter().filter(|f| drawn.get(&f.to_string()) == Some(&light)).count(),
                            d.frames.len()
                        );
                        told["render"][f.to_string()] = v["seconds"].clone();
                        if !v["parts"].is_null() {
                            told["parts"][f.to_string()] = v["parts"].clone();
                        }
                    } else if let (Some(all), Some(v)) = (told.as_object_mut(), v.as_object()) {
                        all.extend(v.clone());
                    }
                } else {
                    if line.starts_with("NOTE") {
                        eprintln!("{line}");
                    }
                    tail.push_back(line);
                    if tail.len() > 14 {
                        tail.pop_front();
                    }
                }
            }
            let ended = child.wait().map_err(|e| fail("Blender", e))?;
            if let Some(e) = worry {
                return Err(e);
            }
            if d.prepare && ended.success() {
                told["ready"] = json!(left);
                break;
            }
            if !ended.success() {
                let said = fs::read_to_string(self.cache.join("blender.err")).unwrap_or_default();
                let all = format!(
                    "{}\n{}",
                    tail.make_contiguous().join("\n"),
                    said.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
                );
                if let Some((_, gone)) = all.lines().find_map(|l| l.split_once("NO_FOOTAGE: ")) {
                    return Err(vec![Diagnostic::error("NO_FOOTAGE", blend.display().to_string(), gone)]);
                }
                if !worth_another_try(&ended, &all) {
                    return Err(fail(
                        "Blender",
                        format!(
                            "it was stopped or cannot draw here ({ended}); the same command goes on with the frames that are left\n{all}"
                        ),
                    ));
                }
                if tries >= 1 {
                    return Err(fail("script", all));
                }
                eprintln!("Blender stopped ({ended}); starting it again for the frames that are left");
            }
        }
        // Frames drawn by an earlier run: their pictures follow the look as it is now.
        let look = blake3::hash(format!("{:?}", d.look).as_bytes()).to_hex()[..16].to_string();
        let there: Vec<i32> = d
            .frames
            .iter()
            .copied()
            .filter(|&f| drawn.get(&f.to_string()) == Some(&light) && exr(f).exists())
            .collect();
        let old: Vec<i32> = there
            .iter()
            .copied()
            .filter(|&f| {
                let at = self.out.join(format!("{f:04}.png"));
                told["render"][f.to_string()].is_null() && (!at.exists() || self.look_kept(f) != look)
            })
            .collect();
        if d.calm {
            self.calmed(&there, d.look, &format!("{look} {light}"))?;
        } else {
            for part in old.chunks(16) {
                self.develop(part, d.look)?;
            }
            for &f in &there {
                self.keep_look(f, &look)?;
            }
        }
        told["kept"] = json!(there.len() - told["render"].as_object().map_or(0, |r| r.len()));
        Ok(json!({"pictures": self.out, "blend": self.out.join("final.blend"), "blender": told}))
    }
    /// Somebody may have cleared smoke files away to make room. Blender would draw such a frame without its smoke.
    fn nothing_gone(&self, frames: &[i32]) -> Res<()> {
        for (name, l) in self.layers.iter().filter(|l| l.1["kind"] == "volume") {
            for f in frames.iter().filter(|f| l["frames"].as_array().is_some_and(|a| a.contains(&json!(f)))) {
                let file = self.cache.join(format!("{name}.{f:04}.vdb"));
                if !file.exists() {
                    return Err(vec![Diagnostic::error(
                        "SMOKE_GONE",
                        file.display().to_string(),
                        format!(
                            "frame {f} still has to be drawn, and its smoke file is not there. Draw it with another --out, or delete {} to simulate and draw everything again",
                            self.cache.display()
                        ),
                    )]);
                }
            }
        }
        Ok(())
    }
    fn look_kept(&self, f: i32) -> String {
        fs::read_to_string(self.cache.join(format!("{f:04}.look"))).unwrap_or_default()
    }
    fn keep_look(&self, f: i32, look: &str) -> Res<()> {
        let at = self.cache.join(format!("{f:04}.look"));
        fs::write(&at, look).map_err(io_err(&at))
    }
    /// Pictures without shimmer: each from the light of its own frame and of those beside it, so one is made anew when
    /// more of those are there than last time.
    fn calmed(&self, there: &[i32], look: &Look, mark: &str) -> Res<()> {
        let near = |f: i32| there.iter().copied().filter(move |g| (g - f).abs() <= calm::REACH);
        let mark = |f: i32| format!("{mark} calm {:?}", near(f).collect::<Vec<_>>());
        let todo: Vec<i32> = there
            .iter()
            .copied()
            .filter(|&f| self.look_kept(f) != mark(f) || !self.out.join(format!("{f:04}.png")).exists())
            .collect();
        let needed: Vec<i32> =
            there.iter().copied().filter(|g| todo.iter().any(|f| (g - f).abs() <= calm::REACH)).collect();
        if todo.is_empty() {
            return Ok(());
        }
        let _says = Progress::new(format!("{} pictures: evening out leftover noise", todo.len()));
        let (child, mut pipe) = self.read_exr(&needed, true)?;
        let (mut coming, mut held) = (needed.iter().copied().peekable(), VecDeque::<Drawn>::new());
        let mut width = 0;
        for f in todo {
            while let Some(frame) = coming.next_if(|g| *g <= f + calm::REACH) {
                let Ok((w, light)) = light(&mut pipe, 11) else {
                    drop(pipe);
                    wait(Some(child))?;
                    return Err(fail("read_exr", format!("no light of frame {frame}")));
                };
                width = w;
                let three = |a: usize| light.chunks_exact(11).map(|p| [p[a], p[a + 1], p[a + 2]]).collect();
                let one = |a: usize| light.iter().skip(a).step_by(11).copied().collect();
                held.push_back(Drawn {
                    frame,
                    picture: three(0),
                    effect: three(3),
                    hides: one(6),
                    front: three(7),
                    covers: one(10),
                });
            }
            held.retain(|d| (d.frame - f).abs() <= calm::REACH);
            let (me, beside): (Vec<&Drawn>, Vec<&Drawn>) = held.iter().partition(|d| d.frame == f);
            let set = calm::calm(me[0], &beside, width, look.exposure.at(f) as f32);
            self.picture(f, width, set, look)?;
            self.keep_look(f, &mark(f))?;
        }
        drop(pipe);
        wait(Some(child))
    }
    /// The light in EXR files, one after the other through a pipe (`light`): the picture, or with `apart` all that
    /// `Drawn` holds.
    fn read_exr(&self, frames: &[i32], apart: bool) -> Res<(Child, ChildStdout)> {
        let tool = self.cache.join("read_exr.py");
        fs::write(&tool, include_str!("../../io/blender/read_exr.py")).map_err(io_err(&tool))?;
        let mut child = Command::new(&self.python)
            .arg("-I")
            .arg(&tool)
            .args(apart.then_some("--apart"))
            .args(frames.iter().map(|f| self.out.join(format!("{f:04}.exr"))))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| fail("read_exr", e))?;
        let pipe = child.stdout.take().unwrap();
        Ok((child, pipe))
    }
    fn picture(&self, f: i32, w: usize, set: Vec<[f32; 3]>, look: &Look) -> Res<()> {
        let h = set.len() / w;
        let image = Image { width: w, height: h, set, fx: vec![[0.0; 3]; w * h * SS * SS], depth: vec![0.0; w * h] };
        let rgb = develop(&image, &crate::shoot::response(look, f), f);
        whole(&self.out.join(format!("{f:04}.png")), |p| stoked_io::write_png(p, w, h, &rgb))
    }
    /// From the light in the EXR files to pictures.
    fn develop(&self, frames: &[i32], look: &Look) -> Res<()> {
        if frames.is_empty() {
            return Ok(());
        }
        // Drawn anew, a frame has to be calmed anew.
        for f in frames {
            let _ = fs::remove_file(self.cache.join(format!("{f:04}.look")));
        }
        let (child, mut pipe) = self.read_exr(frames, false)?;
        for &f in frames {
            // Where the pipe ends early, `wait` below knows why.
            let Ok((w, light)) = light(&mut pipe, 3) else { break };
            self.picture(f, w, light.as_chunks().0.to_vec(), look)?;
        }
        drop(pipe);
        wait(Some(child))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shoot::blender;
    use stoked_core::{DQuat, scene::Pose};

    #[test]
    fn a_column_must_fit_its_points() {
        let text = ply(&[[1.0, 2.0, 3.0]; 3], &[("radius", &[0.5; 3], 1)], &[[0, 1, 2]]);
        let head = text.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        assert_eq!(text.len() - head, 3 * 16 + 13);
        assert!(String::from_utf8_lossy(&text[..head]).contains("element face 1"));
    }

    /// Only the filled part of a box of smoke is handed on, and nothing that holds smoke is lost.
    #[test]
    fn empty_air_is_left_out() {
        let n = [7, 6, 5];
        let mut cells = vec![[half::f16::ZERO; 4]; 210];
        assert_eq!(filled(n, &cells, 1e-4), [[0; 3], [1; 3]]);
        cells[(3 * 6 + 2) * 7 + 4][0] = half::f16::ONE;
        cells[(3 * 6 + 3) * 7 + 3][2] = half::f16::ONE;
        assert_eq!(filled(n, &cells, 1e-4), [[1, 0, 1], [7, 6, 5]]);
        let ids: Vec<usize> = (0..210).collect();
        let part: Vec<usize> = rows(&ids, n, [[1, 2, 3], [3, 4, 5]]).flatten().copied().collect();
        assert_eq!(part, [141, 142, 148, 149, 183, 184, 190, 191]);
    }

    /// What is left out of a file must be invisible even when a ray meets it all the way through a large box.
    #[test]
    fn a_wide_faint_glow_is_kept() {
        let small = Grid { n: [16, 8, 8], h: 0.1, origin: DVec3::ZERO };
        let wide = Grid { n: [16, 64, 16], h: 2.0, origin: DVec3::ZERO };
        for g in [&small, &wide] {
            assert!((faint(g) * g.h * *g.n.iter().max().unwrap() as f64 - 1e-4).abs() < 1e-12);
        }
        // A twentieth of full light, from 128 m of air.
        let mut cells = vec![[half::f16::ZERO; 4]; wide.cells()];
        cells[wide.n[0] * 8 + 8][1] = half::f16::from_f64(0.05 / 128.0);
        assert_eq!(filled(wide.n, &cells, faint(&wide)), [[6, 6, 0], [11, 11, 3]]);
    }

    /// Stopped while the smoke was still being written: what is whole on disk is known to the next run, nothing else.
    #[test]
    fn smoke_written_before_a_stop_is_kept() {
        program().expect("this test needs Blender");
        let out = std::env::temp_dir().join(format!("stoked-stopped-{}", std::process::id()));
        let grid = Grid { n: [32; 3], h: 0.5, origin: DVec3::ZERO };
        let smoke = Picture {
            curds: None,
            cells: vec![[1u8, 0, 0, 0].map(Into::into); grid.cells()].into(),
            color: vec![[200; 4]; grid.cells()].into(),
            bits: vec![],
        };
        let mut hand = Final::new(&out, "one").unwrap();
        let file = |f: i32| out.join(format!("final.cache/dust.{f:04}.vdb"));
        for f in [1, 2, 3] {
            hand.volume("dust", f, &grid, &smoke, None, None, SmokeLook { phase: 0.3, light: SmokeLight::Followed })
                .unwrap();
            // The third frame is not handed over whole: more of it was to come.
            if f < 3 {
                hand.frame(f).unwrap();
            }
            while f == 1 && !file(1).exists() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        // A writer ends a moment after its file is there.
        std::thread::sleep(std::time::Duration::from_secs(1));
        hand.frame(2).unwrap();
        let next = Final::new(&out, "one").unwrap();
        assert!(next.made().contains(&1) && !next.made().contains(&3), "{:?}", next.made());
        assert!(next.made().iter().all(|f| file(*f).exists()) && next.told().is_none());
        assert_eq!(next.smoke.keys().copied().collect::<BTreeSet<_>>(), next.made());
        while !hand.writers.is_empty() {
            hand.written().unwrap();
        }
        fs::remove_dir_all(&out).unwrap();
    }

    /// Glow far too faint to see in one cell, across 128 m of air: a final shows what adds up, with haze and without.
    #[test]
    fn a_final_shows_faint_glow_with_smoke_and_without() {
        program().expect("this test needs Blender");
        let out = std::env::temp_dir().join(format!("stoked-veil-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let set = out.join("set.blend");
        blender(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend"),
            r#"
import bpy, math, sys
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); S.collection.objects.link(c); S.camera = c
c.location, c.rotation_euler, c.data.angle = (0, -1000, 0), (math.pi / 2, 0, 0), .1
c.data.clip_end = 5000
S.world = bpy.data.worlds.new("Night"); S.world.use_nodes = True
S.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
S.frame_start, S.frame_end = 1, 1
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 96, 48, 100
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"#,
            &out,
            &[set.display().to_string()],
        )
        .unwrap();
        // Haze on the left half only. Light: a twentieth of white on every ray.
        let grid = Grid { n: [64, 64, 32], h: 2.0, origin: DVec3::new(-64.0, -64.0, -32.0) };
        let (thin, light) = (0.02 / 128.0, 0.05 / 128.0);
        let cell = |i: usize| [if i % 64 < 32 { thin } else { 0.0 }, light, light, light].map(half::f16::from_f64);
        let veil = Picture {
            curds: None,
            cells: (0..grid.cells()).map(cell).collect(),
            color: vec![[0, 0, 0, 0]; grid.cells()].into(),
            bits: vec![],
        };
        let mut hand = Final::new(&out, "one").unwrap();
        hand.volume("veil", 1, &grid, &veil, None, None, SmokeLook { phase: 0.0, light: SmokeLight::Followed })
            .unwrap();
        hand.frame(1).unwrap();
        hand.close().unwrap();
        let look: Look = serde_json::from_value(json!({})).unwrap();
        hand.finish(
            &set,
            &Draw {
                look: &look,
                frames: &[1],
                samples: 64,
                percent: 100,
                layers: false,
                calm: false,
                most: 9,
                prepare: false,
            },
        )
        .unwrap();
        let tool = out.join("final.cache/read_exr.py");
        let read = Command::new(python().unwrap()).arg("-I").arg(&tool).arg(out.join("0001.exr")).output().unwrap();
        let light: &[f32] = bytemuck::cast_slice(&read.stdout[8..]);
        let mean = |x: usize| {
            let part = (20..28).flat_map(|y| (x..x + 8).map(move |x| (y * 96 + x) * 3));
            part.map(|i| light[i]).sum::<f32>() / 64.0
        };
        let (hazy, clear) = (mean(28), mean(60));
        assert!((hazy - 0.05).abs() < 0.004 && (clear - 0.05).abs() < 0.004, "{hazy} with haze, {clear} without");
        fs::remove_dir_all(&out).unwrap();
    }

    /// Everything a step can hand over, through Blender and back: pieces, a surface that changes from frame to frame,
    /// balls.
    #[test]
    fn blender_shows_what_was_handed_over() {
        program().expect("this test needs Blender");
        let set = Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend");
        let mut scene = Scene::parse(include_str!("../../shots/bay12/scene.json")).unwrap();
        let out = std::env::temp_dir().join(format!("stoked-final-{}", std::process::id()));
        let before: Vec<String> = scene.objects.iter().map(|o| o.path.clone()).collect();
        // The first object breaks in two: one half turns past the half circle where a rotation changes sign, the other
        // is blown away.
        let (first, whole) = (scene.frames[0], scene.objects.remove(0));
        let n = (scene.frames[1] - first + 1) as usize;
        let far = DVec3::X * 100.0;
        let still = |p| Pose { p, q: DQuat::IDENTITY };
        for k in 0..2 {
            let poses = (0..n)
                .map(|f| {
                    if k == 0 {
                        let q = DQuat::from_rotation_z(3.0 + 0.2 * f as f64);
                        Pose { p: DVec3::X * f as f64 + far - q * far, q: if f % 2 == 1 { -q } else { q } }
                    } else {
                        still(DVec3::Z * if f == 0 { 0.0 } else { -1000.0 })
                    }
                })
                .collect();
            scene.objects.push(Object {
                path: format!("{}/{k}", whole.path),
                points: [DVec3::new(-1.0, -1.0, 0.0), DVec3::X, DVec3::Y].map(|p| p + far).to_vec(),
                triangles: vec![[0, 1, 2]],
                colors: vec![[0.5; 3]; 3],
                poses,
                ..whole.clone()
            });
        }
        let mut hand = Final::new(&out, "test").unwrap();
        hand.pieces(&before, &scene).unwrap();
        for f in [first, first + 1] {
            let m = 3 + (f - first) as usize;
            let points: Vec<[f32; 3]> = (0..m).map(|i| [i as f32, 1.0, 2.0]).collect();
            hand.mesh(
                "water",
                f,
                &Mesh {
                    points: &points,
                    triangles: &[[0, 1, 2]],
                    velocity: &vec![[0.0, 0.0, 24.0]; m],
                    color: &[],
                    foam: &vec![0.25; m],
                    coat: &vec![[0.3, 0.2, 0.1]; m],
                    ..Mesh::default()
                },
                &Skin {
                    transmission: 1.0,
                    ior: 1.33,
                    smooth: true,
                    clear: Some([1.0, 2.0, 3.0]),
                    murk: [0.1; 3],
                    ..Skin::default()
                },
            )
            .unwrap();
            hand.mesh(
                "soil",
                f,
                &Mesh {
                    points: &points,
                    triangles: &[[0, 1, 2]],
                    color: &vec![[0.2, 0.4, 0.6]; m],
                    drift: &vec![[0.5, 0.0, 3.0]; m],
                    ..Mesh::default()
                },
                &Skin { grain: Some([0.001, 0.02]), ..Skin::default() },
            )
            .unwrap();
            // Two faces of snow that touch in points of their own, which fly apart.
            hand.mesh(
                "snow",
                f,
                &Mesh {
                    points: &[
                        [0.0; 3],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ],
                    triangles: &[[0, 1, 2], [3, 4, 5]],
                    velocity: &[[0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, 9.0], [0.0; 3], [0.0; 3]],
                    packed: &[2.0; 6],
                    ..Mesh::default()
                },
                &Skin { deep: 0.002, smooth: true, ..Skin::default() },
            )
            .unwrap();
            hand.points(
                "drops",
                f,
                &Points { points: &points, radius: &vec![0.1; m], velocity: &[], color: &vec![[0.2, 0.4, 0.6]; m] },
                &Skin::default(),
            )
            .unwrap();
        }
        assert!(
            hand.points(
                "drops",
                first,
                &Points { points: &[[0.0; 3]; 2], radius: &[1.0], ..Points::default() },
                &Skin::default()
            )
            .is_err()
        );
        // Orange smoke, brighter than smoke can be: it must stay orange.
        let grid = stoked_sim::gas::Grid { n: [4; 3], h: 0.5, origin: DVec3::ZERO };
        let smoke = Picture {
            curds: None,
            cells: vec![[1u8, 0, 0, 0].map(Into::into); 64].into(),
            color: vec![[230, 178, 92, 0]; 64].into(),
            bits: vec![],
        };
        for f in [first, first + 1] {
            hand.volume("smoke", f, &grid, &smoke, None, None, SmokeLook { phase: 0.4, light: SmokeLight::Fitted })
                .unwrap();
        }
        let look: Look = serde_json::from_value(json!({})).unwrap();
        for f in [first, first + 1] {
            hand.frame(f).unwrap();
        }
        hand.close().unwrap();
        hand.finish(
            &set,
            &Draw {
                look: &look,
                frames: &[first],
                samples: 1,
                percent: 10,
                layers: false,
                calm: false,
                most: usize::MAX,
                prepare: false,
            },
        )
        .unwrap();
        assert!(out.join(format!("{first:04}.png")).exists() && out.join(format!("{first:04}.exr")).exists());
        let check = format!(
            r#"
import bpy
from mathutils import Vector, Matrix
S, home = bpy.context.scene, bpy.data.collections["Stoked"].objects
held = []  # a mesh goes away with the geometry it came from
def geo(name, f, s=0.0):
    S.frame_set(f, subframe=s)
    held.append(home[name].evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry())
    return held[-1]
def close(a, b): assert (Vector(a) - Vector(b)).length < 1e-3, (tuple(a), tuple(b))
F = {first}
assert bpy.data.objects["{name}"].hide_render
turn = lambda a, p: Matrix.Rotation(a, 3, "Z") @ Vector(p)
for f, s in ((0, 0), (0, .5), (1, .25), (3, .5)):
    close(geo("pieces", F + f, s).mesh.vertices[1].co, turn(3 + .2 * (f + s), (1, 0, 0)) + Vector((100 + f + s, 0, 0)))
assert abs(geo("pieces", F, .25).mesh.vertices[4].co.z) < 1e-3 and geo("pieces", F, .75).mesh.vertices[4].co.z < -900
assert len(geo("water", F).mesh.vertices) == 3 and len(geo("water", F + 1).mesh.vertices) == 4
assert abs(geo("water", F).mesh.attributes["foam"].data[0].value - .25) < 1e-5
close(geo("water", F).mesh.attributes["stoked_coat"].data[0].vector, (.3, .2, .1))
close(geo("water", F, .25).mesh.vertices[1].co, (1, 1, 2 + 24 * .25 * S.render.fps_base / S.render.fps))
close(geo("soil", F).mesh.attributes["stoked_drift"].data[0].vector, (.5, 0, 3))
soil = next(n for n in bpy.data.materials["Stoked soil"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
assert soil.inputs["Normal"].links and soil.inputs["Base Color"].links[0].from_node.inputs[0].links
assert [len(geo("snow", F, s).mesh.vertices) for s in (0, .25)] == [4, 4], "points numbered anew while the shutter is open: the blur between them draws walls"
assert S.cycles.diffuse_bounces >= 32
assert abs(geo("snow", F).mesh.attributes["stoked_packed"].data[0].value - 2) < 1e-5
drops = geo("drops", F + 1).pointcloud
assert len(drops.points) == 4 and abs(drops.attributes["radius"].data[0].value - .1) < 1e-5
close(drops.attributes["stoked_color"].data[0].vector, (.2, .4, .6))
S.frame_set(F + 1)
v = bpy.data.volumes["smoke"]
assert v.grids.load() and {{g.name for g in v.grids}} >= {{"density", "color"}}, v.grids.error_message
import openvdb
r, g, b = openvdb.read(v.grids.frame_filepath, "color").getConstAccessor().getValue((1, 1, 1))
assert .97 > r > g + .1 > b + .3, (r, g, b)
assert openvdb.read(v.grids.frame_filepath, "color").getConstAccessor().getValue((-1, 1, 1))[0] > .9, "black edge"
assert geo("water", F + 5).mesh is None or not len(geo("water", F + 5).mesh.vertices)
"#,
            name = whole.path.rsplit('/').next().unwrap()
        );
        blender(&out.join("final.blend"), &check, &out, &[]).unwrap();
        fs::remove_dir_all(&out).unwrap();
    }

    /// A set was moved together with its footage: the final finds the footage below the set, as previews do. If it is
    /// gone, that is an error; Blender alone would draw it pink.
    #[test]
    fn footage_that_moved_is_found_and_footage_that_is_gone_is_an_error() {
        program().expect("this test needs Blender");
        let home = std::env::temp_dir().join(format!("stoked-moved-{}", std::process::id()));
        let (out, set) = (home.join("out"), home.join("set/set.blend"));
        fs::create_dir_all(home.join("set/match")).unwrap();
        fs::create_dir_all(&out).unwrap();
        blender(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend"), r#"import bpy, os, sys
at = sys.argv[sys.argv.index("--") + 1]
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
i = bpy.data.images.new("plate", 8, 8); i.filepath_raw, i.file_format = os.path.join(os.path.dirname(at), "match", "plate.png"), "PNG"; i.save()
i.filepath = "/gone/shots/match/plate.png"
m = bpy.data.materials.new("Footage"); m.use_nodes = True; m["stoked_plate"] = 1
t = m.node_tree; t.nodes.clear()
seen, glow, end = t.nodes.new("ShaderNodeTexImage"), t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeOutputMaterial")
seen.image = i; t.links.new(seen.outputs[0], glow.inputs["Color"]); t.links.new(glow.outputs[0], end.inputs["Surface"])
me = bpy.data.meshes.new("Back"); me.from_pydata([(-9, 9, -9), (9, 9, -9), (9, 9, 9), (-9, 9, 9)], [], [(0, 1, 2, 3)]); me.materials.append(m)
S.collection.objects.link(bpy.data.objects.new("Back", me))
c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); S.camera = c; S.collection.objects.link(c)
bpy.ops.wm.save_as_mainfile(filepath=at)
"#, &out, &[set.display().to_string()]).unwrap();
        let look: Look = serde_json::from_value(json!({})).unwrap();
        let prepare = || {
            let mut hand = Final::new(&out, "one").unwrap();
            hand.mesh(
                "slab",
                1,
                &Mesh {
                    points: &[[0.0, 5.0, 0.0], [1.0, 5.0, 0.0], [0.0, 5.0, 1.0]],
                    triangles: &[[0, 1, 2]],
                    velocity: &[[0.0; 3]; 3],
                    ..Mesh::default()
                },
                &Skin::default(),
            )
            .unwrap();
            hand.frame(1).unwrap();
            hand.close().unwrap();
            Final::new(&out, "one").unwrap().finish(
                &set,
                &Draw {
                    look: &look,
                    frames: &[1],
                    samples: 1,
                    percent: 100,
                    layers: false,
                    calm: false,
                    most: 9,
                    prepare: true,
                },
            )
        };
        prepare().unwrap();
        fs::remove_file(home.join("set/match/plate.png")).unwrap();
        let e = prepare().unwrap_err();
        assert!(e[0].code == "NO_FOOTAGE" && e[0].message.contains("plate.png"), "{e:?}");
        fs::remove_dir_all(&home).unwrap();
    }

    /// Dust and a glowing slab over ground that is footage: the layers add up to the picture, footage away from the
    /// effect comes through as it is, our shadow falls on it; and a run that was stopped goes on without drawing or
    /// simulating anything twice.
    #[test]
    fn layers_add_up_and_a_stopped_final_goes_on() {
        program().expect("this test needs Blender");
        let out = std::env::temp_dir().join(format!("stoked-layers-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let set = out.join("set.blend");
        blender(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend"), r#"
import bpy, math, sys
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
def add(name, data, at, turn=(0, 0, 0)):
    o = bpy.data.objects.new(name, data); S.collection.objects.link(o); o.location, o.rotation_euler = at, turn
def footage(name, kind, color, points):
    m = bpy.data.materials.new(name); m.use_nodes = True; m["stoked_plate"] = kind
    t = m.node_tree; t.nodes.clear()
    glow, end = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeOutputMaterial")
    glow.inputs["Color"].default_value = (*color, 1); t.links.new(glow.outputs[0], end.inputs["Surface"])
    me = bpy.data.meshes.new(name); me.from_pydata(points, [], [(0, 1, 2, 3)]); me.materials.append(m); add(name, me, (0, 0, 0))
footage("Ground", 2, (.3, .2, .1), [(-90, -90, 0), (90, -90, 0), (90, 90, 0), (-90, 90, 0)])
footage("Back", 1, (.1, .2, .4), [(-90, 40, -1), (90, 40, -1), (90, 40, 90), (-90, 40, 90)])
c = bpy.data.cameras.new("Camera"); S.camera = c = bpy.data.objects.new("Camera", c); S.collection.objects.link(c); c.location, c.rotation_euler = (0, -14, 5), (math.radians(75), 0, 0)
l = bpy.data.lights.new("Sun", "SUN"); l.energy = 3; add("Sun", l, (0, 0, 0), (.3, .5, 0))
S.world = w = bpy.data.worlds.new("Sky"); w.use_nodes = True
S.frame_start, S.frame_end = 1, 9
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 160, 90, 100
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"#, &out, &[set.display().to_string()]).unwrap();
        let look: Look = serde_json::from_value(json!({})).unwrap();
        let grid = stoked_sim::gas::Grid { n: [16; 3], h: 0.25, origin: DVec3::new(-4.0, -2.0, 1.0) };
        let dust = Picture {
            curds: None,
            cells: vec![[0.8, 0.05, 0.02, 0.0].map(half::f16::from_f32); 4096].into(),
            color: vec![[200, 170, 140, 0]; 4096].into(),
            bits: vec![],
        };
        let simulate = |key: &str| {
            let mut hand = Final::new(&out, key).unwrap();
            for f in [1, 2, 3] {
                // The wind blows in the second frame only.
                hand.volume(
                    "dust",
                    f,
                    &grid,
                    &dust,
                    None,
                    Some(&(
                        Grid { n: [4; 3], h: 1.0, origin: grid.origin },
                        vec![[if f == 2 { 40.0 } else { 0.0 }, 0.0, 0.0, 0.0]; 64],
                    )),
                    SmokeLook { phase: 0.2, light: SmokeLight::Followed },
                )
                .unwrap();
                let x = f as f32;
                hand.mesh(
                    "slab",
                    f,
                    &Mesh {
                        points: &[[x, 0.0, 1.0], [x + 2.0, 0.0, 1.0], [x + 2.0, 0.0, 4.0], [x, 0.0, 4.0]],
                        triangles: &[[0, 1, 2], [0, 2, 3]],
                        velocity: &[[24.0, 0.0, 0.0]; 4],
                        ..Mesh::default()
                    },
                    &Skin::default(),
                )
                .unwrap();
            }
            for f in [1, 2, 3] {
                hand.frame(f).unwrap();
            }
            hand.close().unwrap();
        };
        simulate("one");
        let draw = |key: &str, frames: &[i32], most: usize| {
            Final::new(&out, key)
                .unwrap()
                .finish(
                    &set,
                    &Draw {
                        look: &look,
                        frames,
                        samples: 32,
                        percent: 100,
                        layers: true,
                        calm: false,
                        most,
                        prepare: false,
                    },
                )
                .unwrap()["blender"]
                .clone()
        };
        let time = |f: i32| fs::metadata(out.join(format!("{f:04}.exr"))).unwrap().modified().unwrap();
        // Stopped after one frame. The next run finds all that was simulated and draws the other.
        assert_eq!(Final::new(&out, "one").unwrap().made(), [1, 2, 3].into());
        let told = draw("one", &[1, 2], 1);
        assert_eq!((&told["left"], told["render"].as_object().unwrap().len()), (&json!(1), 1), "{told}");
        assert!(!out.join("0002.png").exists());
        // Killed while it wrote: the half picture is not taken for a whole one.
        fs::write(out.join("part-0002-.exr"), b"half").unwrap();
        let first = time(1);
        let told = draw("one", &[1, 2], 9);
        assert_eq!((&told["left"], &told["kept"], time(1) == first), (&json!(0), &json!(1), true), "{told}");
        assert!(out.join("0002.png").exists());
        assert!(!fs::read_dir(&out).unwrap().flatten().any(|f| f.file_name().to_string_lossy().starts_with("part-")));
        assert!(fs::metadata(out.join("final.abc")).unwrap().len() > 1000);
        let check = out.join("check.py");
        fs::write(&check, r#"
import sys, numpy as np, OpenImageIO as oiio
def read(p):
    f, d, k = oiio.ImageInput.open(p), {}, 0
    while f.seek_subimage(k, 0):
        s = f.spec(); d |= zip(s.channelnames, np.moveaxis(f.read_image("float").reshape(s.height, s.width, -1), 2, 0)); k += 1
    return d
c, d, e = read(sys.argv[1] + "/0001.exr"), read(sys.argv[1] + "/0002.exr"), read(sys.argv[1] + "/0002.data.exr")
g = lambda n: np.stack([d[f"{n}.{c}"] for c in "RGB"], -1)
def same(a, b, most, what): assert abs(a - b).max() < most, f"{what}: {abs(a - b).max()}"
hides = d["Alpha.V"][..., None]
same(g("Effect"), g("Dust") + g("Pieces") + g("Glow"), 3e-3, "effect")
same(g("Picture"), g("Effect") + g("Sky") + g("Plate") * g("Shadow") * (1 - hides), 3e-3, "picture")
lights = sum(g(k[:-2]) for k in d if k.startswith("Light_") and k.endswith(".R"))
assert abs(lights - g("Effect") - g("Sky")).mean() < .03 * g("Effect").mean(), "lights"
assert g("Dust").max() > .1 and g("Pieces").max() > .1 and g("Glow").max() > .02
assert hides.max() > .99 and hides.min() < .001
same(g("Picture")[2, 2], np.array([.1, .2, .4]), 2e-3, "footage of the background")
assert g("Shadow")[45:].min() < .75, ("no shadow on the ground", g("Shadow").min())
edge = lambda x: abs(np.diff(x["Alpha.V"][25, 70:95])).max()
assert edge(d) < .6 * edge(c), ("moving dust is not smeared", edge(c), edge(d))
v = e["Data.Vector.X"]
assert 5 < abs(v).max() < 60, ("the slab moves a meter a frame", abs(v).max())
assert "Data.CryptoObject00.r" in e and e["Data.Depth.Z"].min() < 20
"#).unwrap();
        let said = Command::new(python().unwrap()).arg("-I").arg(&check).arg(&out).output().unwrap();
        assert!(said.status.success(), "{}", String::from_utf8_lossy(&said.stderr));
        // Calmed afterwards: the pictures change where dust stands in both frames, and nothing is drawn again. Without it
        // they are as before.
        let picture = |f: i32| fs::read(out.join(format!("{f:04}.png"))).unwrap();
        let finish = |calm: bool| {
            let d = Draw {
                look: &look,
                frames: &[1, 2],
                samples: 32,
                percent: 100,
                layers: true,
                calm,
                most: 9,
                prepare: false,
            };
            Final::new(&out, "one").unwrap().finish(&set, &d).unwrap()["blender"].clone()
        };
        let was = (picture(1), picture(2));
        let told = finish(true);
        assert!(told["kept"] == 2 && picture(1) != was.0 && picture(2) != was.1, "{told}");
        finish(false);
        assert!((picture(1), picture(2)) == was);
        // Smoke files cleared away: frames that are drawn stay, one that is not says what is missing.
        for f in [1, 3] {
            fs::remove_file(out.join(format!("final.cache/dust.{f:04}.vdb"))).unwrap();
        }
        assert_eq!(draw("one", &[1, 2], 9)["kept"], 2);
        let d = Draw {
            look: &look,
            frames: &[1, 3],
            samples: 32,
            percent: 100,
            layers: true,
            calm: false,
            most: 9,
            prepare: false,
        };
        let e = Final::new(&out, "one").unwrap().finish(&set, &d).unwrap_err();
        assert!(e[0].code == "SMOKE_GONE" && e[0].message.starts_with("frame 3"), "{e:?}");
        // Another effect: nothing old plays along, everything is drawn anew.
        simulate("two");
        let told = draw("two", &[1], 9);
        assert_eq!((&told["kept"], time(1) != first), (&json!(0), true), "{told}");
        fs::remove_dir_all(&out).unwrap();
    }

    /// The same three clouds in a preview and in a final: how much light of each color comes from the middle of each.
    fn clouds(sun: f64, colors: [[u8; 3]; 3], light: SmokeLight) -> [[[f32; 3]; 3]; 2] {
        use stoked_core::time::Clock;
        use stoked_render::{Settings, Smoke, gpu::Gpu};
        let out = std::env::temp_dir().join(format!("stoked-clouds-{}-{sun}-{light:?}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let set = out.join("set.blend");
        blender(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend"), &format!(r#"
import bpy, math, sys
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
def add(name, data, at, turn=(0, 0, 0)):
    o = bpy.data.objects.new(name, data); S.collection.objects.link(o); o.location, o.rotation_euler = at, turn
    return o
m = bpy.data.materials.new("ground"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.25, .25, .25, 1), 1
me = bpy.data.meshes.new("ground"); me.from_pydata([(-300, -300, 0), (300, -300, 0), (300, 300, 0), (-300, 300, 0)], [], [(0, 1, 2, 3)]); me.materials.append(m)
add("Ground", me, (0, 0, 0))
c = bpy.data.cameras.new("Camera"); c.angle = 2 * math.atan(.18)
S.camera = add("Camera", c, (0, -60, 5), (math.pi / 2, 0, 0))
if {sun} > 0:
    l = bpy.data.lights.new("Sun", "SUN"); l.energy, l.angle, l.color = {sun}, .01, (1, .92, .8)
    add("Sun", l, (0, 0, 0), (math.radians(50), 0, math.radians(-40)))
S.world = w = bpy.data.worlds.new("Sky"); w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.6, .7, .8, 1)
w["stoked_zenith"] = (.3, .45, .75)
S.frame_start, S.frame_end = 1, 2
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 180, 60, 100
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"#), &out, &[set.display().to_string()]).unwrap();
        let baked = crate::shoot::export(&set, &out).unwrap();
        let scene = Scene::parse(&fs::read_to_string(&baked).unwrap()).unwrap();
        // Heaps of balls 6 m wide, too thick to see through.
        let (n, h) = ([160usize, 56, 56], 0.1375);
        let grid = stoked_sim::gas::Grid { n, h, origin: DVec3::new(-11.0, -3.85, 1.15) };
        let mut seed = 7u32;
        let mut dice = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f64 / (1 << 24) as f64
        };
        let mut balls = vec![(DVec3::ZERO, 2.6)];
        for _ in 0..200 {
            let (a, z, r) = (dice() * std::f64::consts::TAU, 2.0 * dice() - 1.0, 2.4 + 0.3 * dice());
            let s = (1.0 - z * z).sqrt();
            balls.push((DVec3::new(s * a.cos(), s * a.sin(), z) * r, 0.3 + 0.55 * dice()));
        }
        let cell = |i: usize| {
            let p = grid.origin
                + (DVec3::new((i % n[0]) as f64, (i / n[0] % n[1]) as f64, (i / n[0] / n[1]) as f64) + 0.5) * h;
            let k = ((p.x + 11.0) / 22.0 * 3.0) as usize;
            let p = p - DVec3::new((k as f64 - 1.0) * 7.2, 0.0, 5.0);
            let inside = balls.iter().map(|b| b.1 - (p - b.0).length()).fold(f64::MIN, f64::max);
            (half::f16::from_f64(8.0 * ((inside + 0.1) / 0.3).clamp(0.0, 1.0)), colors[k])
        };
        let cells: Vec<_> = (0..n[0] * n[1] * n[2]).map(cell).collect();
        let zero = half::f16::ZERO;
        let look = Picture {
            curds: None,
            cells: cells.iter().map(|c| [c.0, zero, zero, zero]).collect(),
            color: cells.iter().map(|c| [c.1[0], c.1[1], c.1[2], 0]).collect(),
            bits: vec![],
        };
        let mut hand = Final::new(&out, "test").unwrap();
        hand.volume("smoke", 1, &grid, &look, None, None, SmokeLook { phase: 0.35, light }).unwrap();
        hand.frame(1).unwrap();
        hand.close().unwrap();
        hand.finish(
            &set,
            &Draw {
                look: &serde_json::from_value(json!({})).unwrap(),
                frames: &[1],
                samples: 64,
                percent: 100,
                layers: false,
                calm: false,
                most: usize::MAX,
                prepare: false,
            },
        )
        .unwrap();
        let s = Settings {
            width: 180,
            height: 60,
            samples: 16,
            shutter: [0.0; 2],
            bounces: 2,
            slices: 1,
            clamp: 4.0,
            denoise: false,
        };
        let smoke = Smoke {
            curds: None,
            grid,
            cells: look.cells,
            color: look.color,
            look: SmokeLook { phase: 0.35, light },
            bits: vec![],
        };
        let preview = Gpu::new(&scene)
            .unwrap()
            .render_smoke(&scene, Clock { fps: scene.fps, start: 1 }, &scene.cameras[0], &[], &[smoke], 1, &s)
            .unwrap()
            .0;
        let said = blender(
            &set,
            r#"
import bpy, sys
im = bpy.data.images.load(sys.argv[sys.argv.index("--") + 1]); im.colorspace_settings.name = "Linear Rec.709"
print("PIXELS", *(f"{x:.5g}" for i, x in enumerate(im.pixels[:]) if i % 4 < 3))
"#,
            &out,
            &[out.join("0001.exr").display().to_string()],
        )
        .unwrap();
        let flat: Vec<f32> = said
            .lines()
            .find_map(|l| l.strip_prefix("PIXELS "))
            .unwrap()
            .split(' ')
            .map(|x| x.parse().unwrap())
            .collect();
        let last: Vec<[f32; 3]> =
            flat.chunks(180 * 3).rev().flat_map(|row| row.chunks(3).map(|p| [p[0], p[1], p[2]])).collect();
        fs::remove_dir_all(&out).unwrap();
        // The balls are 7.2 m apart at 60 m, where the picture is 21.6 m wide.
        [preview, last].map(|v| {
            std::array::from_fn(|k| {
                std::array::from_fn(|c| {
                    (0..400).map(|i| v[(20 + i / 20) * 180 + 20 + 60 * k + i % 20][c]).sum::<f32>() / 400.0
                })
            })
        })
    }

    /// Chips of soil in flight let light through to their neighbors, as in previews; soil that lies still, and a chip
    /// farther off, cast their shadow.
    #[test]
    fn chips_in_flight_do_not_black_out_their_neighbors() {
        program().expect("this test needs Blender");
        let out = std::env::temp_dir().join(format!("stoked-chips-{}", std::process::id()));
        fs::create_dir_all(&out).unwrap();
        let set = out.join("set.blend");
        // The sun shines from the right and from behind the camera; each picture shows one chip, 6 cm wide, from the
        // front.
        blender(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend"),
            r#"
import bpy, math, sys
from mathutils import Vector
S = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
def add(name, data): o = bpy.data.objects.new(name, data); S.collection.objects.link(o); return o
c = bpy.data.cameras.new("Camera"); c.type, c.ortho_scale = "ORTHO", 3
S.camera = add("Camera", c); S.camera.location, S.camera.rotation_euler = (1, -5, 0), (math.pi / 2, 0, 0)
l = bpy.data.lights.new("Sun", "SUN"); l.energy, l.angle = math.pi, .001
add("Sun", l).rotation_euler = Vector((1, -1, 0)).to_track_quat("Z", "Y").to_euler()
S.world = None
S.frame_start, S.frame_end = 1, 2
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 600, 60, 100
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"#,
            &out,
            &[set.display().to_string()],
        )
        .unwrap();
        // In flight, lying still, and in flight with the other chip far off: each chip has another one between it and
        // the sun.
        let (mut points, mut triangles, mut drift) = (vec![], vec![], vec![]);
        for (k, (far, way)) in [(0.04f32, 1e9f32), (0.04, 0.0), (0.4, 1e9)].into_iter().enumerate() {
            for d in [0.0, far] {
                let (x, y, i) = (k as f32 + d * 0.5f32.sqrt(), -d * 0.5f32.sqrt(), points.len() as u32);
                points.extend(
                    [[-0.03, -0.03], [0.03, -0.03], [0.03, 0.03], [-0.03, 0.03]].map(|p: [f32; 2]| [x + p[0], y, p[1]]),
                );
                triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
                drift.extend([[way; 3]; 4]);
            }
        }
        let n = points.len();
        let mut hand = Final::new(&out, "test").unwrap();
        hand.mesh(
            "soil",
            1,
            &Mesh {
                points: &points,
                triangles: &triangles,
                color: &vec![[0.5; 3]; n],
                drift: &drift,
                ..Mesh::default()
            },
            &Skin { grain: Some([0.001, 0.02]), ..Skin::default() },
        )
        .unwrap();
        hand.frame(1).unwrap();
        hand.close().unwrap();
        hand.finish(
            &set,
            &Draw {
                look: &serde_json::from_value(json!({})).unwrap(),
                frames: &[1],
                samples: 64,
                percent: 100,
                layers: false,
                calm: false,
                most: usize::MAX,
                prepare: false,
            },
        )
        .unwrap();
        // The left end of each chip, which the other one does not hide.
        let said = blender(
            &set,
            r#"
import bpy, sys
im = bpy.data.images.load(sys.argv[sys.argv.index("--") + 1]); im.colorspace_settings.name = "Linear Rec.709"
at = lambda x, y: im.pixels[(y * 600 + x) * 4]
print("CHIPS", *(sum(at(100 + 200 * k + i, 30 + j) for i in (-5, -4, -3) for j in (-2, 0, 2)) / 9 for k in range(3)))
"#,
            &out,
            &[out.join("0001.exr").display().to_string()],
        )
        .unwrap();
        let light: Vec<f32> = said
            .lines()
            .find_map(|l| l.strip_prefix("CHIPS "))
            .unwrap()
            .split(' ')
            .map(|x| x.parse().unwrap())
            .collect();
        fs::remove_dir_all(&out).unwrap();
        // Half the light of a chip that faces the sun is 0.5; turned as far as it is, a bare one would get 0.35.
        assert!(light[0] > 0.38 && light[0] < 0.55, "in flight: {light:?}");
        assert!(light[1] < 0.05 && light[2] < 0.05, "in the shade: {light:?}");
    }

    /// Blender that fell over is started again; Blender that was stopped stays stopped, and so does one without a card.
    #[test]
    fn a_stopped_blender_stays_stopped() {
        let end = |how: &str| Command::new("sh").args(["-c", how]).status().unwrap();
        for s in ["TERM", "KILL"] {
            assert!(!worth_another_try(&end(&format!("kill -{s} $$")), ""), "{s}");
        }
        assert!(
            worth_another_try(&end("ulimit -c 0; kill -SEGV $$"), "")
                && worth_another_try(&end("exit 1"), "STALE_SMOKE: frame 7")
        );
        assert!(!worth_another_try(&end("exit 1"), "NO_GPU: Blender finds no graphics card."));
    }

    /// A preview promises what the final will look like: dark, tan and near-white smoke, under a sky alone and with a
    /// sun.
    #[test]
    fn smoke_has_the_color_of_the_preview() {
        for ratio in [SmokeLight::Fitted, SmokeLight::Followed].into_iter().flat_map(final_to_preview) {
            let (low, high) = ratio.iter().fold((f32::MAX, 0f32), |(a, b), &r| (a.min(r), b.max(r)));
            assert!(low > 0.8 && high < 1.2, "brightness: {ratio:?}");
            assert!(high / low < 1.15, "hue: {ratio:?}");
        }
    }
    fn final_to_preview(light: SmokeLight) -> Vec<[f32; 3]> {
        program().expect("this test needs Blender");
        let mut all = vec![];
        // White smoke by itself: a final has one sky for all its smoke, and white smoke needs another than dark.
        for (sun, colors) in [0.0, 3.6].into_iter().flat_map(|s| {
            [
                (s, [[64, 56, 48], [130, 118, 100], [204, 185, 161]]),
                (s, [[235, 235, 235], [242, 240, 235], [250, 250, 250]]),
            ]
        }) {
            let [preview, last] = clouds(sun, colors, light);
            for (p, l) in preview.iter().zip(&last) {
                let ratio: [f32; 3] = std::array::from_fn(|c| l[c] / p[c]);
                println!("{light:?}, sun {sun}: preview {p:.3?}, final {l:.3?}, final / preview {ratio:.2?}");
                all.push(ratio);
            }
        }
        all
    }

    /// Cloth: on the scene's own mesh it keeps material and point order; once torn it is a mesh of its own.
    #[test]
    fn blender_bends_what_was_bent() {
        program().expect("this test needs Blender");
        let set = Path::new(env!("CARGO_MANIFEST_DIR")).join("../shots/bay12/set.blend");
        let mut scene = Scene::parse(include_str!("../../shots/bay12/scene.json")).unwrap();
        let out = std::env::temp_dir().join(format!("stoked-bent-{}", std::process::id()));
        let before: Vec<String> = scene.objects.iter().map(|o| o.path.clone()).collect();
        let (first, mut names) = (scene.frames[0], vec![]);
        for (k, o) in scene.objects.iter_mut().take(2).enumerate() {
            if k == 1 {
                let p = o.points[0];
                o.points.push(p);
            }
            let rest: Vec<[f32; 3]> = o.points.iter().map(|p| o.poses[0].point(*p).as_vec3().to_array()).collect();
            o.shapes = (0..3).map(|f| rest.iter().map(|p| [p[0], p[1], p[2] + 0.5 * f as f32]).collect()).collect();
            names.push((format!("{}-{k}", o.path.rsplit('/').next().unwrap()), rest[0][2], rest.len()));
        }
        let mut hand = Final::new(&out, "test").unwrap();
        hand.pieces(&before, &scene).unwrap();
        hand.bent(&before, &scene, &[first, first + 1].into()).unwrap();
        let look: Look = serde_json::from_value(json!({})).unwrap();
        for f in [first, first + 1] {
            hand.frame(f).unwrap();
        }
        hand.close().unwrap();
        hand.finish(
            &set,
            &Draw {
                look: &look,
                frames: &[first],
                samples: 1,
                percent: 10,
                layers: false,
                calm: false,
                most: usize::MAX,
                prepare: false,
            },
        )
        .unwrap();
        let check = format!(
            r#"
import bpy
S = bpy.context.scene
for k, (name, z, n) in enumerate((("{}", {}, {}), ("{}", {}, {}))):
    for f in (0, 1):
        S.frame_set({first} + f)
        held = bpy.data.collections["Stoked"].objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
        m = held.mesh
        assert len(m.vertices) == n and abs(m.vertices[0].co.z - z - .5 * f) < 1e-4, (name, f, len(m.vertices), m.vertices[0].co.z)
        assert m.materials[0].name.endswith("(broken)") == (k == 1), m.materials[0].name
"#,
            names[0].0, names[0].1, names[0].2, names[1].0, names[1].1, names[1].2
        );
        blender(&out.join("final.blend"), &check, &out, &[]).unwrap();
        fs::remove_dir_all(&out).unwrap();
    }
}
