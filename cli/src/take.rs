//! Takes of spark shots: solved once, kept in a store with every particle's fingerprint, and compared with one another.
use crate::io_err;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};
use stoked_core::{DVec3, Diagnostic, scene::Scene, shot::Shot, spool::Spool};
use stoked_render as render;
use stoked_sim::{GRAVITY, Track, World};

type Res<T> = Result<T, Vec<Diagnostic>>;
const ENGINE: &str = concat!("stoked ", env!("CARGO_PKG_VERSION"), " build ", env!("STOKED_BUILD"));

pub struct Store(pub PathBuf);

/// One particle as stored: which effect, birth frame, hash of its full state.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Entry {
    effect: String,
    born: f64,
    hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    engine: String,
    id: String,
    parent: Option<String>,
    shot: Shot,
    state: String,
    metrics: Value,
    particles: BTreeMap<String, Entry>,
}

pub struct Take {
    pub id: String,
    pub shot: Shot,
    pub scene_text: String,
    manifest: Manifest,
    solved: Option<Solved>,
}

struct Solved {
    scene: Scene,
    tracks: Vec<Track>,
    manifest_particles: BTreeMap<String, Entry>,
    metrics: Value,
}

fn one<T>(r: Result<T, Diagnostic>) -> Res<T> {
    r.map_err(|d| vec![d])
}

fn solve(shot: &Shot, scene_text: &str) -> Res<Solved> {
    let start = Instant::now();
    let mut scene = one(Scene::parse(scene_text))?;
    if scene.fps != shot.fps || scene.frames[0] != shot.frames[0] || scene.frames[1] < shot.frames[1] {
        return Err(vec![Diagnostic::error(
            "TIME_MISMATCH",
            "/frames",
            format!(
                "scene has {:?} at {:?}, shot asks for {:?} at {:?}",
                scene.frames, scene.fps, shot.frames, shot.fps
            ),
        )]);
    }
    one(scene.camera(&shot.camera, "/camera"))?;
    if let Some(c) = &shot.check_camera {
        one(scene.camera(c, "/check_camera"))?;
    }
    for (p, f) in &shot.offset_frames {
        one(scene.retime(p, *f))?;
    }
    let clock = shot.clock();
    let colliders = shot
        .colliders
        .iter()
        .enumerate()
        .map(|(i, p)| scene.object(p, &format!("/colliders/{i}")))
        .collect::<Result<Vec<_>, _>>();
    let colliders = one(colliders)?;
    let (mut tracks, mut effects, mut notes, mut particles) =
        (vec![], serde_json::Map::new(), Vec::from_iter(scene.inside_out()), BTreeMap::new());
    let (mut born, mut reports) = (vec![], vec![]);
    for (name, e) in &shot.effects {
        let (births, report, found) = one(stoked_rigs::births(name, e, shot, &scene))?;
        born.push(births);
        reports.push((report, found));
    }
    let thins: Vec<_> = shot.thin.iter().map(|t| stoked_rigs::thin_all(&mut born, &clock, t)).collect();
    for (((name, e), births), (mut report, mut found)) in shot.effects.iter().zip(&born).zip(reports) {
        // Shot-level thinning runs after the rig, so refresh what it reported.
        report.thinned = report.born - births.len();
        report.timeline = stoked_rigs::timeline(births, &clock);
        let world = World {
            clock,
            colliders: colliders.clone(),
            wind: DVec3::from_array(e.wind_mps),
            gravity: GRAVITY,
            end: clock.seconds(shot.frames[1] as f64 + shot.shutter_frames[1].max(0.0)),
            max_dt: 1.0 / 240.0,
        };
        let solved = world.solve(births);
        let count = |f: fn(&Track) -> bool| solved.iter().filter(|t| f(t)).count();
        let unresolved = count(|t| t.unresolved);
        if unresolved > 0 {
            found.push(Diagnostic::warning("UNRESOLVED_CONTACT", format!("/effects/{name}"), {
            let t = solved.iter().find(|t| t.unresolved).unwrap();
            let on = t.contacts.last().map_or("?", |c| &colliders[c.object].path);
            format!("{unresolved} of {} particles wedged in a corner and were frozen there until they die; first is {:016x} at frame {:.1} against '{on}'", solved.len(), t.birth.id, clock.frame(t.path.last().unwrap().time))
        }).with(["ignore it if the count is tiny", "lower restitution", "remove that collider"]));
        }
        let speeds = births.iter().map(|b| b.velocity.length());
        let mut hits = BTreeMap::<&str, usize>::new();
        for c in solved.iter().flat_map(|t| &t.contacts) {
            *hits.entry(&colliders[c.object].path).or_default() += 1;
        }
        effects.insert(name.clone(), json!({"births": report, "first_birth_frame": births.iter().map(|b| clock.frame(b.time)).reduce(f64::min),
            "launch_speed_mps": {"min": speeds.clone().reduce(f64::min), "max": speeds.reduce(f64::max)},
            "mean_launch_direction": (births.iter().map(|b| b.velocity.normalize_or_zero()).sum::<DVec3>() / births.len().max(1) as f64).to_array(),
            "bounced": count(|t| !t.contacts.is_empty()), "resting": count(|t| t.resting), "contacts": hits}));
        // Drops burst, and some pieces burst once more.
        let (mut parents, mut forked) = (vec![], vec![]);
        for round in 0..2 {
            let (from, births): (Vec<u64>, Vec<_>) =
                stoked_rigs::forks(if round == 0 { &solved } else { &forked }, e.burst_mps, world.end)
                    .into_iter()
                    .unzip();
            parents.extend(from);
            forked.extend(world.solve(&births));
        }
        effects[name]["forks"] = json!(forked.len());
        let entry = |t: &Track, parent| {
            (
                format!("{:016x}", t.birth.id),
                Entry { effect: name.clone(), born: clock.frame(t.birth.time), hash: stoked_io::track_hash(t), parent },
            )
        };
        particles.extend(solved.iter().map(|t| entry(t, None)));
        particles.extend(forked.iter().zip(parents).map(|(t, p)| entry(t, Some(format!("{p:016x}")))));
        tracks.extend(solved);
        tracks.extend(forked);
        notes.append(&mut found);
    }
    let metrics =
        json!({"effects": effects, "thins": thins, "diagnostics": notes, "solve_s": start.elapsed().as_secs_f64()});
    Ok(Solved { scene, tracks, manifest_particles: particles, metrics })
}

fn digest(p: &BTreeMap<String, Entry>) -> String {
    blake3::hash(&serde_json::to_vec(p).unwrap()).to_hex()[..16].into()
}

impl Store {
    fn take_dir(&self, id: &str) -> PathBuf {
        self.0.join("takes").join(id)
    }

    pub fn solve(&self, shot: Shot, scene_text: &str, parent: Option<String>, alias: &str) -> Res<Take> {
        if alias.is_empty() || !alias.chars().all(|c| c.is_ascii_alphanumeric() || "-_".contains(c)) {
            return Err(vec![Diagnostic::error("BAD_ALIAS", alias, "use letters, digits, - and _")]);
        }
        let solved = solve(&shot, scene_text)?;
        let mut h = blake3::Hasher::new();
        h.update(ENGINE.as_bytes()).update(&serde_json::to_vec(&shot).unwrap()).update(scene_text.as_bytes());
        let id = h.finalize().to_hex()[..16].to_string();
        let dir = self.take_dir(&id);
        std::fs::create_dir_all(&dir).map_err(io_err(&dir))?;
        let manifest = Manifest {
            engine: ENGINE.into(),
            id: id.clone(),
            parent,
            shot: shot.clone(),
            state: digest(&solved.manifest_particles),
            metrics: solved.metrics.clone(),
            particles: solved.manifest_particles.clone(),
        };
        // Takes are immutable: identical inputs reuse the stored one.
        if !dir.join("take.json").exists() {
            std::fs::write(dir.join("scene.json"), scene_text).map_err(io_err(&dir))?;
            std::fs::write(dir.join("take.json"), serde_json::to_vec(&manifest).unwrap()).map_err(io_err(&dir))?;
        }
        let names = self.0.join("aliases");
        std::fs::create_dir_all(&names).and_then(|_| std::fs::write(names.join(alias), &id)).map_err(io_err(&names))?;
        Ok(Take { id, shot, scene_text: scene_text.into(), manifest, solved: Some(solved) })
    }

    pub fn load(&self, name: &str) -> Res<Take> {
        let id = std::fs::read_to_string(self.0.join("aliases").join(name)).unwrap_or_else(|_| name.into());
        let dir = self.take_dir(&id);
        let text = std::fs::read(dir.join("take.json")).map_err(|_| {
            let known = std::fs::read_dir(self.0.join("aliases"))
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned());
            vec![Diagnostic::error("UNKNOWN_TAKE", name, "no such take").with(known)]
        })?;
        let manifest: Manifest =
            serde_json::from_slice(&text).map_err(|e| vec![Diagnostic::error("BAD_TAKE", name, e.to_string())])?;
        let scene_text = std::fs::read_to_string(dir.join("scene.json")).map_err(io_err(&dir))?;
        Ok(Take { id, shot: manifest.shot.clone(), scene_text, manifest, solved: None })
    }
}

impl Take {
    pub fn summary(&self) -> Value {
        json!({"id": self.id, "parent": self.manifest.parent, "state": self.manifest.state, "metrics": self.manifest.metrics})
    }

    /// Fresh solve, rejected if it disagrees with the stored state.
    fn solved(&self) -> Res<std::borrow::Cow<'_, Solved>> {
        if let Some(s) = &self.solved {
            return Ok(std::borrow::Cow::Borrowed(s));
        }
        let s = solve(&self.shot, &self.scene_text)?;
        if digest(&s.manifest_particles) != self.manifest.state {
            return Err(vec![
                Diagnostic::error(
                    "STALE_TAKE",
                    &self.id,
                    format!("this build does not reproduce the stored state (stored by {})", self.manifest.engine),
                )
                .with(["run the shot again as a new take"]),
            ]);
        }
        Ok(std::borrow::Cow::Owned(s))
    }

    pub fn verify(&self) -> Res<Value> {
        let s = solve(&self.shot, &self.scene_text)?;
        let state = digest(&s.manifest_particles);
        if state != self.manifest.state {
            return Err(vec![Diagnostic::error(
                "STATE_MISMATCH",
                &self.id,
                format!("stored {} but re-solve gives {state}", self.manifest.state),
            )]);
        }
        Ok(json!({"reproduced": true, "state": state, "particles": s.manifest_particles.len()}))
    }

    pub fn compare(&self, other: &Take) -> Value {
        let (a, b) = (&self.manifest.particles, &other.manifest.particles);
        let mut first: Option<f64> = None;
        let mut touch = |f: f64| first = Some(first.map_or(f, |x| x.min(f)));
        // Index 1 counts forks, which follow their parent spark.
        let (mut same, mut changed, mut removed, mut added) = ([0; 2], [0; 2], [0; 2], [0; 2]);
        for (k, x) in a {
            let i = x.parent.is_some() as usize;
            match b.get(k) {
                Some(y) if x == y => same[i] += 1,
                Some(y) => {
                    changed[i] += 1;
                    touch(x.born.min(y.born));
                }
                None => {
                    removed[i] += 1;
                    touch(x.born);
                }
            }
        }
        for (k, y) in b {
            if !a.contains_key(k) {
                added[y.parent.is_some() as usize] += 1;
                touch(y.born);
            }
        }
        let row =
            |i: usize| json!({"identical": same[i], "changed": changed[i], "removed": removed[i], "added": added[i]});
        json!({"sparks": row(0), "forks": row(1), "first_affected_birth_frame": first})
    }

    pub fn review(
        &self,
        store: &Store,
        look: &crate::Look,
        camera: &str,
        frames: &[i32],
        out: &Path,
        name: &str,
        solo: bool,
    ) -> Res<(Value, Strip)> {
        let (width, height, samples): (usize, usize, usize) = match &*look.quality {
            "sketch" => (960, 540, 4),
            "review" => (1920, 1080, 6),
            "final" => (3840, 2160, 64),
            _ => {
                return Err(vec![
                    Diagnostic::error("BAD_QUALITY", &look.quality, "unknown quality")
                        .with(["sketch", "review", "final"]),
                ]);
            }
        };
        let quality = &look.quality;
        let solved = self.solved()?;
        let path = match camera {
            "track" => &self.shot.camera,
            "check" => self.shot.check_camera.as_ref().unwrap_or(&self.shot.camera),
            p => p,
        };
        let cam = one(solved.scene.camera(path, "--camera"))?;
        let [f0, f1] = self.shot.frames;
        if let Some(f) = frames.iter().find(|f| **f < f0 || **f > f1) {
            return Err(vec![Diagnostic::error("OUT_OF_RANGE", "--frames", format!("{f} is outside {f0}-{f1}"))]);
        }
        let start = Instant::now();
        let samples = look.samples.unwrap_or(samples).clamp(1, 4096);
        let gpu = Gpu::pick(&look.device, &solved.scene)?;
        // The CPU path has no denoiser and only direct light, so it needs fewer samples.
        let samples = if gpu.is_some() { samples } else { samples * 4 };
        let cache = crate::cache::Cache::new(&store.0);
        let set = render::Settings {
            width,
            height,
            samples,
            shutter: self.shot.shutter_frames,
            bounces: look.bounces,
            slices: 4,
            clamp: 4.0,
            denoise: true,
        };
        let list: Vec<i32> = if frames.is_empty() { (f0..=f1).collect() } else { frames.to_vec() };
        let tag = camera.trim_start_matches('/').replace('/', "_");
        std::fs::create_dir_all(out).map_err(io_err(out))?;
        let cpu = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
        let timed = |i: usize, t: Instant| {
            cpu[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        };
        let l = self.shot.look;
        let response = render::Response {
            exposure: l.exposure as f32,
            glare: l.glare as f32,
            glare_color: l.glare_color.map(|x| x as f32),
            haze: l.haze as f32,
            film: l.film as f32,
            white: l.white.map(|x| x as f32),
            black: [0.0; 3],
            video: l.video,
            color_edges: l.color_edges as f32,
        };
        let draw = |f: &i32| -> Res<Vec<u8>> {
            let clock = self.shot.clock();
            let img = match &gpu {
                Some(g) => {
                    let (set_light, depth) = {
                        let still = render::Settings { samples: samples * 4, ..set };
                        let key = render::set_key(&solved.scene, clock, cam, *f, &still);
                        let (mut light, depth) = match cache.load(&key, width * height) {
                            Some(x) => x,
                            None => {
                                let x =
                                    one(g.0.render(&solved.scene, clock, cam, &[], *f, render::Layer::Set, &still))?;
                                cache.save(&key, &x.0, &x.1);
                                x
                            }
                        };
                        let (open, close) =
                            (clock.seconds(*f as f64 + set.shutter[0]), clock.seconds(*f as f64 + set.shutter[1]));
                        if solved.tracks.iter().any(|t| t.birth.time < close && t.death() > open) {
                            let (glow, _) = one(g.0.render(
                                &solved.scene,
                                clock,
                                cam,
                                &solved.tracks,
                                *f,
                                render::Layer::Sparks,
                                &set,
                            ))?;
                            for (a, b) in light.iter_mut().zip(&glow) {
                                for c in 0..3 {
                                    a[c] += b[c];
                                }
                            }
                        }
                        (light, depth)
                    };
                    let t = Instant::now();
                    let fx = render::streaks(clock, cam, &solved.tracks, *f, &set, l.soft_px, &depth);
                    timed(0, t);
                    render::Image { width, height, set: set_light, fx, depth }
                }
                None => render::render(&solved.scene, clock, cam, &solved.tracks, *f, &set, l.soft_px),
            };
            let t = Instant::now();
            let rgb = render::develop(&img, &response, *f);
            timed(1, t);
            Ok(rgb)
        };
        // A picture at work takes some 90 bytes for each pixel: in 4K not every core can have one.
        let at_once = (6 << 30) / (90 * width * height).max(1);
        let images = Spool::new(out, width * height * 3).map_err(io_err(out))?;
        for some in list.chunks(at_once.max(1)) {
            some.par_iter().try_for_each(|f| images.put(*f, &draw(f)?).map_err(io_err(out)))?;
        }
        cache.trim();
        let render_s = start.elapsed().as_secs_f64();
        let label = |i: usize| format!("{name}  {}  {}", path.rsplit('/').next().unwrap(), list[i]);
        let picks: Vec<usize> = if frames.is_empty() {
            (0..9).map(|i| i * (list.len() - 1) / 8).collect()
        } else {
            (0..list.len()).collect()
        };
        let cells: Vec<Vec<u8>> = picks
            .iter()
            .map(|i| {
                let mut c = images.get(list[*i]).map_err(io_err(out))?;
                crate::label::draw(&mut c, width, height, &label(*i));
                Ok(c)
            })
            .collect::<Res<_>>()?;
        // Clip sheets and still sheets never share a name, so neither overwrites the other.
        let kind = if frames.is_empty() {
            "clip".into()
        } else {
            list.iter().map(i32::to_string).collect::<Vec<_>>().join("-")
        };
        let kind = if kind.len() > 60 {
            format!("{}-frames-{}", list.len(), &blake3::hash(kind.as_bytes()).to_hex()[..8])
        } else {
            kind
        };
        let sheet_path = out.join(format!("sheet-{tag}-{quality}-{kind}.png"));
        if solo {
            sheet(&sheet_path, &cells, width, height, cells.len().min(3))?;
        }
        let mut clip = Value::Null;
        if frames.is_empty() {
            let file = out.join(format!("clip-{tag}-{quality}.mp4"));
            let fps = self.shot.fps;
            let ok = encode(&file, width, height, fps, &images);
            clip = if ok { json!(file) } else { json!({"skipped": "ffmpeg not available; use --frames for stills"}) };
        }
        let secs = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
        // Summed over frames. GPU stages run one at a time; CPU stages share all cores.
        let stages = json!({"gpu_trace": gpu.as_ref().map(|g| secs(&g.0.busy[0])), "gpu_denoise": gpu.as_ref().map(|g| secs(&g.0.busy[1])), "cpu_streaks": secs(&cpu[0]), "cpu_display": secs(&cpu[1])});
        let info = json!({"clip": clip, "sheet": solo.then_some(sheet_path), "sheet_frames": picks.iter().map(|i| list[*i]).collect::<Vec<_>>(), "device": if gpu.is_some() { "metal" } else { "cpu" }, "size": [width, height], "samples": samples, "render_s": render_s, "stage_s": stages, "set_frames_reused": cache.hits.load(std::sync::atomic::Ordering::Relaxed), "total_s": start.elapsed().as_secs_f64(),
            "approximations": if gpu.is_some() { vec!["set lighting denoised", "indirect light clamped", "reflections of sparks limited to glossy highlights"] } else { vec!["no bounce light", "spark light from at most 16 cluster centers"] }});
        Ok((info, Strip { cells, width, height }))
    }

    pub fn export(&self, out: &Path) -> Res<Value> {
        let s = self.solved()?;
        std::fs::create_dir_all(out).map_err(io_err(out))?;
        let file = out.join("fx.usda");
        let text = stoked_io::usd_layer(
            "StokedFX",
            &s.tracks,
            self.shot.clock(),
            self.shot.frames,
            self.shot.shutter_frames,
            render::spark_radiance,
        );
        std::fs::write(&file, text).map_err(io_err(&file))?;
        // Ground truth for the host check, in the solver's own precision.
        let clock = self.shot.clock();
        let check: BTreeMap<i32, Value> = [1020, 1045, 1062]
            .into_iter()
            .filter(|f| (self.shot.frames[0]..=self.shot.frames[1]).contains(f))
            .map(|f| {
                let live: Vec<_> =
                    s.tracks.iter().filter_map(|t| t.at(clock.seconds(f as f64)).map(|p| p.position)).collect();
                (f, json!({"count": live.len(), "sum": live.iter().sum::<DVec3>().to_array()}))
            })
            .collect();
        std::fs::write(
            out.join("fx.check.json"),
            json!({"take": self.id, "state": self.manifest.state, "frames": check}).to_string(),
        )
        .map_err(io_err(out))?;
        Ok(json!({"usd": file, "check": out.join("fx.check.json")}))
    }
}
impl Clone for Solved {
    fn clone(&self) -> Self {
        Self {
            scene: self.scene.clone(),
            tracks: self.tracks.clone(),
            manifest_particles: self.manifest_particles.clone(),
            metrics: self.metrics.clone(),
        }
    }
}

/// Labelled frames of one take from one camera.
pub struct Strip {
    pub cells: Vec<Vec<u8>>,
    pub width: usize,
    pub height: usize,
}

pub fn sheet(path: &Path, cells: &[Vec<u8>], width: usize, height: usize, cols: usize) -> Res<()> {
    let rows = cells.len().div_ceil(cols);
    let mut sheet = vec![0u8; cols * width * rows * height * 3];
    for (n, c) in cells.iter().enumerate() {
        for y in 0..height {
            let to = ((n / cols * height + y) * cols * width + n % cols * width) * 3;
            sheet[to..to + width * 3].copy_from_slice(&c[y * width * 3..(y + 1) * width * 3]);
        }
    }
    stoked_io::write_png(path, cols * width, rows * height, &sheet).map_err(io_err(path))
}

/// Pipe raw frames to ffmpeg, so a clip needs no intermediate files.
/// How clips are packed.
pub(crate) const H264: [&str; 18] = [
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "15",
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
];
pub(crate) fn encode(file: &Path, w: usize, h: usize, fps: stoked_core::time::Fps, images: &Spool) -> bool {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let child = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{w}x{h}"),
            "-r",
            &format!("{}/{}", fps.0, fps.1),
            "-i",
            "-",
        ])
        .args(H264)
        .arg(file)
        .stdin(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else { return false };
    let mut pipe = child.stdin.take().unwrap();
    let sent = images.frames().into_iter().all(|f| images.get(f).and_then(|i| pipe.write_all(&i)).is_ok());
    drop(pipe);
    child.wait().is_ok_and(|s| s.success()) && sent
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
struct Gpu(render::gpu::Gpu);
#[cfg(any(target_os = "macos", target_os = "linux"))]
impl Gpu {
    fn pick(device: &str, scene: &Scene) -> Res<Option<Self>> {
        match (device, (device != "cpu").then(|| render::gpu::Gpu::new(scene))) {
            (_, Some(Ok(g))) => Ok(Some(Self(g))),
            ("metal", Some(Err(e))) => Err(vec![e]),
            _ => Ok(None),
        }
    }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
struct Gpu;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl Gpu {
    fn pick(device: &str, _: &Scene) -> Res<Option<Self>> {
        if device == "metal" {
            Err(vec![Diagnostic::error("GPU_FAILED", "--device", "Metal needs macOS").with(["cpu"])])
        } else {
            Ok(None)
        }
    }
    fn image(
        &self,
        _: &Scene,
        _: stoked_core::time::Clock,
        _: &stoked_core::scene::Camera,
        _: &[Track],
        _: i32,
        _: &render::Settings,
    ) -> Result<render::Image, Diagnostic> {
        unreachable!()
    }
}
