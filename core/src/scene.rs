//! Baked host scene: animated triangle meshes, cameras and lights.
//! Meters, Z up. Poses are sampled once per host frame and interpolated.
use crate::math::Same;
use crate::{Diagnostic, time::Clock};
use glam::{DQuat, DVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What the `format` field of a scene must say.
pub const FORMAT: &str = "stoked.scene/1";

/// Where an object stands and how it is turned.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub p: DVec3,
    /// Quaternion as x, y, z, w.
    pub q: DQuat,
}
impl Pose {
    /// From the object's own space to the world.
    pub fn point(&self, x: DVec3) -> DVec3 {
        self.q * x + self.p
    }
    /// From the world to the object's own space.
    pub fn local(&self, x: DVec3) -> DVec3 {
        self.q.conjugate() * (x - self.p)
    }
    /// The way from one to the other, `t` from 0 to 1.
    pub fn lerp(a: &Pose, b: &Pose, t: f64) -> Pose {
        Pose { p: a.p.lerp(b.p, t), q: a.q.slerp(b.q, t) }
    }
}

/// How a surface looks.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub base_color: [f64; 3],
    pub roughness: f64,
    pub metallic: f64,
    /// Shows the scene's plate where it is seen, and nothing else: no lamp lights it, and it casts no shadow on
    /// others. A `base_color` above black lets it catch the light of sparks and fire: that much of the light shines
    /// back per unit of light in the plate.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub plate: bool,
    /// For plates: light of sparks and fire thrown back in a color of its own, per unit of the footage's strongest
    /// color. Cameras see some infrared as violet, and many paints throw infrared back, so a dark blue surface may
    /// light up more than its color says. Measure it from the film.
    #[serde(default, skip_serializing_if = "black")]
    pub shine: [f64; 3],
    /// For plates: stands for something in the footage. It shadows what we add and shows its shadows, but none of its
    /// own, which the footage already has.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shaded: bool,
    /// For plates: stands before all pieces in the film, even where one of ours comes down nearer to the camera. The
    /// camera sees this instead of the piece; dust in front of it goes on in front of it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub before: bool,
    /// Sends light of its own in Blender. Previews do not draw that.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub glows: bool,
    /// Share of the light that comes out on the other side: cloth, paper, leaves.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub thin: f64,
    /// For `thin`: share of that light which passes between the threads and keeps its color, whatever the cloth is
    /// dyed. A black flag before the sun is gray.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub weave: f64,
    /// Color of the light that fine fibers throw back at a flat angle: the shimmer along the folds of nylon, velvet,
    /// dust. Black for none.
    #[serde(default, skip_serializing_if = "black")]
    pub sheen: [f64; 3],
    /// How far from that angle the shimmer reaches, 0.1 to 1.
    #[serde(default = "half", skip_serializing_if = "is_half")]
    pub sheen_roughness: f64,
}
fn black(c: &[f64; 3]) -> bool {
    *c == [0.0; 3]
}
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}
fn half() -> f64 {
    0.5
}
fn is_half(x: &f64) -> bool {
    *x == 0.5
}

/// Real footage projected into the scene from where it was filmed. `image` is a 16-bit RGB PNG of light / 8. A run of #
/// in its name stands for the frame number: a moving plate, one picture a frame.
/// A point `x, y, -1` in the camera's frame is seen at `(x, y) / tan - center`, from -1 to 1 right and up.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plate {
    pub image: std::path::PathBuf,
    pub p: DVec3,
    pub q: DQuat,
    pub tan: [f64; 2],
    pub center: [f64; 2],
    /// Each picture is just as the scene's own camera sees that frame, pixel on pixel, wherever that camera is; the
    /// place it was filmed from is not used.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub own: bool,
}

impl Plate {
    /// Has it a picture for every frame?
    pub fn moves(&self) -> bool {
        self.image.to_string_lossy().contains('#')
    }
    /// The picture for this frame.
    pub fn file(&self, frame: i32) -> std::path::PathBuf {
        Self::numbered(&self.image, frame)
    }
    fn numbered(image: &std::path::Path, frame: i32) -> std::path::PathBuf {
        let name = image.to_string_lossy();
        let Some(from) = name.find('#') else { return image.into() };
        let wide = name[from..].bytes().take_while(|b| *b == b'#').count();
        format!("{}{frame:0wide$}{}", &name[..from], &name[from + wide..]).into()
    }
}

/// Fast axisymmetric rotation, kept out of the poses because per-frame samples
/// would alias it. It contributes surface velocity only.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spin {
    pub axis_local: DVec3,
    pub rev_per_s: f64,
}

/// A mesh and how it moves.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    pub path: String,
    pub material: String,
    /// Object space, with scale already applied.
    pub points: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Color of each point, multiplying the material's; empty for a plain surface.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<[f32; 3]>,
    /// One pose if static, otherwise one per frame.
    pub poses: Vec<Pose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Spin>,
    /// Drawn, but too thin for gas to notice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ghost: bool,
    #[serde(skip)]
    pub bvh: Bvh,
    #[serde(skip)]
    pub offset_frames: f64,
    /// Where every point is in each frame, in the world, if a simulation bends it. Its one pose then does nothing.
    #[serde(skip)]
    pub shapes: Vec<Vec<[f32; 3]>>,
}

/// A camera and how it moves.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub path: String,
    pub vfov_rad: f64,
    pub poses: Vec<Pose>,
    /// Lens shift in half pictures, right and up: what a crop off the middle of a clip needs.
    #[serde(default, skip_serializing_if = "centered")]
    pub shift: [f64; 2],
}
fn centered(s: &[f64; 2]) -> bool {
    *s == [0.0; 2]
}

/// A lamp: a glowing ball.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub path: String,
    pub position: DVec3,
    pub color: [f64; 3],
    pub power_w: f64,
    pub radius_m: f64,
}

fn full_hd() -> [usize; 2] {
    [1920, 1080]
}
/// A set: what Blender wrote, checked.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub format: String,
    pub fps: crate::time::Fps,
    pub frames: [i32; 2],
    /// Picture width and height, pixels.
    #[serde(default = "full_hd")]
    pub size: [usize; 2],
    pub ambient: [f64; 3],
    /// Sky overhead, if it differs from `ambient`, the horizon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zenith: Option<[f64; 3]>,
    /// Smoke stands in the way of the sky for shaded footage: under a cloud it gets darker even with no lamp or sun.
    /// Pieces always feel this. Off for scenes that do not ask, whose pictures it would change.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sky_through_smoke: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plate: Option<Plate>,
    /// Footage in front of everything, smoke included: a 16-bit RGBA PNG of light / 8 that fills the picture. Alpha is
    /// how much it hides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front: Option<std::path::PathBuf>,
    /// How the camera is turned (quaternion x, y, z, w) in the frame `front` was cut from. With it the footage in front
    /// stays in its place in the world when the camera shakes or turns; without it, in its place in the picture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front_from: Option<[f64; 4]>,
    pub materials: BTreeMap<String, Material>,
    pub objects: Vec<Object>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    /// Objects with faces that looked into them and were turned.
    #[serde(skip)]
    pub turned: Vec<String>,
}

fn sample(poses: &[Pose], frame: f64) -> (Pose, usize, f64) {
    let last = poses.len() - 1;
    let f = frame.clamp(0.0, last as f64);
    let i = (f.floor() as usize).min(last.saturating_sub(1));
    let t = f - i as f64;
    (if last == 0 { poses[0] } else { Pose::lerp(&poses[i], &poses[i + 1], t) }, i, t)
}

impl Object {
    fn index(&self, clock: &Clock, t: f64) -> f64 {
        clock.frame(t) - clock.start as f64 - self.offset_frames
    }
    /// Where it is at `t` seconds.
    pub fn pose(&self, clock: &Clock, t: f64) -> Pose {
        sample(&self.poses, self.index(clock, t)).0
    }
    /// Builds the tree over the triangles if it is missing, as on pieces a step has just made. Water and gas cannot
    /// find the walls of an object without it.
    pub fn grow_tree(&mut self) {
        if self.bvh.nodes.is_empty() {
            self.bvh = Bvh::build(&self.points, &self.triangles);
        }
    }
    /// The bent shape at a moment, if this object has any.
    pub fn shape(&self, clock: &Clock, t: f64) -> Option<Vec<[f32; 3]>> {
        let f = self.index(clock, t).clamp(0.0, self.shapes.len().checked_sub(1)? as f64);
        let (i, k) = (f as usize, f.fract() as f32);
        if k < 1e-4 {
            return Some(self.shapes[i].clone());
        }
        Some(
            self.shapes[i]
                .iter()
                .zip(&self.shapes[(i + 1).min(self.shapes.len() - 1)])
                .map(|(a, b)| [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * k))
                .collect(),
        )
    }
    /// Velocity of a surface point given in world space, including spin.
    pub fn velocity(&self, clock: &Clock, t: f64, world: DVec3) -> DVec3 {
        let f = self.index(clock, t);
        let last = self.poses.len() - 1;
        let pose = self.pose(clock, t);
        let mut v = DVec3::ZERO;
        if last > 0 && f >= 0.0 && f < last as f64 {
            let (a, b) = (&self.poses[f as usize], &self.poses[f as usize + 1]);
            let mut dq = b.q * a.q.conjugate();
            if dq.w < 0.0 {
                dq = -dq;
            }
            let h = clock.frame_seconds();
            v = (b.p - a.p) / h + (dq.to_scaled_axis() / h).cross(world - pose.p);
        }
        if let Some(s) = self.spin {
            let w = pose.q * s.axis_local.normalize() * s.rev_per_s * std::f64::consts::TAU;
            v += w.cross(world - pose.p);
        }
        v
    }
}
impl Camera {
    /// Looks down local -Z with +Y up, as in Blender and USD.
    pub fn pose(&self, clock: &Clock, t: f64) -> Pose {
        sample(&self.poses, clock.frame(t) - clock.start as f64).0
    }
}

/// The picture `file` as named by a scene kept in `folder`: at that place, or, when the folder has moved since the name
/// was written, at the longest end of the name that exists below `folder`. A run of # stands for the number `frame`.
fn beside(file: &std::path::Path, folder: &std::path::Path, frame: i32) -> Option<std::path::PathBuf> {
    let parts: Vec<_> = file.components().filter(|c| matches!(c, std::path::Component::Normal(_))).collect();
    std::iter::once(folder.join(file))
        .chain((0..parts.len()).map(|i| folder.join(parts[i..].iter().collect::<std::path::PathBuf>())))
        .find(|p| Plate::numbered(p, frame).exists())
}

impl Scene {
    /// Turn the names of the footage, relative to `folder` where the scene file is, into full ones, and make sure it is
    /// there for `frames`.
    pub fn find_footage(&mut self, folder: &std::path::Path, frames: &[i32]) -> Result<(), Diagnostic> {
        let first = frames.first().copied().unwrap_or(self.frames[0]);
        for (what, file) in self
            .plate
            .as_mut()
            .map(|p| ("plate", &mut p.image))
            .into_iter()
            .chain(self.front.as_mut().map(|p| ("front", p)))
        {
            let named = file.clone();
            *file = beside(&named, folder, first).unwrap_or_else(|| folder.join(&named));
            if let Some(gone) = frames.iter().map(|f| Plate::numbered(file, *f)).find(|p| !p.exists()) {
                // A shot that follows a film may say in footage.json how it is drawn without it.
                let note = std::fs::read(folder.join("footage.json"))
                    .ok()
                    .and_then(|t| serde_json::from_slice::<serde_json::Value>(&t).ok());
                let way = note.as_ref().and_then(|n| n["without_film"].as_str()).map(str::to_string);
                return Err(Diagnostic::error("NO_FOOTAGE", gone.display().to_string(), format!("the scene's {what} is not there, nor below {}. The scene names it {}. Put it back, or make it again (docs/match.md)", folder.display(), named.display())).with(way));
            }
        }
        Ok(())
    }
    /// Where the first camera sees a point at a frame, in pixels of the scene's full picture from its top left; None
    /// behind the camera.
    pub fn pixel(&self, frame: f64, p: DVec3) -> Option<[f64; 2]> {
        let (camera, clock) = (self.cameras.first()?, Clock { fps: self.fps, start: self.frames[0] });
        let l = camera.pose(&clock, clock.seconds(frame)).local(p);
        let ([w, h], tan) = (self.size.map(|x| x as f64), (0.5 * camera.vfov_rad).tan_());
        (l.z < -1e-3).then(|| {
            [
                0.5 * w * (l.x / (-l.z * tan * w / h) + 1.0 - camera.shift[0]),
                0.5 * h * (1.0 - l.y / (-l.z * tan) + camera.shift[1]),
            ]
        })
    }
    /// The other way: from where, and in which direction, that pixel is seen.
    pub fn sight(&self, frame: f64, pixel: [f64; 2]) -> Option<[DVec3; 2]> {
        let (camera, clock) = (self.cameras.first()?, Clock { fps: self.fps, start: self.frames[0] });
        let (pose, [w, h], tan) =
            (camera.pose(&clock, clock.seconds(frame)), self.size.map(|x| x as f64), (0.5 * camera.vfov_rad).tan_());
        let d = DVec3::new(
            (2.0 * pixel[0] / w - 1.0 + camera.shift[0]) * tan * w / h,
            (1.0 - 2.0 * pixel[1] / h + camera.shift[1]) * tan,
            -1.0,
        );
        Some([pose.p, (pose.q * d).normalize()])
    }
    /// Reads and checks the text io/blender/export_scene.py writes.
    pub fn parse(text: &str) -> Result<Self, Diagnostic> {
        let mut s: Scene = serde_json::from_str(text)
            .map_err(|e| Diagnostic::error("BAD_SCENE", format!("line {}", e.line()), e.to_string()))?;
        if s.format != FORMAT {
            return Err(Diagnostic::error("BAD_SCENE", "/format", "expected stoked.scene/1"));
        }
        let n = (s.frames[1] - s.frames[0] + 1).max(0) as usize;
        for c in &s.cameras {
            if c.poses.len() != 1 && c.poses.len() != n {
                return Err(Diagnostic::error("BAD_SCENE", &c.path, "needs one pose or one per frame"));
            }
        }
        if s.plate.is_none()
            && let Some((name, _)) = s.materials.iter().find(|m| m.1.plate)
        {
            return Err(Diagnostic::error("BAD_SCENE", name, "shows the plate, but the scene has none"));
        }
        for o in &mut s.objects {
            let bad = |m: &str| Err(Diagnostic::error("BAD_SCENE", &o.path, m));
            if o.poses.len() != 1 && o.poses.len() != n {
                return bad("needs one pose or one per frame");
            }
            if o.triangles.is_empty() {
                return bad("mesh has no triangles");
            }
            if o.triangles.iter().flatten().any(|&i| i as usize >= o.points.len()) {
                return bad("triangle index out of range");
            }
            if !o.colors.is_empty() && o.colors.len() != o.points.len() {
                return bad("needs one color per point, or none");
            }
            if !s.materials.contains_key(&o.material) {
                return bad("unknown material");
            }
        }
        let turned: Vec<bool> = s
            .objects
            .par_iter_mut()
            .map(|o| {
                let turned = crate::facing::turn_out(&o.points, &mut o.triangles) > 0;
                o.bvh = Bvh::build(&o.points, &o.triangles);
                turned
            })
            .collect();
        s.turned.extend(s.objects.iter().zip(turned).filter(|x| x.1).map(|(o, _)| o.path.clone()));
        Ok(s)
    }
    /// What there is to say about objects that were built inside out.
    pub fn inside_out(&self) -> Option<Diagnostic> {
        let (first, n) = (self.turned.first()?, self.turned.len());
        let more = if n > 12 { format!(" and {} more", n - 12) } else { String::new() };
        Some(Diagnostic::warning(
            "INSIDE_OUT",
            first,
            format!(
                "faces of {}{more} looked into the object and were turned: what is closed is solid inside, never outside. In Blender: Mesh > Normals > Recalculate Outside. A room that things happen in needs walls with a thickness, or an open side",
                self.turned[..n.min(12)].join(", ")
            ),
        ))
    }
    /// The object with this path. `at` is where the shot names it, for the error.
    pub fn object(&self, path: &str, at: &str) -> Result<&Object, Diagnostic> {
        self.objects.iter().find(|o| o.path == path).ok_or_else(|| {
            Diagnostic::error("UNKNOWN_PRIM", at, format!("no object '{path}'"))
                .with(self.objects.iter().map(|o| &o.path))
        })
    }
    /// The camera with this path. `at` is where the shot names it, for the error.
    pub fn camera(&self, path: &str, at: &str) -> Result<&Camera, Diagnostic> {
        self.cameras.iter().find(|o| o.path == path).ok_or_else(|| {
            Diagnostic::error("UNKNOWN_PRIM", at, format!("no camera '{path}'"))
                .with(self.cameras.iter().map(|o| &o.path))
        })
    }
    /// Shift an object and everything below it in the hierarchy.
    pub fn retime(&mut self, path: &str, frames: f64) -> Result<(), Diagnostic> {
        let below = format!("{path}/");
        let mut any = false;
        for o in self.objects.iter_mut().filter(|o| o.path == path || o.path.starts_with(&below)) {
            o.offset_frames = frames;
            any = true;
        }
        if any {
            Ok(())
        } else {
            Err(Diagnostic::error("UNKNOWN_PRIM", "/offset_frames", format!("no object at or below '{path}'"))
                .with(self.objects.iter().map(|o| &o.path)))
        }
    }
}

/// Where a line meets a mesh.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Fraction along the segment, or distance for `closest`.
    pub t: f64,
    pub triangle: u32,
    pub point: DVec3,
    pub normal: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    lo: DVec3,
    hi: DVec3,
    first: u32,
    count: u32,
}

/// The triangles of a mesh in a tree of boxes, for finding quickly what a line meets.
#[derive(Clone, Debug, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    tris: Vec<([DVec3; 3], u32)>,
}

impl Bvh {
    /// The tree for a mesh.
    pub fn build(points: &[DVec3], triangles: &[[u32; 3]]) -> Self {
        let mut b = Bvh {
            nodes: vec![],
            tris: triangles.iter().enumerate().map(|(i, t)| (t.map(|k| points[k as usize]), i as u32)).collect(),
        };
        let n = b.tris.len();
        b.split(0, n);
        b
    }
    fn split(&mut self, a: usize, z: usize) -> usize {
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for p in self.tris[a..z].iter().flat_map(|t| t.0) {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let id = self.nodes.len();
        self.nodes.push(BvhNode { lo, hi, first: a as u32, count: (z - a) as u32 });
        if z - a > 4 {
            let axis = (hi - lo).to_array().iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let key = |t: &([DVec3; 3], u32)| t.0[0][axis] + t.0[1][axis] + t.0[2][axis];
            let order = |x: &([DVec3; 3], u32), y: &([DVec3; 3], u32)| key(x).total_cmp(&key(y)).then(x.1.cmp(&y.1));
            let m = (a + z) / 2;
            // Which triangles go left is all that counts further up; only what becomes leaves has to stand in order.
            if z - a > 9 {
                self.tris[a..z].select_nth_unstable_by(m - a, order);
            } else {
                self.tris[a..z].sort_by(order);
            }
            self.split(a, m);
            let right = self.split(m, z);
            // Internal node: left child is id + 1, right child is stored in `first`.
            self.nodes[id].first = right as u32;
            self.nodes[id].count = 0;
        }
        id
    }
    /// First crossing of the segment `a + t (b - a)`, `t` in `[0, 1]`, from either side.
    pub fn segment(&self, a: DVec3, b: DVec3) -> Option<Hit> {
        let d = b - a;
        let inv = d.recip();
        let mut best: Option<Hit> = None;
        let mut limit = 1.0f64;
        let mut stack = [0u32; 64];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let i = stack[n] as usize;
            let node = &self.nodes[i];
            let (mut t0, mut t1) = (0.0f64, limit);
            for k in 0..3 {
                if d[k] == 0.0 {
                    if a[k] < node.lo[k] || a[k] > node.hi[k] {
                        t1 = -1.0;
                    }
                } else {
                    let (x, y) = ((node.lo[k] - a[k]) * inv[k], (node.hi[k] - a[k]) * inv[k]);
                    t0 = t0.max(x.min(y) - 1e-12);
                    t1 = t1.min(x.max(y) + 1e-12);
                }
            }
            if t0 > t1 {
                continue;
            }
            if node.count == 0 {
                stack[n] = node.first;
                stack[n + 1] = i as u32 + 1;
                n += 2;
                continue;
            }
            for (tri, id) in &self.tris[node.first as usize..(node.first + node.count) as usize] {
                let (e1, e2) = (tri[1] - tri[0], tri[2] - tri[0]);
                let p = d.cross(e2);
                let det = e1.dot(p);
                if det == 0.0 {
                    continue;
                }
                let s = a - tri[0];
                let u = s.dot(p) / det;
                let q = s.cross(e1);
                let v = d.dot(q) / det;
                let t = e2.dot(q) / det;
                if u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9 && t >= 0.0 && t <= limit {
                    limit = t;
                    best = Some(Hit { t, triangle: *id, point: a + d * t, normal: e1.cross(e2).normalize() });
                }
            }
        }
        best
    }
    /// How far from `a` a line along `way`, which is one long, goes through the surface, in order. An odd number of
    /// times: `a` is inside. Every face counts, also two that lie on each other, as where one box stands on another;
    /// where two faces share an edge, a line through that edge goes through one of them. A line that runs within a
    /// face, neither beside it nor through it, may count wrongly: ask along a way that no face has.
    pub fn crossings(&self, a: DVec3, way: DVec3) -> Vec<f64> {
        let x = way.any_orthonormal_vector();
        let y = way.cross(x);
        let mut out = vec![];
        if self.tris.is_empty() {
            return out;
        }
        let (mut stack, mut n) = ([0u32; 64], 1);
        while n > 0 {
            n -= 1;
            let i = stack[n] as usize;
            let node = &self.nodes[i];
            let (lo, hi, mut from, mut to) = (node.lo - a, node.hi - a, 0.0f64, f64::INFINITY);
            for k in 0..3 {
                let slack = 1e-9 * (lo[k].abs() + hi[k].abs());
                if way[k].abs() < 1e-12 {
                    if lo[k] > slack || hi[k] < -slack {
                        to = -1.0;
                    }
                    continue;
                }
                let (u, v) = ((lo[k] - slack) / way[k], (hi[k] + slack) / way[k]);
                from = from.max(u.min(v));
                to = to.min(u.max(v));
            }
            if from > to {
                continue;
            }
            if node.count == 0 {
                stack[n] = node.first;
                stack[n + 1] = i as u32 + 1;
                n += 2;
                continue;
            }
            for (corners, _) in &self.tris[node.first as usize..(node.first + node.count) as usize] {
                // Seen along the line, which is then the origin. An edge is always worked out from its lower end: so
                // two faces that share it agree to the last bit.
                let [p, q, r] = corners.map(|c| {
                    let c = c - a;
                    DVec3::new(c.dot(x), c.dot(y), c.dot(way))
                });
                let beside = |p: DVec3, q: DVec3| {
                    let (p, q) = if p.y > q.y { (q, p) } else { (p, q) };
                    (p.y > 0.0) != (q.y > 0.0) && p.x - p.y * ((q.x - p.x) / (q.y - p.y)) > 0.0
                };
                if !(beside(p, q) ^ beside(q, r) ^ beside(r, p)) {
                    continue;
                }
                let m = (q - p).cross(r - p);
                let t = if m.z == 0.0 { p.z } else { p.z + (m.x * p.x + m.y * p.y) / m.z };
                let t = t.clamp(p.z.min(q.z).min(r.z), p.z.max(q.z).max(r.z));
                if t > 0.0 {
                    out.push(t);
                }
            }
        }
        out.sort_by(f64::total_cmp);
        out
    }
    /// Whether a point is inside. In an odd direction, so that the line seldom runs along a face.
    pub fn holds(&self, p: DVec3) -> bool {
        self.crossings(p, DVec3::new(0.9341, 0.2917, 0.2059).normalize()).len() % 2 == 1
    }
    /// Closest surface point within `radius`.
    pub fn closest(&self, x: DVec3, radius: f64) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut limit = radius;
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i as usize];
            if x.clamp(node.lo, node.hi).distance(x) > limit {
                continue;
            }
            if node.count == 0 {
                stack.push(node.first);
                stack.push(i + 1);
                continue;
            }
            for (tri, id) in &self.tris[node.first as usize..(node.first + node.count) as usize] {
                let p = closest_on_triangle(x, tri);
                let t = p.distance(x);
                if t <= limit {
                    limit = t;
                    best = Some(Hit {
                        t,
                        triangle: *id,
                        point: p,
                        normal: (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize(),
                    });
                }
            }
        }
        best
    }
    /// How far the surface is from `x`, if within `radius`: `closest` for callers who need the distance alone. The
    /// nearer box is opened first, so most triangles are never looked at; the answer is the least over all of them,
    /// whatever the order.
    pub fn distance(&self, x: DVec3, radius: f64) -> Option<f64> {
        self.distance_from(x, radius, &mut None)
    }
    /// `distance` for one point after another: `last` is which triangle was nearest to the one before, and is asked
    /// first. The answer does not depend on it, only how soon it is found: the nearest triangle of a neighbor is mostly
    /// the nearest here too, and then every box farther than it stays shut.
    pub fn distance_from(&self, x: DVec3, radius: f64, last: &mut Option<u32>) -> Option<f64> {
        let away = |i: u32| {
            let n = &self.nodes[i as usize];
            x.clamp(n.lo, n.hi).distance_squared(x)
        };
        // Boxes may be left out only when they are farther by more than rounding.
        let square = |t: f64| t * t * (1.0 + 1e-9);
        // The root comes last: distances are compared by their squares until then.
        let (mut best, mut most) = (f64::INFINITY, square(radius));
        if let Some(i) = *last {
            best = closest_on_triangle(x, &self.tris[i as usize].0).distance_squared(x);
            most = most.min(best * (1.0 + 1e-9));
        }
        // Halving gives a tree of at most 32 floors, and each leaves one box waiting.
        let mut stack = [(0u32, 0.0f64); 64];
        stack[0] = (0, away(0));
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let (i, far) = stack[n];
            if far > most {
                continue;
            }
            let node = &self.nodes[i as usize];
            if node.count == 0 {
                let (a, b) = ((i + 1, away(i + 1)), (node.first, away(node.first)));
                let (near, other) = if a.1 <= b.1 { (a, b) } else { (b, a) };
                if other.1 <= most {
                    stack[n] = other;
                    n += 1;
                }
                if near.1 <= most {
                    stack[n] = near;
                    n += 1;
                }
                continue;
            }
            for (k, (tri, _)) in (node.first..).zip(&self.tris[node.first as usize..(node.first + node.count) as usize])
            {
                // The triangle's own box first: most triangles of a leaf end here.
                if x.clamp(tri[0].min(tri[1]).min(tri[2]), tri[0].max(tri[1]).max(tri[2])).distance_squared(x) > most {
                    continue;
                }
                let t = closest_on_triangle(x, tri).distance_squared(x);
                if t < best {
                    best = t;
                    *last = Some(k);
                    most = most.min(t * (1.0 + 1e-9));
                }
            }
        }
        let t = best.sqrt();
        (t <= radius).then_some(t)
    }
}

/// Ericson, Real-Time Collision Detection, 5.1.5.
fn closest_on_triangle(p: DVec3, &[a, b, c]: &[DVec3; 3]) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let k = 1.0 / (va + vb + vc);
    a + ab * (vb * k) + ac * (vc * k)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Two boxes in one mesh, one on the other, asked from points that lie exactly over and beside their corners, edges
    /// and diagonals: a point is inside where the count is odd.
    #[test]
    fn a_line_counts_every_face_once() {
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
        let points: Vec<DVec3> = [0.0, 1.0]
            .iter()
            .flat_map(|z| (0..8).map(move |k| DVec3::new((k & 1) as f64, (k >> 1 & 1) as f64, (k >> 2) as f64 + z)))
            .collect();
        let triangles: Vec<[u32; 3]> =
            [0, 8].iter().flat_map(|from| sides.map(|t: [u32; 3]| t.map(|k| k + from))).collect();
        let tree = Bvh::build(&points, &triangles);
        for (z, count) in [(-0.5, 4), (0.5, 3), (1.5, 1), (2.5, 0)] {
            assert_eq!(tree.crossings(DVec3::new(0.5, 0.5, z), DVec3::Z).len(), count, "from {z}");
        }
        let c = tree.crossings(DVec3::new(0.3, 0.2, -1.0), DVec3::Z);
        assert!(c.iter().zip([1.0, 2.0, 2.0, 3.0]).all(|(a, b)| (a - b).abs() < 1e-12), "{c:?}");
        for way in [
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::new(1.0, 1.0, 0.0).normalize(),
            DVec3::new(-1.0, 1.0, 1.0).normalize(),
            DVec3::new(0.3, -0.7, 0.2).normalize(),
        ] {
            for k in 0..9 * 9 * 13 {
                let p = DVec3::new((k % 9) as f64, (k / 9 % 9) as f64, (k / 81) as f64) * 0.25 - 0.5;
                // On the surface either answer is right, and a line within a face goes through it nowhere in
                // particular.
                if way.to_array().iter().zip(p.to_array()).any(|(w, p)| *w == 0.0 && p.fract() == 0.0) {
                    continue;
                }
                let far = |x: f64, to: f64| x.min(to - x);
                let deep = far(p.x, 1.0).min(far(p.y, 1.0)).min(far(p.z, 2.0));
                if deep != 0.0 && p.z != 1.0 {
                    assert_eq!(tree.crossings(p, way).len() % 2 == 1, deep > 0.0, "{p:?} along {way:?}");
                }
            }
        }
    }
    #[test]
    fn the_tree_is_that_of_a_full_sort() {
        fn sorted(tris: &mut [([DVec3; 3], u32)]) {
            if tris.len() <= 4 {
                return;
            }
            let (lo, hi) = tris
                .iter()
                .flat_map(|t| t.0)
                .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(p), hi.max(p)));
            let axis = (hi - lo).to_array().iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let key = |t: &([DVec3; 3], u32)| t.0[0][axis] + t.0[1][axis] + t.0[2][axis];
            tris.sort_by(|x, y| key(x).total_cmp(&key(y)).then(x.1.cmp(&y.1)));
            let (left, right) = tris.split_at_mut(tris.len() / 2);
            sorted(left);
            sorted(right);
        }
        // Every count up to 60, and on a coarse raster, so that many triangles have the same place.
        for n in (1..60u32).chain([1000, 4097]) {
            let mut x = n;
            let mut next = || {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                f64::from(x >> 28)
            };
            let points: Vec<DVec3> = (0..3 * n).map(|_| DVec3::new(next(), next(), next())).collect();
            let triangles: Vec<[u32; 3]> = (0..n).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
            let mut full: Vec<_> =
                triangles.iter().enumerate().map(|(i, t)| (t.map(|k| points[k as usize]), i as u32)).collect();
            sorted(&mut full);
            assert!(Bvh::build(&points, &triangles).tris == full, "{n} triangles");
        }
    }
    #[test]
    fn the_distance_is_the_least_over_all_triangles() {
        for (n, coarse) in [(1u32, false), (5, false), (300, true), (4097, false)] {
            let mut x = n;
            let mut next = || {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                if coarse { f64::from(x >> 29) } else { f64::from(x >> 8) * 8.0 / 16777216.0 }
            };
            let mut point = |scale: f64| DVec3::new(next(), next(), next()) * scale;
            // Small triangles, as in a mesh; on a coarse raster many share a corner, so that several are equally near.
            let points: Vec<DVec3> = (0..n)
                .flat_map(|_| {
                    let at = point(1.0);
                    [at, at + point(0.1), at + point(0.1)]
                })
                .collect();
            let triangles: Vec<[u32; 3]> = (0..n).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
            let tree = Bvh::build(&points, &triangles);
            let mut last = None;
            for _ in 0..500 {
                let at = point(1.0);
                let least = tree
                    .tris
                    .iter()
                    .map(|(t, _)| closest_on_triangle(at, t).distance(at))
                    .fold(f64::INFINITY, f64::min);
                for radius in [0.05, 0.3, 100.0] {
                    assert_eq!(
                        tree.distance(at, radius),
                        (least <= radius).then_some(least),
                        "{n} triangles, {at}, {radius}"
                    );
                    assert_eq!(
                        tree.distance_from(at, radius, &mut last),
                        (least <= radius).then_some(least),
                        "{n} triangles, {at}, {radius}, from another"
                    );
                }
            }
        }
    }
    #[test]
    fn footage_is_found_after_the_folder_moved() {
        let home = std::env::temp_dir().join(format!("stoked-footage-{}", std::process::id()));
        let (old, new) = (home.join("old/shot"), home.join("new/shot"));
        std::fs::create_dir_all(old.join("match/plate")).unwrap();
        for name in ["match/plate/plate_0007.png", "match/front.png"] {
            std::fs::write(old.join(name), "").unwrap();
        }
        let scene = |plate: std::path::PathBuf, front: std::path::PathBuf| {
            Scene::parse(&serde_json::json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [7, 8], "size": [2, 2], "ambient": [0, 0, 0],
            "plate": {"image": plate, "p": [0, 0, 0], "q": [0, 0, 0, 1], "tan": [1, 1], "center": [0, 0]}, "front": front, "materials": {}, "objects": [], "cameras": [], "lights": []}).to_string()).unwrap()
        };
        let mut full = scene(old.join("match/plate/plate_####.png"), old.join("match/front.png"));
        full.find_footage(&old, &[7]).unwrap();
        assert_eq!(full.plate.as_ref().unwrap().image, old.join("match/plate/plate_####.png"));
        std::fs::create_dir_all(home.join("new")).unwrap();
        std::fs::rename(&old, &new).unwrap();
        // Names written in full in the old place, and names relative to the scene.
        for mut s in [
            scene(old.join("match/plate/plate_####.png"), old.join("match/front.png")),
            scene("match/plate/plate_####.png".into(), "match/front.png".into()),
        ] {
            s.find_footage(&new, &[7]).unwrap();
            assert_eq!(
                (s.plate.as_ref().unwrap().file(7), s.front.clone().unwrap()),
                (new.join("match/plate/plate_0007.png"), new.join("match/front.png"))
            );
            // One frame of a moving plate is missing: said by name, before anything is simulated.
            let e = s.find_footage(&new, &[7, 8]).unwrap_err();
            assert!(e.code == "NO_FOOTAGE" && format!("{e:?}").contains("plate_0008.png"), "{e:?}");
        }
        let gone = scene("match/plate/plate_####.png".into(), old.join("match/other.png"))
            .find_footage(&new, &[7])
            .unwrap_err();
        assert!(format!("{gone:?}").contains(&old.join("match/other.png").display().to_string()), "{gone:?}");
        // What footage.json beside the set says about it comes with the error; without the file nothing does.
        assert!(gone.alternatives.is_empty(), "{gone:?}");
        std::fs::write(new.join("footage.json"), r#"{"without_film": "run make_plate.py"}"#).unwrap();
        let gone =
            scene("match/plate/plate_####.png".into(), "match/other.png".into()).find_footage(&new, &[7]).unwrap_err();
        assert_eq!(gone.alternatives, ["run make_plate.py"]);
        std::fs::remove_dir_all(&home).unwrap();
    }
}
