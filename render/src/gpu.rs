//! Metal path tracer. The shader is compiled at runtime by the OS, so building
//! Stoked needs no Metal toolchain.
use crate::Layer;
use crate::{Settings, Smoke, SmokeLight, draw_bits, fire_lights, spark_segments};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use std::{mem::size_of, ptr::NonNull};
use stoked_core::{
    Diagnostic,
    scene::{Camera, Scene},
    time::Clock,
};
use stoked_sim::detail::{CurdsInfo, swirls};
use stoked_sim::{Track, grains::Grit, water_surface::Drawn};

// For tests that keep the books of light: what each cell sends on, gets from the second bounce, and from all later
// ones.
#[cfg(test)]
thread_local! {
/// How often the light is worked over on wide cells and on half cells, in place of what is usual: to tell a solver that has not settled from a method that is wrong.
/// STOKED_LIGHT_ROUNDS=WIDE,HALF,OVER sets it for a whole run of the tests.
pub static SOLVE: std::cell::Cell<Option<(usize, usize, f32)>> = std::cell::Cell::new(std::env::var("STOKED_LIGHT_ROUNDS").ok().map(|s| { let n: Vec<f32> = s.split(',').map(|x| x.parse().expect("WIDE,HALF,OVER")).collect(); (n[0] as usize, n[1] as usize, n[2]) }));
pub static BOOKS: std::cell::RefCell<Option<Vec<Buffer>>> = const { std::cell::RefCell::new(None) }; }

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Bytes of a material: color, then roughness and so on, then what a plate throws back.
const MAT: usize = 48;

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    cam: [[f32; 4]; 4],
    lens: [f32; 4],
    ambient: [f32; 4],
    size: [u32; 4],
    counts: [u32; 4],
    zenith: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PlateInfo {
    axes: [[f32; 4]; 3],
    p: [f32; 4],
    lens: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Instance {
    rows: [[f32; 4]; 3],
    ids: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SmokeInfo {
    lo: [f32; 4],
    inv: [f32; 4],
    look: [f32; 4],
    albedo: [f32; 4],
    from: [f32; 4],
    to: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ViewInfo {
    size: [u32; 4],
    cam: [[f32; 4]; 4],
    lens: [f32; 4],
}
/// Most bodies of smoke in one picture. Keep in step with trace.metal.
const BODIES: usize = 8;
/// One level of the wide cells in which light spreads by diffusion: how many, where they begin in the buffers; how
/// wide, then the least resistance to light.
#[repr(C)]
#[derive(Clone, Copy)]
struct Wide {
    n: [u32; 4],
    h: [f32; 4],
}
/// One body of smoke on the GPU. `shade` holds how much smoke hides each lamp, `light` the light it scatters.
struct Body {
    info: SmokeInfo,
    gas: Texture,
    tint: Texture,
    shade: Texture,
    rough: Texture,
    light: Texture,
    /// Where the bounces are worked out.
    followed: Option<Followed>,
    half: [usize; 3],
    curds: Option<(CurdsInfo, [Texture; 3])>,
    /// The bodies that reach into its box, a bit for each. If there are any: box, gas, tint and shade of all smoke in
    /// the box, which its light is worked out from.
    others: u32,
    whole: Option<(SmokeInfo, [Texture; 3])>,
}
impl Body {
    /// Box, gas, tint and shade to work out light from.
    fn lit_by(&self) -> (&SmokeInfo, &Texture, &Texture, &Texture) {
        match &self.whole {
            Some((i, [g, t, s])) => (i, g, t, s),
            None => (&self.info, &self.gas, &self.tint, &self.shade),
        }
    }
}
/// `rest` and `seen` for the march: light without the first four lamps, and how much of each is seen. `later`: light
/// that bounced more than once. `raw`: the first two before they are spread, then the light that comes to each cell
/// unscattered and which way it goes. `sky`: light from sky and ground without the smoke close by; the way it comes
/// from and how fast it dies away.
struct Followed {
    rest: Texture,
    seen: Texture,
    later: Texture,
    raw: [Texture; 9],
    sky: [Texture; 2],
}
fn zenith(scene: &Scene) -> [f32; 4] {
    let [r, g, b] = scene.zenith.unwrap_or(scene.ambient).map(|x| x as f32);
    [r, g, b, 0.]
}
/// Matches `MTLAccelerationStructureInstanceDescriptor`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AccelInstance {
    columns: [[f32; 3]; 4],
    options: u32,
    mask: u32,
    table: u32,
    index: u32,
}

/// The programs of one way to light smoke. `followed`: what only the bounces need.
struct Kit {
    pipeline: Pipeline,
    resolve: Pipeline,
    smooth: Pipeline,
    speckle: Pipeline,
    light: Pipeline,
    spread: Pipeline,
    gather: Pipeline,
    gather_all: Pipeline,
    join: Pipeline,
    shade: Pipeline,
    lay: [Pipeline; 4],
    followed: Option<Bounces>,
}
struct Bounces {
    again: Pipeline,
    both: Pipeline,
    diffusion: [Pipeline; 11],
    #[cfg(test)]
    tell: Pipeline,
}

/// Matches `Grid` in lay.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct LaidGrid {
    n: [u32; 4],
    blocks: [u32; 4],
    volume: f32,
    pad: [u32; 3],
}
/// Matches `Veil` in lay.metal: where the camera is and how long a stride is; the corner of the grid and its cells.
#[repr(C)]
#[derive(Clone, Copy)]
struct Veil {
    eye: [f32; 4],
    origin: [f32; 4],
    n: [u32; 4],
}
/// Smoke whose cells lie in the GPU's memory.
pub(crate) struct Fires<'a> {
    gpu: &'a Gpu,
    kit: &'a Kit,
    cells: &'a Buffer,
}
impl Fires<'_> {
    /// Glow, place and weight of every block that burns, in order, and the first and last cell that shows.
    /// `fire_lights` says what they mean.
    pub(crate) fn find(
        &self,
        n: [usize; 3],
        [faint, dark]: [u16; 2],
        volume: f32,
    ) -> Result<(Vec<[f32; 8]>, [glam::Vec3; 2]), Diagnostic> {
        let b = n.map(|x| x.div_ceil(4));
        let four = |v: [usize; 3], w: u16| [v[0] as u32, v[1] as u32, v[2] as u32, w as u32];
        let g = LaidGrid { n: four(n, faint), blocks: four(b, dark), volume, pad: [0; 3] };
        let rows = b[1] * b[2];
        let d = &self.gpu.device;
        let count = upload(d, &vec![0u32; rows + 1])?;
        let span = upload(d, &[u32::MAX, u32::MAX, u32::MAX, 0, 0, 0])?;
        let sums = d
            .newBufferWithLength_options(rows * b[0] * 32, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("buffer", "out of memory"))?;
        self.gpu.lay(&self.kit.lay[1], &g, &[self.cells, self.cells, &sums, &count, &span], &[], b)?;
        // SAFETY: shared memory of that size, and the GPU is done with it.
        let (first, seen) = unsafe {
            (
                std::slice::from_raw_parts_mut(count.contents().as_ptr().cast::<u32>(), rows + 1),
                std::slice::from_raw_parts(span.contents().as_ptr().cast::<u32>(), 6),
            )
        };
        let mut sum = 0;
        for c in first.iter_mut() {
            let own = *c;
            *c = sum;
            sum += own;
        }
        let whole = |k: usize| glam::Vec3::new(seen[k] as f32, seen[k + 1] as f32, seen[k + 2] as f32);
        let span =
            if seen[0] == u32::MAX { [glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY] } else { [whole(0), whole(3)] };
        if sum == 0 {
            return Ok((vec![], span));
        }
        let out = upload(d, &vec![[0f32; 8]; sum as usize])?;
        self.gpu.lay(&self.kit.lay[2], &g, &[&sums, &count, &out], &[], [rows, 1, 1])?;
        // SAFETY: as above.
        Ok((
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 8]>(), sum as usize) }.to_vec(),
            span,
        ))
    }
}
/// The renderer with one set loaded on the graphics card.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Stands in for smoke when there is none.
    nothing: Texture,
    /// The pattern of the small eddies.
    swirls: Texture,
    vertices: Buffer,
    paint: Buffer,
    indices: Buffer,
    materials: Buffer,
    lamps: Buffer,
    /// Nanoseconds the GPU spent tracing, denoising and on smoke, summed over all frames.
    pub busy: [std::sync::atomic::AtomicU64; 3],
    meshes: Vec<Accel>,
    ids: Vec<[u32; 4]>,
    lamp_count: u32,
    plate: PlateInfo,
    footage: Texture,
    /// Width, and light times cover with cover last, of the footage in front.
    front: Option<(usize, Vec<[f32; 4]>)>,
}

// SAFETY: finished pipelines never change, and Metal lets any thread use them.
unsafe impl Send for Kit {}
unsafe impl Sync for Kit {}
/// The renderer's programs for smoke lit this way. They are the same for every scene, so each set is made once, when a
/// picture first needs it.
fn kernels(light: SmokeLight) -> Result<&'static Kit, Diagnostic> {
    static MADE: [std::sync::OnceLock<Result<Kit, Diagnostic>>; 2] = [const { std::sync::OnceLock::new() }; 2];
    MADE[light as usize]
        .get_or_init(|| {
            autoreleasepool(|_| {
                let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
                if !device.supportsRaytracing() {
                    return Err(fail("device", "no ray tracing support"));
                }
                let (says, smoke) = match light {
                    SmokeLight::Followed => ("constant bool FOLLOWED = true;\n", include_str!("smoke_followed.metal")),
                    SmokeLight::Fitted => ("constant bool FOLLOWED = false;\n", include_str!("smoke.metal")),
                };
                let trace = include_str!("trace.metal");
                let begin = trace
                    .find("using namespace")
                    .and_then(|a| trace[a..].find('\n').map(|b| a + b + 1))
                    .expect("trace.metal names its namespaces");
                let text = [
                    &trace[..begin],
                    says,
                    &trace[begin..],
                    stoked_sim::detail::CURDS,
                    smoke,
                    include_str!("smoke_together.metal"),
                ]
                .concat();
                let lib = device
                    .newLibraryWithSource_options_error(&NSString::from_str(&text), None)
                    .map_err(|e| fail("shader", e.localizedDescription()))?;
                let compile = |name: &str| -> Result<Pipeline, Diagnostic> {
                    let f = lib
                        .newFunctionWithName(&NSString::from_str(name))
                        .ok_or_else(|| fail("shader", "missing function"))?;
                    device
                        .newComputePipelineStateWithFunction_error(&f)
                        .map_err(|e| fail("pipeline", e.localizedDescription()))
                };
                let laying = device
                    .newLibraryWithSource_options_error(&NSString::from_str(include_str!("lay.metal")), None)
                    .map_err(|e| fail("shader", e.localizedDescription()))?;
                let lay = |name: &str| -> Result<Pipeline, Diagnostic> {
                    let f = laying
                        .newFunctionWithName(&NSString::from_str(name))
                        .ok_or_else(|| fail("shader", "missing function"))?;
                    device
                        .newComputePipelineStateWithFunction_error(&f)
                        .map_err(|e| fail("pipeline", e.localizedDescription()))
                };
                let followed = if light == SmokeLight::Fitted {
                    None
                } else {
                    Some(Bounces {
                        again: compile("bounce_again")?,
                        both: compile("both_lights")?,
                        #[cfg(test)]
                        tell: compile("tell")?,
                        diffusion: [
                            compile("collect_light")?,
                            compile("find_walls")?,
                            compile("widen")?,
                            compile("ease_of")?,
                            compile("feed")?,
                            compile("settle")?,
                            compile("left_over")?,
                            compile("hand_up")?,
                            compile("begin_fine")?,
                            compile("settle_fine")?,
                            compile("small_diffuse")?,
                        ],
                    })
                };
                Ok(Kit {
                    pipeline: compile("trace")?,
                    resolve: compile("resolve")?,
                    smooth: compile("smooth_pass")?,
                    shade: compile("shade_smoke")?,
                    light: compile("light_smoke")?,
                    spread: compile("spread_light")?,
                    gather: compile("gather")?,
                    gather_all: compile("gather_all")?,
                    join: compile("join_smoke")?,
                    lay: [lay("lay_smoke")?, lay("find_fire")?, lay("list_fire")?, lay("veil")?],
                    speckle: compile("speckle")?,
                    followed,
                })
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}
/// Builds all forms of the renderer's programs, for both ways to light smoke, and waits for them. The seconds the
/// longest took; 0 if they were there.
#[cfg(target_os = "linux")]
pub fn build_ahead() -> Result<f64, Diagnostic> {
    std::thread::scope(|s| {
        [SmokeLight::Fitted, SmokeLight::Followed]
            .map(|l| s.spawn(move || kernels(l).map(|_| ())))
            .into_iter()
            .try_for_each(|t| t.join().expect("a compiler's thread"))
    })?;
    stoked_nvidia::built().map_err(|e| fail("ray tracing program", e))
}
/// Makes the renderer's programs beside other work: a first start takes seconds for it. They are the ones for fitted
/// smoke, as most shots need. The thread is waited for when the guard goes; what went wrong is told by the first
/// picture.
pub fn warm() -> Warm {
    Warm(Some(std::thread::spawn(|| {
        let _ = kernels(SmokeLight::Fitted);
    })))
}
pub struct Warm(Option<std::thread::JoinHandle<()>>);
impl Drop for Warm {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            let _ = t.join();
        }
    }
}

// SAFETY: devices, queues, pipelines and acceleration structures are documented as
// thread safe, and the shared buffers are never written after `new` returns.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

#[derive(Default)]
struct Heaps {
    meshes: Vec<Accel>,
    ids: Vec<[u32; 4]>,
    buffers: Option<[Buffer; 5]>,
    corners: usize,
}
impl Heaps {
    fn pick<'a>(&'a self, i: usize, other: &'a Buffer) -> &'a Buffer {
        self.buffers.as_ref().map_or(other, |b| &b[i])
    }
}

fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string()).with(["--device cpu"])
}
/// The scene's plate as a texture of light, or one black pixel.
fn footage(
    device: &ProtocolObject<dyn MTLDevice>,
    scene: &Scene,
    frame: i32,
) -> Result<(PlateInfo, Texture), Diagnostic> {
    let bad = |e: String| {
        Diagnostic::error(
            "BAD_PLATE",
            scene.plate.as_ref().map_or(String::new(), |p| p.file(frame).display().to_string()),
            e,
        )
    };
    let (mut info, mut wide, mut high, mut light) = (PlateInfo::default(), 1, 1, vec![half::f16::ZERO; 4]);
    if let Some(p) = &scene.plate {
        let file = std::fs::File::open(p.file(frame)).map_err(|e| bad(e.to_string()))?;
        let mut png = png::Decoder::new(std::io::BufReader::new(file)).read_info().map_err(|e| bad(e.to_string()))?;
        let mut raw = vec![0; png.output_buffer_size().ok_or_else(|| bad("too large".into()))?];
        let got = png.next_frame(&mut raw).map_err(|e| bad(e.to_string()))?;
        // Alpha, if there is any, says how much the footage covers there: soft edges of a cut-out.
        let wide_as = match (got.color_type, got.bit_depth) {
            (png::ColorType::Rgb, png::BitDepth::Sixteen) => 6,
            (png::ColorType::Rgba, png::BitDepth::Sixteen) => 8,
            _ => return Err(bad("expected 16-bit RGB or RGBA".into())),
        };
        (wide, high) = (got.width as usize, got.height as usize);
        light = raw
            .chunks_exact(wide_as)
            .flat_map(|c| {
                [0, 2, 4, 6].map(|i| {
                    half::f16::from_f32(if i < wide_as {
                        u16::from_be_bytes([c[i], c[i + 1]]) as f32 / 65535.0 * if i == 6 { 1.0 } else { 8.0 }
                    } else {
                        1.0
                    })
                })
            })
            .collect();
        let m = glam::DMat3::from_quat(p.q.normalize()).as_mat3();
        let [tx, ty] = p.tan.map(|x| x as f32);
        info = PlateInfo {
            axes: [m.x_axis, m.y_axis, m.z_axis].map(|v| v.extend(0.0).to_array()),
            p: p.p.as_vec3().extend(0.0).to_array(),
            lens: [tx, ty, p.center[0] as f32, p.center[1] as f32],
        };
    }
    // SAFETY: plain numbers; the slice holds exactly the region described, eight bytes per pixel.
    let texture = unsafe {
        let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA16Float,
            wide,
            high,
            false,
        );
        let t = device.newTextureWithDescriptor(&d).ok_or_else(|| fail("plate", "out of memory"))?;
        let all = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: size(wide, high) };
        assert_eq!(light.len(), wide * high * 4);
        t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(all, 0, NonNull::from(light.as_slice()).cast(), wide * 8);
        t
    };
    Ok((info, texture))
}
/// The footage in front of everything, or nothing.
fn in_front(scene: &Scene) -> Result<Option<(usize, Vec<[f32; 4]>)>, Diagnostic> {
    let Some(path) = &scene.front else { return Ok(None) };
    let bad = |e: String| Diagnostic::error("BAD_FRONT", path.display().to_string(), e);
    let file = std::fs::File::open(path).map_err(|e| bad(e.to_string()))?;
    let mut png = png::Decoder::new(std::io::BufReader::new(file)).read_info().map_err(|e| bad(e.to_string()))?;
    let mut raw = vec![0; png.output_buffer_size().ok_or_else(|| bad("too large".into()))?];
    let got = png.next_frame(&mut raw).map_err(|e| bad(e.to_string()))?;
    if (got.color_type, got.bit_depth) != (png::ColorType::Rgba, png::BitDepth::Sixteen) {
        return Err(bad("expected 16-bit RGBA".into()));
    }
    let all = raw
        .chunks_exact(8)
        .map(|c| {
            let v = |i: usize| u16::from_be_bytes([c[2 * i], c[2 * i + 1]]) as f32 / 65535.0;
            let a = v(3);
            [v(0) * 8.0 * a, v(1) * 8.0 * a, v(2) * 8.0 * a, a]
        })
        .collect();
    Ok(Some((got.width as usize, all)))
}
/// Where a camera that has turned since the footage in front was cut finds a point of its picture in that footage. Both
/// are given as shares of the picture, right and down.
fn turned(from: glam::DQuat, now: glam::DQuat, camera: &Camera, aspect: f64) -> impl Fn(f32, f32) -> (f32, f32) {
    let (turn, high) = (glam::DMat3::from_quat(from.inverse() * now), (camera.vfov_rad * 0.5).tan());
    let (tan, shift) = (glam::DVec2::new(high * aspect, high), glam::DVec2::from(camera.shift));
    move |x, y| {
        let at = glam::DVec2::new(2.0 * x as f64 - 1.0, 1.0 - 2.0 * y as f64);
        let d = turn * ((at + shift) * tan).extend(-1.0);
        // What lies behind the camera of then is past every edge.
        let at = d.truncate() / (-d.z).max(1e-9) / tan - shift;
        ((0.5 + 0.5 * at.x) as f32, (0.5 - 0.5 * at.y) as f32)
    }
}
/// Lay soft-edged footage over a finished picture. Each pixel takes the average of the part of the image it covers;
/// `place` says where that lies, as shares of the picture, if not in the same place. Past its edge the footage goes on
/// as at the edge.
fn cover_with(
    out: &mut [[f32; 3]],
    w: usize,
    (wide, image): &(usize, Vec<[f32; 4]>),
    place: Option<&dyn Fn(f32, f32) -> (f32, f32)>,
) {
    let (h, high) = (out.len() / w, image.len() / wide);
    let (kx, ky) = (*wide as f32 / w as f32, high as f32 / h as f32);
    for (i, o) in out.iter_mut().enumerate() {
        let (mut x0, mut y0) = ((i % w) as f32 * kx, (i / w) as f32 * ky);
        if let Some(place) = place {
            let (x, y) = place(((i % w) as f32 + 0.5) / w as f32, ((i / w) as f32 + 0.5) / h as f32);
            let in_picture = |v: f32, size: usize, k: f32| (v * size as f32 - 0.5 * k).clamp(0.0, size as f32 - k);
            (x0, y0) = (in_picture(x, *wide, kx), in_picture(y, high, ky));
        }
        let (x1, y1) = (x0 + kx, y0 + ky);
        let mut sum = [0f32; 4];
        for y in y0 as usize..(y1.ceil() as usize).min(high) {
            for x in x0 as usize..(x1.ceil() as usize).min(*wide) {
                let part = ((x + 1) as f32).min(x1) - (x as f32).max(x0);
                let part = part * (((y + 1) as f32).min(y1) - (y as f32).max(y0)) / (kx * ky);
                for (s, v) in sum.iter_mut().zip(image[y * wide + x]) {
                    *s += part * v;
                }
            }
        }
        for (o, v) in o.iter_mut().zip(sum) {
            *o = *o * (1.0 - sum[3]) + v;
        }
    }
}
fn size(width: usize, height: usize) -> MTLSize {
    MTLSize { width, height, depth: 1 }
}

fn upload<T: Copy>(d: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Result<Buffer, Diagnostic> {
    // Metal rejects empty buffers.
    let bytes = size_of_val(data).max(16);
    let b = d
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| fail("buffer", "out of memory"))?;
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast(), size_of_val(data));
    }
    Ok(b)
}

fn volume(
    d: &ProtocolObject<dyn MTLDevice>,
    n: [usize; 3],
    levels: usize,
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
) -> Result<Texture, Diagnostic> {
    let t = MTLTextureDescriptor::new();
    t.setTextureType(MTLTextureType::Type3D);
    t.setPixelFormat(format);
    t.setUsage(usage);
    t.setStorageMode(MTLStorageMode::Shared);
    unsafe {
        t.setWidth(n[0]);
        t.setHeight(n[1]);
        t.setDepth(n[2]);
        t.setMipmapLevelCount(levels);
    }
    d.newTextureWithDescriptor(&t).ok_or_else(|| fail("texture", "out of memory"))
}

/// A volume holding `data`, one item per cell.
fn filled<T>(
    d: &ProtocolObject<dyn MTLDevice>,
    n: [usize; 3],
    format: MTLPixelFormat,
    data: &[T],
) -> Result<Texture, Diagnostic> {
    let t = volume(d, n, 1, format, MTLTextureUsage::ShaderRead)?;
    assert_eq!(data.len(), n.iter().product::<usize>());
    let region =
        MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: n[0], height: n[1], depth: n[2] } };
    // SAFETY: the slice holds exactly the region described.
    unsafe {
        t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            region,
            0,
            0,
            NonNull::from(data).cast(),
            n[0] * size_of::<T>(),
            n[0] * n[1] * size_of::<T>(),
        );
    }
    Ok(t)
}

fn finish(c: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), Diagnostic> {
    c.commit();
    c.waitUntilCompleted();
    match c.error() {
        Some(e) => Err(fail("command buffer", e.localizedDescription())),
        None => Ok(()),
    }
}

struct Wet {
    mesh: Accel,
    skin: Buffer,
    index: Buffer,
    soaked: Option<Buffer>,
    look: WetInfo,
}
/// Matches `Wet` in trace.metal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WetInfo {
    clear: [f32; 4],
    murk: [f32; 4],
    soak: [f32; 4],
    id: i32,
    rough: f32,
    pad: [i32; 2],
    from: [f32; 4],
    cells: [i32; 4],
    keeps: [f32; 4],
}

/// At each point, the mean direction its triangles face, larger ones counting more. Points in the same place that were
/// torn apart later still count as one.
fn smooth_normals(points: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let v = |i: u32| glam::Vec3::from(points[i as usize]);
    let mut sums = vec![glam::Vec3::ZERO; points.len()];
    for t in triangles {
        let n = (v(t[1]) - v(t[0])).cross(v(t[2]) - v(t[0]));
        for i in t {
            sums[*i as usize] += n;
        }
    }
    let mut first = std::collections::HashMap::with_capacity(points.len());
    let one: Vec<usize> =
        points.iter().enumerate().map(|(i, p)| *first.entry(p.map(f32::to_bits)).or_insert(i)).collect();
    for i in 0..points.len() {
        if one[i] != i {
            let s = sums[i];
            sums[one[i]] += s;
        }
    }
    one.iter().map(|i| sums[*i].normalize_or_zero().to_array()).collect()
}

impl Gpu {
    /// One of the kernels in lay.metal, start to end.
    fn lay<T>(
        &self,
        kernel: &Pipeline,
        g: &T,
        buffers: &[&Buffer],
        textures: &[&Texture],
        threads: [usize; 3],
    ) -> Result<(), Diagnostic> {
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        enc.setComputePipelineState(kernel);
        // SAFETY: the callers list buffers and textures in the order of the kernel's places, and all outlive the wait
        // below.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(g).cast(), size_of::<T>(), 0);
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
            for (i, t) in textures.iter().enumerate() {
                enc.setTexture_atIndex(Some(t), i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: threads[0], height: threads[1], depth: threads[2] },
            if threads[1] == 1 {
                MTLSize { width: 32, height: 1, depth: 1 }
            } else {
                MTLSize { width: 4, height: 4, depth: 4 }
            },
        );
        enc.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if let Some(e) = command.error() {
            return Err(fail("smoke", e.localizedDescription()));
        }
        self.busy[2].fetch_add(
            ((command.GPUEndTime() - command.GPUStartTime()) * 1e9) as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(())
    }
    /// How much smoke stands between each point and `eye`, in natural logarithms of the light it takes: exact up to 6,
    /// and at some more than that it stops counting.
    pub(crate) fn veiled(&self, points: &[[f32; 4]], eye: glam::Vec3, smoke: &[Smoke]) -> Result<Vec<f32>, Diagnostic> {
        if points.is_empty() {
            return Ok(vec![]);
        }
        let (at, thick) = (upload(&self.device, points)?, upload(&self.device, &vec![0f32; points.len()])?);
        for m in smoke {
            let (h, o, n) = (m.grid.h as f32, m.grid.origin.as_vec3(), m.grid.n.map(|x| x as u32));
            let sent;
            let cells = match m.cells.there() {
                Some(b) => b,
                None => {
                    sent = upload(&self.device, &m.cells)?;
                    &sent
                }
            };
            let v = Veil { eye: [eye.x, eye.y, eye.z, 1.5 * h], origin: [o.x, o.y, o.z, h], n: [n[0], n[1], n[2], 0] };
            self.lay(&kernels(m.look.light)?.lay[3], &v, &[cells, &at, &thick], &[], [points.len(), 1, 1])?;
        }
        // SAFETY: shared memory of that size, and the GPU is done with it.
        Ok(unsafe { std::slice::from_raw_parts(thick.contents().as_ptr().cast::<f32>(), points.len()) }.to_vec())
    }
    /// Loads the set. Fails without a graphics card.
    #[cfg(test)]
    pub(crate) fn fire_there(&self, m: &Smoke) -> Result<crate::Fire, Diagnostic> {
        fire_lights(
            m,
            Some(&Fires {
                gpu: self,
                kit: kernels(m.look.light)?,
                cells: m.cells.there().expect("cells in the GPU's memory"),
            }),
        )
    }
    pub fn new(scene: &Scene) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| Self::build(scene))
    }

    /// Light in smoke that bounced more than once: diffusion on cells twice as wide as those of `half` (see
    /// smoke_followed.metal). From the coarsest level to the finest each takes the last one's answer as its start,
    /// works out how easily light spreads with it, and corrects it on all coarser levels, `ROUNDS` times. The answer,
    /// on the cells of `half`, is in `later`; `spare` is written over.
    #[allow(clippy::too_many_arguments)]
    fn diffuse(
        &self,
        diffusion: &[Pipeline; 11],
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        info: &SmokeInfo,
        gas: &Texture,
        tint: &Texture,
        bare: &Texture,
        ways: &Texture,
        scene: &Accel,
        half: [usize; 3],
        [later, spare]: [&Texture; 2],
    ) -> Result<(), Diagnostic> {
        const ROUNDS: usize = 2;
        const FINE: usize = 10;
        const OVER: f32 = 1.7;
        #[cfg(not(test))]
        let (rounds, finer, over) = (ROUNDS, FINE, OVER);
        #[cfg(test)]
        let (rounds, finer, over) = SOLVE.with(|s| s.get()).unwrap_or((ROUNDS, FINE, OVER));
        let (mut levels, mut cells, mut n, mut h) = (vec![], 0, half.map(|x| x.div_ceil(2)), 4.0 * info.inv[3]);
        let least = 0.1 / half.iter().map(|x| *x as f32 * 2.0 * info.inv[3]).fold(0.0, f32::max);
        loop {
            levels.push(Wide { n: [n[0] as u32, n[1] as u32, n[2] as u32, cells as u32], h: [h, least, 0.0, 0.0] });
            cells += n[0] * n[1] * n[2];
            if n.iter().all(|x| *x <= 2) {
                break;
            }
            n = n.map(|x| x.div_ceil(2));
            h *= 2.0;
        }
        let new = || {
            self.device
                .newBufferWithLength_options(cells * 16, MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let data = [new()?, new()?, new()?, new()?, new()?, new()?, new()?];
        let [
            collect,
            find_walls,
            widen,
            ease,
            feed,
            settle,
            left_over,
            hand_up,
            begin_fine,
            settle_fine,
            small_diffuse,
        ] = diffusion;
        let size = |w: &Wide| MTLSize { width: w.n[0] as usize, height: w.n[1] as usize, depth: w.n[2] as usize };
        let block = MTLSize { width: 4, height: 4, depth: 4 };
        // SAFETY: every buffer holds all levels, and each kernel stays within the levels it is given.
        unsafe {
            for (i, b) in data.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, 2 + i);
            }
            let run = |kernel: &Pipeline, w: &Wide| {
                enc.setComputePipelineState(kernel);
                enc.setBytes_length_atIndex(NonNull::from(w).cast(), size_of::<Wide>(), 0);
                enc.dispatchThreads_threadsPerThreadgroup(size(w), block);
            };
            let other = |w: &Wide| enc.setBytes_length_atIndex(NonNull::from(w).cast(), size_of::<Wide>(), 1);
            let ease_of = |w: &Wide, first: bool| {
                enc.setBytes_length_atIndex(NonNull::from(&[info.look[0], first as u32 as f32]).cast(), 8, 1);
                run(ease, w);
                run(feed, w);
            };
            let settle = |w: &Wide, times: usize| {
                let half_w =
                    MTLSize { width: (w.n[0] as usize).div_ceil(2), height: w.n[1] as usize, depth: w.n[2] as usize };
                enc.setComputePipelineState(settle);
                enc.setBytes_length_atIndex(NonNull::from(w).cast(), size_of::<Wide>(), 0);
                for _ in 0..times {
                    for odd in 0..2u32 {
                        enc.setBytes_length_atIndex(NonNull::from(&odd).cast(), 4, 1);
                        enc.dispatchThreads_threadsPerThreadgroup(half_w, block);
                    }
                }
            };
            let lift = |w: &Wide, coarse: &Wide, add: f32| {
                other(coarse);
                enc.setBytes_length_atIndex(NonNull::from(&add).cast(), 4, 2);
                run(hand_up, w);
                enc.setBuffer_offset_atIndex(Some(&data[0]), 0, 2);
            };
            for (i, t) in [gas, tint, bare, ways].into_iter().enumerate() {
                enc.setTexture_atIndex(Some(t), i);
            }
            enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<SmokeInfo>(), 1);
            run(collect, &levels[0]);
            enc.setAccelerationStructure_atBufferIndex(Some(scene), 9);
            run(find_walls, &levels[0]);
            for k in 1..levels.len() {
                other(&levels[k - 1]);
                run(widen, &levels[k]);
            }
            let last = levels.len() - 1;
            let small = levels.iter().position(|w| (w.n[0] * w.n[1] * w.n[2]) as usize <= 2048).unwrap_or(levels.len());
            for top in (0..=last).rev() {
                if top < last {
                    lift(&levels[top], &levels[top + 1], 0.0);
                }
                let cut = small.max(top);
                for round in 0..rounds {
                    ease_of(&levels[top], top == last && round == 0);
                    for k in top..cut.min(last) {
                        settle(&levels[k], 2);
                        other(&levels[k]);
                        run(left_over, &levels[k + 1]);
                    }
                    if cut <= last {
                        let tiers = &levels[cut..=last];
                        let count = tiers.len() as u32;
                        enc.setComputePipelineState(small_diffuse);
                        enc.setBytes_length_atIndex(NonNull::from(tiers).cast(), size_of_val(tiers), 0);
                        enc.setBytes_length_atIndex(NonNull::from(&count).cast(), 4, 1);
                        let width = small_diffuse.maxTotalThreadsPerThreadgroup().min(256);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: 1, height: 1, depth: 1 },
                            MTLSize { width, height: 1, depth: 1 },
                        );
                    } else {
                        settle(&levels[last], 8);
                    }
                    for k in (top..cut.min(last)).rev() {
                        lift(&levels[k], &levels[k + 1], 1.0);
                        settle(&levels[k], 2);
                    }
                }
            }
            // Then on the cells of `half`, back and forth between two textures.
            let fine = |kernel: &Pipeline, from: &Texture, to: &Texture| {
                enc.setComputePipelineState(kernel);
                enc.setTexture_atIndex(Some(from), 0);
                enc.setTexture_atIndex(Some(to), 1);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: half[0], height: half[1], depth: half[2] },
                    block,
                );
            };
            enc.setBytes_length_atIndex(NonNull::from(&levels[0]).cast(), size_of::<Wide>(), 0);
            enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<SmokeInfo>(), 2);
            for (i, t) in [gas, tint, bare, ways].into_iter().enumerate() {
                enc.setTexture_atIndex(Some(t), 2 + i);
            }
            fine(begin_fine, spare, later);
            for k in 0..2 * finer {
                let odd = k % 2;
                let turn = [odd as f32, if k < 2 { 1.0 } else { over }];
                enc.setBytes_length_atIndex(NonNull::from(&turn).cast(), 8, 1);
                let (a, b) = if odd == 0 { (later, spare) } else { (spare, later) };
                fine(settle_fine, a, b);
            }
        }
        Ok(())
    }

    fn build(scene: &Scene) -> Result<Self, Diagnostic> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        if !device.supportsRaytracing() {
            return Err(fail("device", "no ray tracing support"));
        }
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let nothing = volume(&device, [1; 3], 1, MTLPixelFormat::RG16Float, MTLTextureUsage::ShaderRead)?;
        let swirls = filled(&device, [64; 3], MTLPixelFormat::RGBA32Float, &swirls())?;

        let (plate, footage) = footage(&device, scene, scene.frames[0])?;
        let front = in_front(scene)?;

        let names: Vec<&String> = scene.materials.keys().collect();
        let (mut verts, mut paint, mut idx, mut ids) =
            (Vec::<[f32; 3]>::new(), Vec::<[f32; 3]>::new(), Vec::<u32>::new(), vec![]);
        let mut bent = 0;
        for o in &scene.objects {
            // The last number says where the points of a bent object start in each frame's own list, from 1; 0 if it is
            // stiff.
            ids.push([
                idx.len() as u32,
                verts.len() as u32,
                names.iter().position(|n| **n == o.material).unwrap() as u32,
                if o.shapes.is_empty() { 0 } else { bent + 2 },
            ]);
            if !o.shapes.is_empty() {
                bent += o.points.len() as u32;
            }
            verts.extend(o.points.iter().map(|p| p.as_vec3().to_array()));
            if o.colors.is_empty() {
                paint.resize(verts.len(), [1.0; 3]);
            } else {
                paint.extend(&o.colors);
            }
            idx.extend(o.triangles.iter().flatten());
        }
        let vertices = upload(&device, &verts)?;
        let indices = upload(&device, &idx)?;
        let paint = upload(&device, &paint)?;
        let mats: Vec<[f32; MAT / 4]> = scene
            .materials
            .values()
            .map(|m| {
                let ([r, g, b], [x, y, z]) =
                    (m.base_color.map(|x| x as f32), (if m.plate { m.shine } else { m.sheen }).map(|x| x as f32));
                [
                    r,
                    g,
                    b,
                    m.weave as f32,
                    m.roughness as f32,
                    m.metallic as f32,
                    m.plate as u8 as f32 + m.shaded as u8 as f32,
                    m.thin as f32,
                    x,
                    y,
                    z,
                    m.sheen_roughness as f32,
                ]
            })
            .collect();
        let lamps: Vec<[f32; 8]> = scene
            .lights
            .iter()
            .map(|l| {
                let k = l.power_w / (4.0 * std::f64::consts::PI);
                let [r, g, b] = l.color.map(|c| (c * k) as f32);
                let p = l.position.as_vec3();
                [p.x, p.y, p.z, l.radius_m as f32, r, g, b, 0.]
            })
            .collect();
        let materials = upload(&device, &mats)?;
        let lamp_buffer = upload(&device, &lamps)?;

        let command = queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.accelerationStructureCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        let (mut meshes, mut scratch) = (vec![], vec![]);
        // Objects of one form share its structure; where each stands is said by its instance.
        let mut forms = std::collections::HashMap::<(&[u8], &[[u32; 3]]), Accel>::new();
        for (o, id) in scene.objects.iter().zip(&ids) {
            let p = &verts[id[1] as usize..][..o.points.len()];
            // SAFETY: twelve plain bytes a point.
            let points = unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), size_of_val(p)) };
            if let Some(a) = forms.get(&(points, &o.triangles[..])) {
                meshes.push(a.clone());
                continue;
            }
            let (a, s) = Self::make(
                &device,
                &enc,
                &Self::mesh(&vertices, id[1] as usize, &indices, id[0] as usize, o.triangles.len()),
            )?;
            forms.insert((points, &o.triangles), a.clone());
            meshes.push(a);
            scratch.push(s);
        }
        enc.endEncoding();
        finish(&command)?;
        Ok(Self {
            nothing,
            swirls,
            device,
            queue,
            vertices,
            paint,
            indices,
            materials,
            lamps: lamp_buffer,
            busy: Default::default(),
            meshes,
            ids,
            lamp_count: lamps.len() as u32,
            plate,
            footage,
            front,
        })
    }

    /// Meshes that exist in one frame only, behind a copy of the scene's, since the shader reads one of each buffer.
    fn heaps(&self, scene: &Scene, heaps: &[Grit]) -> Result<Heaps, Diagnostic> {
        if heaps.iter().all(|h| h.triangles.is_empty()) {
            return Ok(Heaps::default());
        }
        let buffer = |bytes: usize| {
            self.device
                .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))
        };
        let (corners, tris) = (
            scene.objects.iter().map(|o| o.points.len()).sum::<usize>(),
            scene.objects.iter().map(|o| o.triangles.len()).sum::<usize>(),
        );
        let (more, more_tris) = (
            heaps.iter().map(|h| h.points.len()).sum::<usize>(),
            heaps.iter().map(|h| h.triangles.len()).sum::<usize>(),
        );
        let out = [
            buffer((corners + more) * 12)?,
            buffer((tris + more_tris) * 12)?,
            buffer((scene.materials.len() + heaps.len()) * MAT)?,
            buffer((corners + more) * 12)?,
            buffer((corners + more) * 28)?,
        ];
        // SAFETY: each copy stays within what was just made and within its source.
        let put = |to: usize, at: usize, from: *const u8, len: usize| unsafe {
            std::ptr::copy_nonoverlapping(from, out[to].contents().as_ptr().cast::<u8>().add(at), len)
        };
        for (to, from, len) in [
            (0, &self.vertices, corners * 12),
            (1, &self.indices, tris * 12),
            (2, &self.materials, scene.materials.len() * MAT),
            (3, &self.paint, corners * 12),
        ] {
            put(to, 0, from.contents().as_ptr().cast(), len);
        }
        let (mut at, mut tri) = (corners, tris);
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.accelerationStructureCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        let (mut meshes, mut scratch, mut ids) = (vec![], vec![], vec![]);
        for (k, h) in heaps.iter().enumerate().filter(|(_, h)| !h.triangles.is_empty()) {
            put(0, at * 12, h.points.as_ptr().cast(), h.points.len() * 12);
            put(1, tri * 12, h.triangles.as_ptr().cast(), h.triangles.len() * 12);
            put(3, at * 12, h.colors.as_ptr().cast(), h.colors.len() * 12);
            let skin: Vec<[f32; 7]> = h
                .normals
                .iter()
                .zip(&h.drift)
                .enumerate()
                .map(|(i, (n, d))| [n[0], n[1], n[2], d[0], d[1], d[2], h.packed.get(i).copied().unwrap_or(1.0)])
                .collect();
            put(4, at * 28, skin.as_ptr().cast(), skin.len() * 28);
            let m = [1f32, 1., 1., 1., 0.95, 0., h.grain, h.gap, 0., 0., 0., h.deep];
            put(2, (scene.materials.len() + k) * MAT, m.as_ptr().cast(), MAT);
            let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            #[allow(unused_unsafe)] // on the Mac these calls are unsafe
            unsafe {
                g.setVertexBuffer(Some(&out[0]));
                g.setVertexBufferOffset(at * 12);
                g.setVertexStride(12);
                g.setVertexFormat(MTLAttributeFormat::Float3);
                g.setIndexBuffer(Some(&out[1]));
                g.setIndexBufferOffset(tri * 12);
                g.setIndexType(MTLIndexType::UInt32);
                g.setTriangleCount(h.triangles.len());
                g.setOpaque(true);
                desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[Retained::into_super(g)])));
            }
            let (a, s) = Self::make(&self.device, &enc, &desc)?;
            meshes.push(a);
            scratch.push(s);
            ids.push([tri as u32 * 3, at as u32, (scene.materials.len() + k) as u32, 1]);
            at += h.points.len();
            tri += h.triangles.len();
        }
        enc.endEncoding();
        finish(&command)?;
        Ok(Heaps { meshes, ids, buffers: Some(out), corners })
    }

    /// Triangles whose points start at `first` in a buffer.
    fn mesh(
        points: &Buffer,
        first: usize,
        indices: &Buffer,
        index: usize,
        count: usize,
    ) -> Retained<MTLPrimitiveAccelerationStructureDescriptor> {
        let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        // SAFETY: the buffers hold that many points and triangles from there on.
        #[allow(unused_unsafe)] // on the Mac these calls are unsafe
        unsafe {
            g.setVertexBuffer(Some(points));
            g.setVertexBufferOffset(first * 12);
            g.setVertexStride(12);
            g.setVertexFormat(MTLAttributeFormat::Float3);
            g.setIndexBuffer(Some(indices));
            g.setIndexBufferOffset(index * 4);
            g.setIndexType(MTLIndexType::UInt32);
            g.setTriangleCount(count);
            g.setOpaque(true);
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[Retained::into_super(g)])));
        }
        desc
    }

    fn make(
        device: &ProtocolObject<dyn MTLDevice>,
        enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        desc: &MTLAccelerationStructureDescriptor,
    ) -> Result<(Accel, Buffer), Diagnostic> {
        let sizes = device.accelerationStructureSizesWithDescriptor(desc);
        let a = device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
            .ok_or_else(|| fail("acceleration structure", "out of memory"))?;
        let s = device
            .newBufferWithLength_options(sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("scratch", "out of memory"))?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, desc, &s, 0);
        Ok((a, s))
    }

    /// Build the frame's water for tracing.
    fn wet(&self, w: &crate::Water) -> Result<Wet, Diagnostic> {
        let (points, index, skin, count) = match w.surface {
            Drawn::Card(m) => (m.points.clone(), m.triangles.clone(), m.normals.clone(), m.count[1]),
            Drawn::Here(s) => {
                let skin: Vec<[f32; 5]> = s
                    .normals
                    .iter()
                    .zip(&s.foam)
                    .enumerate()
                    .map(|(i, (n, f))| [n[0], n[1], n[2], *f, w.depth.get(i).copied().unwrap_or(0.0)])
                    .collect();
                (
                    upload(&self.device, &s.points)?,
                    upload(&self.device, &s.triangles)?,
                    upload(&self.device, &skin)?,
                    s.triangles.len(),
                )
            }
        };
        let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
        let enc = command.accelerationStructureCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
        let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        // SAFETY: the buffers hold exactly the points and triangles described.
        {
            g.setVertexBuffer(Some(&points));
            g.setVertexStride(12);
            g.setVertexFormat(MTLAttributeFormat::Float3);
            g.setIndexBuffer(Some(&index));
            g.setIndexType(MTLIndexType::UInt32);
            g.setTriangleCount(count);
            g.setOpaque(true);
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[Retained::into_super(g)])));
        }
        let (mesh, _scratch) = Self::make(&self.device, &enc, &desc)?;
        enc.endEncoding();
        finish(&command)?;
        let four = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32, 0.0];
        let (from, cells, keeps) = w.soaked.map_or_else(Default::default, |s| {
            let (mut from, n) = (four(s.grid.origin.to_array()), s.grid.n.map(|x| x as i32));
            from[3] = s.grid.h as f32;
            (from, [n[0], n[1], n[2], 1], four(s.keeps))
        });
        let soaked = w
            .soaked
            .map(|s| s.cells.there().map_or_else(|| upload(&self.device, &s.cells), |b| Ok(b.clone())))
            .transpose()?;
        Ok(Wet {
            mesh,
            soaked,
            skin,
            index,
            look: WetInfo {
                clear: four(w.clear.map(|d| 1.0 / d)),
                murk: four(w.murk),
                soak: {
                    let [r, g, b] = w.thin.unwrap_or([1.0; 3]).map(|x| x as f32);
                    [r, g, b, if w.thin.is_some() { 1.0 } else { 0.0 }]
                },
                id: 0,
                rough: 0.08,
                pad: [0; 2],
                from,
                cells,
                keeps,
            },
        })
    }

    /// Scene-linear radiance of the set, and mean depth along the view axis.
    pub fn render(
        &self,
        scene: &Scene,
        clock: Clock,
        camera: &Camera,
        tracks: &[Track],
        frame: i32,
        layer: Layer,
        s: &Settings,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), Diagnostic> {
        autoreleasepool(|_| self.render_inner(scene, clock, camera, tracks, &[], &[], None, frame, layer, s))
    }
    /// The same, seen through and lit by smoke and fire. Smoke shadows the lamps, so
    /// this always renders every light. Where several bodies of smoke overlap they are one smoke, whatever their order.
    pub fn render_smoke(
        &self,
        scene: &Scene,
        clock: Clock,
        camera: &Camera,
        tracks: &[Track],
        smoke: &[Smoke],
        frame: i32,
        s: &Settings,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), Diagnostic> {
        autoreleasepool(|_| self.render_inner(scene, clock, camera, tracks, smoke, &[], None, frame, Layer::All, s))
    }
    /// The same with what steps made: heaps of sand, snow or soil, and a body of water.
    #[allow(clippy::too_many_arguments)]
    pub fn render_made(
        &self,
        scene: &Scene,
        clock: Clock,
        camera: &Camera,
        smoke: &[Smoke],
        heaps: &[Grit],
        water: Option<&crate::Water>,
        frame: i32,
        s: &Settings,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), Diagnostic> {
        autoreleasepool(|_| {
            self.render_inner(
                scene,
                clock,
                camera,
                &[],
                smoke,
                heaps,
                water.filter(|w| !w.surface.is_empty()),
                frame,
                Layer::All,
                s,
            )
        })
    }

    fn render_inner(
        &self,
        scene: &Scene,
        clock: Clock,
        camera: &Camera,
        tracks: &[Track],
        smoke: &[Smoke],
        heaps: &[Grit],
        water: Option<&crate::Water>,
        frame: i32,
        layer: Layer,
        s: &Settings,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), Diagnostic> {
        let light = smoke.first().map_or(SmokeLight::Fitted, |s| s.look.light);
        if smoke.iter().any(|s| s.look.light != light) {
            return Err(fail("light", "smoke lit in two ways in one picture"));
        }
        let kit = kernels(light)?;
        // The ray programs may change to their quicker form now, and not again before the frame is done.
        #[cfg(target_os = "linux")]
        let _frame = stoked_nvidia::frame();
        // White things light each other many times over.
        let bounces = if heaps.iter().any(|h| h.deep > 0.0) { s.bounces.max(8) } else { s.bounces };
        let grit = heaps;
        let heaps = self.heaps(scene, heaps)?;
        let n = s.width * s.height;
        let accum = upload(&self.device, &vec![[0f32; 4]; n])?;
        let guide = upload(&self.device, &vec![[0f32; 4]; n])?;
        let cover = upload(&self.device, &vec![[0f32; 4]; n])?;
        let ahead = upload(&self.device, &vec![[0f32; 4]; n])?;
        let shutter = [clock.seconds(frame as f64 + s.shutter[0]), clock.seconds(frame as f64 + s.shutter[1])];
        let tracks = if layer == Layer::Set { &[] } else { tracks };
        let mut cdf = 0.0;
        let mut sparks: Vec<[f32; 12]> = spark_segments(tracks, shutter)
            .into_iter()
            .map(|g| {
                let i = g.intensity.as_vec3();
                cdf += i.element_sum();
                let (a, b) = (g.a.as_vec3(), g.b.as_vec3());
                [a.x, a.y, a.z, cdf, b.x, b.y, b.z, 0., i.x, i.y, i.z, 0.]
            })
            .collect();
        // Footage that moves has a picture for each frame.
        let mut now = scene
            .plate
            .as_ref()
            .is_some_and(|p| p.moves() || p.own)
            .then(|| footage(&self.device, scene, frame))
            .transpose()?;
        if let Some((info, _)) = now.as_mut().filter(|_| scene.plate.as_ref().is_some_and(|p| p.own)) {
            let pose = camera.pose(&clock, 0.5 * (shutter[0] + shutter[1]));
            let m = glam::DMat3::from_quat(pose.q).as_mat3();
            let tan = (camera.vfov_rad * 0.5).tan();
            *info = PlateInfo {
                axes: [m.x_axis, m.y_axis, m.z_axis].map(|v| v.extend(1.0).to_array()),
                p: pose.p.as_vec3().extend(0.0).to_array(),
                lens: [
                    (tan * s.width as f64 / s.height as f64) as f32,
                    tan as f32,
                    camera.shift[0] as f32,
                    camera.shift[1] as f32,
                ],
            };
        }
        let (plate, film) = now.as_ref().map_or((&self.plate, &self.footage), |n| (&n.0, &n.1));
        let first_fire = sparks.len();
        let mut bodies = vec![];
        for m in smoke {
            let g = &m.grid;
            let there = match (m.cells.there(), m.color.there()) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            let (fire, r2, [from, to]) = fire_lights(m, there.map(|t| Fires { gpu: self, kit, cells: t.0 }).as_ref())?;
            for (p, i) in fire {
                cdf += i[0] + i[1] + i[2];
                sparks.push([p.x, p.y, p.z, cdf, p.x, p.y, p.z, r2, i[0], i[1], i[2], 0.]);
            }
            let (o, h, l) = (g.origin.as_vec3(), g.h as f32, &m.look);
            let inv = g.n.map(|n| 1.0 / (n as f32 * h));
            let info = SmokeInfo {
                lo: [o.x, o.y, o.z, 1.],
                inv: [inv[0], inv[1], inv[2], h],
                look: [l.phase as f32, 0., 0., 0.],
                albedo: [0.; 4],
                from: [from.x, from.y, from.z, 0.],
                to: [to.x, to.y, to.z, 0.],
            };
            let gas = volume(
                &self.device,
                g.n,
                (g.n.iter().max().unwrap().ilog2() as usize + 1).min(5),
                MTLPixelFormat::RGBA16Float,
                MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0),
            )?;
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize { width: g.n[0], height: g.n[1], depth: g.n[2] },
            };
            assert_eq!(m.cells.len(), g.cells());
            // SAFETY: the slice holds exactly the region described, eight bytes per cell.
            if there.is_none() {
                unsafe {
                    gas.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        region,
                        0,
                        0,
                        NonNull::from(&m.cells[..]).cast(),
                        g.n[0] * 8,
                        g.n[0] * g.n[1] * 8,
                    );
                }
            }
            let tint = volume(
                &self.device,
                g.n,
                1,
                MTLPixelFormat::RGBA8Unorm,
                MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0),
            )?;
            assert_eq!(m.color.len(), g.cells());
            // SAFETY: as above, four bytes per cell.
            if there.is_none() {
                unsafe {
                    tint.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        region,
                        0,
                        0,
                        NonNull::from(&m.color[..]).cast(),
                        g.n[0] * 4,
                        g.n[0] * g.n[1] * 4,
                    );
                }
            }
            if let Some((a, b)) = there {
                self.lay(
                    &kit.lay[0],
                    &LaidGrid {
                        n: [g.n[0] as u32, g.n[1] as u32, g.n[2] as u32, 0],
                        blocks: [0; 4],
                        volume: 0.0,
                        pad: [0; 3],
                    },
                    &[a, b],
                    &[&gas, &tint],
                    g.n,
                )?;
            }
            let half = g.n.map(|x| x.div_ceil(2));
            let grid = || {
                volume(
                    &self.device,
                    half,
                    1,
                    MTLPixelFormat::RGBA16Float,
                    MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0),
                )
            };
            let curds = m
                .curds
                .as_ref()
                .map(|c| -> Result<_, Diagnostic> {
                    Ok((
                        c.info(),
                        [
                            filled(&self.device, c.grid.n, MTLPixelFormat::R32Float, &c.speed)?,
                            filled(&self.device, c.grid.n, MTLPixelFormat::RGBA32Float, &c.rides[0])?,
                            filled(&self.device, c.grid.n, MTLPixelFormat::RGBA32Float, &c.rides[1])?,
                        ],
                    ))
                })
                .transpose()?;
            bodies.push(Body {
                curds,
                info,
                gas,
                tint,
                shade: grid()?,
                rough: grid()?,
                light: grid()?,
                half,
                followed: if kit.followed.is_none() {
                    None
                } else {
                    Some(Followed {
                        rest: grid()?,
                        seen: grid()?,
                        later: grid()?,
                        raw: [grid()?, grid()?, grid()?, grid()?, grid()?, grid()?, grid()?, grid()?, grid()?],
                        sky: [grid()?, grid()?],
                    })
                },
                others: 0,
                whole: None,
            });
        }
        if bodies.len() > BODIES {
            return Err(fail("smoke", format!("{} bodies of smoke in one shot, at most {BODIES} work", bodies.len())));
        }
        // Smoke of others in a body's box dims and scatters light there like its own.
        for k in 0..bodies.len() {
            let own = bodies[k].info;
            let mut info = own;
            let mut others = 0;
            for (j, b) in bodies.iter().enumerate().filter(|(j, _)| *j != k) {
                let (from, to): ([f32; 3], [f32; 3]) = (
                    std::array::from_fn(|i| b.info.from[i].max(own.lo[i])),
                    std::array::from_fn(|i| b.info.to[i].min(own.lo[i] + 1.0 / own.inv[i])),
                );
                if (0..3).any(|i| from[i] >= to[i]) {
                    continue;
                }
                others |= 1 << j;
                for i in 0..3 {
                    info.from[i] = info.from[i].min(from[i]);
                    info.to[i] = info.to[i].max(to[i]);
                }
            }
            if others == 0 || (0..3).any(|i| own.from[i] >= own.to[i]) {
                continue;
            } // alone in its box, or nothing in it
            let (n, both) =
                (smoke[k].grid.n, MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0));
            let b = &mut bodies[k];
            b.others = others;
            b.whole = Some((
                info,
                [
                    volume(&self.device, n, b.gas.mipmapLevelCount(), MTLPixelFormat::RGBA16Float, both)?,
                    volume(&self.device, n, 1, MTLPixelFormat::RGBA16Float, both)?,
                    volume(&self.device, b.half, 1, MTLPixelFormat::RGBA16Float, both)?,
                ],
            ));
        }
        // For shadows and bounced light every ray asks all of them; the first says how many there are.
        let mut all: Vec<SmokeInfo> = bodies.iter().map(|b| b.info).collect();
        all.resize(BODIES, SmokeInfo::default());
        all[0].lo[3] = bodies.len() as f32;
        // The box that holds all the smoke, to tell what stands in front of it.
        let whole = bodies.iter().fold([[f32::INFINITY; 4], [f32::NEG_INFINITY; 4]], |b: [[f32; 4]; 2], m| {
            [std::array::from_fn(|i| b[0][i].min(m.info.from[i])), std::array::from_fn(|i| b[1][i].max(m.info.to[i]))]
        });
        let whole =
            if bodies.is_empty() { [[0f32; 4]; 2] } else { [[whole[0][0], whole[0][1], whole[0][2], 1.0], whole[1]] };
        let spark_buffer = upload(&self.device, &sparks)?;
        let speckle = upload(&self.device, &vec![[0f32; 4]; if heaps.meshes.is_empty() { 1 } else { n }])?;
        let wet = water.map(|w| self.wet(w)).transpose()?;
        // The scene's objects, then heaps, then water.
        let dry = self.meshes.len() + heaps.meshes.len();
        let tan = (camera.vfov_rad * 0.5).tan();
        let slices = s.slices.clamp(1, s.samples);
        let mut commands = vec![];
        let mut last_slice = None;
        // Cache how much smoke stands between each lamp and each part of the grid, so
        // that rays can look it up.
        // Then the same for all smoke in the box of a body that others reach into. That is put together from the smoke
        // of each and its smaller copies, so all of those come first.
        let air: Vec<&Texture> = (0..BODIES)
            .flat_map(|k| bodies.get(k).map_or([&self.nothing; 4], |b| [&b.gas, &b.shade, &b.light, &b.tint]))
            .collect();
        let alone = bodies.iter().map(|b| (&b.info, &b.gas, &b.shade, b.half, None)).chain(
            bodies.iter().enumerate().filter_map(|(k, b)| {
                b.whole.as_ref().map(|(i, [g, t, s])| (i, g, s, b.half, Some((k as u32 | b.others << 8, t))))
            }),
        );
        for (info, gas, shade, half, joined) in alone {
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            if let Some((own, tint)) = joined {
                let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                enc.setComputePipelineState(&kit.join);
                // SAFETY: matches `join_smoke`; it writes one cell of each texture per thread.
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::from(all.as_slice()).cast(), size_of_val(all.as_slice()), 0);
                    enc.setBytes_length_atIndex(NonNull::from(&own).cast(), 4, 1);
                    for (i, t) in air.iter().copied().chain([gas, tint]).enumerate() {
                        enc.setTexture_atIndex(Some(t), i);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: gas.width(), height: gas.height(), depth: gas.depth() },
                    MTLSize { width: 4, height: 4, depth: 4 },
                );
                enc.endEncoding();
            }
            if gas.mipmapLevelCount() > 1 {
                let blit = command.blitCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
                blit.generateMipmapsForTexture(gas);
                blit.endEncoding();
            }
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let uniforms = Uniforms {
                cam: [[0.; 4]; 4],
                lens: [0.; 4],
                ambient: {
                    let [r, g, b] = scene.ambient.map(|x| x as f32);
                    [r, g, b, 0.]
                },
                size: [0; 4],
                counts: [self.lamp_count, 0, 0, 0],
                zenith: zenith(scene),
            };
            enc.setComputePipelineState(&kit.shade);
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&uniforms).cast(), size_of::<Uniforms>(), 0);
                enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<SmokeInfo>(), 1);
                enc.setBuffer_offset_atIndex(Some(&self.lamps), 0, 3);
                enc.setTexture_atIndex(Some(gas), 0);
                enc.setTexture_atIndex(Some(shade), 1);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: half[0], height: half[1], depth: half[2] },
                MTLSize { width: 4, height: 4, depth: 4 },
            );
            enc.endEncoding();
            command.commit();
            commands.push((2, command));
        }
        for k in 0..slices {
            let t = shutter[0] + (shutter[1] - shutter[0]) * (k as f64 + 0.5) / slices as f64;
            let (mut accel, mut inst) = (vec![], vec![]);
            // Bent objects get their points, smooth normals and boxes for this moment.
            let (mut points, mut normals) = (Vec::<[f32; 3]>::new(), Vec::<[f32; 3]>::new());
            for o in scene.objects.iter().filter(|o| !o.shapes.is_empty()) {
                let p = o.shape(&clock, t).expect("has shapes");
                normals.extend(smooth_normals(&p, &o.triangles));
                points.extend(p);
            }
            let (points, normals) = (upload(&self.device, &points)?, upload(&self.device, &normals)?);
            let mut meshes: Vec<Accel> =
                self.meshes.iter().chain(&heaps.meshes).chain(wet.iter().map(|w| &w.mesh)).cloned().collect();
            for (i, (o, id)) in scene.objects.iter().zip(&self.ids).enumerate() {
                let pose = o.pose(&clock, t);
                let m = glam::DMat3::from_quat(pose.q).as_mat3();
                let p = pose.p.as_vec3();
                accel.push(AccelInstance {
                    columns: [m.x_axis.to_array(), m.y_axis.to_array(), m.z_axis.to_array(), p.to_array()],
                    options: 0,
                    mask: match &scene.materials[&o.material] {
                        m if m.plate => 2 | if m.shaded { 5 } else { 0 } | if m.before { 8 } else { 0 },
                        _ => 0xf3,
                    },
                    table: 0,
                    index: i as u32,
                });
                let r = m.transpose();
                inst.push(Instance { rows: [r.x_axis, r.y_axis, r.z_axis].map(|v| [v.x, v.y, v.z, 0.]), ids: *id });
            }
            for (k, id) in heaps.ids.iter().enumerate() {
                accel.push(AccelInstance {
                    columns: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.; 3]],
                    options: 0,
                    mask: 0xf3,
                    table: 0,
                    index: (scene.objects.len() + k) as u32,
                });
                inst.push(Instance { rows: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]], ids: *id });
            }
            // Lamps shine through water, so their rays, of mask 1, do not see it.
            if wet.is_some() {
                accel.push(AccelInstance {
                    columns: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.; 3]],
                    options: 0,
                    mask: 2,
                    table: 0,
                    index: dry as u32,
                });
            }
            // What moves in the heaps is somewhat further on in each slice of the shutter; crumbs come smeared already
            // and have no speed.
            let ahead_by = (t - 0.5 * (shutter[0] + shutter[1])) as f32;
            let moved = if slices > 1 && grit.iter().any(|h| h.speed.iter().flatten().any(|v| v.abs() > 0.05)) {
                let still = heaps.buffers.as_ref().expect("heaps");
                let b = self
                    .device
                    .newBufferWithLength_options(still[0].length(), MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| fail("buffer", "out of memory"))?;
                // SAFETY: both buffers have this length and nothing else writes to them.
                let p = unsafe {
                    std::ptr::copy_nonoverlapping(
                        still[0].contents().as_ptr().cast::<u8>(),
                        b.contents().as_ptr().cast::<u8>(),
                        still[0].length(),
                    );
                    std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<[f32; 3]>(), still[0].length() / 12)
                };
                let mut at = heaps.corners;
                for h in grit.iter().filter(|h| !h.triangles.is_empty()) {
                    for (p, v) in p[at..].iter_mut().zip(&h.speed) {
                        for a in 0..3 {
                            p[a] += v[a] * ahead_by;
                        }
                    }
                    at += h.points.len();
                }
                Some(b)
            } else {
                None
            };
            let accel = upload(&self.device, &accel)?;
            let inst = upload(&self.device, &inst)?;
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let build = command.accelerationStructureCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let mut scratch = vec![];
            for ((o, id), m) in scene.objects.iter().zip(&self.ids).zip(&mut meshes).filter(|x| x.0.1[3] > 0) {
                let (a, s) = Self::make(
                    &self.device,
                    &build,
                    &Self::mesh(&points, id[3] as usize - 2, &self.indices, id[0] as usize, o.triangles.len()),
                )?;
                *m = a;
                scratch.push(s);
            }
            if let Some(b) = &moved {
                for ((h, id), m) in grit
                    .iter()
                    .filter(|h| !h.triangles.is_empty())
                    .zip(&heaps.ids)
                    .zip(&mut meshes[scene.objects.len()..])
                {
                    let (a, s) = Self::make(
                        &self.device,
                        &build,
                        &Self::mesh(
                            b,
                            id[1] as usize,
                            &heaps.buffers.as_ref().expect("heaps")[1],
                            id[0] as usize,
                            h.triangles.len(),
                        ),
                    )?;
                    *m = a;
                    scratch.push(s);
                }
            }
            let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
            let refs: Vec<&ProtocolObject<dyn MTLAccelerationStructure>> = meshes.iter().map(|m| &**m).collect();
            desc.setInstancedAccelerationStructures(Some(&NSArray::from_slice(&refs)));
            desc.setInstanceCount(meshes.len());
            desc.setInstanceDescriptorBuffer(Some(&accel));
            let pose = camera.pose(&clock, t);
            let m = glam::DMat3::from_quat(pose.q).as_mat3();
            let v = |v: glam::Vec3| [v.x, v.y, v.z, 0.];
            let (first, last) = (s.samples * k / slices, s.samples * (k + 1) / slices);
            let [r, g, b] = scene.ambient.map(|x| x as f32);
            let uniforms = Uniforms {
                cam: [
                    m.x_axis.extend(camera.shift[0] as f32).to_array(),
                    m.y_axis.extend(camera.shift[1] as f32).to_array(),
                    v(m.z_axis),
                    v(pose.p.as_vec3()),
                ],
                lens: [
                    (tan * s.width as f64 / s.height as f64) as f32,
                    tan as f32,
                    s.clamp,
                    if layer == Layer::Sparks { 1. } else { 0. },
                ],
                ambient: [r, g, b, scene.sky_through_smoke as u8 as f32],
                size: [s.width as u32, s.height as u32, (last - first) as u32, first as u32],
                counts: [self.lamp_count, sparks.len() as u32, bounces as u32, frame as u32],
                zenith: zenith(scene),
            };
            for m in &meshes {
                build.useResource_usage(ProtocolObject::from_ref(&**m), MTLResourceUsage::Read);
            }
            let (top, _scratch) = Self::make(&self.device, &build, &desc)?;
            build.endEncoding();
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            // Light the smoke first: the set is lit by the clouds as well as by the fire.
            for (own, body) in bodies.iter().enumerate().filter(|_| k == 0) {
                let (Body { rough, light, followed, half, others, .. }, (info, gas, tint, shade)) =
                    (body, body.lit_by());
                let [width, height, depth] = *half;
                let (cells, block) = (MTLSize { width, height, depth }, MTLSize { width: 4, height: 4, depth: 4 });
                for a in &meshes {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                unsafe {
                    enc.setComputePipelineState(&kit.light);
                    enc.setBytes_length_atIndex(NonNull::from(&uniforms).cast(), size_of::<Uniforms>(), 0);
                    enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<SmokeInfo>(), 1);
                    enc.setAccelerationStructure_atBufferIndex(Some(&top), 2);
                    enc.setBuffer_offset_atIndex(Some(&self.lamps), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&spark_buffer), 0, 4);
                    enc.setBytes_length_atIndex(NonNull::from(&uniforms.cam[3]).cast(), 16, 5);
                    enc.setTexture_atIndex(Some(gas), 0);
                    enc.setTexture_atIndex(Some(rough), 1);
                    enc.setTexture_atIndex(Some(shade), 2);
                    enc.setTexture_atIndex(Some(tint), 3);
                    enc.setBytes_length_atIndex(NonNull::from(all.as_slice()).cast(), size_of_val(all.as_slice()), 6);
                    enc.setBytes_length_atIndex(NonNull::from(&(own as u32 | others << 8)).cast(), 4, 7);
                    for (i, t) in air.iter().enumerate() {
                        enc.setTexture_atIndex(Some(t), 5 + i);
                    }
                    let (Some(Bounces { again, both, diffusion, .. }), Some(Followed { rest, seen, later, raw, sky })) =
                        (&kit.followed, followed)
                    else {
                        enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                        enc.setComputePipelineState(&kit.spread);
                        enc.setTexture_atIndex(Some(rough), 0);
                        enc.setTexture_atIndex(Some(light), 1);
                        enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                        continue;
                    };
                    for (i, t) in raw[..6].iter().enumerate() {
                        enc.setTexture_atIndex(Some(t), 37 + i);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                    enc.setComputePipelineState(again);
                    for (i, t) in [gas, tint, &raw[2], &raw[3], &raw[6], &raw[7], &raw[8]].into_iter().enumerate() {
                        enc.setTexture_atIndex(Some(t), i);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                    self.diffuse(diffusion, &enc, info, gas, tint, &raw[7], &raw[8], &top, *half, [later, light])?;
                    #[cfg(test)]
                    BOOKS.with(|b| -> Result<(), Diagnostic> {
                        if let Some(books) = b.borrow_mut().as_mut() {
                            for t in [&raw[2], &raw[6], later] {
                                let to = self
                                    .device
                                    .newBufferWithLength_options(
                                        half.iter().product::<usize>() * 16,
                                        MTLResourceOptions::StorageModeShared,
                                    )
                                    .ok_or_else(|| fail("buffer", "out of memory"))?;
                                enc.setComputePipelineState(&kit.followed.as_ref().expect("followed").tell);
                                enc.setTexture_atIndex(Some(t), 0);
                                enc.setBuffer_offset_atIndex(Some(&to), 0, 0);
                                enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                                books.push(to);
                            }
                        }
                        Ok(())
                    })?;
                    enc.setComputePipelineState(both);
                    for (i, t) in [later, &raw[6], &raw[2]].into_iter().enumerate() {
                        enc.setTexture_atIndex(Some(t), i);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                    enc.setComputePipelineState(&kit.spread);
                    enc.setTexture_atIndex(Some(&raw[2]), 3);
                    enc.setTexture_atIndex(Some(rough), 2);
                    // Later bounces go alike in all directions.
                    for (from, to, much) in [
                        (rough, light, 0.25 / std::f32::consts::PI),
                        (&raw[0], rest, 0.25 / std::f32::consts::PI),
                        (&raw[1], seen, 0.0),
                        (&raw[4], &sky[0], 0.0),
                        (&raw[5], &sky[1], 0.0),
                    ] {
                        enc.setBytes_length_atIndex(NonNull::from(&much).cast(), 4, 1);
                        enc.setTexture_atIndex(Some(from), 0);
                        enc.setTexture_atIndex(Some(to), 1);
                        enc.dispatchThreads_threadsPerThreadgroup(cells, block);
                    }
                }
            }
            enc.setComputePipelineState(&kit.pipeline);
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&uniforms).cast(), size_of::<Uniforms>(), 0);
                enc.setBytes_length_atIndex(NonNull::from(all.as_slice()).cast(), size_of_val(all.as_slice()), 10);
                for (i, t) in air.iter().enumerate() {
                    enc.setTexture_atIndex(Some(t), 5 + i);
                }
                enc.setBytes_length_atIndex(NonNull::from(plate).cast(), size_of::<PlateInfo>(), 13);
                enc.setTexture_atIndex(Some(film), 4);
                enc.setBytes_length_atIndex(NonNull::from(&whole).cast(), 32, 21);
                enc.setAccelerationStructure_atBufferIndex(Some(&top), 2);
                for (i, b) in [
                    (1, &accum),
                    (3, &inst),
                    (4, moved.as_ref().unwrap_or(heaps.pick(0, &self.vertices))),
                    (5, heaps.pick(1, &self.indices)),
                    (6, heaps.pick(2, &self.materials)),
                    (7, &self.lamps),
                    (8, &spark_buffer),
                    (9, &guide),
                    (11, &cover),
                    (12, heaps.pick(3, &self.paint)),
                    (14, heaps.pick(4, &self.lamps)),
                    (15, &speckle),
                    (19, &points),
                    (20, &normals),
                    (22, &ahead),
                ] {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i);
                }
            }
            let look =
                wet.as_ref().map_or(WetInfo { id: -1, ..Default::default() }, |w| WetInfo { id: dry as i32, ..w.look });
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&look).cast(), size_of::<WetInfo>(), 16);
                let (skin, index) = wet.as_ref().map_or((&self.lamps, &self.lamps), |w| (&w.skin, &w.index));
                enc.setBuffer_offset_atIndex(Some(skin), 0, 17);
                enc.setBuffer_offset_atIndex(Some(index), 0, 18);
                enc.setBuffer_offset_atIndex(
                    Some(wet.as_ref().and_then(|w| w.soaked.as_ref()).unwrap_or(&self.lamps)),
                    0,
                    23,
                );
            }
            for m in &meshes {
                enc.useResource_usage(ProtocolObject::from_ref(&**m), MTLResourceUsage::Read);
            }
            enc.dispatchThreads_threadsPerThreadgroup(size(s.width, s.height), size(8, 8));
            enc.endEncoding();
            command.commit();
            commands.push((0, command));
            last_slice = Some(uniforms);
        }
        let mut result = accum.clone();
        if s.denoise {
            let private = || {
                self.device
                    .newBufferWithLength_options(n * 16, MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| fail("buffer", "out of memory"))
            };
            let (mut a, mut b, nd) = (private()?, private()?, private()?);
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let pass = |p: &Pipeline, step: u32, buffers: &[&Buffer]| {
                let f = [s.width as u32, s.height as u32, step, s.samples as u32];
                enc.setComputePipelineState(p);
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::from(&f).cast(), 16, 0);
                    for (i, b) in buffers.iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(size(s.width, s.height), size(8, 8));
            };
            pass(&kit.resolve, 0, &[&accum, &guide, &a, &nd, &ahead]);
            for i in 0..5 {
                pass(&kit.smooth, 1 << i, &[&a, &b, &nd]);
                std::mem::swap(&mut a, &mut b);
            }
            enc.endEncoding();
            command.commit();
            commands.push((1, command));
            result = a;
        }
        if !heaps.meshes.is_empty() {
            // Grain finer than a pixel's noise would not survive smoothing, so it is laid on after.
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            enc.setComputePipelineState(&kit.speckle);
            // SAFETY: matches `speckle`; both buffers hold one pixel per thread.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&speckle), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&result), 0, 1);
            }
            enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(64, 1));
            enc.endEncoding();
            command.commit();
            commands.push((1, command));
        }
        if let Some(Body { info, gas, tint, shade, light, followed, curds, .. }) = bodies.first() {
            let uniforms = last_slice.expect("at least one slice");
            let out = self
                .device
                .newBufferWithLength_options(n * 16, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("buffer", "out of memory"))?;
            let command = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = command.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            let view = ViewInfo {
                size: [s.width as u32, s.height as u32, s.samples as u32, s.denoise as u32],
                cam: uniforms.cam,
                lens: uniforms.lens,
            };
            // SAFETY: both kernels write one pixel per thread; what is set matches their lists.
            if bodies.len() > 1 {
                unsafe {
                    enc.setComputePipelineState(&kit.gather_all);
                    enc.setBytes_length_atIndex(NonNull::from(&view).cast(), size_of::<ViewInfo>(), 0);
                    enc.setBytes_length_atIndex(NonNull::from(all.as_slice()).cast(), size_of_val(all.as_slice()), 1);
                    for (i, b) in [(2, &result), (3, &cover), (4, &out), (6, &ahead), (8, &self.lamps)] {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    enc.setBytes_length_atIndex(NonNull::from(&uniforms).cast(), size_of::<Uniforms>(), 5);
                    let small: Vec<CurdsInfo> = (0..BODIES)
                        .map(|k| bodies.get(k).and_then(|b| b.curds.as_ref()).map_or_else(Default::default, |c| c.0))
                        .collect();
                    enc.setBytes_length_atIndex(
                        NonNull::from(small.as_slice()).cast(),
                        size_of_val(small.as_slice()),
                        7,
                    );
                    let curdling = (0..BODIES).flat_map(|k| {
                        bodies.get(k).and_then(|b| b.curds.as_ref()).map_or([&self.nothing; 3], |c| c.1.each_ref())
                    });
                    let lit = (0..BODIES).flat_map(|k| {
                        bodies
                            .get(k)
                            .and_then(|b| {
                                b.followed.as_ref().map(|f| {
                                    let (_, gas, _, shade) = b.lit_by();
                                    [&f.rest, &f.seen, gas, shade, &f.sky[0], &f.sky[1]]
                                })
                            })
                            .unwrap_or([&self.nothing; 6])
                    });
                    for (i, t) in air.iter().copied().chain(curdling).chain([&self.swirls]).chain(lit).enumerate() {
                        enc.setTexture_atIndex(Some(t), i);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(size(s.width, s.height), size(8, 8));
                }
            } else {
                unsafe {
                    enc.setComputePipelineState(&kit.gather);
                    enc.setBytes_length_atIndex(NonNull::from(&view).cast(), size_of::<ViewInfo>(), 0);
                    enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<SmokeInfo>(), 1);
                    for (i, b) in [(2, &result), (3, &cover), (4, &out), (6, &ahead)] {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    enc.setBytes_length_atIndex(NonNull::from(&uniforms).cast(), size_of::<Uniforms>(), 5);
                    enc.setTexture_atIndex(Some(gas), 0);
                    enc.setTexture_atIndex(Some(followed.as_ref().map_or(light, |f| &f.rest)), 1);
                    if let Some(Followed { seen, sky, .. }) = followed {
                        for (i, t) in [seen, shade, &sky[0], &sky[1]].into_iter().enumerate() {
                            enc.setTexture_atIndex(Some(t), 8 + i);
                        }
                        enc.setBuffer_offset_atIndex(Some(&self.lamps), 0, 8);
                    }
                    enc.setTexture_atIndex(Some(tint), 3);
                    let small = curds.as_ref().map_or_else(Default::default, |c| c.0);
                    enc.setBytes_length_atIndex(NonNull::from(&small).cast(), size_of::<CurdsInfo>(), 7);
                    for k in 0..3 {
                        enc.setTexture_atIndex(Some(curds.as_ref().map_or(&self.nothing, |c| &c.1[k])), 4 + k);
                    }
                    enc.setTexture_atIndex(Some(&self.swirls), 7);
                    enc.dispatchThreads_threadsPerThreadgroup(size(s.width, s.height), size(8, 8));
                }
            }
            enc.endEncoding();
            command.commit();
            commands.push((2, command));
            result = out;
        }
        for (kind, c) in &commands {
            c.waitUntilCompleted();
            let ns = (c.GPUEndTime() - c.GPUStartTime()) * 1e9;
            self.busy[*kind as usize].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
            if let Some(e) = c.error() {
                return Err(fail("command buffer", e.localizedDescription()));
            }
        }
        // SAFETY: all GPU work on this buffer has completed.
        let raw = unsafe { std::slice::from_raw_parts(accum.contents().as_ptr().cast::<[f32; 4]>(), n) };
        let color = unsafe { std::slice::from_raw_parts(result.contents().as_ptr().cast::<[f32; 4]>(), n) };
        let k = 1.0 / s.samples as f32;
        let kc = if s.denoise || !smoke.is_empty() { 1.0 } else { k };
        let (mut picture, depth): (Vec<[f32; 3]>, Vec<f32>) =
            raw.iter().zip(color).map(|(p, c)| ([c[0] * kc, c[1] * kc, c[2] * kc], p[3] * k)).unzip();
        if !smoke.is_empty() {
            // SAFETY: as above.
            let over = unsafe { std::slice::from_raw_parts(ahead.contents().as_ptr().cast::<[f32; 4]>(), n) };
            // Pixels it fills went through the smoothing and are in the picture.
            for (p, o) in
                picture.iter_mut().zip(over).filter(|x| x.1[3] > 0.0 && !(s.denoise && x.1[3] >= s.samples as f32))
            {
                for c in 0..3 {
                    p[c] += o[c] * k;
                }
            }
        }
        if smoke.iter().any(|m| !m.bits.is_empty()) {
            // A few lights picked by strength stand in for the whole fire.
            const N: usize = 24;
            let (fire, base) = (&sparks[first_fire..], if first_fire > 0 { sparks[first_fire - 1][3] } else { 0.0 });
            let whole = cdf - base;
            let fires: Vec<_> = (0..if whole > 0.0 { N } else { 0 })
                .map(|j| {
                    let x = base + (j as f32 + 0.5) / N as f32 * whole;
                    let c = &fire[fire.partition_point(|c| c[3] < x).min(fire.len() - 1)];
                    let i = glam::Vec3::new(c[8], c[9], c[10]);
                    (glam::Vec3::new(c[0], c[1], c[2]), i * (whole / N as f32 / i.element_sum().max(1e-20)))
                })
                .collect();
            draw_bits(&mut picture, &depth, scene, clock, camera, frame, s, smoke, &fires, &|points, eye| {
                self.veiled(points, eye, smoke)
            })?;
        }
        if let Some(front) = self.front.as_ref().filter(|_| layer == Layer::All) {
            let now = camera.pose(&clock, 0.5 * (shutter[0] + shutter[1])).q.normalize();
            let place = scene
                .front_from
                .map(|q| glam::DQuat::from_array(q).normalize())
                .filter(|from| from.dot(now).abs() < 1.0 - 1e-13)
                .map(|from| turned(from, now, camera, s.width as f64 / s.height as f64));
            cover_with(&mut picture, s.width, front, place.as_ref().map(|p| p as _));
        }
        Ok((picture, depth))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn footage_in_front_hides_as_much_as_it_covers() {
        let mut out = vec![[1.0; 3]; 2];
        // Four pixels wide, two to each of ours: the left pair is half covered by light 3.
        super::cover_with(&mut out, 2, &(4, vec![[3.0, 3.0, 3.0, 1.0], [0.0; 4], [0.0; 4], [0.0; 4]]), None);
        assert_eq!(out, [[2.0; 3], [1.0; 3]]);
    }

    /// When the camera turns, what is in front moves in the picture as the world does, by parts of a pixel too.
    #[test]
    fn footage_in_front_stays_in_its_place_when_the_camera_turns() {
        let (w, h) = (64usize, 32usize);
        let scene = super::Scene::parse(
            r#"{"format":"stoked.scene/1","fps":[24,1],"frames":[1,1],"ambient":[0,0,0],"materials":{},"objects":[],"lights":[],
            "cameras":[{"path":"/Set/A","vfov_rad":0.2,"shift":[0.1,-0.2],"poses":[{"p":[0,0,0],"q":[0.7071067811865476,0,0,0.7071067811865476]}]}]}"#,
        )
        .unwrap();
        let camera = &scene.cameras[0];
        let from = camera.poses[0].q;
        // One pixel of the footage, all covered, of light 1.
        let mut image = vec![[0.0; 4]; w * h];
        image[12 * w + 40] = [1.0; 4];
        let tan = glam::DVec2::new(2.0 * (0.1f64).tan(), (0.1f64).tan());
        let shift = glam::DVec2::from(camera.shift);
        for turn in [glam::DVec3::new(0.0, 0.0, 0.02), glam::DVec3::new(0.011, 0.0, -0.017)] {
            let now = glam::DQuat::from_scaled_axis(turn) * from;
            // Where that pixel's middle is seen after the turn, by the way from the world to the picture.
            let at = glam::DVec2::new(2.0 * 40.5 / w as f64 - 1.0, 1.0 - 2.0 * 12.5 / h as f64);
            let d = now.inverse() * (from * ((at + shift) * tan).extend(-1.0));
            let at = d.truncate() / -d.z / tan - shift;
            let want = [(0.5 + 0.5 * at.x) * w as f64, (0.5 - 0.5 * at.y) * h as f64];
            let mut out = vec![[0.0; 3]; w * h];
            let place = super::turned(from, now, camera, w as f64 / h as f64);
            super::cover_with(&mut out, w, &(w, image.clone()), Some(&place));
            let sum: f64 = out.iter().map(|p| p[0] as f64).sum();
            let mean = |f: &dyn Fn(usize) -> usize| {
                out.iter().enumerate().map(|(i, p)| p[0] as f64 * (f(i) as f64 + 0.5)).sum::<f64>() / sum
            };
            let got = [mean(&|i| i % w), mean(&|i| i / w)];
            assert!((want[0] - 40.5).abs() > 2.0, "the test turns too little: {want:?}");
            assert!((sum - 1.0).abs() < 0.03, "{sum}");
            assert!((got[0] - want[0]).abs() < 0.03 && (got[1] - want[1]).abs() < 0.03, "got {got:?}, want {want:?}");
        }
    }
}
