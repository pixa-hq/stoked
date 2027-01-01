//! Effect programs: Metal code that says what gas is made where (`react`), what drives it
//! (`push`) and how it looks (`look`). Compiled when loaded, run on every cell.
use crate::gas_gpu::GpuGas;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering::Relaxed},
};
use stoked_core::{DVec3, Diagnostic};

pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
/// The tools a program can call, as shown by `stoked describe`.
pub const HEAD: &str = include_str!("program_head.metal");
pub const TOOLS: &str = include_str!("program_tools.metal");
const TAIL: &str = include_str!("program_tail.metal");
const FALL: &str = include_str!("program_fall.metal");
const CHECK: &str = include_str!("program_check.metal");

pub struct Program {
    pub(crate) react: Pipeline,
    pub(crate) push: Pipeline,
    pub(crate) seek: Pipeline,
    pub(crate) react_fine: Pipeline,
    pub(crate) look: Pipeline,
    pub(crate) bits: Pipeline,
    pub(crate) count: usize,
    /// Whether its specks may leave smoke behind.
    pub(crate) trails: Option<Pipeline>,
    /// For programs with `lose`: see program_fall.metal.
    pub(crate) fall: Option<Fall>,
    /// What `noise` reads.
    pub(crate) random: Tex,
    pub matter: Matter,
    /// Dye and age of the smoke in each coarse cell, for `push`; a single empty cell unless asked for.
    pub(crate) marks: Tex,
    /// Set by `check`.
    pub(crate) asked: Option<Arc<Asked>>,
    /// What makes it slow on this card and can be written otherwise.
    pub slow: Option<String>,
}
/// Kernels for what falls out of the smoke, in the order they run; and the most specks that fall at once.
#[derive(Clone)]
pub(crate) struct Fall {
    pub kernels: [Pipeline; 8],
    pub most: usize,
}
/// Bytes on a thread's stack from which a program is told of it: 256 threads of a group with so much each fill a
/// quarter of the cache beside them.
#[cfg(target_os = "linux")]
const STACK: usize = 128;
pub(crate) const FALLS: [&str; 8] =
    ["user_lose", "user_due", "user_spare", "user_tally", "user_rank", "user_fill", "user_drop", "user_strew"];
/// A second copy of the program that only counts its answers that are no number: the engine takes those as 0, and
/// nothing else would show it. It is a library of its own, so that the kernels that make the picture stay what they are
/// to the last digit.
pub(crate) struct Asked {
    pub react: Pipeline,
    pub push: Pipeline,
    pub react_fine: Pipeline,
    pub look: Pipeline,
    pub bits: Pipeline,
    pub bad: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub on: AtomicBool,
}
// SAFETY: as for `Matter`: pipelines may be used from any thread, and the counts only by the thread that runs the
// effect.
unsafe impl Send for Asked {}
unsafe impl Sync for Asked {}
impl Asked {
    pub fn on(&self) -> bool {
        self.on.load(Relaxed)
    }
    /// The counts so far, which start again from 0. No GPU work may be in flight.
    pub fn take(&self) -> [u32; 5] {
        // SAFETY: the buffer holds five counts, and the GPU is done.
        unsafe {
            let p = self.bad.contents().as_ptr().cast::<[u32; 5]>();
            let x = p.read_volatile();
            p.write_volatile([0; 5]);
            x
        }
    }
}
/// What `Asked` counts, in order.
pub const ASKED: [&str; 5] = ["react", "push", "react on the fine grid", "look", "specks"];
type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
/// What broken pieces do to the gas: how full each coarse cell is and how fast that moves, what tore and what hit; and
/// the single events.
#[derive(Clone)]
pub struct Matter {
    pub(crate) filled: Tex,
    pub(crate) harm: Tex,
    pub(crate) events: Retained<ProtocolObject<dyn MTLBuffer>>,
    n: [usize; 3],
}
// SAFETY: Metal objects may be used from any thread; each effect has its own `Matter`, used by one thread at a time.
unsafe impl Send for Matter {}
pub const EVENTS: usize = 65535;
impl Matter {
    fn new(gas: &GpuGas, used: bool) -> Result<Self, Diagnostic> {
        let n = if used { gas.grid.n } else { [1; 3] };
        let none = || Diagnostic::error("GPU_FAILED", "matter", "out of memory");
        let make = || {
            let t = MTLTextureDescriptor::new();
            t.setTextureType(MTLTextureType::Type3D);
            t.setPixelFormat(MTLPixelFormat::RGBA32Float);
            t.setUsage(MTLTextureUsage::ShaderRead);
            t.setStorageMode(MTLStorageMode::Shared);
            unsafe {
                t.setWidth(n[0]);
                t.setHeight(n[1]);
                t.setDepth(n[2]);
            }
            gas.device.newTextureWithDescriptor(&t).ok_or_else(none)
        };
        let events = gas
            .device
            .newBufferWithLength_options((EVENTS + 1) * 32, MTLResourceOptions::StorageModeShared)
            .ok_or_else(none)?;
        let m = Self { filled: make()?, harm: make()?, events, n };
        let zero = vec![[0.0; 4]; n.iter().product()];
        m.set(&zero, &zero, &[], 1);
        Ok(m)
    }
    /// `filled`: velocity times share, then share; `harm`: torn area and stopping. No GPU work may be in flight.
    /// `events`: place, speed, weight per second and size of each. `pool`: how many specks there are.
    pub fn set(&self, filled: &[[f32; 4]], harm: &[[f32; 4]], events: &[([f32; 3], [f32; 3], f32, f32)], pool: usize) {
        let n = self.n;
        assert!(filled.len() == n.iter().product::<usize>() && harm.len() == filled.len());
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: n[0], height: n[1], depth: n[2] },
        };
        for (t, d) in [(&self.filled, filled), (&self.harm, harm)] {
            // SAFETY: `d` holds one 16-byte texel per cell, as just checked.
            unsafe {
                t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    region,
                    0,
                    0,
                    std::ptr::NonNull::from(d).cast(),
                    n[0] * 16,
                    n[0] * n[1] * 16,
                );
            }
        }
        // SAFETY: the buffer has room for a header and EVENTS entries.
        let out =
            unsafe { std::slice::from_raw_parts_mut(self.events.contents().as_ptr().cast::<[f32; 8]>(), EVENTS + 1) };
        let mut sum = 0.0;
        for (to, (p, v, w, size)) in out[1..].iter_mut().zip(events) {
            sum += w;
            *to = [p[0], p[1], p[2], sum, v[0], v[1], v[2], *size];
        }
        out[0] = [events.len().min(EVENTS) as f32, sum, pool.max(1) as f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
}
/// For programs without specks of their own.
const NO_BITS: &str = "static bool shed(thread Bit &, uint, Point, constant Params &) { return false; }\nstatic void fly(thread Bit &, float3, Point, constant Params &) {}";

impl Program {
    /// Let the motion pass and `push` see how old the smoke is and its dye. Call before the program goes to a `GpuGas`
    /// and a `Detail`.
    pub fn keep_marks(&mut self, gas: &GpuGas) -> Result<(), Diagnostic> {
        self.marks = marks(gas, gas.grid.n)?;
        Ok(())
    }
    /// Have its answers looked at as well, whenever the gas is told to (`GpuGas::ask`). Takes what `compile` got. Call
    /// it before the program goes to a `GpuGas` and a `Detail`.
    pub fn check(&mut self, gas: &GpuGas, code: &str, params: &[&str]) -> Result<(), Diagnostic> {
        // What stands before the first kernel: places, and what the pieces do.
        let tools = TAIL.split("static float engine_ok").next().unwrap_or(TAIL);
        autoreleasepool(|_| {
            let lib = library(
                &gas.device,
                &wrap(
                    HEAD,
                    TOOLS,
                    &format!("{tools}{CHECK}"),
                    code,
                    params,
                    if self.count > 0 { "" } else { NO_BITS },
                )?,
            )?;
            let make = |name: &str| -> Result<Pipeline, Diagnostic> {
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| Diagnostic::error("BAD_PROGRAM", name, "missing"))?;
                gas.device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| Diagnostic::error("BAD_PROGRAM", name, e.localizedDescription().to_string()))
            };
            let bad = gas
                .device
                .newBufferWithLength_options(20, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| Diagnostic::error("GPU_FAILED", "check", "out of memory"))?;
            let asked = Asked {
                react: make("check_react")?,
                push: make("check_push")?,
                react_fine: make("check_react_fine")?,
                look: make("check_look")?,
                bits: make("check_bits")?,
                bad,
                on: AtomicBool::new(false),
            };
            asked.take();
            self.asked = Some(Arc::new(asked));
            Ok(())
        })
    }
    /// Notes when the kernels that run on every cell keep more on their stack than a few numbers. The translator takes
    /// away what it can (`tables` in nvidia/src/rewrite.rs).
    #[cfg(target_os = "linux")]
    fn weighed(mut self, source: &str) -> Self {
        let (most, what) = [
            (&self.react, "react"),
            (&self.seek, "react"),
            (&self.react_fine, "react"),
            (&self.push, "push"),
            (&self.look, "look"),
            (&self.bits, "fly"),
        ]
        .map(|(k, n)| (k.stack(), n))
        .into_iter()
        .max_by_key(|x| x.0)
        .unwrap();
        let lists: Vec<String> =
            objc2::rewrite::tables(source).1.iter().map(|t| format!("`{}` in line {}", t.name, t.line)).collect();
        if most >= STACK {
            self.slow = Some(format!(
                "{what}() keeps {most} bytes for each cell in slow memory{}. A list is fast when its picks are known beforehand: `constant` outside the functions, or a loop `for (int i = 0; i < 17; i++)` that picks with `i` alone",
                if lists.is_empty() { String::new() } else { format!(": {}", lists.join(", ")) }
            ));
        }
        self
    }
    #[cfg(not(target_os = "linux"))]
    fn weighed(self, _: &str) -> Self {
        self
    }
    /// `params` name the fields of `P`, in order. `bits` is the most specks alive at once.
    pub fn compile(gas: &GpuGas, code: &str, params: &[&str], bits: usize, pieces: bool) -> Result<Self, Diagnostic> {
        Self::compile_with(gas, code, params, bits, 0, pieces)
    }
    /// `falling`: the most specks that fall out of the smoke at once; above 0 the program must define `lose`.
    pub fn compile_with(
        gas: &GpuGas,
        code: &str,
        params: &[&str],
        bits: usize,
        falling: usize,
        pieces: bool,
    ) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| {
            let source = wrap(
                HEAD,
                TOOLS,
                &if falling > 0 { format!("{TAIL}{FALL}") } else { TAIL.to_string() },
                code,
                params,
                if bits > 0 { "" } else { NO_BITS },
            )?;
            let lib = library(&gas.device, &source)?;
            let make = |name: &str| -> Result<Pipeline, Diagnostic> {
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| Diagnostic::error("BAD_PROGRAM", name, "missing"))?;
                gas.device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| Diagnostic::error("BAD_PROGRAM", name, e.localizedDescription().to_string()))
            };
            Ok(Self {
                react: make("user_react")?,
                push: make("user_push")?,
                seek: make("user_seek")?,
                react_fine: make("user_react_fine")?,
                look: make("user_look")?,
                bits: make("user_bits")?,
                count: bits,
                trails: if bits > 0 && code.contains(".trail") || falling > 0 {
                    Some(make("user_trails")?)
                } else {
                    None
                },
                fall: if falling > 0 {
                    let mut k = vec![];
                    for n in FALLS {
                        k.push(make(n)?);
                    }
                    Some(Fall { kernels: k.try_into().unwrap_or_else(|_| unreachable!()), most: falling })
                } else {
                    None
                },
                random: random(&gas.device)?,
                matter: Matter::new(gas, pieces)?,
                marks: marks(gas, [1; 3])?,
                asked: None,
                slow: None,
            }
            .weighed(&source))
        })
    }
}

/// Two numbers a cell, all 0.
fn marks(gas: &GpuGas, n: [usize; 3]) -> Result<Tex, Diagnostic> {
    let t = MTLTextureDescriptor::new();
    t.setTextureType(MTLTextureType::Type3D);
    t.setPixelFormat(MTLPixelFormat::RG32Float);
    t.setStorageMode(MTLStorageMode::Shared);
    t.setUsage(MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::ShaderWrite.0));
    // SAFETY: plain sizes, and then zeros for every cell.
    unsafe {
        t.setWidth(n[0]);
        t.setHeight(n[1]);
        t.setDepth(n[2]);
    }
    let made = gas
        .device
        .newTextureWithDescriptor(&t)
        .ok_or_else(|| Diagnostic::error("GPU_FAILED", "marks", "out of memory"))?;
    let zero = vec![[0f32; 2]; n.iter().product()];
    let all =
        MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: n[0], height: n[1], depth: n[2] } };
    unsafe {
        made.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            all,
            0,
            0,
            std::ptr::NonNull::from(zero.as_slice()).cast(),
            n[0] * 8,
            n[0] * n[1] * 8,
        );
    }
    Ok(made)
}

/// A program and everything around it, ready to compile. `rest`: stand-ins for functions it leaves out.
pub(crate) fn wrap(
    head: &str,
    tools: &str,
    tail: &str,
    code: &str,
    params: &[&str],
    rest: &str,
) -> Result<String, Diagnostic> {
    for p in params {
        if !p.starts_with(|c: char| c.is_ascii_alphabetic())
            || !p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(Diagnostic::error(
                "BAD_NAME",
                *p,
                "use letters, digits and underscores, starting with a letter",
            ));
        }
    }
    let fields: String = params.iter().map(|p| format!("float {p}; ")).collect();
    // The program becomes the body of a struct holding the random numbers, so that its functions can
    // call `noise` without passing a texture along. Constants cannot live in there: they move out, line for line.
    let (mut outside, mut inside) = (String::new(), String::new());
    for line in code.lines() {
        let out = line.starts_with("constant ") || line.starts_with('#');
        outside += if out { line } else { "" };
        outside.push('\n');
        inside += if out { "" } else { line };
        inside.push('\n');
    }
    // `#line` makes compiler messages point into the program itself.
    Ok(format!(
        "{head}\nstruct EngineEvent {{ float4 p, v; }};\nstruct Params {{ {fields}float engine_end; }};\n#line 1 \"program\"\n{outside}\n#define static\nstruct EngineProgram {{\ntexture3d<float> engine_random; device const EngineEvent *engine_events = nullptr;\n#line 1 \"tools\"\n{tools}\n#line 1 \"program\"\n{inside}\n#line 1 \"engine\"\n{}\n}};\n#undef static\n{tail}",
        rest
    ))
}
pub(crate) fn library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Diagnostic> {
    device.newLibraryWithSource_options_error(&NSString::from_str(source), None).map_err(|e| {
        let text = e.localizedDescription().to_string();
        let mut lines = text.lines().filter(|l| l.contains("error:"));
        let first = lines.next().unwrap_or(&text).to_string();
        Diagnostic::error(
            "BAD_PROGRAM",
            first.split(" error:").next().unwrap_or("program").trim_end_matches(':').to_string(),
            first.split("error: ").last().unwrap_or(&first).to_string(),
        )
        .with(lines.take(4))
    })
}

/// A block of 128^3 unrelated random numbers in -1..1, four to a texel.
pub(crate) fn random(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, Diagnostic> {
    const N: usize = 128;
    let t = MTLTextureDescriptor::new();
    t.setTextureType(MTLTextureType::Type3D);
    t.setPixelFormat(MTLPixelFormat::RGBA8Snorm);
    t.setUsage(MTLTextureUsage::ShaderRead);
    unsafe {
        t.setWidth(N);
        t.setHeight(N);
        t.setDepth(N);
    }
    let tex = device
        .newTextureWithDescriptor(&t)
        .ok_or_else(|| Diagnostic::error("GPU_FAILED", "texture", "out of memory"))?;
    // -127..=127, evenly.
    let data: Vec<[i8; 4]> = (0..(N * N * N) as u64)
        .map(|i| {
            let x = stoked_core::rng::scramble(i);
            [0, 16, 32, 48].map(|s| ((x >> s & 0xffff) * 255 / 65536) as i16 as i8 as i16).map(|v| v.max(-127) as i8)
        })
        .collect();
    let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: N, height: N, depth: N } };
    // SAFETY: `data` holds exactly the texels described, four bytes each.
    unsafe {
        tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
            region,
            0,
            0,
            std::ptr::NonNull::from(data.as_slice()).cast(),
            N * 4,
            N * N * 4,
        );
    }
    Ok(tex)
}

/// Moment and place, matching `EngineEnv`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Env {
    pub origin: [f32; 4],
    pub time: f32,
    pub dt: f32,
    pub frame: f32,
    pub coarse_h: f32,
    pub fine_h: f32,
    pub tiles: [i32; 2],
    pub ages: i32,
    pub coarse: [i32; 4],
    pub fine: [i32; 4],
    pub color: [f32; 4],
}

/// A step's worth of program input.
#[derive(Clone, Default)]
pub struct Moment {
    pub time: f64,
    pub dt: f64,
    pub frame: f64,
    /// Values of `P`, in order.
    pub params: Vec<f32>,
    /// Smoke color unless the program sets its own.
    pub color: [f64; 3],
}

impl Moment {
    pub(crate) fn env(&self, origin: DVec3, coarse: [usize; 3], h: f64, ratio: usize) -> Env {
        let four = |n: [usize; 3]| [n[0] as i32, n[1] as i32, n[2] as i32, 0];
        let (o, fine) = (origin.as_vec3(), coarse.map(|x| x * ratio));
        Env {
            origin: [o.x, o.y, o.z, 0.0],
            time: self.time as f32,
            dt: self.dt as f32,
            frame: self.frame as f32,
            coarse_h: h as f32,
            fine_h: (h / ratio as f64) as f32,
            tiles: [fine[0].div_ceil(8) as i32, fine[1].div_ceil(8) as i32],
            ages: 0,
            coarse: four(coarse),
            fine: four(fine),
            color: {
                let [r, g, b] = self.color.map(|x| x as f32);
                [r, g, b, 1.0]
            },
        }
    }
    /// The parameters plus the trailing field every `Params` has.
    pub(crate) fn values(&self) -> Vec<f32> {
        self.params.iter().copied().chain([0.0]).collect()
    }
}
