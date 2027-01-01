//! Following rays, with OptiX. The driver holds all of it; only the table of its functions is asked for here. Layouts
//! follow the OptiX 9.0 headers.
use crate::{
    Memory,
    api::{Build, Triangles},
    cuda::{Card, Handle, Ptr, card, open, symbol},
};
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    ptr::{null, null_mut},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

const ABI: c_int = 105;
#[repr(C)]
struct ContextOptions {
    log: *const c_void,
    data: *mut c_void,
    level: c_int,
    check: c_uint,
}
#[repr(C)]
struct ModuleOptions {
    registers: c_int,
    optimize: c_uint,
    debug: c_uint,
    bound: *const c_void,
    bounds: c_uint,
    payloads: c_uint,
    payload: *const c_void,
}
#[repr(C)]
struct PipelineOptions {
    motion: c_int,
    graph: c_uint,
    payloads: c_int,
    attributes: c_int,
    exceptions: c_uint,
    params: *const c_char,
    kinds: c_uint,
    micromaps: c_int,
    clusters: c_int,
}
#[repr(C)]
struct Group {
    kind: c_uint,
    flags: c_uint,
    it: [*const c_void; 6],
}
#[repr(C)]
#[derive(Default)]
struct Stack {
    rg: c_uint,
    ms: c_uint,
    ch: c_uint,
    ah: c_uint,
    is: c_uint,
    cc: c_uint,
    dc: c_uint,
}
#[repr(C)]
#[derive(Default)]
struct Table {
    raygen: Ptr,
    exception: Ptr,
    miss: Ptr,
    miss_stride: c_uint,
    misses: c_uint,
    hit: Ptr,
    hit_stride: c_uint,
    hits: c_uint,
    call: Ptr,
    call_stride: c_uint,
    calls: c_uint,
}
#[repr(C)]
struct BuildOptions {
    flags: c_uint,
    operation: c_uint,
    keys: u16,
    motion: u16,
    begin: f32,
    end: f32,
}
#[repr(C)]
#[derive(Default)]
struct Sizes {
    out: usize,
    temp: usize,
    update: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TriangleInput {
    points: *const Ptr,
    count: c_uint,
    format: c_uint,
    stride: c_uint,
    index: Ptr,
    triples: c_uint,
    index_format: c_uint,
    index_stride: c_uint,
    transform: Ptr,
    flags: *const c_uint,
    records: c_uint,
    offsets: Ptr,
    offset_size: c_uint,
    offset_stride: c_uint,
    first: c_uint,
    transform_format: c_uint,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceInput {
    at: Ptr,
    count: c_uint,
    stride: c_uint,
}
#[repr(C)]
union InputKind {
    triangles: TriangleInput,
    instances: InstanceInput,
    room: [u64; 128],
}
#[repr(C)]
struct Input {
    kind: c_uint,
    it: InputKind,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Placed {
    rows: [f32; 12],
    id: u32,
    offset: u32,
    mask: u32,
    flags: u32,
    shape: u64,
    pad: [u32; 2],
}
/// What the renderer fills in for each instance; Metal's own layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct Given {
    columns: [[f32; 3]; 4],
    options: u32,
    mask: u32,
    table: u32,
    index: u32,
}
const _: () = assert!(
    size_of::<Input>() == 1032
        && size_of::<Placed>() == 80
        && size_of::<Given>() == 64
        && size_of::<Group>() == 56
        && size_of::<Table>() == 64
        && size_of::<TriangleInput>() <= 1024
);

/// The functions used, by their place in the table.
struct Optix {
    context: Handle,
    table: [usize; 52],
}
macro_rules! calls { ($($f:ident = $at:literal ($($n:ident: $a:ty),*);)*) => { impl Optix { $(#[allow(clippy::too_many_arguments)] unsafe fn $f(&self, $($n: $a),*) -> Result<(), String> { let f: unsafe extern "C" fn($($a),*) -> c_int = unsafe { std::mem::transmute(self.table[$at]) }; self.check(unsafe { f($($n),*) }) })* } } }
calls! {
    context_create = 2(from: Handle, options: *const ContextOptions, out: *mut Handle);
    module_create = 12(c: Handle, options: *const ModuleOptions, pipeline: *const PipelineOptions, code: *const u8, size: usize, log: *mut c_char, log_size: *mut usize, out: *mut Handle);
    module_tasks = 13(c: Handle, options: *const ModuleOptions, pipeline: *const PipelineOptions, code: *const u8, size: usize, log: *mut c_char, log_size: *mut usize, out: *mut Handle, first: *mut Handle);
    module_state = 14(m: Handle, out: *mut c_int);
    task_execute = 17(task: Handle, more: *mut Handle, room: c_uint, made: *mut c_uint);
    group_create = 18(c: Handle, what: *const Group, n: c_uint, options: *const usize, log: *mut c_char, log_size: *mut usize, out: *mut Handle);
    group_destroy = 19(g: Handle);
    group_stack = 20(g: Handle, out: *mut Stack, pipeline: Handle);
    pipeline_create = 21(c: Handle, options: *const PipelineOptions, depth: *const c_uint, groups: *const Handle, n: c_uint, log: *mut c_char, log_size: *mut usize, out: *mut Handle);
    pipeline_destroy = 22(p: Handle);
    pipeline_stack = 23(p: Handle, from_traversal: c_uint, from_state: c_uint, continuation: c_uint, depth: c_uint);
    accel_sizes = 24(c: Handle, options: *const BuildOptions, what: *const Input, n: c_uint, out: *mut Sizes);
    accel_build = 25(c: Handle, stream: Handle, options: *const BuildOptions, what: *const Input, n: c_uint, temp: Ptr, temp_size: usize, to: Ptr, size: usize, out: *mut u64, emit: *const c_void, emits: c_uint);
    pack = 40(g: Handle, to: *mut c_void);
    launch = 41(p: Handle, stream: Handle, params: Ptr, size: usize, table: *const Table, w: c_uint, h: c_uint, d: c_uint);
}
unsafe impl Send for Optix {}
unsafe impl Sync for Optix {}
impl Optix {
    fn check(&self, r: c_int) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let say: unsafe extern "C" fn(c_int) -> *const c_char = unsafe { std::mem::transmute(self.table[1]) };
        let s = unsafe { say(r) };
        Err(if s.is_null() {
            format!("OptiX error {r}")
        } else {
            format!("{} (OptiX error {r})", unsafe { CStr::from_ptr(s) }.to_string_lossy())
        })
    }
    /// Carries out a task and all that come of it, on every core.
    fn work_off(&self, card: &Card, first: Handle) -> Result<(), String> {
        let (left, news) = (Mutex::new((vec![first as usize], 0usize, Ok(()))), std::sync::Condvar::new());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        std::thread::scope(|s| {
            for _ in 0..cores {
                s.spawn(|| {
                    card.enter();
                    let mut l = left.lock().unwrap();
                    loop {
                        let Some(task) = l.0.pop() else {
                            if l.1 == 0 {
                                return;
                            }
                            l = news.wait(l).unwrap();
                            continue;
                        };
                        l.1 += 1;
                        drop(l);
                        let (mut more, mut made) = ([null_mut(); 64], 0);
                        let r = unsafe { self.task_execute(task as Handle, more.as_mut_ptr(), 64, &mut made) };
                        l = left.lock().unwrap();
                        l.1 -= 1;
                        l.0.extend(more[..made as usize].iter().map(|t| *t as usize));
                        if r.is_err() && l.2.is_ok() {
                            l.2 = r;
                        }
                        news.notify_all();
                    }
                });
            }
        });
        left.into_inner().unwrap().2
    }
    fn load(card: &Card) -> Result<Self, String> {
        let lib = open(&["libnvoptix.so.1".into(), "libnvoptix.so".into()])
            .ok_or("no libnvoptix.so.1: the NVIDIA driver was installed without OptiX")?;
        type Query = unsafe extern "C" fn(c_int, c_uint, *const c_void, *const c_void, *mut c_void, usize) -> c_int;
        // SAFETY: the documented entry point; it fills a table of exactly this version.
        let query: Query =
            unsafe { symbol(lib, "optixQueryFunctionTable") }.ok_or("libnvoptix has no function table")?;
        let mut o = Self { context: null_mut(), table: [0; 52] };
        let r = unsafe { query(ABI, 0, null(), null(), o.table.as_mut_ptr().cast(), size_of_val(&o.table)) };
        if r != 0 {
            return Err(format!("the driver does not know OptiX 9.0 (error {r}); version 570 or later is needed"));
        }
        // STOKED_CHECK_RAYS=1 lets OptiX look over everything it is told; slow.
        let check = std::env::var_os("STOKED_CHECK_RAYS").is_some();
        let options = ContextOptions {
            log: if check { say as *const c_void } else { null() },
            data: null_mut(),
            level: if check { 4 } else { 0 },
            check: if check { !0 } else { 0 },
        };
        let mut c = null_mut();
        unsafe { o.context_create(card.context, &options, &mut c) }?;
        o.context = c;
        Ok(o)
    }
}
unsafe extern "C" fn say(level: c_uint, tag: *const c_char, text: *const c_char, _: *mut c_void) {
    unsafe {
        eprintln!(
            "optix {level} {}: {}",
            CStr::from_ptr(tag).to_string_lossy(),
            CStr::from_ptr(text).to_string_lossy()
        );
    }
}
fn optix() -> Result<&'static Optix, String> {
    static O: OnceLock<Result<Optix, String>> = OnceLock::new();
    O.get_or_init(|| Optix::load(card()?)).as_ref().map_err(Clone::clone)
}
pub(crate) fn ready() -> Result<(), String> {
    optix()?;
    crate::compile::optix_headers().map(|_| ())
}

/// Triangles or a scene, ready to be followed. Its number is known once the build was given to the card.
#[derive(Clone)]
pub struct Shape {
    memory: Arc<Memory>,
    handle: Arc<AtomicU64>,
}
impl Shape {
    pub(crate) fn new(m: Memory) -> Self {
        Self { memory: Arc::new(m), handle: Arc::default() }
    }
    pub(crate) fn handle(&self) -> u64 {
        self.handle.load(Ordering::Acquire)
    }
}

/// Stack in bytes for the functions that rays.h does not lay in (`__optix_enabled__`). OptiX's query for a program's
/// stack leaves them out: it says 0 while its compile log says 264 (driver 570.133). Without this a program that kept a
/// stack of its own beside them read memory it must not, and runs ended with CUDA error 700. Four times what the log
/// says; `the_called_search_has_its_stack` in the renderer's tests reads that log again.
pub const CALLED: u32 = 1024;
/// One kernel that follows rays.
pub(crate) struct Program {
    pipeline: Handle,
    groups: [Handle; 3],
    table: Table,
    _records: Memory,
}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}
impl Drop for Program {
    fn drop(&mut self) {
        if let Ok(o) = optix() {
            unsafe {
                let _ = o.pipeline_destroy(self.pipeline);
                for g in self.groups {
                    let _ = o.group_destroy(g);
                }
            }
        }
    }
}
struct Log {
    text: Vec<u8>,
    size: usize,
}
impl Log {
    fn new() -> Self {
        Self { text: vec![0; 8192], size: 8192 }
    }
    fn with<T>(self, r: Result<T, String>) -> Result<T, String> {
        r.map_err(|e| {
            format!("{e}\n{}", CStr::from_bytes_until_nul(&self.text).map_or("".into(), CStr::to_string_lossy))
        })
    }
}
/// Tells whoever waits what is going on, but only if it lasts longer than `after`: until the answer is dropped.
struct Slow {
    over: Option<std::sync::mpsc::Sender<()>>,
    teller: Option<std::thread::JoinHandle<()>>,
}
fn if_slow(
    what: &'static str,
    done: &'static str,
    after: std::time::Duration,
    tell: impl Fn(String) + Send + 'static,
) -> Slow {
    let (over, wait) = std::sync::mpsc::channel();
    let begun = std::time::Instant::now();
    let teller = std::thread::spawn(move || {
        if wait.recv_timeout(after) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            tell(format!("{what} ..."));
            let _ = wait.recv();
            tell(format!("{done}: {:.0} s", begun.elapsed().as_secs_f64()));
        }
    });
    Slow { over: Some(over), teller: Some(teller) }
}
impl Drop for Slow {
    fn drop(&mut self) {
        self.over.take();
        if let Some(t) = self.teller.take() {
            let _ = t.join();
        }
    }
}
// One level of instances, triangles only, no payload.
fn pipeline_options() -> PipelineOptions {
    PipelineOptions {
        motion: 0,
        graph: 1 << 1,
        payloads: 0,
        attributes: 2,
        exceptions: 0,
        params: c"mk_params".as_ptr(),
        kinds: 1 << 31,
        micromaps: 0,
        clusters: 0,
    }
}
/// Turns a program into the card's own code, which takes from seconds to a minute; all kernels of a source come from
/// one piece. Kept until the end. `beside`: while other work goes on.
pub(crate) fn module(card: &Card, code: &[u8], name: &str, beside: bool) -> Result<Handle, String> {
    // Whoever wants the same piece waits for it, and nobody else.
    type Module = Arc<OnceLock<Result<usize, String>>>;
    static MODULES: Mutex<Option<HashMap<[u8; 32], Module>>> = Mutex::new(None);
    let it = MODULES.lock().unwrap().get_or_insert_default().entry(*blake3::hash(code).as_bytes()).or_default().clone();
    it.get_or_init(|| {
        let (o, options) = (optix()?, pipeline_options()); let (mut m, mut log) = (null_mut(), Log::new());
        let how = ModuleOptions { registers: 0, optimize: 0, debug: 0x2350, bound: null(), bounds: 0, payloads: 0, payload: null() };
        let begun = std::time::Instant::now();
        let slow = if beside { if_slow("building the quicker form of the ray tracing program: about a minute, once for this card, driver and version of Stoked; drawing goes on meanwhile (`stoked doctor` builds it ahead)", "quicker form built", std::time::Duration::from_secs(2), |s| eprintln!("{s}")) }
            else { if_slow("compiling the ray tracing program: once for this card, driver and version of Stoked; the processor does it, so the card may show 0 %", "ray tracing program compiled", std::time::Duration::from_secs(5), |s| eprintln!("{s}")) };
        let r = if crate::compile::parts() == 1 { unsafe { o.module_create(o.context, &how, &options, code.as_ptr(), code.len(), log.text.as_mut_ptr().cast(), &mut log.size, &mut m) } } else {
            let mut first = null_mut();
            // SAFETY: `code` and `log` outlive every task: `work_off` comes back only when none is left.
            unsafe { o.module_tasks(o.context, &how, &options, code.as_ptr(), code.len(), log.text.as_mut_ptr().cast(), &mut log.size, &mut m, &mut first) }.and_then(|()| o.work_off(card, first))
                .and_then(|()| { let mut state = 0; unsafe { o.module_state(m, &mut state) }?; if state == 0x2364 { Ok(()) } else { Err(format!("OptiX left a module in state {state:#x}")) } })
        };
        drop(slow); log.with(r)?;
        if std::env::var_os("STOKED_TELL_COMPILE").is_some() { eprintln!("OptiX made {name}'s module in {:.2} s", begun.elapsed().as_secs_f64()); }
        Ok(m as usize)
    }).clone().map(|m| m as Handle)
}
impl Program {
    pub fn new(card: &Card, code: &[u8], name: &str) -> Result<Self, String> {
        let (o, options, module) = (optix()?, pipeline_options(), module(card, code, name, false)?);
        let entry = CString::new(format!("__raygen__{name}")).map_err(|e| e.to_string())?;
        let none = [null::<c_void>(); 6];
        let mut raygen = none;
        raygen[0] = module;
        raygen[1] = entry.as_ptr().cast();
        // Rays need a record to point to for hits and misses, though nothing runs there.
        let what = [
            Group { kind: 0x2421, flags: 0, it: raygen },
            Group { kind: 0x2422, flags: 0, it: none },
            Group { kind: 0x2424, flags: 0, it: none },
        ];
        // SAFETY: all descriptions outlive the calls that read them.
        unsafe {
            let (mut groups, mut log) = ([null_mut(); 3], Log::new());
            let r = o.group_create(
                o.context,
                what.as_ptr(),
                3,
                &0usize,
                log.text.as_mut_ptr().cast(),
                &mut log.size,
                groups.as_mut_ptr(),
            );
            log.with(r)?;
            let (mut pipeline, mut log) = (null_mut(), Log::new());
            let r = o.pipeline_create(
                o.context,
                &options,
                &1,
                groups.as_ptr(),
                3,
                log.text.as_mut_ptr().cast(),
                &mut log.size,
                &mut pipeline,
            );
            log.with(r)?;
            let mut need = 0;
            for g in groups {
                let mut s = Stack::default();
                o.group_stack(g, &mut s, pipeline)?;
                need += s.rg.max(s.ms).max(s.ch);
            }
            o.pipeline_stack(pipeline, CALLED, CALLED, need, 2)?;
            #[repr(C, align(16))]
            struct Records([[u8; 32]; 3]);
            let mut r = Records([[0; 32]; 3]);
            for (g, r) in groups.iter().zip(&mut r.0) {
                o.pack(*g, r.as_mut_ptr().cast())?;
            }
            let records = Memory::new(card, 96, false, false)?;
            card.check((card.cu.up)(records.at, (&raw const r).cast(), 96, null_mut()))?;
            card.check((card.cu.wait_stream)(null_mut()))?;
            let table = Table {
                raygen: records.at,
                miss: records.at + 32,
                miss_stride: 32,
                misses: 1,
                hit: records.at + 64,
                hit_stride: 32,
                hits: 1,
                ..Default::default()
            };
            Ok(Self { pipeline, groups, table, _records: records })
        }
    }
    /// Gives back the memory the arguments are in, to be held until the card is done.
    pub fn launch(&self, card: &Card, stream: Handle, args: &[u8], n: [usize; 3]) -> Result<Memory, String> {
        let o = optix()?;
        let params = Memory::new(card, args.len(), false, false)?;
        // SAFETY: the driver copies `args` before it returns, or it waits.
        unsafe {
            card.check((card.cu.up)(params.at, args.as_ptr().cast(), args.len(), stream))?;
            o.launch(self.pipeline, stream, params.at, args.len(), &self.table, n[0] as u32, n[1] as u32, n[2] as u32)?;
        }
        Ok(params)
    }
}

const FAST_TO_FOLLOW: c_uint = 1 << 2;
fn how() -> BuildOptions {
    BuildOptions { flags: FAST_TO_FOLLOW, operation: 0x2161, keys: 0, motion: 0, begin: 0.0, end: 0.0 }
}
/// Hand the descriptions of some triangles to `f`. All of them are opaque.
fn triangles<R>(t: &[Triangles], f: impl FnOnce(&[Input]) -> Result<R, String>) -> Result<R, String> {
    let at: Vec<Ptr> = t.iter().map(|t| t.points.as_ref().map_or(0, |b| b.it.on_card() + t.points_at as u64)).collect();
    let opaque: c_uint = 1;
    let inputs: Result<Vec<Input>, String> = t
        .iter()
        .zip(&at)
        .map(|(t, at)| {
            let (Some(p), Some(i)) = (&t.points, &t.index) else {
                return Err("triangles without points or corners".into());
            };
            let mut it = InputKind { room: [0; 128] };
            it.triangles = TriangleInput {
                points: at,
                count: ((p.it.len - t.points_at) / t.stride.max(1)) as u32,
                format: 0x2121,
                stride: t.stride as u32,
                index: i.it.on_card() + t.index_at as u64,
                triples: t.count as u32,
                index_format: 0x2103,
                index_stride: 12,
                transform: 0,
                flags: &opaque,
                records: 1,
                offsets: 0,
                offset_size: 0,
                offset_stride: 0,
                first: 0,
                transform_format: 0,
            };
            Ok(Input { kind: 0x2141, it })
        })
        .collect();
    f(&inputs?)
}
fn scene(at: Ptr, count: usize) -> [Input; 1] {
    let mut it = InputKind { room: [0; 128] };
    it.instances = InstanceInput { at, count: count as u32, stride: 0 };
    [Input { kind: 0x2143, it }]
}
fn measure(i: &[Input]) -> Result<Sizes, String> {
    let o = optix()?;
    let mut s = Sizes::default();
    unsafe { o.accel_sizes(o.context, &how(), i.as_ptr(), i.len() as u32, &mut s) }?;
    Ok(s)
}
fn empty(t: &[Triangles]) -> bool {
    t.iter().all(|t| t.count == 0)
}
/// Bytes the finished structure takes, and what building it needs aside.
pub(crate) fn sizes(b: &Build) -> Result<(usize, usize), String> {
    let s = match b {
        Build::Nothing => return Err("nothing to build".into()),
        Build::Shape(t) if empty(t) => return Ok((128, 128)),
        Build::Shape(t) => triangles(t, measure)?,
        Build::Scene { count, .. } => measure(&scene(0, *count))?,
    };
    Ok((s.out, s.temp.max(128)))
}
/// One after the other on one stream, about 0.2 ms each however small. Four or eight streams at once, each build with
/// memory of its own as the guide asks, were three to five times faster, and then the card faulted or hung inside OptiX
/// (driver 570, 5,000 small shapes, within 40 rounds, even fed by a single thread).
pub(crate) fn build(
    card: &Card,
    stream: Handle,
    shape: &Shape,
    what: &Build,
    scratch: Ptr,
) -> Result<Vec<Memory>, String> {
    let o = optix()?;
    let mut hold = vec![];
    let go = |i: &[Input]| {
        let s = measure(i)?;
        if s.out > shape.memory.len {
            return Err(format!("acceleration structure: {} bytes needed, {} there", s.out, shape.memory.len));
        }
        let mut handle = 0;
        unsafe {
            o.accel_build(
                o.context,
                stream,
                &how(),
                i.as_ptr(),
                i.len() as u32,
                scratch,
                s.temp,
                shape.memory.at,
                shape.memory.len,
                &mut handle,
                null(),
                0,
            )
        }?;
        shape.handle.store(handle, Ordering::Release);
        Ok(())
    };
    match what {
        Build::Nothing => return Err("nothing to build".into()),
        // Without a number it is met by no ray.
        Build::Shape(t) if empty(t) => shape.handle.store(0, Ordering::Release),
        Build::Shape(t) => triangles(t, go)?,
        Build::Scene { shapes, placed, count } => {
            let list = placed.as_ref().ok_or("a scene without a list of what is in it")?;
            if !list.it.shared || list.it.len < count * size_of::<Given>() {
                return Err("the list of what is in the scene is too short, or out of the processor's reach".into());
            }
            // SAFETY: checked just now; the processor filled it before the commit.
            let given = unsafe { std::slice::from_raw_parts(list.it.here() as *const Given, *count) };
            let all: Vec<Placed> = given
                .iter()
                .map(|g| {
                    let shape =
                        shapes.get(g.index as usize).ok_or("a scene names a shape that is not in its list")?.handle();
                    let rows = std::array::from_fn(|i| g.columns[i % 4][i / 4]);
                    Ok(Placed {
                        rows,
                        id: g.index,
                        offset: 0,
                        mask: if shape == 0 { 0 } else { g.mask & 255 },
                        flags: 0,
                        shape,
                        pad: [0; 2],
                    })
                })
                .collect::<Result<_, String>>()?;
            if all.is_empty() {
                shape.handle.store(0, Ordering::Release);
                return Ok(hold);
            }
            let m = Memory::new(card, size_of_val(all.as_slice()), false, false)?;
            card.check(unsafe { (card.cu.up)(m.at, all.as_ptr().cast(), size_of_val(all.as_slice()), stream) })?;
            let at = m.at;
            hold.push(m);
            go(&scene(at, all.len()))?;
        }
    }
    Ok(hold)
}

#[cfg(test)]
mod tests {
    use crate::{
        foundation::{NSArray, NSString},
        metal::*,
        rc::Retained,
    };
    use std::ptr::NonNull;
    const PROGRAM: &str = r#"#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Ask { packed_float3 from; float least; packed_float3 to; float most; uint mask, any, pad0, pad1; };
struct Got { uint type, primitive, instance; float distance; float2 at; float2 pad; };
static float2 helper(instance_acceleration_structure scene, float3 p) {
    intersector<triangle_data, instancing> i; i.assume_geometry_type(geometry_type::triangle); i.force_opacity(forced_opacity::opaque); float2 sum = 0;
    for (int k = 0; k < 4; k++) { auto h = i.intersect(ray(p + float3(0, 0, k), float3(0, 0, -1), 0.0, 1e5), scene); if (h.type == intersection_type::none) break; sum += float2(h.distance, 1); }
    return sum;
}
kernel void follow(instance_acceleration_structure scene [[buffer(0)]], device const Ask *ask [[buffer(1)]], device Got *got [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    intersector<triangle_data, instancing> closest; closest.assume_geometry_type(geometry_type::triangle); closest.force_opacity(forced_opacity::opaque);
    intersector<triangle_data, instancing> any = closest; any.accept_any_intersection(true);
    ray q(ask[i].from, ask[i].to, ask[i].least, ask[i].most); auto h = ask[i].any ? any.intersect(q, scene, ask[i].mask) : closest.intersect(q, scene, ask[i].mask);
    got[i].type = h.type == intersection_type::none ? 0 : 1; got[i].primitive = h.primitive_id; got[i].instance = h.instance_id; got[i].distance = h.distance; got[i].at = h.triangle_barycentric_coord;
}
kernel void twice(constant float &scale [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { out[i] = scale * i; }
kernel void deep(instance_acceleration_structure scene [[buffer(0)]], device float4 *out [[buffer(1)]], texture3d<float> in [[texture(0)]], texture3d<float, access::write> to [[texture(1)]], constant float4 &add [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::normalized, filter::linear, address::clamp_to_edge); float3 p = float3(id) + 0.25;
    auto from = [&](float3 x) { float2 h = helper(scene, x); return h.x / max(h.y, 1.0); };
    float sum = 0; for (int k = 0; k < 3; k++) { if (k == 1 && id.x == 1) continue; sum += from(p * 0.5 + float3(0, 0, 5)); }
    out[id.y * 2 + id.x] += float4(sum, helper(scene, float3(p.xy * 0.5, 9)).y, in.sample(smooth, float3(0.5)).x, add.w); to.write(float4(id.x, id.y, sum, 1), id);
}
"#;
    fn size(width: usize, height: usize, depth: usize) -> MTLSize {
        MTLSize { width, height, depth }
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ask {
        from: [f32; 3],
        least: f32,
        to: [f32; 3],
        most: f32,
        mask: u32,
        any: u32,
        pad: [u32; 2],
    }
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Got {
        hit: u32,
        primitive: u32,
        instance: u32,
        distance: f32,
        at: [f32; 2],
        pad: [f32; 2],
    }

    #[test]
    fn only_a_long_wait_is_told() {
        let said = |last: u64, after: u64| {
            let all = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
            let to = all.clone();
            let slow = super::if_slow(
                "compiling",
                "ray tracing program compiled",
                std::time::Duration::from_millis(after),
                move |s| to.lock().unwrap().push(s),
            );
            std::thread::sleep(std::time::Duration::from_millis(last));
            drop(slow);
            all.lock().unwrap().clone()
        };
        assert!(said(0, 60_000).is_empty());
        assert_eq!(said(300, 10), ["compiling ...", "ray tracing program compiled: 0 s"]);
    }
    #[test]
    fn rays_meet_what_they_should() {
        let device = MTLCreateSystemDefaultDevice().expect("a card");
        let queue = device.newCommandQueue().unwrap();
        assert!(device.supportsRaytracing());
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(PROGRAM), None)
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
        let make = |n: &str| {
            device
                .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str(n)).unwrap())
                .unwrap_or_else(|e| panic!("{}", e.localizedDescription()))
        };
        fn put<T: Copy>(d: &crate::runtime::ProtocolObject<dyn MTLDevice>, x: &[T]) -> crate::Buffer {
            let b = d.newBufferWithLength_options(size_of_val(x), MTLResourceOptions::StorageModeShared).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), b.contents().as_ptr().cast(), x.len()) };
            b
        }
        // Two triangles of a square from 0 to 2 in the plane z = 0, behind one point and one triangle that are not
        // used.
        let points = put(&device, &[[9f32, 9., 9.], [0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]]);
        let corners = put(&device, &[[7u32, 7, 7], [0, 1, 2], [0, 2, 3]]);
        let c = queue.commandBuffer().unwrap();
        let b = c.accelerationStructureCommandEncoder().unwrap();
        let build = |d: &MTLAccelerationStructureDescriptor| {
            let s = device.accelerationStructureSizesWithDescriptor(d);
            let a = device.newAccelerationStructureWithSize(s.accelerationStructureSize).unwrap();
            let t = device
                .newBufferWithLength_options(s.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
                .unwrap();
            b.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, d, &t, 0);
            a
        };
        let mesh = |count: usize| {
            let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            g.setVertexBuffer(Some(&points));
            g.setVertexBufferOffset(12);
            g.setVertexStride(12);
            g.setVertexFormat(MTLAttributeFormat::Float3);
            g.setIndexBuffer(Some(&corners));
            g.setIndexBufferOffset(12);
            g.setIndexType(MTLIndexType::UInt32);
            g.setTriangleCount(count);
            g.setOpaque(true);
            let d = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            d.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[Retained::into_super(g)])));
            build(&d)
        };
        let (square, none) = (mesh(2), mesh(0));
        // One as it is, mask 1; one turned a quarter around z (x to y), raised by 3, mask 4; and an empty one in
        // between.
        let still = [[1f32, 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.; 3]];
        let turned = [[0f32, 1., 0.], [-1., 0., 0.], [0., 0., 1.], [2., 0., 3.]];
        let placed = put(
            &device,
            &[
                super::Given { columns: still, options: 0, mask: 1, table: 0, index: 0 },
                super::Given { columns: still, options: 0, mask: 255, table: 0, index: 1 },
                super::Given { columns: turned, options: 0, mask: 4, table: 0, index: 0 },
            ],
        );
        let d = MTLInstanceAccelerationStructureDescriptor::descriptor();
        d.setInstancedAccelerationStructures(Some(&NSArray::from_slice(&[&*square, &*none])));
        d.setInstanceCount(3);
        d.setInstanceDescriptorBuffer(Some(&placed));
        let scene = build(&d);
        b.endEncoding();
        let ray = |from: [f32; 3], to: [f32; 3], least: f32, most: f32, mask: u32, any: u32| Ask {
            from,
            least,
            to,
            most,
            mask,
            any,
            pad: [0; 2],
        };
        let down = [0f32, 0., -1.];
        let asks = [
            ray([1.5, 0.5, 5.], down, 0., 1e5, !0, 0),
            ray([1.5, 0.5, 5.], down, 0., 1e5, 1, 0),
            ray([1.5, 0.5, 5.], down, 0., 1e5, 2, 0),
            ray([1.5, 0.5, 5.], down, 2.5, 1e5, !0, 0),
            ray([1.5, 0.5, 5.], down, 0., 1.5, !0, 0),
            ray([0.5, 1.5, -1.], [0., 0., 1.], 0., 1e5, !0, 0),
            ray([1.5, 0.5, 5.], [0., 0., -2.], 0., 1e5, 4, 0),
            ray([5., 5., 5.], down, 0., 1e5, !0, 0),
            ray([1.5, 0.5, 5.], down, 0., 1e5, !0, 1),
            ray([1.5, 0.5, 5.], [f32::NAN, 0., 0.], 0., 1e5, !0, 0),
            ray([1.5, 0.5, 5.], down, 2., 1., !0, 0),
        ];
        let (ask, got) = (
            put(&device, &asks),
            put(&device, &[Got { hit: 9, primitive: 9, instance: 9, distance: 9., at: [9.; 2], pad: [0.; 2] }; 11]),
        );
        let (sum, twice) = (put(&device, &[[1f32; 4]; 4]), put(&device, &[0f32; 4]));
        let texture = |usage| {
            let d = MTLTextureDescriptor::new();
            d.setTextureType(MTLTextureType::Type3D);
            d.setPixelFormat(MTLPixelFormat::RGBA16Float);
            d.setUsage(MTLTextureUsage(usage));
            unsafe {
                d.setWidth(2);
                d.setHeight(2);
                d.setDepth(1);
            }
            device.newTextureWithDescriptor(&d).unwrap()
        };
        let (seen, drawn) = (texture(1), texture(3));
        let all = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: size(2, 2, 1) };
        let ones = [0x3c00u16; 16];
        unsafe {
            seen.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                all,
                0,
                0,
                NonNull::from(&ones).cast(),
                16,
                32,
            );
        }
        let e = c.computeCommandEncoder().unwrap();
        unsafe {
            e.setComputePipelineState(&make("follow"));
            e.setAccelerationStructure_atBufferIndex(Some(&scene), 0);
            e.setBuffer_offset_atIndex(Some(&ask), 0, 1);
            e.setBuffer_offset_atIndex(Some(&got), 0, 2);
            e.dispatchThreads_threadsPerThreadgroup(size(asks.len(), 1, 1), size(8, 1, 1));
            e.setComputePipelineState(&make("twice"));
            e.setBytes_length_atIndex(NonNull::from(&2f32).cast(), 4, 0);
            e.setBuffer_offset_atIndex(Some(&twice), 0, 1);
            e.dispatchThreads_threadsPerThreadgroup(size(4, 1, 1), size(4, 1, 1));
            e.setComputePipelineState(&make("deep"));
            e.setAccelerationStructure_atBufferIndex(Some(&scene), 0);
            e.setBuffer_offset_atIndex(Some(&sum), 0, 1);
            e.setBytes_length_atIndex(NonNull::from(&[0f32, 0., 0., 6.]).cast(), 16, 2);
            e.setTexture_atIndex(Some(&seen), 0);
            e.setTexture_atIndex(Some(&drawn), 1);
            e.dispatchThreads_threadsPerThreadgroup(size(2, 2, 1), size(8, 8, 1));
        }
        e.endEncoding();
        c.commit();
        c.waitUntilCompleted();
        assert!(c.error().is_none(), "{}", c.error().unwrap().localizedDescription());
        fn read<T: Copy>(b: &crate::Buffer, n: usize) -> Vec<T> {
            unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<T>(), n) }.to_vec()
        }
        let got = read::<Got>(&got, 11);
        let is = |i: usize, instance, primitive, distance: f32, at: [f32; 2]| {
            let g = got[i];
            assert!(
                g.hit == 1
                    && g.instance == instance
                    && g.primitive == primitive
                    && (g.distance - distance).abs() < 1e-5
                    && (g.at[0] - at[0]).abs() < 1e-5
                    && (g.at[1] - at[1]).abs() < 1e-5,
                "ray {i}: {g:?}"
            );
        };
        // In the turned square, the point (1.5, 0.5) lies at (0.5, 0.5) of its own: on the seam, so take what is off it
        // below.
        assert_eq!((got[0].hit, got[0].instance, got[0].distance), (1, 2, 2.0));
        is(1, 0, 0, 5.0, [0.5, 0.25]);
        assert_eq!(got[2].hit, 0);
        is(3, 0, 0, 5.0, [0.5, 0.25]);
        assert_eq!(got[4].hit, 0);
        is(5, 0, 1, 1.0, [0.25, 0.5]);
        assert_eq!((got[6].instance, got[6].distance), (2, 1.0));
        for i in [2, 4, 7, 9, 10] {
            assert_eq!(got[i].hit, 0, "ray {i}");
        }
        assert_eq!(got[8].hit, 1);
        assert_eq!(read::<f32>(&twice, 4), [0.0, 2.0, 4.0, 6.0]);
        // From z = 5.125 down: 2.125 above the raised square, then higher by one each time.
        let one = (2.125 + 3.125 + 4.125 + 5.125) / 4.0;
        for (i, s) in read::<[f32; 4]>(&sum, 4).iter().enumerate() {
            let n = if i % 2 == 1 { 2.0 } else { 3.0 };
            assert_eq!(*s, [1.0 + n * one, 5.0, 2.0, 7.0], "{i}");
        }
        let mut back = [0u16; 16];
        unsafe {
            drawn.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                NonNull::from(&mut back).cast(),
                16,
                32,
                all,
                0,
                0,
            );
        }
        assert_eq!((back[4], back[5], back[7], back[9]), (0x3c00, 0, 0x3c00, 0x3c00));
    }
}
