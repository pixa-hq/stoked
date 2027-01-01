//! The CUDA driver and the run-time compiler, found when the program starts. Names and layouts follow NVIDIA's
//! documented C interface.
#![allow(non_snake_case, clippy::missing_transmute_annotations)]
use std::{
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    sync::OnceLock,
};

pub type Ptr = u64;
pub type Handle = *mut c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Array3D {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub format: c_uint,
    pub channels: c_uint,
    pub flags: c_uint,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Side {
    pub x_bytes: usize,
    pub y: usize,
    pub z: usize,
    pub lod: usize,
    pub kind: c_uint,
    pub host: *mut c_void,
    pub device: Ptr,
    pub array: Handle,
    pub reserved: Handle,
    pub pitch: usize,
    pub height: usize,
}
impl Default for Side {
    fn default() -> Self {
        Self {
            x_bytes: 0,
            y: 0,
            z: 0,
            lod: 0,
            kind: 0,
            host: std::ptr::null_mut(),
            device: 0,
            array: std::ptr::null_mut(),
            reserved: std::ptr::null_mut(),
            pitch: 0,
            height: 0,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Copy3D {
    pub from: Side,
    pub to: Side,
    pub width_bytes: usize,
    pub height: usize,
    pub depth: usize,
}
#[repr(C)]
pub struct Resource {
    pub kind: c_uint,
    pub handle: Handle,
    pub rest: [u64; 15],
    pub flags: c_uint,
}
#[repr(C)]
#[derive(Default)]
pub struct Reading {
    pub address: [c_uint; 3],
    pub filter: c_uint,
    pub flags: c_uint,
    pub anisotropy: c_uint,
    pub mip_filter: c_uint,
    pub bias: f32,
    pub least: f32,
    pub most: f32,
    pub border: [f32; 4],
    pub reserved: [c_int; 12],
}
pub const HOST: c_uint = 1;
pub const DEVICE: c_uint = 2;
pub const ARRAY: c_uint = 3;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(lib: Handle, name: *const c_char) -> Handle;
}
/// Open the first library that is there.
pub fn open(names: &[String]) -> Option<Handle> {
    names.iter().find_map(|n| {
        let c = CString::new(n.as_str()).ok()?;
        let h = unsafe { dlopen(c.as_ptr(), 2) };
        (!h.is_null()).then_some(h)
    })
}
/// # Safety
/// `F` must be the type of the function of that name.
pub unsafe fn symbol<F: Copy>(lib: Handle, name: &str) -> Option<F> {
    let c = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    (!p.is_null()).then(|| unsafe { std::mem::transmute_copy(&p) })
}

macro_rules! library { ($(#[$m:meta])* $name:ident { $($f:ident = $sym:literal ($($a:ty),*);)* }) => {
    $(#[$m])* pub struct $name { $(pub $f: unsafe extern "C" fn($($a),*) -> c_int),* }
    unsafe impl Send for $name {} unsafe impl Sync for $name {}
    impl $name { fn load(lib: Handle) -> Result<Self, String> { Ok(Self { $($f: unsafe { symbol(lib, $sym) }.ok_or(concat!($sym, " is missing; the driver is too old"))?),* }) } }
} }
library! { /// The driver.
Driver {
    init = "cuInit"(c_uint); device = "cuDeviceGet"(*mut c_int, c_int); name = "cuDeviceGetName"(*mut c_char, c_int, c_int); attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int); total = "cuDeviceTotalMem_v2"(*mut usize, c_int);
    context = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int); current = "cuCtxSetCurrent"(Handle); say = "cuGetErrorString"(c_int, *mut *const c_char);
    shared = "cuMemAllocManaged"(*mut Ptr, usize, c_uint); private = "cuMemAlloc_v2"(*mut Ptr, usize); free = "cuMemFree_v2"(Ptr);
    host_alloc = "cuMemHostAlloc"(*mut *mut c_void, usize, c_uint); host_free = "cuMemFreeHost"(*mut c_void);
    set8_later = "cuMemsetD8Async"(Ptr, u8, usize, Handle); up = "cuMemcpyHtoDAsync_v2"(Ptr, *const c_void, usize, Handle); down = "cuMemcpyDtoH_v2"(*mut c_void, Ptr, usize); down_later = "cuMemcpyDtoHAsync_v2"(*mut c_void, Ptr, usize, Handle); within = "cuMemcpyDtoDAsync_v2"(Ptr, Ptr, usize, Handle); fetch = "cuMemPrefetchAsync"(Ptr, usize, c_int, Handle); copy3 = "cuMemcpy3D_v2"(*const Copy3D);
    array = "cuArray3DCreate_v2"(*mut Handle, *const Array3D); drop_array = "cuArrayDestroy"(Handle); mips = "cuMipmappedArrayCreate"(*mut Handle, *const Array3D, c_uint); mip = "cuMipmappedArrayGetLevel"(*mut Handle, Handle, c_uint); drop_mips = "cuMipmappedArrayDestroy"(Handle);
    texture = "cuTexObjectCreate"(*mut u64, *const Resource, *const Reading, *const c_void); drop_texture = "cuTexObjectDestroy"(u64); surface = "cuSurfObjectCreate"(*mut u64, *const Resource); drop_surface = "cuSurfObjectDestroy"(u64);
    load = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *mut c_uint, *mut *mut c_void); unload = "cuModuleUnload"(Handle); function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char); function_attribute = "cuFuncGetAttribute"(*mut c_int, c_int, Handle);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    launch_together = "cuLaunchCooperativeKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void); at_once = "cuOccupancyMaxActiveBlocksPerMultiprocessor"(*mut c_int, Handle, c_int, usize);
    stream = "cuStreamCreate"(*mut Handle, c_uint); wait_stream = "cuStreamSynchronize"(Handle); drop_stream = "cuStreamDestroy_v2"(Handle);
    event = "cuEventCreate"(*mut Handle, c_uint); record = "cuEventRecord"(Handle, Handle); query = "cuEventQuery"(Handle); wait = "cuEventSynchronize"(Handle); elapsed = "cuEventElapsedTime_v2"(*mut f32, Handle, Handle); drop_event = "cuEventDestroy_v2"(Handle);
} }
library! { /// The run-time compiler.
Compiler {
    create = "nvrtcCreateProgram"(*mut Handle, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char); destroy = "nvrtcDestroyProgram"(*mut Handle); compile = "nvrtcCompileProgram"(Handle, c_int, *const *const c_char);
    log_size = "nvrtcGetProgramLogSize"(Handle, *mut usize); log = "nvrtcGetProgramLog"(Handle, *mut c_char); size = "nvrtcGetCUBINSize"(Handle, *mut usize); code = "nvrtcGetCUBIN"(Handle, *mut u8); ptx_size = "nvrtcGetPTXSize"(Handle, *mut usize); ptx = "nvrtcGetPTX"(Handle, *mut c_char); ir_size = "nvrtcGetOptiXIRSize"(Handle, *mut usize); ir = "nvrtcGetOptiXIR"(Handle, *mut u8); version = "nvrtcVersion"(*mut c_int, *mut c_int);
} }

/// Where the CUDA toolkit is.
pub fn toolkit() -> String {
    std::env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into())
}
/// A compiler from a place of its own, beside the usual one.
pub fn compiler_at(path: &str) -> Result<Compiler, String> {
    Compiler::load(open(&[path.into()]).ok_or(format!("{path} does not open as a library"))?)
}
pub fn compiler() -> Result<&'static Compiler, String> {
    static C: OnceLock<Result<Compiler, String>> = OnceLock::new();
    C.get_or_init(|| {
        let names: Vec<String> = [format!("{}/lib64/libnvrtc.so.12", toolkit()), "libnvrtc.so.12".into(), "libnvrtc.so.13".into(), "libnvrtc.so".into()].into();
        let c = Compiler::load(open(&names).ok_or("no libnvrtc: install the CUDA toolkit or set CUDA_HOME")?)?;
        // Seen on 29 December 2026: with 13.0 two equal cloths reckoned in one process part after three frames, with 12.8 they do not. The order above takes 12 where both are there.
        let mut v = (0, 0); unsafe { (c.version)(&mut v.0, &mut v.1) };
        if v.0 > 12 { eprintln!("WARNING: this is the CUDA {}.{} compiler. With 13.0 CLOTH DOES NOT REPEAT ITSELF, and results differ from those of 12.8. Install the libraries libnvrtc.so.12 and libnvrtc-builtins.so.12.8 beside it.", v.0, v.1); }
        Ok(c)
    }).as_ref().map_err(Clone::clone)
}

pub struct Card {
    pub cu: Driver,
    pub context: Handle,
    pub name: String,
    pub arch: (i32, i32),
    pub total: usize,
    /// Multiprocessors.
    pub units: usize,
    /// A line of its own for clearing new memory: on the common one a clear would wait for all that runs.
    pub side: Handle,
}
unsafe impl Send for Card {}
unsafe impl Sync for Card {}
impl Card {
    /// Asks for all pages of shared memory at once, on the card (0) or for the processor (-1). They come by themselves
    /// as well, but only when something touches them and one lot after the other: for the card to clear 512 MB took 246
    /// ms, and takes 9 with this; to read what the processor wrote 242, and 29 (L40S). For less than a megabyte asking
    /// gains nothing. Where the driver cannot do it, it says so, and all goes the slow way.
    pub fn fetch(&self, at: Ptr, n: usize, to: c_int) {
        if n >= 1 << 20 {
            unsafe { (self.cu.fetch)(at, n, to, self.side) };
        }
    }
    /// Fills memory that nobody uses yet, and waits until that is done.
    pub fn fill(&self, at: Ptr, x: u8, n: usize, shared: bool) -> Result<(), String> {
        if shared {
            self.fetch(at, n, 0);
        }
        self.check(unsafe { (self.cu.set8_later)(at, x, n, self.side) })?;
        self.check(unsafe { (self.cu.wait_stream)(self.side) })
    }
    pub fn check(&self, r: c_int) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let mut s = std::ptr::null();
        unsafe { (self.cu.say)(r, &mut s) };
        Err(if s.is_null() {
            format!("CUDA error {r}")
        } else {
            format!("{} (CUDA error {r})", unsafe { CStr::from_ptr(s) }.to_string_lossy())
        })
    }
    /// Every thread has to say once which card it means.
    pub fn enter(&self) {
        thread_local!(static IN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
        if !IN.get() {
            unsafe { (self.cu.current)(self.context) };
            IN.set(true);
        }
    }
}
/// The first NVIDIA card of this machine.
pub fn card() -> Result<&'static Card, String> {
    static C: OnceLock<Result<Card, String>> = OnceLock::new();
    let c = C
        .get_or_init(|| {
            let cu = Driver::load(
                open(&["libcuda.so.1".into(), "libcuda.so".into()]).ok_or("no libcuda: no NVIDIA driver")?,
            )?;
            let ok = |r: c_int| if r == 0 { Ok(()) } else { Err(format!("CUDA error {r}")) };
            unsafe {
                ok((cu.init)(0))?;
                let (mut device, mut context, mut name, mut total) = (0, std::ptr::null_mut(), [0 as c_char; 128], 0);
                ok((cu.device)(&mut device, 0))?;
                ok((cu.context)(&mut context, device))?;
                ok((cu.name)(name.as_mut_ptr(), 128, device))?;
                ok((cu.total)(&mut total, device))?;
                let get = |k| {
                    let mut v = 0;
                    ok((cu.attribute)(&mut v, k, device)).map(|_| v)
                };
                let mut side = std::ptr::null_mut();
                ok((cu.current)(context))?;
                ok((cu.stream)(&mut side, 1))?;
                Ok(Card {
                    side,
                    context,
                    name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
                    arch: (get(75)?, get(76)?),
                    total,
                    units: get(16)? as usize,
                    cu,
                })
            }
        })
        .as_ref()
        .map_err(Clone::clone)?;
    c.enter();
    Ok(c)
}
