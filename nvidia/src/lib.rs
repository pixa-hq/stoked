//! The part of Apple's Metal API that Stoked uses, on NVIDIA cards under Linux: the same names and methods as the
//! crates `objc2`, `objc2-foundation` and `objc2-metal`, so that solvers and renderer are the same source on both.
//! Buffers are managed memory, which processor and card both see; textures are CUDA arrays; programs are rewritten to
//! CUDA C++ (`rewrite.rs`, `metal.h`) and compiled when loaded. Work is put down as it is encoded and given to the card
//! at `commit`, in the order of the queue.
#![cfg(target_os = "linux")]
#![allow(
    non_snake_case,
    non_upper_case_globals,
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    clippy::new_without_default
)]
mod compile;
/// Compile a program as the engine would, without running it. `rays`: its kernels that follow rays. Gives back their
/// names. For the instruments' own tests: do their variants of a program compile?
pub fn check_variants(source: &str) -> [Result<(), String>; 2] {
    let go = |f: fn(&cuda::Card, &str) -> Result<compile::Code, String>| card().and_then(|c| f(c, source)).map(|_| ());
    [go(compile::seen), go(compile::wide)]
}
pub fn check(source: &str, rays: bool) -> Result<Vec<String>, String> {
    compile::compile(card()?, source, rays).map(|c| c.kernels.into_iter().map(|k| k.name).collect())
}
mod cuda;
pub mod doctor;
mod layout;
mod probe;
mod rays;
pub use rays::CALLED;
mod forms;
pub use forms::{Frame, built, forms, frame};
pub mod rewrite;
mod unset;
use cuda::{ARRAY, Array3D, Card, Copy3D, HOST, Handle, Ptr, Reading, Resource, Side, card};
use rewrite::{Arg, Kernel};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, VecDeque},
    ffi::{CString, c_void},
    ptr::{NonNull, null_mut},
    sync::{Arc, Mutex, OnceLock},
};

pub mod rc {
    use std::sync::Arc;
    /// A counted reference.
    pub struct Retained<T: ?Sized>(pub(crate) Arc<T>);
    impl<T> Retained<T> {
        pub(crate) fn new(t: T) -> Self {
            Self(Arc::new(t))
        }
    }
    impl<T: ?Sized> Clone for Retained<T> {
        fn clone(&self) -> Self {
            Self(self.0.clone())
        }
    }
    impl<T: ?Sized> std::ops::Deref for Retained<T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.0
        }
    }
    impl<T: ?Sized + std::fmt::Display> std::fmt::Display for Retained<T> {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            self.0.fmt(f)
        }
    }
    impl<T: ?Sized> std::fmt::Debug for Retained<T> {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("Retained")
        }
    }
    impl Retained<crate::metal::MTLAccelerationStructureTriangleGeometryDescriptor> {
        pub fn into_super(this: Self) -> Self {
            this
        }
    }
    pub struct AutoreleasePool;
    pub fn autoreleasepool<T>(f: impl FnOnce(&AutoreleasePool) -> T) -> T {
        f(&AutoreleasePool)
    }
}
pub mod runtime {
    /// Which thing stands behind a protocol.
    pub trait Protocol {
        type Object;
    }
    pub struct ProtocolObject<P: ?Sized + Protocol> {
        pub(crate) it: P::Object,
    }
    /// Tells Metal which memory a pass will touch; CUDA does not need to know.
    static ANY: ProtocolObject<dyn crate::metal::MTLResource> = ProtocolObject { it: () };
    impl ProtocolObject<dyn crate::metal::MTLResource> {
        pub fn from_ref<T: ?Sized>(_: &T) -> &'static Self {
            &ANY
        }
    }
}
pub mod foundation {
    use crate::rc::Retained;
    pub struct NSString(pub(crate) String);
    impl NSString {
        #[allow(clippy::should_implement_trait)] // named as in Metal's bindings, whose place it takes
        pub fn from_str(s: &str) -> Retained<Self> {
            Retained::new(Self(s.into()))
        }
    }
    impl std::fmt::Display for NSString {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }
    pub struct NSError(pub(crate) String);
    impl NSError {
        pub fn localizedDescription(&self) -> Retained<NSString> {
            NSString::from_str(&self.0)
        }
    }
    pub struct NSArray<T>(pub(crate) Vec<Retained<T>>);
    impl<T> NSArray<T> {
        pub fn from_retained_slice(s: &[Retained<T>]) -> Retained<Self> {
            Retained::new(Self(s.to_vec()))
        }
    }
    impl NSArray<crate::runtime::ProtocolObject<dyn crate::metal::MTLAccelerationStructure>> {
        pub fn from_slice(
            s: &[&crate::runtime::ProtocolObject<dyn crate::metal::MTLAccelerationStructure>],
        ) -> Retained<Self> {
            Retained::new(Self(s.iter().map(|a| Retained::new(a.again())).collect()))
        }
    }
}
use rc::Retained;
use runtime::{Protocol, ProtocolObject};

pub mod metal {
    pub use super::{MTLCreateSystemDefaultDevice, api::*};
}
// One crate stands in for three: `extern crate stoked_nvidia as objc2` and so on.
pub use api::*;
pub use foundation::{NSArray, NSError, NSString};
mod api {
    use super::*;
    macro_rules! protocols { ($($p:ident => $o:ty),* $(,)?) => { $(pub trait $p {} impl Protocol for dyn $p { type Object = $o; })* } }
    protocols!(MTLDevice => Device, MTLCommandQueue => Arc<Queue>, MTLCommandBuffer => Arc<Command>, MTLComputeCommandEncoder => Encoder, MTLBlitCommandEncoder => Arc<Command>, MTLAccelerationStructureCommandEncoder => Arc<Command>,
        MTLBuffer => Memory, MTLTexture => Picture, MTLLibrary => Library, MTLFunction => Function, MTLComputePipelineState => Pipeline, MTLAccelerationStructure => rays::Shape, MTLResource => ());
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MTLSize {
        pub width: usize,
        pub height: usize,
        pub depth: usize,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MTLOrigin {
        pub x: usize,
        pub y: usize,
        pub z: usize,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MTLRegion {
        pub origin: MTLOrigin,
        pub size: MTLSize,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLResourceOptions {
        StorageModeShared,
        StorageModePrivate,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLStorageMode {
        Shared,
        Private,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLTextureType {
        Type2D,
        Type3D,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MTLTextureUsage(pub usize);
    impl MTLTextureUsage {
        pub const ShaderRead: Self = Self(1);
        pub const ShaderWrite: Self = Self(2);
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLResourceUsage {
        Read,
        Write,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLIndexType {
        UInt32,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLAttributeFormat {
        Float3,
    }
    /// Numbered as `metal.h` knows them.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum MTLPixelFormat {
        R32Float = 1,
        RG32Float,
        RGBA32Float,
        R16Float,
        RG16Float,
        RGBA16Float,
        RGBA8Unorm,
        RGBA8Snorm,
    }
    impl MTLPixelFormat {
        /// CUDA's name for the kind of number, how many there are, and bytes in all.
        pub(crate) fn parts(self) -> (u32, u32, usize) {
            match self {
                Self::R32Float => (0x20, 1, 4),
                Self::RG32Float => (0x20, 2, 8),
                Self::RGBA32Float => (0x20, 4, 16),
                Self::R16Float => (0x10, 1, 2),
                Self::RG16Float => (0x10, 2, 4),
                Self::RGBA16Float => (0x10, 4, 8),
                Self::RGBA8Unorm => (0x01, 4, 4),
                Self::RGBA8Snorm => (0x08, 4, 4),
            }
        }
    }
    pub struct MTLCompileOptions;

    #[derive(Clone, Copy)]
    pub(crate) struct TextureShape {
        pub kind: MTLTextureType,
        pub format: MTLPixelFormat,
        pub usage: usize,
        pub n: [usize; 3],
        pub mips: usize,
    }
    pub struct MTLTextureDescriptor(pub(crate) Cell<TextureShape>);
    unsafe impl Sync for MTLTextureDescriptor {}
    impl MTLTextureDescriptor {
        pub fn new() -> Retained<Self> {
            Retained::new(Self(Cell::new(TextureShape {
                kind: MTLTextureType::Type2D,
                format: MTLPixelFormat::RGBA8Unorm,
                usage: 1,
                n: [1; 3],
                mips: 1,
            })))
        }
        pub unsafe fn texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format: MTLPixelFormat,
            width: usize,
            height: usize,
            mipmapped: bool,
        ) -> Retained<Self> {
            assert!(!mipmapped, "flat textures with smaller copies are not supported on NVIDIA cards");
            let d = Self::new();
            d.change(|s| {
                s.format = format;
                s.n = [width, height, 1];
            });
            d
        }
        fn change(&self, f: impl FnOnce(&mut TextureShape)) {
            let mut s = self.0.get();
            f(&mut s);
            self.0.set(s);
        }
        pub fn setTextureType(&self, k: MTLTextureType) {
            self.change(|s| s.kind = k);
        }
        pub fn setPixelFormat(&self, f: MTLPixelFormat) {
            self.change(|s| s.format = f);
        }
        pub fn setUsage(&self, u: MTLTextureUsage) {
            self.change(|s| s.usage = u.0);
        }
        pub fn setStorageMode(&self, _: MTLStorageMode) {}
        pub unsafe fn setWidth(&self, n: usize) {
            self.change(|s| s.n[0] = n);
        }
        pub unsafe fn setHeight(&self, n: usize) {
            self.change(|s| s.n[1] = n);
        }
        pub unsafe fn setDepth(&self, n: usize) {
            self.change(|s| s.n[2] = n);
        }
        pub unsafe fn setMipmapLevelCount(&self, n: usize) {
            self.change(|s| s.mips = n);
        }
    }

    /// Triangles of one shape: where their points and corners are.
    #[derive(Clone, Default)]
    pub(crate) struct Triangles {
        pub points: Option<Buffer>,
        pub points_at: usize,
        pub stride: usize,
        pub index: Option<Buffer>,
        pub index_at: usize,
        pub count: usize,
    }
    pub struct MTLAccelerationStructureTriangleGeometryDescriptor(pub(crate) Mutex<Triangles>);
    impl MTLAccelerationStructureTriangleGeometryDescriptor {
        pub fn descriptor() -> Retained<Self> {
            Retained::new(Self(Mutex::default()))
        }
        fn change(&self, f: impl FnOnce(&mut Triangles)) {
            f(&mut self.0.lock().unwrap());
        }
        pub fn setVertexBuffer(&self, b: Option<&Buffer>) {
            self.change(|t| t.points = b.cloned());
        }
        pub fn setVertexBufferOffset(&self, n: usize) {
            self.change(|t| t.points_at = n);
        }
        pub fn setVertexStride(&self, n: usize) {
            self.change(|t| t.stride = n);
        }
        pub fn setVertexFormat(&self, _: MTLAttributeFormat) {}
        pub fn setIndexBuffer(&self, b: Option<&Buffer>) {
            self.change(|t| t.index = b.cloned());
        }
        pub fn setIndexBufferOffset(&self, n: usize) {
            self.change(|t| t.index_at = n);
        }
        pub fn setIndexType(&self, _: MTLIndexType) {}
        pub fn setTriangleCount(&self, n: usize) {
            self.change(|t| t.count = n);
        }
        pub fn setOpaque(&self, _: bool) {}
    }
    /// What to build: one shape of triangles, or a scene of shapes.
    #[derive(Clone)]
    pub(crate) enum Build {
        Nothing,
        Shape(Vec<Triangles>),
        Scene { shapes: Vec<rays::Shape>, placed: Option<Buffer>, count: usize },
    }
    pub struct MTLAccelerationStructureDescriptor(pub(crate) Mutex<Build>);
    pub struct MTLPrimitiveAccelerationStructureDescriptor(MTLAccelerationStructureDescriptor);
    impl std::ops::Deref for MTLPrimitiveAccelerationStructureDescriptor {
        type Target = MTLAccelerationStructureDescriptor;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }
    impl MTLPrimitiveAccelerationStructureDescriptor {
        pub fn descriptor() -> Retained<Self> {
            Retained::new(Self(MTLAccelerationStructureDescriptor(Mutex::new(Build::Nothing))))
        }
        pub fn setGeometryDescriptors(&self, a: Option<&NSArray<MTLAccelerationStructureTriangleGeometryDescriptor>>) {
            *self.0.0.lock().unwrap() =
                Build::Shape(a.map_or(vec![], |a| a.0.iter().map(|g| (**g).0.lock().unwrap().clone()).collect()));
        }
    }
    pub struct MTLInstanceAccelerationStructureDescriptor(MTLAccelerationStructureDescriptor);
    impl std::ops::Deref for MTLInstanceAccelerationStructureDescriptor {
        type Target = MTLAccelerationStructureDescriptor;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }
    impl MTLInstanceAccelerationStructureDescriptor {
        pub fn descriptor() -> Retained<Self> {
            Retained::new(Self(MTLAccelerationStructureDescriptor(Mutex::new(Build::Scene {
                shapes: vec![],
                placed: None,
                count: 0,
            }))))
        }
        fn change(&self, f: impl FnOnce(&mut Vec<rays::Shape>, &mut Option<Buffer>, &mut usize)) {
            if let Build::Scene { shapes, placed, count } = &mut *self.0.0.lock().unwrap() {
                f(shapes, placed, count);
            }
        }
        pub fn setInstancedAccelerationStructures(
            &self,
            a: Option<&NSArray<ProtocolObject<dyn MTLAccelerationStructure>>>,
        ) {
            self.change(|s, _, _| *s = a.map_or(vec![], |a| a.0.iter().map(|x| x.it.clone()).collect()));
        }
        pub fn setInstanceCount(&self, n: usize) {
            self.change(|_, _, c| *c = n);
        }
        pub fn setInstanceDescriptorBuffer(&self, b: Option<&Buffer>) {
            self.change(|_, p, _| *p = b.cloned());
        }
    }
    pub struct MTLAccelerationStructureSizes {
        pub accelerationStructureSize: usize,
        pub buildScratchBufferSize: usize,
        pub refitScratchBufferSize: usize,
    }
}
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
fn wrap<P: ?Sized + Protocol>(it: P::Object) -> Retained<ProtocolObject<P>> {
    Retained::new(ProtocolObject { it })
}
fn error(e: impl ToString) -> Retained<NSError> {
    Retained::new(NSError(e.to_string()))
}
/// Something went wrong where Metal's interface has no way to say what: say it here.
fn complain(what: &str, e: impl std::fmt::Display) {
    eprintln!("nvidia: {what}: {e}");
}

// ---- Memory.
/// Freed memory waits here for the next buffer of its size: asking the driver takes longer than most kernels.
#[derive(Default)]
struct Pool {
    free: HashMap<(bool, usize), Vec<Ptr>>,
    held: usize,
}
static POOL: Mutex<Option<Pool>> = Mutex::new(None);
const KEEP: usize = 6 << 30;
static MADE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub struct Memory {
    at: Ptr,
    len: usize,
    room: usize,
    shared: bool,
    /// The how manyth it is; a name that is the same in the next run.
    serial: usize,
    /// Shared memory is cleared by whoever touches it first, processor or card: cleared by the card, all of it would
    /// have to come back page by page for the processor to write.
    clean: OnceLock<()>,
    /// The processor may have pages of it.
    away: std::sync::atomic::AtomicBool,
}
fn room(n: usize) -> usize {
    if n <= 1 << 16 { n.max(256).next_power_of_two() } else { n.next_multiple_of(1 << 16) }
}
impl Memory {
    fn new(card: &Card, len: usize, shared: bool, clean: bool) -> Result<Self, String> {
        // What the processor sees gets pages of its own. Two small buffers on one page drag each other back and forth:
        // the counter at which the groups of a launch meet, next to a number read every step, took eight times as long.
        let room = room(if shared { len.max(4096) } else { len });
        let old = {
            let mut p = POOL.lock().unwrap();
            let p = p.get_or_insert_default();
            let at = p.free.get_mut(&(shared, room)).and_then(Vec::pop);
            if at.is_some() {
                p.held -= room;
            }
            at
        };
        let make = || {
            let mut at = 0;
            let r =
                unsafe { if shared { (card.cu.shared)(&mut at, room, 1) } else { (card.cu.private)(&mut at, room) } };
            card.check(r).map(|_| at)
        };
        let at = match old {
            Some(at) => at,
            None => make().or_else(|_| {
                Self::give_back(card);
                make()
            })?,
        };
        let m = Self {
            at,
            len,
            room,
            shared,
            serial: MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            clean: OnceLock::new(),
            away: Default::default(),
        };
        // Metal hands out memory full of zeros.
        if !clean {
            let _ = m.clean.set(());
        }
        if clean && !shared {
            let _ = m.clean.set(());
            card.fill(at, probe::FILL.unwrap_or(0), room, false)?;
        }
        Ok(m)
    }
    /// Where it is, for the card to use.
    fn on_card(&self) -> Ptr {
        self.clean.get_or_init(|| {
            if let Err(e) = card().and_then(|c| c.fill(self.at, 0, self.room, true)) {
                complain("clearing a buffer", e);
            }
        });
        // What the processor has written comes over at once and not page by page. This only asks, and nothing waits for
        // it.
        if self.away.swap(false, std::sync::atomic::Ordering::Relaxed)
            && let Ok(c) = card()
        {
            c.fetch(self.at, self.room, 0);
        }
        self.at
    }
    /// Where it is, for the processor.
    fn here(&self) -> *mut u8 {
        self.away.store(self.shared, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: shared memory of this size, which nobody has seen yet.
        self.clean.get_or_init(|| unsafe {
            if let Ok(c) = card() {
                c.fetch(self.at, self.room, -1);
            }
            std::ptr::write_bytes(self.at as *mut u8, 0, self.room)
        });
        self.at as *mut u8
    }
    fn give_back(card: &Card) {
        if let Some(p) = POOL.lock().unwrap().take() {
            for at in p.free.into_values().flatten() {
                unsafe { (card.cu.free)(at) };
            }
        }
    }
}
impl Drop for Memory {
    fn drop(&mut self) {
        let mut p = POOL.lock().unwrap();
        let p = p.get_or_insert_default();
        if p.held + self.room <= KEEP {
            p.held += self.room;
            p.free.entry((self.shared, self.room)).or_default().push(self.at);
        } else if let Ok(c) = card() {
            unsafe { (c.cu.free)(self.at) };
        }
    }
}
impl ProtocolObject<dyn MTLBuffer> {
    pub fn contents(&self) -> NonNull<c_void> {
        assert!(self.it.shared, "private memory has no contents");
        NonNull::new(self.it.here().cast()).expect("memory")
    }
    pub fn length(&self) -> usize {
        self.it.len
    }
    /// Its first numbers, copied. Unlike a look at `contents` this leaves the memory on the card, where it would come
    /// over and go back page by page. Nothing may be running that writes it. Only here, not in Metal.
    pub fn copied<T: Copy>(&self, n: usize) -> Vec<T> {
        let bytes = n * size_of::<T>();
        assert!(self.it.shared && bytes <= self.it.len, "a copy past the end of a buffer");
        let mut v = Vec::<T>::with_capacity(n);
        if n == 0 {
            return v;
        }
        // SAFETY: both hold that many bytes, and the call comes back when all are there. As with `contents`, the caller
        // knows what kind of numbers they are.
        match card().and_then(|c| c.check(unsafe { (c.cu.down)(v.as_mut_ptr().cast(), self.it.on_card(), bytes) })) {
            Ok(()) => unsafe { v.set_len(n) },
            Err(e) => {
                complain("copying a buffer", e);
                v.extend_from_slice(unsafe { std::slice::from_raw_parts(self.contents().as_ptr().cast(), n) });
            }
        }
        v
    }
}

/// What a kernel gets for each texture. Keep in step with `mk_tex` in metal.h.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TexArg {
    fetch: u64,
    surf: u64,
    smp: [u64; 3],
    w: u32,
    h: u32,
    d: u32,
    mips: u32,
    format: u32,
    pad: u32,
}
pub struct Picture {
    shape: TextureShape,
    array: Handle,
    mips: Handle,
    arg: TexArg,
    /// Reading and writing of each smaller copy.
    levels: Vec<(u64, u64)>,
}
unsafe impl Send for Picture {}
unsafe impl Sync for Picture {}
impl Picture {
    fn new(card: &Card, s: TextureShape) -> Result<Self, String> {
        let (format, channels, _) = s.format.parts();
        let flat = s.kind == MTLTextureType::Type2D;
        let d =
            Array3D { width: s.n[0], height: s.n[1], depth: if flat { 0 } else { s.n[2] }, format, channels, flags: 2 };
        let mut p = Self {
            shape: s,
            array: null_mut(),
            mips: null_mut(),
            arg: TexArg {
                w: s.n[0] as u32,
                h: s.n[1] as u32,
                d: s.n[2] as u32,
                mips: s.mips as u32,
                format: s.format as u32,
                ..Default::default()
            },
            levels: vec![],
        };
        // SAFETY: the driver copies all descriptions; handles are given back in `drop`.
        unsafe {
            let cu = &card.cu;
            if s.mips > 1 {
                card.check((cu.mips)(&mut p.mips, &d, s.mips as u32))?;
                card.check((cu.mip)(&mut p.array, p.mips, 0))?;
            } else {
                card.check((cu.array)(&mut p.array, &d))?;
            }
            let resource = |kind, handle| Resource { kind, handle, rest: [0; 15], flags: 0 };
            let whole = if s.mips > 1 { resource(1, p.mips) } else { resource(0, p.array) };
            let one = resource(0, p.array);
            card.check((cu.surface)(&mut p.arg.surf, &one))?;
            card.check((cu.texture)(
                &mut p.arg.fetch,
                &one,
                &Reading { address: [3; 3], ..Default::default() },
                std::ptr::null(),
            ))?;
            for (i, address) in [1u32, 0, 3].into_iter().enumerate() {
                card.check((cu.texture)(
                    &mut p.arg.smp[i],
                    &whole,
                    &Reading {
                        address: [address; 3],
                        filter: 1,
                        flags: 2 | 0x20,
                        most: (s.mips - 1) as f32,
                        ..Default::default()
                    },
                    std::ptr::null(),
                ))?;
            }
            if s.mips <= 1 {
                Self::wipe(card, &s, p.array, 0)?;
            }
            for k in 0..if s.mips > 1 { s.mips } else { 0 } {
                let (mut a, mut l) = (null_mut(), (0, 0));
                card.check((cu.mip)(&mut a, p.mips, k as u32))?;
                Self::wipe(card, &s, a, k)?;
                let r = resource(0, a);
                card.check((cu.surface)(&mut l.1, &r))?;
                let got = card.check((cu.texture)(
                    &mut l.0,
                    &r,
                    &Reading { address: [1; 3], filter: 1, flags: 2, ..Default::default() },
                    std::ptr::null(),
                ));
                p.levels.push(l);
                got?;
            }
        }
        Ok(p)
    }
    /// Zeros in a new texture, as Metal gives it: the driver leaves whatever was there before. Slice by slice, from one
    /// empty slice.
    fn wipe(card: &Card, s: &TextureShape, array: Handle, level: usize) -> Result<(), String> {
        let n = s.n.map(|x| (x >> level).max(1));
        let row = n[0] * s.format.parts().2;
        let none = Memory::new(card, row * n[1], false, true)?;
        for z in 0..n[2] {
            let (from, to) = (
                Side { kind: cuda::DEVICE, device: none.at, pitch: row, height: n[1], ..Default::default() },
                Side { kind: ARRAY, array, z, ..Default::default() },
            );
            card.check(unsafe { (card.cu.copy3)(&Copy3D { from, to, width_bytes: row, height: n[1], depth: 1 }) })?;
        }
        Ok(())
    }
    fn copy(&self, r: MTLRegion, host: *mut c_void, row: usize, slab: usize, out: bool) -> Result<(), String> {
        let c = card()?;
        let size = self.shape.format.parts().2;
        let (host, here) = (
            Side { kind: HOST, host, pitch: row, height: slab.checked_div(row).unwrap_or(0), ..Default::default() },
            Side {
                kind: ARRAY,
                array: self.array,
                x_bytes: r.origin.x * size,
                y: r.origin.y,
                z: r.origin.z,
                ..Default::default()
            },
        );
        let (from, to) = if out { (here, host) } else { (host, here) };
        c.check(unsafe {
            (c.cu.copy3)(&Copy3D {
                from,
                to,
                width_bytes: r.size.width * size,
                height: r.size.height,
                depth: r.size.depth,
            })
        })
    }
}
impl Drop for Picture {
    fn drop(&mut self) {
        let Ok(c) = card() else { return };
        // SAFETY: nothing on the card uses it any more: commands hold on to what they need.
        unsafe {
            for t in self.arg.smp.into_iter().chain([self.arg.fetch]).chain(self.levels.iter().map(|l| l.0)) {
                if t != 0 {
                    (c.cu.drop_texture)(t);
                }
            }
            for s in [self.arg.surf].into_iter().chain(self.levels.iter().map(|l| l.1)) {
                if s != 0 {
                    (c.cu.drop_surface)(s);
                }
            }
            if !self.mips.is_null() {
                (c.cu.drop_mips)(self.mips);
            } else if !self.array.is_null() {
                (c.cu.drop_array)(self.array);
            }
        }
    }
}
impl ProtocolObject<dyn MTLTexture> {
    pub fn width(&self) -> usize {
        self.it.shape.n[0]
    }
    pub fn height(&self) -> usize {
        self.it.shape.n[1]
    }
    pub fn depth(&self) -> usize {
        self.it.shape.n[2]
    }
    pub fn mipmapLevelCount(&self) -> usize {
        self.it.shape.mips
    }
    pub unsafe fn replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
        &self,
        r: MTLRegion,
        level: usize,
        _: usize,
        from: NonNull<c_void>,
        row: usize,
        slab: usize,
    ) {
        assert_eq!(level, 0, "only the full size can be set");
        if let Err(e) = self.it.copy(r, from.as_ptr(), row, slab, false) {
            complain("texture upload", e);
        }
    }
    pub unsafe fn replaceRegion_mipmapLevel_withBytes_bytesPerRow(
        &self,
        r: MTLRegion,
        level: usize,
        from: NonNull<c_void>,
        row: usize,
    ) {
        unsafe {
            self.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                r,
                level,
                0,
                from,
                row,
                row * r.size.height,
            )
        }
    }
    pub unsafe fn getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
        &self,
        to: NonNull<c_void>,
        row: usize,
        slab: usize,
        r: MTLRegion,
        level: usize,
        _: usize,
    ) {
        assert_eq!(level, 0, "only the full size can be read");
        if let Err(e) = self.it.copy(r, to.as_ptr(), row, slab, true) {
            complain("texture download", e);
        }
    }
}

// ---- Device, programs.
pub struct Device {
    card: &'static Card,
}
/// The first NVIDIA card, or nothing, with the reason on the error stream.
pub fn MTLCreateSystemDefaultDevice() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    match card() {
        Ok(card) => Some(wrap(Device { card })),
        Err(e) => {
            complain("no card", e);
            None
        }
    }
}
pub struct Module {
    handle: Handle,
}
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    fn load(card: &Card, code: &[u8]) -> Result<Self, String> {
        let mut handle = null_mut();
        card.check(unsafe { (card.cu.load)(&mut handle, code.as_ptr().cast(), 0, null_mut(), null_mut()) })?;
        Ok(Self { handle })
    }
    fn function(&self, card: &Card, name: &str) -> Result<Handle, String> {
        let (mut f, n) = (null_mut(), CString::new(name).map_err(|e| e.to_string())?);
        card.check(unsafe { (card.cu.function)(&mut f, self.handle, n.as_ptr()) })
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(f)
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(c) = card() {
            unsafe { (c.cu.unload)(self.handle) };
        }
    }
}
pub struct Library {
    /// By kernel.
    modules: HashMap<String, Arc<Module>>,
    kernels: Vec<Kernel>,
    rays: Option<Arc<forms::Source>>,
}
pub struct Function {
    module: Option<Arc<Module>>,
    kernel: Kernel,
    rays: Option<Arc<forms::Source>>,
}
enum Run {
    Cuda(Handle, #[allow(dead_code)] Arc<Module>),
    Rays(Arc<forms::Both>),
}
pub struct Pipeline {
    kernel: Kernel,
    run: Run,
    most: usize,
    stack: usize,
}
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}
impl ProtocolObject<dyn MTLComputePipelineState> {
    pub fn threadExecutionWidth(&self) -> usize {
        32
    }
    pub fn maxTotalThreadsPerThreadgroup(&self) -> usize {
        self.it.most
    }
    /// Bytes that each thread keeps on its stack, which lies in the card's main memory. Only here, not in Metal.
    pub fn stack(&self) -> usize {
        self.it.stack
    }
    /// How many groups of so many threads can meet in a `grid_barrier`. Only here, not in Metal.
    pub fn groups_that_meet(&self, threads: usize) -> usize {
        let (Ok(c), Run::Cuda(f, _)) = (card(), &self.it.run) else { return 0 };
        let mut n = 0;
        if let Err(e) = c.check(unsafe { (c.cu.at_once)(&mut n, *f, threads as i32, 0) }) {
            complain("groups at once", e);
            return 0;
        }
        n as usize * c.units
    }
}
impl ProtocolObject<dyn MTLLibrary> {
    pub fn newFunctionWithName(&self, name: &NSString) -> Option<Retained<ProtocolObject<dyn MTLFunction>>> {
        let k = self.it.kernels.iter().find(|k| k.name == name.0)?;
        Some(wrap(Function {
            module: self.it.modules.get(&k.name).cloned(),
            kernel: k.clone(),
            rays: self.it.rays.clone(),
        }))
    }
}
impl ProtocolObject<dyn MTLDevice> {
    pub fn name(&self) -> Retained<NSString> {
        NSString::from_str(&self.it.card.name)
    }
    pub fn supportsRaytracing(&self) -> bool {
        rays::ready().map_err(|e| complain("ray tracing", e)).is_ok()
    }
    pub fn maxThreadgroupMemoryLength(&self) -> usize {
        48 << 10
    }
    pub fn maxBufferLength(&self) -> usize {
        self.it.card.total
    }
    /// How many processors the card has, each with threads of its own. Only here, not in Metal.
    pub fn processors(&self) -> usize {
        self.it.card.units
    }
    pub fn supports32BitFloatFiltering(&self) -> bool {
        true
    }
    pub fn newCommandQueue(&self) -> Option<Retained<ProtocolObject<dyn MTLCommandQueue>>> {
        let c = card().ok()?;
        let mut stream = null_mut();
        c.check(unsafe { (c.cu.stream)(&mut stream, 0) }).map_err(|e| complain("queue", e)).ok()?;
        Some(wrap(Arc::new(Queue { stream, running: Mutex::default(), pinned: Mutex::default() })))
    }
    pub fn newBufferWithLength_options(&self, len: usize, how: MTLResourceOptions) -> Option<Buffer> {
        if len == 0 {
            return None;
        }
        let c = card().ok()?;
        let shared = how == MTLResourceOptions::StorageModeShared;
        Memory::new(c, len, shared, true).map_err(|e| complain(&format!("buffer of {len} bytes"), e)).ok().map(wrap)
    }
    pub fn newTextureWithDescriptor(&self, d: &MTLTextureDescriptor) -> Option<Texture> {
        let c = card().ok()?;
        Picture::new(c, d.0.get()).map_err(|e| complain(&format!("texture {:?}", d.0.get().n), e)).ok().map(wrap)
    }
    pub fn newLibraryWithSource_options_error(
        &self,
        source: &NSString,
        _: Option<&MTLCompileOptions>,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Retained<NSError>> {
        let c = card().map_err(error)?;
        let traces = source.0.contains("instance_acceleration_structure");
        let (code, rays) = std::thread::scope(|s| {
            let rays = traces.then(|| s.spawn(|| compile::compile(c, &source.0, true)));
            (compile::pieces(c, &source.0), rays.map(|r| r.join().expect("the compiler's thread")))
        });
        let code = code.map_err(error)?;
        let loaded = code
            .binaries
            .iter()
            .map(|b| Module::load(c, b).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let modules: HashMap<String, Arc<Module>> =
            code.kernels.iter().zip(&code.piece).map(|(k, p)| (k.name.clone(), loaded[*p].clone())).collect();
        let mut kernels = code.kernels;
        let rays = match rays {
            Some(r) => {
                let r = r.map_err(error)?;
                kernels.extend(r.kernels);
                Some(Arc::new(forms::Source::new(&source.0, r.binary)))
            }
            None => None,
        };
        if *probe::ON {
            for m in &loaded {
                probe::note(m.handle as usize, &source.0, &code.key);
            }
        }
        Ok(wrap(Library { modules, kernels, rays }))
    }
    pub fn newComputePipelineStateWithFunction_error(
        &self,
        f: &ProtocolObject<dyn MTLFunction>,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, Retained<NSError>> {
        let c = card().map_err(error)?;
        let f = &f.it;
        if f.kernel.traces {
            let run = Run::Rays(forms::Both::new(c, f.rays.as_ref().unwrap(), &f.kernel.name).map_err(error)?);
            return Ok(wrap(Pipeline { kernel: f.kernel.clone(), run, most: 1024, stack: 0 }));
        }
        let module = f.module.clone().ok_or_else(|| error("no code"))?;
        let h = module.function(c, &format!("mk_run_{}", f.kernel.name)).map_err(error)?;
        let mut most = 0;
        c.check(unsafe { (c.cu.function_attribute)(&mut most, 0, h) }).map_err(error)?;
        let mut stack = 0;
        c.check(unsafe { (c.cu.function_attribute)(&mut stack, 3, h) }).map_err(error)?; // CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        Ok(wrap(Pipeline {
            kernel: f.kernel.clone(),
            run: Run::Cuda(h, module),
            most: most as usize,
            stack: stack as usize,
        }))
    }
    pub fn accelerationStructureSizesWithDescriptor(
        &self,
        d: &MTLAccelerationStructureDescriptor,
    ) -> MTLAccelerationStructureSizes {
        rays::sizes(&d.0.lock().unwrap())
            .unwrap_or_else(|e| {
                complain("acceleration structure", e);
                (0, 0)
            })
            .into()
    }
    pub fn newAccelerationStructureWithSize(
        &self,
        n: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> {
        if n == 0 {
            return None;
        }
        let c = card().ok()?;
        Memory::new(c, n, false, false)
            .map_err(|e| complain("acceleration structure", e))
            .ok()
            .map(|m| wrap(rays::Shape::new(m)))
    }
}
impl From<(usize, usize)> for MTLAccelerationStructureSizes {
    fn from(n: (usize, usize)) -> Self {
        Self { accelerationStructureSize: n.0, buildScratchBufferSize: n.1, refitScratchBufferSize: n.1 }
    }
}
impl ProtocolObject<dyn MTLAccelerationStructure> {
    pub(crate) fn again(&self) -> Self {
        Self { it: self.it.clone() }
    }
}

/// Pooled CUDA events: avoids cuEventCreate/cuEventDestroy driver lock overhead on every command buffer.
static EVENT_POOL: Mutex<Vec<usize>> = Mutex::new(Vec::new());
fn acquire_event(c: &Card) -> Result<Handle, String> {
    if let Some(h) = EVENT_POOL.lock().unwrap().pop() {
        return Ok(h as Handle);
    }
    let mut e = null_mut();
    c.check(unsafe { (c.cu.event)(&mut e, 0) })?;
    Ok(e)
}
fn release_event(c: &Card, e: Handle) {
    let mut pool = EVENT_POOL.lock().unwrap();
    if pool.len() < 256 {
        pool.push(e as usize);
    } else {
        unsafe { (c.cu.drop_event)(e) };
    }
}

struct Pinned {
    ptr: *mut u8,
    cap: usize,
}
impl Default for Pinned {
    fn default() -> Self {
        Self { ptr: null_mut(), cap: 0 }
    }
}
unsafe impl Send for Pinned {}
impl Pinned {
    fn ensure(&mut self, c: &Card, need: usize) -> Result<*mut u8, String> {
        if need <= self.cap {
            return Ok(self.ptr);
        }
        let next = need.next_power_of_two().max(TOLD);
        let mut p = null_mut();
        c.check(unsafe { (c.cu.host_alloc)(&mut p, next, 0) })?;
        if !self.ptr.is_null() {
            unsafe { (c.cu.host_free)(self.ptr.cast()) };
        }
        self.ptr = p.cast();
        self.cap = next;
        Ok(self.ptr)
    }
}
impl Drop for Pinned {
    fn drop(&mut self) {
        if !self.ptr.is_null()
            && let Ok(c) = card()
        {
            unsafe { (c.cu.host_free)(self.ptr.cast()) };
        }
    }
}

// ---- Work.
pub struct Queue {
    stream: Handle,
    /// Commands the card may still be busy with; they hold on to their memory.
    running: Mutex<VecDeque<Arc<Command>>>,
    /// Pinned host staging buffer for indirect dispatch reads.
    pinned: Mutex<Pinned>,
}
unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}
impl Drop for Queue {
    fn drop(&mut self) {
        if let Ok(c) = card() {
            unsafe {
                (c.cu.wait_stream)(self.stream);
                (c.cu.drop_stream)(self.stream)
            };
        }
    }
}
#[derive(Clone)]
enum Slot {
    Bytes(usize),
    Buffer(Buffer, usize),
    Scene(rays::Shape),
}
enum Work {
    Launch {
        pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        /// The argument block; places of constants are filled in once they are known.
        args: Vec<u8>,
        constants: Vec<(usize, usize)>,
        scenes: Vec<(usize, rays::Shape)>,
        /// Where the buffers begin that the kernel may write.
        writes: Vec<Ptr>,
        grid: Grid,
        group: [usize; 3],
        shared: usize,
        #[allow(dead_code)]
        hold: Vec<Slot>,
        /// Which buffer is at which index; only for `probe`.
        hold_at: Vec<(usize, Slot)>,
        #[allow(dead_code)]
        textures: Vec<Texture>,
    },
    Shrink(Texture),
    /// From, to, bytes.
    Copy((Buffer, usize), (Buffer, usize), usize),
    Build(rays::Shape, Build, Buffer, usize),
}
#[derive(Clone)]
enum Grid {
    Threads([usize; 3]),
    Groups([usize; 3]),
    Told(Buffer, usize),
}
#[derive(Default)]
struct State {
    work: Vec<Work>,
    /// Small constants, sent along as one piece.
    bytes: Vec<u8>,
    sent: Option<Memory>,
    events: Option<(Handle, Handle)>,
    error: Option<String>,
    more: Vec<Memory>,
}
pub struct Command {
    queue: Arc<Queue>,
    state: Mutex<State>,
}
unsafe impl Send for Command {}
unsafe impl Sync for Command {}
impl Drop for Command {
    fn drop(&mut self) {
        if let (Ok(c), Some((a, b))) = (card(), self.state.get_mut().unwrap().events) {
            release_event(c, a);
            release_event(c, b);
        }
    }
}
impl ProtocolObject<dyn MTLCommandQueue> {
    pub fn device(&self) -> Retained<ProtocolObject<dyn MTLDevice>> {
        wrap(Device { card: card().expect("the card this queue is on") })
    }
    pub fn commandBuffer(&self) -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        Some(wrap(Arc::new(Command { queue: self.it.clone(), state: Mutex::default() })))
    }
}
impl ProtocolObject<dyn MTLCommandBuffer> {
    pub fn computeCommandEncoder(&self) -> Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
        Some(wrap(Encoder { command: self.it.clone(), set: RefCell::default() }))
    }
    pub fn blitCommandEncoder(&self) -> Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>> {
        Some(wrap(self.it.clone()))
    }
    pub fn accelerationStructureCommandEncoder(
        &self,
    ) -> Option<Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>> {
        Some(wrap(self.it.clone()))
    }
    pub fn commit(&self) {
        // One at a time per queue, in the order they come.
        let mut running = self.it.queue.running.lock().unwrap();
        if let Ok(c) = card() {
            while running.front().is_some_and(|r| r.done(c)) {
                running.pop_front();
            }
        }
        let r = self.it.run();
        let mut s = self.it.state.lock().unwrap();
        if let Err(e) = r {
            s.error.get_or_insert(e);
        }
        drop(s);
        running.push_back(self.it.clone());
    }
    pub fn waitUntilCompleted(&self) {
        let mut s = self.it.state.lock().unwrap();
        if let (Ok(c), Some((_, end))) = (card(), s.events) {
            if let Err(e) = c.check(unsafe { (c.cu.wait)(end) }) {
                s.error.get_or_insert(e);
            }
            s.work.clear();
            s.sent = None;
            s.more.clear();
        }
    }
    pub fn error(&self) -> Option<Retained<NSError>> {
        self.it.state.lock().unwrap().error.as_ref().map(error)
    }
    /// Seconds, counted from when the card began with this command.
    pub fn GPUStartTime(&self) -> f64 {
        0.0
    }
    pub fn GPUEndTime(&self) -> f64 {
        let (Ok(c), Some((a, b))) = (card(), self.it.state.lock().unwrap().events) else { return 0.0 };
        let mut ms = 0f32;
        unsafe { (c.cu.elapsed)(&mut ms, a, b) };
        ms as f64 * 1e-3
    }
}
/// Buffers of work sizes up to this many bytes are read whole and remembered.
const TOLD: usize = 4096;
static EACH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STOKED_EACH").is_some());
static WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// How often this program has waited for the card to learn the size of a launch.
pub fn waits() -> usize {
    WAITS.load(std::sync::atomic::Ordering::Relaxed)
}
fn div(n: [usize; 3], by: [usize; 3]) -> [usize; 3] {
    std::array::from_fn(|i| n[i].div_ceil(by[i]))
}
impl Command {
    fn done(&self, c: &Card) -> bool {
        self.state.try_lock().is_ok_and(|s| s.events.is_none_or(|e| unsafe { (c.cu.query)(e.1) } == 0))
    }
    fn run(&self) -> Result<(), String> {
        let c = card()?;
        let cu = &c.cu;
        let stream = self.queue.stream;
        let mut s = self.state.lock().unwrap();
        let s = &mut *s;
        // SAFETY: everything the card is told to use is held by `s` until the last event has passed.
        unsafe {
            let (a, b) = (acquire_event(c)?, acquire_event(c)?);
            s.events = Some((a, b));
            c.check((cu.record)(a, stream))?;
            // The end is recorded whatever happens, or waiting for it would never return.
            let result = (|| {
                let mut base = 0;
                if !s.bytes.is_empty() {
                    let m = Memory::new(c, s.bytes.len(), false, false)?;
                    base = m.at;
                    c.check((cu.up)(m.at, s.bytes.as_ptr().cast(), s.bytes.len(), stream))?;
                    s.sent = Some(m);
                }
                // CUDA cannot take the size of a launch from the card itself: wait and read it. What was read stays
                // true until something may write there.
                let mut told: HashMap<Ptr, Vec<u8>> = HashMap::new();
                let mut pinned = self.queue.pinned.lock().unwrap();
                let mut read = |at: Ptr, len: usize| -> Result<Vec<u8>, String> {
                    WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let p = pinned.ensure(c, len)?;
                    c.check((cu.down_later)(p.cast(), at, len, stream))?;
                    c.check((cu.wait_stream)(stream))?;
                    Ok(std::slice::from_raw_parts(p, len).to_vec())
                };
                for w in &mut s.work {
                    match w {
                        Work::Launch {
                            pipeline,
                            args,
                            constants,
                            scenes,
                            writes,
                            grid,
                            group,
                            shared,
                            hold_at,
                            textures,
                            ..
                        } => {
                            for (at, offset) in constants {
                                args[*at..*at + 8].copy_from_slice(&(base + *offset as u64).to_le_bytes());
                            }
                            // A scene has its number only once it is built.
                            for (at, scene) in scenes {
                                args[*at..*at + 8].copy_from_slice(&scene.handle().to_le_bytes());
                            }
                            let (threads, groups) = match grid {
                                Grid::Threads(n) => (*n, div(*n, *group)),
                                Grid::Groups(n) => (std::array::from_fn(|i| n[i] * group[i]), *n),
                                // CUDA cannot take the size from the card itself: wait for it.
                                Grid::Told(b, at) => {
                                    let (b, at) = (&b.it, *at);
                                    b.on_card();
                                    if at + 12 > b.len {
                                        return Err(format!(
                                            "{}: its size lies past the end of the buffer",
                                            pipeline.it.kernel.name
                                        ));
                                    }
                                    let n = if b.len > TOLD {
                                        read(b.at + at as u64, 12)?
                                    } else {
                                        if let std::collections::hash_map::Entry::Vacant(e) = told.entry(b.at) {
                                            e.insert(read(b.at, b.len)?);
                                        }
                                        told[&b.at][at..at + 12].to_vec()
                                    };
                                    let n: [usize; 3] = std::array::from_fn(|i| {
                                        u32::from_le_bytes(n[i * 4..i * 4 + 4].try_into().unwrap()) as usize
                                    });
                                    (std::array::from_fn(|i| n[i] * group[i]), n)
                                }
                            };
                            if groups.contains(&0) {
                                continue;
                            }
                            for w in writes {
                                told.remove(w);
                            }
                            for i in 0..3 {
                                args[i * 4..i * 4 + 4].copy_from_slice(&(threads[i] as u32).to_le_bytes());
                            }
                            match &pipeline.it.run {
                                Run::Cuda(f, m) => {
                                    let mut one = args.as_mut_ptr().cast::<c_void>();
                                    let (g, n) = (groups.map(|x| x as u32), group.map(|x| x as u32));
                                    let mut run = || {
                                        c.check(if pipeline.it.kernel.meets {
                                            (cu.launch_together)(
                                                *f,
                                                g[0],
                                                g[1],
                                                g[2],
                                                n[0],
                                                n[1],
                                                n[2],
                                                *shared as u32,
                                                stream,
                                                &mut one,
                                            )
                                        } else {
                                            (cu.launch)(
                                                *f,
                                                g[0],
                                                g[1],
                                                g[2],
                                                n[0],
                                                n[1],
                                                n[2],
                                                *shared as u32,
                                                stream,
                                                &mut one,
                                                null_mut(),
                                            )
                                        })
                                        .map_err(|e| format!("{}: {e}", pipeline.it.kernel.name))
                                    };
                                    if *probe::ON {
                                        probe::launch(
                                            c,
                                            stream,
                                            &probe::Launch {
                                                kernel: &pipeline.it.kernel,
                                                module: m.handle as usize,
                                                hold: hold_at,
                                                textures,
                                                base,
                                                args: &args[..],
                                                groups: g,
                                                group: n,
                                                shared: *shared as u32,
                                            },
                                            &mut run,
                                        )?;
                                    } else {
                                        run()?;
                                    }
                                    // STOKED_EACH=1: wait for every kernel, so that a fault names the one that made it.
                                    // Slow.
                                    if *EACH {
                                        c.check((cu.wait_stream)(stream))
                                            .map_err(|e| format!("{} on {threads:?}: {e}", pipeline.it.kernel.name))?;
                                    }
                                }
                                Run::Rays(p) => s.more.push(p.launch(c, stream, args, threads)?),
                            }
                        }
                        Work::Copy((from, a), (to, b), n) => {
                            told.remove(&to.it.at);
                            c.check((cu.within)(
                                to.it.on_card() + *b as u64,
                                from.it.on_card() + *a as u64,
                                *n,
                                stream,
                            ))?
                        }
                        Work::Shrink(t) => {
                            told.clear();
                            shrink(c, stream, &t.it)?
                        }
                        Work::Build(shape, what, scratch, at) => {
                            told.clear();
                            s.more.extend(rays::build(c, stream, shape, what, scratch.it.on_card() + *at as u64)?)
                        }
                    }
                }
                Ok(())
            })();
            // What went wrong first is what counts: after a fault every call fails.
            let end = c.check((cu.record)(b, stream));
            result.and(end)
        }
    }
}
/// Fill the smaller copies of a texture, each from the one before.
fn shrink(c: &Card, stream: Handle, t: &Picture) -> Result<(), String> {
    static CODE: OnceLock<Result<(Module, usize), String>> = OnceLock::new();
    let (_, f) = CODE.get_or_init(|| {
        let code = compile::compile(c, "kernel void shrink(texture3d<float> from [[texture(0)]], texture3d<float, access::write> to [[texture(1)]], uint3 id [[thread_position_in_grid]]) {\n constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n to.write(from.sample(s, (float3(id) + 0.5) / float3(to.get_width(), to.get_height(), to.get_depth())), id); }", false)?;
        let m = Module::load(c, &code.binary)?; let f = m.function(c, "mk_run_shrink")? as usize; Ok((m, f))
    }).as_ref().map_err(Clone::clone)?;
    #[repr(C)]
    struct Args {
        grid: [u32; 4],
        from: TexArg,
        to: TexArg,
    }
    for k in 1..t.levels.len() {
        let n = [t.arg.w, t.arg.h, t.arg.d].map(|x| (x >> k).max(1));
        let mut a = Args {
            grid: [n[0], n[1], n[2], 0],
            from: TexArg { smp: [t.levels[k - 1].0; 3], ..t.arg },
            to: TexArg { surf: t.levels[k].1, w: n[0], h: n[1], d: n[2], ..t.arg },
        };
        let mut one = (&raw mut a).cast::<c_void>();
        let g = n.map(|x| x.div_ceil(8));
        c.check(unsafe { (c.cu.launch)(*f as Handle, g[0], g[1], g[2], 8, 8, 8, 0, stream, &mut one, null_mut()) })?;
    }
    Ok(())
}
struct Set {
    pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    slots: [Option<Slot>; 64],
    textures: Vec<Option<Texture>>,
    shared: [usize; 8],
}
impl Default for Set {
    fn default() -> Self {
        Self { pipeline: None, slots: [const { None }; 64], textures: Vec::new(), shared: [0; 8] }
    }
}
pub struct Encoder {
    command: Arc<Command>,
    set: RefCell<Set>,
}
unsafe impl Send for Encoder {}
unsafe impl Sync for Encoder {}
impl Encoder {
    fn put(&self, grid: Grid, group: MTLSize) {
        let set = self.set.borrow();
        let mut state = self.command.state.lock().unwrap();
        let Some(p) = &set.pipeline else {
            state.error.get_or_insert("no pipeline set".into());
            return;
        };
        let (mut args, mut constants, mut scenes, mut hold, mut textures, mut shared) = (
            Vec::with_capacity(16 + p.it.kernel.args.len() * 8),
            vec![],
            vec![],
            Vec::with_capacity(p.it.kernel.args.len()),
            vec![],
            0usize,
        );
        args.resize(16, 0);
        for a in &p.it.kernel.args {
            let word = match a {
                Arg::Buffer(i) | Arg::Scene(i) => match set.slots.get(*i).and_then(Option::as_ref) {
                    Some(Slot::Bytes(at)) => {
                        constants.push((args.len(), *at));
                        0
                    }
                    Some(x @ Slot::Buffer(b, at)) => {
                        hold.push(x.clone());
                        b.it.on_card() + *at as u64
                    }
                    Some(Slot::Scene(s)) => {
                        scenes.push((args.len(), s.clone()));
                        0
                    }
                    // Metal lets a kernel go without what it does not read.
                    None => 0,
                },
                Arg::Shared(i) => {
                    let at = shared;
                    shared += set.shared[*i].next_multiple_of(16);
                    at as u64
                }
                Arg::Texture(i) => {
                    let t = set
                        .textures
                        .get(*i)
                        .and_then(Option::as_ref)
                        .map(|t| {
                            textures.push(t.clone());
                            t.it.arg
                        })
                        .unwrap_or_default();
                    // SAFETY: plain numbers without gaps.
                    args.extend_from_slice(unsafe {
                        std::slice::from_raw_parts((&raw const t).cast::<u8>(), size_of::<TexArg>())
                    });
                    continue;
                }
                Arg::Textures(i) => {
                    let at = state.bytes.len().next_multiple_of(16);
                    state.bytes.resize(at, 0);
                    for t in (*i..set.textures.len()).map_while(|k| set.textures[k].as_ref()) {
                        textures.push(t.clone());
                        let a = t.it.arg;
                        state.bytes.extend_from_slice(unsafe {
                            std::slice::from_raw_parts((&raw const a).cast::<u8>(), size_of::<TexArg>())
                        });
                    }
                    constants.push((args.len(), at));
                    0
                }
            };
            args.extend_from_slice(&word.to_le_bytes());
        }
        let writes =
            p.it.kernel
                .writes
                .iter()
                .filter_map(|i| match set.slots.get(*i).and_then(Option::as_ref) {
                    Some(Slot::Buffer(b, _)) => Some(b.it.at),
                    _ => None,
                })
                .collect();
        state.work.push(Work::Launch {
            pipeline: p.clone(),
            args,
            constants,
            scenes,
            writes,
            grid,
            group: [group.width, group.height, group.depth],
            shared,
            hold,
            textures,
            hold_at: if *probe::ON {
                set.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| (i, s.clone()))).collect()
            } else {
                vec![]
            },
        });
    }
}
impl ProtocolObject<dyn MTLComputeCommandEncoder> {
    pub fn setComputePipelineState(&self, p: &Retained<ProtocolObject<dyn MTLComputePipelineState>>) {
        self.it.set.borrow_mut().pipeline = Some(p.clone());
    }
    pub unsafe fn setBuffer_offset_atIndex(&self, b: Option<&Buffer>, at: usize, i: usize) {
        let s = &mut self.it.set.borrow_mut().slots;
        s[i] = b.map(|b| Slot::Buffer(b.clone(), at));
    }
    pub unsafe fn setBytes_length_atIndex(&self, p: NonNull<c_void>, len: usize, i: usize) {
        let mut state = self.it.command.state.lock().unwrap();
        let at = state.bytes.len().next_multiple_of(16);
        state.bytes.resize(at, 0);
        state.bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), len) });
        self.it.set.borrow_mut().slots[i] = Some(Slot::Bytes(at));
    }
    pub unsafe fn setTexture_atIndex(&self, t: Option<&Texture>, i: usize) {
        let mut set = self.it.set.borrow_mut();
        if i >= set.textures.len() {
            set.textures.resize(i + 1, None);
        }
        set.textures[i] = t.cloned();
    }
    pub unsafe fn setAccelerationStructure_atBufferIndex(
        &self,
        a: Option<&Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
        i: usize,
    ) {
        if let Some(a) = a {
            self.it.set.borrow_mut().slots[i] = Some(Slot::Scene(a.it.clone()));
        }
    }
    pub unsafe fn setThreadgroupMemoryLength_atIndex(&self, len: usize, i: usize) {
        self.it.set.borrow_mut().shared[i] = len;
    }
    pub fn useResource_usage(&self, _: &ProtocolObject<dyn MTLResource>, _: MTLResourceUsage) {}
    pub fn dispatchThreads_threadsPerThreadgroup(&self, n: MTLSize, group: MTLSize) {
        self.it.put(Grid::Threads([n.width, n.height, n.depth]), group);
    }
    pub fn dispatchThreadgroups_threadsPerThreadgroup(&self, n: MTLSize, group: MTLSize) {
        self.it.put(Grid::Groups([n.width, n.height, n.depth]), group);
    }
    pub unsafe fn dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
        &self,
        b: &Buffer,
        at: usize,
        group: MTLSize,
    ) {
        self.it.put(Grid::Told(b.clone(), at), group);
    }
    pub fn endEncoding(&self) {}
}
impl ProtocolObject<dyn MTLBlitCommandEncoder> {
    pub unsafe fn copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
        &self,
        from: &Buffer,
        a: usize,
        to: &Buffer,
        b: usize,
        n: usize,
    ) {
        assert!(a + n <= from.it.len && b + n <= to.it.len, "a copy past the end of a buffer");
        if n > 0 {
            self.it.state.lock().unwrap().work.push(Work::Copy((from.clone(), a), (to.clone(), b), n));
        }
    }
    pub fn generateMipmapsForTexture(&self, t: &Texture) {
        self.it.state.lock().unwrap().work.push(Work::Shrink(t.clone()));
    }
    pub fn endEncoding(&self) {}
}
impl ProtocolObject<dyn MTLAccelerationStructureCommandEncoder> {
    pub fn buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
        &self,
        a: &Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
        d: &MTLAccelerationStructureDescriptor,
        scratch: &Buffer,
        at: usize,
    ) {
        let what = d.0.lock().unwrap().clone();
        self.it.state.lock().unwrap().work.push(Work::Build(a.it.clone(), what, scratch.clone(), at));
    }
    pub fn useResource_usage(&self, _: &ProtocolObject<dyn MTLResource>, _: MTLResourceUsage) {}
    pub fn endEncoding(&self) {}
}

#[cfg(test)]
mod filter_tests;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;
