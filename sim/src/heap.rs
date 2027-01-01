//! How many grains lie around each place in a heap, on the GPU; rigs/src/heap.rs makes its skin and chips from that.
use crate::{
    mesher::{Buffer, read},
    program::Pipeline,
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use stoked_core::Diagnostic;

fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}
/// Matches `Bins` in heap.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bins {
    n: [u32; 4],
    lo: [f32; 4],
    reach: f32,
    pad: [u32; 3],
}
/// A few kernels from one source, with a queue of their own; for work that needs nothing kept from one call to the
/// next.
pub(crate) struct Kit {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: Vec<Pipeline>,
}
// SAFETY: finished pipelines never change, and Metal lets any thread use them, a device and a queue.
unsafe impl Send for Kit {}
unsafe impl Sync for Kit {}
/// A kernel by its number, how many threads, and its buffers from place 1 on.
pub(crate) type Run<'a> = (usize, usize, &'a [&'a Buffer]);
impl Kit {
    pub fn new(source: &str, names: &[&str]) -> Result<Self, Diagnostic> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let kernels = names
            .iter()
            .map(|name| {
                let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
                device.newComputePipelineStateWithFunction_error(&f).map_err(|e| fail(name, e.localizedDescription()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { kernels, device, queue })
    }
    pub fn buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }
    /// One that the processor never looks into.
    pub fn private(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("buffer", "out of memory"))
    }
    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buffer, Diagnostic> {
        let b = self.buffer(size_of_val(v))?;
        // SAFETY: plain numbers, into memory made for them just now.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), b.contents().as_ptr().cast(), size_of_val(v));
        }
        Ok(b)
    }
    /// One after the other, and waits for them. `info` goes to place 0 of each.
    pub fn run<T>(&self, info: &T, runs: &[Run]) -> Result<(), Diagnostic> {
        autoreleasepool(|_| {
            let c = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = c.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            for (k, threads, buffers) in runs.iter().filter(|r| r.1 > 0) {
                enc.setComputePipelineState(&self.kernels[*k]);
                // SAFETY: the callers list buffers in the order of the kernel's places, and all outlive the wait below.
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::from(info).cast(), size_of::<T>(), 0);
                    for (i, b) in buffers.iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: *threads, height: 1, depth: 1 },
                    MTLSize { width: self.kernels[*k].maxTotalThreadsPerThreadgroup().min(64), height: 1, depth: 1 },
                );
            }
            enc.endEncoding();
            c.commit();
            c.waitUntilCompleted();
            match c.error() {
                Some(e) => Err(fail("kernel", e.localizedDescription())),
                None => Ok(()),
            }
        })
    }
}
/// The share of packed space filled around each of the `n` nodes, from `lo` on, `gap` apart, and around each grain.
/// Grains `p` count as `big` says, and are sorted by the cubes between the nodes; `start` has where each begins.
pub fn full(
    n: [usize; 3],
    lo: [f32; 3],
    gap: f32,
    reach: f32,
    start: &[u32],
    p: &[[f32; 3]],
    big: &[f32],
) -> Result<[Vec<f32>; 2], Diagnostic> {
    static KIT: std::sync::OnceLock<Result<Kit, Diagnostic>> = std::sync::OnceLock::new();
    let kit = KIT
        .get_or_init(|| Kit::new(include_str!("heap.metal"), &["full_at_nodes", "full_at_grains"]))
        .as_ref()
        .map_err(Clone::clone)?;
    let nodes = n.iter().product::<usize>();
    assert!(
        start.len() == nodes + 1
            && p.len() == big.len()
            && start[nodes] as usize == p.len()
            && nodes < u32::MAX as usize
    );
    let b = Bins { n: [n[0] as u32, n[1] as u32, n[2] as u32, 0], lo: [lo[0], lo[1], lo[2], gap], reach, pad: [0; 3] };
    let (start, place, much, nodes_out, grains_out) =
        (kit.upload(start)?, kit.upload(p)?, kit.upload(big)?, kit.buffer(nodes * 4)?, kit.buffer(p.len() * 4)?);
    kit.run(
        &b,
        &[(0, nodes, &[&start, &place, &much, &nodes_out]), (1, p.len(), &[&start, &place, &much, &grains_out])],
    )?;
    Ok([read(&nodes_out, nodes), read(&grains_out, p.len())])
}
