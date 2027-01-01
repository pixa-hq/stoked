//! For `stoked doctor`: what is here of card, driver, compiler and OptiX, and do they work together?
use crate::{compile, cuda, foundation::NSString, metal::*, rays};
use std::ptr::NonNull;

pub struct Card {
    pub name: String,
    pub gigabytes: u64,
    /// NVIDIA's number for its design: 7.5 Turing, 8 Ampere and Ada, 9 and more after them.
    pub arch: (i32, i32),
}
pub fn card() -> Result<Card, String> {
    cuda::card().map(|c| Card { name: c.name.clone(), gigabytes: (c.total as f64 / 1e9).round() as u64, arch: c.arch })
}
/// Version of the run-time compiler that would be used.
pub fn compiler() -> Result<(i32, i32), String> {
    let mut v = (0, 0);
    unsafe { (cuda::compiler()?.version)(&mut v.0, &mut v.1) };
    Ok(v)
}
pub fn rays() -> Result<(), String> {
    rays::ready()
}
pub fn headers() -> Result<String, String> {
    compile::optix_headers()
}
/// Compile a program, run it, and look at what it wrote.
pub fn trial() -> Result<(), String> {
    const PROGRAM: &str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void twice(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 2 * i + 1; }\n";
    const N: usize = 1000;
    let device = MTLCreateSystemDefaultDevice().ok_or("no card")?;
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(PROGRAM), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let twice = lib.newFunctionWithName(&NSString::from_str("twice")).ok_or("the program has no kernel")?;
    let pipeline =
        device.newComputePipelineStateWithFunction_error(&twice).map_err(|e| e.localizedDescription().to_string())?;
    let x = device
        .newBufferWithLength_options(N * 4, MTLResourceOptions::StorageModeShared)
        .ok_or("no memory on the card")?;
    let commands = device.newCommandQueue().and_then(|q| q.commandBuffer()).ok_or("no queue")?;
    let e = commands.computeCommandEncoder().ok_or("no encoder")?;
    e.setComputePipelineState(&pipeline);
    unsafe { e.setBuffer_offset_atIndex(Some(&x), 0, 0) };
    e.dispatchThreads_threadsPerThreadgroup(
        MTLSize { width: N, height: 1, depth: 1 },
        MTLSize { width: 64, height: 1, depth: 1 },
    );
    e.endEncoding();
    commands.commit();
    commands.waitUntilCompleted();
    let p: NonNull<std::ffi::c_void> = x.contents();
    // SAFETY: the buffer holds N numbers and the card is done with it.
    let got = unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u32>(), N) };
    match got.iter().enumerate().find(|(i, v)| **v != 2 * *i as u32 + 1) {
        None => Ok(()),
        Some((i, v)) => Err(format!("it wrote {v} where {} is right", 2 * i + 1)),
    }
}
