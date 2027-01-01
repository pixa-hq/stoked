//! How exactly the card blends between the cells of a texture.
use crate::{foundation::NSString, metal::*};
use std::ptr::NonNull;
const PROGRAM: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void look(texture3d<float> in [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float t = i / 4096.0; float3 n = float3(in.get_width(), in.get_height(), in.get_depth());
    out[i] = float4(in.sample(s, (float3(3.5 + t, 1.5, 1.5)) / n).x, in.sample(s, (float3(1.5, 3.5 + t, 1.5)) / n).y, in.sample(s, (float3(1.5, 1.5, 3.5 + t)) / n).z, t);
}
"#;
#[test]
fn blending_has_no_drift() {
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let size = |width, height, depth| MTLSize { width, height, depth };
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(PROGRAM), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let p = device
        .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("look")).unwrap())
        .unwrap();
    for (n, format) in
        [(8usize, MTLPixelFormat::RGBA32Float), (64, MTLPixelFormat::RGBA32Float), (100, MTLPixelFormat::RGBA32Float)]
    {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type3D);
        d.setPixelFormat(format);
        unsafe {
            d.setWidth(n);
            d.setHeight(n);
            d.setDepth(n);
        }
        let t = device.newTextureWithDescriptor(&d).unwrap();
        let ramp: Vec<[f32; 4]> =
            (0..n * n * n).map(|i| [(i % n) as f32, (i / n % n) as f32, (i / n / n) as f32, 0.0]).collect();
        unsafe {
            t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: size(n, n, n) },
                0,
                0,
                NonNull::from(ramp.as_slice()).cast(),
                n * 16,
                n * n * 16,
            );
        }
        let out = device.newBufferWithLength_options(4096 * 16, MTLResourceOptions::StorageModeShared).unwrap();
        let c = queue.commandBuffer().unwrap();
        let e = c.computeCommandEncoder().unwrap();
        unsafe {
            e.setComputePipelineState(&p);
            e.setTexture_atIndex(Some(&t), 0);
            e.setBuffer_offset_atIndex(Some(&out), 0, 0);
            e.dispatchThreads_threadsPerThreadgroup(size(4096, 1, 1), size(64, 1, 1));
        }
        e.endEncoding();
        c.commit();
        c.waitUntilCompleted();
        let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 4096) };
        for a in 0..3 {
            let off: Vec<f32> = got.iter().map(|g| (g[a] - 3.0 - g[3]) * 256.0).collect();
            let (mean, least, most) = (
                off.iter().sum::<f32>() / 4096.0,
                off.iter().copied().fold(9.0, f32::min),
                off.iter().copied().fold(-9.0, f32::max),
            );
            println!("{n} axis {a}: off by {mean:.3} on average, {least:.3} to {most:.3}, in 256ths of a cell");
            assert!(
                mean.abs() < 0.06 && least > -0.6 && most < 0.6,
                "drifts by {mean} 256ths of a cell with each look"
            );
        }
    }
}
