use crate::{foundation::NSString, metal::*};
use std::ptr::NonNull;

const PROGRAM: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Shape { int3 n; float h; };
#define WHERE uint3 id [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
constant float HALF = 0.5;
constant int3 STEP = int3(1, 2, 3);
kernel void fill(constant Shape &s [[buffer(0)]], device float4 *x [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
    float3 p = (float3(id) + HALF) * s.h; float4 v = 0; v.xz = p.xy; v.y = p.z; v.w = dot(p.zyx, float3(STEP));
    x[(id.z * s.n.y + id.y) * s.n.x + id.x] = v;
}
kernel void sum(device const uint *x [[buffer(0)]], device uint *out [[buffer(1)]], uint3 id [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]], threadgroup uint *part [[threadgroup(0)]]) {
    part[sg] = simd_sum(x[id.x]);
    uint before = simd_prefix_exclusive_sum(1u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) out[tg.x] = part[0] + part[1];
    if (id.x == 69) out[8] = before;
}
kernel void draw(texture3d<float, access::write> out [[texture(0)]], uint3 id [[thread_position_in_grid]]) { out.write(float4(id.x, id.y, id.z, 1), id); }
kernel void look(texture3d<float> in [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::normalized, filter::linear, address::clamp_to_edge); constexpr sampler tiled(coord::normalized, filter::linear, address::repeat);
    constexpr sampler zero(coord::normalized, filter::linear, address::clamp_to_zero); constexpr sampler mips(coord::normalized, filter::linear, mip_filter::nearest, address::clamp_to_edge);
    if (i == 0) out[i] = in.sample(smooth, float3(0.5)); if (i == 1) out[i] = in.sample(tiled, float3(1.0 + 0.5 / 8, 0.5, 0.5)); if (i == 2) out[i] = in.sample(zero, float3(-1)); if (i == 3) out[i] = in.read(uint3(3, 2, 1)); if (i == 4) out[i] = in.sample(mips, float3(0.125), level(1));
}
"#;
fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize { width, height, depth }
}

#[test]
fn kernels_run_and_agree_with_the_processor() {
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(PROGRAM), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let make = |n: &str| {
        device
            .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str(n)).unwrap())
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()))
    };
    let buffer = |n: usize| device.newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared).unwrap();
    #[repr(C)]
    struct Shape {
        n: [i32; 4],
        h: f32,
        pad: [f32; 3],
    }
    let (n, s) = ([5usize, 6, 7], Shape { n: [5, 6, 7, 0], h: 0.25, pad: [0.0; 3] });
    let (x, y, sums, seen) = (buffer(5 * 6 * 7 * 16), buffer(70 * 4), buffer(9 * 4), buffer(5 * 16));
    let numbers = unsafe { std::slice::from_raw_parts_mut(y.contents().as_ptr().cast::<u32>(), 70) };
    for (i, v) in numbers.iter_mut().enumerate() {
        *v = i as u32 * 3 + 1;
    }
    let d = MTLTextureDescriptor::new();
    d.setTextureType(MTLTextureType::Type3D);
    d.setPixelFormat(MTLPixelFormat::RGBA16Float);
    unsafe {
        d.setWidth(8);
        d.setHeight(4);
        d.setDepth(4);
        d.setMipmapLevelCount(3);
    }
    let t = device.newTextureWithDescriptor(&d).unwrap();
    let c = queue.commandBuffer().unwrap();
    let e = c.computeCommandEncoder().unwrap();
    unsafe {
        e.setComputePipelineState(&make("fill"));
        e.setBytes_length_atIndex(NonNull::from(&s).cast(), 32, 0);
        e.setBuffer_offset_atIndex(Some(&x), 0, 1);
        e.dispatchThreads_threadsPerThreadgroup(size(5, 6, 7), size(4, 4, 2));
        e.setComputePipelineState(&make("sum"));
        e.setBuffer_offset_atIndex(Some(&y), 0, 0);
        e.setBuffer_offset_atIndex(Some(&sums), 0, 1);
        e.setThreadgroupMemoryLength_atIndex(256, 0);
        e.dispatchThreads_threadsPerThreadgroup(size(70, 1, 1), size(64, 1, 1));
        e.setComputePipelineState(&make("draw"));
        e.setTexture_atIndex(Some(&t), 0);
        e.dispatchThreads_threadsPerThreadgroup(size(8, 4, 4), size(4, 4, 4));
    }
    e.endEncoding();
    let b = c.blitCommandEncoder().unwrap();
    b.generateMipmapsForTexture(&t);
    b.endEncoding();
    let e = c.computeCommandEncoder().unwrap();
    unsafe {
        e.setComputePipelineState(&make("look"));
        e.setTexture_atIndex(Some(&t), 0);
        e.setBuffer_offset_atIndex(Some(&seen), 0, 0);
        e.dispatchThreads_threadsPerThreadgroup(size(5, 1, 1), size(64, 1, 1));
    }
    e.endEncoding();
    c.commit();
    c.waitUntilCompleted();
    assert!(c.error().is_none(), "{}", c.error().unwrap().localizedDescription());
    assert!(c.GPUEndTime() > c.GPUStartTime());
    let got = unsafe { std::slice::from_raw_parts(x.contents().as_ptr().cast::<[f32; 4]>(), 210) };
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let p = [x, y, z].map(|v| (v as f32 + 0.5) * 0.25);
                assert_eq!(got[(z * 6 + y) * 5 + x], [p[0], p[2], p[1], p[2] + 2.0 * p[1] + 3.0 * p[0]]);
            }
        }
    }
    let got = unsafe { std::slice::from_raw_parts(sums.contents().as_ptr().cast::<u32>(), 9) };
    assert_eq!((got[0], got[1], got[8]), (numbers[..64].iter().sum(), numbers[64..].iter().sum(), 5));
    let got = unsafe { std::slice::from_raw_parts(seen.contents().as_ptr().cast::<[f32; 4]>(), 5) };
    assert_eq!(got, [[3.5, 1.5, 1.5, 1.0], [0.0, 1.5, 1.5, 1.0], [0.0; 4], [3.0, 2.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0]]);
}
#[test]
fn mistakes_point_to_their_line() {
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let e = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(
                "#line 1 \"program\"\nkernel void a(device float *x [[buffer(0)]]) {\n  x[0] = nothing;\n}",
            ),
            None,
        )
        .err()
        .unwrap();
    assert!(e.localizedDescription().to_string().starts_with("program:2: error: "), "{}", e.localizedDescription());
}
#[test]
fn sizes_written_on_the_way_are_followed() {
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let lib = device.newLibraryWithSource_options_error(&NSString::from_str("kernel void say(constant uint &n [[buffer(0)]], device uint *size [[buffer(1)]], uint i [[thread_position_in_grid]]) { size[0] = n; size[1] = size[2] = 1; }
        kernel void count(device atomic_uint *x [[buffer(0)]], device const uint *size [[buffer(1)]], uint i [[thread_position_in_grid]]) { atomic_fetch_add_explicit(x, 1 + size[0] * 0, memory_order_relaxed); }"), None).unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let make = |n: &str| {
        device
            .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str(n)).unwrap())
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()))
    };
    let buffer = |n: usize| device.newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared).unwrap();
    let (say, count) = (make("say"), make("count"));
    // A small buffer is remembered, a big one is read anew each time. The sizes lie past its start, and are written
    // through another offset than they are read.
    for bytes in [64, 8192] {
        let (size_at, x) = (buffer(bytes), buffer(16));
        let c = queue.commandBuffer().unwrap();
        let e = c.computeCommandEncoder().unwrap();
        let before = crate::waits();
        unsafe {
            for (k, n) in [3u32, 7, 0, 5].iter().enumerate() {
                e.setComputePipelineState(&say);
                e.setBytes_length_atIndex(NonNull::from(n).cast(), 4, 0);
                e.setBuffer_offset_atIndex(Some(&size_at), 16, 1);
                e.dispatchThreads_threadsPerThreadgroup(size(1, 1, 1), size(1, 1, 1));
                e.setComputePipelineState(&count);
                e.setBuffer_offset_atIndex(Some(&size_at), 0, 1);
                for _ in 0..2 {
                    e.setBuffer_offset_atIndex(Some(&x), k * 4, 0);
                    e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &size_at,
                        16,
                        size(4, 1, 1),
                    );
                }
            }
        }
        e.endEncoding();
        c.commit();
        c.waitUntilCompleted();
        assert!(c.error().is_none(), "{}", c.error().unwrap().localizedDescription());
        assert_eq!(unsafe { std::slice::from_raw_parts(x.contents().as_ptr().cast::<u32>(), 4) }, [24, 56, 0, 40]);
        // Other tests of this crate ask for no sizes, so the count is this test's own.
        assert_eq!(crate::waits() - before, if bytes == 64 { 4 } else { 8 });
    }
}

/// NVRTC 12.8 wrote broken code for `+=` with a swizzle or a packed vector on its right.
#[test]
fn swizzles_and_packed_vectors_can_be_added_on() {
    let text = "#include <metal_stdlib>\nusing namespace metal;\nkernel void add(device const packed_float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n    float4 x = a[i]; float3 l = 0.0f; float2 m = 1.0f; l += x.xyz; l *= x.zyx; m -= x.zw; packed_float3 q = packed_float3(l); l += q; b[i] = float4(l, m.x * m.y);\n}\n";
    assert_eq!(crate::check(text, false).unwrap(), ["add"]);
}

/// Threads that have returned take no part in what their SIMD group does afterwards, whichever they are.
#[test]
fn who_has_returned_is_not_counted() {
    let text = "#include <metal_stdlib>\nusing namespace metal;\n#define SKIP if (x[i] == 0) return\nkernel void most(device const uint *x [[buffer(0)]], device atomic_uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n    uint g = i / 32; SKIP;\n    uint top = simd_max(x[i]), all = simd_sum(1u), before = simd_prefix_exclusive_sum(1u);\n    if (x[i] % 3 == 1) return;\n    uint rest = simd_sum(x[i]);\n    if (simd_is_first()) { atomic_fetch_add_explicit(&out[g * 4], top, memory_order_relaxed); atomic_fetch_add_explicit(&out[g * 4 + 1], all, memory_order_relaxed); atomic_fetch_add_explicit(&out[g * 4 + 2], rest, memory_order_relaxed); }\n    atomic_fetch_add_explicit(&out[g * 4 + 3], before, memory_order_relaxed);\n}\n";
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let size = |width| MTLSize { width, height: 1, depth: 1 };
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(text), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let p = device
        .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("most")).unwrap())
        .unwrap();
    const N: usize = 64 * 512 + 45;
    let buffer = |n: usize| device.newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared).unwrap();
    let (x, out) = (buffer(N), buffer((N / 32 + 1) * 4));
    let numbers = unsafe { std::slice::from_raw_parts_mut(x.contents().as_ptr().cast::<u32>(), N) };
    let mut r = 1u32;
    for (i, x) in numbers.iter_mut().enumerate() {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        *x = if i % 32 == 0 && i % 64 == 0 || r >> 30 == 0 { 0 } else { (r >> 12) % 1000 + 1 };
    }
    let c = queue.commandBuffer().unwrap();
    let e = c.computeCommandEncoder().unwrap();
    unsafe {
        e.setComputePipelineState(&p);
        e.setBuffer_offset_atIndex(Some(&x), 0, 0);
        e.setBuffer_offset_atIndex(Some(&out), 0, 1);
        e.dispatchThreads_threadsPerThreadgroup(size(N), size(64));
    }
    e.endEncoding();
    c.commit();
    c.waitUntilCompleted();
    let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[u32; 4]>(), N.div_ceil(32)) };
    for (g, x) in numbers.chunks(32).enumerate() {
        let first: Vec<u32> = x.iter().copied().filter(|x| *x != 0).collect();
        let second: Vec<(usize, u32)> = first.iter().copied().enumerate().filter(|x| x.1 % 3 != 1).collect();
        let want = if second.is_empty() {
            [0; 4]
        } else {
            [
                *first.iter().max().unwrap(),
                first.len() as u32,
                second.iter().map(|x| x.1).sum(),
                second.iter().map(|x| x.0 as u32).sum(),
            ]
        };
        assert_eq!(got[g], want, "group {g}");
    }
}
/// Metal hands out empty memory, private too, and solvers count on it. Filled, given back and taken again, it must be
/// empty here as well.
#[test]
fn new_memory_is_empty() {
    let text = "#include <metal_stdlib>\nusing namespace metal;\nkernel void soil(device uint *x [[buffer(0)]], texture3d<float, access::write> t [[texture(0)]], uint3 id [[thread_position_in_grid]]) { x[(id.z * 32 + id.y) * 64 + id.x] = 7; t.write(float4(3), id); }\nkernel void seen(device const uint *x [[buffer(0)]], device atomic_uint *out [[buffer(1)]], texture3d<float> t [[texture(0)]], uint3 id [[thread_position_in_grid]]) {\n    if (x[(id.z * 32 + id.y) * 64 + id.x] != 0) atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed);\n    if (any(t.read(id) != 0)) atomic_fetch_add_explicit(&out[1], 1, memory_order_relaxed);\n}\n";
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let size = |width, height, depth| MTLSize { width, height, depth };
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(text), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let kernel = |n: &str| {
        device
            .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str(n)).unwrap())
            .unwrap()
    };
    let (soil, seen) = (kernel("soil"), kernel("seen"));
    let out = device.newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared).unwrap();
    for _ in 0..6 {
        let x = device.newBufferWithLength_options(64 * 32 * 16 * 4, MTLResourceOptions::StorageModePrivate).unwrap();
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type3D);
        d.setPixelFormat(MTLPixelFormat::RGBA32Float);
        d.setUsage(MTLTextureUsage(3));
        unsafe {
            d.setWidth(64);
            d.setHeight(32);
            d.setDepth(16);
        }
        let t = device.newTextureWithDescriptor(&d).unwrap();
        for p in [&seen, &soil] {
            let c = queue.commandBuffer().unwrap();
            let e = c.computeCommandEncoder().unwrap();
            unsafe {
                e.setComputePipelineState(p);
                e.setBuffer_offset_atIndex(Some(&x), 0, 0);
                e.setBuffer_offset_atIndex(Some(&out), 0, 1);
                e.setTexture_atIndex(Some(&t), 0);
                e.dispatchThreads_threadsPerThreadgroup(size(64, 32, 16), size(4, 4, 4));
            }
            e.endEncoding();
            c.commit();
            c.waitUntilCompleted();
        }
    }
    assert_eq!(
        unsafe { *out.contents().as_ptr().cast::<[u32; 2]>() },
        [0; 2],
        "old numbers in a new buffer, a new texture"
    );
}
/// A vector chosen by `c ? a : b` and then read from a loop. NVRTC 13.0 moved the writes of y and z behind the loop,
/// with a copy constructor of our own beside the union.
#[test]
fn a_chosen_vector_is_written_before_it_is_read() {
    let text = "#include <metal_stdlib>\nusing namespace metal;\nstruct Piece { uint3 v; uint n; };\nuint closest(Piece p, Piece o, device const uint *x) {\n    if (p.n == 1) return x[p.v.x] + x[o.v.x];\n    bool flip = p.v.x + p.v.y > o.v.x + o.v.y; uint3 a = flip ? o.v : p.v, b = flip ? p.v : o.v;\n    return x[min(a.x, a.y)] * 3 + x[max(a.x, a.y)] * 5 + x[min(b.x, b.y)] * 7 + x[max(b.x, b.y)];\n}\nkernel void press(device const uint *x [[buffer(0)]], device const uint *e [[buffer(1)]], device const uint *near [[buffer(2)]], device const uint *count [[buffer(3)]], device uint *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n    uint n = 0; Piece p = {uint3(e[2 * i], e[2 * i + 1], e[2 * i]), i < 100 ? 1u : 2u};\n    for (uint k = 0; k < count[i]; k++) { uint q = near[i * 32 + k]; Piece o = {uint3(e[2 * q], e[2 * q + 1], e[2 * q]), 2}; uint r = closest(p, o, x); if (r & 1) out[i * 32 + n++] = r; }\n    out[i * 32 + 31] = n;\n}\n";
    const N: usize = 256;
    let mut r = 1u32;
    let mut next = || {
        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
        r >> 16
    };
    let x: Vec<u32> = (0..N).map(|_| next()).collect();
    let e: Vec<u32> = (0..2 * N).map(|_| next() % N as u32).collect();
    let near: Vec<u32> = (0..32 * N).map(|_| next() % N as u32).collect();
    let count: Vec<u32> = (0..N).map(|_| 1 + next() % 30).collect();
    let mut want = vec![0u32; 32 * N];
    for i in 0..N {
        let mut n = 0;
        for k in 0..count[i] as usize {
            let q = near[i * 32 + k] as usize;
            let (p, o) = ([e[2 * i], e[2 * i + 1]], [e[2 * q], e[2 * q + 1]]);
            let (a, b) = if p[0] + p[1] > o[0] + o[1] { (o, p) } else { (p, o) };
            let at = |i: u32| x[i as usize];
            let r = if i < 100 {
                at(p[0]) + at(o[0])
            } else {
                at(a[0].min(a[1])) * 3 + at(a[0].max(a[1])) * 5 + at(b[0].min(b[1])) * 7 + at(b[0].max(b[1]))
            };
            if r & 1 == 1 {
                want[i * 32 + n] = r;
                n += 1;
            }
        }
        want[i * 32 + 31] = n as u32;
    }
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(text), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let p = device
        .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("press")).unwrap())
        .unwrap();
    let out = device.newBufferWithLength_options(32 * N * 4, MTLResourceOptions::StorageModeShared).unwrap();
    let c = queue.commandBuffer().unwrap();
    let k = c.computeCommandEncoder().unwrap();
    k.setComputePipelineState(&p);
    for (at, list) in [&x, &e, &near, &count].into_iter().enumerate() {
        let b = device.newBufferWithLength_options(list.len() * 4, MTLResourceOptions::StorageModeShared).unwrap();
        unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<u32>(), list.len()) }
            .copy_from_slice(list);
        unsafe {
            k.setBuffer_offset_atIndex(Some(&b), 0, at);
        }
    }
    unsafe {
        k.setBuffer_offset_atIndex(Some(&out), 0, 4);
    }
    k.dispatchThreads_threadsPerThreadgroup(size(N, 1, 1), size(64, 1, 1));
    k.endEncoding();
    c.commit();
    c.waitUntilCompleted();
    let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 32 * N) };
    let wrong = (0..32 * N).filter(|i| got[*i] != want[*i]).count();
    assert_eq!(wrong, 0, "numbers that differ from the processor's");
}
