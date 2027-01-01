//! Small programs with one known fault each, and a healthy one, for the instruments to find: `planted
//! healthy|sum|sign|race|stale|outside|unwritten|edge|digits|own`. tests/probe.rs runs them.
#[cfg(target_os = "linux")]
fn main() {
    use std::ptr::NonNull;
    use stoked_nvidia::{NSString, metal::*};
    const TEXT: &str = "#include <metal_stdlib>
using namespace metal;
struct Bead { packed_float3 p; float m; uint cell; };
#define ID uint i [[thread_position_in_grid]]
kernel void place(device Bead *bead [[buffer(0)]], constant uint &t [[buffer(1)]], ID) { bead[i].p = float3(i % 64, i / 64, 0.5f * t); bead[i].m = 1.0f + 0.001f * i; bead[i].cell = i % 256; }
kernel void clear(device atomic_int *sum [[buffer(0)]], ID) { atomic_store_explicit(&sum[i], 0, memory_order_relaxed); }
kernel void add(device const Bead *bead [[buffer(0)]], device atomic_int *sum [[buffer(1)]], constant int &share [[buffer(2)]], ID) { atomic_fetch_add_explicit(&sum[bead[i].cell], int(bead[i].m * share), memory_order_relaxed); }
#ifdef OTHER_BUILD
#define BENT(x, i) ((i) == 77 ? 1.5f * (x) : (x))
#else
#define BENT(x, i) (x)
#endif
kernel void mean(device const int *sum [[buffer(0)]], device float *out [[buffer(1)]], constant uint &far [[buffer(2)]], ID) { out[i] = BENT(sqrt(float(sum[i + far])), i); }
kernel void next(device float *x [[buffer(0)]], ID) { float a = x[i == 0 ? 4095 : i - 1]; x[i] = 0.5f * (x[i] + a) + i; }
kernel void wall(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant float &most [[buffer(2)]], ID) { out[i] = x[i] <= most ? 1.0f : 0.0f; }
kernel void blank(device float *out [[buffer(0)]], ID) { out[i] = 0; }
kernel void lost(device const Bead *bead [[buffer(0)]], device float *out [[buffer(1)]], ID) { float3 a = bead[i].p; float big = 4e6f + bead[i].m; out[i] = (big - 4e6f) * (1 + 0.0f * a.x); }
kernel void half_filled(device float *out [[buffer(0)]], ID) { if (i < 128) out[i] = i; }
kernel void own(device float *out [[buffer(0)]], ID) { float a[8]; for (uint k = 0; k < (i & 7); k++) a[k] = k; out[i] = a[(i * 5 + 3) & 7]; }
kernel void use(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], ID) { out[i] = 2 * in[i]; }
";
    let what = std::env::args().nth(1).unwrap_or("healthy".into());
    let d = MTLCreateSystemDefaultDevice().unwrap();
    let q = d.newCommandQueue().unwrap();
    let lib = d
        .newLibraryWithSource_options_error(&NSString::from_str(TEXT), None)
        .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
    let run = |name: &str,
               buffers: &[&stoked_nvidia::rc::Retained<stoked_nvidia::runtime::ProtocolObject<dyn MTLBuffer>>],
               number: Option<(usize, u32)>,
               n: usize| {
        let p = d
            .newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str(name)).unwrap())
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
        let c = q.commandBuffer().unwrap();
        let e = c.computeCommandEncoder().unwrap();
        e.setComputePipelineState(&p);
        for (i, b) in buffers.iter().enumerate() {
            unsafe { e.setBuffer_offset_atIndex(Some(b), 0, i) };
        }
        if let Some((i, x)) = number {
            unsafe { e.setBytes_length_atIndex(NonNull::from(&x).cast(), 4, i) };
        }
        e.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: n, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
        e.endEncoding();
        c.commit();
        c.waitUntilCompleted();
    };
    let buffer = |n: usize| d.newBufferWithLength_options(n, MTLResourceOptions::StorageModePrivate).unwrap();
    let (bead, sum, out, line, some) =
        (buffer(4096 * 20), buffer(256 * 4), buffer(256 * 4), buffer(4096 * 4), buffer(256 * 4));
    run("blank", &[&line], None, 4096);
    // edge: a test that lies right on a value: the root of what the first cell holds, 16 beads of 1024 shares by their
    // weight.
    let edge = ((0..16).map(|k| ((1.0f32 + 0.001f32 * (k * 256) as f32) * 1024.0) as i32).sum::<i32>() as f32).sqrt();
    for t in 0..80u32 {
        run("place", &[&bead], Some((1, t)), 4096);
        // stale: the sums of the step before stay in.
        if what != "stale" {
            run("clear", &[&sum], None, 256);
        }
        run(
            "add",
            &[&bead, &sum],
            Some((
                2,
                match what.as_str() {
                    "sum" if t == 50 => 1 << 25,
                    "stale" => 1 << 20,
                    "sign" if t == 50 => -1024i32 as u32,
                    _ => 1024,
                },
            )),
            4096,
        );
        run("mean", &[&sum, &out], Some((2, if what == "outside" && t == 50 { 3 } else { 0 })), 256);
        if what == "race" {
            run("next", &[&line], None, 4096);
        }
        if what == "edge" {
            run("wall", &[&out, &some], Some((2, edge.to_bits())), 256);
        }
        if what == "digits" {
            run("lost", &[&bead, &out], None, 256);
        }
        if what == "own" {
            run("own", &[&some], None, 256);
        }
        if what == "unwritten" {
            run("half_filled", &[&some], None, 256);
            run("use", &[&some, &out], None, 256);
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
