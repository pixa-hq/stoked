//! Not tests of right or wrong, but for `groups_meet`: what a launch, a wait and a meeting of groups cost. `cargo test
//! -p stoked-nvidia launch_costs -- --ignored --nocapture`
use crate::{foundation::NSString, metal::*};
use std::{ptr::NonNull, time::Instant};
const PROGRAM: &str = r#"
kernel void nothing(uint i [[thread_position_in_grid]]) {}
kernel void one(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }
kernel void meet(constant uint &n [[buffer(0)]], device atomic_uint *gate [[buffer(1)]], device uint *x [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]], uint3 G [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]], uint3 T [[threads_per_threadgroup]]) {
    uint me = g.x * T.x + t, all = G.x * T.x;
    // Everyone adds what a neighbor in the next group wrote before the meeting: old numbers would show in the sum.
    for (uint k = 0; k < n; k++) { x[me + all * (k & 1)] = k == 0 ? me : x[(me + T.x) % all + all * (1 - (k & 1))] + 1; grid_barrier(gate, G.x); }
}
kernel void alone(constant uint &n [[buffer(0)]], device uint *x [[buffer(1)]], uint t [[thread_index_in_threadgroup]]) { for (uint k = 0; k < n; k++) { x[t] += k; threadgroup_barrier(mem_flags::mem_device); } }
"#;
fn size(n: usize) -> MTLSize {
    MTLSize { width: n, height: 1, depth: 1 }
}
struct Kit {
    device: crate::rc::Retained<crate::runtime::ProtocolObject<dyn MTLDevice>>,
    queue: crate::rc::Retained<crate::runtime::ProtocolObject<dyn MTLCommandQueue>>,
    lib: crate::rc::Retained<crate::runtime::ProtocolObject<dyn MTLLibrary>>,
}
type Buffer = crate::rc::Retained<crate::runtime::ProtocolObject<dyn MTLBuffer>>;
type Pipe = crate::rc::Retained<crate::runtime::ProtocolObject<dyn MTLComputePipelineState>>;
impl Kit {
    fn new() -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("a card");
        let queue = device.newCommandQueue().unwrap();
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(PROGRAM), None)
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()));
        Self { device, queue, lib }
    }
    fn pipe(&self, n: &str) -> Pipe {
        self.device
            .newComputePipelineStateWithFunction_error(&self.lib.newFunctionWithName(&NSString::from_str(n)).unwrap())
            .unwrap_or_else(|e| panic!("{}", e.localizedDescription()))
    }
    fn buffer(&self, n: usize, shared: bool) -> Buffer {
        self.device
            .newBufferWithLength_options(
                n,
                if shared { MTLResourceOptions::StorageModeShared } else { MTLResourceOptions::StorageModePrivate },
            )
            .unwrap()
    }
    /// Microseconds on the card and by the clock for `times` launches in one command.
    fn go(
        &self,
        p: &Pipe,
        times: usize,
        n: Option<u32>,
        buffers: &[&Buffer],
        groups: usize,
        threads: usize,
    ) -> (f64, f64) {
        let clock = Instant::now();
        let c = self.queue.commandBuffer().unwrap();
        let e = c.computeCommandEncoder().unwrap();
        unsafe {
            e.setComputePipelineState(p);
            let mut at = 0;
            if let Some(n) = &n {
                e.setBytes_length_atIndex(NonNull::from(n).cast(), 4, 0);
                at = 1;
            }
            for (i, b) in buffers.iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(b), 0, at + i);
            }
        }
        for _ in 0..times {
            e.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
        }
        e.endEncoding();
        c.commit();
        c.waitUntilCompleted();
        assert!(c.error().is_none(), "{}", c.error().unwrap().localizedDescription());
        (c.GPUEndTime() * 1e6, clock.elapsed().as_secs_f64() * 1e6)
    }
}
#[test]
fn groups_meet() {
    let k = Kit::new();
    let p = k.pipe("meet");
    let most = p.groups_that_meet(64);
    assert!(most >= 64, "{most}");
    for groups in [1, 2, 64, most.min(400)] {
        for n in [1u32, 2, 501] {
            let (gate, x) = (k.buffer(64, true), k.buffer(groups * 64 * 8, true));
            k.go(&p, 1, Some(n), &[&gate, &x], groups, 64);
            let all = groups * 64;
            let got = unsafe { std::slice::from_raw_parts(x.contents().as_ptr().cast::<u32>(), all * 2) };
            let last = (n as usize - 1) & 1;
            for i in 0..all {
                assert_eq!(
                    got[i + all * last] as usize,
                    (i + 64 * (n as usize - 1)) % all + n as usize - 1,
                    "{groups} groups, {n} meetings, thread {i}"
                );
            }
        }
    }
}
#[test]
#[ignore]
fn launch_costs() {
    let k = Kit::new();
    let (nothing, one, meet, group) = (k.pipe("nothing"), k.pipe("one"), k.pipe("meet"), k.pipe("alone"));
    let middle = |f: &dyn Fn() -> (f64, f64)| {
        f();
        let mut v: Vec<_> = (0..9).map(|_| f()).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v[4]
    };
    for times in [1usize, 8, 64, 1000] {
        for groups in [1usize, 64, 1024] {
            let (shared, own) = (k.buffer(groups * 256, true), k.buffer(groups * 256, false));
            let per = |r: (f64, f64)| format!("{:7.2} card {:7.2} clock", r.0 / times as f64, r.1 / times as f64);
            println!(
                "{times:5} launches, {groups:5} groups of 64, us each: empty {} | adds, card memory {} | adds, shared {} | shared, processor read and wrote it before {}",
                per(middle(&|| k.go(&nothing, times, None, &[], groups, 64))),
                per(middle(&|| k.go(&one, times, None, &[&own], groups, 64))),
                per(middle(&|| k.go(&one, times, None, &[&shared], groups, 64))),
                per(middle(&|| {
                    unsafe {
                        let p = shared.contents().as_ptr().cast::<u32>();
                        p.write_volatile(p.read_volatile() + 1);
                    }
                    k.go(&one, times, None, &[&shared], groups, 64)
                }))
            );
        }
    }
    for threads in [32usize, 64, 256] {
        let x = k.buffer(1 << 20, false);
        let r = middle(&|| k.go(&group, 1, Some(10000), &[&x], 1, threads));
        println!("one group of {threads}: {:.3} us a meeting with one addition", r.0 / 1e4);
        let most = meet.groups_that_meet(threads);
        for groups in [1usize, 2, 8, 32, 142, 284, 568, 1136].into_iter().filter(|g| *g <= most) {
            let (gate, x) = (k.buffer(64, false), k.buffer(groups * threads * 8, false));
            let r = middle(&|| k.go(&meet, 1, Some(2000), &[&gate, &x], groups, threads));
            println!("{groups:5} groups of {threads} (at most {most}): {:.3} us a meeting", r.0 / 2e3);
        }
    }
}
/// Another program that takes card memory (`HOG_GB`) and time (`HOG_S`), for tests of what happens beside it.
#[test]
#[ignore]
fn hog() {
    let get = |n: &str, or: f64| std::env::var(n).map_or(or, |x| x.parse().unwrap());
    let k = Kit::new();
    let (gb, seconds) = (get("HOG_GB", 30.0), get("HOG_S", 60.0));
    let held: Vec<_> = (0..gb as usize).map(|_| k.buffer(1 << 30, false)).collect();
    let one = k.pipe("one");
    let clock = Instant::now();
    let mut n = 0;
    println!("holds {} GB", held.len());
    while clock.elapsed().as_secs_f64() < seconds {
        k.go(&one, 50, None, &[&held[n % held.len()]], 1 << 22, 64);
        n += 1;
    }
    println!("{n} rounds of work");
}
