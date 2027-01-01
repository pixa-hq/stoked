//! Grain programs: Metal code that says which grains start and how (`emit`) and what drives them (`push`).
//! Written like gas programs, with the same tools.
use crate::{
    grains::{Buffer, Encoder, Grains, fail},
    program::{Pipeline, TOOLS, library, random, wrap},
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use stoked_core::Diagnostic;

pub const HEAD: &str = include_str!("grains_head.metal");
pub(crate) const TAIL: &str = include_str!("grains_tail.metal");
pub struct Hooks {
    run: Pipeline,
    random: Retained<ProtocolObject<dyn MTLTexture>>,
    emits: bool,
    pushes: bool,
    /// Values of `P`, in order, then one spare.
    pub values: Vec<f32>,
    /// Host frame at the start of the current one.
    pub frame: f64,
    pub frame_seconds: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Now {
    time: f32,
    dt: f32,
    frame: f32,
    first: u32,
    starting: u32,
}

impl Hooks {
    /// `params` name the fields of `P`, in order.
    pub fn compile(g: &Grains, code: &str, params: &[&str]) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| {
            let has = |name: &str| code.contains(&format!(" {name}("));
            let (emits, pushes) = (has("emit"), has("push"));
            if !(emits || pushes) {
                return Err(Diagnostic::error(
                    "BAD_PROGRAM",
                    "program",
                    "a grains program needs emit(), push() or both",
                ));
            }
            let rest = [
                (emits, "static bool emit(thread Grain &, Point, constant Params &) { return true; }\n"),
                (pushes, "static void push(thread Grain &, Point, constant Params &) {}\n"),
            ]
            .iter()
            .filter(|x| !x.0)
            .map(|x| x.1)
            .collect::<String>();
            let lib = library(&g.device, &wrap(HEAD, TOOLS, TAIL, code, params, &rest)?)?;
            let f = lib
                .newFunctionWithName(&NSString::from_str("user_grains"))
                .ok_or_else(|| fail("user_grains", "missing"))?;
            let run = g
                .device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| Diagnostic::error("BAD_PROGRAM", "program", e.localizedDescription().to_string()))?;
            Ok(Self {
                run,
                random: random(&g.device)?,
                emits,
                pushes,
                values: vec![0.0; params.len() + 1],
                frame: 0.0,
                frame_seconds: 1.0 / 24.0,
            })
        })
    }
    pub(crate) fn pushes(&self) -> bool {
        self.pushes
    }
    pub(crate) fn emits(&self) -> bool {
        self.emits
    }
    /// Run on every grain from `first` on, `into` seconds into the frame.
    pub(crate) fn run(&self, g: &Grains, enc: &Encoder, into: f64, first: usize, starting: bool) {
        let now = Now {
            time: (g.time + into) as f32,
            dt: g.bed.dt,
            frame: (self.frame + into / self.frame_seconds) as f32,
            first: first as u32,
            starting: starting as u32,
        };
        let buffers: [&Buffer; 4] = [g.part("spot"), g.part("motion"), g.part("trait"), g.part("dist")];
        enc.setComputePipelineState(&self.run);
        // SAFETY: matches `user_grains`; everything outlives the encoder.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&g.bed).cast(), size_of_val(&g.bed), 0);
            enc.setBytes_length_atIndex(NonNull::from(&now).cast(), size_of::<Now>(), 1);
            enc.setBytes_length_atIndex(
                NonNull::from(self.values.as_slice()).cast(),
                size_of_val(self.values.as_slice()),
                2,
            );
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, 3 + i);
            }
            enc.setTexture_atIndex(Some(&self.random), 5);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: g.len() - first, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
    }
}
