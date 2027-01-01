//! Water programs: Metal code that says where water starts (`fill`), where it comes in (`pour`) and what
//! drives it (`push`). Written like gas programs, with the same tools.
use crate::{
    program::{Pipeline, TOOLS, library, random, wrap},
    water::{Arg, Water, val},
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use stoked_core::{DVec3, Diagnostic};

pub const HEAD: &str = include_str!("water_head.metal");
const TAIL: &str = include_str!("water_tail.metal");
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

pub struct Hooks {
    fill: Pipeline,
    find: Pipeline,
    start: Pipeline,
    push: Pipeline,
    random: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) pours: bool,
    pushes: bool,
    /// Values of `P`, in order, then one spare.
    pub values: Vec<f32>,
    list: Buffer,
    args: Buffer,
}
/// Matches `EngineSea`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Env {
    n: [i32; 4],
    nb: [i32; 4],
    origin: [f32; 4],
    h: f32,
    time: f32,
    dt: f32,
    frame: f32,
    step: u32,
    count: u32,
    room: u32,
    open: i32,
}

impl Hooks {
    /// `params` name the fields of `P`, in order.
    pub fn compile(w: &Water, code: &str, params: &[&str]) -> Result<Self, Diagnostic> {
        autoreleasepool(|_| {
            let has = |name: &str| code.contains(&format!(" {name}("));
            if !(has("fill") || has("pour") || has("push")) {
                return Err(Diagnostic::error(
                    "BAD_PROGRAM",
                    "program",
                    "a water program needs at least one of fill(), pour() and push()",
                ));
            }
            let rest: String = [
                ("fill", "static bool fill(thread float3 &, Point, constant Params &) { return false; }\n"),
                ("pour", "static bool pour(thread float3 &, Point, constant Params &) { return false; }\n"),
                ("push", "static void push(thread float3 &, Point, constant Params &) {}\n"),
            ]
            .iter()
            .filter(|(n, _)| !has(n))
            .map(|(_, s)| *s)
            .collect();
            let lib = library(&w.device, &wrap(HEAD, TOOLS, TAIL, code, params, &rest)?)?;
            let make = |name: &str| -> Result<Pipeline, Diagnostic> {
                let f = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| Diagnostic::error("BAD_PROGRAM", name, "missing"))?;
                w.device
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| Diagnostic::error("BAD_PROGRAM", name, e.localizedDescription().to_string()))
            };
            Ok(Self {
                fill: make("water_fill")?,
                find: make("water_find")?,
                start: make("water_start")?,
                push: make("water_push")?,
                random: random(&w.device)?,
                pours: has("pour"),
                pushes: has("push"),
                values: vec![0.0; params.len() + 1],
                list: w.buffer(if has("pour") { w.grid.cells() * 16 } else { 16 })?,
                args: w.buffer(16)?,
            })
        })
    }
    fn env(&self, w: &Water, dt: f64, room: u32) -> Env {
        let n = w.grid.n.map(|x| x as i32);
        let o = w.grid.origin.as_vec3();
        Env {
            n: [n[0], n[1], n[2], 0],
            nb: [n[0] / 8, n[1] / 4, n[2] / 4, 0],
            origin: [o.x, o.y, o.z, 0.0],
            h: w.grid.h as f32,
            time: w.time as f32,
            dt: dt as f32,
            frame: w.frame as f32,
            step: w.step_number(),
            count: w.count as u32,
            room,
            open: 0,
        }
    }
    fn params(&self) -> Arg<'_> {
        Arg::V(NonNull::from(self.values.as_slice()).cast(), size_of_val(self.values.as_slice()))
    }
    // SAFETY: slot 5 holds the random numbers in every program kernel.
    fn bind(&self, enc: &Encoder) {
        unsafe {
            enc.setTexture_atIndex(Some(&self.random), 5);
        }
    }
    pub(crate) fn push(&self, w: &Water, enc: &Encoder, dt: f64) {
        let e = self.env(w, dt, 0);
        if self.pushes {
            w.on_live(enc, "program push", &self.push, &|enc| self.bind(enc), |live, f| {
                vec![Arg::B(live), val(&e), self.params(), Arg::B(f.u), Arg::B(f.layer), Arg::B(f.rho), Arg::B(f.dist)]
            });
        }
        if self.pours {
            w.on_all(
                enc,
                "program pour",
                &self.find,
                &|enc| self.bind(enc),
                |f| {
                    vec![
                        val(&e),
                        self.params(),
                        Arg::B(f.dist),
                        Arg::B(&self.list),
                        Arg::B(&self.args),
                        Arg::B(f.u),
                        Arg::B(f.layer),
                    ]
                },
                &self.args,
            );
            w.on_one(enc, "program pour", &self.start, &self.args);
        }
    }
    /// The cells found by `pour`, as speed and cell, and how many, in the last of four numbers.
    pub(crate) fn sources(&self) -> Option<(&Buffer, &Buffer)> {
        self.pours.then_some((&self.list, &self.args))
    }
    /// Cells the program fills at the start, with their speeds.
    pub fn filled(&self, w: &Water) -> Result<Vec<(usize, DVec3)>, Diagnostic> {
        let out = w.buffer(w.grid.cells() * 16)?;
        let e = self.env(w, 0.0, 0);
        w.once(&self.fill, &|enc| self.bind(enc), w.grid.n, |f| {
            vec![val(&e), self.params(), Arg::B(f.dist), Arg::B(&out)]
        })?;
        Ok(Water::view::<[f32; 4]>(&out)[..w.grid.cells()]
            .iter()
            .enumerate()
            .filter(|(_, v)| v[3] > 0.0)
            .map(|(i, v)| (i, DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)))
            .collect())
    }
}
