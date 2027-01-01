//! The skin of what lies in a field, on the GPU: the field from its grains, tile by tile, and the mesh of that.
//! rigs/src/snow.rs decides which tiles, and what becomes of it.
use crate::{
    mesher::{Buffer, Mesher, Tiles, read},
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
/// Tiles worked on at once: what they need of the card's memory stays under about 300 MB.
const BATCH: usize = 96;
const NONE: u32 = u32::MAX;
/// Bins along a tile, two gaps wide each.
pub const BINS: usize = 8;

/// Where the field lies and how it is cut up. `cells`: along a tile; `chunk`: values along a chunk of the given shape,
/// which is as wide as a tile. `band`: how far that shape is told, meters.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub min: [f32; 3],
    pub gap: f32,
    pub wide: f32,
    pub reach: f32,
    pub full: f32,
    pub band: f32,
    pub cells: usize,
    pub chunk: usize,
    /// The first tile of the box, and how many there are.
    pub from: [i32; 3],
    pub size: [usize; 3],
}
/// Matches `Field` in snow.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Field {
    lo: [f32; 4],
    from: [i32; 4],
    size: [i32; 4],
    wide: f32,
    reach: f32,
    full: f32,
    band: f32,
    side: u32,
    cells: u32,
    chunk: u32,
    pad: u32,
}
/// Matches `Tile`. `ends`: a bit for each side beyond which the given shape goes on; `near`: the place in `starts` of
/// the 27 tiles around, or all bits set; `known`: a bit for each of the 6 x 6 x 6 half tiles around that is made of
/// grains.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub at: [i32; 3],
    pub ends: u32,
    pub near: [u32; 27],
    pub known: [u32; 7],
    pub pad: [u32; 2],
}
/// Matches `Grain`. `much`: how much of it belongs to a skin; `u`: how far it came.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Grain {
    pub p: [f32; 3],
    pub much: f32,
    pub u: [f32; 3],
    pub dense: f32,
    pub v: [f32; 3],
    pub pad: f32,
}
/// Matches the 13 floats of `snow_point`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub p: [f32; 3],
    pub normal: [f32; 3],
    pub drift: [f32; 3],
    pub speed: [f32; 3],
    pub packed: f32,
}
/// Values of chunks of the given shape; none for one that has nothing of the shape near.
pub type Given<'a> = dyn Fn(&[[i32; 3]]) -> Result<Vec<Option<std::sync::Arc<Vec<f32>>>>, Diagnostic> + 'a;
/// One tile's mesh, and the field at each of the grains that were asked about.
#[derive(Default)]
pub struct Skin {
    pub points: Vec<Point>,
    pub triangles: Vec<[u32; 3]>,
    pub asked: Vec<f32>,
}

pub struct Snow {
    place: Place,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    mesher: Mesher,
    kernels: [Pipeline; 4],
    table: Buffer,
    chunks: Buffer,
    held: usize,
    pub seconds: f64,
}
// SAFETY: Metal objects may be used from any thread, and a `Snow` is only ever used by one at a time.
unsafe impl Send for Snow {}

impl Snow {
    pub fn new(place: Place) -> Result<Self, Diagnostic> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| fail("device", "no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| fail("queue", "unavailable"))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(include_str!("snow.metal")), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let kernel = |name: &str| -> Result<Pipeline, Diagnostic> {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            device.newComputePipelineStateWithFunction_error(&f).map_err(|e| fail(name, e.localizedDescription()))
        };
        let tiles = place.size.iter().product::<usize>();
        if tiles > 1 << 26 {
            return Err(fail("snow", format!("a field of {tiles} tiles; larger grains or a smaller box are needed")));
        }
        let buffer = |bytes: usize| {
            device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail("snow", "out of memory"))
        };
        let table = buffer(tiles.max(4) * 4)?;
        // SAFETY: made with that size just now.
        unsafe { std::slice::from_raw_parts_mut(table.contents().as_ptr().cast::<u32>(), tiles) }.fill(NONE);
        Ok(Self {
            kernels: [kernel("snow_field")?, kernel("snow_point")?, kernel("snow_at")?, kernel("snow_clear")?],
            mesher: Mesher::new(&device, &queue)?,
            chunks: buffer(64 * place.chunk.pow(3) * 4)?,
            table,
            held: 0,
            seconds: 0.0,
            place,
            device,
            queue,
        })
    }
    fn buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("snow", "out of memory"))
    }
    fn upload<T: Copy>(&self, v: &[T]) -> Result<Buffer, Diagnostic> {
        let b = self.buffer(size_of_val(v))?;
        // SAFETY: plain numbers, into memory of at least that size.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), b.contents().as_ptr().cast(), size_of_val(v));
        }
        Ok(b)
    }
    fn run(&mut self, kernel: usize, threads: usize, buffers: &[&Buffer]) -> Result<(), Diagnostic> {
        if threads == 0 {
            return Ok(());
        }
        let p = self.place;
        let four = |v: [i32; 3]| [v[0], v[1], v[2], 0];
        let f = Field {
            lo: [p.min[0], p.min[1], p.min[2], p.gap],
            from: four(p.from),
            size: four(p.size.map(|x| x as i32)),
            wide: p.wide,
            reach: p.reach,
            full: p.full,
            band: p.band,
            side: p.cells as u32 + 5,
            cells: p.cells as u32,
            chunk: p.chunk as u32,
            pad: 0,
        };
        self.seconds += autoreleasepool(|_| {
            let c = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = c.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            enc.setComputePipelineState(&self.kernels[kernel]);
            // SAFETY: arguments are listed in the order of the kernel's buffer slots, and outlive the encoding.
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&f).cast(), size_of::<Field>(), 0);
                for (i, b) in buffers.iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
                }
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: threads, height: 1, depth: 1 },
                MTLSize { width: self.kernels[kernel].maxTotalThreadsPerThreadgroup().min(64), height: 1, depth: 1 },
            );
            enc.endEncoding();
            c.commit();
            c.waitUntilCompleted();
            match c.error() {
                Some(e) => Err(fail("snow", e.localizedDescription())),
                None => Ok(c.GPUEndTime() - c.GPUStartTime()),
            }
        })?;
        Ok(())
    }
    /// Chunks of the given shape that a kernel missed.
    fn fetch(&mut self, missing: &Buffer, given: &Given) -> Result<bool, Diagnostic> {
        // Most often none is, and then the marks stay where they are: that is all the pages of them, for every batch of
        // tiles.
        if read::<u32>(missing, 1)[0] == 0 {
            return Ok(false);
        }
        let (n, from) = (self.place.size, self.place.from);
        let marks: Vec<u32> = read(missing, 1 + n.iter().product::<usize>());
        let list: Vec<usize> = marks[1..].iter().enumerate().filter(|m| *m.1 != 0).map(|m| m.0).collect();
        let made = given(
            &list
                .iter()
                .map(|i| {
                    [
                        from[0] + (i % n[0]) as i32,
                        from[1] + (i / n[0] % n[1]) as i32,
                        from[2] + (i / (n[0] * n[1])) as i32,
                    ]
                })
                .collect::<Vec<_>>(),
        )?;
        let one = self.place.chunk.pow(3);
        let want = self.held + made.iter().flatten().count();
        if want * one * 4 > self.chunks.length() {
            let more = self.buffer((want * 3 / 2) * one * 4)?;
            // SAFETY: both hold at least that much, and the GPU is done with them.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.chunks.contents().as_ptr().cast::<u8>(),
                    more.contents().as_ptr().cast(),
                    self.held * one * 4,
                );
            }
            self.chunks = more;
        }
        for (i, v) in list.into_iter().zip(made) {
            let slot = match v {
                None => 0,
                Some(v) => {
                    assert_eq!(v.len(), one);
                    // SAFETY: room for `want` chunks was made above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            v.as_ptr(),
                            self.chunks.contents().as_ptr().cast::<f32>().add(self.held * one),
                            one,
                        );
                    }
                    self.held += 1;
                    self.held as u32
                }
            };
            // SAFETY: `i` is one of the table's tiles.
            unsafe {
                *self.table.contents().as_ptr().cast::<u32>().add(i) = slot;
            }
        }
        Ok(true)
    }
    /// The skins of `tiles`. `grains`: sorted by tile and bin; `starts`: for each tile that has any, where each of its
    /// 512 bins begins, and where the last one ends. `asks`: for each tile, the grains at which the field is wanted.
    pub fn skins(
        &mut self,
        tiles: &[Tile],
        grains: &[Grain],
        starts: &[u32],
        asks: &[Vec<u32>],
        given: &Given,
    ) -> Result<Vec<Skin>, Diagnostic> {
        if tiles.is_empty() {
            return Ok(vec![]);
        }
        assert!(tiles.len() == asks.len() && starts.len().is_multiple_of(BINS.pow(3) + 1));
        let side = self.place.cells + 5;
        let nodes = side.pow(3);
        let (start, grain, most) = (self.upload(starts)?, self.upload(grains)?, tiles.len().min(BATCH));
        let (field, node, missing) = (
            self.buffer(most * nodes * 4)?,
            self.buffer(most * nodes * 32)?,
            self.buffer((1 + self.place.size.iter().product::<usize>()) * 4)?,
        );
        let mut out = Vec::with_capacity(tiles.len());
        for (tiles, asks) in tiles.chunks(BATCH).zip(asks.chunks(BATCH)) {
            let tile = self.upload(tiles)?;
            // How far grains came does not hang on the given shape, so what is missing shows itself in one go.
            for turn in 0.. {
                self.run(3, 1 + self.place.size.iter().product::<usize>(), &[&missing])?;
                let (table, chunks) = (self.table.clone(), self.chunks.clone());
                self.run(0, tiles.len() * nodes, &[&tile, &start, &grain, &table, &chunks, &missing, &field, &node])?;
                if !self.fetch(&missing, given)? {
                    break;
                }
                if turn > 3 {
                    return Err(fail("snow", "parts of the given shape stay missing"));
                }
            }
            let ends: Vec<u32> = tiles.iter().map(|t| t.ends).collect();
            let mesh = self.mesher.tiles(&Tiles { values: &field, side, ends: &ends })?;
            self.seconds += mesh.seconds;
            let all = *mesh.first.last().expect("one more than tiles");
            let point = self.buffer(all[0] * size_of::<Point>())?;
            self.run(1, all[0], &[&tile, &field, &node, &mesh.cells, &point])?;
            let ask: Vec<[u32; 2]> =
                asks.iter().enumerate().flat_map(|(i, a)| a.iter().map(move |g| [i as u32, *g])).collect();
            let (at, answer) = (self.upload(&ask)?, self.buffer(ask.len() * 4)?);
            self.run(2, ask.len(), &[&tile, &field, &grain, &at, &answer])?;
            let (points, triangles, answers): (Vec<Point>, Vec<[u32; 3]>, Vec<f32>) =
                (read(&point, all[0]), read(&mesh.triangles, all[1]), read(&answer, ask.len()));
            let mut from = 0;
            for (i, a) in asks.iter().enumerate() {
                let [x, y] = [mesh.first[i], mesh.first[i + 1]];
                out.push(Skin {
                    points: points[x[0]..y[0]].to_vec(),
                    triangles: triangles[x[1]..y[1]].to_vec(),
                    asked: answers[from..from + a.len()].to_vec(),
                });
                from += a.len();
            }
        }
        Ok(out)
    }
}
