//! A field in, a mesh out, all on the GPU: one point in every cell the surface crosses, joined by quads (surface nets).
//! For whatever has a skin. The mesh stays where the ray tracer reads it; `Mesh::read` brings it over for files.
use crate::program::Pipeline;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use rayon::prelude::*;
use std::ptr::NonNull;
use stoked_core::{DVec3, Diagnostic};

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
fn fail(what: &str, why: impl ToString) -> Diagnostic {
    Diagnostic::error("GPU_FAILED", what, why.to_string())
}

/// Matches `Shape` in mesher.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    k: [i32; 4],
    n: [i32; 4],
    nb: [i32; 4],
    origin: [f32; 4],
    h: f32,
    stride: u32,
    pad: [u32; 2],
}
/// A value at each corner of its cells, x fastest; below 0 is inside, and outside of it is air. `origin`: where the
/// first corner lies.
pub struct Field<'a> {
    pub values: &'a Buffer,
    pub corners: [usize; 3],
    pub h: f64,
    pub origin: DVec3,
}
/// A closed surface; triangles face out of what is inside. Points in the order of their blocks of cells, the same in
/// every run.
pub struct Mesh {
    /// Three floats a point, meters.
    pub points: Buffer,
    /// `stride` floats a point: the normal, then room for what its maker adds, 0 until then.
    pub normals: Buffer,
    pub stride: usize,
    /// Three numbers a triangle.
    pub triangles: Buffer,
    /// Points, triangles.
    pub count: [usize; 2],
    /// GPU seconds.
    pub seconds: f64,
}
/// For kernels that add to each point: its cell, one more than the field's along each axis with a layer around it, and
/// where in the cell it lies, 0 to 1.
pub struct Places {
    pub cells: Buffer,
    pub place: Buffer,
}
// SAFETY: finished buffers that nobody writes to any more.
unsafe impl Send for Mesh {}
unsafe impl Sync for Mesh {}

/// What a buffer holds, seen from the processor.
pub(crate) fn read<T: Copy + Send + Sync>(b: &Buffer, count: usize) -> Vec<T> {
    assert!(count * size_of::<T>() <= b.length());
    // SAFETY: shared memory of at least that size; the GPU is done with it.
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<T>(), count) }.par_iter().copied().collect()
}

pub struct Mesher {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: [Pipeline; 6],
}
impl Mesher {
    pub fn new(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
    ) -> Result<Self, Diagnostic> {
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(include_str!("mesher.metal")), None)
            .map_err(|e| fail("shader", e.localizedDescription()))?;
        let kernel = |name: &str| -> Result<Pipeline, Diagnostic> {
            let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| fail(name, "missing"))?;
            device.newComputePipelineStateWithFunction_error(&f).map_err(|e| fail(name, e.localizedDescription()))
        };
        Ok(Self {
            kernels: [
                kernel("mesh_count")?,
                kernel("mesh_join")?,
                kernel("mesh_points")?,
                kernel("rows_count")?,
                kernel("rows_name")?,
                kernel("rows_join")?,
            ],
            device: device.clone(),
            queue: queue.clone(),
        })
    }
    fn buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail("mesh", "out of memory"))
    }
    fn private_buffer(&self, bytes: usize) -> Result<Buffer, Diagnostic> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| fail("mesh", "out of memory"))
    }
    fn run<T>(&self, shape: &T, work: &[(usize, usize, &[&Buffer])]) -> Result<f64, Diagnostic> {
        autoreleasepool(|_| {
            let c = self.queue.commandBuffer().ok_or_else(|| fail("queue", "no command buffer"))?;
            let enc = c.computeCommandEncoder().ok_or_else(|| fail("encoder", "unavailable"))?;
            for (kernel, threads, buffers) in work.iter().filter(|w| w.1 > 0) {
                enc.setComputePipelineState(&self.kernels[*kernel]);
                // SAFETY: arguments are listed in the order of the kernel's buffer slots, and outlive the encoding.
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::from(shape).cast(), size_of::<T>(), 0);
                    for (i, b) in buffers.iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize { width: *threads, height: 1, depth: 1 },
                    MTLSize { width: 64, height: 1, depth: 1 },
                );
            }
            enc.endEncoding();
            c.commit();
            c.waitUntilCompleted();
            match c.error() {
                Some(e) => Err(fail("mesh", e.localizedDescription())),
                None => Ok(c.GPUEndTime() - c.GPUStartTime()),
            }
        })
    }
    /// `stride`: floats a point has for its normal and what is added to it, at least 3.
    pub fn mesh(&self, f: &Field, stride: usize) -> Result<(Mesh, Places), Diagnostic> {
        assert!(stride >= 3 && f.corners.iter().product::<usize>() * 4 <= f.values.length());
        let (n, four) = (f.corners.map(|k| k + 1), |n: [usize; 3]| [n[0] as i32, n[1] as i32, n[2] as i32, 0]);
        if n.iter().product::<usize>() > u32::MAX as usize {
            return Err(fail("mesh", format!("{} x {} x {} cells are more than 32 bits can number", n[0], n[1], n[2])));
        }
        let (nb, o) = (n.map(|n| n.div_ceil(8)), f.origin.as_vec3());
        let shape = Shape {
            k: four(f.corners),
            n: four(n),
            nb: four(nb),
            origin: [o.x, o.y, o.z, 0.0],
            h: f.h as f32,
            stride: stride as u32,
            pad: [0; 2],
        };
        let blocks = nb.iter().product::<usize>();
        let (mask, first) = (self.private_buffer(blocks * 64)?, self.buffer(blocks * 8)?);
        let mut seconds = self.run(&shape, &[(0, blocks, &[f.values, &mask, &first])])?;
        // How many come before each block; two numbers a block are quickly summed here.
        // SAFETY: shared memory of that size, and the GPU is done with it.
        let counts = unsafe { std::slice::from_raw_parts_mut(first.contents().as_ptr().cast::<[u32; 2]>(), blocks) };
        let (mut sum, mut full) = ([0u64; 2], vec![]);
        for (b, c) in counts.iter_mut().enumerate() {
            let own = *c;
            if own != [0; 2] {
                full.push(b as u32);
            }
            *c = sum.map(|s| s as u32);
            for a in 0..2 {
                sum[a] += own[a] as u64;
            }
        }
        if sum[0].max(sum[1] * 2) > u32::MAX as u64 {
            return Err(fail("mesh", format!("{} triangles are more than 32 bits can number", sum[1] * 2)));
        }
        let (points, quads) = (sum[0] as usize, sum[1] as usize);
        let list = self.buffer(full.len() * 4)?;
        // SAFETY: made with that size just now.
        unsafe {
            std::ptr::copy_nonoverlapping(full.as_ptr(), list.contents().as_ptr().cast(), full.len());
        }
        let places = Places { cells: self.buffer(points * 4)?, place: self.buffer(points * 12)? };
        let mut mesh = Mesh {
            points: self.buffer(points * 12)?,
            normals: self.buffer(points * stride * 4)?,
            stride,
            triangles: self.buffer(quads * 24)?,
            count: [points, quads * 2],
            seconds: 0.0,
        };
        seconds += self.run(
            &shape,
            &[
                (1, full.len(), &[f.values, &mask, &first, &list, &places.cells, &mesh.triangles]),
                (2, points, &[f.values, &places.cells, &mesh.points, &mesh.normals, &places.place]),
            ],
        )?;
        mesh.seconds = seconds;
        Ok((mesh, places))
    }
}

/// Matches `Rows` in mesher.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Rows {
    side: u32,
    tiles: u32,
}
/// Fields side by side, `side` nodes along each edge, with two nodes of the tile before and two of the one after.
/// `ends`: for each tile, beyond which sides nothing is drawn this way.
pub struct Tiles<'a> {
    pub values: &'a Buffer,
    pub side: usize,
    pub ends: &'a [u32],
}
/// `cells`: the node each point stands at, its tile's nodes after those of the tiles before. `first`: points and
/// triangles before each tile, and all of them. Triangles count from the first point of their tile.
pub struct TileMesh {
    pub cells: Buffer,
    pub triangles: Buffer,
    pub first: Vec<[usize; 2]>,
    pub seconds: f64,
}
impl Mesher {
    pub fn tiles(&self, t: &Tiles) -> Result<TileMesh, Diagnostic> {
        let (tiles, rows, nodes) = (t.ends.len(), (t.side - 3).pow(2), t.side.pow(3));
        assert!(tiles * nodes * 4 <= t.values.length() && tiles * nodes <= u32::MAX as usize);
        let shape = Rows { side: t.side as u32, tiles: tiles as u32 };
        let (ends, first, name) =
            (self.buffer(tiles * 4)?, self.buffer(tiles * rows * 8)?, self.private_buffer(tiles * nodes * 4)?);
        // SAFETY: made with that size just now.
        unsafe {
            std::ptr::copy_nonoverlapping(t.ends.as_ptr(), ends.contents().as_ptr().cast(), tiles);
        }
        let mut seconds = self.run(&shape, &[(3, tiles * rows, &[t.values, &ends, &first])])?;
        // SAFETY: shared memory of that size, and the GPU is done with it.
        let counts =
            unsafe { std::slice::from_raw_parts_mut(first.contents().as_ptr().cast::<[u32; 2]>(), tiles * rows) };
        let (mut sum, mut before) = ([0u32; 2], Vec::with_capacity(tiles + 1));
        for (r, c) in counts.iter_mut().enumerate() {
            if r % rows == 0 {
                before.push([sum[0] as usize, sum[1] as usize * 2]);
            }
            let own = *c;
            *c = sum;
            for a in 0..2 {
                sum[a] += own[a];
            }
        }
        before.push([sum[0] as usize, sum[1] as usize * 2]);
        let (cells, triangles) = (self.buffer(sum[0] as usize * 4)?, self.buffer(sum[1] as usize * 24)?);
        seconds += self.run(&shape, &[(4, tiles * rows, &[t.values, &first, &name, &cells])])?;
        seconds += self.run(&shape, &[(5, tiles * rows, &[t.values, &ends, &first, &name, &triangles])])?;
        Ok(TileMesh { cells, triangles, first: before, seconds })
    }
}

#[cfg(test)]
#[path = "mesher_tests.rs"]
mod tests;
