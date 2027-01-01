//! How far places are from the surface of a body that lies, on the GPU. rigs/src/field.rs has the body, and says which
//! places are inside it.
use crate::{heap::Kit, mesher::read};
use stoked_core::{DVec3, Diagnostic};

/// Matches `Ask` in shape.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Ask {
    side: u32,
    gap: f32,
    band: f32,
    pad: u32,
}
/// Matches `Corner`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Corner {
    x: [f32; 3],
    rest: [f32; 3],
}
impl From<DVec3> for Corner {
    fn from(p: DVec3) -> Self {
        let x = p.as_vec3();
        Self { x: x.to_array(), rest: (p - x.as_dvec3()).as_vec3().to_array() }
    }
}
/// Cubes worked on at once: what comes down for them stays under 100 MB.
const BATCH: usize = 4096;

/// For each cube of `side` places along x, y and z, `gap` apart from its lowest corner on: how far each place is from
/// the nearest face, but no more than `band`. The faces near a column of places are those of its bin, one number in
/// `bins` for each column of each cube; bin `b` has the faces `list[start[b]..start[b + 1]]`.
pub fn far(
    points: &[DVec3],
    faces: &[[u32; 3]],
    [start, list]: [&[u32]; 2],
    cubes: &[DVec3],
    bins: &[u32],
    side: usize,
    gap: f64,
    band: f64,
) -> Result<Vec<f32>, Diagnostic> {
    static KIT: std::sync::OnceLock<Result<Kit, Diagnostic>> = std::sync::OnceLock::new();
    let kit =
        KIT.get_or_init(|| Kit::new(include_str!("shape.metal"), &["far_from"])).as_ref().map_err(Clone::clone)?;
    assert!(
        bins.len() == cubes.len() * side * side
            && start.last().is_some_and(|n| *n as usize == list.len())
            && bins.iter().all(|b| (*b as usize) + 1 < start.len())
    );
    let points: Vec<Corner> = points.iter().map(|p| Corner::from(*p)).collect();
    let (points, faces, start, list) =
        (kit.upload(&points)?, kit.upload(faces)?, kit.upload(start)?, kit.upload(list)?);
    let mut out = Vec::with_capacity(cubes.len() * side.pow(3));
    for (cubes, bins) in cubes.chunks(BATCH).zip(bins.chunks(BATCH * side * side)) {
        let n = cubes.len() * side.pow(3);
        let corners: Vec<Corner> = cubes.iter().map(|p| Corner::from(*p)).collect();
        let (corners, bins, far) = (kit.upload(&corners)?, kit.upload(bins)?, kit.buffer(n * 4)?);
        kit.run(
            &Ask { side: side as u32, gap: gap as f32, band: band as f32, pad: 0 },
            &[(0, n, &[&points, &faces, &start, &list, &corners, &bins, &far])],
        )?;
        out.extend(read::<f32>(&far, n));
    }
    Ok(out)
}
