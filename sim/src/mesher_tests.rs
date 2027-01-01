use super::*;
use crate::water_surface::Surface;
use stoked_core::math::Same;

/// The mesher on the processor: what the one on the GPU is held against. `n`: cells.
#[allow(clippy::too_many_arguments)]
fn before(
    d: &[f32],
    white: &[i32],
    milk: &[i32],
    n: [usize; 3],
    h: f32,
    o: [f32; 3],
    ratio: usize,
    foam: f64,
) -> (Surface, Vec<u32>) {
    let (row, slab) = (n[0] + 1, (n[0] + 1) * (n[1] + 1));
    // Outside the box is air, whatever stands at its sides: the mesh is closed there.
    let at = |x: isize, y: isize, z: isize| -> f32 {
        if x < 0 || y < 0 || z < 0 || x > n[0] as isize || y > n[1] as isize || z > n[2] as isize {
            1.0
        } else {
            d[z as usize * slab + y as usize * row + x as usize]
        }
    };
    let (nx, ny, nz) = (n[0] as isize, n[1] as isize, n[2] as isize);
    // Cells run from -1 to n: one more than the corners on each side. A layer of them at a time.
    let wide = (nx + 2) as usize;
    let layers: Vec<(Vec<([f32; 3], [f32; 3], f32)>, Vec<u32>)> = (-1..=nz)
        .into_par_iter()
        .map(|z| {
            let mut points = vec![];
            let mut index = vec![u32::MAX; wide * (ny + 2) as usize];
            for y in -1..=ny {
                for x in -1..=nx {
                    let inside = x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz;
                    let v: [f32; 8] = if inside {
                        let i = z as usize * slab + y as usize * row + x as usize;
                        [
                            d[i],
                            d[i + 1],
                            d[i + row],
                            d[i + row + 1],
                            d[i + slab],
                            d[i + slab + 1],
                            d[i + slab + row],
                            d[i + slab + row + 1],
                        ]
                    } else {
                        std::array::from_fn(|k| {
                            at(x + (k & 1) as isize, y + (k >> 1 & 1) as isize, z + (k >> 2) as isize)
                        })
                    };
                    let below = v.iter().filter(|v| **v < 0.0).count();
                    if below == 0 || below == 8 {
                        continue;
                    }
                    let (mut p, mut count) = ([0.0f32; 3], 0.0);
                    for a in 0..3 {
                        for k in 0..8usize {
                            if k >> a & 1 == 0 {
                                let (s, t) = (v[k], v[k | 1 << a]);
                                if (s < 0.0) != (t < 0.0) {
                                    for (e, p) in p.iter_mut().enumerate() {
                                        *p += if e == a { s / (s - t) } else { (k >> e & 1) as f32 };
                                    }
                                    count += 1.0;
                                }
                            }
                        }
                    }
                    let p = p.map(|p| p / count);
                    let g: [f32; 3] = std::array::from_fn(|a| {
                        (0..8usize)
                            .filter(|k| k >> a & 1 == 0)
                            .map(|k| {
                                let w: f32 = (0..3)
                                    .filter(|e| *e != a)
                                    .map(|e| if k >> e & 1 == 1 { p[e] } else { 1.0 - p[e] })
                                    .product();
                                w * (v[k | 1 << a] - v[k])
                            })
                            .sum()
                    });
                    let l = g.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                    // Light goes in some way: what counts is the air on that way, not at the skin alone. Foam floating
                    // on clear water is thin.
                    let under = |from: f32| -> f32 {
                        let (mut sum, mut count) = (from, 1.0f32);
                        for k in 1..=4 {
                            let q: [f32; 3] = std::array::from_fn(|a| {
                                [x, y, z][a] as f32 + p[a] - g[a] / l * (k as f32 * ratio as f32) + 0.5
                            });
                            if (0..3).any(|a| q[a] < 0.0 || q[a] as usize > n[a]) {
                                break;
                            }
                            let m = milk[q[2] as usize * slab + q[1] as usize * row + q[0] as usize];
                            if m < 0 {
                                break;
                            }
                            sum += m as f32 / 4096.0;
                            count += 1.0;
                        }
                        // A few stray bubbles do not cloud water: it goes from clear to white over a smooth curve.
                        let air = sum / count;
                        let t = ((air - 0.04) / 0.26).clamp(0.0, 1.0);
                        air * t * t * (3.0 - 2.0 * t)
                    };
                    // White from the bubbles in the water, then from what floats on it.
                    let (f, m) = if inside {
                        let i = z as usize * slab + y as usize * row + x as usize;
                        let corners = [0, 1, row, row + 1, slab, slab + 1, slab + row, slab + row + 1];
                        let (sum, count) = corners
                            .iter()
                            .map(|k| milk[i + k])
                            .filter(|m| *m >= 0)
                            .fold((0.0, 0.0f32), |a, m| (a.0 + m as f32, a.1 + 1.0));
                        (
                            corners.iter().map(|k| white[i + k]).sum::<i32>() as f32 / 4096.0,
                            under(sum / 4096.0 / count.max(1.0)),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    index[(y + 1) as usize * wide + (x + 1) as usize] = points.len() as u32;
                    points.push((
                        [(x as f32 + p[0]) * h + o[0], (y as f32 + p[1]) * h + o[1], (z as f32 + p[2]) * h + o[2]],
                        g.map(|x| x / l),
                        1.0 - (1.0 - m.min(1.0)) * (-f * foam as f32).exp_(),
                    ));
                }
            }
            (points, index)
        })
        .collect();
    let mut first = vec![0u32];
    for l in &layers {
        first.push(first.last().unwrap() + l.0.len() as u32);
    }
    let triangles: Vec<[u32; 3]> = (-1..=nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            let id = |x: isize, y: isize, z: isize| {
                let l = (z + 1) as usize;
                first[l] + layers[l].1[(y + 1) as usize * wide + (x + 1) as usize]
            };
            let mut out = vec![];
            // A crossed edge between two corners is shared by four cells, whose points make a quad.
            for y in 0..=ny {
                for x in 0..=nx {
                    if z < 0 {
                        continue;
                    }
                    let here = at(x, y, z) < 0.0;
                    for (a, there) in [at(x + 1, y, z), at(x, y + 1, z), at(x, y, z + 1)].into_iter().enumerate() {
                        if here != (there < 0.0) {
                            let q = match a {
                                0 => [id(x, y - 1, z - 1), id(x, y, z - 1), id(x, y, z), id(x, y - 1, z)],
                                1 => [id(x - 1, y, z - 1), id(x - 1, y, z), id(x, y, z), id(x, y, z - 1)],
                                _ => [id(x - 1, y - 1, z), id(x, y - 1, z), id(x, y, z), id(x - 1, y, z)],
                            };
                            out.extend(if here {
                                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                            } else {
                                [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
                            });
                        }
                    }
                    // The far low sides, where the edge starts outside the box.
                    if here {
                        for a in 0..3 {
                            if [x, y, z][a] == 0 {
                                let q = match a {
                                    0 => [id(-1, y - 1, z - 1), id(-1, y, z - 1), id(-1, y, z), id(-1, y - 1, z)],
                                    1 => [id(x - 1, -1, z - 1), id(x - 1, -1, z), id(x, -1, z), id(x, -1, z - 1)],
                                    _ => [id(x - 1, y - 1, -1), id(x, y - 1, -1), id(x, y, -1), id(x - 1, y, -1)],
                                };
                                out.extend([[q[0], q[2], q[1]], [q[0], q[3], q[2]]]);
                            }
                        }
                    }
                }
            }
            out
        })
        .collect();
    let cells_of: Vec<Vec<u32>> = layers
        .iter()
        .enumerate()
        .map(|(z, l)| {
            l.1.iter()
                .enumerate()
                .filter(|(_, i)| **i != u32::MAX)
                .map(|(at, _)| (z * wide * (n[1] + 2) + at) as u32)
                .collect()
        })
        .collect();
    let (mut points, mut normals, mut foam) = (vec![], vec![], vec![]);
    for (l, _) in layers {
        for (p, n, f) in l {
            points.push(p);
            normals.push(n);
            foam.push(f);
        }
    }
    // Not in the old one: which cell each point is of.
    let cells = cells_of.concat();
    (Surface { points, normals, foam, triangles, seconds: 0.0 }, cells)
}

struct Bench {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    mesher: Mesher,
}
fn bench() -> Bench {
    let device = MTLCreateSystemDefaultDevice().expect("a card");
    let queue = device.newCommandQueue().unwrap();
    Bench { mesher: Mesher::new(&device, &queue).unwrap(), device }
}
const H: f64 = 0.05;
const ORIGIN: DVec3 = DVec3::new(-1.0, 0.5, 2.0);
/// A field of corners; `f` is told the corner.
fn field(corners: [usize; 3], f: impl Fn([usize; 3]) -> f32) -> Vec<f32> {
    (0..corners.iter().product())
        .map(|i| f([i % corners[0], i / corners[0] % corners[1], i / (corners[0] * corners[1])]))
        .collect()
}
fn put(b: &Bench, d: &[f32]) -> Buffer {
    let v = b.device.newBufferWithLength_options(size_of_val(d), MTLResourceOptions::StorageModeShared).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(d.as_ptr(), v.contents().as_ptr().cast(), d.len());
    }
    v
}
/// Triangles by the cells of their points: the same whatever the order of the points and of the triangles.
fn by_cell(t: &[[u32; 3]], cells: &[u32]) -> Vec<[u32; 3]> {
    let mut v: Vec<_> = t.iter().map(|t| t.map(|i| cells[i as usize])).collect();
    v.sort_unstable();
    v
}
/// Meshes `d` on the GPU, holds it against the old mesher, and looks for holes and doubles. Returns points and
/// triangles.
fn hold(b: &Bench, what: &str, corners: [usize; 3], d: &[f32]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let (m, places) = b.mesher.mesh(&Field { values: &put(b, d), corners, h: H, origin: ORIGIN }, 3).unwrap();
    let (points, normals, triangles, cells): (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u32>) = (
        read(&m.points, m.count[0]),
        read(&m.normals, m.count[0]),
        read(&m.triangles, m.count[1]),
        read(&places.cells, m.count[0]),
    );
    let none = vec![0; d.len()];
    let (old, old_cells) =
        before(d, &none, &none, corners.map(|k| k - 1), H as f32, ORIGIN.as_vec3().to_array(), 1, 0.0);
    // One point a cell, in the same cells, at the same place and with the same normal; the last digits may differ.
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_unstable_by_key(|i| cells[*i]);
    assert!(order.windows(2).all(|w| cells[w[0]] != cells[w[1]]), "{what}: a cell has two points");
    assert!(
        order.iter().map(|i| cells[*i]).eq(old_cells.iter().copied()),
        "{what}: {} points, {} before",
        points.len(),
        old.points.len()
    );
    let far = |a: &[[f32; 3]], b: &[[f32; 3]]| {
        order
            .iter()
            .zip(b)
            .map(|(i, b)| (0..3).map(|k| (a[*i][k] - b[k]).abs()).fold(0.0, f32::max))
            .fold(0.0, f32::max)
    };
    let (off, turned) = (far(&points, &old.points), far(&normals, &old.normals));
    println!(
        "{what}: {} points, {} triangles, at most {off:.1e} m and {turned:.1e} of a normal from the old mesher",
        points.len(),
        triangles.len()
    );
    // Where the field hardly changes across a cell, the direction of its normal hangs on the last digits.
    assert!(off <= 1e-6 && turned <= 2e-3, "{what}: {off} m, {turned}");
    assert!(by_cell(&triangles, &cells) == by_cell(&old.triangles, &old_cells), "{what}: other triangles");
    // Every edge is used as often one way as the other.
    let mut edges = std::collections::HashMap::new();
    for t in &triangles {
        for k in 0..3 {
            *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    assert!(edges.iter().all(|((a, b), n)| edges.get(&(*b, *a)) == Some(n)), "{what}: the mesh has holes");
    assert!(
        triangles.iter().all(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]),
        "{what}: a triangle uses a point twice"
    );
    (points, triangles)
}
fn volume(p: &[[f32; 3]], t: &[[u32; 3]]) -> f64 {
    let p = |i: u32| DVec3::from_array(p[i as usize].map(f64::from)) - ORIGIN;
    t.iter().map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0).sum()
}

#[test]
fn a_field_becomes_the_same_closed_mesh_as_before() {
    let b = bench();
    let noise =
        |c: [usize; 3], k: &str| stoked_core::rng::uniform((c[2] * 1_000_000 + c[1] * 1000 + c[0]) as u64, k) as f32;
    let v = |c: [usize; 3]| DVec3::from_array(c.map(|x| x as f64));
    // Sizes that are no multiple of a block, and one thinner than a block.
    let k = [41, 34, 58];
    let d = field(k, |c| (v(c) - DVec3::new(20.3, 16.1, 28.7)).length() as f32 - 12.4);
    let (p, t) = hold(&b, "sphere", k, &d);
    let ball = 4.0 / 3.0 * std::f64::consts::PI * (12.4 * H).powi_(3);
    assert!((volume(&p, &t) / ball - 1.0).abs() < 0.02, "{} m3 in a sphere of {ball}", volume(&p, &t));
    let far: f64 = p
        .iter()
        .map(|p| ((DVec3::from_array(p.map(f64::from)) - ORIGIN) / H - DVec3::new(20.3, 16.1, 28.7)).length() - 12.4)
        .fold(0.0, |a, x| a.max(x.abs()));
    assert!(far < 0.1, "a point lies {far} cells off the sphere");
    // A sheet thinner than a cell is caught only where a corner lies in it: whatever is made of it is closed.
    for thick in [0.3, 0.8, 1.7] {
        hold(
            &b,
            &format!("sheet {thick} cells thick"),
            k,
            &field(k, |c| {
                ((v(c) - DVec3::new(20.0, 16.0, 29.0)).dot(DVec3::new(0.2, 0.3, 1.0).normalize()).abs() - thick / 2.0)
                    as f32
            }),
        );
    }
    // Cut off by the side of the grid, on every side.
    for (i, at) in
        [[0, 16, 29], [40, 16, 29], [20, 0, 29], [20, 33, 29], [20, 16, 0], [20, 16, 57], [0, 0, 0], [40, 33, 57]]
            .into_iter()
            .enumerate()
    {
        let (p, t) = hold(&b, &format!("ball at the edge {i}"), k, &field(k, |c| (v(c) - v(at)).length() as f32 - 7.3));
        assert!(volume(&p, &t) > 0.0);
    }
    let (p, t) = hold(&b, "full", k, &vec![-1.0; k.iter().product()]);
    assert!((volume(&p, &t) / (41.0 * 34.0 * 58.0 * H * H * H) - 1.0).abs() < 0.01);
    let (p, t) = hold(&b, "empty", k, &vec![1.0; k.iter().product()]);
    assert!(p.is_empty() && t.is_empty());
    // Noise: cells crossed in every way there is, sheets that meet at an edge or a corner.
    for share in [0.02, 0.3, 0.5, 0.9] {
        hold(&b, &format!("noise, {share} inside"), k, &field(k, |c| noise(c, "mesh") - share));
    }
    for k in [[2, 2, 2], [5, 90, 3], [16, 8, 24], [17, 9, 25]] {
        hold(&b, &format!("noise in {k:?}"), k, &field(k, |c| noise(c, "small") - 0.4));
    }
}

/// The whole surface of foaming water, white and all.
#[test]
fn water_looks_as_before() {
    use crate::{
        gas::Grid,
        water::{Settings, Water},
    };
    let clock = stoked_core::time::Clock { fps: stoked_core::time::Fps(24, 1), start: 1 };
    let grid = Grid { n: [48, 32, 32], h: H, origin: ORIGIN };
    let mut w = Water::new(
        grid,
        Settings { aerate: 4.0, spray: 1.0, foam: 1.0, bubbles: 1.0, white_room: 200_000, ..Default::default() },
    )
    .unwrap();
    w.set_solids(&[], &[], &clock).unwrap();
    let cells: Vec<usize> = (0..grid.cells())
        .filter(|i| {
            let c = grid.cell(*i);
            c[0] < 16 && c[2] < 28
        })
        .collect();
    w.fill(&cells, |_| Some(DVec3::ZERO)).unwrap();
    for _ in 0..20 {
        w.advance(1.0 / 24.0, &[], &clock).unwrap();
    }
    for ratio in [1, 2] {
        let new = w.surface(ratio, 2, 0.35).unwrap();
        let skin = w.skin.borrow();
        let skin = skin.as_ref().unwrap();
        let n = grid.n.map(|x| x * ratio);
        let all = n.iter().map(|x| x + 1).product();
        let (old, cells) = before(
            &read::<f32>(&skin.a, all),
            &read::<i32>(&skin.foam, all),
            &read::<i32>(&skin.milk, all),
            n,
            (H / ratio as f64) as f32,
            ORIGIN.as_vec3().to_array(),
            ratio,
            0.35,
        );
        // The new order: by blocks of 8 x 8 x 8 cells.
        let block = |c: u32| {
            let c =
                [c as usize % (n[0] + 2), c as usize / (n[0] + 2) % (n[1] + 2), c as usize / ((n[0] + 2) * (n[1] + 2))];
            (c.map(|x| x / 8), c.map(|x| x % 8))
        };
        let mut order: Vec<usize> = (0..cells.len()).collect();
        order.sort_by_key(|i| {
            let (b, l) = block(cells[*i]);
            [b[2], b[1], b[0], l[2], l[1], l[0]]
        });
        assert_eq!((new.points.len(), new.triangles.len()), (old.points.len(), old.triangles.len()));
        let (mut off, mut pale, mut other, mut white) = (0f32, 0f32, 0, 0);
        for (p, i) in order.iter().enumerate() {
            for a in 0..3 {
                off = off.max((new.points[p][a] - old.points[*i][a]).abs());
            }
            let d = (new.foam[p] - old.foam[*i]).abs();
            pale = pale.max(d);
            other += (d > 1e-5) as usize;
            white += (old.foam[*i] > 0.05) as usize;
        }
        println!(
            "ratio {ratio}: {} points, {white} of them white, at most {off:.1e} m off; white differs by up to {pale:.1e}, by more than 1e-5 at {other}",
            new.points.len()
        );
        // On its way into the water a look may fall into the cell beside, when it ends just between two.
        assert!(
            white > 100 && off <= 1e-6 && other * 1000 <= new.points.len(),
            "{white} white, {off} m, {other} other"
        );
    }
}
