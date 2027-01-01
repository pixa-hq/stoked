//! `bits SHOT.json LAST [EVERY]`: a fingerprint of the raw state of every solver in a shot, frame by frame. Two runs,
//! builds or machines agree to the last bit where the lines are equal; the first line that differs says which solver
//! parted first, and when. `order` is the order in memory, which threads may settle among themselves; what counts is
//! the fingerprint before it, taken sorted. The scene has to be baked already.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() {
    use rayon::slice::ParallelSliceMut;
    use stoked_core::scene::Scene;
    use stoked_rigs::{
        gas,
        steps::{Shot, Step},
        water,
    };
    fn raw<T: Copy>(x: &[T]) -> String {
        let b = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), size_of_val(x)) };
        blake3::hash(b).to_hex()[..12].into()
    }
    let a: Vec<String> = std::env::args().skip(1).collect();
    let file = std::path::Path::new(&a[0]);
    let last: i32 = a[1].parse().unwrap();
    let every: i32 = a.get(2).map_or(10, |x| x.parse().unwrap());
    let shot = Shot::load(file).unwrap_or_else(|e| panic!("{e:?}"));
    let baked = file.with_file_name(&shot.scene).with_extension("scene.json");
    let mut scene = Scene::parse(&std::fs::read_to_string(baked).unwrap()).unwrap_or_else(|e| panic!("{e:?}"));
    let from = scene.frames[0];
    let still = scene.objects.len();
    assert!(last > from, "the scene starts at frame {from}");
    let made = shot.run(&mut scene, last).unwrap_or_else(|e| panic!("{e:?}"));
    let shown = |f: i32| (f - from) % every == 0 || f == last;
    println!("objects {still} before, {} after, events {}", scene.objects.len(), made.events.len());
    for f in (from..=last).filter(|f| shown(*f)) {
        let k = (f - from) as usize;
        let (mut poses, mut shapes) = (blake3::Hasher::new(), blake3::Hasher::new());
        let (mut n, mut m) = (0, 0);
        for o in &scene.objects {
            if o.poses.len() > 1 {
                let p = &o.poses[k.min(o.poses.len() - 1)];
                for x in p.p.to_array().into_iter().chain(p.q.to_array()) {
                    poses.update(&x.to_bits().to_le_bytes());
                }
                n += 1;
            }
            if !o.shapes.is_empty() {
                for x in o.shapes[k.min(o.shapes.len() - 1)].iter().flatten() {
                    shapes.update(&x.to_bits().to_le_bytes());
                }
                m += 1;
            }
        }
        if n > 0 {
            println!("frame {f} poses of {n} {}", &poses.finalize().to_hex()[..12]);
        }
        if m > 0 {
            println!("frame {f} shapes of {m} {}", &shapes.finalize().to_hex()[..12]);
        }
        for (i, p) in made.piles.iter().enumerate().filter(|(_, p)| (p.first..=p.last).contains(&f)) {
            let mut g = p.live(f).unwrap_or_else(|e| panic!("{e:?}"));
            let order = raw(&g);
            g.par_sort_unstable_by_key(|g| (g.id, g.p, g.v.map(|x| x.to_bits()), g.kind, g.dense, g.harm));
            println!("frame {f} grains {i} {} {} order {order}", g.len(), raw(&g));
        }
    }
    for s in shot.steps.values() {
        let Step::Gas { program, controls } = s else { continue };
        let e = gas::Effect::load(&file.with_file_name(program))
            .and_then(|e| e.with(controls))
            .unwrap_or_else(|e| panic!("{e:?}"));
        let mut run = gas::Run::new(&scene, &made, &e).unwrap_or_else(|e| panic!("{e:?}"));
        for f in run.first()..=last {
            if let Some(p) = run.at(f, shown(f)).unwrap_or_else(|e| panic!("{e:?}")).filter(|_| shown(f)) {
                println!(
                    "frame {f} gas {program} wind {} cells {} {} color {} bits {} {}",
                    raw(&run.wind().1),
                    p.cells.len(),
                    raw(&p.cells),
                    raw(&p.color),
                    p.bits.len(),
                    raw(&p.bits)
                );
            }
        }
    }
    for b in &made.basins {
        let mut run = water::Run::new(&scene, b).unwrap_or_else(|e| panic!("{e:?}"));
        for f in from..=last {
            run.at(f, false).unwrap_or_else(|e| panic!("{e:?}"));
            if !shown(f) {
                continue;
            }
            let (x, v) = run.water.particles();
            let mut all: Vec<[u32; 8]> = x
                .iter()
                .zip(v)
                .map(|(x, v)| {
                    [
                        x.id,
                        x.x[0].to_bits(),
                        x.x[1].to_bits(),
                        x.x[2].to_bits(),
                        v.v[0].to_bits(),
                        v.v[1].to_bits(),
                        v.v[2].to_bits(),
                        v.air.to_bits(),
                    ]
                })
                .collect();
            let order = raw(x);
            all.par_sort_unstable();
            println!(
                "frame {f} water {} {} order {order} steps {} rounds {}",
                x.len(),
                raw(&all),
                run.steps,
                run.iterations
            );
        }
    }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {}
