use super::*;
use glam::Vec3;
use serde_json::json;
use stoked_core::math::Same;

fn cube(path: &str, lo: [f64; 3], hi: [f64; 3], poses: serde_json::Value) -> serde_json::Value {
    let points: Vec<[f64; 3]> =
        (0..8).map(|c| [0, 1, 2].map(|a| if c >> a & 1 == 1 { hi[a] } else { lo[a] })).collect();
    json!({"path": path, "material": "m", "points": points, "poses": poses,
        "triangles": [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]})
}
fn pose(x: f64) -> serde_json::Value {
    json!({"p": [x, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]})
}

#[test]
fn materials_are_data() {
    assert_eq!(matter(&json!("mud"), "x").unwrap().thick, Matter::named("mud").unwrap().thick);
    let m = matter(&json!({"like": "soil", "bond": 7.0}), "x").unwrap();
    assert!(m.bond == 7.0 && m.density == Matter::named("soil").unwrap().density);
    for bad in [
        json!("custard"),
        json!(3),
        json!({"like": "soil", "bond": -1.0}),
        json!({"like": "soil", "bnd": 1.0}),
        json!({"like": 3}),
    ] {
        assert!(matter(&bad, "x").is_err(), "{bad}");
    }
}

/// `slip` in a shot reaches the solver: thrown along a rough floor, sand that rubs less once it slides gets much
/// further.
fn what_slides_may_rub_less(folder: &Path) {
    let far = |slip: serde_json::Value| {
        let mut scene: Scene = serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 9], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
            cube("/Sand", [-0.15, -0.15, 0.0], [0.15, 0.15, 0.08], json!([pose(0.0)])), cube("/Floor", [-1.0, -1.0, -0.2], [1.0, 1.0, 0.0], json!([pose(0.0)]))]})).unwrap();
        let heap: Heap = serde_json::from_value(json!({"cell": 0.02, "min": [-0.8, -0.6, -0.1], "size": [1.6, 1.2, 0.5], "grip": 0.6, "slip": slip, "from": {"a": {"of": ["/Sand"], "is": "wet_sand", "speed": [1.2, 0.0, 0.0]}}})).unwrap();
        let (pile, ..) = heap.run_in(folder, "s", Path::new("."), &mut scene, &HashSet::new(), 9).unwrap();
        let v = pile.load(9).unwrap();
        v.iter().map(|g| pile.place(g).x).sum::<f64>() / v.len() as f64
    };
    let (holds, slides) = (far(json!(null)), far(json!(0.05)));
    assert!(slides > 1.5 * holds && slides > 0.2, "{holds} m without slip, {slides} with it");
}

/// `rubs` is for the thing it names alone: on a floor that rises slowly, sand slides as far as that floor lets it,
/// whatever the step says.
fn what_moves_may_rub_its_own_way(folder: &Path) {
    let run = |slip: serde_json::Value, rubs: serde_json::Value| {
        let up: Vec<_> =
            (0..9).map(|k| json!({"p": [0.0, 0.0, 0.0005 * k as f64], "q": [0.0, 0.0, 0.0, 1.0]})).collect();
        let mut scene: Scene = serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 9], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
            cube("/Sand", [-0.15, -0.15, 0.0], [0.15, 0.15, 0.08], json!([pose(0.0)])), cube("/Bed", [-1.0, -1.0, -0.2], [1.0, 1.0, 0.0], json!(up)), cube("/Ground", [-1.0, -1.0, -0.4], [1.0, 1.0, -0.3], json!([pose(0.0)]))]})).unwrap();
        let heap: Heap = serde_json::from_value(json!({"cell": 0.02, "min": [-0.8, -0.6, -0.1], "size": [1.6, 1.2, 0.5], "grip": 0.6, "slip": slip, "rubs": rubs, "from": {"a": {"of": ["/Sand"], "is": "wet_sand", "speed": [1.2, 0.0, 0.0]}}})).unwrap();
        heap.run_in(folder, "s", Path::new("."), &mut scene, &HashSet::new(), 9).map(|(pile, ..)| {
            let v = pile.load(9).unwrap();
            v.iter().map(|g| pile.place(g).x).sum::<f64>() / v.len() as f64
        })
    };
    let (rough, slick) = (run(json!(null), json!({})).unwrap(), run(json!(0.05), json!({})).unwrap());
    let (own_slick, own_rough) = (
        run(json!(null), json!({"/Bed": {"grip": 0.6, "slip": 0.05}})).unwrap(),
        run(json!(0.05), json!({"/Bed": {"grip": 0.6}})).unwrap(),
    );
    assert!(
        slick > 1.5 * rough && (own_slick - slick).abs() < 0.02 * slick && (own_rough - rough).abs() < 0.02 * slick,
        "{rough} {slick} {own_slick} {own_rough}"
    );
    assert!(run(json!(null), json!({"/Ground": {"grip": 0.6}})).err().unwrap().message.contains("does not move"));
}

/// A block of sand is plowed by a moving box: grains are pushed along, dust comes off, and a second run reads what the
/// first one saved.
#[test]
fn a_step_fills_pushes_saves_and_reads_back() {
    let folder = std::env::temp_dir().join(format!("stoked-grains-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let ways: Vec<_> = (0..13).map(|f| pose(-0.5 + 0.05 * f as f64)).collect();
    let fresh = || -> Scene {
        serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 13], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
        cube("/Sand", [-0.15, -0.15, 0.0], [0.15, 0.15, 0.16], json!([pose(0.0)])),
        cube("/Floor", [-1.0, -1.0, -0.2], [1.0, 1.0, 0.0], json!([pose(0.0)])),
        cube("/Plow", [-0.08, -0.25, 0.01], [0.08, 0.25, 0.3], json!(ways))]})).unwrap()
    };
    let heap: Heap = serde_json::from_value(json!({"cell": 0.02, "min": [-0.8, -0.6, -0.1], "size": [1.6, 1.2, 0.7], "dust": 1.0, "from": {"a": {"of": ["/Sand"], "is": "dry_sand", "inside": [0.1, 0.1, 0.1], "crust": 0.05}}})).unwrap();
    heap.check("s").unwrap();
    let mut scene = fresh();
    let (pile, report, events, _) = heap.run_in(&folder, "s", Path::new("."), &mut scene, &HashSet::new(), 13).unwrap();
    assert!(scene.objects.iter().all(|o| o.path != "/Sand") && scene.objects.len() == 2 && report["saved"].is_null());
    let mean = |f| {
        let v = pile.load(f).unwrap();
        assert!(!v.is_empty());
        v.iter().map(|g| pile.place(g).x).sum::<f64>() / v.len() as f64
    };
    // Each grain knows how far below the top it lay, up to where the crust is long gone.
    assert!(pile.home.iter().all(|h| (h[3] - (0.16 - h[2]).clamp(0.0, 0.15)).abs() < 0.025));
    // The front of the plow ends at 0.18, and carries what stood in its way.
    assert!(mean(1).abs() < 0.01 && mean(13) > 0.12, "{} {}", mean(1), mean(13));
    let inside = pile
        .load(13)
        .unwrap()
        .iter()
        .filter(|g| {
            let p = pile.place(g);
            (p.x - 0.1).abs() < 0.06 && p.y.abs() < 0.23 && p.z > 0.03 && p.z < 0.28
        })
        .count();
    assert!(inside * 1000 < pile.home.len(), "{inside} of {} grains are inside the plow", pile.home.len());
    assert!(!events.is_empty());
    let skin = pile.look(13).unwrap().unwrap();
    assert!(
        skin.points.len() == skin.normals.len()
            && skin.points.len() == skin.drift.len()
            && skin.points.len() == skin.speed.len()
            && skin.triangles.iter().flatten().all(|i| (*i as usize) < skin.points.len())
    );
    // The skin says how fast the sand under it moves, or a pour would stand sharp in a picture whose shutter is open.
    let quick = |v: [f32; 3]| Vec3::from(v).length();
    let (most, real) = (
        skin.speed.iter().map(|v| quick(*v)).fold(0.0, f32::max),
        pile.load(13).unwrap().iter().map(|g| quick(g.v.map(f32::from))).fold(0.0, f32::max),
    );
    assert!(most > 0.3 && most <= real * 1.001, "the skin moves at {most} m/s, the fastest grain at {real}");
    let (again, second, dust, _) =
        heap.run_in(&folder, "s", Path::new("."), &mut fresh(), &HashSet::new(), 13).unwrap();
    assert!(
        second["saved"] == true
            && again.load(13).unwrap() == pile.load(13).unwrap()
            && again.home == pile.home
            && dust.len() == events.len()
    );
    // A dry skin that wears off is a matter of color: the same saved run, all as before while it rests, darker the more
    // it was plowed.
    let mut worn = heap.clone();
    worn.from.get_mut("a").unwrap().wears = Some(0.3);
    let (worn, third, ..) = worn.run_in(&folder, "s", Path::new("."), &mut fresh(), &HashSet::new(), 13).unwrap();
    assert!(third["saved"] == true);
    let top = |pile: &Pile, f, stirred: bool| {
        let v: Vec<f32> = pile
            .load(f)
            .unwrap()
            .iter()
            .filter(|g| pile.home[g.id as usize][3] < 0.02 && (f == 1 || (g.harm > 200) == stirred))
            .map(|g| pile.wet(g))
            .collect();
        assert!(v.len() > 20, "{} grains", v.len());
        v.iter().sum::<f32>() / v.len() as f32
    };
    assert!(
        (top(&worn, 1, false) - top(&pile, 1, false)).abs() < 1e-6
            && top(&pile, 13, true) < 0.1
            && top(&worn, 13, true) > 0.9,
        "{} {} {}",
        top(&worn, 1, false),
        top(&pile, 13, true),
        top(&worn, 13, true)
    );
    a_failed_write_ends_the_run(&folder, &heap, &fresh, report["cache"].as_str().unwrap());
    // The plow is a ghost here, so only the sand can stir the air.
    std::fs::write(folder.join("air.metal"), r#"/*{"min": [-0.8, -0.8, 0], "size": [1.6, 1.6, 0.8], "open": [true, true, true, true, false, true], "cell": 0.05, "ratio": 1}*/
void react(thread Gas &g, Point at, constant Params &P) { if (at.time < 0.03) g.smoke = at.p.x < 0 ? 1 : 0; }
void push(thread float3 &v, Gas g, Point at, constant Params &P) {}
void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = g.smoke; }"#).unwrap();
    let air = crate::gas::Effect::load(&folder.join("air.metal")).unwrap();
    for o in &mut scene.objects {
        o.ghost |= o.path == "/Plow";
    }
    let smoke = |piles| {
        let made = crate::steps::Made { piles, ..Default::default() };
        let mut run = crate::gas::Run::new(&scene, &made, &air).unwrap();
        let mut last = None;
        for f in 1..=13 {
            last = run.at(f, f == 13).unwrap();
        }
        last.unwrap().cells.iter().map(|c| format!("{c:?}")).collect::<Vec<_>>()
    };
    let (calm, stirred) = (smoke(vec![]), smoke(vec![pile]));
    assert!(calm.iter().zip(&stirred).filter(|(a, b)| a != b).count() > 50, "the sand did not move the air");
    a_field_wakes_where_it_is_touched(&folder);
    what_slides_may_rub_less(&folder);
    what_moves_may_rub_its_own_way(&folder);
    std::fs::remove_dir_all(&folder).unwrap();
}
/// A frame that cannot be written ends the run and says so; nothing stays that a later run could take for finished.
fn a_failed_write_ends_the_run(folder: &Path, heap: &Heap, fresh: &dyn Fn() -> Scene, kept: &str) {
    let (kept, aside) = (Path::new(kept), folder.join("aside"));
    std::fs::rename(kept, &aside).unwrap();
    // A folder stands where frame 5 should go.
    let part = kept.with_extension(std::process::id().to_string());
    std::fs::create_dir_all(part.join("0005")).unwrap();
    let e = heap.run_in(folder, "s", Path::new("."), &mut fresh(), &HashSet::new(), 13).err().expect("a frame is lost");
    assert_eq!(e.code, "BAD_FILE");
    assert!(!kept.exists() && !part.exists());
    std::fs::rename(&aside, kept).unwrap();
}

/// Three meters of snow, and a post that goes down into one spot of it.
fn a_field_wakes_where_it_is_touched(folder: &Path) {
    let ways: Vec<_> = (0..9)
        .map(|f| json!({"p": [0.0, 0.0, (0.3 - 0.05 * f as f64).max(0.05)], "q": [0.0, 0.0, 0.0, 1.0]}))
        .collect();
    let mut scene: Scene = serde_json::from_value(json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 9], "ambient": [0.1, 0.1, 0.1], "materials": {}, "cameras": [], "lights": [], "objects": [
        cube("/Snow", [-1.5, -1.5, 0.0], [1.5, 1.5, 0.2], json!([pose(0.0)])), cube("/Floor", [-2.0, -2.0, -0.2], [2.0, 2.0, 0.0], json!([pose(0.0)])), cube("/Post", [-0.05, -0.05, 0.0], [0.05, 0.05, 0.5], json!(ways))]})).unwrap();
    let mut again: Scene = serde_json::from_value(serde_json::to_value(&scene).unwrap()).unwrap();
    let heap: Heap = serde_json::from_value(
        json!({"cell": 0.02, "from": {"a": {"of": ["/Snow"], "is": "powder_snow", "color": [0.95, 0.96, 0.98]}}}),
    )
    .unwrap();
    let (pile, report, ..) = heap.run_in(folder, "s", Path::new("."), &mut scene, &HashSet::new(), 9).unwrap();
    let all = 3.0 * 3.0 * 0.2 / 1e-6;
    assert!(
        (pile.home.len() as f64) < 0.1 * all && pile.home.len() > 5000,
        "{} grains of {all}, {report}",
        pile.home.len()
    );
    // Nothing is drawn twice or lost: each grain is there once in every frame after it came.
    // A few may fly out of the box, and are counted.
    let left = report["left"].as_u64().unwrap() as usize;
    assert!(left < 20, "{report}");
    let mut before = 0;
    for f in 1..=9 {
        let mut ids: Vec<u32> = pile.load(f).unwrap().iter().map(|g| g.id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert!(
            n == ids.len() && n + left >= before,
            "frame {f}: {n} grains, {} different, {before} before",
            ids.len()
        );
        before = n;
    }
    assert_eq!(before + left, pile.home.len());
    // The post drags the snow around it down a little. Further off the top is flat, without a step or a gap where
    // grains take over from the shape.
    let skin = pile.look(9).unwrap().unwrap();
    let up = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| DVec3::from(skin.points[i as usize].map(f64::from)));
        ((a + b + c) / 3.0, 0.5 * (b - a).cross(c - a))
    };
    let (mut area, mut off) = (0.0, 0f64);
    for t in &skin.triangles {
        let (m, n) = up(t);
        let far = m.x.abs().max(m.y.abs());
        if m.z > 0.1 {
            area += n.z;
        }
        if far > 0.5 && m.z > 0.15 && n.z > 0.5 * n.length() {
            off = off.max((m.z - 0.2).abs());
        }
    }
    println!(
        "{} grains; the top is off by {:.3} mm at most and {area:.4} m2 large, of {:.4}",
        pile.home.len(),
        off * 1e3,
        9.0
    );
    assert!(off < 0.001 && area > 8.95 && area < 9.1, "{off} {area}");
    // Nor is there a crack, even if the top lies just where two tiles of the skin meet: light would fall in and draw a
    // black line.
    let mut bad = crate::snow::cracks(&skin, 0.0025);
    let level: Heap = serde_json::from_value(json!({"cell": 0.02, "min": [-1.6, -1.6, -0.12], "size": [3.2, 3.2, 1.28], "from": {"a": {"of": ["/Snow"], "is": "powder_snow", "color": [0.95, 0.96, 0.98]}}})).unwrap();
    let (pile, ..) = level.run_in(folder, "s", Path::new("."), &mut again, &HashSet::new(), 9).unwrap();
    for f in [5, 9] {
        let c = crate::snow::cracks(&pile.look(f).unwrap().unwrap(), 0.0025);
        println!("cracks {c:?}");
        bad.0 += c.0;
        bad.1.extend(c.1);
    }
    assert!(bad.0 < 5, "{bad:?}");
    let sparse: Heap =
        serde_json::from_value(json!({"cell": 0.02, "from": {"a": {"of": ["/Floor"], "is": "dry_sand"}}})).unwrap();
    assert_eq!(
        sparse.run_in(folder, "s", Path::new("."), &mut scene, &HashSet::new(), 9).err().unwrap().code,
        "BAD_SHOT"
    );
}

#[test]
fn landing_raises_dust_and_rest_does_not() {
    let heap: Heap =
        serde_json::from_value(json!({"cell": 0.02, "min": [-1, -1, 0], "size": [2, 2, 2], "dust": 1.0, "from": {}}))
            .unwrap();
    let grains = |speed: f32| {
        (0..100)
            .map(|id| stoked_sim::grains::Grain {
                p: [0.5, 0.5, 0.01],
                v: [0.0, 0.0, -speed],
                id,
                kind: 0,
                dense: 1.0,
                harm: 1.0,
                free: false,
            })
            .collect::<Vec<_>>()
    };
    let (mut before, mut events) = (vec![], vec![]);
    // Packed grains that fall together give none; stopping does, once.
    for (speed, dusty) in [(5.0, false), (5.0, false), (0.0, true), (0.0, false)] {
        events.clear();
        heap.shed(1, &grains(speed), 0.01, &mut before, &mut events);
        assert_eq!(!events.is_empty(), dusty, "at {speed} m/s");
    }
}

/// Grains in the air hide as much as the real ones they stand for, along the way they go while the shutter is open.
#[test]
fn flying_grains_hide_what_real_ones_would() {
    let folder = std::env::temp_dir().join(format!("stoked-flying-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (gap, grain, n) = (0.02, 0.003, 400usize);
    let pile = Pile {
        powder: 0.0,
        density: 1.0,
        folder: folder.clone(),
        first: 1,
        last: 1,
        min: DVec3::ZERO,
        size: DVec3::splat(20.0),
        gap,
        span: 1.0 / 24.0,
        colors: vec![[[0.1; 3]; 2]],
        crust: vec![0.1],
        wears: vec![f64::INFINITY],
        grain: vec![grain],
        hides: vec![1.5 / grain],
        rough: vec![0.0],
        home: vec![[0.0; 4]; n],
        gone: vec![],
        field: None,
    };
    let saved: Vec<Saved> = (0..n)
        .map(|i| Saved {
            p: [1000 + (i % 20) as u16 * 3000, 1000 + (i / 20) as u16 * 3000, 30000],
            v: [0.0, 0.0, -4.0].map(half::f16::from_f32),
            id: i as u32,
            dense: 2,
            ..Default::default()
        })
        .collect();
    // SAFETY: plain numbers without padding.
    std::fs::write(folder.join("0001"), unsafe {
        std::slice::from_raw_parts(saved.as_ptr().cast::<u8>(), std::mem::size_of_val(saved.as_slice()))
    })
    .unwrap();
    let look = pile.look(1).unwrap().unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    // Seen from the side, each closed chip covers half the sum of its faces.
    let hides = look
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| look.points[i as usize]);
            ((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])).abs() as f64 / 4.0
        })
        .sum::<f64>()
        / n as f64;
    let real = 1.5 * gap.powi_(3) / grain;
    assert!((hides / real - 1.0).abs() < 0.15, "a pinch hides {hides} m2 and should hide {real}");
    let long = look
        .points
        .chunks(4)
        .map(|c| c.iter().map(|p| p[2]).fold(f32::MIN, f32::max) - c.iter().map(|p| p[2]).fold(f32::MAX, f32::min))
        .sum::<f32>()
        / (look.points.len() / 4) as f32;
    assert!((0.08..0.1).contains(&long), "chips at 4 m/s are {long} m long");
}

/// A layer of flying grains hides 1 - exp(-1.5 x solid volume over an area / width of a real grain), whatever the size
/// of ours.
#[test]
fn a_layer_in_the_air_hides_what_its_mass_says() {
    let folder = std::env::temp_dir().join(format!("stoked-layer-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    // Share of rays along y that a layer 0.1 m deep stops; `full` is how packed it is, `solid` the share of packed
    // space that is grain.
    let stops = |gap: f64, full: f64, grain: f64| {
        let (solid, n) = (0.6, (1.2 * 1.2 * 0.1 * full / gap.powi_(3)) as usize);
        let at = |i: usize, k: u64| uniform_by(i as u64, 90 + k);
        let pile = Pile {
            powder: 0.0,
            density: 1.0,
            folder: folder.clone(),
            first: 1,
            last: 1,
            min: DVec3::ZERO,
            size: DVec3::splat(2.0),
            gap,
            span: 1.0 / 24.0,
            colors: vec![[[0.1; 3]; 2]],
            crust: vec![0.1],
            wears: vec![f64::INFINITY],
            grain: vec![grain],
            hides: vec![1.5 * solid / grain],
            rough: vec![0.0],
            home: vec![[0.0; 4]; n],
            gone: vec![],
            field: None,
        };
        let saved: Vec<Saved> = (0..n)
            .map(|i| Saved {
                p: [0.4 + 1.2 * at(i, 0), 0.95 + 0.1 * at(i, 1), 0.4 + 1.2 * at(i, 2)]
                    .map(|x| (x / 2.0 * 65535.0) as u16),
                v: [0.0, 0.0, -2.0].map(half::f16::from_f32),
                id: i as u32,
                dense: (full * 128.0).round() as u8,
                ..Default::default()
            })
            .collect();
        // SAFETY: plain numbers without padding.
        std::fs::write(folder.join("0001"), unsafe {
            std::slice::from_raw_parts(saved.as_ptr().cast::<u8>(), std::mem::size_of_val(saved.as_slice()))
        })
        .unwrap();
        let look = pile.look(1).unwrap().unwrap();
        // Pixels of 1 mm over the middle.
        const N: usize = 700;
        let mut hit = vec![false; N * N];
        let px = 0.001f32;
        for t in &look.triangles {
            let [a, b, c] = t.map(|i| {
                let p = look.points[i as usize];
                [(p[0] - 0.65) / px, (p[2] - 0.65) / px]
            });
            let side =
                |p: [f32; 2], q: [f32; 2], x: f32, y: f32| (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
            let (lo, hi) = (
                [0, 1].map(|k| a[k].min(b[k]).min(c[k]).max(0.0) as usize),
                [0, 1].map(|k| (a[k].max(b[k]).max(c[k]) + 1.0).clamp(0.0, N as f32) as usize),
            );
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                    let s = [side(a, b, fx, fy), side(b, c, fx, fy), side(c, a, fx, fy)];
                    if s.iter().all(|s| *s >= 0.0) || s.iter().all(|s| *s <= 0.0) {
                        hit[y * N + x] = true;
                    }
                }
            }
        }
        hit.iter().filter(|h| **h).count() as f64 / (N * N) as f64
    };
    for want in [0.1, 0.5, 0.9] {
        for gap in [0.012, 0.02] {
            let depth = -(1.0f64 - want).ln_();
            let full = 0.0625;
            let grain = 1.5 * 0.6 * full * 0.1 / depth;
            let got = stops(gap, full, grain);
            assert!((got - want).abs() < 0.04, "grains of {gap} m: hides {got:.3}, should {want}");
        }
    }
    // Half as dense, half as deep.
    let depth = |full| -(1.0 - stops(0.015, full, 0.005)).ln_();
    let (one, half) = (depth(0.125), depth(0.0625));
    assert!((one / half - 2.0).abs() < 0.25, "{one:.3} against {half:.3}");
    std::fs::remove_dir_all(&folder).unwrap();
}
/// A soft source thins toward its edge.
#[test]
fn soft_sources_fray() {
    let o: Object =
        serde_json::from_value(cube("/Spout", [-0.1, -0.1, 0.0], [0.1, 0.1, 0.1], json!([pose(0.0)]))).unwrap();
    let count = |soft: f64| {
        let p = Places::new(&o, 0.01, true, soft, "x").unwrap();
        let all = p.entering(DVec3::NEG_Z, 0.0, 0.5);
        let mid = all.iter().filter(|a| a.0.x.abs() < 0.03 && a.0.y.abs() < 0.03).count() as f64 / 0.0036;
        let edge = all.iter().filter(|a| a.0.x > 0.08 && a.0.y.abs() < 0.03).count() as f64 / 0.0012;
        edge / mid
    };
    assert!(count(0.0) > 0.6 && count(0.06) < 0.25, "{} {}", count(0.0), count(0.06));
}
