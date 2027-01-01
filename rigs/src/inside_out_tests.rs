//! A closed body built inside out, given to every solver as it is and as a scene hands it on.
use serde_json::json;
use stoked_core::{
    DQuat, DVec3,
    scene::{Bvh, Object, Pose, Scene},
    shot::Shot,
    time::{Clock, Fps},
};
use stoked_sim::{
    Birth, Drag, Heat, World,
    gas::{Grid, Walls},
    grains, soft,
    solid::Solid,
    water,
};

/// A box 1 m wide around the middle, as a scene writes it: its faces look out, or in.
fn written(inward: bool) -> serde_json::Value {
    let mut t = vec![
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    if inward {
        for t in &mut t {
            t.swap(1, 2);
        }
    }
    let points: Vec<[f64; 3]> = (0..8).map(|c| [0, 1, 2].map(|a| (c >> a & 1) as f64 - 0.5)).collect();
    json!({"path": "/Set/Box", "material": "m", "points": points, "triangles": t, "poses": [{"p": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}]})
}
/// Straight from the file, past every check.
fn raw(inward: bool) -> Object {
    let mut o: Object = serde_json::from_value(written(inward)).unwrap();
    o.bvh = Bvh::build(&o.points, &o.triangles);
    o
}
fn read(inward: bool) -> Scene {
    Scene::parse(&json!({"format": "stoked.scene/1", "fps": [24, 1], "frames": [1, 9], "ambient": [0.1, 0.1, 0.1], "cameras": [], "lights": [], "objects": [written(inward)],
        "materials": {"m": {"base_color": [1.0, 1.0, 1.0], "roughness": 1.0, "metallic": 0.0}}}).to_string()).unwrap()
}
const CLOCK: Clock = Clock { fps: Fps(24, 1), start: 1 };
const HERE: Pose = Pose { p: DVec3::ZERO, q: DQuat::IDENTITY };

#[test]
fn a_scene_turns_it_and_names_it() {
    let (fine, cured) = (read(false), read(true));
    assert!(fine.inside_out().is_none() && fine.objects[0].triangles == raw(false).triangles);
    let say = cured.inside_out().unwrap();
    assert!(say.code == "INSIDE_OUT" && say.message.contains("/Set/Box"), "{say}");
    assert_eq!(cured.objects[0].triangles, fine.objects[0].triangles);
}
/// Gas and water count how often a plumb line crosses the surface: which way a face looks is nothing to them.
#[test]
fn gas_and_water_do_not_mind() {
    let g = Grid { n: [20; 3], h: 0.1, origin: DVec3::splat(-1.0) };
    let [a, b] = [false, true].map(|i| {
        let mut w = Walls::none(&g);
        w.add(&g, &raw(i), &CLOCK, 0.0);
        w.solid
    });
    assert!(a == b && a.iter().filter(|s| **s).count() == 1000);
    let [a, b] = [false, true].map(|i| water::distances(&raw(i), &HERE, g.n, g.h, g.origin));
    // The corners of a face come in another order, so the last digit may differ.
    let off = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(
        off < 1e-6 && a[0] > 0.0 && a[10 * 21 * 21 + 10 * 21 + 10] < 0.0,
        "{off} {} {}",
        a[0],
        a[10 * 21 * 21 + 10 * 21 + 10]
    );
}
/// Only a convex body can break; one that is inside out has nothing below its faces, and was refused as not convex.
#[test]
fn rigid_pieces_refuse_it_unless_turned() {
    assert!(Solid::from_mesh(&raw(true).points, &raw(true).triangles).is_err());
    let o = &read(true).objects[0];
    let s = Solid::from_mesh(&o.points, &o.triangles).unwrap();
    assert!((s.mass().volume - 1.0).abs() < 1e-9);
}
/// Cloth keeps to the side it comes from.
#[test]
fn cloth_lies_on_it_either_way() {
    for inward in [false, true] {
        let o = raw(inward);
        let n = 16u32;
        let points: Vec<DVec3> = (0..(n + 1) * (n + 1))
            .map(|i| {
                DVec3::new(
                    (i % (n + 1)) as f64 / n as f64 * 0.8 - 0.4,
                    (i / (n + 1)) as f64 / n as f64 * 0.8 - 0.4,
                    0.55,
                )
            })
            .collect();
        let sheet = (0..n * n)
            .flat_map(|i| {
                let a = i / n * (n + 1) + i % n;
                [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
            })
            .collect();
        let part =
            soft::Part { points, shape: soft::Shape::Sheet(sheet), stuff: Default::default(), velocity: DVec3::ZERO };
        let mut w = soft::World::new(
            &[part],
            &[],
            vec![soft::Scenery { points: o.points, triangles: o.triangles, poses: vec![HERE] }],
            vec![],
            Default::default(),
            1.0 / 24.0,
        )
        .unwrap();
        for _ in 0..12 {
            w.advance().unwrap();
        }
        let z: Vec<f64> = w.points().iter().map(|p| p.z).collect();
        assert!(
            w.stats.crossed == 0 && z.iter().all(|z| (0.499..0.53).contains(z)),
            "inward {inward}: {:?} {:?}",
            z.iter().copied().reduce(f64::min),
            z.iter().copied().reduce(f64::max)
        );
    }
}
/// A spark bounces off whichever side it meets.
#[test]
fn sparks_bounce_off_it_either_way() {
    let b = Birth {
        id: 1,
        time: 0.0,
        position: DVec3::Z * 0.8,
        velocity: DVec3::X * 0.2,
        life: 10.0,
        radius: 1e-3,
        drag: Drag::NONE,
        restitution: 0.5,
        friction: 0.0,
        gain: 1.0,
        tint: DVec3::ONE,
        carbon: 0.0,
        cast: 1.0,
        heat: Heat { start: 1100.0, peak: 2200.0, rise: 0.003, burn: 0.06, cool: 0.003, wobble: 0.0 },
    };
    let [a, b] = [false, true].map(|i| {
        let o = raw(i);
        let t = &World {
            clock: CLOCK,
            colliders: vec![&o],
            wind: DVec3::ZERO,
            gravity: stoked_sim::GRAVITY,
            end: 1.0,
            max_dt: 1.0 / 240.0,
        }
        .solve(std::slice::from_ref(&b))[0];
        (t.contacts.len(), t.contacts[0].normal, t.path.last().unwrap().position)
    });
    assert!(a == b && a.0 > 1 && a.1 == DVec3::Z, "{a:?} {b:?}");
}
/// But where sparks come off, they fly the way the face looks: into the body if that is inside out.
#[test]
fn sparks_fly_off_a_turned_face_as_off_a_right_one() {
    let text = include_str!("../../shots/grinder/scene.json");
    let shot = Shot::parse(include_str!("../../shots/grinder/shot.json")).unwrap();
    let e = &shot.effects["sparks"];
    let mut doc: serde_json::Value = serde_json::from_str(text).unwrap();
    for o in doc["objects"].as_array_mut().unwrap() {
        if o["path"] == *e.against {
            for t in o["triangles"].as_array_mut().unwrap() {
                t.as_array_mut().unwrap().swap(1, 2);
            }
        }
    }
    let fly =
        |s: &Scene| crate::births("sparks", e, &shot, s).unwrap().0.iter().map(|b| b.velocity).collect::<Vec<_>>();
    let right = fly(&Scene::parse(text).unwrap());
    let cured = Scene::parse(&doc.to_string()).unwrap();
    assert_eq!(cured.turned, std::slice::from_ref(&e.against));
    let mut wrong = cured.clone();
    for o in wrong.objects.iter_mut().filter(|o| o.path == e.against) {
        for t in &mut o.triangles {
            t.swap(1, 2);
        }
        o.bvh = Bvh::build(&o.points, &o.triangles);
    }
    assert_eq!(fly(&cured), right);
    let into = fly(&wrong);
    assert!(
        into.iter().zip(&right).filter(|(a, b)| a.distance(**b) > 0.1 * b.length()).count() * 2 > right.len(),
        "a face that looks in should have mattered"
    );
}
/// Grains took all the world but its inside for solid. They look for themselves now, and a scene has it turned before.
#[test]
fn grains_are_kept_out_of_it_alone() {
    for o in [raw(true), read(true).objects.remove(0)] {
        let s = grains::Solid::new(&o.points, &o.triangles, 0.05);
        assert!(
            s.holds(DVec3::splat(0.4))
                && s.holds(DVec3::ZERO)
                && !s.holds(DVec3::new(0.6, 0.0, 0.0))
                && !s.holds(DVec3::new(0.0, 0.0, -0.6))
        );
    }
}
