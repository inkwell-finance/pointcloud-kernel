//! Exact picking from one capture frame versus bounding-sphere picking, on a real GPU.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::engine::interact::{
    cursor_ray, pick, window_to_ndc, winning_object, PICK_RADIUS_PX,
};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_gpu::{ContextOptions, GpuContext};

const W: u32 = 256;
const H: u32 = 144;
const CX: u32 = W / 2;
const CY: u32 = H / 2;

fn asset(spec: &str) -> AssetDesc {
    AssetDesc {
        proc: Some(spec.to_string()),
        ..AssetDesc::default()
    }
}

fn object(
    name: &str,
    source: &str,
    fit: f32,
    position: [f32; 3],
    rotation: [f32; 3],
) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: source.to_string(),
        q: Some(8),
        fit: Some(fit),
        position,
        rotation,
        ..ObjectDesc::default()
    }
}

/// Camera on +Z looking at the origin; `objects` in slot order.
fn engine(objects: Vec<ObjectDesc>) -> Engine {
    let mut scene = SceneDesc {
        camera: CameraDesc {
            eye: [0.0, 0.0, 6.0],
            ..CameraDesc::default()
        },
        render: RenderDesc {
            width: W,
            height: H,
            mode: ModeDesc::Hq,
            atoms_log2: 10,
            tonemap: TonemapDesc::Identity,
            edl: false,
            sample_budget: Some(1 << 21),
            ..RenderDesc::default()
        },
        objects,
        ..SceneDesc::default()
    };
    scene.assets.insert("sphere".into(), asset("sphere"));
    scene.assets.insert("torus".into(), asset("torus"));
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("pick tests need a hardware GPU adapter: {e}"));
    let mut engine = Engine::new(ctx, scene, EngineOptions::default()).unwrap();
    assert!(engine.settle(100_000).unwrap(), "assets did not settle");
    engine.render().unwrap();
    engine
}

/// The name of the object the bounding-sphere pick chooses for the centre of pixel `(x, y)`.
fn sphere_pick(engine: &Engine, x: u32, y: u32) -> Option<String> {
    let ndc = window_to_ndc(x as f32 + 0.5, y as f32 + 0.5, W, H);
    let ray = cursor_ray(engine.camera(), W as f32 / H as f32, ndc).unwrap();
    let objects = engine.object_spheres();
    let spheres: Vec<[f32; 4]> = objects.iter().map(|o| o.sphere).collect();
    Some(objects[pick(&ray, &spheres)?].name.clone())
}

#[test]
fn small_object_in_front_of_large_one() {
    let mut e = engine(vec![
        object("large", "sphere", 1.5, [0.0; 3], [0.0; 3]),
        object("small", "sphere", 0.4, [0.0, 0.0, 1.8], [0.0; 3]),
    ]);
    assert_eq!(
        e.pick_exact(CX, CY).unwrap(),
        Some(1),
        "front object at the centre"
    );
    assert_eq!(
        e.pick_exact(CX + 30, CY).unwrap(),
        Some(0),
        "large object beside it"
    );
    assert_eq!(e.pick_exact(2, 2).unwrap(), None, "background");
    assert_eq!(e.pick_exact(W, 0).unwrap(), None, "outside the frame");
}

#[test]
fn torus_hole_shows_the_object_behind() {
    // The generator's torus axis is not assumed: the orientation whose hole faces the camera
    // is the one where the centre pixel belongs to the sphere behind.
    let mut found = false;
    for rotation in [[0.0; 3], [90.0, 0.0, 0.0]] {
        let mut e = engine(vec![
            object("back", "sphere", 1.5, [0.0; 3], [0.0; 3]),
            object("torus", "torus", 1.2, [0.0, 0.0, 1.5], rotation),
        ]);
        if e.pick_exact(CX, CY).unwrap() != Some(0) {
            continue;
        }
        found = true;
        // The torus' bounding sphere covers the hole, so the sphere-based pick is wrong there.
        assert_eq!(sphere_pick(&e, CX, CY).as_deref(), Some("torus"));
        // Pixels of the torus ring exist and pick the torus.
        let records = e.capture().unwrap();
        let ring = (0..W).any(|x| winning_object(&records, W, x, CY, 0) == Some(1));
        assert!(ring, "no pixel of the torus ring on the centre row");
        let x = (0..W)
            .find(|x| winning_object(&records, W, *x, CY, 0) == Some(1))
            .unwrap();
        assert_eq!(e.pick_exact(x, CY).unwrap(), Some(1));
        const { assert!(PICK_RADIUS_PX >= 1) };
    }
    assert!(
        found,
        "no orientation of the torus showed the object behind its hole"
    );
}
