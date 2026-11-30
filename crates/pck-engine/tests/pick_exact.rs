//! Exact picking: O(1) visibility-ID picking, parity with diagnostic capture across all four
//! `(mode, int64)` paths, dirty/unrendered fallback, VRAM budget and O(1) `object_at_slot`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::camera::Camera;
use pck_engine::engine::interact::{
    cursor_ray, pick, window_to_ndc, winning_object, PICK_RADIUS_PX,
};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, CameraDesc, ExecDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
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

fn make_engine(
    objects: Vec<ObjectDesc>,
    mode: ModeDesc,
    force_no_int64: bool,
    render_now: bool,
) -> Engine {
    let mut scene = SceneDesc {
        camera: CameraDesc {
            eye: [0.0, 0.0, 6.0],
            ..CameraDesc::default()
        },
        render: RenderDesc {
            width: W,
            height: H,
            mode,
            exec: ExecDesc::Jit,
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
    let ctx = GpuContext::new_blocking(&ContextOptions {
        force_no_int64,
        ..ContextOptions::default()
    })
    .unwrap_or_else(|e| panic!("pick tests need a hardware GPU adapter: {e}"));
    let mut engine = Engine::new(ctx, scene, EngineOptions::default()).unwrap();
    assert!(engine.settle(100_000).unwrap(), "assets did not settle");
    if render_now {
        engine.render().unwrap();
    }
    engine
}

/// Camera on +Z looking at the origin; `objects` in slot order.
fn engine(objects: Vec<ObjectDesc>) -> Engine {
    make_engine(objects, ModeDesc::Hq, false, true)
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

#[test]
fn o1_pick_exact_matches_capture_and_uses_under_64kib_across_all_modes() {
    let scripted_front = || {
        let mut o = object("small", "sphere", 0.4, [0.0, 0.0, 1.8], [0.0; 3]);
        o.script = Some("point { color = vec3(0.2, 0.8, 0.4); }".to_string());
        o
    };
    let probes = [
        (CX, CY),
        (CX + 30, CY),
        (CX - 30, CY),
        (CX, CY + 25),
        (2, 2),
        (W - 3, H - 3),
    ];
    for (mode, force_no_int64) in [
        (ModeDesc::Fast, false),
        (ModeDesc::Hq, false),
        (ModeDesc::Fast, true),
        (ModeDesc::Hq, true),
    ] {
        let mut e = make_engine(
            vec![
                object("large", "sphere", 1.5, [0.0; 3], [0.0; 3]),
                scripted_front(),
            ],
            mode,
            force_no_int64,
            true,
        );
        // Out-of-bounds returns Ok(None) with zero GPU allocation.
        e.ctx().ledger.reset_peak();
        let live_oob = e.ctx().ledger.live_bytes();
        assert_eq!(e.pick_exact(W, 0).unwrap(), None);
        assert_eq!(e.pick_exact(0, H).unwrap(), None);
        assert_eq!(e.ctx().ledger.peak_bytes(), live_oob);

        // Measure peak VRAM delta across O(1) pick calls (must stay < 64 KiB, no capture buffer).
        e.ctx().ledger.reset_peak();
        let live_before = e.ctx().ledger.live_bytes();
        let mut got = Vec::with_capacity(probes.len());
        for &(x, y) in &probes {
            got.push(e.pick_exact(x, y).unwrap());
        }
        let peak_delta = e.ctx().ledger.peak_bytes().saturating_sub(live_before);
        assert!(
            peak_delta < 64 * 1024,
            "mode={mode:?} no_int64={force_no_int64}: peak VRAM delta {peak_delta} >= 64 KiB"
        );

        // Compare every probe against the diagnostic capture of the exact same frame (frame 0).
        let records = e.capture_at(0).unwrap();
        for (&(x, y), &actual) in probes.iter().zip(&got) {
            let expected = winning_object(&records, W, x, y, PICK_RADIUS_PX).map(|o| o as usize);
            assert_eq!(
                actual, expected,
                "mode={mode:?} no_int64={force_no_int64} at ({x}, {y})"
            );
        }
        assert_eq!(got[0], Some(1), "front sphere at centre");
        assert_eq!(got[1], Some(0), "back sphere beside centre");
        assert_eq!(got[4], None, "background corner");
    }
}

#[test]
fn pick_exact_falls_back_when_unrendered_or_dirty() {
    let mut e = make_engine(
        vec![
            object("large", "sphere", 1.5, [0.0; 3], [0.0; 3]),
            object("small", "sphere", 0.4, [0.0, 0.0, 1.8], [0.0; 3]),
        ],
        ModeDesc::Fast,
        false,
        false,
    );
    // Unrendered engine falls back cleanly to capture_at(0).
    assert_eq!(e.pick_exact(CX, CY).unwrap(), Some(1));
    assert_eq!(e.pick_exact(CX + 30, CY).unwrap(), Some(0));

    // After render, fast O(1) pick hits the front object.
    e.render().unwrap();
    assert_eq!(e.pick_exact(CX, CY).unwrap(), Some(1));

    // Mutating an object without re-rendering invalidates pick_dirty and falls back.
    let small_id = e.object_id("small").unwrap();
    assert!(e.move_object(small_id, [10.0, 0.0, 0.0]));
    assert_eq!(
        e.pick_exact(CX, CY).unwrap(),
        Some(0),
        "dirty pick after move_object should see the back sphere"
    );

    // Mutating camera without re-rendering invalidates pick_dirty and falls back.
    e.render().unwrap();
    assert_eq!(e.pick_exact(CX, CY).unwrap(), Some(0));
    e.set_camera(Camera::from_desc(&CameraDesc {
        eye: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 12.0],
        ..CameraDesc::default()
    }));
    assert_eq!(
        e.pick_exact(CX, CY).unwrap(),
        None,
        "dirty pick after set_camera facing away should see background"
    );
}

#[test]
fn object_at_slot_matches_spheres_in_o1() {
    let mut e = make_engine(
        vec![
            object("large", "sphere", 1.5, [0.0; 3], [0.0; 3]),
            object("small", "sphere", 0.4, [0.0, 0.0, 1.8], [0.0; 3]),
        ],
        ModeDesc::Fast,
        false,
        false,
    );
    assert_eq!(e.object_at_slot(0), None, "no records built before render");
    e.render().unwrap();
    let spheres = e.object_spheres();
    assert_eq!(spheres.len(), 2);
    for (slot, expected) in spheres.iter().enumerate() {
        assert_eq!(e.object_at_slot(slot).as_ref(), Some(expected));
    }
    assert_eq!(e.object_at_slot(2), None);
    assert_eq!(e.object_at_slot(usize::MAX), None);
}
