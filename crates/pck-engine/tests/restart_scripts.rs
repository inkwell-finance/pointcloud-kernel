//! `Engine::restart_scripts`: frames after a restart are byte-identical to a fresh settled engine.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::{ContextOptions, GpuContext};

const MORPHER: &str = "param m = 1.0; timeline { loop { morph \"b\" over 0.5; \
    tween m to 2.0 over 0.25; morph \"a\" over 0.5; set m = 0.5; } } \
    point { color = vec3(0.5 + 0.5 * sin(time), 0.4, 0.8); }";
const MOVER: &str = "timeline { loop { tween position to vec3(0.4, 0.2, 0) over 0.7; \
    set position = vec3(-0.6, 0, 0); } } point { color = vec3(0.9, 0.5 + 0.4 * cos(time), 0.2); }";

fn scene() -> SceneDesc {
    let assets = [("a", "sphere"), ("b", "torus")]
        .iter()
        .map(|(id, spec)| {
            (
                (*id).to_string(),
                AssetDesc {
                    proc: Some((*spec).to_string()),
                    ..AssetDesc::default()
                },
            )
        })
        .collect();
    let object = |name: &str, x: f32, script: &str| ObjectDesc {
        name: name.to_string(),
        source: "a".to_string(),
        q: Some(10),
        fit: Some(1.0),
        position: [x, 0.0, 0.0],
        scale: [0.5; 3],
        script: Some(script.to_string()),
        ..ObjectDesc::default()
    };
    SceneDesc {
        assets,
        objects: vec![object("p", -0.7, MORPHER), object("q", 0.7, MOVER)],
        render: RenderDesc {
            width: 128,
            height: 128,
            atoms_log2: 6,
            tonemap: TonemapDesc::Identity,
            edl: false,
            sample_budget: Some(1 << 18),
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    }
}

fn engine() -> Engine {
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("restart tests need a hardware GPU adapter: {e}"));
    let mut e = Engine::new(ctx, scene(), EngineOptions::default()).unwrap();
    assert!(e.settle(2_000_000).unwrap(), "engine never settled");
    e
}

/// Steps `k` times from the current state and renders two frames.
fn shot(e: &mut Engine, k: u32) -> Vec<u8> {
    for _ in 0..k {
        e.step(0.05).unwrap();
    }
    e.frame().unwrap();
    e.frame().unwrap();
    e.read_pixels().unwrap()
}

fn reference(k: u32) -> Vec<u8> {
    let mut fresh = engine();
    shot(&mut fresh, k)
}

#[test]
fn restart_equals_fresh_engine() {
    for k in [0u32, 7, 119] {
        let want = reference(k);
        assert!(want.iter().any(|b| *b != 0), "blank reference at k = {k}");
        let mut e = engine();
        for _ in 0..500 {
            e.step(0.05).unwrap();
        }
        e.frame().unwrap();
        e.restart_scripts().unwrap();
        assert!(e.settle(2_000_000).unwrap());
        assert!(shot(&mut e, k) == want, "frame at k = {k} differs");
    }
}

#[test]
fn restart_in_the_middle_of_a_morph() {
    let mut e = engine();
    let mut seen = false;
    for _ in 0..2000 {
        e.step(0.05).unwrap();
        let id = e.object_id("p").unwrap();
        if e.runtime().state(id).unwrap().target.is_some() {
            seen = true;
            break;
        }
    }
    assert!(seen, "the morph never started");
    e.frame().unwrap();
    e.restart_scripts().unwrap();
    assert!(e.settle(2_000_000).unwrap());
    let id = e.object_id("p").unwrap();
    // The script's first statement is a morph, so a settled fresh engine is already morphing.
    let fresh = engine();
    let fid = fresh.object_id("p").unwrap();
    assert_eq!(e.runtime().state(id), fresh.runtime().state(fid));
    assert_eq!(e.objects().perm(id), fresh.objects().perm(fid));
    assert!(shot(&mut e, 40) == reference(40));
}

#[test]
fn counts_are_stable_over_restarts() {
    let mut e = engine();
    for _ in 0..60 {
        e.step(0.05).unwrap();
    }
    e.restart_scripts().unwrap();
    e.frame().unwrap();
    let used = e.scene_buffers().used();
    let (objects, table, records) = (
        e.runtime().object_count(),
        e.objects().len(),
        e.gpu_objects().len(),
    );
    for _ in 0..20 {
        for _ in 0..80 {
            e.step(0.05).unwrap();
        }
        e.restart_scripts().unwrap();
        e.frame().unwrap();
    }
    assert_eq!(e.scene_buffers().used().words, used.words);
    assert_eq!(e.scene_buffers().used().objects, used.objects);
    assert_eq!(e.runtime().object_count(), objects);
    assert_eq!(e.objects().len(), table);
    assert_eq!(e.gpu_objects().len(), records);
}

#[test]
fn replay_counters_match_a_fresh_engine() {
    let fresh = engine();
    let mut e = engine();
    for _ in 0..300 {
        e.step(0.05).unwrap();
    }
    e.restart_scripts().unwrap();
    assert!(e.settle(2_000_000).unwrap());
    assert_eq!(e.host_generation(), fresh.host_generation());
    assert_eq!(e.object_id("p"), fresh.object_id("p"));
    assert_eq!(e.object_index("q"), fresh.object_index("q"));
}
