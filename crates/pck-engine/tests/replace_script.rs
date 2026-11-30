//! Live script replacement: frames match a fresh engine, repeated replacement does not grow the
//! table or the heap, compile errors keep the old script, morphs and run-time objects survive.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::OBJ_MORPHING;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_engine::EngineError;
use pck_gpu::{ContextOptions, GpuContext};

const RED: &str = "point { color = vec3(0.9, 0.1, 0.1); }";
const GREEN: &str = "point { color = vec3(0.1, 0.9, 0.2); }";
const BLUE: &str = "point { color = vec3(0.1, 0.2, 0.9); }";

fn new_ctx() -> GpuContext {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("replace_script tests need a hardware GPU adapter: {e}"))
}

fn render_desc() -> RenderDesc {
    RenderDesc {
        width: 128,
        height: 128,
        atoms_log2: 6,
        tonemap: TonemapDesc::Identity,
        edl: false,
        sample_budget: Some(1 << 18),
        ..RenderDesc::default()
    }
}

fn object(name: &str, x: f32, script: &str) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: "a".to_string(),
        q: Some(10),
        fit: Some(1.0),
        position: [x, 0.0, 0.0],
        scale: [0.5; 3],
        script: (!script.is_empty()).then(|| script.to_string()),
        ..ObjectDesc::default()
    }
}

fn scene(objects: Vec<ObjectDesc>) -> SceneDesc {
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
    SceneDesc {
        assets,
        objects,
        render: render_desc(),
        ..SceneDesc::default()
    }
}

fn ready(objects: Vec<ObjectDesc>) -> Engine {
    let mut engine = Engine::new(new_ctx(), scene(objects), EngineOptions::default()).unwrap();
    assert!(engine.settle(2_000_000).unwrap(), "assets never settled");
    engine
}

fn pixels(engine: &mut Engine) -> Vec<u8> {
    engine.frame().unwrap();
    engine.frame().unwrap();
    engine.read_pixels().unwrap()
}

fn two(first: &str, second: &str) -> Vec<ObjectDesc> {
    vec![object("p", -0.7, first), object("q", 0.7, second)]
}

#[test]
fn replacement_renders_like_a_fresh_engine() {
    let mut engine = ready(two(RED, BLUE));
    let id_before = engine.object_id("p").unwrap();
    engine.replace_script("p", GREEN).unwrap();
    let id_after = engine.object_id("p").unwrap();
    assert_ne!(id_before, id_after, "the runtime object is respawned");
    assert_eq!(engine.object_index("p"), Some(0), "the slot is kept");
    assert_eq!(engine.object_index("q"), Some(1));
    let replaced = pixels(&mut engine);
    let mut fresh = ready(two(GREEN, BLUE));
    let expected = pixels(&mut fresh);
    assert!(expected.iter().any(|b| *b != 0), "the reference is blank");
    assert!(
        replaced == expected,
        "replaced frame differs from a fresh engine"
    );
    let mut old = ready(two(RED, BLUE));
    assert!(
        pixels(&mut old) != expected,
        "the replacement had no visible effect"
    );
}

#[test]
fn fifty_replacements_do_not_grow_anything() {
    let mut engine = ready(two("", BLUE));
    let script = |i: u32| {
        let lit = 0.1 + 0.01 * (i % 50) as f32;
        if i.is_multiple_of(2) {
            format!("point {{ color = vec3({lit}, 0.3, 0.4); }}")
        } else {
            format!("point {{ color = a.color * vec3({lit}, 0.5, 0.25); }}")
        }
    };
    for i in 0..4 {
        engine.replace_script("p", &script(i)).unwrap();
    }
    engine.frame().unwrap();
    let words = engine.scene_buffers().used().words;
    let records = engine.scene_buffers().used().objects;
    for i in 4..50 {
        engine.replace_script("p", &script(i)).unwrap();
    }
    engine.frame().unwrap();
    assert_eq!(engine.runtime().object_count(), 2);
    assert_eq!(engine.objects().len(), 2);
    assert_eq!(engine.gpu_objects().len(), 2);
    assert_eq!(engine.scene_buffers().used().objects, records);
    assert_eq!(engine.scene_buffers().used().words, words, "heap grew");
    assert!(engine.objects().programs().len() <= 2);
    assert_eq!(engine.object_index("p"), Some(0));
    assert_eq!(engine.object_index("q"), Some(1));
    let spheres = engine.object_spheres();
    assert_eq!(spheres.len(), 2);
    for s in &spheres {
        let slot = engine.object_index(&s.name).unwrap() as usize;
        assert_eq!(s.sphere, engine.gpu_objects()[slot].bound, "{}", s.name);
        assert_eq!(Some(s.id), engine.object_id(&s.name));
    }
}

#[test]
fn compile_error_keeps_the_old_script() {
    let mut engine = ready(two(RED, BLUE));
    let id = engine.object_id("p").unwrap();
    let err = engine
        .replace_script("p", "point { color = ; }")
        .unwrap_err();
    assert!(matches!(err, EngineError::Script(_)), "{err:?}");
    let err = engine.replace_script("nope", GREEN).unwrap_err();
    assert!(matches!(err, EngineError::UnknownObject(_)), "{err:?}");
    assert_eq!(engine.object_id("p"), Some(id));
    assert_eq!(engine.runtime().object_count(), 2);
    let kept = pixels(&mut engine);
    let mut fresh = ready(two(RED, BLUE));
    assert!(kept == pixels(&mut fresh), "the old script no longer runs");
}

#[test]
fn a_morph_in_progress_is_preserved() {
    let objects = || vec![object("p", -0.7, RED), object("q", 0.7, BLUE)];
    let mut engine = ready(objects());
    engine.set_morph("p", Some("b"), 0.4).unwrap();
    engine.set_paused("q", true).unwrap();
    engine.replace_script("p", GREEN).unwrap();
    let id = engine.object_id("p").unwrap();
    let state = engine.runtime().state(id).unwrap();
    assert_eq!(state.target.as_deref(), Some("b"));
    assert!((state.morph_t - 0.4).abs() < 1e-6, "{}", state.morph_t);
    assert_eq!(state.source, "a");
    assert!(engine.objects().perm(id).is_some(), "permutation restarted");
    let replaced = pixels(&mut engine);
    let record = engine.gpu_objects()[0];
    assert_eq!(record.mode[2] & OBJ_MORPHING, OBJ_MORPHING);
    assert!((record.anim[0] - 0.4).abs() < 1e-6, "{}", record.anim[0]);
    let q = engine.object_id("q").unwrap();
    assert!(engine.runtime().state(q).unwrap().paused);

    let mut fresh = ready(vec![object("p", -0.7, GREEN), object("q", 0.7, BLUE)]);
    fresh.set_morph("p", Some("b"), 0.4).unwrap();
    fresh.set_paused("q", true).unwrap();
    assert!(
        replaced == pixels(&mut fresh),
        "the morphing replacement differs from a fresh morphing object"
    );
}

#[test]
fn run_time_objects_can_be_replaced() {
    let mut engine = ready(vec![object("p", -0.7, RED)]);
    let extra = ObjectDesc {
        position: [0.7, 0.0, 0.0],
        ..object("extra", 0.7, RED)
    };
    engine.add_object(extra).unwrap();
    engine.settle(2_000_000).unwrap();
    engine.replace_script("extra", GREEN).unwrap();
    engine.replace_script("p", GREEN).unwrap();
    assert_eq!(engine.objects().len(), 2);
    assert_eq!(engine.runtime().object_count(), 2);
    assert_eq!(engine.object_index("p"), Some(0));
    assert_eq!(engine.object_index("extra"), Some(1));
    let replaced = pixels(&mut engine);
    assert_eq!(engine.gpu_objects().len(), 2);
    let mut fresh = ready(vec![object("p", -0.7, GREEN), object("extra", 0.7, GREEN)]);
    assert!(
        replaced == pixels(&mut fresh),
        "differs from a fresh engine"
    );
    assert_eq!(engine.object_spheres().len(), 2);
}

#[test]
fn unknown_target_keeps_the_old_script() -> Result<(), String> {
    let mut engine = ready(two(RED, BLUE));
    let id = engine
        .object_id("p")
        .ok_or_else(|| "missing object p".to_string())?;
    for bad in [
        "timeline { morph \"missing\" over 1; }",
        "timeline { bind morph \"missing\" = 0.5; }",
        "timeline { load \"missing\"; }",
        "timeline { loop { morph \"missing\" over 1; } }",
    ] {
        let err = engine
            .replace_script("p", bad)
            .err()
            .ok_or_else(|| format!("expected UnknownAsset error for `{bad}`"))?;
        if !matches!(err, EngineError::UnknownAsset(ref a) if a == "missing") {
            return Err(format!("expected UnknownAsset(\"missing\"), got {err:?}"));
        }
        if engine.object_id("p") != Some(id) {
            return Err("object id changed on rejected replace_script".to_string());
        }
        if engine.runtime().object_count() != 2 {
            return Err(format!(
                "unexpected object count {}",
                engine.runtime().object_count()
            ));
        }
        engine
            .step(1.0 / 60.0)
            .map_err(|e| format!("step failed after rejected replace_script: {e}"))?;
    }
    let kept = engine
        .frame()
        .and_then(|_| engine.frame())
        .and_then(|_| engine.read_pixels())
        .map_err(|e| format!("render failed after rejected replace_script: {e}"))?;
    let mut fresh = ready(two(RED, BLUE));
    let expected = fresh
        .frame()
        .and_then(|_| fresh.frame())
        .and_then(|_| fresh.read_pixels())
        .map_err(|e| format!("fresh render failed: {e}"))?;
    if kept != expected {
        return Err("the old script no longer renders identically".to_string());
    }
    Ok(())
}
