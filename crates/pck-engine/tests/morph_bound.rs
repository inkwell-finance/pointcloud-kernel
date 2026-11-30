//! A bound morph target stays bound at parameter 0 when the program reads `b`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::OBJ_MORPHING;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::{ContextOptions, GpuContext};

fn engine(source: &str, script: Option<&str>) -> Engine {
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
    let scene = SceneDesc {
        assets,
        objects: vec![ObjectDesc {
            name: "o".into(),
            source: source.into(),
            q: Some(10),
            fit: Some(1.0),
            script: script.map(str::to_string),
            ..ObjectDesc::default()
        }],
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
    };
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("morph tests need a hardware GPU adapter: {e}"));
    let mut e = Engine::new(ctx, scene, EngineOptions::default()).unwrap();
    assert!(e.settle(2_000_000).unwrap());
    e
}

fn pixels(e: &mut Engine) -> Vec<u8> {
    e.frame().unwrap();
    e.frame().unwrap();
    e.read_pixels().unwrap()
}

#[test]
fn program_reading_b_renders_the_target_at_zero() {
    let prog = "point { pos = b.pos; normal = b.normal; color = b.color; alpha = b.alpha; }";
    let mut pinned = engine("a", Some(prog));
    pinned.set_morph("o", Some("b"), 0.0).unwrap();
    let got = pixels(&mut pinned);
    let record = pinned.gpu_objects()[0];
    assert_eq!(record.mode[2] & OBJ_MORPHING, OBJ_MORPHING);
    assert_eq!(record.anim[0], 0.0);
    let mut target = engine("b", None);
    let want = pixels(&mut target);
    assert!(want.iter().any(|b| *b != 0));
    let mut source = engine("a", None);
    assert!(pixels(&mut source) != want, "sphere and torus must differ");
    let diff = got
        .iter()
        .zip(&want)
        .filter(|(x, y)| x.abs_diff(**y) > 4)
        .count();
    assert!(
        diff * 100 <= got.len(),
        "{diff} of {} bytes differ by more than 4 codes",
        got.len()
    );
}

#[test]
fn default_program_pinned_at_zero_equals_unbound() {
    let mut pinned = engine("a", None);
    pinned.set_morph("o", Some("b"), 0.0).unwrap();
    let mut plain = engine("a", None);
    let got = pixels(&mut pinned);
    assert_eq!(pinned.gpu_objects()[0].mode[2] & OBJ_MORPHING, 0);
    assert!(got == pixels(&mut plain));
}
