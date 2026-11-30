//! F pack on a real GPU: every file of the base pack imports, bakes and renders non-empty depth.
//!
//! One-object scene per file (`P = 14`, `q = 27`, default HQ settings, 480x270), camera fitted
//! with `camera::fit_camera` at yaw 17 / pitch 19, settle, one frame, resolved depth covers at
//! least 50 pixels. Set `PCK_F_PACK=<dir>` to render another pack directory.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use pck_engine::camera::fit_camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc};
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::{ImportOptions, Registry};
use serde_json::Value;

const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
const MIN_PIXELS: usize = 50;

fn pack_dir() -> PathBuf {
    if let Ok(p) = std::env::var("PCK_F_PACK") {
        return PathBuf::from(p);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate sits two levels below the workspace root");
    root.join("assets").join("f_pack")
}

fn render_one(registry: &Registry, path: &Path) -> Result<usize, String> {
    let asset = registry
        .import(path, &ImportOptions::default())
        .map_err(|e| format!("import failed: {e}"))?;
    let b = asset.bounds();
    if b.min.iter().zip(&b.max).any(|(lo, hi)| lo > hi) {
        return Err("imported asset has empty bounds".into());
    }
    let mut scene = SceneDesc {
        camera: fit_camera(b.min, b.max, 17.0, 19.0, 45.0, 0.8),
        render: RenderDesc {
            width: WIDTH,
            height: HEIGHT,
            atoms_log2: 14,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    scene.assets.insert(
        "f".to_string(),
        AssetDesc {
            path: Some(path.to_string_lossy().into_owned()),
            ..AssetDesc::default()
        },
    );
    scene.objects.push(ObjectDesc {
        name: "f".to_string(),
        source: "f".to_string(),
        q: Some(27),
        two_sided: true,
        ..ObjectDesc::default()
    });
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("F-pack render needs a hardware GPU adapter: {e}"));
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())
        .map_err(|e| format!("engine creation failed: {e}"))?;
    if !engine
        .settle(2_000_000)
        .map_err(|e| format!("settle failed: {e}"))?
    {
        return Err("assets never settled".into());
    }
    engine.frame().map_err(|e| format!("frame failed: {e}"))?;
    let depth = engine
        .read_resolved_depth()
        .map_err(|e| format!("depth readback failed: {e}"))?;
    if depth.len() != (WIDTH * HEIGHT) as usize {
        return Err(format!(
            "depth has {} pixels, expected {}",
            depth.len(),
            WIDTH * HEIGHT
        ));
    }
    Ok(depth.iter().filter(|d| **d > 0.0).count())
}

#[test]
fn every_f_pack_file_renders_non_empty_depth() {
    let dir = pack_dir();
    let text = std::fs::read_to_string(dir.join("manifest.json"))
        .unwrap_or_else(|e| panic!("{}: manifest.json unreadable: {e}", dir.display()));
    let man: Value = serde_json::from_str(&text).unwrap();
    let files = man["files"].as_array().unwrap();
    assert!(
        files.len() >= 50,
        "manifest lists only {} files",
        files.len()
    );
    let registry = Registry::with_defaults();
    let mut failures = Vec::new();
    for e in files {
        let rel = e["path"].as_str().unwrap();
        match render_one(&registry, &dir.join(rel)) {
            Ok(n) if n >= MIN_PIXELS => {}
            Ok(n) => failures.push(format!(
                "{rel}: only {n} pixels with resolved depth (need {MIN_PIXELS})"
            )),
            Err(m) => failures.push(format!("{rel}: {m}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} F-pack files failed to render:\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}
