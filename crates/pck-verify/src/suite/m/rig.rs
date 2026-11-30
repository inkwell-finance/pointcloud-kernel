//! Scenes, engines and readbacks of the M protocol.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use pck_bake::BakeOptions;
use pck_core::asset::SceneAsset;
use pck_core::traits::ImportOptions;
use pck_gpu::GpuContext;

use crate::suite::{Row, SuiteOptions, SuiteReport};
use crate::workloads::{workload_m_assets, workload_m_memory_asset};
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::camera::fit_camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};

/// The R point block with displacement 0.1 (zero at both endpoints because `sin(pi e)` vanishes).
pub(super) const R_BLOCK: &str = "point {\n  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);\n  \
    let e = l * l * l * (l * (6 * l - 15) + 10);\n  \
    pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);\n  \
    color = mix(a.color, b.color, e);\n  \
    normal = normalize(mix(a.normal, b.normal, e));\n}\n";

/// The five written M input files, `(name, path)`.
pub(super) type Inputs = Vec<(String, PathBuf)>;

/// Writes the five inputs under `out_dir/m_assets`.
pub(super) fn inputs(opts: &SuiteOptions) -> Result<Inputs, EngineError> {
    workload_m_assets(&opts.out_dir.join("m_assets"))
}

/// One scene to build: which inputs are declared under which asset ids, the object's source
/// id, and the sizes.
pub(super) struct Case<'a> {
    /// `(asset id, input name)` pairs.
    pub assets: &'a [(&'a str, &'a str)],
    /// Asset id the object starts as.
    pub source: &'a str,
    /// `P`.
    pub p: u32,
    /// `q`.
    pub q: u32,
    /// Fixed hierarchy level, or automatic.
    pub level: Option<u32>,
}

/// The one-object scene of `case`: fitted to unit radius, the R block, V framing.
pub(super) fn scene(
    opts: &SuiteOptions,
    inputs: &Inputs,
    case: &Case<'_>,
) -> Result<SceneDesc, EngineError> {
    let mut scene = SceneDesc {
        camera: fit_camera([-1.0; 3], [1.0; 3], 17.0, 19.0, 45.0, 0.8),
        render: RenderDesc {
            width: opts.width,
            height: opts.height,
            atoms_log2: case.p,
            edl: false,
            bloom: false,
            tonemap: TonemapDesc::Identity,
            progressive: false,
            light_dir: [1.0, 2.0, 3.0],
            ambient: 0.25,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    for (id, name) in case.assets {
        let path = inputs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p)
            .ok_or_else(|| EngineError::UnknownAsset((*name).to_string()))?;
        scene.assets.insert(
            (*id).to_string(),
            AssetDesc {
                path: Some(path.to_string_lossy().into_owned()),
                ..AssetDesc::default()
            },
        );
    }
    scene.objects.push(ObjectDesc {
        name: "morph".into(),
        source: case.source.into(),
        q: Some(case.q),
        fit: Some(1.0),
        level: case.level,
        script: Some(R_BLOCK.to_string()),
        ..ObjectDesc::default()
    });
    scene.validate()?;
    Ok(scene)
}

/// Waits until no job, upload or compile is pending.
pub(super) fn settle(engine: &mut Engine) -> Result<(), EngineError> {
    if engine.settle(2_000_000)? {
        Ok(())
    } else {
        Err(EngineError::Config("engine did not settle".into()))
    }
}

/// A settled engine for `case`; every input is the in-memory asset of
/// `workload_m_memory_asset` (clouds with explicit radius 0.04), never a file.
pub(super) fn build(
    opts: &SuiteOptions,
    inputs: &Inputs,
    case: &Case<'_>,
) -> Result<Engine, EngineError> {
    let (mut engine, desc) = new_engine(opts, inputs, case)?;
    engine.add_object(desc)?;
    settle(&mut engine)?;
    Ok(engine)
}

/// An engine with the case's inputs defined as in-memory assets and no object yet, plus the
/// object description of the case.
pub(super) fn new_engine(
    opts: &SuiteOptions,
    inputs: &Inputs,
    case: &Case<'_>,
) -> Result<(Engine, ObjectDesc), EngineError> {
    let mut sc = scene(opts, inputs, case)?;
    let desc = sc
        .objects
        .pop()
        .ok_or_else(|| EngineError::Config("scene without an object".into()))?;
    sc.assets.clear();
    let mut engine = Engine::new(
        GpuContext::new_blocking(&opts.context)?,
        sc,
        EngineOptions::default(),
    )?;
    for (id, name) in case.assets {
        engine.add_asset(
            id,
            AssetSpec {
                source: AssetSource::Memory(Arc::new(memory_asset(name)?)),
                import: ImportOptions::default(),
                bake: BakeOptions {
                    atoms_log2: case.p,
                    ..BakeOptions::default()
                },
            },
        )?;
    }
    Ok((engine, desc))
}

/// The in-memory M input (the asset the suite bakes).
pub(super) fn memory_asset(name: &str) -> Result<SceneAsset, EngineError> {
    workload_m_memory_asset(name)
}

/// Gated rows reading the point radius back from the asset the suite bakes: every cloud
/// (including the cloud inside the scene) must carry exactly 0.04.
pub(super) fn radius_rows(report: &mut SuiteReport) -> Result<(), EngineError> {
    for name in ["cloud", "cloud2", "scene"] {
        let asset = memory_asset(name)?;
        let worst = asset
            .points
            .iter()
            .map(|p| {
                p.radii.as_ref().map_or(f64::INFINITY, |r| {
                    r.iter()
                        .map(|v| (f64::from(*v) - 0.04).abs())
                        .fold(if r.is_empty() { f64::INFINITY } else { 0.0 }, f64::max)
                })
            })
            .fold(
                if asset.points.is_empty() {
                    f64::INFINITY
                } else {
                    0.0
                },
                f64::max,
            );
        report.push(Row::new(
            &format!("M-input {name}"),
            "explicit point radius (max abs error vs 0.04)",
            worst,
            1e-6,
            crate::suite::Compare::AtMost,
        ));
    }
    report.notes.push(
        "Point radius source: M inputs are the in-memory assets of workload_m_memory_asset \
         (AssetSource::Memory), whose clouds, including the cloud inside the scene, carry the \
         explicit radius 0.04 the rubric prescribes; PLY/GLB files cannot store radii, so they \
         are written for inspection only and never baked."
            .into(),
    );
    Ok(())
}

/// Readbacks of one rendered frame.
pub(super) struct Shot {
    /// Raw raster depth keys (visibility target, before resolve).
    pub raw_depth: Vec<u32>,
    /// Depth straight after resolve.
    pub depth: Vec<f32>,
    /// Colour straight after resolve.
    pub color: Vec<[f32; 4]>,
    /// Final RGBA8.
    pub pixels: Vec<u8>,
}

/// Renders the current state (no clock advance) and reads everything back.
pub(super) fn shoot(engine: &mut Engine) -> Result<Shot, EngineError> {
    engine.render()?;
    Ok(Shot {
        raw_depth: engine.read_raw_depth_keys()?,
        depth: engine.read_resolved_depth()?,
        color: engine.read_resolved_color()?,
        pixels: engine.read_pixels()?,
    })
}

fn bytes_differ(a: &[u8], b: &[u8]) -> u64 {
    let common = a.iter().zip(b).filter(|(x, y)| x != y).count();
    (common + a.len().abs_diff(b.len())) as u64
}

/// Bytes differing per readback: chain depth, resolved depth, resolved colour, final pixels.
pub(super) fn differing(a: &Shot, b: &Shot) -> [u64; 4] {
    [
        bytes_differ(
            bytemuck::cast_slice::<u32, u8>(&a.raw_depth),
            bytemuck::cast_slice::<u32, u8>(&b.raw_depth),
        ),
        bytes_differ(
            bytemuck::cast_slice::<f32, u8>(&a.depth),
            bytemuck::cast_slice::<f32, u8>(&b.depth),
        ),
        bytes_differ(
            bytemuck::cast_slice::<[f32; 4], u8>(&a.color),
            bytemuck::cast_slice::<[f32; 4], u8>(&b.color),
        ),
        bytes_differ(&a.pixels, &b.pixels),
    ]
}

/// Four exact-zero rows for the readback differences of `case`.
pub(super) fn push_differences(report: &mut SuiteReport, case: &str, d: [u64; 4]) {
    let names = [
        "raw depth key bytes differing",
        "resolved depth bytes differing",
        "resolved colour bytes differing",
        "final pixel bytes differing",
    ];
    for (name, v) in names.iter().zip(d) {
        report.push(Row::new(
            case,
            name,
            v as f64,
            0.0,
            crate::suite::Compare::Exactly,
        ));
    }
}

/// Writes RGBA8 pixels as a PNG, creating parent directories.
pub(super) fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), EngineError> {
    let file_err = |source: std::io::Error| EngineError::File {
        path: path.display().to_string(),
        source,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(file_err)?;
    }
    ::image::save_buffer(path, rgba, width, height, ::image::ColorType::Rgba8)
        .map_err(|e| file_err(std::io::Error::other(e.to_string())))
}
