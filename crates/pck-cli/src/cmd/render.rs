//! `pck render`: render a scene file or a single 3D file to PNG through `Engine::render`.

use std::path::{Path, PathBuf};

use pck_engine::camera::fit_camera;
use pck_engine::core::traits::ImportOptions;
use pck_engine::gpu::GpuContext;
use pck_engine::io::Registry;
use pck_engine::scene::{AssetDesc, ObjectDesc, RenderDesc, SceneDesc};
use pck_engine::{Engine, EngineError, EngineOptions};

use crate::cmd::common::{apply_priority, Priority};
use crate::error::{CliError, CliResult};
use crate::png;

/// Frame size of a single-file scene when `--width`/`--height` are not given.
const DEFAULT_SIZE: (u32, u32) = (1280, 720);
/// Upper bound on `settle` steps; each sleeps about a millisecond.
const SETTLE_STEPS: u32 = 2_000_000;

/// Arguments of `pck render`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// A scene file, a 3D file, or a `proc:<name>?key=value&...` generator spec.
    pub input: String,
    /// Output PNG (8-bit RGBA).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Frame width in pixels (default: the scene's, or 1280 for a single 3D file).
    #[arg(long)]
    pub width: Option<u32>,
    /// Frame height in pixels (default: the scene's, or 720 for a single 3D file).
    #[arg(long)]
    pub height: Option<u32>,
    /// Engine steps taken before the frame is rendered.
    #[arg(long, default_value_t = 0)]
    pub steps: u32,
    /// Seconds per step.
    #[arg(long, default_value_t = 1.0 / 120.0)]
    pub dt: f32,
    /// Write a frame sequence `frame_00000.png`, ... into this directory. Sequences are offline:
    /// not paced by `render.max_fps`, and every step waits for background work (imports, bakes,
    /// morph transports) so output depends only on the scene and the step count.
    #[arg(long, requires = "frames")]
    pub sequence: Option<PathBuf>,
    /// Number of frames of `--sequence`.
    #[arg(long, requires = "sequence")]
    pub frames: Option<u32>,
    /// Also write the depth buffer as an 8-bit grey PNG.
    #[arg(long)]
    pub depth_out: Option<PathBuf>,
    /// Priority class of this process while it renders.
    #[arg(long, value_enum, default_value_t = Priority::High)]
    pub priority: Priority,
    /// Print the engine counters of the rendered frame.
    #[arg(long)]
    pub stats: bool,
}

/// True when `input` is read as a scene file: not a `proc:` spec and not a file with the
/// extension of a registered importer.
pub fn is_scene_input(input: &str) -> bool {
    let extension = Path::new(input)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    !input.starts_with("proc:")
        && !Registry::with_defaults()
            .import_extensions()
            .contains(&extension.as_str())
}

/// Opens an engine for `input`: a scene file loads as such; a 3D file or `proc:` spec becomes a
/// one-object scene with a camera fitted to its bounds and default render settings.
///
/// `width` and `height` override the scene's frame size when given.
pub fn open_engine(
    input: &str,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Engine, CliError> {
    let registry = Registry::with_defaults();
    let is_proc = input.starts_with("proc:");
    if !is_proc {
        std::fs::metadata(input).map_err(|source| CliError::File {
            path: input.to_string(),
            source,
        })?;
    }
    let is_model = !is_scene_input(input);
    let options = EngineOptions::default();
    let mut engine = if is_model {
        let scene = single_object_scene(&registry, input, width, height)?;
        let ctx = GpuContext::new_blocking(&options.context).map_err(EngineError::from)?;
        Engine::new(ctx, scene, options)?
    } else {
        let mut engine = Engine::from_file(Path::new(input), options)?;
        if width.is_some() || height.is_some() {
            let current = &engine.scene().render;
            let render = RenderDesc {
                width: width.unwrap_or(current.width),
                height: height.unwrap_or(current.height),
                ..current.clone()
            };
            engine.set_render(render)?;
        }
        engine
    };
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job(format!(
            "{input}: import and bake did not finish within {SETTLE_STEPS} steps"
        ))
        .into());
    }
    Ok(engine)
}

fn single_object_scene(
    registry: &Registry,
    input: &str,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<SceneDesc, CliError> {
    let asset = registry
        .import_uri(input, &ImportOptions::default())
        .map_err(EngineError::from)?;
    let bounds = asset.bounds();
    if bounds.min.iter().zip(&bounds.max).any(|(lo, hi)| lo > hi) {
        return Err(CliError::Usage(format!(
            "{input}: the file has no geometry"
        )));
    }
    let source = match input.strip_prefix("proc:") {
        Some(spec) => AssetDesc {
            proc: Some(spec.to_string()),
            ..AssetDesc::default()
        },
        None => AssetDesc {
            path: Some(input.to_string()),
            ..AssetDesc::default()
        },
    };
    let mut scene = SceneDesc {
        camera: fit_camera(bounds.min, bounds.max, 30.0, 20.0, 45.0, 0.8),
        render: RenderDesc {
            width: width.unwrap_or(DEFAULT_SIZE.0),
            height: height.unwrap_or(DEFAULT_SIZE.1),
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    scene.assets.insert("model".to_string(), source);
    scene.objects.push(ObjectDesc {
        name: "model".to_string(),
        source: "model".to_string(),
        ..ObjectDesc::default()
    });
    Ok(scene)
}

fn frame_size(engine: &Engine) -> (u32, u32) {
    let r = &engine.scene().render;
    (r.width, r.height)
}

fn write_color(engine: &Engine, path: &Path) -> CliResult {
    let (w, h) = frame_size(engine);
    let pixels = engine.read_pixels()?;
    png::write_rgba(path, w, h, &pixels)
}

fn print_stats(engine: &mut Engine) -> CliResult {
    let s = engine.stats()?;
    println!("logical points (addressable): {}", s.logical_points);
    println!("resident prims (stored): {}", s.resident_prims);
    println!("samples issued (this frame): {}", s.samples_issued);
    println!("objects: {}", s.objects);
    println!("visible objects: {}", s.visible_objects);
    println!("groups: {} (jit {})", s.groups, s.jit_groups);
    Ok(())
}

/// One offline step of `dt` seconds followed by zero-time steps until no background work
/// (jobs, uploads, JIT compiles) is outstanding, so output depends only on the scene and the
/// step count, never on machine load. (A morph waiting for its transport stalls the script
/// timeline, so the wait must happen before the next `dt` is simulated.)
fn offline_step(engine: &mut Engine, dt: f32) -> CliResult {
    engine.step(dt)?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job(format!(
            "background work (import, bake, transport or shader compile) did not finish within {SETTLE_STEPS} steps"
        ))
        .into());
    }
    Ok(())
}

/// Runs `pck render`.
pub fn run(args: Args) -> CliResult {
    if args.out.is_none() && args.sequence.is_none() {
        return Err(CliError::Usage(
            "give --out image.png and/or --sequence DIR --frames N".into(),
        ));
    }
    apply_priority(args.priority);
    let mut engine = open_engine(&args.input, args.width, args.height)?;
    for _ in 0..args.steps {
        offline_step(&mut engine, args.dt)?;
    }
    if let (Some(dir), Some(frames)) = (&args.sequence, args.frames) {
        for index in 0..frames {
            offline_step(&mut engine, args.dt)?;
            engine.render()?;
            write_color(&engine, &dir.join(format!("frame_{index:05}.png")))?;
        }
    } else {
        engine.render()?;
    }
    if let Some(out) = &args.out {
        write_color(&engine, out)?;
        println!("wrote {}", out.display());
    }
    if let Some(path) = &args.depth_out {
        let (w, h) = frame_size(&engine);
        png::write_depth(path, w, h, &engine.read_depth()?)?;
        println!("wrote {}", path.display());
    }
    if args.stats {
        print_stats(&mut engine)?;
    }
    Ok(())
}
