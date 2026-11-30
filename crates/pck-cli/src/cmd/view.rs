//! `pck view`: open a window presenting the engine output.

use pck_engine::scene::RenderDesc;

use crate::cmd::common::{apply_priority, Priority};
use crate::cmd::render::{is_scene_input, open_engine};
use crate::error::CliResult;
use crate::view;

/// Window size of a single 3D file when `--width`/`--height` are not given.
const DEFAULT_SIZE: (u32, u32) = (1280, 720);

/// Controls listed by `pck view --help`.
const CONTROLS: &str = "\
Controls:
  left-drag empty space   orbit            wheel        dolly
  left-click an object    pick it (name in the title) and raise script signal click_<name>
  left-drag an object     move it in the camera-facing plane (position wins while dragged)
  Space  pause/resume     1 fast mode      2 high-quality mode
  R      reset camera     Esc quit
  3..9, 0, F1..F12        raise script signal key_3 ... key_9, key_0, key_f1 ... key_f12
  drop a 3D file          import it in the background and add it in front of the camera

Live reload: when the scene file (or a script_file it references) changes on disk, the scripts
of the objects whose text changed are replaced (transform, morph state and assets are kept).
Compile errors are printed and the old script keeps running; changes to anything but script
text are reported as 'restart to apply' and ignored.";

/// Arguments of `pck view`.
#[derive(Clone, Debug, clap::Args)]
#[command(after_help = CONTROLS)]
pub struct Args {
    /// A scene file, a 3D file, or a `proc:<name>?key=value&...` generator spec.
    pub input: String,
    /// Frame and window width in pixels.
    #[arg(long)]
    pub width: Option<u32>,
    /// Frame and window height in pixels.
    #[arg(long)]
    pub height: Option<u32>,
    /// Exit successfully after this many presented frames.
    #[arg(long)]
    pub frames: Option<u32>,
    /// Frames started per second on an even grid; 0 free-runs (default: the scene's `render.max_fps`).
    #[arg(long)]
    pub max_fps: Option<f32>,
    /// Priority class of this process while it renders.
    #[arg(long, value_enum, default_value_t = Priority::High)]
    pub priority: Priority,
}

/// Runs `pck view`.
pub fn run(args: Args) -> CliResult {
    apply_priority(args.priority);
    let mut engine = open_engine(
        &args.input,
        args.width.or(Some(DEFAULT_SIZE.0)),
        args.height.or(Some(DEFAULT_SIZE.1)),
    )?;
    if let Some(max_fps) = args.max_fps {
        let render = RenderDesc {
            max_fps,
            ..engine.scene().render.clone()
        };
        engine.set_render(render)?;
    }
    let watched = is_scene_input(&args.input).then(|| std::path::PathBuf::from(&args.input));
    view::run(engine, args.frames, watched)
}
