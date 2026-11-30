//! The interactive viewer: a winit window presenting the engine output.
//!
//! The window surface is created on the engine's own instance and device, so frames never leave
//! the GPU: each redraw steps and renders the engine, then blits its output texture.

mod app;
mod blit;
mod input;
mod orbit;
mod reload;

use pck_engine::Engine;
use winit::event_loop::{ControlFlow, EventLoop};

use crate::error::{CliError, CliResult};

/// Runs the viewer until the window closes, Esc is pressed, or `frames` frames were presented.
/// When `scene` is given, that scene file and its scripts are watched for live script reload.
pub fn run(engine: Engine, frames: Option<u32>, scene: Option<std::path::PathBuf>) -> CliResult {
    let event_loop = EventLoop::new().map_err(|e| CliError::Window(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let reloader = scene.and_then(|path| match reload::Reloader::new(&path) {
        Ok(r) => Some(r),
        Err(e) => {
            eprintln!("warning: live reload disabled: {}: {e}", path.display());
            None
        }
    });
    let mut app = app::App::new(engine, frames, reloader);
    event_loop
        .run_app(&mut app)
        .map_err(|e| CliError::Window(e.to_string()))?;
    app.into_result()
}
