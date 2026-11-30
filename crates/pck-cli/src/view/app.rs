//! The winit application: window and surface setup, input handling and the per-frame loop.

use std::sync::Arc;
use std::time::{Duration, Instant};

use pck_engine::camera::Camera;
use pck_engine::pace::Cadence;
use pck_engine::scene::ModeDesc;
use pck_engine::Engine;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use super::blit::Blit;
use super::input::{key_signal, Interaction};
use super::orbit::Orbit;
use super::reload::Reloader;
use crate::error::{CliError, CliResult};

/// Longest `dt` handed to the engine, so a stall does not make scripts jump.
const MAX_DT: f32 = 0.1;
/// Interval between window title refreshes.
const TITLE_INTERVAL: Duration = Duration::from_millis(500);
/// Pixels of wheel scrolling that count as one line.
const PIXELS_PER_LINE: f64 = 40.0;

/// Window, surface and blit pipeline, created once the event loop is running.
struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    blit: Blit,
}

impl Gfx {
    fn new(event_loop: &ActiveEventLoop, engine: &Engine) -> Result<Self, CliError> {
        let render = &engine.scene().render;
        let attributes = Window::default_attributes()
            .with_title("pck")
            .with_inner_size(PhysicalSize::new(render.width, render.height))
            .with_resizable(false);
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|e| CliError::Window(e.to_string()))?,
        );
        let ctx = engine.ctx();
        let surface = ctx
            .instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| CliError::Window(e.to_string()))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&ctx.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| {
                CliError::Window("the engine's adapter cannot present to this window".into())
            })?;
        // The engine output is already display-encoded, so prefer a non-sRGB swapchain format.
        let caps = surface.get_capabilities(&ctx.adapter);
        if let Some(format) = caps.formats.iter().copied().find(|f| !f.is_srgb()) {
            config.format = format;
        }
        surface.configure(&ctx.device, &config);
        let blit = Blit::new(&ctx.device, config.format);
        Ok(Self {
            window,
            surface,
            config,
            blit,
        })
    }
}

/// Counters over the title refresh interval.
struct Meter {
    since: Instant,
    frames: u32,
    first: bool,
}

/// The viewer state.
pub struct App {
    engine: Engine,
    cadence: Cadence,
    orbit: Orbit,
    gfx: Option<Gfx>,
    paused: bool,
    frame_limit: Option<u32>,
    presented: u32,
    last_frame: Instant,
    meter: Meter,
    drag_from: Option<(f64, f64)>,
    cursor: (f64, f64),
    interaction: Interaction,
    reloader: Option<Reloader>,
    title_stats: String,
    error: Option<CliError>,
}

impl App {
    /// A viewer for `engine` that exits after `frame_limit` presented frames, if given.
    pub fn new(engine: Engine, frame_limit: Option<u32>, reloader: Option<Reloader>) -> Self {
        let camera: Camera = *engine.camera();
        let now = Instant::now();
        Self {
            cadence: Cadence::new(engine.scene().render.max_fps),
            engine,
            orbit: Orbit::new(camera),
            gfx: None,
            paused: false,
            frame_limit,
            presented: 0,
            last_frame: now,
            meter: Meter {
                since: now,
                frames: 0,
                first: true,
            },
            drag_from: None,
            cursor: (0.0, 0.0),
            interaction: Interaction::default(),
            reloader,
            title_stats: String::new(),
            error: None,
        }
    }

    /// The error that stopped the viewer, if any.
    pub fn into_result(self) -> CliResult {
        match self.error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: impl Into<CliError>) {
        self.error.get_or_insert(error.into());
        event_loop.exit();
    }

    fn set_mode(&mut self, mode: ModeDesc) -> CliResult {
        let render = pck_engine::scene::RenderDesc {
            mode,
            ..self.engine.scene().render.clone()
        };
        self.engine.set_render(render)?;
        Ok(())
    }

    fn key(&mut self, code: KeyCode) -> Result<bool, CliError> {
        match code {
            KeyCode::Escape => return Ok(true),
            KeyCode::Space => self.paused = !self.paused,
            KeyCode::Digit1 => self.set_mode(ModeDesc::Fast)?,
            KeyCode::Digit2 => self.set_mode(ModeDesc::Hq)?,
            KeyCode::KeyR => {
                self.orbit.reset();
                self.engine.set_camera(self.orbit.camera());
            }
            other => {
                if let Some(signal) = key_signal(other) {
                    self.engine.raise_signal(signal);
                }
            }
        }
        Ok(false)
    }

    fn window_size(&self) -> (u32, u32) {
        self.gfx.as_ref().map_or((1, 1), |g| {
            let s = g.window.inner_size();
            (s.width, s.height)
        })
    }

    fn button(&mut self, state: ElementState) {
        if state == ElementState::Pressed {
            let window = self.window_size();
            let on_object = self
                .interaction
                .press(&mut self.engine, self.cursor, window);
            self.drag_from = (!on_object).then_some(self.cursor);
            self.apply_title();
        } else {
            self.drag_from = None;
            self.interaction.release(&mut self.engine);
        }
    }

    fn dropped(&mut self, path: &std::path::Path) {
        match self.engine.spawn_dropped(&path.to_string_lossy()) {
            Ok(name) => eprintln!("dropped {}: importing as `{name}`", path.display()),
            Err(e) => eprintln!("error: dropped {}: {e}", path.display()),
        }
    }

    fn cursor_moved(&mut self, x: f64, y: f64) {
        let window = self.window_size();
        self.interaction.motion(&mut self.engine, (x, y), window);
        if let Some((fx, fy)) = self.drag_from {
            self.orbit.rotate((x - fx) as f32, (y - fy) as f32);
            self.engine.set_camera(self.orbit.camera());
            self.drag_from = Some((x, y));
        }
        self.cursor = (x, y);
    }

    fn wheel(&mut self, delta: MouseScrollDelta) {
        let lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => f64::from(y),
            MouseScrollDelta::PixelDelta(p) => p.y / PIXELS_PER_LINE,
        };
        self.orbit.dolly(lines as f32);
        self.engine.set_camera(self.orbit.camera());
    }

    /// One frame: step, render, blit, present. Returns whether the viewer should exit.
    fn redraw(&mut self) -> Result<bool, CliError> {
        // Poll control flow: the cadence sleeps to the next grid point here, so the grid logic
        // lives only in `Cadence`.
        self.cadence.wait();
        if let Some(reloader) = &mut self.reloader {
            reloader.poll(&mut self.engine);
        }
        let now = Instant::now();
        let dt = if self.paused {
            0.0
        } else {
            now.duration_since(self.last_frame)
                .as_secs_f32()
                .min(MAX_DT)
        };
        self.last_frame = now;
        match self.engine.step(dt) {
            Ok(_) => {}
            // A dropped file that fails to import is reported, never fatal.
            Err(e) if e.to_string().contains("dropped_") => eprintln!("error: {e}"),
            Err(e) => return Err(e.into()),
        }
        self.interaction.enforce(&mut self.engine);
        self.engine.render()?;
        let Some(gfx) = &mut self.gfx else {
            return Ok(false);
        };
        let ctx = self.engine.ctx();
        let frame = match gfx.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gfx.surface.configure(&ctx.device, &gfx.config);
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(CliError::Window("surface validation error".into()));
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        gfx.blit.draw(
            &ctx.device,
            &ctx.queue,
            self.engine.kernel().output_texture(),
            &view,
        );
        ctx.queue.present(frame);
        self.presented += 1;
        self.meter.frames += 1;
        self.refresh_title()?;
        Ok(self.frame_limit.is_some_and(|n| self.presented >= n))
    }

    fn refresh_title(&mut self) -> Result<(), CliError> {
        let elapsed = self.meter.since.elapsed();
        if !self.meter.first && elapsed < TITLE_INTERVAL {
            return Ok(());
        }
        let fps = f64::from(self.meter.frames) / elapsed.as_secs_f64().max(1e-9);
        self.meter = Meter {
            since: Instant::now(),
            frames: 0,
            first: false,
        };
        let s = self.engine.stats()?;
        self.title_stats = format!(
            "pck | {fps:.1} fps | logical {} | resident {} | sampled {}",
            s.logical_points, s.resident_prims, s.samples_issued
        );
        self.apply_title();
        Ok(())
    }

    fn apply_title(&self) {
        let Some(gfx) = &self.gfx else {
            return;
        };
        let title = match self.interaction.picked() {
            Some(name) => format!("{} | picked {name}", self.title_stats),
            None => self.title_stats.clone(),
        };
        gfx.window
            .set_title(if title.is_empty() { "pck" } else { &title });
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match Gfx::new(event_loop, &self.engine) {
            Ok(gfx) => {
                gfx.window.request_redraw();
                self.gfx = Some(gfx);
                self.last_frame = Instant::now();
                self.cadence.reset();
            }
            Err(e) => self.fail(event_loop, e),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match self.key(code) {
                        Ok(true) => event_loop.exit(),
                        Ok(false) => {}
                        Err(e) => self.fail(event_loop, e),
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.button(state);
            }
            WindowEvent::CursorMoved { position, .. } => self.cursor_moved(position.x, position.y),
            WindowEvent::MouseWheel { delta, .. } => self.wheel(delta),
            WindowEvent::DroppedFile(path) => self.dropped(&path),
            WindowEvent::RedrawRequested => match self.redraw() {
                Ok(true) => event_loop.exit(),
                Ok(false) => {}
                Err(e) => self.fail(event_loop, e),
            },
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gfx) = &self.gfx {
            gfx.window.request_redraw();
        }
    }
}
