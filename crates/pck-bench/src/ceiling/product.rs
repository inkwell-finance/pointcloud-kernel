//! The product's own raster-stage throughput on a fixed frame: `T_j` and `T_v`.

use super::timing::median;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// Readback slots of the profiler ring while timing.
const RING_SLOTS: usize = 8;

/// GPU raster-stage times of repeated renders of one frame state.
pub(super) struct ProductTiming {
    /// Raster-stage milliseconds of every frame.
    pub raster_ms: Vec<f64>,
    /// Frames the profiler could not time.
    pub dropped: u64,
}

impl ProductTiming {
    /// Median raster-stage seconds per frame.
    pub(super) fn median_seconds(&self) -> f64 {
        median(&self.raster_ms) * 1e-3
    }
}

fn wait(engine: &Engine) -> Result<(), EngineError> {
    engine
        .ctx()
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| EngineError::Job(format!("device poll failed: {e}")))?;
    Ok(())
}

/// Renders the engine's current state `frames` times (no stepping, one frame at a time) with
/// the GPU timestamp profiler active and returns the raster-stage time of every frame.
///
/// # Errors
/// [`EngineError::Config`] when the device has no timestamp support or the profiler timed no
/// frame; any render or device error.
pub(super) fn time_product(engine: &mut Engine, frames: u32) -> Result<ProductTiming, EngineError> {
    {
        let (kernel, ctx) = engine.kernel_and_ctx();
        kernel.set_profiler_ring(ctx, RING_SLOTS);
        if !kernel.profiler().enabled() {
            return Err(EngineError::Config(
                "the device has no timestamp queries; the product cannot be timed".into(),
            ));
        }
        kernel.profiler().set_active(true);
    }
    let dropped0 = engine.kernel_mut().profiler().dropped();
    let mut raster_ms = Vec::new();
    engine.render()?;
    wait(engine)?;
    {
        let (kernel, ctx) = engine.kernel_and_ctx();
        kernel.profiler().drain(ctx);
    }
    for _ in 0..frames {
        engine.render()?;
        wait(engine)?;
        let (kernel, ctx) = engine.kernel_and_ctx();
        raster_ms.extend(kernel.profiler().drain(ctx).iter().map(|t| t.raster_ms));
    }
    let dropped = engine.kernel_mut().profiler().dropped() - dropped0;
    engine.kernel_mut().profiler().set_active(false);
    if raster_ms.is_empty() {
        return Err(EngineError::Config(
            "the profiler timed no frame of the product".into(),
        ));
    }
    Ok(ProductTiming { raster_ms, dropped })
}
