//! GPU-timestamped execution of one ceiling kernel.
//!
//! The timestamps wrap the compute pass only (the same scope as the product's raster stage);
//! the destination is cleared between repetitions outside the timed scope.

use pck_gpu::context::GpuContext;
use pck_gpu::GpuError;

use pck_engine::error::EngineError;

/// GPU time one run should cover, in seconds, when sizing the repetitions.
const TARGET_RUN_SECONDS: f64 = 0.05;
/// Fewest and most repetitions of one run (two timestamps each; a query set holds 4096).
const MIN_REPS: u32 = 4;
const MAX_REPS: u32 = 256;

/// One dispatch: pipeline, bind groups in group order, workgroup counts and the destination
/// that is cleared before every repetition.
pub(super) struct Job<'a> {
    /// The compute pipeline.
    pub pipeline: &'a wgpu::ComputePipeline,
    /// Bind groups, index = group number.
    pub groups: Vec<&'a wgpu::BindGroup>,
    /// Workgroup counts `(x, y)`.
    pub dims: (u32, u32),
    /// Destination buffer (needs `COPY_DST`).
    pub dest: &'a wgpu::Buffer,
}

impl Job<'_> {
    fn pass(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ceiling"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.pipeline);
        for (i, group) in self.groups.iter().enumerate() {
            pass.set_bind_group(u32::try_from(i).unwrap_or(u32::MAX), *group, &[]);
        }
        pass.dispatch_workgroups(self.dims.0, self.dims.1, 1);
    }

    /// Clears the destination and runs the pass once, untimed, waiting for completion.
    pub(super) fn run_untimed(&self, ctx: &GpuContext) -> Result<(), EngineError> {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ceiling untimed"),
            });
        encoder.clear_buffer(self.dest, 0, None);
        self.pass(&mut encoder);
        ctx.queue.submit(Some(encoder.finish()));
        wait(ctx)
    }
}

fn wait(ctx: &GpuContext) -> Result<(), EngineError> {
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| EngineError::Job(format!("device poll failed: {e}")))?;
    match ctx.take_device_error() {
        Some(m) => Err(EngineError::Gpu(GpuError::InvalidInput(m))),
        None => Ok(()),
    }
}

/// Median of `values` (mean of the two middle ones for an even count); NaN when empty.
pub(super) fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if !n.is_multiple_of(2) => v[n / 2],
        n => 0.5 * (v[n / 2 - 1] + v[n / 2]),
    }
}

/// Seconds of each of `reps` repetitions executed in one submission.
fn timed_pass(ctx: &GpuContext, job: &Job<'_>, reps: u32) -> Result<Vec<f64>, EngineError> {
    let count = reps * 2;
    let queries = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("ceiling timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count,
    });
    let bytes = u64::from(count) * 8;
    let resolve = ctx.create_buffer(
        "ceiling timestamp resolve",
        bytes,
        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
    )?;
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ceiling timed"),
        });
    for r in 0..reps {
        encoder.clear_buffer(job.dest, 0, None);
        encoder.write_timestamp(&queries, 2 * r);
        job.pass(&mut encoder);
        encoder.write_timestamp(&queries, 2 * r + 1);
    }
    encoder.resolve_query_set(&queries, 0..count, &resolve, 0);
    ctx.queue.submit(Some(encoder.finish()));
    wait(ctx)?;
    let raw = ctx.read_buffer(&resolve, 0, bytes)?;
    let period = f64::from(ctx.queue.get_timestamp_period());
    let ticks: Vec<u64> = raw
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect();
    Ok(ticks
        .chunks_exact(2)
        .map(|w| w[1].saturating_sub(w[0]) as f64 * period * 1e-9)
        .collect())
}

/// Raw timings of one kernel choice.
pub(super) struct Timed {
    /// Repetitions per run.
    pub reps: u32,
    /// Seconds of every repetition, one vector per run.
    pub runs: Vec<Vec<f64>>,
    /// Median over the runs of the per-run median pass seconds.
    pub median_seconds: f64,
}

/// Warms the kernel up, sizes the repetitions so a run covers about 50 ms of GPU time, then
/// times `runs` runs. Requires timestamp queries inside encoders.
pub(super) fn time_job(ctx: &GpuContext, job: &Job<'_>, runs: u32) -> Result<Timed, EngineError> {
    let wanted = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !ctx.device.features().contains(wanted) {
        return Err(EngineError::Config(
            "the device has no timestamp queries inside encoders; the ceilings cannot be timed"
                .into(),
        ));
    }
    let probe = timed_pass(ctx, job, 2)?;
    let estimate = median(&probe).max(1e-7);
    let reps = ((TARGET_RUN_SECONDS / estimate).ceil() as u32).clamp(MIN_REPS, MAX_REPS);
    let mut all = Vec::new();
    for _ in 0..runs.max(1) {
        all.push(timed_pass(ctx, job, reps)?);
    }
    let per_run: Vec<f64> = all.iter().map(|r| median(r)).collect();
    Ok(Timed {
        reps,
        median_seconds: median(&per_run),
        runs: all,
    })
}
