//! The worst run of a set of timed runs, per metric.

use super::{Dist, RunTiming};

/// Per metric the worst run: lowest fps, highest mean/p50/p90/p99/max of every distribution.
pub fn worst(runs: &[RunTiming]) -> RunTiming {
    let Some(slowest) = runs.iter().min_by(|a, b| a.fps.total_cmp(&b.fps)) else {
        return RunTiming::default();
    };
    let pick = |f: fn(&RunTiming) -> &Dist| {
        let all: Vec<&Dist> = runs.iter().map(f).collect();
        Dist::worst_of(&all)
    };
    let stages_ms = slowest
        .stages_ms
        .iter()
        .map(|(name, _)| {
            let all: Vec<&Dist> = runs
                .iter()
                .flat_map(|r| {
                    r.stages_ms
                        .iter()
                        .filter(|(n, _)| n == name)
                        .map(|(_, d)| d)
                })
                .collect();
            (name.clone(), Dist::worst_of(&all))
        })
        .collect();
    RunTiming {
        completion_ms: pick(|r| &r.completion_ms),
        gpu_frame_ms: pick(|r| &r.gpu_frame_ms),
        gpu_raster_ms: pick(|r| &r.gpu_raster_ms),
        cpu_frame_ms: pick(|r| &r.cpu_frame_ms),
        cpu_step_ms: pick(|r| &r.cpu_step_ms),
        cpu_render_ms: pick(|r| &r.cpu_render_ms),
        paced_sleep_ms: pick(|r| &r.paced_sleep_ms),
        pacing_multiple_p50: runs
            .iter()
            .map(|r| r.pacing_multiple_p50)
            .max()
            .unwrap_or(0),
        pacing_multiple_max: runs
            .iter()
            .map(|r| r.pacing_multiple_max)
            .max()
            .unwrap_or(0),
        stages_ms,
        gpu_timed_frames: runs.iter().map(|r| r.gpu_timed_frames).min().unwrap_or(0),
        profiler_dropped: runs.iter().map(|r| r.profiler_dropped).max().unwrap_or(0),
        other_gpu_util_mean: runs
            .iter()
            .filter_map(|r| r.other_gpu_util_mean)
            .reduce(f64::max),
        other_gpu_util_max: runs
            .iter()
            .filter_map(|r| r.other_gpu_util_max)
            .reduce(f64::max),
        disturbed: runs.iter().any(|r| r.disturbed),
        disturbed_reason: runs
            .iter()
            .filter(|r| r.disturbed)
            .map(|r| r.disturbed_reason.clone())
            .collect::<Vec<_>>()
            .join(" | "),
        ..slowest.clone()
    }
}
