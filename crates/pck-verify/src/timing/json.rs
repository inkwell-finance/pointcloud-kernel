//! JSON form of timed runs, raw intervals included.

use serde_json::json;

use super::RunTiming;

/// The runs as JSON, raw intervals included.
pub fn runs_json(runs: &[RunTiming]) -> serde_json::Value {
    let list: Vec<serde_json::Value> = runs
        .iter()
        .map(|r| {
            let stages: serde_json::Map<String, serde_json::Value> = r
                .stages_ms
                .iter()
                .map(|(n, d)| (n.clone(), d.json()))
                .collect();
            json!({
                "frames": r.frames,
                "wall_seconds": r.wall_seconds,
                "fps": r.fps,
                "completion_ms": r.completion_ms.json(),
                "gpu_frame_ms": r.gpu_frame_ms.json(),
                "gpu_raster_ms": r.gpu_raster_ms.json(),
                "cpu_frame_ms": r.cpu_frame_ms.json(),
                "cpu_step_ms": r.cpu_step_ms.json(),
                "cpu_render_ms": r.cpu_render_ms.json(),
                "pacing_interval_ms": r.pacing_interval_ms,
                "paced_sleep_ms": r.paced_sleep_ms.json(),
                "pacing_multiple_p50": r.pacing_multiple_p50,
                "pacing_multiple_max": r.pacing_multiple_max,
                "stages_ms": stages,
                "gpu_timed_frames": r.gpu_timed_frames,
                "profiler_dropped": r.profiler_dropped,
                "gpu_clock_start_mhz": r.gpu_clock_start_mhz,
                "gpu_clock_end_mhz": r.gpu_clock_end_mhz,
                "gpu_pstate_start": r.gpu_pstate_start,
                "gpu_pstate_end": r.gpu_pstate_end,
                "other_gpu_util_mean_percent": r.other_gpu_util_mean,
                "other_gpu_util_max_percent": r.other_gpu_util_max,
                "priority_class": r.priority_class,
                "disturbed": r.disturbed,
                "disturbed_reason": r.disturbed_reason,
                "gpu_raster_sum_ms": r.gpu_raster_ms.mean * r.gpu_raster_ms.n as f64,
                "j_p99_over_p50": if r.completion_ms.p50 > 0.0 { r.completion_ms.p99 / r.completion_ms.p50 } else { f64::INFINITY },
                "script_phase_bits": r.script_phase.map(|(t, m)| json!({"local_time_f64_bits": t, "morph_t_f32_bits": m})),
                "gpu_clock_command_max_mhz": r.gpu_clock_command_max_mhz,
                "idle_before_warmup_ms": r.idle_before_warmup_ms,
                "warmup_frames_used": r.warmup_frames_used,
                "warmup_seconds": r.warmup_seconds,
                "warmup_stable": r.warmup_stable,
                "warmup_ended_by": r.warmup_ended_by,
                "warmup_clock_known": r.warmup_clock_known,
                "warmup_last_p50_ms": r.warmup_last_p50_ms,
                "timestamp_period_ns": r.timestamp_period_ns,
                "raw_completion_ms": r.raw_completion_ms,
                "raw_gpu_frame_ms": r.raw_gpu_frame_ms,
                "raw_cpu_frame_ms": r.raw_cpu_frame_ms,
            })
        })
        .collect();
    serde_json::Value::Array(list)
}
