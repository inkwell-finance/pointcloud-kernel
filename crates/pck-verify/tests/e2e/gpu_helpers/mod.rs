//! GPU-oriented E2E helper builders and quantitative verification utilities.
#![allow(dead_code, unused_imports)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod probe;
mod render;

pub(crate) use probe::{
    compare_cpu_ref_and_gpu_probe, probe_script_with_cpu_parity, read_engine_words,
    render_legacy_kernel_triangle, render_single_mesh_and_check_oracle,
    verify_synthetic_oob_lod_clamped,
};
pub(crate) use render::{
    assert_profiler_timings, fresh_progressive_frame, render_srgb_pair_center_code,
    verify_hq_high_overlap_green_no_wrap, verify_midgray_bloom_border,
    verify_profiler_and_bloom_border, verify_static_accum_resets_all_triggers,
};
