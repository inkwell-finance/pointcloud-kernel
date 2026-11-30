//! C4: constant-pool program specialization against the generic GPU VM.
//!
//! Workload D(1000) at 1080p, hierarchy level [`LEVEL`]. Candidate: `ExecDesc::Jit`, where
//! scripts that differ only in literals share one specialized pipeline through `shape_hash`.
//! Baseline: `ExecDesc::Vm`, the generic interpreter running the same scripts and the same
//! per-object constant pools. Primary metric: GPU frame time p50 over 240 frames.

use std::collections::HashSet;

use super::common::{
    engine_for, first_is_candidate, input_hash, push_benefit, push_input_hash, Triple, RUNS,
};
use crate::suite::{Row, SuiteOptions, SuiteReport};
use crate::timing::{time_runs, TimingOptions};
use crate::workloads::{workload_d, Workload};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{ExecDesc, SceneDesc};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const OBJECTS: u32 = 1000;
/// Hierarchy level, the same as C3 (documented there).
const LEVEL: u32 = 2;
/// Frames of the timed run and of the warm-up (one 240-frame cycle).
const FRAMES: u32 = 240;
/// Steps taken before the equality guard renders and captures.
const GUARD_STEPS: u32 = 60;
/// PSNR between candidate and baseline images below which the guard fails (RUBRIC), in dB.
const GUARD_PSNR_DB: f64 = 48.0;
/// Stricter PSNR reported as margin only.
const STRICT_PSNR_DB: f64 = 60.0;
/// Largest fraction of captured samples allowed to land in another pixel.
const PIXEL_FRACTION_MAX: f64 = 1e-5;
/// Tolerance of captured point values between the two backends.
const VALUE_TOLERANCE: f64 = 1e-5;
const PSNR_CAP_DB: f64 = 200.0;

fn scene_with(workload: &Workload, exec: ExecDesc) -> SceneDesc {
    let mut scene = workload.scene.clone();
    scene.render.exec = exec;
    scene
}

fn timed_p50(engine: &mut Engine, dt: f32) -> Result<f64, EngineError> {
    let timing = TimingOptions {
        warmup_frames: FRAMES,
        runs: 1,
        min_frames: FRAMES,
        min_seconds: 0.0,
        cycle_frames: FRAMES,
        dt,
        max_outstanding: 2,
        // GPU frame time is the metric: run free of the frame cadence.
        max_fps: Some(0.0),
        stabilize_warmup: false,
    };
    let runs = time_runs(engine, &timing, &mut |_: &mut Engine, _: u32| Ok(()))?;
    runs.first()
        .map(|r| r.gpu_frame_ms.p50)
        .ok_or_else(|| EngineError::Config("C4: the timer returned no run".to_owned()))
}

/// Compares the two backends on identical state: captured samples and the final image.
fn guard(
    opts: &SuiteOptions,
    workload: &Workload,
    case: &str,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let dt = workload.scene.render.dt;
    let mut jit = engine_for(opts, scene_with(workload, ExecDesc::Jit))?;
    let mut vm = engine_for(opts, scene_with(workload, ExecDesc::Vm))?;
    for _ in 0..GUARD_STEPS {
        jit.step(dt)?;
        vm.step(dt)?;
    }
    jit.render()?;
    vm.render()?;
    let stats = jit.stats()?;
    report.push(Row::new(
        case,
        "candidate specialized groups (must be > 0)",
        f64::from(stats.jit_groups),
        1.0,
        crate::suite::Compare::AtLeast,
    ));
    let distinct_scripts: HashSet<&str> = workload
        .scene
        .objects
        .iter()
        .filter_map(|o| o.script.as_deref())
        .collect();
    let shapes = jit.objects().programs().len();
    report.push(Row::info(
        case,
        "distinct script source texts",
        distinct_scripts.len() as f64,
    ));
    report.push(Row::info(case, "distinct shape programs", shapes as f64));
    report.push(Row::new(
        case,
        "pipelines compiled (specialized groups)",
        f64::from(stats.jit_groups),
        shapes as f64,
        crate::suite::Compare::AtMost,
    ));
    let (a, b) = (jit.read_linear()?, vm.read_linear()?);
    let mse = a
        .iter()
        .zip(&b)
        .flat_map(|(p, q)| (0..3).map(move |i| f64::from(p[i] - q[i]).powi(2)))
        .sum::<f64>()
        / (3.0 * a.len().max(1) as f64);
    let psnr = if mse <= 0.0 {
        PSNR_CAP_DB
    } else {
        (-10.0 * mse.log10()).min(PSNR_CAP_DB)
    };
    report.push(Row::new(
        case,
        "PSNR of candidate image against baseline image dB",
        psnr,
        GUARD_PSNR_DB,
        crate::suite::Compare::AtLeast,
    ));
    report.push(Row::info(
        case,
        "PSNR >= 60 dB (stricter than required): margin dB",
        psnr - STRICT_PSNR_DB,
    ));
    let key = |r: &pck_gpu::passes::raster::CaptureRecord| (r.object, r.leaf, r.j);
    let (mut cj, mut cv) = (jit.capture()?, vm.capture()?);
    cj.sort_unstable_by_key(key);
    cv.sort_unstable_by_key(key);
    report.push(Row::info(
        case,
        "captured samples candidate",
        cj.len() as f64,
    ));
    report.push(Row::info(
        case,
        "captured samples baseline",
        cv.len() as f64,
    ));
    // Join the two captures by address (object, leaf, j).
    let (mut i, mut k) = (0usize, 0usize);
    let (mut address_diff, mut depth_diff, mut pixel_diff, mut joined) =
        (0usize, 0usize, 0usize, 0usize);
    while i < cj.len() && k < cv.len() {
        let (p, q) = (&cj[i], &cv[k]);
        match key(p).cmp(&key(q)) {
            std::cmp::Ordering::Less => {
                address_diff += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                address_diff += 1;
                k += 1;
            }
            std::cmp::Ordering::Equal => {
                joined += 1;
                let (dp, dq) = (
                    f64::from(f32::from_bits(p.depth_bits)),
                    f64::from(f32::from_bits(q.depth_bits)),
                );
                depth_diff += usize::from((dp - dq).abs() > VALUE_TOLERANCE * dq.abs().max(1e-30));
                pixel_diff += usize::from(p.pix != q.pix);
                i += 1;
                k += 1;
            }
        }
    }
    address_diff += (cj.len() - i) + (cv.len() - k);
    report.push(Row::new(
        case,
        "captured samples whose address (object, leaf, j) differs",
        address_diff as f64,
        0.0,
        crate::suite::Compare::Exactly,
    ));
    report.push(Row::new(
        case,
        "captured samples whose depth differs by more than 1e-5 relative",
        depth_diff as f64,
        0.0,
        crate::suite::Compare::Exactly,
    ));
    report.push(Row::info(
        case,
        "captured samples landing in a different pixel (count)",
        pixel_diff as f64,
    ));
    report.push(Row::new(
        case,
        "captured samples landing in a different pixel (fraction)",
        pixel_diff as f64 / joined.max(1) as f64,
        PIXEL_FRACTION_MAX,
        crate::suite::Compare::AtMost,
    ));
    Ok(())
}

/// Runs C4 (skipped by `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let workload = workload_d(
        &opts.out_dir.join("ablation_c4"),
        OBJECTS,
        WIDTH,
        HEIGHT,
        LEVEL,
    )?;
    let case = "C4 D1000 1080p level 2";
    let dt = workload.scene.render.dt;
    let mut jit = engine_for(opts, scene_with(&workload, ExecDesc::Jit))?;
    let mut vm = engine_for(opts, scene_with(&workload, ExecDesc::Vm))?;
    push_input_hash(report, case, input_hash(jit.scene(), &workload.files, "")?);
    let (mut cand, mut base): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
    for run in 0..RUNS {
        if first_is_candidate(run) {
            cand[run] = timed_p50(&mut jit, dt)?;
            base[run] = timed_p50(&mut vm, dt)?;
        } else {
            base[run] = timed_p50(&mut vm, dt)?;
            cand[run] = timed_p50(&mut jit, dt)?;
        }
    }
    push_benefit(report, case, "GPU frame time p50 ms", &cand, &base);
    drop((jit, vm));
    guard(opts, &workload, case, report)
}
