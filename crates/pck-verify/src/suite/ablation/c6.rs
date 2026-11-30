//! C6: leaf-coherent tile enumeration against consecutive-ordinal work items.
//!
//! Workload R at the recipe (gated at 3840x2160, information at 1920x1080) (`P = 19`, level 8, `B = W x H`, JIT). Candidate
//! `EnumerationDesc::Leaf`, baseline `EnumerationDesc::Ordinal`. The sample set is the same
//! ordinals `k < m` in both modes, so images and issued samples must be identical.

use glam::Vec3;

use super::common::{
    engine_for, first_is_candidate, input_hash, push_benefit, push_benefit_info, push_input_hash,
    Triple, RUNS,
};
use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use crate::timing::{time_runs, TimingOptions};
use crate::workloads::workload_r;
use pck_engine::camera::Camera;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{EnumerationDesc, ExecDesc, RenderDesc};

/// Resolutions measured: 1080p and 2160p.
const SIZES: [(u32, u32); 2] = [(1920, 1080), (3840, 2160)];
/// Frames per timed run (a multiple of the 240-frame cycle) and of warm-up.
const FRAMES: u32 = 1440;
const WARMUP: u32 = 240;
/// Frames of the camera perturbation period and its amplitude (seed-29 repeat).
const PERTURB_PERIOD: f32 = 120.0;
const PERTURB_AMPLITUDE: f32 = 0.1;
/// Steps between the three guard frames.
const GUARD_STEPS: u32 = 50;

fn render_for(
    base: &RenderDesc,
    (w, h): (u32, u32),
    mode: EnumerationDesc,
    seed: u32,
) -> RenderDesc {
    RenderDesc {
        width: w,
        height: h,
        sample_budget: Some(u64::from(w) * u64::from(h)),
        enumeration: mode,
        exec: ExecDesc::Jit,
        seed,
        ..base.clone()
    }
}

fn timed_p50(engine: &mut Engine, dt: f32, origin: Option<Camera>) -> Result<f64, EngineError> {
    let timing = TimingOptions {
        warmup_frames: WARMUP,
        runs: 1,
        min_frames: FRAMES,
        min_seconds: 0.0,
        cycle_frames: 240,
        dt,
        max_outstanding: 2,
        // GPU frame time is the metric: run free of the frame cadence.
        max_fps: Some(0.0),
        stabilize_warmup: false,
    };
    let mut drive = |e: &mut Engine, f: u32| -> Result<(), EngineError> {
        if let Some(origin) = origin {
            let dx =
                PERTURB_AMPLITUDE * (std::f32::consts::TAU * (f as f32) / PERTURB_PERIOD).sin();
            let mut cam = origin;
            cam.eye += Vec3::X * dx;
            cam.target += Vec3::X * dx;
            e.set_camera(cam);
        }
        Ok(())
    };
    let runs = time_runs(engine, &timing, &mut drive)?;
    runs.first()
        .map(|r| r.gpu_frame_ms.p50)
        .ok_or_else(|| EngineError::Config("C6: the timer returned no run".to_owned()))
}

/// Resolved depth and colour bytes of both modes on identical state at three frames.
fn guard(
    engine: &mut Engine,
    base: &RenderDesc,
    case: &str,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let (mut differing, mut issued_gap) = (0usize, 0i64);
    for _ in 0..3 {
        for _ in 0..GUARD_STEPS {
            engine.step(base.dt)?;
        }
        let mut shots = Vec::new();
        for mode in [EnumerationDesc::Leaf, EnumerationDesc::Ordinal] {
            engine.set_render(render_for(base, SIZES[0], mode, base.seed))?;
            engine.render()?;
            let issued = i64::from(engine.stats()?.samples_issued);
            shots.push((
                engine.read_resolved_depth()?,
                engine.read_resolved_color()?,
                issued,
            ));
        }
        let (a, b) = (&shots[0], &shots[1]);
        differing +=
            a.0.iter()
                .zip(&b.0)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
        differing +=
            a.1.iter()
                .zip(&b.1)
                .filter(|(x, y)| x.map(f32::to_bits) != y.map(f32::to_bits))
                .count();
        issued_gap += (a.2 - b.2).abs();
    }
    report.push(Row::new(
        case,
        "guard resolved depth/colour values differing (3 frames)",
        differing as f64,
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        case,
        "guard issued samples difference (3 frames)",
        issued_gap as f64,
        0.0,
        Compare::Exactly,
    ));
    Ok(())
}

/// Runs C6 (skipped by `quick`). With seed 29 the render seed is 29 and the camera is
/// perturbed by `0.1 sin(2 pi f / 120)` in x.
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let workload = workload_r(
        &opts.out_dir.join("ablation_c6"),
        SIZES[0].0,
        SIZES[0].1,
        22,
    )?;
    let base = workload.scene.render.clone();
    let files = workload.files.clone();
    let mut engine = engine_for(opts, workload.scene)?;
    push_input_hash(
        report,
        "C6 R",
        input_hash(
            engine.scene(),
            &files,
            &format!("perturb={}", opts.seed != 17),
        )?,
    );
    let origin = (opts.seed != 17).then(|| *engine.camera());
    for size in SIZES {
        let case = format!("C6 R {}x{} JIT", size.0, size.1);
        let (mut cand, mut basev): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
        for run in 0..RUNS {
            let order = if first_is_candidate(run) {
                [EnumerationDesc::Leaf, EnumerationDesc::Ordinal]
            } else {
                [EnumerationDesc::Ordinal, EnumerationDesc::Leaf]
            };
            for mode in order {
                engine.set_render(render_for(&base, size, mode, opts.seed))?;
                let p50 = timed_p50(&mut engine, base.dt, origin)?;
                if mode == EnumerationDesc::Leaf {
                    cand[run] = p50;
                } else {
                    basev[run] = p50;
                }
            }
        }
        // 2160p (16 samples per leaf at the recipe) is the registered, gated case; at 1080p a
        // leaf gets 4 samples, the gain is within the noise of a 1.5 ms frame and is information.
        if size.1 >= 2160 {
            push_benefit(report, &case, "GPU frame time p50 ms", &cand, &basev);
        } else {
            push_benefit_info(report, &case, "GPU frame time p50 ms", &cand, &basev);
        }
    }
    let guard_base = RenderDesc {
        seed: opts.seed,
        ..base
    };
    guard(&mut engine, &guard_base, "C6 R 1920x1080 JIT", report)
}
