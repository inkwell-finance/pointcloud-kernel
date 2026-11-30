//! Independent throughput ceilings of workload R (`docs/RUBRIC.md` section 3, "Ceilings, not
//! vendor FLOPS").
//!
//! Two kernels live outside the product's shader composer and instruction set, as plain
//! hand-written WGSL files of `src/ceiling/`:
//!
//! * `atomic`: a raw `atomicMax` into a destination with the layout of the product's FAST target,
//!   fed by precomputed `(pixel, depth key, colour)` descriptors of the frame's valid samples;
//! * `direct` (`C`): a straight-line kernel that consumes the work items the product's budget
//!   pass wrote for that frame and both uploaded atlases, and evaluates every sample itself
//!   (ordinal selection, seed, fragment search, barycentric samples of A and B, correspondence,
//!   the fixed R morph algebra, shade, projection, depth/colour atomic).
//!
//! The direct kernel keeps the product's tiling (one invocation per lane of a work item, 16
//! steps per lane, one leaf fetch per lane) and sweeps the workgroup size 64/128/256; the atomic
//! kernel sweeps workgroup sizes and 4/8/16 steps per invocation. Both are timed with
//! GPU timestamps around the compute pass only, and validated untimed against the product's own
//! destination for the same frame.

mod cells;
mod frame;
mod join;
mod kernels;
mod product;
mod timing;

use pck_core::abi::{SAMPLES_PER_THREAD, WORKGROUP_SIZE};
use pck_gpu::context::GpuContext;
use serde_json::json;

use cells::{best, image_rows, read_u64, sample_rows, Cell, Sweep};
use kernels::{build_descriptors, Kernels, LANE_COUNTS, WORKGROUP_SIZES};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{ExecDesc, RenderDesc};
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::workloads::workload_r;

/// Frames of the product timing (`T_j`, `T_v`).
const PRODUCT_FRAMES: u32 = 120;
/// Settle steps before measuring.
const SETTLE_STEPS: u32 = 2_000_000;

/// The reviewer's round-1 independent ceiling on the reference device, samples per second.
const REVIEWER_R1_CEILING: f64 = 4.29489e9;

/// RUBRIC.md line 67: `C` is the largest of the best eligible direct-kernel throughput, the
/// validated production JIT throughput and an optional prior same-device ceiling.
pub fn choose_ceiling(c_direct: f64, t_j: f64, prior: Option<f64>) -> f64 {
    let c = c_direct.max(t_j);
    prior.filter(|p| p.is_finite()).map_or(c, |p| c.max(p))
}

/// Inputs of the ceiling measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CeilingArgs {
    /// Points per atom exponent of workload R (22 for the reference run).
    pub q: u32,
    /// Frame of the 240-frame R cycle whose work is used.
    pub frame: u32,
    /// Timed runs per kernel choice.
    pub repeats: u32,
    /// Prior same-device same-workload ceiling in samples per second, if one is supplied.
    pub prior_ceiling: Option<f64>,
}

impl Default for CeilingArgs {
    fn default() -> Self {
        Self {
            q: 22,
            frame: 60,
            repeats: 3,
            prior_ceiling: None,
        }
    }
}

/// The two ceilings of one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ceilings {
    /// Best median throughput of the raw `atomicMax` kernel, samples per second.
    pub atomic_per_s: f64,
    /// Best median throughput of the direct kernel `C`, valid samples per second.
    pub direct_per_s: f64,
    /// Workgroup size of the best direct variant.
    pub best_workgroup: u32,
    /// Samples per invocation of the best direct variant.
    pub best_lanes: u32,
    /// Valid distinct samples of the frame (the throughput numerator).
    pub valid_samples: u32,
}

/// Result of [`measure_raw`]: the numbers, their rows and the raw runs.
struct Measured {
    ceilings: Ceilings,
    rows: Vec<Row>,
    raw: serde_json::Value,
}

fn advance(engine: &mut Engine, frame: u32) -> Result<(), EngineError> {
    if frame == 0 {
        return engine.render();
    }
    for i in 0..frame {
        engine.frame()?;
        if i % 4 == 3 {
            engine
                .ctx()
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| EngineError::Job(format!("device poll failed: {e}")))?;
        }
    }
    Ok(())
}

fn measure_raw(engine: &mut Engine, args: &CeilingArgs) -> Result<Measured, EngineError> {
    if args.repeats == 0 {
        return Err(EngineError::Config("ceiling repeats must be >= 1".into()));
    }
    advance(engine, args.frame)?;
    if engine.gpu_objects().iter().any(|o| o.lod[3] != args.q) {
        return Err(EngineError::Config(format!(
            "the scene's objects do not all have q = {}",
            args.q
        )));
    }
    let inputs = frame::read_frame(engine)?;
    let ctx = engine.ctx();
    let scene = engine.scene_buffers();
    let item_count = u32::try_from(inputs.items.len())
        .map_err(|_| EngineError::Config("more than 2^32 work items".into()))?;
    let items = ctx.create_buffer(
        "ceiling items",
        std::mem::size_of_val(inputs.items.as_slice()) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    ctx.queue
        .write_buffer(&items, 0, bytemuck::cast_slice(&inputs.items));
    let kernels = Kernels::new(ctx, scene);
    let desc = build_descriptors(ctx, &kernels, scene, &items, item_count)?;
    let dest = ctx.create_buffer(
        "ceiling destination",
        u64::from(inputs.width) * u64::from(inputs.height) * 8,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    )?;
    let sweep = Sweep {
        ctx,
        dest: &dest,
        reference: &inputs.vis,
        valid: f64::from(inputs.distinct),
        runs: args.repeats,
    };
    // Direct kernel: one invocation per `lanes` consecutive steps of a product lane (the product's
    // tile decode and one leaf fetch per invocation), 3 workgroup sizes x 1/4/8 steps.
    let direct_bind_items = kernels.direct_bind(ctx, &items, &dest);
    let atomic_bind = kernels.atomic_bind(ctx, &dest, &desc);
    let (mut direct, mut atomic) = (Vec::new(), Vec::new());
    for wg in WORKGROUP_SIZES {
        for lanes in LANE_COUNTS {
            let d = kernels.direct(ctx, wg, lanes)?;
            let invocations = u64::from(item_count)
                * u64::from(WORKGROUP_SIZE)
                * u64::from(SAMPLES_PER_THREAD / lanes);
            direct.push(sweep.cell(
                "direct",
                (wg, lanes),
                1,
                &d,
                vec![scene.bind_group(), &direct_bind_items],
                invocations,
            )?);
        }
    }
    // The atomic kernel consumes descriptors derived from the direct prepass: its destination
    // must equal the direct kernel's exactly (the last direct cell left its result in `dest`).
    let direct_words = read_u64(ctx, &dest)?;
    let sweep_atomic = Sweep {
        reference: &direct_words,
        ..sweep
    };
    for wg in WORKGROUP_SIZES {
        for steps in LANE_COUNTS {
            let a = kernels.atomic(ctx, wg, steps)?;
            atomic.push(sweep_atomic.cell(
                "atomic",
                (wg, steps),
                steps,
                &a,
                vec![&atomic_bind],
                u64::from(desc.count),
            )?);
        }
    }
    let levels: join::Levels = engine
        .gpu_objects()
        .iter()
        .map(|o| (o.lod[1], o.lod[3]))
        .collect();
    let check = join::join(&inputs.items, &levels, &desc, &inputs.capture, &inputs.vis);
    let sample_ok = check.missing_in_product == 0
        && check.missing_in_direct == 0
        && check.depth_bad == 0
        && check.colour_bad == 0
        && (check.moved as f64) <= 1e-5 * check.matched.max(1) as f64;
    // Eligible cells: per-sample validation passes and the cell's image agrees with the product
    // except for last-ulp pixel moves (at most 1e-5 of the pixels). C is never the product's own
    // throughput.
    let image_tolerance = 1e-5 * (u64::from(inputs.width) * u64::from(inputs.height)) as f64;
    let eligible: Vec<&Cell> = direct
        .iter()
        .filter(|c| sample_ok && (c.diff.depth_bad + c.diff.color_bad) as f64 <= image_tolerance)
        .collect();
    let (Some(best_direct), Some(best_atomic)) = (
        eligible
            .iter()
            .copied()
            .max_by(|a, b| a.per_s.total_cmp(&b.per_s)),
        best(&atomic),
    ) else {
        let worst_depth_bad = direct.iter().map(|c| c.diff.depth_bad).max().unwrap_or(0);
        let worst_color_bad = direct.iter().map(|c| c.diff.color_bad).max().unwrap_or(0);
        return Err(EngineError::Config(format!(
            "no direct-kernel cell passed the per-sample validation; there is no eligible ceiling \
             (check={check:?}, sample_ok={sample_ok}, worst_depth_bad={worst_depth_bad}, \
             worst_color_bad={worst_color_bad}, image_tol={image_tolerance:.2})"
        )));
    };
    let ceilings = Ceilings {
        atomic_per_s: best_atomic.per_s,
        direct_per_s: best_direct.per_s,
        best_workgroup: best_direct.wg,
        best_lanes: best_direct.lanes,
        valid_samples: inputs.distinct,
    };
    let case = format!("ceiling R {}x{}", inputs.width, inputs.height);
    let mut rows = vec![
        Row::info(&case, "valid distinct samples", f64::from(inputs.distinct)),
        Row::info(
            &case,
            "samples issued by the budget pass",
            f64::from(inputs.issued),
        ),
        Row::info(&case, "work items", f64::from(item_count)),
        Row::new(
            &case,
            "capture records minus distinct samples",
            f64::from(inputs.records) - f64::from(inputs.distinct),
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            &case,
            "descriptor samples minus capture samples (abs)",
            (f64::from(desc.count) - f64::from(inputs.distinct)).abs(),
            1e-5 * f64::from(inputs.distinct),
            Compare::AtMost,
        ),
    ];
    for c in direct.iter().chain(&atomic) {
        rows.push(Row::info(
            &case,
            &format!("{} wg{} x{} samples/s", c.kind, c.wg, c.lanes),
            c.per_s,
        ));
    }
    rows.extend([
        Row::info(
            &case,
            &format!(
                "C direct samples/s (wg {} x {} lanes)",
                ceilings.best_workgroup, ceilings.best_lanes
            ),
            ceilings.direct_per_s,
        ),
        Row::info(&case, "atomic-only samples/s", ceilings.atomic_per_s),
    ]);
    rows.extend(sample_rows(&case, &check, &atomic));
    rows.extend(image_rows(&case, &direct));
    let raw = json!({
        "frame": args.frame,
        "q": args.q,
        "width": inputs.width,
        "height": inputs.height,
        "work_items": item_count,
        "valid_distinct_samples": inputs.distinct,
        "descriptor_samples": desc.count,
        "adapter": ctx.caps.adapter_name,
        "timestamp_period_ns": f64::from(ctx.queue.get_timestamp_period()),
        "cells": direct.iter().chain(&atomic).map(Cell::json).collect::<Vec<_>>(),
    });
    Ok(Measured {
        ceilings,
        rows,
        raw,
    })
}

/// Measures both ceilings on `engine`: advances it to frame `args.frame` of its timeline
/// (`frame` calls of [`Engine::frame`], or one render for frame 0), then times and validates the
/// `atomic` and `direct` kernels over that frame's work.
///
/// The engine must run workload R (one morphing object, `q = args.q`, FAST mode, one group, no
/// proxies, Owen sampler) on a device with 64-bit atomics and timestamp queries.
///
/// # Errors
/// [`EngineError::Config`] for a scene the kernels do not reproduce, zero repeats or a missing
/// device feature; any render or device error.
pub fn measure(
    engine: &mut Engine,
    args: &CeilingArgs,
) -> Result<(Ceilings, Vec<Row>), EngineError> {
    let m = measure_raw(engine, args)?;
    Ok((m.ceilings, m.rows))
}

fn write_json(path: &std::path::Path, value: &serde_json::Value) -> Result<(), EngineError> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| EngineError::Config(format!("cannot serialize the ceiling runs: {e}")))?;
    std::fs::write(path, text).map_err(|source| EngineError::File {
        path: path.display().to_string(),
        source,
    })
}

/// The ceiling suite: builds workload R at `opts` size with the Jit backend, settles, measures
/// the ceilings at `args.frame`, then times the product itself on that frame in both backends
/// (`T_j`, `T_v`: valid distinct samples over the GPU raster-stage seconds, median of 120 frames).
///
/// `C = max(C_direct, T_j, prior ceiling)` (see [`choose_ceiling`]); `T_j / C` and `T_v / C`
/// are reported against it whatever they are.
///
/// # Errors
/// As [`measure`]; also [`EngineError::Config`] when the workload does not settle.
pub fn run(args: &CeilingArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let workload = workload_r(
        &opts.out_dir.join("ceiling_r"),
        opts.width,
        opts.height,
        args.q,
    )?;
    let mut scene = workload.scene;
    scene.render.exec = ExecDesc::Jit;
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Config(
            "the ceiling workload did not settle (assets still loading)".into(),
        ));
    }
    let measured = measure_raw(&mut engine, args)?;
    let jit = product::time_product(&mut engine, PRODUCT_FRAMES)?;
    let original = engine.scene().render.clone();
    engine.set_render(RenderDesc {
        exec: ExecDesc::Vm,
        ..original.clone()
    })?;
    let vm = product::time_product(&mut engine, PRODUCT_FRAMES)?;
    engine.set_render(original)?;

    let valid = f64::from(measured.ceilings.valid_samples);
    let (t_j, t_v) = (valid / jit.median_seconds(), valid / vm.median_seconds());
    let c_direct = measured.ceilings.direct_per_s;
    let c = choose_ceiling(c_direct, t_j, args.prior_ceiling);
    let case = format!("ceiling R {}x{}", opts.width, opts.height);
    let mut report = SuiteReport::new(&format!("ceiling_{}x{}", opts.width, opts.height));
    report.rows.extend(measured.rows);
    report.rows.extend([
        Row::info(
            &case,
            "T_j GPU raster ms per frame (median)",
            jit.median_seconds() * 1e3,
        ),
        Row::info(
            &case,
            "T_v GPU raster ms per frame (median)",
            vm.median_seconds() * 1e3,
        ),
        Row::info(
            &case,
            "C_direct samples/s (best eligible direct cell)",
            c_direct,
        ),
        Row::info(&case, "C used samples/s", c),
        Row::info(
            &case,
            "C source (0 = C_direct, 1 = production JIT T_j, 2 = prior ceiling)",
            if args.prior_ceiling.is_some_and(|p| p.is_finite() && p >= c) {
                2.0
            } else if t_j >= c_direct {
                1.0
            } else {
                0.0
            },
        ),
        Row::info(
            &case,
            &format!(
                "C_direct workgroup {} x {} lanes",
                measured.ceilings.best_workgroup, measured.ceilings.best_lanes
            ),
            c_direct,
        ),
        Row::info(
            &case,
            "prior ceiling samples/s (NaN when none given)",
            args.prior_ceiling.unwrap_or(f64::NAN),
        ),
        Row::info(&case, "T_j / C_direct", t_j / c_direct),
        Row::info(
            &case,
            "T_j / C against the reviewer round-1 ceiling 4.29489e9",
            t_j / REVIEWER_R1_CEILING,
        ),
        Row::info(
            &case,
            "T_v / C against the reviewer round-1 ceiling 4.29489e9",
            t_v / REVIEWER_R1_CEILING,
        ),
        Row::info(&case, "T_j samples/s", t_j),
        Row::info(&case, "T_v samples/s", t_v),
        Row::info(&case, "T_v / T_j", t_v / t_j),
        Row::new(&case, "T_j / C >= 0.50", t_j / c, 0.50, Compare::AtLeast),
        Row::new(&case, "T_v / C >= 0.08", t_v / c, 0.08, Compare::AtLeast),
    ]);
    report.notes.push(format!(
        "workload R {}x{} q={} at frame {} of the 240-frame cycle; {} valid distinct samples; \
         direct and atomic kernels each over workgroups {:?} x steps per invocation {:?} \
         (nine cells, {} timed runs per cell; {} steps per product lane), GPU timestamps around \
         the compute pass only, destination cleared between \
         repetitions outside the timed scope",
        opts.width,
        opts.height,
        args.q,
        args.frame,
        measured.ceilings.valid_samples,
        WORKGROUP_SIZES,
        LANE_COUNTS,
        args.repeats,
        SAMPLES_PER_THREAD
    ));
    report.notes.push(format!(
        "T_j and T_v: median GPU `raster` stage over {PRODUCT_FRAMES} repeated renders of that \
         frame ({} and {} timed, {} and {} dropped)",
        jit.raster_ms.len(),
        vm.raster_ms.len(),
        jit.dropped,
        vm.dropped
    ));
    report.notes.push(format!(
        "C = max(C_direct {c_direct:.4e}, validated production JIT T_j {t_j:.4e}, prior ceiling {}) per RUBRIC.md line 67; ratios are against that C. The reviewer's round-1 independent ceiling on this device was 4.29489e9 samples/s; T_j / that = {:.3}, T_v / that = {:.3} (informational, not gated).",
        args.prior_ceiling.map_or("none passed".to_owned(), |p| format!("{p:.4e} (supplied via --prior-ceiling; provenance: prior same-device same-workload reviewer ceiling)")),
        t_j / REVIEWER_R1_CEILING,
        t_v / REVIEWER_R1_CEILING
    ));
    let file = opts
        .out_dir
        .join(format!("ceiling_{}x{}_raw.json", opts.width, opts.height));
    let mut raw = measured.raw;
    raw["product"] = json!({
        "frames": PRODUCT_FRAMES,
        "jit_raster_ms": jit.raster_ms,
        "vm_raster_ms": vm.raster_ms,
        "t_j_samples_per_second": t_j,
        "t_v_samples_per_second": t_v,
        "c_samples_per_second": c,
    });
    write_json(&file, &raw)?;
    report.artifacts.push(file.display().to_string());
    Ok(report)
}
