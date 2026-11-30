//! GPU results of D objects against their own scheduled state evaluated on the CPU.

use pck_core::abi::{NONE, OBJ_MORPHING};
use pck_core::reference::{eval_address, RefObject};
use pck_gpu::records::GpuProbeQuery;
use pck_script::runtime::ObjectId;
use pck_script::CompiledScript;

use super::schedule::{expected, Stage, Timeline};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// One probed object that left its schedule: what was expected, what the runtime holds and how
/// far each output component is off.
#[derive(Clone, Debug, serde::Serialize)]
pub(super) struct Deviation {
    pub object: usize,
    pub step: u64,
    pub leaf: u32,
    pub j: u32,
    pub expected_stage: String,
    pub expected_t: f64,
    pub expected_mult: f64,
    pub actual_stage: String,
    pub actual_t: f64,
    pub actual_mult: f64,
    pub structure_ok: bool,
    pub local_time: f64,
    /// The runtime's own object-local clock at the probe (compare with `local_time`).
    pub actual_time: f64,
    pub pos_err: f32,
    pub normal_err: f32,
    pub color_err: f32,
}

/// Outcome of probing one address of every selected object at one step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Check {
    /// Objects probed.
    pub probed: u64,
    /// Objects skipped because their local time sat on a stage boundary.
    pub skipped: u64,
    /// Objects whose GPU result deviates from the schedule by more than 1e-5 (or whose
    /// structure — atlases, morph flag — disagrees with the schedule).
    pub deviating: u64,
    /// Largest deviation over the probed objects (infinite for a structural mismatch).
    pub worst: f32,
}

fn place(words: &mut Vec<u32>, base: u32, data: &[u32]) {
    if base == NONE {
        return;
    }
    let (start, end) = (base as usize, base as usize + data.len());
    if words.len() < end {
        words.resize(end, 0);
    }
    words[start..end].copy_from_slice(data);
}

/// What to probe at one step: per-object local times and which objects to leave out.
pub(super) struct Probe<'a> {
    /// Step index, used to vary the probed address.
    pub step: u64,
    /// Local time of every object.
    pub taus: &'a [f64],
    /// Index of an object to leave out (the loading object), if any.
    pub exclude: Option<usize>,
}

/// Probes one address per selected object on the GPU and compares it with the CPU evaluation of
/// the object's scheduled state (`t`, `mult`, atlases and permutation from the schedule).
pub(super) fn check_objects(
    engine: &mut Engine,
    scripts: &[CompiledScript],
    timelines: &[Timeline],
    probe: &Probe<'_>,
    sink: &mut Vec<Deviation>,
) -> Result<Check, EngineError> {
    let mut out = Check::default();
    let mut picked = Vec::new();
    for (i, tl) in timelines.iter().enumerate() {
        if probe.exclude == Some(i) {
            continue;
        }
        let want = expected(tl, probe.taus[i]);
        if want.margin < 1e-3 {
            out.skipped += 1;
            continue;
        }
        let leaf = ((probe.step * 37 + i as u64 * 101) % 512) as u32;
        let j = ((probe.step * 7919 + i as u64 * 104_729) % (1 << 22)) as u32;
        picked.push((i, want, leaf, j));
    }
    let queries: Vec<GpuProbeQuery> = picked
        .iter()
        .map(|&(i, _, leaf, j)| GpuProbeQuery {
            object: i as u32,
            a: leaf,
            b: j,
            flags: 0,
        })
        .collect();
    let gpu = engine.probe(&queries)?;
    let handle = |name: &str| engine.assets().handle(name).map(|h| h.as_abi());
    let (source, target) = (handle("source"), handle("target"));
    for (&(i, want, leaf, j), g) in picked.iter().zip(&gpu) {
        out.probed += 1;
        let id = ObjectId(i as u32);
        let mut rec = engine.gpu_objects()[i];
        let (a_name, b_name, t, morphing, atlas_a, atlas_b) = match want.stage {
            Stage::Idle => ("source", "source", 0.0, false, source, source),
            Stage::Forward(u) => ("source", "target", u, true, source, target),
            Stage::Back(u) => ("target", "source", u, true, target, source),
        };
        let structure = Some(rec.atlas_a) == atlas_a
            && ((rec.mode[2] & OBJ_MORPHING != 0) == morphing)
            && (!morphing || Some(rec.atlas_b) == atlas_b);
        let (Some(atlas_a), Some(atlas_b)) =
            (engine.assets().atlas(a_name), engine.assets().atlas(b_name))
        else {
            return Err(EngineError::UnknownAsset(a_name.to_string()));
        };
        rec.anim[0] = t as f32;
        rec.anim[1] = probe.taus[i] as f32;
        rec.params[0][0] = want.mult as f32;
        let mut words = Vec::new();
        place(&mut words, rec.ids[2], &scripts[i].point.code);
        place(&mut words, rec.ext[0], &scripts[i].point.pool);
        if let Some(perm) = engine.objects().perm(id) {
            place(&mut words, rec.ids[0], perm);
        }
        if let Some(ident) = engine.objects().ident(id) {
            place(&mut words, rec.mode[3], ident);
        }
        let reference = RefObject {
            object: &rec,
            atlas_a,
            atlas_b,
            words: &words,
        };
        let cpu = eval_address(&reference, leaf, j, None)?;
        let err = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let (pos_err, normal_err, color_err) = (
            err(&g.pos, &cpu.pos),
            err(&g.normal, &cpu.normal),
            err(&g.color[..3], &cpu.color[..3]),
        );
        let mut worst = pos_err.max(normal_err).max(color_err);
        if !structure || g.valid != 1 || g.leaf != leaf || g.j != j {
            worst = f32::INFINITY;
        }
        out.deviating += u64::from(worst > 1e-5);
        out.worst = out.worst.max(worst);
        if worst > 1e-5 && sink.len() < 64 {
            let actual = engine.runtime().state(id);
            let (actual_stage, actual_t, actual_mult, actual_time) =
                actual.map_or(("missing", 0.0, 0.0, 0.0), |s| {
                    let stage = match (&s.target, s.source.as_str()) {
                        (None, _) => "Idle",
                        (Some(_), "source") => "Forward",
                        (Some(_), _) => "Back",
                    };
                    (stage, s.morph_t, s.params[0][0], s.time)
                });
            sink.push(Deviation {
                object: i,
                step: probe.step,
                leaf,
                j,
                expected_stage: format!("{:?}", want.stage),
                expected_t: t,
                expected_mult: want.mult,
                actual_stage: actual_stage.to_string(),
                actual_t: f64::from(actual_t),
                actual_mult: f64::from(actual_mult),
                structure_ok: structure,
                local_time: probe.taus[i],
                actual_time: f64::from(actual_time),
                pos_err,
                normal_err,
                color_err,
            });
        }
    }
    Ok(out)
}
