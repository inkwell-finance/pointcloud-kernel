//! Full point values of the sampled captured addresses through the engine's point probe, under
//! both render descriptors (VM and JIT), against each other and the CPU reference.
//!
//! The call is [`Engine::probe`] with `(object, leaf, j)` queries, the one the address oracle
//! uses. It runs the probe pass's own shader (`eval_address` of the point program in the object
//! record), NOT the specialised raster variant that rasterized the frame: the JIT engine's
//! raster pass runs a JIT-compiled program, its probe does not. The rows say so.

use pck_core::reference::PointEval;
use pck_gpu::passes::raster::CaptureRecord;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};

use crate::bench::address::CpuReference;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row, SuiteReport};

/// Addresses probed per diagnostic phase.
const SAMPLES: usize = 2048;
/// Absolute tolerance of every float field.
const TOLERANCE: f64 = 1e-5;
/// Fields compared: position, normal, colour (RGBA), size, seed.
const FIELDS: [&str; 5] = ["position", "normal", "RGBA colour", "size", "seed"];

#[derive(Default, Clone, Copy)]
struct Pair {
    int_mismatch: u64,
    err: [f64; 5],
}

/// Accumulated comparison of the probes of the two engines.
#[derive(Default)]
pub(super) struct ProbeCheck {
    checked: u64,
    /// `[first engine vs CPU, second engine vs CPU, first vs second]`.
    pairs: [Pair; 3],
}

fn maxd(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

fn errors(g: &GpuPointEval, w: &PointEval) -> [f64; 5] {
    [
        maxd(&g.pos, &w.pos),
        maxd(&g.normal, &w.normal),
        maxd(&g.color, &w.color),
        f64::from((g.size - w.size).abs()),
        maxd(
            &g.seed,
            &[w.seed.dir[0], w.seed.dir[1], w.seed.dir[2], w.seed.w],
        ),
    ]
}

fn errors_gpu(a: &GpuPointEval, b: &GpuPointEval) -> [f64; 5] {
    [
        maxd(&a.pos, &b.pos),
        maxd(&a.normal, &b.normal),
        maxd(&a.color, &b.color),
        f64::from((a.size - b.size).abs()),
        maxd(&a.seed, &b.seed),
    ]
}

fn ids(g: &GpuPointEval) -> (u32, u32, u32, u32, u32) {
    (g.valid, g.leaf, g.j, g.ident_leaf, g.leaf_b)
}

impl ProbeCheck {
    /// Probes the same sampled addresses on both engines (same phase) and accumulates.
    pub(super) fn add(
        &mut self,
        a: &mut Engine,
        b: &mut Engine,
        records: &[CaptureRecord],
    ) -> Result<(), EngineError> {
        let stride = (records.len() / SAMPLES).max(1);
        let addrs: Vec<(u32, u32)> = records
            .iter()
            .step_by(stride)
            .take(SAMPLES)
            .map(|r| (r.leaf, r.j))
            .collect();
        let unknown = || EngineError::UnknownObject("surface".into());
        let query = |e: &Engine| -> Result<Vec<GpuProbeQuery>, EngineError> {
            let object = e.object_index("surface").ok_or_else(unknown)?;
            Ok(addrs
                .iter()
                .map(|&(leaf, j)| GpuProbeQuery {
                    object,
                    a: leaf,
                    b: j,
                    flags: 0,
                })
                .collect())
        };
        let (qa, qb) = (query(a)?, query(b)?);
        let (ga, gb) = (a.probe(&qa)?, b.probe(&qb)?);
        let (ra, rb) = (
            CpuReference::build(a, "surface")?,
            CpuReference::build(b, "surface")?,
        );
        if ga.len() != addrs.len() || gb.len() != addrs.len() {
            self.pairs[2].int_mismatch += addrs.len() as u64;
            return Ok(());
        }
        for (i, &(leaf, j)) in addrs.iter().enumerate() {
            let (x, y) = (&ga[i], &gb[i]);
            let (wa, wb) = (ra.eval(leaf, j)?, rb.eval(leaf, j)?);
            self.checked += 1;
            for (k, (g, w)) in [(x, &wa), (y, &wb)].into_iter().enumerate() {
                if ids(g) != (1, leaf, j, w.ident_leaf, w.leaf_b) {
                    self.pairs[k].int_mismatch += 1;
                }
                for (m, e) in self.pairs[k].err.iter_mut().zip(errors(g, w)) {
                    *m = m.max(e);
                }
            }
            if ids(x) != ids(y) {
                self.pairs[2].int_mismatch += 1;
            }
            for (m, e) in self.pairs[2].err.iter_mut().zip(errors_gpu(x, y)) {
                *m = m.max(e);
            }
        }
        Ok(())
    }

    /// Gated rows; `first` and `second` name the render descriptors of the two engines.
    pub(super) fn rows(&self, report: &mut SuiteReport, case: &str, first: &str, second: &str) {
        let case = format!(
            "{case} point-probe fields (Engine::probe, probe shader, not the raster variant)"
        );
        report.push(Row::new(
            &case,
            "addresses probed (sum over diagnostic phases)",
            self.checked as f64,
            1.0,
            Compare::AtLeast,
        ));
        let labels = [
            format!("{first} descriptor vs CPU"),
            format!("{second} descriptor vs CPU"),
            format!("{first} vs {second} descriptor"),
        ];
        for (label, p) in labels.iter().zip(&self.pairs) {
            report.push(Row::new(
                &case,
                &format!("{label}: integer id mismatches"),
                p.int_mismatch as f64,
                0.0,
                Compare::Exactly,
            ));
            for (f, e) in FIELDS.iter().zip(p.err) {
                report.push(Row::new(
                    &case,
                    &format!("{label}: max abs error {f}"),
                    e,
                    TOLERANCE,
                    Compare::AtMost,
                ));
            }
        }
        report.notes.push("point-probe fields: both engines (JIT and VM render descriptors) are stepped in lockstep and probed with Engine::probe at the same frames and addresses; the probe pass evaluates the object's point program through its own shader, so it does not execute the specialised JIT raster program: the raster programs' own evidence is the depth/pixel check against the CPU reference".into());
    }
}
