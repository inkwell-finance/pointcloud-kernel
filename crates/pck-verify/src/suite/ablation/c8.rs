//! C8: coverage resolve of silhouette pixels against the unblended resolve.
//!
//! Candidate `coverage_aa = true`; baseline `false`. Primary metric: shaded PSNR against the
//! CPU triangle oracle on V sphere and V torus; depth must be bit-identical.

use super::quality::{self, Toggle};
use crate::suite::{SuiteOptions, SuiteReport};
use crate::workloads::VCase;
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Runs C8 (skipped by `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let toggle = Toggle {
        tag: "C8",
        on: |r| RenderDesc {
            coverage_aa: true,
            ..r
        },
        off: |r| RenderDesc {
            coverage_aa: false,
            ..r
        },
        depth_identical: true,
    };
    quality::run(opts, report, &toggle, &[VCase::Sphere, VCase::Torus])
}
