//! C7: facing-consistent tolerance accumulation against averaging every sample in tolerance.
//!
//! Candidate `facing_accumulation = true`; baseline `false`, the depth-then-colour averaging
//! of every sample within the depth tolerance. Primary metric: shaded PSNR against the CPU
//! triangle oracle on V cube and V occluder.

use super::quality::{self, Toggle};
use crate::suite::{SuiteOptions, SuiteReport};
use crate::workloads::VCase;
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Runs C7 (the cube only in `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let toggle = Toggle {
        tag: "C7",
        on: |r| RenderDesc {
            facing_accumulation: true,
            ..r
        },
        off: |r| RenderDesc {
            facing_accumulation: false,
            ..r
        },
        depth_identical: false,
    };
    let cases: &[VCase] = if opts.quick {
        &[VCase::Cube]
    } else {
        &[VCase::Cube, VCase::Occluder]
    };
    quality::run(opts, report, &toggle, cases)
}
