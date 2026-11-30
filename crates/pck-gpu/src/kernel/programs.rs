//! Specialized point programs: background compilation, installation and bookkeeping.

use std::collections::HashMap;
use std::thread::JoinHandle;

use super::Kernel;
use crate::error::GpuError;
use crate::passes::raster::PreparedProgram;

struct Pending {
    hash: u64,
    body: String,
    handle: JoinHandle<Result<PreparedProgram, GpuError>>,
}

/// Sources of installed programs and the compiles still running.
#[derive(Default)]
pub(super) struct Programs {
    sources: HashMap<u64, String>,
    pending: Vec<Pending>,
}

impl Programs {
    /// `(shape hash, WGSL body)` of every installed program.
    pub(super) fn installed(&self) -> impl Iterator<Item = (&u64, &String)> {
        self.sources.iter()
    }
}

impl Kernel {
    /// Starts compiling a program on a background thread; no-op if known or already in flight.
    pub fn request_program(&mut self, shape_hash: u64, wgsl_body: String) {
        if self.raster.has_program(shape_hash)
            || self.programs.pending.iter().any(|p| p.hash == shape_hash)
        {
            return;
        }
        let compiler = self.raster.compiler();
        let body = wgsl_body.clone();
        let handle = std::thread::spawn(move || compiler.compile(shape_hash, &body));
        self.programs.pending.push(Pending {
            hash: shape_hash,
            body: wgsl_body,
            handle,
        });
    }

    /// Installs finished background compiles; never blocks.
    pub fn poll_programs(&mut self) -> Vec<(u64, Result<(), GpuError>)> {
        let mut finished = Vec::new();
        for p in std::mem::take(&mut self.programs.pending) {
            if p.handle.is_finished() {
                finished.push(p);
            } else {
                self.programs.pending.push(p);
            }
        }
        let mut out = Vec::new();
        for p in finished {
            let result = match p.handle.join() {
                Ok(Ok(prepared)) => {
                    self.raster.install(prepared);
                    self.programs.sources.insert(p.hash, p.body);
                    Ok(())
                }
                Ok(Err(e)) => Err(e),
                Err(_) => Err(GpuError::Shader {
                    name: format!("program {:#x}", p.hash),
                    message: "compile thread panicked".to_owned(),
                }),
            };
            out.push((p.hash, result));
        }
        out
    }

    /// Compiles and installs a program, blocking until it is ready.
    pub fn add_program_blocking(
        &mut self,
        shape_hash: u64,
        wgsl_body: &str,
    ) -> Result<(), GpuError> {
        self.raster.add_program(shape_hash, wgsl_body)?;
        self.programs
            .sources
            .insert(shape_hash, wgsl_body.to_owned());
        Ok(())
    }

    /// True when a program of this shape is installed.
    pub fn has_program(&self, shape_hash: u64) -> bool {
        self.raster.has_program(shape_hash)
    }

    /// Re-spawns any pending background compiles against the current `RasterPass::compiler()`.
    pub(super) fn requeue_pending_programs(&mut self) {
        let pending = std::mem::take(&mut self.programs.pending);
        for p in pending {
            // The detached JoinHandle drops its stale PreparedProgram without installing it.
            self.request_program(p.hash, p.body);
        }
    }
}
