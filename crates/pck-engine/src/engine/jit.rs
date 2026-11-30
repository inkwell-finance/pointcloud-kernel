//! Specialized (JIT) point programs: request, background compile and installation.

use std::collections::HashSet;

use pck_core::isa::wgsl_jit_scalar;

use super::Engine;
use crate::error::EngineError;
use crate::scene::ExecDesc;

/// Bookkeeping of program compiles.
#[derive(Default)]
pub(super) struct JitState {
    /// Shape hashes already handed to the kernel (or found invalid).
    pub requested: HashSet<u64>,
    /// Shape hashes whose background compile has not been reported yet.
    pub inflight: HashSet<u64>,
    /// New programs may exist in the object table.
    pub dirty: bool,
}

impl Engine {
    /// Requests every new shape program from the kernel and installs finished compiles.
    ///
    /// `exec = vm` does nothing. `exec = jit` compiles on the calling thread and reports a failed
    /// compile; `exec = auto` compiles in the background and an object whose compile failed
    /// simply stays on the interpreter.
    pub(super) fn service_programs(&mut self) -> Option<EngineError> {
        let exec = self.scene.render.exec;
        if exec == ExecDesc::Vm {
            return None;
        }
        let strict = exec == ExecDesc::Jit;
        let mut error = None;
        if self.jit.dirty {
            self.jit.dirty = false;
            for program in self.objects.programs() {
                let hash = program.shape_hash;
                if !self.jit.requested.insert(hash) {
                    continue;
                }
                let body = match wgsl_jit_scalar(&program.code) {
                    Ok(body) => body,
                    Err(e) => {
                        if strict && error.is_none() {
                            error = Some(EngineError::from(e));
                        }
                        continue;
                    }
                };
                if strict {
                    if let Err(e) = self.kernel.add_program_blocking(hash, &body) {
                        error.get_or_insert(EngineError::from(e));
                    }
                } else {
                    self.kernel.request_program(hash, body);
                    self.jit.inflight.insert(hash);
                }
            }
        }
        if self.jit.inflight.is_empty() {
            return error;
        }
        for (hash, result) in self.kernel.poll_programs() {
            self.jit.inflight.remove(&hash);
            if let (Err(e), true) = (result, strict) {
                error.get_or_insert(EngineError::from(e));
            }
        }
        error
    }
}
