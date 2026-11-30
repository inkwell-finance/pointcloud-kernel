//! Operating-system scheduling: the priority class of the current process and the priority
//! of a frame thread.
//!
//! Frame times of a few milliseconds are dominated by scheduling noise when the process runs
//! at normal priority next to a busy desktop: one preemption is several frames long. The
//! command-line tools therefore raise the process to the `High` priority class before they
//! render or measure (never `Realtime`), and say so in their output. Independently of the
//! class, a paced real-time loop raises its own thread within the process.

use crate::error::EngineError;

/// Priority class of a process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessPriority {
    /// Leave the inherited class untouched: no operating-system call is made.
    Normal,
    /// Preferred over normal-priority processes; still below real-time system work.
    High,
}

impl ProcessPriority {
    /// Lower-case name, as printed and parsed by the command line.
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
        }
    }
}

/// Sets the priority class of the current process.
///
/// `Normal` makes no operating-system call at all, so a process started at another class keeps
/// it. On Windows `High` sets `HIGH_PRIORITY_CLASS` directly via Win32 `SetPriorityClass`
/// (through `winsafe`); on other systems `High` is reported as unsupported.
///
/// # Errors
/// [`EngineError::Config`] when the class could not be set.
pub fn set_process_priority(priority: ProcessPriority) -> Result<(), EngineError> {
    if priority == ProcessPriority::Normal {
        return Ok(());
    }
    #[cfg(windows)]
    {
        use winsafe::{co, prelude::kernel_Hprocess, HPROCESS};
        HPROCESS::GetCurrentProcess()
            .SetPriorityClass(co::PRIORITY_CLASS::HIGH)
            .map_err(|e| EngineError::Config(format!("process priority: {e}")))
    }
    #[cfg(not(windows))]
    {
        Err(EngineError::Config(
            "process priority: raising the priority class is only implemented on Windows".into(),
        ))
    }
}

/// Raises the calling thread to the highest thread priority the process class allows.
///
/// Meant for the one thread that starts frames on a time grid: it runs for a fraction of a
/// millisecond per frame and sleeps otherwise. A refusal by the system is ignored: pacing
/// still works, only less evenly. Returns whether the priority was raised.
pub fn raise_frame_thread() -> bool {
    thread_priority::set_current_thread_priority(thread_priority::ThreadPriority::Max).is_ok()
}

/// Number of logical CPUs this process may run on: delegates to [`pck_core::allowed_cpus`].
pub fn allowed_cpus() -> usize {
    pck_core::allowed_cpus()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_priority_is_a_no_op() {
        assert!(set_process_priority(ProcessPriority::Normal).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn high_priority_sets_and_restores_class_without_spawning() {
        use winsafe::{co, prelude::kernel_Hprocess, HPROCESS};
        let proc = HPROCESS::GetCurrentProcess();
        let prev = proc.GetPriorityClass().ok();
        assert!(set_process_priority(ProcessPriority::High).is_ok());
        assert_eq!(proc.GetPriorityClass().ok(), Some(co::PRIORITY_CLASS::HIGH));
        if let Some(p) = prev {
            let _ = proc.SetPriorityClass(p);
        }
    }
}
