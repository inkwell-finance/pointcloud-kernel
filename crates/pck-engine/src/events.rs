//! Record and replay of external deliveries (asset arrivals, transports, signals).
//!
//! Everything that arrives from outside the deterministic frame loop is delivered at a step
//! index. Recording those steps and replaying them reproduces script state bit for bit.

use crate::error::EngineError;

/// One external event delivered to the script side at a step.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum Delivery {
    /// The named asset finished importing, baking and uploading.
    AssetReady(String),
    /// The named asset (or `from->to` transport) failed; carries the error message.
    AssetFailed(String, String),
    /// The transport from the first asset to the second is available.
    TransportReady(String, String),
    /// A named external signal.
    Signal(String),
}

/// Deliveries with the step index they were delivered at, in non-decreasing step order.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EventLog {
    /// `(step index, delivery)` pairs in delivery order.
    pub entries: Vec<(u64, Delivery)>,
}

impl EventLog {
    /// Appends a delivery at `step`.
    pub fn record(&mut self, step: u64, d: Delivery) {
        self.entries.push((step, d));
    }

    /// The deliveries recorded at exactly `step`, in log order.
    pub fn due(&self, step: u64) -> Vec<Delivery> {
        self.entries
            .iter()
            .filter(|(s, _)| *s == step)
            .map(|(_, d)| d.clone())
            .collect()
    }

    /// The step of the last entry (0 when empty).
    pub fn last_step(&self) -> u64 {
        self.entries.last().map_or(0, |(s, _)| *s)
    }

    /// Serialises the log as JSON.
    pub fn to_json(&self) -> Result<String, EngineError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| EngineError::Replay(format!("cannot serialise event log: {e}")))
    }

    /// Parses a log written by [`EventLog::to_json`].
    pub fn from_json(s: &str) -> Result<Self, EngineError> {
        serde_json::from_str(s)
            .map_err(|e| EngineError::Replay(format!("cannot parse event log: {e}")))
    }
}

/// How external deliveries are timed.
#[derive(Clone, Debug)]
pub enum Schedule {
    /// Deliver as soon as available and record the step.
    Live,
    /// Deliver exactly the logged entries at their logged steps, waiting if needed.
    Replay(EventLog),
}
