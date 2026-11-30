//! Workspace dependency DAG check over `cargo metadata` output.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use pck_engine::EngineError;

/// Allowed workspace dependencies per crate (normal, dev and build alike).
pub const ALLOWED_EDGES: &[(&str, &[&str])] = &[
    ("pck-core", &[]),
    ("pck-io", &["pck-core"]),
    ("pck-bake", &["pck-core"]),
    ("pck-script", &["pck-core"]),
    ("pck-gpu", &["pck-core"]),
    (
        "pck-engine",
        &["pck-core", "pck-io", "pck-bake", "pck-script", "pck-gpu"],
    ),
    (
        "pck-verify",
        &[
            "pck-core",
            "pck-io",
            "pck-bake",
            "pck-script",
            "pck-gpu",
            "pck-engine",
        ],
    ),
    (
        "pck-bench",
        &[
            "pck-core",
            "pck-io",
            "pck-bake",
            "pck-script",
            "pck-gpu",
            "pck-engine",
            "pck-verify",
        ],
    ),
    (
        "pck-cli",
        &["pck-core", "pck-engine", "pck-verify", "pck-bench"],
    ),
];

/// One breach of the allowed dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagViolation {
    /// Depending crate.
    pub from: String,
    /// Depended-upon crate (equals `from` for a package missing from the table).
    pub to: String,
    /// `"normal"`, `"dev"` or `"build"`.
    pub kind: String,
    /// Human-readable explanation.
    pub reason: String,
}

fn config(msg: impl Into<String>) -> EngineError {
    EngineError::Config(msg.into())
}

/// Returns the sorted, de-duplicated `(from, to, kind)` edges between workspace members.
pub fn workspace_edges(
    cargo_metadata_json: &str,
) -> Result<Vec<(String, String, String)>, EngineError> {
    let root: Value = serde_json::from_str(cargo_metadata_json)
        .map_err(|e| config(format!("cargo metadata is not valid JSON: {e}")))?;
    let packages = root
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| config("cargo metadata has no `packages` array"))?;
    let mut names = BTreeSet::new();
    for p in packages {
        let name = p
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| config("package without a string `name`"))?;
        names.insert(name.to_string());
    }
    let mut edges = BTreeSet::new();
    for p in packages {
        let from = p.get("name").and_then(Value::as_str).unwrap_or_default();
        let deps = match p.get("dependencies") {
            None | Some(Value::Null) => continue,
            Some(d) => d
                .as_array()
                .ok_or_else(|| config(format!("`dependencies` of {from} is not an array")))?,
        };
        for d in deps {
            let to = d
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| config(format!("dependency of {from} without a `name`")))?;
            if !names.contains(to) {
                continue;
            }
            let kind = match d.get("kind") {
                None | Some(Value::Null) => "normal",
                Some(Value::String(s)) if s == "dev" || s == "build" || s == "normal" => s,
                Some(other) => {
                    return Err(config(format!("unknown dependency kind {other} on {from}")))
                }
            };
            edges.insert((from.to_string(), to.to_string(), kind.to_string()));
        }
    }
    Ok(edges.into_iter().collect())
}

fn allowed(from: &str, to: &str) -> Option<bool> {
    ALLOWED_EDGES
        .iter()
        .find(|(name, _)| *name == from)
        .map(|(_, deps)| deps.contains(&to))
}

/// Whether `target` is reachable from `start` along `adj`.
fn reaches(adj: &BTreeMap<&str, Vec<&str>>, start: &str, target: &str) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(n) = stack.pop() {
        if n == target {
            return true;
        }
        if !seen.insert(n) {
            continue;
        }
        if let Some(next) = adj.get(n) {
            stack.extend(next.iter().copied());
        }
    }
    false
}

/// Checks the metadata against [`ALLOWED_EDGES`]; `Ok(vec![])` means clean.
pub fn check_dag(cargo_metadata_json: &str) -> Result<Vec<DagViolation>, EngineError> {
    let edges = workspace_edges(cargo_metadata_json)?;
    let root: Value = serde_json::from_str(cargo_metadata_json)
        .map_err(|e| config(format!("cargo metadata is not valid JSON: {e}")))?;
    let mut out = Vec::new();
    let mut members = BTreeSet::new();
    for p in root
        .get("packages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(n) = p.get("name").and_then(Value::as_str) {
            members.insert(n.to_string());
        }
    }
    for m in &members {
        if allowed(m, "").is_none() {
            out.push(DagViolation {
                from: m.clone(),
                to: m.clone(),
                kind: "normal".into(),
                reason: format!("workspace package {m} is missing from ALLOWED_EDGES"),
            });
        }
    }
    for (from, to, kind) in &edges {
        if from == to {
            continue;
        }
        if let Some(false) = allowed(from, to) {
            out.push(DagViolation {
                from: from.clone(),
                to: to.clone(),
                kind: kind.clone(),
                reason: format!("{kind} dependency {from} -> {to} is not an allowed edge"),
            });
        }
    }
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (from, to, kind) in &edges {
        if kind == "normal" && from != to {
            adj.entry(from.as_str()).or_default().push(to.as_str());
        }
    }
    for (from, to, kind) in &edges {
        if kind == "normal" && from != to && reaches(&adj, to, from) {
            out.push(DagViolation {
                from: from.clone(),
                to: to.clone(),
                kind: kind.clone(),
                reason: format!("normal dependency {from} -> {to} lies on a cycle"),
            });
        }
    }
    Ok(out)
}
