//! Executable dependency-DAG test: real workspace metadata, synthetic graphs, and a mutation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::EngineError;
use pck_verify::dag::{check_dag, workspace_edges, DagViolation, ALLOWED_EDGES};
use serde_json::{json, Value};

fn real_metadata() -> String {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    let out = std::process::Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Builds metadata JSON from `(package, [(dependency, kind)])` rows; kind "normal" maps to null.
fn meta(rows: &[(&str, &[(&str, &str)])]) -> String {
    let packages: Vec<Value> = rows
        .iter()
        .map(|(name, deps)| {
            let deps: Vec<Value> = deps
                .iter()
                .map(|(d, k)| {
                    let kind = if *k == "normal" {
                        Value::Null
                    } else {
                        json!(k)
                    };
                    json!({"name": d, "kind": kind, "path": format!("/x/{d}")})
                })
                .collect();
            json!({"name": name, "dependencies": deps})
        })
        .collect();
    json!({"packages": packages}).to_string()
}

const CORE: &str = "pck-core";

fn clean_rows() -> Vec<(&'static str, Vec<(&'static str, &'static str)>)> {
    vec![
        (CORE, vec![("serde", "normal")]),
        ("pck-io", vec![(CORE, "normal")]),
        ("pck-bake", vec![(CORE, "normal")]),
        ("pck-script", vec![(CORE, "normal")]),
        ("pck-gpu", vec![(CORE, "normal"), ("wgpu", "normal")]),
        (
            "pck-engine",
            vec![
                (CORE, "normal"),
                ("pck-io", "normal"),
                ("pck-bake", "normal"),
                ("pck-script", "normal"),
                ("pck-gpu", "dev"),
            ],
        ),
    ]
}

fn build(rows: &[(&str, Vec<(&str, &str)>)]) -> String {
    let refs: Vec<(&str, &[(&str, &str)])> = rows.iter().map(|(n, d)| (*n, d.as_slice())).collect();
    meta(&refs)
}

fn violations(rows: &[(&str, Vec<(&str, &str)>)]) -> Vec<DagViolation> {
    check_dag(&build(rows)).unwrap()
}

fn add(
    rows: &mut [(&str, Vec<(&'static str, &'static str)>)],
    from: &str,
    to: &'static str,
    kind: &'static str,
) {
    rows.iter_mut()
        .find(|(n, _)| *n == from)
        .unwrap()
        .1
        .push((to, kind));
}

#[test]
fn real_workspace_obeys_the_dag() {
    let json = real_metadata();
    let v = check_dag(&json).unwrap();
    assert!(v.is_empty(), "DAG violations:\n{v:#?}");
    let parsed: Value = serde_json::from_str(&json).unwrap();
    let names: Vec<&str> = parsed["packages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    for expected in [
        "pck-core",
        "pck-io",
        "pck-bake",
        "pck-script",
        "pck-gpu",
        "pck-engine",
        "pck-verify",
        "pck-bench",
        "pck-cli",
    ] {
        assert!(
            names.contains(&expected),
            "missing member {expected}: {names:?}"
        );
    }
    for (from, to, kind) in workspace_edges(&json).unwrap() {
        if from == to {
            continue;
        }
        let ok = ALLOWED_EDGES
            .iter()
            .any(|(f, ds)| *f == from && ds.contains(&to.as_str()));
        assert!(ok, "edge {from} -> {to} ({kind}) not in ALLOWED_EDGES");
    }
}

#[test]
fn clean_graph_passes() {
    assert_eq!(violations(&clean_rows()), vec![]);
}

#[test]
fn normal_io_to_bake_is_rejected() {
    let mut rows = clean_rows();
    add(&mut rows, "pck-io", "pck-bake", "normal");
    let v = violations(&rows);
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(
        (v[0].from.as_str(), v[0].to.as_str(), v[0].kind.as_str()),
        ("pck-io", "pck-bake", "normal")
    );
    assert!(v[0].reason.contains("pck-io") && v[0].reason.contains("pck-bake"));
}

#[test]
fn dev_io_to_bake_is_rejected_with_dev_kind() {
    let mut rows = clean_rows();
    add(&mut rows, "pck-io", "pck-bake", "dev");
    let v = violations(&rows);
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(
        (v[0].from.as_str(), v[0].to.as_str(), v[0].kind.as_str()),
        ("pck-io", "pck-bake", "dev")
    );
}

#[test]
fn build_edge_is_held_to_the_table() {
    let mut rows = clean_rows();
    add(&mut rows, "pck-bake", "pck-gpu", "build");
    let v = violations(&rows);
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(v[0].kind, "build");
}

#[test]
fn core_to_gpu_is_rejected() {
    let mut rows = clean_rows();
    add(&mut rows, CORE, "pck-gpu", "normal");
    let v = violations(&rows);
    assert!(
        v.iter()
            .any(|d| d.from == CORE && d.to == "pck-gpu" && d.kind == "normal"),
        "{v:?}"
    );
}

#[test]
fn cycle_reports_both_edges() {
    let mut rows = clean_rows();
    add(&mut rows, "pck-io", "pck-script", "normal");
    add(&mut rows, "pck-script", "pck-io", "normal");
    let v = violations(&rows);
    for (a, b) in [("pck-io", "pck-script"), ("pck-script", "pck-io")] {
        assert!(
            v.iter()
                .any(|d| d.from == a && d.to == b && d.reason.contains("cycle")),
            "no cycle report for {a} -> {b}: {v:?}"
        );
    }
}

#[test]
fn pure_cycle_among_allowed_edges_is_found() {
    // pck-core -> pck-io is forbidden too, but the cycle report must name every edge on it.
    let mut rows = clean_rows();
    add(&mut rows, CORE, "pck-io", "normal");
    let v = violations(&rows);
    assert!(v
        .iter()
        .any(|d| d.from == CORE && d.to == "pck-io" && d.reason.contains("cycle")));
    assert!(v
        .iter()
        .any(|d| d.from == "pck-io" && d.to == CORE && d.reason.contains("cycle")));
}

#[test]
fn unknown_workspace_crate_is_flagged() {
    let mut rows = clean_rows();
    rows.push(("pck-extra", vec![(CORE, "normal")]));
    let v = violations(&rows);
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(v[0].from, "pck-extra");
    assert!(v[0].reason.contains("missing from ALLOWED_EDGES"));
}

#[test]
fn self_dev_dependency_is_allowed() {
    let mut rows = clean_rows();
    add(&mut rows, CORE, CORE, "dev");
    assert_eq!(violations(&rows), vec![]);
}

#[test]
fn third_party_dependencies_are_ignored() {
    let mut rows = clean_rows();
    add(&mut rows, "pck-io", "serde", "normal");
    add(&mut rows, CORE, "tokio", "build");
    assert_eq!(violations(&rows), vec![]);
    let edges = workspace_edges(&build(&rows)).unwrap();
    assert!(edges
        .iter()
        .all(|(_, to, _)| to != "serde" && to != "tokio"));
}

#[test]
fn malformed_json_is_a_config_error() {
    assert!(matches!(
        check_dag("{ not json"),
        Err(EngineError::Config(_))
    ));
    assert!(matches!(check_dag("{}"), Err(EngineError::Config(_))));
    assert!(matches!(
        workspace_edges("[1,"),
        Err(EngineError::Config(_))
    ));
}

#[test]
fn mutated_real_metadata_reports_exactly_the_injected_edge() {
    let mut root: Value = serde_json::from_str(&real_metadata()).unwrap();
    let pkgs = root["packages"].as_array_mut().unwrap();
    let io = pkgs.iter_mut().find(|p| p["name"] == "pck-io").unwrap();
    io["dependencies"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name": "pck-bake", "kind": null, "path": "/x/pck-bake"}));
    let v = check_dag(&root.to_string()).unwrap();
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(
        (v[0].from.as_str(), v[0].to.as_str(), v[0].kind.as_str()),
        ("pck-io", "pck-bake", "normal")
    );
}
