//! Scene validation: every rule yields a typed error naming the offending field.

use std::collections::BTreeSet;

use pck_script::Stmt;

use super::{ObjectDesc, SceneDesc};
use crate::error::EngineError;

fn bad(msg: String) -> EngineError {
    EngineError::Scene(msg)
}

fn finite_nonneg(what: &str, v: f32) -> Result<(), EngineError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(bad(format!(
            "{what} must be finite and non-negative, got {v}"
        )))
    }
}

/// Names of the standard post chain; user passes may not reuse them (`output` is the final
/// encode and cannot be inserted after).
const BUILT_IN_PASSES: [&str; 7] = [
    "hole_fill",
    "coverage",
    "edl",
    "accumulate",
    "energy",
    "bloom",
    "tonemap",
];

/// Checks the scene-file post passes: unique non-empty names that do not shadow a built-in,
/// exactly one WGSL source each, and an `after` naming a built-in or an earlier user pass.
fn validate_post_passes(r: &super::RenderDesc) -> Result<(), EngineError> {
    for (i, p) in r.post_passes.iter().enumerate() {
        let n = &p.name;
        if n.is_empty() {
            return Err(bad(format!("render.post_pass #{i} has an empty name")));
        }
        if n == "output" || BUILT_IN_PASSES.contains(&n.as_str()) {
            return Err(bad(format!(
                "post pass `{n}` collides with a built-in pass"
            )));
        }
        if r.post_passes[..i].iter().any(|q| q.name == *n) {
            return Err(bad(format!("duplicate post pass name `{n}`")));
        }
        if p.wgsl.is_some() == p.wgsl_file.is_some() {
            return Err(bad(format!(
                "post pass `{n}` must set exactly one of `wgsl` and `wgsl_file`"
            )));
        }
        let known = BUILT_IN_PASSES.contains(&p.after.as_str())
            || r.post_passes[..i].iter().any(|q| q.name == p.after);
        if !known {
            return Err(bad(format!(
                "post pass `{n}` runs after unknown pass `{}`",
                p.after
            )));
        }
    }
    Ok(())
}

fn finite3(what: &str, v: &[f32; 3]) -> Result<(), EngineError> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(bad(format!("{what} must be finite, got {v:?}")))
    }
}

pub(super) fn validate(s: &SceneDesc) -> Result<(), EngineError> {
    for (id, a) in &s.assets {
        if a.path.is_some() == a.proc.is_some() {
            return Err(bad(format!(
                "asset `{id}` must set exactly one of `path` and `proc`"
            )));
        }
    }
    let r = &s.render;
    if r.width == 0 || r.height == 0 || r.width > 16384 || r.height > 16384 {
        return Err(bad(format!(
            "render.width/render.height must be in 1..=16384, got {}x{}",
            r.width, r.height
        )));
    }
    if !(1..=20).contains(&r.atoms_log2) {
        return Err(bad(format!(
            "render.atoms_log2 must be in 1..=20, got {}",
            r.atoms_log2
        )));
    }
    for (what, v) in [
        ("render.proxy_px", r.proxy_px),
        ("render.hq_depth_tolerance", r.hq_depth_tolerance),
        ("render.edl_strength", r.edl_strength),
        ("render.bloom_strength", r.bloom_strength),
        ("render.bloom_threshold", r.bloom_threshold),
        ("render.max_fps", r.max_fps),
        ("render.exposure", r.exposure),
        ("render.upload_mib_per_frame", r.upload_mib_per_frame),
    ] {
        finite_nonneg(what, v)?;
    }
    for (what, v) in [
        ("render.target_spp", r.target_spp),
        ("render.budget_per_pixel", r.budget_per_pixel),
    ] {
        if let Some(v) = v {
            finite_nonneg(what, v)?;
        }
    }
    if !(r.dt.is_finite() && r.dt > 0.0) {
        return Err(bad(format!("render.dt must be positive, got {}", r.dt)));
    }
    if !(r.ambient.is_finite() && (0.0..=1.0).contains(&r.ambient)) {
        return Err(bad(format!(
            "render.ambient must be in [0, 1], got {}",
            r.ambient
        )));
    }
    finite3("render.background", &r.background)?;
    if r.background.iter().any(|c| *c < 0.0) {
        return Err(bad("render.background must be non-negative".into()));
    }
    finite3("render.light_dir", &r.light_dir)?;
    if r.light_dir.iter().all(|c| *c == 0.0) {
        return Err(bad("render.light_dir must not be zero".into()));
    }
    validate_post_passes(r)?;

    let c = &s.camera;
    finite3("camera.eye", &c.eye)?;
    finite3("camera.target", &c.target)?;
    finite3("camera.up", &c.up)?;
    if c.eye == c.target {
        return Err(bad("camera.eye must differ from camera.target".into()));
    }
    if !(c.fov_y_deg.is_finite() && c.fov_y_deg > 0.0 && c.fov_y_deg < 180.0) {
        return Err(bad(format!(
            "camera.fov_y_deg must be in (0, 180), got {}",
            c.fov_y_deg
        )));
    }
    if !(c.near.is_finite() && c.near > 0.0) {
        return Err(bad(format!("camera.near must be positive, got {}", c.near)));
    }
    if !(c.far.is_finite() && c.far > c.near) {
        return Err(bad(format!(
            "camera.far must exceed camera.near, got {} <= {}",
            c.far, c.near
        )));
    }

    let mut names = BTreeSet::new();
    for o in &s.objects {
        if o.name.is_empty() {
            return Err(bad("object with empty `name`".into()));
        }
        if !names.insert(o.name.as_str()) {
            return Err(bad(format!("duplicate object name `{}`", o.name)));
        }
        validate_object(s, o)?;
    }
    Ok(())
}

pub(crate) fn validate_object(s: &SceneDesc, o: &ObjectDesc) -> Result<(), EngineError> {
    validate_object_with(s.render.atoms_log2, o, |id| s.assets.contains_key(id))
}

pub(crate) fn validate_object_with(
    atoms_log2: u32,
    o: &ObjectDesc,
    has_asset: impl Fn(&str) -> bool,
) -> Result<(), EngineError> {
    let n = &o.name;
    if !has_asset(&o.source) {
        return Err(EngineError::UnknownAsset(o.source.clone()));
    }
    if o.script.is_some() && o.script_file.is_some() {
        return Err(bad(format!(
            "object `{n}` sets both `script` and `script_file`"
        )));
    }
    if let Some(p) = o.points {
        if !(p.is_finite() && p >= 1.0) {
            return Err(bad(format!(
                "object `{n}` field `points` must be finite and >= 1, got {p}"
            )));
        }
    }
    if let Some(q) = o.q {
        if q > 31 {
            return Err(bad(format!(
                "object `{n}` field `q` must be <= 31, got {q}"
            )));
        }
    }
    if let Some(l) = o.level {
        if l > atoms_log2 {
            return Err(bad(format!(
                "object `{n}` field `level` {l} exceeds render.atoms_log2 {}",
                atoms_log2
            )));
        }
    }
    if let Some(f) = o.fit {
        if !(f.is_finite() && f > 0.0) {
            return Err(bad(format!(
                "object `{n}` field `fit` must be positive, got {f}"
            )));
        }
    }
    finite3(&format!("object `{n}` field `position`"), &o.position)?;
    finite3(&format!("object `{n}` field `rotation`"), &o.rotation)?;
    finite3(&format!("object `{n}` field `scale`"), &o.scale)?;
    if o.scale.contains(&0.0) {
        return Err(bad(format!(
            "object `{n}` field `scale` has a zero component: {:?}",
            o.scale
        )));
    }
    for (f, v) in [
        ("phase", o.phase),
        ("speed", o.speed),
        ("point_size", o.point_size),
        ("energy", o.energy),
        ("density", o.density),
    ] {
        if !v.is_finite() {
            return Err(bad(format!(
                "object `{n}` field `{f}` must be finite, got {v}"
            )));
        }
        if f != "phase" && v < 0.0 {
            return Err(bad(format!(
                "object `{n}` field `{f}` must be non-negative, got {v}"
            )));
        }
    }
    if let Some(src) = &o.script {
        let compiled = pck_script::compile(src)?;
        check_targets(&has_asset, &compiled.timeline)?;
    }
    Ok(())
}

pub(crate) fn check_targets(
    has_asset: &dyn Fn(&str) -> bool,
    stmts: &[Stmt],
) -> Result<(), EngineError> {
    for st in stmts {
        match st {
            Stmt::Morph { target, .. } | Stmt::BindMorph { target, .. } | Stmt::Load(target) => {
                if !has_asset(target) {
                    return Err(EngineError::UnknownAsset(target.clone()));
                }
            }
            Stmt::Loop(body) | Stmt::Spawn(body) | Stmt::Repeat { body, .. } => {
                check_targets(has_asset, body)?;
            }
            Stmt::Par(branches) => {
                for b in branches {
                    check_targets(has_asset, b)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}
