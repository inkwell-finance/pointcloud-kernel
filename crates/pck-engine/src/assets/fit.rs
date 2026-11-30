//! Fit transform and statistics of a baked atlas.

use std::sync::Arc;

use pck_core::abi::PRIM_SURFEL;
use pck_core::atlas::Atlas;
use rayon::prelude::*;

use super::AssetInfo;

fn len3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// `(centre of bounds, largest distance from it to any geometry prim vertex)`.
///
/// The proxy prims at the end of `prims` are excluded. A surfel counts as its centre distance
/// plus its larger half-axis length.
pub(super) fn fit_sphere(atlas: &Atlas) -> ([f32; 3], f32) {
    let center = atlas.bounds.center();
    let geometry = atlas.prims.len().saturating_sub(atlas.atoms.len());
    let mut surfel = vec![false; atlas.prims.len()];
    for f in &atlas.fragments {
        if f.prim & PRIM_SURFEL != 0 {
            if let Some(s) = surfel.get_mut((f.prim & !PRIM_SURFEL) as usize) {
                *s = true;
            }
        }
    }
    let dist = |p: [f32; 3]| len3([p[0] - center[0], p[1] - center[1], p[2] - center[2]]);
    let radius = atlas
        .prims
        .par_iter()
        .zip(surfel.par_iter())
        .take(geometry)
        .map(|(p, &is_surfel)| {
            if is_surfel {
                dist(p.p0) + len3(p.e1).max(len3(p.e2))
            } else {
                let add = |e: [f32; 3]| [p.p0[0] + e[0], p.p0[1] + e[1], p.p0[2] + e[2]];
                dist(p.p0).max(dist(add(p.e1))).max(dist(add(p.e2)))
            }
        })
        .reduce(|| 0.0_f32, f32::max);
    (center, radius)
}

/// Statistics of a baked atlas (timings are filled in by the caller).
pub(super) fn describe(atlas: &Arc<Atlas>) -> AssetInfo {
    let (fit_center, fit_radius) = fit_sphere(atlas);
    let bytes = std::mem::size_of_val(atlas.prims.as_slice())
        + std::mem::size_of_val(atlas.fragments.as_slice())
        + std::mem::size_of_val(atlas.atoms.as_slice());
    AssetInfo {
        import_ms: 0.0,
        bake_ms: 0.0,
        prims: atlas.prims.len().saturating_sub(atlas.atoms.len()) as u64,
        fragments: atlas.fragments.len() as u64,
        atoms: atlas.atoms.len() as u64,
        gpu_bytes: bytes as u64,
        total_area: atlas.total_area,
        fit_center,
        fit_radius,
    }
}
