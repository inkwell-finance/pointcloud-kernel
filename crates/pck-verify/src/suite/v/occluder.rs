//! Occluder-only measurements: depth agreement, back-layer leakage and the EDL toggle check.

use std::collections::{BTreeMap, HashMap};

use pck_core::asset::{MeshData, SceneAsset};

use super::fixture::{Fixture, Shot};
use crate::suite::{Compare, Row, SuiteReport};
use crate::verify::{depth_agreement, depth_agreement_counts, RefCamera, RefImage};
use pck_engine::error::EngineError;

/// Minimum distance from a reference depth edge for the depth-agreement rows, in pixels.
const EDGE_MARGIN_PX: u32 = 4;

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Triangle index lists of the connected components of `mesh`, vertices welded by position.
fn components(mesh: &MeshData) -> Vec<Vec<u32>> {
    let mut ids: HashMap<[u32; 3], usize> = HashMap::new();
    let rep: Vec<usize> = mesh
        .positions
        .iter()
        .map(|p| {
            let key = p.map(|c| (c + 0.0).to_bits());
            let next = ids.len();
            *ids.entry(key).or_insert(next)
        })
        .collect();
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    for t in mesh.indices.chunks_exact(3) {
        let a = find(&mut parent, rep[t[0] as usize]);
        for &v in &t[1..] {
            let b = find(&mut parent, rep[v as usize]);
            parent[b] = a;
        }
    }
    let mut out: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let root = find(&mut parent, rep[t[0] as usize]);
        out.entry(root).or_default().extend_from_slice(t);
    }
    out.into_values().collect()
}

/// Mean view depth of the vertices a triangle list uses.
fn mean_depth(mesh: &MeshData, indices: &[u32], cam: &RefCamera) -> f32 {
    let sum: f32 = indices
        .iter()
        .map(|&i| -(cam.view.transform_point3(mesh.positions[i as usize].into())).z)
        .sum();
    sum / indices.len().max(1) as f32
}

/// Splits the imported occluder asset into its front and back object: the two connected
/// components of the geometry (cube and sphere never touch); the back one has the larger mean
/// view depth.
pub(super) fn split(
    asset: &SceneAsset,
    cam: &RefCamera,
) -> Result<(SceneAsset, SceneAsset), EngineError> {
    if !asset.nodes.is_empty() {
        return Err(EngineError::Config(
            "the occluder fixture imported with a node hierarchy".into(),
        ));
    }
    let mut parts: Vec<(f32, SceneAsset)> = Vec::new();
    for mesh in &asset.meshes {
        for tris in components(mesh) {
            let depth = mean_depth(mesh, &tris, cam);
            let part = SceneAsset {
                meshes: vec![MeshData {
                    indices: tris,
                    ..mesh.clone()
                }],
                materials: asset.materials.clone(),
                textures: asset.textures.clone(),
                ..SceneAsset::default()
            };
            parts.push((depth, part));
        }
    }
    if parts.len() != 2 {
        return Err(EngineError::Config(format!(
            "the occluder fixture has {} connected objects, expected 2",
            parts.len()
        )));
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut it = parts.into_iter().map(|(_, a)| a);
    match (it.next(), it.next()) {
        (Some(front), Some(back)) => Ok((front, back)),
        _ => Err(EngineError::Config("occluder split failed".into())),
    }
}

/// Back-layer leakage: pixels where the reference shows the cube at the pixel centre (cube
/// coverage at least one half, cube nearer than the sphere) but the product's filled depth
/// matches the sphere's own reference depth within 1% (and not the cube's).
pub(super) fn leakage_pixels(front: &RefImage, back: &RefImage, filled: &[f32]) -> u64 {
    front
        .depth
        .iter()
        .zip(&back.depth)
        .zip(&front.coverage)
        .zip(filled)
        .filter(|(((c, s), cov), f)| {
            let (c, s, f) = (**c, **s, **f);
            **cov >= 0.5
                && c > 0.0
                && s > c
                && f > 0.0
                && (f - s).abs() <= 0.01 * s
                && (f - c).abs() > 0.01 * c
        })
        .count() as u64
}

/// The reference with its depth kept only where `keep(front_depth, back_depth)` holds, so the
/// region borders become reference depth edges and are excluded by the 4 px margin.
fn region(
    reference: &RefImage,
    parts: (&RefImage, &RefImage),
    keep: impl Fn(f32, f32) -> bool,
) -> RefImage {
    let depth = reference
        .depth
        .iter()
        .zip(parts.0.depth.iter().zip(&parts.1.depth))
        .map(|(d, (f, b))| if keep(*f, *b) { *d } else { 0.0 })
        .collect();
    RefImage {
        depth,
        ..reference.clone()
    }
}

/// Rows of the foreground height measured on the decoded reference mask `G`.
pub(super) fn height_rows(report: &mut SuiteReport, name: &str, reference: &RefImage) {
    let w = reference.width as usize;
    let rows: Vec<usize> = reference
        .coverage
        .iter()
        .enumerate()
        .filter(|(_, c)| **c >= 0.5)
        .map(|(p, _)| p / w)
        .collect();
    let height = match (rows.iter().min(), rows.iter().max()) {
        (Some(lo), Some(hi)) => (hi - lo + 1) as f64,
        _ => 0.0,
    };
    let want = 0.8 * f64::from(reference.height);
    report.push(Row::info(name, "reference mask height (px)", height));
    report.push(Row::new(
        name,
        "reference mask height error vs 0.8 H (px)",
        (height - want).abs(),
        1.0,
        Compare::AtMost,
    ));
}

/// Depth-agreement (whole image and per region), leakage and mask-height rows of the occluder
/// named `name`. Regions: front-exclusive (only the cube covers the pixel centre),
/// back-exclusive (only the sphere) and overlap (both); each is gated at 0.99 at 4 px from
/// edges.
pub(super) fn depth_rows(
    report: &mut SuiteReport,
    name: &str,
    reference: &RefImage,
    parts: (&RefImage, &RefImage),
    shot: &Shot,
) {
    report.push(Row::new(
        name,
        "depth agreement (>=4 px from edges, 1%)",
        depth_agreement(reference, &shot.filled, EDGE_MARGIN_PX),
        0.99,
        Compare::AtLeast,
    ));
    type Keep = fn(f32, f32) -> bool;
    let regions: [(&str, Keep); 3] = [
        ("front-exclusive", |f, b| f > 0.0 && b <= 0.0),
        ("back-exclusive", |f, b| b > 0.0 && f <= 0.0),
        ("overlap", |f, b| f > 0.0 && b > 0.0),
    ];
    for (label, keep) in regions {
        let masked = region(reference, parts, keep);
        let pixels = masked.depth.iter().filter(|d| **d > 0.0).count();
        let (ok, compared) = depth_agreement_counts(&masked, &shot.filled, EDGE_MARGIN_PX);
        let agreement = if compared == 0 {
            f64::NAN
        } else {
            ok as f64 / compared as f64
        };
        report.push(Row::info(
            name,
            &format!("{label} region pixels"),
            pixels as f64,
        ));
        // An empty or tiny region must fail, not pass: the agreement below is NaN when empty.
        report.push(Row::new(
            name,
            &format!("{label} region pixels compared (>=4 px from edges)"),
            compared as f64,
            2000.0,
            Compare::AtLeast,
        ));
        report.push(Row::new(
            name,
            &format!("depth agreement, {label} (>=4 px from edges, 1%)"),
            agreement,
            0.99,
            Compare::AtLeast,
        ));
    }
    report.push(Row::new(
        name,
        "back-layer leakage pixels",
        leakage_pixels(parts.0, parts.1, &shot.filled) as f64,
        0.0,
        Compare::Exactly,
    ));
    height_rows(report, name, reference);
}

/// Pixels within two pixels (Chebyshev) of a cube/sphere depth step of the reference: a pixel
/// and a neighbour that both have depth and differ by more than 1%.
fn step_band(reference: &RefImage) -> Vec<bool> {
    let (w, h) = (reference.width as i64, reference.height as i64);
    let d = &reference.depth;
    let mut band = vec![false; d.len()];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if d[p] <= 0.0 {
                continue;
            }
            let step = (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        return false;
                    }
                    let n = d[(ny * w + nx) as usize];
                    n > 0.0 && (d[p] - n).abs() > 0.01 * d[p].min(n)
                })
            });
            if step {
                for by in (y - 2).max(0)..=(y + 2).min(h - 1) {
                    for bx in (x - 2).max(0)..=(x + 2).min(w - 1) {
                        band[(by * w + bx) as usize] = true;
                    }
                }
            }
        }
    }
    band
}

fn mean_luminance(linear: &[[f32; 4]], band: &[bool]) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0u64);
    for (c, _) in linear.iter().zip(band).filter(|(_, b)| **b) {
        sum += 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// EDL toggle check on the occluder: `first` is the frame with the shipped settings (EDL off).
/// Turns EDL on, measures the luminance change in the depth-step band, turns it off again and
/// compares the output bytes with `first`.
pub(super) fn edl_rows(
    fx: &mut Fixture,
    report: &mut SuiteReport,
    name: &str,
    reference: &RefImage,
    first: &Shot,
) -> Result<(), EngineError> {
    let base = fx.render.clone();
    fx.engine.set_render(pck_engine::scene::RenderDesc {
        edl: true,
        ..base.clone()
    })?;
    let on = fx.shoot()?;
    fx.engine.set_render(base)?;
    let off_again = fx.shoot()?;
    let band = step_band(reference);
    let lum_off = mean_luminance(&first.linear, &band);
    let lum_on = mean_luminance(&on.linear, &band);
    let band_px = band.iter().filter(|b| **b).count();
    report.push(Row::info(name, "EDL step-band pixels", band_px as f64));
    report.push(Row::info(name, "step-band luminance, EDL off", lum_off));
    report.push(Row::info(name, "step-band luminance, EDL on", lum_on));
    report.push(Row::new(
        name,
        "EDL darkening of step band (linear)",
        lum_off - lum_on,
        1.0 / 255.0,
        Compare::AtLeast,
    ));
    let differing = first
        .pixels
        .iter()
        .zip(&off_again.pixels)
        .filter(|(a, b)| a != b)
        .count()
        + first.pixels.len().abs_diff(off_again.pixels.len());
    report.push(Row::new(
        name,
        "bytes differing after toggling EDL back",
        differing as f64,
        0.0,
        Compare::Exactly,
    ));
    Ok(())
}
