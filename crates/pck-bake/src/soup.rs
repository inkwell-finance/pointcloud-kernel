//! Flattens a [`SceneAsset`] into a Hilbert-sorted soup of triangle and surfel prims.

use crate::error::BakeError;
use crate::hilbert::hilbert_order_by;
use crate::subdivide::{par_concat, sample_texture, subdivide, tri_area, Tri};
use crate::surfel::{estimate_surfels, tangent_frame};
use crate::types::{BakeOptions, PointMass, Soup};
use glam::{Mat3, Mat4, Vec3};
use pck_core::abi::{GpuPrim, NONE};
use pck_core::asset::{Geometry, MeshData, PointData, SceneAsset};
use pck_core::math::{
    oct_encode, pack_prim_linear_flags, pack_rgb9e5, pack_rgba8, srgb_to_linear,
    unpack_color_linear, Aabb,
};
use rayon::prelude::*;

/// A point set in world space.
struct PointSet<'a> {
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    radii: Option<Vec<f32>>,
    colors: Option<&'a [[u8; 4]]>,
    weight: f32,
}

fn normalized(v: Vec3) -> Option<Vec3> {
    let l = v.length();
    (l.is_finite() && l > 0.0).then(|| v / l)
}

fn mesh_tris(mesh: &MeshData, asset: &SceneAsset, world: &Mat4) -> Vec<Tri> {
    let m3 = Mat3::from_mat4(*world);
    let det = m3.determinant();
    if !det.is_finite() || det == 0.0 {
        return Vec::new();
    }
    let nm = m3.inverse().transpose();
    let handed = if det < 0.0 { -1.0 } else { 1.0 };
    let material = mesh.material.and_then(|m| asset.materials.get(m));
    let base = material.map_or([1.0; 4], |m| m.base_color);
    let tex = match (material.and_then(|m| m.base_color_texture), &mesh.uvs) {
        (Some(t), Some(_)) => t as u32,
        _ => NONE,
    };
    let wpos: Vec<Vec3> = mesh
        .positions
        .par_iter()
        .map(|&p| world.transform_point3(Vec3::from(p)))
        .collect();
    let wnrm: Option<Vec<Vec3>> = mesh.normals.as_ref().map(|ns| {
        ns.par_iter()
            .map(|&n| normalized(nm * Vec3::from(n)).unwrap_or(Vec3::ZERO))
            .collect()
    });
    let vertex_color = |i: usize| -> [f32; 4] {
        let v = mesh
            .colors
            .as_ref()
            .map_or([1.0; 4], |c| unpack_color_linear(pack_rgba8(c[i])));
        [0, 1, 2, 3].map(|k| v[k] * base[k])
    };
    (0..mesh.indices.len() / 3)
        .into_par_iter()
        .filter_map(|t| {
            let idx = [0, 1, 2].map(|k| mesh.indices[3 * t + k] as usize);
            let p = idx.map(|i| wpos[i]);
            let face = normalized((p[1] - p[0]).cross(p[2] - p[0])).map(|f| f * handed);
            let tri = Tri {
                p: p.map(|v| v.to_array()),
                n: [0, 1, 2].map(|k| {
                    let vn = wnrm.as_ref().map(|w| w[idx[k]]).and_then(normalized);
                    vn.or(face).unwrap_or(Vec3::Z).to_array()
                }),
                uv: idx.map(|i| mesh.uvs.as_ref().map_or([0.0; 2], |u| u[i])),
                c: idx.map(vertex_color),
                tex,
                weight: mesh.weight,
            };
            let area = tri_area(&tri);
            (area.is_finite() && area > 1e-20 && face.is_some()).then_some(tri)
        })
        .collect()
}

/// Whether `world` is an invertible, finite transform.
fn invertible(world: &Mat4) -> bool {
    let det = Mat3::from_mat4(*world).determinant();
    det.is_finite() && det != 0.0
}

fn point_set<'a>(data: &'a PointData, world: &Mat4) -> Option<PointSet<'a>> {
    if !invertible(world) {
        return None;
    }
    let m3 = Mat3::from_mat4(*world);
    let nm = m3.inverse().transpose();
    let scale = m3.determinant().abs().cbrt();
    Some(PointSet {
        positions: data
            .positions
            .par_iter()
            .map(|&p| world.transform_point3(Vec3::from(p)).to_array())
            .collect(),
        normals: data.normals.as_ref().map(|ns| {
            ns.par_iter()
                .map(|&n| {
                    normalized(nm * Vec3::from(n))
                        .unwrap_or(Vec3::ZERO)
                        .to_array()
                })
                .collect()
        }),
        radii: data
            .radii
            .as_ref()
            .map(|rs| rs.par_iter().map(|r| r * scale).collect()),
        colors: data.colors.as_deref(),
        weight: data.weight,
    })
}

fn tri_prim(t: &Tri, textures: &[pck_core::asset::Texture]) -> GpuPrim {
    let rgba = |v: usize| -> [f32; 4] {
        let tc = match textures.get(t.tex as usize) {
            Some(tex) if t.tex != NONE => sample_texture(tex, t.uv[v]),
            _ => [1.0; 4],
        };
        [0, 1, 2, 3].map(|k| t.c[v][k] * tc[k])
    };
    let c = [rgba(0), rgba(1), rgba(2)];
    let qa = |a: f32| (a.clamp(0.0, 1.0) * 255.0).round() as u8;
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    GpuPrim {
        p0: t.p[0],
        c0: pack_rgb9e5([c[0][0], c[0][1], c[0][2]]),
        e1: sub(t.p[1], t.p[0]),
        c1: pack_rgb9e5([c[1][0], c[1][1], c[1][2]]),
        e2: sub(t.p[2], t.p[0]),
        c2: pack_rgb9e5([c[2][0], c[2][1], c[2][2]]),
        n0: oct_encode(t.n[0]),
        n1: oct_encode(t.n[1]),
        n2: oct_encode(t.n[2]),
        flags: pack_prim_linear_flags([qa(c[0][3]), qa(c[1][3]), qa(c[2][3])]),
    }
}

/// Prims, masses and bounds of one surfelised point set.
struct SurfelPart {
    prims: Vec<GpuPrim>,
    mass: Vec<f64>,
    bounds: Aabb,
}

fn surfel_part(set: &PointSet, opts: &BakeOptions) -> Result<SurfelPart, BakeError> {
    let s = estimate_surfels(
        &set.positions,
        set.normals.as_deref(),
        set.radii.as_deref(),
        opts.surfel_k,
    )?;
    let default_col = pack_rgb9e5([1.0, 1.0, 1.0]);
    let default_flags = pack_prim_linear_flags([255, 255, 255]);
    let prims: Vec<GpuPrim> = set
        .positions
        .par_iter()
        .zip(&s.normals)
        .zip(&s.radii)
        .enumerate()
        .map(|(i, ((&p, &n), &r))| {
            let (t1, t2) = tangent_frame(n);
            let (color, flags) = match set.colors {
                Some(cs) => {
                    let c = cs[i];
                    let rgb = [0, 1, 2].map(|k| srgb_to_linear(f32::from(c[k]) / 255.0));
                    (pack_rgb9e5(rgb), pack_prim_linear_flags([c[3]; 3]))
                }
                None => (default_col, default_flags),
            };
            let en = oct_encode(n);
            GpuPrim {
                p0: p,
                c0: color,
                e1: t1.map(|v| v * r),
                c1: color,
                e2: t2.map(|v| v * r),
                c2: color,
                n0: en,
                n1: en,
                n2: en,
                flags,
            }
        })
        .collect();
    let mass: Vec<f64> = s
        .radii
        .par_iter()
        .map(|&r| match opts.point_mass {
            PointMass::Area => {
                std::f64::consts::PI * f64::from(r) * f64::from(r) * f64::from(set.weight)
            }
            PointMass::Equal => f64::from(set.weight),
        })
        .collect();
    let bounds = set
        .positions
        .par_iter()
        .zip(&s.radii)
        .map(|(p, &r)| Aabb {
            min: p.map(|v| v - r),
            max: p.map(|v| v + r),
        })
        .reduce(|| Aabb::EMPTY, |a, b| a.union(&b));
    Ok(SurfelPart {
        prims,
        mass,
        bounds,
    })
}

fn prim_bounds(p: &GpuPrim, surfel: bool, radius: f32) -> Aabb {
    if surfel {
        Aabb {
            min: p.p0.map(|v| v - radius),
            max: p.p0.map(|v| v + radius),
        }
    } else {
        let v1 = [0, 1, 2].map(|k| p.p0[k] + p.e1[k]);
        let v2 = [0, 1, 2].map(|k| p.p0[k] + p.e2[k]);
        Aabb::from_points([p.p0, v1, v2])
    }
}

fn centroid(p: &GpuPrim, surfel: bool) -> [f32; 3] {
    if surfel {
        p.p0
    } else {
        [0, 1, 2].map(|k| p.p0[k] + (p.e1[k] + p.e2[k]) / 3.0)
    }
}

/// Flattens `asset` into a Hilbert-sorted [`Soup`] of triangle and surfel prims.
///
/// Triangles are subdivided to at most `total_area / (prims_per_leaf * 2^atoms_log2)` each (and to
/// 8 texels when `opts.texel_subdivide`). Input is never decimated: if it already exceeds
/// `opts.max_prims` this is an error.
pub fn build_soup(asset: &SceneAsset, opts: &BakeOptions) -> Result<Soup, BakeError> {
    asset.validate()?;
    if !(1..=20).contains(&opts.atoms_log2) {
        return Err(BakeError::InvalidOption(format!(
            "atoms_log2 {} outside 1..=20",
            opts.atoms_log2
        )));
    }
    if !(0.25..=16.0).contains(&opts.prims_per_leaf) {
        return Err(BakeError::InvalidOption(format!(
            "prims_per_leaf {} outside 0.25..=16",
            opts.prims_per_leaf
        )));
    }
    let mut tris: Vec<Tri> = Vec::new();
    let mut npoints = 0usize;
    let instances = asset.instances();
    for (geometry, world) in &instances {
        match *geometry {
            Geometry::Mesh(k) => tris.extend(mesh_tris(&asset.meshes[k], asset, world)),
            Geometry::Points(k) if invertible(world) => npoints += asset.points[k].positions.len(),
            Geometry::Points(_) => {}
        }
    }
    if tris.is_empty() && npoints == 0 {
        return Err(BakeError::Empty);
    }
    if tris.len() + npoints > opts.max_prims {
        return Err(BakeError::InvalidOption(format!(
            "input has {} primitives ({} triangles + {} points), exceeding max_prims {}",
            tris.len() + npoints,
            tris.len(),
            npoints,
            opts.max_prims
        )));
    }
    let total_area: f64 = tris.iter().map(tri_area).sum();
    let max_area =
        total_area / (f64::from(opts.prims_per_leaf) * f64::from(1u32 << opts.atoms_log2));
    let limit = opts.texel_subdivide.then_some(8.0);
    let tris = subdivide(
        tris,
        max_area,
        &asset.textures,
        limit,
        opts.max_prims.saturating_sub(npoints),
    );

    // Parts in order: all triangles, then each point set (flag = is_surfel).
    let mut prim_parts: Vec<Vec<GpuPrim>> = Vec::new();
    let mut mass_parts: Vec<Vec<f64>> = Vec::new();
    let mut flags: Vec<(usize, bool)> = Vec::new();
    let mut bounds = Aabb::EMPTY;
    if !tris.is_empty() {
        let tri_prims: Vec<GpuPrim> = tris
            .par_iter()
            .map(|t| tri_prim(t, &asset.textures))
            .collect();
        let tri_mass: Vec<f64> = tris
            .par_iter()
            .map(|t| tri_area(t) * f64::from(t.weight))
            .collect();
        bounds = tri_prims
            .par_iter()
            .map(|p| prim_bounds(p, false, 0.0))
            .reduce(|| Aabb::EMPTY, |a, b| a.union(&b));
        flags.push((tri_prims.len(), false));
        prim_parts.push(tri_prims);
        mass_parts.push(tri_mass);
    }
    drop(tris);
    for (geometry, world) in &instances {
        let Geometry::Points(k) = *geometry else {
            continue;
        };
        let Some(set) = point_set(&asset.points[k], world).filter(|s| !s.positions.is_empty())
        else {
            continue;
        };
        let part = surfel_part(&set, opts)?;
        drop(set);
        bounds = bounds.union(&part.bounds);
        flags.push((part.prims.len(), true));
        prim_parts.push(part.prims);
        mass_parts.push(part.mass);
    }
    let zero_prim: GpuPrim = bytemuck::Zeroable::zeroed();
    let mut prims = par_concat(prim_parts, zero_prim);
    let mut mass = par_concat(mass_parts, 0.0);
    let mut surfel: Vec<bool> = Vec::with_capacity(prims.len());
    for (len, flag) in flags {
        surfel.resize(surfel.len() + len, flag);
    }
    // Keep only prims with positive finite mass (never triggers for well-formed input).
    if !mass.par_iter().all(|m| m.is_finite() && *m > 0.0) {
        let keep: Vec<usize> = (0..prims.len())
            .into_par_iter()
            .filter(|&i| mass[i].is_finite() && mass[i] > 0.0)
            .collect();
        prims = keep.iter().map(|&i| prims[i]).collect();
        surfel = keep.iter().map(|&i| surfel[i]).collect();
        mass = keep.iter().map(|&i| mass[i]).collect();
        bounds = prims
            .par_iter()
            .zip(&surfel)
            .map(|(p, &s)| {
                let r = (p.e1[0] * p.e1[0] + p.e1[1] * p.e1[1] + p.e1[2] * p.e1[2]).sqrt();
                prim_bounds(p, s, r)
            })
            .reduce(|| Aabb::EMPTY, |a, b| a.union(&b));
    }
    if prims.is_empty() {
        return Err(BakeError::Empty);
    }

    let order = hilbert_order_by(prims.len(), &bounds, |i| centroid(&prims[i], surfel[i]));
    // Room for the 2M - 1 proxy prims that the atlas appends, so bake never reallocates.
    let mut sorted: Vec<GpuPrim> = Vec::with_capacity(prims.len() + (2usize << opts.atoms_log2));
    sorted.par_extend(order.par_iter().map(|&i| prims[i as usize]));
    drop(prims);
    let sorted_surfel: Vec<bool> = order.par_iter().map(|&i| surfel[i as usize]).collect();
    let sorted_mass: Vec<f64> = order.par_iter().map(|&i| mass[i as usize]).collect();
    Ok(Soup {
        prims: sorted,
        surfel: sorted_surfel,
        mass: sorted_mass,
        bounds,
    })
}
