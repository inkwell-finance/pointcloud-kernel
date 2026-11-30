//! Globally consistent normal orientation via deterministic kNN-MST dipole propagation.

use rayon::prelude::*;
use std::collections::VecDeque;

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

fn uf_union(parent: &mut [u32], rank: &mut [u8], a: u32, b: u32) -> bool {
    let mut ra = uf_find(parent, a);
    let mut rb = uf_find(parent, b);
    if ra == rb {
        return false;
    }
    if rank[ra as usize] < rank[rb as usize] {
        std::mem::swap(&mut ra, &mut rb);
    }
    parent[rb as usize] = ra;
    if rank[ra as usize] == rank[rb as usize] {
        rank[ra as usize] = rank[ra as usize].saturating_add(1);
    }
    true
}

fn canonical_flip(n: [f32; 3]) -> bool {
    if n[1].abs() > 1e-6 {
        n[1] < 0.0
    } else if n[2].abs() > 1e-6 {
        n[2] < 0.0
    } else {
        n[0] < 0.0
    }
}

fn dist2_f64(p: [f32; 3], c: [f64; 3]) -> f64 {
    let dx = f64::from(p[0]) - c[0];
    let dy = f64::from(p[1]) - c[1];
    let dz = f64::from(p[2]) - c[2];
    dx * dx + dy * dy + dz * dz
}

fn radial_flip(positions: &[[f32; 3]], normals: &[[f32; 3]], comp: &[u32], root: usize) -> bool {
    let len_f64 = comp.len() as f64;
    let mut c = [0.0f64; 3];
    for &u in comp {
        let p = positions[u as usize];
        c[0] += f64::from(p[0]) / len_f64;
        c[1] += f64::from(p[1]) / len_f64;
        c[2] += f64::from(p[2]) / len_f64;
    }

    let first = comp[0];
    let mut max_d2_u = first;
    let mut max_d2 = dist2_f64(positions[first as usize], c);
    let mut min_x_u = first;
    let mut max_x_u = first;
    let mut min_y_u = first;
    let mut max_y_u = first;
    let mut min_z_u = first;
    let mut max_z_u = first;

    for &u in &comp[1..] {
        let p = positions[u as usize];
        let d2 = dist2_f64(p, c);
        if d2 > max_d2 {
            max_d2 = d2;
            max_d2_u = u;
        }
        if p[0] < positions[min_x_u as usize][0] {
            min_x_u = u;
        }
        if p[0] > positions[max_x_u as usize][0] {
            max_x_u = u;
        }
        if p[1] < positions[min_y_u as usize][1] {
            min_y_u = u;
        }
        if p[1] > positions[max_y_u as usize][1] {
            max_y_u = u;
        }
        if p[2] < positions[min_z_u as usize][2] {
            min_z_u = u;
        }
        if p[2] > positions[max_z_u as usize][2] {
            max_z_u = u;
        }
    }

    let candidates = [
        max_d2_u, min_x_u, max_x_u, min_y_u, max_y_u, min_z_u, max_z_u,
    ];
    let mut best_abs = 1e-4f64;
    let mut best_dot = None;
    for cand in candidates {
        let p = positions[cand as usize];
        let dx = [
            f64::from(p[0]) - c[0],
            f64::from(p[1]) - c[1],
            f64::from(p[2]) - c[2],
        ];
        let d2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        if d2 <= 1e-12 || !d2.is_finite() {
            continue;
        }
        let inv_d = 1.0 / d2.sqrt();
        let n = normals[cand as usize];
        let align =
            (f64::from(n[0]) * dx[0] + f64::from(n[1]) * dx[1] + f64::from(n[2]) * dx[2]) * inv_d;
        let abs_align = align.abs();
        if abs_align > best_abs {
            best_abs = abs_align;
            best_dot = Some(align);
        }
    }

    match best_dot {
        Some(align) => align < 0.0,
        None => canonical_flip(normals[root]),
    }
}

/// Orients estimated surfel normals consistently across each kNN-MST connected component.
///
/// Components containing any `given_mask[i] == true` anchor propagate from those anchors without
/// modifying given normals. Unanchored components propagate from the lowest-index vertex and
/// orient outward from the component centroid using convex-hull extremal candidates (falling back
/// to the canonical half-space for planar, collinear, or 2-point components).
pub(crate) fn orient_normals(
    positions: &[[f32; 3]],
    nbrs: &[u32],
    kk: usize,
    given_mask: &[bool],
    normals: &mut [[f32; 3]],
) {
    let n = positions.len();
    if n <= 1 || kk == 0 {
        return;
    }

    // Build deterministic undirected edge tuples: (cost_bits, dist2_bits, u, v).
    let norms: &[[f32; 3]] = normals;
    let mut edges: Vec<(u32, u32, u32, u32)> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let start = i * kk;
            let slice = &nbrs[start..start + kk];
            slice.iter().filter_map(move |&nb_u32| {
                let j = nb_u32 as usize;
                if j == i || j >= n {
                    return None;
                }
                let (u, v) = if i < j {
                    (i as u32, j as u32)
                } else {
                    (j as u32, i as u32)
                };
                let d = dot(norms[u as usize], norms[v as usize])
                    .abs()
                    .clamp(0.0, 1.0);
                let cost = (1.0 - d).max(0.0);
                let cost_clean = if cost == 0.0 { 0.0 } else { cost };
                let d2 = dist2(positions[u as usize], positions[v as usize]);
                let d2_clean = if !d2.is_finite() {
                    f32::MAX
                } else if d2 <= 0.0 {
                    0.0
                } else {
                    d2
                };
                Some((cost_clean.to_bits(), d2_clean.to_bits(), u, v))
            })
        })
        .collect();
    edges.par_sort_unstable();

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank = vec![0u8; n];
    let mut mst_edges: Vec<(u32, u32)> = Vec::with_capacity(n - 1);
    let mut deg = vec![0usize; n];
    for &(_, _, u, v) in &edges {
        if uf_union(&mut parent, &mut rank, u, v) {
            mst_edges.push((u, v));
            deg[u as usize] += 1;
            deg[v as usize] += 1;
            if mst_edges.len() == n - 1 {
                break;
            }
        }
    }

    let mut adj_head = vec![0usize; n + 1];
    for i in 0..n {
        adj_head[i + 1] = adj_head[i] + deg[i];
    }
    let mut cursor = adj_head[..n].to_vec();
    let mut adj_to = vec![0u32; mst_edges.len() * 2];
    for &(u, v) in &mst_edges {
        let cu = cursor[u as usize];
        adj_to[cu] = v;
        cursor[u as usize] = cu + 1;
        let cv = cursor[v as usize];
        adj_to[cv] = u;
        cursor[v as usize] = cv + 1;
    }

    let mut visited = vec![false; n];
    let mut oriented = vec![false; n];
    let mut comp: Vec<u32> = Vec::new();
    let mut queue: VecDeque<u32> = VecDeque::new();

    for root in 0..n {
        if visited[root] {
            continue;
        }
        comp.clear();
        visited[root] = true;
        comp.push(root as u32);
        let mut idx = 0;
        while idx < comp.len() {
            let u = comp[idx] as usize;
            idx += 1;
            for &v in &adj_to[adj_head[u]..adj_head[u + 1]] {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    comp.push(v);
                }
            }
        }
        comp.sort_unstable();

        queue.clear();
        let has_anchors = comp.iter().any(|&u| given_mask[u as usize]);
        if has_anchors {
            for &u in &comp {
                if given_mask[u as usize] {
                    oriented[u as usize] = true;
                    queue.push_back(u);
                }
            }
            while let Some(u) = queue.pop_front() {
                let nu = normals[u as usize];
                for &v in &adj_to[adj_head[u as usize]..adj_head[u as usize + 1]] {
                    if !oriented[v as usize] {
                        oriented[v as usize] = true;
                        if !given_mask[v as usize] && dot(nu, normals[v as usize]) < 0.0 {
                            normals[v as usize] = normals[v as usize].map(|c| -c);
                        }
                        queue.push_back(v);
                    }
                }
            }
        } else {
            let r = comp[0];
            oriented[r as usize] = true;
            queue.push_back(r);
            while let Some(u) = queue.pop_front() {
                let nu = normals[u as usize];
                for &v in &adj_to[adj_head[u as usize]..adj_head[u as usize + 1]] {
                    if !oriented[v as usize] {
                        oriented[v as usize] = true;
                        if dot(nu, normals[v as usize]) < 0.0 {
                            normals[v as usize] = normals[v as usize].map(|c| -c);
                        }
                        queue.push_back(v);
                    }
                }
            }
            if radial_flip(positions, normals, &comp, r as usize) {
                for &u in &comp {
                    normals[u as usize] = normals[u as usize].map(|c| -c);
                }
            }
        }
    }
}
