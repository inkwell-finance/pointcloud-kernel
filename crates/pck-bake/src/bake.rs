//! Atlas baking: equal-mass leaves, bounding hierarchy, proxies and cones.

use crate::atoms::{bounding_sphere, cut_leaves, fragment_points, Leaves};
use crate::error::BakeError;
use crate::proxy::{cone, fragment_moments, proxy_prim, Moments};
use crate::soup::build_soup;
use crate::types::{BakeOptions, Soup};
use pck_core::abi::{GpuAtom, GpuFragment, GpuPrim, PRIM_SURFEL};
use pck_core::asset::SceneAsset;
use pck_core::atlas::Atlas;
use pck_core::math::{oct_decode, sphere_merge};
use pck_core::sample::sample_prim;
use rayon::prelude::*;

/// Relative inflation of every bounding sphere.
const INFLATE: f32 = 1e-5;

fn check_options(opts: &BakeOptions) -> Result<(), BakeError> {
    if !(1..=20).contains(&opts.atoms_log2) {
        return Err(BakeError::InvalidOption(format!(
            "atoms_log2 must be in 1..=20, got {}",
            opts.atoms_log2
        )));
    }
    if opts.surfel_k < 3 {
        return Err(BakeError::InvalidOption(format!(
            "surfel_k must be at least 3, got {}",
            opts.surfel_k
        )));
    }
    if !(0.25..=16.0).contains(&opts.prims_per_leaf) {
        return Err(BakeError::InvalidOption(format!(
            "prims_per_leaf must be in 0.25..=16, got {}",
            opts.prims_per_leaf
        )));
    }
    Ok(())
}

/// Bakes `asset` into an atlas: flatten, subdivide, estimate surfels, sort, then [`bake_soup`].
/// Runs inside a pool of `opts.threads` workers (0 = the global pool); the result does not
/// depend on the thread count.
pub fn bake_asset(asset: &SceneAsset, opts: &BakeOptions) -> Result<Atlas, BakeError> {
    check_options(opts)?;
    let run = || {
        let soup = build_soup(asset, opts)?;
        bake_soup_owned(soup, opts)
    };
    if opts.threads == 0 {
        return run();
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads)
        .build()
        .map_err(|e| BakeError::InvalidOption(format!("cannot build thread pool: {e}")))?;
    pool.install(run)
}

struct LeafData {
    sphere: [f32; 4],
    moments: Moments,
}

/// Bounding sphere and moments of one leaf.
///
/// Moments are exact per fragment ([`fragment_moments`]). `cos_min` uses a 4 x 4 midpoint grid
/// of sample normals per fragment: the smallest dot with the final mean normal.
fn leaf_data(soup: &Soup, leaves: &Leaves, k: usize) -> Result<LeafData, BakeError> {
    let (start, count) = leaves.ranges.get(k).copied().unwrap_or((0, 0));
    let frags = leaves
        .fragments
        .get(start as usize..(start + count) as usize)
        .unwrap_or(&[]);
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut samples = Vec::with_capacity(frags.len() * 16);
    let mut moments = Moments::default();
    for f in frags {
        let pi = f.prim as usize;
        let (Some(prim), Some(&surfel), Some(&mass)) =
            (soup.prims.get(pi), soup.surfel.get(pi), soup.mass.get(pi))
        else {
            continue;
        };
        points.extend(fragment_points(prim, surfel, f));
        moments = Moments::merge(&moments, &fragment_moments(prim, surfel, f.s0, f.s1, mass));
        if surfel {
            samples.push(oct_decode(prim.n0));
        } else {
            for q in 0..4u8 {
                let s = f.s0 + (f.s1 - f.s0) * (f32::from(q) + 0.5) * 0.25;
                for r2 in [0.125f32, 0.375, 0.625, 0.875] {
                    samples.push(sample_prim(prim, false, s, r2).normal);
                }
            }
        }
    }
    let mean = moments.sum_n;
    let len = (mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2]).sqrt();
    moments.cos_min = if len > 1e-6 * moments.mass && len > 0.0 {
        let m = [mean[0] / len, mean[1] / len, mean[2] / len];
        samples
            .iter()
            .map(|n| m[0] * f64::from(n[0]) + m[1] * f64::from(n[1]) + m[2] * f64::from(n[2]))
            .fold(1.0f64, f64::min) as f32
    } else {
        -1.0
    };
    let mut sphere = bounding_sphere(&points)?;
    sphere[3] *= 1.0 + INFLATE;
    Ok(LeafData { sphere, moments })
}

fn node_atom(
    geo: usize,
    index: usize,
    sphere: [f32; 4],
    range: (u32, u32),
    m: &Moments,
) -> Result<GpuAtom, BakeError> {
    let proxy = u32::try_from(geo + index)
        .map_err(|_| BakeError::InvalidOption("too many prims".into()))?;
    Ok(GpuAtom {
        center: [sphere[0], sphere[1], sphere[2]],
        radius: sphere[3],
        frag_start: range.0,
        frag_count: range.1,
        proxy_prim: proxy,
        cone: cone(m),
    })
}

/// Cuts a [`Soup`] into `2^atoms_log2` equal-mass leaves and builds the hierarchy, proxies
/// and cones. Output is identical for any rayon thread count.
pub fn bake_soup(soup: &Soup, opts: &BakeOptions) -> Result<Atlas, BakeError> {
    bake_soup_owned(soup.clone(), opts)
}

/// [`bake_soup`] taking the soup by value, so its prim vector becomes the atlas prim vector
/// without a copy.
pub fn bake_soup_owned(soup: Soup, opts: &BakeOptions) -> Result<Atlas, BakeError> {
    check_options(opts)?;
    if soup.surfel.len() != soup.prims.len() || soup.mass.len() != soup.prims.len() {
        return Err(BakeError::Atlas(
            "soup prims, surfel flags and masses differ in length".into(),
        ));
    }
    let mut leaves = cut_leaves(&soup.mass, opts.atoms_log2)?;
    let m = leaves.ranges.len();
    let geo = soup.prims.len();
    if geo + 2 * m >= PRIM_SURFEL as usize {
        return Err(BakeError::InvalidOption("too many prims".into()));
    }
    let data: Vec<LeafData> = (0..m)
        .into_par_iter()
        .map(|k| leaf_data(&soup, &leaves, k))
        .collect::<Result<_, BakeError>>()?;

    // Leaves, then one parallel pass per hierarchy level. Atoms and proxies are laid out
    // level by level, so a node's index is its position in the concatenation.
    let mut nodes: Vec<(GpuAtom, GpuPrim)> = data
        .par_iter()
        .zip(leaves.ranges.par_iter())
        .enumerate()
        .map(|(i, (d, &range))| {
            Ok((
                node_atom(geo, i, d.sphere, range, &d.moments)?,
                proxy_prim(&d.moments)?,
            ))
        })
        .collect::<Result<_, BakeError>>()?;
    nodes.reserve(m - 1);
    let mut level: Vec<Moments> = data.into_par_iter().map(|d| d.moments).collect();
    let (mut off, mut len) = (0usize, m);
    while len > 1 {
        let base = nodes.len();
        let made: Vec<(GpuAtom, GpuPrim, Moments)> = level
            .par_chunks_exact(2)
            .enumerate()
            .map(|(g, pair)| {
                let l = nodes[off + 2 * g].0;
                let r = nodes[off + 2 * g + 1].0;
                let mut sphere = sphere_merge(
                    [l.center[0], l.center[1], l.center[2], l.radius],
                    [r.center[0], r.center[1], r.center[2], r.radius],
                );
                sphere[3] *= 1.0 + INFLATE;
                let mom = Moments::merge(&pair[0], &pair[1]);
                let range = (l.frag_start, l.frag_count + r.frag_count);
                Ok((
                    node_atom(geo, base + g, sphere, range, &mom)?,
                    proxy_prim(&mom)?,
                    mom,
                ))
            })
            .collect::<Result<_, BakeError>>()?;
        level = made.iter().map(|x| x.2).collect();
        nodes.extend(made.into_iter().map(|x| (x.0, x.1)));
        off += len;
        len /= 2;
    }
    let (atoms, proxies): (Vec<GpuAtom>, Vec<GpuPrim>) = nodes.into_iter().unzip();

    leaves.fragments.par_iter_mut().for_each(|f| {
        if soup.surfel.get(f.prim as usize).copied().unwrap_or(false) {
            f.prim |= PRIM_SURFEL;
        }
    });
    let total_area: f64 = soup.mass.iter().sum();
    let bounds = soup.bounds;
    let mut prims = soup.prims;
    prims.extend(proxies);
    let mut atlas = Atlas {
        prims,
        fragments: leaves.fragments,
        atoms,
        atoms_log2: opts.atoms_log2,
        bounds,
        total_area,
        content_hash: 0,
    };
    atlas.content_hash = content_hash(&atlas);
    atlas
        .validate()
        .map_err(|e| BakeError::Atlas(e.to_string()))?;
    Ok(atlas)
}

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
/// Bytes per independently hashed chunk of [`content_hash`].
const HASH_CHUNK: usize = 1 << 16;

fn fnv_bytes(h: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}

/// FNV-1a over the little-endian 8-byte words of `bytes`, then over the remaining bytes.
fn fnv_words(bytes: &[u8]) -> u64 {
    let words = bytes.chunks_exact(8);
    let tail = words.remainder();
    let h = words.fold(FNV_OFFSET, |h, w| {
        let mut a = [0u8; 8];
        a.copy_from_slice(w);
        (h ^ u64::from_le_bytes(a)).wrapping_mul(FNV_PRIME)
    });
    fnv_bytes(h, tail)
}

/// Hash of one array: its length, then the chunk hashes in chunk order.
fn hash_array(h: u64, bytes: &[u8]) -> u64 {
    let chunks: Vec<u64> = bytes.par_chunks(HASH_CHUNK).map(fnv_words).collect();
    let h = fnv_bytes(h, &(bytes.len() as u64).to_le_bytes());
    chunks.iter().fold(h, |h, c| fnv_bytes(h, &c.to_le_bytes()))
}

/// Order-defined 64-bit hash of the bytes of `prims`, `fragments` and `atoms`, in that order.
///
/// Each array is cut into fixed 64 KiB chunks; every chunk is hashed in parallel with
/// FNV-1a over 8-byte little-endian words (remaining bytes bytewise), and the chunk hashes
/// are folded in chunk order with FNV-1a after the array's byte length. The value depends
/// only on the data, never on the thread count.
pub fn content_hash(atlas: &Atlas) -> u64 {
    let h = hash_array(
        FNV_OFFSET,
        bytemuck::cast_slice::<GpuPrim, u8>(&atlas.prims),
    );
    let h = hash_array(h, bytemuck::cast_slice::<GpuFragment, u8>(&atlas.fragments));
    hash_array(h, bytemuck::cast_slice::<GpuAtom, u8>(&atlas.atoms))
}
