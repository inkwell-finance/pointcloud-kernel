//! RUBRIC §3 image metrics against a [`RefImage`].

use super::RefImage;

/// Silhouette and colour metrics of a rendering against the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    /// `|G|`: reference pixels with coverage >= 0.5.
    pub g_pixels: u64,
    /// `|S|`: pixels with filled depth > 0.
    pub s_pixels: u64,
    /// `|G \ S| / |G|` (0 when `G` is empty).
    pub hole_fraction: f64,
    /// `|S and G| / |S or G|` (1 when both are empty).
    pub iou: f64,
    /// `10 log10(1 / MSE)` over `S or G`; infinity for zero MSE.
    pub psnr_db: f64,
    /// `|G and {depth_raw > 0}| / |G|` (1 when `G` is empty).
    pub raw_coverage: f64,
}

/// PSNR with peak 1; infinity for non-positive MSE.
pub fn psnr(mse: f64) -> f64 {
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        -10.0 * mse.log10()
    }
}

/// Exact sRGB encode of a linear value, rounded to the nearest 8-bit code.
pub fn srgb_patch_code(linear: f32) -> u8 {
    let l = f64::from(linear).clamp(0.0, 1.0);
    let e = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (e * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Sum of squared RGB differences (the alpha of `a` is ignored).
fn sq_err(a: &[f32; 4], b: &[f32; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum()
}

fn in_g(reference: &RefImage, p: usize) -> bool {
    reference.coverage[p] >= 0.5
}

/// Computes [`Metrics`]; `depth_filled` is the default depth-aware fill, `depth_raw` the pre-fill depth.
pub fn metrics(
    reference: &RefImage,
    color_linear: &[[f32; 4]],
    depth_filled: &[f32],
    depth_raw: &[f32],
) -> Metrics {
    let n = reference.color.len();
    let (mut g, mut s, mut both, mut raw) = (0u64, 0u64, 0u64, 0u64);
    let mut sq = 0.0f64;
    for p in 0..n {
        let (gp, sp) = (in_g(reference, p), depth_filled[p] > 0.0);
        g += u64::from(gp);
        s += u64::from(sp);
        both += u64::from(gp && sp);
        raw += u64::from(gp && depth_raw[p] > 0.0);
        if gp || sp {
            let c = if sp { color_linear[p] } else { [0.0; 4] };
            sq += sq_err(&c, &reference.color[p]);
        }
    }
    let union = g + s - both;
    let mse = if union == 0 {
        0.0
    } else {
        sq / (3.0 * union as f64)
    };
    Metrics {
        g_pixels: g,
        s_pixels: s,
        hole_fraction: if g == 0 {
            0.0
        } else {
            (g - both) as f64 / g as f64
        },
        iou: if union == 0 {
            1.0
        } else {
            both as f64 / union as f64
        },
        psnr_db: psnr(mse),
        raw_coverage: if g == 0 { 1.0 } else { raw as f64 / g as f64 },
    }
}

/// Chebyshev dilation of a boolean mask by `r` pixels (separable).
fn dilate(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (lo, hi) = (x.saturating_sub(r), (x + r).min(w - 1));
            tmp[y * w + x] = mask[y * w + lo..=y * w + hi].iter().any(|&b| b);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (lo..=hi).any(|yy| tmp[yy * w + x]);
        }
    }
    out
}

/// MSE over `G` plus a ring of `ring_px` exterior pixels (Chebyshev distance), per channel.
pub fn mse_ring(reference: &RefImage, color_linear: &[[f32; 4]], ring_px: u32) -> f64 {
    let (w, h) = (reference.width as usize, reference.height as usize);
    let g: Vec<bool> = (0..w * h).map(|p| in_g(reference, p)).collect();
    let region = dilate(&g, w, h, ring_px as usize);
    let mut sq = 0.0f64;
    let mut count = 0u64;
    for (p, _) in region.iter().enumerate().filter(|(_, &r)| r) {
        count += 1;
        sq += sq_err(&color_linear[p], &reference.color[p]);
    }
    if count == 0 {
        f64::NAN
    } else {
        sq / (3.0 * count as f64)
    }
}

/// `(agreeing, compared)` pixel counts: pixels at least `edge_margin_px` from any reference
/// depth edge whose depth is within 1% of the reference. An edge pixel differs from an
/// 8-neighbour by more than 1% or has exactly one empty member in a neighbour pair.
pub fn depth_agreement_counts(
    reference: &RefImage,
    depth: &[f32],
    edge_margin_px: u32,
) -> (u64, u64) {
    let (w, h) = (reference.width as usize, reference.height as usize);
    let rd = &reference.depth;
    let mut edge = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = rd[y * w + x];
            for (dy, dx) in (-1i64..=1).flat_map(|a| (-1i64..=1).map(move |b| (a, b))) {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if (dx == 0 && dy == 0) || nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let n = rd[ny as usize * w + nx as usize];
                let differs = if d > 0.0 && n > 0.0 {
                    (d - n).abs() > 0.01 * d.min(n)
                } else {
                    (d > 0.0) != (n > 0.0)
                };
                if differs {
                    edge[y * w + x] = true;
                }
            }
        }
    }
    let near_edge = match edge_margin_px {
        0 => vec![false; w * h],
        m => dilate(&edge, w, h, m as usize - 1),
    };
    let (mut total, mut ok) = (0u64, 0u64);
    for ((&r, &e), &d) in rd.iter().zip(&near_edge).zip(depth) {
        if r > 0.0 && !e {
            total += 1;
            ok += u64::from(d > 0.0 && (d - r).abs() <= 0.01 * r);
        }
    }
    (ok, total)
}

/// [`depth_agreement_counts`] as a fraction; NaN (which never passes a threshold) when no
/// reference pixel qualifies, so an empty region cannot produce a passing value.
pub fn depth_agreement(reference: &RefImage, depth: &[f32], edge_margin_px: u32) -> f64 {
    let (ok, total) = depth_agreement_counts(reference, depth, edge_margin_px);
    if total == 0 {
        f64::NAN
    } else {
        ok as f64 / total as f64
    }
}

/// RMS over channels and the reference foreground union of
/// `(I_f - I_{f-1}) - (GT_f - GT_{f-1})`; 0 when the union is empty.
pub fn temporal_error(
    prev: &[[f32; 4]],
    cur: &[[f32; 4]],
    ref_prev: &RefImage,
    ref_cur: &RefImage,
) -> f64 {
    let mut sq = 0.0f64;
    let mut count = 0u64;
    for p in 0..ref_cur.color.len() {
        if !(in_g(ref_prev, p) || in_g(ref_cur, p)) {
            continue;
        }
        count += 1;
        let rows = cur[p].iter().zip(&prev[p]);
        let refs = ref_cur.color[p].iter().zip(&ref_prev.color[p]);
        for ((i, c), (r, q)) in rows.zip(refs) {
            let di = f64::from(*i) - f64::from(*c);
            let dg = f64::from(*r) - f64::from(*q);
            sq += (di - dg) * (di - dg);
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        (sq / (3.0 * count as f64)).sqrt()
    }
}
