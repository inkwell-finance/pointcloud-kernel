//! Per-row subsample rasterization and shading.

use super::prep::{prepare, srgb_decode, Prepared, Tri};
use super::{RefCamera, RefImage, RefLight};
use glam::{Mat4, Vec3};
use pck_core::asset::{SceneAsset, Texture};
use rayon::prelude::*;

const GRID: usize = 8;
const SUBS: usize = GRID * GRID;
const NO_TRI: u32 = u32::MAX;

/// Perspective-correct hit of a pixel-space point: normalized weights and view depth.
fn hit(prep: &Prepared, tri: &Tri, px: f64, py: f64, near: f64) -> Option<([f32; 3], f32)> {
    let l = [
        tri.inv[0][0] * px + tri.inv[0][1] * py + tri.inv[0][2],
        tri.inv[1][0] * px + tri.inv[1][1] * py + tri.inv[1][2],
        tri.inv[2][0] * px + tri.inv[2][1] * py + tri.inv[2][2],
    ];
    let scale = l.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !scale.is_finite() || l.iter().any(|&v| v < -1e-9 * scale) {
        return None;
    }
    let l = l.map(|v| v.max(0.0));
    let sum = l[0] + l[1] + l[2];
    if sum <= 0.0 {
        return None;
    }
    let b = l.map(|v| v / sum);
    let depth = b[0] * prep.verts[tri.v[0] as usize].depth
        + b[1] * prep.verts[tri.v[1] as usize].depth
        + b[2] * prep.verts[tri.v[2] as usize].depth;
    if depth.is_nan() || depth < near {
        return None;
    }
    Some((b.map(|v| v as f32), depth as f32))
}

fn texel(tex: &Texture, x: i64, y: i64, lut: &[f32; 256]) -> [f32; 3] {
    let xi = x.clamp(0, i64::from(tex.width) - 1) as usize;
    let yi = y.clamp(0, i64::from(tex.height) - 1) as usize;
    let o = (yi * tex.width as usize + xi) * 4;
    match tex.rgba8.get(o..o + 3) {
        Some(c) => [lut[c[0] as usize], lut[c[1] as usize], lut[c[2] as usize]],
        None => [0.0; 3],
    }
}

/// Bilinear clamp sampling at texel centres, in linear light.
fn sample(tex: &Texture, uv: [f32; 2], lut: &[f32; 256]) -> [f32; 3] {
    if tex.width == 0 || tex.height == 0 {
        return [1.0; 3];
    }
    let fx = f64::from(uv[0]) * f64::from(tex.width) - 0.5;
    let fy = f64::from(uv[1]) * f64::from(tex.height) - 0.5;
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let t = [
        texel(tex, x0, y0, lut),
        texel(tex, x0 + 1, y0, lut),
        texel(tex, x0, y0 + 1, lut),
        texel(tex, x0 + 1, y0 + 1, lut),
    ];
    std::array::from_fn(|c| {
        let top = t[0][c] * (1.0 - tx) + t[1][c] * tx;
        let bot = t[2][c] * (1.0 - tx) + t[3][c] * tx;
        top * (1.0 - ty) + bot * ty
    })
}

struct Shader<'a> {
    asset: &'a SceneAsset,
    prep: &'a Prepared,
    light: Vec3,
    ambient: f32,
    unlit: bool,
    lut: [f32; 256],
}

impl Shader<'_> {
    fn shade(&self, tri: &Tri, b: [f32; 3]) -> [f32; 3] {
        let vs = tri.v.map(|i| &self.prep.verts[i as usize]);
        let mix3 = |f: &dyn Fn(usize) -> [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|c| b[0] * f(0)[c] + b[1] * f(1)[c] + b[2] * f(2)[c])
        };
        let mut rgb = mix3(&|i| vs[i].color);
        if let Some(t) = tri.tex.and_then(|t| self.asset.textures.get(t)) {
            let uv = [
                b[0] * vs[0].uv[0] + b[1] * vs[1].uv[0] + b[2] * vs[2].uv[0],
                b[0] * vs[0].uv[1] + b[1] * vs[1].uv[1] + b[2] * vs[2].uv[1],
            ];
            let s = sample(t, uv, &self.lut);
            rgb = [rgb[0] * s[0], rgb[1] * s[1], rgb[2] * s[2]];
        }
        if self.unlit {
            return rgb;
        }
        let n = Vec3::from(mix3(&|i| vs[i].normal)).normalize_or_zero();
        let k = self.ambient + (1.0 - self.ambient) * n.dot(self.light).max(0.0);
        rgb.map(|v| v * k)
    }
}

struct Row {
    color: Vec<[f32; 3]>,
    coverage: Vec<f32>,
    depth: Vec<f32>,
}

fn render_row(sh: &Shader, cam: &RefCamera, y: usize) -> Row {
    let (w, h) = (cam.width as usize, cam.height as usize);
    let near = f64::from(cam.near);
    let mut z = vec![f32::INFINITY; w * SUBS];
    let mut who = vec![(NO_TRI, [0.0f32; 3]); w * SUBS];
    let mut cz = vec![f32::INFINITY; w];
    for &ti in &sh.prep.rows[y] {
        let tri = &sh.prep.tris[ti as usize];
        let last = (tri.x1 as usize).min(w - 1);
        for (x, czx) in cz
            .iter_mut()
            .enumerate()
            .take(last + 1)
            .skip(tri.x0 as usize)
        {
            let ndc = |pix: f64, n: usize| pix / n as f64 * 2.0 - 1.0;
            let centre_x = ndc(x as f64 + 0.5, w);
            let centre_y = -ndc(y as f64 + 0.5, h);
            if let Some((_, d)) = hit(sh.prep, tri, centre_x, centre_y, near) {
                *czx = czx.min(d);
            }
            for s in 0..SUBS {
                let (a, b) = ((s % GRID) as f64, (s / GRID) as f64);
                let px = ndc(x as f64 + (a + 0.5) / GRID as f64, w);
                let py = -ndc(y as f64 + (b + 0.5) / GRID as f64, h);
                if let Some((bary, d)) = hit(sh.prep, tri, px, py, near) {
                    let slot = x * SUBS + s;
                    if d < z[slot] {
                        z[slot] = d;
                        who[slot] = (ti, bary);
                    }
                }
            }
        }
    }
    let mut row = Row {
        color: vec![[0.0; 3]; w],
        coverage: vec![0.0; w],
        depth: cz
            .iter()
            .map(|&d| if d.is_finite() { d } else { 0.0 })
            .collect(),
    };
    for x in 0..w {
        let mut sum = [0.0f32; 3];
        let mut covered = 0u32;
        for &(ti, bary) in &who[x * SUBS..(x + 1) * SUBS] {
            if ti != NO_TRI {
                let c = sh.shade(&sh.prep.tris[ti as usize], bary);
                sum = [sum[0] + c[0], sum[1] + c[1], sum[2] + c[2]];
                covered += 1;
            }
        }
        row.color[x] = sum.map(|v| v / SUBS as f32);
        row.coverage[x] = covered as f32 / SUBS as f32;
    }
    row
}

/// Implements [`super::rasterize`].
pub(super) fn rasterize(
    asset: &SceneAsset,
    model: Mat4,
    cam: &RefCamera,
    light: &RefLight,
) -> RefImage {
    let prep = prepare(asset, model, cam);
    let sh = Shader {
        asset,
        prep: &prep,
        light: Vec3::from(light.dir).normalize_or_zero(),
        ambient: light.ambient,
        unlit: light.unlit,
        lut: std::array::from_fn(|i| srgb_decode(i as u8)),
    };
    let rows: Vec<Row> = (0..cam.height as usize)
        .into_par_iter()
        .map(|y| render_row(&sh, cam, y))
        .collect();
    let mut img = RefImage {
        width: cam.width,
        height: cam.height,
        color: Vec::new(),
        coverage: Vec::new(),
        depth: Vec::new(),
    };
    for r in rows {
        img.color.extend(r.color);
        img.coverage.extend(r.coverage);
        img.depth.extend(r.depth);
    }
    img
}
