//! Binary glTF 2.0 exporter.

use crate::export::ply::{flatten_nonempty, Flat};
use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::math::srgb_to_linear;
use pck_core::traits::Exporter;
use std::io::Write;
use std::path::Path;

/// Writes one mesh with a TRIANGLES and/or a POINTS primitive.
pub struct GlbExporter;

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

/// Pads `v` with `pad` to a multiple of four bytes.
fn pad4(v: &mut Vec<u8>, pad: u8) {
    while !v.len().is_multiple_of(4) {
        v.push(pad);
    }
}

fn len32(n: usize) -> Result<u32, IoError> {
    u32::try_from(n).map_err(|_| IoError::Unsupported("glb: data exceeds 4 GiB".into()))
}

/// Accessor JSON builder.
struct Accessors {
    json: Vec<String>,
}

impl Accessors {
    fn add(&mut self, s: String) -> usize {
        self.json.push(s);
        self.json.len() - 1
    }
}

fn vec3_json(v: [f32; 3]) -> String {
    format!("[{},{},{}]", v[0], v[1], v[2])
}

impl Exporter for GlbExporter {
    fn name(&self) -> &'static str {
        "glb"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["glb"]
    }

    fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let flat = flatten_nonempty(asset)?;
        let bytes = build(&flat)?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(&bytes)?;
        f.flush()?;
        Ok(())
    }
}

fn build(flat: &Flat) -> Result<Vec<u8>, IoError> {
    let n = flat.positions.len();
    let big = flat.is_large();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &flat.positions {
        for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(p) {
            *l = l.min(*c);
            *h = h.max(*c);
        }
    }
    let centre = if big {
        [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5)
    } else {
        [0.0; 3]
    };
    #[allow(clippy::cast_possible_truncation)]
    let rel: Vec<[f32; 3]> = flat
        .positions
        .iter()
        .map(|p| [0, 1, 2].map(|k| (p[k] - centre[k]) as f32))
        .collect();

    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut push_view = |bin: &mut Vec<u8>, data: &[u8], target: u32| -> Result<usize, IoError> {
        pad4(bin, 0);
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":{target}}}",
            len32(bin.len())?,
            len32(data.len())?
        ));
        bin.extend_from_slice(data);
        Ok(views.len() - 1)
    };

    let pos_bytes: Vec<u8> = rel.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
    let pos_view = push_view(&mut bin, &pos_bytes, ARRAY_BUFFER)?;
    let nrm_view = match &flat.normals {
        Some(nm) => {
            let b: Vec<u8> = nm.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
            Some(push_view(&mut bin, &b, ARRAY_BUFFER)?)
        }
        None => None,
    };
    let col_view = match &flat.colors {
        Some(cs) => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let b: Vec<u8> = cs
                .iter()
                .flat_map(|c| {
                    let l = |v: u8| (srgb_to_linear(f32::from(v) / 255.0) * 65535.0).round() as u16;
                    [l(c[0]), l(c[1]), l(c[2]), u16::from(c[3]) * 257]
                })
                .flat_map(u16::to_le_bytes)
                .collect();
            Some(push_view(&mut bin, &b, ARRAY_BUFFER)?)
        }
        None => None,
    };
    let idx_view = if flat.indices.is_empty() {
        None
    } else {
        let b: Vec<u8> = flat.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        Some(push_view(&mut bin, &b, ELEMENT_ARRAY_BUFFER)?)
    };
    pad4(&mut bin, 0);

    let mut acc = Accessors { json: Vec::new() };
    let mut prims: Vec<String> = Vec::new();
    let mut ranges: Vec<(usize, usize, Option<usize>)> = Vec::new();
    if idx_view.is_some() {
        ranges.push((0, flat.point_start, Some(4)));
    }
    if flat.point_start < n {
        ranges.push((flat.point_start, n, Some(0)));
    }
    for (a, b, mode) in ranges {
        let slice = rel.get(a..b).unwrap_or(&[]);
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for p in slice {
            for ((l, h), c) in mn.iter_mut().zip(mx.iter_mut()).zip(p) {
                *l = l.min(*c);
                *h = h.max(*c);
            }
        }
        let count = b - a;
        let pa = acc.add(format!(
            "{{\"bufferView\":{pos_view},\"byteOffset\":{},\"componentType\":5126,\"count\":{count},\"type\":\"VEC3\",\"min\":{},\"max\":{}}}",
            a * 12,
            vec3_json(mn),
            vec3_json(mx)
        ));
        let mut attrs = format!("\"POSITION\":{pa}");
        if let Some(v) = nrm_view {
            let i = acc.add(format!(
                "{{\"bufferView\":{v},\"byteOffset\":{},\"componentType\":5126,\"count\":{count},\"type\":\"VEC3\"}}",
                a * 12
            ));
            attrs.push_str(&format!(",\"NORMAL\":{i}"));
        }
        if let Some(v) = col_view {
            let i = acc.add(format!(
                "{{\"bufferView\":{v},\"byteOffset\":{},\"componentType\":5123,\"normalized\":true,\"count\":{count},\"type\":\"VEC4\"}}",
                a * 8
            ));
            attrs.push_str(&format!(",\"COLOR_0\":{i}"));
        }
        let mode = mode.unwrap_or(0);
        if mode == 4 {
            let v = idx_view.unwrap_or(0);
            let i = acc.add(format!(
                "{{\"bufferView\":{v},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
                flat.indices.len()
            ));
            prims.push(format!(
                "{{\"attributes\":{{{attrs}}},\"indices\":{i},\"mode\":4}}"
            ));
        } else {
            prims.push(format!("{{\"attributes\":{{{attrs}}},\"mode\":0}}"));
        }
    }

    let translation = if big {
        format!(
            ",\"translation\":[{},{},{}]",
            centre[0], centre[1], centre[2]
        )
    } else {
        String::new()
    };
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"pointcloud-kernel\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0{translation}}}],\"meshes\":[{{\"primitives\":[{}]}}],\"accessors\":[{}],\"bufferViews\":[{}],\"buffers\":[{{\"byteLength\":{}}}]}}",
        prims.join(","),
        acc.json.join(","),
        views.join(","),
        bin.len()
    );
    let mut jb = json.into_bytes();
    pad4(&mut jb, b' ');
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&len32(total)?.to_le_bytes());
    out.extend_from_slice(&len32(jb.len())?.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&jb);
    out.extend_from_slice(&len32(bin.len())?.to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}
