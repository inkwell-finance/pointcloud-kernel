//! A small glTF 2.0 binary writer for workload fixtures that need what the stock exporter
//! flattens away: node hierarchies with shared meshes, UVs and embedded PNG textures.

use std::path::Path;

use glam::Mat4;
use pck_core::asset::{Geometry, SceneAsset};
use pck_core::math::srgb_to_linear;
use serde_json::{json, Value};

use super::common::file_err;
use pck_engine::error::EngineError;

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const FLOAT: u32 = 5126;
const UNSIGNED_INT: u32 = 5125;

/// Accumulates the binary chunk, buffer views and accessors.
#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

/// Little-endian bytes of a stream of f32 values.
fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

impl Builder {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut view = json!({
            "buffer": 0,
            "byteOffset": self.bin.len(),
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        self.views.push(view);
        self.views.len() - 1
    }

    fn accessor(&mut self, view: usize, component: u32, count: usize, kind: &str) -> usize {
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": component,
            "count": count,
            "type": kind,
        }));
        self.accessors.len() - 1
    }

    fn vec3(&mut self, data: &[[f32; 3]]) -> usize {
        let view = self.view(
            &f32_bytes(data.iter().flatten().copied()),
            Some(ARRAY_BUFFER),
        );
        self.accessor(view, FLOAT, data.len(), "VEC3")
    }
}

/// One glTF primitive of a mesh (`mode` 4) or a point set (`mode` 0).
struct Prim<'a> {
    positions: &'a [[f32; 3]],
    normals: Option<&'a [[f32; 3]]>,
    colors: Option<&'a [[u8; 4]]>,
    uvs: Option<&'a [[f32; 2]]>,
    indices: Option<&'a [u32]>,
    material: Option<usize>,
    mode: u32,
}

fn primitive(b: &mut Builder, p: &Prim<'_>) -> Value {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for pos in p.positions {
        for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(pos) {
            *l = l.min(*c);
            *h = h.max(*c);
        }
    }
    let position = b.vec3(p.positions);
    b.accessors[position]["min"] = json!(lo);
    b.accessors[position]["max"] = json!(hi);
    let mut attributes = json!({ "POSITION": position });
    if let Some(n) = p.normals {
        attributes["NORMAL"] = json!(b.vec3(n));
    }
    if let Some(colors) = p.colors {
        let bytes = f32_bytes(colors.iter().flat_map(|c| {
            let l = |v: u8| srgb_to_linear(f32::from(v) / 255.0);
            [l(c[0]), l(c[1]), l(c[2]), f32::from(c[3]) / 255.0]
        }));
        let view = b.view(&bytes, Some(ARRAY_BUFFER));
        attributes["COLOR_0"] = json!(b.accessor(view, FLOAT, colors.len(), "VEC4"));
    }
    if let Some(uvs) = p.uvs {
        let view = b.view(
            &f32_bytes(uvs.iter().flatten().copied()),
            Some(ARRAY_BUFFER),
        );
        attributes["TEXCOORD_0"] = json!(b.accessor(view, FLOAT, uvs.len(), "VEC2"));
    }
    let mut prim = json!({ "attributes": attributes, "mode": p.mode });
    if let Some(idx) = p.indices {
        let bytes: Vec<u8> = idx.iter().flat_map(|i| i.to_le_bytes()).collect();
        let view = b.view(&bytes, Some(ELEMENT_ARRAY_BUFFER));
        prim["indices"] = json!(b.accessor(view, UNSIGNED_INT, idx.len(), "SCALAR"));
    }
    if let Some(m) = p.material {
        prim["material"] = json!(m);
    }
    prim
}

/// Bitwise CRC-32 (IEEE) as PNG chunks use it.
fn crc32(data: &[u8]) -> u32 {
    let mut c = u32::MAX;
    for &byte in data {
        c ^= u32::from(byte);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut body = kind.to_vec();
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32(&body).to_be_bytes());
}

/// Encodes RGBA8 pixels as a PNG with uncompressed (stored) deflate blocks.
fn png_rgba8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize * 4;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for row in pixels.chunks_exact(stride.max(1)) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (k, block) in blocks.iter().enumerate() {
        z.push(u8::from(k + 1 == blocks.len()));
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

/// glTF node JSON for node `i` of the asset: name, matrix, children and mesh.
fn node_json(asset: &SceneAsset, i: usize) -> Result<Value, EngineError> {
    let node = &asset.nodes[i];
    let mut j = json!({ "name": node.name });
    if node.local != Mat4::IDENTITY {
        j["matrix"] = json!(node.local.to_cols_array());
    }
    let children: Vec<usize> = asset
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.parent == Some(i))
        .map(|(k, _)| k)
        .collect();
    if !children.is_empty() {
        j["children"] = json!(children);
    }
    match node.geometry.as_slice() {
        [] => {}
        [Geometry::Mesh(k)] => j["mesh"] = json!(k),
        [Geometry::Points(k)] => j["mesh"] = json!(asset.meshes.len() + k),
        _ => {
            return Err(EngineError::Scene(format!(
                "node `{}` instances more than one geometry; glTF nodes hold one mesh",
                node.name
            )))
        }
    }
    Ok(j)
}

/// Writes `asset` as a binary glTF at `path`, keeping its nodes, shared meshes, UVs,
/// materials and textures (embedded as PNG). An asset without nodes gets one root node per
/// mesh and point set.
///
/// # Errors
/// [`EngineError::Scene`] when a node holds several geometries and [`EngineError::File`] when
/// the file cannot be written.
pub(super) fn write_glb(asset: &SceneAsset, path: &Path) -> Result<(), EngineError> {
    let mut b = Builder::default();
    let mut meshes = Vec::new();
    for m in &asset.meshes {
        let prim = primitive(
            &mut b,
            &Prim {
                positions: &m.positions,
                normals: m.normals.as_deref(),
                colors: m.colors.as_deref(),
                uvs: m.uvs.as_deref(),
                indices: Some(&m.indices),
                material: m.material,
                mode: 4,
            },
        );
        meshes.push(json!({ "name": m.name, "primitives": [prim] }));
    }
    for p in &asset.points {
        let prim = primitive(
            &mut b,
            &Prim {
                positions: &p.positions,
                normals: p.normals.as_deref(),
                colors: p.colors.as_deref(),
                uvs: None,
                indices: None,
                material: None,
                mode: 0,
            },
        );
        meshes.push(json!({ "name": p.name, "primitives": [prim] }));
    }
    let mut images = Vec::new();
    let mut textures = Vec::new();
    for (k, t) in asset.textures.iter().enumerate() {
        let view = b.view(&png_rgba8(t.width, t.height, &t.rgba8), None);
        images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
        textures.push(json!({ "source": k }));
    }
    let materials: Vec<Value> = asset
        .materials
        .iter()
        .map(|m| {
            let mut pbr = json!({ "baseColorFactor": m.base_color });
            if let Some(t) = m.base_color_texture {
                pbr["baseColorTexture"] = json!({ "index": t });
            }
            json!({ "name": m.name, "pbrMetallicRoughness": pbr, "emissiveFactor": m.emissive })
        })
        .collect();

    let nodes: Vec<Value> = if asset.nodes.is_empty() {
        (0..meshes.len()).map(|k| json!({ "mesh": k })).collect()
    } else {
        (0..asset.nodes.len())
            .map(|i| node_json(asset, i))
            .collect::<Result<_, _>>()?
    };
    let roots: Vec<usize> = if asset.nodes.is_empty() {
        (0..nodes.len()).collect()
    } else {
        (0..asset.nodes.len())
            .filter(|&i| asset.nodes[i].parent.is_none())
            .collect()
    };
    while !b.bin.len().is_multiple_of(4) {
        b.bin.push(0);
    }
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "pointcloud-kernel workloads" },
        "scene": 0,
        "scenes": [{ "nodes": roots }],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{ "byteLength": b.bin.len() }],
    });
    if !materials.is_empty() {
        doc["materials"] = json!(materials);
    }
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
    }
    let mut jb = doc.to_string().into_bytes();
    while !jb.len().is_multiple_of(4) {
        jb.push(b' ');
    }
    let total = 12 + 8 + jb.len() + 8 + b.bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&b.bin);
    std::fs::write(path, out).map_err(|e| file_err(path, e))
}
