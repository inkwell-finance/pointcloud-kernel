//! glTF 2.0 / GLB importer with sandboxed URI/file resolution and bounded decoding.
//!
//! Every glTF node becomes a [`Node`] (document order, local matrix, parent), every mesh
//! primitive becomes its own [`MeshData`] or [`PointData`], and materials and images are
//! converted to [`Material`] and RGBA8 [`Texture`] entries.

use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;

use glam::Mat4;
use gltf::mesh::Mode;
use image::{DynamicImage, ImageFormat, ImageReader, Limits};
use pck_core::asset::{Geometry, Material, MeshData, Node, PointData, SceneAsset, Texture};
use pck_core::error::IoError;
use pck_core::math::linear_to_srgb;
use pck_core::traits::{ImportOptions, Importer};

use crate::formats::jail;
use crate::util::{parse_error, unit_to_u8};

const FORMAT: &str = "gltf";
const MAX_GLTF_FILE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_GLTF_BUFFER_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GLTF_IMAGE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_IMAGE_DIM: u32 = 16_384;
const MAX_GLTF_IMAGE_DECODED_BYTES: u64 = 256 * 1024 * 1024;

/// Importer for glTF 2.0 (`.gltf`) and binary glTF (`.glb`) files.
pub struct GltfImporter;

/// One converted primitive.
enum Prim {
    Mesh(MeshData),
    Points(PointData),
}

fn convert_error(e: gltf::Error) -> IoError {
    match e {
        gltf::Error::Io(io) => IoError::Io(io),
        other => parse_error(FORMAT, 0, other.to_string()),
    }
}

/// Converts a triangle strip index list to a triangle list with alternating winding.
pub(crate) fn strip_to_triangles(idx: &[u32]) -> Result<Vec<u32>, IoError> {
    let cap = idx
        .len()
        .saturating_sub(2)
        .checked_mul(3)
        .ok_or_else(|| parse_error(FORMAT, 0, "triangle strip index count overflows"))?;
    let mut out = Vec::with_capacity(cap);
    for (i, w) in idx.windows(3).enumerate() {
        if i % 2 == 0 {
            out.extend_from_slice(w);
        } else {
            out.extend_from_slice(&[w[1], w[0], w[2]]);
        }
    }
    Ok(out)
}

/// Converts a triangle fan index list to a triangle list.
pub(crate) fn fan_to_triangles(idx: &[u32]) -> Result<Vec<u32>, IoError> {
    let Some((&first, rest)) = idx.split_first() else {
        return Ok(Vec::new());
    };
    let cap = rest
        .len()
        .saturating_sub(1)
        .checked_mul(3)
        .ok_or_else(|| parse_error(FORMAT, 0, "triangle fan index count overflows"))?;
    let mut out = Vec::with_capacity(cap);
    for w in rest.windows(2) {
        out.extend_from_slice(&[first, w[0], w[1]]);
    }
    Ok(out)
}

fn reject_scheme(s: &str) -> Result<(), IoError> {
    if let Some((scheme, _)) = s.split_once(':') {
        if !scheme.contains('/') && !scheme.contains('\\') {
            return Err(parse_error(
                FORMAT,
                0,
                format!("URI scheme '{scheme}:' is not allowed"),
            ));
        }
    }
    Ok(())
}

fn read_uri(base_dir: &Path, uri: &str, max_bytes: u64) -> Result<Vec<u8>, IoError> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(parse_error(FORMAT, 0, "malformed data: URI"));
        };
        let mb = meta.as_bytes();
        if mb.len() >= 7 && mb[mb.len() - 7..].eq_ignore_ascii_case(b";base64") {
            let cap = usize::try_from(max_bytes).unwrap_or(usize::MAX);
            return jail::decode_base64_bounded(payload, cap, FORMAT, 0);
        }
        return Err(parse_error(
            FORMAT,
            0,
            "unsupported non-base64 data: URI in glTF",
        ));
    }
    reject_scheme(uri)?;
    let decoded = jail::percent_decode_utf8(uri, FORMAT, 0)?;
    reject_scheme(&decoded)?;
    let rel = jail::validate_rel_path(&decoded, FORMAT, 0)?;
    let canon = jail::resolve_in_dir(base_dir, rel, FORMAT, 0)?.ok_or_else(|| {
        parse_error(
            FORMAT,
            0,
            format!("referenced glTF file '{decoded}' not found"),
        )
    })?;
    jail::read_bounded(&canon, max_bytes, FORMAT, 0)
}

fn decode_image(index: usize, bytes: &[u8], mime: Option<&str>) -> Result<Texture, IoError> {
    let mut reader = match mime {
        Some("image/png") => ImageReader::with_format(Cursor::new(bytes), ImageFormat::Png),
        Some("image/jpeg") => ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg),
        _ => ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| parse_error(FORMAT, 0, format!("image {index}: {e}")))?,
    };
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_GLTF_IMAGE_DIM);
    limits.max_image_height = Some(MAX_GLTF_IMAGE_DIM);
    limits.max_alloc = Some(MAX_GLTF_IMAGE_DECODED_BYTES);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| parse_error(FORMAT, 0, format!("image {index}: {e}")))?;
    convert_pixels(index, &img)
}

fn convert_pixels(index: usize, img: &DynamicImage) -> Result<Texture, IoError> {
    match img {
        DynamicImage::ImageLuma8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageRgb8(_)
        | DynamicImage::ImageRgba8(_)
        | DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {}
        _ => {
            return Err(IoError::Unsupported(format!(
                "gltf image {index}: unsupported HDR/float pixel format"
            )));
        }
    }
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let expect = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| parse_error(FORMAT, 0, format!("image {index}: dimensions overflow")))?;
    let rgba8 = rgba.into_raw();
    if rgba8.len() != expect {
        return Err(parse_error(
            FORMAT,
            0,
            format!("image {index}: pixel data length does not match its dimensions"),
        ));
    }
    Ok(Texture {
        width,
        height,
        rgba8,
    })
}

fn convert_material(m: &gltf::Material) -> Material {
    let pbr = m.pbr_metallic_roughness();
    let tex = pbr
        .base_color_texture()
        .filter(|info| info.tex_coord() == 0)
        .map(|info| info.texture().source().index());
    Material {
        name: m.name().unwrap_or("").to_string(),
        base_color: pbr.base_color_factor(),
        base_color_texture: tex,
        emissive: m.emissive_factor(),
    }
}

fn convert_primitive(
    prim: &gltf::Primitive,
    buffers: &[Vec<u8>],
    name: String,
) -> Result<Option<Prim>, IoError> {
    let mode = prim.mode();
    if !matches!(
        mode,
        Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan | Mode::Points
    ) {
        return Ok(None);
    }
    let reader = prim.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
    let positions: Vec<[f32; 3]> = reader
        .read_positions()
        .ok_or_else(|| parse_error(FORMAT, 0, format!("{name}: primitive has no POSITION")))?
        .collect();
    let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
    let colors: Option<Vec<[u8; 4]>> = reader.read_colors(0).map(|c| {
        c.into_rgba_f32()
            .map(|[r, g, b, a]| {
                [
                    unit_to_u8(linear_to_srgb(r)),
                    unit_to_u8(linear_to_srgb(g)),
                    unit_to_u8(linear_to_srgb(b)),
                    unit_to_u8(a),
                ]
            })
            .collect()
    });
    if mode == Mode::Points {
        return Ok(Some(Prim::Points(PointData {
            name,
            positions,
            normals,
            colors,
            radii: None,
            weight: 1.0,
        })));
    }
    let uvs: Option<Vec<[f32; 2]>> = reader.read_tex_coords(0).map(|t| t.into_f32().collect());
    let raw: Vec<u32> = match reader.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => {
            let n = u32::try_from(positions.len())
                .map_err(|_| parse_error(FORMAT, 0, format!("{name}: too many vertices")))?;
            (0..n).collect()
        }
    };
    let indices = match mode {
        Mode::TriangleStrip => strip_to_triangles(&raw)?,
        Mode::TriangleFan => fan_to_triangles(&raw)?,
        _ => {
            if !raw.len().is_multiple_of(3) {
                return Err(parse_error(
                    FORMAT,
                    0,
                    format!("{name}: index count {} is not a multiple of 3", raw.len()),
                ));
            }
            raw
        }
    };
    Ok(Some(Prim::Mesh(MeshData {
        name,
        positions,
        indices,
        normals,
        colors,
        uvs,
        material: prim.material().index(),
        weight: 1.0,
    })))
}

impl Importer for GltfImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["gltf", "glb"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        if head.starts_with(b"glTF") {
            return true;
        }
        let first = head.iter().find(|b| !b.is_ascii_whitespace());
        first == Some(&b'{') && head.windows(7).any(|w| w == b"\"asset\"")
    }

    fn import(&self, path: &Path, _opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        let raw = jail::read_bounded(path, MAX_GLTF_FILE_BYTES, FORMAT, 0)?;
        let gltf::Gltf {
            document: doc,
            mut blob,
        } = gltf::Gltf::from_slice(&raw).map_err(convert_error)?;
        let base_dir = path
            .parent()
            .map(jail::normalize_base_dir)
            .unwrap_or_else(|| Path::new("."));

        let mut buffers = Vec::with_capacity(doc.buffers().len());
        for buf in doc.buffers() {
            let mut data = match buf.source() {
                gltf::buffer::Source::Bin => blob
                    .take()
                    .ok_or_else(|| parse_error(FORMAT, 0, "missing GLB binary chunk"))?,
                gltf::buffer::Source::Uri(uri) => read_uri(base_dir, uri, MAX_GLTF_BUFFER_BYTES)?,
            };
            while !data.len().is_multiple_of(4) {
                data.push(0);
            }
            if data.len() < buf.length() {
                return Err(parse_error(
                    FORMAT,
                    0,
                    format!(
                        "buffer {}: length {} is less than declared {}",
                        buf.index(),
                        data.len(),
                        buf.length()
                    ),
                ));
            }
            buffers.push(data);
        }

        let mut asset = SceneAsset {
            source_format: FORMAT.to_string(),
            ..SceneAsset::default()
        };
        for m in doc.materials() {
            asset.materials.push(convert_material(&m));
        }
        for (i, img) in doc.images().enumerate() {
            let (bytes, mime): (Cow<'_, [u8]>, Option<&str>) = match img.source() {
                gltf::image::Source::View { view, mime_type } => {
                    let buf = buffers.get(view.buffer().index()).ok_or_else(|| {
                        parse_error(FORMAT, 0, format!("image {i}: buffer index out of range"))
                    })?;
                    let start = view.offset();
                    let end = start.checked_add(view.length()).ok_or_else(|| {
                        parse_error(FORMAT, 0, format!("image {i}: bufferView range overflows"))
                    })?;
                    let slice = buf.get(start..end).ok_or_else(|| {
                        parse_error(FORMAT, 0, format!("image {i}: bufferView out of range"))
                    })?;
                    (Cow::Borrowed(slice), Some(mime_type))
                }
                gltf::image::Source::Uri { uri, mime_type } => (
                    Cow::Owned(read_uri(base_dir, uri, MAX_GLTF_IMAGE_FILE_BYTES)?),
                    mime_type,
                ),
            };
            asset.textures.push(decode_image(i, &bytes, mime)?);
        }

        let mut mesh_geometry: Vec<Vec<Geometry>> = Vec::new();
        for mesh in doc.meshes() {
            let base = mesh
                .name()
                .map_or_else(|| format!("mesh{}", mesh.index()), str::to_string);
            let mut geoms = Vec::new();
            for prim in mesh.primitives() {
                let name = format!("{base}#{}", prim.index());
                match convert_primitive(&prim, &buffers, name)? {
                    Some(Prim::Mesh(m)) => {
                        geoms.push(Geometry::Mesh(asset.meshes.len()));
                        asset.meshes.push(m);
                    }
                    Some(Prim::Points(p)) => {
                        geoms.push(Geometry::Points(asset.points.len()));
                        asset.points.push(p);
                    }
                    None => {}
                }
            }
            mesh_geometry.push(geoms);
        }
        let mut parents: Vec<Option<usize>> = vec![None; doc.nodes().len()];
        for node in doc.nodes() {
            for child in node.children() {
                if let Some(p) = parents.get_mut(child.index()) {
                    *p = Some(node.index());
                }
            }
        }
        for node in doc.nodes() {
            let geometry = node
                .mesh()
                .and_then(|m| mesh_geometry.get(m.index()))
                .cloned()
                .unwrap_or_default();
            asset.nodes.push(Node {
                name: node.name().unwrap_or("").to_string(),
                parent: parents.get(node.index()).copied().flatten(),
                local: Mat4::from_cols_array_2d(&node.transform().matrix()),
                geometry,
            });
        }
        asset.validate()?;
        Ok(asset)
    }
}
