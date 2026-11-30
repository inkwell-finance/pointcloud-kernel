//! A minimal GLB writer for a textured quad: positions, normals, UVs, one embedded PNG base
//! colour texture with clamp/bilinear sampling.

use std::io::Cursor;
use std::path::Path;

use pck_engine::error::EngineError;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn config(msg: impl Into<String>) -> EngineError {
    EngineError::Config(msg.into())
}

/// Writes a quad spanning `[-half_x, half_x] x [-half_y, half_y]` at `z = 0` facing `+Z`, with
/// UVs `0..1` across the quad (`u` left to right) and the RGBA8 `texels` (sRGB, `tex_w x tex_h`,
/// row-major, top-left origin) as base colour texture, to `path`.
///
/// # Errors
/// [`EngineError::Config`] for an inconsistent texel buffer or PNG failure;
/// [`EngineError::File`] when the file cannot be written.
pub(super) fn write_textured_quad(
    path: &Path,
    half: (f32, f32),
    tex: (u32, u32, &[u8]),
) -> Result<(), EngineError> {
    let (half_x, half_y) = half;
    let (tex_w, tex_h, texels) = tex;
    let image = ::image::RgbaImage::from_raw(tex_w, tex_h, texels.to_vec())
        .ok_or_else(|| config("texture buffer does not match its size"))?;
    let mut png = Cursor::new(Vec::new());
    image
        .write_to(&mut png, ::image::ImageFormat::Png)
        .map_err(|e| config(format!("png: {e}")))?;
    let png = png.into_inner();

    let positions = f32_bytes(&[
        -half_x, half_y, 0.0, half_x, half_y, 0.0, -half_x, -half_y, 0.0, half_x, -half_y, 0.0,
    ]);
    let normals = f32_bytes(&[0.0, 0.0, 1.0].repeat(4));
    let uvs = f32_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let indices: Vec<u8> = [0u16, 2, 1, 1, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let mut bin = Vec::new();
    let mut views = Vec::new();
    for (data, target) in [
        (&positions, Some(34962)),
        (&normals, Some(34962)),
        (&uvs, Some(34962)),
        (&indices, Some(34963)),
        (&png, None),
    ] {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let target = target.map_or(String::new(), |t| format!(",\"target\":{t}"));
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}{target}}}",
            bin.len(),
            data.len()
        ));
        bin.extend_from_slice(data);
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\
         \"nodes\":[{{\"mesh\":0}}],\
         \"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\
         \"TEXCOORD_0\":2}},\"indices\":3,\"material\":0}}]}}],\
         \"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1,1,1,1],\
         \"baseColorTexture\":{{\"index\":0}}}}}}],\
         \"textures\":[{{\"source\":0,\"sampler\":0}}],\
         \"samplers\":[{{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}}],\
         \"images\":[{{\"bufferView\":4,\"mimeType\":\"image/png\"}}],\
         \"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{}],\
         \"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\
         \"min\":[{},{},0],\"max\":[{},{},0]}},\
         {{\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"}},\
         {{\"bufferView\":2,\"componentType\":5126,\"count\":4,\"type\":\"VEC2\"}},\
         {{\"bufferView\":3,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}}]}}",
        bin.len(),
        views.join(","),
        -half_x,
        -half_y,
        half_x,
        half_y
    );
    let mut json = json.into_bytes();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let total = u32::try_from(total).map_err(|_| config("glb too large"))?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    std::fs::write(path, out).map_err(|source| EngineError::File {
        path: path.display().to_string(),
        source,
    })
}
