//! Output-encode patch suite (RUBRIC §3 sRGB patches): flat unlit patches at eight sRGB codes
//! and deterministic 50:50 linear mixes, read from the final RGBA8 output.
//!
//! Each patch is a quad larger than the view, seen head-on by the default camera. The object
//! is flagged `unlit`, so the lighting terms are removed exactly (no ambient or light
//! contribution), EDL and bloom are off and the tonemap is the identity: what reaches the
//! output encode is the surface colour in linear light.
//!
//! The mixes:
//! - (a) vertex-colour interpolation: left vertices sRGB black, right vertices sRGB white. The
//!   vertex colours are decoded to linear and interpolated in linear light, so the surface
//!   colour at the quad's midpoint is exactly linear 0.5 (code 188; interpolating in sRGB
//!   space would give code 128). The render width is made odd, so the image centre is the
//!   centre of the centre pixel and that pixel's centre is exactly the quad's midpoint.
//! - (b) texture filtering: a 2x1 black/white texture sampled clamp/bilinear at texel centres
//!   on a quad with UVs 0..1; at `u = 0.5` the two texels weigh 1/2 each in linear light. The
//!   same odd width puts the centre pixel's centre at `u = 0.5`.
//! - (c) information only: black/white stripes of a quarter of the centre pixel's width
//!   accumulated over 64 progressive frames. A pixel receives few stochastic samples per frame,
//!   so this row reports the code reached but does not gate.

mod texture;

use pck_core::asset::{MeshData, SceneAsset};
use pck_gpu::GpuContext;
use pck_io::Registry;

use super::{Compare, Row, SuiteOptions, SuiteReport};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{AssetDesc, CameraDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};

/// The sRGB codes of the flat patches.
const CODES: [u8; 8] = [0, 10, 11, 32, 64, 128, 200, 255];
/// Steps `settle` may take.
const SETTLE_STEPS: u32 = 2_000_000;
/// Distance of the quads from the default camera.
const DISTANCE: f32 = 3.0;
/// Progressive frames of the stochastic stripe row.
const STRIPE_FRAMES: u32 = 64;
/// Quad size relative to the view, so the quads overfill it.
const OVERFILL: f32 = 1.25;

fn file_err(path: &std::path::Path, source: std::io::Error) -> EngineError {
    EngineError::File {
        path: path.display().to_string(),
        source,
    }
}

fn mesh(positions: Vec<[f32; 3]>, indices: Vec<u32>, colors: Vec<[u8; 4]>) -> MeshData {
    MeshData {
        normals: Some(vec![[0.0, 0.0, 1.0]; positions.len()]),
        colors: Some(colors),
        positions,
        indices,
        ..MeshData::default()
    }
}

/// A quad of half-size `(hx, hy)` whose left vertices have sRGB code `left` and right vertices
/// `right`.
fn quad(hx: f32, hy: f32, left: u8, right: u8) -> MeshData {
    mesh(
        vec![
            [-hx, hy, 0.0],
            [hx, hy, 0.0],
            [-hx, -hy, 0.0],
            [hx, -hy, 0.0],
        ],
        vec![0, 2, 1, 1, 2, 3],
        vec![
            [left, left, left, 255],
            [right, right, right, 255],
            [left, left, left, 255],
            [right, right, right, 255],
        ],
    )
}

/// The stripe pattern: stripes of width `pitch` starting at `x0` (stripe 0 black, 1 white, ...),
/// covering `[-reach, reach]` horizontally and `[-half_y, half_y]` vertically.
fn stripes(x0: f32, pitch: f32, reach: f32, half_y: f32) -> MeshData {
    let k_max = ((reach + pitch) / pitch).ceil() as i64 + 1;
    let (mut positions, mut indices, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for k in -k_max..=k_max {
        let (xa, xb) = (x0 + k as f32 * pitch, x0 + (k + 1) as f32 * pitch);
        let v = if k.rem_euclid(2) == 0 { 0u8 } else { 255 };
        let base = positions.len() as u32;
        positions.extend([
            [xa, half_y, 0.0],
            [xb, half_y, 0.0],
            [xa, -half_y, 0.0],
            [xb, -half_y, 0.0],
        ]);
        indices.extend([base, base + 2, base + 1, base + 1, base + 2, base + 3]);
        colors.extend([[v, v, v, 255]; 4]);
    }
    mesh(positions, indices, colors)
}

/// Renders the asset file at `path` (`frames` progressive frames when above one) and returns
/// the centre pixel's RGB output codes.
fn centre_codes(
    opts: &SuiteOptions,
    path: &std::path::Path,
    frames: u32,
) -> Result<[u8; 3], EngineError> {
    let mut scene = SceneDesc {
        camera: CameraDesc::default(),
        render: RenderDesc {
            width: opts.width,
            height: opts.height,
            atoms_log2: 14,
            edl: false,
            bloom: false,
            tonemap: TonemapDesc::Identity,
            progressive: frames > 1,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    scene.assets.insert(
        "shape".into(),
        AssetDesc {
            path: Some(path.to_string_lossy().into_owned()),
            ..AssetDesc::default()
        },
    );
    scene.objects.push(ObjectDesc {
        name: "shape".into(),
        source: "shape".into(),
        q: Some(27),
        unlit: true,
        ..ObjectDesc::default()
    });
    let mut engine = Engine::new(
        GpuContext::new_blocking(&opts.context)?,
        scene,
        EngineOptions::default(),
    )?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job(format!(
            "{}: the engine did not settle",
            path.display()
        )));
    }
    for _ in 0..frames.max(1) {
        engine.render()?;
    }
    let pixels = engine.read_pixels()?;
    let at = ((opts.height / 2) as usize * opts.width as usize + (opts.width / 2) as usize) * 4;
    pixels
        .get(at..at + 3)
        .map(|p| [p[0], p[1], p[2]])
        .ok_or_else(|| EngineError::Config("output smaller than the frame".into()))
}

/// Writes `mesh` as PLY into `<out>/assets` and renders it.
fn centre_codes_of_mesh(
    opts: &SuiteOptions,
    mesh: MeshData,
    stem: &str,
    frames: u32,
) -> Result<[u8; 3], EngineError> {
    let path = asset_dir(opts)?.join(format!("{stem}.ply"));
    Registry::with_defaults().export(&SceneAsset::single_mesh(mesh), &path)?;
    centre_codes(opts, &path, frames)
}

fn asset_dir(opts: &SuiteOptions) -> Result<std::path::PathBuf, EngineError> {
    let dir =
        std::path::absolute(opts.out_dir.join("assets")).map_err(|e| file_err(&opts.out_dir, e))?;
    std::fs::create_dir_all(&dir).map_err(|e| file_err(&dir, e))?;
    Ok(dir)
}

fn max_error(codes: [u8; 3], expected: u8) -> f64 {
    codes
        .iter()
        .map(|c| f64::from(c.abs_diff(expected)))
        .fold(0.0, f64::max)
}

fn mix_rows(report: &mut SuiteReport, case: &str, codes: [u8; 3]) {
    report.push(Row::info(case, "centre output red", f64::from(codes[0])));
    report.push(Row::new(
        case,
        "max channel code error vs 188",
        max_error(codes, 188),
        1.0,
        Compare::AtMost,
    ));
}

/// Runs the patch suite: eight flat unlit patches, two exact linear 50:50 mixes and the
/// stochastic stripe information row.
///
/// # Errors
/// Any [`EngineError`] from building, rendering or reading back a patch.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let mut report = SuiteReport::new("patches");
    let fov = CameraDesc::default().fov_y_deg;
    let half_y = DISTANCE * (0.5 * fov.to_radians()).tan();
    let half = |width: u32| half_y * width as f32 / opts.height.max(1) as f32;
    let flat_half = OVERFILL * half(opts.width).max(half_y);
    for code in CODES {
        let codes = centre_codes_of_mesh(
            opts,
            quad(flat_half, flat_half, code, code),
            &format!("patch_{code}"),
            1,
        )?;
        let case = format!("sRGB patch {code}");
        report.push(Row::info(&case, "centre output red", f64::from(codes[0])));
        report.push(Row::new(
            &case,
            "max channel code error",
            max_error(codes, code),
            1.0,
            Compare::AtMost,
        ));
    }

    // Odd width: the image centre is the centre of the centre pixel, the quads' midpoint.
    let odd = SuiteOptions {
        width: opts.width | 1,
        ..opts.clone()
    };
    let (hx, hy) = (OVERFILL * half(odd.width), OVERFILL * half_y);
    let codes = centre_codes_of_mesh(&odd, quad(hx, hy, 0, 255), "patch_mix_gradient", 1)?;
    mix_rows(&mut report, "50:50 mix (a) vertex interpolation", codes);

    let glb = asset_dir(opts)?.join("patch_mix_texture.glb");
    let texels = [0u8, 0, 0, 255, 255, 255, 255, 255];
    texture::write_textured_quad(&glb, (hx, hy), (2, 1, &texels))?;
    let codes = centre_codes(&odd, &glb, 1)?;
    mix_rows(&mut report, "50:50 mix (b) texture filtering", codes);

    let pixel_w = 2.0 * half(opts.width) / opts.width as f32;
    let x0 = ((opts.width / 2) as f32 / opts.width as f32 * 2.0 - 1.0) * half(opts.width);
    let pattern = stripes(x0, pixel_w / 4.0, half(opts.width), 1.2 * half_y);
    let codes = centre_codes_of_mesh(opts, pattern, "patch_mix_stripes", STRIPE_FRAMES)?;
    report.push(Row::info(
        "50:50 mix (c) stochastic stripes",
        "centre output red after 64 progressive frames",
        f64::from(codes[0]),
    ));

    report.notes.push(
        "Patches: unlit object flag (no ambient or light term), EDL and bloom off, identity \
         tonemap, default camera 3 units from a quad larger than the view; the centre pixel of \
         the RGBA8 output is compared channel-wise with the code of the colour."
            .into(),
    );
    report.notes.push(
        "Mix (a): vertex colours sRGB 0 and 255 are decoded to linear 0 and 1 and interpolated \
         linearly across a quad symmetric about the view axis; with an odd render width the \
         centre pixel's centre is the quad midpoint, where the linear value is exactly 0.5 = \
         code 188 (sRGB-space interpolation would give 128). Mix (b): a 2x1 black/white \
         texture, clamp/bilinear at texel centres, UVs 0..1 symmetric about the view axis; at \
         u = 0.5 each texel weighs 1/2 in linear light. Both run at an odd width (the \
         requested width with the low bit set)."
            .into(),
    );
    report.notes.push(
        "Mix (c) is information only: sub-pixel stripes give a stochastic white fraction per \
         frame, so it is accumulated over 64 progressive frames and not gated."
            .into(),
    );
    Ok(report)
}
