//! `pck info`: print what a 3D file or `proc:` spec contains, optionally bake it.

use pck_engine::bake::{bake_asset, BakeOptions};
use pck_engine::core::asset::SceneAsset;
use pck_engine::core::traits::ImportOptions;
use pck_engine::io::Registry;
use pck_engine::EngineError;

use crate::error::{CliError, CliResult};

/// Arguments of `pck info`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// A 3D file path or a `proc:<name>?key=value&...` generator spec.
    pub path: String,
    /// Also bake the asset and report the atlas.
    #[arg(long)]
    pub bake: bool,
    /// `P` of `--bake`: the atlas has `2^P` leaf atoms.
    #[arg(long, default_value_t = 14)]
    pub atoms_log2: u32,
    /// `q` of `--bake`: each atom addresses `2^q` logical points.
    #[arg(long, default_value_t = 22)]
    pub q: u32,
}

fn attributes(asset: &SceneAsset) -> Vec<&'static str> {
    let mut out = vec!["positions"];
    let mesh_has =
        |f: &dyn Fn(&pck_engine::core::asset::MeshData) -> bool| asset.meshes.iter().any(f);
    let point_has =
        |f: &dyn Fn(&pck_engine::core::asset::PointData) -> bool| asset.points.iter().any(f);
    if mesh_has(&|m| m.normals.is_some()) || point_has(&|p| p.normals.is_some()) {
        out.push("normals");
    }
    if mesh_has(&|m| m.colors.is_some()) || point_has(&|p| p.colors.is_some()) {
        out.push("colors");
    }
    if mesh_has(&|m| m.uvs.is_some()) {
        out.push("uvs");
    }
    if point_has(&|p| p.radii.is_some()) {
        out.push("radii");
    }
    if !asset.materials.is_empty() {
        out.push("materials");
    }
    if !asset.textures.is_empty() {
        out.push("textures");
    }
    out
}

/// Runs `pck info`.
pub fn run(args: Args) -> CliResult {
    let registry = Registry::with_defaults();
    let asset = registry
        .import_uri(&args.path, &ImportOptions::default())
        .map_err(EngineError::from)?;
    let vertices: usize = asset.meshes.iter().map(|m| m.positions.len()).sum();
    let triangles: usize = asset.meshes.iter().map(|m| m.indices.len() / 3).sum();
    let points: usize = asset.points.iter().map(|p| p.positions.len()).sum();
    let bounds = asset.bounds();
    let world = |v: [f32; 3]| [0, 1, 2].map(|i| f64::from(v[i]) + asset.origin[i]);
    println!("file: {}", args.path);
    println!("format: {}", asset.source_format);
    println!("nodes: {}", asset.nodes.len());
    println!("mesh components: {}", asset.meshes.len());
    println!("point components: {}", asset.points.len());
    println!("vertices: {vertices}");
    println!("triangles: {triangles}");
    let distinct: std::collections::HashSet<[u32; 3]> = asset
        .meshes
        .iter()
        .map(|m| &m.positions)
        .chain(asset.points.iter().map(|p| &p.positions))
        .flatten()
        .map(|p| p.map(f32::to_bits))
        .collect();
    println!("distinct positions: {}", distinct.len());
    println!("points: {points}");
    println!("attributes: {}", attributes(&asset).join(", "));
    println!("bounds min: {:.5?}", world(bounds.min));
    println!("bounds max: {:.5?}", world(bounds.max));
    if args.bake {
        bake(&asset, &args)?;
    }
    Ok(())
}

fn bake(asset: &SceneAsset, args: &Args) -> CliResult {
    let p = args.atoms_log2;
    let total_log2 = p + args.q;
    if total_log2 >= 128 {
        return Err(CliError::Usage(format!(
            "--atoms-log2 + --q must be below 128, got {total_log2}"
        )));
    }
    let options = BakeOptions {
        atoms_log2: p,
        ..BakeOptions::default()
    };
    let atlas = bake_asset(asset, &options).map_err(EngineError::from)?;
    let bytes = std::mem::size_of_val(atlas.prims.as_slice())
        + std::mem::size_of_val(atlas.fragments.as_slice())
        + std::mem::size_of_val(atlas.atoms.as_slice());
    println!("bake P (atoms_log2): {p}");
    println!("leaves: {}", atlas.leaf_count());
    println!(
        "resident prims (stored): {}",
        atlas.prims.len().saturating_sub(atlas.atoms.len())
    );
    println!("total area: {:.6}", atlas.total_area);
    println!("atlas bytes: {bytes}");
    println!(
        "logical points (addressable): 2^({p}+{}) = {} (evaluated on demand, never stored)",
        args.q,
        1u128 << total_log2
    );
    Ok(())
}
