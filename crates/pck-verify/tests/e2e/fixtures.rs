//! Synthetic procedural, valid, and adversarial test fixtures for E2E suites.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuAtom, GpuFragment, GpuPrim};
use pck_core::asset::{MeshData, SceneAsset};
use pck_core::atlas::Atlas;
use pck_core::math::{pack_rgba8, Aabb};
use pck_script::runtime::Host;
use pck_script::runtime::ObjectId;

/// Simple `pck_script::runtime::Host` that returns `true` for ready sets.
pub(crate) struct TestHost {
    pub(crate) ready_assets: Vec<String>,
    pub(crate) ready_transports: Vec<(String, String)>,
    pub(crate) gen_id: u64,
}

impl TestHost {
    pub(crate) fn ready_all() -> Self {
        Self {
            ready_assets: Vec::new(),
            ready_transports: Vec::new(),
            gen_id: 1,
        }
    }

    pub(crate) fn with_assets(assets: &[&str]) -> Self {
        Self {
            ready_assets: assets.iter().map(|s| (*s).to_string()).collect(),
            ready_transports: Vec::new(),
            gen_id: 1,
        }
    }
}

impl Host for TestHost {
    fn asset_ready(&mut self, _object: ObjectId, asset: &str) -> bool {
        self.ready_assets.is_empty() || self.ready_assets.iter().any(|a| a == asset)
    }

    fn transport_ready(&mut self, _object: ObjectId, from: &str, to: &str) -> bool {
        self.ready_transports.is_empty()
            || self
                .ready_transports
                .iter()
                .any(|(f, t)| f == from && t == to)
    }

    fn generation(&self) -> u64 {
        self.gen_id
    }
}

/// Generates a minimal 2x2 RGBA PNG in memory using the `image` crate.
pub(crate) fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let img = image::RgbaImage::from_raw(w, h, rgba.to_vec()).unwrap();
    let mut cursor = std::io::Cursor::new(&mut out);
    img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
    out
}

/// Builds a binary-compressed PCD file with a crafted `uncompressed_size` and payload.
pub(crate) fn build_lzf_pcd_bytes(
    points: u32,
    compressed_len: u32,
    uncompressed_len: u32,
    payload: &[u8],
) -> Vec<u8> {
    let header = format!(
        "# .PCD v0.7 - Point Cloud Data file format\n\
         VERSION 0.7\n\
         FIELDS x y z\n\
         SIZE 4 4 4\n\
         TYPE F F F\n\
         COUNT 1 1 1\n\
         WIDTH {points}\n\
         HEIGHT 1\n\
         VIEWPOINT 0 0 0 1 0 0 0\n\
         POINTS {points}\n\
         DATA binary_compressed\n"
    );
    let mut bytes = header.into_bytes();
    bytes.extend_from_slice(&compressed_len.to_le_bytes());
    bytes.extend_from_slice(&uncompressed_len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// Compresses `raw` using valid PCD LZF encoding (literal runs & simple matches).
pub(crate) fn lzf_compress_literals(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in raw.chunks(32) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

/// Builds a synthetic valid `Atlas` at `atoms_log2 = 2` (4 leaves) where leaf 3 is empty (`frag_count = 0`).
pub(crate) fn synthetic_atlas_with_empty_leaf() -> Atlas {
    let prim = GpuPrim {
        p0: [-0.5, -0.5, 0.0],
        c0: pack_rgba8([220, 80, 60, 255]),
        e1: [1.0, 0.0, 0.0],
        c1: pack_rgba8([80, 220, 60, 255]),
        e2: [0.0, 1.0, 0.0],
        c2: pack_rgba8([60, 80, 220, 255]),
        n0: 0x8000_8000,
        n1: 0x8000_8000,
        n2: 0x8000_8000,
        flags: 0,
    };
    let frag = GpuFragment {
        prim: 0,
        s0: 0.0,
        s1: 1.0,
        cdf_end: 1.0,
    };
    // atoms_log2 = 2 => M = 4 leaves at indices 0..4, level 1 at 4..6, level 2 root at 6.
    let mut atoms = Vec::with_capacity(7);
    // Level 0 leaves (4 atoms): first 3 non-empty, leaf 3 has frag_count = 0!
    for i in 0..4 {
        atoms.push(GpuAtom {
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
            frag_start: 0,
            frag_count: if i == 3 { 0 } else { 1 },
            proxy_prim: 0,
            cone: 0,
        });
    }
    // Level 1 (2 atoms) + Level 2 root (1 atom)
    for _ in 0..3 {
        atoms.push(GpuAtom {
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
            frag_start: 0,
            frag_count: 1,
            proxy_prim: 0,
            cone: 0,
        });
    }
    Atlas {
        prims: vec![prim],
        fragments: vec![frag],
        atoms,
        atoms_log2: 2,
        bounds: Aabb {
            min: [-0.5, -0.5, -0.01],
            max: [0.5, 0.5, 0.01],
        },
        total_area: 0.5,
        content_hash: 0x1234_5678,
    }
}

/// Builds a synthetic `Atlas` whose single leaf holds `n_frags` equal-weight fragments.
pub(crate) fn dense_multi_frag_atlas(n_frags: usize) -> Atlas {
    let mut prims = Vec::with_capacity(n_frags);
    let mut fragments = Vec::with_capacity(n_frags);
    for i in 0..n_frags {
        let x = -0.5 + i as f32 / n_frags as f32;
        let dx = 1.0 / n_frags as f32;
        let c = pack_rgba8([(i & 0xff) as u8, ((i >> 8) & 0xff) as u8, 200, 255]);
        prims.push(GpuPrim {
            p0: [x, -0.5, 0.0],
            c0: c,
            e1: [dx, 0.0, 0.0],
            c1: c,
            e2: [0.0, 1.0, 0.0],
            c2: c,
            n0: 0x8000_8000,
            n1: 0x8000_8000,
            n2: 0x8000_8000,
            flags: 0,
        });
        fragments.push(GpuFragment {
            prim: i as u32,
            s0: 0.0,
            s1: 1.0,
            cdf_end: (i + 1) as f32 / n_frags as f32,
        });
    }
    let atom = GpuAtom {
        center: [0.0, 0.0, 0.0],
        radius: 1.0,
        frag_start: 0,
        frag_count: n_frags as u32,
        proxy_prim: 0,
        cone: 0,
    };
    Atlas {
        prims,
        fragments,
        atoms: vec![atom],
        atoms_log2: 0,
        bounds: Aabb {
            min: [-0.5, -0.5, -0.01],
            max: [0.5, 0.5, 0.01],
        },
        total_area: 1.0,
        content_hash: 0xDEAD_BEEF,
    }
}

/// Builds a mixed-area mesh: 1 huge triangle (area ~ 50) + 1 tiny triangle (area ~ 5e-7).
pub(crate) fn mixed_extreme_area_asset() -> SceneAsset {
    let huge = MeshData {
        name: "huge".to_string(),
        positions: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        indices: vec![0, 1, 2],
        normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
        colors: Some(vec![[200, 200, 200, 255]; 3]),
        ..MeshData::default()
    };
    let tiny = MeshData {
        name: "tiny".to_string(),
        positions: vec![[0.5, 0.5, 0.0], [0.501, 0.5, 0.0], [0.5, 0.501, 0.0]],
        indices: vec![0, 1, 2],
        normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
        colors: Some(vec![[255, 0, 0, 255]; 3]),
        ..MeshData::default()
    };
    SceneAsset {
        meshes: vec![huge, tiny],
        ..SceneAsset::default()
    }
}
