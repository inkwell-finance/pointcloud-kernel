//! GPU records owned by `pck-gpu`, declared once with `pck_core::gpu_struct!`.

pck_core::gpu_struct! {
    /// One evaluated logical point plus the addressing it came from (80 bytes).
    pub struct GpuPointEval as "PointEval" {
        /// Final world position.
        pub pos: [f32; 3] => "vec3<f32>",
        /// Final point size in pixels.
        pub size: f32 => "f32",
        /// Final unit normal.
        pub normal: [f32; 3] => "vec3<f32>",
        /// 1 when every output component is finite, else 0.
        pub valid: u32 => "u32",
        /// Final linear rgb plus alpha/energy.
        pub color: [f32; 4] => "vec4<f32>",
        /// Leaf atom on A.
        pub leaf: u32 => "u32",
        /// Local point index inside the leaf.
        pub j: u32 => "u32",
        /// Identity leaf feeding the point seed.
        pub ident_leaf: u32 => "u32",
        /// Leaf atom on B (`leaf` when not morphing).
        pub leaf_b: u32 => "u32",
        /// The seed as scripts see it in register 6: unit direction xyz, then `w`.
        pub seed: [f32; 4] => "vec4<f32>",
    }
}

pck_core::gpu_struct! {
    /// One probe query (16 bytes).
    pub struct GpuProbeQuery as "ProbeQuery" {
        /// Object index.
        pub object: u32 => "u32",
        /// Leaf (address query) or node (ordinal query).
        pub a: u32 => "u32",
        /// Local point index `j` (address query) or sample ordinal `k` (ordinal query).
        pub b: u32 => "u32",
        /// `PROBE_ORDINAL` and `PROBE_PROXY` bits.
        pub flags: u32 => "u32",
    }
}

pck_core::gpu_struct! {
    /// One captured sample, as written by the `Capture` raster variant (20 bytes, stride 20).
    pub struct GpuCaptureRecord as "CaptureRecord" {
        /// Object index.
        pub object: u32 => "u32",
        /// Leaf of the sample.
        pub leaf: u32 => "u32",
        /// Sample index within the leaf.
        pub j: u32 => "u32",
        /// Pixel index (`y * width + x`).
        pub pix: u32 => "u32",
        /// Bits of the `f32` view depth.
        pub depth_bits: u32 => "u32",
    }
}

/// Query flag: `(a, b)` is `(node, k)` instead of `(leaf, j)`.
pub const PROBE_ORDINAL: u32 = 1;
/// Query flag: sample the node proxy surfel instead of the leaf surface.
pub const PROBE_PROXY: u32 = 2;

/// WGSL text of the records and their flag constants.
pub fn wgsl_records() -> String {
    format!(
        "const PROBE_ORDINAL: u32 = {PROBE_ORDINAL}u;\nconst PROBE_PROXY: u32 = {PROBE_PROXY}u;\n{}{}{}",
        GpuPointEval::wgsl(),
        GpuProbeQuery::wgsl(),
        GpuCaptureRecord::wgsl()
    )
}

/// Every record as `(WGSL name, size_of, layout())`, for layout tests.
#[allow(clippy::type_complexity)]
pub fn record_structs() -> Vec<(&'static str, usize, Vec<(&'static str, usize, usize)>)> {
    use std::mem::size_of as sz;
    vec![
        (
            GpuPointEval::WGSL_NAME,
            sz::<GpuPointEval>(),
            GpuPointEval::layout(),
        ),
        (
            GpuProbeQuery::WGSL_NAME,
            sz::<GpuProbeQuery>(),
            GpuProbeQuery::layout(),
        ),
        (
            GpuCaptureRecord::WGSL_NAME,
            sz::<GpuCaptureRecord>(),
            GpuCaptureRecord::layout(),
        ),
    ]
}
