//! Render settings section of the scene schema.

use serde::{Deserialize, Serialize};

/// Render mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModeDesc {
    /// Single-pass packed visibility.
    Fast,
    /// Depth-tolerant weighted accumulation.
    #[default]
    Hq,
}

/// Tonemap operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TonemapDesc {
    /// No curve.
    Identity,
    /// Filmic curve.
    #[default]
    Filmic,
    /// Exponential exposure curve.
    Exposure,
}

/// Additive blend law.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AdditiveDesc {
    /// Linear sum.
    #[default]
    Linear,
    /// Canvas-style saturating sum.
    Canvas,
}

/// Point sampler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplerDesc {
    /// Owen-scrambled low discrepancy.
    #[default]
    Owen,
    /// Hashed independent samples.
    Hashed,
}

/// Budget distribution rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BudgetDesc {
    /// Exact fractional distribution.
    #[default]
    Exact,
    /// Rounded per-instance counts.
    Rounded,
}

/// How the samples of a node are grouped into work items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EnumerationDesc {
    /// One lane per leaf: every leaf of a node is visited once per frame.
    #[default]
    Leaf,
    /// Consecutive sample ordinals per item (ablation baseline).
    Ordinal,
}

/// Script execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecDesc {
    /// Pick automatically.
    #[default]
    Auto,
    /// Compile shape programs to native shader code.
    Jit,
    /// Interpret bytecode.
    Vm,
}

/// GPU shader math profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MathProfileDesc {
    /// Fast hardware GPU math (default).
    #[default]
    FastGpu,
    /// Bit-faithful deterministic math.
    StrictDeterministic,
}

/// Morph transport pairing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TransportDesc {
    /// Optimal transport.
    #[default]
    Optimal,
    /// Hilbert-order identity coupling.
    Hilbert,
    /// Identity permutation.
    Index,
}

/// One scene-file post pass: a WGSL body defining
/// `fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32>` (it may read
/// `globals`, `src_color` and `src_depth`), run after the named pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PostPassDesc {
    /// Unique non-empty name; must not collide with a built-in pass.
    pub name: String,
    /// Built-in pass or earlier user pass this one runs after. Default `energy`.
    pub after: String,
    /// Inline WGSL body.
    pub wgsl: Option<String>,
    /// WGSL file relative to the scene file; inlined by `SceneDesc::load`.
    pub wgsl_file: Option<String>,
    /// Whether the pass runs. Default true.
    pub enabled: bool,
}

impl Default for PostPassDesc {
    fn default() -> Self {
        Self {
            name: String::new(),
            after: "energy".to_string(),
            wgsl: None,
            wgsl_file: None,
            enabled: true,
        }
    }
}

/// Frame, quality and post-processing settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderDesc {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Render mode.
    pub mode: ModeDesc,
    /// Atoms per object, log2 (`P`).
    pub atoms_log2: u32,
    /// Target samples per pixel; default 4 (fast) or 8 (hq).
    pub target_spp: Option<f32>,
    /// Absolute samples per frame.
    pub sample_budget: Option<u64>,
    /// Samples per pixel budget when `sample_budget` is unset; default 1 (fast) or 16 (hq).
    pub budget_per_pixel: Option<f32>,
    /// Pixel size below which an instance renders as a proxy; 0 disables proxies.
    pub proxy_px: f32,
    /// Relative depth tolerance of hq accumulation.
    pub hq_depth_tolerance: f32,
    /// Work item buffer capacity override.
    pub work_item_capacity: Option<u32>,
    /// GPU memory budget in MiB.
    pub memory_budget_mib: Option<u64>,
    /// Hole filling pass.
    pub hole_fill: bool,
    /// Eye-dome lighting pass.
    pub edl: bool,
    /// EDL strength.
    pub edl_strength: f32,
    /// Blend silhouette pixels by their estimated coverage (high-quality mode only).
    pub coverage_aa: bool,
    /// Bloom pass.
    pub bloom: bool,
    /// Bloom strength.
    pub bloom_strength: f32,
    /// Linear luminance above which a pixel feeds the bloom (0 blooms all light).
    pub bloom_threshold: f32,
    /// Tonemap operator.
    pub tonemap: TonemapDesc,
    /// Exposure multiplier.
    pub exposure: f32,
    /// Additive blend law.
    pub additive: AdditiveDesc,
    /// Temporal accumulation.
    pub progressive: bool,
    /// Linear background colour.
    pub background: [f32; 3],
    /// Light direction (normalized on use).
    pub light_dir: [f32; 3],
    /// Ambient light in [0, 1].
    pub ambient: f32,
    /// Point sampler.
    pub sampler: SamplerDesc,
    /// Budget rule.
    pub budget: BudgetDesc,
    /// Script backend.
    pub exec: ExecDesc,
    /// GPU shader math profile (`fast_gpu` default vs `strict_deterministic`).
    pub math_profile: MathProfileDesc,
    /// Work-item enumeration.
    pub enumeration: EnumerationDesc,
    /// High-quality accumulation keeps only samples facing the same way as the nearest one
    /// (false averages every sample within the depth tolerance: ablation baseline).
    pub facing_accumulation: bool,
    /// Use identity index maps when possible.
    pub identity_maps: bool,
    /// Morph transport mode.
    pub transport: TransportDesc,
    /// Global seed.
    pub seed: u32,
    /// Fixed time step in seconds.
    pub dt: f32,
    /// Frame cadence of real-time loops (viewer, benchmarks): frames start on a grid of this
    /// many per second so they are delivered evenly (default 250: a 4 ms grid); `0` is unlimited. Offline rendering of
    /// image sequences is never paced.
    pub max_fps: f32,
    /// Upload bandwidth per frame in MiB (default 2: at a 4 ms frame grid that is 500 MiB/s of
    /// staging traffic, small enough that an arriving asset does not lengthen frames).
    pub upload_mib_per_frame: f32,
    /// Custom post passes of the scene (TOML `[[render.post_pass]]`), inserted in list order.
    #[serde(rename = "post_pass", default)]
    pub post_passes: Vec<PostPassDesc>,
}

impl Default for RenderDesc {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            mode: ModeDesc::Hq,
            atoms_log2: 14,
            target_spp: None,
            sample_budget: None,
            budget_per_pixel: None,
            proxy_px: 1.0,
            hq_depth_tolerance: 0.01,
            work_item_capacity: None,
            memory_budget_mib: None,
            hole_fill: true,
            edl: true,
            edl_strength: 1.0,
            coverage_aa: true,
            bloom: false,
            bloom_strength: 0.2,
            bloom_threshold: 1.0,
            tonemap: TonemapDesc::Filmic,
            exposure: 1.0,
            additive: AdditiveDesc::Linear,
            progressive: false,
            background: [0.0; 3],
            light_dir: [1.0, 2.0, 3.0],
            ambient: 0.25,
            sampler: SamplerDesc::Owen,
            budget: BudgetDesc::Exact,
            exec: ExecDesc::Auto,
            math_profile: MathProfileDesc::FastGpu,
            enumeration: EnumerationDesc::Leaf,
            facing_accumulation: true,
            identity_maps: true,
            transport: TransportDesc::Optimal,
            seed: 17,
            dt: 1.0 / 120.0,
            max_fps: 250.0,
            upload_mib_per_frame: 2.0,
            post_passes: Vec::new(),
        }
    }
}

impl RenderDesc {
    /// Target samples per pixel: explicit, else 4 for fast and 8 for hq.
    pub fn resolved_target_spp(&self) -> f32 {
        self.target_spp.unwrap_or(match self.mode {
            ModeDesc::Fast => 4.0,
            ModeDesc::Hq => 8.0,
        })
    }

    /// Samples per frame: `sample_budget`, else `ceil(budget_per_pixel * width * height)`.
    pub fn resolved_sample_budget(&self) -> u64 {
        self.sample_budget.unwrap_or_else(|| {
            let per_px = f64::from(self.budget_per_pixel.unwrap_or(match self.mode {
                ModeDesc::Fast => 1.0,
                ModeDesc::Hq => 16.0,
            }));
            (per_px * f64::from(self.width) * f64::from(self.height)).ceil() as u64
        })
    }
}
