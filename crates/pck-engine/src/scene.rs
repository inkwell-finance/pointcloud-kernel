//! Scene files: the TOML schema, defaults, loading, saving and validation.

mod render;
mod validate;

use std::collections::BTreeMap;
use std::path::Path;

use pck_bake::types::{PointMass, TransportMode};
use serde::{Deserialize, Serialize};

use crate::error::EngineError;

pub use render::{
    AdditiveDesc, BudgetDesc, EnumerationDesc, ExecDesc, MathProfileDesc, ModeDesc, PostPassDesc,
    RenderDesc, SamplerDesc, TonemapDesc, TransportDesc,
};
#[allow(unused_imports)]
pub(crate) use validate::validate_object;
pub(crate) use validate::{check_targets, validate_object_with};

impl From<MathProfileDesc> for pck_core::MathProfile {
    fn from(v: MathProfileDesc) -> Self {
        match v {
            MathProfileDesc::FastGpu => pck_core::MathProfile::FastGpu,
            MathProfileDesc::StrictDeterministic => pck_core::MathProfile::StrictDeterministic,
        }
    }
}

/// The scene file version this build reads.
pub const SCENE_VERSION: i64 = 1;

/// How a baked asset weights its points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointMassDesc {
    /// Mass proportional to surfel area.
    #[default]
    Area,
    /// One unit per input point.
    Equal,
}

impl From<PointMassDesc> for PointMass {
    fn from(v: PointMassDesc) -> Self {
        match v {
            PointMassDesc::Area => PointMass::Area,
            PointMassDesc::Equal => PointMass::Equal,
        }
    }
}

impl From<TransportDesc> for TransportMode {
    fn from(v: TransportDesc) -> Self {
        match v {
            TransportDesc::Optimal => TransportMode::Optimal,
            TransportDesc::Hilbert => TransportMode::Hilbert,
            TransportDesc::Index => TransportMode::Index,
        }
    }
}

/// How an object's points are blended into the frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlendDesc {
    /// Nearest sample wins.
    #[default]
    Opaque,
    /// Samples accumulate energy.
    Additive,
}

/// One named asset: a file to import or a procedural generator spec.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AssetDesc {
    /// File path (relative paths resolve against the scene file's directory).
    pub path: Option<String>,
    /// Generator spec without the `proc:` prefix.
    pub proc: Option<String>,
    /// Point weighting. Default `area`.
    pub point_mass: PointMassDesc,
    /// Surfel neighbourhood size override.
    pub surfel_k: Option<usize>,
    /// Subdivide texels when sampling textured meshes.
    pub texel_subdivide: Option<bool>,
    /// Cap on imported points.
    pub max_points: Option<u64>,
    /// Cap on imported primitives.
    pub max_prims: Option<usize>,
}

/// One object instance in the scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObjectDesc {
    /// Unique non-empty name.
    pub name: String,
    /// Asset id this object starts as.
    pub source: String,
    /// Requested logical points. Default 1e12.
    pub points: Option<f64>,
    /// Explicit points-per-atom log2; overrides `points`.
    pub q: Option<u32>,
    /// Blend mode. Default opaque.
    pub blend: BlendDesc,
    /// Inline script source.
    pub script: Option<String>,
    /// Script file, relative to the scene file; inlined by `load`.
    pub script_file: Option<String>,
    /// World position.
    pub position: [f32; 3],
    /// Euler XYZ rotation in degrees.
    pub rotation: [f32; 3],
    /// Per-axis scale. Default `[1,1,1]`.
    pub scale: [f32; 3],
    /// Bounding radius to fit each shape to; `None` keeps asset units.
    pub fit: Option<f32>,
    /// Fixed LOD level; `None` is automatic.
    pub level: Option<u32>,
    /// Seed. Default 17.
    pub seed: u32,
    /// Script clock phase offset.
    pub phase: f32,
    /// Script clock speed. Default 1.
    pub speed: f32,
    /// Shade both faces.
    pub two_sided: bool,
    /// Skip lighting.
    pub unlit: bool,
    /// Point size in pixels. Default 1.
    pub point_size: f32,
    /// Energy multiplier. Default 1.
    pub energy: f32,
    /// Density multiplier. Default 1.
    pub density: f32,
    /// Whether the object is drawn. Default true.
    pub visible: bool,
}

impl Default for ObjectDesc {
    fn default() -> Self {
        Self {
            name: String::new(),
            source: String::new(),
            points: None,
            q: None,
            blend: BlendDesc::Opaque,
            script: None,
            script_file: None,
            position: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
            fit: None,
            level: None,
            seed: 17,
            phase: 0.0,
            speed: 1.0,
            two_sided: false,
            unlit: false,
            point_size: 1.0,
            energy: 1.0,
            density: 1.0,
            visible: true,
        }
    }
}

impl ObjectDesc {
    /// Explicit `q`, else the smallest `q <= 31` with `2^(atoms_log2 + q) >= points`.
    pub fn points_per_atom_log2(&self, atoms_log2: u32) -> u32 {
        if let Some(q) = self.q {
            return q;
        }
        let want = self.points.unwrap_or(1e12);
        (0..=31u32)
            .find(|q| 2f64.powi((atoms_log2 + q) as i32) >= want)
            .unwrap_or(31)
    }

    /// Logical point count `2^(P + q)`.
    pub fn logical_points(&self, atoms_log2: u32) -> u128 {
        1u128 << (atoms_log2 + self.points_per_atom_log2(atoms_log2))
    }
}

/// The camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CameraDesc {
    /// Eye position.
    pub eye: [f32; 3],
    /// Look-at target.
    pub target: [f32; 3],
    /// Up vector.
    pub up: [f32; 3],
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Near plane.
    pub near: f32,
    /// Far plane.
    pub far: f32,
}

impl Default for CameraDesc {
    fn default() -> Self {
        Self {
            eye: [0.0, 0.0, 3.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        }
    }
}

/// A whole scene file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SceneDesc {
    /// Schema version; must equal [`SCENE_VERSION`].
    pub version: i64,
    /// Assets by id.
    pub assets: BTreeMap<String, AssetDesc>,
    /// Objects (TOML array of tables `object`).
    #[serde(rename = "object")]
    pub objects: Vec<ObjectDesc>,
    /// Camera.
    pub camera: CameraDesc,
    /// Render settings.
    pub render: RenderDesc,
}

impl Default for SceneDesc {
    fn default() -> Self {
        Self {
            version: SCENE_VERSION,
            assets: BTreeMap::new(),
            objects: Vec::new(),
            camera: CameraDesc::default(),
            render: RenderDesc::default(),
        }
    }
}

impl SceneDesc {
    /// Parses and validates a scene from TOML text.
    pub fn from_toml_str(src: &str) -> Result<SceneDesc, EngineError> {
        let loose: toml::Value =
            toml::from_str(src).map_err(|e| EngineError::Scene(e.to_string()))?;
        match loose.get("version") {
            Some(toml::Value::Integer(v)) => {
                if *v != SCENE_VERSION {
                    return Err(EngineError::UnsupportedVersion {
                        found: *v,
                        supported: SCENE_VERSION,
                    });
                }
            }
            Some(_) => return Err(EngineError::Scene("`version` must be an integer".into())),
            None => return Err(EngineError::Scene("missing `version`".into())),
        }
        let scene: SceneDesc =
            toml::from_str(src).map_err(|e| EngineError::Scene(e.to_string()))?;
        scene.validate()?;
        Ok(scene)
    }

    /// Reads a scene file, inlines every `script_file` and resolves relative asset paths.
    pub fn load(path: &Path) -> Result<SceneDesc, EngineError> {
        let file_err = |p: &Path, source| EngineError::File {
            path: p.display().to_string(),
            source,
        };
        let text = std::fs::read_to_string(path).map_err(|e| file_err(path, e))?;
        let mut scene = SceneDesc::from_toml_str(&text)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        for object in &mut scene.objects {
            if let Some(file) = object.script_file.take() {
                let full = dir.join(&file);
                let src = std::fs::read_to_string(&full).map_err(|e| file_err(&full, e))?;
                object.script = Some(src);
            }
        }
        for asset in scene.assets.values_mut() {
            if let Some(p) = &asset.path {
                if Path::new(p).is_relative() {
                    asset.path = Some(dir.join(p).to_string_lossy().into_owned());
                }
            }
        }
        for pass in &mut scene.render.post_passes {
            if let Some(file) = pass.wgsl_file.take() {
                let full = dir.join(&file);
                let src = std::fs::read_to_string(&full).map_err(|e| file_err(&full, e))?;
                pass.wgsl = Some(src);
            }
        }
        scene.validate()?;
        Ok(scene)
    }

    /// Serializes to TOML text that `from_toml_str` reads back to an equal value.
    pub fn to_toml_string(&self) -> Result<String, EngineError> {
        toml::to_string(self).map_err(|e| EngineError::Scene(e.to_string()))
    }

    /// Checks every cross-field and range rule; errors name the offending object, asset or field.
    pub fn validate(&self) -> Result<(), EngineError> {
        validate::validate(self)
    }
}
