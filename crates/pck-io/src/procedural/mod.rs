//! Procedural shape generators addressed as `proc:<name>?key=value&...`.
//!
//! A [`Generator`] turns a [`Params`] set into a [`SceneAsset`]. Generators are looked up by
//! [`Generator::name`] only; adding a shape means implementing the trait in a new file and
//! registering it, there is no central dispatch on names. Everything here is deterministic:
//! pseudo-random draws come from [`Rng`], which hashes `(index, seed)` with PCG3D.

use std::collections::BTreeMap;

use pck_core::asset::{MeshData, SceneAsset};
use pck_core::error::IoError;
use pck_core::hash::{pcg3d, unit_f32};

mod edges;
mod shapes;

pub use edges::{edge_ribbons, mesh_area};
pub use shapes::{Octahedron, Sphere, Torus};

/// A named procedural shape.
pub trait Generator: Send + Sync {
    /// The `<name>` in `proc:<name>?key=value&...`.
    fn name(&self) -> &'static str;
    /// One line listing the parameters and their defaults.
    fn describe(&self) -> &'static str;
    /// Builds the shape. Must be deterministic in `params`.
    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError>;
}

/// Keys every built-in generator accepts in addition to its own.
const COMMON_KEYS: &[&str] = &["seed", "color", "edge_share", "edge_width"];

pub(crate) fn parse_error(message: String) -> IoError {
    IoError::Parse {
        format: "proc",
        offset: 0,
        message,
    }
}

/// Parsed `key=value&key=value` query.
#[derive(Clone, Debug, Default)]
pub struct Params {
    map: BTreeMap<String, String>,
}

impl Params {
    /// Parses a query string; the empty string gives no parameters. Later duplicates win.
    pub fn parse(query: &str) -> Result<Params, IoError> {
        let mut map = BTreeMap::new();
        for segment in query.split('&').filter(|s| !s.is_empty()) {
            let Some((key, value)) = segment.split_once('=') else {
                return Err(parse_error(format!(
                    "parameter '{segment}' is not of the form key=value"
                )));
            };
            let key = key.trim();
            if key.is_empty() {
                return Err(parse_error(format!(
                    "parameter '{segment}' has an empty key"
                )));
            }
            map.insert(key.to_string(), value.trim().to_string());
        }
        Ok(Params { map })
    }

    /// Whether `key` was given.
    pub fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    /// The raw text of `key`.
    pub fn raw(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(String::as_str)
    }

    /// A finite float parameter.
    pub fn f32(&self, key: &str, default: f32) -> Result<f32, IoError> {
        match self.raw(key) {
            None => Ok(default),
            Some(v) => v
                .parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| {
                    parse_error(format!("parameter '{key}': '{v}' is not a finite number"))
                }),
        }
    }

    /// An unsigned integer parameter.
    pub fn u32(&self, key: &str, default: u32) -> Result<u32, IoError> {
        match self.raw(key) {
            None => Ok(default),
            Some(v) => v.parse::<u32>().map_err(|_| {
                parse_error(format!(
                    "parameter '{key}': '{v}' is not an unsigned integer"
                ))
            }),
        }
    }

    /// A boolean parameter: `1/0`, `true/false`, `yes/no`, `on/off`.
    pub fn bool(&self, key: &str, default: bool) -> Result<bool, IoError> {
        match self.raw(key) {
            None => Ok(default),
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" => Ok(false),
                _ => Err(parse_error(format!(
                    "parameter '{key}': '{v}' is not a boolean"
                ))),
            },
        }
    }

    /// A colour as `rrggbb` or `rrggbbaa` hex, optionally prefixed by `#`.
    pub fn color(&self, key: &str, default: [u8; 4]) -> Result<[u8; 4], IoError> {
        let Some(v) = self.raw(key) else {
            return Ok(default);
        };
        let hex = v.strip_prefix('#').unwrap_or(v);
        let bad = || parse_error(format!("parameter '{key}': '{v}' is not an rrggbb colour"));
        if !(hex.len() == 6 || hex.len() == 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(bad());
        }
        let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| bad());
        let alpha = if hex.len() == 8 { byte(6)? } else { 255 };
        Ok([byte(0)?, byte(2)?, byte(4)?, alpha])
    }

    /// The `seed` parameter, default 17.
    pub fn seed(&self) -> Result<u32, IoError> {
        self.u32("seed", 17)
    }

    /// Keys present that are not in `known`.
    pub fn unknown_keys(&self, known: &[&str]) -> Vec<String> {
        self.map
            .keys()
            .filter(|k| !known.contains(&k.as_str()))
            .cloned()
            .collect()
    }

    /// Fails with [`IoError::Unsupported`] naming the first key outside `own` and the common keys.
    pub(crate) fn check_keys(&self, own: &[&str]) -> Result<(), IoError> {
        let mut known: Vec<&str> = COMMON_KEYS.to_vec();
        known.extend_from_slice(own);
        match self.unknown_keys(&known).into_iter().next() {
            Some(k) => Err(IoError::Unsupported(format!("unknown parameter '{k}'"))),
            None => Ok(()),
        }
    }
}

/// Generates the shape named by `spec` (`name` or `name?query`) from `generators`.
pub fn generate<'a>(
    spec: &str,
    mut generators: impl Iterator<Item = &'a dyn Generator>,
) -> Result<SceneAsset, IoError> {
    let (name, query) = spec.split_once('?').unwrap_or((spec, ""));
    let name = name.trim();
    let params = Params::parse(query)?;
    match generators.find(|g| g.name() == name) {
        Some(g) => g.generate(&params),
        None => Err(IoError::Unsupported(format!("unknown generator '{name}'"))),
    }
}

/// Every built-in generator.
pub fn default_generators() -> Vec<Box<dyn Generator>> {
    vec![Box::new(Octahedron), Box::new(Sphere), Box::new(Torus)]
}

/// Deterministic random stream: draw `i` is `unit_f32(pcg3d([i, seed, 0x9E37_79B9])[0])`.
#[derive(Clone, Debug)]
pub struct Rng {
    seed: u32,
    index: u32,
}

impl Rng {
    /// A stream for `seed`, starting at draw 0.
    pub fn new(seed: u32) -> Self {
        Self { seed, index: 0 }
    }

    /// Next uniform value in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let v = unit_f32(pcg3d([self.index, self.seed, 0x9E37_79B9])[0]);
        self.index = self.index.wrapping_add(1);
        v
    }

    /// Uniform in `[a, b)`.
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + self.next_f32() * (b - a)
    }

    /// Uniform integer in `[a, b]` inclusive.
    pub fn int(&mut self, a: u32, b: u32) -> u32 {
        let span = b.saturating_sub(a) + 1;
        (a + (self.next_f32() * span as f32) as u32).min(b)
    }

    /// Uniform index in `[0, n)`; 0 when `n` is 0.
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next_f32() * n as f32) as usize).min(n.saturating_sub(1))
    }

    /// Uniformly distributed unit vector.
    pub fn dir(&mut self) -> [f32; 3] {
        let z = self.next_f32() * 2.0 - 1.0;
        let a = self.next_f32() * std::f32::consts::TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * a.cos(), z, r * a.sin()]
    }
}

pub(crate) type Edge = ([f32; 3], [f32; 3]);

pub(crate) fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// Unit vector, or `None` when too short to normalise.
pub(crate) fn unit(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = length(a);
    (l > 1e-12).then(|| [a[0] / l, a[1] / l, a[2] / l])
}

/// Builds a flat-shaded mesh (three vertices per triangle) from a closed polyhedron whose faces
/// are wound arbitrarily; each face is turned to face away from `centre`. Degenerate faces are
/// dropped.
pub(crate) fn flat_mesh(name: &str, tris: &[[[f32; 3]; 3]], centre: [f32; 3]) -> MeshData {
    let mut mesh = MeshData {
        name: name.to_string(),
        ..MeshData::default()
    };
    let mut normals = Vec::with_capacity(tris.len() * 3);
    for [a, b, c] in tris {
        let mut n = cross(sub(*b, *a), sub(*c, *a));
        let flip = dot(n, sub(*a, centre)) < 0.0;
        if flip {
            n = [-n[0], -n[1], -n[2]];
        }
        let Some(n) = unit(n) else { continue };
        let (b, c) = if flip { (c, b) } else { (b, c) };
        let base = mesh.positions.len() as u32;
        mesh.positions.extend([*a, *b, *c]);
        normals.extend([n; 3]);
        mesh.indices.extend([base, base + 1, base + 2]);
    }
    mesh.normals = Some(normals);
    mesh
}

/// Reverses triangle winding when, on balance, it disagrees with the vertex normals.
pub(crate) fn orient_to_normals(mesh: &mut MeshData) {
    let Some(normals) = mesh.normals.as_ref() else {
        return;
    };
    let mut agreement = 0.0_f64;
    for t in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
        let g = cross(
            sub(mesh.positions[b], mesh.positions[a]),
            sub(mesh.positions[c], mesh.positions[a]),
        );
        let n = [
            normals[a][0] + normals[b][0] + normals[c][0],
            normals[a][1] + normals[b][1] + normals[c][1],
            normals[a][2] + normals[b][2] + normals[c][2],
        ];
        agreement += f64::from(dot(g, n));
    }
    if agreement < 0.0 {
        for t in mesh.indices.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }
}

/// Finishes a generator: applies `color`, adds the `edges` ribbon mesh when `edge_share` (default
/// `default_share`) is positive, and validates the asset.
pub(crate) fn assemble(
    name: &str,
    mut mesh: MeshData,
    feature_edges: &[Edge],
    params: &Params,
    default_share: f32,
) -> Result<SceneAsset, IoError> {
    let share = params.f32("edge_share", default_share)?;
    let width = params.f32("edge_width", 0.004)?;
    if share >= 1.0 {
        return Err(parse_error(format!(
            "parameter 'edge_share': {share} must be below 1"
        )));
    }
    if width <= 0.0 {
        return Err(parse_error(format!(
            "parameter 'edge_width': {width} must be positive"
        )));
    }
    let colour = if params.has("color") {
        Some(params.color("color", [255; 4])?)
    } else {
        None
    };
    mesh.name = name.to_string();
    let face_mass = mesh_area(&mesh) * f64::from(mesh.weight);
    let ribbons = edge_ribbons(feature_edges, width, face_mass, share);
    let mut meshes = vec![mesh];
    meshes.extend(ribbons);
    if let Some(c) = colour {
        for m in &mut meshes {
            m.colors = Some(vec![c; m.positions.len()]);
        }
    }
    let asset = SceneAsset {
        meshes,
        source_format: "proc".to_string(),
        ..SceneAsset::default()
    };
    asset.validate()?;
    Ok(asset)
}
