//! Importer and exporter extension traits.

use crate::asset::SceneAsset;
use crate::error::IoError;

/// Options controlling an import.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportOptions {
    /// Merge the node hierarchy into flat geometry where possible (default `true`).
    pub merge_nodes: bool,
    /// Optional cap on the number of points kept from point-cloud inputs.
    pub max_points: Option<u64>,
    /// Recenter large-coordinate data around `SceneAsset::origin` (default `true`).
    pub recenter: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            merge_nodes: true,
            max_points: None,
            recenter: true,
        }
    }
}

/// A file-format reader.
pub trait Importer: Send + Sync {
    /// Short format name, e.g. `"obj"`, `"gltf"`.
    fn name(&self) -> &'static str;
    /// Lowercase file extensions without the dot.
    fn extensions(&self) -> &'static [&'static str];
    /// Magic-byte check on the first (at most 512) bytes of the file.
    fn sniff(&self, head: &[u8]) -> bool;
    /// Reads the file at `path` into a scene asset.
    fn import(&self, path: &std::path::Path, opts: &ImportOptions) -> Result<SceneAsset, IoError>;
}

/// A file-format writer.
pub trait Exporter: Send + Sync {
    /// Short format name.
    fn name(&self) -> &'static str;
    /// Lowercase file extensions without the dot.
    fn extensions(&self) -> &'static [&'static str];
    /// Writes `asset` to `path`.
    fn export(&self, asset: &SceneAsset, path: &std::path::Path) -> Result<(), IoError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_contract() {
        let o = ImportOptions::default();
        assert!(o.merge_nodes);
        assert!(o.recenter);
        assert_eq!(o.max_points, None);
    }
}
