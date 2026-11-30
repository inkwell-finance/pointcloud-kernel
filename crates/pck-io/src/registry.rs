//! The format registry: dispatch by content sniffing, extension or `proc:` URI.

use crate::procedural::Generator;
use crate::util;
use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::traits::{Exporter, ImportOptions, Importer};
use std::io::Read;
use std::path::Path;

/// Number of leading bytes handed to [`Importer::sniff`].
const SNIFF_BYTES: u64 = 512;

/// Holds every registered importer, exporter and procedural generator.
///
/// Later registrations take precedence over earlier ones, so users can override a
/// built-in format.
#[derive(Default)]
pub struct Registry {
    importers: Vec<Box<dyn Importer>>,
    exporters: Vec<Box<dyn Exporter>>,
    generators: Vec<Box<dyn Generator>>,
}

fn lowercase_extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

impl Registry {
    /// A registry with nothing registered.
    pub fn empty() -> Self {
        Self::default()
    }

    /// A registry with every built-in importer, exporter and procedural generator.
    pub fn with_defaults() -> Self {
        let mut r = Self::empty();
        r.register_importer(Box::new(crate::formats::obj::ObjImporter));
        r.register_importer(Box::new(crate::formats::stl::StlImporter));
        r.register_importer(Box::new(crate::formats::ply::PlyImporter));
        r.register_importer(Box::new(crate::formats::off::OffImporter));
        r.register_importer(Box::new(crate::formats::xyz::XyzImporter));
        r.register_importer(Box::new(crate::formats::gltf2::GltfImporter));
        r.register_importer(Box::new(crate::formats::las_io::LasImporter));
        r.register_importer(Box::new(crate::formats::pcd::PcdImporter));
        r.register_exporter(Box::new(crate::export::ply::PlyExporter));
        r.register_exporter(Box::new(crate::export::xyz::XyzExporter));
        r.register_exporter(Box::new(crate::export::las_io::LasExporter));
        r.register_exporter(Box::new(crate::export::obj::ObjExporter));
        r.register_exporter(Box::new(crate::export::glb::GlbExporter));
        for g in crate::procedural::default_generators() {
            r.register_generator(g);
        }
        r
    }

    /// Registers an importer; it overrides earlier importers for the same format.
    pub fn register_importer(&mut self, importer: Box<dyn Importer>) {
        self.importers.push(importer);
    }

    /// Registers an exporter; it overrides earlier exporters for the same extension.
    pub fn register_exporter(&mut self, exporter: Box<dyn Exporter>) {
        self.exporters.push(exporter);
    }

    /// Registers a procedural generator; it overrides earlier generators of the same name.
    pub fn register_generator(&mut self, generator: Box<dyn Generator>) {
        self.generators.push(generator);
    }

    /// Registered importers in registration order.
    pub fn importers(&self) -> impl DoubleEndedIterator<Item = &dyn Importer> {
        self.importers
            .iter()
            .map(|i| -> &dyn Importer { i.as_ref() })
    }

    /// Registered exporters in registration order.
    pub fn exporters(&self) -> impl DoubleEndedIterator<Item = &dyn Exporter> {
        self.exporters
            .iter()
            .map(|e| -> &dyn Exporter { e.as_ref() })
    }

    /// Registered generators in registration order.
    pub fn generators(&self) -> impl DoubleEndedIterator<Item = &dyn Generator> {
        self.generators
            .iter()
            .map(|g| -> &dyn Generator { g.as_ref() })
    }

    /// Picks the importer for `path` whose `sniff` accepts `head`, falling back to the
    /// file extension. Later registrations win.
    pub fn importer_for(&self, path: &Path, head: &[u8]) -> Option<&dyn Importer> {
        if let Some(i) = self.importers().rev().find(|i| i.sniff(head)) {
            return Some(i);
        }
        let ext = lowercase_extension(path)?;
        self.importers()
            .rev()
            .find(|i| i.extensions().contains(&ext.as_str()))
    }

    /// Imports the file at `path`, then validates the resulting asset.
    pub fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        let mut head = Vec::new();
        std::fs::File::open(path)?
            .take(SNIFF_BYTES)
            .read_to_end(&mut head)?;
        let importer = self
            .importer_for(path, &head)
            .ok_or_else(|| IoError::Unsupported(format!("unknown format: {}", path.display())))?;
        util::finish(importer.import(path, opts)?)
    }

    /// Imports a file path or a `proc:<name>?key=value&...` procedural URI.
    pub fn import_uri(&self, uri: &str, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        match uri.strip_prefix("proc:") {
            Some(spec) => util::finish(crate::procedural::generate(spec, self.generators())?),
            None => self.import(Path::new(uri), opts),
        }
    }

    /// Exports `asset` to `path`, choosing the exporter by file extension.
    pub fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let exporter = lowercase_extension(path)
            .and_then(|ext| {
                self.exporters()
                    .rev()
                    .find(|e| e.extensions().contains(&ext.as_str()))
            })
            .ok_or_else(|| {
                IoError::Unsupported(format!("no exporter for extension: {}", path.display()))
            })?;
        exporter.export(asset, path)
    }

    /// Sorted, deduplicated extensions that can be imported.
    pub fn import_extensions(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self
            .importers()
            .flat_map(|i| i.extensions().iter().copied())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Sorted, deduplicated extensions that can be exported.
    pub fn export_extensions(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self
            .exporters()
            .flat_map(|e| e.extensions().iter().copied())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}
