//! The script runtime's view of the asset store: answers from delivered state only.

use std::collections::{BTreeMap, BTreeSet};

use pck_bake::TransportOptions;
use pck_script::runtime::{Host, ObjectId};

use crate::assets::AssetStore;
use crate::error::EngineError;

/// Positive answers of the host, keyed by small integer ids of asset names.
///
/// An asset or transport that was once delivered stays delivered, so a positive answer is
/// remembered and later asked again without touching the store: one name lookup per name
/// (string comparisons only, no hashing, no allocation) and an integer set lookup. Names are
/// interned on first sight.
#[derive(Default)]
pub(super) struct ReadyCache {
    names: BTreeMap<String, u32>,
    assets: Vec<bool>,
    transports: BTreeSet<(u32, u32, bool)>,
}

impl ReadyCache {
    /// The id of `name`, interning it on first use.
    fn id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = u32::try_from(self.names.len()).unwrap_or(u32::MAX);
        self.names.insert(name.to_owned(), id);
        id
    }
}

/// Answers `asset_ready` / `transport_ready` from delivered state and starts the missing work.
///
/// Never blocks: a `false` answer has already queued the import, bake or transport job.
pub(super) struct EngineHost<'a> {
    /// The store whose delivered state is consulted.
    pub assets: &'a mut AssetStore,
    /// `fitted[object id]` is true when that object places shapes by their fit transform.
    pub fitted: &'a [bool],
    /// Options of the transport jobs this host starts.
    pub transport: TransportOptions,
    /// Errors from requests that could not be queued (unknown asset ids).
    pub errors: Vec<EngineError>,
    /// The engine's delivery counter: it advances whenever an asset or transport becomes
    /// available, so the runtime re-asks a waiting task only after something arrived.
    pub epoch: u64,
    /// Remembered positive answers.
    pub cache: &'a mut ReadyCache,
}

impl Host for EngineHost<'_> {
    fn asset_ready(&mut self, _object: ObjectId, asset: &str) -> bool {
        let id = self.cache.id(asset) as usize;
        if self.cache.assets.get(id) == Some(&true) {
            return true;
        }
        if self.assets.is_ready(asset) {
            if self.cache.assets.len() <= id {
                self.cache.assets.resize(id + 1, false);
            }
            self.cache.assets[id] = true;
            return true;
        }
        if let Err(e) = self.assets.request(asset) {
            self.errors.push(e);
        }
        false
    }

    fn transport_ready(&mut self, object: ObjectId, from: &str, to: &str) -> bool {
        let fitted = self.fitted.get(object.0 as usize).copied().unwrap_or(false);
        let key = (self.cache.id(from), self.cache.id(to), fitted);
        if self.cache.transports.contains(&key) {
            return true;
        }
        if !self.assets.transport_ready(from, to, fitted) {
            if let Err(e) = self
                .assets
                .request_transport(from, to, fitted, &self.transport)
            {
                self.errors.push(e);
            }
        }
        // A transport derived from its delivered reverse is available at once, without a
        // delivery that would advance the generation: answer from the state after the request.
        let ready = self.assets.transport_ready(from, to, fitted);
        if ready {
            self.cache.transports.insert(key);
        }
        ready
    }

    fn generation(&self) -> u64 {
        self.epoch
    }
}
