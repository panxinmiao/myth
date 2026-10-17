//! Immutable terrain metadata. Transport and page residency belong to AssetServer.

use std::sync::Arc;

/// One immutable terrain root. Page arrivals never replace this allocation.
///
/// Runtime handles, source URIs, pending requests and GPU resources are not part
/// of the portable root. AssetStorage supplies version/allocation identity.
#[derive(Debug, Clone)]
pub struct TerrainAsset {
    pub root: Arc<myth_terrain::Root>,
}

impl TerrainAsset {
    /// Validates the portable contract before the immutable asset is published.
    pub fn new(root: myth_terrain::Root) -> myth_terrain::Result<Self> {
        root.validate()?;
        Ok(Self {
            root: Arc::new(root),
        })
    }
}
