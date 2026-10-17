use std::{collections::BTreeMap, sync::Arc};

use myth_core::{AssetError, Error, Result};
use myth_resources::{TerrainAsset, TerrainHandle};
use myth_terrain::{
    COVR, ContainerIndex, ContainerLocation, CoveragePage, HGHT, HeightPage, MAX_ROOT_BYTES,
    PageCoord, PageKey, PagePayload, Root, WGHT, WeightPage,
};
use parking_lot::Mutex;
use serde::Serialize;

use crate::{
    AssetServer,
    io::{
        AssetByteRange, AssetFullResponsePolicy, AssetReadCancellation, AssetReader,
        AssetReaderVariant, AssetSource, asset_diagnostic_for_log, asset_source_for_log,
    },
};

pub(crate) fn terrain_error(error: impl std::fmt::Display) -> Error {
    Error::Asset(AssetError::InvalidData(format!("terrain: {error}")))
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainIoStats {
    pub requests: u64,
    pub bytes_read: u64,
    pub indices_decoded: u64,
    pub payloads_decoded: u64,
    /// Last 256 successful reads, for diagnostics rather than an unbounded log.
    pub recent_reads: Vec<TerrainReadEvent>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TerrainReadEvent {
    pub uri: String,
    pub offset: u64,
    pub length: u64,
    pub purpose: String,
}

impl TerrainIoStats {
    fn record(&mut self, uri: &str, offset: u64, length: u64, purpose: &str) {
        self.requests += 1;
        self.bytes_read += length;
        if self.recent_reads.len() == 256 {
            self.recent_reads.remove(0);
        }
        self.recent_reads.push(TerrainReadEvent {
            uri: asset_source_for_log(uri),
            offset,
            length,
            purpose: purpose.into(),
        });
    }
}

/// All three required payloads of one independently decoded terrain page.
#[derive(Debug)]
pub struct TerrainPage {
    pub coord: PageCoord,
    pub heights: HeightPage,
    pub coverage: CoveragePage,
    pub weights: WeightPage,
}

impl TerrainPage {
    #[must_use]
    pub fn decoded_bytes(&self) -> usize {
        self.heights.ticks.len() * 8
            + self.coverage.cells.len()
            + self.weights.palette.len() * 4
            + self.weights.weights.len()
    }
}

/// Immutable root and range reader. Only visited container indices are cached.
pub struct TerrainSource {
    pub root: Arc<Root>,
    uri: String,
    reader: AssetReaderVariant,
    indices: Mutex<BTreeMap<ContainerLocation, Arc<ContainerIndex>>>,
    stats: Mutex<TerrainIoStats>,
}

impl TerrainSource {
    pub async fn open(source: impl AssetSource) -> Result<Self> {
        let uri = source.uri().into_owned();
        let filename = source
            .filename()
            .ok_or_else(|| terrain_error("source has no filename"))?
            .into_owned();
        let reader = AssetReaderVariant::new(&source)?;
        let bytes = reader
            .read_bytes_limited(&filename, MAX_ROOT_BYTES as u64)
            .await?;
        let root = Root::from_json(&bytes).map_err(terrain_error)?;
        let mut stats = TerrainIoStats::default();
        stats.record(&uri, 0, bytes.len() as u64, "root");
        Ok(Self {
            root: Arc::new(root),
            uri,
            reader,
            indices: Mutex::new(BTreeMap::new()),
            stats: Mutex::new(stats),
        })
    }

    #[must_use]
    pub fn uri(&self) -> &str {
        &self.uri
    }

    #[must_use]
    pub fn stats(&self) -> TerrainIoStats {
        self.stats.lock().clone()
    }

    #[must_use]
    pub fn cached_index_bytes(&self) -> u64 {
        self.indices
            .lock()
            .keys()
            .filter_map(|location| self.root.container(*location))
            .map(|container| container.index_byte_length)
            .sum()
    }

    /// Discards metadata cache without changing the immutable root or counters.
    pub fn clear_index_cache(&self) {
        self.indices.lock().clear();
    }

    pub async fn index(
        &self,
        location: ContainerLocation,
        cancellation: AssetReadCancellation,
    ) -> Result<Arc<ContainerIndex>> {
        if let Some(index) = self.indices.lock().get(&location).cloned() {
            return Ok(index);
        }
        let reference = self
            .root
            .container(location)
            .ok_or_else(|| terrain_error("page has no container"))?;
        let range = AssetByteRange::new(0, reference.index_byte_length)?;
        let read = self
            .reader
            .read_bytes_range_cancellable(
                &reference.uri,
                range,
                AssetFullResponsePolicy::Reject,
                cancellation,
            )
            .await?;
        if read.complete_length() != reference.byte_length {
            return Err(terrain_error("container length differs from root"));
        }
        let index = Arc::new(
            ContainerIndex::parse(read.bytes(), &self.root, reference, location)
                .map_err(terrain_error)?,
        );
        {
            let mut stats = self.stats.lock();
            stats.record(&reference.uri, 0, read.bytes().len() as u64, "index");
            stats.indices_decoded += 1;
        }
        self.indices.lock().insert(location, index.clone());
        Ok(index)
    }

    pub async fn read_page(
        &self,
        coord: PageCoord,
        cancellation: AssetReadCancellation,
    ) -> Result<TerrainPage> {
        let location = coord.location(&self.root.grid);
        let index = self.index(location, cancellation.clone()).await?;
        let reference = self
            .root
            .container(location)
            .ok_or_else(|| terrain_error("missing container"))?;
        let mut payloads = Vec::with_capacity(3);
        for kind in [HGHT, COVR, WGHT] {
            let key = PageKey { kind, coord };
            let entry = index
                .entries
                .iter()
                .find(|entry| entry.key == key)
                .ok_or_else(|| terrain_error("missing required page"))?;
            let payload = read_terrain_payload(
                &self.reader,
                &reference.uri,
                reference.byte_length,
                &self.root,
                entry,
                cancellation.clone(),
            )
            .await?;
            {
                let mut stats = self.stats.lock();
                stats.record(
                    &reference.uri,
                    entry.payload_offset,
                    entry.stored_bytes,
                    "payload",
                );
                stats.payloads_decoded += 1;
            }
            payloads.push(payload);
        }
        let PagePayload::Weight(weights) = payloads.pop().unwrap() else {
            return Err(terrain_error("invalid WGHT type"));
        };
        let PagePayload::Coverage(coverage) = payloads.pop().unwrap() else {
            return Err(terrain_error("invalid COVR type"));
        };
        let PagePayload::Height(heights) = payloads.pop().unwrap() else {
            return Err(terrain_error("invalid HGHT type"));
        };
        Ok(TerrainPage {
            coord,
            heights,
            coverage,
            weights,
        })
    }
}

/// Exact-range adapter shared by production loading and instrumented readers.
/// No other payload or whole-container fallback is read.
pub async fn read_terrain_payload<R: AssetReader>(
    reader: &R,
    uri: &str,
    container_length: u64,
    root: &Root,
    entry: &myth_terrain::DirectoryEntry,
    cancellation: AssetReadCancellation,
) -> Result<PagePayload> {
    let range = AssetByteRange::new(entry.payload_offset, entry.stored_bytes)?;
    let response = reader
        .read_bytes_range_cancellable(
            uri,
            range,
            AssetFullResponsePolicy::Reject,
            cancellation.clone(),
        )
        .await?;
    if response.used_full_response() || response.complete_length() != container_length {
        return Err(terrain_error(
            "range response length or mode does not match container",
        ));
    }
    if cancellation.is_cancelled() {
        return Err(terrain_error("page read cancelled"));
    }
    myth_terrain::decode_page(root, entry, response.bytes()).map_err(terrain_error)
}

impl AssetServer {
    /// Opens a new immutable metadata snapshot. Repeated URIs may represent new
    /// revisions and are intentionally not deduplicated by URI alone.
    pub async fn load_terrain_async(&self, source: impl AssetSource) -> Result<TerrainHandle> {
        let source = Arc::new(TerrainSource::open(source).await?);
        let handle = self.terrains.add(TerrainAsset {
            root: source.root.clone(),
        });
        self.terrain_sources.write().insert(handle, source);
        Ok(handle)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_terrain(&self, source: impl AssetSource) -> Result<TerrainHandle> {
        crate::server::get_asset_runtime().block_on(self.load_terrain_async(source))
    }

    /// Failure leaves the old asset intact. Existing streamers reject completed
    /// jobs from the old allocation even if the URI/revision text is reused.
    pub async fn reload_terrain_async(
        &self,
        handle: TerrainHandle,
        source: impl AssetSource,
    ) -> Result<()> {
        let candidate = Arc::new(TerrainSource::open(source).await?);
        let mut sources = self.terrain_sources.write();
        if self
            .terrains
            .update(
                handle,
                TerrainAsset {
                    root: candidate.root.clone(),
                },
            )
            .is_none()
        {
            return Err(terrain_error("terrain handle was removed during reload"));
        }
        sources.insert(handle, candidate);
        Ok(())
    }

    #[must_use]
    pub fn terrain_source(&self, handle: TerrainHandle) -> Option<Arc<TerrainSource>> {
        let mut sources = self.terrain_sources.write();
        sources.retain(|key, source| {
            self.terrains
                .get(*key)
                .is_some_and(|asset| Arc::ptr_eq(&asset.root, &source.root))
        });
        sources.get(&handle).cloned()
    }

    #[must_use]
    pub fn terrain_source_uri(&self, handle: TerrainHandle) -> Option<String> {
        self.terrain_source(handle).map(|source| source.uri.clone())
    }

    pub fn remove_terrain(&self, handle: TerrainHandle) {
        self.terrain_sources.write().remove(&handle);
        self.terrains.remove(handle);
    }
}

pub(crate) fn safe_terrain_error(error: &Error, source: &TerrainSource) -> String {
    asset_diagnostic_for_log(&error.to_string(), source.uri())
}
