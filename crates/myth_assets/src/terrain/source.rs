use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use myth_core::{AssetError, Error, Result};
use myth_resources::{TerrainAsset, TerrainHandle};
use myth_terrain::{
    COVR, ContainerIndex, ContainerLocation, CoveragePage, DIRECTORY_ENTRY_BYTES, DirectoryEntry,
    HEADER_BYTES, HGHT, HeightPage, MAX_ROOT_BYTES, PageCoord, PageKey, PagePayload, Root, WGHT,
    WeightPage,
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

fn index_memory_bytes(index: &ContainerIndex) -> u64 {
    (std::mem::size_of::<ContainerIndex>()
        + index.entries.capacity() * std::mem::size_of::<DirectoryEntry>()) as u64
}

pub(crate) fn index_memory_reservation(prefix_bytes: u64) -> u64 {
    std::mem::size_of::<ContainerIndex>() as u64
        + prefix_bytes.saturating_sub(HEADER_BYTES as u64) / DIRECTORY_ENTRY_BYTES as u64
            * std::mem::size_of::<DirectoryEntry>() as u64
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainIoStats {
    /// Attempts include failed/cancelled reads; `requests` counts completed
    /// responses whose bytes were available to this layer.
    pub read_attempts: u64,
    pub read_errors: u64,
    pub requests: u64,
    pub bytes_read: u64,
    pub indices_decoded: u64,
    pub payloads_decoded: u64,
    /// Exact stored payload ranges returned by the reader, including ranges
    /// subsequently rejected by cancellation or validation. Metadata is separate.
    pub payload_bytes_read: u64,
    pub metadata_bytes_read: u64,
    /// Uncompressed format bytes of successfully authenticated payloads.
    pub decoded_payload_bytes: u64,
    /// Worker wall time awaiting range reads, including errors; excludes the
    /// initial whole-root read and is not physical disk time.
    pub read_wait_ns: u64,
    pub payload_decode_ns: u64,
    /// Successful index parse/authentication time. Invalid indices are not cached.
    pub index_decode_ns: u64,
    pub failed_payload_decodes: u64,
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
        if purpose == "root" || purpose == "index" {
            self.metadata_bytes_read += length;
        } else {
            self.payload_bytes_read += length;
        }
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

/// Material residency is independent of geometry and collision LOD.
#[derive(Debug)]
pub struct TerrainMaterialPage {
    pub coord: PageCoord,
    pub weights: Arc<WeightPage>,
}
impl TerrainMaterialPage {
    pub fn decoded_bytes(&self) -> usize {
        self.weights.palette.len() * 4 + self.weights.weights.len()
    }
}

/// Immutable root and range reader. Only visited container indices are cached.
pub struct TerrainSource {
    pub root: Arc<Root>,
    uri: String,
    reader: AssetReaderVariant,
    indices: Mutex<BTreeMap<ContainerLocation, Arc<ContainerIndex>>>,
    stats: Mutex<TerrainIoStats>,
    index_cache_budget: AtomicU64,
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
        let mut stats = TerrainIoStats {
            read_attempts: 1,
            ..Default::default()
        };
        stats.record(&uri, 0, bytes.len() as u64, "root");
        Ok(Self {
            root: Arc::new(root),
            uri,
            reader,
            indices: Mutex::new(BTreeMap::new()),
            stats: Mutex::new(stats),
            index_cache_budget: AtomicU64::new(64 * 1024 * 1024),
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
            .values()
            .map(|index| index_memory_bytes(index))
            .sum()
    }

    /// Discards metadata cache without changing the immutable root or counters.
    pub fn clear_index_cache(&self) {
        self.indices.lock().clear();
    }

    /// Bounds shared cached metadata. Existing immutable index users retain
    /// their allocations until their read completes; payload pins are separate.
    pub fn set_index_cache_budget(&self, bytes: u64) {
        self.index_cache_budget.store(bytes, Ordering::Release);
        let mut indices = self.indices.lock();
        self.trim_indices(&mut indices, bytes);
    }

    fn trim_indices(
        &self,
        indices: &mut BTreeMap<ContainerLocation, Arc<ContainerIndex>>,
        budget: u64,
    ) {
        let mut bytes: u64 = indices
            .values()
            .map(|index| index_memory_bytes(index))
            .sum();
        while bytes > budget {
            let Some((&location, index)) = indices.first_key_value() else {
                break;
            };
            bytes = bytes.saturating_sub(index_memory_bytes(index));
            indices.remove(&location);
        }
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
        let read_started = Instant::now();
        self.stats.lock().read_attempts += 1;
        let read = self
            .reader
            .read_bytes_range_cancellable(
                &reference.uri,
                range,
                AssetFullResponsePolicy::Reject,
                cancellation,
            )
            .await;
        {
            let mut stats = self.stats.lock();
            stats.read_wait_ns += elapsed_ns(read_started);
            stats.read_errors += u64::from(read.is_err());
        }
        let read = read?;
        {
            let mut stats = self.stats.lock();
            stats.record(&reference.uri, 0, read.bytes().len() as u64, "index");
        }
        if read.complete_length() != reference.byte_length {
            return Err(terrain_error("container length differs from root"));
        }
        let decode_started = Instant::now();
        let index = Arc::new(
            ContainerIndex::parse(read.bytes(), &self.root, reference, location)
                .map_err(terrain_error)?,
        );
        {
            let mut stats = self.stats.lock();
            stats.indices_decoded += 1;
            stats.index_decode_ns += elapsed_ns(decode_started);
        }
        let mut indices = self.indices.lock();
        indices.insert(location, index.clone());
        self.trim_indices(
            &mut indices,
            self.index_cache_budget.load(Ordering::Acquire),
        );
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
            let payload = read_terrain_payload_profiled(
                &self.reader,
                &reference.uri,
                reference.byte_length,
                &self.root,
                entry,
                cancellation.clone(),
                Some((&self.stats, "payload")),
            )
            .await?;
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

    /// Reads only the independently selected weight payload.
    pub async fn read_material_page(
        &self,
        coord: PageCoord,
        cancellation: AssetReadCancellation,
    ) -> Result<Arc<TerrainMaterialPage>> {
        let location = coord.location(&self.root.grid);
        let index = self.index(location, cancellation.clone()).await?;
        let reference = self
            .root
            .container(location)
            .ok_or_else(|| terrain_error("missing material container"))?;
        let entry = index
            .entries
            .iter()
            .find(|entry| entry.key == (PageKey { kind: WGHT, coord }))
            .ok_or_else(|| terrain_error("missing material weight payload"))?;
        let PagePayload::Weight(weights) = read_terrain_payload_profiled(
            &self.reader,
            &reference.uri,
            reference.byte_length,
            &self.root,
            entry,
            cancellation,
            Some((&self.stats, "material-WGHT")),
        )
        .await?
        else {
            return Err(terrain_error("invalid material WGHT type"));
        };
        Ok(Arc::new(TerrainMaterialPage {
            coord,
            weights: Arc::new(weights),
        }))
    }

    /// Loads the authoritative LOD0 surface used by collision. Material
    /// weights are deliberately not requested, decoded, or retained.
    pub async fn read_surface_page(
        &self,
        coord: PageCoord,
        cancellation: AssetReadCancellation,
    ) -> Result<Arc<myth_terrain::TerrainSurfacePage>> {
        if coord.lod != 0 {
            return Err(terrain_error("collision pages must be LOD0"));
        }
        let location = coord.location(&self.root.grid);
        let index = self.index(location, cancellation.clone()).await?;
        let reference = self
            .root
            .container(location)
            .ok_or_else(|| terrain_error("missing collision container"))?;
        let mut payloads = Vec::with_capacity(2);
        for (kind, purpose) in [(HGHT, "collision-HGHT"), (COVR, "collision-COVR")] {
            if cancellation.is_cancelled() {
                return Err(terrain_error("collision page read cancelled"));
            }
            let entry = index
                .entries
                .iter()
                .find(|entry| entry.key == (PageKey { kind, coord }))
                .ok_or_else(|| terrain_error("missing collision surface payload"))?;
            let payload = read_terrain_payload_profiled(
                &self.reader,
                &reference.uri,
                reference.byte_length,
                &self.root,
                entry,
                cancellation.clone(),
                Some((&self.stats, purpose)),
            )
            .await?;
            payloads.push(payload);
        }
        let PagePayload::Coverage(coverage) = payloads.pop().unwrap() else {
            return Err(terrain_error("invalid collision COVR type"));
        };
        let PagePayload::Height(height) = payloads.pop().unwrap() else {
            return Err(terrain_error("invalid collision HGHT type"));
        };
        Ok(Arc::new(myth_terrain::TerrainSurfacePage {
            coord,
            height: Arc::new(height),
            coverage: Arc::new(coverage),
        }))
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
    read_terrain_payload_profiled(
        reader,
        uri,
        container_length,
        root,
        entry,
        cancellation,
        None,
    )
    .await
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

async fn read_terrain_payload_profiled<R: AssetReader>(
    reader: &R,
    uri: &str,
    container_length: u64,
    root: &Root,
    entry: &myth_terrain::DirectoryEntry,
    cancellation: AssetReadCancellation,
    telemetry: Option<(&Mutex<TerrainIoStats>, &str)>,
) -> Result<PagePayload> {
    let read_started = Instant::now();
    let range = AssetByteRange::new(entry.payload_offset, entry.stored_bytes)?;
    if let Some((stats, _)) = telemetry {
        stats.lock().read_attempts += 1;
    }
    let response = reader
        .read_bytes_range_cancellable(
            uri,
            range,
            AssetFullResponsePolicy::Reject,
            cancellation.clone(),
        )
        .await;
    if let Some((stats, _)) = telemetry {
        let mut stats = stats.lock();
        stats.read_wait_ns += elapsed_ns(read_started);
        stats.read_errors += u64::from(response.is_err());
    }
    let response = response?;
    if let Some((stats, purpose)) = telemetry {
        let mut stats = stats.lock();
        stats.record(
            uri,
            entry.payload_offset,
            response.bytes().len() as u64,
            purpose,
        );
    }
    if response.used_full_response() || response.complete_length() != container_length {
        return Err(terrain_error(
            "range response length or mode does not match container",
        ));
    }
    if cancellation.is_cancelled() {
        return Err(terrain_error("page read cancelled"));
    }
    let decode_started = Instant::now();
    let result = myth_terrain::decode_page(root, entry, response.bytes()).map_err(terrain_error);
    if let Some((stats, _)) = telemetry {
        let mut stats = stats.lock();
        stats.payload_decode_ns += elapsed_ns(decode_started);
        if result.is_ok() {
            stats.payloads_decoded += 1;
            stats.decoded_payload_bytes += entry.decoded_bytes;
        } else {
            stats.failed_payload_decodes += 1;
        }
    }
    result
}

#[derive(Default)]
pub(crate) struct TerrainSources {
    by_handle: std::collections::HashMap<TerrainHandle, Arc<TerrainSource>>,
    validated_version: u64,
}

impl AssetServer {
    /// Opens a new immutable metadata snapshot. Repeated URIs may represent new
    /// revisions and are intentionally not deduplicated by URI alone.
    pub async fn load_terrain_async(&self, source: impl AssetSource) -> Result<TerrainHandle> {
        let source = Arc::new(TerrainSource::open(source).await?);
        let handle = self.terrains.add(TerrainAsset {
            root: source.root.clone(),
        });
        self.terrain_sources
            .write()
            .by_handle
            .insert(handle, source);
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
        sources.by_handle.insert(handle, candidate);
        Ok(())
    }

    #[must_use]
    pub fn terrain_source(&self, handle: TerrainHandle) -> Option<Arc<TerrainSource>> {
        self.terrain_source_with_identity(handle)
            .map(|(_, source)| source)
    }

    /// Resolve the source and allocation in the same lock order as reload.
    pub(crate) fn terrain_source_with_identity(
        &self,
        handle: TerrainHandle,
    ) -> Option<(u64, Arc<TerrainSource>)> {
        let mut sources = self.terrain_sources.read();
        if sources.validated_version != self.terrains.global_version() {
            drop(sources);
            let mut write = self.terrain_sources.write();
            // Public TerrainAsset storage can change independently of the source table.
            // Reap orphaned entries once per mutation, under a coherent storage read.
            let terrains = self.terrains.read_lock();
            let version = self.terrains.global_version();
            if write.validated_version != version {
                write.by_handle.retain(|key, source| {
                    terrains
                        .get_loaded(*key)
                        .is_some_and(|entry| Arc::ptr_eq(&entry.asset.root, &source.root))
                });
                write.validated_version = version;
            }
            drop(terrains);
            sources = parking_lot::RwLockWriteGuard::downgrade(write);
        }
        let source = sources.by_handle.get(&handle)?;
        let (asset, _, identity) = self.terrains.get_entry_with_identity(handle)?;
        Arc::ptr_eq(&asset.root, &source.root).then(|| (identity, Arc::clone(source)))
    }

    #[must_use]
    pub fn terrain_source_uri(&self, handle: TerrainHandle) -> Option<String> {
        self.terrain_source(handle).map(|source| source.uri.clone())
    }

    pub fn remove_terrain(&self, handle: TerrainHandle) {
        self.terrain_sources.write().by_handle.remove(&handle);
        self.terrains.remove(handle);
    }
}

pub(crate) fn safe_terrain_error(error: &Error, source: &TerrainSource) -> String {
    asset_diagnostic_for_log(&error.to_string(), source.uri())
}
