//! Immutable, independently addressed authored linear geometry regions.

use std::sync::Arc;

use myth_core::Result;
use myth_terrain::{
    ContentRef, Root,
    linear_content::{
        LinearManifest, LinearPageRef, LinearRegionKey, LinearRegionPage, MAX_LINEAR_JSON_BYTES,
    },
    sha256_hex,
};
use parking_lot::Mutex;
use serde::Serialize;

use crate::io::{
    AssetByteRange, AssetFullResponsePolicy, AssetReadCancellation, AssetReaderVariant,
    AssetSource, asset_source_for_log,
};

use super::{TerrainSource, same_cell_size, terrain_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainLinearSourceLimits {
    pub max_manifest_bytes: usize,
    pub max_metadata_bytes: usize,
}
impl Default for TerrainLinearSourceLimits {
    fn default() -> Self {
        Self {
            max_manifest_bytes: 4 * 1024 * 1024,
            max_metadata_bytes: 32 * 1024 * 1024,
        }
    }
}

/// Nonblocking metadata admission owned by the assets layer. A cancelled
/// request remains pending until `poll` drains it; callers count it against
/// their stream/request budget until then.
pub struct TerrainLinearSourceRequest {
    receive: Option<flume::Receiver<Result<Arc<TerrainLinearSource>>>>,
    cancellation: AssetReadCancellation,
    reservation_bytes: usize,
}
impl TerrainLinearSourceRequest {
    pub fn start(
        source: Arc<TerrainSource>,
        reference: ContentRef,
        limits: TerrainLinearSourceLimits,
    ) -> Result<Self> {
        if limits.max_manifest_bytes == 0
            || limits.max_manifest_bytes > MAX_LINEAR_JSON_BYTES
            || limits.max_metadata_bytes < std::mem::size_of::<LinearManifest>()
        {
            return Err(terrain_error("invalid content manifest admission limits"));
        }
        let cancellation = AssetReadCancellation::new();
        let worker_cancel = cancellation.clone();
        let (send, receive) = flume::bounded(1);
        crate::server::spawn_asset_task(async move {
            let result = TerrainLinearSource::open_bound_with_limits(
                source.uri(),
                &source.root,
                &reference,
                limits,
                worker_cancel,
            )
            .await
            .map(Arc::new);
            let _ = send.send(result);
        });
        Ok(Self {
            receive: Some(receive),
            cancellation,
            reservation_bytes: limits
                .max_metadata_bytes
                .saturating_add(limits.max_manifest_bytes),
        })
    }
    pub fn poll(&mut self) -> Option<Result<Arc<TerrainLinearSource>>> {
        let result = match self.receive.as_ref()?.try_recv() {
            Ok(result) => result,
            Err(flume::TryRecvError::Empty) => return None,
            Err(flume::TryRecvError::Disconnected) => {
                Err(terrain_error("content manifest loader disconnected"))
            }
        };
        self.receive = None;
        Some(if self.cancellation.is_cancelled() {
            Err(terrain_error("content manifest request cancelled"))
        } else {
            result
        })
    }
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.receive.is_some()
    }
    #[must_use]
    pub fn reservation_bytes(&self) -> usize {
        if self.is_pending() {
            self.reservation_bytes
        } else {
            0
        }
    }
}
impl Drop for TerrainLinearSourceRequest {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainLinearIoStats {
    /// Includes failed and cancelled requests; byte count is successful payload only.
    pub requests: u64,
    pub bytes_read: u64,
    pub cells_decoded: u64,
    pub recent_cells: Vec<LinearRegionKey>,
}

/// One immutable manifest allocation. Reopening the same URI intentionally
/// creates a distinct allocation; streamers must explicitly rebind to it.
pub struct TerrainLinearSource {
    pub manifest: Arc<LinearManifest>,
    pub revision: String,
    pub metadata_bytes: usize,
    uri: String,
    reader: AssetReaderVariant,
    io: Mutex<TerrainLinearIoStats>,
}

impl TerrainLinearSource {
    pub async fn open(source: impl AssetSource) -> Result<Self> {
        let uri = source.uri().into_owned();
        let filename = source
            .filename()
            .ok_or_else(|| terrain_error("content source has no filename"))?
            .into_owned();
        let reader = AssetReaderVariant::new(&source)?;
        Self::read_manifest(
            reader,
            &filename,
            uri,
            None,
            TerrainLinearSourceLimits::default(),
            AssetReadCancellation::new(),
        )
        .await
    }

    /// Validates a terrain root's declared manifest digest and coordinate
    /// identity before returning a source. Nested content paths retain the
    /// reader's authenticated HTTP scope and normal secure URL checks.
    pub async fn open_bound(
        terrain_uri: &str,
        root: &Root,
        reference: &ContentRef,
        cancellation: AssetReadCancellation,
    ) -> Result<Self> {
        Self::open_bound_with_limits(
            terrain_uri,
            root,
            reference,
            TerrainLinearSourceLimits::default(),
            cancellation,
        )
        .await
    }

    pub async fn open_bound_with_limits(
        terrain_uri: &str,
        root: &Root,
        reference: &ContentRef,
        limits: TerrainLinearSourceLimits,
        cancellation: AssetReadCancellation,
    ) -> Result<Self> {
        if reference.kind != "myth.linear-content" || reference.version != 1 {
            return Err(terrain_error("unsupported content reference profile"));
        }
        let reader = AssetReaderVariant::new(&terrain_uri)?;
        let result = Self::read_manifest(
            reader,
            &reference.uri,
            reference.uri.clone(),
            Some(&reference.sha256),
            limits,
            cancellation,
        )
        .await?;
        if result.manifest.dataset_id != root.dataset_id
            || result.manifest.terrain_grid_id != root.grid_id
            || !same_cell_size(result.manifest.cell_size_m, root.grid.cell_size_m)
            || result.manifest.namespace != reference.id
            || result.manifest.bounds().map_err(terrain_error)? != reference.bounds_base_cells
        {
            return Err(terrain_error(
                "content coordinate identity differs from terrain root",
            ));
        }
        let span = i128::from(result.manifest.region_span);
        let bounds = &reference.bounds_base_cells;
        for page in &result.manifest.pages {
            let x = i128::from(page.region.x) * span;
            let z = i128::from(page.region.z) * span;
            if x < i128::from(bounds.min_x)
                || z < i128::from(bounds.min_z)
                || x + span > i128::from(bounds.max_x_exclusive)
                || z + span > i128::from(bounds.max_z_exclusive)
            {
                return Err(terrain_error("content cell lies outside declared bounds"));
            }
        }
        Ok(result)
    }

    async fn read_manifest(
        reader: AssetReaderVariant,
        filename: &str,
        uri: String,
        expected_digest: Option<&str>,
        limits: TerrainLinearSourceLimits,
        cancellation: AssetReadCancellation,
    ) -> Result<Self> {
        let limit = limits.max_manifest_bytes.min(MAX_LINEAR_JSON_BYTES).min(
            limits
                .max_metadata_bytes
                .saturating_sub(std::mem::size_of::<LinearManifest>())
                / 4,
        );
        let bytes = reader
            .read_bytes_limited_cancellable(filename, limit as u64, cancellation)
            .await?;
        let revision = sha256_hex(&bytes);
        if expected_digest.is_some_and(|digest| digest != revision) {
            return Err(terrain_error(
                "content manifest digest differs from terrain root",
            ));
        }
        let manifest = LinearManifest::from_json(&bytes).map_err(terrain_error)?;
        // Includes strings, vector allocations and parser slack, before any
        // cell residency is admitted. Runtime budget accounting is conservative.
        let metadata_bytes = bytes
            .len()
            .saturating_mul(4)
            .saturating_add(std::mem::size_of::<LinearManifest>());
        let io = TerrainLinearIoStats {
            requests: 1,
            bytes_read: bytes.len() as u64,
            ..Default::default()
        };
        Ok(Self {
            manifest: Arc::new(manifest),
            revision,
            metadata_bytes,
            uri,
            reader: reader.scoped_to_resource(filename)?,
            io: Mutex::new(io),
        })
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }
    pub fn stats(&self) -> TerrainLinearIoStats {
        self.io.lock().clone()
    }

    pub async fn read_region(
        &self,
        reference: &LinearPageRef,
        cancellation: AssetReadCancellation,
    ) -> Result<Arc<LinearRegionPage>> {
        if !self.manifest.pages.iter().any(|entry| entry == reference) {
            return Err(terrain_error(
                "cell reference does not belong to immutable manifest",
            ));
        }
        self.io.lock().requests += 1;
        let response = self
            .reader
            .read_bytes_range_cancellable(
                &reference.uri,
                AssetByteRange::new(0, reference.bytes)?,
                AssetFullResponsePolicy::Reject,
                cancellation.clone(),
            )
            .await?;
        if cancellation.is_cancelled() {
            return Err(terrain_error("content cell read cancelled"));
        }
        if response.used_full_response() || response.complete_length() != reference.bytes {
            return Err(terrain_error(
                "content cell range differs from declared length",
            ));
        }
        let page = LinearRegionPage::from_json(response.bytes(), &self.manifest, reference)
            .map_err(terrain_error)?;
        let mut io = self.io.lock();
        io.bytes_read += response.bytes().len() as u64;
        io.cells_decoded += 1;
        if io.recent_cells.len() == 128 {
            io.recent_cells.remove(0);
        }
        io.recent_cells.push(reference.region);
        Ok(Arc::new(page))
    }

    pub(crate) fn diagnostic(&self, error: &impl std::fmt::Display) -> String {
        crate::io::asset_diagnostic_for_log(&error.to_string(), &asset_source_for_log(&self.uri))
    }
}

pub(crate) fn linear_page_bytes(page: &LinearRegionPage) -> usize {
    std::mem::size_of::<LinearRegionPage>()
        + page.meshes.capacity() * std::mem::size_of::<myth_terrain::linear_content::LinearMesh>()
        + page
            .meshes
            .iter()
            .map(|mesh| {
                mesh.author_id.capacity()
                    + mesh.binding_slot.capacity()
                    + mesh.vertices.capacity() * 12
                    + mesh.normals.capacity() * 12
                    + mesh.indices.capacity() * 4
            })
            .sum::<usize>()
}

pub(crate) fn linear_page_reservation(reference: &LinearPageRef) -> usize {
    // JSON storage, parse/validation scratch, final decoded records and IDs.
    (reference.bytes as usize)
        .saturating_mul(8)
        .saturating_add(std::mem::size_of::<LinearRegionPage>())
}
