//! Budgeted authored road/water/bridge/wall regions independent of the height cut.

use super::{
    TerrainLinearIoStats, TerrainLinearSource,
    linear_content_source::{linear_page_bytes, linear_page_reservation},
    terrain_error,
};
use crate::io::AssetReadCancellation;
use myth_core::Result;
use myth_terrain::linear_content::{LinearRegionKey, LinearRegionPage};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug)]
pub struct TerrainLinearFocus {
    pub base_cells: [i64; 2],
    /// Local X/Z offset from `base_cells`, in metres.
    pub offset_m: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainLinearConfig {
    pub load_distance_m: f64,
    /// Must be >= load distance.
    pub unload_distance_m: f64,
    pub max_pages: usize,
    pub max_vertices: usize,
    pub max_metadata_bytes: usize,
    /// Resident + externally pinned pages + one worker's parse reservation.
    pub max_cpu_bytes: usize,
    pub max_in_flight_bytes: usize,
    pub max_published_snapshots: usize,
    /// Initial attempt plus this many retries; failures never retry forever.
    pub max_retries: u8,
}

impl Default for TerrainLinearConfig {
    fn default() -> Self {
        Self {
            load_distance_m: 128.0,
            unload_distance_m: 160.0,
            max_pages: 64,
            max_vertices: 1_048_576,
            max_metadata_bytes: 32 * 1024 * 1024,
            max_cpu_bytes: 256 * 1024 * 1024,
            max_in_flight_bytes: 128 * 1024 * 1024,
            max_published_snapshots: 8,
            max_retries: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TerrainLinearState {
    Pending,
    Ready,
    Failed,
    Removed,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainLinearStats {
    pub is_settled: bool,
    pub generation: u64,
    pub resident_pages: usize,
    pub resident_vertices: usize,
    pub resident_bytes: usize,
    pub metadata_bytes: usize,
    pub in_flight_bytes: usize,
    pub pinned_bytes: usize,
    pub cpu_high_water_bytes: usize,
    pub pending_pages: usize,
    pub loaded_pages: u64,
    pub unloaded_pages: u64,
    pub cancelled_requests: u64,
    pub stale_results: u64,
    pub retries: u64,
    pub last_error: Option<String>,
    pub io: TerrainLinearIoStats,
}

/// Immutable records stay usable as historical data. Check `is_current()`
/// before activating new draws or applying an interaction to the live scene.
pub struct TerrainLinearSnapshot {
    pub source: Arc<TerrainLinearSource>,
    pub instance_id: String,
    pub generation: u64,
    pub pages: BTreeMap<LinearRegionKey, Arc<LinearRegionPage>>,
    valid: Arc<AtomicBool>,
}
impl TerrainLinearSnapshot {
    #[must_use]
    pub fn is_current(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.pages.values().map(|page| page.meshes.len()).sum()
    }
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.pages
            .values()
            .flat_map(|page| &page.meshes)
            .map(|mesh| mesh.vertices.len())
            .sum()
    }
    #[must_use]
    pub fn decoded_bytes(&self) -> usize {
        self.pages
            .values()
            .map(|page| linear_page_bytes(page))
            .sum()
    }
}

struct Pending {
    source: Arc<TerrainLinearSource>,
    key: LinearRegionKey,
    generation: u64,
    reservation: usize,
    cancellation: AssetReadCancellation,
    receive: flume::Receiver<Result<Arc<LinearRegionPage>>>,
}

/// A region geometry streamer without coupling to terrain height LOD.
/// A single worker drains before replacement, so rapid teleports cannot
/// multiply HTTP requests or retain an unbounded stack of cancelled jobs.
pub struct TerrainLinearStreamer {
    source: Arc<TerrainLinearSource>,
    instance_id: String,
    config: TerrainLinearConfig,
    generation: u64,
    valid: Arc<AtomicBool>,
    desired: BTreeSet<LinearRegionKey>,
    resident: BTreeMap<LinearRegionKey, Arc<LinearRegionPage>>,
    pending: Option<Pending>,
    failures: BTreeMap<LinearRegionKey, u8>,
    published: Option<Arc<TerrainLinearSnapshot>>,
    leases: Vec<Weak<TerrainLinearSnapshot>>,
    removed: bool,
    stats: TerrainLinearStats,
}

impl TerrainLinearStreamer {
    pub fn new(
        source: Arc<TerrainLinearSource>,
        instance_id: String,
        config: TerrainLinearConfig,
    ) -> Result<Self> {
        validate_config(&source, &instance_id, config)?;
        Ok(Self {
            source,
            instance_id,
            config,
            generation: 0,
            valid: Arc::new(AtomicBool::new(true)),
            desired: BTreeSet::new(),
            resident: BTreeMap::new(),
            pending: None,
            failures: BTreeMap::new(),
            published: None,
            leases: Vec::new(),
            removed: false,
            stats: TerrainLinearStats::default(),
        })
    }

    #[must_use]
    pub fn source(&self) -> &Arc<TerrainLinearSource> {
        &self.source
    }
    #[must_use]
    pub fn snapshot(&self) -> Option<Arc<TerrainLinearSnapshot>> {
        self.published.clone()
    }
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }
    /// Drains cancelled jobs without issuing any new I/O, for retiring owners.
    pub fn poll_retired(&mut self) {
        self.drain();
    }

    /// Source allocation, identity, or revision changes invalidate all prior
    /// snapshots immediately, even when URI and manifest text are reused.
    pub fn rebind(&mut self, source: Arc<TerrainLinearSource>, instance_id: String) -> Result<()> {
        validate_config(&source, &instance_id, self.config)?;
        let stats = self.stats();
        let retained = stats
            .metadata_bytes
            .saturating_add(stats.resident_bytes)
            .saturating_add(stats.in_flight_bytes)
            .saturating_add(stats.pinned_bytes);
        if !Arc::ptr_eq(&source, &self.source)
            && retained.saturating_add(source.metadata_bytes) > self.config.max_cpu_bytes
        {
            return self.fail("source replacement exceeds CPU budget while prior work is retained");
        }
        self.clear();
        self.source = source;
        self.instance_id = instance_id;
        self.removed = false;
        Ok(())
    }

    pub fn clear(&mut self) {
        self.invalidate();
        self.cancel_pending();
        self.stats.unloaded_pages += self.resident.len() as u64;
        self.resident.clear();
        self.desired.clear();
        self.failures.clear();
        self.stats.last_error = None;
    }

    pub fn remove(&mut self) {
        self.clear();
        self.removed = true;
    }

    #[must_use]
    pub fn stats(&self) -> TerrainLinearStats {
        let mut stats = self.stats.clone();
        stats.is_settled = self.pending.is_none()
            && self
                .desired
                .iter()
                .all(|key| self.resident.contains_key(key));
        stats.generation = self.generation;
        stats.resident_pages = self.resident.len();
        stats.resident_vertices = self
            .resident
            .values()
            .flat_map(|page| &page.meshes)
            .map(|mesh| mesh.vertices.len())
            .sum();
        stats.resident_bytes = self
            .resident
            .values()
            .map(|page| linear_page_bytes(page))
            .sum();
        stats.metadata_bytes = self.source.metadata_bytes.saturating_add(
            self.pending
                .as_ref()
                .filter(|pending| !Arc::ptr_eq(&pending.source, &self.source))
                .map_or(0, |pending| pending.source.metadata_bytes),
        );
        stats.in_flight_bytes = self.pending.as_ref().map_or(0, |p| p.reservation);
        stats.pinned_bytes = self.pinned_bytes();
        stats.pending_pages = self
            .desired
            .iter()
            .filter(|key| !self.resident.contains_key(key))
            .count();
        stats.io = self.source.stats();
        stats
    }

    pub fn update(&mut self, foci: &[TerrainLinearFocus]) -> Result<TerrainLinearState> {
        self.drain();
        if self.removed {
            return Ok(TerrainLinearState::Removed);
        }
        if foci.len() > 64
            || foci
                .iter()
                .any(|focus| focus.offset_m.iter().any(|v| !v.is_finite()))
        {
            return self.fail("invalid content focus");
        }
        self.leases.retain(|lease| lease.strong_count() != 0);
        let (load, unload) = distances(&self.source, self.config);
        let mut selected = Vec::new();
        for reference in &self.source.manifest.pages {
            let radius = if self.resident.contains_key(&reference.region) {
                unload
            } else {
                load
            };
            let distance = foci
                .iter()
                .map(|focus| cell_distance(&self.source, reference.region, *focus))
                .fold(f64::INFINITY, f64::min);
            if distance <= radius {
                selected.push((distance, reference));
            }
        }
        selected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.region.cmp(&b.1.region)));
        let instances: usize = selected.iter().map(|(_, r)| r.vertex_count as usize).sum();
        let working_bytes = selected
            .iter()
            .map(|(_, r)| linear_page_reservation(r))
            .sum::<usize>();
        if selected.len() > self.config.max_pages
            || instances > self.config.max_vertices
            || working_bytes
                > self
                    .config
                    .max_cpu_bytes
                    .saturating_sub(self.source.metadata_bytes)
        {
            return self.fail("content demand exceeds cell/instance/CPU budget");
        }
        let desired = selected
            .iter()
            .map(|(_, r)| r.region)
            .collect::<BTreeSet<_>>();
        let order = selected.iter().map(|(_, r)| r.region).collect::<Vec<_>>();
        if desired != self.desired {
            self.invalidate();
            self.cancel_pending();
            let old_len = self.resident.len();
            self.resident.retain(|key, _| desired.contains(key));
            self.stats.unloaded_pages += (old_len - self.resident.len()) as u64;
            self.failures.retain(|key, _| desired.contains(key));
            self.desired = desired;
            self.stats.last_error = None;
        }
        if self
            .desired
            .iter()
            .all(|key| self.resident.contains_key(key))
        {
            self.publish()?;
            self.record_high_water();
            return Ok(TerrainLinearState::Ready);
        }
        let Some(key) = order
            .into_iter()
            .find(|key| !self.resident.contains_key(key))
        else {
            unreachable!()
        };
        if self
            .failures
            .get(&key)
            .is_some_and(|attempts| *attempts > self.config.max_retries)
        {
            return Ok(TerrainLinearState::Failed);
        }
        if self.pending.is_none() {
            let reference = self
                .source
                .manifest
                .pages
                .iter()
                .find(|reference| reference.region == key)
                .unwrap()
                .clone();
            let reservation = linear_page_reservation(&reference);
            let used = self
                .source
                .metadata_bytes
                .saturating_add(
                    self.resident
                        .values()
                        .map(|page| linear_page_bytes(page))
                        .sum::<usize>(),
                )
                .saturating_add(self.pinned_bytes());
            if reservation > self.config.max_in_flight_bytes
                || used.saturating_add(reservation) > self.config.max_cpu_bytes
            {
                return self.fail("content cell allocation exceeds in-flight/CPU budget (including retained snapshots)");
            }
            let cancellation = AssetReadCancellation::new();
            let worker_cancel = cancellation.clone();
            let source = self.source.clone();
            let (send, receive) = flume::bounded(1);
            crate::server::spawn_asset_task(async move {
                let result = source.read_region(&reference, worker_cancel).await;
                let _ = send.send(result);
            });
            self.pending = Some(Pending {
                source: self.source.clone(),
                key,
                generation: self.generation,
                reservation,
                cancellation,
                receive,
            });
        }
        self.record_high_water();
        Ok(TerrainLinearState::Pending)
    }

    fn drain(&mut self) {
        let completed =
            self.pending
                .as_ref()
                .and_then(|pending| match pending.receive.try_recv() {
                    Ok(result) => Some(result),
                    Err(flume::TryRecvError::Empty) => None,
                    Err(flume::TryRecvError::Disconnected) => {
                        Some(Err(terrain_error("content loader disconnected")))
                    }
                });
        if let Some(result) = completed {
            let pending = self.pending.take().unwrap();
            if pending.generation != self.generation
                || pending.cancellation.is_cancelled()
                || self.removed
            {
                self.stats.stale_results += 1;
            } else {
                match result {
                    Ok(page) => {
                        self.resident.insert(pending.key, page);
                        self.stats.loaded_pages += 1;
                        self.stats.last_error = None;
                    }
                    Err(error) => {
                        let attempts = self.failures.entry(pending.key).or_default();
                        *attempts = attempts.saturating_add(1);
                        self.stats.last_error = Some(self.source.diagnostic(&error));
                        if *attempts <= self.config.max_retries {
                            self.stats.retries += 1;
                        }
                    }
                }
            }
        }
    }

    fn publish(&mut self) -> Result<()> {
        if self.published.is_some() {
            return Ok(());
        }
        if self.leases.len() >= self.config.max_published_snapshots {
            return self.fail("content snapshot pin count exceeds budget");
        }
        let snapshot = Arc::new(TerrainLinearSnapshot {
            source: self.source.clone(),
            instance_id: self.instance_id.clone(),
            generation: self.generation,
            pages: self.resident.clone(),
            valid: self.valid.clone(),
        });
        self.leases.push(Arc::downgrade(&snapshot));
        self.published = Some(snapshot);
        Ok(())
    }

    fn pinned_bytes(&self) -> usize {
        self.leases
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|snapshot| {
                self.published
                    .as_ref()
                    .is_none_or(|current| !Arc::ptr_eq(current, snapshot))
            })
            .map(|snapshot| {
                snapshot.decoded_bytes().saturating_add(
                    if Arc::ptr_eq(&snapshot.source, &self.source) {
                        0
                    } else {
                        snapshot.source.metadata_bytes
                    },
                )
            })
            .sum()
    }
    fn invalidate(&mut self) {
        self.valid.store(false, Ordering::Release);
        self.valid = Arc::new(AtomicBool::new(true));
        self.generation = self.generation.wrapping_add(1);
        self.published = None;
    }
    fn cancel_pending(&mut self) {
        if let Some(pending) = &self.pending
            && !pending.cancellation.is_cancelled()
        {
            pending.cancellation.cancel();
            self.stats.cancelled_requests += 1;
        }
    }
    fn record_high_water(&mut self) {
        let stats = self.stats();
        let used = stats
            .metadata_bytes
            .saturating_add(stats.resident_bytes)
            .saturating_add(stats.in_flight_bytes)
            .saturating_add(stats.pinned_bytes);
        self.stats.cpu_high_water_bytes = self.stats.cpu_high_water_bytes.max(used);
    }
    fn fail<T>(&mut self, message: &str) -> Result<T> {
        self.stats.last_error = Some(message.into());
        Err(terrain_error(message))
    }
}

impl Drop for TerrainLinearStreamer {
    fn drop(&mut self) {
        self.valid.store(false, Ordering::Release);
        self.cancel_pending();
    }
}

fn distances(_source: &TerrainLinearSource, config: TerrainLinearConfig) -> (f64, f64) {
    (config.load_distance_m, config.unload_distance_m)
}
fn validate_config(
    source: &TerrainLinearSource,
    instance_id: &str,
    config: TerrainLinearConfig,
) -> Result<()> {
    let (load, unload) = distances(source, config);
    if instance_id.is_empty()
        || instance_id.len() > 256
        || !load.is_finite()
        || !unload.is_finite()
        || load < 0.0
        || unload < load
        || config.max_pages == 0
        || config.max_vertices == 0
        || config.max_published_snapshots == 0
        || source.metadata_bytes > config.max_metadata_bytes
        || source.metadata_bytes > config.max_cpu_bytes
    {
        return Err(terrain_error(
            "invalid content streaming profile or metadata budget",
        ));
    }
    Ok(())
}
fn cell_distance(
    source: &TerrainLinearSource,
    key: LinearRegionKey,
    focus: TerrainLinearFocus,
) -> f64 {
    let span = i128::from(source.manifest.region_span);
    let metric = source.manifest.cell_size_m;
    let distance = |cell: i64, axis: usize| {
        // Subtract integer addresses before converting to floating point.
        let start = ((i128::from(cell) * span) - i128::from(focus.base_cells[axis])) as f64
            * metric[axis]
            - focus.offset_m[axis];
        let end = start + span as f64 * metric[axis];
        if start > 0.0 {
            start
        } else if end < 0.0 {
            -end
        } else {
            0.0
        }
    };
    distance(key.x, 0).hypot(distance(key.z, 1))
}
