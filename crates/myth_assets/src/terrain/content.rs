//! Budgeted grass/rock/tree cell residency independent of the height cut.

use super::{
    TerrainContentIoStats, TerrainContentSource,
    content_source::{content_page_bytes, content_page_reservation},
    terrain_error,
};
use crate::io::AssetReadCancellation;
use myth_core::Result;
use myth_terrain::content::{ContentCellKey, ContentPage};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug)]
pub struct TerrainContentFocus {
    pub base_cells: [i64; 2],
    /// Local X/Z offset from `base_cells`, in metres.
    pub offset_m: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainContentConfig {
    /// `None` uses the largest declared prototype distance for this kind.
    pub load_distance_m: Option<f64>,
    /// `None` uses 1.25 times load distance. Must be >= load distance.
    pub unload_distance_m: Option<f64>,
    pub max_pages: usize,
    pub max_instances: usize,
    pub max_metadata_bytes: usize,
    /// Resident + externally pinned pages + one worker's parse reservation.
    pub max_cpu_bytes: usize,
    pub max_in_flight_bytes: usize,
    pub max_published_snapshots: usize,
    /// Initial attempt plus this many retries; failures never retry forever.
    pub max_retries: u8,
}

impl Default for TerrainContentConfig {
    fn default() -> Self {
        Self {
            load_distance_m: None,
            unload_distance_m: None,
            max_pages: 128,
            max_instances: 100_000,
            max_metadata_bytes: 32 * 1024 * 1024,
            max_cpu_bytes: 64 * 1024 * 1024,
            max_in_flight_bytes: 8 * 1024 * 1024,
            max_published_snapshots: 8,
            max_retries: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TerrainContentState {
    Pending,
    Ready,
    Failed,
    Removed,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainContentStats {
    pub is_settled: bool,
    pub generation: u64,
    pub resident_pages: usize,
    pub resident_instances: usize,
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
    pub io: TerrainContentIoStats,
}

/// Immutable records stay usable as historical data. Check `is_current()`
/// before activating new draws or applying an interaction to the live scene.
pub struct TerrainContentSnapshot {
    pub source: Arc<TerrainContentSource>,
    pub instance_id: String,
    pub generation: u64,
    pub pages: BTreeMap<ContentCellKey, Arc<ContentPage>>,
    valid: Arc<AtomicBool>,
}
impl TerrainContentSnapshot {
    #[must_use]
    pub fn is_current(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.pages.values().map(|page| page.instances.len()).sum()
    }
    #[must_use]
    pub fn decoded_bytes(&self) -> usize {
        self.pages
            .values()
            .map(|page| content_page_bytes(page))
            .sum()
    }
}

struct Pending {
    source: Arc<TerrainContentSource>,
    key: ContentCellKey,
    generation: u64,
    reservation: usize,
    cancellation: AssetReadCancellation,
    receive: flume::Receiver<Result<Arc<ContentPage>>>,
}

/// One manifest/kind per streamer gives grass smaller cells and shorter
/// distances than trees without coupling either to terrain geometry LOD.
/// A single worker drains before replacement, so rapid teleports cannot
/// multiply HTTP requests or retain an unbounded stack of cancelled jobs.
pub struct TerrainContentStreamer {
    source: Arc<TerrainContentSource>,
    instance_id: String,
    config: TerrainContentConfig,
    generation: u64,
    valid: Arc<AtomicBool>,
    desired: BTreeSet<ContentCellKey>,
    resident: BTreeMap<ContentCellKey, Arc<ContentPage>>,
    pending: Option<Pending>,
    failures: BTreeMap<ContentCellKey, u8>,
    published: Option<Arc<TerrainContentSnapshot>>,
    leases: Vec<Weak<TerrainContentSnapshot>>,
    removed: bool,
    stats: TerrainContentStats,
}

impl TerrainContentStreamer {
    pub fn new(
        source: Arc<TerrainContentSource>,
        instance_id: String,
        config: TerrainContentConfig,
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
            stats: TerrainContentStats::default(),
        })
    }

    #[must_use]
    pub fn source(&self) -> &Arc<TerrainContentSource> {
        &self.source
    }
    /// Current verified resident pages, including while other desired cells
    /// are pending. `Ready` / `stats().is_settled` indicates full residency.
    #[must_use]
    pub fn snapshot(&self) -> Option<Arc<TerrainContentSnapshot>> {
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
    pub fn rebind(&mut self, source: Arc<TerrainContentSource>, instance_id: String) -> Result<()> {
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
    pub fn stats(&self) -> TerrainContentStats {
        let mut stats = self.stats.clone();
        stats.is_settled = self.pending.is_none()
            && self
                .desired
                .iter()
                .all(|key| self.resident.contains_key(key));
        stats.generation = self.generation;
        stats.resident_pages = self.resident.len();
        stats.resident_instances = self
            .resident
            .values()
            .map(|page| page.instances.len())
            .sum();
        stats.resident_bytes = self
            .resident
            .values()
            .map(|page| content_page_bytes(page))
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

    pub fn update(&mut self, foci: &[TerrainContentFocus]) -> Result<TerrainContentState> {
        self.drain();
        if self.removed {
            return Ok(TerrainContentState::Removed);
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
            let radius = if self.resident.contains_key(&reference.cell) {
                unload
            } else {
                load
            };
            let distance = foci
                .iter()
                .map(|focus| cell_distance(&self.source, reference.cell, *focus))
                .fold(f64::INFINITY, f64::min);
            if distance <= radius {
                selected.push((distance, reference));
            }
        }
        selected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cell.cmp(&b.1.cell)));
        let instances: usize = selected
            .iter()
            .map(|(_, r)| r.instance_count as usize)
            .sum();
        let working_bytes = selected
            .iter()
            .map(|(_, r)| content_page_reservation(r))
            .sum::<usize>();
        if selected.len() > self.config.max_pages
            || instances > self.config.max_instances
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
            .map(|(_, r)| r.cell)
            .collect::<BTreeSet<_>>();
        let order = selected.iter().map(|(_, r)| r.cell).collect::<Vec<_>>();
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
        // A changed demand revokes stale interactions, but retained verified
        // pages remain drawable while neighboring cells are being loaded.
        if !self.resident.is_empty() {
            self.publish()?;
        }
        if self
            .desired
            .iter()
            .all(|key| self.resident.contains_key(key))
        {
            self.publish()?;
            self.record_high_water();
            return Ok(TerrainContentState::Ready);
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
            return Ok(TerrainContentState::Failed);
        }
        if self.pending.is_none() {
            let reference = self
                .source
                .manifest
                .pages
                .iter()
                .find(|reference| reference.cell == key)
                .unwrap()
                .clone();
            let reservation = content_page_reservation(&reference);
            let used = self
                .source
                .metadata_bytes
                .saturating_add(
                    self.resident
                        .values()
                        .map(|page| content_page_bytes(page))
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
                let result = source.read_cell(&reference, worker_cancel).await;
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
        Ok(TerrainContentState::Pending)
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
                        // Publish the expanded resident set on the next update;
                        // immutable snapshots cannot acquire the arriving page.
                        self.invalidate();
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
        let snapshot = Arc::new(TerrainContentSnapshot {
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

impl Drop for TerrainContentStreamer {
    fn drop(&mut self) {
        self.valid.store(false, Ordering::Release);
        self.cancel_pending();
    }
}

fn distances(source: &TerrainContentSource, config: TerrainContentConfig) -> (f64, f64) {
    let load = config.load_distance_m.unwrap_or_else(|| {
        source
            .manifest
            .prototypes
            .iter()
            .map(|p| p.load_distance_m)
            .fold(0.0, f64::max)
    });
    (load, config.unload_distance_m.unwrap_or(load * 1.25))
}
fn validate_config(
    source: &TerrainContentSource,
    instance_id: &str,
    config: TerrainContentConfig,
) -> Result<()> {
    let (load, unload) = distances(source, config);
    if instance_id.is_empty()
        || instance_id.len() > 256
        || !load.is_finite()
        || !unload.is_finite()
        || load < 0.0
        || unload < load
        || config.max_pages == 0
        || config.max_instances == 0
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
    source: &TerrainContentSource,
    key: ContentCellKey,
    focus: TerrainContentFocus,
) -> f64 {
    let span = i128::from(source.manifest.cell_span);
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
