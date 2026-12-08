//! LOD0 collision residency independent of the visual terrain cut.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use glam::{Quat, Vec3};
use myth_core::NodeHandle;
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, OrientedCapsule, TerrainCollisionQuery, VerticalCapsule,
};
use myth_scene::{Scene, TerrainInstance};
use myth_terrain::{
    PageCoord, TerrainQueryFrame, TerrainQueryLimits, TerrainQuerySnapshot, TerrainSurfacePage,
    required_pages,
};
use serde::Serialize;

use super::{TerrainIoStats, TerrainSource, safe_terrain_error, same_cell_size, terrain_error};
use crate::{AssetReadCancellation, AssetServer};

/// Admission limits for one character's collision working set. A single
/// sequential worker bounds in-flight range reads even during cancellation.
#[derive(Clone, Copy, Debug)]
pub struct TerrainCollisionConfig {
    pub max_pages: usize,
    pub max_decoded_bytes: usize,
    pub max_published_snapshots: usize,
    pub max_published_bytes: usize,
    pub query_limits: TerrainQueryLimits,
}

impl Default for TerrainCollisionConfig {
    fn default() -> Self {
        Self {
            max_pages: 64,
            max_decoded_bytes: 64 * 1024 * 1024,
            max_published_snapshots: 64,
            max_published_bytes: 256 * 1024 * 1024,
            query_limits: TerrainQueryLimits::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TerrainCollisionState {
    Pending,
    Ready,
    Failed,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TerrainCollisionStats {
    /// Decoded cache pages, including recently used pages outside this demand.
    pub resident_pages: usize,
    pub resident_bytes: usize,
    /// Reserved decoded space for the one outstanding worker, including a
    /// compatible wider prefetch or a cancelled worker that is still draining.
    pub pending_pages: usize,
    pub pending_bytes: usize,
    pub published_snapshots: usize,
    /// Logical bytes charged to externally held snapshots; shared pages may
    /// occur in more than one snapshot and are conservatively charged twice.
    pub published_bytes: usize,
    pub cancelled_requests: u64,
    pub loaded_pages: u64,
    pub evicted_pages: u64,
    pub last_error: Option<String>,
    pub io: TerrainIoStats,
}

/// Immutable pinned surface plus a guarded character query. Visual eviction
/// and `TerrainCollisionManager::clear` do not change its pages. Asset reload,
/// deletion, or an observed instance/frame change makes collision unavailable.
pub struct TerrainCollisionSnapshot {
    query: TerrainCollisionQuery,
    valid: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl TerrainCollisionSnapshot {
    #[must_use]
    pub fn query(&self) -> &TerrainCollisionQuery {
        &self.query
    }
    #[must_use]
    pub fn surface(&self) -> &Arc<TerrainQuerySnapshot> {
        self.query.snapshot()
    }
    /// Final transaction check after the last narrow-phase query. Scene frame
    /// changes must also be observed through the manager's Scene handoff.
    #[must_use]
    pub fn is_current(&self) -> bool {
        (self.valid)()
    }
}

impl CharacterCollisionQuery for TerrainCollisionSnapshot {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.query.vertical_capsule_overlap(center, capsule)
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.query
            .vertical_capsule_cast(center, capsule, displacement)
    }
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.query.oriented_capsule_overlap(center, capsule)
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.query
            .oriented_capsule_cast(center, capsule, displacement)
    }
}

struct Pending {
    desired: BTreeSet<PageCoord>,
    reserved_pages: usize,
    reserved_bytes: usize,
    receive: flume::Receiver<myth_core::Result<Vec<Arc<TerrainSurfacePage>>>>,
    cancellation: AssetReadCancellation,
}

struct ResidentPage {
    page: Arc<TerrainSurfacePage>,
    last_used: u64,
}

/// One collision demand per Scene terrain instance. `update` does no blocking
/// I/O. Pass the complete bounds planned by the controller, including the
/// entire capsule sweep, overlap recovery, steps and ground probes. Endpoint
/// pages alone cannot establish collision coverage.
///
/// Call `update` and then `snapshot(scene)` before every new movement. Scene
/// ownership cannot be checked by a retained query without borrowing Scene;
/// this handoff validates it and invalidates all prior guards on changes.
/// `surface()` is the immutable historical CPU snapshot for tooling; use the
/// guarded `query()` or this wrapper's trait methods for live movement.
pub struct TerrainCollisionManager {
    assets: AssetServer,
    owner: NodeHandle,
    origin_base_cells: [i64; 2],
    origin_height_m: f64,
    scene_id: Option<u32>,
    origin_scene_epoch: Option<u64>,
    instance: Option<TerrainInstance>,
    frame: Option<TerrainQueryFrame>,
    identity: Option<u64>,
    source: Option<Arc<TerrainSource>>,
    valid: Arc<AtomicBool>,
    desired: BTreeSet<PageCoord>,
    resident: BTreeMap<PageCoord, ResidentPage>,
    usage_epoch: u64,
    pending: Option<Pending>,
    published: Option<Arc<TerrainCollisionSnapshot>>,
    leases: Vec<Weak<TerrainCollisionSnapshot>>,
    config: TerrainCollisionConfig,
    planning_error: bool,
    stats: TerrainCollisionStats,
}

impl TerrainCollisionManager {
    #[must_use]
    pub fn new(
        assets: &AssetServer,
        owner: NodeHandle,
        origin_base_cells: [i64; 2],
        origin_height_m: f64,
    ) -> Self {
        Self::with_config(
            assets,
            owner,
            origin_base_cells,
            origin_height_m,
            TerrainCollisionConfig::default(),
        )
    }

    #[must_use]
    pub fn with_config(
        assets: &AssetServer,
        owner: NodeHandle,
        origin_base_cells: [i64; 2],
        origin_height_m: f64,
        config: TerrainCollisionConfig,
    ) -> Self {
        Self {
            assets: assets.clone(),
            owner,
            origin_base_cells,
            origin_height_m,
            scene_id: None,
            origin_scene_epoch: None,
            instance: None,
            frame: None,
            identity: None,
            source: None,
            valid: Arc::new(AtomicBool::new(true)),
            desired: BTreeSet::new(),
            resident: BTreeMap::new(),
            usage_epoch: 0,
            pending: None,
            published: None,
            leases: Vec::new(),
            config,
            planning_error: false,
            stats: TerrainCollisionStats::default(),
        }
    }

    #[must_use]
    pub fn stats(&self) -> TerrainCollisionStats {
        let mut stats = self.stats.clone();
        stats.resident_pages = self.resident.len();
        stats.resident_bytes = self.resident.values().map(|p| page_bytes(&p.page)).sum();
        stats.pending_pages = self.pending.as_ref().map_or(0, |p| p.reserved_pages);
        stats.pending_bytes = self.pending.as_ref().map_or(0, |p| p.reserved_bytes);
        let live = self
            .leases
            .iter()
            .filter_map(Weak::upgrade)
            .collect::<Vec<_>>();
        stats.published_snapshots = live.len();
        stats.published_bytes = live.iter().map(|s| s.surface().pinned_bytes()).sum();
        if let Some(source) = &self.source {
            stats.io = source.stats();
        }
        stats
    }

    /// Releases manager residency, without invalidating already pinned data.
    /// A cancelled worker is drained before any replacement worker is spawned.
    pub fn clear(&mut self) {
        self.cancel_pending();
        self.resident.clear();
        self.usage_epoch = 0;
        self.desired.clear();
        self.published = None;
        self.stats.last_error = None;
        self.planning_error = false;
    }

    pub fn retry(&mut self) {
        self.stats.last_error = None;
    }

    /// Changes the runtime frame as part of the caller's origin transaction.
    /// Authored tile addresses are unchanged; old movement leases are revoked.
    pub fn set_origin(&mut self, origin_base_cells: [i64; 2], origin_height_m: f64) {
        self.invalidate();
        self.origin_base_cells = origin_base_cells;
        self.origin_height_m = origin_height_m;
        self.origin_scene_epoch = None;
    }

    /// Validates participation in a Scene origin transaction without requiring
    /// resident pages. Legacy explicit frames must first be aligned with Scene.
    pub fn validate_world_origin(&self, scene: &Scene) -> Result<(), CharacterCollisionQueryError> {
        let origin = scene.world_origin();
        if self.scene_id.is_some_and(|id| id != scene.id())
            || self.origin_base_cells != origin.base_cells
            || self.origin_height_m.partial_cmp(&origin.height_m) != Some(std::cmp::Ordering::Equal)
        {
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        let (instance, _) = self
            .capture_frame(scene)
            .map_err(|_| CharacterCollisionQueryError::Unavailable)?;
        let asset = self
            .assets
            .terrains
            .get(instance.asset)
            .ok_or(CharacterCollisionQueryError::Unavailable)?;
        let source = self
            .assets
            .terrain_source(instance.asset)
            .ok_or(CharacterCollisionQueryError::Unavailable)?;
        if !same_cell_size(origin.cell_size_m, asset.root.grid.cell_size_m)
            || !Arc::ptr_eq(&asset.root, &source.root)
        {
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        Ok(())
    }

    fn cancel_pending(&mut self) {
        if let Some(pending) = &self.pending
            && !pending.cancellation.is_cancelled()
        {
            pending.cancellation.cancel();
            self.stats.cancelled_requests += 1;
        }
    }

    fn invalidate(&mut self) {
        self.valid.store(false, Ordering::Release);
        self.clear();
        self.valid = Arc::new(AtomicBool::new(true));
        self.instance = None;
        self.frame = None;
        self.identity = None;
        self.source = None;
    }

    fn fail(&mut self, message: impl Into<String>) -> CharacterCollisionQueryError {
        self.published = None;
        self.stats.last_error = Some(message.into());
        CharacterCollisionQueryError::Unavailable
    }

    pub fn update(
        &mut self,
        scene: &Scene,
        bounds: CharacterCollisionBounds,
    ) -> Result<TerrainCollisionState, CharacterCollisionQueryError> {
        if self.scene_id.is_some_and(|id| id != scene.id()) {
            self.invalidate();
            return Err(self.fail("collision manager belongs to a different Scene"));
        }
        self.scene_id = Some(scene.id());
        if self
            .origin_scene_epoch
            .is_some_and(|epoch| epoch != scene.world_origin().epoch)
        {
            self.invalidate();
            return Err(self.fail("Scene origin changed without collision frame acknowledgement"));
        }
        self.origin_scene_epoch = Some(scene.world_origin().epoch);
        let (instance, frame) = match self.capture_frame(scene) {
            Ok(value) => value,
            Err(error) => {
                self.invalidate();
                return Err(self.fail(error));
            }
        };
        let Some((asset, _, identity)) =
            self.assets.terrains.get_entry_with_identity(instance.asset)
        else {
            self.invalidate();
            return Err(self.fail("terrain collision asset unavailable"));
        };
        let Some(source) = self.assets.terrain_source(instance.asset) else {
            self.invalidate();
            return Err(self.fail("terrain collision reader unavailable"));
        };
        if !Arc::ptr_eq(&asset.root, &source.root) {
            self.invalidate();
            return Err(self.fail("terrain collision source allocation is stale"));
        }
        if scene.world_origin().epoch != 0
            && !same_cell_size(
                scene.world_origin().cell_size_m,
                source.root.grid.cell_size_m,
            )
        {
            self.invalidate();
            return Err(self.fail("Scene origin metric differs from terrain collision grid"));
        }
        if self.identity != Some(identity)
            || self.instance.as_ref() != Some(&instance)
            || self.frame != Some(frame)
            || !self.valid.load(Ordering::Acquire)
        {
            self.invalidate();
            self.identity = Some(identity);
            self.instance = Some(instance.clone());
            self.frame = Some(frame);
            self.source = Some(source.clone());
        }
        let desired: BTreeSet<_> = match required_pages(
            &source.root,
            frame,
            bounds.min().as_dvec3().to_array(),
            bounds.max().as_dvec3().to_array(),
            self.config.query_limits,
        ) {
            Ok(pages) => pages.into_iter().collect(),
            Err(error) => {
                self.cancel_pending();
                self.planning_error = true;
                return Err(self.fail(error.to_string()));
            }
        };
        // Admission errors describe this closure, not the source. A subsequent
        // smaller valid movement may proceed without manually retrying I/O.
        if self.planning_error {
            self.stats.last_error = None;
            self.planning_error = false;
        }
        let n = source.root.grid.tile_cells as usize;
        let bytes_per_page = (n + 1)
            .checked_mul(n + 1)
            .and_then(|n| n.checked_mul(8))
            .and_then(|h| n.checked_mul(n).and_then(|c| h.checked_add(c)));
        if self.config.max_pages == 0
            || self.config.max_decoded_bytes == 0
            || desired.len() > self.config.max_pages
            || bytes_per_page
                .and_then(|bytes| bytes.checked_mul(desired.len()))
                .is_none_or(|bytes| bytes > self.config.max_decoded_bytes)
        {
            self.cancel_pending();
            self.planning_error = true;
            return Err(self.fail("collision page closure exceeds admission budget"));
        }
        if desired != self.desired {
            // A short frame often needs a subset of the wider frame's closure.
            // Cancelling that useful worker every short frame can starve its
            // neighbors indefinitely, even with an otherwise warm LRU cache.
            let compatible = self.pending.as_ref().is_some_and(|pending| {
                !pending.cancellation.is_cancelled() && desired.is_subset(&pending.desired)
            });
            if !compatible {
                self.cancel_pending();
            }
            self.desired.clone_from(&desired);
            self.published = None;
            self.stats.last_error = None;
        }
        let completed =
            self.pending
                .as_ref()
                .and_then(|pending| match pending.receive.try_recv() {
                    Ok(result) => Some(result),
                    Err(flume::TryRecvError::Empty) => None,
                    Err(flume::TryRecvError::Disconnected) => {
                        Some(Err(terrain_error("collision loader disconnected")))
                    }
                });
        if let Some(result) = completed {
            let pending = self.pending.take().unwrap();
            if !pending.cancellation.is_cancelled() && desired.is_subset(&pending.desired) {
                match result {
                    Ok(pages) => {
                        for page in pages {
                            self.resident.insert(
                                page.coord,
                                ResidentPage {
                                    page,
                                    last_used: self.usage_epoch,
                                },
                            );
                            self.stats.loaded_pages += 1;
                        }
                    }
                    Err(error) => {
                        return Err(self.fail(safe_terrain_error(&error, &source)));
                    }
                }
            }
        }
        if self.stats.last_error.is_some() {
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        self.usage_epoch = self.usage_epoch.saturating_add(1);
        for coord in &desired {
            if let Some(resident) = self.resident.get_mut(coord) {
                resident.last_used = self.usage_epoch;
            }
        }
        let missing: Vec<_> = desired
            .iter()
            .filter(|coord| !self.resident.contains_key(coord))
            .copied()
            .collect();
        // Frame duration and camera sweeps can make a stationary demand grow
        // and shrink every frame. Keep those warm neighbors, but reserve the
        // entire incoming closure before starting its worker. Only non-demanded
        // pages may be evicted; current movement coverage is never sacrificed.
        // Until it completes, retain the original worker's reservation rather
        // than shrinking it to the current short-frame demand. No replacement
        // worker starts while a cancelled request is draining, so its original
        // reservation also remains the correct bound across source changes.
        let (incoming_pages, incoming_bytes) = self.pending.as_ref().map_or_else(
            || (missing.len(), bytes_per_page.unwrap() * missing.len()),
            |pending| (pending.reserved_pages, pending.reserved_bytes),
        );
        self.reserve_missing(incoming_pages, incoming_bytes)?;
        if missing.is_empty() {
            self.publish()?;
            return Ok(TerrainCollisionState::Ready);
        }
        if self.pending.is_none() {
            let cancellation = AssetReadCancellation::new();
            let worker_cancel = cancellation.clone();
            let (send, receive) = flume::bounded(1);
            crate::server::spawn_asset_task(async move {
                let result = async {
                    let mut pages = Vec::with_capacity(missing.len());
                    for coord in missing {
                        if worker_cancel.is_cancelled() {
                            return Err(terrain_error("collision request cancelled"));
                        }
                        pages.push(
                            source
                                .read_surface_page(coord, worker_cancel.clone())
                                .await?,
                        );
                    }
                    Ok(pages)
                }
                .await;
                let _ = send.send(result);
            });
            self.pending = Some(Pending {
                desired,
                reserved_pages: incoming_pages,
                reserved_bytes: incoming_bytes,
                receive,
                cancellation,
            });
        }
        Ok(TerrainCollisionState::Pending)
    }

    fn reserve_missing(
        &mut self,
        incoming_pages: usize,
        incoming_bytes: usize,
    ) -> Result<(), CharacterCollisionQueryError> {
        let mut resident_bytes: usize = self.resident.values().map(|p| page_bytes(&p.page)).sum();
        loop {
            let fits_pages = self
                .resident
                .len()
                .checked_add(incoming_pages)
                .is_some_and(|count| count <= self.config.max_pages);
            let fits_bytes = resident_bytes
                .checked_add(incoming_bytes)
                .is_some_and(|bytes| bytes <= self.config.max_decoded_bytes);
            if fits_pages && fits_bytes {
                return Ok(());
            }
            let victim = self
                .resident
                .iter()
                .filter(|(coord, _)| !self.desired.contains(coord))
                .min_by_key(|(coord, resident)| (resident.last_used, **coord))
                .map(|(coord, _)| *coord);
            let Some(victim) = victim else {
                return Err(self.fail("collision decoded cache exceeds admission budget"));
            };
            let removed = self.resident.remove(&victim).unwrap();
            resident_bytes -= page_bytes(&removed.page);
            self.stats.evicted_pages += 1;
        }
    }

    /// Validates Scene ownership and the fixed query frame at the handoff to
    /// each new movement. Failure invalidates guards held by older snapshots.
    pub fn snapshot(
        &self,
        scene: &Scene,
    ) -> Result<Arc<TerrainCollisionSnapshot>, CharacterCollisionQueryError> {
        let current = self.scene_id == Some(scene.id())
            && self.origin_scene_epoch == Some(scene.world_origin().epoch)
            && self.capture_frame(scene).is_ok_and(|(instance, frame)| {
                self.instance.as_ref() == Some(&instance) && self.frame == Some(frame)
            })
            && self
                .instance
                .as_ref()
                .and_then(|instance| self.assets.terrains.get_entry_with_identity(instance.asset))
                .is_some_and(|(asset, _, identity)| {
                    self.identity == Some(identity)
                        && self.source.as_ref().is_some_and(|source| {
                            Arc::ptr_eq(&asset.root, &source.root)
                                && (scene.world_origin().epoch == 0
                                    || same_cell_size(
                                        scene.world_origin().cell_size_m,
                                        source.root.grid.cell_size_m,
                                    ))
                        })
                });
        if !current {
            self.valid.store(false, Ordering::Release);
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        if !self.valid.load(Ordering::Acquire) || self.stats.last_error.is_some() {
            return Err(CharacterCollisionQueryError::Unavailable);
        }
        self.published
            .clone()
            .ok_or(CharacterCollisionQueryError::Unavailable)
    }

    fn publish(&mut self) -> Result<(), CharacterCollisionQueryError> {
        if self.published.is_some() {
            return Ok(());
        }
        self.leases.retain(|lease| lease.strong_count() > 0);
        let pages: Vec<_> = self
            .desired
            .iter()
            .filter_map(|coord| self.resident.get(coord).map(|p| p.page.clone()))
            .collect();
        if pages.len() != self.desired.len() {
            return Err(self.fail("collision demand is not fully resident"));
        }
        let bytes: usize = pages.iter().map(|p| page_bytes(p)).sum();
        let existing: usize = self
            .leases
            .iter()
            .filter_map(Weak::upgrade)
            .map(|s| s.surface().pinned_bytes())
            .sum();
        if self.leases.len() >= self.config.max_published_snapshots
            || existing
                .checked_add(bytes)
                .is_none_or(|total| total > self.config.max_published_bytes)
        {
            return Err(self.fail(
                "published collision snapshots exceed pin budget; release snapshots and retry",
            ));
        }
        let source = self.source.as_ref().unwrap();
        let surface = TerrainQuerySnapshot::new(
            source.root.clone(),
            self.frame.unwrap(),
            pages,
            self.config.query_limits,
        )
        .map_err(|error| self.fail(error.to_string()))?;
        let root = surface.root().clone();
        let valid = self.valid.clone();
        let storage = self.assets.terrains.clone();
        let handle = self.instance.as_ref().unwrap().asset;
        let identity = self.identity.unwrap();
        let guard: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(move || {
            valid.load(Ordering::Acquire)
                && storage
                    .get_entry_with_identity(handle)
                    .is_some_and(|(asset, _, current)| {
                        current == identity && Arc::ptr_eq(&asset.root, &root)
                    })
        });
        let snapshot = Arc::new(TerrainCollisionSnapshot {
            query: TerrainCollisionQuery::new(Arc::new(surface)).with_validity_guard(guard.clone()),
            valid: guard,
        });
        self.leases.push(Arc::downgrade(&snapshot));
        self.published = Some(snapshot);
        Ok(())
    }

    fn capture_frame(
        &self,
        scene: &Scene,
    ) -> Result<(TerrainInstance, TerrainQueryFrame), &'static str> {
        let instance = scene
            .terrain_instance(self.owner)
            .ok_or("terrain collision instance unavailable")?
            .clone();
        let mut translation = glam::DVec3::ZERO;
        let mut ancestor = Some(self.owner);
        while let Some(handle) = ancestor {
            let node = scene
                .node(handle)
                .ok_or("terrain collision ancestor unavailable")?;
            let transform = &node.transform;
            if (transform.rotation != Quat::IDENTITY && transform.rotation != -Quat::IDENTITY)
                || transform.scale != Vec3::ONE
                || !transform.position.is_finite()
            {
                return Err("P3 terrain collision supports finite translation-only ancestors");
            }
            translation += transform.position.as_dvec3();
            ancestor = node.parent();
        }
        Ok((
            instance.clone(),
            TerrainQueryFrame {
                origin_base_cells: self.origin_base_cells,
                origin_height_m: self.origin_height_m,
                anchor_tile: instance.anchor_tile,
                anchor_offset_m: instance.anchor_offset_m,
                translation_m: translation.to_array(),
            },
        ))
    }
}

impl Drop for TerrainCollisionManager {
    fn drop(&mut self) {
        self.cancel_pending();
        self.valid.store(false, Ordering::Release);
    }
}

fn page_bytes(page: &TerrainSurfacePage) -> usize {
    page.height.ticks.len() * 8 + page.coverage.cells.len()
}
