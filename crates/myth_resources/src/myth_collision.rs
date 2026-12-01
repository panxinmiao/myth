//! Allocation-free CPU queries over an authenticated Myth collision closure.
//!
//! This module is deliberately an immutable query layer. Loading, range I/O,
//! digest verification, and closure planning stay in the asset/streaming
//! layers. A snapshot only accepts wire records that `myth_gaussian` has
//! already authenticated and validated.
//!
//! Mixed-tile overlap, cast, and ray queries traverse the validated local SVO
//! without heap allocation. Whole node AABBs are rejected before their
//! children are visited, while leaf regions retain the same exact fail-closed
//! query semantics.

use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;
use myth_gaussian::collision::{
    MYTH_COLLISION_TILE_VOXELS_PER_AXIS, MythCollisionDigest, MythCollisionLattice,
    MythCollisionLocalSvoPage, MythCollisionPageClosure, MythCollisionStreamIndex,
    MythCollisionTileBounds, MythCollisionTileCoord, MythCollisionVoxelBounds,
};

use crate::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, OrientedCapsule, VerticalCapsule,
};

/// Hard bound on the dense tile closure owned by one CPU-query snapshot.
///
/// Streaming policy should publish a smaller Walk working set in practice.
/// The bound prevents a hostile, mostly-empty directory closure from forcing
/// unbounded allocation merely because Empty tiles have no directory records.
pub const MYTH_COLLISION_MAX_SNAPSHOT_TILES: u64 = 65_536;
/// Hard bound on resident mixed Pages in one CPU-query snapshot.
pub const MYTH_COLLISION_MAX_SNAPSHOT_PAGES: usize = 4_096;
/// Hard bound on total decoded mixed-Page bytes in one CPU-query snapshot.
pub const MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES: u64 = 256 * 1024 * 1024;

/// Exact authenticated tile coverage required by one closed collision bound.
///
/// The plan is tied to one packed-index digest. Its voxel bounds can be passed
/// to the range loader without repeating floating-point tile selection there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythCollisionCoveragePlan {
    trusted_index_digest: MythCollisionDigest,
    lattice: MythCollisionLattice,
    closed_local_bounds: CharacterCollisionBounds,
    tile_bounds: MythCollisionTileBounds,
    voxel_bounds: MythCollisionVoxelBounds,
}

impl MythCollisionCoveragePlan {
    /// Plans the closed tile span for a local-space bound plus tile padding.
    ///
    /// `None` means the bound has no positive-volume intersection with the
    /// global lattice. Space outside that lattice is solid and needs no range
    /// request.
    pub fn for_closed_local_bounds(
        index: &MythCollisionStreamIndex,
        closed_local_bounds: CharacterCollisionBounds,
        padding_tiles: u32,
    ) -> Result<Option<Self>, MythCollisionSnapshotError> {
        let lattice = index.metadata().lattice();
        validate_query_lattice(
            lattice.origin(),
            lattice.voxel_size(),
            lattice.grid_voxel_count(),
        )?;
        let Some((mut tile_min, tile_max)) = tile_span_for_aabb(
            Vec3::from_array(lattice.origin()),
            lattice.voxel_size(),
            lattice.grid_voxel_count(),
            lattice.tile_count(),
            Aabb {
                min: closed_local_bounds.min(),
                max: closed_local_bounds.max(),
            },
            true,
        ) else {
            return Ok(None);
        };
        let tile_count = lattice.tile_count();
        let mut tile_max_exclusive = [0_u32; 3];
        for axis in 0..3 {
            tile_min[axis] = tile_min[axis].saturating_sub(padding_tiles);
            tile_max_exclusive[axis] = tile_max[axis]
                .saturating_add(1)
                .saturating_add(padding_tiles)
                .min(tile_count[axis]);
        }
        let tile_min_coord = MythCollisionTileCoord::new(tile_min[0], tile_min[1], tile_min[2])
            .map_err(|_| MythCollisionSnapshotError::ClosureOutsideLattice)?;
        let tile_bounds = MythCollisionTileBounds::new(tile_min_coord, tile_max_exclusive)
            .map_err(|_| MythCollisionSnapshotError::ClosureOutsideLattice)?;
        let voxel_min =
            tile_min.map(|value| i64::from(value) * i64::from(MYTH_COLLISION_TILE_VOXELS_PER_AXIS));
        let grid_voxel_count = lattice.grid_voxel_count();
        let voxel_max_exclusive = std::array::from_fn(|axis| {
            i64::from(
                tile_max_exclusive[axis]
                    .saturating_mul(MYTH_COLLISION_TILE_VOXELS_PER_AXIS)
                    .min(grid_voxel_count[axis]),
            )
        });
        let voxel_bounds = MythCollisionVoxelBounds::new(voxel_min, voxel_max_exclusive)
            .map_err(|_| MythCollisionSnapshotError::ClosureOutsideLattice)?;
        Ok(Some(Self {
            trusted_index_digest: index.trusted_index_digest(),
            lattice,
            closed_local_bounds,
            tile_bounds,
            voxel_bounds,
        }))
    }

    /// Returns the authenticated packed-index identity used by the plan.
    #[must_use]
    pub const fn trusted_index_digest(self) -> MythCollisionDigest {
        self.trusted_index_digest
    }

    /// Returns the authenticated source lattice used by the plan.
    #[must_use]
    pub const fn lattice(self) -> MythCollisionLattice {
        self.lattice
    }

    /// Returns the requested closed local bounds before tile padding.
    #[must_use]
    pub const fn closed_local_bounds(self) -> CharacterCollisionBounds {
        self.closed_local_bounds
    }

    /// Returns the exact padded half-open tile bounds.
    #[must_use]
    pub const fn tile_bounds(self) -> MythCollisionTileBounds {
        self.tile_bounds
    }

    /// Returns exact grid-clipped voxel bounds for directory planning.
    #[must_use]
    pub const fn voxel_bounds(self) -> MythCollisionVoxelBounds {
        self.voxel_bounds
    }

    /// Returns whether this plan's authenticated tile closure covers another.
    #[must_use]
    pub fn covers(self, other: Self) -> bool {
        if self.trusted_index_digest != other.trusted_index_digest || self.lattice != other.lattice
        {
            return false;
        }
        let self_min = self.tile_bounds.min().as_array();
        let self_max = self.tile_bounds.max_exclusive();
        let other_min = other.tile_bounds.min().as_array();
        let other_max = other.tile_bounds.max_exclusive();
        (0..3).all(|axis| self_min[axis] <= other_min[axis] && self_max[axis] >= other_max[axis])
    }
}

const LOCAL_SVO_SOLID_WORD: u32 = 0xff00_0000;
const LOCAL_SVO_FIELD_MASK: u32 = 0x00ff_ffff;
const LOCAL_SVO_DEPTH: u8 = 4;
const LOCAL_SVO_STACK_CAPACITY: usize = 1 + 7 * (LOCAL_SVO_DEPTH as usize + 1);

#[cfg(test)]
#[derive(Debug, Default)]
struct SvoTraversalProbe {
    node_tests: AtomicU64,
    pruned_nodes: AtomicU64,
    emitted_regions: AtomicU64,
}

#[cfg(test)]
impl SvoTraversalProbe {
    fn reset(&self) {
        self.node_tests.store(0, Ordering::Relaxed);
        self.pruned_nodes.store(0, Ordering::Relaxed);
        self.emitted_regions.store(0, Ordering::Relaxed);
    }

    fn counts(&self) -> SvoTraversalCounts {
        SvoTraversalCounts {
            node_tests: self.node_tests.load(Ordering::Relaxed),
            pruned_nodes: self.pruned_nodes.load(Ordering::Relaxed),
            emitted_regions: self.emitted_regions.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SvoTraversalCounts {
    node_tests: u64,
    pruned_nodes: u64,
    emitted_regions: u64,
}

/// A shared monotonically increasing identity for one collision source.
///
/// Published snapshots capture the current value. Replacing or retiring any
/// part of that source calls [`invalidate`](Self::invalidate); old snapshots
/// then fail closed with [`CharacterCollisionQueryError::Unavailable`].
#[derive(Clone, Debug)]
pub struct MythCollisionSourceGeneration {
    trusted_index_digest: MythCollisionDigest,
    current: Arc<AtomicU64>,
}

/// Source identity and generation captured before asynchronous collision I/O.
///
/// The token must travel with the closure/Page load and is supplied when a
/// synchronous query snapshot is published. It prevents old load results from
/// being relabelled with whatever generation happens to be current later.
#[derive(Clone, Debug)]
pub struct MythCollisionLoadToken {
    trusted_index_digest: MythCollisionDigest,
    generation: u64,
    source: Arc<AtomicU64>,
}

impl MythCollisionLoadToken {
    /// Returns the source generation captured at load start.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the authenticated MCS index identity captured at load start.
    #[must_use]
    pub const fn trusted_index_digest(&self) -> MythCollisionDigest {
        self.trusted_index_digest
    }
}

impl MythCollisionSourceGeneration {
    /// Creates a generation source bound to one authenticated MCS index.
    pub fn new(
        trusted_index_digest: MythCollisionDigest,
        initial: u64,
    ) -> Result<Self, MythCollisionSnapshotError> {
        if initial == u64::MAX {
            return Err(MythCollisionSnapshotError::GenerationExhausted);
        }
        Ok(Self {
            trusted_index_digest,
            current: Arc::new(AtomicU64::new(initial)),
        })
    }

    /// Captures the identity/generation token that must accompany a load.
    pub fn begin_load(&self) -> Result<MythCollisionLoadToken, MythCollisionSnapshotError> {
        let generation = self.current();
        if generation == u64::MAX {
            return Err(MythCollisionSnapshotError::GenerationExhausted);
        }
        Ok(MythCollisionLoadToken {
            trusted_index_digest: self.trusted_index_digest,
            generation,
            source: Arc::clone(&self.current),
        })
    }

    /// Returns the currently published source generation.
    #[inline]
    #[must_use]
    pub fn current(&self) -> u64 {
        self.current.load(Ordering::Acquire)
    }

    /// Invalidates every snapshot captured from the current generation.
    ///
    /// Exhaustion is reported instead of wrapping, because wrapping could
    /// make an ancient snapshot appear current again.
    pub fn invalidate(&self) -> Result<u64, MythCollisionSnapshotError> {
        let previous = myth_core::atomic_try_update!(
            self.current,
            Ordering::AcqRel,
            Ordering::Acquire,
            |value| value.checked_add(1)
        )
        .map_err(|_| MythCollisionSnapshotError::GenerationExhausted)?;
        let next = previous + 1;
        if next == u64::MAX {
            // `u64::MAX` is a terminal poison generation. Existing snapshots
            // are stale and no new load token can be issued.
            Err(MythCollisionSnapshotError::GenerationExhausted)
        } else {
            Ok(next)
        }
    }
}

/// A malformed or unsafe snapshot publication request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionSnapshotError {
    /// The authenticated closure has no in-grid tile coverage.
    EmptyClosure,
    /// The closure is larger than the CPU snapshot hard limit.
    ClosureTooLarge,
    /// Closure bounds do not fit the supplied lattice.
    ClosureOutsideLattice,
    /// A Solid/Mixed entry is duplicated, out of bounds, or mismatched.
    ClosureMismatch,
    /// Index, closure, source generation, and load token are not one asset.
    SourceIdentityMismatch,
    /// Too many decoded mixed Pages were supplied for one resident snapshot.
    TooManyResidentPages,
    /// Total decoded mixed-Page bytes exceed the resident hard budget.
    ResidentPageBudgetExceeded,
    /// The wire lattice cannot be represented as finite monotonic f32 bounds.
    UnrepresentableLattice,
    /// The source changed while this immutable snapshot was being built.
    StaleGeneration,
    /// The source generation can no longer advance without wrapping.
    GenerationExhausted,
}

impl fmt::Display for MythCollisionSnapshotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptyClosure => "Myth collision closure has no in-grid tile coverage",
            Self::ClosureTooLarge => "Myth collision closure exceeds the CPU snapshot tile limit",
            Self::ClosureOutsideLattice => "Myth collision closure lies outside its lattice",
            Self::ClosureMismatch => "Myth collision closure payloads do not match its directory",
            Self::SourceIdentityMismatch => {
                "Myth collision index, closure, source, and load token identities differ"
            }
            Self::TooManyResidentPages => {
                "Myth collision snapshot exceeds the resident mixed-Page count limit"
            }
            Self::ResidentPageBudgetExceeded => {
                "Myth collision snapshot exceeds the decoded mixed-Page byte budget"
            }
            Self::UnrepresentableLattice => {
                "Myth collision lattice is not representable as finite monotonic query bounds"
            }
            Self::StaleGeneration => "Myth collision source changed during snapshot publication",
            Self::GenerationExhausted => "Myth collision source generation is exhausted",
        })
    }
}

impl Error for MythCollisionSnapshotError {}

/// First contact returned by [`MythCollisionSnapshot::raycast`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythCollisionRayHit {
    /// Hit point in Myth render-local coordinates.
    pub position: Vec3,
    /// Euclidean distance from the ray origin.
    pub distance: f32,
}

#[derive(Clone, Debug)]
enum LocalSvoTile {
    /// Ownership is transferred from the authenticated wire Page without
    /// copying its potentially 64-KiB decoded allocation.
    Validated(Arc<MythCollisionLocalSvoPage>),
    #[cfg(test)]
    Fixture {
        nodes: Box<[u32]>,
        mixed_leaves: Box<[u64]>,
    },
}

impl LocalSvoTile {
    fn nodes(&self) -> &[u32] {
        match self {
            Self::Validated(page) => page.nodes(),
            #[cfg(test)]
            Self::Fixture { nodes, .. } => nodes,
        }
    }

    fn mixed_leaves(&self) -> &[u64] {
        match self {
            Self::Validated(page) => page.mixed_leaves(),
            #[cfg(test)]
            Self::Fixture { mixed_leaves, .. } => mixed_leaves,
        }
    }
}

#[derive(Clone, Debug)]
enum TileState {
    Empty,
    Solid,
    /// The directory authenticated a Mixed tile, but its page is not pinned.
    Missing,
    Mixed(Arc<LocalSvoTile>),
}

/// Immutable, bounded collision working set for synchronous Walk queries.
///
/// Directory absence inside `tile_bounds` is authenticated Empty. A Mixed
/// descriptor whose validated page was not supplied remains Missing, never
/// Empty, so queries touching it return `Unavailable`. Tiles outside this
/// closure are likewise unavailable; only space outside the *global* lattice
/// is deliberately solid.
#[derive(Clone, Debug)]
pub struct MythCollisionSnapshot {
    origin: Vec3,
    voxel_size: f32,
    grid_voxel_count: [u32; 3],
    tile_count: [u32; 3],
    tile_bounds: MythCollisionTileBounds,
    tile_dimensions: [u32; 3],
    /// Shared because snapshot cloning is a hot publication/observation path.
    /// Distinct working sets still allocate distinct dense closures; the
    /// assets range manager accounts those allocations independently.
    tiles: Arc<[TileState]>,
    source_generation: MythCollisionSourceGeneration,
    captured_generation: u64,
    #[cfg(test)]
    svo_traversal_probe: Arc<SvoTraversalProbe>,
}

impl MythCollisionSnapshot {
    /// Publishes a CPU snapshot from one authenticated directory/page closure.
    ///
    /// `mixed_pages` may be a sorted subset of `closure.pages()`. Omitted
    /// pages remain explicitly Missing, allowing a streaming layer to publish
    /// conservative state while the next complete working set is assembled.
    /// Every supplied page must be the validated page for the exact descriptor
    /// in `closure`; extra, duplicate, or out-of-order pages are rejected.
    pub fn from_page_closure(
        index: &MythCollisionStreamIndex,
        source_generation: MythCollisionSourceGeneration,
        load_token: &MythCollisionLoadToken,
        closure: &MythCollisionPageClosure,
        mixed_pages: Vec<MythCollisionLocalSvoPage>,
    ) -> Result<Self, MythCollisionSnapshotError> {
        // Preserve the pre-existing fail-before-allocation property: reject a
        // hostile oversized Vec before wrapping every owned Page in an Arc.
        validate_resident_page_budget(&mixed_pages)?;
        Self::from_shared_page_closure(
            index,
            source_generation,
            load_token,
            closure,
            mixed_pages.into_iter().map(Arc::new).collect(),
        )
    }

    /// Publishes a CPU snapshot while sharing authenticated mixed-Page
    /// allocations with the streaming cache.
    ///
    /// This has the same validation and fail-closed semantics as
    /// [`Self::from_page_closure`]. The supplied `Arc`s are retained directly,
    /// so publication and subsequent snapshot clones do not copy decoded SVO
    /// node/leaf buffers.
    pub fn from_shared_page_closure(
        index: &MythCollisionStreamIndex,
        source_generation: MythCollisionSourceGeneration,
        load_token: &MythCollisionLoadToken,
        closure: &MythCollisionPageClosure,
        mixed_pages: Vec<Arc<MythCollisionLocalSvoPage>>,
    ) -> Result<Self, MythCollisionSnapshotError> {
        validate_publication_identity(
            index.trusted_index_digest(),
            closure.directory().trusted_index_digest(),
            &source_generation,
            load_token,
        )?;
        validate_shared_resident_page_budget(&mixed_pages)?;
        let captured_generation = load_token.generation;
        let lattice = index.metadata().lattice();
        validate_query_lattice(
            lattice.origin(),
            lattice.voxel_size(),
            lattice.grid_voxel_count(),
        )?;
        let tile_bounds = closure
            .directory()
            .covered_tile_bounds()
            .ok_or(MythCollisionSnapshotError::EmptyClosure)?;
        let min = tile_bounds.min().as_array();
        let max = tile_bounds.max_exclusive();
        let tile_count = lattice.tile_count();
        if (0..3).any(|axis| max[axis] > tile_count[axis]) {
            return Err(MythCollisionSnapshotError::ClosureOutsideLattice);
        }
        let tile_dimensions = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let volume =
            tile_volume(tile_dimensions).ok_or(MythCollisionSnapshotError::ClosureTooLarge)?;
        if volume == 0 || volume > MYTH_COLLISION_MAX_SNAPSHOT_TILES {
            return Err(MythCollisionSnapshotError::ClosureTooLarge);
        }
        let mut tiles: Vec<TileState> = std::iter::repeat_with(|| TileState::Empty)
            .take(volume as usize)
            .collect();

        for coordinate in closure.solid_tiles() {
            let coordinate = coordinate.as_array();
            let index = dense_tile_index(min, tile_dimensions, coordinate)
                .ok_or(MythCollisionSnapshotError::ClosureMismatch)?;
            if !matches!(tiles[index], TileState::Empty) {
                return Err(MythCollisionSnapshotError::ClosureMismatch);
            }
            tiles[index] = TileState::Solid;
        }

        for descriptor in closure.pages() {
            let coordinate = descriptor.tile().as_array();
            let index = dense_tile_index(min, tile_dimensions, coordinate)
                .ok_or(MythCollisionSnapshotError::ClosureMismatch)?;
            if !matches!(tiles[index], TileState::Empty) {
                return Err(MythCollisionSnapshotError::ClosureMismatch);
            }
            tiles[index] = TileState::Missing;
        }

        let mut descriptor_index = 0usize;
        for page in mixed_pages {
            let descriptor = page.descriptor();
            while descriptor_index < closure.pages().len()
                && closure.pages()[descriptor_index].tile_morton() < descriptor.tile_morton()
            {
                descriptor_index += 1;
            }
            if descriptor_index >= closure.pages().len()
                || closure.pages()[descriptor_index] != descriptor
            {
                return Err(MythCollisionSnapshotError::ClosureMismatch);
            }
            let coordinate = descriptor.tile().as_array();
            let index = dense_tile_index(min, tile_dimensions, coordinate)
                .ok_or(MythCollisionSnapshotError::ClosureMismatch)?;
            if !matches!(tiles[index], TileState::Missing) {
                return Err(MythCollisionSnapshotError::ClosureMismatch);
            }
            tiles[index] = TileState::Mixed(Arc::new(LocalSvoTile::Validated(page)));
            descriptor_index += 1;
        }

        validate_publication_identity(
            index.trusted_index_digest(),
            closure.directory().trusted_index_digest(),
            &source_generation,
            load_token,
        )?;
        Ok(Self {
            origin: Vec3::from_array(lattice.origin()),
            voxel_size: lattice.voxel_size(),
            grid_voxel_count: lattice.grid_voxel_count(),
            tile_count,
            tile_bounds,
            tile_dimensions,
            tiles: tiles.into(),
            source_generation,
            captured_generation,
            #[cfg(test)]
            svo_traversal_probe: Arc::default(),
        })
    }

    /// Returns the immutable tile closure represented by this snapshot.
    #[inline]
    #[must_use]
    pub const fn tile_bounds(&self) -> MythCollisionTileBounds {
        self.tile_bounds
    }

    /// Returns the generation captured when this snapshot was published.
    #[inline]
    #[must_use]
    pub const fn captured_generation(&self) -> u64 {
        self.captured_generation
    }

    /// Returns whether a render-local point lies in authenticated solid space.
    ///
    /// Non-finite points are invalid. Space outside the global lattice is
    /// solid. In-grid points outside this closure or in an unpinned page are
    /// unavailable and never silently interpreted as empty.
    pub fn is_solid_at(&self, point: Vec3) -> Result<bool, CharacterCollisionQueryError> {
        self.begin_query()?;
        let result = self.point_is_solid_unchecked(point);
        self.finish_query(result)
    }

    /// Returns one deepest overlap for a sphere.
    pub fn sphere_overlap(
        &self,
        center: Vec3,
        radius: f32,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.vertical_capsule_overlap(
            center,
            VerticalCapsule {
                radius,
                half_height: 0.0,
            },
        )
    }

    fn begin_query(&self) -> Result<(), CharacterCollisionQueryError> {
        (self.source_generation.current() == self.captured_generation)
            .then_some(())
            .ok_or(CharacterCollisionQueryError::Unavailable)
    }

    fn finish_query<T>(
        &self,
        result: Result<T, CharacterCollisionQueryError>,
    ) -> Result<T, CharacterCollisionQueryError> {
        if self.source_generation.current() == self.captured_generation {
            result
        } else {
            Err(CharacterCollisionQueryError::Unavailable)
        }
    }

    fn point_is_solid_unchecked(&self, point: Vec3) -> Result<bool, CharacterCollisionQueryError> {
        if !point.is_finite() {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        let Some(voxel) = self.point_to_voxel(point) else {
            return Ok(true);
        };
        self.voxel_is_solid(voxel)
    }

    fn point_to_voxel(&self, point: Vec3) -> Option<[u32; 3]> {
        let grid = self.grid_bounds();
        if point.cmplt(grid.min).any() || point.cmpge(grid.max).any() {
            return None;
        }
        let mut voxel = [0_u32; 3];
        for axis in 0..3 {
            let mut low = 0_u32;
            let mut high = self.grid_voxel_count[axis];
            while low < high {
                let middle = low + (high - low) / 2;
                if self.voxel_boundary(axis, middle) <= point[axis] {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            voxel[axis] = low.saturating_sub(1);
        }
        Some(voxel)
    }

    fn voxel_is_solid(&self, voxel: [u32; 3]) -> Result<bool, CharacterCollisionQueryError> {
        let tile = voxel.map(|coordinate| coordinate / MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        let local = voxel.map(|coordinate| coordinate % MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        match self.tile_state(tile)? {
            TileState::Empty => Ok(false),
            TileState::Solid => Ok(true),
            TileState::Missing => Err(CharacterCollisionQueryError::Unavailable),
            TileState::Mixed(page) => Ok(local_svo_voxel_is_solid(page, local)),
        }
    }

    fn tile_state(&self, coordinate: [u32; 3]) -> Result<&TileState, CharacterCollisionQueryError> {
        let min = self.tile_bounds.min().as_array();
        dense_tile_index(min, self.tile_dimensions, coordinate)
            .and_then(|index| self.tiles.get(index))
            .ok_or(CharacterCollisionQueryError::Unavailable)
    }

    /// Finds the first solid region along a render-local ray.
    ///
    /// The ray walks tiles rather than materializing voxels. Empty tiles are
    /// skipped in one step; Mixed tiles are traversed directly from their
    /// validated local SVO. Reaching the global grid boundary is a solid hit.
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<MythCollisionRayHit>, CharacterCollisionQueryError> {
        self.reset_svo_traversal_probe();
        self.begin_query()?;
        let result = self.raycast_unchecked(origin, direction, max_distance);
        self.finish_query(result)
    }

    fn raycast_unchecked(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<MythCollisionRayHit>, CharacterCollisionQueryError> {
        if !origin.is_finite()
            || !direction.is_finite()
            || !max_distance.is_finite()
            || max_distance < 0.0
        {
            return Err(CharacterCollisionQueryError::InvalidInput);
        }
        let direction =
            stable_normalize(direction).ok_or(CharacterCollisionQueryError::InvalidInput)?;
        let Some(voxel) = self.point_to_voxel(origin) else {
            return Ok(Some(MythCollisionRayHit {
                position: origin,
                distance: 0.0,
            }));
        };
        let grid = self.grid_bounds();
        let (_, grid_exit) = ray_box_interval(origin, direction, grid, f32::INFINITY)
            .ok_or(CharacterCollisionQueryError::InvalidInput)?;
        let limit = max_distance.min(grid_exit);
        let mut tile = voxel.map(|coordinate| coordinate / MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        let mut step = [0_i32; 3];
        let mut next_boundary = [f32::INFINITY; 3];
        for axis in 0..3 {
            if direction[axis] > 0.0 {
                step[axis] = 1;
                let plane = self.tile_boundary(axis, tile[axis] + 1);
                next_boundary[axis] = ((plane - origin[axis]) / direction[axis]).max(0.0);
            } else if direction[axis] < 0.0 {
                step[axis] = -1;
                let plane = self.tile_boundary(axis, tile[axis]);
                next_boundary[axis] = ((plane - origin[axis]) / direction[axis]).max(0.0);
            }
        }

        // A 3-D DDA never revisits a tile. One extra iteration covers the
        // global boundary after the last in-grid tile.
        for _ in 0..=self.tiles.len() {
            let state = self.tile_state(tile)?;
            let tile_exit = next_boundary[0].min(next_boundary[1]).min(next_boundary[2]);
            let segment_limit = tile_exit.min(limit);
            if let Some(distance) =
                self.raycast_tile(state, tile, origin, direction, segment_limit)?
            {
                return Ok(Some(MythCollisionRayHit {
                    position: origin + direction * distance,
                    distance,
                }));
            }
            // A closed-distance cast includes a tile-boundary event exactly at
            // `limit`. Process its supercover neighbors (and the diagonal tile
            // on the next iteration) before returning. Only a strictly later
            // crossing is outside the requested segment.
            if tile_exit > limit {
                return if grid_exit <= max_distance {
                    Ok(Some(MythCollisionRayHit {
                        position: origin + direction * grid_exit,
                        distance: grid_exit,
                    }))
                } else {
                    Ok(None)
                };
            }

            // Only bit-identical crossing parameters are one topological
            // edge/corner event. An epsilon tie can advance a later axis too
            // early and skip a thin, edge-adjacent Solid or Missing tile.
            // For an exact tie, conservatively supercover every proper subset
            // of crossed axes before entering the diagonal tile. This makes a
            // corner-adjacent Missing tile unavailable instead of bypassing
            // its proof obligation.
            let mut crossing_mask = 0_u8;
            for (axis, boundary) in next_boundary.iter().copied().enumerate() {
                // Exact equality is intentional: `tile_exit` is selected from
                // these same stored parameters, not recomputed geometry.
                #[allow(clippy::float_cmp)]
                if boundary == tile_exit {
                    crossing_mask |= 1 << axis;
                }
            }
            for subset in 1_u8..8 {
                if subset & !crossing_mask != 0 || subset == crossing_mask {
                    continue;
                }
                let Some(candidate) = stepped_tile(tile, step, subset, self.tile_count) else {
                    return Ok(Some(MythCollisionRayHit {
                        position: origin + direction * tile_exit,
                        distance: tile_exit,
                    }));
                };
                match self.tile_state(candidate)? {
                    TileState::Empty => {}
                    TileState::Missing => return Err(CharacterCollisionQueryError::Unavailable),
                    TileState::Solid => {
                        return Ok(Some(MythCollisionRayHit {
                            position: origin + direction * tile_exit,
                            distance: tile_exit,
                        }));
                    }
                    TileState::Mixed(page) => {
                        let event = origin + direction * tile_exit;
                        let mut touched = false;
                        self.for_each_local_svo_region(
                            candidate,
                            page,
                            |node_region| point_in_closed_box(event, node_region),
                            |region| touched |= point_in_closed_box(event, region),
                        );
                        if touched {
                            return Ok(Some(MythCollisionRayHit {
                                position: event,
                                distance: tile_exit,
                            }));
                        }
                    }
                }
            }
            for axis in 0..3 {
                if crossing_mask & (1 << axis) != 0 {
                    let next = i64::from(tile[axis]) + i64::from(step[axis]);
                    if next < 0 || next >= i64::from(self.tile_count[axis]) {
                        return if grid_exit <= max_distance {
                            Ok(Some(MythCollisionRayHit {
                                position: origin + direction * grid_exit,
                                distance: grid_exit,
                            }))
                        } else {
                            Ok(None)
                        };
                    }
                    tile[axis] = next as u32;
                    let boundary_tile = if step[axis] > 0 {
                        tile[axis] + 1
                    } else {
                        tile[axis]
                    };
                    let plane = self.tile_boundary(axis, boundary_tile);
                    next_boundary[axis] = (plane - origin[axis]) / direction[axis];
                }
            }
        }
        Err(CharacterCollisionQueryError::Unavailable)
    }

    fn raycast_tile(
        &self,
        state: &TileState,
        tile: [u32; 3],
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, CharacterCollisionQueryError> {
        match state {
            TileState::Empty => Ok(None),
            TileState::Missing => Err(CharacterCollisionQueryError::Unavailable),
            TileState::Solid => {
                Ok(
                    ray_box_interval(origin, direction, self.tile_region(tile), max_distance)
                        .map(|interval| interval.0),
                )
            }
            TileState::Mixed(page) => {
                let mut nearest = None;
                self.for_each_local_svo_region(
                    tile,
                    page,
                    |node_region| {
                        ray_box_interval(origin, direction, node_region, max_distance).is_some()
                    },
                    |region| {
                        if let Some((near, _)) =
                            ray_box_interval(origin, direction, region, max_distance)
                            && nearest.is_none_or(|current| near < current)
                        {
                            nearest = Some(near);
                        }
                    },
                );
                Ok(nearest)
            }
        }
    }

    fn grid_bounds(&self) -> Aabb {
        Aabb {
            min: self.origin,
            max: Vec3::new(
                self.voxel_boundary(0, self.grid_voxel_count[0]),
                self.voxel_boundary(1, self.grid_voxel_count[1]),
                self.voxel_boundary(2, self.grid_voxel_count[2]),
            ),
        }
    }

    fn tile_region(&self, tile: [u32; 3]) -> Aabb {
        let voxel_min = tile.map(|value| value * MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        let voxel_max = voxel_min.map(|value| value + MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        self.voxel_region(voxel_min, voxel_max)
    }

    fn voxel_region(&self, voxel_min: [u32; 3], voxel_max: [u32; 3]) -> Aabb {
        Aabb {
            min: Vec3::new(
                self.voxel_boundary(0, voxel_min[0]),
                self.voxel_boundary(1, voxel_min[1]),
                self.voxel_boundary(2, voxel_min[2]),
            ),
            max: Vec3::new(
                self.voxel_boundary(0, voxel_max[0]),
                self.voxel_boundary(1, voxel_max[1]),
                self.voxel_boundary(2, voxel_max[2]),
            ),
        }
    }

    fn for_each_local_svo_region(
        &self,
        tile: [u32; 3],
        page: &LocalSvoTile,
        mut node_may_contribute: impl FnMut(Aabb) -> bool,
        mut visit: impl FnMut(Aabb),
    ) {
        let tile_voxel_min = tile.map(|value| value * MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        let mut stack = [SvoFrame::EMPTY; LOCAL_SVO_STACK_CAPACITY];
        let mut stack_len = 1usize;
        stack[0] = SvoFrame {
            node_index: 0,
            depth: 0,
            block_min: [0; 3],
        };
        while stack_len != 0 {
            stack_len -= 1;
            let frame = stack[stack_len];
            let region = self.local_svo_frame_region(tile_voxel_min, frame);
            self.record_svo_node_test();
            if !node_may_contribute(region) {
                self.record_svo_node_pruned();
                continue;
            }
            let word = page.nodes()[frame.node_index];
            if word == LOCAL_SVO_SOLID_WORD {
                self.record_svo_region_emitted();
                visit(region);
                continue;
            }
            let child_mask = (word >> 24) as u8;
            if child_mask == 0 {
                let leaf_index = (word & LOCAL_SVO_FIELD_MASK) as usize;
                let mut occupancy = page.mixed_leaves()[leaf_index];
                while occupancy != 0 {
                    let bit = occupancy.trailing_zeros();
                    occupancy &= occupancy - 1;
                    let voxel_min = [
                        tile_voxel_min[0] + frame.block_min[0] * 4 + (bit & 3),
                        tile_voxel_min[1] + frame.block_min[1] * 4 + ((bit >> 2) & 3),
                        tile_voxel_min[2] + frame.block_min[2] * 4 + ((bit >> 4) & 3),
                    ];
                    self.record_svo_region_emitted();
                    visit(self.voxel_region(voxel_min, voxel_min.map(|value| value + 1)));
                }
                continue;
            }
            let child_depth = frame.depth + 1;
            let child_span = 1_u32 << (LOCAL_SVO_DEPTH - child_depth);
            let first_child = (word & LOCAL_SVO_FIELD_MASK) as usize;
            for octant in (0_u8..8).rev() {
                let bit = 1_u8 << octant;
                if child_mask & bit == 0 {
                    continue;
                }
                let rank = (child_mask & bit.wrapping_sub(1)).count_ones() as usize;
                debug_assert!(stack_len < stack.len());
                stack[stack_len] = SvoFrame {
                    node_index: first_child + rank,
                    depth: child_depth,
                    block_min: [
                        frame.block_min[0] + u32::from(octant & 1) * child_span,
                        frame.block_min[1] + u32::from((octant >> 1) & 1) * child_span,
                        frame.block_min[2] + u32::from((octant >> 2) & 1) * child_span,
                    ],
                };
                stack_len += 1;
            }
        }
    }

    fn local_svo_frame_region(&self, tile_voxel_min: [u32; 3], frame: SvoFrame) -> Aabb {
        let block_span = 1_u32 << (LOCAL_SVO_DEPTH - frame.depth);
        let voxel_min =
            std::array::from_fn(|axis| tile_voxel_min[axis] + frame.block_min[axis] * 4);
        let voxel_max = voxel_min.map(|value| value + block_span * 4);
        self.voxel_region(voxel_min, voxel_max)
    }

    fn scan_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.reset_svo_traversal_probe();
        let extent = capsule.validate(center, None)?;
        self.begin_query()?;
        let result = self.scan_capsule_overlap_unchecked(center, capsule, extent);
        self.finish_query(result)
    }

    fn scan_capsule_overlap_unchecked(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        extent: Vec3,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        let grid = self.grid_bounds();
        let grid_extent = grid.max - grid.min;
        if (0..3).any(|axis| 2.0 * f64::from(extent[axis]) > f64::from(grid_extent[axis])) {
            return Err(CharacterCollisionQueryError::Unresolvable);
        }
        let closed =
            CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, Vec3::ZERO)?;
        let query_bounds = Aabb {
            min: closed.min(),
            max: closed.max(),
        };
        // Even when the known outside-grid boundary supplies a separation,
        // every in-grid tile touched by the shape remains part of the proof.
        self.ensure_tiles_available(query_bounds)?;
        let slop = capsule_separation_slop(center, extent, self.voxel_size);
        if let Some(boundary) = boundary_penetration(center, extent, grid) {
            let translation = add_separation_slop(center, extent, boundary, grid, slop);
            let normal =
                stable_normalize(translation).ok_or(CharacterCollisionQueryError::Unresolvable)?;
            return Ok(Some(CapsuleOverlap {
                translation,
                normal,
            }));
        }

        let mut deepest = None;
        let mut intersects_solid = false;
        let mut unresolvable = false;
        self.for_each_tile_in_aabb(query_bounds, false, |state, tile| {
            match state {
                TileState::Empty => {}
                TileState::Missing => return Err(CharacterCollisionQueryError::Unavailable),
                TileState::Solid => {
                    let region = self.tile_region(tile);
                    if vertical_capsule_aabb_overlaps(center, capsule, region) {
                        intersects_solid = true;
                        match vertical_capsule_aabb_penetration(center, capsule, region, grid) {
                            Some(candidate) => keep_deepest(&mut deepest, candidate),
                            None => unresolvable = true,
                        }
                    }
                }
                TileState::Mixed(page) => {
                    self.for_each_local_svo_region(
                        tile,
                        page,
                        |node_region| {
                            boxes_overlap(query_bounds, node_region)
                                && vertical_capsule_aabb_overlaps(center, capsule, node_region)
                        },
                        |region| {
                            if !boxes_overlap(query_bounds, region)
                                || !vertical_capsule_aabb_overlaps(center, capsule, region)
                            {
                                return;
                            }
                            intersects_solid = true;
                            match vertical_capsule_aabb_penetration(center, capsule, region, grid) {
                                Some(candidate) => keep_deepest(&mut deepest, candidate),
                                None => unresolvable = true,
                            }
                        },
                    );
                }
            }
            Ok(())
        })?;
        if unresolvable {
            return Err(CharacterCollisionQueryError::Unresolvable);
        }
        match deepest {
            Some(translation) => {
                let translation = add_separation_slop(center, extent, translation, grid, slop);
                let normal = stable_normalize(translation)
                    .ok_or(CharacterCollisionQueryError::Unresolvable)?;
                Ok(Some(CapsuleOverlap {
                    translation,
                    normal,
                }))
            }
            None if intersects_solid => Err(CharacterCollisionQueryError::Unresolvable),
            None => Ok(None),
        }
    }

    fn cast_capsule(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.reset_svo_traversal_probe();
        let extent = capsule.validate(center, Some(displacement))?;
        self.begin_query()?;
        let result = self.cast_capsule_unchecked(center, capsule, extent, displacement);
        self.finish_query(result)
    }

    fn cast_capsule_unchecked(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        extent: Vec3,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        if self
            .scan_capsule_overlap_unchecked(center, capsule, extent)?
            .is_some()
        {
            return Err(CharacterCollisionQueryError::InitialOverlap);
        }
        let distance = displacement_length(displacement)?;
        if distance == 0.0 {
            return Ok(None);
        }
        let grid = self.grid_bounds();
        let mut best = cast_against_grid_boundary(center, extent, displacement, grid, distance);
        let closed =
            CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, displacement)?;
        let swept_bounds = Aabb {
            min: closed.min(),
            max: closed.max(),
        };
        self.for_each_tile_in_aabb(swept_bounds, true, |state, tile| {
            match state {
                TileState::Empty => {}
                TileState::Missing => return Err(CharacterCollisionQueryError::Unavailable),
                TileState::Solid => {
                    if let Some((fraction, normal)) = sweep_vertical_capsule_aabb(
                        center,
                        capsule,
                        displacement,
                        self.tile_region(tile),
                    ) {
                        keep_first_cast_hit(
                            &mut best,
                            CapsuleCastHit {
                                fraction,
                                distance: distance * fraction,
                                center: center + displacement * fraction,
                                normal,
                            },
                            displacement,
                        );
                    }
                }
                TileState::Mixed(page) => {
                    self.for_each_local_svo_region(
                        tile,
                        page,
                        |node_region| boxes_touch_or_overlap(swept_bounds, node_region),
                        |region| {
                            if !boxes_touch_or_overlap(swept_bounds, region) {
                                return;
                            }
                            if let Some((fraction, normal)) =
                                sweep_vertical_capsule_aabb(center, capsule, displacement, region)
                            {
                                keep_first_cast_hit(
                                    &mut best,
                                    CapsuleCastHit {
                                        fraction,
                                        distance: distance * fraction,
                                        center: center + displacement * fraction,
                                        normal,
                                    },
                                    displacement,
                                );
                            }
                        },
                    );
                }
            }
            Ok(())
        })?;
        Ok(best)
    }

    fn for_each_tile_in_aabb(
        &self,
        bounds: Aabb,
        include_touching: bool,
        mut visit: impl FnMut(&TileState, [u32; 3]) -> Result<(), CharacterCollisionQueryError>,
    ) -> Result<(), CharacterCollisionQueryError> {
        let Some((tile_min, tile_max)) = tile_span_for_aabb(
            self.origin,
            self.voxel_size,
            self.grid_voxel_count,
            self.tile_count,
            bounds,
            include_touching,
        ) else {
            return Ok(());
        };
        for z in tile_min[2]..=tile_max[2] {
            for y in tile_min[1]..=tile_max[1] {
                for x in tile_min[0]..=tile_max[0] {
                    let tile = [x, y, z];
                    visit(self.tile_state(tile)?, tile)?;
                }
            }
        }
        Ok(())
    }

    fn tile_boundary(&self, axis: usize, tile: u32) -> f32 {
        self.voxel_boundary(axis, tile * MYTH_COLLISION_TILE_VOXELS_PER_AXIS)
    }

    fn voxel_boundary(&self, axis: usize, voxel: u32) -> f32 {
        self.origin[axis] + voxel as f32 * self.voxel_size
    }

    fn ensure_tiles_available(&self, bounds: Aabb) -> Result<(), CharacterCollisionQueryError> {
        self.for_each_tile_in_aabb(bounds, false, |state, _| match state {
            TileState::Missing => Err(CharacterCollisionQueryError::Unavailable),
            _ => Ok(()),
        })
    }

    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            clippy::unused_self,
            reason = "Per-snapshot traversal instrumentation is test-only"
        )
    )]
    fn reset_svo_traversal_probe(&self) {
        #[cfg(test)]
        self.svo_traversal_probe.reset();
    }

    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            clippy::unused_self,
            reason = "Per-snapshot traversal instrumentation is test-only"
        )
    )]
    fn record_svo_node_test(&self) {
        #[cfg(test)]
        self.svo_traversal_probe
            .node_tests
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            clippy::unused_self,
            reason = "Per-snapshot traversal instrumentation is test-only"
        )
    )]
    fn record_svo_node_pruned(&self) {
        #[cfg(test)]
        self.svo_traversal_probe
            .pruned_nodes
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            clippy::unused_self,
            reason = "Per-snapshot traversal instrumentation is test-only"
        )
    )]
    fn record_svo_region_emitted(&self) {
        #[cfg(test)]
        self.svo_traversal_probe
            .emitted_regions
            .fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn svo_traversal_counts(&self) -> SvoTraversalCounts {
        self.svo_traversal_probe.counts()
    }
}

impl CharacterCollisionQuery for MythCollisionSnapshot {
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        self.scan_capsule_overlap(center, capsule)
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        self.cast_capsule(center, capsule, displacement)
    }

    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, None)?;
        self.scan_capsule_overlap(center, capsule.into())
    }

    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        displacement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, CharacterCollisionQueryError> {
        validate_capsule_query(center, capsule, Some(displacement))?;
        self.cast_capsule(center, capsule.into(), displacement)
    }
}

fn tile_span_for_aabb(
    origin: Vec3,
    voxel_size: f32,
    grid_voxel_count: [u32; 3],
    tile_count: [u32; 3],
    bounds: Aabb,
    include_touching: bool,
) -> Option<([u32; 3], [u32; 3])> {
    let grid = Aabb {
        min: origin,
        max: Vec3::new(
            lattice_voxel_boundary(origin, voxel_size, 0, grid_voxel_count[0]),
            lattice_voxel_boundary(origin, voxel_size, 1, grid_voxel_count[1]),
            lattice_voxel_boundary(origin, voxel_size, 2, grid_voxel_count[2]),
        ),
    };
    let clipped = Aabb {
        min: bounds.min.max(grid.min),
        max: bounds.max.min(grid.max),
    };
    if !clipped.min.cmplt(clipped.max).all() {
        return None;
    }
    let min_sample = if include_touching {
        Vec3::new(
            previous_f32(clipped.min.x),
            previous_f32(clipped.min.y),
            previous_f32(clipped.min.z),
        )
        .max(grid.min)
    } else {
        clipped.min
    };
    let max_sample = if include_touching {
        clipped.max
    } else {
        Vec3::new(
            previous_f32(clipped.max.x),
            previous_f32(clipped.max.y),
            previous_f32(clipped.max.z),
        )
    };
    let tile_min = std::array::from_fn(|axis| {
        lattice_tile_for_coordinate(origin, voxel_size, tile_count, axis, min_sample[axis])
    });
    let tile_max = std::array::from_fn(|axis| {
        lattice_tile_for_coordinate(origin, voxel_size, tile_count, axis, max_sample[axis])
    });
    Some((tile_min, tile_max))
}

fn lattice_tile_for_coordinate(
    origin: Vec3,
    voxel_size: f32,
    tile_count: [u32; 3],
    axis: usize,
    coordinate: f32,
) -> u32 {
    // Binary search the exact same f32 boundary function used by queries.
    // Division by `(voxel_size * 64)` is not equivalent at distant non-unit
    // seams and can skip a genuinely intersected tile.
    let mut low = 0_u32;
    let mut high = tile_count[axis];
    while low < high {
        let middle = low + (high - low) / 2;
        let voxel = middle.saturating_mul(MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
        let boundary = lattice_voxel_boundary(origin, voxel_size, axis, voxel);
        if boundary <= coordinate {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low.saturating_sub(1).min(tile_count[axis] - 1)
}

fn lattice_voxel_boundary(origin: Vec3, voxel_size: f32, axis: usize, voxel: u32) -> f32 {
    origin[axis] + voxel as f32 * voxel_size
}

#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct SvoFrame {
    node_index: usize,
    depth: u8,
    block_min: [u32; 3],
}

impl SvoFrame {
    const EMPTY: Self = Self {
        node_index: 0,
        depth: 0,
        block_min: [0; 3],
    };
}

fn tile_volume(dimensions: [u32; 3]) -> Option<u64> {
    u64::from(dimensions[0])
        .checked_mul(u64::from(dimensions[1]))?
        .checked_mul(u64::from(dimensions[2]))
}

fn validate_publication_identity(
    index_digest: MythCollisionDigest,
    closure_digest: MythCollisionDigest,
    source_generation: &MythCollisionSourceGeneration,
    load_token: &MythCollisionLoadToken,
) -> Result<(), MythCollisionSnapshotError> {
    if closure_digest != index_digest
        || source_generation.trusted_index_digest != index_digest
        || load_token.trusted_index_digest != index_digest
        || !Arc::ptr_eq(&source_generation.current, &load_token.source)
    {
        return Err(MythCollisionSnapshotError::SourceIdentityMismatch);
    }
    if source_generation.current() != load_token.generation {
        return Err(MythCollisionSnapshotError::StaleGeneration);
    }
    Ok(())
}

fn validate_shared_resident_page_budget(
    pages: &[Arc<MythCollisionLocalSvoPage>],
) -> Result<(), MythCollisionSnapshotError> {
    let decoded_bytes = pages.iter().try_fold(0_u64, |total, page| {
        total.checked_add(u64::from(page.descriptor().decoded_byte_length()))
    });
    validate_resident_page_claims(pages.len(), decoded_bytes)
}

fn validate_resident_page_budget(
    pages: &[MythCollisionLocalSvoPage],
) -> Result<(), MythCollisionSnapshotError> {
    let decoded_bytes = pages.iter().try_fold(0_u64, |total, page| {
        total.checked_add(u64::from(page.descriptor().decoded_byte_length()))
    });
    validate_resident_page_claims(pages.len(), decoded_bytes)
}

fn validate_query_lattice(
    origin: [f32; 3],
    voxel_size: f32,
    grid_voxel_count: [u32; 3],
) -> Result<(), MythCollisionSnapshotError> {
    if !voxel_size.is_finite() || voxel_size <= 0.0 || origin.iter().any(|value| !value.is_finite())
    {
        return Err(MythCollisionSnapshotError::UnrepresentableLattice);
    }
    for axis in 0..3 {
        let grid_max = origin[axis] + grid_voxel_count[axis] as f32 * voxel_size;
        let first = origin[axis] + voxel_size;
        let last_before =
            origin[axis] + grid_voxel_count[axis].saturating_sub(1) as f32 * voxel_size;
        let coordinate_scale = origin[axis]
            .abs()
            .max(grid_max.abs())
            .max((grid_voxel_count[axis] as f32 * voxel_size).abs());
        // Four ULPs at the worst coordinate/product scale are a conservative
        // sufficient condition that every f32 multiply-add boundary remains
        // strictly increasing. This avoids a multi-million-boundary scan at
        // publication and rejects lattices whose voxels collapse in f32.
        if !grid_max.is_finite()
            || !first.is_finite()
            || !last_before.is_finite()
            || first <= origin[axis]
            || grid_max <= last_before
            || voxel_size <= 4.0 * f32_ulp(coordinate_scale)
        {
            return Err(MythCollisionSnapshotError::UnrepresentableLattice);
        }
    }
    Ok(())
}

fn validate_resident_page_claims(
    page_count: usize,
    decoded_bytes: Option<u64>,
) -> Result<(), MythCollisionSnapshotError> {
    if page_count > MYTH_COLLISION_MAX_SNAPSHOT_PAGES {
        return Err(MythCollisionSnapshotError::TooManyResidentPages);
    }
    if decoded_bytes.is_none_or(|bytes| bytes > MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES) {
        return Err(MythCollisionSnapshotError::ResidentPageBudgetExceeded);
    }
    Ok(())
}

fn dense_tile_index(min: [u32; 3], dimensions: [u32; 3], coordinate: [u32; 3]) -> Option<usize> {
    let relative = [
        coordinate[0].checked_sub(min[0])?,
        coordinate[1].checked_sub(min[1])?,
        coordinate[2].checked_sub(min[2])?,
    ];
    if (0..3).any(|axis| relative[axis] >= dimensions[axis]) {
        return None;
    }
    let index = u64::from(relative[2])
        .checked_mul(u64::from(dimensions[1]))?
        .checked_add(u64::from(relative[1]))?
        .checked_mul(u64::from(dimensions[0]))?
        .checked_add(u64::from(relative[0]))?;
    usize::try_from(index).ok()
}

fn stepped_tile(
    tile: [u32; 3],
    step: [i32; 3],
    axes: u8,
    tile_count: [u32; 3],
) -> Option<[u32; 3]> {
    let mut candidate = tile;
    for axis in 0..3 {
        if axes & (1 << axis) == 0 {
            continue;
        }
        let value = i64::from(candidate[axis]) + i64::from(step[axis]);
        if value < 0 || value >= i64::from(tile_count[axis]) {
            return None;
        }
        candidate[axis] = value as u32;
    }
    Some(candidate)
}

fn local_svo_voxel_is_solid(page: &LocalSvoTile, voxel: [u32; 3]) -> bool {
    let block = voxel.map(|coordinate| coordinate / 4);
    let mut node_index = 0usize;
    for depth in 0..=LOCAL_SVO_DEPTH {
        let word = page.nodes()[node_index];
        if word == LOCAL_SVO_SOLID_WORD {
            return true;
        }
        let child_mask = (word >> 24) as u8;
        if child_mask == 0 {
            let leaf_index = (word & LOCAL_SVO_FIELD_MASK) as usize;
            let bit = (voxel[0] & 3) | ((voxel[1] & 3) << 2) | ((voxel[2] & 3) << 4);
            return page.mixed_leaves()[leaf_index] & (1_u64 << bit) != 0;
        }
        debug_assert!(depth < LOCAL_SVO_DEPTH);
        let shift = u32::from(LOCAL_SVO_DEPTH - depth - 1);
        let octant = ((block[0] >> shift) & 1)
            | (((block[1] >> shift) & 1) << 1)
            | (((block[2] >> shift) & 1) << 2);
        let octant_bit = 1_u8 << octant;
        if child_mask & octant_bit == 0 {
            return false;
        }
        let earlier = child_mask & octant_bit.wrapping_sub(1);
        node_index = (word & LOCAL_SVO_FIELD_MASK) as usize + earlier.count_ones() as usize;
    }
    false
}

fn previous_f32(value: f32) -> f32 {
    if value.is_nan() || value == f32::NEG_INFINITY {
        value
    } else if value == 0.0 {
        -f32::from_bits(1)
    } else if value > 0.0 {
        f32::from_bits(value.to_bits() - 1)
    } else {
        f32::from_bits(value.to_bits() + 1)
    }
}

fn f32_ulp(value: f32) -> f32 {
    if !value.is_finite() {
        return f32::INFINITY;
    }
    let magnitude = value.abs();
    if magnitude.to_bits() == f32::MAX.to_bits() {
        magnitude - f32::from_bits(magnitude.to_bits() - 1)
    } else {
        f32::from_bits(magnitude.to_bits() + 1) - magnitude
    }
}

fn validate_capsule_query(
    center: Vec3,
    capsule: VerticalCapsule,
    displacement: Option<Vec3>,
) -> Result<Vec3, CharacterCollisionQueryError> {
    if !center.is_finite()
        || !capsule.radius.is_finite()
        || capsule.radius <= 0.0
        || !capsule.half_height.is_finite()
        || capsule.half_height < 0.0
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let vertical_extent = capsule.radius + capsule.half_height;
    if !vertical_extent.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let extent = Vec3::new(capsule.radius, vertical_extent, capsule.radius);
    if !(center - extent).is_finite() || !(center + extent).is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    if let Some(displacement) = displacement
        && (!displacement.is_finite()
            || !(center + displacement).is_finite()
            || displacement_length(displacement).is_err())
    {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(extent)
}

fn displacement_length(displacement: Vec3) -> Result<f32, CharacterCollisionQueryError> {
    if !displacement.is_finite() {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    let length = vec3_length_squared_f64(displacement).sqrt();
    if !length.is_finite() || length > f64::from(f32::MAX) {
        return Err(CharacterCollisionQueryError::InvalidInput);
    }
    Ok(length as f32)
}

fn capsule_separation_slop(center: Vec3, extent: Vec3, voxel_size: f32) -> f32 {
    let coordinate_scale = (center - extent)
        .abs()
        .max((center + extent).abs())
        .max_element();
    let local_scale = extent.max_element().max(voxel_size);
    (4.0 * f32_ulp(coordinate_scale)).max(8.0 * f32::EPSILON * local_scale)
}

fn boundary_penetration(center: Vec3, extent: Vec3, bounds: Aabb) -> Option<Vec3> {
    let mut deepest = None;
    for (distance, direction) in [
        (bounds.min.x - (center.x - extent.x), Vec3::X),
        ((center.x + extent.x) - bounds.max.x, Vec3::NEG_X),
        (bounds.min.y - (center.y - extent.y), Vec3::Y),
        ((center.y + extent.y) - bounds.max.y, Vec3::NEG_Y),
        (bounds.min.z - (center.z - extent.z), Vec3::Z),
        ((center.z + extent.z) - bounds.max.z, Vec3::NEG_Z),
    ] {
        if distance > 0.0 {
            keep_deepest(&mut deepest, direction * distance);
        }
    }
    deepest
}

fn add_separation_slop(
    center: Vec3,
    extent: Vec3,
    translation: Vec3,
    grid: Aabb,
    slop: f32,
) -> Vec3 {
    let Some(normal) = stable_normalize(translation) else {
        return translation;
    };
    let padded = translation + normal * slop;
    if translation_keeps_shape_in_grid(center, extent, padded, grid) {
        padded
    } else {
        translation
    }
}

fn boxes_overlap(left: Aabb, right: Aabb) -> bool {
    left.min.cmplt(right.max).all() && right.min.cmplt(left.max).all()
}

fn boxes_touch_or_overlap(left: Aabb, right: Aabb) -> bool {
    left.min.cmple(right.max).all() && right.min.cmple(left.max).all()
}

fn point_in_closed_box(point: Vec3, bounds: Aabb) -> bool {
    point.cmpge(bounds.min).all() && point.cmple(bounds.max).all()
}

fn vertical_capsule_aabb_overlaps(center: Vec3, capsule: OrientedCapsule, obstacle: Aabb) -> bool {
    let Some(capsule) = capsule.vertical() else {
        return crate::oriented_capsule::overlaps(center, capsule, obstacle.min, obstacle.max);
    };
    let expanded = Aabb {
        min: Vec3::new(
            obstacle.min.x,
            obstacle.min.y - capsule.half_height,
            obstacle.min.z,
        ),
        max: Vec3::new(
            obstacle.max.x,
            obstacle.max.y + capsule.half_height,
            obstacle.max.z,
        ),
    };
    let closest = center.clamp(expanded.min, expanded.max);
    vec3_length_squared_f64(center - closest)
        < f64::from(capsule.radius) * f64::from(capsule.radius)
}

fn vertical_capsule_aabb_penetration(
    center: Vec3,
    capsule: OrientedCapsule,
    obstacle: Aabb,
    grid: Aabb,
) -> Option<Vec3> {
    let Some(capsule) = capsule.vertical() else {
        return crate::oriented_capsule::penetration(
            center,
            capsule,
            obstacle.min,
            obstacle.max,
            grid.min,
            grid.max,
        );
    };
    let segment_bottom = center.y - capsule.half_height;
    let segment_top = center.y + capsule.half_height;
    let closest_x = center.x.clamp(obstacle.min.x, obstacle.max.x);
    let closest_z = center.z.clamp(obstacle.min.z, obstacle.max.z);
    let delta_y = if segment_top < obstacle.min.y {
        segment_top - obstacle.min.y
    } else if segment_bottom > obstacle.max.y {
        segment_bottom - obstacle.max.y
    } else {
        0.0
    };
    let delta = Vec3::new(center.x - closest_x, delta_y, center.z - closest_z);
    let distance_squared = vec3_length_squared_f64(delta);
    let radius = f64::from(capsule.radius);
    if distance_squared >= radius * radius {
        return None;
    }
    let extent = Vec3::new(
        capsule.radius,
        capsule.radius + capsule.half_height,
        capsule.radius,
    );
    let mut shortest = None;
    if distance_squared > 0.0
        && let Some(direction) = stable_normalize(delta)
    {
        keep_shortest_feasible(
            &mut shortest,
            direction * (radius - distance_squared.sqrt()) as f32,
            center,
            extent,
            grid,
        );
    }
    for candidate in [
        Vec3::NEG_X * (center.x + capsule.radius - obstacle.min.x),
        Vec3::X * (obstacle.max.x - (center.x - capsule.radius)),
        Vec3::NEG_Y * (segment_top + capsule.radius - obstacle.min.y),
        Vec3::Y * (obstacle.max.y - (segment_bottom - capsule.radius)),
        Vec3::NEG_Z * (center.z + capsule.radius - obstacle.min.z),
        Vec3::Z * (obstacle.max.z - (center.z - capsule.radius)),
    ] {
        keep_shortest_feasible(&mut shortest, candidate, center, extent, grid);
    }
    shortest
}

fn keep_deepest(deepest: &mut Option<Vec3>, candidate: Vec3) {
    let length_squared = vec3_length_squared_f64(candidate);
    if candidate.is_finite()
        && length_squared > 0.0
        && deepest.is_none_or(|current| length_squared > vec3_length_squared_f64(current))
    {
        *deepest = Some(candidate);
    }
}

fn keep_shortest_feasible(
    shortest: &mut Option<Vec3>,
    candidate: Vec3,
    center: Vec3,
    extent: Vec3,
    grid: Aabb,
) {
    let length_squared = vec3_length_squared_f64(candidate);
    if !candidate.is_finite()
        || length_squared <= 0.0
        || !translation_keeps_shape_in_grid(center, extent, candidate, grid)
    {
        return;
    }
    if shortest.is_none_or(|current| length_squared < vec3_length_squared_f64(current)) {
        *shortest = Some(candidate);
    }
}

fn translation_keeps_shape_in_grid(
    center: Vec3,
    extent: Vec3,
    translation: Vec3,
    grid: Aabb,
) -> bool {
    let moved = center + translation;
    (moved - extent).cmpge(grid.min).all() && (moved + extent).cmple(grid.max).all()
}

fn cast_against_grid_boundary(
    center: Vec3,
    extent: Vec3,
    displacement: Vec3,
    grid: Aabb,
    distance: f32,
) -> Option<CapsuleCastHit> {
    let allowed_min = grid.min + extent;
    let allowed_max = grid.max - extent;
    let mut best = None;
    for axis in 0..3 {
        let component = displacement[axis];
        let (fraction, normal) = if component > 0.0 && center[axis] + component >= allowed_max[axis]
        {
            (
                (allowed_max[axis] - center[axis]) / component,
                -Vec3::AXES[axis],
            )
        } else if component < 0.0 && center[axis] + component <= allowed_min[axis] {
            (
                (allowed_min[axis] - center[axis]) / component,
                Vec3::AXES[axis],
            )
        } else {
            continue;
        };
        let fraction = fraction.clamp(0.0, 1.0);
        keep_first_cast_hit(
            &mut best,
            CapsuleCastHit {
                fraction,
                distance: distance * fraction,
                center: center + displacement * fraction,
                normal,
            },
            displacement,
        );
    }
    best
}

fn keep_first_cast_hit(
    best: &mut Option<CapsuleCastHit>,
    candidate: CapsuleCastHit,
    displacement: Vec3,
) {
    if !candidate.fraction.is_finite()
        || !(0.0..=1.0).contains(&candidate.fraction)
        || !candidate.distance.is_finite()
        || !candidate.center.is_finite()
        || !candidate.normal.is_finite()
    {
        return;
    }
    let replace = best.is_none_or(|current| {
        const EPSILON: f32 = 8.0 * f32::EPSILON;
        if candidate.fraction < current.fraction - EPSILON {
            return true;
        }
        if (candidate.fraction - current.fraction).abs() > EPSILON {
            return false;
        }
        let candidate_opposition = -vec3_dot_f64(displacement, candidate.normal);
        let current_opposition = -vec3_dot_f64(displacement, current.normal);
        if (candidate_opposition - current_opposition).abs() > f64::from(f32::EPSILON) {
            return candidate_opposition > current_opposition;
        }
        for axis in [1, 0, 2] {
            match candidate.normal[axis].total_cmp(&current.normal[axis]) {
                std::cmp::Ordering::Greater => return true,
                std::cmp::Ordering::Less => return false,
                std::cmp::Ordering::Equal => {}
            }
        }
        false
    });
    if replace {
        *best = Some(candidate);
    }
}

fn sweep_vertical_capsule_aabb(
    center: Vec3,
    capsule: OrientedCapsule,
    displacement: Vec3,
    obstacle: Aabb,
) -> Option<(f32, Vec3)> {
    let Some(capsule) = capsule.vertical() else {
        return crate::oriented_capsule::cast(
            center,
            capsule,
            displacement,
            obstacle.min,
            obstacle.max,
        );
    };
    let expanded = Aabb {
        min: Vec3::new(
            obstacle.min.x,
            obstacle.min.y - capsule.half_height,
            obstacle.min.z,
        ),
        max: Vec3::new(
            obstacle.max.x,
            obstacle.max.y + capsule.half_height,
            obstacle.max.z,
        ),
    };
    let mut times = [0.0_f64; 8];
    times[1] = 1.0;
    let mut count = 2usize;
    for axis in 0..3 {
        let velocity = f64::from(displacement[axis]);
        if velocity == 0.0 {
            continue;
        }
        for plane in [expanded.min[axis], expanded.max[axis]] {
            let time = (f64::from(plane) - f64::from(center[axis])) / velocity;
            if time > 0.0 && time < 1.0 {
                times[count] = time;
                count += 1;
            }
        }
    }
    times[..count].sort_by(f64::total_cmp);
    let mut unique = 1usize;
    for index in 1..count {
        if times[index] - times[unique - 1] > f64::EPSILON {
            times[unique] = times[index];
            unique += 1;
        }
    }
    let radius_squared = f64::from(capsule.radius).powi(2);
    for interval in 0..unique - 1 {
        let start = times[interval];
        let end = times[interval + 1];
        let middle = start.midpoint(end);
        let mut quadratic = 0.0;
        let mut linear = 0.0;
        let mut constant = -radius_squared;
        for axis in 0..3 {
            let point = f64::from(center[axis]);
            let velocity = f64::from(displacement[axis]);
            let at_middle = point + velocity * middle;
            let boundary = if at_middle < f64::from(expanded.min[axis]) {
                Some(f64::from(expanded.min[axis]))
            } else if at_middle > f64::from(expanded.max[axis]) {
                Some(f64::from(expanded.max[axis]))
            } else {
                None
            };
            if let Some(boundary) = boundary {
                let offset = point - boundary;
                quadratic += velocity * velocity;
                linear += 2.0 * offset * velocity;
                constant += offset * offset;
            }
        }
        if quadratic == 0.0 {
            continue;
        }
        let discriminant = linear.mul_add(linear, -4.0 * quadratic * constant);
        if discriminant < 0.0 {
            continue;
        }
        let root = discriminant.max(0.0).sqrt();
        for candidate in [
            (-linear - root) / (2.0 * quadratic),
            (-linear + root) / (2.0 * quadratic),
        ] {
            let epsilon = 32.0 * f64::EPSILON;
            if candidate < start - epsilon || candidate > end + epsilon {
                continue;
            }
            let fraction = candidate.clamp(start, end);
            let mut delta = [0.0; 3];
            for axis in 0..3 {
                let coordinate = f64::from(center[axis]) + f64::from(displacement[axis]) * fraction;
                delta[axis] = coordinate
                    - coordinate
                        .clamp(f64::from(expanded.min[axis]), f64::from(expanded.max[axis]));
            }
            let length = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if !length.is_finite() || length <= 0.0 {
                continue;
            }
            let normal = Vec3::new(
                (delta[0] / length) as f32,
                (delta[1] / length) as f32,
                (delta[2] / length) as f32,
            );
            if vec3_dot_f64(displacement, normal) < 0.0 {
                return Some((fraction as f32, normal));
            }
        }
    }
    None
}

fn stable_normalize(direction: Vec3) -> Option<Vec3> {
    let scale = direction.abs().max_element();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let scaled = direction / scale;
    let length = scaled.length();
    (length.is_finite() && length > 0.0).then(|| scaled / length)
}

fn vec3_length_squared_f64(value: Vec3) -> f64 {
    let value = value.as_dvec3();
    value.x * value.x + value.y * value.y + value.z * value.z
}

fn vec3_dot_f64(left: Vec3, right: Vec3) -> f64 {
    let left = left.as_dvec3();
    let right = right.as_dvec3();
    left.x * right.x + left.y * right.y + left.z * right.z
}

fn ray_box_interval(
    origin: Vec3,
    direction: Vec3,
    bounds: Aabb,
    max_distance: f32,
) -> Option<(f32, f32)> {
    let mut near = 0.0_f32;
    let mut far = f32::INFINITY;
    for axis in 0..3 {
        let component = direction[axis];
        if component == 0.0 {
            if origin[axis] < bounds.min[axis] || origin[axis] >= bounds.max[axis] {
                return None;
            }
            continue;
        }
        let inverse = component.recip();
        let mut axis_near = (bounds.min[axis] - origin[axis]) * inverse;
        let mut axis_far = (bounds.max[axis] - origin[axis]) * inverse;
        if axis_near > axis_far {
            std::mem::swap(&mut axis_near, &mut axis_far);
        }
        near = near.max(axis_near);
        far = far.min(axis_far);
        if near >= far {
            return None;
        }
    }
    (near <= max_distance).then_some((near, far))
}

#[cfg(test)]
mod tests {
    use myth_gaussian::collision::packed::{
        MYTH_COLLISION_PACKED_ALIGNMENT, MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES,
        MYTH_COLLISION_PACKED_HEADER_BYTES, MYTH_COLLISION_PACKED_MAGIC,
        MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES, MYTH_COLLISION_PACKED_VERSION,
        decode_myth_collision_local_svo_page, myth_collision_packed_index_digest,
        parse_myth_collision_directory_shard, parse_myth_collision_packed_bootstrap,
        plan_myth_collision_directory_closure, validate_myth_collision_page_closure,
    };
    use myth_gaussian::collision::{
        MythCollisionDirectoryShardId, MythCollisionLimits, MythCollisionPageClosure,
        MythCollisionStreamIndex, MythCollisionTileCoord, MythCollisionVoxelBounds,
    };

    use super::*;

    fn digest(byte: u8) -> MythCollisionDigest {
        MythCollisionDigest::new([byte; 32])
    }

    fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn hex_digest(value: &str) -> [u8; 32] {
        assert_eq!(value.len(), 64);
        std::array::from_fn(|index| {
            u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).unwrap()
        })
    }

    fn authenticated_page_closure_fixture()
    -> (MythCollisionStreamIndex, MythCollisionPageClosure, Vec<u8>) {
        const SOURCE_DIGEST: &str =
            "1111111111111111111111111111111111111111111111111111111111111111";
        const RECIPE_DIGEST: &str =
            "2222222222222222222222222222222222222222222222222222222222222222";
        const PAGE_DIGEST: &str =
            "4e41ad850dbac0d6b5639e19cfee785a342723ccaa36953cb0fc4a36c65c5e74";
        const DIRECTORY_DIGEST: &str =
            "12ca67616608556137a3253a08ec83344023793d552e3103f1afdeb90f1faca7";

        let metadata = format!(
            concat!(
                "{{\"kind\":\"myth.collision-stream\",",
                "\"schemaVersion\":\"0.1\",",
                "\"coordinateSpace\":\"myth-render-local\",",
                "\"lattice\":{{\"origin\":[-12.8,-3.2,-12.8],",
                "\"voxelSize\":0.05,",
                "\"gridVoxelCount\":[512,192,512],",
                "\"leafVoxelsPerAxis\":4,",
                "\"tileBlocksPerAxis\":16,",
                "\"outsideGrid\":\"solid\"}},",
                "\"source\":{{\"kind\":\"myth.gaussian-stream\",",
                "\"indexSha256\":\"{}\",",
                "\"selectionProfile\":",
                "\"all-regions-finest-plus-always-resident-v1\"}},",
                "\"recipeSha256\":\"{}\"}}\n"
            ),
            SOURCE_DIGEST, RECIPE_DIGEST
        )
        .into_bytes();
        assert_eq!(metadata.len(), 516);

        let root_offset = 640_u64;
        let directory_offset = 768_u64;
        let page_offset = 960_u64;
        let file_length = 1_020_u64;
        let mut page = vec![0_u8; 60];
        page[0..8].copy_from_slice(b"MCSLSV01");
        put_u16(&mut page, 8, 1);
        put_u16(&mut page, 10, 32);
        page[12] = 4;
        page[13] = 4;
        page[14] = 4;
        put_u32(&mut page, 16, 5);
        put_u32(&mut page, 20, 1);
        put_u32(&mut page, 32, 0x0100_0001);
        put_u32(&mut page, 36, 0x0100_0002);
        put_u32(&mut page, 40, 0x0100_0003);
        put_u32(&mut page, 44, 0x0100_0004);
        put_u64(&mut page, 52, 1);

        let mut directory = vec![0_u8; 2 * MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES];
        directory[20] = 1;
        let mixed = MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES;
        put_u64(&mut directory, mixed, 1);
        put_u32(&mut directory, mixed + 8, 1);
        directory[mixed + 20] = 2;
        put_u64(&mut directory, mixed + 24, page_offset);
        put_u32(&mut directory, mixed + 32, page.len() as u32);
        put_u32(&mut directory, mixed + 36, page.len() as u32);
        directory[mixed + 40..mixed + 72].copy_from_slice(&hex_digest(PAGE_DIGEST));
        put_u32(&mut directory, mixed + 72, 5);
        put_u32(&mut directory, mixed + 76, 1);

        let mut root = vec![0_u8; MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES];
        put_u64(&mut root, 8, 1);
        put_u64(&mut root, 16, directory_offset);
        put_u64(&mut root, 24, directory.len() as u64);
        put_u64(&mut root, 32, directory.len() as u64);
        put_u32(&mut root, 40, 2);
        put_u16(
            &mut root,
            46,
            MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u16,
        );
        root[48..80].copy_from_slice(&hex_digest(DIRECTORY_DIGEST));

        let mut header = [0_u8; MYTH_COLLISION_PACKED_HEADER_BYTES];
        header[0..8].copy_from_slice(&MYTH_COLLISION_PACKED_MAGIC);
        put_u16(&mut header, 8, MYTH_COLLISION_PACKED_VERSION);
        put_u16(&mut header, 10, MYTH_COLLISION_PACKED_HEADER_BYTES as u16);
        put_u16(
            &mut header,
            12,
            MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u16,
        );
        put_u16(&mut header, 14, MYTH_COLLISION_PACKED_ALIGNMENT as u16);
        put_u32(&mut header, 20, 1);
        put_u64(&mut header, 24, MYTH_COLLISION_PACKED_HEADER_BYTES as u64);
        put_u64(&mut header, 32, metadata.len() as u64);
        put_u64(&mut header, 40, root_offset);
        put_u64(&mut header, 48, root.len() as u64);
        put_u64(&mut header, 56, file_length);
        put_u64(&mut header, 64, 2);
        put_u64(&mut header, 72, 1);

        let limits = MythCollisionLimits::default();
        let index = parse_myth_collision_packed_bootstrap(
            &header,
            &metadata,
            &root,
            file_length,
            myth_collision_packed_index_digest(&header, &metadata, &root),
            &limits,
        )
        .unwrap();
        let shard = parse_myth_collision_directory_shard(
            &index,
            MythCollisionDirectoryShardId::new(0),
            &directory,
            &limits,
        )
        .unwrap();
        let requested = MythCollisionVoxelBounds::new([0, 0, 0], [128, 64, 64]).unwrap();
        let directory_closure =
            plan_myth_collision_directory_closure(&index, requested, &limits).unwrap();
        let page_closure = validate_myth_collision_page_closure(
            &index,
            &directory_closure,
            std::slice::from_ref(&shard),
            &limits,
        )
        .unwrap();
        (index, page_closure, page)
    }

    fn snapshot(
        tiles: Vec<TileState>,
        global_tile_count_x: u32,
    ) -> (MythCollisionSnapshot, MythCollisionSourceGeneration) {
        snapshot_with_lattice(
            tiles,
            [global_tile_count_x, 1, 1],
            [global_tile_count_x, 1, 1],
            Vec3::ZERO,
            1.0,
        )
    }

    fn snapshot_with_lattice(
        tiles: Vec<TileState>,
        dimensions: [u32; 3],
        global_tile_count: [u32; 3],
        origin: Vec3,
        voxel_size: f32,
    ) -> (MythCollisionSnapshot, MythCollisionSourceGeneration) {
        let generation = MythCollisionSourceGeneration::new(digest(1), 7).unwrap();
        let tile_bounds =
            MythCollisionTileBounds::new(MythCollisionTileCoord::new(0, 0, 0).unwrap(), dimensions)
                .unwrap();
        (
            MythCollisionSnapshot {
                origin,
                voxel_size,
                grid_voxel_count: global_tile_count.map(|value| value * 64),
                tile_count: global_tile_count,
                tile_bounds,
                tile_dimensions: dimensions,
                tiles: tiles.into(),
                source_generation: generation.clone(),
                captured_generation: generation.current(),
                svo_traversal_probe: Arc::default(),
            },
            generation,
        )
    }

    fn one_voxel_at_positive_x_edge() -> TileState {
        // Four one-child interior levels select block (15, 0, 0), followed by
        // mixed-leaf bit (3, 0, 0): local voxel (63, 0, 0).
        TileState::Mixed(Arc::new(LocalSvoTile::Fixture {
            nodes: [0x0200_0001, 0x0200_0002, 0x0200_0003, 0x0200_0004, 0].into(),
            mixed_leaves: [1_u64 << 3].into(),
        }))
    }

    fn maximal_branching_local_svo() -> (TileState, usize) {
        // A full depth-four octree has the largest possible topology for one
        // local tile: 1 + 8 + 64 + 512 + 4096 nodes. Every terminal node is a
        // genuinely mixed 4^3 leaf, so none of its ancestors can collapse.
        let node_count = (0..=u32::from(LOCAL_SVO_DEPTH))
            .map(|depth| 8_usize.pow(depth))
            .sum::<usize>();
        let mut nodes = vec![0_u32; node_count];
        let mut level_start = 0usize;
        let mut level_len = 1usize;
        let mut next_level_start = 1usize;
        for _ in 0..LOCAL_SVO_DEPTH {
            for offset in 0..level_len {
                let first_child = next_level_start + offset * 8;
                nodes[level_start + offset] = 0xff00_0000 | u32::try_from(first_child).unwrap();
            }
            level_start = next_level_start;
            level_len *= 8;
            next_level_start += level_len;
        }
        let mut mixed_leaves = vec![0_u64; level_len];
        for (leaf_index, (node, occupancy)) in nodes[level_start..]
            .iter_mut()
            .zip(&mut mixed_leaves)
            .enumerate()
        {
            *node = u32::try_from(leaf_index).unwrap();
            *occupancy = 1;
        }
        (
            TileState::Mixed(Arc::new(LocalSvoTile::Fixture {
                nodes: nodes.into(),
                mixed_leaves: mixed_leaves.into(),
            })),
            node_count,
        )
    }

    #[test]
    fn local_queries_prune_unrelated_subtrees_in_a_maximal_page() {
        let (tile, full_tree_node_count) = maximal_branching_local_svo();
        assert_eq!(full_tree_node_count, 4_681);
        let (snapshot, _) = snapshot(vec![tile], 1);
        let capsule = VerticalCapsule {
            radius: 0.1,
            half_height: 0.1,
        };

        assert!(
            snapshot
                .vertical_capsule_overlap(Vec3::splat(0.5), capsule)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            snapshot.svo_traversal_counts(),
            SvoTraversalCounts {
                node_tests: 33,
                pruned_nodes: 28,
                emitted_regions: 1,
            }
        );

        let ray = snapshot
            .raycast(Vec3::new(1.5, 0.5, 0.5), Vec3::X, 4.0)
            .unwrap()
            .unwrap();
        assert!((ray.distance - 2.5).abs() <= f32::EPSILON);
        assert_eq!(ray.position, Vec3::new(4.0, 0.5, 0.5));
        assert_eq!(
            snapshot.svo_traversal_counts(),
            SvoTraversalCounts {
                node_tests: 33,
                pruned_nodes: 27,
                emitted_regions: 2,
            }
        );

        let cast = snapshot
            .vertical_capsule_cast(Vec3::new(1.5, 0.5, 0.5), capsule, Vec3::new(3.0, 0.0, 0.0))
            .unwrap()
            .unwrap();
        assert!((cast.fraction - 0.8).abs() <= 8.0 * f32::EPSILON);
        assert_eq!(cast.normal, Vec3::NEG_X);
        assert_eq!(
            snapshot.svo_traversal_counts(),
            SvoTraversalCounts {
                // The cast includes its required initial-overlap proof.
                node_tests: 66,
                pruned_nodes: 55,
                emitted_regions: 3,
            }
        );
        assert!(
            usize::try_from(snapshot.svo_traversal_counts().node_tests).unwrap()
                < full_tree_node_count / 64
        );
    }

    #[test]
    fn point_and_ray_query_mixed_local_svo_without_expansion() {
        let (snapshot, _) = snapshot(vec![one_voxel_at_positive_x_edge()], 1);
        assert!(!snapshot.is_solid_at(Vec3::new(62.5, 0.5, 0.5)).unwrap());
        assert!(snapshot.is_solid_at(Vec3::new(63.5, 0.5, 0.5)).unwrap());

        let hit = snapshot
            .raycast(Vec3::new(62.5, 0.5, 0.5), Vec3::X, 2.0)
            .unwrap()
            .unwrap();
        assert!((hit.distance - 0.5).abs() <= f32::EPSILON);
        assert_eq!(hit.position, Vec3::new(63.0, 0.5, 0.5));
    }

    #[test]
    fn rotated_character_query_keeps_world_normals_and_oriented_missing_page_coverage() {
        use crate::TransformedCollision;
        use glam::{Affine3A, Quat};
        let (solid, _) = snapshot(vec![TileState::Empty, TileState::Solid], 2);
        let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.37, -0.52, 0.81);
        let matrix = Affine3A::from_scale_rotation_translation(
            Vec3::splat(1.7),
            rotation,
            Vec3::new(4., -8., 12.),
        );
        let world = TransformedCollision::new(&solid, matrix).unwrap();
        let capsule = VerticalCapsule {
            radius: 0.25,
            half_height: 0.65,
        };
        let local_axis = matrix
            .inverse()
            .transform_vector3(Vec3::Y * capsule.half_height);
        let extent_x = local_axis.x.abs() + capsule.radius / 1.7;
        let center = matrix.transform_point3(Vec3::new(62., 32., 32.));
        let displacement = matrix.transform_vector3(Vec3::X * 3.);
        let hit = world
            .vertical_capsule_cast(center, capsule, displacement)
            .unwrap()
            .unwrap();
        assert!((hit.fraction - (2. - extent_x) / 3.).abs() < 3e-5);
        assert!(hit.normal.abs_diff_eq(rotation * Vec3::NEG_X, 3e-5));
        assert!((hit.distance - displacement.length() * hit.fraction).abs() < 1e-5);
        let overlap_center = center + displacement * (hit.fraction + 0.02);
        let overlap = world
            .vertical_capsule_overlap(overlap_center, capsule)
            .unwrap()
            .unwrap();
        assert!(overlap.normal.dot(rotation * Vec3::NEG_X) > 0.999);
        assert!(
            world
                .vertical_capsule_overlap(overlap_center + overlap.translation, capsule)
                .unwrap()
                .is_none()
        );

        let (missing, generation) = snapshot(vec![TileState::Empty, TileState::Missing], 2);
        // The centre and sphere alone remain in tile 0. Only the sideways
        // capsule segment reaches tile 1, which must still be authenticated.
        let sideways = OrientedCapsule {
            radius: 0.1,
            half_axis: Vec3::new(0.8, 0.3, 0.2),
        };
        assert_eq!(
            missing.oriented_capsule_overlap(Vec3::new(63.3, 32., 32.), sideways),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            missing.oriented_capsule_cast(Vec3::new(62., 32., 32.), sideways, Vec3::X * 1.1),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        generation.invalidate().unwrap();
        assert_eq!(
            missing.oriented_capsule_overlap(Vec3::splat(3.), sideways),
            Err(CharacterCollisionQueryError::Unavailable)
        );
    }

    #[test]
    fn ray_and_capsule_cast_cross_a_tile_seam() {
        let (snapshot, _) = snapshot(vec![TileState::Empty, TileState::Solid], 2);
        assert!(!snapshot.is_solid_at(Vec3::new(63.5, 32.0, 32.0)).unwrap());
        assert!(snapshot.is_solid_at(Vec3::new(64.0, 32.0, 32.0)).unwrap());

        let ray = snapshot
            .raycast(Vec3::new(63.0, 32.0, 32.0), Vec3::X, 2.0)
            .unwrap()
            .unwrap();
        assert!((ray.distance - 1.0).abs() <= f32::EPSILON);

        let endpoint = snapshot
            .raycast(Vec3::new(63.0, 32.0, 32.0), Vec3::X, 1.0)
            .unwrap()
            .unwrap();
        assert!((endpoint.distance - 1.0).abs() <= f32::EPSILON);

        let capsule = VerticalCapsule {
            radius: 0.25,
            half_height: 0.5,
        };
        let hit = snapshot
            .vertical_capsule_cast(
                Vec3::new(63.0, 32.0, 32.0),
                capsule,
                Vec3::new(2.0, 0.0, 0.0),
            )
            .unwrap()
            .unwrap();
        assert!((hit.fraction - 0.375).abs() <= 4.0 * f32::EPSILON);
        assert_eq!(hit.normal, Vec3::NEG_X);
        let endpoint_hit = snapshot
            .vertical_capsule_cast(
                Vec3::new(63.0, 32.0, 32.0),
                capsule,
                Vec3::new(0.75, 0.0, 0.0),
            )
            .unwrap()
            .unwrap();
        assert!((endpoint_hit.fraction - 1.0).abs() <= f32::EPSILON);

        let overlap = snapshot
            .vertical_capsule_overlap(Vec3::new(64.1, 32.0, 32.0), capsule)
            .unwrap()
            .unwrap();
        assert_eq!(overlap.normal, Vec3::NEG_X);
        assert!(overlap.translation.x < -0.35);
    }

    #[test]
    fn near_tie_ray_does_not_skip_the_short_edge_adjacent_tile() {
        let (missing, _) = snapshot(
            vec![
                TileState::Empty,
                TileState::Empty,
                TileState::Missing,
                TileState::Empty,
            ],
            4,
        );
        // Reinterpret the dense four-tile line as a 2x1x2 closure. X crosses
        // first by a very small but real amount, so tile (1,0,0) must be
        // visited before (1,0,1). The old epsilon tie advanced both axes and
        // skipped it.
        let generation = missing.source_generation.clone();
        let tile_bounds =
            MythCollisionTileBounds::new(MythCollisionTileCoord::new(0, 0, 0).unwrap(), [2, 1, 2])
                .unwrap();
        let mut missing = MythCollisionSnapshot {
            grid_voxel_count: [128, 64, 128],
            tile_count: [2, 1, 2],
            tile_bounds,
            tile_dimensions: [2, 1, 2],
            tiles: [
                TileState::Empty,
                TileState::Missing,
                TileState::Empty,
                TileState::Empty,
            ]
            .into(),
            source_generation: generation,
            ..missing
        };
        let direction = Vec3::new(1.0, 0.0, 1.0 - 4.0 * f32::EPSILON);
        assert_eq!(
            missing.raycast(Vec3::new(32.0, 1.0, 32.0), direction, 50.0),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        Arc::make_mut(&mut missing.tiles)[1] = TileState::Solid;
        let hit = missing
            .raycast(Vec3::new(32.0, 1.0, 32.0), direction, 50.0)
            .unwrap()
            .unwrap();
        assert!(hit.distance > 45.0 && hit.distance < 46.0);

        Arc::make_mut(&mut missing.tiles)[1] = TileState::Missing;
        let diagonal = Vec3::new(1.0, 0.0, 1.0);
        let diagonal_seam = Vec3::new(32.0, 0.0, 32.0).length();
        assert_eq!(
            missing.raycast(Vec3::new(32.0, 1.0, 32.0), diagonal, diagonal_seam),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        Arc::make_mut(&mut missing.tiles)[1] = TileState::Solid;
        let corner_hit = missing
            .raycast(Vec3::new(32.0, 1.0, 32.0), diagonal, diagonal_seam)
            .unwrap()
            .unwrap();
        assert!((corner_hit.distance - diagonal_seam).abs() <= 8.0 * f32::EPSILON);
    }

    #[test]
    fn distant_nonunit_capsule_broadphase_uses_actual_tile_boundaries() {
        let mut tiles = vec![TileState::Empty; 534];
        tiles[530] = TileState::Missing;
        let (mut snapshot, _) =
            snapshot_with_lattice(tiles, [534, 1, 1], [534, 1, 1], Vec3::ZERO, 0.1);
        let capsule = VerticalCapsule {
            radius: 2.919_027_3,
            half_height: 0.0,
        };
        let overlapping_center = Vec3::new(3_401.318_8, 3.2, 3.2);
        assert!(overlapping_center.x - capsule.radius < snapshot.tile_boundary(0, 531));
        assert_eq!(
            snapshot.vertical_capsule_overlap(overlapping_center, capsule),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            snapshot.vertical_capsule_cast(
                overlapping_center + Vec3::new(2.0, 0.0, 0.0),
                capsule,
                Vec3::new(-2.0, 0.0, 0.0),
            ),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        Arc::make_mut(&mut snapshot.tiles)[530] = TileState::Solid;
        assert!(
            snapshot
                .vertical_capsule_overlap(overlapping_center, capsule)
                .unwrap()
                .is_some()
        );
        assert!(
            snapshot
                .vertical_capsule_cast(
                    overlapping_center + Vec3::new(2.0, 0.0, 0.0),
                    capsule,
                    Vec3::new(-2.0, 0.0, 0.0),
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn coverage_plan_reuses_closed_exact_tile_seams_and_padding() {
        let (index, _, _) = authenticated_page_closure_fixture();
        let lattice = index.metadata().lattice();
        let origin = Vec3::from_array(lattice.origin());
        let seam = origin.x + MYTH_COLLISION_TILE_VOXELS_PER_AXIS as f32 * lattice.voxel_size();
        let y = origin.y + 1.0;
        let z = origin.z + 1.0;
        let low_to_seam = CharacterCollisionBounds::new(
            Vec3::new(seam - 0.1, y, z),
            Vec3::new(seam, y + 0.1, z + 0.1),
        )
        .unwrap();
        let plan = MythCollisionCoveragePlan::for_closed_local_bounds(&index, low_to_seam, 0)
            .unwrap()
            .unwrap();
        assert_eq!(plan.tile_bounds().min().as_array(), [0, 0, 0]);
        assert_eq!(plan.tile_bounds().max_exclusive(), [2, 1, 1]);
        assert_eq!(plan.voxel_bounds().min(), [0, 0, 0]);
        assert_eq!(plan.voxel_bounds().max_exclusive(), [128, 64, 64]);

        let padded = MythCollisionCoveragePlan::for_closed_local_bounds(&index, low_to_seam, 1)
            .unwrap()
            .unwrap();
        assert_eq!(padded.tile_bounds().min().as_array(), [0, 0, 0]);
        assert_eq!(padded.tile_bounds().max_exclusive(), [3, 2, 2]);
        assert!(padded.covers(plan));
        assert!(!plan.covers(padded));

        let grid_max = origin
            + Vec3::from_array(lattice.grid_voxel_count().map(|count| count as f32))
                * lattice.voxel_size();
        let outside =
            CharacterCollisionBounds::new(grid_max + Vec3::ONE, grid_max + Vec3::splat(2.0))
                .unwrap();
        assert!(
            MythCollisionCoveragePlan::for_closed_local_bounds(&index, outside, 0)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn long_shallow_ray_recomputes_absolute_crossing_parameters() {
        let dimensions = [7, 1, 588];
        let target = 5 + 7 * 587;
        let mut tiles = vec![TileState::Empty; (dimensions[0] * dimensions[2]) as usize];
        tiles[target] = TileState::Missing;
        let (mut snapshot, _) =
            snapshot_with_lattice(tiles, dimensions, dimensions, Vec3::ZERO, 0.1);
        let ray_origin = Vec3::new(0.545_185_74, 3.2, 1.583_622_3);
        let direction = stable_normalize(Vec3::new(0.010_080_075, 0.0, 0.999_949_2)).unwrap();
        let z_crossing = (snapshot.tile_boundary(2, 587) - ray_origin.z) / direction.z;
        let x_crossing = (snapshot.tile_boundary(0, 6) - ray_origin.x) / direction.x;
        assert!(z_crossing < x_crossing);
        let limit = 0.5 * (z_crossing + x_crossing);
        assert_eq!(
            snapshot.raycast(ray_origin, direction, limit),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        Arc::make_mut(&mut snapshot.tiles)[target] = TileState::Solid;
        let hit = snapshot
            .raycast(ray_origin, direction, limit)
            .unwrap()
            .unwrap();
        assert!((hit.distance - z_crossing).abs() <= 0.001);
    }

    #[test]
    fn missing_page_or_tile_is_unavailable_for_every_query_kind() {
        let (missing_page, _) = snapshot(vec![TileState::Empty, TileState::Missing], 2);
        assert_eq!(
            missing_page.is_solid_at(Vec3::new(70.0, 1.0, 1.0)),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            missing_page.raycast(Vec3::new(63.0, 1.0, 1.0), Vec3::X, 4.0),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            missing_page.raycast(Vec3::new(63.0, 1.0, 1.0), Vec3::X, 1.0),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        let capsule = VerticalCapsule {
            radius: 0.25,
            half_height: 0.5,
        };
        assert_eq!(
            missing_page.vertical_capsule_overlap(Vec3::new(70.0, 2.0, 2.0), capsule),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            missing_page.vertical_capsule_cast(
                Vec3::new(63.0, 2.0, 2.0),
                capsule,
                Vec3::new(2.0, 0.0, 0.0),
            ),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            missing_page.vertical_capsule_cast(
                Vec3::new(63.0, 2.0, 2.0),
                capsule,
                Vec3::new(0.75, 0.0, 0.0),
            ),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        let (missing_tile, _) = snapshot(vec![TileState::Empty, TileState::Empty], 3);
        assert_eq!(
            missing_tile.is_solid_at(Vec3::new(130.0, 1.0, 1.0)),
            Err(CharacterCollisionQueryError::Unavailable)
        );
    }

    #[test]
    fn stale_generation_fails_closed_before_and_after_query_work() {
        let (snapshot, generation) = snapshot(vec![TileState::Empty], 1);
        assert!(!snapshot.is_solid_at(Vec3::splat(1.0)).unwrap());
        assert_eq!(generation.invalidate().unwrap(), 8);
        assert_eq!(
            snapshot.is_solid_at(Vec3::splat(1.0)),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            snapshot.raycast(Vec3::splat(1.0), Vec3::X, 1.0),
            Err(CharacterCollisionQueryError::Unavailable)
        );
        assert_eq!(
            snapshot.vertical_capsule_overlap(
                Vec3::splat(2.0),
                VerticalCapsule {
                    radius: 0.25,
                    half_height: 0.5,
                },
            ),
            Err(CharacterCollisionQueryError::Unavailable)
        );
    }

    #[test]
    fn stale_load_token_cannot_republish_after_invalidation() {
        let source = MythCollisionSourceGeneration::new(digest(3), 11).unwrap();
        let old_load = source.begin_load().unwrap();
        assert_eq!(source.invalidate().unwrap(), 12);
        assert_eq!(
            validate_publication_identity(digest(3), digest(3), &source, &old_load),
            Err(MythCollisionSnapshotError::StaleGeneration)
        );
        let replacement_load = source.begin_load().unwrap();
        validate_publication_identity(digest(3), digest(3), &source, &replacement_load).unwrap();
    }

    #[test]
    fn publication_rejects_cross_asset_identity() {
        let source = MythCollisionSourceGeneration::new(digest(4), 1).unwrap();
        let load = source.begin_load().unwrap();
        assert_eq!(
            validate_publication_identity(digest(5), digest(5), &source, &load),
            Err(MythCollisionSnapshotError::SourceIdentityMismatch)
        );
        assert_eq!(
            validate_publication_identity(digest(4), digest(5), &source, &load),
            Err(MythCollisionSnapshotError::SourceIdentityMismatch)
        );
        let replacement_source = MythCollisionSourceGeneration::new(digest(4), 1).unwrap();
        assert_eq!(
            validate_publication_identity(digest(4), digest(4), &replacement_source, &load),
            Err(MythCollisionSnapshotError::SourceIdentityMismatch)
        );
    }

    #[test]
    fn public_authenticated_closure_publishes_missing_then_resident_page() {
        let (index, closure, page_bytes) = authenticated_page_closure_fixture();
        let source = MythCollisionSourceGeneration::new(index.trusted_index_digest(), 4).unwrap();

        let missing_load = source.begin_load().unwrap();
        let missing = MythCollisionSnapshot::from_page_closure(
            &index,
            source.clone(),
            &missing_load,
            &closure,
            Vec::new(),
        )
        .unwrap();
        assert!(
            missing
                .is_solid_at(Vec3::new(-12.79, -3.19, -12.79))
                .unwrap()
        );
        assert_eq!(
            missing.is_solid_at(Vec3::new(-9.55, -3.19, -12.79)),
            Err(CharacterCollisionQueryError::Unavailable)
        );

        let descriptor = closure.pages()[0];
        let page = decode_myth_collision_local_svo_page(
            &index,
            descriptor,
            &page_bytes,
            &MythCollisionLimits::default(),
        )
        .unwrap();
        let resident_load = source.begin_load().unwrap();
        let shared_page = Arc::new(page.clone());
        let resident = MythCollisionSnapshot::from_shared_page_closure(
            &index,
            source.clone(),
            &resident_load,
            &closure,
            vec![Arc::clone(&shared_page)],
        )
        .unwrap();
        let resident_page = resident
            .tiles
            .iter()
            .find_map(|tile| match tile {
                TileState::Mixed(local_svo) => match local_svo.as_ref() {
                    LocalSvoTile::Validated(page) => Some(page),
                    LocalSvoTile::Fixture { .. } => None,
                },
                _ => None,
            })
            .expect("resident closure contains its shared mixed Page");
        assert!(Arc::ptr_eq(resident_page, &shared_page));
        let resident_clone = resident.clone();
        assert!(Arc::ptr_eq(&resident.tiles, &resident_clone.tiles));
        assert_eq!(Arc::strong_count(&shared_page), 2);
        assert!(
            resident
                .is_solid_at(Vec3::new(-9.59, -3.19, -12.79))
                .unwrap()
        );
        assert!(
            !resident
                .is_solid_at(Vec3::new(-9.55, -3.19, -12.79))
                .unwrap()
        );

        assert_eq!(
            MythCollisionSnapshot::from_page_closure(
                &index,
                source.clone(),
                &resident_load,
                &closure,
                vec![page.clone(), page],
            )
            .unwrap_err(),
            MythCollisionSnapshotError::ClosureMismatch
        );
        let other_source =
            MythCollisionSourceGeneration::new(index.trusted_index_digest(), 4).unwrap();
        assert_eq!(
            MythCollisionSnapshot::from_page_closure(
                &index,
                other_source,
                &resident_load,
                &closure,
                Vec::new(),
            )
            .unwrap_err(),
            MythCollisionSnapshotError::SourceIdentityMismatch
        );
    }

    #[test]
    fn resident_page_count_and_decoded_bytes_are_hard_bounded() {
        assert_eq!(
            validate_resident_page_claims(MYTH_COLLISION_MAX_SNAPSHOT_PAGES + 1, Some(0)),
            Err(MythCollisionSnapshotError::TooManyResidentPages)
        );
        assert_eq!(
            validate_resident_page_claims(1, Some(MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES + 1),),
            Err(MythCollisionSnapshotError::ResidentPageBudgetExceeded)
        );
        assert_eq!(
            validate_resident_page_claims(1, None),
            Err(MythCollisionSnapshotError::ResidentPageBudgetExceeded)
        );
    }

    #[test]
    fn f32_lattice_boundaries_are_consistent_and_extremes_are_rejected() {
        validate_query_lattice([0.0; 3], 0.1, [5, 64, 64]).unwrap();
        assert_eq!(
            validate_query_lattice([f32::MAX, 0.0, 0.0], 1.0, [64; 3]),
            Err(MythCollisionSnapshotError::UnrepresentableLattice)
        );
        assert_eq!(
            validate_query_lattice([0.0; 3], f32::from_bits(1), [64; 3]),
            Err(MythCollisionSnapshotError::UnrepresentableLattice)
        );
        assert_eq!(
            MythCollisionSourceGeneration::new(digest(8), u64::MAX).unwrap_err(),
            MythCollisionSnapshotError::GenerationExhausted
        );
        let exhausted = MythCollisionSourceGeneration::new(digest(8), u64::MAX - 1).unwrap();
        let final_token = exhausted.begin_load().unwrap();
        assert_eq!(
            exhausted.invalidate(),
            Err(MythCollisionSnapshotError::GenerationExhausted)
        );
        assert_eq!(exhausted.current(), u64::MAX);
        assert_eq!(
            exhausted.begin_load().unwrap_err(),
            MythCollisionSnapshotError::GenerationExhausted
        );
        assert_eq!(
            validate_publication_identity(digest(8), digest(8), &exhausted, &final_token),
            Err(MythCollisionSnapshotError::StaleGeneration)
        );

        let (mut partial, _) = snapshot_with_lattice(
            vec![TileState::Empty],
            [1, 1, 1],
            [1, 1, 1],
            Vec3::ZERO,
            0.1,
        );
        partial.grid_voxel_count[0] = 5;
        assert_eq!(
            partial.point_to_voxel(Vec3::new(0.3, 0.1, 0.1)).unwrap()[0],
            3
        );
        assert!(partial.point_to_voxel(Vec3::new(0.5, 0.1, 0.1)).is_none());
        assert!(partial.is_solid_at(Vec3::new(0.5, 0.1, 0.1)).unwrap());
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "initial overlap must report exactly zero travel"
    )]
    fn outside_global_grid_is_known_solid() {
        let (snapshot, _) = snapshot(vec![TileState::Empty], 1);
        assert!(snapshot.is_solid_at(Vec3::new(-0.01, 1.0, 1.0)).unwrap());
        let hit = snapshot
            .raycast(Vec3::new(-1.0, 1.0, 1.0), Vec3::X, 10.0)
            .unwrap()
            .unwrap();
        assert_eq!(hit.distance, 0.0);

        let overlap = snapshot
            .vertical_capsule_overlap(
                Vec3::new(0.1, 4.0, 4.0),
                VerticalCapsule {
                    radius: 0.25,
                    half_height: 0.5,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(overlap.normal, Vec3::X);
    }
}
