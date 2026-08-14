//! Target-independent Myth Collision Stream (MCS) 0.1 descriptors.
//!
//! The module owns only canonical schema, packed range geometry and
//! authentication descriptors. Transport, decompression, caching, decoded
//! queries, scene placement and Walk integration belong to runtime crates.

use std::error::Error;
use std::fmt;
use std::ops::Range;

pub mod packed;

pub const MYTH_COLLISION_STREAM_KIND: &str = "myth.collision-stream";
pub const MYTH_COLLISION_STREAM_SCHEMA_VERSION: &str = "0.1";
pub const MYTH_COLLISION_STREAM_FILE_SUFFIX: &str = ".mcs";
pub const MYTH_COLLISION_COORDINATE_SPACE: &str = "myth-render-local";
pub const MYTH_COLLISION_SOURCE_KIND: &str = "myth.gaussian-stream";
pub const MYTH_COLLISION_SOURCE_SELECTION_PROFILE: &str =
    "all-regions-finest-plus-always-resident-v1";

pub const MYTH_COLLISION_LEAF_VOXELS_PER_AXIS: u32 = 4;
pub const MYTH_COLLISION_TILE_BLOCKS_PER_AXIS: u32 = 16;
pub const MYTH_COLLISION_TILE_VOXELS_PER_AXIS: u32 = 64;
pub const MYTH_COLLISION_LOCAL_SVO_DEPTH: u8 = 4;

pub const MYTH_COLLISION_MAX_METADATA_BYTES: u64 = 65_536;
pub const MYTH_COLLISION_MAX_DIRECTORY_SHARDS: u32 = 4_096;
pub const MYTH_COLLISION_MAX_RECORDS_PER_SHARD: u32 = 4_096;
pub const MYTH_COLLISION_MAX_DECODED_DIRECTORY_BYTES: u64 = 327_680;
pub const MYTH_COLLISION_MAX_DIRECTORY_RECORDS: u64 = 1 << 24;
pub const MYTH_COLLISION_MAX_PAGE_BYTES: u32 = 65_536;
pub const MYTH_COLLISION_MAX_LOCAL_SVO_NODES: u32 = 4_681;
pub const MYTH_COLLISION_MAX_MIXED_LEAVES: u32 = 4_096;
pub const MYTH_COLLISION_MAX_FILE_BYTES: u64 = (1_u64 << 48) - 1;
pub const MYTH_COLLISION_MAX_GRID_VOXELS_PER_AXIS: u32 = 1 << 27;
pub const MYTH_COLLISION_MAX_TILES_PER_AXIS: u32 = 1 << 21;
/// Default operational Page-count budget for one complete-file validation.
pub const MYTH_COLLISION_DEFAULT_FULL_VALIDATION_PAGES: u32 = 4_096;
/// Default operational decoded-Page budget for one complete-file validation.
pub const MYTH_COLLISION_DEFAULT_FULL_VALIDATION_DECODED_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionErrorCode {
    InvalidHeader,
    UnsupportedVersion,
    InvalidMetadata,
    InvalidRoot,
    InvalidDirectory,
    InvalidPage,
    LimitExceeded,
    Bounds,
    Overlap,
    Integrity,
    MissingClosure,
    NonCanonical,
}

impl MythCollisionErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidHeader => "invalid-header",
            Self::UnsupportedVersion => "unsupported-version",
            Self::InvalidMetadata => "invalid-metadata",
            Self::InvalidRoot => "invalid-root",
            Self::InvalidDirectory => "invalid-directory",
            Self::InvalidPage => "invalid-page",
            Self::LimitExceeded => "limit-exceeded",
            Self::Bounds => "bounds",
            Self::Overlap => "overlap",
            Self::Integrity => "integrity",
            Self::MissingClosure => "missing-closure",
            Self::NonCanonical => "non-canonical",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionError {
    code: MythCollisionErrorCode,
    field: String,
    message: String,
}

impl MythCollisionError {
    pub(crate) fn new(
        code: MythCollisionErrorCode,
        field: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            field: field.into(),
            message: message.into(),
        }
    }

    #[must_use]
    pub const fn code(&self) -> MythCollisionErrorCode {
        self.code
    }

    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for MythCollisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} at {}: {}",
            self.code.as_str(),
            self.field,
            self.message
        )
    }
}

impl Error for MythCollisionError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MythCollisionDigest([u8; 32]);

impl MythCollisionDigest {
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }

    #[must_use]
    pub fn is_zero(self) -> bool {
        self.0 == [0; 32]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MythCollisionByteRange {
    offset: u64,
    length: u64,
}

impl MythCollisionByteRange {
    pub fn new(offset: u64, length: u64) -> Result<Self, MythCollisionError> {
        if length == 0 || offset.checked_add(length).is_none() {
            return Err(MythCollisionError::new(
                MythCollisionErrorCode::Bounds,
                "range",
                "byte range must be non-empty and must not overflow u64",
            ));
        }
        Ok(Self { offset, length })
    }

    pub(crate) const fn from_validated_parts(offset: u64, length: u64) -> Self {
        Self { offset, length }
    }

    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(self) -> u64 {
        self.length
    }

    #[must_use]
    pub const fn end(self) -> u64 {
        self.offset + self.length
    }

    #[must_use]
    pub const fn range(self) -> Range<u64> {
        self.offset..self.end()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MythCollisionDirectoryShardId(u32);

impl MythCollisionDirectoryShardId {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MythCollisionTileCoord([u32; 3]);

impl MythCollisionTileCoord {
    pub fn new(x: u32, y: u32, z: u32) -> Result<Self, MythCollisionError> {
        if [x, y, z]
            .iter()
            .any(|value| *value >= MYTH_COLLISION_MAX_TILES_PER_AXIS)
        {
            return Err(MythCollisionError::new(
                MythCollisionErrorCode::Bounds,
                "tileCoordinate",
                "tile coordinate components must fit unsigned 21 bits",
            ));
        }
        Ok(Self([x, y, z]))
    }

    pub(crate) const fn from_validated_parts(x: u32, y: u32, z: u32) -> Self {
        Self([x, y, z])
    }

    #[must_use]
    pub const fn as_array(self) -> [u32; 3] {
        self.0
    }

    #[must_use]
    pub const fn x(self) -> u32 {
        self.0[0]
    }

    #[must_use]
    pub const fn y(self) -> u32 {
        self.0[1]
    }

    #[must_use]
    pub const fn z(self) -> u32 {
        self.0[2]
    }

    #[must_use]
    pub fn morton(self) -> u64 {
        myth_collision_tile_morton(self)
    }
}

#[must_use]
pub fn myth_collision_tile_morton(coordinate: MythCollisionTileCoord) -> u64 {
    let [x, y, z] = coordinate.as_array();
    let mut morton = 0_u64;
    for bit in 0..21 {
        morton |= u64::from((x >> bit) & 1) << (3 * bit);
        morton |= u64::from((y >> bit) & 1) << (3 * bit + 1);
        morton |= u64::from((z >> bit) & 1) << (3 * bit + 2);
    }
    morton
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionTileBounds {
    min: MythCollisionTileCoord,
    max_exclusive: [u32; 3],
}

impl MythCollisionTileBounds {
    pub fn new(
        min: MythCollisionTileCoord,
        max_exclusive: [u32; 3],
    ) -> Result<Self, MythCollisionError> {
        let min_values = min.as_array();
        if (0..3).any(|axis| {
            min_values[axis] >= max_exclusive[axis]
                || max_exclusive[axis] > MYTH_COLLISION_MAX_TILES_PER_AXIS
        }) {
            return Err(MythCollisionError::new(
                MythCollisionErrorCode::Bounds,
                "tileBounds",
                "every maximum must be greater than its minimum and at most 2^21",
            ));
        }
        Ok(Self { min, max_exclusive })
    }

    pub(crate) const fn from_validated_parts(
        min: MythCollisionTileCoord,
        max_exclusive: [u32; 3],
    ) -> Self {
        Self { min, max_exclusive }
    }

    #[must_use]
    pub const fn min(self) -> MythCollisionTileCoord {
        self.min
    }

    #[must_use]
    pub const fn max_exclusive(self) -> [u32; 3] {
        self.max_exclusive
    }

    #[must_use]
    pub fn contains(self, coordinate: MythCollisionTileCoord) -> bool {
        let min = self.min.as_array();
        let max = self.max_exclusive;
        let value = coordinate.as_array();
        (0..3).all(|axis| value[axis] >= min[axis] && value[axis] < max[axis])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionVoxelBounds {
    min: [i64; 3],
    max_exclusive: [i64; 3],
}

impl MythCollisionVoxelBounds {
    pub fn new(min: [i64; 3], max_exclusive: [i64; 3]) -> Result<Self, MythCollisionError> {
        if (0..3).any(|axis| min[axis] >= max_exclusive[axis]) {
            return Err(MythCollisionError::new(
                MythCollisionErrorCode::Bounds,
                "voxelBounds",
                "every maximum must be greater than its minimum",
            ));
        }
        Ok(Self { min, max_exclusive })
    }

    #[must_use]
    pub const fn min(self) -> [i64; 3] {
        self.min
    }

    #[must_use]
    pub const fn max_exclusive(self) -> [i64; 3] {
        self.max_exclusive
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythCollisionLattice {
    origin: [f32; 3],
    voxel_size: f32,
    grid_voxel_count: [u32; 3],
    tile_count: [u32; 3],
}

impl MythCollisionLattice {
    pub(crate) const fn from_validated_parts(
        origin: [f32; 3],
        voxel_size: f32,
        grid_voxel_count: [u32; 3],
        tile_count: [u32; 3],
    ) -> Self {
        Self {
            origin,
            voxel_size,
            grid_voxel_count,
            tile_count,
        }
    }

    #[must_use]
    pub const fn origin(self) -> [f32; 3] {
        self.origin
    }

    #[must_use]
    pub const fn voxel_size(self) -> f32 {
        self.voxel_size
    }

    #[must_use]
    pub const fn grid_voxel_count(self) -> [u32; 3] {
        self.grid_voxel_count
    }

    #[must_use]
    pub const fn tile_count(self) -> [u32; 3] {
        self.tile_count
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionSourceBinding {
    index_digest: MythCollisionDigest,
}

impl MythCollisionSourceBinding {
    pub(crate) const fn from_validated_parts(index_digest: MythCollisionDigest) -> Self {
        Self { index_digest }
    }

    #[must_use]
    pub const fn index_digest(self) -> MythCollisionDigest {
        self.index_digest
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythCollisionStreamMetadata {
    lattice: MythCollisionLattice,
    source: MythCollisionSourceBinding,
    recipe_digest: MythCollisionDigest,
}

impl MythCollisionStreamMetadata {
    pub(crate) const fn from_validated_parts(
        lattice: MythCollisionLattice,
        source: MythCollisionSourceBinding,
        recipe_digest: MythCollisionDigest,
    ) -> Self {
        Self {
            lattice,
            source,
            recipe_digest,
        }
    }

    #[must_use]
    pub const fn lattice(self) -> MythCollisionLattice {
        self.lattice
    }

    #[must_use]
    pub const fn source(self) -> MythCollisionSourceBinding {
        self.source
    }

    #[must_use]
    pub const fn recipe_digest(self) -> MythCollisionDigest {
        self.recipe_digest
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionResourceEncoding {
    Identity,
    ZstdFrameV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionDirectoryShardDescriptor {
    id: MythCollisionDirectoryShardId,
    first_tile_morton: u64,
    last_tile_morton: u64,
    stored_range: MythCollisionByteRange,
    decoded_byte_length: u64,
    record_count: u32,
    encoding: MythCollisionResourceEncoding,
    digest: MythCollisionDigest,
}

impl MythCollisionDirectoryShardDescriptor {
    pub(crate) const fn from_validated_parts(
        id: MythCollisionDirectoryShardId,
        first_tile_morton: u64,
        last_tile_morton: u64,
        stored_range: MythCollisionByteRange,
        decoded_byte_length: u64,
        record_count: u32,
        encoding: MythCollisionResourceEncoding,
        digest: MythCollisionDigest,
    ) -> Self {
        Self {
            id,
            first_tile_morton,
            last_tile_morton,
            stored_range,
            decoded_byte_length,
            record_count,
            encoding,
            digest,
        }
    }

    #[must_use]
    pub const fn id(self) -> MythCollisionDirectoryShardId {
        self.id
    }

    #[must_use]
    pub const fn first_tile_morton(self) -> u64 {
        self.first_tile_morton
    }

    #[must_use]
    pub const fn last_tile_morton(self) -> u64 {
        self.last_tile_morton
    }

    #[must_use]
    pub const fn stored_range(self) -> MythCollisionByteRange {
        self.stored_range
    }

    #[must_use]
    pub const fn decoded_byte_length(self) -> u64 {
        self.decoded_byte_length
    }

    #[must_use]
    pub const fn record_count(self) -> u32 {
        self.record_count
    }

    #[must_use]
    pub const fn encoding(self) -> MythCollisionResourceEncoding {
        self.encoding
    }

    #[must_use]
    pub const fn digest(self) -> MythCollisionDigest {
        self.digest
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionPageDescriptor {
    trusted_index_digest: MythCollisionDigest,
    tile: MythCollisionTileCoord,
    tile_morton: u64,
    encoding: MythCollisionResourceEncoding,
    stored_range: MythCollisionByteRange,
    decoded_byte_length: u32,
    digest: MythCollisionDigest,
    node_count: u32,
    mixed_leaf_count: u32,
}

impl MythCollisionPageDescriptor {
    pub(crate) const fn from_validated_parts(
        trusted_index_digest: MythCollisionDigest,
        tile: MythCollisionTileCoord,
        tile_morton: u64,
        encoding: MythCollisionResourceEncoding,
        stored_range: MythCollisionByteRange,
        decoded_byte_length: u32,
        digest: MythCollisionDigest,
        node_count: u32,
        mixed_leaf_count: u32,
    ) -> Self {
        Self {
            trusted_index_digest,
            tile,
            tile_morton,
            encoding,
            stored_range,
            decoded_byte_length,
            digest,
            node_count,
            mixed_leaf_count,
        }
    }

    /// Returns the authenticated metadata-index identity that produced this
    /// Directory Page descriptor.
    #[must_use]
    pub const fn trusted_index_digest(self) -> MythCollisionDigest {
        self.trusted_index_digest
    }

    #[must_use]
    pub const fn tile(self) -> MythCollisionTileCoord {
        self.tile
    }

    #[must_use]
    pub const fn tile_morton(self) -> u64 {
        self.tile_morton
    }

    #[must_use]
    pub const fn encoding(self) -> MythCollisionResourceEncoding {
        self.encoding
    }

    #[must_use]
    pub const fn stored_range(self) -> MythCollisionByteRange {
        self.stored_range
    }

    #[must_use]
    pub const fn decoded_byte_length(self) -> u32 {
        self.decoded_byte_length
    }

    #[must_use]
    pub const fn digest(self) -> MythCollisionDigest {
        self.digest
    }

    #[must_use]
    pub const fn node_count(self) -> u32 {
        self.node_count
    }

    #[must_use]
    pub const fn mixed_leaf_count(self) -> u32 {
        self.mixed_leaf_count
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MythCollisionTileOccupancy {
    Solid,
    Mixed(MythCollisionPageDescriptor),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionTileDescriptor {
    coordinate: MythCollisionTileCoord,
    tile_morton: u64,
    occupancy: MythCollisionTileOccupancy,
}

impl MythCollisionTileDescriptor {
    pub(crate) const fn from_validated_parts(
        coordinate: MythCollisionTileCoord,
        tile_morton: u64,
        occupancy: MythCollisionTileOccupancy,
    ) -> Self {
        Self {
            coordinate,
            tile_morton,
            occupancy,
        }
    }

    #[must_use]
    pub const fn coordinate(self) -> MythCollisionTileCoord {
        self.coordinate
    }

    #[must_use]
    pub const fn tile_morton(self) -> u64 {
        self.tile_morton
    }

    #[must_use]
    pub const fn occupancy(self) -> MythCollisionTileOccupancy {
        self.occupancy
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionDirectoryShard {
    trusted_index_digest: MythCollisionDigest,
    descriptor: MythCollisionDirectoryShardDescriptor,
    tiles: Vec<MythCollisionTileDescriptor>,
}

/// Fully validated decoded `local-svo-v1` Page data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionLocalSvoPage {
    descriptor: MythCollisionPageDescriptor,
    nodes: Vec<u32>,
    mixed_leaves: Vec<u64>,
}

/// Bounded streaming result of validating one complete Packed MCS artifact.
///
/// Construction is restricted to the full-file validator, which proves the
/// metadata-index trust root, every Directory/Page digest, global ordering,
/// exact range geometry, zero alignment padding, and every local-SVO. It
/// intentionally retains only summary counts, not all decoded Pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionFullValidation {
    directory_shard_count: u32,
    directory_record_count: u64,
    mixed_page_count: u64,
    decoded_page_bytes: u64,
}

impl MythCollisionFullValidation {
    pub(crate) const fn from_validated_counts(
        directory_shard_count: u32,
        directory_record_count: u64,
        mixed_page_count: u64,
        decoded_page_bytes: u64,
    ) -> Self {
        Self {
            directory_shard_count,
            directory_record_count,
            mixed_page_count,
            decoded_page_bytes,
        }
    }

    /// Returns the number of authenticated and decoded Directory Shards.
    #[must_use]
    pub const fn directory_shard_count(&self) -> u32 {
        self.directory_shard_count
    }

    /// Returns the number of globally ordered Directory Records.
    #[must_use]
    pub const fn directory_record_count(&self) -> u64 {
        self.directory_record_count
    }

    /// Returns the number of authenticated and validated mixed Pages.
    #[must_use]
    pub const fn mixed_page_count(&self) -> u64 {
        self.mixed_page_count
    }

    /// Returns the total decoded local-SVO bytes validated sequentially.
    #[must_use]
    pub const fn decoded_page_bytes(&self) -> u64 {
        self.decoded_page_bytes
    }
}

impl MythCollisionLocalSvoPage {
    pub(crate) fn from_validated_parts(
        descriptor: MythCollisionPageDescriptor,
        nodes: Vec<u32>,
        mixed_leaves: Vec<u64>,
    ) -> Self {
        Self {
            descriptor,
            nodes,
            mixed_leaves,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> MythCollisionPageDescriptor {
        self.descriptor
    }

    #[must_use]
    pub fn nodes(&self) -> &[u32] {
        &self.nodes
    }

    #[must_use]
    pub fn mixed_leaves(&self) -> &[u64] {
        &self.mixed_leaves
    }
}

impl MythCollisionDirectoryShard {
    pub(crate) fn from_validated_parts(
        trusted_index_digest: MythCollisionDigest,
        descriptor: MythCollisionDirectoryShardDescriptor,
        tiles: Vec<MythCollisionTileDescriptor>,
    ) -> Self {
        Self {
            trusted_index_digest,
            descriptor,
            tiles,
        }
    }

    /// Returns the authenticated metadata-index identity that validated this
    /// decoded Directory Shard.
    #[must_use]
    pub const fn trusted_index_digest(&self) -> MythCollisionDigest {
        self.trusted_index_digest
    }

    #[must_use]
    pub const fn descriptor(&self) -> MythCollisionDirectoryShardDescriptor {
        self.descriptor
    }

    #[must_use]
    pub fn tiles(&self) -> &[MythCollisionTileDescriptor] {
        &self.tiles
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MythCollisionStreamIndex {
    metadata: MythCollisionStreamMetadata,
    trusted_index_digest: MythCollisionDigest,
    metadata_range: MythCollisionByteRange,
    root_range: MythCollisionByteRange,
    file_length: u64,
    directory_record_count: u64,
    mixed_page_count: u64,
    shards: Vec<MythCollisionDirectoryShardDescriptor>,
}

impl MythCollisionStreamIndex {
    pub(crate) fn from_validated_parts(
        metadata: MythCollisionStreamMetadata,
        trusted_index_digest: MythCollisionDigest,
        metadata_range: MythCollisionByteRange,
        root_range: MythCollisionByteRange,
        file_length: u64,
        directory_record_count: u64,
        mixed_page_count: u64,
        shards: Vec<MythCollisionDirectoryShardDescriptor>,
    ) -> Self {
        Self {
            metadata,
            trusted_index_digest,
            metadata_range,
            root_range,
            file_length,
            directory_record_count,
            mixed_page_count,
            shards,
        }
    }

    #[must_use]
    pub const fn metadata(&self) -> MythCollisionStreamMetadata {
        self.metadata
    }

    #[must_use]
    pub const fn trusted_index_digest(&self) -> MythCollisionDigest {
        self.trusted_index_digest
    }

    #[must_use]
    pub const fn metadata_range(&self) -> MythCollisionByteRange {
        self.metadata_range
    }

    #[must_use]
    pub const fn root_range(&self) -> MythCollisionByteRange {
        self.root_range
    }

    #[must_use]
    pub const fn file_length(&self) -> u64 {
        self.file_length
    }

    #[must_use]
    pub const fn directory_record_count(&self) -> u64 {
        self.directory_record_count
    }

    #[must_use]
    pub const fn mixed_page_count(&self) -> u64 {
        self.mixed_page_count
    }

    #[must_use]
    pub fn directory_shards(&self) -> &[MythCollisionDirectoryShardDescriptor] {
        &self.shards
    }

    /// Returns allocator-owned heap storage retained by this typed index.
    ///
    /// Metadata and scalar claims are stored inline; the Directory Shard
    /// descriptor table is the index's only resident heap allocation.
    #[must_use]
    pub fn resident_storage_bytes(&self) -> usize {
        self.shards.capacity() * std::mem::size_of::<MythCollisionDirectoryShardDescriptor>()
    }

    #[must_use]
    pub fn directory_shard(
        &self,
        id: MythCollisionDirectoryShardId,
    ) -> Option<MythCollisionDirectoryShardDescriptor> {
        self.shards.get(id.index() as usize).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_field_names)]
pub struct MythCollisionLimits {
    pub(crate) max_file_bytes: u64,
    pub(crate) max_metadata_bytes: u64,
    pub(crate) max_directory_shards: u32,
    pub(crate) max_directory_records: u64,
    pub(crate) max_records_per_shard: u32,
    pub(crate) max_page_bytes: u32,
    pub(crate) max_closure_shards: u32,
    pub(crate) max_closure_pages: u32,
    pub(crate) max_full_validation_pages: u32,
    pub(crate) max_full_validation_decoded_bytes: u64,
}

impl MythCollisionLimits {
    #[must_use]
    pub const fn new(
        max_file_bytes: u64,
        max_metadata_bytes: u64,
        max_directory_shards: u32,
        max_directory_records: u64,
        max_records_per_shard: u32,
        max_page_bytes: u32,
        max_closure_shards: u32,
        max_closure_pages: u32,
    ) -> Self {
        Self {
            max_file_bytes,
            max_metadata_bytes,
            max_directory_shards,
            max_directory_records,
            max_records_per_shard,
            max_page_bytes,
            max_closure_shards,
            max_closure_pages,
            max_full_validation_pages: MYTH_COLLISION_DEFAULT_FULL_VALIDATION_PAGES,
            max_full_validation_decoded_bytes: MYTH_COLLISION_DEFAULT_FULL_VALIDATION_DECODED_BYTES,
        }
    }

    /// Sets operational work budgets for one streaming full-file validation.
    ///
    /// These values do not alter schema limits. They bound CPU work before a
    /// Page is decoded; the validator retains only one Page at a time.
    #[must_use]
    pub const fn with_full_validation_budget(
        mut self,
        max_pages: u32,
        max_decoded_bytes: u64,
    ) -> Self {
        self.max_full_validation_pages = max_pages;
        self.max_full_validation_decoded_bytes = max_decoded_bytes;
        self
    }
}

impl Default for MythCollisionLimits {
    fn default() -> Self {
        Self::new(
            MYTH_COLLISION_MAX_FILE_BYTES,
            MYTH_COLLISION_MAX_METADATA_BYTES,
            MYTH_COLLISION_MAX_DIRECTORY_SHARDS,
            MYTH_COLLISION_MAX_DIRECTORY_RECORDS,
            MYTH_COLLISION_MAX_RECORDS_PER_SHARD,
            MYTH_COLLISION_MAX_PAGE_BYTES,
            MYTH_COLLISION_MAX_DIRECTORY_SHARDS,
            MYTH_COLLISION_MAX_DIRECTORY_RECORDS as u32,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionDirectoryClosure {
    trusted_index_digest: MythCollisionDigest,
    requested_voxel_bounds: MythCollisionVoxelBounds,
    covered_tile_bounds: Option<MythCollisionTileBounds>,
    outside_grid_solid: bool,
    shards: Vec<MythCollisionDirectoryShardDescriptor>,
}

impl MythCollisionDirectoryClosure {
    pub(crate) fn from_validated_parts(
        trusted_index_digest: MythCollisionDigest,
        requested_voxel_bounds: MythCollisionVoxelBounds,
        covered_tile_bounds: Option<MythCollisionTileBounds>,
        outside_grid_solid: bool,
        shards: Vec<MythCollisionDirectoryShardDescriptor>,
    ) -> Self {
        Self {
            trusted_index_digest,
            requested_voxel_bounds,
            covered_tile_bounds,
            outside_grid_solid,
            shards,
        }
    }

    /// Returns the authenticated MCS index identity that planned this closure.
    #[must_use]
    pub const fn trusted_index_digest(&self) -> MythCollisionDigest {
        self.trusted_index_digest
    }

    #[must_use]
    pub const fn requested_voxel_bounds(&self) -> MythCollisionVoxelBounds {
        self.requested_voxel_bounds
    }

    #[must_use]
    pub const fn covered_tile_bounds(&self) -> Option<MythCollisionTileBounds> {
        self.covered_tile_bounds
    }

    #[must_use]
    pub const fn outside_grid_solid(&self) -> bool {
        self.outside_grid_solid
    }

    #[must_use]
    pub fn shards(&self) -> &[MythCollisionDirectoryShardDescriptor] {
        &self.shards
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythCollisionPageClosure {
    directory: MythCollisionDirectoryClosure,
    solid_tiles: Vec<MythCollisionTileCoord>,
    pages: Vec<MythCollisionPageDescriptor>,
}

impl MythCollisionPageClosure {
    pub(crate) fn from_validated_parts(
        directory: MythCollisionDirectoryClosure,
        solid_tiles: Vec<MythCollisionTileCoord>,
        pages: Vec<MythCollisionPageDescriptor>,
    ) -> Self {
        Self {
            directory,
            solid_tiles,
            pages,
        }
    }

    #[must_use]
    pub const fn directory(&self) -> &MythCollisionDirectoryClosure {
        &self.directory
    }

    #[must_use]
    pub fn solid_tiles(&self) -> &[MythCollisionTileCoord] {
        &self.solid_tiles
    }

    #[must_use]
    pub fn pages(&self) -> &[MythCollisionPageDescriptor] {
        &self.pages
    }
}
