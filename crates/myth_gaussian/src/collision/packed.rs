//! Canonical little-endian Packed transport for MCS 0.1.

use std::io;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    MYTH_COLLISION_COORDINATE_SPACE, MYTH_COLLISION_LEAF_VOXELS_PER_AXIS,
    MYTH_COLLISION_MAX_DECODED_DIRECTORY_BYTES, MYTH_COLLISION_MAX_DIRECTORY_RECORDS,
    MYTH_COLLISION_MAX_DIRECTORY_SHARDS, MYTH_COLLISION_MAX_FILE_BYTES,
    MYTH_COLLISION_MAX_GRID_VOXELS_PER_AXIS, MYTH_COLLISION_MAX_LOCAL_SVO_NODES,
    MYTH_COLLISION_MAX_METADATA_BYTES, MYTH_COLLISION_MAX_MIXED_LEAVES,
    MYTH_COLLISION_MAX_PAGE_BYTES, MYTH_COLLISION_MAX_RECORDS_PER_SHARD,
    MYTH_COLLISION_MAX_TILES_PER_AXIS, MYTH_COLLISION_SOURCE_KIND,
    MYTH_COLLISION_SOURCE_SELECTION_PROFILE, MYTH_COLLISION_STREAM_KIND,
    MYTH_COLLISION_STREAM_SCHEMA_VERSION, MYTH_COLLISION_TILE_BLOCKS_PER_AXIS,
    MYTH_COLLISION_TILE_VOXELS_PER_AXIS, MythCollisionByteRange, MythCollisionDigest,
    MythCollisionDirectoryClosure, MythCollisionDirectoryShard,
    MythCollisionDirectoryShardDescriptor, MythCollisionDirectoryShardId, MythCollisionError,
    MythCollisionErrorCode, MythCollisionFullValidation, MythCollisionLattice, MythCollisionLimits,
    MythCollisionLocalSvoPage, MythCollisionPageClosure, MythCollisionPageDescriptor,
    MythCollisionResourceEncoding, MythCollisionSourceBinding, MythCollisionStreamIndex,
    MythCollisionStreamMetadata, MythCollisionTileBounds, MythCollisionTileCoord,
    MythCollisionTileDescriptor, MythCollisionTileOccupancy, MythCollisionVoxelBounds,
    myth_collision_tile_morton,
};

pub const MYTH_COLLISION_PACKED_MAGIC: [u8; 8] = *b"MYTHMCS\0";
pub const MYTH_COLLISION_PACKED_VERSION: u16 = 1;
pub const MYTH_COLLISION_PACKED_HEADER_BYTES: usize = 96;
pub const MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES: usize = 80;
pub const MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES: usize = 80;
pub const MYTH_COLLISION_PACKED_ALIGNMENT: u64 = 64;
pub const MYTH_COLLISION_PACKED_INDEX_DOMAIN: &[u8; 18] = b"myth.mcs.index.v1\0";

const DIRECTORY_ENCODING_IDENTITY: u16 = 0;
const DIRECTORY_ENCODING_ZSTD_V1: u16 = 1;
const TILE_KIND_SOLID: u8 = 1;
const TILE_KIND_MIXED: u8 = 2;
const PAYLOAD_ENCODING_IDENTITY: u8 = 0;
const PAYLOAD_ENCODING_ZSTD_V1: u8 = 1;
const SHA256_HEX_LENGTH: usize = 64;
const LOCAL_SVO_MAGIC: [u8; 8] = *b"MCSLSV01";
const LOCAL_SVO_VERSION: u16 = 1;
const LOCAL_SVO_HEADER_BYTES: usize = 32;
const LOCAL_SVO_SOLID_WORD: u32 = 0xff00_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MythCollisionPackedHeader {
    shard_count: u32,
    metadata_range: MythCollisionByteRange,
    root_range: MythCollisionByteRange,
    file_length: u64,
    directory_record_count: u64,
    mixed_page_count: u64,
}

impl MythCollisionPackedHeader {
    #[must_use]
    pub const fn shard_count(self) -> u32 {
        self.shard_count
    }

    #[must_use]
    pub const fn metadata_range(self) -> MythCollisionByteRange {
        self.metadata_range
    }

    #[must_use]
    pub const fn root_range(self) -> MythCollisionByteRange {
        self.root_range
    }

    #[must_use]
    pub const fn file_length(self) -> u64 {
        self.file_length
    }

    #[must_use]
    pub const fn directory_record_count(self) -> u64 {
        self.directory_record_count
    }

    #[must_use]
    pub const fn mixed_page_count(self) -> u64 {
        self.mixed_page_count
    }

    #[must_use]
    pub fn to_bytes(self) -> [u8; MYTH_COLLISION_PACKED_HEADER_BYTES] {
        let mut bytes = [0_u8; MYTH_COLLISION_PACKED_HEADER_BYTES];
        bytes[0..8].copy_from_slice(&MYTH_COLLISION_PACKED_MAGIC);
        put_u16(&mut bytes, 8, MYTH_COLLISION_PACKED_VERSION);
        put_u16(&mut bytes, 10, MYTH_COLLISION_PACKED_HEADER_BYTES as u16);
        put_u16(
            &mut bytes,
            12,
            MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u16,
        );
        put_u16(&mut bytes, 14, MYTH_COLLISION_PACKED_ALIGNMENT as u16);
        put_u32(&mut bytes, 16, 0);
        put_u32(&mut bytes, 20, self.shard_count);
        put_u64(&mut bytes, 24, self.metadata_range.offset());
        put_u64(&mut bytes, 32, self.metadata_range.length());
        put_u64(&mut bytes, 40, self.root_range.offset());
        put_u64(&mut bytes, 48, self.root_range.length());
        put_u64(&mut bytes, 56, self.file_length);
        put_u64(&mut bytes, 64, self.directory_record_count);
        put_u64(&mut bytes, 72, self.mixed_page_count);
        bytes
    }
}

pub fn parse_myth_collision_packed_header(
    bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionPackedHeader, MythCollisionError> {
    validate_limits(limits)?;
    if bytes.len() != MYTH_COLLISION_PACKED_HEADER_BYTES {
        return Err(failure(
            MythCollisionErrorCode::InvalidHeader,
            "headerLength",
            format!("header must contain exactly {MYTH_COLLISION_PACKED_HEADER_BYTES} bytes"),
        ));
    }
    if bytes[0..8] != MYTH_COLLISION_PACKED_MAGIC {
        return Err(invalid_header("magic", "MCS Packed magic does not match"));
    }
    let version = get_u16(bytes, 8);
    if version != MYTH_COLLISION_PACKED_VERSION {
        return Err(failure(
            MythCollisionErrorCode::UnsupportedVersion,
            "version",
            format!("unsupported Packed version {version}"),
        ));
    }
    if get_u16(bytes, 10) != MYTH_COLLISION_PACKED_HEADER_BYTES as u16
        || get_u16(bytes, 12) != MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u16
        || u64::from(get_u16(bytes, 14)) != MYTH_COLLISION_PACKED_ALIGNMENT
    {
        return Err(noncanonical(
            "header/layout",
            "header, Root record, or alignment constants are not canonical MCS 0.1",
        ));
    }
    if get_u32(bytes, 16) != 0 || bytes[80..96].iter().any(|byte| *byte != 0) {
        return Err(noncanonical(
            "header/reserved",
            "flags and reserved Header bytes must be zero",
        ));
    }
    let shard_count = get_u32(bytes, 20);
    if shard_count == 0
        || shard_count > MYTH_COLLISION_MAX_DIRECTORY_SHARDS
        || shard_count > limits.max_directory_shards
    {
        return Err(limit(
            "shardCount",
            "Directory Shard count exceeds its bound",
        ));
    }
    let file_length = get_u64(bytes, 56);
    if file_length > MYTH_COLLISION_MAX_FILE_BYTES || file_length > limits.max_file_bytes {
        return Err(limit("fileLength", "file length exceeds its bound"));
    }
    let metadata_offset = get_u64(bytes, 24);
    let metadata_length = get_u64(bytes, 32);
    if metadata_offset != MYTH_COLLISION_PACKED_HEADER_BYTES as u64
        || metadata_length == 0
        || metadata_length > MYTH_COLLISION_MAX_METADATA_BYTES
        || metadata_length > limits.max_metadata_bytes
    {
        return Err(noncanonical(
            "metadataRange",
            "Metadata must immediately follow the Header and have a bounded nonzero length",
        ));
    }
    let metadata_range = checked_range(
        metadata_offset,
        metadata_length,
        file_length,
        "metadataRange",
    )?;
    let root_offset = get_u64(bytes, 40);
    let root_length = get_u64(bytes, 48);
    let expected_root_offset = align_up(metadata_range.end())?;
    let expected_root_length = u64::from(shard_count)
        .checked_mul(MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u64)
        .ok_or_else(|| bounds("rootIndexLength", "Root Index length overflows u64"))?;
    if root_offset != expected_root_offset || root_length != expected_root_length {
        return Err(noncanonical(
            "rootRange",
            "Root Index is not the canonical aligned fixed-record range",
        ));
    }
    let root_range = checked_range(root_offset, root_length, file_length, "rootRange")?;
    let directory_record_count = get_u64(bytes, 64);
    let mixed_page_count = get_u64(bytes, 72);
    if directory_record_count == 0
        || directory_record_count > MYTH_COLLISION_MAX_DIRECTORY_RECORDS
        || directory_record_count > limits.max_directory_records
        || mixed_page_count > directory_record_count
    {
        return Err(limit(
            "header/counts",
            "Directory Record or mixed Page count is inconsistent or exceeds its bound",
        ));
    }
    if file_length <= root_range.end() {
        return Err(bounds(
            "fileLength",
            "file does not contain the declared non-empty Directory Shards",
        ));
    }
    Ok(MythCollisionPackedHeader {
        shard_count,
        metadata_range,
        root_range,
        file_length,
        directory_record_count,
        mixed_page_count,
    })
}

#[must_use]
pub fn myth_collision_packed_index_digest(
    header_bytes: &[u8],
    metadata_bytes: &[u8],
    root_bytes: &[u8],
) -> MythCollisionDigest {
    let mut hasher = Sha256::new();
    hasher.update(MYTH_COLLISION_PACKED_INDEX_DOMAIN);
    hasher.update(header_bytes);
    hasher.update(metadata_bytes);
    hasher.update(root_bytes);
    MythCollisionDigest::new(hasher.finalize().into())
}

pub fn parse_myth_collision_packed_bootstrap(
    header_bytes: &[u8],
    metadata_bytes: &[u8],
    root_bytes: &[u8],
    actual_file_length: u64,
    trusted_index_digest: MythCollisionDigest,
    limits: &MythCollisionLimits,
) -> Result<MythCollisionStreamIndex, MythCollisionError> {
    let header = parse_myth_collision_packed_header(header_bytes, limits)?;
    if actual_file_length != header.file_length {
        return Err(bounds(
            "fileLength",
            format!(
                "Header declares {} bytes but transport reports {actual_file_length}",
                header.file_length
            ),
        ));
    }
    exact_slice(metadata_bytes, header.metadata_range, "metadataRange")?;
    exact_slice(root_bytes, header.root_range, "rootRange")?;
    let metadata = parse_canonical_metadata(metadata_bytes)?;
    let shards = parse_root(root_bytes, header, limits)?;
    let actual_digest =
        myth_collision_packed_index_digest(header_bytes, metadata_bytes, root_bytes);
    if actual_digest != trusted_index_digest {
        return Err(failure(
            MythCollisionErrorCode::Integrity,
            "indexSha256",
            "trusted MCS metadata-index digest does not match Header + Metadata + Root Index",
        ));
    }
    Ok(MythCollisionStreamIndex::from_validated_parts(
        metadata,
        trusted_index_digest,
        header.metadata_range,
        header.root_range,
        header.file_length,
        header.directory_record_count,
        header.mixed_page_count,
        shards,
    ))
}

pub fn parse_myth_collision_directory_shard(
    index: &MythCollisionStreamIndex,
    id: MythCollisionDirectoryShardId,
    stored_bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionDirectoryShard, MythCollisionError> {
    validate_limits(limits)?;
    let descriptor = index.directory_shard(id).ok_or_else(|| {
        failure(
            MythCollisionErrorCode::InvalidDirectory,
            "directoryShard/id",
            "Directory Shard ID is absent from the authenticated Root Index",
        )
    })?;
    exact_slice(
        stored_bytes,
        descriptor.stored_range(),
        "directoryShard/storedRange",
    )?;
    verify_digest(descriptor.digest(), stored_bytes, "directoryShard/digest")?;
    let decoded_bytes = decode_myth_collision_resource_v1(
        descriptor.encoding(),
        stored_bytes,
        descriptor.decoded_byte_length(),
        limits,
    )
    .map_err(|error| {
        if error.code() == MythCollisionErrorCode::InvalidPage {
            failure(
                MythCollisionErrorCode::InvalidDirectory,
                format!("directoryShard/{}", error.field()),
                error.message(),
            )
        } else {
            error
        }
    })?;
    parse_decoded_directory(index, descriptor, &decoded_bytes, limits)
}

pub fn plan_myth_collision_directory_closure(
    index: &MythCollisionStreamIndex,
    requested: MythCollisionVoxelBounds,
    limits: &MythCollisionLimits,
) -> Result<MythCollisionDirectoryClosure, MythCollisionError> {
    validate_limits(limits)?;
    let grid = index.metadata().lattice().grid_voxel_count();
    let requested_min = requested.min();
    let requested_max = requested.max_exclusive();
    let outside_grid_solid =
        (0..3).any(|axis| requested_min[axis] < 0 || requested_max[axis] > i64::from(grid[axis]));
    let mut clipped_min = [0_i64; 3];
    let mut clipped_max = [0_i64; 3];
    for axis in 0..3 {
        clipped_min[axis] = requested_min[axis].max(0).min(i64::from(grid[axis]));
        clipped_max[axis] = requested_max[axis].max(0).min(i64::from(grid[axis]));
    }
    let covered_tile_bounds = if (0..3).any(|axis| clipped_min[axis] >= clipped_max[axis]) {
        None
    } else {
        let mut min = [0_u32; 3];
        let mut max = [0_u32; 3];
        for axis in 0..3 {
            min[axis] = u32::try_from(
                clipped_min[axis].div_euclid(i64::from(MYTH_COLLISION_TILE_VOXELS_PER_AXIS)),
            )
            .map_err(|_| bounds("closure/tileBounds", "minimum does not fit u32"))?;
            max[axis] = u32::try_from(
                clipped_max[axis]
                    .checked_sub(1)
                    .ok_or_else(|| bounds("closure/tileBounds", "maximum underflows"))?
                    .div_euclid(i64::from(MYTH_COLLISION_TILE_VOXELS_PER_AXIS))
                    + 1,
            )
            .map_err(|_| bounds("closure/tileBounds", "maximum does not fit u32"))?;
        }
        Some(MythCollisionTileBounds::from_validated_parts(
            MythCollisionTileCoord::from_validated_parts(min[0], min[1], min[2]),
            max,
        ))
    };
    let mut shards = Vec::new();
    if let Some(tile_bounds) = covered_tile_bounds {
        let min_morton = tile_bounds.min().morton();
        let max = tile_bounds.max_exclusive();
        let max_morton =
            MythCollisionTileCoord::from_validated_parts(max[0] - 1, max[1] - 1, max[2] - 1)
                .morton();
        for descriptor in index.directory_shards() {
            if descriptor.first_tile_morton() <= max_morton
                && descriptor.last_tile_morton() >= min_morton
            {
                if shards.len() as u64 >= u64::from(limits.max_closure_shards) {
                    return Err(limit(
                        "closure/shards",
                        "Directory closure exceeds its operational bound",
                    ));
                }
                shards.push(*descriptor);
            }
        }
    }
    Ok(MythCollisionDirectoryClosure::from_validated_parts(
        index.trusted_index_digest(),
        requested,
        covered_tile_bounds,
        outside_grid_solid,
        shards,
    ))
}

pub fn validate_myth_collision_page_closure(
    index: &MythCollisionStreamIndex,
    directory: &MythCollisionDirectoryClosure,
    shards: &[MythCollisionDirectoryShard],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionPageClosure, MythCollisionError> {
    let expected =
        plan_myth_collision_directory_closure(index, directory.requested_voxel_bounds(), limits)?;
    if &expected != directory || shards.len() != directory.shards().len() {
        return Err(failure(
            MythCollisionErrorCode::MissingClosure,
            "closure/shards",
            "complete authenticated Directory Shard closure is not resident",
        ));
    }
    let mut solid_tiles = Vec::new();
    let mut pages = Vec::new();
    for (position, (required, shard)) in directory.shards().iter().zip(shards).enumerate() {
        if shard.trusted_index_digest() != index.trusted_index_digest()
            || shard.descriptor() != *required
        {
            return Err(failure(
                MythCollisionErrorCode::MissingClosure,
                format!("closure/shards/{position}"),
                "resident Directory Shard does not match the authenticated Root descriptor",
            ));
        }
        let Some(bounds) = directory.covered_tile_bounds() else {
            continue;
        };
        for tile in shard.tiles() {
            if !bounds.contains(tile.coordinate()) {
                continue;
            }
            match tile.occupancy() {
                MythCollisionTileOccupancy::Solid => solid_tiles.push(tile.coordinate()),
                MythCollisionTileOccupancy::Mixed(page) => {
                    if pages.len() as u64 >= u64::from(limits.max_closure_pages) {
                        return Err(limit("closure/pages", "Page closure exceeds its bound"));
                    }
                    pages.push(page);
                }
            }
        }
    }
    solid_tiles.sort_unstable_by_key(|coordinate| coordinate.morton());
    pages.sort_unstable_by_key(|page| page.tile_morton());
    if solid_tiles.windows(2).any(|pair| pair[0] == pair[1])
        || pages
            .windows(2)
            .any(|pair| pair[0].tile_morton() == pair[1].tile_morton())
    {
        return Err(failure(
            MythCollisionErrorCode::Overlap,
            "closure",
            "closure contains duplicate authenticated tile keys",
        ));
    }
    for pair in pages.windows(2) {
        if pair[0].stored_range().end() > pair[1].stored_range().offset() {
            return Err(failure(
                MythCollisionErrorCode::Overlap,
                "closure/pages",
                "mixed Page ranges overlap or are not in global Directory order",
            ));
        }
    }
    Ok(MythCollisionPageClosure::from_validated_parts(
        expected,
        solid_tiles,
        pages,
    ))
}

pub fn verify_myth_collision_page_payload(
    descriptor: MythCollisionPageDescriptor,
    stored_bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<(), MythCollisionError> {
    validate_limits(limits)?;
    if descriptor.stored_range().length() > u64::from(limits.max_page_bytes)
        || descriptor.decoded_byte_length() > limits.max_page_bytes
    {
        return Err(limit("page", "Page exceeds its operational bound"));
    }
    exact_slice(stored_bytes, descriptor.stored_range(), "page/storedRange")?;
    verify_digest(descriptor.digest(), stored_bytes, "page/digest")
}

/// Verifies, bounded-decodes, and validates one authenticated local-SVO Page.
///
/// This is the public typed-Page entry point. Stored length and SHA-256 are
/// checked before resource decoding; callers cannot construct a validated
/// [`MythCollisionLocalSvoPage`] from unauthenticated decoded bytes.
pub fn decode_myth_collision_local_svo_page(
    index: &MythCollisionStreamIndex,
    descriptor: MythCollisionPageDescriptor,
    stored_bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionLocalSvoPage, MythCollisionError> {
    if descriptor.trusted_index_digest() != index.trusted_index_digest() {
        return Err(failure(
            MythCollisionErrorCode::Integrity,
            "page/index",
            "Page descriptor belongs to a different authenticated metadata index",
        ));
    }
    verify_myth_collision_page_payload(descriptor, stored_bytes, limits)?;
    let decoded_bytes = decode_myth_collision_resource_v1(
        descriptor.encoding(),
        stored_bytes,
        u64::from(descriptor.decoded_byte_length()),
        limits,
    )?;
    parse_decoded_myth_collision_local_svo_page(
        index.metadata(),
        descriptor,
        &decoded_bytes,
        limits,
    )
}

/// Fully validates one resident Packed MCS artifact against an authenticated
/// bootstrap index.
///
/// In addition to the Range-oriented validators, this proves global
/// cross-Shard tile/Page order, exact canonical range closure, zero alignment
/// padding, no trailing bytes, every stored digest, and every local-SVO.
pub fn validate_myth_collision_packed_file(
    index: &MythCollisionStreamIndex,
    packed_bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionFullValidation, MythCollisionError> {
    validate_limits(limits)?;
    if u64::try_from(packed_bytes.len()).ok() != Some(index.file_length()) {
        return Err(bounds(
            "fileLength",
            "resident Packed bytes differ from authenticated fileLength",
        ));
    }

    let header_range =
        MythCollisionByteRange::from_validated_parts(0, MYTH_COLLISION_PACKED_HEADER_BYTES as u64);
    let header_bytes = absolute_slice(packed_bytes, header_range, "headerRange")?;
    let metadata_bytes = absolute_slice(packed_bytes, index.metadata_range(), "metadataRange")?;
    let root_bytes = absolute_slice(packed_bytes, index.root_range(), "rootRange")?;
    let resident_index = parse_myth_collision_packed_bootstrap(
        header_bytes,
        metadata_bytes,
        root_bytes,
        index.file_length(),
        index.trusted_index_digest(),
        limits,
    )?;
    if &resident_index != index {
        return Err(failure(
            MythCollisionErrorCode::Integrity,
            "index",
            "resident Packed metadata index differs from the authenticated typed index",
        ));
    }

    validate_zero_padding(
        packed_bytes,
        index.metadata_range().end(),
        index.root_range().offset(),
        "padding/metadataToRoot",
    )?;

    if index.mixed_page_count() > u64::from(limits.max_full_validation_pages) {
        return Err(limit(
            "fullValidation/mixedPageCount",
            "mixed Page count exceeds the full-validation operational budget",
        ));
    }
    let mut page_descriptors = Vec::new();
    page_descriptors
        .try_reserve_exact(usize::try_from(index.mixed_page_count()).map_err(|_| {
            limit(
                "mixedPageCount",
                "mixed Page count does not fit this target's usize",
            )
        })?)
        .map_err(|_| limit("mixedPageCount", "mixed Page descriptor allocation failed"))?;
    let mut previous_directory_end = index.root_range().end();
    let mut previous_tile_key = None;
    let mut claimed_decoded_page_bytes = 0_u64;
    for descriptor in index.directory_shards() {
        let expected_offset = align_up(previous_directory_end)?;
        if descriptor.stored_range().offset() != expected_offset {
            return Err(noncanonical(
                "directoryShard/storedRange",
                "Directory Shards do not form the canonical globally aligned sequence",
            ));
        }
        validate_zero_padding(
            packed_bytes,
            previous_directory_end,
            descriptor.stored_range().offset(),
            "padding/directoryShard",
        )?;
        let stored_bytes = absolute_slice(
            packed_bytes,
            descriptor.stored_range(),
            "directoryShard/storedRange",
        )?;
        let shard =
            parse_myth_collision_directory_shard(index, descriptor.id(), stored_bytes, limits)?;
        for tile in shard.tiles() {
            let coordinate = tile.coordinate().as_array();
            let key = (
                tile.tile_morton(),
                coordinate[0],
                coordinate[1],
                coordinate[2],
            );
            if previous_tile_key.is_some_and(|previous| previous >= key) {
                return Err(failure(
                    MythCollisionErrorCode::Overlap,
                    "directory/tileMorton",
                    "Directory Records are not globally ordered and unique across Shards",
                ));
            }
            previous_tile_key = Some(key);
            if let MythCollisionTileOccupancy::Mixed(page) = tile.occupancy() {
                let discovered_page_count = u64::try_from(page_descriptors.len())
                    .ok()
                    .and_then(|count| count.checked_add(1))
                    .ok_or_else(|| {
                        limit(
                            "fullValidation/mixedPageCount",
                            "discovered mixed Page count overflows u64",
                        )
                    })?;
                if discovered_page_count > index.mixed_page_count() {
                    return Err(failure(
                        MythCollisionErrorCode::InvalidDirectory,
                        "fullValidation/mixedPageCount",
                        "Directory contains more mixed Pages than the authenticated Header",
                    ));
                }
                if discovered_page_count > u64::from(limits.max_full_validation_pages) {
                    return Err(limit(
                        "fullValidation/mixedPageCount",
                        "discovered mixed Page count exceeds the full-validation operational budget",
                    ));
                }
                claimed_decoded_page_bytes = claimed_decoded_page_bytes
                    .checked_add(u64::from(page.decoded_byte_length()))
                    .ok_or_else(|| {
                        limit(
                            "fullValidation/decodedPageBytes",
                            "decoded Page byte sum overflows u64",
                        )
                    })?;
                if claimed_decoded_page_bytes > limits.max_full_validation_decoded_bytes {
                    return Err(limit(
                        "fullValidation/decodedPageBytes",
                        "decoded Page bytes exceed the full-validation operational budget",
                    ));
                }
                page_descriptors.push(page);
            }
        }
        previous_directory_end = descriptor.stored_range().end();
    }
    if page_descriptors.len() as u64 != index.mixed_page_count() {
        return Err(failure(
            MythCollisionErrorCode::InvalidDirectory,
            "directory/mixedPageCount",
            "decoded mixed Page count differs from the authenticated Header",
        ));
    }

    if page_descriptors.is_empty() {
        if previous_directory_end != index.file_length() {
            return Err(noncanonical(
                "fileLength",
                "all-solid Packed MCS has bytes after its final Directory Shard",
            ));
        }
        return Ok(MythCollisionFullValidation::from_validated_counts(
            index.directory_shards().len() as u32,
            index.directory_record_count(),
            0,
            0,
        ));
    }

    let mut previous_page_end = previous_directory_end;
    let mut decoded_page_bytes = 0_u64;
    for (position, descriptor) in page_descriptors.into_iter().enumerate() {
        let expected_offset = align_up(previous_page_end)?;
        if descriptor.stored_range().offset() != expected_offset {
            let code = if descriptor.stored_range().offset() < expected_offset {
                MythCollisionErrorCode::Overlap
            } else {
                MythCollisionErrorCode::NonCanonical
            };
            return Err(failure(
                code,
                format!("page/{position}/storedRange"),
                "mixed Pages do not form the canonical global Directory-order sequence",
            ));
        }
        validate_zero_padding(
            packed_bytes,
            previous_page_end,
            descriptor.stored_range().offset(),
            &format!("padding/page/{position}"),
        )?;
        let stored_bytes = absolute_slice(
            packed_bytes,
            descriptor.stored_range(),
            &format!("page/{position}/storedRange"),
        )?;
        let page = decode_myth_collision_local_svo_page(index, descriptor, stored_bytes, limits)?;
        decoded_page_bytes = decoded_page_bytes
            .checked_add(u64::from(page.descriptor().decoded_byte_length()))
            .ok_or_else(|| limit("fullValidation/decodedPageBytes", "byte sum overflows u64"))?;
        drop(page);
        previous_page_end = descriptor.stored_range().end();
    }
    if previous_page_end != index.file_length() {
        return Err(noncanonical(
            "fileLength",
            "final mixed Page does not end exactly at authenticated fileLength",
        ));
    }
    Ok(MythCollisionFullValidation::from_validated_counts(
        index.directory_shards().len() as u32,
        index.directory_record_count(),
        index.mixed_page_count(),
        decoded_page_bytes,
    ))
}

/// Decodes one identity or dictionary-free single-frame Zstandard resource
/// under an exact authenticated output bound.
pub fn decode_myth_collision_resource_v1(
    encoding: MythCollisionResourceEncoding,
    stored_bytes: &[u8],
    exact_decoded_length: u64,
    limits: &MythCollisionLimits,
) -> Result<Vec<u8>, MythCollisionError> {
    validate_limits(limits)?;
    let operational_directory_limit = u64::from(limits.max_records_per_shard)
        .checked_mul(MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64)
        .ok_or_else(|| limit("limits/maxRecordsPerShard", "decoded limit overflows u64"))?;
    let maximum_decoded_length = operational_directory_limit
        .min(MYTH_COLLISION_MAX_DECODED_DIRECTORY_BYTES)
        .max(u64::from(
            limits.max_page_bytes.min(MYTH_COLLISION_MAX_PAGE_BYTES),
        ));
    if exact_decoded_length == 0 || exact_decoded_length > maximum_decoded_length {
        return Err(limit(
            "resource/decodedLength",
            "decoded resource length exceeds the schema or operational bound",
        ));
    }
    let output_length = usize::try_from(exact_decoded_length).map_err(|_| {
        limit(
            "resource/decodedLength",
            "decoded resource length does not fit this target's usize",
        )
    })?;
    match encoding {
        MythCollisionResourceEncoding::Identity => {
            if stored_bytes.len() != output_length {
                return Err(bounds(
                    "resource/identity",
                    "identity stored length differs from exact decoded length",
                ));
            }
            Ok(stored_bytes.to_vec())
        }
        MythCollisionResourceEncoding::ZstdFrameV1 => {
            validate_zstd_frame_v1(stored_bytes, exact_decoded_length)?;
            let decoded = zstd::bulk::decompress(stored_bytes, output_length).map_err(|error| {
                failure(
                    MythCollisionErrorCode::InvalidPage,
                    "resource/zstd",
                    format!("bounded Zstandard decode failed: {error}"),
                )
            })?;
            if decoded.len() != output_length {
                return Err(bounds(
                    "resource/decodedLength",
                    "Zstandard output differs from the exact authenticated decoded length",
                ));
            }
            Ok(decoded)
        }
    }
}

fn validate_zstd_frame_v1(
    stored_bytes: &[u8],
    exact_decoded_length: u64,
) -> Result<(), MythCollisionError> {
    if stored_bytes.len() < 6 || stored_bytes[0..4] != [0x28, 0xb5, 0x2f, 0xfd] {
        return Err(failure(
            MythCollisionErrorCode::InvalidPage,
            "resource/zstd/magic",
            "zstd-frame-v1 requires one standard Zstandard frame",
        ));
    }
    let frame_length =
        zstd::zstd_safe::find_frame_compressed_size(stored_bytes).map_err(|code| {
            failure(
                MythCollisionErrorCode::InvalidPage,
                "resource/zstd/frameLength",
                format!("invalid Zstandard frame: error code {code}"),
            )
        })?;
    if frame_length != stored_bytes.len() {
        return Err(noncanonical(
            "resource/zstd/frameLength",
            "Zstandard resource must contain exactly one frame without trailing or concatenated data",
        ));
    }
    let descriptor = stored_bytes[4];
    if descriptor & 0x18 != 0 {
        return Err(noncanonical(
            "resource/zstd/frameHeader",
            "reserved and unused Zstandard frame-header bits must be zero",
        ));
    }
    let single_segment = descriptor & 0x20 != 0;
    let dictionary_flag = descriptor & 0x03;
    let content_size_flag = descriptor >> 6;
    if dictionary_flag != 0 {
        return Err(noncanonical(
            "resource/zstd/dictionaryFlag",
            "zstd-frame-v1 requires the dictionary ID flag to be zero",
        ));
    }
    let mut cursor = 5_usize;
    let window_size = if single_segment {
        None
    } else {
        let window = *stored_bytes.get(cursor).ok_or_else(|| {
            failure(
                MythCollisionErrorCode::InvalidPage,
                "resource/zstd/windowDescriptor",
                "truncated Zstandard Window Descriptor",
            )
        })?;
        cursor += 1;
        let window_log = 10_u32 + u32::from(window >> 3);
        let window_base = 1_u64.checked_shl(window_log).ok_or_else(|| {
            limit(
                "resource/zstd/windowDescriptor",
                "Zstandard window shift overflows u64",
            )
        })?;
        Some(window_base + (window_base / 8) * u64::from(window & 7))
    };
    let content_size_bytes = match content_size_flag {
        0 if single_segment => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        3 => 8,
        _ => unreachable!(),
    };
    if content_size_bytes == 0 {
        return Err(noncanonical(
            "resource/zstd/contentSize",
            "zstd-frame-v1 must declare its exact decoded content size",
        ));
    }
    let mut frame_content_size =
        read_variable_u64(stored_bytes, cursor, content_size_bytes, "contentSize")?;
    if content_size_bytes == 2 {
        frame_content_size += 256;
    }
    if frame_content_size != exact_decoded_length {
        return Err(bounds(
            "resource/zstd/contentSize",
            "Zstandard declared content size differs from the exact authenticated decoded length",
        ));
    }
    let window_size = window_size.unwrap_or(frame_content_size);
    let maximum_window = exact_decoded_length
        .checked_next_power_of_two()
        .ok_or_else(|| {
            limit(
                "resource/zstd/windowSize",
                "rounded decoded resource size overflows u64",
            )
        })?;
    if window_size > maximum_window {
        return Err(limit(
            "resource/zstd/windowSize",
            "Zstandard frame requires a window larger than decoded size rounded up to a power of two",
        ));
    }
    Ok(())
}

fn read_variable_u64(
    bytes: &[u8],
    offset: usize,
    length: usize,
    field: &str,
) -> Result<u64, MythCollisionError> {
    let range = bytes.get(offset..offset + length).ok_or_else(|| {
        failure(
            MythCollisionErrorCode::InvalidPage,
            format!("resource/zstd/{field}"),
            "truncated Zstandard frame header",
        )
    })?;
    Ok(range
        .iter()
        .enumerate()
        .fold(0_u64, |value, (index, byte)| {
            value | (u64::from(*byte) << (8 * index))
        }))
}

/// Validates exact decoded `local-svo-v1` bytes after stored-byte integrity and
/// bounded resource decoding have completed.
fn parse_decoded_myth_collision_local_svo_page(
    metadata: MythCollisionStreamMetadata,
    descriptor: MythCollisionPageDescriptor,
    decoded_bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionLocalSvoPage, MythCollisionError> {
    validate_limits(limits)?;
    if decoded_bytes.len() != descriptor.decoded_byte_length() as usize
        || decoded_bytes.len() > limits.max_page_bytes as usize
        || decoded_bytes.len() > MYTH_COLLISION_MAX_PAGE_BYTES as usize
    {
        return Err(bounds(
            "page/decodedLength",
            "decoded local-SVO bytes differ from the exact bounded Directory claim",
        ));
    }
    if decoded_bytes.len() < LOCAL_SVO_HEADER_BYTES || decoded_bytes[0..8] != LOCAL_SVO_MAGIC {
        return Err(failure(
            MythCollisionErrorCode::InvalidPage,
            "page/header/magic",
            "local-SVO Page magic does not match",
        ));
    }
    if get_u16(decoded_bytes, 8) != LOCAL_SVO_VERSION {
        return Err(failure(
            MythCollisionErrorCode::UnsupportedVersion,
            "page/header/version",
            "local-SVO Page version is unsupported",
        ));
    }
    if get_u16(decoded_bytes, 10) != LOCAL_SVO_HEADER_BYTES as u16
        || decoded_bytes[12] != super::MYTH_COLLISION_LOCAL_SVO_DEPTH
        || decoded_bytes[13] != MYTH_COLLISION_LEAF_VOXELS_PER_AXIS as u8
        || decoded_bytes[14] != 4
    {
        return Err(noncanonical(
            "page/header/layout",
            "local-SVO Header length, tree depth, leaf edge, or node word size is not canonical",
        ));
    }
    if decoded_bytes[15] != 0 || decoded_bytes[24..32].iter().any(|byte| *byte != 0) {
        return Err(noncanonical(
            "page/header/reserved",
            "reserved local-SVO Header bytes must be zero",
        ));
    }
    let node_count = get_u32(decoded_bytes, 16);
    let mixed_leaf_count = get_u32(decoded_bytes, 20);
    if node_count != descriptor.node_count()
        || mixed_leaf_count != descriptor.mixed_leaf_count()
        || node_count == 0
        || node_count > MYTH_COLLISION_MAX_LOCAL_SVO_NODES
        || mixed_leaf_count > MYTH_COLLISION_MAX_MIXED_LEAVES
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidPage,
            "page/header/counts",
            "local-SVO counts differ from Directory values or exceed schema limits",
        ));
    }
    let nodes_end = LOCAL_SVO_HEADER_BYTES
        .checked_add(node_count as usize * 4)
        .ok_or_else(|| limit("page/nodeCount", "node byte range overflows usize"))?;
    let leaves_end = nodes_end
        .checked_add(mixed_leaf_count as usize * 8)
        .ok_or_else(|| {
            limit(
                "page/mixedLeafCount",
                "mixed-leaf byte range overflows usize",
            )
        })?;
    if leaves_end != decoded_bytes.len() {
        return Err(noncanonical(
            "page/decodedLength",
            "decoded Page has a gap, truncation, or trailing bytes",
        ));
    }
    let nodes = decoded_bytes[LOCAL_SVO_HEADER_BYTES..nodes_end]
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four-byte node")))
        .collect::<Vec<_>>();
    let mixed_leaves = decoded_bytes[nodes_end..leaves_end]
        .chunks_exact(8)
        .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("eight-byte leaf")))
        .collect::<Vec<_>>();
    if mixed_leaves
        .iter()
        .any(|mask| *mask == 0 || *mask == u64::MAX)
    {
        return Err(noncanonical(
            "page/mixedLeaves",
            "mixed Brick masks must be neither empty nor fully solid",
        ));
    }
    validate_local_svo_topology(&nodes, mixed_leaves.len())?;
    validate_local_svo_edge_padding(metadata, descriptor, &nodes, &mixed_leaves)?;
    Ok(MythCollisionLocalSvoPage::from_validated_parts(
        descriptor,
        nodes,
        mixed_leaves,
    ))
}

fn validate_local_svo_topology(
    nodes: &[u32],
    mixed_leaf_count: usize,
) -> Result<(), MythCollisionError> {
    let mut expected_next_node = 1_usize;
    let mut expected_mixed_leaf = 0_usize;
    let mut depths = vec![u8::MAX; nodes.len()];
    depths[0] = 0;
    for (node_index, word) in nodes.iter().copied().enumerate() {
        let depth = depths[node_index];
        if depth == u8::MAX {
            return Err(noncanonical(
                format!("page/nodes/{node_index}"),
                "node is unreachable from the local-SVO root",
            ));
        }
        if word == LOCAL_SVO_SOLID_WORD {
            continue;
        }
        let high = word >> 24;
        let pointer = (word & 0x00ff_ffff) as usize;
        if depth == super::MYTH_COLLISION_LOCAL_SVO_DEPTH {
            if high != 0 || pointer != expected_mixed_leaf || pointer >= mixed_leaf_count {
                return Err(noncanonical(
                    format!("page/nodes/{node_index}"),
                    "mixed leaves must reference every mask once in ascending BFS encounter order",
                ));
            }
            expected_mixed_leaf += 1;
            continue;
        }
        if high == 0 {
            return Err(noncanonical(
                format!("page/nodes/{node_index}"),
                "interior nodes require a nonzero child mask",
            ));
        }
        let child_count = high.count_ones() as usize;
        if pointer != expected_next_node
            || pointer <= node_index
            || pointer
                .checked_add(child_count)
                .is_none_or(|end| end > nodes.len())
        {
            return Err(noncanonical(
                format!("page/nodes/{node_index}"),
                "interior child range is not the next canonical contiguous BFS range",
            ));
        }
        if high == 0xff
            && nodes[pointer..pointer + child_count]
                .iter()
                .all(|child| *child == LOCAL_SVO_SOLID_WORD)
        {
            return Err(noncanonical(
                format!("page/nodes/{node_index}"),
                "fully solid children must collapse to one solid-subtree word",
            ));
        }
        let child_depth = depth.checked_add(1).ok_or_else(|| {
            failure(
                MythCollisionErrorCode::InvalidPage,
                "page/topology",
                "local-SVO depth overflows u8",
            )
        })?;
        depths[pointer..pointer + child_count].fill(child_depth);
        expected_next_node += child_count;
    }
    if expected_next_node != nodes.len() || expected_mixed_leaf != mixed_leaf_count {
        return Err(noncanonical(
            "page/topology",
            "local-SVO contains unreachable nodes or unreferenced mixed leaves",
        ));
    }
    if nodes.len() == 1 && nodes[0] == LOCAL_SVO_SOLID_WORD {
        return Err(noncanonical(
            "page/topology",
            "mixed Page decodes to a fully solid tile; it must use an inline solid record",
        ));
    }
    Ok(())
}

fn validate_local_svo_edge_padding(
    metadata: MythCollisionStreamMetadata,
    descriptor: MythCollisionPageDescriptor,
    nodes: &[u32],
    mixed_leaves: &[u64],
) -> Result<(), MythCollisionError> {
    let grid = metadata.lattice().grid_voxel_count();
    let tile = descriptor.tile().as_array();
    let tile_origin = tile.map(|value| value * MYTH_COLLISION_TILE_VOXELS_PER_AXIS);
    let valid = [
        grid[0]
            .saturating_sub(tile_origin[0])
            .min(MYTH_COLLISION_TILE_VOXELS_PER_AXIS),
        grid[1]
            .saturating_sub(tile_origin[1])
            .min(MYTH_COLLISION_TILE_VOXELS_PER_AXIS),
        grid[2]
            .saturating_sub(tile_origin[2])
            .min(MYTH_COLLISION_TILE_VOXELS_PER_AXIS),
    ];
    if valid == [MYTH_COLLISION_TILE_VOXELS_PER_AXIS; 3] {
        return Ok(());
    }
    validate_node_padding(
        nodes,
        mixed_leaves,
        0,
        0,
        [0, 0, 0],
        MYTH_COLLISION_TILE_VOXELS_PER_AXIS,
        valid,
    )
}

fn validate_node_padding(
    nodes: &[u32],
    mixed_leaves: &[u64],
    node_index: usize,
    depth: u8,
    origin: [u32; 3],
    edge: u32,
    valid: [u32; 3],
) -> Result<(), MythCollisionError> {
    let word = nodes[node_index];
    let wholly_inside = (0..3).all(|axis| origin[axis] + edge <= valid[axis]);
    if wholly_inside {
        return Ok(());
    }
    let wholly_outside = (0..3).any(|axis| origin[axis] >= valid[axis]);
    if word == LOCAL_SVO_SOLID_WORD {
        if wholly_outside || !wholly_inside {
            return Err(noncanonical(
                format!("page/nodes/{node_index}"),
                "solid subtree occupies padding voxels beyond gridVoxelCount",
            ));
        }
        return Ok(());
    }
    if depth == super::MYTH_COLLISION_LOCAL_SVO_DEPTH {
        let mask = mixed_leaves[(word & 0x00ff_ffff) as usize];
        for z in 0..4_u32 {
            for y in 0..4_u32 {
                for x in 0..4_u32 {
                    let occupied = mask & (1_u64 << (x + 4 * y + 16 * z)) != 0;
                    if occupied
                        && (origin[0] + x >= valid[0]
                            || origin[1] + y >= valid[1]
                            || origin[2] + z >= valid[2])
                    {
                        return Err(noncanonical(
                            "page/mixedLeaves",
                            "mixed Brick occupies a padding voxel beyond gridVoxelCount",
                        ));
                    }
                }
            }
        }
        return Ok(());
    }
    if wholly_outside {
        return Err(noncanonical(
            format!("page/nodes/{node_index}"),
            "local-SVO contains an occupied node wholly beyond gridVoxelCount",
        ));
    }
    let mask = (word >> 24) as u8;
    let first = (word & 0x00ff_ffff) as usize;
    let child_edge = edge / 2;
    let mut rank = 0_usize;
    for octant in 0..8_u8 {
        if mask & (1 << octant) == 0 {
            continue;
        }
        let child_origin = [
            origin[0] + u32::from(octant & 1) * child_edge,
            origin[1] + u32::from((octant >> 1) & 1) * child_edge,
            origin[2] + u32::from((octant >> 2) & 1) * child_edge,
        ];
        validate_node_padding(
            nodes,
            mixed_leaves,
            first + rank,
            depth + 1,
            child_origin,
            child_edge,
            valid,
        )?;
        rank += 1;
    }
    Ok(())
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MetadataWire {
    kind: String,
    #[serde(rename = "schemaVersion")]
    schema_version: String,
    #[serde(rename = "coordinateSpace")]
    coordinate_space: String,
    lattice: LatticeWire,
    source: SourceWire,
    #[serde(rename = "recipeSha256")]
    recipe_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LatticeWire {
    origin: [f32; 3],
    #[serde(rename = "voxelSize")]
    voxel_size: f32,
    #[serde(rename = "gridVoxelCount")]
    grid_voxel_count: [u32; 3],
    #[serde(rename = "leafVoxelsPerAxis")]
    leaf_voxels_per_axis: u8,
    #[serde(rename = "tileBlocksPerAxis")]
    tile_blocks_per_axis: u8,
    #[serde(rename = "outsideGrid")]
    outside_grid: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SourceWire {
    kind: String,
    #[serde(rename = "indexSha256")]
    index_sha256: String,
    #[serde(rename = "selectionProfile")]
    selection_profile: String,
}

struct CanonicalFormatter;

impl serde_json::ser::Formatter for CanonicalFormatter {
    fn write_f32<W>(&mut self, writer: &mut W, value: f32) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(zmij::Buffer::new().format_finite(value).as_bytes())
    }

    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(zmij::Buffer::new().format_finite(value).as_bytes())
    }
}

fn parse_canonical_metadata(
    bytes: &[u8],
) -> Result<MythCollisionStreamMetadata, MythCollisionError> {
    let wire: MetadataWire = serde_json::from_slice(bytes).map_err(|error| {
        failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata",
            error.to_string(),
        )
    })?;
    let mut canonical = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut canonical, CanonicalFormatter);
    wire.serialize(&mut serializer).map_err(|error| {
        failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata",
            error.to_string(),
        )
    })?;
    canonical.push(b'\n');
    if canonical != bytes {
        return Err(noncanonical(
            "metadata",
            "Metadata is not exact canonical JSON with one trailing line feed",
        ));
    }
    if wire.kind != MYTH_COLLISION_STREAM_KIND
        || wire.schema_version != MYTH_COLLISION_STREAM_SCHEMA_VERSION
        || wire.coordinate_space != MYTH_COLLISION_COORDINATE_SPACE
    {
        return Err(failure(
            MythCollisionErrorCode::UnsupportedVersion,
            "metadata/identity",
            "logical kind, schemaVersion, or coordinateSpace is unsupported",
        ));
    }
    if wire.lattice.leaf_voxels_per_axis != MYTH_COLLISION_LEAF_VOXELS_PER_AXIS as u8
        || wire.lattice.tile_blocks_per_axis != MYTH_COLLISION_TILE_BLOCKS_PER_AXIS as u8
        || wire.lattice.outside_grid != "solid"
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata/lattice",
            "MCS 0.1 requires 4-voxel leaves, 16 blocks per tile, and solid outsideGrid",
        ));
    }
    if wire
        .lattice
        .origin
        .iter()
        .any(|value| !canonical_f32(*value))
        || !canonical_f32(wire.lattice.voxel_size)
        || wire.lattice.voxel_size <= 0.0
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata/lattice",
            "origin and positive voxelSize must be finite binary32 values without negative zero",
        ));
    }
    let mut tile_count = [0_u32; 3];
    for (axis, voxel_count) in wire.lattice.grid_voxel_count.iter().copied().enumerate() {
        if voxel_count == 0 || voxel_count > MYTH_COLLISION_MAX_GRID_VOXELS_PER_AXIS {
            return Err(limit(
                format!("metadata/lattice/gridVoxelCount/{axis}"),
                "grid voxel count exceeds 1..=2^27",
            ));
        }
        tile_count[axis] = voxel_count
            .checked_add(MYTH_COLLISION_TILE_VOXELS_PER_AXIS - 1)
            .ok_or_else(|| bounds("metadata/lattice/gridVoxelCount", "tile ceiling overflows"))?
            / MYTH_COLLISION_TILE_VOXELS_PER_AXIS;
        if tile_count[axis] > MYTH_COLLISION_MAX_TILES_PER_AXIS {
            return Err(limit(
                "metadata/lattice/tileCount",
                "derived tile count exceeds unsigned 21-bit coordinates",
            ));
        }
    }
    if wire.source.kind != MYTH_COLLISION_SOURCE_KIND
        || wire.source.selection_profile != MYTH_COLLISION_SOURCE_SELECTION_PROFILE
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata/source",
            "MGS source kind or selection profile is unsupported",
        ));
    }
    let source_digest = parse_hex_digest(&wire.source.index_sha256, "metadata/source/indexSha256")?;
    let recipe_digest = parse_hex_digest(&wire.recipe_sha256, "metadata/recipeSha256")?;
    if source_digest.is_zero() || recipe_digest.is_zero() {
        return Err(failure(
            MythCollisionErrorCode::InvalidMetadata,
            "metadata/digest",
            "source and recipe digests must contain actual non-placeholder identities",
        ));
    }
    Ok(MythCollisionStreamMetadata::from_validated_parts(
        MythCollisionLattice::from_validated_parts(
            wire.lattice.origin,
            wire.lattice.voxel_size,
            wire.lattice.grid_voxel_count,
            tile_count,
        ),
        MythCollisionSourceBinding::from_validated_parts(source_digest),
        recipe_digest,
    ))
}

fn parse_root(
    bytes: &[u8],
    header: MythCollisionPackedHeader,
    limits: &MythCollisionLimits,
) -> Result<Vec<MythCollisionDirectoryShardDescriptor>, MythCollisionError> {
    let mut shards = Vec::with_capacity(header.shard_count as usize);
    let mut total_records = 0_u64;
    let mut previous_last = None;
    let mut expected_offset = align_up(header.root_range.end())?;
    for (index, record) in bytes
        .chunks_exact(MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES)
        .enumerate()
    {
        let field = |suffix: &str| format!("root/{index}/{suffix}");
        let first = get_u64(record, 0);
        let last = get_u64(record, 8);
        if first > last || first >> 63 != 0 || last >> 63 != 0 {
            return Err(failure(
                MythCollisionErrorCode::InvalidRoot,
                field("tileMorton"),
                "Root Morton interval is invalid or sets bit 63",
            ));
        }
        if previous_last.is_some_and(|value| value >= first) {
            return Err(failure(
                MythCollisionErrorCode::Overlap,
                field("tileMorton"),
                "Root Morton intervals must be strictly ordered and non-overlapping",
            ));
        }
        previous_last = Some(last);
        let stored_offset = get_u64(record, 16);
        let stored_length = get_u64(record, 24);
        if stored_offset != expected_offset
            || !stored_offset.is_multiple_of(MYTH_COLLISION_PACKED_ALIGNMENT)
        {
            return Err(noncanonical(
                field("storedRange/offset"),
                format!("Directory Shard must begin at canonical offset {expected_offset}"),
            ));
        }
        let stored_range = checked_range(
            stored_offset,
            stored_length,
            header.file_length,
            field("storedRange"),
        )?;
        expected_offset = align_up(stored_range.end())?;
        let record_count = get_u32(record, 40);
        if record_count == 0
            || record_count > MYTH_COLLISION_MAX_RECORDS_PER_SHARD
            || record_count > limits.max_records_per_shard
        {
            return Err(limit(
                field("recordCount"),
                "record count exceeds its bound",
            ));
        }
        let decoded_length = get_u64(record, 32);
        let expected_decoded_length =
            u64::from(record_count) * MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64;
        if decoded_length != expected_decoded_length {
            return Err(noncanonical(
                field("decodedLength"),
                "decoded Directory length must equal recordCount * 80",
            ));
        }
        let encoding = parse_directory_encoding(get_u16(record, 44), field("encoding"))?;
        if get_u16(record, 46) != MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u16 {
            return Err(noncanonical(
                field("recordLength"),
                "decoded Directory Record length must be 80",
            ));
        }
        if encoding == MythCollisionResourceEncoding::Identity
            && stored_range.length() != decoded_length
        {
            return Err(noncanonical(
                field("storedLength"),
                "identity Directory stored and decoded lengths must match",
            ));
        }
        total_records = total_records
            .checked_add(u64::from(record_count))
            .ok_or_else(|| limit(field("recordCount"), "record sum overflows u64"))?;
        let digest = read_digest(record, 48);
        shards.push(MythCollisionDirectoryShardDescriptor::from_validated_parts(
            MythCollisionDirectoryShardId::new(index as u32),
            first,
            last,
            stored_range,
            decoded_length,
            record_count,
            encoding,
            digest,
        ));
    }
    if shards.len() != header.shard_count as usize || total_records != header.directory_record_count
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidRoot,
            "root/counts",
            "Root fixed-record count or record sum differs from Header",
        ));
    }
    let directory_end = shards
        .last()
        .expect("Header requires one shard")
        .stored_range()
        .end();
    if header.mixed_page_count == 0 {
        if directory_end != header.file_length {
            return Err(bounds(
                "fileLength",
                "all-solid MCS contains trailing bytes after its final Directory Shard",
            ));
        }
    } else if align_up(directory_end)? >= header.file_length {
        return Err(bounds(
            "fileLength",
            "mixed MCS does not contain its declared Page payload region",
        ));
    }
    Ok(shards)
}

fn parse_decoded_directory(
    index: &MythCollisionStreamIndex,
    descriptor: MythCollisionDirectoryShardDescriptor,
    bytes: &[u8],
    limits: &MythCollisionLimits,
) -> Result<MythCollisionDirectoryShard, MythCollisionError> {
    let tile_count = index.metadata().lattice().tile_count();
    let payload_floor = align_up(
        index
            .directory_shards()
            .last()
            .expect("validated index has a shard")
            .stored_range()
            .end(),
    )?;
    let mut tiles = Vec::with_capacity(descriptor.record_count() as usize);
    let mut previous_key = None;
    let mut previous_page_end = None;
    for (record_index, record) in bytes
        .chunks_exact(MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES)
        .enumerate()
    {
        let field = |suffix: &str| format!("directory/{record_index}/{suffix}");
        let tile_morton = get_u64(record, 0);
        let coordinates = [get_u32(record, 8), get_u32(record, 12), get_u32(record, 16)];
        if coordinates
            .iter()
            .enumerate()
            .any(|(axis, value)| *value >= tile_count[axis])
        {
            return Err(bounds(
                field("coordinate"),
                "tile lies outside the lattice-derived grid",
            ));
        }
        let coordinate = MythCollisionTileCoord::from_validated_parts(
            coordinates[0],
            coordinates[1],
            coordinates[2],
        );
        if tile_morton >> 63 != 0 || myth_collision_tile_morton(coordinate) != tile_morton {
            return Err(failure(
                MythCollisionErrorCode::InvalidDirectory,
                field("tileMorton"),
                "stored Morton key is not the canonical X/Y/Z interleave",
            ));
        }
        let key = (tile_morton, coordinates[0], coordinates[1], coordinates[2]);
        if previous_key.is_some_and(|previous| previous >= key) {
            return Err(noncanonical(
                field("tileMorton"),
                "Directory Records must be globally Morton/X/Y/Z ordered and unique",
            ));
        }
        previous_key = Some(key);
        let kind = record[20];
        let encoding_value = record[21];
        if get_u16(record, 22) != 0 {
            return Err(noncanonical(field("flags"), "Directory flags must be zero"));
        }
        let stored_offset = get_u64(record, 24);
        let stored_length = get_u32(record, 32);
        let decoded_length = get_u32(record, 36);
        let digest = read_digest(record, 40);
        let node_count = get_u32(record, 72);
        let mixed_leaf_count = get_u32(record, 76);
        let occupancy = match kind {
            TILE_KIND_SOLID => {
                if encoding_value != PAYLOAD_ENCODING_IDENTITY
                    || stored_offset != 0
                    || stored_length != 0
                    || decoded_length != 0
                    || !digest.is_zero()
                    || node_count != 0
                    || mixed_leaf_count != 0
                {
                    return Err(noncanonical(
                        field("solid"),
                        "solid record payload fields and digest must all be zero",
                    ));
                }
                MythCollisionTileOccupancy::Solid
            }
            TILE_KIND_MIXED => {
                let encoding = parse_payload_encoding(encoding_value, field("encoding"))?;
                if stored_length == 0
                    || stored_length > MYTH_COLLISION_MAX_PAGE_BYTES
                    || stored_length > limits.max_page_bytes
                    || decoded_length == 0
                    || decoded_length > MYTH_COLLISION_MAX_PAGE_BYTES
                    || decoded_length > limits.max_page_bytes
                    || node_count == 0
                    || node_count > MYTH_COLLISION_MAX_LOCAL_SVO_NODES
                    || mixed_leaf_count > MYTH_COLLISION_MAX_MIXED_LEAVES
                {
                    return Err(limit(
                        field("page"),
                        "mixed Page length or local-SVO count exceeds its bound",
                    ));
                }
                let exact_decoded = 32_u32
                    .checked_add(
                        node_count
                            .checked_mul(4)
                            .ok_or_else(|| limit(field("nodeCount"), "length overflows"))?,
                    )
                    .and_then(|value| value.checked_add(mixed_leaf_count.checked_mul(8)?))
                    .ok_or_else(|| {
                        limit(field("decodedLength"), "decoded Page length overflows")
                    })?;
                if decoded_length != exact_decoded {
                    return Err(noncanonical(
                        field("decodedLength"),
                        "decoded Page length must equal 32 + 4*nodeCount + 8*mixedLeafCount",
                    ));
                }
                if encoding == MythCollisionResourceEncoding::Identity
                    && stored_length != decoded_length
                {
                    return Err(noncanonical(
                        field("storedLength"),
                        "identity Page stored and decoded lengths must match",
                    ));
                }
                if !stored_offset.is_multiple_of(MYTH_COLLISION_PACKED_ALIGNMENT)
                    || stored_offset < payload_floor
                {
                    return Err(noncanonical(
                        field("storedOffset"),
                        "mixed Page offset must be aligned and follow all Directory Shards",
                    ));
                }
                let range = checked_range(
                    stored_offset,
                    u64::from(stored_length),
                    index.file_length(),
                    field("storedRange"),
                )?;
                if previous_page_end.is_some_and(|end| end > range.offset()) {
                    return Err(failure(
                        MythCollisionErrorCode::Overlap,
                        field("storedRange"),
                        "mixed Page ranges overlap or are not in Directory order",
                    ));
                }
                previous_page_end = Some(range.end());
                MythCollisionTileOccupancy::Mixed(
                    MythCollisionPageDescriptor::from_validated_parts(
                        index.trusted_index_digest(),
                        coordinate,
                        tile_morton,
                        encoding,
                        range,
                        decoded_length,
                        digest,
                        node_count,
                        mixed_leaf_count,
                    ),
                )
            }
            0 => {
                return Err(noncanonical(
                    field("kind"),
                    "empty tiles must be omitted from the authenticated Directory",
                ));
            }
            _ => {
                return Err(failure(
                    MythCollisionErrorCode::InvalidDirectory,
                    field("kind"),
                    format!("unknown tile kind {kind}"),
                ));
            }
        };
        tiles.push(MythCollisionTileDescriptor::from_validated_parts(
            coordinate,
            tile_morton,
            occupancy,
        ));
    }
    if tiles.len() != descriptor.record_count() as usize
        || tiles.first().map(|tile| tile.tile_morton()) != Some(descriptor.first_tile_morton())
        || tiles.last().map(|tile| tile.tile_morton()) != Some(descriptor.last_tile_morton())
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidDirectory,
            "directory/bounds",
            "decoded record count or first/last key differs from its Root descriptor",
        ));
    }
    Ok(MythCollisionDirectoryShard::from_validated_parts(
        index.trusted_index_digest(),
        descriptor,
        tiles,
    ))
}

fn parse_directory_encoding(
    value: u16,
    field: impl Into<String>,
) -> Result<MythCollisionResourceEncoding, MythCollisionError> {
    match value {
        DIRECTORY_ENCODING_IDENTITY => Ok(MythCollisionResourceEncoding::Identity),
        DIRECTORY_ENCODING_ZSTD_V1 => Ok(MythCollisionResourceEncoding::ZstdFrameV1),
        _ => Err(failure(
            MythCollisionErrorCode::InvalidRoot,
            field,
            format!("unknown Directory encoding {value}"),
        )),
    }
}

fn parse_payload_encoding(
    value: u8,
    field: impl Into<String>,
) -> Result<MythCollisionResourceEncoding, MythCollisionError> {
    match value {
        PAYLOAD_ENCODING_IDENTITY => Ok(MythCollisionResourceEncoding::Identity),
        PAYLOAD_ENCODING_ZSTD_V1 => Ok(MythCollisionResourceEncoding::ZstdFrameV1),
        _ => Err(failure(
            MythCollisionErrorCode::InvalidPage,
            field,
            format!("unknown Page resource encoding {value}"),
        )),
    }
}

fn parse_hex_digest(value: &str, field: &str) -> Result<MythCollisionDigest, MythCollisionError> {
    if value.len() != SHA256_HEX_LENGTH
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(failure(
            MythCollisionErrorCode::InvalidMetadata,
            field,
            "SHA-256 must contain exactly 64 lowercase hexadecimal digits",
        ));
    }
    let mut bytes = [0_u8; 32];
    for (index, pair) in value.as_bytes().chunks_exact(2).enumerate() {
        bytes[index] = (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]);
    }
    Ok(MythCollisionDigest::new(bytes))
}

fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => unreachable!("validated lowercase hexadecimal byte"),
    }
}

fn canonical_f32(value: f32) -> bool {
    value.is_finite() && value.to_bits() != (-0.0_f32).to_bits()
}

fn validate_limits(limits: &MythCollisionLimits) -> Result<(), MythCollisionError> {
    if limits.max_file_bytes == 0
        || limits.max_metadata_bytes == 0
        || limits.max_directory_shards == 0
        || limits.max_directory_records == 0
        || limits.max_records_per_shard == 0
        || limits.max_page_bytes == 0
        || limits.max_closure_shards == 0
        || limits.max_closure_pages == 0
        || limits.max_full_validation_pages == 0
        || limits.max_full_validation_decoded_bytes == 0
    {
        return Err(limit("limits", "all operational limits must be nonzero"));
    }
    Ok(())
}

fn exact_slice(
    bytes: &[u8],
    range: MythCollisionByteRange,
    field: &str,
) -> Result<(), MythCollisionError> {
    if u64::try_from(bytes.len()).ok() != Some(range.length()) {
        return Err(bounds(
            field,
            "slice length differs from its exact range length",
        ));
    }
    Ok(())
}

fn absolute_slice<'a>(
    bytes: &'a [u8],
    range: MythCollisionByteRange,
    field: &str,
) -> Result<&'a [u8], MythCollisionError> {
    let start = usize::try_from(range.offset())
        .map_err(|_| bounds(field, "range offset does not fit this target's usize"))?;
    let end = usize::try_from(range.end())
        .map_err(|_| bounds(field, "range end does not fit this target's usize"))?;
    bytes
        .get(start..end)
        .ok_or_else(|| bounds(field, "range lies outside resident Packed bytes"))
}

fn validate_zero_padding(
    bytes: &[u8],
    start: u64,
    end: u64,
    field: &str,
) -> Result<(), MythCollisionError> {
    let start = usize::try_from(start)
        .map_err(|_| bounds(field, "padding offset does not fit this target's usize"))?;
    let end = usize::try_from(end)
        .map_err(|_| bounds(field, "padding end does not fit this target's usize"))?;
    let padding = bytes
        .get(start..end)
        .ok_or_else(|| bounds(field, "padding range lies outside resident Packed bytes"))?;
    if padding.iter().any(|byte| *byte != 0) {
        return Err(noncanonical(
            field,
            "canonical alignment padding must be zero",
        ));
    }
    Ok(())
}

fn checked_range(
    offset: u64,
    length: u64,
    file_length: u64,
    field: impl Into<String>,
) -> Result<MythCollisionByteRange, MythCollisionError> {
    let field = field.into();
    if length == 0 {
        return Err(bounds(field, "range must be nonzero"));
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| bounds(&field, "offset plus length overflows u64"))?;
    if end > file_length {
        return Err(bounds(field, "range lies outside fileLength"));
    }
    Ok(MythCollisionByteRange::from_validated_parts(offset, length))
}

fn align_up(value: u64) -> Result<u64, MythCollisionError> {
    value
        .checked_add(MYTH_COLLISION_PACKED_ALIGNMENT - 1)
        .map(|value| value & !(MYTH_COLLISION_PACKED_ALIGNMENT - 1))
        .ok_or_else(|| bounds("alignment", "aligned offset overflows u64"))
}

fn verify_digest(
    expected: MythCollisionDigest,
    bytes: &[u8],
    field: &str,
) -> Result<(), MythCollisionError> {
    let actual: [u8; 32] = Sha256::digest(bytes).into();
    if actual != expected.bytes() {
        return Err(failure(
            MythCollisionErrorCode::Integrity,
            field,
            "SHA-256 digest does not match authenticated bytes",
        ));
    }
    Ok(())
}

fn invalid_header(field: impl Into<String>, message: impl Into<String>) -> MythCollisionError {
    failure(MythCollisionErrorCode::InvalidHeader, field, message)
}

fn noncanonical(field: impl Into<String>, message: impl Into<String>) -> MythCollisionError {
    failure(MythCollisionErrorCode::NonCanonical, field, message)
}

fn limit(field: impl Into<String>, message: impl Into<String>) -> MythCollisionError {
    failure(MythCollisionErrorCode::LimitExceeded, field, message)
}

fn bounds(field: impl Into<String>, message: impl Into<String>) -> MythCollisionError {
    failure(MythCollisionErrorCode::Bounds, field, message)
}

fn failure(
    code: MythCollisionErrorCode,
    field: impl Into<String>,
    message: impl Into<String>,
) -> MythCollisionError {
    MythCollisionError::new(code, field, message)
}

fn read_digest(bytes: &[u8], offset: usize) -> MythCollisionDigest {
    MythCollisionDigest::new(
        bytes[offset..offset + 32]
            .try_into()
            .expect("fixed digest field"),
    )
}

fn get_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("fixed field"))
}

fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed field"))
}

fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("fixed field"))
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

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE_DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const RECIPE_DIGEST: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    struct Fixture {
        header: [u8; MYTH_COLLISION_PACKED_HEADER_BYTES],
        metadata: Vec<u8>,
        root: Vec<u8>,
        directory: Vec<u8>,
        page: Vec<u8>,
        file_length: u64,
    }

    impl Fixture {
        fn packed_bytes(&self) -> Vec<u8> {
            let mut bytes = vec![0_u8; self.file_length as usize];
            bytes[..self.header.len()].copy_from_slice(&self.header);
            let metadata_offset = get_u64(&self.header, 24) as usize;
            bytes[metadata_offset..metadata_offset + self.metadata.len()]
                .copy_from_slice(&self.metadata);
            let root_offset = get_u64(&self.header, 40) as usize;
            bytes[root_offset..root_offset + self.root.len()].copy_from_slice(&self.root);
            let directory_offset = get_u64(&self.root, 16) as usize;
            bytes[directory_offset..directory_offset + self.directory.len()]
                .copy_from_slice(&self.directory);
            if !self.page.is_empty() {
                let mixed = MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES;
                let page_offset = get_u64(&self.directory, mixed + 24) as usize;
                bytes[page_offset..page_offset + self.page.len()].copy_from_slice(&self.page);
            }
            bytes
        }
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    fn put_digest(bytes: &mut [u8], offset: usize, digest: [u8; 32]) {
        bytes[offset..offset + 32].copy_from_slice(&digest);
    }

    fn metadata_bytes() -> Vec<u8> {
        format!(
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
        .into_bytes()
    }

    fn local_svo_page() -> Vec<u8> {
        let mut bytes = vec![0_u8; 32 + 5 * 4 + 8];
        bytes[0..8].copy_from_slice(&LOCAL_SVO_MAGIC);
        put_u16(&mut bytes, 8, LOCAL_SVO_VERSION);
        put_u16(&mut bytes, 10, LOCAL_SVO_HEADER_BYTES as u16);
        bytes[12] = super::super::MYTH_COLLISION_LOCAL_SVO_DEPTH;
        bytes[13] = MYTH_COLLISION_LEAF_VOXELS_PER_AXIS as u8;
        bytes[14] = 4;
        put_u32(&mut bytes, 16, 5);
        put_u32(&mut bytes, 20, 1);
        put_u32(&mut bytes, 32, 0x0100_0001);
        put_u32(&mut bytes, 36, 0x0100_0002);
        put_u32(&mut bytes, 40, 0x0100_0003);
        put_u32(&mut bytes, 44, 0x0100_0004);
        put_u32(&mut bytes, 48, 0);
        put_u64(&mut bytes, 52, 1);
        bytes
    }

    fn fixture() -> Fixture {
        let metadata = metadata_bytes();
        let root_offset =
            align_up(MYTH_COLLISION_PACKED_HEADER_BYTES as u64 + metadata.len() as u64).unwrap();
        let root_length = MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u64;
        let directory_offset = align_up(root_offset + root_length).unwrap();
        let directory_length = 2 * MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64;
        let page_offset = align_up(directory_offset + directory_length).unwrap();
        let page = local_svo_page();
        let file_length = page_offset + page.len() as u64;

        let mut directory = vec![0_u8; directory_length as usize];
        put_u64(&mut directory, 0, 0);
        put_u32(&mut directory, 8, 0);
        put_u32(&mut directory, 12, 0);
        put_u32(&mut directory, 16, 0);
        directory[20] = TILE_KIND_SOLID;
        directory[21] = PAYLOAD_ENCODING_IDENTITY;

        let mixed = MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES;
        put_u64(&mut directory, mixed, 1);
        put_u32(&mut directory, mixed + 8, 1);
        put_u32(&mut directory, mixed + 12, 0);
        put_u32(&mut directory, mixed + 16, 0);
        directory[mixed + 20] = TILE_KIND_MIXED;
        directory[mixed + 21] = PAYLOAD_ENCODING_IDENTITY;
        put_u64(&mut directory, mixed + 24, page_offset);
        put_u32(&mut directory, mixed + 32, page.len() as u32);
        put_u32(&mut directory, mixed + 36, page.len() as u32);
        put_digest(&mut directory, mixed + 40, sha256(&page));
        put_u32(&mut directory, mixed + 72, 5);
        put_u32(&mut directory, mixed + 76, 1);

        let mut root = vec![0_u8; root_length as usize];
        put_u64(&mut root, 0, 0);
        put_u64(&mut root, 8, 1);
        put_u64(&mut root, 16, directory_offset);
        put_u64(&mut root, 24, directory_length);
        put_u64(&mut root, 32, directory_length);
        put_u32(&mut root, 40, 2);
        put_u16(&mut root, 44, DIRECTORY_ENCODING_IDENTITY);
        put_u16(
            &mut root,
            46,
            MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u16,
        );
        put_digest(&mut root, 48, sha256(&directory));

        let header = MythCollisionPackedHeader {
            shard_count: 1,
            metadata_range: MythCollisionByteRange::from_validated_parts(
                MYTH_COLLISION_PACKED_HEADER_BYTES as u64,
                metadata.len() as u64,
            ),
            root_range: MythCollisionByteRange::from_validated_parts(root_offset, root_length),
            file_length,
            directory_record_count: 2,
            mixed_page_count: 1,
        }
        .to_bytes();
        Fixture {
            header,
            metadata,
            root,
            directory,
            page,
            file_length,
        }
    }

    fn cross_shard_overlapping_pages_fixture() -> (MythCollisionStreamIndex, Vec<u8>) {
        let metadata = metadata_bytes();
        let root_offset =
            align_up(MYTH_COLLISION_PACKED_HEADER_BYTES as u64 + metadata.len() as u64).unwrap();
        let root_length = 2 * MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES as u64;
        let first_directory_offset = align_up(root_offset + root_length).unwrap();
        let second_directory_offset =
            align_up(first_directory_offset + MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64)
                .unwrap();
        let page_offset =
            align_up(second_directory_offset + MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u64)
                .unwrap();
        let page = local_svo_page();
        let file_length = page_offset + page.len() as u64;

        let mut directories = [
            vec![0_u8; MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES],
            vec![0_u8; MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES],
        ];
        for (index, directory) in directories.iter_mut().enumerate() {
            put_u64(directory, 0, index as u64);
            put_u32(directory, 8, index as u32);
            directory[20] = TILE_KIND_MIXED;
            directory[21] = PAYLOAD_ENCODING_IDENTITY;
            // Deliberately repeat the same physical Page across Shards. Each
            // Shard is locally valid; only a full global scan can reject it.
            put_u64(directory, 24, page_offset);
            put_u32(directory, 32, page.len() as u32);
            put_u32(directory, 36, page.len() as u32);
            put_digest(directory, 40, sha256(&page));
            put_u32(directory, 72, 5);
            put_u32(directory, 76, 1);
        }

        let mut root = vec![0_u8; root_length as usize];
        for (index, (directory, offset)) in directories
            .iter()
            .zip([first_directory_offset, second_directory_offset])
            .enumerate()
        {
            let record = index * MYTH_COLLISION_PACKED_ROOT_RECORD_BYTES;
            put_u64(&mut root, record, index as u64);
            put_u64(&mut root, record + 8, index as u64);
            put_u64(&mut root, record + 16, offset);
            put_u64(&mut root, record + 24, directory.len() as u64);
            put_u64(&mut root, record + 32, directory.len() as u64);
            put_u32(&mut root, record + 40, 1);
            put_u16(&mut root, record + 44, DIRECTORY_ENCODING_IDENTITY);
            put_u16(
                &mut root,
                record + 46,
                MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES as u16,
            );
            put_digest(&mut root, record + 48, sha256(directory));
        }
        let header = MythCollisionPackedHeader {
            shard_count: 2,
            metadata_range: MythCollisionByteRange::from_validated_parts(
                MYTH_COLLISION_PACKED_HEADER_BYTES as u64,
                metadata.len() as u64,
            ),
            root_range: MythCollisionByteRange::from_validated_parts(root_offset, root_length),
            file_length,
            directory_record_count: 2,
            mixed_page_count: 2,
        }
        .to_bytes();

        let mut packed = vec![0_u8; file_length as usize];
        packed[..header.len()].copy_from_slice(&header);
        packed[MYTH_COLLISION_PACKED_HEADER_BYTES
            ..MYTH_COLLISION_PACKED_HEADER_BYTES + metadata.len()]
            .copy_from_slice(&metadata);
        packed[root_offset as usize..(root_offset + root_length) as usize].copy_from_slice(&root);
        for (directory, offset) in directories
            .iter()
            .zip([first_directory_offset, second_directory_offset])
        {
            packed[offset as usize..offset as usize + directory.len()].copy_from_slice(directory);
        }
        packed[page_offset as usize..page_offset as usize + page.len()].copy_from_slice(&page);
        let index = parse_myth_collision_packed_bootstrap(
            &header,
            &metadata,
            &root,
            file_length,
            myth_collision_packed_index_digest(&header, &metadata, &root),
            &MythCollisionLimits::default(),
        )
        .unwrap();
        (index, packed)
    }

    fn parse_fixture(fixture: &Fixture) -> Result<MythCollisionStreamIndex, MythCollisionError> {
        parse_myth_collision_packed_bootstrap(
            &fixture.header,
            &fixture.metadata,
            &fixture.root,
            fixture.file_length,
            myth_collision_packed_index_digest(&fixture.header, &fixture.metadata, &fixture.root),
            &MythCollisionLimits::default(),
        )
    }

    fn resign_directory(fixture: &mut Fixture) {
        put_digest(&mut fixture.root, 48, sha256(&fixture.directory));
    }

    #[test]
    fn canonical_bootstrap_directory_and_page_closure_validate() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let header = parse_myth_collision_packed_header(&fixture.header, &limits).unwrap();
        assert_eq!(header.to_bytes(), fixture.header);
        let index = parse_fixture(&fixture).unwrap();
        assert_eq!(index.metadata().lattice().tile_count(), [8, 3, 8]);
        assert_eq!(index.directory_record_count(), 2);
        let shard = parse_myth_collision_directory_shard(
            &index,
            MythCollisionDirectoryShardId::new(0),
            &fixture.directory,
            &limits,
        )
        .unwrap();
        assert_eq!(shard.tiles().len(), 2);
        let requested = MythCollisionVoxelBounds::new([63, 0, 0], [65, 1, 1]).unwrap();
        let directory = plan_myth_collision_directory_closure(&index, requested, &limits).unwrap();
        assert_eq!(directory.shards().len(), 1);
        let closure = validate_myth_collision_page_closure(
            &index,
            &directory,
            std::slice::from_ref(&shard),
            &limits,
        )
        .unwrap();
        assert_eq!(
            closure.solid_tiles(),
            &[MythCollisionTileCoord::new(0, 0, 0).unwrap()]
        );
        assert_eq!(closure.pages().len(), 1);
        verify_myth_collision_page_payload(closure.pages()[0], &fixture.page, &limits).unwrap();
        let decoded = parse_decoded_myth_collision_local_svo_page(
            index.metadata(),
            closure.pages()[0],
            &fixture.page,
            &limits,
        )
        .unwrap();
        assert_eq!(decoded.nodes().len(), 5);
        assert_eq!(decoded.mixed_leaves(), &[1]);
    }

    #[test]
    fn complete_packed_file_closes_every_range_and_validates_every_page() {
        let fixture = fixture();
        let index = parse_fixture(&fixture).unwrap();
        let validation = validate_myth_collision_packed_file(
            &index,
            &fixture.packed_bytes(),
            &MythCollisionLimits::default(),
        )
        .unwrap();
        assert_eq!(validation.directory_shard_count(), 1);
        assert_eq!(validation.directory_record_count(), 2);
        assert_eq!(validation.mixed_page_count(), 1);
        assert_eq!(validation.decoded_page_bytes(), fixture.page.len() as u64);
    }

    #[test]
    fn complete_file_rejects_nonzero_padding_gap_and_trailing_bytes() {
        let canonical = fixture();
        let index = parse_fixture(&canonical).unwrap();
        let mut nonzero_padding = canonical.packed_bytes();
        let padding_offset = index.metadata_range().end() as usize;
        assert!(padding_offset < index.root_range().offset() as usize);
        nonzero_padding[padding_offset] = 1;
        assert_eq!(
            validate_myth_collision_packed_file(
                &index,
                &nonzero_padding,
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );

        let mut gap = fixture();
        let mixed = MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES;
        let gapped_page_offset =
            get_u64(&gap.directory, mixed + 24) + MYTH_COLLISION_PACKED_ALIGNMENT;
        put_u64(&mut gap.directory, mixed + 24, gapped_page_offset);
        gap.file_length += MYTH_COLLISION_PACKED_ALIGNMENT;
        put_u64(&mut gap.header, 56, gap.file_length);
        resign_directory(&mut gap);
        let index = parse_fixture(&gap).unwrap();
        assert_eq!(
            validate_myth_collision_packed_file(
                &index,
                &gap.packed_bytes(),
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );

        let mut trailing = fixture();
        trailing.file_length += 1;
        put_u64(&mut trailing.header, 56, trailing.file_length);
        let index = parse_fixture(&trailing).unwrap();
        assert_eq!(
            validate_myth_collision_packed_file(
                &index,
                &trailing.packed_bytes(),
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );
    }

    #[test]
    fn complete_file_rejects_cross_shard_page_aliasing() {
        let (index, packed) = cross_shard_overlapping_pages_fixture();
        assert_eq!(
            validate_myth_collision_packed_file(&index, &packed, &MythCollisionLimits::default(),)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::Overlap
        );
    }

    #[test]
    fn complete_file_rejects_mixed_records_beyond_authenticated_count_before_growth() {
        let (_, mut packed) = cross_shard_overlapping_pages_fixture();
        put_u64(&mut packed, 72, 1);
        let header = &packed[..MYTH_COLLISION_PACKED_HEADER_BYTES];
        let metadata_offset = get_u64(header, 24) as usize;
        let metadata_end = metadata_offset + get_u64(header, 32) as usize;
        let root_offset = get_u64(header, 40) as usize;
        let root_end = root_offset + get_u64(header, 48) as usize;
        let metadata = &packed[metadata_offset..metadata_end];
        let root = &packed[root_offset..root_end];
        let index = parse_myth_collision_packed_bootstrap(
            header,
            metadata,
            root,
            packed.len() as u64,
            myth_collision_packed_index_digest(header, metadata, root),
            &MythCollisionLimits::default(),
        )
        .unwrap();
        let error =
            validate_myth_collision_packed_file(&index, &packed, &MythCollisionLimits::default())
                .unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::InvalidDirectory);
        assert_eq!(error.field(), "fullValidation/mixedPageCount");
    }

    #[test]
    fn complete_file_budget_fails_before_page_decode() {
        let fixture = fixture();
        let index = parse_fixture(&fixture).unwrap();
        let low_page_budget = MythCollisionLimits::default().with_full_validation_budget(1, 1);
        let error =
            validate_myth_collision_packed_file(&index, &fixture.packed_bytes(), &low_page_budget)
                .unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::LimitExceeded);
        assert_eq!(error.field(), "fullValidation/decodedPageBytes");

        let (two_page_index, two_page_packed) = cross_shard_overlapping_pages_fixture();
        let low_count_budget =
            MythCollisionLimits::default().with_full_validation_budget(1, u64::MAX);
        let error = validate_myth_collision_packed_file(
            &two_page_index,
            &two_page_packed,
            &low_count_budget,
        )
        .unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::LimitExceeded);
        assert_eq!(error.field(), "fullValidation/mixedPageCount");
    }

    #[test]
    fn metadata_requires_exact_canonical_json_and_actual_digests() {
        let canonical = metadata_bytes();
        parse_canonical_metadata(&canonical).unwrap();

        let mut noncanonical = canonical.clone();
        let position = noncanonical
            .windows(4)
            .position(|window| window == b"0.05")
            .unwrap();
        noncanonical[position..position + 4].copy_from_slice(b"0.50");
        assert_eq!(
            parse_canonical_metadata(&noncanonical).unwrap_err().code(),
            MythCollisionErrorCode::NonCanonical
        );

        let duplicate = canonical
            .strip_suffix(b"}\n")
            .unwrap()
            .iter()
            .copied()
            .chain(b",\"kind\":\"myth.collision-stream\"}\n".iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(
            parse_canonical_metadata(&duplicate).unwrap_err().code(),
            MythCollisionErrorCode::InvalidMetadata
        );

        let zero = String::from_utf8(canonical)
            .unwrap()
            .replace(SOURCE_DIGEST, &"0".repeat(64));
        assert_eq!(
            parse_canonical_metadata(zero.as_bytes())
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::InvalidMetadata
        );
    }

    #[test]
    fn header_rejects_endian_reserved_count_and_overflow_attacks() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let mut endian = fixture.header;
        endian[8] = 0;
        endian[9] = 1;
        assert_eq!(
            parse_myth_collision_packed_header(&endian, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::UnsupportedVersion
        );
        let mut reserved = fixture.header;
        reserved[80] = 1;
        assert_eq!(
            parse_myth_collision_packed_header(&reserved, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::NonCanonical
        );
        let mut count = fixture.header;
        put_u32(&mut count, 20, MYTH_COLLISION_MAX_DIRECTORY_SHARDS + 1);
        assert_eq!(
            parse_myth_collision_packed_header(&count, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::LimitExceeded
        );
        let mut length = fixture.header;
        put_u64(&mut length, 56, u64::MAX);
        assert_eq!(
            parse_myth_collision_packed_header(&length, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::LimitExceeded
        );
    }

    #[test]
    fn trust_root_and_root_geometry_fail_closed() {
        let mut malformed = fixture();
        let wrong = MythCollisionDigest::new([0x77; 32]);
        assert_eq!(
            parse_myth_collision_packed_bootstrap(
                &malformed.header,
                &malformed.metadata,
                &malformed.root,
                malformed.file_length,
                wrong,
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::Integrity
        );
        put_u64(&mut malformed.root, 0, 2);
        put_u64(&mut malformed.root, 8, 1);
        assert_eq!(
            parse_fixture(&malformed).unwrap_err().code(),
            MythCollisionErrorCode::InvalidRoot
        );
        let mut outside = fixture();
        put_u64(&mut outside.root, 24, outside.file_length);
        assert_eq!(
            parse_fixture(&outside).unwrap_err().code(),
            MythCollisionErrorCode::Bounds
        );
    }

    #[test]
    fn directory_rejects_explicit_empty_morton_and_page_claim_attacks() {
        let limits = MythCollisionLimits::default();
        let mut empty = fixture();
        empty.directory[20] = 0;
        resign_directory(&mut empty);
        let index = parse_fixture(&empty).unwrap();
        assert_eq!(
            parse_myth_collision_directory_shard(
                &index,
                MythCollisionDirectoryShardId::new(0),
                &empty.directory,
                &limits,
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );

        let mut morton = fixture();
        put_u64(
            &mut morton.directory,
            MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES,
            7,
        );
        resign_directory(&mut morton);
        let index = parse_fixture(&morton).unwrap();
        assert_eq!(
            parse_myth_collision_directory_shard(
                &index,
                MythCollisionDirectoryShardId::new(0),
                &morton.directory,
                &limits,
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::InvalidDirectory
        );

        let mut decoded = fixture();
        put_u32(
            &mut decoded.directory,
            MYTH_COLLISION_PACKED_DIRECTORY_RECORD_BYTES + 36,
            45,
        );
        resign_directory(&mut decoded);
        let index = parse_fixture(&decoded).unwrap();
        assert_eq!(
            parse_myth_collision_directory_shard(
                &index,
                MythCollisionDirectoryShardId::new(0),
                &decoded.directory,
                &limits,
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );
    }

    #[test]
    fn missing_ranges_are_pending_while_outside_grid_is_solid() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let index = parse_fixture(&fixture).unwrap();
        let requested = MythCollisionVoxelBounds::new([0, 0, 0], [1, 1, 1]).unwrap();
        let directory = plan_myth_collision_directory_closure(&index, requested, &limits).unwrap();
        assert_eq!(
            validate_myth_collision_page_closure(&index, &directory, &[], &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::MissingClosure
        );

        let outside = MythCollisionVoxelBounds::new([-10, 0, 0], [-1, 1, 1]).unwrap();
        let directory = plan_myth_collision_directory_closure(&index, outside, &limits).unwrap();
        assert!(directory.outside_grid_solid());
        assert!(directory.covered_tile_bounds().is_none());
        assert!(directory.shards().is_empty());
        validate_myth_collision_page_closure(&index, &directory, &[], &limits).unwrap();
    }

    #[test]
    fn stored_digest_and_length_are_checked_before_page_use() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let index = parse_fixture(&fixture).unwrap();
        let mut corrupt_directory = fixture.directory.clone();
        corrupt_directory[0] ^= 1;
        assert_eq!(
            parse_myth_collision_directory_shard(
                &index,
                MythCollisionDirectoryShardId::new(0),
                &corrupt_directory,
                &limits,
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::Integrity
        );
        let shard = parse_myth_collision_directory_shard(
            &index,
            MythCollisionDirectoryShardId::new(0),
            &fixture.directory,
            &limits,
        )
        .unwrap();
        let page = match shard.tiles()[1].occupancy() {
            MythCollisionTileOccupancy::Mixed(page) => page,
            MythCollisionTileOccupancy::Solid => panic!("fixture tile must be mixed"),
        };
        let mut corrupt_page = fixture.page.clone();
        corrupt_page[0] ^= 1;
        assert_eq!(
            verify_myth_collision_page_payload(page, &corrupt_page, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::Integrity
        );
        assert_eq!(
            decode_myth_collision_local_svo_page(&index, page, &corrupt_page, &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::Integrity
        );
        assert_eq!(
            verify_myth_collision_page_payload(page, &fixture.page[..43], &limits)
                .unwrap_err()
                .code(),
            MythCollisionErrorCode::Bounds
        );
        let decoded =
            decode_myth_collision_local_svo_page(&index, page, &fixture.page, &limits).unwrap();
        assert_eq!(decoded.descriptor(), page);

        let mut other_fixture = self::fixture();
        let recipe_start = other_fixture
            .metadata
            .windows(RECIPE_DIGEST.len())
            .position(|window| window == RECIPE_DIGEST.as_bytes())
            .expect("fixture metadata contains recipe digest");
        other_fixture.metadata[recipe_start] = b'3';
        let other_index = parse_fixture(&other_fixture).unwrap();
        let error =
            decode_myth_collision_local_svo_page(&other_index, page, &fixture.page, &limits)
                .unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::Integrity);
        assert_eq!(error.field(), "page/index");
    }

    #[test]
    fn decoded_directory_shard_cannot_cross_authenticated_index_identity() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let index = parse_fixture(&fixture).unwrap();
        let shard = parse_myth_collision_directory_shard(
            &index,
            MythCollisionDirectoryShardId::new(0),
            &fixture.directory,
            &limits,
        )
        .unwrap();

        let mut other_fixture = self::fixture();
        let recipe_start = other_fixture
            .metadata
            .windows(RECIPE_DIGEST.len())
            .position(|window| window == RECIPE_DIGEST.as_bytes())
            .expect("fixture metadata contains recipe digest");
        other_fixture.metadata[recipe_start] = b'3';
        let other_index = parse_fixture(&other_fixture).unwrap();
        let requested = MythCollisionVoxelBounds::new([0, 0, 0], [65, 1, 1]).unwrap();
        let closure =
            plan_myth_collision_directory_closure(&other_index, requested, &limits).unwrap();
        let error = validate_myth_collision_page_closure(
            &other_index,
            &closure,
            std::slice::from_ref(&shard),
            &limits,
        )
        .unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::MissingClosure);
        assert_eq!(error.field(), "closure/shards/0");
    }

    #[test]
    fn local_svo_rejects_non_bfs_unreachable_masks_and_edge_padding() {
        let fixture = fixture();
        let limits = MythCollisionLimits::default();
        let index = parse_fixture(&fixture).unwrap();
        let shard = parse_myth_collision_directory_shard(
            &index,
            MythCollisionDirectoryShardId::new(0),
            &fixture.directory,
            &limits,
        )
        .unwrap();
        let descriptor = match shard.tiles()[1].occupancy() {
            MythCollisionTileOccupancy::Mixed(page) => page,
            MythCollisionTileOccupancy::Solid => panic!("fixture tile must be mixed"),
        };

        let mut wrong_first_child = fixture.page.clone();
        put_u32(&mut wrong_first_child, 32, 0x0100_0002);
        assert_eq!(
            parse_decoded_myth_collision_local_svo_page(
                index.metadata(),
                descriptor,
                &wrong_first_child,
                &limits,
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );

        let mut empty_mask = fixture.page.clone();
        put_u64(&mut empty_mask, 52, 0);
        assert_eq!(
            parse_decoded_myth_collision_local_svo_page(
                index.metadata(),
                descriptor,
                &empty_mask,
                &limits,
            )
            .unwrap_err()
            .field(),
            "page/mixedLeaves"
        );

        let mut reserved = fixture.page.clone();
        reserved[24] = 1;
        assert_eq!(
            parse_decoded_myth_collision_local_svo_page(
                index.metadata(),
                descriptor,
                &reserved,
                &limits,
            )
            .unwrap_err()
            .field(),
            "page/header/reserved"
        );

        let edge_metadata_bytes = String::from_utf8(metadata_bytes())
            .unwrap()
            .replace("[512,192,512]", "[65,192,512]")
            .into_bytes();
        let edge_metadata = parse_canonical_metadata(&edge_metadata_bytes).unwrap();
        let mut padding = fixture.page.clone();
        put_u64(&mut padding, 52, 1 << 1);
        assert_eq!(
            parse_decoded_myth_collision_local_svo_page(
                edge_metadata,
                descriptor,
                &padding,
                &limits,
            )
            .unwrap_err()
            .field(),
            "page/mixedLeaves"
        );
    }

    #[test]
    fn zstd_resource_is_one_bounded_dictionary_free_frame() {
        let source = (0_u16..320).flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        let compressed = zstd::bulk::compress(&source, 3).unwrap();
        assert_eq!(
            decode_myth_collision_resource_v1(
                MythCollisionResourceEncoding::ZstdFrameV1,
                &compressed,
                source.len() as u64,
                &MythCollisionLimits::default(),
            )
            .unwrap(),
            source
        );
        let mut concatenated = compressed.clone();
        concatenated.extend_from_slice(&compressed);
        assert_eq!(
            decode_myth_collision_resource_v1(
                MythCollisionResourceEncoding::ZstdFrameV1,
                &concatenated,
                source.len() as u64,
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::NonCanonical
        );
        assert_eq!(
            decode_myth_collision_resource_v1(
                MythCollisionResourceEncoding::ZstdFrameV1,
                &compressed,
                source.len() as u64 + 1,
                &MythCollisionLimits::default(),
            )
            .unwrap_err()
            .code(),
            MythCollisionErrorCode::Bounds
        );

        // Valid single-segment raw frame for one byte, except that it uses a
        // one-byte Dictionary_ID field whose value is zero. Dictionary-free
        // canonical encoding requires the flag itself to be zero.
        let zero_dictionary_id = [
            0x28, 0xb5, 0x2f, 0xfd, 0x21, 0x00, 0x01, 0x09, 0x00, 0x00, 0x00,
        ];
        let error = validate_zstd_frame_v1(&zero_dictionary_id, 1).unwrap_err();
        assert_eq!(error.code(), MythCollisionErrorCode::NonCanonical);
        assert_eq!(error.field(), "resource/zstd/dictionaryFlag");
    }

    #[test]
    fn mixed_page_can_contain_only_partial_solid_subtrees() {
        let fixture = fixture();
        let index = parse_fixture(&fixture).unwrap();
        let mut bytes = vec![0_u8; 32 + 2 * 4];
        bytes[0..8].copy_from_slice(&LOCAL_SVO_MAGIC);
        put_u16(&mut bytes, 8, LOCAL_SVO_VERSION);
        put_u16(&mut bytes, 10, LOCAL_SVO_HEADER_BYTES as u16);
        bytes[12] = super::super::MYTH_COLLISION_LOCAL_SVO_DEPTH;
        bytes[13] = MYTH_COLLISION_LEAF_VOXELS_PER_AXIS as u8;
        bytes[14] = 4;
        put_u32(&mut bytes, 16, 2);
        put_u32(&mut bytes, 20, 0);
        put_u32(&mut bytes, 32, 0x0100_0001);
        put_u32(&mut bytes, 36, LOCAL_SVO_SOLID_WORD);
        let tile = MythCollisionTileCoord::new(1, 0, 0).unwrap();
        let descriptor = MythCollisionPageDescriptor::from_validated_parts(
            index.trusted_index_digest(),
            tile,
            tile.morton(),
            MythCollisionResourceEncoding::Identity,
            MythCollisionByteRange::new(64, bytes.len() as u64).unwrap(),
            bytes.len() as u32,
            MythCollisionDigest::new(sha256(&bytes)),
            2,
            0,
        );
        let page = parse_decoded_myth_collision_local_svo_page(
            index.metadata(),
            descriptor,
            &bytes,
            &MythCollisionLimits::default(),
        )
        .unwrap();
        assert_eq!(page.nodes(), &[0x0100_0001, LOCAL_SVO_SOLID_WORD]);
        assert!(page.mixed_leaves().is_empty());
    }

    #[test]
    fn exclusive_tile_bounds_represent_the_maximum_21_bit_grid() {
        let min = MythCollisionTileCoord::new(MYTH_COLLISION_MAX_TILES_PER_AXIS - 1, 0, 0).unwrap();
        let bounds =
            MythCollisionTileBounds::new(min, [MYTH_COLLISION_MAX_TILES_PER_AXIS, 1, 1]).unwrap();
        assert_eq!(
            bounds.max_exclusive(),
            [MYTH_COLLISION_MAX_TILES_PER_AXIS, 1, 1]
        );
        assert!(bounds.contains(min));
        assert_eq!(min.morton() >> 63, 0);
        assert!(MythCollisionTileCoord::new(MYTH_COLLISION_MAX_TILES_PER_AXIS, 0, 0).is_err());
    }
}
