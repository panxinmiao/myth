//! PlayCanvas Streamed SOG v1 manifest parsing and validation.
//!
//! This module deliberately stops at immutable metadata. It does not fetch or
//! decode chunk SOGs, choose LODs, or own runtime cache state. A validated
//! manifest exposes deterministic leaf, range, and page identities that those
//! later systems can use without expanding or copying chunk data.

use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroU32;

use myth_core::{AssetError, Error, Result};
use serde::{Deserialize, Deserializer};

/// The only currently specified Streamed SOG manifest version.
pub const STREAMED_SOG_VERSION: u32 = 1;

/// Maximum encoded `lod-meta.json` size accepted on this target.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_STREAMED_SOG_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum encoded `lod-meta.json` size accepted on this target.
#[cfg(target_arch = "wasm32")]
pub const MAX_STREAMED_SOG_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;

// Streamed SOG integer fields are JavaScript `number` values in the reference
// ecosystem. Refuse values that cannot retain an exact integer identity there.
const MAX_SAFE_JSON_INTEGER: u64 = (1_u64 << 53) - 1;

// Real Streamed SOG assets use only a handful of levels. Sixty-four leaves
// ample room for future generators while preventing one tiny numeric field
// from requesting an effectively unbounded per-level allocation.
const MAX_STREAMED_SOG_LOD_LEVELS: u64 = 64;

// Each leaf owns a dense optional slot for every declared LOD. Limit that
// *derived* product rather than imposing a leaf-count limit on otherwise valid
// manifests whose memory use remains linear in their encoded tree. WASM uses
// a lower cap to retain headroom below its tighter address-space ceiling.
#[cfg(not(target_arch = "wasm32"))]
const MAX_STREAMED_SOG_DERIVED_LOD_SLOTS: usize = 8 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_STREAMED_SOG_DERIVED_LOD_SLOTS: usize = 2 * 1024 * 1024;

/// Manifest generation recognized by the parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamedSogCompatibility {
    /// The versioned v1 schema with declared `count` and `counts` fields.
    FormalV1,
    /// Official pre-release output without `version`, `count`, and `counts`.
    PreRelease,
}

/// Storage layout of the optional, unconditionally loaded environment SOG.
///
/// Formal Streamed SOG v1 uses an unbundled `meta.json`. Bundled `.sog`
/// environments are retained only as an explicit ecosystem compatibility
/// extension for older published assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamedSogEnvironmentKind {
    Unbundled,
    Bundled,
}

/// Stable index of a chunk inside one [`StreamedSogManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamedSogChunkId(u32);

impl StreamedSogChunkId {
    /// Returns the index into [`StreamedSogManifest::chunks`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Stable depth-first index of a leaf inside one manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamedSogLeafId(u32);

impl StreamedSogLeafId {
    /// Returns the index into [`StreamedSogManifest::leaves`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Stable identity of one leaf/LOD range inside a manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamedSogRangeId {
    leaf: StreamedSogLeafId,
    lod_level: u32,
}

impl StreamedSogRangeId {
    /// Returns the leaf which owns this range.
    #[inline]
    #[must_use]
    pub const fn leaf(self) -> StreamedSogLeafId {
        self.leaf
    }

    /// Returns the range's LOD level. Level zero is the finest level.
    #[inline]
    #[must_use]
    pub const fn lod_level(self) -> u32 {
        self.lod_level
    }
}

/// Stable identity of a deterministic page within one leaf/LOD range.
///
/// Page capacity participates in the identity so callers cannot accidentally
/// alias pages produced with different pagination policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamedSogPageId {
    range: StreamedSogRangeId,
    capacity: NonZeroU32,
    page_index: u64,
}

impl StreamedSogPageId {
    /// Returns the source range identity.
    #[inline]
    #[must_use]
    pub const fn range(self) -> StreamedSogRangeId {
        self.range
    }

    /// Returns the maximum number of splats in each page.
    #[inline]
    #[must_use]
    pub const fn capacity(self) -> NonZeroU32 {
        self.capacity
    }

    /// Returns the zero-based page index within the source range.
    #[inline]
    #[must_use]
    pub const fn page_index(self) -> u64 {
        self.page_index
    }
}

/// Finite, ordered axis-aligned bounds from a Streamed SOG node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamedSogBounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl StreamedSogBounds {
    /// Returns the minimum corner.
    #[inline]
    #[must_use]
    pub const fn min(self) -> [f32; 3] {
        self.min
    }

    /// Returns the maximum corner.
    #[inline]
    #[must_use]
    pub const fn max(self) -> [f32; 3] {
        self.max
    }
}

/// One unbundled SOG chunk referenced by the manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamedSogChunk {
    id: StreamedSogChunkId,
    path: String,
    lod_level: u32,
    count: u64,
}

impl StreamedSogChunk {
    /// Returns the manifest-local chunk identity.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> StreamedSogChunkId {
        self.id
    }

    /// Returns the safe path relative to `lod-meta.json`.
    #[inline]
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the sole LOD level stored in this chunk.
    #[inline]
    #[must_use]
    pub const fn lod_level(&self) -> u32 {
        self.lod_level
    }

    /// Returns the expected chunk SOG count inferred from complete ranges.
    ///
    /// A later chunk loader must compare this value with the chunk's own
    /// `meta.json` count before exposing any range views.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }
}

/// A contiguous splat-index range inside one chunk SOG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamedSogRange {
    id: StreamedSogRangeId,
    chunk: StreamedSogChunkId,
    offset: u64,
    count: u64,
}

impl StreamedSogRange {
    /// Returns the deterministic leaf/LOD identity.
    #[inline]
    #[must_use]
    pub const fn id(self) -> StreamedSogRangeId {
        self.id
    }

    /// Returns the referenced chunk identity.
    #[inline]
    #[must_use]
    pub const fn chunk(self) -> StreamedSogChunkId {
        self.chunk
    }

    /// Returns the first splat index in the decoded chunk.
    #[inline]
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// Returns the number of consecutive splats in the range.
    #[inline]
    #[must_use]
    pub const fn count(self) -> u64 {
        self.count
    }

    /// Returns the number of deterministic pages for `capacity`.
    #[inline]
    #[must_use]
    pub fn page_count(self, capacity: NonZeroU32) -> u64 {
        self.count.div_ceil(u64::from(capacity.get()))
    }

    /// Describes one deterministic page without copying chunk data.
    #[must_use]
    pub fn page(self, capacity: NonZeroU32, page_index: u64) -> Option<StreamedSogPageRange> {
        let capacity_u64 = u64::from(capacity.get());
        let relative_offset = page_index.checked_mul(capacity_u64)?;
        if relative_offset >= self.count {
            return None;
        }

        let count = (self.count - relative_offset).min(capacity_u64) as u32;
        let offset = self.offset.checked_add(relative_offset)?;
        Some(StreamedSogPageRange {
            id: StreamedSogPageId {
                range: self.id,
                capacity,
                page_index,
            },
            chunk: self.chunk,
            offset,
            count,
        })
    }
}

/// A page-sized view into one validated chunk range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamedSogPageRange {
    id: StreamedSogPageId,
    chunk: StreamedSogChunkId,
    offset: u64,
    count: u32,
}

impl StreamedSogPageRange {
    /// Returns the deterministic page identity.
    #[inline]
    #[must_use]
    pub const fn id(self) -> StreamedSogPageId {
        self.id
    }

    /// Returns the referenced chunk identity.
    #[inline]
    #[must_use]
    pub const fn chunk(self) -> StreamedSogChunkId {
        self.chunk
    }

    /// Returns the first splat index in the decoded chunk.
    #[inline]
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// Returns the number of consecutive splats in this page.
    #[inline]
    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }
}

/// One flattened spatial leaf with an optional range per LOD level.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamedSogLeaf {
    id: StreamedSogLeafId,
    bounds: StreamedSogBounds,
    lods: Box<[Option<StreamedSogRange>]>,
}

impl StreamedSogLeaf {
    /// Returns the deterministic depth-first leaf identity.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> StreamedSogLeafId {
        self.id
    }

    /// Returns the leaf bounds.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> StreamedSogBounds {
        self.bounds
    }

    /// Returns one slot per manifest LOD level. Missing levels remain `None`.
    #[inline]
    #[must_use]
    pub fn lods(&self) -> &[Option<StreamedSogRange>] {
        &self.lods
    }

    /// Returns the range for `lod_level`, if that level exists on this leaf.
    #[inline]
    #[must_use]
    pub fn lod(&self, lod_level: u32) -> Option<StreamedSogRange> {
        self.lods.get(lod_level as usize).copied().flatten()
    }

    /// Returns the coarsest range present on this leaf.
    ///
    /// Validation guarantees every leaf has at least one range, but the
    /// optional return keeps this accessor robust for borrowed slice use.
    #[inline]
    #[must_use]
    pub fn coarsest_lod(&self) -> Option<StreamedSogRange> {
        self.lods.iter().rev().find_map(|range| *range)
    }
}

/// Fully validated, metadata-only Streamed SOG v1 manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamedSogManifest {
    compatibility: StreamedSogCompatibility,
    generator: Option<String>,
    count: u64,
    counts: Box<[u64]>,
    lod_levels: u32,
    environment: Option<String>,
    environment_kind: Option<StreamedSogEnvironmentKind>,
    bounds: StreamedSogBounds,
    chunks: Box<[StreamedSogChunk]>,
    leaves: Box<[StreamedSogLeaf]>,
    bootstrap_chunks: Box<[StreamedSogChunkId]>,
}

impl StreamedSogManifest {
    /// Returns whether this is a formal v1 or official pre-release manifest.
    #[inline]
    #[must_use]
    pub const fn compatibility(&self) -> StreamedSogCompatibility {
        self.compatibility
    }

    /// Returns the optional producer description.
    #[inline]
    #[must_use]
    pub fn generator(&self) -> Option<&str> {
        self.generator.as_deref()
    }

    /// Returns the total stored splats across all LOD levels.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Returns the declared and validated splat total for each LOD level.
    #[inline]
    #[must_use]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Returns the number of LOD levels. Level zero is the finest.
    #[inline]
    #[must_use]
    pub const fn lod_levels(&self) -> u32 {
        self.lod_levels
    }

    /// Returns the optional unconditionally loaded environment SOG path.
    ///
    /// The resource may be a formal unbundled `meta.json` or a compatibility
    /// `.sog` archive. Its validated layout is retained so callers never need
    /// to infer a decoder from untrusted bytes.
    #[inline]
    #[must_use]
    pub fn environment(&self) -> Option<&str> {
        self.environment.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn environment_kind(&self) -> Option<StreamedSogEnvironmentKind> {
        self.environment_kind
    }

    /// Returns the root spatial bounds.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> StreamedSogBounds {
        self.bounds
    }

    /// Returns chunks in the exact order of the manifest `filenames` array.
    #[inline]
    #[must_use]
    pub fn chunks(&self) -> &[StreamedSogChunk] {
        &self.chunks
    }

    /// Returns leaves in deterministic left-to-right depth-first order.
    #[inline]
    #[must_use]
    pub fn leaves(&self) -> &[StreamedSogLeaf] {
        &self.leaves
    }

    /// Returns unique chunks needed for every leaf's coarsest available LOD.
    ///
    /// The optional environment is deliberately exposed separately through
    /// [`Self::environment`] because it is not an entry in `filenames` and
    /// therefore has no [`StreamedSogChunkId`].
    #[inline]
    #[must_use = "iterate to read the chunks needed for bootstrap"]
    pub fn bootstrap_chunks(
        &self,
    ) -> impl ExactSizeIterator<Item = StreamedSogChunkId> + DoubleEndedIterator + '_ {
        self.bootstrap_chunks.iter().copied()
    }

    /// Resolves a validated chunk identity.
    #[inline]
    #[must_use]
    pub fn chunk(&self, id: StreamedSogChunkId) -> Option<&StreamedSogChunk> {
        self.chunks.get(id.index() as usize)
    }

    /// Resolves a validated leaf identity.
    #[inline]
    #[must_use]
    pub fn leaf(&self, id: StreamedSogLeafId) -> Option<&StreamedSogLeaf> {
        self.leaves.get(id.index() as usize)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawManifest {
    #[serde(default, deserialize_with = "deserialize_present")]
    version: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_present")]
    asset: Option<RawAsset>,
    #[serde(default, deserialize_with = "deserialize_present")]
    count: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_present")]
    counts: Option<Vec<u64>>,
    lod_levels: u64,
    #[serde(default, deserialize_with = "deserialize_environment")]
    environment: RawEnvironment,
    filenames: Vec<String>,
    tree: RawNode,
}

#[derive(Debug, Default)]
enum RawEnvironment {
    #[default]
    Missing,
    Null,
    Path(String),
}

fn deserialize_environment<'de, D>(deserializer: D) -> std::result::Result<RawEnvironment, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Option::<String>::deserialize(deserializer)? {
        Some(path) => RawEnvironment::Path(path),
        None => RawEnvironment::Null,
    })
}

#[derive(Debug, Deserialize)]
struct RawAsset {
    #[serde(default, deserialize_with = "deserialize_present")]
    generator: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawNode {
    bound: RawBounds,
    #[serde(default, deserialize_with = "deserialize_present")]
    children: Option<Box<[RawNode; 2]>>,
    #[serde(default, deserialize_with = "deserialize_present")]
    lods: Option<BTreeMap<String, RawRange>>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct RawBounds {
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Debug, Deserialize)]
struct RawRange {
    file: u64,
    offset: u64,
    count: u64,
}

fn deserialize_present<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

#[derive(Clone, Copy, Debug)]
struct ChunkCoverage {
    range: StreamedSogRangeId,
    lod_level: u32,
    offset: u64,
    end: u64,
}

struct ValidationContext {
    lod_levels: usize,
    file_count: usize,
    leaves: Vec<StreamedSogLeaf>,
    level_counts: Vec<u64>,
    chunk_coverages: Vec<Vec<ChunkCoverage>>,
}

/// Parses and strictly validates a PlayCanvas Streamed SOG v1 `lod-meta.json`.
///
/// Unknown fields are ignored as required by the format's additive-versioning
/// rules. Formal v1 inputs require `version`, `count`, and `counts` and check
/// them against every leaf range. Official pre-release inputs are accepted
/// only when all three fields are absent; their totals are derived from the
/// same validated ranges. This function performs no file or network I/O.
pub fn parse_streamed_sog_manifest(bytes: &[u8]) -> Result<StreamedSogManifest> {
    if bytes.len() as u64 > MAX_STREAMED_SOG_MANIFEST_BYTES {
        return format_error(format!(
            "Streamed SOG lod-meta.json has {} bytes, exceeding the {MAX_STREAMED_SOG_MANIFEST_BYTES} byte limit",
            bytes.len()
        ));
    }
    let raw: RawManifest = serde_json::from_slice(bytes).map_err(|error| {
        format_asset_error(format!("Invalid Streamed SOG lod-meta.json: {error}"))
    })?;
    validate_manifest(raw)
}

fn validate_manifest(raw: RawManifest) -> Result<StreamedSogManifest> {
    let (compatibility, declared_count, declared_counts) = match (
        raw.version,
        raw.count,
        raw.counts,
    ) {
        (Some(version), Some(count), Some(counts)) => {
            if version != u64::from(STREAMED_SOG_VERSION) {
                return format_error(format!(
                    "Unsupported Streamed SOG version {version}; expected {STREAMED_SOG_VERSION}"
                ));
            }
            (
                StreamedSogCompatibility::FormalV1,
                Some(count),
                Some(counts),
            )
        }
        (None, None, None) => (StreamedSogCompatibility::PreRelease, None, None),
        (version, count, counts) => {
            return format_error(format!(
                "Streamed SOG version/count/counts must either all be present for formal v1 or all be absent for pre-release compatibility (version={}, count={}, counts={})",
                version.is_some(),
                count.is_some(),
                counts.is_some()
            ));
        }
    };
    let environment = match (compatibility, raw.environment) {
        (StreamedSogCompatibility::FormalV1, RawEnvironment::Null) => {
            return format_error(
                "Formal Streamed SOG v1 environment must be a path string when present, not null",
            );
        }
        (_, RawEnvironment::Path(path)) => Some(path),
        (_, RawEnvironment::Missing | RawEnvironment::Null) => None,
    };

    validate_safe_integer("lodLevels", raw.lod_levels)?;
    if raw.lod_levels == 0 {
        return format_error("Streamed SOG lodLevels must be greater than zero");
    }
    if raw.lod_levels > MAX_STREAMED_SOG_LOD_LEVELS {
        return format_error(format!(
            "Streamed SOG lodLevels {} exceeds the supported maximum {MAX_STREAMED_SOG_LOD_LEVELS}",
            raw.lod_levels
        ));
    }
    let lod_levels = usize::try_from(raw.lod_levels)
        .map_err(|_| format_asset_error("Streamed SOG lodLevels does not fit usize"))?;
    let lod_levels_u32 = u32::try_from(raw.lod_levels)
        .map_err(|_| format_asset_error("Streamed SOG lodLevels exceeds u32"))?;
    if let (Some(count), Some(counts)) = (declared_count, declared_counts.as_ref()) {
        validate_safe_integer("count", count)?;
        if counts.len() != lod_levels {
            return format_error(format!(
                "Streamed SOG counts has {} entries; expected lodLevels ({lod_levels})",
                counts.len()
            ));
        }

        let mut declared_total = 0_u64;
        for (lod_level, level_count) in counts.iter().copied().enumerate() {
            validate_safe_integer(&format!("counts[{lod_level}]"), level_count)?;
            declared_total = declared_total.checked_add(level_count).ok_or_else(|| {
                format_asset_error("Streamed SOG per-LOD count total overflowed u64")
            })?;
        }
        validate_safe_integer("sum of counts", declared_total)?;
        if declared_total != count {
            return format_error(format!(
                "Streamed SOG count {count} does not equal the per-LOD total {declared_total}"
            ));
        }
    }

    let file_count_u32 = u32::try_from(raw.filenames.len())
        .map_err(|_| format_asset_error("Streamed SOG filename count exceeds u32"))?;
    let mut unique_paths = HashSet::new();
    unique_paths
        .try_reserve(raw.filenames.len())
        .map_err(|error| {
            format_asset_error(format!(
                "Could not allocate Streamed SOG filename validation table: {error}"
            ))
        })?;
    for (file_index, path) in raw.filenames.iter().enumerate() {
        validate_sog_meta_path(path, &format!("filenames[{file_index}]"))?;
        if !unique_paths.insert(path.as_str()) {
            return format_error(format!(
                "Streamed SOG filenames contains duplicate path '{path}'"
            ));
        }
    }
    let environment_kind = environment
        .as_deref()
        .map(validate_environment_path)
        .transpose()?;

    let root_bounds = validate_bounds(raw.tree.bound)?;
    let mut level_counts = Vec::new();
    level_counts
        .try_reserve_exact(lod_levels)
        .map_err(|error| {
            format_asset_error(format!(
                "Could not allocate Streamed SOG per-LOD count table: {error}"
            ))
        })?;
    level_counts.resize(lod_levels, 0);

    let file_count = file_count_u32 as usize;
    let mut chunk_coverages = Vec::new();
    chunk_coverages
        .try_reserve_exact(file_count)
        .map_err(|error| {
            format_asset_error(format!(
                "Could not allocate Streamed SOG chunk coverage table: {error}"
            ))
        })?;
    chunk_coverages.resize_with(file_count, Vec::new);

    let mut context = ValidationContext {
        lod_levels,
        file_count,
        leaves: Vec::new(),
        level_counts,
        chunk_coverages,
    };
    flatten_node(raw.tree.children, raw.tree.lods, root_bounds, &mut context)?;

    if let Some(declared_counts) = declared_counts.as_ref() {
        for (lod_level, (&actual, &declared)) in context
            .level_counts
            .iter()
            .zip(declared_counts.iter())
            .enumerate()
        {
            if actual != declared {
                return format_error(format!(
                    "Streamed SOG leaf ranges total {actual} splats at LOD {lod_level}; counts declares {declared}"
                ));
            }
        }
    }

    let counts = declared_counts.unwrap_or_else(|| std::mem::take(&mut context.level_counts));
    let count = if let Some(count) = declared_count {
        count
    } else {
        counts.iter().try_fold(0_u64, |total, level_count| {
            total.checked_add(*level_count).ok_or_else(|| {
                format_asset_error("Streamed SOG derived per-LOD count total overflowed u64")
            })
        })?
    };
    validate_safe_integer("derived count", count)?;

    let chunks = validate_chunk_partitions(raw.filenames, context.chunk_coverages)?;
    let bootstrap_chunks = collect_bootstrap_chunks(&context.leaves)?;
    Ok(StreamedSogManifest {
        compatibility,
        generator: raw.asset.and_then(|asset| asset.generator),
        count,
        counts: counts.into_boxed_slice(),
        lod_levels: lod_levels_u32,
        environment,
        environment_kind,
        bounds: root_bounds,
        chunks: chunks.into_boxed_slice(),
        leaves: context.leaves.into_boxed_slice(),
        bootstrap_chunks: bootstrap_chunks.into_boxed_slice(),
    })
}

fn flatten_node(
    children: Option<Box<[RawNode; 2]>>,
    lods: Option<BTreeMap<String, RawRange>>,
    bounds: StreamedSogBounds,
    context: &mut ValidationContext,
) -> Result<()> {
    match (children, lods) {
        (Some(children), None) => {
            let [left, right] = *children;
            flatten_raw_node(left, bounds, context)?;
            flatten_raw_node(right, bounds, context)
        }
        (None, Some(lods)) => flatten_leaf(lods, bounds, context),
        (Some(_), Some(_)) => {
            format_error("Streamed SOG node cannot contain both children and lods")
        }
        (None, None) => {
            format_error("Streamed SOG node must contain exactly one of children or lods")
        }
    }
}

fn flatten_raw_node(
    node: RawNode,
    parent_bounds: StreamedSogBounds,
    context: &mut ValidationContext,
) -> Result<()> {
    let bounds = validate_bounds(node.bound)?;
    validate_child_bounds(parent_bounds, bounds)?;
    flatten_node(node.children, node.lods, bounds, context)
}

fn flatten_leaf(
    lods: BTreeMap<String, RawRange>,
    bounds: StreamedSogBounds,
    context: &mut ValidationContext,
) -> Result<()> {
    let leaf_index = u32::try_from(context.leaves.len())
        .map_err(|_| format_asset_error("Streamed SOG leaf count exceeds u32"))?;
    let leaf_id = StreamedSogLeafId(leaf_index);

    let leaf_count = context
        .leaves
        .len()
        .checked_add(1)
        .ok_or_else(|| format_asset_error("Streamed SOG leaf count overflowed usize"))?;
    let derived_lod_slots = leaf_count
        .checked_mul(context.lod_levels)
        .ok_or_else(|| format_asset_error("Streamed SOG derived leaf/LOD slot count overflowed"))?;
    if derived_lod_slots > MAX_STREAMED_SOG_DERIVED_LOD_SLOTS {
        return format_error(format!(
            "Streamed SOG leaf/LOD table requires {derived_lod_slots} derived slots; this platform supports at most {MAX_STREAMED_SOG_DERIVED_LOD_SLOTS}"
        ));
    }

    let mut flattened_lods = Vec::new();
    flattened_lods
        .try_reserve_exact(context.lod_levels)
        .map_err(|error| {
            format_asset_error(format!(
                "Could not allocate Streamed SOG leaf {} LOD table: {error}",
                leaf_id.index()
            ))
        })?;
    flattened_lods.resize(context.lod_levels, None);

    if lods.is_empty() {
        return format_error(format!(
            "Streamed SOG leaf {} must contain at least one LOD range",
            leaf_id.index()
        ));
    }

    for (lod_key, raw_range) in lods {
        let lod_level = parse_lod_key(&lod_key, context.lod_levels)?;
        validate_safe_integer(
            &format!("leaf {} LOD {lod_level} file", leaf_id.index()),
            raw_range.file,
        )?;
        let file_index = usize::try_from(raw_range.file).map_err(|_| {
            format_asset_error(format!(
                "Streamed SOG leaf {} LOD {lod_level} file index does not fit usize",
                leaf_id.index()
            ))
        })?;
        if file_index >= context.file_count {
            return format_error(format!(
                "Streamed SOG leaf {} LOD {lod_level} references file {file_index}, but filenames has {} entries",
                leaf_id.index(),
                context.file_count
            ));
        }

        validate_safe_integer(
            &format!("leaf {} LOD {lod_level} offset", leaf_id.index()),
            raw_range.offset,
        )?;
        validate_safe_integer(
            &format!("leaf {} LOD {lod_level} count", leaf_id.index()),
            raw_range.count,
        )?;
        if raw_range.count == 0 {
            return format_error(format!(
                "Streamed SOG leaf {} LOD {lod_level} range count must be greater than zero; omit the LOD key when absent",
                leaf_id.index()
            ));
        }
        let end = raw_range
            .offset
            .checked_add(raw_range.count)
            .ok_or_else(|| {
                format_asset_error(format!(
                    "Streamed SOG leaf {} LOD {lod_level} range end overflowed u64",
                    leaf_id.index()
                ))
            })?;
        validate_safe_integer(
            &format!("leaf {} LOD {lod_level} range end", leaf_id.index()),
            end,
        )?;

        let actual_count = context.level_counts[lod_level]
            .checked_add(raw_range.count)
            .ok_or_else(|| {
                format_asset_error(format!(
                    "Streamed SOG LOD {lod_level} leaf-range total overflowed u64"
                ))
            })?;
        validate_safe_integer(&format!("LOD {lod_level} leaf-range total"), actual_count)?;
        context.level_counts[lod_level] = actual_count;

        let lod_level_u32 = lod_level as u32;
        let id = StreamedSogRangeId {
            leaf: leaf_id,
            lod_level: lod_level_u32,
        };
        let chunk = StreamedSogChunkId(file_index as u32);
        flattened_lods[lod_level] = Some(StreamedSogRange {
            id,
            chunk,
            offset: raw_range.offset,
            count: raw_range.count,
        });
        context.chunk_coverages[file_index]
            .try_reserve(1)
            .map_err(|error| {
                format_asset_error(format!(
                    "Could not grow Streamed SOG chunk {file_index} coverage table: {error}"
                ))
            })?;
        context.chunk_coverages[file_index].push(ChunkCoverage {
            range: id,
            lod_level: lod_level_u32,
            offset: raw_range.offset,
            end,
        });
    }

    context.leaves.try_reserve(1).map_err(|error| {
        format_asset_error(format!("Could not grow Streamed SOG leaf table: {error}"))
    })?;
    context.leaves.push(StreamedSogLeaf {
        id: leaf_id,
        bounds,
        lods: flattened_lods.into_boxed_slice(),
    });
    Ok(())
}

fn parse_lod_key(key: &str, lod_levels: usize) -> Result<usize> {
    let lod_level = key.parse::<u32>().map_err(|_| {
        format_asset_error(format!(
            "Streamed SOG leaf LOD key '{key}' is not a canonical decimal level"
        ))
    })?;
    if key != lod_level.to_string() {
        return format_error(format!(
            "Streamed SOG leaf LOD key '{key}' is not canonical; expected '{lod_level}'"
        ));
    }
    let lod_level = lod_level as usize;
    if lod_level >= lod_levels {
        return format_error(format!(
            "Streamed SOG leaf LOD key '{key}' is outside 0..{lod_levels}"
        ));
    }
    Ok(lod_level)
}

fn validate_chunk_partitions(
    filenames: Vec<String>,
    chunk_coverages: Vec<Vec<ChunkCoverage>>,
) -> Result<Vec<StreamedSogChunk>> {
    let mut chunks = Vec::new();
    chunks.try_reserve_exact(filenames.len()).map_err(|error| {
        format_asset_error(format!(
            "Could not allocate Streamed SOG chunk table: {error}"
        ))
    })?;
    for (file_index, (path, mut ranges)) in filenames.into_iter().zip(chunk_coverages).enumerate() {
        let Some(first) = ranges.first().copied() else {
            return format_error(format!(
                "Streamed SOG chunk {file_index} ('{path}') is not referenced by any leaf range"
            ));
        };
        if let Some(mixed) = ranges
            .iter()
            .copied()
            .find(|range| range.lod_level != first.lod_level)
        {
            return format_error(format!(
                "Streamed SOG chunk {file_index} ('{path}') mixes LOD {} and LOD {} at leaf {}",
                first.lod_level,
                mixed.lod_level,
                mixed.range.leaf().index()
            ));
        }

        ranges.sort_unstable_by_key(|range| (range.offset, range.end, range.range));
        let mut expected_offset = 0_u64;
        for range in ranges {
            if range.offset < expected_offset {
                return format_error(format!(
                    "Streamed SOG chunk {file_index} ('{path}') range for leaf {} LOD {} overlaps an earlier range at offset {}",
                    range.range.leaf().index(),
                    range.lod_level,
                    range.offset
                ));
            }
            if range.offset > expected_offset {
                return format_error(format!(
                    "Streamed SOG chunk {file_index} ('{path}') has an uncovered gap [{expected_offset}, {})",
                    range.offset
                ));
            }
            expected_offset = range.end;
        }

        chunks.push(StreamedSogChunk {
            id: StreamedSogChunkId(file_index as u32),
            path,
            lod_level: first.lod_level,
            count: expected_offset,
        });
    }
    Ok(chunks)
}

fn collect_bootstrap_chunks(leaves: &[StreamedSogLeaf]) -> Result<Vec<StreamedSogChunkId>> {
    let mut seen = HashSet::new();
    let mut chunks = Vec::new();
    for leaf in leaves {
        // `flatten_leaf` rejects empty LOD maps, so this is guaranteed.
        let chunk = leaf
            .coarsest_lod()
            .expect("validated Streamed SOG leaf must have a LOD range")
            .chunk();
        if !seen.contains(&chunk) {
            seen.try_reserve(1).map_err(|error| {
                format_asset_error(format!(
                    "Could not grow Streamed SOG bootstrap chunk set: {error}"
                ))
            })?;
            chunks.try_reserve(1).map_err(|error| {
                format_asset_error(format!(
                    "Could not grow Streamed SOG bootstrap chunk table: {error}"
                ))
            })?;
            seen.insert(chunk);
            chunks.push(chunk);
        }
    }
    Ok(chunks)
}

fn validate_bounds(raw: RawBounds) -> Result<StreamedSogBounds> {
    for axis in 0..3 {
        let min = raw.min[axis];
        let max = raw.max[axis];
        if !min.is_finite() || !max.is_finite() || min > max {
            return format_error(format!(
                "Streamed SOG node axis {axis} has invalid bounds [{min}, {max}]"
            ));
        }
    }
    Ok(StreamedSogBounds {
        min: raw.min,
        max: raw.max,
    })
}

fn validate_child_bounds(parent: StreamedSogBounds, child: StreamedSogBounds) -> Result<()> {
    for axis in 0..3 {
        let parent_min = f64::from(parent.min[axis]);
        let parent_max = f64::from(parent.max[axis]);
        let child_min = f64::from(child.min[axis]);
        let child_max = f64::from(child.max[axis]);
        // The format writes seven significant digits. Permit one extra digit
        // of slack when independently rounded parent and child bounds meet.
        let scale = parent_min
            .abs()
            .max(parent_max.abs())
            .max(child_min.abs())
            .max(child_max.abs())
            .max(1.0);
        let tolerance = scale * 1.0e-6;
        if child_min < parent_min - tolerance || child_max > parent_max + tolerance {
            return format_error(format!(
                "Streamed SOG child axis {axis} bounds [{}, {}] are not contained by parent bounds [{}, {}]",
                child.min[axis], child.max[axis], parent.min[axis], parent.max[axis]
            ));
        }
    }
    Ok(())
}

fn validate_safe_integer(name: &str, value: u64) -> Result<()> {
    if value > MAX_SAFE_JSON_INTEGER {
        return format_error(format!(
            "Streamed SOG {name} value {value} exceeds JavaScript's exact integer range"
        ));
    }
    Ok(())
}

fn validate_safe_sog_relative_path<'a>(path: &'a str, field: &str) -> Result<&'a str> {
    if path.is_empty()
        || path.starts_with('/')
        || path.starts_with('\\')
        || path.contains('\\')
        || path.contains('\0')
        || path.contains(':')
        || path.contains('?')
        || path.contains('#')
    {
        return format_error(format!(
            "Streamed SOG {field} path must be a safe relative URI path"
        ));
    }

    for component in path.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return format_error(format!(
                "Streamed SOG {field} path contains an unsafe component"
            ));
        }
        let lowercase = component.to_ascii_lowercase();
        if lowercase.contains("%2e") || lowercase.contains("%2f") || lowercase.contains("%5c") {
            return format_error(format!(
                "Streamed SOG {field} path contains an encoded path separator or dot"
            ));
        }
    }

    Ok(path.rsplit('/').next().unwrap_or(path))
}

fn validate_sog_meta_path(path: &str, field: &str) -> Result<()> {
    if validate_safe_sog_relative_path(path, field)? != "meta.json" {
        return format_error(format!(
            "Streamed SOG {field} path must name an unbundled SOG meta.json"
        ));
    }
    Ok(())
}

fn validate_environment_path(path: &str) -> Result<StreamedSogEnvironmentKind> {
    let filename = validate_safe_sog_relative_path(path, "environment")?;
    if filename == "meta.json" {
        return Ok(StreamedSogEnvironmentKind::Unbundled);
    }
    if filename
        .strip_suffix(".sog")
        .is_some_and(|stem| !stem.is_empty())
    {
        return Ok(StreamedSogEnvironmentKind::Bundled);
    }
    format_error(
        "Streamed SOG environment path must name an unbundled SOG meta.json or bundled .sog archive",
    )
}

fn format_asset_error(message: impl Into<String>) -> Error {
    Error::Asset(AssetError::Format(message.into()))
}

fn format_error<T>(message: impl Into<String>) -> Result<T> {
    Err(format_asset_error(message))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verbatim data from the official Streamed SOG v1 specification example.
    const OFFICIAL_EXAMPLE: &str = r#"
    {
      "version": 1,
      "asset": { "generator": "splat-transform v2.5.2" },
      "count": 1500000,
      "counts": [1000000, 500000],
      "lodLevels": 2,
      "environment": "env/meta.json",
      "filenames": [
        "0_0/meta.json",
        "1_0/meta.json"
      ],
      "tree": {
        "bound": { "min": [-10, 0, -10], "max": [10, 5, 10] },
        "children": [
          {
            "bound": { "min": [-10, 0, -10], "max": [0.5, 5, 10] },
            "lods": {
              "0": { "file": 0, "offset": 0, "count": 600000 },
              "1": { "file": 1, "offset": 0, "count": 300000 }
            }
          },
          {
            "bound": { "min": [0.5, 0, -10], "max": [10, 4.5, 10] },
            "lods": {
              "0": { "file": 0, "offset": 600000, "count": 400000 },
              "1": { "file": 1, "offset": 300000, "count": 200000 }
            }
          }
        ]
      }
    }
    "#;

    #[test]
    fn parses_official_example_into_stable_leaf_ranges_and_pages() {
        let manifest = parse_streamed_sog_manifest(OFFICIAL_EXAMPLE.as_bytes()).unwrap();

        assert_eq!(manifest.generator(), Some("splat-transform v2.5.2"));
        assert_eq!(manifest.count(), 1_500_000);
        assert_eq!(manifest.counts(), [1_000_000, 500_000]);
        assert_eq!(manifest.environment(), Some("env/meta.json"));
        assert_eq!(
            manifest.environment_kind(),
            Some(StreamedSogEnvironmentKind::Unbundled)
        );
        assert_eq!(manifest.leaves().len(), 2);
        assert_eq!(manifest.chunks().len(), 2);
        assert_eq!(manifest.chunks()[0].count(), 1_000_000);
        assert_eq!(manifest.chunks()[1].lod_level(), 1);
        assert_eq!(
            manifest
                .bootstrap_chunks()
                .map(StreamedSogChunkId::index)
                .collect::<Vec<_>>(),
            [1]
        );

        let range = manifest.leaves()[0].lod(0).unwrap();
        assert_eq!(range.id().leaf().index(), 0);
        assert_eq!(range.id().lod_level(), 0);
        let capacity = NonZeroU32::new(262_144).unwrap();
        assert_eq!(range.page_count(capacity), 3);
        let last = range.page(capacity, 2).unwrap();
        assert_eq!(last.offset(), 524_288);
        assert_eq!(last.count(), 75_712);
        assert_eq!(last.id().page_index(), 2);
        assert_eq!(last.id().capacity(), capacity);
    }

    #[test]
    fn accepts_only_safe_typed_environment_resources() {
        let bundled = OFFICIAL_EXAMPLE.replacen("env/meta.json", "environment/environment.sog", 1);
        let manifest = parse_streamed_sog_manifest(bundled.as_bytes()).unwrap();
        assert_eq!(manifest.environment(), Some("environment/environment.sog"));
        assert_eq!(
            manifest.environment_kind(),
            Some(StreamedSogEnvironmentKind::Bundled)
        );

        for (path, expected) in [
            (
                "environment/environment.zip",
                "must name an unbundled SOG meta.json or bundled .sog archive",
            ),
            (
                "environment/.sog",
                "must name an unbundled SOG meta.json or bundled .sog archive",
            ),
            (
                "environment/%2e%2e/environment.sog",
                "encoded path separator or dot",
            ),
        ] {
            let invalid = OFFICIAL_EXAMPLE.replacen("env/meta.json", path, 1);
            let error = parse_streamed_sog_manifest(invalid.as_bytes()).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{path}: expected '{expected}', got '{error}'"
            );
        }
    }

    #[test]
    fn rejects_structural_and_cross_field_corruption() {
        let cases = [
            (
                "leaf/count mismatch",
                OFFICIAL_EXAMPLE.replacen("600000 },", "599999 },", 1),
                "leaf ranges total",
            ),
            (
                "chunk gap",
                OFFICIAL_EXAMPLE.replacen("offset\": 600000", "offset\": 600001", 1),
                "uncovered gap",
            ),
            (
                "mixed chunk LOD",
                OFFICIAL_EXAMPLE.replacen(
                    "\"file\": 1, \"offset\": 0, \"count\": 300000",
                    "\"file\": 0, \"offset\": 0, \"count\": 300000",
                    1,
                ),
                "mixes LOD",
            ),
            (
                "unsafe environment",
                OFFICIAL_EXAMPLE.replacen("env/meta.json", "../env/meta.json", 1),
                "unsafe component",
            ),
            (
                "interior/leaf xor",
                OFFICIAL_EXAMPLE.replacen("\"children\": [", "\"lods\": {}, \"children\": [", 1),
                "both children and lods",
            ),
            (
                "excessive lodLevels",
                OFFICIAL_EXAMPLE.replacen("\"lodLevels\": 2", "\"lodLevels\": 65", 1),
                "exceeds the supported maximum 64",
            ),
        ];

        for (case, json, expected) in cases {
            let error = parse_streamed_sog_manifest(json.as_bytes()).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{case}: expected '{expected}', got '{error}'"
            );
        }
    }

    #[test]
    fn derives_counts_for_official_pre_release_manifest() {
        let legacy = r#"{
            "lodLevels": 1,
            "environment": null,
            "filenames": ["0_0/meta.json"],
            "tree": {
                "bound": { "min": [0, 0, 0], "max": [1, 1, 1] },
                "lods": {
                    "0": { "file": 0, "offset": 0, "count": 3 }
                }
            }
        }"#;

        let manifest = parse_streamed_sog_manifest(legacy.as_bytes()).unwrap();
        assert_eq!(
            manifest.compatibility(),
            StreamedSogCompatibility::PreRelease
        );
        assert_eq!(manifest.count(), 3);
        assert_eq!(manifest.counts(), [3]);
        assert_eq!(manifest.environment(), None);
    }
}
