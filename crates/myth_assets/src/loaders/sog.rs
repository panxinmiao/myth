//! PlayCanvas Spatially Ordered Gaussians (SOG) v2 loader.
//!
//! The implementation deliberately separates source assembly from decoding:
//! bundled `.sog` archives are handled by [`load_gaussian_sog`], while the
//! asset layer can fetch an unbundled `meta.json` and its image streams with
//! `SogMeta::stream_files` before calling
//! `decode_gaussian_sog_streams`. All image and Gaussian decoding is pure
//! CPU work and is available on native and WebAssembly targets.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::Arc;

use glam::Vec3;
use image::{ImageFormat, ImageReader, Limits};
use myth_core::{AssetError, Error, Result};
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAsset, GaussianAssetSettings, GaussianPage,
    GaussianPageEncoding, GaussianPageId, GaussianSogV2Page, GaussianSogV2Tables,
};
use myth_resources::image::ColorSpace;
use serde::{Deserialize, Deserializer};

const SOG_VERSION: u32 = 2;
const META_FILE: &str = "meta.json";
pub(crate) const MAX_SOG_METADATA_BYTES: u64 = 2 * 1024 * 1024;
pub(crate) const MAX_SOG_ENCODED_STREAM_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_SOG_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_SOG_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_SOG_TOTAL_ENCODED_STREAM_BYTES: u64 = 128 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_SOG_TOTAL_ENCODED_STREAM_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_TOTAL_DECODED_IMAGE_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_TOTAL_DECODED_IMAGE_BYTES: u64 = 96 * 1024 * 1024;

/// Conservative archive and image limits for a static SOG asset.
///
/// Splat count is deliberately governed by the encoded/decoded image budgets
/// rather than an expanded-cloud compatibility cap.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_field_names)]
struct SogDecodeLimits {
    max_archive_bytes: u64,
    max_metadata_bytes: u64,
    max_archive_entries: usize,
    max_encoded_stream_bytes: u64,
    max_total_encoded_stream_bytes: u64,
    max_image_dimension: u32,
    max_decoded_image_bytes: u64,
    max_total_decoded_image_bytes: u64,
}

impl Default for SogDecodeLimits {
    fn default() -> Self {
        Self {
            max_archive_bytes: MAX_SOG_ARCHIVE_BYTES,
            max_metadata_bytes: MAX_SOG_METADATA_BYTES,
            max_archive_entries: 32,
            max_encoded_stream_bytes: MAX_SOG_ENCODED_STREAM_BYTES,
            max_total_encoded_stream_bytes: MAX_SOG_TOTAL_ENCODED_STREAM_BYTES,
            max_image_dimension: 16_384,
            max_decoded_image_bytes: 64 * 1024 * 1024,
            max_total_decoded_image_bytes: MAX_TOTAL_DECODED_IMAGE_BYTES,
        }
    }
}

/// A SOG stream backed by one image file.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SogFileStreamDesc {
    /// Relative image filenames. The order is defined by the SOG v2 spec.
    pub(crate) files: Vec<String>,
}

/// Quantization ranges and image files for Gaussian means.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SogMeansDesc {
    /// Per-axis lower bounds in symmetric-log space.
    pub(crate) mins: [f64; 3],
    /// Per-axis upper bounds in symmetric-log space.
    pub(crate) maxs: [f64; 3],
    /// Position images in lower-byte, upper-byte order.
    pub(crate) files: Vec<String>,
}

/// A one-image stream decoded through a 256-entry codebook.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SogCodebookStreamDesc {
    /// Quantized values indexed by the image's byte channels.
    #[serde(deserialize_with = "deserialize_sog_codebook")]
    pub(crate) codebook: Vec<f32>,
    /// Relative image filename.
    pub(crate) files: Vec<String>,
}

/// Optional higher-order spherical-harmonic palette.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SogShNDesc {
    /// Number of palette entries, in the inclusive range `1..=65536`.
    pub(crate) count: u32,
    /// Number of non-DC SH bands, in the inclusive range `1..=3`.
    pub(crate) bands: u8,
    /// Shared 256-entry codebook for all AC coefficients.
    #[serde(deserialize_with = "deserialize_sog_codebook")]
    pub(crate) codebook: Vec<f32>,
    /// Centroid image followed by the per-Gaussian label image.
    pub(crate) files: Vec<String>,
}

fn deserialize_sog_codebook<'de, D>(deserializer: D) -> std::result::Result<Vec<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    // Older JS producers can serialize non-finite array entries as `null`;
    // PlayCanvas reads those through Float32Array, whose numeric conversion is
    // zero. Preserve that ecosystem behavior while validating every resulting
    // value and the exact 256-entry length below.
    Vec::<Option<f32>>::deserialize(deserializer)
        .map(|values| values.into_iter().map(Option::unwrap_or_default).collect())
}

/// Validated representation of the official PlayCanvas SOG v2 `meta.json`.
///
/// Unknown fields are intentionally ignored to permit additive format
/// evolution. Legacy SOG v1 metadata is not accepted; legacy v2 `null`
/// codebook entries retain PlayCanvas's numeric zero-conversion behavior.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SogMeta {
    /// File-format version. This loader accepts version 2 only.
    pub(crate) version: u32,
    /// Number of addressable Gaussians in the per-Gaussian images.
    pub(crate) count: u32,
    /// Whether the source was trained with anti-aliasing.
    #[serde(default)]
    pub(crate) antialias: bool,
    /// Quantized position streams.
    pub(crate) means: SogMeansDesc,
    /// Quantized logarithmic scale stream.
    pub(crate) scales: SogCodebookStreamDesc,
    /// Compressed quaternion stream.
    pub(crate) quats: SogFileStreamDesc,
    /// DC spherical harmonics and opacity stream.
    pub(crate) sh0: SogCodebookStreamDesc,
    /// Optional AC spherical-harmonic palette and labels.
    #[serde(default, rename = "shN")]
    pub(crate) sh_n: Option<SogShNDesc>,
}

impl SogMeta {
    /// Returns required image files in normative stream order.
    ///
    /// This is crate-visible so the source loader can issue native or browser
    /// requests concurrently without coupling file I/O to the decoder.
    pub(crate) fn stream_files(&self) -> Vec<&str> {
        let mut files = Vec::with_capacity(if self.sh_n.is_some() { 7 } else { 5 });
        files.extend(self.means.files.iter().map(String::as_str));
        files.extend(self.scales.files.iter().map(String::as_str));
        files.extend(self.quats.files.iter().map(String::as_str));
        files.extend(self.sh0.files.iter().map(String::as_str));
        if let Some(sh_n) = &self.sh_n {
            files.extend(sh_n.files.iter().map(String::as_str));
        }
        files
    }

    #[inline]
    pub(crate) const fn count(&self) -> u32 {
        self.count
    }

    #[inline]
    fn sh_degree(&self) -> u32 {
        self.sh_n.as_ref().map_or(0, |sh_n| u32::from(sh_n.bands))
    }
}

/// Decoded RGBA8 image whose texels retain the SOG byte values exactly.
#[derive(Clone, Debug)]
pub(crate) struct SogRgba8Image {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
}

impl SogRgba8Image {
    #[inline]
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    fn texel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    #[inline]
    fn texel(&self, index: usize) -> [u8; 4] {
        let base = index * 4;
        [
            self.bytes[base],
            self.bytes[base + 1],
            self.bytes[base + 2],
            self.bytes[base + 3],
        ]
    }

    #[inline]
    fn texel_xy(&self, x: usize, y: usize) -> [u8; 4] {
        self.texel(y * self.width as usize + x)
    }
}

/// Fully image-decoded SOG streams, still in their compact byte encoding.
#[derive(Clone, Debug)]
pub(crate) struct DecodedGaussianSogStreams {
    means_l: SogRgba8Image,
    means_u: SogRgba8Image,
    scales: SogRgba8Image,
    quats: SogRgba8Image,
    sh0: SogRgba8Image,
    sh_n: Option<(SogRgba8Image, SogRgba8Image)>,
}

/// One fully decoded unbundled SOG chunk whose shared tables can be reused
/// while materializing several Streamed SOG leaf ranges.
pub(crate) struct DecodedGaussianSogChunk {
    meta: SogMeta,
    streams: DecodedGaussianSogStreams,
    tables: Arc<GaussianSogV2Tables>,
}

/// Parses and validates an official SOG v2 `meta.json` document.
///
/// # Errors
///
/// Returns an error for legacy/future versions, unsafe stream paths, invalid
/// codebooks or SH palette descriptors, non-finite ranges, or configured
/// resource-limit violations.
pub(crate) fn parse_gaussian_sog_meta(bytes: &[u8]) -> Result<SogMeta> {
    parse_gaussian_sog_meta_with_limits(bytes, SogDecodeLimits::default())
}

fn parse_gaussian_sog_meta_with_limits(bytes: &[u8], limits: SogDecodeLimits) -> Result<SogMeta> {
    if bytes.len() as u64 > limits.max_metadata_bytes {
        return format_error(format!(
            "SOG meta.json has {} bytes, exceeding the {} byte limit",
            bytes.len(),
            limits.max_metadata_bytes
        ));
    }

    let meta: SogMeta = serde_json::from_slice(bytes)
        .map_err(|error| format_asset_error(format!("Invalid SOG meta.json: {error}")))?;
    validate_gaussian_sog_meta(&meta)?;
    Ok(meta)
}

/// Loads a bundled `.sog` ZIP archive into compact, paged runtime storage.
///
/// The archive must contain `meta.json` at its root and every image referenced
/// by that metadata. Entries are read in memory and are never extracted to the
/// filesystem.
///
/// # Errors
///
/// Returns an error if the ZIP, metadata, image streams, or decoded Gaussian
/// values violate SOG v2 or the loader's resource limits.
pub fn load_gaussian_sog<R: Read + Seek>(reader: R) -> Result<GaussianAsset> {
    load_gaussian_sog_with_limits(reader, SogDecodeLimits::default())
}

fn load_gaussian_sog_with_limits<R: Read + Seek>(
    mut reader: R,
    limits: SogDecodeLimits,
) -> Result<GaussianAsset> {
    let archive_start = reader.stream_position().map_err(|error| {
        format_asset_error(format!("Unable to inspect SOG archive position: {error}"))
    })?;
    let archive_end = reader.seek(SeekFrom::End(0)).map_err(|error| {
        format_asset_error(format!("Unable to inspect SOG archive size: {error}"))
    })?;
    let archive_bytes = archive_end.saturating_sub(archive_start);
    if archive_bytes > limits.max_archive_bytes {
        return format_error(format!(
            "SOG archive has {archive_bytes} bytes, exceeding the {} byte limit",
            limits.max_archive_bytes
        ));
    }
    reader
        .seek(SeekFrom::Start(archive_start))
        .map_err(|error| format_asset_error(format!("Unable to rewind SOG archive: {error}")))?;

    let mut archive = zip::ZipArchive::new(reader)
        .map_err(|error| format_asset_error(format!("Invalid SOG ZIP archive: {error}")))?;

    if archive.len() > limits.max_archive_entries {
        return format_error(format!(
            "SOG archive has {} entries, exceeding the {} entry limit",
            archive.len(),
            limits.max_archive_entries
        ));
    }

    let mut names = HashSet::with_capacity(archive.len());
    for name in archive.file_names() {
        if !names.insert(name.to_owned()) {
            return format_error(format!("SOG archive contains duplicate entry '{name}'"));
        }
    }

    let meta_bytes = read_zip_entry(
        &mut archive,
        META_FILE,
        limits.max_metadata_bytes,
        "metadata",
    )?;
    let meta = parse_gaussian_sog_meta_with_limits(&meta_bytes, limits)?;

    let mut total_size = 0u64;
    let mut streams = Vec::with_capacity(meta.stream_files().len());
    for filename in meta.stream_files() {
        let bytes = read_zip_entry(
            &mut archive,
            filename,
            limits.max_encoded_stream_bytes,
            "image stream",
        )?;
        total_size = total_size
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| format_asset_error("SOG stream byte total overflowed"))?;
        if total_size > limits.max_total_encoded_stream_bytes {
            return format_error(format!(
                "SOG streams have {total_size} encoded bytes, exceeding the {} byte limit",
                limits.max_total_encoded_stream_bytes
            ));
        }
        streams.push((filename.to_owned(), bytes));
    }

    decode_gaussian_sog_streams_with_limits(&meta, streams, limits)
}

/// Decodes bytes fetched for an unbundled SOG into compact, paged storage.
///
/// Each tuple key must exactly match one of [`SogMeta::stream_files`]. This is
/// crate-visible because I/O is owned by the asset source layer. Metadata is
/// accepted by value so native callers can move the entire decode job across
/// a `spawn_blocking` boundary without introducing borrowed lifetimes.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn decode_gaussian_sog_streams(
    meta: SogMeta,
    streams: Vec<(String, Vec<u8>)>,
) -> Result<GaussianAsset> {
    decode_gaussian_sog_streams_with_limits(&meta, streams, SogDecodeLimits::default())
}

fn decode_gaussian_sog_streams_with_limits(
    meta: &SogMeta,
    streams: Vec<(String, Vec<u8>)>,
    limits: SogDecodeLimits,
) -> Result<GaussianAsset> {
    let chunk = decode_gaussian_sog_chunk_with_limits(meta.clone(), streams, limits)?;
    decode_gaussian_sog_chunk_range(&chunk, 0..meta.count as usize, 0)
}

/// Decodes all image streams for one standard SOG v2 chunk exactly once.
/// Leaf ranges can subsequently share both the decoded images during
/// materialization and one immutable codebook/palette allocation.
pub(crate) fn decode_gaussian_sog_chunk(
    meta: SogMeta,
    streams: Vec<(String, Vec<u8>)>,
) -> Result<DecodedGaussianSogChunk> {
    decode_gaussian_sog_chunk_with_limits(meta, streams, SogDecodeLimits::default())
}

fn decode_gaussian_sog_chunk_with_limits(
    meta: SogMeta,
    streams: Vec<(String, Vec<u8>)>,
    limits: SogDecodeLimits,
) -> Result<DecodedGaussianSogChunk> {
    validate_gaussian_sog_meta(&meta)?;
    let decoded = decode_gaussian_sog_images(&meta, streams, limits)?;
    let tables = build_sog_tables(&meta, &decoded)?;
    Ok(DecodedGaussianSogChunk {
        meta,
        streams: decoded,
        tables,
    })
}

/// Materializes one splat-index range from a decoded chunk. `lod` is semantic
/// metadata only; the outer Streamed SOG page key remains responsible for
/// stable cache and GPU identity.
pub(crate) fn decode_gaussian_sog_chunk_range(
    chunk: &DecodedGaussianSogChunk,
    range: Range<usize>,
    lod: u16,
) -> Result<GaussianAsset> {
    decode_gaussian_sog_range_with_tables(&chunk.meta, &chunk.streams, range, lod, &chunk.tables)
}

#[cfg(test)]
fn decode_gaussian_sog_range(
    meta: &SogMeta,
    streams: &DecodedGaussianSogStreams,
    range: Range<usize>,
) -> Result<GaussianAsset> {
    let tables = build_sog_tables(meta, streams)?;
    decode_gaussian_sog_range_with_tables(meta, streams, range, 0, &tables)
}

fn decode_gaussian_sog_range_with_tables(
    meta: &SogMeta,
    streams: &DecodedGaussianSogStreams,
    range: Range<usize>,
    lod: u16,
    tables: &Arc<GaussianSogV2Tables>,
) -> Result<GaussianAsset> {
    let count = meta.count as usize;
    if range.start > range.end || range.end > count {
        return format_error(format!(
            "SOG decode range {}..{} is outside 0..{count}",
            range.start, range.end
        ));
    }

    let num_points = range.end - range.start;
    let page_count = num_points.div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS);
    let mut pages = Vec::new();
    pages.try_reserve_exact(page_count).map_err(|error| {
        format_asset_error(format!("Unable to allocate SOG page table: {error}"))
    })?;

    for (page_index, source_start) in (range.start..range.end)
        .step_by(DEFAULT_GAUSSIAN_PAGE_SPLATS)
        .enumerate()
    {
        let source_end = source_start
            .saturating_add(DEFAULT_GAUSSIAN_PAGE_SPLATS)
            .min(range.end);
        let point_offset = (source_start - range.start) as u64;
        pages.push(decode_gaussian_sog_page(
            meta,
            streams,
            source_start..source_end,
            page_index,
            point_offset,
            lod,
            Arc::clone(tables),
        )?);
    }

    let settings = GaussianAssetSettings {
        mip_splatting: meta.antialias,
        kernel_size: 0.3,
        color_space: ColorSpace::Srgb,
        opacity_compensation: 1.0,
    };
    GaussianAsset::new(pages, settings)
        .map_err(|error| format_asset_error(format!("Invalid SOG runtime asset: {error}")))
}

fn build_sog_tables(
    meta: &SogMeta,
    streams: &DecodedGaussianSogStreams,
) -> Result<Arc<GaussianSogV2Tables>> {
    let (sh_n_codebook, sh_centroids, palette_count) =
        if let (Some(desc), Some((centroids, _))) = (&meta.sh_n, &streams.sh_n) {
            let coefficient_count = sh_coeff_count(desc.bands)?;
            let centroid_count = (desc.count as usize)
                .checked_mul(coefficient_count)
                .ok_or_else(|| format_asset_error("SOG SH centroid count overflowed"))?;
            let mut label_major = Vec::new();
            label_major
                .try_reserve_exact(centroid_count)
                .map_err(|error| {
                    format_asset_error(format!("Unable to allocate SOG SH palette: {error}"))
                })?;
            for label in 0..desc.count as usize {
                let source_x = (label % 64) * coefficient_count;
                let source_y = label / 64;
                for coefficient in 0..coefficient_count {
                    label_major.push(pack_rgba8(
                        centroids.texel_xy(source_x + coefficient, source_y),
                    ));
                }
            }
            (desc.codebook.clone(), label_major, desc.count)
        } else {
            (Vec::new(), Vec::new(), 0)
        };

    GaussianSogV2Tables::new(
        meta.scales.codebook.clone(),
        meta.sh0.codebook.clone(),
        sh_n_codebook,
        sh_centroids,
        meta.sh_degree(),
        palette_count,
    )
    .map(Arc::new)
    .map_err(|error| format_asset_error(format!("Invalid SOG shared tables: {error}")))
}

fn decode_gaussian_sog_page(
    meta: &SogMeta,
    streams: &DecodedGaussianSogStreams,
    range: Range<usize>,
    page_index: usize,
    point_offset: u64,
    lod: u16,
    tables: Arc<GaussianSogV2Tables>,
) -> Result<GaussianPage> {
    let point_count = range.end - range.start;
    let point_stride = if meta.sh_n.is_some() { 4 } else { 3 };
    let point_word_count = point_count
        .checked_mul(point_stride)
        .ok_or_else(|| format_asset_error("SOG page point stream size overflowed"))?;
    let mut positions = Vec::new();
    positions.try_reserve_exact(point_count).map_err(|error| {
        format_asset_error(format!("Unable to allocate SOG page positions: {error}"))
    })?;
    let mut point_stream = Vec::new();
    point_stream
        .try_reserve_exact(point_word_count)
        .map_err(|error| {
            format_asset_error(format!("Unable to allocate SOG page stream: {error}"))
        })?;

    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for source_index in range {
        let means_l = streams.means_l.texel(source_index);
        let means_u = streams.means_u.texel(source_index);
        let position = [
            decode_sog_mean(
                meta.means.mins[0],
                meta.means.maxs[0],
                means_l[0],
                means_u[0],
            )?,
            decode_sog_mean(
                meta.means.mins[1],
                meta.means.maxs[1],
                means_l[1],
                means_u[1],
            )?,
            decode_sog_mean(
                meta.means.mins[2],
                meta.means.maxs[2],
                means_l[2],
                means_u[2],
            )?,
        ];
        let position_vec = Vec3::from_array(position);
        aabb_min = aabb_min.min(position_vec);
        aabb_max = aabb_max.max(position_vec);
        positions.push(position);

        point_stream.push(pack_rgba8(streams.scales.texel(source_index)));
        point_stream.push(pack_rgba8(streams.quats.texel(source_index)));
        point_stream.push(pack_rgba8(streams.sh0.texel(source_index)));
        if let Some((_, labels)) = &streams.sh_n {
            point_stream.push(pack_rgba8(labels.texel(source_index)));
        }
    }

    let page_id = u32::try_from(page_index)
        .map(GaussianPageId::new)
        .map_err(|_| format_asset_error("SOG page count exceeds the u32 runtime ABI"))?;
    let encoding = GaussianSogV2Page::new(positions, point_stream, tables)
        .map(GaussianPageEncoding::SogV2Native)
        .map_err(|error| format_asset_error(format!("Invalid SOG page {page_index}: {error}")))?;
    GaussianPage::new(page_id, point_offset, aabb_min, aabb_max, lod, encoding)
        .map_err(|error| format_asset_error(format!("Invalid SOG page {page_index}: {error}")))
}

#[inline]
fn pack_rgba8(texel: [u8; 4]) -> u32 {
    u32::from_le_bytes(texel)
}

fn validate_gaussian_sog_meta(meta: &SogMeta) -> Result<()> {
    if meta.version != SOG_VERSION {
        return format_error(format!(
            "Unsupported SOG version {}; expected {SOG_VERSION}",
            meta.version
        ));
    }
    for axis in 0..3 {
        let min = meta.means.mins[axis];
        let max = meta.means.maxs[axis];
        if !min.is_finite() || !max.is_finite() || min > max {
            return format_error(format!(
                "SOG means axis {axis} has invalid log-domain range [{min}, {max}]"
            ));
        }
    }

    require_file_count("means", &meta.means.files, 2)?;
    require_file_count("scales", &meta.scales.files, 1)?;
    require_file_count("quats", &meta.quats.files, 1)?;
    require_file_count("sh0", &meta.sh0.files, 1)?;
    validate_codebook("scales", &meta.scales.codebook)?;
    validate_codebook("sh0", &meta.sh0.codebook)?;

    if let Some(sh_n) = &meta.sh_n {
        if !(1..=65_536).contains(&sh_n.count) {
            return format_error(format!(
                "SOG shN palette count {} is outside 1..=65536",
                sh_n.count
            ));
        }
        if !(1..=3).contains(&sh_n.bands) {
            return format_error(format!(
                "SOG shN band count {} is outside 1..=3",
                sh_n.bands
            ));
        }
        require_file_count("shN", &sh_n.files, 2)?;
        validate_codebook("shN", &sh_n.codebook)?;
    }

    let mut unique_files = HashSet::with_capacity(meta.stream_files().len());
    for filename in meta.stream_files() {
        validate_relative_stream_path(filename)?;
        if !unique_files.insert(filename) {
            return format_error(format!(
                "SOG metadata references stream file '{filename}' more than once"
            ));
        }
    }

    Ok(())
}

fn validate_codebook(name: &str, codebook: &[f32]) -> Result<()> {
    if codebook.len() != 256 {
        return format_error(format!(
            "SOG {name} codebook has {} entries; expected exactly 256",
            codebook.len()
        ));
    }
    if let Some((index, value)) = codebook
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return format_error(format!(
            "SOG {name} codebook entry {index} is not finite ({value})"
        ));
    }
    Ok(())
}

fn require_file_count(name: &str, files: &[String], expected: usize) -> Result<()> {
    if files.len() != expected {
        return format_error(format!(
            "SOG {name} stream has {} files; expected exactly {expected}",
            files.len()
        ));
    }
    Ok(())
}

fn validate_relative_stream_path(path: &str) -> Result<()> {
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
            "SOG stream path '{path}' must be a safe relative URI path"
        ));
    }

    for component in path.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return format_error(format!(
                "SOG stream path '{path}' contains an unsafe path component"
            ));
        }
        let lowercase = component.to_ascii_lowercase();
        if lowercase.contains("%2e") || lowercase.contains("%2f") || lowercase.contains("%5c") {
            return format_error(format!(
                "SOG stream path '{path}' contains an encoded path separator or dot"
            ));
        }
    }
    Ok(())
}

fn read_zip_entry<R: Read + Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
    max_size: u64,
    kind: &str,
) -> Result<Vec<u8>> {
    let mut entry = archive.by_name(name).map_err(|error| {
        format_asset_error(format!("SOG archive is missing {kind} '{name}': {error}"))
    })?;
    if entry.is_dir() {
        return format_error(format!("SOG {kind} '{name}' is a directory"));
    }
    if entry.size() > max_size {
        return format_error(format!(
            "SOG {kind} '{name}' has {} bytes, exceeding the {max_size} byte limit",
            entry.size()
        ));
    }

    let declared_size = usize::try_from(entry.size())
        .map_err(|_| format_asset_error(format!("SOG {kind} '{name}' size does not fit usize")))?;
    let mut bytes = Vec::new();
    // ZIP central-directory sizes are untrusted. Reserve only a small prefix
    // and let the capped reader grow incrementally instead of eagerly
    // committing the complete declared allocation.
    bytes
        .try_reserve_exact(declared_size.min(1024 * 1024))
        .map_err(|error| {
            format_asset_error(format!("Unable to allocate SOG {kind} '{name}': {error}"))
        })?;
    (&mut entry)
        .take(max_size.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            format_asset_error(format!("Unable to read SOG {kind} '{name}': {error}"))
        })?;
    if bytes.len() as u64 > max_size {
        return format_error(format!(
            "SOG {kind} '{name}' expanded beyond the {max_size} byte limit"
        ));
    }
    Ok(bytes)
}

fn decode_gaussian_sog_images(
    meta: &SogMeta,
    stream_bytes: Vec<(String, Vec<u8>)>,
    limits: SogDecodeLimits,
) -> Result<DecodedGaussianSogStreams> {
    let expected_files = meta.stream_files();
    if stream_bytes.len() != expected_files.len() {
        return format_error(format!(
            "SOG supplied {} image streams; metadata requires {}",
            stream_bytes.len(),
            expected_files.len()
        ));
    }

    let mut total_size = 0u64;
    let mut bytes_by_name = HashMap::with_capacity(stream_bytes.len());
    for (name, bytes) in stream_bytes {
        if bytes.len() as u64 > limits.max_encoded_stream_bytes {
            return format_error(format!(
                "SOG image stream '{name}' has {} bytes, exceeding the {} byte limit",
                bytes.len(),
                limits.max_encoded_stream_bytes
            ));
        }
        total_size = total_size
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| format_asset_error("SOG stream byte total overflowed"))?;
        if total_size > limits.max_total_encoded_stream_bytes {
            return format_error(format!(
                "SOG image streams have {total_size} encoded bytes, exceeding the {} byte limit",
                limits.max_total_encoded_stream_bytes
            ));
        }
        if bytes_by_name.insert(name.clone(), bytes).is_some() {
            return format_error(format!(
                "SOG image stream '{name}' was supplied more than once"
            ));
        }
    }

    let mut total_decoded_image_bytes = 0u64;
    let means_l = take_and_decode_image(
        &mut bytes_by_name,
        &meta.means.files[0],
        limits,
        &mut total_decoded_image_bytes,
    )?;
    let means_u = take_and_decode_image(
        &mut bytes_by_name,
        &meta.means.files[1],
        limits,
        &mut total_decoded_image_bytes,
    )?;
    let scales = take_and_decode_image(
        &mut bytes_by_name,
        &meta.scales.files[0],
        limits,
        &mut total_decoded_image_bytes,
    )?;
    let quats = take_and_decode_image(
        &mut bytes_by_name,
        &meta.quats.files[0],
        limits,
        &mut total_decoded_image_bytes,
    )?;
    let sh0 = take_and_decode_image(
        &mut bytes_by_name,
        &meta.sh0.files[0],
        limits,
        &mut total_decoded_image_bytes,
    )?;
    let sh_n = if let Some(desc) = &meta.sh_n {
        Some((
            take_and_decode_image(
                &mut bytes_by_name,
                &desc.files[0],
                limits,
                &mut total_decoded_image_bytes,
            )?,
            take_and_decode_image(
                &mut bytes_by_name,
                &desc.files[1],
                limits,
                &mut total_decoded_image_bytes,
            )?,
        ))
    } else {
        None
    };

    if let Some(unexpected) = bytes_by_name.keys().next() {
        return format_error(format!(
            "Unexpected SOG image stream '{unexpected}' was supplied"
        ));
    }

    let decoded = DecodedGaussianSogStreams {
        means_l,
        means_u,
        scales,
        quats,
        sh0,
        sh_n,
    };
    validate_decoded_streams(meta, &decoded)?;
    Ok(decoded)
}

fn take_and_decode_image(
    bytes_by_name: &mut HashMap<String, Vec<u8>>,
    name: &str,
    limits: SogDecodeLimits,
    total_decoded_image_bytes: &mut u64,
) -> Result<SogRgba8Image> {
    let bytes = bytes_by_name.remove(name).ok_or_else(|| {
        format_asset_error(format!(
            "Required SOG image stream '{name}' was not supplied"
        ))
    })?;
    let info = inspect_sog_image(name, &bytes, limits)?;
    let next_total = total_decoded_image_bytes
        .checked_add(info.decoded_bytes)
        .ok_or_else(|| format_asset_error("SOG decoded image byte total overflowed"))?;
    if next_total > limits.max_total_decoded_image_bytes {
        return format_error(format!(
            "SOG images expand to {next_total} total bytes, exceeding the {} byte limit",
            limits.max_total_decoded_image_bytes
        ));
    }
    let image = decode_sog_rgba8(name, &bytes, limits, info)?;
    *total_decoded_image_bytes = next_total;
    Ok(image)
}

#[derive(Clone, Copy, Debug)]
struct SogImageInfo {
    width: u32,
    height: u32,
    decoded_bytes: u64,
}

fn inspect_sog_image(name: &str, bytes: &[u8], limits: SogDecodeLimits) -> Result<SogImageInfo> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| {
            format_asset_error(format!("Unable to inspect SOG image '{name}': {error}"))
        })?;
    let format = reader.format().ok_or_else(|| {
        format_asset_error(format!("Unable to identify SOG image format for '{name}'"))
    })?;
    validate_lossless_sog_image(name, bytes, format)?;
    let mut image_limits = Limits::default();
    image_limits.max_image_width = Some(limits.max_image_dimension);
    image_limits.max_image_height = Some(limits.max_image_dimension);
    image_limits.max_alloc = Some(limits.max_decoded_image_bytes);
    reader.limits(image_limits);
    let (width, height) = reader.into_dimensions().map_err(|error| {
        format_asset_error(format!(
            "Unable to inspect SOG image dimensions for '{name}': {error}"
        ))
    })?;
    if width == 0 || height == 0 {
        return format_error(format!("SOG image '{name}' has zero width or height"));
    }
    let decoded_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|texels| texels.checked_mul(4))
        .ok_or_else(|| format_asset_error(format!("SOG image '{name}' dimensions overflowed")))?;
    if decoded_bytes > limits.max_decoded_image_bytes {
        return format_error(format!(
            "SOG image '{name}' expands to {decoded_bytes} bytes, exceeding the {} byte limit",
            limits.max_decoded_image_bytes
        ));
    }
    Ok(SogImageInfo {
        width,
        height,
        decoded_bytes,
    })
}

fn validate_lossless_sog_image(name: &str, bytes: &[u8], format: ImageFormat) -> Result<()> {
    let is_lossless = match format {
        ImageFormat::Png => true,
        ImageFormat::WebP => webp_has_lossless_payload(bytes),
        _ => false,
    };
    if !is_lossless {
        return format_error(format!(
            "SOG image '{name}' must use lossless WebP or PNG to preserve raw 8-bit channels"
        ));
    }
    Ok(())
}

fn webp_has_lossless_payload(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return false;
    }

    let mut offset = 12usize;
    while offset.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let chunk = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(next) = offset
            .checked_add(8)
            .and_then(|start| start.checked_add(size))
            .and_then(|end| end.checked_add(size & 1))
        else {
            return false;
        };
        if next > bytes.len() {
            return false;
        }
        if chunk == b"VP8L" {
            return size >= 5 && bytes[offset + 8] == 0x2f;
        }
        if chunk == b"VP8 " {
            return false;
        }
        offset = next;
    }
    false
}

fn decode_sog_rgba8(
    name: &str,
    bytes: &[u8],
    limits: SogDecodeLimits,
    info: SogImageInfo,
) -> Result<SogRgba8Image> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| {
            format_asset_error(format!("Unable to inspect SOG image '{name}': {error}"))
        })?;
    let mut image_limits = Limits::default();
    image_limits.max_image_width = Some(limits.max_image_dimension);
    image_limits.max_image_height = Some(limits.max_image_dimension);
    image_limits.max_alloc = Some(limits.max_decoded_image_bytes);
    reader.limits(image_limits);
    let image = reader
        .decode()
        .map_err(|error| {
            format_asset_error(format!("Unable to decode SOG image '{name}': {error}"))
        })?
        .into_rgba8();
    let (width, height) = image.dimensions();
    if (width, height) != (info.width, info.height)
        || image.as_raw().len() as u64 != info.decoded_bytes
    {
        return format_error(format!(
            "SOG image '{name}' dimensions changed between header inspection and decode"
        ));
    }
    Ok(SogRgba8Image {
        bytes: image.into_raw(),
        width,
        height,
    })
}

fn validate_decoded_streams(meta: &SogMeta, streams: &DecodedGaussianSogStreams) -> Result<()> {
    let expected_dimensions = streams.means_l.dimensions();
    for (name, image) in [
        ("means_u", &streams.means_u),
        ("scales", &streams.scales),
        ("quats", &streams.quats),
        ("sh0", &streams.sh0),
    ] {
        if image.dimensions() != expected_dimensions {
            return format_error(format!(
                "SOG {name} image dimensions {:?} do not match means_l {:?}",
                image.dimensions(),
                expected_dimensions
            ));
        }
    }

    let count = meta.count as usize;
    if streams.means_l.texel_count() < count {
        return format_error(format!(
            "SOG per-Gaussian images have {} texels but metadata declares {count} splats",
            streams.means_l.texel_count()
        ));
    }

    match (&meta.sh_n, &streams.sh_n) {
        (None, None) => {}
        (Some(desc), Some((centroids, labels))) => {
            if labels.dimensions() != expected_dimensions {
                return format_error(format!(
                    "SOG shN labels dimensions {:?} do not match per-Gaussian images {:?}",
                    labels.dimensions(),
                    expected_dimensions
                ));
            }

            let coefficients = sh_coeff_count(desc.bands)?;
            let expected_width = 64usize
                .checked_mul(coefficients)
                .ok_or_else(|| format_asset_error("SOG shN centroid width overflowed"))?;
            if centroids.width as usize != expected_width {
                return format_error(format!(
                    "SOG shN centroid width is {}; expected {expected_width} for {} bands",
                    centroids.width, desc.bands
                ));
            }
            let required_height = (desc.count as usize).div_ceil(64);
            if (centroids.height as usize) < required_height {
                return format_error(format!(
                    "SOG shN centroid height is {}; at least {required_height} rows are required for {} entries",
                    centroids.height, desc.count
                ));
            }

            for index in 0..count {
                let label_texel = labels.texel(index);
                let label = u32::from(label_texel[0]) | (u32::from(label_texel[1]) << 8);
                if label >= desc.count {
                    return format_error(format!(
                        "SOG shN label {label} at splat {index} is outside palette count {}",
                        desc.count
                    ));
                }
            }
        }
        (Some(_), None) => return format_error("SOG metadata declares shN without image streams"),
        (None, Some(_)) => return format_error("SOG image streams contain shN without metadata"),
    }

    Ok(())
}

fn decode_sog_mean(min: f64, max: f64, low: u8, high: u8) -> Result<f32> {
    let quantized = (u16::from(high) << 8) | u16::from(low);
    let normalized = f64::from(quantized) / 65_535.0;
    let log_value = min * (1.0 - normalized) + max * normalized;
    let value = log_value.signum() * log_value.abs().exp_m1();
    if !value.is_finite() || value < f64::from(f32::MIN) || value > f64::from(f32::MAX) {
        return format_error(format!(
            "Decoded SOG mean cannot be represented as finite f32 for log-domain value {log_value}"
        ));
    }
    Ok(value as f32)
}

fn sh_coeff_count(bands: u8) -> Result<usize> {
    match bands {
        1 => Ok(3),
        2 => Ok(8),
        3 => Ok(15),
        _ => format_error(format!("Unsupported SOG shN band count {bands}")),
    }
}

fn format_asset_error(message: impl Into<String>) -> Error {
    Error::Asset(AssetError::Format(message.into()))
}

fn format_error<T>(message: impl Into<String>) -> Result<T> {
    Err(format_asset_error(message))
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use image::codecs::webp::WebPEncoder;
    use image::{ExtendedColorType, ImageEncoder};
    use zip::write::SimpleFileOptions;

    use super::*;

    fn zero_codebook() -> String {
        std::iter::repeat_n("0", 256).collect::<Vec<_>>().join(",")
    }

    fn meta_json(count: u32, antialias: bool, sh_n: Option<&str>) -> String {
        let codebook = zero_codebook();
        let sh_n = sh_n.unwrap_or("");
        format!(
            r#"{{
                "version": 2,
                "asset": {{ "generator": "myth-inline-test" }},
                "count": {count},
                "antialias": {antialias},
                "means": {{
                    "mins": [0.0, 0.0, 0.0],
                    "maxs": [0.0, 0.0, 0.0],
                    "files": ["means_l.webp", "means_u.webp"]
                }},
                "scales": {{
                    "codebook": [{codebook}],
                    "files": ["scales.webp"]
                }},
                "quats": {{ "files": ["quats.webp"] }},
                "sh0": {{
                    "codebook": [{codebook}],
                    "files": ["sh0.webp"]
                }}
                {sh_n}
            }}"#
        )
    }

    fn encode_webp(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        WebPEncoder::new_lossless(&mut bytes)
            .write_image(rgba, width, height, ExtendedColorType::Rgba8)
            .unwrap();
        bytes
    }

    fn basic_streams(width: u32, height: u32) -> Vec<(String, Vec<u8>)> {
        let texels = width as usize * height as usize;
        let zeroes = vec![0; texels * 4];
        let mut quats = Vec::with_capacity(texels * 4);
        let mut sh0 = Vec::with_capacity(texels * 4);
        for index in 0..texels {
            quats.extend_from_slice(&[128, 128, 128, 252]);
            sh0.extend_from_slice(&[0, 0, 0, if index == 0 { 255 } else { 128 }]);
        }
        vec![
            ("means_l.webp".into(), encode_webp(width, height, &zeroes)),
            ("means_u.webp".into(), encode_webp(width, height, &zeroes)),
            ("scales.webp".into(), encode_webp(width, height, &zeroes)),
            ("quats.webp".into(), encode_webp(width, height, &quats)),
            ("sh0.webp".into(), encode_webp(width, height, &sh0)),
        ]
    }

    fn basic_decoded_streams(count: usize) -> DecodedGaussianSogStreams {
        let width = u32::try_from(count).unwrap();
        let zeroes = vec![0; count * 4];
        let mut quats = Vec::with_capacity(count * 4);
        let mut sh0 = Vec::with_capacity(count * 4);
        for index in 0..count {
            quats.extend_from_slice(&[128, 128, 128, 252]);
            sh0.extend_from_slice(&[0, 0, 0, if index == 0 { 255 } else { 128 }]);
        }
        let image = |bytes| SogRgba8Image {
            bytes,
            width,
            height: 1,
        };
        DecodedGaussianSogStreams {
            means_l: image(zeroes.clone()),
            means_u: image(zeroes.clone()),
            scales: image(zeroes.clone()),
            quats: image(quats),
            sh0: image(sh0),
            sh_n: None,
        }
    }

    fn sog_page(asset: &GaussianAsset, index: usize) -> &GaussianSogV2Page {
        let GaussianPageEncoding::SogV2Native(page) = asset.pages()[index].encoding() else {
            panic!("SOG loader returned a non-SOG page encoding");
        };
        page
    }

    fn bundle(meta: &str, streams: &[(String, Vec<u8>)]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let options =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        writer.start_file(META_FILE, options).unwrap();
        writer.write_all(meta.as_bytes()).unwrap();
        for (name, bytes) in streams {
            writer.start_file(name, options).unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn parses_strict_v2_and_defaults_antialias() {
        let meta = parse_gaussian_sog_meta(meta_json(2, false, None).as_bytes()).unwrap();
        assert_eq!(meta.version, 2);
        assert_eq!(meta.count, 2);
        assert!(!meta.antialias);
        assert_eq!(meta.stream_files().len(), 5);

        let uncapped =
            parse_gaussian_sog_meta(meta_json(u32::MAX, false, None).as_bytes()).unwrap();
        assert_eq!(uncapped.count, u32::MAX);
    }

    #[test]
    fn rejects_legacy_version_and_bad_codebook() {
        let legacy = meta_json(1, false, None).replacen("\"version\": 2", "\"version\": 1", 1);
        assert!(parse_gaussian_sog_meta(legacy.as_bytes()).is_err());

        let short = meta_json(1, false, None).replacen("0,0,0", "0,0", 1);
        assert!(parse_gaussian_sog_meta(short.as_bytes()).is_err());
    }

    #[test]
    fn legacy_null_codebook_entries_follow_playcanvas_zero_conversion() {
        let legacy_null = meta_json(1, false, None).replacen("0,0,0", "null,0,0", 1);
        let meta = parse_gaussian_sog_meta(legacy_null.as_bytes()).unwrap();
        assert_eq!(meta.scales.codebook[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(meta.scales.codebook.len(), 256);
    }

    #[test]
    fn mean_bounds_keep_f64_precision_until_the_final_position_cast() {
        let low_position = 1_000_000.0f64;
        let high_position = low_position + 0.25;
        let min = low_position.ln_1p();
        let max = high_position.ln_1p();

        // These log-domain endpoints collapse when first rounded to f32 even
        // though the final positions remain distinguishable as f32 values.
        assert_eq!((min as f32).to_bits(), (max as f32).to_bits());
        let low = decode_sog_mean(min, max, 0, 0).unwrap();
        let high = decode_sog_mean(min, max, 255, 255).unwrap();
        assert!((low - 1_000_000.0).abs() <= 0.0625);
        assert!((high - 1_000_000.25).abs() <= 0.0625);
        assert!(high > low);
    }

    #[test]
    fn rejects_unsafe_stream_path() {
        let unsafe_meta = meta_json(1, false, None).replacen("means_l.webp", "../means_l.webp", 1);
        let error = parse_gaussian_sog_meta(unsafe_meta.as_bytes()).unwrap_err();
        assert!(error.to_string().contains("unsafe path component"));
    }

    #[test]
    fn decodes_unbundled_streams_and_ranges() {
        let meta = parse_gaussian_sog_meta(meta_json(2, true, None).as_bytes()).unwrap();
        let streams = basic_streams(2, 1);
        let decoded =
            decode_gaussian_sog_images(&meta, streams.clone(), SogDecodeLimits::default()).unwrap();
        let asset = decode_gaussian_sog_range(&meta, &decoded, 1..2).unwrap();

        assert_eq!(asset.num_points(), 1);
        assert_eq!(asset.pages().len(), 1);
        assert_eq!(asset.pages()[0].point_offset(), 0);
        assert!(asset.settings().mip_splatting);
        assert_eq!(asset.sh_degree(), 0);
        let page = sog_page(&asset, 0);
        assert_eq!(page.positions(), &[[0.0; 3]]);
        assert_eq!(page.point_stride_words(), 3);
        assert_eq!(
            page.point_stream(),
            &[0, u32::from_le_bytes([128, 128, 128, 252]), 0x8000_0000]
        );
        assert_eq!(asset.resident_source_bytes(), 2 * 256 * 4 + 24);

        let full = decode_gaussian_sog_streams(meta, streams).unwrap();
        assert_eq!(full.num_points(), 2);
        assert_eq!(full.resident_source_bytes(), 2 * 256 * 4 + 2 * 24);
    }

    #[test]
    fn splits_native_storage_into_65536_point_pages() {
        let count = DEFAULT_GAUSSIAN_PAGE_SPLATS + 1;
        let meta =
            parse_gaussian_sog_meta(meta_json(count as u32, false, None).as_bytes()).unwrap();
        let decoded = basic_decoded_streams(count);
        let asset = decode_gaussian_sog_range(&meta, &decoded, 0..count).unwrap();

        assert_eq!(asset.pages().len(), 2);
        assert_eq!(asset.pages()[0].point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(asset.pages()[1].point_count(), 1);
        assert_eq!(asset.pages()[0].point_offset(), 0);
        assert_eq!(
            asset.pages()[1].point_offset(),
            DEFAULT_GAUSSIAN_PAGE_SPLATS as u64
        );
        assert!(Arc::ptr_eq(
            sog_page(&asset, 0).tables(),
            sog_page(&asset, 1).tables()
        ));

        let expected_bytes = 2 * 256 * 4 + count * (3 * 4 + 3 * 4);
        assert_eq!(asset.resident_source_bytes(), expected_bytes);
        assert!(asset.resident_source_bytes() < count * 32);
    }

    #[test]
    fn loads_in_memory_bundle() {
        let meta = meta_json(2, true, None);
        let streams = basic_streams(2, 1);
        let bytes = bundle(&meta, &streams);
        let asset = load_gaussian_sog(Cursor::new(bytes)).unwrap();

        assert_eq!(asset.num_points(), 2);
        assert_eq!(asset.pages().len(), 1);
        assert_eq!(sog_page(&asset, 0).positions().len(), 2);
        assert!(asset.settings().mip_splatting);
        assert_eq!(asset.aabb_min(), Vec3::ZERO);
        assert_eq!(asset.aabb_max(), Vec3::ZERO);
    }

    #[test]
    fn bundled_loader_rejects_missing_stream() {
        let meta = meta_json(1, false, None);
        let mut streams = basic_streams(1, 1);
        streams.retain(|(name, _)| name != "sh0.webp");
        let bytes = bundle(&meta, &streams);
        let Err(error) = load_gaussian_sog(Cursor::new(bytes)) else {
            panic!("archive without sh0.webp unexpectedly decoded");
        };
        assert!(error.to_string().contains("sh0.webp"));
    }

    #[test]
    fn rejects_mismatched_stream_dimensions() {
        let meta = parse_gaussian_sog_meta(meta_json(2, false, None).as_bytes()).unwrap();
        let mut streams = basic_streams(2, 1);
        let replacement = encode_webp(1, 2, &[0; 8]);
        streams
            .iter_mut()
            .find(|(name, _)| name == "scales.webp")
            .unwrap()
            .1 = replacement;
        let Err(error) = decode_gaussian_sog_streams(meta, streams) else {
            panic!("streams with mismatched dimensions unexpectedly decoded");
        };
        assert!(error.to_string().contains("dimensions"));
    }

    #[test]
    fn rejects_lossy_or_channel_destructive_image_formats() {
        let meta = parse_gaussian_sog_meta(meta_json(1, false, None).as_bytes()).unwrap();
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .write_image(&[0, 0, 0], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let mut streams = basic_streams(1, 1);
        streams
            .iter_mut()
            .find(|(name, _)| name == "scales.webp")
            .unwrap()
            .1 = jpeg;

        let Err(error) = decode_gaussian_sog_streams(meta, streams) else {
            panic!("lossy SOG image unexpectedly decoded");
        };
        assert!(error.to_string().contains("lossless WebP or PNG"));
    }

    #[test]
    fn rejects_sh_palette_label_out_of_range() {
        let codebook = zero_codebook();
        let sh_n = format!(
            r#", "shN": {{
                "count": 1,
                "bands": 1,
                "codebook": [{codebook}],
                "files": ["shN_centroids.webp", "shN_labels.webp"]
            }}"#
        );
        let meta = parse_gaussian_sog_meta(meta_json(1, false, Some(&sh_n)).as_bytes()).unwrap();
        let mut streams = basic_streams(1, 1);
        streams.push((
            "shN_centroids.webp".into(),
            encode_webp(192, 1, &vec![0; 192 * 4]),
        ));
        streams.push(("shN_labels.webp".into(), encode_webp(1, 1, &[1, 0, 0, 255])));

        let Err(error) = decode_gaussian_sog_streams(meta, streams) else {
            panic!("out-of-range SH label unexpectedly decoded");
        };
        assert!(error.to_string().contains("outside palette count"));
    }

    #[test]
    fn stores_sh_palette_label_major_and_preserves_label_rgba8() {
        let codebook = zero_codebook();
        let sh_n = format!(
            r#", "shN": {{
                "count": 65,
                "bands": 1,
                "codebook": [{codebook}],
                "files": ["shN_centroids.webp", "shN_labels.webp"]
            }}"#
        );
        let meta = parse_gaussian_sog_meta(meta_json(1, false, Some(&sh_n)).as_bytes()).unwrap();
        let mut streams = basic_streams(1, 1);
        let centroid_width = 192usize;
        let mut centroids = vec![0; centroid_width * 2 * 4];
        let label_zero = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]];
        let label_sixty_four = [
            [101, 102, 103, 104],
            [105, 106, 107, 108],
            [109, 110, 111, 112],
        ];
        for (coefficient, texel) in label_zero.into_iter().enumerate() {
            let offset = coefficient * 4;
            centroids[offset..offset + 4].copy_from_slice(&texel);
        }
        for (coefficient, texel) in label_sixty_four.into_iter().enumerate() {
            let offset = (centroid_width + coefficient) * 4;
            centroids[offset..offset + 4].copy_from_slice(&texel);
        }
        streams.push((
            "shN_centroids.webp".into(),
            encode_webp(centroid_width as u32, 2, &centroids),
        ));
        let raw_label = [64, 0, 77, 255];
        streams.push(("shN_labels.webp".into(), encode_webp(1, 1, &raw_label)));

        let asset = decode_gaussian_sog_streams(meta, streams).unwrap();
        let page = sog_page(&asset, 0);
        assert_eq!(asset.sh_degree(), 1);
        assert_eq!(page.point_stride_words(), 4);
        assert_eq!(page.point_stream()[3], u32::from_le_bytes(raw_label));
        assert_eq!(page.tables().palette_count(), 65);
        assert_eq!(page.tables().sh_centroids().len(), 65 * 3);
        assert_eq!(
            &page.tables().sh_centroids()[0..3],
            &label_zero.map(u32::from_le_bytes)
        );
        assert_eq!(
            &page.tables().sh_centroids()[64 * 3..65 * 3],
            &label_sixty_four.map(u32::from_le_bytes)
        );
    }

    #[test]
    fn enforces_archive_and_aggregate_stream_budgets() {
        let meta_bytes = meta_json(2, false, None);

        let archive_limits = SogDecodeLimits {
            max_archive_bytes: 1,
            ..SogDecodeLimits::default()
        };
        let Err(error) = load_gaussian_sog_with_limits(Cursor::new(vec![0u8; 2]), archive_limits)
        else {
            panic!("archive source budget unexpectedly accepted");
        };
        assert!(error.to_string().contains("archive has 2 bytes"));

        let meta = parse_gaussian_sog_meta(meta_bytes.as_bytes()).unwrap();
        let encoded_limits = SogDecodeLimits {
            max_total_encoded_stream_bytes: 1,
            ..SogDecodeLimits::default()
        };
        let Err(error) =
            decode_gaussian_sog_streams_with_limits(&meta, basic_streams(2, 1), encoded_limits)
        else {
            panic!("encoded stream budget unexpectedly accepted");
        };
        assert!(error.to_string().contains("encoded bytes"));

        let decoded_limits = SogDecodeLimits {
            max_total_decoded_image_bytes: 39,
            ..SogDecodeLimits::default()
        };
        let Err(error) =
            decode_gaussian_sog_streams_with_limits(&meta, basic_streams(2, 1), decoded_limits)
        else {
            panic!("decoded image budget unexpectedly accepted");
        };
        assert!(error.to_string().contains("total bytes"));
    }

    #[test]
    #[ignore = "set MYTH_SOG_TEST_ASSET to a local .sog file to run"]
    fn loads_external_multi_million_sog_asset() {
        let path = std::env::var("MYTH_SOG_TEST_ASSET").expect("MYTH_SOG_TEST_ASSET must be set");
        let file = std::fs::File::open(path).unwrap();
        let asset = load_gaussian_sog(file).unwrap();

        assert!(asset.num_points() > 1_000_000);
        assert!(asset.pages().len() > 1);
        assert!(asset.resident_source_bytes() < asset.num_points() * 128);
        assert!(asset.pages().windows(2).all(|pages| pages[1].point_offset()
            == pages[0].point_offset() + pages[0].point_count() as u64));
    }
}
