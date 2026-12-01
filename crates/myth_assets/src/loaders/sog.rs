//! PlayCanvas Spatially Ordered Gaussians (SOG) v2 loader.
//!
//! The implementation deliberately separates source assembly from runtime
//! materialization. Bundled `.sog` archives are handled by
//! [`load_gaussian_sog`], while unbundled callers can fetch a `meta.json` and
//! its declared image streams before calling
//! [`decode_gaussian_sog_v2_unbundled`]. Offline pipelines which must preserve
//! the original quantized fields can instead construct a
//! [`GaussianSogV2Source`]. All image and Gaussian decoding is pure CPU work
//! and is available on native and WebAssembly targets.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use glam::Vec3;
use image::{ImageFormat, ImageReader, Limits};
use myth_core::{AssetError, Error, Result};
use myth_gaussian::reference_math::{exp_f32_v1, sqrt_f32_v1};
use myth_gaussian::stream::codebook_q16::{
    canonical_gaussian_codebook_q16_position_f32, decode_gaussian_codebook_q16_position_component,
};
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAsset, GaussianAssetSettings, GaussianCodebookQ16Page,
    GaussianCodebookQ16Tables, GaussianColorSpace, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianSourceBasis,
};
use serde::{Deserialize, Deserializer};

const SOG_VERSION: u32 = 2;
const META_FILE: &str = "meta.json";
/// Maximum encoded size of one SOG v2 `meta.json`.
pub const MAX_SOG_METADATA_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum encoded size of one SOG v2 image stream.
pub const MAX_SOG_ENCODED_STREAM_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
pub const MAX_SOG_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub const MAX_SOG_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum combined encoded size of all streams in one SOG v2 payload.
pub const MAX_SOG_TOTAL_ENCODED_STREAM_BYTES: u64 = 128 * 1024 * 1024;

const MAX_TOTAL_DECODED_IMAGE_BYTES: u64 = 256 * 1024 * 1024;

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

/// Opaque, validated dependency description for one unbundled SOG v2 payload.
///
/// The public façade exposes only the information needed by asset pipelines;
/// decoder-specific codebooks and quantization fields remain private.
#[derive(Clone, Debug)]
pub struct GaussianSogV2Metadata {
    inner: SogMeta,
}

impl GaussianSogV2Metadata {
    /// Number of Gaussians addressed by the payload.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.inner.count()
    }

    /// Maximum spherical-harmonic degree encoded by the payload.
    #[must_use]
    pub fn sh_degree(&self) -> u32 {
        self.inner.sh_degree()
    }

    /// Whether the producer marked the source as antialiased.
    #[must_use]
    pub const fn antialias(&self) -> bool {
        self.inner.antialias
    }

    /// Required image resources in normative stream order.
    #[must_use]
    pub fn stream_files(&self) -> Vec<&str> {
        self.inner.stream_files()
    }
}

/// Parses and validates one unbundled SOG v2 `meta.json`.
pub fn parse_gaussian_sog_v2_metadata(bytes: &[u8]) -> Result<GaussianSogV2Metadata> {
    parse_gaussian_sog_meta(bytes).map(|inner| GaussianSogV2Metadata { inner })
}

/// Fully decodes an unbundled SOG v2 payload from validated metadata and
/// exactly the image resources returned by [`GaussianSogV2Metadata::stream_files`].
pub fn decode_gaussian_sog_v2_unbundled(
    metadata: GaussianSogV2Metadata,
    streams: Vec<(String, Vec<u8>)>,
) -> Result<GaussianAsset> {
    decode_gaussian_sog_v2_unbundled_source(metadata, streams)?.materialize()
}

/// Image-decodes an unbundled SOG v2 payload without expanding its quantized
/// splat records.
///
/// This is the lossless offline counterpart to
/// [`decode_gaussian_sog_v2_unbundled`]. The supplied streams must exactly
/// match [`GaussianSogV2Metadata::stream_files`].
pub fn decode_gaussian_sog_v2_unbundled_source(
    metadata: GaussianSogV2Metadata,
    streams: Vec<(String, Vec<u8>)>,
) -> Result<GaussianSogV2Source> {
    decode_gaussian_sog_chunk_with_limits(metadata.inner, streams, SogDecodeLimits::default())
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

/// Opaque, image-decoded SOG v2 source for lossless offline conversion.
///
/// This adapter retains the semantic quantized fields from the source images
/// so an asset cooker does not need to recover 16-bit position codes from
/// rounded `f32` positions. It is format-specific ingestion state, not Myth's
/// universal Gaussian runtime layout. Runtime users should normally call
/// [`load_gaussian_sog`] or [`decode_gaussian_sog_v2_unbundled`].
pub struct GaussianSogV2Source {
    meta: SogMeta,
    streams: DecodedGaussianSogStreams,
    runtime_tables: OnceLock<Arc<GaussianCodebookQ16Tables>>,
    next_semantic_page: usize,
}

impl std::fmt::Debug for GaussianSogV2Source {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianSogV2Source")
            .field("count", &self.count())
            .field("sh_degree", &self.sh_degree())
            .field("antialias", &self.antialias())
            .field("page_count", &self.page_count())
            .field("next_semantic_page", &self.next_semantic_page)
            .field(
                "runtime_tables_initialized",
                &self.runtime_tables.get().is_some(),
            )
            .finish_non_exhaustive()
    }
}

/// One semantic SOG v2 splat record retained before runtime expansion.
///
/// Bytes which are unused by the SOG v2 decoding contract, such as the alpha
/// channel of the scale image and the upper label channels, are deliberately
/// not exposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianSogV2SourceSplat {
    position_code: [u16; 3],
    scale_indices: [u8; 3],
    quaternion: [u8; 4],
    sh0: [u8; 4],
    sh_label: Option<u16>,
}

impl GaussianSogV2SourceSplat {
    /// Original 16-bit symmetric-log position code for XYZ.
    #[must_use]
    pub const fn position_code(self) -> [u16; 3] {
        self.position_code
    }

    /// RGB codebook indices from the SOG scale image.
    #[must_use]
    pub const fn scale_indices(self) -> [u8; 3] {
        self.scale_indices
    }

    /// Three encoded quaternion components and the original selector byte.
    #[must_use]
    pub const fn quaternion(self) -> [u8; 4] {
        self.quaternion
    }

    /// DC SH codebook indices and activated opacity byte.
    #[must_use]
    pub const fn sh0(self) -> [u8; 4] {
        self.sh0
    }

    /// Optional 16-bit higher-order SH palette label.
    #[must_use]
    pub const fn sh_label(self) -> Option<u16> {
        self.sh_label
    }
}

/// Borrowed, page-bounded view of quantized SOG v2 splats.
///
/// Pages follow Myth's static Gaussian page capacity. The final page may
/// contain any non-zero number of splats; callers must use [`Self::len`]
/// rather than assuming a padded or four-splat-aligned payload.
#[derive(Clone, Copy, Debug)]
pub struct GaussianSogV2SourcePage<'a> {
    source: &'a GaussianSogV2Source,
    start: usize,
    end: usize,
}

impl<'a> GaussianSogV2SourcePage<'a> {
    /// Source-local splat offset of this page.
    #[must_use]
    pub const fn first_splat(self) -> usize {
        self.start
    }

    /// Number of real splats in this page.
    #[must_use]
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    /// Whether the view is empty. Valid source pages are never empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Returns one page-local source record without copying image storage.
    #[must_use]
    pub fn get(self, index: usize) -> Option<GaussianSogV2SourceSplat> {
        if index >= self.len() {
            return None;
        }
        self.source.source_splat(self.start + index)
    }

    /// Iterates semantic records in source order.
    #[must_use = "iterate to decode the source splats"]
    pub fn splats(self) -> impl ExactSizeIterator<Item = GaussianSogV2SourceSplat> + 'a {
        let source = self.source;
        (self.start..self.end).map(move |index| {
            source
                .source_splat(index)
                .expect("validated source page range stays inside the SOG splat count")
        })
    }
}

/// One owned page of activated SOG v2 semantics before runtime quantization.
///
/// Positions retain the source decoder's final `f32` precision, rotations are
/// normalized `(w, x, y, z)` quaternions, scales and opacity are activated,
/// and SH values are laid out splat-major, coefficient-major RGB. The page
/// never passes through [`GaussianAsset`] or Myth's packed `f16` runtime
/// representation, so native authoring can consume the original SOG semantic
/// precision with bounded scratch memory.
#[derive(Debug)]
pub struct GaussianSogV2SemanticPage {
    sh_degree: u32,
    first_source_ordinal: u64,
    positions: Vec<[f32; 3]>,
    quaternions_wxyz: Vec<[f32; 4]>,
    scales: Vec<[f32; 3]>,
    opacities: Vec<f32>,
    sh_coefficients: Vec<f32>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl GaussianSogV2SemanticPage {
    /// Maximum spherical-harmonic degree represented by this page.
    #[inline]
    #[must_use]
    pub const fn sh_degree(&self) -> u32 {
        self.sh_degree
    }

    /// Number of flat SH scalar values stored for every splat.
    #[inline]
    #[must_use]
    pub const fn sh_value_count(&self) -> usize {
        (self.sh_degree as usize + 1).pow(2) * 3
    }

    /// Stable caller-selected ordinal of the first splat in this page.
    #[inline]
    #[must_use]
    pub const fn first_source_ordinal(&self) -> u64 {
        self.first_source_ordinal
    }

    /// Stable source ordinal for one page-local splat.
    #[inline]
    #[must_use]
    pub fn source_ordinal(&self, local_index: usize) -> Option<u64> {
        (local_index < self.len()).then(|| self.first_source_ordinal + local_index as u64)
    }

    /// Number of splats in this page.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether this page contains no splats.
    ///
    /// Valid semantic pages are always non-empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Source-space positions after the normative SOG symmetric-log decode.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Normalized quaternions in `(w, x, y, z)` component order.
    #[inline]
    #[must_use]
    pub fn quaternions_wxyz(&self) -> &[[f32; 4]] {
        &self.quaternions_wxyz
    }

    /// Activated non-negative scales.
    #[inline]
    #[must_use]
    pub fn scales(&self) -> &[[f32; 3]] {
        &self.scales
    }

    /// Activated opacity values in the inclusive range `0..=1`.
    #[inline]
    #[must_use]
    pub fn opacities(&self) -> &[f32] {
        &self.opacities
    }

    /// Splat-major, coefficient-major RGB spherical-harmonic values.
    #[inline]
    #[must_use]
    pub fn sh_coefficients(&self) -> &[f32] {
        &self.sh_coefficients
    }

    /// SH values belonging to one page-local splat.
    #[must_use]
    pub fn splat_sh_coefficients(&self, local_index: usize) -> Option<&[f32]> {
        let start = local_index.checked_mul(self.sh_value_count())?;
        let end = start.checked_add(self.sh_value_count())?;
        self.sh_coefficients.get(start..end)
    }

    /// Tight center-position minimum for this page.
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> Vec3 {
        self.aabb_min
    }

    /// Tight center-position maximum for this page.
    #[inline]
    #[must_use]
    pub const fn aabb_max(&self) -> Vec3 {
        self.aabb_max
    }

    /// Appends an adjacent semantic fragment without changing source order.
    ///
    /// Streamed SOG ranges are owned by spatial leaves and therefore need not
    /// align with Myth's fixed semantic-cache page boundary. This operation
    /// lets an authenticated adapter coalesce those exact range fragments into
    /// one canonical page while retaining their caller-assigned ordinal space.
    pub fn try_append_contiguous(&mut self, mut tail: Self) -> Result<()> {
        if self.sh_degree != tail.sh_degree {
            return format_error(format!(
                "SOG semantic fragments use different SH degrees ({} and {})",
                self.sh_degree, tail.sh_degree
            ));
        }
        let expected_ordinal = self
            .first_source_ordinal
            .checked_add(self.len() as u64)
            .ok_or_else(|| {
                format_asset_error("SOG semantic fragment ordinal range overflowed u64")
            })?;
        if tail.first_source_ordinal != expected_ordinal {
            return format_error(format!(
                "SOG semantic fragment begins at ordinal {}; expected {expected_ordinal}",
                tail.first_source_ordinal
            ));
        }
        let combined_count = self
            .len()
            .checked_add(tail.len())
            .ok_or_else(|| format_asset_error("SOG semantic page size overflowed usize"))?;
        if combined_count > DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return format_error(format!(
                "combined SOG semantic page contains {combined_count} splats; maximum page size is \
                 {DEFAULT_GAUSSIAN_PAGE_SPLATS}"
            ));
        }

        self.positions.append(&mut tail.positions);
        self.quaternions_wxyz.append(&mut tail.quaternions_wxyz);
        self.scales.append(&mut tail.scales);
        self.opacities.append(&mut tail.opacities);
        self.sh_coefficients.append(&mut tail.sh_coefficients);
        self.aabb_min = self.aabb_min.min(tail.aabb_min);
        self.aabb_max = self.aabb_max.max(tail.aabb_max);
        Ok(())
    }
}

impl GaussianSogV2Source {
    /// Number of splats declared by the validated source.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.meta.count
    }

    /// Number of fixed-capacity source pages, including a partial tail page.
    #[must_use]
    pub fn page_count(&self) -> usize {
        (self.meta.count as usize).div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS)
    }

    /// Returns a borrowed source page by dense page index.
    #[must_use]
    pub fn page(&self, page_index: usize) -> Option<GaussianSogV2SourcePage<'_>> {
        let start = page_index.checked_mul(DEFAULT_GAUSSIAN_PAGE_SPLATS)?;
        let count = self.meta.count as usize;
        if start >= count {
            return None;
        }
        Some(GaussianSogV2SourcePage {
            source: self,
            start,
            end: start
                .saturating_add(DEFAULT_GAUSSIAN_PAGE_SPLATS)
                .min(count),
        })
    }

    /// Decodes one arbitrary, non-empty source range into activated semantics.
    ///
    /// The range may begin at any source splat but is bounded to one standard
    /// Gaussian page. `first_source_ordinal` is deliberately supplied by the
    /// caller: a static SOG normally uses `range.start`, while a Streamed SOG
    /// adapter can concatenate selected ranges from multiple chunks into one
    /// stable global ordinal space.
    pub fn semantic_range(
        &self,
        range: Range<usize>,
        first_source_ordinal: u64,
    ) -> Result<GaussianSogV2SemanticPage> {
        if range.start >= range.end {
            return format_error("SOG semantic source range must be non-empty");
        }
        if range.end > self.meta.count as usize {
            return format_error(format!(
                "SOG semantic source range {:?} exceeds source count {}",
                range, self.meta.count
            ));
        }
        let point_count = range.end - range.start;
        if point_count > DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return format_error(format!(
                "SOG semantic source range contains {point_count} splats; maximum page size is \
                 {DEFAULT_GAUSSIAN_PAGE_SPLATS}"
            ));
        }
        first_source_ordinal
            .checked_add(point_count as u64 - 1)
            .ok_or_else(|| {
                format_asset_error("SOG semantic source ordinal range overflowed u64")
            })?;

        let sh_degree = self.sh_degree();
        let sh_value_count = (sh_degree as usize + 1)
            .pow(2)
            .checked_mul(3)
            .ok_or_else(|| format_asset_error("SOG semantic SH width overflowed usize"))?;
        let flat_sh_count = point_count
            .checked_mul(sh_value_count)
            .ok_or_else(|| format_asset_error("SOG semantic SH page size overflowed usize"))?;

        let mut positions = Vec::new();
        let mut quaternions_wxyz = Vec::new();
        let mut scales = Vec::new();
        let mut opacities = Vec::new();
        let mut sh_coefficients = Vec::new();
        positions.try_reserve_exact(point_count).map_err(|error| {
            format_asset_error(format!(
                "Unable to allocate SOG semantic positions: {error}"
            ))
        })?;
        quaternions_wxyz
            .try_reserve_exact(point_count)
            .map_err(|error| {
                format_asset_error(format!(
                    "Unable to allocate SOG semantic quaternions: {error}"
                ))
            })?;
        scales.try_reserve_exact(point_count).map_err(|error| {
            format_asset_error(format!("Unable to allocate SOG semantic scales: {error}"))
        })?;
        opacities.try_reserve_exact(point_count).map_err(|error| {
            format_asset_error(format!(
                "Unable to allocate SOG semantic opacities: {error}"
            ))
        })?;
        sh_coefficients
            .try_reserve_exact(flat_sh_count)
            .map_err(|error| {
                format_asset_error(format!(
                    "Unable to allocate SOG semantic spherical harmonics: {error}"
                ))
            })?;

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for source_index in range {
            let source_splat = self.source_splat(source_index).ok_or_else(|| {
                format_asset_error(format!(
                    "Validated SOG semantic range lost source splat {source_index}"
                ))
            })?;
            let position = self.decode_position_code(source_splat.position_code())?;
            let position_vec = Vec3::from_array(position);
            aabb_min = aabb_min.min(position_vec);
            aabb_max = aabb_max.max(position_vec);
            positions.push(position);
            quaternions_wxyz.push(decode_sog_semantic_quaternion(
                source_splat.quaternion(),
                source_index,
            )?);

            let scale_indices = source_splat.scale_indices();
            scales.push([
                exp_f32_v1(self.meta.scales.codebook[scale_indices[0] as usize]),
                exp_f32_v1(self.meta.scales.codebook[scale_indices[1] as usize]),
                exp_f32_v1(self.meta.scales.codebook[scale_indices[2] as usize]),
            ]);
            let sh0 = source_splat.sh0();
            opacities.push(f32::from(sh0[3]) / 255.0);
            sh_coefficients.extend([
                self.meta.sh0.codebook[sh0[0] as usize],
                self.meta.sh0.codebook[sh0[1] as usize],
                self.meta.sh0.codebook[sh0[2] as usize],
            ]);

            if sh_degree > 0 {
                let label = source_splat.sh_label().ok_or_else(|| {
                    format_asset_error(format!(
                        "SOG semantic splat {source_index} is missing its SH palette label"
                    ))
                })?;
                let sh_n_codebook = self.meta.sh_n.as_ref().ok_or_else(|| {
                    format_asset_error(
                        "SOG semantic source declares higher-order SH without a codebook",
                    )
                })?;
                for coefficient in 0..self.sh_ac_coefficient_count() {
                    let rgb = self
                        .sh_palette_rgb(u32::from(label), coefficient)
                        .ok_or_else(|| {
                            format_asset_error(format!(
                                "SOG semantic splat {source_index} references unavailable SH \
                                 palette label {label} coefficient {coefficient}"
                            ))
                        })?;
                    sh_coefficients.extend([
                        sh_n_codebook.codebook[rgb[0] as usize],
                        sh_n_codebook.codebook[rgb[1] as usize],
                        sh_n_codebook.codebook[rgb[2] as usize],
                    ]);
                }
            }
        }
        debug_assert_eq!(sh_coefficients.len(), flat_sh_count);

        Ok(GaussianSogV2SemanticPage {
            sh_degree,
            first_source_ordinal,
            positions,
            quaternions_wxyz,
            scales,
            opacities,
            sh_coefficients,
            aabb_min,
            aabb_max,
        })
    }

    /// Decodes one indexed source page into activated semantics.
    ///
    /// This lookup does not inspect or change the sequential semantic cursor.
    pub fn semantic_page(&self, page_index: usize) -> Result<Option<GaussianSogV2SemanticPage>> {
        let Some(page) = self.page(page_index) else {
            return Ok(None);
        };
        Ok(Some(
            self.semantic_range(page.start..page.end, page.start as u64)?,
        ))
    }

    /// Moves the sequential semantic cursor to an indexed page boundary.
    pub fn seek_to_page(&mut self, page_index: usize) -> Result<()> {
        if page_index > self.page_count() {
            return format_error(format!(
                "SOG semantic page index {page_index} exceeds page count {}",
                self.page_count()
            ));
        }
        self.next_semantic_page = page_index;
        Ok(())
    }

    /// Decodes the next owned semantic page.
    ///
    /// A failed decode leaves the cursor unchanged and can be retried or
    /// replaced with [`Self::seek_to_page`].
    pub fn next_semantic_page(&mut self) -> Result<Option<GaussianSogV2SemanticPage>> {
        let Some(page) = self.semantic_page(self.next_semantic_page)? else {
            return Ok(None);
        };
        self.next_semantic_page += 1;
        Ok(Some(page))
    }

    /// Maximum spherical-harmonic degree encoded by the source.
    #[must_use]
    pub fn sh_degree(&self) -> u32 {
        self.meta.sh_degree()
    }

    /// Whether the producer marked this source as antialiased.
    #[must_use]
    pub const fn antialias(&self) -> bool {
        self.meta.antialias
    }

    /// Runtime settings used by the existing SOG materialization path.
    #[must_use]
    pub const fn runtime_settings(&self) -> GaussianAssetSettings {
        GaussianAssetSettings {
            mip_splatting: self.meta.antialias,
            kernel_size: 0.3,
            color_space: GaussianColorSpace::SrgbRec709Display,
        }
    }

    /// Exact source-to-render-local basis used by SOG assets.
    #[must_use]
    pub const fn source_basis(&self) -> GaussianSourceBasis {
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL
    }

    /// Per-axis minimum bounds in the SOG symmetric-log position domain.
    #[must_use]
    pub const fn means_log_min(&self) -> [f64; 3] {
        self.meta.means.mins
    }

    /// Per-axis maximum bounds in the SOG symmetric-log position domain.
    #[must_use]
    pub const fn means_log_max(&self) -> [f64; 3] {
        self.meta.means.maxs
    }

    /// Original 256-entry logarithmic-scale codebook.
    #[must_use]
    pub fn scale_codebook(&self) -> &[f32] {
        &self.meta.scales.codebook
    }

    /// Original 256-entry degree-zero SH codebook.
    #[must_use]
    pub fn sh0_codebook(&self) -> &[f32] {
        &self.meta.sh0.codebook
    }

    /// Original 256-entry higher-order SH codebook, when present.
    #[must_use]
    pub fn sh_n_codebook(&self) -> Option<&[f32]> {
        self.meta
            .sh_n
            .as_ref()
            .map(|description| description.codebook.as_slice())
    }

    /// Number of higher-order SH palette records.
    #[must_use]
    pub fn sh_palette_count(&self) -> u32 {
        self.meta
            .sh_n
            .as_ref()
            .map_or(0, |description| description.count)
    }

    /// Number of AC coefficient RGB entries in each palette record.
    #[must_use]
    pub fn sh_ac_coefficient_count(&self) -> usize {
        self.meta
            .sh_n
            .as_ref()
            .map_or(0, |description| match description.bands {
                1 => 3,
                2 => 8,
                3 => 15,
                _ => unreachable!("SOG metadata validation constrains SH bands"),
            })
    }

    /// Returns one palette coefficient as its semantic RGB codebook indices.
    #[must_use]
    pub fn sh_palette_rgb(&self, label: u32, coefficient: usize) -> Option<[u8; 3]> {
        let description = self.meta.sh_n.as_ref()?;
        let (centroids, _) = self.streams.sh_n.as_ref()?;
        let coefficient_count = self.sh_ac_coefficient_count();
        if label >= description.count || coefficient >= coefficient_count {
            return None;
        }
        let label = label as usize;
        let source_x = (label % 64) * coefficient_count + coefficient;
        let source_y = label / 64;
        let texel = centroids.texel_xy(source_x, source_y);
        Some([texel[0], texel[1], texel[2]])
    }

    /// Iterates the semantic SH palette in label-major, coefficient-major
    /// order. Alpha padding from the source image is omitted.
    pub fn sh_palette_rgb_entries(
        &self,
    ) -> impl ExactSizeIterator<Item = [u8; 3]> + DoubleEndedIterator + '_ {
        let coefficient_count = self.sh_ac_coefficient_count();
        let entry_count = self.sh_palette_count() as usize * coefficient_count;
        (0..entry_count).map(move |index| {
            let label = index / coefficient_count;
            let coefficient = index % coefficient_count;
            self.sh_palette_rgb(label as u32, coefficient)
                .expect("validated SOG palette coordinates remain addressable")
        })
    }

    /// Expands one raw position code with the same f64 interpolation and
    /// final f32 cast used by runtime materialization.
    pub fn decode_position_code(&self, code: [u16; 3]) -> Result<[f32; 3]> {
        let mut position = [0.0; 3];
        for axis in 0..3 {
            let [low, high] = code[axis].to_le_bytes();
            position[axis] = decode_sog_mean(
                self.meta.means.mins[axis],
                self.meta.means.maxs[axis],
                low,
                high,
            )?;
        }
        Ok(position)
    }

    /// Materializes the complete source into the existing compact runtime
    /// representation.
    pub fn materialize(&self) -> Result<GaussianAsset> {
        self.materialize_range(0..self.meta.count as usize, 0)
    }

    /// Materializes one source-index range for the existing runtime path.
    ///
    /// `lod` is semantic metadata only; streamed callers retain ownership of
    /// stable cache and GPU page identity.
    pub fn materialize_range(&self, range: Range<usize>, lod: u16) -> Result<GaussianAsset> {
        let tables = self.runtime_tables()?;
        decode_gaussian_sog_range_with_tables(&self.meta, &self.streams, range, lod, &tables)
    }

    fn source_splat(&self, index: usize) -> Option<GaussianSogV2SourceSplat> {
        if index >= self.meta.count as usize {
            return None;
        }
        let means_l = self.streams.means_l.texel(index);
        let means_u = self.streams.means_u.texel(index);
        let scales = self.streams.scales.texel(index);
        let quaternion = self.streams.quats.texel(index);
        let sh0 = self.streams.sh0.texel(index);
        let sh_label = self.streams.sh_n.as_ref().map(|(_, labels)| {
            let label = labels.texel(index);
            u16::from_le_bytes([label[0], label[1]])
        });
        Some(GaussianSogV2SourceSplat {
            position_code: [
                u16::from_le_bytes([means_l[0], means_u[0]]),
                u16::from_le_bytes([means_l[1], means_u[1]]),
                u16::from_le_bytes([means_l[2], means_u[2]]),
            ],
            scale_indices: [scales[0], scales[1], scales[2]],
            quaternion,
            sh0,
            sh_label,
        })
    }

    fn runtime_tables(&self) -> Result<Arc<GaussianCodebookQ16Tables>> {
        if let Some(tables) = self.runtime_tables.get() {
            return Ok(Arc::clone(tables));
        }
        let tables = build_sog_tables(&self.meta, &self.streams)?;
        if self.runtime_tables.set(Arc::clone(&tables)).is_ok() {
            return Ok(tables);
        }
        Ok(Arc::clone(self.runtime_tables.get().expect(
            "another caller initialized the SOG runtime tables",
        )))
    }
}

fn decode_sog_semantic_quaternion(encoded: [u8; 4], source_index: usize) -> Result<[f32; 4]> {
    // Keep this scalar sequence bit-for-bit aligned with the existing SOG
    // runtime materialization in `myth_resources::gaussian_splat`.
    let values = [
        (f32::from(encoded[0]) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
        (f32::from(encoded[1]) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
        (f32::from(encoded[2]) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
    ];
    let omitted = encoded[3].checked_sub(252).ok_or_else(|| {
        format_asset_error(format!(
            "SOG quaternion selector {} at splat {source_index} is outside 252..=255",
            encoded[3]
        ))
    })? as usize;
    if omitted > 3 {
        return format_error(format!(
            "SOG quaternion selector {} at splat {source_index} is outside 252..=255",
            encoded[3]
        ));
    }
    let omitted_value =
        sqrt_f32_v1((1.0 - values.iter().map(|value| value * value).sum::<f32>()).max(0.0));
    let mut quaternion = [0.0; 4];
    let mut source = 0;
    for (component, output) in quaternion.iter_mut().enumerate() {
        if component == omitted {
            *output = omitted_value;
        } else {
            *output = values[source];
            source += 1;
        }
    }
    Ok(quaternion)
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

/// Loads a bundled `.sog` archive as an opaque quantized offline source.
///
/// The archive and image validation contract is identical to
/// [`load_gaussian_sog`], but the original 16-bit position codes and compact
/// attribute channels remain available through page-bounded source views.
pub fn load_gaussian_sog_v2_source<R: Read + Seek>(reader: R) -> Result<GaussianSogV2Source> {
    load_gaussian_sog_source_with_limits(reader, SogDecodeLimits::default())
}

fn load_gaussian_sog_with_limits<R: Read + Seek>(
    reader: R,
    limits: SogDecodeLimits,
) -> Result<GaussianAsset> {
    load_gaussian_sog_source_with_limits(reader, limits)?.materialize()
}

fn load_gaussian_sog_source_with_limits<R: Read + Seek>(
    mut reader: R,
    limits: SogDecodeLimits,
) -> Result<GaussianSogV2Source> {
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

    decode_gaussian_sog_chunk_with_limits(meta, streams, limits)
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
) -> Result<GaussianSogV2Source> {
    decode_gaussian_sog_chunk_with_limits(meta, streams, SogDecodeLimits::default())
}

fn decode_gaussian_sog_chunk_with_limits(
    meta: SogMeta,
    streams: Vec<(String, Vec<u8>)>,
    limits: SogDecodeLimits,
) -> Result<GaussianSogV2Source> {
    validate_gaussian_sog_meta(&meta)?;
    let decoded = decode_gaussian_sog_images(&meta, streams, limits)?;
    Ok(GaussianSogV2Source {
        meta,
        streams: decoded,
        runtime_tables: OnceLock::new(),
        next_semantic_page: 0,
    })
}

/// Materializes one splat-index range from a decoded chunk. `lod` is semantic
/// metadata only; the outer Streamed SOG page key remains responsible for
/// stable cache and GPU identity.
pub(crate) fn decode_gaussian_sog_chunk_range(
    chunk: &GaussianSogV2Source,
    range: Range<usize>,
    lod: u16,
) -> Result<GaussianAsset> {
    chunk.materialize_range(range, lod)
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
    tables: &Arc<GaussianCodebookQ16Tables>,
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
        color_space: GaussianColorSpace::SrgbRec709Display,
    };
    GaussianAsset::new(
        pages,
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
        settings,
    )
    .map_err(|error| format_asset_error(format!("Invalid SOG runtime asset: {error}")))
}

fn build_sog_tables(
    meta: &SogMeta,
    streams: &DecodedGaussianSogStreams,
) -> Result<Arc<GaussianCodebookQ16Tables>> {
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

    GaussianCodebookQ16Tables::new(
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
    tables: Arc<GaussianCodebookQ16Tables>,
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
            let label = labels.texel(source_index);
            // SOG stores the u16 label in RG; BA are image padding, while the
            // Codebook-Q16 runtime word reserves its high 16 bits as zero.
            point_stream.push(u32::from(u16::from_le_bytes([label[0], label[1]])));
        }
    }

    let page_id = u32::try_from(page_index)
        .map(GaussianPageId::new)
        .map_err(|_| format_asset_error("SOG page count exceeds the u32 runtime ABI"))?;
    let encoding = GaussianCodebookQ16Page::new(positions, point_stream, tables)
        .map(GaussianPageEncoding::CodebookQ16)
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
    if !meta.scales.codebook.iter().all(|value| {
        let scale = exp_f32_v1(*value);
        scale.is_finite() && scale > 0.0 && (scale * scale).is_finite()
    }) {
        return format_error(
            "SOG scales codebook does not expand to finite positive values with finite squares",
        );
    }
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
        return format_error("SOG stream path must be a safe relative URI path");
    }

    for component in path.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return format_error("SOG stream path contains an unsafe path component");
        }
        let lowercase = component.to_ascii_lowercase();
        if lowercase.contains("%2e") || lowercase.contains("%2f") || lowercase.contains("%5c") {
            return format_error("SOG stream path contains an encoded path separator or dot");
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
    for index in 0..count {
        let selector = streams.quats.texel(index)[3];
        if !(252..=255).contains(&selector) {
            return format_error(format!(
                "SOG quaternion selector {selector} at splat {index} is outside 252..=255"
            ));
        }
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
    let value = decode_gaussian_codebook_q16_position_component(min, max, quantized);
    if !value.is_finite() || value < f64::from(f32::MIN) || value > f64::from(f32::MAX) {
        return format_error(format!(
            "Decoded SOG mean cannot be represented as finite f32 for log-domain value {log_value}"
        ));
    }
    Ok(canonical_gaussian_codebook_q16_position_f32(value))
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

    fn sog_page(asset: &GaussianAsset, index: usize) -> &GaussianCodebookQ16Page {
        let GaussianPageEncoding::CodebookQ16(page) = asset.pages()[index].encoding() else {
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
    fn sog_wire_contract_remains_bounded_to_sh3() {
        let sh_n = format!(
            r#", "shN": {{
                "count": 1,
                "bands": 4,
                "codebook": [{}],
                "files": ["shN_centroids.webp", "shN_labels.webp"]
            }}"#,
            zero_codebook()
        );
        let error = parse_gaussian_sog_meta(meta_json(1, false, Some(&sh_n)).as_bytes())
            .expect_err("SOG v2 must not inherit the runtime's SPZ SH4 capability");
        assert!(error.to_string().contains("outside 1..=3"));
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
        // Log-scale, decoded linear-scale, and SH0 tables are shared.
        assert_eq!(asset.resident_source_bytes(), 3 * 256 * 4 + 24);

        let full = decode_gaussian_sog_streams(meta, streams).unwrap();
        assert_eq!(full.num_points(), 2);
        assert_eq!(full.resident_source_bytes(), 3 * 256 * 4 + 2 * 24);
    }

    #[test]
    fn raw_source_codes_and_f64_bounds_match_runtime_materialization() {
        let metadata_json = meta_json(2, true, None)
            .replace("\"mins\": [0.0, 0.0, 0.0]", "\"mins\": [-2.0, -1.0, -0.5]")
            .replace("\"maxs\": [0.0, 0.0, 0.0]", "\"maxs\": [2.0, 1.0, 0.5]");
        let metadata = parse_gaussian_sog_v2_metadata(metadata_json.as_bytes()).unwrap();
        let mut streams = basic_streams(2, 1);
        let replacement = [
            ("means_l.webp", vec![0x34, 0x78, 0xbc, 0xaa, 1, 2, 3, 4]),
            ("means_u.webp", vec![0x12, 0x56, 0x9a, 0xbb, 5, 6, 7, 8]),
            ("scales.webp", vec![9, 10, 11, 240, 12, 13, 14, 241]),
            ("quats.webp", vec![101, 102, 103, 252, 104, 105, 106, 253]),
            ("sh0.webp", vec![15, 16, 17, 200, 18, 19, 20, 201]),
        ];
        for (name, rgba) in replacement {
            streams
                .iter_mut()
                .find(|(stream_name, _)| stream_name == name)
                .unwrap()
                .1 = encode_webp(2, 1, &rgba);
        }

        let source = decode_gaussian_sog_v2_unbundled_source(metadata, streams).unwrap();
        assert_eq!(source.count(), 2);
        assert!(source.runtime_tables.get().is_none());
        assert_eq!(
            source.means_log_min().map(f64::to_bits),
            [-2.0_f64, -1.0, -0.5].map(f64::to_bits)
        );
        assert_eq!(
            source.means_log_max().map(f64::to_bits),
            [2.0_f64, 1.0, 0.5].map(f64::to_bits)
        );
        assert_eq!(
            source.source_basis(),
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL
        );
        assert_eq!(
            source.runtime_settings(),
            GaussianAssetSettings {
                mip_splatting: true,
                kernel_size: 0.3,
                color_space: GaussianColorSpace::SrgbRec709Display,
            }
        );

        let page = source.page(0).unwrap();
        let first = page.get(0).unwrap();
        assert_eq!(first.position_code(), [0x1234, 0x5678, 0x9abc]);
        assert_eq!(first.scale_indices(), [9, 10, 11]);
        assert_eq!(first.quaternion(), [101, 102, 103, 252]);
        assert_eq!(first.sh0(), [15, 16, 17, 200]);
        assert_eq!(first.sh_label(), None);
        assert_eq!(page.splats().count(), 2);

        let expected_position = source.decode_position_code(first.position_code()).unwrap();
        assert!(source.runtime_tables.get().is_none());
        let asset = source.materialize().unwrap();
        assert!(source.runtime_tables.get().is_some());
        let runtime_page = sog_page(&asset, 0);
        assert_eq!(
            runtime_page.positions()[0].map(f32::to_bits),
            expected_position.map(f32::to_bits)
        );
        let runtime_words = &runtime_page.point_stream()[..3];
        assert_eq!(&runtime_words[0].to_le_bytes()[..3], &first.scale_indices());
        assert_eq!(runtime_words[1].to_le_bytes(), first.quaternion());
        assert_eq!(runtime_words[2].to_le_bytes(), first.sh0());
    }

    #[test]
    fn semantic_page_matches_the_existing_sog_runtime_materialization() {
        let scale_codebook = (0..256)
            .map(|index| (index as f32 - 128.0) / 64.0)
            .collect::<Vec<_>>();
        let sh0_codebook = (0..256)
            .map(|index| index as f32 / 16.0 - 8.0)
            .collect::<Vec<_>>();
        let sh_n_codebook = (0..256)
            .map(|index| index as f32 / 32.0 - 4.0)
            .collect::<Vec<_>>();
        let encode_codebook = |values: &[f32]| {
            values
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        let metadata_json = format!(
            r#"{{
                "version": 2,
                "asset": {{ "generator": "myth-semantic-page-test" }},
                "count": 2,
                "antialias": true,
                "means": {{
                    "mins": [-2.0, -1.0, -0.5],
                    "maxs": [2.0, 1.0, 0.5],
                    "files": ["means_l.webp", "means_u.webp"]
                }},
                "scales": {{
                    "codebook": [{}],
                    "files": ["scales.webp"]
                }},
                "quats": {{ "files": ["quats.webp"] }},
                "sh0": {{
                    "codebook": [{}],
                    "files": ["sh0.webp"]
                }},
                "shN": {{
                    "count": 1,
                    "bands": 1,
                    "codebook": [{}],
                    "files": ["shN_centroids.webp", "shN_labels.webp"]
                }}
            }}"#,
            encode_codebook(&scale_codebook),
            encode_codebook(&sh0_codebook),
            encode_codebook(&sh_n_codebook),
        );
        let metadata = parse_gaussian_sog_v2_metadata(metadata_json.as_bytes()).unwrap();
        let mut centroids = vec![0_u8; 192 * 4];
        for (coefficient, rgb) in [[21, 22, 23], [24, 25, 26], [27, 28, 29]]
            .into_iter()
            .enumerate()
        {
            centroids[coefficient * 4..coefficient * 4 + 4]
                .copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        let streams = vec![
            (
                "means_l.webp".into(),
                encode_webp(2, 1, &[0x34, 0x78, 0xbc, 0, 1, 2, 3, 0]),
            ),
            (
                "means_u.webp".into(),
                encode_webp(2, 1, &[0x12, 0x56, 0x9a, 0, 5, 6, 7, 0]),
            ),
            (
                "scales.webp".into(),
                encode_webp(2, 1, &[9, 10, 11, 0, 12, 13, 14, 0]),
            ),
            (
                "quats.webp".into(),
                encode_webp(2, 1, &[101, 102, 103, 252, 104, 105, 106, 253]),
            ),
            (
                "sh0.webp".into(),
                encode_webp(2, 1, &[15, 16, 17, 200, 18, 19, 20, 201]),
            ),
            ("shN_centroids.webp".into(), encode_webp(192, 1, &centroids)),
            (
                "shN_labels.webp".into(),
                encode_webp(2, 1, &[0, 0, 0, 255, 0, 0, 0, 255]),
            ),
        ];
        let mut source = decode_gaussian_sog_v2_unbundled_source(metadata, streams).unwrap();

        // Select the second splat to prove arbitrary source ranges retain a
        // caller-defined global ordinal rather than assuming local chunk order.
        let semantic = source.semantic_range(1..2, 41).unwrap();
        let expected_position = [
            decode_sog_mean(-2.0, 2.0, 1, 5).unwrap(),
            decode_sog_mean(-1.0, 1.0, 2, 6).unwrap(),
            decode_sog_mean(-0.5, 0.5, 3, 7).unwrap(),
        ];
        let expected_sh = [
            sh0_codebook[18],
            sh0_codebook[19],
            sh0_codebook[20],
            sh_n_codebook[21],
            sh_n_codebook[22],
            sh_n_codebook[23],
            sh_n_codebook[24],
            sh_n_codebook[25],
            sh_n_codebook[26],
            sh_n_codebook[27],
            sh_n_codebook[28],
            sh_n_codebook[29],
        ];
        assert_eq!(semantic.sh_degree(), 1);
        assert_eq!(semantic.sh_value_count(), 12);
        assert_eq!(semantic.first_source_ordinal(), 41);
        assert_eq!(semantic.source_ordinal(0), Some(41));
        assert_eq!(semantic.source_ordinal(1), None);
        assert_eq!(
            semantic.positions()[0].map(f32::to_bits),
            expected_position.map(f32::to_bits)
        );
        assert_eq!(
            semantic.scales()[0].map(f32::to_bits),
            [
                exp_f32_v1(scale_codebook[12]),
                exp_f32_v1(scale_codebook[13]),
                exp_f32_v1(scale_codebook[14]),
            ]
            .map(f32::to_bits)
        );
        assert_eq!(
            semantic.opacities()[0].to_bits(),
            (201.0_f32 / 255.0).to_bits()
        );
        assert_eq!(
            semantic.splat_sh_coefficients(0).unwrap(),
            expected_sh.as_slice()
        );
        assert_eq!(semantic.aabb_min(), Vec3::from_array(expected_position));
        assert_eq!(semantic.aabb_max(), Vec3::from_array(expected_position));
        let quaternion_length = semantic.quaternions_wxyz()[0]
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((quaternion_length - 1.0).abs() <= 1e-6);

        // The established runtime path intentionally rounds activated values
        // to f16 and quaternions to smallest-three. Compare after those known
        // runtime quantizers, proving the semantic page has the same meaning
        // without using GaussianAsset as its decoder.
        let runtime_asset = source.materialize_range(1..2, 0).unwrap();
        let runtime_page = runtime_asset.pages()[0]
            .encoding()
            .transcode_to_myth_packed_v1()
            .unwrap();
        let runtime_splat = runtime_page.splats()[0];
        assert_eq!(
            runtime_splat.position().map(f32::to_bits),
            semantic.positions()[0].map(f32::to_bits)
        );
        let (runtime_quaternion, runtime_scale, runtime_opacity) =
            runtime_splat.runtime_components();
        for (runtime, decoded) in runtime_quaternion
            .into_iter()
            .zip(semantic.quaternions_wxyz()[0])
        {
            assert!((runtime - decoded).abs() <= 0.002);
        }
        assert_eq!(
            runtime_scale.map(f32::to_bits),
            semantic.scales()[0].map(|value| half::f16::from_f32(value).to_f32().to_bits())
        );
        assert_eq!(
            runtime_opacity.to_bits(),
            half::f16::from_f32(semantic.opacities()[0])
                .to_f32()
                .to_bits()
        );
        let runtime_sh = runtime_page
            .sh_table()
            .words()
            .iter()
            .flat_map(|word| {
                [
                    half::f16::from_bits(*word as u16).to_f32(),
                    half::f16::from_bits((*word >> 16) as u16).to_f32(),
                ]
            })
            .take(semantic.sh_value_count())
            .collect::<Vec<_>>();
        let rounded_semantic_sh = semantic
            .sh_coefficients()
            .iter()
            .copied()
            .map(|value| half::f16::from_f32(value).to_f32())
            .collect::<Vec<_>>();
        assert_eq!(runtime_sh, rounded_semantic_sh);

        source.seek_to_page(0).unwrap();
        let sequential = source.next_semantic_page().unwrap().unwrap();
        assert_eq!(sequential.len(), 2);
        assert_eq!(sequential.first_source_ordinal(), 0);
        assert!(source.next_semantic_page().unwrap().is_none());
    }

    #[test]
    fn splits_native_and_raw_source_storage_with_a_non_four_splat_tail() {
        let count = DEFAULT_GAUSSIAN_PAGE_SPLATS + 3;
        let meta =
            parse_gaussian_sog_meta(meta_json(count as u32, false, None).as_bytes()).unwrap();
        let decoded = basic_decoded_streams(count);
        let source = GaussianSogV2Source {
            meta,
            streams: decoded,
            runtime_tables: OnceLock::new(),
            next_semantic_page: 0,
        };
        let tail = source.page(1).unwrap();
        assert_eq!(source.page_count(), 2);
        assert_eq!(tail.first_splat(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(tail.len(), 3);
        assert_eq!(tail.splats().len(), 3);
        assert!(tail.get(2).is_some());
        assert!(tail.get(3).is_none());
        assert!(source.page(2).is_none());

        let asset = source.materialize().unwrap();

        assert_eq!(asset.pages().len(), 2);
        assert_eq!(asset.pages()[0].point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(asset.pages()[1].point_count(), 3);
        assert_eq!(asset.pages()[0].point_offset(), 0);
        assert_eq!(
            asset.pages()[1].point_offset(),
            DEFAULT_GAUSSIAN_PAGE_SPLATS as u64
        );
        assert!(Arc::ptr_eq(
            sog_page(&asset, 0).tables(),
            sog_page(&asset, 1).tables()
        ));

        let expected_bytes = 3 * 256 * 4 + count * (3 * 4 + 3 * 4);
        assert_eq!(asset.resident_source_bytes(), expected_bytes);
        assert!(asset.resident_source_bytes() < count * 32);
    }

    #[test]
    fn loads_in_memory_bundle() {
        let meta = meta_json(2, true, None);
        let streams = basic_streams(2, 1);
        let bytes = bundle(&meta, &streams);
        let source = load_gaussian_sog_v2_source(Cursor::new(bytes.clone())).unwrap();
        assert_eq!(source.count(), 2);
        assert_eq!(source.page_count(), 1);
        let asset = source.materialize().unwrap();

        assert_eq!(asset.num_points(), 2);
        assert_eq!(asset.pages().len(), 1);
        assert_eq!(sog_page(&asset, 0).positions().len(), 2);
        assert!(asset.settings().mip_splatting);
        assert_eq!(asset.aabb_min(), Vec3::ZERO);
        assert_eq!(asset.aabb_max(), Vec3::ZERO);

        let wrapped = load_gaussian_sog(Cursor::new(bytes)).unwrap();
        assert_eq!(wrapped.num_points(), asset.num_points());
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
    fn stores_sh_palette_label_major_and_canonicalizes_label_padding() {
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

        let source = decode_gaussian_sog_chunk(meta, streams).unwrap();
        assert_eq!(source.sh_degree(), 1);
        assert_eq!(source.sh_palette_count(), 65);
        assert_eq!(source.sh_ac_coefficient_count(), 3);
        assert_eq!(source.sh_palette_rgb(0, 0), Some([1, 2, 3]));
        assert_eq!(source.sh_palette_rgb(64, 2), Some([109, 110, 111]));
        assert_eq!(source.sh_palette_rgb(65, 0), None);
        assert_eq!(source.page(0).unwrap().get(0).unwrap().sh_label(), Some(64));
        let asset = source.materialize().unwrap();
        let page = sog_page(&asset, 0);
        assert_eq!(asset.sh_degree(), 1);
        assert_eq!(page.point_stride_words(), 4);
        assert_eq!(page.point_stream()[3], 64);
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
