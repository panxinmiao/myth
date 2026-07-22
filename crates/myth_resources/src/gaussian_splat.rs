//! 3D Gaussian Splatting data types.
//!
//! Defines GPU-aligned structures for representing 3D Gaussian primitives,
//! the encoding-aware [`GaussianAsset`] runtime model, and the legacy expanded
//! [`GaussianCloud`] representation retained for explicit compatibility tools.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat3, Vec3};
use half::f16;

/// Exact axis mapping from decoded Gaussian source coordinates to render-local
/// coordinates.
///
/// Each entry selects one signed source axis for the corresponding render-local
/// axis. Values are encoded as `±1 = X`, `±2 = Y`, and `±3 = Z`. Restricting
/// this contract to signed permutations keeps covariance and SH transforms
/// lossless while allowing each asset format to retain its native layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GaussianSourceBasis {
    signed_axes: [i8; 3],
}

impl GaussianSourceBasis {
    /// Source coordinates already match Myth render-local coordinates.
    pub const IDENTITY: Self = Self {
        signed_axes: [1, 2, 3],
    };

    /// PLY/RDF coordinates mapped to Myth's existing Gaussian render frame.
    ///
    /// This is the historical 180° rotation around X used by Myth's PLY, NPZ,
    /// SOG, and normalized SPZ loaders.
    pub const PLY_RDF_TO_RENDER_LOCAL: Self = Self {
        signed_axes: [1, -2, -3],
    };

    /// Creates a validated signed-axis permutation.
    pub fn try_from_signed_axes(signed_axes: [i8; 3]) -> Result<Self, GaussianDataError> {
        let mut seen = [false; 3];
        for axis in signed_axes {
            let index = axis
                .unsigned_abs()
                .checked_sub(1)
                .filter(|index| *index < 3)
                .ok_or_else(|| {
                    GaussianDataError::new(
                        "Gaussian source basis axes must be encoded as ±1, ±2, or ±3",
                    )
                })? as usize;
            if std::mem::replace(&mut seen[index], true) {
                return Err(GaussianDataError::new(
                    "Gaussian source basis must use each source axis exactly once",
                ));
            }
        }
        Ok(Self { signed_axes })
    }

    /// Returns the compact signed-axis encoding.
    #[inline]
    #[must_use]
    pub const fn signed_axes(self) -> [i8; 3] {
        self.signed_axes
    }

    /// Maps one source-space point into render-local space.
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: Vec3) -> Vec3 {
        let source = point.to_array();
        Vec3::from_array(self.signed_axes.map(|axis| {
            let value = source[(axis.unsigned_abs() - 1) as usize];
            if axis < 0 { -value } else { value }
        }))
    }

    /// Returns this source-to-render-local mapping as an affine transform.
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> Affine3A {
        Affine3A::from_mat3(Mat3::from_cols(
            self.transform_point3(Vec3::X),
            self.transform_point3(Vec3::Y),
            self.transform_point3(Vec3::Z),
        ))
    }
}

/// Process-wide identity for one immutable encoded Gaussian source payload.
static NEXT_GAUSSIAN_SOURCE_IDENTITY: AtomicU64 = AtomicU64::new(1);
static NEXT_GAUSSIAN_TABLE_IDENTITY: AtomicU64 = AtomicU64::new(1);

#[inline]
fn allocate_gaussian_source_identity() -> u64 {
    NEXT_GAUSSIAN_SOURCE_IDENTITY
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |identity| {
            identity.checked_add(1)
        })
        .expect("Gaussian source identity space exhausted")
}

#[inline]
fn allocate_gaussian_table_identity() -> u64 {
    NEXT_GAUSSIAN_TABLE_IDENTITY
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |identity| {
            identity.checked_add(1)
        })
        .expect("Gaussian table identity space exhausted")
}

// ─── GPU Structures ────────────────────────────────────────────────────────

/// A single 3D Gaussian primitive in GPU-ready layout.
///
/// Position (`x`, `y`, `z`) and opacity are stored as `f32`.
/// Covariance is stored as the upper triangle of a symmetric 3×3 matrix
/// (6 `f16` values packed into 3 `u32` slots) to match the format used
/// in the preprocessing compute shader.
///
/// The spherical-harmonic data lives in a separate [`GaussianSHCoefficients`]
/// table. Each splat stores an index into that table so NPZ assets can keep
/// their shared SH features compressed instead of expanding them per point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GaussianSplat {
    /// Decoded source-space x coordinate.
    pub x: f32,
    /// Decoded source-space y coordinate.
    pub y: f32,
    /// Decoded source-space z coordinate.
    pub z: f32,
    /// Activated opacity stored as a packed `f16` pair
    /// (only the lower half-float is used; the upper half is padding).
    pub opacity: u32,
    /// Index into the SH coefficient table.
    pub sh_idx: u32,
    /// Upper triangle of the 3×3 covariance matrix, packed as
    /// `[pack2x16float(c00, c01), pack2x16float(c02, c11), pack2x16float(c12, c22)]`.
    pub cov: [u32; 3],
}

/// Per-Gaussian spherical harmonic coefficients (up to degree 3).
///
/// 16 RGB coefficients × 3 channels = 48 half-floats packed into 24 `u32`
/// slots via `pack2x16float`.  Degree-0 is the base colour; higher degrees
/// capture view-dependent colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GaussianSHCoefficients {
    /// 24 packed `u32` values, each containing two `f16` channel values.
    pub data: [u32; 24],
}

/// Intermediate 2D screen-space splat produced by the preprocessing
/// compute shader.  Consumed by the rendering vertex shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Splat2D {
    /// Screen-space centre
    pub pos: [f32; 2],
    /// Scaled eigenvector 0 (2 × f16 packed).
    pub v0: u32,
    /// Scaled eigenvector 1 (2 × f16 packed).
    pub v1: u32,
    /// Reverse-Z NDC depth at the splat centre.
    pub depth: f32,
    /// RGBA colour channels 0–1 (2 × f16 packed).
    pub color_rg: u32,
    /// RGBA colour channels 2–3 (2 × f16 packed).
    pub color_ba: u32,

    /// Padding to match the 32-byte GPU storage layout.
    pub padding: u32,
}

// ─── High-Level Asset ──────────────────────────────────────────────────────

/// Maximum supported spherical-harmonic degree.
pub const MAX_SH_DEGREE: u32 = 3;

/// Legacy fully-expanded CPU representation of a Gaussian asset.
///
/// New loaders and the renderer use [`GaussianAsset`] pages directly. This
/// structure remains available for programmatic compatibility, reference
/// expansion and CPU-side tooling.
#[derive(Clone, Debug)]
pub struct GaussianCloud {
    /// Raw Gaussian primitive data.
    pub gaussians: Vec<GaussianSplat>,
    /// SH coefficient table referenced by [`GaussianSplat::sh_idx`].
    pub sh_coefficients: Vec<GaussianSHCoefficients>,
    /// Spherical-harmonic degree (0–3).
    pub sh_degree: u32,
    /// Number of Gaussian primitives.
    pub num_points: usize,
    /// Source-space axis-aligned bounding box minimum.
    pub aabb_min: Vec3,
    /// Source-space axis-aligned bounding box maximum.
    pub aabb_max: Vec3,
    /// Center of the axis-aligned bounds.
    pub center: Vec3,
    /// Exact mapping from decoded source coordinates to render-local space.
    pub source_basis: GaussianSourceBasis,
    /// Whether mip-splatting filtering is enabled.
    pub mip_splatting: bool,
    /// Reference screen-space low-pass variance. The footprint always applies
    /// it; [`Self::mip_splatting`] additionally enables opacity compensation.
    pub kernel_size: f32,
    /// Numeric encoding of the fitted Gaussian appearance values.
    pub appearance_encoding: GaussianAppearanceEncoding,
}

impl GaussianCloud {
    /// Scene extent (max half-diagonal of the bounding box).
    #[inline]
    #[must_use]
    pub fn scene_extent(&self) -> f32 {
        (self.aabb_max - self.aabb_min).length() * 0.5
    }
}

// ─── Runtime Asset Model ──────────────────────────────────────────────────

/// Default maximum number of source splats stored in one static page.
///
/// A page is an upload/residency unit, not an independent transparency domain:
/// all selected pages of one instance append into the same render workset.
pub const DEFAULT_GAUSSIAN_PAGE_SPLATS: usize = 65_536;

/// Stable identifier of a page inside one [`GaussianAsset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GaussianPageId(u32);

impl GaussianPageId {
    /// Creates an asset-local page identifier.
    #[inline]
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the asset-local numeric identifier.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Stable identity of one physical source page inside a Gaussian source.
///
/// Static assets use their existing [`GaussianPageId`] without ambiguity.
/// Streamed assets reserve the high bit and use the remaining 63 bits for a
/// manifest-stable page key, so CPU cache eviction and re-decoding do not
/// change GPU residency identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GaussianSourcePageKey(u64);

impl GaussianSourcePageKey {
    const STREAMED_BIT: u64 = 1 << 63;

    /// Constructs a stable streamed-page key.
    pub fn streamed(stable_key: u64) -> Result<Self, GaussianDataError> {
        if stable_key & Self::STREAMED_BIT != 0 {
            return Err(GaussianDataError::new(
                "Gaussian streamed page key exceeds the 63-bit source-page namespace",
            ));
        }
        Ok(Self(Self::STREAMED_BIT | stable_key))
    }

    /// Returns the packed key used by renderer caches and deterministic order.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns the static asset-local page id, if this is a static page key.
    #[inline]
    #[must_use]
    pub const fn static_page_id(self) -> Option<GaussianPageId> {
        if self.0 & Self::STREAMED_BIT == 0 {
            Some(GaussianPageId::new(self.0 as u32))
        } else {
            None
        }
    }

    /// Returns the manifest-stable streamed key, if this is a streamed page.
    #[inline]
    #[must_use]
    pub const fn streamed_key(self) -> Option<u64> {
        if self.0 & Self::STREAMED_BIT != 0 {
            Some(self.0 & !Self::STREAMED_BIT)
        } else {
            None
        }
    }
}

impl From<GaussianPageId> for GaussianSourcePageKey {
    #[inline]
    fn from(page: GaussianPageId) -> Self {
        Self(u64::from(page.index()))
    }
}

/// Validation error raised while constructing a Gaussian runtime asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianDataError {
    message: String,
}

impl GaussianDataError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GaussianDataError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for GaussianDataError {}

/// Numeric encoding of fitted Gaussian appearance values.
///
/// This describes asset data, not the domain in which a render pass blends
/// Gaussian fragments. The compositing domain is a view-level render policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GaussianAppearanceEncoding {
    /// The fitted RGB values use the gamma-2.2 convention common to classic
    /// 3DGS training pipelines and interchange formats.
    #[default]
    Gamma22,
    /// The fitted RGB values are already scene-linear HDR values.
    Linear,
}

/// Per-asset appearance metadata and rendering settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAssetSettings {
    /// Whether mip-splatting filtering is enabled.
    pub mip_splatting: bool,
    /// Reference screen-space low-pass variance. The footprint always applies
    /// it; [`Self::mip_splatting`] additionally enables opacity compensation.
    pub kernel_size: f32,
    /// Numeric encoding of the fitted Gaussian appearance values.
    pub appearance_encoding: GaussianAppearanceEncoding,
}

impl Default for GaussianAssetSettings {
    fn default() -> Self {
        Self {
            mip_splatting: false,
            kernel_size: 0.3,
            appearance_encoding: GaussianAppearanceEncoding::Gamma22,
        }
    }
}

/// Compact Myth-owned geometry layout used by decoded dense formats.
///
/// The six words contain position as three `f32` bit patterns, a normalized
/// smallest-three quaternion, and four `f16` values for scale XYZ + opacity.
/// Appearance is stored independently so degree-0 assets do not pay for a
/// fixed degree-3 record.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GaussianPackedV1Splat {
    /// Encoding words described in the type documentation.
    pub words: [u32; 6],
}

impl GaussianPackedV1Splat {
    /// Encodes one semantic Gaussian into the compact geometry ABI.
    ///
    /// Quaternion component order is `(w, x, y, z)`. Scale must be non-negative,
    /// and opacity is already activated in the inclusive range `0..=1`.
    pub fn try_from_components(
        position: [f32; 3],
        quaternion: [f32; 4],
        scale: [f32; 3],
        opacity: f32,
    ) -> Result<Self, GaussianDataError> {
        if !position.iter().all(|value| value.is_finite()) {
            return Err(GaussianDataError::new(
                "Gaussian position contains a non-finite value",
            ));
        }
        if !scale
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0 && *value <= f16::MAX.to_f32())
        {
            return Err(GaussianDataError::new(
                "Gaussian scale must be non-negative, finite, and representable as f16",
            ));
        }
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(GaussianDataError::new(
                "Gaussian opacity must be finite and in 0..=1",
            ));
        }

        let packed_quaternion = pack_smallest_three_quaternion(quaternion)?;
        Ok(Self {
            words: [
                position[0].to_bits(),
                position[1].to_bits(),
                position[2].to_bits(),
                packed_quaternion,
                pack_f16_pair(scale[0], scale[1]),
                pack_f16_pair(scale[2], opacity),
            ],
        })
    }

    /// Returns the stored position without changing precision.
    #[must_use]
    pub fn position(self) -> [f32; 3] {
        [
            f32::from_bits(self.words[0]),
            f32::from_bits(self.words[1]),
            f32::from_bits(self.words[2]),
        ]
    }
}

/// Degree-aware packed f16 spherical-harmonic record table.
#[derive(Debug)]
pub struct GaussianShTable {
    identity: u64,
    degree: u32,
    words_per_record: u32,
    record_count: u32,
    words: Box<[u32]>,
}

impl GaussianShTable {
    /// Constructs a validated table from tightly packed records.
    pub fn new(degree: u32, words: Vec<u32>) -> Result<Self, GaussianDataError> {
        let words_per_record = sh_words_per_record(degree)?;
        if !words.len().is_multiple_of(words_per_record) {
            return Err(GaussianDataError::new(format!(
                "Gaussian SH word count {} is not divisible by the degree-{degree} stride {words_per_record}",
                words.len()
            )));
        }
        if !words
            .iter()
            .copied()
            .flat_map(unpack_f16_pair)
            .all(f32::is_finite)
        {
            return Err(GaussianDataError::new(
                "Gaussian SH table contains a non-finite packed coefficient",
            ));
        }
        let record_count = u32::try_from(words.len() / words_per_record).map_err(|_| {
            GaussianDataError::new("Gaussian SH record count exceeds the u32 runtime ABI")
        })?;
        Ok(Self {
            identity: allocate_gaussian_table_identity(),
            degree,
            words_per_record: words_per_record as u32,
            record_count,
            words: words.into_boxed_slice(),
        })
    }

    /// Process-unique immutable table identity used by renderer caches.
    #[inline]
    #[must_use]
    pub const fn identity(&self) -> u64 {
        self.identity
    }

    /// Spherical-harmonic degree represented by every record.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> u32 {
        self.degree
    }

    /// Number of packed u32 words in one record.
    #[inline]
    #[must_use]
    pub const fn words_per_record(&self) -> u32 {
        self.words_per_record
    }

    /// Number of addressable appearance records.
    #[inline]
    #[must_use]
    pub const fn record_count(&self) -> u32 {
        self.record_count
    }

    /// Tightly packed f16 coefficient words.
    #[inline]
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Resident payload bytes, excluding allocator metadata.
    #[inline]
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }
}

/// A page using Myth's compact geometry plus a degree-aware appearance table.
#[derive(Debug)]
pub struct GaussianPackedV1Page {
    splats: Box<[GaussianPackedV1Splat]>,
    sh_table: Arc<GaussianShTable>,
    sh_indices: Option<Box<[u32]>>,
}

impl GaussianPackedV1Page {
    /// Constructs a page and validates direct or indexed appearance addressing.
    pub fn new(
        splats: Vec<GaussianPackedV1Splat>,
        sh_table: Arc<GaussianShTable>,
        sh_indices: Option<Vec<u32>>,
    ) -> Result<Self, GaussianDataError> {
        for (index, splat) in splats.iter().copied().enumerate() {
            if !splat.position().iter().all(|value| value.is_finite()) {
                return Err(GaussianDataError::new(format!(
                    "Packed Gaussian {index} has a non-finite position"
                )));
            }
            let scale_xy = unpack_f16_pair(splat.words[4]);
            let scale_z_opacity = unpack_f16_pair(splat.words[5]);
            if !scale_xy
                .into_iter()
                .chain(std::iter::once(scale_z_opacity[0]))
                .all(|value| value.is_finite() && value >= 0.0)
            {
                return Err(GaussianDataError::new(format!(
                    "Packed Gaussian {index} has an invalid scale"
                )));
            }
            let opacity = scale_z_opacity[1];
            if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
                return Err(GaussianDataError::new(format!(
                    "Packed Gaussian {index} has invalid activated opacity {opacity}"
                )));
            }
        }
        if let Some(indices) = &sh_indices {
            if indices.len() != splats.len() {
                return Err(GaussianDataError::new(format!(
                    "Gaussian SH index count {} does not match splat count {}",
                    indices.len(),
                    splats.len()
                )));
            }
            if let Some(index) = indices
                .iter()
                .copied()
                .find(|index| *index >= sh_table.record_count())
            {
                return Err(GaussianDataError::new(format!(
                    "Gaussian SH index {index} exceeds table record count {}",
                    sh_table.record_count()
                )));
            }
        } else if sh_table.record_count() as usize != splats.len() {
            return Err(GaussianDataError::new(format!(
                "Direct Gaussian SH table has {} records for {} splats",
                sh_table.record_count(),
                splats.len()
            )));
        }

        Ok(Self {
            splats: splats.into_boxed_slice(),
            sh_table,
            sh_indices: sh_indices.map(Vec::into_boxed_slice),
        })
    }

    /// Page-local compact geometry.
    #[inline]
    #[must_use]
    pub fn splats(&self) -> &[GaussianPackedV1Splat] {
        &self.splats
    }

    /// Shared or page-local appearance table.
    #[inline]
    #[must_use]
    pub fn sh_table(&self) -> &Arc<GaussianShTable> {
        &self.sh_table
    }

    /// Optional per-splat lookup into the appearance table.
    #[inline]
    #[must_use]
    pub fn sh_indices(&self) -> Option<&[u32]> {
        self.sh_indices.as_deref()
    }

    fn resident_unique_bytes(&self) -> usize {
        self.splats.len() * std::mem::size_of::<GaussianPackedV1Splat>()
            + self
                .sh_indices
                .as_ref()
                .map_or(0, |indices| indices.len() * std::mem::size_of::<u32>())
    }
}

/// Shared SOG v2 codebooks and higher-order SH palette.
#[derive(Debug)]
pub struct GaussianSogV2Tables {
    identity: u64,
    scale_codebook: Box<[f32]>,
    sh0_codebook: Box<[f32]>,
    sh_n_codebook: Box<[f32]>,
    sh_centroids: Box<[u32]>,
    sh_degree: u32,
    palette_count: u32,
}

impl GaussianSogV2Tables {
    /// Constructs validated SOG tables. Centroids are label-major and contain
    /// one packed RGBA8 word per AC coefficient.
    pub fn new(
        scale_codebook: Vec<f32>,
        sh0_codebook: Vec<f32>,
        sh_n_codebook: Vec<f32>,
        sh_centroids: Vec<u32>,
        sh_degree: u32,
        palette_count: u32,
    ) -> Result<Self, GaussianDataError> {
        if scale_codebook.len() != 256 || sh0_codebook.len() != 256 {
            return Err(GaussianDataError::new(
                "SOG scale and SH0 codebooks must each contain 256 entries",
            ));
        }
        if !scale_codebook
            .iter()
            .chain(sh0_codebook.iter())
            .chain(sh_n_codebook.iter())
            .all(|value| value.is_finite())
        {
            return Err(GaussianDataError::new(
                "SOG codebook contains a non-finite value",
            ));
        }
        if !scale_codebook.iter().all(|value| {
            let scale = value.exp();
            scale.is_finite() && scale > 0.0 && (scale * scale).is_finite()
        }) {
            return Err(GaussianDataError::new(
                "SOG scale codebook does not expand to finite positive values with finite squares",
            ));
        }

        let ac_count = sh_ac_coefficient_count(sh_degree)?;
        if sh_degree == 0 {
            if palette_count != 0 || !sh_n_codebook.is_empty() || !sh_centroids.is_empty() {
                return Err(GaussianDataError::new(
                    "Degree-0 SOG tables must not contain an AC palette",
                ));
            }
        } else {
            if sh_n_codebook.len() != 256 {
                return Err(GaussianDataError::new(
                    "SOG SHN codebook must contain 256 entries",
                ));
            }
            if palette_count > 65_536 {
                return Err(GaussianDataError::new(
                    "SOG palette count exceeds the 16-bit label representation",
                ));
            }
            let expected = (palette_count as usize)
                .checked_mul(ac_count)
                .ok_or_else(|| GaussianDataError::new("SOG centroid count overflowed usize"))?;
            if palette_count == 0 || sh_centroids.len() != expected {
                return Err(GaussianDataError::new(format!(
                    "SOG centroid word count {} does not match palette {palette_count} × {ac_count}",
                    sh_centroids.len()
                )));
            }
        }

        Ok(Self {
            identity: allocate_gaussian_table_identity(),
            scale_codebook: scale_codebook.into_boxed_slice(),
            sh0_codebook: sh0_codebook.into_boxed_slice(),
            sh_n_codebook: sh_n_codebook.into_boxed_slice(),
            sh_centroids: sh_centroids.into_boxed_slice(),
            sh_degree,
            palette_count,
        })
    }

    /// Process-unique immutable table identity used by renderer caches.
    #[inline]
    #[must_use]
    pub const fn identity(&self) -> u64 {
        self.identity
    }

    /// Log-scale lookup table.
    #[inline]
    #[must_use]
    pub fn scale_codebook(&self) -> &[f32] {
        &self.scale_codebook
    }

    /// Degree-0 SH lookup table.
    #[inline]
    #[must_use]
    pub fn sh0_codebook(&self) -> &[f32] {
        &self.sh0_codebook
    }

    /// Optional higher-order SH lookup table.
    #[inline]
    #[must_use]
    pub fn sh_n_codebook(&self) -> &[f32] {
        &self.sh_n_codebook
    }

    /// Label-major packed centroid texels.
    #[inline]
    #[must_use]
    pub fn sh_centroids(&self) -> &[u32] {
        &self.sh_centroids
    }

    /// Maximum SH degree represented by the palette.
    #[inline]
    #[must_use]
    pub const fn sh_degree(&self) -> u32 {
        self.sh_degree
    }

    /// Number of AC palette records.
    #[inline]
    #[must_use]
    pub const fn palette_count(&self) -> u32 {
        self.palette_count
    }

    /// Resident payload bytes, excluding allocator metadata.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        (self.scale_codebook.len() + self.sh0_codebook.len() + self.sh_n_codebook.len())
            * std::mem::size_of::<f32>()
            + self.sh_centroids.len() * std::mem::size_of::<u32>()
    }
}

/// A SOG v2 page which only expands positions to f32.
///
/// Each point stores three packed RGBA8 words for scale, quaternion and SH0;
/// degree 1–3 pages add a fourth word containing the 16-bit palette label.
#[derive(Debug)]
pub struct GaussianSogV2Page {
    positions: Box<[[f32; 3]]>,
    point_stream: Box<[u32]>,
    tables: Arc<GaussianSogV2Tables>,
}

impl GaussianSogV2Page {
    /// Constructs a validated compact SOG page.
    pub fn new(
        positions: Vec<[f32; 3]>,
        point_stream: Vec<u32>,
        tables: Arc<GaussianSogV2Tables>,
    ) -> Result<Self, GaussianDataError> {
        if !positions.iter().flatten().all(|value| value.is_finite()) {
            return Err(GaussianDataError::new(
                "SOG position page contains a non-finite value",
            ));
        }
        let stride = if tables.sh_degree() == 0 { 3 } else { 4 };
        let expected_words = positions
            .len()
            .checked_mul(stride)
            .ok_or_else(|| GaussianDataError::new("SOG page point stream size overflowed"))?;
        if point_stream.len() != expected_words {
            return Err(GaussianDataError::new(format!(
                "SOG point stream has {} words for {} positions with stride {stride}",
                point_stream.len(),
                positions.len()
            )));
        }
        for words in point_stream.chunks_exact(stride) {
            if !(252..=255).contains(&rgba8_byte(words[1], 3)) {
                return Err(GaussianDataError::new(
                    "SOG quaternion selector is outside 252..=255",
                ));
            }
            if stride == 4 {
                let label = words[3] & 0xffff;
                if label >= tables.palette_count() {
                    return Err(GaussianDataError::new(format!(
                        "SOG palette label {label} exceeds palette count {}",
                        tables.palette_count()
                    )));
                }
            }
        }
        Ok(Self {
            positions: positions.into_boxed_slice(),
            point_stream: point_stream.into_boxed_slice(),
            tables,
        })
    }

    /// CPU-decoded positions. Other source properties remain quantized.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Interleaved packed SOG scale/quaternion/SH0/(optional label) words.
    #[inline]
    #[must_use]
    pub fn point_stream(&self) -> &[u32] {
        &self.point_stream
    }

    /// Shared codebooks and appearance palette.
    #[inline]
    #[must_use]
    pub fn tables(&self) -> &Arc<GaussianSogV2Tables> {
        &self.tables
    }

    /// Words stored for every point in [`Self::point_stream`].
    #[inline]
    #[must_use]
    pub fn point_stride_words(&self) -> u32 {
        if self.tables.sh_degree() == 0 { 3 } else { 4 }
    }

    fn resident_unique_bytes(&self) -> usize {
        self.positions.len() * std::mem::size_of::<[f32; 3]>()
            + self.point_stream.len() * std::mem::size_of::<u32>()
    }
}

/// A bounded page view into the legacy expanded representation.
///
/// Multiple pages can share one [`GaussianCloud`] allocation while exposing
/// device-safe geometry ranges. The renderer may additionally remap the
/// shared SH table per page when it exceeds a device binding limit.
#[derive(Debug)]
pub struct GaussianLegacyPage {
    cloud: Arc<GaussianCloud>,
    range: Range<usize>,
    table_identity: u64,
}

impl GaussianLegacyPage {
    /// Constructs and validates a page-sized range of a legacy cloud.
    pub fn new(cloud: Arc<GaussianCloud>, range: Range<usize>) -> Result<Self, GaussianDataError> {
        Self::new_with_table_identity(cloud, range, allocate_gaussian_table_identity())
    }

    fn new_with_table_identity(
        cloud: Arc<GaussianCloud>,
        range: Range<usize>,
        table_identity: u64,
    ) -> Result<Self, GaussianDataError> {
        if cloud.num_points != cloud.gaussians.len() {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian count {} does not match geometry length {}",
                cloud.num_points,
                cloud.gaussians.len()
            )));
        }
        if cloud.sh_degree > MAX_SH_DEGREE {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian SH degree {} exceeds maximum {MAX_SH_DEGREE}",
                cloud.sh_degree
            )));
        }
        if range.start > range.end || range.end > cloud.gaussians.len() {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian page range {:?} exceeds geometry length {}",
                range,
                cloud.gaussians.len()
            )));
        }
        if range.len() > DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian page has {} splats, exceeding the {DEFAULT_GAUSSIAN_PAGE_SPLATS} page limit",
                range.len()
            )));
        }
        let sh_words = sh_words_per_record(cloud.sh_degree)?;
        for (page_index, splat) in cloud.gaussians[range.clone()].iter().enumerate() {
            let source_index = range.start + page_index;
            if !Vec3::new(splat.x, splat.y, splat.z).is_finite() {
                return Err(GaussianDataError::new(format!(
                    "Legacy Gaussian {source_index} has a non-finite position"
                )));
            }
            let opacity = unpack_f16_pair(splat.opacity)[0];
            if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
                return Err(GaussianDataError::new(format!(
                    "Legacy Gaussian {source_index} has invalid activated opacity {opacity}"
                )));
            }
            if !splat
                .cov
                .iter()
                .flat_map(|word| unpack_f16_pair(*word))
                .all(f32::is_finite)
            {
                return Err(GaussianDataError::new(format!(
                    "Legacy Gaussian {source_index} has non-finite covariance"
                )));
            }
            let sh_index = splat.sh_idx as usize;
            let Some(sh) = cloud.sh_coefficients.get(sh_index) else {
                return Err(GaussianDataError::new(format!(
                    "Legacy Gaussian SH index {} exceeds table length {}",
                    splat.sh_idx,
                    cloud.sh_coefficients.len()
                )));
            };
            if !sh.data[..sh_words]
                .iter()
                .flat_map(|word| unpack_f16_pair(*word))
                .all(f32::is_finite)
            {
                return Err(GaussianDataError::new(format!(
                    "Legacy Gaussian SH record {sh_index} contains non-finite coefficients"
                )));
            }
        }
        Ok(Self {
            cloud,
            range,
            table_identity,
        })
    }

    /// Shared legacy allocation retained by this page.
    #[inline]
    #[must_use]
    pub const fn cloud(&self) -> &Arc<GaussianCloud> {
        &self.cloud
    }

    /// Page-local legacy splats.
    #[inline]
    #[must_use]
    pub fn splats(&self) -> &[GaussianSplat] {
        &self.cloud.gaussians[self.range.clone()]
    }

    /// Shared expanded SH table.
    #[inline]
    #[must_use]
    pub fn sh_table(&self) -> &[GaussianSHCoefficients] {
        &self.cloud.sh_coefficients
    }

    /// Stable identity shared by pages which reference the same legacy table.
    #[inline]
    #[must_use]
    pub const fn table_identity(&self) -> u64 {
        self.table_identity
    }
}

/// Physical source representation of one Gaussian page.
#[derive(Debug)]
pub enum GaussianPageEncoding {
    /// Temporary compatibility path for programmatic and unmigrated assets.
    LegacyExpanded(GaussianLegacyPage),
    /// Myth-owned compact decoded representation.
    MythPackedV1(GaussianPackedV1Page),
    /// PlayCanvas SOG v2 streams with only position expanded to f32.
    SogV2Native(GaussianSogV2Page),
}

impl GaussianPageEncoding {
    /// Number of splats addressable by this page.
    #[must_use]
    pub fn point_count(&self) -> usize {
        match self {
            Self::LegacyExpanded(page) => page.splats().len(),
            Self::MythPackedV1(page) => page.splats().len(),
            Self::SogV2Native(page) => page.positions().len(),
        }
    }

    /// Maximum SH degree required by this page.
    #[must_use]
    pub fn sh_degree(&self) -> u32 {
        match self {
            Self::LegacyExpanded(page) => page.cloud().sh_degree,
            Self::MythPackedV1(page) => page.sh_table().degree(),
            Self::SogV2Native(page) => page.tables().sh_degree(),
        }
    }

    fn positions_are_within(&self, aabb_min: Vec3, aabb_max: Vec3) -> bool {
        let contains =
            |position: Vec3| position.cmpge(aabb_min).all() && position.cmple(aabb_max).all();
        match self {
            Self::LegacyExpanded(page) => page
                .splats()
                .iter()
                .all(|splat| contains(Vec3::new(splat.x, splat.y, splat.z))),
            Self::MythPackedV1(page) => page
                .splats()
                .iter()
                .copied()
                .all(|splat| contains(Vec3::from_array(splat.position()))),
            Self::SogV2Native(page) => page
                .positions()
                .iter()
                .copied()
                .all(|position| contains(Vec3::from_array(position))),
        }
    }
}

/// One validated upload and residency unit inside a [`GaussianAsset`].
#[derive(Debug)]
pub struct GaussianPage {
    id: GaussianPageId,
    point_offset: u64,
    aabb_min: Vec3,
    aabb_max: Vec3,
    lod: u16,
    encoding: GaussianPageEncoding,
}

impl GaussianPage {
    /// Constructs a page with bounds and source encoding invariants checked.
    pub fn new(
        id: GaussianPageId,
        point_offset: u64,
        aabb_min: Vec3,
        aabb_max: Vec3,
        lod: u16,
        encoding: GaussianPageEncoding,
    ) -> Result<Self, GaussianDataError> {
        let count = encoding.point_count();
        if count == 0 {
            return Err(GaussianDataError::new(
                "Gaussian assets must omit empty pages",
            ));
        }
        if count > DEFAULT_GAUSSIAN_PAGE_SPLATS {
            return Err(GaussianDataError::new(format!(
                "Gaussian page has {count} splats, exceeding the {DEFAULT_GAUSSIAN_PAGE_SPLATS} page limit"
            )));
        }
        if encoding.sh_degree() > MAX_SH_DEGREE {
            return Err(GaussianDataError::new(format!(
                "Gaussian page SH degree {} exceeds maximum {MAX_SH_DEGREE}",
                encoding.sh_degree()
            )));
        }
        if !aabb_min.is_finite() || !aabb_max.is_finite() || !aabb_min.cmple(aabb_max).all() {
            return Err(GaussianDataError::new(
                "Gaussian page has invalid axis-aligned bounds",
            ));
        }
        if !encoding.positions_are_within(aabb_min, aabb_max) {
            return Err(GaussianDataError::new(
                "Gaussian page axis-aligned bounds do not enclose every source position",
            ));
        }
        u32::try_from(count).map_err(|_| {
            GaussianDataError::new("Gaussian page point count exceeds the u32 runtime ABI")
        })?;
        Ok(Self {
            id,
            point_offset,
            aabb_min,
            aabb_max,
            lod,
            encoding,
        })
    }

    /// Asset-local page identifier.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> GaussianPageId {
        self.id
    }

    /// First asset-local point represented by this page.
    #[inline]
    #[must_use]
    pub const fn point_offset(&self) -> u64 {
        self.point_offset
    }

    /// Number of points represented by this page.
    #[inline]
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.encoding.point_count()
    }

    /// Page-local minimum bounds.
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> Vec3 {
        self.aabb_min
    }

    /// Page-local maximum bounds.
    #[inline]
    #[must_use]
    pub const fn aabb_max(&self) -> Vec3 {
        self.aabb_max
    }

    /// Level of detail, where zero is the original/full-resolution level.
    #[inline]
    #[must_use]
    pub const fn lod(&self) -> u16 {
        self.lod
    }

    /// Physical source representation.
    #[inline]
    #[must_use]
    pub const fn encoding(&self) -> &GaussianPageEncoding {
        &self.encoding
    }
}

/// Myth-owned runtime asset containing validated, encoding-aware pages.
#[derive(Clone, Debug)]
pub struct GaussianAsset {
    pages: Arc<[GaussianPage]>,
    source_identity: u64,
    streaming_metadata: bool,
    num_points: usize,
    sh_degree: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
    center: Vec3,
    source_basis: GaussianSourceBasis,
    settings: GaussianAssetSettings,
}

impl GaussianAsset {
    /// Constructs an asset and validates page ordering and addressing.
    pub fn new(
        pages: Vec<GaussianPage>,
        source_basis: GaussianSourceBasis,
        settings: GaussianAssetSettings,
    ) -> Result<Self, GaussianDataError> {
        validate_asset_settings(settings)?;

        let mut expected_offset = 0u64;
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut page_sh_degree = None;
        for (index, page) in pages.iter().enumerate() {
            if page.id().index() as usize != index {
                return Err(GaussianDataError::new(format!(
                    "Gaussian page id {} is not contiguous at index {index}",
                    page.id().index()
                )));
            }
            if page.point_offset() != expected_offset {
                return Err(GaussianDataError::new(format!(
                    "Gaussian page {} begins at {}, expected {expected_offset}",
                    page.id().index(),
                    page.point_offset()
                )));
            }
            expected_offset = expected_offset
                .checked_add(page.point_count() as u64)
                .ok_or_else(|| GaussianDataError::new("Gaussian point count overflowed u64"))?;
            if page.point_count() > 0 {
                aabb_min = aabb_min.min(page.aabb_min());
                aabb_max = aabb_max.max(page.aabb_max());
                let degree = page.encoding().sh_degree();
                if let Some(expected) = page_sh_degree
                    && degree != expected
                {
                    return Err(GaussianDataError::new(format!(
                        "Gaussian page {} uses SH degree {degree}, expected {expected}",
                        page.id().index()
                    )));
                }
                page_sh_degree = Some(degree);
            }
        }
        u32::try_from(expected_offset).map_err(|_| {
            GaussianDataError::new("Gaussian point count exceeds the u32 runtime ABI")
        })?;
        let num_points = usize::try_from(expected_offset).map_err(|_| {
            GaussianDataError::new("Gaussian point count exceeds the host usize capacity")
        })?;
        let sh_degree = page_sh_degree.unwrap_or(0);
        let (aabb_min, aabb_max, center) = if num_points == 0 {
            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
        } else {
            (aabb_min, aabb_max, aabb_min * 0.5 + aabb_max * 0.5)
        };

        Ok(Self {
            pages: pages.into(),
            source_identity: allocate_gaussian_source_identity(),
            streaming_metadata: false,
            num_points,
            sh_degree,
            aabb_min,
            aabb_max,
            center,
            source_basis,
            settings,
        })
    }

    /// Constructs the immutable metadata authority for an out-of-core source.
    ///
    /// Physical pages are supplied later by the streaming runtime and therefore
    /// deliberately remain absent here. Static construction invariants in
    /// [`Self::new`] are unchanged.
    pub fn new_streaming_metadata(
        logical_full_detail_points: usize,
        sh_degree: u32,
        aabb_min: Vec3,
        aabb_max: Vec3,
        source_basis: GaussianSourceBasis,
        settings: GaussianAssetSettings,
    ) -> Result<Self, GaussianDataError> {
        validate_asset_settings(settings)?;
        if logical_full_detail_points == 0 {
            return Err(GaussianDataError::new(
                "Gaussian streaming metadata must describe at least one logical splat",
            ));
        }
        u32::try_from(logical_full_detail_points).map_err(|_| {
            GaussianDataError::new(
                "Gaussian streaming logical point count exceeds the u32 runtime ABI",
            )
        })?;
        if sh_degree > MAX_SH_DEGREE {
            return Err(GaussianDataError::new(format!(
                "Gaussian streaming SH degree {sh_degree} exceeds maximum {MAX_SH_DEGREE}"
            )));
        }
        if !aabb_min.is_finite() || !aabb_max.is_finite() || !aabb_min.cmple(aabb_max).all() {
            return Err(GaussianDataError::new(
                "Gaussian streaming metadata has invalid axis-aligned bounds",
            ));
        }
        Ok(Self {
            pages: Arc::from([]),
            source_identity: allocate_gaussian_source_identity(),
            streaming_metadata: true,
            num_points: logical_full_detail_points,
            sh_degree,
            aabb_min,
            aabb_max,
            center: aabb_min * 0.5 + aabb_max * 0.5,
            source_basis,
            settings,
        })
    }

    /// Wraps the old expanded structure as bounded compatibility pages.
    pub fn from_legacy(cloud: GaussianCloud) -> Result<Self, GaussianDataError> {
        if cloud.num_points != cloud.gaussians.len() {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian count {} does not match geometry length {}",
                cloud.num_points,
                cloud.gaussians.len()
            )));
        }
        if let Some(index) = cloud
            .gaussians
            .iter()
            .map(|splat| splat.sh_idx)
            .find(|index| *index as usize >= cloud.sh_coefficients.len())
        {
            return Err(GaussianDataError::new(format!(
                "Legacy Gaussian SH index {index} exceeds table length {}",
                cloud.sh_coefficients.len()
            )));
        }
        let settings = GaussianAssetSettings {
            mip_splatting: cloud.mip_splatting,
            kernel_size: cloud.kernel_size,
            appearance_encoding: cloud.appearance_encoding,
        };
        let source_basis = cloud.source_basis;
        let cloud = Arc::new(cloud);
        let table_identity = allocate_gaussian_table_identity();
        let mut pages =
            Vec::with_capacity(cloud.gaussians.len().div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS));
        for page_start in (0..cloud.gaussians.len()).step_by(DEFAULT_GAUSSIAN_PAGE_SPLATS) {
            let page_end = (page_start + DEFAULT_GAUSSIAN_PAGE_SPLATS).min(cloud.gaussians.len());
            let mut aabb_min = Vec3::splat(f32::INFINITY);
            let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
            for splat in &cloud.gaussians[page_start..page_end] {
                let position = Vec3::new(splat.x, splat.y, splat.z);
                aabb_min = aabb_min.min(position);
                aabb_max = aabb_max.max(position);
            }
            let page_id = u32::try_from(pages.len())
                .map_err(|_| GaussianDataError::new("Legacy Gaussian page count exceeds u32"))?;
            let encoding =
                GaussianPageEncoding::LegacyExpanded(GaussianLegacyPage::new_with_table_identity(
                    Arc::clone(&cloud),
                    page_start..page_end,
                    table_identity,
                )?);
            pages.push(GaussianPage::new(
                GaussianPageId::new(page_id),
                page_start as u64,
                aabb_min,
                aabb_max,
                0,
                encoding,
            )?);
        }
        Self::new(pages, source_basis, settings)
    }

    /// Validated source pages.
    #[inline]
    #[must_use]
    pub fn pages(&self) -> &[GaussianPage] {
        &self.pages
    }

    /// Returns the process-wide identity of the immutable encoded source.
    ///
    /// Clones and metadata-only replacements preserve this value. Constructing
    /// an asset from a different page payload allocates a new value, allowing
    /// renderer caches to distinguish source replacement without retaining the
    /// CPU pages or depending on their concrete container type.
    #[inline]
    #[must_use]
    pub const fn source_identity(&self) -> u64 {
        self.source_identity
    }

    /// Whether this value is metadata for a separately managed streamed source.
    #[inline]
    #[must_use]
    pub const fn is_streaming_metadata(&self) -> bool {
        self.streaming_metadata
    }

    /// Total number of source splats across all pages.
    #[inline]
    #[must_use]
    pub const fn num_points(&self) -> usize {
        self.num_points
    }

    /// Maximum spherical-harmonic degree across all pages.
    #[inline]
    #[must_use]
    pub const fn sh_degree(&self) -> u32 {
        self.sh_degree
    }

    /// Source-space asset bounds minimum.
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> Vec3 {
        self.aabb_min
    }

    /// Source-space asset bounds maximum.
    #[inline]
    #[must_use]
    pub const fn aabb_max(&self) -> Vec3 {
        self.aabb_max
    }

    /// Source-space bounds center.
    #[inline]
    #[must_use]
    pub const fn center(&self) -> Vec3 {
        self.center
    }

    /// Exact mapping from this asset's decoded source frame to render-local.
    #[inline]
    #[must_use]
    pub const fn source_basis(&self) -> GaussianSourceBasis {
        self.source_basis
    }

    /// Returns this asset's source-to-render-local affine transform.
    #[inline]
    #[must_use]
    pub fn source_to_render_local_transform(&self) -> Affine3A {
        self.source_basis.to_affine()
    }

    /// Maps one point from this asset's source frame into render-local space.
    #[inline]
    #[must_use]
    pub fn source_to_render_local_point(&self, point: Vec3) -> Vec3 {
        self.source_basis.transform_point3(point)
    }

    /// Per-asset appearance metadata and rendering settings.
    #[inline]
    #[must_use]
    pub const fn settings(&self) -> GaussianAssetSettings {
        self.settings
    }

    /// Returns a metadata-only replacement sharing all immutable page payloads.
    pub fn with_settings(
        &self,
        settings: GaussianAssetSettings,
    ) -> Result<Self, GaussianDataError> {
        validate_asset_settings(settings)?;
        Ok(Self {
            pages: Arc::clone(&self.pages),
            source_identity: self.source_identity,
            streaming_metadata: self.streaming_metadata,
            num_points: self.num_points,
            sh_degree: self.sh_degree,
            aabb_min: self.aabb_min,
            aabb_max: self.aabb_max,
            center: self.center,
            source_basis: self.source_basis,
            settings,
        })
    }

    /// Returns a metadata-only replacement sharing all immutable page payloads.
    ///
    /// This is intentionally cheap: changing appearance interpretation must
    /// not clone or expand a multi-million-splat asset.
    #[must_use]
    pub fn with_appearance_encoding(
        &self,
        appearance_encoding: GaussianAppearanceEncoding,
    ) -> Self {
        let mut settings = self.settings;
        settings.appearance_encoding = appearance_encoding;
        self.with_settings(settings)
            .expect("changing appearance encoding preserves validated Gaussian settings")
    }

    /// Scene extent (half of the bounding-box diagonal).
    #[inline]
    #[must_use]
    pub fn scene_extent(&self) -> f32 {
        (self.aabb_max - self.aabb_min).length() * 0.5
    }

    /// Exact encoded payload bytes retained by this asset.
    ///
    /// Shared SH/SOG tables are counted once even when referenced by many pages.
    #[must_use]
    pub fn resident_source_bytes(&self) -> usize {
        let mut bytes = 0usize;
        let mut legacy_clouds = HashSet::new();
        let mut packed_tables = HashSet::new();
        let mut sog_tables = HashSet::new();
        for page in self.pages.iter() {
            match page.encoding() {
                GaussianPageEncoding::LegacyExpanded(page) => {
                    let cloud = page.cloud();
                    let identity = page.table_identity();
                    if legacy_clouds.insert(identity) {
                        bytes += cloud.gaussians.len() * std::mem::size_of::<GaussianSplat>();
                        bytes += cloud.sh_coefficients.len()
                            * std::mem::size_of::<GaussianSHCoefficients>();
                    }
                }
                GaussianPageEncoding::MythPackedV1(page) => {
                    bytes += page.resident_unique_bytes();
                    let identity = page.sh_table().identity();
                    if packed_tables.insert(identity) {
                        bytes += page.sh_table().resident_bytes();
                    }
                }
                GaussianPageEncoding::SogV2Native(page) => {
                    bytes += page.resident_unique_bytes();
                    let identity = page.tables().identity();
                    if sog_tables.insert(identity) {
                        bytes += page.tables().resident_bytes();
                    }
                }
            }
        }
        bytes
    }

    /// Explicitly expands every page into the legacy CPU representation.
    ///
    /// This is intended for conformance tests, exporters and CPU tooling. It
    /// defeats the runtime memory model and must not be used as a render upload
    /// path for large assets.
    pub fn expand_for_reference(&self) -> Result<GaussianCloud, GaussianDataError> {
        if self.streaming_metadata {
            return Err(GaussianDataError::new(
                "Gaussian streaming metadata has no resident pages to expand",
            ));
        }
        let mut gaussians = Vec::with_capacity(self.num_points);
        let mut sh_coefficients = Vec::new();
        let mut legacy_sh_bases = HashMap::new();
        let mut packed_sh_bases = HashMap::new();

        for page in self.pages.iter() {
            match page.encoding() {
                GaussianPageEncoding::LegacyExpanded(page) => {
                    let cloud = page.cloud();
                    let identity = page.table_identity();
                    let sh_base = if let Some(&base) = legacy_sh_bases.get(&identity) {
                        base
                    } else {
                        let base = u32::try_from(sh_coefficients.len()).map_err(|_| {
                            GaussianDataError::new("Expanded Gaussian SH table exceeds u32")
                        })?;
                        sh_coefficients.extend_from_slice(&cloud.sh_coefficients);
                        legacy_sh_bases.insert(identity, base);
                        base
                    };
                    for splat in page.splats() {
                        let mut adjusted = *splat;
                        adjusted.sh_idx =
                            adjusted.sh_idx.checked_add(sh_base).ok_or_else(|| {
                                GaussianDataError::new("Expanded Gaussian SH index overflowed u32")
                            })?;
                        gaussians.push(adjusted);
                    }
                }
                GaussianPageEncoding::MythPackedV1(packed) => {
                    let table = packed.sh_table();
                    let stride = table.words_per_record() as usize;
                    let identity = table.identity();
                    let sh_base = if let Some(&base) = packed_sh_bases.get(&identity) {
                        base
                    } else {
                        let base = u32::try_from(sh_coefficients.len()).map_err(|_| {
                            GaussianDataError::new("Expanded Gaussian SH table exceeds u32")
                        })?;
                        for record in table.words().chunks_exact(stride) {
                            let mut data = [0u32; 24];
                            data[..stride].copy_from_slice(record);
                            sh_coefficients.push(GaussianSHCoefficients { data });
                        }
                        packed_sh_bases.insert(identity, base);
                        base
                    };

                    for (index, splat) in packed.splats().iter().copied().enumerate() {
                        let (quaternion, scale, opacity) = decode_packed_v1_components(splat);
                        let covariance = covariance_from_quaternion_scale(quaternion, scale);
                        let local_sh_index = packed
                            .sh_indices()
                            .map_or(index as u32, |indices| indices[index]);
                        let packed_covariance = pack_legacy_covariance(covariance)?;
                        gaussians.push(GaussianSplat {
                            x: f32::from_bits(splat.words[0]),
                            y: f32::from_bits(splat.words[1]),
                            z: f32::from_bits(splat.words[2]),
                            opacity: pack_f16_pair(opacity, 0.0),
                            sh_idx: sh_base.checked_add(local_sh_index).ok_or_else(|| {
                                GaussianDataError::new("Expanded Gaussian SH index overflowed u32")
                            })?,
                            cov: packed_covariance,
                        });
                    }
                }
                GaussianPageEncoding::SogV2Native(sog) => {
                    let stride = sog.point_stride_words() as usize;
                    for (index, position) in sog.positions().iter().copied().enumerate() {
                        let words = &sog.point_stream()[index * stride..(index + 1) * stride];
                        let scale_word = words[0];
                        let quaternion = decode_sog_quaternion(words[1])?;
                        let sh0_word = words[2];
                        let tables = sog.tables();
                        let scale = [
                            tables.scale_codebook()[rgba8_byte(scale_word, 0) as usize].exp(),
                            tables.scale_codebook()[rgba8_byte(scale_word, 1) as usize].exp(),
                            tables.scale_codebook()[rgba8_byte(scale_word, 2) as usize].exp(),
                        ];
                        if !scale.iter().all(|value| value.is_finite()) {
                            return Err(GaussianDataError::new(
                                "SOG scale codebook expands to a non-finite value",
                            ));
                        }
                        let covariance = covariance_from_quaternion_scale(quaternion, scale);
                        let opacity = f32::from(rgba8_byte(sh0_word, 3)) / 255.0;
                        let sh_idx = u32::try_from(sh_coefficients.len()).map_err(|_| {
                            GaussianDataError::new("Expanded Gaussian SH table exceeds u32")
                        })?;
                        let packed_covariance = pack_legacy_covariance(covariance)?;
                        gaussians.push(GaussianSplat {
                            x: position[0],
                            y: position[1],
                            z: position[2],
                            opacity: pack_f16_pair(opacity, 0.0),
                            sh_idx,
                            cov: packed_covariance,
                        });

                        let mut data = [0u32; 24];
                        write_sh_coefficient(
                            &mut data,
                            0,
                            codebook_rgb(tables.sh0_codebook(), sh0_word),
                        )?;
                        if tables.sh_degree() > 0 {
                            let label_word = words[3];
                            let label = rgba8_byte(label_word, 0) as usize
                                | (rgba8_byte(label_word, 1) as usize) << 8;
                            let ac_count = sh_ac_coefficient_count(tables.sh_degree())?;
                            for coefficient in 0..ac_count {
                                let centroid =
                                    tables.sh_centroids()[label * ac_count + coefficient];
                                write_sh_coefficient(
                                    &mut data,
                                    coefficient + 1,
                                    codebook_rgb(tables.sh_n_codebook(), centroid),
                                )?;
                            }
                        }
                        sh_coefficients.push(GaussianSHCoefficients { data });
                    }
                }
            }
        }

        Ok(GaussianCloud {
            gaussians,
            sh_coefficients,
            sh_degree: self.sh_degree,
            num_points: self.num_points,
            aabb_min: self.aabb_min,
            aabb_max: self.aabb_max,
            center: self.center,
            source_basis: self.source_basis,
            mip_splatting: self.settings.mip_splatting,
            kernel_size: self.settings.kernel_size,
            appearance_encoding: self.settings.appearance_encoding,
        })
    }
}

fn validate_asset_settings(settings: GaussianAssetSettings) -> Result<(), GaussianDataError> {
    if !settings.kernel_size.is_finite() || settings.kernel_size < 0.0 {
        return Err(GaussianDataError::new(
            "Gaussian kernel size must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Number of packed u32 words in one degree-aware f16 SH record.
pub fn sh_words_per_record(degree: u32) -> Result<usize, GaussianDataError> {
    if degree > MAX_SH_DEGREE {
        return Err(GaussianDataError::new(format!(
            "Gaussian SH degree {degree} exceeds maximum {MAX_SH_DEGREE}"
        )));
    }
    let coefficients = (degree as usize + 1).pow(2);
    Ok((coefficients * 3).div_ceil(2))
}

/// Number of non-DC coefficients represented by a degree.
pub fn sh_ac_coefficient_count(degree: u32) -> Result<usize, GaussianDataError> {
    if degree > MAX_SH_DEGREE {
        return Err(GaussianDataError::new(format!(
            "Gaussian SH degree {degree} exceeds maximum {MAX_SH_DEGREE}"
        )));
    }
    Ok((degree as usize + 1).pow(2) - 1)
}

#[inline]
fn pack_f16_pair(low: f32, high: f32) -> u32 {
    u32::from(f16::from_f32(low).to_bits()) | (u32::from(f16::from_f32(high).to_bits()) << 16)
}

#[inline]
fn unpack_f16_pair(word: u32) -> [f32; 2] {
    [
        f16::from_bits(word as u16).to_f32(),
        f16::from_bits((word >> 16) as u16).to_f32(),
    ]
}

fn pack_legacy_covariance(covariance: [f32; 6]) -> Result<[u32; 3], GaussianDataError> {
    if !covariance
        .iter()
        .all(|value| value.is_finite() && value.abs() <= f16::MAX.to_f32())
    {
        return Err(GaussianDataError::new(
            "Expanded Gaussian covariance is not representable as finite f16",
        ));
    }
    Ok([
        pack_f16_pair(covariance[0], covariance[1]),
        pack_f16_pair(covariance[2], covariance[3]),
        pack_f16_pair(covariance[4], covariance[5]),
    ])
}

fn decode_packed_v1_components(splat: GaussianPackedV1Splat) -> ([f32; 4], [f32; 3], f32) {
    let word = splat.words[3];
    let omitted = (word >> 30) as usize;
    let mut quaternion = [0.0; 4];
    let mut encoded_index = 0;
    let mut sum_sq = 0.0;
    for (component, output) in quaternion.iter_mut().enumerate() {
        if component == omitted {
            continue;
        }
        let encoded = (word >> (encoded_index * 10)) & 0x3ff;
        let value = (encoded as f32 / 1023.0 * 2.0 - 1.0) * std::f32::consts::FRAC_1_SQRT_2;
        *output = value;
        sum_sq += value * value;
        encoded_index += 1;
    }
    quaternion[omitted] = (1.0 - sum_sq).max(0.0).sqrt();
    let scale_xy = unpack_f16_pair(splat.words[4]);
    let scale_z_opacity = unpack_f16_pair(splat.words[5]);
    (
        quaternion,
        [scale_xy[0], scale_xy[1], scale_z_opacity[0]],
        scale_z_opacity[1],
    )
}

#[allow(clippy::many_single_char_names)]
fn covariance_from_quaternion_scale(q: [f32; 4], s: [f32; 3]) -> [f32; 6] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let rotation = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let mut linear = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            linear[row][column] = rotation[row][column] * s[column];
        }
    }
    let dot_row = |left: usize, right: usize| {
        linear[left][0] * linear[right][0]
            + linear[left][1] * linear[right][1]
            + linear[left][2] * linear[right][2]
    };
    [
        dot_row(0, 0),
        dot_row(0, 1),
        dot_row(0, 2),
        dot_row(1, 1),
        dot_row(1, 2),
        dot_row(2, 2),
    ]
}

#[inline]
fn rgba8_byte(word: u32, channel: u32) -> u8 {
    ((word >> (channel * 8)) & 0xff) as u8
}

fn decode_sog_quaternion(word: u32) -> Result<[f32; 4], GaussianDataError> {
    let values = [
        (f32::from(rgba8_byte(word, 0)) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
        (f32::from(rgba8_byte(word, 1)) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
        (f32::from(rgba8_byte(word, 2)) / 255.0 - 0.5) * std::f32::consts::SQRT_2,
    ];
    let omitted = rgba8_byte(word, 3)
        .checked_sub(252)
        .ok_or_else(|| GaussianDataError::new("SOG quaternion selector is outside 252..=255"))?
        as usize;
    if omitted > 3 {
        return Err(GaussianDataError::new(
            "SOG quaternion selector is outside 252..=255",
        ));
    }
    let omitted_value = (1.0 - values.iter().map(|value| value * value).sum::<f32>())
        .max(0.0)
        .sqrt();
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

fn codebook_rgb(codebook: &[f32], word: u32) -> [f32; 3] {
    [
        codebook[rgba8_byte(word, 0) as usize],
        codebook[rgba8_byte(word, 1) as usize],
        codebook[rgba8_byte(word, 2) as usize],
    ]
}

fn write_sh_coefficient(
    data: &mut [u32; 24],
    coefficient: usize,
    values: [f32; 3],
) -> Result<(), GaussianDataError> {
    if !values
        .iter()
        .all(|value| value.is_finite() && value.abs() <= f16::MAX.to_f32())
    {
        return Err(GaussianDataError::new(
            "Expanded Gaussian SH coefficient is not representable as finite f16",
        ));
    }
    for (channel, value) in values.into_iter().enumerate() {
        let half_index = coefficient * 3 + channel;
        data[half_index / 2] |=
            u32::from(f16::from_f32(value).to_bits()) << ((half_index % 2) * 16);
    }
    Ok(())
}

fn pack_smallest_three_quaternion(quaternion: [f32; 4]) -> Result<u32, GaussianDataError> {
    const LIMIT: f32 = std::f32::consts::FRAC_1_SQRT_2;

    if !quaternion.iter().all(|value| value.is_finite()) {
        return Err(GaussianDataError::new(
            "Gaussian quaternion contains a non-finite value",
        ));
    }
    let length_sq = quaternion.iter().map(|value| value * value).sum::<f32>();
    if !length_sq.is_finite() || length_sq <= 1e-20 {
        return Err(GaussianDataError::new(
            "Gaussian quaternion has zero or non-finite length",
        ));
    }
    let inv_length = length_sq.sqrt().recip();
    let mut normalized = quaternion.map(|value| value * inv_length);
    let omitted = normalized
        .iter()
        .enumerate()
        .max_by(|left, right| {
            left.1
                .abs()
                .partial_cmp(&right.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(0, |(index, _)| index);
    if normalized[omitted] < 0.0 {
        for value in &mut normalized {
            *value = -*value;
        }
    }

    let mut packed = (omitted as u32) << 30;
    let mut output_index = 0;
    for (index, value) in normalized.iter().copied().enumerate() {
        if index == omitted {
            continue;
        }
        let unorm = ((value.clamp(-LIMIT, LIMIT) / LIMIT) * 0.5 + 0.5) * 1023.0;
        packed |= (unorm.round() as u32).min(1023) << (output_index * 10);
        output_index += 1;
    }
    Ok(packed)
}

#[cfg(test)]
mod runtime_asset_tests {
    use super::*;

    fn packed_test_splat(x: f32) -> GaussianPackedV1Splat {
        GaussianPackedV1Splat::try_from_components(
            [x, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0; 3],
            1.0,
        )
        .unwrap()
    }

    fn packed_test_page(
        id: u32,
        offset: u64,
        x: f32,
        table: Arc<GaussianShTable>,
        sh_index: u32,
    ) -> GaussianPage {
        let packed =
            GaussianPackedV1Page::new(vec![packed_test_splat(x)], table, Some(vec![sh_index]))
                .unwrap();
        GaussianPage::new(
            GaussianPageId::new(id),
            offset,
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(x, 0.0, 0.0),
            0,
            GaussianPageEncoding::MythPackedV1(packed),
        )
        .unwrap()
    }

    #[test]
    fn packed_v1_geometry_is_24_bytes() {
        assert_eq!(std::mem::size_of::<GaussianPackedV1Splat>(), 24);
    }

    #[test]
    fn sh_stride_tracks_degree() {
        assert_eq!(sh_words_per_record(0).unwrap(), 2);
        assert_eq!(sh_words_per_record(1).unwrap(), 6);
        assert_eq!(sh_words_per_record(2).unwrap(), 14);
        assert_eq!(sh_words_per_record(3).unwrap(), 24);
        assert!(sh_words_per_record(4).is_err());
    }

    #[test]
    fn packed_pages_reject_non_finite_payloads() {
        let non_finite_sh = u32::from(f16::INFINITY.to_bits());
        assert!(GaussianShTable::new(0, vec![non_finite_sh, 0]).is_err());

        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let mut invalid = packed_test_splat(0.0);
        invalid.words[5] = pack_f16_pair(1.0, f32::NAN);
        assert!(GaussianPackedV1Page::new(vec![invalid], table, None).is_err());
    }

    #[test]
    fn asset_rejects_non_contiguous_pages() {
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [1.0; 3],
            1.0,
        )
        .unwrap();
        let encoding = GaussianPageEncoding::MythPackedV1(
            GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
        );
        let page = GaussianPage::new(
            GaussianPageId::new(1),
            0,
            Vec3::ZERO,
            Vec3::ZERO,
            0,
            encoding,
        )
        .unwrap();
        assert!(
            GaussianAsset::new(
                vec![page],
                GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
                GaussianAssetSettings::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn page_bounds_enclose_payload_and_asset_center_stays_finite() {
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let outside = GaussianPageEncoding::MythPackedV1(
            GaussianPackedV1Page::new(
                vec![packed_test_splat(2.0)],
                Arc::clone(&table),
                Some(vec![0]),
            )
            .unwrap(),
        );
        assert!(
            GaussianPage::new(GaussianPageId::new(0), 0, Vec3::ZERO, Vec3::ONE, 0, outside,)
                .is_err()
        );

        let asset = GaussianAsset::new(
            vec![packed_test_page(0, 0, f32::MAX, Arc::clone(&table), 0)],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap();
        assert!(asset.center().is_finite());
        assert!(asset.center().x > 0.0);
    }

    #[test]
    fn shared_packed_table_is_counted_and_expanded_once() {
        let table = Arc::new(GaussianShTable::new(0, vec![1, 2, 3, 4]).unwrap());
        let pages = vec![
            packed_test_page(0, 0, 0.0, Arc::clone(&table), 0),
            packed_test_page(1, 1, 1.0, Arc::clone(&table), 1),
        ];
        let asset = GaussianAsset::new(
            pages,
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap();

        // 2 × (24-byte geometry + 4-byte index) + one 16-byte SH table.
        assert_eq!(asset.resident_source_bytes(), 72);
        let expanded = asset.expand_for_reference().unwrap();
        assert_eq!(expanded.gaussians.len(), 2);
        assert_eq!(expanded.sh_coefficients.len(), 2);
        assert_eq!(expanded.gaussians[0].sh_idx, 0);
        assert_eq!(expanded.gaussians[1].sh_idx, 1);
        assert_eq!(
            expanded.source_basis,
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL
        );
    }

    #[test]
    fn appearance_encoding_replacement_shares_page_payloads() {
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let asset = GaussianAsset::new(
            vec![packed_test_page(0, 0, 0.0, Arc::clone(&table), 0)],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap();
        let updated = asset.with_appearance_encoding(GaussianAppearanceEncoding::Linear);

        assert!(Arc::ptr_eq(&asset.pages, &updated.pages));
        assert_eq!(updated.source_identity(), asset.source_identity());
        assert_eq!(
            updated.settings().appearance_encoding,
            GaussianAppearanceEncoding::Linear
        );
    }

    #[test]
    fn legacy_cloud_is_split_into_bounded_pages_without_duplication() {
        let point_count = DEFAULT_GAUSSIAN_PAGE_SPLATS + 1;
        let splat = GaussianSplat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            opacity: 0,
            sh_idx: 0,
            cov: [0; 3],
        };
        let asset = GaussianAsset::from_legacy(GaussianCloud {
            gaussians: vec![splat; point_count],
            sh_coefficients: vec![GaussianSHCoefficients { data: [0; 24] }],
            sh_degree: 0,
            num_points: point_count,
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            center: Vec3::ZERO,
            source_basis: GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            mip_splatting: false,
            kernel_size: 0.3,
            appearance_encoding: GaussianAppearanceEncoding::Linear,
        })
        .unwrap();

        assert_eq!(asset.pages().len(), 2);
        assert_eq!(asset.pages()[0].point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(asset.pages()[1].point_count(), 1);
        let GaussianPageEncoding::LegacyExpanded(first) = asset.pages()[0].encoding() else {
            unreachable!();
        };
        let GaussianPageEncoding::LegacyExpanded(second) = asset.pages()[1].encoding() else {
            unreachable!();
        };
        assert!(Arc::ptr_eq(first.cloud(), second.cloud()));
        assert_eq!(
            asset.resident_source_bytes(),
            point_count * std::mem::size_of::<GaussianSplat>()
                + std::mem::size_of::<GaussianSHCoefficients>()
        );
    }

    #[test]
    fn sog_native_rejects_invalid_gpu_decode_inputs() {
        let zero_codebook = vec![0.0; 256];
        let tables = Arc::new(
            GaussianSogV2Tables::new(
                zero_codebook.clone(),
                zero_codebook,
                Vec::new(),
                Vec::new(),
                0,
                0,
            )
            .unwrap(),
        );
        let invalid_quaternion = u32::from_le_bytes([128, 128, 128, 0]);
        assert!(
            GaussianSogV2Page::new(vec![[0.0; 3]], vec![0, invalid_quaternion, 0], tables,)
                .is_err()
        );

        let mut invalid_scales = vec![0.0; 256];
        invalid_scales[17] = f32::MAX;
        assert!(
            GaussianSogV2Tables::new(invalid_scales, vec![0.0; 256], Vec::new(), Vec::new(), 0, 0,)
                .is_err()
        );

        let mut square_overflow_scales = vec![0.0; 256];
        square_overflow_scales[17] = 80.0;
        assert!(
            GaussianSogV2Tables::new(
                square_overflow_scales,
                vec![0.0; 256],
                Vec::new(),
                Vec::new(),
                0,
                0,
            )
            .is_err()
        );
    }

    #[test]
    fn reference_expansion_rejects_values_outside_f16() {
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let splat = GaussianPackedV1Splat::try_from_components(
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [300.0, 1.0, 1.0],
            1.0,
        )
        .unwrap();
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::ZERO,
            Vec3::ZERO,
            0,
            GaussianPageEncoding::MythPackedV1(
                GaussianPackedV1Page::new(vec![splat], table, None).unwrap(),
            ),
        )
        .unwrap();
        let asset = GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap();
        assert!(asset.expand_for_reference().is_err());

        let scale_codebook = vec![0.0; 256];
        let mut sh0_codebook = vec![0.0; 256];
        sh0_codebook[0] = 100_000.0;
        let sog_tables = Arc::new(
            GaussianSogV2Tables::new(scale_codebook, sh0_codebook, Vec::new(), Vec::new(), 0, 0)
                .unwrap(),
        );
        let quaternion = u32::from_le_bytes([128, 128, 128, 252]);
        let sog_page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            Vec3::ZERO,
            Vec3::ZERO,
            0,
            GaussianPageEncoding::SogV2Native(
                GaussianSogV2Page::new(vec![[0.0; 3]], vec![0, quaternion, 0], sog_tables).unwrap(),
            ),
        )
        .unwrap();
        let sog_asset = GaussianAsset::new(
            vec![sog_page],
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            GaussianAssetSettings::default(),
        )
        .unwrap();
        assert!(sog_asset.expand_for_reference().is_err());
    }

    #[test]
    fn asset_rejects_mixed_page_sh_degrees() {
        let degree_zero = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let degree_one = Arc::new(GaussianShTable::new(1, vec![0; 6]).unwrap());
        let pages = vec![
            packed_test_page(0, 0, 0.0, degree_zero, 0),
            packed_test_page(1, 1, 1.0, degree_one, 0),
        ];
        assert!(
            GaussianAsset::new(
                pages,
                GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
                GaussianAssetSettings::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn source_basis_is_an_exact_signed_axis_permutation() {
        let basis = GaussianSourceBasis::try_from_signed_axes([-3, 1, -2]).unwrap();
        assert_eq!(
            basis.transform_point3(Vec3::new(2.0, 3.0, 5.0)),
            Vec3::new(-5.0, 2.0, -3.0)
        );
        let legacy = GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL;
        let point = Vec3::new(2.0, 3.0, 5.0);
        assert_eq!(legacy.transform_point3(point), Vec3::new(2.0, -3.0, -5.0));
        assert_eq!(
            legacy.to_affine().transform_point3(point),
            legacy.transform_point3(point)
        );
        assert!(GaussianSourceBasis::try_from_signed_axes([1, 1, 3]).is_err());
        assert!(GaussianSourceBasis::try_from_signed_axes([1, 2, 0]).is_err());
    }
}
