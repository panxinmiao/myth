//! PLY loader for 3D Gaussian Splatting point clouds.
//!
//! Parses the binary PLY format exported by standard 3DGS training pipelines
//! (e.g. the original "3D Gaussian Splatting" by Kerbl et al.) and produces
//! a paged [`GaussianAsset`] using the compact Myth-owned runtime encoding.
//!
//! # Supported Properties
//!
//! | PLY property      | Interpretation |
//! |--------------------|---------------|
//! | `x`, `y`, `z`     | Position      |
//! | `nx`, `ny`, `nz`  | Normals (skipped) |
//! | `f_dc_0..2`       | SH degree-0 (base colour) |
//! | `f_rest_*`         | Higher-order SH coefficients |
//! | `opacity`          | Raw opacity (sigmoid-activated on load) |
//! | `scale_0..2`       | Log-space scale (exponentiated on load) |
//! | `rot_0..3`         | Quaternion rotation |

use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::sync::Arc;

use glam::Vec3;
use half::f16;
use myth_core::{AssetError, Error, Result};
use myth_gaussian::reference_math::{exp_f32_v1, sigmoid_f32_v1, sqrt_f32_v1, sqrt_f64_v1};
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAsset, GaussianAssetSettings, GaussianColorSpace,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis, sh_words_per_record,
};

const MAX_PLY_SH_DEGREE: u32 = 3;
const MAX_PLY_SH_COEFFICIENTS: usize = 16;
const MAX_PLY_SH_WORDS_PER_RECORD: usize = 24;

// ─── PLY Header Parsing ────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    BinaryLittleEndian,
    BinaryBigEndian,
}

struct PlyHeader {
    format: PlyFormat,
    vertex_count: usize,
    /// Number of SH coefficients per channel (including DC).
    num_sh_coeffs: usize,
    /// Byte size of a single vertex element in the binary stream.
    vertex_byte_size: usize,
    property_offsets: PropertyOffsets,
}

/// Byte offsets of known properties within a single vertex element.
struct PropertyOffsets {
    position: [usize; 3],
    opacity: usize,
    scale: [usize; 3],
    rotation: [usize; 4],
    f_dc: [usize; 3],
    /// Channel-first higher-order SH offsets, indexed by the numeric suffix
    /// in `f_rest_0..M-1` rather than by their declaration order.
    f_rest: Vec<usize>,
}

const MAX_PLY_HEADER_BYTES: usize = 1024 * 1024;

/// Maximum encoded PLY source size accepted on this target.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_PLY_SOURCE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum encoded PLY source size accepted on this target.
#[cfg(target_arch = "wasm32")]
pub const MAX_PLY_SOURCE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyScalarType {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl PlyScalarType {
    fn parse(type_name: &str) -> Option<Self> {
        match type_name {
            "char" | "int8" => Some(Self::Int8),
            "uchar" | "uint8" => Some(Self::Uint8),
            "short" | "int16" => Some(Self::Int16),
            "ushort" | "uint16" => Some(Self::Uint16),
            "int" | "int32" => Some(Self::Int32),
            "uint" | "uint32" => Some(Self::Uint32),
            "float" | "float32" => Some(Self::Float32),
            "double" | "float64" => Some(Self::Float64),
            _ => None,
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

struct PlyProperty {
    name: String,
    scalar_type: PlyScalarType,
    offset: usize,
}

fn read_header_line<R: BufRead>(
    reader: &mut R,
    line: &mut String,
    header_bytes: &mut usize,
) -> Result<bool> {
    line.clear();
    let remaining = MAX_PLY_HEADER_BYTES.saturating_sub(*header_bytes);
    // Limit the read itself, rather than checking only afterwards, so a
    // malformed header containing an unterminated giant line cannot make the
    // temporary String grow without bound.
    let mut limited = (&mut *reader).take((remaining as u64).saturating_add(1));
    let bytes_read = limited
        .read_line(line)
        .map_err(|e| Error::Asset(AssetError::Io(e)))?;
    if bytes_read == 0 {
        return Ok(false);
    }
    *header_bytes = header_bytes
        .checked_add(bytes_read)
        .ok_or_else(|| Error::Asset(AssetError::Format("PLY header size overflow".into())))?;
    if *header_bytes > MAX_PLY_HEADER_BYTES {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY header exceeds the {MAX_PLY_HEADER_BYTES}-byte limit"
        ))));
    }
    Ok(true)
}

fn parse_header<R: BufRead>(reader: &mut R) -> Result<PlyHeader> {
    let mut line = String::new();
    let mut header_bytes = 0usize;
    if !read_header_line(reader, &mut line, &mut header_bytes)? || line.trim() != "ply" {
        return Err(Error::Asset(AssetError::Format("not a PLY file".into())));
    }

    let mut format = None;
    let mut vertex_count = 0usize;
    let mut saw_vertex_element = false;
    let mut in_vertex_element = false;
    let mut properties = Vec::<PlyProperty>::new();
    let mut current_offset = 0usize;

    loop {
        if !read_header_line(reader, &mut line, &mut header_bytes)? {
            return Err(Error::Asset(AssetError::Format(
                "PLY header ended before end_header".into(),
            )));
        }
        let trimmed = line.trim();

        if trimmed == "end_header" {
            break;
        }

        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }

        match parts[0] {
            "format" => {
                format = match parts.get(1) {
                    Some(&"binary_little_endian") => Some(PlyFormat::BinaryLittleEndian),
                    Some(&"binary_big_endian") => Some(PlyFormat::BinaryBigEndian),
                    _ => {
                        return Err(Error::Asset(AssetError::Format(
                            "only binary PLY formats are supported".into(),
                        )));
                    }
                };
            }
            "element" if parts.get(1) == Some(&"vertex") => {
                if saw_vertex_element {
                    return Err(Error::Asset(AssetError::Format(
                        "PLY contains more than one vertex element".into(),
                    )));
                }
                vertex_count = parts
                    .get(2)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Error::Asset(AssetError::Format("bad vertex count".into())))?;
                saw_vertex_element = true;
                in_vertex_element = true;
                current_offset = 0;
            }
            "element" => {
                let element_name = parts.get(1).ok_or_else(|| {
                    Error::Asset(AssetError::Format(
                        "malformed PLY element declaration".into(),
                    ))
                })?;
                if !saw_vertex_element {
                    return Err(Error::Asset(AssetError::Format(format!(
                        "PLY element '{element_name}' precedes the vertex element; pre-vertex payload is not supported"
                    ))));
                }
                in_vertex_element = false;
            }
            "property" if in_vertex_element => {
                if parts.len() != 3 {
                    return Err(Error::Asset(AssetError::Format(
                        "malformed PLY vertex property declaration".into(),
                    )));
                }
                let type_name = parts[1];
                let prop_name = parts[2];
                let scalar_type = PlyScalarType::parse(type_name).ok_or_else(|| {
                    Error::Asset(AssetError::Format(format!(
                        "unsupported PLY scalar type '{type_name}' for vertex property '{prop_name}'"
                    )))
                })?;
                if properties.iter().any(|property| property.name == prop_name) {
                    return Err(Error::Asset(AssetError::Format(format!(
                        "duplicate PLY vertex property: {prop_name}"
                    ))));
                }
                properties.push(PlyProperty {
                    name: prop_name.to_owned(),
                    scalar_type,
                    offset: current_offset,
                });
                current_offset = current_offset
                    .checked_add(scalar_type.byte_size())
                    .ok_or_else(|| {
                        Error::Asset(AssetError::Format(
                            "PLY vertex stride exceeds the platform limit".into(),
                        ))
                    })?;
            }
            _ => {}
        }
    }

    let format =
        format.ok_or_else(|| Error::Asset(AssetError::Format("missing format line".into())))?;

    let vertex_byte_size = current_offset;

    let required_float32 = |name: &str| -> Result<usize> {
        let property = properties
            .iter()
            .find(|property| property.name == name)
            .ok_or_else(|| Error::Asset(AssetError::Format(format!("missing property: {name}"))))?;
        if property.scalar_type != PlyScalarType::Float32 {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY property '{name}' must be float32"
            ))));
        }
        Ok(property.offset)
    };

    let position = [
        required_float32("x")?,
        required_float32("y")?,
        required_float32("z")?,
    ];
    let opacity = required_float32("opacity")?;
    let scale = [
        required_float32("scale_0")?,
        required_float32("scale_1")?,
        required_float32("scale_2")?,
    ];
    let rotation = [
        required_float32("rot_0")?,
        required_float32("rot_1")?,
        required_float32("rot_2")?,
        required_float32("rot_3")?,
    ];
    let f_dc = [
        required_float32("f_dc_0")?,
        required_float32("f_dc_1")?,
        required_float32("f_dc_2")?,
    ];

    // Resolve the higher-order coefficients by numeric suffix. Property order
    // is legal to vary, but the declared names must describe exactly one
    // contiguous `f_rest_0..M-1` sequence.
    let mut f_rest_properties = Vec::new();
    for property in properties
        .iter()
        .filter(|property| property.name.starts_with("f_rest_"))
    {
        let suffix = &property.name["f_rest_".len()..];
        let index = suffix.parse::<usize>().map_err(|_| {
            Error::Asset(AssetError::Format(format!(
                "invalid PLY SH property name: {}",
                property.name
            )))
        })?;
        if property.name != format!("f_rest_{index}") {
            return Err(Error::Asset(AssetError::Format(format!(
                "invalid PLY SH property name: {}",
                property.name
            ))));
        }
        if property.scalar_type != PlyScalarType::Float32 {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY property '{}' must be float32",
                property.name
            ))));
        }
        f_rest_properties.push((index, property.offset));
    }
    f_rest_properties.sort_unstable_by_key(|(index, _)| *index);
    for (expected, (actual, _)) in f_rest_properties.iter().enumerate() {
        if *actual != expected {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY SH properties must be the contiguous sequence f_rest_0..M-1; expected f_rest_{expected}, found f_rest_{actual}"
            ))));
        }
    }
    let f_rest: Vec<usize> = f_rest_properties
        .into_iter()
        .map(|(_, offset)| offset)
        .collect();
    let num_rest = f_rest.len();
    if !num_rest.is_multiple_of(3) {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY has {num_rest} f_rest properties, which is not divisible by the three color channels"
        ))));
    }
    let num_sh_per_channel = 1 + num_rest / 3;

    Ok(PlyHeader {
        format,
        vertex_count,
        num_sh_coeffs: num_sh_per_channel,
        vertex_byte_size,
        property_offsets: PropertyOffsets {
            position,
            opacity,
            scale,
            rotation,
            f_dc,
            f_rest,
        },
    })
}

// ─── Math Utilities ────────────────────────────────────────────────────────

/// Packs two `f32` values into a single `u32` via `f16` conversion.
#[cfg(test)]
#[inline]
pub(crate) fn pack2x16float(a: f32, b: f32) -> u32 {
    let lo = f16::from_f32(a).to_bits();
    let hi = f16::from_f32(b).to_bits();
    u32::from(lo) | (u32::from(hi) << 16)
}

// ─── PLY Loader ────────────────────────────────────────────────────────────

const PLY_ASSET_SETTINGS: GaussianAssetSettings = GaussianAssetSettings {
    mip_splatting: false,
    kernel_size: 0.3,
    color_space: GaussianColorSpace::SrgbRec709Display,
};

/// Validated, format-level metadata available before PLY pages are decoded.
///
/// This is the profile needed by an offline page consumer to begin a bounded
/// cook without first constructing a resident [`GaussianAsset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianPlyInfo {
    vertex_count: usize,
    sh_degree: u32,
}

impl GaussianPlyInfo {
    /// Number of Gaussian vertices declared by the PLY header.
    #[inline]
    #[must_use]
    pub const fn vertex_count(self) -> usize {
        self.vertex_count
    }

    /// Number of fixed-capacity Myth pages produced by this source.
    #[inline]
    #[must_use]
    pub const fn page_count(self) -> usize {
        self.vertex_count.div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS)
    }

    /// Maximum spherical-harmonic degree encoded by the source.
    #[inline]
    #[must_use]
    pub const fn sh_degree(self) -> u32 {
        self.sh_degree
    }

    /// Number of spherical-harmonic coefficients per color channel.
    #[inline]
    #[must_use]
    pub const fn sh_coefficient_count(self) -> usize {
        (self.sh_degree as usize + 1).pow(2)
    }

    /// Exact PLY source-to-render-local basis.
    #[inline]
    #[must_use]
    pub const fn source_basis(self) -> GaussianSourceBasis {
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL
    }

    /// Runtime settings historically assigned to PLY assets.
    #[inline]
    #[must_use]
    pub const fn settings(self) -> GaussianAssetSettings {
        PLY_ASSET_SETTINGS
    }
}

/// One page of source-domain PLY values for offline authoring.
///
/// Unlike [`GaussianPlySemanticPage`], this view does not activate opacity or
/// scale and does not normalize quaternions. It preserves the source
/// `float32` values needed by format-native offline encoders while retaining
/// Myth's canonical splat-major, coefficient-major RGB SH layout. This is an
/// authoring boundary, not a runtime representation.
#[derive(Debug)]
pub struct GaussianPlyRawAuthoringPage {
    profile: GaussianPlyInfo,
    first_source_ordinal: u64,
    positions: Vec<[f32; 3]>,
    raw_quaternions_wxyz: Vec<[f32; 4]>,
    log_scales: Vec<[f32; 3]>,
    opacity_logits: Vec<f32>,
    sh_coefficients: Vec<f32>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl GaussianPlyRawAuthoringPage {
    /// Source profile shared by every splat in this page.
    #[inline]
    #[must_use]
    pub const fn profile(&self) -> GaussianPlyInfo {
        self.profile
    }

    /// Stable zero-based source ordinal of the first splat in this page.
    #[inline]
    #[must_use]
    pub const fn first_source_ordinal(&self) -> u64 {
        self.first_source_ordinal
    }

    /// Stable source ordinal for a page-local splat index.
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
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Full-precision source positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Unnormalized source quaternions in `(w, x, y, z)` order.
    #[inline]
    #[must_use]
    pub fn raw_quaternions_wxyz(&self) -> &[[f32; 4]] {
        &self.raw_quaternions_wxyz
    }

    /// Source log-space scale values.
    #[inline]
    #[must_use]
    pub fn log_scales(&self) -> &[[f32; 3]] {
        &self.log_scales
    }

    /// Source opacity logits.
    #[inline]
    #[must_use]
    pub fn opacity_logits(&self) -> &[f32] {
        &self.opacity_logits
    }

    /// Source DC/SH values in splat-major, coefficient-major RGB order.
    #[inline]
    #[must_use]
    pub fn sh_coefficients(&self) -> &[f32] {
        &self.sh_coefficients
    }

    /// Source DC/SH values belonging to one page-local splat.
    #[must_use]
    pub fn splat_sh_coefficients(&self, local_index: usize) -> Option<&[f32]> {
        let stride = self.profile.sh_coefficient_count() * 3;
        let start = local_index.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        self.sh_coefficients.get(start..end)
    }

    /// Tight minimum bound of source positions in this page.
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> Vec3 {
        self.aabb_min
    }

    /// Tight maximum bound of source positions in this page.
    #[inline]
    #[must_use]
    pub const fn aabb_max(&self) -> Vec3 {
        self.aabb_max
    }
}

/// One page of decoded PLY Gaussians before runtime quantization.
///
/// Geometry is stored as property-oriented flat arrays: positions and
/// activated scales retain source `f32` precision, quaternions are normalized
/// `(w, x, y, z)` values, and opacity is sigmoid-activated. SH values are a
/// single splat-major, coefficient-major RGB array, avoiding a heap allocation
/// per splat.
#[derive(Debug)]
pub struct GaussianPlySemanticPage {
    profile: GaussianPlyInfo,
    first_source_ordinal: u64,
    positions: Vec<[f32; 3]>,
    quaternions_wxyz: Vec<[f32; 4]>,
    scales: Vec<[f32; 3]>,
    opacities: Vec<f32>,
    sh_coefficients: Vec<f32>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl GaussianPlySemanticPage {
    /// Source profile shared by every splat in this page.
    #[inline]
    #[must_use]
    pub const fn profile(&self) -> GaussianPlyInfo {
        self.profile
    }

    /// Stable zero-based source ordinal of the first splat in this page.
    #[inline]
    #[must_use]
    pub const fn first_source_ordinal(&self) -> u64 {
        self.first_source_ordinal
    }

    /// Stable source ordinal for a page-local splat index.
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
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Full-precision source positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Normalized full-precision quaternions in `(w, x, y, z)` order.
    #[inline]
    #[must_use]
    pub fn quaternions_wxyz(&self) -> &[[f32; 4]] {
        &self.quaternions_wxyz
    }

    /// Activated full-precision scales.
    #[inline]
    #[must_use]
    pub fn scales(&self) -> &[[f32; 3]] {
        &self.scales
    }

    /// Sigmoid-activated full-precision opacity values.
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
        let stride = self.profile.sh_coefficient_count() * 3;
        let start = local_index.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        self.sh_coefficients.get(start..end)
    }

    /// Tight minimum bound of source positions in this page.
    #[inline]
    #[must_use]
    pub const fn aabb_min(&self) -> Vec3 {
        self.aabb_min
    }

    /// Tight maximum bound of source positions in this page.
    #[inline]
    #[must_use]
    pub const fn aabb_max(&self) -> Vec3 {
        self.aabb_max
    }
}

/// Incremental decoder for binary 3DGS PLY sources.
///
/// Each decode method reads and materializes at most one
/// [`DEFAULT_GAUSSIAN_PAGE_SPLATS`]-sized page. [`Self::next_page`] packs
/// directly into the compact runtime representation, while
/// [`Self::next_semantic_page`] retains full-precision values for offline
/// consumers and [`Self::next_raw_authoring_page`] exposes unactivated source
/// values to offline format encoders. Source vertices are read in bounded
/// batches which never cross the current page.
pub struct GaussianPlyPageReader<R> {
    reader: R,
    header: PlyHeader,
    info: GaussianPlyInfo,
    payload_start: u64,
    sh_words_per_record: usize,
    next_vertex: usize,
    source_batch: Vec<u8>,
    terminal: bool,
}

impl<R: Read + Seek> GaussianPlyPageReader<R> {
    /// Parses and validates a PLY source without decoding its vertex payload.
    ///
    /// # Errors
    ///
    /// Returns an error if the source exceeds the target limit, its header is
    /// malformed, or its vertex/profile declarations are unsupported.
    pub fn new(mut reader: R) -> Result<Self> {
        let source_start = reader
            .stream_position()
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let source_end = reader
            .seek(SeekFrom::End(0))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let source_bytes = source_end.saturating_sub(source_start);
        if source_bytes > MAX_PLY_SOURCE_BYTES {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY source has {source_bytes} bytes, exceeding the {MAX_PLY_SOURCE_BYTES} byte limit"
            ))));
        }
        reader
            .seek(SeekFrom::Start(source_start))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;

        let mut buffered = BufReader::new(reader);
        let header = parse_header(&mut buffered)?;
        if header.format == PlyFormat::BinaryBigEndian {
            return Err(Error::Asset(AssetError::Format(
                "big-endian PLY is not supported yet".into(),
            )));
        }

        let sh_degree = sh_degree_from_coeffs(header.num_sh_coeffs)?;
        let sh_words_per_record = sh_words_per_record(sh_degree).map_err(invalid_gaussian_data)?;
        u32::try_from(header.vertex_count).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY point count exceeds the u32 Gaussian runtime ABI".into(),
            ))
        })?;

        // Header parsing may read ahead into the payload. Recover its logical
        // position before taking ownership of the underlying reader so page
        // reads begin exactly at the first vertex.
        let payload_start = buffered
            .stream_position()
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let mut reader = buffered.into_inner();
        reader
            .seek(SeekFrom::Start(payload_start))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;

        Ok(Self {
            reader,
            info: GaussianPlyInfo {
                vertex_count: header.vertex_count,
                sh_degree,
            },
            header,
            payload_start,
            sh_words_per_record,
            next_vertex: 0,
            source_batch: Vec::new(),
            terminal: false,
        })
    }

    /// Returns validated source metadata without decoding a page.
    #[inline]
    #[must_use]
    pub const fn info(&self) -> GaussianPlyInfo {
        self.info
    }

    /// Seeks to one canonical semantic/runtime page boundary.
    ///
    /// This is intended for resumable offline imports. Page boundaries are
    /// derived from the fixed Myth page capacity rather than prior decoder
    /// batches, so a recovered job resumes at the exact same source ordinal.
    pub fn seek_to_page(&mut self, page_index: usize) -> Result<()> {
        if page_index > self.info.page_count() {
            return Err(Error::Asset(AssetError::InvalidData(format!(
                "PLY page index {page_index} exceeds declared page count {}",
                self.info.page_count()
            ))));
        }
        let next_vertex = page_index
            .checked_mul(DEFAULT_GAUSSIAN_PAGE_SPLATS)
            .ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "PLY resume vertex index overflowed usize".into(),
                ))
            })?
            .min(self.info.vertex_count);
        let payload_offset = u64::try_from(next_vertex)
            .ok()
            .and_then(|vertex| {
                vertex.checked_mul(
                    u64::try_from(self.header.vertex_byte_size)
                        .expect("validated PLY vertex stride fits u64"),
                )
            })
            .and_then(|offset| self.payload_start.checked_add(offset))
            .ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "PLY resume byte offset overflowed u64".into(),
                ))
            })?;
        self.reader
            .seek(SeekFrom::Start(payload_offset))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        self.next_vertex = next_vertex;
        self.source_batch.clear();
        self.terminal = false;
        Ok(())
    }

    /// Decodes the next dense Myth page, or `None` after all declared vertices.
    ///
    /// Page identifiers and point offsets retain the same dense source order
    /// used by [`load_gaussian_ply`]. A decoding failure is terminal because
    /// the underlying vertex stream may then be partially consumed.
    pub fn next_page(&mut self) -> Result<Option<GaussianPage>> {
        if self.terminal {
            return Ok(None);
        }
        match self.decode_next_page() {
            Ok(Some(page)) => Ok(Some(page)),
            Ok(None) => {
                self.terminal = true;
                Ok(None)
            }
            Err(error) => {
                self.terminal = true;
                Err(error)
            }
        }
    }

    /// Decodes the next full-precision semantic page.
    ///
    /// The returned page retains activated `f32` geometry and SH values before
    /// the compact runtime ABI performs f16 or smallest-three quantization.
    /// A decoding failure is terminal because the underlying vertex stream may
    /// then be partially consumed.
    pub fn next_semantic_page(&mut self) -> Result<Option<GaussianPlySemanticPage>> {
        if self.terminal {
            return Ok(None);
        }
        match self.decode_next_semantic_page() {
            Ok(Some(page)) => Ok(Some(page)),
            Ok(None) => {
                self.terminal = true;
                Ok(None)
            }
            Err(error) => {
                self.terminal = true;
                Err(error)
            }
        }
    }

    /// Decodes the next source-domain page for an offline authoring consumer.
    ///
    /// The returned page preserves raw PLY `float32` log-scales, opacity
    /// logits, quaternions, and DC/SH coefficients. It deliberately bypasses
    /// semantic activation and runtime quantization. A decoding failure is
    /// terminal because the underlying vertex stream may then be partially
    /// consumed.
    pub fn next_raw_authoring_page(&mut self) -> Result<Option<GaussianPlyRawAuthoringPage>> {
        if self.terminal {
            return Ok(None);
        }
        match self.decode_next_raw_authoring_page() {
            Ok(Some(page)) => Ok(Some(page)),
            Ok(None) => {
                self.terminal = true;
                Ok(None)
            }
            Err(error) => {
                self.terminal = true;
                Err(error)
            }
        }
    }

    fn decode_next_page(&mut self) -> Result<Option<GaussianPage>> {
        if self.next_vertex == self.info.vertex_count {
            return Ok(None);
        }

        let page_start = self.next_vertex;
        let page_count = (self.info.vertex_count - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let mut splats = Vec::with_capacity(page_count);
        let mut sh_words = Vec::with_capacity(page_count * self.sh_words_per_record);
        let mut page_aabb_min = Vec3::splat(f32::INFINITY);
        let mut page_aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let num_sh_coeffs = self.header.num_sh_coeffs;
        let sh_words_per_record = self.sh_words_per_record;

        self.decode_page_vertices(page_count, |raw_vertex| {
            let vertex = activate_ply_vertex(raw_vertex);
            let pos = Vec3::from_array(vertex.position);
            page_aabb_min = page_aabb_min.min(pos);
            page_aabb_max = page_aabb_max.max(pos);
            splats.push(
                GaussianPackedV1Splat::try_from_components(
                    vertex.position,
                    vertex.quaternion_wxyz,
                    vertex.scale,
                    vertex.opacity,
                )
                .map_err(invalid_gaussian_data)?,
            );

            let mut sh_data = [0u32; MAX_PLY_SH_WORDS_PER_RECORD];
            for (coefficient_index, coefficient) in vertex
                .sh_coefficients
                .iter()
                .take(num_sh_coeffs)
                .enumerate()
            {
                for (channel, value) in coefficient.iter().copied().enumerate() {
                    let half_index = coefficient_index * 3 + channel;
                    let word_index = half_index / 2;
                    let half_shift = (half_index % 2) * 16;
                    sh_data[word_index] |= u32::from(f16::from_f32(value).to_bits()) << half_shift;
                }
            }
            sh_words.extend_from_slice(&sh_data[..sh_words_per_record]);
            Ok(())
        })?;

        let sh_table = Arc::new(
            GaussianShTable::new(self.info.sh_degree, sh_words).map_err(invalid_gaussian_data)?,
        );
        let encoding = GaussianPageEncoding::MythPackedV1(
            GaussianPackedV1Page::new(splats, sh_table, None).map_err(invalid_gaussian_data)?,
        );
        let page_index = page_start / DEFAULT_GAUSSIAN_PAGE_SPLATS;
        let page_id = u32::try_from(page_index).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY produces more pages than the u32 runtime ABI can address".into(),
            ))
        })?;
        let point_offset = u64::try_from(page_start).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY point offset exceeds the u64 runtime ABI".into(),
            ))
        })?;
        let page = GaussianPage::new(
            GaussianPageId::new(page_id),
            point_offset,
            page_aabb_min,
            page_aabb_max,
            0,
            encoding,
        )
        .map_err(invalid_gaussian_data)?;
        self.next_vertex += page_count;
        Ok(Some(page))
    }

    fn decode_next_semantic_page(&mut self) -> Result<Option<GaussianPlySemanticPage>> {
        if self.next_vertex == self.info.vertex_count {
            return Ok(None);
        }

        let page_start = self.next_vertex;
        let page_count = (self.info.vertex_count - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let sh_values_per_splat = self.header.num_sh_coeffs.checked_mul(3).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "PLY semantic SH stride overflow".into(),
            ))
        })?;
        let sh_value_count = page_count.checked_mul(sh_values_per_splat).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "PLY semantic page SH value count overflow".into(),
            ))
        })?;
        let mut positions = Vec::with_capacity(page_count);
        let mut quaternions_wxyz = Vec::with_capacity(page_count);
        let mut scales = Vec::with_capacity(page_count);
        let mut opacities = Vec::with_capacity(page_count);
        let mut sh_coefficients = Vec::with_capacity(sh_value_count);
        let mut page_aabb_min = Vec3::splat(f32::INFINITY);
        let mut page_aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let num_sh_coeffs = self.header.num_sh_coeffs;

        self.decode_page_vertices(page_count, |raw_vertex| {
            let vertex = activate_ply_vertex(raw_vertex);
            let pos = Vec3::from_array(vertex.position);
            page_aabb_min = page_aabb_min.min(pos);
            page_aabb_max = page_aabb_max.max(pos);
            positions.push(vertex.position);
            quaternions_wxyz.push(vertex.quaternion_wxyz);
            scales.push(vertex.scale);
            opacities.push(vertex.opacity);
            sh_coefficients.extend(
                vertex
                    .sh_coefficients
                    .iter()
                    .take(num_sh_coeffs)
                    .flatten()
                    .copied(),
            );
            Ok(())
        })?;

        let first_source_ordinal = u64::try_from(page_start).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY point offset exceeds the u64 runtime ABI".into(),
            ))
        })?;
        self.next_vertex += page_count;
        Ok(Some(GaussianPlySemanticPage {
            profile: self.info,
            first_source_ordinal,
            positions,
            quaternions_wxyz,
            scales,
            opacities,
            sh_coefficients,
            aabb_min: page_aabb_min,
            aabb_max: page_aabb_max,
        }))
    }

    fn decode_next_raw_authoring_page(&mut self) -> Result<Option<GaussianPlyRawAuthoringPage>> {
        if self.next_vertex == self.info.vertex_count {
            return Ok(None);
        }

        let page_start = self.next_vertex;
        let page_count = (self.info.vertex_count - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let sh_values_per_splat = self.header.num_sh_coeffs.checked_mul(3).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "PLY raw authoring SH stride overflow".into(),
            ))
        })?;
        let sh_value_count = page_count.checked_mul(sh_values_per_splat).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "PLY raw authoring page SH value count overflow".into(),
            ))
        })?;
        let mut positions = Vec::with_capacity(page_count);
        let mut raw_quaternions_wxyz = Vec::with_capacity(page_count);
        let mut log_scales = Vec::with_capacity(page_count);
        let mut opacity_logits = Vec::with_capacity(page_count);
        let mut sh_coefficients = Vec::with_capacity(sh_value_count);
        let mut page_aabb_min = Vec3::splat(f32::INFINITY);
        let mut page_aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let num_sh_coeffs = self.header.num_sh_coeffs;

        self.decode_page_vertices(page_count, |vertex| {
            let pos = Vec3::from_array(vertex.position);
            page_aabb_min = page_aabb_min.min(pos);
            page_aabb_max = page_aabb_max.max(pos);
            positions.push(vertex.position);
            raw_quaternions_wxyz.push(vertex.raw_quaternion_wxyz);
            log_scales.push(vertex.log_scale);
            opacity_logits.push(vertex.opacity_logit);
            sh_coefficients.extend(
                vertex
                    .sh_coefficients
                    .iter()
                    .take(num_sh_coeffs)
                    .flatten()
                    .copied(),
            );
            Ok(())
        })?;

        let first_source_ordinal = u64::try_from(page_start).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY point offset exceeds the u64 runtime ABI".into(),
            ))
        })?;
        self.next_vertex += page_count;
        Ok(Some(GaussianPlyRawAuthoringPage {
            profile: self.info,
            first_source_ordinal,
            positions,
            raw_quaternions_wxyz,
            log_scales,
            opacity_logits,
            sh_coefficients,
            aabb_min: page_aabb_min,
            aabb_max: page_aabb_max,
        }))
    }

    fn decode_page_vertices(
        &mut self,
        page_count: usize,
        mut visit: impl FnMut(&RawPlyVertex) -> Result<()>,
    ) -> Result<()> {
        let stride = self.header.vertex_byte_size;
        let offsets = &self.header.property_offsets;
        let num_sh_coeffs = self.header.num_sh_coeffs;

        // Decode a moderate raw batch at a time. Batches are explicitly
        // clipped to the current page, unlike a generic buffered read which
        // may fetch bytes belonging to a later page.
        let target_batch_vertices = (1024 * 1024 / stride).max(1);
        let mut remaining = page_count;
        while remaining != 0 {
            let batch_vertices = remaining.min(target_batch_vertices);
            let batch_bytes = batch_vertices.checked_mul(stride).ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "PLY source batch byte size overflow".into(),
                ))
            })?;
            self.source_batch.resize(batch_bytes, 0);
            self.reader
                .read_exact(&mut self.source_batch)
                .map_err(|error| Error::Asset(AssetError::Io(error)))?;

            for source_vertex in self.source_batch.chunks_exact(stride) {
                let vertex = decode_raw_ply_vertex(source_vertex, offsets, num_sh_coeffs)?;
                visit(&vertex)?;
            }
            remaining -= batch_vertices;
        }
        Ok(())
    }
}

struct RawPlyVertex {
    position: [f32; 3],
    raw_quaternion_wxyz: [f32; 4],
    log_scale: [f32; 3],
    opacity_logit: f32,
    sh_coefficients: [[f32; 3]; MAX_PLY_SH_COEFFICIENTS],
}

struct DecodedPlyVertex {
    position: [f32; 3],
    quaternion_wxyz: [f32; 4],
    scale: [f32; 3],
    opacity: f32,
    sh_coefficients: [[f32; 3]; MAX_PLY_SH_COEFFICIENTS],
}

fn decode_raw_ply_vertex(
    vertex: &[u8],
    offsets: &PropertyOffsets,
    num_sh_coeffs: usize,
) -> Result<RawPlyVertex> {
    let position = [
        read_f32(vertex, offsets.position[0])?,
        read_f32(vertex, offsets.position[1])?,
        read_f32(vertex, offsets.position[2])?,
    ];

    let opacity_logit = read_f32(vertex, offsets.opacity)?;
    let log_scale = [
        read_f32(vertex, offsets.scale[0])?,
        read_f32(vertex, offsets.scale[1])?,
        read_f32(vertex, offsets.scale[2])?,
    ];

    // PLY stores quaternion components as (w, x, y, z).
    let raw_quaternion_wxyz = [
        read_f32(vertex, offsets.rotation[0])?,
        read_f32(vertex, offsets.rotation[1])?,
        read_f32(vertex, offsets.rotation[2])?,
        read_f32(vertex, offsets.rotation[3])?,
    ];

    let mut sh_coefficients = [[0.0f32; 3]; MAX_PLY_SH_COEFFICIENTS];
    sh_coefficients[0] = [
        read_f32(vertex, offsets.f_dc[0])?,
        read_f32(vertex, offsets.f_dc[1])?,
        read_f32(vertex, offsets.f_dc[2])?,
    ];

    // Higher-order coefficients are channel-first in standard 3DGS PLY: all
    // R values, then all G values, then all B values.
    let coeffs_per_channel = num_sh_coeffs - 1;
    for coefficient in 0..coeffs_per_channel {
        for (channel, value) in sh_coefficients[coefficient + 1].iter_mut().enumerate() {
            let offset = offsets.f_rest[channel * coeffs_per_channel + coefficient];
            *value = read_f32(vertex, offset)?;
        }
    }

    Ok(RawPlyVertex {
        position,
        raw_quaternion_wxyz,
        log_scale,
        opacity_logit,
        sh_coefficients,
    })
}

fn activate_ply_vertex(raw: &RawPlyVertex) -> DecodedPlyVertex {
    // Opacity is stored in logit space and scale in log space.
    let opacity = sigmoid_f32_v1(raw.opacity_logit);
    let scale = raw.log_scale.map(exp_f32_v1);

    // Normalize explicitly before handing the quaternion to either the
    // semantic or compact runtime consumer.
    let length_sq = raw
        .raw_quaternion_wxyz
        .iter()
        .map(|component| component * component)
        .sum::<f32>();
    let quaternion_wxyz = if length_sq.is_finite() && length_sq > 1e-20 {
        let inv_length = sqrt_f32_v1(length_sq).recip();
        raw.raw_quaternion_wxyz
            .map(|component| component * inv_length)
    } else {
        raw.raw_quaternion_wxyz
    };

    DecodedPlyVertex {
        position: raw.position,
        quaternion_wxyz,
        scale,
        opacity,
        sh_coefficients: raw.sh_coefficients,
    }
}

/// Loads a 3DGS `.ply` file into a paged [`GaussianAsset`].
///
/// # Errors
///
/// Returns an error if the file is not a valid binary PLY, or if required
/// vertex properties are missing.
pub fn load_gaussian_ply<R: Read + Seek>(reader: R) -> Result<GaussianAsset> {
    let mut source = GaussianPlyPageReader::new(reader)?;
    let info = source.info();
    let mut pages = Vec::with_capacity(info.page_count());
    while let Some(page) = source.next_page()? {
        pages.push(page);
    }

    GaussianAsset::new(pages, info.source_basis(), info.settings()).map_err(invalid_gaussian_data)
}

/// Derives the SH degree from the total number of coefficients per channel.
fn sh_degree_from_coeffs(n: usize) -> Result<u32> {
    let coefficient_side = sqrt_f64_v1(n as f64) as usize;
    if coefficient_side == 0 || coefficient_side.checked_mul(coefficient_side) != Some(n) {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY has {n} SH coefficients per channel; expected a non-zero perfect square"
        ))));
    }

    let degree = u32::try_from(coefficient_side - 1).map_err(|_| {
        Error::Asset(AssetError::Format(
            "PLY SH degree exceeds the u32 runtime ABI".into(),
        ))
    })?;
    if degree > MAX_PLY_SH_DEGREE {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY SH degree {degree} exceeds maximum supported degree {MAX_PLY_SH_DEGREE}"
        ))));
    }
    Ok(degree)
}

#[inline]
fn read_f32(bytes: &[u8], offset: usize) -> Result<f32> {
    let end = offset.checked_add(4).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "PLY vertex property offset overflow".into(),
        ))
    })?;
    let encoded = bytes.get(offset..end).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "PLY vertex property lies outside the declared vertex stride".into(),
        ))
    })?;
    let mut value = [0u8; 4];
    value.copy_from_slice(encoded);
    Ok(f32::from_le_bytes(value))
}

fn invalid_gaussian_data(error: impl std::fmt::Display) -> Error {
    Error::Asset(AssetError::InvalidData(error.to_string()))
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::mem::size_of;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct ReadExtent {
        inner: Cursor<Vec<u8>>,
        maximum_read_offset: Arc<AtomicU64>,
    }

    impl Read for ReadExtent {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buffer)?;
            self.maximum_read_offset
                .fetch_max(self.inner.position(), Ordering::Relaxed);
            Ok(count)
        }
    }

    impl Seek for ReadExtent {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(position)
        }
    }

    fn ply_header(vertex_count: usize, rest_property_count: usize) -> Vec<u8> {
        let mut header = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {vertex_count}\n\
             property float x\nproperty float y\nproperty float z\n\
             property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        );
        for index in 0..rest_property_count {
            let _ = writeln!(header, "property float f_rest_{index}");
        }
        header.push_str(
            "property float opacity\n\
             property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
             property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
             end_header\n",
        );
        header.into_bytes()
    }

    fn degree_zero_ply(vertex_count: usize) -> Vec<u8> {
        let mut bytes = ply_header(vertex_count, 0);
        for index in 0..vertex_count {
            for value in [
                index as f32,
                -2.0,
                3.0,
                1.0,
                2.0,
                3.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2.0,
                0.0,
                0.0,
                0.0,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    fn one_vertex_float_ply(properties: &[(&str, f32)]) -> Vec<u8> {
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
        for (name, _) in properties {
            let _ = writeln!(header, "property float {name}");
        }
        header.push_str("end_header\n");
        let mut bytes = header.into_bytes();
        for (_, value) in properties {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn zero_vertex_typed_ply(properties: &[(&str, &str)]) -> Vec<u8> {
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 0\n");
        for (scalar_type, name) in properties {
            let _ = writeln!(header, "property {scalar_type} {name}");
        }
        header.push_str("end_header\n");
        header.into_bytes()
    }

    fn required_typed_properties() -> Vec<(&'static str, &'static str)> {
        vec![
            ("float", "x"),
            ("float", "y"),
            ("float", "z"),
            ("float", "f_dc_0"),
            ("float", "f_dc_1"),
            ("float", "f_dc_2"),
            ("float", "opacity"),
            ("float", "scale_0"),
            ("float", "scale_1"),
            ("float", "scale_2"),
            ("float", "rot_0"),
            ("float", "rot_1"),
            ("float", "rot_2"),
            ("float", "rot_3"),
        ]
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid_f32_v1(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid_f32_v1(100.0) > 0.999);
        assert!(sigmoid_f32_v1(-100.0) < 0.001);
    }

    #[test]
    fn test_sh_degree() {
        assert_eq!(sh_degree_from_coeffs(1).unwrap(), 0);
        assert_eq!(sh_degree_from_coeffs(4).unwrap(), 1);
        assert_eq!(sh_degree_from_coeffs(9).unwrap(), 2);
        assert_eq!(sh_degree_from_coeffs(16).unwrap(), 3);
        assert!(sh_degree_from_coeffs(2).is_err());
        assert!(sh_degree_from_coeffs(25).is_err());
    }

    #[test]
    fn test_pack2x16float() {
        let packed = pack2x16float(1.0, -1.0);
        let lo = f16::from_bits((packed & 0xFFFF) as u16);
        let hi = f16::from_bits(((packed >> 16) & 0xFFFF) as u16);
        assert!((lo.to_f32() - 1.0).abs() < 0.01);
        assert!((hi.to_f32() + 1.0).abs() < 0.01);
    }

    #[test]
    fn empty_ply_has_zero_bounds() {
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(0))).unwrap();

        assert_eq!(asset.num_points(), 0);
        assert!(asset.pages().is_empty());
        assert_eq!(asset.aabb_min(), Vec3::ZERO);
        assert_eq!(asset.aabb_max(), Vec3::ZERO);
        assert_eq!(asset.center(), Vec3::ZERO);
    }

    #[test]
    fn degree_zero_ply_uses_compact_packed_page() {
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(1))).unwrap();

        assert_eq!(asset.num_points(), 1);
        assert_eq!(asset.sh_degree(), 0);
        assert_eq!(asset.pages().len(), 1);
        let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
            panic!("PLY did not produce MythPackedV1");
        };
        let expected = GaussianPackedV1Splat::try_from_components(
            [0.0, -2.0, 3.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            0.5,
        )
        .unwrap();
        assert_eq!(page.splats(), &[expected]);
        assert_eq!(page.sh_table().words_per_record(), 2);
        assert_eq!(page.sh_table().record_count(), 1);
        assert_eq!(
            page.sh_table().words(),
            &[
                pack2x16float(1.0, 2.0),
                u32::from(f16::from_f32(3.0).to_bits())
            ]
        );
        assert_eq!(asset.resident_source_bytes(), 32);
    }

    #[test]
    fn semantic_page_preserves_f32_values_before_runtime_quantization() {
        let scale_log = [0.123_456_79_f32, -0.234_567_9, 0.345_678_9];
        let sh = [0.123_456_79_f32, -0.234_567_9, 0.345_678_9];
        let raw_quaternion = [2.0_f32, 1.0, -0.5, 0.25];
        let opacity_logit = 0.234_567_9_f32;
        let properties = [
            ("x", 1.25),
            ("y", -2.5),
            ("z", 3.75),
            ("f_dc_0", sh[0]),
            ("f_dc_1", sh[1]),
            ("f_dc_2", sh[2]),
            ("opacity", opacity_logit),
            ("scale_0", scale_log[0]),
            ("scale_1", scale_log[1]),
            ("scale_2", scale_log[2]),
            ("rot_0", raw_quaternion[0]),
            ("rot_1", raw_quaternion[1]),
            ("rot_2", raw_quaternion[2]),
            ("rot_3", raw_quaternion[3]),
        ];
        let bytes = one_vertex_float_ply(&properties);
        let mut semantic_reader = GaussianPlyPageReader::new(Cursor::new(bytes.clone())).unwrap();
        let semantic = semantic_reader.next_semantic_page().unwrap().unwrap();

        let length = raw_quaternion
            .iter()
            .map(|component| component * component)
            .sum::<f32>()
            .sqrt();
        assert_eq!(semantic.profile().sh_degree(), 0);
        assert_eq!(semantic.first_source_ordinal(), 0);
        assert_eq!(semantic.source_ordinal(0), Some(0));
        assert_eq!(semantic.source_ordinal(1), None);
        assert_eq!(semantic.positions(), &[[1.25, -2.5, 3.75]]);
        assert_eq!(
            semantic.quaternions_wxyz(),
            &[raw_quaternion.map(|component| component / length)]
        );
        assert_eq!(
            semantic.scales(),
            &[scale_log.map(exp_f32_v1)],
            "semantic scales must remain activated f32 values"
        );
        assert_eq!(semantic.opacities(), &[sigmoid_f32_v1(opacity_logit)]);
        assert_eq!(semantic.sh_coefficients(), &sh);
        assert_eq!(semantic.splat_sh_coefficients(0), Some(sh.as_slice()));
        assert_eq!(semantic.aabb_min(), Vec3::new(1.25, -2.5, 3.75));
        assert_eq!(semantic.aabb_max(), Vec3::new(1.25, -2.5, 3.75));

        let mut runtime_reader = GaussianPlyPageReader::new(Cursor::new(bytes)).unwrap();
        let runtime = runtime_reader.next_page().unwrap().unwrap();
        let GaussianPageEncoding::MythPackedV1(runtime) = runtime.encoding() else {
            panic!("PLY did not produce MythPackedV1");
        };
        let packed_scale_x = f16::from_bits(runtime.splats()[0].words[4] as u16).to_f32();
        let packed_sh_r = f16::from_bits(runtime.sh_table().words()[0] as u16).to_f32();
        assert_ne!(packed_scale_x.to_bits(), semantic.scales()[0][0].to_bits());
        assert_ne!(
            packed_sh_r.to_bits(),
            semantic.sh_coefficients()[0].to_bits()
        );
    }

    #[test]
    fn raw_authoring_page_preserves_source_domain_and_semantic_identity() {
        let properties = [
            ("f_rest_8", 18.0),
            ("rot_2", -0.5),
            ("y", -2.0),
            ("f_dc_1", 2.0),
            ("scale_2", 0.5),
            ("f_rest_1", 11.0),
            ("opacity", -0.75),
            ("rot_0", 2.0),
            ("f_rest_6", 16.0),
            ("x", 4.0),
            ("scale_0", 0.125),
            ("f_dc_0", 1.0),
            ("f_rest_3", 13.0),
            ("rot_3", 0.25),
            ("f_rest_0", 10.0),
            ("z", 7.0),
            ("scale_1", -0.25),
            ("f_rest_5", 15.0),
            ("f_dc_2", 3.0),
            ("f_rest_2", 12.0),
            ("rot_1", 1.0),
            ("f_rest_7", 17.0),
            ("f_rest_4", 14.0),
        ];
        let bytes = one_vertex_float_ply(&properties);
        let mut raw_reader = GaussianPlyPageReader::new(Cursor::new(bytes.clone())).unwrap();
        let raw = raw_reader.next_raw_authoring_page().unwrap().unwrap();
        let mut semantic_reader = GaussianPlyPageReader::new(Cursor::new(bytes)).unwrap();
        let semantic = semantic_reader.next_semantic_page().unwrap().unwrap();

        let raw_quaternion = [2.0_f32, 1.0, -0.5, 0.25];
        let log_scale = [0.125_f32, -0.25, 0.5];
        let opacity_logit = -0.75_f32;
        let expected_sh = [
            1.0, 2.0, 3.0, 10.0, 13.0, 16.0, 11.0, 14.0, 17.0, 12.0, 15.0, 18.0,
        ];
        let quaternion_length = sqrt_f32_v1(
            raw_quaternion
                .iter()
                .map(|component| component * component)
                .sum(),
        );

        assert_eq!(raw.profile(), semantic.profile());
        assert_eq!(raw.first_source_ordinal(), semantic.first_source_ordinal());
        assert_eq!(raw.source_ordinal(0), semantic.source_ordinal(0));
        assert_eq!(raw.source_ordinal(1), semantic.source_ordinal(1));
        assert_eq!(raw.positions(), semantic.positions());
        assert_eq!(raw.raw_quaternions_wxyz(), &[raw_quaternion]);
        assert_eq!(
            semantic.quaternions_wxyz(),
            &[raw_quaternion.map(|component| component / quaternion_length)]
        );
        assert_ne!(
            raw.raw_quaternions_wxyz(),
            semantic.quaternions_wxyz(),
            "semantic quaternions must be normalized without changing the raw authoring view"
        );
        assert_eq!(raw.log_scales(), &[log_scale]);
        assert_eq!(semantic.scales(), &[log_scale.map(exp_f32_v1)]);
        assert_ne!(raw.log_scales(), semantic.scales());
        assert_eq!(raw.opacity_logits(), &[opacity_logit]);
        assert_eq!(semantic.opacities(), &[sigmoid_f32_v1(opacity_logit)]);
        assert_ne!(raw.opacity_logits(), semantic.opacities());

        // Both authoring and semantic views retain one canonical
        // coefficient-major RGB layout: DC first, then channel-first PLY
        // f_rest properties transposed by their numeric suffix.
        assert_eq!(raw.sh_coefficients(), expected_sh);
        assert_eq!(raw.sh_coefficients(), semantic.sh_coefficients());
        assert_eq!(
            raw.splat_sh_coefficients(0),
            semantic.splat_sh_coefficients(0)
        );
        assert_eq!(raw.aabb_min(), semantic.aabb_min());
        assert_eq!(raw.aabb_max(), semantic.aabb_max());
    }

    #[test]
    fn ply_is_split_into_default_sized_pages() {
        let vertex_count = DEFAULT_GAUSSIAN_PAGE_SPLATS + 1;
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(vertex_count))).unwrap();

        assert_eq!(asset.pages().len(), 2);
        assert_eq!(asset.pages()[0].point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(asset.pages()[1].point_count(), 1);
        assert_eq!(
            asset.pages()[1].point_offset(),
            DEFAULT_GAUSSIAN_PAGE_SPLATS as u64
        );
        assert_eq!(asset.aabb_min(), Vec3::new(0.0, -2.0, 3.0));
        assert_eq!(
            asset.aabb_max(),
            Vec3::new((vertex_count - 1) as f32, -2.0, 3.0)
        );
    }

    #[test]
    fn page_reader_exposes_profile_without_eagerly_reading_later_pages() {
        let vertex_count = DEFAULT_GAUSSIAN_PAGE_SPLATS * 2 + 1;
        let bytes = degree_zero_ply(vertex_count);
        let header_marker = b"end_header\n";
        let payload_start = bytes
            .windows(header_marker.len())
            .position(|window| window == header_marker)
            .unwrap()
            + header_marker.len();
        let vertex_stride = 14 * size_of::<f32>();
        let first_page_end = payload_start + DEFAULT_GAUSSIAN_PAGE_SPLATS * vertex_stride;
        let maximum_read_offset = Arc::new(AtomicU64::new(0));
        let reader = ReadExtent {
            inner: Cursor::new(bytes),
            maximum_read_offset: Arc::clone(&maximum_read_offset),
        };

        let mut source = GaussianPlyPageReader::new(reader).unwrap();
        let info = source.info();
        assert_eq!(info.vertex_count(), vertex_count);
        assert_eq!(info.page_count(), 3);
        assert_eq!(info.sh_degree(), 0);
        assert_eq!(
            info.source_basis(),
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL
        );
        assert_eq!(info.settings(), PLY_ASSET_SETTINGS);

        let page = source.next_page().unwrap().unwrap();
        assert_eq!(page.id(), GaussianPageId::new(0));
        assert_eq!(page.point_offset(), 0);
        assert_eq!(page.point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(
            maximum_read_offset.load(Ordering::Relaxed),
            first_page_end as u64
        );
    }

    #[test]
    fn page_reader_preserves_late_io_errors_as_terminal() {
        let mut bytes = degree_zero_ply(DEFAULT_GAUSSIAN_PAGE_SPLATS + 1);
        bytes.truncate(bytes.len() - size_of::<f32>());
        let mut source = GaussianPlyPageReader::new(Cursor::new(bytes)).unwrap();

        assert_eq!(
            source.next_page().unwrap().unwrap().point_count(),
            DEFAULT_GAUSSIAN_PAGE_SPLATS
        );
        let error = source.next_page().unwrap_err();
        assert!(matches!(
            error,
            Error::Asset(AssetError::Io(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof
        ));
        assert!(source.next_page().unwrap().is_none());
    }

    #[test]
    fn rejects_sh_degree_above_ply_contract() {
        let degree_four = ply_header(0, 3 * (25 - 1));
        let error = load_gaussian_ply(Cursor::new(degree_four)).unwrap_err();
        assert!(error.to_string().contains("PLY SH degree 4"));
        assert!(error.to_string().contains("supported degree 3"));
    }

    #[test]
    fn rejects_eof_before_end_header() {
        let bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\n";
        assert!(load_gaussian_ply(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn rejects_oversized_header() {
        let mut bytes = b"ply\nformat binary_little_endian 1.0\n".to_vec();
        bytes.extend(std::iter::repeat_n(b' ', MAX_PLY_HEADER_BYTES));
        assert!(load_gaussian_ply(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn reordered_required_and_sh_properties_use_their_actual_offsets() {
        let properties = [
            ("f_rest_8", 18.0),
            ("rot_2", 0.0),
            ("y", -2.0),
            ("f_dc_1", 2.0),
            ("scale_2", 0.0),
            ("f_rest_1", 11.0),
            ("opacity", 0.0),
            ("rot_0", 1.0),
            ("f_rest_6", 16.0),
            ("x", 4.0),
            ("scale_0", 0.0),
            ("f_dc_0", 1.0),
            ("f_rest_3", 13.0),
            ("rot_3", 0.0),
            ("f_rest_0", 10.0),
            ("z", 7.0),
            ("scale_1", 0.0),
            ("f_rest_5", 15.0),
            ("f_dc_2", 3.0),
            ("f_rest_2", 12.0),
            ("rot_1", 0.0),
            ("f_rest_7", 17.0),
            ("f_rest_4", 14.0),
        ];
        let asset = load_gaussian_ply(Cursor::new(one_vertex_float_ply(&properties))).unwrap();

        assert_eq!(asset.sh_degree(), 1);
        let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
            panic!("PLY did not produce MythPackedV1");
        };
        let expected_splat = GaussianPackedV1Splat::try_from_components(
            [4.0, -2.0, 7.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            0.5,
        )
        .unwrap();
        assert_eq!(page.splats(), &[expected_splat]);

        // PLY higher-order SH is channel-first. Numeric property suffixes,
        // rather than declaration order, define the coefficient mapping.
        let coefficient_order = [
            1.0, 2.0, 3.0, 10.0, 13.0, 16.0, 11.0, 14.0, 17.0, 12.0, 15.0, 18.0,
        ];
        let expected_words: Vec<u32> = coefficient_order
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[first, second]| pack2x16float(first, second))
            .collect();
        assert_eq!(page.sh_table().words(), expected_words);
    }

    #[test]
    fn rejects_gapped_or_duplicate_sh_properties() {
        let mut gapped = required_typed_properties();
        gapped.extend([
            ("float", "f_rest_0"),
            ("float", "f_rest_2"),
            ("float", "f_rest_3"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&gapped))).is_err());

        let mut duplicate = required_typed_properties();
        duplicate.extend([
            ("float", "f_rest_0"),
            ("float", "f_rest_0"),
            ("float", "f_rest_1"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&duplicate))).is_err());
    }

    #[test]
    fn rejects_non_float_required_or_sh_properties() {
        let mut wrong_required = required_typed_properties();
        wrong_required[0] = ("double", "x");
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&wrong_required))).is_err());

        let mut wrong_sh = required_typed_properties();
        wrong_sh.extend([
            ("float", "f_rest_0"),
            ("int", "f_rest_1"),
            ("float", "f_rest_2"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&wrong_sh))).is_err());
    }

    #[test]
    fn rejects_unknown_vertex_scalar_type() {
        let mut properties = required_typed_properties();
        properties.push(("half", "vendor_data"));
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&properties))).is_err());
    }

    #[test]
    fn rejects_payload_elements_before_vertex() {
        let mut bytes = String::from(
            "ply\nformat binary_little_endian 1.0\n\
             element metadata 1\nproperty float value\n\
             element vertex 0\n",
        );
        for (scalar_type, name) in required_typed_properties() {
            let _ = writeln!(bytes, "property {scalar_type} {name}");
        }
        bytes.push_str("end_header\n");

        let error = load_gaussian_ply(Cursor::new(bytes.into_bytes())).unwrap_err();
        assert!(error.to_string().contains("pre-vertex payload"));
    }
}
