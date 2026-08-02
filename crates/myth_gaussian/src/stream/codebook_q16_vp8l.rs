//! Exact VP8L resource envelope for canonical Codebook-Q16 Pages.
//!
//! This module owns the MGS byte contract around VP8L, but deliberately does
//! not depend on a WebP implementation. Authoring code supplies one simple
//! VP8L RIFF per planned RGBA plane; runtime code decodes those streams and
//! supplies the resulting RGBA bytes for exact reconstruction of the
//! canonical [`super::codebook_q16`] Page payload.

use super::codebook_q16::{
    GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES, GaussianCodebookQ16Record,
    encode_gaussian_codebook_q16_page, gaussian_codebook_q16_page_bytes,
    parse_gaussian_codebook_q16_page,
};
use std::error::Error;
use std::fmt;

/// Fixed eight-byte magic of a `codebook-q16-vp8l-v1` Resource envelope.
pub const GAUSSIAN_CODEBOOK_Q16_VP8L_MAGIC_V1: [u8; 8] = *b"MGSQVP8L";
/// Fixed envelope version encoded at byte offset 8.
pub const GAUSSIAN_CODEBOOK_Q16_VP8L_VERSION_V1: u16 = 1;
/// Fixed metadata bytes before the copied 48-byte Codebook-Q16 bounds.
pub const GAUSSIAN_CODEBOOK_Q16_VP8L_PREFIX_BYTES_V1: usize = 40;
/// Complete header bytes before the first VP8L RIFF.
pub const GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1: usize =
    GAUSSIAN_CODEBOOK_Q16_VP8L_PREFIX_BYTES_V1
        + GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize;
/// Largest VP8L dimension required by one legal 65,536-splat MGS Page.
pub const GAUSSIAN_CODEBOOK_Q16_VP8L_MAX_DIMENSION_V1: u32 = 256;

const MIN_SIMPLE_VP8L_RIFF_BYTES: usize = 26;

/// Stable category for the specialized ResourceEncoding byte contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianCodebookQ16Vp8lErrorCode {
    LimitExceeded,
    LengthMismatch,
    InvalidHeader,
    InvalidVp8l,
    InvalidPlane,
    AllocationFailed,
    CodebookQ16,
}

impl GaussianCodebookQ16Vp8lErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LimitExceeded => "limit-exceeded",
            Self::LengthMismatch => "length-mismatch",
            Self::InvalidHeader => "invalid-header",
            Self::InvalidVp8l => "invalid-vp8l",
            Self::InvalidPlane => "invalid-plane",
            Self::AllocationFailed => "allocation-failed",
            Self::CodebookQ16 => "codebook-q16",
        }
    }
}

/// Structured error from VP8L Resource planning, parsing, or reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16Vp8lError {
    code: GaussianCodebookQ16Vp8lErrorCode,
    field: String,
    message: String,
}

impl GaussianCodebookQ16Vp8lError {
    fn new(
        code: GaussianCodebookQ16Vp8lErrorCode,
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
    pub const fn code(&self) -> GaussianCodebookQ16Vp8lErrorCode {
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

impl fmt::Display for GaussianCodebookQ16Vp8lError {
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

impl Error for GaussianCodebookQ16Vp8lError {}

/// Canonical RGBA plane order inside a Codebook-Q16 VP8L Resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GaussianCodebookQ16Vp8lPlaneKind {
    PositionLow,
    PositionHigh,
    Scales,
    Quaternions,
    Sh0,
    ShLabels,
}

impl GaussianCodebookQ16Vp8lPlaneKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PositionLow => "position-low",
            Self::PositionHigh => "position-high",
            Self::Scales => "scales",
            Self::Quaternions => "quaternions",
            Self::Sh0 => "sh0",
            Self::ShLabels => "sh-labels",
        }
    }

    #[must_use]
    pub const fn for_sh_degree(sh_degree: u8) -> &'static [Self] {
        const SH0: &[GaussianCodebookQ16Vp8lPlaneKind] = &[
            GaussianCodebookQ16Vp8lPlaneKind::PositionLow,
            GaussianCodebookQ16Vp8lPlaneKind::PositionHigh,
            GaussianCodebookQ16Vp8lPlaneKind::Scales,
            GaussianCodebookQ16Vp8lPlaneKind::Quaternions,
            GaussianCodebookQ16Vp8lPlaneKind::Sh0,
        ];
        const SH_N: &[GaussianCodebookQ16Vp8lPlaneKind] = &[
            GaussianCodebookQ16Vp8lPlaneKind::PositionLow,
            GaussianCodebookQ16Vp8lPlaneKind::PositionHigh,
            GaussianCodebookQ16Vp8lPlaneKind::Scales,
            GaussianCodebookQ16Vp8lPlaneKind::Quaternions,
            GaussianCodebookQ16Vp8lPlaneKind::Sh0,
            GaussianCodebookQ16Vp8lPlaneKind::ShLabels,
        ];
        if sh_degree == 0 { SH0 } else { SH_N }
    }
}

/// One authoring plane whose effective texels are exact quantized codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16Vp8lPlane {
    kind: GaussianCodebookQ16Vp8lPlaneKind,
    side: u32,
    rgba: Vec<u8>,
}

impl GaussianCodebookQ16Vp8lPlane {
    #[must_use]
    pub const fn kind(&self) -> GaussianCodebookQ16Vp8lPlaneKind {
        self.kind
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
}

/// Fully validated authoring plan prior to VP8L compression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16Vp8lPlan {
    canonical_byte_length: u64,
    splat_count: u32,
    side: u32,
    sh_degree: u8,
    position_bounds: [u8; GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize],
    planes: Vec<GaussianCodebookQ16Vp8lPlane>,
}

impl GaussianCodebookQ16Vp8lPlan {
    #[must_use]
    pub const fn canonical_byte_length(&self) -> u64 {
        self.canonical_byte_length
    }

    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.splat_count
    }

    #[must_use]
    pub const fn side(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub const fn sh_degree(&self) -> u8 {
        self.sh_degree
    }

    #[must_use]
    pub fn planes(&self) -> &[GaussianCodebookQ16Vp8lPlane] {
        &self.planes
    }
}

/// One validated simple VP8L RIFF borrowed from a Resource envelope.
#[derive(Clone, Debug)]
pub struct GaussianCodebookQ16Vp8lStreamView<'a> {
    kind: GaussianCodebookQ16Vp8lPlaneKind,
    side: u32,
    bytes: &'a [u8],
}

impl GaussianCodebookQ16Vp8lStreamView<'_> {
    #[must_use]
    pub const fn kind(&self) -> GaussianCodebookQ16Vp8lPlaneKind {
        self.kind
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub const fn bytes(&self) -> &[u8] {
        self.bytes
    }
}

/// Strictly parsed Codebook-Q16 VP8L Resource envelope.
#[derive(Clone, Debug)]
pub struct GaussianCodebookQ16Vp8lResourceView<'a> {
    canonical_byte_length: u64,
    splat_count: u32,
    side: u32,
    sh_degree: u8,
    position_bounds: &'a [u8],
    streams: Vec<GaussianCodebookQ16Vp8lStreamView<'a>>,
}

impl GaussianCodebookQ16Vp8lResourceView<'_> {
    #[must_use]
    pub const fn canonical_byte_length(&self) -> u64 {
        self.canonical_byte_length
    }

    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.splat_count
    }

    #[must_use]
    pub const fn side(&self) -> u32 {
        self.side
    }

    #[must_use]
    pub const fn sh_degree(&self) -> u8 {
        self.sh_degree
    }

    #[must_use]
    pub fn streams(&self) -> &[GaussianCodebookQ16Vp8lStreamView<'_>] {
        &self.streams
    }
}

/// Converts one canonical Codebook-Q16 Page into exact, square RGBA planes.
///
/// Padding texels are `[0, 0, 0, 0]`. Every effective texel has nonzero alpha
/// so a conforming lossless WebP encoder cannot discard meaningful hidden RGB.
pub fn plan_gaussian_codebook_q16_vp8l_resource(
    canonical_page: &[u8],
    splat_count: u32,
    sh_degree: u8,
) -> Result<GaussianCodebookQ16Vp8lPlan, GaussianCodebookQ16Vp8lError> {
    let canonical_byte_length = gaussian_codebook_q16_page_bytes(splat_count, sh_degree)
        .ok_or_else(|| limit("page", "invalid Codebook-Q16 Page count or SH degree"))?;
    if canonical_page.len() as u64 != canonical_byte_length {
        return Err(length(
            "page",
            format!(
                "canonical Page has {} bytes; expected {canonical_byte_length}",
                canonical_page.len()
            ),
        ));
    }
    let page = parse_gaussian_codebook_q16_page(canonical_page, splat_count, sh_degree)
        .map_err(|error| codebook("page", &error))?;
    let records = page
        .decode_records()
        .map_err(|error| codebook("page", &error))?;
    let side = ceil_sqrt(u64::from(splat_count))?;
    if side > GAUSSIAN_CODEBOOK_Q16_VP8L_MAX_DIMENSION_V1 {
        return Err(limit(
            "side",
            format!(
                "square side {side} exceeds \
                 {GAUSSIAN_CODEBOOK_Q16_VP8L_MAX_DIMENSION_V1}"
            ),
        ));
    }
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(GaussianCodebookQ16Vp8lPlaneKind::for_sh_degree(sh_degree).len())
        .map_err(|error| allocation("planes", &error))?;
    for &kind in GaussianCodebookQ16Vp8lPlaneKind::for_sh_degree(sh_degree) {
        planes.push(GaussianCodebookQ16Vp8lPlane {
            kind,
            side,
            rgba: build_plane(&records, kind, side)?,
        });
    }
    let position_bounds = canonical_page[..GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize]
        .try_into()
        .expect("validated Codebook-Q16 Page contains its fixed bounds");
    Ok(GaussianCodebookQ16Vp8lPlan {
        canonical_byte_length,
        splat_count,
        side,
        sh_degree,
        position_bounds,
        planes,
    })
}

/// Wraps one simple VP8L RIFF per planned plane in the canonical envelope.
///
/// Stream ordering is inherited from `plan.planes()`. Each stream must contain
/// exactly one `VP8L` RIFF chunk with canonical zero padding and dimensions
/// matching the plan.
pub fn finish_gaussian_codebook_q16_vp8l_resource(
    plan: &GaussianCodebookQ16Vp8lPlan,
    vp8l_streams: &[Vec<u8>],
) -> Result<Vec<u8>, GaussianCodebookQ16Vp8lError> {
    if vp8l_streams.len() != plan.planes.len() {
        return Err(length(
            "streams",
            format!(
                "received {} VP8L streams; expected {}",
                vp8l_streams.len(),
                plan.planes.len()
            ),
        ));
    }
    let stream_bytes = vp8l_streams.iter().try_fold(0_usize, |total, stream| {
        total
            .checked_add(stream.len())
            .ok_or_else(|| limit("streams", "combined VP8L length overflows usize"))
    })?;
    let resource_bytes = GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1
        .checked_add(stream_bytes)
        .ok_or_else(|| limit("resource", "Resource length overflows usize"))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(resource_bytes)
        .map_err(|error| allocation("resource", &error))?;
    output.extend_from_slice(&GAUSSIAN_CODEBOOK_Q16_VP8L_MAGIC_V1);
    output.extend_from_slice(&GAUSSIAN_CODEBOOK_Q16_VP8L_VERSION_V1.to_le_bytes());
    output.extend_from_slice(&(GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1 as u16).to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&plan.canonical_byte_length.to_le_bytes());
    output.extend_from_slice(&plan.splat_count.to_le_bytes());
    output.extend_from_slice(&plan.side.to_le_bytes());
    output.push(plan.sh_degree);
    output.push(
        u8::try_from(plan.planes.len()).expect("Codebook-Q16 VP8L plane count is at most six"),
    );
    output.extend_from_slice(&0_u16.to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&plan.position_bounds);
    debug_assert_eq!(output.len(), GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1);
    for (index, stream) in vp8l_streams.iter().enumerate() {
        validate_simple_vp8l(stream, plan.side, &format!("streams/{index}"))?;
        output.extend_from_slice(stream);
    }
    debug_assert_eq!(output.len(), resource_bytes);
    Ok(output)
}

/// Parses and cross-checks a complete one-Page VP8L Resource envelope.
///
/// The expected values come from the validated manifest binding. This makes
/// envelope metadata an independently checked allocation bound rather than a
/// second source of truth.
pub fn parse_gaussian_codebook_q16_vp8l_resource(
    bytes: &[u8],
    expected_canonical_byte_length: u64,
    expected_splat_count: u32,
    expected_sh_degree: u8,
) -> Result<GaussianCodebookQ16Vp8lResourceView<'_>, GaussianCodebookQ16Vp8lError> {
    if bytes.len() < GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1 {
        return Err(length(
            "resource",
            format!(
                "Resource has {} bytes; fixed header requires {}",
                bytes.len(),
                GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1
            ),
        ));
    }
    if bytes[..8] != GAUSSIAN_CODEBOOK_Q16_VP8L_MAGIC_V1 {
        return Err(header("magic", "Resource magic is not MGSQVP8L"));
    }
    let version = read_u16(bytes, 8);
    if version != GAUSSIAN_CODEBOOK_Q16_VP8L_VERSION_V1 {
        return Err(header(
            "version",
            format!(
                "Resource version is {version}; expected \
                 {GAUSSIAN_CODEBOOK_Q16_VP8L_VERSION_V1}"
            ),
        ));
    }
    let header_bytes = usize::from(read_u16(bytes, 10));
    if header_bytes != GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1 {
        return Err(header(
            "headerLength",
            format!(
                "header length is {header_bytes}; expected \
                 {GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1}"
            ),
        ));
    }
    if read_u32(bytes, 12) != 0 {
        return Err(header("flags", "version 1 flags must be zero"));
    }
    let canonical_byte_length = read_u64(bytes, 16);
    if canonical_byte_length != expected_canonical_byte_length {
        return Err(length(
            "canonicalLength",
            format!(
                "envelope declares {canonical_byte_length} bytes; manifest declares \
                 {expected_canonical_byte_length}"
            ),
        ));
    }
    let splat_count = read_u32(bytes, 24);
    if splat_count != expected_splat_count {
        return Err(header(
            "splatCount",
            format!("envelope declares {splat_count} splats; Page declares {expected_splat_count}"),
        ));
    }
    let sh_degree = bytes[32];
    if sh_degree != expected_sh_degree {
        return Err(header(
            "shDegree",
            format!("envelope declares degree {sh_degree}; profile declares {expected_sh_degree}"),
        ));
    }
    let derived_canonical = gaussian_codebook_q16_page_bytes(splat_count, sh_degree)
        .ok_or_else(|| header("canonicalLength", "invalid Page count or SH degree"))?;
    if derived_canonical != canonical_byte_length {
        return Err(length(
            "canonicalLength",
            format!(
                "envelope declares {canonical_byte_length} bytes; Page metadata derives \
                 {derived_canonical}"
            ),
        ));
    }
    let side = read_u32(bytes, 28);
    let expected_side = ceil_sqrt(u64::from(splat_count))?;
    if side != expected_side || side > GAUSSIAN_CODEBOOK_Q16_VP8L_MAX_DIMENSION_V1 {
        return Err(header(
            "side",
            format!("square side is {side}; expected {expected_side}"),
        ));
    }
    let kinds = GaussianCodebookQ16Vp8lPlaneKind::for_sh_degree(sh_degree);
    let plane_count = usize::from(bytes[33]);
    if plane_count != kinds.len() {
        return Err(header(
            "planeCount",
            format!(
                "envelope declares {plane_count} planes; degree {sh_degree} requires {}",
                kinds.len()
            ),
        ));
    }
    if read_u16(bytes, 34) != 0 || read_u32(bytes, 36) != 0 {
        return Err(header("reserved", "version 1 reserved fields must be zero"));
    }
    let position_bounds = &bytes
        [GAUSSIAN_CODEBOOK_Q16_VP8L_PREFIX_BYTES_V1..GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1];
    let mut streams = Vec::new();
    streams
        .try_reserve_exact(plane_count)
        .map_err(|error| allocation("streams", &error))?;
    let mut offset = GAUSSIAN_CODEBOOK_Q16_VP8L_HEADER_BYTES_V1;
    for (index, &kind) in kinds.iter().enumerate() {
        let remaining = bytes
            .get(offset..)
            .ok_or_else(|| length("streams", "VP8L stream offset exceeds Resource"))?;
        let stream_length = simple_riff_length(remaining, &format!("streams/{index}"))?;
        let end = offset
            .checked_add(stream_length)
            .ok_or_else(|| limit("streams", "VP8L stream range overflows usize"))?;
        let stream = &bytes[offset..end];
        validate_simple_vp8l(stream, side, &format!("streams/{index}"))?;
        streams.push(GaussianCodebookQ16Vp8lStreamView {
            kind,
            side,
            bytes: stream,
        });
        offset = end;
    }
    if offset != bytes.len() {
        return Err(length(
            "resource",
            format!(
                "parsed {offset} bytes through the final VP8L stream; Resource has {}",
                bytes.len()
            ),
        ));
    }
    Ok(GaussianCodebookQ16Vp8lResourceView {
        canonical_byte_length,
        splat_count,
        side,
        sh_degree,
        position_bounds,
        streams,
    })
}

/// Reconstructs the canonical Codebook-Q16 Page from decoded RGBA planes.
///
/// Plane order must match `view.streams()`. Effective texels are validated
/// strictly; padding RGB is ignored only when its decoded alpha remains zero.
pub fn reconstruct_gaussian_codebook_q16_vp8l_resource(
    view: &GaussianCodebookQ16Vp8lResourceView<'_>,
    decoded_rgba_planes: &[Vec<u8>],
) -> Result<Vec<u8>, GaussianCodebookQ16Vp8lError> {
    if decoded_rgba_planes.len() != view.streams.len() {
        return Err(length(
            "planes",
            format!(
                "received {} decoded planes; expected {}",
                decoded_rgba_planes.len(),
                view.streams.len()
            ),
        ));
    }
    let plane_bytes = rgba_size(view.side)?;
    let effective_bytes = usize::try_from(view.splat_count)
        .ok()
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| limit("planes", "effective RGBA length overflows usize"))?;
    for (index, rgba) in decoded_rgba_planes.iter().enumerate() {
        if rgba.len() != plane_bytes {
            return Err(length(
                format!("planes/{index}"),
                format!(
                    "decoded plane has {} bytes; {}x{} RGBA requires {plane_bytes}",
                    rgba.len(),
                    view.side,
                    view.side
                ),
            ));
        }
        if !rgba[effective_bytes..]
            .chunks_exact(4)
            .all(|pixel| pixel[3] == 0)
        {
            return Err(plane(
                format!("planes/{index}/padding"),
                "padding texels must decode with zero alpha",
            ));
        }
    }
    let records = reconstruct_records(
        &view.streams,
        decoded_rgba_planes,
        usize::try_from(view.splat_count)
            .map_err(|_| limit("splatCount", "splat count exceeds usize"))?,
        view.sh_degree,
    )?;
    let mut position_log_min = [0_f64; 3];
    let mut position_log_max = [0_f64; 3];
    for axis in 0..3 {
        position_log_min[axis] = read_f64(view.position_bounds, axis * 8);
        position_log_max[axis] = read_f64(view.position_bounds, 24 + axis * 8);
    }
    let canonical = encode_gaussian_codebook_q16_page(
        view.sh_degree,
        position_log_min,
        position_log_max,
        &records,
    )
    .map_err(|error| codebook("canonicalPage", &error))?;
    if canonical.len() as u64 != view.canonical_byte_length {
        return Err(length(
            "canonicalPage",
            format!(
                "reconstructed {} bytes; envelope requires {}",
                canonical.len(),
                view.canonical_byte_length
            ),
        ));
    }
    parse_gaussian_codebook_q16_page(&canonical, view.splat_count, view.sh_degree)
        .map_err(|error| codebook("canonicalPage", &error))?;
    Ok(canonical)
}

fn build_plane(
    records: &[GaussianCodebookQ16Record],
    kind: GaussianCodebookQ16Vp8lPlaneKind,
    side: u32,
) -> Result<Vec<u8>, GaussianCodebookQ16Vp8lError> {
    let byte_length = rgba_size(side)?;
    let pixel_count = usize::try_from(u64::from(side) * u64::from(side))
        .map_err(|_| limit("plane", "pixel count exceeds usize"))?;
    if records.len() > pixel_count {
        return Err(limit("plane", "plane dimensions cannot hold all records"));
    }
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(byte_length)
        .map_err(|error| allocation("plane", &error))?;
    rgba.resize(byte_length, 0);
    for (record, pixel) in records.iter().copied().zip(rgba.chunks_exact_mut(4)) {
        let value = match kind {
            GaussianCodebookQ16Vp8lPlaneKind::PositionLow => {
                let position = record.position_codes();
                let (opacity_low, _) = encode_opacity_alpha_digits(record.opacity_code());
                [
                    position[0] as u8,
                    position[1] as u8,
                    position[2] as u8,
                    opacity_low,
                ]
            }
            GaussianCodebookQ16Vp8lPlaneKind::PositionHigh => {
                let position = record.position_codes();
                let (_, opacity_high) = encode_opacity_alpha_digits(record.opacity_code());
                [
                    (position[0] >> 8) as u8,
                    (position[1] >> 8) as u8,
                    (position[2] >> 8) as u8,
                    opacity_high,
                ]
            }
            GaussianCodebookQ16Vp8lPlaneKind::Scales => {
                let scale = record.scale_codes();
                [scale[0], scale[1], scale[2], 255]
            }
            GaussianCodebookQ16Vp8lPlaneKind::Quaternions => {
                let quaternion = record.quaternion_codes();
                [
                    quaternion[0],
                    quaternion[1],
                    quaternion[2],
                    252 + record.quaternion_selector(),
                ]
            }
            GaussianCodebookQ16Vp8lPlaneKind::Sh0 => {
                let sh0 = record.sh0_codes();
                [sh0[0], sh0[1], sh0[2], 255]
            }
            GaussianCodebookQ16Vp8lPlaneKind::ShLabels => {
                let label = record.sh_label().ok_or_else(|| {
                    plane("plane", "SH-label plane requires records with SH labels")
                })?;
                [label as u8, (label >> 8) as u8, 0, 255]
            }
        };
        pixel.copy_from_slice(&value);
    }
    Ok(rgba)
}

fn reconstruct_records(
    streams: &[GaussianCodebookQ16Vp8lStreamView<'_>],
    planes: &[Vec<u8>],
    record_count: usize,
    sh_degree: u8,
) -> Result<Vec<GaussianCodebookQ16Record>, GaussianCodebookQ16Vp8lError> {
    let find = |kind| {
        streams
            .iter()
            .zip(planes)
            .find_map(|(stream, plane)| (stream.kind == kind).then_some(plane.as_slice()))
            .ok_or_else(|| plane("planes", format!("{} plane is absent", kind.as_str())))
    };
    let position_low = find(GaussianCodebookQ16Vp8lPlaneKind::PositionLow)?;
    let position_high = find(GaussianCodebookQ16Vp8lPlaneKind::PositionHigh)?;
    let scales = find(GaussianCodebookQ16Vp8lPlaneKind::Scales)?;
    let quaternions = find(GaussianCodebookQ16Vp8lPlaneKind::Quaternions)?;
    let sh0 = find(GaussianCodebookQ16Vp8lPlaneKind::Sh0)?;
    let labels = if sh_degree == 0 {
        None
    } else {
        Some(find(GaussianCodebookQ16Vp8lPlaneKind::ShLabels)?)
    };
    let mut records = Vec::new();
    records
        .try_reserve_exact(record_count)
        .map_err(|error| allocation("records", &error))?;
    for index in 0..record_count {
        let start = index
            .checked_mul(4)
            .ok_or_else(|| limit("planes", "plane byte offset overflows usize"))?;
        let low = &position_low[start..start + 4];
        let high = &position_high[start..start + 4];
        let scale = &scales[start..start + 4];
        let quaternion = &quaternions[start..start + 4];
        if !(252..=255).contains(&quaternion[3]) {
            return Err(plane(
                format!("planes/quaternions/{index}/alpha"),
                "quaternion selector alpha must be in 252..=255",
            ));
        }
        if scale[3] != 255 {
            return Err(plane(
                format!("planes/scales/{index}/alpha"),
                "effective scale alpha must be 255",
            ));
        }
        let sh0_pixel = &sh0[start..start + 4];
        if sh0_pixel[3] != 255 {
            return Err(plane(
                format!("planes/sh0/{index}/alpha"),
                "effective SH0 alpha must be 255",
            ));
        }
        let opacity = decode_opacity_alpha_digits(low[3], high[3], index)?;
        let label = labels
            .map(|bytes| {
                let pixel = &bytes[start..start + 4];
                if pixel[2] != 0 || pixel[3] != 255 {
                    return Err(plane(
                        format!("planes/sh-labels/{index}"),
                        "effective SH-label B/A channels must be 0/255",
                    ));
                }
                Ok(u16::from(pixel[0]) | u16::from(pixel[1]) << 8)
            })
            .transpose()?;
        records.push(
            GaussianCodebookQ16Record::new(
                [
                    u16::from(low[0]) | u16::from(high[0]) << 8,
                    u16::from(low[1]) | u16::from(high[1]) << 8,
                    u16::from(low[2]) | u16::from(high[2]) << 8,
                ],
                [scale[0], scale[1], scale[2]],
                [quaternion[0], quaternion[1], quaternion[2]],
                quaternion[3] - 252,
                [sh0_pixel[0], sh0_pixel[1], sh0_pixel[2]],
                opacity,
                label,
            )
            .map_err(|error| codebook(format!("records/{index}"), &error))?,
        );
    }
    Ok(records)
}

fn validate_simple_vp8l(
    bytes: &[u8],
    expected_side: u32,
    field: &str,
) -> Result<(), GaussianCodebookQ16Vp8lError> {
    if bytes.len() < MIN_SIMPLE_VP8L_RIFF_BYTES
        || &bytes[..4] != b"RIFF"
        || &bytes[8..12] != b"WEBP"
    {
        return Err(vp8l(field, "stream is not a simple RIFF/WEBP VP8L image"));
    }
    let declared_riff = u64::from(read_u32(bytes, 4)) + 8;
    if declared_riff != bytes.len() as u64 {
        return Err(vp8l(
            field,
            format!(
                "RIFF declares {declared_riff} bytes; stream contains {}",
                bytes.len()
            ),
        ));
    }
    if &bytes[12..16] != b"VP8L" {
        return Err(vp8l(field, "stream must contain exactly one VP8L chunk"));
    }
    let chunk_length = usize::try_from(read_u32(bytes, 16))
        .map_err(|_| limit(field, "VP8L chunk length exceeds usize"))?;
    if chunk_length < 5 {
        return Err(vp8l(
            field,
            "VP8L payload is shorter than its five-byte header",
        ));
    }
    let padded_chunk = chunk_length
        .checked_add(chunk_length & 1)
        .ok_or_else(|| limit(field, "VP8L padded chunk length overflows usize"))?;
    let expected_stream_length = 20_usize
        .checked_add(padded_chunk)
        .ok_or_else(|| limit(field, "VP8L stream length overflows usize"))?;
    if expected_stream_length != bytes.len() {
        return Err(vp8l(
            field,
            "stream must contain exactly one VP8L chunk and no trailing bytes",
        ));
    }
    if chunk_length & 1 != 0 && bytes[20 + chunk_length] != 0 {
        return Err(vp8l(field, "VP8L RIFF padding byte must be zero"));
    }
    let payload = &bytes[20..20 + chunk_length];
    if payload[0] != 0x2f {
        return Err(vp8l(field, "VP8L signature byte must be 0x2f"));
    }
    let bits = u32::from_le_bytes(payload[1..5].try_into().expect("four-byte VP8L header"));
    let width = (bits & 0x3fff) + 1;
    let height = ((bits >> 14) & 0x3fff) + 1;
    let version = bits >> 29;
    if version != 0 {
        return Err(vp8l(field, "VP8L header version must be zero"));
    }
    if width != expected_side || height != expected_side {
        return Err(vp8l(
            field,
            format!(
                "VP8L dimensions are {width}x{height}; expected {expected_side}x{expected_side}"
            ),
        ));
    }
    Ok(())
}

fn simple_riff_length(bytes: &[u8], field: &str) -> Result<usize, GaussianCodebookQ16Vp8lError> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err(vp8l(field, "missing RIFF/WEBP stream header"));
    }
    let length = usize::try_from(read_u32(bytes, 4))
        .ok()
        .and_then(|length| length.checked_add(8))
        .ok_or_else(|| limit(field, "RIFF length overflows usize"))?;
    if length > bytes.len() {
        return Err(length_error(
            field,
            format!("RIFF declares {length} bytes; only {} remain", bytes.len()),
        ));
    }
    Ok(length)
}

const fn encode_opacity_alpha_digits(opacity: u8) -> (u8, u8) {
    let opacity = opacity as u16;
    ((opacity % 255 + 1) as u8, (opacity / 255 + 1) as u8)
}

fn decode_opacity_alpha_digits(
    low: u8,
    high: u8,
    index: usize,
) -> Result<u8, GaussianCodebookQ16Vp8lError> {
    if low == 0 || !(1..=2).contains(&high) {
        return Err(plane(
            format!("planes/position/{index}/alpha"),
            "opacity alpha digits are outside their canonical nonzero ranges",
        ));
    }
    let value = u16::from(low - 1) + 255 * u16::from(high - 1);
    u8::try_from(value).map_err(|_| {
        plane(
            format!("planes/position/{index}/alpha"),
            "opacity alpha digits exceed u8",
        )
    })
}

fn ceil_sqrt(value: u64) -> Result<u32, GaussianCodebookQ16Vp8lError> {
    if value == 0 {
        return Err(limit("splatCount", "splat count must be nonzero"));
    }
    let mut low = 1_u64;
    let mut high = value.min(u64::from(GAUSSIAN_CODEBOOK_Q16_VP8L_MAX_DIMENSION_V1));
    while low < high {
        let middle = low + (high - low) / 2;
        if middle.saturating_mul(middle) >= value {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    if low.saturating_mul(low) < value {
        return Err(limit(
            "splatCount",
            "square VP8L side exceeds version 1 limit",
        ));
    }
    u32::try_from(low).map_err(|_| limit("side", "square side exceeds u32"))
}

fn rgba_size(side: u32) -> Result<usize, GaussianCodebookQ16Vp8lError> {
    u64::from(side)
        .checked_mul(u64::from(side))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| limit("plane", "RGBA byte length overflows usize"))
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked header"),
    )
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked header"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked header"),
    )
}

fn read_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

fn limit(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::LimitExceeded,
        field,
        message,
    )
}

fn length(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16Vp8lError {
    length_error(field, message)
}

fn length_error(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::LengthMismatch,
        field,
        message,
    )
}

fn header(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::InvalidHeader,
        field,
        message,
    )
}

fn vp8l(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::InvalidVp8l,
        field,
        message,
    )
}

fn plane(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::InvalidPlane,
        field,
        message,
    )
}

fn allocation(field: impl Into<String>, error: &impl fmt::Display) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::AllocationFailed,
        field,
        error.to_string(),
    )
}

fn codebook(field: impl Into<String>, error: &impl fmt::Display) -> GaussianCodebookQ16Vp8lError {
    GaussianCodebookQ16Vp8lError::new(
        GaussianCodebookQ16Vp8lErrorCode::CodebookQ16,
        field,
        error.to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(degree: u8) -> Vec<GaussianCodebookQ16Record> {
        (0..5_u16)
            .map(|index| {
                GaussianCodebookQ16Record::new(
                    [index * 17, 65_535 - index, index * 1_003],
                    [index as u8, 255 - index as u8, 41],
                    [17, index as u8, 230],
                    (index % 4) as u8,
                    [3, 127, index as u8],
                    if index == 4 { 255 } else { (index * 63) as u8 },
                    (degree != 0).then_some(index * 9_001),
                )
                .unwrap()
            })
            .collect()
    }

    fn canonical(degree: u8) -> Vec<u8> {
        encode_gaussian_codebook_q16_page(
            degree,
            [-1.0, -0.5, 0.0],
            [0.25, 1.0, 2.0],
            &records(degree),
        )
        .unwrap()
    }

    fn fake_vp8l(side: u32) -> Vec<u8> {
        let bits = (side - 1) | ((side - 1) << 14);
        let mut payload = vec![0x2f];
        payload.extend_from_slice(&bits.to_le_bytes());
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&18_u32.to_le_bytes());
        riff.extend_from_slice(b"WEBPVP8L");
        riff.extend_from_slice(&5_u32.to_le_bytes());
        riff.extend_from_slice(&payload);
        riff.push(0);
        riff
    }

    #[test]
    fn plans_and_reconstructs_both_plane_sets_exactly() {
        for degree in [0, 3] {
            let canonical = canonical(degree);
            let plan = plan_gaussian_codebook_q16_vp8l_resource(&canonical, 5, degree).unwrap();
            assert_eq!(plan.side(), 3);
            assert_eq!(plan.planes().len(), if degree == 0 { 5 } else { 6 });
            let streams = plan
                .planes()
                .iter()
                .map(|_| fake_vp8l(plan.side()))
                .collect::<Vec<_>>();
            let resource = finish_gaussian_codebook_q16_vp8l_resource(&plan, &streams).unwrap();
            let view = parse_gaussian_codebook_q16_vp8l_resource(
                &resource,
                canonical.len() as u64,
                5,
                degree,
            )
            .unwrap();
            let decoded = plan
                .planes()
                .iter()
                .map(|plane| plane.rgba().to_vec())
                .collect::<Vec<_>>();
            assert_eq!(
                reconstruct_gaussian_codebook_q16_vp8l_resource(&view, &decoded).unwrap(),
                canonical
            );
        }
    }

    #[test]
    fn envelope_rejects_noncanonical_metadata_and_streams() {
        let canonical = canonical(0);
        let plan = plan_gaussian_codebook_q16_vp8l_resource(&canonical, 5, 0).unwrap();
        let streams = plan
            .planes()
            .iter()
            .map(|_| fake_vp8l(plan.side()))
            .collect::<Vec<_>>();
        let resource = finish_gaussian_codebook_q16_vp8l_resource(&plan, &streams).unwrap();

        for offset in [0, 8, 10, 12, 16, 24, 28, 32, 33, 34, 36] {
            let mut invalid = resource.clone();
            invalid[offset] ^= 1;
            assert!(
                parse_gaussian_codebook_q16_vp8l_resource(&invalid, canonical.len() as u64, 5, 0)
                    .is_err(),
                "header offset {offset} was accepted"
            );
        }

        let mut trailing = resource.clone();
        trailing.push(0);
        assert!(
            parse_gaussian_codebook_q16_vp8l_resource(&trailing, canonical.len() as u64, 5, 0)
                .is_err()
        );

        let mut wrong_chunk = streams.clone();
        wrong_chunk[0][12..16].copy_from_slice(b"VP8 ");
        assert!(finish_gaussian_codebook_q16_vp8l_resource(&plan, &wrong_chunk).is_err());

        let mut wrong_dimensions = streams.clone();
        wrong_dimensions[0] = fake_vp8l(plan.side() + 1);
        assert!(finish_gaussian_codebook_q16_vp8l_resource(&plan, &wrong_dimensions).is_err());

        let mut nonzero_padding = streams.clone();
        *nonzero_padding[0].last_mut().unwrap() = 1;
        assert!(finish_gaussian_codebook_q16_vp8l_resource(&plan, &nonzero_padding).is_err());

        let mut future_vp8l = streams.clone();
        let mut bits = u32::from_le_bytes(future_vp8l[0][21..25].try_into().unwrap());
        bits |= 1 << 29;
        future_vp8l[0][21..25].copy_from_slice(&bits.to_le_bytes());
        assert!(finish_gaussian_codebook_q16_vp8l_resource(&plan, &future_vp8l).is_err());

        let missing_final_stream = &resource[..resource.len() - streams.last().unwrap().len()];
        assert!(
            parse_gaussian_codebook_q16_vp8l_resource(
                missing_final_stream,
                canonical.len() as u64,
                5,
                0
            )
            .is_err()
        );
    }

    #[test]
    fn reconstruction_rejects_effective_alpha_and_padding_changes() {
        let canonical = canonical(0);
        let plan = plan_gaussian_codebook_q16_vp8l_resource(&canonical, 5, 0).unwrap();
        let streams = plan
            .planes()
            .iter()
            .map(|_| fake_vp8l(plan.side()))
            .collect::<Vec<_>>();
        let resource = finish_gaussian_codebook_q16_vp8l_resource(&plan, &streams).unwrap();
        let view =
            parse_gaussian_codebook_q16_vp8l_resource(&resource, canonical.len() as u64, 5, 0)
                .unwrap();
        let decoded = plan
            .planes()
            .iter()
            .map(|plane| plane.rgba().to_vec())
            .collect::<Vec<_>>();

        let mut invalid_effective = decoded.clone();
        invalid_effective[0][3] = 0;
        assert!(
            reconstruct_gaussian_codebook_q16_vp8l_resource(&view, &invalid_effective).is_err()
        );

        let valid_decoded = decoded.clone();
        let mut invalid_padding = decoded;
        invalid_padding[0][5 * 4 + 3] = 1;
        assert!(reconstruct_gaussian_codebook_q16_vp8l_resource(&view, &invalid_padding).is_err());

        let mut invalid_bounds_resource = resource;
        invalid_bounds_resource[40..48].copy_from_slice(&f64::NAN.to_le_bytes());
        let invalid_bounds_view = parse_gaussian_codebook_q16_vp8l_resource(
            &invalid_bounds_resource,
            canonical.len() as u64,
            5,
            0,
        )
        .unwrap();
        assert!(
            reconstruct_gaussian_codebook_q16_vp8l_resource(&invalid_bounds_view, &valid_decoded)
                .is_err()
        );
    }
}
