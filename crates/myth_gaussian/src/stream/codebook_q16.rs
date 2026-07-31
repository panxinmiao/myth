//! Pure byte codec for Myth's MGS codebook-q16 representation.
//!
//! Pages contain only their f64 symlog position bounds plus the quantized
//! point planes. Their count and SH degree come from the validated MGS
//! page/profile schema. Referenced shared tables contain only appearance
//! codebooks and may therefore be shared by every LOD of one native leaf,
//! while each LOD keeps position precision local to its own spatial extent.
//!
//! The delta-planar pages and packed tables are Myth-owned MGS wire layouts.
//! Importers may preserve compatible quantized codes and tables, while native
//! cookers may train them directly from canonical Gaussian semantics.

use super::{GAUSSIAN_STREAM_MAX_PAGE_SPLATS, GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES};
#[cfg(test)]
use crate::reference_math::ln_1p_f64_v1;
use crate::reference_math::{exp_f32_v1, exp_m1_f64_v1};
use std::error::Error;
use std::fmt;
use std::ops::Range;

/// Number of scale, SH0, and optional higher-order SH codebook entries.
pub const GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES: usize = 256;
/// Bytes occupied by the six per-Page f64 position-bound components.
pub const GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES: u64 = 6 * 8;
/// Canonical log-domain code for an exact zero activated scale.
///
/// Native encoders must use this single sentinel rather than emitting another
/// value whose exponential happens to underflow. Decoders expand it to exact
/// zero through the codec's logarithmic scale path. Preserved source codebooks
/// naturally remain positive after expansion and never require the sentinel.
pub const GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1: f32 = -65_504.0;

/// Exact decoded byte length of one `myth-codebook-q16-v1` page.
///
/// Degree zero stores 16 delta byte planes per splat. Degrees one through
/// three add the low/high planes of one wrapping-delta SH label. A packed
/// selector plane follows the three quaternion byte planes and precedes SH0.
#[must_use]
pub const fn gaussian_codebook_q16_page_bytes(splat_count: u32, sh_degree: u8) -> Option<u64> {
    if splat_count == 0 || splat_count > GAUSSIAN_STREAM_MAX_PAGE_SPLATS || sh_degree > 3 {
        return None;
    }
    let count = splat_count as u64;
    let plane_count = if sh_degree == 0 { 16 } else { 18 };
    let selector_bytes = count.div_ceil(4);
    let Some(plane_bytes) = count.checked_mul(plane_count) else {
        return None;
    };
    let Some(fixed_and_planes) =
        GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES.checked_add(plane_bytes)
    else {
        return None;
    };
    fixed_and_planes.checked_add(selector_bytes)
}

/// Exact decoded byte length of one `myth-codebook-q16-v1` table.
///
/// Degree zero stores two 256-entry f32 codebooks. Higher degrees store three
/// codebooks followed by label-major, coefficient-major RGB centroid bytes.
#[must_use]
pub const fn gaussian_codebook_q16_table_bytes(palette_count: u32, sh_degree: u8) -> Option<u64> {
    if sh_degree > 3 || palette_count > GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES {
        return None;
    }
    if (sh_degree == 0) != (palette_count == 0) {
        return None;
    }
    let codebook_count = if sh_degree == 0 { 2_u64 } else { 3 };
    let codebook_bytes = codebook_count * GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES as u64 * 4;
    let coefficient_count = (sh_degree as u64 + 1) * (sh_degree as u64 + 1);
    let ac_count = coefficient_count - 1;
    let Some(centroid_words) = (palette_count as u64).checked_mul(ac_count) else {
        return None;
    };
    let Some(centroid_bytes) = centroid_words.checked_mul(3) else {
        return None;
    };
    codebook_bytes.checked_add(centroid_bytes)
}

/// Stable category for codebook-q16 byte-codec failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianCodebookQ16CodecErrorCode {
    LimitExceeded,
    LengthMismatch,
    InvalidValue,
    AllocationFailed,
}

impl GaussianCodebookQ16CodecErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LimitExceeded => "limit-exceeded",
            Self::LengthMismatch => "length-mismatch",
            Self::InvalidValue => "invalid-value",
            Self::AllocationFailed => "allocation-failed",
        }
    }
}

/// One structured codebook-q16 byte-codec diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16CodecError {
    code: GaussianCodebookQ16CodecErrorCode,
    field: String,
    message: String,
}

impl GaussianCodebookQ16CodecError {
    fn new(
        code: GaussianCodebookQ16CodecErrorCode,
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
    pub const fn code(&self) -> GaussianCodebookQ16CodecErrorCode {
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

impl fmt::Display for GaussianCodebookQ16CodecError {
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

impl Error for GaussianCodebookQ16CodecError {}

/// One semantic input/output record for the codebook-q16 Page codec.
///
/// Every field is a quantized code, not an expanded runtime value. The
/// quaternion selector uses canonical values `0..=3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16Record {
    position_codes: [u16; 3],
    scale_codes: [u8; 3],
    quaternion_codes: [u8; 3],
    quaternion_selector: u8,
    sh0_codes: [u8; 3],
    opacity_code: u8,
    sh_label: Option<u16>,
}

impl GaussianCodebookQ16Record {
    /// Creates one record of raw codebook-q16 values.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position_codes: [u16; 3],
        scale_codes: [u8; 3],
        quaternion_codes: [u8; 3],
        quaternion_selector: u8,
        sh0_codes: [u8; 3],
        opacity_code: u8,
        sh_label: Option<u16>,
    ) -> Result<Self, GaussianCodebookQ16CodecError> {
        if quaternion_selector > 3 {
            return Err(invalid(
                "quaternionSelector",
                "quaternion selector must be in 0..=3",
            ));
        }
        Ok(Self {
            position_codes,
            scale_codes,
            quaternion_codes,
            quaternion_selector,
            sh0_codes,
            opacity_code,
            sh_label,
        })
    }

    #[must_use]
    pub const fn position_codes(self) -> [u16; 3] {
        self.position_codes
    }

    #[must_use]
    pub const fn scale_codes(self) -> [u8; 3] {
        self.scale_codes
    }

    #[must_use]
    pub const fn quaternion_codes(self) -> [u8; 3] {
        self.quaternion_codes
    }

    #[must_use]
    pub const fn quaternion_selector(self) -> u8 {
        self.quaternion_selector
    }

    #[must_use]
    pub const fn sh0_codes(self) -> [u8; 3] {
        self.sh0_codes
    }

    #[must_use]
    pub const fn opacity_code(self) -> u8 {
        self.opacity_code
    }

    #[must_use]
    pub const fn sh_label(self) -> Option<u16> {
        self.sh_label
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CodebookQ16PageLayout {
    count: usize,
    selector: Range<usize>,
    sh0_start: usize,
    label_start: Option<usize>,
    byte_length: usize,
}

impl CodebookQ16PageLayout {
    fn plan(splat_count: u32, sh_degree: u8) -> Result<Self, GaussianCodebookQ16CodecError> {
        let Some(byte_length) = gaussian_codebook_q16_page_bytes(splat_count, sh_degree) else {
            return Err(limit(
                "page",
                format!(
                    "splat count must be in 1..={GAUSSIAN_STREAM_MAX_PAGE_SPLATS} and SH degree \
                     in 0..=3"
                ),
            ));
        };
        let count = splat_count as usize;
        let selector_start = count
            .checked_mul(12)
            .and_then(|offset| {
                offset.checked_add(GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize)
            })
            .ok_or_else(|| limit("page", "selector offset overflows usize"))?;
        let selector_length = count.div_ceil(4);
        let sh0_start = selector_start
            .checked_add(selector_length)
            .ok_or_else(|| limit("page", "SH0 offset overflows usize"))?;
        let label_start = if sh_degree == 0 {
            None
        } else {
            Some(
                sh0_start
                    .checked_add(
                        count
                            .checked_mul(4)
                            .ok_or_else(|| limit("page", "SH0 length overflows usize"))?,
                    )
                    .ok_or_else(|| limit("page", "label offset overflows usize"))?,
            )
        };
        let byte_length = usize::try_from(byte_length)
            .map_err(|_| limit("page", "page length cannot be represented on this target"))?;
        Ok(Self {
            count,
            selector: selector_start..selector_start + selector_length,
            sh0_start,
            label_start,
            byte_length,
        })
    }

    fn delta_plane(&self, index: usize) -> Range<usize> {
        let start = GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize + index * self.count;
        start..start + self.count
    }

    fn sh0_plane(&self, channel: usize) -> Range<usize> {
        let start = self.sh0_start + channel * self.count;
        start..start + self.count
    }

    fn label_plane(&self, byte: usize) -> Option<Range<usize>> {
        self.label_start.map(|start| {
            let start = start + byte * self.count;
            start..start + self.count
        })
    }
}

/// Encodes one canonical `myth-codebook-q16-v1` page.
///
/// Plane order is position X/Y/Z delta low/high, scale XYZ delta, quaternion
/// ABC delta, packed absolute quaternion selectors, SH0 RGB/opacity delta,
/// and optional SH-label delta low/high. Delta accumulators start at zero and
/// use wrapping arithmetic in their source integer width.
pub fn encode_gaussian_codebook_q16_page(
    sh_degree: u8,
    position_log_min: [f64; 3],
    position_log_max: [f64; 3],
    records: &[GaussianCodebookQ16Record],
) -> Result<Vec<u8>, GaussianCodebookQ16CodecError> {
    let splat_count =
        u32::try_from(records.len()).map_err(|_| limit("records", "record count exceeds u32"))?;
    let layout = CodebookQ16PageLayout::plan(splat_count, sh_degree)?;
    validate_position_log_bounds(position_log_min, position_log_max)?;
    let labels_required = sh_degree != 0;
    for (index, record) in records.iter().enumerate() {
        if record.quaternion_selector > 3 {
            return Err(invalid(
                format!("records/{index}/quaternionSelector"),
                "quaternion selector must be in 0..=3",
            ));
        }
        if record.sh_label.is_some() != labels_required {
            return Err(invalid(
                format!("records/{index}/shLabel"),
                if labels_required {
                    "degree-1..3 records require an SH label"
                } else {
                    "degree-0 records must not contain an SH label"
                },
            ));
        }
    }

    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(layout.byte_length)
        .map_err(|error| allocation("page", &error))?;
    bytes.resize(layout.byte_length, 0);
    for (index, value) in position_log_min
        .into_iter()
        .chain(position_log_max)
        .enumerate()
    {
        let start = index * 8;
        bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }

    let mut previous_position = [0_u16; 3];
    let mut previous_scale = [0_u8; 3];
    let mut previous_quaternion = [0_u8; 3];
    let mut previous_sh0 = [0_u8; 4];
    let mut previous_label = 0_u16;

    for (index, record) in records.iter().copied().enumerate() {
        for axis in 0..3 {
            let delta = record.position_codes[axis].wrapping_sub(previous_position[axis]);
            previous_position[axis] = record.position_codes[axis];
            bytes[layout.delta_plane(axis * 2).start + index] = delta as u8;
            bytes[layout.delta_plane(axis * 2 + 1).start + index] = (delta >> 8) as u8;

            let delta = record.scale_codes[axis].wrapping_sub(previous_scale[axis]);
            previous_scale[axis] = record.scale_codes[axis];
            bytes[layout.delta_plane(6 + axis).start + index] = delta;

            let delta = record.quaternion_codes[axis].wrapping_sub(previous_quaternion[axis]);
            previous_quaternion[axis] = record.quaternion_codes[axis];
            bytes[layout.delta_plane(9 + axis).start + index] = delta;
        }

        let selector_byte = layout.selector.start + index / 4;
        let selector_shift = (index % 4) * 2;
        bytes[selector_byte] |= record.quaternion_selector << selector_shift;

        let sh0 = [
            record.sh0_codes[0],
            record.sh0_codes[1],
            record.sh0_codes[2],
            record.opacity_code,
        ];
        for channel in 0..4 {
            let delta = sh0[channel].wrapping_sub(previous_sh0[channel]);
            previous_sh0[channel] = sh0[channel];
            bytes[layout.sh0_plane(channel).start + index] = delta;
        }

        if let Some(label) = record.sh_label {
            let delta = label.wrapping_sub(previous_label);
            previous_label = label;
            let low = layout
                .label_plane(0)
                .expect("nonzero degree has label planes");
            let high = layout
                .label_plane(1)
                .expect("nonzero degree has label planes");
            bytes[low.start + index] = delta as u8;
            bytes[high.start + index] = (delta >> 8) as u8;
        }
    }
    Ok(bytes)
}

/// Validated borrowed view of one codebook-q16 MGS Page.
#[derive(Clone, Debug)]
pub struct GaussianCodebookQ16PageView<'a> {
    bytes: &'a [u8],
    sh_degree: u8,
    position_log_min: [f64; 3],
    position_log_max: [f64; 3],
    layout: CodebookQ16PageLayout,
}

impl<'a> GaussianCodebookQ16PageView<'a> {
    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.layout.count as u32
    }

    #[must_use]
    pub const fn sh_degree(&self) -> u8 {
        self.sh_degree
    }

    #[must_use]
    pub const fn encoded_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[must_use]
    pub const fn position_log_min(&self) -> [f64; 3] {
        self.position_log_min
    }

    #[must_use]
    pub const fn position_log_max(&self) -> [f64; 3] {
        self.position_log_max
    }

    /// Decodes one raw position code triple using this Page's f64 symlog bounds.
    #[must_use]
    pub fn decode_position_codes(&self, codes: [u16; 3]) -> [f64; 3] {
        std::array::from_fn(|axis| {
            decode_gaussian_codebook_q16_position_component(
                self.position_log_min[axis],
                self.position_log_max[axis],
                codes[axis],
            )
        })
    }

    /// Decodes one raw position code triple into the canonical runtime
    /// binary32 representation.
    ///
    /// Values which round to either IEEE zero representation are normalized
    /// to positive zero so every target publishes the same position bits.
    #[must_use]
    pub fn decode_position_codes_f32(&self, codes: [u16; 3]) -> [f32; 3] {
        self.decode_position_codes(codes)
            .map(canonical_gaussian_codebook_q16_position_f32)
    }

    /// Restores every raw code with wrapping prefix sums.
    pub fn decode_records(
        &self,
    ) -> Result<Vec<GaussianCodebookQ16Record>, GaussianCodebookQ16CodecError> {
        let mut records = Vec::new();
        records
            .try_reserve_exact(self.layout.count)
            .map_err(|error| allocation("records", &error))?;

        let mut position = [0_u16; 3];
        let mut scale = [0_u8; 3];
        let mut quaternion = [0_u8; 3];
        let mut sh0 = [0_u8; 4];
        let mut label = 0_u16;
        for index in 0..self.layout.count {
            for axis in 0..3 {
                let low = self.bytes[self.layout.delta_plane(axis * 2).start + index];
                let high = self.bytes[self.layout.delta_plane(axis * 2 + 1).start + index];
                let delta = u16::from(low) | u16::from(high) << 8;
                position[axis] = position[axis].wrapping_add(delta);

                let delta = self.bytes[self.layout.delta_plane(6 + axis).start + index];
                scale[axis] = scale[axis].wrapping_add(delta);

                let delta = self.bytes[self.layout.delta_plane(9 + axis).start + index];
                quaternion[axis] = quaternion[axis].wrapping_add(delta);
            }

            let selector_byte = self.bytes[self.layout.selector.start + index / 4];
            let selector = (selector_byte >> ((index % 4) * 2)) & 0x03;

            for (channel, current) in sh0.iter_mut().enumerate() {
                let delta = self.bytes[self.layout.sh0_plane(channel).start + index];
                *current = current.wrapping_add(delta);
            }

            let sh_label = if self.sh_degree == 0 {
                None
            } else {
                let low = self
                    .layout
                    .label_plane(0)
                    .expect("nonzero degree has label planes");
                let high = self
                    .layout
                    .label_plane(1)
                    .expect("nonzero degree has label planes");
                let delta = u16::from(self.bytes[low.start + index])
                    | u16::from(self.bytes[high.start + index]) << 8;
                label = label.wrapping_add(delta);
                Some(label)
            };
            records.push(GaussianCodebookQ16Record {
                position_codes: position,
                scale_codes: scale,
                quaternion_codes: quaternion,
                quaternion_selector: selector,
                sh0_codes: [sh0[0], sh0[1], sh0[2]],
                opacity_code: sh0[3],
                sh_label,
            });
        }
        Ok(records)
    }
}

/// Parses a page using its schema-bound splat count and SH degree.
pub fn parse_gaussian_codebook_q16_page(
    bytes: &[u8],
    splat_count: u32,
    sh_degree: u8,
) -> Result<GaussianCodebookQ16PageView<'_>, GaussianCodebookQ16CodecError> {
    let layout = CodebookQ16PageLayout::plan(splat_count, sh_degree)?;
    if bytes.len() != layout.byte_length {
        return Err(length(
            "page",
            format!(
                "page has {} bytes; expected exactly {}",
                bytes.len(),
                layout.byte_length
            ),
        ));
    }
    let position_log_min = std::array::from_fn(|axis| read_f64(bytes, axis * 8));
    let position_log_max = std::array::from_fn(|axis| read_f64(bytes, 24 + axis * 8));
    validate_position_log_bounds(position_log_min, position_log_max)?;
    let tail_lanes = layout.count % 4;
    if tail_lanes != 0 {
        let last = bytes[layout.selector.end - 1];
        let used_bits = tail_lanes * 2;
        if last >> used_bits != 0 {
            return Err(invalid(
                "quaternionSelectors",
                "unused high bits in the final selector byte must be zero",
            ));
        }
    }
    Ok(GaussianCodebookQ16PageView {
        bytes,
        sh_degree,
        position_log_min,
        position_log_max,
        layout,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CodebookQ16TableLayout {
    scale: Range<usize>,
    sh0: Range<usize>,
    sh_n: Option<Range<usize>>,
    centroids: Range<usize>,
    ac_count: usize,
    byte_length: usize,
}

impl CodebookQ16TableLayout {
    fn plan(palette_count: u32, sh_degree: u8) -> Result<Self, GaussianCodebookQ16CodecError> {
        let Some(byte_length) = gaussian_codebook_q16_table_bytes(palette_count, sh_degree) else {
            return Err(limit(
                "table",
                "degree 0 requires zero palette entries; degree 1..=3 requires 1..=65536",
            ));
        };
        let codebook_bytes = GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES * 4;
        let scale_start = 0;
        let scale = scale_start..scale_start + codebook_bytes;
        let sh0 = scale.end..scale.end + codebook_bytes;
        let sh_n = if sh_degree == 0 {
            None
        } else {
            Some(sh0.end..sh0.end + codebook_bytes)
        };
        let centroids_start = sh_n.as_ref().map_or(sh0.end, |range| range.end);
        let byte_length = usize::try_from(byte_length)
            .map_err(|_| limit("table", "table length cannot be represented on this target"))?;
        let coefficient_count = (usize::from(sh_degree) + 1).pow(2);
        Ok(Self {
            scale,
            sh0,
            sh_n,
            centroids: centroids_start..byte_length,
            ac_count: coefficient_count - 1,
            byte_length,
        })
    }
}

/// Encodes one canonical `myth-codebook-q16-v1` table.
pub fn encode_gaussian_codebook_q16_table(
    sh_degree: u8,
    palette_count: u32,
    scale_codebook: &[f32],
    sh0_codebook: &[f32],
    sh_n_codebook: Option<&[f32]>,
    centroid_rgb: &[[u8; 3]],
) -> Result<Vec<u8>, GaussianCodebookQ16CodecError> {
    let layout = CodebookQ16TableLayout::plan(palette_count, sh_degree)?;
    validate_codebook("scaleCodebook", scale_codebook, true)?;
    validate_codebook("sh0Codebook", sh0_codebook, false)?;
    match (sh_degree, sh_n_codebook) {
        (0, None) => {}
        (0, Some(_)) => {
            return Err(invalid(
                "shNCodebook",
                "degree-0 tables must omit the higher-order SH codebook",
            ));
        }
        (_, Some(codebook)) => validate_codebook("shNCodebook", codebook, false)?,
        (_, None) => {
            return Err(invalid(
                "shNCodebook",
                "degree-1..3 tables require the higher-order SH codebook",
            ));
        }
    }
    let expected_centroids = usize::try_from(palette_count)
        .ok()
        .and_then(|count| count.checked_mul(layout.ac_count))
        .ok_or_else(|| limit("centroidRgb", "centroid count overflows usize"))?;
    if centroid_rgb.len() != expected_centroids {
        return Err(length(
            "centroidRgb",
            format!(
                "table has {} centroid RGB triples; expected {expected_centroids}",
                centroid_rgb.len()
            ),
        ));
    }

    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(layout.byte_length)
        .map_err(|error| allocation("table", &error))?;
    for value in scale_codebook.iter().chain(sh0_codebook) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if let Some(codebook) = sh_n_codebook {
        for value in codebook {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for rgb in centroid_rgb {
        bytes.extend_from_slice(rgb);
    }
    debug_assert_eq!(bytes.len(), layout.byte_length);
    Ok(bytes)
}

/// Validated borrowed view of one codebook-q16 table in Myth's MGS layout.
#[derive(Clone, Debug)]
pub struct GaussianCodebookQ16TableView<'a> {
    bytes: &'a [u8],
    sh_degree: u8,
    palette_count: u32,
    layout: CodebookQ16TableLayout,
}

impl<'a> GaussianCodebookQ16TableView<'a> {
    #[must_use]
    pub const fn sh_degree(&self) -> u8 {
        self.sh_degree
    }

    #[must_use]
    pub const fn palette_count(&self) -> u32 {
        self.palette_count
    }

    #[must_use]
    pub const fn encoded_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[must_use]
    pub fn scale_codebook_value(&self, index: u8) -> f32 {
        read_f32(self.bytes, self.layout.scale.start + usize::from(index) * 4)
    }

    #[must_use]
    pub fn sh0_codebook_value(&self, index: u8) -> f32 {
        read_f32(self.bytes, self.layout.sh0.start + usize::from(index) * 4)
    }

    #[must_use]
    pub fn sh_n_codebook_value(&self, index: u8) -> Option<f32> {
        self.layout
            .sh_n
            .as_ref()
            .map(|range| read_f32(self.bytes, range.start + usize::from(index) * 4))
    }

    /// Returns one label-major, coefficient-major RGB centroid.
    #[must_use]
    pub fn centroid_rgb(&self, label: u32, ac_coefficient: u8) -> Option<[u8; 3]> {
        if label >= self.palette_count || usize::from(ac_coefficient) >= self.layout.ac_count {
            return None;
        }
        let record = usize::try_from(label)
            .ok()?
            .checked_mul(self.layout.ac_count)?
            .checked_add(usize::from(ac_coefficient))?;
        let start = self
            .layout
            .centroids
            .start
            .checked_add(record.checked_mul(3)?)?;
        self.bytes.get(start..start + 3)?.try_into().ok()
    }
}

/// Parses an MGS table using its schema-bound SH degree and palette count.
pub fn parse_gaussian_codebook_q16_table(
    bytes: &[u8],
    sh_degree: u8,
    palette_count: u32,
) -> Result<GaussianCodebookQ16TableView<'_>, GaussianCodebookQ16CodecError> {
    let layout = CodebookQ16TableLayout::plan(palette_count, sh_degree)?;
    if bytes.len() != layout.byte_length {
        return Err(length(
            "table",
            format!(
                "table has {} bytes; expected exactly {}",
                bytes.len(),
                layout.byte_length
            ),
        ));
    }
    validate_codebook_bytes("scaleCodebook", bytes, layout.scale.clone(), true)?;
    validate_codebook_bytes("sh0Codebook", bytes, layout.sh0.clone(), false)?;
    if let Some(range) = &layout.sh_n {
        validate_codebook_bytes("shNCodebook", bytes, range.clone(), false)?;
    }
    Ok(GaussianCodebookQ16TableView {
        bytes,
        sh_degree,
        palette_count,
        layout,
    })
}

/// Decodes one q16 position code through the signed `expm1` mapping.
#[must_use]
pub fn decode_gaussian_codebook_q16_position_component(
    log_min: f64,
    log_max: f64,
    code: u16,
) -> f64 {
    let normalized = f64::from(code) / 65_535.0;
    let log_value = log_min * (1.0 - normalized) + log_max * normalized;
    let decoded = log_value.signum() * exp_m1_f64_v1(log_value.abs());
    if decoded == 0.0 { 0.0 } else { decoded }
}

/// Rounds one decoded codebook-Q16 position to the canonical runtime
/// binary32 representation.
#[must_use]
pub fn canonical_gaussian_codebook_q16_position_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn validate_position_log_bounds(
    minimum: [f64; 3],
    maximum: [f64; 3],
) -> Result<(), GaussianCodebookQ16CodecError> {
    for axis in 0..3 {
        if !minimum[axis].is_finite()
            || !maximum[axis].is_finite()
            || (minimum[axis] == 0.0 && minimum[axis].is_sign_negative())
            || (maximum[axis] == 0.0 && maximum[axis].is_sign_negative())
            || minimum[axis] > maximum[axis]
        {
            return Err(invalid(
                format!("positionLogBounds/{axis}"),
                "bounds must be finite, ordered, and use positive zero",
            ));
        }
        let decoded_min =
            decode_gaussian_codebook_q16_position_component(minimum[axis], maximum[axis], 0);
        let decoded_max =
            decode_gaussian_codebook_q16_position_component(minimum[axis], maximum[axis], u16::MAX);
        if !decoded_min.is_finite()
            || !decoded_max.is_finite()
            || decoded_min < f64::from(f32::MIN)
            || decoded_max > f64::from(f32::MAX)
        {
            return Err(invalid(
                format!("positionLogBounds/{axis}"),
                "bounds decode outside the finite f32 runtime range",
            ));
        }
    }
    Ok(())
}

fn validate_codebook(
    field: &str,
    values: &[f32],
    scale: bool,
) -> Result<(), GaussianCodebookQ16CodecError> {
    if values.len() != GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES {
        return Err(length(
            field,
            format!(
                "codebook has {} entries; expected {GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES}",
                values.len()
            ),
        ));
    }
    for (index, value) in values.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(invalid(
                format!("{field}/{index}"),
                "codebook value must be finite",
            ));
        }
        if scale {
            let expanded = exp_f32_v1(value);
            let canonical_zero =
                value.to_bits() == GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1.to_bits();
            if !expanded.is_finite()
                || expanded < 0.0
                || !(expanded * expanded).is_finite()
                || (expanded == 0.0 && !canonical_zero)
            {
                return Err(invalid(
                    format!("{field}/{index}"),
                    "scale code must expand to a finite non-negative value with finite square; \
                     exact zero requires the canonical zero-scale sentinel",
                ));
            }
        }
    }
    Ok(())
}

fn validate_codebook_bytes(
    field: &str,
    bytes: &[u8],
    range: Range<usize>,
    scale: bool,
) -> Result<(), GaussianCodebookQ16CodecError> {
    debug_assert_eq!(range.len(), GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES * 4);
    for index in 0..GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES {
        let value = read_f32(bytes, range.start + index * 4);
        if !value.is_finite() {
            return Err(invalid(
                format!("{field}/{index}"),
                "codebook value must be finite",
            ));
        }
        if scale {
            let expanded = exp_f32_v1(value);
            let canonical_zero =
                value.to_bits() == GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1.to_bits();
            if !expanded.is_finite()
                || expanded < 0.0
                || !(expanded * expanded).is_finite()
                || (expanded == 0.0 && !canonical_zero)
            {
                return Err(invalid(
                    format!("{field}/{index}"),
                    "scale code must expand to a finite non-negative value with finite square; \
                     exact zero requires the canonical zero-scale sentinel",
                ));
            }
        }
    }
    Ok(())
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("validated codebook-q16 table range"),
    )
}

fn read_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("validated codebook-q16 table range"),
    )
}

fn limit(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16CodecError {
    GaussianCodebookQ16CodecError::new(
        GaussianCodebookQ16CodecErrorCode::LimitExceeded,
        field,
        message,
    )
}

fn length(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16CodecError {
    GaussianCodebookQ16CodecError::new(
        GaussianCodebookQ16CodecErrorCode::LengthMismatch,
        field,
        message,
    )
}

fn invalid(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16CodecError {
    GaussianCodebookQ16CodecError::new(
        GaussianCodebookQ16CodecErrorCode::InvalidValue,
        field,
        message,
    )
}

fn allocation(
    field: impl Into<String>,
    error: &std::collections::TryReserveError,
) -> GaussianCodebookQ16CodecError {
    GaussianCodebookQ16CodecError::new(
        GaussianCodebookQ16CodecErrorCode::AllocationFailed,
        field,
        format!("could not allocate codebook-q16 output: {error}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        position: [u16; 3],
        scale: [u8; 3],
        quaternion: [u8; 3],
        selector: u8,
        sh0_opacity: [u8; 4],
        label: Option<u16>,
    ) -> GaussianCodebookQ16Record {
        GaussianCodebookQ16Record::new(
            position,
            scale,
            quaternion,
            selector,
            [sh0_opacity[0], sh0_opacity[1], sh0_opacity[2]],
            sh0_opacity[3],
            label,
        )
        .unwrap()
    }

    #[test]
    fn codebook_q16_page_and_table_pin_wire_order_and_restore_raw_codes() {
        let records = [
            record(
                [0x0102, 0x0304, 0xfffe],
                [1, 2, 255],
                [5, 6, 7],
                3,
                [8, 9, 10, 11],
                Some(0x1001),
            ),
            record(
                [0x0001, 0x0300, 0x0001],
                [0, 4, 1],
                [4, 8, 1],
                1,
                [7, 9, 12, 0],
                Some(0x0002),
            ),
        ];
        let log_max = [ln_1p_f64_v1(1.0), ln_1p_f64_v1(2.0), ln_1p_f64_v1(3.0)];
        let page = encode_gaussian_codebook_q16_page(1, [0.0; 3], log_max, &records).unwrap();
        let expected_planes = [
            // Position X/Y/Z wrapping-u16 delta low/high planes.
            0x02, 0xff, 0x01, 0xfe, 0x04, 0xfc, 0x03, 0xff, 0xfe, 0x03, 0xff, 0x00,
            // Scale XYZ then quaternion ABC wrapping-u8 delta planes.
            0x01, 0xff, 0x02, 0x02, 0xff, 0x02, 0x05, 0xff, 0x06, 0x02, 0x07, 0xfa,
            // Absolute selectors: 3 in lane 0, 1 in lane 1.
            0x07, // SH0 RGB/opacity wrapping-u8 delta planes.
            0x08, 0xff, 0x09, 0x00, 0x0a, 0x02, 0x0b, 0xf5,
            // SH-label wrapping-u16 delta low/high planes.
            0x01, 0x01, 0x10, 0xf0,
        ];
        let mut expected = Vec::new();
        for value in [0.0; 3].into_iter().chain(log_max) {
            expected.extend_from_slice(&value.to_le_bytes());
        }
        expected.extend_from_slice(&expected_planes);
        assert_eq!(page, expected);
        assert_eq!(
            page.len() as u64,
            gaussian_codebook_q16_page_bytes(2, 1).unwrap()
        );
        let parsed = parse_gaussian_codebook_q16_page(&page, 2, 1).unwrap();
        assert_eq!(parsed.decode_records().unwrap(), records);
        assert_eq!(
            parsed.position_log_max().map(f64::to_bits),
            log_max.map(f64::to_bits)
        );
        let decoded = parsed.decode_position_codes([u16::MAX; 3]);
        for (actual, expected) in decoded.into_iter().zip([1.0, 2.0, 3.0]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }

        let mut scale = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        scale[255] = GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1;
        let sh0 = [0.25_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        let sh_n = [-0.5_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        let centroids = [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
            [16, 17, 18],
        ];
        let table = encode_gaussian_codebook_q16_table(1, 2, &scale, &sh0, Some(&sh_n), &centroids)
            .unwrap();
        assert_eq!(
            table.len() as u64,
            gaussian_codebook_q16_table_bytes(2, 1).unwrap()
        );
        let parsed_table = parse_gaussian_codebook_q16_table(&table, 1, 2).unwrap();
        assert_eq!(
            parsed_table.scale_codebook_value(255).to_bits(),
            GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1.to_bits()
        );
        assert_eq!(
            exp_f32_v1(parsed_table.scale_codebook_value(255)).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            parsed_table.sh0_codebook_value(17).to_bits(),
            0.25_f32.to_bits()
        );
        assert_eq!(
            parsed_table.sh_n_codebook_value(9).map(f32::to_bits),
            Some((-0.5_f32).to_bits())
        );
        assert_eq!(parsed_table.centroid_rgb(1, 2), Some([16, 17, 18]));
    }

    #[test]
    fn codebook_q16_parser_rejects_noncanonical_tails_and_hostile_lengths() {
        let degree_zero = [record(
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            0,
            [10, 11, 12, 13],
            None,
        )];
        let page = encode_gaussian_codebook_q16_page(0, [0.0; 3], [1.0; 3], &degree_zero).unwrap();
        let error = parse_gaussian_codebook_q16_page(&page[..page.len() - 1], 1, 0)
            .expect_err("truncated codebook-q16 Pages must fail closed");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::LengthMismatch
        );
        let mut extended = page.clone();
        extended.push(0);
        let error = parse_gaussian_codebook_q16_page(&extended, 1, 0)
            .expect_err("concatenated codebook-q16 Pages must fail closed");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::LengthMismatch
        );

        let mut dirty_selector_tail = page.clone();
        dirty_selector_tail[GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize + 12] |=
            0b0000_0100;
        let error = parse_gaussian_codebook_q16_page(&dirty_selector_tail, 1, 0)
            .expect_err("unused selector lanes must be canonical zero");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::InvalidValue
        );

        assert!(gaussian_codebook_q16_page_bytes(0, 0).is_none());
        assert!(gaussian_codebook_q16_page_bytes(GAUSSIAN_STREAM_MAX_PAGE_SPLATS + 1, 0).is_none());
        assert!(
            gaussian_codebook_q16_table_bytes(GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES + 1, 3)
                .is_none()
        );

        let scale = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        let sh0 = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        let mut noncanonical_zero_scale = scale;
        noncanonical_zero_scale[0] = -1_000.0;
        let error =
            encode_gaussian_codebook_q16_table(0, 0, &noncanonical_zero_scale, &sh0, None, &[])
                .expect_err("underflowed zero scales must use the canonical sentinel");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::InvalidValue
        );

        let mut invalid_bounds = page.clone();
        invalid_bounds[0..8].copy_from_slice(&f64::NAN.to_le_bytes());
        let error = parse_gaussian_codebook_q16_page(&invalid_bounds, 1, 0)
            .expect_err("non-finite per-Page f64 bounds must fail before decoding");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::InvalidValue
        );

        let mut negative_zero_bounds = page.clone();
        negative_zero_bounds[0..8].copy_from_slice(&(-0.0_f64).to_le_bytes());
        let error = parse_gaussian_codebook_q16_page(&negative_zero_bounds, 1, 0)
            .expect_err("position-log zero endpoints must have one wire representation");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::InvalidValue
        );

        let mut runtime_overflow = page.clone();
        let overflow_log = ln_1p_f64_v1(f64::from(f32::MAX)) + 1.0;
        runtime_overflow[24..32].copy_from_slice(&overflow_log.to_le_bytes());
        let error = parse_gaussian_codebook_q16_page(&runtime_overflow, 1, 0)
            .expect_err("position bounds must cover only the finite f32 runtime domain");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16CodecErrorCode::InvalidValue
        );
    }
}
