//! Deterministic block-local q16 position codec for Myth packed Gaussian pages.
//!
//! The codec changes only the three `f32` position words. The remaining three
//! packed words are transposed into byte planes and restored bit-exactly. It
//! intentionally owns no MGS schema, resource-compression, filesystem, or
//! renderer policy.

use super::GAUSSIAN_STREAM_MAX_PAGE_SPLATS;
use crate::reference_math::sqrt_f64_v1;
use std::error::Error;
use std::fmt;

/// Fixed number of records in every complete position-quantization block.
pub const GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY: u32 = 256;
/// Exact fixed header size of a block-q16 page.
pub const GAUSSIAN_BLOCK_POSITION_Q16_HEADER_BYTES: u32 = 64;
/// Exact descriptor size of one block.
pub const GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES: u32 = 32;
/// Encoded payload bytes contributed by one splat.
pub const GAUSSIAN_BLOCK_POSITION_Q16_RECORD_BYTES: u32 = 18;

const PAGE_MAGIC: &[u8; 8] = b"MYTHBQ1P";
const PAGE_VERSION_MAJOR: u16 = 1;
const PAGE_VERSION_MINOR: u16 = 0;
const POSITION_BITS: u8 = 16;
const PACKED_TAIL_BYTES: u8 = 12;
const POSITION_CODE_MAX: u32 = u16::MAX as u32;
const POSITION_PLANES: usize = 6;

/// Exact decoded byte length of one block-q16 Page resource.
#[must_use]
pub const fn gaussian_block_position_q16_page_bytes(splat_count: u32) -> Option<u64> {
    if splat_count == 0 || splat_count > GAUSSIAN_STREAM_MAX_PAGE_SPLATS {
        return None;
    }
    let block_count = splat_count.div_ceil(GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY);
    let Some(descriptors) =
        (block_count as u64).checked_mul(GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES as u64)
    else {
        return None;
    };
    let Some(payload) =
        (splat_count as u64).checked_mul(GAUSSIAN_BLOCK_POSITION_Q16_RECORD_BYTES as u64)
    else {
        return None;
    };
    let Some(with_descriptors) =
        (GAUSSIAN_BLOCK_POSITION_Q16_HEADER_BYTES as u64).checked_add(descriptors)
    else {
        return None;
    };
    with_descriptors.checked_add(payload)
}

/// Stable category for block-q16 byte-codec failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianBlockPositionQ16ErrorCode {
    /// A schema or target bound was exceeded.
    LimitExceeded,
    /// Encoded bytes do not have the one exact schema-derived length.
    LengthMismatch,
    /// A field has no canonical or finite representation.
    InvalidValue,
    /// A bounded allocation failed.
    AllocationFailed,
}

impl GaussianBlockPositionQ16ErrorCode {
    /// Stable machine-readable spelling.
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

/// One structured block-q16 byte-codec diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianBlockPositionQ16Error {
    code: GaussianBlockPositionQ16ErrorCode,
    field: String,
    message: String,
}

impl GaussianBlockPositionQ16Error {
    fn new(
        code: GaussianBlockPositionQ16ErrorCode,
        field: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            field: field.into(),
            message: message.into(),
        }
    }

    /// Stable failure category.
    #[must_use]
    pub const fn code(&self) -> GaussianBlockPositionQ16ErrorCode {
        self.code
    }

    /// Schema field associated with the failure.
    #[must_use]
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Human-readable failure detail.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for GaussianBlockPositionQ16Error {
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

impl Error for GaussianBlockPositionQ16Error {}

/// One semantic input/output record for the position-only block codec.
///
/// `packed_tail` contains the exact Myth packed words for quaternion,
/// scale-XY, and scale-Z/opacity, but this pure byte codec does not interpret
/// those words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlockPositionQ16Record {
    position: [f32; 3],
    packed_tail: [u32; 3],
}

impl GaussianBlockPositionQ16Record {
    /// Creates one finite record and canonicalizes signed zero positions.
    pub fn new(
        position: [f32; 3],
        packed_tail: [u32; 3],
    ) -> Result<Self, GaussianBlockPositionQ16Error> {
        if !position.iter().all(|value| value.is_finite()) {
            return Err(invalid("position", "position components must be finite"));
        }
        Ok(Self {
            position: position.map(canonical_zero),
            packed_tail,
        })
    }

    /// Canonical finite position.
    #[must_use]
    pub const fn position(self) -> [f32; 3] {
        self.position
    }

    /// Three uninterpreted packed words restored bit-exactly by the decoder.
    #[must_use]
    pub const fn packed_tail(self) -> [u32; 3] {
        self.packed_tail
    }
}

/// Conservatively bounds the Euclidean distance between two finite positions.
///
/// Every floating-point operation that can discard a positive remainder is
/// advanced by one `f64` ULP before the final outward `f32` conversion. This
/// matters when a much smaller component is lost while summing squared
/// differences: rounding only the final square root is not conservative.
pub fn gaussian_block_position_error_bound(
    first: [f32; 3],
    second: [f32; 3],
) -> Result<f32, GaussianBlockPositionQ16Error> {
    if !first
        .iter()
        .chain(&second)
        .all(|component| component.is_finite())
    {
        return Err(invalid(
            "positionError",
            "position-error inputs must be finite",
        ));
    }
    let mut squared_sum = 0.0_f64;
    for axis in 0..3 {
        let difference =
            upper_nonnegative_f64((f64::from(first[axis]) - f64::from(second[axis])).abs())?;
        let squared = upper_nonnegative_f64(difference * difference)?;
        squared_sum = upper_nonnegative_f64(squared_sum + squared)?;
    }
    let distance = upper_nonnegative_f64(sqrt_f64_v1(squared_sum))?;
    outward_nonnegative_f32(distance)
}

/// Canonical encoded resource and its outward-rounded maximum center error.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianBlockPositionQ16Encoding {
    bytes: Vec<u8>,
    max_position_error: f32,
}

impl GaussianBlockPositionQ16Encoding {
    /// Canonical uncompressed Page-resource bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the result and returns the canonical bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Outward-rounded maximum Euclidean center deviation from the inputs.
    #[must_use]
    pub const fn max_position_error(&self) -> f32 {
        self.max_position_error
    }
}

#[derive(Clone, Copy, Debug)]
struct PageLayout {
    splat_count: usize,
    block_count: usize,
    descriptor_start: usize,
    payload_start: usize,
    byte_length: usize,
}

impl PageLayout {
    fn plan(splat_count: u32) -> Result<Self, GaussianBlockPositionQ16Error> {
        let Some(byte_length) = gaussian_block_position_q16_page_bytes(splat_count) else {
            return Err(limit(
                "page",
                format!("splat count must be in 1..={GAUSSIAN_STREAM_MAX_PAGE_SPLATS}"),
            ));
        };
        let block_count = splat_count.div_ceil(GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY);
        let descriptor_start = GAUSSIAN_BLOCK_POSITION_Q16_HEADER_BYTES as usize;
        let descriptor_bytes = usize::try_from(
            u64::from(block_count) * u64::from(GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES),
        )
        .map_err(|_| limit("descriptors", "descriptor length does not fit this target"))?;
        let payload_start = descriptor_start
            .checked_add(descriptor_bytes)
            .ok_or_else(|| limit("page", "payload offset overflows usize"))?;
        Ok(Self {
            splat_count: splat_count as usize,
            block_count: block_count as usize,
            descriptor_start,
            payload_start,
            byte_length: usize::try_from(byte_length)
                .map_err(|_| limit("page", "page length does not fit this target"))?,
        })
    }

    fn descriptor_start(self, block: usize) -> usize {
        self.descriptor_start + block * GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES as usize
    }

    fn block_first_splat(block: usize) -> usize {
        block * GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY as usize
    }

    fn block_splat_count(self, block: usize) -> usize {
        (self.splat_count - Self::block_first_splat(block))
            .min(GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY as usize)
    }

    fn block_payload_start(self, block: usize) -> usize {
        self.payload_start
            + Self::block_first_splat(block) * GAUSSIAN_BLOCK_POSITION_Q16_RECORD_BYTES as usize
    }
}

#[derive(Clone, Copy, Debug)]
struct BlockDescriptor {
    minimum: [f32; 3],
    maximum: [f32; 3],
    splat_count: usize,
}

/// Encodes one canonical position-only block-q16 Page.
pub fn encode_gaussian_block_position_q16_page(
    records: &[GaussianBlockPositionQ16Record],
) -> Result<GaussianBlockPositionQ16Encoding, GaussianBlockPositionQ16Error> {
    let splat_count =
        u32::try_from(records.len()).map_err(|_| limit("records", "record count exceeds u32"))?;
    let layout = PageLayout::plan(splat_count)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(layout.byte_length)
        .map_err(|error| allocation("page", &error))?;
    bytes.resize(layout.byte_length, 0);
    encode_header(&mut bytes, layout);

    let mut max_position_error = 0.0_f32;
    for block in 0..layout.block_count {
        let first = PageLayout::block_first_splat(block);
        let count = layout.block_splat_count(block);
        let source = &records[first..first + count];
        let descriptor = descriptor_for_records(source);
        encode_descriptor(&mut bytes, layout, block, descriptor);
        let payload_start = layout.block_payload_start(block);
        let mut previous_position = [0_u16; 3];

        for (index, record) in source.iter().copied().enumerate() {
            let mut decoded_position = [0.0_f32; 3];
            for axis in 0..3 {
                let code = encode_position_component(
                    descriptor.minimum[axis],
                    descriptor.maximum[axis],
                    record.position[axis],
                );
                let delta = code.wrapping_sub(previous_position[axis]);
                previous_position[axis] = code;
                bytes[payload_start + (axis * 2) * count + index] = delta as u8;
                bytes[payload_start + (axis * 2 + 1) * count + index] = (delta >> 8) as u8;
                decoded_position[axis] = decode_position_component(
                    descriptor.minimum[axis],
                    descriptor.maximum[axis],
                    code,
                );
            }
            max_position_error = max_position_error.max(gaussian_block_position_error_bound(
                record.position,
                decoded_position,
            )?);

            for tail_word in 0..3 {
                for byte in 0..4 {
                    let plane = POSITION_PLANES + tail_word * 4 + byte;
                    bytes[payload_start + plane * count + index] =
                        (record.packed_tail[tail_word] >> (byte * 8)) as u8;
                }
            }
        }
    }

    Ok(GaussianBlockPositionQ16Encoding {
        bytes,
        max_position_error,
    })
}

/// Validated borrowed view of one position-only block-q16 Page.
#[derive(Clone, Debug)]
pub struct GaussianBlockPositionQ16PageView<'a> {
    bytes: &'a [u8],
    layout: PageLayout,
}

impl<'a> GaussianBlockPositionQ16PageView<'a> {
    /// Number of splats declared by the validated Page.
    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.layout.splat_count as u32
    }

    /// Canonical uncompressed resource bytes.
    #[must_use]
    pub const fn encoded_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Scalar-decodes each record without allocating an intermediate record
    /// array.
    ///
    /// Consumers can reserve their final runtime representation once from
    /// [`Self::splat_count`] and push records directly into it.
    pub fn for_each_record(
        &self,
        mut visit: impl FnMut(GaussianBlockPositionQ16Record),
    ) -> Result<(), GaussianBlockPositionQ16Error> {
        for block in 0..self.layout.block_count {
            let descriptor = parse_descriptor(self.bytes, self.layout, block)?;
            let payload_start = self.layout.block_payload_start(block);
            let count = descriptor.splat_count;
            let mut position_codes = [0_u16; 3];
            for index in 0..count {
                for (axis, code) in position_codes.iter_mut().enumerate() {
                    let low = self.bytes[payload_start + (axis * 2) * count + index];
                    let high = self.bytes[payload_start + (axis * 2 + 1) * count + index];
                    *code = code.wrapping_add(u16::from(low) | u16::from(high) << 8);
                }
                let position = std::array::from_fn(|axis| {
                    decode_position_component(
                        descriptor.minimum[axis],
                        descriptor.maximum[axis],
                        position_codes[axis],
                    )
                });
                let mut packed_tail = [0_u32; 3];
                for (tail_word, word) in packed_tail.iter_mut().enumerate() {
                    for byte in 0..4 {
                        let plane = POSITION_PLANES + tail_word * 4 + byte;
                        *word |= u32::from(self.bytes[payload_start + plane * count + index])
                            << (byte * 8);
                    }
                }
                visit(GaussianBlockPositionQ16Record {
                    position,
                    packed_tail,
                });
            }
        }
        Ok(())
    }

    /// Scalar-decodes all records into positions plus bit-exact packed tails.
    pub fn decode_records(
        &self,
    ) -> Result<Vec<GaussianBlockPositionQ16Record>, GaussianBlockPositionQ16Error> {
        let mut records = Vec::new();
        records
            .try_reserve_exact(self.layout.splat_count)
            .map_err(|error| allocation("records", &error))?;
        self.for_each_record(|record| records.push(record))?;
        Ok(records)
    }
}

/// Parses and fully validates one schema-bound position-only block-q16 Page.
pub fn parse_gaussian_block_position_q16_page(
    bytes: &[u8],
    splat_count: u32,
) -> Result<GaussianBlockPositionQ16PageView<'_>, GaussianBlockPositionQ16Error> {
    let layout = PageLayout::plan(splat_count)?;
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
    validate_header(bytes, layout)?;
    for block in 0..layout.block_count {
        let descriptor = parse_descriptor(bytes, layout, block)?;
        validate_constant_axes(bytes, layout, block, descriptor)?;
    }
    Ok(GaussianBlockPositionQ16PageView { bytes, layout })
}

fn descriptor_for_records(records: &[GaussianBlockPositionQ16Record]) -> BlockDescriptor {
    let mut minimum = [f32::INFINITY; 3];
    let mut maximum = [f32::NEG_INFINITY; 3];
    for record in records {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(record.position[axis]);
            maximum[axis] = maximum[axis].max(record.position[axis]);
        }
    }
    BlockDescriptor {
        minimum: minimum.map(canonical_zero),
        maximum: maximum.map(canonical_zero),
        splat_count: records.len(),
    }
}

fn encode_header(bytes: &mut [u8], layout: PageLayout) {
    bytes[0..8].copy_from_slice(PAGE_MAGIC);
    put_u16(bytes, 8, PAGE_VERSION_MAJOR);
    put_u16(bytes, 10, PAGE_VERSION_MINOR);
    put_u32(bytes, 12, GAUSSIAN_BLOCK_POSITION_Q16_HEADER_BYTES);
    put_u32(bytes, 16, layout.splat_count as u32);
    put_u32(bytes, 20, layout.block_count as u32);
    put_u16(bytes, 24, GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY as u16);
    bytes[26] = POSITION_BITS;
    bytes[27] = PACKED_TAIL_BYTES;
    put_u32(bytes, 28, GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES);
    put_u64(
        bytes,
        32,
        (layout.block_count * GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES as usize) as u64,
    );
    put_u64(
        bytes,
        40,
        (layout.splat_count * GAUSSIAN_BLOCK_POSITION_Q16_RECORD_BYTES as usize) as u64,
    );
}

fn validate_header(bytes: &[u8], layout: PageLayout) -> Result<(), GaussianBlockPositionQ16Error> {
    if &bytes[0..8] != PAGE_MAGIC {
        return Err(invalid("header/magic", "Page magic is invalid"));
    }
    if read_u16(bytes, 8) != PAGE_VERSION_MAJOR || read_u16(bytes, 10) != PAGE_VERSION_MINOR {
        return Err(invalid(
            "header/version",
            format!("only Page version {PAGE_VERSION_MAJOR}.{PAGE_VERSION_MINOR} is supported"),
        ));
    }
    if read_u32(bytes, 12) != GAUSSIAN_BLOCK_POSITION_Q16_HEADER_BYTES
        || read_u32(bytes, 16) != layout.splat_count as u32
        || read_u32(bytes, 20) != layout.block_count as u32
        || read_u16(bytes, 24) != GAUSSIAN_BLOCK_POSITION_Q16_CAPACITY as u16
        || bytes[26] != POSITION_BITS
        || bytes[27] != PACKED_TAIL_BYTES
        || read_u32(bytes, 28) != GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES
        || read_u64(bytes, 32)
            != (layout.block_count * GAUSSIAN_BLOCK_POSITION_Q16_DESCRIPTOR_BYTES as usize) as u64
        || read_u64(bytes, 40)
            != (layout.splat_count * GAUSSIAN_BLOCK_POSITION_Q16_RECORD_BYTES as usize) as u64
    {
        return Err(invalid(
            "header",
            "Page header fields do not match the canonical schema-derived layout",
        ));
    }
    if bytes[48..64].iter().any(|byte| *byte != 0) {
        return Err(invalid(
            "header/reserved",
            "reserved header bytes must be zero",
        ));
    }
    Ok(())
}

fn encode_descriptor(
    bytes: &mut [u8],
    layout: PageLayout,
    block: usize,
    descriptor: BlockDescriptor,
) {
    let start = layout.descriptor_start(block);
    for axis in 0..3 {
        put_f32(bytes, start + axis * 4, descriptor.minimum[axis]);
        put_f32(bytes, start + 12 + axis * 4, descriptor.maximum[axis]);
    }
    put_u16(bytes, start + 24, descriptor.splat_count as u16);
}

fn parse_descriptor(
    bytes: &[u8],
    layout: PageLayout,
    block: usize,
) -> Result<BlockDescriptor, GaussianBlockPositionQ16Error> {
    let start = layout.descriptor_start(block);
    let minimum = std::array::from_fn(|axis| read_f32(bytes, start + axis * 4));
    let maximum = std::array::from_fn(|axis| read_f32(bytes, start + 12 + axis * 4));
    for axis in 0..3 {
        if !is_canonical_finite(minimum[axis])
            || !is_canonical_finite(maximum[axis])
            || minimum[axis] > maximum[axis]
        {
            return Err(invalid(
                format!("descriptors/{block}/positionBounds/{axis}"),
                "bounds must be finite, ordered, and use canonical positive zero",
            ));
        }
    }
    let splat_count = usize::from(read_u16(bytes, start + 24));
    if splat_count != layout.block_splat_count(block) {
        return Err(invalid(
            format!("descriptors/{block}/splatCount"),
            format!(
                "block declares {splat_count} splats; canonical layout requires {}",
                layout.block_splat_count(block)
            ),
        ));
    }
    if bytes[start + 26..start + 32].iter().any(|byte| *byte != 0) {
        return Err(invalid(
            format!("descriptors/{block}/reserved"),
            "reserved descriptor bytes must be zero",
        ));
    }
    Ok(BlockDescriptor {
        minimum,
        maximum,
        splat_count,
    })
}

fn validate_constant_axes(
    bytes: &[u8],
    layout: PageLayout,
    block: usize,
    descriptor: BlockDescriptor,
) -> Result<(), GaussianBlockPositionQ16Error> {
    let payload_start = layout.block_payload_start(block);
    for axis in 0..3 {
        if descriptor.minimum[axis].to_bits() != descriptor.maximum[axis].to_bits() {
            continue;
        }
        let mut code = 0_u16;
        for index in 0..descriptor.splat_count {
            let low = bytes[payload_start + (axis * 2) * descriptor.splat_count + index];
            let high = bytes[payload_start + (axis * 2 + 1) * descriptor.splat_count + index];
            code = code.wrapping_add(u16::from(low) | u16::from(high) << 8);
            if code != 0 {
                return Err(invalid(
                    format!("blocks/{block}/positionCodes/{axis}/{index}"),
                    "constant-axis position codes must remain zero",
                ));
            }
        }
    }
    Ok(())
}

fn encode_position_component(minimum: f32, maximum: f32, value: f32) -> u16 {
    if minimum.to_bits() == maximum.to_bits() {
        return 0;
    }
    let normalized = ((f64::from(value) - f64::from(minimum))
        / (f64::from(maximum) - f64::from(minimum)))
    .clamp(0.0, 1.0);
    let coordinate = normalized * f64::from(POSITION_CODE_MAX);
    let lower = coordinate.floor() as u32;
    let upper = lower.saturating_add(1).min(POSITION_CODE_MAX);
    let lower_error = (f64::from(value)
        - f64::from(decode_position_component(minimum, maximum, lower as u16)))
    .abs();
    let upper_error = (f64::from(value)
        - f64::from(decode_position_component(minimum, maximum, upper as u16)))
    .abs();
    if upper_error < lower_error {
        upper as u16
    } else {
        lower as u16
    }
}

fn decode_position_component(minimum: f32, maximum: f32, code: u16) -> f32 {
    if minimum.to_bits() == maximum.to_bits() {
        return minimum;
    }
    let high_weight = f64::from(code);
    let low_weight = f64::from(POSITION_CODE_MAX - u32::from(code));
    let low_term = f64::from(minimum) * low_weight;
    let high_term = f64::from(maximum) * high_weight;
    canonical_zero(((low_term + high_term) / f64::from(POSITION_CODE_MAX)) as f32)
}

fn outward_nonnegative_f32(value: f64) -> Result<f32, GaussianBlockPositionQ16Error> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid(
            "maxPositionError",
            "maximum position error is not finite and non-negative",
        ));
    }
    let rounded = value as f32;
    if !rounded.is_finite() {
        return Err(limit(
            "maxPositionError",
            "maximum position error is not representable as finite f32",
        ));
    }
    if f64::from(rounded) >= value {
        return Ok(canonical_zero(rounded));
    }
    let next = if rounded == 0.0 {
        f32::from_bits(1)
    } else {
        f32::from_bits(rounded.to_bits() + 1)
    };
    if !next.is_finite() {
        return Err(limit(
            "maxPositionError",
            "outward-rounded maximum error exceeds finite f32",
        ));
    }
    Ok(next)
}

fn upper_nonnegative_f64(value: f64) -> Result<f64, GaussianBlockPositionQ16Error> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid(
            "positionError",
            "position-error intermediate is not finite and non-negative",
        ));
    }
    if value == 0.0 {
        return Ok(0.0);
    }
    let upper = f64::from_bits(value.to_bits() + 1);
    if !upper.is_finite() {
        return Err(limit(
            "positionError",
            "outward-rounded position-error intermediate exceeds finite f64",
        ));
    }
    Ok(upper)
}

#[inline]
fn canonical_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn is_canonical_finite(value: f32) -> bool {
    value.is_finite() && (value != 0.0 || value.to_bits() == 0)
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

fn put_f32(bytes: &mut [u8], offset: usize, value: f32) {
    put_u32(bytes, offset, value.to_bits());
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("fixed slice"))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed slice"))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("fixed slice"))
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(read_u32(bytes, offset))
}

fn limit(field: impl Into<String>, message: impl Into<String>) -> GaussianBlockPositionQ16Error {
    GaussianBlockPositionQ16Error::new(
        GaussianBlockPositionQ16ErrorCode::LimitExceeded,
        field,
        message,
    )
}

fn length(field: impl Into<String>, message: impl Into<String>) -> GaussianBlockPositionQ16Error {
    GaussianBlockPositionQ16Error::new(
        GaussianBlockPositionQ16ErrorCode::LengthMismatch,
        field,
        message,
    )
}

fn invalid(field: impl Into<String>, message: impl Into<String>) -> GaussianBlockPositionQ16Error {
    GaussianBlockPositionQ16Error::new(
        GaussianBlockPositionQ16ErrorCode::InvalidValue,
        field,
        message,
    )
}

fn allocation(
    field: &str,
    error: &std::collections::TryReserveError,
) -> GaussianBlockPositionQ16Error {
    GaussianBlockPositionQ16Error::new(
        GaussianBlockPositionQ16ErrorCode::AllocationFailed,
        field,
        format!("bounded allocation failed: {error}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn fixture() -> Vec<GaussianBlockPositionQ16Record> {
        vec![
            GaussianBlockPositionQ16Record::new(
                [0.0, 2.0, -1.0],
                [0x0102_0304, 0x1112_1314, 0x2122_2324],
            )
            .unwrap(),
            GaussianBlockPositionQ16Record::new(
                [0.5, 2.0, 0.0],
                [0x3132_3334, 0x4142_4344, 0x5152_5354],
            )
            .unwrap(),
            GaussianBlockPositionQ16Record::new(
                [1.0, 2.0, 1.0],
                [0x6162_6364, 0x7172_7374, 0x8182_8384],
            )
            .unwrap(),
        ]
    }

    #[test]
    fn canonical_wire_golden_roundtrips_with_outward_error() {
        let source = fixture();
        let encoded = encode_gaussian_block_position_q16_page(&source).unwrap();
        assert_eq!(encoded.bytes().len(), 150);
        assert_eq!(
            format!("{:x}", Sha256::digest(encoded.bytes())),
            "32cd726e02355bb37b3c82aedeeaf07d19a54efee5af0e439c8d5d92f6c8667f"
        );

        let parsed =
            parse_gaussian_block_position_q16_page(encoded.bytes(), source.len() as u32).unwrap();
        let decoded = parsed.decode_records().unwrap();
        assert_eq!(decoded.len(), source.len());
        for (actual, expected) in decoded.iter().zip(&source) {
            assert_eq!(actual.packed_tail(), expected.packed_tail());
        }
        assert_eq!(
            decoded[0].position().map(f32::to_bits),
            source[0].position().map(f32::to_bits)
        );
        assert_eq!(
            decoded[2].position().map(f32::to_bits),
            source[2].position().map(f32::to_bits)
        );

        let actual_max = source
            .iter()
            .zip(&decoded)
            .map(|(source, decoded)| {
                [0, 1, 2]
                    .into_iter()
                    .map(|axis| {
                        let delta = f64::from(source.position()[axis])
                            - f64::from(decoded.position()[axis]);
                        delta * delta
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0_f64, f64::max);
        assert!(f64::from(encoded.max_position_error()) >= actual_max);
        if encoded.max_position_error() > 0.0 {
            let previous = f32::from_bits(encoded.max_position_error().to_bits().saturating_sub(1));
            assert!(f64::from(previous) < actual_max);
        }
    }

    #[test]
    fn maximum_error_bound_survives_a_squared_component_lost_to_f64_rounding() {
        let power_80 = 2.0_f32.powi(80);
        let source = [
            GaussianBlockPositionQ16Record::new([0.0, 0.0, 0.0], [0; 3]).unwrap(),
            GaussianBlockPositionQ16Record::new([2.0_f32.powi(97), 131_070.0, 0.0], [0; 3])
                .unwrap(),
            GaussianBlockPositionQ16Record::new([power_80, 1.0, 0.0], [0; 3]).unwrap(),
        ];
        let encoded = encode_gaussian_block_position_q16_page(&source).unwrap();

        // The third record decodes to zero on both varying axes. Its exact
        // distance is sqrt(2^160 + 1), while round-to-nearest f64 loses the
        // `+1` and reports exactly 2^80.
        assert!(encoded.max_position_error() > power_80);
    }

    #[test]
    fn parser_rejects_noncanonical_structure_table_driven() {
        let encoded = encode_gaussian_block_position_q16_page(&fixture())
            .unwrap()
            .into_bytes();
        let mut cases = Vec::<(&str, Vec<u8>)>::new();

        let mut trailing = encoded.clone();
        trailing.push(0);
        cases.push(("trailing-byte", trailing));

        let mut header_reserved = encoded.clone();
        header_reserved[48] = 1;
        cases.push(("header-reserved", header_reserved));

        let mut header_count = encoded.clone();
        put_u32(&mut header_count, 16, 2);
        cases.push(("header-count", header_count));

        let mut descriptor_count = encoded.clone();
        put_u16(&mut descriptor_count, 64 + 24, 2);
        cases.push(("descriptor-count", descriptor_count));

        let mut descriptor_reserved = encoded.clone();
        descriptor_reserved[64 + 26] = 1;
        cases.push(("descriptor-reserved", descriptor_reserved));

        let mut constant_axis_code = encoded;
        let payload_start = 64 + 32;
        constant_axis_code[payload_start + 2 * 3] = 1;
        cases.push(("constant-axis-code", constant_axis_code));

        for (name, bytes) in cases {
            assert!(
                parse_gaussian_block_position_q16_page(&bytes, 3).is_err(),
                "{name} unexpectedly passed validation"
            );
        }
    }
}
