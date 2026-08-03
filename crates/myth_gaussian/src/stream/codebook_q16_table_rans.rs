//! Exact MGS-native rANS Resource envelope for Codebook-Q16 SharedTables.
//!
//! The canonical [`super::codebook_q16`] table keeps its validated floating-
//! point codebook prefix verbatim. Higher-order SH centroids are transposed
//! from label-major records into coefficient/channel planes. The encoder RDO-
//! selects one complete table transform: absolute `[R, G, B]` planes or the
//! reversible RGB chain `[R, G - R, B - G]`. Each plane independently chooses
//! between absolute and signed label-left prediction and between raw bytes and
//! a compact-model, four-lane rANS14 stream. Transform selection compares the
//! complete framed stream catalog and deterministically prefers RGB on ties.

use super::codebook_q16::{
    GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES, gaussian_codebook_q16_table_bytes,
    parse_gaussian_codebook_q16_table,
};
use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;

/// Fixed eight-byte magic of a `codebook-q16-table-rans-v1` Resource.
pub const GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_MAGIC_V1: [u8; 8] = *b"MGSTQR01";
/// Fixed envelope version encoded at byte offset 8.
pub const GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_VERSION_V1: u8 = 1;
/// Complete fixed header before the canonical codebook prefix.
pub const GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1: usize = 28;
/// rANS normalization precision frozen by the v1 byte contract.
pub const GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_SCALE_BITS_V1: u32 = 14;
/// Maximum coefficient/channel plane count (degree 3: 15 AC coefficients x RGB).
pub const GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_MAX_PLANES_V1: usize = 45;

const SCALE: u32 = 1 << GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_SCALE_BITS_V1;
const SCALE_MASK: u32 = SCALE - 1;
const RANS_L: u32 = 1 << 23;
const RANS_LANES: usize = 4;
const STREAM_DESCRIPTOR_BYTES: usize = 1 + 1 + 4 + 4;

/// Stable category for the native Codebook-Q16 SharedTable byte contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianCodebookQ16TableRansErrorCode {
    LimitExceeded,
    LengthMismatch,
    InvalidHeader,
    InvalidModel,
    InvalidStream,
    AllocationFailed,
    CodebookQ16,
}

impl GaussianCodebookQ16TableRansErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LimitExceeded => "limit-exceeded",
            Self::LengthMismatch => "length-mismatch",
            Self::InvalidHeader => "invalid-header",
            Self::InvalidModel => "invalid-model",
            Self::InvalidStream => "invalid-stream",
            Self::AllocationFailed => "allocation-failed",
            Self::CodebookQ16 => "codebook-q16",
        }
    }
}

/// Structured error from native SharedTable encoding or exact reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16TableRansError {
    code: GaussianCodebookQ16TableRansErrorCode,
    field: String,
    message: String,
}

impl GaussianCodebookQ16TableRansError {
    fn new(
        code: GaussianCodebookQ16TableRansErrorCode,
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
    pub const fn code(&self) -> GaussianCodebookQ16TableRansErrorCode {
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

impl fmt::Display for GaussianCodebookQ16TableRansError {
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

impl Error for GaussianCodebookQ16TableRansError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum PlaneTransform {
    RgbChain = 0,
    Absolute = 1,
}

impl PlaneTransform {
    fn parse(value: u8, field: &str) -> Result<Self, GaussianCodebookQ16TableRansError> {
        match value {
            0 => Ok(Self::RgbChain),
            1 => Ok(Self::Absolute),
            _ => Err(header(field, format!("unknown plane transform {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum StreamMode {
    Raw = 0,
    Rans = 1,
}

impl StreamMode {
    fn parse(value: u8, field: &str) -> Result<Self, GaussianCodebookQ16TableRansError> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Rans),
            _ => Err(stream(field, format!("unknown stream mode {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum LabelPredictor {
    None = 0,
    LinearSignedFold = 1,
}

impl LabelPredictor {
    fn parse(value: u8, field: &str) -> Result<Self, GaussianCodebookQ16TableRansError> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::LinearSignedFold),
            _ => Err(stream(field, format!("unknown label predictor {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum FrequencyModelEncoding {
    DenseUleb = 0,
    SparseBitmapUleb = 1,
}

impl FrequencyModelEncoding {
    fn parse(value: u8, field: &str) -> Result<Self, GaussianCodebookQ16TableRansError> {
        match value {
            0 => Ok(Self::DenseUleb),
            1 => Ok(Self::SparseBitmapUleb),
            _ => Err(model(
                field,
                format!("unknown frequency-model encoding {value}"),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TableShape {
    entry_count: usize,
    canonical_bytes: usize,
    prefix_bytes: usize,
    plane_count: usize,
}

impl TableShape {
    fn plan(palette_count: u32, sh_degree: u8) -> Result<Self, GaussianCodebookQ16TableRansError> {
        if !(1..=3).contains(&sh_degree) {
            return Err(limit(
                "shDegree",
                "codebook-q16-table-rans-v1 requires SH degree 1..=3",
            ));
        }
        let canonical_bytes = gaussian_codebook_q16_table_bytes(palette_count, sh_degree)
            .ok_or_else(|| {
                limit(
                    "paletteCount",
                    "palette count must be in 1..=65536 for SH degree 1..=3",
                )
            })?;
        let canonical_bytes = usize::try_from(canonical_bytes).map_err(|_| {
            limit(
                "canonicalByteLength",
                "canonical table length cannot be represented on this target",
            )
        })?;
        let entry_count = usize::try_from(palette_count).map_err(|_| {
            limit(
                "paletteCount",
                "palette count cannot be represented on this target",
            )
        })?;
        let prefix_bytes = 3 * GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES * 4;
        let ac_count = (usize::from(sh_degree) + 1).pow(2) - 1;
        let plane_count = ac_count.checked_mul(3).ok_or_else(|| {
            limit(
                "streamCount",
                "coefficient/channel plane count overflowed usize",
            )
        })?;
        debug_assert!(plane_count <= GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_MAX_PLANES_V1);
        Ok(Self {
            entry_count,
            canonical_bytes,
            prefix_bytes,
            plane_count,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EncodedStream {
    mode: StreamMode,
    predictor: LabelPredictor,
    decoded_length: u32,
    frequencies: Option<[u16; 256]>,
    payload: Vec<u8>,
}

impl EncodedStream {
    fn framed_length(&self) -> usize {
        let model_bytes = self.frequencies.as_ref().map_or(0, |frequencies| {
            1 + frequency_model_payload_length(
                frequencies,
                select_frequency_model_encoding(frequencies),
            )
        });
        STREAM_DESCRIPTOR_BYTES + model_bytes + self.payload.len()
    }

    fn write_to(&self, output: &mut Vec<u8>) {
        output.push(self.mode as u8);
        output.push(self.predictor as u8);
        output.extend_from_slice(&self.decoded_length.to_le_bytes());
        output.extend_from_slice(
            &u32::try_from(self.payload.len())
                .expect("schema-bounded table plane payload fits u32")
                .to_le_bytes(),
        );
        if let Some(frequencies) = &self.frequencies {
            let encoding = select_frequency_model_encoding(frequencies);
            output.push(encoding as u8);
            write_frequency_model(frequencies, encoding, output);
        }
        output.extend_from_slice(&self.payload);
    }
}

/// Encodes one validated canonical `myth-codebook-q16-v1` SharedTable.
///
/// The returned Resource envelope is deterministic for identical canonical
/// bytes and schema context. The specialized encoding intentionally accepts
/// only higher-order SH tables (degree 1 through 3).
pub fn encode_gaussian_codebook_q16_table_rans_v1(
    canonical_table: &[u8],
    palette_count: u32,
    sh_degree: u8,
) -> Result<Vec<u8>, GaussianCodebookQ16TableRansError> {
    let shape = TableShape::plan(palette_count, sh_degree)?;
    if canonical_table.len() != shape.canonical_bytes {
        return Err(length(
            "canonicalTable",
            format!(
                "canonical table has {} bytes; expected {}",
                canonical_table.len(),
                shape.canonical_bytes
            ),
        ));
    }
    parse_gaussian_codebook_q16_table(canonical_table, sh_degree, palette_count)
        .map_err(|error| codebook("canonicalTable", &error))?;

    let rgb_streams = encode_plane_catalog(&centroid_planes(
        canonical_table,
        shape,
        PlaneTransform::RgbChain,
    )?)?;
    let rgb_length = stream_catalog_framed_length(&rgb_streams)?;
    let absolute_streams = encode_plane_catalog(&centroid_planes(
        canonical_table,
        shape,
        PlaneTransform::Absolute,
    )?)?;
    let absolute_length = stream_catalog_framed_length(&absolute_streams)?;
    // Both candidates share the fixed header and canonical prefix. Compare the
    // complete per-stream framing and retain RGB on an exact tie so correlated
    // tables preserve their existing transform-0 bytes.
    let (transform, streams, stream_bytes) = if absolute_length < rgb_length {
        (PlaneTransform::Absolute, absolute_streams, absolute_length)
    } else {
        (PlaneTransform::RgbChain, rgb_streams, rgb_length)
    };
    let capacity = GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1
        .checked_add(shape.prefix_bytes)
        .and_then(|length| length.checked_add(stream_bytes))
        .ok_or_else(|| {
            limit(
                "resource",
                "encoded SharedTable Resource length overflowed usize",
            )
        })?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|error| allocation("resource", &error))?;
    output.extend_from_slice(&GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_MAGIC_V1);
    output.push(GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_VERSION_V1);
    output.push(sh_degree);
    output.push(transform as u8);
    output.push(0);
    output.extend_from_slice(&palette_count.to_le_bytes());
    output.extend_from_slice(
        &u32::try_from(shape.canonical_bytes)
            .expect("schema-bounded canonical table length fits u32")
            .to_le_bytes(),
    );
    output.extend_from_slice(
        &u32::try_from(shape.prefix_bytes)
            .expect("fixed canonical table prefix fits u32")
            .to_le_bytes(),
    );
    output.extend_from_slice(
        &u16::try_from(shape.plane_count)
            .expect("degree-3 table has only 45 planes")
            .to_le_bytes(),
    );
    output.extend_from_slice(&0_u16.to_le_bytes());
    output.extend_from_slice(&canonical_table[..shape.prefix_bytes]);
    for stream in &streams {
        stream.write_to(&mut output);
    }
    debug_assert_eq!(output.len(), capacity);
    Ok(output)
}

/// Restores one exact canonical `myth-codebook-q16-v1` SharedTable.
///
/// `palette_count` and `sh_degree` are authoritative manifest context. The
/// decoder rejects envelopes whose duplicated context, canonical length,
/// prefix length, plane catalog, or trailing bytes disagree with that binding.
pub fn decode_gaussian_codebook_q16_table_rans_v1(
    resource: &[u8],
    palette_count: u32,
    sh_degree: u8,
) -> Result<Vec<u8>, GaussianCodebookQ16TableRansError> {
    let shape = TableShape::plan(palette_count, sh_degree)?;
    let mut cursor = Cursor::new(resource);
    if cursor.take(8, "magic")? != GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_MAGIC_V1 {
        return Err(header("magic", "native SharedTable magic is invalid"));
    }
    let version = cursor.u8("version")?;
    if version != GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_VERSION_V1 {
        return Err(header(
            "version",
            format!("unsupported native SharedTable version {version}"),
        ));
    }
    let stored_degree = cursor.u8("shDegree")?;
    if stored_degree != sh_degree {
        return Err(header(
            "shDegree",
            format!("envelope SH degree {stored_degree} does not match bound degree {sh_degree}"),
        ));
    }
    let transform = PlaneTransform::parse(cursor.u8("transform")?, "transform")?;
    if cursor.u8("reserved0")? != 0 {
        return Err(header("reserved0", "reserved header byte must be zero"));
    }
    let stored_count = cursor.u32("paletteCount")?;
    if stored_count != palette_count {
        return Err(header(
            "paletteCount",
            format!(
                "envelope palette count {stored_count} does not match bound count {palette_count}"
            ),
        ));
    }
    let stored_length = usize::try_from(cursor.u32("canonicalByteLength")?).map_err(|_| {
        limit(
            "canonicalByteLength",
            "canonical length cannot be represented on this target",
        )
    })?;
    if stored_length != shape.canonical_bytes {
        return Err(header(
            "canonicalByteLength",
            format!(
                "envelope canonical length {stored_length} does not match schema length {}",
                shape.canonical_bytes
            ),
        ));
    }
    let stored_prefix = usize::try_from(cursor.u32("prefixByteLength")?).map_err(|_| {
        limit(
            "prefixByteLength",
            "prefix length cannot be represented on this target",
        )
    })?;
    if stored_prefix != shape.prefix_bytes {
        return Err(header(
            "prefixByteLength",
            format!(
                "envelope prefix length {stored_prefix} does not match schema length {}",
                shape.prefix_bytes
            ),
        ));
    }
    let stored_planes = usize::from(cursor.u16("streamCount")?);
    if stored_planes != shape.plane_count {
        return Err(header(
            "streamCount",
            format!(
                "envelope has {stored_planes} planes; expected {}",
                shape.plane_count
            ),
        ));
    }
    if cursor.u16("reserved1")? != 0 {
        return Err(header("reserved1", "reserved header bits must be zero"));
    }

    let prefix = cursor.take(shape.prefix_bytes, "codebookPrefix")?;
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(shape.plane_count)
        .map_err(|error| allocation("planes", &error))?;
    for stream_index in 0..shape.plane_count {
        planes.push(decode_plane(&mut cursor, shape.entry_count, stream_index)?);
    }
    if !cursor.is_empty() {
        return Err(length(
            "resource",
            format!("Resource has {} trailing bytes", cursor.remaining()),
        ));
    }
    if transform == PlaneTransform::RgbChain {
        inverse_rgb_chain(&mut planes, shape)?;
    }

    let mut canonical = Vec::new();
    canonical
        .try_reserve_exact(shape.canonical_bytes)
        .map_err(|error| allocation("canonicalTable", &error))?;
    canonical.extend_from_slice(prefix);
    for label in 0..shape.entry_count {
        for plane in &planes {
            canonical.push(plane[label]);
        }
    }
    if canonical.len() != shape.canonical_bytes {
        return Err(length(
            "canonicalTable",
            format!(
                "reconstructed {} bytes; expected {}",
                canonical.len(),
                shape.canonical_bytes
            ),
        ));
    }
    parse_gaussian_codebook_q16_table(&canonical, sh_degree, palette_count)
        .map_err(|error| codebook("canonicalTable", &error))?;
    Ok(canonical)
}

fn centroid_planes(
    canonical: &[u8],
    shape: TableShape,
    transform: PlaneTransform,
) -> Result<Vec<Vec<u8>>, GaussianCodebookQ16TableRansError> {
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(shape.plane_count)
        .map_err(|error| allocation("planes", &error))?;
    for _ in 0..shape.plane_count {
        let mut plane = Vec::new();
        plane
            .try_reserve_exact(shape.entry_count)
            .map_err(|error| allocation("plane", &error))?;
        planes.push(plane);
    }
    let ac_count = shape.plane_count / 3;
    let centroids = canonical
        .get(shape.prefix_bytes..)
        .ok_or_else(|| length("canonicalTable", "canonical table lacks centroid bytes"))?;
    for label in 0..shape.entry_count {
        for coefficient in 0..ac_count {
            let source = label
                .checked_mul(ac_count)
                .and_then(|index| index.checked_add(coefficient))
                .and_then(|index| index.checked_mul(3))
                .ok_or_else(|| limit("centroids", "centroid offset overflowed usize"))?;
            let end = source
                .checked_add(3)
                .ok_or_else(|| limit("centroids", "centroid range overflowed usize"))?;
            let rgb = centroids
                .get(source..end)
                .ok_or_else(|| length("centroids", "canonical centroid payload is truncated"))?;
            let plane = coefficient * 3;
            match transform {
                PlaneTransform::RgbChain => {
                    planes[plane].push(rgb[0]);
                    planes[plane + 1].push(rgb[1].wrapping_sub(rgb[0]));
                    planes[plane + 2].push(rgb[2].wrapping_sub(rgb[1]));
                }
                PlaneTransform::Absolute => {
                    planes[plane].push(rgb[0]);
                    planes[plane + 1].push(rgb[1]);
                    planes[plane + 2].push(rgb[2]);
                }
            }
        }
    }
    Ok(planes)
}

fn encode_plane_catalog(
    planes: &[Vec<u8>],
) -> Result<Vec<EncodedStream>, GaussianCodebookQ16TableRansError> {
    planes
        .iter()
        .enumerate()
        .map(|(index, plane)| encode_plane(plane, index))
        .collect()
}

fn stream_catalog_framed_length(
    streams: &[EncodedStream],
) -> Result<usize, GaussianCodebookQ16TableRansError> {
    streams.iter().try_fold(0_usize, |total, stream| {
        total.checked_add(stream.framed_length()).ok_or_else(|| {
            limit(
                "streams",
                "encoded SharedTable stream catalog length overflowed usize",
            )
        })
    })
}

fn inverse_rgb_chain(
    planes: &mut [Vec<u8>],
    shape: TableShape,
) -> Result<(), GaussianCodebookQ16TableRansError> {
    if planes.len() != shape.plane_count || !planes.len().is_multiple_of(3) {
        return Err(stream(
            "planes",
            "native SharedTable has an invalid RGB plane catalog",
        ));
    }
    for coefficient in 0..planes.len() / 3 {
        let start = coefficient * 3;
        let (head, tail) = planes.split_at_mut(start + 1);
        let red = &head[start];
        let (green_slice, blue_slice) = tail.split_at_mut(1);
        let green = &mut green_slice[0];
        let blue = &mut blue_slice[0];
        if red.len() != shape.entry_count
            || green.len() != shape.entry_count
            || blue.len() != shape.entry_count
        {
            return Err(stream(
                format!("streams/{start}"),
                "RGB chain planes have inconsistent lengths",
            ));
        }
        for label in 0..shape.entry_count {
            green[label] = green[label].wrapping_add(red[label]);
            blue[label] = blue[label].wrapping_add(green[label]);
        }
    }
    Ok(())
}

fn encode_plane(
    bytes: &[u8],
    stream_index: usize,
) -> Result<EncodedStream, GaussianCodebookQ16TableRansError> {
    let mut best = encode_stream(bytes, LabelPredictor::None, stream_index)?;
    let predicted = fold_label_left(bytes);
    let candidate = encode_stream(&predicted, LabelPredictor::LinearSignedFold, stream_index)?;
    if (
        candidate.framed_length(),
        candidate.predictor,
        candidate.mode,
    ) < (best.framed_length(), best.predictor, best.mode)
    {
        best = candidate;
    }
    Ok(best)
}

fn encode_stream(
    bytes: &[u8],
    predictor: LabelPredictor,
    stream_index: usize,
) -> Result<EncodedStream, GaussianCodebookQ16TableRansError> {
    let decoded_length = u32::try_from(bytes.len()).map_err(|_| {
        limit(
            format!("streams/{stream_index}/decodedLength"),
            "plane length exceeds u32",
        )
    })?;
    let mut best = EncodedStream {
        mode: StreamMode::Raw,
        predictor,
        decoded_length,
        frequencies: None,
        payload: bytes.to_vec(),
    };
    let (frequencies, payload) = rans_encode(bytes, stream_index)?;
    let candidate = EncodedStream {
        mode: StreamMode::Rans,
        predictor,
        decoded_length,
        frequencies: Some(frequencies),
        payload,
    };
    if (candidate.framed_length(), candidate.mode) < (best.framed_length(), best.mode) {
        best = candidate;
    }
    Ok(best)
}

fn decode_plane(
    cursor: &mut Cursor<'_>,
    expected_length: usize,
    stream_index: usize,
) -> Result<Vec<u8>, GaussianCodebookQ16TableRansError> {
    let base = format!("streams/{stream_index}");
    let mode = StreamMode::parse(cursor.u8(&format!("{base}/mode"))?, &format!("{base}/mode"))?;
    let predictor = LabelPredictor::parse(
        cursor.u8(&format!("{base}/predictor"))?,
        &format!("{base}/predictor"),
    )?;
    let decoded_length =
        usize::try_from(cursor.u32(&format!("{base}/decodedLength"))?).map_err(|_| {
            limit(
                format!("{base}/decodedLength"),
                "decoded plane length cannot be represented on this target",
            )
        })?;
    if decoded_length != expected_length {
        return Err(stream(
            format!("{base}/decodedLength"),
            format!("plane declares {decoded_length} bytes; expected {expected_length}"),
        ));
    }
    let payload_length =
        usize::try_from(cursor.u32(&format!("{base}/payloadLength"))?).map_err(|_| {
            limit(
                format!("{base}/payloadLength"),
                "payload length cannot be represented on this target",
            )
        })?;
    let frequencies = match mode {
        StreamMode::Raw => None,
        StreamMode::Rans => {
            let field = format!("{base}/model");
            let encoding = FrequencyModelEncoding::parse(cursor.u8(&field)?, &field)?;
            Some(read_frequency_model(cursor, encoding, &field)?)
        }
    };
    let payload = cursor.take(payload_length, &format!("{base}/payload"))?;
    let mut decoded = match mode {
        StreamMode::Raw => {
            if payload_length != decoded_length {
                return Err(stream(
                    format!("{base}/payloadLength"),
                    "raw payload length must equal its decoded length",
                ));
            }
            payload.to_vec()
        }
        StreamMode::Rans => rans_decode(
            payload,
            frequencies.as_ref().expect("rANS stream has a model"),
            decoded_length,
            stream_index,
        )?,
    };
    if predictor == LabelPredictor::LinearSignedFold {
        inverse_label_left(&mut decoded);
    }
    Ok(decoded)
}

fn fold_label_left(bytes: &[u8]) -> Vec<u8> {
    let mut previous = 0_u8;
    bytes
        .iter()
        .map(|&value| {
            let signed = value.wrapping_sub(previous).cast_signed();
            previous = value;
            ((i16::from(signed) << 1) ^ (i16::from(signed) >> 7)) as u8
        })
        .collect()
}

fn inverse_label_left(bytes: &mut [u8]) {
    let mut previous = 0_u8;
    for folded in bytes {
        let signed = (*folded >> 1).cast_signed() ^ (-(*folded & 1).cast_signed());
        let value = previous.wrapping_add(signed.cast_unsigned());
        *folded = value;
        previous = value;
    }
}

fn rans_encode(
    bytes: &[u8],
    stream_index: usize,
) -> Result<([u16; 256], Vec<u8>), GaussianCodebookQ16TableRansError> {
    let frequencies = normalized_frequencies(bytes, stream_index)?;
    let cumulative = cumulative_frequencies(&frequencies);
    let mut states = [RANS_L; RANS_LANES];
    let mut renormalized = Vec::new();
    renormalized
        .try_reserve(bytes.len())
        .map_err(|error| allocation(format!("streams/{stream_index}/payload"), &error))?;
    for (index, &byte) in bytes.iter().enumerate().rev() {
        let lane = index & (RANS_LANES - 1);
        let frequency = u32::from(frequencies[usize::from(byte)]);
        debug_assert_ne!(frequency, 0);
        let start = u32::from(cumulative[usize::from(byte)]);
        let maximum = ((RANS_L >> GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_SCALE_BITS_V1) << 8)
            .checked_mul(frequency)
            .ok_or_else(|| {
                limit(
                    format!("streams/{stream_index}/payload"),
                    "rANS renormalization bound overflowed u32",
                )
            })?;
        let state = &mut states[lane];
        while *state >= maximum {
            renormalized.push(*state as u8);
            *state >>= 8;
        }
        *state = ((*state / frequency) << GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_SCALE_BITS_V1)
            + (*state % frequency)
            + start;
    }
    renormalized.reverse();
    let payload_length = RANS_LANES
        .checked_mul(4)
        .and_then(|prefix| prefix.checked_add(renormalized.len()))
        .ok_or_else(|| {
            limit(
                format!("streams/{stream_index}/payload"),
                "rANS payload length overflowed usize",
            )
        })?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(payload_length)
        .map_err(|error| allocation(format!("streams/{stream_index}/payload"), &error))?;
    for state in states {
        payload.extend_from_slice(&state.to_le_bytes());
    }
    payload.extend_from_slice(&renormalized);
    Ok((frequencies, payload))
}

fn rans_decode(
    payload: &[u8],
    frequencies: &[u16; 256],
    decoded_length: usize,
    stream_index: usize,
) -> Result<Vec<u8>, GaussianCodebookQ16TableRansError> {
    let field = format!("streams/{stream_index}/payload");
    validate_frequencies(frequencies, &format!("streams/{stream_index}/model"))?;
    if payload.len() < RANS_LANES * 4 {
        return Err(stream(
            &field,
            "rANS payload is truncated before its four lane states",
        ));
    }
    let cumulative = cumulative_frequencies(frequencies);
    let mut symbols = Vec::new();
    symbols
        .try_reserve_exact(SCALE as usize)
        .map_err(|error| allocation(format!("streams/{stream_index}/decodeTable"), &error))?;
    symbols.resize(SCALE as usize, 0_u8);
    for symbol in 0..256 {
        let start = usize::from(cumulative[symbol]);
        let end = start + usize::from(frequencies[symbol]);
        symbols[start..end].fill(symbol as u8);
    }
    let mut states = [0_u32; RANS_LANES];
    for (lane, state) in states.iter_mut().enumerate() {
        let start = lane * 4;
        *state = u32::from_le_bytes(
            payload[start..start + 4]
                .try_into()
                .expect("checked rANS lane state has four bytes"),
        );
        if *state < RANS_L {
            return Err(stream(
                &field,
                format!("rANS lane {lane} starts below its normalization lower bound"),
            ));
        }
    }
    let mut payload_cursor = RANS_LANES * 4;
    let mut output = Vec::new();
    output
        .try_reserve_exact(decoded_length)
        .map_err(|error| allocation(format!("streams/{stream_index}/decoded"), &error))?;
    for index in 0..decoded_length {
        let state = &mut states[index & (RANS_LANES - 1)];
        let slot = *state & SCALE_MASK;
        let symbol = symbols[slot as usize];
        output.push(symbol);
        let frequency = u32::from(frequencies[usize::from(symbol)]);
        let start = u32::from(cumulative[usize::from(symbol)]);
        *state = frequency
            .checked_mul(*state >> GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_SCALE_BITS_V1)
            .and_then(|base| base.checked_add(slot - start))
            .ok_or_else(|| stream(&field, "rANS state transition overflowed u32"))?;
        while *state < RANS_L {
            let byte = payload.get(payload_cursor).copied().ok_or_else(|| {
                stream(&field, "rANS payload is truncated during renormalization")
            })?;
            payload_cursor += 1;
            *state = (*state << 8) | u32::from(byte);
        }
    }
    if payload_cursor != payload.len() {
        return Err(stream(
            &field,
            format!(
                "rANS payload has {} trailing bytes",
                payload.len() - payload_cursor
            ),
        ));
    }
    if states.iter().any(|&state| state != RANS_L) {
        return Err(stream(&field, "rANS final lane state is noncanonical"));
    }
    Ok(output)
}

fn normalized_frequencies(
    bytes: &[u8],
    stream_index: usize,
) -> Result<[u16; 256], GaussianCodebookQ16TableRansError> {
    if bytes.is_empty() {
        return Err(model(
            format!("streams/{stream_index}/model"),
            "cannot build an rANS model for an empty plane",
        ));
    }
    let mut counts = [0_u64; 256];
    for &byte in bytes {
        counts[usize::from(byte)] += 1;
    }
    let total = u64::try_from(bytes.len()).map_err(|_| {
        limit(
            format!("streams/{stream_index}/model"),
            "plane length cannot be represented as u64",
        )
    })?;
    let nonzero_count = counts.iter().filter(|&&count| count != 0).count();
    let nonzero = u64::try_from(nonzero_count).map_err(|_| {
        limit(
            format!("streams/{stream_index}/model"),
            "nonzero symbol count cannot be represented as u64",
        )
    })?;
    let remaining = u64::from(SCALE).checked_sub(nonzero).ok_or_else(|| {
        model(
            format!("streams/{stream_index}/model"),
            "rANS model has more symbols than normalization slots",
        )
    })?;
    let mut frequencies = [0_u16; 256];
    let mut remainders = Vec::new();
    remainders
        .try_reserve_exact(nonzero_count)
        .map_err(|error| allocation(format!("streams/{stream_index}/model"), &error))?;
    let mut assigned = 0_u64;
    for (symbol, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let scaled = count.checked_mul(remaining).ok_or_else(|| {
            limit(
                format!("streams/{stream_index}/model"),
                "rANS frequency normalization overflowed u64",
            )
        })?;
        let extra = scaled / total;
        frequencies[symbol] = u16::try_from(1 + extra).map_err(|_| {
            limit(
                format!("streams/{stream_index}/model"),
                "normalized rANS frequency exceeds u16",
            )
        })?;
        assigned = assigned.checked_add(extra).ok_or_else(|| {
            limit(
                format!("streams/{stream_index}/model"),
                "normalized rANS frequency sum overflowed u64",
            )
        })?;
        remainders.push((scaled % total, symbol));
    }
    let leftover = remaining.checked_sub(assigned).ok_or_else(|| {
        model(
            format!("streams/{stream_index}/model"),
            "rANS normalization assigned more than its available frequency budget",
        )
    })?;
    let leftover = usize::try_from(leftover).map_err(|_| {
        limit(
            format!("streams/{stream_index}/model"),
            "rANS leftover frequency cannot be represented on this target",
        )
    })?;
    remainders.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    if leftover > remainders.len() {
        return Err(model(
            format!("streams/{stream_index}/model"),
            "rANS normalization produced too many leftover units",
        ));
    }
    for &(_, symbol) in remainders.iter().take(leftover) {
        frequencies[symbol] = frequencies[symbol].checked_add(1).ok_or_else(|| {
            limit(
                format!("streams/{stream_index}/model"),
                "normalized rANS frequency overflowed u16",
            )
        })?;
    }
    validate_frequencies(&frequencies, &format!("streams/{stream_index}/model"))?;
    Ok(frequencies)
}

fn validate_frequencies(
    frequencies: &[u16; 256],
    field: &str,
) -> Result<(), GaussianCodebookQ16TableRansError> {
    let sum = frequencies.iter().try_fold(0_u32, |sum, &frequency| {
        sum.checked_add(u32::from(frequency))
            .ok_or_else(|| model(field, "rANS frequency sum overflowed u32"))
    })?;
    if sum != SCALE {
        return Err(model(
            field,
            format!("rANS frequencies sum to {sum}; expected {SCALE}"),
        ));
    }
    Ok(())
}

fn cumulative_frequencies(frequencies: &[u16; 256]) -> [u16; 256] {
    let mut cumulative = [0_u16; 256];
    let mut next = 0_u16;
    for (slot, &frequency) in cumulative.iter_mut().zip(frequencies) {
        *slot = next;
        next = next
            .checked_add(frequency)
            .expect("validated rANS cumulative frequency fits u16");
    }
    cumulative
}

fn compact_uleb_length(value: u16) -> usize {
    if value < 1 << 7 {
        1
    } else if value < 1 << 14 {
        2
    } else {
        3
    }
}

fn write_compact_uleb(mut value: u16, output: &mut Vec<u8>) {
    loop {
        let byte = value as u8 & 0x7f;
        value >>= 7;
        if value == 0 {
            output.push(byte);
            return;
        }
        output.push(byte | 0x80);
    }
}

fn read_compact_uleb(
    cursor: &mut Cursor<'_>,
    symbol: usize,
    field: &str,
) -> Result<u16, GaussianCodebookQ16TableRansError> {
    let mut value = 0_u32;
    for index in 0..3 {
        let byte = cursor.u8(field)?;
        value |= u32::from(byte & 0x7f) << (index * 7);
        if byte & 0x80 == 0 {
            if index != 0 && byte == 0 {
                return Err(model(
                    field,
                    format!("frequency {symbol} has a noncanonical compact encoding"),
                ));
            }
            if value > SCALE {
                return Err(model(
                    field,
                    format!("frequency {symbol} exceeds the normalization total"),
                ));
            }
            return u16::try_from(value)
                .map_err(|_| model(field, format!("frequency {symbol} exceeds u16")));
        }
    }
    Err(model(
        field,
        format!("frequency {symbol} has an overlong compact encoding"),
    ))
}

fn dense_frequency_model_length(frequencies: &[u16; 256]) -> usize {
    frequencies[..255]
        .iter()
        .map(|&frequency| compact_uleb_length(frequency))
        .sum()
}

fn sparse_frequency_model_length(frequencies: &[u16; 256]) -> usize {
    let mut present = frequencies
        .iter()
        .enumerate()
        .filter(|&(_, &frequency)| frequency != 0)
        .peekable();
    let mut length = 32;
    while let Some((_, &frequency)) = present.next() {
        if present.peek().is_some() {
            length += compact_uleb_length(frequency);
        }
    }
    length
}

fn select_frequency_model_encoding(frequencies: &[u16; 256]) -> FrequencyModelEncoding {
    [
        (
            dense_frequency_model_length(frequencies),
            FrequencyModelEncoding::DenseUleb,
        ),
        (
            sparse_frequency_model_length(frequencies),
            FrequencyModelEncoding::SparseBitmapUleb,
        ),
    ]
    .into_iter()
    .min()
    .expect("frequency model candidate set is nonempty")
    .1
}

fn frequency_model_payload_length(
    frequencies: &[u16; 256],
    encoding: FrequencyModelEncoding,
) -> usize {
    match encoding {
        FrequencyModelEncoding::DenseUleb => dense_frequency_model_length(frequencies),
        FrequencyModelEncoding::SparseBitmapUleb => sparse_frequency_model_length(frequencies),
    }
}

fn write_frequency_model(
    frequencies: &[u16; 256],
    encoding: FrequencyModelEncoding,
    output: &mut Vec<u8>,
) {
    match encoding {
        FrequencyModelEncoding::DenseUleb => {
            for &frequency in &frequencies[..255] {
                write_compact_uleb(frequency, output);
            }
        }
        FrequencyModelEncoding::SparseBitmapUleb => {
            let mut bitmap = [0_u8; 32];
            let last_present = frequencies
                .iter()
                .rposition(|&frequency| frequency != 0)
                .expect("validated rANS model has at least one symbol");
            for (symbol, &frequency) in frequencies.iter().enumerate() {
                if frequency != 0 {
                    bitmap[symbol / 8] |= 1 << (symbol % 8);
                }
            }
            output.extend_from_slice(&bitmap);
            for (symbol, &frequency) in frequencies.iter().enumerate() {
                if frequency != 0 && symbol != last_present {
                    write_compact_uleb(frequency, output);
                }
            }
        }
    }
}

fn read_frequency_model(
    cursor: &mut Cursor<'_>,
    encoding: FrequencyModelEncoding,
    field: &str,
) -> Result<[u16; 256], GaussianCodebookQ16TableRansError> {
    let mut frequencies = [0_u16; 256];
    let mut partial_sum = 0_u32;
    match encoding {
        FrequencyModelEncoding::DenseUleb => {
            for (symbol, frequency) in frequencies[..255].iter_mut().enumerate() {
                let value = read_compact_uleb(cursor, symbol, field)?;
                partial_sum = partial_sum
                    .checked_add(u32::from(value))
                    .ok_or_else(|| model(field, "rANS compact model sum overflowed u32"))?;
                if partial_sum > SCALE {
                    return Err(model(
                        field,
                        "rANS compact model exceeds the normalization total",
                    ));
                }
                *frequency = value;
            }
            frequencies[255] =
                u16::try_from(SCALE - partial_sum).expect("rANS residual frequency fits u16");
        }
        FrequencyModelEncoding::SparseBitmapUleb => {
            let bitmap = cursor.take(32, field)?;
            let last = (0..256)
                .rfind(|&symbol| bitmap[symbol / 8] & (1 << (symbol % 8)) != 0)
                .ok_or_else(|| model(field, "sparse rANS model has no symbols"))?;
            for symbol in 0..last {
                if bitmap[symbol / 8] & (1 << (symbol % 8)) == 0 {
                    continue;
                }
                let value = read_compact_uleb(cursor, symbol, field)?;
                if value == 0 {
                    return Err(model(
                        field,
                        format!("sparse rANS frequency {symbol} is zero"),
                    ));
                }
                partial_sum = partial_sum
                    .checked_add(u32::from(value))
                    .ok_or_else(|| model(field, "sparse rANS model sum overflowed u32"))?;
                if partial_sum >= SCALE {
                    return Err(model(
                        field,
                        "sparse rANS model leaves no frequency for its final symbol",
                    ));
                }
                frequencies[symbol] = value;
            }
            frequencies[last] =
                u16::try_from(SCALE - partial_sum).expect("sparse residual frequency fits u16");
        }
    }
    validate_frequencies(&frequencies, field)?;
    if select_frequency_model_encoding(&frequencies) != encoding {
        return Err(model(
            field,
            "rANS frequency model does not use its canonical shortest encoding",
        ));
    }
    Ok(frequencies)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(
        &mut self,
        byte_length: usize,
        field: &str,
    ) -> Result<&'a [u8], GaussianCodebookQ16TableRansError> {
        let end = self
            .offset
            .checked_add(byte_length)
            .ok_or_else(|| limit(field, "Resource cursor offset overflowed usize"))?;
        let result = self.bytes.get(self.offset..end).ok_or_else(|| {
            length(
                field,
                format!(
                    "Resource is truncated at byte {}; need {byte_length} bytes",
                    self.offset
                ),
            )
        })?;
        self.offset = end;
        Ok(result)
    }

    fn u8(&mut self, field: &str) -> Result<u8, GaussianCodebookQ16TableRansError> {
        Ok(self.take(1, field)?[0])
    }

    fn u16(&mut self, field: &str) -> Result<u16, GaussianCodebookQ16TableRansError> {
        Ok(u16::from_le_bytes(
            self.take(2, field)?
                .try_into()
                .expect("checked u16 field contains two bytes"),
        ))
    }

    fn u32(&mut self, field: &str) -> Result<u32, GaussianCodebookQ16TableRansError> {
        Ok(u32::from_le_bytes(
            self.take(4, field)?
                .try_into()
                .expect("checked u32 field contains four bytes"),
        ))
    }

    const fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    const fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }
}

fn limit(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::LimitExceeded,
        field,
        message,
    )
}

fn length(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::LengthMismatch,
        field,
        message,
    )
}

fn header(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::InvalidHeader,
        field,
        message,
    )
}

fn model(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::InvalidModel,
        field,
        message,
    )
}

fn stream(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::InvalidStream,
        field,
        message,
    )
}

fn allocation(
    field: impl Into<String>,
    error: &TryReserveError,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::AllocationFailed,
        field,
        format!("could not allocate native SharedTable buffer: {error}"),
    )
}

fn codebook(
    field: impl Into<String>,
    error: &impl fmt::Display,
) -> GaussianCodebookQ16TableRansError {
    GaussianCodebookQ16TableRansError::new(
        GaussianCodebookQ16TableRansErrorCode::CodebookQ16,
        field,
        format!("invalid canonical codebook-q16 table: {error}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::codebook_q16::{
        GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1, encode_gaussian_codebook_q16_table,
    };

    fn canonical_table(sh_degree: u8, palette_count: u32) -> Vec<u8> {
        canonical_table_with_centroids(sh_degree, palette_count, |label, coefficient| {
            let red = (label as u8).wrapping_add((coefficient as u8).wrapping_mul(7));
            let green = red.wrapping_add(3 + coefficient as u8 % 5);
            let blue = green.wrapping_add(5 + coefficient as u8 % 3);
            [red, green, blue]
        })
    }

    fn canonical_table_with_centroids(
        sh_degree: u8,
        palette_count: u32,
        mut centroid: impl FnMut(usize, usize) -> [u8; 3],
    ) -> Vec<u8> {
        let mut scale = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
        scale[255] = GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1;
        let sh0: [f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES] =
            std::array::from_fn(|index| (index as f32 - 128.0) / 256.0);
        let sh_n: [f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES] =
            std::array::from_fn(|index| (127.0 - index as f32) / 512.0);
        let ac_count = (usize::from(sh_degree) + 1).pow(2) - 1;
        let count = usize::try_from(palette_count).unwrap();
        let mut centroids = Vec::with_capacity(count * ac_count);
        for label in 0..count {
            for coefficient in 0..ac_count {
                centroids.push(centroid(label, coefficient));
            }
        }
        encode_gaussian_codebook_q16_table(
            sh_degree,
            palette_count,
            &scale,
            &sh0,
            Some(&sh_n),
            &centroids,
        )
        .unwrap()
    }

    fn catalog_length(
        canonical: &[u8],
        palette_count: u32,
        sh_degree: u8,
        transform: PlaneTransform,
    ) -> usize {
        let shape = TableShape::plan(palette_count, sh_degree).unwrap();
        let planes = centroid_planes(canonical, shape, transform).unwrap();
        let streams = encode_plane_catalog(&planes).unwrap();
        stream_catalog_framed_length(&streams).unwrap()
    }

    #[test]
    fn degree_one_through_three_roundtrip_exactly_and_deterministically() {
        for degree in 1..=3 {
            let canonical = canonical_table(degree, 1_025);
            let first =
                encode_gaussian_codebook_q16_table_rans_v1(&canonical, 1_025, degree).unwrap();
            let second =
                encode_gaussian_codebook_q16_table_rans_v1(&canonical, 1_025, degree).unwrap();
            assert_eq!(first, second, "degree {degree} encoding changed");
            assert!(matches!(first[10], 0 | 1));
            assert_eq!(first[11], 0);
            assert_eq!(
                decode_gaussian_codebook_q16_table_rans_v1(&first, 1_025, degree).unwrap(),
                canonical,
                "degree {degree} table was not reconstructed exactly"
            );
            assert_eq!(
                usize::from(u16::from_le_bytes(first[24..26].try_into().unwrap())),
                ((usize::from(degree) + 1).pow(2) - 1) * 3
            );
        }
    }

    #[test]
    fn rgb_chain_catalog_wins_for_cross_channel_correlated_tables() {
        let canonical = canonical_table(3, 4_097);
        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 4_097, 3).unwrap();
        assert!(
            catalog_length(&canonical, 4_097, 3, PlaneTransform::RgbChain)
                < catalog_length(&canonical, 4_097, 3, PlaneTransform::Absolute)
        );
        assert_eq!(encoded[10], PlaneTransform::RgbChain as u8);
        assert!(encoded.len() < canonical.len());
        let first_stream = GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1
            + 3 * GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES * 4;
        assert_eq!(encoded[first_stream], StreamMode::Rans as u8);
        assert_eq!(
            encoded[first_stream + 1],
            LabelPredictor::LinearSignedFold as u8
        );
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&encoded, 4_097, 3).unwrap(),
            canonical
        );
    }

    #[test]
    fn absolute_catalog_wins_for_independent_low_entropy_channels() {
        fn mix(mut value: u32) -> u32 {
            value ^= value >> 16;
            value = value.wrapping_mul(0x7feb_352d);
            value ^= value >> 15;
            value = value.wrapping_mul(0x846c_a68b);
            value ^ (value >> 16)
        }

        let canonical = canonical_table_with_centroids(3, 4_096, |label, coefficient| {
            let label = u32::try_from(label).unwrap();
            let coefficient = u32::try_from(coefficient).unwrap();
            let red = if mix(label ^ coefficient.wrapping_mul(3)) & 1 == 0 {
                11
            } else {
                203
            };
            let green = if mix(label ^ coefficient.wrapping_mul(5) ^ 0x1357_9bdf) & 1 == 0 {
                37
            } else {
                149
            };
            let blue = if mix(label ^ coefficient.wrapping_mul(7) ^ 0x2468_ace0) & 1 == 0 {
                71
            } else {
                241
            };
            [red, green, blue]
        });
        let rgb_length = catalog_length(&canonical, 4_096, 3, PlaneTransform::RgbChain);
        let absolute_length = catalog_length(&canonical, 4_096, 3, PlaneTransform::Absolute);
        assert!(
            absolute_length < rgb_length,
            "{absolute_length} !< {rgb_length}"
        );

        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 4_096, 3).unwrap();
        assert_eq!(encoded[10], PlaneTransform::Absolute as u8);
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&encoded, 4_096, 3).unwrap(),
            canonical
        );
    }

    #[test]
    fn complete_catalog_ties_deterministically_prefer_rgb_chain() {
        let canonical = canonical_table_with_centroids(2, 257, |_label, _coefficient| [7, 7, 7]);
        assert_eq!(
            catalog_length(&canonical, 257, 2, PlaneTransform::RgbChain),
            catalog_length(&canonical, 257, 2, PlaneTransform::Absolute)
        );
        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 257, 2).unwrap();
        assert_eq!(encoded[10], PlaneTransform::RgbChain as u8);
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&encoded, 257, 2).unwrap(),
            canonical
        );
    }

    #[test]
    fn decoder_binds_manifest_context_and_rejects_noncanonical_headers() {
        let canonical = canonical_table(2, 257);
        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 257, 2).unwrap();
        let error = decode_gaussian_codebook_q16_table_rans_v1(&encoded, 257, 3)
            .expect_err("SH-degree substitution must fail closed");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidHeader
        );
        let error = decode_gaussian_codebook_q16_table_rans_v1(&encoded, 258, 2)
            .expect_err("palette-count substitution must fail closed");
        assert_eq!(
            error.code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidHeader
        );

        let mut invalid_transform = encoded.clone();
        invalid_transform[10] = 0xff;
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&invalid_transform, 257, 2)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidHeader
        );
        let mut dirty_reserved = encoded.clone();
        dirty_reserved[11] = 1;
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&dirty_reserved, 257, 2)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidHeader
        );
        let mut wrong_length = encoded.clone();
        wrong_length[16..20].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&wrong_length, 257, 2)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidHeader
        );
    }

    #[test]
    fn hostile_streams_fail_closed_without_unbounded_allocation() {
        let canonical = canonical_table(3, 1_025);
        let encoded = encode_gaussian_codebook_q16_table_rans_v1(&canonical, 1_025, 3).unwrap();
        let first_stream = GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1
            + 3 * GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES * 4;

        for hostile in [
            &encoded[..encoded.len() - 1],
            &encoded[..GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1 - 1],
        ] {
            assert!(
                decode_gaussian_codebook_q16_table_rans_v1(hostile, 1_025, 3).is_err(),
                "truncated Resource was accepted"
            );
        }
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&trailing, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::LengthMismatch
        );
        let mut invalid_mode = encoded.clone();
        invalid_mode[first_stream] = 0xff;
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&invalid_mode, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidStream
        );
        assert_eq!(encoded[first_stream], StreamMode::Rans as u8);
        let mut invalid_model = encoded.clone();
        invalid_model[first_stream + STREAM_DESCRIPTOR_BYTES] = 0xff;
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&invalid_model, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidModel
        );

        let mut first = Cursor::new(&encoded[first_stream..]);
        assert_eq!(first.u8("mode").unwrap(), StreamMode::Rans as u8);
        first.u8("predictor").unwrap();
        first.u32("decodedLength").unwrap();
        let payload_length = usize::try_from(first.u32("payloadLength").unwrap()).unwrap();
        let model_encoding =
            FrequencyModelEncoding::parse(first.u8("model").unwrap(), "model").unwrap();
        read_frequency_model(&mut first, model_encoding, "model").unwrap();
        let payload_offset = first_stream + first.offset;
        assert!(payload_length >= RANS_LANES * 4);
        let mut invalid_state = encoded.clone();
        invalid_state[payload_offset..payload_offset + 4].fill(0);
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&invalid_state, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::InvalidStream
        );

        let mut hostile_payload_length = encoded.clone();
        hostile_payload_length[first_stream + 6..first_stream + 10]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&hostile_payload_length, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::LengthMismatch
        );

        let mut invalid_prefix = encoded.clone();
        let prefix = GAUSSIAN_CODEBOOK_Q16_TABLE_RANS_HEADER_BYTES_V1;
        invalid_prefix[prefix..prefix + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            decode_gaussian_codebook_q16_table_rans_v1(&invalid_prefix, 1_025, 3)
                .unwrap_err()
                .code(),
            GaussianCodebookQ16TableRansErrorCode::CodebookQ16
        );
    }

    #[test]
    fn degree_zero_and_invalid_canonical_tables_are_rejected() {
        let error = encode_gaussian_codebook_q16_table_rans_v1(&[], 0, 0).unwrap_err();
        assert_eq!(
            error.code(),
            GaussianCodebookQ16TableRansErrorCode::LimitExceeded
        );
        let canonical = canonical_table(1, 3);
        let error =
            encode_gaussian_codebook_q16_table_rans_v1(&canonical[..canonical.len() - 1], 3, 1)
                .unwrap_err();
        assert_eq!(
            error.code(),
            GaussianCodebookQ16TableRansErrorCode::LengthMismatch
        );

        let maximum = TableShape::plan(65_536, 3).unwrap();
        assert_eq!(maximum.entry_count, 65_536);
        assert_eq!(maximum.plane_count, 45);
        assert_eq!(maximum.canonical_bytes, 3_072 + 65_536 * 45);
        for (count, degree) in [(u32::MAX, 3), (1, u8::MAX)] {
            assert_eq!(
                TableShape::plan(count, degree).unwrap_err().code(),
                GaussianCodebookQ16TableRansErrorCode::LimitExceeded
            );
            assert_eq!(
                decode_gaussian_codebook_q16_table_rans_v1(&[], count, degree)
                    .unwrap_err()
                    .code(),
                GaussianCodebookQ16TableRansErrorCode::LimitExceeded
            );
        }
    }
}
