//! Exact MGS-native rANS Resource envelope for canonical Codebook-Q16 Pages.
//!
//! The byte contract is the promoted `MGSNPA13` laboratory envelope. It keeps
//! the canonical position bounds verbatim, transposes the delta-planar Page
//! into absolute semantic streams, and RDO-selects reversible predictors,
//! transforms, raw storage, or four-lane rANS14. Decoding is always bound to
//! the manifest's splat count, SH degree, and SharedTable entry count and
//! reconstructs the canonical Codebook-Q16 Page exactly.

use super::codebook_q16::{
    GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES, gaussian_codebook_q16_page_bytes,
    parse_gaussian_codebook_q16_page,
};
use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
#[cfg(feature = "page-rans-profile")]
use std::time::{Duration, Instant};

/// Fixed magic promoted from the final native Page entropy laboratory.
pub const GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_MAGIC_V1: [u8; 8] = *b"MGSNPA13";
/// Envelope version promoted from the final native Page entropy laboratory.
pub const GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_VERSION_V1: u8 = 13;
/// Fixed bytes before the first semantic stream descriptor.
pub const GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1: usize = 74;
/// rANS normalization precision frozen by the v1 byte contract.
pub const GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1: u32 = 14;
/// Maximum semantic stream count (nonzero SH degree).
pub const GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_MAX_STREAMS_V1: usize = 19;

const SCALE: u32 = 1 << GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1;
const SCALE_MASK: u32 = SCALE - 1;
const RANS_L: u32 = 1 << 23;
const RANS_LANES: usize = 4;
const STREAM_DESCRIPTOR_BYTES: usize = 1 + 1 + 4 + 4;
const POSITION_BOUNDS_BYTES: usize = GAUSSIAN_CODEBOOK_Q16_POSITION_BOUNDS_BYTES as usize;

/// Opt-in wall-clock breakdown for one production Page decode.
///
/// The regular [`decode_gaussian_codebook_q16_page_rans_v1`] entry point does
/// not collect this profile and never reads the clock. Durations can include
/// scheduler noise and are intended for repeated codec-laboratory sampling,
/// not for Resource validation or runtime control flow.
#[cfg(feature = "page-rans-profile")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaussianCodebookQ16PageRansDecodeProfileV1 {
    /// Complete profiled decoder wall clock, from implementation entry through
    /// the validated canonical result.
    pub wall_clock: Duration,
    /// Envelope header, stream descriptor, and payload framing parsing.
    pub envelope_parse: Duration,
    /// Frequency-model parsing, validation, cumulative tables, and symbol tables.
    pub model_parse_and_table_build: Duration,
    /// Raw copying or four-lane rANS symbol reconstruction.
    pub entropy_decode: Duration,
    /// Inverse spatial predictors and reversible semantic transforms.
    pub inverse_spatial_and_semantic_transforms: Duration,
    /// Inverse SH-label move-to-front reconstruction.
    pub move_to_front: Duration,
    /// Canonical delta-planar materialization and final Codebook-Q16 validation.
    pub canonical_materialization: Duration,
    /// Stream-catalog allocation, insertion, and final catalog collection.
    pub bookkeeping: Duration,
    /// Wall-clock time not attributed to an instrumented stage, including
    /// clock reads, dispatch glue, loop control, and error-free control flow.
    pub unattributed: Duration,
}

#[cfg(feature = "page-rans-profile")]
impl GaussianCodebookQ16PageRansDecodeProfileV1 {
    /// Sum of all explicitly instrumented production decode stages.
    #[must_use]
    pub fn stage_total(self) -> Duration {
        self.envelope_parse
            + self.model_parse_and_table_build
            + self.entropy_decode
            + self.inverse_spatial_and_semantic_transforms
            + self.move_to_front
            + self.canonical_materialization
            + self.bookkeeping
    }
}

#[derive(Clone, Copy, Debug)]
enum DecodeProfileStage {
    EnvelopeParse,
    ModelParseAndTableBuild,
    EntropyDecode,
    InverseSpatialAndSemanticTransforms,
    MoveToFront,
    CanonicalMaterialization,
    Bookkeeping,
}

trait DecodeProfileSink {
    type Marker;

    fn begin(&mut self) -> Self::Marker;
    fn finish(&mut self, marker: Self::Marker, stage: DecodeProfileStage);
}

#[derive(Default)]
struct NoDecodeProfile;

impl DecodeProfileSink for NoDecodeProfile {
    type Marker = ();

    #[inline(always)]
    fn begin(&mut self) {}

    #[inline(always)]
    fn finish(&mut self, (): (), _stage: DecodeProfileStage) {}
}

#[derive(Default)]
#[cfg(feature = "page-rans-profile")]
struct WallClockDecodeProfile {
    profile: GaussianCodebookQ16PageRansDecodeProfileV1,
}

#[cfg(feature = "page-rans-profile")]
impl DecodeProfileSink for WallClockDecodeProfile {
    type Marker = Instant;

    #[inline]
    fn begin(&mut self) -> Instant {
        Instant::now()
    }

    #[inline]
    fn finish(&mut self, marker: Instant, stage: DecodeProfileStage) {
        let elapsed = marker.elapsed();
        match stage {
            DecodeProfileStage::EnvelopeParse => self.profile.envelope_parse += elapsed,
            DecodeProfileStage::ModelParseAndTableBuild => {
                self.profile.model_parse_and_table_build += elapsed;
            }
            DecodeProfileStage::EntropyDecode => self.profile.entropy_decode += elapsed,
            DecodeProfileStage::InverseSpatialAndSemanticTransforms => {
                self.profile.inverse_spatial_and_semantic_transforms += elapsed;
            }
            DecodeProfileStage::MoveToFront => self.profile.move_to_front += elapsed,
            DecodeProfileStage::CanonicalMaterialization => {
                self.profile.canonical_materialization += elapsed;
            }
            DecodeProfileStage::Bookkeeping => self.profile.bookkeeping += elapsed,
        }
    }
}

/// Stable category for native Codebook-Q16 Page entropy failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianCodebookQ16PageRansErrorCode {
    LimitExceeded,
    LengthMismatch,
    InvalidHeader,
    InvalidModel,
    InvalidStream,
    AllocationFailed,
    CodebookQ16,
}

impl GaussianCodebookQ16PageRansErrorCode {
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

/// Structured diagnostic from Page preparation, encoding, or reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianCodebookQ16PageRansError {
    code: GaussianCodebookQ16PageRansErrorCode,
    field: String,
    message: String,
}

impl GaussianCodebookQ16PageRansError {
    fn new(
        code: GaussianCodebookQ16PageRansErrorCode,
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
    pub const fn code(&self) -> GaussianCodebookQ16PageRansErrorCode {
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

impl fmt::Display for GaussianCodebookQ16PageRansError {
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

impl Error for GaussianCodebookQ16PageRansError {}

type PageResult<T> = Result<T, GaussianCodebookQ16PageRansError>;

#[derive(Clone, Copy, Debug)]
struct PageShape {
    count: usize,
    splat_count: u32,
    sh_degree: u8,
    canonical_bytes: usize,
    stream_count: usize,
}

impl PageShape {
    fn plan(splat_count: u32, sh_degree: u8) -> PageResult<Self> {
        let canonical_bytes =
            gaussian_codebook_q16_page_bytes(splat_count, sh_degree).ok_or_else(|| {
                limit(
                    "page",
                    "splat count must be in 1..=65536 and SH degree in 0..=3",
                )
            })?;
        let canonical_bytes = usize::try_from(canonical_bytes).map_err(|_| {
            limit(
                "canonicalByteLength",
                "canonical Page length cannot be represented on this target",
            )
        })?;
        let count = usize::try_from(splat_count).map_err(|_| {
            limit(
                "splatCount",
                "splat count cannot be represented on this target",
            )
        })?;
        let stream_count = if sh_degree == 0 { 17 } else { 19 };
        Ok(Self {
            count,
            splat_count,
            sh_degree,
            canonical_bytes,
            stream_count,
        })
    }

    fn stream_lengths(self) -> Vec<usize> {
        let mut lengths = Vec::with_capacity(self.stream_count);
        lengths.extend(std::iter::repeat_n(self.count, 12));
        lengths.push(self.count.div_ceil(4));
        lengths.extend(std::iter::repeat_n(self.count, 4));
        if self.sh_degree != 0 {
            lengths.extend(std::iter::repeat_n(self.count, 2));
        }
        lengths
    }

    fn non_position_offset(self) -> PageResult<usize> {
        POSITION_BOUNDS_BYTES
            .checked_add(
                self.count
                    .checked_mul(6)
                    .ok_or_else(|| limit("page", "position plane length overflowed usize"))?,
            )
            .ok_or_else(|| limit("page", "non-position offset overflowed usize"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum StreamMode {
    Raw = 0,
    Rans = 1,
    SemanticContext4Rans = 2,
}

impl StreamMode {
    fn parse(value: u8, field: &str) -> PageResult<Self> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Rans),
            2 => Ok(Self::SemanticContext4Rans),
            _ => Err(stream(field, format!("unknown stream mode {value}"))),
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
    fn parse(value: u8, field: &str) -> PageResult<Self> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum SpatialPredictor {
    None = 0,
    Left = 1,
}

impl SpatialPredictor {
    const ALL: [Self; 2] = [Self::None, Self::Left];

    fn parse(value: u8, field: &str) -> PageResult<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Left),
            // Value 2 belongs to the SharedTable laboratory predictor and is
            // deliberately not legal in a Page Resource.
            _ => Err(stream(field, format!("unknown Page predictor {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum TripletTransform {
    None = 0,
    GreenAnchor = 1,
    RedAnchor = 2,
    BlueAnchor = 3,
    Chain = 4,
}

impl TripletTransform {
    const ALL: [Self; 5] = [
        Self::None,
        Self::GreenAnchor,
        Self::RedAnchor,
        Self::BlueAnchor,
        Self::Chain,
    ];

    fn parse(value: u8, field: &str) -> PageResult<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::GreenAnchor),
            2 => Ok(Self::RedAnchor),
            3 => Ok(Self::BlueAnchor),
            4 => Ok(Self::Chain),
            _ => Err(header(field, format!("unknown triplet transform {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum U16PairTransform {
    None = 0,
    LeftFold = 1,
}

impl U16PairTransform {
    const ALL: [Self; 2] = [Self::None, Self::LeftFold];

    fn parse(value: u8, field: &str) -> PageResult<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::LeftFold),
            _ => Err(header(field, format!("unknown u16-pair transform {value}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum ShLabelTransform {
    None = 0,
    MoveToFront = 1,
}

impl ShLabelTransform {
    const ALL: [Self; 2] = [Self::None, Self::MoveToFront];

    fn parse(value: u8, field: &str) -> PageResult<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::MoveToFront),
            _ => Err(header(field, format!("unknown SH-label transform {value}"))),
        }
    }
}

type ContextFrequencyModels = Box<[[u16; 256]; 4]>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct EncodedStream {
    mode: StreamMode,
    predictor: SpatialPredictor,
    decoded_length: u32,
    frequencies: Option<[u16; 256]>,
    context_frequencies: Option<ContextFrequencyModels>,
    payload: Vec<u8>,
}

impl EncodedStream {
    fn model_length(&self) -> usize {
        match (&self.frequencies, &self.context_frequencies) {
            (Some(frequencies), None) => {
                1 + frequency_model_payload_length(
                    frequencies,
                    select_frequency_model_encoding(frequencies),
                )
            }
            (None, Some(frequencies)) => context_frequency_models_length(frequencies),
            (None, None) => 0,
            (Some(_), Some(_)) => unreachable!("one stream cannot carry two model kinds"),
        }
    }

    fn framed_length(&self) -> usize {
        STREAM_DESCRIPTOR_BYTES + self.model_length() + self.payload.len()
    }

    fn write_to(&self, output: &mut Vec<u8>) {
        output.push(self.mode as u8);
        output.push(self.predictor as u8);
        output.extend_from_slice(&self.decoded_length.to_le_bytes());
        output.extend_from_slice(
            &u32::try_from(self.payload.len())
                .expect("schema-bounded native Page payload fits u32")
                .to_le_bytes(),
        );
        if let Some(frequencies) = &self.frequencies {
            let encoding = select_frequency_model_encoding(frequencies);
            output.push(encoding as u8);
            write_frequency_model(frequencies, encoding, output);
        } else if let Some(frequencies) = &self.context_frequencies {
            write_context_frequency_models(frequencies, output);
        }
        output.extend_from_slice(&self.payload);
    }
}

/// Reusable non-position work for Page candidates that differ only in Q16
/// position bounds/codes (the Max-effort ownership-root RDO case).
///
/// The representation is intentionally opaque. [`Self::encode_candidate`]
/// rejects a candidate unless every canonical non-position byte equals the
/// Page used to prepare this object.
#[derive(Clone, Debug)]
pub struct GaussianCodebookQ16PageRansPreparedV1 {
    shape: PageShape,
    entry_count: u32,
    reference_canonical: Vec<u8>,
    streams: Vec<Option<EncodedStream>>,
    scale_transform: TripletTransform,
    quaternion_transform: TripletTransform,
    sh0_transform: TripletTransform,
    sh_label_transform: ShLabelTransform,
}

impl GaussianCodebookQ16PageRansPreparedV1 {
    /// Encodes a position candidate while reusing all prepared non-position
    /// stream decisions and payloads.
    #[allow(clippy::similar_names)]
    pub fn encode_candidate(
        &self,
        canonical_page: &[u8],
    ) -> Result<Vec<u8>, GaussianCodebookQ16PageRansError> {
        let non_position_offset = self.shape.non_position_offset()?;
        if canonical_page != self.reference_canonical {
            validate_canonical_page(canonical_page, self.shape)?;
        }
        if canonical_page
            .get(non_position_offset..)
            .ok_or_else(|| length("canonicalPage", "Page lacks non-position planes"))?
            != &self.reference_canonical[non_position_offset..]
        {
            return Err(stream(
                "canonicalPage",
                "prepared Page candidate changes non-position canonical bytes",
            ));
        }

        let absolute_positions = absolute_position_streams(canonical_page, self.shape)?;
        let mut positions = absolute_positions
            .iter()
            .map(|plane| encode_predictor_stream(plane))
            .collect::<PageResult<Vec<_>>>()?;
        let position_x_transform =
            select_u16_pair_transform(&absolute_positions, &mut positions, [0, 1])?;
        let position_y_transform =
            select_u16_pair_transform(&absolute_positions, &mut positions, [2, 3])?;
        let position_z_transform =
            select_u16_pair_transform(&absolute_positions, &mut positions, [4, 5])?;

        let order = stream_storage_order(self.shape.sh_degree, self.sh0_transform)?;
        let stream_for = |index: usize| -> PageResult<&EncodedStream> {
            if index < 6 {
                positions
                    .get(index)
                    .ok_or_else(|| stream("streams", format!("position stream {index} is absent")))
            } else {
                self.streams
                    .get(index)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| stream("streams", format!("prepared stream {index} is absent")))
            }
        };
        let stream_bytes = order.iter().try_fold(0_usize, |sum, &index| {
            sum.checked_add(stream_for(index)?.framed_length())
                .ok_or_else(|| limit("resource", "stream catalog length overflowed usize"))
        })?;
        let capacity = GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1
            .checked_add(stream_bytes)
            .ok_or_else(|| limit("resource", "encoded Page length overflowed usize"))?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(capacity)
            .map_err(|error| allocation("resource", &error))?;
        output.extend_from_slice(&GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_MAGIC_V1);
        output.push(GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_VERSION_V1);
        output.push(self.shape.sh_degree);
        output.push(
            u8::try_from(self.shape.stream_count)
                .expect("native Page stream count is smaller than 256"),
        );
        output.push(self.scale_transform as u8);
        output.push(self.quaternion_transform as u8);
        output.push(self.sh0_transform as u8);
        output.push(self.sh_label_transform as u8);
        output.push(position_x_transform as u8);
        output.push(position_y_transform as u8);
        output.push(position_z_transform as u8);
        output.extend_from_slice(&self.shape.splat_count.to_le_bytes());
        output.extend_from_slice(
            &u32::try_from(self.shape.canonical_bytes)
                .expect("schema-bounded canonical Page length fits u32")
                .to_le_bytes(),
        );
        output.extend_from_slice(&canonical_page[..POSITION_BOUNDS_BYTES]);
        for index in order {
            stream_for(index)?.write_to(&mut output);
        }
        debug_assert_eq!(output.len(), capacity);
        Ok(output)
    }

    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.shape.splat_count
    }

    #[must_use]
    pub const fn sh_degree(&self) -> u8 {
        self.shape.sh_degree
    }

    /// Authoritative SharedTable entry count bound to this Page.
    #[must_use]
    pub const fn entry_count(&self) -> u32 {
        self.entry_count
    }
}

/// Pre-encodes every non-position semantic stream once.
///
/// `entry_count` is the authoritative `Page.sharedTable` entry count. It must
/// be zero for degree-zero Pages and in `1..=65536` otherwise.
pub fn prepare_gaussian_codebook_q16_page_rans_v1(
    canonical_page: &[u8],
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
) -> Result<GaussianCodebookQ16PageRansPreparedV1, GaussianCodebookQ16PageRansError> {
    let shape = PageShape::plan(splat_count, sh_degree)?;
    let sh_label_alphabet_size = sh_label_alphabet_size(sh_degree, entry_count)?;
    validate_canonical_page(canonical_page, shape)?;
    let absolute = absolute_streams(canonical_page, shape)?;
    validate_sh_label_range(&absolute, sh_degree, sh_label_alphabet_size)?;
    let mut streams = vec![None; shape.stream_count];
    for index in 6..shape.stream_count {
        streams[index] = Some(encode_predictor_stream(&absolute[index])?);
    }
    let scale_transform = select_triplet_transform(&absolute, &mut streams, [6, 7, 8])?;
    let quaternion_transform = select_triplet_transform(&absolute, &mut streams, [9, 10, 11])?;
    let sh0_transform = select_triplet_transform(&absolute, &mut streams, [13, 14, 15])?;
    improve_quaternion_semantic_context(&absolute, &mut streams, quaternion_transform)?;
    improve_sh0_semantic_context(&absolute, &mut streams, sh0_transform)?;
    let sh_label_transform = if sh_degree == 0 {
        ShLabelTransform::None
    } else {
        select_sh_label_transform(&absolute, &mut streams, [17, 18], sh_label_alphabet_size)?
    };
    if streams
        .iter()
        .enumerate()
        .any(|(index, value)| (index < 6) == value.is_some())
    {
        return Err(stream(
            "streams",
            "prepared native Page has an invalid stream catalog",
        ));
    }
    Ok(GaussianCodebookQ16PageRansPreparedV1 {
        shape,
        entry_count,
        reference_canonical: canonical_page.to_vec(),
        streams,
        scale_transform,
        quaternion_transform,
        sh0_transform,
        sh_label_transform,
    })
}

/// Encodes one validated canonical `myth-codebook-q16-v1` Page.
///
/// The output is deterministic for identical canonical bytes and binding
/// context. Max-effort callers should use
/// [`prepare_gaussian_codebook_q16_page_rans_v1`] and
/// [`GaussianCodebookQ16PageRansPreparedV1::encode_candidate`] to avoid
/// re-encoding non-position streams for position-only candidates.
pub fn encode_gaussian_codebook_q16_page_rans_v1(
    canonical_page: &[u8],
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
) -> Result<Vec<u8>, GaussianCodebookQ16PageRansError> {
    prepare_gaussian_codebook_q16_page_rans_v1(canonical_page, splat_count, sh_degree, entry_count)?
        .encode_candidate(canonical_page)
}

/// Restores one exact canonical `myth-codebook-q16-v1` Page.
///
/// `splat_count`, `sh_degree`, and `entry_count` are authoritative manifest
/// context. The decoder rejects disagreement in duplicated context, label
/// range, stream shape, model framing, canonical length, transform
/// dependencies, or trailing bytes.
#[allow(clippy::similar_names)]
pub fn decode_gaussian_codebook_q16_page_rans_v1(
    resource: &[u8],
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
) -> Result<Vec<u8>, GaussianCodebookQ16PageRansError> {
    decode_gaussian_codebook_q16_page_rans_impl(
        resource,
        splat_count,
        sh_degree,
        entry_count,
        &mut NoDecodeProfile,
    )
}

/// Restores one exact Page and returns an opt-in production-stage profile.
///
/// This calls the same decoder implementation as
/// [`decode_gaussian_codebook_q16_page_rans_v1`], but reads the monotonic clock
/// around each stage. It is intended for offline codec laboratories and should
/// not replace the unprofiled runtime path.
#[cfg(feature = "page-rans-profile")]
#[allow(clippy::similar_names)]
pub fn decode_gaussian_codebook_q16_page_rans_profiled_v1(
    resource: &[u8],
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
) -> Result<(Vec<u8>, GaussianCodebookQ16PageRansDecodeProfileV1), GaussianCodebookQ16PageRansError>
{
    let wall_clock_marker = Instant::now();
    let mut profiler = WallClockDecodeProfile::default();
    let canonical = decode_gaussian_codebook_q16_page_rans_impl(
        resource,
        splat_count,
        sh_degree,
        entry_count,
        &mut profiler,
    )?;
    profiler.profile.wall_clock = wall_clock_marker.elapsed();
    profiler.profile.unattributed = profiler
        .profile
        .wall_clock
        .saturating_sub(profiler.profile.stage_total());
    Ok((canonical, profiler.profile))
}

#[allow(clippy::similar_names)]
fn decode_gaussian_codebook_q16_page_rans_impl<P: DecodeProfileSink>(
    resource: &[u8],
    splat_count: u32,
    sh_degree: u8,
    entry_count: u32,
    profiler: &mut P,
) -> Result<Vec<u8>, GaussianCodebookQ16PageRansError> {
    let envelope_marker = profiler.begin();
    let shape = PageShape::plan(splat_count, sh_degree)?;
    let sh_label_alphabet_size = sh_label_alphabet_size(sh_degree, entry_count)?;
    let lengths = shape.stream_lengths();
    let mut cursor = Cursor::new(resource);
    if cursor.take(8, "magic")? != GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_MAGIC_V1 {
        return Err(header("magic", "native Page magic is not MGSNPA13"));
    }
    let version = cursor.u8("version")?;
    if version != GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_VERSION_V1 {
        return Err(header(
            "version",
            format!("unsupported native Page version {version}"),
        ));
    }
    let stored_degree = cursor.u8("shDegree")?;
    if stored_degree != sh_degree {
        return Err(header(
            "shDegree",
            format!("envelope degree {stored_degree} does not match bound degree {sh_degree}"),
        ));
    }
    let stored_stream_count = usize::from(cursor.u8("streamCount")?);
    if stored_stream_count != shape.stream_count {
        return Err(header(
            "streamCount",
            format!(
                "envelope has {stored_stream_count} streams; expected {}",
                shape.stream_count
            ),
        ));
    }
    let scale_transform = TripletTransform::parse(cursor.u8("scaleTransform")?, "scaleTransform")?;
    let quaternion_transform =
        TripletTransform::parse(cursor.u8("quaternionTransform")?, "quaternionTransform")?;
    let sh0_transform = TripletTransform::parse(cursor.u8("sh0Transform")?, "sh0Transform")?;
    let sh_label_transform =
        ShLabelTransform::parse(cursor.u8("shLabelTransform")?, "shLabelTransform")?;
    if sh_degree == 0 && sh_label_transform != ShLabelTransform::None {
        return Err(header(
            "shLabelTransform",
            "degree-zero Page must not carry an SH-label transform",
        ));
    }
    let position_x_transform =
        U16PairTransform::parse(cursor.u8("positionXTransform")?, "positionXTransform")?;
    let position_y_transform =
        U16PairTransform::parse(cursor.u8("positionYTransform")?, "positionYTransform")?;
    let position_z_transform =
        U16PairTransform::parse(cursor.u8("positionZTransform")?, "positionZTransform")?;
    let stored_count = cursor.u32("splatCount")?;
    if stored_count != splat_count {
        return Err(header(
            "splatCount",
            format!("envelope count {stored_count} does not match bound count {splat_count}"),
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
    let bounds = cursor.take(POSITION_BOUNDS_BYTES, "positionBounds")?;
    let order = stream_storage_order(sh_degree, sh0_transform)?;
    profiler.finish(envelope_marker, DecodeProfileStage::EnvelopeParse);
    let bookkeeping_marker = profiler.begin();
    let mut decoded_streams = vec![None; shape.stream_count];
    let mut scratch = RansDecodeScratch::default();
    profiler.finish(bookkeeping_marker, DecodeProfileStage::Bookkeeping);
    for logical_index in order {
        let envelope_marker = profiler.begin();
        let field = format!("streams/{logical_index}");
        let mode = StreamMode::parse(cursor.u8(&format!("{field}/mode"))?, &field)?;
        let predictor = SpatialPredictor::parse(cursor.u8(&format!("{field}/predictor"))?, &field)?;
        let decoded_length = usize::try_from(cursor.u32(&format!("{field}/decodedLength"))?)
            .map_err(|_| {
                limit(
                    &field,
                    "decoded length cannot be represented on this target",
                )
            })?;
        if decoded_length != lengths[logical_index] {
            return Err(length(
                &field,
                format!(
                    "decoded length {decoded_length} does not match expected {}",
                    lengths[logical_index]
                ),
            ));
        }
        let payload_length = usize::try_from(cursor.u32(&format!("{field}/payloadLength"))?)
            .map_err(|_| {
                limit(
                    &field,
                    "payload length cannot be represented on this target",
                )
            })?;
        profiler.finish(envelope_marker, DecodeProfileStage::EnvelopeParse);
        let mut decoded = match mode {
            StreamMode::Raw => {
                let payload = take_profiled_payload(&mut cursor, payload_length, &field, profiler)?;
                let entropy_marker = profiler.begin();
                if payload.len() != decoded_length {
                    return Err(length(
                        &field,
                        "raw stream payload length differs from decoded length",
                    ));
                }
                let decoded = payload.to_vec();
                profiler.finish(entropy_marker, DecodeProfileStage::EntropyDecode);
                decoded
            }
            StreamMode::Rans => {
                let model_marker = profiler.begin();
                let encoding = FrequencyModelEncoding::parse(
                    cursor.u8(&format!("{field}/modelEncoding"))?,
                    &field,
                )?;
                let frequencies = read_frequency_model(&mut cursor, encoding, &field)?;
                profiler.finish(model_marker, DecodeProfileStage::ModelParseAndTableBuild);
                let payload = take_profiled_payload(&mut cursor, payload_length, &field, profiler)?;
                scratch.decode(payload, &frequencies, decoded_length, &field, profiler)?
            }
            StreamMode::SemanticContext4Rans => {
                let model_marker = profiler.begin();
                if predictor != SpatialPredictor::None {
                    return Err(stream(
                        &field,
                        "semantic-context rANS must not carry a spatial predictor",
                    ));
                }
                let frequencies = read_context_frequency_models(&mut cursor, &field)?;
                profiler.finish(model_marker, DecodeProfileStage::ModelParseAndTableBuild);
                let payload = take_profiled_payload(&mut cursor, payload_length, &field, profiler)?;
                let contexts = semantic_contexts_for_stream(
                    logical_index,
                    &decoded_streams,
                    sh0_transform,
                    decoded_length,
                )?;
                scratch.decode_context4(payload, &frequencies, &contexts, &field, profiler)?
            }
        };
        let transform_marker = profiler.begin();
        inverse_spatial_predictor_in_place(&mut decoded, predictor)?;
        profiler.finish(
            transform_marker,
            DecodeProfileStage::InverseSpatialAndSemanticTransforms,
        );
        let bookkeeping_marker = profiler.begin();
        if decoded_streams[logical_index].replace(decoded).is_some() {
            return Err(stream(
                "streams",
                format!("storage order repeats semantic stream {logical_index}"),
            ));
        }
        profiler.finish(bookkeeping_marker, DecodeProfileStage::Bookkeeping);
    }
    let envelope_marker = profiler.begin();
    if !cursor.is_empty() {
        return Err(length(
            "resource",
            format!("Resource has {} trailing bytes", cursor.remaining()),
        ));
    }
    profiler.finish(envelope_marker, DecodeProfileStage::EnvelopeParse);
    let bookkeeping_marker = profiler.begin();
    let mut streams = decoded_streams
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            value.ok_or_else(|| stream("streams", format!("semantic stream {index} is absent")))
        })
        .collect::<PageResult<Vec<_>>>()?;
    profiler.finish(bookkeeping_marker, DecodeProfileStage::Bookkeeping);
    let transform_marker = profiler.begin();
    inverse_u16_pair_streams(&mut streams, [0, 1], position_x_transform)?;
    inverse_u16_pair_streams(&mut streams, [2, 3], position_y_transform)?;
    inverse_u16_pair_streams(&mut streams, [4, 5], position_z_transform)?;
    inverse_triplet_streams(&mut streams, [6, 7, 8], scale_transform)?;
    inverse_triplet_streams(&mut streams, [9, 10, 11], quaternion_transform)?;
    inverse_triplet_streams(&mut streams, [13, 14, 15], sh0_transform)?;
    profiler.finish(
        transform_marker,
        DecodeProfileStage::InverseSpatialAndSemanticTransforms,
    );
    let move_to_front_marker = profiler.begin();
    if sh_degree != 0 {
        inverse_sh_label_streams(
            &mut streams,
            [17, 18],
            sh_label_transform,
            sh_label_alphabet_size,
        )?;
    }
    profiler.finish(move_to_front_marker, DecodeProfileStage::MoveToFront);
    let materialization_marker = profiler.begin();
    let canonical = canonical_from_absolute_streams(bounds, &streams, shape)?;
    profiler.finish(
        materialization_marker,
        DecodeProfileStage::CanonicalMaterialization,
    );
    Ok(canonical)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn take_profiled_payload<'a, P: DecodeProfileSink>(
    cursor: &mut Cursor<'a>,
    payload_length: usize,
    field: &str,
    profiler: &mut P,
) -> PageResult<&'a [u8]> {
    let marker = profiler.begin();
    let payload = cursor.take(payload_length, &format!("{field}/payload"))?;
    profiler.finish(marker, DecodeProfileStage::EnvelopeParse);
    Ok(payload)
}

fn validate_canonical_page(canonical: &[u8], shape: PageShape) -> PageResult<()> {
    if canonical.len() != shape.canonical_bytes {
        return Err(length(
            "canonicalPage",
            format!(
                "canonical Page has {} bytes; expected {}",
                canonical.len(),
                shape.canonical_bytes
            ),
        ));
    }
    parse_gaussian_codebook_q16_page(canonical, shape.splat_count, shape.sh_degree)
        .map_err(|error| codebook("canonicalPage", &error))?;
    Ok(())
}

fn sh_label_alphabet_size(sh_degree: u8, entry_count: u32) -> PageResult<usize> {
    match (sh_degree, entry_count) {
        (0, 0) => Ok(0),
        (0, _) => Err(stream(
            "entryCount",
            "degree-zero Page must bind SharedTable entryCount 0",
        )),
        (1..=3, 1..=65_536) => usize::try_from(entry_count).map_err(|_| {
            limit(
                "entryCount",
                "SharedTable entry count cannot be represented on this target",
            )
        }),
        (1..=3, _) => Err(limit(
            "entryCount",
            "nonzero-SH Page SharedTable entryCount must be in 1..=65536",
        )),
        _ => Err(limit("shDegree", "SH degree must be in 0..=3")),
    }
}

fn validate_sh_label_range(
    streams: &[Vec<u8>],
    sh_degree: u8,
    alphabet_size: usize,
) -> PageResult<()> {
    if sh_degree == 0 {
        return Ok(());
    }
    let low = streams
        .get(17)
        .ok_or_else(|| stream("shLabels", "low-byte SH-label stream is absent"))?;
    let high = streams
        .get(18)
        .ok_or_else(|| stream("shLabels", "high-byte SH-label stream is absent"))?;
    if low.len() != high.len() {
        return Err(length(
            "shLabels",
            "SH-label streams have different lengths",
        ));
    }
    for (&low, &high) in low.iter().zip(high) {
        let label = u16::from(low) | u16::from(high) << 8;
        if usize::from(label) >= alphabet_size {
            return Err(stream(
                "shLabels",
                format!("SH label {label} is outside bound SharedTable entryCount {alphabet_size}"),
            ));
        }
    }
    Ok(())
}

fn plane_offsets(lengths: &[usize]) -> PageResult<Vec<usize>> {
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(lengths.len())
        .map_err(|error| allocation("planeOffsets", &error))?;
    let mut offset = POSITION_BOUNDS_BYTES;
    for &length in lengths {
        offsets.push(offset);
        offset = offset
            .checked_add(length)
            .ok_or_else(|| limit("planeOffsets", "canonical plane offset overflowed usize"))?;
    }
    Ok(offsets)
}

fn absolute_position_streams(canonical: &[u8], shape: PageShape) -> PageResult<Vec<Vec<u8>>> {
    let lengths = shape.stream_lengths();
    let offsets = plane_offsets(&lengths)?;
    let mut streams = Vec::new();
    streams
        .try_reserve_exact(6)
        .map_err(|error| allocation("positionStreams", &error))?;
    for _ in 0..6 {
        let mut plane = Vec::new();
        plane
            .try_reserve_exact(shape.count)
            .map_err(|error| allocation("positionStream", &error))?;
        plane.resize(shape.count, 0);
        streams.push(plane);
    }
    for axis in 0..3 {
        let low_offset = offsets[axis * 2];
        let high_offset = offsets[axis * 2 + 1];
        let mut value = 0_u16;
        for index in 0..shape.count {
            let delta = u16::from(canonical[low_offset + index])
                | u16::from(canonical[high_offset + index]) << 8;
            value = value.wrapping_add(delta);
            streams[axis * 2][index] = value as u8;
            streams[axis * 2 + 1][index] = (value >> 8) as u8;
        }
    }
    Ok(streams)
}

#[allow(clippy::needless_range_loop)]
fn absolute_streams(canonical: &[u8], shape: PageShape) -> PageResult<Vec<Vec<u8>>> {
    let lengths = shape.stream_lengths();
    let offsets = plane_offsets(&lengths)?;
    let mut streams = Vec::new();
    streams
        .try_reserve_exact(shape.stream_count)
        .map_err(|error| allocation("streams", &error))?;
    for (index, &plane_length) in lengths.iter().enumerate() {
        let end = offsets[index]
            .checked_add(plane_length)
            .ok_or_else(|| limit("canonicalPage", "plane range overflowed usize"))?;
        streams.push(
            canonical
                .get(offsets[index]..end)
                .ok_or_else(|| length("canonicalPage", "canonical plane is truncated"))?
                .to_vec(),
        );
    }
    for axis in 0..3 {
        let mut value = 0_u16;
        for index in 0..shape.count {
            let delta =
                u16::from(streams[axis * 2][index]) | u16::from(streams[axis * 2 + 1][index]) << 8;
            value = value.wrapping_add(delta);
            streams[axis * 2][index] = value as u8;
            streams[axis * 2 + 1][index] = (value >> 8) as u8;
        }
    }
    for stream_index in [6, 7, 8, 9, 10, 11, 13, 14, 15, 16] {
        let mut value = 0_u8;
        for byte in &mut streams[stream_index] {
            value = value.wrapping_add(*byte);
            *byte = value;
        }
    }
    if shape.sh_degree != 0 {
        let mut value = 0_u16;
        for index in 0..shape.count {
            let delta = u16::from(streams[17][index]) | u16::from(streams[18][index]) << 8;
            value = value.wrapping_add(delta);
            streams[17][index] = value as u8;
            streams[18][index] = (value >> 8) as u8;
        }
    }
    Ok(streams)
}

fn canonical_from_absolute_streams(
    bounds: &[u8],
    streams: &[Vec<u8>],
    shape: PageShape,
) -> PageResult<Vec<u8>> {
    if bounds.len() != POSITION_BOUNDS_BYTES {
        return Err(length(
            "positionBounds",
            "position bounds have the wrong length",
        ));
    }
    let lengths = shape.stream_lengths();
    if streams.len() != shape.stream_count
        || streams
            .iter()
            .zip(&lengths)
            .any(|(stream, &length)| stream.len() != length)
    {
        return Err(length(
            "streams",
            "semantic stream catalog has inconsistent lengths",
        ));
    }
    let offsets = plane_offsets(&lengths)?;
    let mut canonical = Vec::new();
    canonical
        .try_reserve_exact(shape.canonical_bytes)
        .map_err(|error| allocation("canonicalPage", &error))?;
    canonical.resize(shape.canonical_bytes, 0);
    canonical[..POSITION_BOUNDS_BYTES].copy_from_slice(bounds);
    for axis in 0..3 {
        let mut previous = 0_u16;
        for index in 0..shape.count {
            let value =
                u16::from(streams[axis * 2][index]) | u16::from(streams[axis * 2 + 1][index]) << 8;
            let delta = value.wrapping_sub(previous);
            previous = value;
            canonical[offsets[axis * 2] + index] = delta as u8;
            canonical[offsets[axis * 2 + 1] + index] = (delta >> 8) as u8;
        }
    }
    for stream_index in [6, 7, 8, 9, 10, 11, 13, 14, 15, 16] {
        let mut previous = 0_u8;
        for (index, &value) in streams[stream_index].iter().enumerate() {
            canonical[offsets[stream_index] + index] = value.wrapping_sub(previous);
            previous = value;
        }
    }
    canonical[offsets[12]..offsets[12] + lengths[12]].copy_from_slice(&streams[12]);
    if shape.sh_degree != 0 {
        let mut previous = 0_u16;
        for index in 0..shape.count {
            let value = u16::from(streams[17][index]) | u16::from(streams[18][index]) << 8;
            let delta = value.wrapping_sub(previous);
            previous = value;
            canonical[offsets[17] + index] = delta as u8;
            canonical[offsets[18] + index] = (delta >> 8) as u8;
        }
    }
    validate_canonical_page(&canonical, shape)?;
    Ok(canonical)
}

fn stream_storage_order(sh_degree: u8, sh0_transform: TripletTransform) -> PageResult<Vec<usize>> {
    let expected = if sh_degree == 0 {
        17
    } else if sh_degree <= 3 {
        19
    } else {
        return Err(limit("shDegree", "SH degree must be in 0..=3"));
    };
    let mut order = Vec::with_capacity(expected);
    order.extend(0..9);
    order.push(12);
    order.extend(9..12);
    order.extend(match sh0_transform {
        TripletTransform::None | TripletTransform::RedAnchor | TripletTransform::Chain => {
            [13, 14, 15]
        }
        TripletTransform::GreenAnchor => [14, 13, 15],
        TripletTransform::BlueAnchor => [15, 13, 14],
    });
    order.push(16);
    if sh_degree != 0 {
        order.extend([17, 18]);
    }
    if order.len() != expected {
        return Err(stream("streams", "storage order has the wrong length"));
    }
    Ok(order)
}

enum SemanticContexts<'a> {
    PackedSelectors { bytes: &'a [u8], length: usize },
    HighBits(&'a [u8]),
    ChainHighBits { first: &'a [u8], delta: &'a [u8] },
}

impl SemanticContexts<'_> {
    fn len(&self) -> usize {
        match self {
            Self::PackedSelectors { length, .. } => *length,
            Self::HighBits(bytes) | Self::ChainHighBits { first: bytes, .. } => bytes.len(),
        }
    }

    fn get(&self, index: usize) -> Option<u8> {
        match self {
            Self::PackedSelectors { bytes, length } => {
                (index < *length).then(|| (bytes[index / 4] >> ((index % 4) * 2)) & 3)
            }
            Self::HighBits(bytes) => bytes.get(index).map(|value| value >> 6),
            Self::ChainHighBits { first, delta } => first
                .get(index)
                .zip(delta.get(index))
                .map(|(&first, &delta)| first.wrapping_add(delta) >> 6),
        }
    }
}

fn semantic_contexts_for_stream(
    logical_index: usize,
    streams: &[Option<Vec<u8>>],
    sh0_transform: TripletTransform,
    expected_length: usize,
) -> PageResult<SemanticContexts<'_>> {
    let require = |index: usize| -> PageResult<&[u8]> {
        let value = streams
            .get(index)
            .and_then(Option::as_deref)
            .ok_or_else(|| {
                stream(
                    "streams",
                    format!("semantic context dependency stream {index} is unavailable"),
                )
            })?;
        if index == 12 || value.len() == expected_length {
            Ok(value)
        } else {
            Err(length(
                "streams",
                format!("semantic context dependency stream {index} has the wrong length"),
            ))
        }
    };
    if (9..=11).contains(&logical_index) {
        let packed = require(12)?;
        if packed.len() < expected_length.div_ceil(4) {
            return Err(length(
                "streams/12",
                "packed quaternion selector stream is truncated",
            ));
        }
        return Ok(SemanticContexts::PackedSelectors {
            bytes: packed,
            length: expected_length,
        });
    }
    match (sh0_transform, logical_index) {
        (TripletTransform::None | TripletTransform::RedAnchor, 14 | 15) => {
            Ok(SemanticContexts::HighBits(require(13)?))
        }
        (TripletTransform::GreenAnchor, 13 | 15) => Ok(SemanticContexts::HighBits(require(14)?)),
        (TripletTransform::BlueAnchor, 13 | 14) => Ok(SemanticContexts::HighBits(require(15)?)),
        (TripletTransform::Chain, 14) => Ok(SemanticContexts::HighBits(require(13)?)),
        (TripletTransform::Chain, 15) => Ok(SemanticContexts::ChainHighBits {
            first: require(13)?,
            delta: require(14)?,
        }),
        _ => Err(stream(
            "streams",
            format!("semantic context mode is invalid for stream {logical_index}"),
        )),
    }
}

fn transform_triplet(
    first: &[u8],
    second: &[u8],
    third: &[u8],
    transform: TripletTransform,
) -> PageResult<[Vec<u8>; 3]> {
    if first.len() != second.len() || first.len() != third.len() {
        return Err(length("triplet", "triplet streams have different lengths"));
    }
    let mut a = Vec::with_capacity(first.len());
    let mut b = Vec::with_capacity(first.len());
    let mut c = Vec::with_capacity(first.len());
    for ((&first, &second), &third) in first.iter().zip(second).zip(third) {
        let value = match transform {
            TripletTransform::None => [first, second, third],
            TripletTransform::GreenAnchor => [
                first.wrapping_sub(second),
                second,
                third.wrapping_sub(second),
            ],
            TripletTransform::RedAnchor => {
                [first, second.wrapping_sub(first), third.wrapping_sub(first)]
            }
            TripletTransform::BlueAnchor => {
                [first.wrapping_sub(third), second.wrapping_sub(third), third]
            }
            TripletTransform::Chain => [
                first,
                second.wrapping_sub(first),
                third.wrapping_sub(second),
            ],
        };
        a.push(value[0]);
        b.push(value[1]);
        c.push(value[2]);
    }
    Ok([a, b, c])
}

#[allow(clippy::needless_range_loop)]
fn inverse_triplet_streams(
    streams: &mut [Vec<u8>],
    indices: [usize; 3],
    transform: TripletTransform,
) -> PageResult<()> {
    if transform == TripletTransform::None {
        return Ok(());
    }
    let count = streams
        .get(indices[0])
        .ok_or_else(|| stream("streams", "triplet stream is absent"))?
        .len();
    if streams.get(indices[1]).map(Vec::len) != Some(count)
        || streams.get(indices[2]).map(Vec::len) != Some(count)
    {
        return Err(length("streams", "triplet streams have different lengths"));
    }
    for index in 0..count {
        let a = streams[indices[0]][index];
        let b = streams[indices[1]][index];
        let c = streams[indices[2]][index];
        let original = match transform {
            TripletTransform::None => [a, b, c],
            TripletTransform::GreenAnchor => [a.wrapping_add(b), b, c.wrapping_add(b)],
            TripletTransform::RedAnchor => [a, b.wrapping_add(a), c.wrapping_add(a)],
            TripletTransform::BlueAnchor => [a.wrapping_add(c), b.wrapping_add(c), c],
            TripletTransform::Chain => {
                let second = b.wrapping_add(a);
                [a, second, c.wrapping_add(second)]
            }
        };
        streams[indices[0]][index] = original[0];
        streams[indices[1]][index] = original[1];
        streams[indices[2]][index] = original[2];
    }
    Ok(())
}

fn transform_u16_pair(
    low: &[u8],
    high: &[u8],
    transform: U16PairTransform,
) -> PageResult<[Vec<u8>; 2]> {
    if low.len() != high.len() {
        return Err(length("u16Pair", "u16-pair streams have different lengths"));
    }
    if transform == U16PairTransform::None {
        return Ok([low.to_vec(), high.to_vec()]);
    }
    let width = spatial_width(low.len())?;
    let mut folded_low = Vec::with_capacity(low.len());
    let mut folded_high = Vec::with_capacity(low.len());
    for index in 0..low.len() {
        let value = u16::from(low[index]) | u16::from(high[index]) << 8;
        let predicted = if index % width == 0 {
            0
        } else {
            u16::from(low[index - 1]) | u16::from(high[index - 1]) << 8
        };
        let signed = value.wrapping_sub(predicted).cast_signed();
        let signed = i32::from(signed);
        let folded = u16::try_from((signed << 1) ^ (signed >> 15))
            .expect("signed-u16 fold stays in 0..=65535");
        folded_low.push(folded as u8);
        folded_high.push((folded >> 8) as u8);
    }
    Ok([folded_low, folded_high])
}

fn inverse_u16_pair_streams(
    streams: &mut [Vec<u8>],
    indices: [usize; 2],
    transform: U16PairTransform,
) -> PageResult<()> {
    if transform == U16PairTransform::None {
        return Ok(());
    }
    let count = streams
        .get(indices[0])
        .ok_or_else(|| stream("streams", "u16-pair stream is absent"))?
        .len();
    if streams.get(indices[1]).map(Vec::len) != Some(count) {
        return Err(length("streams", "u16-pair streams have different lengths"));
    }
    let width = spatial_width(count)?;
    let (low, high) = two_streams_mut(streams, indices, "u16-pair")?;
    for (low_row, high_row) in low.chunks_mut(width).zip(high.chunks_mut(width)) {
        let mut previous = 0_u16;
        for (low, high) in low_row.iter_mut().zip(high_row) {
            let folded = u16::from(*low) | u16::from(*high) << 8;
            let signed = (folded >> 1).cast_signed() ^ -((folded & 1).cast_signed());
            let value = previous.wrapping_add(signed.cast_unsigned());
            *low = value as u8;
            *high = (value >> 8) as u8;
            previous = value;
        }
    }
    Ok(())
}

fn two_streams_mut<'a>(
    streams: &'a mut [Vec<u8>],
    indices: [usize; 2],
    field: &str,
) -> PageResult<(&'a mut Vec<u8>, &'a mut Vec<u8>)> {
    if indices[0] == indices[1] {
        return Err(stream(field, "stream indices must be distinct"));
    }
    if indices[0] < indices[1] {
        let (before, after) = streams.split_at_mut(indices[1]);
        Ok((
            before
                .get_mut(indices[0])
                .ok_or_else(|| stream(field, "first stream is absent"))?,
            after
                .first_mut()
                .ok_or_else(|| stream(field, "second stream is absent"))?,
        ))
    } else {
        let (before, after) = streams.split_at_mut(indices[0]);
        Ok((
            after
                .first_mut()
                .ok_or_else(|| stream(field, "first stream is absent"))?,
            before
                .get_mut(indices[1])
                .ok_or_else(|| stream(field, "second stream is absent"))?,
        ))
    }
}

fn transform_sh_labels(
    low: &[u8],
    high: &[u8],
    transform: ShLabelTransform,
    alphabet_size: usize,
) -> PageResult<[Vec<u8>; 2]> {
    if low.len() != high.len() {
        return Err(length(
            "shLabels",
            "SH-label streams have different lengths",
        ));
    }
    if transform == ShLabelTransform::None {
        return Ok([low.to_vec(), high.to_vec()]);
    }
    let mut state = MoveToFrontEncoderState::new(low.len(), alphabet_size)?;
    let mut rank_low = Vec::with_capacity(low.len());
    let mut rank_high = Vec::with_capacity(low.len());
    for (&low, &high) in low.iter().zip(high) {
        let symbol = u16::from(low) | u16::from(high) << 8;
        let rank = state.encode(symbol)?;
        rank_low.push(rank as u8);
        rank_high.push((rank >> 8) as u8);
    }
    Ok([rank_low, rank_high])
}

fn inverse_sh_label_streams(
    streams: &mut [Vec<u8>],
    indices: [usize; 2],
    transform: ShLabelTransform,
    alphabet_size: usize,
) -> PageResult<()> {
    let [low_index, high_index] = indices;
    if low_index == high_index || low_index >= streams.len() || high_index >= streams.len() {
        return Err(stream("shLabels", "SH-label stream indices are invalid"));
    }
    let (low, high) = if low_index < high_index {
        let (before_high, from_high) = streams.split_at_mut(high_index);
        (&mut before_high[low_index], &mut from_high[0])
    } else {
        let (before_low, from_low) = streams.split_at_mut(low_index);
        (&mut from_low[0], &mut before_low[high_index])
    };
    if low.len() != high.len() {
        return Err(length(
            "shLabels",
            "SH-label streams have different lengths",
        ));
    }
    if transform == ShLabelTransform::MoveToFront {
        let mut state = MoveToFrontDecoderState::new(low.len(), alphabet_size)?;
        for (low, high) in low.iter_mut().zip(high.iter_mut()) {
            let rank = u16::from(*low) | u16::from(*high) << 8;
            let symbol = state.decode(rank)?;
            *low = symbol as u8;
            *high = (symbol >> 8) as u8;
        }
    } else {
        // MTF selection is intrinsically bounded by `alphabet_size`; raw label
        // streams need the equivalent explicit manifest-context check.
        for (&low, &high) in low.iter().zip(high.iter()) {
            let label = u16::from(low) | u16::from(high) << 8;
            if usize::from(label) >= alphabet_size {
                return Err(stream(
                    "shLabels",
                    format!(
                        "SH label {label} is outside bound SharedTable entryCount {alphabet_size}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn select_triplet_transform(
    absolute: &[Vec<u8>],
    encoded: &mut [Option<EncodedStream>],
    indices: [usize; 3],
) -> PageResult<TripletTransform> {
    let source = indices.map(|index| {
        absolute
            .get(index)
            .ok_or_else(|| stream("streams", format!("triplet source {index} is absent")))
    });
    let [first_source, second_source, third_source] = source;
    let source = [first_source?, second_source?, third_source?];
    let current = indices.map(|index| {
        encoded
            .get(index)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or_else(|| stream("streams", format!("triplet stream {index} is absent")))
    });
    let mut best_transform = TripletTransform::None;
    let mut best_streams = [
        current[0].clone()?,
        current[1].clone()?,
        current[2].clone()?,
    ];
    let mut best_length: usize = best_streams.iter().map(EncodedStream::framed_length).sum();
    for transform in TripletTransform::ALL.into_iter().skip(1) {
        let transformed = transform_triplet(source[0], source[1], source[2], transform)?;
        let candidate = [
            encode_predictor_stream(&transformed[0])?,
            encode_predictor_stream(&transformed[1])?,
            encode_predictor_stream(&transformed[2])?,
        ];
        let candidate_length = candidate.iter().map(EncodedStream::framed_length).sum();
        if (candidate_length, transform) < (best_length, best_transform) {
            best_length = candidate_length;
            best_transform = transform;
            best_streams = candidate;
        }
    }
    for (index, value) in indices.into_iter().zip(best_streams) {
        encoded[index] = Some(value);
    }
    Ok(best_transform)
}

fn select_u16_pair_transform(
    absolute: &[Vec<u8>],
    encoded: &mut [EncodedStream],
    indices: [usize; 2],
) -> PageResult<U16PairTransform> {
    let low = absolute
        .get(indices[0])
        .ok_or_else(|| stream("positions", "low-byte position stream is absent"))?;
    let high = absolute
        .get(indices[1])
        .ok_or_else(|| stream("positions", "high-byte position stream is absent"))?;
    let mut best_transform = U16PairTransform::None;
    let mut best_streams = [
        encoded
            .get(indices[0])
            .cloned()
            .ok_or_else(|| stream("positions", "encoded low-byte stream is absent"))?,
        encoded
            .get(indices[1])
            .cloned()
            .ok_or_else(|| stream("positions", "encoded high-byte stream is absent"))?,
    ];
    let mut best_length: usize = best_streams.iter().map(EncodedStream::framed_length).sum();
    for transform in U16PairTransform::ALL.into_iter().skip(1) {
        let transformed = transform_u16_pair(low, high, transform)?;
        let candidate = [
            encode_predictor_stream(&transformed[0])?,
            encode_predictor_stream(&transformed[1])?,
        ];
        let candidate_length = candidate.iter().map(EncodedStream::framed_length).sum();
        if (candidate_length, transform) < (best_length, best_transform) {
            best_length = candidate_length;
            best_transform = transform;
            best_streams = candidate;
        }
    }
    for (index, value) in indices.into_iter().zip(best_streams) {
        encoded[index] = value;
    }
    Ok(best_transform)
}

fn select_sh_label_transform(
    absolute: &[Vec<u8>],
    encoded: &mut [Option<EncodedStream>],
    indices: [usize; 2],
    alphabet_size: usize,
) -> PageResult<ShLabelTransform> {
    let low = absolute
        .get(indices[0])
        .ok_or_else(|| stream("shLabels", "low-byte SH-label stream is absent"))?;
    let high = absolute
        .get(indices[1])
        .ok_or_else(|| stream("shLabels", "high-byte SH-label stream is absent"))?;
    let mut best_transform = ShLabelTransform::None;
    let mut best_streams = [
        encoded[indices[0]]
            .clone()
            .ok_or_else(|| stream("shLabels", "encoded low-byte SH-label stream is absent"))?,
        encoded[indices[1]]
            .clone()
            .ok_or_else(|| stream("shLabels", "encoded high-byte SH-label stream is absent"))?,
    ];
    let mut best_length: usize = best_streams.iter().map(EncodedStream::framed_length).sum();
    for transform in ShLabelTransform::ALL.into_iter().skip(1) {
        let transformed = transform_sh_labels(low, high, transform, alphabet_size)?;
        let candidate = [
            encode_predictor_stream(&transformed[0])?,
            encode_predictor_stream(&transformed[1])?,
        ];
        let candidate_length = candidate.iter().map(EncodedStream::framed_length).sum();
        if (candidate_length, transform) < (best_length, best_transform) {
            best_length = candidate_length;
            best_transform = transform;
            best_streams = candidate;
        }
    }
    for (index, value) in indices.into_iter().zip(best_streams) {
        encoded[index] = Some(value);
    }
    Ok(best_transform)
}

fn improve_quaternion_semantic_context(
    absolute: &[Vec<u8>],
    encoded: &mut [Option<EncodedStream>],
    transform: TripletTransform,
) -> PageResult<()> {
    let source = transform_triplet(&absolute[9], &absolute[10], &absolute[11], transform)?;
    let packed = &absolute[12];
    let count = source[0].len();
    let mut contexts = Vec::with_capacity(count);
    for index in 0..count {
        contexts.push((packed[index / 4] >> ((index % 4) * 2)) & 3);
    }
    for (index, bytes) in [9, 10, 11].into_iter().zip(source.iter()) {
        let candidate = encode_semantic_context_stream(bytes, &contexts)?;
        let current = encoded[index]
            .as_ref()
            .ok_or_else(|| stream("streams", format!("quaternion stream {index} is absent")))?;
        if (candidate.framed_length(), candidate.mode) < (current.framed_length(), current.mode) {
            encoded[index] = Some(candidate);
        }
    }
    Ok(())
}

fn improve_sh0_semantic_context(
    absolute: &[Vec<u8>],
    encoded: &mut [Option<EncodedStream>],
    transform: TripletTransform,
) -> PageResult<()> {
    let source = transform_triplet(&absolute[13], &absolute[14], &absolute[15], transform)?;
    let context_sources: [Option<Vec<u8>>; 3] = match transform {
        TripletTransform::None | TripletTransform::RedAnchor => {
            [None, Some(source[0].clone()), Some(source[0].clone())]
        }
        TripletTransform::GreenAnchor => [Some(source[1].clone()), None, Some(source[1].clone())],
        TripletTransform::BlueAnchor => [Some(source[2].clone()), Some(source[2].clone()), None],
        TripletTransform::Chain => {
            let second = source[0]
                .iter()
                .zip(&source[1])
                .map(|(&first, &second_minus_first)| first.wrapping_add(second_minus_first))
                .collect::<Vec<_>>();
            [None, Some(source[0].clone()), Some(second)]
        }
    };
    for (local_index, context_source) in context_sources.into_iter().enumerate() {
        let Some(context_source) = context_source else {
            continue;
        };
        let contexts = context_source
            .into_iter()
            .map(|value| value >> 6)
            .collect::<Vec<_>>();
        let candidate = encode_semantic_context_stream(&source[local_index], &contexts)?;
        let index = 13 + local_index;
        let current = encoded[index]
            .as_ref()
            .ok_or_else(|| stream("streams", format!("SH0 stream {index} is absent")))?;
        if (candidate.framed_length(), candidate.mode) < (current.framed_length(), current.mode) {
            encoded[index] = Some(candidate);
        }
    }
    Ok(())
}

fn encode_stream(bytes: &[u8]) -> PageResult<EncodedStream> {
    let decoded_length =
        u32::try_from(bytes.len()).map_err(|_| limit("stream", "decoded length exceeds u32"))?;
    let mut best = EncodedStream {
        mode: StreamMode::Raw,
        predictor: SpatialPredictor::None,
        decoded_length,
        frequencies: None,
        context_frequencies: None,
        payload: bytes.to_vec(),
    };
    if bytes.is_empty() {
        return Ok(best);
    }
    let (frequencies, payload) = rans_encode(bytes)?;
    let candidate = EncodedStream {
        mode: StreamMode::Rans,
        predictor: SpatialPredictor::None,
        decoded_length,
        frequencies: Some(frequencies),
        context_frequencies: None,
        payload,
    };
    if (candidate.framed_length(), candidate.mode) < (best.framed_length(), best.mode) {
        best = candidate;
    }
    Ok(best)
}

fn encode_predictor_stream(bytes: &[u8]) -> PageResult<EncodedStream> {
    let mut best = None::<EncodedStream>;
    for predictor in SpatialPredictor::ALL {
        let residual = apply_spatial_predictor(bytes, predictor)?;
        let mut candidate = encode_stream(&residual)?;
        candidate.predictor = predictor;
        if best.as_ref().is_none_or(|current| {
            (
                candidate.framed_length(),
                candidate.predictor,
                candidate.mode,
            ) < (current.framed_length(), current.predictor, current.mode)
        }) {
            best = Some(candidate);
        }
    }
    best.ok_or_else(|| stream("stream", "predictor search produced no candidate"))
}

fn encode_semantic_context_stream(bytes: &[u8], contexts: &[u8]) -> PageResult<EncodedStream> {
    let decoded_length =
        u32::try_from(bytes.len()).map_err(|_| limit("stream", "decoded length exceeds u32"))?;
    let (context_frequencies, payload) = rans_encode_context4(bytes, contexts)?;
    Ok(EncodedStream {
        mode: StreamMode::SemanticContext4Rans,
        predictor: SpatialPredictor::None,
        decoded_length,
        frequencies: None,
        context_frequencies: Some(context_frequencies),
        payload,
    })
}

fn apply_spatial_predictor(bytes: &[u8], predictor: SpatialPredictor) -> PageResult<Vec<u8>> {
    if predictor == SpatialPredictor::None {
        return Ok(bytes.to_vec());
    }
    let width = spatial_width(bytes.len())?;
    let mut residual = Vec::with_capacity(bytes.len());
    for index in 0..bytes.len() {
        let predicted = if index % width == 0 {
            0
        } else {
            bytes[index - 1]
        };
        residual.push(bytes[index].wrapping_sub(predicted));
    }
    Ok(residual)
}

fn inverse_spatial_predictor_in_place(
    bytes: &mut [u8],
    predictor: SpatialPredictor,
) -> PageResult<()> {
    if predictor == SpatialPredictor::None {
        return Ok(());
    }
    let width = spatial_width(bytes.len())?;
    for row in bytes.chunks_mut(width) {
        let mut previous = 0_u8;
        for value in row {
            *value = value.wrapping_add(previous);
            previous = *value;
        }
    }
    Ok(())
}

fn spatial_width(length: usize) -> PageResult<usize> {
    if length == 0 {
        return Err(limit("stream", "spatial predictor stream must be nonempty"));
    }
    let mut width = 1_usize;
    while width
        .checked_mul(width)
        .ok_or_else(|| limit("stream", "spatial predictor width overflowed usize"))?
        < length
    {
        width += 1;
    }
    Ok(width)
}

const SH_LABEL_ALPHABET_SIZE: usize = u16::MAX as usize + 1;
const EMPTY_MTF_SYMBOL: u32 = u32::MAX;

struct MoveToFrontEncoderState {
    tree: FenwickTree,
    symbol_positions: Vec<usize>,
    front: usize,
}

impl MoveToFrontEncoderState {
    fn new(sequence_length: usize, alphabet_size: usize) -> PageResult<Self> {
        if !(1..=SH_LABEL_ALPHABET_SIZE).contains(&alphabet_size) {
            return Err(limit(
                "entryCount",
                "move-to-front alphabet must be in 1..=65536",
            ));
        }
        let position_count = sequence_length
            .checked_add(alphabet_size)
            .ok_or_else(|| limit("shLabels", "move-to-front position count overflowed usize"))?;
        let first_symbol_position = sequence_length
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front offset overflowed usize"))?;
        let active_length = position_count
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front storage length overflowed usize"))?;
        let mut active = Vec::new();
        active
            .try_reserve_exact(active_length)
            .map_err(|error| allocation("shLabels", &error))?;
        active.resize(active_length, 0_u32);
        active[first_symbol_position..].fill(1);
        let tree = FenwickTree::from_values(active)?;
        let mut symbol_positions = Vec::new();
        symbol_positions
            .try_reserve_exact(alphabet_size)
            .map_err(|error| allocation("shLabels", &error))?;
        symbol_positions.extend(first_symbol_position..=position_count);
        Ok(Self {
            tree,
            symbol_positions,
            front: sequence_length,
        })
    }

    fn encode(&mut self, symbol: u16) -> PageResult<u16> {
        let position = *self
            .symbol_positions
            .get(usize::from(symbol))
            .ok_or_else(|| stream("shLabels", "SH label exceeds move-to-front alphabet"))?;
        let rank = u16::try_from(self.tree.prefix_sum(position - 1))
            .map_err(|_| stream("shLabels", "move-to-front rank exceeds u16"))?;
        self.move_symbol(symbol, position)?;
        Ok(rank)
    }

    fn move_symbol(&mut self, symbol: u16, old_position: usize) -> PageResult<()> {
        if self.front == 0 {
            return Err(stream(
                "shLabels",
                "move-to-front exhausted its reserved positions",
            ));
        }
        self.tree.add(old_position, -1)?;
        self.tree.add(self.front, 1)?;
        self.symbol_positions[usize::from(symbol)] = self.front;
        self.front -= 1;
        Ok(())
    }
}

const MTF_WORD_BITS: usize = u64::BITS as usize;
const MTF_WORDS_PER_BLOCK: usize = 16;
const MTF_BLOCKS_PER_SUPERBLOCK: usize = 16;

/// Decoder-oriented order-statistic set for move-to-front positions.
///
/// Encoding needs prefix sums for an already-known symbol and keeps the
/// Fenwick tree above. Decoding instead performs one select and two updates for
/// every SH label. A compact three-level bitset makes those updates constant
/// time and keeps selection scans short and contiguous, avoiding three
/// independent Fenwick walks through a roughly 512-KiB tree per label.
struct MoveToFrontActivePositions {
    words: Vec<u64>,
    block_counts: Vec<u16>,
    superblock_counts: Vec<u16>,
    position_count: usize,
    total: u32,
}

impl MoveToFrontActivePositions {
    fn new(position_count: usize, first_active: usize) -> PageResult<Self> {
        if first_active == 0 || first_active > position_count {
            return Err(stream("shLabels", "move-to-front active range is invalid"));
        }
        let bit_count = position_count
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front bit count overflowed usize"))?;
        let word_count = bit_count.div_ceil(MTF_WORD_BITS);
        let block_count = word_count.div_ceil(MTF_WORDS_PER_BLOCK);
        let superblock_count = block_count.div_ceil(MTF_BLOCKS_PER_SUPERBLOCK);

        let mut words = Vec::new();
        words
            .try_reserve_exact(word_count)
            .map_err(|error| allocation("shLabels", &error))?;
        words.resize(word_count, 0_u64);
        for position in first_active..=position_count {
            words[position / MTF_WORD_BITS] |= 1_u64 << (position % MTF_WORD_BITS);
        }

        let mut block_counts = Vec::new();
        block_counts
            .try_reserve_exact(block_count)
            .map_err(|error| allocation("shLabels", &error))?;
        for block in words.chunks(MTF_WORDS_PER_BLOCK) {
            let count = block.iter().map(|word| word.count_ones()).sum::<u32>();
            block_counts.push(
                u16::try_from(count)
                    .map_err(|_| limit("shLabels", "move-to-front block count exceeds u16"))?,
            );
        }

        let mut superblock_counts = Vec::new();
        superblock_counts
            .try_reserve_exact(superblock_count)
            .map_err(|error| allocation("shLabels", &error))?;
        for superblock in block_counts.chunks(MTF_BLOCKS_PER_SUPERBLOCK) {
            let count = superblock
                .iter()
                .map(|&value| u32::from(value))
                .sum::<u32>();
            superblock_counts
                .push(u16::try_from(count).map_err(|_| {
                    limit("shLabels", "move-to-front superblock count exceeds u16")
                })?);
        }

        let total = u32::try_from(position_count - first_active + 1)
            .map_err(|_| limit("shLabels", "move-to-front active count exceeds u32"))?;
        if superblock_counts
            .iter()
            .map(|&value| u32::from(value))
            .sum::<u32>()
            != total
        {
            return Err(stream(
                "shLabels",
                "move-to-front active hierarchy is inconsistent",
            ));
        }
        Ok(Self {
            words,
            block_counts,
            superblock_counts,
            position_count,
            total,
        })
    }

    #[cfg(test)]
    fn select(&self, order: u32) -> PageResult<usize> {
        self.select_from(1, order)
    }

    fn select_from(&self, first_possible: usize, order: u32) -> PageResult<usize> {
        if order == 0 || order > self.total {
            return Err(stream(
                "shLabels",
                format!("move-to-front order {order} is outside 1..={}", self.total),
            ));
        }
        if first_possible == 0 || first_possible > self.position_count {
            return Err(stream(
                "shLabels",
                "move-to-front first possible position is outside its table",
            ));
        }

        // Decoder construction and every successful move maintain an inactive
        // prefix through `front`. The production caller supplies `front + 1`,
        // so each hierarchy walk can skip count buckets that are known empty.
        let first_word = first_possible / MTF_WORD_BITS;
        let first_bit = first_possible % MTF_WORD_BITS;
        debug_assert!(
            first_bit == 0 || self.words[first_word] & ((1_u64 << first_bit) - 1) == 0,
            "move-to-front inactive prefix contains an active position"
        );
        let first_block = first_word / MTF_WORDS_PER_BLOCK;
        let first_superblock = first_block / MTF_BLOCKS_PER_SUPERBLOCK;
        let mut remaining = order;
        let superblock = first_superblock
            + select_count_bucket(
                self.superblock_counts
                    .get(first_superblock..)
                    .ok_or_else(|| {
                        stream("shLabels", "move-to-front first superblock is absent")
                    })?,
                &mut remaining,
            )
            .ok_or_else(|| stream("shLabels", "move-to-front superblock selection failed"))?;
        let superblock_block_start = superblock * MTF_BLOCKS_PER_SUPERBLOCK;
        let block_start = if superblock == first_superblock {
            first_block
        } else {
            superblock_block_start
        };
        let block_end =
            (superblock_block_start + MTF_BLOCKS_PER_SUPERBLOCK).min(self.block_counts.len());
        let block = block_start
            + select_count_bucket(&self.block_counts[block_start..block_end], &mut remaining)
                .ok_or_else(|| stream("shLabels", "move-to-front block selection failed"))?;
        let block_word_start = block * MTF_WORDS_PER_BLOCK;
        let word_start = if block == first_block {
            first_word
        } else {
            block_word_start
        };
        let word_end = (block_word_start + MTF_WORDS_PER_BLOCK).min(self.words.len());
        let mut word_index = word_start;
        while word_index < word_end {
            let count = self.words[word_index].count_ones();
            if remaining <= count {
                break;
            }
            remaining -= count;
            word_index += 1;
        }
        let word = *self
            .words
            .get(word_start..word_end)
            .and_then(|words| words.get(word_index - word_start))
            .ok_or_else(|| stream("shLabels", "move-to-front word selection failed"))?;
        let bit = select_set_bit(word, remaining)?;
        let position = word_index
            .checked_mul(MTF_WORD_BITS)
            .and_then(|base| base.checked_add(bit))
            .ok_or_else(|| limit("shLabels", "move-to-front selected position overflowed"))?;
        debug_assert!(position >= first_possible);
        if position == 0 || position > self.position_count {
            return Err(stream(
                "shLabels",
                "move-to-front selected position is outside its table",
            ));
        }
        Ok(position)
    }

    fn move_position(&mut self, old_position: usize, new_position: usize) -> PageResult<()> {
        if old_position == 0
            || old_position > self.position_count
            || new_position == 0
            || new_position > self.position_count
        {
            return Err(stream("shLabels", "move-to-front update index is invalid"));
        }
        if old_position == new_position {
            return Err(stream(
                "shLabels",
                "move-to-front positions must be distinct",
            ));
        }

        let old_word_index = old_position / MTF_WORD_BITS;
        let new_word_index = new_position / MTF_WORD_BITS;
        let old_mask = 1_u64 << (old_position % MTF_WORD_BITS);
        let new_mask = 1_u64 << (new_position % MTF_WORD_BITS);
        let old_word = *self
            .words
            .get(old_word_index)
            .ok_or_else(|| stream("shLabels", "move-to-front update word is absent"))?;
        if old_word & old_mask == 0 {
            return Err(stream(
                "shLabels",
                "move-to-front removed an inactive position",
            ));
        }
        if old_word_index == new_word_index {
            if old_word & new_mask != 0 {
                return Err(stream(
                    "shLabels",
                    "move-to-front inserted an active position",
                ));
            }
            let moved_word = (old_word & !old_mask) | new_mask;
            debug_assert_eq!(moved_word.count_ones(), old_word.count_ones());
            self.words[old_word_index] = moved_word;
            return Ok(());
        }

        let new_word = *self
            .words
            .get(new_word_index)
            .ok_or_else(|| stream("shLabels", "move-to-front update word is absent"))?;
        if new_word & new_mask != 0 {
            return Err(stream(
                "shLabels",
                "move-to-front inserted an active position",
            ));
        }

        let old_block = old_word_index / MTF_WORDS_PER_BLOCK;
        let new_block = new_word_index / MTF_WORDS_PER_BLOCK;
        if old_block == new_block {
            debug_assert_eq!(
                old_word.count_ones() + new_word.count_ones(),
                (old_word & !old_mask).count_ones() + (new_word | new_mask).count_ones()
            );
            self.words[old_word_index] = old_word & !old_mask;
            self.words[new_word_index] = new_word | new_mask;
            return Ok(());
        }

        let old_block_count = *self
            .block_counts
            .get(old_block)
            .ok_or_else(|| stream("shLabels", "move-to-front update block is absent"))?;
        let new_block_count = *self
            .block_counts
            .get(new_block)
            .ok_or_else(|| stream("shLabels", "move-to-front update block is absent"))?;
        let next_old_block_count = old_block_count
            .checked_sub(1)
            .ok_or_else(|| stream("shLabels", "move-to-front block count underflowed"))?;
        let next_new_block_count = new_block_count
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front block count overflowed"))?;
        debug_assert_eq!(
            u32::from(next_old_block_count) + u32::from(next_new_block_count),
            u32::from(old_block_count) + u32::from(new_block_count)
        );

        let old_superblock = old_block / MTF_BLOCKS_PER_SUPERBLOCK;
        let new_superblock = new_block / MTF_BLOCKS_PER_SUPERBLOCK;
        if old_superblock == new_superblock {
            self.words[old_word_index] = old_word & !old_mask;
            self.words[new_word_index] = new_word | new_mask;
            self.block_counts[old_block] = next_old_block_count;
            self.block_counts[new_block] = next_new_block_count;
            return Ok(());
        }

        let old_superblock_count = *self
            .superblock_counts
            .get(old_superblock)
            .ok_or_else(|| stream("shLabels", "move-to-front update superblock is absent"))?;
        let new_superblock_count = *self
            .superblock_counts
            .get(new_superblock)
            .ok_or_else(|| stream("shLabels", "move-to-front update superblock is absent"))?;
        let next_old_superblock_count = old_superblock_count
            .checked_sub(1)
            .ok_or_else(|| stream("shLabels", "move-to-front superblock count underflowed"))?;
        let next_new_superblock_count = new_superblock_count
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front superblock count overflowed"))?;
        debug_assert_eq!(
            u32::from(next_old_superblock_count) + u32::from(next_new_superblock_count),
            u32::from(old_superblock_count) + u32::from(new_superblock_count)
        );

        self.words[old_word_index] = old_word & !old_mask;
        self.words[new_word_index] = new_word | new_mask;
        self.block_counts[old_block] = next_old_block_count;
        self.block_counts[new_block] = next_new_block_count;
        self.superblock_counts[old_superblock] = next_old_superblock_count;
        self.superblock_counts[new_superblock] = next_new_superblock_count;
        Ok(())
    }
}

fn select_count_bucket(counts: &[u16], remaining: &mut u32) -> Option<usize> {
    for (index, &count) in counts.iter().enumerate() {
        let count = u32::from(count);
        if *remaining <= count {
            return Some(index);
        }
        *remaining -= count;
    }
    None
}

fn select_set_bit(mut word: u64, mut order: u32) -> PageResult<usize> {
    if order == 0 || order > word.count_ones() {
        return Err(stream(
            "shLabels",
            "move-to-front bit order is outside the selected word",
        ));
    }
    let mut offset = 0_usize;
    for half in [32_u32, 16, 8, 4, 2, 1] {
        let mask = (1_u64 << half) - 1;
        let lower = word & mask;
        let lower_count = lower.count_ones();
        if order > lower_count {
            order -= lower_count;
            word >>= half;
            offset += half as usize;
        } else {
            word = lower;
        }
    }
    if word & 1 == 0 || order != 1 {
        return Err(stream(
            "shLabels",
            "move-to-front bit selection did not converge",
        ));
    }
    Ok(offset)
}

struct MoveToFrontDecoderState {
    active: MoveToFrontActivePositions,
    position_symbols: Vec<u32>,
    front: usize,
}

impl MoveToFrontDecoderState {
    fn new(sequence_length: usize, alphabet_size: usize) -> PageResult<Self> {
        if !(1..=SH_LABEL_ALPHABET_SIZE).contains(&alphabet_size) {
            return Err(limit(
                "entryCount",
                "move-to-front alphabet must be in 1..=65536",
            ));
        }
        let position_count = sequence_length
            .checked_add(alphabet_size)
            .ok_or_else(|| limit("shLabels", "move-to-front position count overflowed usize"))?;
        let first_symbol_position = sequence_length
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front offset overflowed usize"))?;
        let active_length = position_count
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front storage length overflowed usize"))?;
        let active = MoveToFrontActivePositions::new(position_count, first_symbol_position)?;
        let mut position_symbols = Vec::new();
        position_symbols
            .try_reserve_exact(active_length)
            .map_err(|error| allocation("shLabels", &error))?;
        position_symbols.resize(active_length, EMPTY_MTF_SYMBOL);
        for symbol in 0..alphabet_size {
            position_symbols[first_symbol_position + symbol] = symbol as u32;
        }
        Ok(Self {
            active,
            position_symbols,
            front: sequence_length,
        })
    }

    fn decode(&mut self, rank: u16) -> PageResult<u16> {
        let order = u32::from(rank)
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front order overflowed u32"))?;
        let first_possible = self
            .front
            .checked_add(1)
            .ok_or_else(|| limit("shLabels", "move-to-front front position overflowed usize"))?;
        let position = self.active.select_from(first_possible, order)?;
        let symbol = *self
            .position_symbols
            .get(position)
            .ok_or_else(|| stream("shLabels", "move-to-front position exceeds its table"))?;
        if symbol == EMPTY_MTF_SYMBOL {
            return Err(stream(
                "shLabels",
                "move-to-front rank selected an empty position",
            ));
        }
        let symbol = u16::try_from(symbol)
            .map_err(|_| stream("shLabels", "move-to-front symbol exceeds u16"))?;
        self.move_symbol(symbol, position)?;
        Ok(symbol)
    }

    fn move_symbol(&mut self, symbol: u16, old_position: usize) -> PageResult<()> {
        if self.front == 0 {
            return Err(stream(
                "shLabels",
                "move-to-front exhausted its reserved positions",
            ));
        }
        self.active.move_position(old_position, self.front)?;
        self.position_symbols[old_position] = EMPTY_MTF_SYMBOL;
        self.position_symbols[self.front] = u32::from(symbol);
        self.front -= 1;
        Ok(())
    }
}

struct FenwickTree {
    values: Vec<u32>,
}

impl FenwickTree {
    fn from_values(mut values: Vec<u32>) -> PageResult<Self> {
        for index in 1..values.len() {
            let parent = index
                .checked_add(index & index.wrapping_neg())
                .ok_or_else(|| limit("shLabels", "Fenwick parent overflowed usize"))?;
            if parent < values.len() {
                values[parent] = values[parent]
                    .checked_add(values[index])
                    .ok_or_else(|| limit("shLabels", "Fenwick count overflowed u32"))?;
            }
        }
        Ok(Self { values })
    }

    fn prefix_sum(&self, mut index: usize) -> u32 {
        let mut sum = 0_u32;
        while index != 0 {
            sum += self.values[index];
            index &= index - 1;
        }
        sum
    }

    fn add(&mut self, mut index: usize, delta: i32) -> PageResult<()> {
        if index == 0 || index >= self.values.len() {
            return Err(stream("shLabels", "Fenwick update index is invalid"));
        }
        while index < self.values.len() {
            self.values[index] = if delta >= 0 {
                self.values[index]
                    .checked_add(delta as u32)
                    .ok_or_else(|| limit("shLabels", "Fenwick count overflowed u32"))?
            } else {
                self.values[index]
                    .checked_sub(delta.unsigned_abs())
                    .ok_or_else(|| stream("shLabels", "Fenwick count underflowed u32"))?
            };
            index = index
                .checked_add(index & index.wrapping_neg())
                .ok_or_else(|| limit("shLabels", "Fenwick update overflowed usize"))?;
        }
        Ok(())
    }
}

fn normalized_frequencies(bytes: &[u8]) -> PageResult<[u16; 256]> {
    if bytes.is_empty() {
        return Err(model("model", "cannot build a model for an empty stream"));
    }
    let mut counts = [0_u64; 256];
    for &byte in bytes {
        counts[usize::from(byte)] += 1;
    }
    normalized_frequencies_from_counts(&counts, bytes.len() as u64)
}

fn normalized_frequencies_from_counts(counts: &[u64; 256], total: u64) -> PageResult<[u16; 256]> {
    if total == 0 {
        return Err(model("model", "cannot normalize an empty histogram"));
    }
    let observed_total = counts.iter().try_fold(0_u64, |sum, &count| {
        sum.checked_add(count)
            .ok_or_else(|| limit("model", "histogram total overflowed u64"))
    })?;
    if observed_total != total {
        return Err(model(
            "model",
            format!("histogram total {observed_total} differs from expected {total}"),
        ));
    }
    let nonzero = counts.iter().filter(|&&count| count != 0).count();
    if nonzero > SCALE as usize {
        return Err(limit(
            "model",
            "alphabet exceeds the rANS normalization total",
        ));
    }
    let remaining = u64::from(SCALE) - nonzero as u64;
    let mut frequencies = [0_u16; 256];
    let mut remainders = Vec::with_capacity(nonzero);
    let mut assigned = 0_u64;
    for (symbol, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let scaled = count
            .checked_mul(remaining)
            .ok_or_else(|| limit("model", "frequency normalization overflowed u64"))?;
        let extra = scaled / total;
        frequencies[symbol] = u16::try_from(1 + extra)
            .map_err(|_| limit("model", "normalized frequency exceeds u16"))?;
        assigned += extra;
        remainders.push((scaled % total, symbol));
    }
    let leftover = usize::try_from(remaining - assigned)
        .map_err(|_| limit("model", "leftover frequency exceeds usize"))?;
    remainders.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    if leftover > remainders.len() {
        return Err(model("model", "normalization produced excess leftovers"));
    }
    for &(_, symbol) in remainders.iter().take(leftover) {
        frequencies[symbol] = frequencies[symbol]
            .checked_add(1)
            .ok_or_else(|| limit("model", "normalized frequency overflowed u16"))?;
    }
    validate_frequencies(&frequencies, "model")?;
    Ok(frequencies)
}

fn validate_frequencies(frequencies: &[u16; 256], field: &str) -> PageResult<()> {
    let sum = frequencies.iter().try_fold(0_u32, |sum, &frequency| {
        sum.checked_add(u32::from(frequency))
            .ok_or_else(|| limit(field, "frequency sum overflowed u32"))
    })?;
    if sum != SCALE {
        return Err(model(
            field,
            format!("normalized frequencies sum to {sum}; expected {SCALE}"),
        ));
    }
    Ok(())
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

fn read_compact_uleb(cursor: &mut Cursor<'_>, symbol: usize, field: &str) -> PageResult<u16> {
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
                    format!("frequency {symbol} exceeds normalization total"),
                ));
            }
            return u16::try_from(value)
                .map_err(|_| limit(field, "frequency cannot be represented as u16"));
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
    .expect("frequency-model candidate set is nonempty")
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
                .expect("validated model has one symbol");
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
) -> PageResult<[u16; 256]> {
    let mut frequencies = [0_u16; 256];
    let mut partial_sum = 0_u32;
    match encoding {
        FrequencyModelEncoding::DenseUleb => {
            for (symbol, frequency) in frequencies[..255].iter_mut().enumerate() {
                let value = read_compact_uleb(cursor, symbol, field)?;
                partial_sum = partial_sum
                    .checked_add(u32::from(value))
                    .ok_or_else(|| limit(field, "compact model sum overflowed u32"))?;
                if partial_sum > SCALE {
                    return Err(model(field, "compact model exceeds normalization total"));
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
                .ok_or_else(|| model(field, "sparse model has no symbols"))?;
            for symbol in 0..last {
                if bitmap[symbol / 8] & (1 << (symbol % 8)) == 0 {
                    continue;
                }
                let value = read_compact_uleb(cursor, symbol, field)?;
                if value == 0 {
                    return Err(model(field, format!("sparse frequency {symbol} is zero")));
                }
                partial_sum = partial_sum
                    .checked_add(u32::from(value))
                    .ok_or_else(|| limit(field, "sparse model sum overflowed u32"))?;
                if partial_sum >= SCALE {
                    return Err(model(
                        field,
                        "sparse model leaves no frequency for its final symbol",
                    ));
                }
                frequencies[symbol] = value;
            }
            frequencies[last] =
                u16::try_from(SCALE - partial_sum).expect("rANS residual frequency fits u16");
        }
    }
    validate_frequencies(&frequencies, field)?;
    if select_frequency_model_encoding(&frequencies) != encoding {
        return Err(model(
            field,
            "frequency model does not use its canonical shortest encoding",
        ));
    }
    Ok(frequencies)
}

fn context_frequency_models_length(frequencies: &[[u16; 256]; 4]) -> usize {
    frequencies
        .iter()
        .map(|model| {
            if model.iter().all(|&frequency| frequency == 0) {
                1
            } else {
                let encoding = select_frequency_model_encoding(model);
                2 + frequency_model_payload_length(model, encoding)
            }
        })
        .sum()
}

fn write_context_frequency_models(frequencies: &[[u16; 256]; 4], output: &mut Vec<u8>) {
    for model in frequencies {
        if model.iter().all(|&frequency| frequency == 0) {
            output.push(0);
        } else {
            output.push(1);
            let encoding = select_frequency_model_encoding(model);
            output.push(encoding as u8);
            write_frequency_model(model, encoding, output);
        }
    }
}

fn read_context_frequency_models(
    cursor: &mut Cursor<'_>,
    field: &str,
) -> PageResult<ContextFrequencyModels> {
    let mut frequencies = Box::new([[0_u16; 256]; 4]);
    for (context, model_slot) in frequencies.iter_mut().enumerate() {
        match cursor.u8(field)? {
            0 => {}
            1 => {
                let encoding = FrequencyModelEncoding::parse(cursor.u8(field)?, field)?;
                *model_slot = read_frequency_model(cursor, encoding, field)?;
            }
            marker => {
                return Err(model(
                    field,
                    format!("semantic context {context} has invalid marker {marker}"),
                ));
            }
        }
    }
    if frequencies
        .iter()
        .all(|model| model.iter().all(|&frequency| frequency == 0))
    {
        return Err(model(field, "semantic-context rANS has no active models"));
    }
    Ok(frequencies)
}

fn cumulative_frequencies(frequencies: &[u16; 256]) -> [u16; 256] {
    let mut cumulative = [0_u16; 256];
    let mut next = 0_u16;
    for (slot, &frequency) in cumulative.iter_mut().zip(frequencies) {
        *slot = next;
        next = next.wrapping_add(frequency);
    }
    cumulative
}

fn rans_encode(bytes: &[u8]) -> PageResult<([u16; 256], Vec<u8>)> {
    let frequencies = normalized_frequencies(bytes)?;
    let payload = rans_encode_with_frequencies(bytes, &frequencies)?;
    Ok((frequencies, payload))
}

fn rans_encode_context4(
    bytes: &[u8],
    contexts: &[u8],
) -> PageResult<(ContextFrequencyModels, Vec<u8>)> {
    if bytes.is_empty() || bytes.len() != contexts.len() {
        return Err(stream(
            "stream",
            "semantic-context input lengths are invalid",
        ));
    }
    let mut counts = Box::new([[0_u64; 256]; 4]);
    let mut totals = [0_u64; 4];
    for (&byte, &context) in bytes.iter().zip(contexts) {
        let context = usize::from(context);
        if context >= 4 {
            return Err(stream(
                "stream",
                format!("semantic context {context} is outside 0..4"),
            ));
        }
        counts[context][usize::from(byte)] += 1;
        totals[context] += 1;
    }
    let mut frequencies = Box::new([[0_u16; 256]; 4]);
    for context in 0..4 {
        if totals[context] != 0 {
            frequencies[context] =
                normalized_frequencies_from_counts(&counts[context], totals[context])?;
        }
    }
    let payload = rans_encode_with_context4_frequencies(bytes, contexts, &frequencies)?;
    Ok((frequencies, payload))
}

fn rans_encode_with_context4_frequencies(
    bytes: &[u8],
    contexts: &[u8],
    frequencies: &[[u16; 256]; 4],
) -> PageResult<Vec<u8>> {
    if bytes.is_empty() || bytes.len() != contexts.len() {
        return Err(stream(
            "stream",
            "semantic-context input lengths are invalid",
        ));
    }
    let cumulative = frequencies.map(|model| {
        if model.iter().all(|&frequency| frequency == 0) {
            [0_u16; 256]
        } else {
            cumulative_frequencies(&model)
        }
    });
    let mut states = [RANS_L; RANS_LANES];
    let mut renormalized = Vec::new();
    renormalized
        .try_reserve(bytes.len())
        .map_err(|error| allocation("payload", &error))?;
    for (index, (&byte, &context)) in bytes.iter().zip(contexts).enumerate().rev() {
        let context = usize::from(context);
        if context >= 4 {
            return Err(stream(
                "stream",
                format!("semantic context {context} is outside 0..4"),
            ));
        }
        let frequency = u32::from(frequencies[context][usize::from(byte)]);
        if frequency == 0 {
            return Err(model(
                "stream",
                format!("context {context} assigns zero frequency to symbol {byte}"),
            ));
        }
        let start = u32::from(cumulative[context][usize::from(byte)]);
        let maximum = ((RANS_L >> GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1) << 8)
            .checked_mul(frequency)
            .ok_or_else(|| limit("payload", "rANS renormalization bound overflowed u32"))?;
        let state = &mut states[index & (RANS_LANES - 1)];
        while *state >= maximum {
            renormalized.push(*state as u8);
            *state >>= 8;
        }
        *state = ((*state / frequency) << GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1)
            + (*state % frequency)
            + start;
    }
    frame_rans_payload(states, renormalized)
}

fn rans_encode_with_frequencies(bytes: &[u8], frequencies: &[u16; 256]) -> PageResult<Vec<u8>> {
    validate_frequencies(frequencies, "model")?;
    if bytes.is_empty() {
        return Err(stream("stream", "rANS input must be nonempty"));
    }
    let cumulative = cumulative_frequencies(frequencies);
    let mut states = [RANS_L; RANS_LANES];
    let mut renormalized = Vec::new();
    renormalized
        .try_reserve(bytes.len())
        .map_err(|error| allocation("payload", &error))?;
    for (index, &byte) in bytes.iter().enumerate().rev() {
        let frequency = u32::from(frequencies[usize::from(byte)]);
        if frequency == 0 {
            return Err(model(
                "model",
                format!("model assigns zero frequency to symbol {byte}"),
            ));
        }
        let start = u32::from(cumulative[usize::from(byte)]);
        let maximum = ((RANS_L >> GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1) << 8)
            .checked_mul(frequency)
            .ok_or_else(|| limit("payload", "rANS renormalization bound overflowed u32"))?;
        let state = &mut states[index & (RANS_LANES - 1)];
        while *state >= maximum {
            renormalized.push(*state as u8);
            *state >>= 8;
        }
        *state = ((*state / frequency) << GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1)
            + (*state % frequency)
            + start;
    }
    frame_rans_payload(states, renormalized)
}

fn frame_rans_payload(states: [u32; RANS_LANES], mut renormalized: Vec<u8>) -> PageResult<Vec<u8>> {
    renormalized.reverse();
    let capacity = RANS_LANES
        .checked_mul(4)
        .and_then(|prefix| prefix.checked_add(renormalized.len()))
        .ok_or_else(|| limit("payload", "framed rANS payload length overflowed usize"))?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(capacity)
        .map_err(|error| allocation("payload", &error))?;
    for state in states {
        payload.extend_from_slice(&state.to_le_bytes());
    }
    payload.extend_from_slice(&renormalized);
    Ok(payload)
}

#[derive(Default)]
struct RansDecodeScratch {
    symbols: Vec<u8>,
}

impl RansDecodeScratch {
    fn ensure_symbols(&mut self, count: usize, field: &str) -> PageResult<()> {
        if self.symbols.len() < count {
            self.symbols
                .try_reserve_exact(count - self.symbols.len())
                .map_err(|error| allocation(field, &error))?;
            self.symbols.resize(count, 0);
        }
        Ok(())
    }

    fn build_table(
        &mut self,
        frequencies: &[u16; 256],
        cumulative: &[u16; 256],
        table_index: usize,
        field: &str,
    ) -> PageResult<()> {
        validate_frequencies(frequencies, field)?;
        let table_start = table_index
            .checked_mul(SCALE as usize)
            .ok_or_else(|| limit(field, "decode-table offset overflowed usize"))?;
        let table_end = table_start
            .checked_add(SCALE as usize)
            .ok_or_else(|| limit(field, "decode-table length overflowed usize"))?;
        self.ensure_symbols(table_end, field)?;
        for symbol in 0..256 {
            let start = usize::from(cumulative[symbol]);
            let end = start + usize::from(frequencies[symbol]);
            self.symbols[table_start + start..table_start + end].fill(symbol as u8);
        }
        Ok(())
    }

    fn decode<P: DecodeProfileSink>(
        &mut self,
        payload: &[u8],
        frequencies: &[u16; 256],
        length: usize,
        field: &str,
        profiler: &mut P,
    ) -> PageResult<Vec<u8>> {
        if length == 0 {
            return Err(stream(field, "rANS decoded length must be nonzero"));
        }
        let model_marker = profiler.begin();
        let cumulative = cumulative_frequencies(frequencies);
        self.build_table(frequencies, &cumulative, 0, field)?;
        profiler.finish(model_marker, DecodeProfileStage::ModelParseAndTableBuild);
        let entropy_marker = profiler.begin();
        let mut states = read_rans_states(payload, field)?;
        let mut payload_cursor = RANS_LANES * 4;
        let mut output = Vec::new();
        output
            .try_reserve_exact(length)
            .map_err(|error| allocation(field, &error))?;
        output.resize(length, 0);
        let symbols = self
            .symbols
            .get(..SCALE as usize)
            .ok_or_else(|| stream(field, "rANS decode table is incomplete"))?;
        let unrolled_length = length - length % RANS_LANES;
        let mut index = 0;
        while index < unrolled_length {
            output[index] = decode_rans_symbol(
                &mut states[0],
                payload,
                &mut payload_cursor,
                symbols,
                0,
                frequencies,
                &cumulative,
                field,
            )?;
            output[index + 1] = decode_rans_symbol(
                &mut states[1],
                payload,
                &mut payload_cursor,
                symbols,
                0,
                frequencies,
                &cumulative,
                field,
            )?;
            output[index + 2] = decode_rans_symbol(
                &mut states[2],
                payload,
                &mut payload_cursor,
                symbols,
                0,
                frequencies,
                &cumulative,
                field,
            )?;
            output[index + 3] = decode_rans_symbol(
                &mut states[3],
                payload,
                &mut payload_cursor,
                symbols,
                0,
                frequencies,
                &cumulative,
                field,
            )?;
            index += RANS_LANES;
        }
        while index < length {
            let lane = index & (RANS_LANES - 1);
            output[index] = decode_rans_symbol(
                &mut states[lane],
                payload,
                &mut payload_cursor,
                symbols,
                0,
                frequencies,
                &cumulative,
                field,
            )?;
            index += 1;
        }
        validate_rans_close(states, payload_cursor, payload.len(), field)?;
        profiler.finish(entropy_marker, DecodeProfileStage::EntropyDecode);
        Ok(output)
    }

    fn decode_context4<P: DecodeProfileSink>(
        &mut self,
        payload: &[u8],
        frequencies: &[[u16; 256]; 4],
        contexts: &SemanticContexts<'_>,
        field: &str,
        profiler: &mut P,
    ) -> PageResult<Vec<u8>> {
        if contexts.len() == 0 {
            return Err(stream(field, "semantic-context output must be nonempty"));
        }
        let model_marker = profiler.begin();
        let cumulative = frequencies.map(|model| {
            if model.iter().all(|&frequency| frequency == 0) {
                [0_u16; 256]
            } else {
                cumulative_frequencies(&model)
            }
        });
        let mut active = [false; 4];
        for (context, frequency) in frequencies.iter().enumerate() {
            if frequency.iter().any(|&value| value != 0) {
                self.build_table(frequency, &cumulative[context], context, field)?;
                active[context] = true;
            }
        }
        profiler.finish(model_marker, DecodeProfileStage::ModelParseAndTableBuild);
        let entropy_marker = profiler.begin();
        let mut states = read_rans_states(payload, field)?;
        let mut payload_cursor = RANS_LANES * 4;
        let mut output = Vec::new();
        output
            .try_reserve_exact(contexts.len())
            .map_err(|error| allocation(field, &error))?;
        output.resize(contexts.len(), 0);
        for index in 0..contexts.len() {
            let context = usize::from(
                contexts
                    .get(index)
                    .ok_or_else(|| length(field, "semantic context source is truncated"))?,
            );
            if context >= 4 || !active[context] {
                return Err(model(
                    field,
                    format!("semantic context {context} has no active model"),
                ));
            }
            let table_start = context * SCALE as usize;
            output[index] = decode_rans_symbol(
                &mut states[index & (RANS_LANES - 1)],
                payload,
                &mut payload_cursor,
                &self.symbols,
                table_start,
                &frequencies[context],
                &cumulative[context],
                field,
            )?;
        }
        validate_rans_close(states, payload_cursor, payload.len(), field)?;
        profiler.finish(entropy_marker, DecodeProfileStage::EntropyDecode);
        Ok(output)
    }
}

#[inline]
fn decode_rans_symbol(
    state: &mut u32,
    payload: &[u8],
    payload_cursor: &mut usize,
    symbols: &[u8],
    table_start: usize,
    frequencies: &[u16; 256],
    cumulative: &[u16; 256],
    field: &str,
) -> PageResult<u8> {
    let slot = (*state & SCALE_MASK) as usize;
    let symbol = *symbols
        .get(table_start + slot)
        .ok_or_else(|| stream(field, "rANS slot is outside its decode table"))?;
    *state = u32::from(frequencies[usize::from(symbol)])
        * (*state >> GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_SCALE_BITS_V1)
        + slot as u32
        - u32::from(cumulative[usize::from(symbol)]);
    renormalize_state(state, payload, payload_cursor, field)?;
    Ok(symbol)
}

fn read_rans_states(payload: &[u8], field: &str) -> PageResult<[u32; RANS_LANES]> {
    if payload.len() < RANS_LANES * 4 {
        return Err(length(
            field,
            "rANS payload is truncated before lane states",
        ));
    }
    let mut states = [0_u32; RANS_LANES];
    for (lane, state) in states.iter_mut().enumerate() {
        let start = lane * 4;
        *state = u32::from_le_bytes(
            payload[start..start + 4]
                .try_into()
                .expect("checked lane state has four bytes"),
        );
        if *state < RANS_L {
            return Err(stream(
                field,
                format!("rANS lane {lane} starts below its normalization bound"),
            ));
        }
    }
    Ok(states)
}

fn renormalize_state(
    state: &mut u32,
    payload: &[u8],
    cursor: &mut usize,
    field: &str,
) -> PageResult<()> {
    while *state < RANS_L {
        let byte = payload
            .get(*cursor)
            .copied()
            .ok_or_else(|| length(field, "rANS payload is truncated during renormalization"))?;
        *cursor += 1;
        *state = (*state << 8) | u32::from(byte);
    }
    Ok(())
}

fn validate_rans_close(
    states: [u32; RANS_LANES],
    cursor: usize,
    payload_length: usize,
    field: &str,
) -> PageResult<()> {
    if cursor != payload_length {
        return Err(length(
            field,
            format!(
                "rANS payload has {} trailing bytes",
                payload_length - cursor
            ),
        ));
    }
    if states.iter().any(|&state| state != RANS_L) {
        return Err(stream(field, "rANS final lane state is noncanonical"));
    }
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, length: usize, field: &str) -> PageResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| limit(field, "Resource offset overflowed usize"))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| length_error(field, "Resource is truncated"))?;
        self.offset = end;
        Ok(value)
    }

    fn u8(&mut self, field: &str) -> PageResult<u8> {
        Ok(self.take(1, field)?[0])
    }

    fn u32(&mut self, field: &str) -> PageResult<u32> {
        Ok(u32::from_le_bytes(
            self.take(4, field)?
                .try_into()
                .expect("checked u32 field has four bytes"),
        ))
    }

    const fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    const fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }
}

fn limit(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::LimitExceeded,
        field,
        message,
    )
}

fn length(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16PageRansError {
    length_error(field, message)
}

fn length_error(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::LengthMismatch,
        field,
        message,
    )
}

fn header(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::InvalidHeader,
        field,
        message,
    )
}

fn model(field: impl Into<String>, message: impl Into<String>) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::InvalidModel,
        field,
        message,
    )
}

fn stream(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::InvalidStream,
        field,
        message,
    )
}

fn allocation(
    field: impl Into<String>,
    error: &TryReserveError,
) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::AllocationFailed,
        field,
        format!("could not allocate native Page storage: {error}"),
    )
}

fn codebook(
    field: impl Into<String>,
    error: &impl fmt::Display,
) -> GaussianCodebookQ16PageRansError {
    GaussianCodebookQ16PageRansError::new(
        GaussianCodebookQ16PageRansErrorCode::CodebookQ16,
        field,
        error.to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::codebook_q16::{
        GaussianCodebookQ16Record, encode_gaussian_codebook_q16_page,
    };
    use sha2::{Digest as _, Sha256};

    fn page(count: usize, degree: u8, position_variant: u16, appearance_bias: u8) -> Vec<u8> {
        let records = (0..count)
            .map(|index| {
                let value = index as u16;
                GaussianCodebookQ16Record::new(
                    [
                        value.wrapping_mul(251_u16.wrapping_add(position_variant)),
                        value.wrapping_mul(509_u16.wrapping_sub(position_variant)),
                        value.wrapping_add(position_variant),
                    ],
                    [
                        (index as u8).wrapping_add(appearance_bias),
                        127_u8.wrapping_add(appearance_bias),
                        (255 - index as u8).wrapping_add(appearance_bias),
                    ],
                    [1, 128, 254],
                    (index & 3) as u8,
                    [
                        (index as u8).wrapping_add(appearance_bias),
                        128,
                        255 - index as u8,
                    ],
                    index as u8,
                    (degree != 0).then_some(value.wrapping_mul(17)),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let variant = f64::from(position_variant) / 1024.0;
        encode_gaussian_codebook_q16_page(
            degree,
            [-2.0 - variant, -3.0, -4.0],
            [2.0 + variant, 3.0, 4.0],
            &records,
        )
        .unwrap()
    }

    #[test]
    fn native_page_roundtrips_all_degrees_deterministically() {
        for degree in 0..=3 {
            let entry_count = if degree == 0 { 0 } else { 65_536 };
            let canonical = page(1_025, degree, 0, 0);
            let first =
                encode_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, degree, entry_count)
                    .unwrap();
            let second =
                encode_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, degree, entry_count)
                    .unwrap();
            assert_eq!(first, second, "degree {degree}");
            assert_eq!(
                decode_gaussian_codebook_q16_page_rans_v1(&first, 1_025, degree, entry_count,)
                    .unwrap(),
                canonical,
                "degree {degree}"
            );
        }
    }

    #[derive(Default)]
    struct CountingDecodeProfile {
        envelope: usize,
        model: usize,
        entropy: usize,
        transforms: usize,
        move_to_front: usize,
        materialization: usize,
        bookkeeping: usize,
    }

    impl DecodeProfileSink for CountingDecodeProfile {
        type Marker = ();

        fn begin(&mut self) {}

        fn finish(&mut self, (): (), stage: DecodeProfileStage) {
            match stage {
                DecodeProfileStage::EnvelopeParse => self.envelope += 1,
                DecodeProfileStage::ModelParseAndTableBuild => self.model += 1,
                DecodeProfileStage::EntropyDecode => self.entropy += 1,
                DecodeProfileStage::InverseSpatialAndSemanticTransforms => {
                    self.transforms += 1;
                }
                DecodeProfileStage::MoveToFront => self.move_to_front += 1,
                DecodeProfileStage::CanonicalMaterialization => self.materialization += 1,
                DecodeProfileStage::Bookkeeping => self.bookkeeping += 1,
            }
        }
    }

    #[test]
    fn production_decode_stage_boundaries_cover_every_stream_and_final_transform() {
        const COUNT: u32 = 1_025;
        const DEGREE: u8 = 3;
        let canonical = page(COUNT as usize, DEGREE, 0, 0);
        let encoded =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, COUNT, DEGREE, 65_536).unwrap();
        let mut profile = CountingDecodeProfile::default();
        assert_eq!(
            decode_gaussian_codebook_q16_page_rans_impl(
                &encoded,
                COUNT,
                DEGREE,
                65_536,
                &mut profile,
            )
            .unwrap(),
            canonical
        );

        assert_eq!(std::mem::size_of::<NoDecodeProfile>(), 0);
        assert_eq!(profile.envelope, 2 + 2 * 19);
        assert!(profile.model > 0);
        assert_eq!(profile.entropy, 19);
        assert_eq!(profile.transforms, 20);
        assert_eq!(profile.move_to_front, 1);
        assert_eq!(profile.materialization, 1);
        assert_eq!(profile.bookkeeping, 21);
    }

    #[cfg(feature = "page-rans-profile")]
    #[test]
    fn opt_in_wall_clock_profile_preserves_exact_decode_and_error_contracts() {
        const COUNT: u32 = 1_025;
        const DEGREE: u8 = 3;
        let canonical = page(COUNT as usize, DEGREE, 0, 0);
        let encoded =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, COUNT, DEGREE, 65_536).unwrap();
        let regular =
            decode_gaussian_codebook_q16_page_rans_v1(&encoded, COUNT, DEGREE, 65_536).unwrap();
        let (profiled, profile) =
            decode_gaussian_codebook_q16_page_rans_profiled_v1(&encoded, COUNT, DEGREE, 65_536)
                .unwrap();
        assert_eq!(profiled, regular);
        assert_eq!(profiled, canonical);
        assert_eq!(
            profile.stage_total(),
            profile.envelope_parse
                + profile.model_parse_and_table_build
                + profile.entropy_decode
                + profile.inverse_spatial_and_semantic_transforms
                + profile.move_to_front
                + profile.canonical_materialization
                + profile.bookkeeping
        );
        assert_eq!(
            profile.wall_clock,
            profile.stage_total() + profile.unattributed
        );

        let mut hostile = encoded;
        hostile.push(0);
        let regular_error =
            decode_gaussian_codebook_q16_page_rans_v1(&hostile, COUNT, DEGREE, 65_536).unwrap_err();
        let profiled_error =
            decode_gaussian_codebook_q16_page_rans_profiled_v1(&hostile, COUNT, DEGREE, 65_536)
                .unwrap_err();
        assert_eq!(profiled_error, regular_error);
    }

    #[test]
    fn move_to_front_decoder_matches_encoder_across_hierarchy_boundaries() {
        const LENGTH: usize = 65_536;
        let mut encoder = MoveToFrontEncoderState::new(LENGTH, SH_LABEL_ALPHABET_SIZE).unwrap();
        let mut decoder = MoveToFrontDecoderState::new(LENGTH, SH_LABEL_ALPHABET_SIZE).unwrap();
        for index in 0..LENGTH {
            let symbol = (index as u16)
                .wrapping_mul(25_173)
                .wrapping_add((index / 17) as u16);
            let rank = encoder.encode(symbol).unwrap();
            assert_eq!(decoder.decode(rank).unwrap(), symbol, "index {index}");
        }
    }

    #[test]
    fn bound_move_to_front_matches_full_alphabet_ranks() {
        const LENGTH: usize = 4_096;
        for alphabet_size in [1, 2, 255, 256, 257, 4_096, 65_536] {
            let mut bounded = MoveToFrontEncoderState::new(LENGTH, alphabet_size).unwrap();
            let mut full = MoveToFrontEncoderState::new(LENGTH, SH_LABEL_ALPHABET_SIZE).unwrap();
            let mut decoder = MoveToFrontDecoderState::new(LENGTH, alphabet_size).unwrap();
            for index in 0..LENGTH {
                let symbol = ((index * 25_173 + index / 17) % alphabet_size) as u16;
                let bounded_rank = bounded.encode(symbol).unwrap();
                assert_eq!(
                    bounded_rank,
                    full.encode(symbol).unwrap(),
                    "alphabet {alphabet_size}, index {index}"
                );
                assert_eq!(decoder.decode(bounded_rank).unwrap(), symbol);
            }
        }
    }

    #[test]
    fn bound_move_to_front_rejects_symbols_and_ranks_outside_entry_count() {
        for alphabet_size in [1, 2, 255, 256, 257, 4_096] {
            let mut encoder = MoveToFrontEncoderState::new(8, alphabet_size).unwrap();
            assert!(encoder.encode(alphabet_size as u16).is_err());
            let mut decoder = MoveToFrontDecoderState::new(8, alphabet_size).unwrap();
            assert!(decoder.decode(alphabet_size as u16).is_err());
        }
        assert!(MoveToFrontEncoderState::new(8, 0).is_err());
        assert!(MoveToFrontDecoderState::new(8, 65_537).is_err());
    }

    #[test]
    fn bound_move_to_front_storage_scales_with_entry_count() {
        const LENGTH: usize = 1_024;
        let small_encoder = MoveToFrontEncoderState::new(LENGTH, 257).unwrap();
        let full_encoder = MoveToFrontEncoderState::new(LENGTH, SH_LABEL_ALPHABET_SIZE).unwrap();
        assert_eq!(small_encoder.symbol_positions.len(), 257);
        assert_eq!(full_encoder.symbol_positions.len(), SH_LABEL_ALPHABET_SIZE);
        assert_eq!(small_encoder.tree.values.len(), LENGTH + 257 + 1);
        assert_eq!(
            full_encoder.tree.values.len(),
            LENGTH + SH_LABEL_ALPHABET_SIZE + 1
        );

        let small_decoder = MoveToFrontDecoderState::new(LENGTH, 257).unwrap();
        let full_decoder = MoveToFrontDecoderState::new(LENGTH, SH_LABEL_ALPHABET_SIZE).unwrap();
        assert_eq!(small_decoder.position_symbols.len(), LENGTH + 257 + 1);
        assert_eq!(
            full_decoder.position_symbols.len(),
            LENGTH + SH_LABEL_ALPHABET_SIZE + 1
        );
    }

    #[test]
    fn entry_count_binding_is_strict_for_all_sh_label_transforms() {
        let degree_zero = page(257, 0, 0, 0);
        assert!(encode_gaussian_codebook_q16_page_rans_v1(&degree_zero, 257, 0, 0).is_ok());
        assert!(encode_gaussian_codebook_q16_page_rans_v1(&degree_zero, 257, 0, 1).is_err());

        let canonical = page(257, 3, 0, 0);
        let encoded = encode_gaussian_codebook_q16_page_rans_v1(&canonical, 257, 3, 4_353).unwrap();
        assert!(encode_gaussian_codebook_q16_page_rans_v1(&canonical, 257, 3, 4_352).is_err());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&encoded, 257, 3, 4_352).is_err());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&encoded, 257, 3, 0).is_err());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&encoded, 257, 3, 65_537).is_err());

        let mut streams = vec![Vec::new(); 19];
        streams[17] = vec![1];
        streams[18] = vec![0];
        assert!(
            inverse_sh_label_streams(&mut streams, [17, 18], ShLabelTransform::None, 1).is_err()
        );
    }

    #[test]
    fn move_to_front_hierarchy_matches_a_reference_ordered_set() {
        const RESERVED_POSITIONS: usize =
            MTF_WORD_BITS * MTF_WORDS_PER_BLOCK * MTF_BLOCKS_PER_SUPERBLOCK + 256;
        const STEPS: usize = 512;
        let position_count = RESERVED_POSITIONS + SH_LABEL_ALPHABET_SIZE;
        let first_active = RESERVED_POSITIONS + 1;
        let mut hierarchy = MoveToFrontActivePositions::new(position_count, first_active).unwrap();
        let mut reference = (first_active..=position_count).collect::<Vec<_>>();
        let mut front = RESERVED_POSITIONS;
        let mut random = 0x9e37_79b9_7f4a_7c15_u64;

        for step in 0..STEPS {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let order = (random as usize % reference.len()) + 1;
            let expected = reference[order - 1];
            assert_eq!(hierarchy.select(order as u32).unwrap(), expected);
            assert_eq!(
                hierarchy
                    .select_from(front.checked_add(1).unwrap(), order as u32)
                    .unwrap(),
                expected,
                "start-aware step {step}, order {order}"
            );

            hierarchy.move_position(expected, front).unwrap();
            reference.remove(order - 1);
            reference.insert(0, front);
            front -= 1;
            assert!((1..=front).all(|position| {
                hierarchy.words[position / MTF_WORD_BITS] & (1_u64 << (position % MTF_WORD_BITS))
                    == 0
            }));

            for probe in [1, reference.len() / 2, reference.len()] {
                assert_eq!(
                    hierarchy.select(probe as u32).unwrap(),
                    reference[probe - 1],
                    "step {step}, order {probe}"
                );
                assert_eq!(
                    hierarchy
                        .select_from(front.checked_add(1).unwrap(), probe as u32)
                        .unwrap(),
                    reference[probe - 1],
                    "start-aware step {step}, order {probe}"
                );
            }
            assert_eq!(hierarchy.total as usize, SH_LABEL_ALPHABET_SIZE);
            assert_move_to_front_hierarchy_consistent(&hierarchy);
        }
        assert!(hierarchy.select_from(0, 1).is_err());
        assert!(
            hierarchy
                .select_from(hierarchy.position_count + 1, 1)
                .is_err()
        );
    }

    fn assert_move_to_front_hierarchy_consistent(hierarchy: &MoveToFrontActivePositions) {
        let expected_blocks = hierarchy
            .words
            .chunks(MTF_WORDS_PER_BLOCK)
            .map(|words| {
                u16::try_from(words.iter().map(|word| word.count_ones()).sum::<u32>()).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(hierarchy.block_counts, expected_blocks);

        let expected_superblocks = expected_blocks
            .chunks(MTF_BLOCKS_PER_SUPERBLOCK)
            .map(|blocks| {
                u16::try_from(blocks.iter().map(|&count| u32::from(count)).sum::<u32>()).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(hierarchy.superblock_counts, expected_superblocks);

        let active_total = hierarchy
            .words
            .iter()
            .map(|word| word.count_ones())
            .sum::<u32>();
        assert_eq!(hierarchy.total, active_total);
        assert_eq!(
            hierarchy
                .superblock_counts
                .iter()
                .map(|&count| u32::from(count))
                .sum::<u32>(),
            active_total
        );
    }

    #[test]
    fn move_to_front_tiered_update_preserves_hierarchy_at_every_boundary() {
        for (name, old_position, new_position, same_word, same_block, same_superblock) in [
            ("same word", 100, 99, true, true, true),
            ("cross word", 128, 127, false, true, true),
            ("cross block", 1_024, 1_023, false, false, true),
            ("cross superblock", 16_384, 16_383, false, false, false),
        ] {
            let mut hierarchy =
                MoveToFrontActivePositions::new(old_position + 127, old_position).unwrap();
            let old_word = old_position / MTF_WORD_BITS;
            let new_word = new_position / MTF_WORD_BITS;
            let old_block = old_word / MTF_WORDS_PER_BLOCK;
            let new_block = new_word / MTF_WORDS_PER_BLOCK;
            let old_superblock = old_block / MTF_BLOCKS_PER_SUPERBLOCK;
            let new_superblock = new_block / MTF_BLOCKS_PER_SUPERBLOCK;
            assert_eq!(old_word == new_word, same_word, "{name}");
            assert_eq!(old_block == new_block, same_block, "{name}");
            assert_eq!(old_superblock == new_superblock, same_superblock, "{name}");

            let total = hierarchy.total;
            let mut expected_blocks = hierarchy.block_counts.clone();
            let mut expected_superblocks = hierarchy.superblock_counts.clone();
            if old_block != new_block {
                expected_blocks[old_block] -= 1;
                expected_blocks[new_block] += 1;
            }
            if old_superblock != new_superblock {
                expected_superblocks[old_superblock] -= 1;
                expected_superblocks[new_superblock] += 1;
            }

            hierarchy.move_position(old_position, new_position).unwrap();

            assert_eq!(
                hierarchy.words[old_word] & (1_u64 << (old_position % MTF_WORD_BITS)),
                0
            );
            assert_ne!(
                hierarchy.words[new_word] & (1_u64 << (new_position % MTF_WORD_BITS)),
                0
            );
            assert_eq!(hierarchy.block_counts, expected_blocks, "{name}");
            assert_eq!(hierarchy.superblock_counts, expected_superblocks, "{name}");
            assert_eq!(hierarchy.total, total, "{name}");
            assert_eq!(hierarchy.select(1).unwrap(), new_position, "{name}");
            assert_eq!(hierarchy.select(2).unwrap(), old_position + 1, "{name}");
            assert_move_to_front_hierarchy_consistent(&hierarchy);
        }
    }

    #[test]
    fn move_to_front_tiered_update_fails_without_partial_mutation() {
        fn snapshot(hierarchy: &MoveToFrontActivePositions) -> (Vec<u64>, Vec<u16>, Vec<u16>, u32) {
            (
                hierarchy.words.clone(),
                hierarchy.block_counts.clone(),
                hierarchy.superblock_counts.clone(),
                hierarchy.total,
            )
        }

        fn assert_rejected(
            hierarchy: &mut MoveToFrontActivePositions,
            old_position: usize,
            new_position: usize,
        ) {
            let before = snapshot(hierarchy);
            assert!(hierarchy.move_position(old_position, new_position).is_err());
            assert_eq!(snapshot(hierarchy), before);
        }

        let mut invalid_positions = MoveToFrontActivePositions::new(1_100, 1_024).unwrap();
        assert_rejected(&mut invalid_positions, 0, 1_023);
        assert_rejected(&mut invalid_positions, 1_024, 0);
        assert_rejected(&mut invalid_positions, 1_101, 1_023);
        assert_rejected(&mut invalid_positions, 1_024, 1_101);
        assert_rejected(&mut invalid_positions, 1_024, 1_024);
        assert_rejected(&mut invalid_positions, 1_023, 1_022);
        assert_rejected(&mut invalid_positions, 1_024, 1_025);

        let mut missing_word = MoveToFrontActivePositions::new(1_100, 1_024).unwrap();
        missing_word.words.pop();
        assert_rejected(&mut missing_word, 1_100, 1_023);

        let mut missing_block = MoveToFrontActivePositions::new(1_100, 1_024).unwrap();
        missing_block.block_counts.pop();
        assert_rejected(&mut missing_block, 1_100, 1_023);

        let mut missing_superblock = MoveToFrontActivePositions::new(16_500, 16_384).unwrap();
        missing_superblock.superblock_counts.clear();
        assert_rejected(&mut missing_superblock, 16_384, 16_383);

        let mut overflowing_block = MoveToFrontActivePositions::new(1_100, 1_024).unwrap();
        overflowing_block.block_counts[0] = u16::MAX;
        assert_rejected(&mut overflowing_block, 1_024, 1_023);

        let mut overflowing_superblock = MoveToFrontActivePositions::new(16_500, 16_384).unwrap();
        overflowing_superblock.superblock_counts[0] = u16::MAX;
        assert_rejected(&mut overflowing_superblock, 16_384, 16_383);
    }

    #[test]
    fn move_to_front_word_select_covers_bits_and_rejects_bad_orders() {
        for word in [
            u64::MAX,
            0xaaaa_aaaa_aaaa_aaaa,
            0x8000_0000_0000_0001,
            0x0102_0408_1020_4080,
        ] {
            let expected = (0..u64::BITS)
                .filter(|bit| word & (1_u64 << bit) != 0)
                .map(|bit| bit as usize)
                .collect::<Vec<_>>();
            for (index, &bit) in expected.iter().enumerate() {
                assert_eq!(select_set_bit(word, index as u32 + 1).unwrap(), bit);
            }
            assert!(select_set_bit(word, expected.len() as u32 + 1).is_err());
        }
        assert!(select_set_bit(0, 0).is_err());
        assert!(select_set_bit(0, 1).is_err());
    }

    #[test]
    fn rans_fixed_outputs_cover_all_lane_tails_and_fail_closed() {
        let mut scratch = RansDecodeScratch::default();
        let mut profiler = NoDecodeProfile;
        for decoded_length in 1..=35 {
            let bytes = (0..decoded_length)
                .map(|index| {
                    (index as u8)
                        .wrapping_mul(73)
                        .wrapping_add(decoded_length as u8)
                })
                .collect::<Vec<_>>();
            let (frequencies, payload) = rans_encode(&bytes).unwrap();
            assert_eq!(
                scratch
                    .decode(
                        &payload,
                        &frequencies,
                        decoded_length,
                        "test/rans",
                        &mut profiler,
                    )
                    .unwrap(),
                bytes
            );
            assert!(
                scratch
                    .decode(
                        &payload[..payload.len() - 1],
                        &frequencies,
                        decoded_length,
                        "test/rans",
                        &mut profiler,
                    )
                    .is_err()
            );
            let mut trailing = payload.clone();
            trailing.push(0);
            assert!(
                scratch
                    .decode(
                        &trailing,
                        &frequencies,
                        decoded_length,
                        "test/rans",
                        &mut profiler,
                    )
                    .is_err()
            );

            let contexts = (0..decoded_length)
                .map(|index| ((index * 3 + decoded_length) & 3) as u8)
                .collect::<Vec<_>>();
            let context_bytes = bytes
                .iter()
                .zip(&contexts)
                .map(|(&byte, &context)| byte.rotate_left(u32::from(context)))
                .collect::<Vec<_>>();
            let (context_frequencies, context_payload) =
                rans_encode_context4(&context_bytes, &contexts).unwrap();
            let context_source = contexts
                .iter()
                .map(|context| context << 6)
                .collect::<Vec<_>>();
            let context_source = SemanticContexts::HighBits(&context_source);
            assert_eq!(
                scratch
                    .decode_context4(
                        &context_payload,
                        &context_frequencies,
                        &context_source,
                        "test/contextRans",
                        &mut profiler,
                    )
                    .unwrap(),
                context_bytes
            );
            assert!(
                scratch
                    .decode_context4(
                        &context_payload[..context_payload.len() - 1],
                        &context_frequencies,
                        &context_source,
                        "test/contextRans",
                        &mut profiler,
                    )
                    .is_err()
            );
            let mut context_trailing = context_payload;
            context_trailing.push(0);
            assert!(
                scratch
                    .decode_context4(
                        &context_trailing,
                        &context_frequencies,
                        &context_source,
                        "test/contextRans",
                        &mut profiler,
                    )
                    .is_err()
            );
        }
    }

    /// A stable decode-only probe for comparing release builds without timing
    /// Page authoring, package I/O, or the VP8L control candidate.
    #[test]
    #[ignore = "release-only performance probe"]
    fn benchmark_native_page_decode_release() {
        const COUNT: u32 = 65_536;
        const ITERATIONS: usize = 32;
        let canonical = page(COUNT as usize, 3, 0, 0);
        let encoded =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, COUNT, 3, 65_536).unwrap();
        assert_eq!(
            decode_gaussian_codebook_q16_page_rans_v1(&encoded, COUNT, 3, 65_536).unwrap(),
            canonical
        );
        let started = std::time::Instant::now();
        for _ in 0..ITERATIONS {
            let decoded =
                decode_gaussian_codebook_q16_page_rans_v1(&encoded, COUNT, 3, 65_536).unwrap();
            std::hint::black_box(decoded);
        }
        let elapsed = started.elapsed();
        let canonical_mib = (canonical.len() * ITERATIONS) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "native Page decode: {canonical_mib:.3} MiB in {elapsed:?} ({:.3} MiB/s)",
            canonical_mib / elapsed.as_secs_f64()
        );
    }

    #[test]
    fn prepared_page_reuses_only_identical_non_position_planes() {
        let reference = page(2_049, 3, 0, 0);
        let position_candidate = page(2_049, 3, 19, 0);
        let changed_appearance = page(2_049, 3, 19, 1);
        let prepared =
            prepare_gaussian_codebook_q16_page_rans_v1(&reference, 2_049, 3, 65_536).unwrap();
        assert_eq!(prepared.splat_count(), 2_049);
        assert_eq!(prepared.sh_degree(), 3);
        assert_eq!(prepared.entry_count(), 65_536);
        let candidate = prepared.encode_candidate(&position_candidate).unwrap();
        assert_eq!(
            candidate,
            encode_gaussian_codebook_q16_page_rans_v1(&position_candidate, 2_049, 3, 65_536,)
                .unwrap()
        );
        assert_eq!(
            decode_gaussian_codebook_q16_page_rans_v1(&candidate, 2_049, 3, 65_536).unwrap(),
            position_candidate
        );
        assert!(prepared.encode_candidate(&changed_appearance).is_err());
    }

    #[test]
    fn native_page_rejects_hostile_headers_streams_and_framing() {
        let canonical = page(1_025, 3, 0, 0);
        let encoded =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, 3, 65_536).unwrap();
        for length in [
            0,
            7,
            GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1 - 1,
            encoded.len() - 1,
        ] {
            assert!(
                decode_gaussian_codebook_q16_page_rans_v1(&encoded[..length], 1_025, 3, 65_536,)
                    .is_err(),
                "truncation at {length}"
            );
        }
        let mut hostile = encoded.clone();
        hostile.push(0);
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());

        for (offset, value) in [(8, 12), (10, 0), (11, u8::MAX), (15, u8::MAX)] {
            let mut hostile = encoded.clone();
            hostile[offset] = value;
            assert!(
                decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err(),
                "hostile header byte {offset}"
            );
        }
        let mut hostile = encoded.clone();
        hostile[18..22].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());
        let mut hostile = encoded.clone();
        hostile[22..26].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());
        let mut hostile = encoded.clone();
        hostile[GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1] = u8::MAX;
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());
        let mut hostile = encoded.clone();
        hostile[GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1 + 1] = u8::MAX;
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());
        let mut hostile = encoded;
        let payload_length = GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1 + 6;
        hostile[payload_length..payload_length + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&hostile, 1_025, 3, 65_536).is_err());

        assert!(decode_gaussian_codebook_q16_page_rans_v1(&[], 0, 3, 65_536).is_err());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&[], 65_537, 3, 65_536).is_err());
        assert!(decode_gaussian_codebook_q16_page_rans_v1(&[], 1, 4, 65_536).is_err());
    }

    #[test]
    fn promoted_lab_v13_envelope_has_a_fixed_golden_digest() {
        let canonical = page(257, 3, 0, 0);
        let encoded =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, 257, 3, 65_536).unwrap();
        let bound = encode_gaussian_codebook_q16_page_rans_v1(&canonical, 257, 3, 4_353).unwrap();
        assert_eq!(
            bound, encoded,
            "entryCount binding must not change wire bytes"
        );
        assert_eq!(&encoded[..8], b"MGSNPA13");
        assert_eq!(encoded[8], 13);
        assert_eq!(encoded[9], 3);
        assert_eq!(encoded[10], 19);
        assert_eq!(
            format!("{:x}", Sha256::digest(&encoded)),
            "30730e3afdd6ef1090c0c0e3600a6812879e1ddce72e073d5a014c970c203a75"
        );
    }
}
