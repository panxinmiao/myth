//! Experimental logical schema for pageable Gaussian streams.
//!
//! The schema deliberately separates logical stream structure from transport:
//! resource URIs identify loose objects, while [`packed`] can bind the same
//! dense resource IDs to aligned byte ranges. Neither representation depends
//! on a filesystem, networking API, renderer, or GPU type.

pub mod block_q16;
pub mod codebook_q16;
pub mod codebook_q16_page_rans;
pub mod codebook_q16_table_rans;
pub mod packed;
pub mod quaternion;
pub mod selection;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::io;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};

/// Identifies a Myth Gaussian stream manifest.
pub const GAUSSIAN_STREAM_KIND: &str = "myth.gaussian-stream";
/// Current experimental MGS schema generation emitted by writers.
///
/// Schema 0.13 adds the deterministic MGS Extension framework while retaining
/// the core `KHR_gaussian_splatting` appearance contract.
pub const GAUSSIAN_STREAM_SCHEMA_VERSION: &str = "0.13";
/// Recommended suffix while the stream schema remains experimental.
pub const GAUSSIAN_STREAM_FILE_SUFFIX: &str = ".myth-gaussian-stream.json";
/// Stable spelling profile for canonical Manifest binary32 values.
pub const GAUSSIAN_STREAM_CANONICAL_JSON_F32_PROFILE_V1: &str = "myth-mgs-canonical-json-f32-v1";
/// Audited formatter implementation frozen by the canonical binary32 profile.
///
/// Keeping this as an exact direct dependency prevents a downstream
/// `serde_json` update from silently changing MGS wire bytes.
pub const GAUSSIAN_STREAM_CANONICAL_JSON_F32_FORMATTER_V1: &str = "zmij-1.0.21";
/// Maximum accepted manifest size on every target.
pub const GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum resource catalog size on every target.
pub const GAUSSIAN_STREAM_MAX_RESOURCES: usize = 262_144;
/// Maximum shared-table count on every target.
pub const GAUSSIAN_STREAM_MAX_SHARED_TABLES: usize = 65_536;
/// Maximum entries in one shared table on every target.
///
/// Independently decoded pages contain at most 65,536 splats, so a larger
/// table cannot be required by one page. This also prevents a schema-valid
/// table from demanding a multi-gigabyte WASM allocation.
pub const GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES: u32 = 65_536;
/// Maximum decoded payload bytes retained by one shared table.
pub const GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum encoded-page count on every target.
pub const GAUSSIAN_STREAM_MAX_PAGES: usize = 262_144;
/// Maximum span count on every target.
pub const GAUSSIAN_STREAM_MAX_SPANS: usize = 1_048_576;
/// Maximum representation count on every target.
pub const GAUSSIAN_STREAM_MAX_REPRESENTATIONS: usize = 262_144;
/// Maximum spatial region count on every target.
pub const GAUSSIAN_STREAM_MAX_REGIONS: usize = 262_144;
/// Maximum node count in the spatial index on every target.
pub const GAUSSIAN_STREAM_MAX_SPATIAL_NODES: usize = 524_287;
/// Maximum references accumulated across all variable-length ID lists.
pub const GAUSSIAN_STREAM_MAX_REFERENCES: usize = 4 * 1024 * 1024;
/// Maximum declared length of one physical resource.
pub const GAUSSIAN_STREAM_MAX_RESOURCE_BYTES: u64 = 1 << 40;
/// Maximum total declared length of all physical resources.
pub const GAUSSIAN_STREAM_MAX_TOTAL_RESOURCE_BYTES: u64 = 8 << 40;
/// Maximum number of splats stored by one independently decoded page.
///
/// This is the cross-target runtime ABI limit, not merely a parser allocation
/// guard. Keeping it equal to Myth's 65,536-splat upload page prevents a
/// schema-valid stream from failing only when it reaches the decoder.
pub const GAUSSIAN_STREAM_MAX_PAGE_SPLATS: u32 = 65_536;
/// Maximum logical splat count accumulated by one manifest.
///
/// This is a cross-target wire limit: a validated full-detail count must fit
/// the runtime `usize` ABI on both wasm32 and native targets.
pub const GAUSSIAN_STREAM_MAX_LOGICAL_SPLATS: u64 = u32::MAX as u64;
/// Maximum number of root Extension declarations.
pub const GAUSSIAN_STREAM_MAX_EXTENSIONS: usize = 256;
/// Maximum UTF-8 byte length of one portable Extension name.
pub const GAUSSIAN_STREAM_MAX_EXTENSION_NAME_BYTES: usize = 128;
/// Maximum JSON nesting depth of one unknown Extension payload; the root
/// payload object has depth one.
pub const GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH: usize = 32;

/// Registered screen-space filtering Extension.
pub const GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING: &str = "MYTH_gaussian_filtering";

const MAX_URI_BYTES: usize = 4_096;
const SHA256_HEX_BYTES: usize = 64;

const fn canonical_f32_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

const fn is_negative_f32_zero(value: f32) -> bool {
    value.to_bits() == (-0.0_f32).to_bits()
}

/// Formats one finite, non-negative-zero binary32 value under the canonical
/// MGS v1 JSON spelling profile.
#[must_use]
pub fn format_gaussian_stream_canonical_f32_v1(value: f32) -> Option<String> {
    if !value.is_finite() || is_negative_f32_zero(value) {
        return None;
    }
    Some(zmij::Buffer::new().format_finite(value).to_owned())
}

struct GaussianStreamCanonicalJsonFormatter;

impl serde_json::ser::Formatter for GaussianStreamCanonicalJsonFormatter {
    fn write_f32<W>(&mut self, writer: &mut W, value: f32) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(zmij::Buffer::new().format_finite(value).as_bytes())
    }

    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(zmij::Buffer::new().format_finite(value).as_bytes())
    }
}

/// Stable category for parse or structural validation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianStreamErrorCode {
    InvalidJson,
    LimitExceeded,
    UnsupportedKind,
    UnsupportedVersion,
    UnsupportedExtension,
    InvalidValue,
    UnsafeUri,
    DuplicateId,
    MissingReference,
    FormatMismatch,
}

impl GaussianStreamErrorCode {
    /// Stable machine-readable spelling for tools.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidJson => "invalid-json",
            Self::LimitExceeded => "limit-exceeded",
            Self::UnsupportedKind => "unsupported-kind",
            Self::UnsupportedVersion => "unsupported-version",
            Self::UnsupportedExtension => "unsupported-extension",
            Self::InvalidValue => "invalid-value",
            Self::UnsafeUri => "unsafe-uri",
            Self::DuplicateId => "duplicate-id",
            Self::MissingReference => "missing-reference",
            Self::FormatMismatch => "format-mismatch",
        }
    }
}

/// One structured, fail-closed stream diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamError {
    code: GaussianStreamErrorCode,
    pointer: String,
    message: String,
}

impl GaussianStreamError {
    pub(crate) fn new(
        code: GaussianStreamErrorCode,
        pointer: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            pointer: pointer.into(),
            message: message.into(),
        }
    }

    /// Stable diagnostic category.
    #[must_use]
    pub const fn code(&self) -> GaussianStreamErrorCode {
        self.code
    }

    /// JSON Pointer-like location of the rejected value.
    #[must_use]
    pub fn pointer(&self) -> &str {
        &self.pointer
    }

    /// Human-readable reason without the pointer prefix.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for GaussianStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} at {}: {}",
            self.code.as_str(),
            self.pointer,
            self.message
        )
    }
}

impl Error for GaussianStreamError {}

macro_rules! dense_id {
    ($name:ident, $description:literal) => {
        #[doc = $description]
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(u32);

        impl $name {
            /// Creates an ID from its dense array index.
            #[must_use]
            pub const fn new(index: u32) -> Self {
                Self(index)
            }

            /// Returns the dense array index.
            #[must_use]
            pub const fn index(self) -> u32 {
                self.0
            }
        }
    };
}

dense_id!(
    GaussianStreamResourceId,
    "Dense index into `GaussianStream::resources`."
);
dense_id!(
    GaussianSharedTableId,
    "Dense index into `GaussianStream::shared_tables`."
);
dense_id!(
    GaussianStreamPageId,
    "Dense index into `GaussianStream::pages`."
);
dense_id!(
    GaussianStreamSpanId,
    "Dense index into `GaussianStream::spans`."
);
dense_id!(
    GaussianRepresentationId,
    "Dense index into `GaussianStream::representations`."
);
dense_id!(
    GaussianRegionId,
    "Dense index into `GaussianStream::regions`."
);
dense_id!(
    GaussianSpatialNodeId,
    "Dense index into `GaussianSpatialIndex::nodes`."
);

/// Finite, ordered axis-aligned bounds in stream source space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStreamBounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl GaussianStreamBounds {
    /// Creates finite bounds whose minimum does not exceed the maximum.
    pub fn new(mut min: [f32; 3], mut max: [f32; 3]) -> Result<Self, GaussianStreamError> {
        min = min.map(canonical_f32_zero);
        max = max.map(canonical_f32_zero);
        let value = Self { min, max };
        value.validate("/")?;
        Ok(value)
    }

    /// Minimum corner.
    #[must_use]
    pub const fn min(self) -> [f32; 3] {
        self.min
    }

    /// Maximum corner.
    #[must_use]
    pub const fn max(self) -> [f32; 3] {
        self.max
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianStreamError> {
        if !self
            .min
            .iter()
            .chain(self.max.iter())
            .all(|component| component.is_finite())
        {
            return invalid(pointer, "bounds must contain only finite values");
        }
        if self
            .min
            .iter()
            .chain(self.max.iter())
            .any(|component| is_negative_f32_zero(*component))
        {
            return invalid(pointer, "bounds must encode zero as positive zero");
        }
        if self
            .min
            .iter()
            .zip(self.max)
            .any(|(minimum, maximum)| *minimum > maximum)
        {
            return invalid(pointer, "bounds minimum must not exceed maximum");
        }
        Ok(())
    }

    fn contains(self, other: Self) -> bool {
        self.min
            .iter()
            .zip(self.max)
            .zip(other.min.into_iter().zip(other.max))
            .all(|((minimum, maximum), (other_minimum, other_maximum))| {
                *minimum <= other_minimum && other_maximum <= maximum
            })
    }
}

/// Color space of reconstructed Gaussian appearance values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianStreamColorSpace {
    /// BT.709 sRGB display-referred color space.
    #[serde(rename = "srgb_rec709_display")]
    SrgbRec709Display,
    /// BT.709 linear display-referred color space.
    #[serde(rename = "lin_rec709_display")]
    LinRec709Display,
}

/// Stream-wide Gaussian interpretation contract.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStreamProfile {
    sh_degree: u8,
    color_space: GaussianStreamColorSpace,
}

impl GaussianStreamProfile {
    /// Creates a core KHR-aligned stream profile.
    pub fn new(
        sh_degree: u8,
        color_space: GaussianStreamColorSpace,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            sh_degree,
            color_space,
        };
        value.validate("/profile")?;
        Ok(value)
    }

    #[must_use]
    pub const fn sh_degree(self) -> u8 {
        self.sh_degree
    }

    #[must_use]
    pub const fn color_space(self) -> GaussianStreamColorSpace {
        self.color_space
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianStreamError> {
        if self.sh_degree > 3 {
            return invalid(
                format!("{pointer}/shDegree"),
                "spherical-harmonic degree must be in 0..=3",
            );
        }
        Ok(())
    }
}

/// Screen-space filtering operation applied after KHR ellipse projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianFilteringMode {
    /// Add `v I` to the projected covariance without changing opacity.
    #[serde(rename = "dilation")]
    Dilation,
    /// Add `v I` and multiply opacity by
    /// `sqrt(det(Sigma) / det(Sigma + v I))`.
    #[serde(rename = "mip")]
    Mip,
}

/// Payload of the registered `MYTH_gaussian_filtering` Extension.
///
/// Absence of the Extension is the one canonical encoding of KHR core
/// filtering (`variance = 0`, no opacity compensation), so a present payload
/// must declare a strictly positive variance. `low_pass_variance` is `v` in
/// square screen pixels (px²) and is added directly to both diagonal terms of
/// the projected 2D covariance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianFilteringExtension {
    low_pass_variance: f32,
    mode: GaussianFilteringMode,
}

impl GaussianFilteringExtension {
    /// Creates one finite, strictly-positive filtering declaration.
    pub fn new(
        mode: GaussianFilteringMode,
        low_pass_variance: f32,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            low_pass_variance,
            mode,
        };
        value.validate(&format!(
            "/extensions/{GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING}"
        ))?;
        Ok(value)
    }

    #[must_use]
    pub const fn mode(self) -> GaussianFilteringMode {
        self.mode
    }

    #[must_use]
    pub const fn low_pass_variance(self) -> f32 {
        self.low_pass_variance
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianStreamError> {
        if !self.low_pass_variance.is_finite() || self.low_pass_variance <= 0.0 {
            return invalid(
                format!("{pointer}/lowPassVariance"),
                "low-pass variance must be finite and strictly positive; omit the Extension for zero",
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum GaussianStreamExtensionPayload {
    GaussianFiltering(GaussianFilteringExtension),
    Unknown(serde_json::Value),
}

/// Deterministically ordered root Extension payload map.
///
/// Unknown optional payloads are retained so a parse/serialize tool does not
/// silently destroy them. Runtime consumers may ignore those payloads. The
/// registered filtering payload remains typed so binary32 serialization uses
/// the MGS canonical float profile.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GaussianStreamExtensions(BTreeMap<String, GaussianStreamExtensionPayload>);

impl GaussianStreamExtensions {
    #[must_use]
    pub const fn new() -> Self {
        Self(BTreeMap::new())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Returns an unknown Extension payload exactly as retained semantically.
    /// Registered payloads have typed accessors instead.
    #[must_use]
    pub fn unknown(&self, name: &str) -> Option<&serde_json::Value> {
        match self.0.get(name) {
            Some(GaussianStreamExtensionPayload::Unknown(value)) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn gaussian_filtering(&self) -> Option<GaussianFilteringExtension> {
        match self
            .0
            .get(GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING)
        {
            Some(GaussianStreamExtensionPayload::GaussianFiltering(value)) => Some(*value),
            _ => None,
        }
    }

    /// Inserts or replaces the registered filtering payload.
    pub fn insert_gaussian_filtering(&mut self, value: GaussianFilteringExtension) {
        self.0.insert(
            GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING.to_string(),
            GaussianStreamExtensionPayload::GaussianFiltering(value),
        );
    }

    /// Inserts or replaces an unregistered payload. The enclosing stream
    /// validates its name, object shape, declarations, and Resource ownership.
    pub fn insert_unknown(
        &mut self,
        name: String,
        value: serde_json::Value,
    ) -> Result<(), GaussianStreamError> {
        if name == GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING {
            return invalid(
                format!("/extensions/{name}"),
                "registered Extensions must use their typed authoring API",
            );
        }
        validate_extension_name(&name, &format!("/extensions/{name}"))?;
        if !value.is_object() {
            return invalid(
                format!("/extensions/{name}"),
                "Extension payload must be a JSON object",
            );
        }
        self.0
            .insert(name, GaussianStreamExtensionPayload::Unknown(value));
        Ok(())
    }

    fn insert_unknown_unchecked(&mut self, name: String, value: serde_json::Value) {
        self.0
            .insert(name, GaussianStreamExtensionPayload::Unknown(value));
    }

    fn iter(&self) -> impl Iterator<Item = (&String, &GaussianStreamExtensionPayload)> {
        self.0.iter()
    }
}

struct CanonicalJsonValue<'a>(&'a serde_json::Value);

impl Serialize for CanonicalJsonValue<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self.0 {
            serde_json::Value::Null => serializer.serialize_unit(),
            serde_json::Value::Bool(value) => serializer.serialize_bool(*value),
            serde_json::Value::Number(value) => value.serialize(serializer),
            serde_json::Value::String(value) => serializer.serialize_str(value),
            serde_json::Value::Array(values) => {
                use serde::ser::SerializeSeq;
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    sequence.serialize_element(&CanonicalJsonValue(value))?;
                }
                sequence.end()
            }
            serde_json::Value::Object(values) => {
                let mut keys = values.keys().collect::<Vec<_>>();
                keys.sort_unstable();
                let mut map = serializer.serialize_map(Some(keys.len()))?;
                for key in keys {
                    map.serialize_entry(key, &CanonicalJsonValue(&values[key]))?;
                }
                map.end()
            }
        }
    }
}

impl Serialize for GaussianStreamExtensions {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, payload) in &self.0 {
            match payload {
                GaussianStreamExtensionPayload::GaussianFiltering(value) => {
                    map.serialize_entry(name, value)?;
                }
                GaussianStreamExtensionPayload::Unknown(value) => {
                    map.serialize_entry(name, &CanonicalJsonValue(value))?;
                }
            }
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for GaussianStreamExtensions {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let values = BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?;
        let mut extensions = Self::new();
        for (name, payload) in values {
            if name == GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING {
                let filtering = serde_json::from_value(payload).map_err(de::Error::custom)?;
                extensions.insert_gaussian_filtering(filtering);
            } else {
                extensions.insert_unknown_unchecked(name, payload);
            }
        }
        Ok(extensions)
    }
}

fn extensions_are_empty(extensions: &GaussianStreamExtensions) -> bool {
    extensions.is_empty()
}

/// Transport encoding of one immutable physical resource.
///
/// This is a separate physical layer from page and table codecs. Individual
/// registered encodings may restrict which canonical payload they can wrap.
/// Packed MGS binds the encoded bytes to a byte range; consumers verify those
/// bytes before decoding the resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianStreamResourceEncoding {
    /// Resource bytes are already the bytes consumed by the page/table codec.
    #[default]
    #[serde(rename = "identity")]
    Identity,
    /// One independent, dictionary-free Zstandard frame.
    #[serde(rename = "zstd-frame-v1")]
    ZstdFrameV1,
    /// One exact Codebook-Q16 Page envelope whose semantic planes use the
    /// promoted MGS-native `MGSNPA13` rANS14 byte contract.
    #[serde(rename = "codebook-q16-page-rans-v1")]
    CodebookQ16PageRansV1,
    /// One exact Codebook-Q16 SharedTable envelope that RDO-selects absolute
    /// or RGB-chain coefficient planes by complete native rANS14 stream framing.
    #[serde(rename = "codebook-q16-table-rans-v1")]
    CodebookQ16TableRansV1,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn resource_encoding_is_identity(encoding: &GaussianStreamResourceEncoding) -> bool {
    *encoding == GaussianStreamResourceEncoding::Identity
}

/// One immutable physical object used by pages or shared tables.
///
/// `byte_length` and `sha256` always describe the stored bytes fetched from
/// loose transport or a Packed MGS range. A compressed resource additionally
/// declares the exact decoded length consumed by its logical codec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStreamResource {
    uri: String,
    byte_length: u64,
    sha256: String,
    #[serde(default, skip_serializing_if = "resource_encoding_is_identity")]
    encoding: GaussianStreamResourceEncoding,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoded_byte_length: Option<u64>,
}

impl GaussianStreamResource {
    /// Creates a loose-object binding with an integrity digest.
    pub fn new(
        uri: impl Into<String>,
        byte_length: u64,
        sha256: impl Into<String>,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            uri: uri.into(),
            byte_length,
            sha256: sha256.into(),
            encoding: GaussianStreamResourceEncoding::Identity,
            decoded_byte_length: None,
        };
        value.validate("/")?;
        Ok(value)
    }

    /// Creates one independently compressed Zstandard resource.
    ///
    /// The encoded frame is integrity-bound by `sha256`; `decoded_byte_length`
    /// is an allocation bound and an exact postcondition for decoding.
    pub fn zstd_frame_v1(
        uri: impl Into<String>,
        byte_length: u64,
        sha256: impl Into<String>,
        decoded_byte_length: u64,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            uri: uri.into(),
            byte_length,
            sha256: sha256.into(),
            encoding: GaussianStreamResourceEncoding::ZstdFrameV1,
            decoded_byte_length: Some(decoded_byte_length),
        };
        value.validate("/")?;
        Ok(value)
    }

    /// Creates one independently encoded Codebook-Q16 native rANS Page.
    ///
    /// Manifest validation permits this encoding only on the `geometry`
    /// Resource owned by one `myth-codebook-q16-v1` Page.
    pub fn codebook_q16_page_rans_v1(
        uri: impl Into<String>,
        byte_length: u64,
        sha256: impl Into<String>,
        decoded_byte_length: u64,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            uri: uri.into(),
            byte_length,
            sha256: sha256.into(),
            encoding: GaussianStreamResourceEncoding::CodebookQ16PageRansV1,
            decoded_byte_length: Some(decoded_byte_length),
        };
        value.validate("/")?;
        Ok(value)
    }

    /// Creates one independently encoded Codebook-Q16 native rANS SharedTable.
    ///
    /// Manifest validation permits this encoding only on the `coefficients`
    /// Resource owned by a `myth-codebook-q16-v1` SharedTable.
    pub fn codebook_q16_table_rans_v1(
        uri: impl Into<String>,
        byte_length: u64,
        sha256: impl Into<String>,
        decoded_byte_length: u64,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            uri: uri.into(),
            byte_length,
            sha256: sha256.into(),
            encoding: GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
            decoded_byte_length: Some(decoded_byte_length),
        };
        value.validate("/")?;
        Ok(value)
    }

    #[must_use]
    pub fn uri(&self) -> &str {
        &self.uri
    }

    #[must_use]
    pub const fn byte_length(&self) -> u64 {
        self.byte_length
    }

    /// Physical resource encoding applied outside the page/table codec.
    #[must_use]
    pub const fn encoding(&self) -> GaussianStreamResourceEncoding {
        self.encoding
    }

    /// Exact byte count delivered to the page/table codec after transport
    /// decoding.
    #[must_use]
    pub const fn decoded_byte_length(&self) -> u64 {
        match self.decoded_byte_length {
            Some(length) => length,
            None => self.byte_length,
        }
    }

    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianStreamError> {
        validate_relative_uri(&self.uri, &format!("{pointer}/uri"))?;
        if self.byte_length == 0 || self.byte_length > GAUSSIAN_STREAM_MAX_RESOURCE_BYTES {
            return limit(
                format!("{pointer}/byteLength"),
                format!("resource length must be in 1..={GAUSSIAN_STREAM_MAX_RESOURCE_BYTES}"),
            );
        }
        match (self.encoding, self.decoded_byte_length) {
            (GaussianStreamResourceEncoding::Identity, None) => {}
            (GaussianStreamResourceEncoding::Identity, Some(_)) => {
                return invalid(
                    format!("{pointer}/decodedByteLength"),
                    "identity resources must omit decodedByteLength",
                );
            }
            (
                GaussianStreamResourceEncoding::ZstdFrameV1
                | GaussianStreamResourceEncoding::CodebookQ16PageRansV1
                | GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
                Some(length),
            ) if length != 0
                && length <= GAUSSIAN_STREAM_MAX_RESOURCE_BYTES
                && self.byte_length < length => {}
            (
                GaussianStreamResourceEncoding::ZstdFrameV1
                | GaussianStreamResourceEncoding::CodebookQ16PageRansV1
                | GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
                Some(_),
            ) => {
                return limit(
                    format!("{pointer}/decodedByteLength"),
                    format!(
                        "decoded resource length must be in \
                         1..={GAUSSIAN_STREAM_MAX_RESOURCE_BYTES} and exceed stored byteLength"
                    ),
                );
            }
            (
                GaussianStreamResourceEncoding::ZstdFrameV1
                | GaussianStreamResourceEncoding::CodebookQ16PageRansV1
                | GaussianStreamResourceEncoding::CodebookQ16TableRansV1,
                None,
            ) => {
                return invalid(
                    format!("{pointer}/decodedByteLength"),
                    "compressed resources require decodedByteLength",
                );
            }
        }
        if self.sha256.len() != SHA256_HEX_BYTES
            || !self
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        {
            return invalid(
                format!("{pointer}/sha256"),
                "SHA-256 must be exactly 64 lowercase hexadecimal digits",
            );
        }
        Ok(())
    }
}

/// Stable shared-table codec owned by Myth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianSharedTableCodec {
    /// Degree-aware packed-f16 records matching Myth's runtime SH table.
    ///
    /// The record stride is derived from [`GaussianStreamProfile::sh_degree`]
    /// instead of always reserving degree-3 storage. This keeps degree-0 and
    /// degree-1 streams compact while retaining the same codec and GPU upload
    /// representation.
    #[serde(rename = "myth-sh-f16-v1")]
    MythShF16V1,
    /// Myth-owned symlog-q16 and appearance-codebook table.
    #[serde(rename = "myth-codebook-q16-v1")]
    MythCodebookQ16V1,
}

/// Byte stride of one `myth-sh-f16-v1` record for a supported SH degree.
///
/// Each of the `(degree + 1)^2` RGB coefficients is stored as three `f16`
/// values, tightly paired into little-endian `u32` words.
#[must_use]
pub const fn gaussian_sh_f16_v1_record_bytes(sh_degree: u8) -> Option<u64> {
    if sh_degree > 3 {
        return None;
    }
    let coefficient_count = (sh_degree as u64 + 1) * (sh_degree as u64 + 1);
    let half_count = coefficient_count * 3;
    Some(half_count.div_ceil(2) * 4)
}

/// Maximum exact `myth-sh-f16-v1` entries that fit both the table-entry and
/// decoded-byte limits for one SH degree.
#[must_use]
pub const fn gaussian_sh_f16_v1_max_entries(sh_degree: u8) -> Option<u32> {
    let Some(record_bytes) = gaussian_sh_f16_v1_record_bytes(sh_degree) else {
        return None;
    };
    let decoded_limit = GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES / record_bytes;
    let entry_limit = GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES as u64;
    Some(if decoded_limit < entry_limit {
        decoded_limit as u32
    } else {
        GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES
    })
}

/// One shared appearance table referenced by multiple encoded pages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianSharedTable {
    entry_count: u32,
    payload: GaussianSharedTablePayload,
}

/// Codec-owned physical payload of one shared appearance table.
///
/// Keeping resource bindings inside the tagged payload prevents future table
/// codecs from accumulating unrelated optional fields on
/// [`GaussianSharedTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "codec", deny_unknown_fields)]
pub enum GaussianSharedTablePayload {
    /// Degree-aware packed-f16 records matching Myth's runtime SH table.
    #[serde(rename = "myth-sh-f16-v1")]
    MythShF16V1 {
        coefficients: GaussianStreamResourceId,
    },
    /// Myth-owned symlog-q16 and appearance-codebook table.
    #[serde(rename = "myth-codebook-q16-v1")]
    MythCodebookQ16V1 {
        coefficients: GaussianStreamResourceId,
    },
}

impl GaussianSharedTablePayload {
    #[must_use]
    pub const fn codec(self) -> GaussianSharedTableCodec {
        match self {
            Self::MythShF16V1 { .. } => GaussianSharedTableCodec::MythShF16V1,
            Self::MythCodebookQ16V1 { .. } => GaussianSharedTableCodec::MythCodebookQ16V1,
        }
    }

    #[must_use]
    pub const fn coefficients(self) -> GaussianStreamResourceId {
        match self {
            Self::MythShF16V1 { coefficients } | Self::MythCodebookQ16V1 { coefficients } => {
                coefficients
            }
        }
    }
}

impl GaussianSharedTable {
    /// Creates a Myth fixed-record SH table.
    #[must_use]
    pub const fn myth_sh_f16_v1(entry_count: u32, coefficients: GaussianStreamResourceId) -> Self {
        Self {
            entry_count,
            payload: GaussianSharedTablePayload::MythShF16V1 { coefficients },
        }
    }

    /// Creates one Myth codebook-q16 table.
    ///
    /// `palette_count` is zero for degree-0 streams and otherwise counts
    /// label-addressable AC records.
    #[must_use]
    pub const fn myth_codebook_q16_v1(
        palette_count: u32,
        coefficients: GaussianStreamResourceId,
    ) -> Self {
        Self {
            entry_count: palette_count,
            payload: GaussianSharedTablePayload::MythCodebookQ16V1 { coefficients },
        }
    }

    #[must_use]
    pub const fn codec(&self) -> GaussianSharedTableCodec {
        self.payload.codec()
    }

    #[must_use]
    pub const fn payload(&self) -> GaussianSharedTablePayload {
        self.payload
    }

    #[must_use]
    pub const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    #[must_use]
    pub const fn coefficients(&self) -> GaussianStreamResourceId {
        self.payload.coefficients()
    }
}

/// Stable encoded page codec owned by Myth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianStreamPageCodec {
    /// 24-byte geometry records plus optional dense `u32` SH indices.
    #[serde(rename = "myth-packed-v1")]
    MythPackedV1,
    /// Block-local q16 positions plus the bit-exact packed runtime tail.
    #[serde(rename = "myth-block-position-q16-v1")]
    MythBlockPositionQ16V1,
    /// Myth-owned delta-planar q16/codebook MGS Page.
    #[serde(rename = "myth-codebook-q16-v1")]
    MythCodebookQ16V1,
}

impl GaussianStreamPageCodec {
    /// Whether this transport codec materializes into the runtime-native
    /// `GaussianPageEncoding::MythPackedV1` layout.
    ///
    /// Kept transport-local to avoid coupling this schema crate to the
    /// runtime-resource crate.
    #[must_use]
    pub const fn materializes_myth_packed_v1(self) -> bool {
        matches!(self, Self::MythPackedV1 | Self::MythBlockPositionQ16V1)
    }

    /// Whether the Page carries explicit indexed or direct Myth SH addressing.
    #[must_use]
    pub const fn uses_myth_sh_addressing(self) -> bool {
        self.materializes_myth_packed_v1()
    }
}

/// Strict appearance addressing for a Myth Packed runtime Page.
///
/// The tagged form makes indexed and direct addressing mutually exclusive in
/// the serialized schema rather than rejecting ambiguous combinations after
/// deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", deny_unknown_fields)]
pub enum GaussianMythPackedShAddressing {
    #[serde(rename = "indexed")]
    Indexed { indices: GaussianStreamResourceId },
    #[serde(rename = "direct")]
    Direct {
        #[serde(rename = "firstShEntry")]
        first_sh_entry: u32,
    },
}

impl GaussianMythPackedShAddressing {
    #[must_use]
    pub const fn indices(self) -> Option<GaussianStreamResourceId> {
        match self {
            Self::Indexed { indices } => Some(indices),
            Self::Direct { .. } => None,
        }
    }

    #[must_use]
    pub const fn first_sh_entry(self) -> Option<u32> {
        match self {
            Self::Indexed { .. } => None,
            Self::Direct { first_sh_entry } => Some(first_sh_entry),
        }
    }
}

/// Codec-owned physical payload of one independently decodable Page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "codec", deny_unknown_fields)]
pub enum GaussianStreamPagePayload {
    /// Runtime-native geometry and explicit direct or indexed SH addressing.
    #[serde(rename = "myth-packed-v1")]
    MythPackedV1 {
        geometry: GaussianStreamResourceId,
        #[serde(rename = "sharedTable")]
        shared_table: GaussianSharedTableId,
        #[serde(rename = "shAddressing")]
        sh_addressing: GaussianMythPackedShAddressing,
    },
    /// Block-local q16 positions and a bit-exact runtime-native packed tail.
    #[serde(rename = "myth-block-position-q16-v1")]
    MythBlockPositionQ16V1 {
        geometry: GaussianStreamResourceId,
        #[serde(rename = "sharedTable")]
        shared_table: GaussianSharedTableId,
        #[serde(rename = "shAddressing")]
        sh_addressing: GaussianMythPackedShAddressing,
    },
    /// Delta-planar q16/codebook values in Myth's MGS layout.
    #[serde(rename = "myth-codebook-q16-v1")]
    MythCodebookQ16V1 {
        geometry: GaussianStreamResourceId,
        #[serde(rename = "sharedTable")]
        shared_table: GaussianSharedTableId,
    },
}

impl GaussianStreamPagePayload {
    #[must_use]
    pub const fn codec(self) -> GaussianStreamPageCodec {
        match self {
            Self::MythPackedV1 { .. } => GaussianStreamPageCodec::MythPackedV1,
            Self::MythBlockPositionQ16V1 { .. } => GaussianStreamPageCodec::MythBlockPositionQ16V1,
            Self::MythCodebookQ16V1 { .. } => GaussianStreamPageCodec::MythCodebookQ16V1,
        }
    }

    #[must_use]
    pub const fn geometry(self) -> GaussianStreamResourceId {
        match self {
            Self::MythPackedV1 { geometry, .. }
            | Self::MythBlockPositionQ16V1 { geometry, .. }
            | Self::MythCodebookQ16V1 { geometry, .. } => geometry,
        }
    }

    #[must_use]
    pub const fn shared_table(self) -> GaussianSharedTableId {
        match self {
            Self::MythPackedV1 { shared_table, .. }
            | Self::MythBlockPositionQ16V1 { shared_table, .. }
            | Self::MythCodebookQ16V1 { shared_table, .. } => shared_table,
        }
    }

    #[must_use]
    pub const fn sh_addressing(self) -> Option<GaussianMythPackedShAddressing> {
        match self {
            Self::MythPackedV1 { sh_addressing, .. }
            | Self::MythBlockPositionQ16V1 { sh_addressing, .. } => Some(sh_addressing),
            Self::MythCodebookQ16V1 { .. } => None,
        }
    }
}

/// One independently fetchable and decodable Gaussian page.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStreamPage {
    splat_count: u32,
    payload: GaussianStreamPagePayload,
}

impl GaussianStreamPage {
    /// Creates an explicitly indexed page using Myth's compact runtime-native
    /// geometry codec.
    #[must_use]
    pub const fn myth_packed_v1(
        splat_count: u32,
        geometry: GaussianStreamResourceId,
        sh_indices: GaussianStreamResourceId,
        shared_table: GaussianSharedTableId,
    ) -> Self {
        Self {
            splat_count,
            payload: GaussianStreamPagePayload::MythPackedV1 {
                geometry,
                shared_table,
                sh_addressing: GaussianMythPackedShAddressing::Indexed {
                    indices: sh_indices,
                },
            },
        }
    }

    /// Creates a direct-addressed page whose splat `i` uses shared-table entry
    /// `first_sh_entry + i`.
    #[must_use]
    pub const fn myth_packed_v1_direct(
        splat_count: u32,
        geometry: GaussianStreamResourceId,
        shared_table: GaussianSharedTableId,
        first_sh_entry: u32,
    ) -> Self {
        Self {
            splat_count,
            payload: GaussianStreamPagePayload::MythPackedV1 {
                geometry,
                shared_table,
                sh_addressing: GaussianMythPackedShAddressing::Direct { first_sh_entry },
            },
        }
    }

    /// Creates an explicitly indexed block-q16 Page that materializes into
    /// Myth's runtime-native Packed layout.
    #[must_use]
    pub const fn myth_block_position_q16_v1(
        splat_count: u32,
        geometry: GaussianStreamResourceId,
        sh_indices: GaussianStreamResourceId,
        shared_table: GaussianSharedTableId,
    ) -> Self {
        Self {
            splat_count,
            payload: GaussianStreamPagePayload::MythBlockPositionQ16V1 {
                geometry,
                shared_table,
                sh_addressing: GaussianMythPackedShAddressing::Indexed {
                    indices: sh_indices,
                },
            },
        }
    }

    /// Creates a direct-addressed block-q16 Page whose splat `i` uses
    /// shared-table entry `first_sh_entry + i`.
    #[must_use]
    pub const fn myth_block_position_q16_v1_direct(
        splat_count: u32,
        geometry: GaussianStreamResourceId,
        shared_table: GaussianSharedTableId,
        first_sh_entry: u32,
    ) -> Self {
        Self {
            splat_count,
            payload: GaussianStreamPagePayload::MythBlockPositionQ16V1 {
                geometry,
                shared_table,
                sh_addressing: GaussianMythPackedShAddressing::Direct { first_sh_entry },
            },
        }
    }

    /// Creates one independently decodable Myth codebook-q16 MGS Page.
    ///
    /// Position bounds and SH labels, when present, are carried by the Page.
    /// Only appearance codebooks are supplied by the referenced
    /// [`GaussianSharedTableCodec::MythCodebookQ16V1`] table.
    #[must_use]
    pub const fn myth_codebook_q16_v1(
        splat_count: u32,
        geometry: GaussianStreamResourceId,
        shared_table: GaussianSharedTableId,
    ) -> Self {
        Self {
            splat_count,
            payload: GaussianStreamPagePayload::MythCodebookQ16V1 {
                geometry,
                shared_table,
            },
        }
    }

    #[must_use]
    pub const fn codec(&self) -> GaussianStreamPageCodec {
        self.payload.codec()
    }

    #[must_use]
    pub const fn payload(&self) -> GaussianStreamPagePayload {
        self.payload
    }

    #[must_use]
    pub const fn splat_count(&self) -> u32 {
        self.splat_count
    }

    #[must_use]
    pub const fn geometry(&self) -> GaussianStreamResourceId {
        self.payload.geometry()
    }

    #[must_use]
    pub const fn sh_indices(&self) -> Option<GaussianStreamResourceId> {
        match self.payload.sh_addressing() {
            Some(addressing) => addressing.indices(),
            None => None,
        }
    }

    #[must_use]
    pub const fn shared_table(&self) -> GaussianSharedTableId {
        self.payload.shared_table()
    }

    #[must_use]
    pub const fn sh_addressing(&self) -> Option<GaussianMythPackedShAddressing> {
        self.payload.sh_addressing()
    }

    /// First shared-table entry for direct addressing. Ignored for indexed
    /// pages.
    #[must_use]
    pub const fn first_sh_entry(&self) -> u32 {
        match self.payload.sh_addressing() {
            Some(addressing) => match addressing.first_sh_entry() {
                Some(value) => value,
                None => 0,
            },
            None => 0,
        }
    }
}

/// A logical range of splats inside one decoded page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStreamSpan {
    page: GaussianStreamPageId,
    first_splat: u32,
    splat_count: u32,
}

impl GaussianStreamSpan {
    /// Creates a span. Bounds against its page are checked by the manifest.
    #[must_use]
    pub const fn new(page: GaussianStreamPageId, first_splat: u32, splat_count: u32) -> Self {
        Self {
            page,
            first_splat,
            splat_count,
        }
    }

    #[must_use]
    pub const fn page(self) -> GaussianStreamPageId {
        self.page
    }

    #[must_use]
    pub const fn first_splat(self) -> u32 {
        self.first_splat
    }

    #[must_use]
    pub const fn splat_count(self) -> u32 {
        self.splat_count
    }
}

/// One quality representation of a spatial region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianRepresentation {
    level: u32,
    /// Conservative source-space deviation from the finest representation.
    ///
    /// A present value is a length in the stream source basis. The runtime
    /// projects it to pixels for LOD selection. It is not a perceptual score,
    /// PSNR, or RMS error. `None` means that the provider cannot supply a
    /// conservative bound and selects the runtime's distance fallback policy.
    ///
    /// JSON `null` and an absent field both decode as `None`; canonical
    /// serialization always emits `geometricError`, using `null` for `None`.
    #[serde(default)]
    geometric_error: Option<f32>,
    /// Conservative finite-support bounds for this Representation.
    bounds: GaussianStreamBounds,
    splat_count: u64,
    spans: Vec<GaussianStreamSpanId>,
}

impl GaussianRepresentation {
    /// Creates a representation. Smaller levels are finer.
    ///
    /// Level zero is the finest level when present. Source-backed adaptive
    /// Regions without authored geometric errors may omit individual levels.
    ///
    /// `geometric_error` follows the conservative source-space deviation
    /// contract documented on [`Self::geometric_error`].
    #[must_use]
    pub fn new(
        level: u32,
        geometric_error: Option<f32>,
        bounds: GaussianStreamBounds,
        splat_count: u64,
        spans: Vec<GaussianStreamSpanId>,
    ) -> Self {
        Self {
            level,
            geometric_error: geometric_error.map(canonical_f32_zero),
            bounds,
            splat_count,
            spans,
        }
    }

    #[must_use]
    pub const fn level(&self) -> u32 {
        self.level
    }

    #[must_use]
    /// Returns the conservative source-space deviation bound, or `None` when
    /// the provider did not author a geometric-error metric.
    pub const fn geometric_error(&self) -> Option<f32> {
        self.geometric_error
    }

    /// Conservative finite-support bounds.
    #[must_use]
    pub const fn bounds(&self) -> GaussianStreamBounds {
        self.bounds
    }

    #[must_use]
    pub const fn splat_count(&self) -> u64 {
        self.splat_count
    }

    #[must_use]
    pub fn spans(&self) -> &[GaussianStreamSpanId] {
        &self.spans
    }
}

/// Selection policy and representation set for one spatial region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "residency", rename_all = "camelCase", deny_unknown_fields)]
pub enum GaussianRegionSelection {
    /// Camera-dependent selection chooses one representation.
    #[serde(rename = "adaptive")]
    Adaptive {
        representations: Vec<GaussianRepresentationId>,
    },
    /// The single representation is requested regardless of camera position.
    #[serde(rename = "always-resident")]
    AlwaysResident {
        representation: GaussianRepresentationId,
    },
}

/// A spatially coherent selection domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianRegion {
    bounds: GaussianStreamBounds,
    selection: GaussianRegionSelection,
}

impl GaussianRegion {
    /// Creates a camera-adaptive region.
    #[must_use]
    pub fn adaptive(
        bounds: GaussianStreamBounds,
        representations: Vec<GaussianRepresentationId>,
    ) -> Self {
        Self {
            bounds,
            selection: GaussianRegionSelection::Adaptive { representations },
        }
    }

    /// Creates a region that is loaded unconditionally.
    #[must_use]
    pub const fn always_resident(
        bounds: GaussianStreamBounds,
        representation: GaussianRepresentationId,
    ) -> Self {
        Self {
            bounds,
            selection: GaussianRegionSelection::AlwaysResident { representation },
        }
    }

    #[must_use]
    pub const fn bounds(&self) -> GaussianStreamBounds {
        self.bounds
    }

    #[must_use]
    pub const fn selection(&self) -> &GaussianRegionSelection {
        &self.selection
    }
}

/// One node in the region-only spatial hierarchy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianSpatialNode {
    bounds: GaussianStreamBounds,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    regions: Vec<GaussianRegionId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    children: Vec<GaussianSpatialNodeId>,
}

impl GaussianSpatialNode {
    #[must_use]
    pub fn new(
        bounds: GaussianStreamBounds,
        regions: Vec<GaussianRegionId>,
        children: Vec<GaussianSpatialNodeId>,
    ) -> Self {
        Self {
            bounds,
            regions,
            children,
        }
    }

    #[must_use]
    pub const fn bounds(&self) -> GaussianStreamBounds {
        self.bounds
    }

    #[must_use]
    pub fn regions(&self) -> &[GaussianRegionId] {
        &self.regions
    }

    #[must_use]
    pub fn children(&self) -> &[GaussianSpatialNodeId] {
        &self.children
    }
}

/// Optional tree which indexes only adaptive regions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianSpatialIndex {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    root: Option<GaussianSpatialNodeId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    nodes: Vec<GaussianSpatialNode>,
}

impl GaussianSpatialIndex {
    /// Creates a non-empty spatial index.
    #[must_use]
    pub const fn new(root: GaussianSpatialNodeId, nodes: Vec<GaussianSpatialNode>) -> Self {
        Self {
            root: Some(root),
            nodes,
        }
    }

    /// Creates an empty index for streams containing only always-resident data.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            root: None,
            nodes: Vec::new(),
        }
    }

    #[must_use]
    pub const fn root(&self) -> Option<GaussianSpatialNodeId> {
        self.root
    }

    #[must_use]
    pub fn nodes(&self) -> &[GaussianSpatialNode] {
        &self.nodes
    }
}

/// Fully validated experimental Gaussian stream document.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianStream {
    kind: String,
    schema_version: String,
    profile: GaussianStreamProfile,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    extensions_used: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    extensions_required: Vec<String>,
    #[serde(default, skip_serializing_if = "extensions_are_empty")]
    extensions: GaussianStreamExtensions,
    bounds: GaussianStreamBounds,
    resources: Vec<GaussianStreamResource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    shared_tables: Vec<GaussianSharedTable>,
    pages: Vec<GaussianStreamPage>,
    spans: Vec<GaussianStreamSpan>,
    representations: Vec<GaussianRepresentation>,
    regions: Vec<GaussianRegion>,
    spatial_index: GaussianSpatialIndex,
}

impl GaussianStream {
    /// Creates and validates a stream using the current writer schema.
    ///
    /// Array order establishes every dense ID.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        profile: GaussianStreamProfile,
        bounds: GaussianStreamBounds,
        resources: Vec<GaussianStreamResource>,
        shared_tables: Vec<GaussianSharedTable>,
        pages: Vec<GaussianStreamPage>,
        spans: Vec<GaussianStreamSpan>,
        representations: Vec<GaussianRepresentation>,
        regions: Vec<GaussianRegion>,
        spatial_index: GaussianSpatialIndex,
    ) -> Result<Self, GaussianStreamError> {
        Self::new_with_extensions(
            profile,
            Vec::new(),
            Vec::new(),
            GaussianStreamExtensions::new(),
            bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            spatial_index,
        )
    }

    /// Creates and validates a stream with explicit root Extension
    /// declarations. This constructor permits an Extension to own Resources
    /// before the exact-one-owner invariant is checked.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_extensions(
        profile: GaussianStreamProfile,
        extensions_used: Vec<String>,
        extensions_required: Vec<String>,
        extensions: GaussianStreamExtensions,
        bounds: GaussianStreamBounds,
        resources: Vec<GaussianStreamResource>,
        shared_tables: Vec<GaussianSharedTable>,
        pages: Vec<GaussianStreamPage>,
        spans: Vec<GaussianStreamSpan>,
        representations: Vec<GaussianRepresentation>,
        regions: Vec<GaussianRegion>,
        spatial_index: GaussianSpatialIndex,
    ) -> Result<Self, GaussianStreamError> {
        let value = Self {
            kind: GAUSSIAN_STREAM_KIND.to_string(),
            schema_version: GAUSSIAN_STREAM_SCHEMA_VERSION.to_string(),
            profile,
            extensions_used,
            extensions_required,
            extensions,
            bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            spatial_index,
        };
        value.validate()?;
        Ok(value)
    }

    /// Adds the registered filtering Extension as required visual semantics.
    pub fn with_gaussian_filtering(
        mut self,
        filtering: GaussianFilteringExtension,
    ) -> Result<Self, GaussianStreamError> {
        let name = GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING.to_string();
        self.extensions_used.push(name.clone());
        self.extensions_required.push(name);
        self.extensions.insert_gaussian_filtering(filtering);
        self.extensions_used.sort_unstable();
        self.extensions_used.dedup();
        self.extensions_required.sort_unstable();
        self.extensions_required.dedup();
        self.validate()?;
        Ok(self)
    }

    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    #[must_use]
    pub fn schema_version(&self) -> &str {
        &self.schema_version
    }

    #[must_use]
    pub const fn profile(&self) -> GaussianStreamProfile {
        self.profile
    }

    #[must_use]
    pub fn extensions_used(&self) -> &[String] {
        &self.extensions_used
    }

    #[must_use]
    pub fn extensions_required(&self) -> &[String] {
        &self.extensions_required
    }

    #[must_use]
    pub const fn extensions(&self) -> &GaussianStreamExtensions {
        &self.extensions
    }

    #[must_use]
    pub fn gaussian_filtering(&self) -> Option<GaussianFilteringExtension> {
        self.extensions.gaussian_filtering()
    }

    #[must_use]
    pub const fn bounds(&self) -> GaussianStreamBounds {
        self.bounds
    }

    #[must_use]
    pub fn resources(&self) -> &[GaussianStreamResource] {
        &self.resources
    }

    #[must_use]
    pub fn shared_tables(&self) -> &[GaussianSharedTable] {
        &self.shared_tables
    }

    #[must_use]
    pub fn pages(&self) -> &[GaussianStreamPage] {
        &self.pages
    }

    #[must_use]
    pub fn spans(&self) -> &[GaussianStreamSpan] {
        &self.spans
    }

    #[must_use]
    pub fn representations(&self) -> &[GaussianRepresentation] {
        &self.representations
    }

    #[must_use]
    pub fn regions(&self) -> &[GaussianRegion] {
        &self.regions
    }

    #[must_use]
    pub const fn spatial_index(&self) -> &GaussianSpatialIndex {
        &self.spatial_index
    }

    #[must_use]
    pub fn resource(&self, id: GaussianStreamResourceId) -> Option<&GaussianStreamResource> {
        self.resources.get(id.index() as usize)
    }

    #[must_use]
    pub fn shared_table(&self, id: GaussianSharedTableId) -> Option<&GaussianSharedTable> {
        self.shared_tables.get(id.index() as usize)
    }

    #[must_use]
    pub fn page(&self, id: GaussianStreamPageId) -> Option<&GaussianStreamPage> {
        self.pages.get(id.index() as usize)
    }

    #[must_use]
    pub fn span(&self, id: GaussianStreamSpanId) -> Option<GaussianStreamSpan> {
        self.spans.get(id.index() as usize).copied()
    }

    #[must_use]
    pub fn representation(&self, id: GaussianRepresentationId) -> Option<&GaussianRepresentation> {
        self.representations.get(id.index() as usize)
    }

    #[must_use]
    pub fn region(&self, id: GaussianRegionId) -> Option<&GaussianRegion> {
        self.regions.get(id.index() as usize)
    }

    /// Revalidates every cross-reference and invariant.
    pub fn validate(&self) -> Result<(), GaussianStreamError> {
        validate_stream(self)
    }

    /// Emits the deterministic compact JSON used as the canonical on-disk MGS
    /// manifest, with a trailing newline.
    pub fn to_json_canonical(&self) -> Result<String, GaussianStreamError> {
        self.validate()?;
        let mut bytes = Vec::new();
        let mut serializer = serde_json::Serializer::with_formatter(
            &mut bytes,
            GaussianStreamCanonicalJsonFormatter,
        );
        self.serialize(&mut serializer).map_err(|error| {
            GaussianStreamError::new(
                GaussianStreamErrorCode::InvalidJson,
                "/",
                format!("could not serialize stream: {error}"),
            )
        })?;
        let mut json = String::from_utf8(bytes).map_err(|error| {
            GaussianStreamError::new(
                GaussianStreamErrorCode::InvalidJson,
                "/",
                format!("canonical stream serializer emitted non-UTF-8 bytes: {error}"),
            )
        })?;
        json.push('\n');
        Ok(json)
    }

    /// Emits deterministic pretty JSON with a trailing newline for human
    /// inspection and debugging.
    pub fn to_json_pretty(&self) -> Result<String, GaussianStreamError> {
        self.validate()?;
        let mut json = serde_json::to_string_pretty(self).map_err(|error| {
            GaussianStreamError::new(
                GaussianStreamErrorCode::InvalidJson,
                "/",
                format!("could not serialize stream: {error}"),
            )
        })?;
        json.push('\n');
        Ok(json)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StreamHeader {
    kind: String,
    schema_version: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawGaussianStream {
    kind: String,
    schema_version: String,
    profile: GaussianStreamProfile,
    #[serde(default)]
    extensions_used: Vec<String>,
    #[serde(default)]
    extensions_required: Vec<String>,
    #[serde(default)]
    extensions: GaussianStreamExtensions,
    bounds: GaussianStreamBounds,
    resources: Vec<GaussianStreamResource>,
    #[serde(default)]
    shared_tables: Vec<GaussianSharedTable>,
    pages: Vec<GaussianStreamPage>,
    spans: Vec<GaussianStreamSpan>,
    representations: Vec<GaussianRepresentation>,
    regions: Vec<GaussianRegion>,
    spatial_index: GaussianSpatialIndex,
}

fn stream_from_raw(raw: RawGaussianStream) -> GaussianStream {
    GaussianStream {
        kind: raw.kind,
        schema_version: raw.schema_version,
        profile: raw.profile,
        extensions_used: raw.extensions_used,
        extensions_required: raw.extensions_required,
        extensions: raw.extensions,
        bounds: raw.bounds,
        resources: raw.resources,
        shared_tables: raw.shared_tables,
        pages: raw.pages,
        spans: raw.spans,
        representations: raw.representations,
        regions: raw.regions,
        spatial_index: raw.spatial_index,
    }
}

/// Parses and strictly validates one experimental stream document.
pub fn parse_gaussian_stream(bytes: &[u8]) -> Result<GaussianStream, GaussianStreamError> {
    if bytes.len() > GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES {
        return limit(
            "/",
            format!(
                "stream document has {} bytes; maximum is {}",
                bytes.len(),
                GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES
            ),
        );
    }
    reject_duplicate_json_keys(bytes)?;
    let header: StreamHeader = serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    if header.kind != GAUSSIAN_STREAM_KIND {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::UnsupportedKind,
            "/kind",
            format!(
                "unsupported stream kind '{}'; expected '{GAUSSIAN_STREAM_KIND}'",
                header.kind
            ),
        ));
    }
    if header.schema_version != GAUSSIAN_STREAM_SCHEMA_VERSION {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::UnsupportedVersion,
            "/schemaVersion",
            format!(
                "unsupported schema version '{}'; expected '{}'",
                header.schema_version, GAUSSIAN_STREAM_SCHEMA_VERSION
            ),
        ));
    }
    let raw: RawGaussianStream =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    let stream = stream_from_raw(raw);
    if stream.schema_version != header.schema_version {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::UnsupportedVersion,
            "/schemaVersion",
            "stream header and document schema versions disagree",
        ));
    }
    stream.validate()?;
    Ok(stream)
}

/// Parses, strictly validates, and requires the canonical on-disk byte form.
///
/// Use this at MGS transport boundaries. [`parse_gaussian_stream`] remains
/// available for authoring inputs that may be valid JSON without yet being a
/// canonical MGS artifact.
pub fn parse_gaussian_stream_canonical(
    bytes: &[u8],
) -> Result<GaussianStream, GaussianStreamError> {
    let stream = parse_gaussian_stream(bytes)?;
    if stream.to_json_canonical()?.as_bytes() != bytes {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::FormatMismatch,
            "/",
            "stream document is valid but not in deterministic canonical form",
        ));
    }
    Ok(stream)
}

fn validate_stream(stream: &GaussianStream) -> Result<(), GaussianStreamError> {
    if stream.kind != GAUSSIAN_STREAM_KIND {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::UnsupportedKind,
            "/kind",
            format!(
                "unsupported stream kind '{}'; expected '{GAUSSIAN_STREAM_KIND}'",
                stream.kind
            ),
        ));
    }
    if stream.schema_version != GAUSSIAN_STREAM_SCHEMA_VERSION {
        return Err(GaussianStreamError::new(
            GaussianStreamErrorCode::UnsupportedVersion,
            "/schemaVersion",
            format!(
                "unsupported schema version '{}'; expected '{}'",
                stream.schema_version, GAUSSIAN_STREAM_SCHEMA_VERSION
            ),
        ));
    }
    stream.profile.validate("/profile")?;
    stream.bounds.validate("/bounds")?;
    validate_extensions(stream)?;

    validate_nonempty_limit(
        stream.resources.len(),
        GAUSSIAN_STREAM_MAX_RESOURCES,
        "/resources",
        "resources",
    )?;
    validate_limit(
        stream.shared_tables.len(),
        GAUSSIAN_STREAM_MAX_SHARED_TABLES,
        "/sharedTables",
        "shared tables",
    )?;
    validate_nonempty_limit(
        stream.pages.len(),
        GAUSSIAN_STREAM_MAX_PAGES,
        "/pages",
        "pages",
    )?;
    validate_nonempty_limit(
        stream.spans.len(),
        GAUSSIAN_STREAM_MAX_SPANS,
        "/spans",
        "spans",
    )?;
    validate_nonempty_limit(
        stream.representations.len(),
        GAUSSIAN_STREAM_MAX_REPRESENTATIONS,
        "/representations",
        "representations",
    )?;
    validate_nonempty_limit(
        stream.regions.len(),
        GAUSSIAN_STREAM_MAX_REGIONS,
        "/regions",
        "regions",
    )?;
    validate_limit(
        stream.spatial_index.nodes.len(),
        GAUSSIAN_STREAM_MAX_SPATIAL_NODES,
        "/spatialIndex/nodes",
        "spatial nodes",
    )?;

    let mut resource_owners = vec![None; stream.resources.len()];
    let mut portable_uris = HashSet::with_capacity(stream.resources.len());
    let mut total_resource_bytes = 0_u64;
    let mut total_decoded_resource_bytes = 0_u64;
    for (index, resource) in stream.resources.iter().enumerate() {
        let pointer = format!("/resources/{index}");
        resource.validate(&pointer)?;
        if !portable_uris.insert(resource.uri.to_ascii_lowercase()) {
            return duplicate(
                format!("{pointer}/uri"),
                format!(
                    "resource URI '{}' collides on a case-insensitive filesystem",
                    resource.uri
                ),
            );
        }
        total_resource_bytes = total_resource_bytes
            .checked_add(resource.byte_length)
            .ok_or_else(|| limit_error("/resources", "total resource length overflows u64"))?;
        total_decoded_resource_bytes = total_decoded_resource_bytes
            .checked_add(resource.decoded_byte_length())
            .ok_or_else(|| {
                limit_error("/resources", "total decoded resource length overflows u64")
            })?;
    }
    if total_resource_bytes > GAUSSIAN_STREAM_MAX_TOTAL_RESOURCE_BYTES {
        return limit(
            "/resources",
            format!(
                "resources declare {total_resource_bytes} bytes; maximum is \
                 {GAUSSIAN_STREAM_MAX_TOTAL_RESOURCE_BYTES}"
            ),
        );
    }
    if total_decoded_resource_bytes > GAUSSIAN_STREAM_MAX_TOTAL_RESOURCE_BYTES {
        return limit(
            "/resources",
            format!(
                "resources declare {total_decoded_resource_bytes} decoded bytes; maximum is \
                 {GAUSSIAN_STREAM_MAX_TOTAL_RESOURCE_BYTES}"
            ),
        );
    }

    let mut extension_resource_references = 0_usize;
    for (name, payload) in stream.extensions.iter() {
        let GaussianStreamExtensionPayload::Unknown(payload) = payload else {
            // MYTH_gaussian_filtering changes only rendering semantics and is
            // intentionally forbidden from owning Resources.
            continue;
        };
        let Some(resource_values) = payload
            .as_object()
            .and_then(|object| object.get("resources"))
        else {
            continue;
        };
        let resources = resource_values
            .as_array()
            .expect("Extension shape was validated before ownership");
        extension_resource_references = extension_resource_references
            .checked_add(resources.len())
            .ok_or_else(|| limit_error("/extensions", "reference count overflows usize"))?;
        for (slot, resource_value) in resources.iter().enumerate() {
            let pointer = format!("/extensions/{name}/resources/{slot}");
            let index = resource_value
                .as_u64()
                .and_then(|index| u32::try_from(index).ok())
                .expect("Extension Resource ID was validated before ownership");
            let id = GaussianStreamResourceId::new(index);
            let resource = resolve(&stream.resources, index, &pointer, "resource")?;
            if matches!(
                resource.encoding(),
                GaussianStreamResourceEncoding::CodebookQ16PageRansV1
                    | GaussianStreamResourceEncoding::CodebookQ16TableRansV1
            ) {
                return format_mismatch(
                    pointer,
                    "specialized codebook-q16 rANS Resources cannot be owned by an Extension",
                );
            }
            claim_resource(&mut resource_owners, id, pointer)?;
        }
    }

    let mut shared_table_users = vec![0_u32; stream.shared_tables.len()];
    for (index, table) in stream.shared_tables.iter().enumerate() {
        let pointer = format!("/sharedTables/{index}");
        if table.entry_count > GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES {
            return limit(
                format!("{pointer}/entryCount"),
                format!(
                    "shared table entry count exceeds \
                     {GAUSSIAN_STREAM_MAX_SHARED_TABLE_ENTRIES}"
                ),
            );
        }
        let resource = resolve(
            &stream.resources,
            table.coefficients().index(),
            &format!("{pointer}/payload/coefficients"),
            "resource",
        )?;
        if resource.encoding() == GaussianStreamResourceEncoding::CodebookQ16PageRansV1 {
            return format_mismatch(
                format!("{pointer}/payload/coefficients"),
                "codebook-q16-page-rans-v1 may encode only Page geometry",
            );
        }
        if resource.encoding() == GaussianStreamResourceEncoding::CodebookQ16TableRansV1
            && table.codec() != GaussianSharedTableCodec::MythCodebookQ16V1
        {
            return format_mismatch(
                format!("{pointer}/payload/coefficients"),
                "codebook-q16-table-rans-v1 requires myth-codebook-q16-v1 SharedTable coefficients",
            );
        }
        let expected_length = match table.codec() {
            GaussianSharedTableCodec::MythShF16V1 => {
                if table.entry_count == 0 {
                    return invalid(
                        format!("{pointer}/entryCount"),
                        "myth-sh-f16-v1 tables must contain at least one entry",
                    );
                }
                let record_bytes = gaussian_sh_f16_v1_record_bytes(stream.profile.sh_degree)
                    .expect("the stream profile was validated before shared tables");
                u64::from(table.entry_count)
                    .checked_mul(record_bytes)
                    .ok_or_else(|| {
                        limit_error(&pointer, "shared table byte length overflows u64")
                    })?
            }
            GaussianSharedTableCodec::MythCodebookQ16V1 => {
                let degree = stream.profile.sh_degree;
                if degree > 3 {
                    return format_mismatch(
                        format!("{pointer}/payload/codec"),
                        "myth-codebook-q16-v1 SharedTables support SH degree 0..=3",
                    );
                }
                if degree == 0 && table.entry_count != 0 {
                    return format_mismatch(
                        format!("{pointer}/entryCount"),
                        "degree-0 codebook-q16 tables must declare zero palette entries",
                    );
                }
                if degree != 0 && table.entry_count == 0 {
                    return limit(
                        format!("{pointer}/entryCount"),
                        "degree-1..3 codebook-q16 palette count must be in 1..=65536",
                    );
                }
                if degree == 0
                    && resource.encoding() == GaussianStreamResourceEncoding::CodebookQ16TableRansV1
                {
                    return format_mismatch(
                        format!("{pointer}/payload/coefficients"),
                        "codebook-q16-table-rans-v1 requires SH degree 1..=3",
                    );
                }
                codebook_q16::gaussian_codebook_q16_table_bytes(table.entry_count, degree)
                    .ok_or_else(|| {
                        limit_error(&pointer, "codebook-q16 table byte length overflows u64")
                    })?
            }
        };
        if expected_length > GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES {
            return limit(
                format!("{pointer}/payload/coefficients"),
                format!(
                    "shared table decodes to {expected_length} bytes; maximum is \
                     {GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES}"
                ),
            );
        }
        if resource.decoded_byte_length() != expected_length {
            return format_mismatch(
                format!("{pointer}/payload/coefficients"),
                format!(
                    "{:?} requires {expected_length} decoded bytes for degree {} and {} entries, \
                         but resource declares {}",
                    table.codec(),
                    stream.profile.sh_degree,
                    table.entry_count,
                    resource.decoded_byte_length()
                ),
            );
        }
        claim_resource(
            &mut resource_owners,
            table.coefficients(),
            format!("{pointer}/payload/coefficients"),
        )?;
    }

    let mut page_users = vec![0_u32; stream.pages.len()];
    for (index, page) in stream.pages.iter().enumerate() {
        let pointer = format!("/pages/{index}");
        if page.splat_count == 0 || page.splat_count > GAUSSIAN_STREAM_MAX_PAGE_SPLATS {
            return limit(
                format!("{pointer}/splatCount"),
                format!("page splat count must be in 1..={GAUSSIAN_STREAM_MAX_PAGE_SPLATS}"),
            );
        }
        let geometry = resolve(
            &stream.resources,
            page.geometry().index(),
            &format!("{pointer}/payload/geometry"),
            "resource",
        )?;
        let table = resolve(
            &stream.shared_tables,
            page.shared_table().index(),
            &format!("{pointer}/payload/sharedTable"),
            "shared table",
        )?;
        let expected_geometry_length = match page.codec() {
            GaussianStreamPageCodec::MythPackedV1 => u64::from(page.splat_count) * 24,
            GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
                block_q16::gaussian_block_position_q16_page_bytes(page.splat_count()).ok_or_else(
                    || limit_error(&pointer, "block-q16 Page byte length overflows u64"),
                )?
            }
            GaussianStreamPageCodec::MythCodebookQ16V1 => {
                if stream.profile.sh_degree > 3 {
                    return format_mismatch(
                        format!("{pointer}/payload/codec"),
                        "myth-codebook-q16-v1 Pages support SH degree 0..=3",
                    );
                }
                codebook_q16::gaussian_codebook_q16_page_bytes(
                    page.splat_count,
                    stream.profile.sh_degree,
                )
                .ok_or_else(|| {
                    limit_error(&pointer, "codebook-q16 Page byte length overflows u64")
                })?
            }
        };
        if geometry.encoding() == GaussianStreamResourceEncoding::CodebookQ16PageRansV1
            && page.codec() != GaussianStreamPageCodec::MythCodebookQ16V1
        {
            return format_mismatch(
                format!("{pointer}/payload/geometry"),
                "codebook-q16-page-rans-v1 requires myth-codebook-q16-v1 Page geometry",
            );
        }
        if geometry.encoding() == GaussianStreamResourceEncoding::CodebookQ16TableRansV1 {
            return format_mismatch(
                format!("{pointer}/payload/geometry"),
                "codebook-q16-table-rans-v1 may encode only myth-codebook-q16-v1 SharedTable coefficients",
            );
        }
        if geometry.decoded_byte_length() != expected_geometry_length {
            return format_mismatch(
                format!("{pointer}/geometry"),
                format!(
                    "{:?} requires {expected_geometry_length} decoded geometry bytes, but \
                     resource declares {}",
                    page.codec(),
                    geometry.decoded_byte_length()
                ),
            );
        }
        claim_resource(
            &mut resource_owners,
            page.geometry(),
            format!("{pointer}/payload/geometry"),
        )?;

        let compatible_table = matches!(
            (page.codec(), table.codec()),
            (
                GaussianStreamPageCodec::MythPackedV1
                    | GaussianStreamPageCodec::MythBlockPositionQ16V1,
                GaussianSharedTableCodec::MythShF16V1
            ) | (
                GaussianStreamPageCodec::MythCodebookQ16V1,
                GaussianSharedTableCodec::MythCodebookQ16V1
            )
        );
        if !compatible_table {
            return format_mismatch(
                format!("{pointer}/payload/sharedTable"),
                format!(
                    "{:?} page cannot use {:?} shared table",
                    page.codec(),
                    table.codec()
                ),
            );
        }
        shared_table_users[page.shared_table().index() as usize] = shared_table_users
            [page.shared_table().index() as usize]
            .checked_add(1)
            .ok_or_else(|| limit_error(&pointer, "shared table reference count overflows u32"))?;

        let Some(addressing) = page.sh_addressing() else {
            debug_assert!(!page.codec().uses_myth_sh_addressing());
            continue;
        };
        debug_assert!(page.codec().uses_myth_sh_addressing());
        match addressing {
            GaussianMythPackedShAddressing::Indexed {
                indices: indices_id,
            } => {
                let indices = resolve(
                    &stream.resources,
                    indices_id.index(),
                    &format!("{pointer}/payload/shAddressing/indices"),
                    "resource",
                )?;
                if indices.encoding() == GaussianStreamResourceEncoding::CodebookQ16PageRansV1 {
                    return format_mismatch(
                        format!("{pointer}/payload/shAddressing/indices"),
                        "codebook-q16-page-rans-v1 may encode only myth-codebook-q16-v1 Page geometry",
                    );
                }
                if indices.encoding() == GaussianStreamResourceEncoding::CodebookQ16TableRansV1 {
                    return format_mismatch(
                        format!("{pointer}/payload/shAddressing/indices"),
                        "codebook-q16-table-rans-v1 may encode only myth-codebook-q16-v1 SharedTable coefficients",
                    );
                }
                let expected_indices_length = u64::from(page.splat_count) * 4;
                if indices.decoded_byte_length() != expected_indices_length {
                    return format_mismatch(
                        format!("{pointer}/payload/shAddressing/indices"),
                        format!(
                            "{:?} requires {expected_indices_length} SH-index bytes, but resource \
                             declares {}",
                            page.codec(),
                            indices.decoded_byte_length()
                        ),
                    );
                }
                claim_resource(
                    &mut resource_owners,
                    indices_id,
                    format!("{pointer}/payload/shAddressing/indices"),
                )?;
            }
            GaussianMythPackedShAddressing::Direct { first_sh_entry } => {
                let end = first_sh_entry
                    .checked_add(page.splat_count)
                    .ok_or_else(|| {
                        limit_error(&pointer, "direct shared-table range overflows u32")
                    })?;
                if end > table.entry_count {
                    return format_mismatch(
                        pointer,
                        format!(
                            "direct shared-table range {first_sh_entry}..{end} exceeds {} entries",
                            table.entry_count
                        ),
                    );
                }
            }
        }
    }
    for (index, owner) in resource_owners.iter().enumerate() {
        if owner.is_none() {
            return missing(
                format!("/resources/{index}"),
                "resource is not bound to a page, shared table, or Extension",
            );
        }
    }
    for (index, users) in shared_table_users.iter().enumerate() {
        if *users == 0 {
            return missing(
                format!("/sharedTables/{index}"),
                "shared table is not referenced by any page",
            );
        }
    }

    let mut span_users = vec![0_u32; stream.spans.len()];
    for (index, span) in stream.spans.iter().enumerate() {
        let pointer = format!("/spans/{index}");
        let page = resolve(
            &stream.pages,
            span.page.index(),
            &format!("{pointer}/page"),
            "page",
        )?;
        if span.splat_count == 0 {
            return invalid(
                format!("{pointer}/splatCount"),
                "span must contain at least one splat",
            );
        }
        let end = span
            .first_splat
            .checked_add(span.splat_count)
            .ok_or_else(|| {
                limit_error(
                    format!("{pointer}/firstSplat"),
                    "span splat range overflows u32",
                )
            })?;
        if end > page.splat_count {
            return format_mismatch(
                pointer,
                format!(
                    "span range {}..{end} exceeds page splat count {}",
                    span.first_splat, page.splat_count
                ),
            );
        }
        page_users[span.page.index() as usize] = page_users[span.page.index() as usize]
            .checked_add(1)
            .ok_or_else(|| limit_error(&pointer, "page reference count overflows u32"))?;
    }
    for (index, users) in page_users.iter().enumerate() {
        if *users == 0 {
            return missing(
                format!("/pages/{index}"),
                "page is not referenced by any span",
            );
        }
    }

    let mut representation_owners = vec![None; stream.representations.len()];
    let mut total_references = extension_resource_references;
    let mut total_logical_splats = 0_u64;
    for (index, representation) in stream.representations.iter().enumerate() {
        let pointer = format!("/representations/{index}");
        representation
            .bounds
            .validate(&format!("{pointer}/bounds"))?;
        if representation
            .geometric_error
            .is_some_and(|error| !error.is_finite() || error < 0.0)
        {
            return invalid(
                format!("{pointer}/geometricError"),
                "present geometric error must be finite and non-negative",
            );
        }
        if representation
            .geometric_error
            .is_some_and(is_negative_f32_zero)
        {
            return invalid(
                format!("{pointer}/geometricError"),
                "present geometric error must encode zero as positive zero",
            );
        }
        if representation.spans.is_empty() {
            return invalid(
                format!("{pointer}/spans"),
                "representation must reference at least one span",
            );
        }
        total_references = total_references
            .checked_add(representation.spans.len())
            .ok_or_else(|| limit_error(&pointer, "reference count overflows usize"))?;
        let mut seen_spans = HashSet::with_capacity(representation.spans.len());
        let mut ranges_by_page: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        let mut actual_splat_count = 0_u64;
        for (span_index, span_id) in representation.spans.iter().copied().enumerate() {
            let span_pointer = format!("{pointer}/spans/{span_index}");
            if !seen_spans.insert(span_id) {
                return duplicate(
                    span_pointer,
                    "representation references the same span twice",
                );
            }
            let span = *resolve(&stream.spans, span_id.index(), &span_pointer, "span")?;
            span_users[span_id.index() as usize] = span_users[span_id.index() as usize]
                .checked_add(1)
                .ok_or_else(|| limit_error(&span_pointer, "span reference count overflows u32"))?;
            actual_splat_count = actual_splat_count
                .checked_add(u64::from(span.splat_count))
                .ok_or_else(|| limit_error(&pointer, "representation splat count overflows u64"))?;
            ranges_by_page
                .entry(span.page.index())
                .or_default()
                .push((span.first_splat, span.first_splat + span.splat_count));
        }
        for ranges in ranges_by_page.values_mut() {
            ranges.sort_unstable();
            if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                return format_mismatch(
                    format!("{pointer}/spans"),
                    "representation contains overlapping ranges from the same page",
                );
            }
        }
        if representation.splat_count != actual_splat_count {
            return format_mismatch(
                format!("{pointer}/splatCount"),
                format!(
                    "declared splat count {} does not match span total {actual_splat_count}",
                    representation.splat_count
                ),
            );
        }
        if actual_splat_count == 0 || actual_splat_count > GAUSSIAN_STREAM_MAX_LOGICAL_SPLATS {
            return limit(
                format!("{pointer}/splatCount"),
                format!(
                    "representation splat count must be in 1..={GAUSSIAN_STREAM_MAX_LOGICAL_SPLATS}"
                ),
            );
        }
        total_logical_splats = total_logical_splats
            .checked_add(actual_splat_count)
            .ok_or_else(|| limit_error("/representations", "logical splat total overflows u64"))?;
    }
    if total_logical_splats > GAUSSIAN_STREAM_MAX_LOGICAL_SPLATS {
        return limit(
            "/representations",
            format!(
                "representations accumulate {total_logical_splats} logical splats; maximum is \
                 {GAUSSIAN_STREAM_MAX_LOGICAL_SPLATS}"
            ),
        );
    }
    for (index, users) in span_users.iter().enumerate() {
        if *users == 0 {
            return missing(
                format!("/spans/{index}"),
                "span is not referenced by any representation",
            );
        }
    }

    let mut adaptive_regions = vec![false; stream.regions.len()];
    for (index, region) in stream.regions.iter().enumerate() {
        let pointer = format!("/regions/{index}");
        region.bounds.validate(&format!("{pointer}/bounds"))?;
        if !stream.bounds.contains(region.bounds) {
            return format_mismatch(
                format!("{pointer}/bounds"),
                "region bounds must lie inside stream bounds",
            );
        }
        match &region.selection {
            GaussianRegionSelection::Adaptive { representations } => {
                adaptive_regions[index] = true;
                if representations.is_empty() {
                    return invalid(
                        format!("{pointer}/representations"),
                        "adaptive region must declare at least one representation",
                    );
                }
                total_references = total_references
                    .checked_add(representations.len())
                    .ok_or_else(|| limit_error(&pointer, "reference count overflows usize"))?;
                let mut authored_errors = None;
                let mut previous_level = None;
                let mut previous_error = None;
                let mut previous_count = None;
                for (slot, representation_id) in representations.iter().copied().enumerate() {
                    let representation_pointer = format!("{pointer}/representations/{slot}");
                    let representation = resolve(
                        &stream.representations,
                        representation_id.index(),
                        &representation_pointer,
                        "representation",
                    )?;
                    claim_owner(
                        &mut representation_owners,
                        representation_id.index(),
                        representation_pointer,
                        "representation",
                    )?;
                    validate_representation_region_bounds(
                        region,
                        representation_id,
                        representation,
                    )?;
                    let has_authored_error = representation.geometric_error.is_some();
                    if authored_errors.is_some_and(|expected| expected != has_authored_error) {
                        return format_mismatch(
                            format!("{pointer}/representations/{slot}"),
                            "adaptive Region must not mix present and unknown geometric errors",
                        );
                    }
                    authored_errors.get_or_insert(has_authored_error);
                    if has_authored_error {
                        if representation.level != slot as u32 {
                            return format_mismatch(
                                format!("{pointer}/representations/{slot}"),
                                format!(
                                    "adaptive representations with authored errors must declare \
                                     contiguous levels; expected {slot}, found {}",
                                    representation.level
                                ),
                            );
                        }
                        if slot == 0 && representation.geometric_error != Some(0.0) {
                            return format_mismatch(
                                format!("{pointer}/representations/{slot}"),
                                "adaptive level-zero representation with an authored error must \
                                 have zero geometric error",
                            );
                        }
                        let error = representation
                            .geometric_error
                            .expect("authored-error mode was checked");
                        if previous_error.is_some_and(|previous| error < previous) {
                            return format_mismatch(
                                format!("{pointer}/representations/{slot}"),
                                "geometric error must not decrease from fine to coarse levels",
                            );
                        }
                        previous_error = Some(error);
                        if previous_count.is_some_and(|count| representation.splat_count > count) {
                            return format_mismatch(
                                format!("{pointer}/representations/{slot}"),
                                "splat count must not increase from fine to coarse levels",
                            );
                        }
                        previous_count = Some(representation.splat_count);
                    } else if previous_level.is_some_and(|level| representation.level <= level) {
                        return format_mismatch(
                            format!("{pointer}/representations/{slot}"),
                            "adaptive representations with unknown geometric errors must declare \
                             strictly increasing levels",
                        );
                    }
                    previous_level = Some(representation.level);
                }
            }
            GaussianRegionSelection::AlwaysResident { representation } => {
                total_references = total_references
                    .checked_add(1)
                    .ok_or_else(|| limit_error(&pointer, "reference count overflows usize"))?;
                let value = resolve(
                    &stream.representations,
                    representation.index(),
                    &format!("{pointer}/representation"),
                    "representation",
                )?;
                claim_owner(
                    &mut representation_owners,
                    representation.index(),
                    format!("{pointer}/representation"),
                    "representation",
                )?;
                validate_representation_region_bounds(region, *representation, value)?;
                if value.level != 0 || value.geometric_error != Some(0.0) {
                    return format_mismatch(
                        format!("{pointer}/representation"),
                        "always-resident representation must use level 0 and an explicit zero \
                         geometric error",
                    );
                }
            }
        }
    }
    for (index, owner) in representation_owners.iter().enumerate() {
        if owner.is_none() {
            return missing(
                format!("/representations/{index}"),
                "representation is not owned by any region",
            );
        }
    }

    total_references = total_references
        .checked_add(validate_spatial_index(stream, &adaptive_regions)?)
        .ok_or_else(|| limit_error("/", "reference count overflows usize"))?;
    if total_references > GAUSSIAN_STREAM_MAX_REFERENCES {
        return limit(
            "/",
            format!(
                "stream contains {total_references} list references; maximum is \
                 {GAUSSIAN_STREAM_MAX_REFERENCES}"
            ),
        );
    }
    Ok(())
}

fn validate_extensions(stream: &GaussianStream) -> Result<(), GaussianStreamError> {
    validate_limit(
        stream.extensions_used.len(),
        GAUSSIAN_STREAM_MAX_EXTENSIONS,
        "/extensionsUsed",
        "used Extensions",
    )?;
    validate_limit(
        stream.extensions_required.len(),
        GAUSSIAN_STREAM_MAX_EXTENSIONS,
        "/extensionsRequired",
        "required Extensions",
    )?;
    validate_limit(
        stream.extensions.len(),
        GAUSSIAN_STREAM_MAX_EXTENSIONS,
        "/extensions",
        "Extension payloads",
    )?;

    validate_extension_name_list(&stream.extensions_used, "/extensionsUsed")?;
    validate_extension_name_list(&stream.extensions_required, "/extensionsRequired")?;

    for (index, name) in stream.extensions_used.iter().enumerate() {
        if !stream.extensions.contains(name) {
            return missing(
                format!("/extensionsUsed/{index}"),
                format!("declared Extension '{name}' has no root payload"),
            );
        }
    }
    for name in stream.extensions.0.keys() {
        validate_extension_name(name, &format!("/extensions/{name}"))?;
        if stream.extensions_used.binary_search(name).is_err() {
            return missing(
                format!("/extensions/{name}"),
                format!("Extension payload '{name}' is not declared in extensionsUsed"),
            );
        }
    }
    for (index, name) in stream.extensions_required.iter().enumerate() {
        if stream.extensions_used.binary_search(name).is_err() {
            return missing(
                format!("/extensionsRequired/{index}"),
                format!("required Extension '{name}' is not declared in extensionsUsed"),
            );
        }
        if name != GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING {
            return Err(GaussianStreamError::new(
                GaussianStreamErrorCode::UnsupportedExtension,
                format!("/extensionsRequired/{index}"),
                format!("required Extension '{name}' is not supported"),
            ));
        }
    }

    for (name, payload) in stream.extensions.iter() {
        let pointer = format!("/extensions/{name}");
        match payload {
            GaussianStreamExtensionPayload::GaussianFiltering(filtering) => {
                filtering.validate(&pointer)?;
                if stream.extensions_required.binary_search(name).is_err() {
                    return missing(
                        "/extensionsRequired",
                        "MYTH_gaussian_filtering changes rendered appearance and must be required",
                    );
                }
            }
            GaussianStreamExtensionPayload::Unknown(payload) => {
                let Some(object) = payload.as_object() else {
                    return invalid(pointer, "Extension payload must be a JSON object");
                };
                validate_unknown_extension_value(payload, &pointer, 1)?;
                if let Some(resources) = object.get("resources") {
                    let Some(resources) = resources.as_array() else {
                        return invalid(
                            format!("{pointer}/resources"),
                            "Extension resources must be an array of Resource IDs",
                        );
                    };
                    if resources.is_empty() {
                        return invalid(
                            format!("{pointer}/resources"),
                            "empty Extension resources must be omitted",
                        );
                    }
                    let mut seen = HashSet::with_capacity(resources.len());
                    for (slot, resource) in resources.iter().enumerate() {
                        let resource_pointer = format!("{pointer}/resources/{slot}");
                        let Some(id) = resource.as_u64().and_then(|id| u32::try_from(id).ok())
                        else {
                            return invalid(
                                resource_pointer,
                                "Extension Resource ID must be an unsigned 32-bit integer",
                            );
                        };
                        if !seen.insert(id) {
                            return duplicate(
                                resource_pointer,
                                "Extension references the same Resource twice",
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_unknown_extension_value(
    value: &serde_json::Value,
    pointer: &str,
    depth: usize,
) -> Result<(), GaussianStreamError> {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) => {}
        serde_json::Value::Number(number) => {
            let Some(value) = number.as_f64() else {
                return invalid(
                    pointer,
                    "Extension number must have a finite JSON representation",
                );
            };
            if !value.is_finite() {
                return invalid(pointer, "Extension number must be finite");
            }
            if value.to_bits() == (-0.0_f64).to_bits() {
                return invalid(
                    pointer,
                    "Extension number must encode zero as positive zero",
                );
            }
        }
        serde_json::Value::String(value) => {
            if !value.is_ascii() {
                return invalid(pointer, "Extension string values must use portable ASCII");
            }
        }
        serde_json::Value::Array(values) => {
            if depth > GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH {
                return limit(
                    pointer,
                    format!(
                        "Extension JSON nesting exceeds {GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH}"
                    ),
                );
            }
            for (index, value) in values.iter().enumerate() {
                validate_unknown_extension_value(value, &format!("{pointer}/{index}"), depth + 1)?;
            }
        }
        serde_json::Value::Object(values) => {
            if depth > GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH {
                return limit(
                    pointer,
                    format!(
                        "Extension JSON nesting exceeds {GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH}"
                    ),
                );
            }
            for (key, value) in values {
                if !key.is_ascii() {
                    return invalid(pointer, "Extension object keys must use portable ASCII");
                }
                let escaped = key.replace('~', "~0").replace('/', "~1");
                validate_unknown_extension_value(
                    value,
                    &format!("{pointer}/{escaped}"),
                    depth + 1,
                )?;
            }
        }
    }
    Ok(())
}

fn validate_extension_name_list(
    names: &[String],
    pointer: &str,
) -> Result<(), GaussianStreamError> {
    for (index, name) in names.iter().enumerate() {
        validate_extension_name(name, &format!("{pointer}/{index}"))?;
        if let Some(previous) = index.checked_sub(1).map(|previous| &names[previous]) {
            if previous == name {
                return duplicate(
                    format!("{pointer}/{index}"),
                    format!("Extension '{name}' is declared twice"),
                );
            }
            if previous > name {
                return invalid(
                    format!("{pointer}/{index}"),
                    "Extension declarations must be in ascending lexical order",
                );
            }
        }
    }
    Ok(())
}

fn validate_extension_name(name: &str, pointer: &str) -> Result<(), GaussianStreamError> {
    if name.is_empty() || name.len() > GAUSSIAN_STREAM_MAX_EXTENSION_NAME_BYTES {
        return invalid(
            pointer,
            format!(
                "Extension name must contain 1..={GAUSSIAN_STREAM_MAX_EXTENSION_NAME_BYTES} ASCII bytes"
            ),
        );
    }
    let Some((vendor, extension)) = name.split_once('_') else {
        return invalid(
            pointer,
            "Extension name must use an uppercase vendor prefix followed by '_'",
        );
    };
    let vendor_valid = vendor
        .bytes()
        .next()
        .is_some_and(|byte| byte.is_ascii_uppercase())
        && vendor
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit());
    let extension_valid = !extension.is_empty()
        && extension
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    if !vendor_valid || !extension_valid {
        return invalid(
            pointer,
            "Extension name must match the portable glTF-style VENDOR_name grammar",
        );
    }
    Ok(())
}

fn validate_representation_region_bounds(
    region: &GaussianRegion,
    representation_id: GaussianRepresentationId,
    representation: &GaussianRepresentation,
) -> Result<(), GaussianStreamError> {
    if !region.bounds.contains(representation.bounds) {
        return format_mismatch(
            format!("/representations/{}/bounds", representation_id.index()),
            "Representation bounds must lie inside its owning Region bounds",
        );
    }
    // The logical manifest has no per-splat support records. Production
    // cookers/full-decode validators are responsible for proving that these
    // bounds cover the finite support of every referenced Span.
    Ok(())
}

fn validate_spatial_index(
    stream: &GaussianStream,
    adaptive_regions: &[bool],
) -> Result<usize, GaussianStreamError> {
    let index = &stream.spatial_index;
    let adaptive_count = adaptive_regions
        .iter()
        .filter(|adaptive| **adaptive)
        .count();
    match (index.root, index.nodes.is_empty(), adaptive_count) {
        (None, true, 0) => return Ok(0),
        (None, _, _) => {
            return invalid(
                "/spatialIndex/root",
                "a root is required when adaptive regions exist",
            );
        }
        (Some(_), true, _) => {
            return missing(
                "/spatialIndex/root",
                "spatial root references an empty node array",
            );
        }
        (Some(_), false, 0) => {
            return invalid(
                "/spatialIndex",
                "spatial index must be empty when no adaptive regions exist",
            );
        }
        (Some(_), false, _) => {}
    }

    let root = index.root.expect("validated as present");
    resolve(
        &index.nodes,
        root.index(),
        "/spatialIndex/root",
        "spatial node",
    )?;
    let mut parents = vec![0_u32; index.nodes.len()];
    let mut indexed_regions = vec![0_u32; stream.regions.len()];
    let mut references = 0_usize;
    for (node_index, node) in index.nodes.iter().enumerate() {
        let pointer = format!("/spatialIndex/nodes/{node_index}");
        node.bounds.validate(&format!("{pointer}/bounds"))?;
        if !stream.bounds.contains(node.bounds) {
            return format_mismatch(
                format!("{pointer}/bounds"),
                "spatial node bounds must lie inside stream bounds",
            );
        }
        if node.regions.is_empty() && node.children.is_empty() {
            return invalid(pointer, "spatial node must index a region or have children");
        }
        if node.children.len() > 8 {
            return limit(
                format!("{pointer}/children"),
                "spatial node may have at most eight children",
            );
        }
        references = references
            .checked_add(node.regions.len() + node.children.len())
            .ok_or_else(|| limit_error(&pointer, "spatial reference count overflows usize"))?;
        let mut seen_regions = HashSet::with_capacity(node.regions.len());
        for (slot, region_id) in node.regions.iter().copied().enumerate() {
            let region_pointer = format!("{pointer}/regions/{slot}");
            if !seen_regions.insert(region_id) {
                return duplicate(region_pointer, "spatial node indexes the same region twice");
            }
            let region = resolve(
                &stream.regions,
                region_id.index(),
                &region_pointer,
                "region",
            )?;
            if !adaptive_regions[region_id.index() as usize] {
                return format_mismatch(
                    region_pointer,
                    "always-resident regions must not appear in the spatial index",
                );
            }
            if !node.bounds.contains(region.bounds) {
                return format_mismatch(
                    region_pointer,
                    "indexed region bounds must lie inside node bounds",
                );
            }
            indexed_regions[region_id.index() as usize] = indexed_regions
                [region_id.index() as usize]
                .checked_add(1)
                .ok_or_else(|| {
                    limit_error(&pointer, "region index reference count overflows u32")
                })?;
        }
        let mut seen_children = HashSet::with_capacity(node.children.len());
        for (slot, child_id) in node.children.iter().copied().enumerate() {
            let child_pointer = format!("{pointer}/children/{slot}");
            if !seen_children.insert(child_id) {
                return duplicate(
                    child_pointer,
                    "spatial node references the same child twice",
                );
            }
            if child_id.index() as usize == node_index {
                return invalid(child_pointer, "spatial node must not reference itself");
            }
            let child = resolve(
                &index.nodes,
                child_id.index(),
                &child_pointer,
                "spatial node",
            )?;
            if !node.bounds.contains(child.bounds) {
                return format_mismatch(
                    child_pointer,
                    "child node bounds must lie inside parent bounds",
                );
            }
            parents[child_id.index() as usize] = parents[child_id.index() as usize]
                .checked_add(1)
                .ok_or_else(|| limit_error(&pointer, "node parent count overflows u32"))?;
        }
    }
    for (node_index, parent_count) in parents.iter().copied().enumerate() {
        let expected = u32::from(node_index != root.index() as usize);
        if parent_count != expected {
            return format_mismatch(
                format!("/spatialIndex/nodes/{node_index}"),
                if node_index == root.index() as usize {
                    "spatial root must not have a parent".to_string()
                } else {
                    format!(
                        "every non-root spatial node must have exactly one parent; found \
                         {parent_count}"
                    )
                },
            );
        }
    }
    let mut reachable = vec![false; index.nodes.len()];
    let mut stack = vec![root];
    while let Some(node_id) = stack.pop() {
        let node_index = node_id.index() as usize;
        if std::mem::replace(&mut reachable[node_index], true) {
            return invalid(
                format!("/spatialIndex/nodes/{node_index}"),
                "spatial index contains a cycle or repeated path",
            );
        }
        stack.extend(index.nodes[node_index].children.iter().copied());
    }
    if let Some(node_index) = reachable.iter().position(|visited| !visited) {
        return missing(
            format!("/spatialIndex/nodes/{node_index}"),
            "spatial node is not reachable from the declared root",
        );
    }
    for (region_index, adaptive) in adaptive_regions.iter().copied().enumerate() {
        let expected = u32::from(adaptive);
        if indexed_regions[region_index] != expected {
            return format_mismatch(
                format!("/regions/{region_index}"),
                if adaptive {
                    format!(
                        "adaptive region must appear exactly once in the spatial index; found {}",
                        indexed_regions[region_index]
                    )
                } else {
                    "always-resident region appears in the spatial index".to_string()
                },
            );
        }
    }
    Ok(references)
}

fn claim_resource(
    owners: &mut [Option<String>],
    id: GaussianStreamResourceId,
    pointer: String,
) -> Result<(), GaussianStreamError> {
    claim_owner(owners, id.index(), pointer, "resource")
}

fn claim_owner(
    owners: &mut [Option<String>],
    index: u32,
    pointer: String,
    noun: &str,
) -> Result<(), GaussianStreamError> {
    let Some(owner) = owners.get_mut(index as usize) else {
        return missing(
            pointer,
            format!("{noun} ID {index} is outside the dense array"),
        );
    };
    if let Some(existing) = owner {
        return duplicate(
            pointer,
            format!("{noun} ID {index} is already owned by {existing}"),
        );
    }
    *owner = Some(pointer);
    Ok(())
}

fn resolve<'a, T>(
    values: &'a [T],
    index: u32,
    pointer: &str,
    noun: &str,
) -> Result<&'a T, GaussianStreamError> {
    values.get(index as usize).ok_or_else(|| {
        GaussianStreamError::new(
            GaussianStreamErrorCode::MissingReference,
            pointer,
            format!("{noun} ID {index} is outside the dense array"),
        )
    })
}

fn validate_nonempty_limit(
    actual: usize,
    maximum: usize,
    pointer: &str,
    noun: &str,
) -> Result<(), GaussianStreamError> {
    if actual == 0 {
        return invalid(
            pointer,
            format!("stream must declare at least one {noun} entry"),
        );
    }
    validate_limit(actual, maximum, pointer, noun)
}

fn validate_limit(
    actual: usize,
    maximum: usize,
    pointer: &str,
    noun: &str,
) -> Result<(), GaussianStreamError> {
    if actual > maximum {
        return limit(
            pointer,
            format!("stream declares {actual} {noun}; maximum is {maximum}"),
        );
    }
    Ok(())
}

fn validate_relative_uri(uri: &str, pointer: &str) -> Result<(), GaussianStreamError> {
    let unsafe_uri = || {
        GaussianStreamError::new(
            GaussianStreamErrorCode::UnsafeUri,
            pointer,
            "resource URI must be a safe stream-local relative path",
        )
    };
    if uri.is_empty()
        || uri.len() > MAX_URI_BYTES
        || !uri.is_ascii()
        || uri.starts_with('/')
        || uri.starts_with('\\')
        || uri.contains('\\')
        || uri.contains(':')
        || uri.contains('%')
        || uri.contains('?')
        || uri.contains('#')
        || uri.chars().any(|character| {
            character.is_control() || matches!(character, '<' | '>' | '"' | '|' | '*')
        })
    {
        return Err(unsafe_uri());
    }
    for component in uri.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.ends_with([' ', '.'])
            || is_reserved_device_component(component)
        {
            return Err(unsafe_uri());
        }
    }
    Ok(())
}

fn is_reserved_device_component(component: &str) -> bool {
    let stem = component
        .split('.')
        .next()
        .unwrap_or(component)
        .to_ascii_lowercase();
    matches!(
        stem.as_str(),
        "con" | "prn" | "aux" | "nul" | "clock$" | "conin$" | "conout$"
    ) || (stem.len() == 4
        && (stem.starts_with("com") || stem.starts_with("lpt"))
        && matches!(stem.as_bytes()[3], b'1'..=b'9'))
}

fn invalid<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamError> {
    Err(GaussianStreamError::new(
        GaussianStreamErrorCode::InvalidValue,
        pointer,
        message,
    ))
}

fn limit<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamError> {
    Err(limit_error(pointer, message))
}

fn limit_error(pointer: impl Into<String>, message: impl Into<String>) -> GaussianStreamError {
    GaussianStreamError::new(GaussianStreamErrorCode::LimitExceeded, pointer, message)
}

fn duplicate<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamError> {
    Err(GaussianStreamError::new(
        GaussianStreamErrorCode::DuplicateId,
        pointer,
        message,
    ))
}

fn missing<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamError> {
    Err(GaussianStreamError::new(
        GaussianStreamErrorCode::MissingReference,
        pointer,
        message,
    ))
}

fn format_mismatch<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamError> {
    Err(GaussianStreamError::new(
        GaussianStreamErrorCode::FormatMismatch,
        pointer,
        message,
    ))
}

struct UniqueJson;

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueJsonVisitor)?;
        Ok(Self)
    }
}

struct UniqueJsonVisitor;

impl<'de> Visitor<'de> for UniqueJsonVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _value: bool) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_i64<E>(self, _value: i64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_u64<E>(self, _value: u64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_f64<E>(self, _value: f64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_str<E>(self, _value: &str) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_string<E>(self, _value: String) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        UniqueJson::deserialize(deserializer)?;
        Ok(())
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while sequence.next_element::<UniqueJson>()?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format!(
                    "duplicate JSON object key '{key}'"
                )));
            }
            map.next_value::<UniqueJson>()?;
        }
        Ok(())
    }
}

fn reject_duplicate_json_keys(bytes: &[u8]) -> Result<(), GaussianStreamError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    UniqueJson::deserialize(&mut deserializer).map_err(|error| json_error(&error))?;
    deserializer.end().map_err(|error| json_error(&error))
}

fn json_error(error: &serde_json::Error) -> GaussianStreamError {
    GaussianStreamError::new(
        GaussianStreamErrorCode::InvalidJson,
        "/",
        format!(
            "invalid stream JSON at line {}, column {}: {error}",
            error.line(),
            error.column()
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::packed::{
        GaussianStreamPackedErrorCode, GaussianStreamPackedLayout,
        parse_gaussian_stream_packed_header, parse_gaussian_stream_packed_index,
        parse_gaussian_stream_packed_layout,
    };
    use super::*;

    fn digest(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn shared_page_stream() -> GaussianStream {
        let profile =
            GaussianStreamProfile::new(1, GaussianStreamColorSpace::SrgbRec709Display).unwrap();
        let bounds = GaussianStreamBounds::new([-1.0; 3], [1.0; 3]).unwrap();
        let resources = vec![
            GaussianStreamResource::new("pages/geometry.bin", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("pages/sh-indices.bin", 16, digest('b')).unwrap(),
            GaussianStreamResource::new("tables/sh.bin", 48, digest('c')).unwrap(),
        ];
        let shared_tables = vec![GaussianSharedTable::myth_sh_f16_v1(
            2,
            GaussianStreamResourceId::new(2),
        )];
        let pages = vec![GaussianStreamPage::myth_packed_v1(
            4,
            GaussianStreamResourceId::new(0),
            GaussianStreamResourceId::new(1),
            GaussianSharedTableId::new(0),
        )];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 2),
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 2, 2),
        ];
        let representations = vec![
            GaussianRepresentation::new(
                0,
                Some(0.0),
                bounds,
                4,
                vec![GaussianStreamSpanId::new(0), GaussianStreamSpanId::new(1)],
            ),
            GaussianRepresentation::new(
                1,
                Some(0.5),
                bounds,
                2,
                vec![GaussianStreamSpanId::new(0)],
            ),
        ];
        let regions = vec![GaussianRegion::adaptive(
            bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
            ],
        )];
        let spatial_index = GaussianSpatialIndex::new(
            GaussianSpatialNodeId::new(0),
            vec![GaussianSpatialNode::new(
                bounds,
                vec![GaussianRegionId::new(0)],
                Vec::new(),
            )],
        );
        GaussianStream::new(
            profile,
            bounds,
            resources,
            shared_tables,
            pages,
            spans,
            representations,
            regions,
            spatial_index,
        )
        .unwrap()
    }

    fn sparse_source_authored_error_document() -> serde_json::Value {
        let mut document: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();

        // These monotonic errors came from authored source levels 0, 2, and 4.
        // The MGS wire levels are intentionally the dense sequence 0, 1, and 2.
        let mut coarsest = document["representations"][1].clone();
        coarsest["level"] = serde_json::json!(2);
        coarsest["geometricError"] = serde_json::json!(1.0);
        document["representations"]
            .as_array_mut()
            .unwrap()
            .push(coarsest);
        document["regions"][0]["selection"]["representations"] = serde_json::json!([0, 1, 2]);
        document
    }

    #[test]
    fn shared_page_spans_round_trip_without_conflating_regions_and_pages() {
        let stream = shared_page_stream();
        let first = stream.to_json_canonical().unwrap();
        let parsed = parse_gaussian_stream(first.as_bytes()).unwrap();
        let second = parsed.to_json_canonical().unwrap();

        assert_eq!(first, second);
        assert!(first.ends_with('\n'));
        assert_eq!(parsed.pages().len(), 1);
        assert_eq!(parsed.spans().len(), 2);
        assert_eq!(
            parsed.representations()[0].spans(),
            &[GaussianStreamSpanId::new(0), GaussianStreamSpanId::new(1)]
        );
        assert_eq!(
            parsed.representations()[1].spans(),
            &[GaussianStreamSpanId::new(0)]
        );
        assert!(first.contains(
            "\"level\":0,\"geometricError\":0.0,\"bounds\":{\"min\":[-1.0,-1.0,-1.0],\"max\":[1.0,1.0,1.0]},\"splatCount\":4"
        ));
    }

    #[test]
    fn retired_schemas_are_explicitly_unsupported() {
        let canonical = shared_page_stream().to_json_pretty().unwrap();
        for retired in ["0.12", "0.11", "0.10", "0.9"] {
            let mut legacy: serde_json::Value = serde_json::from_str(&canonical).unwrap();
            legacy["schemaVersion"] = serde_json::json!(retired);
            let error = parse_gaussian_stream(serde_json::to_vec(&legacy).unwrap().as_slice())
                .expect_err("prerelease schemas are not a compatibility contract");
            assert_eq!(error.code(), GaussianStreamErrorCode::UnsupportedVersion);
            assert_eq!(error.pointer(), "/schemaVersion");
        }
    }

    #[test]
    fn representation_bounds_are_required_and_region_contained() {
        let canonical = shared_page_stream().to_json_pretty().unwrap();
        let mut current_without_bounds: serde_json::Value =
            serde_json::from_str(&canonical).unwrap();
        current_without_bounds["representations"][0]
            .as_object_mut()
            .unwrap()
            .remove("bounds");
        let error = parse_gaussian_stream(
            serde_json::to_vec(&current_without_bounds)
                .unwrap()
                .as_slice(),
        )
        .expect_err("schema 0.13 must require Representation bounds");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidJson);

        let mut outside = shared_page_stream();
        outside.representations[1].bounds = GaussianStreamBounds::new([-2.0; 3], [2.0; 3]).unwrap();
        let error = outside
            .validate()
            .expect_err("Representation support cannot exceed its owning Region");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/representations/1/bounds");

        let mut non_nested = shared_page_stream();
        non_nested.representations[0].bounds =
            GaussianStreamBounds::new([-1.0, -1.0, -1.0], [0.0, 1.0, 1.0]).unwrap();
        non_nested.representations[1].bounds =
            GaussianStreamBounds::new([0.0, -1.0, -1.0], [1.0, 1.0, 1.0]).unwrap();
        non_nested
            .validate()
            .expect("LOD bounds need not nest when both lie inside the Region union");
    }

    #[test]
    fn codec_owned_payloads_are_strict_and_canonical() {
        let indexed = GaussianStreamPage::myth_packed_v1(
            4,
            GaussianStreamResourceId::new(0),
            GaussianStreamResourceId::new(1),
            GaussianSharedTableId::new(0),
        );
        let indexed_json = serde_json::to_value(&indexed).unwrap();
        assert_eq!(
            indexed_json["payload"]["codec"],
            serde_json::json!("myth-packed-v1")
        );
        assert_eq!(
            indexed_json["payload"]["shAddressing"]["mode"],
            serde_json::json!("indexed")
        );
        assert_eq!(
            serde_json::from_value::<GaussianStreamPage>(indexed_json.clone()).unwrap(),
            indexed
        );

        let direct = GaussianStreamPage::myth_packed_v1_direct(
            4,
            GaussianStreamResourceId::new(0),
            GaussianSharedTableId::new(0),
            7,
        );
        let direct_json = serde_json::to_value(&direct).unwrap();
        assert_eq!(
            direct_json["payload"]["shAddressing"],
            serde_json::json!({"mode": "direct", "firstShEntry": 7})
        );
        assert_eq!(
            serde_json::from_value::<GaussianStreamPage>(direct_json).unwrap(),
            direct
        );

        let codebook_q16 = GaussianStreamPage::myth_codebook_q16_v1(
            4,
            GaussianStreamResourceId::new(0),
            GaussianSharedTableId::new(0),
        );
        let codebook_q16_json = serde_json::to_value(&codebook_q16).unwrap();
        assert_eq!(
            codebook_q16_json["payload"],
            serde_json::json!({
                "codec": "myth-codebook-q16-v1",
                "geometry": 0,
                "sharedTable": 0
            })
        );
        assert_eq!(
            serde_json::from_value::<GaussianStreamPage>(codebook_q16_json.clone()).unwrap(),
            codebook_q16
        );
        let mut obsolete_codebook = codebook_q16_json.clone();
        obsolete_codebook["payload"]["codec"] = serde_json::json!("myth-sog-v2-source-codes-v1");
        serde_json::from_value::<GaussianStreamPage>(obsolete_codebook)
            .expect_err("the pre-freeze source-specific codec name must not remain a wire alias");

        let mut codebook_with_addressing = codebook_q16_json;
        codebook_with_addressing["payload"]["shAddressing"] =
            serde_json::json!({"mode": "direct", "firstShEntry": 0});
        serde_json::from_value::<GaussianStreamPage>(codebook_with_addressing)
            .expect_err("codebook-q16 Pages must reject Packed-only SH addressing");

        let mut ambiguous_indexed = indexed_json.clone();
        ambiguous_indexed["payload"]["shAddressing"]["firstShEntry"] = serde_json::json!(0);
        serde_json::from_value::<GaussianStreamPage>(ambiguous_indexed)
            .expect_err("indexed addressing must reject direct-only fields");

        let mut missing_addressing = indexed_json;
        missing_addressing["payload"]
            .as_object_mut()
            .unwrap()
            .remove("shAddressing");
        serde_json::from_value::<GaussianStreamPage>(missing_addressing)
            .expect_err("Packed Pages must declare one SH addressing mode");

        let q16 = GaussianStreamPage::myth_block_position_q16_v1(
            4,
            GaussianStreamResourceId::new(0),
            GaussianStreamResourceId::new(1),
            GaussianSharedTableId::new(0),
        );
        assert!(q16.codec().materializes_myth_packed_v1());
        assert!(q16.codec().uses_myth_sh_addressing());
        let q16_json = serde_json::to_value(&q16).unwrap();
        assert_eq!(
            q16_json["payload"]["codec"],
            serde_json::json!("myth-block-position-q16-v1")
        );
        assert_eq!(
            serde_json::from_value::<GaussianStreamPage>(q16_json.clone()).unwrap(),
            q16
        );

        let q16_direct = GaussianStreamPage::myth_block_position_q16_v1_direct(
            4,
            GaussianStreamResourceId::new(0),
            GaussianSharedTableId::new(0),
            7,
        );
        assert_eq!(
            serde_json::to_value(&q16_direct).unwrap()["payload"]["shAddressing"],
            serde_json::json!({"mode": "direct", "firstShEntry": 7})
        );

        let mut q16_without_addressing = q16_json;
        q16_without_addressing["payload"]
            .as_object_mut()
            .unwrap()
            .remove("shAddressing");
        serde_json::from_value::<GaussianStreamPage>(q16_without_addressing)
            .expect_err("block-q16 Pages must declare one SH addressing mode");

        let table = GaussianSharedTable::myth_sh_f16_v1(4, GaussianStreamResourceId::new(2));
        let table_json = serde_json::to_value(&table).unwrap();
        assert_eq!(
            table_json["payload"],
            serde_json::json!({"codec": "myth-sh-f16-v1", "coefficients": 2})
        );
        assert_eq!(
            serde_json::from_value::<GaussianSharedTable>(table_json.clone()).unwrap(),
            table
        );
        let mut table_with_unknown = table_json;
        table_with_unknown["payload"]["palette"] = serde_json::json!(1);
        serde_json::from_value::<GaussianSharedTable>(table_with_unknown)
            .expect_err("table payloads must reject fields owned by another codec");

        let codebook_table =
            GaussianSharedTable::myth_codebook_q16_v1(4, GaussianStreamResourceId::new(2));
        let codebook_table_json = serde_json::to_value(&codebook_table).unwrap();
        assert_eq!(
            codebook_table_json["payload"],
            serde_json::json!({
                "codec": "myth-codebook-q16-v1",
                "coefficients": 2
            })
        );
        let mut obsolete_table = codebook_table_json;
        obsolete_table["payload"]["codec"] = serde_json::json!("myth-sog-v2-source-table-v1");
        serde_json::from_value::<GaussianSharedTable>(obsolete_table)
            .expect_err("the pre-freeze source-specific table name must not remain a wire alias");
    }

    #[test]
    fn codebook_q16_table_rans_resource_is_owned_only_by_codebook_tables() {
        let resource = GaussianStreamResource::codebook_q16_table_rans_v1(
            "tables/codebook.rans",
            1_000,
            digest('d'),
            3_108,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&resource).unwrap(),
            serde_json::json!({
                "uri": "tables/codebook.rans",
                "byteLength": 1000,
                "sha256": digest('d'),
                "encoding": "codebook-q16-table-rans-v1",
                "decodedByteLength": 3108
            })
        );

        let mut valid: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        valid["resources"] = serde_json::json!([
            {
                "uri": "pages/codebook.bin",
                "byteLength": 121,
                "sha256": digest('d')
            },
            {
                "uri": "tables/codebook.rans",
                "byteLength": 1000,
                "sha256": digest('e'),
                "encoding": "codebook-q16-table-rans-v1",
                "decodedByteLength": 3108
            }
        ]);
        valid["sharedTables"] = serde_json::json!([{
            "entryCount": 4,
            "payload": {
                "codec": "myth-codebook-q16-v1",
                "coefficients": 1
            }
        }]);
        valid["pages"] = serde_json::json!([{
            "splatCount": 4,
            "payload": {
                "codec": "myth-codebook-q16-v1",
                "geometry": 0,
                "sharedTable": 0
            }
        }]);
        parse_gaussian_stream(serde_json::to_vec(&valid).unwrap().as_slice())
            .expect("native rANS may own Codebook-Q16 SharedTable coefficients");

        let mut geometry_encoded = valid.clone();
        geometry_encoded["resources"][0] = serde_json::json!({
            "uri": "pages/codebook.rans",
            "byteLength": 100,
            "sha256": digest('d'),
            "encoding": "codebook-q16-table-rans-v1",
            "decodedByteLength": 121
        });
        geometry_encoded["resources"][1] = serde_json::json!({
            "uri": "tables/codebook.bin",
            "byteLength": 3108,
            "sha256": digest('e')
        });
        let error =
            parse_gaussian_stream(serde_json::to_vec(&geometry_encoded).unwrap().as_slice())
                .expect_err("native table rANS must not bind Page geometry");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/payload/geometry");

        let mut sh_f16_table: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        sh_f16_table["resources"][2]["byteLength"] = serde_json::json!(24);
        sh_f16_table["resources"][2]["encoding"] = serde_json::json!("codebook-q16-table-rans-v1");
        sh_f16_table["resources"][2]["decodedByteLength"] = serde_json::json!(48);
        let error = parse_gaussian_stream(serde_json::to_vec(&sh_f16_table).unwrap().as_slice())
            .expect_err("native table rANS must not bind myth-sh-f16-v1 tables");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/sharedTables/0/payload/coefficients");

        let mut indices: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        indices["resources"][1]["byteLength"] = serde_json::json!(8);
        indices["resources"][1]["encoding"] = serde_json::json!("codebook-q16-table-rans-v1");
        indices["resources"][1]["decodedByteLength"] = serde_json::json!(16);
        let error = parse_gaussian_stream(serde_json::to_vec(&indices).unwrap().as_slice())
            .expect_err("native table rANS must not bind SH indices");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/payload/shAddressing/indices");
    }

    #[test]
    fn codebook_q16_page_rans_resource_is_owned_only_by_codebook_pages() {
        let resource = GaussianStreamResource::codebook_q16_page_rans_v1(
            "pages/codebook.rans",
            100,
            digest('d'),
            121,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&resource).unwrap(),
            serde_json::json!({
                "uri": "pages/codebook.rans",
                "byteLength": 100,
                "sha256": digest('d'),
                "encoding": "codebook-q16-page-rans-v1",
                "decodedByteLength": 121
            })
        );

        let mut valid: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        valid["resources"] = serde_json::json!([
            {
                "uri": "pages/codebook.rans",
                "byteLength": 100,
                "sha256": digest('d'),
                "encoding": "codebook-q16-page-rans-v1",
                "decodedByteLength": 121
            },
            {
                "uri": "tables/codebook.bin",
                "byteLength": 3108,
                "sha256": digest('e')
            }
        ]);
        valid["sharedTables"] = serde_json::json!([{
            "entryCount": 4,
            "payload": {
                "codec": "myth-codebook-q16-v1",
                "coefficients": 1
            }
        }]);
        valid["pages"] = serde_json::json!([{
            "splatCount": 4,
            "payload": {
                "codec": "myth-codebook-q16-v1",
                "geometry": 0,
                "sharedTable": 0
            }
        }]);
        parse_gaussian_stream(serde_json::to_vec(&valid).unwrap().as_slice())
            .expect("native Page rANS may encode one Codebook-Q16 geometry Resource");

        let mut table_encoded = valid.clone();
        table_encoded["resources"][0] = serde_json::json!({
            "uri": "pages/codebook.bin",
            "byteLength": 121,
            "sha256": digest('d')
        });
        table_encoded["resources"][1] = serde_json::json!({
            "uri": "tables/codebook.rans",
            "byteLength": 100,
            "sha256": digest('e'),
            "encoding": "codebook-q16-page-rans-v1",
            "decodedByteLength": 3108
        });
        let error = parse_gaussian_stream(serde_json::to_vec(&table_encoded).unwrap().as_slice())
            .expect_err("native Page rANS must not bind a SharedTable");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/sharedTables/0/payload/coefficients");

        let mut packed_geometry: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        packed_geometry["resources"][0]["byteLength"] = serde_json::json!(80);
        packed_geometry["resources"][0]["encoding"] =
            serde_json::json!("codebook-q16-page-rans-v1");
        packed_geometry["resources"][0]["decodedByteLength"] = serde_json::json!(96);
        let error = parse_gaussian_stream(serde_json::to_vec(&packed_geometry).unwrap().as_slice())
            .expect_err("native Page rANS must not bind Packed geometry");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/payload/geometry");

        let mut indices: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        indices["resources"][1]["byteLength"] = serde_json::json!(8);
        indices["resources"][1]["encoding"] = serde_json::json!("codebook-q16-page-rans-v1");
        indices["resources"][1]["decodedByteLength"] = serde_json::json!(16);
        let error = parse_gaussian_stream(serde_json::to_vec(&indices).unwrap().as_slice())
            .expect_err("native Page rANS must not bind SH indices");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/payload/shAddressing/indices");
    }

    #[test]
    fn block_q16_manifest_enforces_exact_geometry_length_and_myth_table() {
        let mut document: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        document["pages"][0]["payload"]["codec"] = serde_json::json!("myth-block-position-q16-v1");

        let error = parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
            .expect_err("block-q16 has a schema-derived wire length");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/geometry");

        let q16_bytes =
            block_q16::gaussian_block_position_q16_page_bytes(4).expect("bounded Page length");
        document["resources"][0]["byteLength"] = serde_json::json!(q16_bytes);
        parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
            .expect("an exact block-q16 Page with a Myth SH table is valid");

        let codebook_table_bytes =
            codebook_q16::gaussian_codebook_q16_table_bytes(2, 1).expect("bounded table length");
        document["resources"][2]["byteLength"] = serde_json::json!(codebook_table_bytes);
        document["sharedTables"][0]["payload"] = serde_json::json!({
            "codec": "myth-codebook-q16-v1",
            "coefficients": 2
        });
        let error = parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
            .expect_err("block-q16 cannot address a codebook-q16 table");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/pages/0/payload/sharedTable");
    }

    #[test]
    fn adaptive_geometric_error_mode_is_explicit_and_consistent() {
        let canonical = shared_page_stream().to_json_pretty().unwrap();
        let mut invalid: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        invalid["representations"][0]["geometricError"] = serde_json::json!(0.25);
        let error = parse_gaussian_stream(serde_json::to_vec(&invalid).unwrap().as_slice())
            .expect_err("the finest Representation is its own zero-error reference");

        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/regions/0/representations/0");

        let mut mixed: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        mixed["representations"][1]["geometricError"] = serde_json::Value::Null;
        let error = parse_gaussian_stream(serde_json::to_vec(&mixed).unwrap().as_slice())
            .expect_err("an adaptive Region cannot mix authored and unknown errors");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/regions/0/representations/1");

        let mut fallback: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        fallback["representations"][0]
            .as_object_mut()
            .unwrap()
            .remove("geometricError");
        fallback["representations"][1]["geometricError"] = serde_json::Value::Null;
        let fallback =
            parse_gaussian_stream(serde_json::to_vec(&fallback).unwrap().as_slice()).unwrap();
        let canonical_fallback: serde_json::Value =
            serde_json::from_str(&fallback.to_json_pretty().unwrap()).unwrap();
        assert!(canonical_fallback["representations"][0]["geometricError"].is_null());
        assert!(canonical_fallback["representations"][1]["geometricError"].is_null());

        let mut authored_holes = canonical_fallback;
        authored_holes["representations"][0]["level"] = serde_json::json!(1);
        authored_holes["representations"][0]["splatCount"] = serde_json::json!(2);
        authored_holes["representations"][0]["spans"] = serde_json::json!([0]);
        authored_holes["representations"][1]["level"] = serde_json::json!(4);
        authored_holes["representations"][1]["splatCount"] = serde_json::json!(4);
        authored_holes["representations"][1]["spans"] = serde_json::json!([0, 1]);
        let authored_holes =
            parse_gaussian_stream(serde_json::to_vec(&authored_holes).unwrap().as_slice())
                .expect("unknown-error source LODs may contain level holes and local count growth");
        assert_eq!(authored_holes.representations()[0].level(), 1);
        assert_eq!(authored_holes.representations()[1].level(), 4);
    }

    #[test]
    fn sparse_source_authored_errors_use_dense_wire_levels() {
        let stream = parse_gaussian_stream(
            serde_json::to_vec(&sparse_source_authored_error_document())
                .unwrap()
                .as_slice(),
        )
        .expect("sparse source levels must be remapped to dense authored-error wire levels");

        assert_eq!(
            stream
                .representations()
                .iter()
                .map(GaussianRepresentation::level)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            stream
                .representations()
                .iter()
                .map(GaussianRepresentation::geometric_error)
                .collect::<Vec<_>>(),
            [Some(0.0), Some(0.5), Some(1.0)]
        );
    }

    #[test]
    fn authored_errors_still_reject_sparse_wire_levels() {
        let mut document = sparse_source_authored_error_document();
        document["representations"][1]["level"] = serde_json::json!(2);
        document["representations"][2]["level"] = serde_json::json!(4);

        let error = parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
            .expect_err("authored errors must not relax dense wire-level validation");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/regions/0/representations/1");
        assert!(error.message().contains("contiguous levels"));
    }

    #[test]
    fn parser_rejects_unknown_fields_and_structurally_invalid_ranges() {
        let canonical = shared_page_stream().to_json_pretty().unwrap();
        let mut unknown: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        unknown["pages"][0]["futureCodecHint"] = serde_json::json!(true);
        let error = parse_gaussian_stream(serde_json::to_vec(&unknown).unwrap().as_slice())
            .expect_err("unknown schema fields must fail closed");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidJson);

        let mut out_of_bounds: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        out_of_bounds["spans"][1]["firstSplat"] = serde_json::json!(4);
        let error = parse_gaussian_stream(serde_json::to_vec(&out_of_bounds).unwrap().as_slice())
            .expect_err("span ranges must be checked against their page");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/spans/1");

        let mut obsolete_version: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        obsolete_version["schemaVersion"] = serde_json::json!("0.5");
        let error =
            parse_gaussian_stream(serde_json::to_vec(&obsolete_version).unwrap().as_slice())
                .expect_err("unpublished intermediate versions must not become compatibility ABI");
        assert_eq!(error.code(), GaussianStreamErrorCode::UnsupportedVersion);

        let mut future_version: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        future_version["schemaVersion"] = serde_json::json!("1.0");
        let error = parse_gaussian_stream(serde_json::to_vec(&future_version).unwrap().as_slice())
            .expect_err("future versions must fail before schema interpretation");
        assert_eq!(error.code(), GaussianStreamErrorCode::UnsupportedVersion);

        let mut flat_page: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        flat_page["pages"][0] = serde_json::json!({
            "codec": "myth-packed-v1",
            "splatCount": 4,
            "geometry": 0,
            "shIndices": 1,
            "sharedTable": 0
        });
        let error = parse_gaussian_stream(serde_json::to_vec(&flat_page).unwrap().as_slice())
            .expect_err("the obsolete flat Page shape must fail closed");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidJson);

        let mut oversized_table: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        oversized_table["sharedTables"][0]["entryCount"] = serde_json::json!(u32::MAX);
        let error = parse_gaussian_stream(serde_json::to_vec(&oversized_table).unwrap().as_slice())
            .expect_err("cross-target table limits must fail before allocation");
        assert_eq!(error.code(), GaussianStreamErrorCode::LimitExceeded);
    }

    #[test]
    fn resource_uris_use_one_ascii_portability_contract() {
        let mut document: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        document["resources"][0]["uri"] = serde_json::json!("pages/café.bin");

        let error = parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
            .expect_err("wire Resource URIs must not depend on Unicode normalization or folding");
        assert_eq!(error.code(), GaussianStreamErrorCode::UnsafeUri);
        assert_eq!(error.pointer(), "/resources/0/uri");
    }

    #[test]
    fn mgs_wire_profile_is_khr_core_degree_and_color_space() {
        let profile =
            GaussianStreamProfile::new(3, GaussianStreamColorSpace::SrgbRec709Display).unwrap();
        assert_eq!(profile.sh_degree(), 3);
        assert_eq!(
            profile.color_space(),
            GaussianStreamColorSpace::SrgbRec709Display
        );
        let linear =
            GaussianStreamProfile::new(0, GaussianStreamColorSpace::LinRec709Display).unwrap();
        assert_eq!(
            linear.color_space(),
            GaussianStreamColorSpace::LinRec709Display
        );
        assert_eq!(gaussian_sh_f16_v1_record_bytes(3), Some(96));
        assert_eq!(gaussian_sh_f16_v1_record_bytes(4), None);
        assert_eq!(gaussian_sh_f16_v1_max_entries(3), Some(65_536));
        assert_eq!(gaussian_sh_f16_v1_max_entries(4), None);

        let error =
            GaussianStreamProfile::new(4, GaussianStreamColorSpace::SrgbRec709Display).unwrap_err();
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/profile/shDegree");

        let mut degree_four: serde_json::Value =
            serde_json::from_str(&shared_page_stream().to_json_pretty().unwrap()).unwrap();
        degree_four["profile"]["shDegree"] = serde_json::json!(4);
        let error = parse_gaussian_stream(serde_json::to_vec(&degree_four).unwrap().as_slice())
            .expect_err("core MGS 0.13 must reject degree-4 SH");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/profile/shDegree");

        let canonical = shared_page_stream().to_json_canonical().unwrap();
        assert!(
            canonical
                .contains("\"profile\":{\"shDegree\":1,\"colorSpace\":\"srgb_rec709_display\"}")
        );
        let mut obsolete: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        obsolete["profile"]["sourceBasis"] = serde_json::json!([1, 2, 3]);
        let error = parse_gaussian_stream(serde_json::to_vec(&obsolete).unwrap().as_slice())
            .expect_err("schema 0.13 must fail closed on the obsolete profile shape");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidJson);
    }

    #[test]
    fn filtering_extension_is_required_typed_and_canonical() {
        let filtering = GaussianFilteringExtension::new(GaussianFilteringMode::Mip, 0.075).unwrap();
        let stream = shared_page_stream()
            .with_gaussian_filtering(filtering)
            .unwrap();
        assert_eq!(stream.gaussian_filtering(), Some(filtering));
        assert_eq!(
            stream.extensions_used(),
            &[GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING.to_string()]
        );
        assert_eq!(stream.extensions_required(), stream.extensions_used());

        let canonical = stream.to_json_canonical().unwrap();
        assert!(canonical.contains(
            "\"extensionsUsed\":[\"MYTH_gaussian_filtering\"],\"extensionsRequired\":[\"MYTH_gaussian_filtering\"],\"extensions\":{\"MYTH_gaussian_filtering\":{\"lowPassVariance\":0.075,\"mode\":\"mip\"}}"
        ));
        let parsed = parse_gaussian_stream_canonical(canonical.as_bytes()).unwrap();
        assert_eq!(parsed.gaussian_filtering(), Some(filtering));

        for variance in [0.0, -0.0, -1.0, f32::INFINITY, f32::NAN] {
            GaussianFilteringExtension::new(GaussianFilteringMode::Dilation, variance)
                .expect_err("present filtering must have one strictly-positive finite encoding");
        }
    }

    #[test]
    fn extension_declarations_fail_closed_and_optional_unknowns_round_trip() {
        let mut registered_bypass = GaussianStreamExtensions::new();
        registered_bypass
            .insert_unknown(
                GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING.to_string(),
                serde_json::json!({"resources": [0]}),
            )
            .expect_err("registered payloads cannot bypass their typed schema");

        let mut missing_required = shared_page_stream();
        missing_required.extensions_used =
            vec![GAUSSIAN_STREAM_EXTENSION_MYTH_GAUSSIAN_FILTERING.to_string()];
        missing_required.extensions.insert_gaussian_filtering(
            GaussianFilteringExtension::new(GaussianFilteringMode::Dilation, 0.075).unwrap(),
        );
        let error = missing_required
            .validate()
            .expect_err("appearance-changing filtering must be required");
        assert_eq!(error.pointer(), "/extensionsRequired");

        let mut unknown_required = shared_page_stream();
        unknown_required.extensions_used = vec!["VENDOR_futureFeature".to_string()];
        unknown_required.extensions_required = unknown_required.extensions_used.clone();
        unknown_required
            .extensions
            .insert_unknown(
                "VENDOR_futureFeature".to_string(),
                serde_json::json!({"enabled": true}),
            )
            .unwrap();
        let error = unknown_required
            .validate()
            .expect_err("unknown required semantics cannot be ignored");
        assert_eq!(error.code(), GaussianStreamErrorCode::UnsupportedExtension);
        assert_eq!(error.pointer(), "/extensionsRequired/0");

        let mut optional = shared_page_stream();
        optional.extensions_used = vec!["VENDOR_futureFeature".to_string()];
        optional
            .extensions
            .insert_unknown(
                "VENDOR_futureFeature".to_string(),
                serde_json::json!({"z": {"second": 2, "first": 1}, "a": true}),
            )
            .unwrap();
        optional.validate().unwrap();
        let canonical = optional.to_json_canonical().unwrap();
        assert!(
            canonical
                .contains("\"VENDOR_futureFeature\":{\"a\":true,\"z\":{\"first\":1,\"second\":2}}")
        );
        parse_gaussian_stream_canonical(canonical.as_bytes()).unwrap();

        let noncanonical = canonical.replace(
            "{\"a\":true,\"z\":{\"first\":1,\"second\":2}}",
            "{\"z\":{\"second\":2,\"first\":1},\"a\":true}",
        );
        let error = parse_gaussian_stream_canonical(noncanonical.as_bytes())
            .expect_err("unknown Extension object order is part of canonical MGS bytes");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);

        let mut negative_zero: serde_json::Value =
            serde_json::from_str(&optional.to_json_pretty().unwrap()).unwrap();
        negative_zero["extensions"]["VENDOR_futureFeature"]["z"]["first"] = serde_json::json!(-0.0);
        let error = parse_gaussian_stream(&serde_json::to_vec(&negative_zero).unwrap())
            .expect_err("unknown Extension numbers must use canonical positive zero");
        assert_eq!(error.code(), GaussianStreamErrorCode::InvalidValue);

        let mut non_ascii = optional;
        non_ascii.extensions.0.insert(
            "VENDOR_futureFeature".to_string(),
            GaussianStreamExtensionPayload::Unknown(serde_json::json!({"label": "café"})),
        );
        non_ascii
            .validate()
            .expect_err("unknown Extension strings use the portable ASCII profile");

        let mut exact_depth_payload = serde_json::json!({"leaf": true});
        for _ in 1..GAUSSIAN_STREAM_MAX_EXTENSION_JSON_DEPTH {
            exact_depth_payload = serde_json::json!({"next": exact_depth_payload});
        }
        let mut exact_depth = shared_page_stream();
        exact_depth.extensions_used = vec!["VENDOR_deepPayload".to_string()];
        exact_depth
            .extensions
            .insert_unknown(
                "VENDOR_deepPayload".to_string(),
                exact_depth_payload.clone(),
            )
            .unwrap();
        exact_depth
            .validate()
            .expect("a scalar leaf inside exactly 32 nested containers is valid");

        let nested_payload = serde_json::json!({"next": exact_depth_payload});
        let mut too_deep = shared_page_stream();
        too_deep.extensions_used = vec!["VENDOR_deepPayload".to_string()];
        too_deep
            .extensions
            .insert_unknown("VENDOR_deepPayload".to_string(), nested_payload)
            .unwrap();
        let error = too_deep
            .validate()
            .expect_err("unknown Extension payload nesting is bounded");
        assert_eq!(error.code(), GaussianStreamErrorCode::LimitExceeded);
    }

    #[test]
    fn optional_extensions_participate_in_exact_resource_ownership() {
        let mut empty = shared_page_stream();
        empty.extensions_used = vec!["VENDOR_auxData".to_string()];
        empty
            .extensions
            .insert_unknown(
                "VENDOR_auxData".to_string(),
                serde_json::json!({"resources": []}),
            )
            .unwrap();
        let error = empty
            .validate()
            .expect_err("an empty Extension Resource list has no semantic content");
        assert_eq!(error.pointer(), "/extensions/VENDOR_auxData/resources");

        let mut stream = shared_page_stream();
        stream
            .resources
            .push(GaussianStreamResource::new("extensions/data.bin", 4, digest('d')).unwrap());
        stream.extensions_used = vec!["VENDOR_auxData".to_string()];
        stream
            .extensions
            .insert_unknown(
                "VENDOR_auxData".to_string(),
                serde_json::json!({"resources": [3], "purpose": "test"}),
            )
            .unwrap();
        stream
            .validate()
            .expect("an optional Extension may uniquely own an ordinary Resource");

        let mut specialized = shared_page_stream();
        specialized.resources.push(
            GaussianStreamResource::codebook_q16_page_rans_v1(
                "extensions/data.rans",
                3,
                digest('d'),
                4,
            )
            .unwrap(),
        );
        specialized.extensions_used = vec!["VENDOR_auxData".to_string()];
        specialized
            .extensions
            .insert_unknown(
                "VENDOR_auxData".to_string(),
                serde_json::json!({"resources": [3]}),
            )
            .unwrap();
        let error = specialized
            .validate()
            .expect_err("specialized rANS Resources cannot be Extension-owned");
        assert_eq!(error.code(), GaussianStreamErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/extensions/VENDOR_auxData/resources/0");

        stream.extensions.0.insert(
            "VENDOR_auxData".to_string(),
            GaussianStreamExtensionPayload::Unknown(
                serde_json::json!({"resources": [0], "purpose": "test"}),
            ),
        );
        let error = stream
            .validate()
            .expect_err("a Page and Extension cannot own the same Resource");
        assert_eq!(error.code(), GaussianStreamErrorCode::DuplicateId);
        assert_eq!(error.pointer(), "/pages/0/payload/geometry");
    }

    #[test]
    fn manifest_zero_has_one_canonical_encoding() {
        let canonical = shared_page_stream().to_json_pretty().unwrap();
        for (pointer, mutate) in [
            (
                "/bounds",
                (|document: &mut serde_json::Value| {
                    document["bounds"]["min"][0] = serde_json::json!(-0.0);
                }) as fn(&mut serde_json::Value),
            ),
            (
                "/representations/0/geometricError",
                |document: &mut serde_json::Value| {
                    document["representations"][0]["geometricError"] = serde_json::json!(-0.0);
                },
            ),
        ] {
            let mut document: serde_json::Value = serde_json::from_str(&canonical).unwrap();
            mutate(&mut document);
            let error = parse_gaussian_stream(serde_json::to_vec(&document).unwrap().as_slice())
                .expect_err("Manifest binary32 zero must have one wire encoding");
            assert_eq!(error.code(), GaussianStreamErrorCode::InvalidValue);
            assert_eq!(error.pointer(), pointer);
        }

        let bounds = GaussianStreamBounds::new([-0.0; 3], [-0.0; 3]).unwrap();
        assert_eq!(bounds.min().map(f32::to_bits), [0; 3]);
        assert_eq!(bounds.max().map(f32::to_bits), [0; 3]);
        let representation = GaussianRepresentation::new(
            0,
            Some(-0.0),
            bounds,
            1,
            vec![GaussianStreamSpanId::new(0)],
        );
        assert_eq!(
            representation.geometric_error().unwrap().to_bits(),
            0,
            "authoring constructors must canonicalize before serialization"
        );
    }

    #[test]
    fn packed_binding_golden_round_trip_and_tamper_rejection() {
        let stream = shared_page_stream();
        let layout = GaussianStreamPackedLayout::plan(&stream).unwrap();
        let header_bytes = layout.header().to_bytes();
        let binding_bytes = layout.binding_table_bytes();
        // These literals pin the little-endian ABI independently of the parser.
        let expected_header = [
            77, 89, 84, 72, 77, 71, 83, 0, 1, 0, 64, 0, 32, 0, 64, 0, 0, 0, 0, 0, 3, 0, 0, 0, 64,
            0, 0, 0, 0, 0, 0, 0, 67, 5, 0, 0, 0, 0, 0, 0, 192, 5, 0, 0, 0, 0, 0, 0, 48, 7, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let expected_bindings = [
            0, 0, 0, 0, 0, 0, 0, 0, 64, 6, 0, 0, 0, 0, 0, 0, 96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 192, 6, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 48, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(header_bytes, expected_header);
        assert_eq!(binding_bytes, expected_bindings);

        let parsed_header = parse_gaussian_stream_packed_header(&header_bytes).unwrap();
        let parsed = parse_gaussian_stream_packed_layout(
            parsed_header,
            &binding_bytes,
            &stream,
            layout.header().file_length(),
        )
        .unwrap();
        assert_eq!(layout, parsed);
        let (packed_stream, packed_layout) = parse_gaussian_stream_packed_index(
            &header_bytes,
            stream.to_json_canonical().unwrap().as_bytes(),
            &binding_bytes,
            layout.header().file_length(),
        )
        .unwrap();
        assert_eq!(packed_stream, stream);
        assert_eq!(packed_layout, layout);
        assert!(
            parsed
                .bindings()
                .iter()
                .all(|binding| binding.offset() % 64 == 0)
        );
        let error = parse_gaussian_stream_packed_index(
            &header_bytes,
            stream.to_json_pretty().unwrap().as_bytes(),
            &binding_bytes,
            layout.header().file_length(),
        )
        .expect_err("human-readable pretty JSON is not a canonical packed manifest");
        assert_eq!(
            error.code(),
            GaussianStreamPackedErrorCode::ManifestMismatch
        );

        let mut duplicate_id = binding_bytes.clone();
        duplicate_id[32..36].copy_from_slice(&0_u32.to_le_bytes());
        let error = parse_gaussian_stream_packed_layout(
            parsed_header,
            &duplicate_id,
            &stream,
            layout.header().file_length(),
        )
        .expect_err("resource IDs must map one-to-one");
        assert_eq!(error.code(), GaussianStreamPackedErrorCode::InvalidBinding);

        let mut unaligned = binding_bytes;
        unaligned[8..16].copy_from_slice(&65_u64.to_le_bytes());
        let error = parse_gaussian_stream_packed_layout(
            parsed_header,
            &unaligned,
            &stream,
            layout.header().file_length(),
        )
        .expect_err("payload offsets must be aligned and outside metadata");
        assert!(matches!(
            error.code(),
            GaussianStreamPackedErrorCode::InvalidBinding | GaussianStreamPackedErrorCode::Bounds
        ));

        let mut overlap = layout.binding_table_bytes();
        overlap[72..80].copy_from_slice(&1_728_u64.to_le_bytes());
        let error = parse_gaussian_stream_packed_layout(
            parsed_header,
            &overlap,
            &stream,
            layout.header().file_length(),
        )
        .expect_err("payload bindings must not overlap");
        assert_eq!(error.code(), GaussianStreamPackedErrorCode::Overlap);

        let mut sparse_header_bytes = header_bytes;
        let sparse_length = layout.header().file_length() + 64;
        sparse_header_bytes[48..56].copy_from_slice(&sparse_length.to_le_bytes());
        let sparse_header = parse_gaussian_stream_packed_header(&sparse_header_bytes).unwrap();
        let mut sparse_bindings = layout.binding_table_bytes();
        sparse_bindings[40..48]
            .copy_from_slice(&(layout.bindings()[1].offset() + 64).to_le_bytes());
        sparse_bindings[72..80]
            .copy_from_slice(&(layout.bindings()[2].offset() + 64).to_le_bytes());
        let error = parse_gaussian_stream_packed_layout(
            sparse_header,
            &sparse_bindings,
            &stream,
            sparse_length,
        )
        .expect_err("canonical packed streams must not contain sparse aligned gaps");
        assert_eq!(error.code(), GaussianStreamPackedErrorCode::InvalidBinding);
    }
}
