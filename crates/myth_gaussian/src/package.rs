//! Experimental logical package schema for Gaussian experiences.
//!
//! This module deliberately contains no filesystem, renderer, scene, or asset
//! server types. It describes how independently loadable resources form one
//! Gaussian experience; physical Gaussian encodings and streaming transports
//! remain separate concerns.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

use crate::stream::GAUSSIAN_STREAM_SCHEMA_VERSION;

/// Identifies a Myth Gaussian package document.
pub const GAUSSIAN_PACKAGE_KIND: &str = "myth.gaussian-package";
/// Exact experimental Package schema accepted and emitted by this crate.
///
/// Package compatibility is current-only before the format is frozen. Schema
/// Package `0.15` remains readable for its legacy companion contract. The
/// unpublished `0.16` generation, schema `0.14`, and every earlier generation
/// must be repackaged rather than routed through a runtime compatibility
/// reader.
pub const GAUSSIAN_PACKAGE_SCHEMA_VERSION: &str = "0.17";
/// Previous Package schema retained as a read-compatible legacy generation.
///
/// Schema `0.15` remains valid only with its original PlayCanvas collision
/// companion formats. New documents and every MCS companion require `0.17`.
pub const GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION: &str = "0.15";
/// Recommended suffix while the package schema remains experimental.
pub const GAUSSIAN_PACKAGE_FILE_SUFFIX: &str = ".myth-gaussian.json";
/// Identifies the runtime-to-authoring camera-view handoff document.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND: &str = "myth.gaussian-package-view-handoff";
/// Exact camera-view handoff generation supported by this crate.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION: &str = "0.2";
/// Recommended suffix for a camera-view handoff document.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_FILE_SUFFIX: &str = ".myth-gaussian-view.json";
/// Domain profile of the resolved visual build key.
pub const GAUSSIAN_VISUAL_BUILD_KEY_PROFILE: &str = "myth.gaussian-visual-build-identity.v0.4";
/// Domain profile of the resolved Package publication key.
pub const GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE: &str = "myth.gaussian-package-build-identity.v0.7";
const GAUSSIAN_VISUAL_BUILD_IDENTITY_SCHEMA_VERSION: &str = "0.4";
const GAUSSIAN_PACKAGE_BUILD_IDENTITY_SCHEMA_VERSION: &str = "0.7";
const GAUSSIAN_VISUAL_BUILD_IDENTITY_KIND: &str = "myth.gaussian-visual-build-identity";
const GAUSSIAN_PACKAGE_BUILD_IDENTITY_KIND: &str = "myth.gaussian-package-build-identity";
const GAUSSIAN_VISUAL_BUILD_KEY_DOMAIN: &[u8] = b"myth.gaussian-visual-build-identity.v0.4\0";
const GAUSSIAN_PACKAGE_BUILD_KEY_DOMAIN: &[u8] = b"myth.gaussian-package-build-identity.v0.7\0";
/// Maximum accepted package document size on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;
/// Exact authored-locale grammar shared by portable Package consumers.
pub const GAUSSIAN_PORTABLE_LOCALE_PROFILE: &str = "myth.portable-locale-v1";
/// Maximum encoded length of one portable authored-locale tag.
pub const GAUSSIAN_PORTABLE_LOCALE_MAX_BYTES: usize = 35;
/// Maximum number of locales in one Package, including the authored default.
pub const GAUSSIAN_PACKAGE_MAX_LOCALES: usize = 16;
/// Maximum accepted camera-view handoff size on every supported target.
///
/// A handoff contains only Package view state, one captured view, and two
/// digests. Sharing the Package document limit therefore comfortably covers
/// the maximum legal 256 active views, including their maximum labels, while
/// retaining one public JSON-document budget for Package authoring data.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_MAX_DOCUMENT_BYTES: usize =
    GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES;
/// Maximum number of package resources on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_RESOURCES: usize = 1_024;
/// Maximum number of authored views on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_VIEWS: usize = 256;
/// Maximum number of portable static WebP media descriptors.
pub const GAUSSIAN_PACKAGE_MAX_MEDIA: usize = 512;
/// Maximum aggregate encoded bytes referenced by portable media descriptors.
pub const GAUSSIAN_PACKAGE_MAX_MEDIA_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum encoded bytes for one generic portable image.
pub const GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum width or height for one generic portable image.
pub const GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION: u32 = 2_048;
/// Maximum decoded pixels for one generic portable image.
pub const GAUSSIAN_PACKAGE_MAX_MEDIA_PIXELS: u64 = 4_194_304;
/// Exact width required of a View thumbnail.
pub const GAUSSIAN_PACKAGE_THUMBNAIL_WIDTH: u32 = 512;
/// Exact height required of a View thumbnail.
pub const GAUSSIAN_PACKAGE_THUMBNAIL_HEIGHT: u32 = 288;
/// Maximum encoded bytes for one View thumbnail.
pub const GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES: u64 = 256 * 1024;
/// Maximum number of package-space explanatory markers.
pub const GAUSSIAN_PACKAGE_MAX_MARKERS: usize = 512;
/// Maximum number of structured content blocks on one marker.
pub const GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS: usize = 64;
/// Maximum number of plain-text items in one marker list block.
pub const GAUSSIAN_PACKAGE_MAX_MARKER_LIST_ITEMS: usize = 64;
/// Maximum number of tours in one Package.
pub const GAUSSIAN_PACKAGE_MAX_TOURS: usize = 64;
/// Maximum number of ordered stops in one tour.
pub const GAUSSIAN_PACKAGE_MAX_TOUR_STOPS: usize = 1_024;
/// Minimum authored dwell time for one Tour stop.
pub const GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS: u32 = 1_000;
/// Maximum authored dwell time for one Tour stop.
pub const GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS: u32 = 60_000;
/// Maximum number of typed runtime companions on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_COMPANIONS: usize = 1;
/// Maximum number of legal or attribution attachments on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_ATTACHMENTS: usize = 256;
const MAX_ID_BYTES: usize = 128;
const MAX_URI_BYTES: usize = 4_096;
const MAX_LABEL_BYTES: usize = 256;
const MAX_MARKER_TEXT_BYTES: usize = 4_096;
const MAX_MARKER_ALT_TEXT_BYTES: usize = 1_024;
const MAX_MARKER_LINK_HREF_BYTES: usize = 4_096;
const QUATERNION_UNIT_TOLERANCE: f32 = 1.0e-3;

/// Stable category for a package parse or validation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianPackageErrorCode {
    InvalidJson,
    LimitExceeded,
    UnsupportedKind,
    UnsupportedVersion,
    InvalidValue,
    UnsafeUri,
    DuplicateId,
    MissingReference,
    FormatMismatch,
}

impl GaussianPackageErrorCode {
    /// Stable machine-readable spelling used by authoring tools.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidJson => "invalid-json",
            Self::LimitExceeded => "limit-exceeded",
            Self::UnsupportedKind => "unsupported-kind",
            Self::UnsupportedVersion => "unsupported-version",
            Self::InvalidValue => "invalid-value",
            Self::UnsafeUri => "unsafe-uri",
            Self::DuplicateId => "duplicate-id",
            Self::MissingReference => "missing-reference",
            Self::FormatMismatch => "format-mismatch",
        }
    }
}

/// One structured, fail-closed package diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianPackageError {
    code: GaussianPackageErrorCode,
    pointer: String,
    message: String,
}

impl GaussianPackageError {
    fn new(
        code: GaussianPackageErrorCode,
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
    pub const fn code(&self) -> GaussianPackageErrorCode {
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

impl fmt::Display for GaussianPackageError {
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

impl Error for GaussianPackageError {}

/// Canonical authored-content locale in the `myth.portable-locale-v1` grammar.
///
/// The grammar is intentionally smaller than general BCP 47 so every native
/// and browser consumer can validate and resolve the same byte sequence
/// without platform locale services or alias rewriting.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GaussianPortableLocale(String);

impl GaussianPortableLocale {
    /// Parses one already-canonical portable locale tag.
    pub fn parse(value: impl Into<String>) -> Result<Self, GaussianPackageError> {
        let value = value.into();
        validate_portable_locale(&value, "/locale")?;
        Ok(Self(value))
    }

    /// Exact canonical tag spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Deterministic resolution candidates from exact tag through parents.
    ///
    /// The authored default is Package-specific and is therefore appended by
    /// [`GaussianPackage::resolve_localization`], not by this method.
    #[must_use]
    pub fn fallback_chain(&self) -> Vec<Self> {
        portable_locale_fallback_chain(&self.0)
            .into_iter()
            .map(Self)
            .collect()
    }
}

impl fmt::Display for GaussianPortableLocale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for GaussianPortableLocale {
    type Err = GaussianPackageError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl Serialize for GaussianPortableLocale {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for GaussianPortableLocale {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(value).map_err(de::Error::custom)
    }
}

/// Physical family selected explicitly for the primary visual content.
///
/// The URI supplies a package-local logical path and transport binding, but
/// never selects a decoder. Its spelling is checked merely to catch authoring
/// mistakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianContentFormat {
    #[serde(rename = "ply")]
    Ply,
    #[serde(rename = "npz")]
    Npz,
    #[serde(rename = "spz-v4")]
    SpzV4,
    #[serde(rename = "playcanvas-sog-v2-bundled")]
    PlayCanvasSogV2Bundled,
    #[serde(rename = "playcanvas-sog-v2-unbundled")]
    PlayCanvasSogV2Unbundled,
    #[serde(rename = "playcanvas-streamed-sog-v1")]
    PlayCanvasStreamedSogV1,
    /// Current Myth Gaussian Stream manifest with immutable package-local resources.
    #[serde(rename = "myth-gaussian-stream-v0.13-loose")]
    MythGaussianStreamV013Loose,
    /// Current Myth Gaussian Stream packed container with range-addressable resources.
    #[serde(rename = "myth-gaussian-stream-v0.13-packed")]
    MythGaussianStreamV013Packed,
}

impl GaussianContentFormat {
    const ENTRY_FORMATS: [Self; 8] = [
        Self::Ply,
        Self::Npz,
        Self::SpzV4,
        Self::PlayCanvasSogV2Bundled,
        Self::PlayCanvasSogV2Unbundled,
        Self::PlayCanvasStreamedSogV1,
        Self::MythGaussianStreamV013Loose,
        Self::MythGaussianStreamV013Packed,
    ];

    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ply => "ply",
            Self::Npz => "npz",
            Self::SpzV4 => "spz-v4",
            Self::PlayCanvasSogV2Bundled => "playcanvas-sog-v2-bundled",
            Self::PlayCanvasSogV2Unbundled => "playcanvas-sog-v2-unbundled",
            Self::PlayCanvasStreamedSogV1 => "playcanvas-streamed-sog-v1",
            Self::MythGaussianStreamV013Loose => "myth-gaussian-stream-v0.13-loose",
            Self::MythGaussianStreamV013Packed => "myth-gaussian-stream-v0.13-packed",
        }
    }

    /// MGS schema generation carried by this typed package format.
    #[must_use]
    pub const fn myth_gaussian_stream_schema_version(self) -> Option<&'static str> {
        match self {
            Self::MythGaussianStreamV013Loose | Self::MythGaussianStreamV013Packed => {
                Some(GAUSSIAN_STREAM_SCHEMA_VERSION)
            }
            _ => None,
        }
    }

    /// Whether this format belongs to any supported MGS schema and transport.
    #[must_use]
    pub const fn is_myth_gaussian_stream(self) -> bool {
        self.myth_gaussian_stream_schema_version().is_some()
    }

    /// Whether this format names a loose MGS manifest.
    #[must_use]
    pub const fn is_myth_gaussian_stream_loose(self) -> bool {
        matches!(self, Self::MythGaussianStreamV013Loose)
    }

    /// Whether this format names a packed, range-addressable MGS container.
    #[must_use]
    pub const fn is_myth_gaussian_stream_packed(self) -> bool {
        matches!(self, Self::MythGaussianStreamV013Packed)
    }

    /// Whether a portable entry URI has the conventional spelling for this
    /// explicitly selected format.
    ///
    /// This checks only the entry name. It neither inspects bytes nor replaces
    /// decoder validation.
    #[must_use]
    pub fn matches_entry_uri(self, uri: &str) -> bool {
        let filename = uri.rsplit('/').next().unwrap_or(uri);
        match self {
            Self::Ply => extension_is(filename, "ply"),
            Self::Npz => extension_is(filename, "npz"),
            Self::SpzV4 => extension_is(filename, "spz"),
            Self::PlayCanvasSogV2Bundled => extension_is(filename, "sog"),
            Self::PlayCanvasSogV2Unbundled => filename == "meta.json",
            Self::PlayCanvasStreamedSogV1 => filename == "lod-meta.json",
            Self::MythGaussianStreamV013Loose => filename.ends_with(".myth-gaussian-stream.json"),
            Self::MythGaussianStreamV013Packed => extension_is(filename, "mgs"),
        }
    }

    /// Infers an authoring hint from a conventional entry URI.
    ///
    /// The result must still be recorded as an explicit format in Package,
    /// recipe, and provenance documents and verified by the corresponding
    /// decoder. Unknown or non-standard names return `None`.
    #[must_use]
    pub fn infer_from_entry_uri(uri: &str) -> Option<Self> {
        Self::ENTRY_FORMATS
            .into_iter()
            .find(|format| format.matches_entry_uri(uri))
    }
}

impl fmt::Display for GaussianContentFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for GaussianContentFormat {
    type Err = GaussianPackageError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ply" => Ok(Self::Ply),
            "npz" => Ok(Self::Npz),
            "spz-v4" => Ok(Self::SpzV4),
            "playcanvas-sog-v2-bundled" => Ok(Self::PlayCanvasSogV2Bundled),
            "playcanvas-sog-v2-unbundled" => Ok(Self::PlayCanvasSogV2Unbundled),
            "playcanvas-streamed-sog-v1" => Ok(Self::PlayCanvasStreamedSogV1),
            "myth-gaussian-stream-v0.13-loose" => Ok(Self::MythGaussianStreamV013Loose),
            "myth-gaussian-stream-v0.13-packed" => Ok(Self::MythGaussianStreamV013Packed),
            _ => Err(GaussianPackageError::new(
                GaussianPackageErrorCode::InvalidValue,
                "/content/format",
                format!("unsupported Gaussian content format '{value}'"),
            )),
        }
    }
}

/// Resolved coordinate declaration required of an SPZ v4 package entry.
///
/// Package authors record whether the source carries a concrete Adobe
/// coordinate-system tag or is an untagged source using one of the two
/// supported producer conventions. Runtime loaders verify this declaration
/// against the source before decoding it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianSpzFrame {
    #[serde(rename = "tagged")]
    Tagged,
    #[serde(rename = "rub")]
    Rub,
    #[serde(rename = "rdf")]
    Rdf,
}

/// Explicit compatibility policy for non-formal Streamed SOG assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianStreamedSogCompatibility {
    /// Accept official pre-release manifests and legacy bundled environments.
    #[serde(rename = "playcanvas-compat")]
    PlayCanvasCompat,
}

/// Decoder policies which affect the interpretation of source bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageDecoderOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spz_frame: Option<GaussianSpzFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    streamed_sog_compatibility: Option<GaussianStreamedSogCompatibility>,
}

impl GaussianPackageDecoderOptions {
    /// Records the coordinate declaration required of an SPZ v4 entry.
    #[must_use]
    pub const fn spz(frame: GaussianSpzFrame) -> Self {
        Self {
            spz_frame: Some(frame),
            streamed_sog_compatibility: None,
        }
    }

    /// Explicitly enables a non-formal Streamed SOG compatibility policy.
    #[must_use]
    pub const fn streamed_sog(compatibility: GaussianStreamedSogCompatibility) -> Self {
        Self {
            spz_frame: None,
            streamed_sog_compatibility: Some(compatibility),
        }
    }

    /// Returns the required SPZ coordinate declaration, if present.
    #[must_use]
    pub const fn spz_frame(&self) -> Option<GaussianSpzFrame> {
        self.spz_frame
    }

    /// Returns the explicit Streamed SOG compatibility policy, if any.
    #[must_use]
    pub const fn streamed_sog_compatibility(&self) -> Option<GaussianStreamedSogCompatibility> {
        self.streamed_sog_compatibility
    }
}

/// A decoder-canonical transform into package-local coordinates.
///
/// Rotation uses an `[x, y, z, w]` quaternion. Scale must be positive on every
/// axis so package-local handedness remains stable across visual companions.
/// The transform is `p_package = translation + rotation * (scale * p_decoder)`.
/// Package-local space is right-handed with +Y up.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageTransform {
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
}

impl GaussianPackageTransform {
    /// Creates and validates a package-space transform.
    pub fn new(
        translation: [f32; 3],
        rotation: [f32; 4],
        scale: [f32; 3],
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            translation,
            rotation,
            scale,
        };
        value.validate("/content/resourceToPackage")?;
        Ok(value)
    }

    #[must_use]
    pub const fn translation(self) -> [f32; 3] {
        self.translation
    }

    #[must_use]
    pub const fn rotation(self) -> [f32; 4] {
        self.rotation
    }

    #[must_use]
    pub const fn scale(self) -> [f32; 3] {
        self.scale
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_finite_vector(&self.translation, &format!("{pointer}/translation"))?;
        validate_unit_quaternion(self.rotation, &format!("{pointer}/rotation"))?;
        validate_finite_vector(&self.scale, &format!("{pointer}/scale"))?;
        if self.scale.iter().any(|component| *component <= 0.0) {
            return invalid(
                format!("{pointer}/scale"),
                "scale components must all be greater than zero",
            );
        }
        Ok(())
    }
}

impl Default for GaussianPackageTransform {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

/// One immutable resource in the package resource catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageResource {
    id: String,
    uri: String,
    byte_length: u64,
    sha256: String,
}

impl GaussianPackageResource {
    /// Creates a resource with mandatory byte-length and SHA-256 integrity.
    pub fn new(
        id: impl Into<String>,
        uri: impl Into<String>,
        byte_length: u64,
        sha256: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            uri: uri.into(),
            byte_length,
            sha256: sha256.into(),
        };
        value.validate("/resources/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn uri(&self) -> &str {
        &self.uri
    }

    #[must_use]
    pub const fn byte_length(&self) -> u64 {
        self.byte_length
    }

    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_relative_uri(&self.uri, &format!("{pointer}/uri"))?;
        if self.byte_length == 0 {
            return invalid(
                format!("{pointer}/byteLength"),
                "resource byteLength must be greater than zero",
            );
        }
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return invalid(
                format!("{pointer}/sha256"),
                "sha256 must contain exactly 64 lowercase hexadecimal characters",
            );
        }
        Ok(())
    }
}

/// The package's primary visual content and import contract.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageContent {
    entry: String,
    format: GaussianContentFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoder_options: Option<GaussianPackageDecoderOptions>,
    /// Authenticates the range-addressable packed index. The digest covers,
    /// in order, the fixed header, canonical manifest, and binding table.
    /// Payload resources are then authenticated by the signed manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    packed_index_digest: Option<GaussianPackageDigest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resource_to_package: Option<GaussianPackageTransform>,
}

impl GaussianPackageContent {
    /// Creates content without format-specific decoder options.
    pub fn new(
        entry: impl Into<String>,
        format: GaussianContentFormat,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            entry: entry.into(),
            format,
            decoder_options: None,
            packed_index_digest: None,
            resource_to_package: None,
        };
        value.validate("/content")?;
        Ok(value)
    }

    /// Creates SPZ v4 content with an explicit, runtime-verified coordinate
    /// declaration.
    pub fn spz(
        entry: impl Into<String>,
        frame: GaussianSpzFrame,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            entry: entry.into(),
            format: GaussianContentFormat::SpzV4,
            decoder_options: Some(GaussianPackageDecoderOptions::spz(frame)),
            packed_index_digest: None,
            resource_to_package: None,
        };
        value.validate("/content")?;
        Ok(value)
    }

    /// Creates Streamed SOG content with an explicit non-formal compatibility
    /// policy. Use [`Self::new`] for strict formal-v1 content.
    pub fn streamed_sog_compatible(
        entry: impl Into<String>,
        compatibility: GaussianStreamedSogCompatibility,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            entry: entry.into(),
            format: GaussianContentFormat::PlayCanvasStreamedSogV1,
            decoder_options: Some(GaussianPackageDecoderOptions::streamed_sog(compatibility)),
            packed_index_digest: None,
            resource_to_package: None,
        };
        value.validate("/content")?;
        Ok(value)
    }

    /// Creates a range-addressable Myth Gaussian Stream content binding.
    ///
    /// The index digest authenticates the three manifest-first index ranges,
    /// allowing large payload resources to retain demand-driven HTTP Range
    /// behavior without hashing the complete container before first render.
    pub fn myth_gaussian_stream_packed(
        entry: impl Into<String>,
        packed_index_digest: GaussianPackageDigest,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            entry: entry.into(),
            format: GaussianContentFormat::MythGaussianStreamV013Packed,
            decoder_options: None,
            packed_index_digest: Some(packed_index_digest),
            resource_to_package: None,
        };
        value.validate("/content")?;
        Ok(value)
    }

    #[must_use]
    pub fn entry(&self) -> &str {
        &self.entry
    }

    #[must_use]
    pub const fn format(&self) -> GaussianContentFormat {
        self.format
    }

    #[must_use]
    pub const fn decoder_options(&self) -> Option<&GaussianPackageDecoderOptions> {
        self.decoder_options.as_ref()
    }

    /// Digest authenticating a packed MGS header, manifest, and binding table.
    #[must_use]
    pub const fn packed_index_digest(&self) -> Option<&GaussianPackageDigest> {
        self.packed_index_digest.as_ref()
    }

    #[must_use]
    pub const fn resource_to_package(&self) -> GaussianPackageTransform {
        match self.resource_to_package {
            Some(value) => value,
            None => GaussianPackageTransform {
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            },
        }
    }

    /// Replaces the optional package-space transform.
    pub fn set_resource_to_package(
        &mut self,
        transform: Option<GaussianPackageTransform>,
    ) -> Result<(), GaussianPackageError> {
        if let Some(transform) = transform {
            transform.validate("/content/resourceToPackage")?;
            self.resource_to_package = Some(transform);
        } else {
            self.resource_to_package = None;
        }
        Ok(())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.entry, &format!("{pointer}/entry"))?;
        match self.format {
            GaussianContentFormat::SpzV4
                if self.decoder_options.as_ref().is_some_and(|options| {
                    options.spz_frame().is_some() && options.streamed_sog_compatibility().is_none()
                }) => {}
            GaussianContentFormat::SpzV4 => {
                return invalid(
                    format!("{pointer}/decoderOptions/spzFrame"),
                    "SPZ v4 content requires an explicit coordinate declaration",
                );
            }
            GaussianContentFormat::PlayCanvasStreamedSogV1
                if self.decoder_options.is_none()
                    || self.decoder_options.as_ref().is_some_and(|options| {
                        options.spz_frame().is_none()
                            && options.streamed_sog_compatibility().is_some()
                    }) => {}
            GaussianContentFormat::PlayCanvasStreamedSogV1 => {
                return invalid(
                    format!("{pointer}/decoderOptions"),
                    "Streamed SOG decoderOptions must contain only an explicit compatibility policy",
                );
            }
            format
                if format.is_myth_gaussian_stream_packed()
                    && self.decoder_options.is_none()
                    && self.packed_index_digest.as_ref().is_some_and(|digest| {
                        digest.algorithm() == GaussianPackageDigestAlgorithm::Sha256
                    }) =>
            {
                self.packed_index_digest
                    .as_ref()
                    .expect("guard requires a packed index digest")
                    .validate(&format!("{pointer}/packedIndexDigest"))?;
            }
            format if format.is_myth_gaussian_stream_packed() => {
                return invalid(
                    format!("{pointer}/packedIndexDigest"),
                    "packed Myth Gaussian Stream content requires a SHA-256 index digest and no decoderOptions",
                );
            }
            _ if self.decoder_options.is_none() => {}
            _ => {
                return invalid(
                    format!("{pointer}/decoderOptions"),
                    "decoderOptions are not defined for this content format",
                );
            }
        }
        if !self.format.is_myth_gaussian_stream_packed() && self.packed_index_digest.is_some() {
            return invalid(
                format!("{pointer}/packedIndexDigest"),
                "packedIndexDigest is defined only for packed Myth Gaussian Stream content",
            );
        }
        if let Some(transform) = self.resource_to_package {
            transform.validate(&format!("{pointer}/resourceToPackage"))?;
        }
        Ok(())
    }
}

/// Runtime role of one independently loadable package companion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageCompanionKind {
    /// Sparse collision data consumed by navigation and character queries.
    #[serde(rename = "collision")]
    Collision,
}

impl GaussianPackageCompanionKind {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Collision => "collision",
        }
    }
}

/// Closed set of physical companion formats understood by schema `0.17`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageCompanionFormat {
    /// PlayCanvas voxel 1.1 JSON descriptor with a sibling binary resource.
    #[serde(rename = "playcanvas-voxel-json")]
    PlayCanvasVoxelJson,
    /// Self-contained PlayCanvas voxel 1.1 ZIP archive.
    #[serde(rename = "playcanvas-voxel-zip")]
    PlayCanvasVoxelZip,
    /// Range-addressable Myth Collision Stream Packed 0.1 resource.
    #[serde(rename = "myth-collision-stream-v0.1-packed")]
    MythCollisionStreamV01Packed,
}

impl GaussianPackageCompanionFormat {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlayCanvasVoxelJson => "playcanvas-voxel-json",
            Self::PlayCanvasVoxelZip => "playcanvas-voxel-zip",
            Self::MythCollisionStreamV01Packed => "myth-collision-stream-v0.1-packed",
        }
    }

    fn accepts_resource_uri(self, uri: &str) -> bool {
        let filename = uri.rsplit('/').next().unwrap_or(uri);
        match self {
            Self::PlayCanvasVoxelJson => filename.to_ascii_lowercase().ends_with(".voxel.json"),
            Self::PlayCanvasVoxelZip => filename.to_ascii_lowercase().ends_with(".voxel.zip"),
            Self::MythCollisionStreamV01Packed => filename.to_ascii_lowercase().ends_with(".mcs"),
        }
    }
}

/// One typed runtime companion bound into package-local coordinates.
///
/// The resource reference and transform are both explicit. In particular,
/// collision import adapters are not inferred from the primary visual format.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageCompanion {
    kind: GaussianPackageCompanionKind,
    format: GaussianPackageCompanionFormat,
    resource: String,
    resource_to_package: GaussianPackageTransform,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    packed_index_digest: Option<GaussianPackageDigest>,
}

impl GaussianPackageCompanion {
    /// Creates one validated typed companion.
    pub fn new(
        kind: GaussianPackageCompanionKind,
        format: GaussianPackageCompanionFormat,
        resource: impl Into<String>,
        resource_to_package: GaussianPackageTransform,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            kind,
            format,
            resource: resource.into(),
            resource_to_package,
            packed_index_digest: None,
        };
        value.validate("/companions/0")?;
        Ok(value)
    }

    /// Creates a PlayCanvas voxel collision companion.
    pub fn collision(
        resource: impl Into<String>,
        format: GaussianPackageCompanionFormat,
        resource_to_package: GaussianPackageTransform,
    ) -> Result<Self, GaussianPackageError> {
        Self::new(
            GaussianPackageCompanionKind::Collision,
            format,
            resource,
            resource_to_package,
        )
    }

    /// Creates a Packed MCS 0.1 collision companion.
    ///
    /// `index_digest` authenticates exactly the Header + Metadata + Root
    /// Index bootstrap. Every Directory Shard and Page is then authenticated
    /// through that closure, allowing the runtime to publish a bounded index
    /// without downloading the complete companion.
    pub fn myth_collision_stream_v01_packed(
        resource: impl Into<String>,
        packed_index_digest: GaussianPackageDigest,
        resource_to_package: GaussianPackageTransform,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            kind: GaussianPackageCompanionKind::Collision,
            format: GaussianPackageCompanionFormat::MythCollisionStreamV01Packed,
            resource: resource.into(),
            resource_to_package,
            packed_index_digest: Some(packed_index_digest),
        };
        value.validate("/companions/0")?;
        Ok(value)
    }

    #[must_use]
    pub const fn kind(&self) -> GaussianPackageCompanionKind {
        self.kind
    }

    #[must_use]
    pub const fn format(&self) -> GaussianPackageCompanionFormat {
        self.format
    }

    #[must_use]
    pub fn resource(&self) -> &str {
        &self.resource
    }

    #[must_use]
    pub const fn resource_to_package(&self) -> GaussianPackageTransform {
        self.resource_to_package
    }

    /// Trusted bootstrap digest required by formats with independently
    /// authenticated range closures.
    #[must_use]
    pub const fn packed_index_digest(&self) -> Option<&GaussianPackageDigest> {
        self.packed_index_digest.as_ref()
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.resource, &format!("{pointer}/resource"))?;
        let compatible = matches!(
            (self.kind, self.format),
            (
                GaussianPackageCompanionKind::Collision,
                GaussianPackageCompanionFormat::PlayCanvasVoxelJson
                    | GaussianPackageCompanionFormat::PlayCanvasVoxelZip
                    | GaussianPackageCompanionFormat::MythCollisionStreamV01Packed
            )
        );
        if !compatible {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::FormatMismatch,
                format!("{pointer}/format"),
                format!(
                    "format '{}' is not defined for companion kind '{}'",
                    self.format.as_str(),
                    self.kind.as_str()
                ),
            ));
        }
        match (self.format, self.packed_index_digest.as_ref()) {
            (GaussianPackageCompanionFormat::MythCollisionStreamV01Packed, Some(digest)) => {
                digest.validate(&format!("{pointer}/packedIndexDigest"))?;
            }
            (GaussianPackageCompanionFormat::MythCollisionStreamV01Packed, None) => {
                return invalid(
                    format!("{pointer}/packedIndexDigest"),
                    "Packed MCS companions require an authenticated bootstrap index digest",
                );
            }
            (_, Some(_)) => {
                return invalid(
                    format!("{pointer}/packedIndexDigest"),
                    "packedIndexDigest is defined only for Packed MCS companions",
                );
            }
            (_, None) => {}
        }
        self.resource_to_package
            .validate(&format!("{pointer}/resourceToPackage"))
    }
}

/// Non-runtime document role for one immutable package attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageAttachmentKind {
    /// License terms governing some or all package resources.
    #[serde(rename = "license")]
    License,
    /// Human- or machine-readable author/source attribution.
    #[serde(rename = "attribution")]
    Attribution,
}

impl GaussianPackageAttachmentKind {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::License => "license",
            Self::Attribution => "attribution",
        }
    }
}

/// One legal or attribution attachment referenced through the resource catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageAttachment {
    kind: GaussianPackageAttachmentKind,
    resource: String,
}

impl GaussianPackageAttachment {
    /// Creates one validated attachment reference.
    pub fn new(
        kind: GaussianPackageAttachmentKind,
        resource: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            kind,
            resource: resource.into(),
        };
        value.validate("/attachments/0")?;
        Ok(value)
    }

    #[must_use]
    pub const fn kind(&self) -> GaussianPackageAttachmentKind {
        self.kind
    }

    #[must_use]
    pub fn resource(&self) -> &str {
        &self.resource
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.resource, &format!("{pointer}/resource"))
    }
}

/// Closed media type admitted for portable Package guide imagery.
///
/// Image bytes remain immutable resources in the Package closure. The schema
/// records decoded dimensions so a runtime can reserve layout without eagerly
/// fetching or decoding the image; publishers must independently inspect the
/// exact resource bytes before authoring this descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageMediaType {
    #[serde(rename = "image/webp")]
    ImageWebp,
}

impl GaussianPackageMediaType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ImageWebp => "image/webp",
        }
    }
}

/// One portable static-image descriptor bound to an immutable resource.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageMedia {
    id: String,
    media_type: GaussianPackageMediaType,
    width: u32,
    height: u32,
    resource: String,
}

impl GaussianPackageMedia {
    /// Creates a validated static WebP descriptor.
    pub fn image_webp(
        id: impl Into<String>,
        width: u32,
        height: u32,
        resource: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            media_type: GaussianPackageMediaType::ImageWebp,
            width,
            height,
            resource: resource.into(),
        };
        value.validate("/media/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub const fn media_type(&self) -> GaussianPackageMediaType {
        self.media_type
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub fn resource(&self) -> &str {
        &self.resource
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_id(&self.resource, &format!("{pointer}/resource"))?;
        if self.width == 0
            || self.height == 0
            || self.width > GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION
            || self.height > GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION
            || u64::from(self.width) * u64::from(self.height) > GAUSSIAN_PACKAGE_MAX_MEDIA_PIXELS
        {
            return invalid(
                format!("{pointer}/width"),
                format!(
                    "image dimensions must be positive, at most \
                     {GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION} on either side, and at most \
                     {GAUSSIAN_PACKAGE_MAX_MEDIA_PIXELS} decoded pixels"
                ),
            );
        }
        Ok(())
    }
}

/// Projection stored in an authored package view.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum GaussianPackageProjection {
    #[serde(rename = "perspective")]
    Perspective {
        #[serde(rename = "verticalFovDegrees")]
        vertical_fov_degrees: f32,
    },
    #[serde(rename = "orthographic")]
    Orthographic {
        #[serde(rename = "verticalHalfSize")]
        vertical_half_size: f32,
    },
}

impl GaussianPackageProjection {
    pub fn perspective(vertical_fov_degrees: f32) -> Result<Self, GaussianPackageError> {
        let value = Self::Perspective {
            vertical_fov_degrees,
        };
        value.validate("/views/0/projection")?;
        Ok(value)
    }

    pub fn orthographic(vertical_half_size: f32) -> Result<Self, GaussianPackageError> {
        let value = Self::Orthographic { vertical_half_size };
        value.validate("/views/0/projection")?;
        Ok(value)
    }

    fn validate(self, pointer: &str) -> Result<(), GaussianPackageError> {
        match self {
            Self::Perspective {
                vertical_fov_degrees,
            } if vertical_fov_degrees.is_finite()
                && (1.0..179.0).contains(&vertical_fov_degrees) =>
            {
                Ok(())
            }
            Self::Perspective { .. } => invalid(
                format!("{pointer}/verticalFovDegrees"),
                "vertical FOV must be finite and strictly between 1 and 179 degrees",
            ),
            Self::Orthographic { vertical_half_size }
                if vertical_half_size.is_finite() && vertical_half_size > 0.0 =>
            {
                Ok(())
            }
            Self::Orthographic { .. } => invalid(
                format!("{pointer}/verticalHalfSize"),
                "orthographic vertical half-size must be finite and greater than zero",
            ),
        }
    }
}

/// One package-local authored view hint.
///
/// Rotation is an `[x, y, z, w]` quaternion. `focus` is optional interaction
/// metadata on the camera's forward ray and does not replace the exact camera
/// orientation. Camera-local +X is right, +Y is up, and -Z is forward. Rotation
/// maps camera-local vectors into package-local space:
/// `v_package = rotation * v_camera`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageView {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thumbnail: Option<String>,
    position: [f32; 3],
    rotation: [f32; 4],
    projection: GaussianPackageProjection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus: Option<[f32; 3]>,
}

impl GaussianPackageView {
    pub fn new(
        id: impl Into<String>,
        position: [f32; 3],
        rotation: [f32; 4],
        projection: GaussianPackageProjection,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label: None,
            thumbnail: None,
            position,
            rotation,
            projection,
            focus: None,
        };
        value.validate("/views/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Portable media id used by the public View filmstrip, if authored.
    #[must_use]
    pub fn thumbnail_id(&self) -> Option<&str> {
        self.thumbnail.as_deref()
    }

    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        self.position
    }

    #[must_use]
    pub const fn rotation(&self) -> [f32; 4] {
        self.rotation
    }

    #[must_use]
    pub const fn projection(&self) -> GaussianPackageProjection {
        self.projection
    }

    #[must_use]
    pub const fn focus(&self) -> Option<[f32; 3]> {
        self.focus
    }

    pub fn set_label(&mut self, label: Option<String>) -> Result<(), GaussianPackageError> {
        validate_optional_label(label.as_deref(), "/views/0/label")?;
        self.label = label;
        Ok(())
    }

    /// Replaces the optional portable thumbnail-media reference.
    pub fn set_thumbnail(&mut self, thumbnail: Option<String>) -> Result<(), GaussianPackageError> {
        if let Some(thumbnail) = thumbnail.as_deref() {
            validate_id(thumbnail, "/views/0/thumbnail")?;
        }
        self.thumbnail = thumbnail;
        Ok(())
    }

    pub fn set_focus(&mut self, focus: Option<[f32; 3]>) -> Result<(), GaussianPackageError> {
        if let Some(focus) = focus {
            validate_view_focus(self.position, self.rotation, focus, "/views/0/focus")?;
        }
        self.focus = focus;
        Ok(())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))?;
        if let Some(thumbnail) = self.thumbnail.as_deref() {
            validate_id(thumbnail, &format!("{pointer}/thumbnail"))?;
        }
        validate_finite_vector(&self.position, &format!("{pointer}/position"))?;
        validate_unit_quaternion(self.rotation, &format!("{pointer}/rotation"))?;
        self.projection.validate(&format!("{pointer}/projection"))?;
        if let Some(focus) = self.focus {
            validate_view_focus(
                self.position,
                self.rotation,
                focus,
                &format!("{pointer}/focus"),
            )?;
        }
        Ok(())
    }
}

/// Presentation style of one marker list block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageMarkerListStyle {
    #[serde(rename = "unordered")]
    Unordered,
    #[serde(rename = "ordered")]
    Ordered,
}

/// One bounded, renderer-independent block of explanatory marker content.
///
/// Text is always plain text. The closed shape deliberately has no raw HTML,
/// script, iframe, SVG, remote image URL, or arbitrary embed variant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum GaussianPackageMarkerContent {
    #[serde(rename = "paragraph")]
    Paragraph { text: String },
    #[serde(rename = "list")]
    List {
        style: GaussianPackageMarkerListStyle,
        items: Vec<String>,
    },
    #[serde(rename = "link")]
    Link { label: String, href: String },
    #[serde(rename = "image")]
    Image { media: String, alt: String },
}

impl GaussianPackageMarkerContent {
    pub fn paragraph(text: impl Into<String>) -> Result<Self, GaussianPackageError> {
        let value = Self::Paragraph { text: text.into() };
        value.validate("/markers/0/content/0")?;
        Ok(value)
    }

    pub fn list(
        style: GaussianPackageMarkerListStyle,
        items: Vec<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self::List { style, items };
        value.validate("/markers/0/content/0")?;
        Ok(value)
    }

    pub fn link(
        label: impl Into<String>,
        href: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self::Link {
            label: label.into(),
            href: href.into(),
        };
        value.validate("/markers/0/content/0")?;
        Ok(value)
    }

    pub fn image(
        media: impl Into<String>,
        alt: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self::Image {
            media: media.into(),
            alt: alt.into(),
        };
        value.validate("/markers/0/content/0")?;
        Ok(value)
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        match self {
            Self::Paragraph { text } => {
                validate_text(text, &format!("{pointer}/text"), MAX_MARKER_TEXT_BYTES)
            }
            Self::List { items, .. } => {
                if items.is_empty() || items.len() > GAUSSIAN_PACKAGE_MAX_MARKER_LIST_ITEMS {
                    return Err(GaussianPackageError::new(
                        GaussianPackageErrorCode::LimitExceeded,
                        format!("{pointer}/items"),
                        format!(
                            "marker list must contain 1..={GAUSSIAN_PACKAGE_MAX_MARKER_LIST_ITEMS} items"
                        ),
                    ));
                }
                for (index, item) in items.iter().enumerate() {
                    validate_text(
                        item,
                        &format!("{pointer}/items/{index}"),
                        MAX_MARKER_TEXT_BYTES,
                    )?;
                }
                Ok(())
            }
            Self::Link { label, href } => {
                validate_text(label, &format!("{pointer}/label"), MAX_MARKER_TEXT_BYTES)?;
                validate_https_href(href, &format!("{pointer}/href"))
            }
            Self::Image { media, alt } => {
                validate_id(media, &format!("{pointer}/media"))?;
                validate_text(alt, &format!("{pointer}/alt"), MAX_MARKER_ALT_TEXT_BYTES)
            }
        }
    }
}

/// One Package-space annotation whose reveal camera references an authored
/// View rather than duplicating camera state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageMarker {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    anchor: [f32; 3],
    view: String,
    content: Vec<GaussianPackageMarkerContent>,
}

impl GaussianPackageMarker {
    pub fn new(
        id: impl Into<String>,
        anchor: [f32; 3],
        view: impl Into<String>,
        content: Vec<GaussianPackageMarkerContent>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label: None,
            anchor,
            view: view.into(),
            content,
        };
        value.validate("/markers/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    #[must_use]
    pub const fn anchor(&self) -> [f32; 3] {
        self.anchor
    }

    #[must_use]
    pub fn view_id(&self) -> &str {
        &self.view
    }

    #[must_use]
    pub fn content(&self) -> &[GaussianPackageMarkerContent] {
        &self.content
    }

    pub fn set_label(&mut self, label: Option<String>) -> Result<(), GaussianPackageError> {
        validate_optional_label(label.as_deref(), "/markers/0/label")?;
        self.label = label;
        Ok(())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))?;
        validate_finite_vector(&self.anchor, &format!("{pointer}/anchor"))?;
        validate_id(&self.view, &format!("{pointer}/view"))?;
        if self.content.is_empty() || self.content.len() > GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                format!("{pointer}/content"),
                format!(
                    "marker content must contain 1..={GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS} blocks"
                ),
            ));
        }
        for (index, block) in self.content.iter().enumerate() {
            block.validate(&format!("{pointer}/content/{index}"))?;
        }
        Ok(())
    }
}

/// Closed repeat policy for one authored Tour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageTourRepeat {
    #[serde(rename = "none")]
    None,
    #[serde(rename = "loop")]
    Loop,
}

impl GaussianPackageTourRepeat {
    /// Stable Package spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Loop => "loop",
        }
    }
}

/// Closed camera-settlement policy for one authored Tour stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageTourTransition {
    #[serde(rename = "smooth")]
    Smooth,
    #[serde(rename = "instant")]
    Instant,
}

impl GaussianPackageTourTransition {
    /// Stable Package spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::Instant => "instant",
        }
    }
}

/// One ordered Tour stop. Repeated targets are legal so a narrative can
/// intentionally revisit a composition or annotation. Pacing and transition
/// intent are required on every stop rather than inferred by a Viewer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum GaussianPackageTourStop {
    #[serde(rename = "view")]
    View {
        view: String,
        #[serde(rename = "dwellMilliseconds")]
        dwell_milliseconds: u32,
        transition: GaussianPackageTourTransition,
    },
    #[serde(rename = "marker")]
    Marker {
        marker: String,
        #[serde(rename = "dwellMilliseconds")]
        dwell_milliseconds: u32,
        transition: GaussianPackageTourTransition,
    },
}

impl GaussianPackageTourStop {
    pub fn view(
        view: impl Into<String>,
        dwell_milliseconds: u32,
        transition: GaussianPackageTourTransition,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self::View {
            view: view.into(),
            dwell_milliseconds,
            transition,
        };
        value.validate("/tours/0/stops/0")?;
        Ok(value)
    }

    pub fn marker(
        marker: impl Into<String>,
        dwell_milliseconds: u32,
        transition: GaussianPackageTourTransition,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self::Marker {
            marker: marker.into(),
            dwell_milliseconds,
            transition,
        };
        value.validate("/tours/0/stops/0")?;
        Ok(value)
    }

    /// Authored time spent at this settled stop before automatic advancement.
    #[must_use]
    pub const fn dwell_milliseconds(&self) -> u32 {
        match self {
            Self::View {
                dwell_milliseconds, ..
            }
            | Self::Marker {
                dwell_milliseconds, ..
            } => *dwell_milliseconds,
        }
    }

    /// Authored camera-settlement policy for entering this stop.
    #[must_use]
    pub const fn transition(&self) -> GaussianPackageTourTransition {
        match self {
            Self::View { transition, .. } | Self::Marker { transition, .. } => *transition,
        }
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        match self {
            Self::View {
                view,
                dwell_milliseconds,
                ..
            } => {
                validate_id(view, &format!("{pointer}/view"))?;
                validate_tour_dwell_milliseconds(*dwell_milliseconds, pointer)
            }
            Self::Marker {
                marker,
                dwell_milliseconds,
                ..
            } => {
                validate_id(marker, &format!("{pointer}/marker"))?;
                validate_tour_dwell_milliseconds(*dwell_milliseconds, pointer)
            }
        }
    }
}

fn validate_tour_dwell_milliseconds(
    dwell_milliseconds: u32,
    pointer: &str,
) -> Result<(), GaussianPackageError> {
    if !(GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS
        ..=GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS)
        .contains(&dwell_milliseconds)
    {
        return invalid(
            format!("{pointer}/dwellMilliseconds"),
            format!(
                "Tour stop dwellMilliseconds must be in \
                 {GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS}..=\
                 {GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS}"
            ),
        );
    }
    Ok(())
}

/// One named ordered guided traversal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageTour {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    repeat: GaussianPackageTourRepeat,
    stops: Vec<GaussianPackageTourStop>,
}

impl GaussianPackageTour {
    pub fn new(
        id: impl Into<String>,
        repeat: GaussianPackageTourRepeat,
        stops: Vec<GaussianPackageTourStop>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label: None,
            repeat,
            stops,
        };
        value.validate("/tours/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Authored terminal repeat policy.
    #[must_use]
    pub const fn repeat(&self) -> GaussianPackageTourRepeat {
        self.repeat
    }

    #[must_use]
    pub fn stops(&self) -> &[GaussianPackageTourStop] {
        &self.stops
    }

    pub fn set_label(&mut self, label: Option<String>) -> Result<(), GaussianPackageError> {
        validate_optional_label(label.as_deref(), "/tours/0/label")?;
        self.label = label;
        Ok(())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))?;
        if self.stops.is_empty() || self.stops.len() > GAUSSIAN_PACKAGE_MAX_TOUR_STOPS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                format!("{pointer}/stops"),
                format!("tour must contain 1..={GAUSSIAN_PACKAGE_MAX_TOUR_STOPS} ordered stops"),
            ));
        }
        for (index, stop) in self.stops.iter().enumerate() {
            stop.validate(&format!("{pointer}/stops/{index}"))?;
        }
        Ok(())
    }
}

/// Complete localized overlay for one language-neutral authored View.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageLocalizedView {
    id: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    label: Option<String>,
}

impl GaussianPackageLocalizedView {
    pub fn new(id: impl Into<String>, label: Option<String>) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label,
        };
        value.validate("/localizations/0/views/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))
    }
}

/// Complete localized label and content replacement for one Marker.
///
/// Anchor and reveal-View state remain authoritative on the base Marker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageLocalizedMarker {
    id: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    label: Option<String>,
    content: Vec<GaussianPackageMarkerContent>,
}

impl GaussianPackageLocalizedMarker {
    pub fn new(
        id: impl Into<String>,
        label: Option<String>,
        content: Vec<GaussianPackageMarkerContent>,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label,
            content,
        };
        value.validate("/localizations/0/markers/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    #[must_use]
    pub fn content(&self) -> &[GaussianPackageMarkerContent] {
        &self.content
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))?;
        if self.content.is_empty() || self.content.len() > GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                format!("{pointer}/content"),
                format!(
                    "localized marker content must contain 1..={GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS} blocks"
                ),
            ));
        }
        for (index, block) in self.content.iter().enumerate() {
            block.validate(&format!("{pointer}/content/{index}"))?;
        }
        Ok(())
    }
}

/// Complete localized overlay for one language-neutral authored Tour.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageLocalizedTour {
    id: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    label: Option<String>,
}

impl GaussianPackageLocalizedTour {
    pub fn new(id: impl Into<String>, label: Option<String>) -> Result<Self, GaussianPackageError> {
        let value = Self {
            id: id.into(),
            label,
        };
        value.validate("/localizations/0/tours/0")?;
        Ok(value)
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.id, &format!("{pointer}/id"))?;
        validate_optional_label(self.label.as_deref(), &format!("{pointer}/label"))
    }
}

/// One complete non-default localized Guide overlay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageLocalization {
    locale: GaussianPortableLocale,
    views: Vec<GaussianPackageLocalizedView>,
    markers: Vec<GaussianPackageLocalizedMarker>,
    tours: Vec<GaussianPackageLocalizedTour>,
}

impl GaussianPackageLocalization {
    pub fn new(
        locale: GaussianPortableLocale,
        views: Vec<GaussianPackageLocalizedView>,
        markers: Vec<GaussianPackageLocalizedMarker>,
        tours: Vec<GaussianPackageLocalizedTour>,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            locale,
            views,
            markers,
            tours,
        };
        value.validate_and_canonicalize("/localizations/0")?;
        Ok(value)
    }

    #[must_use]
    pub const fn locale(&self) -> &GaussianPortableLocale {
        &self.locale
    }

    #[must_use]
    pub fn views(&self) -> &[GaussianPackageLocalizedView] {
        &self.views
    }

    #[must_use]
    pub fn markers(&self) -> &[GaussianPackageLocalizedMarker] {
        &self.markers
    }

    #[must_use]
    pub fn tours(&self) -> &[GaussianPackageLocalizedTour] {
        &self.tours
    }

    fn validate_and_canonicalize(&mut self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_portable_locale(self.locale.as_str(), &format!("{pointer}/locale"))?;
        validate_localized_ids(
            &mut self.views,
            GAUSSIAN_PACKAGE_MAX_VIEWS,
            &format!("{pointer}/views"),
            |value| value.id(),
            GaussianPackageLocalizedView::validate,
        )?;
        validate_localized_ids(
            &mut self.markers,
            GAUSSIAN_PACKAGE_MAX_MARKERS,
            &format!("{pointer}/markers"),
            |value| value.id(),
            GaussianPackageLocalizedMarker::validate,
        )?;
        validate_localized_ids(
            &mut self.tours,
            GAUSSIAN_PACKAGE_MAX_TOURS,
            &format!("{pointer}/tours"),
            |value| value.id(),
            GaussianPackageLocalizedTour::validate,
        )?;
        Ok(())
    }
}

/// One resolved localized View paired with its language-neutral camera state.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPackageResolvedView<'a> {
    view: &'a GaussianPackageView,
    label: Option<&'a str>,
}

impl<'a> GaussianPackageResolvedView<'a> {
    #[must_use]
    pub const fn view(self) -> &'a GaussianPackageView {
        self.view
    }

    #[must_use]
    pub const fn label(self) -> Option<&'a str> {
        self.label
    }
}

/// One resolved localized Marker paired with its language-neutral placement.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPackageResolvedMarker<'a> {
    marker: &'a GaussianPackageMarker,
    label: Option<&'a str>,
    content: &'a [GaussianPackageMarkerContent],
}

impl<'a> GaussianPackageResolvedMarker<'a> {
    #[must_use]
    pub const fn marker(self) -> &'a GaussianPackageMarker {
        self.marker
    }

    #[must_use]
    pub const fn label(self) -> Option<&'a str> {
        self.label
    }

    #[must_use]
    pub const fn content(self) -> &'a [GaussianPackageMarkerContent] {
        self.content
    }
}

/// One resolved localized Tour label paired with its language-neutral stops.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPackageResolvedTour<'a> {
    tour: &'a GaussianPackageTour,
    label: Option<&'a str>,
}

impl<'a> GaussianPackageResolvedTour<'a> {
    #[must_use]
    pub const fn tour(self) -> &'a GaussianPackageTour {
        self.tour
    }

    #[must_use]
    pub const fn label(self) -> Option<&'a str> {
        self.label
    }
}

/// Cryptographic algorithm accepted for deterministic build provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageDigestAlgorithm {
    #[serde(rename = "sha256")]
    Sha256,
}

impl GaussianPackageDigestAlgorithm {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
        }
    }
}

/// One strong content digest used to identify an immutable recipe or input.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageDigest {
    algorithm: GaussianPackageDigestAlgorithm,
    value: String,
}

impl GaussianPackageDigest {
    /// Creates a validated SHA-256 digest.
    pub fn sha256(value: impl Into<String>) -> Result<Self, GaussianPackageError> {
        let value = Self {
            algorithm: GaussianPackageDigestAlgorithm::Sha256,
            value: value.into(),
        };
        value.validate("/digest")?;
        Ok(value)
    }

    #[must_use]
    pub const fn algorithm(&self) -> GaussianPackageDigestAlgorithm {
        self.algorithm
    }

    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_sha256(&self.value, &format!("{pointer}/value"))
    }
}

fn validate_sha256(value: &str, pointer: &str) -> Result<(), GaussianPackageError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return invalid(
            pointer,
            "digest must contain exactly 64 lowercase hexadecimal characters",
        );
    }
    Ok(())
}

fn build_key_sha256(value_domain: &[u8], canonical_json: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut hasher = Sha256::new();
    hasher.update(value_domain);
    hasher.update(canonical_json);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(64);
    for byte in digest {
        write!(&mut output, "{byte:02x}").expect("writing hexadecimal to String cannot fail");
    }
    output
}

/// Typed, self-validating locator for a visual build identity.
///
/// The tuple hash can be recomputed from this value, but proving the recipe,
/// generator implementation, or source bytes still requires the external
/// authoring evidence identified by its components.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianVisualBuildKey {
    profile: String,
    sha256: String,
    recipe_sha256: String,
    source_catalog_sha256: String,
    generator_contract_sha256: String,
}

impl GaussianVisualBuildKey {
    pub fn new(
        recipe_sha256: impl Into<String>,
        source_catalog_sha256: impl Into<String>,
        generator_contract_sha256: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            profile: GAUSSIAN_VISUAL_BUILD_KEY_PROFILE.to_string(),
            sha256: String::new(),
            recipe_sha256: recipe_sha256.into(),
            source_catalog_sha256: source_catalog_sha256.into(),
            generator_contract_sha256: generator_contract_sha256.into(),
        };
        value.sha256 = value.recompute_sha256();
        value.validate("/visualBuildKey")?;
        Ok(value)
    }

    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    #[must_use]
    pub fn recipe_sha256(&self) -> &str {
        &self.recipe_sha256
    }

    #[must_use]
    pub fn source_catalog_sha256(&self) -> &str {
        &self.source_catalog_sha256
    }

    #[must_use]
    pub fn generator_contract_sha256(&self) -> &str {
        &self.generator_contract_sha256
    }

    fn recompute_sha256(&self) -> String {
        // This is the authoring crate's lexicographically keyed canonical JSON
        // byte sequence, written explicitly so serde_json feature unification
        // (notably `preserve_order`) cannot alter a published identity.
        let canonical = format!(
            concat!(
                "{{\"generatorContractSha256\":\"{generator_contract_sha256}\",",
                "\"kind\":\"{visual_identity_kind}\",",
                "\"recipeSha256\":\"{recipe_sha256}\",",
                "\"schemaVersion\":\"{schema_version}\",",
                "\"sourceCatalogSha256\":\"{source_catalog_sha256}\"}}"
            ),
            generator_contract_sha256 = self.generator_contract_sha256,
            recipe_sha256 = self.recipe_sha256,
            source_catalog_sha256 = self.source_catalog_sha256,
            visual_identity_kind = GAUSSIAN_VISUAL_BUILD_IDENTITY_KIND,
            schema_version = GAUSSIAN_VISUAL_BUILD_IDENTITY_SCHEMA_VERSION,
        );
        build_key_sha256(GAUSSIAN_VISUAL_BUILD_KEY_DOMAIN, canonical.as_bytes())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        if self.profile != GAUSSIAN_VISUAL_BUILD_KEY_PROFILE {
            return invalid(
                format!("{pointer}/profile"),
                format!(
                    "visual build-key profile must be the current \
                     '{GAUSSIAN_VISUAL_BUILD_KEY_PROFILE}'"
                ),
            );
        }
        validate_sha256(&self.sha256, &format!("{pointer}/sha256"))?;
        validate_sha256(&self.recipe_sha256, &format!("{pointer}/recipeSha256"))?;
        validate_sha256(
            &self.source_catalog_sha256,
            &format!("{pointer}/sourceCatalogSha256"),
        )?;
        validate_sha256(
            &self.generator_contract_sha256,
            &format!("{pointer}/generatorContractSha256"),
        )?;
        if self.sha256 != self.recompute_sha256() {
            return invalid(
                format!("{pointer}/sha256"),
                "visual build-key digest does not match its identity components",
            );
        }
        Ok(())
    }
}

/// Typed, self-validating locator for a pre-publication Package identity.
///
/// The key binds the Package recipe projection, visual build key, and
/// publisher evidence. Final manifest bytes are deliberately not part of this
/// preimage, so serializing the key cannot form a self-reference cycle. The
/// recipe and publisher evidence remain external and must be retained to prove
/// complete reproducibility.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageBuildKey {
    profile: String,
    sha256: String,
    package_recipe_sha256: String,
    visual_build_key_sha256: String,
    publisher_provenance_sha256: String,
    publisher_contract_sha256: String,
}

impl GaussianPackageBuildKey {
    pub fn new(
        package_recipe_sha256: impl Into<String>,
        visual_build_key_sha256: impl Into<String>,
        publisher_provenance_sha256: impl Into<String>,
        publisher_contract_sha256: impl Into<String>,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            profile: GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE.to_string(),
            sha256: String::new(),
            package_recipe_sha256: package_recipe_sha256.into(),
            visual_build_key_sha256: visual_build_key_sha256.into(),
            publisher_provenance_sha256: publisher_provenance_sha256.into(),
            publisher_contract_sha256: publisher_contract_sha256.into(),
        };
        value.sha256 = value.recompute_sha256();
        value.validate("/packageBuildKey")?;
        Ok(value)
    }

    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    #[must_use]
    pub fn package_recipe_sha256(&self) -> &str {
        &self.package_recipe_sha256
    }

    #[must_use]
    pub fn visual_build_key_sha256(&self) -> &str {
        &self.visual_build_key_sha256
    }

    #[must_use]
    pub fn publisher_provenance_sha256(&self) -> &str {
        &self.publisher_provenance_sha256
    }

    #[must_use]
    pub fn publisher_contract_sha256(&self) -> &str {
        &self.publisher_contract_sha256
    }

    fn recompute_sha256(&self) -> String {
        let canonical = format!(
            concat!(
                "{{\"kind\":\"{package_identity_kind}\",",
                "\"packageRecipeSha256\":\"{package_recipe_sha256}\",",
                "\"publisherContractSha256\":\"{publisher_contract_sha256}\",",
                "\"publisherProvenanceSha256\":\"{publisher_provenance_sha256}\",",
                "\"schemaVersion\":\"{schema_version}\",",
                "\"visualBuildKeySha256\":\"{visual_build_key_sha256}\"}}"
            ),
            package_recipe_sha256 = self.package_recipe_sha256,
            publisher_contract_sha256 = self.publisher_contract_sha256,
            publisher_provenance_sha256 = self.publisher_provenance_sha256,
            visual_build_key_sha256 = self.visual_build_key_sha256,
            package_identity_kind = GAUSSIAN_PACKAGE_BUILD_IDENTITY_KIND,
            schema_version = GAUSSIAN_PACKAGE_BUILD_IDENTITY_SCHEMA_VERSION,
        );
        build_key_sha256(GAUSSIAN_PACKAGE_BUILD_KEY_DOMAIN, canonical.as_bytes())
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        if self.profile != GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE {
            return invalid(
                format!("{pointer}/profile"),
                format!(
                    "Package build-key profile must be the current \
                     '{GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE}'"
                ),
            );
        }
        validate_sha256(&self.sha256, &format!("{pointer}/sha256"))?;
        validate_sha256(
            &self.package_recipe_sha256,
            &format!("{pointer}/packageRecipeSha256"),
        )?;
        validate_sha256(
            &self.visual_build_key_sha256,
            &format!("{pointer}/visualBuildKeySha256"),
        )?;
        validate_sha256(
            &self.publisher_provenance_sha256,
            &format!("{pointer}/publisherProvenanceSha256"),
        )?;
        validate_sha256(
            &self.publisher_contract_sha256,
            &format!("{pointer}/publisherContractSha256"),
        )?;
        if self.sha256 != self.recompute_sha256() {
            return invalid(
                format!("{pointer}/sha256"),
                "Package build-key digest does not match its identity components",
            );
        }
        Ok(())
    }
}

/// Role-labelled build-identity locators, including locators for external
/// publisher evidence. Unauthenticated display metadata, timestamps,
/// machine-local paths, and unlabelled input digests are intentionally absent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageProvenance {
    visual_build_key: GaussianVisualBuildKey,
    package_build_key: GaussianPackageBuildKey,
}

impl GaussianPackageProvenance {
    pub fn new(
        visual_build_key: GaussianVisualBuildKey,
        package_build_key: GaussianPackageBuildKey,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            visual_build_key,
            package_build_key,
        };
        value.validate("/provenance")?;
        Ok(value)
    }

    #[must_use]
    pub const fn visual_build_key(&self) -> &GaussianVisualBuildKey {
        &self.visual_build_key
    }

    #[must_use]
    pub const fn package_build_key(&self) -> &GaussianPackageBuildKey {
        &self.package_build_key
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        self.visual_build_key
            .validate(&format!("{pointer}/visualBuildKey"))?;
        self.package_build_key
            .validate(&format!("{pointer}/packageBuildKey"))?;
        if self.package_build_key.visual_build_key_sha256 != self.visual_build_key.sha256 {
            return invalid(
                format!("{pointer}/packageBuildKey/visualBuildKeySha256"),
                "Package build key does not reference provenance.visualBuildKey",
            );
        }
        Ok(())
    }

    fn validate_and_canonicalize(&mut self, pointer: &str) -> Result<(), GaussianPackageError> {
        self.validate(pointer)
    }
}

/// Validated experimental Gaussian package document.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackage {
    kind: String,
    schema_version: String,
    resources: Vec<GaussianPackageResource>,
    content: GaussianPackageContent,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    companions: Vec<GaussianPackageCompanion>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<GaussianPackageAttachment>,
    media: Vec<GaussianPackageMedia>,
    default_locale: GaussianPortableLocale,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_view: Option<String>,
    listed_views: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    views: Vec<GaussianPackageView>,
    markers: Vec<GaussianPackageMarker>,
    tours: Vec<GaussianPackageTour>,
    localizations: Vec<GaussianPackageLocalization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<GaussianPackageProvenance>,
}

/// One Package Guide resolved to exactly one authored locale.
///
/// Resolved values borrow their Package, retain language-neutral structure,
/// and never perform per-field fallback within a declared localization.
#[derive(Clone, Debug)]
pub struct GaussianPackageResolvedLocalization<'a> {
    package: &'a GaussianPackage,
    requested_locale: GaussianPortableLocale,
    resolved_locale: &'a GaussianPortableLocale,
    localization: Option<&'a GaussianPackageLocalization>,
}

impl<'a> GaussianPackageResolvedLocalization<'a> {
    #[must_use]
    pub const fn requested_locale(&self) -> &GaussianPortableLocale {
        &self.requested_locale
    }

    #[must_use]
    pub const fn resolved_locale(&self) -> &'a GaussianPortableLocale {
        self.resolved_locale
    }

    #[must_use]
    pub const fn is_default_locale(&self) -> bool {
        self.localization.is_none()
    }

    #[must_use]
    pub fn view(&self, id: &str) -> Option<GaussianPackageResolvedView<'a>> {
        let view = self.package.view(id)?;
        let label = self.localization.map_or_else(
            || view.label(),
            |localization| {
                localization.views[localization
                    .views
                    .binary_search_by(|candidate| candidate.id.as_str().cmp(id))
                    .expect("validated localization contains every View")]
                .label()
            },
        );
        Some(GaussianPackageResolvedView { view, label })
    }

    #[must_use]
    pub fn marker(&self, id: &str) -> Option<GaussianPackageResolvedMarker<'a>> {
        let marker = self.package.marker(id)?;
        let (label, content) = self.localization.map_or_else(
            || (marker.label(), marker.content()),
            |localization| {
                let localized = &localization.markers[localization
                    .markers
                    .binary_search_by(|candidate| candidate.id.as_str().cmp(id))
                    .expect("validated localization contains every Marker")];
                (localized.label(), localized.content())
            },
        );
        Some(GaussianPackageResolvedMarker {
            marker,
            label,
            content,
        })
    }

    #[must_use]
    pub fn tour(&self, id: &str) -> Option<GaussianPackageResolvedTour<'a>> {
        let tour = self.package.tour(id)?;
        let label = self.localization.map_or_else(
            || tour.label(),
            |localization| {
                localization.tours[localization
                    .tours
                    .binary_search_by(|candidate| candidate.id.as_str().cmp(id))
                    .expect("validated localization contains every Tour")]
                .label()
            },
        );
        Some(GaussianPackageResolvedTour { tour, label })
    }

    /// Canonical id-ordered resolved Views.
    #[must_use = "iterating is required to resolve the views"]
    pub fn views(&self) -> impl ExactSizeIterator<Item = GaussianPackageResolvedView<'a>> + '_ {
        self.package.views.iter().map(|view| {
            self.view(view.id())
                .expect("iterated validated Package View resolves")
        })
    }

    /// Canonical id-ordered resolved Markers.
    #[must_use = "iterating is required to resolve the markers"]
    pub fn markers(&self) -> impl ExactSizeIterator<Item = GaussianPackageResolvedMarker<'a>> + '_ {
        self.package.markers.iter().map(|marker| {
            self.marker(marker.id())
                .expect("iterated validated Package Marker resolves")
        })
    }

    /// Canonical id-ordered resolved Tours.
    #[must_use = "iterating is required to resolve the tours"]
    pub fn tours(&self) -> impl ExactSizeIterator<Item = GaussianPackageResolvedTour<'a>> + '_ {
        self.package.tours.iter().map(|tour| {
            self.tour(tour.id())
                .expect("iterated validated Package Tour resolves")
        })
    }
}

impl GaussianPackage {
    /// Creates a validated package and canonicalizes resource order.
    pub fn new(
        content: GaussianPackageContent,
        resources: Vec<GaussianPackageResource>,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            kind: GAUSSIAN_PACKAGE_KIND.to_string(),
            schema_version: GAUSSIAN_PACKAGE_SCHEMA_VERSION.to_string(),
            resources,
            content,
            companions: Vec::new(),
            attachments: Vec::new(),
            media: Vec::new(),
            default_locale: GaussianPortableLocale("und".to_string()),
            default_view: None,
            listed_views: Vec::new(),
            views: Vec::new(),
            markers: Vec::new(),
            tours: Vec::new(),
            localizations: Vec::new(),
            provenance: None,
        };
        value.validate_and_canonicalize()?;
        Ok(value)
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
    pub const fn content(&self) -> &GaussianPackageContent {
        &self.content
    }

    #[must_use]
    pub fn resources(&self) -> &[GaussianPackageResource] {
        &self.resources
    }

    #[must_use]
    pub fn resource(&self, id: &str) -> Option<&GaussianPackageResource> {
        self.resources
            .binary_search_by(|resource| resource.id.as_str().cmp(id))
            .ok()
            .map(|index| &self.resources[index])
    }

    /// Typed runtime companions in canonical role order.
    #[must_use]
    pub fn companions(&self) -> &[GaussianPackageCompanion] {
        &self.companions
    }

    /// Legal and attribution attachments in canonical role/resource order.
    #[must_use]
    pub fn attachments(&self) -> &[GaussianPackageAttachment] {
        &self.attachments
    }

    /// Canonical id-ordered portable media descriptors.
    #[must_use]
    pub fn media(&self) -> &[GaussianPackageMedia] {
        &self.media
    }

    /// Finds one portable media descriptor by id.
    #[must_use]
    pub fn media_by_id(&self, id: &str) -> Option<&GaussianPackageMedia> {
        self.media
            .binary_search_by(|media| media.id.as_str().cmp(id))
            .ok()
            .map(|index| &self.media[index])
    }

    /// Authored locale of the complete base `views`, `markers`, and `tours`.
    #[must_use]
    pub const fn default_locale(&self) -> &GaussianPortableLocale {
        &self.default_locale
    }

    /// Canonical locale-ordered complete non-default Guide overlays.
    #[must_use]
    pub fn localizations(&self) -> &[GaussianPackageLocalization] {
        &self.localizations
    }

    /// Finds one exact non-default authored localization.
    #[must_use]
    pub fn localization(
        &self,
        locale: &GaussianPortableLocale,
    ) -> Option<&GaussianPackageLocalization> {
        self.localizations
            .binary_search_by(|candidate| candidate.locale.cmp(locale))
            .ok()
            .map(|index| &self.localizations[index])
    }

    /// Resolves one canonical requested locale using portable-locale-v1
    /// exact/variant/region/script fallback followed by the authored default.
    #[must_use]
    pub fn resolve_localization(
        &self,
        requested_locale: &GaussianPortableLocale,
    ) -> GaussianPackageResolvedLocalization<'_> {
        for candidate in requested_locale.fallback_chain() {
            if candidate == self.default_locale {
                return GaussianPackageResolvedLocalization {
                    package: self,
                    requested_locale: requested_locale.clone(),
                    resolved_locale: &self.default_locale,
                    localization: None,
                };
            }
            if let Some(localization) = self.localization(&candidate) {
                return GaussianPackageResolvedLocalization {
                    package: self,
                    requested_locale: requested_locale.clone(),
                    resolved_locale: &localization.locale,
                    localization: Some(localization),
                };
            }
        }
        GaussianPackageResolvedLocalization {
            package: self,
            requested_locale: requested_locale.clone(),
            resolved_locale: &self.default_locale,
            localization: None,
        }
    }

    /// Parses and resolves one canonical requested authored-locale tag.
    pub fn resolve_localization_tag(
        &self,
        requested_locale: &str,
    ) -> Result<GaussianPackageResolvedLocalization<'_>, GaussianPackageError> {
        let requested_locale = GaussianPortableLocale::parse(requested_locale)?;
        Ok(self.resolve_localization(&requested_locale))
    }

    #[must_use]
    pub fn default_view_id(&self) -> Option<&str> {
        self.default_view.as_deref()
    }

    /// Explicit public-filmstrip order. This is a unique subset of `views`
    /// and is never inferred from canonical id order or `defaultView`.
    #[must_use]
    pub fn listed_view_ids(&self) -> &[String] {
        &self.listed_views
    }

    #[must_use]
    pub fn views(&self) -> &[GaussianPackageView] {
        &self.views
    }

    #[must_use]
    pub fn view(&self, id: &str) -> Option<&GaussianPackageView> {
        self.views
            .binary_search_by(|view| view.id.as_str().cmp(id))
            .ok()
            .map(|index| &self.views[index])
    }

    /// Canonical id-ordered Package-space annotations.
    #[must_use]
    pub fn markers(&self) -> &[GaussianPackageMarker] {
        &self.markers
    }

    #[must_use]
    pub fn marker(&self, id: &str) -> Option<&GaussianPackageMarker> {
        self.markers
            .binary_search_by(|marker| marker.id.as_str().cmp(id))
            .ok()
            .map(|index| &self.markers[index])
    }

    /// Canonical id-ordered tours; each Tour retains its authored stop order.
    #[must_use]
    pub fn tours(&self) -> &[GaussianPackageTour] {
        &self.tours
    }

    #[must_use]
    pub fn tour(&self, id: &str) -> Option<&GaussianPackageTour> {
        self.tours
            .binary_search_by(|tour| tour.id.as_str().cmp(id))
            .ok()
            .map(|index| &self.tours[index])
    }

    #[must_use]
    pub const fn provenance(&self) -> Option<&GaussianPackageProvenance> {
        self.provenance.as_ref()
    }

    /// Replaces all runtime companion bindings transactionally.
    pub fn set_companions(
        &mut self,
        companions: Vec<GaussianPackageCompanion>,
    ) -> Result<(), GaussianPackageError> {
        let old = std::mem::replace(&mut self.companions, companions);
        if let Err(error) = self.validate_and_canonicalize() {
            self.companions = old;
            return Err(error);
        }
        Ok(())
    }

    /// Replaces all legal and attribution attachments transactionally.
    pub fn set_attachments(
        &mut self,
        attachments: Vec<GaussianPackageAttachment>,
    ) -> Result<(), GaussianPackageError> {
        let old = std::mem::replace(&mut self.attachments, attachments);
        if let Err(error) = self.validate_and_canonicalize() {
            self.attachments = old;
            return Err(error);
        }
        Ok(())
    }

    /// Replaces all view hints transactionally and explicitly lists every
    /// supplied View in the caller's order.
    ///
    /// Use [`Self::set_scene_guide`] when a subset should be unlisted or when
    /// thumbnails, markers, and tours must change in one valid transaction.
    pub fn set_views(
        &mut self,
        default_view: Option<String>,
        views: Vec<GaussianPackageView>,
    ) -> Result<(), GaussianPackageError> {
        let listed_views = views.iter().map(|view| view.id.clone()).collect();
        self.set_views_with_order(default_view, listed_views, views)
    }

    /// Replaces all view hints and their explicit public order transactionally.
    pub fn set_views_with_order(
        &mut self,
        default_view: Option<String>,
        listed_views: Vec<String>,
        views: Vec<GaussianPackageView>,
    ) -> Result<(), GaussianPackageError> {
        let old_default = std::mem::replace(&mut self.default_view, default_view);
        let old_listed = std::mem::replace(&mut self.listed_views, listed_views);
        let old_views = std::mem::replace(&mut self.views, views);
        if let Err(error) = self.validate_and_canonicalize() {
            self.default_view = old_default;
            self.listed_views = old_listed;
            self.views = old_views;
            return Err(error);
        }
        Ok(())
    }

    /// Replaces the authored default locale and every complete non-default
    /// Guide overlay transactionally.
    pub fn set_localizations(
        &mut self,
        default_locale: GaussianPortableLocale,
        localizations: Vec<GaussianPackageLocalization>,
    ) -> Result<(), GaussianPackageError> {
        let old_default_locale = std::mem::replace(&mut self.default_locale, default_locale);
        let old_localizations = std::mem::replace(&mut self.localizations, localizations);
        if let Err(error) = self.validate_and_canonicalize() {
            self.default_locale = old_default_locale;
            self.localizations = old_localizations;
            return Err(error);
        }
        Ok(())
    }

    /// Replaces the complete default Guide and all localized overlays as one
    /// cross-reference-safe transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn set_localized_scene_guide(
        &mut self,
        media: Vec<GaussianPackageMedia>,
        default_view: Option<String>,
        listed_views: Vec<String>,
        views: Vec<GaussianPackageView>,
        markers: Vec<GaussianPackageMarker>,
        tours: Vec<GaussianPackageTour>,
        default_locale: GaussianPortableLocale,
        localizations: Vec<GaussianPackageLocalization>,
    ) -> Result<(), GaussianPackageError> {
        let old_media = std::mem::replace(&mut self.media, media);
        let old_default = std::mem::replace(&mut self.default_view, default_view);
        let old_listed = std::mem::replace(&mut self.listed_views, listed_views);
        let old_views = std::mem::replace(&mut self.views, views);
        let old_markers = std::mem::replace(&mut self.markers, markers);
        let old_tours = std::mem::replace(&mut self.tours, tours);
        let old_default_locale = std::mem::replace(&mut self.default_locale, default_locale);
        let old_localizations = std::mem::replace(&mut self.localizations, localizations);
        if let Err(error) = self.validate_and_canonicalize() {
            self.media = old_media;
            self.default_view = old_default;
            self.listed_views = old_listed;
            self.views = old_views;
            self.markers = old_markers;
            self.tours = old_tours;
            self.default_locale = old_default_locale;
            self.localizations = old_localizations;
            return Err(error);
        }
        Ok(())
    }

    /// Replaces the complete portable scene guide as one cross-reference-safe
    /// transaction. Empty media, order, View, Marker, and Tour collections are
    /// all legal.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_guide(
        &mut self,
        media: Vec<GaussianPackageMedia>,
        default_view: Option<String>,
        listed_views: Vec<String>,
        views: Vec<GaussianPackageView>,
        markers: Vec<GaussianPackageMarker>,
        tours: Vec<GaussianPackageTour>,
    ) -> Result<(), GaussianPackageError> {
        let old_media = std::mem::replace(&mut self.media, media);
        let old_default = std::mem::replace(&mut self.default_view, default_view);
        let old_listed = std::mem::replace(&mut self.listed_views, listed_views);
        let old_views = std::mem::replace(&mut self.views, views);
        let old_markers = std::mem::replace(&mut self.markers, markers);
        let old_tours = std::mem::replace(&mut self.tours, tours);
        if let Err(error) = self.validate_and_canonicalize() {
            self.media = old_media;
            self.default_view = old_default;
            self.listed_views = old_listed;
            self.views = old_views;
            self.markers = old_markers;
            self.tours = old_tours;
            return Err(error);
        }
        Ok(())
    }

    /// Adds or replaces one view and optionally makes it the default.
    pub fn upsert_view(
        &mut self,
        view: GaussianPackageView,
        make_default: bool,
    ) -> Result<(), GaussianPackageError> {
        let mut views = self.views.clone();
        let existed = views.iter().any(|candidate| candidate.id == view.id);
        views.retain(|candidate| candidate.id != view.id);
        let view_id = view.id.clone();
        views.push(view);
        let mut listed_views = self.listed_views.clone();
        if !existed {
            listed_views.push(view_id.clone());
        }
        let default_view = if make_default || self.default_view.is_none() {
            Some(view_id)
        } else {
            self.default_view.clone()
        };
        self.set_views_with_order(default_view, listed_views, views)
    }

    /// Replaces deterministic producer metadata.
    pub fn set_provenance(
        &mut self,
        mut provenance: Option<GaussianPackageProvenance>,
    ) -> Result<(), GaussianPackageError> {
        if let Some(provenance) = provenance.as_mut() {
            provenance.validate_and_canonicalize("/provenance")?;
        }
        self.provenance = provenance;
        Ok(())
    }

    /// Revalidates every cross-reference and invariant.
    pub fn validate(&self) -> Result<(), GaussianPackageError> {
        let mut clone = self.clone();
        clone.validate_and_canonicalize()
    }

    /// Serializes canonical, deterministic pretty JSON with a trailing newline.
    pub fn to_json_pretty(&self) -> Result<String, GaussianPackageError> {
        let mut canonical = self.clone();
        canonical.validate_and_canonicalize()?;
        let mut json = serde_json::to_string_pretty(&canonical).map_err(|error| {
            GaussianPackageError::new(
                GaussianPackageErrorCode::InvalidJson,
                "/",
                format!("could not serialize package: {error}"),
            )
        })?;
        json.push('\n');
        if json.len() > GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/",
                format!(
                    "package document has {} bytes; maximum is {}",
                    json.len(),
                    GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES
                ),
            ));
        }
        Ok(json)
    }

    fn validate_and_canonicalize(&mut self) -> Result<(), GaussianPackageError> {
        if self.kind != GAUSSIAN_PACKAGE_KIND {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedKind,
                "/kind",
                format!(
                    "unsupported package kind '{}'; expected '{GAUSSIAN_PACKAGE_KIND}'",
                    self.kind
                ),
            ));
        }
        if !matches!(
            self.schema_version.as_str(),
            GAUSSIAN_PACKAGE_SCHEMA_VERSION | GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
        ) {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedVersion,
                "/schemaVersion",
                format!(
                    "unsupported schema version '{}'; expected '{}' or legacy '{}'",
                    self.schema_version,
                    GAUSSIAN_PACKAGE_SCHEMA_VERSION,
                    GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
                ),
            ));
        }
        if self.schema_version == GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
            && self.companions.iter().any(|companion| {
                companion.format == GaussianPackageCompanionFormat::MythCollisionStreamV01Packed
            })
        {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedVersion,
                "/schemaVersion",
                format!(
                    "Packed MCS companions require Package schema {GAUSSIAN_PACKAGE_SCHEMA_VERSION}"
                ),
            ));
        }
        self.content.validate("/content")?;
        if self.resources.is_empty() {
            return invalid("/resources", "package must declare at least one resource");
        }
        if self.resources.len() > GAUSSIAN_PACKAGE_MAX_RESOURCES {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/resources",
                format!(
                    "package declares {} resources; maximum is {}",
                    self.resources.len(),
                    GAUSSIAN_PACKAGE_MAX_RESOURCES
                ),
            ));
        }

        let mut ids = HashMap::with_capacity(self.resources.len());
        let mut portable_uris = HashSet::with_capacity(self.resources.len());
        for (index, resource) in self.resources.iter().enumerate() {
            let pointer = format!("/resources/{index}");
            resource.validate(&pointer)?;
            if ids.insert(resource.id.as_str(), index).is_some() {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!("resource id '{}' is declared more than once", resource.id),
                ));
            }
            let portable_uri = resource.uri.to_lowercase();
            if !portable_uris.insert(portable_uri) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/uri"),
                    format!(
                        "resource URI '{}' collides on a case-insensitive filesystem",
                        resource.uri
                    ),
                ));
            }
        }

        let entry_index = ids
            .get(self.content.entry.as_str())
            .copied()
            .ok_or_else(|| {
                GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    "/content/entry",
                    format!(
                        "content entry '{}' does not reference a declared resource",
                        self.content.entry
                    ),
                )
            })?;
        let entry = &self.resources[entry_index];
        if !self.content.format.matches_entry_uri(&entry.uri) {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::FormatMismatch,
                "/content/format",
                format!(
                    "format '{}' is inconsistent with entry URI '{}'",
                    self.content.format, entry.uri
                ),
            ));
        }

        if self.companions.len() > GAUSSIAN_PACKAGE_MAX_COMPANIONS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/companions",
                format!(
                    "package declares {} companions; maximum is {}",
                    self.companions.len(),
                    GAUSSIAN_PACKAGE_MAX_COMPANIONS
                ),
            ));
        }
        let mut companion_kinds = HashSet::with_capacity(self.companions.len());
        for (index, companion) in self.companions.iter().enumerate() {
            let pointer = format!("/companions/{index}");
            companion.validate(&pointer)?;
            if companion.format == GaussianPackageCompanionFormat::MythCollisionStreamV01Packed
                && !self.content.format.is_myth_gaussian_stream()
            {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::FormatMismatch,
                    format!("{pointer}/format"),
                    "Packed MCS must be bound to a Myth Gaussian Stream visual whose authenticated index is named by the collision metadata",
                ));
            }
            if !companion_kinds.insert(companion.kind) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/kind"),
                    format!(
                        "companion kind '{}' is declared more than once",
                        companion.kind.as_str()
                    ),
                ));
            }
            let resource_index =
                ids.get(companion.resource.as_str())
                    .copied()
                    .ok_or_else(|| {
                        GaussianPackageError::new(
                            GaussianPackageErrorCode::MissingReference,
                            format!("{pointer}/resource"),
                            format!(
                                "companion resource '{}' is not declared in resources",
                                companion.resource
                            ),
                        )
                    })?;
            let resource = &self.resources[resource_index];
            if !companion.format.accepts_resource_uri(&resource.uri) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::FormatMismatch,
                    format!("{pointer}/format"),
                    format!(
                        "companion format '{}' is inconsistent with resource URI '{}'",
                        companion.format.as_str(),
                        resource.uri
                    ),
                ));
            }
        }

        if self.attachments.len() > GAUSSIAN_PACKAGE_MAX_ATTACHMENTS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/attachments",
                format!(
                    "package declares {} attachments; maximum is {}",
                    self.attachments.len(),
                    GAUSSIAN_PACKAGE_MAX_ATTACHMENTS
                ),
            ));
        }
        let mut attachment_bindings = HashSet::with_capacity(self.attachments.len());
        for (index, attachment) in self.attachments.iter().enumerate() {
            let pointer = format!("/attachments/{index}");
            attachment.validate(&pointer)?;
            if !attachment_bindings.insert((attachment.kind, attachment.resource.as_str())) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    pointer,
                    format!(
                        "attachment kind '{}' references resource '{}' more than once",
                        attachment.kind.as_str(),
                        attachment.resource
                    ),
                ));
            }
            if !ids.contains_key(attachment.resource.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("/attachments/{index}/resource"),
                    format!(
                        "attachment resource '{}' is not declared in resources",
                        attachment.resource
                    ),
                ));
            }
        }

        if self.media.len() > GAUSSIAN_PACKAGE_MAX_MEDIA {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/media",
                format!(
                    "package declares {} media descriptors; maximum is {}",
                    self.media.len(),
                    GAUSSIAN_PACKAGE_MAX_MEDIA
                ),
            ));
        }
        let mut media_ids = HashMap::with_capacity(self.media.len());
        let mut media_resources = HashSet::with_capacity(self.media.len());
        let mut media_bytes = 0_u64;
        for (index, media) in self.media.iter().enumerate() {
            let pointer = format!("/media/{index}");
            media.validate(&pointer)?;
            if media_ids.insert(media.id.as_str(), index).is_some() {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!("media id '{}' is declared more than once", media.id),
                ));
            }
            if !media_resources.insert(media.resource.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/resource"),
                    format!(
                        "resource '{}' is bound by more than one media descriptor",
                        media.resource
                    ),
                ));
            }
            let resource_index = ids.get(media.resource.as_str()).copied().ok_or_else(|| {
                GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("{pointer}/resource"),
                    format!(
                        "media resource '{}' is not declared in resources",
                        media.resource
                    ),
                )
            })?;
            let resource = &self.resources[resource_index];
            if media.media_type != GaussianPackageMediaType::ImageWebp
                || !extension_is(&resource.uri, "webp")
            {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::FormatMismatch,
                    format!("{pointer}/mediaType"),
                    format!(
                        "media type '{}' is inconsistent with resource URI '{}'",
                        media.media_type.as_str(),
                        resource.uri
                    ),
                ));
            }
            if resource.byte_length > GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::LimitExceeded,
                    format!("{pointer}/resource"),
                    format!(
                        "media resource '{}' has {} encoded bytes; maximum is {}",
                        media.resource, resource.byte_length, GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES
                    ),
                ));
            }
            media_bytes = media_bytes
                .checked_add(resource.byte_length)
                .ok_or_else(|| {
                    GaussianPackageError::new(
                        GaussianPackageErrorCode::LimitExceeded,
                        "/media",
                        "aggregate encoded media byte length overflows u64",
                    )
                })?;
            if media_bytes > GAUSSIAN_PACKAGE_MAX_MEDIA_BYTES {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::LimitExceeded,
                    "/media",
                    format!(
                        "portable media references {media_bytes} encoded bytes; maximum is \
                         {GAUSSIAN_PACKAGE_MAX_MEDIA_BYTES}"
                    ),
                ));
            }
        }

        if self.views.len() > GAUSSIAN_PACKAGE_MAX_VIEWS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/views",
                format!(
                    "package declares {} views; maximum is {}",
                    self.views.len(),
                    GAUSSIAN_PACKAGE_MAX_VIEWS
                ),
            ));
        }
        let mut view_ids = HashSet::with_capacity(self.views.len());
        let mut used_media = HashSet::with_capacity(self.media.len());
        for (index, view) in self.views.iter().enumerate() {
            let pointer = format!("/views/{index}");
            view.validate(&pointer)?;
            if !view_ids.insert(view.id.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!("view id '{}' is declared more than once", view.id),
                ));
            }
            if let Some(thumbnail) = view.thumbnail.as_deref() {
                let media_index = media_ids.get(thumbnail).copied().ok_or_else(|| {
                    GaussianPackageError::new(
                        GaussianPackageErrorCode::MissingReference,
                        format!("{pointer}/thumbnail"),
                        format!("thumbnail media '{thumbnail}' is not declared in media"),
                    )
                })?;
                let media = &self.media[media_index];
                let resource_index = ids
                    .get(media.resource.as_str())
                    .copied()
                    .expect("validated media resource exists");
                let resource = &self.resources[resource_index];
                if media.width != GAUSSIAN_PACKAGE_THUMBNAIL_WIDTH
                    || media.height != GAUSSIAN_PACKAGE_THUMBNAIL_HEIGHT
                    || resource.byte_length > GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES
                {
                    return Err(GaussianPackageError::new(
                        GaussianPackageErrorCode::FormatMismatch,
                        format!("{pointer}/thumbnail"),
                        format!(
                            "View thumbnail media must be exactly \
                             {GAUSSIAN_PACKAGE_THUMBNAIL_WIDTH}x{GAUSSIAN_PACKAGE_THUMBNAIL_HEIGHT} \
                             and at most {GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES} encoded bytes"
                        ),
                    ));
                }
                used_media.insert(thumbnail);
            }
        }
        if self.listed_views.len() > GAUSSIAN_PACKAGE_MAX_VIEWS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/listedViews",
                format!(
                    "package lists {} Views; maximum is {}",
                    self.listed_views.len(),
                    GAUSSIAN_PACKAGE_MAX_VIEWS
                ),
            ));
        }
        let mut listed_view_ids = HashSet::with_capacity(self.listed_views.len());
        for (index, listed_view) in self.listed_views.iter().enumerate() {
            let pointer = format!("/listedViews/{index}");
            validate_id(listed_view, &pointer)?;
            if !listed_view_ids.insert(listed_view.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    pointer,
                    format!("View '{listed_view}' is listed more than once"),
                ));
            }
            if !view_ids.contains(listed_view.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("/listedViews/{index}"),
                    format!("listed View '{listed_view}' is not declared in views"),
                ));
            }
        }
        match (self.views.is_empty(), self.default_view.as_deref()) {
            (true, None) => {}
            (true, Some(_)) => {
                return invalid(
                    "/defaultView",
                    "defaultView must be absent when the package has no views",
                );
            }
            (false, None) => {
                return invalid(
                    "/defaultView",
                    "defaultView is required when the package declares views",
                );
            }
            (false, Some(default_view)) if view_ids.contains(default_view) => {}
            (false, Some(default_view)) => {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    "/defaultView",
                    format!("default view '{default_view}' is not declared in views"),
                ));
            }
        }

        if self.markers.len() > GAUSSIAN_PACKAGE_MAX_MARKERS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/markers",
                format!(
                    "package declares {} markers; maximum is {}",
                    self.markers.len(),
                    GAUSSIAN_PACKAGE_MAX_MARKERS
                ),
            ));
        }
        let mut marker_ids = HashSet::with_capacity(self.markers.len());
        for (index, marker) in self.markers.iter().enumerate() {
            let pointer = format!("/markers/{index}");
            marker.validate(&pointer)?;
            if !marker_ids.insert(marker.id.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!("marker id '{}' is declared more than once", marker.id),
                ));
            }
            if !view_ids.contains(marker.view.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("{pointer}/view"),
                    format!("marker View '{}' is not declared in views", marker.view),
                ));
            }
            for (block_index, block) in marker.content.iter().enumerate() {
                if let GaussianPackageMarkerContent::Image { media, .. } = block {
                    if !media_ids.contains_key(media.as_str()) {
                        return Err(GaussianPackageError::new(
                            GaussianPackageErrorCode::MissingReference,
                            format!("{pointer}/content/{block_index}/media"),
                            format!("marker image media '{media}' is not declared in media"),
                        ));
                    }
                    used_media.insert(media.as_str());
                }
            }
        }

        if self.tours.len() > GAUSSIAN_PACKAGE_MAX_TOURS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/tours",
                format!(
                    "package declares {} tours; maximum is {}",
                    self.tours.len(),
                    GAUSSIAN_PACKAGE_MAX_TOURS
                ),
            ));
        }
        let mut tour_ids = HashSet::with_capacity(self.tours.len());
        for (index, tour) in self.tours.iter().enumerate() {
            let pointer = format!("/tours/{index}");
            tour.validate(&pointer)?;
            if !tour_ids.insert(tour.id.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!("tour id '{}' is declared more than once", tour.id),
                ));
            }
            for (stop_index, stop) in tour.stops.iter().enumerate() {
                match stop {
                    GaussianPackageTourStop::View { view, .. }
                        if !view_ids.contains(view.as_str()) =>
                    {
                        return Err(GaussianPackageError::new(
                            GaussianPackageErrorCode::MissingReference,
                            format!("{pointer}/stops/{stop_index}/view"),
                            format!("Tour View '{view}' is not declared in views"),
                        ));
                    }
                    GaussianPackageTourStop::Marker { marker, .. }
                        if !marker_ids.contains(marker.as_str()) =>
                    {
                        return Err(GaussianPackageError::new(
                            GaussianPackageErrorCode::MissingReference,
                            format!("{pointer}/stops/{stop_index}/marker"),
                            format!("Tour Marker '{marker}' is not declared in markers"),
                        ));
                    }
                    _ => {}
                }
            }
        }

        validate_portable_locale(self.default_locale.as_str(), "/defaultLocale")?;
        let locale_count = self.localizations.len().checked_add(1).ok_or_else(|| {
            GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/localizations",
                "Package locale count overflows usize",
            )
        })?;
        if locale_count > GAUSSIAN_PACKAGE_MAX_LOCALES {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/localizations",
                format!(
                    "package declares {locale_count} locales including the default; maximum is {GAUSSIAN_PACKAGE_MAX_LOCALES}"
                ),
            ));
        }
        let mut locale_tags = HashSet::with_capacity(locale_count);
        locale_tags.insert(self.default_locale.as_str().to_owned());
        for (localization_index, localization) in self.localizations.iter_mut().enumerate() {
            let pointer = format!("/localizations/{localization_index}");
            localization.validate_and_canonicalize(&pointer)?;
            if !locale_tags.insert(localization.locale.as_str().to_owned()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/locale"),
                    format!(
                        "locale '{}' duplicates the default or another localization",
                        localization.locale
                    ),
                ));
            }
            validate_complete_localization_ids(
                &localization.views,
                &view_ids,
                self.views.len(),
                &format!("{pointer}/views"),
                |value| value.id(),
                "View",
            )?;
            validate_complete_localization_ids(
                &localization.markers,
                &marker_ids,
                self.markers.len(),
                &format!("{pointer}/markers"),
                |value| value.id(),
                "Marker",
            )?;
            validate_complete_localization_ids(
                &localization.tours,
                &tour_ids,
                self.tours.len(),
                &format!("{pointer}/tours"),
                |value| value.id(),
                "Tour",
            )?;
            for (marker_index, marker) in localization.markers.iter().enumerate() {
                for (block_index, block) in marker.content.iter().enumerate() {
                    if let GaussianPackageMarkerContent::Image { media, .. } = block {
                        if !media_ids.contains_key(media.as_str()) {
                            return Err(GaussianPackageError::new(
                                GaussianPackageErrorCode::MissingReference,
                                format!(
                                    "{pointer}/markers/{marker_index}/content/{block_index}/media"
                                ),
                                format!(
                                    "localized marker image media '{media}' is not declared in media"
                                ),
                            ));
                        }
                        used_media.insert(media.as_str());
                    }
                }
            }
        }

        for (index, media) in self.media.iter().enumerate() {
            if !used_media.contains(media.id.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("/media/{index}/id"),
                    format!(
                        "media '{}' must be referenced by a View thumbnail or default/localized Marker image",
                        media.id
                    ),
                ));
            }
        }
        if let Some(provenance) = self.provenance.as_mut() {
            provenance.validate_and_canonicalize("/provenance")?;
        }

        self.resources
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        self.companions.sort_unstable_by(|left, right| {
            left.kind
                .as_str()
                .cmp(right.kind.as_str())
                .then_with(|| left.resource.cmp(&right.resource))
        });
        self.attachments.sort_unstable_by(|left, right| {
            left.kind
                .as_str()
                .cmp(right.kind.as_str())
                .then_with(|| left.resource.cmp(&right.resource))
        });
        self.media
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        self.views
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        self.markers
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        self.tours
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        self.localizations
            .sort_unstable_by(|left, right| left.locale.cmp(&right.locale));
        Ok(())
    }
}

/// Strict, renderer-independent camera-view handoff for offline authoring.
///
/// The active Package default, explicit listed order, and canonical View values
/// are carried so an authoring tool can temporarily substitute them in an
/// identity projection of the selected Build Recipe and verify its non-view
/// binding against `packageRecipeSha256`. Thumbnail ids in active Views remain
/// recipe-bound references; the handoff does not manufacture a media catalog.
/// The Package build key identifies the runtime Package that produced the
/// capture; the handoff is not a signature or a hostile-input trust anchor.
/// This document never contains a Build Recipe and grants no authority to
/// mutate one in place.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GaussianPackageViewHandoff {
    kind: String,
    schema_version: String,
    package_recipe_sha256: String,
    package_build_key_sha256: String,
    active_default_view: Option<String>,
    active_listed_views: Vec<String>,
    active_views: Vec<GaussianPackageView>,
    captured_view: GaussianPackageView,
}

impl GaussianPackageViewHandoff {
    /// Creates a validated handoff from an explicit Package provenance
    /// binding and the complete active view state.
    pub fn new(
        package_recipe_sha256: impl Into<String>,
        package_build_key_sha256: impl Into<String>,
        active_default_view: Option<String>,
        active_listed_views: Vec<String>,
        active_views: Vec<GaussianPackageView>,
        captured_view: GaussianPackageView,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            kind: GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND.to_string(),
            schema_version: GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION.to_string(),
            package_recipe_sha256: package_recipe_sha256.into(),
            package_build_key_sha256: package_build_key_sha256.into(),
            active_default_view,
            active_listed_views,
            active_views,
            captured_view,
        };
        value.validate_and_canonicalize()?;
        Ok(value)
    }

    /// Captures the provenance binding and active views of a loaded Package.
    pub fn from_package(
        package: &GaussianPackage,
        captured_view: GaussianPackageView,
    ) -> Result<Self, GaussianPackageError> {
        package.validate()?;
        let provenance = package.provenance().ok_or_else(|| {
            GaussianPackageError::new(
                GaussianPackageErrorCode::MissingReference,
                "/provenance",
                "camera-view authoring requires Package build provenance",
            )
        })?;
        Self::new(
            provenance
                .package_build_key()
                .package_recipe_sha256()
                .to_owned(),
            provenance.package_build_key().sha256().to_owned(),
            package.default_view_id().map(ToOwned::to_owned),
            package.listed_view_ids().to_vec(),
            package.views().to_vec(),
            captured_view,
        )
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
    pub fn package_recipe_sha256(&self) -> &str {
        &self.package_recipe_sha256
    }

    #[must_use]
    pub fn package_build_key_sha256(&self) -> &str {
        &self.package_build_key_sha256
    }

    #[must_use]
    pub fn active_default_view_id(&self) -> Option<&str> {
        self.active_default_view.as_deref()
    }

    /// Explicit public View order from the active Package.
    #[must_use]
    pub fn active_listed_view_ids(&self) -> &[String] {
        &self.active_listed_views
    }

    #[must_use]
    pub fn active_views(&self) -> &[GaussianPackageView] {
        &self.active_views
    }

    #[must_use]
    pub const fn captured_view(&self) -> &GaussianPackageView {
        &self.captured_view
    }

    /// Serializes canonical, deterministic pretty JSON with a trailing newline.
    pub fn to_json_pretty(&self) -> Result<String, GaussianPackageError> {
        let mut canonical = self.clone();
        canonical.validate_and_canonicalize()?;
        let mut json = serde_json::to_string_pretty(&canonical).map_err(|error| {
            GaussianPackageError::new(
                GaussianPackageErrorCode::InvalidJson,
                "/",
                format!("could not serialize camera-view handoff: {error}"),
            )
        })?;
        json.push('\n');
        validate_gaussian_package_view_handoff_size(json.len())?;
        Ok(json)
    }

    fn validate_and_canonicalize(&mut self) -> Result<(), GaussianPackageError> {
        if self.kind != GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedKind,
                "/kind",
                format!(
                    "unsupported camera-view handoff kind '{}'; expected \
                     '{GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND}'",
                    self.kind
                ),
            ));
        }
        if self.schema_version != GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedVersion,
                "/schemaVersion",
                format!(
                    "unsupported camera-view handoff schema version '{}'; expected \
                     '{GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION}'",
                    self.schema_version
                ),
            ));
        }
        validate_sha256(&self.package_recipe_sha256, "/packageRecipeSha256")?;
        validate_sha256(&self.package_build_key_sha256, "/packageBuildKeySha256")?;
        if self.active_views.len() > GAUSSIAN_PACKAGE_MAX_VIEWS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/activeViews",
                format!(
                    "active Package declares {} views; maximum is {}",
                    self.active_views.len(),
                    GAUSSIAN_PACKAGE_MAX_VIEWS
                ),
            ));
        }
        let mut view_ids = HashSet::with_capacity(self.active_views.len());
        for (index, view) in self.active_views.iter().enumerate() {
            let pointer = format!("/activeViews/{index}");
            view.validate(&pointer)?;
            if !view_ids.insert(view.id()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    format!("{pointer}/id"),
                    format!(
                        "active Package view id '{}' is declared more than once",
                        view.id()
                    ),
                ));
            }
        }
        match (
            self.active_views.is_empty(),
            self.active_default_view.as_deref(),
        ) {
            (true, None) => {}
            (true, Some(_)) => {
                return invalid(
                    "/activeDefaultView",
                    "activeDefaultView must be null when the active Package has no views",
                );
            }
            (false, None) => {
                return invalid(
                    "/activeDefaultView",
                    "activeDefaultView is required when the active Package declares views",
                );
            }
            (false, Some(default_view)) if view_ids.contains(default_view) => {}
            (false, Some(default_view)) => {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    "/activeDefaultView",
                    format!("active default view '{default_view}' is not declared in activeViews"),
                ));
            }
        }
        if self.active_listed_views.len() > GAUSSIAN_PACKAGE_MAX_VIEWS {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::LimitExceeded,
                "/activeListedViews",
                format!(
                    "active Package lists {} Views; maximum is {}",
                    self.active_listed_views.len(),
                    GAUSSIAN_PACKAGE_MAX_VIEWS
                ),
            ));
        }
        let mut listed_view_ids = HashSet::with_capacity(self.active_listed_views.len());
        for (index, listed_view) in self.active_listed_views.iter().enumerate() {
            let pointer = format!("/activeListedViews/{index}");
            validate_id(listed_view, &pointer)?;
            if !listed_view_ids.insert(listed_view.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::DuplicateId,
                    pointer,
                    format!("active Package View '{listed_view}' is listed more than once"),
                ));
            }
            if !view_ids.contains(listed_view.as_str()) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    format!("/activeListedViews/{index}"),
                    format!("active listed View '{listed_view}' is not declared in activeViews"),
                ));
            }
        }
        self.captured_view.validate("/capturedView")?;
        if self.captured_view.thumbnail.is_some() {
            return invalid(
                "/capturedView/thumbnail",
                "capturedView must not inherit a thumbnail from the replaced View; a camera \
                 capture is not an uploaded media artifact",
            );
        }
        self.active_views
            .sort_unstable_by(|left, right| left.id().cmp(right.id()));
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawGaussianPackageViewHandoff {
    kind: String,
    schema_version: String,
    package_recipe_sha256: String,
    package_build_key_sha256: String,
    active_default_view: Option<String>,
    active_listed_views: Vec<String>,
    active_views: Vec<GaussianPackageView>,
    captured_view: GaussianPackageView,
}

/// Parses and strictly validates the current camera-view handoff generation.
pub fn parse_gaussian_package_view_handoff(
    bytes: &[u8],
) -> Result<GaussianPackageViewHandoff, GaussianPackageError> {
    validate_gaussian_package_view_handoff_size(bytes.len())?;
    reject_duplicate_json_keys(bytes)?;
    let header: PackageHeader =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    if header.kind != GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::UnsupportedKind,
            "/kind",
            format!(
                "unsupported camera-view handoff kind '{}'; expected \
                 '{GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND}'",
                header.kind
            ),
        ));
    }
    if header.schema_version != GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::UnsupportedVersion,
            "/schemaVersion",
            format!(
                "unsupported camera-view handoff schema version '{}'; expected \
                 '{GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION}'",
                header.schema_version
            ),
        ));
    }
    let raw: RawGaussianPackageViewHandoff =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    let mut handoff = GaussianPackageViewHandoff {
        kind: raw.kind,
        schema_version: raw.schema_version,
        package_recipe_sha256: raw.package_recipe_sha256,
        package_build_key_sha256: raw.package_build_key_sha256,
        active_default_view: raw.active_default_view,
        active_listed_views: raw.active_listed_views,
        active_views: raw.active_views,
        captured_view: raw.captured_view,
    };
    handoff.validate_and_canonicalize()?;
    Ok(handoff)
}

fn validate_gaussian_package_view_handoff_size(
    byte_length: usize,
) -> Result<(), GaussianPackageError> {
    if byte_length > GAUSSIAN_PACKAGE_VIEW_HANDOFF_MAX_DOCUMENT_BYTES {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::LimitExceeded,
            "/",
            format!(
                "camera-view handoff has {byte_length} bytes; maximum is \
                 {GAUSSIAN_PACKAGE_VIEW_HANDOFF_MAX_DOCUMENT_BYTES}"
            ),
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PackageHeader {
    kind: String,
    schema_version: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawGaussianPackage {
    kind: String,
    schema_version: String,
    resources: Vec<GaussianPackageResource>,
    content: GaussianPackageContent,
    #[serde(default)]
    companions: Vec<GaussianPackageCompanion>,
    #[serde(default)]
    attachments: Vec<GaussianPackageAttachment>,
    media: Vec<GaussianPackageMedia>,
    default_locale: GaussianPortableLocale,
    #[serde(default)]
    default_view: Option<String>,
    listed_views: Vec<String>,
    #[serde(default)]
    views: Vec<GaussianPackageView>,
    markers: Vec<GaussianPackageMarker>,
    tours: Vec<GaussianPackageTour>,
    localizations: Vec<GaussianPackageLocalization>,
    #[serde(default)]
    provenance: Option<GaussianPackageProvenance>,
}

/// Parses and strictly validates one experimental package document.
///
/// A lightweight header pass reports unsupported versions before the strict
/// schema pass rejects fields introduced by a different generation.
pub fn parse_gaussian_package(bytes: &[u8]) -> Result<GaussianPackage, GaussianPackageError> {
    if bytes.len() > GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::LimitExceeded,
            "/",
            format!(
                "package document has {} bytes; maximum is {}",
                bytes.len(),
                GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES
            ),
        ));
    }
    reject_duplicate_json_keys(bytes)?;
    let header: PackageHeader =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    if header.kind != GAUSSIAN_PACKAGE_KIND {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::UnsupportedKind,
            "/kind",
            format!(
                "unsupported package kind '{}'; expected '{GAUSSIAN_PACKAGE_KIND}'",
                header.kind
            ),
        ));
    }
    if !matches!(
        header.schema_version.as_str(),
        GAUSSIAN_PACKAGE_SCHEMA_VERSION | GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
    ) {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::UnsupportedVersion,
            "/schemaVersion",
            format!(
                "unsupported schema version '{}'; expected '{}' or legacy '{}'",
                header.schema_version,
                GAUSSIAN_PACKAGE_SCHEMA_VERSION,
                GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
            ),
        ));
    }
    reject_invalid_companion_field_presence(bytes, &header.schema_version)?;
    let raw: RawGaussianPackage =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    let mut package = GaussianPackage {
        kind: raw.kind,
        schema_version: raw.schema_version,
        resources: raw.resources,
        content: raw.content,
        companions: raw.companions,
        attachments: raw.attachments,
        media: raw.media,
        default_locale: raw.default_locale,
        default_view: raw.default_view,
        listed_views: raw.listed_views,
        views: raw.views,
        markers: raw.markers,
        tours: raw.tours,
        localizations: raw.localizations,
        provenance: raw.provenance,
    };
    package.validate_and_canonicalize()?;
    Ok(package)
}

fn reject_invalid_companion_field_presence(
    bytes: &[u8],
    schema_version: &str,
) -> Result<(), GaussianPackageError> {
    let document: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
    let companions = document
        .get("companions")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten();
    for (index, companion) in companions.enumerate() {
        let Some(companion) = companion.as_object() else {
            continue;
        };
        if companion.contains_key("packedIndexDigest")
            && (schema_version == GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
                || companion.get("format").and_then(serde_json::Value::as_str)
                    != Some("myth-collision-stream-v0.1-packed"))
        {
            let message = if schema_version == GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION {
                "packedIndexDigest is not defined by legacy Package schema 0.15"
            } else {
                "packedIndexDigest is defined only for Packed MCS companions"
            };
            return invalid(format!("/companions/{index}/packedIndexDigest"), message);
        }
    }
    Ok(())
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

fn reject_duplicate_json_keys(bytes: &[u8]) -> Result<(), GaussianPackageError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    UniqueJson::deserialize(&mut deserializer).map_err(|error| json_error(&error))?;
    deserializer.end().map_err(|error| json_error(&error))
}

fn json_error(error: &serde_json::Error) -> GaussianPackageError {
    GaussianPackageError::new(
        GaussianPackageErrorCode::InvalidJson,
        "/",
        format!(
            "invalid schema JSON at line {}, column {}: {error}",
            error.line(),
            error.column()
        ),
    )
}

fn extension_is(filename: &str, expected: &str) -> bool {
    Path::new(filename)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case(expected))
}

fn invalid<T>(
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianPackageError> {
    Err(GaussianPackageError::new(
        GaussianPackageErrorCode::InvalidValue,
        pointer,
        message,
    ))
}

fn validate_id(id: &str, pointer: &str) -> Result<(), GaussianPackageError> {
    if id.is_empty() || id.len() > MAX_ID_BYTES {
        return invalid(
            pointer,
            format!("id length must be in 1..={MAX_ID_BYTES} bytes"),
        );
    }
    let mut bytes = id.bytes();
    let Some(first) = bytes.next() else {
        return invalid(pointer, "id must not be empty");
    };
    if !first.is_ascii_lowercase() {
        return invalid(pointer, "id must begin with an ASCII lowercase letter");
    }
    if !bytes.all(|byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
    }) {
        return invalid(
            pointer,
            "id may contain only lowercase ASCII letters, digits, '.', '_' and '-'",
        );
    }
    Ok(())
}

fn validate_relative_uri(uri: &str, pointer: &str) -> Result<(), GaussianPackageError> {
    let unsafe_uri = || {
        GaussianPackageError::new(
            GaussianPackageErrorCode::UnsafeUri,
            pointer,
            "resource URI must be a safe package-local relative path",
        )
    };
    if uri.is_empty()
        || uri.len() > MAX_URI_BYTES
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

fn validate_https_href(href: &str, pointer: &str) -> Result<(), GaussianPackageError> {
    let unsafe_href = || {
        GaussianPackageError::new(
            GaussianPackageErrorCode::UnsafeUri,
            pointer,
            format!(
                "link href must be an absolute HTTPS URL of 1..={MAX_MARKER_LINK_HREF_BYTES} \
                 bytes without credentials or unsafe characters"
            ),
        )
    };
    if href.is_empty()
        || href.len() > MAX_MARKER_LINK_HREF_BYTES
        || href.chars().any(|character| {
            character.is_control()
                || character.is_whitespace()
                || matches!(character, '<' | '>' | '"')
        })
    {
        return Err(unsafe_href());
    }
    let parsed = Url::parse(href).map_err(|_| unsafe_href())?;
    if parsed.scheme() != "https"
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.cannot_be_a_base()
    {
        return Err(unsafe_href());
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

fn validate_finite_vector<const N: usize>(
    vector: &[f32; N],
    pointer: &str,
) -> Result<(), GaussianPackageError> {
    if vector.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        invalid(pointer, "all vector components must be finite")
    }
}

fn validate_unit_quaternion(
    quaternion: [f32; 4],
    pointer: &str,
) -> Result<(), GaussianPackageError> {
    validate_finite_vector(&quaternion, pointer)?;
    let norm_squared = quaternion
        .iter()
        .map(|component| component * component)
        .sum::<f32>();
    if (norm_squared - 1.0).abs() > QUATERNION_UNIT_TOLERANCE {
        return invalid(
            pointer,
            "quaternion must be normalized and use [x, y, z, w] order",
        );
    }
    Ok(())
}

fn validate_view_focus(
    position: [f32; 3],
    rotation: [f32; 4],
    focus: [f32; 3],
    pointer: &str,
) -> Result<(), GaussianPackageError> {
    validate_finite_vector(&focus, pointer)?;
    let to_focus = [
        f64::from(focus[0]) - f64::from(position[0]),
        f64::from(focus[1]) - f64::from(position[1]),
        f64::from(focus[2]) - f64::from(position[2]),
    ];
    let distance_squared = to_focus
        .iter()
        .map(|component| component * component)
        .sum::<f64>();
    if distance_squared <= 1.0e-12 {
        return invalid(pointer, "focus must not coincide with the camera position");
    }
    let forward = rotate_vector_by_quaternion([0.0, 0.0, -1.0], rotation);
    let forward_dot_focus = forward
        .iter()
        .zip(to_focus)
        .map(|(forward_component, focus_component)| f64::from(*forward_component) * focus_component)
        .sum::<f64>();
    let forward_length = forward
        .iter()
        .map(|component| f64::from(*component) * f64::from(*component))
        .sum::<f64>()
        .sqrt();
    let cosine = forward_dot_focus / (forward_length * distance_squared.sqrt());
    if !cosine.is_finite() || cosine < 0.9999 {
        return invalid(
            pointer,
            "focus must lie on the forward ray defined by the exact camera rotation",
        );
    }
    Ok(())
}

fn rotate_vector_by_quaternion(vector: [f32; 3], quaternion: [f32; 4]) -> [f32; 3] {
    let [x, y, z, w] = quaternion;
    let axis_dot_vector = x * vector[0] + y * vector[1] + z * vector[2];
    let axis_length_squared = x * x + y * y + z * z;
    let cross = [
        y * vector[2] - z * vector[1],
        z * vector[0] - x * vector[2],
        x * vector[1] - y * vector[0],
    ];
    [
        2.0 * axis_dot_vector * x + (w * w - axis_length_squared) * vector[0] + 2.0 * w * cross[0],
        2.0 * axis_dot_vector * y + (w * w - axis_length_squared) * vector[1] + 2.0 * w * cross[1],
        2.0 * axis_dot_vector * z + (w * w - axis_length_squared) * vector[2] + 2.0 * w * cross[2],
    ]
}

fn validate_portable_locale(value: &str, pointer: &str) -> Result<(), GaussianPackageError> {
    if value.is_empty()
        || value.len() > GAUSSIAN_PORTABLE_LOCALE_MAX_BYTES
        || !value.is_ascii()
        || value.contains('_')
    {
        return invalid(
            pointer,
            format!(
                "locale must be canonical {GAUSSIAN_PORTABLE_LOCALE_PROFILE} ASCII in 1..={GAUSSIAN_PORTABLE_LOCALE_MAX_BYTES} bytes"
            ),
        );
    }
    if matches!(
        value,
        "art-lojban" | "cel-gaulish" | "zh-guoyu" | "zh-hakka" | "zh-xiang"
    ) {
        return invalid(pointer, "grandfathered locale aliases are not portable");
    }

    let subtags = value.split('-').collect::<Vec<_>>();
    if subtags.iter().any(|subtag| subtag.is_empty()) {
        return invalid(pointer, "locale must not contain an empty subtag");
    }
    let language = subtags[0].as_bytes();
    if !matches!(language.len(), 2 | 3) || !language.iter().all(u8::is_ascii_lowercase) {
        return invalid(
            pointer,
            "locale language must be two or three lower-case ASCII letters",
        );
    }

    let mut index = 1;
    if subtags.get(index).is_some_and(|subtag| {
        let bytes = subtag.as_bytes();
        bytes.len() == 4
            && bytes[0].is_ascii_uppercase()
            && bytes[1..].iter().all(u8::is_ascii_lowercase)
    }) {
        index += 1;
    }
    if subtags.get(index).is_some_and(|subtag| {
        let bytes = subtag.as_bytes();
        (bytes.len() == 2 && bytes.iter().all(u8::is_ascii_uppercase))
            || (bytes.len() == 3 && bytes.iter().all(u8::is_ascii_digit))
    }) {
        index += 1;
    }
    let mut variants = HashSet::with_capacity(subtags.len().saturating_sub(index));
    for variant in &subtags[index..] {
        let bytes = variant.as_bytes();
        let valid = ((5..=8).contains(&bytes.len())
            && bytes
                .iter()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit()))
            || (bytes.len() == 4
                && bytes[0].is_ascii_digit()
                && bytes[1..]
                    .iter()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit()));
        if !valid {
            return invalid(
                pointer,
                "locale contains a non-canonical script, region, variant, extension, or private-use subtag",
            );
        }
        if !variants.insert(*variant) {
            return invalid(pointer, "locale variant subtags must be unique");
        }
    }
    Ok(())
}

fn portable_locale_fallback_chain(value: &str) -> Vec<String> {
    let subtags = value.split('-').collect::<Vec<_>>();
    let has_script = subtags.get(1).is_some_and(|subtag| {
        let bytes = subtag.as_bytes();
        bytes.len() == 4 && bytes[0].is_ascii_uppercase()
    });
    let region_index = 1 + usize::from(has_script);
    let has_region = subtags.get(region_index).is_some_and(|subtag| {
        let bytes = subtag.as_bytes();
        (bytes.len() == 2 && bytes.iter().all(u8::is_ascii_uppercase))
            || (bytes.len() == 3 && bytes.iter().all(u8::is_ascii_digit))
    });
    let structural_len = 1 + usize::from(has_script) + usize::from(has_region);
    let mut chain = Vec::with_capacity(subtags.len());

    for end in (structural_len..=subtags.len()).rev() {
        chain.push(subtags[..end].join("-"));
    }
    if has_region {
        let without_region = if has_script {
            subtags[..2].join("-")
        } else {
            subtags[0].to_string()
        };
        if chain.last() != Some(&without_region) {
            chain.push(without_region);
        }
    }
    if has_script && chain.last().is_none_or(|tag| tag != subtags[0]) {
        chain.push(subtags[0].to_string());
    }
    chain
}

fn deserialize_required_nullable<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer)
}

fn validate_localized_ids<T, I, V>(
    values: &mut [T],
    maximum: usize,
    pointer: &str,
    id: I,
    validate: V,
) -> Result<(), GaussianPackageError>
where
    I: for<'a> Fn(&'a T) -> &'a str,
    V: Fn(&T, &str) -> Result<(), GaussianPackageError>,
{
    if values.len() > maximum {
        return Err(GaussianPackageError::new(
            GaussianPackageErrorCode::LimitExceeded,
            pointer,
            format!(
                "localized Guide declares {} entries; maximum is {maximum}",
                values.len()
            ),
        ));
    }
    for (index, value) in values.iter().enumerate() {
        validate(value, &format!("{pointer}/{index}"))?;
    }
    values.sort_unstable_by(|left, right| id(left).cmp(id(right)));
    for (index, pair) in values.windows(2).enumerate() {
        if id(&pair[0]) == id(&pair[1]) {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::DuplicateId,
                format!("{pointer}/{}/id", index + 1),
                format!("localized id '{}' is declared more than once", id(&pair[1])),
            ));
        }
    }
    Ok(())
}

fn validate_complete_localization_ids<T, I>(
    values: &[T],
    base_ids: &HashSet<&str>,
    expected_len: usize,
    pointer: &str,
    id: I,
    entity_name: &str,
) -> Result<(), GaussianPackageError>
where
    I: for<'a> Fn(&'a T) -> &'a str,
{
    if values.len() != expected_len {
        return invalid(
            pointer,
            format!("localization must contain exactly all {expected_len} base {entity_name} ids"),
        );
    }
    for (index, value) in values.iter().enumerate() {
        let localized_id = id(value);
        if !base_ids.contains(localized_id) {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::MissingReference,
                format!("{pointer}/{index}/id"),
                format!(
                    "localized {entity_name} id '{localized_id}' is not declared in the base Guide"
                ),
            ));
        }
    }
    Ok(())
}

fn validate_optional_label(label: Option<&str>, pointer: &str) -> Result<(), GaussianPackageError> {
    if let Some(label) = label {
        validate_text(label, pointer, MAX_LABEL_BYTES)?;
    }
    Ok(())
}

fn validate_text(value: &str, pointer: &str, max_bytes: usize) -> Result<(), GaussianPackageError> {
    if value.is_empty() || value.len() > max_bytes || value.chars().any(char::is_control) {
        return invalid(
            pointer,
            format!("text length must be in 1..={max_bytes} bytes and contain no controls"),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn basic_package_with_resources(resources: Vec<GaussianPackageResource>) -> GaussianPackage {
        GaussianPackage::new(
            GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap(),
            resources,
        )
        .unwrap()
    }

    fn guide_package() -> GaussianPackage {
        let resources = vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new(
                "media.hero",
                "guide/hero.webp",
                GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES,
                digest('b'),
            )
            .unwrap(),
            GaussianPackageResource::new(
                "media.marker",
                "guide/marker.webp",
                GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES,
                digest('c'),
            )
            .unwrap(),
        ];
        let mut package = basic_package_with_resources(resources);
        let mut hero = GaussianPackageView::new(
            "hero",
            [0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(48.0).unwrap(),
        )
        .unwrap();
        hero.set_thumbnail(Some("view.hero.thumbnail".into()))
            .unwrap();
        let detail = GaussianPackageView::new(
            "detail",
            [1.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(55.0).unwrap(),
        )
        .unwrap();
        let hidden = GaussianPackageView::new(
            "marker-door",
            [2.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        let marker = GaussianPackageMarker::new(
            "door",
            [2.0, 0.5, 0.0],
            "marker-door",
            vec![
                GaussianPackageMarkerContent::paragraph("A plain-text introduction.").unwrap(),
                GaussianPackageMarkerContent::list(
                    GaussianPackageMarkerListStyle::Ordered,
                    vec!["First".into(), "Second".into()],
                )
                .unwrap(),
                GaussianPackageMarkerContent::link(
                    "Documentation",
                    "https://example.com/guide?section=door#details",
                )
                .unwrap(),
                GaussianPackageMarkerContent::image("marker.photo", "Carved wooden door").unwrap(),
            ],
        )
        .unwrap();
        let tour = GaussianPackageTour::new(
            "intro",
            GaussianPackageTourRepeat::Loop,
            vec![
                GaussianPackageTourStop::view("hero", 3_000, GaussianPackageTourTransition::Smooth)
                    .unwrap(),
                GaussianPackageTourStop::marker(
                    "door",
                    8_000,
                    GaussianPackageTourTransition::Instant,
                )
                .unwrap(),
                GaussianPackageTourStop::view(
                    "detail",
                    5_000,
                    GaussianPackageTourTransition::Smooth,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        package
            .set_scene_guide(
                vec![
                    GaussianPackageMedia::image_webp(
                        "view.hero.thumbnail",
                        GAUSSIAN_PACKAGE_THUMBNAIL_WIDTH,
                        GAUSSIAN_PACKAGE_THUMBNAIL_HEIGHT,
                        "media.hero",
                    )
                    .unwrap(),
                    GaussianPackageMedia::image_webp("marker.photo", 2_048, 2_048, "media.marker")
                        .unwrap(),
                ],
                Some("hero".into()),
                vec!["detail".into(), "hero".into()],
                vec![hidden, hero, detail],
                vec![marker],
                vec![tour],
            )
            .unwrap();
        package
    }

    fn guide_localization(
        locale: &str,
        marker_content: Vec<GaussianPackageMarkerContent>,
    ) -> GaussianPackageLocalization {
        GaussianPackageLocalization::new(
            GaussianPortableLocale::parse(locale).unwrap(),
            vec![
                GaussianPackageLocalizedView::new("marker-door", None).unwrap(),
                GaussianPackageLocalizedView::new("hero", Some("入口".into())).unwrap(),
                GaussianPackageLocalizedView::new("detail", Some("细节".into())).unwrap(),
            ],
            vec![
                GaussianPackageLocalizedMarker::new("door", Some("木门".into()), marker_content)
                    .unwrap(),
            ],
            vec![GaussianPackageLocalizedTour::new("intro", None).unwrap()],
        )
        .unwrap()
    }

    #[test]
    fn portable_locale_v1_vectors_and_fallback_are_exact() {
        assert_eq!(GAUSSIAN_PORTABLE_LOCALE_PROFILE, "myth.portable-locale-v1");
        for valid in [
            "en",
            "und",
            "zh-Hans-CN",
            "sr-Latn-RS",
            "es-419",
            "de-CH-1901",
            "sl-rozaj-biske-1994",
            "aa-Latn-US-abcdefgh-ijklmnop-qrstuv",
        ] {
            assert_eq!(
                GaussianPortableLocale::parse(valid).unwrap().as_str(),
                valid
            );
        }
        for invalid_tag in [
            "",
            "e",
            "engl",
            "EN",
            "en_us",
            "en-us",
            "en-latn",
            "en-LATN",
            "en-u-ca-gregory",
            "en-US-x-private",
            "en-US-abcde-abcde",
            "art-lojban",
            "cel-gaulish",
            "zh-guoyu",
            "zh-hakka",
            "zh-xiang",
            "aa-Latn-US-abcdefgh-ijklmnop-qrstuvw",
        ] {
            assert!(
                GaussianPortableLocale::parse(invalid_tag).is_err(),
                "{invalid_tag} must be rejected"
            );
        }

        let requested = GaussianPortableLocale::parse("zh-Hant-TW-variant1-1abc").unwrap();
        assert_eq!(
            requested
                .fallback_chain()
                .iter()
                .map(GaussianPortableLocale::as_str)
                .collect::<Vec<_>>(),
            [
                "zh-Hant-TW-variant1-1abc",
                "zh-Hant-TW-variant1",
                "zh-Hant-TW",
                "zh-Hant",
                "zh"
            ]
        );
        assert_eq!(
            GaussianPortableLocale::parse("es-419")
                .unwrap()
                .fallback_chain()
                .iter()
                .map(GaussianPortableLocale::as_str)
                .collect::<Vec<_>>(),
            ["es-419", "es"]
        );
    }

    #[test]
    fn localized_guide_is_complete_strict_and_resolves_without_structural_fallback() {
        let mut package = guide_package();
        let localization = guide_localization(
            "zh-Hans",
            vec![GaussianPackageMarkerContent::paragraph("雕刻细节。").unwrap()],
        );
        package
            .set_localizations(
                GaussianPortableLocale::parse("en-US").unwrap(),
                vec![localization],
            )
            .unwrap();

        let resolved = package
            .resolve_localization_tag("zh-Hans-CN-variant1")
            .unwrap();
        assert_eq!(resolved.requested_locale().as_str(), "zh-Hans-CN-variant1");
        assert_eq!(resolved.resolved_locale().as_str(), "zh-Hans");
        assert!(!resolved.is_default_locale());
        let localized_view = resolved.view("hero").unwrap();
        assert_eq!(localized_view.label(), Some("入口"));
        assert_eq!(
            localized_view.view().position().map(f32::to_bits),
            [0.0_f32, 1.0, 3.0].map(f32::to_bits),
        );
        assert_eq!(
            localized_view.view().thumbnail_id(),
            Some("view.hero.thumbnail")
        );
        let localized_marker = resolved.marker("door").unwrap();
        assert_eq!(localized_marker.label(), Some("木门"));
        assert_eq!(
            localized_marker.marker().anchor().map(f32::to_bits),
            [2.0_f32, 0.5, 0.0].map(f32::to_bits),
        );
        assert_eq!(localized_marker.marker().view_id(), "marker-door");
        assert_eq!(
            localized_marker.content(),
            [GaussianPackageMarkerContent::Paragraph {
                text: "雕刻细节。".into()
            }]
        );
        let localized_tour = resolved.tour("intro").unwrap();
        assert_eq!(localized_tour.label(), None);
        assert_eq!(
            localized_tour.tour().stops(),
            package.tour("intro").unwrap().stops()
        );

        let default = package.resolve_localization_tag("fr-CA").unwrap();
        assert!(default.is_default_locale());
        assert_eq!(default.resolved_locale().as_str(), "en-US");
        assert_eq!(
            default.marker("door").unwrap().content(),
            package.marker("door").unwrap().content()
        );

        let canonical = package.to_json_pretty().unwrap();
        assert!(canonical.contains(r#""defaultLocale": "en-US""#));
        let canonical_value: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        let marker_door_view = canonical_value["localizations"][0]["views"]
            .as_array()
            .unwrap()
            .iter()
            .find(|view| view["id"] == "marker-door")
            .unwrap();
        assert!(marker_door_view.as_object().unwrap().contains_key("label"));
        assert!(marker_door_view["label"].is_null());
        assert!(
            canonical_value["localizations"][0]["tours"][0]
                .as_object()
                .unwrap()
                .contains_key("label")
        );
        assert!(canonical_value["localizations"][0]["tours"][0]["label"].is_null());
        assert_eq!(
            parse_gaussian_package(canonical.as_bytes())
                .unwrap()
                .to_json_pretty()
                .unwrap(),
            canonical
        );

        let mut missing_view: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        missing_view["localizations"][0]["views"]
            .as_array_mut()
            .unwrap()
            .pop();
        let error =
            parse_gaussian_package(&serde_json::to_vec(&missing_view).unwrap()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/localizations/0/views");

        let mut structural_override: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        structural_override["localizations"][0]["views"][0]["position"] =
            serde_json::json!([0, 0, 0]);
        assert_eq!(
            parse_gaussian_package(&serde_json::to_vec(&structural_override).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );

        let mut missing_explicit_label: serde_json::Value =
            serde_json::from_str(&canonical).unwrap();
        missing_explicit_label["localizations"][0]["markers"][0]
            .as_object_mut()
            .unwrap()
            .remove("label");
        assert_eq!(
            parse_gaussian_package(&serde_json::to_vec(&missing_explicit_label).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );
    }

    #[test]
    fn localized_media_is_in_the_same_authenticated_closure() {
        let mut package = guide_package();
        package.resources.push(
            GaussianPackageResource::new("media.zh", "guide/zh-door.webp", 1, digest('d')).unwrap(),
        );
        let mut media = package.media.clone();
        media.push(GaussianPackageMedia::image_webp("marker.zh.photo", 1, 1, "media.zh").unwrap());
        let localization = guide_localization(
            "zh-CN",
            vec![
                GaussianPackageMarkerContent::image("marker.zh.photo", "木门特写").unwrap(),
                GaussianPackageMarkerContent::link("详情", "https://example.com/zh/door").unwrap(),
            ],
        );
        package
            .set_localized_scene_guide(
                media,
                package.default_view.clone(),
                package.listed_views.clone(),
                package.views.clone(),
                package.markers.clone(),
                package.tours.clone(),
                GaussianPortableLocale::parse("en").unwrap(),
                vec![localization],
            )
            .unwrap();
        assert!(package.media_by_id("marker.zh.photo").is_some());
        assert_eq!(
            package
                .resolve_localization_tag("zh-CN")
                .unwrap()
                .marker("door")
                .unwrap()
                .content()[0],
            GaussianPackageMarkerContent::Image {
                media: "marker.zh.photo".into(),
                alt: "木门特写".into()
            }
        );

        let before = package.clone();
        let missing_media = guide_localization(
            "zh-CN",
            vec![GaussianPackageMarkerContent::image("missing", "木门特写").unwrap()],
        );
        let error = package
            .set_localizations(
                GaussianPortableLocale::parse("en").unwrap(),
                vec![missing_media],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(
            error.pointer(),
            "/localizations/0/markers/0/content/0/media"
        );
        assert_eq!(package, before);
    }

    #[test]
    fn package_locale_and_manifest_budgets_are_bounded() {
        assert_eq!(GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES, 8 * 1024 * 1024);
        let mut package = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
        ]);
        let tags = [
            "aa", "ab", "ac", "ad", "ae", "af", "ag", "ah", "ai", "aj", "ak", "al", "am", "an",
            "ao",
        ];
        let localizations = tags
            .iter()
            .rev()
            .map(|locale| {
                GaussianPackageLocalization::new(
                    GaussianPortableLocale::parse(*locale).unwrap(),
                    vec![],
                    vec![],
                    vec![],
                )
                .unwrap()
            })
            .collect();
        package
            .set_localizations(GaussianPortableLocale::parse("und").unwrap(), localizations)
            .unwrap();
        assert_eq!(package.localizations().len(), 15);
        assert_eq!(package.localizations()[0].locale().as_str(), "aa");
        assert_eq!(package.localizations()[14].locale().as_str(), "ao");

        let mut too_many = package.localizations().to_vec();
        too_many.push(
            GaussianPackageLocalization::new(
                GaussianPortableLocale::parse("ap").unwrap(),
                vec![],
                vec![],
                vec![],
            )
            .unwrap(),
        );
        let error = package
            .set_localizations(GaussianPortableLocale::parse("und").unwrap(), too_many)
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/localizations");
        assert_eq!(package.localizations().len(), 15);

        let oversized = vec![b' '; GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES + 1];
        let error = parse_gaussian_package(&oversized).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/");
    }

    #[test]
    fn default_package_is_byte_stable_schema_v017_and_reopens_canonically() {
        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let package = GaussianPackage::new(
            content,
            vec![GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap()],
        )
        .unwrap();
        let canonical = package.to_json_pretty().unwrap();
        let expected = format!(
            concat!(
                "{{\n",
                "  \"kind\": \"myth.gaussian-package\",\n",
                "  \"schemaVersion\": \"0.17\",\n",
                "  \"resources\": [\n",
                "    {{\n",
                "      \"id\": \"visual\",\n",
                "      \"uri\": \"scene.ply\",\n",
                "      \"byteLength\": 1,\n",
                "      \"sha256\": \"{}\"\n",
                "    }}\n",
                "  ],\n",
                "  \"content\": {{\n",
                "    \"entry\": \"visual\",\n",
                "    \"format\": \"ply\"\n",
                "  }},\n",
                "  \"media\": [],\n",
                "  \"defaultLocale\": \"und\",\n",
                "  \"listedViews\": [],\n",
                "  \"markers\": [],\n",
                "  \"tours\": [],\n",
                "  \"localizations\": []\n",
                "}}\n"
            ),
            digest('a')
        );
        assert_eq!(canonical, expected);

        let parsed = parse_gaussian_package(canonical.as_bytes()).unwrap();
        assert_eq!(parsed.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
        assert_eq!(parsed.to_json_pretty().unwrap(), canonical);

        for required in ["defaultLocale", "localizations"] {
            let mut missing: serde_json::Value = serde_json::from_str(&canonical).unwrap();
            missing.as_object_mut().unwrap().remove(required);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "{required} must be required in Package 0.17"
            );
        }

        let retired = canonical.replace(r#""schemaVersion": "0.17""#, r#""schemaVersion": "0.16""#);
        let error = parse_gaussian_package(retired.as_bytes()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::UnsupportedVersion);
        assert_eq!(error.pointer(), "/schemaVersion");
    }

    #[test]
    fn valid_package_round_trips_to_one_canonical_byte_sequence() {
        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let resources = vec![
            GaussianPackageResource::new("legal.license", "legal/LICENSE.txt", 4, digest('e'))
                .unwrap(),
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new(
                "nav.collision",
                "companions/scene.voxel.zip",
                2,
                digest('b'),
            )
            .unwrap(),
            GaussianPackageResource::new(
                "legal.attribution",
                "legal/ATTRIBUTION.md",
                3,
                digest('d'),
            )
            .unwrap(),
        ];
        let mut package = GaussianPackage::new(content, resources).unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::collision(
                    "nav.collision",
                    GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        package
            .set_attachments(vec![
                GaussianPackageAttachment::new(
                    GaussianPackageAttachmentKind::License,
                    "legal.license",
                )
                .unwrap(),
                GaussianPackageAttachment::new(
                    GaussianPackageAttachmentKind::Attribution,
                    "legal.attribution",
                )
                .unwrap(),
            ])
            .unwrap();
        let mut view = GaussianPackageView::new(
            "hero",
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        view.set_focus(Some([1.0, 2.0, 0.0])).unwrap();
        package.upsert_view(view, true).unwrap();
        let visual_build_key =
            GaussianVisualBuildKey::new(digest('d'), digest('e'), digest('f')).unwrap();
        assert_eq!(
            visual_build_key.sha256(),
            "f8f19c07218e5ee66d2a450a7c8b20a9a95d6dfbcb6cc0e6597aa5b56ea6a24a"
        );
        let package_build_key = GaussianPackageBuildKey::new(
            digest('c'),
            visual_build_key.sha256(),
            digest('b'),
            digest('a'),
        )
        .unwrap();
        assert_eq!(
            package_build_key.sha256(),
            "c6ba6fd63681ae9baec640f10c7f002ca1c21dfffbf9a314d721a17804b56d2d"
        );
        let provenance =
            GaussianPackageProvenance::new(visual_build_key.clone(), package_build_key.clone())
                .unwrap();
        package.set_provenance(Some(provenance)).unwrap();

        let first = package.to_json_pretty().unwrap();
        let parsed = parse_gaussian_package(first.as_bytes()).unwrap();
        let second = parsed.to_json_pretty().unwrap();

        assert_eq!(first, second);
        assert!(first.ends_with('\n'));
        assert!(first.contains(r#""schemaVersion": "0.17""#));
        let retired = first.replace(r#""schemaVersion": "0.17""#, r#""schemaVersion": "0.16""#);
        let error =
            parse_gaussian_package(retired.as_bytes()).expect_err("Package schema 0.16 is retired");
        assert_eq!(error.code(), GaussianPackageErrorCode::UnsupportedVersion);
        assert_eq!(error.pointer(), "/schemaVersion");
        assert_eq!(parsed.resources()[0].id(), "legal.attribution");
        assert_eq!(
            parsed.companions()[0].kind(),
            GaussianPackageCompanionKind::Collision
        );
        assert_eq!(
            parsed.attachments()[0].kind(),
            GaussianPackageAttachmentKind::Attribution
        );
        assert_eq!(parsed.default_view_id(), Some("hero"));
        let parsed_provenance = parsed.provenance().unwrap();
        assert_eq!(parsed_provenance.visual_build_key(), &visual_build_key);
        assert_eq!(parsed_provenance.package_build_key(), &package_build_key);

        let compatibility_content = GaussianPackageContent::streamed_sog_compatible(
            "visual",
            GaussianStreamedSogCompatibility::PlayCanvasCompat,
        )
        .unwrap();
        let compatibility_package = GaussianPackage::new(
            compatibility_content,
            vec![GaussianPackageResource::new("visual", "lod-meta.json", 1, digest('c')).unwrap()],
        )
        .unwrap();
        let compatibility_json = compatibility_package.to_json_pretty().unwrap();
        let reparsed = parse_gaussian_package(compatibility_json.as_bytes()).unwrap();
        assert_eq!(
            reparsed
                .content()
                .decoder_options()
                .and_then(GaussianPackageDecoderOptions::streamed_sog_compatibility),
            Some(GaussianStreamedSogCompatibility::PlayCanvasCompat)
        );
    }

    #[test]
    fn portable_scene_guide_round_trips_with_explicit_narrative_order() {
        let package = guide_package();
        assert_eq!(
            package
                .media()
                .iter()
                .map(GaussianPackageMedia::id)
                .collect::<Vec<_>>(),
            ["marker.photo", "view.hero.thumbnail"]
        );
        assert_eq!(
            package
                .views()
                .iter()
                .map(GaussianPackageView::id)
                .collect::<Vec<_>>(),
            ["detail", "hero", "marker-door"]
        );
        assert_eq!(package.listed_view_ids(), ["detail", "hero"]);
        assert_eq!(package.default_view_id(), Some("hero"));
        assert_eq!(package.view("marker-door").unwrap().thumbnail_id(), None);
        assert_eq!(
            package.view("hero").unwrap().thumbnail_id(),
            Some("view.hero.thumbnail")
        );
        assert_eq!(package.marker("door").unwrap().view_id(), "marker-door");
        let tour = package.tour("intro").unwrap();
        assert_eq!(tour.repeat(), GaussianPackageTourRepeat::Loop);
        assert_eq!(tour.stops().len(), 3);
        assert_eq!(tour.stops()[0].dwell_milliseconds(), 3_000);
        assert_eq!(
            tour.stops()[1].transition(),
            GaussianPackageTourTransition::Instant
        );

        let canonical = package.to_json_pretty().unwrap();
        let parsed = parse_gaussian_package(canonical.as_bytes()).unwrap();
        assert_eq!(parsed, package);
        assert_eq!(parsed.to_json_pretty().unwrap(), canonical);
        assert!(canonical.contains(r#""mediaType": "image/webp""#));
        assert!(canonical.contains(r#""listedViews": ["#));
        assert!(canonical.contains(r#""type": "paragraph""#));
        assert!(canonical.contains(r#""type": "marker""#));
        assert!(canonical.contains(r#""repeat": "loop""#));
        assert!(canonical.contains(r#""dwellMilliseconds": 8000"#));
        assert!(canonical.contains(r#""transition": "instant""#));
        assert!(canonical.contains(concat!(
            "        {\n",
            "          \"type\": \"view\",\n",
            "          \"view\": \"hero\",\n",
            "          \"dwellMilliseconds\": 3000,\n",
            "          \"transition\": \"smooth\"\n",
            "        }"
        )));
        let canonical_value: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        assert_eq!(
            canonical_value["tours"][0],
            serde_json::json!({
                "id": "intro",
                "repeat": "loop",
                "stops": [
                    {
                        "type": "view",
                        "view": "hero",
                        "dwellMilliseconds": 3_000,
                        "transition": "smooth"
                    },
                    {
                        "type": "marker",
                        "marker": "door",
                        "dwellMilliseconds": 8_000,
                        "transition": "instant"
                    },
                    {
                        "type": "view",
                        "view": "detail",
                        "dwellMilliseconds": 5_000,
                        "transition": "smooth"
                    }
                ]
            })
        );

        for required in ["media", "listedViews", "markers", "tours"] {
            let mut missing_required: serde_json::Value = serde_json::from_str(&canonical).unwrap();
            missing_required.as_object_mut().unwrap().remove(required);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing_required).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "{required} must remain required in Package 0.17"
            );
        }

        let mut unknown_nested: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        unknown_nested["media"][0]["futureField"] = serde_json::json!(true);
        assert_eq!(
            parse_gaussian_package(&serde_json::to_vec(&unknown_nested).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );

        let mut raw_html: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        raw_html["markers"][0]["content"][0] =
            serde_json::json!({"type":"html","html":"<script>alert(1)</script>"});
        assert_eq!(
            parse_gaussian_package(&serde_json::to_vec(&raw_html).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );
    }

    #[test]
    fn tour_pacing_is_required_bounded_closed_and_repeatable() {
        assert_eq!(GaussianPackageTourRepeat::None.as_str(), "none");
        assert_eq!(GaussianPackageTourRepeat::Loop.as_str(), "loop");
        assert_eq!(GaussianPackageTourTransition::Smooth.as_str(), "smooth");
        assert_eq!(GaussianPackageTourTransition::Instant.as_str(), "instant");

        for dwell_milliseconds in [
            GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS,
            GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS,
        ] {
            assert!(
                GaussianPackageTourStop::view(
                    "hero",
                    dwell_milliseconds,
                    GaussianPackageTourTransition::Smooth,
                )
                .is_ok()
            );
        }
        for dwell_milliseconds in [
            GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS - 1,
            GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS + 1,
        ] {
            let error = GaussianPackageTourStop::marker(
                "door",
                dwell_milliseconds,
                GaussianPackageTourTransition::Instant,
            )
            .unwrap_err();
            assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
            assert_eq!(error.pointer(), "/tours/0/stops/0/dwellMilliseconds");
        }

        let repeated = GaussianPackageTour::new(
            "repeatable",
            GaussianPackageTourRepeat::None,
            vec![
                GaussianPackageTourStop::view(
                    "hero",
                    1_000,
                    GaussianPackageTourTransition::Instant,
                )
                .unwrap(),
                GaussianPackageTourStop::view(
                    "hero",
                    60_000,
                    GaussianPackageTourTransition::Smooth,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        assert_eq!(repeated.stops().len(), 2);
        let mut repeated_package = guide_package();
        let media = repeated_package.media().to_vec();
        let default_view = repeated_package.default_view_id().map(ToOwned::to_owned);
        let listed_views = repeated_package.listed_view_ids().to_vec();
        let views = repeated_package.views().to_vec();
        let markers = repeated_package.markers().to_vec();
        repeated_package
            .set_scene_guide(
                media,
                default_view,
                listed_views,
                views,
                markers,
                vec![repeated],
            )
            .unwrap();
        assert_eq!(repeated_package.tours()[0].stops().len(), 2);

        let canonical = guide_package().to_json_pretty().unwrap();
        let canonical_value: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        for field in ["repeat", "stops"] {
            let mut missing = canonical_value.clone();
            missing["tours"][0].as_object_mut().unwrap().remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "Tour {field} must be required"
            );
        }
        for field in ["dwellMilliseconds", "transition"] {
            let mut missing = canonical_value.clone();
            missing["tours"][0]["stops"][0]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "Tour stop {field} must be required"
            );
        }

        for invalid_repeat in ["once", "forever", ""] {
            let mut invalid = canonical_value.clone();
            invalid["tours"][0]["repeat"] = serde_json::json!(invalid_repeat);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&invalid).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson
            );
        }
        for invalid_transition in ["cut", "default", ""] {
            let mut invalid = canonical_value.clone();
            invalid["tours"][0]["stops"][0]["transition"] = serde_json::json!(invalid_transition);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&invalid).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson
            );
        }
        for invalid_dwell in [serde_json::json!(999), serde_json::json!(60_001)] {
            let mut invalid = canonical_value.clone();
            invalid["tours"][0]["stops"][0]["dwellMilliseconds"] = invalid_dwell;
            let error = parse_gaussian_package(&serde_json::to_vec(&invalid).unwrap()).unwrap_err();
            assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
            assert_eq!(error.pointer(), "/tours/0/stops/0/dwellMilliseconds");
        }
        for non_integer_dwell in [
            serde_json::json!(-1_000),
            serde_json::json!(1_000.5),
            serde_json::json!("1000"),
        ] {
            let mut invalid = canonical_value.clone();
            invalid["tours"][0]["stops"][0]["dwellMilliseconds"] = non_integer_dwell;
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&invalid).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson
            );
        }

        let retired = canonical.replace(r#""schemaVersion": "0.17""#, r#""schemaVersion": "0.16""#);
        let error = parse_gaussian_package(retired.as_bytes()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::UnsupportedVersion);
        assert_eq!(error.pointer(), "/schemaVersion");
    }

    #[test]
    fn portable_media_references_and_quotas_fail_closed_transactionally() {
        assert_eq!(GAUSSIAN_PACKAGE_MAX_RESOURCES, 1_024);
        let mut too_many_resources =
            vec![GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap()];
        for index in 0..GAUSSIAN_PACKAGE_MAX_RESOURCES {
            too_many_resources.push(
                GaussianPackageResource::new(
                    format!("extra-{index}"),
                    format!("extra/{index}.bin"),
                    1,
                    digest('b'),
                )
                .unwrap(),
            );
        }
        let error = GaussianPackage::new(
            GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap(),
            too_many_resources,
        )
        .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/resources");

        let mut package = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new("media.one", "guide/one.webp", 1, digest('b')).unwrap(),
        ]);
        let orphan = GaussianPackageMedia::image_webp("orphan", 1, 1, "media.one").unwrap();
        let error = package
            .set_scene_guide(vec![orphan], None, vec![], vec![], vec![], vec![])
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(error.pointer(), "/media/0/id");
        assert!(package.media().is_empty());

        let mut missing_thumbnail = GaussianPackageView::new(
            "hero",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        missing_thumbnail
            .set_thumbnail(Some("missing.thumbnail".into()))
            .unwrap();
        let error = package
            .set_scene_guide(
                vec![],
                Some("hero".into()),
                vec![],
                vec![missing_thumbnail],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(error.pointer(), "/views/0/thumbnail");

        let mut alias_package = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new(
                "media.shared",
                "guide/shared.webp",
                GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES,
                digest('b'),
            )
            .unwrap(),
        ]);
        let error = alias_package
            .set_scene_guide(
                vec![
                    GaussianPackageMedia::image_webp("first", 512, 288, "media.shared").unwrap(),
                    GaussianPackageMedia::image_webp("second", 512, 288, "media.shared").unwrap(),
                ],
                None,
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::DuplicateId);
        assert_eq!(error.pointer(), "/media/1/resource");

        let descriptor = GaussianPackageMedia::image_webp("item", 1, 1, "media.shared").unwrap();
        let error = alias_package
            .set_scene_guide(
                vec![descriptor; GAUSSIAN_PACKAGE_MAX_MEDIA + 1],
                None,
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/media");

        let mut oversized_generic = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new(
                "media.large",
                "guide/large.webp",
                GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES + 1,
                digest('b'),
            )
            .unwrap(),
        ]);
        let error = oversized_generic
            .set_scene_guide(
                vec![
                    GaussianPackageMedia::image_webp("large", 2_048, 2_048, "media.large").unwrap(),
                ],
                None,
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/media/0/resource");

        let mut wrong_extension = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new("media.png", "guide/image.png", 1, digest('b')).unwrap(),
        ]);
        let error = wrong_extension
            .set_scene_guide(
                vec![GaussianPackageMedia::image_webp("image", 1, 1, "media.png").unwrap()],
                None,
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/media/0/mediaType");

        let mut oversized_thumbnail = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
            GaussianPackageResource::new(
                "media.hero",
                "guide/hero.webp",
                GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES + 1,
                digest('b'),
            )
            .unwrap(),
        ]);
        let mut hero = GaussianPackageView::new(
            "hero",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        hero.set_thumbnail(Some("hero.thumbnail".into())).unwrap();
        let error = oversized_thumbnail
            .set_scene_guide(
                vec![
                    GaussianPackageMedia::image_webp("hero.thumbnail", 512, 288, "media.hero")
                        .unwrap(),
                ],
                Some("hero".into()),
                vec!["hero".into()],
                vec![hero],
                vec![],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/views/0/thumbnail");

        assert!(
            GaussianPackageMedia::image_webp(
                "maximum",
                GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION,
                GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION,
                "media.one",
            )
            .is_ok()
        );
        assert!(
            GaussianPackageMedia::image_webp(
                "too-wide",
                GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION + 1,
                1,
                "media.one",
            )
            .is_err()
        );
    }

    #[test]
    fn aggregate_media_limit_counts_each_one_to_one_catalog_member() {
        let mut resources =
            vec![GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap()];
        let mut media = Vec::new();
        let mut markers = Vec::new();
        for index in 0..9 {
            let resource_id = format!("media.item-{index}");
            resources.push(
                GaussianPackageResource::new(
                    resource_id.clone(),
                    format!("guide/item-{index}.webp"),
                    GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES,
                    digest(char::from(b'0' + index as u8)),
                )
                .unwrap(),
            );
            let media_id = format!("item-{index}");
            media.push(
                GaussianPackageMedia::image_webp(media_id.clone(), 2_048, 1_024, resource_id)
                    .unwrap(),
            );
            markers.push(
                GaussianPackageMarker::new(
                    format!("marker-{index}"),
                    [index as f32, 0.0, 0.0],
                    "hero",
                    vec![
                        GaussianPackageMarkerContent::image(media_id, format!("Image {index}"))
                            .unwrap(),
                    ],
                )
                .unwrap(),
            );
        }
        let mut package = basic_package_with_resources(resources);
        let hero = GaussianPackageView::new(
            "hero",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        package
            .set_scene_guide(
                media[..8].to_vec(),
                Some("hero".into()),
                vec![],
                vec![hero.clone()],
                markers[..8].to_vec(),
                vec![],
            )
            .unwrap();
        assert_eq!(package.media().len(), 8);
        let error = package
            .set_scene_guide(
                media,
                Some("hero".into()),
                vec![],
                vec![hero],
                markers,
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::LimitExceeded);
        assert_eq!(error.pointer(), "/media");
        assert_eq!(package.media().len(), 8);
    }

    #[test]
    fn marker_content_and_ordering_enforce_bounded_safe_shapes() {
        assert!(GaussianPackageMarkerContent::paragraph("x".repeat(MAX_MARKER_TEXT_BYTES)).is_ok());
        assert!(
            GaussianPackageMarkerContent::paragraph("x".repeat(MAX_MARKER_TEXT_BYTES + 1)).is_err()
        );
        assert!(
            GaussianPackageMarkerContent::image("photo", "x".repeat(MAX_MARKER_ALT_TEXT_BYTES))
                .is_ok()
        );
        assert!(GaussianPackageMarkerContent::image("photo", "").is_err());
        assert_eq!(
            GaussianPackageMarkerContent::link("HTTP", "http://example.com")
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::UnsafeUri
        );
        assert!(GaussianPackageMarkerContent::link("HTTPS", "https://example.com/path").is_ok());
        assert!(
            GaussianPackageMarkerContent::link("Credentials", "https://user@example.com").is_err()
        );
        let prefix = "https://example.com/";
        assert!(
            GaussianPackageMarkerContent::link(
                "Maximum URL",
                format!(
                    "{prefix}{}",
                    "a".repeat(MAX_MARKER_LINK_HREF_BYTES - prefix.len())
                ),
            )
            .is_ok()
        );
        assert!(
            GaussianPackageMarkerContent::link(
                "Oversized URL",
                format!(
                    "{prefix}{}",
                    "a".repeat(MAX_MARKER_LINK_HREF_BYTES + 1 - prefix.len())
                ),
            )
            .is_err()
        );

        let mut package = basic_package_with_resources(vec![
            GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
        ]);
        let hero = GaussianPackageView::new(
            "hero",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        let error = package
            .set_views_with_order(
                Some("hero".into()),
                vec!["hero".into(), "hero".into()],
                vec![hero.clone()],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::DuplicateId);
        assert!(package.views().is_empty());

        let missing_view_marker = GaussianPackageMarker::new(
            "missing-view",
            [0.0, 0.0, 0.0],
            "other",
            vec![GaussianPackageMarkerContent::paragraph("Text").unwrap()],
        )
        .unwrap();
        let error = package
            .set_scene_guide(
                vec![],
                Some("hero".into()),
                vec![],
                vec![hero],
                vec![missing_view_marker],
                vec![],
            )
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(error.pointer(), "/markers/0/view");
    }

    #[test]
    fn spz_frame_schema_records_only_the_resolved_source_contract() {
        for (frame, serialized) in [
            (GaussianSpzFrame::Tagged, "tagged"),
            (GaussianSpzFrame::Rub, "rub"),
            (GaussianSpzFrame::Rdf, "rdf"),
        ] {
            let content = GaussianPackageContent::spz("visual", frame).unwrap();
            let package = GaussianPackage::new(
                content,
                vec![GaussianPackageResource::new("visual", "scene.spz", 1, digest('a')).unwrap()],
            )
            .unwrap();
            let json = package.to_json_pretty().unwrap();
            assert!(json.contains(&format!(r#""spzFrame": "{serialized}""#)));
            assert!(!json.contains("spzUntaggedSourceFrame"));

            let reparsed = parse_gaussian_package(json.as_bytes()).unwrap();
            assert_eq!(
                reparsed
                    .content()
                    .decoder_options()
                    .and_then(GaussianPackageDecoderOptions::spz_frame),
                Some(frame)
            );
        }

        let missing =
            GaussianPackageContent::new("visual", GaussianContentFormat::SpzV4).unwrap_err();
        assert_eq!(missing.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(missing.pointer(), "/content/decoderOptions/spzFrame");

        let content = GaussianPackageContent::spz("visual", GaussianSpzFrame::Rub).unwrap();
        let package = GaussianPackage::new(
            content,
            vec![GaussianPackageResource::new("visual", "scene.spz", 1, digest('a')).unwrap()],
        )
        .unwrap();
        let current = package.to_json_pretty().unwrap();
        assert!(current.contains(r#""schemaVersion": "0.17""#));
        let legacy_field = current.replace(
            r#""spzFrame": "rub""#,
            r#""spzUntaggedSourceFrame": "official-rub""#,
        );
        assert_eq!(
            parse_gaussian_package(legacy_field.as_bytes())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );
        for legacy_value in ["official-rub", "splat-transform-raw-rdf"] {
            let legacy_value = current.replace(
                r#""spzFrame": "rub""#,
                &format!(r#""spzFrame": "{legacy_value}""#),
            );
            assert_eq!(
                parse_gaussian_package(legacy_value.as_bytes())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson
            );
        }
    }

    #[test]
    fn camera_view_handoff_is_canonical_and_strictly_current_only() {
        let mut hero = GaussianPackageView::new(
            "hero",
            [0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(48.0).unwrap(),
        )
        .unwrap();
        hero.set_thumbnail(Some("view.hero.thumbnail".into()))
            .unwrap();
        let detail = GaussianPackageView::new(
            "detail",
            [1.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(55.0).unwrap(),
        )
        .unwrap();
        let mut captured = GaussianPackageView::new(
            "viewer-current",
            [2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(60.0).unwrap(),
        )
        .unwrap();
        captured.set_focus(Some([2.0, 3.0, 0.0])).unwrap();
        let handoff = GaussianPackageViewHandoff::new(
            digest('a'),
            digest('b'),
            Some("hero".to_string()),
            vec!["hero".into(), "detail".into()],
            vec![hero, detail],
            captured,
        )
        .unwrap();

        let first = handoff.to_json_pretty().unwrap();
        let parsed = parse_gaussian_package_view_handoff(first.as_bytes()).unwrap();
        assert_eq!(GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION, "0.2");
        assert_eq!(parsed.to_json_pretty().unwrap(), first);
        assert_eq!(parsed.active_views()[0].id(), "detail");
        assert_eq!(parsed.active_views()[1].id(), "hero");
        assert_eq!(parsed.active_listed_view_ids(), ["hero", "detail"]);
        assert_eq!(
            parsed.active_views()[1].thumbnail_id(),
            Some("view.hero.thumbnail")
        );
        assert_eq!(parsed.captured_view().thumbnail_id(), None);
        assert!(first.ends_with('\n'));
        assert!(!first.contains("defaultLocale"));
        assert!(!first.contains("localizations"));

        let mut invalid_capture = parsed.captured_view().clone();
        invalid_capture
            .set_thumbnail(Some("view.hero.thumbnail".into()))
            .unwrap();
        let error = GaussianPackageViewHandoff::new(
            digest('a'),
            digest('b'),
            Some("hero".into()),
            parsed.active_listed_view_ids().to_vec(),
            parsed.active_views().to_vec(),
            invalid_capture,
        )
        .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/capturedView/thumbnail");

        let mut missing_listed: serde_json::Value = serde_json::from_str(&first).unwrap();
        missing_listed
            .as_object_mut()
            .unwrap()
            .remove("activeListedViews");
        assert_eq!(
            parse_gaussian_package_view_handoff(&serde_json::to_vec(&missing_listed).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );

        let mut dangling_listed: serde_json::Value = serde_json::from_str(&first).unwrap();
        dangling_listed["activeListedViews"] = serde_json::json!(["missing"]);
        let error =
            parse_gaussian_package_view_handoff(&serde_json::to_vec(&dangling_listed).unwrap())
                .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(error.pointer(), "/activeListedViews/0");

        let mut unknown: serde_json::Value = serde_json::from_str(&first).unwrap();
        unknown["futureField"] = serde_json::json!(true);
        assert_eq!(
            parse_gaussian_package_view_handoff(&serde_json::to_vec(&unknown).unwrap())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );

        let duplicate = first.replacen(
            r#""packageRecipeSha256":"#,
            &format!(
                r#""packageRecipeSha256":"{}","packageRecipeSha256":"#,
                digest('a')
            ),
            1,
        );
        assert_eq!(
            parse_gaussian_package_view_handoff(duplicate.as_bytes())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::InvalidJson
        );

        let mut package = guide_package();
        let visual_key =
            GaussianVisualBuildKey::new(digest('c'), digest('d'), digest('e')).unwrap();
        let package_key = GaussianPackageBuildKey::new(
            digest('a'),
            visual_key.sha256(),
            digest('f'),
            digest('1'),
        )
        .unwrap();
        package
            .set_provenance(Some(
                GaussianPackageProvenance::new(visual_key, package_key).unwrap(),
            ))
            .unwrap();
        let replacement = GaussianPackageView::new(
            "hero",
            [9.0, 8.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(60.0).unwrap(),
        )
        .unwrap();
        let from_package = GaussianPackageViewHandoff::from_package(&package, replacement).unwrap();
        assert_eq!(
            from_package.package_build_key_sha256(),
            package.provenance().unwrap().package_build_key().sha256()
        );
        assert_eq!(from_package.active_listed_view_ids(), ["detail", "hero"]);
        assert_eq!(
            from_package
                .active_views()
                .iter()
                .find(|view| view.id() == "hero")
                .unwrap()
                .thumbnail_id(),
            Some("view.hero.thumbnail")
        );
        assert_eq!(from_package.captured_view().thumbnail_id(), None);
        let reopened =
            parse_gaussian_package_view_handoff(from_package.to_json_pretty().unwrap().as_bytes())
                .unwrap();
        assert_eq!(reopened, from_package);

        let future = first.replace(r#""schemaVersion": "0.2""#, r#""schemaVersion": "1.0""#);
        assert_eq!(
            parse_gaussian_package_view_handoff(future.as_bytes())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::UnsupportedVersion
        );
    }

    #[test]
    fn provenance_keys_are_current_role_typed_and_profiles_are_current_only() {
        assert_eq!(GAUSSIAN_PACKAGE_SCHEMA_VERSION, "0.17");
        assert_eq!(
            GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE,
            "myth.gaussian-package-build-identity.v0.7"
        );
        assert_eq!(
            GAUSSIAN_VISUAL_BUILD_KEY_PROFILE,
            "myth.gaussian-visual-build-identity.v0.4"
        );

        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let resource = GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap();
        let mut package = GaussianPackage::new(content, vec![resource]).unwrap();
        let visual_key =
            GaussianVisualBuildKey::new(digest('b'), digest('c'), digest('d')).unwrap();
        let package_key = GaussianPackageBuildKey::new(
            digest('e'),
            visual_key.sha256(),
            digest('f'),
            digest('a'),
        )
        .unwrap();
        package
            .set_provenance(Some(
                GaussianPackageProvenance::new(visual_key.clone(), package_key).unwrap(),
            ))
            .unwrap();

        let mut old_visual_profile: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();
        old_visual_profile["provenance"]["visualBuildKey"]["profile"] =
            serde_json::json!("myth.gaussian-visual-build-identity.v0.3");
        let error = parse_gaussian_package(
            serde_json::to_string(&old_visual_profile)
                .unwrap()
                .as_bytes(),
        )
        .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/provenance/visualBuildKey/profile");

        let mut old_package_profile: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();
        old_package_profile["provenance"]["packageBuildKey"]["profile"] =
            serde_json::json!("myth.gaussian-package-build-identity.v0.6");
        let error = parse_gaussian_package(
            serde_json::to_string(&old_package_profile)
                .unwrap()
                .as_bytes(),
        )
        .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/provenance/packageBuildKey/profile");

        let mut swapped: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();
        swapped["provenance"]["visualBuildKey"]["profile"] =
            serde_json::json!(GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE);
        let error = parse_gaussian_package(serde_json::to_string(&swapped).unwrap().as_bytes())
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/provenance/visualBuildKey/profile");

        let mut mismatched: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();
        let other_visual =
            GaussianVisualBuildKey::new(digest('1'), digest('2'), digest('3')).unwrap();
        let other_package = GaussianPackageBuildKey::new(
            digest('e'),
            other_visual.sha256(),
            digest('f'),
            digest('a'),
        )
        .unwrap();
        mismatched["provenance"]["packageBuildKey"] = serde_json::to_value(other_package).unwrap();
        let error = parse_gaussian_package(serde_json::to_string(&mismatched).unwrap().as_bytes())
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(
            error.pointer(),
            "/provenance/packageBuildKey/visualBuildKeySha256"
        );
    }

    #[test]
    fn validator_rejects_unsafe_and_ambiguous_cross_references() {
        assert_eq!(
            GaussianPackageResource::new("visual", "../scene.ply", 1, digest('a'))
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::UnsafeUri
        );

        let invalid = format!(
            r#"{{
  "kind": "myth.gaussian-package",
  "schemaVersion": "0.15",
  "resources": [
    {{"id":"visual","uri":"scene.ply","byteLength":1,"sha256":"{}"}},
    {{"id":"other","uri":"SCENE.PLY","byteLength":1,"sha256":"{}"}}
  ],
  "content": {{"entry":"visual","format":"ply"}},
  "media": [],
  "defaultLocale": "und",
  "defaultView": "missing",
  "listedViews": [],
  "views": [
    {{
      "id":"hero",
      "position":[0,0,0],
      "rotation":[0,0,0,2],
      "projection":{{"type":"perspective","verticalFovDegrees":50}}
    }}
  ],
  "markers": [],
  "tours": [],
  "localizations": []
}}"#,
            digest('a'),
            digest('b')
        );
        let error = parse_gaussian_package(invalid.as_bytes()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::DuplicateId);
        assert_eq!(error.pointer(), "/resources/1/uri");

        let duplicate = br#"{
          "kind":"myth.gaussian-package",
          "kind":"myth.gaussian-package",
          "schemaVersion":"0.15"
        }"#;
        let duplicate_error = parse_gaussian_package(duplicate).unwrap_err();
        assert_eq!(
            duplicate_error.code(),
            GaussianPackageErrorCode::InvalidJson
        );
        assert!(
            duplicate_error
                .message()
                .contains("duplicate JSON object key")
        );

        let mut extreme_view = GaussianPackageView::new(
            "extreme",
            [f32::MAX, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(50.0).unwrap(),
        )
        .unwrap();
        assert!(extreme_view.set_focus(Some([-f32::MAX, 0.0, 0.0])).is_err());

        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let resources =
            vec![GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap()];
        let mut package = GaussianPackage::new(content, resources).unwrap();
        let missing_companion = GaussianPackageCompanion::collision(
            "missing.collision",
            GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
            GaussianPackageTransform::default(),
        )
        .unwrap();
        let error = package.set_companions(vec![missing_companion]).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert!(package.companions().is_empty());

        let missing_attachment =
            GaussianPackageAttachment::new(GaussianPackageAttachmentKind::License, "missing.legal")
                .unwrap();
        let error = package
            .set_attachments(vec![missing_attachment])
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert!(package.attachments().is_empty());

        let missing_packed_digest = GaussianPackageContent::new(
            "visual",
            GaussianContentFormat::MythGaussianStreamV013Packed,
        )
        .unwrap_err();
        assert_eq!(
            missing_packed_digest.code(),
            GaussianPackageErrorCode::InvalidValue
        );
        assert_eq!(
            missing_packed_digest.pointer(),
            "/content/packedIndexDigest"
        );

        let packed = GaussianPackageContent::myth_gaussian_stream_packed(
            "visual",
            GaussianPackageDigest::sha256(digest('f')).unwrap(),
        )
        .unwrap();
        let package = GaussianPackage::new(
            packed,
            vec![GaussianPackageResource::new("visual", "scene.mgs", 64, digest('a')).unwrap()],
        )
        .unwrap();
        let reparsed =
            parse_gaussian_package(package.to_json_pretty().unwrap().as_bytes()).unwrap();
        assert_eq!(
            reparsed
                .content()
                .packed_index_digest()
                .expect("packed content digest")
                .value(),
            digest('f')
        );
    }

    #[test]
    fn current_mgs_content_formats_preserve_schema_and_transport_routing() {
        let cases = [
            (
                "myth-gaussian-stream-v0.13-loose",
                GaussianContentFormat::MythGaussianStreamV013Loose,
                "0.13",
                true,
            ),
            (
                "myth-gaussian-stream-v0.13-packed",
                GaussianContentFormat::MythGaussianStreamV013Packed,
                "0.13",
                false,
            ),
        ];
        for (spelling, expected, schema, loose) in cases {
            let parsed = spelling.parse::<GaussianContentFormat>().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), spelling);
            assert_eq!(parsed.myth_gaussian_stream_schema_version(), Some(schema));
            assert_eq!(parsed.is_myth_gaussian_stream_loose(), loose);
            assert_eq!(parsed.is_myth_gaussian_stream_packed(), !loose);
        }
        for retired in [
            "myth-gaussian-stream-v0.12-loose",
            "myth-gaussian-stream-v0.12-packed",
            "myth-gaussian-stream-v0.11-loose",
            "myth-gaussian-stream-v0.11-packed",
            "myth-gaussian-stream-v0.10-loose",
            "myth-gaussian-stream-v0.10-packed",
            "myth-gaussian-stream-v0.9-loose",
            "myth-gaussian-stream-v0.9-packed",
            "myth-gaussian-stream-v0.8-loose",
            "myth-gaussian-stream-v0.8-packed",
            "myth-gaussian-stream-v0.7-loose",
            "myth-gaussian-stream-v0.7-packed",
            "myth-gaussian-stream-v0.6-loose",
            "myth-gaussian-stream-v0.6-packed",
            "myth-gaussian-stream-v0.5-loose",
            "myth-gaussian-stream-v0.5-packed",
        ] {
            assert!(retired.parse::<GaussianContentFormat>().is_err());
            assert!(
                serde_json::from_str::<GaussianContentFormat>(&format!("\"{retired}\"")).is_err()
            );
        }

        let packed = GaussianPackageContent::myth_gaussian_stream_packed(
            "visual",
            GaussianPackageDigest::sha256(digest('e')).unwrap(),
        )
        .unwrap();
        assert_eq!(
            packed.format(),
            GaussianContentFormat::MythGaussianStreamV013Packed
        );
        let package = GaussianPackage::new(
            packed,
            vec![GaussianPackageResource::new("visual", "scene.mgs", 64, digest('a')).unwrap()],
        )
        .unwrap();
        let reparsed =
            parse_gaussian_package(package.to_json_pretty().unwrap().as_bytes()).unwrap();
        assert_eq!(
            reparsed.content().format(),
            GaussianContentFormat::MythGaussianStreamV013Packed
        );
        let mut invalid_legacy: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();
        invalid_legacy["schemaVersion"] = serde_json::json!("0.8");
        let error = parse_gaussian_package(serde_json::to_vec(&invalid_legacy).unwrap().as_slice())
            .expect_err("pre-1.0 Package schemas are unsupported");
        assert_eq!(error.code(), GaussianPackageErrorCode::UnsupportedVersion);
        assert_eq!(error.pointer(), "/schemaVersion");
    }

    #[test]
    fn package_v017_mcs_companion_is_canonical_and_strictly_bound_to_mgs() {
        let transform =
            GaussianPackageTransform::new([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0])
                .unwrap();
        let companion = GaussianPackageCompanion::myth_collision_stream_v01_packed(
            "nav.collision",
            GaussianPackageDigest::sha256(digest('c')).unwrap(),
            transform,
        )
        .unwrap();
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new(
                "visual",
                GaussianContentFormat::MythGaussianStreamV013Loose,
            )
            .unwrap(),
            vec![
                GaussianPackageResource::new(
                    "visual",
                    "scene.myth-gaussian-stream.json",
                    64,
                    digest('a'),
                )
                .unwrap(),
                GaussianPackageResource::new(
                    "nav.collision",
                    "collision/scene.mcs",
                    4_096,
                    digest('b'),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        package.set_companions(vec![companion.clone()]).unwrap();

        let canonical = package.to_json_pretty().unwrap();
        assert!(canonical.contains(r#""schemaVersion": "0.17""#));
        assert!(canonical.contains(r#""format": "myth-collision-stream-v0.1-packed""#));
        let reparsed = parse_gaussian_package(canonical.as_bytes()).unwrap();
        let reparsed_companion = &reparsed.companions()[0];
        assert_eq!(reparsed_companion.resource_to_package(), transform);
        assert_eq!(
            reparsed_companion
                .packed_index_digest()
                .expect("MCS bootstrap digest")
                .value(),
            digest('c')
        );
        assert_eq!(reparsed.to_json_pretty().unwrap(), canonical);

        let mut missing_digest: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        missing_digest["companions"][0]
            .as_object_mut()
            .unwrap()
            .remove("packedIndexDigest");
        let error = parse_gaussian_package(&serde_json::to_vec(&missing_digest).unwrap())
            .expect_err("MCS must carry an authenticated bootstrap digest");
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/companions/0/packedIndexDigest");

        let mut malformed_digest: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        malformed_digest["companions"][0]["packedIndexDigest"]["value"] = serde_json::json!("ABC");
        let error = parse_gaussian_package(&serde_json::to_vec(&malformed_digest).unwrap())
            .expect_err("MCS digest must be canonical lowercase SHA-256");
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/companions/0/packedIndexDigest/value");

        let mut wrong_suffix: serde_json::Value = serde_json::from_str(&canonical).unwrap();
        wrong_suffix["resources"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|resource| resource["id"] == "nav.collision")
            .unwrap()["uri"] = serde_json::json!("collision/scene.bin");
        let error = parse_gaussian_package(&serde_json::to_vec(&wrong_suffix).unwrap())
            .expect_err("MCS companion resources must use the .mcs suffix");
        assert_eq!(error.code(), GaussianPackageErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/companions/0/format");

        let mut legacy_format_with_digest: serde_json::Value =
            serde_json::from_str(&canonical).unwrap();
        legacy_format_with_digest["companions"][0]["format"] =
            serde_json::json!("playcanvas-voxel-zip");
        legacy_format_with_digest["resources"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|resource| resource["id"] == "nav.collision")
            .unwrap()["uri"] = serde_json::json!("collision/scene.voxel.zip");
        let error =
            parse_gaussian_package(&serde_json::to_vec(&legacy_format_with_digest).unwrap())
                .expect_err("legacy collision formats cannot claim an MCS bootstrap digest");
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/companions/0/packedIndexDigest");

        let mut legacy_format_with_null_digest = legacy_format_with_digest.clone();
        legacy_format_with_null_digest["companions"][0]["packedIndexDigest"] =
            serde_json::Value::Null;
        let error =
            parse_gaussian_package(&serde_json::to_vec(&legacy_format_with_null_digest).unwrap())
                .expect_err("schema 0.17 must reject an explicit null field on legacy companions");
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/companions/0/packedIndexDigest");

        let mut non_mgs = GaussianPackage::new(
            GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap(),
            vec![
                GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
                GaussianPackageResource::new(
                    "nav.collision",
                    "collision/scene.mcs",
                    4_096,
                    digest('b'),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let error = non_mgs
            .set_companions(vec![companion])
            .expect_err("MCS source identity must be anchored to an MGS visual");
        assert_eq!(error.code(), GaussianPackageErrorCode::FormatMismatch);
        assert_eq!(error.pointer(), "/companions/0/format");
        assert!(non_mgs.companions().is_empty());
    }

    #[test]
    fn package_v015_legacy_collision_remains_readable_but_rejects_v017_fields() {
        let mut package = GaussianPackage::new(
            GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap(),
            vec![
                GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
                GaussianPackageResource::new(
                    "nav.collision",
                    "collision/scene.voxel.zip",
                    2,
                    digest('b'),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::collision(
                    "nav.collision",
                    GaussianPackageCompanionFormat::PlayCanvasVoxelZip,
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        let legacy = package
            .to_json_pretty()
            .unwrap()
            .replace(r#""schemaVersion": "0.17""#, r#""schemaVersion": "0.15""#);
        let reparsed = parse_gaussian_package(legacy.as_bytes()).unwrap();
        assert_eq!(
            reparsed.schema_version(),
            GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION
        );
        assert_eq!(reparsed.to_json_pretty().unwrap(), legacy);

        let mut explicit_null: serde_json::Value = serde_json::from_str(&legacy).unwrap();
        explicit_null["companions"][0]["packedIndexDigest"] = serde_json::Value::Null;
        let error = parse_gaussian_package(&serde_json::to_vec(&explicit_null).unwrap())
            .expect_err("schema 0.15 must reject even a null schema 0.17 field");
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidValue);
        assert_eq!(error.pointer(), "/companions/0/packedIndexDigest");

        let mut legacy_mcs_without_digest: serde_json::Value =
            serde_json::from_str(&legacy).unwrap();
        legacy_mcs_without_digest["companions"][0]["format"] =
            serde_json::json!("myth-collision-stream-v0.1-packed");
        legacy_mcs_without_digest["resources"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|resource| resource["id"] == "nav.collision")
            .unwrap()["uri"] = serde_json::json!("collision/scene.mcs");
        let error =
            parse_gaussian_package(&serde_json::to_vec(&legacy_mcs_without_digest).unwrap())
                .expect_err("MCS is not part of legacy Package schema 0.15");
        assert_eq!(error.code(), GaussianPackageErrorCode::UnsupportedVersion);
        assert_eq!(error.pointer(), "/schemaVersion");
    }

    #[test]
    fn conventional_entry_names_produce_explicit_authoring_hints() {
        for (uri, expected) in [
            ("scan.PLY", GaussianContentFormat::Ply),
            ("scan.npz", GaussianContentFormat::Npz),
            ("scan.SpZ", GaussianContentFormat::SpzV4),
            ("scan.sog", GaussianContentFormat::PlayCanvasSogV2Bundled),
            (
                "scene/meta.json",
                GaussianContentFormat::PlayCanvasSogV2Unbundled,
            ),
            (
                "scene/lod-meta.json",
                GaussianContentFormat::PlayCanvasStreamedSogV1,
            ),
            (
                "scene/scene.myth-gaussian-stream.json",
                GaussianContentFormat::MythGaussianStreamV013Loose,
            ),
            (
                "scene.mgs",
                GaussianContentFormat::MythGaussianStreamV013Packed,
            ),
        ] {
            assert_eq!(
                GaussianContentFormat::infer_from_entry_uri(uri),
                Some(expected)
            );
            assert!(expected.matches_entry_uri(uri));
        }

        for uri in [
            "scene",
            "scene.zip",
            "scene.json",
            "scene/META.JSON",
            "scene.gaussian.json",
        ] {
            assert_eq!(GaussianContentFormat::infer_from_entry_uri(uri), None);
        }
    }
}
