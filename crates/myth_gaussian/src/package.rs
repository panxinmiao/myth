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

use crate::stream::GAUSSIAN_STREAM_SCHEMA_VERSION;

/// Identifies a Myth Gaussian package document.
pub const GAUSSIAN_PACKAGE_KIND: &str = "myth.gaussian-package";
/// Default experimental Package schema emitted without authored relighting.
///
/// This remains the Toolchain-facing publication contract for existing and
/// newly built Packages that do not opt into the schema `0.11` relighting
/// extension. It can reference current MGS `0.11` loose and packed content.
pub const GAUSSIAN_PACKAGE_SCHEMA_VERSION: &str = "0.10";
/// Highest experimental Package schema accepted and emitted by this reader.
///
/// Schema `0.11` is emitted only while a Package carries a non-null authored
/// relighting contract. Removing that contract returns canonical output to the
/// default [`GAUSSIAN_PACKAGE_SCHEMA_VERSION`].
pub const GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION: &str = "0.11";
/// Recommended suffix while the package schema remains experimental.
pub const GAUSSIAN_PACKAGE_FILE_SUFFIX: &str = ".myth-gaussian.json";
/// Identifies the runtime-to-authoring camera-view handoff document.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND: &str = "myth.gaussian-package-view-handoff";
/// Exact camera-view handoff generation supported by this crate.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION: &str = "0.1";
/// Recommended suffix for a camera-view handoff document.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_FILE_SUFFIX: &str = ".myth-gaussian-view.json";
/// Domain profile of the resolved visual build key.
pub const GAUSSIAN_VISUAL_BUILD_KEY_PROFILE: &str = "myth.gaussian-visual-build-identity.v0.4";
/// Domain profile of the resolved Package publication key.
pub const GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE: &str = "myth.gaussian-package-build-identity.v0.4";
const GAUSSIAN_BUILD_IDENTITY_SCHEMA_VERSION: &str = "0.4";
const GAUSSIAN_VISUAL_BUILD_IDENTITY_KIND: &str = "myth.gaussian-visual-build-identity";
const GAUSSIAN_PACKAGE_BUILD_IDENTITY_KIND: &str = "myth.gaussian-package-build-identity";
const GAUSSIAN_VISUAL_BUILD_KEY_DOMAIN: &[u8] = b"myth.gaussian-visual-build-identity.v0.4\0";
const GAUSSIAN_PACKAGE_BUILD_KEY_DOMAIN: &[u8] = b"myth.gaussian-package-build-identity.v0.4\0";
/// Maximum accepted package document size on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;
/// Maximum accepted camera-view handoff size on every supported target.
///
/// A handoff contains only Package view state, one captured view, and two
/// digests. Sharing the Package document limit therefore comfortably covers
/// the maximum legal 256 active views, including their maximum labels, while
/// retaining one public JSON-document budget for Package authoring data.
pub const GAUSSIAN_PACKAGE_VIEW_HANDOFF_MAX_DOCUMENT_BYTES: usize =
    GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES;
/// Maximum number of package resources on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_RESOURCES: usize = 16_384;
/// Maximum number of authored views on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_VIEWS: usize = 256;
/// Maximum number of typed runtime companions on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_COMPANIONS: usize = 2;
/// Maximum number of legal or attribution attachments on every supported target.
pub const GAUSSIAN_PACKAGE_MAX_ATTACHMENTS: usize = 256;
const MAX_ID_BYTES: usize = 128;
const MAX_URI_BYTES: usize = 4_096;
const MAX_LABEL_BYTES: usize = 256;
const QUATERNION_UNIT_TOLERANCE: f32 = 1.0e-3;
const RELIGHTING_DIRECTION_UNIT_TOLERANCE: f64 = 1.0e-3;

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
    #[serde(rename = "myth-gaussian-stream-v0.11-loose")]
    MythGaussianStreamV011Loose,
    /// Current Myth Gaussian Stream packed container with range-addressable resources.
    #[serde(rename = "myth-gaussian-stream-v0.11-packed")]
    MythGaussianStreamV011Packed,
}

impl GaussianContentFormat {
    const ENTRY_FORMATS: [Self; 8] = [
        Self::Ply,
        Self::Npz,
        Self::SpzV4,
        Self::PlayCanvasSogV2Bundled,
        Self::PlayCanvasSogV2Unbundled,
        Self::PlayCanvasStreamedSogV1,
        Self::MythGaussianStreamV011Loose,
        Self::MythGaussianStreamV011Packed,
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
            Self::MythGaussianStreamV011Loose => "myth-gaussian-stream-v0.11-loose",
            Self::MythGaussianStreamV011Packed => "myth-gaussian-stream-v0.11-packed",
        }
    }

    /// MGS schema generation carried by this typed package format.
    #[must_use]
    pub const fn myth_gaussian_stream_schema_version(self) -> Option<&'static str> {
        match self {
            Self::MythGaussianStreamV011Loose | Self::MythGaussianStreamV011Packed => {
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
        matches!(self, Self::MythGaussianStreamV011Loose)
    }

    /// Whether this format names a packed, range-addressable MGS container.
    #[must_use]
    pub const fn is_myth_gaussian_stream_packed(self) -> bool {
        matches!(self, Self::MythGaussianStreamV011Packed)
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
            Self::MythGaussianStreamV011Loose => filename.ends_with(".myth-gaussian-stream.json"),
            Self::MythGaussianStreamV011Packed => extension_is(filename, "mgs"),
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
            "myth-gaussian-stream-v0.11-loose" => Ok(Self::MythGaussianStreamV011Loose),
            "myth-gaussian-stream-v0.11-packed" => Ok(Self::MythGaussianStreamV011Packed),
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
            format: GaussianContentFormat::MythGaussianStreamV011Packed,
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
    /// Ordinary mesh geometry rendered as the Gaussian relighting proxy.
    #[serde(rename = "relighting-proxy")]
    RelightingProxy,
}

impl GaussianPackageCompanionKind {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Collision => "collision",
            Self::RelightingProxy => "relighting-proxy",
        }
    }
}

/// Closed set of physical companion formats understood by schemas `0.10` and `0.11`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageCompanionFormat {
    /// PlayCanvas voxel 1.1 JSON descriptor with a sibling binary resource.
    #[serde(rename = "playcanvas-voxel-json")]
    PlayCanvasVoxelJson,
    /// Self-contained PlayCanvas voxel 1.1 ZIP archive.
    #[serde(rename = "playcanvas-voxel-zip")]
    PlayCanvasVoxelZip,
    /// glTF 2.0 JSON or GLB mesh asset.
    #[serde(rename = "gltf-2.0")]
    Gltf20,
}

impl GaussianPackageCompanionFormat {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlayCanvasVoxelJson => "playcanvas-voxel-json",
            Self::PlayCanvasVoxelZip => "playcanvas-voxel-zip",
            Self::Gltf20 => "gltf-2.0",
        }
    }

    fn accepts_resource_uri(self, uri: &str) -> bool {
        let filename = uri.rsplit('/').next().unwrap_or(uri);
        match self {
            Self::PlayCanvasVoxelJson => filename.to_ascii_lowercase().ends_with(".voxel.json"),
            Self::PlayCanvasVoxelZip => filename.to_ascii_lowercase().ends_with(".voxel.zip"),
            Self::Gltf20 => extension_is(filename, "gltf") || extension_is(filename, "glb"),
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

    /// Creates a glTF 2.0 relighting proxy companion.
    pub fn relighting_proxy(
        resource: impl Into<String>,
        resource_to_package: GaussianPackageTransform,
    ) -> Result<Self, GaussianPackageError> {
        Self::new(
            GaussianPackageCompanionKind::RelightingProxy,
            GaussianPackageCompanionFormat::Gltf20,
            resource,
            resource_to_package,
        )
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

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_id(&self.resource, &format!("{pointer}/resource"))?;
        let compatible = matches!(
            (self.kind, self.format),
            (
                GaussianPackageCompanionKind::Collision,
                GaussianPackageCompanionFormat::PlayCanvasVoxelJson
                    | GaussianPackageCompanionFormat::PlayCanvasVoxelZip
            ) | (
                GaussianPackageCompanionKind::RelightingProxy,
                GaussianPackageCompanionFormat::Gltf20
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
        self.resource_to_package
            .validate(&format!("{pointer}/resourceToPackage"))
    }
}

/// Authored relighting transfer model carried by Package schema `0.11`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageRelightingModel {
    /// A strictly neutral proxy whose linear PBR response modulates the
    /// resolved Gaussian layer.
    #[serde(rename = "neutral-proxy-modulation-v1")]
    NeutralProxyModulationV1,
}

impl GaussianPackageRelightingModel {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NeutralProxyModulationV1 => "neutral-proxy-modulation-v1",
        }
    }
}

/// Gaussian alpha-accumulation domain explicitly selected by an authored
/// relighting contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageCompositingDomain {
    /// Preserve the classic encoded-domain Gaussian blend before resolving
    /// the complete layer to linear HDR.
    #[serde(rename = "reference-encoded")]
    ReferenceEncoded,
    /// Convert each Gaussian contribution to scene-linear light before
    /// accumulation.
    #[serde(rename = "linear-light")]
    LinearLight,
}

impl GaussianPackageCompositingDomain {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReferenceEncoded => "reference-encoded",
            Self::LinearLight => "linear-light",
        }
    }
}

/// Composite controls applied after the Gaussian layer resolves to linear
/// premultiplied HDR.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageRelightingComposite {
    blend: f32,
    brightness: f32,
    background: f32,
    texture_scale: f32,
}

impl GaussianPackageRelightingComposite {
    /// Minimum authored Gaussian/proxy blend factor.
    pub const MIN_BLEND: f32 = 0.0;
    /// Maximum authored Gaussian/proxy blend factor.
    pub const MAX_BLEND: f32 = 1.0;
    /// Minimum authored brightness or background multiplier.
    pub const MIN_MULTIPLIER: f32 = 0.0;
    /// Maximum authored brightness or background multiplier.
    pub const MAX_MULTIPLIER: f32 = 5.0;
    /// Minimum proxy-sampling scale relative to the resolved Gaussian layer.
    pub const MIN_TEXTURE_SCALE: f32 = 0.1;
    /// Maximum proxy-sampling scale relative to the resolved Gaussian layer.
    pub const MAX_TEXTURE_SCALE: f32 = 1.0;

    /// Creates one complete authored composite contract.
    pub fn new(
        blend: f32,
        brightness: f32,
        background: f32,
        texture_scale: f32,
    ) -> Result<Self, GaussianPackageError> {
        let value = Self {
            blend,
            brightness,
            background,
            texture_scale,
        };
        value.validate("/relighting/composite")?;
        Ok(value)
    }

    /// Authored Gaussian/proxy blend factor.
    #[must_use]
    pub const fn blend(self) -> f32 {
        self.blend
    }

    /// Linear Gaussian-layer brightness multiplier.
    #[must_use]
    pub const fn brightness(self) -> f32 {
        self.brightness
    }

    /// Linear background multiplier used by the modulation transfer.
    #[must_use]
    pub const fn background(self) -> f32 {
        self.background
    }

    /// Proxy-sampling scale relative to the resolved Gaussian layer.
    #[must_use]
    pub const fn texture_scale(self) -> f32 {
        self.texture_scale
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_finite_range(
            self.blend,
            Self::MIN_BLEND,
            Self::MAX_BLEND,
            &format!("{pointer}/blend"),
        )?;
        validate_finite_range(
            self.brightness,
            Self::MIN_MULTIPLIER,
            Self::MAX_MULTIPLIER,
            &format!("{pointer}/brightness"),
        )?;
        validate_finite_range(
            self.background,
            Self::MIN_MULTIPLIER,
            Self::MAX_MULTIPLIER,
            &format!("{pointer}/background"),
        )?;
        validate_finite_range(
            self.texture_scale,
            Self::MIN_TEXTURE_SCALE,
            Self::MAX_TEXTURE_SCALE,
            &format!("{pointer}/textureScale"),
        )
    }
}

/// Linear ambient irradiance authored for the neutral proxy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageRelightingAmbient {
    color_linear: [f32; 3],
    intensity: f32,
}

impl GaussianPackageRelightingAmbient {
    /// Minimum raw Engine linear ambient multiplier.
    pub const MIN_INTENSITY: f32 = 0.0;
    /// Maximum raw Engine linear ambient multiplier.
    pub const MAX_INTENSITY: f32 = 2.0;

    /// Creates one complete authored ambient-light contract.
    pub fn new(color_linear: [f32; 3], intensity: f32) -> Result<Self, GaussianPackageError> {
        let value = Self {
            color_linear,
            intensity,
        };
        value.validate("/relighting/ambient")?;
        Ok(value)
    }

    /// Linear RGB tint whose components are each in `0..=1`.
    #[must_use]
    pub const fn color_linear(self) -> [f32; 3] {
        self.color_linear
    }

    /// Raw Engine linear ambient multiplier; this is not a photometric unit.
    #[must_use]
    pub const fn intensity(self) -> f32 {
        self.intensity
    }

    fn contributes_energy(&self) -> bool {
        self.intensity > 0.0 && self.color_linear.iter().any(|component| *component > 0.0)
    }

    fn validate(&self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_linear_rgb(self.color_linear, &format!("{pointer}/colorLinear"))?;
        validate_finite_range(
            self.intensity,
            Self::MIN_INTENSITY,
            Self::MAX_INTENSITY,
            &format!("{pointer}/intensity"),
        )
    }
}

/// Closed v1 light family. Local lights and camera-relative lights are not
/// part of the authored Package contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaussianPackageRelightingLightKind {
    /// One unshadowed, package-space directional source.
    #[serde(rename = "directional")]
    Directional,
}

impl GaussianPackageRelightingLightKind {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Directional => "directional",
        }
    }
}

/// One unshadowed, package-space directional key light.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageRelightingKeyLight {
    kind: GaussianPackageRelightingLightKind,
    color_linear: [f32; 3],
    intensity: f32,
    direction_to_light_package: [f32; 3],
}

impl GaussianPackageRelightingKeyLight {
    /// Minimum raw Engine linear key-light multiplier.
    pub const MIN_INTENSITY: f32 = 0.0;
    /// Maximum raw Engine linear key-light multiplier.
    pub const MAX_INTENSITY: f32 = 8.0;

    /// Creates one unshadowed directional key light. The direction points
    /// from a package-local surface towards the light and is canonicalized to
    /// unit length after strict validation.
    pub fn directional(
        color_linear: [f32; 3],
        intensity: f32,
        direction_to_light_package: [f32; 3],
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            kind: GaussianPackageRelightingLightKind::Directional,
            color_linear,
            intensity,
            direction_to_light_package,
        };
        value.validate_and_canonicalize("/relighting/keyLight")?;
        Ok(value)
    }

    /// Authored v1 light family.
    #[must_use]
    pub const fn kind(self) -> GaussianPackageRelightingLightKind {
        self.kind
    }

    /// Linear RGB tint whose components are each in `0..=1`.
    #[must_use]
    pub const fn color_linear(self) -> [f32; 3] {
        self.color_linear
    }

    /// Raw Engine linear key-light multiplier; this is not a photometric unit.
    #[must_use]
    pub const fn intensity(self) -> f32 {
        self.intensity
    }

    /// Unit surface-to-light vector in the right-handed, `+Y`-up Package frame.
    #[must_use]
    pub const fn direction_to_light_package(self) -> [f32; 3] {
        self.direction_to_light_package
    }

    /// Returns the deterministic `[x, y, z, w]` package-space rotation whose
    /// local `+Z` axis points towards the authored light direction. Engine
    /// light extraction consequently maps local `-Z` to light propagation.
    pub fn package_rotation(self) -> Result<[f32; 4], GaussianPackageError> {
        gaussian_package_direction_to_light_rotation(self.direction_to_light_package)
    }

    fn contributes_energy(&self) -> bool {
        self.intensity > 0.0 && self.color_linear.iter().any(|component| *component > 0.0)
    }

    fn validate_and_canonicalize(&mut self, pointer: &str) -> Result<(), GaussianPackageError> {
        validate_linear_rgb(self.color_linear, &format!("{pointer}/colorLinear"))?;
        validate_finite_range(
            self.intensity,
            Self::MIN_INTENSITY,
            Self::MAX_INTENSITY,
            &format!("{pointer}/intensity"),
        )?;
        self.direction_to_light_package = validate_and_normalize_relighting_direction(
            self.direction_to_light_package,
            &format!("{pointer}/directionToLightPackage"),
        )?;
        Ok(())
    }
}

/// A complete authored, package-local relighting contract.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GaussianPackageRelighting {
    model: GaussianPackageRelightingModel,
    enabled: bool,
    gaussian_compositing_domain: GaussianPackageCompositingDomain,
    composite: GaussianPackageRelightingComposite,
    ambient: GaussianPackageRelightingAmbient,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    key_light: Option<GaussianPackageRelightingKeyLight>,
}

impl GaussianPackageRelighting {
    /// Creates a complete v1 neutral-proxy modulation contract.
    pub fn neutral_proxy_modulation_v1(
        enabled: bool,
        gaussian_compositing_domain: GaussianPackageCompositingDomain,
        composite: GaussianPackageRelightingComposite,
        ambient: GaussianPackageRelightingAmbient,
        key_light: Option<GaussianPackageRelightingKeyLight>,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            model: GaussianPackageRelightingModel::NeutralProxyModulationV1,
            enabled,
            gaussian_compositing_domain,
            composite,
            ambient,
            key_light,
        };
        value.validate_and_canonicalize("/relighting")?;
        Ok(value)
    }

    /// Authored transfer-model identifier.
    #[must_use]
    pub const fn model(&self) -> GaussianPackageRelightingModel {
        self.model
    }

    /// Authored opt-in. Runtime readiness remains independent.
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Explicit Gaussian accumulation domain.
    #[must_use]
    pub const fn gaussian_compositing_domain(&self) -> GaussianPackageCompositingDomain {
        self.gaussian_compositing_domain
    }

    /// Post-resolve transfer controls.
    #[must_use]
    pub const fn composite(&self) -> GaussianPackageRelightingComposite {
        self.composite
    }

    /// Authored package-space ambient source.
    #[must_use]
    pub const fn ambient(&self) -> GaussianPackageRelightingAmbient {
        self.ambient
    }

    /// Optional authored package-space key light; absence must be explicit JSON `null`.
    #[must_use]
    pub const fn key_light(&self) -> Option<GaussianPackageRelightingKeyLight> {
        self.key_light
    }

    /// Whether this authored configuration requests the relighting render
    /// domain. Resource readiness remains an independent runtime fact.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled && self.composite.blend > 0.0
    }

    fn validate_and_canonicalize(&mut self, pointer: &str) -> Result<(), GaussianPackageError> {
        self.composite.validate(&format!("{pointer}/composite"))?;
        self.ambient.validate(&format!("{pointer}/ambient"))?;
        if let Some(key_light) = self.key_light.as_mut() {
            key_light.validate_and_canonicalize(&format!("{pointer}/keyLight"))?;
        }
        if self.is_active()
            && !self.ambient.contributes_energy()
            && !self
                .key_light
                .as_ref()
                .is_some_and(GaussianPackageRelightingKeyLight::contributes_energy)
        {
            return invalid(
                pointer,
                "active relighting requires non-zero authored ambient or key-light energy",
            );
        }
        Ok(())
    }
}

fn deserialize_required_nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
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
            schema_version = GAUSSIAN_BUILD_IDENTITY_SCHEMA_VERSION,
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
            schema_version = GAUSSIAN_BUILD_IDENTITY_SCHEMA_VERSION,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    relighting: Option<GaussianPackageRelighting>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<GaussianPackageAttachment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_view: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    views: Vec<GaussianPackageView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<GaussianPackageProvenance>,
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
            relighting: None,
            attachments: Vec::new(),
            default_view: None,
            views: Vec::new(),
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

    /// Complete authored relighting state, if this Package explicitly declares
    /// the schema `0.11` extension. Canonical schema `0.10` Packages return
    /// `None`.
    #[must_use]
    pub const fn relighting(&self) -> Option<&GaussianPackageRelighting> {
        self.relighting.as_ref()
    }

    /// Legal and attribution attachments in canonical role/resource order.
    #[must_use]
    pub fn attachments(&self) -> &[GaussianPackageAttachment] {
        &self.attachments
    }

    #[must_use]
    pub fn default_view_id(&self) -> Option<&str> {
        self.default_view.as_deref()
    }

    #[must_use]
    pub fn views(&self) -> &[GaussianPackageView] {
        &self.views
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

    /// Replaces authored relighting state transactionally.
    ///
    /// A non-empty contract requires one relighting-proxy companion in the
    /// same current-schema Package, including when the contract is disabled.
    pub fn set_relighting(
        &mut self,
        relighting: Option<GaussianPackageRelighting>,
    ) -> Result<(), GaussianPackageError> {
        let old = std::mem::replace(&mut self.relighting, relighting);
        let old_schema_version = std::mem::replace(
            &mut self.schema_version,
            if self.relighting.is_some() {
                GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
            } else {
                GAUSSIAN_PACKAGE_SCHEMA_VERSION
            }
            .to_string(),
        );
        if let Err(error) = self.validate_and_canonicalize() {
            self.relighting = old;
            self.schema_version = old_schema_version;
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

    /// Replaces all view hints transactionally.
    pub fn set_views(
        &mut self,
        default_view: Option<String>,
        views: Vec<GaussianPackageView>,
    ) -> Result<(), GaussianPackageError> {
        let old_default = std::mem::replace(&mut self.default_view, default_view);
        let old_views = std::mem::replace(&mut self.views, views);
        if let Err(error) = self.validate_and_canonicalize() {
            self.default_view = old_default;
            self.views = old_views;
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
        views.retain(|candidate| candidate.id != view.id);
        let view_id = view.id.clone();
        views.push(view);
        let default_view = if make_default || self.default_view.is_none() {
            Some(view_id)
        } else {
            self.default_view.clone()
        };
        self.set_views(default_view, views)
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
        match self.schema_version.as_str() {
            GAUSSIAN_PACKAGE_SCHEMA_VERSION if self.relighting.is_none() => {}
            GAUSSIAN_PACKAGE_SCHEMA_VERSION => {
                return invalid(
                    "/relighting",
                    "Package schema 0.10 cannot declare authored relighting",
                );
            }
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION => {}
            _ => {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::UnsupportedVersion,
                    "/schemaVersion",
                    format!(
                        "unsupported schema version '{}'; expected default '{}' or maximum '{}'",
                        self.schema_version,
                        GAUSSIAN_PACKAGE_SCHEMA_VERSION,
                        GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
                    ),
                ));
            }
        }
        self.schema_version = if self.relighting.is_some() {
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
        } else {
            GAUSSIAN_PACKAGE_SCHEMA_VERSION
        }
        .to_string();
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

        if let Some(relighting) = self.relighting.as_mut() {
            relighting.validate_and_canonicalize("/relighting")?;
            if !companion_kinds.contains(&GaussianPackageCompanionKind::RelightingProxy) {
                return Err(GaussianPackageError::new(
                    GaussianPackageErrorCode::MissingReference,
                    "/relighting",
                    "authored relighting requires one relighting-proxy companion in the same Package",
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
        self.views
            .sort_unstable_by(|left, right| left.id.cmp(&right.id));
        Ok(())
    }
}

/// Strict, renderer-independent camera-view handoff for offline authoring.
///
/// The active Package views are carried verbatim so an authoring tool can
/// temporarily substitute them in an identity projection of the selected
/// Build Recipe and verify its non-view binding against
/// `packageRecipeSha256`. The Package build key identifies the runtime Package
/// that produced the capture; the handoff is not a signature or a hostile-input
/// trust anchor. This document never contains a Build Recipe and grants no
/// authority to mutate one in place.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GaussianPackageViewHandoff {
    kind: String,
    schema_version: String,
    package_recipe_sha256: String,
    package_build_key_sha256: String,
    active_default_view: Option<String>,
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
        active_views: Vec<GaussianPackageView>,
        captured_view: GaussianPackageView,
    ) -> Result<Self, GaussianPackageError> {
        let mut value = Self {
            kind: GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND.to_string(),
            schema_version: GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION.to_string(),
            package_recipe_sha256: package_recipe_sha256.into(),
            package_build_key_sha256: package_build_key_sha256.into(),
            active_default_view,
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
        self.captured_view.validate("/capturedView")?;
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
struct RawGaussianPackageV010 {
    kind: String,
    schema_version: String,
    resources: Vec<GaussianPackageResource>,
    content: GaussianPackageContent,
    #[serde(default)]
    companions: Vec<GaussianPackageCompanion>,
    #[serde(default)]
    attachments: Vec<GaussianPackageAttachment>,
    #[serde(default)]
    default_view: Option<String>,
    #[serde(default)]
    views: Vec<GaussianPackageView>,
    #[serde(default)]
    provenance: Option<GaussianPackageProvenance>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawGaussianPackageV011 {
    kind: String,
    schema_version: String,
    resources: Vec<GaussianPackageResource>,
    content: GaussianPackageContent,
    #[serde(default)]
    companions: Vec<GaussianPackageCompanion>,
    #[serde(default)]
    relighting: Option<GaussianPackageRelighting>,
    #[serde(default)]
    attachments: Vec<GaussianPackageAttachment>,
    #[serde(default)]
    default_view: Option<String>,
    #[serde(default)]
    views: Vec<GaussianPackageView>,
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
    let mut package = match header.schema_version.as_str() {
        GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION => {
            let raw: RawGaussianPackageV011 =
                serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
            GaussianPackage {
                kind: raw.kind,
                schema_version: raw.schema_version,
                resources: raw.resources,
                content: raw.content,
                companions: raw.companions,
                relighting: raw.relighting,
                attachments: raw.attachments,
                default_view: raw.default_view,
                views: raw.views,
                provenance: raw.provenance,
            }
        }
        GAUSSIAN_PACKAGE_SCHEMA_VERSION => {
            let raw: RawGaussianPackageV010 =
                serde_json::from_slice(bytes).map_err(|error| json_error(&error))?;
            GaussianPackage {
                kind: raw.kind,
                schema_version: raw.schema_version,
                resources: raw.resources,
                content: raw.content,
                companions: raw.companions,
                relighting: None,
                attachments: raw.attachments,
                default_view: raw.default_view,
                views: raw.views,
                provenance: raw.provenance,
            }
        }
        _ => {
            return Err(GaussianPackageError::new(
                GaussianPackageErrorCode::UnsupportedVersion,
                "/schemaVersion",
                format!(
                    "unsupported schema version '{}'; expected default '{}' or maximum '{}'",
                    header.schema_version,
                    GAUSSIAN_PACKAGE_SCHEMA_VERSION,
                    GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
                ),
            ));
        }
    };
    package.validate_and_canonicalize()?;
    Ok(package)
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

fn validate_finite_range(
    value: f32,
    minimum: f32,
    maximum: f32,
    pointer: &str,
) -> Result<(), GaussianPackageError> {
    if !value.is_finite() {
        return invalid(pointer, "value must be finite");
    }
    if !(minimum..=maximum).contains(&value) {
        return invalid(
            pointer,
            format!("value must be in the inclusive range {minimum}..={maximum}"),
        );
    }
    Ok(())
}

fn validate_linear_rgb(color_linear: [f32; 3], pointer: &str) -> Result<(), GaussianPackageError> {
    validate_finite_vector(&color_linear, pointer)?;
    if color_linear
        .iter()
        .any(|component| !(0.0..=1.0).contains(component))
    {
        return invalid(pointer, "linear RGB components must each be in 0..=1");
    }
    Ok(())
}

fn validate_and_normalize_relighting_direction(
    direction: [f32; 3],
    pointer: &str,
) -> Result<[f32; 3], GaussianPackageError> {
    validate_finite_vector(&direction, pointer)?;
    let length_squared = direction
        .iter()
        .map(|component| f64::from(*component) * f64::from(*component))
        .sum::<f64>();
    let length = libm::sqrt(length_squared);
    if !length.is_finite()
        || !(1.0 - RELIGHTING_DIRECTION_UNIT_TOLERANCE..=1.0 + RELIGHTING_DIRECTION_UNIT_TOLERANCE)
            .contains(&length)
    {
        return invalid(
            pointer,
            "direction must be non-zero and normalized within 0.999..=1.001",
        );
    }
    Ok(direction.map(|component| canonicalize_zero((f64::from(component) / length) as f32)))
}

/// Returns the deterministic package-space `[x, y, z, w]` rotation whose
/// local `+Z` axis points towards `direction_to_light_package`.
///
/// The authored vector points from a surface towards the light in the
/// right-handed, `+Y`-up Package frame. It must be finite and normalized
/// within `0.999..=1.001`. Exact antiparallel input uses a fixed `+Y` axis so
/// the otherwise ambiguous 180-degree rotation is portable.
pub fn gaussian_package_direction_to_light_rotation(
    direction_to_light_package: [f32; 3],
) -> Result<[f32; 4], GaussianPackageError> {
    let direction = validate_and_normalize_relighting_direction(
        direction_to_light_package,
        "/relighting/keyLight/directionToLightPackage",
    )?;
    Ok(direction_to_light_rotation_canonical(direction))
}

fn direction_to_light_rotation_canonical(direction: [f32; 3]) -> [f32; 4] {
    let length = libm::sqrt(
        direction
            .iter()
            .map(|component| f64::from(*component) * f64::from(*component))
            .sum::<f64>(),
    );
    debug_assert!(length.is_finite() && length > 0.0);
    let x = f64::from(direction[0]) / length;
    let y = f64::from(direction[1]) / length;
    let z = f64::from(direction[2]) / length;

    let mut rotation = if x == 0.0 && y == 0.0 {
        if z < 0.0 {
            [0.0, 1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    } else {
        // Shortest arc from +Z to the authored surface-to-light direction:
        // normalize([cross(+Z, direction), 1 + dot(+Z, direction)]).
        let mut quaternion = [-y, x, 0.0, 1.0 + z];
        let quaternion_length = libm::sqrt(
            quaternion
                .iter()
                .map(|component| component * component)
                .sum::<f64>(),
        );
        debug_assert!(quaternion_length.is_finite() && quaternion_length > 0.0);
        for component in &mut quaternion {
            *component /= quaternion_length;
        }
        quaternion.map(|component| canonicalize_zero(component as f32))
    };
    canonicalize_quaternion_sign(&mut rotation);
    rotation
}

fn canonicalize_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

fn canonicalize_quaternion_sign(quaternion: &mut [f32; 4]) {
    let should_negate = quaternion[3] < 0.0
        || (quaternion[3] == 0.0
            && quaternion[..3]
                .iter()
                .find(|component| **component != 0.0)
                .is_some_and(|component| *component < 0.0));
    if should_negate {
        for component in quaternion {
            *component = canonicalize_zero(-*component);
        }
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

    fn relighting_package() -> GaussianPackage {
        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let mut package = GaussianPackage::new(
            content,
            vec![
                GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap(),
                GaussianPackageResource::new(
                    "proxy.relighting",
                    "companions/proxy.glb",
                    2,
                    digest('b'),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        package
            .set_companions(vec![
                GaussianPackageCompanion::relighting_proxy(
                    "proxy.relighting",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
            ])
            .unwrap();
        package
    }

    fn soft_relighting(enabled: bool) -> GaussianPackageRelighting {
        GaussianPackageRelighting::neutral_proxy_modulation_v1(
            enabled,
            GaussianPackageCompositingDomain::ReferenceEncoded,
            GaussianPackageRelightingComposite::new(0.65, 2.0, 1.0, 0.5).unwrap(),
            GaussianPackageRelightingAmbient::new([1.0; 3], 0.12).unwrap(),
            Some(
                GaussianPackageRelightingKeyLight::directional(
                    [1.0, 0.956, 0.871],
                    1.25,
                    [0.408_248, 0.816_497, 0.408_248],
                )
                .unwrap(),
            ),
        )
        .unwrap()
    }

    fn assert_vector_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (*actual - *expected).abs() <= 1.0e-5,
                "actual {actual:?} differs from expected {expected:?}"
            );
        }
    }

    #[test]
    fn authored_relighting_round_trips_as_complete_current_schema_state() {
        let mut package = relighting_package();
        assert_eq!(package.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
        package.set_relighting(Some(soft_relighting(true))).unwrap();
        assert_eq!(
            package.schema_version(),
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
        );

        let json = package.to_json_pretty().unwrap();
        assert!(json.contains(r#""schemaVersion": "0.11""#));
        assert!(json.contains(r#""model": "neutral-proxy-modulation-v1""#));
        assert!(json.contains(r#""gaussianCompositingDomain": "reference-encoded""#));
        assert!(json.contains(r#""kind": "directional""#));
        let parsed = parse_gaussian_package(json.as_bytes()).unwrap();
        assert_eq!(parsed.to_json_pretty().unwrap(), json);

        let relighting = parsed.relighting().unwrap();
        assert_eq!(
            relighting.model(),
            GaussianPackageRelightingModel::NeutralProxyModulationV1
        );
        assert!(relighting.enabled());
        assert!(relighting.is_active());
        assert_vector_close(&[relighting.composite().blend()], &[0.65]);
        assert_vector_close(&[relighting.composite().brightness()], &[2.0]);
        assert_vector_close(&[relighting.composite().background()], &[1.0]);
        assert_vector_close(&[relighting.composite().texture_scale()], &[0.5]);
        assert_vector_close(&relighting.ambient().color_linear(), &[1.0; 3]);
        assert_vector_close(&[relighting.ambient().intensity()], &[0.12]);
        let key = relighting.key_light().unwrap();
        assert_eq!(key.kind(), GaussianPackageRelightingLightKind::Directional);
        assert_vector_close(&key.color_linear(), &[1.0, 0.956, 0.871]);
        assert_vector_close(&[key.intensity()], &[1.25]);
        let direction = key.direction_to_light_package();
        let rotated = rotate_vector_by_quaternion([0.0, 0.0, 1.0], key.package_rotation().unwrap());
        assert_vector_close(&rotated, &direction);
    }

    #[test]
    fn default_package_is_byte_stable_schema_v010_and_reopens_canonically() {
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
                "  \"schemaVersion\": \"0.10\",\n",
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
                "  }}\n",
                "}}\n"
            ),
            digest('a')
        );
        assert_eq!(canonical, expected);

        let parsed = parse_gaussian_package(canonical.as_bytes()).unwrap();
        assert_eq!(parsed.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
        assert!(parsed.relighting().is_none());
        assert_eq!(parsed.to_json_pretty().unwrap(), canonical);

        let mut current_with_relighting = relighting_package();
        current_with_relighting
            .set_relighting(Some(soft_relighting(false)))
            .unwrap();
        let forged_legacy = current_with_relighting
            .to_json_pretty()
            .unwrap()
            .replace(r#""schemaVersion": "0.11""#, r#""schemaVersion": "0.10""#);
        let error = parse_gaussian_package(forged_legacy.as_bytes()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::InvalidJson);
        assert!(error.message().contains("unknown field `relighting`"));
    }

    #[test]
    fn missing_or_null_v011_relighting_is_inactive_and_canonicalizes_to_v010() {
        let mut package = relighting_package();
        package.set_relighting(Some(soft_relighting(true))).unwrap();
        let complete: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();

        for replacement in [None, Some(serde_json::Value::Null)] {
            let mut inactive = complete.clone();
            match replacement {
                None => {
                    inactive.as_object_mut().unwrap().remove("relighting");
                }
                Some(value) => inactive["relighting"] = value,
            }
            let parsed = parse_gaussian_package(&serde_json::to_vec(&inactive).unwrap()).unwrap();
            assert!(parsed.relighting().is_none());
            assert_eq!(parsed.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
            let canonical = parsed.to_json_pretty().unwrap();
            assert!(canonical.contains(r#""schemaVersion": "0.10""#));
            assert!(!canonical.contains(r#""relighting""#));
        }
    }

    #[test]
    fn relighting_set_and_clear_switches_schema_without_perturbing_base_bytes() {
        let mut package = relighting_package();
        let base = package.to_json_pretty().unwrap();
        assert_eq!(package.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);

        package
            .set_relighting(Some(soft_relighting(false)))
            .unwrap();
        assert_eq!(
            package.schema_version(),
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
        );
        assert!(
            package
                .to_json_pretty()
                .unwrap()
                .contains(r#""schemaVersion": "0.11""#)
        );

        package.set_relighting(None).unwrap();
        assert_eq!(package.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
        assert_eq!(package.to_json_pretty().unwrap(), base);
    }

    #[test]
    fn relighting_requires_a_proxy_even_while_disabled() {
        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let mut package = GaussianPackage::new(
            content,
            vec![GaussianPackageResource::new("visual", "scene.ply", 1, digest('a')).unwrap()],
        )
        .unwrap();
        let error = package
            .set_relighting(Some(soft_relighting(false)))
            .unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(error.pointer(), "/relighting");
        assert!(package.relighting().is_none());
        assert_eq!(package.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);

        let mut package = relighting_package();
        package
            .set_relighting(Some(soft_relighting(false)))
            .unwrap();
        let old_relighting = package.relighting().cloned();
        let mut invalid_relighting = serde_json::to_value(soft_relighting(true)).unwrap();
        invalid_relighting["composite"]["blend"] = serde_json::json!(1.01);
        let invalid_relighting: GaussianPackageRelighting =
            serde_json::from_value(invalid_relighting).unwrap();
        assert!(package.set_relighting(Some(invalid_relighting)).is_err());
        assert_eq!(package.relighting(), old_relighting.as_ref());
        assert_eq!(
            package.schema_version(),
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
        );

        let error = package.set_companions(Vec::new()).unwrap_err();
        assert_eq!(error.code(), GaussianPackageErrorCode::MissingReference);
        assert_eq!(package.companions().len(), 1);
        assert_eq!(
            package.schema_version(),
            GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION
        );
        package.set_relighting(None).unwrap();
        package.set_companions(Vec::new()).unwrap();
        assert_eq!(package.schema_version(), GAUSSIAN_PACKAGE_SCHEMA_VERSION);
    }

    #[test]
    fn relighting_object_and_nested_fields_are_all_required() {
        let mut package = relighting_package();
        package.set_relighting(Some(soft_relighting(true))).unwrap();
        let complete: serde_json::Value =
            serde_json::from_str(&package.to_json_pretty().unwrap()).unwrap();

        for field in [
            "model",
            "enabled",
            "gaussianCompositingDomain",
            "composite",
            "ambient",
            "keyLight",
        ] {
            let mut missing = complete.clone();
            missing["relighting"].as_object_mut().unwrap().remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "relighting.{field} must be required"
            );
        }
        for field in ["blend", "brightness", "background", "textureScale"] {
            let mut missing = complete.clone();
            missing["relighting"]["composite"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "relighting.composite.{field} must be required"
            );
        }
        for field in ["colorLinear", "intensity"] {
            let mut missing = complete.clone();
            missing["relighting"]["ambient"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "relighting.ambient.{field} must be required"
            );
        }
        for field in [
            "kind",
            "colorLinear",
            "intensity",
            "directionToLightPackage",
        ] {
            let mut missing = complete.clone();
            missing["relighting"]["keyLight"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert_eq!(
                parse_gaussian_package(&serde_json::to_vec(&missing).unwrap())
                    .unwrap_err()
                    .code(),
                GaussianPackageErrorCode::InvalidJson,
                "relighting.keyLight.{field} must be required"
            );
        }

        let mut explicit_null = complete;
        explicit_null["relighting"]["keyLight"] = serde_json::Value::Null;
        assert!(
            parse_gaussian_package(&serde_json::to_vec(&explicit_null).unwrap())
                .unwrap()
                .relighting()
                .unwrap()
                .key_light()
                .is_none()
        );
    }

    #[test]
    fn relighting_ranges_and_active_energy_fail_closed() {
        for (value, pointer) in [
            (
                GaussianPackageRelightingComposite::new(-0.01, 2.0, 1.0, 0.5),
                "/relighting/composite/blend",
            ),
            (
                GaussianPackageRelightingComposite::new(1.01, 2.0, 1.0, 0.5),
                "/relighting/composite/blend",
            ),
            (
                GaussianPackageRelightingComposite::new(0.5, 5.01, 1.0, 0.5),
                "/relighting/composite/brightness",
            ),
            (
                GaussianPackageRelightingComposite::new(0.5, 2.0, -0.01, 0.5),
                "/relighting/composite/background",
            ),
            (
                GaussianPackageRelightingComposite::new(0.5, 2.0, 1.0, 0.09),
                "/relighting/composite/textureScale",
            ),
            (
                GaussianPackageRelightingComposite::new(f32::NAN, 2.0, 1.0, 0.5),
                "/relighting/composite/blend",
            ),
        ] {
            assert_eq!(value.unwrap_err().pointer(), pointer);
        }
        assert!(GaussianPackageRelightingAmbient::new([1.01, 1.0, 1.0], 0.1).is_err());
        assert!(GaussianPackageRelightingAmbient::new([1.0; 3], 2.01).is_err());
        assert!(
            GaussianPackageRelightingKeyLight::directional([1.0; 3], 8.01, [0.0, 1.0, 0.0])
                .is_err()
        );
        assert!(
            GaussianPackageRelightingKeyLight::directional(
                [f32::NAN, 1.0, 1.0],
                1.0,
                [0.0, 1.0, 0.0],
            )
            .is_err()
        );

        let zero_ambient = GaussianPackageRelightingAmbient::new([0.0; 3], 0.0).unwrap();
        let active = GaussianPackageRelighting::neutral_proxy_modulation_v1(
            true,
            GaussianPackageCompositingDomain::ReferenceEncoded,
            GaussianPackageRelightingComposite::new(1.0, 2.0, 1.0, 0.5).unwrap(),
            zero_ambient,
            None,
        )
        .unwrap_err();
        assert_eq!(active.pointer(), "/relighting");
        assert!(
            GaussianPackageRelighting::neutral_proxy_modulation_v1(
                false,
                GaussianPackageCompositingDomain::ReferenceEncoded,
                GaussianPackageRelightingComposite::new(1.0, 2.0, 1.0, 0.5).unwrap(),
                zero_ambient,
                None,
            )
            .is_ok()
        );
        assert!(
            GaussianPackageRelighting::neutral_proxy_modulation_v1(
                true,
                GaussianPackageCompositingDomain::ReferenceEncoded,
                GaussianPackageRelightingComposite::new(0.0, 2.0, 1.0, 0.5).unwrap(),
                zero_ambient,
                None,
            )
            .is_ok()
        );
    }

    #[test]
    fn direction_rotation_is_normalized_deterministic_and_has_fixed_antiparallel_axis() {
        assert_vector_close(
            &gaussian_package_direction_to_light_rotation([0.0, 0.0, 1.0]).unwrap(),
            &[0.0, 0.0, 0.0, 1.0],
        );
        assert_vector_close(
            &gaussian_package_direction_to_light_rotation([0.0, 0.0, -1.0]).unwrap(),
            &[0.0, 1.0, 0.0, 0.0],
        );
        let positive_x = gaussian_package_direction_to_light_rotation([1.0, 0.0, 0.0]).unwrap();
        assert_vector_close(
            &positive_x,
            &[
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
            ],
        );

        let authored = [0.001, 0.0, -0.999_999_5];
        let rotation = gaussian_package_direction_to_light_rotation(authored).unwrap();
        assert_vector_close(
            &gaussian_package_direction_to_light_rotation(authored).unwrap(),
            &rotation,
        );
        let normalized = validate_and_normalize_relighting_direction(authored, "/test").unwrap();
        assert_vector_close(
            &rotate_vector_by_quaternion([0.0, 0.0, 1.0], rotation),
            &normalized,
        );
        let propagation = rotate_vector_by_quaternion([0.0, 0.0, -1.0], rotation);
        assert_vector_close(&propagation, &normalized.map(|component| -component));

        let canonical =
            GaussianPackageRelightingKeyLight::directional([1.0; 3], 1.0, [0.0, 1.000_5, 0.0])
                .unwrap();
        assert_vector_close(&canonical.direction_to_light_package(), &[0.0, 1.0, 0.0]);
        for rejected in [[0.0, 0.0, 0.0], [0.0, 1.002, 0.0], [f32::NAN, 0.0, 1.0]] {
            let error = gaussian_package_direction_to_light_rotation(rejected).unwrap_err();
            assert_eq!(
                error.pointer(),
                "/relighting/keyLight/directionToLightPackage"
            );
        }
    }

    #[test]
    fn valid_package_round_trips_to_one_canonical_byte_sequence() {
        let content = GaussianPackageContent::new("visual", GaussianContentFormat::Ply).unwrap();
        let resources = vec![
            GaussianPackageResource::new(
                "proxy.relighting",
                "companions/proxy.glb",
                5,
                digest('c'),
            )
            .unwrap(),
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
                GaussianPackageCompanion::relighting_proxy(
                    "proxy.relighting",
                    GaussianPackageTransform::default(),
                )
                .unwrap(),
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
            "56feeb7b6a6dda61e81a143abdac01df1239bc6059ea161cd00279a70a040266"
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
        assert!(first.contains(r#""schemaVersion": "0.10""#));
        let retired = first.replace(r#""schemaVersion": "0.10""#, r#""schemaVersion": "0.9""#);
        let error = parse_gaussian_package(retired.as_bytes())
            .expect_err("only Package schemas 0.10 and 0.11 are supported");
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
        assert!(current.contains(r#""schemaVersion": "0.10""#));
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
        let hero = GaussianPackageView::new(
            "hero",
            [0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            GaussianPackageProjection::perspective(48.0).unwrap(),
        )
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
            vec![hero, detail],
            captured,
        )
        .unwrap();

        let first = handoff.to_json_pretty().unwrap();
        let parsed = parse_gaussian_package_view_handoff(first.as_bytes()).unwrap();
        assert_eq!(parsed.to_json_pretty().unwrap(), first);
        assert_eq!(parsed.active_views()[0].id(), "detail");
        assert_eq!(parsed.active_views()[1].id(), "hero");
        assert!(first.ends_with('\n'));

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

        let future = first.replace(r#""schemaVersion": "0.1""#, r#""schemaVersion": "1.0""#);
        assert_eq!(
            parse_gaussian_package_view_handoff(future.as_bytes())
                .unwrap_err()
                .code(),
            GaussianPackageErrorCode::UnsupportedVersion
        );
    }

    #[test]
    fn provenance_keys_are_current_role_typed_and_profiles_are_current_only() {
        assert_eq!(GAUSSIAN_PACKAGE_SCHEMA_VERSION, "0.10");
        assert_eq!(GAUSSIAN_PACKAGE_MAX_SCHEMA_VERSION, "0.11");
        assert_eq!(
            GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE,
            "myth.gaussian-package-build-identity.v0.4"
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
            serde_json::json!("myth.gaussian-package-build-identity.v0.3");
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
  "schemaVersion": "0.11",
  "resources": [
    {{"id":"visual","uri":"scene.ply","byteLength":1,"sha256":"{}"}},
    {{"id":"other","uri":"SCENE.PLY","byteLength":1,"sha256":"{}"}}
  ],
  "content": {{"entry":"visual","format":"ply"}},
  "defaultView": "missing",
  "views": [
    {{
      "id":"hero",
      "position":[0,0,0],
      "rotation":[0,0,0,2],
      "projection":{{"type":"perspective","verticalFovDegrees":50}}
    }}
  ]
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
          "schemaVersion":"0.11"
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

        let incompatible = GaussianPackageCompanion::new(
            GaussianPackageCompanionKind::RelightingProxy,
            GaussianPackageCompanionFormat::PlayCanvasVoxelJson,
            "visual",
            GaussianPackageTransform::default(),
        )
        .unwrap_err();
        assert_eq!(
            incompatible.code(),
            GaussianPackageErrorCode::FormatMismatch
        );

        let missing_packed_digest = GaussianPackageContent::new(
            "visual",
            GaussianContentFormat::MythGaussianStreamV011Packed,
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
                "myth-gaussian-stream-v0.11-loose",
                GaussianContentFormat::MythGaussianStreamV011Loose,
                "0.11",
                true,
            ),
            (
                "myth-gaussian-stream-v0.11-packed",
                GaussianContentFormat::MythGaussianStreamV011Packed,
                "0.11",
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
            GaussianContentFormat::MythGaussianStreamV011Packed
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
            GaussianContentFormat::MythGaussianStreamV011Packed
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
                GaussianContentFormat::MythGaussianStreamV011Loose,
            ),
            (
                "scene.mgs",
                GaussianContentFormat::MythGaussianStreamV011Packed,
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
