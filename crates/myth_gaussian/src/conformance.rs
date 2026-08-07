//! Filesystem-free MGS conformance verification.
//!
//! These verifiers consume caller-supplied bytes only. They are deliberately
//! independent of filesystems, networking, resource decoding, renderers, and
//! GPU APIs so the same checked-in vectors execute on Native and wasm32.

use std::error::Error;
use std::fmt;
use std::ops::Range;

use half::f16;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::reference_math::{GAUSSIAN_REFERENCE_MATH_PROFILE_V1, exp_f32_v1};
use crate::stream::block_q16::{
    GaussianBlockPositionQ16Record, encode_gaussian_block_position_q16_page,
    parse_gaussian_block_position_q16_page,
};
use crate::stream::codebook_q16::{
    GaussianCodebookQ16Record, canonical_gaussian_codebook_q16_position_f32,
    decode_gaussian_codebook_q16_position_component, encode_gaussian_codebook_q16_page,
    parse_gaussian_codebook_q16_page,
};
use crate::stream::codebook_q16_page_rans::decode_gaussian_codebook_q16_page_rans_v1;
use crate::stream::codebook_q16_table_rans::decode_gaussian_codebook_q16_table_rans_v1;
use crate::stream::packed::{
    GAUSSIAN_STREAM_PACKED_HEADER_BYTES, parse_gaussian_stream_packed_header,
    parse_gaussian_stream_packed_index,
};
use crate::stream::quaternion::{
    GAUSSIAN_STREAM_QUATERNION_NORM_SQUARED_TOLERANCE_V1,
    decode_gaussian_codebook_q16_v1_quaternion, decode_gaussian_packed_v1_quaternion,
    validate_gaussian_stream_quaternion_v1,
};
use crate::stream::{
    GAUSSIAN_STREAM_CANONICAL_JSON_F32_PROFILE_V1, GaussianSharedTableCodec, GaussianStream,
    GaussianStreamPageCodec, GaussianStreamResourceEncoding,
    format_gaussian_stream_canonical_f32_v1, parse_gaussian_stream_canonical,
};

/// Public identity of the compact MGS FC structure/codec/resource vector.
pub const MGS_FC_CODEC_VECTOR_V6: &str = "mgs-1.0-fc-codecs-sh4-v6";
/// Public identity of the first MGS reference-math vector.
pub const MGS_SUPPORT_REFERENCE_VECTOR_V1: &str = "mgs-support-reference-v1";
/// Canonical finite-binary32 JSON spelling profile used by MGS v1 manifests.
pub const MGS_CANONICAL_JSON_F32_PROFILE_V1: &str = GAUSSIAN_STREAM_CANONICAL_JSON_F32_PROFILE_V1;
/// Maximum JSON bytes accepted by either compact conformance verifier.
pub const MGS_CONFORMANCE_MAX_VECTOR_BYTES: usize = 128 * 1024;

const MAX_VECTOR_FILES: usize = 32;
const MAX_VECTOR_PAGES: usize = 16;
const MAX_SUPPORT_RECORDS: usize = 16;
const MAX_SUPPORT_SCALE_OVERRIDES: usize = 16;
const MAX_SUPPORT_POSITION_ZERO_CASES: usize = 8;
const MAX_SUPPORT_QUATERNION_CASES: usize = 16;
const MAX_CANONICAL_JSON_CASES: usize = 32;
const FC_INDEX_KIND: &str = "myth.mgs.conformance-index";
const FC_INDEX_SCHEMA_VERSION: &str = "0.1";
const FC_INDEX_SCOPE: &str = "structure-codec-resource-container";
const SUPPORT_VECTOR_KIND: &str = "myth.mgs.support-reference-vector";
const SUPPORT_VECTOR_SCHEMA_VERSION: &str = "1.0";
const FC_MANIFEST_PATH: &str = "loose/scene.myth-gaussian-stream.json";
const FC_PACKED_PATH: &str = "scene.mgs";
const FC_SH4_MANIFEST_PATH: &str = "sh4/loose/scene.myth-gaussian-stream.json";
const FC_SH4_PACKED_PATH: &str = "sh4/scene.mgs";

/// One caller-owned Loose fixture file, addressed by its conformance-index
/// path.
#[derive(Clone, Copy, Debug)]
pub struct GaussianConformanceFile<'a> {
    path: &'a str,
    bytes: &'a [u8],
}

impl<'a> GaussianConformanceFile<'a> {
    #[must_use]
    pub const fn new(path: &'a str, bytes: &'a [u8]) -> Self {
        Self { path, bytes }
    }
}

/// Successful verification summary for the compact structure/codec vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianFcCodecValidation {
    vector_sha256: String,
    packed_container_sha256: String,
    packed_index_sha256: String,
    resource_count: u32,
    page_count: u32,
    physical_splat_count: u64,
    sh4_coefficient_count: u32,
    sh4_words_per_record: u32,
}

impl GaussianFcCodecValidation {
    #[must_use]
    pub fn vector_sha256(&self) -> &str {
        &self.vector_sha256
    }

    #[must_use]
    pub fn packed_container_sha256(&self) -> &str {
        &self.packed_container_sha256
    }

    #[must_use]
    pub fn packed_index_sha256(&self) -> &str {
        &self.packed_index_sha256
    }

    #[must_use]
    pub const fn resource_count(&self) -> u32 {
        self.resource_count
    }

    #[must_use]
    pub const fn page_count(&self) -> u32 {
        self.page_count
    }

    #[must_use]
    pub const fn physical_splat_count(&self) -> u64 {
        self.physical_splat_count
    }

    #[must_use]
    pub const fn sh4_coefficient_count(&self) -> u32 {
        self.sh4_coefficient_count
    }

    #[must_use]
    pub const fn sh4_words_per_record(&self) -> u32 {
        self.sh4_words_per_record
    }
}

/// One target-independent codec reconstruction used by the support verifier
/// and its offline finite-support extension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCodecReferenceSplat {
    position: [f32; 3],
    rotation_wxyz: [f32; 4],
    scale: [f32; 3],
}

impl GaussianCodecReferenceSplat {
    #[must_use]
    pub const fn position(self) -> [f32; 3] {
        self.position
    }

    #[must_use]
    pub const fn rotation_wxyz(self) -> [f32; 4] {
        self.rotation_wxyz
    }

    #[must_use]
    pub const fn scale(self) -> [f32; 3] {
        self.scale
    }
}

/// Successful verification summary for the target-independent subset of the
/// support/reference vector.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianSupportReferenceCoreValidation {
    vector_sha256: String,
    packed: GaussianCodecReferenceSplat,
    block_q16: Vec<GaussianCodecReferenceSplat>,
    codebook_q16: Vec<GaussianCodecReferenceSplat>,
    codebook_position_zero_count: u32,
    quaternion_boundary_count: u32,
    canonical_json_case_count: u32,
}

impl GaussianSupportReferenceCoreValidation {
    #[must_use]
    pub fn vector_sha256(&self) -> &str {
        &self.vector_sha256
    }

    #[must_use]
    pub const fn page_path_count(&self) -> u32 {
        3
    }

    #[must_use]
    pub fn reconstructed_splat_count(&self) -> u32 {
        1 + self.block_q16.len() as u32 + self.codebook_q16.len() as u32
    }

    #[must_use]
    pub const fn packed(&self) -> GaussianCodecReferenceSplat {
        self.packed
    }

    #[must_use]
    pub fn block_q16(&self) -> &[GaussianCodecReferenceSplat] {
        &self.block_q16
    }

    #[must_use]
    pub fn codebook_q16(&self) -> &[GaussianCodecReferenceSplat] {
        &self.codebook_q16
    }

    #[must_use]
    pub const fn codebook_position_zero_count(&self) -> u32 {
        self.codebook_position_zero_count
    }

    #[must_use]
    pub const fn quaternion_boundary_count(&self) -> u32 {
        self.quaternion_boundary_count
    }

    #[must_use]
    pub const fn canonical_json_case_count(&self) -> u32 {
        self.canonical_json_case_count
    }
}

/// One bounded conformance-vector diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianConformanceError {
    message: String,
}

impl GaussianConformanceError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GaussianConformanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for GaussianConformanceError {}

/// Verifies the compact FC structure/codec vector without filesystem access.
///
/// `loose_files` contains the remaining files named by the vector index:
/// Resource payloads plus auxiliary SH4 loose and Packed vectors. The primary
/// manifest and Packed container are passed separately because their canonical
/// paths are fixed by this vector generation.
pub fn verify_mgs_fc_codec_vector_v6(
    index_bytes: &[u8],
    manifest_bytes: &[u8],
    packed_bytes: &[u8],
    loose_files: &[GaussianConformanceFile<'_>],
) -> Result<GaussianFcCodecValidation, GaussianConformanceError> {
    check_byte_limit("FC index", index_bytes)?;
    check_byte_limit("FC manifest", manifest_bytes)?;
    check_byte_limit("FC Packed container", packed_bytes)?;
    if loose_files.len() > MAX_VECTOR_FILES {
        return Err(invalid(format!(
            "FC vector has {} Loose files; maximum is {MAX_VECTOR_FILES}",
            loose_files.len()
        )));
    }
    for (index, file) in loose_files.iter().enumerate() {
        check_byte_limit(&format!("FC Loose file {index}"), file.bytes)?;
        if file.path.is_empty() || file.path == FC_MANIFEST_PATH || file.path == FC_PACKED_PATH {
            return Err(invalid(format!(
                "FC Loose file {index} has an invalid Resource path"
            )));
        }
        if loose_files[..index]
            .iter()
            .any(|previous| previous.path == file.path)
        {
            return Err(invalid(format!(
                "FC Loose file path '{}' is duplicated",
                file.path
            )));
        }
    }

    let index: FcIndex = serde_json::from_slice(index_bytes)
        .map_err(|error| invalid(format!("FC index is invalid JSON: {error}")))?;
    if index.files.len() > MAX_VECTOR_FILES || index.decode.pages.len() > MAX_VECTOR_PAGES {
        return Err(invalid("FC index exceeds compact vector case limits"));
    }
    if index.kind != FC_INDEX_KIND
        || index.schema_version != FC_INDEX_SCHEMA_VERSION
        || index.vector_id != MGS_FC_CODEC_VECTOR_V6
        || index.scope != FC_INDEX_SCOPE
    {
        return Err(invalid("unsupported FC structure/codec vector header"));
    }
    if index.files.len() != loose_files.len() + 2 {
        return Err(invalid(
            "FC index must list every Loose Resource plus manifest and Packed container",
        ));
    }
    for (file_index, file) in index.files.iter().enumerate() {
        if index.files[..file_index]
            .iter()
            .any(|previous| previous.path == file.path)
        {
            return Err(invalid(format!(
                "FC index file path '{}' is duplicated",
                file.path
            )));
        }
        let bytes = match file.path.as_str() {
            FC_MANIFEST_PATH => manifest_bytes,
            FC_PACKED_PATH => packed_bytes,
            path => find_file(loose_files, path)
                .ok_or_else(|| invalid(format!("FC file '{path}' was not supplied")))?,
        };
        if bytes.len() as u64 != file.byte_length || sha256(bytes) != file.sha256 {
            return Err(invalid(format!(
                "FC file '{}' does not match its length/SHA-256 identity",
                file.path
            )));
        }
    }

    if packed_bytes.len() < GAUSSIAN_STREAM_PACKED_HEADER_BYTES {
        return Err(invalid(
            "FC Packed container is shorter than its fixed header",
        ));
    }
    let header =
        parse_gaussian_stream_packed_header(&packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES])
            .map_err(|error| invalid(format!("FC Packed header: {error}")))?;
    if header.file_length() != packed_bytes.len() as u64
        || header.to_bytes().as_slice() != &packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES]
    {
        return Err(invalid("FC Packed header is not its canonical byte form"));
    }
    let packed_manifest = checked_range(packed_bytes, header.manifest_range())?;
    let packed_bindings = checked_range(packed_bytes, header.binding_table_range())?;
    if packed_manifest != manifest_bytes {
        return Err(invalid(
            "FC Loose and Packed manifests do not contain identical bytes",
        ));
    }
    let (packed_stream, packed_layout) = parse_gaussian_stream_packed_index(
        &packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES],
        packed_manifest,
        packed_bindings,
        packed_bytes.len() as u64,
    )
    .map_err(|error| invalid(format!("FC Packed metadata index: {error}")))?;
    let loose_stream = parse_gaussian_stream_canonical(manifest_bytes)
        .map_err(|error| invalid(format!("FC canonical Loose manifest: {error}")))?;
    if packed_stream != loose_stream
        || loose_stream
            .to_json_canonical()
            .map_err(|error| invalid(format!("FC canonical serialization: {error}")))?
            .as_bytes()
            != manifest_bytes
    {
        return Err(invalid(
            "FC Loose/Packed logical stream or canonical bytes differ",
        ));
    }

    let mut packed_index_hasher = Sha256::new();
    packed_index_hasher.update(&packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES]);
    packed_index_hasher.update(packed_manifest);
    packed_index_hasher.update(packed_bindings);
    let packed_index_sha256 = format!("{:x}", packed_index_hasher.finalize());
    let packed_container_sha256 = sha256(packed_bytes);
    if packed_bytes.len() as u64 != index.packed.byte_length
        || packed_index_sha256 != index.packed.index_sha256
        || packed_container_sha256 != index.packed.container_sha256
    {
        return Err(invalid("FC Packed summary identity mismatch"));
    }

    for (resource_index, resource) in loose_stream.resources().iter().enumerate() {
        let path = format!("loose/{}", resource.uri());
        let loose_bytes = find_file(loose_files, &path)
            .ok_or_else(|| invalid(format!("FC Resource '{path}' was not supplied")))?;
        if loose_bytes.len() as u64 != resource.byte_length()
            || sha256(loose_bytes) != resource.sha256()
        {
            return Err(invalid(format!(
                "FC Resource '{path}' does not match its manifest identity"
            )));
        }
        let binding = packed_layout.bindings()[resource_index];
        if binding.resource().index() as usize != resource_index
            || checked_range(packed_bytes, binding.range())? != loose_bytes
        {
            return Err(invalid(format!(
                "FC Resource '{path}' differs between Loose and Packed transport"
            )));
        }
    }

    if loose_stream.pages().len() as u32 != index.decode.page_count
        || loose_stream
            .pages()
            .iter()
            .map(|page| u64::from(page.splat_count()))
            .sum::<u64>()
            != index.decode.physical_splat_count
    {
        return Err(invalid(
            "FC decoded Page/splat counts differ from the index",
        ));
    }
    verify_fc_page_contracts(&loose_stream, loose_files, &index.decode.pages)?;
    verify_fc_shared_table_contracts(&loose_stream, loose_files)?;
    let (sh4_coefficient_count, sh4_words_per_record) =
        verify_fc_sh4_exact_contract(&index.sh4_exact, loose_files)?;

    Ok(GaussianFcCodecValidation {
        vector_sha256: sha256(index_bytes),
        packed_container_sha256,
        packed_index_sha256,
        resource_count: u32::try_from(loose_stream.resources().len())
            .map_err(|_| invalid("FC Resource count exceeds u32"))?,
        page_count: index.decode.page_count,
        physical_splat_count: index.decode.physical_splat_count,
        sh4_coefficient_count,
        sh4_words_per_record,
    })
}

fn verify_fc_sh4_exact_contract(
    expected: &FcSh4ExactSummary,
    files: &[GaussianConformanceFile<'_>],
) -> Result<(u32, u32), GaussianConformanceError> {
    if expected.schema_version != "0.11"
        || expected.sh_degree != 4
        || expected.coefficient_count != 25
        || expected.words_per_record != 38
        || expected.page_codec != "myth-packed-v1"
        || expected.shared_table_codec != "myth-sh-f16-v1"
        || expected.transports != ["loose", "packed"]
    {
        return Err(invalid("FC SH4 exact summary is not the MGS 0.11 contract"));
    }
    let manifest_bytes = find_file(files, FC_SH4_MANIFEST_PATH)
        .ok_or_else(|| invalid("FC SH4 Loose manifest was not supplied"))?;
    let packed_bytes = find_file(files, FC_SH4_PACKED_PATH)
        .ok_or_else(|| invalid("FC SH4 Packed container was not supplied"))?;
    if packed_bytes.len() as u64 != expected.packed_byte_length
        || sha256(packed_bytes) != expected.packed_sha256
    {
        return Err(invalid("FC SH4 Packed summary identity mismatch"));
    }

    let loose_stream = parse_gaussian_stream_canonical(manifest_bytes)
        .map_err(|error| invalid(format!("FC SH4 canonical Loose manifest: {error}")))?;
    if loose_stream
        .to_json_canonical()
        .map_err(|error| invalid(format!("FC SH4 canonical serialization: {error}")))?
        .as_bytes()
        != manifest_bytes
        || loose_stream.profile().sh_degree() != 4
        || loose_stream.resources().len() != 2
        || loose_stream.pages().len() != 1
        || loose_stream.shared_tables().len() != 1
    {
        return Err(invalid(
            "FC SH4 Loose stream shape is not canonical exact SH4",
        ));
    }
    let page = &loose_stream.pages()[0];
    let table = &loose_stream.shared_tables()[0];
    if page.codec() != GaussianStreamPageCodec::MythPackedV1
        || page.splat_count() != 1
        || table.codec() != GaussianSharedTableCodec::MythShF16V1
        || table.entry_count() != 1
    {
        return Err(invalid(
            "FC SH4 Page/table does not use exact MythPacked/f16",
        ));
    }
    let coefficients = loose_stream
        .resource(table.coefficients())
        .ok_or_else(|| invalid("FC SH4 SharedTable Resource is missing"))?;
    if coefficients.encoding() != GaussianStreamResourceEncoding::Identity
        || coefficients.decoded_byte_length() != 38 * 4
    {
        return Err(invalid(
            "FC SH4 f16 record is not one exact 38-word Resource",
        ));
    }
    let coefficients_path = format!("sh4/loose/{}", coefficients.uri());
    let coefficient_bytes = find_file(files, &coefficients_path)
        .ok_or_else(|| invalid("FC SH4 f16 Resource was not supplied"))?;
    if coefficient_bytes.len() as u64 != coefficients.byte_length()
        || sha256(coefficient_bytes) != coefficients.sha256()
        || coefficient_bytes.len() != 38 * 4
        || u32::from_le_bytes(
            coefficient_bytes[144..148]
                .try_into()
                .expect("fixed SH4 word slice"),
        ) != 0x4000_3c00
        || u32::from_le_bytes(
            coefficient_bytes[148..152]
                .try_into()
                .expect("fixed SH4 word slice"),
        ) != 0x0000_4200
    {
        return Err(invalid(
            "FC SH4 f16 Resource truncates or changes coefficient 24",
        ));
    }

    if packed_bytes.len() < GAUSSIAN_STREAM_PACKED_HEADER_BYTES {
        return Err(invalid(
            "FC SH4 Packed container is shorter than its header",
        ));
    }
    let header =
        parse_gaussian_stream_packed_header(&packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES])
            .map_err(|error| invalid(format!("FC SH4 Packed header: {error}")))?;
    if header.file_length() != packed_bytes.len() as u64 {
        return Err(invalid(
            "FC SH4 Packed header length differs from its bytes",
        ));
    }
    let packed_manifest = checked_range(packed_bytes, header.manifest_range())?;
    let packed_bindings = checked_range(packed_bytes, header.binding_table_range())?;
    let (packed_stream, layout) = parse_gaussian_stream_packed_index(
        &packed_bytes[..GAUSSIAN_STREAM_PACKED_HEADER_BYTES],
        packed_manifest,
        packed_bindings,
        packed_bytes.len() as u64,
    )
    .map_err(|error| invalid(format!("FC SH4 Packed metadata index: {error}")))?;
    if packed_manifest != manifest_bytes || packed_stream != loose_stream {
        return Err(invalid("FC SH4 Loose/Packed logical streams differ"));
    }
    for (resource_index, resource) in loose_stream.resources().iter().enumerate() {
        let path = format!("sh4/loose/{}", resource.uri());
        let loose_bytes = find_file(files, &path)
            .ok_or_else(|| invalid(format!("FC SH4 Resource '{path}' was not supplied")))?;
        let binding = layout.bindings()[resource_index];
        if binding.resource().index() as usize != resource_index
            || checked_range(packed_bytes, binding.range())? != loose_bytes
        {
            return Err(invalid(format!(
                "FC SH4 Resource '{path}' differs between Loose and Packed transport"
            )));
        }
    }
    Ok((expected.coefficient_count, expected.words_per_record))
}

/// Verifies the target-independent codec/reference-math subset of the public
/// support vector.
///
/// Offline cook validation extends this same vector with finite-support,
/// covariance-repair, and outward-rounding assertions.
pub fn verify_mgs_support_reference_core_v1(
    bytes: &[u8],
) -> Result<GaussianSupportReferenceCoreValidation, GaussianConformanceError> {
    check_byte_limit("support/reference vector", bytes)?;
    let vector: SupportVector = serde_json::from_slice(bytes)
        .map_err(|error| invalid(format!("support/reference vector is invalid JSON: {error}")))?;
    validate_support_shape(&vector)?;

    let expected = &vector.expected.page_reconstruction;
    let packed = verify_support_packed(&vector.packed, &expected.packed)?;
    let block_q16 = verify_support_block_q16(&vector.block_q16, &expected.block_q16)?;
    let codebook_q16 = verify_support_codebook_q16(&vector.codebook_q16, &expected.codebook_q16)?;
    verify_support_codebook_position_zero(&vector.codebook_position_zero)?;
    verify_support_quaternion_boundary(
        &vector.quaternion_boundary,
        &vector.expected.quaternion_boundary,
    )?;
    verify_canonical_json_f32(&vector.canonical_json_f32)?;

    Ok(GaussianSupportReferenceCoreValidation {
        vector_sha256: sha256(bytes),
        packed,
        block_q16,
        codebook_q16,
        codebook_position_zero_count: u32::try_from(vector.codebook_position_zero.len())
            .map_err(|_| invalid("support/reference position-zero count exceeds u32"))?,
        quaternion_boundary_count: u32::try_from(vector.quaternion_boundary.len())
            .map_err(|_| invalid("support/reference quaternion count exceeds u32"))?,
        canonical_json_case_count: u32::try_from(vector.canonical_json_f32.len())
            .map_err(|_| invalid("canonical JSON case count exceeds u32"))?,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcIndex {
    kind: String,
    schema_version: String,
    vector_id: String,
    scope: String,
    files: Vec<FcFileDigest>,
    decode: FcDecodeSummary,
    packed: FcPackedSummary,
    sh4_exact: FcSh4ExactSummary,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcFileDigest {
    path: String,
    byte_length: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcDecodeSummary {
    page_count: u32,
    physical_splat_count: u64,
    pages: Vec<FcPageSummary>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcPageSummary {
    codec: String,
    splat_count: u32,
    position_f32_bits: Vec<[String; 3]>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcPackedSummary {
    byte_length: u64,
    index_sha256: String,
    container_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FcSh4ExactSummary {
    schema_version: String,
    sh_degree: u8,
    coefficient_count: u32,
    words_per_record: u32,
    page_codec: String,
    shared_table_codec: String,
    transports: Vec<String>,
    packed_byte_length: u64,
    packed_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportVector {
    kind: String,
    schema_version: String,
    vector_id: String,
    profiles: SupportProfiles,
    packed: SupportPacked,
    block_q16: SupportBlockQ16,
    codebook_q16: SupportCodebookQ16,
    codebook_position_zero: Vec<SupportCodebookPositionZero>,
    quaternion_boundary: Vec<SupportQuaternionBoundary>,
    canonical_json_f32: Vec<SupportCanonicalJsonF32>,
    psd_repair: serde_json::Value,
    outward_f32: serde_json::Value,
    expected: SupportExpected,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportProfiles {
    reference_math: String,
    support_bounds: String,
    quaternion_norm_squared_tolerance_f64_bits: String,
    canonical_json_f32: String,
    psd_repair: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportPacked {
    words_u32_bits: [String; 6],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportBlockQ16 {
    records: Vec<SupportBlockRecord>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportBlockRecord {
    position_f32_bits: [String; 3],
    packed_tail_u32_bits: [String; 3],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportCodebookQ16 {
    position_log_min_f64_bits: [String; 3],
    position_log_max_f64_bits: [String; 3],
    scale_log_default_f32_bits: String,
    scale_log_overrides: Vec<SupportScaleOverride>,
    records: Vec<SupportCodebookRecord>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportScaleOverride {
    index: u8,
    value_f32_bits: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportCodebookRecord {
    position_codes: [u16; 3],
    scale_codes: [u8; 3],
    quaternion_codes: [u8; 3],
    quaternion_selector: u8,
    opacity_code: u8,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportCodebookPositionZero {
    id: String,
    log_min_f64_bits: String,
    log_max_f64_bits: String,
    code: u16,
    expected_f32_bits: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportQuaternionBoundary {
    id: String,
    component_f32_bits: [String; 4],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportCanonicalJsonF32 {
    id: String,
    bits: String,
    json: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportExpected {
    page_reconstruction: SupportPageReconstruction,
    quaternion_boundary: Vec<SupportQuaternionBoundaryResult>,
    psd_repair: serde_json::Value,
    outward_f32: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportPageReconstruction {
    packed: SupportPageResult,
    block_q16: SupportBlockQ16Result,
    codebook_q16: SupportPageResult,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportPageResult {
    encoded_sha256: String,
    records: Vec<SupportReconstructedSplat>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportBlockQ16Result {
    encoded_sha256: String,
    maximum_position_error_f32_bits: String,
    records: Vec<SupportReconstructedSplat>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportReconstructedSplat {
    #[serde(rename = "positionF32Bits")]
    position: [String; 3],
    #[serde(rename = "rotationWxyzF32Bits")]
    rotation_wxyz: [String; 4],
    #[serde(rename = "scaleF32Bits")]
    scale: [String; 3],
    #[serde(rename = "supportMinimumF32Bits")]
    _support_minimum_f32_bits: [String; 3],
    #[serde(rename = "supportMaximumF32Bits")]
    _support_maximum_f32_bits: [String; 3],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SupportQuaternionBoundaryResult {
    id: String,
    accepted: bool,
    error_code: Option<String>,
    norm_squared_f64_bits: Option<String>,
}

fn validate_support_shape(vector: &SupportVector) -> Result<(), GaussianConformanceError> {
    if vector.kind != SUPPORT_VECTOR_KIND
        || vector.schema_version != SUPPORT_VECTOR_SCHEMA_VERSION
        || vector.vector_id != MGS_SUPPORT_REFERENCE_VECTOR_V1
        || vector.profiles.reference_math != GAUSSIAN_REFERENCE_MATH_PROFILE_V1
        || vector.profiles.canonical_json_f32 != MGS_CANONICAL_JSON_F32_PROFILE_V1
        || vector.profiles.quaternion_norm_squared_tolerance_f64_bits
            != format!(
                "{:016x}",
                GAUSSIAN_STREAM_QUATERNION_NORM_SQUARED_TOLERANCE_V1.to_bits()
            )
    {
        return Err(invalid(
            "unsupported support/reference vector header or math profile",
        ));
    }
    if vector.block_q16.records.is_empty()
        || vector.block_q16.records.len() > MAX_SUPPORT_RECORDS
        || vector.codebook_q16.records.is_empty()
        || vector.codebook_q16.records.len() > MAX_SUPPORT_RECORDS
        || vector.codebook_q16.scale_log_overrides.len() > MAX_SUPPORT_SCALE_OVERRIDES
        || vector.codebook_position_zero.is_empty()
        || vector.codebook_position_zero.len() > MAX_SUPPORT_POSITION_ZERO_CASES
        || vector.quaternion_boundary.is_empty()
        || vector.quaternion_boundary.len() > MAX_SUPPORT_QUATERNION_CASES
        || vector.canonical_json_f32.is_empty()
        || vector.canonical_json_f32.len() > MAX_CANONICAL_JSON_CASES
    {
        return Err(invalid(
            "support/reference vector exceeds compact case-count bounds",
        ));
    }
    let expected = &vector.expected.page_reconstruction;
    if expected.packed.records.len() != 1
        || expected.block_q16.records.len() != vector.block_q16.records.len()
        || expected.codebook_q16.records.len() != vector.codebook_q16.records.len()
        || vector.expected.quaternion_boundary.len() != vector.quaternion_boundary.len()
    {
        return Err(invalid(
            "support/reference expected-output counts do not match inputs",
        ));
    }
    let _ = (
        &vector.profiles.support_bounds,
        &vector.profiles.psd_repair,
        &vector.psd_repair,
        &vector.outward_f32,
        &vector.expected.psd_repair,
        &vector.expected.outward_f32,
    );
    Ok(())
}

fn verify_support_codebook_position_zero(
    cases: &[SupportCodebookPositionZero],
) -> Result<(), GaussianConformanceError> {
    for case in cases {
        let log_min = f64::from_bits(parse_u64_hex(
            &case.log_min_f64_bits,
            "support codebook-Q16 zero log minimum",
        )?);
        let log_max = f64::from_bits(parse_u64_hex(
            &case.log_max_f64_bits,
            "support codebook-Q16 zero log maximum",
        )?);
        let decoded = decode_gaussian_codebook_q16_position_component(log_min, log_max, case.code);
        let actual = canonical_gaussian_codebook_q16_position_f32(decoded).to_bits();
        let expected = parse_u32_hex(
            &case.expected_f32_bits,
            "support codebook-Q16 canonical zero",
        )?;
        if case.id.is_empty()
            || expected != 0
            || actual != expected
            || !(decoded.is_sign_negative() && decoded != 0.0)
        {
            return Err(invalid(format!(
                "support codebook-Q16 position-zero case '{}' differs from fixed output",
                case.id
            )));
        }
    }
    Ok(())
}

fn verify_support_packed(
    input: &SupportPacked,
    expected: &SupportPageResult,
) -> Result<GaussianCodecReferenceSplat, GaussianConformanceError> {
    let words = u32_array(&input.words_u32_bits, "support Packed words")?;
    let bytes = words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let record = &expected.records[0];
    let position = [words[0], words[1], words[2]].map(f32::from_bits);
    let rotation = decode_gaussian_packed_v1_quaternion(words[3])
        .map_err(|error| invalid(format!("support Packed quaternion: {error}")))?;
    let scale = decode_packed_scale(words);
    if sha256(&bytes) != expected.encoded_sha256
        || f32_bits(position) != record.position
        || f32_bits(rotation) != record.rotation_wxyz
        || f32_bits(scale) != record.scale
    {
        return Err(invalid(
            "support Packed reconstruction differs from fixed outputs",
        ));
    }
    reference_splat(position, rotation, scale, "support Packed reconstruction")
}

fn verify_support_block_q16(
    input: &SupportBlockQ16,
    expected: &SupportBlockQ16Result,
) -> Result<Vec<GaussianCodecReferenceSplat>, GaussianConformanceError> {
    let records = input
        .records
        .iter()
        .map(|record| {
            GaussianBlockPositionQ16Record::new(
                f32_array(&record.position_f32_bits, "support block-Q16 position")?,
                u32_array(
                    &record.packed_tail_u32_bits,
                    "support block-Q16 packed tail",
                )?,
            )
            .map_err(|error| invalid(format!("support block-Q16 record: {error}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let encoding = encode_gaussian_block_position_q16_page(&records)
        .map_err(|error| invalid(format!("support block-Q16 encode: {error}")))?;
    if format!("{:08x}", encoding.max_position_error().to_bits())
        != expected.maximum_position_error_f32_bits
    {
        return Err(invalid("support block-Q16 maximum position error differs"));
    }
    let bytes = encoding.into_bytes();
    if sha256(&bytes) != expected.encoded_sha256 {
        return Err(invalid("support block-Q16 encoded SHA-256 differs"));
    }
    let decoded = parse_gaussian_block_position_q16_page(&bytes, records.len() as u32)
        .map_err(|error| invalid(format!("support block-Q16 parse: {error}")))?
        .decode_records()
        .map_err(|error| invalid(format!("support block-Q16 decode: {error}")))?;
    let reconstructed = decoded
        .iter()
        .zip(&expected.records)
        .map(|(record, expected)| {
            let position = record.position();
            let rotation = decode_gaussian_packed_v1_quaternion(record.packed_tail()[0])
                .map_err(|error| invalid(format!("support block-Q16 quaternion: {error}")))?;
            let tail = record.packed_tail();
            let scale = decode_packed_scale([0, 0, 0, tail[0], tail[1], tail[2]]);
            if f32_bits(position) != expected.position
                || f32_bits(rotation) != expected.rotation_wxyz
                || f32_bits(scale) != expected.scale
            {
                return Err(invalid(
                    "support block-Q16 reconstruction differs from fixed outputs",
                ));
            }
            reference_splat(
                position,
                rotation,
                scale,
                "support block-Q16 reconstruction",
            )
        })
        .collect::<Result<Vec<_>, GaussianConformanceError>>()?;
    Ok(reconstructed)
}

fn verify_support_codebook_q16(
    input: &SupportCodebookQ16,
    expected: &SupportPageResult,
) -> Result<Vec<GaussianCodecReferenceSplat>, GaussianConformanceError> {
    let source_records = input
        .records
        .iter()
        .map(|record| {
            GaussianCodebookQ16Record::new(
                record.position_codes,
                record.scale_codes,
                record.quaternion_codes,
                record.quaternion_selector,
                [0; 3],
                record.opacity_code,
                None,
            )
            .map_err(|error| invalid(format!("support codebook-Q16 record: {error}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let log_min = f64_array(
        &input.position_log_min_f64_bits,
        "support codebook-Q16 log minimum",
    )?;
    let log_max = f64_array(
        &input.position_log_max_f64_bits,
        "support codebook-Q16 log maximum",
    )?;
    let bytes = encode_gaussian_codebook_q16_page(0, log_min, log_max, &source_records)
        .map_err(|error| invalid(format!("support codebook-Q16 encode: {error}")))?;
    if sha256(&bytes) != expected.encoded_sha256 {
        return Err(invalid("support codebook-Q16 encoded SHA-256 differs"));
    }
    let page = parse_gaussian_codebook_q16_page(&bytes, source_records.len() as u32, 0)
        .map_err(|error| invalid(format!("support codebook-Q16 parse: {error}")))?;
    let mut scale_codebook =
        [parse_f32_hex(&input.scale_log_default_f32_bits, "support scale default")?; 256];
    for override_value in &input.scale_log_overrides {
        scale_codebook[override_value.index as usize] =
            parse_f32_hex(&override_value.value_f32_bits, "support scale override")?;
    }
    let decoded = page
        .decode_records()
        .map_err(|error| invalid(format!("support codebook-Q16 decode: {error}")))?;
    decoded
        .iter()
        .zip(&expected.records)
        .map(|(record, expected)| {
            let position = page.decode_position_codes_f32(record.position_codes());
            let rotation = decode_gaussian_codebook_q16_v1_quaternion(
                record.quaternion_codes(),
                record.quaternion_selector(),
            )
            .map_err(|error| invalid(format!("support codebook-Q16 quaternion: {error}")))?;
            let scale = record
                .scale_codes()
                .map(|index| exp_f32_v1(scale_codebook[index as usize]));
            if f32_bits(position) != expected.position
                || f32_bits(rotation) != expected.rotation_wxyz
                || f32_bits(scale) != expected.scale
            {
                return Err(invalid(
                    "support codebook-Q16 reconstruction differs from fixed outputs",
                ));
            }
            reference_splat(
                position,
                rotation,
                scale,
                "support codebook-Q16 reconstruction",
            )
        })
        .collect()
}

fn verify_support_quaternion_boundary(
    input: &[SupportQuaternionBoundary],
    expected: &[SupportQuaternionBoundaryResult],
) -> Result<(), GaussianConformanceError> {
    for (input, expected) in input.iter().zip(expected) {
        let quaternion = f32_array(
            &input.component_f32_bits,
            "support quaternion-boundary components",
        )?;
        let (accepted, error_code, norm_squared) =
            match validate_gaussian_stream_quaternion_v1(quaternion) {
                Ok(()) => (true, None, None),
                Err(error) => (
                    false,
                    Some(error.code().as_str()),
                    error
                        .norm_squared()
                        .map(|value| format!("{:016x}", value.to_bits())),
                ),
            };
        if input.id != expected.id
            || accepted != expected.accepted
            || error_code != expected.error_code.as_deref()
            || norm_squared != expected.norm_squared_f64_bits
        {
            return Err(invalid(format!(
                "support quaternion boundary '{}' differs from fixed output",
                input.id
            )));
        }
    }
    Ok(())
}

fn verify_canonical_json_f32(
    cases: &[SupportCanonicalJsonF32],
) -> Result<(), GaussianConformanceError> {
    let mut has_zero = false;
    let mut has_negative = false;
    let mut has_adjacent_one = false;
    let mut has_subnormal_edge = false;
    let mut has_normal_edge = false;
    let mut has_scientific = false;
    let mut has_fixed = false;
    let mut has_maximum = false;
    for case in cases {
        let bits = parse_u32_hex(&case.bits, "canonical JSON f32 bits")?;
        if bits == 0x8000_0000 {
            return Err(invalid(
                "canonical JSON f32 vectors must reject, not serialize, negative zero",
            ));
        }
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            return Err(invalid(format!(
                "canonical JSON f32 case '{}' is not finite",
                case.id
            )));
        }
        let actual = format_gaussian_stream_canonical_f32_v1(value)
            .ok_or_else(|| invalid("canonical JSON f32 case is not serializable"))?;
        if actual != case.json {
            return Err(invalid(format!(
                "canonical JSON f32 case '{}' produced '{actual}', expected '{}'",
                case.id, case.json
            )));
        }
        has_zero |= bits == 0;
        has_negative |= value.is_sign_negative();
        has_adjacent_one |= matches!(bits, 0x3f7f_ffff | 0x3f80_0001);
        has_subnormal_edge |= matches!(bits, 0x0000_0001 | 0x007f_ffff);
        has_normal_edge |= bits == 0x0080_0000;
        has_scientific |= case.json.contains('e');
        has_fixed |= case.json.contains('.') && !case.json.contains('e');
        has_maximum |= bits == 0x7f7f_ffff;
    }
    if ![
        has_zero,
        has_negative,
        has_adjacent_one,
        has_subnormal_edge,
        has_normal_edge,
        has_scientific,
        has_fixed,
        has_maximum,
    ]
    .into_iter()
    .all(|covered| covered)
    {
        return Err(invalid(
            "canonical JSON f32 vector does not cover every required numeric boundary",
        ));
    }
    Ok(())
}

fn verify_fc_page_contracts(
    stream: &GaussianStream,
    files: &[GaussianConformanceFile<'_>],
    expected_pages: &[FcPageSummary],
) -> Result<(), GaussianConformanceError> {
    if stream.pages().len() != expected_pages.len() {
        return Err(invalid("FC Page summary count differs from the manifest"));
    }
    let mut native_page_count = 0_u32;
    for (page_index, (page, expected)) in stream.pages().iter().zip(expected_pages).enumerate() {
        if expected.codec != page_codec_name(page.codec())
            || expected.splat_count != page.splat_count()
            || expected.position_f32_bits.len() != page.splat_count() as usize
        {
            return Err(invalid(format!(
                "FC Page {page_index} summary metadata differs from the manifest"
            )));
        }
        let resource = stream
            .resource(page.geometry())
            .ok_or_else(|| invalid("FC Page geometry Resource does not resolve"))?;
        let entry_count = stream
            .shared_table(page.shared_table())
            .ok_or_else(|| invalid("FC Page SharedTable does not resolve"))?
            .entry_count();
        let path = format!("loose/{}", resource.uri());
        let stored_bytes = find_file(files, &path)
            .ok_or_else(|| invalid(format!("FC Page geometry '{path}' was not supplied")))?;
        let decoded;
        let bytes = match resource.encoding() {
            GaussianStreamResourceEncoding::Identity => stored_bytes,
            GaussianStreamResourceEncoding::CodebookQ16PageRansV1 => {
                native_page_count = native_page_count
                    .checked_add(1)
                    .ok_or_else(|| invalid("FC native Page count overflowed u32"))?;
                decoded = decode_gaussian_codebook_q16_page_rans_v1(
                    stored_bytes,
                    page.splat_count(),
                    stream.profile().sh_degree(),
                    entry_count,
                )
                .map_err(|error| invalid(format!("FC Codebook-Q16 Page rANS envelope: {error}")))?;
                let decoded_length = u64::try_from(decoded.len())
                    .map_err(|_| invalid("FC decoded Page length exceeds u64"))?;
                if decoded_length != resource.decoded_byte_length() {
                    return Err(invalid(format!(
                        "FC Page {page_index} decoded to {} bytes; manifest declares {}",
                        decoded.len(),
                        resource.decoded_byte_length()
                    )));
                }
                decoded.as_slice()
            }
            _ => {
                return Err(invalid(
                    "FC Page geometry must use identity or codebook-q16-page-rans-v1",
                ));
            }
        };
        let positions = match page.codec() {
            GaussianStreamPageCodec::MythPackedV1 => {
                if bytes.len() != page.splat_count() as usize * 24 {
                    return Err(invalid("FC Packed Page length is invalid"));
                }
                bytes
                    .chunks_exact(24)
                    .map(|record| {
                        let quaternion_word =
                            u32::from_le_bytes(record[12..16].try_into().unwrap());
                        decode_gaussian_packed_v1_quaternion(quaternion_word)
                            .map_err(|error| invalid(format!("FC Packed quaternion: {error}")))?;
                        Ok(std::array::from_fn(|axis| {
                            f32::from_le_bytes(record[axis * 4..axis * 4 + 4].try_into().unwrap())
                        }))
                    })
                    .collect::<Result<Vec<_>, GaussianConformanceError>>()?
            }
            GaussianStreamPageCodec::MythBlockPositionQ16V1 => {
                parse_gaussian_block_position_q16_page(bytes, page.splat_count())
                    .map_err(|error| invalid(format!("FC block-Q16 Page: {error}")))?
                    .decode_records()
                    .map_err(|error| invalid(format!("FC block-Q16 records: {error}")))?
                    .into_iter()
                    .map(|record| {
                        decode_gaussian_packed_v1_quaternion(record.packed_tail()[0]).map_err(
                            |error| invalid(format!("FC block-Q16 quaternion: {error}")),
                        )?;
                        Ok(record.position())
                    })
                    .collect::<Result<Vec<_>, GaussianConformanceError>>()?
            }
            GaussianStreamPageCodec::MythCodebookQ16V1 => {
                let encoded = parse_gaussian_codebook_q16_page(
                    bytes,
                    page.splat_count(),
                    stream.profile().sh_degree(),
                )
                .map_err(|error| invalid(format!("FC codebook-Q16 Page: {error}")))?;
                encoded
                    .decode_records()
                    .map_err(|error| invalid(format!("FC codebook-Q16 records: {error}")))?
                    .into_iter()
                    .map(|record| {
                        decode_gaussian_codebook_q16_v1_quaternion(
                            record.quaternion_codes(),
                            record.quaternion_selector(),
                        )
                        .map_err(|error| invalid(format!("FC codebook-Q16 quaternion: {error}")))?;
                        Ok(encoded.decode_position_codes_f32(record.position_codes()))
                    })
                    .collect::<Result<Vec<_>, GaussianConformanceError>>()?
            }
        };
        let actual = positions
            .into_iter()
            .map(|position| position.map(|value| format!("{:08x}", value.to_bits())))
            .collect::<Vec<_>>();
        if actual != expected.position_f32_bits {
            return Err(invalid(format!(
                "FC Page {page_index} positions differ from fixed f32 bit patterns"
            )));
        }
    }
    if native_page_count != 1 {
        return Err(invalid(format!(
            "FC v6 must contain exactly one native Codebook-Q16 Page Resource; found {native_page_count}"
        )));
    }
    Ok(())
}

fn verify_fc_shared_table_contracts(
    stream: &GaussianStream,
    files: &[GaussianConformanceFile<'_>],
) -> Result<(), GaussianConformanceError> {
    let mut native_table_count = 0_u32;
    for (table_index, table) in stream.shared_tables().iter().enumerate() {
        let resource = stream
            .resource(table.coefficients())
            .ok_or_else(|| invalid("FC SharedTable coefficients Resource does not resolve"))?;
        if resource.encoding() != GaussianStreamResourceEncoding::CodebookQ16TableRansV1 {
            continue;
        }
        native_table_count = native_table_count
            .checked_add(1)
            .ok_or_else(|| invalid("FC native SharedTable count overflowed u32"))?;
        let path = format!("loose/{}", resource.uri());
        let bytes = find_file(files, &path)
            .ok_or_else(|| invalid(format!("FC SharedTable Resource '{path}' was not supplied")))?;
        let decoded = decode_gaussian_codebook_q16_table_rans_v1(
            bytes,
            table.entry_count(),
            stream.profile().sh_degree(),
        )
        .map_err(|error| {
            invalid(format!(
                "FC SharedTable {table_index} Codebook-Q16 native rANS envelope: {error}"
            ))
        })?;
        let decoded_length = u64::try_from(decoded.len())
            .map_err(|_| invalid("FC decoded SharedTable length exceeds u64"))?;
        if decoded_length != resource.decoded_byte_length() {
            return Err(invalid(format!(
                "FC SharedTable {table_index} decoded to {} bytes; manifest declares {}",
                decoded.len(),
                resource.decoded_byte_length()
            )));
        }
    }
    if native_table_count != 1 {
        return Err(invalid(format!(
            "FC v6 must contain exactly one native Codebook-Q16 SharedTable Resource; found {native_table_count}"
        )));
    }
    Ok(())
}

const fn page_codec_name(codec: GaussianStreamPageCodec) -> &'static str {
    match codec {
        GaussianStreamPageCodec::MythPackedV1 => "myth-packed-v1",
        GaussianStreamPageCodec::MythBlockPositionQ16V1 => "myth-block-position-q16-v1",
        GaussianStreamPageCodec::MythCodebookQ16V1 => "myth-codebook-q16-v1",
    }
}

fn check_byte_limit(label: &str, bytes: &[u8]) -> Result<(), GaussianConformanceError> {
    if bytes.len() > MGS_CONFORMANCE_MAX_VECTOR_BYTES {
        return Err(invalid(format!(
            "{label} has {} bytes; maximum is {MGS_CONFORMANCE_MAX_VECTOR_BYTES}",
            bytes.len()
        )));
    }
    Ok(())
}

fn find_file<'a>(files: &'a [GaussianConformanceFile<'a>], path: &str) -> Option<&'a [u8]> {
    files
        .iter()
        .find(|file| file.path == path)
        .map(|file| file.bytes)
}

fn checked_range(bytes: &[u8], range: Range<u64>) -> Result<&[u8], GaussianConformanceError> {
    let start =
        usize::try_from(range.start).map_err(|_| invalid("Packed range start exceeds usize"))?;
    let end = usize::try_from(range.end).map_err(|_| invalid("Packed range end exceeds usize"))?;
    bytes
        .get(start..end)
        .ok_or_else(|| invalid("Packed range is outside the supplied container"))
}

fn invalid(message: impl Into<String>) -> GaussianConformanceError {
    GaussianConformanceError::new(message)
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn decode_packed_scale(words: [u32; 6]) -> [f32; 3] {
    [
        f16::from_bits(words[4] as u16).to_f32(),
        f16::from_bits((words[4] >> 16) as u16).to_f32(),
        f16::from_bits(words[5] as u16).to_f32(),
    ]
}

fn reference_splat(
    position: [f32; 3],
    rotation_wxyz: [f32; 4],
    scale: [f32; 3],
    field: &str,
) -> Result<GaussianCodecReferenceSplat, GaussianConformanceError> {
    if !position
        .iter()
        .chain(&rotation_wxyz)
        .chain(&scale)
        .all(|value| value.is_finite())
        || scale.iter().any(|value| *value < 0.0)
    {
        return Err(invalid(format!(
            "{field} contains a non-finite factor or negative scale"
        )));
    }
    Ok(GaussianCodecReferenceSplat {
        position,
        rotation_wxyz,
        scale,
    })
}

fn f32_bits<const N: usize>(values: [f32; N]) -> [String; N] {
    values.map(|value| format!("{:08x}", value.to_bits()))
}

fn parse_u32_hex(bits: &str, field: &str) -> Result<u32, GaussianConformanceError> {
    if bits.len() != 8
        || !bits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return Err(invalid(format!(
            "{field} must contain exactly eight hexadecimal digits"
        )));
    }
    u32::from_str_radix(bits, 16).map_err(|error| invalid(format!("{field}: {error}")))
}

fn parse_u64_hex(bits: &str, field: &str) -> Result<u64, GaussianConformanceError> {
    if bits.len() != 16
        || !bits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return Err(invalid(format!(
            "{field} must contain exactly sixteen hexadecimal digits"
        )));
    }
    u64::from_str_radix(bits, 16).map_err(|error| invalid(format!("{field}: {error}")))
}

fn parse_f32_hex(bits: &str, field: &str) -> Result<f32, GaussianConformanceError> {
    Ok(f32::from_bits(parse_u32_hex(bits, field)?))
}

fn u32_array<const N: usize>(
    bits: &[String; N],
    field: &str,
) -> Result<[u32; N], GaussianConformanceError> {
    let mut values = [0; N];
    for (index, bits) in bits.iter().enumerate() {
        values[index] = parse_u32_hex(bits, &format!("{field}/{index}"))?;
    }
    Ok(values)
}

fn f32_array<const N: usize>(
    bits: &[String; N],
    field: &str,
) -> Result<[f32; N], GaussianConformanceError> {
    let mut values = [0.0; N];
    for (index, bits) in bits.iter().enumerate() {
        values[index] = parse_f32_hex(bits, &format!("{field}/{index}"))?;
    }
    Ok(values)
}

fn f64_array<const N: usize>(
    bits: &[String; N],
    field: &str,
) -> Result<[f64; N], GaussianConformanceError> {
    let mut values = [0.0; N];
    for (index, bits) in bits.iter().enumerate() {
        values[index] = f64::from_bits(parse_u64_hex(bits, &format!("{field}/{index}"))?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::{
        MGS_CONFORMANCE_MAX_VECTOR_BYTES, verify_mgs_fc_codec_vector_v6,
        verify_mgs_support_reference_core_v1,
    };

    const SUPPORT_VECTOR: &[u8] =
        include_bytes!("../../../tests/fixtures/mgs-support-reference-v1.json");

    #[test]
    fn conformance_inputs_are_bounded_before_parse_and_case_evaluation() {
        let oversized = vec![b' '; MGS_CONFORMANCE_MAX_VECTOR_BYTES + 1];
        assert!(
            verify_mgs_support_reference_core_v1(&oversized)
                .unwrap_err()
                .to_string()
                .contains("maximum")
        );
        assert!(
            verify_mgs_fc_codec_vector_v6(&[], &[], &oversized, &[])
                .unwrap_err()
                .to_string()
                .contains("Packed container")
        );

        let mut vector: serde_json::Value = serde_json::from_slice(SUPPORT_VECTOR).unwrap();
        let records = vector["blockQ16"]["records"].as_array_mut().unwrap();
        let record = records[0].clone();
        while records.len() <= 16 {
            records.push(record.clone());
        }
        let bytes = serde_json::to_vec(&vector).unwrap();
        assert!(
            verify_mgs_support_reference_core_v1(&bytes)
                .unwrap_err()
                .to_string()
                .contains("case-count bounds")
        );
    }
}
