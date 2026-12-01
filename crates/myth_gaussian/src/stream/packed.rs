//! Pure binary binding schema for aligned, HTTP Range-addressable streams.
//!
//! The packed form does not change [`super::GaussianStream`]. Its fixed header
//! locates the JSON manifest and a table which maps every dense resource ID to
//! one aligned byte range. Payload offsets therefore never leak into MGS JSON.

use std::error::Error;
use std::fmt;
use std::ops::Range;

use super::{
    GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES, GAUSSIAN_STREAM_MAX_RESOURCES, GaussianStream,
    GaussianStreamResourceId, parse_gaussian_stream_canonical,
};

/// Eight-byte packed container signature.
pub const GAUSSIAN_STREAM_PACKED_MAGIC: [u8; 8] = *b"MYTHMGS\0";
/// Exact packed binding schema generation.
pub const GAUSSIAN_STREAM_PACKED_VERSION: u16 = 1;
/// Fixed header length.
pub const GAUSSIAN_STREAM_PACKED_HEADER_BYTES: usize = 64;
/// Fixed resource-binding record length.
pub const GAUSSIAN_STREAM_PACKED_BINDING_BYTES: usize = 32;
/// Required offset alignment for the manifest, binding table, and payloads.
pub const GAUSSIAN_STREAM_PACKED_ALIGNMENT: u64 = 64;

/// Stable category for packed binding failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianStreamPackedErrorCode {
    InvalidHeader,
    UnsupportedVersion,
    LimitExceeded,
    InvalidBinding,
    Bounds,
    Overlap,
    ManifestMismatch,
}

impl GaussianStreamPackedErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidHeader => "invalid-header",
            Self::UnsupportedVersion => "unsupported-version",
            Self::LimitExceeded => "limit-exceeded",
            Self::InvalidBinding => "invalid-binding",
            Self::Bounds => "bounds",
            Self::Overlap => "overlap",
            Self::ManifestMismatch => "manifest-mismatch",
        }
    }
}

/// One structured packed-layout diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamPackedError {
    code: GaussianStreamPackedErrorCode,
    field: String,
    message: String,
}

impl GaussianStreamPackedError {
    fn new(
        code: GaussianStreamPackedErrorCode,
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
    pub const fn code(&self) -> GaussianStreamPackedErrorCode {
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

impl fmt::Display for GaussianStreamPackedError {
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

impl Error for GaussianStreamPackedError {}

/// Parsed fixed packed-container header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianStreamPackedHeader {
    binding_count: u32,
    manifest_offset: u64,
    manifest_length: u64,
    bindings_offset: u64,
    file_length: u64,
}

impl GaussianStreamPackedHeader {
    #[must_use]
    pub const fn binding_count(self) -> u32 {
        self.binding_count
    }

    #[must_use]
    pub const fn manifest_offset(self) -> u64 {
        self.manifest_offset
    }

    #[must_use]
    pub const fn manifest_length(self) -> u64 {
        self.manifest_length
    }

    #[must_use]
    pub const fn bindings_offset(self) -> u64 {
        self.bindings_offset
    }

    #[must_use]
    pub const fn file_length(self) -> u64 {
        self.file_length
    }

    /// Byte range containing the canonical MGS JSON.
    #[must_use]
    pub fn manifest_range(self) -> Range<u64> {
        self.manifest_offset..self.manifest_offset + self.manifest_length
    }

    /// Byte range containing the fixed-size binding records.
    #[must_use]
    pub fn binding_table_range(self) -> Range<u64> {
        let length = u64::from(self.binding_count) * GAUSSIAN_STREAM_PACKED_BINDING_BYTES as u64;
        self.bindings_offset..self.bindings_offset + length
    }

    /// Serializes the canonical 64-byte little-endian header.
    #[must_use]
    pub fn to_bytes(self) -> [u8; GAUSSIAN_STREAM_PACKED_HEADER_BYTES] {
        let mut bytes = [0_u8; GAUSSIAN_STREAM_PACKED_HEADER_BYTES];
        bytes[0..8].copy_from_slice(&GAUSSIAN_STREAM_PACKED_MAGIC);
        put_u16(&mut bytes, 8, GAUSSIAN_STREAM_PACKED_VERSION);
        put_u16(&mut bytes, 10, GAUSSIAN_STREAM_PACKED_HEADER_BYTES as u16);
        put_u16(&mut bytes, 12, GAUSSIAN_STREAM_PACKED_BINDING_BYTES as u16);
        put_u16(&mut bytes, 14, GAUSSIAN_STREAM_PACKED_ALIGNMENT as u16);
        put_u32(&mut bytes, 16, 0);
        put_u32(&mut bytes, 20, self.binding_count);
        put_u64(&mut bytes, 24, self.manifest_offset);
        put_u64(&mut bytes, 32, self.manifest_length);
        put_u64(&mut bytes, 40, self.bindings_offset);
        put_u64(&mut bytes, 48, self.file_length);
        put_u64(&mut bytes, 56, 0);
        bytes
    }
}

/// One dense resource-to-range binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianStreamPackedBinding {
    resource: GaussianStreamResourceId,
    offset: u64,
    length: u64,
}

impl GaussianStreamPackedBinding {
    #[must_use]
    pub const fn resource(self) -> GaussianStreamResourceId {
        self.resource
    }

    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(self) -> u64 {
        self.length
    }

    #[must_use]
    pub fn range(self) -> Range<u64> {
        self.offset..self.offset + self.length
    }

    fn to_bytes(self) -> [u8; GAUSSIAN_STREAM_PACKED_BINDING_BYTES] {
        let mut bytes = [0_u8; GAUSSIAN_STREAM_PACKED_BINDING_BYTES];
        put_u32(&mut bytes, 0, self.resource.index());
        put_u32(&mut bytes, 4, 0);
        put_u64(&mut bytes, 8, self.offset);
        put_u64(&mut bytes, 16, self.length);
        put_u64(&mut bytes, 24, 0);
        bytes
    }
}

/// Validated packed transport layout for one MGS manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamPackedLayout {
    header: GaussianStreamPackedHeader,
    bindings: Vec<GaussianStreamPackedBinding>,
}

impl GaussianStreamPackedLayout {
    /// Plans the canonical manifest-first layout without reading or writing payload bytes.
    pub fn plan(stream: &GaussianStream) -> Result<Self, GaussianStreamPackedError> {
        stream.validate().map_err(|error| {
            GaussianStreamPackedError::new(
                GaussianStreamPackedErrorCode::ManifestMismatch,
                "manifest",
                error.to_string(),
            )
        })?;
        let manifest_length = u64::try_from(
            stream
                .to_json_canonical()
                .map_err(|error| {
                    GaussianStreamPackedError::new(
                        GaussianStreamPackedErrorCode::ManifestMismatch,
                        "manifest",
                        error.to_string(),
                    )
                })?
                .len(),
        )
        .map_err(|_| packed_limit("manifestLength", "manifest length does not fit u64"))?;
        let binding_count = u32::try_from(stream.resources().len()).map_err(|_| {
            packed_limit("bindingCount", "resource count does not fit packed u32 IDs")
        })?;
        let manifest_offset = GAUSSIAN_STREAM_PACKED_HEADER_BYTES as u64;
        let manifest_end = manifest_offset
            .checked_add(manifest_length)
            .ok_or_else(|| packed_limit("manifestLength", "manifest range overflows u64"))?;
        let bindings_offset = align_up(manifest_end)?;
        let binding_bytes = u64::from(binding_count)
            .checked_mul(GAUSSIAN_STREAM_PACKED_BINDING_BYTES as u64)
            .ok_or_else(|| packed_limit("bindingCount", "binding table length overflows u64"))?;
        let mut cursor =
            align_up(bindings_offset.checked_add(binding_bytes).ok_or_else(|| {
                packed_limit("bindingCount", "binding table range overflows u64")
            })?)?;
        let mut bindings = Vec::with_capacity(stream.resources().len());
        for (index, resource) in stream.resources().iter().enumerate() {
            let resource_id = GaussianStreamResourceId::new(index as u32);
            bindings.push(GaussianStreamPackedBinding {
                resource: resource_id,
                offset: cursor,
                length: resource.byte_length(),
            });
            cursor = cursor
                .checked_add(resource.byte_length())
                .ok_or_else(|| packed_limit("fileLength", "payload range overflows u64"))?;
            if index + 1 != stream.resources().len() {
                cursor = align_up(cursor)?;
            }
        }
        let layout = Self {
            header: GaussianStreamPackedHeader {
                binding_count,
                manifest_offset,
                manifest_length,
                bindings_offset,
                file_length: cursor,
            },
            bindings,
        };
        layout.validate(stream, cursor)?;
        Ok(layout)
    }

    #[must_use]
    pub const fn header(&self) -> GaussianStreamPackedHeader {
        self.header
    }

    #[must_use]
    pub fn bindings(&self) -> &[GaussianStreamPackedBinding] {
        &self.bindings
    }

    #[must_use]
    pub fn binding(
        &self,
        resource: GaussianStreamResourceId,
    ) -> Option<GaussianStreamPackedBinding> {
        self.bindings.get(resource.index() as usize).copied()
    }

    /// Serializes only the binding table. A cooker can stream payloads directly
    /// to the ranges returned by this layout.
    #[must_use]
    pub fn binding_table_bytes(&self) -> Vec<u8> {
        let mut bytes =
            Vec::with_capacity(self.bindings.len() * GAUSSIAN_STREAM_PACKED_BINDING_BYTES);
        for binding in &self.bindings {
            bytes.extend_from_slice(&binding.to_bytes());
        }
        bytes
    }

    /// Revalidates the layout against its logical stream and actual container length.
    pub fn validate(
        &self,
        stream: &GaussianStream,
        actual_file_length: u64,
    ) -> Result<(), GaussianStreamPackedError> {
        validate_layout(self.header, &self.bindings, stream, actual_file_length)
    }
}

/// Parses the fixed header needed for the first two HTTP Range requests.
pub fn parse_gaussian_stream_packed_header(
    bytes: &[u8],
) -> Result<GaussianStreamPackedHeader, GaussianStreamPackedError> {
    if bytes.len() != GAUSSIAN_STREAM_PACKED_HEADER_BYTES {
        return packed_header(
            "headerLength",
            format!("header must contain exactly {GAUSSIAN_STREAM_PACKED_HEADER_BYTES} bytes"),
        );
    }
    if bytes[0..8] != GAUSSIAN_STREAM_PACKED_MAGIC {
        return packed_header("magic", "packed Gaussian stream magic does not match");
    }
    let version = get_u16(bytes, 8);
    if version != GAUSSIAN_STREAM_PACKED_VERSION {
        return Err(GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::UnsupportedVersion,
            "version",
            format!(
                "unsupported packed version {version}; expected \
                 {GAUSSIAN_STREAM_PACKED_VERSION}"
            ),
        ));
    }
    if get_u16(bytes, 10) != GAUSSIAN_STREAM_PACKED_HEADER_BYTES as u16 {
        return packed_header("headerLength", "non-canonical packed header length");
    }
    if get_u16(bytes, 12) != GAUSSIAN_STREAM_PACKED_BINDING_BYTES as u16 {
        return packed_header("bindingLength", "non-canonical binding record length");
    }
    if u64::from(get_u16(bytes, 14)) != GAUSSIAN_STREAM_PACKED_ALIGNMENT {
        return packed_header("alignment", "non-canonical packed alignment");
    }
    if get_u32(bytes, 16) != 0 || get_u64(bytes, 56) != 0 {
        return packed_header("reserved", "reserved header bits must be zero");
    }
    let header = GaussianStreamPackedHeader {
        binding_count: get_u32(bytes, 20),
        manifest_offset: get_u64(bytes, 24),
        manifest_length: get_u64(bytes, 32),
        bindings_offset: get_u64(bytes, 40),
        file_length: get_u64(bytes, 48),
    };
    validate_header(header)?;
    Ok(header)
}

/// Parses and validates a binding table against the already parsed MGS manifest.
///
/// `binding_bytes` must be the exact range returned by
/// [`GaussianStreamPackedHeader::binding_table_range`].
pub fn parse_gaussian_stream_packed_layout(
    header: GaussianStreamPackedHeader,
    binding_bytes: &[u8],
    stream: &GaussianStream,
    actual_file_length: u64,
) -> Result<GaussianStreamPackedLayout, GaussianStreamPackedError> {
    validate_header(header)?;
    let expected_length = usize::try_from(header.binding_count)
        .ok()
        .and_then(|count| count.checked_mul(GAUSSIAN_STREAM_PACKED_BINDING_BYTES))
        .ok_or_else(|| packed_limit("bindingCount", "binding table length overflows usize"))?;
    if binding_bytes.len() != expected_length {
        return Err(GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::InvalidBinding,
            "bindingTable",
            format!(
                "binding table has {} bytes; expected {expected_length}",
                binding_bytes.len()
            ),
        ));
    }
    let mut bindings = Vec::with_capacity(header.binding_count as usize);
    for (index, bytes) in binding_bytes
        .as_chunks::<GAUSSIAN_STREAM_PACKED_BINDING_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        if get_u32(bytes, 4) != 0 || get_u64(bytes, 24) != 0 {
            return packed_binding(index, "reserved binding bits must be zero");
        }
        let resource_id = get_u32(bytes, 0);
        if resource_id != index as u32 {
            return packed_binding(
                index,
                format!(
                    "bindings must form the dense sequence 0..N; expected {index}, found \
                     {resource_id}"
                ),
            );
        }
        bindings.push(GaussianStreamPackedBinding {
            resource: GaussianStreamResourceId::new(resource_id),
            offset: get_u64(bytes, 8),
            length: get_u64(bytes, 16),
        });
    }
    let layout = GaussianStreamPackedLayout { header, bindings };
    layout.validate(stream, actual_file_length)?;
    Ok(layout)
}

/// Strictly parses the complete metadata index of one packed stream.
///
/// This convenience function still performs no payload I/O: callers range-read
/// the fixed header first, then its manifest and binding-table ranges, and pass
/// those three byte slices here. The embedded manifest must already be in the
/// deterministic byte form emitted by [`GaussianStream::to_json_canonical`].
pub fn parse_gaussian_stream_packed_index(
    header_bytes: &[u8],
    manifest_bytes: &[u8],
    binding_bytes: &[u8],
    actual_file_length: u64,
) -> Result<(GaussianStream, GaussianStreamPackedLayout), GaussianStreamPackedError> {
    let header = parse_gaussian_stream_packed_header(header_bytes)?;
    let manifest_byte_count = u64::try_from(manifest_bytes.len())
        .map_err(|_| packed_limit("manifestLength", "manifest length does not fit u64"))?;
    if manifest_byte_count != header.manifest_length {
        return Err(GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::ManifestMismatch,
            "manifestLength",
            format!(
                "range contains {} manifest bytes; header declares {}",
                manifest_bytes.len(),
                header.manifest_length
            ),
        ));
    }
    let stream = parse_gaussian_stream_canonical(manifest_bytes).map_err(|error| {
        GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::ManifestMismatch,
            "manifest",
            error.to_string(),
        )
    })?;
    let layout =
        parse_gaussian_stream_packed_layout(header, binding_bytes, &stream, actual_file_length)?;
    Ok((stream, layout))
}

fn validate_header(header: GaussianStreamPackedHeader) -> Result<(), GaussianStreamPackedError> {
    if header.binding_count == 0 || header.binding_count as usize > GAUSSIAN_STREAM_MAX_RESOURCES {
        return Err(packed_limit(
            "bindingCount",
            format!("binding count must be in 1..={GAUSSIAN_STREAM_MAX_RESOURCES}"),
        ));
    }
    if header.manifest_offset != GAUSSIAN_STREAM_PACKED_HEADER_BYTES as u64 {
        return packed_header(
            "manifestOffset",
            "canonical manifest must immediately follow the fixed header",
        );
    }
    if header.manifest_length == 0
        || header.manifest_length > GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES as u64
    {
        return Err(packed_limit(
            "manifestLength",
            format!("manifest length must be in 1..={GAUSSIAN_STREAM_MAX_DOCUMENT_BYTES}"),
        ));
    }
    let manifest_end = header
        .manifest_offset
        .checked_add(header.manifest_length)
        .ok_or_else(|| packed_bounds("manifestLength", "manifest range overflows u64"))?;
    let canonical_bindings_offset = align_up(manifest_end)?;
    if header.bindings_offset != canonical_bindings_offset {
        return packed_header(
            "bindingsOffset",
            format!(
                "binding table must begin at canonical aligned offset \
                 {canonical_bindings_offset}"
            ),
        );
    }
    let binding_bytes = u64::from(header.binding_count)
        .checked_mul(GAUSSIAN_STREAM_PACKED_BINDING_BYTES as u64)
        .ok_or_else(|| packed_bounds("bindingCount", "binding table length overflows u64"))?;
    let bindings_end = header
        .bindings_offset
        .checked_add(binding_bytes)
        .ok_or_else(|| packed_bounds("bindingsOffset", "binding table range overflows u64"))?;
    if bindings_end > header.file_length {
        return Err(packed_bounds(
            "fileLength",
            "binding table lies outside the declared file length",
        ));
    }
    Ok(())
}

fn validate_layout(
    header: GaussianStreamPackedHeader,
    bindings: &[GaussianStreamPackedBinding],
    stream: &GaussianStream,
    actual_file_length: u64,
) -> Result<(), GaussianStreamPackedError> {
    validate_header(header)?;
    stream.validate().map_err(|error| {
        GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::ManifestMismatch,
            "manifest",
            error.to_string(),
        )
    })?;
    if header.file_length != actual_file_length {
        return Err(packed_bounds(
            "fileLength",
            format!(
                "header declares {} bytes, but container has {actual_file_length}",
                header.file_length
            ),
        ));
    }
    let canonical_manifest_length = stream
        .to_json_canonical()
        .map_err(|error| {
            GaussianStreamPackedError::new(
                GaussianStreamPackedErrorCode::ManifestMismatch,
                "manifest",
                error.to_string(),
            )
        })?
        .len() as u64;
    if header.manifest_length != canonical_manifest_length {
        return Err(GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::ManifestMismatch,
            "manifestLength",
            format!(
                "header declares {} bytes, but canonical manifest has \
                 {canonical_manifest_length}",
                header.manifest_length
            ),
        ));
    }
    if bindings.len() != stream.resources().len() || bindings.len() != header.binding_count as usize
    {
        return Err(GaussianStreamPackedError::new(
            GaussianStreamPackedErrorCode::ManifestMismatch,
            "bindingCount",
            "binding table and manifest resource catalog must be one-to-one",
        ));
    }
    let payload_floor = align_up(header.binding_table_range().end)?;
    let mut occupied = Vec::with_capacity(bindings.len());
    for (index, (binding, resource)) in bindings.iter().zip(stream.resources()).enumerate() {
        if binding.resource.index() as usize != index {
            return packed_binding(
                index,
                "binding IDs must be dense and match manifest resource order",
            );
        }
        if binding.length != resource.byte_length() {
            return Err(GaussianStreamPackedError::new(
                GaussianStreamPackedErrorCode::ManifestMismatch,
                format!("bindings/{index}/length"),
                format!(
                    "binding declares {} bytes, but resource declares {}",
                    binding.length,
                    resource.byte_length()
                ),
            ));
        }
        if binding.offset % GAUSSIAN_STREAM_PACKED_ALIGNMENT != 0 {
            return packed_binding(
                index,
                format!(
                    "payload offset must be aligned to {GAUSSIAN_STREAM_PACKED_ALIGNMENT} bytes"
                ),
            );
        }
        if binding.offset < payload_floor {
            return Err(packed_bounds(
                format!("bindings/{index}/offset"),
                "payload overlaps the header, manifest, or binding table",
            ));
        }
        let end = binding.offset.checked_add(binding.length).ok_or_else(|| {
            packed_bounds(
                format!("bindings/{index}/length"),
                "payload range overflows u64",
            )
        })?;
        if end > header.file_length {
            return Err(packed_bounds(
                format!("bindings/{index}"),
                "payload range lies outside the declared file length",
            ));
        }
        occupied.push((binding.offset, end, index));
    }
    occupied.sort_unstable();
    for pair in occupied.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(GaussianStreamPackedError::new(
                GaussianStreamPackedErrorCode::Overlap,
                format!("bindings/{}", pair[1].2),
                format!("payload overlaps resource binding {}", pair[0].2),
            ));
        }
    }
    let mut canonical_offset = payload_floor;
    for (index, binding) in bindings.iter().enumerate() {
        if binding.offset != canonical_offset {
            return packed_binding(
                index,
                format!(
                    "payload must begin at canonical offset {canonical_offset}, found {}",
                    binding.offset
                ),
            );
        }
        let end = binding.offset.checked_add(binding.length).ok_or_else(|| {
            packed_bounds(
                format!("bindings/{index}/length"),
                "payload range overflows u64",
            )
        })?;
        canonical_offset = if index + 1 == bindings.len() {
            end
        } else {
            align_up(end)?
        };
    }
    let occupied_end = occupied.last().map_or(payload_floor, |(_, end, _)| *end);
    if occupied_end != header.file_length || canonical_offset != header.file_length {
        return Err(packed_bounds(
            "fileLength",
            "packed container contains a non-canonical gap or trailing bytes",
        ));
    }
    Ok(())
}

fn align_up(value: u64) -> Result<u64, GaussianStreamPackedError> {
    value
        .checked_add(GAUSSIAN_STREAM_PACKED_ALIGNMENT - 1)
        .map(|value| value & !(GAUSSIAN_STREAM_PACKED_ALIGNMENT - 1))
        .ok_or_else(|| packed_limit("alignment", "aligned offset overflows u64"))
}

fn packed_header<T>(
    field: impl Into<String>,
    message: impl Into<String>,
) -> Result<T, GaussianStreamPackedError> {
    Err(GaussianStreamPackedError::new(
        GaussianStreamPackedErrorCode::InvalidHeader,
        field,
        message,
    ))
}

fn packed_binding<T>(
    index: usize,
    message: impl Into<String>,
) -> Result<T, GaussianStreamPackedError> {
    Err(GaussianStreamPackedError::new(
        GaussianStreamPackedErrorCode::InvalidBinding,
        format!("bindings/{index}"),
        message,
    ))
}

fn packed_limit(field: impl Into<String>, message: impl Into<String>) -> GaussianStreamPackedError {
    GaussianStreamPackedError::new(GaussianStreamPackedErrorCode::LimitExceeded, field, message)
}

fn packed_bounds(
    field: impl Into<String>,
    message: impl Into<String>,
) -> GaussianStreamPackedError {
    GaussianStreamPackedError::new(GaussianStreamPackedErrorCode::Bounds, field, message)
}

fn get_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("fixed field"))
}

fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed field"))
}

fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("fixed field"))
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
