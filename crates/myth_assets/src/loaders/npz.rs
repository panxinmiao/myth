//! NPZ loader for 3D Gaussian Splatting point clouds.
//!
//! Parses the compressed NPZ format produced by 3DGS training pipelines
//! (e.g. compact-3dgs, LightGaussian) and produces a paged [`GaussianAsset`]
//! with a shared spherical-harmonic table.
//!
//! The NPZ file is a ZIP archive of NumPy `.npy` arrays containing
//! quantized Gaussian attributes. Key arrays:
//!
//! | Array               | Dtype  | Shape           | Description |
//! |---------------------|--------|-----------------|-------------|
//! | `xyz`               | f16    | `(N, 3)`        | Position    |
//! | `opacity`           | i8     | `(N, 1)`        | Quantized linear opacity |
//! | `scaling`           | i8     | `(N, 3)` or `(M, 3)` | Quantized log-scale |
//! | `rotation`          | i8     | `(N, 4)` or `(M, 4)` | Quantized quaternion |
//! | `features_dc`       | i8     | `(K, 1, 3)`     | Quantized SH DC |
//! | `features_rest`     | i8     | `(K, L, 3)`     | Quantized SH rest |
//! | `*_scale` / `*_zero_point` | scalar | `(1,)` | Dequantization parameters |
//!
//! Dequantization: `value = (raw - zero_point) * scale`

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use glam::Vec3;
use half::f16;
use myth_core::{AssetError, Error, Result};
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis, MAX_SH_DEGREE, sh_words_per_record,
};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_NPZ_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_NPZ_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_NPZ_ENTRY_COMPRESSED_BYTES: u64 = 768 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_NPZ_ENTRY_COMPRESSED_BYTES: u64 = 192 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_NPZ_ENTRY_DECODED_BYTES: u64 = 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_NPZ_ENTRY_DECODED_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_NPZ_TOTAL_DECODED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_NPZ_TOTAL_DECODED_BYTES: u64 = 512 * 1024 * 1024;

const MAX_NPZ_ARCHIVE_ENTRIES: usize = 64;

/// Byte-oriented safety limits for a static NPZ asset.
///
/// There is deliberately no splat-count limit: compact assets are bounded by
/// their source and decoded byte footprint instead.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_field_names)]
struct NpzDecodeLimits {
    max_archive_bytes: u64,
    max_archive_entries: usize,
    max_entry_compressed_bytes: u64,
    max_entry_decoded_bytes: u64,
    max_total_decoded_bytes: u64,
}

impl Default for NpzDecodeLimits {
    fn default() -> Self {
        Self {
            max_archive_bytes: MAX_NPZ_ARCHIVE_BYTES,
            max_archive_entries: MAX_NPZ_ARCHIVE_ENTRIES,
            max_entry_compressed_bytes: MAX_NPZ_ENTRY_COMPRESSED_BYTES,
            max_entry_decoded_bytes: MAX_NPZ_ENTRY_DECODED_BYTES,
            max_total_decoded_bytes: MAX_NPZ_TOTAL_DECODED_BYTES,
        }
    }
}

// ─── Minimal NumPy Array Parser ────────────────────────────────────────────

/// Parsed header of a `.npy` array inside the NPZ archive.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct NpyHeader {
    /// Element data type.
    dtype: NpyDtype,
    /// Shape of the array (row-major / C-order).
    shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpyDtype {
    F16,
    F32,
    F64,
    I8,
    I32,
    U32,
    Bool,
}

#[allow(dead_code)]
impl NpyDtype {
    fn byte_size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 => 8,
            Self::I8 | Self::Bool => 1,
        }
    }
}

/// Parses the `.npy` binary header from a byte slice.
fn parse_npy_header(data: &[u8]) -> Result<(NpyHeader, usize)> {
    // Magic: \x93NUMPY
    if data.len() < 8 || &data[..6] != b"\x93NUMPY" {
        return Err(Error::Asset(AssetError::Format(
            "invalid .npy magic bytes".into(),
        )));
    }
    let major = data[6];
    let (header_offset, header_len) = match major {
        1 => {
            if data.len() < 10 {
                return Err(Error::Asset(AssetError::Format(
                    "truncated NumPy v1 header length".into(),
                )));
            }
            (
                10usize,
                usize::from(u16::from_le_bytes(data[8..10].try_into().unwrap())),
            )
        }
        2 | 3 => {
            if data.len() < 12 {
                return Err(Error::Asset(AssetError::Format(format!(
                    "truncated NumPy v{major} header length"
                ))));
            }
            (
                12usize,
                u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize,
            )
        }
        _ => {
            return Err(Error::Asset(AssetError::Format(format!(
                "unsupported NumPy format version {major}"
            ))));
        }
    };
    let data_offset = header_offset.checked_add(header_len).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "NumPy header length overflow".into(),
        ))
    })?;
    let header_bytes = data.get(header_offset..data_offset).ok_or_else(|| {
        Error::Asset(AssetError::Format(
            "NumPy header extends past the end of the array".into(),
        ))
    })?;
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|_| Error::Asset(AssetError::Format("invalid npy header encoding".into())))?;

    let dtype = parse_dtype_from_header(header_str)?;
    let shape = parse_shape_from_header(header_str)?;
    let fortran_order = extract_field(header_str, "fortran_order").ok_or_else(|| {
        Error::Asset(AssetError::Format(
            "missing fortran_order in npy header".into(),
        ))
    })?;
    if fortran_order != "False" {
        return Err(Error::Asset(AssetError::Format(
            "Fortran-order NumPy arrays are not supported".into(),
        )));
    }

    Ok((NpyHeader { dtype, shape }, data_offset))
}

fn parse_dtype_from_header(header: &str) -> Result<NpyDtype> {
    // Look for 'descr': '<f2', '<f4', '|i1', '<i4', '<u4', '|b1', etc.
    let descr = extract_field(header, "descr")
        .ok_or_else(|| Error::Asset(AssetError::Format("missing descr in npy header".into())))?;
    let descr = descr.trim_matches('\'');
    let code = descr.trim_start_matches(['<', '>', '|', '=']);
    let dtype = match code {
        "f2" | "e" => Ok(NpyDtype::F16),
        "f4" | "f" => Ok(NpyDtype::F32),
        "f8" | "d" => Ok(NpyDtype::F64),
        "i1" | "b" => Ok(NpyDtype::I8),
        "i4" | "i" => Ok(NpyDtype::I32),
        "u4" => Ok(NpyDtype::U32),
        "b1" => Ok(NpyDtype::Bool),
        other => Err(Error::Asset(AssetError::Format(format!(
            "unsupported npy dtype: {other}"
        )))),
    }?;
    if descr.starts_with('>') && dtype.byte_size() > 1 {
        return Err(Error::Asset(AssetError::Format(format!(
            "big-endian NumPy dtype '{descr}' is not supported"
        ))));
    }
    Ok(dtype)
}

fn parse_shape_from_header(header: &str) -> Result<Vec<usize>> {
    let shape_str = extract_field(header, "shape")
        .ok_or_else(|| Error::Asset(AssetError::Format("missing shape in npy header".into())))?;
    // shape_str looks like "(1234,)" or "(1234, 3)" or "()"
    let inner = shape_str.trim_matches(|c: char| c == '(' || c == ')' || c.is_whitespace());
    if inner.is_empty() {
        return Ok(vec![]);
    }
    inner
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| Error::Asset(AssetError::Format(format!("bad shape element: {s}"))))
        })
        .collect()
}

/// Extracts a Python dict field value from the numpy header string.
fn extract_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let pattern = format!("'{key}':");
    let start = header.find(&pattern)?;
    let after = &header[start + pattern.len()..];
    let after = after.trim_start();

    // Handle tuple/parenthesized values
    if after.starts_with('(') {
        let end = after.find(')')?;
        Some(&after[..=end])
    } else if let Some(rest) = after.strip_prefix('\'') {
        // String value
        let end = rest.find('\'')?;
        Some(&after[..end + 2])
    } else {
        // Plain value (bool, number)
        let end = after.find(',')?;
        Some(after[..end].trim())
    }
}

// ─── NPZ Archive Reader ───────────────────────────────────────────────────

struct NpzArchiveReader<R: Read + Seek> {
    archive: zip::ZipArchive<R>,
    limits: NpzDecodeLimits,
    decoded_bytes: u64,
}

impl<R: Read + Seek> NpzArchiveReader<R> {
    fn new(mut reader: R, limits: NpzDecodeLimits) -> Result<Self> {
        let archive_start = reader
            .stream_position()
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let archive_end = reader
            .seek(SeekFrom::End(0))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let archive_bytes = archive_end.checked_sub(archive_start).ok_or_else(|| {
            invalid_data(format!(
                "NPZ archive end {archive_end} precedes its starting offset {archive_start}"
            ))
        })?;
        if archive_bytes > limits.max_archive_bytes {
            return Err(invalid_data(format!(
                "NPZ archive has {archive_bytes} bytes, exceeding the {} byte limit",
                limits.max_archive_bytes
            )));
        }
        reader
            .seek(SeekFrom::Start(archive_start))
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;

        let mut archive = zip::ZipArchive::new(reader).map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to open NPZ archive: {error}"
            )))
        })?;
        if archive.len() > limits.max_archive_entries {
            return Err(invalid_data(format!(
                "NPZ archive has {} entries, exceeding the {} entry limit",
                archive.len(),
                limits.max_archive_entries
            )));
        }

        // Validate the complete declared decoded footprint before opening and
        // allocating any individual array. Central-directory metadata remains
        // untrusted, so every later read is capped independently as well.
        let mut names = HashSet::with_capacity(archive.len());
        let mut declared_decoded_bytes = 0u64;
        for index in 0..archive.len() {
            let entry = archive.by_index(index).map_err(|error| {
                Error::Asset(AssetError::Format(format!(
                    "failed to inspect NPZ entry {index}: {error}"
                )))
            })?;
            let name = entry.name().to_owned();
            if !names.insert(name.clone()) {
                return Err(invalid_data(format!(
                    "NPZ archive contains duplicate entry '{name}'"
                )));
            }
            if entry.is_dir() {
                continue;
            }
            validate_entry_sizes(&name, entry.compressed_size(), entry.size(), limits)?;
            declared_decoded_bytes = declared_decoded_bytes
                .checked_add(entry.size())
                .ok_or_else(|| invalid_data("NPZ declared decoded byte total overflow"))?;
            if declared_decoded_bytes > limits.max_total_decoded_bytes {
                return Err(invalid_data(format!(
                    "NPZ entries declare {declared_decoded_bytes} decoded bytes, exceeding the {} byte limit",
                    limits.max_total_decoded_bytes
                )));
            }
        }

        Ok(Self {
            archive,
            limits,
            decoded_bytes: 0,
        })
    }

    fn read_entry(&mut self, file_name: &str) -> Result<Option<Vec<u8>>> {
        let mut entry = match self.archive.by_name(file_name) {
            Ok(entry) => entry,
            Err(zip::result::ZipError::FileNotFound) => return Ok(None),
            Err(error) => {
                return Err(Error::Asset(AssetError::Format(format!(
                    "zip error reading '{file_name}': {error}"
                ))));
            }
        };
        if entry.is_dir() {
            return Err(Error::Asset(AssetError::Format(format!(
                "NPZ array '{file_name}' is a directory"
            ))));
        }

        let declared_size = entry.size();
        validate_entry_sizes(
            file_name,
            entry.compressed_size(),
            declared_size,
            self.limits,
        )?;
        let remaining_decoded_bytes = self
            .limits
            .max_total_decoded_bytes
            .checked_sub(self.decoded_bytes)
            .ok_or_else(|| invalid_data("NPZ decoded byte budget underflow"))?;
        if declared_size > remaining_decoded_bytes {
            return Err(invalid_data(format!(
                "NPZ array '{file_name}' declares {declared_size} decoded bytes, but only {remaining_decoded_bytes} bytes remain in the aggregate budget"
            )));
        }
        let read_limit = self
            .limits
            .max_entry_decoded_bytes
            .min(remaining_decoded_bytes);
        let bytes = read_capped_entry(&mut entry, file_name, declared_size, read_limit)?;
        drop(entry);

        let actual_size = u64::try_from(bytes.len()).map_err(|_| {
            invalid_data(format!(
                "NPZ array '{file_name}' decoded size does not fit u64"
            ))
        })?;
        self.decoded_bytes = self
            .decoded_bytes
            .checked_add(actual_size)
            .ok_or_else(|| invalid_data("NPZ decoded byte total overflow"))?;
        if self.decoded_bytes > self.limits.max_total_decoded_bytes {
            return Err(invalid_data(format!(
                "NPZ arrays decoded to {} bytes, exceeding the {} byte limit",
                self.decoded_bytes, self.limits.max_total_decoded_bytes
            )));
        }
        Ok(Some(bytes))
    }
}

fn validate_entry_sizes(
    file_name: &str,
    compressed_size: u64,
    decoded_size: u64,
    limits: NpzDecodeLimits,
) -> Result<()> {
    if compressed_size > limits.max_entry_compressed_bytes {
        return Err(invalid_data(format!(
            "NPZ entry '{file_name}' has {compressed_size} compressed bytes, exceeding the {} byte limit",
            limits.max_entry_compressed_bytes
        )));
    }
    if decoded_size > limits.max_entry_decoded_bytes {
        return Err(invalid_data(format!(
            "NPZ entry '{file_name}' declares {decoded_size} decoded bytes, exceeding the {} byte limit",
            limits.max_entry_decoded_bytes
        )));
    }
    Ok(())
}

fn read_capped_entry(
    reader: &mut impl Read,
    file_name: &str,
    declared_size: u64,
    read_limit: u64,
) -> Result<Vec<u8>> {
    let reserve_size =
        usize::try_from(declared_size.min(read_limit).min(1024 * 1024)).map_err(|_| {
            invalid_data(format!(
                "NPZ array '{file_name}' reserve size does not fit usize"
            ))
        })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(reserve_size).map_err(|error| {
        invalid_data(format!(
            "unable to allocate NPZ array '{file_name}': {error}"
        ))
    })?;
    let capped_length = read_limit
        .checked_add(1)
        .ok_or_else(|| invalid_data("NPZ entry read limit overflow"))?;
    reader
        .take(capped_length)
        .read_to_end(&mut bytes)
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    let actual_size = u64::try_from(bytes.len()).map_err(|_| {
        invalid_data(format!(
            "NPZ array '{file_name}' decoded size does not fit u64"
        ))
    })?;
    if actual_size > read_limit {
        return Err(invalid_data(format!(
            "NPZ array '{file_name}' expanded beyond the {read_limit} byte read limit"
        )));
    }
    if actual_size != declared_size {
        return Err(Error::Asset(AssetError::Format(format!(
            "NPZ array '{file_name}' decoded to {actual_size} bytes, but ZIP metadata declares {declared_size}"
        ))));
    }
    Ok(bytes)
}

/// Reads a single named array from the NPZ zip archive.
fn read_npy_array<R: Read + Seek>(
    archive: &mut NpzArchiveReader<R>,
    name: &str,
) -> Result<Option<(NpyHeader, Vec<u8>)>> {
    let file_name = if std::path::Path::new(name)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("npy"))
    {
        name.to_string()
    } else {
        format!("{name}.npy")
    };
    let Some(mut buf) = archive.read_entry(&file_name)? else {
        return Ok(None);
    };

    let (header, data_offset) = parse_npy_header(&buf)?;
    let element_count = header.shape.iter().try_fold(1usize, |count, dimension| {
        count.checked_mul(*dimension).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(format!(
                "NumPy array '{file_name}' shape overflows usize"
            )))
        })
    })?;
    let expected_bytes = element_count
        .checked_mul(header.dtype.byte_size())
        .ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(format!(
                "NumPy array '{file_name}' byte size overflows usize"
            )))
        })?;
    let data_len = buf.len().checked_sub(data_offset).ok_or_else(|| {
        Error::Asset(AssetError::Format(format!(
            "NumPy array '{file_name}' data offset exceeds its decoded size"
        )))
    })?;
    if data_len != expected_bytes {
        return Err(Error::Asset(AssetError::Format(format!(
            "NumPy array '{file_name}' contains {} data bytes, expected {expected_bytes} from shape {:?}",
            data_len, header.shape
        ))));
    }
    // Reuse the bounded ZIP buffer for the array payload instead of briefly
    // retaining a second complete copy of the uncompressed entry.
    drop(buf.drain(..data_offset));
    Ok(Some((header, buf)))
}

/// Reads a scalar value from a named NPZ array (e.g. `opacity_scale`).
fn read_scalar<R: Read + Seek, T: NpyScalar>(
    archive: &mut NpzArchiveReader<R>,
    name: &str,
) -> Result<Option<T>> {
    let Some((header, data)) = read_npy_array(archive, name)? else {
        return Ok(None);
    };
    if !header.shape.is_empty() && header.shape != [1] {
        return Err(Error::Asset(AssetError::Format(format!(
            "NPZ scalar '{name}' has shape {:?}; expected () or (1,)",
            header.shape
        ))));
    }
    T::from_npy(&header, &data).map(Some).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "invalid NPZ scalar '{name}': {error}"
        )))
    })
}

/// Reads an i8 array while preserving its dimensions for schema validation.
fn read_i8_array<R: Read + Seek>(
    archive: &mut NpzArchiveReader<R>,
    name: &str,
) -> Result<Option<(Vec<usize>, Vec<i8>)>> {
    let Some((header, data)) = read_npy_array(archive, name)? else {
        return Ok(None);
    };
    if header.dtype != NpyDtype::I8 {
        return Err(Error::Asset(AssetError::Format(format!(
            "expected i8 for '{name}', got {:?}",
            header.dtype
        ))));
    }
    Ok(Some((
        header.shape,
        data.iter().map(|&byte| byte.cast_signed()).collect(),
    )))
}

/// Reads an f16 array while preserving its dimensions for schema validation.
fn read_f16_array<R: Read + Seek>(
    archive: &mut NpzArchiveReader<R>,
    name: &str,
) -> Result<Option<(Vec<usize>, Vec<f16>)>> {
    let Some((header, data)) = read_npy_array(archive, name)? else {
        return Ok(None);
    };
    if header.dtype != NpyDtype::F16 {
        return Err(Error::Asset(AssetError::Format(format!(
            "expected f16 for '{name}', got {:?}",
            header.dtype
        ))));
    }
    let values: Vec<f16> = data
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect();
    Ok(Some((header.shape, values)))
}

/// Reads a 1D integer index array, rejecting negative signed indices.
fn read_u32_indices<R: Read + Seek>(
    archive: &mut NpzArchiveReader<R>,
    name: &str,
) -> Result<Option<(Vec<usize>, Vec<u32>)>> {
    let Some((header, data)) = read_npy_array(archive, name)? else {
        return Ok(None);
    };
    let indices = match header.dtype {
        NpyDtype::U32 => data
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect(),
        NpyDtype::I32 => data
            .chunks_exact(4)
            .enumerate()
            .map(|(index, bytes)| {
                let value = i32::from_le_bytes(bytes.try_into().unwrap());
                u32::try_from(value).map_err(|_| {
                    Error::Asset(AssetError::InvalidData(format!(
                        "NPZ '{name}' entry {index} is negative ({value})"
                    )))
                })
            })
            .collect::<Result<Vec<_>>>()?,
        dtype => {
            return Err(Error::Asset(AssetError::Format(format!(
                "expected i32 or u32 for '{name}', got {dtype:?}"
            ))));
        }
    };
    Ok(Some((header.shape, indices)))
}

trait NpyScalar: Sized {
    fn from_npy(header: &NpyHeader, data: &[u8]) -> std::result::Result<Self, String>;
}

impl NpyScalar for f32 {
    fn from_npy(header: &NpyHeader, data: &[u8]) -> std::result::Result<Self, String> {
        match header.dtype {
            NpyDtype::F32 => Ok(f32::from_le_bytes(data.try_into().unwrap())),
            NpyDtype::F64 => Ok(f64::from_le_bytes(data.try_into().unwrap()) as f32),
            dtype => Err(format!("expected f32 or f64, got {dtype:?}")),
        }
    }
}

impl NpyScalar for i32 {
    fn from_npy(header: &NpyHeader, data: &[u8]) -> std::result::Result<Self, String> {
        match header.dtype {
            NpyDtype::I32 => Ok(i32::from_le_bytes(data.try_into().unwrap())),
            NpyDtype::I8 => Ok(i32::from(data[0].cast_signed())),
            dtype => Err(format!("expected i8 or i32, got {dtype:?}")),
        }
    }
}

impl NpyScalar for bool {
    fn from_npy(header: &NpyHeader, data: &[u8]) -> std::result::Result<Self, String> {
        match header.dtype {
            NpyDtype::Bool | NpyDtype::I8 => Ok(data[0] != 0),
            dtype => Err(format!("expected bool or i8, got {dtype:?}")),
        }
    }
}

// ─── NPZ Loader ────────────────────────────────────────────────────────────

/// Loads a compressed 3DGS `.npz` file into a paged [`GaussianAsset`].
///
/// Dequantizes integer-quantized attributes using per-attribute scale and
/// zero-point values stored in the archive. Geometry is stored per page while
/// the appearance table remains shared across all pages.
///
/// # Errors
///
/// Returns an error if the archive is malformed, required arrays are
/// missing, or shapes are inconsistent.
pub fn load_gaussian_npz<R: Read + Seek>(reader: R) -> Result<GaussianAsset> {
    load_gaussian_npz_with_limits(reader, NpzDecodeLimits::default())
}

fn load_gaussian_npz_with_limits<R: Read + Seek>(
    reader: R,
    limits: NpzDecodeLimits,
) -> Result<GaussianAsset> {
    let mut archive = NpzArchiveReader::new(reader, limits)?;

    // ─── Read dequantization parameters ────────────────────────────
    let opacity_scale: f32 = read_scalar(&mut archive, "opacity_scale")?.unwrap_or(1.0);
    let opacity_zero_point: i32 = read_scalar(&mut archive, "opacity_zero_point")?.unwrap_or(0);

    let scaling_scale: f32 = read_scalar(&mut archive, "scaling_scale")?.unwrap_or(1.0);
    let scaling_zero_point: i32 = read_scalar(&mut archive, "scaling_zero_point")?.unwrap_or(0);

    let rotation_scale: f32 = read_scalar(&mut archive, "rotation_scale")?.unwrap_or(1.0);
    let rotation_zero_point: i32 = read_scalar(&mut archive, "rotation_zero_point")?.unwrap_or(0);

    let features_dc_scale: f32 = read_scalar(&mut archive, "features_dc_scale")?.unwrap_or(1.0);
    let features_dc_zero_point: i32 =
        read_scalar(&mut archive, "features_dc_zero_point")?.unwrap_or(0);

    let features_rest_scale: f32 = read_scalar(&mut archive, "features_rest_scale")?.unwrap_or(1.0);
    let features_rest_zero_point: i32 =
        read_scalar(&mut archive, "features_rest_zero_point")?.unwrap_or(0);

    let scaling_factor_scale: f32 =
        read_scalar(&mut archive, "scaling_factor_scale")?.unwrap_or(1.0);
    let scaling_factor_zero_point: i32 =
        read_scalar(&mut archive, "scaling_factor_zero_point")?.unwrap_or(0);

    let mip_splatting_flag: bool = read_scalar(&mut archive, "mip_splatting")?.unwrap_or(false);
    let kernel_size_val: f32 = read_scalar(&mut archive, "kernel_size")?.unwrap_or(0.3);

    for (name, value) in [
        ("opacity_scale", opacity_scale),
        ("scaling_scale", scaling_scale),
        ("rotation_scale", rotation_scale),
        ("features_dc_scale", features_dc_scale),
        ("features_rest_scale", features_rest_scale),
        ("scaling_factor_scale", scaling_factor_scale),
        ("kernel_size", kernel_size_val),
    ] {
        if !value.is_finite() {
            return Err(invalid_data(format!(
                "NPZ '{name}' must be finite, got {value}"
            )));
        }
    }

    // ─── Read data arrays ──────────────────────────────────────────
    let (xyz_shape, xyz_f16) = read_f16_array(&mut archive, "xyz")?
        .ok_or_else(|| Error::Asset(AssetError::Format("missing 'xyz' array in NPZ".into())))?;
    let num_points = require_matrix_shape("xyz", &xyz_shape, 3)?;

    let (opacity_shape, opacity_raw) = read_i8_array(&mut archive, "opacity")?
        .ok_or_else(|| Error::Asset(AssetError::Format("missing 'opacity' array".into())))?;
    require_exact_shape("opacity", &opacity_shape, &[num_points, 1])?;

    let (scaling_shape, scaling_raw) = read_i8_array(&mut archive, "scaling")?
        .ok_or_else(|| Error::Asset(AssetError::Format("missing 'scaling' array".into())))?;
    let num_geom = require_matrix_shape("scaling", &scaling_shape, 3)?;

    let (rotation_shape, rotation_raw) = read_i8_array(&mut archive, "rotation")?
        .ok_or_else(|| Error::Asset(AssetError::Format("missing 'rotation' array".into())))?;
    require_exact_shape("rotation", &rotation_shape, &[num_geom, 4])?;

    let (features_dc_shape, features_dc_raw) = read_i8_array(&mut archive, "features_dc")?
        .ok_or_else(|| Error::Asset(AssetError::Format("missing 'features_dc' array".into())))?;
    let num_dc_entries = require_features_dc_shape(&features_dc_shape)?;
    u32::try_from(num_dc_entries)
        .map_err(|_| invalid_data("NPZ SH table has more than u32::MAX records"))?;

    let features_rest_raw = read_i8_array(&mut archive, "features_rest")?;

    let scaling_factor_raw = read_i8_array(&mut archive, "scaling_factor")?;
    if let Some((shape, _)) = &scaling_factor_raw {
        require_exact_shape("scaling_factor", shape, &[num_points, 1])?;
    }

    let feature_indices = read_u32_indices(&mut archive, "feature_indices")?;
    let gaussian_indices = read_u32_indices(&mut archive, "gaussian_indices")?;
    drop(archive);
    if let Some((shape, _)) = &feature_indices {
        require_exact_shape("feature_indices", shape, &[num_points])?;
    }
    if let Some((shape, _)) = &gaussian_indices {
        require_exact_shape("gaussian_indices", shape, &[num_points])?;
    }

    let scaling_factor_raw = scaling_factor_raw.map(|(_, values)| values);
    let feature_indices = feature_indices.map(|(_, values)| values);
    let gaussian_indices = gaussian_indices.map(|(_, values)| values);

    if num_points > 0 && num_geom == 0 {
        return Err(invalid_data(
            "NPZ 'scaling' and 'rotation' contain no geometry records for a non-empty asset",
        ));
    }
    if gaussian_indices.is_none() && num_geom < num_points {
        return Err(invalid_data(format!(
            "NPZ has {num_geom} geometry records for {num_points} points and no 'gaussian_indices'",
        )));
    }
    if let Some(indices) = &gaussian_indices
        && let Some((point_index, geometry_index)) = indices
            .iter()
            .copied()
            .enumerate()
            .find(|(_, index)| *index as usize >= num_geom)
    {
        return Err(invalid_data(format!(
            "NPZ 'gaussian_indices' entry {point_index} references geometry {geometry_index}, but only {num_geom} records exist"
        )));
    }
    if num_points > 0 && num_dc_entries == 0 {
        return Err(invalid_data(
            "NPZ 'features_dc' contains no records for a non-empty asset",
        ));
    }
    if feature_indices.is_none() && num_dc_entries < num_points {
        return Err(invalid_data(format!(
            "NPZ has {num_dc_entries} SH records for {num_points} points and no 'feature_indices'",
        )));
    }
    if let Some(indices) = &feature_indices
        && let Some((point_index, feature_index)) = indices
            .iter()
            .copied()
            .enumerate()
            .find(|(_, index)| *index as usize >= num_dc_entries)
    {
        return Err(invalid_data(format!(
            "NPZ 'feature_indices' entry {point_index} references SH record {feature_index}, but only {num_dc_entries} records exist"
        )));
    }

    // ─── Determine SH degree ───────────────────────────────────────
    let rest_channels = match &features_rest_raw {
        Some((shape, _)) => require_features_rest_shape(shape, num_dc_entries)?,
        None => 0,
    };
    let source_coeff_count = 1usize
        .checked_add(rest_channels / 3)
        .ok_or_else(|| invalid_data("NPZ SH coefficient count overflow"))?;
    let source_sh_degree = sh_degree_from_coeffs(source_coeff_count)?;
    if source_sh_degree > MAX_SH_DEGREE {
        return Err(invalid_data(format!(
            "NPZ SH degree {source_sh_degree} exceeds Myth's supported maximum degree {MAX_SH_DEGREE}"
        )));
    }
    let sh_degree = source_sh_degree;
    let coefficient_count = (sh_degree as usize + 1).pow(2);
    let sh_record_words = sh_words_per_record(sh_degree)
        .map_err(|error| invalid_data(format!("NPZ SH layout is invalid: {error}")))?;

    let sh_word_count = num_dc_entries
        .checked_mul(sh_record_words)
        .ok_or_else(|| invalid_data("NPZ SH table word count overflow"))?;
    let mut sh_words = Vec::with_capacity(sh_word_count);
    for sh_index in 0..num_dc_entries {
        let mut coefficients = [[0.0f32; 3]; 16];
        coefficients[0] = [
            (f32::from(features_dc_raw[sh_index * 3]) - features_dc_zero_point as f32)
                * features_dc_scale,
            (f32::from(features_dc_raw[sh_index * 3 + 1]) - features_dc_zero_point as f32)
                * features_dc_scale,
            (f32::from(features_dc_raw[sh_index * 3 + 2]) - features_dc_zero_point as f32)
                * features_dc_scale,
        ];

        if let Some((_, rest)) = &features_rest_raw {
            let base = sh_index * rest_channels;
            for coefficient_index in 0..coefficient_count.saturating_sub(1) {
                let offset = base + coefficient_index * 3;
                coefficients[coefficient_index + 1] = [
                    (f32::from(rest[offset]) - features_rest_zero_point as f32)
                        * features_rest_scale,
                    (f32::from(rest[offset + 1]) - features_rest_zero_point as f32)
                        * features_rest_scale,
                    (f32::from(rest[offset + 2]) - features_rest_zero_point as f32)
                        * features_rest_scale,
                ];
            }
        }
        if let Some((coefficient_index, channel_index, value)) = coefficients
            .iter()
            .take(coefficient_count)
            .enumerate()
            .find_map(|(coefficient_index, coefficient)| {
                coefficient
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|(_, value)| !value.is_finite() || value.abs() > f16::MAX.to_f32())
                    .map(|(channel_index, value)| (coefficient_index, channel_index, value))
            })
        {
            return Err(invalid_data(format!(
                "NPZ SH record {sh_index}, coefficient {coefficient_index}, channel {channel_index} is not finite f16 data ({value})"
            )));
        }
        pack_sh_coefficients(&coefficients, coefficient_count, &mut sh_words);
    }
    let shared_sh_table = Arc::new(
        GaussianShTable::new(sh_degree, sh_words)
            .map_err(|error| invalid_data(format!("NPZ SH table is invalid: {error}")))?,
    );
    drop(features_dc_raw);
    drop(features_rest_raw);

    let has_scaling_factor = scaling_factor_raw.is_some();

    // ─── Decode and pack paged geometry ───────────────────────────
    let mut pages = Vec::with_capacity(num_points.div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS));
    for page_start in (0..num_points).step_by(DEFAULT_GAUSSIAN_PAGE_SPLATS) {
        let page_len = (num_points - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let page_end = page_start + page_len;
        let mut splats = Vec::with_capacity(page_len);
        let mut sh_indices = Vec::with_capacity(page_len);
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

        for point_index in page_start..page_end {
            let position = [
                xyz_f16[point_index * 3].to_f32(),
                xyz_f16[point_index * 3 + 1].to_f32(),
                xyz_f16[point_index * 3 + 2].to_f32(),
            ];
            let raw_opacity =
                (f32::from(opacity_raw[point_index]) - opacity_zero_point as f32) * opacity_scale;
            let opacity = raw_opacity.clamp(0.0, 1.0);

            let geometry_index = gaussian_indices
                .as_ref()
                .map_or(point_index, |indices| indices[point_index] as usize);
            let scale_base = geometry_index * 3;
            let raw_scale = [
                (f32::from(scaling_raw[scale_base]) - scaling_zero_point as f32) * scaling_scale,
                (f32::from(scaling_raw[scale_base + 1]) - scaling_zero_point as f32)
                    * scaling_scale,
                (f32::from(scaling_raw[scale_base + 2]) - scaling_zero_point as f32)
                    * scaling_scale,
            ];
            let scale = if has_scaling_factor {
                let direction_length = raw_scale
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt();
                if !direction_length.is_finite() {
                    return Err(invalid_data(format!(
                        "NPZ 'scaling' record {geometry_index}, used by point {point_index}, has non-finite direction length {direction_length}"
                    )));
                }
                let factor_log = (f32::from(scaling_factor_raw.as_ref().unwrap()[point_index])
                    - scaling_factor_zero_point as f32)
                    * scaling_factor_scale;
                let factor = factor_log.exp();
                let divisor = direction_length.max(1e-12);
                raw_scale.map(|value| (value / divisor * factor).abs())
            } else {
                raw_scale.map(f32::exp)
            };

            let rotation_base = geometry_index * 4;
            let mut quaternion = [
                (f32::from(rotation_raw[rotation_base]) - rotation_zero_point as f32)
                    * rotation_scale,
                (f32::from(rotation_raw[rotation_base + 1]) - rotation_zero_point as f32)
                    * rotation_scale,
                (f32::from(rotation_raw[rotation_base + 2]) - rotation_zero_point as f32)
                    * rotation_scale,
                (f32::from(rotation_raw[rotation_base + 3]) - rotation_zero_point as f32)
                    * rotation_scale,
            ];
            let rotation_length = quaternion
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            if !rotation_length.is_finite() || rotation_length <= 1e-12 {
                return Err(invalid_data(format!(
                    "NPZ 'rotation' record {geometry_index}, used by point {point_index}, has zero or non-finite length {rotation_length}"
                )));
            }
            for value in &mut quaternion {
                *value /= rotation_length;
            }

            let splat =
                GaussianPackedV1Splat::try_from_components(position, quaternion, scale, opacity)
            .map_err(|error| {
                invalid_data(format!(
                    "NPZ point {point_index}, geometry record {geometry_index}, scale {scale:?}: {error}"
                ))
            })?;
            let position_vec = Vec3::from_array(position);
            aabb_min = aabb_min.min(position_vec);
            aabb_max = aabb_max.max(position_vec);
            splats.push(splat);

            let sh_index = match &feature_indices {
                Some(indices) => indices[point_index],
                None => u32::try_from(point_index).map_err(|_| {
                    invalid_data(format!(
                        "NPZ point {point_index} cannot directly address the u32 SH table"
                    ))
                })?,
            };
            sh_indices.push(sh_index);
        }

        let packed_page =
            GaussianPackedV1Page::new(splats, Arc::clone(&shared_sh_table), Some(sh_indices))
                .map_err(|error| invalid_data(format!("NPZ page {}: {error}", pages.len())))?;
        let page_id = u32::try_from(pages.len())
            .map_err(|_| invalid_data("NPZ page count exceeds the u32 runtime ABI"))?;
        let point_offset = u64::try_from(page_start)
            .map_err(|_| invalid_data("NPZ point offset exceeds the u64 runtime ABI"))?;
        pages.push(
            GaussianPage::new(
                GaussianPageId::new(page_id),
                point_offset,
                aabb_min,
                aabb_max,
                0,
                GaussianPageEncoding::MythPackedV1(packed_page),
            )
            .map_err(|error| invalid_data(format!("NPZ page {page_id}: {error}")))?,
        );
    }

    GaussianAsset::new(
        pages,
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
        GaussianAssetSettings {
            mip_splatting: mip_splatting_flag,
            kernel_size: kernel_size_val,
            appearance_encoding: GaussianAppearanceEncoding::Gamma22,
        },
    )
    .map_err(|error| invalid_data(format!("NPZ asset is invalid: {error}")))
}

/// Derives the SH degree from the number of coefficients per channel.
fn sh_degree_from_coeffs(coefficient_count: usize) -> Result<u32> {
    if coefficient_count == 0 {
        return Err(invalid_data("NPZ SH coefficient count cannot be zero"));
    }
    let approximate_root = (coefficient_count as f64).sqrt() as usize;
    let root = [
        approximate_root.saturating_sub(1),
        approximate_root,
        approximate_root.saturating_add(1),
    ]
    .into_iter()
    .find(|candidate| candidate.checked_mul(*candidate) == Some(coefficient_count))
    .ok_or_else(|| {
        invalid_data(format!(
            "NPZ stores {coefficient_count} SH coefficients per channel, which does not describe a complete SH degree"
        ))
    })?;
    u32::try_from(root - 1)
        .map_err(|_| invalid_data("NPZ SH degree exceeds the u32 runtime representation"))
}

fn pack_sh_coefficients(
    coefficients: &[[f32; 3]; 16],
    coefficient_count: usize,
    packed: &mut Vec<u32>,
) {
    let record_start = packed.len();
    let record_words = (coefficient_count * 3).div_ceil(2);
    packed.resize(record_start + record_words, 0);
    for (coefficient_index, coefficient) in coefficients.iter().take(coefficient_count).enumerate()
    {
        for (channel_index, value) in coefficient.iter().enumerate() {
            let half_index = coefficient_index * 3 + channel_index;
            let word_index = record_start + half_index / 2;
            let half_shift = (half_index % 2) * 16;
            packed[word_index] |= u32::from(f16::from_f32(*value).to_bits()) << half_shift;
        }
    }
}

fn require_exact_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(invalid_data(format!(
            "NPZ '{name}' has shape {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn require_matrix_shape(name: &str, shape: &[usize], columns: usize) -> Result<usize> {
    if let [rows, actual_columns] = shape
        && *actual_columns == columns
    {
        return Ok(*rows);
    }
    Err(invalid_data(format!(
        "NPZ '{name}' has shape {shape:?}, expected (N, {columns})"
    )))
}

fn require_features_dc_shape(shape: &[usize]) -> Result<usize> {
    if let [records, 1, 3] = shape {
        return Ok(*records);
    }
    Err(invalid_data(format!(
        "NPZ 'features_dc' has shape {shape:?}, expected (K, 1, 3)"
    )))
}

fn require_features_rest_shape(shape: &[usize], records: usize) -> Result<usize> {
    if let [actual_records, coefficients, 3] = shape
        && *actual_records == records
    {
        return coefficients
            .checked_mul(3)
            .ok_or_else(|| invalid_data("NPZ 'features_rest' channel count overflow"));
    }
    Err(invalid_data(format!(
        "NPZ 'features_rest' has shape {shape:?}, expected ({records}, L, 3)"
    )))
}

fn invalid_data(message: impl Into<String>) -> Error {
    Error::Asset(AssetError::InvalidData(message.into()))
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use zip::write::SimpleFileOptions;

    use super::*;

    fn npy_bytes(dtype: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
        let mut shape_text = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        if shape.len() == 1 {
            shape_text.push(',');
        }
        npy_bytes_with_shape(dtype, &format!("({shape_text})"), data)
    }

    fn npy_bytes_with_shape(dtype: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let header =
            format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}\n");
        let header_len = u16::try_from(header.len()).unwrap();
        let mut bytes = Vec::with_capacity(10 + header.len() + data.len());
        bytes.extend_from_slice(b"\x93NUMPY");
        bytes.extend_from_slice(&[1, 0]);
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    fn npz_bytes(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let options =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for (name, bytes) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn minimal_c3dgs_entries() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            ("xyz.npy", npy_bytes("<f2", &[1, 3], &[0; 6])),
            ("opacity.npy", npy_bytes("|i1", &[1, 1], &[0])),
            ("scaling.npy", npy_bytes("|i1", &[1, 3], &[0; 3])),
            ("rotation.npy", npy_bytes("|i1", &[1, 4], &[1, 0, 0, 0])),
            ("features_dc.npy", npy_bytes("|i1", &[1, 1, 3], &[0; 3])),
        ]
    }

    fn replace_entry(entries: &mut [(&'static str, Vec<u8>)], name: &str, replacement: Vec<u8>) {
        entries
            .iter_mut()
            .find(|(entry_name, _)| *entry_name == name)
            .unwrap()
            .1 = replacement;
    }

    #[test]
    fn sh_degree_requires_a_complete_basis() {
        assert_eq!(sh_degree_from_coeffs(1).unwrap(), 0);
        assert_eq!(sh_degree_from_coeffs(4).unwrap(), 1);
        assert_eq!(sh_degree_from_coeffs(16).unwrap(), 3);
        assert!(sh_degree_from_coeffs(15).is_err());
    }

    #[test]
    fn rejects_entry_and_aggregate_decoded_byte_budgets_before_reading() {
        let first = npy_bytes("|i1", &[32], &[0; 32]);
        let second = npy_bytes("|i1", &[16], &[0; 16]);
        let first_len = u64::try_from(first.len()).unwrap();
        let second_len = u64::try_from(second.len()).unwrap();

        let single_entry_archive = npz_bytes(&[("first.npy", first.clone())]);
        let compressed_limits = NpzDecodeLimits {
            max_entry_compressed_bytes: first_len - 1,
            ..NpzDecodeLimits::default()
        };
        let Err(error) =
            NpzArchiveReader::new(Cursor::new(single_entry_archive.clone()), compressed_limits)
        else {
            panic!("oversized compressed NPZ entry unexpectedly accepted");
        };
        assert!(error.to_string().contains("compressed bytes"));

        let entry_limits = NpzDecodeLimits {
            max_entry_decoded_bytes: first_len - 1,
            ..NpzDecodeLimits::default()
        };
        let Err(error) = NpzArchiveReader::new(Cursor::new(single_entry_archive), entry_limits)
        else {
            panic!("oversized NPZ entry unexpectedly accepted");
        };
        assert!(error.to_string().contains("declares"));
        assert!(error.to_string().contains("decoded bytes"));

        let aggregate_archive = npz_bytes(&[("first.npy", first), ("second.npy", second)]);
        let aggregate_limits = NpzDecodeLimits {
            max_total_decoded_bytes: first_len + second_len - 1,
            ..NpzDecodeLimits::default()
        };
        let Err(error) = NpzArchiveReader::new(Cursor::new(aggregate_archive), aggregate_limits)
        else {
            panic!("oversized NPZ decoded total unexpectedly accepted");
        };
        assert!(error.to_string().contains("entries declare"));
        assert!(error.to_string().contains("decoded bytes"));
    }

    #[test]
    fn caps_reads_and_rejects_dishonest_decoded_sizes() {
        let mut oversized = Cursor::new(vec![0u8; 16]);
        let error = read_capped_entry(&mut oversized, "dishonest.npy", 4, 8).unwrap_err();
        assert!(error.to_string().contains("expanded beyond"));

        let mut mismatched = Cursor::new(vec![0u8; 6]);
        let error = read_capped_entry(&mut mismatched, "dishonest.npy", 4, 8).unwrap_err();
        assert!(error.to_string().contains("ZIP metadata declares 4"));
    }

    #[test]
    fn rejects_overflowing_npy_shape_without_allocating_from_it() {
        let overflowing_shape = format!("({}, 2)", usize::MAX);
        let xyz = npy_bytes_with_shape("<f2", &overflowing_shape, &[]);
        let archive = npz_bytes(&[("xyz.npy", xyz)]);

        let error = load_gaussian_npz(Cursor::new(archive)).unwrap_err();
        assert!(error.to_string().contains("shape overflows usize"));
    }

    #[test]
    fn missing_scalar_defaults_but_malformed_scalar_is_rejected() {
        let asset = load_gaussian_npz(Cursor::new(npz_bytes(&minimal_c3dgs_entries()))).unwrap();
        assert_eq!(asset.num_points(), 1);

        let mut zero_dimensional = minimal_c3dgs_entries();
        zero_dimensional.push((
            "opacity_scale.npy",
            npy_bytes_with_shape("<f4", "()", &1.0f32.to_le_bytes()),
        ));
        let asset = load_gaussian_npz(Cursor::new(npz_bytes(&zero_dimensional))).unwrap();
        assert_eq!(asset.num_points(), 1);

        let mut wrong_dtype = minimal_c3dgs_entries();
        wrong_dtype.push(("opacity_scale.npy", npy_bytes("|i1", &[1], &[1])));
        let error = load_gaussian_npz(Cursor::new(npz_bytes(&wrong_dtype))).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid NPZ scalar 'opacity_scale'")
        );
        assert!(error.to_string().contains("expected f32 or f64"));

        let mut wrong_shape = minimal_c3dgs_entries();
        wrong_shape.push((
            "opacity_scale.npy",
            npy_bytes("<f4", &[1, 1], &1.0f32.to_le_bytes()),
        ));
        let error = load_gaussian_npz(Cursor::new(npz_bytes(&wrong_shape))).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("scalar 'opacity_scale' has shape")
        );
        assert!(error.to_string().contains("expected () or (1,)"));
    }

    #[test]
    fn rejects_noncanonical_array_shapes_even_when_element_counts_match() {
        let malformed = [
            ("xyz.npy", npy_bytes("<f2", &[3], &[0; 6]), "'xyz'"),
            ("opacity.npy", npy_bytes("|i1", &[1], &[0]), "'opacity'"),
            ("scaling.npy", npy_bytes("|i1", &[3], &[0; 3]), "'scaling'"),
            (
                "rotation.npy",
                npy_bytes("|i1", &[4], &[1, 0, 0, 0]),
                "'rotation'",
            ),
            (
                "features_dc.npy",
                npy_bytes("|i1", &[1, 3], &[0; 3]),
                "'features_dc'",
            ),
        ];

        for (name, bytes, diagnostic) in malformed {
            let mut entries = minimal_c3dgs_entries();
            replace_entry(&mut entries, name, bytes);
            let error = load_gaussian_npz(Cursor::new(npz_bytes(&entries))).unwrap_err();
            assert!(
                error.to_string().contains(diagnostic),
                "unexpected error for {name}: {error}"
            );
            assert!(error.to_string().contains("shape"));
        }

        let mut bad_rest = minimal_c3dgs_entries();
        bad_rest.push(("features_rest.npy", npy_bytes("|i1", &[1, 3], &[0; 3])));
        let error = load_gaussian_npz(Cursor::new(npz_bytes(&bad_rest))).unwrap_err();
        assert!(error.to_string().contains("'features_rest' has shape"));

        for (name, bytes) in [
            ("scaling_factor.npy", npy_bytes("|i1", &[1], &[0])),
            ("feature_indices.npy", npy_bytes("<i4", &[1, 1], &[0; 4])),
            ("gaussian_indices.npy", npy_bytes("<i4", &[1, 1], &[0; 4])),
        ] {
            let mut entries = minimal_c3dgs_entries();
            entries.push((name, bytes));
            let error = load_gaussian_npz(Cursor::new(npz_bytes(&entries))).unwrap_err();
            assert!(
                error.to_string().contains("shape"),
                "unexpected error for {name}: {error}"
            );
        }
    }

    #[test]
    fn rejects_source_sh_degree_above_runtime_maximum() {
        let archive = npz_bytes(&[
            ("xyz.npy", npy_bytes("<f2", &[1, 3], &[0; 6])),
            ("opacity.npy", npy_bytes("|i1", &[1, 1], &[0])),
            ("scaling.npy", npy_bytes("|i1", &[1, 3], &[0; 3])),
            ("rotation.npy", npy_bytes("|i1", &[1, 4], &[1, 0, 0, 0])),
            ("features_dc.npy", npy_bytes("|i1", &[1, 1, 3], &[0; 3])),
            ("features_rest.npy", npy_bytes("|i1", &[1, 24, 3], &[0; 72])),
        ]);

        let error = load_gaussian_npz(Cursor::new(archive)).unwrap_err();
        assert!(error.to_string().contains("SH degree 4"));
        assert!(error.to_string().contains("supported maximum degree 3"));
    }

    #[test]
    fn bundled_npz_uses_one_shared_sh_table_across_pages() {
        let bytes = include_bytes!("../../../../examples/assets/3dgs/point_cloud.npz");
        let asset = load_gaussian_npz(Cursor::new(bytes)).unwrap();
        assert!(asset.num_points() > DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert!(asset.pages().len() > 1);

        let mut shared_table = None;
        for page in asset.pages() {
            let GaussianPageEncoding::MythPackedV1(page) = page.encoding() else {
                panic!("NPZ page did not use MythPackedV1");
            };
            assert_eq!(
                page.sh_indices().map(<[u32]>::len),
                Some(page.splats().len())
            );
            let table = Arc::as_ptr(page.sh_table());
            assert_eq!(*shared_table.get_or_insert(table), table);
        }
    }
}
