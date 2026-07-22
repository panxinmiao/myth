//! SPZ v4 loader for 3D Gaussian Splatting point clouds.
//!
//! SPZ stores Gaussian attributes as independently ZSTD-compressed streams.
//! This loader decodes the current v4 `NGSP` layout and converts the result
//! into Myth's paged [`GaussianAsset`] representation.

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

const NGSP_MAGIC: u32 = 0x5053_474e;
const SPZ_VERSION_V4: u32 = 4;
const HEADER_SIZE: usize = 32;
const TOC_ENTRY_SIZE: usize = 16;
const FLAG_ANTIALIASED: u8 = 0x1;
const FLAG_HAS_EXTENSIONS: u8 = 0x2;
const KNOWN_HEADER_FLAGS: u8 = FLAG_ANTIALIASED | FLAG_HAS_EXTENSIONS;
const EXT_ADOBE_COORDINATE_SYSTEM: u32 = 0xADBE_0003;
const MAX_SPZ_EXTENSION_RECORDS: u32 = 4_096;
const MAX_LOGGED_UNKNOWN_SPZ_EXTENSIONS: u32 = 4;
const COORD_RUB: u32 = 4;
const COORD_RDF: u32 = 6;
const SPZ_MAX_SH_DEGREE: u32 = 4;
const COLOR_SCALE: f32 = 0.15;
const SQRT_1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Coordinate frame assumed for an SPZ v4 file without a usable Adobe
/// coordinate-system extension.
///
/// This is an explicit compatibility policy, not format auto-detection. An
/// Adobe coordinate-system extension with a concrete value always takes
/// precedence over this choice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SpzUntaggedSourceFrame {
    /// Follow the official SPZ convention and treat untagged coordinates as
    /// right-up-back (RUB).
    #[default]
    OfficialRub,
    /// Treat untagged coordinates as the raw right-down-forward (RDF) values
    /// emitted by the SplatTransform compatibility workflow.
    ///
    /// Select this only when the asset's producer is known to use that
    /// convention. Myth does not infer it from the payload.
    SplatTransformRawRdf,
}

impl SpzUntaggedSourceFrame {
    const fn storage_coordinate_system(self) -> u32 {
        match self {
            Self::OfficialRub => COORD_RUB,
            Self::SplatTransformRawRdf => COORD_RDF,
        }
    }

    pub(crate) const fn cache_key(self) -> &'static str {
        match self {
            Self::OfficialRub => "official-rub",
            Self::SplatTransformRawRdf => "splat-transform-raw-rdf",
        }
    }
}

/// Options for decoding SPZ v4 assets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SpzLoadOptions {
    /// Frame assumed only when the file has no concrete Adobe coordinate tag.
    pub untagged_source_frame: SpzUntaggedSourceFrame,
}

// SPZ stores all attributes in a small number of potentially high-ratio ZSTD
// streams. Keep the safety policy byte-oriented so it scales with the actual
// representation instead of imposing a format-specific splat-count cap.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_SPZ_ENCODED_SOURCE_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_SPZ_ENCODED_SOURCE_BYTES: u64 = 128 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_SPZ_DECODED_STREAM_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_SPZ_DECODED_STREAM_BYTES: u64 = 96 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_SPZ_TOTAL_DECODED_BYTES: u64 = 768 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_SPZ_TOTAL_DECODED_BYTES: u64 = 192 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_field_names)]
struct SpzDecodeLimits {
    max_encoded_source_bytes: u64,
    max_decoded_stream_bytes: u64,
    max_total_decoded_bytes: u64,
}

impl Default for SpzDecodeLimits {
    fn default() -> Self {
        Self {
            max_encoded_source_bytes: MAX_SPZ_ENCODED_SOURCE_BYTES,
            max_decoded_stream_bytes: MAX_SPZ_DECODED_STREAM_BYTES,
            max_total_decoded_bytes: MAX_SPZ_TOTAL_DECODED_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SpzHeader {
    num_points: usize,
    sh_degree: u32,
    fractional_bits: u8,
    flags: u8,
    num_streams: u8,
    toc_byte_offset: u64,
}

#[derive(Debug, Clone, Copy)]
struct StreamInfo {
    compressed_size: u64,
    uncompressed_size: usize,
    compressed_offset: u64,
}

#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_field_names)]
struct CoordinateConverter {
    flip_p: [f32; 3],
    flip_q: [f32; 3],
    flip_sh: [f32; 24],
    family_rotation: FamilyRotation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyRotation {
    None,
    StandardToRotated,
    RotatedToStandard,
}

impl CoordinateConverter {
    fn from_to(from: u32, to: u32) -> Result<Self> {
        if from > 16 || to > 16 {
            return Err(Error::Asset(AssetError::Format(format!(
                "SPZ coordinate system conversion {from}->{to} is invalid; expected enums 0..=16"
            ))));
        }

        if from == 0 || to == 0 || from == to {
            return Ok(Self {
                flip_p: [1.0; 3],
                flip_q: [1.0; 3],
                flip_sh: [1.0; 24],
                family_rotation: FamilyRotation::None,
            });
        }

        let from_is_rotated = from > 8;
        let to_is_rotated = to > 8;
        if from_is_rotated != to_is_rotated {
            // Match Adobe's coordinateConverter decomposition: first map `from`
            // into the target family, then combine that within-family flip with
            // the fixed +/- pi/2 rotation about X.
            let inner_from = if from_is_rotated { from - 8 } else { from + 8 };
            let mut converter = Self::from_to(inner_from, to)?;
            converter.family_rotation = if from_is_rotated {
                FamilyRotation::RotatedToStandard
            } else {
                FamilyRotation::StandardToRotated
            };
            return Ok(converter);
        }

        let from_bits = from - 1;
        let to_bits = to - 1;
        let x = if (from_bits & 1) == (to_bits & 1) {
            1.0
        } else {
            -1.0
        };
        let y = if (from_bits & 2) == (to_bits & 2) {
            1.0
        } else {
            -1.0
        };
        let z = if (from_bits & 4) == (to_bits & 4) {
            1.0
        } else {
            -1.0
        };

        Ok(Self {
            flip_p: [x, y, z],
            // SPZ quaternions are in xyzw order; w is left untouched.
            flip_q: [y * z, x * z, x * y],
            flip_sh: [
                y,
                z,
                x,
                x * y,
                y * z,
                1.0,
                x * z,
                1.0,
                y,
                x * y * z,
                y,
                z,
                x,
                z,
                x,
                x * y,
                y * z,
                x * y,
                y * z,
                1.0,
                x * z,
                1.0,
                x * z,
                y,
            ],
            family_rotation: FamilyRotation::None,
        })
    }

    fn convert_position(&self, position: &mut [f32; 3]) {
        match self.family_rotation {
            FamilyRotation::None => multiply_first_three(position, self.flip_p),
            FamilyRotation::RotatedToStandard => {
                multiply_first_three(position, self.flip_p);
                let [_, y, z] = *position;
                position[1] = z;
                position[2] = -y;
            }
            FamilyRotation::StandardToRotated => {
                let [_, y, z] = *position;
                position[1] = -z;
                position[2] = y;
                multiply_first_three(position, self.flip_p);
            }
        }
    }

    fn convert_quaternion_xyzw(&self, quaternion: &mut [f32; 4]) {
        match self.family_rotation {
            FamilyRotation::None => multiply_first_three(quaternion, self.flip_q),
            FamilyRotation::RotatedToStandard => {
                multiply_first_three(quaternion, self.flip_q);
                let [x, y, z, w] = *quaternion;
                quaternion[0] = SQRT_1_2 * (-w + x);
                quaternion[1] = SQRT_1_2 * (y + z);
                quaternion[2] = SQRT_1_2 * (-y + z);
                quaternion[3] = SQRT_1_2 * (w + x);
            }
            FamilyRotation::StandardToRotated => {
                let [x, y, z, w] = *quaternion;
                quaternion[0] = SQRT_1_2 * (w + x);
                quaternion[1] = SQRT_1_2 * (y - z);
                quaternion[2] = SQRT_1_2 * (y + z);
                quaternion[3] = SQRT_1_2 * (w - x);
                multiply_first_three(quaternion, self.flip_q);
            }
        }
    }

    fn convert_sh(&self, coefficients: &mut [[f32; 3]; 16], degree: u32) {
        let rest_count = coeff_count_for_degree(degree)
            .saturating_sub(1)
            .min(self.flip_sh.len());
        if rest_count == 0 {
            return;
        }
        if self.family_rotation == FamilyRotation::None {
            for (coefficient, flip) in coefficients[1..=rest_count].iter_mut().zip(self.flip_sh) {
                for channel in coefficient {
                    *channel *= flip;
                }
            }
            return;
        }

        for band in 0..(degree as usize).min(4) {
            let rest_start = band * (band + 2);
            let band_size = 2 * band + 3;
            if rest_start + band_size > rest_count {
                break;
            }

            for channel in [0, 1, 2] {
                let mut values = [0.0f32; 9];
                for (k, value) in values.iter_mut().take(band_size).enumerate() {
                    *value = coefficients[rest_start + k + 1][channel];
                }

                match self.family_rotation {
                    FamilyRotation::RotatedToStandard => {
                        for (k, value) in values.iter_mut().take(band_size).enumerate() {
                            *value *= self.flip_sh[rest_start + k];
                        }
                        rotate_sh_minus_pi_half_about_x(band, &mut values[..band_size]);
                    }
                    FamilyRotation::StandardToRotated => {
                        rotate_sh_plus_pi_half_about_x(band, &mut values[..band_size]);
                        for (k, value) in values.iter_mut().take(band_size).enumerate() {
                            *value *= self.flip_sh[rest_start + k];
                        }
                    }
                    FamilyRotation::None => unreachable!(),
                }

                for (k, value) in values.iter().copied().take(band_size).enumerate() {
                    coefficients[rest_start + k + 1][channel] = value;
                }
            }
        }
    }
}

fn multiply_first_three<const N: usize>(values: &mut [f32; N], factors: [f32; 3]) {
    for (value, factor) in values[..3].iter_mut().zip(factors) {
        *value *= factor;
    }
}

// Real-SH Wigner D transforms ported algebraically from Niantic Labs / Adobe
// SPZ (MIT), kAnalyticRotate{Plus,Minus}PiHalfAboutXTable:
// https://github.com/adobe/spz/blob/main/src/cc/splat-types.h
// `band` 0..=3 denotes l=1..=4.
fn rotate_sh_plus_pi_half_about_x(band: usize, p: &mut [f32]) {
    match band {
        0 => {
            let [s0, s1, s2] = [p[0], p[1], p[2]];
            p[0] = s1;
            p[1] = -s0;
            p[2] = s2;
        }
        1 => {
            let s: [f32; 5] = p.try_into().unwrap();
            let sqrt_3 = 3.0f32.sqrt();
            p[0] = s[3];
            p[1] = -s[1];
            p[2] = -0.5 * s[2] - (sqrt_3 / 2.0) * s[4];
            p[3] = -s[0];
            p[4] = -(sqrt_3 / 2.0) * s[2] + 0.5 * s[4];
        }
        2 => {
            let s: [f32; 7] = p.try_into().unwrap();
            let sqrt_15 = 15.0f32.sqrt();
            p[0] = -(5.0f32 / 8.0).sqrt() * s[3] + (3.0f32 / 8.0).sqrt() * s[5];
            p[1] = -s[1];
            p[2] = -(3.0f32 / 8.0).sqrt() * s[3] - (5.0f32 / 8.0).sqrt() * s[5];
            p[3] = (5.0f32 / 8.0).sqrt() * s[0] + (3.0f32 / 8.0).sqrt() * s[2];
            p[4] = -0.25 * s[4] - (sqrt_15 / 4.0) * s[6];
            p[5] = -(3.0f32 / 8.0).sqrt() * s[0] + (5.0f32 / 8.0).sqrt() * s[2];
            p[6] = -(sqrt_15 / 4.0) * s[4] + 0.25 * s[6];
        }
        3 => {
            let s: [f32; 9] = p.try_into().unwrap();
            let sqrt_2 = 2.0f32.sqrt();
            let sqrt_5 = 5.0f32.sqrt();
            let sqrt_7 = 7.0f32.sqrt();
            let sqrt_14 = 14.0f32.sqrt();
            p[0] = -(sqrt_14 / 4.0) * s[5] + (sqrt_2 / 4.0) * s[7];
            p[1] = -0.75 * s[1] + (sqrt_7 / 4.0) * s[3];
            p[2] = -(sqrt_2 / 4.0) * s[5] - (sqrt_14 / 4.0) * s[7];
            p[3] = (sqrt_7 / 4.0) * s[1] + 0.75 * s[3];
            p[4] = (3.0 / 8.0) * s[4] + (sqrt_5 / 4.0) * s[6] + (35.0f32.sqrt() / 8.0) * s[8];
            p[5] = (sqrt_14 / 4.0) * s[0] + (sqrt_2 / 4.0) * s[2];
            p[6] = (sqrt_5 / 4.0) * s[4] + 0.5 * s[6] - (sqrt_7 / 4.0) * s[8];
            p[7] = -(sqrt_2 / 4.0) * s[0] + (sqrt_14 / 4.0) * s[2];
            p[8] = (35.0f32.sqrt() / 8.0) * s[4] - (sqrt_7 / 4.0) * s[6] + 0.125 * s[8];
        }
        _ => unreachable!("SPZ supports SH bands l=1..=4"),
    }
}

fn rotate_sh_minus_pi_half_about_x(band: usize, p: &mut [f32]) {
    match band {
        0 => {
            let [s0, s1, s2] = [p[0], p[1], p[2]];
            p[0] = -s1;
            p[1] = s0;
            p[2] = s2;
        }
        1 => {
            let s: [f32; 5] = p.try_into().unwrap();
            let sqrt_3 = 3.0f32.sqrt();
            p[0] = -s[3];
            p[1] = -s[1];
            p[2] = -0.5 * s[2] - (sqrt_3 / 2.0) * s[4];
            p[3] = s[0];
            p[4] = -(sqrt_3 / 2.0) * s[2] + 0.5 * s[4];
        }
        2 => {
            let s: [f32; 7] = p.try_into().unwrap();
            let sqrt_15 = 15.0f32.sqrt();
            p[0] = (5.0f32 / 8.0).sqrt() * s[3] - (3.0f32 / 8.0).sqrt() * s[5];
            p[1] = -s[1];
            p[2] = (3.0f32 / 8.0).sqrt() * s[3] + (5.0f32 / 8.0).sqrt() * s[5];
            p[3] = -(5.0f32 / 8.0).sqrt() * s[0] - (3.0f32 / 8.0).sqrt() * s[2];
            p[4] = -0.25 * s[4] - (sqrt_15 / 4.0) * s[6];
            p[5] = (3.0f32 / 8.0).sqrt() * s[0] - (5.0f32 / 8.0).sqrt() * s[2];
            p[6] = -(sqrt_15 / 4.0) * s[4] + 0.25 * s[6];
        }
        3 => {
            let s: [f32; 9] = p.try_into().unwrap();
            let sqrt_2 = 2.0f32.sqrt();
            let sqrt_5 = 5.0f32.sqrt();
            let sqrt_7 = 7.0f32.sqrt();
            let sqrt_14 = 14.0f32.sqrt();
            p[0] = (sqrt_14 / 4.0) * s[5] - (sqrt_2 / 4.0) * s[7];
            p[1] = -0.75 * s[1] + (sqrt_7 / 4.0) * s[3];
            p[2] = (sqrt_2 / 4.0) * s[5] + (sqrt_14 / 4.0) * s[7];
            p[3] = (sqrt_7 / 4.0) * s[1] + 0.75 * s[3];
            p[4] = (3.0 / 8.0) * s[4] + (sqrt_5 / 4.0) * s[6] + (35.0f32.sqrt() / 8.0) * s[8];
            p[5] = -(sqrt_14 / 4.0) * s[0] - (sqrt_2 / 4.0) * s[2];
            p[6] = (sqrt_5 / 4.0) * s[4] + 0.5 * s[6] - (sqrt_7 / 4.0) * s[8];
            p[7] = (sqrt_2 / 4.0) * s[0] - (sqrt_14 / 4.0) * s[2];
            p[8] = (35.0f32.sqrt() / 8.0) * s[4] - (sqrt_7 / 4.0) * s[6] + 0.125 * s[8];
        }
        _ => unreachable!("SPZ supports SH bands l=1..=4"),
    }
}

/// Loads an SPZ v4 Gaussian splat file into a paged [`GaussianAsset`].
///
/// The loader currently supports the v4 `NGSP` ZSTD-stream layout. Legacy
/// gzip-based v1-v3 files are rejected with a clear format error. Official
/// degree-4 files are accepted, with their highest SH band omitted because
/// the current Myth renderer supports degrees 0 through 3.
pub fn load_gaussian_spz<R: Read + Seek>(mut reader: R) -> Result<GaussianAsset> {
    load_gaussian_spz_with_options(&mut reader, SpzLoadOptions::default())
}

/// Loads an SPZ v4 Gaussian splat file with an explicit policy for untagged
/// source coordinates.
///
/// A concrete Adobe coordinate-system extension in the file always overrides
/// [`SpzLoadOptions::untagged_source_frame`].
pub fn load_gaussian_spz_with_options<R: Read + Seek>(
    mut reader: R,
    options: SpzLoadOptions,
) -> Result<GaussianAsset> {
    load_gaussian_spz_with_limits(&mut reader, options, SpzDecodeLimits::default())
}

fn load_gaussian_spz_with_limits<R: Read + Seek>(
    reader: &mut R,
    options: SpzLoadOptions,
    limits: SpzDecodeLimits,
) -> Result<GaussianAsset> {
    let source_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    if source_len > limits.max_encoded_source_bytes {
        return Err(invalid_data(format!(
            "SPZ source has {source_len} encoded bytes, exceeding the {} byte limit",
            limits.max_encoded_source_bytes
        )));
    }
    if source_len < HEADER_SIZE as u64 {
        return Err(Error::Asset(AssetError::Format(
            "SPZ file is smaller than the v4 header".into(),
        )));
    }

    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    let mut header_bytes = [0u8; HEADER_SIZE];
    reader
        .read_exact(&mut header_bytes)
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;

    if header_bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(Error::Asset(AssetError::Format(
            "legacy gzip SPZ files (v1-v3) are not supported; expected SPZ v4".into(),
        )));
    }

    let header = parse_header(&header_bytes)?;
    let tagged_storage_coord = if (header.flags & FLAG_HAS_EXTENSIONS) != 0 {
        parse_storage_coordinate_system(reader, source_len, header.toc_byte_offset)?
    } else {
        None
    };
    let storage_coord = tagged_storage_coord
        .unwrap_or_else(|| options.untagged_source_frame.storage_coordinate_system());
    let converter = CoordinateConverter::from_to(storage_coord, COORD_RDF)?;

    let streams = decompress_streams(reader, source_len, &header, limits)?;
    build_asset(&header, &streams, &converter)
}

fn parse_header(bytes: &[u8]) -> Result<SpzHeader> {
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != NGSP_MAGIC {
        return Err(Error::Asset(AssetError::Format(
            "not an SPZ v4 file: missing NGSP magic".into(),
        )));
    }

    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != SPZ_VERSION_V4 {
        return Err(Error::Asset(AssetError::Format(format!(
            "unsupported SPZ version {version}; only v4 is supported"
        ))));
    }

    let num_points = usize::try_from(u32::from_le_bytes(bytes[8..12].try_into().unwrap()))
        .map_err(|_| invalid_data("SPZ point count does not fit this platform's address space"))?;
    let sh_degree = u32::from(bytes[12]);
    if sh_degree > SPZ_MAX_SH_DEGREE {
        return Err(Error::Asset(AssetError::Format(format!(
            "unsupported SPZ SH degree {sh_degree}; SPZ v4 supports degrees 0..={SPZ_MAX_SH_DEGREE}"
        ))));
    }
    if bytes[13] >= 31 {
        return Err(Error::Asset(AssetError::Format(format!(
            "unsupported SPZ fractional bits value {}",
            bytes[13]
        ))));
    }

    let flags = bytes[14];
    let unknown_flags = flags & !KNOWN_HEADER_FLAGS;
    if unknown_flags != 0 {
        return Err(Error::Asset(AssetError::Format(format!(
            "unsupported SPZ header flag bits 0x{unknown_flags:02x}"
        ))));
    }

    let num_streams = bytes[15];
    let toc_byte_offset = u64::from(u32::from_le_bytes(bytes[16..20].try_into().unwrap()));
    if toc_byte_offset < HEADER_SIZE as u64 {
        return Err(Error::Asset(AssetError::Format(
            "SPZ TOC offset points inside the fixed header".into(),
        )));
    }
    if bytes[20..32].iter().any(|&b| b != 0) {
        return Err(Error::Asset(AssetError::Format(
            "SPZ reserved header bytes must be zero".into(),
        )));
    }
    if (flags & FLAG_HAS_EXTENSIONS) == 0 && toc_byte_offset != HEADER_SIZE as u64 {
        return Err(Error::Asset(AssetError::Format(format!(
            "SPZ v4 without extensions must place the TOC at byte {HEADER_SIZE}, found {toc_byte_offset}"
        ))));
    }

    Ok(SpzHeader {
        num_points,
        sh_degree,
        fractional_bits: bytes[13],
        flags,
        num_streams,
        toc_byte_offset,
    })
}

fn parse_storage_coordinate_system<R: Read + Seek>(
    reader: &mut R,
    source_len: u64,
    toc_byte_offset: u64,
) -> Result<Option<u32>> {
    if toc_byte_offset > source_len {
        return Err(Error::Asset(AssetError::Format(
            "SPZ TOC offset is past the end of the file".into(),
        )));
    }

    reader
        .seek(SeekFrom::Start(HEADER_SIZE as u64))
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    let mut offset = HEADER_SIZE as u64;
    let mut coordinate_system = None;
    let mut saw_coordinate_system = false;
    let mut extension_records = 0u32;
    let mut unknown_extension_records = 0u32;
    while offset < toc_byte_offset {
        if extension_records == MAX_SPZ_EXTENSION_RECORDS {
            return Err(Error::Asset(AssetError::Format(format!(
                "SPZ contains more than {MAX_SPZ_EXTENSION_RECORDS} extension records"
            ))));
        }
        extension_records += 1;
        if toc_byte_offset - offset < 8 {
            return Err(Error::Asset(AssetError::Format(
                "truncated SPZ extension record header".into(),
            )));
        }

        let mut extension_header = [0u8; 8];
        reader
            .read_exact(&mut extension_header)
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let ext_type = u32::from_le_bytes(extension_header[0..4].try_into().unwrap());
        let payload_len = u64::from(u32::from_le_bytes(
            extension_header[4..8].try_into().unwrap(),
        ));
        offset += 8;
        let payload_end = offset.checked_add(payload_len).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "SPZ extension payload length overflow".into(),
            ))
        })?;
        if payload_end > toc_byte_offset {
            return Err(Error::Asset(AssetError::Format(
                "SPZ extension payload extends into the TOC".into(),
            )));
        }
        if ext_type == EXT_ADOBE_COORDINATE_SYSTEM {
            if saw_coordinate_system {
                return Err(Error::Asset(AssetError::Format(
                    "SPZ contains duplicate Adobe coordinate-system extensions".into(),
                )));
            }
            saw_coordinate_system = true;
            if payload_len != 4 {
                return Err(Error::Asset(AssetError::Format(
                    "SPZ Adobe coordinate-system extension must be 4 bytes".into(),
                )));
            }
            let mut payload = [0u8; 4];
            reader
                .read_exact(&mut payload)
                .map_err(|error| Error::Asset(AssetError::Io(error)))?;
            let value = u32::from_le_bytes(payload);
            match value {
                0 => log::warn!(
                    "SPZ Adobe coordinate-system extension is UNSPECIFIED (0); treating it as untagged"
                ),
                1..=16 => coordinate_system = Some(value),
                _ => {
                    return Err(Error::Asset(AssetError::Format(format!(
                        "SPZ Adobe coordinate-system extension value {value} is invalid; expected 0..=16"
                    ))));
                }
            }
        } else {
            unknown_extension_records += 1;
            if unknown_extension_records <= MAX_LOGGED_UNKNOWN_SPZ_EXTENSIONS {
                log::warn!(
                    "unknown SPZ extension type 0x{ext_type:08x} ({payload_len} bytes) was skipped"
                );
            }
            reader
                .seek(SeekFrom::Start(payload_end))
                .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        }
        offset = payload_end;
    }
    if unknown_extension_records > MAX_LOGGED_UNKNOWN_SPZ_EXTENSIONS {
        log::warn!(
            "skipped {} additional unknown SPZ extension records",
            unknown_extension_records - MAX_LOGGED_UNKNOWN_SPZ_EXTENSIONS
        );
    }

    Ok(coordinate_system)
}

fn decompress_streams<R: Read + Seek>(
    reader: &mut R,
    source_len: u64,
    header: &SpzHeader,
    limits: SpzDecodeLimits,
) -> Result<Vec<Vec<u8>>> {
    let toc_size = u64::from(header.num_streams)
        .checked_mul(TOC_ENTRY_SIZE as u64)
        .ok_or_else(|| Error::Asset(AssetError::InvalidData("SPZ TOC size overflow".into())))?;
    let toc_end = header
        .toc_byte_offset
        .checked_add(toc_size)
        .ok_or_else(|| Error::Asset(AssetError::InvalidData("SPZ TOC end overflow".into())))?;
    if toc_end > source_len {
        return Err(Error::Asset(AssetError::Format(
            "SPZ TOC extends past the end of the file".into(),
        )));
    }

    let expected_sizes = expected_stream_sizes(header)?;
    if expected_sizes.len() != usize::from(header.num_streams) {
        return Err(Error::Asset(AssetError::Format(format!(
            "SPZ stream count mismatch: header has {}, expected {}",
            header.num_streams,
            expected_sizes.len()
        ))));
    }
    validate_decoded_stream_sizes("header", &expected_sizes, limits)?;

    reader
        .seek(SeekFrom::Start(header.toc_byte_offset))
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    let mut raw_infos = Vec::with_capacity(usize::from(header.num_streams));
    let mut compressed_offset = toc_end;
    for (i, &expected_size) in expected_sizes.iter().enumerate() {
        let mut toc_entry = [0u8; TOC_ENTRY_SIZE];
        reader
            .read_exact(&mut toc_entry)
            .map_err(|error| Error::Asset(AssetError::Io(error)))?;
        let compressed_size = u64::from_le_bytes(toc_entry[0..8].try_into().unwrap());
        let uncompressed_size = u64::from_le_bytes(toc_entry[8..16].try_into().unwrap());
        if uncompressed_size != expected_size {
            return Err(Error::Asset(AssetError::Format(format!(
                "SPZ stream {i} has uncompressed size {uncompressed_size}, expected {expected_size}"
            ))));
        }
        let end = compressed_offset
            .checked_add(compressed_size)
            .ok_or_else(|| {
                Error::Asset(AssetError::InvalidData(
                    "SPZ compressed stream offset overflow".into(),
                ))
            })?;
        if end > source_len {
            return Err(Error::Asset(AssetError::Format(
                "SPZ compressed stream extends past end of file".into(),
            )));
        }
        raw_infos.push((compressed_size, uncompressed_size, compressed_offset));
        compressed_offset = end;
    }

    if compressed_offset != source_len {
        return Err(Error::Asset(AssetError::Format(
            "SPZ file has trailing bytes after compressed streams".into(),
        )));
    }

    let toc_decoded_sizes = raw_infos
        .iter()
        .map(|&(_, uncompressed_size, _)| uncompressed_size)
        .collect::<Vec<_>>();
    let toc_decoded_sizes = validate_decoded_stream_sizes("TOC", &toc_decoded_sizes, limits)?;
    let infos = raw_infos
        .into_iter()
        .zip(toc_decoded_sizes)
        .map(
            |((compressed_size, _, compressed_offset), uncompressed_size)| StreamInfo {
                compressed_size,
                uncompressed_size,
                compressed_offset,
            },
        )
        .collect::<Vec<_>>();

    infos
        .iter()
        .enumerate()
        .map(|(i, info)| decompress_stream(reader, i, info, limits.max_decoded_stream_bytes))
        .collect()
}

fn expected_stream_sizes(header: &SpzHeader) -> Result<Vec<u64>> {
    let n = u64::try_from(header.num_points)
        .map_err(|_| invalid_data("SPZ point count exceeds the u64 runtime ABI"))?;
    // Adobe's v4 serializer omits all zero-sized streams, so an empty cloud
    // has an empty TOC. Preserve compatibility with older files that emitted
    // the five zero-sized base streams by retaining the normal path for them.
    if n == 0 && header.num_streams == 0 {
        return Ok(Vec::new());
    }
    let sh_dim = u64::try_from(sh_dim_for_degree(header.sh_degree)?)
        .map_err(|_| invalid_data("SPZ SH dimension exceeds the u64 runtime ABI"))?;
    let mut sizes = vec![
        n.checked_mul(9).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "SPZ positions stream size overflow".into(),
            ))
        })?,
        n,
        n.checked_mul(3)
            .ok_or_else(|| Error::Asset(AssetError::InvalidData("SPZ colors overflow".into())))?,
        n.checked_mul(3)
            .ok_or_else(|| Error::Asset(AssetError::InvalidData("SPZ scales overflow".into())))?,
        n.checked_mul(4).ok_or_else(|| {
            Error::Asset(AssetError::InvalidData(
                "SPZ rotations stream size overflow".into(),
            ))
        })?,
    ];
    let sh_size = n
        .checked_mul(sh_dim)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::Asset(AssetError::InvalidData("SPZ SH stream overflow".into())))?;
    if sh_size > 0 {
        sizes.push(sh_size);
    }
    Ok(sizes)
}

fn validate_decoded_stream_sizes(
    source: &str,
    sizes: &[u64],
    limits: SpzDecodeLimits,
) -> Result<Vec<usize>> {
    let mut total = 0u64;
    let mut native_sizes = Vec::with_capacity(sizes.len());
    for (stream, &size) in sizes.iter().enumerate() {
        if size > limits.max_decoded_stream_bytes {
            return Err(invalid_data(format!(
                "SPZ {source} stream {stream} expands to {size} bytes, exceeding the {} byte per-stream limit",
                limits.max_decoded_stream_bytes
            )));
        }
        total = total.checked_add(size).ok_or_else(|| {
            invalid_data(format!("SPZ {source} decoded stream size total overflow"))
        })?;
        native_sizes.push(usize::try_from(size).map_err(|_| {
            invalid_data(format!(
                "SPZ {source} stream {stream} size {size} does not fit this platform's address space"
            ))
        })?);
    }
    if total > limits.max_total_decoded_bytes {
        return Err(invalid_data(format!(
            "SPZ {source} streams expand to {total} total bytes, exceeding the {} byte limit",
            limits.max_total_decoded_bytes
        )));
    }
    Ok(native_sizes)
}

fn decompress_stream<R: Read + Seek>(
    reader: &mut R,
    stream_index: usize,
    info: &StreamInfo,
    max_decoded_stream_bytes: u64,
) -> Result<Vec<u8>> {
    reader
        .seek(SeekFrom::Start(info.compressed_offset))
        .map_err(|error| Error::Asset(AssetError::Io(error)))?;
    let compressed = reader.take(info.compressed_size);
    let mut zstd_decoder = zstd::stream::read::Decoder::new(compressed).map_err(|error| {
        Error::Asset(AssetError::Format(format!(
            "failed to initialize SPZ stream {stream_index} decoder: {error}"
        )))
    })?;
    zstd_decoder
        .window_log_max(ceil_log2(max_decoded_stream_bytes.max(1)).max(10))
        .map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to constrain SPZ stream {stream_index} decoder: {error}"
            )))
        })?;

    let output_limit = u64::try_from(info.uncompressed_size)
        .map_err(|_| invalid_data("SPZ decoded stream size exceeds the u64 runtime ABI"))?
        .checked_add(1)
        .ok_or_else(|| invalid_data("SPZ decoded stream output limit overflow"))?;
    let output_capacity = info
        .uncompressed_size
        .checked_add(1)
        .ok_or_else(|| invalid_data("SPZ decoded stream allocation size overflow"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(output_capacity).map_err(|error| {
        invalid_data(format!(
            "failed to reserve {output_capacity} bytes for SPZ stream {stream_index}: {error}"
        ))
    })?;
    zstd_decoder
        .take(output_limit)
        .read_to_end(&mut output)
        .map_err(|error| {
            Error::Asset(AssetError::Format(format!(
                "failed to decompress SPZ stream {stream_index}: {error}"
            )))
        })?;
    if output.len() != info.uncompressed_size {
        return Err(Error::Asset(AssetError::Format(format!(
            "SPZ stream {stream_index} decompressed to {} bytes, expected {}",
            output.len(),
            info.uncompressed_size
        ))));
    }
    Ok(output)
}

fn ceil_log2(value: u64) -> u32 {
    u64::BITS - value.saturating_sub(1).leading_zeros()
}

fn build_asset(
    header: &SpzHeader,
    streams: &[Vec<u8>],
    converter: &CoordinateConverter,
) -> Result<GaussianAsset> {
    let settings = GaussianAssetSettings {
        mip_splatting: (header.flags & FLAG_ANTIALIASED) != 0,
        kernel_size: 0.3,
        appearance_encoding: GaussianAppearanceEncoding::Gamma22,
    };
    if header.num_points == 0 {
        return GaussianAsset::new(
            Vec::new(),
            GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
            settings,
        )
        .map_err(|error| invalid_data(format!("SPZ asset is invalid: {error}")));
    }

    let positions = &streams[0];
    let alphas = &streams[1];
    let colors = &streams[2];
    let scales = &streams[3];
    let rotations = &streams[4];
    let sh: &[u8] = streams.get(5).map_or(&[], Vec::as_slice);

    let n = header.num_points;
    let source_sh_dim = sh_dim_for_degree(header.sh_degree)?;
    let myth_sh_degree = header.sh_degree.min(MAX_SH_DEGREE);
    if header.sh_degree > MAX_SH_DEGREE {
        log::warn!(
            "SPZ SH degree {} exceeds Myth's runtime maximum {}; omitting the highest SH band",
            header.sh_degree,
            MAX_SH_DEGREE
        );
    }
    let myth_coeff_count = coeff_count_for_degree(myth_sh_degree);
    let source_rest_to_copy = source_sh_dim.min(myth_coeff_count.saturating_sub(1));

    let sh_words_per_record = sh_words_per_record(myth_sh_degree)
        .map_err(|error| invalid_data(format!("SPZ SH layout is invalid: {error}")))?;
    let mut pages = Vec::with_capacity(n.div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS));
    let position_scale = 1.0 / ((1u32 << u32::from(header.fractional_bits)) as f32);

    for page_start in (0..n).step_by(DEFAULT_GAUSSIAN_PAGE_SPLATS) {
        let page_len = (n - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let page_end = page_start + page_len;
        let mut splats = Vec::with_capacity(page_len);
        let sh_word_count = page_len.checked_mul(sh_words_per_record).ok_or_else(|| {
            invalid_data(format!("SPZ page {} SH table size overflow", pages.len()))
        })?;
        let mut sh_words = Vec::with_capacity(sh_word_count);
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

        for (i, &alpha) in alphas.iter().enumerate().take(page_end).skip(page_start) {
            let position_base = i * 9;
            let mut position = [
                decode_fixed24(&positions[position_base..position_base + 3])? * position_scale,
                decode_fixed24(&positions[position_base + 3..position_base + 6])? * position_scale,
                decode_fixed24(&positions[position_base + 6..position_base + 9])? * position_scale,
            ];
            converter.convert_position(&mut position);

            let scale_base = i * 3;
            let scale = [
                (f32::from(scales[scale_base]) / 16.0 - 10.0).exp(),
                (f32::from(scales[scale_base + 1]) / 16.0 - 10.0).exp(),
                (f32::from(scales[scale_base + 2]) / 16.0 - 10.0).exp(),
            ];

            let rotation_base = i * 4;
            let mut rotation_xyzw = unpack_quaternion_smallest_three(
                rotations[rotation_base..rotation_base + 4]
                    .try_into()
                    .unwrap(),
            );
            converter.convert_quaternion_xyzw(&mut rotation_xyzw);
            let quaternion = [
                rotation_xyzw[3],
                rotation_xyzw[0],
                rotation_xyzw[1],
                rotation_xyzw[2],
            ];
            let opacity = f32::from(alpha) / 255.0;
            let splat =
                GaussianPackedV1Splat::try_from_components(position, quaternion, scale, opacity)
                    .map_err(|error| invalid_data(format!("SPZ point {i}: {error}")))?;
            let position_vec = Vec3::from_array(position);
            aabb_min = aabb_min.min(position_vec);
            aabb_max = aabb_max.max(position_vec);
            splats.push(splat);

            let mut sh_flat = [[0.0f32; 3]; 16];
            let color_base = i * 3;
            sh_flat[0] = [
                decode_color(colors[color_base]),
                decode_color(colors[color_base + 1]),
                decode_color(colors[color_base + 2]),
            ];

            let sh_base = i * source_sh_dim * 3;
            for coeff in 0..source_rest_to_copy {
                let base = sh_base + coeff * 3;
                sh_flat[coeff + 1] = [
                    unquantize_sh(sh[base]),
                    unquantize_sh(sh[base + 1]),
                    unquantize_sh(sh[base + 2]),
                ];
            }
            converter.convert_sh(&mut sh_flat, myth_sh_degree);
            pack_sh_coefficients(&sh_flat, myth_coeff_count, &mut sh_words);
        }

        let sh_table = Arc::new(
            GaussianShTable::new(myth_sh_degree, sh_words)
                .map_err(|error| invalid_data(format!("SPZ SH table is invalid: {error}")))?,
        );
        let packed_page = GaussianPackedV1Page::new(splats, sh_table, None)
            .map_err(|error| invalid_data(format!("SPZ page {}: {error}", pages.len())))?;
        let page_id = u32::try_from(pages.len())
            .map_err(|_| invalid_data("SPZ page count exceeds the u32 runtime ABI"))?;
        let point_offset = u64::try_from(page_start)
            .map_err(|_| invalid_data("SPZ point offset exceeds the u64 runtime ABI"))?;
        pages.push(
            GaussianPage::new(
                GaussianPageId::new(page_id),
                point_offset,
                aabb_min,
                aabb_max,
                0,
                GaussianPageEncoding::MythPackedV1(packed_page),
            )
            .map_err(|error| invalid_data(format!("SPZ page {page_id}: {error}")))?,
        );
    }

    GaussianAsset::new(
        pages,
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
        settings,
    )
    .map_err(|error| invalid_data(format!("SPZ asset is invalid: {error}")))
}

fn decode_fixed24(bytes: &[u8]) -> Result<f32> {
    if bytes.len() != 3 {
        return Err(Error::Asset(AssetError::Format(
            "SPZ fixed-point component must be 3 bytes".into(),
        )));
    }
    let mut value = i32::from(bytes[0]) | (i32::from(bytes[1]) << 8) | (i32::from(bytes[2]) << 16);
    if (value & 0x80_0000) != 0 {
        value |= !0xFF_FFFF;
    }
    Ok(value as f32)
}

fn unpack_quaternion_smallest_three(bytes: [u8; 4]) -> [f32; 4] {
    let mut packed = u32::from_le_bytes(bytes);
    let largest = (packed >> 30) as usize;
    let mut q = [0.0f32; 4];
    let mut sum_squares = 0.0;
    for i in (0..4).rev() {
        if i == largest {
            continue;
        }
        let mag = packed & 0x1ff;
        let neg = ((packed >> 9) & 0x1) != 0;
        packed >>= 10;
        let value = SQRT_1_2 * (mag as f32) / 511.0;
        q[i] = if neg { -value } else { value };
        sum_squares += q[i] * q[i];
    }
    q[largest] = (1.0 - sum_squares).max(0.0).sqrt();
    q
}

#[inline]
fn decode_color(value: u8) -> f32 {
    ((f32::from(value) / 255.0) - 0.5) / COLOR_SCALE
}

#[inline]
fn unquantize_sh(value: u8) -> f32 {
    (f32::from(value) - 128.0) / 128.0
}

fn pack_sh_coefficients(
    coefficients: &[[f32; 3]; 16],
    coefficient_count: usize,
    packed: &mut Vec<u32>,
) {
    let record_start = packed.len();
    let record_words = (coefficient_count * 3).div_ceil(2);
    packed.resize(record_start + record_words, 0);
    for (coeff_idx, coeff) in coefficients.iter().take(coefficient_count).enumerate() {
        for (ch, value) in coeff.iter().enumerate() {
            let half_idx = coeff_idx * 3 + ch;
            let u32_idx = record_start + half_idx / 2;
            let sub_idx = half_idx % 2;
            let half = f16::from_f32(*value).to_bits();
            packed[u32_idx] |= u32::from(half) << (sub_idx * 16);
        }
    }
}

fn invalid_data(message: impl Into<String>) -> Error {
    Error::Asset(AssetError::InvalidData(message.into()))
}

fn sh_dim_for_degree(degree: u32) -> Result<usize> {
    match degree {
        0 => Ok(0),
        1 => Ok(3),
        2 => Ok(8),
        3 => Ok(15),
        4 => Ok(24),
        _ => Err(Error::Asset(AssetError::Format(format!(
            "unsupported SH degree {degree}"
        )))),
    }
}

fn coeff_count_for_degree(degree: u32) -> usize {
    ((degree + 1) * (degree + 1)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn base_streams(position: [i32; 3]) -> Vec<Vec<u8>> {
        let mut positions = Vec::with_capacity(9);
        for component in position {
            let bytes = component.to_le_bytes();
            positions.extend_from_slice(&bytes[..3]);
        }
        vec![
            positions,
            vec![255],
            vec![128; 3],
            vec![160; 3],
            (3u32 << 30).to_le_bytes().to_vec(),
        ]
    }

    fn extension_record(extension_type: u32, payload: &[u8]) -> Vec<u8> {
        let mut record = Vec::with_capacity(8 + payload.len());
        record.extend_from_slice(&extension_type.to_le_bytes());
        record.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        record.extend_from_slice(payload);
        record
    }

    fn with_header_zone(mut bytes: Vec<u8>, flags: u8, header_zone: &[u8]) -> Vec<u8> {
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            HEADER_SIZE as u32
        );
        bytes[14] = flags;
        bytes[16..20].copy_from_slice(
            &u32::try_from(HEADER_SIZE + header_zone.len())
                .unwrap()
                .to_le_bytes(),
        );
        bytes.splice(HEADER_SIZE..HEADER_SIZE, header_zone.iter().copied());
        bytes
    }

    fn make_spz_v4(
        num_points: u32,
        sh_degree: u8,
        coordinate_system: Option<u32>,
        streams: Vec<Vec<u8>>,
    ) -> Vec<u8> {
        let compressed = streams
            .iter()
            .map(|stream| zstd::bulk::compress(stream, 1).unwrap())
            .collect::<Vec<_>>();
        let mut extensions = Vec::new();
        if let Some(coordinate_system) = coordinate_system {
            extensions = extension_record(
                EXT_ADOBE_COORDINATE_SYSTEM,
                &coordinate_system.to_le_bytes(),
            );
        }
        let toc_offset = HEADER_SIZE + extensions.len();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&NGSP_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&SPZ_VERSION_V4.to_le_bytes());
        bytes.extend_from_slice(&num_points.to_le_bytes());
        bytes.push(sh_degree);
        bytes.push(0); // fractional bits
        bytes.push(if coordinate_system.is_some() {
            FLAG_HAS_EXTENSIONS
        } else {
            0
        });
        bytes.push(u8::try_from(streams.len()).unwrap());
        bytes.extend_from_slice(&(toc_offset as u32).to_le_bytes());
        bytes.extend_from_slice(&[0; 12]);
        bytes.extend_from_slice(&extensions);
        for (encoded, decoded) in compressed.iter().zip(&streams) {
            bytes.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&(decoded.len() as u64).to_le_bytes());
        }
        for encoded in compressed {
            bytes.extend_from_slice(&encoded);
        }
        bytes
    }

    fn minimal_spz_v4() -> Vec<u8> {
        make_spz_v4(1, 0, None, base_streams([0; 3]))
    }

    fn assert_approx_eq(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 2.0e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn test_limits() -> SpzDecodeLimits {
        SpzDecodeLimits {
            max_encoded_source_bytes: 1024 * 1024,
            max_decoded_stream_bytes: 1024 * 1024,
            max_total_decoded_bytes: 1024 * 1024,
        }
    }

    #[test]
    fn fixed24_sign_extends() {
        assert_eq!(decode_fixed24(&[0xff, 0xff, 0xff]).unwrap(), -1.0);
        assert_eq!(decode_fixed24(&[0x00, 0x00, 0x80]).unwrap(), -8_388_608.0);
        assert_eq!(decode_fixed24(&[0xff, 0xff, 0x7f]).unwrap(), 8_388_607.0);
    }

    #[test]
    fn rub_to_rdf_flips_expected_axes() {
        let converter = CoordinateConverter::from_to(COORD_RUB, COORD_RDF).unwrap();
        assert_eq!(converter.flip_p, [1.0, -1.0, -1.0]);
        assert_eq!(converter.flip_q, [1.0, -1.0, -1.0]);
        assert_eq!(converter.flip_sh[0..3], [-1.0, -1.0, 1.0]);
    }

    #[test]
    fn rub_to_rbd_matches_adobe_cross_family_oracle() {
        let converter = CoordinateConverter::from_to(COORD_RUB, 14).unwrap();

        let mut position = [1.0, 2.0, 3.0];
        converter.convert_position(&mut position);
        assert_eq!(position, [1.0, 3.0, -2.0]);

        let mut quaternion_xyzw = [0.0, 0.0, 0.0, 1.0];
        converter.convert_quaternion_xyzw(&mut quaternion_xyzw);
        assert_approx_eq(quaternion_xyzw[0], SQRT_1_2);
        assert_approx_eq(quaternion_xyzw[1], 0.0);
        assert_approx_eq(quaternion_xyzw[2], 0.0);
        assert_approx_eq(quaternion_xyzw[3], SQRT_1_2);

        let mut sh = [[0.0; 3]; 16];
        sh[1][0] = 1.0;
        sh[2][0] = 2.0;
        sh[3][0] = 3.0;
        converter.convert_sh(&mut sh, 1);
        assert_eq!([sh[1][0], sh[2][0], sh[3][0]], [-2.0, 1.0, 3.0]);
    }

    #[test]
    fn all_adobe_coordinate_systems_round_trip_runtime_data() {
        for coordinate_system in 1..=16 {
            let to_rdf = CoordinateConverter::from_to(coordinate_system, COORD_RDF).unwrap();
            let from_rdf = CoordinateConverter::from_to(COORD_RDF, coordinate_system).unwrap();

            let expected_position = [1.25, -2.5, 3.75];
            let mut position = expected_position;
            to_rdf.convert_position(&mut position);
            from_rdf.convert_position(&mut position);
            for (actual, expected) in position.into_iter().zip(expected_position) {
                assert_approx_eq(actual, expected);
            }

            let expected_quaternion = [0.1, -0.2, 0.3, 0.9];
            let mut quaternion = expected_quaternion;
            to_rdf.convert_quaternion_xyzw(&mut quaternion);
            from_rdf.convert_quaternion_xyzw(&mut quaternion);
            for (actual, expected) in quaternion.into_iter().zip(expected_quaternion) {
                assert_approx_eq(actual, expected);
            }

            let mut expected_sh = [[0.0; 3]; 16];
            for (coefficient, value) in expected_sh.iter_mut().zip(0..) {
                coefficient[0] = value as f32 * 0.03125 - 0.2;
                coefficient[1] = value as f32 * -0.015625 + 0.1;
                coefficient[2] = value as f32 * 0.0078125;
            }
            let mut sh = expected_sh;
            to_rdf.convert_sh(&mut sh, MAX_SH_DEGREE);
            from_rdf.convert_sh(&mut sh, MAX_SH_DEGREE);
            for (actual, expected) in sh
                .into_iter()
                .flatten()
                .zip(expected_sh.into_iter().flatten())
            {
                assert_approx_eq(actual, expected);
            }
        }
    }

    #[test]
    fn loads_minimal_v4_through_seekable_stream() {
        let asset = load_gaussian_spz(Cursor::new(minimal_spz_v4())).unwrap();
        assert_eq!(asset.num_points(), 1);
        assert_eq!(asset.sh_degree(), 0);
    }

    #[test]
    fn loads_degree_four_and_truncates_to_runtime_degree_three() {
        let mut streams = base_streams([0; 3]);
        streams.push((0..72).map(|value| 128 + value).collect());
        let asset = load_gaussian_spz(Cursor::new(make_spz_v4(1, 4, None, streams))).unwrap();

        assert_eq!(asset.num_points(), 1);
        assert_eq!(asset.sh_degree(), MAX_SH_DEGREE);
        let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
            panic!("SPZ should decode into MythPackedV1");
        };
        assert_eq!(page.sh_table().degree(), MAX_SH_DEGREE);
        assert_eq!(
            page.sh_table().words_per_record() as usize,
            sh_words_per_record(MAX_SH_DEGREE).unwrap()
        );
    }

    #[test]
    fn v4_extension_metadata_contract_is_fail_closed() {
        fn loaded_position_contract(
            bytes: Vec<u8>,
            options: SpzLoadOptions,
        ) -> ([f32; 3], GaussianSourceBasis, [f32; 3]) {
            let asset = load_gaussian_spz_with_options(Cursor::new(bytes), options).unwrap();
            let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
                panic!("SPZ should decode into MythPackedV1");
            };
            let source_position = page.splats()[0].position();
            let basis = asset.source_basis();
            let render_local_position = basis
                .transform_point3(Vec3::from_array(source_position))
                .to_array();
            (source_position, basis, render_local_position)
        }

        let source = || make_spz_v4(1, 0, None, base_streams([1, 2, 3]));
        let official = loaded_position_contract(source(), SpzLoadOptions::default());
        assert_eq!(official.0, [1.0, -2.0, -3.0]);
        assert_eq!(official.1, GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL);
        assert_eq!(official.2, [1.0, 2.0, 3.0]);

        let raw_rdf = loaded_position_contract(
            source(),
            SpzLoadOptions {
                untagged_source_frame: SpzUntaggedSourceFrame::SplatTransformRawRdf,
            },
        );
        assert_ne!((raw_rdf.0, raw_rdf.1), (official.0, official.1));
        assert_eq!(raw_rdf.0, [1.0, 2.0, 3.0]);
        assert_eq!(raw_rdf.1, GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL);
        assert_eq!(raw_rdf.2, [1.0, -2.0, -3.0]);

        assert_eq!(
            loaded_position_contract(
                make_spz_v4(1, 0, Some(0), base_streams([1, 2, 3])),
                SpzLoadOptions::default(),
            )
            .0,
            [1.0, -2.0, -3.0]
        );

        let mut known_after_unknown = extension_record(0x1234_0001, &[1, 2, 3]);
        known_after_unknown.extend(extension_record(
            EXT_ADOBE_COORDINATE_SYSTEM,
            &14u32.to_le_bytes(),
        ));
        let tagged_bytes = || with_header_zone(source(), FLAG_HAS_EXTENSIONS, &known_after_unknown);
        let tagged_official = loaded_position_contract(tagged_bytes(), SpzLoadOptions::default());
        let tagged_raw = loaded_position_contract(
            tagged_bytes(),
            SpzLoadOptions {
                untagged_source_frame: SpzUntaggedSourceFrame::SplatTransformRawRdf,
            },
        );
        assert_eq!(tagged_official, tagged_raw);
        assert_eq!(tagged_official.0, [1.0, 3.0, -2.0]);
        assert_eq!(tagged_official.2, [1.0, -3.0, 2.0]);

        let mut unknown_flags = source();
        unknown_flags[14] = 0x4;

        let unflagged_header_zone =
            with_header_zone(source(), 0, &extension_record(0x1234_0001, &[]));
        let invalid_coordinate = with_header_zone(
            source(),
            FLAG_HAS_EXTENSIONS,
            &extension_record(EXT_ADOBE_COORDINATE_SYSTEM, &17u32.to_le_bytes()),
        );
        let mut duplicate_coordinate =
            extension_record(EXT_ADOBE_COORDINATE_SYSTEM, &COORD_RUB.to_le_bytes());
        duplicate_coordinate.extend(extension_record(
            EXT_ADOBE_COORDINATE_SYSTEM,
            &COORD_RDF.to_le_bytes(),
        ));
        let duplicate_coordinate =
            with_header_zone(source(), FLAG_HAS_EXTENSIONS, &duplicate_coordinate);
        let wrong_coordinate_size = with_header_zone(
            source(),
            FLAG_HAS_EXTENSIONS,
            &extension_record(EXT_ADOBE_COORDINATE_SYSTEM, &[1, 0, 0]),
        );
        let truncated_record_header = with_header_zone(source(), FLAG_HAS_EXTENSIONS, &[0; 7]);
        let mut overlong_payload = Vec::new();
        overlong_payload.extend_from_slice(&0x1234_0001u32.to_le_bytes());
        overlong_payload.extend_from_slice(&1u32.to_le_bytes());
        let overlong_payload = with_header_zone(source(), FLAG_HAS_EXTENSIONS, &overlong_payload);
        let excessive_extension_records = with_header_zone(
            source(),
            FLAG_HAS_EXTENSIONS,
            &vec![0; (MAX_SPZ_EXTENSION_RECORDS as usize + 1) * 8],
        );

        let corrupt_cases = [
            ("unknown header flags", unknown_flags, "header flag bits"),
            (
                "unflagged header zone",
                unflagged_header_zone,
                "without extensions must place the TOC at byte 32",
            ),
            (
                "out-of-range coordinate system",
                invalid_coordinate,
                "value 17 is invalid",
            ),
            (
                "duplicate coordinate system",
                duplicate_coordinate,
                "duplicate Adobe coordinate-system extensions",
            ),
            (
                "wrong coordinate payload size",
                wrong_coordinate_size,
                "must be 4 bytes",
            ),
            (
                "truncated extension record header",
                truncated_record_header,
                "truncated SPZ extension record header",
            ),
            (
                "extension payload crosses the TOC",
                overlong_payload,
                "extension payload extends into the TOC",
            ),
            (
                "excessive extension record count",
                excessive_extension_records,
                "more than 4096 extension records",
            ),
        ];

        for (case, bytes, expected) in corrupt_cases {
            let error = load_gaussian_spz(Cursor::new(bytes))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(expected),
                "{case}: expected error containing {expected:?}, got {error:?}"
            );
        }
    }

    #[test]
    fn loads_official_empty_v4_with_no_streams() {
        let asset = load_gaussian_spz(Cursor::new(make_spz_v4(0, 4, None, Vec::new()))).unwrap();
        assert_eq!(asset.num_points(), 0);
        assert!(asset.pages().is_empty());
        assert_eq!(asset.aabb_min(), Vec3::ZERO);
        assert_eq!(asset.aabb_max(), Vec3::ZERO);
    }

    #[test]
    fn encoded_source_budget_is_checked_before_parsing() {
        let bytes = minimal_spz_v4();
        let limits = SpzDecodeLimits {
            max_encoded_source_bytes: bytes.len() as u64 - 1,
            ..test_limits()
        };
        let error = load_gaussian_spz_with_limits(
            &mut Cursor::new(bytes),
            SpzLoadOptions::default(),
            limits,
        )
        .unwrap_err();
        assert!(error.to_string().contains("encoded bytes"));
    }

    #[test]
    fn header_decoded_stream_budget_is_checked_before_decompression() {
        let mut bytes = minimal_spz_v4();
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        let limits = SpzDecodeLimits {
            max_decoded_stream_bytes: 17,
            ..test_limits()
        };
        let error = load_gaussian_spz_with_limits(
            &mut Cursor::new(bytes),
            SpzLoadOptions::default(),
            limits,
        )
        .unwrap_err();
        assert!(error.to_string().contains("header stream 0"));
        assert!(error.to_string().contains("per-stream limit"));
    }

    #[test]
    fn toc_uncompressed_size_is_validated_before_decompression() {
        let mut bytes = minimal_spz_v4();
        let first_uncompressed_size = HEADER_SIZE + 8;
        bytes[first_uncompressed_size..first_uncompressed_size + 8]
            .copy_from_slice(&10u64.to_le_bytes());
        let error = load_gaussian_spz(Cursor::new(bytes)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("stream 0 has uncompressed size 10, expected 9")
        );
    }

    #[test]
    fn decoded_stream_total_uses_checked_aggregation() {
        let limits = SpzDecodeLimits {
            max_decoded_stream_bytes: u64::MAX,
            max_total_decoded_bytes: u64::MAX,
            ..test_limits()
        };
        let error = validate_decoded_stream_sizes("TOC", &[u64::MAX, 1], limits).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("total overflow")
                || message.contains("does not fit this platform's address space")
        );
    }

    #[test]
    fn decoded_stream_total_budget_is_enforced() {
        let limits = SpzDecodeLimits {
            max_decoded_stream_bytes: 10,
            max_total_decoded_bytes: 10,
            ..test_limits()
        };
        let error = validate_decoded_stream_sizes("TOC", &[6, 6], limits).unwrap_err();
        assert!(error.to_string().contains("12 total bytes"));
    }

    #[test]
    fn rejects_sh_degree_above_spz_v4_support() {
        let mut bytes = minimal_spz_v4();
        bytes[12] = (SPZ_MAX_SH_DEGREE + 1) as u8;
        let error = load_gaussian_spz(Cursor::new(bytes)).unwrap_err();
        assert!(error.to_string().contains("unsupported SPZ SH degree 5"));
        assert!(error.to_string().contains("degrees 0..=4"));
    }

    #[test]
    #[ignore = "set MYTH_SPZ_TEST_ASSET to a local .spz file to run"]
    fn loads_external_spz_asset() {
        let path = std::env::var("MYTH_SPZ_TEST_ASSET").expect("MYTH_SPZ_TEST_ASSET must be set");
        let file = std::fs::File::open(&path).unwrap();
        let asset = load_gaussian_spz(file).unwrap();
        assert!(asset.num_points() > 0);
        assert_eq!(
            asset
                .pages()
                .iter()
                .map(GaussianPage::point_count)
                .sum::<usize>(),
            asset.num_points()
        );
        assert!(asset.aabb_min().cmple(asset.aabb_max()).all());
        assert!(
            asset
                .pages()
                .iter()
                .all(|page| matches!(page.encoding(), GaussianPageEncoding::MythPackedV1(_)))
        );
    }
}
