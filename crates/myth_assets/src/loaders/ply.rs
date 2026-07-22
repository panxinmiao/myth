//! PLY loader for 3D Gaussian Splatting point clouds.
//!
//! Parses the binary PLY format exported by standard 3DGS training pipelines
//! (e.g. the original "3D Gaussian Splatting" by Kerbl et al.) and produces
//! a paged [`GaussianAsset`] using the compact Myth-owned runtime encoding.
//!
//! # Supported Properties
//!
//! | PLY property      | Interpretation |
//! |--------------------|---------------|
//! | `x`, `y`, `z`     | Position      |
//! | `nx`, `ny`, `nz`  | Normals (skipped) |
//! | `f_dc_0..2`       | SH degree-0 (base colour) |
//! | `f_rest_*`         | Higher-order SH coefficients |
//! | `opacity`          | Raw opacity (sigmoid-activated on load) |
//! | `scale_0..2`       | Log-space scale (exponentiated on load) |
//! | `rot_0..3`         | Quaternion rotation |

use std::io::{BufRead, BufReader, Read, Seek};
use std::sync::Arc;

use glam::Vec3;
use half::f16;
use myth_core::{AssetError, Error, Result};
use myth_resources::gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAppearanceEncoding, GaussianAsset, GaussianAssetSettings,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis, MAX_SH_DEGREE, sh_words_per_record,
};

// ─── PLY Header Parsing ────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    BinaryLittleEndian,
    BinaryBigEndian,
}

struct PlyHeader {
    format: PlyFormat,
    vertex_count: usize,
    /// Number of SH coefficients per channel (including DC).
    num_sh_coeffs: usize,
    /// Byte size of a single vertex element in the binary stream.
    vertex_byte_size: usize,
    property_offsets: PropertyOffsets,
}

/// Byte offsets of known properties within a single vertex element.
struct PropertyOffsets {
    position: [usize; 3],
    opacity: usize,
    scale: [usize; 3],
    rotation: [usize; 4],
    f_dc: [usize; 3],
    /// Channel-first higher-order SH offsets, indexed by the numeric suffix
    /// in `f_rest_0..M-1` rather than by their declaration order.
    f_rest: Vec<usize>,
}

const MAX_PLY_HEADER_BYTES: usize = 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_PLY_SOURCE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_PLY_SOURCE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyScalarType {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl PlyScalarType {
    fn parse(type_name: &str) -> Option<Self> {
        match type_name {
            "char" | "int8" => Some(Self::Int8),
            "uchar" | "uint8" => Some(Self::Uint8),
            "short" | "int16" => Some(Self::Int16),
            "ushort" | "uint16" => Some(Self::Uint16),
            "int" | "int32" => Some(Self::Int32),
            "uint" | "uint32" => Some(Self::Uint32),
            "float" | "float32" => Some(Self::Float32),
            "double" | "float64" => Some(Self::Float64),
            _ => None,
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

struct PlyProperty {
    name: String,
    scalar_type: PlyScalarType,
    offset: usize,
}

fn read_header_line<R: BufRead>(
    reader: &mut R,
    line: &mut String,
    header_bytes: &mut usize,
) -> Result<bool> {
    line.clear();
    let remaining = MAX_PLY_HEADER_BYTES.saturating_sub(*header_bytes);
    // Limit the read itself, rather than checking only afterwards, so a
    // malformed header containing an unterminated giant line cannot make the
    // temporary String grow without bound.
    let mut limited = (&mut *reader).take((remaining as u64).saturating_add(1));
    let bytes_read = limited
        .read_line(line)
        .map_err(|e| Error::Asset(AssetError::Io(e)))?;
    if bytes_read == 0 {
        return Ok(false);
    }
    *header_bytes = header_bytes
        .checked_add(bytes_read)
        .ok_or_else(|| Error::Asset(AssetError::Format("PLY header size overflow".into())))?;
    if *header_bytes > MAX_PLY_HEADER_BYTES {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY header exceeds the {MAX_PLY_HEADER_BYTES}-byte limit"
        ))));
    }
    Ok(true)
}

fn parse_header<R: BufRead>(reader: &mut R) -> Result<PlyHeader> {
    let mut line = String::new();
    let mut header_bytes = 0usize;
    if !read_header_line(reader, &mut line, &mut header_bytes)? || line.trim() != "ply" {
        return Err(Error::Asset(AssetError::Format("not a PLY file".into())));
    }

    let mut format = None;
    let mut vertex_count = 0usize;
    let mut saw_vertex_element = false;
    let mut in_vertex_element = false;
    let mut properties = Vec::<PlyProperty>::new();
    let mut current_offset = 0usize;

    loop {
        if !read_header_line(reader, &mut line, &mut header_bytes)? {
            return Err(Error::Asset(AssetError::Format(
                "PLY header ended before end_header".into(),
            )));
        }
        let trimmed = line.trim();

        if trimmed == "end_header" {
            break;
        }

        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }

        match parts[0] {
            "format" => {
                format = match parts.get(1) {
                    Some(&"binary_little_endian") => Some(PlyFormat::BinaryLittleEndian),
                    Some(&"binary_big_endian") => Some(PlyFormat::BinaryBigEndian),
                    _ => {
                        return Err(Error::Asset(AssetError::Format(
                            "only binary PLY formats are supported".into(),
                        )));
                    }
                };
            }
            "element" if parts.get(1) == Some(&"vertex") => {
                if saw_vertex_element {
                    return Err(Error::Asset(AssetError::Format(
                        "PLY contains more than one vertex element".into(),
                    )));
                }
                vertex_count = parts
                    .get(2)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Error::Asset(AssetError::Format("bad vertex count".into())))?;
                saw_vertex_element = true;
                in_vertex_element = true;
                current_offset = 0;
            }
            "element" => {
                let element_name = parts.get(1).ok_or_else(|| {
                    Error::Asset(AssetError::Format(
                        "malformed PLY element declaration".into(),
                    ))
                })?;
                if !saw_vertex_element {
                    return Err(Error::Asset(AssetError::Format(format!(
                        "PLY element '{element_name}' precedes the vertex element; pre-vertex payload is not supported"
                    ))));
                }
                in_vertex_element = false;
            }
            "property" if in_vertex_element => {
                if parts.len() != 3 {
                    return Err(Error::Asset(AssetError::Format(
                        "malformed PLY vertex property declaration".into(),
                    )));
                }
                let type_name = parts[1];
                let prop_name = parts[2];
                let scalar_type = PlyScalarType::parse(type_name).ok_or_else(|| {
                    Error::Asset(AssetError::Format(format!(
                        "unsupported PLY scalar type '{type_name}' for vertex property '{prop_name}'"
                    )))
                })?;
                if properties.iter().any(|property| property.name == prop_name) {
                    return Err(Error::Asset(AssetError::Format(format!(
                        "duplicate PLY vertex property: {prop_name}"
                    ))));
                }
                properties.push(PlyProperty {
                    name: prop_name.to_owned(),
                    scalar_type,
                    offset: current_offset,
                });
                current_offset = current_offset
                    .checked_add(scalar_type.byte_size())
                    .ok_or_else(|| {
                        Error::Asset(AssetError::Format(
                            "PLY vertex stride exceeds the platform limit".into(),
                        ))
                    })?;
            }
            _ => {}
        }
    }

    let format =
        format.ok_or_else(|| Error::Asset(AssetError::Format("missing format line".into())))?;

    let vertex_byte_size = current_offset;

    let required_float32 = |name: &str| -> Result<usize> {
        let property = properties
            .iter()
            .find(|property| property.name == name)
            .ok_or_else(|| Error::Asset(AssetError::Format(format!("missing property: {name}"))))?;
        if property.scalar_type != PlyScalarType::Float32 {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY property '{name}' must be float32"
            ))));
        }
        Ok(property.offset)
    };

    let position = [
        required_float32("x")?,
        required_float32("y")?,
        required_float32("z")?,
    ];
    let opacity = required_float32("opacity")?;
    let scale = [
        required_float32("scale_0")?,
        required_float32("scale_1")?,
        required_float32("scale_2")?,
    ];
    let rotation = [
        required_float32("rot_0")?,
        required_float32("rot_1")?,
        required_float32("rot_2")?,
        required_float32("rot_3")?,
    ];
    let f_dc = [
        required_float32("f_dc_0")?,
        required_float32("f_dc_1")?,
        required_float32("f_dc_2")?,
    ];

    // Resolve the higher-order coefficients by numeric suffix. Property order
    // is legal to vary, but the declared names must describe exactly one
    // contiguous `f_rest_0..M-1` sequence.
    let mut f_rest_properties = Vec::new();
    for property in properties
        .iter()
        .filter(|property| property.name.starts_with("f_rest_"))
    {
        let suffix = &property.name["f_rest_".len()..];
        let index = suffix.parse::<usize>().map_err(|_| {
            Error::Asset(AssetError::Format(format!(
                "invalid PLY SH property name: {}",
                property.name
            )))
        })?;
        if property.name != format!("f_rest_{index}") {
            return Err(Error::Asset(AssetError::Format(format!(
                "invalid PLY SH property name: {}",
                property.name
            ))));
        }
        if property.scalar_type != PlyScalarType::Float32 {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY property '{}' must be float32",
                property.name
            ))));
        }
        f_rest_properties.push((index, property.offset));
    }
    f_rest_properties.sort_unstable_by_key(|(index, _)| *index);
    for (expected, (actual, _)) in f_rest_properties.iter().enumerate() {
        if *actual != expected {
            return Err(Error::Asset(AssetError::Format(format!(
                "PLY SH properties must be the contiguous sequence f_rest_0..M-1; expected f_rest_{expected}, found f_rest_{actual}"
            ))));
        }
    }
    let f_rest: Vec<usize> = f_rest_properties
        .into_iter()
        .map(|(_, offset)| offset)
        .collect();
    let num_rest = f_rest.len();
    if !num_rest.is_multiple_of(3) {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY has {num_rest} f_rest properties, which is not divisible by the three color channels"
        ))));
    }
    let num_sh_per_channel = 1 + num_rest / 3;

    Ok(PlyHeader {
        format,
        vertex_count,
        num_sh_coeffs: num_sh_per_channel,
        vertex_byte_size,
        property_offsets: PropertyOffsets {
            position,
            opacity,
            scale,
            rotation,
            f_dc,
            f_rest,
        },
    })
}

// ─── Math Utilities ────────────────────────────────────────────────────────

/// Numerically stable sigmoid activation.
#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Packs two `f32` values into a single `u32` via `f16` conversion.
#[cfg(test)]
#[inline]
pub(crate) fn pack2x16float(a: f32, b: f32) -> u32 {
    let lo = f16::from_f32(a).to_bits();
    let hi = f16::from_f32(b).to_bits();
    u32::from(lo) | (u32::from(hi) << 16)
}

// ─── PLY Loader ────────────────────────────────────────────────────────────

/// Loads a 3DGS `.ply` file into a paged [`GaussianAsset`].
///
/// # Errors
///
/// Returns an error if the file is not a valid binary PLY, or if required
/// vertex properties are missing.
pub fn load_gaussian_ply<R: Read + Seek>(reader: R) -> Result<GaussianAsset> {
    let mut buf = BufReader::new(reader);
    let header = parse_header(&mut buf)?;

    if header.format == PlyFormat::BinaryBigEndian {
        return Err(Error::Asset(AssetError::Format(
            "big-endian PLY is not supported yet".into(),
        )));
    }

    let sh_degree = sh_degree_from_coeffs(header.num_sh_coeffs)?;
    let sh_words_per_record = sh_words_per_record(sh_degree).map_err(invalid_gaussian_data)?;

    let vertex_count = header.vertex_count;
    u32::try_from(vertex_count).map_err(|_| {
        Error::Asset(AssetError::InvalidData(
            "PLY point count exceeds the u32 Gaussian runtime ABI".into(),
        ))
    })?;
    let offsets = &header.property_offsets;
    let stride = header.vertex_byte_size;
    let num_sh_coeffs = header.num_sh_coeffs;

    // Keep only one source vertex plus one output page live at a time. This
    // avoids retaining the complete N × source-stride buffer alongside the
    // final compact asset.
    let mut vertex = vec![0u8; stride];
    let mut pages = Vec::with_capacity(vertex_count.div_ceil(DEFAULT_GAUSSIAN_PAGE_SPLATS));

    for page_start in (0..vertex_count).step_by(DEFAULT_GAUSSIAN_PAGE_SPLATS) {
        let page_count = (vertex_count - page_start).min(DEFAULT_GAUSSIAN_PAGE_SPLATS);
        let mut splats = Vec::with_capacity(page_count);
        let mut sh_words = Vec::with_capacity(page_count * sh_words_per_record);
        let mut page_aabb_min = Vec3::splat(f32::INFINITY);
        let mut page_aabb_max = Vec3::splat(f32::NEG_INFINITY);

        for _ in 0..page_count {
            buf.read_exact(&mut vertex)
                .map_err(|e| Error::Asset(AssetError::Io(e)))?;

            // Position
            let x = read_f32(&vertex, offsets.position[0])?;
            let y = read_f32(&vertex, offsets.position[1])?;
            let z = read_f32(&vertex, offsets.position[2])?;
            let position = [x, y, z];
            let pos = Vec3::from_array(position);
            page_aabb_min = page_aabb_min.min(pos);
            page_aabb_max = page_aabb_max.max(pos);

            // Opacity is stored in logit space and scale in log space.
            let opacity = sigmoid(read_f32(&vertex, offsets.opacity)?);
            let scale = [
                read_f32(&vertex, offsets.scale[0])?.exp(),
                read_f32(&vertex, offsets.scale[1])?.exp(),
                read_f32(&vertex, offsets.scale[2])?.exp(),
            ];

            // PLY stores quaternion components as (w, x, y, z). Normalize
            // explicitly before handing them to the compact geometry encoder.
            let raw_quaternion = [
                read_f32(&vertex, offsets.rotation[0])?,
                read_f32(&vertex, offsets.rotation[1])?,
                read_f32(&vertex, offsets.rotation[2])?,
                read_f32(&vertex, offsets.rotation[3])?,
            ];
            let length_sq = raw_quaternion
                .iter()
                .map(|component| component * component)
                .sum::<f32>();
            let quaternion = if length_sq.is_finite() && length_sq > 1e-20 {
                let inv_length = length_sq.sqrt().recip();
                raw_quaternion.map(|component| component * inv_length)
            } else {
                raw_quaternion
            };

            splats.push(
                GaussianPackedV1Splat::try_from_components(position, quaternion, scale, opacity)
                    .map_err(invalid_gaussian_data)?,
            );

            // SH coefficients are packed in the legacy 24-word scratch record,
            // then only the degree-dependent prefix is retained in the page.
            let mut sh_data = [0u32; 24];
            let mut sh_flat = [[0.0f32; 3]; 16];
            sh_flat[0] = [
                read_f32(&vertex, offsets.f_dc[0])?,
                read_f32(&vertex, offsets.f_dc[1])?,
                read_f32(&vertex, offsets.f_dc[2])?,
            ];

            // Higher-order coefficients are channel-first in standard 3DGS
            // PLY files: all R values, then all G values, then all B values.
            let coeffs_per_channel = num_sh_coeffs - 1;
            for (c_idx, coefficient) in sh_flat[1..].iter_mut().take(coeffs_per_channel).enumerate()
            {
                for (channel, value) in coefficient.iter_mut().enumerate() {
                    let offset = offsets.f_rest[channel * coeffs_per_channel + c_idx];
                    *value = read_f32(&vertex, offset)?;
                }
            }

            for (coefficient_index, coefficient) in sh_flat.iter().take(num_sh_coeffs).enumerate() {
                for (channel, value) in coefficient.iter().copied().enumerate() {
                    let half_index = coefficient_index * 3 + channel;
                    let word_index = half_index / 2;
                    let half_shift = (half_index % 2) * 16;
                    sh_data[word_index] |= u32::from(f16::from_f32(value).to_bits()) << half_shift;
                }
            }
            sh_words.extend_from_slice(&sh_data[..sh_words_per_record]);
        }

        let sh_table =
            Arc::new(GaussianShTable::new(sh_degree, sh_words).map_err(invalid_gaussian_data)?);
        let encoding = GaussianPageEncoding::MythPackedV1(
            GaussianPackedV1Page::new(splats, sh_table, None).map_err(invalid_gaussian_data)?,
        );
        let page_id = u32::try_from(pages.len()).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY produces more pages than the u32 runtime ABI can address".into(),
            ))
        })?;
        let point_offset = u64::try_from(page_start).map_err(|_| {
            Error::Asset(AssetError::InvalidData(
                "PLY point offset exceeds the u64 runtime ABI".into(),
            ))
        })?;
        pages.push(
            GaussianPage::new(
                GaussianPageId::new(page_id),
                point_offset,
                page_aabb_min,
                page_aabb_max,
                0,
                encoding,
            )
            .map_err(invalid_gaussian_data)?,
        );
    }

    GaussianAsset::new(
        pages,
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL,
        GaussianAssetSettings {
            mip_splatting: false,
            kernel_size: 0.3,
            appearance_encoding: GaussianAppearanceEncoding::Gamma22,
        },
    )
    .map_err(invalid_gaussian_data)
}

/// Derives the SH degree from the total number of coefficients per channel.
fn sh_degree_from_coeffs(n: usize) -> Result<u32> {
    let coefficient_side = (n as f64).sqrt() as usize;
    if coefficient_side == 0 || coefficient_side.checked_mul(coefficient_side) != Some(n) {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY has {n} SH coefficients per channel; expected a non-zero perfect square"
        ))));
    }

    let degree = u32::try_from(coefficient_side - 1).map_err(|_| {
        Error::Asset(AssetError::Format(
            "PLY SH degree exceeds the u32 runtime ABI".into(),
        ))
    })?;
    if degree > MAX_SH_DEGREE {
        return Err(Error::Asset(AssetError::Format(format!(
            "PLY SH degree {degree} exceeds maximum supported degree {MAX_SH_DEGREE}"
        ))));
    }
    Ok(degree)
}

#[inline]
fn read_f32(bytes: &[u8], offset: usize) -> Result<f32> {
    let end = offset.checked_add(4).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "PLY vertex property offset overflow".into(),
        ))
    })?;
    let encoded = bytes.get(offset..end).ok_or_else(|| {
        Error::Asset(AssetError::InvalidData(
            "PLY vertex property lies outside the declared vertex stride".into(),
        ))
    })?;
    let mut value = [0u8; 4];
    value.copy_from_slice(encoded);
    Ok(f32::from_le_bytes(value))
}

fn invalid_gaussian_data(error: impl std::fmt::Display) -> Error {
    Error::Asset(AssetError::InvalidData(error.to_string()))
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::io::Cursor;

    use super::*;

    fn ply_header(vertex_count: usize, rest_property_count: usize) -> Vec<u8> {
        let mut header = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {vertex_count}\n\
             property float x\nproperty float y\nproperty float z\n\
             property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        );
        for index in 0..rest_property_count {
            let _ = writeln!(header, "property float f_rest_{index}");
        }
        header.push_str(
            "property float opacity\n\
             property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
             property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
             end_header\n",
        );
        header.into_bytes()
    }

    fn degree_zero_ply(vertex_count: usize) -> Vec<u8> {
        let mut bytes = ply_header(vertex_count, 0);
        for index in 0..vertex_count {
            for value in [
                index as f32,
                -2.0,
                3.0,
                1.0,
                2.0,
                3.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2.0,
                0.0,
                0.0,
                0.0,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    fn one_vertex_float_ply(properties: &[(&str, f32)]) -> Vec<u8> {
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
        for (name, _) in properties {
            let _ = writeln!(header, "property float {name}");
        }
        header.push_str("end_header\n");
        let mut bytes = header.into_bytes();
        for (_, value) in properties {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn zero_vertex_typed_ply(properties: &[(&str, &str)]) -> Vec<u8> {
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 0\n");
        for (scalar_type, name) in properties {
            let _ = writeln!(header, "property {scalar_type} {name}");
        }
        header.push_str("end_header\n");
        header.into_bytes()
    }

    fn required_typed_properties() -> Vec<(&'static str, &'static str)> {
        vec![
            ("float", "x"),
            ("float", "y"),
            ("float", "z"),
            ("float", "f_dc_0"),
            ("float", "f_dc_1"),
            ("float", "f_dc_2"),
            ("float", "opacity"),
            ("float", "scale_0"),
            ("float", "scale_1"),
            ("float", "scale_2"),
            ("float", "rot_0"),
            ("float", "rot_1"),
            ("float", "rot_2"),
            ("float", "rot_3"),
        ]
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(100.0) > 0.999);
        assert!(sigmoid(-100.0) < 0.001);
    }

    #[test]
    fn test_sh_degree() {
        assert_eq!(sh_degree_from_coeffs(1).unwrap(), 0);
        assert_eq!(sh_degree_from_coeffs(4).unwrap(), 1);
        assert_eq!(sh_degree_from_coeffs(9).unwrap(), 2);
        assert_eq!(sh_degree_from_coeffs(16).unwrap(), 3);
        assert!(sh_degree_from_coeffs(2).is_err());
        assert!(sh_degree_from_coeffs(25).is_err());
    }

    #[test]
    fn test_pack2x16float() {
        let packed = pack2x16float(1.0, -1.0);
        let lo = f16::from_bits((packed & 0xFFFF) as u16);
        let hi = f16::from_bits(((packed >> 16) & 0xFFFF) as u16);
        assert!((lo.to_f32() - 1.0).abs() < 0.01);
        assert!((hi.to_f32() + 1.0).abs() < 0.01);
    }

    #[test]
    fn empty_ply_has_zero_bounds() {
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(0))).unwrap();

        assert_eq!(asset.num_points(), 0);
        assert!(asset.pages().is_empty());
        assert_eq!(asset.aabb_min(), Vec3::ZERO);
        assert_eq!(asset.aabb_max(), Vec3::ZERO);
        assert_eq!(asset.center(), Vec3::ZERO);
    }

    #[test]
    fn degree_zero_ply_uses_compact_packed_page() {
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(1))).unwrap();

        assert_eq!(asset.num_points(), 1);
        assert_eq!(asset.sh_degree(), 0);
        assert_eq!(asset.pages().len(), 1);
        let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
            panic!("PLY did not produce MythPackedV1");
        };
        let expected = GaussianPackedV1Splat::try_from_components(
            [0.0, -2.0, 3.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            0.5,
        )
        .unwrap();
        assert_eq!(page.splats(), &[expected]);
        assert_eq!(page.sh_table().words_per_record(), 2);
        assert_eq!(page.sh_table().record_count(), 1);
        assert_eq!(
            page.sh_table().words(),
            &[
                pack2x16float(1.0, 2.0),
                u32::from(f16::from_f32(3.0).to_bits())
            ]
        );
        assert_eq!(asset.resident_source_bytes(), 32);
    }

    #[test]
    fn ply_is_split_into_default_sized_pages() {
        let vertex_count = DEFAULT_GAUSSIAN_PAGE_SPLATS + 1;
        let asset = load_gaussian_ply(Cursor::new(degree_zero_ply(vertex_count))).unwrap();

        assert_eq!(asset.pages().len(), 2);
        assert_eq!(asset.pages()[0].point_count(), DEFAULT_GAUSSIAN_PAGE_SPLATS);
        assert_eq!(asset.pages()[1].point_count(), 1);
        assert_eq!(
            asset.pages()[1].point_offset(),
            DEFAULT_GAUSSIAN_PAGE_SPLATS as u64
        );
        assert_eq!(asset.aabb_min(), Vec3::new(0.0, -2.0, 3.0));
        assert_eq!(
            asset.aabb_max(),
            Vec3::new((vertex_count - 1) as f32, -2.0, 3.0)
        );
    }

    #[test]
    fn rejects_sh_degree_above_three() {
        let bytes = ply_header(0, 3 * (25 - 1));
        assert!(load_gaussian_ply(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn rejects_eof_before_end_header() {
        let bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\n";
        assert!(load_gaussian_ply(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn rejects_oversized_header() {
        let mut bytes = b"ply\nformat binary_little_endian 1.0\n".to_vec();
        bytes.extend(std::iter::repeat_n(b' ', MAX_PLY_HEADER_BYTES));
        assert!(load_gaussian_ply(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn reordered_required_and_sh_properties_use_their_actual_offsets() {
        let properties = [
            ("f_rest_8", 18.0),
            ("rot_2", 0.0),
            ("y", -2.0),
            ("f_dc_1", 2.0),
            ("scale_2", 0.0),
            ("f_rest_1", 11.0),
            ("opacity", 0.0),
            ("rot_0", 1.0),
            ("f_rest_6", 16.0),
            ("x", 4.0),
            ("scale_0", 0.0),
            ("f_dc_0", 1.0),
            ("f_rest_3", 13.0),
            ("rot_3", 0.0),
            ("f_rest_0", 10.0),
            ("z", 7.0),
            ("scale_1", 0.0),
            ("f_rest_5", 15.0),
            ("f_dc_2", 3.0),
            ("f_rest_2", 12.0),
            ("rot_1", 0.0),
            ("f_rest_7", 17.0),
            ("f_rest_4", 14.0),
        ];
        let asset = load_gaussian_ply(Cursor::new(one_vertex_float_ply(&properties))).unwrap();

        assert_eq!(asset.sh_degree(), 1);
        let GaussianPageEncoding::MythPackedV1(page) = asset.pages()[0].encoding() else {
            panic!("PLY did not produce MythPackedV1");
        };
        let expected_splat = GaussianPackedV1Splat::try_from_components(
            [4.0, -2.0, 7.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            0.5,
        )
        .unwrap();
        assert_eq!(page.splats(), &[expected_splat]);

        // PLY higher-order SH is channel-first. Numeric property suffixes,
        // rather than declaration order, define the coefficient mapping.
        let coefficient_order = [
            1.0, 2.0, 3.0, 10.0, 13.0, 16.0, 11.0, 14.0, 17.0, 12.0, 15.0, 18.0,
        ];
        let expected_words: Vec<u32> = coefficient_order
            .chunks_exact(2)
            .map(|pair| pack2x16float(pair[0], pair[1]))
            .collect();
        assert_eq!(page.sh_table().words(), expected_words);
    }

    #[test]
    fn rejects_gapped_or_duplicate_sh_properties() {
        let mut gapped = required_typed_properties();
        gapped.extend([
            ("float", "f_rest_0"),
            ("float", "f_rest_2"),
            ("float", "f_rest_3"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&gapped))).is_err());

        let mut duplicate = required_typed_properties();
        duplicate.extend([
            ("float", "f_rest_0"),
            ("float", "f_rest_0"),
            ("float", "f_rest_1"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&duplicate))).is_err());
    }

    #[test]
    fn rejects_non_float_required_or_sh_properties() {
        let mut wrong_required = required_typed_properties();
        wrong_required[0] = ("double", "x");
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&wrong_required))).is_err());

        let mut wrong_sh = required_typed_properties();
        wrong_sh.extend([
            ("float", "f_rest_0"),
            ("int", "f_rest_1"),
            ("float", "f_rest_2"),
        ]);
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&wrong_sh))).is_err());
    }

    #[test]
    fn rejects_unknown_vertex_scalar_type() {
        let mut properties = required_typed_properties();
        properties.push(("half", "vendor_data"));
        assert!(load_gaussian_ply(Cursor::new(zero_vertex_typed_ply(&properties))).is_err());
    }

    #[test]
    fn rejects_payload_elements_before_vertex() {
        let mut bytes = String::from(
            "ply\nformat binary_little_endian 1.0\n\
             element metadata 1\nproperty float value\n\
             element vertex 0\n",
        );
        for (scalar_type, name) in required_typed_properties() {
            let _ = writeln!(bytes, "property {scalar_type} {name}");
        }
        bytes.push_str("end_header\n");

        let error = load_gaussian_ply(Cursor::new(bytes.into_bytes())).unwrap_err();
        assert!(error.to_string().contains("pre-vertex payload"));
    }
}
