//! Versioned, CPU-only image snapshots and portable texture settings.
//!
//! A `.myth-image` file contains an eight-byte magic, little-endian version,
//! metadata length and payload length, bounded JSON metadata, then unmodified
//! pixel bytes. UUIDs and handles are deliberately absent, so identical image
//! snapshots have identical encodings. Texture views and samplers live in a
//! separate [`NativeTextureSettings`] value, allowing shared image storage.
//!
//! Version 1 stores tightly packed **base-level** texels, in row-major order,
//! with consecutive array layers or depth slices. This matches the engine's
//! CPU image upload contract. `mip_level_count` is preserved as allocation
//! intent; authored mip chains and padded rows have no CPU layout contract in
//! the engine and are rejected. All current [`PixelFormat`] variants are
//! supported, including RGBA16 float HDR. GPU-only images must first be read
//! back by the application. Dynamic images are captured under their read lock
//! and restored as dynamic images with the captured pixels.

use myth_resources::{
    ColorSpace, Image, ImageDimension, ImageHandle, PixelFormat, Texture, TextureSampler,
};
use serde::{Deserialize, Serialize};

/// Maximum complete native image file size, including header and metadata.
pub const MAX_NATIVE_IMAGE_BYTES: u64 = 512 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"MYTHIMG\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 24;
const MAX_METADATA_BYTES: usize = 64 * 1024;

/// A malformed file, unsupported CPU layout, or invalid texture descriptor.
#[derive(Debug, thiserror::Error)]
pub enum NativeImageError {
    #[error("invalid native image: {0}")]
    Invalid(String),
    #[error("unsupported native image: {0}")]
    Unsupported(String),
    #[error("native image metadata: {0}")]
    Json(#[from] serde_json::Error),
}

macro_rules! portable_enum {
    ($(#[$meta:meta])* $name:ident, $runtime:ty, { $($variant:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name { $($variant),+ }

        impl From<$runtime> for $name {
            fn from(value: $runtime) -> Self {
                match value { $(<$runtime>::$variant => Self::$variant),+ }
            }
        }

        impl From<$name> for $runtime {
            fn from(value: $name) -> Self {
                match value { $($name::$variant => Self::$variant),+ }
            }
        }
    };
}

portable_enum!(
    /// Stable native image pixel layout names, independent of graphics API values.
    NativePixelFormat, PixelFormat, { Rgba8Unorm, Rgba16Float, R8Unorm }
);
portable_enum!(
    /// Spatial dimensions of a native image.
    NativeImageDimension, ImageDimension, { D1, D2, D3 }
);
portable_enum!(
    /// Colour-space intent for a view of an image.
    NativeColorSpace, ColorSpace, { Srgb, Linear }
);
portable_enum!(
    /// Texture view shape, including array and cube views.
    NativeTextureViewDimension, wgpu::TextureViewDimension,
    { D1, D2, D2Array, Cube, CubeArray, D3 }
);
portable_enum!(
    /// Texture coordinate addressing behavior.
    NativeAddressMode, wgpu::AddressMode,
    { ClampToEdge, Repeat, MirrorRepeat, ClampToBorder }
);
portable_enum!(
    /// Texture filtering within one mip level.
    NativeFilterMode, wgpu::FilterMode, { Nearest, Linear }
);
portable_enum!(
    /// Texture filtering between mip levels.
    NativeMipmapFilterMode, wgpu::MipmapFilterMode, { Nearest, Linear }
);
portable_enum!(
    /// Comparison sampler function.
    NativeCompareFunction, wgpu::CompareFunction,
    { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always }
);
portable_enum!(
    /// Sampler border colour, including the backend-dependent zero mode.
    NativeSamplerBorderColor, wgpu::SamplerBorderColor,
    { TransparentBlack, OpaqueBlack, OpaqueWhite, Zero }
);

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PixelLayout {
    BaseLevel,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageMetadata {
    width: u32,
    height: u32,
    depth: u32,
    mip_level_count: u32,
    dimension: NativeImageDimension,
    format: NativePixelFormat,
    layout: PixelLayout,
    dynamic: bool,
}

impl ImageMetadata {
    fn from_image(image: &Image) -> Self {
        Self {
            width: image.width,
            height: image.height,
            depth: image.depth,
            mip_level_count: image.mip_level_count,
            dimension: image.dimension.into(),
            format: image.format.into(),
            layout: PixelLayout::BaseLevel,
            dynamic: image.is_dynamic(),
        }
    }

    /// Checks dimensions before any allocation proportional to the image size.
    fn byte_length(&self) -> Result<u64, NativeImageError> {
        if self.width == 0 || self.height == 0 || self.depth == 0 {
            return Err(invalid("image dimensions must be nonzero"));
        }
        let dimension = ImageDimension::from(self.dimension);
        if dimension == ImageDimension::D1 && (self.height != 1 || self.depth != 1) {
            return Err(invalid("1D images must have height and depth equal to one"));
        }
        let extent = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth,
        };
        if self.mip_level_count == 0 || self.mip_level_count > extent.max_mips(dimension.to_wgpu())
        {
            return Err(invalid(
                "mip count is incompatible with the image dimensions",
            ));
        }
        let bytes = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|n| n.checked_mul(u64::from(self.depth)))
            .and_then(|n| {
                n.checked_mul(u64::from(PixelFormat::from(self.format).block_copy_size()))
            })
            .ok_or_else(|| invalid("image dimensions overflow the byte length"))?;
        if bytes > MAX_NATIVE_IMAGE_BYTES - HEADER_BYTES as u64 {
            return Err(invalid("image exceeds the native image size limit"));
        }
        Ok(bytes)
    }
}

fn invalid(message: impl Into<String>) -> NativeImageError {
    NativeImageError::Invalid(message.into())
}

/// Captures a static or dynamic image without changing its source or UUID.
///
/// Missing CPU pixels, padded rows, authored mip-chain payloads, invalid
/// dimensions and over-limit files are rejected before creating the snapshot.
pub fn encode_image(image: &Image) -> Result<Vec<u8>, NativeImageError> {
    let metadata = ImageMetadata::from_image(image);
    let expected = metadata.byte_length()?;
    let data = image.data().ok_or_else(|| {
        NativeImageError::Unsupported(
            "image has no resident CPU pixels; read GPU data back before saving".into(),
        )
    })?;
    if data.len() as u64 != expected {
        return Err(NativeImageError::Unsupported(format!(
            "expected {expected} tightly packed base-level bytes, got {}; padded rows and authored mip chains are unsupported",
            data.len()
        )));
    }
    let metadata_bytes = serde_json::to_vec(&metadata)?;
    if metadata_bytes.len() > MAX_METADATA_BYTES {
        return Err(invalid("metadata exceeds the native image size limit"));
    }
    let total = HEADER_BYTES as u64 + metadata_bytes.len() as u64 + expected;
    if total > MAX_NATIVE_IMAGE_BYTES {
        return Err(invalid("file exceeds the native image size limit"));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(total).map_err(|_| invalid("file is too large"))?)
        .map_err(|_| invalid("could not allocate the native image snapshot"))?;
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(metadata_bytes.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&expected.to_le_bytes());
    bytes.extend_from_slice(&metadata_bytes);
    bytes.extend_from_slice(&data);
    Ok(bytes)
}

/// Restores a native image with fresh runtime identity and unchanged pixel bytes.
///
/// Lengths, version and metadata are checked before allocating the pixel buffer.
/// Trailing bytes are rejected rather than being interpreted as another image.
pub fn decode_image(bytes: &[u8]) -> Result<Image, NativeImageError> {
    if bytes.len() < HEADER_BYTES || bytes.len() as u64 > MAX_NATIVE_IMAGE_BYTES {
        return Err(invalid("file size is outside the native image bounds"));
    }
    if &bytes[..8] != MAGIC {
        return Err(invalid("incorrect native image magic"));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("checked header length"));
    if version != VERSION {
        return Err(NativeImageError::Unsupported(format!(
            "native image version {version} (expected {VERSION})"
        )));
    }
    let metadata_length =
        u32::from_le_bytes(bytes[12..16].try_into().expect("checked header length")) as usize;
    if metadata_length == 0 || metadata_length > MAX_METADATA_BYTES {
        return Err(invalid(
            "metadata length is outside the native image bounds",
        ));
    }
    let payload_length =
        u64::from_le_bytes(bytes[16..24].try_into().expect("checked header length"));
    let payload_start = HEADER_BYTES + metadata_length;
    let total_length = (payload_start as u64)
        .checked_add(payload_length)
        .ok_or_else(|| invalid("file length overflow"))?;
    if total_length != bytes.len() as u64 || payload_start > bytes.len() {
        return Err(invalid(
            "header lengths do not match the complete file length",
        ));
    }
    let metadata: ImageMetadata = serde_json::from_slice(&bytes[HEADER_BYTES..payload_start])?;
    if metadata.byte_length()? != payload_length {
        return Err(invalid(
            "pixel byte length does not match the image dimensions and format",
        ));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(bytes.len() - payload_start)
        .map_err(|_| invalid("could not allocate the decoded image pixels"))?;
    data.extend_from_slice(&bytes[payload_start..]);
    let mut image = if metadata.dynamic {
        Image::new_dynamic(
            metadata.width,
            metadata.height,
            metadata.depth,
            metadata.dimension.into(),
            metadata.format.into(),
            data,
        )
    } else {
        Image::new(
            metadata.width,
            metadata.height,
            metadata.depth,
            metadata.dimension.into(),
            metadata.format.into(),
            Some(data),
        )
    };
    image.mip_level_count = metadata.mip_level_count;
    Ok(image)
}

/// Every authored sampler field, independent of backend enum discriminants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeSamplerSettings {
    pub address_mode_u: NativeAddressMode,
    pub address_mode_v: NativeAddressMode,
    pub address_mode_w: NativeAddressMode,
    pub mag_filter: NativeFilterMode,
    pub min_filter: NativeFilterMode,
    pub mipmap_filter: NativeMipmapFilterMode,
    pub compare: Option<NativeCompareFunction>,
    pub anisotropy_clamp: Option<u16>,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub border_color: Option<NativeSamplerBorderColor>,
}

impl From<TextureSampler> for NativeSamplerSettings {
    fn from(sampler: TextureSampler) -> Self {
        Self {
            address_mode_u: sampler.address_mode_u.into(),
            address_mode_v: sampler.address_mode_v.into(),
            address_mode_w: sampler.address_mode_w.into(),
            mag_filter: sampler.mag_filter.into(),
            min_filter: sampler.min_filter.into(),
            mipmap_filter: sampler.mipmap_filter.into(),
            compare: sampler.compare.map(Into::into),
            anisotropy_clamp: sampler.anisotropy_clamp,
            lod_min_clamp: sampler.lod_min_clamp,
            lod_max_clamp: sampler.lod_max_clamp,
            border_color: sampler.border_color.map(Into::into),
        }
    }
}

impl From<&NativeSamplerSettings> for TextureSampler {
    fn from(sampler: &NativeSamplerSettings) -> Self {
        Self {
            address_mode_u: sampler.address_mode_u.into(),
            address_mode_v: sampler.address_mode_v.into(),
            address_mode_w: sampler.address_mode_w.into(),
            mag_filter: sampler.mag_filter.into(),
            min_filter: sampler.min_filter.into(),
            mipmap_filter: sampler.mipmap_filter.into(),
            compare: sampler.compare.map(Into::into),
            anisotropy_clamp: sampler.anisotropy_clamp,
            lod_min_clamp: sampler.lod_min_clamp,
            lod_max_clamp: sampler.lod_max_clamp,
            border_color: sampler.border_color.map(Into::into),
        }
    }
}

/// A texture's authored configuration, stored separately from its image bytes.
///
/// This DTO does not contain an image handle or file path: the owner supplies
/// the resolved image handle when recreating the texture. Backend feature
/// support (for example clamp-to-border) is still the renderer's responsibility.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeTextureSettings {
    pub name: Option<String>,
    pub view_dimension: NativeTextureViewDimension,
    pub sampler: NativeSamplerSettings,
    pub generate_mipmaps: bool,
    pub color_space: NativeColorSpace,
}

impl NativeTextureSettings {
    /// Captures the complete texture descriptor; image pixels remain separate.
    pub fn from_texture(texture: &Texture) -> Result<Self, NativeImageError> {
        let settings = Self {
            name: texture.name.as_deref().map(str::to_owned),
            view_dimension: texture.view_dimension.into(),
            sampler: texture.sampler.into(),
            generate_mipmaps: texture.generate_mipmaps,
            color_space: texture.color_space.into(),
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Checks values which can be validated without resolving an image.
    pub fn validate(&self) -> Result<(), NativeImageError> {
        if self
            .name
            .as_ref()
            .is_some_and(|name| name.len() > 16 * 1024)
        {
            return Err(invalid("texture name exceeds 16 KiB"));
        }
        let sampler = &self.sampler;
        if !sampler.lod_min_clamp.is_finite()
            || !sampler.lod_max_clamp.is_finite()
            || sampler.lod_min_clamp < 0.0
            || sampler.lod_max_clamp < sampler.lod_min_clamp
        {
            return Err(invalid(
                "sampler LOD clamps must be finite and ordered, with minimum >= 0",
            ));
        }
        if let Some(anisotropy) = sampler.anisotropy_clamp {
            if !(1..=16).contains(&anisotropy) {
                return Err(invalid("sampler anisotropy must be between 1 and 16"));
            }
            if anisotropy > 1
                && (sampler.mag_filter != NativeFilterMode::Linear
                    || sampler.min_filter != NativeFilterMode::Linear
                    || sampler.mipmap_filter != NativeMipmapFilterMode::Linear)
            {
                return Err(invalid(
                    "anisotropic sampling requires all three linear filters",
                ));
            }
        }
        Ok(())
    }

    /// Checks that this whole-image view is compatible with the resolved image.
    pub fn validate_image(&self, image: &Image) -> Result<(), NativeImageError> {
        self.validate()?;
        ImageMetadata::from_image(image).byte_length()?;
        let valid = match self.view_dimension {
            NativeTextureViewDimension::D1 => image.dimension == ImageDimension::D1,
            NativeTextureViewDimension::D2 => {
                image.dimension == ImageDimension::D2 && image.depth == 1
            }
            NativeTextureViewDimension::D2Array => image.dimension == ImageDimension::D2,
            NativeTextureViewDimension::Cube => {
                image.dimension == ImageDimension::D2
                    && image.width == image.height
                    && image.depth == 6
            }
            NativeTextureViewDimension::CubeArray => {
                image.dimension == ImageDimension::D2
                    && image.width == image.height
                    && image.depth.is_multiple_of(6)
            }
            NativeTextureViewDimension::D3 => image.dimension == ImageDimension::D3,
        };
        if !valid {
            return Err(invalid(
                "texture view dimension or layers do not match its image",
            ));
        }
        Ok(())
    }

    /// Creates a fresh texture referencing an image resolved by the caller.
    /// Call [`Self::validate_image`] when the image is available to also check
    /// view compatibility; a handle alone cannot provide that information.
    pub fn create_texture(&self, image: ImageHandle) -> Result<Texture, NativeImageError> {
        self.validate()?;
        let mut texture = Texture::new(self.name.as_deref(), image, self.view_dimension.into());
        texture.sampler = (&self.sampler).into();
        texture.generate_mipmaps = self.generate_mipmaps;
        texture.color_space = self.color_space.into();
        Ok(texture)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;

    fn image_handle() -> ImageHandle {
        let mut images: SlotMap<ImageHandle, ()> = SlotMap::with_key();
        images.insert(())
    }

    fn rewrite_metadata(bytes: &[u8], edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
        let metadata_length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let payload_start = HEADER_BYTES + metadata_length;
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&bytes[HEADER_BYTES..payload_start]).unwrap();
        edit(&mut metadata);
        let metadata = serde_json::to_vec(&metadata).unwrap();
        let mut edited = bytes[..HEADER_BYTES].to_vec();
        edited[12..16].copy_from_slice(&(metadata.len() as u32).to_le_bytes());
        edited.extend_from_slice(&metadata);
        edited.extend_from_slice(&bytes[payload_start..]);
        edited
    }

    #[test]
    fn all_formats_and_spatial_shapes_preserve_pixels_and_ignore_uuid() {
        for format in [
            PixelFormat::Rgba8Unorm,
            PixelFormat::Rgba16Float,
            PixelFormat::R8Unorm,
        ] {
            for (dimension, width, height, depth, mips) in [
                (ImageDimension::D1, 4, 1, 1, 1),
                (ImageDimension::D2, 4, 2, 3, 3),
                (ImageDimension::D3, 4, 2, 3, 3),
            ] {
                let size = (width * height * depth * format.block_copy_size()) as usize;
                let pixels: Vec<_> = (0..size).map(|i| (i % 251) as u8).collect();
                let mut source = Image::new(
                    width,
                    height,
                    depth,
                    dimension,
                    format,
                    Some(pixels.clone()),
                );
                source.mip_level_count = mips;
                let encoded = encode_image(&source).unwrap();
                let restored = decode_image(&encoded).unwrap();
                assert_ne!(source.uuid, restored.uuid);
                assert_eq!(restored.format, format);
                assert_eq!(restored.dimension, dimension);
                assert_eq!(
                    (restored.width, restored.height, restored.depth),
                    (width, height, depth)
                );
                assert_eq!(restored.mip_level_count, mips);
                assert_eq!(restored.data().unwrap().as_ref(), pixels);
                assert!(!restored.is_dynamic());
                assert_eq!(encode_image(&restored).unwrap(), encoded);
            }
        }
    }

    #[test]
    fn hdr_cube_and_complete_sampler_roundtrip() {
        let pixels: Vec<_> = (0..2 * 2 * 6 * 4)
            .flat_map(|i| half::f16::from_f32(i as f32 / 2.0 - 4.0).to_le_bytes())
            .collect();
        let image = Image::new(
            2,
            2,
            6,
            ImageDimension::D2,
            PixelFormat::Rgba16Float,
            Some(pixels.clone()),
        );
        let restored_image = decode_image(&encode_image(&image).unwrap()).unwrap();
        assert_eq!(restored_image.data().unwrap().as_ref(), pixels);
        let handle = image_handle();
        let mut source = Texture::new_cube(Some("环境 / HDR"), handle);
        source.color_space = ColorSpace::Linear;
        source.generate_mipmaps = true;
        source.sampler = TextureSampler {
            address_mode_u: wgpu::AddressMode::ClampToBorder,
            address_mode_v: wgpu::AddressMode::MirrorRepeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            anisotropy_clamp: Some(8),
            lod_min_clamp: 0.25,
            lod_max_clamp: 7.5,
            border_color: Some(wgpu::SamplerBorderColor::OpaqueWhite),
            ..TextureSampler::default()
        };
        let settings = NativeTextureSettings::from_texture(&source).unwrap();
        let restored_settings: NativeTextureSettings =
            serde_json::from_str(&serde_json::to_string(&settings).unwrap()).unwrap();
        restored_settings.validate_image(&restored_image).unwrap();
        let restored = restored_settings.create_texture(handle).unwrap();
        assert_eq!(restored.sampler, source.sampler);
        assert_eq!(restored.color_space, source.color_space);
        assert_eq!(restored.generate_mipmaps, source.generate_mipmaps);
        assert_eq!(restored.view_dimension, source.view_dimension);
        assert_eq!(restored.name, source.name);
        assert_eq!(restored.image, handle);
    }

    #[test]
    fn dynamic_images_snapshot_current_pixels_and_remain_editable() {
        let source = Image::new_dynamic(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            vec![0; 4],
        );
        source.update_dynamic_data(&[1, 2, 3, 4]).unwrap();
        let encoded = encode_image(&source).unwrap();
        source.update_dynamic_data(&[5, 6, 7, 8]).unwrap();
        let restored = decode_image(&encoded).unwrap();
        assert!(restored.is_dynamic());
        assert_eq!(restored.data().unwrap().as_ref(), [1, 2, 3, 4]);
        restored.update_dynamic_data(&[9, 10, 11, 12]).unwrap();
        assert_eq!(restored.data().unwrap().as_ref(), [9, 10, 11, 12]);
    }

    #[test]
    fn unsupported_cpu_layouts_and_missing_pixels_are_explicit_errors() {
        let empty = Image::new(1, 1, 1, ImageDimension::D2, PixelFormat::R8Unorm, None);
        assert!(matches!(
            encode_image(&empty),
            Err(NativeImageError::Unsupported(_))
        ));
        let mut chain = Image::new(
            2,
            2,
            1,
            ImageDimension::D2,
            PixelFormat::R8Unorm,
            Some(vec![0; 5]),
        );
        chain.mip_level_count = 2;
        assert!(
            encode_image(&chain)
                .unwrap_err()
                .to_string()
                .contains("authored mip chains")
        );
        let mut malformed = Image::solid_color([0; 4]);
        malformed.width = u32::MAX;
        malformed.height = u32::MAX;
        malformed.depth = u32::MAX;
        assert!(encode_image(&malformed).is_err());
        malformed.width = 0;
        assert!(encode_image(&malformed).is_err());
    }

    #[test]
    fn malformed_headers_and_metadata_fail_without_payload_allocation() {
        let valid = encode_image(&Image::solid_color([1, 2, 3, 4])).unwrap();
        for length in 0..valid.len() {
            assert!(
                decode_image(&valid[..length]).is_err(),
                "accepted truncation at {length}"
            );
        }
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(decode_image(&trailing).is_err());
        for (offset, value) in [(0, 0), (8, 2), (12, 0xff), (16, 0xff)] {
            let mut corrupt = valid.clone();
            corrupt[offset] = value;
            assert!(
                decode_image(&corrupt).is_err(),
                "accepted corrupt header byte {offset}"
            );
        }
        for (key, value) in [
            ("width", serde_json::json!(0)),
            ("depth", serde_json::json!(2)),
            ("mip_level_count", serde_json::json!(0)),
            ("format", serde_json::json!("unknown_format")),
            ("layout", serde_json::json!("mip_major")),
            ("unknown", serde_json::json!(true)),
        ] {
            let corrupt = rewrite_metadata(&valid, |metadata| metadata[key] = value);
            assert!(decode_image(&corrupt).is_err(), "accepted malformed {key}");
        }
    }

    #[test]
    fn invalid_samplers_and_incompatible_cube_views_are_rejected() {
        let source = Texture::new_cube(None, image_handle());
        let settings = NativeTextureSettings::from_texture(&source).unwrap();
        for (dimension, width, height, layers) in [
            (ImageDimension::D2, 2, 2, 5),
            (ImageDimension::D2, 2, 1, 6),
            (ImageDimension::D3, 2, 2, 6),
        ] {
            let image = Image::new(
                width,
                height,
                layers,
                dimension,
                PixelFormat::Rgba8Unorm,
                None,
            );
            assert!(settings.validate_image(&image).is_err());
        }
        let mut invalid = settings.clone();
        invalid.sampler.lod_max_clamp = f32::NAN;
        assert!(invalid.validate().is_err());
        let mut invalid = settings.clone();
        invalid.sampler.lod_min_clamp = 33.0;
        assert!(invalid.validate().is_err());
        let mut invalid = settings;
        invalid.sampler.anisotropy_clamp = Some(0);
        assert!(invalid.validate().is_err());
        invalid.sampler.anisotropy_clamp = Some(2);
        invalid.sampler.min_filter = NativeFilterMode::Nearest;
        assert!(invalid.validate().is_err());
    }
}
