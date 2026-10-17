//! # Myth Assets
//!
//! Asset loading and management for the Myth engine.
//!
//! Provides [`AssetServer`] for centralised resource storage, loaders for
//! various formats (glTF, textures, HDR), and scene prefab/instantiation
//! helpers.

#[cfg(feature = "3dgs")]
pub mod collision_stream;
#[cfg(feature = "3dgs")]
mod gaussian_policy;
#[cfg(feature = "3dgs-sog")]
mod gaussian_stream;
pub mod handle;
pub mod io;
pub mod loaders;
pub mod manager;
#[cfg(feature = "3dgs")]
pub mod mgs;
pub mod native_animation;
#[cfg(feature = "3dgs")]
pub mod native_gaussian;
pub mod native_geometry;
pub mod native_image;
#[cfg(feature = "3dgs")]
pub mod package;
pub mod prefab;
pub mod resolve;
pub mod scene_ext;
pub mod server;
pub mod skeleton_asset;
pub mod storage;
#[cfg(feature = "terrain")]
pub mod terrain;
#[cfg(feature = "3dgs")]
mod stream_retry;

#[cfg(feature = "3dgs-sog")]
pub use gaussian_policy::StreamedSogResourcePolicy;
#[cfg(feature = "3dgs")]
pub use gaussian_policy::{
    GaussianStreamingResourcePolicy, GaussianStreamingResourcePolicyError, MgsResourcePolicy,
};
#[cfg(feature = "3dgs-sog")]
pub use gaussian_stream::{
    GaussianStreamChunkDemand as StreamedSogChunkDemand,
    GaussianStreamDemandProducer as StreamedSogDemandProducer,
    GaussianStreamLodDemand as StreamedSogLodDemand,
    GaussianStreamPageSnapshot as StreamedSogPageSnapshot,
    GaussianStreamPayloadId as StreamedSogPayloadId,
    GaussianStreamPayloadSnapshot as StreamedSogPayloadSnapshot,
    GaussianStreamSnapshot as StreamedSogSnapshot,
    GaussianStreamSourceIdentity as StreamedSogSourceIdentity,
    GaussianStreamStats as StreamedSogStats,
};
#[cfg(feature = "3dgs-spz")]
pub use loaders::spz::{SpzCoordinateDeclaration, SpzLoadOptions, SpzUntaggedSourceFrame};
pub use myth_resources::{
    GaussianAssetHandle, GeometryHandle, ImageHandle, MaterialHandle, PrefabHandle, TextureHandle,
    VoxelCollisionHandle,
};
pub use server::{AssetLoadingProgress, AssetServer};

#[cfg(feature = "3dgs")]
pub use collision_stream::{
    MythCollisionRangeConfig, MythCollisionRangeDemand, MythCollisionRangeDemandState,
    MythCollisionRangeDemandToken, MythCollisionRangeError, MythCollisionRangeErrorCode,
    MythCollisionRangeManager, MythCollisionRangeObservation, MythCollisionRangeSnapshot,
    MythCollisionRangeStats,
};
pub use handle::{AssetTracker, StrongHandle, TrackedAsset, WeakHandle};
pub use io::{
    AssetByteRange, AssetFullResponsePolicy, AssetRangeRead, AssetReadCancellation, AssetReader,
    AssetReaderVariant, AssetSource, asset_diagnostic_for_log, asset_reference_for_log,
    asset_source_for_log, validate_http_asset_source,
};
#[cfg(feature = "gltf")]
pub use loaders::GltfLoader;
pub use manager::{SceneHandle, SceneManager};
#[cfg(feature = "3dgs")]
pub use mgs::{
    GaussianRegionId, GaussianRepresentationId, GaussianStream, GaussianStreamPageId,
    MythGaussianStreamAdmissionSnapshot, MythGaussianStreamDemandState,
    MythGaussianStreamDemandToken, MythGaussianStreamPageSnapshot,
    MythGaussianStreamRepresentationDemand, MythGaussianStreamSnapshot, MythGaussianStreamStats,
    MythGaussianStreamTransportKind, MythGaussianStreamWorkState,
};
pub use myth_scene::{GeometryQuery, GeometrySnapshot};
#[cfg(feature = "3dgs")]
pub use package::{
    GaussianPackageAsset, GaussianPackageCollisionBinding, GaussianPackageMediaBinding,
    GaussianPackageMythCollisionBinding,
};
pub use prefab::{Prefab, PrefabNode, PrefabSkeleton, SharedPrefab};
pub use resolve::{ResolveGeometry, ResolveMaterial};
pub use scene_ext::SceneExt;
pub use storage::{
    ASSET_READ_BATCH_WIDTH, AssetSlot, AssetSnapshot, AssetStorage, DynamicImageUpdateError,
    LoadedAssetSnapshot,
};

#[cfg(not(target_arch = "wasm32"))]
pub use io::FileAssetReader;

#[cfg(feature = "http")]
pub use io::HttpAssetReader;

#[cfg(feature = "3dgs-sog")]
use futures::{StreamExt as _, TryStreamExt as _};
use myth_core::{AssetError, Error, Result};
use myth_resources::image::{Image, ImageDimension, PixelFormat};
use myth_resources::texture::TextureSampler;
use std::path::Path;
#[cfg(feature = "3dgs")]
use std::{borrow::Cow, io::Cursor};

#[cfg(feature = "3dgs")]
fn asset_error_for_log(error: &dyn std::fmt::Display, source: &str) -> String {
    asset_diagnostic_for_log(&error.to_string(), source)
}

pub use myth_resources::ColorSpace;
#[cfg(feature = "3dgs-voxel")]
pub use myth_resources::{
    CollisionQuery, CollisionRayHit, TransformedCollision, VoxelCollisionAsset,
    VoxelCollisionDescriptor, VoxelCollisionError,
};

pub fn load_image_from_file(path: impl AsRef<Path>) -> Result<(Vec<u8>, u32, u32)> {
    use image::GenericImageView;

    let img = image::open(&path)
        .map_err(|e| Error::Asset(AssetError::Format(format!("Image error: {e}"))))?;

    let (width, height) = img.dimensions();

    let rgba_image = img.into_rgba8();

    let data = rgba_image.into_raw();

    Ok((data, width, height))
}

/// Returns `(Image, TextureSampler, generate_mipmaps)`.
pub fn load_texture_from_file(path: impl AsRef<Path>) -> Result<(Image, TextureSampler, bool)> {
    let (data, width, height) = load_image_from_file(&path)?;

    let image = Image::new(
        width,
        height,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(data),
    );

    Ok((image, TextureSampler::default(), false))
}

/// Loads an HDR environment map in Equirectangular format.
/// Returns `(Image, TextureSampler, generate_mipmaps)`.
pub fn load_hdr_texture_from_file(path: impl AsRef<Path>) -> Result<(Image, TextureSampler, bool)> {
    let img = image::open(&path)
        .map_err(|e| Error::Asset(AssetError::Format(format!("Image error: {e}"))))?;

    let width = img.width();
    let height = img.height();

    let rgb32f = img.into_rgb32f();

    let mut rgba_f16_data = Vec::with_capacity((width * height * 4) as usize * 2);

    for pixel in rgb32f.pixels() {
        let r = half::f16::from_f32(pixel[0]);
        let g = half::f16::from_f32(pixel[1]);
        let b = half::f16::from_f32(pixel[2]);
        let a = half::f16::from_f32(1.0);

        rgba_f16_data.extend_from_slice(&r.to_le_bytes());
        rgba_f16_data.extend_from_slice(&g.to_le_bytes());
        rgba_f16_data.extend_from_slice(&b.to_le_bytes());
        rgba_f16_data.extend_from_slice(&a.to_le_bytes());
    }

    let image = Image::new(
        width,
        height,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba16Float,
        Some(rgba_f16_data),
    );

    let sampler = TextureSampler {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..TextureSampler::default()
    };

    Ok((image, sampler, false))
}

/// Returns `(Image, TextureSampler, generate_mipmaps)`.
pub fn load_cube_texture_from_files(
    paths: &[impl AsRef<Path>; 6],
    _color_space: ColorSpace,
) -> Result<(Image, TextureSampler, bool)> {
    let mut face_data = Vec::with_capacity(6);
    let mut width = 0;
    let mut height = 0;

    for path in paths {
        let (data, w, h) = load_image_from_file(path)?;
        if width == 0 && height == 0 {
            width = w;
            height = h;
        } else if width != w || height != h {
            return Err(Error::Asset(AssetError::InvalidData(
                "Cube texture faces must have the same dimensions".to_string(),
            )));
        }
        face_data.push(data);
    }

    let mut combined_data = Vec::with_capacity((width * height * 4 * 6) as usize);
    for face in &face_data {
        combined_data.extend_from_slice(face);
    }

    let image = Image::new(
        width,
        height,
        6,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(combined_data),
    );

    Ok((image, TextureSampler::default(), false))
}

/// Loads a 3D LUT texture from a .cube file.
/// Returns `(Image, TextureSampler, generate_mipmaps)`.
pub fn load_lut_texture_from_file(path: impl AsRef<Path>) -> Result<(Image, TextureSampler, bool)> {
    let bytes = std::fs::read(&path)?;

    let image = server::AssetServer::decode_cube_cpu(&bytes)?;

    let sampler = TextureSampler {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..TextureSampler::default()
    };

    Ok((image, sampler, false))
}

#[cfg(feature = "3dgs")]
async fn read_gaussian_source_bytes(
    source: impl io::AssetSource,
    format_name: &str,
    max_bytes: u64,
) -> Result<(Vec<u8>, String, String)> {
    let uri = source.uri().into_owned();
    let uri_label = asset_source_for_log(&uri);
    let filename = source
        .filename()
        .unwrap_or(Cow::Borrowed("unknown"))
        .into_owned();
    let reader = AssetReaderVariant::new(&source)?;
    let bytes = reader
        .read_bytes_limited(&filename, max_bytes)
        .await
        .map_err(|e| {
            let e = asset_error_for_log(&e, &uri);
            Error::Asset(AssetError::Format(format!(
                "Failed to read Gaussian {format_name} '{uri_label}': {e}"
            )))
        })?;
    Ok((bytes, uri, uri_label))
}

/// Loads a 3DGS `.ply` from a local path or HTTP URL using [`AssetReader`].
#[cfg(feature = "3dgs")]
pub async fn load_gaussian_ply_from_source_async(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    let (bytes, uri, uri_label) =
        read_gaussian_source_bytes(source, "PLY", loaders::ply::MAX_PLY_SOURCE_BYTES).await?;

    #[cfg(not(target_arch = "wasm32"))]
    let cloud = tokio::task::spawn_blocking(move || loaders::load_gaussian_ply(Cursor::new(bytes)))
        .await
        .map_err(|e| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&e, &uri))))?;

    #[cfg(target_arch = "wasm32")]
    let cloud = loaders::load_gaussian_ply(Cursor::new(bytes));

    cloud.map_err(|e| {
        let e = asset_error_for_log(&e, &uri);
        Error::Asset(AssetError::Format(format!(
            "Failed to parse Gaussian PLY '{uri_label}': {e}"
        )))
    })
}

/// Native blocking wrapper around [`load_gaussian_ply_from_source_async`].
#[cfg(all(feature = "3dgs", not(target_arch = "wasm32")))]
pub fn load_gaussian_ply_from_source(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    server::get_asset_runtime().block_on(load_gaussian_ply_from_source_async(source))
}

/// Loads a compressed 3DGS `.npz` from a local path or HTTP URL using [`AssetReader`].
#[cfg(feature = "3dgs-npz")]
pub async fn load_gaussian_npz_from_source_async(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    let (bytes, uri, uri_label) =
        read_gaussian_source_bytes(source, "NPZ", loaders::npz::MAX_NPZ_ARCHIVE_BYTES).await?;

    #[cfg(not(target_arch = "wasm32"))]
    let cloud = tokio::task::spawn_blocking(move || loaders::load_gaussian_npz(Cursor::new(bytes)))
        .await
        .map_err(|e| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&e, &uri))))?;

    #[cfg(target_arch = "wasm32")]
    let cloud = loaders::load_gaussian_npz(Cursor::new(bytes));

    cloud.map_err(|e| {
        let e = asset_error_for_log(&e, &uri);
        Error::Asset(AssetError::Format(format!(
            "Failed to parse Gaussian NPZ '{uri_label}': {e}"
        )))
    })
}

/// Native blocking wrapper around [`load_gaussian_npz_from_source_async`].
#[cfg(all(feature = "3dgs-npz", not(target_arch = "wasm32")))]
pub fn load_gaussian_npz_from_source(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    server::get_asset_runtime().block_on(load_gaussian_npz_from_source_async(source))
}

/// Loads an SPZ v4 `.spz` from a local path or HTTP URL using [`AssetReader`].
#[cfg(feature = "3dgs-spz")]
pub async fn load_gaussian_spz_from_source_async(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    load_gaussian_spz_from_source_with_options_async(
        source,
        loaders::spz::SpzLoadOptions::default(),
    )
    .await
}

/// Loads an SPZ v4 `.spz` from a local path or HTTP URL with an explicit
/// untagged-coordinate policy.
///
/// A concrete Adobe coordinate-system extension in the file always overrides
/// [`loaders::spz::SpzLoadOptions::untagged_source_frame`].
#[cfg(feature = "3dgs-spz")]
pub async fn load_gaussian_spz_from_source_with_options_async(
    source: impl io::AssetSource,
    options: loaders::spz::SpzLoadOptions,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    let (bytes, uri, uri_label) =
        read_gaussian_source_bytes(source, "SPZ", loaders::spz::MAX_SPZ_ENCODED_SOURCE_BYTES)
            .await?;

    #[cfg(not(target_arch = "wasm32"))]
    let cloud = tokio::task::spawn_blocking(move || {
        loaders::load_gaussian_spz_with_options(Cursor::new(bytes), options)
    })
    .await
    .map_err(|e| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&e, &uri))))?;

    #[cfg(target_arch = "wasm32")]
    let cloud = loaders::load_gaussian_spz_with_options(Cursor::new(bytes), options);

    cloud.map_err(|e| {
        let e = asset_error_for_log(&e, &uri);
        Error::Asset(AssetError::Format(format!(
            "Failed to parse Gaussian SPZ '{uri_label}': {e}"
        )))
    })
}

/// Native blocking wrapper around [`load_gaussian_spz_from_source_async`].
#[cfg(all(feature = "3dgs-spz", not(target_arch = "wasm32")))]
pub fn load_gaussian_spz_from_source(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    server::get_asset_runtime().block_on(load_gaussian_spz_from_source_async(source))
}

/// Native blocking wrapper around
/// [`load_gaussian_spz_from_source_with_options_async`].
#[cfg(all(feature = "3dgs-spz", not(target_arch = "wasm32")))]
pub fn load_gaussian_spz_from_source_with_options(
    source: impl io::AssetSource,
    options: loaders::spz::SpzLoadOptions,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    server::get_asset_runtime().block_on(load_gaussian_spz_from_source_with_options_async(
        source, options,
    ))
}

/// Loads an official PlayCanvas SOG v2 asset using [`AssetReader`].
///
/// `source` may name either a bundled `.sog` ZIP archive or an unbundled
/// `meta.json`. For unbundled assets, the image streams referenced by the
/// metadata are fetched concurrently relative to the metadata URI.
///
/// Bundles must be self-contained. Unbundled metadata may reference safe
/// relative stream paths only, and stream images must be lossless WebP or PNG.
/// This compatibility path does not follow absolute/external fallback URLs.
#[cfg(feature = "3dgs-sog")]
pub async fn load_gaussian_sog_from_source_async(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    let uri = source.uri().into_owned();
    let uri_label = asset_source_for_log(&uri);
    let filename = source
        .filename()
        .unwrap_or(Cow::Borrowed("unknown"))
        .into_owned();
    let reader = AssetReaderVariant::new(&source)?;
    let extension = Path::new(&filename)
        .extension()
        .and_then(std::ffi::OsStr::to_str);
    let archive_filename = extension.is_some_and(|value| value.eq_ignore_ascii_case("sog"));
    let source_limit = if extension.is_some_and(|value| value.eq_ignore_ascii_case("json")) {
        loaders::sog::MAX_SOG_METADATA_BYTES
    } else {
        loaders::sog::MAX_SOG_ARCHIVE_BYTES
    };
    let bytes = reader
        .read_bytes_limited(&filename, source_limit)
        .await
        .map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "Failed to read Gaussian SOG '{uri_label}': {error}"
            )))
        })?;

    let is_archive = archive_filename
        || bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(b"PK\x05\x06")
        || bytes.starts_with(b"PK\x07\x08");

    if is_archive {
        #[cfg(not(target_arch = "wasm32"))]
        let cloud =
            tokio::task::spawn_blocking(move || loaders::load_gaussian_sog(Cursor::new(bytes)))
                .await
                .map_err(|error| {
                    Error::Asset(AssetError::TaskJoin(asset_error_for_log(&error, &uri)))
                })?;

        #[cfg(target_arch = "wasm32")]
        let cloud = loaders::load_gaussian_sog(Cursor::new(bytes));

        return cloud.map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "Failed to parse bundled Gaussian SOG '{uri_label}': {error}"
            )))
        });
    }

    let meta = loaders::sog::parse_gaussian_sog_meta(&bytes).map_err(|error| {
        let error = asset_error_for_log(&error, &uri);
        Error::Asset(AssetError::Format(format!(
            "Failed to parse Gaussian SOG metadata '{uri_label}': {error}"
        )))
    })?;
    let stream_files = meta
        .stream_files()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let stream_count = stream_files.len();
    let (streams, _) = futures::stream::iter(stream_files.into_iter().map(|stream_file| {
        let reader = reader.clone();
        let uri = uri.clone();
        let uri_label = uri_label.clone();
        async move {
            let bytes = reader
                .read_bytes_limited(&stream_file, loaders::sog::MAX_SOG_ENCODED_STREAM_BYTES)
                .await
                .map_err(|error| {
                    let error = asset_error_for_log(&error, &uri);
                    let stream_file = asset_reference_for_log(&stream_file, &uri);
                    Error::Asset(AssetError::Format(format!(
                        "Failed to read Gaussian SOG stream '{stream_file}' for '{uri_label}': {error}"
                    )))
                })?;
            Ok::<_, Error>((stream_file, bytes))
        }
    }))
    .buffer_unordered(3)
    .try_fold(
        (Vec::with_capacity(stream_count), 0u64),
        |(mut streams, total), (stream_file, bytes)| async move {
            let next_total = total.checked_add(bytes.len() as u64).ok_or_else(|| {
                Error::Asset(AssetError::Format(
                    "Gaussian SOG stream byte total overflowed".to_string(),
                ))
            })?;
            if next_total > loaders::sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES {
                return Err(Error::Asset(AssetError::Format(format!(
                    "Gaussian SOG streams have {next_total} encoded bytes, exceeding the {} byte limit",
                    loaders::sog::MAX_SOG_TOTAL_ENCODED_STREAM_BYTES
                ))));
            }
            streams.push((stream_file, bytes));
            Ok((streams, next_total))
        },
    )
    .await?;

    #[cfg(not(target_arch = "wasm32"))]
    let cloud = tokio::task::spawn_blocking(move || {
        loaders::sog::decode_gaussian_sog_streams(meta, streams)
    })
    .await
    .map_err(|error| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&error, &uri))))?;

    #[cfg(target_arch = "wasm32")]
    let cloud = loaders::sog::decode_gaussian_sog_streams(meta, streams);

    cloud.map_err(|error| {
        let error = asset_error_for_log(&error, &uri);
        Error::Asset(AssetError::Format(format!(
            "Failed to decode Gaussian SOG '{uri_label}': {error}"
        )))
    })
}

/// Native blocking wrapper around [`load_gaussian_sog_from_source_async`].
#[cfg(all(feature = "3dgs-sog", not(target_arch = "wasm32")))]
pub fn load_gaussian_sog_from_source(
    source: impl io::AssetSource,
) -> Result<myth_resources::gaussian_splat::GaussianAsset> {
    server::get_asset_runtime().block_on(load_gaussian_sog_from_source_async(source))
}

/// Loads PlayCanvas/SplatTransform 1.1 voxel collision data.
///
/// A `.voxel.json` source resolves its sibling `.voxel.bin`. A distribution
/// `.voxel.zip` is also accepted when it contains exactly one same-stem pair.
#[cfg(feature = "3dgs-voxel")]
pub async fn load_voxel_collision_from_source_async(
    source: impl io::AssetSource,
) -> Result<myth_resources::VoxelCollisionAsset> {
    const JSON_SUFFIX: &str = ".voxel.json";
    const ZIP_SUFFIX: &str = ".voxel.zip";

    let uri = source.uri().into_owned();
    let uri_label = asset_source_for_log(&uri);
    #[cfg(not(target_arch = "wasm32"))]
    let source_is_http = source.is_http();
    let filename = source
        .filename()
        .ok_or_else(|| {
            Error::Asset(AssetError::Format(format!(
                "voxel collision source '{uri_label}' has no filename"
            )))
        })?
        .into_owned();
    let reader = AssetReaderVariant::new(&source)?;
    if filename
        .get(filename.len().saturating_sub(ZIP_SUFFIX.len())..)
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(ZIP_SUFFIX))
    {
        #[cfg(not(target_arch = "wasm32"))]
        if !source_is_http {
            let archive_path = std::path::PathBuf::from(&uri);
            let archive_label = uri_label.clone();
            let collision = tokio::task::spawn_blocking(move || {
                let file = std::fs::File::open(&archive_path).map_err(|error| {
                    Error::Asset(AssetError::Format(format!(
                        "failed to open voxel ZIP '{archive_label}': {error}"
                    )))
                })?;
                let archive_bytes = file.metadata().map_err(|error| {
                    Error::Asset(AssetError::Format(format!(
                        "failed to inspect voxel ZIP '{archive_label}': {error}"
                    )))
                })?.len();
                if archive_bytes > loaders::voxel::MAX_VOXEL_ARCHIVE_BYTES {
                    return Err(Error::Asset(AssetError::InvalidData(format!(
                        "voxel ZIP '{archive_label}' has {archive_bytes} bytes, exceeding the {} byte limit",
                        loaders::voxel::MAX_VOXEL_ARCHIVE_BYTES
                    ))));
                }
                loaders::voxel::decode_voxel_collision_archive(file)
            })
            .await
            .map_err(|error| {
                Error::Asset(AssetError::TaskJoin(asset_error_for_log(&error, &uri)))
            })?;
            return collision.map_err(|error| {
                let error = asset_error_for_log(&error, &uri);
                Error::Asset(AssetError::Format(format!(
                    "failed to decode voxel collision ZIP '{uri_label}': {error}"
                )))
            });
        }

        let archive_bytes = reader
            .read_bytes_limited(&filename, loaders::voxel::MAX_VOXEL_ARCHIVE_BYTES)
            .await
            .map_err(|error| {
                let error = asset_error_for_log(&error, &uri);
                Error::Asset(AssetError::Format(format!(
                    "failed to read voxel ZIP '{uri_label}': {error}"
                )))
            })?;
        #[cfg(not(target_arch = "wasm32"))]
        let collision = tokio::task::spawn_blocking(move || {
            loaders::voxel::decode_voxel_collision_archive(Cursor::new(archive_bytes))
        })
        .await
        .map_err(|error| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&error, &uri))))?;
        #[cfg(target_arch = "wasm32")]
        let collision = loaders::voxel::decode_voxel_collision_archive(Cursor::new(archive_bytes));
        return collision.map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "failed to decode voxel collision ZIP '{uri_label}': {error}"
            )))
        });
    }

    let Some(suffix_start) = filename.len().checked_sub(JSON_SUFFIX.len()) else {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel collision source must end in '{JSON_SUFFIX}' or '{ZIP_SUFFIX}': '{uri_label}'"
        ))));
    };
    if !filename
        .get(suffix_start..)
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(JSON_SUFFIX))
    {
        return Err(Error::Asset(AssetError::Format(format!(
            "voxel collision source must end in '{JSON_SUFFIX}' or '{ZIP_SUFFIX}': '{uri_label}'"
        ))));
    }
    let binary_filename = format!("{}.voxel.bin", &filename[..suffix_start]);
    let metadata_bytes = reader
        .read_bytes_limited(&filename, loaders::voxel::MAX_VOXEL_METADATA_BYTES)
        .await
        .map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "failed to read voxel metadata '{uri_label}': {error}"
            )))
        })?;
    let metadata =
        loaders::voxel::parse_voxel_collision_metadata(&metadata_bytes).map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "failed to parse voxel metadata '{uri_label}': {error}"
            )))
        })?;
    let expected_binary_bytes = metadata.binary_byte_len();
    let binary_sink = loaders::voxel::VoxelBinarySink::new(metadata).map_err(|error| {
        let error = asset_error_for_log(&error, &uri);
        Error::Asset(AssetError::Format(format!(
            "failed to prepare voxel collision '{uri_label}': {error}"
        )))
    })?;
    let binary_sink = reader
        .read_bytes_exact_into(&binary_filename, expected_binary_bytes, binary_sink)
        .await
        .map_err(|error| {
            let error = asset_error_for_log(&error, &uri);
            Error::Asset(AssetError::Format(format!(
                "failed to read voxel companion '{binary_filename}' for '{uri_label}': {error}"
            )))
        })?;

    #[cfg(not(target_arch = "wasm32"))]
    let collision = tokio::task::spawn_blocking(move || binary_sink.finish())
        .await
        .map_err(|error| Error::Asset(AssetError::TaskJoin(asset_error_for_log(&error, &uri))))?;

    #[cfg(target_arch = "wasm32")]
    let collision = binary_sink.finish();

    collision.map_err(|error| {
        let error = asset_error_for_log(&error, &uri);
        Error::Asset(AssetError::Format(format!(
            "failed to decode voxel collision '{uri_label}': {error}"
        )))
    })
}

/// Native blocking wrapper around [`load_voxel_collision_from_source_async`].
#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
pub fn load_voxel_collision_from_source(
    source: impl io::AssetSource,
) -> Result<myth_resources::VoxelCollisionAsset> {
    server::get_asset_runtime().block_on(load_voxel_collision_from_source_async(source))
}
