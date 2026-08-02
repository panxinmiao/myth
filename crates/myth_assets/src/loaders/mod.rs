#[cfg(feature = "gltf")]
pub mod gltf;
#[cfg(feature = "gltf")]
pub use gltf::GltfLoader;

#[cfg(feature = "3dgs")]
pub mod ply;
#[cfg(feature = "3dgs")]
pub use ply::{
    GaussianPlyInfo, GaussianPlyPageReader, GaussianPlyRawAuthoringPage, GaussianPlySemanticPage,
    load_gaussian_ply,
};

#[cfg(feature = "3dgs-npz")]
pub mod npz;
#[cfg(feature = "3dgs-npz")]
pub use npz::{
    GaussianNpzInfo, GaussianNpzSemanticPage, GaussianNpzSource, MAX_NPZ_ARCHIVE_BYTES,
    load_gaussian_npz, load_gaussian_npz_source,
};

#[cfg(feature = "3dgs-spz")]
pub mod spz;
#[cfg(feature = "3dgs-spz")]
pub use spz::{
    GaussianSpzV4Info, GaussianSpzV4SemanticPage, GaussianSpzV4Source,
    MAX_SPZ_ENCODED_SOURCE_BYTES, SpzCoordinateDeclaration, SpzLoadOptions, SpzUntaggedSourceFrame,
    inspect_gaussian_spz_v4, inspect_gaussian_spz_v4_with_options, load_gaussian_spz,
    load_gaussian_spz_v4_source, load_gaussian_spz_v4_source_with_options,
    load_gaussian_spz_with_options,
};

#[cfg(feature = "3dgs-sog")]
pub mod sog;
#[cfg(feature = "3dgs-sog")]
pub use sog::{
    GaussianSogV2Metadata, GaussianSogV2SemanticPage, GaussianSogV2Source, GaussianSogV2SourcePage,
    GaussianSogV2SourceSplat, decode_gaussian_sog_v2_unbundled,
    decode_gaussian_sog_v2_unbundled_source, load_gaussian_sog, load_gaussian_sog_v2_source,
    parse_gaussian_sog_v2_metadata,
};

#[cfg(feature = "3dgs-sog")]
pub mod streamed_sog;
#[cfg(feature = "3dgs-sog")]
pub use streamed_sog::{
    StreamedSogCompatibility, StreamedSogEnvironmentKind, StreamedSogManifest,
    parse_streamed_sog_manifest,
};

#[cfg(feature = "3dgs-voxel")]
pub mod voxel;
#[cfg(feature = "3dgs-voxel")]
pub use voxel::{decode_voxel_collision, decode_voxel_collision_archive};
