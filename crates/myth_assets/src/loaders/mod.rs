#[cfg(feature = "gltf")]
pub mod gltf;
#[cfg(feature = "gltf")]
pub use gltf::GltfLoader;

#[cfg(feature = "3dgs")]
pub mod ply;
#[cfg(feature = "3dgs")]
pub use ply::load_gaussian_ply;

#[cfg(feature = "3dgs-npz")]
pub mod npz;
#[cfg(feature = "3dgs-npz")]
pub use npz::load_gaussian_npz;

#[cfg(feature = "3dgs-spz")]
pub mod spz;
#[cfg(feature = "3dgs-spz")]
pub use spz::{
    SpzLoadOptions, SpzUntaggedSourceFrame, load_gaussian_spz, load_gaussian_spz_with_options,
};

#[cfg(feature = "3dgs-sog")]
pub mod sog;
#[cfg(feature = "3dgs-sog")]
pub use sog::load_gaussian_sog;

#[cfg(feature = "3dgs-sog")]
pub mod streamed_sog;
#[cfg(feature = "3dgs-sog")]
pub use streamed_sog::{StreamedSogManifest, parse_streamed_sog_manifest};

#[cfg(feature = "3dgs-voxel")]
pub mod voxel;
#[cfg(feature = "3dgs-voxel")]
pub use voxel::{decode_voxel_collision, decode_voxel_collision_archive};
