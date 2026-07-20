#[cfg(feature = "gltf")]
pub mod gltf;
#[cfg(feature = "gltf")]
pub use gltf::GltfLoader;

#[cfg(feature = "3dgs")]
pub mod ply;
#[cfg(feature = "3dgs")]
pub use ply::load_gaussian_ply;

#[cfg(feature = "gaussian-npz")]
pub mod npz;
#[cfg(feature = "gaussian-npz")]
pub use npz::load_gaussian_npz;

#[cfg(feature = "gaussian-spz")]
pub mod spz;
#[cfg(feature = "gaussian-spz")]
pub use spz::load_gaussian_spz;

#[cfg(feature = "gaussian-sog")]
pub mod sog;
#[cfg(feature = "gaussian-sog")]
pub use sog::load_gaussian_sog;

#[cfg(feature = "gaussian-sog")]
pub mod streamed_sog;
#[cfg(feature = "gaussian-sog")]
pub use streamed_sog::{StreamedSogManifest, parse_streamed_sog_manifest};

#[cfg(feature = "gaussian-voxel")]
pub mod voxel;
#[cfg(feature = "gaussian-voxel")]
pub use voxel::decode_voxel_collision;
