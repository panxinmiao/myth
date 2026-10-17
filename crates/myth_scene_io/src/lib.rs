//! Versioned, source-described scene documents, independent of editor UI.
//!
//! Documents contain authored values and portable asset references, never
//! runtime slot handles or GPU caches. Loading builds a fresh scene and asset
//! server before returning it. Version 3 added native CPU geometry/image files;
//! version 4 added lossless native animation samples, and version 5 adds external
//! 3D LUT sources. Version 6 gives behaviors stable identities, node ownership,
//! enable state and selectable execution phases. Version 7 adds native resident
//! Gaussian sources. Version 8 adds action-referencing scene sequences.
//! Version 9 adds portable terrain sources and authored terrain instances.
//! Version 10 persists the integer world origin for rebased local coordinates.
//! Version 11 adds authored terrain content prototype bindings.
//! Versions 1 through 10 are upgraded while retaining authored
//! identities, values and animation sample references; v6 behavior IDs stay intact.

pub mod animation;
pub mod animation_storage;
pub mod assets;
pub mod behavior;
pub mod behavior_catalog;
pub mod builtin_behaviors;
pub mod components;
mod document;
#[cfg(not(target_arch = "wasm32"))]
mod file;
#[cfg(feature = "3dgs")]
pub mod gaussian;
#[cfg(feature = "gltf")]
mod import;
pub mod materials;
mod owned;
mod runtime;
pub mod sequence;
pub mod terrain;
pub mod world_marker;
pub mod world_origin;

pub use animation::*;
pub use animation_storage::*;
pub use assets::*;
pub use behavior::*;
pub use behavior_catalog::*;
pub use builtin_behaviors::*;
pub use components::*;
pub use document::*;
#[cfg(feature = "3dgs")]
pub use gaussian::GaussianDocument;
pub use materials::*;
#[cfg(not(target_arch = "wasm32"))]
pub use owned::{save_scene_to_file, save_scene_to_file_with_options};
pub use runtime::*;
pub use sequence::*;
pub use terrain::*;
pub use world_marker::*;
pub use world_origin::*;

/// Application-provided factories/codecs for executable behavior and custom
/// Rust material types. Registry implementations are never stored in a scene.
#[derive(Clone, Default)]
pub struct SceneRegistries {
    pub behaviors: BehaviorRegistry,
    pub materials: MaterialCodecRegistry,
}

/// Logical identifiers are scoped to one scene document, independent of paths.
pub type AssetId = String;
/// Node identifiers survive save/load; runtime handles are mapped separately.
pub type NodeId = String;

#[derive(Debug, thiserror::Error)]
pub enum SceneIoError {
    #[error("invalid scene document: {0}")]
    Invalid(String),
    #[error("unsupported scene content: {0}")]
    Unsupported(String),
    #[error("scene asset error: {0}")]
    Asset(String),
    #[error("scene JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("scene file error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, SceneIoError>;
mod orbit_behavior;
pub use orbit_behavior::*;
