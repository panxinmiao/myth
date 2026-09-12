//! Versioned, source-described scene documents, independent of editor UI.
//!
//! Documents contain authored values and portable asset references, never
//! runtime slot handles or GPU caches. Loading builds a fresh scene and asset
//! server before returning it. See the crate README for the version 1 contract.

pub mod assets;
pub mod components;
mod document;
#[cfg(not(target_arch = "wasm32"))]
mod file;
#[cfg(feature = "3dgs")]
pub mod gaussian;
#[cfg(feature = "gltf")]
mod import;
mod runtime;

pub use assets::*;
pub use components::*;
pub use document::*;
#[cfg(feature = "3dgs")]
pub use gaussian::GaussianDocument;
pub use runtime::*;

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
