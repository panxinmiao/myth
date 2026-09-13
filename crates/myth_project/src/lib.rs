//! Project manifests describe content and its startup scene independently of
//! scene serialization, runtime scene handles, and editor preferences.
//!
//! Catalog paths are relative to the manifest directory. A scene's own resource
//! paths retain their existing meaning relative to that scene's file directory.
//! This crate never reads, rewrites, copies, or deletes scene resource files.

mod document;
mod file;
mod session;

pub use document::{
    PROJECT_SCHEMA_VERSION, ProjectDocument, ProjectId, ProjectRendererSettings,
    ProjectRustSettings, ProjectScene, SceneId,
};
pub use session::ProjectSession;

/// The maximum encoded manifest size. Dense scene content belongs in scene files.
pub const MAX_PROJECT_BYTES: u64 = 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("invalid project: {0}")]
    Invalid(String),
    #[error("project I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid project JSON: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, ProjectError>;

pub(crate) fn invalid(message: impl Into<String>) -> ProjectError {
    ProjectError::Invalid(message.into())
}
