//! Project directories describe content and its startup scene independently of
//! scene serialization, runtime scene handles, and editor preferences.
//!
//! New projects use [`PROJECT_MANIFEST_FILE`] in their root directory. Opening a
//! directory also discovers a unique legacy `*.myth-project.json` manifest;
//! explicitly opening older manifest filenames remains supported.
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
pub use file::resolve_project_manifest;
pub use session::ProjectSession;

/// The manifest filename used by newly created project directories.
pub const PROJECT_MANIFEST_FILE: &str = "project.myth-project.json";

/// The conventional directory for scene documents within a project.
pub const SCENES_DIRECTORY: &str = "scenes";

/// The conventional directory for project-owned source assets.
pub const ASSETS_DIRECTORY: &str = "assets";

/// The conventional directory for optional project code, managed by its tools.
pub const CODE_DIRECTORY: &str = "code";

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
