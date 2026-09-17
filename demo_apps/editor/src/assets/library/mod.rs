//! Project-owned reusable content, separate from scene instances and local caches.

pub mod panel;
pub mod lifecycle;
pub mod storage;
pub mod usage;

pub use storage::{
    AssetMetadata, LibraryCatalog, LibraryEntry, LibraryFacts, LibraryFile, LibraryKind,
    ResolvedEntry, Result, StagedEntry, read_catalog, resolve_entry, stage_bundle, stage_file,
    update_metadata,
};
