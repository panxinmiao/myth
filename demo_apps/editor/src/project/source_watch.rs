//! Read-only metadata monitoring for the current scene's local source files.
//!
//! Callers capture a baseline after installing a document, then poll from a
//! background task about every five seconds. A changed source is only a prompt
//! to reload: this module never reads resource contents, modifies the document,
//! or replaces its authored overrides. Refresh the baseline when dependencies
//! change. Equal byte length and modification time are intentionally considered
//! unchanged; this is a metadata hint rather than a content-integrity check.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::project::assets::SceneDependency;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceState {
    Available {
        bytes: u64,
        modified: Option<SystemTime>,
    },
    Missing,
    Inaccessible(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMetadata {
    pub path: PathBuf,
    pub state: SourceState,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetadataSnapshot {
    pub entries: BTreeMap<String, SourceMetadata>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceChange {
    pub uri: String,
    pub path: PathBuf,
    pub before: SourceState,
    pub after: SourceState,
}

fn inspect(path: &Path) -> SourceState {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => SourceState::Available {
            bytes: metadata.len(),
            modified: metadata.modified().ok(),
        },
        Ok(_) => SourceState::Inaccessible("source path is not a regular file".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => SourceState::Missing,
        Err(error) => SourceState::Inaccessible(error.to_string()),
    }
}

/// Capture only resolved local paths, including missing files and sources
/// outside the selected project. URI schemes without a local path are skipped.
#[must_use]
pub fn capture(dependencies: &[SceneDependency]) -> MetadataSnapshot {
    MetadataSnapshot {
        entries: dependencies
            .iter()
            .filter_map(|dependency| {
                dependency.path.as_ref().map(|path| {
                    (
                        dependency.uri.clone(),
                        SourceMetadata {
                            path: path.clone(),
                            state: inspect(path),
                        },
                    )
                })
            })
            .collect(),
    }
}

/// Return a fresh baseline and changes in URI order. The caller decides when
/// to acknowledge changes or reload; the previous snapshot remains untouched.
#[must_use]
pub fn poll(previous: &MetadataSnapshot) -> (MetadataSnapshot, Vec<SourceChange>) {
    let mut next = previous.clone();
    let mut changes = Vec::new();
    for (uri, metadata) in &mut next.entries {
        let after = inspect(&metadata.path);
        if metadata.state != after {
            changes.push(SourceChange {
                uri: uri.clone(),
                path: metadata.path.clone(),
                before: metadata.state.clone(),
                after: after.clone(),
            });
            metadata.state = after;
        }
    }
    (next, changes)
}
