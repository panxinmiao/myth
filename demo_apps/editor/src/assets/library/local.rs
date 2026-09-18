//! User-registered shared libraries and portable, version-pinned project copies.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::storage::{self, LibraryOrigin, ResolvedEntry, Result, StagedEntry};

const SETTINGS_VERSION: u32 = 1;
const MAX_SETTINGS_BYTES: u64 = 256 * 1024;
const MAX_LIBRARIES: usize = 256;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibrarySource {
    #[default]
    Project,
    Local(String),
    Builtin,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalLibrary {
    pub id: String,
    pub name: String,
    pub root: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalLibraries {
    pub version: u32,
    pub libraries: Vec<LocalLibrary>,
}

impl Default for LocalLibraries {
    fn default() -> Self {
        Self {
            version: SETTINGS_VERSION,
            libraries: Vec::new(),
        }
    }
}

impl LocalLibraries {
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&LocalLibrary> {
        self.libraries.iter().find(|library| library.id == id)
    }

    /// Register an existing directory without importing files or creating a
    /// project. A repeated registration reuses the original stable identity.
    pub fn register(&mut self, root: &Path, name: &str) -> Result<LocalLibrary> {
        validate_name(name)?;
        let root = storage::project_directory(root)?;
        storage::read_catalog(&root)?;
        if let Some(library) = self.libraries.iter().find(|library| {
            same_root(&library.root, &root)
                || same_file::is_same_file(&library.root, &root).unwrap_or(false)
        }) {
            return Ok(library.clone());
        }
        if self.libraries.len() >= MAX_LIBRARIES {
            return Err("Local asset libraries: at most 256 directories can be registered.".into());
        }
        let library = LocalLibrary {
            id: uuid::Uuid::new_v4().to_string(),
            name: name.trim().into(),
            root,
        };
        self.libraries.push(library.clone());
        Ok(library)
    }

    /// Unregistering never removes library files or adopted project assets.
    pub fn unregister(&mut self, id: &str) -> bool {
        let count = self.libraries.len();
        self.libraries.retain(|library| library.id != id);
        count != self.libraries.len()
    }

    /// Reconnect a moved library while retaining source-version identities in
    /// projects that already use it. This does not move or rewrite any files.
    pub fn relocate(&mut self, id: &str, root: &Path) -> Result<()> {
        let root = storage::project_directory(root)?;
        storage::read_catalog(&root)?;
        if self.libraries.iter().any(|library| {
            library.id != id
                && (same_root(&library.root, &root)
                    || same_file::is_same_file(&library.root, &root).unwrap_or(false))
        }) {
            return Err("Local asset libraries: this directory is already registered.".into());
        }
        let library = self
            .libraries
            .iter_mut()
            .find(|library| library.id == id)
            .ok_or_else(|| {
                "Local asset libraries: the registration no longer exists.".to_owned()
            })?;
        library.root = root;
        Ok(())
    }
}

fn same_root(left: &Path, right: &Path) -> bool {
    if cfg!(windows) {
        left.to_string_lossy()
            .eq_ignore_ascii_case(&right.to_string_lossy())
    } else {
        left == right
    }
}

fn validate_name(name: &str) -> Result<()> {
    if name.trim().is_empty() || name.len() > 256 || name.chars().any(char::is_control) {
        Err(
            "Local asset libraries: enter a name of up to 256 bytes without control characters."
                .into(),
        )
    } else {
        Ok(())
    }
}

fn validate(settings: &LocalLibraries) -> Result<()> {
    if settings.version != SETTINGS_VERSION {
        return Err(format!(
            "Local asset libraries: settings version {} is unsupported; expected {}. The file was preserved.",
            settings.version, SETTINGS_VERSION
        ));
    }
    if settings.libraries.len() > MAX_LIBRARIES {
        return Err("Local asset libraries: settings exceed the 256-library limit.".into());
    }
    let mut ids = BTreeSet::new();
    let mut roots = BTreeSet::new();
    for library in &settings.libraries {
        validate_name(&library.name)?;
        if library.id.len() != 36
            || uuid::Uuid::parse_str(&library.id).is_err()
            || !ids.insert(&library.id)
        {
            return Err(
                "Local asset libraries: each registration needs a unique library UUID.".into(),
            );
        }
        let Some(root) = library.root.to_str() else {
            return Err("Local asset libraries: directory paths must be valid Unicode.".into());
        };
        if !library.root.is_absolute()
            || root.len() > 16 * 1024
            || root.contains('\0')
            || !roots.insert(if cfg!(windows) {
                root.to_ascii_lowercase()
            } else {
                root.to_owned()
            })
        {
            return Err(
                "Local asset libraries: directory paths must be distinct, absolute local paths."
                    .into(),
            );
        }
        // Do not check whether roots exist here: offline/moved directories stay
        // registered so users can reconnect them without losing their identity.
    }
    Ok(())
}

/// Resolve user preferences without creating files or including them in projects.
pub fn default_path() -> Result<PathBuf> {
    let platform = if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    preference_path(platform, |name| std::env::var_os(name))
}

fn preference_path(
    platform: &str,
    environment: impl Fn(&str) -> Option<OsString>,
) -> Result<PathBuf> {
    let directory = |name| {
        environment(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let root = match platform {
        "windows" => directory("LOCALAPPDATA"),
        "macos" => directory("HOME").map(|home| home.join("Library/Application Support")),
        _ => directory("XDG_CONFIG_HOME")
            .or_else(|| directory("HOME").map(|home| home.join(".config"))),
    }
    .ok_or_else(|| {
        "Local asset libraries: the user configuration directory is unavailable.".to_owned()
    })?;
    Ok(root.join("MythEditor/asset-libraries.json"))
}

pub fn load_default() -> Result<LocalLibraries> {
    load(&default_path()?)
}

pub fn save_default(settings: &LocalLibraries) -> Result<()> {
    save(&default_path()?, settings)
}

/// Missing settings are empty. Damaged/newer settings are reported without
/// silently replacing them; offline library roots are retained.
pub fn load(path: &Path) -> Result<LocalLibraries> {
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    if !storage::ordinary_file_if_present(&path)? {
        return Ok(LocalLibraries::default());
    }
    let bytes = storage::read_bounded(&path, MAX_SETTINGS_BYTES)?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| {
        "Local asset libraries: invalid settings JSON; the file was preserved.".to_owned()
    })?;
    if value.get("version").and_then(serde_json::Value::as_u64) != Some(u64::from(SETTINGS_VERSION))
    {
        return Err("Local asset libraries: unsupported or missing settings version; the file was preserved.".into());
    }
    let settings: LocalLibraries = serde_json::from_value(value)
        .map_err(|_| "Local asset libraries: settings do not match the supported format; the file was preserved.".to_owned())?;
    validate(&settings)?;
    Ok(settings)
}

/// Atomically save ordinary JSON preferences. Sources and projects are untouched.
pub fn save(path: &Path, settings: &LocalLibraries) -> Result<()> {
    validate(settings)?;
    load(path)?; // Refuse to overwrite settings that this version cannot read.
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let parent = path
        .parent()
        .ok_or_else(|| "Local asset libraries: settings have no parent directory.".to_owned())?;
    create_parents(parent)?;
    let _lock = storage::CatalogLock::acquire(parent)?;
    load(&path)?;
    let bytes = serde_json::to_vec_pretty(settings).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_SETTINGS_BYTES {
        return Err("Local asset libraries: settings exceed the 256 KiB limit.".into());
    }
    let temporary = parent.join(format!(".asset-libraries-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        storage::ordinary_file_if_present(&path)?;
        fs::rename(&temporary, &path).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn create_parents(path: &Path) -> Result<()> {
    let mut missing = Vec::new();
    let mut ancestor = path;
    while !ancestor.try_exists().map_err(|e| e.to_string())? {
        missing.push(ancestor);
        ancestor = ancestor
            .parent()
            .ok_or_else(|| "Local asset libraries: invalid settings directory.".to_owned())?;
    }
    storage::project_directory(ancestor)?;
    for directory in missing.into_iter().rev() {
        match fs::create_dir(directory) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.to_string()),
        }
        storage::project_directory(directory)?;
    }
    Ok(())
}

/// A copy can remain unpublished while the caller validates a candidate scene.
/// Dropping it cleans only its own staging directory, leaving both catalogs alone.
pub enum Adoption {
    Existing(ResolvedEntry),
    Staged(StagedEntry),
}

impl Adoption {
    #[must_use]
    pub fn resolved(&self) -> ResolvedEntry {
        match self {
            Self::Existing(resolved) => resolved.clone(),
            Self::Staged(staged) => ResolvedEntry {
                entry: staged.entry.clone(),
                path: staged.path().to_path_buf(),
            },
        }
    }

    /// Publication keeps the chosen project asset ID and revision. The path
    /// changes from a temporary directory to its final project-owned location.
    pub fn publish(self) -> Result<ResolvedEntry> {
        match self {
            Self::Existing(resolved) => Ok(resolved),
            Self::Staged(staged) => {
                let project = staged.project.clone();
                let id = staged.entry.id.clone();
                let revision = staged.entry.revision.clone();
                staged.publish()?;
                storage::resolve_entry(&project, &id, &revision)
            }
        }
    }
}

/// Materialize a selected shared-library revision in a project, preserving all
/// dependencies and reusing an already-adopted revision without consulting an
/// offline source. New source revisions receive independent project identities.
pub fn stage_adoption(
    project_root: &Path,
    source: &LocalLibrary,
    id: &str,
    revision: &str,
) -> Result<Adoption> {
    validate(&LocalLibraries {
        version: SETTINGS_VERSION,
        libraries: vec![source.clone()],
    })?;
    let origin = LibraryOrigin {
        library_id: source.id.clone(),
        asset_id: id.into(),
        revision: revision.into(),
    };
    let catalog = storage::read_catalog(project_root)?;
    if let Some(existing) = catalog
        .entries
        .values()
        .find(|entry| entry.origin.as_ref() == Some(&origin))
    {
        return storage::resolve_entry(project_root, &existing.id, &existing.revision)
            .map(Adoption::Existing);
    }
    let resolved = storage::resolve_entry(&source.root, id, revision)?;
    let source_root = storage::project_directory(&source.root)?
        .join("assets/library/entries")
        .join(&resolved.entry.id);
    storage::stage_adopted_entry(project_root, &source_root, &resolved.entry, origin)
        .map(Adoption::Staged)
}

pub fn adopt_entry(
    project_root: &Path,
    source: &LocalLibrary,
    id: &str,
    revision: &str,
) -> Result<ResolvedEntry> {
    stage_adoption(project_root, source, id, revision)?.publish()
}

#[cfg(test)]
#[path = "local_tests.rs"]
mod tests;
