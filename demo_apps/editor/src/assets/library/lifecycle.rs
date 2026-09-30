//! Project asset references, recoverable catalog removal and immutable revisions.
//!
//! Removing a catalog entry never moves or deletes its payload: scene Undo and
//! recovery snapshots can still use their original URIs. Replacement appends a
//! new payload below `versions/`, and never propagates edits into authored scenes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use myth_scene_io::SceneDocument;
use serde::{Deserialize, Serialize};

use super::storage::{
    self, LibraryCatalog, LibraryEntry, LibraryKind, Result, StagedEntry, atomic_catalog_write,
    catalog_bytes, child_directory, ordinary_file_if_present, project_directory, read_bounded,
    read_catalog, revision, selected_entry, stage_bundle, stage_file, store_directory,
    validate_entry, verify_files,
};
#[cfg(test)]
use super::storage::{AssetMetadata, resolve_entry, update_metadata};

const MAX_TRASH_RECORD_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TRASH_RECORDS: usize = 10_000;

/// The asset base is authoritative even when the document has never been saved.
#[derive(Clone, Copy, Debug)]
pub struct CurrentScene<'a> {
    pub document: &'a SceneDocument,
    pub asset_base: &'a Path,
    pub path: Option<&'a Path>,
}

#[derive(Debug)]
pub struct ReferenceContext<'a> {
    pub current: CurrentScene<'a>,
    /// Optional authoring history for a more informative report. Payload safety
    /// does not depend on callers enumerating every Undo or recovery snapshot.
    pub retained: Vec<CurrentScene<'a>>,
    /// Include unsaved project-manifest registrations and nonstandard manifests.
    pub registered_scenes: Vec<PathBuf>,
}

impl<'a> ReferenceContext<'a> {
    #[must_use]
    pub fn new(document: &'a SceneDocument, asset_base: &'a Path, path: Option<&'a Path>) -> Self {
        Self {
            current: CurrentScene {
                document,
                asset_base,
                path,
            },
            retained: Vec::new(),
            registered_scenes: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetReference {
    pub scene: Option<PathBuf>,
    pub location: String,
    pub source: PathBuf,
    pub assets: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceUnknown {
    pub scene: Option<PathBuf>,
    pub detail: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceReport {
    pub usages: Vec<AssetReference>,
    pub unknowns: Vec<ReferenceUnknown>,
}

impl ReferenceReport {
    #[must_use]
    pub fn is_clear(&self) -> bool {
        self.usages.is_empty() && self.unknowns.is_empty()
    }

    #[must_use]
    pub fn summary(&self) -> String {
        if self.is_clear() {
            return "No references in the current document or checked project scenes.".into();
        }
        let mut lines = vec![format!(
            "Asset operation blocked: {} use(s), {} unchecked scene or source(s).",
            self.usages.len(),
            self.unknowns.len()
        )];
        for usage in self.usages.iter().take(12) {
            lines.push(format!("{}: {}", usage.location, usage.assets.join(", ")));
        }
        for unknown in self.unknowns.iter().take(12) {
            lines.push(format!(
                "{}: {}",
                unknown.scene.as_deref().map_or_else(
                    || "Current document / project scan".into(),
                    |path| path.display().to_string()
                ),
                unknown.detail
            ));
        }
        lines.join("\n")
    }
}

fn invalid(value: impl std::fmt::Display) -> String {
    format!("Asset lifecycle: {value}")
}

fn unknown(report: &mut ReferenceReport, scene: Option<&Path>, detail: &(impl ToString + ?Sized)) {
    report.unknowns.push(ReferenceUnknown {
        scene: scene.map(Path::to_path_buf),
        detail: detail.to_string(),
    });
}

fn normalized(path: &Path) -> String {
    let value = crate::project::assets::normalize_absolute(&crate::project::assets::ordinary_path(
        path.to_path_buf(),
    ))
    .to_string_lossy()
    .replace('\\', "/");
    if cfg!(windows) {
        value.to_lowercase()
    } else {
        value
    }
}

fn beneath(path: &Path, root: &Path) -> bool {
    let path = normalized(path);
    let root = normalized(root);
    path == root || path.starts_with(&format!("{root}/"))
}

fn inspect_document(
    snapshot: CurrentScene<'_>,
    location: &str,
    entry_root: &Path,
    report: &mut ReferenceReport,
) {
    // The ordinary dependency browser intentionally tolerates bad optional
    // metadata. Destructive-operation reports must surface it instead.
    if let Err(error) = crate::assets::browser::model_sources(snapshot.document) {
        unknown(report, snapshot.path, &error);
    }
    if let Some(records) = snapshot.document.editor_metadata.get("myth.reimport.v1") {
        let valid = records.as_object().is_some_and(|records| {
            records.iter().all(|(root, record)| {
                record
                    .get("source")
                    .and_then(serde_json::Value::as_str)
                    .is_some()
                    && record.get("root").and_then(serde_json::Value::as_str) == Some(root.as_str())
                    && record
                        .get("version")
                        .and_then(serde_json::Value::as_u64)
                        .is_some_and(|version| matches!(version, 1..=3))
                    && record.as_object().is_some_and(|object| {
                        object.keys().all(|key| {
                            matches!(
                                key.as_str(),
                                "version"
                                    | "root"
                                    | "source"
                                    | "source_layout_signature"
                                    | "baseline"
                                    | "curve_hashes"
                                    | "unsupported_reason"
                            )
                        })
                    })
            })
        });
        if !valid {
            unknown(
                report,
                snapshot.path,
                "Unrecognized model import source metadata.",
            );
        }
    }
    for dependency in
        crate::project::assets::scene_dependencies(snapshot.document, snapshot.asset_base)
    {
        let Some(path) = dependency.path else {
            if !dependency.uri.starts_with("https://") && !dependency.uri.starts_with("http://") {
                unknown(
                    report,
                    snapshot.path,
                    &format!("Cannot resolve source {}", dependency.uri),
                );
            }
            continue;
        };
        let resolved = match fs::canonicalize(&path) {
            Ok(path) => Some(crate::project::assets::ordinary_path(path)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                unknown(
                    report,
                    snapshot.path,
                    &format!("Cannot inspect {}: {error}", path.display()),
                );
                None
            }
        };
        if beneath(&path, entry_root)
            || resolved
                .as_deref()
                .is_some_and(|path| beneath(path, entry_root))
        {
            report.usages.push(AssetReference {
                scene: snapshot.path.map(Path::to_path_buf),
                location: location.to_owned(),
                source: path,
                assets: dependency.assets,
            });
        }
    }
}

/// Read all discoverable project scenes plus manifest registrations. A missing
/// scene, broken description, scan limit or skipped link is never "unused".
/// Saved and unsaved versions of the current scene are both protected.
pub fn references(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
    context: &ReferenceContext<'_>,
) -> Result<ReferenceReport> {
    let project = project_directory(project_root)?;
    let catalog = read_catalog(&project)?;
    selected_entry(&catalog, id, expected_revision)?;
    references_for_id(&project, id, context)
}

fn references_for_id(
    project: &Path,
    id: &str,
    context: &ReferenceContext<'_>,
) -> Result<ReferenceReport> {
    let entry_root = project.join("assets/library/entries").join(id);
    let mut report = ReferenceReport::default();
    inspect_document(
        context.current,
        "Current unsaved document",
        &entry_root,
        &mut report,
    );
    for (index, snapshot) in context.retained.iter().enumerate() {
        inspect_document(
            *snapshot,
            &format!("Retained document {}", index + 1),
            &entry_root,
            &mut report,
        );
    }
    let mut scenes: BTreeSet<PathBuf> = context
        .registered_scenes
        .iter()
        .map(|path| {
            if path.is_absolute() {
                path.clone()
            } else {
                project.join(path)
            }
        })
        .collect();
    if let Some(path) = context.current.path {
        // A new, not-yet-saved scene is covered by the live document above.
        if path.exists() {
            scenes.insert(path.to_owned());
        }
    }
    match crate::project::assets::scan_project(
        project,
        crate::project::assets::ScanLimits::default(),
    ) {
        Ok(index) => {
            if index.truncated {
                unknown(
                    &mut report,
                    None,
                    "Project scan reached a limit; some scenes were not checked.",
                );
            }
            if index.skipped_links > 0 {
                unknown(
                    &mut report,
                    None,
                    "Project scan skipped symbolic links or junctions.",
                );
            }
            for issue in index.errors {
                unknown(&mut report, Some(&issue.path), &issue.message);
            }
            for asset in index.assets {
                if asset.kind == crate::project::assets::ProjectAssetKind::Scene
                    && !beneath(&asset.path, &project.join("assets/library"))
                {
                    scenes.insert(asset.path);
                }
            }
        }
        Err(error) => unknown(&mut report, None, &error),
    }
    // Existing manifests may register missing scenes which discovery cannot see.
    let has_manifest = fs::read_dir(project).map_err(invalid)?.any(|entry| {
        entry.ok().is_some_and(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .to_lowercase()
                .ends_with(".myth-project.json")
        })
    });
    if has_manifest {
        match myth_project::ProjectSession::open(project) {
            Ok(session) => {
                for scene in &session.document().scenes {
                    scenes.insert(project.join(&scene.path));
                }
            }
            Err(error) => unknown(
                &mut report,
                None,
                &format!("Project scene registrations could not be read: {error}"),
            ),
        }
    }
    for path in scenes {
        // Never follow a newly introduced link merely because discovery saw a
        // regular file earlier. Canonical aliases are checked before reading.
        if let Err(error) = ordinary_file_if_present(&path).and_then(|exists| {
            if exists {
                Ok(())
            } else {
                Err(invalid("Registered scene is missing."))
            }
        }) {
            unknown(&mut report, Some(&path), &error);
            continue;
        }
        match SceneDocument::read_from_file(&path) {
            Ok(document) => inspect_document(
                CurrentScene {
                    document: &document,
                    asset_base: path.parent().unwrap_or(project),
                    path: Some(&path),
                },
                &path.display().to_string(),
                &entry_root,
                &mut report,
            ),
            Err(error) => unknown(&mut report, Some(&path), &error),
        }
    }
    Ok(report)
}

fn require_unreferenced(project: &Path, id: &str, context: &ReferenceContext<'_>) -> Result<()> {
    let report = references_for_id(project, id, context)?;
    if report.is_clear() {
        Ok(())
    } else {
        Err(report.summary())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrashRecord {
    pub trash_id: String,
    pub entry: LibraryEntry,
    pub catalog_revision: u64,
}

fn trash_directory(project: &Path, create: bool) -> Result<Option<PathBuf>> {
    let Some(local) = child_directory(project, ".myth-editor", create)? else {
        return Ok(None);
    };
    child_directory(&local, "asset-trash", create)
}

fn read_record(root: &Path, id: &str) -> Result<TrashRecord> {
    if uuid::Uuid::parse_str(id).is_err() || id.len() != 36 {
        return Err(invalid("Invalid asset trash ID."));
    }
    let path = root.join(format!("{id}.json"));
    if !ordinary_file_if_present(&path)? {
        return Err(invalid("Asset trash record is missing."));
    }
    let record: TrashRecord =
        serde_json::from_slice(&read_bounded(&path, MAX_TRASH_RECORD_BYTES)?).map_err(invalid)?;
    if record.trash_id != id {
        return Err(invalid("Asset trash record identity changed."));
    }
    validate_entry(&record.entry)?;
    Ok(record)
}

fn write_record(project: &Path, record: &TrashRecord) -> Result<()> {
    let root =
        trash_directory(project, true)?.ok_or_else(|| invalid("Asset trash is unavailable."))?;
    let bytes = serde_json::to_vec_pretty(record).map_err(invalid)?;
    if bytes.len() as u64 > MAX_TRASH_RECORD_BYTES {
        return Err(invalid("Asset trash record exceeds its size limit."));
    }
    let path = root.join(format!("{}.json", record.trash_id));
    let temporary = root.join(format!(".pending-{}", record.trash_id));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(invalid)?;
    file.write_all(&bytes).map_err(invalid)?;
    file.sync_all().map_err(invalid)?;
    drop(file);
    fs::rename(&temporary, &path).map_err(invalid)
}

/// Recoverable catalog removal only. Payloads retain their original locations
/// for Undo and recovery; no source file is moved or removed by this operation.
pub fn trash_entry(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
    context: &ReferenceContext<'_>,
) -> Result<(LibraryCatalog, TrashRecord)> {
    let project = project_directory(project_root)?;
    let store = store_directory(&project, false)?
        .ok_or_else(|| invalid("Project has no asset library."))?;
    let _lock = storage::CatalogLock::acquire(&store)?;
    let mut catalog = read_catalog(&project)?;
    let entry = selected_entry(&catalog, id, expected_revision)?.clone();
    require_unreferenced(&project, id, context)?;
    // Persist the restoration record before removing its catalog registration.
    let next = catalog
        .revision
        .checked_add(1)
        .ok_or_else(|| invalid("Library revision overflow."))?;
    let record = TrashRecord {
        trash_id: uuid::Uuid::new_v4().to_string(),
        entry,
        catalog_revision: next,
    };
    write_record(&project, &record)?;
    catalog.entries.remove(id);
    catalog.revision = next;
    atomic_catalog_write(&store, &catalog_bytes(&catalog)?)?;
    Ok((catalog, record))
}

pub fn list_trash(project_root: &Path) -> Result<Vec<TrashRecord>> {
    let project = project_directory(project_root)?;
    let catalog = read_catalog(&project)?;
    let Some(root) = trash_directory(&project, false)? else {
        return Ok(Vec::new());
    };
    let mut newest = BTreeMap::<String, TrashRecord>::new();
    for (count, item) in fs::read_dir(&root).map_err(invalid)?.enumerate() {
        if count >= MAX_TRASH_RECORDS {
            return Err(invalid("Asset trash contains too many records."));
        }
        let item = item.map_err(invalid)?;
        let path = item.path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let id = path
            .file_stem()
            .and_then(|name| name.to_str())
            .ok_or_else(|| invalid("Invalid asset trash filename."))?;
        let record = read_record(&root, id)?;
        if catalog.entries.contains_key(&record.entry.id) {
            continue;
        }
        if newest
            .get(&record.entry.id)
            .is_none_or(|old| old.catalog_revision < record.catalog_revision)
        {
            newest.insert(record.entry.id.clone(), record);
        }
    }
    Ok(newest.into_values().collect())
}

pub fn restore_entry(project_root: &Path, trash_id: &str) -> Result<LibraryCatalog> {
    let project = project_directory(project_root)?;
    let store = store_directory(&project, false)?
        .ok_or_else(|| invalid("Project has no asset library."))?;
    let _lock = storage::CatalogLock::acquire(&store)?;
    let mut catalog = read_catalog(&project)?;
    let root = trash_directory(&project, false)?
        .ok_or_else(|| invalid("Project asset trash is empty."))?;
    let record = read_record(&root, trash_id)?;
    let latest = list_trash(&project)?;
    if catalog.entries.contains_key(&record.entry.id)
        || !latest.iter().any(|candidate| {
            candidate.entry.id == record.entry.id
                && candidate.catalog_revision == record.catalog_revision
                && candidate.entry == record.entry
        })
    {
        return Err(invalid(
            "This asset is already registered, or the trash selection is out of date.",
        ));
    }
    verify_files(
        &project
            .join("assets/library/entries")
            .join(&record.entry.id),
        &record.entry,
    )?;
    catalog.revision = catalog
        .revision
        .checked_add(1)
        .ok_or_else(|| invalid("Library revision overflow."))?;
    catalog
        .entries
        .insert(record.entry.id.clone(), record.entry);
    atomic_catalog_write(&store, &catalog_bytes(&catalog)?)?;
    Ok(catalog)
}

/// Rename logical collection membership, including descendants. Files and stable
/// asset identities are unaffected, and the complete change publishes once.
pub fn rename_collection(project_root: &Path, old: &str, new: &str) -> Result<LibraryCatalog> {
    let old = old.trim().trim_end_matches('/').trim();
    let new = new.trim().trim_end_matches('/').trim();
    if old.is_empty() || new.is_empty() {
        return Err(invalid("Collection names must not be empty."));
    }
    let project = project_directory(project_root)?;
    let store = store_directory(&project, false)?
        .ok_or_else(|| invalid("Project has no asset library."))?;
    let _lock = storage::CatalogLock::acquire(&store)?;
    let mut catalog = read_catalog(&project)?;
    let mut changed = false;
    for entry in catalog.entries.values_mut() {
        let current = entry.metadata.collection.trim();
        let suffix = current
            .strip_prefix(old)
            .filter(|suffix| suffix.is_empty() || suffix.trim_start().starts_with('/'));
        if let Some(suffix) = suffix {
            let collection = format!("{new}{suffix}");
            if collection != entry.metadata.collection {
                entry.metadata.collection = collection;
                entry.revision = revision(entry)?;
                changed = true;
            }
        }
    }
    if changed {
        catalog.revision = catalog
            .revision
            .checked_add(1)
            .ok_or_else(|| invalid("Library revision overflow."))?;
        atomic_catalog_write(&store, &catalog_bytes(&catalog)?)?;
    }
    Ok(catalog)
}

/// A new immutable payload targeting an existing library identity. Engine
/// validation must inspect `entry()` and `path()` before calling `publish`.
pub struct StagedReplacement {
    staged: StagedEntry,
    entry: LibraryEntry,
    expected_revision: String,
}

pub fn stage_replacement_file(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
    source: &Path,
) -> Result<StagedReplacement> {
    let catalog = read_catalog(project_root)?;
    let old = selected_entry(&catalog, id, expected_revision)?;
    let staged = stage_file(
        project_root,
        source,
        old.kind,
        old.metadata.clone(),
        old.color_space,
    )?;
    let mut entry = staged.entry.clone();
    id.clone_into(&mut entry.id);
    entry.revision = revision(&entry)?;
    Ok(StagedReplacement {
        staged,
        entry,
        expected_revision: expected_revision.to_owned(),
    })
}

pub fn stage_replacement_bundle(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
    document: &SceneDocument,
    base: &Path,
    material: &str,
) -> Result<StagedReplacement> {
    let catalog = read_catalog(project_root)?;
    let old = selected_entry(&catalog, id, expected_revision)?;
    if old.kind != LibraryKind::Material {
        return Err(invalid("The selected library asset is not a material."));
    }
    let staged = stage_bundle(project_root, document, base, material, old.metadata.clone())?;
    let mut entry = staged.entry.clone();
    id.clone_into(&mut entry.id);
    entry.revision = revision(&entry)?;
    Ok(StagedReplacement {
        staged,
        entry,
        expected_revision: expected_revision.to_owned(),
    })
}

impl StagedReplacement {
    #[must_use]
    pub fn entry(&self) -> &LibraryEntry {
        &self.entry
    }
    pub fn entry_mut(&mut self) -> &mut LibraryEntry {
        &mut self.entry
    }
    #[must_use]
    pub fn path(&self) -> &Path {
        self.staged.path()
    }

    pub fn publish(mut self, context: &ReferenceContext<'_>) -> Result<LibraryCatalog> {
        if !self.staged.owns_directory() {
            return Err(invalid("Staged replacement directory changed."));
        }
        let project = self.staged.project.clone();
        let store = store_directory(&project, false)?
            .ok_or_else(|| invalid("Project has no asset library."))?;
        let _lock = storage::CatalogLock::acquire(&store)?;
        let mut catalog = read_catalog(&project)?;
        let old = selected_entry(&catalog, &self.entry.id, &self.expected_revision)?;
        if old.kind != self.entry.kind
            || old.metadata != self.entry.metadata
            || old.color_space != self.entry.color_space
        {
            return Err(invalid(
                "Replacement changed the asset kind or metadata while staged.",
            ));
        }
        if catalog.revision != self.staged.catalog_revision {
            return Err(invalid(
                "Library changed while replacement was loading. Retry the replacement.",
            ));
        }
        require_unreferenced(&project, &self.entry.id, context)?;
        self.entry.revision = revision(&self.entry)?;
        validate_entry(&self.entry)?;
        verify_files(&self.staged.root, &self.entry)?;
        let entries = child_directory(&store, "entries", false)?
            .ok_or_else(|| invalid("Asset entries directory is missing."))?;
        let entry_root = child_directory(&entries, &self.entry.id, false)?
            .ok_or_else(|| invalid("Asset payload directory is missing."))?;
        let versions = child_directory(&entry_root, "versions", true)?
            .ok_or_else(|| invalid("Asset versions directory is missing."))?;
        let version_id = uuid::Uuid::new_v4().to_string();
        let destination = versions.join(&version_id);
        let prefix = format!("versions/{version_id}");
        self.entry.source = format!("{prefix}/{}", self.entry.source);
        for file in &mut self.entry.files {
            file.path = format!("{prefix}/{}", file.path);
        }
        self.entry.revision = revision(&self.entry)?;
        catalog.revision = catalog
            .revision
            .checked_add(1)
            .ok_or_else(|| invalid("Library revision overflow."))?;
        catalog.entries.insert(self.entry.id.clone(), self.entry);
        let bytes = catalog_bytes(&catalog)?;
        // Every path was reached through checked regular project directories.
        // Only this generated staging directory moves, never old entry bytes.
        drop(self.staged.identity.take());
        fs::rename(&self.staged.root, &destination).map_err(invalid)?;
        self.staged.published = true;
        // A publication error leaves the old catalog and all historical payloads
        // intact. The unregistered new version is retained for later recovery.
        atomic_catalog_write(&store, &bytes)?;
        Ok(catalog)
    }
}

#[cfg(test)]
#[path = "lifecycle_tests.rs"]
mod tests;
