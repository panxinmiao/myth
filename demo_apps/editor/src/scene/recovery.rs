//! Immutable recovery snapshots of committed authoring documents. A manifest is
//! published only after its scene and native sidecars can be loaded independently.
//! Recovery never overwrites the user's formal scene. History cleanup requires a
//! reviewed plan and protects resources reachable from retained authoring state.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use myth_scene_io::{
    AssetDocument, GeometryDocument, LoadedScene, Result, SceneDocument, SceneFileDocument,
    SceneIoError, TextureDocument, resolve_asset_uri,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::scene::session::EditorSession;
use crate::scene::workflow;

pub const RECOVERY_SCHEMA_VERSION: u32 = 1;
const SCENE_FILE: &str = "scene.myth-scene.json";
const MANIFEST_FILE: &str = "manifest.json";
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
const MAX_SCENE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecoveryManifest {
    pub schema_version: u32,
    pub snapshot_id: String,
    pub original_scene_path: Option<PathBuf>,
    pub original_asset_base: PathBuf,
    pub project_root: PathBuf,
    pub saved_at_unix_ms: u64,
    pub scene_file: String,
    pub authoring_fingerprint: String,
    pub scene_sha256: String,
    pub selected_node: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RecoverySnapshot {
    pub directory: PathBuf,
    pub manifest: RecoveryManifest,
}

impl RecoverySnapshot {
    #[must_use]
    pub fn scene_path(&self) -> PathBuf {
        self.directory.join(&self.manifest.scene_file)
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Recovery: {message}"))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Identity for autosave deduplication. Selection and undo history are omitted;
/// changing the formal destination or resource base still needs a new snapshot.
pub fn fingerprint(session: &EditorSession) -> Result<String> {
    session.document.validate()?;
    let bytes = serde_json::to_vec(&(&session.document, &session.path, &session.asset_base))?;
    Ok(sha256(&bytes))
}

fn canonical_directory(path: &Path) -> Result<PathBuf> {
    let path = fs::canonicalize(path)?;
    if !path.is_dir() {
        return Err(invalid("expected a directory"));
    }
    Ok(path)
}

fn within_directory(root: &Path, path: &Path) -> Result<PathBuf> {
    let actual = fs::canonicalize(path)?;
    if !actual.starts_with(root) || actual == root {
        return Err(invalid(format!(
            "snapshot path escapes its directory: {}",
            path.display()
        )));
    }
    Ok(actual)
}

fn store_directory(project_root: &Path, create: bool) -> Result<Option<PathBuf>> {
    let root = canonical_directory(project_root)?;
    let mut current = root.clone();
    for name in [".myth-editor", "recovery"] {
        current.push(name);
        if create {
            match fs::create_dir(&current) {
                Ok(()) => (),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(error) => return Err(error.into()),
            }
        } else if !current.exists() {
            return Ok(None);
        }
        current = within_directory(&root, &current)?;
        if !current.is_dir() {
            return Err(invalid("recovery storage is not a directory"));
        }
    }
    Ok(Some(current))
}

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid(format!(
            "{} exceeds its size limit",
            path.display()
        )));
    }
    Ok(bytes)
}

fn scene_in_directory(directory: &Path, name: &str) -> Result<PathBuf> {
    // Version 1 owns one fixed scene file. In particular, metadata cannot redirect
    // opening to an absolute path or a parent directory.
    if name != SCENE_FILE {
        return Err(invalid("manifest has an invalid scene filename"));
    }
    let path = within_directory(directory, &directory.join(name))?;
    if !path.is_file() {
        return Err(invalid("snapshot scene is not a regular file"));
    }
    Ok(path)
}

fn validate_native_sources(document: &SceneDocument, directory: &Path) -> Result<()> {
    for asset in document.assets.values() {
        let (AssetDocument::Geometry(GeometryDocument::Native { uri, .. })
        | AssetDocument::Texture(TextureDocument::Native { uri, .. })) = asset
        else {
            continue;
        };
        let relative = Path::new(uri);
        if relative.is_absolute()
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(invalid(
                "a native recovery resource must stay in its snapshot directory",
            ));
        }
        let actual = within_directory(directory, &directory.join(relative))?;
        if !actual.is_file() {
            return Err(invalid("native recovery resource is not a file"));
        }
    }
    Ok(())
}

fn validate_animation_sources(file: &SceneFileDocument, directory: &Path) -> Result<()> {
    for source in file.animation_sources().values() {
        let relative = Path::new(&source.uri);
        if relative.is_absolute()
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(invalid(
                "a native recovery animation must stay in its snapshot directory",
            ));
        }
        if !within_directory(directory, &directory.join(relative))?.is_file() {
            return Err(invalid("native recovery animation is not a file"));
        }
    }
    Ok(())
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn read_snapshot(
    directory: &Path,
    expected_root: Option<&Path>,
) -> Result<(RecoverySnapshot, SceneDocument)> {
    let directory = canonical_directory(directory)?;
    let manifest_path = within_directory(&directory, &directory.join(MANIFEST_FILE))?;
    let bytes = read_limited(&manifest_path, MAX_MANIFEST_BYTES)?;
    let manifest: RecoveryManifest = serde_json::from_slice(&bytes)?;
    if manifest.schema_version != RECOVERY_SCHEMA_VERSION {
        return Err(invalid(format!(
            "unsupported schema version {}",
            manifest.schema_version
        )));
    }
    let id = uuid::Uuid::parse_str(&manifest.snapshot_id)
        .map_err(|_| invalid("snapshot ID is not a UUID"))?;
    if directory.file_name().and_then(|value| value.to_str()) != Some(id.to_string().as_str()) {
        return Err(invalid("snapshot ID does not match its directory"));
    }
    if !manifest.project_root.is_absolute()
        || !manifest.original_asset_base.is_absolute()
        || manifest
            .original_scene_path
            .as_ref()
            .is_some_and(|path| !path.is_absolute())
    {
        return Err(invalid("restoration metadata must use absolute paths"));
    }
    let project_root = canonical_directory(&manifest.project_root)?;
    if let Some(expected) = expected_root
        && project_root != canonical_directory(expected)?
    {
        return Err(invalid("snapshot belongs to another project"));
    }
    let store = store_directory(&project_root, false)?
        .ok_or_else(|| invalid("snapshot storage is missing"))?;
    if directory.parent() != Some(store.as_path()) {
        return Err(invalid(
            "snapshot is outside this project's recovery storage",
        ));
    }
    if !valid_digest(&manifest.authoring_fingerprint) || !valid_digest(&manifest.scene_sha256) {
        return Err(invalid("manifest contains an invalid content digest"));
    }
    let scene_path = scene_in_directory(&directory, &manifest.scene_file)?;
    let bytes = read_limited(&scene_path, MAX_SCENE_BYTES)?;
    if !sha256(&bytes).eq_ignore_ascii_case(&manifest.scene_sha256) {
        return Err(invalid(
            "snapshot scene checksum does not match its manifest",
        ));
    }
    let file = SceneFileDocument::from_json(
        std::str::from_utf8(&bytes).map_err(|_| invalid("snapshot scene is not UTF-8"))?,
    )?;
    validate_animation_sources(&file, &directory)?;
    let document = file.hydrate(&directory)?;
    validate_native_sources(&document, &directory)?;
    crate::project::terrain_assets::authenticated_package_files(&document, &directory)?;
    Ok((
        RecoverySnapshot {
            directory,
            manifest,
        },
        document,
    ))
}

/// Write a new snapshot without changing the session, formal scene or any older
/// recovery. Incomplete directories are intentionally retained but never listed.
pub async fn create(project_root: &Path, session: &EditorSession) -> Result<RecoverySnapshot> {
    let authoring_fingerprint = fingerprint(session)?;
    let project_root = canonical_directory(project_root)?;
    let original_asset_base = std::path::absolute(&session.asset_base)?;
    let original_scene_path = session.path.as_ref().map(std::path::absolute).transpose()?;
    let store = store_directory(&project_root, true)?.expect("create prepares storage");
    let snapshot_id = uuid::Uuid::new_v4().to_string();
    let directory = store.join(&snapshot_id);
    fs::create_dir(&directory)?;
    let directory = within_directory(&store, &directory)?;
    let scene_path = directory.join(SCENE_FILE);
    let (saved, loaded) = workflow::save(session.clone(), scene_path.clone()).await?;
    drop((saved, loaded));

    // Validate the published resource references from the recovery directory,
    // independently of the original runtime's handles and source-path metadata.
    let bytes = read_limited(&scene_path, MAX_SCENE_BYTES)?;
    let file = SceneFileDocument::from_json(
        std::str::from_utf8(&bytes).map_err(|_| invalid("snapshot scene is not UTF-8"))?,
    )?;
    validate_animation_sources(&file, &directory)?;
    let document = file.hydrate(&directory)?;
    validate_native_sources(&document, &directory)?;
    crate::project::terrain_assets::authenticated_package_files(&document, &directory)?;
    let validation = workflow::instantiate_document(&document, &directory).await?;
    drop(validation);
    let saved_at_unix_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| invalid("system clock precedes the Unix epoch"))?
            .as_millis(),
    )
    .map_err(|_| invalid("snapshot timestamp is out of range"))?;
    let manifest = RecoveryManifest {
        schema_version: RECOVERY_SCHEMA_VERSION,
        snapshot_id,
        original_scene_path,
        original_asset_base,
        project_root,
        saved_at_unix_ms,
        scene_file: SCENE_FILE.into(),
        authoring_fingerprint,
        scene_sha256: sha256(&bytes),
        selected_node: session.selected.clone(),
    };
    let encoded = serde_json::to_vec_pretty(&manifest)?;
    if encoded.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(invalid("recovery manifest exceeds its size limit"));
    }
    let staged = directory.join("manifest.pending.json");
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&staged)?;
    file.write_all(&encoded)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&staged, directory.join(MANIFEST_FILE))?;
    Ok(RecoverySnapshot {
        directory,
        manifest,
    })
}

/// Discover complete valid snapshots, newest first. A damaged entry never hides
/// another recovery; no file or directory is removed by discovery.
pub fn list(project_root: &Path) -> Result<Vec<RecoverySnapshot>> {
    let project_root = canonical_directory(project_root)?;
    let Some(store) = store_directory(&project_root, false)? else {
        return Ok(Vec::new());
    };
    let mut snapshots = Vec::new();
    for entry in fs::read_dir(&store)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                log::warn!("Could not inspect a recovery entry: {error}");
                continue;
            }
        };
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_dir() || kind.is_symlink() || !entry.path().join(MANIFEST_FILE).exists() {
            continue;
        }
        match read_snapshot(&entry.path(), Some(&project_root)) {
            Ok((snapshot, _)) => snapshots.push(snapshot),
            Err(error) => log::warn!(
                "Ignoring incomplete or invalid recovery {}: {error}",
                entry.path().display()
            ),
        }
    }
    snapshots.sort_by(|left, right| {
        right
            .manifest
            .saved_at_unix_ms
            .cmp(&left.manifest.saved_at_unix_ms)
            .then_with(|| right.manifest.snapshot_id.cmp(&left.manifest.snapshot_id))
    });
    Ok(snapshots)
}

/// Reopen a checked snapshot as dirty authoring state. Its formal destination is
/// remembered, but only an explicit later Save may write that destination.
pub async fn restore(snapshot: &RecoverySnapshot) -> Result<(EditorSession, LoadedScene)> {
    // Re-read disk instead of trusting potentially stale UI list metadata.
    let (snapshot, mut document) = read_snapshot(&snapshot.directory, None)?;
    // An independently owned snapshot remains editable if the original source
    // directory was removed. Keep the formal destination, but do not recreate
    // the missing directory merely to interpret relative resource paths.
    let asset_base =
        crate::project::assets::ordinary_path(if snapshot.manifest.original_asset_base.is_dir() {
            snapshot.manifest.original_asset_base.clone()
        } else {
            snapshot.directory.clone()
        });
    crate::assets::browser::rebase_sources(&mut document, &snapshot.directory, &asset_base)?;
    crate::project::terrain_assets::rebase_metadata(
        &mut document,
        &snapshot.directory,
        &asset_base,
    )?;
    document.rebase_assets(&snapshot.directory, &asset_base)?;
    let loaded = workflow::instantiate_document(&document, &asset_base).await?;
    let mut session = EditorSession::from_document(document, asset_base, None)?;
    session.path = snapshot.manifest.original_scene_path;
    session.selected = snapshot.manifest.selected_node.filter(|selected| {
        session
            .document
            .nodes
            .iter()
            .any(|node| &node.id == selected)
    });
    Ok((session, loaded))
}

/// A recovery that a cleanup review will keep, together with its reason.
#[derive(Clone, Debug)]
pub struct RetainedSnapshot {
    pub snapshot: RecoverySnapshot,
    pub reason: String,
}

/// A read-only deletion proposal. Applying it rechecks both disk contents and
/// the caller's current resource references; callers cannot add unseen targets.
#[derive(Clone, Debug)]
pub struct CleanupPlan {
    project_root: PathBuf,
    candidates: Vec<RecoverySnapshot>,
    retained: Vec<RetainedSnapshot>,
    total_bytes: u64,
    identities: BTreeMap<PathBuf, SnapshotFiles>,
}

impl CleanupPlan {
    #[must_use]
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    #[must_use]
    pub fn candidates(&self) -> &[RecoverySnapshot] {
        &self.candidates
    }

    #[must_use]
    pub fn retained(&self) -> &[RetainedSnapshot] {
        &self.retained
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// A batch can partially succeed, for example when a file becomes locked.
/// Skipped entries include the reason; failed entries are never retried blindly.
#[derive(Clone, Debug, Default)]
pub struct CleanupReport {
    pub deleted: Vec<PathBuf>,
    pub skipped: Vec<(PathBuf, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OwnedFile {
    relative: PathBuf,
    bytes: u64,
    digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SnapshotFiles {
    files: Vec<OwnedFile>,
    directories: BTreeSet<PathBuf>,
}

impl SnapshotFiles {
    fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Junctions and other reparse points need not report is_symlink().
        metadata.file_attributes() & 0x400 != 0 || metadata.file_type().is_symlink()
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn unlinked_directory(path: &Path) -> Result<PathBuf> {
    let metadata = fs::symlink_metadata(path)?;
    if is_link(&metadata) || !metadata.is_dir() {
        return Err(invalid(format!(
            "cleanup requires an ordinary directory: {}",
            path.display()
        )));
    }
    canonical_directory(path)
}

fn cleanup_store(project_root: &Path) -> Result<Option<PathBuf>> {
    let root = unlinked_directory(project_root)?;
    let mut current = root.clone();
    for name in [".myth-editor", "recovery"] {
        current.push(name);
        match fs::symlink_metadata(&current) {
            Ok(_) => (),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        let checked = unlinked_directory(&current)?;
        if checked != current || !checked.starts_with(&root) {
            return Err(invalid(
                "cleanup storage redirects outside its expected path",
            ));
        }
    }
    Ok(Some(current))
}

/// Resolve existing aliases, including aliases whose final file is missing.
/// Ambiguous or inaccessible paths abort cleanup instead of losing protection.
fn protection_path(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err(invalid("cleanup protection paths must be absolute"));
    }
    let mut current = path.to_path_buf();
    let mut tail = Vec::new();
    loop {
        match fs::canonicalize(&current) {
            Ok(mut resolved) => {
                for part in tail.iter().rev() {
                    resolved.push(part);
                }
                return Ok(resolved);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let name = current
                    .file_name()
                    .ok_or_else(|| invalid("could not resolve a cleanup protection path"))?
                    .to_os_string();
                tail.push(name);
                if !current.pop() {
                    return Err(invalid("could not resolve a cleanup protection path"));
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn checked_snapshot_files(
    root: &Path,
    directory: &Path,
) -> Result<(RecoverySnapshot, SceneDocument, SnapshotFiles)> {
    let store = cleanup_store(root)?.ok_or_else(|| invalid("recovery storage is missing"))?;
    if directory.parent() != Some(store.as_path()) {
        return Err(invalid(
            "cleanup target is outside the project recovery storage",
        ));
    }
    let directory = unlinked_directory(directory)?;
    if directory.parent() != Some(store.as_path()) {
        return Err(invalid(
            "cleanup target is not an independent snapshot directory",
        ));
    }
    let (snapshot, document) = read_snapshot(&directory, Some(root))?;
    let mut expected = BTreeSet::from([PathBuf::from(MANIFEST_FILE), PathBuf::from(SCENE_FILE)]);
    let mut directories = BTreeSet::new();
    for relative in
        crate::project::terrain_assets::authenticated_package_files(&document, &directory)?
    {
        for parent in relative
            .ancestors()
            .skip(1)
            .filter(|p| !p.as_os_str().is_empty())
        {
            directories.insert(parent.to_path_buf());
        }
        expected.insert(relative);
    }
    for source in SceneFileDocument::read_from_file(snapshot.scene_path())?
        .animation_sources()
        .values()
    {
        let relative = PathBuf::from(&source.uri);
        for parent in relative
            .ancestors()
            .skip(1)
            .filter(|p| !p.as_os_str().is_empty())
        {
            directories.insert(parent.to_path_buf());
        }
        expected.insert(relative);
    }
    for asset in document.assets.values() {
        let (AssetDocument::Geometry(GeometryDocument::Native { uri, .. })
        | AssetDocument::Texture(TextureDocument::Native { uri, .. })) = asset
        else {
            continue;
        };
        let relative = PathBuf::from(uri);
        for parent in relative
            .ancestors()
            .skip(1)
            .filter(|p| !p.as_os_str().is_empty())
        {
            directories.insert(parent.to_path_buf());
        }
        expected.insert(relative);
    }
    let mut pending = vec![directory.clone()];
    let mut files = Vec::new();
    let mut found_directories = BTreeSet::new();
    while let Some(parent) = pending.pop() {
        for entry in fs::read_dir(parent)? {
            let entry = entry?;
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            if is_link(&metadata) {
                return Err(invalid(
                    "cleanup refuses links or reparse points inside snapshots",
                ));
            }
            within_directory(&directory, &path)?;
            let relative = path
                .strip_prefix(&directory)
                .map_err(|_| invalid("cleanup file escapes its snapshot"))?
                .to_path_buf();
            if metadata.is_dir() && directories.contains(&relative) {
                found_directories.insert(relative);
                pending.push(path);
            } else if metadata.is_file() && expected.remove(&relative) {
                let mut file = fs::File::open(&path)?;
                let mut hash = Sha256::new();
                let mut bytes = 0_u64;
                let mut buffer = vec![0_u8; 64 * 1024];
                loop {
                    let read = file.read(&mut buffer)?;
                    if read == 0 {
                        break;
                    }
                    hash.update(&buffer[..read]);
                    bytes += read as u64;
                }
                files.push(OwnedFile {
                    relative,
                    bytes,
                    digest: format!("{:x}", hash.finalize()),
                });
            } else {
                return Err(invalid(format!(
                    "snapshot contains an unknown file or directory: {}",
                    relative.display()
                )));
            }
        }
    }
    if !expected.is_empty() || found_directories != directories {
        return Err(invalid("cleanup snapshot is missing owned resource files"));
    }
    files.sort_by(|left, right| left.relative.cmp(&right.relative));
    Ok((snapshot, document, SnapshotFiles { files, directories }))
}

fn snapshot_references(
    snapshot: &RecoverySnapshot,
    document: &SceneDocument,
) -> Result<Vec<PathBuf>> {
    let mut references = Vec::new();
    for path in crate::project::terrain_assets::protection_paths(document, &snapshot.directory)? {
        references.push(protection_path(&path)?);
    }
    for source in SceneFileDocument::read_from_file(snapshot.scene_path())?
        .animation_sources()
        .values()
    {
        references.push(protection_path(Path::new(&resolve_asset_uri(
            &snapshot.directory,
            &source.uri,
        )?))?);
    }
    for asset in document.assets.values() {
        let mut failure = None;
        asset.clone().visit_uris_mut(&mut |uri| {
            if failure.is_some() || uri.starts_with("http://") || uri.starts_with("https://") {
                return;
            }
            match resolve_asset_uri(&snapshot.directory, uri)
                .and_then(|path| protection_path(Path::new(&path)))
            {
                Ok(path) => references.push(path),
                Err(error) => failure = Some(error),
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
    }
    if let Some(path) = &snapshot.manifest.original_scene_path {
        references.push(protection_path(path)?);
    }
    references.push(protection_path(&snapshot.manifest.original_asset_base)?);
    Ok(references)
}

fn cleanup_protections(
    snapshots: &[RecoverySnapshot],
    protected_paths: &[PathBuf],
) -> Result<BTreeMap<PathBuf, String>> {
    let protected_paths = protected_paths
        .iter()
        .map(|path| protection_path(path))
        .collect::<Result<Vec<_>>>()?;
    let mut protected = BTreeMap::new();
    for snapshot in snapshots {
        if protected_paths
            .iter()
            .any(|path| path.starts_with(&snapshot.directory))
        {
            protected.insert(
                snapshot.directory.clone(),
                "Referenced by the current scene, saved state or undo/redo history".into(),
            );
        }
    }
    // Even an older recovery can refer to another recovery's external resources.
    // Keeping both is safer than relying on a deletion order to break that link.
    for source in snapshots {
        let (_, document) = read_snapshot(&source.directory, None)?;
        for reference in snapshot_references(source, &document)? {
            for target in snapshots {
                if source.directory != target.directory && reference.starts_with(&target.directory)
                {
                    protected
                        .entry(target.directory.clone())
                        .or_insert_with(|| {
                            format!("Referenced by recovery {}", source.manifest.snapshot_id)
                        });
                }
            }
        }
    }
    Ok(protected)
}

fn plan_cleanup(
    root: &Path,
    protected_paths: &[PathBuf],
    keep: Option<usize>,
    selected: Option<&RecoverySnapshot>,
) -> Result<CleanupPlan> {
    let project_root = unlinked_directory(root)?;
    // Refuse redirecting storage even when discovery would simply skip it.
    let _ = cleanup_store(&project_root)?;
    let snapshots = list(&project_root)?;
    let protections = cleanup_protections(&snapshots, protected_paths)?;
    let mut plan = CleanupPlan {
        project_root,
        candidates: Vec::new(),
        retained: Vec::new(),
        total_bytes: 0,
        identities: BTreeMap::new(),
    };
    let selected = selected
        .map(|snapshot| checked_snapshot_files(&plan.project_root, &snapshot.directory))
        .transpose()?
        .map(|(snapshot, _, _)| snapshot.directory);
    let mut per_scene = BTreeMap::<PathBuf, usize>::new();
    for snapshot in snapshots {
        let reason = if let Some(selected) = &selected {
            (selected != &snapshot.directory).then(|| "Not selected for deletion".into())
        } else if let Some(path) = &snapshot.manifest.original_scene_path {
            let ordinal = per_scene.entry(protection_path(path)?).or_default();
            *ordinal += 1;
            (*ordinal <= keep.unwrap_or(1))
                .then(|| "Among the newest recoveries for this scene".into())
        } else {
            Some("Unsaved scene has no stable identity; retained conservatively".into())
        };
        let reason = protections.get(&snapshot.directory).cloned().or(reason);
        if let Some(reason) = reason {
            plan.retained.push(RetainedSnapshot { snapshot, reason });
            continue;
        }
        match checked_snapshot_files(&plan.project_root, &snapshot.directory) {
            Ok((snapshot, _, files)) => {
                plan.total_bytes = plan.total_bytes.saturating_add(files.bytes());
                plan.identities.insert(snapshot.directory.clone(), files);
                plan.candidates.push(snapshot);
            }
            Err(error) => plan.retained.push(RetainedSnapshot {
                snapshot,
                reason: error.to_string(),
            }),
        }
    }
    Ok(plan)
}

/// Propose keeping at least the newest `keep` snapshots per formal scene path.
/// Unsaved scenes have no stable session ID in schema 1, so none are grouped or
/// automatically pruned. Incomplete and unrecognized directories are untouched.
pub fn plan_keep_latest(
    root: &Path,
    protected_paths: &[PathBuf],
    keep: usize,
) -> Result<CleanupPlan> {
    if keep == 0 {
        return Err(invalid("cleanup must keep at least one recovery per scene"));
    }
    plan_cleanup(root, protected_paths, Some(keep), None)
}

/// Propose deleting one explicitly selected snapshot, including an unsaved one.
/// Live references and undo history protect it even from an explicit deletion.
pub fn plan_delete(
    root: &Path,
    protected_paths: &[PathBuf],
    snapshot: &RecoverySnapshot,
) -> Result<CleanupPlan> {
    plan_cleanup(root, protected_paths, None, Some(snapshot))
}

fn remove_snapshot_files(
    root: &Path,
    snapshot: &RecoverySnapshot,
    files: &SnapshotFiles,
) -> Result<()> {
    // No recursive delete: remove only the exact, previously inspected files,
    // then empty owned directories. Newly added files can never be swept up.
    for file in &files.files {
        let store = cleanup_store(root)?.ok_or_else(|| invalid("recovery storage is missing"))?;
        if unlinked_directory(&snapshot.directory)?.parent() != Some(store.as_path()) {
            return Err(invalid("cleanup snapshot moved outside recovery storage"));
        }
        let path = snapshot.directory.join(&file.relative);
        for ancestor in file
            .relative
            .ancestors()
            .skip(1)
            .filter(|p| !p.as_os_str().is_empty())
        {
            unlinked_directory(&snapshot.directory.join(ancestor))?;
        }
        let metadata = fs::symlink_metadata(&path)?;
        if is_link(&metadata) || !metadata.is_file() {
            return Err(invalid("cleanup file changed into a link or non-file"));
        }
        within_directory(&snapshot.directory, &path)?;
        fs::remove_file(path)?;
    }
    let mut directories: Vec<_> = files.directories.iter().collect();
    directories.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
    for relative in directories {
        let path = snapshot.directory.join(relative);
        unlinked_directory(&path)?;
        within_directory(&snapshot.directory, &path)?;
        fs::remove_dir(path)?;
    }
    unlinked_directory(&snapshot.directory)?;
    fs::remove_dir(&snapshot.directory)?;
    Ok(())
}

/// Apply only a reviewed plan. Supply fresh session/history protection paths at
/// confirmation time. The caller must serialize this operation with authoring
/// changes and snapshot creation. Content changed since review is skipped.
pub fn apply_cleanup(plan: &CleanupPlan, protected_paths: &[PathBuf]) -> Result<CleanupReport> {
    let _ = cleanup_store(&plan.project_root)?;
    let snapshots = list(&plan.project_root)?;
    let protections = cleanup_protections(&snapshots, protected_paths)?;
    let mut report = CleanupReport::default();
    let mut ready = Vec::new();
    // Validate the entire batch before its first deletion, so later checks never
    // depend on resource files that this same batch has already removed.
    for snapshot in &plan.candidates {
        if let Some(reason) = protections.get(&snapshot.directory) {
            report
                .skipped
                .push((snapshot.directory.clone(), reason.clone()));
            continue;
        }
        match checked_snapshot_files(&plan.project_root, &snapshot.directory) {
            Ok((current, _, files)) if plan.identities.get(&snapshot.directory) == Some(&files) => {
                ready.push((current, files));
            }
            Ok(_) => report.skipped.push((
                snapshot.directory.clone(),
                "Snapshot contents changed after cleanup review".into(),
            )),
            Err(error) => report
                .skipped
                .push((snapshot.directory.clone(), error.to_string())),
        }
    }
    for (snapshot, files) in ready {
        match remove_snapshot_files(&plan.project_root, &snapshot, &files) {
            Ok(()) => report.deleted.push(snapshot.directory),
            Err(error) => report.skipped.push((
                snapshot.directory,
                format!("Cleanup stopped and may be incomplete: {error}"),
            )),
        }
    }
    Ok(report)
}
