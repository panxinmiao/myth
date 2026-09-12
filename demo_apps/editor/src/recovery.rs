//! Immutable recovery snapshots of committed authoring documents. A manifest is
//! published only after its scene and native sidecars can be loaded independently.
//! Recovery never overwrites the user's formal scene or deletes older snapshots.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use myth_scene_io::{
    AssetDocument, GeometryDocument, LoadedScene, Result, SceneDocument, SceneIoError,
    TextureDocument,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::session::EditorSession;
use crate::workflow;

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
    let document = SceneDocument::from_json(
        std::str::from_utf8(&bytes).map_err(|_| invalid("snapshot scene is not UTF-8"))?,
    )?;
    validate_native_sources(&document, &directory)?;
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
    let document = SceneDocument::from_json(
        std::str::from_utf8(&bytes).map_err(|_| invalid("snapshot scene is not UTF-8"))?,
    )?;
    validate_native_sources(&document, &directory)?;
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
    document.rebase_assets(&snapshot.directory, &snapshot.manifest.original_asset_base)?;
    let loaded =
        workflow::instantiate_document(&document, &snapshot.manifest.original_asset_base).await?;
    let mut session =
        EditorSession::from_document(document, snapshot.manifest.original_asset_base, None)?;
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
