//! Application-owned harvest/delete state. Immutable terrain packages never
//! contain these records, and unloading renderer resources does not remove them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use myth_terrain::content::{ContentManifest, ContentSuppressionSnapshot};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

const FORMAT: &str = "myth-terrain-content-state";
const VERSION: u32 = 1;
const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Compatibility is exact. A changed recipe requires an application migration
/// to a new state store; an old object's state is never silently reassigned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerrainContentStateKey {
    pub instance_id: Uuid,
    pub dataset_id: String,
    pub namespace: Uuid,
    pub recipe_version: u32,
    pub recipe_hash: String,
}

impl TerrainContentStateKey {
    pub fn from_linear_manifest(
        instance_id: Uuid,
        manifest: &myth_terrain::linear_content::LinearManifest,
    ) -> Result<Self> {
        manifest
            .validate()
            .map_err(|_| TerrainContentStateError::Invalid("invalid linear manifest"))?;
        let result = Self {
            instance_id,
            dataset_id: manifest.dataset_id.clone(),
            namespace: canonical_uuid(&manifest.namespace)?,
            recipe_version: manifest.version,
            recipe_hash: manifest.source_sha256.clone(),
        };
        result.validate()?;
        Ok(result)
    }
    pub fn from_manifest(instance_id: Uuid, manifest: &ContentManifest) -> Result<Self> {
        manifest
            .validate()
            .map_err(|_| TerrainContentStateError::Invalid("invalid content manifest"))?;
        let result = Self {
            instance_id,
            dataset_id: manifest.dataset_id.clone(),
            namespace: canonical_uuid(&manifest.recipe.namespace)?,
            recipe_version: manifest.recipe.version,
            recipe_hash: manifest.recipe_hash.clone(),
        };
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<()> {
        if self.instance_id.is_nil() || self.namespace.is_nil() || self.recipe_version == 0 {
            return Err(TerrainContentStateError::Invalid(
                "invalid state identity/version",
            ));
        }
        canonical_uuid(&self.dataset_id)?;
        validate_hash(&self.recipe_hash)
    }
}

/// Limits apply to the complete save, including currently unloaded instances.
#[derive(Debug, Clone, Copy)]
pub struct TerrainContentStateLimits {
    pub max_file_bytes: usize,
    pub max_namespaces: usize,
    pub max_suppressed_objects: usize,
}

impl Default for TerrainContentStateLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 16 * 1024 * 1024,
            max_namespaces: 1024,
            max_suppressed_objects: 100_000,
        }
    }
}

impl TerrainContentStateLimits {
    fn validate(self) -> Result<()> {
        if self.max_file_bytes == 0
            || self.max_file_bytes > MAX_FILE_BYTES
            || self.max_namespaces == 0
            || self.max_namespaces > 65_536
            || self.max_suppressed_objects > 1_000_000
        {
            return Err(TerrainContentStateError::Limit("invalid state limits"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum TerrainContentStateError {
    Invalid(&'static str),
    Incompatible,
    Unbound,
    Limit(&'static str),
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl fmt::Display for TerrainContentStateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Limit(message) => formatter.write_str(message),
            Self::Incompatible => formatter.write_str(
                "terrain content state recipe/dataset mismatch; explicit migration is required",
            ),
            Self::Unbound => formatter.write_str("terrain content state namespace is not bound"),
            Self::Json(error) => write!(formatter, "invalid terrain content state: {error}"),
            Self::Io(error) => write!(formatter, "terrain content state IO: {error}"),
        }
    }
}

impl std::error::Error for TerrainContentStateError {}
impl From<std::io::Error> for TerrainContentStateError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<serde_json::Error> for TerrainContentStateError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}
type Result<T> = std::result::Result<T, TerrainContentStateError>;

#[derive(Debug, Clone)]
struct Entry {
    key: TerrainContentStateKey,
    suppressed: BTreeSet<String>,
}

#[derive(Debug, Clone, Default)]
pub struct TerrainContentState {
    entries: BTreeMap<(Uuid, Uuid), Entry>,
    suppressed_count: usize,
}

impl TerrainContentState {
    /// Bind once before using a renderer snapshot. Rebinding the same source is
    /// idempotent; a source-rule upgrade fails without changing existing state.
    pub fn bind(
        &mut self,
        key: TerrainContentStateKey,
        limits: TerrainContentStateLimits,
    ) -> Result<()> {
        limits.validate()?;
        key.validate()?;
        if let Some(existing) = self.entries.get(&(key.instance_id, key.namespace)) {
            if existing.key != key {
                return Err(TerrainContentStateError::Incompatible);
            }
            return Ok(());
        }
        if self.entries.len() >= limits.max_namespaces {
            return Err(TerrainContentStateError::Limit(
                "too many content state namespaces",
            ));
        }
        self.entries.insert(
            (key.instance_id, key.namespace),
            Entry {
                key,
                suppressed: BTreeSet::new(),
            },
        );
        Ok(())
    }

    pub fn bind_manifest(
        &mut self,
        instance_id: Uuid,
        manifest: &ContentManifest,
        limits: TerrainContentStateLimits,
    ) -> Result<TerrainContentStateKey> {
        let key = TerrainContentStateKey::from_manifest(instance_id, manifest)?;
        self.bind(key.clone(), limits)?;
        Ok(key)
    }
    pub fn bind_linear_manifest(
        &mut self,
        instance_id: Uuid,
        manifest: &myth_terrain::linear_content::LinearManifest,
        limits: TerrainContentStateLimits,
    ) -> Result<TerrainContentStateKey> {
        let key = TerrainContentStateKey::from_linear_manifest(instance_id, manifest)?;
        self.bind(key.clone(), limits)?;
        Ok(key)
    }

    fn entry(&self, key: &TerrainContentStateKey) -> Result<&Entry> {
        let entry = self
            .entries
            .get(&(key.instance_id, key.namespace))
            .ok_or(TerrainContentStateError::Unbound)?;
        if entry.key != *key {
            return Err(TerrainContentStateError::Incompatible);
        }
        Ok(entry)
    }

    /// Returns true only when this call changes the saved world state.
    pub fn suppress(
        &mut self,
        key: &TerrainContentStateKey,
        object_id: &str,
        limits: TerrainContentStateLimits,
    ) -> Result<bool> {
        limits.validate()?;
        validate_hash(object_id)?;
        let entry = self.entry(key)?;
        if entry.suppressed.contains(object_id) {
            return Ok(false);
        }
        if self.suppressed_count >= limits.max_suppressed_objects {
            return Err(TerrainContentStateError::Limit(
                "too many suppressed content objects",
            ));
        }
        self.entries
            .get_mut(&(key.instance_id, key.namespace))
            .expect("validated entry")
            .suppressed
            .insert(object_id.to_owned());
        self.suppressed_count += 1;
        Ok(true)
    }

    pub fn restore(&mut self, key: &TerrainContentStateKey, object_id: &str) -> Result<bool> {
        validate_hash(object_id)?;
        self.entry(key)?;
        let removed = self
            .entries
            .get_mut(&(key.instance_id, key.namespace))
            .expect("validated entry")
            .suppressed
            .remove(object_id);
        self.suppressed_count -= usize::from(removed);
        Ok(removed)
    }

    pub fn is_suppressed(&self, key: &TerrainContentStateKey, object_id: &str) -> Result<bool> {
        validate_hash(object_id)?;
        Ok(self.entry(key)?.suppressed.contains(object_id))
    }

    /// This immutable view can outlive unloads and be passed to the renderer.
    /// Future mutations create a different snapshot rather than editing it.
    pub fn snapshot(&self, key: &TerrainContentStateKey) -> Result<ContentSuppressionSnapshot> {
        let entry = self.entry(key)?;
        Ok(ContentSuppressionSnapshot {
            instance_id: key.instance_id,
            dataset_id: key.dataset_id.clone(),
            namespace: key.namespace,
            recipe_version: key.recipe_version,
            recipe_hash: key.recipe_hash.clone(),
            suppressed_ids: Arc::new(entry.suppressed.clone()),
        })
    }

    pub fn to_bytes(&self, limits: TerrainContentStateLimits) -> Result<Vec<u8>> {
        limits.validate()?;
        if self.entries.len() > limits.max_namespaces
            || self.suppressed_count > limits.max_suppressed_objects
        {
            return Err(TerrainContentStateError::Limit(
                "terrain content state exceeds save limits",
            ));
        }
        let wire = Wire {
            format: FORMAT.into(),
            version: VERSION,
            namespaces: self.entries.values().map(WireEntry::from).collect(),
        };
        let mut writer = BoundedWriter {
            bytes: Vec::new(),
            max: limits.max_file_bytes,
        };
        serde_json::to_writer(&mut writer, &wire)?;
        Ok(writer.bytes)
    }

    pub fn from_bytes(bytes: &[u8], limits: TerrainContentStateLimits) -> Result<Self> {
        limits.validate()?;
        if bytes.len() > limits.max_file_bytes {
            return Err(TerrainContentStateError::Limit(
                "terrain content state file is too large",
            ));
        }
        let wire: Wire = serde_json::from_slice(bytes)?;
        if wire.format != FORMAT || wire.version != VERSION {
            return Err(TerrainContentStateError::Invalid(
                "unsupported terrain content state format/version",
            ));
        }
        if wire.namespaces.len() > limits.max_namespaces {
            return Err(TerrainContentStateError::Limit(
                "too many content state namespaces",
            ));
        }
        let mut result = Self::default();
        for entry in wire.namespaces {
            let key = TerrainContentStateKey {
                instance_id: canonical_uuid(&entry.instance_id)?,
                dataset_id: entry.dataset_id,
                namespace: canonical_uuid(&entry.namespace)?,
                recipe_version: entry.recipe_version,
                recipe_hash: entry.recipe_hash,
            };
            if result
                .entries
                .contains_key(&(key.instance_id, key.namespace))
            {
                return Err(TerrainContentStateError::Invalid(
                    "duplicate content state namespace",
                ));
            }
            result.bind(key.clone(), limits)?;
            for object_id in entry.suppressed_ids {
                if !result.suppress(&key, &object_id, limits)? {
                    return Err(TerrainContentStateError::Invalid(
                        "duplicate suppressed object identity",
                    ));
                }
            }
        }
        Ok(result)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(
        path: impl AsRef<std::path::Path>,
        limits: TerrainContentStateLimits,
    ) -> Result<Self> {
        use std::io::Read;
        limits.validate()?;
        let file = std::fs::File::open(path)?;
        let mut bytes = Vec::new();
        file.take((limits.max_file_bytes + 1) as u64)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes, limits)
    }

    /// Validate and sync a unique sibling temporary file before atomically
    /// replacing the save. A failed write/replace preserves the previous file.
    /// Requires an existing destination directory. Byte APIs support browser IO.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_atomic(
        &self,
        path: impl AsRef<std::path::Path>,
        limits: TerrainContentStateLimits,
    ) -> Result<()> {
        use std::io::Write;
        let bytes = self.to_bytes(limits)?;
        atomic_write_with(path.as_ref(), |file| file.write_all(&bytes))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn atomic_write_with(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> Result<()> {
    if path.file_name().is_none() {
        return Err(TerrainContentStateError::Invalid(
            "state destination must name a file",
        ));
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let temporary = parent.join(format!(".myth-terrain-state-{}.tmp", Uuid::new_v4()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> std::io::Result<()> {
        write(&mut file)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}

fn canonical_uuid(value: &str) -> Result<Uuid> {
    let id = Uuid::parse_str(value).map_err(|_| {
        TerrainContentStateError::Invalid("state identity must be a canonical non-nil UUID")
    })?;
    if id.is_nil() || id.to_string() != value {
        return Err(TerrainContentStateError::Invalid(
            "state identity must be a canonical non-nil UUID",
        ));
    }
    Ok(id)
}
fn validate_hash(value: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(TerrainContentStateError::Invalid(
            "content identity/hash must be 64 lowercase hexadecimal characters",
        ));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    format: String,
    version: u32,
    namespaces: Vec<WireEntry>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireEntry {
    instance_id: String,
    dataset_id: String,
    namespace: String,
    recipe_version: u32,
    recipe_hash: String,
    suppressed_ids: Vec<String>,
}
impl From<&Entry> for WireEntry {
    fn from(value: &Entry) -> Self {
        Self {
            instance_id: value.key.instance_id.to_string(),
            dataset_id: value.key.dataset_id.clone(),
            namespace: value.key.namespace.to_string(),
            recipe_version: value.key.recipe_version,
            recipe_hash: value.key.recipe_hash.clone(),
            suppressed_ids: value.suppressed.iter().cloned().collect(),
        }
    }
}
struct BoundedWriter {
    bytes: Vec<u8>,
    max: usize,
}
impl std::io::Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.max.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other(
                "terrain content state file exceeds limit",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    #[test]
    fn interrupted_write_never_replaces_previous_save() {
        use std::io::Write;
        let directory = std::env::temp_dir().join(format!("myth-state-write-{}", Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("state.json");
        std::fs::write(&path, b"previous complete save").unwrap();
        assert!(
            atomic_write_with(&path, |file| {
                file.write_all(b"partial next save")?;
                Err(std::io::Error::other("injected disk write failure"))
            })
            .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"previous complete save");
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        std::fs::remove_dir_all(directory).unwrap();
    }
}
