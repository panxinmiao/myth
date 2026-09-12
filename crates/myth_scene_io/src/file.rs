use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use crate::{LoadedScene, Result, SceneDocument, SceneIoError, resolve_asset_uri};

const MAX_SCENE_FILE_BYTES: u64 = 64 * 1024 * 1024;

impl SceneDocument {
    /// Read and validate a scene description without loading its external assets.
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = fs::File::open(path)?;
        let mut json = String::new();
        file.take(MAX_SCENE_FILE_BYTES + 1)
            .read_to_string(&mut json)?;
        if json.len() as u64 > MAX_SCENE_FILE_BYTES {
            return Err(SceneIoError::Invalid(
                "scene JSON exceeds the 64 MiB limit".into(),
            ));
        }
        Self::from_json(&json)
    }

    /// Write this document as authored. Relative asset URIs are interpreted
    /// relative to the destination. For a loaded scene use LoadedScene's save
    /// method, which also rebases URIs when saving to a different directory.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let json = self.to_json()?;
        if json.len() as u64 > MAX_SCENE_FILE_BYTES {
            return Err(SceneIoError::Invalid(
                "scene JSON exceeds the 64 MiB limit".into(),
            ));
        }
        atomic_write(path.as_ref(), json.as_bytes())
    }

    /// Load into fresh scene/resource storage. An existing active scene is not
    /// involved until the caller decides to install the returned scene.
    pub async fn load_from_file(path: impl AsRef<Path>) -> Result<LoadedScene> {
        Self::load_from_file_with_registries(path, &crate::SceneRegistries::default()).await
    }

    pub async fn load_from_file_with_registries(
        path: impl AsRef<Path>,
        registries: &crate::SceneRegistries,
    ) -> Result<LoadedScene> {
        let path = path.as_ref();
        let document = Self::read_from_file(path)?;
        document
            .instantiate_with_registries(parent_directory(path), registries)
            .await
    }

    /// Relocate source references without copying or repacking source assets.
    /// Relative paths remain relative when source and destination share a root;
    /// sources on another volume use absolute paths. HTTP URIs remain unchanged.
    pub fn rebase_assets(&mut self, old_base: &Path, new_base: &Path) -> Result<()> {
        let old_base = absolute_directory(old_base)?;
        let new_base = absolute_directory(new_base)?;
        let mut staged = self.assets.clone();
        for asset in staged.values_mut() {
            let mut failure = None;
            asset.visit_uris_mut(&mut |uri| {
                if failure.is_some() || uri.starts_with("https://") || uri.starts_with("http://") {
                    return;
                }
                match resolve_asset_uri(&old_base, uri) {
                    Ok(source) => {
                        let source = normalize_path(Path::new(&source));
                        *uri = relative_path(&source, &new_base)
                            .to_string_lossy()
                            .replace('\\', "/");
                    }
                    Err(error) => failure = Some(error),
                }
            });
            if let Some(error) = failure {
                return Err(error);
            }
        }
        self.assets = staged;
        Ok(())
    }
}

impl LoadedScene {
    /// Snapshot current edits and atomically replace the destination scene file.
    /// Save As adjusts references while retaining the source metadata used by
    /// this live scene, so repeated saves do not accumulate path drift.
    pub fn save_to_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        crate::save_scene_to_file(
            &self.scene,
            &self.assets,
            &mut self.bindings,
            &self.asset_base,
            path,
        )
    }
}

pub(crate) fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub(crate) fn absolute_directory(path: &Path) -> Result<PathBuf> {
    let absolute = fs::canonicalize(path)?;
    if !absolute.is_dir() {
        return Err(SceneIoError::Invalid(
            "asset base must be a directory".into(),
        ));
    }
    // canonicalize returns Windows verbatim paths. Stored URI strings use normal
    // slashes, so remove the verbatim prefix before crossing that boundary.
    #[cfg(windows)]
    {
        let text = absolute.to_string_lossy();
        if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
            return Ok(PathBuf::from(format!("\\\\{rest}")));
        }
        if let Some(rest) = text.strip_prefix("\\\\?\\") {
            return Ok(PathBuf::from(rest));
        }
    }
    Ok(absolute)
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = parent_directory(path);
    let temp = parent.join(format!(".myth-scene-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        // Same-directory replacement: validation or write failures never truncate
        // the previous scene. Windows rename also replaces an existing file.
        fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                result.pop();
            }
            other => result.push(other.as_os_str()),
        }
    }
    result
}

fn relative_path(source: &Path, base: &Path) -> PathBuf {
    let source: Vec<_> = source.components().collect();
    let base: Vec<_> = base.components().collect();
    if source.first() != base.first() {
        return source.iter().collect();
    }
    let shared = source.iter().zip(&base).take_while(|(a, b)| a == b).count();
    let mut result = PathBuf::new();
    for _ in &base[shared..] {
        result.push("..");
    }
    for part in &source[shared..] {
        result.push(part.as_os_str());
    }
    result
}
