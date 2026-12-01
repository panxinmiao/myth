use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use crate::{
    LoadedScene, Result, SceneDocument, SceneFileDocument, SceneIoError, SceneSaveOptions,
    resolve_asset_uri,
};

impl SceneDocument {
    /// Read and validate authored data, including referenced native animation
    /// arrays. Geometry and texture assets remain unloaded. For description-only
    /// inspection use SceneFileDocument::read_from_file.
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        SceneFileDocument::read_from_file(path)?.hydrate(parent_directory(path))
    }

    /// Write this document as authored. Relative asset URIs are interpreted
    /// relative to the destination. For a loaded scene use LoadedScene's save
    /// method, which also rebases URIs when saving to a different directory.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_to_file_with_options(path, &SceneSaveOptions::default())
    }

    /// Native animation is the default. Inline is an explicit, self-contained
    /// JSON export policy and remains subject to the description size limit.
    pub fn save_to_file_with_options(
        &self,
        path: impl AsRef<Path>,
        options: &SceneSaveOptions,
    ) -> Result<()> {
        let path = path.as_ref();
        let directory = native_asset_directory(path)?;
        let mut files = std::collections::BTreeMap::new();
        let stored = crate::animation_storage::stage_animation_document(
            self,
            &directory,
            &mut files,
            options.animation_storage,
        )?;
        let json = stored.to_json()?;
        if !files.is_empty() {
            fs::create_dir_all(&directory)?;
        }
        for (file, bytes) in files {
            crate::owned::write_content_file(&file, &bytes)?;
        }
        atomic_write(path, json.as_bytes())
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
        let document = SceneFileDocument::read_from_file(path)?
            .hydrate_async(parent_directory(path))
            .await?;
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
                        let mut source = normalize_path(Path::new(&source));
                        if Path::new(uri).is_absolute() {
                            source = anchor_to_asset_base(source, &old_base);
                        }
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
        self.save_to_file_with_options(path, &SceneSaveOptions::default())
    }

    pub fn save_to_file_with_options(
        &mut self,
        path: impl AsRef<Path>,
        options: &SceneSaveOptions,
    ) -> Result<()> {
        crate::save_scene_to_file_with_options(
            &self.scene,
            &self.assets,
            &mut self.bindings,
            &self.asset_base,
            path,
            options,
        )
    }
}

pub(crate) fn native_asset_directory(path: &Path) -> Result<PathBuf> {
    let destination = absolute_directory(parent_directory(path))?;
    let mut filename = path
        .file_name()
        .ok_or_else(|| SceneIoError::Invalid("scene destination has no filename".into()))?
        .to_os_string();
    filename.push(".assets");
    Ok(destination.join(filename))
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

// An absolute URI may spell the scene directory through an alias, such as
// /var rather than /private/var. Keep the authored suffix, including links
// and assets which do not yet exist, relative to that directory.
fn anchor_to_asset_base(source: PathBuf, base: &Path) -> PathBuf {
    if source.starts_with(base) {
        return source;
    }
    let mut prefix = PathBuf::new();
    let mut suffix = source.components();
    while let Some(component) = suffix.next() {
        prefix.push(component.as_os_str());
        if !suffix.as_path().as_os_str().is_empty()
            && same_file::is_same_file(&prefix, base).unwrap_or(false)
            && fs::symlink_metadata(&prefix).is_ok_and(|meta| meta.is_dir())
        {
            return base.join(suffix.as_path());
        }
    }
    source
}

fn relative_path(source: &Path, base: &Path) -> PathBuf {
    let source: Vec<_> = source.components().collect();
    let base: Vec<_> = base.components().collect();
    if source.first() != base.first() {
        return source.iter().collect();
    }
    let mut shared = 0;
    for (left, right) in source.iter().zip(&base) {
        if left != right {
            // Preserve authored symlinks. Plain directory names can refer to the
            // same directory through different capitalization or a short name.
            let source_prefix = source[..=shared].iter().collect::<PathBuf>();
            let base_prefix = base[..=shared].iter().collect::<PathBuf>();
            if !same_file::is_same_file(&source_prefix, &base_prefix).unwrap_or(false)
                || !fs::symlink_metadata(source_prefix).is_ok_and(|meta| meta.is_dir())
            {
                break;
            }
        }
        shared += 1;
    }
    let mut result = PathBuf::new();
    for _ in &base[shared..] {
        result.push("..");
    }
    for part in &source[shared..] {
        result.push(part.as_os_str());
    }
    result
}
