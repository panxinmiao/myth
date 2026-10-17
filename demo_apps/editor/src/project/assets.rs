//! Local project discovery and direct scene-source diagnostics. These functions
//! perform blocking filesystem work and can run in a background blocking task.
//! Rebuilding a relinked scene remains an isolated application transaction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use myth_scene_io::{Result, SceneDocument, SceneIoError, resolve_asset_uri};

const MAX_SCAN_ERRORS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectAssetKind {
    Model,
    Image,
    Environment,
    Lut,
    Scene,
    Shader,
    NativeGeometry,
    NativeImage,
    NativeAnimation,
    Gaussian,
    Terrain,
    TerrainSource,
}

impl ProjectAssetKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Image => "Image",
            Self::Environment => "Environment",
            Self::Lut => "3D LUT",
            Self::Scene => "Scene",
            Self::Shader => "Shader",
            Self::NativeGeometry => "Native geometry",
            Self::NativeImage => "Native image",
            Self::NativeAnimation => "Native animation",
            Self::Gaussian => "Gaussian",
            Self::Terrain => "Terrain",
            Self::TerrainSource => "Terrain source",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScanLimits {
    pub max_entries: usize,
    pub max_visited: usize,
    pub max_depth: usize,
}

impl Default for ScanLimits {
    fn default() -> Self {
        Self {
            max_entries: 10_000,
            max_visited: 50_000,
            max_depth: 32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProjectAsset {
    pub path: PathBuf,
    pub relative_path: PathBuf,
    pub kind: ProjectAssetKind,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ScanIssue {
    pub path: PathBuf,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct ProjectIndex {
    pub root: PathBuf,
    pub assets: Vec<ProjectAsset>,
    /// Filesystem entries examined, including directories and unrecognized files.
    pub visited: usize,
    /// Symbolic links and Windows reparse points deliberately excluded.
    pub skipped_links: usize,
    pub truncated: bool,
    pub errors: Vec<ScanIssue>,
}

impl ProjectIndex {
    fn issue(&mut self, path: &Path, message: String) {
        if self.errors.len() < MAX_SCAN_ERRORS {
            self.errors.push(ScanIssue {
                path: path.into(),
                message,
            });
        } else {
            self.truncated = true;
        }
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Project assets: {message}"))
}

fn is_link(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Directory junctions are reparse points too. Never traverse a junction
        // just because the portable file_type API reports it as a directory.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub(crate) fn ordinary_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(text) = path.to_str() {
            if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
                return PathBuf::from(format!("\\\\{rest}"));
            }
            if let Some(rest) = text.strip_prefix("\\\\?\\") {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

fn directory(path: &Path) -> Result<PathBuf> {
    let path = ordinary_path(fs::canonicalize(path)?);
    if !path.is_dir() {
        return Err(invalid("expected a directory"));
    }
    Ok(path)
}

fn excluded_directory(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            [".git", "target", "node_modules", ".myth-editor"]
                .iter()
                .any(|skip| name.eq_ignore_ascii_case(skip))
        })
}

fn classify(path: &Path) -> Option<ProjectAssetKind> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.ends_with(".myth-terrain-edit.json") {
        return Some(ProjectAssetKind::TerrainSource);
    }
    if name == "scene.json"
        || name.ends_with(".scene.json")
        || name.ends_with(".myth-scene.json")
        || name.ends_with(".mythscene.json")
        || name.ends_with(".mythscene")
    {
        return Some(ProjectAssetKind::Scene);
    }
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "glb" | "gltf" => Some(ProjectAssetKind::Model),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tga" | "gif" | "tif" | "tiff" | "dds"
        | "ktx" | "ktx2" => Some(ProjectAssetKind::Image),
        "hdr" | "exr" => Some(ProjectAssetKind::Environment),
        "cube" => Some(ProjectAssetKind::Lut),
        // Binary LUTs share .bin with glTF buffers and arbitrary data. Only
        // discover them beneath a direct parent named luts; File → Import LUT
        // remains available for explicitly selected binary LUTs elsewhere.
        "bin"
            if path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("luts")) =>
        {
            Some(ProjectAssetKind::Lut)
        }
        "wgsl" => Some(ProjectAssetKind::Shader),
        "myth-scene" | "mythscene" => Some(ProjectAssetKind::Scene),
        "myth-geometry" => Some(ProjectAssetKind::NativeGeometry),
        "myth-image" => Some(ProjectAssetKind::NativeImage),
        "myth-animation" => Some(ProjectAssetKind::NativeAnimation),
        "myth-terrain" => Some(ProjectAssetKind::Terrain),
        "ply" | "mgs" | "myth-gaussian" | "surfels" => Some(ProjectAssetKind::Gaussian),
        _ => None,
    }
}

/// Build a bounded metadata index. File contents and source assets are untouched.
/// Results use stable relative-path ordering; classification does not guarantee
/// that an optional format is supported by this particular engine build.
/// LUT discovery recognizes .cube anywhere and .bin only in a directory named
/// luts (case insensitive), so ordinary glTF binary buffers remain unclassified.
pub fn scan_project(root: &Path, limits: ScanLimits) -> Result<ProjectIndex> {
    if limits.max_entries == 0 || limits.max_visited == 0 {
        return Err(invalid("scan entry and visit limits must be positive"));
    }
    if is_link(&fs::symlink_metadata(root)?) {
        return Err(invalid(
            "choose a real directory as project root, not a symbolic link or junction",
        ));
    }
    let root = directory(root)?;
    let mut index = ProjectIndex {
        root: root.clone(),
        assets: Vec::new(),
        visited: 0,
        skipped_links: 0,
        truncated: false,
        errors: Vec::new(),
    };
    let mut pending = vec![(root, 0_usize)];
    'scan: while let Some((folder, depth)) = pending.pop() {
        // Recheck queued directories before entering them, including links that
        // could have been created since the parent directory was enumerated.
        match fs::symlink_metadata(&folder) {
            Ok(metadata) if is_link(&metadata) => {
                index.skipped_links += 1;
                continue;
            }
            Ok(_) => {}
            Err(error) => {
                index.issue(&folder, error.to_string());
                continue;
            }
        }
        let canonical = match fs::canonicalize(&folder) {
            Ok(path) => ordinary_path(path),
            Err(error) => {
                index.issue(&folder, error.to_string());
                continue;
            }
        };
        if !canonical.starts_with(&index.root) {
            index.issue(
                &folder,
                "directory resolved outside the project root".into(),
            );
            continue;
        }
        let entries = match fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(error) => {
                index.issue(&folder, error.to_string());
                continue;
            }
        };
        for entry in entries {
            if index.visited >= limits.max_visited {
                index.truncated = true;
                break 'scan;
            }
            index.visited += 1;
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    index.issue(&folder, error.to_string());
                    continue;
                }
            };
            let path = entry.path();
            let metadata = match fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) => {
                    index.issue(&path, error.to_string());
                    continue;
                }
            };
            if is_link(&metadata) {
                index.skipped_links += 1;
                continue;
            }
            if metadata.is_dir() {
                if excluded_directory(&path) {
                    continue;
                }
                if depth >= limits.max_depth {
                    index.truncated = true;
                } else {
                    pending.push((path, depth + 1));
                }
                continue;
            }
            if !metadata.is_file() {
                continue;
            }
            let Some(kind) = classify(&path) else {
                continue;
            };
            if index.assets.len() >= limits.max_entries {
                index.truncated = true;
                break 'scan;
            }
            let canonical = match fs::canonicalize(&path) {
                Ok(path) => ordinary_path(path),
                Err(error) => {
                    index.issue(&path, error.to_string());
                    continue;
                }
            };
            if !canonical.starts_with(&index.root) {
                index.issue(&path, "file resolved outside the project root".into());
                continue;
            }
            index.assets.push(ProjectAsset {
                relative_path: path
                    .strip_prefix(&index.root)
                    .expect("entry belongs to an indexed directory")
                    .into(),
                path,
                kind,
                bytes: metadata.len(),
            });
        }
    }
    index
        .assets
        .sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    Ok(index)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyStatus {
    Available,
    Missing,
    /// The local checker does not fetch network URLs or interpret URI schemes.
    UnsupportedUri,
    /// An existing path is not a file, or an I/O error prevents inspection.
    Inaccessible,
}

#[derive(Clone, Debug)]
pub struct SceneDependency {
    pub uri: String,
    pub assets: Vec<String>,
    pub path: Option<PathBuf>,
    pub status: DependencyStatus,
    pub detail: Option<String>,
}

fn has_uri_scheme(uri: &str) -> bool {
    let Some((prefix, rest)) = uri.split_once(':') else {
        return false;
    };
    // A Windows absolute drive path is a local path, not a one-letter scheme.
    if prefix.len() == 1
        && prefix.as_bytes()[0].is_ascii_alphabetic()
        && (rest.starts_with('/') || rest.starts_with('\\'))
    {
        return false;
    }
    !prefix.is_empty()
        && prefix.as_bytes()[0].is_ascii_alphabetic()
        && prefix
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'))
}

/// Resolve aliases in the existing prefix, retaining a lexical locator for a
/// missing source or a Save As directory that has not been created yet.
pub(crate) fn canonicalize_existing_ancestor(path: PathBuf) -> PathBuf {
    for ancestor in path.ancestors() {
        match std::fs::canonicalize(ancestor) {
            Ok(canonical) => {
                let suffix = path
                    .strip_prefix(ancestor)
                    .expect("an ancestor is a path prefix");
                let mut canonical = ordinary_path(canonical);
                if !suffix.as_os_str().is_empty() {
                    canonical.push(suffix);
                }
                return canonical;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            // Do not interpret permission failures or a non-directory parent
            // as a missing path; keep the caller's original locator instead.
            Err(_) => return path,
        }
    }
    path
}

pub(crate) fn normalize_absolute(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn dependency(uri: String, assets: Vec<String>, asset_base: &Path) -> SceneDependency {
    let mut result = SceneDependency {
        uri,
        assets,
        path: None,
        status: DependencyStatus::UnsupportedUri,
        detail: None,
    };
    if has_uri_scheme(&result.uri) {
        result.detail = Some("This local dependency check does not fetch remote sources or interpret URI schemes; the runtime loader validates supported URLs.".into());
        return result;
    }
    let path = match std::path::absolute(asset_base)
        .map_err(SceneIoError::from)
        .and_then(|base| resolve_asset_uri(&base, &result.uri))
    {
        Ok(path) => normalize_absolute(Path::new(&path)),
        Err(error) => {
            result.detail = Some(error.to_string());
            return result;
        }
    };
    result.path = Some(path.clone());
    match fs::metadata(&path) {
        Ok(metadata) if metadata.is_file() => result.status = DependencyStatus::Available,
        Ok(_) => {
            result.status = DependencyStatus::Inaccessible;
            result.detail = Some("Resource path is not a regular file".into());
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            result.status = DependencyStatus::Missing;
        }
        Err(error) => {
            result.status = DependencyStatus::Inaccessible;
            result.detail = Some(error.to_string());
        }
    }
    result
}

/// Collect direct source URIs using Scene IO's public URI visitor. Shared glTF
/// sources are grouped with every referring asset. Model-internal image/buffer
/// dependencies are checked when the source is loaded, not parsed here.
/// Custom shader contracts contain inline WGSL and asset IDs, not shader paths;
/// their declared texture assets are covered by their own source documents.
#[must_use]
pub fn scene_dependencies(document: &SceneDocument, asset_base: &Path) -> Vec<SceneDependency> {
    let mut sources = BTreeMap::<String, BTreeSet<String>>::new();
    for (id, asset) in &document.assets {
        let mut asset = asset.clone();
        asset.visit_uris_mut(&mut |uri| {
            sources.entry(uri.clone()).or_default().insert(id.clone());
        });
    }
    let mut dependencies: Vec<_> = sources
        .into_iter()
        .map(|(uri, assets)| dependency(uri, assets.into_iter().collect(), asset_base))
        .collect();
    // A hierarchy-only import can have no geometry or texture asset URI.
    // Its tracked source still needs diagnostics, repair and change detection.
    for import in crate::assets::reimport::imports(document) {
        if let Some(existing) = dependencies
            .iter_mut()
            .find(|dep| dep.path.as_ref() == Some(&import.source))
        {
            existing.assets.push(format!("import:{}", import.root));
        } else {
            dependencies.push(dependency(
                import.source.to_string_lossy().replace('\\', "/"),
                vec![format!("import:{}", import.root)],
                asset_base,
            ));
        }
    }
    for (key, uri) in crate::assets::browser::model_sources(document).unwrap_or_default() {
        let value = dependency(uri, vec![key.clone()], asset_base);
        if let Some(existing) = dependencies
            .iter_mut()
            .find(|dep| dep.uri == value.uri || (value.path.is_some() && dep.path == value.path))
        {
            existing.assets.push(key);
        } else {
            dependencies.push(value);
        }
    }
    dependencies.extend(super::terrain_assets::dependencies(document, asset_base));
    let mut merged = BTreeMap::<String, SceneDependency>::new();
    for mut entry in dependencies {
        let key = entry.path.as_ref().map_or_else(
            || entry.uri.clone(),
            |path| path.to_string_lossy().into_owned(),
        );
        if let Some(existing) = merged.get_mut(&key) {
            existing.assets.append(&mut entry.assets);
            existing.assets.sort();
            existing.assets.dedup();
            if entry.status != DependencyStatus::Available {
                existing.status = entry.status;
                existing.detail = entry.detail;
            }
        } else {
            merged.insert(key, entry);
        }
    }
    let mut dependencies: Vec<_> = merged.into_values().collect();
    dependencies.sort_by(|left, right| left.uri.cmp(&right.uri));
    dependencies
}

/// Include the persisted description's animation payloads. The editor already
/// owns decoded curves; saving regenerates these immutable files from that data.
pub fn scene_file_dependencies(
    document: &SceneDocument,
    asset_base: &Path,
    scene_path: Option<&Path>,
) -> Result<Vec<SceneDependency>> {
    let mut dependencies = scene_dependencies(document, asset_base);
    if let Some(path) = scene_path.filter(|path| path.is_file()) {
        let file = myth_scene_io::SceneFileDocument::read_from_file(path)?;
        let base = path.parent().unwrap_or(asset_base);
        let mut sources = BTreeMap::<String, Vec<String>>::new();
        for (clip, source) in file.animation_sources() {
            sources
                .entry(source.uri)
                .or_default()
                .push(format!("saved-animation:{clip}"));
        }
        for (uri, clips) in sources {
            let mut value = dependency(uri, clips, base);
            value.detail = Some("Animation payload from the saved scene. Save regenerates it from the editor's fully loaded curves.".into());
            dependencies.push(value);
        }
    }
    dependencies.sort_by(|left, right| left.uri.cmp(&right.uri));
    Ok(dependencies)
}

pub(crate) fn relative_source(source: &Path, base: &Path) -> PathBuf {
    let source_parts: Vec<_> = source.components().collect();
    let base_parts: Vec<_> = base.components().collect();
    if source_parts.first() != base_parts.first() {
        return source.into();
    }
    let shared = source_parts
        .iter()
        .zip(&base_parts)
        .take_while(|(left, right)| left == right)
        .count();
    let mut relative = PathBuf::new();
    for _ in &base_parts[shared..] {
        relative.push("..");
    }
    for component in &source_parts[shared..] {
        relative.push(component.as_os_str());
    }
    relative
}

/// Replace every exact occurrence of one declared source URI. The replacement
/// must be a real file, including files outside the project. No resources are
/// copied or rewritten, and material overrides, animation and stable IDs remain
/// authored as before. The caller must instantiate before installing the edit.
pub fn relink_document(
    document: &SceneDocument,
    old_uri: &str,
    new_path: &Path,
    asset_base: &Path,
) -> Result<SceneDocument> {
    document.validate()?;
    let base = directory(asset_base)?;
    let replacement = if new_path.is_absolute() {
        new_path.to_owned()
    } else {
        base.join(new_path)
    };
    let replacement = ordinary_path(fs::canonicalize(replacement)?);
    if !replacement.is_file() {
        return Err(invalid("replacement resource must be an existing file"));
    }
    let replacement = relative_source(&replacement, &base);
    let replacement = replacement
        .to_str()
        .ok_or_else(|| invalid("replacement path is not valid Unicode"))?
        .replace('\\', "/");
    let mut candidate = document.clone();
    let mut count = crate::assets::browser::relink_sources(
        &mut candidate,
        old_uri,
        Path::new(&replacement),
        &base,
    )?;
    for asset in candidate.assets.values_mut() {
        asset.map_uris(|uri| {
            if uri == old_uri {
                count += 1;
                Ok(replacement.clone())
            } else {
                Ok(uri.into())
            }
        })?;
    }
    if count == 0 {
        return Err(invalid(
            "the selected source URI is no longer referenced by the scene",
        ));
    }
    candidate.validate()?;
    Ok(candidate)
}
