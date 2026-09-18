//! Bounded, transactional project asset imports. Sources are copied into unique
//! directories; publishing changes the catalog only after the caller has loaded
//! the staged copy successfully. No operation overwrites original source files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use myth_scene_io::{AssetDocument, MaterialDocument, SceneDocument, TextureColorSpace};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub type Result<T> = std::result::Result<T, String>;

pub const LIBRARY_VERSION: u32 = 1;
const MAX_CATALOG_BYTES: u64 = 16 * 1024 * 1024;
const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ENTRY_BYTES: u64 = 32 * 1024 * 1024 * 1024;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_FILES: usize = 4096;
const MAX_ENTRIES: usize = 10_000;
const MATERIAL_FILE: &str = "material.mythscene";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryKind {
    Model,
    Gaussian,
    Texture,
    Environment,
    Material,
}

impl LibraryKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Gaussian => "3D Gaussian",
            Self::Texture => "Texture",
            Self::Environment => "Environment",
            Self::Material => "Material",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AssetMetadata {
    pub name: String,
    pub collection: String,
    pub description: String,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LibraryFacts {
    pub bounds: Option<[[f32; 3]; 2]>,
    pub nodes: usize,
    pub materials: usize,
    pub animations: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

/// The exact shared-library version copied into a project. Paths deliberately
/// remain machine-local preferences and never become project dependencies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryOrigin {
    pub library_id: String,
    pub asset_id: String,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryEntry {
    pub id: String,
    /// Digest of this entry's metadata, facts and complete immutable file manifest.
    pub revision: String,
    pub kind: LibraryKind,
    pub metadata: AssetMetadata,
    /// Relative to assets/library/entries/<id>, never an original absolute path.
    pub source: String,
    pub color_space: TextureColorSpace,
    pub files: Vec<LibraryFile>,
    #[serde(default)]
    pub root_asset: Option<String>,
    #[serde(default)]
    pub facts: LibraryFacts,
    // Omitting absent provenance preserves every pre-existing entry digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<LibraryOrigin>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryCatalog {
    pub version: u32,
    pub revision: u64,
    pub entries: BTreeMap<String, LibraryEntry>,
}

impl Default for LibraryCatalog {
    fn default() -> Self {
        Self {
            version: LIBRARY_VERSION,
            revision: 0,
            entries: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedEntry {
    pub entry: LibraryEntry,
    pub path: PathBuf,
}

/// A caller-owned, unpublished import. Dropping it removes only its original,
/// identified staging directory. The caller may add facts before publication.
pub struct StagedEntry {
    pub entry: LibraryEntry,
    pub(super) project: PathBuf,
    pub(super) root: PathBuf,
    path: PathBuf,
    id: String,
    pub(super) identity: Option<same_file::Handle>,
    pub(super) catalog_revision: u64,
    pub(super) published: bool,
}

impl StagedEntry {
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Publish after validating the staged copy through the engine. Changes to
    /// another entry while loading abort this publication, rather than losing them.
    pub fn publish(mut self) -> Result<LibraryCatalog> {
        if !self.owns_directory() || self.entry.id != self.id {
            return Err(error("The staged asset directory or identity changed."));
        }
        self.entry.files.sort_by(|a, b| a.path.cmp(&b.path));
        self.entry.revision = revision(&self.entry)?;
        validate_entry(&self.entry)?;
        verify_files(&self.root, &self.entry)?;
        let store = store_directory(&self.project, true)?
            .ok_or_else(|| error("Library directory is missing."))?;
        let _lock = CatalogLock::acquire(&store)?;
        let mut catalog = read_catalog(&self.project)?;
        if catalog.revision != self.catalog_revision {
            return Err(error(
                "The asset library changed during import. Retry the import to keep those changes.",
            ));
        }
        if catalog.entries.contains_key(&self.id) {
            return Err(error(
                "The asset ID already exists; existing files were preserved.",
            ));
        }
        let entries = child_directory(&store, "entries", true)?
            .ok_or_else(|| error("Asset entries directory is missing."))?;
        let destination = entries.join(&self.id);
        if fs::symlink_metadata(&destination).is_ok() {
            return Err(error(
                "The asset destination already exists; existing files were preserved.",
            ));
        }
        catalog.revision = catalog
            .revision
            .checked_add(1)
            .ok_or_else(|| error("Library revision overflow."))?;
        catalog.entries.insert(self.id.clone(), self.entry.clone());
        let bytes = catalog_bytes(&catalog)?;
        // Release our handle before directory rename on Windows. If catalog
        // publication fails, preserve the completed entry for explicit recovery.
        drop(self.identity.take());
        fs::rename(&self.root, &destination).map_err(|detail| error(format!(
            "Asset publication failed: {detail}. The staged asset remains at {} and was not registered.", self.root.display()
        )))?;
        self.published = true;
        atomic_catalog_write(&store, &bytes).map_err(|detail| error(format!(
            "Catalog publication failed: {detail}. The complete asset remains at {} and was not registered.", destination.display()
        )))?;
        Ok(catalog)
    }

    pub(super) fn owns_directory(&self) -> bool {
        self.identity.as_ref().is_some_and(|identity| {
            regular_directory(&self.root).is_ok()
                && same_file::Handle::from_path(&self.root)
                    .is_ok_and(|current| current == *identity)
        })
    }
}

impl Drop for StagedEntry {
    fn drop(&mut self) {
        if !self.published && self.owns_directory() {
            drop(self.identity.take());
            // The identity, canonical parent and generated staging name are
            // checked before recursive cleanup; no supplied source is removed.
            let expected = self.project.join("assets").join("library");
            if self.root.parent() == Some(expected.as_path())
                && self
                    .root
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with(".staging-"))
            {
                let _ = fs::remove_dir_all(&self.root);
            }
        }
    }
}

/// Missing libraries read as empty without creating directories or an index.
pub fn read_catalog(project_root: &Path) -> Result<LibraryCatalog> {
    let project = project_directory(project_root)?;
    let Some(store) = store_directory(&project, false)? else {
        return Ok(LibraryCatalog::default());
    };
    let path = store.join("index.json");
    if !ordinary_file_if_present(&path)? {
        return Ok(LibraryCatalog::default());
    }
    let bytes = read_bounded(&path, MAX_CATALOG_BYTES)?;
    let catalog: LibraryCatalog =
        serde_json::from_slice(&bytes).map_err(|e| error(format!("Invalid catalog JSON: {e}")))?;
    validate_catalog(&catalog)?;
    Ok(catalog)
}

/// Verify the catalog revision and every copied resource before handing a path
/// to the runtime. This performs filesystem hashing and belongs in a worker.
pub fn resolve_entry(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
) -> Result<ResolvedEntry> {
    let project = project_directory(project_root)?;
    let catalog = read_catalog(&project)?;
    let entry = selected_entry(&catalog, id, expected_revision)?.clone();
    let root = project.join("assets/library/entries").join(id);
    regular_directory(&root)?;
    verify_files(&root, &entry)?;
    Ok(ResolvedEntry {
        path: root.join(&entry.source),
        entry,
    })
}

pub fn stage_file(
    project_root: &Path,
    source: &Path,
    kind: LibraryKind,
    metadata: AssetMetadata,
    color_space: TextureColorSpace,
) -> Result<StagedEntry> {
    if kind == LibraryKind::Material {
        return Err(error("Use Save material to library for a material bundle."));
    }
    let source = source_file(source)?;
    let extension = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if kind == LibraryKind::Model && !matches!(extension.as_str(), "gltf" | "glb") {
        return Err(error("Model imports require a .gltf or .glb file."));
    }
    if kind == LibraryKind::Gaussian
        && !matches!(
            extension.as_str(),
            "ply" | "mgs" | "myth-gaussian" | "surfels"
        )
    {
        return Err(error(
            "This editor supports .ply, .mgs, .myth-gaussian and .surfels Gaussian assets.",
        ));
    }
    let name = unicode_filename(&source)?;
    let mut staged = new_stage(
        project_root,
        kind,
        metadata,
        color_space,
        format!("source/{name}"),
        None,
    )?;
    let mut copied = BTreeMap::new();
    copy_source(
        &source,
        "source",
        &mut staged,
        &mut copied,
        kind == LibraryKind::Model,
    )?;
    staged.entry.revision = revision(&staged.entry)?;
    Ok(staged)
}

/// Promote an authored environment resource without rewriting its source file
/// or adding another scene instance. Embedded/generated textures must first be
/// exported to an owned native image so their complete data can be copied.
pub fn stage_environment(
    project_root: &Path,
    document: &SceneDocument,
    source_base: &Path,
    asset_id: &str,
    metadata: AssetMetadata,
) -> Result<StagedEntry> {
    if !super::environment::is_environment_asset(document, asset_id) {
        return Err(error(
            "Choose an environment resource before saving it to the library.",
        ));
    }
    let (uri, color_space) = match document.assets.get(asset_id) {
        Some(AssetDocument::Texture(myth_scene_io::TextureDocument::Hdr { uri })) => {
            (uri, TextureColorSpace::Linear)
        }
        Some(AssetDocument::Texture(myth_scene_io::TextureDocument::Native {
            uri,
            settings,
            ..
        })) => {
            let color_space = match settings.color_space {
                myth::assets::native_image::NativeColorSpace::Srgb => TextureColorSpace::Srgb,
                myth::assets::native_image::NativeColorSpace::Linear => TextureColorSpace::Linear,
            };
            (uri, color_space)
        }
        _ => {
            return Err(error(
                "This environment uses embedded or generated image data. Export it as an owned native image before saving it to the library.",
            ));
        }
    };
    if has_scheme(uri) {
        return Err(error(
            "Environment library imports require a local image file.",
        ));
    }
    let path =
        myth_scene_io::resolve_asset_uri(source_base, uri).map_err(|e| error(e.to_string()))?;
    stage_file(
        project_root,
        Path::new(&path),
        LibraryKind::Environment,
        metadata,
        color_space,
    )
}

/// Snapshot CPU-resident environment pixels directly into an owned library
/// stage. This promotes embedded/generated scene resources without temporary
/// external files, changing the source image, or requiring the original model.
pub fn stage_native_environment(
    project_root: &Path,
    image: &myth::resources::Image,
    color_space: TextureColorSpace,
    metadata: AssetMetadata,
) -> Result<StagedEntry> {
    validate_metadata(&metadata)?;
    if image.dimension != myth::resources::ImageDimension::D2
        || !(image.depth == 1 || (image.depth == 6 && image.width == image.height))
    {
        return Err(error(
            "Environment snapshots require a 2D panorama or six square cubemap faces.",
        ));
    }
    // The native codec checks bounded dimensions, resident tightly-packed
    // pixels, metadata and the 512 MiB file limit before allocating its output.
    let bytes = myth::assets::native_image::encode_image(image)
        .map_err(|detail| error(format!("Could not snapshot this environment: {detail}")))?;
    let mut staged = new_stage(
        project_root,
        LibraryKind::Environment,
        metadata,
        color_space,
        "environment.myth-image".into(),
        None,
    )?;
    write_generated(&mut staged, "environment.myth-image", &bytes)?;
    staged.entry.revision = revision(&staged.entry)?;
    Ok(staged)
}

/// Copy one verified, immutable entry with all its declared dependencies. The
/// caller owns publication; no catalog changes are made while staging.
pub(super) fn stage_adopted_entry(
    project_root: &Path,
    source_root: &Path,
    entry: &LibraryEntry,
    origin: LibraryOrigin,
) -> Result<StagedEntry> {
    validate_entry(entry)?;
    regular_directory(source_root)?;
    // Each copied member is compared with the already-verified source manifest
    // below; hashing the complete source again would add an unnecessary pass
    // over potentially multi-gigabyte models and splat data.
    let mut staged = new_stage(
        project_root,
        entry.kind,
        entry.metadata.clone(),
        entry.color_space,
        entry.source.clone(),
        entry.root_asset.clone(),
    )?;
    for member in &entry.files {
        copy_file(&mut staged, &source_root.join(&member.path), &member.path)?;
        if staged.entry.files.last() != Some(member) {
            return Err(error(
                "A shared asset changed while copying; refresh and try again.",
            ));
        }
    }
    staged.entry.facts = entry.facts.clone();
    staged.entry.origin = Some(origin);
    staged.entry.files.sort_by(|a, b| a.path.cmp(&b.path));
    staged.entry.revision = revision(&staged.entry)?;
    validate_entry(&staged.entry)?;
    verify_files(&staged.root, &staged.entry)?;
    Ok(staged)
}

/// Save a built-in material and only its texture/SSS dependencies. The bundle is
/// a normal node-free Myth scene, with its root material recorded in the entry.
pub fn stage_bundle(
    project_root: &Path,
    bundle_document: &SceneDocument,
    source_base: &Path,
    root_material: &str,
    metadata: AssetMetadata,
) -> Result<StagedEntry> {
    let Some(AssetDocument::Material(material)) = bundle_document.assets.get(root_material) else {
        return Err(error("Choose a material before saving it to the library."));
    };
    let mut required = BTreeSet::from([root_material.to_owned()]);
    material_dependencies(material, &mut required)?;
    let mut document = SceneDocument::new();
    for id in required {
        let asset = bundle_document
            .assets
            .get(&id)
            .ok_or_else(|| error(format!("Material dependency '{id}' is missing.")))?;
        if !matches!(
            asset,
            AssetDocument::Material(_) | AssetDocument::Texture(_) | AssetDocument::SssProfile(_)
        ) {
            return Err(error(format!(
                "Material dependency '{id}' has an unsupported kind."
            )));
        }
        document.assets.insert(id, asset.clone());
    }
    document.validate().map_err(|e| error(e.to_string()))?;
    let mut staged = new_stage(
        project_root,
        LibraryKind::Material,
        metadata,
        TextureColorSpace::Linear,
        MATERIAL_FILE.into(),
        Some(root_material.into()),
    )?;
    let mut copied = BTreeMap::new();
    let mut mapped = BTreeMap::<String, String>::new();
    let mut original_uris = BTreeSet::new();
    for asset in document.assets.values_mut() {
        asset.visit_uris_mut(&mut |uri| {
            original_uris.insert(uri.clone());
        });
    }
    for uri in original_uris {
        if has_scheme(&uri) {
            return Err(error(format!(
                "Material dependency must be a local file: {uri}"
            )));
        }
        let resolved = myth_scene_io::resolve_asset_uri(source_base, &uri)
            .map_err(|e| error(e.to_string()))?;
        let source = source_file(Path::new(&resolved))?;
        let folder = format!("deps/{}", mapped.len());
        let extension = source
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        let is_model =
            extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb");
        let source = copy_source(&source, &folder, &mut staged, &mut copied, is_model)?;
        mapped.insert(uri, source);
    }
    for asset in document.assets.values_mut() {
        asset
            .map_uris(|uri| {
                mapped.get(uri).cloned().ok_or_else(|| {
                    myth_scene_io::SceneIoError::Invalid(
                        "Material dependency mapping is missing.".into(),
                    )
                })
            })
            .map_err(|e| error(e.to_string()))?;
    }
    let json = document.to_json().map_err(|e| error(e.to_string()))?;
    write_generated(&mut staged, MATERIAL_FILE, json.as_bytes())?;
    staged.entry.facts.materials = 1;
    staged.entry.revision = revision(&staged.entry)?;
    Ok(staged)
}

pub fn update_metadata(
    project_root: &Path,
    id: &str,
    expected_revision: &str,
    metadata: AssetMetadata,
) -> Result<LibraryCatalog> {
    validate_metadata(&metadata)?;
    let project = project_directory(project_root)?;
    let store = store_directory(&project, false)?
        .ok_or_else(|| error("The project has no asset library."))?;
    let _lock = CatalogLock::acquire(&store)?;
    let mut catalog = read_catalog(&project)?;
    let mut entry = selected_entry(&catalog, id, expected_revision)?.clone();
    if entry.metadata == metadata {
        return Ok(catalog);
    }
    entry.metadata = metadata;
    entry.revision = revision(&entry)?;
    catalog.entries.insert(id.into(), entry);
    catalog.revision = catalog
        .revision
        .checked_add(1)
        .ok_or_else(|| error("Library revision overflow."))?;
    let bytes = catalog_bytes(&catalog)?;
    atomic_catalog_write(&store, &bytes)?;
    Ok(catalog)
}

fn error(message: impl std::fmt::Display) -> String {
    format!("Asset library: {message}")
}
fn io_error(value: std::io::Error) -> String {
    error(value)
}

fn has_scheme(uri: &str) -> bool {
    if let Some((prefix, tail)) = uri.split_once(':') {
        // Existing scene assets may have an absolute Windows path.
        if prefix.len() == 1
            && prefix.as_bytes()[0].is_ascii_alphabetic()
            && tail.starts_with(['/', '\\'])
        {
            return false;
        }
        return true;
    }
    false
}

fn is_link(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn check_ancestors(path: &Path) -> Result<()> {
    for ancestor in path.ancestors() {
        let metadata = fs::symlink_metadata(ancestor).map_err(io_error)?;
        if is_link(&metadata) {
            // macOS exposes temporary files and other system directories via
            // these OS-owned aliases. Accept only their exact system targets;
            // user-created links inside projects and source trees stay denied.
            #[cfg(target_os = "macos")]
            if macos_system_directory_alias(ancestor) {
                continue;
            }
            return Err(error(format!(
                "Links and junctions are not allowed: {}",
                ancestor.display()
            )));
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn macos_system_directory_alias(path: &Path) -> bool {
    let target = match path.to_str() {
        Some("/var") => "/private/var",
        Some("/tmp") => "/private/tmp",
        Some("/etc") => "/private/etc",
        _ => return false,
    };
    fs::read_link(path).is_ok_and(|actual| Path::new("/").join(actual) == Path::new(target))
}

fn regular_directory(path: &Path) -> Result<()> {
    check_ancestors(path)?;
    if !fs::metadata(path).map_err(io_error)?.is_dir() {
        return Err(error(format!("Expected a directory: {}", path.display())));
    }
    Ok(())
}

pub(super) fn project_directory(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path).map_err(io_error)?;
    regular_directory(&absolute)?;
    Ok(crate::project::assets::ordinary_path(
        fs::canonicalize(absolute).map_err(io_error)?,
    ))
}

fn source_file(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path).map_err(io_error)?;
    check_ancestors(&absolute)?;
    if !fs::metadata(&absolute).map_err(io_error)?.is_file() {
        return Err(error(format!(
            "Expected a source file: {}",
            absolute.display()
        )));
    }
    Ok(crate::project::assets::ordinary_path(
        fs::canonicalize(absolute).map_err(io_error)?,
    ))
}

pub(super) fn child_directory(parent: &Path, child: &str, create: bool) -> Result<Option<PathBuf>> {
    regular_directory(parent)?;
    let path = parent.join(child);
    if create {
        match fs::create_dir(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    match fs::symlink_metadata(&path) {
        Ok(metadata) if is_link(&metadata) || !metadata.is_dir() => Err(error(format!(
            "Library path must be a regular directory: {}",
            path.display()
        ))),
        Ok(_) => Ok(Some(path)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_error(e)),
    }
}

pub(super) fn store_directory(project: &Path, create: bool) -> Result<Option<PathBuf>> {
    let Some(assets) = child_directory(project, "assets", create)? else {
        return Ok(None);
    };
    child_directory(&assets, "library", create)
}

pub(super) fn ordinary_file_if_present(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if is_link(&metadata) || !metadata.is_file() => Err(error(format!(
            "Expected a regular file: {}",
            path.display()
        ))),
        Ok(_) => {
            check_ancestors(path)?;
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io_error(e)),
    }
}

pub(super) fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    if !ordinary_file_if_present(path)? {
        return Err(error(format!(
            "Required file is missing: {}",
            path.display()
        )));
    }
    let file = File::open(path).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > limit {
        return Err(error(format!(
            "File exceeds the {} MiB limit: {}",
            limit / (1024 * 1024),
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > limit {
        return Err(error("File grew beyond its import size limit."));
    }
    Ok(bytes)
}

/// Portable member paths reject URI schemes, roots, empty segments, device/ADS
/// syntax and parent escape. Internal a/../b is normalized before registration.
fn relative_member(value: &str) -> Result<String> {
    if value.is_empty()
        || value.len() > 2048
        || value.starts_with(['/', '\\'])
        || value.contains(['\\', ':', '\0', '?', '#'])
    {
        return Err(error(format!(
            "Asset dependency must be a portable relative path: {value}"
        )));
    }
    let mut parts = Vec::new();
    for part in value.split('/') {
        if part == "." {
            continue;
        }
        if part == ".." {
            if parts.pop().is_none() {
                return Err(error(format!(
                    "Asset dependency escapes its source directory: {value}"
                )));
            }
        } else {
            if part.is_empty()
                || part.ends_with([' ', '.'])
                || part.chars().any(char::is_control)
                || reserved_component(part)
            {
                return Err(error(format!(
                    "Asset dependency has an unsupported path component: {value}"
                )));
            }
            parts.push(part);
        }
    }
    if parts.is_empty() {
        return Err(error("Asset dependency points to a directory."));
    }
    Ok(parts.join("/"))
}

fn reserved_component(value: &str) -> bool {
    let stem = value
        .split('.')
        .next()
        .unwrap_or(value)
        .to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'))
        || value.contains(['<', '>', '"', '|', '*'])
}

fn unicode_filename(path: &Path) -> Result<String> {
    let value = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| error("Source filename must be valid Unicode."))?;
    relative_member(value)
}

fn new_stage(
    project_root: &Path,
    kind: LibraryKind,
    metadata: AssetMetadata,
    color_space: TextureColorSpace,
    source: String,
    root_asset: Option<String>,
) -> Result<StagedEntry> {
    validate_metadata(&metadata)?;
    let project = project_directory(project_root)?;
    let catalog = read_catalog(&project)?;
    if catalog.entries.len() >= MAX_ENTRIES {
        return Err(error("Asset library entry limit reached."));
    }
    let store = store_directory(&project, true)?
        .ok_or_else(|| error("Cannot create the library directory."))?;
    let id = uuid::Uuid::new_v4().to_string();
    let root = store.join(format!(".staging-{id}"));
    fs::create_dir(&root).map_err(io_error)?;
    let identity = match same_file::Handle::from_path(&root) {
        Ok(value) => value,
        Err(e) => {
            let _ = fs::remove_dir(&root);
            return Err(io_error(e));
        }
    };
    let entry = LibraryEntry {
        id: id.clone(),
        revision: String::new(),
        kind,
        metadata,
        source: source.clone(),
        color_space,
        files: Vec::new(),
        root_asset,
        facts: LibraryFacts::default(),
        origin: None,
    };
    Ok(StagedEntry {
        entry,
        project,
        path: root.join(source),
        root,
        id,
        identity: Some(identity),
        catalog_revision: catalog.revision,
        published: false,
    })
}

fn copy_source(
    source: &Path,
    folder: &str,
    staged: &mut StagedEntry,
    copied: &mut BTreeMap<PathBuf, String>,
    model: bool,
) -> Result<String> {
    if let Some(path) = copied.get(source) {
        return Ok(path.clone());
    }
    let filename = unicode_filename(source)?;
    let relative = format!("{folder}/{filename}");
    copy_file(staged, source, &relative)?;
    if model {
        let base = source
            .parent()
            .ok_or_else(|| error("Source file has no directory."))?;
        // Parse the copied primary bytes, so the dependency set is coherent with
        // the exact model we publish even when a source exporter rewrites it.
        for dependency in model_dependencies(&staged.root.join(&relative))? {
            let path = source_file(&base.join(&dependency))?;
            if !path.starts_with(base) {
                return Err(error(
                    "Model dependency resolved outside its source directory.",
                ));
            }
            copy_file(staged, &path, &format!("{folder}/{dependency}"))?;
        }
    }
    copied.insert(source.to_path_buf(), relative.clone());
    Ok(relative)
}

fn ensure_parent(staged: &StagedEntry, relative: &str) -> Result<PathBuf> {
    if !staged.owns_directory() {
        return Err(error("Staged asset directory changed."));
    }
    let normalized = relative_member(relative)?;
    if normalized != relative {
        return Err(error("Stored resource paths must already be normalized."));
    }
    let path = staged.root.join(relative);
    let parent = Path::new(relative).parent().unwrap_or(Path::new(""));
    let mut directory = staged.root.clone();
    for part in parent.components() {
        let Component::Normal(part) = part else {
            return Err(error("Invalid staged resource directory."));
        };
        directory = child_directory(
            &directory,
            part.to_str()
                .ok_or_else(|| error("Invalid directory name."))?,
            true,
        )?
        .ok_or_else(|| error("Cannot create a resource directory."))?;
    }
    Ok(path)
}

fn check_file_budget(staged: &StagedEntry, bytes: u64) -> Result<()> {
    let total = staged
        .entry
        .files
        .iter()
        .try_fold(bytes, |sum, f| sum.checked_add(f.bytes))
        .ok_or_else(|| error("Resource size overflow."))?;
    if staged.entry.files.len() >= MAX_FILES || bytes > MAX_FILE_BYTES || total > MAX_ENTRY_BYTES {
        return Err(error(
            "Asset exceeds the import limits (4096 files, 16 GiB per file, 32 GiB total).",
        ));
    }
    Ok(())
}

fn copy_file(staged: &mut StagedEntry, source: &Path, relative: &str) -> Result<()> {
    let normalized = relative_member(relative)?;
    if let Some(existing) = staged
        .entry
        .files
        .iter()
        .find(|f| f.path.eq_ignore_ascii_case(&normalized))
    {
        if existing.path == normalized {
            let (bytes, hash) = hash_file(source)?;
            if bytes == existing.bytes && hash == existing.sha256 {
                return Ok(());
            }
        }
        return Err(error(format!("Two dependencies conflict at '{relative}'.")));
    }
    let source = source_file(source)?;
    let mut input = File::open(&source).map_err(io_error)?;
    let expected = input.metadata().map_err(io_error)?.len();
    check_file_budget(staged, expected)?;
    let destination = ensure_parent(staged, &normalized)?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(io_error)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 256 * 1024];
    let mut count = 0_u64;
    loop {
        let size = input.read(&mut buffer).map_err(io_error)?;
        if size == 0 {
            break;
        }
        count = count
            .checked_add(size as u64)
            .ok_or_else(|| error("Resource size overflow."))?;
        if count > expected {
            return Err(error(
                "A source file changed while copying; retry the import.",
            ));
        }
        output.write_all(&buffer[..size]).map_err(io_error)?;
        digest.update(&buffer[..size]);
    }
    if count != expected || input.metadata().map_err(io_error)?.len() != expected {
        return Err(error(
            "A source file changed while copying; retry the import.",
        ));
    }
    output.sync_all().map_err(io_error)?;
    staged.entry.files.push(LibraryFile {
        path: normalized,
        bytes: count,
        sha256: format!("{:x}", digest.finalize()),
    });
    Ok(())
}

fn write_generated(staged: &mut StagedEntry, relative: &str, bytes: &[u8]) -> Result<()> {
    check_file_budget(staged, bytes.len() as u64)?;
    let destination = ensure_parent(staged, relative)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(io_error)?;
    file.write_all(bytes).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    staged.entry.files.push(LibraryFile {
        path: relative.into(),
        bytes: bytes.len() as u64,
        sha256: format!("{:x}", Sha256::digest(bytes)),
    });
    Ok(())
}

fn model_dependencies(path: &Path) -> Result<BTreeSet<String>> {
    let json = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
    {
        let mut file = File::open(path).map_err(io_error)?;
        let length = file.metadata().map_err(io_error)?.len();
        let mut header = [0; 20];
        file.read_exact(&mut header)
            .map_err(|e| error(format!("Invalid GLB header: {e}")))?;
        let u32_at = |offset| {
            u32::from_le_bytes(
                header[offset..offset + 4]
                    .try_into()
                    .expect("four-byte header word"),
            )
        };
        if &header[..4] != b"glTF"
            || u32_at(4) != 2
            || u64::from(u32_at(8)) != length
            || &header[16..20] != b"JSON"
        {
            return Err(error("Invalid GLB 2.0 header or JSON chunk."));
        }
        let json_length = u64::from(u32_at(12));
        if json_length > MAX_JSON_BYTES || json_length % 4 != 0 || json_length + 20 > length {
            return Err(error("GLB JSON chunk is invalid or exceeds 64 MiB."));
        }
        let mut bytes = vec![
            0;
            usize::try_from(json_length)
                .map_err(|_| error("GLB JSON size does not fit memory."))?
        ];
        file.read_exact(&mut bytes).map_err(io_error)?;
        // Check the remaining chunk framing without allocating the binary blob.
        let mut offset = json_length + 20;
        while offset < length {
            if length - offset < 8 {
                return Err(error("GLB has an incomplete chunk header."));
            }
            file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
            let mut chunk = [0; 8];
            file.read_exact(&mut chunk).map_err(io_error)?;
            let size = u64::from(u32::from_le_bytes(
                chunk[..4].try_into().expect("four-byte chunk word"),
            ));
            if size % 4 != 0 {
                return Err(error("GLB chunk length is not aligned."));
            }
            offset = offset
                .checked_add(8 + size)
                .ok_or_else(|| error("GLB chunk length overflow."))?;
            if offset > length {
                return Err(error("GLB chunk exceeds the file length."));
            }
        }
        bytes
    } else {
        read_bounded(path, MAX_JSON_BYTES)?
    };
    let root: serde_json::Value =
        serde_json::from_slice(&json).map_err(|e| error(format!("Invalid glTF JSON: {e}")))?;
    if !root.is_object() {
        return Err(error("glTF JSON root must be an object."));
    }
    let mut dependencies = BTreeSet::new();
    for field in ["buffers", "images"] {
        let Some(values) = root.get(field) else {
            continue;
        };
        let values = values
            .as_array()
            .ok_or_else(|| error(format!("glTF {field} must be an array.")))?;
        if values.len() > MAX_FILES {
            return Err(error("glTF resource count exceeds 4096."));
        }
        for value in values {
            let Some(uri) = value.get("uri") else {
                continue;
            };
            let uri = uri
                .as_str()
                .ok_or_else(|| error("glTF resource URI must be a string."))?;
            if uri.starts_with("data:") {
                continue;
            }
            dependencies.insert(relative_member(uri)?);
            if dependencies.len() >= MAX_FILES {
                return Err(error("glTF dependency count exceeds the import limit."));
            }
        }
    }
    Ok(dependencies)
}

fn material_dependencies(
    material: &MaterialDocument,
    required: &mut BTreeSet<String>,
) -> Result<()> {
    let slots = match material {
        MaterialDocument::Physical(value) => {
            required.extend(value.sss_profile.iter().cloned());
            Some(&value.data.textures)
        }
        MaterialDocument::Phong(value) => Some(&value.textures),
        MaterialDocument::Unlit(value) => Some(&value.textures),
        MaterialDocument::Gltf { overrides, .. } => {
            if let Some(value) = overrides {
                material_dependencies(value, required)?;
            }
            None
        }
        MaterialDocument::Custom(_) => {
            return Err(error(
                "Registered custom materials need a codec-aware library format; use an editable built-in material.",
            ));
        }
    };
    if let Some(slots) = slots {
        required.extend(slots.values().filter_map(|s| s.asset.clone()));
    }
    Ok(())
}

fn hash_file(path: &Path) -> Result<(u64, String)> {
    if !ordinary_file_if_present(path)? {
        return Err(error(format!("Asset file is missing: {}", path.display())));
    }
    let mut file = File::open(path).map_err(io_error)?;
    let expected = file.metadata().map_err(io_error)?.len();
    if expected > MAX_FILE_BYTES {
        return Err(error("Asset file exceeds 16 GiB."));
    }
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 256 * 1024];
    let mut bytes = 0;
    loop {
        let size = file.read(&mut buffer).map_err(io_error)?;
        if size == 0 {
            break;
        }
        bytes += size as u64;
        if bytes > expected {
            return Err(error("Asset file changed while verifying."));
        }
        digest.update(&buffer[..size]);
    }
    if bytes != expected {
        return Err(error("Asset file changed while verifying."));
    }
    Ok((bytes, format!("{:x}", digest.finalize())))
}

pub(super) fn verify_files(root: &Path, entry: &LibraryEntry) -> Result<()> {
    regular_directory(root)?;
    for resource in &entry.files {
        let path = root.join(&resource.path);
        let (bytes, digest) = hash_file(&path)?;
        if bytes != resource.bytes || digest != resource.sha256 {
            return Err(error(format!(
                "Asset file changed or is corrupt: {}. Reimport it as a new library asset.",
                resource.path
            )));
        }
    }
    // A hand-edited manifest is not authority to make the loader read arbitrary
    // paths. Reinspect every copied model, including glTF-backed material data.
    let declared: BTreeSet<_> = entry.files.iter().map(|file| file.path.as_str()).collect();
    for resource in &entry.files {
        let path = Path::new(&resource.path);
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gltf") || ext.eq_ignore_ascii_case("glb"))
        {
            let parent = path.parent().unwrap_or_else(|| Path::new(""));
            for dependency in model_dependencies(&root.join(path))? {
                let member = parent.join(dependency).to_string_lossy().replace('\\', "/");
                if !declared.contains(member.as_str()) {
                    return Err(error(format!(
                        "Model dependency '{member}' is not declared in this asset's file manifest."
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_metadata(metadata: &AssetMetadata) -> Result<()> {
    if metadata.name.trim().is_empty()
        || metadata.name.len() > 256
        || metadata.collection.len() > 256
        || metadata.description.len() > 4096
        || metadata.tags.len() > 32
        || metadata
            .tags
            .iter()
            .any(|tag| tag.trim().is_empty() || tag.len() > 64)
        || [&metadata.name, &metadata.collection, &metadata.description]
            .into_iter()
            .chain(metadata.tags.iter())
            .any(|s| s.contains('\0'))
    {
        return Err(error(
            "Metadata needs a name (up to 256 bytes), collection (256), description (4096) and at most 32 tags (64 each).",
        ));
    }
    Ok(())
}

pub(super) fn revision(entry: &LibraryEntry) -> Result<String> {
    let mut entry = entry.clone();
    entry.revision.clear();
    let bytes = serde_json::to_vec(&entry).map_err(|e| error(e.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn digest_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

pub(super) fn validate_entry(entry: &LibraryEntry) -> Result<()> {
    if uuid::Uuid::parse_str(&entry.id).is_err() || entry.id.len() != 36 {
        return Err(error("Asset ID must be a canonical UUID."));
    }
    validate_metadata(&entry.metadata)?;
    if let Some(origin) = &entry.origin
        && (uuid::Uuid::parse_str(&origin.library_id).is_err()
            || origin.library_id.len() != 36
            || uuid::Uuid::parse_str(&origin.asset_id).is_err()
            || origin.asset_id.len() != 36
            || !digest_valid(&origin.revision))
    {
        return Err(error(
            "Asset origin requires library and asset UUIDs and an exact revision.",
        ));
    }
    if entry.files.is_empty() || entry.files.len() > MAX_FILES {
        return Err(error("Asset file manifest is empty or exceeds 4096 files."));
    }
    if relative_member(&entry.source)? != entry.source {
        return Err(error("Asset source path is not normalized."));
    }
    let extension = Path::new(&entry.source)
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let supported = match entry.kind {
        LibraryKind::Model => matches!(extension.as_str(), "gltf" | "glb"),
        LibraryKind::Gaussian => matches!(
            extension.as_str(),
            "ply" | "mgs" | "myth-gaussian" | "surfels"
        ),
        LibraryKind::Texture => matches!(
            extension.as_str(),
            "png"
                | "jpg"
                | "jpeg"
                | "webp"
                | "bmp"
                | "tga"
                | "gif"
                | "tif"
                | "tiff"
                | "dds"
                | "ktx"
                | "ktx2"
                | "myth-image"
        ),
        LibraryKind::Environment => matches!(extension.as_str(), "hdr" | "exr" | "myth-image"),
        LibraryKind::Material => Path::new(&entry.source)
            .file_name()
            .is_some_and(|name| name == MATERIAL_FILE),
    };
    if !supported {
        return Err(error("Asset entry point does not match its declared type."));
    }
    let mut paths = BTreeSet::new();
    let mut total = 0_u64;
    for file in &entry.files {
        if relative_member(&file.path)? != file.path
            || !paths.insert(file.path.to_ascii_lowercase())
        {
            return Err(error("Asset file paths conflict or are not normalized."));
        }
        if !digest_valid(&file.sha256) || file.bytes > MAX_FILE_BYTES {
            return Err(error("Invalid asset file digest or length."));
        }
        total = total
            .checked_add(file.bytes)
            .ok_or_else(|| error("Asset length overflow."))?;
    }
    if total > MAX_ENTRY_BYTES || !entry.files.iter().any(|f| f.path == entry.source) {
        return Err(error(
            "Asset entry point is not in its bounded file manifest.",
        ));
    }
    if entry.kind == LibraryKind::Material
        && entry
            .root_asset
            .as_ref()
            .is_none_or(|id| id.trim().is_empty())
    {
        return Err(error("Material asset is missing its root material ID."));
    }
    if entry.kind != LibraryKind::Material && entry.root_asset.is_some() {
        return Err(error("Only material bundles may define a root asset ID."));
    }
    if let Some(bounds) = entry.facts.bounds
        && (!bounds.iter().flatten().all(|v| v.is_finite())
            || (0..3).any(|i| bounds[0][i] > bounds[1][i]))
    {
        return Err(error("Asset bounds must be finite and ordered."));
    }
    if !digest_valid(&entry.revision) || revision(entry)? != entry.revision {
        return Err(error("Asset entry revision does not match its manifest."));
    }
    Ok(())
}

fn validate_catalog(catalog: &LibraryCatalog) -> Result<()> {
    if catalog.version != LIBRARY_VERSION {
        return Err(error(format!(
            "Library schema {} is unsupported; expected {}. The catalog was not modified.",
            catalog.version, LIBRARY_VERSION
        )));
    }
    if catalog.entries.len() > MAX_ENTRIES {
        return Err(error("Asset library exceeds 10000 entries."));
    }
    for (id, entry) in &catalog.entries {
        if id != &entry.id {
            return Err(error("Catalog key and asset ID disagree."));
        }
        validate_entry(entry)?;
    }
    Ok(())
}

pub(super) fn selected_entry<'a>(
    catalog: &'a LibraryCatalog,
    id: &str,
    expected_revision: &str,
) -> Result<&'a LibraryEntry> {
    let entry = catalog
        .entries
        .get(id)
        .ok_or_else(|| error(format!("Asset '{id}' is not registered in this project.")))?;
    if expected_revision != entry.revision {
        return Err(error(
            "The asset changed since it was selected. Refresh the library and try again.",
        ));
    }
    Ok(entry)
}

pub(super) fn catalog_bytes(catalog: &LibraryCatalog) -> Result<Vec<u8>> {
    validate_catalog(catalog)?;
    let bytes = serde_json::to_vec_pretty(catalog).map_err(|e| error(e.to_string()))?;
    if bytes.len() as u64 > MAX_CATALOG_BYTES {
        return Err(error("Asset catalog exceeds 16 MiB."));
    }
    Ok(bytes)
}

pub(super) struct CatalogLock {
    _file: same_file::Handle,
}

impl CatalogLock {
    pub(super) fn acquire(store: &Path) -> Result<Self> {
        regular_directory(store)?;
        let path = store.join(".catalog.lock");
        ordinary_file_if_present(&path)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(io_error)?;
        // OS locks are released even after a crash. Keep the ordinary lock file
        // in place: unlinking it would allow a second inode to bypass a waiter.
        file.try_lock().map_err(|e| {
            error(format!(
                "The asset catalog is being updated ({e}). Retry when the other import completes."
            ))
        })?;
        let held = same_file::Handle::from_file(file).map_err(io_error)?;
        if same_file::Handle::from_path(&path).map_err(io_error)? != held {
            return Err(error("Catalog lock file changed while acquiring the lock."));
        }
        Ok(Self { _file: held })
    }
}

pub(super) fn atomic_catalog_write(store: &Path, bytes: &[u8]) -> Result<()> {
    regular_directory(store)?;
    let destination = store.join("index.json");
    ordinary_file_if_present(&destination)?;
    let temporary = store.join(format!(".index-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(io_error)?;
    let result = (|| {
        file.write_all(bytes).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
        drop(file);
        fs::rename(&temporary, &destination).map_err(io_error)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
#[path = "storage_tests.rs"]
mod tests;
