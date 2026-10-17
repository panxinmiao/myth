//! Source assets and categorized scene resources. A source can be placed many
//! times; it is not an authored prefab with overrides or update propagation.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use egui::{Color32, Ui};
use myth_scene_io::{
    AssetDocument, GaussianSourceDocument, GeometryDocument, MaterialDocument, Result,
    SceneDocument, SceneIoError, TextureDocument,
};
use serde::{Deserialize, Serialize};

use crate::project::assets::ProjectAssetKind;
use crate::project::panel::ProjectCommand;
use crate::project::panel::ProjectUiState;

const METADATA: &str = "myth.editor.content-library.v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Category {
    #[default]
    All,
    Models,
    Gaussian,
    Materials,
    Textures,
    Geometry,
    Profiles,
    Other,
}

impl Category {
    pub const ALL: [Self; 8] = [
        Self::All,
        Self::Models,
        Self::Gaussian,
        Self::Materials,
        Self::Textures,
        Self::Geometry,
        Self::Profiles,
        Self::Other,
    ];
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All assets",
            Self::Models => "Models",
            Self::Gaussian => "3D Gaussian",
            Self::Materials => "Materials",
            Self::Textures => "Textures / Environments",
            Self::Geometry => "Geometry",
            Self::Profiles => "SSS profiles",
            Self::Other => "Other",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Grouping {
    #[default]
    Type,
    Source,
    Folder,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub key: String,
    pub name: String,
    pub category: Category,
    /// Current runtime URI, so Save As/relink uses the same source as the scene.
    pub source: String,
    /// Informational import provenance; never needed to load an owned snapshot.
    pub original_source: Option<String>,
    pub folder: String,
    pub asset_id: Option<String>,
    pub instances: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelSource {
    name: String,
    /// A glTF subresource anchors this entry to normal resource rebasing.
    anchor: Option<String>,
    /// Fallback for a meshless glTF, or a deliberately removed subresource.
    source: String,
    #[serde(default)]
    roots: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Library {
    models: BTreeMap<String, ModelSource>,
    folders: BTreeMap<String, String>,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Content library: {message}"))
}

fn read(document: &SceneDocument) -> Result<Library> {
    let library: Library = document
        .editor_metadata
        .get(METADATA)
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()?
        .unwrap_or_default();
    if library.models.len() > 10_000 || library.folders.len() > 30_000 {
        return Err(invalid("metadata entry limit exceeded"));
    }
    Ok(library)
}

fn write(document: &mut SceneDocument, library: &Library) -> Result<()> {
    if library.models.len() > 10_000 || library.folders.len() > 30_000 {
        return Err(invalid("metadata entry limit exceeded"));
    }
    document
        .editor_metadata
        .insert(METADATA.into(), serde_json::to_value(library)?);
    Ok(())
}

fn gltf_uri(asset: &AssetDocument) -> Option<&str> {
    match asset {
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive { uri, .. })
        | AssetDocument::Texture(TextureDocument::Gltf { uri, .. })
        | AssetDocument::Material(MaterialDocument::Gltf { uri, .. }) => Some(uri),
        _ => None,
    }
}

fn model_uri<'a>(document: &'a SceneDocument, source: &'a ModelSource) -> &'a str {
    source
        .anchor
        .as_ref()
        .and_then(|id| document.assets.get(id))
        .and_then(gltf_uri)
        .unwrap_or(&source.source)
}

fn file_name(uri: &str) -> String {
    uri.rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or(uri)
        .to_owned()
}

/// Called inside the existing import transaction, before committing its history.
/// Repeated imports reuse the library entry while retaining independent nodes.
pub fn record_model(document: &mut SceneDocument, source: &Path, base: &Path) -> Result<()> {
    let source = resolved_source(base, &source.to_string_lossy())?;
    let mut library = read(document)?;
    let roots: Vec<_> = crate::assets::reimport::imports(document)
        .into_iter()
        .filter(|import| {
            resolved_source(base, &import.source.to_string_lossy())
                .is_ok_and(|path| same_uri(&source, &path))
        })
        .map(|import| import.root)
        .collect();
    for model in library.models.values_mut() {
        let current = resolved_source(base, model_uri(document, model))?;
        if same_uri(&source, &current) {
            for root in roots {
                if !model.roots.contains(&root) {
                    model.roots.push(root);
                }
            }
            return write(document, &library);
        }
    }
    let anchor = document.assets.iter().find_map(|(id, asset)| {
        gltf_uri(asset)
            .and_then(|uri| resolved_source(base, uri).ok())
            .filter(|uri| same_uri(uri, &source))
            .map(|_| id.clone())
    });
    let key = format!("model:{}", uuid::Uuid::new_v4());
    library.models.insert(
        key,
        ModelSource {
            name: file_name(&source),
            anchor,
            source: relative_source(&source, base)?,
            roots,
        },
    );
    write(document, &library)
}

fn resolved_source(base: &Path, uri: &str) -> Result<String> {
    if uri.starts_with("https://") || uri.starts_with("http://") {
        return Ok(uri.into());
    }
    // Recovery directories come from canonicalize on Windows. Normalize before
    // the URI resolver changes backslashes to '/', otherwise `\\?\C:\...`
    // becomes `//?/C:/...` and is mistaken for an ordinary UNC source.
    let base = crate::project::assets::ordinary_path(std::path::absolute(base)?);
    #[cfg(windows)]
    let uri = crate::project::assets::ordinary_path(uri.replace('/', "\\").into());
    #[cfg(windows)]
    let uri = uri.to_string_lossy();
    #[cfg(windows)]
    let uri = uri.as_ref();
    let uri = myth_scene_io::resolve_asset_uri(&base, uri)?;
    let source = crate::project::assets::normalize_absolute(
        &crate::project::assets::ordinary_path(uri.into()),
    );
    // Sources loaded by Scene IO use canonical paths. Match them when the
    // editor was opened through a system alias such as macOS /var -> /private/var.
    // Missing source components remain lexical so dependency repair still works.
    Ok(
        crate::project::assets::canonicalize_existing_ancestor(source)
            .to_string_lossy()
            .replace('\\', "/"),
    )
}

fn relative_source(uri: &str, base: &Path) -> Result<String> {
    if uri.starts_with("https://") || uri.starts_with("http://") {
        return Ok(uri.into());
    }
    let base = crate::project::assets::normalize_absolute(&crate::project::assets::ordinary_path(
        std::path::absolute(base)?,
    ));
    let base = crate::project::assets::canonicalize_existing_ancestor(base);
    Ok(
        crate::project::assets::relative_source(Path::new(uri), &base)
            .to_string_lossy()
            .replace('\\', "/"),
    )
}

#[cfg(all(test, target_os = "macos"))]
mod macos_path_tests {
    use super::*;
    use std::path::PathBuf;

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            // /tmp is a system alias on macOS even when TMPDIR already uses
            // a canonical /private/var path.
            let path =
                Path::new("/tmp").join(format!("myth-browser-paths-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            assert_eq!(self.0.parent(), Some(Path::new("/tmp")));
            assert!(
                self.0
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-browser-paths-")
            );
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn system_aliases_keep_missing_sources_and_new_scene_directories_relative() {
        let directory = Directory::new();
        let canonical = std::fs::canonicalize(&directory.0).unwrap();
        assert_ne!(canonical, directory.0);
        std::fs::create_dir(directory.0.join("assets")).unwrap();
        std::fs::write(directory.0.join("assets/model.glb"), b"source").unwrap();
        let new_base = directory.0.join("new/scenes");
        assert!(!new_base.exists());
        for source in ["assets/model.glb", "missing/nested/model.glb"] {
            let resolved = resolved_source(&directory.0, source).unwrap();
            assert_eq!(Path::new(&resolved), canonical.join(source));
            assert_eq!(
                relative_source(&resolved, &new_base).unwrap(),
                format!("../../{source}")
            );
            assert_eq!(
                resolved_source(&new_base, &format!("../../{source}")).unwrap(),
                resolved
            );
        }
    }

    #[test]
    fn ancestor_resolution_stops_at_non_directory_errors() {
        let directory = Directory::new();
        let file = directory.0.join("file");
        std::fs::write(&file, b"not a directory").unwrap();
        let invalid = file.join("missing.glb");
        assert_eq!(
            crate::project::assets::canonicalize_existing_ancestor(invalid.clone()),
            invalid
        );
    }

    #[test]
    fn remote_sources_are_not_rewritten() {
        for uri in [
            "http://example.com/model.glb",
            "https://example.com/model.glb",
        ] {
            assert_eq!(
                resolved_source(Path::new("/tmp/missing"), uri).unwrap(),
                uri
            );
            assert_eq!(
                relative_source(uri, Path::new("/tmp/missing")).unwrap(),
                uri
            );
        }
    }
}

/// Declared sources stay dependencies even after the final instance is removed.
/// The keys identify library entries, rather than runtime engine assets.
pub fn model_sources(document: &SceneDocument) -> Result<Vec<(String, String)>> {
    Ok(read(document)?
        .models
        .into_iter()
        .map(|(key, model)| (key, model_uri(document, &model).to_owned()))
        .collect())
}

/// A moved project resolves library URIs against its new scene directory. Keep
/// the older reimport baseline's absolute locator in sync before layout checks.
/// Only explicitly recorded import roots participate; arbitrary metadata never
/// changes engine references or bypasses the original source-layout guard.
pub fn synchronize_import_sources(document: &mut SceneDocument, base: &Path) -> Result<()> {
    let library = read(document)?;
    let imports: BTreeMap<_, _> = crate::assets::reimport::imports(document)
        .into_iter()
        .map(|import| (import.root, import.source))
        .collect();
    let mut changes = Vec::new();
    for model in library.models.values() {
        let current = resolved_source(base, model_uri(document, model))?;
        for root in &model.roots {
            let Some(source) = imports.get(root) else {
                continue;
            };
            let old = resolved_source(base, &source.to_string_lossy())?;
            if !same_uri(&current, &old) {
                // Compare canonical locations, but relink using the locator
                // actually stored in this import record. Older records can
                // retain a system alias (e.g. /var instead of /private/var).
                changes.push((source.to_string_lossy().into_owned(), current.clone()));
            }
        }
    }
    changes.sort();
    changes.dedup();
    for (old, current) in changes {
        crate::assets::reimport::relink_sources(document, &old, Path::new(&current), base)?;
    }
    Ok(())
}

/// Call before ordinary asset rebasing: the anchor still uses `old_base` here.
/// Storing the fallback too makes a later removal of its anchor safe.
pub fn rebase_sources(
    document: &mut SceneDocument,
    old_base: &Path,
    new_base: &Path,
) -> Result<()> {
    if !document.editor_metadata.contains_key(METADATA) {
        return Ok(());
    }
    let mut library = read(document)?;
    for model in library.models.values_mut() {
        let current = resolved_source(old_base, model_uri(document, model))?;
        model.source = relative_source(&current, new_base)?;
    }
    write(document, &library)
}

/// Update retained sources as part of the same transaction as resource relink.
/// Do this before mutating anchors, so matching uses their previous URI.
pub fn relink_sources(
    document: &mut SceneDocument,
    old_uri: &str,
    replacement: &Path,
    base: &Path,
) -> Result<usize> {
    if !document.editor_metadata.contains_key(METADATA) {
        return Ok(0);
    }
    let old = resolved_source(base, old_uri)?;
    let replacement = relative_source(
        &resolved_source(base, &replacement.to_string_lossy())?,
        base,
    )?;
    let mut library = read(document)?;
    let mut count = 0;
    for model in library.models.values_mut() {
        if same_uri(&resolved_source(base, model_uri(document, model))?, &old)
            || same_uri(&resolved_source(base, &model.source)?, &old)
        {
            model.source.clone_from(&replacement);
            model.name = file_name(&replacement);
            count += 1;
        }
    }
    if count > 0 {
        write(document, &library)?;
    }
    Ok(count)
}

fn same_uri(a: &str, b: &str) -> bool {
    if cfg!(windows) && !a.starts_with("http") && !b.starts_with("http") {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

/// Borrow the resource's own URI; do not clone dense custom shader contracts or
/// procedural data just to draw one source label.
fn asset_uri(asset: &AssetDocument) -> Option<&str> {
    match asset {
        AssetDocument::Texture(
            TextureDocument::Native { uri, .. }
            | TextureDocument::Image { uri, .. }
            | TextureDocument::Hdr { uri }
            | TextureDocument::Lut { uri }
            | TextureDocument::Gltf { uri, .. },
        )
        | AssetDocument::Geometry(
            GeometryDocument::GltfPrimitive { uri, .. } | GeometryDocument::Native { uri, .. },
        )
        | AssetDocument::Gaussian(
            GaussianSourceDocument::Ply { uri }
            | GaussianSourceDocument::Mgs { uri }
            | GaussianSourceDocument::Native { uri },
        )
        | AssetDocument::Material(MaterialDocument::Gltf { uri, .. }) => Some(uri),
        AssetDocument::Terrain(source) => Some(&source.uri),
        _ => None,
    }
}

/// One model per source file, followed by its separately editable subresources.
/// Legacy scenes are discovered from glTF resource URIs without rewriting them.
pub fn entries(document: &SceneDocument) -> Result<Vec<Entry>> {
    let library = read(document)?;
    let mut result = Vec::new();
    let mut sources = BTreeSet::new();
    let mut asset_nodes = BTreeMap::<&str, BTreeSet<&str>>::new();
    let mut model_nodes = BTreeMap::<&str, BTreeSet<&str>>::new();
    let node_ids: BTreeSet<_> = document.nodes.iter().map(|node| node.id.as_str()).collect();
    for node in &document.nodes {
        if let Some(mesh) = &node.mesh {
            asset_nodes
                .entry(&mesh.geometry)
                .or_default()
                .insert(&node.id);
            asset_nodes
                .entry(&mesh.material)
                .or_default()
                .insert(&node.id);
            if let Some(uri) = document.assets.get(&mesh.geometry).and_then(gltf_uri) {
                model_nodes.entry(uri).or_default().insert(&node.id);
            }
        }
        if let Some(gaussian) = &node.gaussian {
            asset_nodes
                .entry(&gaussian.asset)
                .or_default()
                .insert(&node.id);
        }
    }
    let instances = |uri: &str| {
        model_nodes.get(uri).map_or_else(Vec::new, |nodes| {
            nodes.iter().map(|node| (*node).to_owned()).collect()
        })
    };
    for (key, model) in &library.models {
        let uri = model_uri(document, model);
        if sources.insert(uri.to_owned()) {
            result.push(Entry {
                key: key.clone(),
                name: model.name.clone(),
                category: Category::Models,
                source: uri.into(),
                original_source: None,
                folder: library.folders.get(key).cloned().unwrap_or_default(),
                asset_id: None,
                instances: if model.roots.is_empty() {
                    instances(uri)
                } else {
                    model
                        .roots
                        .iter()
                        .filter(|root| node_ids.contains(root.as_str()))
                        .cloned()
                        .collect()
                },
            });
        }
    }
    for (id, asset) in &document.assets {
        if let Some(uri) = gltf_uri(asset)
            && sources.insert(uri.to_owned())
        {
            let key = format!("model-legacy:{id}");
            result.push(Entry {
                folder: library.folders.get(&key).cloned().unwrap_or_default(),
                key,
                name: file_name(uri),
                category: Category::Models,
                source: uri.into(),
                original_source: None,
                asset_id: None,
                instances: instances(uri),
            });
        }
        let key = format!("asset:{id}");
        let source = asset_uri(asset).unwrap_or_default().to_owned();
        let category = match asset {
            AssetDocument::Gaussian(_) => Category::Gaussian,
            AssetDocument::Geometry(_) | AssetDocument::Terrain(_) => Category::Geometry,
            AssetDocument::Material(_) => Category::Materials,
            AssetDocument::Texture(_) => Category::Textures,
            AssetDocument::SssProfile(_) => Category::Profiles,
        };
        let info = crate::assets::gaussian::import::source_info(document, id);
        let name = info.as_ref().map_or_else(
            || match asset {
                AssetDocument::Material(material) => {
                    crate::assets::materials::editor::authored_name(material)
                        .unwrap_or(id)
                        .to_owned()
                }
                AssetDocument::Texture(_) if !source.is_empty() => file_name(&source),
                _ => id.clone(),
            },
            |info| info.name.clone(),
        );
        let nodes = asset_nodes.get(id.as_str()).map_or_else(Vec::new, |nodes| {
            nodes.iter().map(|node| (*node).to_owned()).collect()
        });
        result.push(Entry {
            folder: library.folders.get(&key).cloned().unwrap_or_default(),
            key,
            name,
            category,
            source,
            original_source: info.map(|info| info.original_source.to_string_lossy().into_owned()),
            asset_id: Some(id.clone()),
            instances: nodes,
        });
    }
    result.sort_by(|a, b| (a.category, &a.name, &a.key).cmp(&(b.category, &b.name, &b.key)));
    Ok(result)
}

/// Logical collections only. No files, source paths, bindings or asset IDs move.
pub fn move_to_folder(document: &SceneDocument, key: &str, folder: &str) -> Result<SceneDocument> {
    if !entries(document)?.iter().any(|entry| entry.key == key) {
        return Err(invalid("the selected asset no longer exists"));
    }
    let folder = folder.trim().replace('\\', "/");
    if folder.len() > 240
        || (!folder.is_empty()
            && folder.split('/').any(|part| {
                part.is_empty()
                    || matches!(part, "." | "..")
                    || part.contains(':')
                    || part.chars().any(char::is_control)
            }))
    {
        return Err(invalid(
            "use a relative collection such as Characters/Heroes",
        ));
    }
    let mut library = read(document)?;
    if folder.is_empty() {
        library.folders.remove(key);
    } else {
        library.folders.insert(key.into(), folder);
    }
    let mut candidate = document.clone();
    write(&mut candidate, &library)?;
    candidate.validate()?;
    Ok(candidate)
}

pub async fn place_model(
    session: crate::scene::session::EditorSession,
    key: &str,
) -> Result<(
    crate::scene::session::EditorSession,
    myth_scene_io::LoadedScene,
)> {
    let entry = entries(&session.document)?
        .into_iter()
        .find(|entry| entry.key == key && entry.category == Category::Models)
        .ok_or_else(|| invalid("select a model source"))?;
    let uri = myth_scene_io::resolve_asset_uri(&session.asset_base, &entry.source)?;
    // The regular importer gives every node, skin, animation and behavior binding
    // a fresh identity. It never copies stale edited runtime slot handles.
    Box::pin(crate::scene::workflow::import(session, uri.into())).await
}

#[derive(Clone, Debug)]
pub struct BrowserState {
    pub category: Category,
    pub grouping: Grouping,
    pub group: Option<String>,
    pub search: String,
    pub selected: Option<String>,
    pub project_files: bool,
    pub tiles: bool,
    folder: String,
    folder_selection: Option<String>,
}
impl Default for BrowserState {
    fn default() -> Self {
        Self {
            category: Category::All,
            grouping: Grouping::Type,
            group: None,
            search: String::new(),
            selected: None,
            project_files: false,
            tiles: false,
            folder: String::new(),
            folder_selection: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Command {
    PlaceModel(String),
    PlaceGaussian(String),
    Inspect(String),
    SelectNode(String),
    MoveToFolder { key: String, folder: String },
    Project(ProjectCommand),
    ImportModel,
    ImportGaussian,
}

fn group(entry: &Entry, grouping: Grouping) -> String {
    match grouping {
        Grouping::Type => entry.category.label().into(),
        Grouping::Source => {
            if entry.source.is_empty() {
                "Generated / embedded".into()
            } else {
                entry.source.clone()
            }
        }
        Grouping::Folder => {
            if entry.folder.is_empty() {
                "Unfiled".into()
            } else {
                entry.folder.clone()
            }
        }
    }
}

fn source_label(entry: &Entry) -> String {
    match &entry.original_source {
        Some(original) => format!(
            "Current source: {}\nImported from: {original}",
            entry.source
        ),
        None => entry.source.clone(),
    }
}

fn project_category(kind: ProjectAssetKind) -> Category {
    match kind {
        ProjectAssetKind::Model => Category::Models,
        ProjectAssetKind::Gaussian => Category::Gaussian,
        ProjectAssetKind::Image
        | ProjectAssetKind::Environment
        | ProjectAssetKind::Lut
        | ProjectAssetKind::NativeImage => Category::Textures,
        ProjectAssetKind::NativeGeometry => Category::Geometry,
        _ => Category::Other,
    }
}

/// Files without a standalone importer remain browsable, but must not emit a
/// command that the frontend cannot perform. Native subresources are brought in
/// through their containing scene, preserving resource identities and settings.
#[must_use]
pub fn project_file_command(
    asset: &crate::project::assets::ProjectAsset,
) -> Option<ProjectCommand> {
    match asset.kind {
        ProjectAssetKind::Scene => Some(ProjectCommand::OpenScene(asset.path.clone())),
        ProjectAssetKind::Model
        | ProjectAssetKind::Gaussian
        | ProjectAssetKind::Image
        | ProjectAssetKind::Environment
        | ProjectAssetKind::Terrain
        | ProjectAssetKind::TerrainSource
        | ProjectAssetKind::Lut => Some(ProjectCommand::Import {
            path: asset.path.clone(),
            kind: asset.kind,
        }),
        ProjectAssetKind::Shader
        | ProjectAssetKind::NativeGeometry
        | ProjectAssetKind::NativeImage
        | ProjectAssetKind::NativeAnimation => None,
    }
}

fn selected_project_file<'a>(
    project: &'a ProjectUiState,
    key: &str,
) -> Option<&'a crate::project::assets::ProjectAsset> {
    project
        .index
        .as_ref()?
        .assets
        .iter()
        .find(|asset| asset.path.to_string_lossy() == key)
}

impl BrowserState {
    fn reconcile(&mut self, entries: &[Entry]) {
        if self.category != Category::All
            && !entries.iter().any(|entry| entry.category == self.category)
        {
            self.category = Category::All;
            self.group = None;
        }
        if self
            .selected
            .as_ref()
            .is_some_and(|key| !entries.iter().any(|entry| &entry.key == key))
        {
            self.selected = None;
            self.folder_selection = None;
            self.folder.clear();
        }
    }
}

pub fn draw(
    ui: &mut Ui,
    state: &mut BrowserState,
    document: &SceneDocument,
    project: &ProjectUiState,
    editable: bool,
) -> Vec<Command> {
    draw_inner(ui, state, document, project, editable, false)
}

pub fn draw_scene_resources(
    ui: &mut Ui,
    state: &mut BrowserState,
    document: &SceneDocument,
    project: &ProjectUiState,
    editable: bool,
) -> Vec<Command> {
    state.project_files = false;
    draw_inner(ui, state, document, project, editable, true)
}

fn draw_inner(
    ui: &mut Ui,
    state: &mut BrowserState,
    document: &SceneDocument,
    project: &ProjectUiState,
    editable: bool,
    scene_only: bool,
) -> Vec<Command> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        if !scene_only
            && (ui
                .selectable_value(&mut state.project_files, false, "Scene library")
                .changed()
                | ui.selectable_value(&mut state.project_files, true, "Project files")
                    .changed())
        {
            state.group = None;
            state.selected = None;
        }
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text("Search name or source...")
                .desired_width(200.0),
        );
        ui.menu_button("Import", |ui| {
            if ui
                .add_enabled(editable, egui::Button::new("glTF / GLB..."))
                .clicked()
            {
                commands.push(Command::ImportModel);
                ui.close();
            }
            if ui
                .add_enabled(editable, egui::Button::new("3D Gaussian..."))
                .clicked()
            {
                commands.push(Command::ImportGaussian);
                ui.close();
            }
        });
        if state.project_files
            && ui
                .add_enabled(!project.scanning, egui::Button::new("Refresh"))
                .clicked()
        {
            commands.push(Command::Project(ProjectCommand::Refresh));
        }
        ui.selectable_value(&mut state.tiles, false, "List");
        ui.selectable_value(&mut state.tiles, true, "Tiles");
    });
    let entries = if state.project_files {
        project.index.as_ref().map_or_else(Vec::new, |index| {
            index
                .assets
                .iter()
                .map(|asset| Entry {
                    key: asset.path.to_string_lossy().into_owned(),
                    name: file_name(&asset.path.to_string_lossy()),
                    category: project_category(asset.kind),
                    source: asset.path.to_string_lossy().into_owned(),
                    original_source: None,
                    folder: asset.relative_path.parent().map_or(String::new(), |path| {
                        path.to_string_lossy().replace('\\', "/")
                    }),
                    asset_id: None,
                    instances: Vec::new(),
                })
                .collect()
        })
    } else {
        match entries(document) {
            Ok(entries) => entries,
            Err(error) => {
                ui.colored_label(Color32::LIGHT_RED, error.to_string());
                return commands;
            }
        }
    };
    state.reconcile(&entries);
    ui.horizontal_wrapped(|ui| {
        for category in Category::ALL {
            let count = entries
                .iter()
                .filter(|entry| category == Category::All || entry.category == category)
                .count();
            if count > 0
                && ui
                    .selectable_value(
                        &mut state.category,
                        category,
                        format!("{} ({count})", category.label()),
                    )
                    .changed()
            {
                state.group = None;
            }
        }
    });
    let query = state.search.to_lowercase();
    let matches: Vec<_> = entries
        .iter()
        .filter(|entry| {
            (state.category == Category::All || entry.category == state.category)
                && (query.is_empty()
                    || format!("{} {} {}", entry.name, entry.source, entry.category.label())
                        .to_lowercase()
                        .contains(&query))
        })
        .collect();
    ui.horizontal(|ui| {
        ui.label("Group by");
        for (value, label) in [
            (Grouping::Type, "Type"),
            (Grouping::Source, "Source"),
            (Grouping::Folder, "Collection / folder"),
        ] {
            if ui
                .selectable_value(&mut state.grouping, value, label)
                .changed()
            {
                state.group = None;
            }
        }
        ui.weak(format!("{} items", matches.len()));
    });
    if !state.project_files
        && let Some(entry) = state
            .selected
            .as_ref()
            .and_then(|key| entries.iter().find(|entry| &entry.key == key))
    {
        if state.folder_selection != state.selected {
            state.folder.clone_from(&entry.folder);
            state.folder_selection.clone_from(&state.selected);
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(crate::ui::display_name::short_name(&entry.name))
                .on_hover_text(source_label(entry));
            if matches!(entry.category, Category::Models | Category::Gaussian)
                && ui
                    .add_enabled(editable, egui::Button::new("Place in scene"))
                    .clicked()
            {
                commands.push(if entry.category == Category::Models {
                    Command::PlaceModel(entry.key.clone())
                } else {
                    Command::PlaceGaussian(entry.asset_id.clone().expect("Gaussian asset"))
                });
            }
            if let Some(node) = entry.instances.first()
                && ui.small_button("Select instance").clicked()
            {
                commands.push(Command::SelectNode(node.clone()));
            }
            if let Some(id) = &entry.asset_id
                && ui.small_button("Inspect").clicked()
            {
                commands.push(Command::Inspect(id.clone()));
            }
            ui.label("Collection");
            ui.add(
                egui::TextEdit::singleline(&mut state.folder)
                    .hint_text("Characters/Heroes")
                    .desired_width(145.0),
            );
            if ui
                .add_enabled(
                    editable && state.folder != entry.folder,
                    egui::Button::new("Move"),
                )
                .clicked()
            {
                commands.push(Command::MoveToFolder {
                    key: entry.key.clone(),
                    folder: state.folder.clone(),
                });
            }
        });
    }
    if state.project_files
        && let Some(asset) = state
            .selected
            .as_deref()
            .and_then(|key| selected_project_file(project, key))
    {
        ui.horizontal_wrapped(|ui| {
            ui.label(crate::ui::display_name::short_name(&file_name(
                &asset.path.to_string_lossy(),
            )))
            .on_hover_text(asset.path.to_string_lossy().as_ref());
            if let Some(command) = project_file_command(asset) {
                let label = if asset.kind == ProjectAssetKind::Scene {
                    "Open scene"
                } else {
                    "Import selected"
                };
                if ui.add_enabled(editable, egui::Button::new(label)).clicked() {
                    commands.push(Command::Project(command));
                }
            } else {
                ui.weak("This is a supporting resource. Open its scene to use its saved bindings.");
            }
        });
    }
    if state.project_files {
        ui.weak(
            "Double-click supported files to import/open. Folder grouping follows the filesystem.",
        );
    } else {
        ui.weak("Models place their original source with fresh animation/skin bindings. Collections organize assets without moving files.");
    }
    ui.separator();
    let mut groups = BTreeMap::<String, usize>::new();
    for entry in &matches {
        *groups.entry(group(entry, state.grouping)).or_default() += 1;
    }
    if state
        .group
        .as_ref()
        .is_some_and(|selected| !groups.contains_key(selected))
    {
        state.group = None;
    }
    let available = ui.available_size();
    let sidebar_width = 180.0_f32.min(available.x * 0.4);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(egui::vec2(sidebar_width, available.y), egui::Layout::top_down(egui::Align::Min), |ui| {
        ui.set_max_width(sidebar_width);
        egui::ScrollArea::vertical().id_salt("content_groups").max_height(available.y).show(ui, |ui| {
            if ui.selectable_label(state.group.is_none(), "All groups").clicked() { state.group = None; }
            for (name, count) in &groups {
                if ui.add(egui::Button::selectable(state.group.as_ref() == Some(name),
                    format!("{} ({count})", crate::ui::display_name::compact_name(name, 30))).truncate())
                    .on_hover_text(name).clicked() { state.group = Some(name.clone()); }
            }
        });
        });
        ui.separator();
        ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), available.y), egui::Layout::top_down(egui::Align::Min), |ui| {
        let filtered: Vec<_> = matches.iter().copied().filter(|entry| state.group.as_ref().is_none_or(|selected|
            &group(entry, state.grouping) == selected)).collect();
        let count = if state.tiles { (ui.available_width() / 148.0).floor().max(1.0) as usize } else { 1 };
        let height = if state.tiles { 91.0 } else { 29.0 };
        egui::ScrollArea::vertical().id_salt("content_entries").max_height(available.y).show_rows(ui, height, filtered.len().div_ceil(count), |ui, rows| {
            for row in rows {
                ui.horizontal(|ui| {
                    for entry in filtered.iter().skip(row * count).take(count) {
                        let label = if state.tiles { format!("{}\n\n{}", entry.category.label(), crate::ui::display_name::short_name(&entry.name)) }
                            else { format!("{}  ·  {}", crate::ui::display_name::short_name(&entry.name), entry.category.label()) };
                        let width = if state.tiles { 140.0 } else { ui.available_width() };
                        let button = egui::Button::selectable(state.selected.as_ref() == Some(&entry.key), label).truncate();
                        let button = if state.tiles { button } else { button.right_text("") };
                        let response = ui.add_sized([width, height - 4.0], button).on_hover_text(format!("{}\n{}\n{} mesh/node reference(s)", entry.name, source_label(entry), entry.instances.len()));
                        if response.clicked() { state.selected = Some(entry.key.clone()); }
                        if response.double_clicked() && editable {
                            if state.project_files {
                                if let Some(command) = selected_project_file(project, &entry.key).and_then(project_file_command) {
                                    commands.push(Command::Project(command));
                                }
                            } else if entry.category == Category::Models { commands.push(Command::PlaceModel(entry.key.clone())); }
                            else if entry.category == Category::Gaussian { commands.push(Command::PlaceGaussian(entry.asset_id.clone().unwrap())); }
                            else if let Some(id) = &entry.asset_id { commands.push(Command::Inspect(id.clone())); }
                        }
                    }
                });
            }
        });
        if filtered.is_empty() { ui.weak("No matching assets. Import a model or 3D Gaussian, or refresh project files."); }
        });
    });
    commands
}
