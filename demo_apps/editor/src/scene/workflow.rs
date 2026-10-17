//! Isolated document transactions. A failed load never replaces the open scene.
use std::path::{Path, PathBuf};

use myth::scene_io::{
    LoadedScene, Result, SceneDocument, SceneRegistries, register_standard_behaviors,
};

use crate::scene::session::EditorSession;

#[must_use]
pub fn registries() -> SceneRegistries {
    let mut registry = SceneRegistries::default();
    register_standard_behaviors(&mut registry.behaviors).expect("unique built-in editor codecs");
    crate::demo_support::register_compatibility(&mut registry)
        .expect("unique bundled compatibility codecs");
    registry
}

/// Creation choices are standard behaviors plus metadata explicitly supplied by
/// the current project host. Loading an old scene must not add global tools.
#[must_use]
pub fn builtin_behavior_catalog() -> myth_scene_io::BehaviorCatalog {
    let mut registry = myth_scene_io::BehaviorRegistry::default();
    register_standard_behaviors(&mut registry).expect("unique standard behaviors");
    registry.catalog()
}

/// Augment inspection only for implementations already present in the document.
/// Project metadata takes precedence; the creation catalog remains unchanged.
#[must_use]
pub fn inspection_behavior_catalog(
    document: &SceneDocument,
    creation: &myth_scene_io::BehaviorCatalog,
) -> myth_scene_io::BehaviorCatalog {
    let mut catalog = creation.clone();
    let local = registries().behaviors.catalog();
    for behavior in &document.behaviors {
        if !catalog.types.iter().any(|descriptor| {
            descriptor.type_id == behavior.type_id && descriptor.version == behavior.version
        }) && let Some(descriptor) = local.types.iter().find(|descriptor| {
            descriptor.type_id == behavior.type_id && descriptor.version == behavior.version
        }) {
            catalog.types.push(descriptor.clone());
            if let Some(source) = local.sources.get(&behavior.type_id) {
                catalog
                    .sources
                    .entry(behavior.type_id.clone())
                    .or_insert_with(|| source.clone());
            }
        }
    }
    catalog
}

pub async fn instantiate_document(document: &SceneDocument, base: &Path) -> Result<LoadedScene> {
    let mut loaded = instantiate_preview(document, base).await?;
    // Loading evaluates animation startup poses. Authoring must show the same
    // local transforms and neutral morph values as the Inspector; Play uses the
    // original startup policy in its own instance instead.
    for node in &document.nodes {
        let transform = node.transform.to_runtime()?;
        loaded
            .scene
            .edit_node_transform(loaded.bindings.nodes[&node.id], |value| *value = transform);
    }
    for (id, weights) in &document.animation.morph_weights {
        loaded
            .scene
            .set_morph_weights(loaded.bindings.nodes[id], weights.clone());
    }
    loaded.scene.prepare_render();
    Ok(loaded)
}

pub async fn instantiate_preview(document: &SceneDocument, base: &Path) -> Result<LoadedScene> {
    crate::demo_support::validate_document(document)?;
    crate::assets::reimport::validate_source_layout(document)?;
    let mut loaded = document
        .instantiate_for_editing(base, &registries())
        .await?;
    loaded.scene.prepare_render();
    Ok(loaded)
}

/// Expose imported built-in material values to the inspector while retaining
/// source references, authored node defaults and animation startup policy.
pub fn resolve_inspector_assets(
    document: &mut SceneDocument,
    loaded: &mut LoadedScene,
) -> Result<()> {
    document.assets = loaded.snapshot()?.assets;
    loaded.bindings.asset_documents.clone_from(&document.assets);
    Ok(())
}

pub async fn open(path: PathBuf) -> Result<(EditorSession, LoadedScene)> {
    let path = std::path::absolute(path)?;
    let mut document = SceneDocument::read_from_file(&path)?;
    let base = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    crate::assets::browser::synchronize_import_sources(&mut document, &base)?;
    crate::assets::reimport::compact_baselines(&mut document)?;
    let mut loaded = instantiate_document(&document, &base).await?;
    resolve_inspector_assets(&mut document, &mut loaded)?;
    let session =
        EditorSession::from_document(document, loaded.asset_base().to_path_buf(), Some(path))?;
    Ok((session, loaded))
}

pub async fn import(
    mut session: EditorSession,
    path: PathBuf,
) -> Result<(EditorSession, LoadedScene)> {
    let mut document = session.document.clone();
    let id = format!("import-{}", uuid::Uuid::new_v4());
    document
        .import_gltf(
            path.to_string_lossy().replace('\\', "/"),
            &session.asset_base,
            &id,
        )
        .await?;
    crate::scene::node_policy::set_select_as_unit(&mut document, &id, true)?;
    let mut loaded = instantiate_document(&document, &session.asset_base).await?;
    resolve_inspector_assets(&mut document, &mut loaded)?;
    crate::assets::reimport::record_import(&mut document, &id, &path, &session.asset_base)?;
    crate::assets::browser::record_model(&mut document, &path, &session.asset_base)?;
    loaded
        .bindings
        .editor_metadata
        .clone_from(&document.editor_metadata);
    session.apply_document("Import glTF", document)?;
    session.selected = Some(id);
    Ok((session, loaded))
}

pub async fn import_texture(
    session: EditorSession,
    path: PathBuf,
    hdr: bool,
    environment: bool,
) -> Result<(EditorSession, LoadedScene)> {
    import_texture_with_target(
        session,
        path,
        hdr,
        environment.then_some(crate::ui::render_settings::EnvironmentImportTarget::Both),
    )
    .await
}

/// Import an external 3D color LUT and apply it to scene color grading. Loading
/// and format validation finish before the caller's authoring session is replaced.
pub async fn import_lut(
    mut session: EditorSession,
    path: PathBuf,
) -> Result<(EditorSession, LoadedScene)> {
    use myth::scene_io::{AssetDocument, TextureDocument};
    let path = std::path::absolute(path)?;
    let id = format!("lut-{}", uuid::Uuid::new_v4());
    let mut document = session.document.clone();
    document.assets.insert(
        id.clone(),
        AssetDocument::Texture(TextureDocument::Lut {
            uri: path.to_string_lossy().replace('\\', "/"),
        }),
    );
    document.settings.tone_mapping.lut_texture = Some(id);
    document.rebase_assets(&session.asset_base, &session.asset_base)?;
    let loaded = instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Import color LUT", document)?;
    Ok((session, loaded))
}

pub async fn import_texture_with_target(
    mut session: EditorSession,
    path: PathBuf,
    hdr: bool,
    environment: Option<crate::ui::render_settings::EnvironmentImportTarget>,
) -> Result<(EditorSession, LoadedScene)> {
    use myth::scene_io::{AssetDocument, TextureColorSpace, TextureDocument};
    let path = std::path::absolute(path)?;
    let id = format!("texture-{}", uuid::Uuid::new_v4());
    let mut document = session.document.clone();
    let uri = path.to_string_lossy().replace('\\', "/");
    let texture = if hdr {
        TextureDocument::Hdr { uri }
    } else {
        TextureDocument::Image {
            uri,
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }
    };
    document
        .assets
        .insert(id.clone(), AssetDocument::Texture(texture));
    if let Some(target) = environment {
        crate::ui::render_settings::apply_environment_texture(&mut document.settings, id, target)?;
    }
    document.rebase_assets(&session.asset_base, &session.asset_base)?;
    let loaded = instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Import texture", document)?;
    Ok((session, loaded))
}

/// Replace one source URI everywhere it is referenced, retaining authored
/// overrides and bindings. Loading must succeed before the undoable candidate
/// session is returned to the frontend.
pub async fn relink(
    mut session: EditorSession,
    uri: &str,
    replacement: &Path,
) -> Result<(EditorSession, LoadedScene)> {
    let replacement = crate::project::assets::ordinary_path(std::fs::canonicalize(replacement)?);
    let dependencies =
        crate::project::assets::scene_dependencies(&session.document, &session.asset_base);
    if dependencies.iter().any(|dependency| {
        dependency.uri == uri && dependency.assets.iter().any(|id| id.starts_with("model:"))
    }) {
        let mut validation = SceneDocument::new();
        validation
            .import_gltf(
                replacement.to_string_lossy().replace('\\', "/"),
                &session.asset_base,
                "validate-library-source",
            )
            .await?;
    }
    if let Some(dependency) = dependencies.iter().find(|dep| dep.uri == uri)
        && !dependency
            .assets
            .iter()
            .any(|id| session.document.assets.contains_key(id))
        && let Some(import) = crate::assets::reimport::imports(&session.document)
            .into_iter()
            .find(|import| Some(&import.source) == dependency.path.as_ref())
    {
        return Box::pin(relink_import(session, &import.root, &replacement)).await;
    }
    let mut document = crate::project::assets::relink_document(
        &session.document,
        uri,
        &replacement,
        &session.asset_base,
    )?;
    crate::assets::reimport::relink_sources(&mut document, uri, &replacement, &session.asset_base)?;
    let loaded = instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Replace resource path", document)?;
    Ok((session, loaded))
}

/// Prepare and load the complete candidate before presenting its change plan.
/// Conflicts remain reviewable, with Apply disabled by the frontend.
pub async fn prepare_reimport(
    session: &EditorSession,
    root: &str,
) -> Result<(crate::assets::reimport::ReimportPlan, Option<LoadedScene>)> {
    let plan =
        crate::assets::reimport::prepare(&session.document, root, &session.asset_base).await?;
    let loaded = if plan.can_apply() {
        let document = plan.apply(&session.document)?;
        Some(instantiate_document(&document, &session.asset_base).await?)
    } else {
        None
    };
    Ok((plan, loaded))
}

/// Repair a tracked model source, including imports that contain hierarchy only.
pub async fn relink_import(
    mut session: EditorSession,
    root: &str,
    replacement: &Path,
) -> Result<(EditorSession, LoadedScene)> {
    let import = crate::assets::reimport::imports(&session.document)
        .into_iter()
        .find(|import| import.root == root)
        .ok_or_else(|| {
            myth::scene_io::SceneIoError::Invalid("This model import is no longer tracked.".into())
        })?;
    let replacement = crate::project::assets::ordinary_path(std::fs::canonicalize(replacement)?);
    let mut validation = SceneDocument::new();
    validation
        .import_gltf(
            replacement.to_string_lossy().replace('\\', "/"),
            &session.asset_base,
            "validate-source",
        )
        .await?;
    let mut document = session.document.clone();
    crate::assets::browser::relink_sources(
        &mut document,
        &import.source.to_string_lossy(),
        &replacement,
        &session.asset_base,
    )?;
    for dependency in
        crate::project::assets::scene_dependencies(&session.document, &session.asset_base)
    {
        if dependency.path.as_ref() == Some(&import.source)
            && dependency
                .assets
                .iter()
                .any(|id| session.document.assets.contains_key(id))
        {
            document = crate::project::assets::relink_document(
                &document,
                &dependency.uri,
                &replacement,
                &session.asset_base,
            )?;
        }
    }
    crate::assets::reimport::relink_sources(
        &mut document,
        &import.source.to_string_lossy(),
        &replacement,
        &session.asset_base,
    )?;
    let loaded = instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Repair model source", document)?;
    Ok((session, loaded))
}

/// Save an isolated authoring instance, never the running preview. Reusing the
/// scene IO writer preserves its native sidecar and external-resource policy.
/// The first editor milestone reloads resources here; a future asset cache can
/// remove that cost without changing the document/session boundary.
pub async fn save(
    mut session: EditorSession,
    path: PathBuf,
) -> Result<(EditorSession, LoadedScene)> {
    let path = std::path::absolute(path)?;
    crate::assets::reimport::compact_baselines(&mut session.document)?;
    let base = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    if base != session.asset_base {
        session.document =
            crate::project::terrain_assets::package(&session.document, &session.asset_base, &path)?;
    }
    let mut loaded = instantiate_document(&session.document, &session.asset_base).await?;
    crate::assets::browser::rebase_sources(&mut session.document, &session.asset_base, &base)?;
    crate::project::terrain_assets::rebase_metadata(
        &mut session.document,
        &session.asset_base,
        &base,
    )?;
    loaded
        .bindings
        .editor_metadata
        .clone_from(&session.document.editor_metadata);
    loaded.save_to_file(&path)?;
    let document = SceneDocument::read_from_file(&path)?;
    // Keep the saved authoring document active even if source files disappear
    // immediately after the successful write: reuse the already loaded assets.
    // Its original bindings/base remain valid; future saves start from session.
    session.mark_saved(path, document, base)?;
    Ok((session, loaded))
}
