//! Isolated document transactions. A failed load never replaces the open scene.
use std::path::{Path, PathBuf};

use myth::scene_io::{DayNightCycleCodec, LoadedScene, Result, SceneDocument, SceneRegistries};

use crate::session::EditorSession;

#[must_use]
pub fn registries() -> SceneRegistries {
    let mut registry = SceneRegistries::default();
    registry
        .behaviors
        .register("myth.day-night-cycle", 1, DayNightCycleCodec)
        .expect("unique built-in editor codec");
    registry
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
    let mut loaded = document
        .instantiate_with_registries(base, &registries())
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
    let mut loaded = instantiate_document(&document, &session.asset_base).await?;
    resolve_inspector_assets(&mut document, &mut loaded)?;
    session.apply_document("Import glTF", document)?;
    session.selected = Some(id);
    Ok((session, loaded))
}

pub async fn import_texture(
    mut session: EditorSession,
    path: PathBuf,
    hdr: bool,
    environment: bool,
) -> Result<(EditorSession, LoadedScene)> {
    use myth::scene_io::{
        AssetDocument, BackgroundDocument, BackgroundMappingDocument, TextureColorSpace,
        TextureDocument,
    };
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
    if environment {
        document.settings.environment.texture = Some(id.clone());
        document.settings.background = BackgroundDocument::Texture {
            texture: id,
            rotation: 0.0,
            intensity: 1.0,
            mapping: BackgroundMappingDocument::Equirectangular,
        };
        document.settings.background_uniforms.rotation = 0.0;
        document.settings.background_uniforms.intensity = 1.0;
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
    let document = crate::project_assets::relink_document(
        &session.document,
        uri,
        replacement,
        &session.asset_base,
    )?;
    let loaded = instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Replace resource path", document)?;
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
    let mut loaded = instantiate_document(&session.document, &session.asset_base).await?;
    loaded.save_to_file(&path)?;
    let document = SceneDocument::read_from_file(&path)?;
    let base = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    // Keep the saved authoring document active even if source files disappear
    // immediately after the successful write: reuse the already loaded assets.
    // Its original bindings/base remain valid; future saves start from session.
    session.mark_saved(path, document, base)?;
    Ok((session, loaded))
}
