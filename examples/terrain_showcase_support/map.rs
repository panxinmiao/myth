//! Native scene export for the showcase's authored content.
//!
//! The caller publishes the cooked terrain and its external dependencies inside
//! the destination folder first. This writer materializes ordinary geometry and
//! image data into Myth's native sidecar files; resident terrain pages remain
//! runtime data and are deliberately excluded from the authored map.

use std::path::Path;

use myth::assets::AssetServer;
use myth::resources::{GeometryHandle, MaterialHandle, TextureHandle, texture::TextureSource};
use myth::scene::Scene;
use myth::scene_io::{
    AssetDocument, Result, SceneBindings, SceneDocument, SceneIoError, SceneSettingsDocument,
    TextureDocument, save_scene_to_file,
};

fn insert_unique<T: Copy + PartialEq>(values: &mut Vec<T>, value: T) {
    if !values.contains(&value) {
        values.push(value);
    }
}

/// Save a ready showcase scene and its CPU resources as a native `.mythscene`.
///
/// All terrain roots must already live below the scene's destination directory.
/// Their containers and content manifests are published by the caller alongside
/// those roots. Renderer policies and custom frame passes belong to the host,
/// and are outside the native scene document's authored state.
pub fn export(scene: &Scene, assets: &AssetServer, path: &Path) -> Result<()> {
    let destination = std::fs::canonicalize(
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )?;
    let mut bindings = SceneBindings::default();
    // Existing editor hint: open a showcase with its authored active camera.
    bindings.editor_metadata.insert(
        "myth.editor.showcase.v1".into(),
        serde_json::json!({"preset": "cedar-crossing"}),
    );
    let mut geometries: Vec<GeometryHandle> = Vec::new();
    let mut materials: Vec<MaterialHandle> = Vec::new();
    let mut textures: Vec<TextureHandle> = Vec::new();

    for (owner, mesh) in scene.meshes.iter() {
        if !scene.is_terrain_generated_node(owner) {
            insert_unique(&mut geometries, mesh.geometry);
            insert_unique(&mut materials, mesh.material);
        }
    }
    for (_, terrain) in scene.terrain_instances.iter() {
        if bindings.assets.terrain_id(terrain.asset).is_none() {
            let id = format!("terrain-{}", bindings.assets.terrains.len());
            bindings.register_terrain(id.clone(), terrain.asset, assets)?;
            let Some(AssetDocument::Terrain(source)) = bindings.asset_documents.get(&id) else {
                return Err(SceneIoError::Invalid(
                    "missing registered terrain source".into(),
                ));
            };
            let source = std::fs::canonicalize(&source.uri)?;
            if !source.starts_with(&destination) {
                return Err(SceneIoError::Invalid(format!(
                    "publish terrain inside the map directory before export: {}",
                    source.display()
                )));
            }
        }
        for &material in terrain.material_bindings.values() {
            insert_unique(&mut materials, material);
        }
        for prototype in terrain.content_bindings.values() {
            insert_unique(&mut geometries, prototype.geometry);
            insert_unique(&mut materials, prototype.material);
        }
    }

    for &handle in &materials {
        let material = assets
            .materials
            .get(handle)
            .ok_or_else(|| SceneIoError::Asset("map material is not loaded".into()))?;
        let mut gpu_only = false;
        material.visit_textures(&mut |source| match source {
            TextureSource::Asset(texture) => insert_unique(&mut textures, *texture),
            TextureSource::Attachment(_, _) => gpu_only = true,
        });
        if gpu_only {
            return Err(SceneIoError::Unsupported(
                "map material references a GPU-only attachment without CPU image data".into(),
            ));
        }
    }
    // Reuse the scene codec's texture traversal so environment, background and
    // tone-mapping references receive the same validation as the final save.
    SceneSettingsDocument::capture(scene, |texture| {
        insert_unique(&mut textures, texture);
        let index = textures.iter().position(|&value| value == texture).unwrap();
        Ok(format!("texture-{index}"))
    })?;

    for (index, texture) in textures.into_iter().enumerate() {
        bindings.register_texture(format!("texture-{index}"), texture, assets)?;
    }
    for (index, material) in materials.into_iter().enumerate() {
        bindings.register_material(format!("material-{index}"), material, assets)?;
    }
    for (index, geometry) in geometries.into_iter().enumerate() {
        bindings.register_geometry(format!("geometry-{index}"), geometry, assets)?;
    }
    save_scene_to_file(scene, assets, &mut bindings, &destination, path)?;
    // Texture loaders use the source path as a display name. The native image
    // already owns its pixels, so keep only the filename when sharing the map;
    // all actual resource URIs and typed texture settings remain unchanged.
    let mut document = SceneDocument::read_from_file(path)?;
    for asset in document.assets.values_mut() {
        if let AssetDocument::Texture(TextureDocument::Native { settings, .. }) = asset
            && let Some(name) = settings.name.as_mut()
        {
            *name = name.rsplit(['/', '\\']).next().unwrap_or(name).to_owned();
        }
    }
    document.save_to_file(path)
}
