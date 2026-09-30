//! Semantic resource roles and library provenance belong to the editor, not to
//! the engine's texture view type. A 2D image alone is not an environment map.

use std::collections::BTreeMap;

use myth_scene_io::{AssetDocument, BackgroundDocument, SceneDocument, TextureDocument};
use serde::{Deserialize, Serialize};

use super::{LibraryEntry, LibraryKind, LibraryOrigin};

const BINDINGS_KEY: &str = "myth_editor.asset_bindings.v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryBinding {
    pub asset_id: String,
    pub revision: String,
    pub kind: LibraryKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<LibraryOrigin>,
}

#[must_use]
pub fn binding(
    metadata: &BTreeMap<String, serde_json::Value>,
    scene_asset: &str,
) -> Option<LibraryBinding> {
    serde_json::from_value(metadata.get(BINDINGS_KEY)?.get(scene_asset)?.clone()).ok()
}

pub fn record(document: &mut SceneDocument, scene_asset: &str, entry: &LibraryEntry) {
    let value = LibraryBinding {
        asset_id: entry.id.clone(),
        revision: entry.revision.clone(),
        kind: entry.kind,
        name: entry.metadata.name.clone(),
        origin: entry.origin.clone(),
    };
    let records = document
        .editor_metadata
        .entry(BINDINGS_KEY.into())
        .or_insert_with(|| serde_json::json!({}));
    if !records.is_object() {
        *records = serde_json::json!({});
    }
    records[scene_asset] = serde_json::to_value(value).expect("library binding is JSON-safe");
}

#[must_use]
pub fn existing(document: &SceneDocument, entry: &LibraryEntry) -> Option<String> {
    document.assets.iter().find_map(|(id, asset)| {
        let bound = binding(&document.editor_metadata, id)?;
        let same_catalog_entry = bound.asset_id == entry.id
            && bound.revision == entry.revision
            && bound.origin == entry.origin;
        // A read-only Agent candidate still uses the shared library identity;
        // its applied project copy has a different catalog ID and revision.
        // Both identify the same immutable source revision via provenance.
        let same_origin = entry
            .origin
            .as_ref()
            .is_some_and(|origin| bound.origin.as_ref() == Some(origin));
        ((same_catalog_entry || same_origin)
            && bound.kind == entry.kind
            && matches!(asset, AssetDocument::Texture(_)))
        .then(|| id.clone())
    })
}

#[must_use]
pub fn supported_dimension(asset: &AssetDocument) -> bool {
    matches!(asset, AssetDocument::Texture(texture)
        if matches!(texture.view_dimension(),
            wgpu::TextureViewDimension::D2 | wgpu::TextureViewDimension::Cube))
}

/// Existing authored bindings remain usable even if they predate the library.
/// Metadata never turns arrays, LUTs or other unsupported shapes into maps.
#[must_use]
pub fn is_environment_asset(document: &SceneDocument, id: &str) -> bool {
    let Some(asset) = document.assets.get(id) else {
        return false;
    };
    if !supported_dimension(asset) {
        return false;
    }
    matches!(asset, AssetDocument::Texture(TextureDocument::Hdr { .. }))
        || binding(&document.editor_metadata, id)
            .is_some_and(|value| value.kind == LibraryKind::Environment)
        || document.settings.environment.texture.as_deref() == Some(id)
        || matches!(&document.settings.background,
            BackgroundDocument::Texture { texture, mapping, .. }
                if texture == id && *mapping != myth_scene_io::BackgroundMappingDocument::Planar)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::TextureColorSpace;

    #[test]
    fn ordinary_images_and_model_dependencies_are_not_environment_assets() {
        let mut scene = SceneDocument::new();
        for (id, texture) in [
            (
                "albedo",
                TextureDocument::Image {
                    uri: "albedo.png".into(),
                    color_space: TextureColorSpace::Srgb,
                    mipmaps: true,
                },
            ),
            (
                "embedded",
                TextureDocument::Gltf {
                    uri: "model.glb".into(),
                    node_index: 0,
                    slot: "map".into(),
                },
            ),
            (
                "sky",
                TextureDocument::Hdr {
                    uri: "sky.hdr".into(),
                },
            ),
        ] {
            scene
                .assets
                .insert(id.into(), AssetDocument::Texture(texture));
        }
        assert!(!is_environment_asset(&scene, "albedo"));
        assert!(!is_environment_asset(&scene, "embedded"));
        assert!(is_environment_asset(&scene, "sky"));
        scene.settings.environment.texture = Some("albedo".into());
        let before = scene.clone();
        assert!(
            is_environment_asset(&scene, "albedo"),
            "retain a legacy bound map"
        );
        assert_eq!(scene, before, "classification must not migrate the scene");
        scene.settings.environment.texture = None;
        scene.settings.background = BackgroundDocument::Texture {
            texture: "albedo".into(),
            mapping: myth_scene_io::BackgroundMappingDocument::Planar,
            intensity: 1.0,
            rotation: 0.0,
        };
        assert!(
            !is_environment_asset(&scene, "albedo"),
            "a planar backdrop is not an environment role"
        );
    }
}
