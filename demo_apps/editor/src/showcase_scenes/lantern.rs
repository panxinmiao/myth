//! Lantern Court's original rig plus portable dynamic lighting bindings.

use std::path::Path;

use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorOwner, Result, SceneDocument,
    SceneIoError, TextureDocument,
};
use showcase::{editor_support::lantern as sequence, lantern};

pub async fn build(root: &Path, preset: lantern::VisualPreset) -> Result<SceneDocument> {
    let mut document = super::import_model(root, lantern::MODEL_FILE).await?;
    document.assets.insert(
        "showcase/environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: super::uri(root, lantern::ENV_FILE),
        }),
    );
    let mut loaded = super::load_source(document, root, lantern::MODEL_FILE).await?;
    let materials = lantern::CourtMaterials::from_assets(&loaded.assets);
    for (index, handle) in materials.handles().into_iter().enumerate() {
        loaded.register_material(format!("showcase/lantern/glow/{index:02}"), handle)?;
    }
    let environment = loaded.bindings.assets.textures["showcase/environment"];
    let mut rig = lantern::CourtRig::new(
        &mut loaded.scene,
        environment,
        1280.0 / 720.0,
        false,
        materials,
    );
    loaded
        .scene
        .update_subtree(loaded.bindings.nodes["showcase/model"]);
    rig.bind(&mut loaded.scene).map_err(SceneIoError::Invalid)?;
    rig.apply(&mut loaded.scene, preset, false);
    rig.animate(&mut loaded.scene, preset, 6.0, true);
    loaded
        .bindings
        .nodes
        .insert("showcase/camera".into(), rig.camera);
    loaded
        .scene
        .set_name(rig.camera, "Lantern Court / Overview camera");
    loaded
        .bindings
        .nodes
        .insert("showcase/light/sun".into(), rig.sun);
    loaded.scene.set_name(rig.sun, "Lantern Court / Sun");
    for &(index, light) in rig.lights() {
        loaded
            .bindings
            .nodes
            .insert(format!("showcase/light/lamp/{index:02}"), light);
        loaded
            .scene
            .set_name(light, &format!("Lantern Court / Lamp {index:02}"));
    }
    for (index, label) in [(1, "Courtyard"), (2, "Canopy")] {
        let camera = loaded.scene.camera(rig.camera).expect("new camera").clone();
        let camera = loaded.scene.add_camera(camera);
        let (position, target) = lantern::camera_dock(index);
        loaded
            .scene
            .edit_node(camera)
            .set_position_vec(position)
            .look_at(target);
        loaded
            .scene
            .set_name(camera, &format!("Lantern Court / {label} camera"));
        loaded
            .bindings
            .nodes
            .insert(format!("showcase/camera/dock/{index}"), camera);
    }
    loaded.scene.prepare_render();
    let mut document = loaded.snapshot()?;
    let mut behavior = sequence::descriptor().create_document(BehaviorOwner::Scene)?;
    behavior.id = "showcase/lantern/sequence".into();
    behavior.params["night"] = serde_json::json!(preset == lantern::VisualPreset::Night);
    for index in 0..sequence::LIGHT_COUNT {
        behavior.node_refs.insert(
            format!("light_{index:02}"),
            format!("showcase/light/lamp/{index:02}"),
        );
        let name = format!("LampLens_{index:02}");
        let node = document
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some(name.as_str()))
            .ok_or_else(|| SceneIoError::Invalid(format!("Missing Lantern Court {name}")))?;
        behavior
            .node_refs
            .insert(format!("lens_{index:02}"), node.id.clone());
    }
    for index in 0..sequence::MATERIAL_COUNT {
        behavior.asset_refs.insert(
            format!("glow_{index:02}"),
            BehaviorAssetReference {
                asset: format!("showcase/lantern/glow/{index:02}"),
                kind: BehaviorAssetKind::Material,
            },
        );
    }
    document.behaviors.push(behavior);
    document.validate()?;
    Ok(document)
}
