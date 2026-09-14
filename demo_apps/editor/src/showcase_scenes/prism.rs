//! Prism's editable optical assets and original imported animation.

use std::path::Path;

use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorOwner, Result, SceneDocument,
    SceneIoError, TextureDocument,
};
use showcase::{editor_support::prism as optics, prism};

pub async fn build(root: &Path, preset: prism::VisualPreset) -> Result<SceneDocument> {
    let mut document = super::import_model(root, prism::MODEL_FILE).await?;
    document.assets.insert(
        "showcase/environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: super::uri(root, prism::ENV_FILE),
        }),
    );
    let mut loaded = super::load_source(document, root, prism::MODEL_FILE).await?;
    let glass = prism::GlassMaterials::from_assets(&loaded.assets);
    for (variant, dispersion) in [("on", true), ("off", false)] {
        for (name, handle) in optics::PAGES.into_iter().zip(glass.handles(dispersion)) {
            loaded.register_material(format!("showcase/glass/{name}/{variant}"), handle)?;
        }
    }
    glass
        .apply(&mut loaded.scene, true)
        .map_err(SceneIoError::Invalid)?;
    let environment = loaded.bindings.assets.textures["showcase/environment"];
    let rig = prism::FolioRig::new(&mut loaded.scene, environment, 1280.0 / 720.0, false);
    rig.apply(&mut loaded.scene, preset, false);
    super::name_rig(&mut loaded, rig.camera, rig.lights);
    loaded
        .scene
        .set_name(rig.camera, "Prism Folio / Overview camera");
    let camera = loaded.scene.camera(rig.camera).expect("new camera").clone();
    let detail = loaded.scene.add_camera(camera);
    loaded
        .scene
        .edit_node(detail)
        .set_position_vec(prism::DETAIL_POSITION)
        .look_at(prism::DETAIL_TARGET);
    loaded
        .scene
        .set_name(detail, "Prism Folio / Glass detail camera");
    loaded
        .bindings
        .nodes
        .insert("showcase/camera/detail".into(), detail);
    let model = loaded.bindings.nodes["showcase/model"];
    prism::play_animation(&mut loaded.scene, model, 0.0).map_err(SceneIoError::Invalid)?;
    super::enable_startup(&mut loaded, Some(prism::ANIMATION));
    loaded.scene.prepare_render();
    let mut document = loaded.snapshot()?;
    let mut behavior = optics::descriptor().create_document(BehaviorOwner::Scene)?;
    behavior.id = "showcase/prism/optics".into();
    for (page, name) in
        optics::PAGES
            .into_iter()
            .zip(["Glass_Clear", "Glass_Violet", "Glass_Amber"])
    {
        let node = document
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some(name))
            .ok_or_else(|| SceneIoError::Invalid(format!("Missing Prism page {name}")))?;
        behavior.node_refs.insert(page.into(), node.id.clone());
        for variant in ["on", "off"] {
            behavior.asset_refs.insert(
                format!("{page}_{variant}"),
                BehaviorAssetReference {
                    asset: format!("showcase/glass/{page}/{variant}"),
                    kind: BehaviorAssetKind::Material,
                },
            );
        }
    }
    document.behaviors.push(behavior);
    document.validate()?;
    Ok(document)
}
