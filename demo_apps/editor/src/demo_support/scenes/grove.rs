//! The editable Memory Grove scene, using the original presentation rig.

use std::io::Write;
use std::path::Path;

use myth_scene_io::{
    AssetDocument, BehaviorDocument, GaussianSourceDocument, Result, SceneDocument, SceneIoError,
    TextureDocument,
};
use sha2::{Digest, Sha256};
use showcase::editor_support::grove::{GroveParams, TYPE_ID};
use showcase::grove;

/// Build the full desktop grove. Its Gaussian source is staged as compact native
/// binary; normal Save writes a durable content-addressed copy beside the scene.
pub async fn build(asset_root: &Path) -> Result<SceneDocument> {
    let root = std::path::absolute(asset_root)?;
    let mut document = super::import_model(&root, grove::MODEL_FILE).await?;
    document.assets.insert(
        "showcase/environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: super::uri(&root, grove::ENV_FILE),
        }),
    );
    let bytes = std::fs::read(root.join(grove::SURFELS_FILE))?;
    let asset = grove::load_canopy(&bytes, false).map_err(SceneIoError::Asset)?;
    let bytes = myth::assets::native_gaussian::encode_gaussian(&asset)
        .map_err(|error| SceneIoError::Asset(error.to_string()))?;
    document.assets.insert(
        "showcase/canopy-source".into(),
        AssetDocument::Gaussian(GaussianSourceDocument::Native {
            uri: stage_canopy(&bytes)?,
        }),
    );
    let mut loaded = super::load_source(document, &root, grove::MODEL_FILE).await?;
    let environment = loaded.bindings.assets.textures["showcase/environment"];
    let canopy = loaded.bindings.assets.gaussians["showcase/canopy-source"];
    let rig = grove::GroveRig::new(
        &mut loaded.scene,
        environment,
        canopy,
        1280.0 / 720.0,
        false,
        false,
    );
    for (id, handle, name) in [
        ("showcase/camera", rig.camera, "Memory Grove camera"),
        (
            "showcase/canopy",
            rig.canopy,
            "Oriented leaf canopy (39,600 surfels)",
        ),
        ("showcase/light/key", rig.key, "Grove key light"),
    ] {
        loaded.bindings.nodes.insert(id.into(), handle);
        loaded.scene.set_name(handle, name);
    }
    let rim = loaded
        .scene
        .lights
        .iter()
        .find_map(|(node, _)| (node != rig.key).then_some(node));
    if let Some(rim) = rim {
        loaded
            .bindings
            .nodes
            .insert("showcase/light/rim".into(), rim);
        loaded.scene.set_name(rim, "Grove rim light");
    }
    let stage = loaded.scene.find_node_by_name("Stage").and_then(|stage| {
        loaded
            .bindings
            .nodes
            .iter()
            .find_map(|(id, node)| (*node == stage).then(|| id.clone()))
    });
    loaded.scene.prepare_render();
    let mut document = loaded.snapshot()?;
    let mut behavior = BehaviorDocument::new(
        TYPE_ID,
        1,
        serde_json::to_value(GroveParams::default())
            .map_err(|error| SceneIoError::Invalid(error.to_string()))?,
    );
    behavior.phase = myth_scene_io::BehaviorPhase::AfterAnimation;
    behavior.node_refs = [
        ("root", "showcase/model"),
        ("camera", "showcase/camera"),
        ("canopy", "showcase/canopy"),
        ("key", "showcase/light/key"),
    ]
    .map(|(name, id)| (name.into(), id.into()))
    .into();
    if let Some(stage) = stage {
        behavior.node_refs.insert("stage".into(), stage);
    }
    document.behaviors.push(behavior);
    document.validate()?;
    Ok(document)
}

/// Set authored controls and the matching settled authoring view together.
/// A reveal-enabled behavior still starts its own fresh clock on Play.
pub fn configure(document: &mut SceneDocument, params: &GroveParams) -> Result<()> {
    params.validate()?;
    let behavior = document
        .behaviors
        .iter_mut()
        .find(|behavior| behavior.type_id == TYPE_ID)
        .ok_or_else(|| SceneIoError::Invalid("Memory Grove behavior is missing".into()))?;
    behavior.params =
        serde_json::to_value(params).map_err(|error| SceneIoError::Invalid(error.to_string()))?;
    let canopy_id = behavior
        .node_refs
        .get("canopy")
        .ok_or_else(|| SceneIoError::Invalid("Memory Grove canopy reference is missing".into()))?;
    let gaussian = document
        .nodes
        .iter_mut()
        .find(|node| &node.id == canopy_id)
        .and_then(|node| node.gaussian.as_mut())
        .ok_or_else(|| SceneIoError::Invalid("Memory Grove canopy is missing".into()))?;
    let snapshot = myth_scene_io::GaussianDocument::from_runtime(
        &myth::prelude::GaussianInstance::with_presentation(
            myth::resources::GaussianAssetHandle::default(),
            grove::GroveRig::presentation(1.0, params.points),
        ),
        gaussian.asset.clone(),
    )?;
    gaussian.presentation = snapshot.presentation;
    Ok(())
}

fn stage_canopy(bytes: &[u8]) -> Result<String> {
    let directory = std::env::temp_dir().join("myth-editor-showcase-native");
    std::fs::create_dir_all(&directory)?;
    let digest = Sha256::digest(bytes);
    let path = directory.join(format!("{digest:x}.myth-gaussian"));
    if path.try_exists()? {
        if std::fs::read(&path)? != bytes {
            return Err(SceneIoError::Asset(
                "cached showcase Gaussian conflicts with its content hash".into(),
            ));
        }
    } else {
        let temporary = directory.join(format!("{}.tmp", uuid::Uuid::new_v4()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let outcome = (|| -> std::io::Result<()> {
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            match std::fs::rename(&temporary, &path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if std::fs::read(&path)? == bytes {
                        Ok(())
                    } else {
                        Err(error)
                    }
                }
                Err(error) => Err(error),
            }
        })();
        if temporary.exists() {
            let _ = std::fs::remove_file(&temporary);
        }
        outcome?;
    }
    Ok(path.to_string_lossy().replace('\\', "/"))
}
