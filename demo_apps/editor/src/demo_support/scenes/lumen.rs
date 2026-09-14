//! The original Lumen Tides rig and GPU field as ordinary editable scene data.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use myth::prelude::Vec4;
use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorDocument, BehaviorOwner,
    BehaviorPhase, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, Result,
    SceneDocument, SceneIoError, TextureDocument,
};
use sha2::{Digest, Sha256};
use showcase::editor_support::lumen::{LumenParameters, Preset, TYPE_ID};
use showcase::lumen::{LumenRig, VisualPreset};
use showcase::lumen_gpu::{DESKTOP_LIGHT_COUNT, EmitterMaterial};

pub const EMITTER_GEOMETRY: &str = "showcase/lumen/geometry";
pub const EMITTER_MATERIAL: &str = "showcase/lumen/material";
pub const EMITTER_NODE: &str = "showcase/lumen/emitters";
pub const FIELD_BEHAVIOR: &str = "showcase/lumen/field";

pub async fn build(
    asset_root: &Path,
    preset: VisualPreset,
    local_lights: bool,
    bloom: bool,
) -> Result<SceneDocument> {
    let root = std::path::absolute(asset_root)?;
    let mut document = super::import_model(&root, showcase::lumen::MODEL_FILE).await?;
    document.assets.insert(
        "showcase/environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: super::uri(&root, showcase::lumen::ENV_FILE),
        }),
    );
    let geometry = cache_geometry()?;
    document.assets.insert(
        EMITTER_GEOMETRY.into(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: geometry.to_string_lossy().replace('\\', "/"),
            geometry_id: "showcase/lumen/emitters-v1".into(),
        }),
    );
    let material = showcase::lumen_gpu::emitter_material(DESKTOP_LIGHT_COUNT);
    material
        .as_custom::<EmitterMaterial>()
        .expect("shared emitter material")
        .set_field(Vec4::new(
            0.0,
            preset.index() as f32,
            DESKTOP_LIGHT_COUNT as f32,
            0.0,
        ));
    let custom = crate::scene::workflow::registries()
        .materials
        .capture(&material, &mut |_| {
            Err(SceneIoError::Invalid(
                "Lumen emitters have no texture dependencies".into(),
            ))
        })?;
    document.assets.insert(
        EMITTER_MATERIAL.into(),
        AssetDocument::Material(MaterialDocument::Custom(Box::new(custom))),
    );
    let mut node = NodeDocument::new(EMITTER_NODE);
    node.name = Some("GPU light emitters".into());
    let mut mesh = MeshDocument::new(EMITTER_GEOMETRY, EMITTER_MATERIAL);
    mesh.cast_shadows = false;
    mesh.receive_shadows = false;
    node.mesh = Some(mesh);
    document.nodes.push(node);
    document.roots.push(EMITTER_NODE.into());
    document.behaviors.push(BehaviorDocument {
        id: FIELD_BEHAVIOR.into(),
        owner: BehaviorOwner::Scene,
        enabled: true,
        phase: BehaviorPhase::AfterAnimation,
        type_id: TYPE_ID.into(),
        version: 1,
        params: myth_scene_io::behavior_json_value(&LumenParameters {
            preset: match preset {
                VisualPreset::Tide => Preset::Tide,
                VisualPreset::Afterglow => Preset::Afterglow,
            },
            local_lights,
            ..LumenParameters::default()
        })?,
        state: None,
        node_refs: BTreeMap::from([("emitters".into(), EMITTER_NODE.into())]),
        asset_refs: BTreeMap::from([(
            "emitters".into(),
            BehaviorAssetReference {
                asset: EMITTER_MATERIAL.into(),
                kind: BehaviorAssetKind::Material,
            },
        )]),
    });
    let mut loaded = super::load_source(document, &root, showcase::lumen::MODEL_FILE).await?;
    let environment = loaded.bindings.assets.textures["showcase/environment"];
    let rig = LumenRig::new(&mut loaded.scene, environment, 1280.0 / 720.0, false);
    rig.apply(&mut loaded.scene, preset, false, bloom);
    loaded.scene.set_name(rig.camera, "Lumen Tides camera");
    loaded.scene.set_name(rig.sun, "Architecture key light");
    loaded
        .bindings
        .nodes
        .insert("showcase/camera".into(), rig.camera);
    loaded
        .bindings
        .nodes
        .insert("showcase/light/key".into(), rig.sun);
    loaded.bindings.editor_metadata.insert(
        "myth.editor.showcase.v1".into(),
        serde_json::json!({ "preset": match (preset, local_lights, bloom) {
            (VisualPreset::Afterglow, _, _) => "lumen-afterglow",
            (_, false, _) => "lumen-tide-unlit",
            (_, _, false) => "lumen-tide-no-bloom",
            _ => "lumen-tide",
        }}),
    );
    loaded.scene.prepare_render();
    loaded.snapshot()
}

/// Temporary staging for an unsaved scene. The ordinary native geometry save
/// path writes the file into the destination scene's assets directory; saved
/// demonstration projects therefore retain no dependency on this cache.
fn cache_geometry() -> Result<PathBuf> {
    let geometry = showcase::lumen_gpu::emitter_geometry(DESKTOP_LIGHT_COUNT);
    let bytes = myth::assets::native_geometry::encode_geometry(&geometry)
        .map_err(|error| SceneIoError::Invalid(format!("Lumen emitter geometry: {error}")))?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    let directory = std::env::temp_dir().join("myth-editor-showcase-assets");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("lumen-emitters-{digest}.myth-geometry"));
    if path.exists() {
        if std::fs::read(&path)? != bytes {
            return Err(SceneIoError::Invalid(
                "Lumen geometry cache content disagrees with its hash".into(),
            ));
        }
        return Ok(path);
    }
    let temporary = directory.join(format!("lumen-emitters-{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        if let Err(error) = std::fs::rename(&temporary, &path) {
            if std::fs::read(&path).ok().as_deref() != Some(bytes.as_slice()) {
                return Err(error.into());
            }
            std::fs::remove_file(&temporary)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result?;
    Ok(path)
}
