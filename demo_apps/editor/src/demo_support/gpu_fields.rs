//! Code-only fixtures for GPU light demonstrations and saved-scene compatibility.
//! These factories intentionally are not editor commands or a public GPU authoring
//! model. Grid/Volume and Lumen retain their existing codecs and authored data.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use myth::prelude::Vec4;
use myth_editor_gpu_lights::{Parameters, Pattern};
use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorDocument, BehaviorOwner,
    BehaviorPhase, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, Result,
    SceneDocument, SceneIoError, behavior_json_value,
};
use sha2::{Digest, Sha256};
use showcase::editor_support::lumen::LumenParameters;

#[must_use]
pub fn is_field_type(type_id: &str) -> bool {
    matches!(
        type_id,
        myth_editor_gpu_lights::TYPE_ID | showcase::editor_support::lumen::TYPE_ID
    )
}

/// Reject unsupported producer combinations before touching the document or
/// allocating resources. The current FrameComposer stores a single GPU hook.
pub fn validate_field_count(document: &SceneDocument) -> Result<()> {
    if document
        .behaviors
        .iter()
        .filter(|behavior| is_field_type(&behavior.type_id))
        .count()
        > 1
    {
        return Err(invalid(
            "This scene already has more than one GPU light producer. Keep one Grid, Volume or Lumen Tides field per scene.",
        ));
    }
    Ok(())
}

fn require_available(document: &SceneDocument) -> Result<()> {
    document.validate()?;
    if document
        .behaviors
        .iter()
        .any(|behavior| is_field_type(&behavior.type_id))
    {
        return Err(invalid(
            "This scene already has a GPU light field. Edit or delete its existing field before creating another; Grid, Volume and Lumen Tides currently share one GPU producer slot.",
        ));
    }
    Ok(())
}

/// Create only geometry, material, emitter node and its behavior. No environment,
/// camera, model, scene lighting or renderer settings are replaced.
pub fn create(
    document: &SceneDocument,
    parameters: &Parameters,
) -> Result<(SceneDocument, String)> {
    require_available(document)?;
    parameters.validate()?;
    let material = myth_editor_gpu_lights::emitter_material(parameters)?;
    let mut registries = myth_scene_io::SceneRegistries::default();
    myth_editor_gpu_lights::register(&mut registries)?;
    let custom = registries.materials.capture(&material, &mut |_| {
        Err(invalid("GPU field materials have no textures"))
    })?;
    add_field(
        document,
        FieldParts {
            name: match parameters.pattern {
                Pattern::Grid => "GPU Grid light field",
                Pattern::Volume => "GPU Volume light field",
            },
            geometry: myth_editor_gpu_lights::emitter_geometry(),
            material: MaterialDocument::Custom(Box::new(custom)),
            type_id: myth_editor_gpu_lights::TYPE_ID,
            params: behavior_json_value(parameters)?,
            lumen: false,
        },
    )
}

/// Instantiate Lumen's specific river, arch and aisle light pattern without
/// loading its architecture, camera, environment, preset or demonstration file.
pub fn create_lumen(
    document: &SceneDocument,
    parameters: &LumenParameters,
) -> Result<(SceneDocument, String)> {
    require_available(document)?;
    parameters.validate()?;
    let material = showcase::lumen_gpu::emitter_material(parameters.count);
    material
        .as_custom::<showcase::lumen_gpu::EmitterMaterial>()
        .expect("shared emitter material")
        .set_field(Vec4::new(
            parameters.time,
            parameters.preset.index() as f32,
            parameters.count as f32,
            0.0,
        ));
    let mut registries = myth_scene_io::SceneRegistries::default();
    showcase::editor_support::lumen::register(&mut registries)?;
    let custom = registries.materials.capture(&material, &mut |_| {
        Err(invalid("Lumen emitters have no textures"))
    })?;
    add_field(
        document,
        FieldParts {
            name: "Lumen Tides choreography",
            geometry: showcase::lumen_gpu::emitter_geometry(
                showcase::lumen_gpu::DESKTOP_LIGHT_COUNT,
            ),
            material: MaterialDocument::Custom(Box::new(custom)),
            type_id: showcase::editor_support::lumen::TYPE_ID,
            params: behavior_json_value(parameters)?,
            lumen: true,
        },
    )
}

struct FieldParts {
    name: &'static str,
    geometry: myth::prelude::Geometry,
    material: MaterialDocument,
    type_id: &'static str,
    params: serde_json::Value,
    lumen: bool,
}

fn add_field(document: &SceneDocument, parts: FieldParts) -> Result<(SceneDocument, String)> {
    let prefix = format!("gpu-field/{}", uuid::Uuid::new_v4());
    let node_id = format!("{prefix}/emitters");
    let geometry_id = format!("{prefix}/geometry");
    let material_id = format!("{prefix}/material");
    let path = stage_geometry(&parts.geometry)?;
    let mut candidate = document.clone();
    candidate.assets.insert(
        geometry_id.clone(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: path.to_string_lossy().replace('\\', "/"),
            geometry_id: if parts.lumen {
                "lumen-emitters-v1"
            } else {
                "gpu-field-emitters-v1"
            }
            .into(),
        }),
    );
    candidate
        .assets
        .insert(material_id.clone(), AssetDocument::Material(parts.material));
    let mut node = NodeDocument::new(&node_id);
    node.name = Some(parts.name.into());
    let mut mesh = MeshDocument::new(geometry_id, &material_id);
    mesh.cast_shadows = false;
    mesh.receive_shadows = false;
    node.mesh = Some(mesh);
    candidate.nodes.push(node);
    candidate.roots.push(node_id.clone());
    candidate.behaviors.push(BehaviorDocument {
        id: format!("{prefix}/behavior"),
        owner: BehaviorOwner::Node(node_id.clone()),
        enabled: true,
        phase: BehaviorPhase::AfterAnimation,
        type_id: parts.type_id.into(),
        version: 1,
        params: parts.params,
        state: None,
        node_refs: if parts.lumen {
            BTreeMap::from([("emitters".into(), node_id.clone())])
        } else {
            BTreeMap::default()
        },
        asset_refs: BTreeMap::from([(
            "emitters".into(),
            BehaviorAssetReference {
                asset: material_id,
                kind: BehaviorAssetKind::Material,
            },
        )]),
    });
    candidate.validate()?;
    Ok((candidate, node_id))
}

#[must_use]
pub fn field_for_node<'a>(document: &'a SceneDocument, node: &str) -> Option<&'a BehaviorDocument> {
    document.behaviors.iter().find(|behavior| {
        is_field_type(&behavior.type_id)
            && (behavior.owner == BehaviorOwner::Node(node.into())
                || behavior
                    .node_refs
                    .get("emitters")
                    .is_some_and(|id| id == node))
    })
}

pub fn update(
    document: &SceneDocument,
    node: &str,
    parameters: &Parameters,
) -> Result<SceneDocument> {
    parameters.validate()?;
    replace_parameters(
        document,
        node,
        myth_editor_gpu_lights::TYPE_ID,
        behavior_json_value(parameters)?,
    )
}

pub fn update_lumen(
    document: &SceneDocument,
    node: &str,
    parameters: &LumenParameters,
) -> Result<SceneDocument> {
    parameters.validate()?;
    replace_parameters(
        document,
        node,
        showcase::editor_support::lumen::TYPE_ID,
        behavior_json_value(parameters)?,
    )
}

fn replace_parameters(
    document: &SceneDocument,
    node: &str,
    type_id: &str,
    params: serde_json::Value,
) -> Result<SceneDocument> {
    validate_field_count(document)?;
    let behavior = field_for_node(document, node)
        .filter(|behavior| behavior.type_id == type_id)
        .ok_or_else(|| invalid("Selected node does not own the requested GPU light field"))?;
    let mut candidate = document.clone();
    candidate
        .behaviors
        .iter_mut()
        .find(|entry| entry.id == behavior.id)
        .expect("cloned behavior")
        .params = params;
    // The behavior is authoritative. Runtime preparation synchronizes its
    // material uniforms in editing and playback without changing asset IDs.
    candidate.validate()?;
    Ok(candidate)
}

/// Unsaved native geometry is staged by content hash. Ordinary workflow.save
/// relocates it into scene.assets; authored and Undo documents keep stable URIs.
fn stage_geometry(geometry: &myth::prelude::Geometry) -> Result<PathBuf> {
    let bytes = myth::assets::native_geometry::encode_geometry(geometry)
        .map_err(|error| invalid(format!("GPU field geometry: {error}")))?;
    let directory = std::env::temp_dir().join("myth-editor-gpu-field-assets");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{:x}.myth-geometry", Sha256::digest(&bytes)));
    if path.is_file() {
        if std::fs::read(&path)? != bytes {
            return Err(invalid("GPU geometry cache content differs from its hash"));
        }
        return Ok(path);
    }
    let temporary = directory.join(format!("{}.tmp", uuid::Uuid::new_v4()));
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

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}
