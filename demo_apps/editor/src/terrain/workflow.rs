use crate::scene::session::EditorSession;
use myth_scene_io::{
    AssetDocument, MaterialDocument, NodeDocument, SceneDocument, SceneIoError,
    TerrainContentPrototypeDocument, TerrainDocument, TerrainSourceDocument,
};
use myth_terrain::{
    cook::{CookRecipe, PublishFault, SampleInput},
    edit::{
        MAX_EDIT_SNAPSHOT_BYTES, TerrainEditCandidate, TerrainEditSession, TerrainEditSnapshot,
    },
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub const TERRAIN_EDIT_METADATA: &str = "myth.editor.terrain.v1";
fn error(value: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Terrain: {value}"))
}
pub fn load(path: &Path) -> myth_scene_io::Result<TerrainEditSession> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_EDIT_SNAPSHOT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_EDIT_SNAPSHOT_BYTES {
        return Err(error("source exceeds 64 MiB"));
    }
    let value: serde_json::Value = serde_json::from_slice(&bytes)?;
    let mut snapshot = match value.get("format").and_then(serde_json::Value::as_str) {
        Some("myth-terrain-edit") => TerrainEditSnapshot::from_bytes(&bytes).map_err(error)?,
        Some("myth-terrain") => {
            TerrainEditSnapshot::from_source(path, CookRecipe::default()).map_err(error)?
        }
        _ => TerrainEditSnapshot::new(
            serde_json::from_value::<SampleInput>(value)?,
            CookRecipe::default(),
        )
        .map_err(error)?,
    };
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    for source in &mut snapshot.content_sources {
        for prototype in &mut source.prototypes {
            if !prototype.resource_uri.starts_with("builtin/")
                && !prototype.resource_uri.starts_with("builtin:")
                && !prototype.resource_uri.starts_with("data:")
                && !prototype.resource_uri.contains("://")
            {
                prototype.resource_uri =
                    myth_scene_io::resolve_asset_uri(base, &prototype.resource_uri)?;
            }
        }
    }
    TerrainEditSession::new(snapshot).map_err(error)
}
pub fn source_for_node(session: &EditorSession, node: &str) -> myth_scene_io::Result<PathBuf> {
    let uri = session
        .document
        .editor_metadata
        .get(TERRAIN_EDIT_METADATA)
        .and_then(|records| records.get(node))
        .and_then(|record| record.get("source_uri"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            error("selected terrain has no full source snapshot; load its authoring recovery file")
        })?;
    let uri = myth_scene_io::resolve_asset_uri(&session.asset_base, uri)?;
    if uri.contains("://") {
        return Err(error("offline terrain editing requires a local source"));
    }
    Ok(PathBuf::from(uri))
}
pub struct PreparedTerrain {
    pub candidate: TerrainEditCandidate,
    pub document: SceneDocument,
    pub loaded: myth_scene_io::LoadedScene,
    pub node: String,
    pub base_revision: u64,
}
pub async fn prepare(
    session: &EditorSession,
    edits: &TerrainEditSession,
    target: &str,
    directory: &Path,
    previous: Option<&TerrainEditCandidate>,
) -> myth_scene_io::Result<PreparedTerrain> {
    prepare_with_bindings(session, edits, target, directory, previous, None).await
}
pub async fn prepare_with_bindings(
    session: &EditorSession,
    edits: &TerrainEditSession,
    target: &str,
    directory: &Path,
    previous: Option<&TerrainEditCandidate>,
    bindings: Option<&BTreeMap<String, TerrainContentPrototypeDocument>>,
) -> myth_scene_io::Result<PreparedTerrain> {
    let candidate = edits
        .build_candidate(directory, previous, PublishFault::None)
        .map_err(error)?;
    let mut document = session.document.clone();
    let node = if target.is_empty() {
        format!("terrain-{}", uuid::Uuid::new_v4())
    } else {
        target.to_owned()
    };
    let existing = document
        .nodes
        .iter()
        .find(|item| item.id == node)
        .and_then(|node| node.terrain.clone());
    if !target.is_empty() && existing.is_none() {
        return Err(error("target must be an authored terrain node"));
    }
    let asset = format!("terrain-source-{}", uuid::Uuid::new_v4());
    document.assets.insert(
        asset.clone(),
        AssetDocument::Terrain(TerrainSourceDocument {
            uri: candidate.runtime_path.to_string_lossy().replace('\\', "/"),
            expected_revision: candidate.runtime.root.revision_id.clone(),
        }),
    );
    let mut terrain = existing.unwrap_or_else(|| TerrainDocument {
        asset: asset.clone(),
        instance_id: uuid::Uuid::new_v4().to_string(),
        anchor_tile: [0; 2],
        anchor_offset_m: [0.0; 3],
        material_bindings: Default::default(),
        content_bindings: Default::default(),
        cast_shadows: true,
        receive_shadows: true,
    });
    terrain.asset = asset;
    if let Some(bindings) = bindings {
        terrain.content_bindings = bindings.clone();
    }
    terrain.material_bindings.retain(|slot, _| {
        candidate
            .runtime
            .root
            .layers
            .iter()
            .any(|layer| layer.material_slot == *slot)
    });
    for layer in &candidate.runtime.root.layers {
        if !terrain.material_bindings.contains_key(&layer.material_slot) {
            let material = format!("terrain-material-{}", uuid::Uuid::new_v4());
            document.assets.insert(
                material.clone(),
                AssetDocument::Material(MaterialDocument::physical(
                    [0.28, 0.44, 0.18, 1.0],
                    0.9,
                    0.0,
                )),
            );
            terrain
                .material_bindings
                .insert(layer.material_slot.clone(), material);
        }
    }
    for content in &candidate.content {
        for prototype in &content.manifest.prototypes {
            if !terrain
                .content_bindings
                .contains_key(&prototype.binding_slot)
            {
                return Err(error(format!(
                    "select geometry and material for prototype '{}' in the Terrain panel",
                    prototype.binding_slot
                )));
            }
        }
    }
    if let Some(target) = document.nodes.iter_mut().find(|item| item.id == node) {
        target.terrain = Some(terrain);
    } else {
        let mut target = NodeDocument::new(&node);
        target.name = Some("Terrain".into());
        target.terrain = Some(terrain);
        document.nodes.push(target);
        document.roots.push(node.clone());
    }
    let metadata = document
        .editor_metadata
        .entry(TERRAIN_EDIT_METADATA.into())
        .or_insert_with(|| serde_json::json!({}));
    let object = metadata
        .as_object_mut()
        .ok_or_else(|| error("invalid terrain editing metadata"))?;
    object.insert(node.clone(),serde_json::json!({"source_uri":candidate.recovery_path.to_string_lossy().replace('\\',"/")}));
    document.rebase_assets(&session.asset_base, &session.asset_base)?;
    document.validate()?;
    let loaded =
        crate::scene::workflow::instantiate_document(&document, &session.asset_base).await?;
    Ok(PreparedTerrain {
        candidate,
        document,
        loaded,
        node,
        base_revision: session.revision(),
    })
}
