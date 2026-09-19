//! Bounded authored behavior inspection and protection shared by tool operations.

use std::{collections::BTreeMap, io::Write};

use myth_scene_io::{BehaviorCatalog, BehaviorDocument, BehaviorOwner, Result, SceneDocument};
use serde::Serialize;
use serde_json::Value;

use super::operations::invalid;
use crate::scene::node_policy::{self, PolicyIndex};

pub const MAX_BEHAVIOR_BYTES: usize = 64 * 1024;

#[derive(Serialize)]
struct Inspection<'a> {
    behavior: &'a BehaviorDocument,
    document_index: usize,
    schema_available: bool,
    edit_blocked_reason: Option<String>,
    pose_source: &'static str,
    runtime_note: &'static str,
}

/// A hard serialization budget: stop before allocating or exposing a large
/// opaque state/parameter payload. Never truncate data that could be edited back.
pub(super) fn bounded_value(value: &impl Serialize) -> Result<Value> {
    struct Buffer(Vec<u8>);
    impl Write for Buffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > MAX_BEHAVIOR_BYTES.saturating_sub(self.0.len()) {
                return Err(std::io::Error::other("behavior data exceeds 64 KiB"));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut buffer = Buffer(Vec::new());
    serde_json::to_writer(&mut buffer, value).map_err(invalid)?;
    serde_json::from_slice(&buffer.0).map_err(invalid)
}

pub(super) fn require_unlocked(
    document: &SceneDocument,
    behavior: &BehaviorDocument,
) -> Result<()> {
    let policy = PolicyIndex::new(document)?;
    let owner = match &behavior.owner {
        BehaviorOwner::Scene => None,
        BehaviorOwner::Node(id) => Some(id),
    };
    let referenced: Vec<_> = owner
        .into_iter()
        .chain(behavior.node_refs.values())
        .collect();
    for id in &referenced {
        if let Some(source) = policy.transform_lock_source(id) {
            return Err(invalid(format!(
                "behavior '{}' affects node '{id}', protected by '{source}'; unlock it in the editor before editing",
                behavior.id
            )));
        }
    }
    // A locked skinned mesh also protects every deforming joint and its parent
    // chain, even when that skeleton is outside the mesh's node hierarchy.
    // Check this explicitly so reordering a single protected behavior across
    // an unrelated one cannot evade the final filtered-order policy check.
    if !referenced.is_empty() && !document.animation.skins.is_empty() {
        let parents: BTreeMap<_, _> = document
            .nodes
            .iter()
            .flat_map(|node| {
                node.children
                    .iter()
                    .map(|child| (child.as_str(), node.id.as_str()))
            })
            .collect();
        for (mesh, skin) in &document.animation.skins {
            if let Some(source) = policy.lock_source(mesh)
                && let Some(skeleton) = document.animation.skeletons.get(&skin.skeleton)
            {
                for bone in &skeleton.bones {
                    let mut current = Some(bone.as_str());
                    while let Some(node) = current {
                        if referenced.iter().any(|id| id.as_str() == node) {
                            return Err(invalid(format!(
                                "behavior '{}' affects joint '{node}' of mesh '{mesh}', protected by '{source}'; unlock it in the editor before editing",
                                behavior.id
                            )));
                        }
                        current = parents.get(node).copied();
                    }
                }
            }
        }
    }
    if !behavior.asset_refs.is_empty() {
        let protected = node_policy::protected_asset_ids(document)?;
        if let Some(reference) = behavior
            .asset_refs
            .values()
            .find(|reference| protected.contains(&reference.asset))
        {
            return Err(invalid(format!(
                "behavior '{}' references asset '{}' used by a locked node; unlock the affected node in the editor before editing",
                behavior.id, reference.asset
            )));
        }
    }
    Ok(())
}

/// Read exact authoring data, including initial state, without invoking a codec
/// or observing a Play process. The response is bounded before making a copy.
pub fn inspect_behavior(
    document: &SceneDocument,
    catalog: &BehaviorCatalog,
    id: &str,
) -> Result<Value> {
    if id.is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        return Err(invalid(
            "behavior ID must be 1..=1024 bytes without control characters",
        ));
    }
    let (document_index, behavior) = document
        .behaviors
        .iter()
        .enumerate()
        .find(|(_, behavior)| behavior.id == id)
        .ok_or_else(|| invalid("behavior instance ID was not found"))?;
    bounded_value(&Inspection {
        behavior,
        document_index,
        schema_available: catalog.types.iter().any(|descriptor| {
            descriptor.type_id == behavior.type_id && descriptor.version == behavior.version
        }),
        edit_blocked_reason: require_unlocked(document, behavior)
            .err()
            .map(|error| error.to_string()),
        pose_source: "authored_document",
        runtime_note: "State is authored initial state, not a live runtime snapshot. Phase takes priority over document order. Project Rust implementations require Play project; inspection and animation audition do not execute them.",
    })
}
