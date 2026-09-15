//! Enforce local edits after all operations and rest-pose normalization.

use std::collections::BTreeSet;

use myth_scene_io::{Result, SceneDocument};

use super::{EditScope, MAX_OPERATIONS, operations::invalid};

pub(super) fn validate(
    before: &SceneDocument,
    after: &SceneDocument,
    scope: &EditScope,
) -> Result<()> {
    if scope.node_ids.len() > MAX_OPERATIONS || scope.clip_ids.len() > MAX_OPERATIONS {
        return Err(invalid("scope exceeds the entity limit"));
    }
    let nodes: BTreeSet<_> = scope.node_ids.iter().collect();
    let clips: BTreeSet<_> = scope.clip_ids.iter().collect();
    if nodes.len() != scope.node_ids.len() || clips.len() != scope.clip_ids.len() {
        return Err(invalid("scope contains duplicate IDs"));
    }
    let mut permitted = before.clone();
    for id in nodes.iter().copied() {
        let old = permitted
            .nodes
            .iter_mut()
            .find(|node| &node.id == id)
            .ok_or_else(|| invalid(format!("scope node '{id}' does not exist")))?;
        let new = after
            .nodes
            .iter()
            .find(|node| &node.id == id)
            .ok_or_else(|| invalid("scoped edits cannot delete nodes"))?;
        if old.children != new.children {
            return Err(invalid("scoped edits cannot change hierarchy"));
        }
        old.clone_from(new);
        if let Some(rest) = after.animation.rest_transforms.get(id) {
            permitted
                .animation
                .rest_transforms
                .insert(id.clone(), rest.clone());
        } else {
            permitted.animation.rest_transforms.remove(id);
        }
    }
    for id in clips.iter().copied() {
        if !before.animation.clips.contains_key(id) {
            return Err(invalid(format!("scope clip '{id}' does not exist")));
        }
        let bindings: Vec<_> = before
            .animation
            .players
            .values()
            .flat_map(|player| player.actions.values())
            .filter(|action| &action.clip == id)
            .collect();
        if bindings.is_empty()
            || bindings
                .iter()
                .any(|action| action.targets.iter().any(|id| !nodes.contains(id)))
        {
            return Err(invalid(
                "scope clips must be bound exclusively to the scoped nodes",
            ));
        }
        let new = after
            .animation
            .clips
            .get(id)
            .ok_or_else(|| invalid("scoped edits cannot delete clips"))?;
        permitted.animation.clips.insert(id.clone(), new.clone());
    }
    if &permitted != after {
        return Err(invalid(
            "edit changes data outside its scope; the entire batch was rejected",
        ));
    }
    Ok(())
}
