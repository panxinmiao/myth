//! Editor-only selection boundaries and inherited authoring locks.
//!
//! These markers never change runtime hierarchy or playback. Transactions compare
//! authored data against the previous policy, so deleting metadata cannot unlock
//! a node as a side effect of a generic document edit.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use myth::scene_io::{
    AnimationProperty, AssetDocument, BehaviorDocument, BehaviorOwner, MaterialDocument, Result,
    SceneDocument, SceneIoError,
};
use serde::{Deserialize, Serialize};

pub const METADATA_KEY: &str = "myth.node_policy.v1";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NodePolicy {
    pub select_as_unit: bool,
    pub locked: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PolicyIndex {
    flags: BTreeMap<String, NodePolicy>,
    parents: BTreeMap<String, String>,
    nodes: BTreeSet<String>,
    locks: BTreeMap<String, String>,
    transform_locks: BTreeMap<String, String>,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Node editing policy: {message}"))
}

fn read_flags(document: &SceneDocument) -> Result<BTreeMap<String, NodePolicy>> {
    document.editor_metadata.get(METADATA_KEY).map_or_else(
        || Ok(BTreeMap::new()),
        |value| serde_json::from_value(value.clone()).map_err(invalid),
    )
}

fn write_flags(
    document: &mut SceneDocument,
    mut flags: BTreeMap<String, NodePolicy>,
) -> Result<()> {
    flags.retain(|_, flags| *flags != NodePolicy::default());
    if flags.is_empty() {
        document.editor_metadata.remove(METADATA_KEY);
    } else {
        document
            .editor_metadata
            .insert(METADATA_KEY.into(), serde_json::to_value(flags)?);
    }
    Ok(())
}

impl PolicyIndex {
    pub fn new(document: &SceneDocument) -> Result<Self> {
        let mut index = Self {
            flags: read_flags(document)?,
            ..Self::default()
        };
        let mut children = BTreeMap::new();
        for node in &document.nodes {
            if !index.nodes.insert(node.id.clone()) {
                return Err(invalid(format!("duplicate node '{}'", node.id)));
            }
            children.insert(node.id.as_str(), &node.children);
            for child in &node.children {
                if index
                    .parents
                    .insert(child.clone(), node.id.clone())
                    .is_some()
                {
                    return Err(invalid(format!("multiple parents for '{child}'")));
                }
            }
        }
        if let Some(id) = index.flags.keys().find(|id| !index.nodes.contains(*id)) {
            return Err(invalid(format!("metadata references missing node '{id}'")));
        }
        let mut pending: VecDeque<&str> = document.roots.iter().map(String::as_str).collect();
        let mut ordered = Vec::with_capacity(document.nodes.len());
        let mut visited = BTreeSet::new();
        while let Some(id) = pending.pop_front() {
            let Some(child_ids) = children.get(id) else {
                return Err(invalid(format!("missing node '{id}'")));
            };
            if !visited.insert(id) {
                return Err(invalid("duplicate root or hierarchy cycle"));
            }
            let source = index
                .parents
                .get(id)
                .and_then(|parent| index.locks.get(parent))
                .cloned()
                .or_else(|| index.flags(id).locked.then(|| id.to_owned()));
            if let Some(source) = source {
                index.locks.insert(id.to_owned(), source.clone());
                index.transform_locks.insert(id.to_owned(), source);
            }
            ordered.push(id);
            pending.extend(child_ids.iter().map(String::as_str));
        }
        if visited.len() != index.nodes.len() {
            return Err(invalid("hierarchy contains unreachable nodes"));
        }
        for id in ordered.into_iter().rev() {
            if let Some(source) = index.transform_locks.get(id).cloned()
                && let Some(parent) = index.parents.get(id)
            {
                index
                    .transform_locks
                    .entry(parent.clone())
                    .or_insert(source);
            }
        }
        Ok(index)
    }

    #[must_use]
    pub fn flags(&self, id: &str) -> NodePolicy {
        self.flags.get(id).copied().unwrap_or_default()
    }

    #[must_use]
    pub fn is_descendant_or_self(&self, node: &str, ancestor: &str) -> bool {
        let mut current = Some(node);
        while let Some(id) = current {
            if id == ancestor {
                return self.nodes.contains(id);
            }
            current = self.parents.get(id).map(String::as_str);
        }
        false
    }

    /// The outermost closed group wins. An entered scope opens that group and
    /// all boundaries above it; clicking outside the scope starts from the scene.
    #[must_use]
    pub fn selection_target(&self, id: &str, scope: Option<&str>) -> String {
        let scope = scope.filter(|scope| self.is_descendant_or_self(id, scope));
        let mut target = id;
        let mut current = Some(id);
        while let Some(node) = current {
            if Some(node) == scope {
                break;
            }
            if self.flags(node).select_as_unit {
                target = node;
            }
            current = self.parents.get(node).map(String::as_str);
        }
        target.to_owned()
    }

    #[must_use]
    pub fn parent_group(&self, id: &str) -> Option<&str> {
        let mut current = self.parents.get(id).map(String::as_str);
        while let Some(node) = current {
            if self.flags(node).select_as_unit {
                return Some(node);
            }
            current = self.parents.get(node).map(String::as_str);
        }
        None
    }

    #[must_use]
    pub fn group_path(&self, scope: Option<&str>) -> Vec<String> {
        let mut path = Vec::new();
        let mut current = scope;
        while let Some(node) = current {
            if self.flags(node).select_as_unit {
                path.push(node.to_owned());
            }
            current = self.parents.get(node).map(String::as_str);
        }
        path.reverse();
        path
    }

    #[must_use]
    pub fn lock_source(&self, id: &str) -> Option<&str> {
        self.locks.get(id).map(String::as_str)
    }

    /// Ancestors cannot move or hide a locked descendant indirectly.
    #[must_use]
    pub fn transform_lock_source(&self, id: &str) -> Option<&str> {
        self.transform_locks.get(id).map(String::as_str)
    }

    pub fn require_own_lock_edit(&self, id: &str) -> Result<()> {
        if !self.nodes.contains(id) {
            return Err(invalid(format!("missing node '{id}'")));
        }
        if let Some(parent) = self.parents.get(id)
            && let Some(source) = self.lock_source(parent)
        {
            return Err(invalid(format!(
                "'{id}' inherits the editing lock on '{source}'"
            )));
        }
        Ok(())
    }
}

/// Internal document construction helper. User edits use the session command.
pub fn set_select_as_unit(document: &mut SceneDocument, id: &str, value: bool) -> Result<()> {
    set_flag(document, id, |flags| flags.select_as_unit = value)
}

/// Internal document construction helper; it does not authorize a transaction.
pub fn set_locked(document: &mut SceneDocument, id: &str, value: bool) -> Result<()> {
    set_flag(document, id, |flags| flags.locked = value)
}

fn set_flag(
    document: &mut SceneDocument,
    id: &str,
    edit: impl FnOnce(&mut NodePolicy),
) -> Result<()> {
    if !document.nodes.iter().any(|node| node.id == id) {
        return Err(invalid(format!("missing node '{id}'")));
    }
    let mut flags = read_flags(document)?;
    edit(flags.entry(id.to_owned()).or_default());
    write_flags(document, flags)
}

pub fn prune_missing_nodes(document: &mut SceneDocument) -> Result<()> {
    let mut flags = read_flags(document)?;
    let nodes: BTreeSet<_> = document.nodes.iter().map(|node| node.id.as_str()).collect();
    flags.retain(|id, _| nodes.contains(id.as_str()));
    write_flags(document, flags)
}

pub fn copy_flags(document: &mut SceneDocument, mapping: &BTreeMap<String, String>) -> Result<()> {
    let mut flags = read_flags(document)?;
    for (original, copy) in mapping {
        if let Some(policy) = flags.get(original).copied() {
            flags.insert(copy.clone(), policy);
        }
    }
    write_flags(document, flags)
}

fn material_dependencies(material: &MaterialDocument, assets: &mut BTreeSet<String>) {
    let slots = match material {
        MaterialDocument::Physical(value) => {
            assets.extend(value.sss_profile.iter().cloned());
            Some(&value.data.textures)
        }
        MaterialDocument::Phong(value) => Some(&value.textures),
        MaterialDocument::Unlit(value) => Some(&value.textures),
        MaterialDocument::Custom(value) => {
            assets.extend(value.texture_assets.iter().cloned());
            None
        }
        MaterialDocument::Gltf { overrides, .. } => {
            if let Some(value) = overrides {
                material_dependencies(value, assets);
            }
            None
        }
    };
    if let Some(slots) = slots {
        assets.extend(slots.values().filter_map(|slot| slot.asset.clone()));
    }
}

fn behavior_touches(
    behavior: &BehaviorDocument,
    nodes: &BTreeSet<String>,
    assets: &BTreeSet<String>,
) -> bool {
    matches!(&behavior.owner, BehaviorOwner::Node(id) if nodes.contains(id))
        || behavior.node_refs.values().any(|id| nodes.contains(id))
        || behavior
            .asset_refs
            .values()
            .any(|reference| assets.contains(&reference.asset))
}

fn expand_asset_dependencies(
    document: &SceneDocument,
    candidate: &SceneDocument,
    transforms: &BTreeSet<String>,
    assets: &mut BTreeSet<String>,
) -> BTreeSet<String> {
    let mut behaviors = BTreeSet::new();
    loop {
        let previous = (assets.len(), behaviors.len());
        for id in assets.clone() {
            if let Some(AssetDocument::Material(material)) = document.assets.get(&id) {
                material_dependencies(material, assets);
            }
        }
        for behavior in document.behaviors.iter().chain(&candidate.behaviors) {
            if behavior_touches(behavior, transforms, assets) {
                behaviors.insert(behavior.id.clone());
                assets.extend(
                    behavior
                        .asset_refs
                        .values()
                        .map(|reference| reference.asset.clone()),
                );
            }
        }
        if previous == (assets.len(), behaviors.len()) {
            return behaviors;
        }
    }
}

/// Asset recipes whose explicit editor reload would affect a locked node, even
/// when the recipe's URI stays unchanged. This does not lock files on disk.
pub fn protected_asset_ids(document: &SceneDocument) -> Result<BTreeSet<String>> {
    let policy = PolicyIndex::new(document)?;
    let mut assets = BTreeSet::new();
    if policy.locks.is_empty() {
        return Ok(assets);
    }
    let mut transforms: BTreeSet<String> = policy.transform_locks.keys().cloned().collect();
    for node in &document.nodes {
        if policy.lock_source(&node.id).is_none() {
            continue;
        }
        if let Some(mesh) = &node.mesh {
            assets.insert(mesh.geometry.clone());
            assets.insert(mesh.material.clone());
        }
        if let Some(gaussian) = &node.gaussian {
            assets.insert(gaussian.asset.clone());
        }
        if let Some(skin) = document.animation.skins.get(&node.id)
            && let Some(skeleton) = document.animation.skeletons.get(&skin.skeleton)
        {
            for bone in &skeleton.bones {
                let mut current = Some(bone.as_str());
                while let Some(id) = current {
                    transforms.insert(id.to_owned());
                    current = policy.parents.get(id).map(String::as_str);
                }
            }
        }
    }
    expand_asset_dependencies(document, document, &transforms, &mut assets);
    Ok(assets)
}

/// Protect old locks, including a lock whose metadata or node was deleted in the
/// candidate. `unlock` is granted only by the dedicated, single-purpose command.
pub(super) fn validate_edit(
    before: &SceneDocument,
    after: &SceneDocument,
    unlock: Option<&str>,
) -> Result<()> {
    let policy = PolicyIndex::new(before)?;
    let next = PolicyIndex::new(after)?;
    if policy.locks.is_empty() {
        return Ok(());
    }
    let denied =
        |detail: &str| invalid(format!("{detail}; unlock the affected node before editing"));
    for (id, flags) in &policy.flags {
        if flags.locked && !next.flags(id).locked && unlock != Some(id.as_str()) {
            return Err(denied(&format!(
                "editing lock on '{id}' cannot be removed by a document edit"
            )));
        }
    }
    let old_nodes: BTreeMap<_, _> = before.nodes.iter().map(|node| (&node.id, node)).collect();
    let new_nodes: BTreeMap<_, _> = after.nodes.iter().map(|node| (&node.id, node)).collect();
    let locked: BTreeSet<String> = policy.locks.keys().cloned().collect();
    let mut transforms: BTreeSet<String> = policy.transform_locks.keys().cloned().collect();
    let mut required_assets = BTreeSet::new();
    for id in &locked {
        if old_nodes.get(id) != new_nodes.get(id) || policy.parents.get(id) != next.parents.get(id)
        {
            return Err(denied(&format!(
                "node '{id}' is locked by '{}'",
                policy.lock_source(id).expect("protected node has a lock")
            )));
        }
        let mut old_flags = policy.flags(id);
        if unlock == Some(id.as_str()) {
            old_flags.locked = next.flags(id).locked;
        }
        if old_flags != next.flags(id) {
            return Err(denied(&format!("node '{id}' has locked editor flags")));
        }
        let node = old_nodes[id];
        if let Some(mesh) = &node.mesh {
            required_assets.insert(mesh.geometry.clone());
            required_assets.insert(mesh.material.clone());
        }
        if let Some(gaussian) = &node.gaussian {
            required_assets.insert(gaussian.asset.clone());
        }
    }
    let animation = &before.animation;
    let next_animation = &after.animation;
    let skin_skeletons: BTreeSet<String> = animation
        .skins
        .iter()
        .filter(|(node, _)| locked.contains(*node))
        .map(|(_, skin)| skin.skeleton.clone())
        .collect();
    let mut skeletons = skin_skeletons.clone();
    for (id, skeleton) in &animation.skeletons {
        if skeleton.bones.iter().any(|bone| locked.contains(bone)) {
            skeletons.insert(id.clone());
        }
    }
    for id in &skeletons {
        if animation.skeletons.get(id) != next_animation.skeletons.get(id) {
            return Err(denied(&format!("skeleton '{id}' affects a locked node")));
        }
        // A locked mesh depends on every joint deforming its skin. Locking a
        // single joint protects that joint's hierarchy, not its sibling joints.
        if skin_skeletons.contains(id)
            && let Some(skeleton) = animation.skeletons.get(id)
        {
            for bone in &skeleton.bones {
                let mut current = Some(bone.as_str());
                while let Some(node) = current {
                    transforms.insert(node.to_owned());
                    current = policy.parents.get(node).map(String::as_str);
                }
            }
        }
    }
    for id in &transforms {
        let Some(old) = old_nodes.get(id) else {
            continue;
        };
        let Some(new) = new_nodes.get(id) else {
            return Err(denied(&format!("node '{id}' affects a locked node")));
        };
        if old.transform != new.transform
            || old.visible != new.visible
            || policy.parents.get(id) != next.parents.get(id)
        {
            return Err(denied(&format!(
                "transform or visibility of '{id}' affects a locked node"
            )));
        }
        if animation.rest_transforms.get(id) != next_animation.rest_transforms.get(id) {
            return Err(denied(&format!(
                "rest transform of '{id}' affects a locked node"
            )));
        }
    }
    for id in &locked {
        if animation.skins.get(id) != next_animation.skins.get(id)
            || animation.morph_weights.get(id) != next_animation.morph_weights.get(id)
        {
            return Err(denied(&format!("skin or morph data of '{id}' is locked")));
        }
    }
    // Follow asset dependencies and behavior bindings until the closure stops
    // growing. Behaviors can share an asset without naming the locked mesh.
    let behavior_ids = expand_asset_dependencies(before, after, &transforms, &mut required_assets);
    for id in required_assets {
        if before.assets.get(&id) != after.assets.get(&id) {
            return Err(denied(&format!(
                "shared asset '{id}' is used by a locked node"
            )));
        }
    }
    if before
        .behaviors
        .iter()
        .filter(|behavior| behavior_ids.contains(&behavior.id))
        .collect::<Vec<_>>()
        != after
            .behaviors
            .iter()
            .filter(|behavior| behavior_ids.contains(&behavior.id))
            .collect::<Vec<_>>()
    {
        return Err(denied("behavior bindings affect a locked node"));
    }
    validate_animation(before, after, &locked, &transforms)
}

fn validate_animation(
    before: &SceneDocument,
    after: &SceneDocument,
    locked: &BTreeSet<String>,
    transforms: &BTreeSet<String>,
) -> Result<()> {
    let old = &before.animation;
    let new = &after.animation;
    let denied = || invalid("animation affects a locked node; unlock it before editing");
    let mut affected = BTreeSet::new();
    let mut clips = BTreeSet::new();
    for animation in [old, new] {
        for (id, player) in &animation.players {
            if locked.contains(id) && old.players.get(id) != new.players.get(id) {
                return Err(denied());
            }
            for (name, action) in &player.actions {
                let affects_target = animation.clips.get(&action.clip).is_some_and(|clip| {
                    action
                        .targets
                        .iter()
                        .zip(&clip.tracks)
                        .any(|(target, track)| {
                            locked.contains(target)
                                || (track.property != AnimationProperty::Weights
                                    && transforms.contains(target))
                        })
                });
                if locked.contains(id) || affects_target {
                    affected.insert((id.clone(), name.clone()));
                    clips.insert(action.clip.clone());
                }
            }
        }
    }
    for (id, name) in &affected {
        let old_player = old.players.get(id);
        let new_player = new.players.get(id);
        if old_player.map(|player| (player.enabled, player.time_scale))
            != new_player.map(|player| (player.enabled, player.time_scale))
            || old_player.and_then(|player| player.actions.get(name))
                != new_player.and_then(|player| player.actions.get(name))
        {
            return Err(denied());
        }
    }
    for id in clips {
        if old.clips.get(&id) != new.clips.get(&id) {
            return Err(denied());
        }
    }
    let mut affected_sequences = BTreeSet::new();
    for (id, sequence) in old.sequences.iter().chain(&new.sequences) {
        if sequence.tracks.iter().any(|track| {
            track
                .sections
                .iter()
                .any(|section| affected.contains(&(track.player.clone(), section.action.clone())))
        }) {
            affected_sequences.insert(id.clone());
        }
    }
    for id in &affected_sequences {
        let (Some(old_sequence), Some(new_sequence)) =
            (old.sequences.get(id), new.sequences.get(id))
        else {
            return Err(denied());
        };
        #[expect(
            clippy::float_cmp,
            reason = "Editing locks reject any authored duration change; no numeric tolerance applies."
        )]
        if old_sequence.duration != new_sequence.duration
            || old_sequence.looping != new_sequence.looping
        {
            return Err(denied());
        }
        let sections = |sequence: &myth::scene_io::AnimationSequenceDocument| {
            sequence
                .tracks
                .iter()
                .filter_map(|track| {
                    let sections: Vec<_> = track
                        .sections
                        .iter()
                        .filter(|section| {
                            affected.contains(&(track.player.clone(), section.action.clone()))
                        })
                        .cloned()
                        .collect();
                    (!sections.is_empty())
                        .then(|| (track.id.clone(), track.player.clone(), sections))
                })
                .collect::<Vec<_>>()
        };
        if sections(old_sequence) != sections(new_sequence) {
            return Err(denied());
        }
    }
    if old.active_sequence != new.active_sequence
        && old
            .active_sequence
            .iter()
            .chain(&new.active_sequence)
            .any(|id| affected_sequences.contains(id))
    {
        return Err(denied());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
