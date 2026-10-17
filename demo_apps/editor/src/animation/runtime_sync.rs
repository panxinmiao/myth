//! Stage animation-only edits without reopening assets or replacing the scene.
//! Prepare every affected runtime before installing any of them. Installation
//! retains geometry/material handles, skin buffers, logic, and scene identity.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use myth::animation::{AnimationAction, AnimationMixer, ClipBinding, Rig, TrackBinding};
use myth::prelude::{NodeHandle, Transform};
use myth_scene_io::{
    AnimationDocument, AnimationPlayerDocument, AnimationValues, LoadedScene, NodeId, Result,
    SceneDocument, SceneIoError,
};

/// An entirely prepared CPU animation update. No runtime has changed yet.
pub struct PreparedAnimationUpdate {
    scene_id: u32,
    nodes: BTreeMap<NodeId, NodeHandle>,
    animation: AnimationDocument,
    mixers: Vec<(NodeHandle, AnimationMixer)>,
    rest: Vec<(NodeHandle, Transform)>,
    authored: Vec<(NodeHandle, Transform)>,
}

/// Validate and build replacement players against existing node identities.
///
/// This deliberately accepts only animation changes. Skinning definitions and
/// neutral Morph weights retain the runtime contract already checked at load.
/// Clip keys, actions, names, player settings, and rest transforms may change.
pub fn prepare(
    before: &SceneDocument,
    after: &SceneDocument,
    loaded: &LoadedScene,
) -> Result<PreparedAnimationUpdate> {
    if !before.animation.sequences.is_empty() || !after.animation.sequences.is_empty() {
        return Err(SceneIoError::Unsupported(
            "Sequence bindings require rebuilding the isolated runtime after an animation edit"
                .into(),
        ));
    }
    if !same_non_animation(before, after)
        || before.animation.skeletons != after.animation.skeletons
        || before.animation.skins != after.animation.skins
        || before.animation.morph_weights != after.animation.morph_weights
    {
        return Err(SceneIoError::Unsupported(
            "This edit changes scene/assets, skinning, or neutral Morph data and requires a scene reload"
                .into(),
        ));
    }
    if loaded.bindings.animation != before.animation {
        return Err(SceneIoError::Invalid(
            "The animation runtime no longer matches the document being edited".into(),
        ));
    }
    after.validate()?;
    if loaded.bindings.nodes.len() != after.nodes.len()
        || loaded
            .bindings
            .nodes
            .values()
            .collect::<BTreeSet<_>>()
            .len()
            != after.nodes.len()
        || after.nodes.iter().any(|node| {
            loaded
                .bindings
                .nodes
                .get(&node.id)
                .is_none_or(|&handle| loaded.scene.node(handle).is_none())
        })
    {
        return Err(SceneIoError::Invalid(
            "Animation node bindings are missing or aliased; reload the scene".into(),
        ));
    }
    validate_morph_contract(&after.animation, loaded)?;
    let nodes = &loaded.bindings.nodes;
    let authored = after
        .nodes
        .iter()
        .map(|node| Ok((nodes[&node.id], node.transform.to_runtime()?)))
        .collect::<Result<_>>()?;
    let rest = after
        .animation
        .rest_transforms
        .iter()
        .map(|(id, transform)| Ok((nodes[id], transform.to_runtime()?)))
        .collect::<Result<_>>()?;
    let mixers = after
        .animation
        .players
        .iter()
        .map(|(id, player)| {
            build_mixer(player, &after.animation, nodes).map(|mixer| (nodes[id], mixer))
        })
        .collect::<Result<_>>()?;
    Ok(PreparedAnimationUpdate {
        scene_id: loaded.scene.id(),
        nodes: nodes.clone(),
        animation: after.animation.clone(),
        mixers,
        rest,
        authored,
    })
}

impl PreparedAnimationUpdate {
    /// Commit to the exact runtime used during preparation. The guard runs
    /// before any mutation; once it passes, installation is infallible and does
    /// not evaluate startup poses, animation events, or scene logic.
    pub fn install(self, loaded: &mut LoadedScene) -> Result<()> {
        if self.scene_id != loaded.scene.id()
            || self.nodes != loaded.bindings.nodes
            || self
                .nodes
                .values()
                .any(|&handle| loaded.scene.node(handle).is_none())
        {
            return Err(SceneIoError::Invalid(
                "The prepared animation update belongs to a different scene runtime".into(),
            ));
        }
        loaded.scene.animation_mixers.clear();
        for (node, mixer) in self.mixers {
            loaded.scene.animation_mixers.insert(node, mixer);
        }
        loaded.scene.rest_transforms.clear();
        for (node, transform) in self.rest {
            loaded.scene.rest_transforms.insert(node, transform);
        }
        for (node, authored) in self.authored {
            loaded.scene.edit_node_transform(node, |transform| {
                transform.position = authored.position;
                transform.rotation = authored.rotation;
                transform.scale = authored.scale;
            });
        }
        for (id, weights) in &self.animation.morph_weights {
            loaded
                .scene
                .set_morph_weights(self.nodes[id], weights.clone());
        }
        loaded.bindings.animation = self.animation;
        loaded.scene.prepare_render();
        Ok(())
    }
}

fn same_non_animation(before: &SceneDocument, after: &SceneDocument) -> bool {
    // Exhaustive destructuring makes a newly added document field require an
    // explicit decision here instead of silently permitting its loss.
    let SceneDocument {
        format,
        version,
        assets,
        nodes,
        roots,
        active_camera,
        settings,
        world_origin,
        animation: _,
        behaviors,
        world_markers,
        editor_metadata,
    } = before;
    *format == after.format
        && *version == after.version
        && *assets == after.assets
        && *nodes == after.nodes
        && *roots == after.roots
        && *active_camera == after.active_camera
        && *settings == after.settings
        && *world_origin == after.world_origin
        && *behaviors == after.behaviors
        && *world_markers == after.world_markers
        && *editor_metadata == after.editor_metadata
}

fn validate_morph_contract(animation: &AnimationDocument, loaded: &LoadedScene) -> Result<()> {
    for (id, weights) in &animation.morph_weights {
        let node = loaded.bindings.nodes[id];
        let meshes = if let Some(mesh) = loaded.scene.mesh(node) {
            vec![mesh]
        } else {
            loaded
                .scene
                .node(node)
                .into_iter()
                .flat_map(myth::scene::Node::children)
                .filter(|&&child| loaded.scene.split_primitive_tags.contains_key(child))
                .filter_map(|&child| loaded.scene.mesh(child))
                .collect()
        };
        if meshes.is_empty()
            || meshes.iter().any(|mesh| {
                loaded
                    .assets
                    .geometries
                    .get(mesh.geometry)
                    .is_none_or(|geometry| geometry.morph_target_count() as usize != weights.len())
            })
        {
            return Err(SceneIoError::Invalid(format!(
                "Morph target '{id}' no longer matches its loaded geometry"
            )));
        }
    }
    for player in animation.players.values() {
        for action in player.actions.values() {
            for (track, target) in animation.clips[&action.clip]
                .tracks
                .iter()
                .zip(&action.targets)
            {
                if let AnimationValues::MorphWeights(values) = &track.values
                    && values[0].len() != animation.morph_weights[target].len()
                {
                    return Err(SceneIoError::Invalid(format!(
                        "Morph key width does not match authored neutral weights for '{target}'"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn build_mixer(
    player: &AnimationPlayerDocument,
    animation: &AnimationDocument,
    nodes: &BTreeMap<NodeId, NodeHandle>,
) -> Result<AnimationMixer> {
    let mut mixer = AnimationMixer::new();
    mixer.enabled = player.enabled;
    mixer.time_scale = player.time_scale;
    let mut rig = Rig {
        bones: Vec::new(),
        bone_paths: Vec::new(),
    };
    let mut indices = BTreeMap::new();
    for (name, settings) in &player.actions {
        let mut clip = animation.clips[&settings.clip].to_runtime()?;
        // Actions have their own stable playback name, independent of a shared
        // clip's label. This mirrors the scene IO runtime binding contract.
        clip.name.clone_from(name);
        let mut bindings = Vec::with_capacity(settings.targets.len());
        for (track_index, id) in settings.targets.iter().enumerate() {
            let node = nodes[id];
            let bone_index = *indices.entry(node).or_insert_with(|| {
                let index = rig.bones.len();
                rig.bones.push(node);
                rig.bone_paths.push(vec![id.clone()]);
                index
            });
            bindings.push(TrackBinding {
                track_index,
                bone_index,
                target: clip.tracks[track_index].meta.target,
            });
        }
        let mut action = AnimationAction::new(Arc::new(clip));
        action.clip_binding = ClipBinding { bindings };
        action.enabled = false;
        action.paused = settings.paused;
        action.time = settings.start_time;
        action.time_scale = settings.time_scale;
        action.weight = settings.weight;
        action.loop_mode = settings.loop_mode.into();
        let handle = mixer.add_action(action);
        if settings.enabled {
            mixer.play(name);
            let control = mixer
                .get_control(handle)
                .expect("newly registered action")
                .set_time(settings.start_time)
                .set_time_scale(settings.time_scale)
                .set_weight(settings.weight)
                .set_loop_mode(settings.loop_mode.into());
            if settings.paused {
                control.pause();
            }
        }
    }
    mixer.set_rig(rig);
    Ok(mixer)
}
