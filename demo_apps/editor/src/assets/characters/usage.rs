//! Known-rig character creation and rest-relative motion binding.
//!
//! Only catalog characters created by this module are eligible. Bone names are
//! used once against the verified sources; persistent scene node IDs remain the
//! authority afterward. This is not a general humanoid or IK retargeter.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use glam::{Quat, Vec3};
use myth::assets::{AssetServer, GltfLoader, Prefab};
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation, AnimationLoopMode,
    AnimationProperty, AnimationValues, LoadedScene, NodeId, Result, SceneDocument, SceneIoError,
    TransformDocument,
};
use serde::{Deserialize, Serialize};

use crate::scene::{session::EditorSession, workflow};

const INSTANCES_KEY: &str = "editor.character_instances.v1";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct InstanceRecord {
    character_id: String,
    joints: BTreeMap<String, NodeId>,
    armature: NodeId,
    #[serde(default)]
    motions: BTreeMap<String, MotionOrigin>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct MotionOrigin {
    motion_id: String,
    source_revision: String,
    root_motion: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct CharacterAction {
    pub action: String,
    pub clip_id: String,
    pub motion_id: Option<String>,
    pub source_revision: Option<String>,
    pub root_motion: Option<bool>,
    pub enabled: bool,
    pub loop_mode: AnimationLoopMode,
    pub time_scale: f32,
}

/// Stable identities returned to the UI and Agent after an atomic edit.
#[derive(Clone, Debug, Serialize)]
pub struct CharacterInstance {
    pub character_id: String,
    pub root_id: NodeId,
    pub player: Option<NodeId>,
    pub action: Option<String>,
    pub clip_id: Option<String>,
    pub actions: Vec<CharacterAction>,
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Character library: {message}"))
}

async fn load_prefab(path: &Path) -> Result<std::sync::Arc<Prefab>> {
    GltfLoader::load_async(
        path.to_string_lossy().replace('\\', "/"),
        AssetServer::new(),
    )
    .await
    .map_err(invalid)
}

async fn character_path(id: &str) -> Result<std::path::PathBuf> {
    let id = id.to_owned();
    tokio::task::spawn_blocking(move || super::resolve_character(&id))
        .await
        .map_err(|_| invalid("character content verification stopped"))?
}

fn records(document: &SceneDocument) -> Result<BTreeMap<NodeId, InstanceRecord>> {
    document.editor_metadata.get(INSTANCES_KEY).map_or_else(
        || Ok(BTreeMap::new()),
        |value| serde_json::from_value(value.clone()).map_err(invalid),
    )
}

fn store_records(
    document: &mut SceneDocument,
    records: BTreeMap<NodeId, InstanceRecord>,
) -> Result<()> {
    document
        .editor_metadata
        .insert(INSTANCES_KEY.into(), serde_json::to_value(records)?);
    Ok(())
}

fn subtree(document: &SceneDocument, root: &str) -> Result<BTreeSet<NodeId>> {
    let nodes: BTreeMap<_, _> = document.nodes.iter().map(|node| (&node.id, node)).collect();
    let mut found = BTreeSet::new();
    let mut pending = vec![root.to_owned()];
    while let Some(id) = pending.pop() {
        if !found.insert(id.clone()) {
            return Err(invalid("character hierarchy contains a repeated node"));
        }
        let node = nodes
            .get(&id)
            .ok_or_else(|| invalid(format!("character node '{id}' is missing")))?;
        pending.extend(node.children.iter().cloned());
    }
    Ok(found)
}

fn instance_for_target(document: &SceneDocument, target: &str) -> Result<(NodeId, InstanceRecord)> {
    let mut found = None;
    for (root, record) in records(document)? {
        // Deleting a character may leave historical editor metadata. Ignore it.
        if !document.nodes.iter().any(|node| node.id == root) {
            continue;
        }
        if subtree(document, &root)?.contains(target) {
            if found.is_some() {
                return Err(invalid("target belongs to overlapping character instances"));
            }
            found = Some((root, record));
        }
    }
    found.ok_or_else(|| {
        invalid("Select a character created from the Character Library. Arbitrary named skeletons are not supported.")
    })
}

/// Read registered characters without guessing identity from node display names.
pub fn scene_characters(document: &SceneDocument) -> Result<Vec<CharacterInstance>> {
    Ok(records(document)?
        .into_iter()
        .filter(|(root, _)| document.nodes.iter().any(|node| &node.id == root))
        .map(|(root, record)| CharacterInstance {
            actions: scene_actions(document, &root, &record),
            character_id: record.character_id,
            player: document
                .animation
                .players
                .contains_key(&root)
                .then(|| root.clone()),
            root_id: root,
            action: None,
            clip_id: None,
        })
        .collect())
}

/// Remove a complete registered actor and its owned animation/skin state.
/// Remaining external node, behavior, skin and Shot references block removal.
/// Assets remain available to other instances and Undo snapshots.
pub fn remove_character(document: &SceneDocument, root: &str) -> Result<SceneDocument> {
    document.validate()?;
    let mut all = records(document)?;
    if !all.contains_key(root) {
        return Err(invalid(
            "only a complete registered character root can be removed",
        ));
    }
    let removed = subtree(document, root)?;
    let previs = crate::previs::document::read(document).map_err(invalid)?;
    if let Some(shot) = previs.shots.iter().find(|shot| {
        removed.contains(&shot.camera)
            || shot
                .actions
                .iter()
                .any(|action| removed.contains(&action.player))
    }) {
        return Err(invalid(format!(
            "Shot '{}' references this character; update its camera/action bindings first",
            shot.name
        )));
    }
    let mut candidate = document.clone();
    let owned_clips: BTreeSet<_> = candidate
        .animation
        .players
        .iter()
        .filter(|(owner, _)| removed.contains(*owner))
        .flat_map(|(_, player)| player.actions.values().map(|action| action.clip.clone()))
        .collect();
    candidate
        .animation
        .players
        .retain(|owner, _| !removed.contains(owner));
    let retained_clips: BTreeSet<_> = candidate
        .animation
        .players
        .values()
        .flat_map(|player| player.actions.values().map(|action| action.clip.clone()))
        .collect();
    candidate
        .animation
        .clips
        .retain(|id, _| !owned_clips.contains(id) || retained_clips.contains(id));
    candidate
        .animation
        .skins
        .retain(|node, _| !removed.contains(node));
    let retained_skeletons: BTreeSet<_> = candidate
        .animation
        .skins
        .values()
        .map(|skin| skin.skeleton.clone())
        .collect();
    candidate.animation.skeletons.retain(|id, skeleton| {
        retained_skeletons.contains(id) || !skeleton.bones.iter().all(|bone| removed.contains(bone))
    });
    candidate
        .animation
        .rest_transforms
        .retain(|node, _| !removed.contains(node));
    candidate
        .animation
        .morph_weights
        .retain(|node, _| !removed.contains(node));
    candidate.behaviors.retain(|behavior| {
        !matches!(&behavior.owner,
        myth_scene_io::BehaviorOwner::Node(node) if removed.contains(node))
    });
    candidate.nodes.retain(|node| !removed.contains(&node.id));
    candidate.roots.retain(|node| !removed.contains(node));
    for node in &mut candidate.nodes {
        node.children.retain(|child| !removed.contains(child));
    }
    if candidate
        .active_camera
        .as_ref()
        .is_some_and(|camera| removed.contains(camera))
    {
        candidate.active_camera = None;
    }
    all.retain(|node, _| !removed.contains(node));
    store_records(&mut candidate, all)?;
    candidate.validate()?;
    Ok(candidate)
}

fn scene_actions(
    document: &SceneDocument,
    root: &str,
    record: &InstanceRecord,
) -> Vec<CharacterAction> {
    document
        .animation
        .players
        .get(root)
        .into_iter()
        .flat_map(|player| &player.actions)
        .map(|(name, action)| {
            let origin = record.motions.get(&action.clip);
            CharacterAction {
                action: name.clone(),
                clip_id: action.clip.clone(),
                motion_id: origin.map(|origin| origin.motion_id.clone()),
                source_revision: origin.map(|origin| origin.source_revision.clone()),
                root_motion: origin.map(|origin| origin.root_motion),
                enabled: action.enabled,
                loop_mode: action.loop_mode,
                time_scale: action.time_scale,
            }
        })
        .collect()
}

struct RigProfile {
    joints: BTreeMap<String, usize>,
    parents: BTreeMap<String, Option<String>>,
    armature: usize,
}

fn profile(prefab: &Prefab) -> Result<RigProfile> {
    if prefab.skeletons.len() != 1 || prefab.skeletons[0].bone_indices.len() != 65 {
        return Err(invalid(
            "source does not match the verified 65-joint character profile",
        ));
    }
    let skin = &prefab.skeletons[0];
    if skin.inverse_bind_matrices.len() != skin.bone_indices.len()
        || skin.root_bone_index >= skin.bone_indices.len()
    {
        return Err(invalid("invalid source skin definition"));
    }
    let mut parents = vec![None; prefab.nodes.len()];
    for (index, node) in prefab.nodes.iter().enumerate() {
        for &child in &node.children_indices {
            let parent = parents
                .get_mut(child)
                .ok_or_else(|| invalid("invalid source child"))?;
            if parent.replace(index).is_some() {
                return Err(invalid("source node has multiple parents"));
            }
        }
    }
    let mut joints = BTreeMap::new();
    for &index in &skin.bone_indices {
        let node = prefab
            .nodes
            .get(index)
            .ok_or_else(|| invalid("invalid source joint"))?;
        let name = node
            .name
            .as_deref()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| invalid("source joint has no stable profile name"))?;
        if joints.insert(name.to_owned(), index).is_some() {
            return Err(invalid("duplicate source joint names"));
        }
        TransformDocument::from_runtime(&node.transform)?.to_runtime()?;
    }
    let joint_indices: BTreeSet<_> = skin.bone_indices.iter().copied().collect();
    let mut joint_parents = BTreeMap::new();
    for (name, &index) in &joints {
        let parent = parents[index];
        let bone_parent = match parent {
            Some(parent) if joint_indices.contains(&parent) => prefab.nodes[parent].name.clone(),
            _ => None,
        };
        // The audited format has one Armature parent and direct joint edges.
        if bone_parent.is_none()
            && (index != skin.bone_indices[skin.root_bone_index]
                || parent
                    .is_none_or(|parent| prefab.nodes[parent].name.as_deref() != Some("Armature")))
        {
            return Err(invalid(
                "source joint hierarchy differs from the known Armature profile",
            ));
        }
        joint_parents.insert(name.clone(), bone_parent);
    }
    let armature = parents[skin.bone_indices[skin.root_bone_index]]
        .ok_or_else(|| invalid("missing Armature parent"))?;
    if parents[armature].is_some() || prefab.root_indices != vec![armature] {
        return Err(invalid(
            "source Armature placement hierarchy differs from the known profile",
        ));
    }
    Ok(RigProfile {
        joints,
        parents: joint_parents,
        armature,
    })
}

fn transform_matches(a: &TransformDocument, b: &TransformDocument) -> bool {
    let near = |a: &[f32; 3], b: &[f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 0.00005);
    near(&a.translation, &b.translation)
        && near(&a.scale, &b.scale)
        && Quat::from_array(a.rotation)
            .dot(Quat::from_array(b.rotation))
            .abs()
            >= 0.99999
}

fn validate_instance(
    document: &SceneDocument,
    root: &str,
    record: &InstanceRecord,
    target: &Prefab,
    target_profile: &RigProfile,
) -> Result<()> {
    let descendants = subtree(document, root)?;
    if record.joints.keys().ne(target_profile.joints.keys())
        || record.joints.values().collect::<BTreeSet<_>>().len() != record.joints.len()
        || record.joints.values().any(|id| !descendants.contains(id))
    {
        return Err(invalid(
            "character joint identities no longer match the catalog profile",
        ));
    }
    let nodes: BTreeMap<_, _> = document.nodes.iter().map(|node| (&node.id, node)).collect();
    let parent_of: BTreeMap<_, _> = document
        .nodes
        .iter()
        .flat_map(|node| node.children.iter().map(move |child| (child, &node.id)))
        .collect();
    let armature = nodes
        .get(&record.armature)
        .ok_or_else(|| invalid("character Armature is missing"))?;
    let armature_rest = document
        .animation
        .rest_transforms
        .get(&record.armature)
        .unwrap_or(&armature.transform);
    if parent_of
        .get(&record.armature)
        .is_none_or(|parent| parent.as_str() != root)
        || !transform_matches(
            armature_rest,
            &TransformDocument::from_runtime(&target.nodes[target_profile.armature].transform)?,
        )
    {
        return Err(invalid(
            "character Armature hierarchy or rest transform was edited; use the outer character node for placement",
        ));
    }
    for (name, &source_index) in &target_profile.joints {
        let id = &record.joints[name];
        let node = nodes[id];
        let rest = document
            .animation
            .rest_transforms
            .get(id)
            .unwrap_or(&node.transform);
        let source_rest = TransformDocument::from_runtime(&target.nodes[source_index].transform)?;
        if !transform_matches(rest, &source_rest) {
            return Err(invalid(format!(
                "joint '{name}' bind/rest pose has been edited; restore it before applying a library motion"
            )));
        }
        let expected_parent = target_profile.parents[name]
            .as_ref()
            .map(|name| &record.joints[name]);
        if let Some(expected) = expected_parent {
            if parent_of.get(id).copied() != Some(expected) {
                return Err(invalid(format!("joint '{name}' hierarchy has been edited")));
            }
        } else if parent_of.get(id).copied() != Some(&record.armature) {
            return Err(invalid("character skeleton root left its Armature parent"));
        }
    }
    let source_skin = &target.skeletons[0];
    let expected_bones: Vec<_> = source_skin
        .bone_indices
        .iter()
        .map(|index| {
            record.joints[target.nodes[*index]
                .name
                .as_ref()
                .expect("validated named joint")]
            .clone()
        })
        .collect();
    let skins: BTreeSet<_> = document
        .animation
        .skins
        .iter()
        .filter(|(node, _)| descendants.contains(*node))
        .map(|(_, skin)| &skin.skeleton)
        .collect();
    if skins.len() != 1 {
        return Err(invalid("character no longer has exactly one verified skin"));
    }
    let skin = document
        .animation
        .skeletons
        .get(*skins.first().expect("one skin"))
        .ok_or_else(|| invalid("character skin is missing"))?;
    if skin.bones != expected_bones
        || skin.root_bone_index != source_skin.root_bone_index
        || skin.inverse_bind_matrices.len() != source_skin.inverse_bind_matrices.len()
        || skin
            .inverse_bind_matrices
            .iter()
            .zip(&source_skin.inverse_bind_matrices)
            .any(|(a, b)| {
                a.iter()
                    .zip(glam::Mat4::from(*b).to_cols_array())
                    .any(|(a, b)| (a - b).abs() > 0.00005)
            })
    {
        return Err(invalid(
            "character skin or inverse-bind matrices no longer match the catalog",
        ));
    }
    Ok(())
}

/// Convert only the chosen clip. Rotation deltas are applied in local rest
/// space; bone translations retain the target proportions. This intentionally
/// does not solve hand/foot contacts or extract locomotion onto the actor root.
fn bind_clip(
    source: &Prefab,
    source_index: usize,
    target: &Prefab,
    record: &InstanceRecord,
) -> Result<(AnimationClipDocument, Vec<NodeId>)> {
    let source_profile = profile(source)?;
    let target_profile = profile(target)?;
    if source_profile.parents != target_profile.parents {
        return Err(invalid("motion and character joint topology differ"));
    }
    let source_clip = source
        .animations
        .get(source_index)
        .ok_or_else(|| invalid("motion clip index is missing"))?;
    let source_targets = source
        .animation_target_nodes
        .get(source_index)
        .filter(|targets| targets.len() == source_clip.tracks.len())
        .ok_or_else(|| invalid("motion lost its source node bindings"))?;
    let source_names: BTreeMap<_, _> = source_profile
        .joints
        .iter()
        .map(|(name, index)| (*index, name))
        .collect();
    let mut clip = AnimationClipDocument::from_runtime(source_clip)?;
    let mut targets = Vec::with_capacity(clip.tracks.len());
    let mut properties = BTreeSet::new();
    for (track, &index) in clip.tracks.iter_mut().zip(source_targets) {
        let name = source_names
            .get(&index)
            .ok_or_else(|| invalid("motion animates a non-joint node"))?;
        let target_index = target_profile.joints[*name];
        let source_rest = &source.nodes[index].transform;
        let target_rest = &target.nodes[target_index].transform;
        if !properties.insert(((*name).clone(), track.property)) {
            return Err(invalid("motion contains duplicate joint channels"));
        }
        let rotation_delta = target_rest.rotation * source_rest.rotation.inverse();
        let source_scale = source_rest.scale;
        if source_scale.abs().min_element() <= 0.000_001 {
            return Err(invalid("motion source has a singular rest scale"));
        }
        let scale_ratio = target_rest.scale / source_scale;
        let cubic = track.interpolation == AnimationInterpolation::CubicSpline;
        match (&track.property, &mut track.values) {
            (AnimationProperty::Translation, AnimationValues::Vector3(values)) => {
                for (index, value) in values.iter_mut().enumerate() {
                    if !cubic || index % 3 == 1 {
                        *value = (target_rest.position + Vec3::from_array(*value)
                            - source_rest.position)
                            .to_array();
                    }
                }
            }
            (AnimationProperty::Rotation, AnimationValues::Quaternion(values)) => {
                for (index, value) in values.iter_mut().enumerate() {
                    let value_rot = rotation_delta * Quat::from_array(*value);
                    *value = if !cubic || index % 3 == 1 {
                        value_rot.normalize().to_array()
                    } else {
                        value_rot.to_array()
                    };
                }
            }
            (AnimationProperty::Scale, AnimationValues::Vector3(values)) => {
                for value in values {
                    *value = (Vec3::from_array(*value) * scale_ratio).to_array();
                }
            }
            _ => {
                return Err(invalid(
                    "the verified character profile accepts only TRS motion tracks",
                ));
            }
        }
        targets.push(record.joints[*name].clone());
    }
    if properties.len() != 65 * 3 {
        return Err(invalid(
            "motion does not contain the verified 65-joint TRS channels",
        ));
    }
    Ok((clip, targets))
}

async fn attach_motion(
    document: &mut SceneDocument,
    root: &str,
    record: &InstanceRecord,
    target: &Prefab,
    motion_id: &str,
) -> Result<CharacterInstance> {
    let entry = super::motion(motion_id).ok_or_else(|| invalid("unknown catalog motion"))?;
    let motion_key = motion_id.to_owned();
    let motion = tokio::task::spawn_blocking(move || super::resolve_motion(&motion_key))
        .await
        .map_err(|_| invalid("motion content verification stopped"))??;
    let source = load_prefab(&motion.path).await?;
    if source
        .animations
        .get(motion.clip_index)
        .is_none_or(|clip| clip.name != entry.source_name)
    {
        return Err(invalid(
            "motion source clip identity differs from its catalog entry",
        ));
    }
    let target_profile = profile(target)?;
    validate_instance(document, root, record, target, &target_profile)?;
    let (mut clip, targets) = bind_clip(&source, motion.clip_index, target, record)?;
    clip.name = if motion.root_motion {
        format!("{} (root motion)", entry.name)
    } else {
        entry.name.clone()
    };
    let display_name = clip.name.clone();
    let loop_mode = if motion.default_loop && !motion.root_motion {
        AnimationLoopMode::Loop
    } else {
        AnimationLoopMode::Once
    };
    // Re-activating an untouched catalog action must not duplicate its dense
    // samples. Edited curves or playback settings remain private user work.
    let reusable = document.animation.players.get(root).and_then(|player| {
        player.actions.iter().find_map(|(name, action)| {
            let origin = record.motions.get(&action.clip)?;
            if origin.motion_id != motion_id
                || origin.source_revision != motion.source_revision
                || document.animation.clips.get(&action.clip) != Some(&clip)
            {
                return None;
            }
            let mut expected = AnimationActionDocument::new(&action.clip, targets.clone());
            expected.enabled = action.enabled;
            expected.loop_mode = loop_mode;
            (action == &expected).then(|| (action.clip.clone(), name.clone()))
        })
    });
    let clip_id = reusable.as_ref().map_or_else(
        || format!("{root}/motion/{}", uuid::Uuid::new_v4()),
        |(id, _)| id.clone(),
    );
    let target_set: BTreeSet<_> = targets.iter().collect();
    if document.animation.players.iter().any(|(owner, player)| {
        owner != root
            && player
                .actions
                .values()
                .any(|action| action.targets.iter().any(|id| target_set.contains(id)))
    }) {
        return Err(invalid(
            "another animation player owns this character's joints; remove or rebind that action before applying a library motion",
        ));
    }
    let player = document.animation.players.entry(root.into()).or_default();
    player.enabled = true;
    // Keep earlier performances available, but never accidentally blend joints.
    // A separately authored trajectory on the outer actor is complementary.
    for action in player.actions.values_mut() {
        if action.targets.iter().any(|id| target_set.contains(id)) {
            action.enabled = false;
        }
    }
    let action_name = if let Some((_, name)) = reusable {
        player
            .actions
            .get_mut(&name)
            .expect("matched action")
            .enabled = true;
        name
    } else {
        let mut name = display_name.clone();
        let mut suffix = 2;
        while player.actions.contains_key(&name) {
            name = format!("{display_name} ({suffix})");
            suffix += 1;
        }
        let mut action = AnimationActionDocument::new(&clip_id, targets.clone());
        action.loop_mode = loop_mode;
        player.actions.insert(name.clone(), action);
        name
    };
    for id in targets {
        let node = document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .expect("validated target");
        document
            .animation
            .rest_transforms
            .entry(id)
            .or_insert_with(|| node.transform.clone());
    }
    document.animation.clips.insert(clip_id.clone(), clip);
    let mut all = records(document)?;
    let current = all
        .get_mut(root)
        .ok_or_else(|| invalid("character identity disappeared while binding a motion"))?;
    current.motions.insert(
        clip_id.clone(),
        MotionOrigin {
            motion_id: motion_id.into(),
            source_revision: motion.source_revision,
            root_motion: motion.root_motion,
        },
    );
    let actions = scene_actions(document, root, current);
    store_records(document, all)?;
    document.validate()?;
    Ok(CharacterInstance {
        character_id: record.character_id.clone(),
        root_id: root.into(),
        player: Some(root.into()),
        action: Some(action_name),
        clip_id: Some(clip_id),
        actions,
    })
}

/// Add one character and optionally one motion as a single undoable operation.
/// The wrapper node owns scene placement; tracks only target internal joints.
pub async fn add_character(
    mut session: EditorSession,
    character_id: &str,
    motion_id: Option<&str>,
) -> Result<(EditorSession, LoadedScene, CharacterInstance)> {
    let path = character_path(character_id).await?;
    let target = load_prefab(&path).await?;
    let target_profile = profile(&target)?;
    let root = format!("character-{}", uuid::Uuid::new_v4());
    let mut document = session.document.clone();
    document
        .import_gltf(
            path.to_string_lossy().replace('\\', "/"),
            &session.asset_base,
            &root,
        )
        .await?;
    crate::scene::node_policy::set_select_as_unit(&mut document, &root, true)?;
    let node = document
        .nodes
        .iter_mut()
        .find(|node| node.id == root)
        .expect("imported root");
    node.name = Some(
        match character_id {
            "mannequin_f" => "Female mannequin",
            _ => "Male mannequin",
        }
        .into(),
    );
    // Some packs carry their reference mesh alongside every motion. Retain its
    // rig and source-backed geometry, but only the explicitly selected motion
    // reaches the user's document/runtime or an Undo snapshot.
    document.animation.players.remove(&root);
    let imported_clip_prefix = format!("{root}/clip/");
    document
        .animation
        .clips
        .retain(|id, _| !id.starts_with(&imported_clip_prefix));
    let record = InstanceRecord {
        character_id: character_id.into(),
        joints: target_profile
            .joints
            .iter()
            .map(|(name, index)| (name.clone(), format!("{root}/node/{index}")))
            .collect(),
        armature: format!("{root}/node/{}", target_profile.armature),
        motions: BTreeMap::new(),
    };
    let mut all = records(&document)?;
    all.insert(root.clone(), record.clone());
    store_records(&mut document, all)?;
    let instance = if let Some(motion_id) = motion_id {
        attach_motion(&mut document, &root, &record, &target, motion_id).await?
    } else {
        CharacterInstance {
            character_id: character_id.into(),
            root_id: root.clone(),
            player: None,
            action: None,
            clip_id: None,
            actions: Vec::new(),
        }
    };
    let mut loaded = workflow::instantiate_document(&document, &session.asset_base).await?;
    workflow::resolve_inspector_assets(&mut document, &mut loaded)?;
    // This known-rig workflow intentionally has no structural glTF reimport
    // baseline: importing an action pack again would reintroduce all its clips.
    crate::assets::browser::record_model(&mut document, &path, &session.asset_base)?;
    loaded
        .bindings
        .editor_metadata
        .clone_from(&document.editor_metadata);
    session.apply_document("Add character", document)?;
    session.selected = Some(root);
    Ok((session, loaded, instance))
}

/// Assign a known-library motion to exactly one registered character instance.
/// Previous actions remain selectable and each newly imported clip is private.
pub async fn apply_motion(
    mut session: EditorSession,
    target_node: &str,
    motion_id: &str,
) -> Result<(EditorSession, LoadedScene, CharacterInstance)> {
    let (root, record) = instance_for_target(&session.document, target_node)?;
    let path = character_path(&record.character_id).await?;
    let target = load_prefab(&path).await?;
    let mut document = session.document.clone();
    let instance = attach_motion(&mut document, &root, &record, &target, motion_id).await?;
    let loaded = workflow::instantiate_document(&document, &session.asset_base).await?;
    session.apply_document("Apply character motion", document)?;
    session.selected = Some(root);
    Ok((session, loaded, instance))
}

#[cfg(test)]
#[path = "usage_tests.rs"]
mod tests;
