use super::*;
use myth::assets::{PrefabNode, PrefabSkeleton};
use myth_scene_io::{
    AnimationTrackDocument, NodeDocument, SkeletonDocument, SkinBindMode, SkinDocument,
};

fn fixture() -> (Prefab, InstanceRecord) {
    let mut prefab = Prefab::new();
    for index in 0..65 {
        let mut node = PrefabNode::new();
        node.name = Some(format!("bone_{index}"));
        if index < 64 {
            node.children_indices.push(index + 1);
        }
        node.transform.position = Vec3::new(0.0, if index == 0 { 0.0 } else { 0.3 }, 0.0);
        prefab.nodes.push(node);
    }
    let mut armature = PrefabNode::new();
    armature.name = Some("Armature".into());
    armature.children_indices = vec![0, 66];
    prefab.nodes.push(armature);
    let mut mesh = PrefabNode::new();
    mesh.name = Some("Mannequin".into());
    mesh.skin_index = Some(0);
    prefab.nodes.push(mesh);
    prefab.root_indices = vec![65];
    prefab.skeletons.push(PrefabSkeleton {
        name: "Rig".into(),
        root_bone_index: 0,
        bone_indices: (0..65).collect(),
        inverse_bind_matrices: vec![glam::Affine3A::IDENTITY; 65],
    });
    let mut clip = AnimationClipDocument {
        name: "Motion".into(),
        duration: 1.0,
        tracks: Vec::new(),
        events: Vec::new(),
    };
    let mut targets = Vec::new();
    for index in 0..65 {
        let transform = &prefab.nodes[index].transform;
        for (property, values) in [
            (
                AnimationProperty::Translation,
                AnimationValues::Vector3(vec![transform.position.to_array(); 2]),
            ),
            (
                AnimationProperty::Rotation,
                AnimationValues::Quaternion(vec![transform.rotation.to_array(); 2]),
            ),
            (
                AnimationProperty::Scale,
                AnimationValues::Vector3(vec![transform.scale.to_array(); 2]),
            ),
        ] {
            clip.tracks.push(AnimationTrackDocument {
                property,
                source_path: vec![format!("bone_{index}")],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values,
            });
            targets.push(index);
        }
    }
    prefab
        .animations
        .push(std::sync::Arc::new(clip.to_runtime().unwrap()));
    prefab.animation_target_nodes.push(targets);
    let record = InstanceRecord {
        character_id: "mannequin_f".into(),
        joints: (0..65)
            .map(|index| (format!("bone_{index}"), format!("actor/node/{index}")))
            .collect(),
        armature: "actor/node/65".into(),
        motions: BTreeMap::new(),
    };
    (prefab, record)
}

fn document(prefab: &Prefab, record: &InstanceRecord) -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut root = NodeDocument::new("actor");
    root.transform.translation = [4.0, 0.0, -2.0];
    root.transform.scale = [1.5; 3];
    root.children = vec!["actor/node/65".into()];
    document.nodes.push(root);
    document.roots.push("actor".into());
    for (index, source) in prefab.nodes.iter().enumerate() {
        let mut node = NodeDocument::new(format!("actor/node/{index}"));
        node.name = source.name.clone();
        node.transform = TransformDocument::from_runtime(&source.transform).unwrap();
        node.children = source
            .children_indices
            .iter()
            .map(|index| format!("actor/node/{index}"))
            .collect();
        document.nodes.push(node);
    }
    document.animation.skeletons.insert(
        "rig".into(),
        SkeletonDocument {
            name: "Rig".into(),
            bones: (0..65).map(|index| format!("actor/node/{index}")).collect(),
            inverse_bind_matrices: vec![glam::Mat4::IDENTITY.to_cols_array(); 65],
            root_bone_index: 0,
        },
    );
    document.animation.skins.insert(
        "actor/node/66".into(),
        SkinDocument {
            skeleton: "rig".into(),
            bind_mode: SkinBindMode::Attached,
            bind_matrix_inv: glam::Mat4::IDENTITY.to_cols_array(),
        },
    );
    store_records(
        &mut document,
        BTreeMap::from([("actor".into(), record.clone())]),
    )
    .unwrap();
    document
}

#[test]
fn rest_relative_motion_retains_target_bone_lengths_and_rotation_offsets() {
    let (source, record) = fixture();
    let mut target = source.clone();
    target.nodes[2].transform.position = Vec3::new(0.0, 0.22, 0.0);
    target.nodes[2].transform.rotation = Quat::from_rotation_z(0.17);
    target.nodes[2].transform.scale = Vec3::splat(0.8);
    let (clip, targets) = bind_clip(&source, 0, &target, &record).unwrap();
    assert_eq!(targets.len(), 195);
    assert!(targets.iter().all(|target| target != "actor"));
    let AnimationValues::Vector3(translations) = &clip.tracks[6].values else {
        panic!()
    };
    assert!(
        Vec3::from_array(translations[0])
            .abs_diff_eq(target.nodes[2].transform.position, 0.000_001)
    );
    let AnimationValues::Quaternion(rotations) = &clip.tracks[7].values else {
        panic!()
    };
    assert!(
        Quat::from_array(rotations[0])
            .dot(target.nodes[2].transform.rotation)
            .abs()
            > 0.99999
    );
    let AnimationValues::Vector3(scales) = &clip.tracks[8].values else {
        panic!()
    };
    assert!(Vec3::from_array(scales[0]).abs_diff_eq(Vec3::splat(0.8), 0.000_001));
}

#[test]
fn character_identity_survives_display_rename_but_rejects_rig_changes() {
    let (target, record) = fixture();
    let mut document = document(&target, &record);
    let target_profile = profile(&target).unwrap();
    document.nodes[3].name = Some("My renamed joint".into());
    validate_instance(&document, "actor", &record, &target, &target_profile).unwrap();
    assert_eq!(
        instance_for_target(&document, "actor/node/3").unwrap().0,
        "actor"
    );
    assert!(instance_for_target(&document, "another actor").is_err());
    let before = document.clone();
    document.nodes[3].transform.translation[1] = 0.8;
    assert!(validate_instance(&document, "actor", &record, &target, &target_profile).is_err());
    document = before;
    document
        .animation
        .skeletons
        .get_mut("rig")
        .unwrap()
        .inverse_bind_matrices[0][12] = 0.1;
    assert!(validate_instance(&document, "actor", &record, &target, &target_profile).is_err());
}

#[test]
fn strict_binding_rejects_missing_duplicate_and_wrong_topology_tracks() {
    let (source, record) = fixture();
    let mut bad = source.clone();
    bad.animation_target_nodes[0][3] = 0;
    assert!(bind_clip(&bad, 0, &source, &record).is_err());
    bad = source.clone();
    bad.animation_target_nodes[0][0] = 65;
    assert!(bind_clip(&bad, 0, &source, &record).is_err());
    bad = source.clone();
    bad.nodes[1].children_indices.clear();
    bad.nodes[0].children_indices.push(2);
    assert!(bind_clip(&source, 0, &bad, &record).is_err());
}

#[expect(
    clippy::float_cmp,
    reason = "Root motion must leave authored placement translation and scale exactly unchanged."
)]
#[test]
fn root_motion_displacement_remains_inside_actor_placement() {
    let (mut source, record) = fixture();
    let mut clip = AnimationClipDocument::from_runtime(&source.animations[0]).unwrap();
    let AnimationValues::Vector3(values) = &mut clip.tracks[0].values else {
        panic!()
    };
    values[1] = [0.0, 0.0, 1.3];
    source.animations[0] = std::sync::Arc::new(clip.to_runtime().unwrap());
    let (result, targets) = bind_clip(&source, 0, &source, &record).unwrap();
    assert_eq!(targets[0], "actor/node/0");
    assert_eq!(
        result.tracks[0].values,
        AnimationValues::Vector3(vec![[0.0; 3], [0.0, 0.0, 1.3]])
    );
    let document = document(&source, &record);
    validate_instance(
        &document,
        "actor",
        &record,
        &source,
        &profile(&source).unwrap(),
    )
    .unwrap();
    assert_eq!(document.nodes[0].transform.translation, [4.0, 0.0, -2.0]);
    assert_eq!(document.nodes[0].transform.scale, [1.5; 3]);
}

#[test]
fn complete_actor_removal_cleans_owned_rig_and_protects_external_skin_references() {
    let (target, record) = fixture();
    let document = document(&target, &record);
    let removed = remove_character(&document, "actor").unwrap();
    assert!(removed.nodes.is_empty());
    assert!(removed.animation.skeletons.is_empty());
    assert!(removed.animation.skins.is_empty());
    assert!(scene_characters(&removed).unwrap().is_empty());
    assert!(remove_character(&document, "actor/node/0").is_err());
    let mut externally_used = document.clone();
    externally_used.nodes.push(NodeDocument::new("external"));
    externally_used.roots.push("external".into());
    let skin = externally_used.animation.skins["actor/node/66"].clone();
    externally_used
        .animation
        .skins
        .insert("external".into(), skin);
    externally_used.validate().unwrap();
    assert!(remove_character(&externally_used, "actor").is_err());
}

#[tokio::test]
#[ignore = "requires the separately installed licensed character content pack"]
async fn installed_characters_motion_isolation_undo_and_native_roundtrip() {
    let motion = super::super::catalog()
        .motions
        .iter()
        .find(|motion| motion.source_name == "Walk_Loop" && !motion.root_motion)
        .unwrap();
    let root_motion = super::super::catalog()
        .motions
        .iter()
        .find(|motion| motion.source_name == "Walk_Loop" && motion.root_motion)
        .unwrap();
    let folder = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/character-library-tests")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&folder).unwrap();
    let initial = EditorSession::from_document(SceneDocument::new(), folder.clone(), None).unwrap();
    let original = initial.document.clone();
    let (first, _, female) = add_character(initial, "mannequin_f", Some(&motion.id))
        .await
        .unwrap();
    assert_eq!(first.document.animation.clips.len(), 1);
    assert_eq!(first.document.animation.players.len(), 1);
    assert!(
        crate::scene::node_policy::PolicyIndex::new(&first.document)
            .unwrap()
            .flags(&female.root_id)
            .select_as_unit
    );
    let first_document = first.document.clone();
    let female_action = first.document.animation.players[&female.root_id].clone();
    let (mut second, _, male) = add_character(first, "mannequin_m", Some(&motion.id))
        .await
        .unwrap();
    assert_eq!(
        second.document.animation.clips.len(),
        2,
        "the complete pack must never enter authoring snapshots"
    );
    assert_eq!(
        second.document.animation.players[&female.root_id],
        female_action
    );
    assert_ne!(female.root_id, male.root_id);
    let male_node = second
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id == male.root_id)
        .unwrap();
    male_node.transform.translation = [5.0, 0.0, -4.0];
    male_node.transform.scale = [1.4; 3];
    second.document = crate::animation::authoring::create_clip_for_node(
        &second.document,
        &male.root_id,
        AnimationProperty::Translation,
    )
    .unwrap();
    let route_name = second.document.animation.players[&male.root_id]
        .actions
        .iter()
        .find(|(_, action)| action.targets == vec![male.root_id.clone()])
        .unwrap()
        .0
        .clone();
    let before_motion = second.document.clone();
    let (mut final_session, _, applied) = apply_motion(second, &male.root_id, &root_motion.id)
        .await
        .unwrap();
    assert_eq!(final_session.document.animation.clips.len(), 4);
    assert_eq!(
        final_session.document.animation.players[&female.root_id],
        female_action
    );
    let male_player = &final_session.document.animation.players[&male.root_id];
    assert_eq!(
        male_player
            .actions
            .values()
            .filter(|action| action.enabled)
            .count(),
        2
    );
    assert!(
        male_player.actions[&route_name].enabled,
        "motion replacement must retain the actor trajectory"
    );
    assert_eq!(
        male_player.actions[applied.action.as_ref().unwrap()].loop_mode,
        AnimationLoopMode::Once
    );
    assert_eq!(
        final_session
            .document
            .nodes
            .iter()
            .find(|node| node.id == male.root_id)
            .unwrap()
            .transform,
        before_motion
            .nodes
            .iter()
            .find(|node| node.id == male.root_id)
            .unwrap()
            .transform
    );
    let final_document = final_session.document.clone();
    let (mut reactivated, _, reused) = Box::pin(apply_motion(
        final_session.clone(),
        &male.root_id,
        &motion.id,
    ))
    .await
    .unwrap();
    assert_eq!(
        reactivated.document.animation.clips.len(),
        4,
        "switching back must reuse untouched motion samples"
    );
    assert_eq!(reused.clip_id, male.clip_id);
    let edited_clip_id = reused.clip_id.unwrap();
    let edited_clip = reactivated
        .document
        .animation
        .clips
        .get_mut(&edited_clip_id)
        .unwrap();
    let translation = edited_clip
        .tracks
        .iter_mut()
        .find(|track| track.property == AnimationProperty::Translation)
        .unwrap();
    let AnimationValues::Vector3(values) = &mut translation.values else {
        panic!()
    };
    values[0][0] += 0.2;
    let authored_curve = edited_clip.clone();
    let (new_motion, _, replaced) = Box::pin(apply_motion(reactivated, &male.root_id, &motion.id))
        .await
        .unwrap();
    assert_ne!(replaced.clip_id.as_deref(), Some(edited_clip_id.as_str()));
    assert_eq!(new_motion.document.animation.clips.len(), 5);
    assert_eq!(
        new_motion.document.animation.clips[&edited_clip_id], authored_curve,
        "edited clips remain intact"
    );
    assert!(final_session.undo());
    assert_eq!(final_session.document, before_motion);
    assert!(final_session.undo());
    assert_eq!(final_session.document, first_document);
    assert!(final_session.undo());
    assert_eq!(final_session.document, original);
    let removed = remove_character(&final_document, &male.root_id).unwrap();
    assert_eq!(removed.animation.players[&female.root_id], female_action);
    assert_eq!(removed.animation.clips.len(), 1);
    assert_eq!(scene_characters(&removed).unwrap().len(), 1);
    assert!(
        remove_character(
            &final_document,
            &records(&final_document).unwrap()[&male.root_id].joints["root"]
        )
        .is_err()
    );
    let mut delete_session =
        EditorSession::from_document(final_document.clone(), folder.clone(), None).unwrap();
    delete_session
        .apply_document("Remove character", removed)
        .unwrap();
    assert!(delete_session.undo());
    assert_eq!(delete_session.document, final_document);
    let path = folder.join("characters.mythscene");
    final_document.save_to_file(&path).unwrap();
    let saved = std::fs::read_to_string(&path).unwrap();
    assert!(
        saved.len() < 1024 * 1024,
        "two rigs and four clip descriptions should remain bounded"
    );
    let stored: serde_json::Value = serde_json::from_str(&saved).unwrap();
    for clip in stored["animation"]["clips"].as_object().unwrap().values() {
        assert!(
            clip["samples"]["uri"].as_str().is_some(),
            "dense samples should be native sidecars"
        );
        for track in clip["tracks"].as_array().unwrap() {
            assert!(track.get("times").is_none() && track.get("values").is_none());
        }
    }
    let restored = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(restored, final_document);
    assert_eq!(scene_characters(&restored).unwrap().len(), 2);
    let character_summary = scene_characters(&restored).unwrap();
    let active = character_summary
        .iter()
        .find(|value| value.root_id == male.root_id)
        .unwrap()
        .actions
        .iter()
        .find(|action| action.enabled && action.motion_id.is_some())
        .unwrap();
    assert_eq!(active.motion_id.as_deref(), Some(root_motion.id.as_str()));
    assert_eq!(active.root_motion, Some(true));
    let mut preview = Box::pin(workflow::instantiate_preview(&restored, &folder))
        .await
        .unwrap();
    let rig = records(&restored).unwrap()[&male.root_id].clone();
    let bone = preview.node(&rig.joints["root"]).unwrap();
    let before = preview.scene.node(bone).unwrap().transform.position;
    for _ in 0..30 {
        preview
            .scene
            .update(&myth::resources::Input::default(), 1.0 / 60.0);
    }
    let after = preview.scene.node(bone).unwrap().transform.position;
    assert!(
        (after - before).length() > 0.1,
        "Play Scene must advance root-motion samples automatically"
    );
    assert_eq!(
        restored, final_document,
        "playback cannot mutate authored data"
    );
}

fn prefab_world(prefab: &Prefab) -> Vec<glam::Affine3A> {
    let mut world = vec![glam::Affine3A::IDENTITY; prefab.nodes.len()];
    let mut queue: Vec<_> = prefab
        .root_indices
        .iter()
        .map(|index| (*index, glam::Affine3A::IDENTITY))
        .collect();
    while let Some((index, parent)) = queue.pop() {
        let node = &prefab.nodes[index];
        world[index] = parent
            * glam::Affine3A::from_scale_rotation_translation(
                node.transform.scale,
                node.transform.rotation,
                node.transform.position,
            );
        queue.extend(
            node.children_indices
                .iter()
                .map(|child| (*child, world[index])),
        );
    }
    world
}

#[tokio::test]
#[ignore = "requires the separately installed licensed character content pack"]
async fn installed_all_motion_variants_bind_to_both_characters_and_female_tpose_keeps_proportions()
{
    let mut sources = BTreeMap::new();
    for entry in &super::super::catalog().motions {
        if !sources.contains_key(&entry.file) {
            let resolved = super::super::resolve_motion(&entry.id).unwrap();
            sources.insert(
                entry.file.clone(),
                load_prefab(&resolved.path).await.unwrap(),
            );
        }
    }
    let mut checked = 0;
    for character_id in ["mannequin_m", "mannequin_f"] {
        let path = super::super::resolve_character(character_id).unwrap();
        let target = load_prefab(&path).await.unwrap();
        let target_profile = profile(&target).unwrap();
        let record = InstanceRecord {
            character_id: character_id.into(),
            joints: target_profile
                .joints
                .iter()
                .map(|(name, index)| (name.clone(), format!("actor/node/{index}")))
                .collect(),
            armature: format!("actor/node/{}", target_profile.armature),
            motions: BTreeMap::new(),
        };
        for entry in &super::super::catalog().motions {
            let source = &sources[&entry.file];
            assert_eq!(source.animations[entry.clip_index].name, entry.source_name);
            let (clip, targets) = bind_clip(source, entry.clip_index, &target, &record)
                .unwrap_or_else(|error| panic!("{character_id}, {}: {error}", entry.id));
            assert_eq!(clip.tracks.len(), 195);
            assert_eq!(targets.len(), 195);
            clip.to_runtime().unwrap();
            checked += 1;
            if character_id == "mannequin_f" && entry.source_name == "A_TPose" {
                let baseline = prefab_world(&target);
                let mut adapted = target.as_ref().clone();
                let target_indices: BTreeMap<_, _> = record
                    .joints
                    .iter()
                    .map(|(name, id)| (id, target_profile.joints[name]))
                    .collect();
                for (track, target) in clip.tracks.iter().zip(&targets) {
                    let transform = &mut adapted.nodes[target_indices[target]].transform;
                    match (&track.property, &track.values) {
                        (AnimationProperty::Translation, AnimationValues::Vector3(values)) => {
                            transform.position = Vec3::from_array(values[0]);
                        }
                        (AnimationProperty::Rotation, AnimationValues::Quaternion(values)) => {
                            transform.rotation = Quat::from_array(values[0]);
                        }
                        (AnimationProperty::Scale, AnimationValues::Vector3(values)) => {
                            transform.scale = Vec3::from_array(values[0]);
                        }
                        _ => panic!("unexpected verified track"),
                    }
                }
                let world = prefab_world(&adapted);
                for hand in ["hand_l", "hand_r"] {
                    let index = target_profile.joints[hand];
                    let error = (world[index].translation - baseline[index].translation).length();
                    assert!(
                        error < 0.00002,
                        "female {hand} T-pose displacement {error} should retain its own proportions"
                    );
                }
            }
        }
    }
    eprintln!(
        "Validated {checked} complete motion/character bindings, including female T-pose world-space hand positions."
    );
}
