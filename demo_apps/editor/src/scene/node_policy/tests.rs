use super::*;
use crate::scene::session::EditorSession;
use myth::scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationSequenceDocument, AnimationTrackDocument,
    AnimationValues, GeometryDocument, MeshDocument, NodeDocument, SequenceSectionDocument,
    SequenceTrackDocument, SkeletonDocument, SkinBindMode, SkinDocument, TextureDocument,
    TextureSlotDocument,
};

fn hierarchy() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut root = NodeDocument::new("root");
    root.children = vec!["group".into(), "sibling".into()];
    let mut group = NodeDocument::new("group");
    group.children = vec!["leaf".into()];
    document.nodes = vec![
        root,
        group,
        NodeDocument::new("leaf"),
        NodeDocument::new("sibling"),
        NodeDocument::new("outside"),
    ];
    document.roots = vec!["root".into(), "outside".into()];
    document
}

fn session(document: SceneDocument) -> EditorSession {
    EditorSession::from_document(document, std::env::temp_dir(), None).unwrap()
}

#[test]
fn group_markers_preserve_hierarchy_and_round_trip_nested_scopes() {
    let mut document = hierarchy();
    let nodes = document.nodes.clone();
    let roots = document.roots.clone();
    document
        .editor_metadata
        .insert("another-tool".into(), serde_json::json!({"keep": true}));
    set_select_as_unit(&mut document, "root", true).unwrap();
    set_select_as_unit(&mut document, "group", true).unwrap();
    assert_eq!(document.nodes, nodes);
    assert_eq!(document.roots, roots);
    let restored = SceneDocument::from_json(&document.to_json().unwrap()).unwrap();
    assert_eq!(restored, document);
    let index = PolicyIndex::new(&restored).unwrap();
    assert_eq!(index.selection_target("leaf", None), "root");
    assert_eq!(index.selection_target("leaf", Some("root")), "group");
    assert_eq!(index.selection_target("leaf", Some("group")), "leaf");
    assert_eq!(index.selection_target("sibling", Some("group")), "root");
    assert_eq!(index.selection_target("outside", Some("group")), "outside");
    assert_eq!(index.parent_group("group"), Some("root"));
    assert_eq!(index.group_path(Some("group")), vec!["root", "group"]);
    set_select_as_unit(&mut document, "root", false).unwrap();
    set_select_as_unit(&mut document, "group", false).unwrap();
    assert!(!document.editor_metadata.contains_key(METADATA_KEY));
    assert!(document.editor_metadata.contains_key("another-tool"));
}

#[test]
fn lock_and_group_commands_are_undoable_and_child_cannot_unlock_parent() {
    let mut session = session(hierarchy());
    let original = session.document.clone();
    session.set_select_as_unit("group", true).unwrap();
    session.set_node_locked("group", true).unwrap();
    let locked = session.document.clone();
    let policy = PolicyIndex::new(&locked).unwrap();
    assert_eq!(policy.lock_source("leaf"), Some("group"));
    assert_eq!(policy.transform_lock_source("root"), Some("group"));
    assert_eq!(policy.lock_source("root"), None);
    assert!(session.set_node_locked("leaf", false).is_err());
    assert!(session.set_select_as_unit("leaf", true).is_err());
    session.set_node_locked("group", false).unwrap();
    assert!(session.undo());
    assert_eq!(session.document, locked);
    assert!(session.redo());
    assert_eq!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .lock_source("leaf"),
        None
    );
    assert!(session.undo());
    assert!(session.undo());
    assert!(session.undo());
    assert_eq!(session.document, original);
}

#[test]
fn apply_preview_and_direct_commit_cannot_strip_locks_or_mutate_locked_nodes() {
    let mut session = session(hierarchy());
    session.set_node_locked("group", true).unwrap();
    let before = session.document.clone();
    let revision = session.revision();
    let mut forged = before.clone();
    forged.editor_metadata.remove(METADATA_KEY);
    forged.nodes[2].name = Some("forged".into());
    assert!(
        session
            .apply_document("Generic Agent edit", forged.clone())
            .is_err()
    );
    assert_eq!(session.document, before);
    assert_eq!(session.revision(), revision);
    session.begin_edit();
    assert!(session.preview_document(forged.clone()).is_err());
    assert_eq!(session.document, before);
    // Direct UI property mutation has the same guard at commit.
    session.document = forged;
    assert!(session.commit_edit("Forged commit").is_err());
    assert_eq!(session.document, before);
    assert_eq!(session.undo_label(), Some("Lock editing"));
    // Even a caller corrupting the current preview cannot erase its baseline.
    session.begin_edit();
    session.document.editor_metadata.remove(METADATA_KEY);
    assert!(session.preview_document(session.document.clone()).is_err());
    session.cancel_edit();
    assert_eq!(session.document, before);
}

#[test]
fn nested_own_lock_stays_locked_until_the_ancestor_is_explicitly_unlocked() {
    let mut session = session(hierarchy());
    session.set_node_locked("group", true).unwrap();
    session.set_node_locked("root", true).unwrap();
    assert_eq!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .lock_source("group"),
        Some("root")
    );
    assert!(session.set_node_locked("group", false).is_err());
    session.set_node_locked("root", false).unwrap();
    assert_eq!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .lock_source("leaf"),
        Some("group")
    );
    session.set_node_locked("group", false).unwrap();
    assert_eq!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .lock_source("leaf"),
        None
    );
}

#[test]
fn locked_subtree_blocks_parent_motion_and_topology_but_allows_unrelated_edits() {
    let mut session = session(hierarchy());
    session.set_node_locked("group", true).unwrap();
    for edit in [0, 1, 2, 3] {
        let mut candidate = session.document.clone();
        match edit {
            0 => candidate.nodes[0].transform.translation[0] = 4.0,
            1 => candidate.nodes[0].visible = false,
            2 => {
                candidate.roots.retain(|id| id != "root");
                candidate.nodes[4].children.push("root".into());
            }
            _ => {
                candidate.nodes[1].children.clear();
                candidate.roots.push("leaf".into());
            }
        }
        assert!(session.apply_document("Indirect edit", candidate).is_err());
    }
    let mut candidate = session.document.clone();
    candidate.nodes[0].name = Some("Parent label remains editable".into());
    candidate.nodes[3].transform.translation[0] = 5.0;
    candidate.settings.environment.ambient = [0.5; 3];
    assert!(session.apply_document("Unrelated edit", candidate).unwrap());
    session.selected = Some("root".into());
    assert!(session.delete_selected().is_err());
}

#[test]
fn deleting_unlocked_markers_prunes_metadata_and_static_duplicates_copy_flags() {
    let mut session = session(hierarchy());
    session.set_select_as_unit("group", true).unwrap();
    session.set_node_locked("group", true).unwrap();
    session.selected = Some("group".into());
    let copy = session.duplicate_selected().unwrap().unwrap();
    let policy = PolicyIndex::new(&session.document).unwrap();
    assert_eq!(
        policy.flags(&copy),
        NodePolicy {
            select_as_unit: true,
            locked: true
        }
    );
    session.set_node_locked(&copy, false).unwrap();
    session.delete_selected().unwrap();
    assert!(!read_flags(&session.document).unwrap().contains_key(&copy));
    assert!(session.undo());
    assert!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .flags(&copy)
            .select_as_unit
    );
}

fn shared_assets(document: &mut SceneDocument) {
    document.assets.insert(
        "geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    let mut material = MaterialDocument::unlit([1.0; 4]);
    let MaterialDocument::Unlit(value) = &mut material else {
        unreachable!()
    };
    value.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("texture".into()),
            ..Default::default()
        },
    );
    document
        .assets
        .insert("material".into(), AssetDocument::Material(material));
    document.assets.insert(
        "texture".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 16,
            squares: 4,
        }),
    );
    document.nodes[2].mesh = Some(MeshDocument::new("geometry", "material"));
    document.nodes[3].mesh = Some(MeshDocument::new("geometry", "material"));
}

#[test]
fn shared_material_and_texture_recipes_are_protected_but_detaching_unlocked_user_is_allowed() {
    let mut document = hierarchy();
    shared_assets(&mut document);
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    assert_eq!(
        protected_asset_ids(&session.document).unwrap(),
        BTreeSet::from(["geometry".into(), "material".into(), "texture".into()])
    );
    for id in ["geometry", "material", "texture"] {
        let mut candidate = session.document.clone();
        match candidate.assets.get_mut(id).unwrap() {
            AssetDocument::Geometry(GeometryDocument::Box { size }) => *size = [2.0; 3],
            AssetDocument::Material(MaterialDocument::Unlit(value)) => {
                value.parameters.color = [0.5; 4];
            }
            AssetDocument::Texture(TextureDocument::Checkerboard { squares, .. }) => *squares = 8,
            _ => unreachable!(),
        }
        assert!(session.apply_document("Shared recipe", candidate).is_err());
    }
    let mut candidate = session.document.clone();
    candidate.assets.insert(
        "private-material".into(),
        AssetDocument::Material(MaterialDocument::unlit([0.5; 4])),
    );
    candidate.nodes[3].mesh.as_mut().unwrap().material = "private-material".into();
    assert!(
        session
            .apply_document("Detach unlocked instance", candidate)
            .unwrap()
    );
}

fn animation(document: &mut SceneDocument) {
    document.animation.clips.insert(
        "clip".into(),
        AnimationClipDocument {
            name: "Movement".into(),
            duration: 1.0,
            events: vec![],
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec![],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [1.0, 0.0, 0.0]]),
            }],
        },
    );
    document.animation.players.insert(
        "outside".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([
                (
                    "locked".into(),
                    AnimationActionDocument::new("clip", vec!["leaf".into()]),
                ),
                (
                    "free".into(),
                    AnimationActionDocument::new("clip", vec!["sibling".into()]),
                ),
            ]),
            ..Default::default()
        },
    );
    document
        .animation
        .rest_transforms
        .insert("leaf".into(), document.nodes[2].transform.clone());
    document
        .animation
        .rest_transforms
        .insert("sibling".into(), document.nodes[3].transform.clone());
    document.animation.sequences.insert(
        "sequence".into(),
        AnimationSequenceDocument {
            name: "Sequence".into(),
            duration: 3.0,
            looping: false,
            tracks: vec![SequenceTrackDocument {
                id: "track".into(),
                name: "Track".into(),
                player: "outside".into(),
                sections: vec![
                    SequenceSectionDocument {
                        id: "locked-section".into(),
                        action: "locked".into(),
                        start: 0.0,
                        end: 1.0,
                        source_start: 0.0,
                        source_end: None,
                        speed: 1.0,
                        looping: false,
                        fade_in: 0.0,
                        fade_out: 0.0,
                    },
                    SequenceSectionDocument {
                        id: "free-section".into(),
                        action: "free".into(),
                        start: 1.0,
                        end: 2.0,
                        source_start: 0.0,
                        source_end: None,
                        speed: 1.0,
                        looping: false,
                        fade_in: 0.0,
                        fade_out: 0.0,
                    },
                ],
            }],
        },
    );
}

#[test]
fn animation_guards_affecting_actions_clips_and_sections_allow_unrelated_controls() {
    let mut document = hierarchy();
    animation(&mut document);
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    for edit in [0, 1, 2, 3, 4] {
        let mut candidate = session.document.clone();
        match edit {
            0 => candidate.animation.clips.get_mut("clip").unwrap().duration = 2.0,
            1 => {
                candidate
                    .animation
                    .players
                    .get_mut("outside")
                    .unwrap()
                    .actions
                    .get_mut("locked")
                    .unwrap()
                    .weight = 0.5;
            }
            2 => {
                candidate
                    .animation
                    .players
                    .get_mut("outside")
                    .unwrap()
                    .time_scale = 2.0;
            }
            3 => {
                candidate
                    .animation
                    .sequences
                    .get_mut("sequence")
                    .unwrap()
                    .tracks[0]
                    .sections[0]
                    .end = 0.5;
            }
            _ => {
                candidate
                    .animation
                    .rest_transforms
                    .get_mut("leaf")
                    .unwrap()
                    .translation = [3.0; 3];
            }
        }
        assert!(
            session
                .apply_document("Locked animation", candidate)
                .is_err()
        );
    }
    let mut candidate = session.document.clone();
    candidate
        .animation
        .players
        .get_mut("outside")
        .unwrap()
        .actions
        .get_mut("free")
        .unwrap()
        .weight = 0.5;
    candidate
        .animation
        .sequences
        .get_mut("sequence")
        .unwrap()
        .tracks[0]
        .sections[1]
        .end = 2.5;
    assert!(
        session
            .apply_document("Unrelated animation", candidate)
            .unwrap()
    );
}

#[test]
fn behavior_ownership_and_external_references_protect_locked_nodes() {
    let mut document = hierarchy();
    let mut bound = BehaviorDocument::new("test.behavior", 1, serde_json::json!({"speed": 1}));
    bound.node_refs.insert("target".into(), "leaf".into());
    let mut free = BehaviorDocument::new("test.behavior", 1, serde_json::json!({"speed": 1}));
    free.owner = BehaviorOwner::Node("sibling".into());
    document.behaviors = vec![bound, free];
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    let mut candidate = session.document.clone();
    candidate.behaviors[0].params = serde_json::json!({"speed": 2});
    assert!(session.apply_document("Bound behavior", candidate).is_err());
    let mut candidate = session.document.clone();
    candidate.behaviors[1].params = serde_json::json!({"speed": 2});
    assert!(
        session
            .apply_document("Unrelated behavior", candidate)
            .unwrap()
    );
    let mut candidate = session.document.clone();
    candidate.behaviors[1].owner = BehaviorOwner::Node("leaf".into());
    assert!(
        session
            .apply_document("Bind new behavior", candidate)
            .is_err()
    );
}

#[test]
fn malformed_policy_is_rejected_when_opening_and_applying() {
    let mut document = hierarchy();
    document.editor_metadata.insert(
        METADATA_KEY.into(),
        serde_json::json!({"leaf": {"locked": "yes"}}),
    );
    assert!(EditorSession::from_document(document.clone(), std::env::temp_dir(), None).is_err());
    let mut session = session(hierarchy());
    assert!(
        session
            .apply_document("Malformed metadata", document)
            .is_err()
    );
    let mut document = hierarchy();
    document.editor_metadata.insert(
        METADATA_KEY.into(),
        serde_json::json!({"absent": {"locked": true}}),
    );
    assert!(EditorSession::from_document(document, std::env::temp_dir(), None).is_err());
}

#[test]
fn a_locked_skin_protects_external_bones_bind_data_and_morph_defaults() {
    let mut document = hierarchy();
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    document.animation.skeletons.insert(
        "skeleton".into(),
        SkeletonDocument {
            name: "External rig".into(),
            bones: vec!["outside".into()],
            inverse_bind_matrices: vec![identity],
            root_bone_index: 0,
        },
    );
    document.animation.skins.insert(
        "leaf".into(),
        SkinDocument {
            skeleton: "skeleton".into(),
            bind_mode: SkinBindMode::Attached,
            bind_matrix_inv: identity,
        },
    );
    document
        .animation
        .morph_weights
        .insert("leaf".into(), vec![0.0]);
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    for edit in 0..4 {
        let mut candidate = session.document.clone();
        match edit {
            0 => candidate.nodes[4].transform.translation = [1.0, 0.0, 0.0],
            1 => {
                candidate.animation.skins.get_mut("leaf").unwrap().bind_mode =
                    SkinBindMode::Detached;
            }
            2 => {
                candidate
                    .animation
                    .skeletons
                    .get_mut("skeleton")
                    .unwrap()
                    .inverse_bind_matrices[0][12] = 2.0;
            }
            _ => candidate.animation.morph_weights.get_mut("leaf").unwrap()[0] = 1.0,
        }
        assert!(
            session
                .apply_document("Edit skin dependency", candidate)
                .is_err()
        );
    }
    let mut candidate = session.document.clone();
    candidate.nodes[4].name = Some("External bone display label".into());
    assert!(
        session
            .apply_document("Rename external bone", candidate)
            .unwrap()
    );
}

#[test]
fn ancestor_morph_animation_remains_editable_without_moving_locked_descendants() {
    let mut document = hierarchy();
    document
        .animation
        .morph_weights
        .insert("root".into(), vec![0.0]);
    document
        .animation
        .rest_transforms
        .insert("root".into(), document.nodes[0].transform.clone());
    document.animation.clips.insert(
        "morph".into(),
        AnimationClipDocument {
            name: "Ancestor mesh morph".into(),
            duration: 1.0,
            events: vec![],
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Weights,
                source_path: vec![],
                interpolation: AnimationInterpolation::Linear,
                times: vec![0.0, 1.0],
                values: AnimationValues::MorphWeights(vec![vec![0.0], vec![1.0]]),
            }],
        },
    );
    document.animation.players.insert(
        "outside".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([(
                "morph".into(),
                AnimationActionDocument::new("morph", vec!["root".into()]),
            )]),
            ..Default::default()
        },
    );
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    let mut candidate = session.document.clone();
    candidate.animation.morph_weights.get_mut("root").unwrap()[0] = 0.25;
    candidate.animation.clips.get_mut("morph").unwrap().tracks[0].values =
        AnimationValues::MorphWeights(vec![vec![0.25], vec![0.75]]);
    candidate
        .animation
        .players
        .get_mut("outside")
        .unwrap()
        .time_scale = 2.0;
    assert!(
        session
            .apply_document("Animate ancestor mesh morph", candidate)
            .unwrap()
    );
    // Turning the same binding into ancestor motion does affect the locked
    // descendant, even though the previous version contained only morph data.
    let mut candidate = session.document.clone();
    let track = &mut candidate.animation.clips.get_mut("morph").unwrap().tracks[0];
    track.property = AnimationProperty::Translation;
    track.values = AnimationValues::Vector3(vec![[0.0; 3], [1.0, 0.0, 0.0]]);
    assert!(
        session
            .apply_document("Convert morph to ancestor motion", candidate)
            .is_err()
    );
}

#[test]
fn locking_one_bone_preserves_rig_topology_without_freezing_its_sibling() {
    let mut document = hierarchy();
    animation(&mut document);
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    document.animation.skeletons.insert(
        "skeleton".into(),
        SkeletonDocument {
            name: "Shared rig".into(),
            bones: vec!["leaf".into(), "sibling".into()],
            inverse_bind_matrices: vec![identity; 2],
            root_bone_index: 0,
        },
    );
    // An unlocked skin referencing this rig does not broaden a finger lock.
    document.animation.skins.insert(
        "outside".into(),
        SkinDocument {
            skeleton: "skeleton".into(),
            bind_mode: SkinBindMode::Attached,
            bind_matrix_inv: identity,
        },
    );
    let mut session = session(document);
    session.set_node_locked("leaf", true).unwrap();
    assert_eq!(
        PolicyIndex::new(&session.document)
            .unwrap()
            .transform_lock_source("sibling"),
        None
    );
    let mut candidate = session.document.clone();
    candidate.nodes[3].transform.translation = [2.0, 0.0, 0.0];
    candidate
        .animation
        .players
        .get_mut("outside")
        .unwrap()
        .actions
        .get_mut("free")
        .unwrap()
        .weight = 0.5;
    assert!(
        session
            .apply_document("Pose unlocked sibling bone", candidate)
            .unwrap()
    );
    let mut candidate = session.document.clone();
    candidate.nodes[2].transform.translation = [2.0, 0.0, 0.0];
    assert!(
        session
            .apply_document("Pose locked bone", candidate)
            .is_err()
    );
    let mut candidate = session.document.clone();
    candidate
        .animation
        .skeletons
        .get_mut("skeleton")
        .unwrap()
        .bones
        .swap(0, 1);
    assert!(
        session
            .apply_document("Reorder locked bone's rig", candidate)
            .is_err()
    );
}
