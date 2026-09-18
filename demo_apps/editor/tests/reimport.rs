use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine;
use myth_editor::assets::reimport;
use myth_editor::assets::reimport::ReimportPlan;
use myth_scene_io::{
    AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
    AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
    AssetDocument, BehaviorDocument, GeometryDocument, MaterialDocument, MeshDocument,
    NodeDocument, SceneDocument,
};

const ROOT: &str = "model";

struct Fixture {
    directory: PathBuf,
    source: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let directory =
            std::env::temp_dir().join(format!("myth-reimport-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let source = directory.join("model.gltf");
        std::fs::write(&source, b"{}").unwrap();
        Self { directory, source }
    }

    fn record(&self, document: &mut SceneDocument) {
        reimport::record_import(document, ROOT, &self.source, &self.directory).unwrap();
    }

    fn plan(&self, current: &SceneDocument, incoming: &SceneDocument) -> ReimportPlan {
        reimport::plan_from_import(current, ROOT, incoming, &self.directory).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        assert_eq!(
            self.directory.parent(),
            Some(std::env::temp_dir().as_path())
        );
        assert!(
            self.directory
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-reimport-")
        );
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

fn imported(names: &[&str]) -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut root = NodeDocument::new(ROOT);
    root.name = Some(ROOT.into());
    for (index, name) in names.iter().enumerate() {
        let mut node = NodeDocument::new(format!("{ROOT}/node/{index}"));
        node.name = Some((*name).into());
        if *name == "A" {
            let geometry = format!("{ROOT}/geometry/{index}");
            let material = format!("{ROOT}/material/{index}");
            document.assets.insert(
                geometry.clone(),
                AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
            );
            document.assets.insert(
                material.clone(),
                AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
            );
            node.mesh = Some(MeshDocument::new(geometry, material));
        }
        root.children.push(node.id.clone());
        document.nodes.push(node);
    }
    document.nodes.insert(0, root);
    document.roots.push(ROOT.into());
    document.validate().unwrap();
    document
}

fn node_id(document: &SceneDocument, name: &str) -> String {
    document
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some(name))
        .unwrap()
        .id
        .clone()
}

fn node_mut<'a>(document: &'a mut SceneDocument, id: &str) -> &'a mut NodeDocument {
    document
        .nodes
        .iter_mut()
        .find(|node| node.id == id)
        .unwrap()
}

fn animate(document: &mut SceneDocument, targets: &[(&str, AnimationProperty)]) {
    let mut tracks = Vec::new();
    let mut bindings = Vec::new();
    for (name, property) in targets {
        let target = node_id(document, name);
        let rest = node_mut(document, &target).transform.clone();
        document
            .animation
            .rest_transforms
            .insert(target.clone(), rest);
        tracks.push(AnimationTrackDocument {
            property: *property,
            source_path: vec![(*name).into()],
            interpolation: AnimationInterpolation::Linear,
            times: vec![0.0, 2.0],
            values: if *property == AnimationProperty::Rotation {
                AnimationValues::Quaternion(vec![[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
            } else {
                AnimationValues::Vector3(vec![[0.0; 3], [1.0; 3]])
            },
        });
        bindings.push(target);
    }
    document.animation.clips.insert(
        "model/clip/0".into(),
        AnimationClipDocument {
            name: "Walk".into(),
            duration: 2.0,
            tracks,
            events: Vec::new(),
        },
    );
    let mut action = AnimationActionDocument::new("model/clip/0", bindings);
    action.enabled = false;
    document.animation.players.insert(
        ROOT.into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([("Walk".into(), action)]),
            ..Default::default()
        },
    );
    document.validate().unwrap();
}

#[test]
fn reimport_rejects_locked_root_ancestor_or_part_without_touching_document() {
    for lock in [ROOT, "model/node/0", "outside-parent"] {
        let fixture = Fixture::new();
        let mut current = imported(&["A", "B"]);
        fixture.record(&mut current);
        if lock == "outside-parent" {
            let mut parent = NodeDocument::new(lock);
            parent.children.push(ROOT.into());
            current.nodes.push(parent);
            current.roots = vec![lock.into()];
        }
        myth_editor::scene::node_policy::set_locked(&mut current, lock, true).unwrap();
        let before = current.clone();
        let error =
            reimport::plan_from_import(&current, ROOT, &imported(&["A", "B"]), &fixture.directory)
                .unwrap_err();
        assert!(error.to_string().contains(lock));
        assert_eq!(current, before);
    }
}

fn add_locked_source_user(document: &mut SceneDocument, uri: &str) {
    document.assets.insert(
        "locked-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: uri.into(),
            node_index: 0,
        }),
    );
    document.assets.insert(
        "locked-material".into(),
        AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
    );
    let mut node = NodeDocument::new("locked-other");
    node.mesh = Some(MeshDocument::new("locked-geometry", "locked-material"));
    document.nodes.push(node);
    document.roots.push("locked-other".into());
    myth_editor::scene::node_policy::set_locked(document, "locked-other", true).unwrap();
}

#[test]
fn reimport_blocks_shared_source_and_sidecars_but_allows_unrelated_locked_sources() {
    let fixture = Fixture::new();
    let incoming = imported(&["A", "B"]);
    let mut current = incoming.clone();
    fixture.record(&mut current);
    add_locked_source_user(&mut current, "./model.gltf");
    let error =
        reimport::plan_from_import(&current, ROOT, &incoming, &fixture.directory).unwrap_err();
    assert!(error.to_string().contains("locked-geometry"));

    // Distinct glTF files can still consume the same buffer or image file.
    std::fs::write(&fixture.source, br#"{"buffers":[{"uri":"shared.bin"}]}"#).unwrap();
    std::fs::write(fixture.directory.join("shared.bin"), [1_u8, 2, 3]).unwrap();
    std::fs::write(
        fixture.directory.join("other.gltf"),
        br#"{"buffers":[{"uri":"./shared.bin"}]}"#,
    )
    .unwrap();
    current.assets.insert(
        "locked-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: "./other.gltf".into(),
            node_index: 0,
        }),
    );
    assert!(reimport::plan_from_import(&current, ROOT, &incoming, &fixture.directory).is_err());

    // An unrelated locked resource retains its URI spelling and remains usable.
    std::fs::write(
        fixture.directory.join("other.gltf"),
        br#"{"buffers":[{"uri":"https://example.invalid/unrelated.bin"}]}"#,
    )
    .unwrap();
    let original = current.assets["locked-geometry"].clone();
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let candidate = plan.apply(&current).unwrap();
    assert_eq!(candidate.assets["locked-geometry"], original);
    assert!(
        myth_editor::scene::node_policy::PolicyIndex::new(&candidate)
            .unwrap()
            .flags("locked-other")
            .locked
    );

    // A source shared only after review must also be rejected at Apply.
    std::fs::write(
        fixture.directory.join("other.gltf"),
        br#"{"buffers":[{"uri":"shared.bin"}]}"#,
    )
    .unwrap();
    assert!(plan.apply(&current).is_err());
}

#[test]
fn source_indices_reorder_without_rebinding_and_field_overrides_survive() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    fixture.record(&mut current);
    let a = node_id(&current, "A");
    let b = node_id(&current, "B");
    node_mut(&mut current, &a).name = Some("User title".into());
    node_mut(&mut current, &a).transform.translation = [5.0, 0.0, 0.0];
    let material = node_mut(&mut current, &a)
        .mesh
        .as_ref()
        .unwrap()
        .material
        .clone();
    let AssetDocument::Material(MaterialDocument::Physical(value)) =
        current.assets.get_mut(&material).unwrap()
    else {
        panic!()
    };
    value.data.parameters.color = [0.2, 0.3, 0.4, 1.0];
    let mut incoming = imported(&["B", "A", "C"]);
    let new_a = node_id(&incoming, "A");
    let new_b = node_id(&incoming, "B");
    node_mut(&mut incoming, &new_a).transform.translation = [1.0, 0.0, 0.0];
    node_mut(&mut incoming, &new_b).transform.scale = [2.0; 3];
    let new_material = node_mut(&mut incoming, &new_a)
        .mesh
        .as_ref()
        .unwrap()
        .material
        .clone();
    let AssetDocument::Material(MaterialDocument::Physical(value)) =
        incoming.assets.get_mut(&new_material).unwrap()
    else {
        panic!()
    };
    value.data.parameters.roughness = 0.9;
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(plan.added_nodes.len(), 1);
    assert!(!plan.preserved_overrides.is_empty());
    let mut merged = plan.apply(&current).unwrap();
    assert_eq!(node_id(&merged, "User title"), a);
    assert_eq!(node_id(&merged, "B"), b);
    assert_eq!(
        node_mut(&mut merged, &a)
            .transform
            .translation
            .map(f32::to_bits),
        [5.0_f32, 0.0, 0.0].map(f32::to_bits)
    );
    assert_eq!(
        node_mut(&mut merged, &b).transform.scale.map(f32::to_bits),
        [2.0_f32; 3].map(f32::to_bits)
    );
    assert_eq!(node_mut(&mut merged, ROOT).children[0], b);
    let AssetDocument::Material(MaterialDocument::Physical(value)) = &merged.assets[&material]
    else {
        panic!()
    };
    assert_eq!(
        value.data.parameters.color.map(f32::to_bits),
        [0.2_f32, 0.3, 0.4, 1.0].map(f32::to_bits)
    );
    assert!((value.data.parameters.roughness - 0.9).abs() < 1.0e-6);
    // The next review compares against the newly imported source baseline, not
    // against the user's renamed/transformed/material-overridden authoring.
    let second = fixture.plan(&merged, &incoming);
    assert!(second.can_apply(), "{:?}", second.conflicts);
    assert!(second.added_nodes.is_empty());
    assert_eq!(second.apply(&merged).unwrap(), merged);
}

#[test]
fn source_removes_unchanged_nodes_but_external_references_and_authored_edits_block_it() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    fixture.record(&mut current);
    let b = node_id(&current, "B");
    let incoming = imported(&["A"]);
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(plan.removed_nodes, vec![b.clone()]);
    let mut external = current.clone();
    external.behaviors.push(BehaviorDocument {
        id: "reimport-behavior-1".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "app.follow".into(),
        version: 1,
        params: serde_json::json!({}),
        state: None,
        node_refs: BTreeMap::from([("target".into(), b.clone())]),
        asset_refs: BTreeMap::new(),
    });
    let protected = fixture.plan(&external, &incoming);
    assert!(!protected.can_apply());
    assert!(
        protected
            .conflicts
            .iter()
            .any(|message| message.contains("reference"))
    );
    assert!(protected.apply(&external).is_err());
    node_mut(&mut current, &b).visible = false;
    let authored = fixture.plan(&current, &incoming);
    assert!(!authored.can_apply());
    assert!(
        authored
            .conflicts
            .iter()
            .any(|message| message.contains("authored"))
    );
}

#[test]
fn authoring_children_survive_new_source_children_and_block_deleted_parent() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    fixture.record(&mut current);
    let b = node_id(&current, "B");
    let mut user = NodeDocument::new("user-child");
    user.name = Some("User child".into());
    current.nodes.push(user);
    node_mut(&mut current, &b)
        .children
        .push("user-child".into());
    let mut incoming = imported(&["A", "B", "C"]);
    let new_b = node_id(&incoming, "B");
    let c = node_id(&incoming, "C");
    node_mut(&mut incoming, ROOT).children.retain(|id| id != &c);
    node_mut(&mut incoming, &new_b).children.push(c);
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let mut merged = plan.apply(&current).unwrap();
    assert_eq!(node_mut(&mut merged, &b).children.len(), 2);
    assert_eq!(node_mut(&mut merged, &b).children[0], "user-child");
    assert!(!fixture.plan(&current, &imported(&["A"])).can_apply());
}

#[test]
fn tracks_add_and_remove_by_target_property_and_keep_authored_curve_and_startup() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    animate(
        &mut current,
        &[
            ("A", AnimationProperty::Translation),
            ("B", AnimationProperty::Scale),
        ],
    );
    fixture.record(&mut current);
    current
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[0]
        .values = AnimationValues::Vector3(vec![[4.0; 3], [8.0; 3]]);
    current
        .animation
        .players
        .get_mut(ROOT)
        .unwrap()
        .actions
        .get_mut("Walk")
        .unwrap()
        .weight = 0.25;
    let mut incoming = imported(&["B", "C", "A"]);
    animate(
        &mut incoming,
        &[
            ("C", AnimationProperty::Rotation),
            ("A", AnimationProperty::Translation),
        ],
    );
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let merged = plan.apply(&current).unwrap();
    let clip = &merged.animation.clips["model/clip/0"];
    assert_eq!(clip.tracks.len(), 2);
    assert_eq!(
        clip.tracks[0].values,
        AnimationValues::Vector3(vec![[4.0; 3], [8.0; 3]])
    );
    assert_eq!(clip.tracks[1].property, AnimationProperty::Rotation);
    let action = &merged.animation.players[ROOT].actions["Walk"];
    assert!((action.weight - 0.25).abs() < 1.0e-6);
    assert_eq!(action.targets[1], node_id(&merged, "C"));
    assert!(!action.enabled);
    merged.validate().unwrap();
}

#[test]
fn deleting_an_authored_track_conflicts() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    animate(
        &mut current,
        &[
            ("A", AnimationProperty::Translation),
            ("B", AnimationProperty::Scale),
        ],
    );
    fixture.record(&mut current);
    current
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[1]
        .values = AnimationValues::Vector3(vec![[3.0; 3], [7.0; 3]]);
    let mut incoming = imported(&["A", "B"]);
    animate(&mut incoming, &[("A", AnimationProperty::Translation)]);
    let plan = fixture.plan(&current, &incoming);
    assert!(!plan.can_apply());
    assert!(
        plan.conflicts
            .iter()
            .any(|message| message.contains("authored track"))
    );
}

#[test]
fn existing_source_action_is_the_track_anchor_even_if_a_retargeted_action_sorts_first() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    animate(&mut current, &[("A", AnimationProperty::Translation)]);
    fixture.record(&mut current);
    let b = node_id(&current, "B");
    let rest = node_mut(&mut current, &b).transform.clone();
    current.animation.rest_transforms.insert(b.clone(), rest);
    let mut retargeted = current.animation.players[ROOT].actions["Walk"].clone();
    retargeted.targets = vec![b.clone()];
    current
        .animation
        .players
        .get_mut(ROOT)
        .unwrap()
        .actions
        .insert("AAA retargeted".into(), retargeted);
    current.validate().unwrap();
    let mut incoming = imported(&["B", "A"]);
    animate(&mut incoming, &[("A", AnimationProperty::Translation)]);
    let values = AnimationValues::Vector3(vec![[2.0; 3], [4.0; 3]]);
    incoming
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[0]
        .values = values.clone();
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let merged = plan.apply(&current).unwrap();
    assert_eq!(
        merged.animation.clips["model/clip/0"].tracks[0].values,
        values
    );
    assert_eq!(
        merged.animation.players[ROOT].actions["AAA retargeted"].targets,
        vec![b]
    );
    let mut with_new_track = imported(&["B", "A", "C"]);
    animate(
        &mut with_new_track,
        &[
            ("A", AnimationProperty::Translation),
            ("C", AnimationProperty::Rotation),
        ],
    );
    let plan = fixture.plan(&current, &with_new_track);
    assert!(!plan.can_apply());
    assert!(
        plan.conflicts
            .iter()
            .any(|message| message.contains("Cannot infer"))
    );
}

#[test]
fn added_source_nodes_can_share_updated_material_but_external_users_require_review() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    fixture.record(&mut current);
    let mut incoming = imported(&["B", "A", "C"]);
    let a = node_id(&incoming, "A");
    let c = node_id(&incoming, "C");
    let mesh = node_mut(&mut incoming, &a).mesh.clone();
    node_mut(&mut incoming, &c).mesh = mesh.clone();
    let material = &mesh.unwrap().material;
    let AssetDocument::Material(MaterialDocument::Physical(value)) =
        incoming.assets.get_mut(material).unwrap()
    else {
        panic!()
    };
    value.data.parameters.roughness = 0.8;
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let a = node_id(&current, "A");
    let mut outside = NodeDocument::new("outside");
    outside.mesh = node_mut(&mut current, &a).mesh.clone();
    current.nodes.push(outside);
    current.roots.push("outside".into());
    let protected = fixture.plan(&current, &incoming);
    assert!(!protected.can_apply());
    assert!(
        protected
            .conflicts
            .iter()
            .any(|message| message.contains("outside this import"))
    );
}

#[test]
fn inserting_an_alphabetically_earlier_texture_slot_keeps_existing_slot_identity() {
    use myth_scene_io::{TextureDocument, TextureSlotDocument};
    fn texture(document: &mut SceneDocument, slot: &str, id: &str, size: u32) {
        let a = node_id(document, "A");
        let material = node_mut(document, &a)
            .mesh
            .as_ref()
            .unwrap()
            .material
            .clone();
        document.assets.insert(
            id.into(),
            AssetDocument::Texture(TextureDocument::Checkerboard { size, squares: 4 }),
        );
        let AssetDocument::Material(MaterialDocument::Physical(value)) =
            document.assets.get_mut(&material).unwrap()
        else {
            panic!()
        };
        value.data.textures.insert(
            slot.into(),
            TextureSlotDocument {
                asset: Some(id.into()),
                ..Default::default()
            },
        );
    }
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    texture(&mut current, "normal_map", "source/normal-old-index", 64);
    fixture.record(&mut current);
    let mut incoming = imported(&["B", "A"]);
    texture(&mut incoming, "map", "source/color-new-index", 128);
    texture(&mut incoming, "normal_map", "source/normal-new-index", 256);
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let merged = plan.apply(&current).unwrap();
    let material = &merged
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("A"))
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .material;
    let AssetDocument::Material(MaterialDocument::Physical(value)) = &merged.assets[material]
    else {
        panic!()
    };
    assert_eq!(
        value.data.textures["normal_map"].asset.as_deref(),
        Some("source/normal-old-index")
    );
    assert_ne!(
        value.data.textures["map"].asset,
        value.data.textures["normal_map"].asset
    );
    assert_eq!(
        merged.assets["source/normal-old-index"],
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 256,
            squares: 4
        })
    );
}

#[test]
fn legacy_anonymous_duplicate_and_split_identities_are_never_index_matched() {
    let fixture = Fixture::new();
    let original = imported(&["A", "B"]);
    assert!(reimport::plan_from_import(&original, ROOT, &original, &fixture.directory).is_err());
    for variant in 0..3 {
        let mut ambiguous = original.clone();
        match variant {
            0 => ambiguous.nodes[1].name = None,
            1 => ambiguous.nodes[2].name = Some("A".into()),
            _ => ambiguous.nodes[1].split_primitive = true,
        }
        fixture.record(&mut ambiguous);
        assert!(
            reimport::imports(&ambiguous)[0]
                .unsupported_reason
                .is_some()
        );
        assert!(!fixture.plan(&ambiguous, &original).can_apply());
    }
}

#[test]
fn morph_indices_without_persisted_target_identity_are_explicitly_unsupported() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    let a = node_id(&current, "A");
    current.animation.morph_weights.insert(a, vec![0.3, 0.7]);
    fixture.record(&mut current);
    assert!(
        reimport::imports(&current)[0]
            .unsupported_reason
            .as_ref()
            .unwrap()
            .contains("Morph target identities")
    );
    let plan = fixture.plan(&current, &imported(&["B", "A"]));
    assert!(!plan.can_apply());
    assert!(
        plan.conflicts
            .iter()
            .any(|message| message.contains("Morph"))
    );
}

#[test]
fn source_joint_reordering_is_supported_unless_authored_skeleton_values_would_be_misbound() {
    use myth_scene_io::{SkeletonDocument, SkinBindMode, SkinDocument};
    fn rig(document: &mut SceneDocument, names: &[&str]) {
        let bones: Vec<_> = names.iter().map(|name| node_id(document, name)).collect();
        let mesh = node_id(document, "A");
        document.animation.skeletons.insert(
            "model/skeleton/0".into(),
            SkeletonDocument {
                name: "Rig".into(),
                inverse_bind_matrices: vec![glam::Mat4::IDENTITY.to_cols_array(); bones.len()],
                bones,
                root_bone_index: 0,
            },
        );
        document.animation.skins.insert(
            mesh,
            SkinDocument {
                skeleton: "model/skeleton/0".into(),
                bind_mode: SkinBindMode::Attached,
                bind_matrix_inv: glam::Mat4::IDENTITY.to_cols_array(),
            },
        );
        document.validate().unwrap();
    }
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    rig(&mut current, &["A", "B"]);
    fixture.record(&mut current);
    let a = node_id(&current, "A");
    let b = node_id(&current, "B");
    let mut incoming = imported(&["B", "A"]);
    rig(&mut incoming, &["B", "A"]);
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(
        plan.apply(&current).unwrap().animation.skeletons["model/skeleton/0"].bones,
        vec![b, a]
    );
    current
        .animation
        .skeletons
        .get_mut("model/skeleton/0")
        .unwrap()
        .inverse_bind_matrices[0][12] = 3.0;
    let protected = fixture.plan(&current, &incoming);
    assert!(!protected.can_apply());
    assert!(
        protected
            .conflicts
            .iter()
            .any(|message| message.contains("inverse-bind"))
    );
}

#[test]
fn stale_scene_and_source_bytes_invalidate_review_and_relink_keeps_baseline() {
    let fixture = Fixture::new();
    let mut current = imported(&["A", "B"]);
    fixture.record(&mut current);
    let plan = fixture.plan(&current, &current);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let mut changed = current.clone();
    changed.nodes[0].visible = false;
    assert!(plan.apply(&changed).is_err());
    std::fs::write(&fixture.source, b"{\"asset\":{\"version\":\"2.0\"}}").unwrap();
    assert!(plan.apply(&current).is_err());
    let replacement = fixture.directory.join("replacement.gltf");
    std::fs::write(&replacement, b"{}").unwrap();
    reimport::relink_sources(
        &mut current,
        fixture.source.to_str().unwrap(),
        &replacement,
        &fixture.directory,
    )
    .unwrap();
    assert_eq!(reimport::imports(&current)[0].source, replacement);
    assert!(
        fixture
            .plan(&current, &imported(&["B", "A", "C"]))
            .can_apply()
    );

    // Observe a real directory alias while the source exists, then delete the
    // source before relinking. Lexical path equality cannot repair both the
    // import record and canonical baseline in these two directions.
    #[cfg(any(unix, windows))]
    {
        let real = fixture.directory.join("real-source-parent");
        let alias = fixture.directory.join("source-parent-alias");
        std::fs::create_dir(&real).unwrap();
        let source = real.join("aliased.gltf");
        std::fs::write(&source, b"{}").unwrap();
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&real, &alias);
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&real, &alias);
        if let Err(error) = linked {
            #[cfg(windows)]
            if error.kind() == std::io::ErrorKind::PermissionDenied
                || error.raw_os_error() == Some(1314)
            {
                eprintln!("E02_RELINK_ALIAS_SKIPPED real_directory_symlink_unavailable: {error}");
                return;
            }
            panic!("E02_RELINK_ALIAS_SETUP_FAILURE: {error}");
        }
        let alias_source = alias.join("aliased.gltf");
        let canonical_source = std::fs::canonicalize(&source).unwrap();
        assert!(
            std::fs::symlink_metadata(&alias)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            std::fs::canonicalize(&alias_source).unwrap(),
            canonical_source
        );
        assert_ne!(alias_source, canonical_source);
        let mut document = imported(&["A"]);
        let geometry_id = format!("{ROOT}/geometry/0");
        document.assets.insert(
            geometry_id.clone(),
            AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                uri: canonical_source.to_string_lossy().replace('\\', "/"),
                node_index: 0,
            }),
        );
        reimport::record_import(&mut document, ROOT, &alias_source, &fixture.directory).unwrap();
        assert_eq!(reimport::imports(&document)[0].source, alias_source);
        let before: SceneDocument = serde_json::from_value(
            document.editor_metadata["myth.reimport.v1"][ROOT]["baseline"].clone(),
        )
        .unwrap();
        assert_eq!(before.assets[&geometry_id], document.assets[&geometry_id]);
        std::fs::remove_file(&source).unwrap();
        assert!(!alias_source.exists() && !canonical_source.exists());
        eprintln!("E02_RELINK_ALIAS_SUPPORTED actual_directory_alias=true source_missing=true");
        let mut failures = Vec::new();
        for (label, old) in [("alias", &alias_source), ("canonical", &canonical_source)] {
            let mut repaired = document.clone();
            reimport::relink_sources(
                &mut repaired,
                old.to_str().unwrap(),
                &replacement,
                &fixture.directory,
            )
            .unwrap();
            let baseline: SceneDocument = serde_json::from_value(
                repaired.editor_metadata["myth.reimport.v1"][ROOT]["baseline"].clone(),
            )
            .unwrap();
            let mut expected_baseline = before.clone();
            expected_baseline.assets.insert(
                geometry_id.clone(),
                AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                    uri: replacement.to_string_lossy().replace('\\', "/"),
                    node_index: 0,
                }),
            );
            let record_updated = reimport::imports(&repaired)[0].source == replacement;
            let baseline_updated = baseline == expected_baseline;
            let mut authoring = repaired.clone();
            authoring.editor_metadata = document.editor_metadata.clone();
            let authoring_unchanged = authoring == document;
            eprintln!(
                "E02_RELINK_ALIAS_CASE old={label} record_updated={record_updated} baseline_updated={baseline_updated} authoring_unchanged={authoring_unchanged}"
            );
            if !record_updated || !baseline_updated || !authoring_unchanged {
                failures.push(label);
            }
        }
        // Remove only the alias entry; Fixture owns and cleans the real parent.
        #[cfg(unix)]
        std::fs::remove_file(&alias).unwrap();
        #[cfg(windows)]
        std::fs::remove_dir(&alias).unwrap();
        assert!(
            failures.is_empty(),
            "E02_RELINK_ALIAS_BEHAVIOR_FAILURES {failures:?}"
        );
        eprintln!("E02_RELINK_ALIAS_DONE cases=2 actual_directory_alias=true source_missing=true");
    }
    #[cfg(not(any(unix, windows)))]
    eprintln!("E02_RELINK_ALIAS_SKIPPED platform_has_no_directory_alias_fixture");
}

#[test]
fn pruning_retains_child_deletion_baselines_and_removes_only_missing_import_roots() {
    let fixture = Fixture::new();
    let mut document = imported(&["A", "B"]);
    fixture.record(&mut document);
    document
        .editor_metadata
        .insert("another-tool".into(), serde_json::json!({"retained": true}));
    let baseline = document.editor_metadata.clone();
    let b = node_id(&document, "B");
    document.nodes.retain(|node| node.id != b);
    node_mut(&mut document, ROOT).children.retain(|id| id != &b);
    reimport::prune_missing_imports(&mut document).unwrap();
    assert_eq!(document.editor_metadata, baseline);
    document.nodes.clear();
    document.roots.clear();
    document.assets.clear();
    reimport::prune_missing_imports(&mut document).unwrap();
    assert!(reimport::imports(&document).is_empty());
    assert_eq!(
        document.editor_metadata["another-tool"],
        serde_json::json!({"retained": true})
    );
    assert_eq!(document.editor_metadata.len(), 1);
}

#[test]
fn pruning_existing_roots_does_not_decode_large_baseline_payloads() {
    let mut document = imported(&["A"]);
    // A sentinel that cannot deserialize into ImportRecord makes any accidental
    // deep parse fail. The frequent no-removal path only needs root keys.
    document.editor_metadata.insert(
        "myth.reimport.v1".into(),
        serde_json::json!({"model": {"baseline": "not parsed by pruning"}}),
    );
    let before = document.editor_metadata.clone();
    reimport::prune_missing_imports(&mut document).unwrap();
    assert_eq!(document.editor_metadata, before);
}

#[test]
fn compact_baselines_keep_curve_fingerprints_without_duplicating_samples() {
    let fixture = Fixture::new();
    let mut document = imported(&["A"]);
    animate(&mut document, &[("A", AnimationProperty::Translation)]);
    let clip = document.animation.clips.get_mut("model/clip/0").unwrap();
    clip.duration = 256.0;
    clip.tracks[0].times = (0_u16..8192).map(|index| f32::from(index) / 32.0).collect();
    clip.tracks[0].values = AnimationValues::Vector3(vec![[0.1, 0.2, -0.3]; 8192]);
    let original = document.clone();
    let compact = serde_json::to_vec(&original).unwrap();
    fixture.record(&mut document);

    let record = &document.editor_metadata["myth.reimport.v1"][ROOT];
    assert_eq!(record["version"], 3);
    assert_eq!(
        record["curve_hashes"]["model/clip/0"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let decoded: SceneDocument = serde_json::from_value(record["baseline"].clone()).unwrap();
    assert_eq!(
        decoded.animation.clips["model/clip/0"].tracks[0]
            .times
            .len(),
        1
    );
    assert_eq!(document.animation, original.animation);
    let metadata_bytes = serde_json::to_vec(&document.editor_metadata).unwrap().len();
    assert!(
        metadata_bytes < compact.len() / 4,
        "{metadata_bytes} vs {}",
        compact.len()
    );
    let plan = fixture.plan(&document, &original);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(plan.apply(&document).unwrap().animation, original.animation);
}

#[test]
fn legacy_full_baselines_and_compressed_baselines_merge_the_same_authored_curves() {
    let fixture = Fixture::new();
    let mut original = imported(&["A", "B"]);
    animate(
        &mut original,
        &[
            ("A", AnimationProperty::Translation),
            ("B", AnimationProperty::Translation),
        ],
    );
    let mut current = original.clone();
    fixture.record(&mut current);
    let AnimationValues::Vector3(values) = &mut current
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[0]
        .values
    else {
        panic!("translation curve")
    };
    values[1] = [7.25, -0.1, 3.0];
    current.nodes[1].visible = false;
    let mut incoming = original.clone();
    let AnimationValues::Vector3(values) = &mut incoming
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[1]
        .values
    else {
        panic!("translation curve")
    };
    values[1] = [0.125, 4.0, -2.0];
    let compressed_plan = fixture.plan(&current, &incoming);
    assert!(
        compressed_plan.can_apply(),
        "{:?}",
        compressed_plan.conflicts
    );
    let compressed_result = compressed_plan.apply(&current).unwrap();

    let mut legacy = current.clone();
    let record = &mut legacy.editor_metadata.get_mut("myth.reimport.v1").unwrap()[ROOT];
    record["version"] = serde_json::json!(1);
    record["baseline"] = serde_json::to_value(&original).unwrap();
    let legacy_plan = fixture.plan(&legacy, &incoming);
    assert!(legacy_plan.can_apply(), "{:?}", legacy_plan.conflicts);
    assert_eq!(
        legacy_plan.preserved_overrides,
        compressed_plan.preserved_overrides
    );
    let legacy_result = legacy_plan.apply(&legacy).unwrap();
    assert_eq!(legacy_result, compressed_result);
    assert_eq!(
        legacy_result.editor_metadata["myth.reimport.v1"][ROOT]["version"],
        3
    );
    assert_eq!(
        legacy_result.animation.clips["model/clip/0"].tracks[0],
        current.animation.clips["model/clip/0"].tracks[0],
    );
    assert_eq!(
        legacy_result.animation.clips["model/clip/0"].tracks[1],
        incoming.animation.clips["model/clip/0"].tracks[1],
    );
    legacy_v2(&mut legacy, &original);
    let plan = fixture.plan(&legacy, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(plan.apply(&legacy).unwrap(), compressed_result);
}

fn legacy_v2(document: &mut SceneDocument, original: &SceneDocument) {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(original).unwrap();
    let compressed = zstd::stream::encode_all(bytes.as_slice(), 3).unwrap();
    let record = &mut document
        .editor_metadata
        .get_mut("myth.reimport.v1")
        .unwrap()[ROOT];
    record["version"] = serde_json::json!(2);
    record.as_object_mut().unwrap().remove("curve_hashes");
    record["baseline"] = serde_json::json!({
        "encoding": "zstd+base64+typed-json", "uncompressed_bytes": bytes.len(),
        "sha256": format!("{:x}", Sha256::digest(&bytes)),
        "data": base64::engine::general_purpose::STANDARD.encode(compressed),
    });
}

#[test]
fn summaries_and_source_guards_do_not_decode_baselines() {
    let fixture = Fixture::new();
    let mut document = imported(&["A"]);
    fixture.record(&mut document);
    document
        .editor_metadata
        .get_mut("myth.reimport.v1")
        .unwrap()[ROOT]["baseline"] =
        serde_json::json!("sentinel: baseline decoder must not run here");
    let summary = reimport::imports(&document);
    assert_eq!(summary.len(), 1);
    assert_eq!(summary[0].source, fixture.source);
    reimport::validate_source_layout(&document).unwrap();
    assert!(
        reimport::plan_from_import(&document, ROOT, &imported(&["A"]), &fixture.directory).is_err()
    );
}

#[test]
fn curve_fingerprints_preserve_signed_zero_equality_and_reject_missing_receipts() {
    let fixture = Fixture::new();
    let mut original = imported(&["A"]);
    animate(&mut original, &[("A", AnimationProperty::Translation)]);
    let mut current = original.clone();
    fixture.record(&mut current);
    let AnimationValues::Vector3(values) = &mut current
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[0]
        .values
    else {
        panic!("translation")
    };
    values[0][0] = -0.0;
    let mut incoming = original.clone();
    let AnimationValues::Vector3(values) = &mut incoming
        .animation
        .clips
        .get_mut("model/clip/0")
        .unwrap()
        .tracks[0]
        .values
    else {
        panic!("translation")
    };
    values[1][0] = 2.5;
    let plan = fixture.plan(&current, &incoming);
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(
        plan.apply(&current).unwrap().animation.clips,
        incoming.animation.clips
    );
    current.editor_metadata.get_mut("myth.reimport.v1").unwrap()[ROOT]["curve_hashes"] =
        serde_json::json!({});
    assert!(reimport::plan_from_import(&current, ROOT, &incoming, &fixture.directory).is_err());
}

#[test]
fn invalid_compressed_envelopes_fail_without_mutating_authoring() {
    let fixture = Fixture::new();
    let mut document = imported(&["A"]);
    fixture.record(&mut document);
    legacy_v2(&mut document, &imported(&["A"]));
    let incoming = imported(&["A"]);
    for (field, value, expected) in [
        ("encoding", serde_json::json!("unknown-format"), "encoding"),
        ("data", serde_json::json!("!invalid base64!"), "base64"),
        (
            "data",
            serde_json::json!("bm90IGEgenN0ZCBmcmFtZQ=="),
            "compression",
        ),
        ("sha256", serde_json::json!("0".repeat(64)), "digest"),
        ("uncompressed_bytes", serde_json::json!(1), "length"),
        ("uncompressed_bytes", serde_json::json!(0), "size limit"),
        (
            "uncompressed_bytes",
            serde_json::json!(64_u64 * 1024 * 1024 + 1),
            "size limit",
        ),
    ] {
        let mut invalid = document.clone();
        invalid.editor_metadata.get_mut("myth.reimport.v1").unwrap()[ROOT]["baseline"][field] =
            value;
        let before = invalid.clone();
        let error = reimport::plan_from_import(&invalid, ROOT, &incoming, &fixture.directory)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{field}: {error}");
        assert_eq!(invalid, before);
    }
}

#[test]
fn a_compressed_stream_cannot_expand_past_its_declared_bound() {
    let fixture = Fixture::new();
    let mut document = imported(&["A"]);
    fixture.record(&mut document);
    legacy_v2(&mut document, &imported(&["A"]));
    let compressed = zstd::stream::encode_all(vec![b' '; 1024 * 1024].as_slice(), 3).unwrap();
    assert!(compressed.len() < 1024);
    let envelope = &mut document
        .editor_metadata
        .get_mut("myth.reimport.v1")
        .unwrap()[ROOT]["baseline"];
    // The first 65 decoded bytes suffice to reject a stream claiming 64 bytes.
    // The declared size is checked before JSON parsing or digest verification.
    envelope["uncompressed_bytes"] = serde_json::json!(64);
    envelope["data"] =
        serde_json::json!(base64::engine::general_purpose::STANDARD.encode(compressed));
    let error = reimport::plan_from_import(&document, ROOT, &imported(&["A"]), &fixture.directory)
        .unwrap_err()
        .to_string();
    assert!(error.contains("decoded length"), "{error}");
}

#[test]
fn metadata_survives_json_runtime_snapshot_and_save_as_without_engine_editor_dependency() {
    let fixture = Fixture::new();
    let mut document = imported(&["A", "B"]);
    fixture.record(&mut document);
    let expected = document.editor_metadata.clone();
    assert_eq!(
        SceneDocument::from_json(&document.to_json().unwrap())
            .unwrap()
            .editor_metadata,
        expected
    );
    let mut loaded = pollster::block_on(document.instantiate(&fixture.directory)).unwrap();
    assert_eq!(loaded.snapshot().unwrap().editor_metadata, expected);
    let subfolder = fixture.directory.join("saved");
    std::fs::create_dir(&subfolder).unwrap();
    let path = subfolder.join("scene.myth-scene.json");
    loaded.save_to_file(&path).unwrap();
    assert_eq!(
        SceneDocument::read_from_file(path).unwrap().editor_metadata,
        expected
    );
}

fn write_gltf(path: &Path, names: &[&str]) {
    let nodes: Vec<_> = names
        .iter()
        .map(|name| serde_json::json!({"name": name}))
        .collect();
    let roots: Vec<_> = (0..names.len()).collect();
    std::fs::write(
        path,
        serde_json::to_vec(&serde_json::json!({
            "asset": {"version": "2.0"}, "nodes": nodes,
            "scenes": [{"nodes": roots}], "scene": 0,
        }))
        .unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn ordinary_source_parameter_changes_do_not_block_authoring_reload() {
    let fixture = Fixture::new();
    write_gltf(&fixture.source, &["A", "B"]);
    let mut document = SceneDocument::new();
    document
        .import_gltf(fixture.source.to_str().unwrap(), &fixture.directory, ROOT)
        .await
        .unwrap();
    fixture.record(&mut document);
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&fixture.source).unwrap()).unwrap();
    json["nodes"][0]["translation"] = serde_json::json!([1.0, 2.0, 3.0]);
    json["materials"] = serde_json::json!([{"pbrMetallicRoughness": {"roughnessFactor": 0.2}}]);
    std::fs::write(&fixture.source, serde_json::to_vec(&json).unwrap()).unwrap();
    reimport::validate_source_layout(&document).unwrap();
    myth_editor::scene::workflow::instantiate_document(&document, &fixture.directory)
        .await
        .unwrap();
}

#[tokio::test]
async fn changed_source_layout_blocks_historical_indices_but_reviewed_candidate_can_load() {
    let fixture = Fixture::new();
    write_gltf(&fixture.source, &["A", "B"]);
    let mut document = SceneDocument::new();
    document
        .import_gltf(fixture.source.to_str().unwrap(), &fixture.directory, ROOT)
        .await
        .unwrap();
    fixture.record(&mut document);
    let a = node_id(&document, "A");
    write_gltf(&fixture.source, &["B", "Added", "A"]);
    let error = reimport::validate_source_layout(&document)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Source layout changed"));
    assert!(
        myth_editor::scene::workflow::instantiate_document(&document, &fixture.directory)
            .await
            .is_err()
    );
    let plan = reimport::prepare(&document, ROOT, &fixture.directory)
        .await
        .unwrap();
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    let candidate = plan.apply(&document).unwrap();
    assert_eq!(node_id(&candidate, "A"), a);
    reimport::validate_source_layout(&candidate).unwrap();
    myth_editor::scene::workflow::instantiate_document(&candidate, &fixture.directory)
        .await
        .unwrap();
    // The old authoring document is what Undo would try to reconstruct. It must
    // remain rejected while the source uses its newly reordered index layout.
    assert!(reimport::validate_source_layout(&document).is_err());
}

#[tokio::test]
async fn real_gltf_prepare_uses_source_names_across_index_reordering_and_add_delete() {
    let fixture = Fixture::new();
    write_gltf(&fixture.source, &["A", "B", "Removed"]);
    let mut document = SceneDocument::new();
    document
        .import_gltf(fixture.source.to_str().unwrap(), &fixture.directory, ROOT)
        .await
        .unwrap();
    fixture.record(&mut document);
    let a = node_id(&document, "A");
    let b = node_id(&document, "B");
    node_mut(&mut document, &a).name = Some("User title".into());
    write_gltf(&fixture.source, &["B", "Added", "A"]);
    let plan = reimport::prepare(&document, ROOT, &fixture.directory)
        .await
        .unwrap();
    assert!(plan.can_apply(), "{:?}", plan.conflicts);
    assert_eq!(plan.added_nodes.len(), 1);
    assert_eq!(plan.removed_nodes.len(), 1);
    let result = plan.apply(&document).unwrap();
    assert_eq!(node_id(&result, "User title"), a);
    assert_eq!(node_id(&result, "B"), b);
    assert!(
        result
            .nodes
            .iter()
            .all(|node| node.name.as_deref() != Some("Removed"))
    );
}
