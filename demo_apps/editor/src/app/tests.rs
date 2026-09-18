//! Regressions for frontend input and authoring transaction coordination.

use super::TaskResult;
use super::editing::{
    AuthoringRuntimeInstall, install_authoring_runtime, pose_after_animation_edit, prepare_preview,
};
use super::lifecycle::shortcuts;
use crate::animation::pose as animation_pose;
use crate::animation::pose::PoseSession;
use crate::animation::preview::PreviewCommand;
use crate::scene::session::EditorSession;
use crate::scene::workflow;
use crate::ui::TransformMode;
use crate::ui::UiAction;
use crate::ui::UiState;
use egui::Key;
use egui::Modifiers;
use myth::resources::Input;
use myth::scene_io::LoadedScene;
use std::path::PathBuf;
use std::sync::Arc;

use myth::scene_io::{NodeDocument, SceneDocument};

#[test]
fn project_wizard_is_harmless_but_confirmed_creation_protects_scene_and_project() {
    use super::Intent;
    use crate::project::manager::{CreateProjectDraft, ProjectTemplate};

    let wizard = Intent::NewProject(None);
    assert!(!wizard.leaves_project());
    assert!(!wizard.replaces_scene());
    let request = CreateProjectDraft::new(&std::env::temp_dir(), ProjectTemplate::Empty).request();
    let intent = Intent::CreateProject(request.clone());
    assert!(intent.leaves_project());
    assert!(intent.replaces_scene());
    let pending_after_save = intent.clone();
    assert!(matches!(pending_after_save, Intent::CreateProject(value) if value == request));
}

#[test]
fn opening_a_directory_routes_through_project_unsaved_protection() {
    use super::Intent;
    use super::files::{is_project_path, open_intent};

    let root =
        std::env::temp_dir().join(format!("myth-editor-open-project-{}", uuid::Uuid::new_v4()));
    // A directory name may resemble an asset extension; its meaning is still a project folder.
    let project = root.join("项目.glb");
    std::fs::create_dir_all(&project).unwrap();
    assert!(is_project_path(&project));
    let intent = open_intent(project.clone());
    assert!(matches!(&intent, Intent::OpenProject(Some(path)) if path == &project));
    assert!(intent.leaves_project());
    assert!(intent.replaces_scene());

    let manifest = root.join("Legacy.MYTH-PROJECT.JSON");
    assert!(
        matches!(open_intent(manifest.clone()), Intent::OpenProject(Some(path)) if path == manifest)
    );
    let scene = root.join("scene.mythscene");
    assert!(matches!(open_intent(scene.clone()), Intent::Open(Some(path)) if path == scene));
    assert!(!is_project_path(&root.join("scene.json")));
    std::fs::remove_dir(project).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn transform_shortcuts_require_an_editing_viewport() {
    for (playing, viewport_active, changes) in [
        (false, true, true),
        (false, false, false),
        (true, true, false),
    ] {
        let context = egui::Context::default();
        let mut state = UiState::default();
        let _ = context.run_ui(
            egui::RawInput {
                events: [Key::E, Key::F]
                    .into_iter()
                    .map(|key| egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    })
                    .collect(),
                ..Default::default()
            },
            |_| {
                let actions = shortcuts(&context, playing, viewport_active, &mut state);
                assert_eq!(state.mode == TransformMode::Rotate, changes);
                assert_eq!(
                    actions
                        .iter()
                        .any(|action| matches!(action, UiAction::FrameSelected)),
                    changes
                );
            },
        );
    }
}

#[test]
fn timeline_focus_keeps_global_undo_redo_and_save_shortcuts_available() {
    let context = egui::Context::default();
    let mut state = UiState::default();
    for key in [Key::Z, Key::Y, Key::S] {
        let _ = context.run_ui(egui::RawInput::default(), |ui| {
            ui.allocate_response(egui::vec2(200.0, 80.0), egui::Sense::click_and_drag())
                .request_focus();
        });
        let mut actions = Vec::new();
        let _ = context.run_ui(
            egui::RawInput {
                modifiers: Modifiers::COMMAND,
                events: vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::COMMAND,
                }],
                ..Default::default()
            },
            |ui| {
                ui.allocate_response(egui::vec2(200.0, 80.0), egui::Sense::click_and_drag());
                assert!(!context.text_edit_focused());
                actions = shortcuts(&context, false, false, &mut state);
            },
        );
        assert!(matches!(
            (key, actions.as_slice()),
            (Key::Z, [UiAction::Undo]) | (Key::Y, [UiAction::Redo]) | (Key::S, [UiAction::Save])
        ));
    }
}

#[tokio::test]
async fn shot_save_undo_redo_keep_runtime_identity_and_metadata_bindings_in_sync() {
    use crate::previs::document::{PrevisDocument, Shot, write};

    let mut session = EditorSession::new(PathBuf::from(".")).unwrap();
    session
        .document
        .editor_metadata
        .insert("another-tool".into(), serde_json::json!({"keep": true}));
    let before = session.document.clone();
    let mut loaded = workflow::instantiate_document(&before, &session.asset_base)
        .await
        .unwrap();
    let scene_id = loaded.scene.id();
    let node_handles = loaded.bindings.nodes.clone();
    let target = session.selected.clone().unwrap();
    let mesh = loaded.scene.mesh(node_handles[&target]).unwrap();
    let mesh_handles = (mesh.geometry, mesh.material);
    let shot = Shot {
        camera: before.active_camera.clone().unwrap(),
        ..Default::default()
    };
    let after = write(
        &before,
        &PrevisDocument {
            shots: vec![shot],
            ..Default::default()
        },
    )
    .unwrap();
    session.apply_document("Save Shot", after.clone()).unwrap();
    let install = |from: &SceneDocument, to: &SceneDocument, loaded: &mut LoadedScene| {
        assert_eq!(
            install_authoring_runtime(from, to, loaded),
            AuthoringRuntimeInstall::Properties
        );
        assert_eq!(loaded.scene.id(), scene_id);
        assert_eq!(loaded.bindings.nodes, node_handles);
        assert_eq!(loaded.bindings.editor_metadata, to.editor_metadata);
        assert_eq!(
            loaded.bindings.editor_metadata["another-tool"],
            serde_json::json!({"keep": true})
        );
        let mesh = loaded.scene.mesh(node_handles[&target]).unwrap();
        assert_eq!((mesh.geometry, mesh.material), mesh_handles);
        assert_eq!(loaded.bindings.animation, before.animation);
    };
    install(&before, &session.document, &mut loaded);
    assert!(session.undo());
    assert_eq!(session.document, before);
    install(&after, &session.document, &mut loaded);
    assert!(session.redo());
    assert_eq!(session.document, after);
    install(&before, &session.document, &mut loaded);
}

#[tokio::test]
async fn authoring_dispatch_keeps_recording_and_deleted_action_undo_in_place_without_pose() {
    use crate::animation::authoring::TrsChannels;
    use crate::animation::authoring::create_transform_clip;
    use crate::animation::authoring::record_transform;
    use crate::animation::authoring::remove_action;

    let mut session = EditorSession::new(PathBuf::from(".")).unwrap();
    let target = session
        .document
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Box"))
        .unwrap()
        .id
        .clone();
    let document = create_transform_clip(&session.document, &target, TrsChannels::TR).unwrap();
    session
        .apply_document("Create animation", document)
        .unwrap();
    let action = session.document.animation.players[&target]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    let original = session.document.clone();
    let mut loaded = workflow::instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    let scene_id = loaded.scene.id();
    let nodes = loaded.bindings.nodes.clone();
    let mesh = loaded.scene.mesh(nodes[&target]).unwrap();
    let (geometry, material) = (mesh.geometry, mesh.material);
    let geometry_identity = loaded
        .assets
        .geometries
        .get_entry_with_identity(geometry)
        .unwrap();
    let material_identity = loaded
        .assets
        .materials
        .get_entry_with_identity(material)
        .unwrap();
    let authored = original
        .nodes
        .iter()
        .find(|node| node.id == target)
        .unwrap()
        .transform
        .clone();

    // This is the same no-pose dispatch called by EditorApp::install_candidate.
    // It is synchronous and cannot create a new pose runtime or reopen assets.
    let install = |before: &SceneDocument, after: &SceneDocument, loaded: &mut LoadedScene| {
        assert_eq!(
            install_authoring_runtime(before, after, loaded),
            AuthoringRuntimeInstall::Animation
        );
        assert_eq!(loaded.bindings.animation, after.animation);
        assert_eq!(loaded.scene.id(), scene_id);
        assert_eq!(loaded.bindings.nodes, nodes);
        let actual_geometry = loaded
            .assets
            .geometries
            .get_entry_with_identity(geometry)
            .unwrap();
        let actual_material = loaded
            .assets
            .materials
            .get_entry_with_identity(material)
            .unwrap();
        assert!(Arc::ptr_eq(&actual_geometry.0, &geometry_identity.0));
        assert!(Arc::ptr_eq(&actual_material.0, &material_identity.0));
        assert_eq!(
            (actual_geometry.1, actual_geometry.2),
            (geometry_identity.1, geometry_identity.2)
        );
        assert_eq!(
            (actual_material.1, actual_material.2),
            (material_identity.1, material_identity.2)
        );
        assert_eq!(
            myth_scene_io::TransformDocument::from_runtime(
                &loaded.scene.node(nodes[&target]).unwrap().transform
            )
            .unwrap(),
            authored,
            "Undo must retain the authored pose rather than sample restored startup actions"
        );
    };

    let mut recorded_pose = authored.clone();
    recorded_pose.translation = [5.0, 2.0, 3.0];
    let recorded = record_transform(
        &original,
        &target,
        &action,
        &target,
        2.0,
        &recorded_pose,
        TrsChannels::TR,
    )
    .unwrap();
    session
        .apply_document("Record pose", recorded.clone())
        .unwrap();
    install(&original, &session.document, &mut loaded);

    // End pose, then undo/redo a recorded frame through the ordinary path.
    assert!(session.undo());
    assert_eq!(session.document, original);
    install(&recorded, &session.document, &mut loaded);
    assert!(session.redo());
    assert_eq!(session.document, recorded);
    install(&original, &session.document, &mut loaded);

    // Removing the active action ends pose mode. Undo must still use the
    // animation update, despite no authoring pose remaining in the app.
    let removed = remove_action(&recorded, &target, &action, true).unwrap();
    session
        .apply_document("Delete animation", removed.clone())
        .unwrap();
    install(&recorded, &session.document, &mut loaded);
    assert!(
        loaded.scene.animation_mixers[nodes[&target]]
            .get_action(&action)
            .is_none()
    );
    assert!(session.undo());
    assert_eq!(session.document, recorded);
    install(&removed, &session.document, &mut loaded);
    assert!(
        loaded.scene.animation_mixers[nodes[&target]]
            .get_action(&action)
            .is_some()
    );
    assert!(session.redo());
    assert_eq!(session.document, removed);
    install(&recorded, &session.document, &mut loaded);
}

#[tokio::test]
async fn group_and_lock_toggles_and_undo_keep_live_scene_and_gpu_asset_handles() {
    let mut session = EditorSession::new(PathBuf::from(".")).unwrap();
    let node = session.selected.clone().unwrap();
    let mut loaded = workflow::instantiate_document(&session.document, &session.asset_base)
        .await
        .unwrap();
    let scene_id = loaded.scene.id();
    let nodes = loaded.bindings.nodes.clone();
    let mesh = loaded.scene.mesh(nodes[&node]).unwrap();
    let handles = (mesh.geometry, mesh.material);
    for operation in 0..4 {
        let before = session.document.clone();
        match operation {
            0 => {
                session.set_select_as_unit(&node, true).unwrap();
            }
            1 => {
                session.set_node_locked(&node, true).unwrap();
            }
            2 => {
                assert!(session.undo());
            }
            _ => {
                assert!(session.redo());
            }
        }
        assert_eq!(
            install_authoring_runtime(&before, &session.document, &mut loaded),
            AuthoringRuntimeInstall::Properties
        );
        assert_eq!(loaded.scene.id(), scene_id);
        assert_eq!(loaded.bindings.nodes, nodes);
        assert_eq!(
            loaded.bindings.editor_metadata,
            session.document.editor_metadata
        );
        let mesh = loaded.scene.mesh(nodes[&node]).unwrap();
        assert_eq!((mesh.geometry, mesh.material), handles);
    }
}

#[tokio::test]
async fn authoring_dispatch_preserves_property_patch_and_structural_rebuild_paths() {
    let before = disabled_animation();
    let mut loaded = workflow::instantiate_document(&before, std::path::Path::new("."))
        .await
        .unwrap();
    let mut renamed = before.clone();
    renamed.nodes[0].name = Some("Camera target".into());
    assert_eq!(
        install_authoring_runtime(&before, &renamed, &mut loaded),
        AuthoringRuntimeInstall::Properties
    );
    let current = animation_pose::pose_document(&renamed, &loaded);
    let mut structural = renamed.clone();
    structural.nodes.push(NodeDocument::new("new node"));
    structural.roots.push("new node".into());
    assert_eq!(
        install_authoring_runtime(&renamed, &structural, &mut loaded),
        AuthoringRuntimeInstall::Rebuild
    );
    assert_eq!(animation_pose::pose_document(&renamed, &loaded), current);
}

#[test]
fn pose_selection_follows_duplicate_and_rename_and_exits_after_removal() {
    let source = disabled_animation();
    let current = PoseSession::new("target", "Rotation", 2.0);
    let renamed =
        crate::animation::authoring::rename_action(&source, "target", "Rotation", "Camera move")
            .unwrap();
    let resumed = pose_after_animation_edit(&source, &renamed, Some(&current)).unwrap();
    assert_eq!(resumed.action, "Camera move");
    assert_eq!(resumed.time.to_bits(), current.time.to_bits());
    let duplicated =
        crate::animation::authoring::duplicate_action(&source, "target", "Rotation").unwrap();
    let resumed = pose_after_animation_edit(&source, &duplicated, Some(&current)).unwrap();
    assert_ne!(resumed.action, current.action);
    assert_eq!(resumed.time.to_bits(), current.time.to_bits());
    assert_ne!(
        duplicated.animation.players["target"].actions[&resumed.action].clip,
        source.animation.players["target"].actions["Rotation"].clip
    );
    let removed =
        crate::animation::authoring::remove_action(&source, "target", "Rotation", true).unwrap();
    assert!(pose_after_animation_edit(&source, &removed, Some(&current)).is_none());
}

fn disabled_animation() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("target"));
    document.roots.push("target".into());
    let mut document = crate::animation::editor::create_rotation_clip(&document, "target").unwrap();
    document
        .animation
        .players
        .get_mut("target")
        .unwrap()
        .actions
        .get_mut("Rotation")
        .unwrap()
        .enabled = false;
    document
}

#[tokio::test]
async fn initial_action_is_playable_before_async_preview_is_installed() {
    let document = disabled_animation();
    let result = prepare_preview(
        &document,
        std::path::Path::new("."),
        Some(PreviewCommand::PlayAction {
            player: "target".into(),
            action: "Rotation".into(),
        }),
    )
    .await
    .unwrap();
    let TaskResult::Preview {
        mut loaded,
        mut controller,
    } = result
    else {
        panic!("expected fully prepared preview");
    };
    assert!(controller.status(&loaded).actions["target"]["Rotation"].enabled);
    controller.advance(&mut loaded, &Input::default(), 0.1);
    assert!(controller.status(&loaded).actions["target"]["Rotation"].time > 0.0);
    assert_eq!(loaded.bindings.animation, document.animation);

    let result = prepare_preview(&document, std::path::Path::new("."), None)
        .await
        .unwrap();
    let TaskResult::Preview { loaded, controller } = result else {
        panic!("expected scene preview");
    };
    assert!(!controller.status(&loaded).actions["target"]["Rotation"].enabled);
}

#[tokio::test]
async fn failed_initial_action_never_returns_a_preview_to_install() {
    let document = disabled_animation();
    assert!(
        prepare_preview(
            &document,
            std::path::Path::new("."),
            Some(PreviewCommand::PlayAction {
                player: "target".into(),
                action: "missing".into(),
            })
        )
        .await
        .is_err()
    );

    let mut document = document;
    let clip = document.animation.clips.values_mut().next().unwrap();
    clip.duration = 0.0;
    for track in &mut clip.tracks {
        track.times.truncate(1);
        if let myth::scene_io::AnimationValues::Quaternion(values) = &mut track.values {
            values.truncate(1);
        }
    }
    document.validate().unwrap();
    let result = prepare_preview(
        &document,
        std::path::Path::new("."),
        Some(PreviewCommand::PlayAction {
            player: "target".into(),
            action: "Rotation".into(),
        }),
    )
    .await;
    assert!(
        matches!(result, Err(myth::scene_io::SceneIoError::Invalid(message)) if message.contains("no duration"))
    );
}
