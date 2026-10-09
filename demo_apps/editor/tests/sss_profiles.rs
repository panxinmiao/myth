//! Profile authoring exercises real registry reconstruction and egui drafts.
#![allow(clippy::float_cmp)]

use std::path::Path;

use egui::{Event, PointerButton, Pos2, Rect, Vec2};
use myth::resources::PhysicalFeatures;
use myth_editor::assets::materials::editor as material_editor;
use myth_editor::assets::materials::editor::MaterialCommand;
use myth_editor::assets::materials::editor::MaterialUiState;
use myth_editor::assets::materials::sss_profiles;
use myth_editor::assets::materials::sss_profiles::ProfileBrowserState;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow::instantiate_document;
use myth_scene_io::{AssetDocument, MaterialDocument, SceneDocument, SssProfileDocument};

fn scene_with_material() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "skin-material".into(),
        AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
    );
    document
}

fn skin_scene() -> (SceneDocument, String) {
    let (document, id) = sss_profiles::create_profile(
        &scene_with_material(),
        "Portrait skin",
        sss_profiles::portrait_skin(),
    )
    .unwrap();
    let document = sss_profiles::bind_material(&document, "skin-material", Some(&id)).unwrap();
    (document, id)
}

#[test]
fn profile_lifecycle_retains_stable_ids_references_and_other_metadata() {
    let (mut document, id) = skin_scene();
    document
        .editor_metadata
        .insert("other-tool".into(), serde_json::json!({"value": 3}));
    let original = document.clone();
    let renamed = sss_profiles::rename_profile(&document, &id, "人物皮肤").unwrap();
    assert_eq!(renamed.assets, original.assets);
    assert_eq!(sss_profiles::profile_name(&renamed, &id), Some("人物皮肤"));
    assert_eq!(
        renamed.editor_metadata["other-tool"],
        original.editor_metadata["other-tool"]
    );
    let (duplicate, copied_id) = sss_profiles::duplicate_profile(&renamed, &id).unwrap();
    assert_ne!(id, copied_id);
    assert_eq!(duplicate.assets[&id], duplicate.assets[&copied_id]);
    assert_eq!(
        sss_profiles::profile_name(&duplicate, &copied_id),
        Some("人物皮肤 copy")
    );
    assert_eq!(
        sss_profiles::profile_usage(&duplicate, &id).materials,
        vec!["skin-material"]
    );
    assert_eq!(
        sss_profiles::profile_usage(&duplicate, &copied_id).total(),
        0
    );
    assert!(sss_profiles::delete_profile(&duplicate, &id).is_err());
    let deleted = sss_profiles::delete_profile(&duplicate, &copied_id).unwrap();
    assert_eq!(deleted, renamed);
    assert_eq!(
        document, original,
        "all commands are candidate transactions"
    );
}

#[test]
fn imported_override_and_disabled_feature_references_prevent_delete() {
    let (mut document, id) = skin_scene();
    let AssetDocument::Material(MaterialDocument::Physical(mut material)) =
        document.assets.remove("skin-material").unwrap()
    else {
        panic!("physical");
    };
    material.features &= !PhysicalFeatures::SSS.bits();
    let flags = material.features;
    document.assets.insert(
        "skin-material".into(),
        AssetDocument::Material(MaterialDocument::Gltf {
            uri: "cute_girl.glb".into(),
            node_index: 9,
            overrides: Some(Box::new(MaterialDocument::Physical(material))),
        }),
    );
    assert!(sss_profiles::delete_profile(&document, &id).is_err());
    let rebound = sss_profiles::bind_material(&document, "skin-material", Some(&id)).unwrap();
    let AssetDocument::Material(MaterialDocument::Gltf {
        uri,
        node_index,
        overrides: Some(material),
    }) = &rebound.assets["skin-material"]
    else {
        panic!("wrapper");
    };
    assert_eq!(uri, "cute_girl.glb");
    assert_eq!(*node_index, 9);
    let MaterialDocument::Physical(material) = material.as_ref() else {
        panic!("physical");
    };
    assert_eq!(material.features, flags | PhysicalFeatures::SSS.bits());
    let cleared = sss_profiles::bind_material(&rebound, "skin-material", None).unwrap();
    assert_eq!(sss_profiles::profile_usage(&cleared, &id).total(), 0);
    let deleted = sss_profiles::delete_profile(&cleared, &id).unwrap();
    assert!(!deleted.assets.contains_key(&id));
}

#[test]
fn invalid_edits_wrong_material_types_and_registry_overflow_are_atomic() {
    let (document, id) = skin_scene();
    let original = document.clone();
    for value in [
        SssProfileDocument {
            scatter_color: [-0.1, 0.2, 0.3],
            scatter_radius: 0.1,
        },
        SssProfileDocument {
            scatter_color: [1.0; 3],
            scatter_radius: f32::NAN,
        },
        SssProfileDocument {
            scatter_color: [f32::INFINITY; 3],
            scatter_radius: 0.1,
        },
    ] {
        assert!(sss_profiles::edit_profile(&document, &id, "invalid", value).is_err());
    }
    assert!(sss_profiles::bind_material(&document, "skin-material", Some("missing")).is_err());
    assert!(sss_profiles::bind_material(&document, &id, None).is_err());
    assert!(
        sss_profiles::edit_profile(
            &document,
            "skin-material",
            "wrong",
            sss_profiles::portrait_skin()
        )
        .is_err()
    );
    assert_eq!(document, original);
    let mut unlit = document.clone();
    unlit.assets.insert(
        "unlit".into(),
        AssetDocument::Material(MaterialDocument::unlit([1.0; 4])),
    );
    assert!(sss_profiles::bind_material(&unlit, "unlit", Some(&id)).is_err());
    let mut full = SceneDocument::new();
    for index in 0..255 {
        full.assets.insert(
            format!("profile/{index}"),
            AssetDocument::SssProfile(sss_profiles::portrait_skin()),
        );
    }
    assert!(
        sss_profiles::create_profile(&full, "overflow", sss_profiles::portrait_skin()).is_err()
    );
    assert!(sss_profiles::duplicate_profile(&full, "profile/0").is_err());
    assert_eq!(full.assets.len(), 255);
}

#[tokio::test]
async fn edit_undo_save_and_reopen_preserves_profiles_names_and_shared_registry_binding() {
    let (mut document, id) = skin_scene();
    let other = document.assets["skin-material"].clone();
    document.assets.insert("second-material".into(), other);
    let mut session =
        EditorSession::from_document(document, std::env::current_dir().unwrap(), None).unwrap();
    let baseline = session.document.clone();
    let value = SssProfileDocument {
        scatter_color: [1.4, 0.37, 0.15],
        scatter_radius: 0.27,
    };
    let edited = sss_profiles::edit_profile(&baseline, &id, "Edited skin", value.clone()).unwrap();
    assert!(
        session
            .apply_document("Edit SSS profile", edited.clone())
            .unwrap()
    );
    assert!(session.undo());
    assert_eq!(session.document, baseline);
    assert!(session.redo());
    assert_eq!(session.document, edited);
    let mut loaded = instantiate_document(&session.document, Path::new("."))
        .await
        .unwrap();
    let feature = loaded.bindings.assets.sss_profiles[&id];
    assert_eq!(
        loaded.assets.sss_registry.read().get(feature),
        Some(value.to_runtime().unwrap().to_gpu_data())
    );
    for material_id in ["skin-material", "second-material"] {
        let material = loaded
            .assets
            .materials
            .get(loaded.bindings.assets.materials[material_id])
            .unwrap();
        assert_eq!(
            material.as_physical().unwrap().uniforms().sss_id,
            feature.to_u32()
        );
    }
    let path = std::env::temp_dir().join(format!(
        "myth-sss-profiles-{}.myth-scene.json",
        uuid::Uuid::new_v4()
    ));
    loaded.save_to_file(&path).unwrap();
    let saved = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(saved.assets, edited.assets);
    assert_eq!(saved.editor_metadata, edited.editor_metadata);
    let fresh = instantiate_document(&saved, path.parent().unwrap())
        .await
        .unwrap();
    let feature = fresh.bindings.assets.sss_profiles[&id];
    assert_eq!(
        fresh.assets.sss_registry.read().get(feature),
        Some(value.to_runtime().unwrap().to_gpu_data())
    );
    assert_eq!(sss_profiles::profile_name(&saved, &id), Some("Edited skin"));
    // A profile ID in JSON is logical. Loading into an already occupied
    // registry must rebind both materials to the newly allocated runtime slot.
    let occupied = myth::AssetServer::new();
    occupied
        .sss_registry
        .write()
        .add(&myth::resources::SssProfile::new(glam::Vec3::ONE, 1.0))
        .unwrap();
    let resolved = myth_scene_io::resolve_assets(&saved.assets, path.parent().unwrap(), &occupied)
        .await
        .unwrap();
    let rebound = resolved.sss_profiles[&id];
    assert_ne!(feature, rebound);
    for material_id in ["skin-material", "second-material"] {
        let material = occupied
            .materials
            .get(resolved.materials[material_id])
            .unwrap();
        assert_eq!(
            material.as_physical().unwrap().uniforms().sss_id,
            rebound.to_u32()
        );
    }
    let mut captured = saved.assets.clone();
    myth_scene_io::snapshot_assets(&mut captured, &resolved, &occupied).unwrap();
    assert_eq!(captured, saved.assets);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn external_lut_cannot_be_bound_to_two_dimensional_material_slots() {
    let mut document = scene_with_material();
    document.assets.insert(
        "grading".into(),
        AssetDocument::Texture(myth_scene_io::TextureDocument::Lut {
            uri: "studio.cube".into(),
        }),
    );
    let original = document.clone();
    assert!(
        material_editor::assign_texture(&document, "skin-material", "map", Some("grading"))
            .is_err()
    );
    assert_eq!(document, original);
}

#[derive(Default)]
struct InspectorHarness {
    context: egui::Context,
    state: MaterialUiState,
    shapes: Vec<egui::epaint::ClippedShape>,
    frame: u32,
}

impl InspectorHarness {
    fn frame(
        &mut self,
        document: &SceneDocument,
        selected: Option<&str>,
        events: Vec<Event>,
    ) -> Vec<MaterialCommand> {
        self.frame += 1;
        let mut commands = Vec::new();
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(620.0, 1000.0))),
                time: Some(f64::from(self.frame) / 60.0),
                events,
                ..Default::default()
            },
            |ui| {
                commands =
                    material_editor::draw(ui, &mut self.state, document, None, selected, true);
            },
        );
        self.shapes = output.shapes;
        commands
    }

    fn click(
        &mut self,
        document: &SceneDocument,
        selected: Option<&str>,
        text: &str,
    ) -> Vec<MaterialCommand> {
        let mut pos = None;
        for shape in &self.shapes {
            find_text(&shape.shape, text, &mut pos);
        }
        let pos = pos.unwrap_or_else(|| panic!("missing visible button {text}"));
        let mut commands = Vec::new();
        for pressed in [true, false] {
            commands.extend(self.frame(
                document,
                selected,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            ));
        }
        // Apply/Revert changes the pending-edit banner on the next frame.
        // Let that layout settle before locating the next button, as the live
        // editor does between separate user clicks.
        commands.extend(self.frame(document, selected, Vec::new()));
        commands
    }
}

fn find_text(shape: &egui::Shape, needle: &str, position: &mut Option<Pos2>) {
    match shape {
        egui::Shape::Text(text) if text.galley.job.text == needle => {
            *position = Some(text.pos + text.galley.rect.center().to_vec2());
        }
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                find_text(shape, needle, position);
            }
        }
        _ => {}
    }
}

#[test]
fn inspector_preserves_hdr_values_and_profile_drafts_share_material_pending_guard() {
    let (document, id) = sss_profiles::create_profile(
        &scene_with_material(),
        "HDR profile",
        SssProfileDocument {
            scatter_color: [2.71, 0.187_654, 5.4321],
            scatter_radius: 12_345.678,
        },
    )
    .unwrap();
    let original = document.clone();
    let mut harness = InspectorHarness::default();
    for _ in 0..4 {
        assert!(harness.frame(&document, Some(&id), Vec::new()).is_empty());
        assert!(!harness.state.has_pending_changes());
    }
    assert!(
        harness
            .click(&document, Some(&id), "Use portrait skin values")
            .is_empty()
    );
    assert!(harness.state.has_pending_changes());
    assert_eq!(document, original, "editing a profile remains a draft");
    assert!(
        harness
            .frame(&document, Some("skin-material"), Vec::new())
            .is_empty()
    );
    assert!(
        harness.state.has_pending_changes(),
        "hidden profile draft is guarded"
    );
    assert!(harness.frame(&document, Some(&id), Vec::new()).is_empty());
    assert!(
        harness
            .click(&document, Some(&id), "Revert draft")
            .is_empty()
    );
    assert!(!harness.state.has_pending_changes());
    assert!(
        harness
            .click(&document, Some(&id), "Use portrait skin values")
            .is_empty()
    );
    assert!(harness.state.has_pending_changes());
    let commands = harness.click(&document, Some(&id), "Apply changes");
    assert_eq!(commands.len(), 1);
    let MaterialCommand::ReplaceDocument {
        document: applied, ..
    } = &commands[0]
    else {
        panic!("document transaction");
    };
    assert_eq!(
        applied.assets[&id],
        AssetDocument::SssProfile(sss_profiles::portrait_skin())
    );
    assert_eq!(
        sss_profiles::profile_name(applied, &id),
        Some("HDR profile")
    );
    harness.state.reconcile(applied);
    assert!(!harness.state.has_pending_changes());
    harness.frame(applied, Some(&id), Vec::new());
    // Reconciliation also drops a hidden draft when its asset is removed.
    let removed = sss_profiles::delete_profile(applied, &id).unwrap();
    harness.state.reconcile(&removed);
    assert!(!harness.state.has_pending_changes());
}

#[test]
fn browser_portrait_preset_emits_create_and_selection_commands() {
    let context = egui::Context::default();
    let mut state = ProfileBrowserState::default();
    let document = scene_with_material();
    let mut shapes = Vec::new();
    let mut commands = Vec::new();
    let mut position = None;
    for frame in 0..5 {
        let events = match frame {
            3 | 4 => {
                let pos = position.expect("preset button visible");
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed: frame == 3,
                        modifiers: egui::Modifiers::NONE,
                    },
                ]
            }
            _ => Vec::new(),
        };
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            },
            |ui| {
                commands.extend(sss_profiles::draw_browser(
                    ui, &mut state, &document, None, None, true,
                ));
            },
        );
        shapes.clone_from(&output.shapes);
        if frame == 2 {
            for shape in &shapes {
                find_text(&shape.shape, "Portrait skin preset", &mut position);
            }
        }
    }
    assert_eq!(commands.len(), 2);
    let MaterialCommand::ReplaceDocument {
        document: created, ..
    } = &commands[0]
    else {
        panic!("creation");
    };
    let MaterialCommand::SelectAsset(id) = &commands[1] else {
        panic!("selection");
    };
    assert_eq!(
        created.assets[id],
        AssetDocument::SssProfile(sss_profiles::portrait_skin())
    );
    assert_eq!(
        sss_profiles::profile_name(created, id),
        Some("Portrait skin")
    );
}
