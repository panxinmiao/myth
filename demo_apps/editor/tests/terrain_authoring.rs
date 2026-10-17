use myth_editor::{
    scene::session::EditorSession,
    terrain::{
        panel::{TerrainCommand, TerrainUiState},
        workflow,
    },
};
use myth_scene_io::{
    AssetDocument, GeometryDocument, MaterialDocument, SceneDocument,
    TerrainContentPrototypeDocument,
};
use myth_terrain::{
    cook::CookRecipe,
    edit::{TerrainBrush, TerrainBrushOperation, TerrainEditSession, TerrainEditSnapshot},
};

struct Directory(std::path::PathBuf);
impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-terrain-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

fn prototype_scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "tree-shape".into(),
        AssetDocument::Geometry(GeometryDocument::Box {
            size: [1.0, 3.0, 1.0],
        }),
    );
    document.assets.insert(
        "tree-leaves".into(),
        AssetDocument::Material(MaterialDocument::unlit([0.1, 0.5, 0.1, 1.0])),
    );
    document
}

#[tokio::test]
async fn content_binding_drafts_are_validated_and_applied_with_the_terrain_candidate() {
    use myth_terrain::content::*;
    let directory = Directory::new();
    let mut snapshot = TerrainEditSnapshot::new(
        myth_terrain::cook::fixture_input(false),
        CookRecipe::default(),
    )
    .unwrap();
    snapshot.content_sources.push(ContentSource {
        version: 1,
        dataset_id: snapshot.input.dataset_id.clone().unwrap(),
        terrain_grid_id: snapshot.input.grid_id.clone().unwrap(),
        kind: ContentKind::Tree,
        cell_span: 32,
        recipe: ContentRecipe {
            namespace: uuid::Uuid::new_v4().to_string(),
            version: 1,
            seed: 7,
        },
        prototypes: vec![ContentPrototype {
            id: 1,
            kind: ContentKind::Tree,
            resource_uri: "builtin/oak".into(),
            binding_slot: "oak".into(),
            interactive: true,
            load_distance_m: 80.0,
        }],
        rules: vec![ContentScatterRule {
            id: 1,
            prototype_id: 1,
            candidate_stride: 8,
            slots_per_candidate: 1,
            density_multiplier: 255,
            min_normal_y: 0.0,
            scale_range: [1.0, 1.0],
        }],
        cells: vec![ContentSourceCell {
            cell: ContentCellKey { x: 0, z: 0 },
            field_resolution: 1,
            density: vec![255],
            exclusion: vec![0],
            authored: vec![],
        }],
    });
    let edits = TerrainEditSession::new(snapshot).unwrap();
    let mut session =
        EditorSession::from_document(prototype_scene(), directory.0.clone(), None).unwrap();
    let original = session.document.clone();
    let output = directory.0.join("candidates");
    assert!(
        workflow::prepare(&session, &edits, "", &output, None)
            .await
            .is_err()
    );
    assert_eq!(session.document, original);
    let bindings = [(
        "oak".into(),
        TerrainContentPrototypeDocument {
            geometry: "tree-shape".into(),
            material: "tree-leaves".into(),
        },
    )]
    .into();
    let first =
        workflow::prepare_with_bindings(&session, &edits, "", &output, None, Some(&bindings))
            .await
            .unwrap();
    assert_eq!(
        session.document, original,
        "a successful draft also keeps the live scene intact"
    );
    let first_terrain = first
        .document
        .nodes
        .iter()
        .find(|node| node.id == first.node)
        .unwrap()
        .terrain
        .as_ref()
        .unwrap();
    assert_eq!(first_terrain.content_bindings, bindings);
    let identity = first_terrain.instance_id.clone();
    session
        .apply_document("Apply terrain with prototype binding", first.document)
        .unwrap();
    let reloaded = SceneDocument::from_json(&session.document.to_json().unwrap()).unwrap();
    session = EditorSession::from_document(reloaded, directory.0.clone(), None).unwrap();
    let before = session.document.clone();
    let invalid = [(
        "oak".into(),
        TerrainContentPrototypeDocument {
            geometry: "tree-leaves".into(),
            material: "tree-leaves".into(),
        },
    )]
    .into();
    assert!(
        workflow::prepare_with_bindings(
            &session,
            &edits,
            &first.node,
            &output,
            Some(&first.candidate),
            Some(&invalid)
        )
        .await
        .is_err()
    );
    assert_eq!(session.document, before);
    let next = workflow::prepare(
        &session,
        &edits,
        &first.node,
        &output,
        Some(&first.candidate),
    )
    .await
    .unwrap();
    let terrain = next
        .document
        .nodes
        .iter()
        .find(|node| node.id == first.node)
        .unwrap()
        .terrain
        .as_ref()
        .unwrap();
    assert_eq!(terrain.instance_id, identity);
    assert_eq!(
        terrain.content_bindings, bindings,
        "preview retains saved author bindings after restart"
    );
    assert_eq!(next.loaded.scene.terrain_instances.len(), 1);
}

#[test]
fn prototype_dropdown_pointer_selection_invalidates_the_previous_preview() {
    let context = egui::Context::default();
    let document = prototype_scene();
    let mut state = TerrainUiState {
        loaded: true,
        preview: true,
        prototype_slots: vec!["oak".into()],
        ..Default::default()
    };
    let mut actions = Vec::new();
    let mut frame = |events| {
        context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1800.0, 900.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                actions.extend(myth_editor::terrain::panel::draw(
                    ui, &mut state, &document, true,
                ));
            },
        )
    };
    frame(vec![]);
    for label in [
        "Select geometry",
        "tree-shape",
        "Select material",
        "tree-leaves",
    ] {
        let output = frame(vec![]);
        let position = output
            .shapes
            .iter()
            .find_map(|shape| text_position(&shape.shape, label))
            .unwrap_or_else(|| panic!("missing UI label {label}"));
        for pressed in [true, false] {
            frame(vec![
                egui::Event::PointerMoved(position),
                egui::Event::PointerButton {
                    pos: position,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
    }
    drop(frame);
    assert_eq!(state.content_bindings["oak"].geometry, "tree-shape");
    assert_eq!(state.content_bindings["oak"].material, "tree-leaves");
    assert!(!state.preview);
    assert_eq!(actions.len(), 2);
    assert!(
        actions
            .iter()
            .all(|command| matches!(command, TerrainCommand::BindingsChanged))
    );
}
impl Drop for Directory {
    fn drop(&mut self) {
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-editor-terrain-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn terrain_preview_requires_explicit_apply_and_failed_candidates_keep_the_scene() {
    let directory = Directory::new();
    let snapshot = TerrainEditSnapshot::new(
        myth_terrain::cook::fixture_input(false),
        CookRecipe::default(),
    )
    .unwrap();
    let recovery = directory.0.join("source.myth-terrain-edit.json");
    snapshot.save_atomic(&recovery).unwrap();
    let mut edits = workflow::load(&recovery).unwrap();
    let mut session =
        EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap();
    let original = session.document.clone();
    let first = workflow::prepare(&session, &edits, "", &directory.0.join("candidates"), None)
        .await
        .unwrap();
    assert_eq!(
        session.document, original,
        "preview leaves live authoring untouched"
    );
    assert_eq!(first.loaded.scene.terrain_instances.len(), 1);
    session
        .apply_document("Apply terrain source transaction", first.document.clone())
        .unwrap();
    session.selected = Some(first.node.clone());
    let identity = session
        .document
        .nodes
        .iter()
        .find(|node| node.id == first.node)
        .unwrap()
        .terrain
        .as_ref()
        .unwrap()
        .instance_id
        .clone();
    let source = workflow::source_for_node(&session, &first.node).unwrap();
    assert_eq!(
        workflow::load(&source).unwrap().snapshot(),
        edits.snapshot()
    );
    edits
        .brush(&TerrainBrush {
            center_base_cell: [0, 32],
            radius_m: 2.0,
            operation: TerrainBrushOperation::HeightDelta { meters: 4.0 },
        })
        .unwrap();
    let before = session.document.clone();
    let root_bytes = std::fs::read(&first.candidate.runtime_path).unwrap();
    assert!(
        workflow::prepare(
            &session,
            &edits,
            "missing-node",
            &directory.0.join("candidates"),
            Some(&first.candidate)
        )
        .await
        .is_err()
    );
    assert_eq!(session.document, before);
    assert_eq!(
        std::fs::read(&first.candidate.runtime_path).unwrap(),
        root_bytes
    );
    let next = workflow::prepare(
        &session,
        &edits,
        &first.node,
        &directory.0.join("candidates"),
        Some(&first.candidate),
    )
    .await
    .unwrap();
    assert_eq!(
        next.document
            .nodes
            .iter()
            .find(|node| node.id == first.node)
            .unwrap()
            .terrain
            .as_ref()
            .unwrap()
            .instance_id,
        identity
    );
    session
        .apply_document("Apply terrain source transaction", next.document)
        .unwrap();
    assert!(session.undo());
    assert_eq!(session.document, before);
    let duplicated = session.duplicate_selected().unwrap().unwrap();
    let copy = session
        .document
        .nodes
        .iter()
        .find(|node| node.id == duplicated)
        .unwrap()
        .terrain
        .as_ref()
        .unwrap();
    assert_ne!(
        copy.instance_id, identity,
        "duplicating terrain starts independent saved world state"
    );
}

fn text_position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == label => {
            Some(text.pos + text.galley.size() * 0.5)
        }
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_position(shape, label)),
        _ => None,
    }
}
#[test]
fn terrain_panel_pointer_action_applies_the_visible_global_brush_and_disables_when_busy() {
    let context = egui::Context::default();
    let document = SceneDocument::new();
    let mut state = TerrainUiState {
        loaded: true,
        center: [0, 32],
        radius: 2.0,
        height_delta: 3.0,
        ..Default::default()
    };
    let mut actions = Vec::new();
    let mut frame = |events, editable| {
        context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1800.0, 700.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                actions.extend(myth_editor::terrain::panel::draw(
                    ui, &mut state, &document, editable,
                ));
            },
        )
    };
    frame(vec![], true);
    let output = frame(vec![], true);
    let position = output
        .shapes
        .iter()
        .find_map(|shape| text_position(&shape.shape, "Apply brush"))
        .unwrap();
    for pressed in [true, false] {
        frame(
            vec![
                egui::Event::PointerMoved(position),
                egui::Event::PointerButton {
                    pos: position,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            true,
        );
    }
    for pressed in [true, false] {
        frame(
            vec![
                egui::Event::PointerMoved(position),
                egui::Event::PointerButton {
                    pos: position,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            false,
        );
    }
    assert_eq!(actions.len(), 1);
    let TerrainCommand::Brush(brush) = &actions[0] else {
        panic!("expected brush transaction")
    };
    let mut edits = TerrainEditSession::new(
        TerrainEditSnapshot::new(
            myth_terrain::cook::fixture_input(false),
            CookRecipe::default(),
        )
        .unwrap(),
    )
    .unwrap();
    let before = edits.snapshot().input.heights_m.clone();
    assert!(edits.brush(brush).unwrap());
    assert_ne!(edits.snapshot().input.heights_m, before);
    assert!(edits.undo());
    assert_eq!(edits.snapshot().input.heights_m, before);
}
