//! Compatibility metadata can describe an existing component without granting
//! global creation choices or overriding metadata supplied by a project.

use myth_editor::demo_support::gpu_fields;
use myth_editor::scene::workflow;
use myth_editor::ui::UiState;
use myth_scene_io::{BehaviorSource, SceneDocument};

#[test]
fn inspection_adds_only_existing_compatible_types_without_mutating_creation_choices() {
    let creation = workflow::builtin_behavior_catalog();
    assert_eq!(UiState::default().behavior_catalog(), &creation);
    assert!(
        creation
            .types
            .iter()
            .all(|entry| !entry.type_id.starts_with("showcase.")
                && entry.type_id != myth_editor_gpu_lights::TYPE_ID)
    );
    assert_eq!(
        workflow::inspection_behavior_catalog(&SceneDocument::new(), &creation),
        creation
    );

    let (mut document, _) = gpu_fields::create(
        &SceneDocument::new(),
        &myth_editor_gpu_lights::Parameters::default(),
    )
    .unwrap();
    let inspected = workflow::inspection_behavior_catalog(&document, &creation);
    assert_eq!(inspected.types.len(), creation.types.len() + 1);
    assert!(
        inspected
            .types
            .iter()
            .any(|entry| entry.type_id == myth_editor_gpu_lights::TYPE_ID)
    );
    assert!(
        !inspected
            .types
            .iter()
            .any(|entry| entry.type_id.starts_with("showcase."))
    );
    assert_eq!(creation, workflow::builtin_behavior_catalog());

    // A different codec version must remain unknown instead of receiving a
    // potentially incompatible form from the bundled compatibility registry.
    document.behaviors[0].version += 1;
    let unsupported = workflow::inspection_behavior_catalog(&document, &creation);
    assert_eq!(unsupported, creation);
}

#[test]
fn project_metadata_overrides_compatibility_forms_and_remains_explicit_creation_policy() {
    let (document, _) = gpu_fields::create(
        &SceneDocument::new(),
        &myth_editor_gpu_lights::Parameters::default(),
    )
    .unwrap();
    let mut catalog = workflow::builtin_behavior_catalog();
    let mut descriptor = workflow::registries()
        .behaviors
        .catalog()
        .types
        .into_iter()
        .find(|entry| entry.type_id == myth_editor_gpu_lights::TYPE_ID)
        .unwrap();
    descriptor.name = "Project lighting component".into();
    descriptor
        .fields
        .iter_mut()
        .find(|field| field.name == "paused")
        .unwrap()
        .label = "Hold project motion".into();
    catalog.types.push(descriptor);
    catalog.sources.insert(
        myth_editor_gpu_lights::TYPE_ID.into(),
        BehaviorSource::new("src/project_lights.rs"),
    );
    let mut state = UiState::default();
    state.set_behavior_catalog(catalog.clone()).unwrap();
    let inspection = workflow::inspection_behavior_catalog(&document, state.behavior_catalog());
    assert_eq!(inspection, catalog);
    assert_eq!(state.behavior_catalog(), &catalog);
    state.reset_behavior_catalog();
    assert_eq!(
        state.behavior_catalog(),
        &workflow::builtin_behavior_catalog()
    );
    assert!(
        workflow::inspection_behavior_catalog(&document, state.behavior_catalog())
            .types
            .iter()
            .any(|entry| entry.type_id == myth_editor_gpu_lights::TYPE_ID
                && entry.name == "GPU light field")
    );
    assert_eq!(
        state.behavior_catalog(),
        &workflow::builtin_behavior_catalog()
    );
}
