#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth_app::{
    TerrainContentState, TerrainContentStateError, TerrainContentStateKey,
    TerrainContentStateLimits,
};
use uuid::Uuid;

fn key(instance_id: Uuid) -> TerrainContentStateKey {
    TerrainContentStateKey {
        instance_id,
        dataset_id: "72017c9c-ee31-4c0c-9f27-f5cb165917fc".into(),
        namespace: Uuid::parse_str("24c48bb3-7b23-4236-bf89-b96a3b662bf8").unwrap(),
        recipe_version: 1,
        recipe_hash: "ab".repeat(32),
    }
}

#[test]
fn bridge_disable_survives_state_reload_and_source_upgrade_is_explicit() {
    use myth_terrain::linear_content::{LinearManifest, linear_object_id};
    let mut manifest = LinearManifest {
        version: 1,
        dataset_id: "72017c9c-ee31-4c0c-9f27-f5cb165917fc".into(),
        terrain_grid_id: "11111111-1111-4111-8111-111111111111".into(),
        namespace: "24c48bb3-7b23-4236-bf89-b96a3b662bf8".into(),
        source_sha256: "ab".repeat(32),
        region_span: 64,
        cell_size_m: [1., 1.],
        pages: Vec::new(),
    };
    let limits = TerrainContentStateLimits::default();
    let first = Uuid::new_v4();
    let second = Uuid::new_v4();
    let bridge =
        linear_object_id(&manifest.namespace, "44444444-4444-4444-8444-444444444444").unwrap();
    let neighbor =
        linear_object_id(&manifest.namespace, "55555555-5555-4555-8555-555555555555").unwrap();
    let mut state = TerrainContentState::default();
    let a = state
        .bind_linear_manifest(first, &manifest, limits)
        .unwrap();
    let b = state
        .bind_linear_manifest(second, &manifest, limits)
        .unwrap();
    state.suppress(&a, &bridge, limits).unwrap();
    let bytes = state.to_bytes(limits).unwrap();
    drop(state);
    let mut loaded = TerrainContentState::from_bytes(&bytes, limits).unwrap();
    loaded
        .bind_linear_manifest(first, &manifest, limits)
        .unwrap();
    assert!(loaded.is_suppressed(&a, &bridge).unwrap());
    assert!(!loaded.is_suppressed(&a, &neighbor).unwrap());
    assert!(!loaded.is_suppressed(&b, &bridge).unwrap());
    assert!(
        loaded
            .snapshot(&a)
            .unwrap()
            .matches_linear_manifest(first, &manifest)
    );
    manifest.source_sha256 = "cd".repeat(32);
    assert!(matches!(
        loaded.bind_linear_manifest(first, &manifest, limits),
        Err(TerrainContentStateError::Incompatible)
    ));
    assert!(loaded.is_suppressed(&a, &bridge).unwrap());
}

#[test]
fn harvest_survives_restart_without_affecting_another_tree_or_same_source_instance() {
    let limits = TerrainContentStateLimits::default();
    let first = key(Uuid::new_v4());
    let second = key(Uuid::new_v4());
    let harvested = "01".repeat(32);
    let neighbor = "02".repeat(32);
    let directory = std::env::temp_dir().join(format!("myth-state-restart-{}", Uuid::new_v4()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("world-state.json");
    let mut state = TerrainContentState::default();
    state.bind(first.clone(), limits).unwrap();
    state.bind(second.clone(), limits).unwrap();
    let old_snapshot = state.snapshot(&first).unwrap();
    assert!(state.suppress(&first, &harvested, limits).unwrap());
    state.save_atomic(&path, limits).unwrap();
    drop(state);
    let mut restarted = TerrainContentState::load(&path, limits).unwrap();
    restarted.bind(first.clone(), limits).unwrap();
    assert!(restarted.is_suppressed(&first, &harvested).unwrap());
    assert!(!restarted.is_suppressed(&first, &neighbor).unwrap());
    assert!(!restarted.is_suppressed(&second, &harvested).unwrap());
    assert!(!old_snapshot.suppressed_ids.contains(&harvested));
    assert!(
        restarted
            .snapshot(&first)
            .unwrap()
            .suppressed_ids
            .contains(&harvested)
    );
    // A later save replaces the prior generation; restarting sees the restore.
    assert!(restarted.restore(&first, &harvested).unwrap());
    restarted.save_atomic(&path, limits).unwrap();
    assert!(
        !TerrainContentState::load(&path, limits)
            .unwrap()
            .is_suppressed(&first, &harvested)
            .unwrap()
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn rule_upgrades_are_rejected_without_erasing_saved_state() {
    let limits = TerrainContentStateLimits::default();
    let original = key(Uuid::new_v4());
    let object = "03".repeat(32);
    let mut state = TerrainContentState::default();
    state.bind(original.clone(), limits).unwrap();
    state.suppress(&original, &object, limits).unwrap();
    let mut changed = original.clone();
    changed.recipe_version += 1;
    assert!(matches!(
        state.bind(changed, limits),
        Err(TerrainContentStateError::Incompatible)
    ));
    let mut changed = original.clone();
    changed.recipe_hash = "ff".repeat(32);
    assert!(matches!(
        state.bind(changed.clone(), limits),
        Err(TerrainContentStateError::Incompatible)
    ));
    assert!(matches!(
        state.snapshot(&changed),
        Err(TerrainContentStateError::Incompatible)
    ));
    assert!(state.is_suppressed(&original, &object).unwrap());
    // A separate recipe namespace is an explicit new object population.
    changed.namespace = Uuid::new_v4();
    state.bind(changed.clone(), limits).unwrap();
    assert!(!state.is_suppressed(&changed, &object).unwrap());
}

#[test]
fn invalid_or_over_budget_save_preserves_old_file_and_read_is_bounded() {
    let limits = TerrainContentStateLimits::default();
    let original = key(Uuid::new_v4());
    let mut state = TerrainContentState::default();
    state.bind(original.clone(), limits).unwrap();
    state.suppress(&original, &"af".repeat(32), limits).unwrap();
    let directory = std::env::temp_dir().join(format!("myth-state-limits-{}", Uuid::new_v4()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("world-state.json");
    state.save_atomic(&path, limits).unwrap();
    let previous = std::fs::read(&path).unwrap();
    let tiny = TerrainContentStateLimits {
        max_file_bytes: 10,
        ..limits
    };
    assert!(state.save_atomic(&path, tiny).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), previous);
    assert!(TerrainContentState::load(&path, tiny).is_err());
    let one = TerrainContentStateLimits {
        max_suppressed_objects: 1,
        ..limits
    };
    assert!(state.suppress(&original, &"ac".repeat(32), one).is_err());
    assert!(!state.is_suppressed(&original, &"ac".repeat(32)).unwrap());
    let mut malformed: serde_json::Value = serde_json::from_slice(&previous).unwrap();
    malformed["namespaces"][0]["suppressed_ids"] =
        serde_json::json!(["af".repeat(32), "af".repeat(32)]);
    assert!(
        TerrainContentState::from_bytes(&serde_json::to_vec(&malformed).unwrap(), limits).is_err()
    );
    malformed["namespaces"][0]["suppressed_ids"] = serde_json::json!(["not-an-object"]);
    assert!(
        TerrainContentState::from_bytes(&serde_json::to_vec(&malformed).unwrap(), limits).is_err()
    );
    std::fs::remove_dir_all(directory).unwrap();
}
