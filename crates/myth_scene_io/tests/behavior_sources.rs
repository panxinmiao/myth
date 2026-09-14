use myth_scene_io::{
    BehaviorCatalog, BehaviorRegistry, BehaviorSource, register_standard_behaviors,
};

#[test]
fn legacy_catalog_without_sources_remains_compatible() {
    let mut registry = BehaviorRegistry::default();
    register_standard_behaviors(&mut registry).unwrap();
    let catalog = registry.catalog();
    let json = serde_json::to_value(&catalog).unwrap();
    assert!(json.get("sources").is_none());
    let restored: BehaviorCatalog = serde_json::from_value(json).unwrap();
    restored.validate().unwrap();
    assert!(restored.sources.is_empty());
    assert_eq!(restored, catalog);
}

#[test]
fn registry_sources_round_trip_without_changing_type_identity() {
    let mut registry = BehaviorRegistry::default();
    register_standard_behaviors(&mut registry).unwrap();
    let original = registry.catalog();
    let type_id = original.types[0].type_id.clone();
    let mut source = BehaviorSource::new("src/behaviors/rotate.rs");
    source.line = Some(12);
    registry.set_source(&type_id, source.clone()).unwrap();
    let catalog = registry.catalog();
    catalog.validate().unwrap();
    assert_eq!(catalog.schema_version, original.schema_version);
    assert_eq!(catalog.types, original.types);
    assert_eq!(catalog.sources.get(&type_id), Some(&source));
    let restored: BehaviorCatalog =
        serde_json::from_slice(&serde_json::to_vec(&catalog).unwrap()).unwrap();
    restored.validate().unwrap();
    assert_eq!(restored, catalog);

    let replacement = BehaviorSource::new("src/rotate.rs");
    registry.set_source(&type_id, replacement.clone()).unwrap();
    assert_eq!(registry.catalog().sources.get(&type_id), Some(&replacement));
    assert!(
        registry
            .set_source(&type_id, BehaviorSource::new("../escape.rs"))
            .is_err()
    );
    assert_eq!(registry.catalog().sources.get(&type_id), Some(&replacement));
}

#[test]
fn source_cannot_bind_an_unknown_behavior_type() {
    let mut registry = BehaviorRegistry::default();
    assert!(
        registry
            .set_source("project.unknown", BehaviorSource::new("src/unknown.rs"))
            .is_err()
    );
    assert!(registry.catalog().sources.is_empty());

    let mut catalog = BehaviorCatalog::default();
    catalog.sources.insert(
        "project.unknown".into(),
        BehaviorSource::new("src/unknown.rs"),
    );
    assert!(catalog.validate().is_err());
}

#[test]
fn sources_reject_nonportable_or_escaping_paths_and_zero_lines() {
    for path in [
        "",
        "/src/a.rs",
        "C:/src/a.rs",
        "C:src/a.rs",
        "../a.rs",
        "src/../a.rs",
        "./src/a.rs",
        "src\\a.rs",
        "//server/src/a.rs",
        "https://example.test/a.rs",
        "src//a.rs",
        "src/a.rs/",
        "src/a.txt",
        "src/a.rs\n",
        "src/space /a.rs",
        "src/dot./a.rs",
        "src/a?.rs",
        "src/a|b.rs",
        "src/con.rs",
        "src/AUX/a.rs",
        "src/com1.rs",
        "src/lpt9.rs",
        "src/COM¹.rs",
    ] {
        assert!(BehaviorSource::new(path).validate().is_err(), "{path:?}");
    }
    for path in ["src/a.rs", "src/behaviors/orbit.rs", "src/行为/camera.rs"] {
        BehaviorSource::new(path).validate().unwrap();
    }
    let mut source = BehaviorSource::new("src/a.rs");
    source.line = Some(0);
    assert!(source.validate().is_err());

    let mut registry = BehaviorRegistry::default();
    register_standard_behaviors(&mut registry).unwrap();
    let mut catalog = registry.catalog();
    catalog
        .sources
        .insert(catalog.types[0].type_id.clone(), source);
    assert!(catalog.validate().is_err());
}
