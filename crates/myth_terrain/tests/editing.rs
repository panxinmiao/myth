use myth_terrain::{
    HGHT, PageCoord, PageKey, PagePayload,
    content::*,
    cook::{CookRecipe, PublishFault, SampleInput},
    edit::{TerrainBrush, TerrainBrushOperation, TerrainEditSession, TerrainEditSnapshot},
};
use std::{collections::BTreeSet, path::PathBuf};

#[test]
fn accepted_recovery_and_session_inputs_expand_optional_arrays_before_weight_brushes() {
    let mut sparse = TerrainEditSnapshot::new(
        myth_terrain::cook::fixture_input(false),
        CookRecipe::default(),
    )
    .unwrap();
    sparse.input.coverage.clear();
    sparse.input.weights.clear();
    // Recovery validation accepts the same documented single-layer shorthand
    // as SampleInput. Keep source identities and unquantized author values.
    sparse.input.heights_m[0] += sparse.input.height_quantum_m * 0.25;
    let identities = (
        sparse.input.dataset_id.clone(),
        sparse.input.grid_id.clone(),
    );
    let heights = sparse.input.heights_m.clone();
    let recovered = TerrainEditSnapshot::from_bytes(&sparse.to_bytes().unwrap()).unwrap();
    assert!(!recovered.input.weights.is_empty());
    assert!(!recovered.input.coverage.is_empty());
    let mut via_replace = TerrainEditSession::new(recovered.clone()).unwrap();
    let mut replacement = sparse.clone();
    replacement.input.heights_m[1] += 1.0;
    assert!(via_replace.replace(replacement).unwrap());
    let mut sessions = [
        TerrainEditSession::new(recovered).unwrap(),
        TerrainEditSession::new(sparse).unwrap(),
        via_replace,
    ];
    for session in &mut sessions {
        let before = session.snapshot().input.clone();
        assert_eq!(
            (before.dataset_id.clone(), before.grid_id.clone()),
            identities
        );
        assert_eq!(before.heights_m[0].to_bits(), heights[0].to_bits());
        assert!(before.weights.iter().all(|weight| *weight == 255));
        assert!(before.coverage.iter().all(|coverage| *coverage == 0));
        assert!(
            !session
                .brush(&TerrainBrush {
                    center_base_cell: [0, 32],
                    radius_m: 2.0,
                    operation: TerrainBrushOperation::Weight {
                        layer_id: before.layers[0].id,
                        value: 255,
                    },
                })
                .unwrap()
        );
        assert_eq!(session.snapshot().input, before);
    }
}

#[test]
fn incremental_cache_authenticates_source_content_and_public_edits_invalidate_validation_proof() {
    use myth_terrain::cook::{cook, cook_incremental, import_samples, publish, validate_dataset};
    let directory = Directory::new();
    let recipe = CookRecipe::default();
    let authored = TerrainEditSnapshot::new(input([0, 0]), recipe.clone())
        .unwrap()
        .input;
    let mut source = import_samples(&authored).unwrap();
    publish(
        &mut source,
        &directory.0.join("source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    let mut corrupt = source.clone();
    let page = corrupt
        .pages
        .get_mut(&PageKey {
            kind: HGHT,
            coord: PageCoord { lod: 0, x: 0, z: 0 },
        })
        .unwrap();
    let PagePayload::Height(height) = &mut page.payload else {
        unreachable!()
    };
    height.ticks[32 * 33 + 32] += 1;
    page.metadata.max_height_tick += 1;
    assert!(
        validate_dataset(&corrupt, None).is_err(),
        "a cached seal must not bless an edited shared-corner copy"
    );
    let mut different = authored.clone();
    different.heights_m.fill(8.0);
    let mut other = import_samples(&different).unwrap();
    publish(
        &mut other,
        &directory.0.join("other-source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    let mut poisoned = cook(&other, &recipe).unwrap();
    poisoned.root.build.as_mut().unwrap().source_root_sha256 =
        myth_terrain::sha256_hex(&source.root_bytes);
    publish(
        &mut poisoned,
        &directory.0.join("poisoned-cache.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    assert!(
        cook_incremental(&source, &recipe, &source, &poisoned).is_err(),
        "cache provenance requires payload correspondence, not a declared source hash"
    );
}

fn input(tile_origin: [i64; 2]) -> SampleInput {
    let mut input = myth_terrain::cook::fixture_input(false);
    input.tile_origin = tile_origin;
    input.tile_count = [4, 4];
    input.tile_cells = 32;
    input.weight_cells = 16;
    input.heights_m = vec![1.0; 129 * 129];
    input.coverage = vec![0; 128 * 128];
    input.layers = serde_json::from_value(serde_json::json!([
        {"id":1,"name":"grass","material_slot":"grass","uv_period_m":[4.0,4.0]},
        {"id":7,"name":"sand","material_slot":"sand","uv_period_m":[4.0,4.0]}]))
    .unwrap();
    input.weights = vec![0; 65 * 65 * 2];
    input.weights[..65 * 65].fill(255);
    input
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-edit-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-edit-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn session() -> TerrainEditSession {
    TerrainEditSession::new(TerrainEditSnapshot::new(input([0, 0]), CookRecipe::default()).unwrap())
        .unwrap()
}
fn height(
    candidate: &myth_terrain::edit::TerrainEditCandidate,
    tile: [i64; 2],
    sample: [usize; 2],
) -> i64 {
    let PagePayload::Height(page) = &candidate.source.pages[&PageKey {
        kind: HGHT,
        coord: PageCoord {
            lod: 0,
            x: tile[0],
            z: tile[1],
        },
    }]
        .payload
    else {
        unreachable!()
    };
    page.ticks[sample[1] * 33 + sample[0]]
}

#[test]
fn shared_corner_edit_rebuilds_dependencies_reuses_remote_regions_and_recovers_after_restart() {
    let directory = Directory::new();
    let mut edits = session();
    let original = edits.snapshot().clone();
    let baseline = edits
        .build_candidate(&directory.0, None, PublishFault::None)
        .unwrap();
    edits
        .brush(&TerrainBrush {
            center_base_cell: [32, 32],
            radius_m: 2.0,
            operation: TerrainBrushOperation::HeightDelta { meters: 2.0 },
        })
        .unwrap();
    let changed = edits
        .build_candidate(&directory.0, Some(&baseline), PublishFault::None)
        .unwrap();
    assert!(!changed.report.cooked_reused.is_empty());
    let full = myth_terrain::cook::cook(&changed.source, &CookRecipe::default()).unwrap();
    for (key, page) in &full.pages {
        assert_eq!(changed.runtime.pages[key].payload, page.payload);
        assert_eq!(changed.runtime.pages[key].metadata, page.metadata);
    }
    for (tile, sample) in [
        ([0, 0], [32, 32]),
        ([1, 0], [0, 32]),
        ([0, 1], [32, 0]),
        ([1, 1], [0, 0]),
    ] {
        assert_eq!(height(&changed, tile, sample), 300);
    }
    assert!(
        changed
            .report
            .changed_pages
            .iter()
            .any(|page| page.coord.lod > 0)
    );
    assert!(
        changed
            .report
            .normal_tiles
            .contains(&PageCoord { lod: 0, x: 2, z: 1 }),
        "normal sampling halo reaches the unchanged neighbor"
    );
    let untouched = changed
        .runtime
        .root
        .regions
        .iter()
        .find(|region| region.x == 1 && region.z == 1)
        .unwrap();
    assert_eq!(
        untouched.container,
        baseline
            .runtime
            .root
            .regions
            .iter()
            .find(|region| region.x == 1 && region.z == 1)
            .unwrap()
            .container
    );
    assert!(changed.report.reused_containers >= 3);
    let restarted =
        TerrainEditSession::new(TerrainEditSnapshot::load(&changed.recovery_path).unwrap())
            .unwrap();
    let rebuilt = restarted
        .build_candidate(&directory.0, Some(&changed), PublishFault::None)
        .unwrap();
    assert_eq!(rebuilt.report.reused_containers, rebuilt.report.containers);
    assert!(rebuilt.report.cooked_rebuilt.is_empty());
    assert!(edits.undo());
    assert_eq!(edits.snapshot(), &original);
    let undone = edits
        .build_candidate(&directory.0, Some(&changed), PublishFault::None)
        .unwrap();
    assert_eq!(height(&undone, [0, 0], [32, 32]), 100);
    assert_eq!(undone.runtime.root.regions, baseline.runtime.root.regions);
    assert!(edits.redo());
    assert_eq!(edits.snapshot(), restarted.snapshot());
}

#[test]
fn failed_brush_and_publish_leave_live_source_and_root_unchanged() {
    let directory = Directory::new();
    let mut edits = session();
    let baseline = edits
        .build_candidate(&directory.0, None, PublishFault::None)
        .unwrap();
    let active = directory.0.join("active.myth-terrain");
    edits
        .publish_candidate(&baseline, &active, PublishFault::None)
        .unwrap();
    let old = std::fs::read(&active).unwrap();
    let source = edits.snapshot().clone();
    assert!(
        edits
            .brush(&TerrainBrush {
                center_base_cell: [32, 32],
                radius_m: 2.0,
                operation: TerrainBrushOperation::HeightDelta { meters: f64::NAN }
            })
            .is_err()
    );
    assert_eq!(edits.snapshot(), &source);
    edits
        .brush(&TerrainBrush {
            center_base_cell: [32, 32],
            radius_m: 2.0,
            operation: TerrainBrushOperation::HeightDelta { meters: 2.0 },
        })
        .unwrap();
    let changed = edits
        .build_candidate(&directory.0, Some(&baseline), PublishFault::None)
        .unwrap();
    assert!(
        edits
            .publish_candidate(&changed, &active, PublishFault::BeforeRootReplace)
            .is_err()
    );
    assert_eq!(std::fs::read(&active).unwrap(), old);
    assert!(
        edits
            .publish_candidate(&baseline, &active, PublishFault::None)
            .is_err(),
        "stale candidate cannot publish over current edits"
    );
    edits
        .publish_candidate(&changed, &active, PublishFault::None)
        .unwrap();
    assert_ne!(std::fs::read(&active).unwrap(), old);
}

#[test]
fn high_address_brush_is_origin_independent_and_weight_coverage_edits_cross_tiles() {
    let low = session();
    let high_origin = [1_i64 << 40, -(1_i64 << 40)];
    let mut high = TerrainEditSession::new(
        TerrainEditSnapshot::new(input(high_origin), CookRecipe::default()).unwrap(),
    )
    .unwrap();
    let mut low = low;
    for operation in [
        TerrainBrushOperation::HeightDelta { meters: 3.0 },
        TerrainBrushOperation::Coverage { value: 1 },
        TerrainBrushOperation::Weight {
            layer_id: 7,
            value: 255,
        },
    ] {
        low.brush(&TerrainBrush {
            center_base_cell: [32, 32],
            radius_m: 3.0,
            operation: operation.clone(),
        })
        .unwrap();
        high.brush(&TerrainBrush {
            center_base_cell: [high_origin[0] * 32 + 32, high_origin[1] * 32 + 32],
            radius_m: 3.0,
            operation,
        })
        .unwrap();
    }
    assert_eq!(
        low.snapshot().input.heights_m,
        high.snapshot().input.heights_m
    );
    assert_eq!(
        low.snapshot().input.coverage,
        high.snapshot().input.coverage
    );
    assert_eq!(low.snapshot().input.weights, high.snapshot().input.weights);
    for [x, z] in [[31, 31], [32, 31], [31, 32], [32, 32]] {
        assert_eq!(low.snapshot().input.coverage[z * 128 + x], 1);
    }
    assert_eq!(low.snapshot().input.weights[65 * 65 + 16 * 65 + 16], 255);
}

#[test]
fn distribution_edit_rebuilds_only_its_cell_and_preserves_other_baked_identities() {
    let directory = Directory::new();
    let mut snapshot = session().snapshot().clone();
    let namespace = uuid::Uuid::new_v4().to_string();
    snapshot.content_sources.push(ContentSource {
        version: 1,
        dataset_id: snapshot.input.dataset_id.clone().unwrap(),
        terrain_grid_id: snapshot.input.grid_id.clone().unwrap(),
        kind: ContentKind::Tree,
        cell_span: 32,
        recipe: ContentRecipe {
            namespace: namespace.clone(),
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
            id: 7,
            prototype_id: 1,
            candidate_stride: 8,
            slots_per_candidate: 1,
            density_multiplier: 255,
            min_normal_y: 0.0,
            scale_range: [1.0, 1.0],
        }],
        cells: (0..4)
            .flat_map(|x| {
                (0..4).map(move |z| ContentSourceCell {
                    cell: ContentCellKey { x, z },
                    field_resolution: 8,
                    density: vec![255; 64],
                    exclusion: vec![0; 64],
                    authored: vec![],
                })
            })
            .collect(),
    });
    let mut edits = TerrainEditSession::new(snapshot).unwrap();
    let before = edits
        .build_candidate(&directory.0, None, PublishFault::None)
        .unwrap();
    edits
        .brush(&TerrainBrush {
            center_base_cell: [16, 16],
            radius_m: 12.0,
            operation: TerrainBrushOperation::Distribution {
                namespace,
                density: 0,
                excluded: Some(true),
            },
        })
        .unwrap();
    let after = edits
        .build_candidate(&directory.0, Some(&before), PublishFault::None)
        .unwrap();
    assert_eq!(
        after.content[0].rebuilt_cells,
        vec![ContentCellKey { x: 0, z: 0 }]
    );
    assert_eq!(after.content[0].reused_cells.len(), 15);
    assert!(
        after.report.cooked_rebuilt.is_empty(),
        "distribution-only edits do not rerun terrain derivation"
    );
    let old = &before.content[0];
    let new = &after.content[0];
    for reference in &new.manifest.pages {
        if reference.cell != (ContentCellKey { x: 0, z: 0 }) {
            assert_eq!(new.pages[&reference.cell], old.pages[&reference.cell]);
        }
    }
    let reference = &old.manifest.pages[0];
    let old_ids: BTreeSet<_> =
        ContentPage::from_json(&old.pages[&reference.cell], &old.manifest, reference)
            .unwrap()
            .instances
            .into_iter()
            .map(|object| object.object_id)
            .collect();
    let reference = &new.manifest.pages[0];
    let new_ids: BTreeSet<_> =
        ContentPage::from_json(&new.pages[&reference.cell], &new.manifest, reference)
            .unwrap()
            .instances
            .into_iter()
            .map(|object| object.object_id)
            .collect();
    assert!(new_ids.is_subset(&old_ids));
    assert!(new_ids.len() < old_ids.len());
}
