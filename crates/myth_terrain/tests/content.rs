use myth_terrain::{
    content::*,
    cook::{self, SampleInput},
    *,
};
use std::{collections::BTreeSet, sync::Arc};

fn terrain(origin: [i64; 2]) -> cook::Dataset {
    cook::import_samples(&SampleInput {
        tile_cells: 32,
        weight_cells: 1,
        tile_origin: origin,
        tile_count: [2, 1],
        cell_size_m: [1., 1.],
        height_quantum_m: 0.01,
        heights_m: (0..33)
            .flat_map(|z| (0..65).map(move |x| f64::from(x) * 0.1 + f64::from(z) * 0.2))
            .collect(),
        coverage: Vec::new(),
        layers: Vec::new(),
        weights: Vec::new(),
        dataset_id: Some("11111111-1111-4111-8111-111111111111".into()),
        grid_id: Some("22222222-2222-4222-8222-222222222222".into()),
        region_lod: 1,
    })
    .unwrap()
}
fn source(terrain: &cook::Dataset) -> ContentSource {
    let span = 16;
    let b = terrain.root.base_tile_bounds;
    let cells = (b.min_z * 2..b.max_z_exclusive * 2)
        .flat_map(|z| {
            (b.min_x * 2..b.max_x_exclusive * 2).map(move |x| ContentSourceCell {
                cell: ContentCellKey { x, z },
                field_resolution: 4,
                density: vec![255; 16],
                exclusion: vec![0; 16],
                authored: Vec::new(),
            })
        })
        .collect();
    ContentSource {
        version: CONTENT_VERSION,
        dataset_id: terrain.root.dataset_id.clone(),
        terrain_grid_id: terrain.root.grid_id.clone(),
        kind: ContentKind::Tree,
        cell_span: span,
        recipe: ContentRecipe {
            namespace: "33333333-3333-4333-8333-333333333333".into(),
            version: 1,
            seed: 12345,
        },
        prototypes: vec![ContentPrototype {
            id: 3,
            kind: ContentKind::Tree,
            resource_uri: "models/oak.glb".into(),
            binding_slot: "oak".into(),
            interactive: true,
            load_distance_m: 90.,
        }],
        rules: vec![ContentScatterRule {
            id: 41,
            prototype_id: 3,
            candidate_stride: 4,
            slots_per_candidate: 1,
            density_multiplier: 255,
            min_normal_y: 0.5,
            scale_range: [0.8, 1.2],
        }],
        cells,
    }
}
fn instances(bake: &ContentBake) -> Vec<ContentInstance> {
    bake.manifest
        .pages
        .iter()
        .flat_map(|r| {
            ContentPage::from_json(&bake.pages[&r.cell], &bake.manifest, r)
                .unwrap()
                .instances
        })
        .collect()
}

#[test]
fn content_candidates_are_stable_across_order_workers_and_independent_cells() {
    let terrain = Arc::new(terrain([-1, -1]));
    let mut input = source(&terrain);
    let expected = bake_content(&input, &terrain, None).unwrap();
    input.cells.reverse();
    assert_eq!(
        bake_content(&input, &terrain, None).unwrap().pages,
        expected.pages
    );
    let workers = std::thread::scope(|scope| {
        input
            .cells
            .chunks(2)
            .map(|chunk| {
                let terrain = terrain.clone();
                let mut source = input.clone();
                source.cells = chunk.to_vec();
                scope.spawn(move || bake_content(&source, &terrain, None).unwrap())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    let merged = workers
        .into_iter()
        .flat_map(|b| b.pages)
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(merged, expected.pages);
    let all = instances(&expected);
    let ids = all
        .iter()
        .map(|v| v.object_id.clone())
        .collect::<BTreeSet<_>>();
    assert_eq!(ids.len(), all.len());
    assert!(!all.is_empty());
    for reference in &expected.manifest.pages {
        let page = ContentPage::from_json(
            &expected.pages[&reference.cell],
            &expected.manifest,
            reference,
        )
        .unwrap();
        let bounds = reference.cell.bounds(16).unwrap();
        assert!(
            page.instances
                .iter()
                .all(|v| bounds.contains(v.position_base_cell[0], v.position_base_cell[1]))
        );
    }
}

#[test]
fn content_high_and_negative_addresses_keep_subcell_placement_and_surface() {
    for origin in [[1_i64 << 40, -(1_i64 << 40)], [-(1_i64 << 40), 1_i64 << 40]] {
        let data = terrain(origin);
        let baked = bake_content(&source(&data), &data, None).unwrap();
        for instance in instances(&baked) {
            let local_x =
                (instance.position_base_cell[0] - origin[0] * 32) as f64 + instance.offset_m[0];
            let local_z =
                (instance.position_base_cell[1] - origin[1] * 32) as f64 + instance.offset_m[2];
            assert!((instance.offset_m[1] - (local_x * 0.1 + local_z * 0.2)).abs() < 1e-10);
            assert!(instance.offset_m[0] > 0.0 && instance.offset_m[0] < 1.0);
        }
        let bytes = baked.manifest.to_json().unwrap();
        assert_eq!(ContentManifest::from_json(&bytes).unwrap(), baked.manifest);
    }
}

#[test]
fn content_authored_removal_and_distribution_edits_do_not_renumber_survivors() {
    let data = terrain([0, 0]);
    let mut input = source(&data);
    input.rules.clear();
    for (i, id) in [
        "44444444-4444-4444-8444-444444444444",
        "55555555-5555-4555-8555-555555555555",
        "66666666-6666-4666-8666-666666666666",
    ]
    .iter()
    .enumerate()
    {
        input.cells[0].authored.push(ContentAuthoredInstance {
            id: (*id).into(),
            prototype_id: 3,
            position_base_cell: [i64::try_from(i).unwrap(), 0],
            offset_m: [0.25, 0.0, 0.75],
            yaw_radians: 0.,
            scale: 1.,
        });
    }
    let before = bake_content(&input, &data, None).unwrap();
    let removed_id = instances(&before)
        .into_iter()
        .find(|i| i.position_base_cell == [1, 0])
        .unwrap()
        .object_id;
    input.cells[0].authored.remove(1);
    let after = bake_content(&input, &data, Some(&before)).unwrap();
    let expected = instances(&before)
        .into_iter()
        .filter(|i| i.object_id != removed_id)
        .collect::<Vec<_>>();
    assert_eq!(instances(&after), expected);
    assert_eq!(after.manifest.recipe_hash, before.manifest.recipe_hash);
    assert_eq!(after.rebuilt_cells, vec![input.cells[0].cell]);
    input.recipe.version += 1;
    let upgraded = bake_content(&input, &data, None).unwrap();
    assert_ne!(upgraded.manifest.recipe_hash, after.manifest.recipe_hash);
}

#[test]
fn content_placement_uses_exact_triangles_and_respects_holes_and_exclusion() {
    let mut data = terrain([0, 0]);
    let height = data
        .pages
        .get_mut(&PageKey {
            coord: PageCoord { lod: 0, x: 0, z: 0 },
            kind: HGHT,
        })
        .unwrap();
    let PagePayload::Height(h) = &mut height.payload else {
        panic!()
    };
    h.ticks[0] = 0;
    h.ticks[1] = 0;
    h.ticks[33] = 0;
    h.ticks[34] = 400;
    let mut input = source(&data);
    input.rules.clear();
    input.cells.truncate(1);
    input.cells[0].authored.push(ContentAuthoredInstance {
        id: "44444444-4444-4444-8444-444444444444".into(),
        prototype_id: 3,
        position_base_cell: [0, 0],
        offset_m: [0.75, 0., 0.25],
        yaw_radians: 0.,
        scale: 1.,
    });
    let baked = bake_content(&input, &data, None).unwrap();
    let item = &instances(&baked)[0];
    assert!((item.offset_m[1] - 1.0).abs() < 1e-12); // Bilinear gives 0.75, fixed triangle gives 1.
    let coverage = data
        .pages
        .get_mut(&PageKey {
            coord: PageCoord { lod: 0, x: 0, z: 0 },
            kind: COVR,
        })
        .unwrap();
    let PagePayload::Coverage(c) = &mut coverage.payload else {
        panic!()
    };
    c.cells[0] = Coverage::Hole;
    assert!(bake_content(&input, &data, None).is_err());
    input.cells[0].authored.clear();
    input.rules = source(&data).rules;
    input.cells[0].exclusion.fill(1);
    assert!(instances(&bake_content(&input, &data, None).unwrap()).is_empty());
    input.cells[0].exclusion.fill(0);
    input.rules[0].candidate_stride = 1;
    let all = instances(&bake_content(&input, &data, None).unwrap());
    assert!(!all.is_empty());
    assert!(all.iter().all(|i| i.position_base_cell != [0, 0]));
}

#[test]
fn content_cache_tracks_local_dependencies_inside_a_shared_terrain_page() {
    let mut data = terrain([0, 0]);
    let mut input = source(&data);
    let original = bake_content(&input, &data, None).unwrap();
    input.cells[0].density.fill(0);
    let edited = bake_content(&input, &data, Some(&original)).unwrap();
    assert_eq!(edited.rebuilt_cells, vec![input.cells[0].cell]);
    assert_eq!(edited.reused_cells.len(), input.cells.len() - 1);
    assert_eq!(edited.manifest.recipe_hash, original.manifest.recipe_hash);
    let PagePayload::Height(h) = &mut data
        .pages
        .get_mut(&PageKey {
            coord: PageCoord { lod: 0, x: 0, z: 0 },
            kind: HGHT,
        })
        .unwrap()
        .payload
    else {
        panic!()
    };
    h.ticks[8 * 33 + 8] += 100;
    let interior = bake_content(&input, &data, Some(&edited)).unwrap();
    assert_eq!(interior.rebuilt_cells, vec![ContentCellKey { x: 0, z: 0 }]);
    let PagePayload::Height(h) = &mut data
        .pages
        .get_mut(&PageKey {
            coord: PageCoord { lod: 0, x: 0, z: 0 },
            kind: HGHT,
        })
        .unwrap()
        .payload
    else {
        panic!()
    };
    h.ticks[8 * 33 + 16] += 100;
    let boundary = bake_content(&input, &data, Some(&interior)).unwrap();
    assert_eq!(
        boundary.rebuilt_cells,
        vec![ContentCellKey { x: 0, z: 0 }, ContentCellKey { x: 1, z: 0 }]
    );
    for cell in &boundary.reused_cells {
        assert_eq!(boundary.pages[cell], interior.pages[cell]);
    }
}

#[test]
fn content_codecs_reject_tampering_wrong_ownership_and_unsupported_recipes() {
    let data = terrain([0, 0]);
    let mut input = source(&data);
    let bake = bake_content(&input, &data, None).unwrap();
    let reference = &bake.manifest.pages[0];
    let bytes = &bake.pages[&reference.cell];
    let mut corrupt = bytes.clone();
    corrupt[3] ^= 1;
    assert!(ContentPage::from_json(&corrupt, &bake.manifest, reference).is_err());
    let mut page = ContentPage::from_json(bytes, &bake.manifest, reference).unwrap();
    page.instances[0].position_base_cell[0] = 16;
    assert!(page.to_json(&bake.manifest).is_err());
    let mut manifest = bake.manifest.clone();
    manifest.version += 1;
    assert!(manifest.to_json().is_err());
    input.rules[0].candidate_stride = 3;
    assert!(bake_content(&input, &data, None).is_err());
    assert!(ContentManifest::from_json(&vec![b' '; MAX_CONTENT_MANIFEST_BYTES + 1]).is_err());
}

#[test]
fn content_publication_authenticates_files_and_rejects_stale_surface_without_replacing_root() {
    let folder = std::env::temp_dir().join(format!("myth-content-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&folder).unwrap();
    let mut data = terrain([0, 0]);
    let input = source(&data);
    let baked = bake_content(&input, &data, None).unwrap();
    let manifest_path = publish_content(&baked, &folder.join("content")).unwrap();
    let relative = format!(
        "content/{}",
        manifest_path.file_name().unwrap().to_str().unwrap()
    );
    data.root.content_refs = vec![baked.manifest.content_ref(relative).unwrap()];
    let root_path = folder.join("world.myth-terrain");
    cook::publish(&mut data, &root_path, 3, cook::PublishFault::None).unwrap();
    let root_before = std::fs::read(&root_path).unwrap();
    let loaded = cook::read_dataset(&root_path).unwrap();
    let cooked = cook::cook(&loaded, &cook::CookRecipe::default()).unwrap();
    assert_eq!(cooked.root.content_refs, data.root.content_refs);
    let PagePayload::Height(h) = &mut data
        .pages
        .get_mut(&PageKey {
            coord: PageCoord { lod: 0, x: 0, z: 0 },
            kind: HGHT,
        })
        .unwrap()
        .payload
    else {
        panic!()
    };
    h.ticks[8 * 33 + 8] += 100;
    assert!(validate_content_dependencies(&data, &folder).is_err());
    assert_eq!(std::fs::read(&root_path).unwrap(), root_before);
    let page_path = folder.join("content").join(&baked.manifest.pages[0].uri);
    std::fs::write(page_path, b"broken").unwrap();
    assert!(validate_content_dependencies(&loaded, &folder).is_err());
    std::fs::remove_dir_all(&folder).unwrap();
}
