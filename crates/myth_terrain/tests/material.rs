use myth_terrain::*;

fn root() -> Root {
    let input = cook::fixture_input(false);
    let mut root = cook::import_samples(&input).unwrap().root;
    root.layers = vec![
        Layer {
            id: 7,
            name: "grass".into(),
            material_slot: "grass".into(),
            uv_period_m: [3., 5.],
        },
        Layer {
            id: 29,
            name: "rock".into(),
            material_slot: "rock".into(),
            uv_period_m: [7., 11.],
        },
    ];
    root
}

#[test]
fn weight_texture_preserves_subcell_samples_and_stable_layer_identity() {
    let mut root = root();
    assert!(root.grid.weight_cells > root.grid.tile_cells);
    let side = root.grid.weight_cells as usize + 1;
    let samples = side * side;
    let mut weights = vec![0; samples * 2];
    for z in 0..side {
        for x in 0..side {
            let grass = if x == 33 { 255 } else { 128 };
            weights[z * side + x] = grass;
            weights[samples + z * side + x] = 255 - grass;
        }
    }
    let page = WeightPage {
        palette: vec![7, 29],
        weights,
    };
    let first = prepare_weight_texture(&root, &page, TerrainMaterialProfile::default()).unwrap();
    // The 33rd sample is halfway between adjacent height vertices; it must
    // survive preparation, with both channels still summing exactly to 255.
    assert_eq!(
        &first.rgba[(side + 33) * 4..(side + 34) * 4],
        &[255, 0, 0, 0]
    );
    assert_eq!(
        &first.rgba[(side + 32) * 4..(side + 33) * 4],
        &[128, 127, 0, 0]
    );
    root.layers.reverse();
    let reordered =
        prepare_weight_texture(&root, &page, TerrainMaterialProfile::default()).unwrap();
    assert_eq!(reordered.palette, vec![7, 29]);
    assert_eq!(first.rgba, reordered.rgba);
}

#[test]
fn procedural_base_precedes_painted_override_and_quantizes_once() {
    assert_eq!(
        compose_surface_weights(&[1., 0.], &[0., 1.], 0.25).unwrap(),
        vec![191, 64]
    );
    assert_eq!(
        compose_surface_weights(&[1., 3.], &[1., 0.], 1.).unwrap(),
        vec![255, 0]
    );
    assert_eq!(
        compose_surface_weights(&[1., 1., 1.], &[0., 0., 0.], 0.).unwrap(),
        vec![85, 85, 85]
    );
    assert!(compose_surface_weights(&[0., 0.], &[1., 0.], 0.).is_err());
    assert!(compose_surface_weights(&[1., 0.], &[0., 0.], 0.5).is_err());
}

#[test]
fn periodic_uvs_remain_continuous_at_negative_and_distant_page_boundaries() {
    let mut grid = root().grid;
    grid.cell_size_m = [0.125, 0.25];
    grid.max_lod = 2;
    let period = [3., 5.];
    for x in [-1_000_000_001, -1, 0, 1_000_000_000] {
        let left = stable_page_uv(&grid, PageCoord { lod: 0, x, z: 3 }, period).unwrap();
        let right = stable_page_uv(
            &grid,
            PageCoord {
                lod: 0,
                x: x + 1,
                z: 3,
            },
            period,
        )
        .unwrap();
        let end = (left[0] + left[2]).rem_euclid(1.);
        assert!(
            (end - right[0]).abs() < 2e-7,
            "UV phase discontinuity {left:?} {right:?}"
        );
        // Independent exact rational arithmetic: N*0.125 = 4m per tile.
        let numerator = (i128::from(x) * 4).rem_euclid(3);
        assert!((f64::from(left[0]) - numerator as f64 / 3.).abs() < 3e-8);
    }
    let coarse = stable_page_uv(
        &grid,
        PageCoord {
            lod: 1,
            x: -1,
            z: 0,
        },
        period,
    )
    .unwrap();
    let fine = stable_page_uv(
        &grid,
        PageCoord {
            lod: 0,
            x: -2,
            z: 0,
        },
        period,
    )
    .unwrap();
    assert_eq!(coarse[0].to_bits(), fine[0].to_bits());
}

#[test]
fn invalid_or_over_budget_layers_are_rejected_without_default_substitution() {
    let mut root = root();
    let samples = root.grid.weight_sample_count();
    let mut page = WeightPage {
        palette: vec![7],
        weights: vec![255; samples],
    };
    page.weights[5] = 0;
    assert!(prepare_weight_texture(&root, &page, TerrainMaterialProfile::default()).is_err());
    page.weights[5] = 255;
    page.palette[0] = 900;
    assert!(prepare_weight_texture(&root, &page, TerrainMaterialProfile::default()).is_err());
    root.layers = (0..5)
        .map(|id| Layer {
            id,
            name: id.to_string(),
            material_slot: id.to_string(),
            uv_period_m: [1., 1.],
        })
        .collect();
    let weights = vec![51; samples * 5];
    let over = WeightPage {
        palette: vec![0, 1, 2, 3, 4],
        weights,
    };
    assert!(matches!(
        prepare_weight_texture(&root, &over, TerrainMaterialProfile::default()),
        Err(Error::BudgetExceeded(_))
    ));
}

#[test]
fn importer_keeps_weight_identity_when_author_layer_order_changes() {
    let import = |order: [u32; 4]| {
        let mut input = cook::fixture_input(false);
        input.layers = order
            .into_iter()
            .map(|id| Layer {
                id,
                name: format!("layer{id}"),
                material_slot: format!("slot{id}"),
                uv_period_m: [4., 4.],
            })
            .collect();
        let width = input.tile_count[0] as usize * input.weight_cells as usize + 1;
        let height = input.tile_count[1] as usize * input.weight_cells as usize + 1;
        input.weights.clear();
        for id in order {
            for _ in 0..height {
                for x in 0..width {
                    let stripe = if x % 5 == 0 { 20 } else { 0 };
                    input.weights.push(match id {
                        7 => 101 - stripe,
                        13 => 74,
                        41 => 23 + stripe,
                        99 => 57,
                        _ => unreachable!(),
                    });
                }
            }
        }
        cook::import_samples(&input).unwrap()
    };
    let a = import([41, 7, 99, 13]);
    let b = import([13, 99, 7, 41]);
    let get_texture = |dataset: &cook::Dataset| {
        let PagePayload::Weight(weights) = &dataset.pages[&PageKey::new(WGHT, 0, -1, 0)].payload
        else {
            panic!("expected weights");
        };
        prepare_weight_texture(&dataset.root, weights, TerrainMaterialProfile::default()).unwrap()
    };
    let a = get_texture(&a);
    let b = get_texture(&b);
    assert_eq!(a.palette, vec![7, 13, 41, 99]);
    assert_eq!(&a.rgba[..4], &[81, 74, 43, 57]);
    assert_eq!(&a.rgba[4..8], &[101, 74, 23, 57]);
    assert_eq!(a.rgba, b.rgba);
}

#[test]
fn temporal_weight_fields_require_complete_coverage_and_charge_every_source() {
    let mut root = root();
    root.grid.max_lod = 1;
    let page = WeightPage {
        palette: vec![7],
        weights: vec![255; root.grid.weight_sample_count()],
    };
    let coord = PageCoord {
        lod: 1,
        x: -1,
        z: 0,
    };
    let current = [TerrainWeightSource {
        coord,
        weights: &page,
    }];
    let profile = TerrainMaterialProfile {
        max_page_texture_bytes: root.grid.weight_sample_count() as u64 * 4,
        ..Default::default()
    };
    // Exactly one source fits. Retaining the old field needs another complete
    // slice even when its stable IDs are the same; no temporal fallback occurs.
    assert!(prepare_weight_atlas(&root, coord, &current, &[], profile).is_ok());
    assert!(matches!(
        prepare_weight_atlas(&root, coord, &current, &current, profile),
        Err(Error::BudgetExceeded(_))
    ));
    let incomplete = [TerrainWeightSource {
        coord: PageCoord {
            lod: 0,
            x: -2,
            z: 0,
        },
        weights: &page,
    }];
    assert!(
        prepare_weight_atlas(
            &root,
            coord,
            &current,
            &incomplete,
            TerrainMaterialProfile::default()
        )
        .is_err()
    );
    let complete: Vec<_> = [-2, -1]
        .into_iter()
        .flat_map(|x| [0, 1].into_iter().map(move |z| PageCoord { lod: 0, x, z }))
        .map(|coord| TerrainWeightSource {
            coord,
            weights: &page,
        })
        .collect();
    let atlas = prepare_weight_atlas(
        &root,
        coord,
        &current,
        &complete,
        TerrainMaterialProfile::default(),
    )
    .unwrap();
    assert_eq!(atlas.rgba.len(), root.grid.weight_sample_count() * 4 * 5);
}

#[test]
fn temporal_atlas_ignores_exterior_finer_pages_that_cannot_contribute() {
    let mut root = root();
    root.grid.max_lod = 3;
    root.base_tile_bounds = TileBounds {
        min_x: -4,
        min_z: -4,
        max_x_exclusive: 8,
        max_z_exclusive: 8,
    };
    let red = WeightPage {
        palette: vec![7],
        weights: vec![255; root.grid.weight_sample_count()],
    };
    let blue = WeightPage {
        palette: vec![29],
        weights: vec![255; root.grid.weight_sample_count()],
    };
    let field = |interior, exterior| {
        let mut field = Vec::new();
        for x in 0..2 {
            for z in 0..2 {
                field.push(TerrainWeightSource {
                    coord: PageCoord { lod: 1, x, z },
                    weights: interior,
                });
            }
        }
        // This 2:1 material cut surrounds the four interior pages with finer
        // side/corner pages. They touch only the closed boundary; the coarser
        // interior owns every such point and cannot blend towards a finer page.
        for x in -1..=4 {
            for z in -1..=4 {
                if x == -1 || x == 4 || z == -1 || z == 4 {
                    field.push(TerrainWeightSource {
                        coord: PageCoord { lod: 0, x, z },
                        weights: exterior,
                    });
                }
            }
        }
        field
    };
    let current = field(&red, &blue);
    let previous = field(&blue, &red);
    let patch = PageCoord { lod: 2, x: 0, z: 0 };
    // Previously the two fields consumed 48 descriptors and rejected this
    // legal transition. The original interior texels and temporal colors stay
    // exact after omitting the exterior pages that have zero shader influence.
    validate_weight_atlas_sources(&root, patch, &current, &previous, 4).unwrap();
    let atlas = prepare_weight_atlas(
        &root,
        patch,
        &current,
        &previous,
        TerrainMaterialProfile::default(),
    )
    .unwrap();
    assert_eq!((atlas.current_count, atlas.previous_count), (4, 4));
    let slice_bytes = root.grid.weight_sample_count() * 4;
    assert!(
        atlas.rgba[..slice_bytes * 4]
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 0])
    );
    assert!(
        atlas.rgba[slice_bytes * 4..]
            .chunks_exact(4)
            .all(|pixel| pixel == [0, 255, 0, 0])
    );

    // A genuinely oversized temporal footprint still fails before RGBA
    // preparation. It must be partitioned by the runtime, never truncated.
    let dense: Vec<_> = (0..8)
        .flat_map(|x| (0..8).map(move |z| PageCoord { lod: 0, x, z }))
        .map(|coord| TerrainWeightSource {
            coord,
            weights: &red,
        })
        .collect();
    assert!(matches!(
        validate_weight_atlas_sources(&root, PageCoord { lod: 3, x: 0, z: 0 }, &dense, &[], 4),
        Err(Error::BudgetExceeded(_))
    ));
}

#[test]
#[allow(clippy::float_cmp)] // These small integer-address rectangles are exactly representable.
fn one_texel_weight_pages_keep_wide_coarse_and_recursive_corner_collars() {
    let mut root = root();
    root.grid.weight_cells = 1;
    root.grid.max_lod = 4;
    root.base_tile_bounds = TileBounds {
        min_x: -16,
        min_z: -16,
        max_x_exclusive: 16,
        max_z_exclusive: 16,
    };
    let red = WeightPage {
        palette: vec![7],
        weights: vec![255; 4],
    };
    let blue = WeightPage {
        palette: vec![29],
        weights: vec![255; 4],
    };
    let field = [
        TerrainWeightSource {
            coord: PageCoord { lod: 2, x: 0, z: 0 },
            weights: &blue,
        },
        TerrainWeightSource {
            coord: PageCoord {
                lod: 3,
                x: -1,
                z: 0,
            },
            weights: &blue,
        },
        TerrainWeightSource {
            coord: PageCoord {
                lod: 4,
                x: -1,
                z: -1,
            },
            weights: &red,
        },
    ];
    let patch = PageCoord { lod: 0, x: 1, z: 1 };
    validate_weight_atlas_sources(&root, patch, &field, &[], 4).unwrap();
    let atlas =
        prepare_weight_atlas(&root, patch, &field, &[], TerrainMaterialProfile::default()).unwrap();
    // Neither coarse page touches this patch. With W=1 their collars still
    // reach its interior, including the coarsest red corner correction.
    assert_eq!(atlas.lods, [4, 3, 2]);
    assert_eq!(atlas.rects[0], [-17., -17., -1., -1.]);
    assert_eq!(atlas.rects[1], [-9., -1., -1., 7.]);
    assert_eq!(&atlas.rgba[..4], &[255, 0, 0, 0]);
    assert_eq!(&atlas.rgba[16..20], &[0, 255, 0, 0]);
}
