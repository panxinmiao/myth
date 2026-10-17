use std::{collections::BTreeMap, sync::Arc};

use myth_terrain::*;

fn root(bounds: TileBounds) -> Arc<Root> {
    let region_bounds = bounds.at_lod(1).unwrap();
    let mut regions = Vec::new();
    for z in region_bounds.min_z..region_bounds.max_z_exclusive {
        for x in region_bounds.min_x..region_bounds.max_x_exclusive {
            regions.push(RegionRef {
                x,
                z,
                container: ContainerRef {
                    uri: format!("{x}_{z}.region"),
                    byte_length: 409,
                    index_byte_length: 408,
                    index_sha256: "0".repeat(64),
                },
            });
        }
    }
    Arc::new(Root {
        format: "myth-terrain".into(),
        version: FormatVersion::default(),
        profile: Profile::Source,
        dataset_id: "11111111-1111-4111-8111-111111111111".into(),
        revision_id: "22222222-2222-4222-8222-222222222222".into(),
        grid_id: "33333333-3333-4333-8333-333333333333".into(),
        grid: Grid {
            tile_cells: 32,
            weight_cells: 1,
            cell_size_m: [1., 1.],
            height_quantum_m: 1.,
            region_lod: 1,
            max_lod: 0,
        },
        base_tile_bounds: bounds,
        layers: vec![Layer {
            id: 0,
            name: "earth".into(),
            material_slot: "surface".into(),
            uv_period_m: [1., 1.],
        }],
        regions,
        overview: None,
        build: None,
        required_payloads: [COVR, HGHT, WGHT]
            .into_iter()
            .map(|kind| RequiredPayload {
                kind,
                payload_schema: 1,
                compression: 0,
            })
            .collect(),
        content_refs: Vec::new(),
        extensions: BTreeMap::new(),
    })
}
fn bounds(x: i64, z: i64, width: i64, height: i64) -> TileBounds {
    TileBounds {
        min_x: x,
        min_z: z,
        max_x_exclusive: x + width,
        max_z_exclusive: z + height,
    }
}
fn page(x: i64, z: i64, height: impl Fn(i64, i64) -> i64) -> Arc<TerrainSurfacePage> {
    let mut ticks = Vec::new();
    for iz in 0..=32 {
        for ix in 0..=32 {
            ticks.push(height(x * 32 + ix, z * 32 + iz));
        }
    }
    Arc::new(TerrainSurfacePage {
        coord: PageCoord { lod: 0, x, z },
        height: Arc::new(HeightPage { ticks }),
        coverage: Arc::new(CoveragePage {
            cells: vec![Coverage::Solid; 1024],
        }),
    })
}
fn snapshot(root: Arc<Root>, pages: Vec<Arc<TerrainSurfacePage>>) -> TerrainQuerySnapshot {
    TerrainQuerySnapshot::new(
        root,
        TerrainQueryFrame::default(),
        pages,
        TerrainQueryLimits::default(),
    )
    .unwrap()
}
fn solid(sample: TerrainSurfaceSample) -> TerrainSurfaceHit {
    match sample {
        TerrainSurfaceSample::Solid(hit) => hit,
        other => panic!("expected solid surface, got {other:?}"),
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

#[test]
fn unrepresentable_ray_arithmetic_is_an_error_not_clear_space() {
    let mut root = root(bounds(0, 0, 1, 1));
    Arc::make_mut(&mut root).grid.cell_size_m = [1e100, 1e100];
    let surface = snapshot(root, vec![page(0, 0, |_, _| 0)]);
    // The flat geometry and query inputs are finite, and the ray crosses it.
    // Its scalar triple product exceeds f64, so the caller must keep the
    // conservative unavailable/error policy rather than receive a false miss.
    assert_eq!(
        surface.raycast([2e99, 1e200, 3e99], [0., -1., 0.], 1e200),
        Err(TerrainQueryError::InvalidInput)
    );
}

#[test]
fn folded_cell_uses_render_triangles_and_geometric_normals() {
    // One corner is four metres high. The centre lies on the diagonal and is
    // two metres high; bilinear interpolation would produce one metre.
    let surface = page(0, 0, |x, z| if x == 1 && z == 1 { 4 } else { 0 });
    let snapshot = snapshot(root(bounds(0, 0, 1, 1)), vec![surface]);
    let centre = solid(snapshot.sample_height([0.5, 0.5]).unwrap());
    close(centre.height_m, 2.);
    let upper = solid(snapshot.sample_height([0.75, 0.25]).unwrap());
    close(upper.height_m, 1.);
    close(upper.normal[0], 0.);
    close(upper.normal[1], 1. / 17_f64.sqrt());
    close(upper.normal[2], -4. / 17_f64.sqrt());
    let lower = solid(snapshot.sample_height([0.25, 0.75]).unwrap());
    close(lower.height_m, 1.);
    close(lower.normal[0], -4. / 17_f64.sqrt());
    close(lower.normal[2], 0.);
    let ray = snapshot
        .raycast([0.75, 10., 0.25], [0., -3., 0.], 20.)
        .unwrap()
        .unwrap();
    close(ray.distance, 9.);
    for (ray_coordinate, sample_coordinate) in ray.position.into_iter().zip(upper.position) {
        close(ray_coordinate, sample_coordinate);
    }
    assert_eq!(ray.quality, TerrainQueryQuality::AuthoritativeLod0);
    let back = snapshot
        .raycast([0.75, -1., 0.25], [0., 1., 0.], 3.)
        .unwrap()
        .unwrap();
    close(back.distance, 2.);
}

#[test]
fn hole_outside_and_missing_are_different_results() {
    let mut surface = page(0, 0, |_, _| 0);
    Arc::make_mut(&mut Arc::make_mut(&mut surface).coverage).cells[2 * 32 + 3] = Coverage::Hole;
    let snapshot = snapshot(root(bounds(-1, 0, 2, 1)), vec![surface]);
    assert_eq!(
        snapshot.sample_height([3.5, 2.5]).unwrap(),
        TerrainSurfaceSample::Hole
    );
    assert!(
        snapshot
            .raycast([3.5, 10., 2.5], [0., -1., 0.], 20.)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        snapshot.sample_height([32., 2.5]).unwrap(),
        TerrainSurfaceSample::Outside
    );
    assert_eq!(
        snapshot.sample_height([-0.5, 2.5]),
        Err(TerrainQueryError::Unavailable)
    );
    assert!(
        snapshot
            .triangles_in_aabb([40., -10., 1.], [50., 10., 2.])
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        snapshot.raycast([-0.5, 10., 2.5], [0., -1., 0.], 20.),
        Err(TerrainQueryError::Unavailable)
    );
}

#[test]
fn closed_four_tile_corner_requires_every_touching_page() {
    let root = root(bounds(-1, -1, 2, 2));
    let positive = page(0, 0, |x, z| x + 2 * z);
    let incomplete = snapshot(root.clone(), vec![positive.clone()]);
    close(
        solid(incomplete.sample_height([0., 0.]).unwrap()).height_m,
        0.,
    );
    assert_eq!(
        incomplete.triangles_in_aabb([0., -1., 0.], [0., 1., 0.]),
        Err(TerrainQueryError::Unavailable)
    );
    let required = required_pages(
        &root,
        TerrainQueryFrame::default(),
        [0., -1., 0.],
        [0., 1., 0.],
        TerrainQueryLimits::default(),
    )
    .unwrap();
    assert_eq!(required.len(), 4);
    let complete = snapshot(
        root,
        vec![
            positive,
            page(-1, 0, |x, z| x + 2 * z),
            page(0, -1, |x, z| x + 2 * z),
            page(-1, -1, |x, z| x + 2 * z),
        ],
    );
    assert_eq!(
        complete
            .triangles_in_aabb([0., -1., 0.], [0., 1., 0.])
            .unwrap()
            .len(),
        8
    );
    close(
        solid(complete.sample_height([-0.25, 10.5]).unwrap()).height_m,
        20.75,
    );
    let ray = complete
        .raycast([0., 10., 0.], [0., -1., 0.], 20.)
        .unwrap()
        .unwrap();
    close(ray.distance, 10.);
}

#[test]
fn distant_integer_address_is_subtracted_before_fractional_sampling() {
    let tile = [-1_000_000_001, 1_000_000_000];
    let surface = page(tile[0], tile[1], |x, z| {
        x - tile[0] * 32 + 2 * (z - tile[1] * 32)
    });
    let frame = TerrainQueryFrame {
        origin_base_cells: [(tile[0] + 7) * 32, (tile[1] - 3) * 32],
        origin_height_m: 0.,
        anchor_tile: [7, -3],
        anchor_offset_m: [0.125, 3., 0.25],
        translation_m: [10., 5., -10.],
    };
    let snapshot = TerrainQuerySnapshot::new(
        root(bounds(tile[0], tile[1], 1, 1)),
        frame,
        [surface],
        TerrainQueryLimits::default(),
    )
    .unwrap();
    let hit = solid(snapshot.sample_height([10.625, -9.25]).unwrap());
    close(hit.height_m, 9.5);
    assert_eq!(hit.cell, [tile[0] * 32, tile[1] * 32]);
    let ray = snapshot
        .raycast([10.625, 20., -9.25], [0., -1., 0.], 20.)
        .unwrap()
        .unwrap();
    close(ray.distance, 10.5);
}

#[test]
fn ray_checks_full_interval_even_after_an_earlier_known_hit() {
    // This ray crosses y=0 in page zero but continues into a missing page.
    // A hit-only short circuit would conceal incomplete sweep coverage.
    let root = root(bounds(0, 0, 2, 1));
    let near = page(0, 0, |_, _| 0);
    let incomplete = snapshot(root.clone(), vec![near.clone()]);
    assert_eq!(
        incomplete.raycast([1., 1., 0.5], [1., -1., 0.], 50.),
        Err(TerrainQueryError::Unavailable)
    );
    let complete = snapshot(root, vec![near, page(1, 0, |_, _| 0)]);
    close(
        complete
            .raycast([1., 1., 0.5], [1., -1., 0.], 50.)
            .unwrap()
            .unwrap()
            .distance,
        2_f64.sqrt(),
    );
}

#[test]
fn query_budget_exhaustion_never_returns_partial_geometry() {
    let root = root(bounds(0, 0, 1, 1));
    let surface = page(0, 0, |_, _| 0);
    let limits = TerrainQueryLimits {
        max_cells: 4,
        max_triangles: 4,
    };
    let snapshot =
        TerrainQuerySnapshot::new(root, TerrainQueryFrame::default(), [surface], limits).unwrap();
    assert_eq!(
        snapshot.triangles_in_aabb([0.25, -1., 0.25], [1.25, 1., 1.25]),
        Err(TerrainQueryError::BudgetExceeded)
    );
    assert_eq!(
        snapshot.triangles_in_aabb([0.25, -1., 0.25], [3.25, 1., 3.25]),
        Err(TerrainQueryError::BudgetExceeded)
    );
    assert_eq!(
        snapshot.raycast([0.25, 10., 0.25], [1., 0., 1.], 15.),
        Err(TerrainQueryError::BudgetExceeded)
    );
}

#[test]
fn captured_pages_survive_eviction_and_copy_on_write_replacement() {
    let root = root(bounds(0, 0, 1, 1));
    let original = page(0, 0, |_, _| 2);
    let weak = Arc::downgrade(&original);
    let mut cache = BTreeMap::from([(original.coord, original)]);
    let captured = snapshot(root.clone(), cache.values().cloned().collect());
    // A cache replacing a page cannot modify the allocation owned by readers.
    let cached = cache.get_mut(&PageCoord { lod: 0, x: 0, z: 0 }).unwrap();
    Arc::make_mut(&mut Arc::make_mut(cached).height)
        .ticks
        .fill(7);
    let replacement = snapshot(root, cache.values().cloned().collect());
    cache.clear();
    assert!(weak.upgrade().is_some());
    close(
        solid(captured.sample_height([5.5, 5.5]).unwrap()).height_m,
        2.,
    );
    close(
        solid(replacement.sample_height([5.5, 5.5]).unwrap()).height_m,
        7.,
    );
    drop(captured);
    assert!(weak.upgrade().is_none());
}

#[test]
fn coplanar_ray_contacts_closed_dataset_edge_and_tiny_directions_normalize() {
    let snapshot = snapshot(root(bounds(0, 0, 1, 1)), vec![page(0, 0, |_, _| 0)]);
    let hit = snapshot
        .raycast([-1., 0., 0.5], [1., 0., 0.], 10.)
        .unwrap()
        .unwrap();
    close(hit.distance, 1.);
    let tiny = snapshot
        .raycast([0.5, 3., 0.5], [0., -1e-320, 0.], 4.)
        .unwrap()
        .unwrap();
    close(tiny.distance, 3.);
    assert!(
        snapshot
            .raycast([-1., 0.01, 0.5], [1., 0., 0.], 10.)
            .unwrap()
            .is_none()
    );
}
