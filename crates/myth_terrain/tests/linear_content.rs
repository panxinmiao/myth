use myth_terrain::{
    cook::{self, SampleInput},
    linear_content::*,
    *,
};
use std::collections::BTreeSet;

fn terrain(origin: [i64; 2]) -> cook::Dataset {
    let nx = 128;
    let nz = 64;
    let count = (nx + 1) * (nz + 1);
    let mut weights = vec![0; count * 2];
    weights[..count].fill(255);
    cook::import_samples(&SampleInput {
        tile_cells: 32,
        weight_cells: 32,
        tile_origin: origin,
        tile_count: [4, 2],
        cell_size_m: [1., 1.],
        height_quantum_m: 0.01,
        heights_m: vec![10.; count],
        coverage: vec![0; nx * nz],
        layers: vec![
            Layer {
                id: 1,
                name: "soil".into(),
                material_slot: "soil".into(),
                uv_period_m: [4., 4.],
            },
            Layer {
                id: 7,
                name: "path".into(),
                material_slot: "path".into(),
                uv_period_m: [2., 2.],
            },
        ],
        weights,
        dataset_id: Some("11111111-1111-4111-8111-111111111111".into()),
        grid_id: Some("22222222-2222-4222-8222-222222222222".into()),
        region_lod: 1,
    })
    .unwrap()
}
fn point(origin: [i64; 2], x: i64, z: i64, height: f64) -> LinearPoint {
    LinearPoint {
        base_cell: [origin[0] * 32 + x, origin[1] * 32 + z],
        offset_m: [0., height, 0.],
    }
}
fn source(data: &cook::Dataset) -> LinearContentSource {
    let origin = [
        data.root.base_tile_bounds.min_x,
        data.root.base_tile_bounds.min_z,
    ];
    let feature =
        |id: &str, kind, points, width, shoulder, bed, wall, layer, slot: &str| LinearFeature {
            id: id.into(),
            kind,
            points,
            width_m: width,
            shoulder_m: shoulder,
            bed_depth_m: bed,
            wall_height_m: wall,
            layer_id: layer,
            binding_slot: slot.into(),
        };
    LinearContentSource {
        version: LINEAR_CONTENT_VERSION,
        dataset_id: data.root.dataset_id.clone(),
        terrain_grid_id: data.root.grid_id.clone(),
        namespace: "33333333-3333-4333-8333-333333333333".into(),
        features: vec![
            feature(
                "40000000-0000-4000-8000-000000000001",
                LinearKind::Road,
                vec![point(origin, 8, 30, 3.), point(origin, 120, 30, 7.)],
                6.,
                3.,
                0.,
                0.,
                Some(7),
                "road",
            ),
            feature(
                "40000000-0000-4000-8000-000000000002",
                LinearKind::River,
                vec![point(origin, 8, 48, 4.), point(origin, 120, 48, 4.)],
                8.,
                3.,
                3.,
                0.,
                Some(7),
                "water",
            ),
            feature(
                "40000000-0000-4000-8000-000000000003",
                LinearKind::Bridge,
                vec![point(origin, 48, 12, 18.), point(origin, 80, 12, 18.)],
                5.,
                0.,
                0.,
                0.,
                None,
                "bridge",
            ),
            feature(
                "40000000-0000-4000-8000-000000000004",
                LinearKind::CaveWall,
                vec![point(origin, 70, 20, 3.), point(origin, 70, 28, 3.)],
                0.,
                0.,
                0.,
                8.,
                None,
                "wall",
            ),
        ],
    }
}
fn surface(data: &cook::Dataset, x: i64, z: i64) -> f64 {
    let coord = PageCoord {
        lod: 0,
        x: x.div_euclid(32),
        z: z.div_euclid(32),
    };
    let PagePayload::Height(page) = &data.pages[&PageKey { coord, kind: HGHT }].payload else {
        panic!()
    };
    page.ticks[(z.rem_euclid(32) * 33 + x.rem_euclid(32)) as usize] as f64
        * data.root.grid.height_quantum_m
}
fn world_vertices(mesh: &LinearMesh, origin: [i64; 2]) -> Vec<[f64; 3]> {
    mesh.vertices
        .iter()
        .map(|v| {
            [
                (mesh.origin_base_cell[0] - origin[0]) as f64 + f64::from(v[0]),
                mesh.origin_height_m + f64::from(v[1]),
                (mesh.origin_base_cell[1] - origin[1]) as f64 + f64::from(v[2]),
            ]
        })
        .collect()
}

#[test]
fn linear_roads_and_river_beds_bake_height_and_weights_but_water_and_bridges_are_separate() {
    let data = terrain([0, 0]);
    let baked = bake_linear_content(&data, &source(&data)).unwrap();
    assert!((surface(&baked.terrain, 64, 30) - 5.).abs() < 1e-12);
    assert!((surface(&baked.terrain, 64, 48) - 1.).abs() < 1e-12);
    assert_eq!(surface(&baked.terrain, 64, 12).to_bits(), 10_f64.to_bits());
    let coord = PageCoord { lod: 0, x: 2, z: 0 };
    let PagePayload::Weight(page) = &baked.terrain.pages[&PageKey { coord, kind: WGHT }].payload
    else {
        panic!()
    };
    let plane = 33 * 33;
    let layer = page.palette.iter().position(|id| *id == 7).unwrap();
    assert_eq!(page.weights[layer * plane + 30 * 33], 255);
    let all = baked
        .pages
        .values()
        .flat_map(|p| &p.meshes)
        .collect::<Vec<_>>();
    let water = all
        .iter()
        .filter(|m| m.kind == LinearKind::River)
        .collect::<Vec<_>>();
    assert!(!water.is_empty());
    assert!(water.iter().all(|m| {
        !m.collidable
            && world_vertices(m, [0, 0])
                .iter()
                .all(|v| (v[1] - 4.).abs() < 1e-6)
    }));
    assert!(
        all.iter()
            .filter(|m| m.kind == LinearKind::Bridge)
            .all(|m| m.collidable
                && world_vertices(m, [0, 0])
                    .iter()
                    .all(|v| (v[1] - 18.).abs() < 1e-6))
    );
    assert!(!baked.impact.height_tiles.is_empty());
    assert!(!baked.impact.weight_tiles.is_empty());
}

#[test]
fn linear_region_seams_share_author_and_endpoints_at_high_and_negative_addresses() {
    for origin in [[0, 0], [1_i64 << 40, -(1_i64 << 40)]] {
        let data = terrain(origin);
        let baked = bake_linear_content(&data, &source(&data)).unwrap();
        let anchor = [origin[0] * 32, origin[1] * 32];
        let left = LinearRegionKey {
            x: origin[0] / 2,
            z: origin[1] / 2,
        };
        let right = LinearRegionKey {
            x: left.x + 1,
            z: left.z,
        };
        for kind in [LinearKind::Road, LinearKind::River, LinearKind::Bridge] {
            let edge = |key: &LinearRegionKey| {
                baked.pages[key]
                    .meshes
                    .iter()
                    .filter(|m| m.kind == kind)
                    .flat_map(|m| {
                        world_vertices(m, anchor)
                            .into_iter()
                            .filter(|v| (v[0] - 64.).abs() < 1e-5)
                            .map(move |v| {
                                (
                                    m.author_id.clone(),
                                    m.source_segment,
                                    (v[1] * 10000.).round() as i64,
                                    (v[2] * 10000.).round() as i64,
                                )
                            })
                    })
                    .collect::<BTreeSet<_>>()
            };
            let a = edge(&left);
            let b = edge(&right);
            assert!(!a.is_empty());
            assert_eq!(a, b);
        }
        for (key, page) in &baked.pages {
            for mesh in &page.meshes {
                assert_eq!(mesh.origin_base_cell, [key.x * 64, key.z * 64]);
                assert!(
                    mesh.vertices
                        .iter()
                        .all(|p| p[0] >= 0. && p[0] <= 64. && p[2] >= 0. && p[2] <= 64.)
                );
            }
        }
    }
}

#[test]
fn linear_road_does_not_fill_holes_and_explicit_wall_keeps_vertical_geometry() {
    let coord = PageCoord { lod: 0, x: 2, z: 0 };
    let mut samples = cook::export_samples(&terrain([0, 0])).unwrap();
    samples.coverage[30 * 128 + 64] = 1;
    let data = cook::import_samples(&samples).unwrap();
    let baked = bake_linear_content(&data, &source(&data)).unwrap();
    let PagePayload::Coverage(page) = &baked.terrain.pages[&PageKey { coord, kind: COVR }].payload
    else {
        panic!()
    };
    assert_eq!(page.cells[30 * 32], Coverage::Hole);
    for mesh in baked
        .pages
        .values()
        .flat_map(|p| &p.meshes)
        .filter(|m| m.kind == LinearKind::Road)
    {
        let vertices = world_vertices(mesh, [0, 0]);
        for triangle in mesh.indices.chunks_exact(3) {
            let x = triangle
                .iter()
                .map(|i| vertices[*i as usize][0])
                .sum::<f64>()
                / 3.;
            let z = triangle
                .iter()
                .map(|i| vertices[*i as usize][2])
                .sum::<f64>()
                / 3.;
            assert!(!(x > 64. && x < 65. && z > 30. && z < 31.));
        }
    }
    let walls = baked
        .pages
        .values()
        .flat_map(|p| &p.meshes)
        .filter(|m| m.kind == LinearKind::CaveWall)
        .collect::<Vec<_>>();
    assert!(!walls.is_empty());
    assert!(
        walls
            .iter()
            .all(|m| m.collidable && m.normals.iter().all(|n| n[1].abs() < 1e-6))
    );
    let ys = walls
        .iter()
        .flat_map(|m| world_vertices(m, [0, 0]).into_iter().map(|p| p[1] as i32))
        .collect::<BTreeSet<_>>();
    assert_eq!(ys, BTreeSet::from([3, 11]));
}

#[test]
fn linear_local_author_edit_preserves_unaffected_region_bytes_and_order_is_irrelevant() {
    let data = terrain([0, 0]);
    let mut input = source(&data);
    input.features.retain(|f| f.kind == LinearKind::Road);
    input.features.push(LinearFeature {
        id: "50000000-0000-4000-8000-000000000005".into(),
        kind: LinearKind::Bridge,
        points: vec![point([0, 0], 8, 8, 12.), point([0, 0], 24, 8, 12.)],
        width_m: 4.,
        shoulder_m: 0.,
        bed_depth_m: 0.,
        wall_height_m: 0.,
        layer_id: None,
        binding_slot: "local-bridge".into(),
    });
    let before = bake_linear_content(&data, &input).unwrap();
    input.features.reverse();
    let reordered = bake_linear_content(&data, &input).unwrap();
    assert_eq!(before.pages, reordered.pages);
    input.features[0].points[0].offset_m[1] = 14.;
    input.features[0].points[1].offset_m[1] = 14.;
    let after = bake_linear_content(&data, &input).unwrap();
    let near = LinearRegionKey { x: 0, z: 0 };
    let far = LinearRegionKey { x: 1, z: 0 };
    assert_ne!(before.pages[&near], after.pages[&near]);
    assert_eq!(before.pages[&far], after.pages[&far]);
    assert_eq!(
        before
            .manifest
            .pages
            .iter()
            .find(|p| p.region == far)
            .unwrap(),
        after
            .manifest
            .pages
            .iter()
            .find(|p| p.region == far)
            .unwrap()
    );
}

#[test]
fn linear_published_dependencies_survive_terrain_cooking_and_reject_corruption() {
    let data = terrain([0, 0]);
    let mut baked = bake_linear_content(&data, &source(&data)).unwrap();
    let folder = std::env::temp_dir().join(format!("myth-linear-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&folder).unwrap();
    let manifest = publish_linear_content(&baked, &folder.join("linear")).unwrap();
    let uri = format!("linear/{}", manifest.file_name().unwrap().to_str().unwrap());
    let reference = baked.manifest.content_ref(uri).unwrap();
    baked.terrain.root.content_refs = vec![reference.clone()];
    cook::publish(
        &mut baked.terrain,
        &folder.join("source.myth-terrain"),
        3,
        cook::PublishFault::None,
    )
    .unwrap();
    let mut cooked = cook::cook(&baked.terrain, &cook::CookRecipe::default()).unwrap();
    cook::publish(
        &mut cooked,
        &folder.join("world.myth-terrain"),
        3,
        cook::PublishFault::None,
    )
    .unwrap();
    validate_linear_dependency(&cooked, &folder, &reference).unwrap();
    std::fs::write(
        folder.join("linear").join(&baked.manifest.pages[0].uri),
        b"corrupt",
    )
    .unwrap();
    assert!(validate_linear_dependency(&cooked, &folder, &reference).is_err());
    std::fs::remove_dir_all(folder).unwrap();
}
