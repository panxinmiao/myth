use myth_terrain::{Layer, PagePayload, WGHT, cook, linear_content::*};

#[test]
fn linear_dependency_survives_cooker_removing_zero_weight_layers_and_detects_real_repaint() {
    let mut input = cook::fixture_input(false);
    input.layers = vec![
        Layer {
            id: 1,
            name: "soil".into(),
            material_slot: "soil".into(),
            uv_period_m: [4., 4.],
        },
        Layer {
            id: 7,
            name: "unused road".into(),
            material_slot: "road".into(),
            uv_period_m: [2., 2.],
        },
    ];
    let samples = 129 * 129;
    input.weights = vec![0; samples * 2];
    input.weights[..samples].fill(255);
    let data = cook::import_samples(&input).unwrap();
    let source = LinearContentSource {
        version: LINEAR_CONTENT_VERSION,
        dataset_id: data.root.dataset_id.clone(),
        terrain_grid_id: data.root.grid_id.clone(),
        namespace: "10000000-0000-4000-8000-000000000001".into(),
        features: vec![LinearFeature {
            id: "10000000-0000-4000-8000-000000000002".into(),
            kind: LinearKind::Bridge,
            points: vec![
                LinearPoint {
                    base_cell: [-16, 24],
                    offset_m: [0., 10., 0.],
                },
                LinearPoint {
                    base_cell: [16, 24],
                    offset_m: [0., 10., 0.],
                },
            ],
            width_m: 4.,
            shoulder_m: 0.,
            bed_depth_m: 0.,
            wall_height_m: 0.,
            layer_id: None,
            binding_slot: "bridge".into(),
        }],
    };
    let mut baked = bake_linear_content(&data, &source).unwrap();
    let folder = std::env::temp_dir().join(format!("myth-linear-palette-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = publish_linear_content(&baked, &folder).unwrap();
    let reference = baked
        .manifest
        .content_ref(path.file_name().unwrap().to_str().unwrap().into())
        .unwrap();
    baked.terrain.root.content_refs = vec![reference.clone()];
    cook::publish(
        &mut baked.terrain,
        &folder.join("source.myth-terrain"),
        3,
        cook::PublishFault::None,
    )
    .unwrap();
    let mut cooked = cook::cook(&baked.terrain, &cook::CookRecipe::default()).unwrap();
    assert!(
        baked
            .terrain
            .pages
            .iter()
            .filter(|(k, _)| k.kind == WGHT)
            .all(
                |(_, page)| matches!(&page.payload, PagePayload::Weight(w) if w.palette == [1, 7])
            )
    );
    assert!(
        cooked
            .pages
            .iter()
            .filter(|(k, _)| k.kind == WGHT && k.coord.lod == 0)
            .all(|(_, page)| matches!(&page.payload, PagePayload::Weight(w) if w.palette == [1]))
    );
    cook::publish(
        &mut cooked,
        &folder.join("cooked.myth-terrain"),
        3,
        cook::PublishFault::None,
    )
    .unwrap();
    validate_linear_dependency(&cooked, &folder, &reference).unwrap();
    let (_, page) = cooked
        .pages
        .iter_mut()
        .find(|(k, _)| k.kind == WGHT && k.coord.lod == 0)
        .unwrap();
    if let PagePayload::Weight(weights) = &mut page.payload {
        weights.palette[0] = 7;
    }
    assert!(
        validate_linear_dependency(&cooked, &folder, &reference).is_err(),
        "A real material repaint must invalidate linear composition"
    );
    std::fs::remove_dir_all(folder).unwrap();
}
