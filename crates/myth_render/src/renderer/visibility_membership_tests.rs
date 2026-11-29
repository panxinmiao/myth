#[test]
fn visibility_membership_freezes_only_active_rows_and_assets() {
    use crate::graph::asset_frame::RenderAssetSource;

    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.ssao.set_enabled(false);
    let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
    let active = assets.materials.add(UnlitMaterial::new(Vec4::ONE));
    let dormant = assets.materials.add(UnlitMaterial::new(Vec4::ZERO));
    let keep = scene.add_mesh(Mesh::new(geometry, active));
    let hidden: Vec<_> = (0..256)
        .map(|_| {
            let node = scene.add_mesh(Mesh::new(geometry, dormant));
            scene.edit_node(node).set_visible(false);
            node
        })
        .collect();
    let mut producer = OwnedViewExtractor::default();
    let camera_sample = camera(0.0);
    let mut capture = |scene: &mut Scene, expected: &[NodeHandle]| {
        let packet = producer
            .capture(
                &scene.publish_frame(),
                &camera_sample,
                &assets,
                FrameTime::default(),
            )
            .unwrap();
        let mut retained = ExtractedScene::new();
        let camera = Camera::new_perspective(45.0, 1.0, 0.1).extract_render_camera();
        retained.install_owned_inputs(&packet.world.0.scene, &camera, 0.0, 16, false);
        let rows: Vec<_> = retained
            .render_items
            .iter()
            .map(|row| row.node_handle)
            .collect();
        assert_eq!(rows, expected);
        assert_eq!(retained.render_item_count(), expected.len());
        packet
    };
    let selects_dormant = |packet: &OwnedViewSnapshot| {
        RenderAssetSource::Extracted(packet.inputs.assets())
            .recipe(dormant)
            .is_some()
    };
    let dormant_material = assets.materials.get(dormant).unwrap();
    let edits = dormant_material.publication_gate().write();
    let first = capture(&mut scene, &[keep]);
    assert!(!selects_dormant(&first));
    drop(edits);

    let old = hidden[0];
    scene.edit_node(old).set_visible(true);
    let pending = capture(&mut scene, &[keep, old]);
    assert!(selects_dormant(&pending));
    scene.edit_node(old).set_visible(false);
    let omitted = capture(&mut scene, &[keep]);
    assert!(!selects_dormant(&omitted));
    scene.remove_node(old);
    let next = scene.add_mesh(Mesh::new(geometry, active));
    assert_new_generation(old, next);
    let latest = capture(&mut scene, &[keep, next]);
    assert!(!selects_dormant(&latest));
    assert!(selects_dormant(&pending));

    // A fresh consumer can install an old packet after its source node was
    // removed, then skip a publication and recover directly to the new slot.
    let camera = Camera::new_perspective(45.0, 1.0, 0.1).extract_render_camera();
    let mut consumer = ExtractedScene::new();
    consumer.install_owned_inputs(&pending.world.0.scene, &camera, 0.0, 16, false);
    assert_eq!(consumer.render_items[1].node_handle, old);
    consumer.mark_world_history_submitted();
    consumer.install_owned_inputs(&latest.world.0.scene, &camera, 0.0, 16, false);
    assert_eq!(consumer.render_items.len(), 2);
    assert_eq!(consumer.render_items[1].node_handle, next);
    assert_eq!(
        consumer.render_items[1].world_matrix,
        consumer.render_items[1].prev_world_matrix
    );
}

#[test]
fn visibility_membership_permutations_match_cold_rows_and_caster_facts() {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
    let opaque = assets.materials.add(UnlitMaterial::new(Vec4::ONE));
    let blend = assets
        .materials
        .add(UnlitMaterial::new(Vec4::ONE).with_alpha_mode(AlphaMode::Blend));
    let nodes = std::array::from_fn::<_, 5, _>(|i| {
        let mut mesh = Mesh::new(geometry, if i % 2 == 0 { opaque } else { blend });
        mesh.cast_shadows = i % 3 != 1;
        let node = scene.add_mesh(mesh);
        scene
            .edit_node(node)
            .set_position(i as f32, i as f32 * 2.0, 0.0);
        node
    });
    let camera = Camera::new_perspective(45.0, 1.0, 0.1).extract_render_camera();
    let mut retained = ExtractedScene::new();
    let set_visibility = |scene: &mut Scene, mask: u32| {
        for (i, node) in nodes.iter().enumerate() {
            scene.edit_node(*node).set_visible(mask & (1 << i) != 0);
        }
    };
    let extract = |render_scene: &mut ExtractedScene, frame: &myth_scene::SceneFrame<'_>| {
        render_scene.extract_published(
            frame.scene(),
            &frame.mutations(),
            &camera,
            &assets,
            0.0,
            16,
            true,
        );
    };
    for from in 0..(1 << nodes.len()) {
        for to in 0..(1 << nodes.len()) {
            set_visibility(&mut scene, from);
            extract(&mut retained, &scene.publish_frame());
            set_visibility(&mut scene, to);
            let frame = scene.publish_frame();
            extract(&mut retained, &frame);
            let mut cold = ExtractedScene::new();
            extract(&mut cold, &frame);
            let ids = |world: &ExtractedScene| {
                world
                    .render_items
                    .iter()
                    .map(|r| (r.node_handle, r.material, r.cast_shadows))
                    .collect::<Vec<_>>()
            };
            assert_eq!(ids(&retained), ids(&cold), "visible mask {from} to {to}");
            for node in nodes {
                let mapped = retained.row_for_node(node).map(|row| row.node_handle);
                assert_eq!(mapped, cold.row_for_node(node).map(|row| row.node_handle));
            }
            assert_eq!(
                retained.gpu_driven_workload_synopsis(),
                cold.gpu_driven_workload_synopsis()
            );
            let bounds =
                |world: &ExtractedScene| world.shadow_caster_bounds_union().map(|v| (v.min, v.max));
            assert_eq!(bounds(&retained), bounds(&cold));
        }
    }
}

#[test]
#[ignore = "requires a native headless Vulkan GPU"]
fn visibility_membership_keeps_tied_transparent_draws_in_cold_order() {
    use crate::{TransparentOrderCohort, TransparentOrderEntry};
    use myth_resources::geometry::Attribute;

    fn draw(
        renderer: &mut Renderer,
        view: &mut ViewInstance,
        packet: OwnedViewSnapshot,
        reverse: bool,
    ) -> (Vec<NodeHandle>, Vec<u8>) {
        let mut order = Vec::new();
        renderer
            .begin_snapshot_view(view, packet)
            .unwrap()
            .with_transparent_order_provider(|view| {
                order.extend(view.draws.iter().map(|d| d.draw.node));
                let entries = if reverse {
                    view.draws
                        .iter()
                        .rev()
                        .map(|d| TransparentOrderEntry {
                            draw: d.draw,
                            merge_depth: -5.0,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                TransparentOrderCohort::new(view.frame.scene_id(), entries).unwrap()
            })
            .render_with_output()
            .unwrap();
        (order, renderer.readback_pixels().unwrap())
    }

    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    let assets = AssetServer::new();
    let first = scene.spawn_box(0.1, 0.1, 0.1, UnlitMaterial::new(Vec4::ONE), &assets);
    scene.edit_node(first).set_position(20.0, 0.0, 0.0);
    let image = assets.images.add(Image::new_dynamic(
        2,
        1,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        vec![255, 0, 0, 160, 0, 0, 255, 160],
    ));
    let texture = assets
        .textures
        .add(texture(image, wgpu::FilterMode::Nearest));
    let material = UnlitMaterial::new(Vec4::ONE).with_map(texture);
    material.set_alpha_mode(AlphaMode::Blend);
    material.set_depth_write(false);
    let material = assets.materials.add(material);
    let layers = [0.25, 0.75].map(|u| {
        let mut geometry = Geometry::new_box(1.5, 1.5, 0.05);
        let count = geometry.get_attribute("position").unwrap().count as usize;
        geometry.set_attribute(
            "uv",
            Attribute::new_planar(&vec![[u, 0.5_f32]; count], wgpu::VertexFormat::Float32x2),
        );
        scene.add_mesh(Mesh::new(assets.geometries.add(geometry), material))
    });
    let mut renderer = init_headless_gpu_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let sample = camera(0.0);
    let mut retained = OwnedViewExtractor::default();
    let mut view = ViewInstance::new();
    for visible in [true, false, true] {
        scene.edit_node(first).set_visible(visible);
        let frame = scene.publish_frame();
        let packet = retained
            .capture(&frame, &sample, &assets, FrameTime::default())
            .unwrap();
        let mut cold = OwnedViewExtractor::default();
        let reference = cold
            .capture(&frame, &sample, &assets, FrameTime::default())
            .unwrap();
        let reversed = cold
            .capture(&frame, &sample, &assets, FrameTime::default())
            .unwrap();
        let (actual_order, actual_image) = draw(&mut renderer, &mut view, packet, false);
        let (reference_order, reference_image) =
            draw(&mut renderer, &mut ViewInstance::new(), reference, false);
        assert_eq!(reference_order, layers);
        assert_eq!(actual_order, reference_order);
        assert_eq!(actual_image, reference_image);
        let (_, reversed_image) = draw(&mut renderer, &mut ViewInstance::new(), reversed, true);
        assert!(
            diff(&reference_image, &reversed_image) > 0,
            "blending must expose tied draw order"
        );
    }
}
