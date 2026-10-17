use glam::{Vec2, Vec3};
use myth_scene::{Camera, Light, WorldMarker, WorldMarkerBatch};
use myth_scene_io::*;

#[tokio::test]
async fn rebase_save_reload_preserves_global_positions_and_rejects_old_pick_epoch() {
    let mut document = SceneDocument::new();
    document.world_origin =
        WorldOriginDocument::new([-32_000_000_032, 32_000_000_000], [1.0, 1.0], 10.0);
    let mut parent = NodeDocument::new("assembly");
    parent.transform.translation = [20.0, 2.0, 25.0];
    parent.children.push("child".into());
    let mut child = NodeDocument::new("child");
    child.transform.translation = [2.0, 3.0, 4.0];
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [30.0, 12.0, 40.0];
    camera.camera =
        Some(CameraDocument::from_runtime(&Camera::new_perspective(50.0, 1.6, 0.1)).unwrap());
    let mut light = NodeDocument::new("light");
    light.transform.translation = [22.0, 50.0, 26.0];
    light.light =
        Some(LightDocument::from_runtime(&Light::new_directional(Vec3::ONE, 1.0)).unwrap());
    document.nodes = vec![parent, child, camera, light];
    document.roots = vec!["assembly".into(), "camera".into(), "light".into()];
    document.active_camera = Some("camera".into());
    document.world_markers.push(WorldMarkerBatchDocument {
        markers: vec![WorldMarkerDocument::from(&WorldMarker::new(
            7,
            Vec3::new(22.0, 5.0, 29.0),
            Vec2::splat(12.0),
        ))],
        ..Default::default()
    });
    let mut loaded = document.instantiate(".").await.unwrap();
    loaded.scene.update_matrix_world();
    let token = loaded.scene.origin_token();
    let old_origin = loaded.scene.world_origin();
    let child_handle = loaded.bindings.nodes["child"];
    let child_before = loaded
        .scene
        .node(child_handle)
        .unwrap()
        .transform
        .world_matrix
        .translation;
    let shift = loaded
        .scene
        .rebase_world([-32_000_000_000, 32_000_000_032], 14.0)
        .unwrap();
    assert_eq!(shift.delta_m, Vec3::new(32.0, 4.0, 32.0));
    assert!(!token.is_current(&loaded.scene));
    let child_after = loaded
        .scene
        .node(child_handle)
        .unwrap()
        .transform
        .world_matrix
        .translation;
    assert_eq!(child_after, child_before - glam::Vec3A::from(shift.delta_m));
    assert_eq!(
        loaded.scene.world_marker_batches()[0].markers[0].anchor,
        Vec3::new(-10.0, 1.0, -3.0)
    );
    let snapshot = loaded.snapshot().unwrap();
    let json = snapshot.to_json().unwrap();
    let reopened = SceneDocument::from_json(&json)
        .unwrap()
        .instantiate(".")
        .await
        .unwrap();
    let camera = reopened
        .scene
        .node(reopened.bindings.nodes["camera"])
        .unwrap();
    let recovered = reopened
        .scene
        .world_origin()
        .convert_local(
            old_origin,
            camera.transform.position.to_array().map(f64::from),
        )
        .unwrap();
    assert_eq!(recovered, [30.0, 12.0, 40.0]);
    assert!(!token.is_current(&reopened.scene));
    // Native disk descriptions must carry the same frame as inline JSON.
    let directory = std::env::temp_dir().join(format!("myth-origin-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("world.myth-scene");
    snapshot.save_to_file(&path).unwrap();
    assert_eq!(
        SceneDocument::read_from_file(&path).unwrap().world_origin,
        snapshot.world_origin
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn invalid_or_unsupported_rebase_leaves_all_positions_and_epoch_unchanged() {
    let mut scene = myth_scene::Scene::new();
    let node = scene.add_camera(Camera::new_perspective(50.0, 1.0, 0.1));
    scene.edit_node(node).set_position(10.0, 4.0, 7.0);
    scene.replace_world_marker_batches(vec![WorldMarkerBatch {
        markers: vec![WorldMarker::new(1, Vec3::new(10.0, 4.0, 7.0), Vec2::ONE)],
        ..Default::default()
    }]);
    let origin = scene.world_origin();
    assert!(scene.rebase_world([i64::MAX, 0], 0.0).is_err());
    assert_eq!(scene.world_origin(), origin);
    assert_eq!(
        scene.node(node).unwrap().transform.position,
        Vec3::new(10.0, 4.0, 7.0)
    );
    assert_eq!(
        scene.world_marker_batches()[0].markers[0].anchor,
        Vec3::new(10.0, 4.0, 7.0)
    );
    // An unregistered animation can write absolute coordinates next tick.
    scene.animation_sequences.insert(
        "absolute".into(),
        myth_scene::AnimationSequence {
            name: "absolute".into(),
            duration: 1.0,
            looping: false,
            tracks: Vec::new(),
        },
    );
    assert!(matches!(
        scene.rebase_world([32, 32], 1.0),
        Err(myth_scene::WorldOriginError::Unsupported(_))
    ));
    assert_eq!(scene.world_origin(), origin);
    assert_eq!(
        scene.node(node).unwrap().transform.position,
        Vec3::new(10.0, 4.0, 7.0)
    );
}

#[test]
fn legacy_scenes_get_zero_origin_and_cannot_smuggle_a_new_frame() {
    let mut legacy = serde_json::to_value(SceneDocument::new()).unwrap();
    legacy["version"] = 9.into();
    legacy.as_object_mut().unwrap().remove("world_origin");
    assert_eq!(
        SceneDocument::from_json(&legacy.to_string())
            .unwrap()
            .world_origin,
        WorldOriginDocument::default()
    );
    legacy["world_origin"] =
        serde_json::json!({"base_cells":[1,0],"cell_size_m":[1.0,1.0],"height_m":0.0});
    assert!(SceneDocument::from_json(&legacy.to_string()).is_err());
}

#[cfg(feature = "3dgs")]
#[test]
fn gaussian_descendant_and_motion_history_follow_the_scene_origin_transaction() {
    let mut scene = myth_scene::Scene::new();
    let parent = scene.add_node(myth_scene::Node::new());
    scene.edit_node(parent).set_position(100.0, 5.0, 70.0);
    let splat = scene.add_gaussian_instance(
        "splat",
        myth_scene::GaussianInstance::new(Default::default()),
    );
    scene.attach(splat, parent);
    scene.edit_node(splat).set_position(2.0, 1.0, 3.0);
    scene.update_matrix_world();
    let before = scene.node(splat).unwrap().transform.world_matrix;
    let shift = scene.rebase_world([64, 32], 4.0).unwrap();
    let after = &scene.node(splat).unwrap().transform;
    assert_eq!(
        after.world_matrix.translation,
        before.translation - glam::Vec3A::from(shift.delta_m)
    );
    assert_eq!(after.world_matrix.matrix3, before.matrix3);
    assert_eq!(after.previous_world_matrix, after.world_matrix);
    assert_eq!(after.position, Vec3::new(2.0, 1.0, 3.0));
}

#[cfg(feature = "terrain")]
#[test]
fn unsupported_terrain_owner_keeps_other_rebase_participants_in_the_old_frame() {
    let mut scene = myth_scene::Scene::new();
    let camera = scene.add_camera(Camera::new_perspective(50.0, 1.0, 0.1));
    scene.edit_node(camera).set_position(100.0, 5.0, 70.0);
    let owner = scene.add_terrain_instance(
        "terrain",
        myth_scene::TerrainInstance::new(Default::default()),
    );
    scene.update_matrix_world();
    let before = scene.node(camera).unwrap().transform.clone();
    let origin = scene.world_origin();
    for (rotation, scale) in [
        (glam::Quat::from_rotation_y(0.25), Vec3::ONE),
        (glam::Quat::IDENTITY, Vec3::splat(2.0)),
    ] {
        scene.edit_node_transform(owner, |current| {
            current.rotation = rotation;
            current.scale = scale;
        });
        assert!(matches!(
            scene.rebase_world([64, 32], 4.0),
            Err(myth_scene::WorldOriginError::Unsupported(_))
        ));
        assert_eq!(scene.world_origin(), origin);
        assert_eq!(
            scene.node(camera).unwrap().transform.position,
            before.position
        );
        assert_eq!(
            scene.node(camera).unwrap().transform.previous_world_matrix,
            before.previous_world_matrix
        );
    }
    #[cfg(feature = "3dgs")]
    {
        scene.edit_node_transform(owner, |current| *current = Default::default());
        scene.set_gaussian_instance(owner, myth_scene::GaussianInstance::new(Default::default()));
        assert!(matches!(
            scene.rebase_world([64, 32], 4.0),
            Err(myth_scene::WorldOriginError::Unsupported(_))
        ));
        assert_eq!(scene.world_origin(), origin);
        assert_eq!(
            scene.node(camera).unwrap().transform.position,
            before.position
        );
    }
}

#[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
mod terrain_metric {
    use super::*;
    use myth_assets::terrain::{
        TerrainCollisionManager, TerrainCollisionState, TerrainFocus, TerrainRuntime,
        TerrainRuntimeConfig,
    };
    use myth_resources::{CharacterCollisionBounds, CharacterCollisionQuery, VerticalCapsule};
    use myth_terrain::cook::{
        CookRecipe, PublishFault, cook, fixture_input, import_samples, publish,
    };
    use std::{
        path::PathBuf,
        time::{Duration, Instant},
    };

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("myth-origin-metric-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn terrain(&self, name: &str, metric: [f64; 2], document: &mut SceneDocument) {
            let mut input = fixture_input(false);
            input.tile_origin = [0, 0];
            input.cell_size_m = metric;
            input.heights_m.fill(3.0);
            input.coverage.fill(0);
            let mut source = import_samples(&input).unwrap();
            publish(
                &mut source,
                &self.0.join(format!("{name}-source.myth-terrain")),
                3,
                PublishFault::None,
            )
            .unwrap();
            let mut cooked = cook(
                &source,
                &CookRecipe {
                    max_lod: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let uri = format!("{name}.myth-terrain");
            publish(&mut cooked, &self.0.join(&uri), 3, PublishFault::None).unwrap();
            document.assets.insert(
                name.into(),
                AssetDocument::Terrain(TerrainSourceDocument {
                    uri,
                    expected_revision: cooked.root.revision_id.clone(),
                }),
            );
            document.assets.insert(
                "material".into(),
                AssetDocument::Material(MaterialDocument::unlit([0.4, 0.6, 0.3, 1.0])),
            );
            let mut node = NodeDocument::new(name);
            node.terrain = Some(TerrainDocument {
                asset: name.into(),
                instance_id: uuid::Uuid::new_v4().to_string(),
                anchor_tile: [0; 2],
                anchor_offset_m: [0.0; 3],
                material_bindings: cooked
                    .root
                    .layers
                    .iter()
                    .map(|layer| (layer.material_slot.clone(), "material".into()))
                    .collect(),
                content_bindings: Default::default(),
                cast_shadows: true,
                receive_shadows: true,
            });
            document.nodes.push(node);
            document.roots.push(name.into());
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn prove_streaming_and_collision(loaded: &LoadedScene) {
        let owner = loaded.bindings.nodes["ground"];
        let mut runtime =
            TerrainRuntime::new(&loaded.assets, owner, TerrainRuntimeConfig::default());
        let focus = TerrainFocus {
            position_m: [10.0, 8.0, 10.0],
            ..Default::default()
        };
        let deadline = Instant::now() + Duration::from_secs(20);
        let cut = loop {
            runtime
                .update(&loaded.scene, std::slice::from_ref(&focus))
                .unwrap();
            if runtime.is_settled() {
                break runtime.ready_cut().unwrap();
            }
            assert!(Instant::now() < deadline, "runtime: {:?}", runtime.stats());
            std::thread::sleep(Duration::from_millis(2));
        };
        assert!(runtime.stats().read_bytes > 0);
        assert!(!cut.patches.is_empty());
        let mut maximum = [f64::NEG_INFINITY; 3];
        for patch in &cut.patches {
            let position = patch.geometry.get_attribute("position").unwrap();
            for index in 0..position.count {
                let point = position.read_vec3(index).unwrap();
                for axis in 0..3 {
                    maximum[axis] =
                        maximum[axis].max(f64::from(point[axis]) + patch.offset_m[axis]);
                }
            }
        }
        assert_eq!(maximum, [128.0, 3.0, 192.0]);
        let mut collision = TerrainCollisionManager::new(&loaded.assets, owner, [0; 2], 0.0);
        let bounds =
            CharacterCollisionBounds::new(Vec3::new(9.0, -3.0, 9.0), Vec3::new(11.0, 9.0, 11.0))
                .unwrap();
        let snapshot = loop {
            match collision.update(&loaded.scene, bounds).unwrap() {
                TerrainCollisionState::Ready => break collision.snapshot(&loaded.scene).unwrap(),
                TerrainCollisionState::Pending => {}
                TerrainCollisionState::Failed => panic!("collision: {:?}", collision.stats()),
            }
            assert!(
                Instant::now() < deadline,
                "collision: {:?}",
                collision.stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        };
        let hit = snapshot
            .vertical_capsule_cast(
                Vec3::new(10.0, 8.0, 10.0),
                VerticalCapsule {
                    radius: 0.3,
                    half_height: 0.6,
                },
                Vec3::new(0.0, -10.0, 0.0),
            )
            .unwrap()
            .unwrap();
        assert!((hit.distance - 4.1).abs() < 1e-5);
        assert!((hit.normal - Vec3::Y).length() < 1e-5);
    }

    #[tokio::test]
    async fn legacy_nonunit_metric_loads_through_both_readers_streams_and_collides() {
        let fixture = Fixture::new();
        let mut document = SceneDocument::new();
        fixture.terrain("ground", [2.0, 3.0], &mut document);
        let mut legacy = serde_json::to_value(&document).unwrap();
        legacy["version"] = 9.into();
        legacy.as_object_mut().unwrap().remove("world_origin");
        let json = legacy.to_string();
        let inline = SceneDocument::from_json(&json).unwrap();
        let file = SceneFileDocument::from_json(&json)
            .unwrap()
            .hydrate(&fixture.0)
            .unwrap();
        for document in [inline, file] {
            // Re-saving a description before loading preserves the implicit frame.
            let document = SceneDocument::from_json(&document.to_json().unwrap()).unwrap();
            let mut loaded = document.instantiate(&fixture.0).await.unwrap();
            assert_eq!(loaded.scene.world_origin().cell_size_m, [2.0, 3.0]);
            prove_streaming_and_collision(&loaded);
            let snapshot = loaded.snapshot().unwrap();
            let json = snapshot.to_json().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&json).unwrap()["world_origin"]["cell_size_m"],
                serde_json::json!([2.0, 3.0])
            );
            let reopened = SceneDocument::from_json(&json)
                .unwrap()
                .instantiate(&fixture.0)
                .await
                .unwrap();
            prove_streaming_and_collision(&reopened);
        }
    }

    #[tokio::test]
    async fn conflicting_terrain_metrics_and_explicit_zero_metric_fail_during_load() {
        let fixture = Fixture::new();
        let mut document = SceneDocument::new();
        fixture.terrain("ground", [2.0, 3.0], &mut document);
        document.world_origin = WorldOriginDocument::new([0; 2], [1.0; 2], 0.0);
        let json = document.to_json().unwrap();
        assert!(
            serde_json::from_str::<serde_json::Value>(&json)
                .unwrap()
                .get("world_origin")
                .is_some()
        );
        for document in [
            SceneDocument::from_json(&json).unwrap(),
            SceneFileDocument::from_json(&json)
                .unwrap()
                .hydrate(&fixture.0)
                .unwrap(),
        ] {
            let error = match document.instantiate(&fixture.0).await {
                Ok(_) => panic!("accepted explicit metric mismatch"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains("explicit world-origin metric"),
                "{error}"
            );
        }
        document.world_origin = WorldOriginDocument::default();
        fixture.terrain("other", [4.0, 3.0], &mut document);
        let error = match document.instantiate(&fixture.0).await {
            Ok(_) => panic!("accepted conflicting terrain metrics"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("share one Scene world-origin metric"),
            "{error}"
        );
    }
}
