#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use myth_scene_io::{
    AssetDocument, MaterialDocument, NodeDocument, SceneDocument, SceneFileDocument,
    TerrainDocument, TerrainSourceDocument,
};

const REVISION: &str = "e37d64d9-f539-4e75-893c-d689f9939a41";
const INSTANCE: &str = "89a48da5-6796-4319-a3fd-1e1f0e20b263";

fn scene() -> SceneDocument {
    let mut scene = SceneDocument::new();
    scene.assets.insert(
        "ground-material".into(),
        AssetDocument::Material(MaterialDocument::unlit([0.4, 0.6, 0.3, 1.0])),
    );
    scene.assets.insert(
        "terrain".into(),
        AssetDocument::Terrain(TerrainSourceDocument {
            uri: "terrain.myth-terrain.json".into(),
            expected_revision: REVISION.into(),
        }),
    );
    let mut owner = NodeDocument::new("terrain-owner");
    owner.terrain = Some(TerrainDocument {
        asset: "terrain".into(),
        instance_id: INSTANCE.into(),
        anchor_tile: [-9_007_199_254_740_993, 9_007_199_254_740_993],
        anchor_offset_m: [0.125, -125.25, 0.000_000_01],
        material_bindings: [("ground".into(), "ground-material".into())].into(),
        content_bindings: Default::default(),
        cast_shadows: true,
        receive_shadows: false,
    });
    scene.nodes.push(owner);
    scene.roots.push("terrain-owner".into());
    scene
}

#[test]
fn terrain_wire_contract_requires_version_nine_and_decimal_string_addresses() {
    let value = serde_json::to_value(scene()).unwrap();
    assert_eq!(
        value["nodes"][0]["terrain"]["anchor_tile"][0],
        "-9007199254740993"
    );
    for version in 1..=8 {
        let mut legacy = value.clone();
        legacy["version"] = version.into();
        legacy.as_object_mut().unwrap().remove("world_origin");
        for error in [
            SceneDocument::from_json(&legacy.to_string()).unwrap_err(),
            SceneFileDocument::from_json(&legacy.to_string()).unwrap_err(),
        ] {
            assert!(error.to_string().contains("version 9"), "{error}");
        }
    }
    for address in [
        serde_json::json!(1),
        serde_json::json!("01"),
        serde_json::json!("-0"),
    ] {
        let mut malformed = value.clone();
        malformed["nodes"][0]["terrain"]["anchor_tile"][0] = address;
        assert!(serde_json::from_value::<SceneDocument>(malformed).is_err());
    }
}

#[cfg(not(feature = "terrain"))]
#[test]
fn both_authored_and_unified_runtime_terrain_require_the_codec_feature() {
    let json = serde_json::to_string(&scene()).unwrap();
    let error = SceneDocument::from_json(&json).unwrap_err();
    assert!(error.to_string().contains("terrain"));
    assert!(matches!(error, myth_scene_io::SceneIoError::Unsupported(_)));
    let mut runtime = myth_scene::Scene::new();
    runtime.add_terrain_instance(
        "terrain",
        myth_scene::TerrainInstance::new(myth_resources::TerrainHandle::default()),
    );
    let error = myth_scene_io::capture_scene(
        &runtime,
        &myth_assets::AssetServer::new(),
        &mut myth_scene_io::SceneBindings::default(),
    )
    .unwrap_err();
    assert!(matches!(error, myth_scene_io::SceneIoError::Unsupported(_)));
}

#[cfg(feature = "terrain")]
mod enabled {
    use super::*;
    use myth_resources::{Geometry, Mesh};
    use std::path::PathBuf;

    struct Directory(PathBuf);
    impl Directory {
        fn empty() -> Self {
            let path = std::env::temp_dir()
                .join(format!("myth-terrain-scene-test-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn new() -> Self {
            let directory = Self::empty();
            // This test intentionally exercises metadata bootstrap only. The
            // referenced page container is absent: Scene loading must not fetch it.
            let root = serde_json::json!({
                "format":"myth-terrain","version":{"major":0,"minor":1},"profile":"source",
                "dataset_id":"7c4cb2f1-e45e-4261-b468-9ca8e71105a4","revision_id":REVISION,
                "grid_id":"ce3f0c02-d243-49f2-89bc-14ce993fdc80",
                "grid":{"tile_cells":32,"weight_cells":1,"cell_size_m":[1.0,1.0],
                    "height_quantum_m":0.01,"region_lod":0,"max_lod":0},
                "base_tile_bounds":{"min_x":"0","min_z":"0","max_x_exclusive":"1","max_z_exclusive":"1"},
                "layers":[{"id":1,"name":"ground","material_slot":"ground","uv_period_m":[4.0,4.0]}],
                "regions":[{"x":"0","z":"0","container":{"uri":"not-loaded.mtr","byte_length":"48",
                    "index_byte_length":"48","index_sha256":"0".repeat(64)}}],
                "overview":null,"build":null,
                "required_payloads":[{"kind":"COVR","payload_schema":1,"compression":0},
                    {"kind":"HGHT","payload_schema":1,"compression":0},{"kind":"WGHT","payload_schema":1,"compression":0}],
                "content_refs":[],"extensions":{}
            });
            std::fs::write(
                directory.0.join("terrain.myth-terrain.json"),
                root.to_string(),
            )
            .unwrap();
            directory
        }
    }

    fn settle(
        manager: &mut myth_assets::terrain::TerrainStreamManager,
        scene: &mut myth_scene::Scene,
    ) {
        use std::time::{Duration, Instant};
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut stable_updates = 0;
        loop {
            manager.update(scene, [32.0, 32.0], 100.0).unwrap();
            stable_updates = if manager.is_settled() {
                stable_updates + 1
            } else {
                0
            };
            // The first settled cut is coarse; another update requests the
            // desired fine cut. Wait through that transition before capturing.
            if stable_updates == 3 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "terrain did not settle: {:?}",
                manager.stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn cooked_dataset_reloads_and_streams_again_without_persisting_resident_pages() {
        use myth_assets::terrain::TerrainStreamManager;
        use myth_scene::TerrainInstance;
        use myth_terrain::cook::{
            CookRecipe, PublishFault, cook, fixture_input, import_samples, publish,
        };

        let directory = Directory::empty();
        let mut source = import_samples(&fixture_input(false)).unwrap();
        publish(
            &mut source,
            &directory.0.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        let root_path = directory.0.join("cooked.myth-terrain");
        publish(&mut cooked, &root_path, 3, PublishFault::None).unwrap();
        // Loading below must depend on the published files, not these decoded
        // cooker pages. No source dataset is retained across the round trip.
        drop(source);
        drop(cooked);

        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut document = SceneDocument::new();
        document.assets.insert(
            "ground-material".into(),
            AssetDocument::Material(MaterialDocument::unlit([0.4, 0.6, 0.3, 1.0])),
        );
        let mut loaded = runtime
            .block_on(document.instantiate(&directory.0))
            .unwrap();
        let handle = runtime
            .block_on(loaded.assets.load_terrain_async(&root_path))
            .unwrap();
        loaded.register_terrain("terrain", handle).unwrap();
        let root = loaded.assets.terrains.get(handle).unwrap().root.clone();
        let mut instance = TerrainInstance::new(handle);
        instance.anchor_tile = [1024, -2048];
        instance.anchor_offset_m = [0.125, 2.5, -0.5];
        for layer in &root.layers {
            instance.material_bindings.insert(
                layer.material_slot.clone(),
                loaded.bindings.assets.materials["ground-material"],
            );
        }
        let origin = [
            (root.base_tile_bounds.min_x + instance.anchor_tile[0])
                * i64::from(root.grid.tile_cells),
            (root.base_tile_bounds.min_z + instance.anchor_tile[1])
                * i64::from(root.grid.tile_cells),
        ];
        let origin_height = instance.anchor_offset_m[1];
        let revision = root.revision_id.clone();
        drop(root);
        let owner = loaded
            .scene
            .add_terrain_instance("Terrain", instance.clone());
        loaded.bindings.nodes.insert("terrain-owner".into(), owner);
        let old_source = std::sync::Arc::downgrade(&loaded.assets.terrain_source(handle).unwrap());
        let mut manager = TerrainStreamManager::new(&loaded.assets, owner, origin, origin_height);
        settle(&mut manager, &mut loaded.scene);
        assert!(manager.stats().io.payloads_decoded > 0);
        assert!(manager.active_pages().iter().all(|page| page.lod == 0));
        let resident_nodes = loaded.scene.node(owner).unwrap().children().to_vec();
        assert!(!resident_nodes.is_empty());
        let expected = loaded.snapshot().unwrap();
        assert_eq!(expected.nodes.len(), 1);
        assert!(expected.nodes[0].children.is_empty() && expected.nodes[0].mesh.is_none());
        assert_eq!(expected.assets.len(), 2);
        assert!(
            !expected
                .assets
                .values()
                .any(|asset| matches!(asset, AssetDocument::Geometry(_)))
        );

        let destination = directory.0.join("saved");
        std::fs::create_dir(&destination).unwrap();
        let scene_path = destination.join("streamed.myth-scene.json");
        loaded.save_to_file(&scene_path).unwrap();
        manager.clear(&mut loaded.scene);
        assert!(
            resident_nodes
                .iter()
                .all(|node| loaded.scene.node(*node).is_none())
        );
        drop(manager);
        drop(loaded);
        assert!(
            old_source.upgrade().is_none(),
            "previous source reader must be released"
        );

        let mut reopened = runtime
            .block_on(SceneDocument::load_from_file(&scene_path))
            .unwrap();
        let new_owner = reopened.node("terrain-owner").unwrap();
        let restored_instance = reopened.scene.terrain_instance(new_owner).unwrap().clone();
        assert_eq!(restored_instance.instance_id, instance.instance_id);
        assert_eq!(restored_instance.anchor_tile, instance.anchor_tile);
        assert_eq!(restored_instance.anchor_offset_m, instance.anchor_offset_m);
        assert!(
            reopened.scene.meshes.is_empty(),
            "pages must not be restored as authored Mesh nodes"
        );
        let fresh_source = reopened
            .assets
            .terrain_source(restored_instance.asset)
            .unwrap();
        assert_eq!(
            fresh_source.stats().requests,
            1,
            "initial load reads only the root"
        );
        assert_eq!(fresh_source.stats().payloads_decoded, 0);
        assert_eq!(fresh_source.cached_index_bytes(), 0);
        let before_stream = reopened.snapshot().unwrap();
        assert_eq!(before_stream.nodes, expected.nodes);
        let AssetDocument::Terrain(saved_source) = &before_stream.assets["terrain"] else {
            unreachable!()
        };
        assert_eq!(saved_source.expected_revision, revision);
        assert_eq!(saved_source.uri, "../cooked.myth-terrain");

        let mut restored_manager =
            TerrainStreamManager::new(&reopened.assets, new_owner, origin, origin_height);
        settle(&mut restored_manager, &mut reopened.scene);
        assert!(
            fresh_source.stats().indices_decoded > 0 && fresh_source.stats().payloads_decoded > 0
        );
        assert!(!reopened.scene.meshes.is_empty());
        assert_eq!(reopened.snapshot().unwrap(), before_stream);
        restored_manager.clear(&mut reopened.scene);
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            assert!(
                self.0
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-terrain-scene-test-")
            );
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn save_reload_keeps_authored_identity_anchors_and_bindings_but_excludes_runtime_meshes()
    {
        let directory = Directory::new();
        let mut authored = scene();
        authored.assets.insert(
            "tree-mesh".into(),
            AssetDocument::Geometry(myth_scene_io::GeometryDocument::Box {
                size: [1.0, 7.0, 1.0],
            }),
        );
        authored.nodes[0]
            .terrain
            .as_mut()
            .unwrap()
            .content_bindings
            .insert(
                "oak".into(),
                myth_scene_io::TerrainContentPrototypeDocument {
                    geometry: "tree-mesh".into(),
                    material: "ground-material".into(),
                },
            );
        let mut loaded = authored.instantiate(&directory.0).await.unwrap();
        let owner = loaded.node("terrain-owner").unwrap();
        let instance = loaded.scene.terrain_instance(owner).unwrap().clone();
        let geometry = loaded.assets.geometries.add(Geometry::new_plane(1.0, 1.0));
        let page = loaded.scene.add_mesh_to_parent(
            Mesh::new(geometry, instance.material_bindings["ground"]),
            owner,
        );
        assert!(loaded.scene.mark_terrain_generated_node(page, owner));
        let detail = loaded.scene.create_node();
        loaded.scene.attach(detail, page);

        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(snapshot.nodes, authored.nodes);
        assert_eq!(snapshot.assets, authored.assets);
        assert!(!loaded.bindings.nodes.values().any(|handle| *handle == page));
        let destination = directory.0.join("saved");
        std::fs::create_dir(&destination).unwrap();
        let path = destination.join("saved.myth-scene.json");
        loaded.save_to_file(&path).unwrap();
        assert_eq!(loaded.snapshot().unwrap().assets, authored.assets);
        let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
        let restored = reopened.snapshot().unwrap();
        assert_eq!(restored.nodes, authored.nodes);
        let mut expected_assets = authored.assets;
        let AssetDocument::Terrain(source) = expected_assets.get_mut("terrain").unwrap() else {
            unreachable!()
        };
        source.uri = "../terrain.myth-terrain.json".into();
        assert_eq!(restored.assets, expected_assets);
        let new_owner = reopened.node("terrain-owner").unwrap();
        let new_instance = reopened.scene.terrain_instance(new_owner).unwrap();
        assert_eq!(new_instance.instance_id, instance.instance_id);
        assert_eq!(new_instance.anchor_tile, instance.anchor_tile);
        assert_eq!(new_instance.anchor_offset_m, instance.anchor_offset_m);
        let binding = new_instance.content_bindings["oak"];
        assert_eq!(
            reopened
                .bindings
                .assets
                .geometry_id(binding.geometry)
                .map(String::as_str),
            Some("tree-mesh")
        );
        assert_eq!(
            reopened
                .bindings
                .assets
                .material_id(binding.material)
                .map(String::as_str),
            Some("ground-material")
        );
        assert!(
            reopened
                .scene
                .node(new_owner)
                .unwrap()
                .children()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn same_source_instances_keep_distinct_identities_across_scene_restart() {
        let directory = Directory::new();
        let mut authored = scene();
        let mut second = authored.nodes[0].clone();
        second.id = "second-terrain".into();
        let identity = uuid::Uuid::new_v4().to_string();
        second
            .terrain
            .as_mut()
            .unwrap()
            .instance_id
            .clone_from(&identity);
        second.terrain.as_mut().unwrap().anchor_offset_m[0] += 64.0;
        authored.roots.push(second.id.clone());
        authored.nodes.push(second);
        let mut first = authored.instantiate(&directory.0).await.unwrap();
        let path = directory.0.join("two-instances.myth-scene.json");
        first.save_to_file(&path).unwrap();
        drop(first);
        let second = SceneDocument::load_from_file(&path).await.unwrap();
        let a = second
            .scene
            .terrain_instance(second.node("terrain-owner").unwrap())
            .unwrap();
        let b = second
            .scene
            .terrain_instance(second.node("second-terrain").unwrap())
            .unwrap();
        assert_eq!(a.instance_id.to_string(), INSTANCE);
        assert_eq!(b.instance_id.to_string(), identity);
        assert_eq!(a.asset, b.asset);
        assert_ne!(a.instance_id, b.instance_id);
    }

    #[test]
    fn version_eleven_content_bindings_validate_references_and_migrate_old_empty_bindings() {
        let legacy = scene();
        let mut value = serde_json::to_value(&legacy).unwrap();
        value["version"] = 10.into();
        for migrated in [
            SceneDocument::from_json(&value.to_string()).unwrap(),
            SceneFileDocument::from_json(&value.to_string())
                .unwrap()
                .hydrate(std::path::Path::new("."))
                .unwrap(),
        ] {
            assert!(
                migrated.nodes[0]
                    .terrain
                    .as_ref()
                    .unwrap()
                    .content_bindings
                    .is_empty()
            );
            assert_eq!(migrated.version, myth_scene_io::SCENE_VERSION);
        }
        value["nodes"][0]["terrain"]["content_bindings"] =
            serde_json::json!({"oak":{"geometry":"missing", "material":"ground-material"}});
        assert!(
            SceneDocument::from_json(&value.to_string())
                .unwrap_err()
                .to_string()
                .contains("version 11")
        );
        assert!(
            SceneFileDocument::from_json(&value.to_string())
                .unwrap_err()
                .to_string()
                .contains("version 11")
        );
        value["version"] = 11.into();
        assert!(SceneDocument::from_json(&value.to_string()).is_err());
        value["assets"]["missing"] = serde_json::to_value(AssetDocument::Geometry(
            myth_scene_io::GeometryDocument::Box { size: [1.0; 3] },
        ))
        .unwrap();
        SceneDocument::from_json(&value.to_string()).unwrap();
    }

    #[tokio::test]
    async fn incompatible_revision_slots_and_replaced_source_fail_before_silent_rebinding() {
        let directory = Directory::new();
        let mut bad_revision = scene();
        let AssetDocument::Terrain(source) = bad_revision.assets.get_mut("terrain").unwrap() else {
            unreachable!()
        };
        source.expected_revision = "4e87ad6e-bef4-4139-bbab-b9b207f51ff3".into();
        assert!(
            bad_revision
                .instantiate(&directory.0)
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("revision")
        );
        let mut bad_slots = scene();
        bad_slots.nodes[0]
            .terrain
            .as_mut()
            .unwrap()
            .material_bindings
            .clear();
        assert!(
            bad_slots
                .instantiate(&directory.0)
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("material slots")
        );

        let mut loaded = scene().instantiate(&directory.0).await.unwrap();
        let owner = loaded.node("terrain-owner").unwrap();
        let handle = loaded.scene.terrain_instance(owner).unwrap().asset;
        loaded
            .assets
            .reload_terrain_async(handle, directory.0.join("terrain.myth-terrain.json"))
            .await
            .unwrap();
        assert!(
            loaded
                .snapshot()
                .unwrap_err()
                .to_string()
                .contains("metadata changed")
        );
    }

    #[test]
    fn terrain_requires_unique_instance_identity_and_translation_only_ancestors() {
        let mut authored = scene();
        let mut duplicate = authored.nodes[0].clone();
        duplicate.id = "duplicate".into();
        authored.nodes.push(duplicate);
        authored.roots.push("duplicate".into());
        assert!(
            authored
                .validate()
                .unwrap_err()
                .to_string()
                .contains("terrain instance")
        );
        let mut authored = scene();
        let mut parent = NodeDocument::new("parent");
        parent.children.push("terrain-owner".into());
        parent.transform.scale = [2.0; 3];
        authored.nodes.push(parent);
        authored.roots = vec!["parent".into()];
        assert!(
            authored
                .validate()
                .unwrap_err()
                .to_string()
                .contains("translation")
        );

        let parent = authored.nodes.last_mut().unwrap();
        parent.transform.scale = [1.0; 3];
        let mut affine = glam::Affine3A::from_translation(glam::Vec3::X).to_cols_array();
        affine[3] = 0.25;
        parent.local_affine_override = Some(affine);
        assert!(
            authored
                .validate()
                .unwrap_err()
                .to_string()
                .contains("terrain placement requires the local affine override")
        );

        affine[3] = 0.0;
        authored.nodes.last_mut().unwrap().local_affine_override = Some(affine);
        assert!(
            authored
                .validate()
                .unwrap_err()
                .to_string()
                .contains("to match its authored translation")
        );

        authored.nodes.last_mut().unwrap().transform.translation = [1.0, 0.0, 0.0];
        authored.validate().unwrap();
    }
}
