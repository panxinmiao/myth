//! End-to-end persistence checks with fresh CPU asset servers; no GPU is created.

use glam::{Affine3A, Vec3, Vec4};
use myth_resources::Material;
use myth_scene::{CallbackLogic, Camera, Light, Node, Scene};
use myth_scene_io::{
    AssetDocument, BackgroundDocument, BackgroundMappingDocument, CameraDocument, GeometryDocument,
    LightDocument, MaterialDocument, MeshDocument, NodeDocument, SceneDocument, SceneIoError,
    TextureColorSpace, TextureDocument, TextureSlotDocument,
};

fn static_scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "cube".into(),
        AssetDocument::Geometry(GeometryDocument::Box {
            size: [2.0, 3.0, 4.0],
        }),
    );
    document.assets.insert(
        "checker".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 8,
            squares: 2,
        }),
    );
    let mut material = MaterialDocument::physical([0.3, 0.6, 0.9, 1.0], 0.37, 0.61);
    let MaterialDocument::Physical(data) = &mut material else {
        unreachable!()
    };
    data.data.name = Some("Shared painted metal".into());
    data.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("checker".into()),
            offset: [0.15, 0.25],
            rotation: 0.42,
            scale: [2.0, 3.0],
            channel: 1,
        },
    );
    document
        .assets
        .insert("shared-material".into(), AssetDocument::Material(material));

    let mut root = NodeDocument::new("root");
    root.name = Some("装配".into());
    root.transform.translation = [10.0, 0.0, 0.0];
    root.children = vec!["mesh-b".into(), "mesh-a".into()];

    let mut first = NodeDocument::new("mesh-a");
    first.name = Some("First cube".into());
    first.transform.translation = [1.0, 2.0, 3.0];
    let mut mesh = MeshDocument::new("cube", "shared-material");
    mesh.name = "Painted surface".into();
    mesh.cast_shadows = false;
    mesh.receive_shadows = false;
    mesh.render_order = 7;
    first.mesh = Some(mesh);
    first.split_primitive = true;

    let mut second = NodeDocument::new("mesh-b");
    second.transform.translation = [-3.0, 0.0, 1.0];
    second.visible = false;
    second.mesh = Some(MeshDocument::new("cube", "shared-material"));

    let mut camera = NodeDocument::new("camera");
    camera.camera =
        Some(CameraDocument::from_runtime(&Camera::new_perspective(53.0, 1.6, 0.05)).unwrap());
    camera.transform.translation = [8.0, 4.0, 12.0];
    let mut light = NodeDocument::new("light");
    light.light = Some(
        LightDocument::from_runtime(&Light::new_directional(Vec3::new(1.0, 0.85, 0.7), 3.5))
            .unwrap(),
    );

    // Allocation order intentionally differs from root and sibling order.
    document.nodes = vec![second, camera, root, first, light];
    document.roots = vec!["light".into(), "root".into(), "camera".into()];
    document.active_camera = Some("camera".into());
    document.settings.background = BackgroundDocument::Texture {
        texture: "checker".into(),
        rotation: 0.72,
        intensity: 1.3,
        mapping: BackgroundMappingDocument::Equirectangular,
    };
    document.settings.environment.texture = Some("checker".into());
    document.settings.environment.intensity = 1.8;
    document.settings.environment.ambient = [0.12, 0.23, 0.34];
    document.settings.tone_mapping.exposure = 1.47;
    document.settings.bloom.enabled = true;
    document.settings.bloom.strength = 0.38;
    document
}

fn node<'a>(document: &'a SceneDocument, id: &str) -> &'a NodeDocument {
    document.nodes.iter().find(|node| node.id == id).unwrap()
}

#[tokio::test]
async fn exact_local_affine_survives_save_reopen_with_authored_trs() {
    let path = std::env::temp_dir().join(format!("myth-scene-{}.myth.json", uuid::Uuid::new_v4()));
    let mut loaded = static_scene()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let handle = loaded.node("mesh-a").unwrap();
    let authored = loaded.scene.node(handle).unwrap().transform;
    loaded.scene.rest_transforms.insert(handle, authored);
    loaded.scene.edit_node_transform(handle, |transform| {
        transform.position = Vec3::splat(4.0);
    });
    let affine =
        Affine3A::from_cols_array(&[1.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 12.0, 2.0, 3.0]);
    assert!(
        loaded
            .scene
            .set_node_local_affine_override(handle, Some(affine))
    );
    loaded.save_to_file(&path).unwrap();
    drop(loaded);

    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    std::fs::remove_file(&path).unwrap();
    let snapshot = reopened.snapshot().unwrap();
    let saved_node = node(&snapshot, "mesh-a");
    assert_eq!(
        saved_node.local_affine_override,
        Some(affine.to_cols_array())
    );
    assert_eq!(saved_node.transform.translation, [1.0, 2.0, 3.0]);

    let handle = reopened.node("mesh-a").unwrap();
    let restored = reopened.scene.node(handle).unwrap();
    assert_eq!(restored.transform.local_affine_override(), Some(affine));
    assert_eq!(
        *restored.world_matrix(),
        Affine3A::from_translation(Vec3::new(10.0, 0.0, 0.0)) * affine,
    );

    assert!(reopened.scene.set_node_local_affine_override(handle, None));
    reopened.scene.update_matrix_world();
    assert_eq!(
        *reopened.scene.node(handle).unwrap().world_matrix(),
        Affine3A::from_translation(Vec3::new(11.0, 2.0, 3.0)),
    );
    assert_eq!(
        node(&reopened.snapshot().unwrap(), "mesh-a").local_affine_override,
        None
    );

    assert!(
        reopened
            .scene
            .set_node_local_affine_override(handle, Some(affine))
    );
    reopened.scene.edit_node_transform(handle, |transform| {
        transform.position += Vec3::X;
    });
    assert_eq!(
        node(&reopened.snapshot().unwrap(), "mesh-a").local_affine_override,
        None
    );
}

#[test]
fn scene_document_rejects_non_finite_local_affine() {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("node"));
    document.roots.push("node".into());
    for component in 0..12 {
        let mut affine = Affine3A::IDENTITY.to_cols_array();
        affine[component] = f32::INFINITY;
        document.nodes[0].local_affine_override = Some(affine);
        assert!(
            document
                .to_json()
                .unwrap_err()
                .to_string()
                .contains("non-finite local affine override")
        );
    }
}

#[tokio::test]
async fn fresh_asset_servers_restore_authored_scene_and_shared_resources() {
    let original = static_scene();
    let parsed = SceneDocument::from_json(&original.to_json().unwrap()).unwrap();
    let mut first = parsed.instantiate(std::env::temp_dir()).await.unwrap();
    let first_mesh = first.scene.mesh(first.node("mesh-a").unwrap()).unwrap();
    let second_mesh = first.scene.mesh(first.node("mesh-b").unwrap()).unwrap();
    assert_eq!(first_mesh.geometry, second_mesh.geometry);
    assert_eq!(first_mesh.material, second_mesh.material);
    for mesh in [first_mesh, second_mesh] {
        assert_eq!(
            mesh.morph_generation(),
            0,
            "rigid loads must not initialize Morph state"
        );
        assert!(!mesh.morph_uniforms.is_initialized());
    }
    let initial_material = first.assets.materials.get(first_mesh.material).unwrap();
    let initial_uuid = initial_material.uuid();
    let first_node = first.scene.node(first.node("mesh-a").unwrap()).unwrap();
    assert_eq!(
        first_node.world_matrix().transform_point3(Vec3::ZERO),
        Vec3::new(11.0, 2.0, 3.0)
    );
    assert_eq!(
        first.scene.root_nodes(),
        &[
            first.node("light").unwrap(),
            first.node("root").unwrap(),
            first.node("camera").unwrap(),
        ]
    );
    assert_eq!(
        first
            .scene
            .node(first.node("root").unwrap())
            .unwrap()
            .children(),
        &[first.node("mesh-b").unwrap(), first.node("mesh-a").unwrap(),]
    );
    assert_eq!(first.scene.active_camera, first.node("camera"));

    let snapshot = first.snapshot().unwrap();
    assert_eq!(snapshot.nodes, original.nodes);
    assert_eq!(snapshot.assets, original.assets);
    assert_eq!(snapshot.settings, original.settings);
    let saved_json = snapshot.to_json().unwrap();
    drop(initial_material);
    drop(first);

    let mut reopened = SceneDocument::from_json(&saved_json)
        .unwrap()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let mesh = reopened
        .scene
        .mesh(reopened.node("mesh-a").unwrap())
        .unwrap();
    let reopened_material = reopened.assets.materials.get(mesh.material).unwrap();
    assert_ne!(
        reopened_material.uuid(),
        initial_uuid,
        "resources must be recreated in a fresh server"
    );
    assert_eq!(reopened.snapshot().unwrap(), snapshot);
}

#[tokio::test]
// Persistence must preserve the exact authored values, not an approximation.
#[allow(clippy::float_cmp)]
async fn runtime_edits_deletion_and_new_nodes_keep_stable_document_identities() {
    let mut loaded = static_scene()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let root = loaded.node("root").unwrap();
    let first = loaded.node("mesh-a").unwrap();
    let removed = loaded.node("mesh-b").unwrap();
    let camera = loaded.node("camera").unwrap();
    loaded.scene.edit_node_transform(first, |transform| {
        transform.position = Vec3::new(4.0, 5.0, 6.0);
        transform.scale = Vec3::new(1.0, 2.0, 3.0);
    });
    loaded.scene.set_name(first, "Edited mesh");
    loaded.scene.remove_node(removed);
    let added = loaded.scene.add_to_parent(Node::new(), root);
    loaded.scene.set_name(added, "New persistent child");
    loaded.scene.attach(first, camera);
    loaded.scene.environment.intensity = 2.7;
    loaded
        .scene
        .light_mut(loaded.node("light").unwrap())
        .unwrap()
        .intensity = 8.5;
    let material = loaded.bindings.assets.materials["shared-material"];
    let replacement = Material::new_physical(Vec4::new(0.7, 0.2, 0.1, 1.0));
    replacement.as_physical().unwrap().uniforms_mut().roughness = 0.83;
    assert!(
        loaded
            .assets
            .materials
            .update(material, replacement)
            .is_some()
    );

    let snapshot = loaded.snapshot().unwrap();
    assert!(loaded.node("mesh-b").is_none());
    assert!(!snapshot.nodes.iter().any(|node| node.id == "mesh-b"));
    let added_id = snapshot
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("New persistent child"))
        .unwrap()
        .id
        .clone();
    assert_ne!(
        added_id, "mesh-b",
        "a reused slot must receive a new persistent identity"
    );
    assert_eq!(loaded.node(&added_id), Some(added));
    assert_eq!(
        node(&snapshot, "mesh-a").transform.translation,
        [4.0, 5.0, 6.0]
    );
    assert_eq!(node(&snapshot, "mesh-a").transform.scale, [1.0, 2.0, 3.0]);
    assert_eq!(
        node(&snapshot, "mesh-a").name.as_deref(),
        Some("Edited mesh")
    );
    assert_eq!(node(&snapshot, "camera").children, ["mesh-a"]);
    assert_eq!(
        node(&snapshot, "root").children,
        std::slice::from_ref(&added_id)
    );
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        &snapshot.assets["shared-material"]
    else {
        panic!("physical material expected")
    };
    assert_eq!(material.data.parameters.color, [0.7, 0.2, 0.1, 1.0]);
    assert_eq!(material.data.parameters.roughness, 0.83);
    assert_eq!(
        loaded.snapshot().unwrap(),
        snapshot,
        "repeat save must preserve generated IDs"
    );

    let mut reopened = snapshot.instantiate(std::env::temp_dir()).await.unwrap();
    assert_eq!(reopened.snapshot().unwrap(), snapshot);
}

#[tokio::test]
async fn failed_capture_keeps_existing_bindings_and_reports_unknown_asset_provenance() {
    let mut loaded = static_scene()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let old_bindings = loaded.bindings.nodes.clone();
    let added = loaded.scene.add_node(Node::new());
    loaded.scene.set_name(added, "Uncommitted identity");
    let mesh_node = loaded.node("mesh-a").unwrap();
    let mut mesh = loaded.scene.mesh(mesh_node).unwrap().clone();
    mesh.material = loaded.assets.materials.add(Material::new_unlit(Vec4::ONE));
    loaded.scene.set_mesh(mesh_node, mesh);
    let error = loaded.snapshot().unwrap_err();
    assert!(matches!(error, SceneIoError::Unsupported(_)), "{error}");
    assert_eq!(loaded.bindings.nodes, old_bindings);
}

#[tokio::test]
async fn callbacks_cannot_be_silently_dropped_during_capture() {
    let mut loaded = SceneDocument::new()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    loaded.scene.add_logic(CallbackLogic(
        |_: &mut Scene, _: &myth_resources::Input, _: f32| {},
    ));
    let error = loaded.snapshot().unwrap_err();
    assert!(matches!(error, SceneIoError::Unsupported(_)), "{error}");
}

#[tokio::test]
async fn orphaned_components_are_rejected_instead_of_omitted_from_the_snapshot() {
    let mut loaded = SceneDocument::new()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let stale = loaded.scene.add_node(Node::new());
    loaded.scene.remove_node(stale);
    loaded
        .scene
        .cameras
        .insert(stale, Camera::new_perspective(60.0, 1.0, 0.1));
    let error = loaded.snapshot().unwrap_err();
    assert!(matches!(error, SceneIoError::Invalid(_)), "{error}");
    assert!(loaded.bindings.nodes.is_empty());
}

#[tokio::test]
async fn a_missing_source_returns_an_asset_error_and_leaves_the_open_scene_usable() {
    let mut active = static_scene()
        .instantiate(std::env::temp_dir())
        .await
        .unwrap();
    let baseline = active.snapshot().unwrap();
    let mut missing = SceneDocument::new();
    missing.assets.insert(
        "missing-texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: format!("myth-scene-nonexistent-{}.png", uuid::Uuid::new_v4()),
            color_space: TextureColorSpace::Srgb,
            mipmaps: false,
        }),
    );
    let result = missing.instantiate(std::env::temp_dir()).await;
    let Err(error) = result else {
        panic!("missing image unexpectedly loaded")
    };
    assert!(matches!(error, SceneIoError::Asset(_)), "{error}");
    assert!(error.to_string().contains("missing-texture"));
    assert_eq!(active.snapshot().unwrap(), baseline);
}

fn hierarchy() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut root = NodeDocument::new("root");
    root.children = vec!["a".into(), "b".into()];
    document.nodes = vec![root, NodeDocument::new("a"), NodeDocument::new("b")];
    document.roots = vec!["root".into()];
    document
}

#[test]
fn invalid_graphs_and_references_fail_before_loading() {
    type InvalidSceneCase = (&'static str, fn(&mut SceneDocument));
    let cases: [InvalidSceneCase; 10] = [
        ("duplicate IDs", |doc| doc.nodes.push(doc.nodes[0].clone())),
        ("missing child", |doc| {
            doc.nodes[0].children.push("missing".into());
        }),
        ("duplicate child", |doc| {
            doc.nodes[0].children.push("a".into());
        }),
        ("multiple parents", |doc| {
            doc.nodes[2].children.push("a".into());
        }),
        ("duplicate roots", |doc| doc.roots.push("root".into())),
        ("child as root", |doc| doc.roots.push("a".into())),
        ("missing root", |doc| doc.roots.clear()),
        ("disconnected cycle", |doc| {
            doc.nodes[0].children.clear();
            doc.nodes[1].children.push("b".into());
            doc.nodes[2].children.push("a".into());
        }),
        ("active non-camera", |doc| {
            doc.active_camera = Some("root".into());
        }),
        ("missing geometry/material", |doc| {
            doc.nodes[1].mesh = Some(MeshDocument::new("absent", "absent"));
        }),
    ];
    for (label, mutate) in cases {
        let mut document = hierarchy();
        mutate(&mut document);
        assert!(
            matches!(document.validate(), Err(SceneIoError::Invalid(_))),
            "{label}"
        );
    }
    let mut wrong_kind = static_scene();
    wrong_kind.nodes[0].mesh.as_mut().unwrap().geometry = "shared-material".into();
    assert!(matches!(
        wrong_kind.validate(),
        Err(SceneIoError::Invalid(_))
    ));
}

#[test]
fn unsupported_versions_unknown_fields_and_invalid_transform_data_are_rejected() {
    let baseline = hierarchy();
    let mut future = baseline.clone();
    future.version += 1;
    let future_json = serde_json::to_string(&future).unwrap();
    assert!(matches!(
        SceneDocument::from_json(&future_json),
        Err(SceneIoError::Unsupported(_))
    ));
    let mut unknown = serde_json::to_value(&baseline).unwrap();
    unknown["nodes"][0]["unrecognized_component"] = serde_json::json!({});
    assert!(matches!(
        SceneDocument::from_json(&unknown.to_string()),
        Err(SceneIoError::Json(_))
    ));
    let mut unknown = serde_json::to_value(&baseline).unwrap();
    unknown["editor_state"] = serde_json::json!({});
    assert!(matches!(
        SceneDocument::from_json(&unknown.to_string()),
        Err(SceneIoError::Json(_))
    ));
    let mut invalid = baseline.clone();
    invalid.nodes[0].transform.translation[1] = f32::NAN;
    assert!(
        invalid.to_json().is_err(),
        "nonfinite data must not become JSON null"
    );
    invalid = baseline;
    invalid.nodes[0].transform.rotation = [0.0; 4];
    assert!(invalid.validate().is_err());
}

#[test]
fn deep_hierarchy_validation_does_not_recurse_on_the_process_stack() {
    let mut document = SceneDocument::new();
    for index in 0..5_000 {
        let mut node = NodeDocument::new(format!("node-{index}"));
        if index + 1 < 5_000 {
            node.children.push(format!("node-{}", index + 1));
        }
        document.nodes.push(node);
    }
    document.roots.push("node-0".into());
    document.validate().unwrap();
}

#[cfg(not(feature = "3dgs"))]
#[test]
fn gaussian_components_require_the_feature_instead_of_disappearing() {
    let mut document = hierarchy();
    document.nodes[0].gaussian = Some(serde_json::json!({"asset": "splat-source"}));
    assert!(matches!(
        document.validate(),
        Err(SceneIoError::Unsupported(_))
    ));
}

#[cfg(feature = "3dgs")]
mod gaussian {
    use super::*;
    use myth_resources::GaussianAssetHandle;
    use myth_scene::{
        GaussianClip, GaussianInstance, GaussianLodConstraint, GaussianNativeSurfaceSettings,
    };
    use myth_scene_io::{GaussianDocument, GaussianSourceDocument};
    use std::fmt::Write as _;
    use std::path::PathBuf;

    struct PlyFixture {
        directory: PathBuf,
        source: PathBuf,
    }

    impl PlyFixture {
        fn new() -> Self {
            let directory =
                std::env::temp_dir().join(format!("myth-scene-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&directory).unwrap();
            let source = directory.join("fixture.ply");
            let properties = [
                "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
                "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
            ];
            let mut header =
                String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
            for property in properties {
                writeln!(header, "property float {property}").unwrap();
            }
            header.push_str("end_header\n");
            let mut bytes = header.into_bytes();
            for value in [
                1.0_f32, 2.0, 3.0, 0.0, 0.4, 0.8, 2.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(&source, bytes).unwrap();
            Self { directory, source }
        }
    }

    impl Drop for PlyFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.source);
            let _ = std::fs::remove_file(self.directory.join("scene.myth.json"));
            let _ = std::fs::remove_dir(&self.directory);
        }
    }

    #[tokio::test]
    async fn hybrid_mesh_and_ply_scene_reopens_with_shared_gaussian_data_and_distinct_instances() {
        let fixture = PlyFixture::new();
        let mut original = static_scene();
        original.assets.insert(
            "splat-source".into(),
            AssetDocument::Gaussian(GaussianSourceDocument::Ply {
                uri: "fixture.ply".into(),
            }),
        );
        let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
        instance.clip = Some(GaussianClip::new(Vec3::ZERO, Vec3::splat(10.0)).unwrap());
        instance.lod_constraint = GaussianLodConstraint::CoarsestOnly;
        instance.native_surface = GaussianNativeSurfaceSettings::max_density_plane();
        instance
            .native_surface
            .material_mut()
            .set_roughness(0.29)
            .unwrap();
        instance.cast_shadows = true;
        let mut first = NodeDocument::new("splat-a");
        first.transform.translation = [3.0, 4.0, 5.0];
        first.gaussian =
            Some(GaussianDocument::from_runtime(&instance, "splat-source".into()).unwrap());
        let mut second = NodeDocument::new("splat-b");
        second.transform.scale = [2.0; 3];
        second.gaussian = Some(
            GaussianDocument::from_runtime(
                &GaussianInstance::new(GaussianAssetHandle::default()),
                "splat-source".into(),
            )
            .unwrap(),
        );
        original.nodes.extend([first, second]);
        original.roots.extend(["splat-a".into(), "splat-b".into()]);
        let mut loaded = original.instantiate(&fixture.directory).await.unwrap();
        let first = loaded
            .scene
            .gaussian_instance(loaded.node("splat-a").unwrap())
            .unwrap();
        let second = loaded
            .scene
            .gaussian_instance(loaded.node("splat-b").unwrap())
            .unwrap();
        assert_eq!(first.asset, second.asset);
        assert_ne!(first.clip, second.clip);
        let asset = loaded.assets.gaussian_assets.get(first.asset).unwrap();
        assert_eq!(
            asset
                .pages()
                .iter()
                .map(myth_resources::GaussianPage::point_count)
                .sum::<usize>(),
            1
        );
        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(snapshot, original);
        let scene_path = fixture.directory.join("scene.myth.json");
        loaded.save_to_file(&scene_path).unwrap();
        assert_eq!(
            SceneDocument::read_from_file(&scene_path).unwrap(),
            snapshot
        );
        drop(asset);
        drop(loaded);

        let mut reopened = SceneDocument::load_from_file(&scene_path).await.unwrap();
        assert_eq!(reopened.snapshot().unwrap(), snapshot);
        let handle = reopened.node("splat-a").unwrap();
        reopened
            .scene
            .gaussian_instance_mut(handle)
            .unwrap()
            .cast_shadows = false;
        let edited = reopened.snapshot().unwrap();
        assert!(
            !node(&edited, "splat-a")
                .gaussian
                .as_ref()
                .unwrap()
                .cast_shadows
        );
        assert_eq!(node(&edited, "splat-b"), node(&snapshot, "splat-b"));
    }

    #[tokio::test]
    async fn mgs_sources_recreate_streaming_state_while_preserving_authored_lod() {
        let fixture_directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/mgs-1.0-fc");
        let mut document = SceneDocument::new();
        document.assets.insert(
            "stream".into(),
            AssetDocument::Gaussian(GaussianSourceDocument::Mgs {
                uri: "scene.mgs".into(),
            }),
        );
        let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
        instance.lod_constraint = GaussianLodConstraint::Adaptive;
        let mut stream_node = NodeDocument::new("stream-node");
        stream_node.gaussian =
            Some(GaussianDocument::from_runtime(&instance, "stream".into()).unwrap());
        document.nodes.push(stream_node);
        document.roots.push("stream-node".into());
        let mut loaded = document.instantiate(&fixture_directory).await.unwrap();
        let asset_handle = loaded.bindings.assets.gaussians["stream"];
        let resource = loaded.assets.gaussian_assets.get(asset_handle).unwrap();
        assert!(resource.is_streaming_metadata());
        let stream = loaded
            .assets
            .myth_gaussian_stream_snapshot(asset_handle)
            .unwrap();
        assert!(
            !stream.ready_pages().is_empty(),
            "required bootstrap content must be ready"
        );
        let original_identity = stream.source_identity();
        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(snapshot, document);
        drop(resource);
        drop(stream);
        drop(loaded);

        let parsed = SceneDocument::from_json(&snapshot.to_json().unwrap()).unwrap();
        let mut reopened = parsed.instantiate(&fixture_directory).await.unwrap();
        let asset_handle = reopened.bindings.assets.gaussians["stream"];
        let stream = reopened
            .assets
            .myth_gaussian_stream_snapshot(asset_handle)
            .unwrap();
        assert_ne!(stream.source_identity(), original_identity);
        assert!(!stream.ready_pages().is_empty());
        assert_eq!(reopened.snapshot().unwrap(), snapshot);
    }
}
