//! Real assets verify source preservation, optics, original light curves and state.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use myth::resources::{ButtonState, Input, Key};
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::demo_support::scenes::ShowcasePreset;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, BehaviorCodec, LoadedScene, MaterialDocument, SceneDocument};
use showcase::{
    editor_support::{lantern as sequence, prism as optics},
    lantern, prism,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-folio-court-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-folio-court-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tick(loaded: &mut LoadedScene, dt: f32) {
    loaded.scene.update(&Input::default(), dt);
    loaded.scene.prepare_render();
    assert!(
        loaded.scene.behavior_diagnostics().is_empty(),
        "dt={dt}: {:?}",
        loaded.scene.behavior_diagnostics()
    );
    assert!(loaded.behavior_diagnostics.is_empty());
    let camera_count = loaded.scene.cameras.len();
    assert_eq!(loaded.scene.behavior_instances().len(), 1 + camera_count);
}

fn physical<'a>(
    document: &'a SceneDocument,
    id: &str,
) -> &'a myth_scene_io::PhysicalMaterialDocument {
    let AssetDocument::Material(MaterialDocument::Physical(material)) = &document.assets[id] else {
        panic!("expected editable physical material {id}");
    };
    material
}

#[tokio::test]
async fn prism_preserves_editable_glass_and_animation_through_file_roundtrip() {
    let root = showcase_scenes::bundled_asset_root();
    let source = std::fs::read(root.join(prism::MODEL_FILE)).unwrap();
    let directory = Directory::new();
    for preset in [ShowcasePreset::PrismDay, ShowcasePreset::PrismDusk] {
        let mut document = showcase_scenes::build(&root, preset).await.unwrap();
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.camera.is_some())
                .count(),
            2
        );
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count(),
            3
        );
        assert_eq!(
            physical(&document, "showcase/glass/amber/on")
                .data
                .parameters
                .dispersion,
            2.5
        );
        assert_eq!(
            physical(&document, "showcase/glass/amber/off")
                .data
                .parameters
                .dispersion,
            0.0
        );
        assert_eq!(
            physical(&document, "showcase/glass/violet/on")
                .data
                .parameters
                .roughness,
            0.24
        );
        assert!(document.animation.players["showcase/model"].actions[prism::ANIMATION].enabled);
        let AssetDocument::Material(MaterialDocument::Physical(amber)) =
            document.assets.get_mut("showcase/glass/amber/on").unwrap()
        else {
            unreachable!()
        };
        amber.data.parameters.dispersion = 1.75;
        document.behaviors[0].params["dispersion"] = false.into();
        let session = EditorSession::from_document(document, root.clone(), None).unwrap();
        let path = directory.0.join(format!("{}.mythscene", preset.slug()));
        let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
        let (opened, _) = workflow::open(path).await.unwrap();
        assert_eq!(saved.document, opened.document);
        assert_eq!(
            physical(&opened.document, "showcase/glass/amber/on")
                .data
                .parameters
                .dispersion,
            1.75
        );
        let mut live = workflow::instantiate_preview(&opened.document, &opened.asset_base)
            .await
            .unwrap();
        let before: Vec<_> = opened
            .document
            .nodes
            .iter()
            .map(|node| {
                (
                    node.id.clone(),
                    live.scene
                        .node(live.bindings.nodes[&node.id])
                        .unwrap()
                        .transform,
                )
            })
            .collect();
        tick(&mut live, 0.75);
        let behavior = &opened.document.behaviors[0];
        for page in optics::PAGES {
            let mesh = live
                .scene
                .mesh(live.bindings.nodes[&behavior.node_refs[page]])
                .unwrap();
            assert_eq!(
                mesh.material,
                live.bindings.assets.materials[&format!("showcase/glass/{page}/off")]
            );
            assert!(!mesh.cast_shadows);
        }
        assert!(
            before.iter().any(|(id, before)| {
                let after = &live.scene.node(live.bindings.nodes[id]).unwrap().transform;
                after.position.distance(before.position) > 1.0e-5
                    || after.rotation.dot(before.rotation).abs() < 0.99999
            }),
            "Folio_Cycle did not animate a page"
        );
    }
    assert_eq!(std::fs::read(root.join(prism::MODEL_FILE)).unwrap(), source);
}

#[tokio::test]
async fn lantern_presets_reopen_with_original_light_curves_and_courtyard_switch() {
    let root = showcase_scenes::bundled_asset_root();
    let source = std::fs::read(root.join(lantern::MODEL_FILE)).unwrap();
    let directory = Directory::new();
    for (preset, visual) in [
        (ShowcasePreset::LanternNight, lantern::VisualPreset::Night),
        (ShowcasePreset::LanternDawn, lantern::VisualPreset::Dawn),
    ] {
        let mut document = showcase_scenes::build(&root, preset).await.unwrap();
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.camera.is_some())
                .count(),
            3
        );
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count(),
            29
        );
        assert_eq!(document.behaviors[0].node_refs.len(), 56);
        assert_eq!(document.behaviors[0].asset_refs.len(), 24);
        assert!(document.behaviors[0].state.is_none());
        document.behaviors[0].params["start_time"] = 0.0.into();
        let session = EditorSession::from_document(document, root.clone(), None).unwrap();
        let path = directory.0.join(format!("{}.mythscene", preset.slug()));
        let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
        let (opened, _) = workflow::open(path).await.unwrap();
        assert_eq!(saved.document, opened.document);
        assert!(
            opened.document.behaviors[0].state.is_none(),
            "authoring save introduced elapsed runtime state"
        );
        let mut live = workflow::instantiate_preview(&opened.document, &opened.asset_base)
            .await
            .unwrap();
        let mut reference = workflow::instantiate_preview(&opened.document, &opened.asset_base)
            .await
            .unwrap();
        let materials = lantern::CourtMaterials::from_assets(&reference.assets);
        let mut rig = lantern::CourtRig::new(
            &mut reference.scene,
            reference.bindings.assets.textures["showcase/environment"],
            1280.0 / 720.0,
            false,
            materials,
        );
        reference
            .scene
            .update_subtree(reference.bindings.nodes["showcase/model"]);
        rig.bind(&mut reference.scene).unwrap();
        for delta in [0.0, 0.9, 1.4, 3.7] {
            tick(&mut live, delta);
            let captured = live.snapshot().unwrap();
            let time = captured.behaviors[0].state.as_ref().unwrap()["time"]
                .as_f64()
                .unwrap() as f32;
            rig.animate(&mut reference.scene, visual, time, true);
            for &(index, reference_light) in rig.lights() {
                let actual = live
                    .scene
                    .light(live.bindings.nodes[&format!("showcase/light/lamp/{index:02}")])
                    .unwrap();
                let expected = reference.scene.light(reference_light).unwrap();
                assert_eq!(actual.intensity, expected.intensity);
                assert_eq!(actual.cast_shadows, expected.cast_shadows);
                let actual_lens = live
                    .scene
                    .mesh(
                        live.bindings.nodes
                            [&captured.behaviors[0].node_refs[&format!("lens_{index:02}")]],
                    )
                    .unwrap();
                let expected_lens = reference.scene.mesh(rig.lenses()[index]).unwrap();
                let step = materials
                    .handles()
                    .iter()
                    .position(|handle| *handle == expected_lens.material)
                    .unwrap();
                assert_eq!(
                    actual_lens.material,
                    live.bindings.assets.materials[&format!("showcase/lantern/glow/{step:02}")]
                );
            }
        }
        let mut input = Input::default();
        input.inject_key(Key::L, ButtonState::Pressed);
        live.scene.update(&input, 0.0);
        for index in 0..28 {
            let intensity = live
                .scene
                .light(live.bindings.nodes[&format!("showcase/light/lamp/{index:02}")])
                .unwrap()
                .intensity;
            assert_eq!(
                intensity == 0.0,
                index >= 24,
                "courtyard switch affected wrong lamp {index}"
            );
        }
        input = Input::default();
        input.inject_key(Key::G, ButtonState::Pressed);
        live.scene.update(&input, 0.2);
        let captured = live.snapshot().unwrap();
        assert!(
            (captured.behaviors[0].state.as_ref().unwrap()["time"]
                .as_f64()
                .unwrap()
                - 0.2)
                .abs()
                < 1.0e-6
        );
    }
    assert_eq!(
        std::fs::read(root.join(lantern::MODEL_FILE)).unwrap(),
        source
    );
}

#[tokio::test]
async fn lantern_capture_resume_and_disabled_behavior_keep_elapsed_time() {
    let root = showcase_scenes::bundled_asset_root();
    let mut document = showcase_scenes::build(&root, ShowcasePreset::LanternNight)
        .await
        .unwrap();
    document.behaviors[0].params["start_time"] = 0.0.into();
    document.behaviors[0].params["loop_sequence"] = true.into();
    let mut live = workflow::instantiate_preview(&document, &root)
        .await
        .unwrap();
    tick(&mut live, 2.5);
    let snapshot = live.snapshot().unwrap();
    let mut resumed = workflow::instantiate_preview(&snapshot, &root)
        .await
        .unwrap();
    tick(&mut live, 1.25);
    tick(&mut resumed, 1.25);
    assert_eq!(
        live.snapshot().unwrap().behaviors,
        resumed.snapshot().unwrap().behaviors
    );
    let before = resumed.snapshot().unwrap().behaviors[0].state.clone();
    assert!(
        resumed
            .scene
            .set_behavior_enabled("showcase/lantern/sequence", false)
    );
    tick(&mut resumed, 8.0);
    assert_eq!(resumed.snapshot().unwrap().behaviors[0].state, before);
    assert!(
        resumed
            .scene
            .set_behavior_enabled("showcase/lantern/sequence", true)
    );
    tick(&mut resumed, 1.0);
    assert_eq!(
        resumed.snapshot().unwrap().behaviors[0]
            .state
            .as_ref()
            .unwrap()["time"],
        4.75
    );
    tick(&mut resumed, 8.0);
    assert_eq!(
        resumed.snapshot().unwrap().behaviors[0]
            .state
            .as_ref()
            .unwrap()["time"],
        0.75
    );
    let mut invalid = snapshot.behaviors[0].clone();
    invalid.state = Some(serde_json::json!({"time": -1.0}));
    assert!(sequence::Codec.validate(&invalid).is_err());
    invalid = snapshot.behaviors[0].clone();
    invalid.node_refs.remove("light_01");
    assert!(sequence::Codec.validate(&invalid).is_err());

    let mut extreme = snapshot;
    extreme.behaviors[0].params["speed"] = 20.0.into();
    let mut extreme = workflow::instantiate_preview(&extreme, &root)
        .await
        .unwrap();
    tick(&mut extreme, f32::MAX);
    let bounded = extreme.snapshot().unwrap();
    let time = bounded.behaviors[0].state.as_ref().unwrap()["time"]
        .as_f64()
        .unwrap();
    assert!(time.is_finite() && (0.0..=f64::from(lantern::DURATION)).contains(&time));
    sequence::Codec.validate(&bounded.behaviors[0]).unwrap();
    for invalid_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        tick(&mut extreme, invalid_dt);
        assert_eq!(
            extreme.snapshot().unwrap().behaviors[0].state,
            bounded.behaviors[0].state
        );
    }
    tick(&mut extreme, 0.025);
    assert_ne!(
        extreme.snapshot().unwrap().behaviors[0].state,
        bounded.behaviors[0].state
    );
}
