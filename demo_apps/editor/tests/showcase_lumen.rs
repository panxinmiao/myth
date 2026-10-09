//! Lumen Tides keeps the original GPU field and native emitter geometry through
//! the editor's ordinary authoring, save, reload and simulation paths.
#![allow(clippy::float_cmp)]

use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;

use myth::prelude::*;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, BehaviorCodec, GeometryDocument, MaterialDocument};
use showcase::editor_support::lumen::{
    EmitterCodec, LumenCodec, LumenLogic, LumenParameters, MATERIAL_CODEC_ID, Preset, TYPE_ID,
};
use showcase::lumen::VisualPreset;
use showcase::lumen_gpu::{DESKTOP_LIGHT_COUNT, EmitterMaterial, MOBILE_LIGHT_COUNT};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-lumen-test-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-lumen-test-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn field(scene: &Scene) -> &LumenLogic {
    scene
        .logic_instances()
        .find_map(|logic| {
            let any: &dyn Any = logic;
            any.downcast_ref::<LumenLogic>()
        })
        .expect("restored native Lumen behavior")
}

#[tokio::test]
async fn original_presets_keep_gpu_field_and_exact_rig_settings() {
    let root = showcase_scenes::bundled_asset_root();
    for (preset, local_lights, bloom) in [
        (VisualPreset::Tide, true, true),
        (VisualPreset::Afterglow, true, true),
        (VisualPreset::Tide, false, true),
        (VisualPreset::Tide, true, false),
    ] {
        let document = showcase_scenes::lumen::build(&root, preset, local_lights, bloom)
            .await
            .unwrap();
        let loaded = workflow::instantiate_document(&document, &root)
            .await
            .unwrap();
        let logic = field(&loaded.scene);
        let emitter_id = showcase_scenes::lumen::EMITTER_MATERIAL;
        assert!(
            myth_editor::assets::materials::library::sphere_preview_unavailable(
                &document, emitter_id
            )
            .is_some_and(|reason| reason.contains("emitter geometry"))
        );
        assert!(
            myth_editor::assets::materials::library::preview_document(&document, emitter_id)
                .is_err()
        );
        let physical = document
            .assets
            .iter()
            .find_map(|(id, asset)| {
                let AssetDocument::Material(material) = asset else {
                    return None;
                };
                let material = match material {
                    MaterialDocument::Gltf {
                        overrides: Some(material),
                        ..
                    } => material.as_ref(),
                    material => material,
                };
                matches!(material, MaterialDocument::Physical(_)).then_some(id)
            })
            .expect("architecture physical material");
        assert!(
            myth_editor::assets::materials::library::sphere_preview_unavailable(
                &document, physical
            )
            .is_none()
        );
        myth_editor::assets::materials::library::preview_document(&document, physical).unwrap();
        assert_eq!(logic.parameters.count, DESKTOP_LIGHT_COUNT);
        assert_eq!(logic.parameters.local_lights, local_lights);
        assert_eq!(logic.parameters.preset.index(), preset.index());
        assert_eq!(logic.parameters.time, 0.0);
        assert_eq!(
            document
                .behaviors
                .iter()
                .filter(|behavior| behavior.type_id == TYPE_ID)
                .count(),
            1
        );
        assert_eq!(document.behaviors[0].type_id, TYPE_ID);
        assert_eq!(
            document
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count(),
            1,
            "the 2048 GPU lights must not become CPU scene light nodes"
        );
        let mut reference = Scene::new();
        let rig = showcase::lumen::LumenRig::new(
            &mut reference,
            loaded.bindings.assets.textures["showcase/environment"],
            1280.0 / 720.0,
            false,
        );
        rig.apply(&mut reference, preset, false, bloom);
        let settings = myth_scene_io::SceneSettingsDocument::capture(&reference, |handle| {
            loaded
                .bindings
                .assets
                .texture_id(handle)
                .cloned()
                .ok_or_else(|| myth_scene_io::SceneIoError::Invalid("missing texture".into()))
        })
        .unwrap();
        assert_eq!(document.settings, settings);
        assert_eq!(
            document
                .nodes
                .iter()
                .find(|node| node.id == "showcase/camera")
                .unwrap()
                .camera
                .as_ref()
                .unwrap(),
            &myth_scene_io::CameraDocument::from_runtime(reference.camera(rig.camera).unwrap())
                .unwrap()
        );
        let emitter = loaded.assets.materials.get(logic.material).unwrap();
        let material = emitter.as_custom::<EmitterMaterial>().unwrap();
        assert_eq!(
            material.field().to_array(),
            [0.0, preset.index() as f32, DESKTOP_LIGHT_COUNT as f32, 0.0]
        );
    }
}

#[tokio::test]
async fn native_geometry_and_behavior_survive_save_reopen_and_play() {
    let root = showcase_scenes::bundled_asset_root();
    let mut document = showcase_scenes::lumen::build(&root, VisualPreset::Afterglow, true, true)
        .await
        .unwrap();
    document.behaviors[0].params = serde_json::to_value(LumenParameters {
        preset: Preset::Afterglow,
        count: MOBILE_LIGHT_COUNT,
        time: 3.5,
        speed: 2.0,
        paused: false,
        local_lights: false,
    })
    .unwrap();
    let directory = Directory::new();
    let session = EditorSession::from_document(document, root, None).unwrap();
    let path = directory.0.join("afterglow.mythscene");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    let (reopened, mut loaded) = workflow::open(path).await.unwrap();
    assert_eq!(saved.document, reopened.document);
    let AssetDocument::Geometry(GeometryDocument::Native { uri, .. }) =
        &saved.document.assets[showcase_scenes::lumen::EMITTER_GEOMETRY]
    else {
        panic!("emitters must keep native CPU geometry provenance");
    };
    let geometry = std::fs::canonicalize(directory.0.join(uri)).unwrap();
    assert!(
        geometry.starts_with(std::fs::canonicalize(&directory.0).unwrap()),
        "saved scenes must not depend on the temporary geometry staging cache"
    );
    assert!(std::fs::metadata(&geometry).unwrap().len() > 1000);
    let AssetDocument::Material(MaterialDocument::Custom(material)) =
        &saved.document.assets[showcase_scenes::lumen::EMITTER_MATERIAL]
    else {
        panic!("emitters must retain their registered custom shader material");
    };
    assert_eq!(material.codec, MATERIAL_CODEC_ID);
    assert!(
        material
            .contract
            .shader_source
            .as_ref()
            .unwrap()
            .contains("tide_sample")
    );
    assert_eq!(field(&loaded.scene).parameters.time, 3.5);
    loaded
        .scene
        .update(&myth::resources::Input::default(), 0.25);
    assert_eq!(field(&loaded.scene).parameters.time, 4.0);
    assert_eq!(loaded.snapshot().unwrap().behaviors[0].params["time"], 4.0);
    assert_eq!(
        reopened.document.behaviors[0].params["time"], 3.5,
        "simulation must not mutate the authoring document"
    );
    assert!(
        loaded
            .scene
            .set_behavior_enabled(showcase_scenes::lumen::FIELD_BEHAVIOR, false)
    );
    loaded.scene.update(&myth::resources::Input::default(), 0.5);
    assert_eq!(field(&loaded.scene).parameters.time, 4.0);
}

#[test]
fn emitter_codec_retains_uniforms_and_render_settings() {
    let mut registry = myth_scene_io::MaterialCodecRegistry::default();
    registry.register(EmitterCodec).unwrap();
    let original = Material::new_custom(
        EmitterMaterial::default()
            .with_field(Vec4::new(7.25, 1.0, MOBILE_LIGHT_COUNT as f32, 0.0))
            .with_side(Side::Double)
            .with_alpha_mode(AlphaMode::Blend)
            .with_depth_write(false),
    );
    let captured = registry
        .capture(&original, &mut |_| panic!("no textures"))
        .unwrap();
    let restored = registry
        .restore(&captured, &mut |_| panic!("no textures"))
        .unwrap();
    assert_eq!(
        registry
            .capture(&restored, &mut |_| panic!("no textures"))
            .unwrap(),
        captured
    );
    let mut invalid = captured;
    invalid.parameters["unexpected"] = true.into();
    assert!(registry.validate_document(&invalid).is_err());
}

#[test]
fn emitter_codec_rejects_finite_uniforms_outside_the_gpu_field_domain() {
    use myth_scene_io::MaterialCodec;
    let mut registry = myth_scene_io::MaterialCodecRegistry::default();
    registry.register(EmitterCodec).unwrap();
    let valid = registry
        .capture(
            &showcase::lumen_gpu::emitter_material(DESKTOP_LIGHT_COUNT),
            &mut |_| panic!("no textures"),
        )
        .unwrap();
    for field in [
        [-0.1, 0.0, 2048.0, 0.0],
        [12.0, 0.0, 2048.0, 0.0],
        [0.0, -1.0, 2048.0, 0.0],
        [0.0, 0.5, 2048.0, 0.0],
        [0.0, 2.0, 2048.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 513.0, 0.0],
        [0.0, 0.0, 2048.5, 0.0],
        [0.0, 0.0, 4096.0, 0.0],
        [0.0, 0.0, 2048.0, 1.0],
    ] {
        let mut invalid = valid.clone();
        invalid.parameters["field"] = serde_json::json!(field);
        assert!(
            registry.validate_document(&invalid).is_err(),
            "preflight admitted {field:?}"
        );
        assert!(
            EmitterCodec
                .decode(1, &invalid.parameters, &mut |_| panic!("no textures"))
                .is_err(),
            "material reconstruction admitted {field:?}"
        );
        let material = Material::new_custom(EmitterMaterial::default().with_field(field.into()));
        assert!(
            registry
                .capture(&material, &mut |_| panic!("no textures"))
                .is_err(),
            "native material capture admitted {field:?}"
        );
    }
    for field in [[0.0, 0.0, 512.0, 0.0], [11.999, 1.0, 2048.0, 0.0]] {
        let mut parameters = valid.parameters.clone();
        parameters["field"] = serde_json::json!(field);
        EmitterCodec.validate_parameters(1, &parameters).unwrap();
    }
}

#[test]
fn emitter_shader_validates_for_emitter_geometry_and_ordinary_box_assignments() {
    use myth::renderer::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
    use myth::renderer::pipeline::vertex::generate_vertex_layout;
    use myth::resources::ShaderDefines;

    let material = EmitterMaterial::default();
    for (geometry, has_particle_id) in [
        (
            showcase::lumen_gpu::emitter_geometry(DESKTOP_LIGHT_COUNT),
            true,
        ),
        (Geometry::new_box(1.0, 1.0, 1.0), false),
        (Geometry::new_sphere(1.0), false),
    ] {
        for mrt in [false, true] {
            let mut options = ShaderCompilationOptions::from_merged(
                &material.shader_defines(),
                geometry.shader_defines(),
                &ShaderDefines::new(),
                &ShaderDefines::new(),
            );
            if mrt {
                options.add_define("HAS_MRT_SPECULAR_DATA", "1");
                options.add_define("HAS_MRT_MATERIAL_DATA", "1");
            }
            options.inject_code(
                "vertex_input_code",
                generate_vertex_layout(&geometry).vertex_input_code,
            );
            options.inject_code(
                "scene_lighting_structs",
                myth::resources::uniforms::scene_lighting_structs_wgsl(),
            );
            options.inject_code(
                "binding_code",
                r"
                struct RenderState { unjittered_view_projection: mat4x4<f32> };
                struct Model { world_matrix: mat4x4<f32> };
                struct Emitter { field: vec4<f32> };
                @group(0) @binding(0) var<uniform> u_render_state: RenderState;
                @group(0) @binding(1) var<uniform> u_model: Model;
                @group(0) @binding(2) var<uniform> u_material: Emitter;
            ",
            );
            let source = ShaderGenerator::generate_custom_shader(
                "lumen-emitter-geometry-contract",
                material.shader_template().unwrap(),
                &options,
            );
            assert_eq!(source.contains("in.particle_id"), has_particle_id);
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        }
    }
}

#[test]
fn field_schema_rejects_invalid_tiers_time_and_references() {
    let descriptor = LumenCodec.descriptor().unwrap();
    let registry = workflow::registries();
    registry.behaviors.catalog().validate().unwrap();
    assert_eq!(
        descriptor.default_phase,
        myth_scene_io::BehaviorPhase::AfterAnimation
    );
    for parameters in [
        LumenParameters {
            count: 1024,
            ..Default::default()
        },
        LumenParameters {
            time: 12.0,
            ..Default::default()
        },
        LumenParameters {
            speed: f32::NAN,
            ..Default::default()
        },
    ] {
        assert!(parameters.validate().is_err());
    }
    let mut document = myth_scene_io::BehaviorDocument {
        id: "field".into(),
        owner: myth_scene_io::BehaviorOwner::Scene,
        enabled: true,
        phase: descriptor.default_phase,
        type_id: TYPE_ID.into(),
        version: 1,
        params: descriptor.defaults,
        state: None,
        node_refs: BTreeMap::default(),
        asset_refs: BTreeMap::default(),
    };
    assert!(LumenCodec.validate(&document).is_err());
    document.asset_refs.insert(
        "emitters".into(),
        myth_scene_io::BehaviorAssetReference {
            asset: "material".into(),
            kind: myth_scene_io::BehaviorAssetKind::Material,
        },
    );
    document
        .node_refs
        .insert("emitters".into(), "emitters-node".into());
    LumenCodec.validate(&document).unwrap();
    document.params["shader"] = "arbitrary code".into();
    assert!(LumenCodec.validate(&document).is_err());
}
