//! Appearance transactions compare exact authored state, including preserved
//! inactive fields; these are persistence assertions rather than numeric solves.
#![allow(clippy::float_cmp)]

use myth::assets::native_image::NativeTextureSettings;
use myth::resources::{ImageHandle, Texture};
use myth::scene::{BackgroundMode, Camera, ProceduralSkyParams, Scene};
use myth_scene_io::{
    AntiAliasingDocument, AssetDocument, BackgroundDocument, BackgroundMappingDocument,
    CameraDocument, GeometryDocument, NodeDocument, SceneDocument, SceneSettingsDocument,
    TextureDocument, ToneMappingDocumentMode,
};
use serde_json::{Value, json};

use super::{EditOperation, EditRequest, QueryKind, QueryRequest, prepare_builtin, query};
use crate::scene::session::EditorSession;

fn session() -> EditorSession {
    let mut document = SceneDocument::new();
    let mut camera = NodeDocument::new("camera");
    camera.camera =
        Some(CameraDocument::from_runtime(&Camera::new_perspective(42.0, 1.5, 0.2)).unwrap());
    camera.transform.translation = [2.0, 3.0, 7.0];
    document.nodes.push(camera);
    document.roots.push("camera".into());
    document.active_camera = Some("camera".into());
    document.assets.insert(
        "map".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "private/scene.hdr".into(),
        }),
    );
    document.assets.insert(
        "lut".into(),
        AssetDocument::Texture(TextureDocument::Lut {
            uri: "private/grading.cube".into(),
        }),
    );
    document.settings.tone_mapping.lut_texture = Some("lut".into());
    document.settings.tone_mapping.lut_contribution = 0.3;
    document.settings.tone_mapping.film_grain = 0.07;
    document.settings.tone_mapping.chromatic_aberration = 0.02;
    document.settings.tone_mapping.vignette_color = [0.1, 0.2, 0.3];
    document.settings.bloom.max_mip_levels = 6;
    document.settings.bloom.karis_average = false;
    document.settings.environment.base_cube_size = 128;
    document.settings.environment.pmrem_size = 64;
    EditorSession::from_document(document, std::env::temp_dir(), None).unwrap()
}

fn request(session: &EditorSession, operations: Value) -> EditRequest {
    let mut wire = json!({"base_revision":session.revision(),"label":"Adjust scene appearance"});
    wire["operations"] = operations;
    serde_json::from_value(wire).unwrap()
}

fn query_kind(kind: QueryKind) -> QueryRequest {
    QueryRequest {
        kind,
        after_id: None,
        limit: 25,
        ids: Vec::new(),
        search: None,
    }
}

fn native_texture(dimension: wgpu::TextureViewDimension) -> AssetDocument {
    let mut settings =
        NativeTextureSettings::from_texture(&Texture::new_2d(None, ImageHandle::default()))
            .unwrap();
    settings.view_dimension = dimension.into();
    AssetDocument::Texture(TextureDocument::Native {
        uri: "private/cube.myth-image".into(),
        image_id: "cube-image".into(),
        texture_id: "cube-view".into(),
        settings,
    })
}

#[test]
fn environment_bindings_accept_classified_cube_and_preserve_legacy_but_reject_model_textures() {
    use crate::assets::library::{
        AssetMetadata, LibraryEntry, LibraryFacts, LibraryKind, environment,
    };
    let mut scene = session().document;
    scene.assets.insert(
        "cube".into(),
        native_texture(wgpu::TextureViewDimension::Cube),
    );
    environment::record(
        &mut scene,
        "cube",
        &LibraryEntry {
            id: "environment-entry".into(),
            revision: "pinned-revision".into(),
            kind: LibraryKind::Environment,
            metadata: AssetMetadata {
                name: "Studio".into(),
                ..Default::default()
            },
            source: "studio.myth-image".into(),
            color_space: myth_scene_io::TextureColorSpace::Linear,
            files: vec![],
            root_asset: None,
            facts: LibraryFacts::default(),
            origin: None,
        },
    );
    super::visual_settings::set_ibl_texture(&mut scene, Some("cube".into())).unwrap();
    super::visual_settings::set_background(
        &mut scene,
        super::visual_settings::BackgroundParameters::Texture {
            texture_id: "cube".into(),
            mapping: super::visual_settings::BackgroundTextureMapping::Cube,
            intensity: 1.0,
            rotation_radians: 0.0,
        },
    )
    .unwrap();
    assert!(matches!(
        scene.settings.background,
        BackgroundDocument::Texture {
            mapping: BackgroundMappingDocument::Cube,
            ..
        }
    ));
    scene.assets.insert(
        "embedded".into(),
        AssetDocument::Texture(TextureDocument::Gltf {
            uri: "model.glb".into(),
            node_index: 0,
            slot: "map".into(),
        }),
    );
    let before = scene.clone();
    assert!(super::visual_settings::set_ibl_texture(&mut scene, Some("embedded".into())).is_err());
    assert_eq!(scene, before);
    scene.settings.environment.texture = Some("embedded".into());
    super::visual_settings::set_ibl_texture(&mut scene, Some("embedded".into())).unwrap();
}

#[test]
fn appearance_batch_preserves_advanced_settings_and_commits_as_one_undo() {
    let mut session = session();
    let original = session.document.clone();
    let revision = session.revision();
    let request = request(
        &session,
        json!([
            {"op":"set_environment_lighting","ambient":[0.12,0.16,0.2],"intensity":1.7,"rotation_radians":0.4},
            {"op":"set_ibl_texture","texture_id":"map"},
            {"op":"set_background","background":{"mode":"texture","texture_id":"map","mapping":"equirectangular","intensity":0.8,"rotation_radians":-0.3}},
            {"op":"set_tone_mapping","parameters":{"mode":"agx_punchy","exposure":1.4,"gamma":1.1,"contrast":1.2,"saturation":0.9}},
            {"op":"set_bloom","parameters":{"enabled":true,"strength":0.3,"radius":0.6}},
            {"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"taa_fxaa","feedback_weight":0.9,"sharpen_intensity":0.3,"quality":"high"}}
        ]),
    );
    let prepared = prepare_builtin(&session, request).unwrap();
    assert_eq!(session.document, original);
    assert_eq!(session.revision(), revision);
    assert!(!session.can_undo());
    assert_eq!(prepared.summary.len(), 6);
    let mut expected = original.clone();
    expected.settings.environment.ambient = [0.12, 0.16, 0.2];
    expected.settings.environment.intensity = 1.7;
    expected.settings.environment.rotation = 0.4;
    expected.settings.environment.texture = Some("map".into());
    expected.settings.background = BackgroundDocument::Texture {
        texture: "map".into(),
        mapping: BackgroundMappingDocument::Equirectangular,
        intensity: 0.8,
        rotation: -0.3,
    };
    expected.settings.background_uniforms.intensity = 0.8;
    expected.settings.background_uniforms.rotation = -0.3;
    expected.settings.tone_mapping.mode = ToneMappingDocumentMode::AgxPunchy;
    expected.settings.tone_mapping.exposure = 1.4;
    expected.settings.tone_mapping.gamma = 1.1;
    expected.settings.tone_mapping.contrast = 1.2;
    expected.settings.tone_mapping.saturation = 0.9;
    expected.settings.bloom.enabled = true;
    expected.settings.bloom.strength = 0.3;
    expected.settings.bloom.radius = 0.6;
    expected.nodes[0].camera.as_mut().unwrap().anti_aliasing = AntiAliasingDocument::TaaFxaa {
        feedback_weight: 0.9,
        sharpen_intensity: 0.3,
        quality: myth_scene_io::FxaaQualityDocument::High,
    };
    // Complete equality also protects LUT/grain/vignette, bake quality, bloom
    // mip policy, SSAO kernel, SSR/SSGI configuration, assets and camera pose.
    assert_eq!(prepared.document, expected);
    assert!(
        session
            .apply_document(&prepared.label, prepared.document)
            .unwrap()
    );
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(!session.can_undo());
    assert!(session.redo());
    assert_eq!(session.document, expected);
}

#[test]
fn failed_appearance_operation_rolls_back_earlier_changes_and_keeps_history() {
    let mut session = session();
    session.document.assets.insert(
        "geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    session.document.assets.insert(
        "cube".into(),
        native_texture(wgpu::TextureViewDimension::Cube),
    );
    session.document.assets.insert(
        "array".into(),
        native_texture(wgpu::TextureViewDimension::D2Array),
    );
    let original = session.document.clone();
    let revision = session.revision();
    for bad in [
        json!({"op":"set_ibl_texture","texture_id":"missing"}),
        json!({"op":"set_ibl_texture","texture_id":"C:/arbitrary/map.hdr"}),
        json!({"op":"set_ibl_texture","texture_id":"geometry"}),
        json!({"op":"set_ibl_texture","texture_id":"lut"}),
        json!({"op":"set_ibl_texture","texture_id":"cube"}),
        json!({"op":"set_ibl_texture","texture_id":"array"}),
        json!({"op":"set_background","background":{"mode":"texture","texture_id":"lut","mapping":"planar","intensity":1,"rotation_radians":0}}),
        json!({"op":"set_background","background":{"mode":"color","color":[1,0,0,1.1]}}),
        json!({"op":"set_environment_lighting","ambient":[-0.1,0,0],"intensity":1,"rotation_radians":0}),
        json!({"op":"set_environment_lighting","ambient":[0,0,0],"intensity":1,"rotation_radians":7}),
        json!({"op":"set_tone_mapping","parameters":{"mode":"neutral","exposure":1,"gamma":0,"contrast":1,"saturation":1}}),
        json!({"op":"set_bloom","parameters":{"enabled":true,"strength":0.3,"radius":2}}),
        json!({"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"taa","feedback_weight":1.1,"sharpen_intensity":0.2}}),
        json!({"op":"set_camera_aa","node":{"type":"id","id":"missing"},"anti_aliasing":{"mode":"none"}}),
    ] {
        let result = prepare_builtin(
            &session,
            request(
                &session,
                json!([
                    {"op":"set_bloom","parameters":{"enabled":true,"strength":0.5,"radius":0.2}},
                    bad,
                ]),
            ),
        );
        assert!(result.is_err());
        assert_eq!(session.document, original);
        assert_eq!(session.revision(), revision);
        assert!(!session.can_undo());
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let request = EditRequest {
            base_revision: revision,
            scope: None,
            label: "Invalid numeric setting".into(),
            operations: vec![EditOperation::SetEnvironmentLighting {
                ambient: [0.0; 3],
                intensity: invalid,
                rotation_radians: 0.0,
            }],
        };
        assert!(prepare_builtin(&session, request).is_err());
        assert_eq!(session.document, original);
    }
}

#[test]
fn color_preserves_inactive_intensity_but_gradient_resets_previous_texture_gain() {
    let mut session = session();
    session.document.settings.environment.texture = Some("map".into());
    session.document.settings.background = BackgroundDocument::Texture {
        texture: "map".into(),
        mapping: BackgroundMappingDocument::Equirectangular,
        intensity: 2.5,
        rotation: 0.8,
    };
    session.document.settings.background_uniforms.intensity = 2.5;
    session.document.settings.background_uniforms.rotation = 0.8;
    let original = session.document.clone();
    let prepared = prepare_builtin(
        &session,
        request(
            &session,
            json!([
                {"op":"set_background","background":{"mode":"color","color":[0.2,0.3,0.4,1]}}
            ]),
        ),
    )
    .unwrap();
    assert_eq!(
        prepared.document.settings.background_uniforms.color_top,
        [0.2, 0.3, 0.4, 1.0]
    );
    assert_eq!(
        prepared.document.settings.environment,
        original.settings.environment
    );
    assert_eq!(
        prepared.document.settings.background_uniforms.color_bottom,
        original.settings.background_uniforms.color_bottom
    );
    assert_eq!(
        prepared.document.settings.background_uniforms.intensity,
        2.5
    );
    assert_eq!(prepared.document.settings.background_uniforms.rotation, 0.8);
    let prepared = prepare_builtin(&session, request(&session, json!([
        {"op":"set_background","background":{"mode":"gradient","top":[0.6,0.7,0.8,1],"bottom":[0.1,0.2,0.3,1]}}
    ]))).unwrap();
    assert_eq!(
        prepared.document.settings.background_uniforms.color_top,
        [0.6, 0.7, 0.8, 1.0]
    );
    assert_eq!(
        prepared.document.settings.background_uniforms.color_bottom,
        [0.1, 0.2, 0.3, 1.0]
    );
    assert_eq!(
        prepared.document.settings.background_uniforms.intensity,
        1.0
    );
    assert_eq!(prepared.document.settings.background_uniforms.rotation, 0.8);
    assert_eq!(
        prepared.document.settings.environment,
        original.settings.environment
    );
    assert_eq!(session.document, original);
}

#[test]
fn procedural_sky_is_not_silently_replaced_and_clearing_keeps_lighting_policy() {
    let mut session = session();
    let mut scene = Scene::new();
    scene
        .background
        .set_mode(BackgroundMode::Procedural(ProceduralSkyParams::default()));
    session.document.settings.background =
        SceneSettingsDocument::capture(&scene, |_| unreachable!())
            .unwrap()
            .background;
    session.document.settings.environment.texture = Some("map".into());
    let original = session.document.clone();
    for operation in [
        json!({"op":"set_ibl_texture","texture_id":"map"}),
        json!({"op":"set_background","background":{"mode":"color","color":[0,0,0,1]}}),
    ] {
        let error = prepare_builtin(&session, request(&session, json!([operation]))).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Disable procedural sky in the editor first")
        );
        assert_eq!(session.document, original);
    }
    let prepared = prepare_builtin(
        &session,
        request(
            &session,
            json!([
                {"op":"set_ibl_texture","texture_id":null}
            ]),
        ),
    )
    .unwrap();
    assert!(prepared.document.settings.environment.texture.is_none());
    assert_eq!(
        prepared.document.settings.background,
        original.settings.background
    );
    assert_eq!(
        prepared.document.settings.environment.intensity,
        original.settings.environment.intensity
    );
    assert_eq!(
        prepared.document.settings.environment.ambient,
        original.settings.environment.ambient
    );
    let page = query(&original, &query_kind(QueryKind::SceneSettings)).unwrap();
    let wire = serde_json::to_value(page).unwrap();
    assert_eq!(
        wire["items"][0]["settings"]["effective_ibl_source"],
        "procedural_sky"
    );
    assert_eq!(
        wire["items"][0]["settings"]["environment"]["texture"],
        "map"
    );
}

#[test]
fn queries_expose_existing_texture_uses_and_effective_settings_without_dense_data() {
    let mut session = session();
    session.document.assets.insert(
        "cube".into(),
        native_texture(wgpu::TextureViewDimension::Cube),
    );
    session.document.assets.insert(
        "hdr".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "private/project/maps/studio.hdr".into(),
        }),
    );
    let request = QueryRequest {
        limit: 2,
        ..query_kind(QueryKind::Textures)
    };
    let first = query(&session.document, &request).unwrap();
    assert_eq!(first.total_matches, 4);
    assert_eq!(first.items.len(), 2);
    let second = query(
        &session.document,
        &QueryRequest {
            after_id: first.next_after_id.clone(),
            ..request
        },
    )
    .unwrap();
    assert_eq!(second.items.len(), 2);
    assert!(second.next_after_id.is_none());
    assert!(first.items[1].id() < second.items[0].id());
    let wire = serde_json::to_value(first).unwrap();
    assert_eq!(wire["items"][0]["dimension"], "cube");
    assert_eq!(wire["items"][0]["allowed_uses"], json!([]));
    assert_eq!(wire["items"][1]["name"], "studio.hdr");
    assert_eq!(
        wire["items"][1]["allowed_uses"],
        json!([
            "ibl",
            "background_equirectangular",
            "background_planar",
            "material_texture_slot"
        ])
    );
    assert_eq!(wire["items"][1]["color_space"], "linear");
    assert!(!wire.to_string().contains("private/"));
    assert!(!wire.to_string().contains("uri"));
    let settings = query(&session.document, &query_kind(QueryKind::SceneSettings)).unwrap();
    assert_eq!(settings.total_matches, 1);
    assert_eq!(settings.items[0].id(), "scene-settings");
    let wire = serde_json::to_value(settings).unwrap();
    let settings = &wire["items"][0]["settings"];
    assert_eq!(
        settings["background"]["uniforms"],
        serde_json::to_value(&session.document.settings.background_uniforms).unwrap()
    );
    assert_eq!(settings["active_camera"], "camera");
    assert_eq!(
        settings["active_camera_aa"],
        serde_json::to_value(
            &session.document.nodes[0]
                .camera
                .as_ref()
                .unwrap()
                .anti_aliasing
        )
        .unwrap()
    );
    assert!(settings.get("samples").is_none());
    assert!(settings["screen_space"].get("samples").is_none());
    assert!(settings["screen_space"].get("ray_params").is_none());
    assert!(!wire.to_string().contains("private/"));
    assert!(
        query(
            &session.document,
            &QueryRequest {
                ids: vec!["missing".into()],
                ..query_kind(QueryKind::SceneSettings)
            }
        )
        .unwrap()
        .items
        .is_empty()
    );
}

#[test]
fn color_query_distinguishes_hardware_clear_from_shader_uniforms_without_mutation() {
    let mut session = session();
    session.document.settings.background = BackgroundDocument::Color {
        color: [0.1, 0.2, 0.3, 1.0],
    };
    session.document.settings.background_uniforms.color_top = [0.6, 0.7, 0.8, 0.9];
    let original = session.document.clone();
    let page = query(&session.document, &query_kind(QueryKind::SceneSettings)).unwrap();
    let wire = serde_json::to_value(page).unwrap();
    let background = &wire["items"][0]["settings"]["background"];
    assert_eq!(background["mode"], "color");
    assert_eq!(
        background["clear_color"],
        json!([0.1_f32, 0.2_f32, 0.3_f32, 1.0_f32])
    );
    assert_eq!(
        background["uniforms"]["color_top"],
        serde_json::to_value(original.settings.background_uniforms.color_top).unwrap()
    );
    assert_eq!(session.document, original);
    assert!(!session.can_undo());

    session.document.settings.background = BackgroundDocument::Gradient {
        top: [0.1, 0.2, 0.3, 1.0],
        bottom: [0.0, 0.0, 0.0, 1.0],
    };
    let page = query(&session.document, &query_kind(QueryKind::SceneSettings)).unwrap();
    assert!(
        serde_json::to_value(page).unwrap()["items"][0]["settings"]["background"]["clear_color"]
            .is_null()
    );
}

#[test]
fn all_aa_modes_preserve_the_lens_and_unsafe_msaa_counts_are_rejected() {
    let session = session();
    for aa in [
        json!({"mode":"none"}),
        json!({"mode":"fxaa","quality":"medium"}),
        json!({"mode":"msaa","samples":4}),
        json!({"mode":"msaa_fxaa","samples":1,"quality":"high"}),
        json!({"mode":"taa","feedback_weight":0.9,"sharpen_intensity":0.2}),
        json!({"mode":"taa_fxaa","feedback_weight":0.8,"sharpen_intensity":0.3,"quality":"low"}),
    ] {
        let prepared = prepare_builtin(
            &session,
            request(
                &session,
                json!([
                    {"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":aa}
                ]),
            ),
        )
        .unwrap();
        let mut expected = session.document.clone();
        expected.nodes[0].camera.as_mut().unwrap().anti_aliasing =
            serde_json::from_value(aa).unwrap();
        assert_eq!(prepared.document, expected);
    }
    for samples in [0, 2, 3, 8, 16, 32] {
        assert!(prepare_builtin(&session, request(&session, json!([
            {"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"msaa","samples":samples}}
        ]))).is_err());
    }
    let mut legacy = session;
    legacy.document.nodes[0]
        .camera
        .as_mut()
        .unwrap()
        .anti_aliasing = AntiAliasingDocument::Msaa { samples: 8 };
    let prepared = prepare_builtin(
        &legacy,
        request(
            &legacy,
            json!([
                {"op":"set_bloom","parameters":{"enabled":true,"strength":0.1,"radius":0.2}}
            ]),
        ),
    )
    .unwrap();
    assert_eq!(prepared.document.nodes, legacy.document.nodes);
}

#[test]
fn appearance_wire_contract_requires_explicit_clear_and_rejects_extra_fields() {
    for wire in [
        json!({"op":"set_ibl_texture"}),
        json!({"op":"set_ibl_texture","texture_id":"map","uri":"new.hdr"}),
        json!({"op":"set_bloom","parameters":{"enabled":true,"strength":1,"radius":0.4,"max_mip_levels":4}}),
        json!({"op":"set_background","background":{"mode":"texture","texture_id":"map","mapping":"cube_array","intensity":1,"rotation_radians":0}}),
        json!({"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"none","samples":4}}),
        json!({"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"none","quality":"high"}}),
        json!({"op":"set_camera_aa","node":{"type":"id","id":"camera"},"anti_aliasing":{"mode":"fxaa","quality":"high","samples":4}}),
    ] {
        assert!(
            serde_json::from_value::<EditOperation>(wire.clone()).is_err(),
            "authoring wire unexpectedly accepted: {wire}"
        );
    }
    assert!(matches!(
        serde_json::from_value::<EditOperation>(json!({"op":"set_ibl_texture","texture_id":null}))
            .unwrap(),
        EditOperation::SetIblTexture { texture_id: None }
    ));
    for kind in ["scene_settings", "textures"] {
        assert!(serde_json::from_value::<QueryRequest>(json!({"kind":kind})).is_ok());
    }
}
