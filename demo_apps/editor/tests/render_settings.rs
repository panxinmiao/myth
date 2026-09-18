//! Render-authoring operations must preserve unrelated fields and must not
//! normalize a document simply because an Inspector was opened.
#![allow(clippy::float_cmp)] // These tests require exact authoring-state equality.

use std::collections::BTreeMap;

use egui::{Event, PointerButton, Pos2, Rect, Vec2};
use myth::scene::{Camera, Light, Scene};
use myth_editor::ui::render_settings;
use myth_editor::ui::render_settings::EnvironmentImportTarget;
use myth_scene_io::{
    AntiAliasingDocument, AssetDocument, BackgroundDocument, CameraDocument, FxaaQualityDocument,
    LightDocument, SceneSettingsDocument, SsgiQualityDocument, SsrQualityDocument, TextureDocument,
};

fn sky_settings() -> SceneSettingsDocument {
    let mut scene = Scene::new();
    scene
        .background
        .set_mode(myth::scene::BackgroundMode::Procedural(
            myth::scene::ProceduralSkyParams::default(),
        ));
    SceneSettingsDocument::capture(&scene, |_| unreachable!()).unwrap()
}

#[test]
fn offered_msaa_counts_are_guaranteed_for_editor_color_and_depth_attachments() {
    for format in [
        myth::renderer::HDR_TEXTURE_FORMAT,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        let guaranteed = format.guaranteed_format_features(wgpu::Features::empty());
        for &samples in render_settings::EDITOR_MSAA_SAMPLES {
            assert!(
                guaranteed.flags.sample_count_supported(samples),
                "{format:?} does not guarantee {samples} samples"
            );
        }
    }
    for extra in [2, 8, 16] {
        assert!(!render_settings::EDITOR_MSAA_SAMPLES.contains(&extra));
    }
}

#[test]
fn viewing_msaa_preserves_an_existing_adapter_specific_count() {
    let context = egui::Context::default();
    let mut camera =
        CameraDocument::from_runtime(&Camera::new_perspective(45.0, 1.5, 0.1)).unwrap();
    camera.anti_aliasing = AntiAliasingDocument::MsaaFxaa {
        samples: 8,
        quality: FxaaQualityDocument::High,
    };
    let original = camera.clone();
    for frame in 0..3 {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(450.0, 600.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            },
            |ui| {
                assert!(!render_settings::draw_camera_aa(ui, &mut camera));
            },
        );
    }
    assert_eq!(camera, original);
}

#[test]
fn environment_assignment_has_explicit_scope_and_atomic_sky_conflicts() {
    let mut original = SceneSettingsDocument::default();
    original.environment.ambient = [0.2, 0.22, 0.28];
    original.environment.texture = Some("old-ibl".into());
    original.environment.intensity = 2.25;
    original.environment.rotation = 0.31;
    original.background_uniforms.intensity = 0.42;
    original.background_uniforms.rotation = -0.75;

    let mut ibl = original.clone();
    render_settings::apply_environment_texture(&mut ibl, "new-hdr", EnvironmentImportTarget::Ibl)
        .unwrap();
    assert_eq!(ibl.environment.texture.as_deref(), Some("new-hdr"));
    assert_eq!(ibl.background, original.background);
    let mut expected = original.clone();
    expected.environment.texture = Some("new-hdr".into());
    assert_eq!(ibl, expected);

    let mut background = original.clone();
    render_settings::apply_environment_texture(
        &mut background,
        "new-hdr",
        EnvironmentImportTarget::Background,
    )
    .unwrap();
    assert_eq!(background.environment, original.environment);
    assert!(
        matches!(background.background, BackgroundDocument::Texture { ref texture, rotation, intensity, .. }
        if texture == "new-hdr" && rotation.to_bits() == (-0.75_f32).to_bits() && intensity.to_bits() == 0.42_f32.to_bits())
    );
    assert_eq!(background.background_uniforms, original.background_uniforms);

    let mut sky = sky_settings();
    sky.environment.clone_from(&original.environment);
    let before = sky.clone();
    for target in [
        EnvironmentImportTarget::Ibl,
        EnvironmentImportTarget::Background,
    ] {
        assert!(render_settings::apply_environment_texture(&mut sky, "new-hdr", target).is_err());
        assert_eq!(
            sky, before,
            "an ineffective single-target assignment is atomic"
        );
    }
    render_settings::apply_environment_texture(&mut sky, "new-hdr", EnvironmentImportTarget::Both)
        .unwrap();
    assert!(
        matches!(sky.background, BackgroundDocument::Texture { ref texture, .. } if texture == "new-hdr")
    );
    assert_eq!(sky.environment.texture.as_deref(), Some("new-hdr"));
    assert_eq!(sky.environment.ambient, before.environment.ambient);
    assert_eq!(
        sky.environment.intensity.to_bits(),
        before.environment.intensity.to_bits()
    );
    assert_eq!(
        sky.environment.rotation.to_bits(),
        before.environment.rotation.to_bits()
    );
    let before_invalid = sky.clone();
    assert!(
        render_settings::apply_environment_texture(&mut sky, " ", EnvironmentImportTarget::Both)
            .is_err()
    );
    assert_eq!(sky, before_invalid);
}

#[test]
fn ambient_and_ibl_disable_independently_without_losing_sources() {
    let mut settings = sky_settings();
    settings.environment.ambient = [0.2, 0.22, 0.28];
    settings.environment.texture = Some("dormant-hdr".into());
    settings.environment.intensity = 2.5;
    let original = settings.clone();
    render_settings::clear_ambient(&mut settings);
    assert_eq!(settings.environment.ambient, [0.0; 3]);
    let mut expected = original.clone();
    expected.environment.ambient = [0.0; 3];
    assert_eq!(settings, expected);

    settings.clone_from(&original);
    render_settings::disable_ibl(&mut settings);
    expected = original;
    expected.environment.intensity = 0.0;
    assert_eq!(settings, expected);
}

#[test]
fn changing_quality_applies_a_real_preset_and_preserves_enable_state() {
    let mut settings = SceneSettingsDocument::default();
    settings.ssgi.enabled = true;
    settings.ssgi.quality = SsgiQualityDocument::Custom;
    settings.ssgi.max_steps = 57;
    settings.ssgi.ray_params[2] = 9.0;
    settings.ssr.enabled = true;
    settings.ssr.quality = SsrQualityDocument::Custom;
    settings.ssr.max_steps = 77;
    settings.ssr.ray_params[2] = 12.0;
    let before = settings.clone();
    render_settings::set_ssgi_quality(&mut settings.ssgi, SsgiQualityDocument::Custom);
    render_settings::set_ssr_quality(&mut settings.ssr, SsrQualityDocument::Custom);
    assert_eq!(settings, before, "Custom does not replace authored values");
    render_settings::set_ssgi_quality(&mut settings.ssgi, SsgiQualityDocument::Low);
    render_settings::set_ssr_quality(&mut settings.ssr, SsrQualityDocument::Low);
    let mut runtime = Scene::new();
    runtime
        .ssgi
        .set_quality(myth::resources::ssgi::SsgiQuality::Low);
    runtime.ssgi.set_enabled(true);
    runtime
        .ssr
        .set_quality(myth::resources::ssr::SsrQuality::Low);
    runtime.ssr.set_enabled(true);
    let captured = SceneSettingsDocument::capture(&runtime, |_| unreachable!()).unwrap();
    assert_eq!(settings.ssgi, captured.ssgi);
    assert_eq!(settings.ssr, captured.ssr);
    settings.ssgi.clone_from(&before.ssgi);
    settings.ssr.clone_from(&before.ssr);
    assert_eq!(
        settings, before,
        "other postprocess and environment state is untouched"
    );
}

#[test]
fn sample_count_change_regenerates_active_kernel_and_preserves_inactive_values() {
    let mut ssao = SceneSettingsDocument::default().ssao;
    for (index, sample) in ssao.samples.iter_mut().enumerate() {
        *sample = [index as f32 * 0.001, 0.25, 0.75, 0.0];
    }
    let before = ssao.clone();
    render_settings::set_ssao_samples(&mut ssao, before.sample_count);
    assert_eq!(ssao, before);
    render_settings::set_ssao_samples(&mut ssao, 16);
    assert_eq!(ssao.sample_count, 16);
    assert_eq!(&ssao.samples[16..], &before.samples[16..]);
    assert_ne!(&ssao.samples[..16], &before.samples[..16]);
    assert!(
        ssao.samples[..16]
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert_eq!(ssao.radius.to_bits(), before.radius.to_bits());
    assert_eq!(ssao.bias.to_bits(), before.bias.to_bits());
    assert_eq!(ssao.intensity.to_bits(), before.intensity.to_bits());
}

#[test]
fn expanded_inspectors_never_clamp_or_normalize_unedited_authored_data() {
    let context = egui::Context::default();
    context.memory_mut(|memory| memory.set_everything_is_visible(true));
    let mut settings = sky_settings();
    settings.environment.ambient = [2.7, 0.18, 5.4];
    settings.environment.intensity = -2.0;
    settings.environment.rotation = 1234.5;
    settings.environment.base_cube_size = 300;
    settings.environment.pmrem_size = 123;
    settings.background_uniforms.intensity = -1.0;
    settings.tone_mapping.gamma = -0.35;
    settings.tone_mapping.contrast = 50.0;
    settings.tone_mapping.vignette_color = [4.0, 5.0, 6.0];
    settings.ssgi.quality = SsgiQualityDocument::Custom;
    settings.ssgi.checkerboard_enabled = 7;
    settings.ssgi.atrous_passes = 12;
    settings.ssr.quality = SsrQualityDocument::Custom;
    settings.ssr.spatial_filter_enabled = 9;
    settings.ssr.spatial_radius = 14;
    settings.ssao.samples[47] = [0.12, 0.34, 0.56, 0.78];
    let mut light =
        LightDocument::from_runtime(&Light::new_spot(glam::Vec3::ONE, 1.0, 10.0, 0.3, 0.5))
            .unwrap();
    light.flags = 0xCAFE;
    let shadow = light.shadow.as_mut().unwrap();
    shadow.filter = myth_scene_io::ShadowFilterDocument::Pcss;
    shadow.map_size = 1234;
    shadow.blocker_samples = 90;
    shadow.normal_bias = -0.35;
    let mut camera =
        CameraDocument::from_runtime(&Camera::new_perspective(45.0, 1.5, 0.1)).unwrap();
    camera.anti_aliasing = AntiAliasingDocument::TaaFxaa {
        feedback_weight: 0.76543,
        sharpen_intensity: 0.12345,
        quality: FxaaQualityDocument::High,
    };
    let original = (settings.clone(), light.clone(), camera.clone());
    let assets = BTreeMap::from([(
        "texture-hdr".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "studio.hdr".into(),
        }),
    )]);
    settings.validate().unwrap();
    light.validate().unwrap();
    camera.validate().unwrap();
    for frame in 0..8 {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1800.0, 8000.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            },
            |ui| {
                ui.columns(3, |columns| {
                    let out =
                        render_settings::draw_environment(&mut columns[0], &mut settings, &assets);
                    assert!(
                        !out.changed,
                        "idle environment changes: {:?}",
                        changed_fields(&original.0, &settings)
                    );
                    assert!(out.actions.is_empty());
                    assert!(
                        !render_settings::draw_light(&mut columns[1], &mut light),
                        "idle light changes: {:?}",
                        changed_fields(&original.1, &light)
                    );
                    assert!(
                        !render_settings::draw_camera_aa(&mut columns[1], &mut camera),
                        "idle camera changes: {:?}",
                        changed_fields(&original.2, &camera)
                    );
                    assert!(
                        !render_settings::draw_postprocess(&mut columns[2], &mut settings, &assets),
                        "idle postprocess changes: {:?}",
                        changed_fields(&original.0, &settings)
                    );
                });
            },
        );
        assert_eq!(
            (&settings, &light, &camera),
            (&original.0, &original.1, &original.2)
        );
    }
}

#[test]
fn clear_ambient_button_emits_one_actual_document_change() {
    let context = egui::Context::default();
    let mut settings = SceneSettingsDocument::default();
    settings.environment.ambient = [0.2, 0.22, 0.28];
    settings.environment.texture = Some("studio".into());
    let original = settings.clone();
    let assets = BTreeMap::from([(
        "studio".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "studio.hdr".into(),
        }),
    )]);
    let mut shape_output = None;
    for frame in 0..3 {
        shape_output = Some(context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(420.0, 1200.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            },
            |ui| {
                assert!(!render_settings::draw_environment(ui, &mut settings, &assets).changed);
            },
        ));
    }
    let mut position = None;
    for shape in &shape_output.unwrap().shapes {
        find_text(&shape.shape, "Clear ambient", &mut position);
    }
    let position = position.expect("visible Clear ambient control");
    let mut edits = 0;
    for (frame, pressed) in [(3, true), (4, false)] {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(420.0, 1200.0))),
                time: Some(f64::from(frame) / 60.0),
                events: vec![
                    Event::PointerMoved(position),
                    Event::PointerButton {
                        pos: position,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let output = render_settings::draw_environment(ui, &mut settings, &assets);
                edits += usize::from(output.changed);
                assert!(output.actions.is_empty());
            },
        );
    }
    assert_eq!(edits, 1);
    let mut expected = original;
    expected.environment.ambient = [0.0; 3];
    assert_eq!(settings, expected);
}

#[test]
fn choose_environment_opens_library_without_mutating_legacy_binding_or_listing_model_textures() {
    let context = egui::Context::default();
    let mut settings = SceneSettingsDocument::default();
    settings.environment.texture = Some("legacy".into());
    let original = settings.clone();
    let assets = BTreeMap::from([
        (
            "legacy".into(),
            AssetDocument::Texture(TextureDocument::Image {
                uri: "legacy-studio.png".into(),
                color_space: myth_scene_io::TextureColorSpace::Linear,
                mipmaps: true,
            }),
        ),
        (
            "embedded".into(),
            AssetDocument::Texture(TextureDocument::Gltf {
                uri: "model-skin.glb".into(),
                node_index: 0,
                slot: "base_color".into(),
            }),
        ),
    ]);
    let mut position = None;
    for frame in 0..3 {
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(650.0, 1600.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            },
            |ui| {
                let output = render_settings::draw_environment(ui, &mut settings, &assets);
                assert!(!output.changed);
                assert!(output.actions.is_empty());
            },
        );
        let mut dependency = None;
        let mut legacy = None;
        for shape in &output.shapes {
            find_text(
                &shape.shape,
                "Choose for IBL + background...",
                &mut position,
            );
            find_text(&shape.shape, "model-skin.glb", &mut dependency);
            find_text(&shape.shape, "legacy-studio.png", &mut legacy);
        }
        assert!(
            dependency.is_none(),
            "model textures are not environment choices"
        );
        assert!(legacy.is_some(), "current legacy binding is visible");
    }
    let position = position.expect("choose environment action");
    let mut actions = Vec::new();
    for (frame, pressed) in [(3, true), (4, false)] {
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(650.0, 1600.0))),
                time: Some(f64::from(frame) / 60.0),
                events: vec![
                    Event::PointerMoved(position),
                    Event::PointerButton {
                        pos: position,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let output = render_settings::draw_environment(ui, &mut settings, &assets);
                assert!(!output.changed);
                actions.extend(output.actions);
            },
        );
    }
    assert_eq!(
        actions,
        [render_settings::EnvironmentAction::Choose(
            EnvironmentImportTarget::Both
        )]
    );
    assert_eq!(
        settings, original,
        "opening the selector never changes the scene"
    );
}

#[test]
fn color_popup_keeps_edits_open_and_requires_apply_or_cancel() {
    let mut ui = ColorHarness::default();
    let mut light = LightDocument::from_runtime(&Light::new_directional(
        glam::Vec3::new(2.7, 0.18, 5.4),
        1.0,
    ))
    .unwrap();
    let original = light.clone();
    for _ in 0..3 {
        assert!(!ui.frame(&mut light, Vec::new()));
    }
    assert!(!ui.click(&mut light, "Edit color"));
    for _ in 0..3 {
        assert!(!ui.frame(&mut light, Vec::new()));
    }
    assert_eq!(
        light, original,
        "opening an HDR picker never changes its author value"
    );
    assert!(!ui.click(&mut light, "Black"));
    assert!(!ui.frame(&mut light, Vec::new()));
    ui.text_position("Apply color");
    assert_eq!(light, original, "preset selection remains a draft");
    assert!(!ui.click(&mut light, "Cancel"));
    assert_eq!(light, original);

    assert!(!ui.click(&mut light, "Edit color"));
    assert!(!ui.click(&mut light, "White"));
    assert!(ui.click(&mut light, "Apply color"));
    let mut white = original.clone();
    white.color = [1.0; 3];
    assert_eq!(light, white);

    assert!(!ui.click(&mut light, "Edit color"));
    assert!(!ui.click(&mut light, "Black"));
    assert!(!ui.pointer_click(&mut light, Pos2::new(420.0, 1190.0)));
    assert_eq!(light, white);
    assert!(!ui.click(&mut light, "Edit color"));
    assert!(!ui.click(&mut light, "Apply color"));
    assert_eq!(
        light, white,
        "reopening discards a draft abandoned by clicking outside"
    );
}

#[derive(Default)]
struct ColorHarness {
    context: egui::Context,
    frame: u32,
    shapes: Vec<egui::epaint::ClippedShape>,
}

impl ColorHarness {
    fn frame(&mut self, light: &mut LightDocument, events: Vec<Event>) -> bool {
        let before = light.clone();
        let mut first = None;
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(450.0, 1200.0))),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |ui| {
                let mut candidate = before.clone();
                let changed = render_settings::draw_light(ui, &mut candidate);
                if first.is_none() {
                    first = Some((candidate, changed));
                }
            },
        );
        let (candidate, changed) = first.unwrap();
        *light = candidate;
        self.shapes = output.shapes;
        self.frame += 1;
        changed
    }

    fn text_position(&self, needle: &str) -> Pos2 {
        let mut position = None;
        for clipped in &self.shapes {
            let mut found = None;
            find_text(&clipped.shape, needle, &mut found);
            if let Some(found) = found
                && clipped.clip_rect.contains(found)
            {
                position = Some(found);
            }
        }
        position.unwrap_or_else(|| panic!("visible UI text not found: {needle}"))
    }

    fn click(&mut self, light: &mut LightDocument, needle: &str) -> bool {
        let position = self.text_position(needle);
        self.pointer_click(light, position)
    }

    fn pointer_click(&mut self, light: &mut LightDocument, position: Pos2) -> bool {
        let mut changed = false;
        for pressed in [true, false] {
            changed |= self.frame(
                light,
                vec![
                    Event::PointerMoved(position),
                    Event::PointerButton {
                        pos: position,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
        }
        changed |= self.frame(light, Vec::new());
        changed
    }
}

#[test]
fn background_inspection_preserves_independently_authored_uniforms() {
    let assets = BTreeMap::from([(
        "studio".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "studio.hdr".into(),
        }),
    )]);
    for background in [
        BackgroundDocument::Color {
            color: [0.15, 0.25, 0.35, 0.45],
        },
        BackgroundDocument::Gradient {
            top: [0.1, 0.2, 0.3, 0.4],
            bottom: [0.4, 0.3, 0.2, 0.1],
        },
        BackgroundDocument::Texture {
            texture: "studio".into(),
            rotation: 0.5,
            intensity: 0.6,
            mapping: myth_scene_io::BackgroundMappingDocument::Planar,
        },
    ] {
        let context = egui::Context::default();
        let mut settings = SceneSettingsDocument {
            background,
            ..Default::default()
        };
        settings.background_uniforms.color_top = [0.11, 0.22, 0.33, 0.44];
        settings.background_uniforms.color_bottom = [0.44, 0.33, 0.22, 0.11];
        settings.background_uniforms.rotation = -1.5;
        settings.background_uniforms.intensity = 2.25;
        let original = settings.clone();
        for frame in 0..3 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(450.0, 1600.0))),
                    time: Some(f64::from(frame) / 60.0),
                    ..Default::default()
                },
                |ui| {
                    assert!(!render_settings::draw_environment(ui, &mut settings, &assets).changed);
                },
            );
        }
        assert_eq!(settings, original);
    }
}

#[test]
fn solid_and_gradient_edits_update_rendered_colors_without_touching_other_fields() {
    use render_settings::{BackgroundEdit, apply_background_edit};
    for background in [
        BackgroundDocument::Color { color: [0.1; 4] },
        BackgroundDocument::Gradient {
            top: [0.1; 4],
            bottom: [0.2; 4],
        },
    ] {
        let mut settings = SceneSettingsDocument {
            background,
            ..Default::default()
        };
        settings.background_uniforms.color_top = [0.3; 4];
        settings.background_uniforms.color_bottom = [0.4; 4];
        settings.background_uniforms.rotation = 1.1;
        settings.background_uniforms.intensity = 2.2;
        let before = settings.clone();
        let top = [0.7, 0.6, 0.5, 1.0];
        assert!(apply_background_edit(
            &mut settings,
            BackgroundEdit::TopColor(top)
        ));
        let mut expected = before.clone();
        expected.background_uniforms.color_top = top;
        match &mut expected.background {
            BackgroundDocument::Color { color }
            | BackgroundDocument::Gradient { top: color, .. } => *color = top,
            _ => unreachable!(),
        }
        assert_eq!(settings, expected);
        let mut scene = Scene::new();
        settings.apply(&mut scene, |_| unreachable!()).unwrap();
        assert_eq!(scene.background.uniforms.read().color_top.to_array(), top);
        assert_eq!(
            SceneSettingsDocument::capture(&scene, |_| unreachable!()).unwrap(),
            expected
        );
        assert!(!apply_background_edit(
            &mut settings,
            BackgroundEdit::TopColor(top)
        ));
        if matches!(settings.background, BackgroundDocument::Gradient { .. }) {
            let bottom = [0.5, 0.4, 0.3, 1.0];
            assert!(apply_background_edit(
                &mut settings,
                BackgroundEdit::BottomColor(bottom)
            ));
            expected.background_uniforms.color_bottom = bottom;
            if let BackgroundDocument::Gradient {
                bottom: mode_bottom,
                ..
            } = &mut expected.background
            {
                *mode_bottom = bottom;
            }
            assert_eq!(settings, expected);
            settings.apply(&mut scene, |_| unreachable!()).unwrap();
            assert_eq!(
                scene.background.uniforms.read().color_bottom.to_array(),
                bottom
            );
        } else {
            assert!(!apply_background_edit(
                &mut settings,
                BackgroundEdit::BottomColor([1.0; 4])
            ));
            assert_eq!(settings, expected);
        }
    }
}

#[tokio::test]
async fn texture_edits_update_only_requested_runtime_uniforms() {
    use render_settings::{BackgroundEdit, apply_background_edit};
    let mut document = myth_scene_io::SceneDocument::new();
    document.assets.insert(
        "background-map".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 4,
            squares: 2,
        }),
    );
    document.settings.background = BackgroundDocument::Texture {
        texture: "background-map".into(),
        rotation: 0.25,
        intensity: 4.0,
        mapping: myth_scene_io::BackgroundMappingDocument::Planar,
    };
    document.settings.background_uniforms.rotation = 0.75;
    document.settings.background_uniforms.intensity = 2.0;
    let mut loaded =
        myth_editor::scene::workflow::instantiate_document(&document, std::path::Path::new("."))
            .await
            .unwrap();
    let original = document.clone();
    assert!(apply_background_edit(
        &mut document.settings,
        BackgroundEdit::Intensity(5.0)
    ));
    let mut expected = original.settings.clone();
    expected.background_uniforms.intensity = 5.0;
    if let BackgroundDocument::Texture { intensity, .. } = &mut expected.background {
        *intensity = 5.0;
    }
    assert_eq!(
        document.settings, expected,
        "rotation and colors remain independent"
    );
    myth_editor::scene::runtime_sync::patch(&mut loaded, &original, &document).unwrap();
    assert_eq!(
        loaded.scene.background.uniforms.read().intensity.to_bits(),
        5.0_f32.to_bits()
    );
    assert_eq!(
        loaded.scene.background.uniforms.read().rotation.to_bits(),
        0.75_f32.to_bits()
    );
    let before_rotation = document.clone();
    assert!(apply_background_edit(
        &mut document.settings,
        BackgroundEdit::Rotation(1.25)
    ));
    expected.background_uniforms.rotation = 1.25;
    if let BackgroundDocument::Texture { rotation, .. } = &mut expected.background {
        *rotation = 1.25;
    }
    assert_eq!(document.settings, expected);
    myth_editor::scene::runtime_sync::patch(&mut loaded, &before_rotation, &document).unwrap();
    assert_eq!(
        loaded.scene.background.uniforms.read().rotation.to_bits(),
        1.25_f32.to_bits()
    );
    assert_eq!(
        loaded.scene.background.uniforms.read().intensity.to_bits(),
        5.0_f32.to_bits()
    );
    assert_eq!(loaded.snapshot().unwrap().settings, expected);
}

#[tokio::test]
async fn settings_light_and_camera_changes_roundtrip_and_undo_without_asset_reload() {
    use myth_editor::scene::runtime_sync;
    use myth_editor::scene::session::EditorSession;
    use myth_editor::scene::workflow;
    let mut session = EditorSession::new(std::path::PathBuf::from(".")).unwrap();
    let before = session.document.clone();
    let mut loaded = workflow::instantiate_document(&before, std::path::Path::new("."))
        .await
        .unwrap();
    let scene_id = loaded.scene.id();
    let materials = loaded.bindings.assets.materials.clone();
    let geometries = loaded.bindings.assets.geometries.clone();
    let mut after = before.clone();
    render_settings::clear_ambient(&mut after.settings);
    after.settings.tone_mapping.exposure = 1.75;
    after.settings.bloom.enabled = true;
    after.settings.bloom.strength = 0.2;
    after.settings.ssao.enabled = true;
    render_settings::set_ssao_samples(&mut after.settings.ssao, 16);
    after.settings.ssgi.enabled = true;
    render_settings::set_ssgi_quality(&mut after.settings.ssgi, SsgiQualityDocument::Low);
    after.settings.ssr.enabled = true;
    render_settings::set_ssr_quality(&mut after.settings.ssr, SsrQualityDocument::Low);
    let light = after
        .nodes
        .iter_mut()
        .find_map(|node| node.light.as_mut())
        .unwrap();
    light.cast_shadows = true;
    let shadow = light.shadow.as_mut().unwrap();
    shadow.filter = myth_scene_io::ShadowFilterDocument::Pcss;
    shadow.map_size = 512;
    shadow.cascade_count = 2;
    shadow.max_shadow_distance = 35.0;
    let camera = after
        .nodes
        .iter_mut()
        .find_map(|node| node.camera.as_mut())
        .unwrap();
    camera.anti_aliasing = AntiAliasingDocument::TaaFxaa {
        feedback_weight: 0.91,
        sharpen_intensity: 0.45,
        quality: FxaaQualityDocument::Medium,
    };
    after.validate().unwrap();
    let json = serde_json::to_string(&after).unwrap();
    let decoded: myth_scene_io::SceneDocument = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, after);
    assert!(
        session
            .apply_document("Lighting and render settings", decoded)
            .unwrap()
    );
    runtime_sync::patch(&mut loaded, &before, &session.document).unwrap();
    assert_eq!(loaded.scene.id(), scene_id);
    assert_eq!(loaded.bindings.assets.materials, materials);
    assert_eq!(loaded.bindings.assets.geometries, geometries);
    let snapshot = loaded.snapshot().unwrap();
    assert_eq!(snapshot.settings, after.settings);
    let runtime_light = snapshot
        .nodes
        .iter()
        .find_map(|node| node.light.as_ref())
        .unwrap();
    assert_eq!(
        runtime_light,
        after
            .nodes
            .iter()
            .find_map(|node| node.light.as_ref())
            .unwrap()
    );
    let runtime_camera = snapshot
        .nodes
        .iter()
        .find_map(|node| node.camera.as_ref())
        .unwrap();
    assert_eq!(
        runtime_camera,
        after
            .nodes
            .iter()
            .find_map(|node| node.camera.as_ref())
            .unwrap()
    );
    assert!(session.undo());
    assert_eq!(session.document, before);
    runtime_sync::patch(&mut loaded, &after, &session.document).unwrap();
    assert_eq!(loaded.snapshot().unwrap().settings, before.settings);
    assert!(session.redo());
    runtime_sync::patch(&mut loaded, &before, &session.document).unwrap();
    assert_eq!(loaded.snapshot().unwrap().settings, after.settings);
    assert_eq!(loaded.scene.id(), scene_id);
    assert_eq!(loaded.bindings.assets.materials, materials);
    assert_eq!(loaded.bindings.assets.geometries, geometries);
}

fn find_text(shape: &egui::Shape, needle: &str, position: &mut Option<Pos2>) {
    match shape {
        egui::Shape::Text(text) if text.galley.job.text == needle => {
            *position = Some(text.pos + text.galley.rect.center().to_vec2());
        }
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                find_text(shape, needle, position);
            }
        }
        _ => {}
    }
}

fn changed_fields<T: serde::Serialize>(before: &T, after: &T) -> Vec<String> {
    fn visit(
        before: &serde_json::Value,
        after: &serde_json::Value,
        path: &str,
        out: &mut Vec<String>,
    ) {
        match (before, after) {
            (serde_json::Value::Object(left), serde_json::Value::Object(right)) => {
                for key in left
                    .keys()
                    .chain(right.keys())
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    visit(
                        left.get(key).unwrap_or(&serde_json::Value::Null),
                        right.get(key).unwrap_or(&serde_json::Value::Null),
                        &format!("{path}.{key}"),
                        out,
                    );
                }
            }
            (serde_json::Value::Array(left), serde_json::Value::Array(right))
                if left.len() == right.len() =>
            {
                for (index, (left, right)) in left.iter().zip(right).enumerate() {
                    visit(left, right, &format!("{path}[{index}]"), out);
                }
            }
            _ if before != after => out.push(format!("{path}: {before} -> {after}")),
            _ => {}
        }
    }
    let mut changes = Vec::new();
    visit(
        &serde_json::to_value(before).unwrap(),
        &serde_json::to_value(after).unwrap(),
        "$",
        &mut changes,
    );
    changes
}
