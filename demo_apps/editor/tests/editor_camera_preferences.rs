//! Navigation preferences persist separately from authored scene cameras.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use egui::{Event, PointerButton, Pos2, Rect, Vec2};
use myth_editor::project::config as project_config;
use myth_editor::project::config::ProjectConfig;
use myth_editor::project::renderer_preferences;
use myth_editor::project::renderer_preferences::RendererPreferences;
use myth_editor::viewport::settings as editor_camera;
use myth_editor::viewport::settings::EditorCameraSettings;
use myth_scene_io::{
    AntiAliasingDocument, CameraDocument, FxaaQualityDocument, NodeDocument, SceneDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-camera-prefs-{}", uuid::Uuid::new_v4()));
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
                .starts_with("myth-editor-camera-prefs-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    let mut node = NodeDocument::new("main-camera");
    node.transform.translation = [18.0, 5.0, 9.0];
    let mut camera =
        CameraDocument::from_runtime(&myth::scene::Camera::new_perspective(25.0, 2.35, 0.4))
            .unwrap();
    camera.anti_aliasing = AntiAliasingDocument::TaaFxaa {
        feedback_weight: 0.81,
        sharpen_intensity: 0.42,
        quality: FxaaQualityDocument::High,
    };
    node.camera = Some(camera);
    document.nodes.push(node);
    document.roots.push("main-camera".into());
    document.active_camera = Some("main-camera".into());
    document
}

#[test]
fn legacy_project_preferences_load_new_camera_and_renderer_defaults() {
    let directory = Directory::new();
    let folder = directory.0.join(".myth-editor");
    std::fs::create_dir(&folder).unwrap();
    let legacy = br#"{"schema_version":1,"auto_recovery":false,"recovery_keep":7}"#;
    let path = folder.join("project.json");
    std::fs::write(&path, legacy).unwrap();
    let loaded = project_config::load_project(&directory.0);
    assert!(loaded.warning.is_none());
    assert!(!loaded.config.auto_recovery);
    assert_eq!(loaded.config.recovery_keep, 7);
    assert_eq!(loaded.config.editor_camera, EditorCameraSettings::default());
    assert_eq!(loaded.config.renderer, RendererPreferences::default());
    assert_eq!(
        std::fs::read(path).unwrap(),
        legacy,
        "reading never rewrites legacy files"
    );
}

#[test]
fn project_save_reopen_retains_overrides_without_modifying_scene_files() {
    let directory = Directory::new();
    let scene_path = directory.0.join("portrait.myth-scene.json");
    let source = scene();
    source.save_to_file(&scene_path).unwrap();
    let scene_bytes = std::fs::read(&scene_path).unwrap();
    let expected = ProjectConfig {
        editor_camera: EditorCameraSettings {
            inherit_scene_aa: false,
            fov_degrees: 63.25,
            near: 0.0125,
            anti_aliasing: AntiAliasingDocument::MsaaFxaa {
                samples: 4,
                quality: FxaaQualityDocument::Low,
            },
        },
        renderer: RendererPreferences {
            anisotropy_clamp: 8,
        },
        ..Default::default()
    };
    project_config::save_project(&directory.0, &expected).unwrap();
    let loaded = project_config::load_project(&directory.0);
    assert!(loaded.warning.is_none());
    assert_eq!(loaded.config, expected);
    assert_eq!(std::fs::read(&scene_path).unwrap(), scene_bytes);
    assert_eq!(SceneDocument::read_from_file(scene_path).unwrap(), source);
    let invalid = ProjectConfig {
        renderer: RendererPreferences {
            anisotropy_clamp: 3,
        },
        ..expected.clone()
    };
    assert!(project_config::save_project(&directory.0, &invalid).is_err());
    assert_eq!(project_config::load_project(&directory.0).config, expected);
}

#[test]
fn inheritance_copies_aa_only_and_fallback_keeps_explicit_navigation_override() {
    let document = scene();
    let original = document.clone();
    let active = document.nodes[0].camera.as_ref().unwrap();
    let mut settings = EditorCameraSettings {
        fov_degrees: 72.5,
        near: 0.07,
        anti_aliasing: AntiAliasingDocument::None,
        ..Default::default()
    };
    let inherited = settings.effective(Some(active));
    assert_eq!(inherited.anti_aliasing, active.anti_aliasing);
    assert_eq!(inherited.fov_radians, 72.5_f32.to_radians());
    assert_eq!(inherited.near, 0.07);
    assert_ne!(inherited.fov_radians, active.fov_radians);
    assert_ne!(inherited.aspect, active.aspect);
    assert_eq!(
        settings.effective(None).anti_aliasing,
        AntiAliasingDocument::None
    );
    settings.inherit_scene_aa = false;
    assert_eq!(
        settings.effective(Some(active)).anti_aliasing,
        AntiAliasingDocument::None
    );
    assert_eq!(document, original);
    for (fov, near) in [
        (f32::NAN, 0.05),
        (180.0, 0.05),
        (45.0, 0.0),
        (45.0, f32::INFINITY),
    ] {
        let invalid = EditorCameraSettings {
            fov_degrees: fov,
            near,
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
    }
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

#[test]
fn expanded_render_preferences_are_idle_until_copying_scene_aa_to_override() {
    let context = egui::Context::default();
    context.memory_mut(|memory| memory.set_everything_is_visible(true));
    let document = scene();
    let original = document.clone();
    let mut settings = EditorCameraSettings {
        fov_degrees: 175.0,
        near: 150.0,
        ..Default::default()
    };
    settings.validate().unwrap();
    let mut renderer = RendererPreferences {
        anisotropy_clamp: 16,
    };
    let baseline = settings.clone();
    let mut position = None;
    for frame in 0..5 {
        let events = if frame < 3 {
            Vec::new()
        } else {
            let pos = position.expect("copy AA button visible");
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: frame == 3,
                    modifiers: egui::Modifiers::NONE,
                },
            ]
        };
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(620.0, 1000.0))),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            },
            |ui| {
                editor_camera::draw(ui, &mut settings, &document);
                renderer_preferences::draw(ui, &mut renderer);
            },
        );
        if frame < 3 {
            assert_eq!(
                settings, baseline,
                "opening preferences cannot clamp authored values"
            );
            assert_eq!(renderer.anisotropy_clamp, 16);
        }
        if frame == 2 {
            for shape in output.shapes {
                find_text(&shape.shape, "Copy AA to editor override", &mut position);
            }
        }
    }
    assert!(!settings.inherit_scene_aa);
    assert_eq!(
        settings.anti_aliasing,
        document.nodes[0].camera.as_ref().unwrap().anti_aliasing
    );
    assert_eq!(settings.fov_degrees, baseline.fov_degrees);
    assert_eq!(settings.near, baseline.near);
    for frame in 5..8 {
        let before = settings.clone();
        let _ = context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(620.0, 1000.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            },
            |ui| {
                editor_camera::draw(ui, &mut settings, &document);
            },
        );
        assert_eq!(settings, before);
    }
    assert_eq!(document, original);
}
