//! Render the actual editor UI and starter scene without creating a window.

use base64::Engine as _;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookDepthRequirement, HookStage};
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};
use myth_scene_io::{
    AssetDocument, BehaviorDocument, CameraDocument, DayNightCycleParams, DayNightCycleState,
    LightKindDocument, LoadedScene, NodeId, SceneDocument, TextureColorSpace, TextureDocument,
    TransformDocument, behavior_json_value,
};

use crate::animation::authoring as animation_authoring;
use crate::animation::authoring::KeyValue;
use crate::animation::editor as animation_editor;
use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewController;
use crate::project::assets as project_assets;
use crate::project::assets::DependencyStatus;
use crate::project::assets::ScanLimits;
use crate::project::panel::ProjectUiState;
use crate::project::panel::ProjectView;
use crate::scene::recovery;
use crate::scene::session::EditorSession;
use crate::scene::workflow;
use crate::ui;
use crate::ui::DockTab;
use crate::ui::InspectorTab;
use crate::ui::UiInput;
use crate::ui::UiState;
use crate::viewport::controller::Viewport;

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;

// Keep the large UI state and its per-frame copies off the smoke driver's stack.
// Separate frames also bound the stack used to construct each boxed value.
#[inline(never)]
fn smoke_ui_state() -> Box<UiState> {
    Box::default()
}

#[inline(never)]
fn clone_smoke_ui_state(state: &UiState) -> Box<UiState> {
    Box::new(state.clone())
}

// Construct scene futures and their large results outside the smoke driver.
// Retain only owning pointers across its many scene transitions.
#[inline(never)]
fn load_smoke_document(document: &SceneDocument, base: &Path) -> myth_scene_io::Result<Box<LoadedScene>> {
    pollster::block_on(Box::pin(workflow::instantiate_document(document, base))).map(Box::new)
}

#[inline(never)]
fn load_smoke_preview(document: &SceneDocument, base: &Path) -> myth_scene_io::Result<Box<LoadedScene>> {
    pollster::block_on(Box::pin(workflow::instantiate_preview(document, base))).map(Box::new)
}

struct MaterialPreviewTextures<'a>(&'a mut Renderer);

impl super::asset_preview::TextureRegistry for MaterialPreviewTextures<'_> {
    fn register_native_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> egui::TextureId {
        self.0.register_native_texture(device, view, filter)
    }

    fn free_native_texture(&mut self, id: egui::TextureId) {
        self.0.free_texture(&id);
    }
}

/// An opt-in GPU smoke test, using the same document, panels and viewport as
/// the desktop application. The first three submitted frames warm up layout,
/// fonts and scene pipelines for each panel configuration before PNG capture.
/// New floating windows receive 24 frames to settle layout and finish fading in.
pub fn run() -> myth::Result<()> {
    let base = std::env::current_dir().expect("editor smoke working directory");
    let mut session = EditorSession::new(base.clone()).expect("valid editor starter scene");
    let selected = session.selected.clone().expect("starter selection");
    let mut document = animation_editor::create_rotation_clip(&session.document, &selected)
        .expect("create smoke animation");
    let action_name = document.animation.players[&selected]
        .actions
        .keys()
        .next()
        .expect("smoke action")
        .clone();
    document = animation_authoring::add_track(
        &document,
        &selected,
        &action_name,
        &selected,
        myth_scene_io::AnimationProperty::Translation,
    )
    .expect("create authored translation track");
    let clip_id = document.animation.players[&selected].actions[&action_name]
        .clip
        .clone();
    document = animation_authoring::upsert_key(
        &document,
        &clip_id,
        1,
        2.0,
        KeyValue::Vector3([-1.2, 1.8, 0.0]),
    )
    .expect("author motion apex");
    document = animation_authoring::upsert_key(
        &document,
        &clip_id,
        1,
        4.0,
        KeyValue::Vector3([-1.2, 0.5, 0.0]),
    )
    .expect("author motion endpoint");
    let sun = document
        .nodes
        .iter()
        .find(|node| {
            node.light
                .as_ref()
                .is_some_and(|light| matches!(light.kind, LightKindDocument::Directional))
        })
        .expect("starter directional light")
        .id
        .clone();
    document.behaviors.push(BehaviorDocument {
        id: "smoke-behavior-1".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "myth.day-night-cycle".into(),
        version: 1,
        params: behavior_json_value(&DayNightCycleParams::default()).expect("day-night parameters"),
        state: Some(
            behavior_json_value(&DayNightCycleState {
                time_of_day: 12.0,
                day_count: 0.0,
            })
            .expect("day-night state"),
        ),
        node_refs: BTreeMap::from([("sun".into(), sun)]),
        asset_refs: BTreeMap::new(),
    });
    session
        .apply_document("Create animated smoke scene", document)
        .expect("smoke document");
    let mut loaded = load_smoke_document(
        &session.document,
        &session.asset_base,
    )
    .expect("instantiate editor starter scene");
    let mut engine = Engine::default();
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;

    let context = egui::Context::default();
    context.set_pixels_per_point(1.0);
    ui::configure_style(&context);
    let mut state = smoke_ui_state();
    state.inspector = InspectorTab::Material;
    let mut controller = PreviewController::default();
    let mut viewport = Viewport::default();
    let mut ui_renderer = Renderer::new(
        engine.renderer.device().expect("headless device"),
        engine
            .renderer
            .surface_format()
            .expect("headless target format"),
        RendererOptions::default(),
    );
    let screen = ScreenDescriptor {
        size_in_pixels: [WIDTH, HEIGHT],
        pixels_per_point: 1.0,
    };
    let screen_rect =
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
    let mut imported_playback = None;
    let mut keyframe_viewport_width = None;
    let mut reimport_review = None;
    let mut cleanup_review = None;
    let mut source_authoring_document = None;
    let mut assistant_capture = None;
    let mut assistant_observed = false;
    let mut animation_sampler = crate::animation::inspection::AnimationInspection::default();
    let mut animation_source = None;
    let mut animation_candidate = None;
    let mut animation_display = None;
    let mut animation_selections = Vec::new();
    let mut animation_images: Vec<Vec<u8>> = Vec::new();
    let mut screenshot_count = 0;
    let mut monitor_renderer = crate::viewport::monitor_render::CameraMonitorRenderer::default();
    let mut monitor_texture = None;
    let mut monitor_generation = 0;
    let mut monitor_frames = 0;
    let mut material_preview = super::asset_preview::material::MaterialDraftPreview::default();
    let mut material_source = None;
    let mut material_main_scene = None;
    let mut material_authoring = None;

    for frame_index in 0..520 {
        let playing = (4..56).contains(&frame_index)
            || (60..112).contains(&frame_index)
            || (392..400).contains(&frame_index);
        if frame_index == 4 {
            loaded = load_smoke_preview(
                &session.document,
                &session.asset_base,
            )
            .expect("instantiate animation preview");
            let action = session.document.animation.players[&selected]
                .actions
                .keys()
                .next()
                .expect("smoke action")
                .clone();
            controller
                .apply(
                    PreviewCommand::Seek {
                        player: selected.clone(),
                        action,
                        time: 1.0,
                    },
                    &mut loaded,
                    &myth::resources::Input::default(),
                )
                .expect("seek real preview animation");
            state.inspector = InspectorTab::Logic;
            state.dock = DockTab::Animation;
        }
        if frame_index == 8 {
            controller
                .apply(
                    PreviewCommand::Resume,
                    &mut loaded,
                    &myth::resources::Input::default(),
                )
                .expect("resume smoke playback");
        }
        if frame_index == 56 {
            assert!(
                (controller.status(&loaded).actions[&selected][&action_name].time - 1.8).abs()
                    < 1.0e-4,
                "live timeline must advance across fractional display times"
            );
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .expect("restore authored smoke scene");
            state.inspector = InspectorTab::Keyframes;
        }
        if frame_index == 60 {
            let (imported_session, preview, checks) =
                start_imported_playback(&session, &base, &mut controller, &mut viewport);
            session = imported_session;
            loaded = preview;
            imported_playback = Some(checks);
            // Clear prior panel selections while retaining the same egui
            // context, renderer, viewport and GPU resource lifecycle.
            state = smoke_ui_state();
            state.dock = DockTab::Animation;
            state.inspector = InspectorTab::Object;
        }
        if frame_index == 108 {
            let (long_name_session, preview, checks) =
                start_long_name_playback(session, &mut controller, &mut viewport);
            session = long_name_session;
            loaded = preview;
            imported_playback = Some(checks);
            state = smoke_ui_state();
            state.dock = DockTab::Animation;
            state.inspector = InspectorTab::Keyframes;
        }
        if frame_index == 112 {
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .expect("restore authored scene for Project panels");
            state = smoke_ui_state();
            state.dock = DockTab::Project;
            state.project = project_smoke_state(&session, &base);
        }
        if frame_index == 116 {
            state.project.view = ProjectView::Dependencies;
        }
        if frame_index == 120 {
            prepare_recovery_smoke(&mut state.project, &base);
        }
        if frame_index == 124 {
            state.project.imports = Arc::new(crate::assets::reimport::imports(&session.document));
            state.project.view = ProjectView::Imports;
        }
        if frame_index == 128 {
            reimport_review = Some(prepare_reimport_smoke(&base));
        }
        if frame_index == 148 {
            reimport_review = None;
            state.project.view = ProjectView::Recovery;
            cleanup_review = Some(
                recovery::plan_delete(
                    &state.project.root,
                    &session
                        .recovery_protected_paths()
                        .expect("protect smoke authoring"),
                    &state.project.recoveries[0],
                )
                .expect("prepare actual cleanup review"),
            );
        }
        if frame_index == 168 {
            cleanup_review = None;
            session = long_timeline_scene(&base);
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .expect("instantiate long-timeline authoring scene");
            state = smoke_ui_state();
            state.dock = DockTab::Animation;
            state.animation_authoring = true;
            state.inspector = InspectorTab::Keyframes;
        }
        if frame_index == 172 {
            state.workbench.timeline.view_start = 80.0;
            state.workbench.timeline.pixels_per_second = 12.0;
        }
        if frame_index == 176 {
            source_authoring_document = Some(session.document.clone());
            state = smoke_ui_state();
            state.inspector = InspectorTab::Logic;
            let settings = myth_project::ProjectRustSettings {
                manifest: "code/Cargo.toml".into(),
                package: "editor_smoke_host".into(),
                bin: "editor_smoke_host".into(),
            };
            let mut project = myth_project::ProjectDocument::new("Behavior authoring smoke");
            project.rust = Some(settings.clone());
            // This session is never saved and no source is generated or built.
            // A unique manifest name allows repeated smoke runs in the same root.
            state.project.catalog.project = Some(
                myth_project::ProjectSession::create(
                    base.join("target/editor-smoke-project").join(format!(
                        "behavior-ui-{}.myth-project.json",
                        uuid::Uuid::new_v4()
                    )),
                    project,
                )
                .expect("prepare source UI smoke project"),
            );
            state.runtime.set_configuration(Some(&settings));
            state.behavior_code.creator_open = true;
            state.behavior_code.spec = crate::behavior::sources::NewBehaviorSpec {
                module: "orbit_camera".into(),
                type_id: "project.orbit_camera".into(),
                display_name: "Orbit camera".into(),
                owner: myth_scene_io::BehaviorOwnerPolicy::Node,
            };
        }
        if frame_index == 200 {
            state.behavior_code.creator_open = false;
            state.behavior_code.viewer_open = true;
            state.behavior_code.source = Some(crate::behavior::code_editor::SourceView {
                path: base.join("target/editor-smoke-project/code/src/behaviors/orbit_camera.rs"),
                title: "Orbit camera · project.orbit_camera".into(),
                unavailable: None,
                text: include_str!("../behavior/templates/node_behavior.rs")
                    .replace("__TYPE_ID__", "\"project.orbit_camera\"")
                    .replace("__DISPLAY_NAME__", "\"Orbit camera\"")
                    .replace("__SOURCE_PATH__", "\"src/behaviors/orbit_camera.rs\"")
                    .into(),
                note: Some(
                    "Source preview fixture. Build / refresh behaviors before adding an instance."
                        .into(),
                ),
            });
        }
        if frame_index == 224 {
            source_authoring_document = None;
            state = smoke_ui_state();
            state.dock = DockTab::Agent;
            crate::agent::ServicePreset::OpenRouter.apply(&mut state.agent.config);
            // Deterministic catalog UI fixture; this never contacts a provider.
            state.agent.models = vec![
                crate::agent::AvailableModel {
                    id: "example/scene-tools".into(),
                    name: "Example scene model".into(),
                    tools: Some(true),
                    vision: Some(true),
                    context_length: Some(65_536),
                },
                crate::agent::AvailableModel {
                    id: "example/text-only".into(),
                    name: "Example model without tools".into(),
                    tools: Some(false),
                    vision: Some(false),
                    context_length: None,
                },
            ];
            state.agent.models_status = "2 models · UI fixture (no provider request)".into();
        }
        if frame_index == 232 {
            state.agent.config.model = "your-configured-model".into();
            // An explicit Send collapses setup; the fixture uses the same UI
            // transition without connecting to a real model service.
            state.agent.running = true;
            let prepared = crate::authoring::prepare_builtin(
                &session,
                crate::authoring::EditRequest {
                    base_revision: session.revision(),
                    scope: None,
                    label: "Add a display sphere and grade the scene".into(),
                    operations: vec![
                        crate::authoring::EditOperation::CreateNode {
                            alias: "display".into(),
                            kind: crate::authoring::NodeKind::Sphere,
                            name: "Display sphere".into(),
                            parent: None,
                        },
                        crate::authoring::EditOperation::SetEnvironmentLighting {
                            ambient: [0.03, 0.04, 0.06],
                            intensity: 0.8,
                            rotation_radians: 0.3,
                        },
                        crate::authoring::EditOperation::SetBackground {
                            background: crate::authoring::BackgroundParameters::Gradient {
                                top: [0.025, 0.05, 0.12, 1.0],
                                bottom: [0.15, 0.18, 0.22, 1.0],
                            },
                        },
                        crate::authoring::EditOperation::SetToneMapping {
                            parameters: crate::authoring::ToneMappingParameters {
                                mode: myth_scene_io::ToneMappingDocumentMode::AcesFilmic,
                                exposure: 1.2,
                                gamma: 1.0,
                                contrast: 1.0,
                                saturation: 1.0,
                            },
                        },
                        crate::authoring::EditOperation::SetBloom {
                            parameters: crate::authoring::BloomParameters {
                                enabled: true,
                                strength: 0.12,
                                radius: 0.6,
                            },
                        },
                    ],
                },
            )
            .expect("prepare a real typed assistant candidate");
            loaded = load_smoke_document(
                &prepared.document,
                &session.asset_base,
            )
            .expect("load assistant candidate");
            session =
                EditorSession::from_document(prepared.document, session.asset_base.clone(), None)
                    .unwrap();
            state.agent.proposal = Some(crate::agent::panel::ProposalUi {
                label: prepared.label,
                summary: prepared
                    .summary
                    .iter()
                    .map(|s| s.description.as_str())
                    .collect::<Vec<_>>()
                    .join("\n"),
                ready: true,
                objects: vec![],
            });
            state.agent.status = "Candidate ready for review".into();
            state.agent.message(
                crate::agent::ConversationRole::User,
                "请给场景添加一个展示球，并设置深蓝渐变背景和柔和 Bloom。".into(),
            );
            state.agent.message(
                crate::agent::ConversationRole::Assistant,
                "展示球已出现在候选预览中。点击 Apply proposal 后保留修改，并可一次撤销。".into(),
            );
        }
        if frame_index == 233 {
            state.agent.running = false;
        }
        if frame_index == 248 {
            // The long-timeline fixture binds the Box and scene camera in one
            // action. Add real camera motion, then retain an untouched candidate.
            let player = session
                .document
                .animation
                .players
                .keys()
                .next()
                .unwrap()
                .clone();
            let (action, binding) = session.document.animation.players[&player]
                .actions
                .iter()
                .next()
                .unwrap();
            let action = action.clone();
            let clip = binding.clip.clone();
            let camera = session.document.active_camera.clone().unwrap();
            let track = binding
                .targets
                .iter()
                .enumerate()
                .find(|(index, target)| {
                    **target == camera
                        && session.document.animation.clips[&clip].tracks[*index].property
                            == myth_scene_io::AnimationProperty::Translation
                })
                .unwrap()
                .0;
            let mut endpoint = session
                .document
                .nodes
                .iter()
                .find(|node| node.id == camera)
                .unwrap()
                .transform
                .translation;
            let midpoint = [endpoint[0] + 1.0, endpoint[1] + 1.5, endpoint[2] + 1.5];
            session.document = animation_authoring::upsert_key(
                &session.document,
                &clip,
                track,
                90.0,
                KeyValue::Vector3(midpoint),
            )
            .unwrap();
            endpoint[0] += 2.0;
            session.document = animation_authoring::upsert_key(
                &session.document,
                &clip,
                track,
                180.0,
                KeyValue::Vector3(endpoint),
            )
            .unwrap();
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .unwrap();
            let isolated = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .unwrap();
            animation_candidate = Some(std::mem::replace(&mut loaded, isolated));
            animation_source = Some(session.document.clone());
            animation_selections
                .push(crate::animation::inspection::ActionSelection { player, action });
            viewport.set_camera_view(crate::viewport::camera::CameraView::ActiveScene);
            state.camera_view = crate::viewport::camera::CameraView::ActiveScene;
        }
        if frame_index == 248 || frame_index == 260 {
            let time = if frame_index == 248 { 90.0 } else { 180.0 };
            let sample = animation_sampler
                .sample(&mut loaded, &animation_selections, time)
                .unwrap();
            assert_eq!(sample.actions[0].effective_time.to_bits(), time.to_bits());
            assert_eq!(session.document, *animation_source.as_ref().unwrap());
            let source = animation_source.as_ref().unwrap();
            let candidate = animation_candidate.as_ref().unwrap();
            for node in &source.nodes {
                let runtime = candidate
                    .scene
                    .node(candidate.node(&node.id).unwrap())
                    .unwrap();
                assert_eq!(
                    runtime.transform.position.to_array().map(f32::to_bits),
                    node.transform.translation.map(f32::to_bits),
                    "animation observations must not alter the runtime installed by Apply"
                );
            }
            let camera = source.active_camera.clone().unwrap();
            let observed =
                crate::animation::inspection::read_nodes(&loaded, std::slice::from_ref(&camera))
                    .unwrap();
            let authored = source.nodes.iter().find(|node| node.id == camera).unwrap();
            assert!(
                (observed[0].local.translation[0]
                    - authored.transform.translation[0]
                    - time / 90.0)
                    .abs()
                    < 1e-4
            );
            animation_display = Some(crate::animation::pose::pose_document(source, &loaded));
            state.agent.animation_inspection = Some(crate::agent::panel::AnimationInspectionUi {
                time_seconds: time,
                action_labels: vec![animation_selections[0].action.clone()],
                loading: false,
            });
            viewport.invalidate_scene_history();
        }
        if frame_index == 272 {
            assert_eq!(session.document, *animation_source.as_ref().unwrap());
            loaded = animation_candidate.take().unwrap();
            animation_display = None;
            state.agent.animation_inspection = None;
            viewport.set_camera_view(crate::viewport::camera::CameraView::Editor);
            state.camera_view = crate::viewport::camera::CameraView::Editor;
            viewport.invalidate_scene_history();
        }
        if frame_index == 280 {
            let shot = crate::previs::document::Shot {
                name: "Camera move · five second take".into(),
                camera: session.document.active_camera.clone().unwrap(),
                actions: animation_selections.clone(),
                ..Default::default()
            };
            crate::previs::document::validate_references(&session.document, &shot)
                .expect("Previs fixture references real scene animation and camera");
            let before = session.document.clone();
            let document = crate::previs::document::write(
                &before,
                &crate::previs::document::PrevisDocument {
                    shots: vec![shot],
                    ..Default::default()
                },
            )
            .unwrap();
            session
                .apply_document("Create smoke Shot", document)
                .unwrap();
            assert_eq!(
                super::editing::install_authoring_runtime(&before, &session.document, &mut loaded),
                super::editing::AuthoringRuntimeInstall::Properties,
            );
            state = smoke_ui_state();
            state.dock = DockTab::Previs;
            state.inspector = InspectorTab::Object;
            state.previs.reconcile(&session.document);
            state.previs.frame = 48;
        }
        if frame_index == 284 {
            // Reuse an actual captured scene image to exercise texture upload,
            // aspect fitting and the floating window without a second GPU host.
            // This fixture intentionally does not claim to render the Shot.
            let pixels = image::load_from_memory(&animation_images[0])
                .expect("existing animation viewport capture")
                .to_rgba8();
            let size = [pixels.width() as usize, pixels.height() as usize];
            state.previs.preview_image = Some(context.load_texture(
                "previs-smoke-preview",
                egui::ColorImage::from_rgba_unmultiplied(size, pixels.as_raw()),
                egui::TextureOptions::LINEAR,
            ));
            state.previs.preview_caption =
                "Preview layout fixture · captured animation viewport".into();
            state.previs.preview_active = true;
        }
        if frame_index == 308 {
            state.previs.preview_active = false;
            state.previs.library.open = true;
            state.dock = DockTab::Assets;
        }
        if frame_index == 332 {
            state = smoke_ui_state();
            state.dock = DockTab::Animation;
            session.selected.clone_from(&session.document.active_camera);
            viewport.set_camera_view(crate::viewport::camera::CameraView::Editor);
            state.camera_path.refresh(
                &session.document,
                session.selected.as_deref(),
                session.revision(),
                loaded.scene.id(),
            );
            let path = state
                .camera_path
                .path
                .as_ref()
                .expect("animated camera path");
            let mut bounds = myth::resources::geometry::BoundingBox {
                min: glam::Vec3::splat(-1.0),
                max: glam::Vec3::splat(1.0),
            };
            for point in &path.points {
                bounds.min = bounds.min.min(point.position);
                bounds.max = bounds.max.max(point.position);
            }
            viewport.frame_bounds(&bounds);
        }
        if frame_index == 340 {
            state = smoke_ui_state();
            state.dock = DockTab::Assets;
            let (root, catalog) = project_library_fixture(&base);
            state.asset_library.open = true;
            state.asset_library.root = Some(root);
            state.asset_library.catalog = Some(Arc::new(catalog));
        }
        if frame_index == 364 {
            state = smoke_ui_state();
            state.project_manager.begin_creation(
                &base.join("target"),
                crate::project::manager::ProjectTemplate::Basic3D,
            );
        }
        if frame_index == 388 {
            session = sequence_smoke_session(&base);
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .expect("load sequence smoke scene");
            viewport = Viewport::default();
            state = smoke_ui_state();
            state.dock = DockTab::Animation;
            state.animation_sequence = true;
            animation_display = None;
        }
        if frame_index == 392 || frame_index == 396 {
            let time = if frame_index == 392 { 2.0 } else { 5.2 };
            loaded
                .scene
                .seek_sequence(time)
                .expect("sample smoke sequence");
            controller = PreviewController::for_sequence(false);
            state.sequence.preview =
                Some(crate::animation::sequence_panel::SequencePreviewStatus {
                    sequence: "smoke-sequence".into(),
                    time,
                    duration: 6.0,
                    playing: false,
                });
        }
        if frame_index == 400 {
            let mut document = session.document.clone();
            let members: Vec<_> = document
                .nodes
                .iter()
                .filter(|node| matches!(node.name.as_deref(), Some("Box" | "Sphere")))
                .map(|node| node.id.clone())
                .collect();
            let mut root = myth_scene_io::NodeDocument::new("smoke-group");
            root.name = Some("Protected set".into());
            root.children.clone_from(&members);
            document.roots.retain(|id| !members.contains(id));
            document.roots.push(root.id.clone());
            document.nodes.push(root);
            crate::scene::node_policy::set_select_as_unit(&mut document, "smoke-group", true)
                .unwrap();
            crate::scene::node_policy::set_locked(&mut document, "smoke-group", true).unwrap();
            session
                .apply_document("Prepare protected group smoke scene", document)
                .unwrap();
            session.selected = members.first().cloned();
            loaded = load_smoke_document(
                &session.document,
                &session.asset_base,
            )
            .unwrap();
            viewport = Viewport::default();
            state = smoke_ui_state();
            state.group_scope = Some("smoke-group".into());
            animation_display = None;
        }
        if frame_index == 408 {
            state = smoke_ui_state();
            state.dock = DockTab::Library;
            state.inspector = InspectorTab::Asset;
            let (root, _) = project_library_fixture(&base);
            let image = myth::resources::Image::new(
                4,
                2,
                1,
                myth::resources::ImageDimension::D2,
                myth::resources::PixelFormat::Rgba8Unorm,
                Some(vec![96; 4 * 2 * 4]),
            );
            let source = root.join("studio.myth-image");
            std::fs::write(
                &source,
                myth::assets::native_image::encode_image(&image).unwrap(),
            )
            .unwrap();
            let mut staged_environment = crate::assets::library::stage_file(
                &root,
                &source,
                crate::assets::library::LibraryKind::Environment,
                crate::assets::library::AssetMetadata {
                    name: "Soft studio environment".into(),
                    collection: "Lighting/Studio".into(),
                    ..Default::default()
                },
                TextureColorSpace::Linear,
            )
            .unwrap();
            staged_environment.entry.facts = pollster::block_on(crate::assets::library::usage::validate_import(
                &staged_environment.entry,
                staged_environment.path(),
            ))
            .unwrap();
            let id = staged_environment.entry.id.clone();
            let catalog = staged_environment.publish().unwrap();
            let local = state
                .asset_library
                .locals
                .register(&root, "Shared studio assets")
                .unwrap();
            state
                .asset_library
                .select_source(crate::assets::library::local::LibrarySource::Local(
                    local.id,
                ));
            state.asset_library.root = Some(root.clone());
            state.asset_library.catalog = Some(Arc::new(catalog));
            state.asset_library.reveal_entry(&id);
            let entry = state.asset_library.selected_entry().unwrap();
            state.asset_workspace.selected = Some(
                state
                    .asset_library
                    .asset_selection(&entry.id, &entry.revision),
            );
        }
        if frame_index == 432 {
            state
                .asset_library
                .choose_environment(crate::ui::render_settings::EnvironmentImportTarget::Both);
            state.inspector = InspectorTab::Environment;
        }
        if frame_index == 456 {
            state.asset_library.begin_import(
                crate::assets::library::LibraryKind::Model,
                TextureColorSpace::Srgb,
                None,
                None,
            );
        }
        if frame_index == 480 {
            let material = session
                .document
                .assets
                .iter()
                .find(|(_, asset)| {
                    matches!(
                        asset,
                        AssetDocument::Material(
                            myth_scene_io::MaterialDocument::Unlit(_)
                                | myth_scene_io::MaterialDocument::Phong(_)
                                | myth_scene_io::MaterialDocument::Physical(_)
                        )
                    )
                })
                .map(|(id, _)| id.clone())
                .expect("smoke scene has a built-in material");
            state = smoke_ui_state();
            state.inspector = InspectorTab::Material;
            state.material_workbench.open_material(material);
            animation_display = None;
            material_main_scene = Some((loaded.scene.id(), loaded.assets.clone()));
            material_authoring = Some(session.document.clone());
        }
        if frame_index >= 480 {
            // Let the real asynchronous debounce/loader progress while the
            // floating workbench settles; do not replace the main LoadedScene.
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let preview = playing.then(|| controller.status(&loaded));
        state.project.reviewing = reimport_review.is_some() || cleanup_review.is_some();
        engine.update(1.0 / 60.0);
        loaded.assets.process_loading_events();
        loaded.scene.update_matrix_world();
        state.runtime_cameras = Some(crate::viewport::camera::camera_ui_snapshot(&loaded));
        state.camera_path.refresh(
            &session.document,
            session.selected.as_deref(),
            session.revision(),
            loaded.scene.id(),
        );
        if state.camera_monitor.rendered_scene != Some(loaded.scene.id()) {
            state.camera_monitor.clear_image();
        }
        let state_before = clone_smoke_ui_state(&state);
        let mut first_pass = None;
        let output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(screen_rect),
                time: Some(f64::from(frame_index) / 60.0),
                predicted_dt: 1.0 / 60.0,
                focused: true,
                ..Default::default()
            },
            |root| {
                let mut next_state = clone_smoke_ui_state(&state_before);
                let output = ui::draw(
                    root,
                    &mut next_state,
                    UiInput {
                        document: animation_display.as_ref().unwrap_or(&session.document),
                        selection: session.selected.as_deref(),
                        path: session.path.as_deref(),
                        dirty: session.is_dirty(),
                        busy: reimport_review.is_some()
                            || cleanup_review.is_some()
                            || state_before.agent.proposal.is_some()
                            || state_before.agent.animation_inspection.is_some(),
                        playing,
                        can_undo: session.can_undo(),
                        can_redo: session.can_redo(),
                        error: None,
                        preview: preview.as_ref(),
                    },
                );
                if let Some(plan) = &reimport_review {
                    assert!(crate::ui::review::reimport_dialog(root.ctx(), plan).is_none());
                }
                if let Some(plan) = &cleanup_review {
                    assert!(crate::ui::review::cleanup_dialog(root.ctx(), plan).is_none());
                }
                if first_pass.is_none() {
                    first_pass = Some((next_state, output));
                }
            },
        );
        let (next_state, ui_output) = first_pass.expect("editor UI produced a pass");
        state = next_state;
        if frame_index >= 480 {
            if state.material_workbench.document != material_source {
                material_source.clone_from(&state.material_workbench.document);
                if let Some(document) = &material_source {
                    material_preview.submit(document.clone(), session.asset_base.clone());
                }
            }
            material_preview.render(
                &engine.renderer,
                &mut state.material_workbench.preview,
                &mut MaterialPreviewTextures(&mut ui_renderer),
            );
            assert!(
                state.material_workbench.error.is_none()
                    && !state.material_workbench.preview.failed,
                "material workbench preview: {:?} {:?}",
                state.material_workbench.error,
                state.material_workbench.preview.status
            );
            let (scene_id, assets) = material_main_scene.as_ref().unwrap();
            assert_eq!(loaded.scene.id(), *scene_id);
            assert!(loaded.assets.same_namespace(assets));
            assert_eq!(Some(&session.document), material_authoring.as_ref());
        }
        assert!(
            ui_output.actions.is_empty(),
            "idle UI must not edit the document"
        );
        assert!(
            state.pending_panels().is_empty(),
            "idle panels must not create unapplied drafts: {state:?}"
        );
        if let Some(original) = &source_authoring_document {
            assert_eq!(
                &session.document, original,
                "source authoring windows must preserve the author document"
            );
            assert!(
                !state.runtime.building && !state.runtime.running,
                "viewing source must not implicitly start a project build or host"
            );
        }
        if (8..56).contains(&frame_index) || (60..112).contains(&frame_index) {
            assert!(
                !controller.status(&loaded).paused,
                "idle timeline must not pause playback"
            );
            controller.advance(&mut loaded, &myth::resources::Input::default(), 1.0 / 60.0);
        }
        if frame_index == 107 {
            imported_playback
                .as_ref()
                .expect("imported playback phase")
                .verify(&session, &loaded, &controller, 48);
        }
        if frame_index == 111 {
            imported_playback
                .as_ref()
                .expect("long-name imported playback phase")
                .verify(&session, &loaded, &controller, 4);
        }
        let final_viewport = ui_output.viewport;
        assert!(
            final_viewport.width() >= 500.0
                && final_viewport.height() >= if frame_index >= 168 { 300.0 } else { 400.0 },
            "editor panels left no usable viewport: {final_viewport:?}"
        );
        if frame_index == 59 {
            keyframe_viewport_width = Some(final_viewport.width());
        }
        if frame_index == 111 {
            let baseline = keyframe_viewport_width.expect("short-name keyframe layout");
            assert!(
                final_viewport.width() >= baseline - 1.0,
                "long clip/action/target names expanded panels: {} vs {baseline}",
                final_viewport.width()
            );
        }
        viewport.set_helper_visibility(
            !playing && state.agent.animation_inspection.is_none(),
            state.viewport_preferences.show_grid,
            state.viewport_preferences.show_bounds,
        );
        viewport.set_scene_helper_visibility(
            state.viewport_preferences.show_cameras,
            state.viewport_preferences.show_lights,
        );
        viewport.set_camera_path(
            state
                .viewport_preferences
                .show_camera_paths
                .then(|| state.camera_path.path.clone())
                .flatten(),
        );
        viewport.set_authoring_context(session.revision(), state.group_scope.as_deref());
        viewport.update(
            &mut loaded,
            if playing {
                None
            } else {
                session.selected.as_deref()
            },
            &session.document,
            &context,
            final_viewport,
            [WIDTH, HEIGHT],
            1.0,
            GizmoMode::Translate,
            GizmoSpace::World,
            false,
        );
        let camera = viewport
            .prepare_render_camera(&engine.renderer)
            .expect("editor navigation camera");
        if [240, 252, 264].contains(&frame_index) {
            assistant_capture = Some(
                engine
                    .renderer
                    .request_frame_readback()
                    .expect("request actual scene frame"),
            );
        }
        let primitives = context.tessellate(output.shapes, output.pixels_per_point);
        let device = engine.renderer.device().expect("headless device");
        let queue = engine.renderer.queue().expect("headless queue");
        for (id, delta) in &output.textures_delta.set {
            ui_renderer.update_texture(device, queue, *id, delta);
        }
        ui_renderer.update_buffers(device, queue, &primitives, &screen);

        let time = engine.frame_time();
        loaded.scene.prepare_render();
        let published = loaded.scene.publish_frame();
        if let Some(size) = state.camera_monitor.requested_size {
            let source_camera = published
                .scene()
                .active_camera
                .and_then(|handle| published.scene().cameras.get(handle))
                .cloned();
            let id = monitor_renderer
                .render(
                    &engine.renderer,
                    &published,
                    &loaded.bindings,
                    &loaded.assets,
                    &state.camera_monitor.camera,
                    size,
                    time,
                )
                .expect("live monitor render from shared publication");
            let generation = monitor_renderer.generation();
            if monitor_texture.is_none() || monitor_generation != generation {
                let view =
                    monitor_renderer
                        .texture()
                        .unwrap()
                        .create_view(&wgpu::TextureViewDescriptor {
                            format: Some(wgpu::TextureFormat::Rgba8Unorm),
                            ..Default::default()
                        });
                if let Some(texture) = monitor_texture {
                    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                        mag_filter: wgpu::FilterMode::Linear,
                        min_filter: wgpu::FilterMode::Linear,
                        ..Default::default()
                    });
                    ui_renderer.update_external_texture(device, texture, &view, &sampler);
                } else {
                    monitor_texture = Some(ui_renderer.register_native_texture(
                        device,
                        &view,
                        wgpu::FilterMode::Linear,
                    ));
                }
                monitor_generation = generation;
            }
            state.camera_monitor.texture = monitor_texture;
            state.camera_monitor.rendered_camera = Some(id);
            state.camera_monitor.rendered_scene = Some(published.id().scene_id());
            state.camera_monitor.status = None;
            monitor_frames += 1;
            if let Some(mut before) = source_camera {
                let mut after =
                    published.scene().cameras[published.scene().active_camera.unwrap()].clone();
                assert_eq!(
                    CameraDocument::from_runtime(&before).unwrap(),
                    CameraDocument::from_runtime(&after).unwrap()
                );
                assert_eq!(
                    before.extract_render_camera().camera_cut,
                    after.extract_render_camera().camera_cut
                );
            }
        }
        let composer = engine
            .renderer
            .begin_prepared_view(
                &published,
                viewport.render_view_mut(),
                camera,
                &loaded.assets,
                time,
            )
            .expect("headless editor frame composition");
        composer
            .add_custom_pass_with_depth(
                HookStage::AfterPostProcess,
                HookDepthRequirement::None,
                |graph, blackboard| {
                    let surface_out = graph.add_pass("Editor smoke UI", |builder| {
                        let target =
                            builder.mutate_texture(blackboard.surface_out, "Editor smoke surface");
                        (
                            CaptureUiNode {
                                renderer: &ui_renderer,
                                primitives: &primitives,
                                screen: &screen,
                                target,
                            },
                            target,
                        )
                    });
                    GraphBlackboard {
                        surface_out,
                        ..blackboard
                    }
                },
            )
            .render();
        drop(published);
        if let Some(id) = assistant_capture
            && let Some(frame) = engine
                .renderer
                .try_take_frame_readback(id)
                .expect("poll assistant viewport capture")
        {
            let rect = viewport.content_rect().expect("scene image rect");
            let crop = [
                rect.left().ceil() as u32,
                rect.top().ceil() as u32,
                (rect.right().floor() - rect.left().ceil()) as u32,
                (rect.bottom().floor() - rect.top().ceil()) as u32,
            ];
            let crate::agent::observation::EncodedViewport {
                image: uri,
                dimensions,
                diagnostics,
            } = crate::agent::observation::encode_viewport(frame, crop)
                .expect("encode actual GPU observation");
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(uri.split_once(',').unwrap().1)
                .unwrap();
            let captured = image::load_from_memory(&bytes).unwrap();
            assert_eq!([captured.width(), captured.height()], dimensions);
            assert!(dimensions[0] <= 1280 && dimensions[1] <= 1280 && dimensions[0] < WIDTH);
            assert_eq!(diagnostics.measured_viewport_pixels, crop);
            assert_eq!(
                diagnostics.pixel_count,
                u64::from(crop[2]) * u64::from(crop[3])
            );
            assert!((0.0..=1.0).contains(&diagnostics.luminance.mean));
            assert!(
                diagnostics.near_white_pixel_fraction
                    <= diagnostics.near_limit_channel_pixel_fraction
            );
            let image_name = if frame_index >= 260 {
                "editor-agent-animation-end-viewport.png"
            } else if frame_index >= 248 {
                "editor-agent-animation-mid-viewport.png"
            } else {
                "editor-agent-viewport.png"
            };
            if frame_index >= 248 {
                animation_images.push(bytes);
            }
            captured.save(base.join("target").join(image_name)).unwrap();
            std::fs::write(
                base.join("target")
                    .join(image_name)
                    .with_extension("diagnostics.json"),
                serde_json::to_vec_pretty(&diagnostics).unwrap(),
            )
            .unwrap();
            assistant_capture = None;
            assistant_observed = true;
            println!("Assistant final-LDR viewport capture passed: {dimensions:?}");
        }
        // Retain uploads across warm-up frames, and retire fonts only after
        // their final draw has reached queue submission.
        for id in &output.textures_delta.free {
            ui_renderer.free_texture(id);
        }
        if [
            3, 7, 55, 59, 107, 111, 115, 119, 123, 127, 147, 167, 171, 175, 199, 223, 231, 247,
            255, 267, 279, 283, 307, 331, 339, 363, 387, 391, 395, 399, 407, 431, 455, 479, 519,
        ]
        .contains(&frame_index)
        {
            let name = match frame_index {
                3 => "editor-smoke.png",
                7 => "editor-animation.png",
                55 => "editor-playback.png",
                59 => "editor-keyframes.png",
                107 => "editor-imported-playback.png",
                111 => "editor-long-names.png",
                115 => "editor-project-assets.png",
                119 => "editor-project-dependencies.png",
                123 => "editor-recovery.png",
                127 => "editor-model-imports.png",
                147 => "editor-reimport-review.png",
                167 => "editor-cleanup-review.png",
                171 => "editor-animation-authoring.png",
                175 => "editor-animation-scrolled.png",
                199 => "editor-new-behavior.png",
                223 => "editor-behavior-source.png",
                231 => "editor-agent-settings.png",
                255 => "editor-agent-animation-mid.png",
                267 => "editor-agent-animation-end.png",
                279 => "editor-agent-animation-restored.png",
                283 => "editor-previs.png",
                307 => "editor-previs-preview.png",
                331 => "editor-greybox-library.png",
                339 => "editor-camera-tools.png",
                363 => "editor-project-library.png",
                387 => "editor-project-wizard.png",
                391 => "editor-sequence.png",
                395 => "editor-sequence-preview.png",
                399 => "editor-sequence-end.png",
                407 => "editor-object-groups.png",
                431 => "editor-local-asset-library.png",
                455 => "editor-environment-library-picker.png",
                479 => "editor-import-asset-dialog.png",
                519 => "editor-material-workbench.png",
                _ => "editor-agent-proposal.png",
            };
            if (199..=223).contains(&frame_index) {
                let title = if frame_index == 199 {
                    "New Rust behavior"
                } else {
                    "Behavior source"
                };
                let window = context
                    .memory(|memory| memory.area_rect(egui::Id::new(title)))
                    .expect("source authoring window has a settled area");
                println!("Editor source UI layout: {title} {window:?}, screen {screen_rect:?}");
                assert!(
                    screen_rect.expand(1.0).contains_rect(window),
                    "settled source authoring window must stay inside the screen: {title} {window:?}"
                );
            }
            if frame_index == 307 {
                let window = context
                    .memory(|memory| memory.area_rect(egui::Id::new("previs_preview_window")))
                    .expect("Shot preview window has a settled area");
                assert!(
                    screen_rect.expand(1.0).contains_rect(window),
                    "settled Shot preview must stay inside the screen: {window:?}"
                );
            }
            if frame_index == 331 {
                assert_eq!(state.dock, DockTab::Library);
                assert!(!state.previs.library.open, "built-in assets use the dock");
            }
            if frame_index == 363 {
                assert_eq!(state.dock, DockTab::Assets);
                assert!(!state.asset_library.open, "project assets use the dock");
                assert_eq!(
                    state.asset_library.catalog.as_ref().unwrap().entries.len(),
                    3
                );
            }
            if frame_index == 387 {
                let window = context
                    .memory(|memory| memory.area_rect(egui::Id::new("project_manager")))
                    .expect("project wizard");
                assert!(
                    screen_rect.expand(1.0).contains_rect(window),
                    "project wizard fits screen: {window:?}"
                );
            }
            if frame_index == 519 {
                assert!(state.material_workbench.open);
                assert!(state.material_workbench.preview.texture.is_some());
                assert!(state.material_workbench.preview.status.is_none());
                assert!(state.pending_panels().is_empty());
            }
            save_frame(&mut engine, &base, final_viewport, name)?;
            screenshot_count += 1;
        }
    }
    material_preview.clear(
        &mut state.material_workbench.preview,
        &mut MaterialPreviewTextures(&mut ui_renderer),
    );
    assert!(state.material_workbench.preview.texture.is_none());
    assert!(
        assistant_observed,
        "Assistant GPU capture must complete without consuming the render camera twice"
    );
    assert_eq!(
        animation_images.len(),
        2,
        "both sampled camera frames must be captured"
    );
    assert_ne!(
        animation_images[0], animation_images[1],
        "different animation poses must produce different viewport observations"
    );
    assert!(
        monitor_frames > 20,
        "camera monitor must render live scene views across editor frames"
    );
    assert_eq!(
        screenshot_count, 35,
        "all existing UI cases and the project library must render"
    );
    Ok(())
}

fn sequence_smoke_session(base: &Path) -> EditorSession {
    use myth_scene_io::{
        AnimationSequenceDocument, SequenceSectionDocument, SequenceTrackDocument,
    };
    let mut session = EditorSession::new(base.to_path_buf()).unwrap();
    let player = session.selected.clone().unwrap();
    let mut document = animation_editor::create_rotation_clip(&session.document, &player).unwrap();
    let action = document.animation.players[&player]
        .actions
        .keys()
        .next()
        .unwrap()
        .clone();
    let section = |id: &str, start, end, looping, fade_in, fade_out| SequenceSectionDocument {
        id: id.into(),
        action: action.clone(),
        start,
        end,
        looping,
        fade_in,
        fade_out,
        source_start: 0.0,
        source_end: None,
        speed: 1.0,
    };
    document.animation.sequences.insert(
        "smoke-sequence".into(),
        AnimationSequenceDocument {
            name: "Timed object performance".into(),
            duration: 6.0,
            looping: false,
            tracks: vec![SequenceTrackDocument {
                id: "object-track".into(),
                name: "Object motion".into(),
                player,
                sections: vec![
                    section("first", 0.0, 4.0, true, 0.0, 0.5),
                    section("second", 3.5, 6.0, false, 0.5, 0.0),
                ],
            }],
        },
    );
    document.animation.active_sequence = Some("smoke-sequence".into());
    session
        .apply_document("Prepare sequence smoke scene", document)
        .unwrap();
    session
}

fn project_library_fixture(
    base: &Path,
) -> (std::path::PathBuf, crate::assets::library::LibraryCatalog) {
    use crate::assets::library::{self, AssetMetadata, LibraryKind};
    let root = base
        .join("target")
        .join(format!("library-smoke-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&root).unwrap();
    let source = root.join("surface.png");
    image::RgbaImage::from_pixel(4, 4, image::Rgba([174, 103, 72, 255]))
        .save(&source)
        .unwrap();
    let mut catalog = library::LibraryCatalog::default();
    for (name, encoding) in [
        ("Terracotta color", TextureColorSpace::Srgb),
        ("Roughness mask", TextureColorSpace::Linear),
    ] {
        let mut staged = library::stage_file(
            &root,
            &source,
            LibraryKind::Texture,
            AssetMetadata {
                name: name.into(),
                collection: "Surfaces/Ceramics".into(),
                description: "Small fixture image imported through the project library workflow."
                    .into(),
                tags: vec!["ceramic".into(), "interior".into()],
            },
            encoding,
        )
        .unwrap();
        staged.entry.facts = pollster::block_on(library::usage::validate_import(
            &staged.entry,
            staged.path(),
        ))
        .unwrap();
        catalog = staged.publish().unwrap();
    }
    let mut document = SceneDocument::new();
    document.assets.insert(
        "ceramic".into(),
        AssetDocument::Material(myth_scene_io::MaterialDocument::physical(
            [0.68, 0.4, 0.28, 1.0],
            0.4,
            0.0,
        )),
    );
    let mut staged = library::stage_bundle(
        &root,
        &document,
        &root,
        "ceramic",
        AssetMetadata {
            name: "Warm ceramic".into(),
            collection: "Surfaces/Ceramics".into(),
            description:
                "Reusable standard PBR material. Add to a scene, then apply to a selected mesh."
                    .into(),
            tags: vec!["ceramic".into(), "warm".into()],
        },
    )
    .unwrap();
    staged.entry.facts = pollster::block_on(library::usage::validate_import(
        &staged.entry,
        staged.path(),
    ))
    .unwrap();
    assert_eq!(catalog.entries.len(), 2);
    catalog = staged.publish().unwrap();
    (root, catalog)
}

fn long_timeline_scene(base: &Path) -> EditorSession {
    use myth_scene_io::AnimationProperty;
    let mut session = EditorSession::new(base.to_path_buf()).unwrap();
    let player = session
        .document
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Box"))
        .unwrap()
        .id
        .clone();
    let mut document = animation_authoring::create_transform_clip(
        &session.document,
        &player,
        animation_authoring::TrsChannels::ALL,
    )
    .unwrap();
    let (action, binding) = document.animation.players[&player]
        .actions
        .iter()
        .next()
        .unwrap();
    let action = action.clone();
    let clip_id = binding.clip.clone();
    let targets: Vec<_> = document
        .nodes
        .iter()
        .filter(|node| node.camera.is_some() || node.light.is_some())
        .map(|node| node.id.clone())
        .collect();
    for target in targets {
        for property in [
            AnimationProperty::Translation,
            AnimationProperty::Rotation,
            AnimationProperty::Scale,
        ] {
            document =
                animation_authoring::add_track(&document, &player, &action, &target, property)
                    .unwrap();
        }
    }
    // Three minutes with widely separated keys exposes the scrollbar and the
    // shared ruler while retaining a small, deterministic smoke document.
    document = animation_authoring::upsert_key(
        &document,
        &clip_id,
        0,
        90.0,
        KeyValue::Vector3([-1.2, 1.8, 0.0]),
    )
    .unwrap();
    document = animation_authoring::upsert_key(
        &document,
        &clip_id,
        0,
        180.0,
        KeyValue::Vector3([-1.2, 0.5, 0.0]),
    )
    .unwrap();
    session
        .apply_document("Create long authoring timeline", document)
        .unwrap();
    session.selected = Some(player);
    session
}

fn prepare_reimport_smoke(base: &Path) -> crate::assets::reimport::ReimportPlan {
    let root = base.join("target/editor-smoke-project");
    std::fs::create_dir_all(&root).expect("create reimport smoke project");
    let path = root.join("reimport-smoke.gltf");
    let original = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"Assembly","children":[1]},{"name":"OldPart"}]}"#;
    std::fs::write(&path, original).expect("write original reimport fixture");
    let initial = EditorSession::from_document(SceneDocument::new(), root.clone(), None)
        .expect("empty import scene");
    let (session, _) = pollster::block_on(workflow::import(initial, path.clone()))
        .expect("record import baseline");
    let id = session.selected.as_deref().expect("import root");
    let updated = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"Assembly","translation":[1,0,0],"children":[1]},{"name":"NewPart"}]}"#;
    std::fs::write(&path, updated).expect("update source structure");
    let (plan, loaded) = pollster::block_on(workflow::prepare_reimport(&session, id))
        .expect("load reimport candidate");
    assert!(plan.can_apply(), "reimport conflicts: {:?}", plan.conflicts);
    assert!(loaded.is_some());
    assert!(!plan.added_nodes.is_empty() && !plan.removed_nodes.is_empty());
    plan
}

fn project_smoke_state(session: &EditorSession, base: &Path) -> ProjectUiState {
    let root = base.join("examples/assets");
    let index = project_assets::scan_project(&root, ScanLimits::default())
        .expect("scan real example project assets");
    assert!(
        index
            .assets
            .iter()
            .any(|asset| asset.relative_path == Path::new("Michelle.glb")),
        "the project listing must contain the real imported GLB"
    );
    // Exercise the actual dependency checker without inserting an unresolved
    // resource into the document used by either the author or the renderer.
    let mut diagnostics = session.document.clone();
    let missing_uri = format!(
        "target/editor-smoke-project/missing-character-color-{}.png",
        uuid::Uuid::new_v4()
    );
    diagnostics.assets.insert(
        "smoke/missing-texture".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: missing_uri.clone(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
        }),
    );
    let dependencies = project_assets::scene_dependencies(&diagnostics, &session.asset_base);
    assert!(dependencies.iter().any(|dependency| {
        dependency.uri == missing_uri && dependency.status == DependencyStatus::Missing
    }));
    assert!(
        dependencies
            .iter()
            .any(|dependency| dependency.status == DependencyStatus::Available)
    );
    assert!(
        !session
            .document
            .assets
            .contains_key("smoke/missing-texture")
    );
    let mut state = ProjectUiState::default();
    state.root = root;
    state.index = Some(Arc::new(index));
    state.dependencies = Arc::new(dependencies);
    state
}

fn prepare_recovery_smoke(state: &mut ProjectUiState, base: &Path) {
    // This is the smoke fixture's own project. Never create recovery storage in
    // the repository root or under the real example assets folder.
    let root = base.join("target/editor-smoke-project");
    std::fs::create_dir_all(&root).expect("create smoke-only recovery project");
    let authoring = EditorSession::new(base.into()).expect("initial authored recovery scene");
    let snapshot = pollster::block_on(recovery::create(&root, &authoring))
        .expect("write real initial authoring recovery snapshot");
    let snapshots = recovery::list(&root).expect("list completed recovery snapshots");
    assert!(snapshot.scene_path().is_file());
    assert!(
        snapshots
            .iter()
            .any(|listed| listed.manifest.snapshot_id == snapshot.manifest.snapshot_id)
    );
    state.root = root;
    state.recoveries = Arc::new(snapshots);
    state.view = ProjectView::Recovery;
}

struct ImportedPlayback {
    player: NodeId,
    action: String,
    document: SceneDocument,
    initial_bones: BTreeMap<NodeId, TransformDocument>,
    initial_cursor: f32,
    duration: f32,
}

impl ImportedPlayback {
    fn verify(
        &self,
        session: &EditorSession,
        loaded: &LoadedScene,
        controller: &PreviewController,
        frames: u32,
    ) {
        let status = controller.status(loaded);
        let action = &status.actions[&self.player][&self.action];
        let expected = (self.initial_cursor + frames as f32 / 60.0).rem_euclid(self.duration);
        assert!(!status.paused && action.enabled && !action.paused);
        assert!(
            (action.time - expected).abs() < 1.0e-4,
            "imported action must advance for {frames} real UI/render frames: {} != {expected}",
            action.time
        );
        assert!(
            self.initial_bones.iter().any(|(id, before)| {
                let handle = loaded.node(id).expect("imported bone binding");
                let after = TransformDocument::from_runtime(
                    &loaded.scene.node(handle).expect("imported bone").transform,
                )
                .expect("finite animated bone transform");
                after != *before
            }),
            "selected action must change the imported skeleton pose"
        );
        assert_eq!(
            session.document, self.document,
            "preview must not change authoring"
        );
        assert_eq!(loaded.bindings.animation, self.document.animation);
        assert!(
            session.document.animation.players[&self.player]
                .actions
                .values()
                .all(|action| !action.enabled),
            "imported startup policy must remain disabled after selected-action preview"
        );
        eprintln!(
            "Imported preview passed: {frames} frames, {:.3} s, animated skeleton, authored actions disabled. Action: {}",
            action.time, self.action
        );
    }
}

fn start_imported_playback(
    session: &EditorSession,
    base: &Path,
    controller: &mut PreviewController,
    viewport: &mut Viewport,
) -> (EditorSession, Box<LoadedScene>, ImportedPlayback) {
    let (session, authored) = pollster::block_on(workflow::import(
        session.clone(),
        base.join("examples/assets/Michelle.glb"),
    ))
    .expect("import real Michelle GLB through the editor workflow");
    drop(authored);
    preview_imported_session(session, controller, viewport, "SambaDance")
}

/// Long names are authored only in this smoke fixture. The display code must
/// keep both colliding captions selectable by their original action keys.
fn start_long_name_playback(
    mut session: EditorSession,
    controller: &mut PreviewController,
    viewport: &mut Viewport,
) -> (EditorSession, Box<LoadedScene>, ImportedPlayback) {
    let player = session.selected.as_ref().expect("imported root selection");
    let mut document = session.document.clone();
    let actions = &mut document
        .animation
        .players
        .get_mut(player)
        .expect("imported player")
        .actions;
    let original = actions
        .remove("SambaDance")
        .expect("original imported action");
    let first = "Michelle_exported_animation_stack_with_a_very_long_name_FIRST_character_animation_layer_SambaDance";
    let second = "Michelle_exported_animation_stack_with_a_very_long_name_SECOND_character_animation_layer_SambaDance";
    assert_eq!(
        crate::ui::display_name::short_name(first),
        crate::ui::display_name::short_name(second)
    );
    actions.insert(first.into(), original.clone());
    actions.insert(second.into(), original.clone());
    document
        .animation
        .clips
        .get_mut(&original.clip)
        .expect("imported clip")
        .name =
        "Michelle_Imported_Animation_Clip_From_The_Character_Rig_Animation_Library_SambaDance"
            .into();
    for node in &mut document.nodes {
        if node.id == *player || original.targets.contains(&node.id) {
            node.name = Some(format!(
                "Michelle_Character_Rig_Imported_Animation_Target_With_A_Long_Name_{}",
                node.name.as_deref().unwrap_or(&node.id)
            ));
        }
    }
    session
        .apply_document("Create long-name smoke fixture", document)
        .expect("valid long-name fixture");
    preview_imported_session(session, controller, viewport, first)
}

fn preview_imported_session(
    session: EditorSession,
    controller: &mut PreviewController,
    viewport: &mut Viewport,
    action_name: &str,
) -> (EditorSession, Box<LoadedScene>, ImportedPlayback) {
    let player = session.selected.clone().expect("import selected its root");
    let authored_player = &session.document.animation.players[&player];
    assert!(authored_player.actions.contains_key(action_name));
    assert!(
        authored_player
            .actions
            .values()
            .all(|action| !action.enabled)
    );
    let mut loaded = load_smoke_preview(
        &session.document,
        &session.asset_base,
    )
    .expect("instantiate imported scene preview");
    controller.reset();
    assert!(
        !controller.status(&loaded).actions[&player][action_name].enabled,
        "scene preview alone must retain the imported action's disabled startup policy"
    );
    let prefix = format!("{player}/");
    let initial_bones = session
        .document
        .animation
        .skeletons
        .values()
        .flat_map(|skeleton| &skeleton.bones)
        .filter(|id| id.starts_with(&prefix))
        .map(|id| {
            let handle = loaded.node(id).expect("imported skeleton bone binding");
            (
                id.clone(),
                TransformDocument::from_runtime(
                    &loaded
                        .scene
                        .node(handle)
                        .expect("imported skeleton bone")
                        .transform,
                )
                .expect("finite imported bone transform"),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert!(
        !initial_bones.is_empty(),
        "Michelle fixture must contain a skeleton"
    );
    let initial_status = controller.status(&loaded);
    let initial = &initial_status.actions[&player][action_name];
    let checks = ImportedPlayback {
        player: player.clone(),
        action: action_name.into(),
        document: session.document.clone(),
        initial_bones,
        initial_cursor: initial.time,
        duration: initial.duration,
    };
    controller
        .apply(
            PreviewCommand::PlayAction {
                player: player.clone(),
                action: action_name.into(),
            },
            &mut loaded,
            &myth::resources::Input::default(),
        )
        .expect("Play selected must activate the disabled imported action");
    loaded.scene.prepare_render();
    let root = loaded.node(&player).expect("imported root binding");
    let bounds = loaded
        .scene
        .subtree_world_bounds(root, &loaded.assets)
        .expect("imported character bounds");
    viewport.frame_bounds(&bounds);
    (session, loaded, checks)
}

fn save_frame(
    engine: &mut Engine,
    base: &Path,
    final_viewport: egui::Rect,
    filename: &str,
) -> myth::Result<()> {
    let pixels = engine.readback_pixels()?;
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize);
    let colors: BTreeSet<[u8; 3]> = pixels
        .chunks_exact(4)
        .step_by(17)
        .map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    assert!(
        colors.len() > 64,
        "editor screenshot is empty or nearly monochrome ({} sampled colors)",
        colors.len()
    );
    let inset = final_viewport.shrink(40.0);
    let mut viewport_colors = BTreeSet::new();
    for y in (inset.top() as u32..inset.bottom() as u32).step_by(13) {
        for x in (inset.left() as u32..inset.right() as u32).step_by(13) {
            let offset = ((y * WIDTH + x) * 4) as usize;
            viewport_colors.insert([pixels[offset], pixels[offset + 1], pixels[offset + 2]]);
        }
    }
    assert!(
        viewport_colors.len() > 16,
        "editor viewport contains no rendered scene variation"
    );
    let directory = base.join("target");
    std::fs::create_dir_all(&directory).expect("create editor screenshot directory");
    let path = directory.join(filename);
    image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("save editor screenshot");
    println!(
        "Editor GPU smoke passed: {} ({}x{}, viewport {:?}, {} sampled colors)",
        path.display(),
        WIDTH,
        HEIGHT,
        final_viewport,
        colors.len()
    );
    Ok(())
}

struct CaptureUiNode<'a> {
    renderer: &'a Renderer,
    primitives: &'a [egui::ClippedPrimitive],
    screen: &'a ScreenDescriptor,
    target: TextureNodeId,
}

impl<'a> PassNode<'a> for CaptureUiNode<'a> {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let attachment = ctx
            .get_color_attachment(self.target, RenderTargetOps::Load, None)
            .expect("editor smoke UI color target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("editor smoke egui"),
            color_attachments: &[Some(attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.renderer
            .render(&mut pass.forget_lifetime(), self.primitives, self.screen);
    }
}
