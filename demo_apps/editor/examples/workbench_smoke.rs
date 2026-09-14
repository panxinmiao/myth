//! Opt-in GPU workbench smoke using the real editor UI and material renderer.
//! Run from the workspace: cargo run -p myth_editor --example workbench_smoke

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::Engine;
use myth::renderer::graph::core::context::ExecuteContext;
use myth::renderer::graph::core::node::PassNode;
use myth::renderer::graph::core::types::{RenderTargetOps, TextureNodeId};
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth::renderer::settings::RenderPath;
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraView;
use myth_editor::assets::materials::library as material_assets;
use myth_editor::assets::materials::editor as material_editor;
use myth_editor::assets::materials::editor::MaterialKind;
use myth_editor::ui::render_settings;
use myth_editor::ui::render_settings::EnvironmentImportTarget;
use myth_editor::scene::session::EditorSession;
use myth_editor::ui;
use myth_editor::ui::DockTab;
use myth_editor::ui::InspectorTab;
use myth_editor::ui::UiInput;
use myth_editor::ui::UiState;
use myth_editor::viewport::controller::Viewport;
use myth_editor::scene::runtime_sync;
use myth_editor::scene::workflow;
use myth_egui::{Renderer, RendererOptions, ScreenDescriptor};
use myth_scene_io::{
    AntiAliasingDocument, AssetDocument, BackgroundDocument, LoadedScene, MaterialDocument,
    SceneDocument, TextureDocument, ToneMappingDocumentMode,
};

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;

fn main() -> Result<(), Box<dyn Error>> {
    // External image loading awaits Tokio timers and background tasks. Keep its
    // reactor active on worker threads while the synchronous GPU probe uses
    // pollster for its existing async entry points and readback flow.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _runtime_context = runtime.enter();
    let base = std::env::current_dir()?;
    let mut author = EditorSession::new(base.clone())?;
    for kind in [
        MaterialKind::Physical,
        MaterialKind::Phong,
        MaterialKind::Unlit,
    ] {
        let (document, id) = material_editor::create_material(&author.document, kind, None)?;
        let document = material_editor::rename_material(
            &document,
            &id,
            &format!("Unbound {} sample", kind.label()),
        )?;
        author.apply_document("Create material asset", document)?;
    }
    let selected = author.selected.as_deref().ok_or("starter mesh selection")?;
    let material_id = author
        .document
        .nodes
        .iter()
        .find(|node| node.id == selected)
        .and_then(|node| node.mesh.as_ref())
        .ok_or("selected starter mesh")?
        .material
        .clone();
    let original = author.document.clone();
    let original_fingerprint = myth_editor::scene::recovery::fingerprint(&author)?;
    let mut author_loaded =
        pollster::block_on(workflow::instantiate_document(&author.document, &base))?;
    let mut capture = Capture::new()?;
    capture.state.dock = DockTab::Materials;
    capture.state.inspector = InspectorTab::Material;
    capture.state.selected_asset = Some(material_id.clone());
    capture.stage("material-library", &author, &mut author_loaded, false)?;

    let mut sample = pollster::block_on(material_assets::instantiate_preview(
        &author.document,
        &material_id,
        &base,
    ))?;
    capture.state.material_preview = Some(material_id.clone());
    let blue = capture.stage("material-sphere-blue", &author, &mut sample, true)?;
    let mut changed_document = author.document.clone();
    let Some(AssetDocument::Material(MaterialDocument::Physical(material))) =
        changed_document.assets.get_mut(&material_id)
    else {
        return Err("starter material must be physical".into());
    };
    material.data.parameters.color = [0.9, 0.15, 0.035, 1.0];
    material.data.parameters.roughness = 0.16;
    material.data.parameters.metalness = 0.65;
    let changed_session = EditorSession::from_document(changed_document, base.clone(), None)?;
    let mut changed_sample = pollster::block_on(material_assets::instantiate_preview(
        &changed_session.document,
        &material_id,
        &base,
    ))?;
    let orange = capture.stage(
        "material-sphere-orange",
        &changed_session,
        &mut changed_sample,
        true,
    )?;
    capture.assert_pixels_changed(&blue, &orange);
    assert_eq!(
        author.document, original,
        "isolated sample authoring must not replace the real session"
    );
    assert_eq!(
        myth_editor::scene::recovery::fingerprint(&author)?,
        original_fingerprint
    );
    assert_eq!(
        author_loaded
            .scene
            .mesh(author_loaded.node(selected).ok_or("starter mesh")?)
            .ok_or("starter mesh component")?
            .material,
        author_loaded.bindings.assets.materials[&material_id]
    );

    capture.state.material_preview = None;
    capture.state.camera_view = CameraView::ActiveScene;
    capture.state.camera_aspect = CameraAspect::Fixed;
    capture.state.inspector = InspectorTab::Object;
    let camera_id = author
        .document
        .active_camera
        .clone()
        .ok_or("starter camera")?;
    let mut camera_document = author.document.clone();
    let camera = camera_document
        .nodes
        .iter_mut()
        .find(|node| node.id == camera_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("camera component")?;
    camera.aspect = 16.0 / 9.0;
    camera.fov_radians = 65.0_f32.to_radians();
    let mut wide_session = EditorSession::from_document(camera_document, base.clone(), None)?;
    wide_session.selected = Some(camera_id.clone());
    let mut wide = pollster::block_on(workflow::instantiate_document(
        &wide_session.document,
        &base,
    ))?;
    capture.stage("scene-camera-wide", &wide_session, &mut wide, false)?;
    let mut portrait_document = wide_session.document.clone();
    let camera = portrait_document
        .nodes
        .iter_mut()
        .find(|node| node.id == camera_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("camera component")?;
    camera.aspect = 9.0 / 16.0;
    camera.fov_radians = 35.0_f32.to_radians();
    let mut portrait_session = EditorSession::from_document(portrait_document, base.clone(), None)?;
    portrait_session.selected = Some(camera_id);
    let mut portrait = pollster::block_on(workflow::instantiate_document(
        &portrait_session.document,
        &base,
    ))?;
    capture.stage(
        "scene-camera-portrait",
        &portrait_session,
        &mut portrait,
        false,
    )?;
    assert_eq!(author.document, original);
    render_settings_smoke(&mut capture, &original, &base)?;
    println!(
        "Workbench GPU smoke passed: material library, real sphere changes, authoring isolation, camera aspects, Ambient/HDR IBL lighting, shadow casting, exposure, and continuous panel TAA."
    );
    Ok(())
}

fn render_settings_smoke(
    capture: &mut Capture,
    source: &SceneDocument,
    base: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut document = source.clone();
    document.assets.insert(
        "smoke-environment".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "examples/assets/envs/spruit_sunrise_1k.hdr".into(),
        }),
    );
    let camera_id = document.active_camera.clone().ok_or("smoke camera")?;
    for node in &mut document.nodes {
        if let Some(light) = &mut node.light {
            light.intensity = 0.0;
            light.cast_shadows = false;
        }
        if let Some(camera) = &mut node.camera {
            camera.anti_aliasing = AntiAliasingDocument::None;
        }
    }
    let settings = &mut document.settings;
    settings.environment.ambient = [0.0; 3];
    settings.environment.texture = None;
    settings.environment.intensity = 1.0;
    settings.environment.base_cube_size = 128;
    settings.environment.pmrem_size = 64;
    settings.background = BackgroundDocument::Color {
        color: [0.0, 0.0, 0.0, 1.0],
    };
    settings.background_uniforms.color_top = [0.0, 0.0, 0.0, 1.0];
    settings.background_uniforms.color_bottom = [0.0, 0.0, 0.0, 1.0];
    settings.bloom.enabled = false;
    settings.ssao.enabled = false;
    settings.ssgi.enabled = false;
    settings.ssr.enabled = false;
    settings.ssss_enabled = false;
    settings.tone_mapping.mode = ToneMappingDocumentMode::Linear;
    settings.tone_mapping.exposure = 1.0;
    settings.tone_mapping.gamma = 2.2;
    settings.tone_mapping.film_grain = 0.0;
    settings.tone_mapping.chromatic_aberration = 0.0;
    settings.tone_mapping.vignette_intensity = 0.0;
    let mut session = EditorSession::from_document(document, base.to_path_buf(), None)?;
    session.selected = None;
    let mut loaded = pollster::block_on(workflow::instantiate_document(&session.document, base))?;
    let scene_id = loaded.scene.id();
    let material_handles = loaded.bindings.assets.materials.clone();
    let light_id = session
        .document
        .nodes
        .iter()
        .find(|node| node.light.is_some())
        .ok_or("starter directional light")?
        .id
        .clone();
    let light_uuid = loaded.scene.lights[loaded.node(&light_id).ok_or("light binding")?].uuid();
    capture.state.material_preview = None;
    capture.state.selected_asset = None;
    capture.state.inspector = InspectorTab::Environment;
    capture.state.dock = DockTab::Log;
    capture.state.camera_view = CameraView::ActiveScene;
    capture.state.camera_aspect = CameraAspect::Fixed;
    let dark =
        capture.stage_with_variation("lighting-dark", &session, &mut loaded, false, false)?;
    let content = capture.content;

    let mut ambient_document = session.document.clone();
    ambient_document.settings.environment.ambient = [0.6; 3];
    install_settings(&mut session, &mut loaded, ambient_document, "Set Ambient")?;
    // Constant Ambient diffuse illumination produces one flat color per
    // material. Verify its geometry coverage and brightness below instead of
    // requiring the gradient-rich palette used by the other smoke stages.
    let ambient =
        capture.stage_with_variation("lighting-ambient", &session, &mut loaded, false, false)?;
    assert_eq!(
        capture.content, content,
        "lighting must retain the same viewport"
    );
    // Only points that brighten when Ambient is enabled form the object mask.
    // The background, UI, helper lines and camera have not changed, so they are
    // excluded rather than being mistaken for evidence of scene illumination.
    let mask: Vec<_> = capture
        .sample_offsets()
        .filter(|&offset| {
            (0..3)
                .map(|channel| u32::from(ambient[offset + channel]))
                .sum::<u32>()
                > (0..3)
                    .map(|channel| u32::from(dark[offset + channel]))
                    .sum::<u32>()
                    + 60
        })
        .collect();
    assert!(
        mask.len() > 100,
        "Ambient did not light the actual fixture geometry"
    );
    assert!(
        mean_luma(&dark, &mask) < 10.0,
        "no-light surfaces were not dark"
    );
    assert_surface_change("Ambient", &dark, &ambient, &mask, 24, mask.len() / 50);

    let mut ibl_document = session.document.clone();
    render_settings::clear_ambient(&mut ibl_document.settings);
    render_settings::apply_environment_texture(
        &mut ibl_document.settings,
        "smoke-environment",
        EnvironmentImportTarget::Ibl,
    )?;
    install_settings(&mut session, &mut loaded, ibl_document, "Set HDR IBL")?;
    let ibl = capture.stage("lighting-hdr-ibl", &session, &mut loaded, false)?;
    assert_eq!(capture.content, content);
    assert_surface_change("HDR IBL only", &dark, &ibl, &mask, 12, mask.len() / 100);
    assert!(
        session
            .document
            .nodes
            .iter()
            .filter_map(|node| node.light.as_ref())
            .all(|light| light.intensity.to_bits() == 0.0_f32.to_bits())
    );

    let mut unshadowed_document = session.document.clone();
    unshadowed_document.settings.environment.texture = None;
    unshadowed_document.settings.environment.ambient = [0.03; 3];
    let light = unshadowed_document
        .nodes
        .iter_mut()
        .find(|node| node.id == light_id)
        .and_then(|node| node.light.as_mut())
        .ok_or("directional light")?;
    light.intensity = 4.0;
    light.cast_shadows = false;
    install_settings(
        &mut session,
        &mut loaded,
        unshadowed_document,
        "Enable directional light",
    )?;
    let unshadowed = capture.stage("lighting-shadow-off", &session, &mut loaded, false)?;
    let mut shadowed_document = session.document.clone();
    let light = shadowed_document
        .nodes
        .iter_mut()
        .find(|node| node.id == light_id)
        .and_then(|node| node.light.as_mut())
        .ok_or("directional light")?;
    light.cast_shadows = true;
    let shadow = light
        .shadow
        .as_mut()
        .ok_or("directional shadow configuration")?;
    shadow.map_size = 1024;
    shadow.cascade_count = 2;
    shadow.max_shadow_distance = 30.0;
    shadow.bias = 0.0003;
    shadow.normal_bias = 0.02;
    install_settings(
        &mut session,
        &mut loaded,
        shadowed_document,
        "Enable configured shadows",
    )?;
    let shadowed_document = session.document.clone();
    let shadowed = capture.stage("lighting-shadow-on", &session, &mut loaded, false)?;
    assert_surface_change("Directional shadows", &unshadowed, &shadowed, &mask, 9, 20);
    let before_undo = session.document.clone();
    assert!(session.undo());
    runtime_sync::patch(&mut loaded, &before_undo, &session.document)?;
    let undo_shadow = capture.stage("lighting-shadow-undo", &session, &mut loaded, false)?;
    assert_eq!(capture.content, content);
    assert_surface_change("Shadow Undo", &shadowed, &undo_shadow, &mask, 9, 20);
    assert_surface_match(
        "Shadow Undo restores unshadowed surfaces",
        &unshadowed,
        &undo_shadow,
        &mask,
    );
    let before_redo = session.document.clone();
    assert!(session.redo());
    runtime_sync::patch(&mut loaded, &before_redo, &session.document)?;
    assert_eq!(session.document, shadowed_document);

    let mut dim_document = session.document.clone();
    dim_document.settings.tone_mapping.exposure = 0.2;
    install_settings(&mut session, &mut loaded, dim_document, "Reduce exposure")?;
    capture.state.inspector = InspectorTab::Rendering;
    let dim = capture.stage("render-exposure-low", &session, &mut loaded, false)?;
    assert_eq!(capture.content, content);
    assert_surface_change("Exposure", &shadowed, &dim, &mask, 24, mask.len() / 50);
    assert!(mean_luma(&dim, &mask) + 10.0 < mean_luma(&shadowed, &mask));

    let mut taa_document = session.document.clone();
    taa_document.settings.tone_mapping.exposure = 1.0;
    taa_document
        .nodes
        .iter_mut()
        .find(|node| node.id == camera_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("active camera")?
        .anti_aliasing = AntiAliasingDocument::Taa {
        feedback_weight: 0.9,
        sharpen_intensity: 0.15,
    };
    install_settings(
        &mut session,
        &mut loaded,
        taa_document,
        "Enable scene camera TAA",
    )?;
    capture.stage("render-camera-taa", &session, &mut loaded, false)?;
    assert_eq!(
        capture.content, content,
        "render settings changed the camera framing"
    );
    assert_eq!(loaded.scene.id(), scene_id);
    assert_eq!(loaded.bindings.assets.materials, material_handles);
    assert_eq!(
        loaded.scene.lights[loaded.node(&light_id).ok_or("light binding")?].uuid(),
        light_uuid
    );
    println!(
        "Lighting/render settings kept scene, material and light identities; all comparisons used {} geometry-only sample pixels. TAA validates jitter/history continuity, not a perceptual quality score.",
        mask.len()
    );
    Ok(())
}

fn install_settings(
    session: &mut EditorSession,
    loaded: &mut LoadedScene,
    document: SceneDocument,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let mut candidate = session.clone();
    candidate.apply_document(label, document)?;
    runtime_sync::patch(loaded, &session.document, &candidate.document)?;
    *session = candidate;
    Ok(())
}

fn mean_luma(pixels: &[u8], mask: &[usize]) -> f64 {
    mask.iter()
        .map(|offset| {
            0.2126 * f64::from(pixels[*offset])
                + 0.7152 * f64::from(pixels[*offset + 1])
                + 0.0722 * f64::from(pixels[*offset + 2])
        })
        .sum::<f64>()
        / mask.len() as f64
}

fn assert_surface_change(
    label: &str,
    before: &[u8],
    after: &[u8],
    mask: &[usize],
    threshold: u32,
    minimum: usize,
) {
    let changed = mask
        .iter()
        .filter(|&&offset| {
            (0..3)
                .map(|channel| {
                    i32::from(before[offset + channel]).abs_diff(i32::from(after[offset + channel]))
                })
                .sum::<u32>()
                > threshold
        })
        .count();
    assert!(
        changed > minimum,
        "{label} did not change actual surface lighting: {changed}/{}",
        mask.len()
    );
    println!(
        "{label}: {changed}/{} geometry samples changed; luma {:.2} -> {:.2} (UI/background excluded).",
        mask.len(),
        mean_luma(before, mask),
        mean_luma(after, mask)
    );
}

fn assert_surface_match(label: &str, before: &[u8], after: &[u8], mask: &[usize]) {
    let difference: u64 = mask
        .iter()
        .map(|&offset| {
            (0..3)
                .map(|channel| {
                    u64::from(before[offset + channel].abs_diff(after[offset + channel]))
                })
                .sum::<u64>()
        })
        .sum();
    let mean_error = difference as f64 / (mask.len() * 3) as f64;
    assert!(
        mean_error < 1.0,
        "{label}: mean surface channel error was {mean_error:.3}"
    );
}

struct Capture {
    engine: Engine,
    context: egui::Context,
    ui_renderer: Renderer,
    state: UiState,
    viewport: Viewport,
    screen: ScreenDescriptor,
    frame: u32,
    content: egui::Rect,
}

impl Capture {
    fn new() -> Result<Self, Box<dyn Error>> {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        // Exposure and TAA are conditional render-path capabilities, so this
        // regression must keep exercising the path that actually executes them.
        engine.renderer.set_render_path(RenderPath::HighFidelity);
        let context = egui::Context::default();
        context.set_pixels_per_point(1.0);
        ui::configure_style(&context);
        let ui_renderer = Renderer::new(
            engine.renderer.device().ok_or("headless device")?,
            engine.renderer.surface_format().ok_or("headless format")?,
            RendererOptions::default(),
        );
        Ok(Self {
            engine,
            context,
            ui_renderer,
            state: UiState::default(),
            viewport: Viewport::default(),
            screen: ScreenDescriptor {
                size_in_pixels: [WIDTH, HEIGHT],
                pixels_per_point: 1.0,
            },
            frame: 0,
            content: egui::Rect::NOTHING,
        })
    }

    fn stage(
        &mut self,
        label: &str,
        session: &EditorSession,
        loaded: &mut LoadedScene,
        material: bool,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        self.stage_with_variation(label, session, loaded, material, true)
    }

    fn stage_with_variation(
        &mut self,
        label: &str,
        session: &EditorSession,
        loaded: &mut LoadedScene,
        material: bool,
        require_variation: bool,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        self.viewport.set_camera_view(if material {
            CameraView::ActiveScene
        } else {
            self.state.camera_view.clone()
        });
        self.viewport.set_camera_aspect(if material {
            CameraAspect::Fixed
        } else {
            self.state.camera_aspect
        });
        let aspect = loaded
            .scene
            .active_camera
            .and_then(|id| loaded.scene.cameras.get(id))
            .map(myth::Camera::aspect);
        if material {
            self.state.material_preview_aspect = aspect.ok_or("material camera aspect")?;
        }
        let mut taa_jitters = BTreeSet::new();
        let mut temporal_camera = None;
        for frame_index in 0..8 {
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
            let before = self.state.clone();
            let mut first = None;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(WIDTH as f32, HEIGHT as f32),
                    )),
                    time: Some(f64::from(self.frame) / 60.0),
                    predicted_dt: 1.0 / 60.0,
                    focused: true,
                    ..Default::default()
                },
                |root| {
                    let mut state = before.clone();
                    let output = ui::draw(
                        root,
                        &mut state,
                        UiInput {
                            document: &session.document,
                            selection: session.selected.as_deref(),
                            path: session.path.as_deref(),
                            dirty: session.is_dirty(),
                            busy: false,
                            playing: false,
                            can_undo: session.can_undo(),
                            can_redo: session.can_redo(),
                            error: None,
                            preview: None,
                        },
                    );
                    if first.is_none() {
                        first = Some((state, output));
                    }
                },
            );
            let (state, ui_output) = first.ok_or("editor draw pass")?;
            self.state = state;
            assert!(
                ui_output.actions.is_empty(),
                "idle editor UI emitted an action"
            );
            assert!(
                self.state.pending_panels().is_empty(),
                "idle editor UI created a draft"
            );
            self.viewport.update(
                loaded,
                if material {
                    None
                } else {
                    session.selected.as_deref()
                },
                &session.document,
                &self.context,
                ui_output.viewport,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            self.content = self.viewport.content_rect().unwrap_or(ui_output.viewport);
            if (material || self.state.camera_view == CameraView::ActiveScene)
                && let Some(aspect) = aspect
            {
                assert!(
                    (self.content.aspect_ratio() - aspect).abs() < 0.002,
                    "authored camera aspect was stretched"
                );
            }
            let camera = self
                .viewport
                .render_camera()
                .ok_or("viewport render camera")?;
            if camera.aa_mode.is_taa() {
                taa_jitters.insert((camera.jitter.x.to_bits(), camera.jitter.y.to_bits()));
                if let Some(identity) = temporal_camera {
                    assert_eq!(
                        camera.camera_id, identity,
                        "panel camera identity changed during TAA"
                    );
                }
                temporal_camera = Some(camera.camera_id);
                if frame_index > 0 {
                    assert_eq!(
                        camera.camera_cut, 0,
                        "an unchanged panel camera rejected TAA history every frame"
                    );
                }
            }
            let primitives = self
                .context
                .tessellate(output.shapes, output.pixels_per_point);
            let device = self.engine.renderer.device().ok_or("device")?;
            let queue = self.engine.renderer.queue().ok_or("queue")?;
            for (id, delta) in &output.textures_delta.set {
                self.ui_renderer.update_texture(device, queue, *id, delta);
            }
            self.ui_renderer
                .update_buffers(device, queue, &primitives, &self.screen);
            let time = self.engine.frame_time();
            self.engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("headless composition")?
                .add_custom_pass(HookStage::AfterPostProcess, |graph, blackboard| {
                    let surface_out = graph.add_pass("Workbench smoke UI", |builder| {
                        let target = builder
                            .mutate_texture(blackboard.surface_out, "Workbench smoke surface");
                        (
                            CaptureUiNode {
                                renderer: &self.ui_renderer,
                                primitives: &primitives,
                                screen: &self.screen,
                                target,
                            },
                            target,
                        )
                    });
                    GraphBlackboard {
                        surface_out,
                        ..blackboard
                    }
                })
                .render();
            for id in &output.textures_delta.free {
                self.ui_renderer.free_texture(id);
            }
            self.frame += 1;
        }
        if temporal_camera.is_some() {
            assert!(
                taa_jitters.len() > 3,
                "panel camera did not advance the TAA jitter sequence"
            );
            println!(
                "TAA continuity: {} unique jitter offsets over 8 rendered frames, stable camera identity and no repeated camera cuts.",
                taa_jitters.len()
            );
        }
        let pixels = self.engine.readback_pixels()?;
        let colors: BTreeSet<_> = self
            .sample_offsets()
            .map(|offset| [pixels[offset], pixels[offset + 1], pixels[offset + 2]])
            .collect();
        let directory = std::env::current_dir()?.join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join(format!("editor-workbench-{label}.png"));
        image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        println!(
            "{} viewport={:?} sampled_colors={}",
            path.display(),
            self.content,
            colors.len()
        );
        if label.starts_with("lighting-") || (require_variation && colors.len() <= 16) {
            println!(
                "Stage {label}: ambient={:?}, IBL_source={} intensity={}, exposure={}, first_colors={:?}",
                loaded.scene.environment.ambient,
                loaded.scene.environment.source_env_map.is_some(),
                loaded.scene.environment.intensity,
                loaded.scene.tone_mapping.uniforms().exposure,
                colors.iter().take(8).collect::<Vec<_>>(),
            );
        }
        assert!(
            !require_variation || colors.len() > 16,
            "stage '{label}' has only {} sampled viewport colors; saved {} for inspection",
            colors.len(),
            path.display(),
        );
        Ok(pixels)
    }

    fn sample_offsets(&self) -> impl Iterator<Item = usize> {
        let rect = self.content.shrink(25.0);
        (rect.top() as u32..rect.bottom() as u32)
            .step_by(4)
            .flat_map(move |y| {
                (rect.left() as u32..rect.right() as u32)
                    .step_by(4)
                    .map(move |x| ((y * WIDTH + x) * 4) as usize)
            })
    }

    fn assert_pixels_changed(&self, before: &[u8], after: &[u8]) {
        let mut count = 0;
        let mut changed = 0;
        for offset in self.sample_offsets() {
            count += 1;
            if (0..3)
                .map(|channel| {
                    i32::from(before[offset + channel]).abs_diff(i32::from(after[offset + channel]))
                })
                .sum::<u32>()
                > 24
            {
                changed += 1;
            }
        }
        assert!(
            changed > count / 30,
            "changing actual material parameters did not alter the rendered sphere: {changed}/{count}"
        );
        println!("Material parameter change affected {changed}/{count} sampled viewport pixels.");
    }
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
            .expect("workbench UI color target");
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("workbench smoke egui"),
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
