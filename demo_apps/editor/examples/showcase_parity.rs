//! Compare the original showcase runtime against editor scene-camera previews,
//! then save/reopen through the normal editor workflow and compare again.
//! Run: CARGO_INCREMENTAL=0 cargo run -p myth_editor --release --example showcase_parity

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use myth::assets::{AssetServer, GltfLoader};
use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::{Engine, RendererInitConfig, Scene, SceneExt};
use myth::resources::Input;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::demo_support::scenes::ShowcasePreset;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraView;
use myth_editor::viewport::controller::Viewport;
use myth_scene_io::{
    CameraDocument, LightDocument, LoadedScene, SceneDocument, SceneSettingsDocument,
};
use showcase::{orrery, portrait};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;

fn main() -> Result<(), Box<dyn Error>> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _guard = runtime.enter();
    let root = showcase_scenes::bundled_asset_root();
    let destination = std::env::current_dir()?.join("target/editor-showcase-parity");
    std::fs::create_dir_all(&destination)?;
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        showcase_scenes::reference_renderer_settings(),
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
    assert_eq!(engine.renderer.settings().anisotropy_clamp, 4);
    let context = egui::Context::default();
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
    let _ = context.run_ui(
        egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        },
        |_| {},
    );
    for &preset in myth_editor::demo_support::scenes::ShowcaseProject::Portrait
        .presets()
        .iter()
        .chain(myth_editor::demo_support::scenes::ShowcaseProject::Orrery.presets())
    {
        println!("Preparing {}", preset.label());
        let (mut native, assets) = pollster::block_on(native_scene(&root, preset))?;
        let document = pollster::block_on(showcase_scenes::build(&root, preset))?;
        let session = EditorSession::from_document(document.clone(), root.clone(), None)?;
        let path = destination.join(format!("{}.mythscene", preset.slug()));
        let (saved, _) = pollster::block_on(workflow::save(session, path.clone()))?;
        let (reopened, _) = pollster::block_on(workflow::open(path))?;
        assert_eq!(saved.document, reopened.document);
        let mut authored = pollster::block_on(workflow::instantiate_preview(&document, &root))?;
        let mut restored = pollster::block_on(workflow::instantiate_preview(
            &reopened.document,
            &reopened.asset_base,
        ))?;
        assert_settings(&native, &assets, &document, &authored)?;
        assert_settings(&native, &assets, &reopened.document, &restored)?;
        let mut author_view = scene_view();
        let mut restored_view = scene_view();
        let mut initial_native: Option<Vec<u8>> = None;
        let mut initial_editor: Option<Vec<u8>> = None;
        for (sample, dt) in [("0s", 0.0), ("1s", 1.0)] {
            native.update(&Input::default(), dt);
            authored.scene.update(&Input::default(), dt);
            restored.scene.update(&Input::default(), dt);
            let native_pixels = capture_native(&mut engine, &mut native, &assets)?;
            let author_pixels = capture_editor(
                &mut engine,
                &context,
                &mut author_view,
                &document,
                &mut authored,
            )?;
            let restored_pixels = capture_editor(
                &mut engine,
                &context,
                &mut restored_view,
                &reopened.document,
                &mut restored,
            )?;
            for (kind, pixels) in [
                ("native", &native_pixels),
                ("editor", &author_pixels),
                ("reopened", &restored_pixels),
            ] {
                image::save_buffer(
                    destination.join(format!("{}-{sample}-{kind}.png", preset.slug())),
                    pixels,
                    WIDTH,
                    HEIGHT,
                    image::ColorType::Rgba8,
                )?;
            }
            compare(
                &format!("{} {sample}: original showcase vs editor", preset.label()),
                &native_pixels,
                &author_pixels,
            )?;
            compare(
                &format!("{} {sample}: editor vs saved/reopened", preset.label()),
                &author_pixels,
                &restored_pixels,
            )?;
            if let (Some(native_before), Some(editor_before)) = (&initial_native, &initial_editor) {
                assert_motion(preset.label(), native_before, &native_pixels)?;
                assert_motion(preset.label(), editor_before, &author_pixels)?;
            } else {
                initial_native = Some(native_pixels);
                initial_editor = Some(author_pixels);
            }
        }
    }
    editor_free_camera(&mut engine, &context, &destination)?;
    println!(
        "All six showcase presets match native rendering before and after save/reopen at 0s and 1s. Evidence: {}",
        destination.display()
    );
    Ok(())
}

/// Editor navigation uses project preferences and its own temporal camera;
/// changing those preferences must never rewrite the authored scene camera.
fn editor_free_camera(
    engine: &mut Engine,
    context: &egui::Context,
    destination: &Path,
) -> Result<(), Box<dyn Error>> {
    use myth_editor::viewport::settings::EditorCameraSettings;
    use myth_scene_io::{AntiAliasingDocument, BackgroundDocument};

    let base = std::env::current_dir()?;
    let mut document = EditorSession::new(base.clone())?.document;
    document.settings.background = BackgroundDocument::Color {
        color: [0.0, 0.0, 0.0, 1.0],
    };
    document.settings.background_uniforms.color_top = [0.0, 0.0, 0.0, 1.0];
    document.settings.background_uniforms.color_bottom = [0.0, 0.0, 0.0, 1.0];
    let authored_id = document
        .active_camera
        .clone()
        .ok_or("fixture active camera")?;
    let authored_camera = document
        .nodes
        .iter_mut()
        .find(|node| node.id == authored_id)
        .and_then(|node| node.camera.as_mut())
        .ok_or("fixture camera component")?;
    authored_camera.anti_aliasing = AntiAliasingDocument::Taa {
        feedback_weight: 0.9,
        sharpen_intensity: 0.15,
    };
    let authored_camera = authored_camera.clone();
    let mut loaded = pollster::block_on(workflow::instantiate_document(&document, &base))?;
    let authored_handle = loaded.bindings.nodes[&authored_id];
    let authored_private_state = format!("{:?}", loaded.scene.cameras[authored_handle]);
    let mut viewport = Viewport::default();
    viewport.set_camera_view(CameraView::Editor);
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));

    for (label, settings, taa) in [
        ("inherit-taa", EditorCameraSettings::default(), true),
        (
            "override-msaa4",
            EditorCameraSettings {
                inherit_scene_aa: false,
                anti_aliasing: AntiAliasingDocument::Msaa { samples: 4 },
                ..Default::default()
            },
            false,
        ),
    ] {
        viewport.set_editor_camera_settings(settings);
        let mut identity = None;
        let mut jitters = BTreeSet::new();
        for frame in 0..8 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(rect),
                    focused: true,
                    time: Some(f64::from(frame) / 60.0),
                    ..Default::default()
                },
                |_| {},
            );
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
            viewport.update(
                &mut loaded,
                None,
                &document,
                context,
                rect,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            // Count rendered geometry, excluding grid or other helper overlays.
            loaded.scene.clear_helper_batches();
            let camera = viewport.render_camera().ok_or("editor free camera")?;
            assert_eq!(
                camera.camera_cut,
                u32::from(frame == 0),
                "{label}: repeated temporal cut"
            );
            assert_eq!(camera.aa_mode.is_taa(), taa);
            if !taa {
                assert_eq!(camera.aa_mode.msaa_sample_count(), 4);
                assert_eq!(camera.jitter, glam::Vec2::ZERO);
            }
            if let Some(previous) = identity {
                assert_eq!(
                    camera.camera_id, previous,
                    "{label}: camera identity changed"
                );
            }
            identity = Some(camera.camera_id);
            jitters.insert((camera.jitter.x.to_bits(), camera.jitter.y.to_bits()));
            let time = engine.frame_time();
            engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("editor free-camera frame")?
                .render();
            assert_eq!(
                CameraDocument::from_runtime(&loaded.scene.cameras[authored_handle])?,
                authored_camera
            );
            assert_eq!(
                format!("{:?}", loaded.scene.cameras[authored_handle]),
                authored_private_state
            );
        }
        assert_eq!(jitters.len(), if taa { 8 } else { 1 });
        let pixels = engine.readback_pixels()?;
        image::save_buffer(
            destination.join(format!("editor-free-camera-{label}.png")),
            &pixels,
            WIDTH,
            HEIGHT,
            image::ColorType::Rgba8,
        )?;
        let colors: BTreeSet<_> = pixels
            .chunks_exact(4)
            .map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        let lit = pixels
            .chunks_exact(4)
            .filter(|pixel| u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2]) > 30)
            .count();
        assert!(
            colors.len() > 128 && lit > pixels.len() / 4 / 100,
            "{label}: no rendered geometry on the black background"
        );
        println!(
            "Editor free camera {label}: 8 stable frames, {} distinct jitters, {} scene colors, {lit} lit pixels; authored camera unchanged",
            jitters.len(),
            colors.len()
        );
    }
    Ok(())
}

fn assert_settings(
    native: &Scene,
    assets: &AssetServer,
    document: &SceneDocument,
    loaded: &LoadedScene,
) -> Result<(), Box<dyn Error>> {
    let settings = SceneSettingsDocument::capture(native, |handle| {
        if native.environment.source_env_map
            == Some(myth::resources::texture::TextureSource::Asset(handle))
        {
            Ok("showcase/environment".into())
        } else if native.tone_mapping.lut_texture == Some(handle) {
            Ok("showcase/lut".into())
        } else {
            Err(myth_scene_io::SceneIoError::Invalid(
                "Unexpected showcase texture binding".into(),
            ))
        }
    })?;
    assert_eq!(
        settings, document.settings,
        "environment/post-process settings diverged from showcase rig"
    );
    let native_camera = native.active_camera.ok_or("native camera")?;
    let editor_camera = loaded.scene.active_camera.ok_or("editor camera")?;
    assert_eq!(
        CameraDocument::from_runtime(&native.cameras[native_camera])?,
        CameraDocument::from_runtime(&loaded.scene.cameras[editor_camera])?
    );
    let native_lights: Vec<_> = ["key", "fill", "rim"]
        .into_iter()
        .map(|role| {
            let node = native
                .find_node_by_name(&format!("parity/{role}"))
                .expect("reference rig light");
            LightDocument::from_runtime(&native.lights[node])
        })
        .collect::<Result<_, _>>()?;
    // Scene IO installs stable node IDs in document order, which need not match
    // the original rig's key/fill/rim allocation order.
    let editor_lights: Vec<_> = ["key", "fill", "rim"]
        .into_iter()
        .map(|role| {
            let node = loaded.bindings.nodes[&format!("showcase/light/{role}")];
            LightDocument::from_runtime(&loaded.scene.lights[node])
        })
        .collect::<Result<_, _>>()?;
    assert_eq!(
        native_lights, editor_lights,
        "light/shadow settings diverged from showcase rig"
    );
    if native.ssss.enabled {
        let native_skin = native
            .find_node_by_name("Object_9")
            .ok_or("native skin mesh")?;
        let native_material = assets
            .materials
            .get(native.meshes[native_skin].material)
            .ok_or("native skin material")?;
        let native_profile = native_material
            .as_physical()
            .ok_or("physical native skin")?
            .sss_id()
            .ok_or("native skin SSS binding")?;
        let editor_profile = loaded.bindings.assets.sss_profiles["showcase/skin"];
        // Imported materials retain a Gltf { overrides: Physical(...) }
        // document wrapper. Assert the realized skin mesh's actual binding,
        // rather than mistaking the wrapper for a different material type.
        let editor_skin = loaded
            .scene
            .find_node_by_name("Object_9")
            .ok_or("editor skin mesh")?;
        let editor_material = loaded
            .assets
            .materials
            .get(loaded.scene.meshes[editor_skin].material)
            .ok_or("editor skin material")?;
        assert_eq!(
            editor_material
                .as_physical()
                .ok_or("physical editor skin")?
                .sss_id(),
            Some(editor_profile)
        );
        assert_eq!(
            assets.sss_registry.read().get(native_profile),
            loaded.assets.sss_registry.read().get(editor_profile)
        );
    }
    if let Some(lut) = native.tone_mapping.lut_texture {
        assert_eq!(
            assets.textures.get(lut).ok_or("native LUT")?.view_dimension,
            wgpu::TextureViewDimension::D3
        );
        let loaded_lut = loaded.bindings.assets.textures["showcase/lut"];
        assert_eq!(
            loaded
                .assets
                .textures
                .get(loaded_lut)
                .ok_or("editor LUT")?
                .view_dimension,
            wgpu::TextureViewDimension::D3
        );
    }
    Ok(())
}

fn assert_motion(label: &str, before: &[u8], after: &[u8]) -> Result<(), Box<dyn Error>> {
    let changed = before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(a, b)| {
            (0..3)
                .map(|channel| u32::from(a[channel].abs_diff(b[channel])))
                .sum::<u32>()
                > 9
        })
        .count();
    let pixels = before.len() / 4;
    println!("{label}: animation changed {changed}/{pixels} pixels between 0s and 1s");
    if changed < pixels / 2000 {
        return Err(format!("{label}: animation has no visible motion at 1s").into());
    }
    Ok(())
}

fn scene_view() -> Viewport {
    let mut view = Viewport::default();
    view.set_camera_view(CameraView::ActiveScene);
    view.set_camera_aspect(CameraAspect::Fixed);
    view
}

async fn native_scene(
    root: &Path,
    preset: ShowcasePreset,
) -> Result<(Scene, AssetServer), Box<dyn Error>> {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    match preset {
        ShowcasePreset::PortraitCinematic
        | ShowcasePreset::PortraitStudio
        | ShowcasePreset::PortraitDaylight => {
            let preset = match preset {
                ShowcasePreset::PortraitCinematic => portrait::VisualPreset::Cinematic,
                ShowcasePreset::PortraitStudio => portrait::VisualPreset::Studio,
                _ => portrait::VisualPreset::Daylight,
            };
            let mut config = portrait::build_presets(false)[&preset].clone();
            if let Some(filename) = config.hdr_filename {
                config.hdr_handle = Some(
                    assets
                        .load_hdr_texture_async(root.join("envs").join(filename))
                        .await?,
                );
            }
            if let Some(filename) = config.lut_filename {
                config.lut_handle = Some(
                    assets
                        .load_lut_texture_async(root.join("luts").join(filename))
                        .await?,
                );
            }
            let rig = portrait::PortraitRig::new(&mut scene, WIDTH as f32 / HEIGHT as f32, false);
            rig.apply(&mut scene, &config);
            for (node, role) in rig.lights.into_iter().zip(["key", "fill", "rim"]) {
                scene.set_name(node, &format!("parity/{role}"));
            }
            let prefab =
                GltfLoader::load_async(root.join(portrait::MODEL_FILE), assets.clone()).await?;
            let model = scene.instantiate(&prefab);
            scene.update_subtree(model);
            portrait::apply_skin_material(&scene, &assets)?;
            portrait::play_animation(&mut scene, model).ok_or("Portrait animation is absent")?;
        }
        ShowcasePreset::OrreryCinematic
        | ShowcasePreset::OrreryStudio
        | ShowcasePreset::OrreryDaylight => {
            let preset = match preset {
                ShowcasePreset::OrreryCinematic => orrery::VisualPreset::Cinematic,
                ShowcasePreset::OrreryStudio => orrery::VisualPreset::Studio,
                _ => orrery::VisualPreset::Daylight,
            };
            let environment = assets
                .load_hdr_texture_async(root.join(orrery::ENV_FILE))
                .await?;
            let rig = orrery::OrreryRig::new(
                &mut scene,
                environment,
                WIDTH as f32 / HEIGHT as f32,
                false,
            );
            rig.apply(&mut scene, preset, false);
            for (node, role) in rig.lights.into_iter().zip(["key", "fill", "rim"]) {
                scene.set_name(node, &format!("parity/{role}"));
            }
            let prefab =
                GltfLoader::load_async(root.join(orrery::MODEL_FILE), assets.clone()).await?;
            let model = scene.instantiate(&prefab);
            scene.update_subtree(model);
            orrery::play_animation(&mut scene, model).ok_or("Orrery animation is absent")?;
        }
        _ => return Err("Use showcase_remaining_parity for this preset".into()),
    }
    scene.prepare_render();
    Ok((scene, assets))
}

fn capture_native(
    engine: &mut Engine,
    scene: &mut Scene,
    assets: &AssetServer,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let camera = scene.active_camera.ok_or("native camera")?;
    scene.cameras[camera].set_viewport_size(WIDTH as f32, HEIGHT as f32);
    for _ in 0..8 {
        assets.process_loading_events();
        scene.prepare_render();
        let camera = scene.cameras.get_mut(camera).ok_or("native camera")?;
        camera.step_frame();
        let camera = camera.extract_render_camera();
        let time = engine.frame_time();
        engine
            .renderer
            .begin_frame(scene, camera, assets, time)
            .ok_or("native render frame")?
            .render();
    }
    Ok(engine.readback_pixels()?)
}

fn capture_editor(
    engine: &mut Engine,
    context: &egui::Context,
    viewport: &mut Viewport,
    document: &SceneDocument,
    loaded: &mut LoadedScene,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
    for _ in 0..8 {
        loaded.assets.process_loading_events();
        loaded.scene.prepare_render();
        viewport.update(
            loaded,
            None,
            document,
            context,
            rect,
            [WIDTH, HEIGHT],
            1.0,
            GizmoMode::Translate,
            GizmoSpace::World,
            false,
        );
        assert_eq!(viewport.content_rect(), Some(rect));
        assert!(viewport.camera_status().is_none());
        let camera = viewport.render_camera().ok_or("editor scene camera")?;
        let time = engine.frame_time();
        engine
            .renderer
            .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
            .ok_or("editor render frame")?
            .render();
    }
    Ok(engine.readback_pixels()?)
}

fn compare(label: &str, reference: &[u8], candidate: &[u8]) -> Result<(), Box<dyn Error>> {
    assert_eq!(reference.len(), candidate.len());
    let mut sum = 0_u64;
    let mut substantial = 0_usize;
    let mut colors = BTreeSet::new();
    for (a, b) in reference.chunks_exact(4).zip(candidate.chunks_exact(4)) {
        colors.insert([a[0], a[1], a[2]]);
        let difference: u32 = (0..3)
            .map(|channel| u32::from(a[channel].abs_diff(b[channel])))
            .sum();
        sum += u64::from(difference);
        substantial += usize::from(difference > 36);
    }
    let pixels = reference.len() / 4;
    let mae = sum as f64 / (pixels * 3) as f64;
    let fraction = substantial as f64 / pixels as f64;
    println!(
        "{label}: mean RGB error {mae:.5}/255, pixels >12 mean RGB {fraction:.5}, colors {}",
        colors.len()
    );
    if colors.len() < 128 || mae > 2.0 || fraction > 0.01 {
        return Err(
            format!("{label}: visual parity failed (MAE {mae:.4}, changed {fraction:.4})").into(),
        );
    }
    Ok(())
}
