//! GPU parity for the remaining native showcase rigs and their saved projects.
//! Run the built executable with optional filter and output directory arguments.
//! Example: showcase_remaining_parity.exe lumen target/lumen-parity

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use myth::assets::{AssetServer, GltfLoader};
use myth::gizmos::{GizmoMode, GizmoSpace};
use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::resources::Input;
use myth_editor::viewport::camera::CameraAspect;
use myth_editor::viewport::camera::CameraView;
use myth_editor::scene::session::EditorSession;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_editor::viewport::controller::Viewport;
use myth_editor::scene::workflow;
use myth_scene_io::{LoadedScene, SceneDocument};
use showcase::editor_support::lumen::LumenRenderer;
use showcase::{grove, lantern, lumen, lumen_gpu, prism};

type Outcome<T> = Result<T, Box<dyn Error>>;
type NativeUpdate = Box<dyn FnMut(&mut Scene, f32)>;
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

#[derive(Clone, Copy)]
enum Case {
    Prism(prism::VisualPreset),
    Lantern(lantern::VisualPreset),
    Grove,
    GroveFormed,
    GrovePoints,
    Lumen(lumen::VisualPreset, bool, bool),
}

impl Case {
    fn slug(self) -> &'static str {
        match self {
            Self::Prism(prism::VisualPreset::Day) => "prism-day",
            Self::Prism(prism::VisualPreset::Dusk) => "prism-dusk",
            Self::Lantern(lantern::VisualPreset::Night) => "lantern-night-guide",
            Self::Lantern(lantern::VisualPreset::Dawn) => "lantern-dawn-guide",
            Self::Grove => "grove-reveal",
            Self::GroveFormed => "grove-formed",
            Self::GrovePoints => "grove-points",
            Self::Lumen(lumen::VisualPreset::Afterglow, _, _) => "lumen-afterglow",
            Self::Lumen(_, false, _) => "lumen-tide-unlit",
            Self::Lumen(_, _, false) => "lumen-tide-no-bloom",
            Self::Lumen(..) => "lumen-tide",
        }
    }

    async fn document(self, root: &Path) -> Outcome<SceneDocument> {
        let mut document = match self {
            Self::Prism(preset) => showcase_scenes::prism::build(root, preset).await?,
            Self::Lantern(preset) => showcase_scenes::lantern::build(root, preset).await?,
            Self::Grove => showcase_scenes::grove::build(root).await?,
            Self::GroveFormed => {
                showcase_scenes::build(root, showcase_scenes::ShowcasePreset::GroveFormed).await?
            }
            Self::GrovePoints => {
                showcase_scenes::build(root, showcase_scenes::ShowcasePreset::GrovePoints).await?
            }
            Self::Lumen(preset, lights, bloom) => {
                showcase_scenes::lumen::build(root, preset, lights, bloom).await?
            }
        };
        if let Self::Lantern(_) = self {
            // Exercise the complete animated guide instead of the settled
            // six-second poster chosen for opening an editor demonstration.
            document.behaviors[0].params["start_time"] = 0.0.into();
            document.behaviors[0].params["loop_sequence"] = true.into();
        }
        Ok(document)
    }
}

struct NativeScene {
    scene: Scene,
    assets: AssetServer,
    update: NativeUpdate,
    field: Option<lumen_gpu::GpuLightField>,
    lights: bool,
    preset: u32,
    emitters: Option<NodeHandle>,
}

fn main() -> Outcome<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _guard = runtime.enter();
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let filter = arguments.first().map_or("all", String::as_str);
    let destination = arguments
        .get(1)
        .map(std::path::PathBuf::from)
        .unwrap_or(std::env::current_dir()?.join("target/editor-showcase-remaining-parity"));
    std::fs::create_dir_all(&destination)?;
    let root = showcase_scenes::bundled_asset_root();
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        showcase_scenes::reference_renderer_settings(),
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
    let context = egui::Context::default();
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
    let _ = context.run_ui(
        egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        },
        |_| {},
    );
    let cases = [
        Case::Prism(prism::VisualPreset::Day),
        Case::Prism(prism::VisualPreset::Dusk),
        Case::Lantern(lantern::VisualPreset::Night),
        Case::Lantern(lantern::VisualPreset::Dawn),
        Case::Grove,
        Case::GroveFormed,
        Case::GrovePoints,
        Case::Lumen(lumen::VisualPreset::Tide, true, true),
        Case::Lumen(lumen::VisualPreset::Afterglow, true, true),
        Case::Lumen(lumen::VisualPreset::Tide, false, true),
        Case::Lumen(lumen::VisualPreset::Tide, true, false),
    ];
    let mut passed = 0;
    for case in cases
        .into_iter()
        .filter(|case| filter == "all" || case.slug().contains(filter))
    {
        println!("Preparing {}", case.slug());
        engine
            .renderer
            .set_clustered_shading_mode(if matches!(case, Case::Lumen(..)) {
                ClusteredShadingMode::ForceOn
            } else {
                RendererSettings::default().clustered_shading
            });
        let mut native = pollster::block_on(native_scene(&root, case, &mut engine.renderer))?;
        let document = pollster::block_on(case.document(&root))?;
        let session = EditorSession::from_document(document.clone(), root.clone(), None)?;
        let path = destination.join(format!("{}.mythscene", case.slug()));
        let (saved, _) = pollster::block_on(workflow::save(session, path.clone()))?;
        let (reopened, _) = pollster::block_on(workflow::open(path))?;
        assert_eq!(saved.document, reopened.document);
        let mut authored = pollster::block_on(workflow::instantiate_preview(&document, &root))?;
        let mut restored = pollster::block_on(workflow::instantiate_preview(
            &reopened.document,
            &reopened.asset_base,
        ))?;
        let mut author_view = scene_view();
        let mut restored_view = scene_view();
        let mut author_gpu = LumenRenderer::default();
        let mut restored_gpu = LumenRenderer::default();
        let mut initial: Option<Vec<u8>> = None;
        for (sample, time, dt) in [("0s", 0.0, 0.0), ("1s", 1.0, 1.0)] {
            native.scene.update(&Input::default(), dt);
            (native.update)(&mut native.scene, time);
            if let Some(field) = &mut native.field {
                field.update_assets(&native.assets, time, native.preset);
            }
            authored.scene.update(&Input::default(), dt);
            restored.scene.update(&Input::default(), dt);
            let native_pixels = capture_native(&mut engine, &mut native)?;
            if sample == "0s" && matches!(case, Case::Lumen(..)) {
                engine
                    .renderer
                    .set_clustered_shading_mode(RendererSettings::default().clustered_shading);
            }
            let author_pixels = capture_editor(
                &mut engine,
                &context,
                &mut author_view,
                &document,
                &mut authored,
                &mut author_gpu,
            )?;
            let restored_pixels = capture_editor(
                &mut engine,
                &context,
                &mut restored_view,
                &reopened.document,
                &mut restored,
                &mut restored_gpu,
            )?;
            for (kind, pixels) in [
                ("native", &native_pixels),
                ("editor", &author_pixels),
                ("reopened", &restored_pixels),
            ] {
                image::save_buffer(
                    destination.join(format!("{}-{sample}-{kind}.png", case.slug())),
                    pixels,
                    WIDTH,
                    HEIGHT,
                    image::ColorType::Rgba8,
                )?;
            }
            compare(
                &format!("{} {sample} native/editor", case.slug()),
                &native_pixels,
                &author_pixels,
            )?;
            compare(
                &format!("{} {sample} editor/reopened", case.slug()),
                &author_pixels,
                &restored_pixels,
            )?;
            if let Some(before) = initial.as_ref() {
                if !matches!(case, Case::GroveFormed | Case::GrovePoints) {
                    assert_motion(case.slug(), before, &author_pixels)?;
                }
            } else {
                initial = Some(author_pixels);
            }
        }
        if matches!(case, Case::Lumen(lumen::VisualPreset::Tide, true, true)) {
            let transform = myth_scene_io::TransformDocument {
                translation: [0.4, 0.25, -0.6],
                rotation: Quat::from_rotation_y(0.2).to_array(),
                scale: [0.9; 3],
            };
            let native_emitters = native.emitters.ok_or("native emitter node")?;
            native.scene.edit_node_transform(native_emitters, |value| {
                *value = transform
                    .to_runtime()
                    .expect("valid moved emitter transform");
            });
            native.scene.prepare_render();
            native
                .field
                .as_mut()
                .ok_or("native GPU field")?
                .set_world_transform(Mat4::from(
                    native
                        .scene
                        .world_transform(native_emitters)
                        .ok_or("native emitter world transform")?,
                ));
            let mut moved = document.clone();
            moved
                .nodes
                .iter_mut()
                .find(|node| node.id == showcase_scenes::lumen::EMITTER_NODE)
                .ok_or("authored emitter node")?
                .transform = transform;
            let session = EditorSession::from_document(moved.clone(), root.clone(), None)?;
            let path = destination.join("lumen-tide-transformed.mythscene");
            let (saved, _) = pollster::block_on(workflow::save(session, path.clone()))?;
            let (reopened, _) = pollster::block_on(workflow::open(path))?;
            assert_eq!(saved.document, reopened.document);
            let mut authored_moved =
                pollster::block_on(workflow::instantiate_preview(&moved, &root))?;
            let mut restored_moved = pollster::block_on(workflow::instantiate_preview(
                &reopened.document,
                &reopened.asset_base,
            ))?;
            authored_moved.scene.update(&Input::default(), 1.0);
            restored_moved.scene.update(&Input::default(), 1.0);
            let native_pixels = capture_native(&mut engine, &mut native)?;
            let author_pixels = capture_editor(
                &mut engine,
                &context,
                &mut author_view,
                &moved,
                &mut authored_moved,
                &mut author_gpu,
            )?;
            let restored_pixels = capture_editor(
                &mut engine,
                &context,
                &mut restored_view,
                &reopened.document,
                &mut restored_moved,
                &mut restored_gpu,
            )?;
            for (kind, pixels) in [
                ("native", &native_pixels),
                ("editor", &author_pixels),
                ("reopened", &restored_pixels),
            ] {
                image::save_buffer(
                    destination.join(format!("lumen-tide-transformed-{kind}.png")),
                    pixels,
                    WIDTH,
                    HEIGHT,
                    image::ColorType::Rgba8,
                )?;
            }
            compare(
                "Lumen emitter transformed native/editor",
                &native_pixels,
                &author_pixels,
            )?;
            compare(
                "Lumen emitter transformed editor/reopened",
                &author_pixels,
                &restored_pixels,
            )?;
        }
        if matches!(case, Case::Lumen(..)) {
            assert_eq!(
                engine.renderer.settings().clustered_shading,
                ClusteredShadingMode::ForceOn
            );
            author_gpu.prepare(&mut engine.renderer, &Scene::new(), &authored.assets)?;
            assert_eq!(
                engine.renderer.settings().clustered_shading,
                RendererSettings::default().clustered_shading,
                "leaving a Lumen scene must restore the user's renderer routing preference"
            );
        }
        passed += 1;
    }
    if passed == 0 {
        return Err(format!("No showcase parity case matches '{filter}'").into());
    }
    println!(
        "{passed} original showcase variants match editor and saved/reopened scenes at 0s and 1s. Evidence: {}",
        destination.display()
    );
    Ok(())
}

async fn native_scene(
    root: &Path,
    case: Case,
    renderer: &mut myth::Renderer,
) -> Outcome<NativeScene> {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let (model, environment) = match case {
        Case::Prism(_) => (prism::MODEL_FILE, prism::ENV_FILE),
        Case::Lantern(_) => (lantern::MODEL_FILE, lantern::ENV_FILE),
        Case::Grove | Case::GroveFormed | Case::GrovePoints => (grove::MODEL_FILE, grove::ENV_FILE),
        Case::Lumen(..) => (lumen::MODEL_FILE, lumen::ENV_FILE),
    };
    let environment = assets
        .load_hdr_texture_async(root.join(environment))
        .await?;
    let prefab = GltfLoader::load_async(root.join(model), assets.clone()).await?;
    let model = scene.instantiate(&prefab);
    scene.update_subtree(model);
    let mut field = None;
    let mut lights = true;
    let mut palette = 0;
    let mut emitter_node = None;
    let update: NativeUpdate = match case {
        Case::Prism(preset) => {
            let glass = prism::GlassMaterials::from_assets(&assets);
            glass.apply(&mut scene, true)?;
            let rig =
                prism::FolioRig::new(&mut scene, environment, WIDTH as f32 / HEIGHT as f32, false);
            rig.apply(&mut scene, preset, false);
            prism::play_animation(&mut scene, model, 0.0)?;
            Box::new(|_, _| {})
        }
        Case::Lantern(preset) => {
            let materials = lantern::CourtMaterials::from_assets(&assets);
            let mut rig = lantern::CourtRig::new(
                &mut scene,
                environment,
                WIDTH as f32 / HEIGHT as f32,
                false,
                materials,
            );
            rig.bind(&mut scene)?;
            rig.apply(&mut scene, preset, false);
            Box::new(move |scene, time| rig.animate(scene, preset, time, true))
        }
        Case::Grove | Case::GroveFormed | Case::GrovePoints => {
            let canopy = assets.gaussian_assets.add(grove::load_canopy(
                &std::fs::read(root.join(grove::SURFELS_FILE))?,
                false,
            )?);
            let rig = grove::GroveRig::new(
                &mut scene,
                environment,
                canopy,
                WIDTH as f32 / HEIGHT as f32,
                false,
                false,
            );
            let reveal = matches!(case, Case::Grove);
            let points = matches!(case, Case::GrovePoints);
            Box::new(move |scene, time| {
                let progress = if reveal {
                    time / grove::REVEAL_SECONDS
                } else {
                    1.0
                };
                rig.present(scene, progress, points);
            })
        }
        Case::Lumen(preset, local_lights, bloom) => {
            let rig =
                lumen::LumenRig::new(&mut scene, environment, WIDTH as f32 / HEIGHT as f32, false);
            rig.apply(&mut scene, preset, false, bloom);
            let geometry = assets
                .geometries
                .add(lumen_gpu::emitter_geometry(lumen_gpu::DESKTOP_LIGHT_COUNT));
            let material = assets
                .materials
                .add(lumen_gpu::emitter_material(lumen_gpu::DESKTOP_LIGHT_COUNT));
            let emitters = scene.add_mesh(Mesh::new(geometry, material));
            emitter_node = Some(emitters);
            scene.edit_node(emitters).set_shadows(false, false);
            field = Some(lumen_gpu::GpuLightField::for_material(
                renderer,
                material,
                lumen_gpu::DESKTOP_LIGHT_COUNT,
            ));
            lights = local_lights;
            palette = preset.index();
            Box::new(|_, _| {})
        }
    };
    scene.prepare_render();
    Ok(NativeScene {
        scene,
        assets,
        update,
        field,
        lights,
        preset: palette,
        emitters: emitter_node,
    })
}

fn scene_view() -> Viewport {
    let mut view = Viewport::default();
    view.set_camera_view(CameraView::ActiveScene);
    view.set_camera_aspect(CameraAspect::Fixed);
    view
}

fn capture_native(engine: &mut Engine, native: &mut NativeScene) -> Outcome<Vec<u8>> {
    let camera = native.scene.active_camera.ok_or("native camera")?;
    native.scene.cameras[camera].set_viewport_size(WIDTH as f32, HEIGHT as f32);
    for _ in 0..8 {
        native.assets.process_loading_events();
        native.scene.prepare_render();
        let camera = native
            .scene
            .cameras
            .get_mut(camera)
            .ok_or("native camera")?;
        camera.step_frame();
        let camera = camera.extract_render_camera();
        if let Some(field) = &native.field {
            field.upload(&engine.renderer);
        }
        let time = engine.frame_time();
        let frame = engine
            .renderer
            .begin_frame(&mut native.scene, camera, &native.assets, time)
            .ok_or("native render frame")?;
        match &native.field {
            Some(field) => field.inject(frame, native.lights).render(),
            None => frame.render(),
        }
    }
    Ok(engine.readback_pixels()?)
}

fn capture_editor(
    engine: &mut Engine,
    context: &egui::Context,
    viewport: &mut Viewport,
    document: &SceneDocument,
    loaded: &mut LoadedScene,
    gpu: &mut LumenRenderer,
) -> Outcome<Vec<u8>> {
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
        loaded.scene.clear_helper_batches();
        let camera = viewport.render_camera().ok_or("editor scene camera")?;
        gpu.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)?;
        let time = engine.frame_time();
        let frame = engine
            .renderer
            .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
            .ok_or("editor render frame")?;
        gpu.inject(frame).render();
    }
    Ok(engine.readback_pixels()?)
}

fn compare(label: &str, reference: &[u8], candidate: &[u8]) -> Outcome<()> {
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
        "{label}: RGB MAE {mae:.5}/255; pixels >12 mean RGB {fraction:.5}; colors {}",
        colors.len()
    );
    if colors.len() < 128 || mae > 2.0 || fraction > 0.01 {
        return Err(
            format!("{label}: visual parity failed (MAE {mae:.4}, changed {fraction:.4})").into(),
        );
    }
    Ok(())
}

fn assert_motion(label: &str, before: &[u8], after: &[u8]) -> Outcome<()> {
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
    println!("{label}: motion changed {changed}/{pixels} pixels");
    if changed < pixels / 2000 {
        return Err(format!("{label}: no visible simulation motion at 1s").into());
    }
    Ok(())
}
