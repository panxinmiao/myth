//! Headless GPU acceptance for fields authored through the ordinary editor API.
//! No showcase models or HDRs are loaded. Optional argument: output directory.

use std::error::Error;
use std::path::Path;

use myth::prelude::*;
use myth::render::ClusteredShadingMode;
use myth::resources::Input;
use myth_editor::{gpu_lights, session::EditorSession, workflow};
use myth_gpu_lights::{GpuLightRenderer, Parameters, Pattern};
use myth_scene_io::{
    AssetDocument, BackgroundDocument, CameraDocument, GeometryDocument, LoadedScene,
    MaterialDocument, MeshDocument, NodeDocument, SceneDocument, TransformDocument,
};
use showcase::editor_support::lumen::{LumenParameters, LumenRenderer};

type Outcome<T> = Result<T, Box<dyn Error>>;
const WIDTH: u32 = 800;
const HEIGHT: u32 = 600;

fn main() -> Outcome<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _guard = runtime.enter();
    let destination = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or(std::env::current_dir()?.join("target/gpu-field-authoring"));
    std::fs::create_dir_all(&destination)?;
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            clustered_shading: ClusteredShadingMode::Auto { threshold: 73 },
            ..RendererSettings::default()
        },
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
    let original_clustered_mode = engine.renderer.settings().clustered_shading;
    let mut generic = GpuLightRenderer::default();
    let mut lumen = LumenRenderer::default();
    let base = receiver_scene()?;
    let mut ordinary = load(&base, &destination)?;
    let dark = capture(&mut engine, &mut ordinary, &mut generic, &mut lumen)?;
    save(&destination, "ordinary", &dark)?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        original_clustered_mode
    );
    for pattern in [Pattern::Grid, Pattern::Volume] {
        let parameters = Parameters {
            pattern,
            extent: [6.0, 2.0, 6.0],
            range: 3.0,
            intensity: 2.0,
            motion: 0.5,
            show_emitters: false,
            ..Parameters::default()
        };
        let (document, node) = gpu_lights::create(&base, &parameters)?;
        let mut loaded = load(&document, &destination)?;
        let initial = capture(&mut engine, &mut loaded, &mut generic, &mut lumen)?;
        assert_eq!(
            engine.renderer.settings().clustered_shading,
            ClusteredShadingMode::ForceOn
        );
        different(
            &format!("{pattern:?} illuminates receiver without markers"),
            &initial,
            &dark,
        )?;
        save(&destination, &format!("{pattern:?}-illuminated"), &initial)?;
        let session = EditorSession::from_document(document.clone(), destination.clone(), None)?;
        let path = destination.join(format!("{pattern:?}.mythscene"));
        pollster::block_on(workflow::save(session, path.clone()))?;
        let (_, mut reopened) = pollster::block_on(workflow::open(path))?;
        let reopened_pixels = capture(&mut engine, &mut reopened, &mut generic, &mut lumen)?;
        same(
            &format!("{pattern:?} save/reopen"),
            &initial,
            &reopened_pixels,
        )?;
        loaded.scene.update(&Input::default(), 1.0);
        let animated = capture(&mut engine, &mut loaded, &mut generic, &mut lumen)?;
        different(&format!("{pattern:?} GPU motion"), &initial, &animated)?;
        let behavior = document
            .behaviors
            .iter()
            .find(|behavior| behavior.type_id == myth_gpu_lights::TYPE_ID)
            .unwrap();
        assert!(loaded.scene.set_behavior_enabled(&behavior.id, false));
        loaded.scene.update(&Input::default(), 1.0);
        let frozen = capture(&mut engine, &mut loaded, &mut generic, &mut lumen)?;
        same(
            &format!("{pattern:?} disabled behavior freezes current field"),
            &animated,
            &frozen,
        )?;
        let handle = loaded.bindings.nodes[&node];
        loaded.scene.edit_node(handle).set_visible(false);
        let hidden = capture(&mut engine, &mut loaded, &mut generic, &mut lumen)?;
        same(
            &format!("{pattern:?} hidden node emits no light"),
            &dark,
            &hidden,
        )?;
        assert_eq!(
            engine.renderer.settings().clustered_shading,
            original_clustered_mode
        );
        let off = gpu_lights::update(
            &document,
            &node,
            &Parameters {
                local_lights: false,
                ..parameters.clone()
            },
        )?;
        let mut off = load(&off, &destination)?;
        same(
            &format!("{pattern:?} local illumination disabled"),
            &dark,
            &capture(&mut engine, &mut off, &mut generic, &mut lumen)?,
        )?;
        let changed = gpu_lights::update(
            &document,
            &node,
            &Parameters {
                intensity: 0.25,
                range: 1.25,
                ..parameters.clone()
            },
        )?;
        let mut changed = load(&changed, &destination)?;
        different(
            &format!("{pattern:?} editable intensity and range"),
            &initial,
            &capture(&mut engine, &mut changed, &mut generic, &mut lumen)?,
        )?;
        let markers = gpu_lights::update(
            &document,
            &node,
            &Parameters {
                local_lights: false,
                show_emitters: true,
                ..parameters
            },
        )?;
        let mut markers = load(&markers, &destination)?;
        let marker_pixels = capture(&mut engine, &mut markers, &mut generic, &mut lumen)?;
        different(
            &format!("{pattern:?} visible marker vertex shader"),
            &dark,
            &marker_pixels,
        )?;
        save(
            &destination,
            &format!("{pattern:?}-markers"),
            &marker_pixels,
        )?;
        loaded
            .scene
            .edit_node(handle)
            .set_visible(true)
            .set_position(2.0, 0.5, -1.0)
            .set_scale(0.6);
        let transformed = capture(&mut engine, &mut loaded, &mut generic, &mut lumen)?;
        different(
            &format!("{pattern:?} transformed illumination"),
            &animated,
            &transformed,
        )?;
        save(
            &destination,
            &format!("{pattern:?}-transformed"),
            &transformed,
        )?;
    }
    // Exercise both adapters against one actual Renderer. The departing adapter
    // restores its previous cluster mode before the incoming producer enables it.
    let (mut lumen_document, lumen_node) =
        gpu_lights::create_lumen(&base, &LumenParameters::default())?;
    let mut parent = NodeDocument::new("lumen-field-parent");
    parent.children.push(lumen_node.clone());
    lumen_document.nodes.push(parent);
    lumen_document.roots.retain(|root| root != &lumen_node);
    lumen_document.roots.push("lumen-field-parent".into());
    let (grid_document, _) = gpu_lights::create(&base, &Parameters::default())?;
    let mut lumen_scene = load(&lumen_document, &destination)?;
    let first_lumen = capture(&mut engine, &mut lumen_scene, &mut generic, &mut lumen)?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        ClusteredShadingMode::ForceOn
    );
    let emitter = lumen_scene.bindings.nodes[&lumen_node];
    lumen_scene.scene.edit_node(emitter).set_visible(false);
    same(
        "Lumen hidden node stops light and markers",
        &dark,
        &capture(&mut engine, &mut lumen_scene, &mut generic, &mut lumen)?,
    )?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        original_clustered_mode
    );
    lumen_scene.scene.edit_node(emitter).set_visible(true);
    let parent = lumen_scene.bindings.nodes["lumen-field-parent"];
    lumen_scene.scene.edit_node(parent).set_visible(false);
    same(
        "Lumen ancestor visibility follows the engine's node-local policy",
        &first_lumen,
        &capture(&mut engine, &mut lumen_scene, &mut generic, &mut lumen)?,
    )?;
    lumen_scene.scene.edit_node(parent).set_visible(true);
    same(
        "Lumen visibility restores field",
        &first_lumen,
        &capture(&mut engine, &mut lumen_scene, &mut generic, &mut lumen)?,
    )?;
    let mut grid = load(&grid_document, &destination)?;
    let grid_pixels = capture(&mut engine, &mut grid, &mut generic, &mut lumen)?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        ClusteredShadingMode::ForceOn
    );
    different(
        "Lumen to Grid uses incoming GPU producer",
        &first_lumen,
        &grid_pixels,
    )?;
    let returned = capture(&mut engine, &mut lumen_scene, &mut generic, &mut lumen)?;
    same("Lumen to Grid to Lumen", &first_lumen, &returned)?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        ClusteredShadingMode::ForceOn
    );
    let final_ordinary = capture(&mut engine, &mut ordinary, &mut generic, &mut lumen)?;
    same(
        "departing Lumen leaves ordinary scene unchanged",
        &dark,
        &final_ordinary,
    )?;
    assert_eq!(
        engine.renderer.settings().clustered_shading,
        original_clustered_mode
    );
    save(&destination, "lumen-created-from-empty", &returned)?;
    println!(
        "GPU field authoring acceptance passed; output: {}",
        destination.display()
    );
    Ok(())
}

fn receiver_scene() -> Outcome<SceneDocument> {
    let mut document = SceneDocument::new();
    document.settings.background = BackgroundDocument::Color {
        color: [0.0, 0.0, 0.0, 1.0],
    };
    document.settings.environment.ambient = [0.0; 3];
    document.settings.environment.intensity = 0.0;
    document.settings.bloom.enabled = false;
    document.settings.ssao.enabled = false;
    document.settings.ssgi.enabled = false;
    document.settings.ssr.enabled = false;
    document.assets.insert(
        "receiver-material".into(),
        AssetDocument::Material(MaterialDocument::physical([0.7, 0.7, 0.7, 1.0], 0.85, 0.0)),
    );
    for (id, size, position) in [
        ("floor", [12.0, 0.2, 12.0], [0.0, -1.8, 0.0]),
        ("box", [1.5, 2.0, 1.5], [0.0, -0.7, 0.0]),
    ] {
        document.assets.insert(
            id.into(),
            AssetDocument::Geometry(GeometryDocument::Box { size }),
        );
        let mut node = NodeDocument::new(id);
        node.mesh = Some(MeshDocument::new(id, "receiver-material"));
        node.transform.translation = position;
        document.nodes.push(node);
    }
    let mut camera = NodeDocument::new("camera");
    camera.camera = Some(CameraDocument::from_runtime(&Camera::new_perspective(
        45.0,
        WIDTH as f32 / HEIGHT as f32,
        0.05,
    ))?);
    let mut transform = Transform::new();
    transform.position = Vec3::new(9.0, 7.0, 11.0);
    transform.look_at(Vec3::new(0.0, -0.5, 0.0), Vec3::Y);
    camera.transform = TransformDocument::from_runtime(&transform)?;
    document.nodes.push(camera);
    document.roots = document.nodes.iter().map(|node| node.id.clone()).collect();
    document.active_camera = Some("camera".into());
    document.validate()?;
    Ok(document)
}

fn load(document: &SceneDocument, base: &Path) -> Outcome<LoadedScene> {
    Ok(pollster::block_on(workflow::instantiate_document(
        document, base,
    ))?)
}

fn capture(
    engine: &mut Engine,
    loaded: &mut LoadedScene,
    generic: &mut GpuLightRenderer,
    lumen: &mut LumenRenderer,
) -> Outcome<Vec<u8>> {
    let camera = loaded.scene.active_camera.ok_or("acceptance camera")?;
    for _ in 0..4 {
        loaded.assets.process_loading_events();
        loaded.scene.prepare_render();
        if myth_gpu_lights::field_count(&loaded.scene) > 0 {
            lumen.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)?;
            generic.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)?;
        } else {
            generic.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)?;
            lumen.prepare(&mut engine.renderer, &loaded.scene, &loaded.assets)?;
        }
        let camera = loaded
            .scene
            .cameras
            .get_mut(camera)
            .ok_or("acceptance camera")?;
        camera.set_viewport_size(WIDTH as f32, HEIGHT as f32);
        camera.step_frame();
        let camera = camera.extract_render_camera();
        let time = engine.frame_time();
        let frame = engine
            .renderer
            .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
            .ok_or("acceptance frame")?;
        lumen.inject(generic.inject(frame)).render();
    }
    Ok(engine.readback_pixels()?)
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .map(|(a, b)| {
            (0..3)
                .map(|channel| f64::from(a[channel].abs_diff(b[channel])))
                .sum::<f64>()
        })
        .sum::<f64>()
        / (a.len() / 4 * 3) as f64
}

fn same(label: &str, a: &[u8], b: &[u8]) -> Outcome<()> {
    let difference = mean_difference(a, b);
    println!("{label}: RGB MAE {difference:.6}");
    if difference > 0.01 {
        return Err(format!("{label}: expected identical rendering").into());
    }
    Ok(())
}

fn different(label: &str, a: &[u8], b: &[u8]) -> Outcome<()> {
    let difference = mean_difference(a, b);
    println!("{label}: RGB MAE {difference:.6}");
    if difference < 0.001 {
        return Err(format!("{label}: expected a visible rendering difference").into());
    }
    Ok(())
}

fn save(destination: &Path, name: &str, pixels: &[u8]) -> Outcome<()> {
    Ok(image::save_buffer(
        destination.join(format!("{name}.png")),
        pixels,
        WIDTH,
        HEIGHT,
        image::ColorType::Rgba8,
    )?)
}
