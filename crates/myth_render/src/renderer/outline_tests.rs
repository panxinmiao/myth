//! Pixel-level selection outline contracts through the complete renderer.
//! Inputs are ordinary scene nodes/materials, not fabricated depth textures.

use super::*;
use crate::graph::core::{RdgSceneSubmissionBackend, RdgSceneSubmissionFamily};
use crate::test_support::SharedTestContext;
use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_resources::material::{AlphaMode, UnlitMaterial};
use myth_scene::{Camera, Node, NodeHandle, Scene};

const SIZE: u32 = 128;

fn outline_renderer(path: RenderPath, mode: GpuDrivenMode) -> Renderer {
    let mut renderer = Renderer::new(
        RendererInitConfig::default(),
        RendererSettings {
            path,
            gpu_driven: mode,
            ..Default::default()
        },
    );
    renderer.size = (SIZE, SIZE);
    let context = pollster::block_on(SharedTestContext::new_headless(
        &renderer.init_config,
        &renderer.settings,
        SIZE,
        SIZE,
        Some(wgpu::TextureFormat::Rgba8UnormSrgb),
    ))
    .expect("outline GPU contracts require a headless adapter");
    renderer.assemble_state(context);
    renderer
}

fn gray() -> UnlitMaterial {
    UnlitMaterial::new(Vec4::new(0.3, 0.3, 0.3, 1.0))
}

fn outline_camera(aa: AntiAliasingMode) -> Camera {
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(aa);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
    camera
}

fn draw(
    renderer: &mut Renderer,
    scene: &mut Scene,
    camera: &mut Camera,
    assets: &AssetServer,
    frame: u64,
    label: &str,
) -> Vec<u8> {
    camera.step_frame();
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
    renderer
        .begin_frame(
            scene,
            camera.extract_render_camera(),
            assets,
            FrameTime {
                frame_count: frame,
                time: frame as f32 / 60.0,
                delta_time: 1.0 / 60.0,
            },
        )
        .expect("outline frame composer missing")
        .render();
    let diagnostic = renderer
        .latest_rdg_diagnostics()
        .expect("outline frame diagnostics missing");
    assert!(
        diagnostic.queue_submitted(),
        "{label}: actual GPU submission failed: {:?}",
        diagnostic.outcome()
    );
    let pixels = renderer
        .readback_pixels()
        .expect("outline GPU readback failed");
    if let Ok(dir) = std::env::var("MYTH_OUTLINE_CAPTURE_DIR") {
        std::fs::create_dir_all(&dir).unwrap();
        image::save_buffer(
            std::path::Path::new(&dir).join(format!("{label}.png")),
            &pixels,
            SIZE,
            SIZE,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    pixels
}

fn magenta(pixel: &[u8]) -> bool {
    pixel[0] > 100
        && pixel[2] > 100
        && u16::from(pixel[0]) > u16::from(pixel[1]) + 60
        && u16::from(pixel[2]) > u16::from(pixel[1]) + 60
}

fn selected_pixels(pixels: &[u8], left: bool) -> usize {
    pixels
        .chunks_exact(4)
        .enumerate()
        .filter(|(index, pixel)| {
            (*index % (SIZE as usize) < SIZE as usize / 2) == left && magenta(pixel)
        })
        .count()
}

fn no_outline_pixels(pixels: &[u8], label: &str) {
    assert_eq!(
        pixels
            .chunks_exact(4)
            .filter(|pixel| magenta(pixel))
            .count(),
        0,
        "{label}: selection must not leak into an unselected/occluded/cleared image"
    );
}

fn pass_contract(renderer: &Renderer, expected: bool) {
    let graph = &renderer.context.as_ref().unwrap().graph_storage;
    for name in ["Outline_Mask", "Outline_Composite"] {
        assert_eq!(
            graph.passes.iter().any(|pass| pass.name == name),
            expected,
            "{name}: logical presence"
        );
        assert_eq!(
            graph
                .execution_queue
                .iter()
                .any(|&index| graph.passes[index].name == name),
            expected,
            "{name}: actual DPE liveness"
        );
    }
    for name in ["Outline_Selected_Depth", "Outline_Params", "LDR_Outlined"] {
        assert_eq!(
            graph.resources.iter().any(|resource| resource.name == name),
            expected,
            "{name}: zero-resource disabled policy"
        );
    }
}

fn selection_scene(assets: &AssetServer) -> (Scene, NodeHandle, NodeHandle) {
    let mut scene = Scene::new();
    let root = scene.add_node(Node::new());
    let geometry = assets
        .geometries
        .add(myth_resources::Geometry::new_box(0.8, 0.8, 0.8));
    let material = assets.materials.add(gray());
    let left = scene.spawn(geometry, material, assets);
    scene.attach(left, root);
    scene.edit_node(root).set_position(-0.9, 0.0, 0.0);
    let right = scene.spawn(geometry, material, assets);
    scene.edit_node(right).set_position(0.9, 0.0, 0.0);
    scene.outline.color = [1.0, 0.0, 1.0, 1.0];
    scene.outline.width = 3.0;
    (scene, root, right)
}

#[test]
fn outline_selection_occlusion_and_clear_survive_every_render_path() {
    let cases = [
        ("basic", RenderPath::BasicForward, AntiAliasingMode::None),
        (
            "basic_msaa",
            RenderPath::BasicForward,
            AntiAliasingMode::msaa(),
        ),
        ("hf_none", RenderPath::HighFidelity, AntiAliasingMode::None),
        (
            "hf_fxaa",
            RenderPath::HighFidelity,
            AntiAliasingMode::fxaa(),
        ),
        (
            "hf_msaa",
            RenderPath::HighFidelity,
            AntiAliasingMode::msaa(),
        ),
        ("hf_taa", RenderPath::HighFidelity, AntiAliasingMode::taa()),
    ];
    for (label, path, aa) in cases {
        let mut renderer = outline_renderer(path, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let (mut scene, left_root, right) = selection_scene(&assets);
        let mut camera = outline_camera(aa);
        scene.outline.targets = vec![left_root];
        let baseline = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            0,
            &format!("{label}-disabled"),
        );
        no_outline_pixels(&baseline, label);
        pass_contract(&renderer, false);

        scene.outline.enabled = true;
        let selected = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            1,
            &format!("{label}-left-subtree"),
        );
        assert!(
            selected_pixels(&selected, true) > 60,
            "{label}: selected subtree has no visible silhouette"
        );
        assert_eq!(
            selected_pixels(&selected, false),
            0,
            "{label}: unselected mesh was outlined"
        );
        pass_contract(&renderer, true);

        scene.outline.targets = vec![right];
        let switched = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            2,
            &format!("{label}-right"),
        );
        assert!(
            selected_pixels(&switched, false) > 60,
            "{label}: new selection missing"
        );
        assert_eq!(
            selected_pixels(&switched, true),
            0,
            "{label}: previous selection left a ghost"
        );

        let blocker = scene.spawn_box(1.6, 1.6, 0.3, gray(), &assets);
        scene.edit_node(blocker).set_position(0.72, 0.0, 1.0);
        let occluded = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            3,
            &format!("{label}-occluded"),
        );
        no_outline_pixels(&occluded, label);
        pass_contract(&renderer, true);
        scene.remove_node(blocker);

        scene.edit_node(right).set_position(0.9, 0.9, 0.0);
        let moved = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            4,
            &format!("{label}-moved"),
        );
        let top = moved
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, p)| *i / (SIZE as usize) < 48 && magenta(p))
            .count();
        let bottom = moved
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, p)| *i / (SIZE as usize) > 72 && magenta(p))
            .count();
        assert!(
            top > 60,
            "{label}: outline did not follow current world transform"
        );
        assert_eq!(bottom, 0, "{label}: outline retained the old transform");

        scene.outline.targets.clear();
        let empty = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            5,
            &format!("{label}-empty"),
        );
        no_outline_pixels(&empty, label);
        pass_contract(&renderer, false);
        scene.outline.targets = vec![right];
        scene.outline.enabled = false;
        let disabled = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            6,
            &format!("{label}-disabled-again"),
        );
        no_outline_pixels(&disabled, label);
        pass_contract(&renderer, false);
        eprintln!(
            "OUTLINE_LIFECYCLE label={label} frames=7 left_pixels={} right_pixels={} moved_pixels={top} passed=true",
            selected_pixels(&selected, true),
            selected_pixels(&switched, false)
        );
    }
}

#[test]
fn outline_selected_gpu_owned_mesh_uses_its_own_complete_direct_mask() {
    for (label, path) in [
        ("gpu_basic", RenderPath::BasicForward),
        ("gpu_hf", RenderPath::HighFidelity),
    ] {
        let mut renderer = outline_renderer(path, GpuDrivenMode::Required);
        let capabilities = renderer.gpu_driven_capabilities().unwrap();
        if !capabilities.supports_indirect_primitives() {
            eprintln!(
                "OUTLINE_GPU_REQUIRED_SKIP label={label} reason=adapter_lacks_indirect_primitives tier={:?}",
                capabilities.tier()
            );
            continue;
        }
        let assets = AssetServer::new();
        let (mut scene, left, right) = selection_scene(&assets);
        let mut camera = outline_camera(AntiAliasingMode::None);
        scene.outline.enabled = true;
        // The second mesh can share a GPU bin with the first; selecting it must
        // not accidentally outline only the bin representative.
        scene.outline.targets = vec![right];
        let selected = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            0,
            &format!("{label}-right"),
        );
        let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
        let main = diagnostics.scene_submission_family(RdgSceneSubmissionFamily::MainPrepass);
        assert_eq!(
            main.selected_backend(),
            RdgSceneSubmissionBackend::GpuDriven,
            "{label}: Required selected a fallback"
        );
        assert_eq!(
            main.live_backend(),
            RdgSceneSubmissionBackend::GpuDriven,
            "{label}: GPU Main must actually execute"
        );
        assert!(
            selected_pixels(&selected, false) > 60,
            "{label}: GPU-owned selected source was omitted from mask"
        );
        assert_eq!(
            selected_pixels(&selected, true),
            0,
            "{label}: wrong GPU source outlined"
        );
        pass_contract(&renderer, true);
        scene.outline.targets = vec![left];
        let switched = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            1,
            &format!("{label}-left"),
        );
        assert!(selected_pixels(&switched, true) > 60);
        assert_eq!(selected_pixels(&switched, false), 0);
        let blocker = scene.spawn_box(1.6, 1.6, 0.3, gray(), &assets);
        scene.edit_node(blocker).set_position(-0.72, 0.0, 1.0);
        let occluded = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            2,
            &format!("{label}-occluded"),
        );
        no_outline_pixels(&occluded, label);
        pass_contract(&renderer, true);
        eprintln!(
            "OUTLINE_GPU_REQUIRED label={label} frames=3 right_pixels={} left_pixels={} passed=true",
            selected_pixels(&selected, false),
            selected_pixels(&switched, true)
        );
    }
}

#[test]
fn outline_alpha_cutout_coverage_does_not_turn_discarded_mesh_solid() {
    for (label, path) in [
        ("cutout_basic", RenderPath::BasicForward),
        ("cutout_hf", RenderPath::HighFidelity),
    ] {
        let mut renderer = outline_renderer(path, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let material = gray()
            .with_alpha_mode(AlphaMode::Mask)
            .with_alpha_test(0.5)
            .with_opacity(0.0);
        let selected = scene.spawn_box(1.0, 1.0, 1.0, material, &assets);
        scene.outline.enabled = true;
        scene.outline.targets = vec![selected];
        scene.outline.color = [1.0, 0.0, 1.0, 1.0];
        let mut camera = outline_camera(AntiAliasingMode::None);
        let pixels = draw(&mut renderer, &mut scene, &mut camera, &assets, 0, label);
        no_outline_pixels(&pixels, label);
        pass_contract(&renderer, true);
        eprintln!("OUTLINE_ALPHA_CUTOUT label={label} frames=1 passed=true");
    }
}

#[test]
fn outline_preserves_visible_silhouette_when_selection_crosses_near_plane() {
    let mut renderer = outline_renderer(RenderPath::HighFidelity, GpuDrivenMode::Off);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let mesh = scene.spawn_box(
        0.05,
        0.08,
        0.3,
        gray().with_side(myth_resources::material::Side::Double),
        &assets,
    );
    scene.edit_node(mesh).set_position(0.05, 0.0, 4.8);
    scene.outline.enabled = true;
    scene.outline.targets = vec![mesh];
    scene.outline.color = [1.0, 0.0, 1.0, 1.0];
    let mut camera = outline_camera(AntiAliasingMode::None);
    let pixels = draw(
        &mut renderer,
        &mut scene,
        &mut camera,
        &assets,
        0,
        "hf-near-plane",
    );
    let count = pixels
        .chunks_exact(4)
        .filter(|pixel| magenta(pixel))
        .count();
    assert!(
        count > 30,
        "near-clipped visible selection lost its silhouette: {count}"
    );
    pass_contract(&renderer, true);
    eprintln!("OUTLINE_NEAR_PLANE frames=1 selected_pixels={count} passed=true");
}

#[test]
fn outline_tracks_morph_displacement_outside_the_undeformed_bounds() {
    use myth_resources::geometry::{Attribute, Geometry, VertexFormat};
    for (label, path) in [
        ("morph_basic", RenderPath::BasicForward),
        ("morph_hf", RenderPath::HighFidelity),
    ] {
        let mut renderer = outline_renderer(path, GpuDrivenMode::Off);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mut geometry = Geometry::new_box(0.6, 0.6, 0.6);
        let vertices = geometry.get_attribute("position").unwrap().count as usize;
        geometry.add_morph_attribute(
            "position",
            Attribute::new_planar(
                &vec![Vec3::new(1.6, 0.0, 0.0); vertices],
                VertexFormat::Float32x3,
            ),
        );
        geometry.build_morph_storage_buffers();
        let node = scene.spawn(geometry, gray(), &assets);
        scene
            .meshes
            .get_mut(node)
            .unwrap()
            .init_morph_targets(1, vertices as u32);
        scene
            .edit_node(node)
            .set_position(-0.8, 0.0, 0.0)
            .set_receive_shadows(true);
        scene.set_morph_weights(node, vec![1.0]);
        scene.outline.enabled = true;
        scene.outline.targets = vec![node];
        scene.outline.color = [1.0, 0.0, 1.0, 1.0];
        let mut camera = outline_camera(AntiAliasingMode::None);
        let morphed = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            0,
            &format!("{label}-displaced"),
        );
        assert!(
            selected_pixels(&morphed, false) > 60,
            "{label}: deformed mesh was clipped to its original bounds"
        );
        assert_eq!(
            selected_pixels(&morphed, true),
            0,
            "{label}: mask rendered undeformed geometry"
        );
        scene.set_morph_weights(node, vec![0.0]);
        let restored = draw(
            &mut renderer,
            &mut scene,
            &mut camera,
            &assets,
            1,
            &format!("{label}-restored"),
        );
        assert!(
            selected_pixels(&restored, true) > 60,
            "{label}: changed morph weights were ignored"
        );
        assert_eq!(
            selected_pixels(&restored, false),
            0,
            "{label}: old deformation left a ghost"
        );
        eprintln!(
            "OUTLINE_MORPH label={label} frames=2 displaced_pixels={} restored_pixels={} passed=true",
            selected_pixels(&morphed, false),
            selected_pixels(&restored, true)
        );
    }
}
