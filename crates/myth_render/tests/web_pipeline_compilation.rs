//! Real WebGPU readbacks for draw ordering and published texture inputs.
#![cfg(target_arch = "wasm32")]

use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_render::pipeline::PipelineCompilationMode;
use myth_render::renderer::FrameTime;
use myth_render::{
    GpuDrivenMode, RenderPath, Renderer, RendererSettings, TransparentCompanion, ViewInstance,
};
use myth_resources::{
    AlphaMode, AntiAliasingMode, Image, ImageDimension, PixelFormat, Texture,
    material::UnlitMaterial,
};
use myth_scene::{Camera, Scene};
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

const SIZE: u32 = 64;

async fn pixels(renderer: &Renderer) -> Vec<u8> {
    let device = renderer.device().unwrap();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("transparent blend-order readback"),
        size: u64::from(SIZE * SIZE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        renderer.headless_texture().unwrap().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().unwrap().submit([encoder.finish()]);
    let (tx, rx) = flume::bounded(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |status| {
            tx.send(status).unwrap();
        });
    rx.recv_async().await.unwrap().unwrap();
    let rgba = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    rgba
}

async fn compare_modes(blue_first: bool) -> Vec<u8> {
    let mut renderer = Renderer::new(
        Default::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            gpu_driven: GpuDrivenMode::Off,
            ..Default::default()
        },
    );
    renderer.init_headless(SIZE, SIZE, None).await.unwrap();
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    let blend = |rgba| UnlitMaterial::new(rgba).with_alpha_mode(AlphaMode::Blend);
    let red = scene.spawn_box(1.5, 1.5, 0.1, blend(Vec4::new(1., 0., 0., 0.6)), &assets);
    let blue = scene.spawn_box(1.5, 1.5, 0.1, blend(Vec4::new(0., 0., 1., 0.6)), &assets);
    // Give blue its own PSO without changing its coverage over the clear depth.
    let handle = scene.mesh(blue).unwrap().material;
    assets
        .materials
        .get(handle)
        .unwrap()
        .as_unlit()
        .unwrap()
        .pipeline_overrides_mut()
        .depth_compare = Some(wgpu::CompareFunction::Always);
    let mut camera = Camera::new_perspective(45., 1., 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0., 0., 5.)));
    let mut draw = |renderer: &mut Renderer, scene: &mut Scene, frame_count| {
        scene.update_matrix_world();
        renderer
            .begin_frame(
                scene,
                camera.extract_render_camera(),
                &assets,
                FrameTime {
                    frame_count,
                    ..Default::default()
                },
            )
            .unwrap()
            .render();
    };
    // A prior frame can create the two physical pipelines in either order.
    scene.edit_node(red).set_visible(!blue_first);
    scene.edit_node(blue).set_visible(blue_first);
    draw(&mut renderer, &mut scene, 0);
    scene.edit_node(red).set_visible(blue_first);
    scene.edit_node(blue).set_visible(!blue_first);
    draw(&mut renderer, &mut scene, 1);
    scene.edit_node(red).set_visible(true);
    scene.edit_node(blue).set_visible(true);
    draw(&mut renderer, &mut scene, 2);
    let synchronous = pixels(&renderer).await;

    renderer.set_pipeline_compilation_mode(PipelineCompilationMode::Background);
    draw(&mut renderer, &mut scene, 3);
    let fallback = pixels(&renderer).await;
    let changed = synchronous
        .chunks_exact(4)
        .zip(fallback.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        changed, 0,
        "Web fallback reordered equal-depth translucent draws (blue first: {blue_first})"
    );
    synchronous
}

#[wasm_bindgen_test]
async fn background_fallback_preserves_equal_depth_blending() {
    let red_first = compare_modes(false).await;
    let blue_first = compare_modes(true).await;
    let changed = red_first
        .chunks_exact(4)
        .zip(blue_first.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 100,
        "the opposite physical pipeline orders must produce visibly different blends: {changed}"
    );
    wasm_bindgen_test::console_log!(
        "Equal-depth control changed {changed} pixels; Web fallback matched both controls"
    );
}

#[wasm_bindgen_test]
async fn ordinary_and_companion_draws_hold_the_selected_image_until_the_next_extraction() {
    let mut renderer = Renderer::new(
        Default::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            gpu_driven: GpuDrivenMode::Off,
            ..Default::default()
        },
    );
    renderer.init_headless(SIZE, SIZE, None).await.unwrap();
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    let textured = |rgba: [u8; 4]| {
        let image = assets.images.add(Image::new_dynamic(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            rgba.to_vec(),
        ));
        let texture = assets.textures.add(Texture::new_2d(None, image));
        let material = UnlitMaterial::new(Vec4::ONE);
        material.set_map(Some(texture));
        (image, material)
    };
    let (left_image, left_material) = textured([255, 0, 0, 255]);
    let left = scene.spawn_box(0.9, 1.2, 0.2, left_material, &assets);
    scene.edit_node(left).set_position(-0.8, 0.0, 0.0);
    let clear = UnlitMaterial::new(Vec4::ZERO).with_alpha_mode(AlphaMode::Blend);
    clear.set_depth_write(false);
    let right = scene.spawn_box(0.9, 1.2, 0.2, clear, &assets);
    scene.edit_node(right).set_position(0.8, 0.0, 0.0);
    let (right_image, right_material) = textured([255, 120, 0, 255]);
    right_material.set_alpha_mode(AlphaMode::Blend);
    right_material.set_depth_write(false);
    let companion = TransparentCompanion {
        source: right,
        material: assets.materials.add(right_material),
    };
    let mut camera = Camera::new_perspective(45., 1., 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0., 0., 5.)));
    let eye = camera.sample();
    let mut view = ViewInstance::new();
    let mut frames = Vec::new();
    for frame_count in 0..3 {
        let frame = scene.publish_frame();
        let attempt = renderer
            .begin_view(
                myth_render::ViewWorld::with_transparent_companions(&frame, &[companion]),
                &mut view,
                &eye,
                &assets,
                FrameTime {
                    frame_count,
                    ..Default::default()
                },
            )
            .unwrap();
        if frame_count == 1 {
            assets
                .images
                .update_dynamic_data(left_image, &[0, 255, 0, 255])
                .unwrap();
            assets
                .images
                .update_dynamic_data(right_image, &[0, 30, 255, 255])
                .unwrap();
        }
        attempt.render_with_output().expect("view submission");
        assert_eq!(view.submission_serial(), frame_count + 1);
        frames.push(pixels(&renderer).await);
    }
    let changes = |a: &[u8], b: &[u8]| {
        let mut sides = [0; 2];
        for (i, (old, new)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
            if old != new {
                sides[usize::from(i % SIZE as usize >= SIZE as usize / 2)] += 1;
            }
        }
        sides
    };
    let during = changes(&frames[0], &frames[1]);
    let next = changes(&frames[0], &frames[2]);
    wasm_bindgen_test::console_log!(
        "Updated ordinary and companion images: current view changed {during:?} pixels, next view changed {next:?}"
    );
    assert_eq!(during, [0, 0]);
    assert!(next.iter().all(|&n| n > 64), "both draws must change color");
}
