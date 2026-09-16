//! Opt-in offscreen test of the actual host camera and terminal letterbox pass.
//! No window, fixture files, or exported test API is required.

use std::collections::BTreeSet;
use std::sync::mpsc;
use std::time::Duration;

use myth::prelude::{
    AntiAliasingMode, AssetServer, Camera, RenderPath, RendererInitConfig, RendererSettings, Scene,
    SceneExt, UnlitMaterial, Vec3, Vec4,
};
use myth::renderer::graph::core::{GraphBlackboard, HookStage, RdgAttemptOutcome};
use myth::renderer::renderer::{FrameTime, Renderer};
use myth::scene_io::CameraDocument;
use myth::wgpu;

use super::{LetterboxPass, LetterboxRenderer, PreviewCamera};

const WIDTH: u32 = 384;
const HEIGHT: u32 = 256;
const FRAMES_PER_ASPECT: u32 = 8;
const GPU_TIMEOUT: Duration = Duration::from_secs(10);

#[test]
#[ignore = "requires a native GPU; renders 16 small offscreen frames"]
fn preview_camera_letterbox_and_taa_gpu() {
    let mut renderer = Renderer::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            ..RendererSettings::default()
        },
    );
    pollster::block_on(renderer.init_headless(WIDTH, HEIGHT, None))
        .expect("headless preview renderer must initialize");
    let error_scope = renderer
        .device()
        .expect("headless device")
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.set_background_color(0.02, 0.08, 0.4);
    scene.spawn_box(
        1.0,
        1.0,
        1.0,
        UnlitMaterial::new(Vec4::new(0.8, 0.05, 0.02, 1.0)),
        &assets,
    );
    let mut source = Camera::new_perspective(60.0, 0.5, 0.1);
    source.set_aa_mode(AntiAliasingMode::taa());
    let camera_node = scene.add_camera(source);
    scene.active_camera = Some(camera_node);
    let mut view = myth::renderer::ViewInstance::new();
    let mut letterbox = LetterboxRenderer::default();
    let mut global_frame = 0_u32;

    // These expected content rectangles are authored lens fits in the physical
    // 384 x 256 target. Pixel checks do not use the implementation's bar list.
    for (aspect, image_rect) in [(0.5, [128, 0, 128, 256]), (3.0, [0, 64, 384, 128])] {
        scene.camera_mut(camera_node).unwrap().set_aspect(aspect);
        let authored = CameraDocument::from_runtime(scene.camera(camera_node).unwrap()).unwrap();
        let mut jitters = BTreeSet::new();
        for frame_index in 0..FRAMES_PER_ASPECT {
            // Small continuous camera motion exercises real renderer history,
            // while keeping the red box beneath the center-pixel assertion.
            scene.edit_node_transform(camera_node, |transform| {
                transform.position = Vec3::new(frame_index as f32 * 0.005, 0.0, 5.0);
            });
            scene.prepare_render();
            let scene_frame = scene.publish_frame();
            let mut snapshot = PreviewCamera::prepare(
                &renderer,
                &mut view,
                scene_frame.scene(),
                [WIDTH, HEIGHT],
                true,
            )
            .unwrap();
            if global_frame == 0 {
                let jitter = snapshot.camera.jitter;
                let abandoned = renderer
                    .begin_prepared_view(
                        &scene_frame,
                        &mut view,
                        snapshot.camera,
                        &assets,
                        FrameTime {
                            time: 0.0,
                            delta_time: 0.0,
                            frame_count: 0,
                        },
                    )
                    .expect("first preview attempt can be prepared");
                drop(abandoned);
                assert_eq!(view.submission_serial(), 0);
                snapshot = PreviewCamera::prepare(
                    &renderer,
                    &mut view,
                    scene_frame.scene(),
                    [WIDTH, HEIGHT],
                    true,
                )
                .unwrap();
                assert_eq!(snapshot.camera.jitter, jitter);
            }
            assert_eq!(snapshot.camera.camera_cut, u32::from(frame_index == 0));
            assert!(snapshot.camera.aa_mode.is_taa());
            jitters.insert((
                snapshot.camera.jitter.x.to_bits(),
                snapshot.camera.jitter.y.to_bits(),
            ));
            let pipeline = letterbox.prepare(
                renderer.device().unwrap(),
                renderer.surface_format().unwrap(),
            );
            renderer
                .begin_prepared_view(
                    &scene_frame,
                    &mut view,
                    snapshot.camera,
                    &assets,
                    FrameTime {
                        time: global_frame as f32 / 60.0,
                        delta_time: 1.0 / 60.0,
                        frame_count: u64::from(global_frame),
                    },
                )
                .expect("preview frame must be acquired")
                .add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                    let surface_out = graph.add_pass("Project camera letterbox", |builder| {
                        let target =
                            builder.mutate_texture(blackboard.surface_out, "Letterboxed preview");
                        (
                            LetterboxPass {
                                pipeline,
                                target,
                                bars: snapshot.bars,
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
            assert_eq!(
                renderer.latest_rdg_diagnostics().unwrap().outcome(),
                RdgAttemptOutcome::Submitted,
                "preview graph must submit successfully"
            );
            let graph = renderer.dump_graph_mermaid().expect("submitted graph");
            assert!(
                graph.contains("TAA_Resolve"),
                "TAA resolve was not declared"
            );
            assert!(
                graph.contains("Project camera letterbox"),
                "terminal letterbox pass was not declared"
            );
            global_frame += 1;
            assert_eq!(view.submission_serial(), u64::from(global_frame));
        }
        let pixels = readback_with_timeout(&renderer);
        assert_letterboxed_scene(&pixels, image_rect);
        assert_eq!(jitters.len(), FRAMES_PER_ASPECT as usize);
        assert_eq!(
            CameraDocument::from_runtime(scene.camera(camera_node).unwrap()).unwrap(),
            authored,
            "GPU preview changed the authored camera lens or AA"
        );
        println!(
            "aspect {aspect}: rendered {FRAMES_PER_ASPECT} TAA frames, pixels and bars verified"
        );
    }
    let validation = pollster::block_on(error_scope.pop());
    assert!(
        validation.is_none(),
        "preview GPU validation error: {validation:?}"
    );
}

fn assert_letterboxed_scene(pixels: &[u8], [left, top, width, height]: [u32; 4]) {
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize);
    let mut visible_pixels = 0_u32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let offset = ((y * WIDTH + x) * 4) as usize;
            let rgb = &pixels[offset..offset + 3];
            if (left..left + width).contains(&x) && (top..top + height).contains(&y) {
                visible_pixels += u32::from(rgb.iter().any(|channel| *channel > 10));
            } else {
                assert_eq!(rgb, [0, 0, 0], "letterbox pixel ({x}, {y}) was not black");
                assert_eq!(pixels[offset + 3], 255, "letterbox must be opaque");
            }
        }
    }
    assert!(
        visible_pixels * 100 > width * height * 99,
        "camera image was black, clipped, or replaced by bars: {visible_pixels} visible pixels"
    );
    let center = ((HEIGHT / 2 * WIDTH + WIDTH / 2) * 4) as usize;
    assert!(
        pixels[center] > pixels[center + 2].saturating_add(40),
        "center must contain the red box, not only a background clear: {:?}",
        &pixels[center..center + 4]
    );
}

/// Read the physical presentation target after terminal overlays. A frame
/// capture hook is intentionally unsuitable: it runs before the black bars.
/// Bound both device polling and callback delivery so an unhealthy GPU fails.
fn readback_with_timeout(renderer: &Renderer) -> Vec<u8> {
    let device = renderer.device().unwrap();
    let texture = renderer.headless_texture().unwrap();
    let row_bytes = WIDTH * 4;
    let padded_row =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Preview GPU test readback"),
        size: u64::from(padded_row) * u64::from(HEIGHT),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Preview GPU test readback"),
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    let submission = renderer.queue().unwrap().submit([encoder.finish()]);
    let (sender, receiver) = mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(GPU_TIMEOUT),
        })
        .expect("preview GPU submission must finish within ten seconds");
    receiver
        .recv_timeout(GPU_TIMEOUT)
        .expect("preview readback callback must finish within ten seconds")
        .expect("preview readback must map successfully");
    let mapped = buffer.slice(..).get_mapped_range();
    let pixels = mapped
        .chunks_exact(padded_row as usize)
        .flat_map(|row| row[..row_bytes as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    pixels
}
