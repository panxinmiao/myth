//! Pixel contracts for a cold main PSO beside an already warm depth PSO.

use super::*;
use crate::graph::core::{ExecuteContext, HookStage, PassNode, TextureNodeId};
use crate::pipeline::PipelineCompilationMode;
use crate::settings::OpaqueDepthMode;
use crate::test_support::SharedTestContext;
use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_resources::material::UnlitMaterial;
use myth_scene::Camera;
use std::time::{Duration, Instant};

const SIZE: u32 = 128;
const DEPTH_BYTES: u64 = SIZE as u64 * SIZE as u64 * 4;

fn renderer() -> Renderer {
    let mut renderer = Renderer::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            gpu_driven: GpuDrivenMode::Off,
            opaque_depth: OpaqueDepthMode::ForcePrepass,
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
    .expect("pipeline compilation contract requires an actual headless GPU");
    renderer.assemble_state(context);
    renderer
}

fn camera() -> RenderCamera {
    let mut camera = Camera::new_perspective(45., 1., 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0., 0., 5.)));
    camera.extract_render_camera()
}

pub(super) struct CopyDepth<'a> {
    pub(super) depth: TextureNodeId,
    pub(super) buffer: &'a wgpu::Buffer,
}

impl PassNode<'_> for CopyDepth<'_> {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let depth = ctx.get_texture(self.depth);
        assert_eq!(depth.format(), wgpu::TextureFormat::Depth32Float);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: depth,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(
                        (depth.width() * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    ),
                    rows_per_image: Some(depth.height()),
                },
            },
            depth.size(),
        );
    }
}

fn capture(
    renderer: &mut Renderer,
    scene: &mut Scene,
    assets: &AssetServer,
    frame_count: u64,
) -> (Vec<u8>, Vec<u8>) {
    let depth_buffer = renderer
        .device()
        .unwrap()
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("pipeline readiness actual depth"),
            size: DEPTH_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
    renderer
        .begin_frame(
            scene,
            camera(),
            assets,
            FrameTime {
                frame_count,
                ..FrameTime::default()
            },
        )
        .expect("pipeline compilation frame composer must exist")
        .add_custom_pass(HookStage::BeforeTransparent, |graph, blackboard| {
            graph.add_pass("Pipeline_Readiness_Actual_Depth", |builder| {
                let depth = builder.read_texture(blackboard.scene_depth.unwrap());
                builder.mark_side_effect();
                (
                    CopyDepth {
                        depth,
                        buffer: &depth_buffer,
                    },
                    (),
                )
            });
            blackboard
        })
        .render();
    let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
    assert!(
        diagnostics.queue_submitted(),
        "a pending PSO must still allow an actual frame submission: {:?}",
        diagnostics.outcome()
    );
    let pixels = renderer.readback_pixels().expect("actual color readback");
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    depth_buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    renderer
        .device()
        .unwrap()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().expect("actual depth mapping");
    let depth = depth_buffer.slice(..).get_mapped_range().to_vec();
    depth_buffer.unmap();
    (pixels, depth)
}

#[test]
#[ignore = "requires an actual headless GPU"]
fn background_main_pipeline_never_leaves_ghost_depth_and_matches_synchronous_pixels() {
    let mut background = renderer();
    let mut synchronous = renderer();
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.bloom.set_enabled(false);
    scene.ssao.set_enabled(false);
    let back = scene.spawn_box(
        2.4,
        2.4,
        0.2,
        UnlitMaterial::new(Vec4::new(0., 0., 1., 1.)),
        &assets,
    );
    scene.edit_node(back).set_position(0., 0., -0.8);
    let front = scene.spawn_box(
        1.2,
        1.2,
        0.2,
        UnlitMaterial::new(Vec4::new(1., 0., 0., 1.)),
        &assets,
    );
    scene.edit_node(front).set_position(0., 0., 0.5);
    scene.update_matrix_world();
    let front_material = scene.mesh(front).unwrap().material;

    // Warm the real front and back geometry/depth variants before creating a
    // main-color-only specialization. This guarantees a live prepass result is
    // available on the pending color frame, rather than relying on race timing.
    let _ = capture(&mut background, &mut scene, &assets, 0);
    scene.edit_node(front).set_visible(false);
    let absent_front = capture(&mut background, &mut scene, &assets, 1);
    scene.edit_node(front).set_visible(true);
    assets
        .materials
        .get(front_material)
        .unwrap()
        .as_unlit()
        .unwrap()
        .pipeline_overrides_mut()
        .color_write_mask = Some(wgpu::ColorWrites::RED | wgpu::ColorWrites::ALPHA);
    let expected = capture(&mut synchronous, &mut scene, &assets, 0);
    let changed_pixels = expected
        .0
        .chunks_exact(4)
        .zip(absent_front.0.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_pixels > 500,
        "the visible foreground control must actually occlude the blue background"
    );
    assert_ne!(
        expected.1, absent_front.1,
        "the control must change actual depth as well as color"
    );

    let warm_prepass_count = background
        .context
        .as_ref()
        .unwrap()
        .prepass
        .cached_pipeline_count();
    assert!(
        warm_prepass_count > 0,
        "the warm control must have prepared an actual prepass pipeline"
    );
    let back_material = scene.mesh(back).unwrap().material;
    background.set_pipeline_compilation_mode(PipelineCompilationMode::Background);
    let pending = capture(&mut background, &mut scene, &assets, 2);
    let status = background.pipeline_compilation_status();
    assert!(
        status.pending > 0 && !status.all_ready(),
        "the first cold request must remain unpublished until a later begin_frame: {status:?}"
    );
    // Attempt recipe tables are retired after submission. The persistent
    // Feature L1 is published only from coordinator-ready prepass results;
    // a new material epoch adds a key here even though its color PSO is pending.
    {
        let state = background.context.as_ref().unwrap();
        assert!(
            state.prepass.cached_pipeline_count() > warm_prepass_count,
            "the changed foreground epoch must publish its already-ready depth pipeline during the pending color frame"
        );
        assert_eq!(
            status.pending, 1,
            "only the new foreground color specialization should be cold"
        );
        assert!(
            state
                .pipeline_cache
                .fast_pipeline_keys()
                .any(|(key, _)| key.material_handle == back_material),
            "the blue background main pipeline must be ready"
        );
        assert!(
            !state
                .pipeline_cache
                .fast_pipeline_keys()
                .any(|(key, _)| key.material_handle == front_material),
            "the foreground main pipeline must still be missing from the ready L1"
        );
    }
    assert_eq!(
        pending.0, absent_front.0,
        "an unavailable main pipeline must not leave an invisible depth occluder in front of the ready blue object"
    );
    assert_eq!(
        pending.1, absent_front.1,
        "all depth samples must come from the ready background while foreground main is pending"
    );

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut frame_count = 3;
    let completed = loop {
        assert!(
            Instant::now() < deadline,
            "background pipeline did not become ready: {:?}",
            background.pipeline_compilation_status()
        );
        let image = capture(&mut background, &mut scene, &assets, frame_count);
        let status = background.pipeline_compilation_status();
        assert_eq!(
            status.failed, 0,
            "background compilation must report errors"
        );
        if status.all_ready() {
            break image;
        }
        frame_count += 1;
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(
        completed.0, expected.0,
        "ready background compilation must preserve every synchronous color pixel"
    );
    assert_eq!(
        completed.1, expected.1,
        "ready background compilation must preserve every synchronous depth sample"
    );
    eprintln!(
        "BACKGROUND_PIPELINE_GPU pending_frame_submitted=true warm_prepass_cold_main=true ghost_depth_pixels=0 final_color_equal=true final_depth_equal=true foreground_control_pixels={changed_pixels}"
    );
}
