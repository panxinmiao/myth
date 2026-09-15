//! A preview-owned temporal camera preserves scene lens settings and fits its
//! image inside the physical window. Black bars mask pixels outside that image.

use myth::prelude::{Camera, Mat4, NodeHandle, Scene, Vec2, Vec3};
use myth::renderer::graph::core::{ExecuteContext, PassNode, RenderTargetOps, TextureNodeId};
use myth::scene::{Frustum, RenderCamera};
use myth::scene_io::CameraDocument;
use myth::wgpu;

const LETTERBOX_SHADER: &str = r"
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[index], 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4f {
    return vec4f(0.0, 0.0, 0.0, 1.0);
}
";

#[derive(PartialEq)]
struct CameraKey {
    scene: u32,
    node: NodeHandle,
    identity: u128,
    settings: CameraDocument,
    size: [u32; 2],
    temporal: bool,
}

struct CachedCamera {
    key: CameraKey,
    camera: Camera,
}

#[derive(Default)]
pub(crate) struct PreviewCamera {
    cached: Option<CachedCamera>,
}

pub(crate) struct CameraFrame {
    pub camera: RenderCamera,
    pub bars: [[u32; 4]; 4],
}

impl PreviewCamera {
    pub fn snapshot(
        &mut self,
        scene: &mut Scene,
        size: [u32; 2],
        temporal: bool,
    ) -> Result<CameraFrame, String> {
        let result = self.snapshot_inner(scene, size, temporal);
        if result.is_err() {
            self.cached = None;
        }
        result
    }

    fn snapshot_inner(
        &mut self,
        scene: &mut Scene,
        size: [u32; 2],
        temporal: bool,
    ) -> Result<CameraFrame, String> {
        if size.contains(&0) {
            return Err("Preview window has no drawable area".into());
        }
        let handle = scene.active_camera.ok_or("Scene has no active camera")?;
        let world = scene
            .world_transform(handle)
            .ok_or("Active camera node was removed")?;
        let matrix = Mat4::from(world);
        if !matrix.is_finite() || matrix.determinant().abs() < 1.0e-9 {
            return Err("Active camera has an invalid or singular world transform".into());
        }
        let scene_id = scene.id();
        let source = scene
            .camera_mut(handle)
            .ok_or("Active camera component was removed")?;
        let settings = CameraDocument::from_runtime(source).map_err(|error| error.to_string())?;
        let image = ImageRect::fit(size, settings.aspect);
        let key = CameraKey {
            scene: scene_id,
            node: handle,
            identity: source.uuid().as_u128(),
            settings,
            size,
            temporal,
        };
        // Consume only runtime cut state, never authoring projection or AA data.
        // Scene's transform system owns continuous-animation versus teleport cuts.
        let cut = source.extract_render_camera().camera_cut != 0;
        if self.cached.as_ref().is_none_or(|cached| cached.key != key) {
            let mut camera = source.clone();
            camera.set_viewport_size(image.extent.x, image.extent.y);
            camera.set_aspect(source.aspect());
            if !temporal && camera.is_taa_enabled() {
                camera.set_aa_mode(myth::resources::AntiAliasingMode::None);
            }
            self.cached = Some(CachedCamera { key, camera });
        }
        let camera = &mut self
            .cached
            .as_mut()
            .expect("prepared preview camera")
            .camera;
        if cut {
            camera.mark_camera_cut();
        }
        camera.mark_next_view_update_continuous();
        camera.update_view_projection(&world);
        if temporal {
            camera.step_frame();
        }
        let mut snapshot = camera.extract_render_camera();
        let scale = image.extent / Vec2::new(size[0] as f32, size[1] as f32);
        let mapping = Mat4::from_scale(Vec3::new(scale.x, scale.y, 1.0));
        snapshot.projection_matrix = mapping * snapshot.projection_matrix;
        snapshot.unjittered_projection = mapping * snapshot.unjittered_projection;
        snapshot.jitter *= scale;
        snapshot.view_projection_matrix = snapshot.projection_matrix * snapshot.view_matrix;
        snapshot.frustum = Frustum::from_matrix(snapshot.view_projection_matrix);
        Ok(CameraFrame {
            camera: snapshot,
            bars: image.bars(size),
        })
    }
}

struct ImageRect {
    extent: Vec2,
}

impl ImageRect {
    fn fit(size: [u32; 2], aspect: f32) -> Self {
        let width = (size[0] as f32).min(size[1] as f32 * aspect);
        Self {
            extent: Vec2::new(width, width / aspect),
        }
    }

    fn bars(&self, size: [u32; 2]) -> [[u32; 4]; 4] {
        // Keep fractional edge pixels with the image instead of clipping it.
        let left = ((size[0] as f32 - self.extent.x).max(0.0) * 0.5).floor() as u32;
        let top = ((size[1] as f32 - self.extent.y).max(0.0) * 0.5).floor() as u32;
        [
            [0, 0, size[0], top],
            [0, size[1] - top, size[0], top],
            [0, top, left, size[1] - top * 2],
            [size[0] - left, top, left, size[1] - top * 2],
        ]
    }
}

#[derive(Default)]
pub(crate) struct LetterboxRenderer {
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl LetterboxRenderer {
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if self
            .pipeline
            .as_ref()
            .is_none_or(|(current, _)| *current != format)
        {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Preview letterbox shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(LETTERBOX_SHADER)),
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Preview letterbox"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.pipeline = Some((format, pipeline));
        }
        &self
            .pipeline
            .as_ref()
            .expect("prepared letterbox pipeline")
            .1
    }
}

pub(crate) struct LetterboxPass<'a> {
    pub pipeline: &'a wgpu::RenderPipeline,
    pub target: TextureNodeId,
    pub bars: [[u32; 4]; 4],
}

impl<'a> PassNode<'a> for LetterboxPass<'a> {
    fn execute(&self, context: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let Some(color) = context.get_color_attachment(self.target, RenderTargetOps::Load, None)
        else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Preview camera letterbox"),
            color_attachments: &[Some(color)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(self.pipeline);
        for [x, y, width, height] in self.bars {
            if width != 0 && height != 0 {
                pass.set_scissor_rect(x, y, width, height);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

#[cfg(test)]
#[path = "camera_gpu.rs"]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use myth::resources::AntiAliasingMode;
    use myth::scene_io::AntiAliasingDocument;

    fn scene(orthographic: bool) -> Scene {
        let source = if orthographic {
            Camera::new_orthographic(4.0, 0.5, 0.1, 1000.0)
        } else {
            Camera::new_perspective(60.0, 0.5, 0.1)
        };
        let mut document = CameraDocument::from_runtime(&source).unwrap();
        document.anti_aliasing = AntiAliasingDocument::Taa {
            feedback_weight: 0.9,
            sharpen_intensity: 0.0,
        };
        let mut scene = Scene::new();
        let node = scene.add_camera(document.to_runtime().unwrap());
        scene.active_camera = Some(node);
        scene.prepare_render();
        scene
    }

    #[test]
    fn camera_temporal_history_advances_without_changing_authored_lens_for_both_projections() {
        for orthographic in [false, true] {
            let mut scene = scene(orthographic);
            let handle = scene.active_camera.unwrap();
            let original = CameraDocument::from_runtime(scene.camera(handle).unwrap()).unwrap();
            let mut camera = PreviewCamera::default();
            let mut jitters = std::collections::BTreeSet::new();
            for index in 0..10 {
                let frame = camera.snapshot(&mut scene, [1280, 720], true).unwrap();
                assert_eq!(frame.camera.camera_cut, u32::from(index == 0));
                jitters.insert((
                    frame.camera.jitter.x.to_bits(),
                    frame.camera.jitter.y.to_bits(),
                ));
                let point = myth::math::Vec4::new(0.2, 0.1, -3.0, 1.0);
                let clean = frame.camera.unjittered_projection * point;
                let jittered = frame.camera.projection_matrix * point;
                let difference = jittered.truncate().truncate() / jittered.w
                    - clean.truncate().truncate() / clean.w;
                assert!(difference.abs_diff_eq(frame.camera.jitter, 2.0e-7));
                assert!(
                    (frame.camera.jitter * Vec2::new(640.0, 360.0))
                        .abs()
                        .cmple(Vec2::splat(0.5))
                        .all()
                );
                assert_eq!(
                    frame.bars,
                    [
                        [0, 0, 1280, 0],
                        [0, 720, 1280, 0],
                        [0, 0, 460, 720],
                        [820, 0, 460, 720]
                    ]
                );
            }
            assert!(jitters.len() >= 8);
            assert_eq!(
                CameraDocument::from_runtime(scene.camera(handle).unwrap()).unwrap(),
                original
            );
        }
    }

    #[test]
    fn resize_lens_aa_identity_and_explicit_cuts_reject_history_once() {
        let mut scene = scene(false);
        let handle = scene.active_camera.unwrap();
        let mut camera = PreviewCamera::default();
        camera.snapshot(&mut scene, [1280, 720], true).unwrap();
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            0
        );
        for size in [[900, 900], [1280, 720]] {
            assert_eq!(
                camera
                    .snapshot(&mut scene, size, true)
                    .unwrap()
                    .camera
                    .camera_cut,
                1
            );
            assert_eq!(
                camera
                    .snapshot(&mut scene, size, true)
                    .unwrap()
                    .camera
                    .camera_cut,
                0
            );
        }
        scene.camera_mut(handle).unwrap().set_aspect(2.0);
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            1
        );
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            0
        );
        scene.camera_mut(handle).unwrap().mark_camera_cut();
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            1
        );
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            0
        );
        scene
            .camera_mut(handle)
            .unwrap()
            .set_aa_mode(AntiAliasingMode::MSAA(4));
        let frame = camera.snapshot(&mut scene, [1280, 720], true).unwrap();
        assert_eq!(frame.camera.camera_cut, 1);
        assert_eq!(frame.camera.jitter, Vec2::ZERO);
        assert_eq!(frame.camera.aa_mode.msaa_sample_count(), 4);
        let old_id = frame.camera.camera_id;
        let new_camera = CameraDocument::from_runtime(scene.camera(handle).unwrap())
            .unwrap()
            .to_runtime()
            .unwrap();
        scene.set_camera(handle, new_camera);
        let frame = camera.snapshot(&mut scene, [1280, 720], true).unwrap();
        assert_ne!(frame.camera.camera_id, old_id);
        assert_eq!(frame.camera.camera_cut, 1);
    }

    #[test]
    fn continuous_camera_motion_keeps_history_but_invalid_cameras_do_not_reuse_stale_snapshots() {
        let mut scene = scene(false);
        let handle = scene.active_camera.unwrap();
        let mut camera = PreviewCamera::default();
        camera.snapshot(&mut scene, [1280, 720], true).unwrap();
        for index in 1_u16..=5 {
            scene.edit_node_transform(handle, |transform| {
                transform.position.x = f32::from(index) * 10.0;
            });
            scene
                .camera_mut(handle)
                .unwrap()
                .mark_next_view_update_continuous();
            scene.prepare_render();
            assert_eq!(
                camera
                    .snapshot(&mut scene, [1280, 720], true)
                    .unwrap()
                    .camera
                    .camera_cut,
                0
            );
        }
        scene.edit_node_transform(handle, |transform| transform.position.x = -100.0);
        scene.prepare_render();
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            1
        );
        scene.edit_node_transform(handle, |transform| transform.scale = Vec3::ZERO);
        scene.prepare_render();
        assert!(camera.snapshot(&mut scene, [1280, 720], true).is_err());
        scene.edit_node_transform(handle, |transform| transform.scale = Vec3::ONE);
        scene.prepare_render();
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            1
        );
        scene.remove_node(handle);
        assert!(camera.snapshot(&mut scene, [1280, 720], true).is_err());
    }

    #[test]
    fn letterbox_rectangles_stay_inside_target_and_taa_is_disabled_only_in_preview_without_postprocessing()
     {
        for (size, aspect) in [([1280, 720], 0.5), ([801, 601], 2.4), ([720, 720], 1.0)] {
            for [x, y, width, height] in ImageRect::fit(size, aspect).bars(size) {
                assert!(x + width <= size[0] && y + height <= size[1]);
            }
        }
        let mut scene = scene(false);
        let mut camera = PreviewCamera::default();
        let frame = camera.snapshot(&mut scene, [1280, 720], false).unwrap();
        assert_eq!(frame.camera.jitter, Vec2::ZERO);
        assert!(!frame.camera.aa_mode.is_taa());
        assert!(
            scene
                .camera(scene.active_camera.unwrap())
                .unwrap()
                .is_taa_enabled()
        );
        assert_eq!(
            camera
                .snapshot(&mut scene, [1280, 720], true)
                .unwrap()
                .camera
                .camera_cut,
            1
        );
    }
}
