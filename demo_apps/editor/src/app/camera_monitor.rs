//! Camera-monitor GPU/egui bridge, independent of authoring and playback.

use super::EditorApp;
use crate::viewport::monitor_render::CameraMonitorRenderer;
use myth::prelude::Engine;

#[derive(Default)]
pub(super) struct CameraMonitorWorkspace {
    renderer: CameraMonitorRenderer,
    texture: Option<egui::TextureId>,
    generation: u64,
    revision: Option<(u64, u32)>,
}

impl CameraMonitorWorkspace {
    pub(super) fn invalidate_history(&mut self) {
        self.renderer.invalidate_history();
    }
}

impl EditorApp {
    pub(super) fn render_camera_monitor(&mut self, engine: &mut Engine) {
        // Actions can enter Play or a different view after this frame's UI
        // layout. Do not observe an unprepared authoring scene for that frame.
        let size = self.ui_state.camera_monitor.requested_size.filter(|_| {
            self.preview.is_none()
                && self.material_preview.is_none()
                && self.ui_state.camera_view == crate::viewport::camera::CameraView::Editor
        });
        let Some(size) = size else {
            if let Some(texture) = self.camera_monitor.texture.take() {
                self.ui_pass.free_native_texture(texture);
            }
            self.camera_monitor = CameraMonitorWorkspace::default();
            self.ui_state.camera_monitor.clear_image();
            return;
        };
        let loaded = self
            .agent_animation_preview
            .as_mut()
            .or(self.agent_preview.as_mut())
            .or(self.pose.as_mut().map(|pose| &mut pose.loaded))
            .unwrap_or(&mut self.loaded);
        let stamp = (self.session.revision(), loaded.scene.id());
        if self.camera_monitor.revision != Some(stamp) {
            self.camera_monitor.renderer.invalidate_history();
            self.camera_monitor.revision = Some(stamp);
        }
        let result = self.camera_monitor.renderer.render(
            &engine.renderer,
            loaded,
            &self.ui_state.camera_monitor.camera,
            size,
            engine.frame_time(),
        );
        let state = &mut self.ui_state.camera_monitor;
        match result {
            Ok(id) => {
                let generation = self.camera_monitor.renderer.generation();
                if self.camera_monitor.texture.is_none()
                    || generation != self.camera_monitor.generation
                {
                    let view = self
                        .camera_monitor
                        .renderer
                        .texture()
                        .expect("rendered target")
                        .create_view(&wgpu::TextureViewDescriptor {
                            format: Some(wgpu::TextureFormat::Rgba8Unorm),
                            ..Default::default()
                        });
                    let device = engine.renderer.device().expect("initialized device");
                    if let Some(id) = self.camera_monitor.texture {
                        self.ui_pass.update_native_texture(
                            device,
                            id,
                            &view,
                            wgpu::FilterMode::Linear,
                        );
                    } else {
                        self.camera_monitor.texture = Some(self.ui_pass.register_native_texture(
                            device,
                            &view,
                            wgpu::FilterMode::Linear,
                        ));
                    }
                    self.camera_monitor.generation = generation;
                }
                state.texture = self.camera_monitor.texture;
                state.rendered_camera = Some(id);
                state.rendered_scene = Some(loaded.scene.id());
                state.status = None;
            }
            Err(error) => {
                state.clear_image();
                state.status = Some(error);
            }
        }
    }

    pub(super) fn invalidate_view_history(&mut self) {
        self.viewport.invalidate_scene_history();
        self.camera_monitor.renderer.invalidate_history();
    }
}
