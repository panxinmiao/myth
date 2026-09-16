//! Camera-monitor GPU/egui bridge, independent of authoring and playback.

use super::EditorApp;
use crate::viewport::monitor_render::CameraMonitorRenderer;
use myth::prelude::AssetServer;
use myth::renderer::renderer::FrameTime;
use myth::scene::SceneFrame;
use myth_egui::UiPass;
use myth_scene_io::SceneBindings;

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
    pub(super) fn render(
        &mut self,
        main: &myth::Renderer,
        frame: &SceneFrame<'_>,
        bindings: &SceneBindings,
        assets: &AssetServer,
        state: &mut crate::viewport::monitor::MonitorUiState,
        ui_pass: &mut UiPass,
        enabled: bool,
        revision: u64,
        time: FrameTime,
    ) {
        // Actions can enter Play or a different view after this frame's UI
        // layout. Do not observe an unprepared authoring scene for that frame.
        let size = state.requested_size.filter(|_| enabled);
        let Some(size) = size else {
            if let Some(texture) = self.texture.take() {
                ui_pass.free_native_texture(texture);
            }
            *self = CameraMonitorWorkspace::default();
            state.clear_image();
            return;
        };
        let stamp = (revision, frame.id().scene_id());
        if self.revision != Some(stamp) {
            self.renderer.invalidate_history();
            self.revision = Some(stamp);
        }
        let result = self
            .renderer
            .render(main, frame, bindings, assets, &state.camera, size, time);
        match result {
            Ok(id) => {
                let generation = self.renderer.generation();
                if self.texture.is_none() || generation != self.generation {
                    let view = self
                        .renderer
                        .texture()
                        .expect("rendered target")
                        .create_view(&wgpu::TextureViewDescriptor {
                            format: Some(wgpu::TextureFormat::Rgba8Unorm),
                            ..Default::default()
                        });
                    let device = main.device().expect("initialized device");
                    if let Some(id) = self.texture {
                        ui_pass.update_native_texture(device, id, &view, wgpu::FilterMode::Linear);
                    } else {
                        self.texture = Some(ui_pass.register_native_texture(
                            device,
                            &view,
                            wgpu::FilterMode::Linear,
                        ));
                    }
                    self.generation = generation;
                }
                state.texture = self.texture;
                state.rendered_camera = Some(id);
                state.rendered_scene = Some(frame.id().scene_id());
                state.status = None;
            }
            Err(error) => {
                state.clear_image();
                state.status = Some(error);
            }
        }
    }
}

impl EditorApp {
    pub(super) fn invalidate_view_history(&mut self) {
        self.viewport.invalidate_scene_history();
        self.camera_monitor.renderer.invalidate_history();
    }
}
