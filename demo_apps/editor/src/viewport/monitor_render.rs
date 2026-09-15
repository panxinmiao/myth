//! Retained GPU rendering for the camera monitor. The scene is evaluated once
//! by the editor; this observer renders it before the main view settles history.

use myth::prelude::{Camera, NodeHandle};
use myth::renderer::graph::core::RdgAttemptOutcome;
use myth::renderer::renderer::FrameTime;
use myth_preview::PreviewRenderExtension;
use myth_scene_io::{CameraDocument, LoadedScene};

use super::camera::{CameraView, valid_camera_world};

#[derive(PartialEq)]
struct CameraKey {
    scene: u32,
    node: NodeHandle,
    settings: CameraDocument,
    size: [u32; 2],
}

#[derive(Default)]
pub struct CameraMonitorRenderer {
    renderer: Option<myth::Renderer>,
    camera: Option<(CameraKey, Camera)>,
    extension: crate::demo_support::PreviewAdapter,
    generation: u64,
}

impl CameraMonitorRenderer {
    /// The caller must prepare the scene's transforms/skins once, then render
    /// this view BEFORE the main renderer consumes the scene mutation history.
    pub fn render(
        &mut self,
        main: &myth::Renderer,
        loaded: &mut LoadedScene,
        target: &CameraView,
        size: [u32; 2],
        time: FrameTime,
    ) -> Result<String, String> {
        if size.contains(&0) || size.iter().any(|&side| side > 960) {
            return Err("Camera monitor output must be within 1–960 pixels per side.".into());
        }
        let handle = match target {
            CameraView::ActiveScene => loaded.scene.active_camera,
            CameraView::Camera(id) => loaded.node(id),
            CameraView::Editor => None,
        }
        .ok_or("The requested scene camera is unavailable.")?;
        let id = loaded
            .bindings
            .nodes
            .iter()
            .find_map(|(id, &node)| (node == handle).then(|| id.clone()))
            .ok_or("The requested camera has no scene binding.")?;
        let source = loaded
            .scene
            .cameras
            .get(handle)
            .ok_or("The selected node is no longer a camera.")?;
        let world = valid_camera_world(loaded, handle)
            .ok_or("The scene camera has an invalid lens or transform.")?;
        let settings = CameraDocument::from_runtime(source).map_err(|error| error.to_string())?;
        let key = CameraKey {
            scene: loaded.scene.id(),
            node: handle,
            settings,
            size,
        };
        if self
            .camera
            .as_ref()
            .is_none_or(|(previous, _)| previous.scene != key.scene)
        {
            // Release caches that belonged to a departed scene, keeping memory
            // bounded while switching projects or temporary pose scenes.
            self.renderer = None;
            self.extension = crate::demo_support::PreviewAdapter::default();
        }
        if self.renderer.is_none() {
            self.renderer = Some(
                main.create_offscreen_view(size[0], size[1])
                    .map_err(|error| error.to_string())?,
            );
            self.generation = self.generation.wrapping_add(1);
        }
        let renderer = self
            .renderer
            .as_mut()
            .expect("initialized monitor renderer");
        if renderer.size() != (size[0], size[1]) {
            renderer.resize(size[0], size[1]);
            self.generation = self.generation.wrapping_add(1);
        }
        renderer.update_settings(main.settings().clone());
        if self
            .camera
            .as_ref()
            .is_none_or(|(previous, _)| previous != &key)
        {
            let mut camera = source.clone();
            camera.set_viewport_size(size[0] as f32, size[1] as f32);
            camera.set_aspect(source.aspect());
            camera.mark_camera_cut();
            self.camera = Some((key, camera));
        }
        let camera = &mut self.camera.as_mut().expect("prepared monitor camera").1;
        camera.step_frame();
        camera.update_view_projection(&world);
        // Morph previous weights currently belong to the primary scene
        // submission. An offscreen-only mesh may have a stale velocity baseline;
        // reject temporal history here rather than settling shared scene state.
        if loaded
            .scene
            .meshes
            .iter()
            .any(|(_, mesh)| !mesh.morph_target_influences().is_empty())
        {
            camera.mark_camera_cut();
        }
        let snapshot = camera.extract_render_camera();
        self.extension
            .prepare(renderer, &loaded.scene, &loaded.assets)
            .map_err(|error| error.to_string())?;
        let composer = renderer
            .begin_frame(&mut loaded.scene, snapshot, &loaded.assets, time)
            .ok_or("Unable to render the camera monitor.")?;
        self.extension.inject(composer).render();
        if renderer
            .latest_rdg_diagnostics()
            .is_none_or(|frame| frame.outcome() != RdgAttemptOutcome::Submitted)
        {
            camera.mark_camera_cut();
            return Err("The camera monitor frame could not be submitted.".into());
        }
        Ok(id)
    }

    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.renderer.as_ref()?.headless_texture()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn invalidate_history(&mut self) {
        if let Some((_, camera)) = &mut self.camera {
            camera.mark_camera_cut();
        }
    }
}
