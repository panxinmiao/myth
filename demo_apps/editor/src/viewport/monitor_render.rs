//! Retained GPU rendering for the camera monitor. The scene is evaluated once
//! by the editor; each camera consumes the same read-only scene publication.

use myth::prelude::{AssetServer, NodeHandle};
use myth::renderer::ViewInstance;
use myth::renderer::graph::core::RdgAttemptOutcome;
use myth::renderer::renderer::FrameTime;
use myth::scene::{CameraProjectionFit, SceneFrame};
use myth_preview::PreviewRenderExtension;
use myth_scene_io::{CameraDocument, SceneBindings};

use super::camera::CameraView;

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
    camera: Option<CameraKey>,
    view: ViewInstance,
    extension: crate::demo_support::PreviewAdapter,
    generation: u64,
}

impl CameraMonitorRenderer {
    /// Scene simulation and pose evaluation belong to the caller. This view
    /// has independent history and may render in any order with other views.
    pub fn render(
        &mut self,
        main: &myth::Renderer,
        frame: &SceneFrame<'_>,
        bindings: &SceneBindings,
        assets: &AssetServer,
        target: &CameraView,
        size: [u32; 2],
        time: FrameTime,
    ) -> Result<String, String> {
        if size.contains(&0) || size.iter().any(|&side| side > 960) {
            return Err("Camera monitor output must be within 1–960 pixels per side.".into());
        }
        let scene = frame.scene();
        let handle = match target {
            CameraView::ActiveScene => scene.active_camera,
            CameraView::Camera(id) => bindings.nodes.get(id).copied(),
            CameraView::Editor => None,
        }
        .ok_or("The requested scene camera is unavailable.")?;
        let id = bindings
            .nodes
            .iter()
            .find_map(|(id, &node)| (node == handle).then(|| id.clone()))
            .ok_or("The requested camera has no scene binding.")?;
        let source = scene
            .cameras
            .get(handle)
            .ok_or("The selected node is no longer a camera.")?;
        let world = scene
            .world_transform(handle)
            .ok_or("The scene camera has an invalid lens or transform.")?;
        let settings = CameraDocument::from_runtime(source).map_err(|error| error.to_string())?;
        let key = CameraKey {
            scene: scene.id(),
            node: handle,
            settings,
            size,
        };
        if self
            .camera
            .as_ref()
            .is_none_or(|previous| previous.scene != key.scene)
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
        if self.camera.as_ref().is_none_or(|previous| previous != &key) {
            self.view.invalidate();
            self.camera = Some(key);
        }
        self.view.show_helpers = false;
        self.view.camera_settings.projection_fit = CameraProjectionFit::PreserveAspect;
        let sample = source
            .sample_for_world(&world)
            .ok_or("The scene camera has an invalid transform.")?;
        self.extension
            .prepare(renderer, scene, assets)
            .map_err(|error| error.to_string())?;
        let composer = renderer
            .begin_view(frame, &mut self.view, &sample, assets, time)
            .ok_or("Unable to render the camera monitor.")?;
        self.extension.inject(composer).render();
        if renderer
            .latest_rdg_diagnostics()
            .is_none_or(|frame| frame.outcome() != RdgAttemptOutcome::Submitted)
        {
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
        self.view.invalidate();
    }
}
