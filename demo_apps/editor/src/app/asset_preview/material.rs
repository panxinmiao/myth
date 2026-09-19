//! One isolated material draft, with bounded asynchronous loading and a retained
//! GPU view. Submitted documents already contain only the preview studio.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use myth_scene_io::{LoadedScene, SceneDocument};
use tokio::task::JoinHandle;

use super::{PreviewScene, TextureRegistry, unit_bounds};
use crate::{
    assets::workspace::PreviewState,
    scene::{runtime_sync, workflow},
};

const DEBOUNCE: Duration = Duration::from_millis(100);

struct Request {
    generation: u64,
    key: String,
    document: Arc<SceneDocument>,
    base: PathBuf,
    ready_at: Instant,
}

struct Loading {
    generation: u64,
    task: JoinHandle<Result<LoadedScene, String>>,
}

#[derive(Default)]
pub(in crate::app) struct MaterialDraftPreview {
    generation: u64,
    request: Option<Request>,
    loading: Option<Loading>,
    scene: Option<PreviewScene>,
    installed: Option<u64>,
    installed_source: Option<(Arc<SceneDocument>, PathBuf)>,
    failed: Option<(u64, String)>,
}

impl Drop for MaterialDraftPreview {
    fn drop(&mut self) {
        if let Some(loading) = &self.loading {
            loading.task.abort();
        }
    }
}

impl MaterialDraftPreview {
    /// Call once per changed draft, never once per UI frame. Ownership is moved
    /// into the pending request; launching/retrying clones only the Arc.
    pub(in crate::app) fn submit(&mut self, document: SceneDocument, base: PathBuf) -> u64 {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("material preview generation exhausted");
        self.request = Some(Request {
            generation: self.generation,
            key: format!("material-draft:{}", self.generation),
            document: Arc::new(document),
            base,
            ready_at: Instant::now() + DEBOUNCE,
        });
        self.failed = None;
        self.generation
    }

    /// Consumes this frame's widget demand and orbit gestures. Hidden previews
    /// poll finished CPU work but neither start a load nor submit GPU commands.
    pub(in crate::app) fn render(
        &mut self,
        main: &myth::Renderer,
        state: &mut PreviewState,
        ui: &mut impl TextureRegistry,
    ) {
        let visible = std::mem::take(&mut state.requested);
        let delta = std::mem::take(&mut state.orbit_delta);
        let zoom = std::mem::take(&mut state.zoom);
        let reset = std::mem::take(&mut state.reset);
        self.poll(ui);
        state.texture = self
            .request
            .as_ref()
            .filter(|request| self.installed == Some(request.generation))
            .and_then(|_| self.scene.as_ref().and_then(|scene| scene.texture));
        if !visible {
            return;
        }
        if reset && self.failed.take().is_some() {
            self.installed = None;
            if let Some(request) = &mut self.request {
                request.ready_at = Instant::now();
            }
        }
        if let Some(scene) = &mut self.scene {
            scene.orbit.apply(delta, zoom, reset);
            if reset || delta != egui::Vec2::ZERO || zoom != 0.0 {
                scene.view.invalidate();
            }
        }
        self.start_ready(visible, Instant::now());
        state.failed = false;
        state.status = None;
        let Some(request) = &self.request else {
            state.key = None;
            state.texture = None;
            return;
        };
        state.key.get_or_insert_default().clone_from(&request.key);
        if let Some((generation, error)) = &self.failed
            && *generation == request.generation
        {
            state.failed = true;
            state.status = Some(error.clone());
            return;
        }
        if self.installed != Some(request.generation) {
            state.status = Some("Updating material draft preview…".into());
            return;
        }
        let Some(scene) = &mut self.scene else {
            return;
        };
        match scene.render(main) {
            Ok(ready) => {
                state.texture = Some(scene.register(main, ui));
                if let Some(renderer) = &mut scene.renderer {
                    renderer.maybe_prune();
                }
                if !ready {
                    state.status = Some("Preparing material image…".into());
                }
            }
            Err(error) => {
                self.failed = Some((request.generation, error.clone()));
                state.failed = true;
                state.status = Some(error);
            }
        }
    }

    /// Call while the texture registry is still alive, before closing or
    /// changing the material workspace. An old CPU worker remains in its single
    /// slot until completion: an already running source-hash blocking task
    /// cannot be cancelled by aborting its outer future.
    pub(in crate::app) fn clear(
        &mut self,
        state: &mut PreviewState,
        ui: &mut impl TextureRegistry,
    ) {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("material preview generation exhausted");
        self.request = None;
        self.installed = None;
        self.installed_source = None;
        self.failed = None;
        if let Some(scene) = self.scene.take()
            && let Some(texture) = scene.texture
        {
            ui.free_native_texture(texture);
        }
        *state = PreviewState::default();
    }

    fn start_ready(&mut self, visible: bool, now: Instant) {
        let Some(request) = &self.request else {
            return;
        };
        if !visible
            || self.loading.is_some()
            || now < request.ready_at
            || self.installed == Some(request.generation)
            || self
                .failed
                .as_ref()
                .is_some_and(|(generation, _)| *generation == request.generation)
        {
            return;
        }
        // Common parameter drags update the existing material's publication
        // guard. They keep the resource namespace, GPU pipelines and textures,
        // and never reload source files. This runs once per accepted request.
        if let Some(scene) = &mut self.scene
            && let Some((before, base)) = &self.installed_source
            && *base == request.base
            && request.document.behaviors.is_empty()
            && runtime_sync::patch(&mut scene.loaded, before, &request.document).is_ok()
        {
            scene.view.invalidate();
            scene.frames = 0;
            scene.started = None;
            self.installed = Some(request.generation);
            self.installed_source = Some((request.document.clone(), request.base.clone()));
            return;
        }
        let document = request.document.clone();
        let base = request.base.clone();
        self.loading = Some(Loading {
            generation: request.generation,
            task: tokio::spawn(async move {
                if !document.behaviors.is_empty() {
                    return Err(
                        "Material previews require an isolated studio without scene behaviors."
                            .into(),
                    );
                }
                workflow::instantiate_document(&document, &base)
                    .await
                    .map_err(|error| error.to_string())
            }),
        });
    }

    fn poll(&mut self, ui: &mut impl TextureRegistry) {
        if !self
            .loading
            .as_ref()
            .is_some_and(|loading| loading.task.is_finished())
        {
            return;
        }
        let loading = self.loading.take().expect("finished material preview load");
        let result = pollster::block_on(loading.task)
            .unwrap_or_else(|error| Err(format!("Material preview loader stopped: {error}")));
        if self.request.as_ref().map(|request| request.generation) != Some(loading.generation) {
            return;
        }
        match result {
            Ok(loaded) => {
                let mut next = PreviewScene::new(loaded, Some(unit_bounds()), false, false);
                if let Some(previous) = self.scene.take() {
                    next.orbit = previous.orbit;
                    next.view = previous.view;
                    next.view.restart_sequence();
                    if let Some(texture) = previous.texture {
                        ui.free_native_texture(texture);
                    }
                }
                // A dependency/structure change uses a fresh GPU owner. The
                // former renderer's resource caches drop with its scene rather
                // than accumulating old texture namespaces for the cache TTL.
                self.scene = Some(next);
                self.installed = Some(loading.generation);
                self.installed_source = self
                    .request
                    .as_ref()
                    .map(|request| (request.document.clone(), request.base.clone()));
                self.failed = None;
            }
            Err(error) => self.failed = Some((loading.generation, error)),
        }
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Exact authored parameter publication.
mod tests {
    use super::*;
    use myth_scene_io::{AssetDocument, MaterialDocument};

    #[derive(Default)]
    struct NoTextures {
        freed: Vec<egui::TextureId>,
    }

    impl TextureRegistry for NoTextures {
        fn register_native_texture(
            &mut self,
            _: &wgpu::Device,
            _: &wgpu::TextureView,
            _: wgpu::FilterMode,
        ) -> egui::TextureId {
            panic!("CPU scheduling must not register a GPU texture");
        }
        fn free_native_texture(&mut self, id: egui::TextureId) {
            self.freed.push(id);
        }
    }

    fn document(color: [f32; 4]) -> SceneDocument {
        let mut source = SceneDocument::new();
        source.assets.insert(
            "draft".into(),
            AssetDocument::Material(MaterialDocument::unlit(color)),
        );
        crate::assets::materials::library::preview_document(&source, "draft").unwrap()
    }

    async fn finish(preview: &MaterialDraftPreview) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while preview
            .loading
            .as_ref()
            .is_some_and(|loading| !loading.task.is_finished())
        {
            assert!(
                Instant::now() < deadline,
                "material CPU preview load timed out"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test]
    async fn material_draft_debounces_and_hidden_demand_never_loads_or_renders() {
        let mut preview = MaterialDraftPreview::default();
        preview.submit(document([1.0, 0.0, 0.0, 1.0]), ".".into());
        preview.start_ready(true, Instant::now());
        assert!(preview.loading.is_none());
        let ready = preview.request.as_ref().unwrap().ready_at;
        preview.start_ready(false, ready);
        assert!(preview.loading.is_none());
        let mut state = PreviewState::default();
        let mut registry = NoTextures::default();
        preview.render(
            &myth::Renderer::new(
                myth::renderer::RendererInitConfig::default(),
                myth::renderer::RendererSettings::default(),
            ),
            &mut state,
            &mut registry,
        );
        assert!(preview.loading.is_none() && preview.scene.is_none());
        preview.start_ready(true, ready);
        finish(&preview).await;
        preview.poll(&mut registry);
        assert_eq!(preview.installed, Some(preview.generation));
        let scene = preview.scene.as_ref().unwrap();
        assert!(
            (scene.orbit.radius - 3.0_f32.sqrt()).abs() < 1e-5,
            "floor must not enlarge framing bounds"
        );
        preview.render(
            &myth::Renderer::new(
                myth::renderer::RendererInitConfig::default(),
                myth::renderer::RendererSettings::default(),
            ),
            &mut state,
            &mut registry,
        );
        assert!(preview.scene.as_ref().unwrap().renderer.is_none());
        assert_eq!(preview.scene.as_ref().unwrap().frames, 0);
    }

    #[tokio::test]
    async fn material_draft_single_worker_discards_obsolete_success_and_error() {
        let mut preview = MaterialDraftPreview::default();
        let mut registry = NoTextures::default();
        let old = preview.submit(document([1.0, 0.0, 0.0, 1.0]), ".".into());
        let (send, receive) = tokio::sync::oneshot::channel();
        preview.loading = Some(Loading {
            generation: old,
            task: tokio::spawn(async move {
                receive.await.unwrap();
                workflow::instantiate_document(
                    &document([1.0, 0.0, 0.0, 1.0]),
                    std::path::Path::new("."),
                )
                .await
                .map_err(|error| error.to_string())
            }),
        });
        let latest_document = document([0.0, 0.0, 1.0, 1.0]);
        let latest = preview.submit(latest_document.clone(), ".".into());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        assert_eq!(preview.loading.as_ref().unwrap().generation, old);
        send.send(()).unwrap();
        finish(&preview).await;
        preview.poll(&mut registry);
        assert!(preview.scene.is_none() && preview.failed.is_none());
        preview.loading = Some(Loading {
            generation: old,
            task: tokio::spawn(async { Err("obsolete failure".into()) }),
        });
        finish(&preview).await;
        preview.poll(&mut registry);
        assert!(preview.failed.is_none());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        finish(&preview).await;
        preview.poll(&mut registry);
        assert_eq!(preview.installed, Some(latest));
        assert_eq!(
            preview
                .scene
                .as_ref()
                .unwrap()
                .loaded
                .bindings
                .asset_documents["draft"],
            latest_document.assets["draft"]
        );
    }

    #[tokio::test]
    async fn material_draft_parameters_keep_runtime_and_dependencies_release_old_texture() {
        let mut preview = MaterialDraftPreview::default();
        let mut registry = NoTextures::default();
        preview.submit(document([1.0, 0.0, 0.0, 1.0]), ".".into());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        finish(&preview).await;
        preview.poll(&mut registry);
        let scene = preview.scene.as_mut().unwrap();
        let original_scene_id = scene.loaded.scene.id();
        let original_assets = scene.loaded.assets.clone();
        let texture = egui::TextureId::User(72);
        scene.texture = Some(texture);
        let generation = preview.submit(document([0.0, 0.0, 1.0, 1.0]), ".".into());
        let mut state = PreviewState::default();
        preview.render(
            &myth::Renderer::new(
                myth::renderer::RendererInitConfig::default(),
                myth::renderer::RendererSettings::default(),
            ),
            &mut state,
            &mut registry,
        );
        assert!(
            state.texture.is_none(),
            "pending draft must not show the old image"
        );
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        assert!(preview.loading.is_none());
        assert_eq!(preview.installed, Some(generation));
        let scene = preview.scene.as_ref().unwrap();
        assert_eq!(scene.loaded.scene.id(), original_scene_id);
        assert!(scene.loaded.assets.same_namespace(&original_assets));
        assert_eq!(scene.texture, Some(texture));
        assert!(registry.freed.is_empty());
        let material = scene
            .loaded
            .assets
            .materials
            .get(scene.loaded.bindings.assets.materials["draft"])
            .unwrap();
        assert_eq!(
            material.as_unlit().unwrap().uniforms().color.to_array(),
            [0.0, 0.0, 1.0, 1.0]
        );
        drop(material);

        let mut next = document([1.0; 4]);
        next.assets.insert(
            "draft".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
        );
        preview.submit(next, ".".into());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        finish(&preview).await;
        preview.poll(&mut registry);
        assert_eq!(registry.freed, vec![texture]);
        let scene = preview.scene.as_ref().unwrap();
        assert_ne!(scene.loaded.scene.id(), original_scene_id);
        assert!(!scene.loaded.assets.same_namespace(&original_assets));
        assert!(scene.renderer.is_none() && scene.texture.is_none());
    }

    #[tokio::test]
    async fn material_draft_clear_releases_texture_and_invalidates_pending_result() {
        let mut preview = MaterialDraftPreview::default();
        let mut registry = NoTextures::default();
        preview.submit(document([1.0; 4]), ".".into());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        finish(&preview).await;
        preview.poll(&mut registry);
        let id = egui::TextureId::User(71);
        preview.scene.as_mut().unwrap().texture = Some(id);
        let mut next = document([0.0, 1.0, 0.0, 1.0]);
        next.assets.insert(
            "draft".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
        );
        let pending = preview.submit(next, ".".into());
        preview.start_ready(true, preview.request.as_ref().unwrap().ready_at);
        let mut state = PreviewState {
            texture: Some(id),
            requested: true,
            ..Default::default()
        };
        preview.clear(&mut state, &mut registry);
        assert_eq!(registry.freed, vec![id]);
        assert_eq!(preview.loading.as_ref().unwrap().generation, pending);
        assert!(state.texture.is_none() && preview.scene.is_none() && preview.request.is_none());
        finish(&preview).await;
        preview.poll(&mut registry);
        assert!(preview.scene.is_none() && preview.failed.is_none() && preview.installed.is_none());
    }

    #[test]
    #[ignore = "requires a native GPU"]
    fn material_draft_preview_gpu_changes_pixels_retains_orbit_and_releases_texture() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut engine = myth::prelude::Engine::default();
        runtime
            .block_on(engine.init_headless(320, 320, None))
            .unwrap();
        let mut registry = myth_egui::Renderer::new(
            engine.renderer.device().unwrap(),
            engine.renderer.surface_format().unwrap(),
            myth_egui::RendererOptions::default(),
        );
        let mut preview = MaterialDraftPreview::default();
        let mut state = PreviewState::default();
        let mut images = Vec::new();
        let mut texture = None;
        let mut orbit = None;
        let output = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/material-draft-preview");
        std::fs::create_dir_all(&output).unwrap();
        for (name, color) in [
            ("red", [1.0, 0.0, 0.0, 1.0]),
            ("blue", [0.0, 0.0, 1.0, 1.0]),
        ] {
            preview.submit(document(color), ".".into());
            preview.request.as_mut().unwrap().ready_at = Instant::now();
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                assert!(Instant::now() < deadline, "material preview timed out");
                state.requested = true;
                preview.render(&engine.renderer, &mut state, &mut registry);
                assert!(!state.failed, "{:?}", state.status);
                if preview.installed == Some(preview.generation)
                    && preview.scene.as_ref().is_some_and(PreviewScene::ready)
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if let Some(texture) = texture {
                assert_eq!(state.texture, Some(texture));
            }
            texture = state.texture;
            let scene = preview.scene.as_mut().unwrap();
            if let Some((yaw, distance)) = orbit {
                assert_eq!(scene.orbit.yaw.to_bits(), yaw);
                assert_eq!(scene.orbit.distance.to_bits(), distance);
            }
            let pixels = scene.renderer.as_mut().unwrap().readback_pixels().unwrap();
            let channel = if name == "red" { 0 } else { 2 };
            assert!(
                pixels
                    .chunks_exact(4)
                    .filter(|pixel| {
                        pixel[channel] > 100
                            && u16::from(pixel[channel]) > u16::from(pixel[(channel + 2) % 3]) + 50
                    })
                    .count()
                    > 500
            );
            image::save_buffer(
                output.join(format!("{name}.png")),
                &pixels,
                320,
                320,
                image::ColorType::Rgba8,
            )
            .unwrap();
            images.push(pixels);
            state.requested = true;
            state.orbit_delta = egui::vec2(17.0, 3.0);
            state.zoom = 20.0;
            preview.render(&engine.renderer, &mut state, &mut registry);
            let scene = preview.scene.as_ref().unwrap();
            orbit = Some((scene.orbit.yaw.to_bits(), scene.orbit.distance.to_bits()));
            let frames = scene.frames;
            for _ in 0..3 {
                preview.render(&engine.renderer, &mut state, &mut registry);
            }
            assert_eq!(preview.scene.as_ref().unwrap().frames, frames);
        }
        assert!(
            images[0]
                .chunks_exact(4)
                .zip(images[1].chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count()
                > 500
        );
        preview.clear(&mut state, &mut registry);
        assert!(state.texture.is_none() && preview.scene.is_none());
    }
}
