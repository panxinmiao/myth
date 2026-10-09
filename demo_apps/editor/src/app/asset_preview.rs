//! Isolated asset scenes and retained shared-device views. Nothing here borrows
//! the authoring scene or installs an imported asset into the active document.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use glam::{Affine3A, Vec3};
use myth::prelude::{Camera, Light, Transform};
use myth::renderer::graph::core::RdgAttemptOutcome;
use myth::renderer::renderer::FrameTime;
use myth::renderer::{RenderPath, ViewInstance};
use myth::resources::{AntiAliasingMode, BoundingBox};
use myth_egui::UiPass;
use myth_scene_io::{
    AssetDocument, BackgroundDocument, BackgroundMappingDocument, GeometryDocument, LoadedScene,
    MaterialDocument, MeshDocument, NodeDocument, SceneDocument, TextureColorSpace,
    TextureDocument, TextureSlotDocument, ToneMappingDocumentMode,
};
use tokio::task::JoinHandle;

use crate::assets::gaussian::import::{self as gaussian, GaussianImportFormat};
use crate::assets::library::{self, LibraryKind};
use crate::assets::workspace::{AssetSelection, WorkspaceState};
use crate::scene::{session::EditorSession, workflow};

pub(super) mod material;
mod motion;

const IMAGE_SIDE: u32 = 320;
const RESIDENT_SCENES: usize = 2;
const THUMBNAILS: usize = 64;
const LOAD_FAILURES: usize = 64;

/// The same scheduler runs against the desktop UI pass and a headless egui
/// renderer, so demand, cache eviction and texture ownership can be exercised
/// with real GPU resources without creating a native window.
pub(super) trait TextureRegistry {
    fn register_native_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> egui::TextureId;
    fn free_native_texture(&mut self, id: egui::TextureId);
}

impl TextureRegistry for UiPass {
    fn register_native_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> egui::TextureId {
        UiPass::register_native_texture(self, device, view, filter)
    }
    fn free_native_texture(&mut self, id: egui::TextureId) {
        UiPass::free_native_texture(self, id);
    }
}

#[cfg(test)]
impl TextureRegistry for myth_egui::Renderer {
    fn register_native_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        filter: wgpu::FilterMode,
    ) -> egui::TextureId {
        myth_egui::Renderer::register_native_texture(self, device, view, filter)
    }
    fn free_native_texture(&mut self, id: egui::TextureId) {
        self.free_texture(&id);
    }
}

type LoadResult = Result<PreparedPreview, String>;

// Worker results contain CPU resources only. Renderer graph storage is owned
// by the UI/render thread and is deliberately not Send.
struct PreparedPreview {
    loaded: LoadedScene,
    fixed_bounds: Option<BoundingBox>,
    flat: bool,
    studio: bool,
    motion: Option<motion::MotionPlayback>,
}

impl PreparedPreview {
    fn new(
        loaded: LoadedScene,
        fixed_bounds: Option<BoundingBox>,
        flat: bool,
        studio: bool,
    ) -> Self {
        Self {
            loaded,
            fixed_bounds,
            flat,
            studio,
            motion: None,
        }
    }

    fn into_scene(self) -> PreviewScene {
        let mut scene = PreviewScene::new(self.loaded, self.fixed_bounds, self.flat, self.studio);
        scene.motion = self.motion;
        scene
    }
}

struct Loading {
    key: String,
    generation: u64,
    task: JoinHandle<LoadResult>,
}

struct Thumbnail {
    // Retain the immutable copy, independently of its originating renderer.
    _image: wgpu::Texture,
    id: egui::TextureId,
    used: u64,
}

#[derive(Default)]
pub(super) struct AssetPreviewWorkspace {
    root: Option<PathBuf>,
    loading: Option<Loading>,
    scenes: BTreeMap<String, PreviewScene>,
    thumbnails: BTreeMap<String, Thumbnail>,
    failures: BTreeMap<String, String>,
    clock: u64,
    generation: u64,
}

impl Drop for AssetPreviewWorkspace {
    fn drop(&mut self) {
        if let Some(loading) = &self.loading {
            loading.task.abort();
        }
    }
}

struct PreviewScene {
    loaded: LoadedScene,
    renderer: Option<myth::Renderer>,
    view: ViewInstance,
    texture: Option<egui::TextureId>,
    orbit: Orbit,
    camera: Camera,
    used: u64,
    frames: u32,
    started: Option<Instant>,
    motion: Option<motion::MotionPlayback>,
}

#[derive(Clone, Copy)]
struct Orbit {
    target: Vec3,
    radius: f32,
    distance: f32,
    yaw: f32,
    pitch: f32,
    flat: bool,
}

impl Orbit {
    fn framed(bounds: BoundingBox, flat: bool) -> Self {
        let (target, radius) = if bounds.is_finite() && bounds.min.cmple(bounds.max).all() {
            (
                bounds.center(),
                (bounds.size().length() * 0.5).clamp(0.01, 1.0e6),
            )
        } else {
            (Vec3::ZERO, 1.0)
        };
        let mut orbit = Self {
            target,
            radius,
            distance: 1.0,
            yaw: 0.0,
            pitch: 0.0,
            flat,
        };
        orbit.reset();
        orbit
    }

    fn reset(&mut self) {
        self.distance = self.radius / (22.5_f32.to_radians().sin()) * 1.15;
        self.yaw = if self.flat { 0.0 } else { 0.55 };
        self.pitch = if self.flat { 0.0 } else { 0.25 };
    }

    fn apply(&mut self, delta: egui::Vec2, zoom: f32, reset: bool) {
        if reset {
            self.reset();
        }
        if delta.x.is_finite() && delta.y.is_finite() {
            self.yaw = (self.yaw - delta.x * 0.008) % std::f32::consts::TAU;
            self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.45, 1.45);
        }
        if zoom.is_finite() {
            self.distance = (self.distance * (-zoom.clamp(-500.0, 500.0) * 0.002).exp())
                .clamp(self.radius * 0.15, self.radius * 50.0);
        }
    }

    fn world(&self) -> Affine3A {
        let offset = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        let mut pose = Transform::new();
        pose.position = self.target + offset * self.distance;
        pose.look_at(self.target, Vec3::Y);
        pose.update_local_matrix();
        *pose.local_matrix()
    }
}

impl AssetPreviewWorkspace {
    pub(super) fn invalidate(&mut self, ui: &mut UiPass) {
        self.clear(ui);
    }

    /// UI demand is consumed once. A hidden inspector and hidden asset grid do
    /// not load or render anything; retained resources remain bounded.
    pub(super) fn render(
        &mut self,
        main: &myth::Renderer,
        root: Option<&Path>,
        state: &mut WorkspaceState,
        ui: &mut impl TextureRegistry,
    ) {
        if self.root.as_deref() != root {
            self.clear(ui);
            self.root = root.map(Path::to_path_buf);
            state.thumbnails.clear();
            state.preview.texture = None;
            state.preview.key = None;
        }
        self.clock = self.clock.wrapping_add(1);
        let requested = std::mem::take(&mut state.preview.requested);
        let delta = std::mem::take(&mut state.preview.orbit_delta);
        let zoom = std::mem::take(&mut state.preview.zoom);
        let reset = std::mem::take(&mut state.preview.reset);
        let selected = requested.then(|| state.selected.clone()).flatten();
        let selected_key = selected.as_ref().map(AssetSelection::key);
        for (key, scene) in &mut self.scenes {
            if selected_key.as_ref() != Some(key)
                && let Some(motion) = &mut scene.motion
            {
                motion.suspend();
            }
        }
        if reset
            && let Some(key) = selected_key.as_ref()
            && self.failures.remove(key).is_some()
            && let Some(scene) = self.scenes.remove(key)
            && let Some(id) = scene.texture
        {
            ui.free_native_texture(id);
        }
        let visible = std::mem::take(&mut state.visible_assets);
        let visible_keys: Vec<_> = visible.iter().map(AssetSelection::key).collect();

        // Keep the single slot until its worker finishes. Aborting an outer
        // task cannot cancel an already running spawn_blocking source hash.
        // Demand changes discard stale results instead of orphaning workers.
        if self
            .loading
            .as_ref()
            .is_some_and(|loading| loading.task.is_finished())
        {
            let mut loading = self.loading.take().expect("finished asset load");
            let result = pollster::block_on(&mut loading.task)
                .unwrap_or_else(|error| Err(format!("Asset preview loader stopped: {error}")));
            if loading.generation == self.generation
                && (selected_key.as_ref() == Some(&loading.key)
                    || visible_keys.contains(&loading.key))
            {
                match result {
                    Ok(prepared) => {
                        let mut scene = prepared.into_scene();
                        scene.used = self.clock;
                        self.scenes.insert(loading.key, scene);
                        self.trim_scenes(ui, selected_key.as_deref());
                    }
                    Err(error) => self.record_failure(loading.key, error),
                }
            }
        }

        for key in &visible_keys {
            if let Some(thumbnail) = self.thumbnails.get_mut(key) {
                thumbnail.used = self.clock;
            }
        }
        let mut selected_rendered = None;
        state.preview.texture = None;
        state.preview.status = None;
        state.preview.failed = false;
        state.preview.key.clone_from(&selected_key);
        if let Some(key) = selected_key.as_ref() {
            if let Some(error) = self.failures.get(key) {
                state.preview.status = Some(error.clone());
                state.preview.failed = true;
            } else if let Some(scene) = self.scenes.get_mut(key) {
                scene.used = self.clock;
                if let Some(motion) = &mut scene.motion {
                    motion.advance(&mut scene.loaded, &mut state.preview);
                }
                scene.orbit.apply(delta, zoom, reset);
                if reset || delta != egui::Vec2::ZERO || zoom != 0.0 {
                    scene.view.invalidate();
                }
                match scene.render(main) {
                    Ok(ready) => {
                        selected_rendered = Some(key.clone());
                        state.preview.texture = Some(scene.register(main, ui));
                        if !ready {
                            state.preview.status = Some("Preparing asset image…".into());
                        }
                    }
                    Err(error) => {
                        state.preview.status = Some(error.clone());
                        state.preview.failed = true;
                        self.record_failure(key.clone(), error);
                    }
                }
            } else {
                state.preview.status = Some("Loading asset preview…".into());
            }
        }

        // At most one additional view is rendered for visible thumbnails per
        // frame. A thumbnail is an immutable copy, never an orbiting live view.
        let thumbnail_key = visible_keys
            .iter()
            .find(|key| {
                !self.thumbnails.contains_key(*key)
                    && !self.failures.contains_key(*key)
                    && self.scenes.contains_key(*key)
            })
            .cloned();
        if let Some(key) = thumbnail_key {
            let scene = self.scenes.get_mut(&key).expect("cached thumbnail scene");
            scene.used = self.clock;
            let rendered = if selected_rendered.as_ref() == Some(&key) {
                Ok(scene.ready())
            } else {
                scene.render(main)
            };
            match rendered {
                Ok(true) => {
                    match copy_thumbnail(main, scene, ui, self.clock) {
                        Ok(thumbnail) => {
                            self.thumbnails.insert(key, thumbnail);
                        }
                        Err(error) => self.record_failure(key, error),
                    }
                    self.trim_thumbnails(ui);
                }
                Ok(false) => (),
                Err(error) => self.record_failure(key, error),
            }
        }

        if self.loading.is_none() {
            // Finish a thumbnail before loading another source, so fast loads
            // cannot evict each other before their render warmup completes.
            let warming_thumbnail = visible_keys.iter().any(|key| {
                self.scenes.contains_key(key)
                    && !self.thumbnails.contains_key(key)
                    && !self.failures.contains_key(key)
            });
            let next = selected.into_iter().chain(visible).find(|selection| {
                let key = selection.key();
                !self.scenes.contains_key(&key)
                    && !self.failures.contains_key(&key)
                    && (selected_key.as_ref() == Some(&key)
                        || (!warming_thumbnail && !self.thumbnails.contains_key(&key)))
            });
            if let Some(selection) = next {
                let key = selection.key();
                let root = self.root.clone();
                self.loading = Some(Loading {
                    key,
                    generation: self.generation,
                    task: tokio::spawn(async move { load(selection, root).await }),
                });
            }
        }
        state.thumbnails = self
            .thumbnails
            .iter()
            .map(|(key, item)| (key.clone(), item.id))
            .collect();
    }

    fn clear(&mut self, ui: &mut impl TextureRegistry) {
        // Invalidate CPU results as well as GPU caches, while retaining the
        // in-flight slot until its blocking work has actually finished.
        self.generation = self.generation.wrapping_add(1);
        for (_, scene) in std::mem::take(&mut self.scenes) {
            if let Some(id) = scene.texture {
                ui.free_native_texture(id);
            }
        }
        for (_, thumbnail) in std::mem::take(&mut self.thumbnails) {
            ui.free_native_texture(thumbnail.id);
        }
        self.failures.clear();
    }

    fn trim_scenes(&mut self, ui: &mut impl TextureRegistry, selected: Option<&str>) {
        while self.scenes.len() > RESIDENT_SCENES {
            let key = self
                .scenes
                .iter()
                .filter(|(key, _)| Some(key.as_str()) != selected)
                .min_by_key(|(_, scene)| scene.used)
                .map(|(key, _)| key.clone())
                .expect("an unselected cache slot");
            if let Some(scene) = self.scenes.remove(&key)
                && let Some(id) = scene.texture
            {
                ui.free_native_texture(id);
            }
        }
    }

    fn trim_thumbnails(&mut self, ui: &mut impl TextureRegistry) {
        while self.thumbnails.len() > THUMBNAILS {
            let key = self
                .thumbnails
                .iter()
                .min_by_key(|(_, item)| item.used)
                .map(|(key, _)| key.clone())
                .expect("thumbnail cache is nonempty");
            if let Some(item) = self.thumbnails.remove(&key) {
                ui.free_native_texture(item.id);
            }
        }
    }

    fn record_failure(&mut self, key: String, error: String) {
        if self.failures.len() >= LOAD_FAILURES {
            self.failures.pop_first();
        }
        self.failures.insert(key, error);
    }
}

impl PreviewScene {
    fn new(
        mut loaded: LoadedScene,
        fixed_bounds: Option<BoundingBox>,
        flat: bool,
        studio: bool,
    ) -> Self {
        if studio {
            loaded.scene.environment.ambient = Vec3::splat(0.14);
            loaded.scene.set_background_color(0.045, 0.055, 0.075);
            for (position, color, intensity) in [
                (Vec3::new(-3.0, 5.0, 4.0), Vec3::new(1.0, 0.96, 0.9), 2.8),
                (Vec3::new(4.0, 2.0, -3.0), Vec3::new(0.7, 0.8, 1.0), 1.4),
            ] {
                let handle = loaded
                    .scene
                    .add_light(Light::new_directional(color, intensity));
                loaded.scene.edit_node_transform(handle, |pose| {
                    pose.position = position;
                    pose.look_at(Vec3::ZERO, Vec3::Y);
                });
            }
        }
        loaded.scene.prepare_render();
        let orbit = Orbit::framed(fixed_bounds.unwrap_or_else(|| scene_bounds(&loaded)), flat);
        let mut camera = Camera::new_perspective(45.0, 1.0, (orbit.radius * 0.005).max(0.0001));
        camera.set_aa_mode(AntiAliasingMode::None);
        let mut view = ViewInstance::new();
        view.show_helpers = false;
        Self {
            loaded,
            renderer: None,
            view,
            texture: None,
            orbit,
            camera,
            used: 0,
            frames: 0,
            started: None,
            motion: None,
        }
    }

    fn ready(&self) -> bool {
        self.frames >= 3
            && (!self.loaded.scene.has_gaussian_assets()
                || self
                    .renderer
                    .as_ref()
                    .and_then(myth::Renderer::gaussian_residency_stats)
                    .is_some_and(|stats| stats.resident_units() > 0))
    }

    fn render(&mut self, main: &myth::Renderer) -> Result<bool, String> {
        self.started.get_or_insert_with(Instant::now);
        self.loaded.assets.process_loading_events();
        self.loaded.scene.prepare_render();
        if self.renderer.is_none() {
            let mut renderer = main
                .create_offscreen_view(IMAGE_SIDE, IMAGE_SIDE)
                .map_err(|e| e.to_string())?;
            let mut settings = renderer.settings().clone();
            settings.path = RenderPath::HighFidelity;
            renderer.update_settings(settings);
            self.renderer = Some(renderer);
        }
        let renderer = self.renderer.as_mut().expect("asset view renderer");
        let sample = self
            .camera
            .sample_for_world(&self.orbit.world())
            .ok_or("Invalid preview camera")?;
        let frame = self.loaded.scene.publish_frame();
        renderer
            .begin_view(
                &frame,
                &mut self.view,
                &sample,
                &self.loaded.assets,
                FrameTime {
                    frame_count: u64::from(self.frames),
                    ..FrameTime::default()
                },
            )
            .ok_or("Unable to begin asset preview frame")?
            .render();
        if renderer
            .latest_rdg_diagnostics()
            .is_none_or(|frame| frame.outcome() != RdgAttemptOutcome::Submitted)
        {
            return Err("Asset preview frame was not submitted".into());
        }
        drop(frame);
        self.frames = self.frames.saturating_add(1);
        if !self.ready()
            && self
                .started
                .is_some_and(|start| start.elapsed() > Duration::from_secs(20))
        {
            return Err(
                "The asset has no renderable image yet. Check its source and streaming data."
                    .into(),
            );
        }
        Ok(self.ready())
    }

    fn register(
        &mut self,
        main: &myth::Renderer,
        ui: &mut impl TextureRegistry,
    ) -> egui::TextureId {
        *self.texture.get_or_insert_with(|| {
            let image = self
                .renderer
                .as_ref()
                .and_then(myth::Renderer::headless_texture)
                .expect("rendered asset image");
            let view = image.create_view(&wgpu::TextureViewDescriptor {
                format: Some(wgpu::TextureFormat::Rgba8Unorm),
                ..Default::default()
            });
            ui.register_native_texture(
                main.device().expect("main device"),
                &view,
                wgpu::FilterMode::Linear,
            )
        })
    }
}

fn copy_thumbnail(
    main: &myth::Renderer,
    scene: &PreviewScene,
    ui: &mut impl TextureRegistry,
    used: u64,
) -> Result<Thumbnail, String> {
    let source = scene
        .renderer
        .as_ref()
        .and_then(myth::Renderer::headless_texture)
        .ok_or("No rendered thumbnail image")?;
    let device = main.device().ok_or("Renderer is not initialized")?;
    let image = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Asset thumbnail"),
        size: source.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: source.format(),
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Copy asset thumbnail"),
    });
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: source,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: &image,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        source.size(),
    );
    main.queue()
        .ok_or("Renderer queue is unavailable")?
        .submit([encoder.finish()]);
    let view = image.create_view(&wgpu::TextureViewDescriptor {
        format: Some(wgpu::TextureFormat::Rgba8Unorm),
        ..Default::default()
    });
    let id = ui.register_native_texture(device, &view, wgpu::FilterMode::Linear);
    Ok(Thumbnail {
        _image: image,
        id,
        used,
    })
}

fn scene_bounds(loaded: &LoadedScene) -> BoundingBox {
    let mut bounds: Option<BoundingBox> = None;
    for &root in loaded.scene.root_nodes() {
        if let Some(value) = loaded.scene.subtree_world_bounds(root, &loaded.assets) {
            bounds = Some(bounds.map_or(value, |old| old.union(&value)));
        }
    }
    for (handle, instance) in &loaded.scene.gaussian_instances {
        if let Some(asset) = loaded.assets.gaussian_assets.get(instance.asset)
            && let Some(world) = loaded.scene.world_transform(handle)
        {
            let value = BoundingBox {
                min: asset.aabb_min(),
                max: asset.aabb_max(),
            }
            .transform(&(world * asset.source_to_render_local_transform()));
            bounds = Some(bounds.map_or(value, |old| old.union(&value)));
        }
    }
    bounds.unwrap_or(BoundingBox {
        min: Vec3::splat(-1.0),
        max: Vec3::splat(1.0),
    })
}

async fn load(selection: AssetSelection, root: Option<PathBuf>) -> LoadResult {
    match selection {
        AssetSelection::Character(id) => motion::load_character(&id, None).await,
        AssetSelection::Motion(id) => motion::load_character("mannequin_f", Some(&id)).await,
        AssetSelection::Builtin(kind) => {
            let (document, _) =
                crate::previs::proxies::add_proxy(&SceneDocument::new(), kind, [0.0; 3])
                    .map_err(|e| e.to_string())?;
            let loaded = workflow::instantiate_document(&document, Path::new("."))
                .await
                .map_err(|e| e.to_string())?;
            Ok(PreparedPreview::new(loaded, None, false, true))
        }
        selection @ (AssetSelection::Project { .. } | AssetSelection::Local { .. }) => {
            let (root, id, revision) = match selection {
                AssetSelection::Project { id, revision } => (
                    root.ok_or("Open a project before previewing its assets")?,
                    id,
                    revision,
                ),
                AssetSelection::Local {
                    library: library_id,
                    id,
                    revision,
                } => {
                    let local_root = tokio::task::spawn_blocking(move || {
                        library::local::load_default()?
                            .get(&library_id)
                            .map(|local| local.root.clone())
                            .ok_or_else(|| "Local library is no longer registered".to_owned())
                    })
                    .await
                    .map_err(|error| error.to_string())??;
                    (local_root, id, revision)
                }
                _ => unreachable!(),
            };
            let resolved =
                tokio::task::spawn_blocking(move || library::resolve_entry(&root, &id, &revision))
                    .await
                    .map_err(|e| e.to_string())??;
            if matches!(
                resolved.entry.kind,
                LibraryKind::Environment | LibraryKind::Texture
            ) && resolved
                .path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("myth-image"))
            {
                let base = resolved
                    .path
                    .parent()
                    .unwrap_or(Path::new("."))
                    .to_path_buf();
                let kind = resolved.entry.kind;
                let path = resolved.path.clone();
                let color_space = resolved.entry.color_space;
                let (recipe, size) = tokio::task::spawn_blocking(move || {
                    library::usage::texture_document_with_size(&resolved.entry, &resolved.path)
                })
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
                let mut document = image_document(&path, kind, color_space, size.unwrap_or((1, 1)));
                if recipe.view_dimension() == wgpu::TextureViewDimension::Cube
                    && let BackgroundDocument::Texture { mapping, .. } =
                        &mut document.settings.background
                {
                    *mapping = BackgroundMappingDocument::Cube;
                }
                document
                    .assets
                    .insert("preview-image".into(), AssetDocument::Texture(recipe));
                let loaded = workflow::instantiate_document(&document, &base)
                    .await
                    .map_err(|e| e.to_string())?;
                return Ok(PreparedPreview::new(
                    loaded,
                    (kind == LibraryKind::Environment).then(unit_bounds),
                    kind == LibraryKind::Texture,
                    false,
                ));
            }
            if resolved.entry.kind != LibraryKind::Material {
                return load_file(
                    resolved.path,
                    resolved.entry.kind,
                    resolved.entry.color_space,
                )
                .await;
            }
            let base = resolved
                .path
                .parent()
                .unwrap_or(Path::new("."))
                .to_path_buf();
            let session = EditorSession::from_document(SceneDocument::new(), base.clone(), None)
                .map_err(|e| e.to_string())?;
            let (session, _, imported) = library::usage::instantiate(session, resolved)
                .await
                .map_err(|e| e.to_string())?;
            let loaded = crate::assets::materials::library::instantiate_preview(
                &session.document,
                &imported.id,
                &base,
            )
            .await
            .map_err(|e| e.to_string())?;
            Ok(PreparedPreview::new(
                loaded,
                Some(unit_bounds()),
                false,
                false,
            ))
        }
        AssetSelection::File(path) => {
            let kind = file_kind(&path).ok_or("This file type has no asset preview")?;
            load_file(path, kind, TextureColorSpace::Srgb).await
        }
    }
}

fn file_kind(path: &Path) -> Option<LibraryKind> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "glb" | "gltf" => Some(LibraryKind::Model),
        "ply" | "mgs" | "myth-gaussian" | "surfels" => Some(LibraryKind::Gaussian),
        "hdr" | "exr" => Some(LibraryKind::Environment),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tga" => Some(LibraryKind::Texture),
        _ => None,
    }
}

async fn load_file(path: PathBuf, kind: LibraryKind, color_space: TextureColorSpace) -> LoadResult {
    let base = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    if kind == LibraryKind::Gaussian {
        let session = EditorSession::from_document(SceneDocument::new(), base, None)
            .map_err(|e| e.to_string())?;
        let (_, loaded) = gaussian::import(session, path, GaussianImportFormat::Auto)
            .await
            .map_err(|e| e.to_string())?;
        return Ok(PreparedPreview::new(loaded, None, false, true));
    }
    let mut document = SceneDocument::new();
    if kind == LibraryKind::Model {
        document
            .import_gltf(
                path.to_string_lossy().replace('\\', "/"),
                &base,
                "asset-preview",
            )
            .await
            .map_err(|e| e.to_string())?;
    } else {
        let dimensions_path = path.clone();
        let dimensions = if kind == LibraryKind::Texture {
            tokio::task::spawn_blocking(move || image::image_dimensions(dimensions_path))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?
        } else {
            (1, 1)
        };
        document = image_document(&path, kind, color_space, dimensions);
    }
    let loaded = workflow::instantiate_document(&document, &base)
        .await
        .map_err(|e| e.to_string())?;
    Ok(PreparedPreview::new(
        loaded,
        (kind == LibraryKind::Environment).then(unit_bounds),
        kind == LibraryKind::Texture,
        kind == LibraryKind::Model,
    ))
}

fn unit_bounds() -> BoundingBox {
    BoundingBox {
        min: Vec3::splat(-1.0),
        max: Vec3::splat(1.0),
    }
}

fn image_document(
    path: &Path,
    kind: LibraryKind,
    color_space: TextureColorSpace,
    size: (u32, u32),
) -> SceneDocument {
    let mut document = SceneDocument::new();
    let uri = path.to_string_lossy().replace('\\', "/");
    let texture = if kind == LibraryKind::Environment {
        TextureDocument::Hdr { uri }
    } else {
        TextureDocument::Image {
            uri,
            color_space,
            mipmaps: true,
        }
    };
    document
        .assets
        .insert("preview-image".into(), AssetDocument::Texture(texture));
    let (geometry, material) = if kind == LibraryKind::Environment {
        document.settings.environment.texture = Some("preview-image".into());
        document.settings.environment.intensity = 1.0;
        document.settings.environment.ambient = [0.0; 3];
        document.settings.background = BackgroundDocument::Texture {
            texture: "preview-image".into(),
            rotation: 0.0,
            intensity: 1.0,
            mapping: BackgroundMappingDocument::Equirectangular,
        };
        (
            GeometryDocument::Sphere {
                radius: 1.0,
                width_segments: 48,
                height_segments: 32,
            },
            MaterialDocument::physical([0.85, 0.85, 0.85, 1.0], 0.15, 1.0),
        )
    } else {
        document.settings.tone_mapping.mode = ToneMappingDocumentMode::Linear;
        document.settings.tone_mapping.exposure = 1.0;
        let mut material = MaterialDocument::unlit([1.0; 4]);
        if let MaterialDocument::Unlit(data) = &mut material {
            data.textures.insert(
                "map".into(),
                TextureSlotDocument {
                    asset: Some("preview-image".into()),
                    ..Default::default()
                },
            );
        }
        let aspect = (size.0.max(1) as f32 / size.1.max(1) as f32).clamp(0.01, 100.0);
        (
            GeometryDocument::Plane {
                size: [2.0 * aspect, 2.0],
            },
            material,
        )
    };
    document
        .assets
        .insert("preview-geometry".into(), AssetDocument::Geometry(geometry));
    document
        .assets
        .insert("preview-material".into(), AssetDocument::Material(material));
    let mut node = NodeDocument::new("preview-object");
    node.mesh = Some(MeshDocument::new("preview-geometry", "preview-material"));
    document.roots.push(node.id.clone());
    document.nodes.push(node);
    document
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoTextures;

    impl TextureRegistry for NoTextures {
        fn register_native_texture(
            &mut self,
            _: &wgpu::Device,
            _: &wgpu::TextureView,
            _: wgpu::FilterMode,
        ) -> egui::TextureId {
            panic!("stale loads must never create GPU textures");
        }

        fn free_native_texture(&mut self, _: egui::TextureId) {
            panic!("CPU scheduler test has no registered textures");
        }
    }

    async fn wait_for_load(workspace: &AssetPreviewWorkspace) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !workspace.loading.as_ref().unwrap().task.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("preview worker should finish after its gate opens");
    }

    #[tokio::test]
    async fn blocked_load_keeps_one_slot_across_selection_and_root_changes() {
        use crate::previs::proxies::ProxyKind;

        let original = AssetSelection::Builtin(ProxyKind::Desk);
        let prepared = load(original.clone(), None).await.unwrap();
        let (release, gate) = std::sync::mpsc::channel();
        let (started, running) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            tokio::task::spawn_blocking(move || {
                let _ = started.send(());
                gate.recv().expect("test opens the worker gate");
                Ok(prepared)
            })
            .await
            .unwrap()
        });
        let original_task = task.id();
        let mut workspace = AssetPreviewWorkspace::default();
        workspace.loading = Some(Loading {
            key: original.key(),
            generation: 0,
            task,
        });
        running.await.unwrap();
        let engine = myth::prelude::Engine::default();
        let mut state = WorkspaceState::default();
        let mut ui = NoTextures;
        let mut latest_root = None;

        for (index, kind) in [ProxyKind::Chair, ProxyKind::Door, ProxyKind::Couch]
            .into_iter()
            .enumerate()
        {
            state.selected = Some(AssetSelection::Builtin(kind));
            state.preview.requested = true;
            state.visible_assets = vec![original.clone()];
            workspace.render(
                &engine.renderer,
                latest_root.as_deref(),
                &mut state,
                &mut ui,
            );
            assert_eq!(workspace.loading.as_ref().unwrap().task.id(), original_task);

            workspace.clear(&mut ui);
            assert_eq!(workspace.loading.as_ref().unwrap().task.id(), original_task);
            latest_root = Some(PathBuf::from(format!("preview-test-root-{index}")));
            state.preview.requested = true;
            workspace.render(
                &engine.renderer,
                latest_root.as_deref(),
                &mut state,
                &mut ui,
            );
            assert_eq!(workspace.loading.as_ref().unwrap().task.id(), original_task);
        }

        release.send(()).unwrap();
        wait_for_load(&workspace).await;
        // Re-select the same key: generation, not only visibility, must reject
        // a successful result belonging to the old root/cache lifetime.
        state.selected = Some(original.clone());
        state.preview.requested = true;
        state.visible_assets = vec![AssetSelection::Builtin(ProxyKind::Chair)];
        workspace.render(
            &engine.renderer,
            latest_root.as_deref(),
            &mut state,
            &mut ui,
        );
        assert!(workspace.scenes.is_empty());
        assert!(workspace.failures.is_empty());
        let replacement = workspace.loading.as_ref().unwrap();
        assert_ne!(replacement.task.id(), original_task);
        assert_eq!(
            replacement.key,
            original.key(),
            "selection loads before cards"
        );
        assert_eq!(replacement.generation, workspace.generation);
    }

    #[tokio::test]
    async fn finished_load_failures_are_discarded_when_demand_disappears() {
        use crate::previs::proxies::ProxyKind;

        let original = AssetSelection::Builtin(ProxyKind::Desk);
        let mut workspace = AssetPreviewWorkspace::default();
        workspace.loading = Some(Loading {
            key: original.key(),
            generation: 0,
            task: tokio::spawn(async { Err("obsolete failure".into()) }),
        });
        wait_for_load(&workspace).await;
        let engine = myth::prelude::Engine::default();
        // Selection can remain in UI state while its inspector is hidden.
        let mut state = WorkspaceState {
            selected: Some(original),
            ..Default::default()
        };
        workspace.render(&engine.renderer, None, &mut state, &mut NoTextures);
        assert!(workspace.failures.is_empty());
        assert!(workspace.scenes.is_empty());
        assert!(workspace.loading.is_none());
    }

    #[tokio::test]
    async fn retry_preview_reloads_a_cached_content_failure_without_restart() {
        let selection = AssetSelection::Character("test-character".into());
        let key = selection.key();
        let mut workspace = AssetPreviewWorkspace::default();
        workspace.record_failure(key.clone(), "Content pack is not installed".into());
        let engine = myth::prelude::Engine::default();
        let mut state = WorkspaceState {
            selected: Some(selection),
            ..Default::default()
        };
        state.preview.requested = true;
        workspace.render(&engine.renderer, None, &mut state, &mut NoTextures);
        assert!(state.preview.failed);
        assert!(workspace.loading.is_none());

        state.preview.reset = true;
        state.preview.requested = true;
        workspace.render(&engine.renderer, None, &mut state, &mut NoTextures);
        assert!(!state.preview.failed);
        assert!(!workspace.failures.contains_key(&key));
        assert_eq!(workspace.loading.as_ref().unwrap().key, key);
        assert_eq!(
            state.preview.status.as_deref(),
            Some("Loading asset preview…")
        );
    }

    #[expect(
        clippy::float_cmp,
        reason = "The power-of-two aspect fixture produces exactly representable dimensions."
    )]
    #[test]
    fn image_preview_preserves_source_color_space_and_aspect() {
        let document = image_document(
            Path::new("normal.png"),
            LibraryKind::Texture,
            TextureColorSpace::Linear,
            (1024, 512),
        );
        document.validate().unwrap();
        assert!(matches!(
            &document.assets["preview-image"],
            AssetDocument::Texture(TextureDocument::Image {
                color_space: TextureColorSpace::Linear,
                ..
            })
        ));
        assert!(
            matches!(&document.assets["preview-geometry"], AssetDocument::Geometry(GeometryDocument::Plane { size }) if *size == [4.0, 2.0])
        );
    }

    #[tokio::test]
    async fn native_project_texture_preview_preserves_non_square_pixel_aspect() {
        use myth::assets::native_image::encode_image;
        use myth::resources::{ColorSpace, Image, ImageDimension, PixelFormat};

        struct PreviewDirectory(PathBuf);
        impl Drop for PreviewDirectory {
            fn drop(&mut self) {
                assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
                assert!(
                    self.0
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with("myth-native-preview-")
                );
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = PreviewDirectory(
            std::env::temp_dir().join(format!("myth-native-preview-{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir(&directory.0).unwrap();
        let source = directory.0.join("wide.myth-image");
        let image = Image::new(
            2,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![255, 0, 0, 255, 0, 255, 0, 255]),
        );
        std::fs::write(&source, encode_image(&image).unwrap()).unwrap();
        let staged = library::stage_file(
            &directory.0,
            &source,
            LibraryKind::Texture,
            library::AssetMetadata {
                name: "Wide native image".into(),
                ..Default::default()
            },
            TextureColorSpace::Linear,
        )
        .unwrap();
        let id = staged.entry.id.clone();
        let entry = staged.publish().unwrap().entries.remove(&id).unwrap();
        let preview = load(
            AssetSelection::Project {
                id,
                revision: entry.revision,
            },
            Some(directory.0.clone()),
        )
        .await
        .unwrap();
        assert!(preview.flat);
        assert!(
            preview.fixed_bounds.is_none(),
            "framing must use the actual image plane"
        );
        let size = scene_bounds(&preview.loaded).size();
        assert!(
            (size.x / size.y - 2.0).abs() < 1.0e-6,
            "a 2:1 native texture must not be stretched into a square: {size:?}"
        );
        let texture = preview.loaded.bindings.assets.textures["preview-image"];
        assert_eq!(
            preview
                .loaded
                .assets
                .textures
                .get(texture)
                .unwrap()
                .color_space,
            ColorSpace::Linear
        );
    }

    #[test]
    fn hdr_preview_binds_the_same_source_to_lighting_and_background() {
        let document = image_document(
            Path::new("studio.hdr"),
            LibraryKind::Environment,
            TextureColorSpace::Linear,
            (1, 1),
        );
        document.validate().unwrap();
        assert_eq!(
            document.settings.environment.texture.as_deref(),
            Some("preview-image")
        );
        assert!(
            matches!(&document.settings.background, BackgroundDocument::Texture { texture, mapping: BackgroundMappingDocument::Equirectangular, .. } if texture == "preview-image")
        );
    }

    #[test]
    fn orbit_controls_are_finite_bounded_and_resettable() {
        let mut orbit = Orbit::framed(unit_bounds(), false);
        let initial = orbit.world();
        orbit.apply(egui::vec2(40.0, 80.0), 300.0, false);
        assert_ne!(orbit.world(), initial);
        orbit.apply(egui::vec2(f32::NAN, 1.0), f32::INFINITY, false);
        assert!(orbit.world().is_finite());
        orbit.apply(egui::Vec2::ZERO, 0.0, true);
        assert_eq!(orbit.world(), initial);
    }

    #[tokio::test]
    async fn builtin_preview_is_an_independent_measurable_scene() {
        let preview = load(
            AssetSelection::Builtin(crate::previs::proxies::ProxyKind::Desk),
            None,
        )
        .await
        .unwrap()
        .into_scene();
        let bounds = scene_bounds(&preview.loaded);
        assert!(bounds.is_finite());
        assert!(bounds.size().x > 0.5);
        assert!(preview.loaded.scene.active_camera.is_none());
        assert!(preview.renderer.is_none());
    }

    #[test]
    #[ignore = "requires a native GPU; run separately from other GPU checks"]
    fn asset_preview_shared_device_gpu() {
        use crate::previs::proxies::ProxyKind;

        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut engine = myth::prelude::Engine::default();
        pollster::block_on(engine.init_headless(IMAGE_SIDE, IMAGE_SIDE, None)).unwrap();
        let mut preview = runtime
            .block_on(load(
                AssetSelection::Builtin(crate::previs::proxies::ProxyKind::Desk),
                None,
            ))
            .unwrap()
            .into_scene();
        for _ in 0..3 {
            preview.render(&engine.renderer).unwrap();
        }
        assert!(preview.ready());
        let pixels = preview
            .renderer
            .as_mut()
            .unwrap()
            .readback_pixels()
            .unwrap();
        let varied = pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[..3] != pixels[..3])
            .count();
        assert!(varied > 1000, "preview must contain rendered asset pixels");
        preview.orbit.apply(egui::vec2(85.0, 0.0), 0.0, false);
        preview.view.invalidate();
        preview.render(&engine.renderer).unwrap();
        let rotated = preview
            .renderer
            .as_mut()
            .unwrap()
            .readback_pixels()
            .unwrap();
        assert_ne!(pixels, rotated, "orbit must change the actual asset view");
        let output = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/asset-preview-smoke");
        std::fs::create_dir_all(&output).unwrap();
        image::save_buffer(
            output.join("desk.png"),
            &pixels,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();
        image::save_buffer(
            output.join("desk-orbit.png"),
            &rotated,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();

        // Drive the production workspace scheduler with an actual headless
        // egui texture registry: the selected scene occupies one of two slots,
        // while three other visible assets must finish and retain thumbnails.
        let visible: Vec<_> = [
            ProxyKind::Desk,
            ProxyKind::Chair,
            ProxyKind::Door,
            ProxyKind::Couch,
        ]
        .into_iter()
        .map(AssetSelection::Builtin)
        .collect();
        let mut workspace = AssetPreviewWorkspace::default();
        let mut state = WorkspaceState {
            selected: Some(visible[0].clone()),
            ..Default::default()
        };
        let mut registry = myth_egui::Renderer::new(
            engine.renderer.device().unwrap(),
            engine.renderer.surface_format().unwrap(),
            myth_egui::RendererOptions::default(),
        );
        let deadline = Instant::now() + Duration::from_secs(90);
        while state.thumbnails.len() < visible.len() {
            assert!(
                Instant::now() < deadline,
                "thumbnail scheduler failed to finish: {:?}",
                workspace.failures
            );
            state.preview.requested = true;
            state.visible_assets.clone_from(&visible);
            workspace.render(&engine.renderer, None, &mut state, &mut registry);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            visible
                .iter()
                .all(|selection| state.thumbnails.contains_key(&selection.key()))
        );
        assert!(state.preview.texture.is_some());
        assert!(workspace.scenes.len() <= RESIDENT_SCENES);
        assert!(workspace.loading.is_none());
        let before: Vec<_> = workspace
            .scenes
            .iter()
            .map(|(key, scene)| (key.clone(), scene.frames))
            .collect();
        for _ in 0..5 {
            state.preview.requested = false;
            state.visible_assets.clear();
            workspace.render(&engine.renderer, None, &mut state, &mut registry);
        }
        let after: Vec<_> = workspace
            .scenes
            .iter()
            .map(|(key, scene)| (key.clone(), scene.frames))
            .collect();
        assert_eq!(before, after, "hidden asset panels must not render");
        assert!(workspace.loading.is_none());

        // A real image file must arrive in the GPU view with all three source
        // colors, rather than produce an icon or the authoring viewport.
        let source = output.join("texture-source.png");
        let image = image::RgbaImage::from_fn(192, 96, |x, _| {
            image::Rgba(match x / 64 {
                0 => [255, 0, 0, 255],
                1 => [0, 255, 0, 255],
                _ => [0, 0, 255, 255],
            })
        });
        image.save(&source).unwrap();
        let mut texture = runtime
            .block_on(load(AssetSelection::File(source), None))
            .unwrap()
            .into_scene();
        for _ in 0..3 {
            texture.render(&engine.renderer).unwrap();
        }
        let texture_pixels = texture
            .renderer
            .as_mut()
            .unwrap()
            .readback_pixels()
            .unwrap();
        for channel in 0..3 {
            assert!(
                texture_pixels
                    .chunks_exact(4)
                    .filter(|pixel| pixel[channel] > 180
                        && pixel[(channel + 1) % 3] < 60
                        && pixel[(channel + 2) % 3] < 60)
                    .count()
                    > 100,
                "source channel {channel} must be visible in the texture preview"
            );
        }
        image::save_buffer(
            output.join("texture.png"),
            &texture_pixels,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();

        let mut material = SceneDocument::new();
        material.assets.insert(
            "copper".into(),
            AssetDocument::Material(MaterialDocument::physical(
                [0.8, 0.25, 0.08, 1.0],
                0.25,
                0.5,
            )),
        );
        let loaded = runtime
            .block_on(crate::assets::materials::library::instantiate_preview(
                &material, "copper", &output,
            ))
            .unwrap();
        let mut material = PreviewScene::new(loaded, Some(unit_bounds()), false, false);
        for _ in 0..3 {
            material.render(&engine.renderer).unwrap();
        }
        let material_pixels = material
            .renderer
            .as_mut()
            .unwrap()
            .readback_pixels()
            .unwrap();
        assert!(
            material_pixels
                .chunks_exact(4)
                .filter(|pixel| u16::from(pixel[0]) > u16::from(pixel[2]) + 20)
                .count()
                > 100,
            "the actual copper material must appear in the rendered sphere"
        );
        image::save_buffer(
            output.join("material.png"),
            &material_pixels,
            IMAGE_SIDE,
            IMAGE_SIDE,
            image::ColorType::Rgba8,
        )
        .unwrap();
        capture_workspace_ui(
            &mut engine.renderer,
            &mut workspace,
            state,
            &mut registry,
            &output.join("asset-workspace.png"),
        );
        workspace.clear(&mut registry);
        println!(
            "Asset preview scheduler, hidden demand, orbit, texture and material GPU checks passed: {}",
            output.display()
        );
    }

    pub(super) fn capture_workspace_ui(
        main: &mut myth::Renderer,
        workspace: &mut AssetPreviewWorkspace,
        assets: WorkspaceState,
        registry: &mut myth_egui::Renderer,
        output: &Path,
    ) {
        const SIZE: [u32; 2] = [1440, 1000];
        main.resize(SIZE[0], SIZE[1]);
        let context = egui::Context::default();
        crate::ui::configure_style(&context);
        let mut state = crate::ui::UiState::default();
        state.asset_workspace = assets;
        state.asset_workspace.builtin_category =
            Some(crate::previs::proxies::ProxyCategory::Furniture);
        state.dock = crate::ui::DockTab::Library;
        state.inspector = crate::ui::InspectorTab::Asset;
        state.project_manager.open = false;
        let document = SceneDocument::new();
        let screen = myth_egui::ScreenDescriptor {
            size_in_pixels: SIZE,
            pixels_per_point: 1.0,
        };
        for index in 0..16 {
            let before = state.clone();
            let mut after = None;
            let frame = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(SIZE[0] as f32, SIZE[1] as f32),
                    )),
                    time: Some(f64::from(index) / 60.0),
                    focused: true,
                    ..Default::default()
                },
                |ui| {
                    let mut next = before.clone();
                    crate::ui::draw(
                        ui,
                        &mut next,
                        crate::ui::UiInput {
                            document: &document,
                            selection: None,
                            path: None,
                            dirty: false,
                            busy: false,
                            playing: false,
                            can_undo: false,
                            can_redo: false,
                            error: None,
                            preview: None,
                        },
                    );
                    after = Some(next);
                },
            );
            state = after.unwrap();
            workspace.render(main, None, &mut state.asset_workspace, registry);
            let jobs = context.tessellate(frame.shapes, frame.pixels_per_point);
            let device = main.device().unwrap();
            let queue = main.queue().unwrap();
            for (id, delta) in &frame.textures_delta.set {
                registry.update_texture(device, queue, *id, delta);
            }
            registry.update_buffers(device, queue, &jobs, &screen);
            let target =
                main.headless_texture()
                    .unwrap()
                    .create_view(&wgpu::TextureViewDescriptor {
                        format: main.surface_format(),
                        ..Default::default()
                    });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Asset workspace screenshot"),
            });
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Real editor UI with asset previews"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.035,
                                g: 0.04,
                                b: 0.05,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                registry.render(&mut pass.forget_lifetime(), &jobs, &screen);
            }
            queue.submit([encoder.finish()]);
            for id in &frame.textures_delta.free {
                registry.free_texture(id);
            }
        }
        assert!(state.asset_workspace.preview.texture.is_some());
        let pixels = main.readback_pixels().unwrap();
        image::save_buffer(output, &pixels, SIZE[0], SIZE[1], image::ColorType::Rgba8).unwrap();
    }
}
