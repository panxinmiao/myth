//! Isolated, frame-addressable rendering shared by shot stills and movies.

use std::path::Path;

use myth::prelude::Engine;
use myth::renderer::renderer::FrameTime;
use myth_preview::PreviewRenderExtension;
use myth_scene_io::{LoadedScene, SceneDocument};

use super::document::{Shot, validate_references};
use crate::animation::inspection::AnimationInspection;

/// Each output frame starts a fresh camera history. TAA uses eight stationary
/// samples at the exact authored time, so a still does not depend on scrubbing
/// order and uses the same sampling policy as an exported movie frame.
pub const RENDER_POLICY: &str = "authored-animation-v2; sequence-or-clips; output-aspect; TAA=8 stationary samples with camera cut per frame; no behaviors/events/helpers/UI";

pub struct ShotRenderer {
    pub loaded: LoadedScene,
    engine: Engine,
    sampler: AnimationInspection,
    extension: crate::demo_support::PreviewAdapter,
    shot: Shot,
}

impl ShotRenderer {
    pub async fn new(document: &SceneDocument, base: &Path, shot: &Shot) -> Result<Self, String> {
        shot.validate()?;
        validate_references(document, shot)?;
        let mut loaded = crate::scene::workflow::instantiate_document(document, base)
            .await
            .map_err(|error| error.to_string())?;
        let mut sampler = AnimationInspection::default();
        if let Some(sequence) = &shot.sequence {
            sampler.sample_sequence(&mut loaded, sequence, 0.0)?;
        } else {
            loaded.scene.set_active_sequence(None)?;
            // Deactivating a sequence restores ordinary mixer playback. A
            // legacy static Shot instead starts at the authored scene pose.
            for node in &document.nodes {
                let transform = node
                    .transform
                    .to_runtime()
                    .map_err(|error| error.to_string())?;
                loaded
                    .scene
                    .edit_node_transform(loaded.bindings.nodes[&node.id], |pose| *pose = transform);
            }
            for (id, weights) in &document.animation.morph_weights {
                loaded
                    .scene
                    .set_morph_weights(loaded.bindings.nodes[id], weights.clone());
            }
            loaded.scene.prepare_render();
        }
        let mut engine = Engine::default();
        engine
            .init_headless(shot.width, shot.height, None)
            .await
            .map_err(|error| error.to_string())?;
        Ok(Self {
            loaded,
            engine,
            sampler,
            extension: crate::demo_support::PreviewAdapter::default(),
            shot: shot.clone(),
        })
    }

    /// One tightly packed RGBA8 sRGB frame; memory is bounded to one readback.
    pub fn frame(&mut self, frame: u32, cancelled: impl Fn() -> bool) -> Result<Vec<u8>, String> {
        let time = self.shot.time_seconds(frame)?;
        if cancelled() {
            return Err("Shot rendering cancelled.".into());
        }
        if self.shot.sequence.is_some() {
            self.loaded.scene.seek_sequence(time)?;
        } else if !self.shot.actions.is_empty() {
            self.sampler
                .sample(&mut self.loaded, &self.shot.actions, time)?;
        }
        self.loaded.assets.process_loading_events();
        self.loaded.scene.prepare_render();
        let handle = self
            .loaded
            .node(&self.shot.camera)
            .ok_or("Shot camera is missing.")?;
        let world = crate::viewport::camera::valid_camera_world(&self.loaded, handle)
            .ok_or("Shot camera has an invalid world transform.")?;
        let camera = self.loaded.scene.cameras[handle]
            .sample_for_world(&world)
            .ok_or("Shot camera has an invalid world transform.")?;
        let samples: u32 = if camera.aa_mode.is_taa() { 8 } else { 1 };
        self.engine.default_view.restart_sequence();
        self.engine.default_view.show_helpers = false;
        self.extension
            .prepare(
                &mut self.engine.renderer,
                &self.loaded.scene,
                &self.loaded.assets,
            )
            .map_err(|error| error.to_string())?;
        // A still's convergence samples all consume exactly one evaluated pose.
        // Only view submission advances; there is no repeated skeleton update.
        let published = self.loaded.scene.publish_frame();
        for sample in 0..samples {
            if cancelled() {
                return Err("Shot rendering cancelled.".into());
            }
            let composer = self
                .engine
                .renderer
                .begin_view(
                    &published,
                    &mut self.engine.default_view,
                    &camera,
                    &self.loaded.assets,
                    FrameTime {
                        time,
                        delta_time: 0.0,
                        frame_count: u64::from(frame) * 8 + u64::from(sample),
                    },
                )
                .ok_or("Unable to acquire the shot render target.")?;
            self.extension.inject(composer).render();
        }
        drop(published);
        let pixels = self
            .engine
            .readback_pixels()
            .map_err(|error| error.to_string())?;
        if pixels.len() != self.shot.width as usize * self.shot.height as usize * 4 {
            return Err("Shot readback returned an unexpected byte count.".into());
        }
        Ok(pixels)
    }
}
