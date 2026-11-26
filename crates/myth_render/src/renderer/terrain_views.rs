//! Surface publication and streaming controls on the owning renderer.

use super::Renderer;
#[cfg(not(target_arch = "wasm32"))]
use super::{FrameTime, OwnedViewExtractor, OwnedViewSnapshot};
use myth_assets::AssetServer;
use myth_core::Result;
use myth_scene::Scene;

#[cfg(not(target_arch = "wasm32"))]
use crate::terrain::ReadyTerrainPages;

#[cfg(not(target_arch = "wasm32"))]
impl OwnedViewExtractor {
    /// Extract a view on the scene's thread using a set of pages published by the
    /// render thread. Visible native terrain must match the publication's source
    /// and placement. Meshes and transparent companions are selected for this frame.
    /// The returned packet keeps its selected page and morph generations alive.
    pub fn capture_with_ready_terrain(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
        pages: &ReadyTerrainPages,
        companions: &[crate::TransparentCompanion],
    ) -> Result<OwnedViewSnapshot> {
        let terrain = pages
            .select(frame.scene(), assets)
            .map_err(myth_core::Error::General)?;
        self.capture_inputs(frame, sample, assets, frame_time, companions, terrain)
    }
}

impl Renderer {
    /// Publish the complete surface cuts currently ready on this renderer.
    /// Send the returned value to the extraction thread, then render independently.
    /// The set and any views captured from it count against the terrain budgets.
    /// Drop superseded sets so subsequent render work can reclaim their resources.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn publish_ready_terrain(&self) -> Result<ReadyTerrainPages> {
        let state = self
            .context
            .as_ref()
            .ok_or_else(|| myth_core::Error::General("terrain renderer is unavailable".into()))?;
        Ok(state.terrain_runtime.publish_ready_terrain(
            &self.terrain_config,
            self.backend_id,
            &state.resource_manager,
        ))
    }

    /// Capture a transferable view using the complete terrain surface cuts currently
    /// admitted on this renderer. The producer can edit or unload the authoring
    /// sources immediately. The packet retains the selected GPU resources on this
    /// renderer and asset namespace, including their morph phase, until the view
    /// submits or is dropped. Live terrain accounts for them under its normal
    /// budgets. If a slot is rebound to another physical resource (for example
    /// by rendering from a different asset namespace), submission rejects the packet.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_resident_view(
        &self,
        extractor: &mut OwnedViewExtractor,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
    ) -> Result<OwnedViewSnapshot> {
        self.capture_resident_view_with_transparent_companions(
            extractor,
            frame,
            sample,
            assets,
            frame_time,
            &[],
        )
    }

    /// Includes extra transparent draws with the same material and texture selection
    /// as the ordinary objects and generated terrain pages.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_resident_view_with_transparent_companions(
        &self,
        extractor: &mut OwnedViewExtractor,
        frame: &myth_scene::SceneFrame<'_>,
        sample: &myth_scene::CameraSample,
        assets: &AssetServer,
        frame_time: FrameTime,
        companions: &[crate::TransparentCompanion],
    ) -> Result<OwnedViewSnapshot> {
        if self.context.is_some() && frame.scene().terrain_instances.is_empty() {
            return extractor.capture_with_transparent_companions(
                frame, sample, assets, frame_time, companions,
            );
        }
        extractor.capture_with_ready_terrain(
            frame,
            sample,
            assets,
            frame_time,
            &self.publish_ready_terrain()?,
            companions,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn validate_resident_surfaces(&self, packet: &OwnedViewSnapshot) -> Result<()> {
        let Some(terrain) = &packet.inputs.terrain else {
            return Ok(());
        };
        if terrain.backend != self.backend_id {
            return Err(myth_core::Error::General(
                "the published terrain surface belongs to another renderer".into(),
            ));
        }
        let state = self
            .context
            .as_ref()
            .ok_or_else(|| myth_core::Error::General("terrain renderer is unavailable".into()))?;
        terrain.frames().try_for_each(|frame| {
            packet
                .inputs
                .assets()
                .require_resident_surfaces(&frame.items, &state.resource_manager)
                .map_err(myth_core::Error::General)
        })
    }

    pub(super) fn extract_terrain_surfaces(
        &self,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<Option<crate::terrain::TerrainFrameSnapshot>> {
        let state = self
            .context
            .as_ref()
            .ok_or_else(|| myth_core::Error::General("renderer or target is unavailable".into()))?;
        state
            .terrain_runtime
            .extract_surfaces(scene, assets, &self.terrain_config)
            .map_err(myth_core::Error::General)
    }

    /// Sets global terrain residency and upload budgets.
    pub fn set_terrain_config(
        &mut self,
        config: crate::terrain::TerrainRenderConfig,
    ) -> std::result::Result<(), &'static str> {
        if config.max_gpu_geometry_bytes == 0
            || config.max_upload_bytes_per_frame == 0
            || config.max_gpu_texture_bytes == 0
            || config.max_gpu_material_bytes == 0
            || config.max_material_cpu_bytes == 0
            || config.material_profile.validate().is_err()
            || config.max_instances == 0
            || config.max_instances > 64
            || config.extra_focuses.len() > 31
            || config.content.max_streams == 0
            || config.content.max_streams > 64
            || config.content.max_draw_instances == 0
            || config.content.max_draw_instances > 100_000
            || config.linear.max_streams == 0
            || config.linear.max_streams > 64
            || config.linear.max_meshes == 0
            || config.linear.max_meshes > 16_384
            || config.linear.max_gpu_bytes == 0
            || config.linear.max_upload_bytes_per_frame == 0
        {
            return Err("invalid terrain renderer budget or focus count");
        }
        if let Some(state) = &self.context {
            let stats = state.terrain_runtime.stats();
            if config.max_gpu_geometry_bytes
                < stats.active_gpu_bytes + stats.staged_gpu_bytes + stats.retired_gpu_bytes
            {
                return Err("new terrain GPU budget is below live allocations; unload first");
            }
            if config.max_gpu_texture_bytes
                < stats.active_texture_bytes
                    + stats.staged_texture_bytes
                    + stats.retired_texture_bytes
                || config.max_material_cpu_bytes < stats.material_cpu_bytes
                || config.max_gpu_material_bytes < stats.gpu_material_bytes
            {
                return Err(
                    "new terrain texture/material budget is below live allocations; unload first",
                );
            }
        }
        self.terrain_config = config;
        Ok(())
    }

    #[must_use]
    pub fn terrain_config(&self) -> &crate::terrain::TerrainRenderConfig {
        &self.terrain_config
    }

    pub fn set_terrain_focuses(
        &mut self,
        focuses: Vec<myth_assets::terrain::TerrainFocus>,
    ) -> std::result::Result<(), &'static str> {
        if focuses.len() > 31 {
            return Err("at most 31 additional terrain focuses");
        }
        self.terrain_config.extra_focuses = focuses;
        Ok(())
    }

    pub fn terrain_raycast(
        &self,
        scene: &Scene,
        assets: &AssetServer,
        origin: [f64; 3],
        direction: [f64; 3],
        maximum: f64,
    ) -> std::result::Result<
        Option<crate::terrain::TerrainVisualHit>,
        myth_terrain::TerrainQueryError,
    > {
        self.context
            .as_ref()
            .ok_or(myth_terrain::TerrainQueryError::Unavailable)?
            .terrain_runtime
            .raycast(scene, assets, origin, direction, maximum)
    }

    #[must_use]
    pub fn terrain_stats(&self) -> crate::terrain::TerrainRenderStats {
        self.context
            .as_ref()
            .map_or_else(Default::default, |state| state.terrain_runtime.stats())
    }

    pub fn terrain_content_stats(&self) -> crate::terrain_content::TerrainContentRenderStats {
        self.context
            .as_ref()
            .map_or_else(Default::default, |state| {
                state.terrain_runtime.content.stats()
            })
    }

    pub fn terrain_linear_stats(&self) -> crate::terrain_linear::TerrainLinearRenderStats {
        self.context
            .as_ref()
            .map_or_else(Default::default, |state| {
                state.terrain_runtime.linear.stats()
            })
    }

    pub fn terrain_content_visible_objects(
        &self,
    ) -> &[crate::terrain_content::TerrainContentVisibleObject] {
        self.context
            .as_ref()
            .map_or(&[], |state| state.terrain_runtime.content.visible())
    }

    /// Bind the application's durable harvest/destruction snapshot. Recipe
    /// mismatches withhold content until the application migrates or clears it.
    pub fn set_terrain_content_state(
        &mut self,
        snapshot: myth_terrain::content::ContentSuppressionSnapshot,
    ) -> std::result::Result<(), &'static str> {
        let state = self.context.as_mut().ok_or("renderer is not initialized")?;
        state.terrain_runtime.content.set_state(snapshot)
    }

    pub fn clear_terrain_content_state(&mut self, instance: uuid::Uuid, namespace: uuid::Uuid) {
        if let Some(state) = &mut self.context {
            state
                .terrain_runtime
                .content
                .clear_state(instance, namespace);
        }
    }

    pub fn set_terrain_linear_state(
        &mut self,
        snapshot: myth_terrain::content::ContentSuppressionSnapshot,
    ) -> std::result::Result<(), &'static str> {
        let state = self.context.as_mut().ok_or("renderer is not initialized")?;
        state.terrain_runtime.linear.set_state(snapshot)
    }

    pub fn clear_terrain_linear_state(&mut self, instance: uuid::Uuid, namespace: uuid::Uuid) {
        if let Some(state) = &mut self.context {
            state
                .terrain_runtime
                .linear
                .clear_state(instance, namespace);
        }
    }

    pub fn retry_terrain(&mut self) {
        if let Some(state) = &mut self.context {
            state.terrain_runtime.retry();
        }
    }
}
