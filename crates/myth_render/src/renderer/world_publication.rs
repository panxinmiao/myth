//! The extraction boundary shared by local batches and the native render worker.
use super::{
    AssetServer, ExtractedAssets, ExtractedMaterialRecipes, ExtractedScene, FrameTime,
    FrozenSkinPoses, OwnedRenderScene, OwnedViewCaptureProfile, OwnedViewSnapshot, RenderPath,
    Result, RetainedSceneAssets, SceneInput, ScenePassSettings, rdg_render_world_rebuild_reason,
};
use crate::graph::extracted::ExtractedRenderItem;
use std::sync::Arc;

/// One sealed scene generation. Creating another camera never borrows the authoring world.
#[derive(Clone)]
pub struct RenderWorldFrame(pub(super) Arc<WorldInputs>);

/// Input accepted by the ordinary compositor.
#[derive(Clone, Copy)]
pub enum ViewWorld<'a> {
    Scene(
        &'a myth_scene::SceneFrame<'a>,
        &'a [crate::TransparentCompanion],
    ),
    Published(&'a RenderWorldFrame),
}
impl<'a> From<&'a myth_scene::SceneFrame<'_>> for ViewWorld<'a> {
    fn from(frame: &'a myth_scene::SceneFrame<'_>) -> Self {
        Self::Scene(frame, &[])
    }
}
impl<'a> From<&'a mut myth_scene::SceneFrame<'_>> for ViewWorld<'a> {
    fn from(frame: &'a mut myth_scene::SceneFrame<'_>) -> Self {
        Self::Scene(frame, &[])
    }
}
impl<'a> From<&'a RenderWorldFrame> for ViewWorld<'a> {
    fn from(world: &'a RenderWorldFrame) -> Self {
        Self::Published(world)
    }
}
impl<'a> ViewWorld<'a> {
    /// Declare the complete set of additional transparent draws at the first extraction.
    /// Later views inherit it. A different nonempty declaration requires a new publication.
    #[must_use]
    pub fn with_transparent_companions(
        frame: &'a myth_scene::SceneFrame<'_>,
        companions: &'a [crate::TransparentCompanion],
    ) -> Self {
        Self::Scene(frame, companions)
    }

    pub(super) fn id(self) -> myth_scene::SceneFrameId {
        match self {
            Self::Scene(f, _) => f.id(),
            Self::Published(w) => w.frame_id(),
        }
    }
}

pub(super) struct WorldInputs {
    pub(super) scene: OwnedRenderScene,
    sample_time: FrameTime,
    pub(super) settings: ScenePassSettings,
    pub(super) assets: Arc<ExtractedAssets>,
    pub(super) skins: FrozenSkinPoses,
    pub(super) namespace: AssetServer,
    local_sky: Option<String>,
    #[cfg(feature = "terrain")]
    pub(super) terrain: Arc<crate::terrain::TerrainOwners>,
    pub(super) hierarchy: myth_scene::TransformUpdateStats,
    pub(super) mutation_journal_bytes: usize,
    requests: Vec<crate::TransparentCompanion>,
    pub(super) companions: Arc<[ExtractedRenderItem]>,
}

impl RenderWorldFrame {
    #[must_use]
    pub fn frame_id(&self) -> myth_scene::SceneFrameId {
        self.0.scene.cursor().frame_id()
    }

    /// World sample time sealed by the publisher for this scene generation.
    #[must_use]
    pub fn sample_time(&self) -> FrameTime {
        self.0.sample_time
    }

    /// Samples a camera against this publication, including its original assets.
    /// The packet attributes this request to the publication tick.
    pub fn view(&self, camera: &myth_scene::CameraSample) -> OwnedViewSnapshot {
        OwnedViewSnapshot {
            #[cfg(feature = "rdg_bench_support")]
            extract_elapsed_ns: 0,
            render_tick: self.sample_time().frame_count,
            sample: *camera,
            world: self.clone(),
            inputs: SceneInput::new(
                self.frame_id(),
                self.0.settings.clone(),
                Arc::clone(&self.0.assets),
            ),
        }
    }

    // Terrain can select different ready pages per camera. World draws and their assets
    // are already sealed, including the materials used only by transparent companions.
    pub(super) fn view_assets(
        &self,
        source: &AssetServer,
        extra: &[ExtractedRenderItem],
        first: bool,
    ) -> Result<Arc<ExtractedAssets>> {
        if first || extra.is_empty() {
            return Ok(Arc::clone(&self.0.assets));
        }
        let additional = ExtractedAssets::capture(
            source,
            extra,
            &[],
            std::iter::empty(),
            &mut ExtractedMaterialRecipes::default(),
        )
        .map_err(myth_core::Error::General)?;
        let assets = (*self.0.assets)
            .clone()
            .include_ready(std::iter::once(&additional))
            .map_err(myth_core::Error::General)?;
        Ok(Arc::new(assets))
    }
}

#[derive(Default)]
pub(super) struct ScenePublisher {
    sources: Vec<SceneSource>,
}

struct SceneSource {
    scene_id: u32,
    lifetime: std::sync::Weak<()>,
    namespace: AssetServer,
    scene: ExtractedScene,
    selection: RetainedSceneAssets,
    recipes: ExtractedMaterialRecipes,
    skins: FrozenSkinPoses,
    world: Option<RenderWorldFrame>,
}

impl ScenePublisher {
    #[cfg(test)]
    pub(super) fn recipe_captures(&self, assets: &AssetServer) -> usize {
        self.sources
            .iter()
            .find(|s| s.namespace.same_namespace(assets))
            .map_or(0, |s| s.recipes.captures())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn extract(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        assets: &AssetServer,
        frame_time: FrameTime,
        requests: &[crate::TransparentCompanion],
        extra: &[ExtractedRenderItem],
        profile: bool,
    ) -> Result<(RenderWorldFrame, Option<OwnedViewCaptureProfile>, bool)> {
        let (world, profile, first) =
            self.publish(frame, assets, frame_time, requests, extra, profile)?;
        if let Some(reason) = &world.0.local_sky {
            return Err(myth_core::Error::General(reason.clone()));
        }
        world
            .0
            .assets
            .require_portable()
            .map_err(myth_core::Error::General)?;
        Ok((world, profile, first))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish(
        &mut self,
        frame: &myth_scene::SceneFrame<'_>,
        assets: &AssetServer,
        frame_time: FrameTime,
        requests: &[crate::TransparentCompanion],
        extra: &[ExtractedRenderItem],
        profile: bool,
    ) -> Result<(RenderWorldFrame, Option<OwnedViewCaptureProfile>, bool)> {
        let scene_id = frame.id().scene_id();
        self.sources.retain(|source| {
            source.lifetime.strong_count() != 0
                && (source.scene_id != scene_id
                    || source.namespace.same_namespace(assets)
                    || source
                        .world
                        .as_ref()
                        .is_some_and(|world| world.frame_id() == frame.id()))
        });
        let index = self
            .sources
            .iter()
            .position(|source| {
                source.scene_id == scene_id && source.namespace.same_namespace(assets)
            })
            .unwrap_or_else(|| {
                self.sources.push(SceneSource {
                    scene_id,
                    lifetime: frame.scene().lifetime(),
                    namespace: assets.clone(),
                    scene: ExtractedScene::new(),
                    selection: RetainedSceneAssets::default(),
                    recipes: ExtractedMaterialRecipes::default(),
                    skins: FrozenSkinPoses::default(),
                    world: None,
                });
                self.sources.len() - 1
            });
        let resident_domain_count = self.sources.len().try_into().unwrap_or(u32::MAX);
        let source = &mut self.sources[index];
        if let Some(world) = &source.world
            && world.frame_id() == frame.id()
        {
            if !requests.is_empty() && requests != world.0.requests {
                // Declarations are a set. Reordering or repeating a draw does not add one.
                let declared: rustc_hash::FxHashSet<_> = world.0.requests.iter().collect();
                let requested: rustc_hash::FxHashSet<_> = requests.iter().collect();
                if requested != declared {
                    return Err(myth_core::Error::General(
                        "transparent companion declarations differ from the published world; declare all draws at the next world extraction".into(),
                    ));
                }
            }
            return Ok((world.clone(), profile.then(Default::default), false));
        }
        let previous = source.world.take().map(|world| world.0.scene.cursor());
        let started = profile.then(web_time::Instant::now);
        let (mut scene, cursor) = OwnedRenderScene::capture_retained(
            frame,
            &mut source.scene,
            assets,
            f64::from(frame_time.time),
            previous,
        )
        .map_err(myth_core::Error::General)?;
        scene.extraction_stats.resident_domain_count = resident_domain_count;
        let rows_done = profile.then(web_time::Instant::now);
        let companions = scene.capture_transparent_companions(assets, requests);
        let companions_done = profile.then(web_time::Instant::now);
        let settings = ScenePassSettings::capture(frame.scene(), assets, RenderPath::HighFidelity);
        let selected = ExtractedAssets::capture_retained(
            assets,
            source.scene.render_items.authored(),
            &[&companions, extra],
            settings.view_textures(frame.scene()),
            &mut source.recipes,
            &mut source.selection,
            cursor.asset_shape(),
        )
        .map_err(myth_core::Error::General)?;
        let assets_done = profile.then(web_time::Instant::now);
        let skins = source.skins.capture(frame, source.selection.skeletons());
        let measurement = profile.then(|| {
            let stats = &scene.extraction_stats;
            OwnedViewCaptureProfile {
                scene_rows: rows_done.unwrap().duration_since(started.unwrap()),
                companions: companions_done.unwrap().duration_since(rows_done.unwrap()),
                asset_selection: assets_done
                    .unwrap()
                    .duration_since(companions_done.unwrap()),
                skin_poses: assets_done.unwrap().elapsed(),
                rebuilt_rows: stats.items_rebuilt,
                rebuild_reason: rdg_render_world_rebuild_reason(stats.full_rebuild_reason),
                refreshed_shared_materials: source.recipes.shared_refreshes,
                frozen_storage_owners: source.recipes.frozen_storage_owners,
                rebuilt_material_recipes: source.recipes.rebuilt_recipes,
                examined_material_recipes: source.recipes.examined_recipes,
                mesh_registrations_read: source.recipes.registrations_read,
            }
        });
        let world = RenderWorldFrame(Arc::new(WorldInputs {
            scene,
            sample_time: frame_time,
            settings,
            assets: Arc::new(selected),
            skins,
            namespace: assets.clone(),
            local_sky: SceneInput::validate(frame.scene()).err(),
            #[cfg(feature = "terrain")]
            terrain: Arc::new(crate::terrain::TerrainOwners::capture(
                frame.scene(),
                assets,
            )),
            hierarchy: frame.scene().last_transform_update_stats(),
            mutation_journal_bytes: frame
                .scene()
                .render_mutation_journal_stats()
                .estimated_retained_bytes,
            requests: requests.to_vec(),
            companions,
        }));
        source.world = Some(world.clone());
        Ok((world, measurement, true))
    }
}
