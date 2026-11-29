//! The extraction boundary shared by local batches and the native render worker.
use super::*;
use crate::graph::extracted::ExtractedRenderItem;
use std::sync::Arc;

/// One sealed scene generation. Creating another camera never borrows the authoring world.
#[derive(Clone)]
pub struct RenderWorldFrame(pub(super) Arc<WorldInputs>);

pub(super) struct WorldInputs {
    pub(super) scene: OwnedRenderScene,
    pub(super) frame_time: FrameTime,
    pub(super) settings: ScenePassSettings,
    pub(super) assets: Arc<ExtractedAssets>,
    pub(super) skins: FrozenSkinPoses,
    pub(super) namespace: AssetServer,
    pub(super) hierarchy: myth_scene::TransformUpdateStats,
    pub(super) mutation_journal_bytes: usize,
    #[cfg(feature = "rdg_bench_support")]
    pub(super) extract_elapsed_ns: u64,
    requests: Vec<crate::TransparentCompanion>,
    companions: Vec<ExtractedRenderItem>,
}

impl RenderWorldFrame {
    pub fn frame_id(&self) -> myth_scene::SceneFrameId {
        self.0.scene.cursor().frame_id()
    }

    /// Samples a camera against this publication, including its original assets.
    pub fn view(&self, camera: &myth_scene::CameraSample) -> OwnedViewSnapshot {
        OwnedViewSnapshot {
            sample: *camera,
            world: self.clone(),
            inputs: ExtractedViewInputs::new(
                self.frame_id(),
                self.0.settings.clone(),
                Arc::clone(&self.0.assets),
                Vec::new(),
            ),
        }
    }
}

#[derive(Default)]
pub(super) struct ScenePublisher {
    sources: Vec<SceneSource>,
}

struct SceneSource {
    namespace: AssetServer,
    scene: ExtractedScene,
    selection: RetainedSceneAssets,
    recipes: ExtractedMaterialRecipes,
    skins: OwnedSkinExtractor,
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
        path: RenderPath,
        requests: &[crate::TransparentCompanion],
        extra: &[ExtractedRenderItem],
        profile: bool,
    ) -> Result<(RenderWorldFrame, Option<OwnedViewCaptureProfile>, bool)> {
        // Keep alternate namespaces only while the same publication is being rendered.
        self.sources.retain(|source| {
            source.namespace.same_namespace(assets)
                || source
                    .world
                    .as_ref()
                    .is_some_and(|world| world.frame_id() == frame.id())
        });
        let index = self
            .sources
            .iter()
            .position(|source| source.namespace.same_namespace(assets))
            .unwrap_or_else(|| {
                self.sources.push(SceneSource {
                    namespace: assets.clone(),
                    scene: ExtractedScene::new(),
                    selection: Default::default(),
                    recipes: Default::default(),
                    skins: Default::default(),
                    world: None,
                });
                self.sources.len() - 1
            });
        let source = &mut self.sources[index];
        if let Some(world) = &source.world
            && world.frame_id() == frame.id()
        {
            return Ok((world.clone(), profile.then(Default::default), false));
        }
        ExtractedViewInputs::validate(frame.scene()).map_err(myth_core::Error::General)?;
        let previous = source.world.take().map(|world| world.0.scene.cursor());
        let started = (profile || cfg!(feature = "rdg_bench_support")).then(web_time::Instant::now);
        let (scene, cursor) = OwnedRenderScene::capture_retained(
            frame,
            &mut source.scene,
            assets,
            f64::from(frame_time.time),
            previous,
        )
        .map_err(myth_core::Error::General)?;
        let rows_done = profile.then(web_time::Instant::now);
        let mut companions = source
            .scene
            .capture_transparent_companions(assets, requests);
        for item in &mut companions {
            item.prev_world_matrix = item.world_matrix;
        }
        let companions_done = profile.then(web_time::Instant::now);
        let settings = ScenePassSettings::capture(frame.scene(), assets, path);
        let selected = ExtractedAssets::capture_retained(
            assets,
            &source.scene.render_items,
            &[&companions, extra],
            settings.view_textures(frame.scene()),
            &mut source.recipes,
            &mut source.selection,
            cursor.asset_shape(),
        )
        .map_err(myth_core::Error::General)?;
        let assets_done = profile.then(web_time::Instant::now);
        let skins = source.skins.capture(
            frame,
            cursor.asset_shape(),
            frame
                .scene()
                .skins
                .keys()
                .filter_map(|node| source.scene.row_for_node(node)?.skeleton),
        );
        let measurement = profile.then(|| {
            let stats = source.scene.owned_capture_stats();
            let (shared, owners, rebuilt) = source.recipes.work();
            OwnedViewCaptureProfile {
                scene_rows: rows_done.unwrap().duration_since(started.unwrap()),
                companions: companions_done.unwrap().duration_since(rows_done.unwrap()),
                asset_selection: assets_done
                    .unwrap()
                    .duration_since(companions_done.unwrap()),
                skin_poses: assets_done.unwrap().elapsed(),
                rebuilt_rows: stats.items_rebuilt,
                rebuild_reason: rdg_render_world_rebuild_reason(stats.full_rebuild_reason),
                refreshed_shared_materials: shared,
                frozen_storage_owners: owners,
                rebuilt_material_recipes: rebuilt,
                examined_material_recipes: source.recipes.examined_recipes,
                mesh_registrations_read: source.recipes.registrations_read,
            }
        });
        let world = RenderWorldFrame(Arc::new(WorldInputs {
            scene,
            frame_time,
            settings,
            assets: Arc::new(selected),
            skins,
            namespace: assets.clone(),
            hierarchy: frame.scene().last_transform_update_stats(),
            mutation_journal_bytes: frame
                .scene()
                .render_mutation_journal_stats()
                .estimated_retained_bytes,
            #[cfg(feature = "rdg_bench_support")]
            extract_elapsed_ns: started
                .unwrap()
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX)) as u64,
            requests: requests.to_vec(),
            companions,
        }));
        source.world = Some(world.clone());
        Ok((world, measurement, true))
    }

    /// Extensions may request additional draws at extraction. Existing scene
    /// generations remain immutable and incompatible joins are rejected.
    pub(super) fn view_assets(
        &self,
        world: &RenderWorldFrame,
        requests: &[crate::TransparentCompanion],
        extra: &[ExtractedRenderItem],
        first: bool,
    ) -> Result<(Arc<ExtractedAssets>, Vec<ExtractedRenderItem>)> {
        let known = requests == world.0.requests || requests.is_empty();
        let companions = if requests.is_empty() {
            Vec::new()
        } else if known {
            world.0.companions.clone()
        } else {
            let source = self
                .sources
                .iter()
                .find(|s| s.namespace.same_namespace(&world.0.namespace))
                .expect("published scene");
            let mut rows = source
                .scene
                .capture_transparent_companions(&world.0.namespace, requests);
            for item in &mut rows {
                item.prev_world_matrix = item.world_matrix;
            }
            rows
        };
        if first || (known && extra.is_empty()) {
            return Ok((Arc::clone(&world.0.assets), companions));
        }
        let additional = ExtractedAssets::capture(
            &world.0.namespace,
            extra,
            &[&companions],
            std::iter::empty(),
            &mut Default::default(),
        )
        .map_err(myth_core::Error::General)?;
        let assets = (*world.0.assets)
            .clone()
            .include_ready(std::iter::once(&additional))
            .map_err(myth_core::Error::General)?;
        Ok((Arc::new(assets), companions))
    }
}
