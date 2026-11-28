//! Read-only scene publication retained for the lifetime of a render attempt.

use crate::graph::asset_frame::{
    ExtractedAssets, RenderAssetSource, RetainedTextureSelection, ViewTextureSelection,
};
use crate::graph::passes::bloom::BloomSnapshot;
use crate::graph::passes::ssss::CapturedSssProfiles;
use crate::settings::RenderPath;
use myth_assets::{AssetServer, TextureHandle};
use myth_resources::buffer::{CpuBuffer, CpuBufferStamp, GpuData};
use myth_resources::ssao::SsaoUniforms;
use myth_resources::ssgi::{SsgiQuality, SsgiUniforms};
use myth_resources::ssr::{SsrQuality, SsrUniforms};
use myth_resources::texture::TextureSource;
use myth_resources::tone_mapping::{ToneMappingMode, ToneMappingUniforms};
use myth_scene::background::{BackgroundMode, SkyboxParamsUniforms};
use myth_scene::world_marker::WorldMarkerBatch;
use myth_scene::{NodeHandle, Scene, SceneFrame, SceneFrameId, SceneMutationBatch};
#[cfg(not(target_arch = "wasm32"))]
use myth_scene::SkeletonKey;
use rustc_hash::FxHashSet;
use std::sync::Arc;

use std::ops::Deref;

enum Publication<'a> {
    Owned(SceneFrame<'a>),
    Borrowed(&'a SceneFrame<'a>),
}

impl Publication<'_> {
    fn frame(&self) -> &SceneFrame<'_> {
        match self {
            Self::Owned(frame) => frame,
            Self::Borrowed(frame) => frame,
        }
    }
}

/// Immutable scene input visible to render extensions. Scene edits, simulation
/// and behavior execution belong before publication, never inside a view hook.
/// The ordinary `Renderer::begin_frame` convenience API owns its publication;
/// multi-view callers lend the same published frame to every render attempt.
pub struct SceneInput<'a> {
    publication: Publication<'a>,
    pub(crate) settings: ScenePassSettings,
    view_textures: Option<ViewTextureSelection>,
}

impl<'a> SceneInput<'a> {
    fn new(publication: Publication<'a>, assets: &AssetServer, path: RenderPath) -> Self {
        Self {
            view_textures: None,
            settings: ScenePassSettings::capture(publication.frame().scene(), assets, path),
            publication,
        }
    }

    pub(crate) fn owned(frame: SceneFrame<'a>, assets: &AssetServer, path: RenderPath) -> Self {
        Self::new(Publication::Owned(frame), assets, path)
    }

    pub(crate) fn borrowed(
        frame: &'a SceneFrame<'_>,
        assets: &AssetServer,
        path: RenderPath,
    ) -> Self {
        Self::new(Publication::Borrowed(frame), assets, path)
    }

    #[must_use]
    pub fn frame_id(&self) -> SceneFrameId {
        self.publication.frame().id()
    }

    pub(crate) fn frame(&self) -> &SceneFrame<'_> {
        self.publication.frame()
    }

    pub(crate) fn mutations(&self) -> SceneMutationBatch<'_> {
        self.publication.frame().mutations()
    }

    pub(crate) fn freeze_additional_textures(&mut self, assets: &AssetServer, handles: &[TextureHandle]) {
        if !handles.is_empty() {
            self.view_textures
                .get_or_insert_with(ViewTextureSelection::default)
                .extend(assets, handles);
        }
    }

    pub(crate) fn freeze_view_textures(
        &mut self,
        assets: &AssetServer,
        mesh_textures: Arc<[TextureHandle]>,
        cache: &mut RetainedTextureSelection,
    ) {
        self.view_textures = ViewTextureSelection::capture(
            assets,
            environment_sources(self).into_iter().flatten().filter_map(asset_handle),
            mesh_textures,
            cache,
        );
    }
}

impl Deref for SceneInput<'_> {
    type Target = Scene;
    fn deref(&self) -> &Scene {
        self.publication.frame().scene()
    }
}

/// Scene-authored pass inputs captured before handing the view to the renderer.
#[derive(Clone, Default)]
pub(crate) struct ScenePassSettings {
    pub(crate) taa_static_candidate: bool,
    #[cfg(feature = "3dgs")]
    pub(crate) gaussian_pages: crate::graph::core::gaussian::GaussianSourcePages,
    #[cfg(feature = "terrain")]
    pub(crate) origin_epoch: u64,
    pub(crate) sky: SkyboxParamsUniforms,
    pub(crate) outline: Option<Arc<CapturedOutline>>,
    pub(crate) markers: Option<Arc<Vec<WorldMarkerBatch>>>,
    pub(crate) helpers: Option<Arc<Vec<myth_gizmos::HelperBatch>>>,
    pub(crate) tone_mode: ToneMappingMode,
    pub(crate) tone_uniforms: ToneMappingUniforms,
    pub(crate) tone_lut: Option<TextureHandle>,
    pub(crate) bloom: Option<BloomSnapshot>,
    pub(crate) ssao: Option<Arc<CapturedUniforms<SsaoUniforms>>>,
    pub(crate) ssss: Option<Arc<CapturedSssProfiles>>,
    pub(crate) ssgi: Option<Arc<CapturedUniforms<SsgiUniforms, SsgiQuality>>>,
    pub(crate) ssr: Option<Arc<CapturedUniforms<SsrUniforms, SsrQuality>>>,
}

pub(crate) struct CapturedOutline {
    pub(crate) nodes: FxHashSet<NodeHandle>,
    pub(crate) color: [f32; 4],
    pub(crate) width: f32,
    pub(crate) depth_bias: f32,
}

impl CapturedOutline {
    fn capture(scene: &Scene) -> Option<Arc<Self>> {
        let settings = &scene.outline;
        if !settings.enabled || settings.targets.is_empty() {
            return None;
        }
        let mut nodes = FxHashSet::default();
        let mut pending = settings.targets.clone();
        while let Some(handle) = pending.pop() {
            if let Some(node) = scene.node(handle)
                && nodes.insert(handle)
            {
                pending.extend_from_slice(node.children());
            }
        }
        Some(Arc::new(Self {
            nodes,
            color: settings.color,
            width: settings.width,
            depth_bias: settings.depth_bias,
        }))
    }
}

pub(crate) struct CapturedUniforms<U, Q = ()> {
    pub(crate) uniforms: U,
    pub(crate) stamp: CpuBufferStamp,
    pub(crate) quality: Q,
}

impl<U: GpuData + Copy, Q> CapturedUniforms<U, Q> {
    fn capture(buffer: &CpuBuffer<U>, quality: Q) -> Arc<Self> {
        let (stamp, uniforms) = buffer.read_stamped();
        Arc::new(Self {
            uniforms: *uniforms,
            stamp,
            quality,
        })
    }
}

impl ScenePassSettings {
    pub(crate) fn view_textures(
        &self,
        scene: &Scene,
    ) -> impl Iterator<Item = TextureHandle> + '_ {
        let sky = match scene.background.mode {
            BackgroundMode::Texture { source: TextureSource::Asset(handle), .. } => Some(handle),
            _ => None,
        };
        self.tone_lut.into_iter().chain(sky).chain(
            environment_sources(scene).into_iter().flatten().filter_map(asset_handle)
        ).chain(
            self.markers.iter().flat_map(|batches| batches.iter())
                .filter(|batch| batch.enabled)
                .filter_map(|batch| batch.atlas),
        )
    }

    pub(crate) fn capture(scene: &Scene, assets: &AssetServer, path: RenderPath) -> Self {
        let mut settings = Self {
            outline: CapturedOutline::capture(scene),
            markers: scene.published_world_marker_batches(),
            helpers: scene.published_helper_batches(),
            #[cfg(feature = "terrain")]
            origin_epoch: scene.world_origin().epoch,
            ..Self::default()
        };
        if matches!(
            scene.background.mode,
            BackgroundMode::Gradient { .. } | BackgroundMode::Texture { .. }
        ) {
            settings.sky = *scene.background.uniforms.read();
        }
        if path.supports_post_processing() {
            settings.taa_static_candidate =
                crate::graph::passes::taa_stability::static_candidate(scene);
            #[cfg(feature = "3dgs")]
            {
                settings.gaussian_pages =
                    crate::graph::core::gaussian::GaussianSourcePages::capture(scene, assets);
            }
            settings.tone_mode = scene.tone_mapping.mode;
            settings.tone_uniforms = *scene.tone_mapping.uniforms.read();
            settings.tone_lut = scene.tone_mapping.lut_texture;
            settings.bloom = scene
                .bloom
                .enabled
                .then(|| BloomSnapshot::from(&scene.bloom));
            settings.ssao = scene.ssao.enabled
                .then(|| CapturedUniforms::capture(&scene.ssao.uniforms, ()));
            settings.ssss = scene.ssss.enabled.then(|| {
                Arc::new(CapturedSssProfiles::capture(&assets.sss_registry))
            });
            settings.ssgi = scene.ssgi.enabled
                .then(|| CapturedUniforms::capture(&scene.ssgi.uniforms, scene.ssgi.quality()));
            settings.ssr = scene.ssr.enabled
                .then(|| CapturedUniforms::capture(&scene.ssr.uniforms, scene.ssr.quality()));
        }
        settings
    }

    /// A native packet can be captured before its receiving device and camera are known.
    pub(crate) fn for_view(mut self, path: RenderPath, msaa_samples: u32) -> Self {
        let post_processing = path.supports_post_processing();
        if !post_processing {
            self.bloom = None;
            self.ssao = None;
            self.ssss = None;
            self.tone_lut = None;
        }
        if !post_processing || msaa_samples > 1 {
            self.ssgi = None;
            self.ssr = None;
        }
        self
    }
}

fn environment_sources(scene: &Scene) -> [Option<TextureSource>; 2] {
    match &scene.background.mode {
        BackgroundMode::Procedural(sky) => [sky.moon_albedo_texture, sky.starbox_texture],
        _ => [scene.environment.source_env_map().copied(), None],
    }
}

fn asset_handle(source: TextureSource) -> Option<TextureHandle> {
    match source {
        TextureSource::Asset(handle) => Some(handle),
        TextureSource::Attachment(..) => None,
    }
}

/// The ordinary and detached views specialize the same render graph.
pub(crate) trait ComposerScene {
    fn frame_id(&self) -> SceneFrameId;
    #[cfg(feature = "terrain")]
    fn capture_terrain_owners(
        &self,
        _assets: &AssetServer,
        _config: &crate::terrain::TerrainRenderConfig,
    ) -> Option<crate::terrain::TerrainOwners> {
        None
    }
    fn frame_assets<'a>(&'a self, assets: &'a AssetServer) -> RenderAssetSource<'a> {
        self.extracted_assets().map_or_else(|| assets.into(), RenderAssetSource::Extracted)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn owned_skeleton_membership(&self) -> Option<&Arc<FxHashSet<SkeletonKey>>> {
        None
    }
    fn extracted_assets(&self) -> Option<&ExtractedAssets>;
    fn take_extracted_transparent_companions(
        &mut self,
    ) -> Option<Vec<crate::graph::extracted::ExtractedRenderItem>> {
        None
    }
    fn take_pass_settings(&mut self) -> ScenePassSettings;

    fn id(&self) -> u32 {
        self.frame_id().scene_id()
    }
}

impl ComposerScene for SceneInput<'_> {
    #[cfg(feature = "terrain")]
    fn capture_terrain_owners(
        &self,
        assets: &AssetServer,
        config: &crate::terrain::TerrainRenderConfig,
    ) -> Option<crate::terrain::TerrainOwners> {
        Some(if config.enabled {
            crate::terrain::TerrainOwners::capture(self, assets)
        } else {
            crate::terrain::TerrainOwners::default()
        })
    }
    fn frame_assets<'a>(&'a self, assets: &'a AssetServer) -> RenderAssetSource<'a> {
        RenderAssetSource::Live(assets, self.view_textures.as_ref())
    }
    fn frame_id(&self) -> SceneFrameId {
        SceneInput::frame_id(self)
    }
    fn extracted_assets(&self) -> Option<&ExtractedAssets> {
        None
    }
    fn take_pass_settings(&mut self) -> ScenePassSettings {
        std::mem::take(&mut self.settings)
    }
}

/// Selected assets and pass settings for one independently extracted view.
pub(crate) struct ExtractedViewInputs {
    id: SceneFrameId,
    settings: ScenePassSettings,
    assets: ExtractedAssets,
    transparent_companions: Vec<crate::graph::extracted::ExtractedRenderItem>,
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub(crate) terrain: Option<Box<crate::terrain::ResidentTerrainView>>,
    #[cfg(not(target_arch = "wasm32"))]
    owned_skeleton_membership: Option<Arc<FxHashSet<SkeletonKey>>>,
}

impl ExtractedViewInputs {
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub(crate) fn origin_token(&self) -> myth_scene::OriginToken {
        myth_scene::OriginToken {
            scene_id: self.id.scene_id(),
            epoch: self.settings.origin_epoch,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn assets(&self) -> &ExtractedAssets {
        &self.assets
    }

    pub(crate) fn frame_id(&self) -> SceneFrameId {
        self.id
    }

    pub(crate) fn validate(scene: &Scene) -> Result<(), String> {
        if matches!(scene.background.mode, BackgroundMode::Texture {
            source: TextureSource::Attachment(..), ..
        }) || environment_sources(scene).into_iter().flatten().any(|source| {
            matches!(source, TextureSource::Attachment(..))
        })
        {
            return Err(
                "attachment-backed sky and environment textures require the owning renderer's live view"
                    .into(),
            );
        }
        Ok(())
    }

    pub(crate) fn new(
        id: SceneFrameId,
        settings: ScenePassSettings,
        assets: ExtractedAssets,
        transparent_companions: Vec<crate::graph::extracted::ExtractedRenderItem>,
    ) -> Self {
        Self {
            id,
            settings,
            assets,
            transparent_companions,
            #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
            terrain: None,
            #[cfg(not(target_arch = "wasm32"))]
            owned_skeleton_membership: None,
        }
    }

    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub(crate) fn with_resident_terrain(
        mut self,
        terrain: Option<Box<crate::terrain::ResidentTerrainView>>,
    ) -> Self {
        self.terrain = terrain;
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_owned_skeleton_membership(
        mut self,
        membership: Arc<FxHashSet<SkeletonKey>>,
    ) -> Self {
        self.owned_skeleton_membership = Some(membership);
        self
    }

}

impl ComposerScene for ExtractedViewInputs {
    #[cfg(not(target_arch = "wasm32"))]
    fn owned_skeleton_membership(&self) -> Option<&Arc<FxHashSet<SkeletonKey>>> {
        self.owned_skeleton_membership.as_ref()
    }

    fn frame_id(&self) -> SceneFrameId {
        self.id
    }
    fn extracted_assets(&self) -> Option<&ExtractedAssets> {
        Some(&self.assets)
    }
    fn take_extracted_transparent_companions(
        &mut self,
    ) -> Option<Vec<crate::graph::extracted::ExtractedRenderItem>> {
        Some(std::mem::take(&mut self.transparent_companions))
    }
    fn take_pass_settings(&mut self) -> ScenePassSettings {
        std::mem::take(&mut self.settings)
    }
}
