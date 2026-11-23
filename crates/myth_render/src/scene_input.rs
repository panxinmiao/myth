//! Read-only scene publication retained for the lifetime of a render attempt.

use crate::graph::asset_frame::ExtractedAssets;
use crate::graph::view_pose::{CurrentSkin, ExtractedSkinPoses};
use myth_assets::TextureHandle;
use myth_resources::tone_mapping::{ToneMappingMode, ToneMappingUniforms};
use myth_scene::background::{BackgroundMode, SkyboxParamsUniforms};
use myth_scene::{Scene, SceneFrame, SceneFrameId, SceneMutationBatch, SkeletonKey};
#[cfg(not(target_arch = "wasm32"))]
use rustc_hash::FxHashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use std::ops::Deref;

enum Publication<'a> {
    Owned(SceneFrame<'a>),
    Borrowed {
        scene: &'a Scene,
        mutations: SceneMutationBatch<'a>,
        id: SceneFrameId,
    },
}

/// Immutable scene input visible to render extensions. Scene edits, simulation
/// and behavior execution belong before publication, never inside a view hook.
/// The ordinary `Renderer::begin_frame` convenience API owns its publication;
/// multi-view callers lend the same published frame to every render attempt.
pub struct SceneInput<'a>(Publication<'a>);

impl<'a> SceneInput<'a> {
    pub(crate) fn owned(frame: SceneFrame<'a>) -> Self {
        Self(Publication::Owned(frame))
    }

    pub(crate) fn borrowed(frame: &'a SceneFrame<'_>) -> Self {
        Self(Publication::Borrowed {
            scene: frame.scene(),
            mutations: frame.mutations(),
            id: frame.id(),
        })
    }

    #[must_use]
    pub fn frame_id(&self) -> SceneFrameId {
        match &self.0 {
            Publication::Owned(frame) => frame.id(),
            Publication::Borrowed { id, .. } => *id,
        }
    }

    pub(crate) fn mutations(&self) -> SceneMutationBatch<'_> {
        match &self.0 {
            Publication::Owned(frame) => frame.mutations(),
            Publication::Borrowed { mutations, .. } => *mutations,
        }
    }
}

impl Deref for SceneInput<'_> {
    type Target = Scene;
    fn deref(&self) -> &Scene {
        match &self.0 {
            Publication::Owned(frame) => frame.scene(),
            Publication::Borrowed { scene, .. } => scene,
        }
    }
}

/// The ordinary and detached views specialize the same render graph.
pub(crate) trait ComposerScene {
    fn frame_id(&self) -> SceneFrameId;

    #[cfg(not(target_arch = "wasm32"))]
    fn owned_skeleton_membership(&self) -> Option<&Arc<FxHashSet<SkeletonKey>>> {
        None
    }
    fn live_scene(&self) -> Option<&Scene>;
    fn skin(&self, key: SkeletonKey) -> Option<CurrentSkin<'_>>;
    fn extracted_assets(&self) -> Option<&ExtractedAssets>;
    fn take_extracted_transparent_companions(
        &mut self,
    ) -> Option<Vec<crate::graph::extracted::ExtractedRenderItem>> {
        None
    }
    fn sky_uniforms(&self) -> SkyboxParamsUniforms;
    fn tone_mapping(&self) -> (ToneMappingMode, ToneMappingUniforms, Option<TextureHandle>);

    fn id(&self) -> u32 {
        self.frame_id().scene_id()
    }
}

impl ComposerScene for SceneInput<'_> {
    fn frame_id(&self) -> SceneFrameId {
        SceneInput::frame_id(self)
    }
    fn live_scene(&self) -> Option<&Scene> {
        Some(self)
    }
    fn skin(&self, key: SkeletonKey) -> Option<CurrentSkin<'_>> {
        self.skeleton_pool.get(key).map(CurrentSkin::from)
    }
    fn extracted_assets(&self) -> Option<&ExtractedAssets> {
        None
    }
    fn sky_uniforms(&self) -> SkyboxParamsUniforms {
        *self.background.uniforms.read()
    }
    fn tone_mapping(&self) -> (ToneMappingMode, ToneMappingUniforms, Option<TextureHandle>) {
        let settings = &self.tone_mapping;
        (
            settings.mode,
            *settings.uniforms.read(),
            settings.lut_texture,
        )
    }
}

/// Selected assets and pass settings for one independently extracted view.
pub(crate) struct ExtractedViewInputs {
    id: SceneFrameId,
    sky: SkyboxParamsUniforms,
    tone_mode: ToneMappingMode,
    tone_uniforms: ToneMappingUniforms,
    assets: ExtractedAssets,
    transparent_companions: Vec<crate::graph::extracted::ExtractedRenderItem>,
    #[cfg(not(target_arch = "wasm32"))]
    owned_skeleton_membership: Option<Arc<FxHashSet<SkeletonKey>>>,
}

impl ExtractedViewInputs {
    pub(crate) fn frame_id(&self) -> SceneFrameId {
        self.id
    }

    pub(crate) fn validate(scene: &Scene) -> Result<(), String> {
        if !matches!(
            scene.background.mode,
            BackgroundMode::Color(_) | BackgroundMode::Gradient { .. }
        ) || scene.environment.has_env_map()
            || scene.tone_mapping.lut_texture.is_some()
        {
            return Err("texture/procedural backgrounds, environment maps and tone mapping LUTs require live assets".into());
        }
        if scene.bloom.enabled
            || scene.ssao.enabled
            || scene.ssgi.enabled
            || scene.ssr.enabled
            || scene.ssss.enabled
        {
            return Err("screen-space effects require live pass settings".into());
        }
        if (scene.outline.enabled && !scene.outline.targets.is_empty())
            || !scene.world_marker_batches().is_empty()
            || !scene.helper_batches().is_empty()
        {
            return Err(
                "selection, world markers and helper overlays require live scene inputs".into(),
            );
        }
        if !scene.morph_weights.is_empty() {
            return Err("morph pose extraction requires live scene inputs".into());
        }
        #[cfg(feature = "3dgs")]
        if !scene.gaussian_instances.is_empty() {
            return Err("Gaussian rendering requires live streaming inputs".into());
        }
        #[cfg(feature = "terrain")]
        if !scene.terrain_instances.is_empty() {
            return Err("terrain rendering requires live streaming inputs".into());
        }
        Ok(())
    }

    pub(crate) fn capture(
        frame: &SceneFrame<'_>,
        assets: ExtractedAssets,
        transparent_companions: Vec<crate::graph::extracted::ExtractedRenderItem>,
    ) -> Self {
        let scene = frame.scene();
        Self {
            id: frame.id(),
            sky: *scene.background.uniforms.read(),
            tone_mode: scene.tone_mapping.mode,
            tone_uniforms: *scene.tone_mapping.uniforms.read(),
            assets,
            transparent_companions,
            #[cfg(not(target_arch = "wasm32"))]
            owned_skeleton_membership: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_owned_skeleton_membership(
        mut self,
        membership: Arc<FxHashSet<SkeletonKey>>,
    ) -> Self {
        self.owned_skeleton_membership = Some(membership);
        self
    }

    pub(crate) fn with_skins(self, skins: &ExtractedSkinPoses) -> ExtractedSceneSettings<'_> {
        ExtractedSceneSettings {
            inputs: self,
            skins,
        }
    }
}

/// All views in a publication use the same extracted current skin poses.
pub(crate) struct ExtractedSceneSettings<'a> {
    inputs: ExtractedViewInputs,
    skins: &'a ExtractedSkinPoses,
}

impl ComposerScene for ExtractedSceneSettings<'_> {
    #[cfg(not(target_arch = "wasm32"))]
    fn owned_skeleton_membership(&self) -> Option<&Arc<FxHashSet<SkeletonKey>>> {
        self.inputs.owned_skeleton_membership.as_ref()
    }

    fn frame_id(&self) -> SceneFrameId {
        self.inputs.id
    }
    fn live_scene(&self) -> Option<&Scene> {
        None
    }
    fn skin(&self, key: SkeletonKey) -> Option<CurrentSkin<'_>> {
        self.skins.get(key)
    }
    fn extracted_assets(&self) -> Option<&ExtractedAssets> {
        Some(&self.inputs.assets)
    }
    fn take_extracted_transparent_companions(
        &mut self,
    ) -> Option<Vec<crate::graph::extracted::ExtractedRenderItem>> {
        Some(std::mem::take(&mut self.inputs.transparent_companions))
    }
    fn sky_uniforms(&self) -> SkyboxParamsUniforms {
        self.inputs.sky
    }
    fn tone_mapping(&self) -> (ToneMappingMode, ToneMappingUniforms, Option<TextureHandle>) {
        (self.inputs.tone_mode, self.inputs.tone_uniforms, None)
    }
}
