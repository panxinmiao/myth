//! # Myth Scene
//!
//! Hierarchical scene graph for the Myth engine.
//!
//! Provides [`Scene`] — the core data container that stores nodes,
//! components (meshes, cameras, lights, skins, morph weights, animations),
//! environment/post-processing settings, and GPU synchronisation buffers.

pub mod background;
pub mod behavior;
pub mod camera;
pub mod day_night;
pub mod environment;
#[cfg(feature = "3dgs")]
pub mod gaussian;
pub mod light;
pub mod mutation;
pub mod node;
pub mod node_editor;
pub mod outline;
pub mod scene;
#[cfg(feature = "scene_bench_support")]
pub use scene::{BehaviorClassTiming, SceneUpdateTimings, SkeletonUpdateTimings};
pub mod scene_frame;
pub mod scene_hit;
pub mod sequence;
pub mod skeleton;
#[cfg(feature = "terrain")]
pub mod terrain;
pub mod transform_system;
pub mod visibility_changes;
pub mod world_marker;
pub mod world_origin;
pub use world_origin::{OriginToken, WorldOrigin, WorldOriginError, WorldOriginShift};

// Re-exports from dependencies
pub use myth_core::{NodeHandle, SkeletonKey, Transform};
pub use myth_gizmos::HelperBatch;
pub use sequence::{AnimationSequence, SequenceSection, SequenceTrack};

/// A retained geometry allocation observed through [`GeometryQuery`].
///
/// Keeping the `Arc` alongside its version and allocation identity lets scene
/// queries finish without holding an asset-store lock and lets consumers
/// reject results produced from an allocation that has since been replaced.
#[derive(Debug, Clone)]
pub struct GeometrySnapshot {
    pub geometry: std::sync::Arc<myth_resources::Geometry>,
    pub version: u32,
    pub identity: u64,
}

/// Trait for resolving geometry data without coupling `myth_scene` to an asset
/// storage implementation.
///
/// Implement this on your asset storage type (e.g. `AssetServer`) so that
/// [`Scene::subtree_world_bounds`] and [`Scene::raycast`] can query geometry
/// without depending on the asset crate directly.
pub trait GeometryQuery {
    fn get_geometry_bbox(
        &self,
        handle: myth_resources::GeometryHandle,
    ) -> Option<myth_resources::BoundingBox>;

    /// Retains the exact CPU geometry allocation currently associated with a
    /// handle, if the provider exposes CPU-readable geometry.
    ///
    /// The default preserves compatibility with bounds-only providers.
    #[inline]
    fn get_geometry_snapshot(
        &self,
        _handle: myth_resources::GeometryHandle,
    ) -> Option<GeometrySnapshot> {
        None
    }
}

// Re-exports from this crate
pub use background::{BackgroundMapping, BackgroundMode, BackgroundSettings, ProceduralSkyParams};
pub use behavior::{
    BehaviorContext, BehaviorDiagnostic, BehaviorError, BehaviorId, BehaviorInstance,
    BehaviorMetadata, BehaviorOwner, BehaviorPhase, BehaviorResult, BehaviorStage,
};
pub use camera::{
    Camera, CameraProjectionFit, CameraSample, CameraViewSettings, CameraViewState, Frustum,
    ProjectionType, RenderCamera,
};
#[cfg(feature = "debug_view")]
pub use camera::{DebugViewMode, DebugViewSettings};
pub use day_night::DayNightCycle;
pub use environment::Environment;
#[cfg(feature = "3dgs")]
pub use gaussian::{
    GaussianClip, GaussianClipError, GaussianGridReveal, GaussianGridRevealError, GaussianInstance,
    GaussianLodConstraint, GaussianNativeApproximateMaterial,
    GaussianNativeApproximateMaterialError, GaussianNativeSurfaceError, GaussianNativeSurfaceMode,
    GaussianNativeSurfaceSettings, GaussianPresentation, GaussianRadialDotShape,
    GaussianRadialDualWave, GaussianRadialReveal, GaussianRadialRevealError,
    GaussianRadialRevealFinish, GaussianRadialRevealMode, GaussianRadialTintBlend, GaussianReveal,
};
pub use light::{
    DirectionalLight, Light, LightKind, PointLight, RectAreaLight, ShadowConfig, ShadowFilter,
    SpotLight,
};
pub use mutation::{
    SceneFullRebuildReasons, SceneMutation, SceneMutationBatch, SceneMutationCursor,
    SceneMutationFlags, SceneMutationJournalStats, SceneStorage,
};
pub use node::Node;
pub use node_editor::NodeEditor;
pub use outline::OutlineSettings;
pub use scene::{CallbackLogic, NodeBuilder, Scene, SceneLogic, SplitPrimitiveTag};
pub use scene_frame::{SceneFrame, SceneFrameId};
pub use scene_hit::{
    SceneHit, SceneHitDomain, SceneHitQuality, SceneHitSource, SceneRaycastLimitations,
    SceneRaycastOptions, SceneRaycastOutcome,
};
pub use skeleton::{BindMode, Skeleton, SkinBinding};
#[cfg(feature = "terrain")]
pub use terrain::{TerrainContentPrototypeBinding, TerrainInstance};
pub use transform_system::TransformUpdateStats;
pub use visibility_changes::{NodeVisibilityChanges, NodeVisibilityCursor};
pub use world_marker::{
    WorldMarker, WorldMarkerBatch, WorldMarkerHit, WorldMarkerOcclusion, WorldMarkerScreenRegion,
    hit_test_world_markers, hit_test_world_markers_with_view_projection,
    hit_test_world_markers_with_view_projection_and_visibility,
    hit_test_world_markers_with_visibility, layout_world_markers,
    layout_world_markers_with_view_projection,
    layout_world_markers_with_view_projection_and_visibility, layout_world_markers_with_visibility,
};
pub mod orbit_controls;
