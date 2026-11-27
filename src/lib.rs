//! # Myth - A High-Performance, WGPU-Based Rendering Engine for Rust.
//!
//! Myth-Engine is a modern 3D rendering engine built with Rust and wgpu.
//! It provides a flexible, high-performance foundation for real-time graphics applications.
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use myth::prelude::*;

//! struct MyApp;

//! impl AppHandler for MyApp {
//!    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
//!        // 0. Create a Scene
//!        let scene = engine.scene_manager.create_active();
//!
//!        // 1. Create a cube mesh with a checkerboard texture
//!        let tex_handle = engine.assets.checkerboard(512, 64);
//!        let mesh_handle = scene.spawn_box(
//!            1.0, 1.0, 1.0,
//!            PhongMaterial::new(Vec4::new(1.0, 0.76, 0.33, 1.0)).with_map(tex_handle),
//!            &engine.assets,
//!        );
//!        // 2. Setup Camera
//!        let cam_node_id = scene.add_camera(Camera::new_perspective(45.0, 1280.0 / 720.0, 0.1));
//!        scene.edit_node(cam_node_id).set_position(0.0, 0.0, 5.0).look_at(Vec3::ZERO);
//!        scene.active_camera = Some(cam_node_id);
//!        // 3. Add Light
//!        scene.add_light(Light::new_directional(Vec3::ONE, 5.0));
//!
//!        // 4. Setup update callback to rotate the cube
//!        scene.on_update(move |scene, _input, _dt| {
//!            if let Some(node) = scene.node_mut(mesh_handle) {
//!                let rot_y = Quat::from_rotation_y(0.02);
//!                let rot_x = Quat::from_rotation_x(0.01);
//!                node.transform.rotation = node.transform.rotation * rot_y * rot_x;
//!            }
//!        });
//!        Self {}
//!    }
//! }

//! fn main() -> myth::Result<()> {
//!     App::new().with_title("Myth-Engine Demo").run::<MyApp>()
//! }
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `winit` | **yes** | Window management via winit |
//! | `gltf` | **yes** | glTF 2.0 model loading |
//! | `scene-io` | no | Versioned scene documents and source-described save/load |
//! | `http` | **yes** | HTTP asset loading |
//! | `wasm-allocator` | no | Optional allocator factory for single-threaded WebAssembly |
//! | `gltf-meshopt` | no | Meshopt decompression for glTF |
//! | `egui` | no | Optional Myth-native egui integration |
//! | `debug_view` | no | Render graph debug view targets |
//! | `rdg_inspector` | no | Render graph inspector |
//! | `3dgs` | no | Core 3D Gaussian Splatting support, including PLY loading |
//! | `3dgs-full` | no | All 3DGS formats and voxel collision support |
//! | `3dgs-npz` | no | NPZ loader for 3D Gaussian Splatting (includes `3dgs`) |
//! | `3dgs-spz` | no | SPZ v4 loader for 3D Gaussian Splatting (includes `3dgs`) |
//! | `3dgs-sog` | no | Static and streamed PlayCanvas / SuperSplat SOG v2 support (includes `3dgs`) |
//! | `3dgs-voxel` | no | Voxel collision sidecars for 3DGS navigation (includes `3dgs`) |

// ============================================================================
// Sub-crate re-exports (facade modules matching the old monolith paths)
// ============================================================================

/// Error types and `Result` alias.
pub mod errors {
    pub use myth_core::errors::*;
}

/// Optional memory allocation policy for single-threaded WebAssembly.
#[cfg(all(
    feature = "wasm-allocator",
    target_arch = "wasm32",
    not(target_feature = "atomics")
))]
pub use myth_core::wasm_allocator;

/// Scene graph – nodes, cameras, lights, transforms.
pub use myth_scene as scene;

/// Versioned scene documents, source-described assets, and save/load support.
#[cfg(feature = "scene-io")]
pub use myth_scene_io as scene_io;

/// Native helper primitives and transactional transform/crop tools. Independent
/// of scene format, windowing, Gaussian rendering and editor persistence.
pub use myth_gizmos as gizmos;

/// GPU resource definitions – geometry, material, texture, mesh, etc.
pub use myth_resources as resources;

/// Animation system – clips, mixers, tracks, skeletal / morph-target.
pub use myth_animation as animation;

/// Asset loading – server, storage, glTF loaders.
pub use myth_assets as assets;

/// Gaussian package and stream schemas.
#[cfg(feature = "3dgs")]
pub use myth_gaussian as gaussian;

/// Heightfield files, validation, and CPU terrain tools.
#[cfg(feature = "terrain")]
pub use myth_terrain as terrain;

/// Renderer internals – core, graph, pipeline.
pub use myth_render as renderer;

/// Application framework – engine, handlers, windowing.
#[cfg(feature = "winit")]
pub use myth_app as app;

/// Optional egui integration.
#[cfg(feature = "egui")]
pub use myth_egui as egui;

/// Engine core without windowing (always available even without `winit`).
pub mod engine {
    pub use myth_app::engine::*;
    pub use myth_app::{AppLifecycleEvent, AppLifecycleGeneration, AppLifecycleState};
    #[cfg(feature = "3dgs")]
    pub use myth_app::{
        GaussianRuntimePreset, MythCollisionWalkAdvance, MythCollisionWalkError,
        MythCollisionWalkPolicy, MythCollisionWalkSession, MythCollisionWalkSpawn,
        MythCollisionWalkState, VisualPickCoverage, VisualPickError, VisualPickOptions,
        VisualPickRequestId, VisualPickResult, VisualPickStatus,
    };
    #[cfg(feature = "terrain")]
    pub use myth_app::{TerrainWalkSession, rebase_terrain_world};
}

// ============================================================================
// Local utilities (re-exports from sub-crates)
// ============================================================================

pub mod utils {
    pub use myth_app::OrbitControls;
    #[cfg(feature = "3dgs-voxel")]
    pub use myth_app::VoxelWalkSpawnPolicy;
    pub use myth_app::{
        FirstPersonConstraint, WalkCommand, WalkControls, WalkControlsConfig, WalkControlsError,
        WalkEvents, WalkMode, WalkTargetNavigator, WalkTargetNavigatorConfig,
        WalkTargetNavigatorError, WalkTargetStatus, WalkTargetUpdate, WalkUpdate,
    };
}

// ============================================================================
// Math module – re-exported glam types
// ============================================================================

pub mod math {
    pub use glam::*;
}

// ============================================================================
// Render module – high-level rendering API alias
// ============================================================================

pub mod render {
    pub use myth_render::graph::{FrameComposer, RenderState};
    #[cfg(not(target_arch = "wasm32"))]
    pub use myth_render::native_pipeline::{NativeFrameMode, NativeFramePipeline};
    pub use myth_render::renderer::FrameTime;
    pub use myth_render::renderer::{ExtractedView, ExtractedViews, Renderer};
    #[cfg(feature = "3dgs")]
    pub use myth_render::settings::GaussianLodPolicy;
    #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
    pub use myth_render::settings::GaussianVisibleWorksetDiagnostics;
    pub use myth_render::settings::{
        ClusteredShadingMode, GpuDrivenMode, OpaqueDepthMode, RenderPath, RendererInitConfig,
        RendererSettings,
    };
    #[cfg(feature = "3dgs")]
    pub use myth_render::settings::{
        GaussianBudgetStrategy, GaussianCompositingDomain, GaussianResidencyPolicy,
        GaussianResidencyStats, GaussianStreamingPresentationStats, GaussianStreamingRegionKey,
        GaussianStreamingRegionPhase, GaussianStreamingRegionStats,
        GaussianStreamingRepresentationKey, GaussianStreamingSourceKind,
        GaussianStreamingSourceStats, GaussianWorksetPolicy, GaussianWorksetStats,
    };
    #[cfg(feature = "terrain")]
    pub use myth_render::{
        ExtractedTerrainInstance, TerrainRenderConfig, TerrainRenderStats, TerrainVisualHit,
    };
    #[cfg(not(target_arch = "wasm32"))]
    pub use myth_render::{OwnedViewExtractor, OwnedViewSnapshot};
    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub use myth_render::{ReadyTerrainPages, TerrainDemand};
    #[cfg(feature = "3dgs")]
    pub use myth_render::{
        VisualPickCoverage, VisualPickError, VisualPickOptions, VisualPickRequestId,
        VisualPickResult, VisualPickStatus,
    };

    /// Low-level GPU context access.
    pub mod core {
        pub use myth_render::core::{BindingResource, Bindings, ResourceBuilder};
        pub use myth_render::core::{
            FrameReadback, FrameReadbackColorSpace, FrameReadbackError, FrameReadbackPixelFormat,
            FrameReadbackRequestId,
        };
        pub use myth_render::core::{
            GpuDrivenCapabilities, GpuDrivenTier, ResourceManager, WgpuContext,
        };
        pub use myth_render::core::{ReadbackError, ReadbackFrame, ReadbackStream};
    }
}

// ============================================================================
// Prelude – common imports for everyday use
// ============================================================================

pub mod prelude {
    // Application
    #[cfg(feature = "winit")]
    pub use myth_app::winit::App;
    pub use myth_app::{
        AppHandler, AppLifecycleEvent, AppLifecycleGeneration, AppLifecycleState,
        CursorCaptureMode, CursorIcon, Window,
    };
    pub use myth_app::{Engine, FrameState};
    #[cfg(feature = "3dgs")]
    pub use myth_app::{
        GaussianRuntimePreset, MythCollisionWalkAdvance, MythCollisionWalkError,
        MythCollisionWalkPolicy, MythCollisionWalkSession, MythCollisionWalkSpawn,
        MythCollisionWalkState, VisualPickCoverage, VisualPickError, VisualPickOptions,
        VisualPickRequestId, VisualPickResult, VisualPickStatus,
    };

    // Scene graph
    pub use myth_core::{NodeHandle, SkeletonKey, Transform};
    pub use myth_scene::camera::ProjectionType;
    pub use myth_scene::{
        BackgroundMapping, BackgroundMode, BackgroundSettings, Camera, DayNightCycle, Light,
        LightKind, Node, NodeEditor, OutlineSettings, ProceduralSkyParams, Scene, SceneHit,
        SceneHitDomain, SceneHitQuality, SceneHitSource, SceneLogic, SceneRaycastLimitations,
        SceneRaycastOptions, SceneRaycastOutcome, WorldMarker, WorldMarkerBatch, WorldMarkerHit,
        WorldMarkerOcclusion, WorldMarkerScreenRegion, hit_test_world_markers,
        hit_test_world_markers_with_view_projection,
        hit_test_world_markers_with_view_projection_and_visibility,
        hit_test_world_markers_with_visibility, layout_world_markers,
        layout_world_markers_with_view_projection,
        layout_world_markers_with_view_projection_and_visibility,
        layout_world_markers_with_visibility,
    };
    #[cfg(feature = "3dgs")]
    pub use myth_scene::{
        GaussianClip, GaussianClipError, GaussianGridReveal, GaussianGridRevealError,
        GaussianInstance, GaussianLodConstraint, GaussianNativeApproximateMaterial,
        GaussianNativeApproximateMaterialError, GaussianNativeSurfaceError,
        GaussianNativeSurfaceMode, GaussianNativeSurfaceSettings, GaussianPresentation,
        GaussianRadialDotShape, GaussianRadialDualWave, GaussianRadialReveal,
        GaussianRadialRevealError, GaussianRadialRevealFinish, GaussianRadialRevealMode,
        GaussianRadialTintBlend, GaussianReveal,
    };

    // Resources
    #[cfg(feature = "3dgs")]
    pub use myth_resources::MythCollisionCoveragePlan;
    pub use myth_resources::{
        AlphaMode, BloomSettings, FxaaQuality, FxaaSettings, Geometry, Image, Material,
        MaterialType, Mesh, PhongMaterial, PhysicalMaterial, Ray3, RenderableMaterialTrait, Side,
        SsaoSettings, SsgiQuality, SsgiSettings, SsrQuality, SsrSettings, SsssSettings,
        TaaSettings, Texture, TextureSlot, UnlitMaterial,
    };
    pub use myth_resources::{
        CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
        CharacterCollisionQueryError, CharacterCollisionTransform,
        CharacterCollisionTransformError, OrientedCapsule, TransformedCollision, VerticalCapsule,
    };
    #[cfg(feature = "3dgs-voxel")]
    pub use myth_resources::{
        CollisionQuery, CollisionRayHit, VoxelCollisionAsset, VoxelCollisionDescriptor,
        VoxelCollisionHandle, playcanvas_voxel_to_gaussian_render_local_transform,
    };

    // Assets
    pub use myth_assets::ColorSpace;
    pub use myth_assets::SceneExt;
    #[cfg(feature = "gltf")]
    pub use myth_assets::loaders::gltf::GltfLoader;
    pub use myth_assets::{
        AssetFullResponsePolicy, AssetServer, GeometryHandle, ImageHandle, MaterialHandle,
        PrefabHandle, TextureHandle,
    };
    #[cfg(feature = "3dgs")]
    pub use myth_assets::{
        GaussianPackageAsset, GaussianPackageCollisionBinding, GaussianPackageMediaBinding,
        GaussianPackageMythCollisionBinding, GaussianRegionId, GaussianRepresentationId,
        GaussianStream, GaussianStreamPageId, GaussianStreamingResourcePolicy,
        GaussianStreamingResourcePolicyError, MgsResourcePolicy, MythCollisionRangeConfig,
        MythCollisionRangeDemand, MythCollisionRangeDemandState, MythCollisionRangeDemandToken,
        MythCollisionRangeError, MythCollisionRangeErrorCode, MythCollisionRangeManager,
        MythCollisionRangeObservation, MythCollisionRangeSnapshot, MythCollisionRangeStats,
        MythGaussianStreamDemandState, MythGaussianStreamDemandToken,
        MythGaussianStreamPageSnapshot, MythGaussianStreamRepresentationDemand,
        MythGaussianStreamSnapshot, MythGaussianStreamStats, MythGaussianStreamTransportKind,
        MythGaussianStreamWorkState,
    };
    #[cfg(feature = "3dgs-sog")]
    pub use myth_assets::{StreamedSogResourcePolicy, StreamedSogSnapshot, StreamedSogStats};

    // Animation
    pub use myth_animation::{
        AnimationAction, AnimationClip, AnimationEvent, AnimationMixer, ClipBinding, FiredEvent,
        LoopMode, Rig,
    };

    // Math
    pub use glam::{Affine3A, EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

    // Utilities
    pub use myth_app::OrbitControls;
    #[cfg(feature = "3dgs-voxel")]
    pub use myth_app::VoxelWalkSpawnPolicy;
    pub use myth_app::{
        FirstPersonConstraint, WalkCommand, WalkControls, WalkControlsConfig, WalkControlsError,
        WalkEvents, WalkMode, WalkTargetNavigator, WalkTargetNavigatorConfig,
        WalkTargetNavigatorError, WalkTargetStatus, WalkTargetUpdate, WalkUpdate,
    };

    // Optional egui integration
    #[cfg(feature = "egui")]
    pub use myth_egui::{UiPass, UiPassNode};

    // Renderer
    pub use myth_render::core::{
        FrameReadback, FrameReadbackColorSpace, FrameReadbackError, FrameReadbackPixelFormat,
        FrameReadbackRequestId,
    };
    pub use myth_render::graph::FrameComposer;
    #[cfg(feature = "3dgs")]
    pub use myth_render::settings::GaussianLodPolicy;
    #[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
    pub use myth_render::settings::GaussianVisibleWorksetDiagnostics;
    pub use myth_render::settings::{
        AntiAliasingMode, ClusteredShadingMode, GpuDrivenMode, OpaqueDepthMode, RenderPath,
        RendererInitConfig, RendererSettings,
    };
    #[cfg(feature = "3dgs")]
    pub use myth_render::settings::{
        GaussianBudgetStrategy, GaussianCompositingDomain, GaussianResidencyPolicy,
        GaussianResidencyStats, GaussianStreamingPresentationStats, GaussianStreamingRegionKey,
        GaussianStreamingRegionPhase, GaussianStreamingRegionStats,
        GaussianStreamingRepresentationKey, GaussianStreamingSourceKind,
        GaussianStreamingSourceStats, GaussianWorksetPolicy, GaussianWorksetStats,
    };
    #[cfg(feature = "debug_view")]
    pub use myth_scene::{DebugViewMode, DebugViewSettings};
}

// ============================================================================
// Top-level re-exports for convenience
// ============================================================================

// Application
#[cfg(feature = "winit")]
pub use myth_app::winit::App;
pub use myth_app::{
    AppHandler, AppLifecycleEvent, AppLifecycleGeneration, AppLifecycleState, CursorCaptureMode,
    CursorIcon, Window,
};
pub use myth_app::{Engine, FrameState};
#[cfg(feature = "3dgs")]
pub use myth_app::{
    GaussianRuntimePreset, MythCollisionWalkAdvance, MythCollisionWalkError,
    MythCollisionWalkPolicy, MythCollisionWalkSession, MythCollisionWalkSpawn,
    MythCollisionWalkState,
};
pub use myth_macros::main;
pub use myth_render::ClusteredShadingMode;
#[cfg(feature = "3dgs")]
pub use myth_render::GaussianLodPolicy;
#[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
pub use myth_render::GaussianVisibleWorksetDiagnostics;
pub use myth_render::core::{
    FrameReadback, FrameReadbackColorSpace, FrameReadbackError, FrameReadbackPixelFormat,
    FrameReadbackRequestId,
};
#[cfg(feature = "3dgs")]
pub use myth_render::{
    GaussianBudgetStrategy, GaussianCompositingDomain, GaussianResidencyPolicy,
    GaussianResidencyStats, GaussianStreamingPresentationStats, GaussianStreamingRegionKey,
    GaussianStreamingRegionPhase, GaussianStreamingRegionStats, GaussianStreamingRepresentationKey,
    GaussianStreamingSourceKind, GaussianStreamingSourceStats, GaussianWorksetPolicy,
    GaussianWorksetStats,
};
pub use myth_render::{GpuDrivenCapabilities, GpuDrivenMode, GpuDrivenTier};

// Scene
pub use myth_core::{NodeHandle, Transform};

/// Opt-in native frame timeline and matching application observations.
#[cfg(feature = "frame_timeline")]
pub use myth_core::frame_timeline;
pub use myth_scene::{
    BackgroundMapping, BackgroundMode, BackgroundSettings, Camera, DayNightCycle, GeometryQuery,
    GeometrySnapshot, Light, Node, OutlineSettings, ProceduralSkyParams, Scene, SceneHit,
    SceneHitDomain, SceneHitQuality, SceneHitSource, SceneRaycastLimitations, SceneRaycastOptions,
    SceneRaycastOutcome, WorldMarker, WorldMarkerBatch, WorldMarkerHit, WorldMarkerOcclusion,
    WorldMarkerScreenRegion, hit_test_world_markers, hit_test_world_markers_with_view_projection,
    hit_test_world_markers_with_view_projection_and_visibility,
    hit_test_world_markers_with_visibility, layout_world_markers,
    layout_world_markers_with_view_projection,
    layout_world_markers_with_view_projection_and_visibility, layout_world_markers_with_visibility,
};
#[cfg(feature = "3dgs")]
pub use myth_scene::{
    GaussianClip, GaussianClipError, GaussianGridReveal, GaussianGridRevealError, GaussianInstance,
    GaussianLodConstraint, GaussianNativeApproximateMaterial,
    GaussianNativeApproximateMaterialError, GaussianNativeSurfaceError, GaussianNativeSurfaceMode,
    GaussianNativeSurfaceSettings, GaussianPresentation, GaussianRadialDotShape,
    GaussianRadialDualWave, GaussianRadialReveal, GaussianRadialRevealError,
    GaussianRadialRevealFinish, GaussianRadialRevealMode, GaussianRadialTintBlend, GaussianReveal,
};

// Resources
#[cfg(feature = "3dgs")]
pub use myth_gaussian::package::{
    GAUSSIAN_PACKAGE_BUILD_KEY_PROFILE, GAUSSIAN_PACKAGE_FILE_SUFFIX, GAUSSIAN_PACKAGE_KIND,
    GAUSSIAN_PACKAGE_LEGACY_SCHEMA_VERSION, GAUSSIAN_PACKAGE_MAX_ATTACHMENTS,
    GAUSSIAN_PACKAGE_MAX_COMPANIONS, GAUSSIAN_PACKAGE_MAX_DOCUMENT_BYTES,
    GAUSSIAN_PACKAGE_MAX_LOCALES, GAUSSIAN_PACKAGE_MAX_MARKER_BLOCKS,
    GAUSSIAN_PACKAGE_MAX_MARKER_LIST_ITEMS, GAUSSIAN_PACKAGE_MAX_MARKERS,
    GAUSSIAN_PACKAGE_MAX_MEDIA, GAUSSIAN_PACKAGE_MAX_MEDIA_BYTES,
    GAUSSIAN_PACKAGE_MAX_MEDIA_DIMENSION, GAUSSIAN_PACKAGE_MAX_MEDIA_ITEM_BYTES,
    GAUSSIAN_PACKAGE_MAX_MEDIA_PIXELS, GAUSSIAN_PACKAGE_MAX_RESOURCES,
    GAUSSIAN_PACKAGE_MAX_THUMBNAIL_BYTES, GAUSSIAN_PACKAGE_MAX_TOUR_DWELL_MILLISECONDS,
    GAUSSIAN_PACKAGE_MAX_TOUR_STOPS, GAUSSIAN_PACKAGE_MAX_TOURS, GAUSSIAN_PACKAGE_MAX_VIEWS,
    GAUSSIAN_PACKAGE_MIN_TOUR_DWELL_MILLISECONDS, GAUSSIAN_PACKAGE_SCHEMA_VERSION,
    GAUSSIAN_PACKAGE_THUMBNAIL_HEIGHT, GAUSSIAN_PACKAGE_THUMBNAIL_WIDTH,
    GAUSSIAN_PACKAGE_VIEW_HANDOFF_FILE_SUFFIX, GAUSSIAN_PACKAGE_VIEW_HANDOFF_KIND,
    GAUSSIAN_PACKAGE_VIEW_HANDOFF_MAX_DOCUMENT_BYTES, GAUSSIAN_PACKAGE_VIEW_HANDOFF_SCHEMA_VERSION,
    GAUSSIAN_PORTABLE_LOCALE_MAX_BYTES, GAUSSIAN_PORTABLE_LOCALE_PROFILE,
    GAUSSIAN_VISUAL_BUILD_KEY_PROFILE, GaussianContentFormat, GaussianPackage,
    GaussianPackageAttachment, GaussianPackageAttachmentKind, GaussianPackageBuildKey,
    GaussianPackageCompanion, GaussianPackageCompanionFormat, GaussianPackageCompanionKind,
    GaussianPackageContent, GaussianPackageDecoderOptions, GaussianPackageDigest,
    GaussianPackageDigestAlgorithm, GaussianPackageError, GaussianPackageErrorCode,
    GaussianPackageLocalization, GaussianPackageLocalizedMarker, GaussianPackageLocalizedTour,
    GaussianPackageLocalizedView, GaussianPackageMarker, GaussianPackageMarkerContent,
    GaussianPackageMarkerListStyle, GaussianPackageMedia, GaussianPackageMediaType,
    GaussianPackageProjection, GaussianPackageProvenance, GaussianPackageResolvedLocalization,
    GaussianPackageResolvedMarker, GaussianPackageResolvedTour, GaussianPackageResolvedView,
    GaussianPackageResource, GaussianPackageTour, GaussianPackageTourRepeat,
    GaussianPackageTourStop, GaussianPackageTourTransition, GaussianPackageTransform,
    GaussianPackageView, GaussianPackageViewHandoff, GaussianPortableLocale, GaussianSpzFrame,
    GaussianStreamedSogCompatibility, GaussianVisualBuildKey, parse_gaussian_package,
    parse_gaussian_package_view_handoff,
};
#[cfg(feature = "3dgs")]
pub use myth_resources::MythCollisionCoveragePlan;
#[cfg(feature = "3dgs")]
pub use myth_resources::gaussian_splat::{
    GaussianAsset, GaussianAssetSettings, GaussianCloud, GaussianCodebookQ16Page,
    GaussianCodebookQ16Tables, GaussianColorSpace, GaussianDataError, GaussianPackedV1Builder,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis,
};
pub use myth_resources::primitives::{
    ConeOptions, CylinderOptions, PlaneOptions, SphereOptions, TorusOptions, create_box,
    create_cone, create_cylinder, create_plane, create_sphere, create_torus,
};
pub use myth_resources::{
    AgxLook, AlphaMode, AntiAliasingMode, Attribute, FxaaQuality, FxaaSettings, Geometry, Image,
    IndexFormat, Material, MaterialTrait, MaterialType, Mesh, PhongMaterial, PhysicalMaterial,
    Ray3, RenderableMaterialTrait, ShaderDefines, ShaderTemplateMode, Side, SsaoSettings,
    SsgiQuality, SsgiSettings, SsrQuality, SsrSettings, SsssSettings, TaaSettings, Texture,
    TextureSlot, TextureTransform, ToneMappingMode, ToneMappingSettings, UnlitMaterial,
    VertexFormat,
};
pub use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, CharacterCollisionTransform, CharacterCollisionTransformError,
    OrientedCapsule, TransformedCollision, VerticalCapsule,
};
#[cfg(feature = "3dgs-voxel")]
pub use myth_resources::{
    CollisionQuery, CollisionRayHit, PLAYCANVAS_VOXEL_TO_GAUSSIAN_RENDER_LOCAL_SCALE,
    VoxelCollisionAsset, VoxelCollisionDescriptor, VoxelCollisionError,
    playcanvas_voxel_to_gaussian_render_local_transform,
};

// Assets
#[cfg(feature = "3dgs-voxel")]
pub use myth_assets::VoxelCollisionHandle;
#[cfg(all(feature = "3dgs-npz", not(target_arch = "wasm32")))]
pub use myth_assets::load_gaussian_npz_from_source;
#[cfg(feature = "3dgs-npz")]
pub use myth_assets::load_gaussian_npz_from_source_async;
#[cfg(all(feature = "3dgs", not(target_arch = "wasm32")))]
pub use myth_assets::load_gaussian_ply_from_source;
#[cfg(feature = "3dgs")]
pub use myth_assets::load_gaussian_ply_from_source_async;
#[cfg(all(feature = "3dgs-sog", not(target_arch = "wasm32")))]
pub use myth_assets::load_gaussian_sog_from_source;
#[cfg(feature = "3dgs-sog")]
pub use myth_assets::load_gaussian_sog_from_source_async;
#[cfg(all(feature = "3dgs-voxel", not(target_arch = "wasm32")))]
pub use myth_assets::load_voxel_collision_from_source;
#[cfg(feature = "3dgs-voxel")]
pub use myth_assets::load_voxel_collision_from_source_async;
#[cfg(feature = "3dgs-npz")]
pub use myth_assets::loaders::npz::load_gaussian_npz;
#[cfg(feature = "3dgs")]
pub use myth_assets::loaders::ply::load_gaussian_ply;
#[cfg(feature = "3dgs-sog")]
pub use myth_assets::loaders::sog::load_gaussian_sog;
#[cfg(feature = "3dgs-spz")]
pub use myth_assets::loaders::spz::{
    SpzLoadOptions, SpzUntaggedSourceFrame, load_gaussian_spz, load_gaussian_spz_with_options,
};
#[cfg(feature = "3dgs-voxel")]
pub use myth_assets::loaders::{decode_voxel_collision, decode_voxel_collision_archive};
pub use myth_assets::{
    AssetFullResponsePolicy, AssetSource, ColorSpace, GaussianAssetHandle, ResolveGeometry,
    ResolveMaterial, SceneExt,
};
pub use myth_assets::{AssetServer, GeometryHandle, ImageHandle, MaterialHandle, TextureHandle};
#[cfg(feature = "3dgs")]
pub use myth_assets::{
    GaussianPackageAsset, GaussianPackageCollisionBinding, GaussianPackageMediaBinding,
    GaussianPackageMythCollisionBinding, GaussianRegionId, GaussianRepresentationId,
    GaussianStream, GaussianStreamPageId, GaussianStreamingResourcePolicy,
    GaussianStreamingResourcePolicyError, MgsResourcePolicy, MythCollisionRangeConfig,
    MythCollisionRangeDemand, MythCollisionRangeDemandState, MythCollisionRangeDemandToken,
    MythCollisionRangeError, MythCollisionRangeErrorCode, MythCollisionRangeManager,
    MythCollisionRangeObservation, MythCollisionRangeSnapshot, MythCollisionRangeStats,
    MythGaussianStreamDemandState, MythGaussianStreamDemandToken, MythGaussianStreamPageSnapshot,
    MythGaussianStreamRepresentationDemand, MythGaussianStreamSnapshot, MythGaussianStreamStats,
    MythGaussianStreamTransportKind, MythGaussianStreamWorkState,
};
#[cfg(feature = "3dgs-sog")]
pub use myth_assets::{StreamedSogResourcePolicy, StreamedSogSnapshot, StreamedSogStats};
#[cfg(all(feature = "3dgs-spz", not(target_arch = "wasm32")))]
pub use myth_assets::{load_gaussian_spz_from_source, load_gaussian_spz_from_source_with_options};
#[cfg(feature = "3dgs-spz")]
pub use myth_assets::{
    load_gaussian_spz_from_source_async, load_gaussian_spz_from_source_with_options_async,
};

// Animation
pub use myth_animation::{
    AnimationAction, AnimationClip, AnimationEvent, AnimationMixer, AnimationSystem, Binder,
    ClipBinding, FiredEvent, InterpolationMode, LoopMode, Rig, Track, TrackBinding, TrackData,
    TrackMeta,
};

// Renderer
pub use myth_render::graph::FrameComposer;
pub use myth_render::settings::{
    OpaqueDepthMode, RenderPath, RendererInitConfig, RendererSettings,
};
pub use myth_render::wgpu;
pub use myth_render::{ExtractedView, ExtractedViews, Renderer};
#[cfg(not(target_arch = "wasm32"))]
pub use myth_render::{NativeFrameMode, NativeFramePipeline};

// Errors
pub use myth_core::{AssetError, Error, PlatformError, RenderError, Result};

// Utilities
pub use myth_app::OrbitControls;
#[cfg(feature = "3dgs-voxel")]
pub use myth_app::VoxelWalkSpawnPolicy;
pub use myth_app::{
    FirstPersonConstraint, WalkCommand, WalkControls, WalkControlsConfig, WalkControlsError,
    WalkEvents, WalkMode, WalkTargetNavigator, WalkTargetNavigatorConfig, WalkTargetNavigatorError,
    WalkTargetStatus, WalkTargetUpdate, WalkUpdate,
};
pub use myth_core::utils::interner;
