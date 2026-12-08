//! # Myth Resources
//!
//! CPU-side data structures for rendering resources. These types define
//! the logical representation of rendering data before GPU upload.
//!
//! # Module Overview
//!
//! - [`mesh`] - Mesh objects combining geometry and materials
//! - [`geometry`] - Vertex data and attributes
//! - [`material`] - Material definitions (Physical, Phong, Unlit)
//! - [`texture`] - Texture configuration and sampling parameters
//! - [`image`] - Raw image data storage
//! - [`buffer`] - CPU buffer with version tracking
//! - [`uniforms`] - Shader uniform data structures
//! - [`shader_defines`] - Dynamic shader macro system
//! - [`primitives`] - Built-in geometry primitives
//! - [`ray`] - Validated three-dimensional rays for spatial queries
//! - [`character_collision`] - Backend-independent capsule collision query contracts
//! - [`handles`] - Strongly-typed resource handles
//! - [`binding`] - GPU binding resource descriptions

pub mod anti_aliasing;
pub mod asset_changes;
pub mod binding;
pub mod bloom;
pub mod buffer;
pub mod builder;
pub mod character_collision;
pub mod composite_collision;
pub mod fxaa;
#[cfg(feature = "3dgs")]
pub mod gaussian_splat;
pub mod geometry;
pub mod handles;
pub mod image;
pub mod input;
pub mod material;
pub mod mesh;
#[cfg(feature = "3dgs")]
pub mod myth_collision;
#[cfg(feature = "3dgs")]
mod oriented_capsule;
pub mod primitives;
pub mod ray;
pub mod shader_defines;
pub mod shared_buffer;
pub mod ssao;
pub mod ssgi;
pub mod ssr;
pub mod ssss;
pub mod taa;
#[cfg(feature = "terrain")]
pub mod terrain;
#[cfg(feature = "terrain")]
pub mod terrain_collision;
pub mod texture;
pub mod tone_mapping;
pub mod triangle_collision;
pub mod uniforms;
pub mod version_tracker;
#[cfg(feature = "3dgs-voxel")]
pub mod voxel_collision;

// Re-export handle types
pub use handles::{
    GaussianAssetHandle, GeometryHandle, GpuBufferHandle, ImageHandle, MaterialHandle,
    PrefabHandle, TerrainHandle, TextureHandle, VoxelCollisionHandle,
};

// Re-export common resource types
pub use material::{
    AlphaMode, Material, MaterialTrait, MaterialType, PhongMaterial, PhysicalFeatures,
    PhysicalMaterial, RenderableMaterialTrait, ShaderTemplateMode, Side, TextureSlot,
    TextureTransform, UnlitMaterial,
};
pub use mesh::Mesh;
#[cfg(feature = "3dgs")]
pub use myth_collision::{
    MYTH_COLLISION_MAX_SNAPSHOT_DECODED_BYTES, MYTH_COLLISION_MAX_SNAPSHOT_PAGES,
    MYTH_COLLISION_MAX_SNAPSHOT_TILES, MythCollisionCoveragePlan, MythCollisionLoadToken,
    MythCollisionRayHit, MythCollisionSnapshot, MythCollisionSnapshotError,
    MythCollisionSourceGeneration,
};

// Re-export the material definition macro
pub use myth_macros::myth_material;

// Re-export the GPU struct macro
pub use myth_macros::gpu_struct;

pub use anti_aliasing::AntiAliasingMode;
pub use bloom::BloomSettings;
pub use buffer::BufferRef;
pub use character_collision::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, CharacterCollisionTransform, CharacterCollisionTransformError,
    OrientedCapsule, TransformedCollision, VerticalCapsule,
};
pub use composite_collision::{CollisionRecoveryLimits, CompositeCollision};
pub use fxaa::{FxaaQuality, FxaaSettings};
#[cfg(feature = "3dgs")]
pub use gaussian_splat::{
    DEFAULT_GAUSSIAN_PAGE_SPLATS, GaussianAsset, GaussianAssetSettings, GaussianCloud,
    GaussianCodebookQ16Page, GaussianCodebookQ16Tables, GaussianColorSpace, GaussianDataError,
    GaussianPackedV1Builder, GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage,
    GaussianPageEncoding, GaussianPageId, GaussianSH4Coefficients, GaussianSHCoefficients,
    GaussianShTable, GaussianSourceBasis, GaussianSplat, MAX_EXPANDED_SH_WORDS_PER_RECORD,
    SH4_EXPANDED_SH_TAIL_WORDS, Splat2D,
};
pub use geometry::{
    Attribute, BoundingBox, BoundingSphere, Geometry, IndexAttribute, IndexFormat, VertexFormat,
};
pub use image::Image;
pub use image::{ColorSpace, DynamicImageError, ImageDataRef, ImageDimension, PixelFormat};
pub use input::{ButtonState, Input, Key, MouseButton};
pub use ray::Ray3;
pub use shader_defines::ShaderDefines;
pub use shared_buffer::{SharedBuffer, SharedBufferSnapshot};
pub use ssao::SsaoSettings;
pub use ssgi::{SsgiQuality, SsgiSettings};
pub use ssr::{SsrQuality, SsrSettings};
pub use ssss::{FeatureId, SssProfile, SssProfileData, SssRegistry, SsssSettings};
pub use taa::TaaSettings;
#[cfg(feature = "terrain")]
pub use terrain::TerrainAsset;
#[cfg(feature = "terrain")]
pub use terrain_collision::TerrainCollisionQuery;
pub use texture::{Texture, TextureSampler};
pub use tone_mapping::{AgxLook, ToneMappingMode, ToneMappingSettings};
pub use triangle_collision::TriangleMeshCollider;
pub use uniforms::{Mat3Uniform, WgslType};
#[cfg(feature = "3dgs-voxel")]
pub use voxel_collision::{
    CollisionQuery, CollisionRayHit, MAX_VOXEL_TREE_ITEMS,
    PLAYCANVAS_VOXEL_TO_GAUSSIAN_RENDER_LOCAL_SCALE, PLAYCANVAS_VOXEL_VERSION, VOXEL_LEAF_SIZE,
    VoxelCollisionAsset, VoxelCollisionDescriptor, VoxelCollisionError,
    playcanvas_voxel_to_gaussian_render_local_transform,
};

// Re-export binding/builder types for myth_render
pub use binding::BindingResource;
pub use builder::{Binding, BindingDesc, ResourceBuilder, WgslStructName};
