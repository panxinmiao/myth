//! Portable asset descriptions and CPU-only realization of a scene's resources.
//!
//! Runtime handles are deliberately confined to `ResolvedAssets`. glTF subresources
//! are addressed by the loader's prefab node index; changing a source model requires
//! an explicit reimport, rather than treating these indices as persistent node IDs.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use glam::{Vec2, Vec4};
use myth_assets::{AssetServer, Prefab};
use myth_resources::material::{MaterialSettings, PhongUniforms, PhysicalUniforms, UnlitUniforms};
use myth_resources::{
    AlphaMode, ColorSpace, FeatureId, GaussianAssetHandle, Geometry, GeometryHandle, Material,
    MaterialHandle, MaterialType, PhongMaterial, PhysicalFeatures, PhysicalMaterial, Side,
    TextureHandle, TextureSlot, TextureTransform, UnlitMaterial,
};
use serde::{Deserialize, Serialize};

use crate::materials::{CustomMaterialDocument, MaterialCodecRegistry, SssProfileDocument};
use crate::{AssetId, Result, SceneIoError};

/// A logical asset record. Source URIs are relative to the scene document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AssetDocument {
    Texture(TextureDocument),
    Geometry(GeometryDocument),
    Material(MaterialDocument),
    Gaussian(GaussianSourceDocument),
    Terrain(crate::TerrainSourceDocument),
    SssProfile(SssProfileDocument),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureColorSpace {
    Srgb,
    Linear,
}

impl From<TextureColorSpace> for ColorSpace {
    fn from(value: TextureColorSpace) -> Self {
        match value {
            TextureColorSpace::Srgb => Self::Srgb,
            TextureColorSpace::Linear => Self::Linear,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextureDocument {
    /// Native CPU image file, with an independent texture view and sampler.
    Native {
        uri: String,
        /// Shared CPU image identity, separate from byte deduplication on disk.
        image_id: String,
        /// Shared texture-view identity, independent of the image identity.
        texture_id: String,
        settings: myth_assets::native_image::NativeTextureSettings,
    },
    Image {
        uri: String,
        color_space: TextureColorSpace,
        mipmaps: bool,
    },
    Hdr {
        uri: String,
    },
    /// External 3D color grading LUT in the engine's .cube or .bin format.
    Lut {
        uri: String,
    },
    Checkerboard {
        size: u32,
        squares: u32,
    },
    /// Retains an embedded/external glTF texture, its sampler and color-space intent.
    Gltf {
        uri: String,
        node_index: usize,
        slot: String,
    },
}

impl TextureDocument {
    /// The shader-visible view shape, available before loading source bytes.
    #[must_use]
    pub fn view_dimension(&self) -> wgpu::TextureViewDimension {
        match self {
            Self::Native { settings, .. } => settings.view_dimension.into(),
            Self::Lut { .. } => wgpu::TextureViewDimension::D3,
            Self::Image { .. }
            | Self::Hdr { .. }
            | Self::Checkerboard { .. }
            | Self::Gltf { .. } => wgpu::TextureViewDimension::D2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GeometryDocument {
    /// Native geometry file containing authored vertex/index and Morph buffers.
    Native {
        uri: String,
        geometry_id: String,
    },
    Box {
        size: [f32; 3],
    },
    Sphere {
        radius: f32,
        width_segments: u32,
        height_segments: u32,
    },
    Plane {
        size: [f32; 2],
    },
    GltfPrimitive {
        uri: String,
        node_index: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianSourceDocument {
    /// Lossless resident packed pages, shared SH, basis and appearance settings.
    Native {
        uri: String,
    },
    Ply {
        uri: String,
    },
    /// Opening an MGS source waits for the required resident/bootstrap content.
    /// Adaptive pages remain streamed, following the engine's MGS contract.
    Mgs {
        uri: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialSide {
    Front,
    Back,
    Double,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialAlphaMode {
    Opaque,
    Mask,
    Blend,
    BlendMask,
}

// Authoring documents cannot depend on wgpu's optional serde feature. Preserve
// all runtime blend factors with explicit, stable names rather than discarding
// custom material state on scene round trips.
macro_rules! blend_document_enum {
    ($name:ident, $gpu:ident, $($variant:ident),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name { $($variant),+ }
        impl From<wgpu::$gpu> for $name {
            fn from(value: wgpu::$gpu) -> Self {
                match value { $(wgpu::$gpu::$variant => Self::$variant),+ }
            }
        }
        impl From<$name> for wgpu::$gpu {
            fn from(value: $name) -> Self {
                match value { $($name::$variant => Self::$variant),+ }
            }
        }
    };
}

blend_document_enum!(
    MaterialBlendFactor,
    BlendFactor,
    Zero,
    One,
    Src,
    OneMinusSrc,
    SrcAlpha,
    OneMinusSrcAlpha,
    Dst,
    OneMinusDst,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturated,
    Constant,
    OneMinusConstant,
    Src1,
    OneMinusSrc1,
    Src1Alpha,
    OneMinusSrc1Alpha
);
blend_document_enum!(
    MaterialBlendOperation,
    BlendOperation,
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialBlendComponentDocument {
    pub src_factor: MaterialBlendFactor,
    pub dst_factor: MaterialBlendFactor,
    pub operation: MaterialBlendOperation,
}

impl From<wgpu::BlendComponent> for MaterialBlendComponentDocument {
    fn from(value: wgpu::BlendComponent) -> Self {
        Self {
            src_factor: value.src_factor.into(),
            dst_factor: value.dst_factor.into(),
            operation: value.operation.into(),
        }
    }
}

impl From<MaterialBlendComponentDocument> for wgpu::BlendComponent {
    fn from(value: MaterialBlendComponentDocument) -> Self {
        Self {
            src_factor: value.src_factor.into(),
            dst_factor: value.dst_factor.into(),
            operation: value.operation.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialBlendStateDocument {
    pub color: MaterialBlendComponentDocument,
    pub alpha: MaterialBlendComponentDocument,
}

impl From<wgpu::BlendState> for MaterialBlendStateDocument {
    fn from(value: wgpu::BlendState) -> Self {
        Self {
            color: value.color.into(),
            alpha: value.alpha.into(),
        }
    }
}

impl From<MaterialBlendStateDocument> for wgpu::BlendState {
    fn from(value: MaterialBlendStateDocument) -> Self {
        Self {
            color: value.color.into(),
            alpha: value.alpha.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaterialSettingsDocument {
    pub alpha_mode: MaterialAlphaMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend_state: Option<MaterialBlendStateDocument>,
    pub alpha_to_coverage: bool,
    pub depth_write: bool,
    pub depth_test: bool,
    pub side: MaterialSide,
}

impl Default for MaterialSettingsDocument {
    fn default() -> Self {
        Self::from(MaterialSettings::default())
    }
}

impl From<MaterialSettings> for MaterialSettingsDocument {
    fn from(value: MaterialSettings) -> Self {
        Self {
            blend_state: value.blend_state.map(Into::into),
            alpha_mode: match value.alpha_mode {
                AlphaMode::Opaque => MaterialAlphaMode::Opaque,
                AlphaMode::Mask => MaterialAlphaMode::Mask,
                AlphaMode::Blend => MaterialAlphaMode::Blend,
                AlphaMode::BlendMask => MaterialAlphaMode::BlendMask,
            },
            alpha_to_coverage: value.alpha_to_coverage,
            depth_write: value.depth_write,
            depth_test: value.depth_test,
            side: match value.side {
                Side::Front => MaterialSide::Front,
                Side::Back => MaterialSide::Back,
                Side::Double => MaterialSide::Double,
            },
        }
    }
}

impl From<&MaterialSettingsDocument> for MaterialSettings {
    fn from(value: &MaterialSettingsDocument) -> Self {
        Self {
            blend_state: value.blend_state.map(Into::into),
            alpha_mode: match value.alpha_mode {
                MaterialAlphaMode::Opaque => AlphaMode::Opaque,
                MaterialAlphaMode::Mask => AlphaMode::Mask,
                MaterialAlphaMode::Blend => AlphaMode::Blend,
                MaterialAlphaMode::BlendMask => AlphaMode::BlendMask,
            },
            alpha_to_coverage: value.alpha_to_coverage,
            depth_write: value.depth_write,
            depth_test: value.depth_test,
            side: match value.side {
                MaterialSide::Front => Side::Front,
                MaterialSide::Back => Side::Back,
                MaterialSide::Double => Side::Double,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TextureSlotDocument {
    pub asset: Option<AssetId>,
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
    pub channel: u8,
}

impl Default for TextureSlotDocument {
    fn default() -> Self {
        Self {
            asset: None,
            offset: [0.0; 2],
            rotation: 0.0,
            scale: [1.0; 2],
            channel: 0,
        }
    }
}

trait FiniteValue {
    fn all_finite(&self) -> bool;
}
impl FiniteValue for f32 {
    fn all_finite(&self) -> bool {
        self.is_finite()
    }
}
impl<const N: usize> FiniteValue for [f32; N] {
    fn all_finite(&self) -> bool {
        self.iter().all(|v| v.is_finite())
    }
}

// One list defines the portable fields, defaults and both conversion directions.
// Matrices, GPU publication state and feature registry IDs are intentionally absent.
macro_rules! parameters {
    ($name:ident, $uniforms:ident, { $($field:ident : $ty:ty),* $(,)? }) => {
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct $name { $(pub $field: $ty,)* }
        impl Default for $name {
            fn default() -> Self { Self::from_uniforms(&$uniforms::default()) }
        }
        impl $name {
            fn from_uniforms(value: &$uniforms) -> Self {
                Self { $($field: value.$field.into(),)* }
            }
            fn apply(&self, value: &mut $uniforms) {
                $(value.$field = self.$field.into();)*
            }
            fn validate(&self) -> Result<()> {
                $(if !self.$field.all_finite() {
                    return Err(SceneIoError::Invalid(format!("material {} must be finite", stringify!($field))));
                })*
                Ok(())
            }
        }
    };
}

parameters!(UnlitParameters, UnlitUniforms, {
    color: [f32; 4], opacity: f32, alpha_test: f32,
});
parameters!(PhongParameters, PhongUniforms, {
    color: [f32; 4], specular: [f32; 3], opacity: f32, emissive: [f32; 3],
    emissive_intensity: f32, normal_scale: [f32; 2], shininess: f32, alpha_test: f32,
});
parameters!(PhysicalParameters, PhysicalUniforms, {
    color: [f32; 4], emissive: [f32; 3], emissive_intensity: f32,
    roughness: f32, metalness: f32, opacity: f32, alpha_test: f32,
    normal_scale: [f32; 2], ao_map_intensity: f32, ior: f32,
    specular_color: [f32; 3], specular_intensity: f32,
    clearcoat: f32, clearcoat_roughness: f32, clearcoat_normal_scale: [f32; 2],
    sheen_color: [f32; 3], sheen_roughness: f32, iridescence: f32,
    iridescence_ior: f32, iridescence_thickness_min: f32,
    iridescence_thickness_max: f32, anisotropy_vector: [f32; 2],
    transmission: f32, thickness: f32, attenuation_color: [f32; 3],
    attenuation_distance: f32, dispersion: f32,
});

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaterialData<P: Default> {
    pub name: Option<String>,
    pub parameters: P,
    pub settings: MaterialSettingsDocument,
    /// Construction-time texture transform synchronization policy.
    pub auto_sync_texture_to_uniforms: bool,
    /// Slot names are the engine's stable authored names, such as `normal_map`.
    pub textures: BTreeMap<String, TextureSlotDocument>,
    /// Explicit column-major UV matrices for manual synchronization mode. Entries
    /// override the corresponding slot-derived matrix after construction.
    pub texture_matrices: BTreeMap<String, [f32; 9]>,
}

impl<P: Default> Default for MaterialData<P> {
    fn default() -> Self {
        Self {
            name: None,
            parameters: P::default(),
            settings: MaterialSettingsDocument::default(),
            auto_sync_texture_to_uniforms: false,
            textures: BTreeMap::new(),
            texture_matrices: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicalMaterialDocument {
    pub data: MaterialData<PhysicalParameters>,
    /// Known PhysicalFeatures bits, independent of allocated registry slots.
    pub features: u32,
    pub sss_profile: Option<AssetId>,
    /// SSR currently uses an authored 8-bit channel, not an asset registry.
    pub ssr_id: u8,
}

impl Default for PhysicalMaterialDocument {
    fn default() -> Self {
        Self {
            data: MaterialData::default(),
            features: PhysicalFeatures::default().bits(),
            sss_profile: None,
            ssr_id: 0,
        }
    }
}

pub type UnlitMaterialDocument = MaterialData<UnlitParameters>;
pub type PhongMaterialDocument = MaterialData<PhongParameters>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum MaterialDocument {
    Unlit(UnlitMaterialDocument),
    Phong(PhongMaterialDocument),
    Physical(Box<PhysicalMaterialDocument>),
    Custom(Box<CustomMaterialDocument>),
    Gltf {
        uri: String,
        node_index: usize,
        /// A complete authored override, retaining source texture subresources.
        /// Nested glTF overrides are invalid.
        overrides: Option<Box<MaterialDocument>>,
    },
}

impl MaterialDocument {
    #[must_use]
    pub fn unlit(color: [f32; 4]) -> Self {
        let mut data = UnlitMaterialDocument::default();
        data.parameters.color = color;
        Self::Unlit(data)
    }

    #[must_use]
    pub fn physical(color: [f32; 4], roughness: f32, metalness: f32) -> Self {
        let mut data = PhysicalMaterialDocument::default();
        data.data.parameters.color = color;
        data.data.parameters.roughness = roughness;
        data.data.parameters.metalness = metalness;
        Self::Physical(Box::new(data))
    }
}

/// Realized handles plus private source metadata used for safe snapshotting.
#[derive(Debug, Clone, Default)]
pub struct ResolvedAssets {
    pub geometries: BTreeMap<AssetId, GeometryHandle>,
    pub materials: BTreeMap<AssetId, MaterialHandle>,
    pub textures: BTreeMap<AssetId, TextureHandle>,
    pub gaussians: BTreeMap<AssetId, GaussianAssetHandle>,
    pub terrains: BTreeMap<AssetId, myth_resources::TerrainHandle>,
    pub sss_profiles: BTreeMap<AssetId, FeatureId>,
    /// Cached imports are also available to the scene's static glTF import helper.
    pub prefabs: BTreeMap<String, Arc<Prefab>>,
    pub(crate) imported_textures: HashMap<TextureHandle, TextureDocument>,
    pub(crate) geometry_stamps: BTreeMap<AssetId, (u32, u64)>,
    pub(crate) texture_stamps: HashMap<TextureHandle, TextureStamp>,
    pub(crate) pending_geometries: std::collections::BTreeSet<AssetId>,
    pub(crate) pending_textures: std::collections::BTreeSet<AssetId>,
    #[cfg(feature = "3dgs")]
    pub(crate) pending_gaussians: std::collections::BTreeSet<AssetId>,
    pub(crate) image_ids: HashMap<myth_resources::ImageHandle, String>,
    pub(crate) native_geometry_ids: HashMap<GeometryHandle, String>,
    pub(crate) native_texture_ids: HashMap<TextureHandle, String>,
    #[cfg(feature = "3dgs")]
    pub(crate) gaussian_stamps: BTreeMap<AssetId, (u32, u64)>,
    #[cfg(feature = "terrain")]
    pub(crate) terrain_stamps: BTreeMap<AssetId, (u32, u64)>,
}

macro_rules! reverse_id {
    ($method:ident, $field:ident, $handle:ty) => {
        pub fn $method(&self, handle: $handle) -> Option<&AssetId> {
            self.$field
                .iter()
                .find_map(|(id, value)| (*value == handle).then_some(id))
        }
    };
}

impl ResolvedAssets {
    reverse_id!(geometry_id, geometries, GeometryHandle);
    reverse_id!(material_id, materials, MaterialHandle);
    reverse_id!(texture_id, textures, TextureHandle);
    reverse_id!(gaussian_id, gaussians, GaussianAssetHandle);
    reverse_id!(terrain_id, terrains, myth_resources::TerrainHandle);
    reverse_id!(sss_profile_id, sss_profiles, FeatureId);
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

/// Resolves relative local URIs against a document directory. HTTP URLs are passed
/// to the engine loader, which owns network validation and feature availability.
pub fn resolve_asset_uri(base: &Path, uri: &str) -> Result<String> {
    validate_uri(uri)?;
    if uri.starts_with("http://") || uri.starts_with("https://") {
        return Ok(uri.to_owned());
    }
    let path = Path::new(uri);
    Ok(if path.is_absolute() {
        path.to_owned()
    } else {
        base.join(path)
    }
    .to_string_lossy()
    .replace('\\', "/"))
}

fn validate_uri(uri: &str) -> Result<()> {
    if uri.trim().is_empty() || uri.contains('\0') {
        return Err(invalid("asset URI must be nonempty and contain no NUL"));
    }
    Ok(())
}

const UNLIT_SLOTS: &[&str] = &["map"];
const PHONG_SLOTS: &[&str] = &["map", "normal_map", "specular_map", "emissive_map"];
const PHYSICAL_SLOTS: &[&str] = &[
    "map",
    "normal_map",
    "roughness_map",
    "metalness_map",
    "emissive_map",
    "ao_map",
    "specular_map",
    "specular_intensity_map",
    "clearcoat_map",
    "clearcoat_roughness_map",
    "clearcoat_normal_map",
    "sheen_color_map",
    "sheen_roughness_map",
    "iridescence_map",
    "iridescence_thickness_map",
    "anisotropy_map",
    "transmission_map",
    "thickness_map",
];

fn validate_slots(
    slots: &BTreeMap<String, TextureSlotDocument>,
    allowed: &[&str],
    assets: &BTreeMap<AssetId, AssetDocument>,
) -> Result<()> {
    for (name, slot) in slots {
        if !allowed.contains(&name.as_str()) {
            return Err(invalid(format!(
                "unsupported material texture slot '{name}'"
            )));
        }
        if !slot.offset.all_finite() || !slot.rotation.is_finite() || !slot.scale.all_finite() {
            return Err(invalid(format!(
                "texture slot '{name}' has a nonfinite transform"
            )));
        }
        if slot.channel > 1 {
            return Err(SceneIoError::Unsupported(
                "v1 supports texture UV channels 0 and 1".into(),
            ));
        }
        if let Some(id) = &slot.asset {
            let Some(AssetDocument::Texture(texture)) = assets.get(id) else {
                return Err(invalid(format!(
                    "texture slot '{name}' references missing/non-texture asset '{id}'"
                )));
            };
            if texture.view_dimension() != wgpu::TextureViewDimension::D2 {
                return Err(invalid(format!(
                    "material texture slot '{name}' requires a 2D texture; '{id}' has {:?} view",
                    texture.view_dimension()
                )));
            }
        }
    }
    Ok(())
}

fn validate_material(
    value: &MaterialDocument,
    assets: &BTreeMap<AssetId, AssetDocument>,
) -> Result<()> {
    match value {
        MaterialDocument::Unlit(data) => {
            data.parameters.validate()?;
            validate_material_matrices(data, UNLIT_SLOTS)?;
            validate_slots(&data.textures, UNLIT_SLOTS, assets)
        }
        MaterialDocument::Phong(data) => {
            data.parameters.validate()?;
            validate_material_matrices(data, PHONG_SLOTS)?;
            validate_slots(&data.textures, PHONG_SLOTS, assets)
        }
        MaterialDocument::Physical(data) => {
            data.data.parameters.validate()?;
            validate_material_matrices(&data.data, PHYSICAL_SLOTS)?;
            PhysicalFeatures::from_bits(data.features)
                .ok_or_else(|| invalid("unknown physical material feature bits"))?;
            if let Some(id) = &data.sss_profile
                && !matches!(assets.get(id), Some(AssetDocument::SssProfile(_)))
            {
                return Err(invalid(format!("missing or wrong-kind SSS profile '{id}'")));
            }
            validate_slots(&data.data.textures, PHYSICAL_SLOTS, assets)
        }
        MaterialDocument::Custom(data) => {
            data.validate()?;
            for id in &data.texture_assets {
                if !matches!(assets.get(id), Some(AssetDocument::Texture(_))) {
                    return Err(invalid(format!(
                        "missing or wrong-kind custom material texture '{id}'"
                    )));
                }
            }
            Ok(())
        }
        MaterialDocument::Gltf { uri, overrides, .. } => {
            validate_uri(uri)?;
            if let Some(value) = overrides {
                if matches!(value.as_ref(), MaterialDocument::Gltf { .. }) {
                    return Err(invalid("nested glTF material overrides are invalid"));
                }
                validate_material(value, assets)?;
            }
            Ok(())
        }
    }
}

fn validate_material_matrices<P: Default>(data: &MaterialData<P>, allowed: &[&str]) -> Result<()> {
    if data.auto_sync_texture_to_uniforms && !data.texture_matrices.is_empty() {
        return Err(invalid(
            "explicit UV matrices require manual texture synchronization",
        ));
    }
    for (slot, matrix) in &data.texture_matrices {
        if !allowed.contains(&slot.as_str()) || !matrix.all_finite() {
            return Err(invalid(format!(
                "invalid or nonfinite UV matrix for texture slot '{slot}'"
            )));
        }
    }
    Ok(())
}

/// Validates types, ranges and references before any loading or allocations.
pub fn validate_assets(assets: &BTreeMap<AssetId, AssetDocument>) -> Result<()> {
    let mut image_sources = BTreeMap::new();
    let mut geometry_sources = BTreeMap::new();
    let mut texture_sources = BTreeMap::new();
    if assets
        .values()
        .filter(|asset| matches!(asset, AssetDocument::SssProfile(_)))
        .count()
        > 255
    {
        return Err(invalid("a scene can reference at most 255 SSS profiles"));
    }
    for (id, asset) in assets {
        if id.trim().is_empty() {
            return Err(invalid("asset IDs must be nonempty"));
        }
        if !cfg!(feature = "gltf")
            && matches!(
                asset,
                AssetDocument::Geometry(GeometryDocument::GltfPrimitive { .. })
                    | AssetDocument::Texture(TextureDocument::Gltf { .. })
                    | AssetDocument::Material(MaterialDocument::Gltf { .. })
            )
        {
            return Err(SceneIoError::Unsupported(
                "glTF assets require the 'gltf' feature".into(),
            ));
        }
        if !cfg!(feature = "3dgs") && matches!(asset, AssetDocument::Gaussian(_)) {
            return Err(SceneIoError::Unsupported(
                "Gaussian assets require the '3dgs' feature".into(),
            ));
        }
        if !cfg!(feature = "terrain") && matches!(asset, AssetDocument::Terrain(_)) {
            return Err(SceneIoError::Unsupported(
                "terrain assets require the 'terrain' feature".into(),
            ));
        }
        if let AssetDocument::Texture(TextureDocument::Gltf { slot, .. }) = asset
            && !PHYSICAL_SLOTS.contains(&slot.as_str())
        {
            return Err(invalid(format!(
                "unknown glTF material texture slot '{slot}'"
            )));
        }
        match asset {
            AssetDocument::Texture(TextureDocument::Native {
                uri,
                image_id,
                texture_id,
                settings,
            }) => {
                validate_uri(uri)?;
                crate::document::validate_id(image_id)?;
                crate::document::validate_id(texture_id)?;
                if image_sources
                    .insert(image_id, uri)
                    .is_some_and(|previous| previous != uri)
                {
                    return Err(invalid(
                        "one native image identity refers to different files",
                    ));
                }
                if texture_sources
                    .insert(texture_id, (image_id, settings))
                    .is_some_and(|previous| previous != (image_id, settings))
                {
                    return Err(invalid(
                        "one native texture identity has conflicting image/view settings",
                    ));
                }
                settings
                    .validate()
                    .map_err(|error| invalid(error.to_string()))?;
            }
            AssetDocument::Geometry(GeometryDocument::Native { uri, geometry_id }) => {
                validate_uri(uri)?;
                crate::document::validate_id(geometry_id)?;
                if geometry_sources
                    .insert(geometry_id, uri)
                    .is_some_and(|previous| previous != uri)
                {
                    return Err(invalid(
                        "one native geometry identity refers to different files",
                    ));
                }
            }
            AssetDocument::Texture(
                TextureDocument::Image { uri, .. }
                | TextureDocument::Hdr { uri }
                | TextureDocument::Lut { uri }
                | TextureDocument::Gltf { uri, .. },
            )
            | AssetDocument::Geometry(GeometryDocument::GltfPrimitive { uri, .. })
            | AssetDocument::Gaussian(
                GaussianSourceDocument::Ply { uri }
                | GaussianSourceDocument::Mgs { uri }
                | GaussianSourceDocument::Native { uri },
            ) => validate_uri(uri)?,
            AssetDocument::Texture(TextureDocument::Checkerboard { size, squares }) => {
                if *size == 0 || *size > 8192 || *squares == 0 || *squares > *size {
                    return Err(invalid(
                        "checkerboard requires 1 <= squares <= size <= 8192",
                    ));
                }
            }
            AssetDocument::Geometry(GeometryDocument::Box { size }) => {
                if !size.iter().all(|v| v.is_finite() && *v > 0.0) {
                    return Err(invalid("box dimensions must be positive and finite"));
                }
            }
            AssetDocument::Geometry(GeometryDocument::Plane { size }) => {
                if !size.iter().all(|v| v.is_finite() && *v > 0.0) {
                    return Err(invalid("plane dimensions must be positive and finite"));
                }
            }
            AssetDocument::Geometry(GeometryDocument::Sphere {
                radius,
                width_segments,
                height_segments,
            }) => {
                if !radius.is_finite()
                    || *radius <= 0.0
                    || !(3..=2048).contains(width_segments)
                    || !(2..=2048).contains(height_segments)
                    || u64::from(*width_segments + 1) * u64::from(*height_segments + 1) > 1_000_000
                {
                    return Err(invalid("invalid sphere radius or segment budget"));
                }
            }
            AssetDocument::Terrain(source) => {
                validate_uri(&source.uri)?;
                source.validate()?;
            }
            AssetDocument::Material(material) => validate_material(material, assets)?,
            AssetDocument::SssProfile(profile) => profile.validate()?,
        }
    }
    Ok(())
}

fn clone_material(material: &Material) -> Result<Material> {
    let data = match &material.data {
        MaterialType::Unlit(value) => MaterialType::Unlit(value.clone()),
        MaterialType::Phong(value) => MaterialType::Phong(value.clone()),
        MaterialType::Physical(value) => MaterialType::Physical(value.clone()),
        MaterialType::Custom(_) => {
            return Err(SceneIoError::Unsupported(
                "custom shader materials require an explicit scene codec".into(),
            ));
        }
    };
    let mut result = Material::new(data);
    result.name.clone_from(&material.name);
    Ok(result)
}

macro_rules! visit_unlit_slots {
    ($callback:ident, $($args:tt)*) => { $callback!($($args)*; map => configure_map => map_transform); };
}
macro_rules! visit_phong_slots {
    ($callback:ident, $($args:tt)*) => {
        $callback!($($args)*; map => configure_map => map_transform, normal_map => configure_normal_map => normal_map_transform,
            specular_map => configure_specular_map => specular_map_transform, emissive_map => configure_emissive_map => emissive_map_transform);
    };
}
macro_rules! visit_physical_slots {
    ($callback:ident, $($args:tt)*) => {
        $callback!($($args)*; map => configure_map => map_transform, normal_map => configure_normal_map => normal_map_transform,
            roughness_map => configure_roughness_map => roughness_map_transform, metalness_map => configure_metalness_map => metalness_map_transform,
            emissive_map => configure_emissive_map => emissive_map_transform, ao_map => configure_ao_map => ao_map_transform,
            specular_map => configure_specular_map => specular_map_transform, specular_intensity_map => configure_specular_intensity_map => specular_intensity_map_transform,
            clearcoat_map => configure_clearcoat_map => clearcoat_map_transform, clearcoat_roughness_map => configure_clearcoat_roughness_map => clearcoat_roughness_map_transform,
            clearcoat_normal_map => configure_clearcoat_normal_map => clearcoat_normal_map_transform, sheen_color_map => configure_sheen_color_map => sheen_color_map_transform,
            sheen_roughness_map => configure_sheen_roughness_map => sheen_roughness_map_transform, iridescence_map => configure_iridescence_map => iridescence_map_transform,
            iridescence_thickness_map => configure_iridescence_thickness_map => iridescence_thickness_map_transform,
            anisotropy_map => configure_anisotropy_map => anisotropy_map_transform, transmission_map => configure_transmission_map => transmission_map_transform,
            thickness_map => configure_thickness_map => thickness_map_transform);
    };
}
macro_rules! collect_slots {
    ($material:ident, $result:ident; $($slot:ident => $configure:ident => $matrix:ident),* $(,)?) => {
        $($material.$configure(|slot| { $result.insert(stringify!($slot).to_owned(), slot.clone()); });)*
    };
}

/// Reads texture slots from a coherent detached material snapshot. The engine's
/// existing slot accessors accept mutable closures, so these operate on a clone.
fn material_slots(material: &Material) -> Result<BTreeMap<String, TextureSlot>> {
    let material = clone_material(material)?;
    let mut result = BTreeMap::new();
    match &material.data {
        MaterialType::Unlit(value) => {
            visit_unlit_slots!(collect_slots, value, result);
        }
        MaterialType::Phong(value) => {
            visit_phong_slots!(collect_slots, value, result);
        }
        MaterialType::Physical(value) => {
            visit_physical_slots!(collect_slots, value, result);
        }
        MaterialType::Custom(_) => unreachable!("clone_material rejects custom materials"),
    }
    Ok(result)
}

fn resolve_slot(slot: &TextureSlotDocument, resolved: &ResolvedAssets) -> Result<TextureSlot> {
    let texture = slot
        .asset
        .as_ref()
        .map(|id| {
            resolved
                .textures
                .get(id)
                .copied()
                .ok_or_else(|| invalid(format!("unresolved texture asset '{id}'")))
        })
        .transpose()?;
    Ok(TextureSlot {
        texture,
        transform: TextureTransform {
            offset: Vec2::from(slot.offset),
            rotation: slot.rotation,
            scale: Vec2::from(slot.scale),
        },
        channel: slot.channel,
    })
}

macro_rules! apply_slots {
    ($material:ident, $data:expr, $resolved:ident; $($slot:ident => $configure:ident => $matrix:ident),* $(,)?) => {
        $(if let Some(slot) = $data.get(stringify!($slot)) {
            let runtime = resolve_slot(slot, $resolved)?;
            $material.$configure(|value| *value = runtime);
        })*
    };
}

fn uv_matrix_array(matrix: myth_resources::Mat3Uniform) -> [f32; 9] {
    [
        matrix.col0.x,
        matrix.col0.y,
        matrix.col0.z,
        matrix.col1.x,
        matrix.col1.y,
        matrix.col1.z,
        matrix.col2.x,
        matrix.col2.y,
        matrix.col2.z,
    ]
}

macro_rules! collect_matrices {
    ($material:ident, $result:ident; $($slot:ident => $configure:ident => $matrix:ident),* $(,)?) => {
        let uniforms = $material.uniforms();
        $($result.insert(stringify!($slot).to_owned(), uv_matrix_array(uniforms.$matrix));)*
    };
}

macro_rules! apply_matrices {
    ($material:ident, $data:expr; $($slot:ident => $configure:ident => $matrix:ident),* $(,)?) => {
        let mut uniforms = $material.uniforms_mut();
        $(if let Some(matrix) = $data.get(stringify!($slot)) {
            uniforms.$matrix = myth_resources::Mat3Uniform::from_cols_array(matrix);
        })*
        drop(uniforms);
    };
}

fn material_matrices(material: &Material) -> BTreeMap<String, [f32; 9]> {
    let mut result = BTreeMap::new();
    match &material.data {
        MaterialType::Unlit(value) => {
            visit_unlit_slots!(collect_matrices, value, result);
        }
        MaterialType::Phong(value) => {
            visit_phong_slots!(collect_matrices, value, result);
        }
        MaterialType::Physical(value) => {
            visit_physical_slots!(collect_matrices, value, result);
        }
        MaterialType::Custom(_) => {}
    }
    result
}

fn build_material(
    doc: &MaterialDocument,
    resolved: &ResolvedAssets,
    codecs: &MaterialCodecRegistry,
) -> Result<Material> {
    match doc {
        MaterialDocument::Unlit(data) => {
            let mut value = UnlitMaterial::new(Vec4::ONE);
            data.parameters.apply(&mut value.uniforms_mut());
            *value.settings_mut() = (&data.settings).into();
            visit_unlit_slots!(apply_slots, value, &data.textures, resolved);
            value.flush_texture_transforms();
            visit_unlit_slots!(apply_matrices, value, &data.texture_matrices);
            value.set_auto_sync_texture_to_uniforms(data.auto_sync_texture_to_uniforms);
            let mut result = Material::new(MaterialType::Unlit(value));
            result.name = data.name.clone().map(Into::into);
            Ok(result)
        }
        MaterialDocument::Phong(data) => {
            let mut value = PhongMaterial::new(Vec4::ONE);
            data.parameters.apply(&mut value.uniforms_mut());
            *value.settings_mut() = (&data.settings).into();
            visit_phong_slots!(apply_slots, value, &data.textures, resolved);
            value.flush_texture_transforms();
            visit_phong_slots!(apply_matrices, value, &data.texture_matrices);
            value.set_auto_sync_texture_to_uniforms(data.auto_sync_texture_to_uniforms);
            let mut result = Material::new(MaterialType::Phong(value));
            result.name = data.name.clone().map(Into::into);
            Ok(result)
        }
        MaterialDocument::Physical(doc) => {
            let data = &doc.data;
            let mut value = PhysicalMaterial::new(Vec4::ONE);
            data.parameters.apply(&mut value.uniforms_mut());
            {
                let mut uniforms = value.uniforms_mut();
                uniforms.sss_id = doc
                    .sss_profile
                    .as_ref()
                    .map(|id| {
                        resolved
                            .sss_profiles
                            .get(id)
                            .copied()
                            .ok_or_else(|| invalid(format!("unresolved SSS profile '{id}'")))
                    })
                    .transpose()?
                    .map_or(0, FeatureId::to_u32);
                uniforms.ssr_id = u32::from(doc.ssr_id);
            }
            *value.settings_mut() = (&data.settings).into();
            value.disable_feature(PhysicalFeatures::all());
            value.enable_feature(
                PhysicalFeatures::from_bits(doc.features)
                    .ok_or_else(|| invalid("unknown physical material feature bits"))?,
            );
            visit_physical_slots!(apply_slots, value, &data.textures, resolved);
            value.flush_texture_transforms();
            visit_physical_slots!(apply_matrices, value, &data.texture_matrices);
            value.set_auto_sync_texture_to_uniforms(data.auto_sync_texture_to_uniforms);
            let mut result = Material::new(MaterialType::Physical(value));
            result.name = data.name.clone().map(Into::into);
            Ok(result)
        }
        MaterialDocument::Gltf { .. } => {
            Err(invalid("glTF material must be resolved through its source"))
        }
        MaterialDocument::Custom(document) => codecs.restore(document, &mut |id| {
            resolved
                .textures
                .get(id)
                .copied()
                .ok_or_else(|| invalid(format!("unresolved custom material texture '{id}'")))
        }),
    }
}

/// Validates prefab node references. Retained for compatibility with the first
/// scene format; animation, skinning and morph content now has document codecs.
pub fn validate_static_prefab(prefab: &Prefab) -> Result<()> {
    if prefab.nodes.iter().any(|node| {
        node.children_indices
            .iter()
            .any(|&child| child >= prefab.nodes.len())
    }) {
        return Err(invalid(
            "glTF prefab contains an invalid child node reference",
        ));
    }
    Ok(())
}

/// Loads glTF/GLB, including decoded image dependencies and animated content.
#[cfg_attr(not(feature = "gltf"), allow(clippy::unused_async))]
pub async fn load_static_gltf(uri: &str, base: &Path, server: &AssetServer) -> Result<Arc<Prefab>> {
    #[cfg(feature = "gltf")]
    {
        let source = resolve_asset_uri(base, uri)?;
        let prefab = myth_assets::GltfLoader::load_async(source, server.clone())
            .await
            .map_err(|error| SceneIoError::Asset(format!("glTF '{uri}': {error}")))?;
        validate_static_prefab(&prefab)?;
        for node in &prefab.nodes {
            if let Some(mesh) = &node.mesh {
                server.geometries.get(mesh.geometry).ok_or_else(|| {
                    SceneIoError::Asset(format!("glTF '{uri}' has missing geometry"))
                })?;
                let material = server.materials.get(mesh.material).ok_or_else(|| {
                    SceneIoError::Asset(format!("glTF '{uri}' has missing material"))
                })?;
                for slot in material_slots(&material)?.values() {
                    if let Some(handle) = slot.texture {
                        texture_stamp(server, handle)?;
                    }
                }
            }
        }
        Ok(prefab)
    }
    #[cfg(not(feature = "gltf"))]
    {
        let _ = (uri, base, server);
        Err(SceneIoError::Unsupported(
            "glTF assets require the 'gltf' feature".into(),
        ))
    }
}

fn prefab_mesh<'a>(
    prefab: &'a Prefab,
    uri: &str,
    node_index: usize,
) -> Result<&'a myth_resources::Mesh> {
    prefab
        .nodes
        .get(node_index)
        .and_then(|node| node.mesh.as_ref())
        .ok_or_else(|| {
            SceneIoError::Asset(format!("glTF '{uri}' prefab node {node_index} has no mesh"))
        })
}

pub(crate) type TextureStamp = ((u32, u64), (u32, u64));
pub(crate) fn texture_stamp(server: &AssetServer, handle: TextureHandle) -> Result<TextureStamp> {
    let (texture, version, identity) = server
        .textures
        .get_entry_with_identity(handle)
        .ok_or_else(|| SceneIoError::Asset("texture is unavailable".into()))?;
    let image_stamp = server
        .images
        .get_version_and_identity(texture.image)
        .ok_or_else(|| SceneIoError::Asset("texture image dependency is not loaded".into()))?;
    Ok(((version, identity), image_stamp))
}

fn source_gltf_uris(
    assets: &BTreeMap<AssetId, AssetDocument>,
) -> std::collections::BTreeSet<String> {
    assets
        .values()
        .filter_map(|asset| match asset {
            AssetDocument::Texture(TextureDocument::Gltf { uri, .. })
            | AssetDocument::Geometry(GeometryDocument::GltfPrimitive { uri, .. })
            | AssetDocument::Material(MaterialDocument::Gltf { uri, .. }) => Some(uri.clone()),
            _ => None,
        })
        .collect()
}

/// Resolves one document's resources, retaining logical sharing across references.
/// Success means all ordinary dependencies are ready; MGS adaptive pages retain
/// their normal runtime streaming behavior.
pub async fn resolve_assets(
    assets: &BTreeMap<AssetId, AssetDocument>,
    base: &Path,
    server: &AssetServer,
) -> Result<ResolvedAssets> {
    resolve_assets_with_codecs(assets, base, server, &MaterialCodecRegistry::default()).await
}

/// Resolves resources using explicit application material codecs.
pub async fn resolve_assets_with_codecs(
    assets: &BTreeMap<AssetId, AssetDocument>,
    base: &Path,
    server: &AssetServer,
    codecs: &MaterialCodecRegistry,
) -> Result<ResolvedAssets> {
    validate_assets(assets)?;
    for asset in assets.values() {
        if let AssetDocument::Material(material) = asset {
            match material {
                MaterialDocument::Custom(document) => codecs.validate_document(document)?,
                MaterialDocument::Gltf {
                    overrides: Some(overrides),
                    ..
                } => {
                    if let MaterialDocument::Custom(document) = overrides.as_ref() {
                        codecs.validate_document(document)?;
                    }
                }
                _ => {}
            }
        }
    }
    let mut resolved = ResolvedAssets::default();
    for (id, asset) in assets {
        if let AssetDocument::SssProfile(profile) = asset {
            let feature = server
                .sss_registry
                .write()
                .add(&profile.to_runtime()?)
                .ok_or_else(|| SceneIoError::Asset("SSS profile registry is full".into()))?;
            resolved.sss_profiles.insert(id.clone(), feature);
        }
    }
    for uri in source_gltf_uris(assets) {
        let prefab = load_static_gltf(&uri, base, server).await?;
        for (node_index, node) in prefab.nodes.iter().enumerate() {
            if let Some(mesh) = &node.mesh {
                let material = server.materials.get(mesh.material).ok_or_else(|| {
                    SceneIoError::Asset("imported material is unavailable".into())
                })?;
                for (slot, value) in material_slots(&material)? {
                    if let Some(handle) = value.texture {
                        resolved.imported_textures.entry(handle).or_insert_with(|| {
                            TextureDocument::Gltf {
                                uri: uri.clone(),
                                node_index,
                                slot,
                            }
                        });
                        resolved
                            .texture_stamps
                            .insert(handle, texture_stamp(server, handle)?);
                    }
                }
            }
        }
        resolved.prefabs.insert(uri, prefab);
    }

    let mut native_images = HashMap::new();
    let mut native_geometries = HashMap::new();
    let mut native_textures = HashMap::new();
    // Textures first; material references can then resolve without recursion.
    for (id, asset) in assets {
        if let AssetDocument::Texture(texture) = asset {
            let handle = match texture {
                TextureDocument::Native {
                    uri,
                    image_id,
                    texture_id,
                    settings,
                } => {
                    if let Some(handle) = native_textures.get(texture_id) {
                        resolved.textures.insert(id.clone(), *handle);
                        continue;
                    }
                    let source = resolve_asset_uri(base, uri)?;
                    let image = if let Some(handle) = native_images.get(image_id) {
                        *handle
                    } else {
                        let bytes = read_native_source(
                            &source,
                            myth_assets::native_image::MAX_NATIVE_IMAGE_BYTES,
                        )
                        .await?;
                        let image =
                            myth_assets::native_image::decode_image(&bytes).map_err(|error| {
                                SceneIoError::Asset(format!("image '{id}': {error}"))
                            })?;
                        let handle = server.images.add(image);
                        native_images.insert(image_id.clone(), handle);
                        resolved.image_ids.insert(handle, image_id.clone());
                        handle
                    };
                    let data = server
                        .images
                        .get(image)
                        .ok_or_else(|| invalid("native image unavailable"))?;
                    settings
                        .validate_image(&data)
                        .map_err(|error| invalid(error.to_string()))?;
                    let handle = server.textures.add(
                        settings
                            .create_texture(image)
                            .map_err(|error| invalid(error.to_string()))?,
                    );
                    native_textures.insert(texture_id.clone(), handle);
                    resolved
                        .native_texture_ids
                        .insert(handle, texture_id.clone());
                    handle
                }
                TextureDocument::Image {
                    uri,
                    color_space,
                    mipmaps,
                } => server
                    .load_texture_async(
                        resolve_asset_uri(base, uri)?,
                        (*color_space).into(),
                        *mipmaps,
                    )
                    .await
                    .map_err(|error| SceneIoError::Asset(format!("texture '{id}': {error}")))?,
                TextureDocument::Hdr { uri } => server
                    .load_hdr_texture_async(resolve_asset_uri(base, uri)?)
                    .await
                    .map_err(|error| SceneIoError::Asset(format!("HDR texture '{id}': {error}")))?,
                TextureDocument::Lut { uri } => server
                    .load_lut_texture_async(resolve_asset_uri(base, uri)?)
                    .await
                    .map_err(|error| SceneIoError::Asset(format!("LUT texture '{id}': {error}")))?,
                TextureDocument::Checkerboard { size, squares } => {
                    server.checkerboard(*size, *squares)
                }
                TextureDocument::Gltf {
                    uri,
                    node_index,
                    slot,
                } => {
                    let prefab = &resolved.prefabs[uri];
                    let mesh = prefab_mesh(prefab, uri, *node_index)?;
                    let material = server.materials.get(mesh.material).ok_or_else(|| {
                        SceneIoError::Asset(format!("material for texture '{id}' is unavailable"))
                    })?;
                    material_slots(&material)?
                        .get(slot)
                        .and_then(|value| value.texture)
                        .ok_or_else(|| {
                            SceneIoError::Asset(format!(
                                "glTF texture '{id}' slot '{slot}' has no texture"
                            ))
                        })?
                }
            };
            resolved
                .texture_stamps
                .insert(handle, texture_stamp(server, handle)?);
            resolved.textures.insert(id.clone(), handle);
        }
    }

    for (id, asset) in assets {
        match asset {
            AssetDocument::Geometry(geometry) => {
                let handle = match geometry {
                    GeometryDocument::Native { uri, geometry_id } => {
                        if let Some(handle) = native_geometries.get(geometry_id) {
                            resolved.geometries.insert(id.clone(), *handle);
                            let stamp = server
                                .geometries
                                .get_version_and_identity(*handle)
                                .ok_or_else(|| invalid("native geometry unavailable"))?;
                            resolved.geometry_stamps.insert(id.clone(), stamp);
                            continue;
                        }
                        let source = resolve_asset_uri(base, uri)?;
                        let bytes = read_native_source(
                            &source,
                            myth_assets::native_geometry::MAX_NATIVE_GEOMETRY_BYTES,
                        )
                        .await?;
                        let geometry = myth_assets::native_geometry::decode_geometry(&bytes)
                            .map_err(|error| {
                                SceneIoError::Asset(format!("geometry '{id}': {error}"))
                            })?;
                        let handle = server.geometries.add(geometry);
                        native_geometries.insert(geometry_id.clone(), handle);
                        resolved
                            .native_geometry_ids
                            .insert(handle, geometry_id.clone());
                        handle
                    }
                    GeometryDocument::Box { size } => server
                        .geometries
                        .add(Geometry::new_box(size[0], size[1], size[2])),
                    GeometryDocument::Plane { size } => {
                        server.geometries.add(Geometry::new_plane(size[0], size[1]))
                    }
                    GeometryDocument::Sphere {
                        radius,
                        width_segments,
                        height_segments,
                    } => server
                        .geometries
                        .add(myth_resources::primitives::create_sphere(
                            &myth_resources::primitives::SphereOptions {
                                radius: *radius,
                                width_segments: *width_segments,
                                height_segments: *height_segments,
                            },
                        )),
                    GeometryDocument::GltfPrimitive { uri, node_index } => {
                        prefab_mesh(&resolved.prefabs[uri], uri, *node_index)?.geometry
                    }
                };
                let stamp = server
                    .geometries
                    .get_version_and_identity(handle)
                    .ok_or_else(|| {
                        SceneIoError::Asset(format!("geometry '{id}' is unavailable"))
                    })?;
                resolved.geometry_stamps.insert(id.clone(), stamp);
                resolved.geometries.insert(id.clone(), handle);
            }
            AssetDocument::Material(material) => {
                let runtime = match material {
                    MaterialDocument::Gltf {
                        uri,
                        node_index,
                        overrides,
                    } => {
                        let mesh = prefab_mesh(&resolved.prefabs[uri], uri, *node_index)?;
                        let source = server.materials.get(mesh.material).ok_or_else(|| {
                            SceneIoError::Asset(format!("material '{id}' is unavailable"))
                        })?;
                        if let Some(override_doc) = overrides {
                            build_material(override_doc, &resolved, codecs)?
                        } else {
                            clone_material(&source)?
                        }
                    }
                    _ => build_material(material, &resolved, codecs)?,
                };
                // Reject unavailable registry/custom state before returning success.
                validate_runtime_material(&runtime)?;
                resolved
                    .materials
                    .insert(id.clone(), server.materials.add(runtime));
            }
            AssetDocument::Gaussian(gaussian) => {
                #[cfg(feature = "3dgs")]
                {
                    let handle = match gaussian {
                        GaussianSourceDocument::Native { uri } => {
                            let bytes = read_native_source(
                                &resolve_asset_uri(base, uri)?,
                                myth_assets::native_gaussian::MAX_NATIVE_GAUSSIAN_BYTES,
                            )
                            .await?;
                            let asset = myth_assets::native_gaussian::decode_gaussian(&bytes)
                                .map_err(|error| {
                                    SceneIoError::Asset(format!("Gaussian '{id}': {error}"))
                                })?;
                            Ok(server.gaussian_assets.add(asset))
                        }
                        GaussianSourceDocument::Ply { uri } => {
                            server
                                .load_gaussian_ply_async(resolve_asset_uri(base, uri)?)
                                .await
                        }
                        GaussianSourceDocument::Mgs { uri } => {
                            server
                                .load_myth_gaussian_stream_async(resolve_asset_uri(base, uri)?)
                                .await
                        }
                    }
                    .map_err(|error| SceneIoError::Asset(format!("Gaussian '{id}': {error}")))?;
                    let stamp = server
                        .gaussian_assets
                        .get_version_and_identity(handle)
                        .ok_or_else(|| {
                            SceneIoError::Asset(format!("Gaussian '{id}' is unavailable"))
                        })?;
                    resolved.gaussian_stamps.insert(id.clone(), stamp);
                    resolved.gaussians.insert(id.clone(), handle);
                }
                #[cfg(not(feature = "3dgs"))]
                {
                    let _ = gaussian;
                    return Err(SceneIoError::Unsupported(
                        "Gaussian assets require the '3dgs' feature".into(),
                    ));
                }
            }
            AssetDocument::Terrain(source) => {
                #[cfg(feature = "terrain")]
                {
                    let handle = server
                        .load_terrain_async(resolve_asset_uri(base, &source.uri)?)
                        .await
                        .map_err(|error| SceneIoError::Asset(error.to_string()))?;
                    let (asset, version, identity) = server
                        .terrains
                        .get_entry_with_identity(handle)
                        .ok_or_else(|| invalid("terrain metadata is unavailable after loading"))?;
                    if asset.root.revision_id != source.expected_revision {
                        return Err(invalid(format!(
                            "terrain '{id}' revision differs from its persisted source reference"
                        )));
                    }
                    resolved
                        .terrain_stamps
                        .insert(id.clone(), (version, identity));
                    resolved.terrains.insert(id.clone(), handle);
                }
                #[cfg(not(feature = "terrain"))]
                {
                    let _ = source;
                    return Err(SceneIoError::Unsupported(
                        "terrain assets require the 'terrain' feature".into(),
                    ));
                }
            }
            AssetDocument::Texture(_) | AssetDocument::SssProfile(_) => {}
        }
    }
    Ok(resolved)
}

async fn read_native_source(source: &String, limit: u64) -> Result<Vec<u8>> {
    use myth_assets::{AssetReaderVariant, AssetSource};
    let filename = source
        .filename()
        .ok_or_else(|| invalid("native resource URI has no filename"))?;
    let reader =
        AssetReaderVariant::new(source).map_err(|error| SceneIoError::Asset(error.to_string()))?;
    reader
        .read_bytes_limited(&filename, limit)
        .await
        .map_err(|error| SceneIoError::Asset(error.to_string()))
}

fn validate_runtime_material(material: &Material) -> Result<()> {
    if material_matrices(material)
        .values()
        .any(|matrix| !matrix.all_finite())
    {
        return Err(invalid("material contains a nonfinite UV matrix"));
    }
    if let Some(physical) = material.as_physical() {
        let uniforms = physical.uniforms();
        if uniforms.sss_id > 255 || uniforms.ssr_id > 255 {
            return Err(invalid(
                "physical material feature IDs must be within 0..=255",
            ));
        }
    }
    Ok(())
}

pub(crate) fn source_texture_id(source: &TextureDocument) -> Result<AssetId> {
    let bytes = serde_json::to_vec(source).map_err(|error| invalid(error.to_string()))?;
    Ok(format!(
        "imported-texture-{}",
        uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_URL, &bytes)
    ))
}

fn snapshot_slot(
    slot: &TextureSlot,
    resolved: &ResolvedAssets,
    generated: &mut BTreeMap<AssetId, AssetDocument>,
) -> Result<TextureSlotDocument> {
    let asset = match slot.texture {
        None => None,
        Some(handle) => {
            if let Some(id) = resolved.texture_id(handle) {
                Some(id.clone())
            } else if let Some(source) = resolved.imported_textures.get(&handle) {
                let id = source_texture_id(source)?;
                generated.insert(id.clone(), AssetDocument::Texture(source.clone()));
                Some(id)
            } else {
                return Err(SceneIoError::Unsupported(
                    "material references a texture without a registered portable source".into(),
                ));
            }
        }
    };
    Ok(TextureSlotDocument {
        asset,
        offset: slot.transform.offset.to_array(),
        rotation: slot.transform.rotation,
        scale: slot.transform.scale.to_array(),
        channel: slot.channel,
    })
}

pub(crate) fn snapshot_material(
    material: &Material,
    resolved: &ResolvedAssets,
    generated: &mut BTreeMap<AssetId, AssetDocument>,
    server: &AssetServer,
    codecs: &MaterialCodecRegistry,
) -> Result<MaterialDocument> {
    if matches!(material.data, MaterialType::Custom(_)) {
        return codecs
            .capture(material, &mut |handle| {
                snapshot_slot(&TextureSlot::new(handle), resolved, generated)?
                    .asset
                    .ok_or_else(|| invalid("custom material texture lost its asset identity"))
            })
            .map(|document| MaterialDocument::Custom(Box::new(document)));
    }
    let material = clone_material(material)?;
    validate_runtime_material(&material)?;
    let mut textures = BTreeMap::new();
    let mut texture_matrices = material_matrices(&material);
    for (name, slot) in material_slots(&material)? {
        if material.auto_sync_texture_to_uniforms()
            || texture_matrices.get(&name) == Some(&uv_matrix_array(slot.compute_matrix()))
        {
            texture_matrices.remove(&name);
        }
        // Empty default slots add no authoring information, including before and
        // after automatic GPU texture-transform synchronization.
        let slot_doc = snapshot_slot(&slot, resolved, generated)?;
        if slot_doc != TextureSlotDocument::default() {
            textures.insert(name, slot_doc);
        }
    }
    let settings = MaterialSettingsDocument::from(material.settings());
    let auto_sync_texture_to_uniforms = material.auto_sync_texture_to_uniforms();
    let name = material.name.as_ref().map(ToString::to_string);
    Ok(match &material.data {
        MaterialType::Unlit(value) => MaterialDocument::Unlit(MaterialData {
            name,
            parameters: UnlitParameters::from_uniforms(&value.uniforms()),
            settings,
            auto_sync_texture_to_uniforms,
            textures,
            texture_matrices,
        }),
        MaterialType::Phong(value) => MaterialDocument::Phong(MaterialData {
            name,
            parameters: PhongParameters::from_uniforms(&value.uniforms()),
            settings,
            auto_sync_texture_to_uniforms,
            textures,
            texture_matrices,
        }),
        MaterialType::Physical(value) => {
            MaterialDocument::Physical(Box::new(PhysicalMaterialDocument {
                data: MaterialData {
                    name,
                    parameters: PhysicalParameters::from_uniforms(&value.uniforms()),
                    settings,
                    auto_sync_texture_to_uniforms,
                    textures,
                    texture_matrices,
                },
                features: value.features().bits(),
                sss_profile: snapshot_sss_profile(
                    value.uniforms().sss_id,
                    resolved,
                    generated,
                    server,
                )?,
                ssr_id: u8::try_from(value.uniforms().ssr_id)
                    .map_err(|_| invalid("SSR channel exceeds 255"))?,
            }))
        }
        MaterialType::Custom(_) => unreachable!("clone_material rejects custom materials"),
    })
}

fn snapshot_sss_profile(
    raw_id: u32,
    resolved: &ResolvedAssets,
    generated: &mut BTreeMap<AssetId, AssetDocument>,
    server: &AssetServer,
) -> Result<Option<AssetId>> {
    if raw_id == 0 {
        return Ok(None);
    }
    if raw_id > 255 {
        return Err(invalid("SSS profile ID exceeds 255"));
    }
    let feature = FeatureId::from_u32(raw_id).expect("validated nonzero feature ID");
    let profile = server
        .sss_registry
        .read()
        .get(feature)
        .ok_or_else(|| SceneIoError::Asset(format!("SSS profile {raw_id} is not allocated")))?;
    let id = resolved.sss_profile_id(feature).cloned().ok_or_else(|| {
        SceneIoError::Unsupported(format!(
            "SSS profile {raw_id} has no registered logical asset/source description"
        ))
    })?;
    generated.insert(
        id.clone(),
        AssetDocument::SssProfile(SssProfileDocument::from_runtime(profile)?),
    );
    Ok(Some(id))
}

/// Refreshes authored material edits and retains source metadata. Raw CPU edits
/// need a file save before this JSON-only operation can reference their content.
/// On error the supplied document map remains unchanged.
pub fn snapshot_assets(
    assets: &mut BTreeMap<AssetId, AssetDocument>,
    resolved: &ResolvedAssets,
    server: &AssetServer,
) -> Result<()> {
    snapshot_assets_with_codecs(assets, resolved, server, &MaterialCodecRegistry::default())
}

/// Captures built-in and registered custom materials into portable asset records.
pub fn snapshot_assets_with_codecs(
    assets: &mut BTreeMap<AssetId, AssetDocument>,
    resolved: &ResolvedAssets,
    server: &AssetServer,
    codecs: &MaterialCodecRegistry,
) -> Result<()> {
    for (id, handle) in &resolved.geometries {
        if server.geometries.get_version_and_identity(*handle)
            != resolved.geometry_stamps.get(id).copied()
        {
            return Err(SceneIoError::Unsupported(format!(
                "geometry '{id}' changed; use save_to_file to persist native CPU data before a JSON-only snapshot"
            )));
        }
    }
    for (handle, expected) in &resolved.texture_stamps {
        if texture_stamp(server, *handle)? != *expected {
            return Err(SceneIoError::Unsupported(
                "texture/image data changed; use save_to_file to persist native CPU data before a JSON-only snapshot"
                    .into(),
            ));
        }
    }
    #[cfg(feature = "3dgs")]
    for (id, handle) in &resolved.gaussians {
        // MGS page residency lives outside this stable metadata allocation.
        // Replacement/removal of the source asset itself is always an edit.
        if server.gaussian_assets.get_version_and_identity(*handle)
            != resolved.gaussian_stamps.get(id).copied()
        {
            return Err(SceneIoError::Unsupported(format!(
                "Gaussian '{id}' changed; save native packed data with save_to_file or register a new portable external source before a JSON-only snapshot"
            )));
        }
    }

    #[cfg(feature = "terrain")]
    for (id, handle) in &resolved.terrains {
        if server.terrains.get_version_and_identity(*handle)
            != resolved.terrain_stamps.get(id).copied()
        {
            return Err(SceneIoError::Unsupported(format!(
                "terrain '{id}' metadata changed; register the new immutable source reference before saving"
            )));
        }
    }

    let mut candidate = assets.clone();
    for (id, feature) in &resolved.sss_profiles {
        if !matches!(candidate.get(id), Some(AssetDocument::SssProfile(_))) {
            return Err(invalid(format!(
                "SSS profile '{id}' lost its asset document"
            )));
        }
        let profile = server.sss_registry.read().get(*feature).ok_or_else(|| {
            SceneIoError::Asset(format!("SSS profile '{id}' is no longer allocated"))
        })?;
        candidate.insert(
            id.clone(),
            AssetDocument::SssProfile(SssProfileDocument::from_runtime(profile)?),
        );
    }
    let mut generated = BTreeMap::new();
    for (id, handle) in &resolved.materials {
        let material = server
            .materials
            .get(*handle)
            .ok_or_else(|| SceneIoError::Asset(format!("material '{id}' is unavailable")))?;
        let current = snapshot_material(&material, resolved, &mut generated, server, codecs)?;
        let original = candidate
            .get_mut(id)
            .ok_or_else(|| invalid(format!("material '{id}' lost its asset document")))?;
        match original {
            AssetDocument::Material(MaterialDocument::Gltf { overrides, .. }) => {
                *overrides = Some(Box::new(current));
            }
            AssetDocument::Material(doc) => *doc = current,
            _ => return Err(invalid(format!("asset '{id}' changed kind"))),
        }
    }
    for (id, source) in generated {
        if let Some(existing) = candidate.get(&id) {
            if *existing != source {
                return Err(invalid(format!(
                    "generated source texture ID '{id}' collides with another asset"
                )));
            }
        } else {
            candidate.insert(id, source);
        }
    }
    validate_assets(&candidate)?;
    *assets = candidate;
    Ok(())
}

impl AssetDocument {
    /// Transforms external source URIs atomically, for example during Save As.
    pub fn map_uris(&mut self, mut visitor: impl FnMut(&str) -> Result<String>) -> Result<()> {
        let mut candidate = self.clone();
        let mut error = None;
        candidate.visit_uris_mut(&mut |uri| {
            if error.is_none() {
                match visitor(uri) {
                    Ok(mapped) => *uri = mapped,
                    Err(value) => error = Some(value),
                }
            }
        });
        if let Some(error) = error {
            return Err(error);
        }
        *self = candidate;
        Ok(())
    }

    /// Visits every external source URI, including a glTF material's source.
    /// Useful for save-as rebasing and resource dependency collection.
    pub fn visit_uris_mut(&mut self, visitor: &mut impl FnMut(&mut String)) {
        match self {
            Self::Terrain(source) => visitor(&mut source.uri),
            Self::Texture(
                TextureDocument::Native { uri, .. }
                | TextureDocument::Image { uri, .. }
                | TextureDocument::Hdr { uri }
                | TextureDocument::Lut { uri }
                | TextureDocument::Gltf { uri, .. },
            )
            | Self::Geometry(
                GeometryDocument::GltfPrimitive { uri, .. } | GeometryDocument::Native { uri, .. },
            )
            | Self::Gaussian(
                GaussianSourceDocument::Ply { uri }
                | GaussianSourceDocument::Mgs { uri }
                | GaussianSourceDocument::Native { uri },
            )
            | Self::Material(MaterialDocument::Gltf { uri, .. }) => visitor(uri),
            _ => {}
        }
    }
}

#[cfg(test)]
// Authored values must round-trip exactly; approximate comparison would hide loss.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn validation_rejects_missing_texture_nonfinite_values_and_unknown_slots() {
        let mut material = UnlitMaterialDocument::default();
        material.textures.insert(
            "map".into(),
            TextureSlotDocument {
                asset: Some("missing".into()),
                ..Default::default()
            },
        );
        let mut docs = BTreeMap::from([(
            "material".into(),
            AssetDocument::Material(MaterialDocument::Unlit(material.clone())),
        )]);
        assert!(
            validate_assets(&docs)
                .unwrap_err()
                .to_string()
                .contains("missing")
        );
        material.textures.clear();
        material.parameters.opacity = f32::NAN;
        docs.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::Unlit(material.clone())),
        );
        assert!(validate_assets(&docs).is_err());
        material.parameters.opacity = 1.0;
        material
            .textures
            .insert("typo_map".into(), TextureSlotDocument::default());
        docs.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::Unlit(material)),
        );
        assert!(
            validate_assets(&docs)
                .unwrap_err()
                .to_string()
                .contains("typo_map")
        );
    }

    #[test]
    fn uri_mapping_is_atomic_and_unknown_fields_fail_closed() {
        let mut source = AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: "model.glb".into(),
            node_index: 0,
        });
        let original = source.clone();
        assert!(source.map_uris(|_| Err(invalid("mapping failed"))).is_err());
        assert_eq!(source, original);
        source.map_uris(|uri| Ok(format!("assets/{uri}"))).unwrap();
        assert_eq!(
            source,
            AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                uri: "assets/model.glb".into(),
                node_index: 0
            })
        );
        assert!(
            serde_json::from_str::<GeometryDocument>(
                r#"{"type":"box","size":[1,1,1],"runtime_handle":42}"#
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn physical_parameters_uv_and_shared_texture_survive_fresh_server() {
        let mut physical = PhysicalMaterialDocument::default();
        physical.features |=
            PhysicalFeatures::CLEARCOAT.bits() | PhysicalFeatures::TRANSMISSION.bits();
        physical.data.parameters.color = [0.4, 0.2, 0.8, 1.0];
        physical.data.parameters.clearcoat = 0.7;
        physical.data.parameters.transmission = 0.25;
        physical.data.parameters.attenuation_distance = 3.0;
        physical.data.settings.side = MaterialSide::Double;
        physical.data.auto_sync_texture_to_uniforms = true;
        physical.data.textures.insert(
            "map".into(),
            TextureSlotDocument {
                asset: Some("checker".into()),
                offset: [0.1, 0.3],
                rotation: 0.4,
                scale: [2.0, 3.0],
                channel: 1,
            },
        );
        let mut docs = BTreeMap::from([
            (
                "checker".into(),
                AssetDocument::Texture(TextureDocument::Checkerboard {
                    size: 8,
                    squares: 2,
                }),
            ),
            (
                "surface".into(),
                AssetDocument::Material(MaterialDocument::Physical(Box::new(physical))),
            ),
            (
                "box".into(),
                AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
            ),
        ]);
        let server = AssetServer::new();
        let resolved = resolve_assets(&docs, Path::new("."), &server)
            .await
            .unwrap();
        let material = server.materials.get(resolved.materials["surface"]).unwrap();
        material.as_physical().unwrap().set_roughness(0.123);
        snapshot_assets(&mut docs, &resolved, &server).unwrap();
        let canonical = serde_json::to_string(&docs).unwrap();
        assert!(!canonical.contains("Handle"));
        let mut from_json: BTreeMap<AssetId, AssetDocument> =
            serde_json::from_str(&canonical).unwrap();
        let fresh = AssetServer::new();
        // Perturb runtime allocation order to ensure the document never depends on slots.
        fresh.materials.add(Material::new_unlit(Vec4::ZERO));
        let loaded = resolve_assets(&from_json, Path::new("."), &fresh)
            .await
            .unwrap();
        let runtime = fresh.materials.get(loaded.materials["surface"]).unwrap();
        assert_eq!(runtime.as_physical().unwrap().roughness(), 0.123);
        assert_eq!(
            runtime.as_physical().unwrap().map(),
            Some(loaded.textures["checker"])
        );
        snapshot_assets(&mut from_json, &loaded, &fresh).unwrap();
        assert_eq!(docs, from_json);
    }

    #[tokio::test]
    async fn raw_geometry_replacement_fails_without_mutating_document() {
        let mut docs = BTreeMap::from([(
            "geometry".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
        )]);
        let server = AssetServer::new();
        let resolved = resolve_assets(&docs, Path::new("."), &server)
            .await
            .unwrap();
        let original = docs.clone();
        server.geometries.update(
            resolved.geometries["geometry"],
            Geometry::new_box(2.0, 1.0, 1.0),
        );
        assert!(
            snapshot_assets(&mut docs, &resolved, &server)
                .unwrap_err()
                .to_string()
                .contains("changed")
        );
        assert_eq!(docs, original);
    }

    #[cfg(feature = "gltf")]
    #[tokio::test]
    async fn gltf_embedded_material_textures_and_overrides_survive_reload() {
        // Repository fixture is local, static, and uses PBR textures. No network/GPU.
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let uri = "examples/assets/DamagedHelmet/glTF/DamagedHelmet.gltf";
        let mut docs = BTreeMap::from([
            (
                "geometry".into(),
                AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                    uri: uri.into(),
                    node_index: 0,
                }),
            ),
            (
                "material".into(),
                AssetDocument::Material(MaterialDocument::Gltf {
                    uri: uri.into(),
                    node_index: 0,
                    overrides: None,
                }),
            ),
        ]);
        docs.insert("independent-material".into(), docs["material"].clone());
        let server = AssetServer::new();
        let resolved = resolve_assets(&docs, &base, &server).await.unwrap();
        let independent = server
            .materials
            .get(resolved.materials["independent-material"])
            .unwrap();
        let independent_color = independent.as_physical().unwrap().color();
        let source_handle = resolved.prefabs[uri].nodes[0]
            .mesh
            .as_ref()
            .unwrap()
            .material;
        let source = server.materials.get(source_handle).unwrap();
        let source_color = source.as_physical().unwrap().color();
        let original = server
            .materials
            .get(resolved.materials["material"])
            .unwrap();
        original
            .as_physical()
            .unwrap()
            .set_color(Vec4::new(0.3, 0.7, 0.2, 1.0));
        original.as_physical().unwrap().set_metalness(0.25);
        assert_eq!(
            independent.as_physical().unwrap().color(),
            independent_color
        );
        assert_eq!(source.as_physical().unwrap().color(), source_color);
        assert_ne!(
            resolved.materials["material"],
            resolved.materials["independent-material"]
        );
        snapshot_assets(&mut docs, &resolved, &server).unwrap();
        assert!(
            docs.values()
                .any(|asset| matches!(asset, AssetDocument::Texture(TextureDocument::Gltf { .. })))
        );
        let encoded = serde_json::to_vec(&docs).unwrap();
        let mut reloaded: BTreeMap<AssetId, AssetDocument> =
            serde_json::from_slice(&encoded).unwrap();
        let fresh = AssetServer::new();
        let new_resolved = resolve_assets(&reloaded, &base, &fresh).await.unwrap();
        let material = fresh
            .materials
            .get(new_resolved.materials["material"])
            .unwrap();
        assert_eq!(material.as_physical().unwrap().metalness(), 0.25);
        assert_eq!(
            material.as_physical().unwrap().color(),
            Vec4::new(0.3, 0.7, 0.2, 1.0)
        );
        assert!(material.as_physical().unwrap().map().is_some());
        snapshot_assets(&mut reloaded, &new_resolved, &fresh).unwrap();
        assert_eq!(docs, reloaded);
    }

    #[tokio::test]
    async fn manual_uv_matrices_roundtrip_and_nonfinite_values_fail_atomically() {
        let mut docs = BTreeMap::from([(
            "material".into(),
            AssetDocument::Material(MaterialDocument::unlit([1.0; 4])),
        )]);
        let server = AssetServer::new();
        let resolved = resolve_assets(&docs, Path::new("."), &server)
            .await
            .unwrap();
        let material = server
            .materials
            .get(resolved.materials["material"])
            .unwrap();
        let manual = [2.0, 0.5, 0.0, -0.1, 3.0, 0.0, 0.3, 0.2, 1.0];
        material.as_unlit().unwrap().uniforms_mut().map_transform =
            myth_resources::Mat3Uniform::from_cols_array(&manual);
        snapshot_assets(&mut docs, &resolved, &server).unwrap();
        let fresh = AssetServer::new();
        let loaded = resolve_assets(&docs, Path::new("."), &fresh).await.unwrap();
        let restored = fresh.materials.get(loaded.materials["material"]).unwrap();
        assert_eq!(
            uv_matrix_array(restored.as_unlit().unwrap().uniforms().map_transform),
            manual
        );
        let before = docs.clone();
        material
            .as_unlit()
            .unwrap()
            .uniforms_mut()
            .map_transform
            .col0
            .x = f32::NAN;
        assert!(
            snapshot_assets(&mut docs, &resolved, &server)
                .unwrap_err()
                .to_string()
                .contains("nonfinite UV matrix")
        );
        assert_eq!(docs, before);
        if let AssetDocument::Material(MaterialDocument::Unlit(data)) =
            docs.get_mut("material").unwrap()
        {
            data.texture_matrices.get_mut("map").unwrap()[0] = f32::INFINITY;
        }
        assert!(validate_assets(&docs).is_err());
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn mgs_metadata_replacement_and_removal_fail_snapshot() {
        use myth_resources::{GaussianAsset, GaussianAssetSettings, GaussianSourceBasis};
        let metadata = || {
            GaussianAsset::new_streaming_metadata(
                1,
                0,
                glam::Vec3::ZERO,
                glam::Vec3::ONE,
                GaussianSourceBasis::IDENTITY,
                GaussianAssetSettings::default(),
            )
            .unwrap()
        };
        for replace in [false, true] {
            let server = AssetServer::new();
            let handle = server.gaussian_assets.add(metadata());
            let mut resolved = ResolvedAssets::default();
            resolved.gaussians.insert("cloud".into(), handle);
            resolved.gaussian_stamps.insert(
                "cloud".into(),
                server
                    .gaussian_assets
                    .get_version_and_identity(handle)
                    .unwrap(),
            );
            let mut docs = BTreeMap::from([(
                "cloud".into(),
                AssetDocument::Gaussian(GaussianSourceDocument::Mgs {
                    uri: "source.mgs".into(),
                }),
            )]);
            snapshot_assets(&mut docs, &resolved, &server).unwrap();
            if replace {
                server.gaussian_assets.update(handle, metadata());
            } else {
                server.gaussian_assets.remove(handle);
            }
            assert!(
                snapshot_assets(&mut docs, &resolved, &server)
                    .unwrap_err()
                    .to_string()
                    .contains("Gaussian 'cloud' changed")
            );
        }
    }

    #[test]
    fn source_features_and_invalid_gltf_slots_fail_before_io() {
        let docs = BTreeMap::from([(
            "texture".into(),
            AssetDocument::Texture(TextureDocument::Gltf {
                uri: "nonexistent-model.gltf".into(),
                node_index: 0,
                slot: "typo_map".into(),
            }),
        )]);
        assert!(validate_assets(&docs).is_err());
        #[cfg(not(feature = "3dgs"))]
        assert!(
            validate_assets(&BTreeMap::from([(
                "cloud".into(),
                AssetDocument::Gaussian(GaussianSourceDocument::Mgs {
                    uri: "missing.mgs".into()
                })
            )]))
            .unwrap_err()
            .to_string()
            .contains("'3dgs' feature")
        );
        #[cfg(not(feature = "gltf"))]
        assert!(
            validate_assets(&BTreeMap::from([(
                "geometry".into(),
                AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
                    uri: "missing.glb".into(),
                    node_index: 0
                })
            )]))
            .unwrap_err()
            .to_string()
            .contains("'gltf' feature")
        );
    }
}
