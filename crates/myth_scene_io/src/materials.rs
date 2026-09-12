//! Explicit codecs for application-defined Rust shader materials.
//!
//! The engine has no dynamic ShaderMaterial type. Codecs reconstruct existing
//! RenderableMaterialTrait implementations; a saved rendering contract verifies
//! their shader source, definitions, uniform bytes, texture references and binding
//! layout before accepting the reconstruction. No GPU is required.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use myth_resources::texture::TextureSource;
use myth_resources::{
    BindingDesc, BindingResource, Material, MaterialType, RenderableMaterialTrait, ResourceBuilder,
    ShaderTemplateMode, TextureHandle,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{AssetId, MaterialSettingsDocument, Result, SceneIoError};

/// Application codec for one named, versioned Rust material type.
///
/// Callbacks must encode authored state without mutating the material. Resolve
/// every texture through the supplied callback, including references retained
/// for currently disabled effects. Unsupported parameter fields/versions must
/// be rejected by the decoder. Rust code and executable callbacks stay in the
/// application; the document stores data and the expected rendering contract.
pub trait MaterialCodec: Send + Sync {
    fn id(&self) -> &'static str;
    fn version(&self) -> u32;
    fn supports_version(&self, version: u32) -> bool {
        version == self.version()
    }
    /// Optional schema preflight before texture or model I/O. Codecs should
    /// deserialize a deny_unknown_fields DTO here when their payload is typed.
    /// The default leaves application-specific validation to decode.
    fn validate_parameters(&self, _version: u32, _parameters: &Value) -> Result<()> {
        Ok(())
    }
    fn supports(&self, material: &dyn RenderableMaterialTrait) -> bool;
    fn encode(
        &self,
        material: &dyn RenderableMaterialTrait,
        texture_ref: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Value>;
    fn decode(
        &self,
        version: u32,
        parameters: &Value,
        texture: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Box<dyn RenderableMaterialTrait>>;
}

/// Registered application code, shared across scene loads without globals.
#[derive(Default, Clone)]
pub struct MaterialCodecRegistry {
    codecs: BTreeMap<String, Arc<dyn MaterialCodec>>,
}

impl std::fmt::Debug for MaterialCodecRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MaterialCodecRegistry")
            .field("codecs", &self.codecs.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl MaterialCodecRegistry {
    pub fn register(&mut self, codec: impl MaterialCodec + 'static) -> Result<()> {
        if codec.id().trim().is_empty() || codec.version() == 0 {
            return Err(invalid(
                "material codec needs a nonempty ID and positive version",
            ));
        }
        if self.codecs.contains_key(codec.id()) {
            return Err(invalid(format!(
                "material codec '{}' is already registered",
                codec.id()
            )));
        }
        self.codecs.insert(codec.id().into(), Arc::new(codec));
        Ok(())
    }

    /// Checks codec availability and document shape before asset I/O begins.
    pub fn validate_document(&self, document: &CustomMaterialDocument) -> Result<()> {
        document.validate()?;
        let codec = self.codecs.get(&document.codec).ok_or_else(|| {
            SceneIoError::Unsupported(format!(
                "material codec '{}' is not registered",
                document.codec
            ))
        })?;
        if !codec.supports_version(document.version) {
            return Err(SceneIoError::Unsupported(format!(
                "material codec '{}' does not support version {}",
                document.codec, document.version
            )));
        }
        codec.validate_parameters(document.version, &document.parameters)?;
        Ok(())
    }

    /// Capture and verify that the registered codec can reconstruct this state.
    pub fn capture(
        &self,
        material: &Material,
        texture_ref: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<CustomMaterialDocument> {
        let MaterialType::Custom(custom) = &material.data else {
            return Err(invalid(
                "custom material codec expects a custom runtime material",
            ));
        };
        let mut matches = self
            .codecs
            .values()
            .filter(|codec| codec.supports(custom.as_ref()));
        let codec = matches.next().ok_or_else(|| {
            SceneIoError::Unsupported(format!(
                "custom material '{}' has no registered material codec",
                material.shader_name()
            ))
        })?;
        if matches.next().is_some() {
            return Err(invalid(
                "multiple material codecs claim the same runtime material",
            ));
        }

        let mut handles = BTreeMap::new();
        let mut resolve = |handle| {
            let id = texture_ref(handle)?;
            if let Some(previous) = handles.insert(id.clone(), handle)
                && previous != handle
            {
                return Err(invalid(
                    "one texture ID resolves to multiple runtime handles",
                ));
            }
            Ok(id)
        };
        let contract = ShaderMaterialContract::capture(custom.as_ref(), &mut resolve)?;
        // No publication/asset-store lock is held across application callbacks.
        let parameters = codec.encode(custom.as_ref(), &mut resolve)?;
        if ShaderMaterialContract::capture(custom.as_ref(), &mut resolve)? != contract {
            return Err(invalid(
                "custom material changed while it was being captured",
            ));
        }
        let document = CustomMaterialDocument {
            name: material.name.as_ref().map(ToString::to_string),
            codec: codec.id().into(),
            version: codec.version(),
            parameters,
            texture_assets: handles.keys().cloned().collect(),
            contract,
        };
        document.validate()?;
        // Catch incomplete encoders at save time instead of producing a file that
        // fails only after the application has discarded its original scene.
        self.restore(&document, &mut |id| {
            handles
                .get(id)
                .copied()
                .ok_or_else(|| invalid(format!("codec requested undeclared texture '{id}'")))
        })?;
        Ok(document)
    }

    pub fn restore(
        &self,
        document: &CustomMaterialDocument,
        texture: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Material> {
        self.validate_document(document)?;
        let codec = &self.codecs[&document.codec];
        let mut handles = BTreeMap::new();
        // Resolve declarations before invoking application code and retain a
        // deterministic reverse map to verify the reconstructed texture bindings.
        for id in &document.texture_assets {
            handles.insert(id.clone(), texture(id)?);
        }
        let custom = codec.decode(document.version, &document.parameters, &mut |id| {
            handles.get(id).copied().ok_or_else(|| {
                invalid(format!(
                    "material codec requested undeclared texture '{id}'"
                ))
            })
        })?;
        if !codec.supports(custom.as_ref())
            || self
                .codecs
                .values()
                .filter(|entry| entry.supports(custom.as_ref()))
                .count()
                != 1
        {
            return Err(invalid(
                "decoded material must be recognized by exactly its registered codec",
            ));
        }
        let mut canonical_texture = |handle| {
            handles
                .iter()
                .find_map(|(id, candidate)| (*candidate == handle).then(|| id.clone()))
                .ok_or_else(|| invalid("decoded material contains an undeclared texture handle"))
        };
        let actual = ShaderMaterialContract::capture(custom.as_ref(), &mut canonical_texture)?;
        // Asset caches may resolve multiple logical IDs to the same texture.
        // Compare both contracts using the first declared ID for each resolved
        // handle, while leaving the saved authored aliases untouched.
        let mut expected = document.contract.clone();
        for binding in &mut expected.bindings {
            if let ShaderBindingResource::Texture {
                asset: Some(id), ..
            } = &mut binding.resource
            {
                *id = canonical_texture(handles[id.as_str()])?;
            }
        }
        for id in &mut expected.visited_textures {
            *id = canonical_texture(handles[id.as_str()])?;
        }
        if actual != expected {
            return Err(SceneIoError::Unsupported(format!(
                "material codec '{}' did not restore the saved shader/rendering contract",
                document.codec
            )));
        }
        let mut material = Material::new(MaterialType::Custom(custom));
        material.name = document.name.clone().map(Into::into);
        Ok(material)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaterialDocument {
    pub name: Option<String>,
    pub codec: String,
    pub version: u32,
    pub parameters: Value,
    pub texture_assets: BTreeSet<AssetId>,
    pub contract: ShaderMaterialContract,
}

impl CustomMaterialDocument {
    pub fn validate(&self) -> Result<()> {
        if self.codec.trim().is_empty() || self.version == 0 {
            return Err(invalid(
                "custom material needs a nonempty codec ID and positive version",
            ));
        }
        for id in &self.texture_assets {
            crate::document::validate_id(id)?;
        }
        self.contract.validate()?;
        for id in self.contract.texture_references() {
            if !self.texture_assets.contains(id) {
                return Err(invalid(format!("shader texture '{id}' is not declared")));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ShaderTemplateDocument {
    Template,
    MaterialBody,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderMaterialContract {
    pub shader_name: String,
    pub shader_source: Option<String>,
    pub template_mode: ShaderTemplateDocument,
    pub defines: BTreeMap<String, String>,
    pub settings: MaterialSettingsDocument,
    pub uniform_bytes: Vec<u8>,
    pub uniform_usage: u32,
    pub bindings_wgsl: String,
    pub bindings: Vec<ShaderBindingDocument>,
    pub visited_textures: Vec<AssetId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderBindingDocument {
    pub name: String,
    pub visibility: u32,
    pub resource: ShaderBindingResource,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShaderBindingResource {
    Buffer {
        /// Stable within this contract only: 0 is the main uniform buffer;
        /// other buffer groups are numbered by their first binding occurrence.
        group: u32,
        storage: bool,
        read_only: bool,
        dynamic_offset: bool,
        minimum_size: Option<u64>,
        offset: u64,
        size: Option<u64>,
        usage: u32,
        capacity: usize,
        bytes: Vec<u8>,
    },
    Texture {
        asset: Option<AssetId>,
        sample_type: ShaderTextureSample,
        dimension: ShaderTextureDimension,
        sampler: ShaderSamplerType,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShaderTextureSample {
    Float { filterable: bool },
    Depth,
    Sint,
    Uint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ShaderTextureDimension {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ShaderSamplerType {
    Filtering,
    NonFiltering,
    Comparison,
}

impl ShaderMaterialContract {
    fn capture(
        material: &dyn RenderableMaterialTrait,
        texture_ref: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Self> {
        let (mut result, deferred, visited) = {
            let _guard = material
                .publication_gate()
                .try_read()
                .ok_or_else(|| invalid("custom material is being modified during capture"))?;
            let uniform = material.uniform_buffer();
            let mut bytes = Vec::new();
            material.with_uniform_bytes(&mut |value| bytes.extend_from_slice(value));
            if bytes.len() != uniform.size {
                return Err(invalid(
                    "custom material uniform byte count disagrees with its buffer",
                ));
            }
            let mut builder = ResourceBuilder::new();
            material.define_bindings(&mut builder);
            let mut bindings = Vec::new();
            let mut deferred = Vec::new();
            let mut buffer_groups = BTreeMap::from([(uniform.id, 0)]);
            for (index, binding) in builder.bindings.iter().enumerate() {
                let resource = match (&binding.desc, &binding.resource) {
                    (
                        BindingDesc::Buffer {
                            ty,
                            has_dynamic_offset,
                            min_binding_size,
                        },
                        BindingResource::Buffer {
                            buffer,
                            offset,
                            size,
                            data,
                        },
                    ) => {
                        if binding.struct_name.is_none() {
                            return Err(invalid("custom shader buffer binding has no WGSL type"));
                        }
                        let content = match data {
                            Some(data) => data.to_vec(),
                            None if buffer.id == uniform.id => bytes.clone(),
                            None => {
                                return Err(SceneIoError::Unsupported(format!(
                                    "custom shader buffer '{}' has no readable CPU payload",
                                    binding.name
                                )));
                            }
                        };
                        let (storage, read_only) = match ty {
                            wgpu::BufferBindingType::Uniform => (false, true),
                            wgpu::BufferBindingType::Storage { read_only } => (true, *read_only),
                        };
                        let next_group = u32::try_from(buffer_groups.len())
                            .map_err(|_| invalid("too many custom shader buffers"))?;
                        let group = *buffer_groups.entry(buffer.id).or_insert(next_group);
                        ShaderBindingResource::Buffer {
                            group,
                            storage,
                            read_only,
                            dynamic_offset: *has_dynamic_offset,
                            minimum_size: min_binding_size.map(std::num::NonZeroU64::get),
                            offset: *offset,
                            size: *size,
                            usage: buffer.usage.bits(),
                            capacity: buffer.size,
                            bytes: content,
                        }
                    }
                    (
                        BindingDesc::Texture {
                            sample_type,
                            view_dimension,
                            sampler_binding_type,
                        },
                        BindingResource::Texture(texture),
                    ) => {
                        if let Some(texture) = texture {
                            match texture {
                                TextureSource::Asset(handle) => deferred.push((index, *handle)),
                                TextureSource::Attachment(..) => return Err(SceneIoError::Unsupported(
                                    "custom shader GPU texture attachments require an application render target codec".into()
                                )),
                            }
                        }
                        ShaderBindingResource::Texture {
                            asset: None,
                            sample_type: match *sample_type {
                                wgpu::TextureSampleType::Float { filterable } => {
                                    ShaderTextureSample::Float { filterable }
                                }
                                wgpu::TextureSampleType::Depth => ShaderTextureSample::Depth,
                                wgpu::TextureSampleType::Sint => ShaderTextureSample::Sint,
                                wgpu::TextureSampleType::Uint => ShaderTextureSample::Uint,
                            },
                            dimension: match view_dimension {
                                wgpu::TextureViewDimension::D1 => ShaderTextureDimension::D1,
                                wgpu::TextureViewDimension::D2 => ShaderTextureDimension::D2,
                                wgpu::TextureViewDimension::D2Array => {
                                    ShaderTextureDimension::D2Array
                                }
                                wgpu::TextureViewDimension::Cube => ShaderTextureDimension::Cube,
                                wgpu::TextureViewDimension::CubeArray => {
                                    ShaderTextureDimension::CubeArray
                                }
                                wgpu::TextureViewDimension::D3 => ShaderTextureDimension::D3,
                            },
                            sampler: match sampler_binding_type {
                                wgpu::SamplerBindingType::Filtering => ShaderSamplerType::Filtering,
                                wgpu::SamplerBindingType::NonFiltering => {
                                    ShaderSamplerType::NonFiltering
                                }
                                wgpu::SamplerBindingType::Comparison => {
                                    ShaderSamplerType::Comparison
                                }
                            },
                        }
                    }
                    _ => {
                        return Err(SceneIoError::Unsupported(
                            "unknown custom shader binding shape".into(),
                        ));
                    }
                };
                bindings.push(ShaderBindingDocument {
                    name: binding.name.into(),
                    visibility: binding.visibility.bits(),
                    resource,
                });
            }
            let mut visited = Vec::new();
            material.visit_textures(&mut |texture| visited.push(*texture));
            let mut defines = material.shader_defines();
            material.extra_defines(&mut defines);
            (
                Self {
                    shader_name: material.shader_name().into(),
                    shader_source: material.shader_template().map(str::to_owned),
                    template_mode: match material.shader_template_mode() {
                        ShaderTemplateMode::Template => ShaderTemplateDocument::Template,
                        ShaderTemplateMode::MaterialBody => ShaderTemplateDocument::MaterialBody,
                    },
                    defines: defines.to_map(),
                    settings: material.settings().into(),
                    uniform_bytes: bytes,
                    uniform_usage: uniform.usage.bits(),
                    bindings_wgsl: builder.generate_wgsl(0),
                    bindings,
                    visited_textures: Vec::new(),
                },
                deferred,
                visited,
            )
        };
        // Asset resolution never runs while the material publication gate is held.
        for (index, handle) in deferred {
            let ShaderBindingResource::Texture { asset, .. } = &mut result.bindings[index].resource
            else {
                unreachable!("deferred references are texture bindings")
            };
            *asset = Some(texture_ref(handle)?);
        }
        for texture in visited {
            let TextureSource::Asset(handle) = texture else {
                return Err(SceneIoError::Unsupported(
                    "custom shader visits a GPU texture attachment".into(),
                ));
            };
            result.visited_textures.push(texture_ref(handle)?);
        }
        result.validate()?;
        Ok(result)
    }

    pub fn validate(&self) -> Result<()> {
        if self.shader_name.trim().is_empty() || self.uniform_bytes.len() > 16 * 1024 * 1024 {
            return Err(invalid(
                "shader name is empty or uniform payload exceeds 16 MiB",
            ));
        }
        if self
            .shader_source
            .as_ref()
            .is_some_and(|source| source.len() > 2 * 1024 * 1024)
        {
            return Err(invalid("embedded shader exceeds 2 MiB"));
        }
        if wgpu::BufferUsages::from_bits(self.uniform_usage).is_none() {
            return Err(invalid("unknown shader uniform buffer usage bits"));
        }
        let mut names = BTreeSet::new();
        let mut buffer_groups = BTreeMap::from([(
            0,
            (
                self.uniform_usage,
                self.uniform_bytes.len(),
                self.uniform_bytes.as_slice(),
            ),
        )]);
        for binding in &self.bindings {
            if binding.name.trim().is_empty()
                || !names.insert(&binding.name)
                || wgpu::ShaderStages::from_bits(binding.visibility).is_none()
            {
                return Err(invalid(
                    "invalid or duplicate shader binding name/visibility",
                ));
            }
            if let ShaderBindingResource::Buffer {
                group,
                usage,
                bytes,
                capacity,
                offset,
                size,
                ..
            } = &binding.resource
            {
                if wgpu::BufferUsages::from_bits(*usage).is_none()
                    || bytes.len() > *capacity
                    || bytes.len() > 16 * 1024 * 1024
                    || *offset > *capacity as u64
                    || size.is_some_and(|size| size > *capacity as u64 - *offset)
                {
                    return Err(invalid("invalid custom shader buffer payload/range"));
                }
                let state = (*usage, *capacity, bytes.as_slice());
                if let Some(previous) = buffer_groups.get(group) {
                    if previous != &state {
                        return Err(invalid(
                            "shared custom shader buffer has inconsistent data/usage/size",
                        ));
                    }
                } else {
                    if *group as usize != buffer_groups.len() {
                        return Err(invalid(
                            "custom shader buffer groups must use canonical first-occurrence order",
                        ));
                    }
                    buffer_groups.insert(*group, state);
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn texture_references(&self) -> Vec<&AssetId> {
        self.bindings
            .iter()
            .filter_map(|binding| match &binding.resource {
                ShaderBindingResource::Texture { asset, .. } => asset.as_ref(),
                ShaderBindingResource::Buffer { .. } => None,
            })
            .chain(self.visited_textures.iter())
            .collect()
    }
}

/// Portable SSS profile asset. Registry slots are allocated when loading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SssProfileDocument {
    pub scatter_color: [f32; 3],
    pub scatter_radius: f32,
}

impl SssProfileDocument {
    pub fn validate(&self) -> Result<()> {
        if !self
            .scatter_color
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
            || !self.scatter_radius.is_finite()
            || self.scatter_radius < 0.0
        {
            return Err(invalid(
                "SSS scatter color/radius must be nonnegative and finite",
            ));
        }
        Ok(())
    }

    pub fn to_runtime(&self) -> Result<myth_resources::SssProfile> {
        self.validate()?;
        Ok(myth_resources::SssProfile::new(
            self.scatter_color.into(),
            self.scatter_radius,
        ))
    }

    pub fn from_runtime(value: myth_resources::SssProfileData) -> Result<Self> {
        let document = Self {
            scatter_color: value.scatter_color,
            scatter_radius: value.scatter_radius,
        };
        document.validate()?;
        Ok(document)
    }
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}
