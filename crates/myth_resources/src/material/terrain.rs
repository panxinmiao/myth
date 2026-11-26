//! Generated page material. Layer bindings stay fixed while the render owner
//! publishes the selected LOD phase with the page's primary uniform.
use std::any::Any;

use glam::{Vec3, Vec4};
use myth_macros::gpu_struct;
use parking_lot::RwLock;

use super::{MaterialPublicationGate, MaterialSettings, MaterialTrait, RenderableMaterialTrait};
use crate::{
    BufferRef, ResourceBuilder, ShaderDefines, TextureHandle,
    buffer::GpuData,
    builder::WgslStructName,
    texture::TextureSource,
    uniforms::{UniformArray, WgslStruct},
};

#[gpu_struct(crate_path = "crate")]
pub struct TerrainPbrUniforms {
    pub color: Vec4,
    pub emissive: Vec3,
    pub emissive_intensity: f32,
    pub roughness: f32,
    pub metalness: f32,
    pub opacity: f32,
    pub alpha_test: f32,
    pub sss_id: u32,
    pub ssr_id: u32,
    pub layer_count: u32,
    pub weight_cells: f32,
    pub detail_start: f32,
    pub detail_end: f32,
    pub macro_strength: f32,
    pub reserved: f32,
    pub macro_uv: Vec4,
    /// Current and previous source counts, then current and previous morph phases.
    pub weight_fields: Vec4,
    pub weight_rects: UniformArray<Vec4, 32>,
    pub weight_meta: UniformArray<Vec4, 32>,
    pub layer_colors: UniformArray<Vec4, 4>,
    pub layer_uv: UniformArray<Vec4, 4>,
    /// Roughness factor, metalness factor, normal XY scale.
    pub layer_params: UniformArray<Vec4, 4>,
}

#[derive(Clone, Copy, Debug)]
pub struct TerrainMaterialTextures {
    /// Linear RGBA8 array: current and previous fields plus their coarse neighbours.
    pub weights: TextureHandle,
    /// sRGB RGBA8 array: albedo RGB and linear metalness in alpha.
    pub albedo_layers: TextureHandle,
    /// Linear RGBA8 array: complete normal XYZ and roughness G-source in alpha.
    pub normal_pbr_layers: TextureHandle,
}

#[derive(Debug)]
struct PageUniform {
    data: TerrainPbrUniforms,
    binding: BufferRef,
}

impl PageUniform {
    fn binding(data: &TerrainPbrUniforms) -> BufferRef {
        BufferRef::new(
            data.byte_size(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            Some("terrain material"),
        )
    }
}

#[derive(Debug)]
pub struct TerrainMaterial {
    publication: MaterialPublicationGate,
    uniforms: RwLock<PageUniform>,
    textures: TerrainMaterialTextures,
}
impl TerrainMaterial {
    #[must_use]
    pub fn new(uniforms: TerrainPbrUniforms, textures: TerrainMaterialTextures) -> Self {
        Self {
            publication: MaterialPublicationGate::new(),
            uniforms: RwLock::new(PageUniform {
                binding: PageUniform::binding(&uniforms),
                data: uniforms,
            }),
            textures,
        }
    }

    /// Publishes the current and previous LOD phases together for color, depth and velocity.
    pub fn set_morph_phase(&self, current: f32, previous: f32) {
        self.publish_morph_phase(current, previous, false);
    }

    /// Starts a new logical uniform when a previously published phase still has readers.
    /// The renderer owns GPU allocation, budgeting and retirement for both IDs.
    pub fn fork_morph_phase(&self, current: f32, previous: f32) {
        self.publish_morph_phase(current, previous, true);
    }

    fn publish_morph_phase(&self, current: f32, previous: f32, fork: bool) {
        let _publication = self.publication.write();
        let mut uniforms = self.uniforms.write();
        uniforms.data.weight_fields.z = current;
        uniforms.data.weight_fields.w = previous;
        if fork {
            uniforms.binding = PageUniform::binding(&uniforms.data);
        } else {
            uniforms.binding.version = uniforms.binding.version.wrapping_add(1);
        }
    }
}
impl MaterialTrait for TerrainMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
impl RenderableMaterialTrait for TerrainMaterial {
    fn supports_extracted_rendering(&self) -> bool {
        true
    }
    fn publication_gate(&self) -> &MaterialPublicationGate {
        &self.publication
    }
    fn shader_name(&self) -> &'static str {
        "entry/main/physical"
    }
    fn version(&self) -> u64 {
        0
    }
    fn settings(&self) -> MaterialSettings {
        MaterialSettings::default()
    }
    fn shader_defines(&self) -> ShaderDefines {
        let mut defines = ShaderDefines::new();
        MaterialSettings::default().generate_shader_defines(&mut defines);
        defines.set("USE_TERRAIN_MATERIAL", "1");
        defines.set("USE_IBL", "1");
        defines
    }
    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        for handle in [
            self.textures.weights,
            self.textures.albedo_layers,
            self.textures.normal_pbr_layers,
        ] {
            visitor(&TextureSource::Asset(handle));
        }
    }
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        builder.add_uniform_buffer(
            "material",
            &self.uniform_buffer(),
            None,
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            false,
            None,
            Some(WgslStructName::Generator(
                TerrainPbrUniforms::wgsl_struct_def,
            )),
        );
        for (name, handle, dimension) in [
            (
                "terrain_weights",
                self.textures.weights,
                wgpu::TextureViewDimension::D2Array,
            ),
            (
                "terrain_albedo",
                self.textures.albedo_layers,
                wgpu::TextureViewDimension::D2Array,
            ),
            (
                "terrain_normal_pbr",
                self.textures.normal_pbr_layers,
                wgpu::TextureViewDimension::D2Array,
            ),
        ] {
            builder.add_texture(
                name,
                Some(handle),
                wgpu::TextureSampleType::Float { filterable: true },
                dimension,
                wgpu::ShaderStages::FRAGMENT,
            );
        }
    }
    fn uniform_buffer(&self) -> BufferRef {
        self.uniforms.read().binding.clone()
    }
    fn with_uniform_bytes(&self, visitor: &mut dyn FnMut(&[u8])) {
        visitor(self.uniforms.read().data.as_bytes());
    }
}
