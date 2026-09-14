use myth::prelude::*;
use myth::resources::RenderableMaterialTrait;
use myth::scene_io::{AssetId, MaterialSettingsDocument, Result};
use myth_resources::myth_material;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::parameters::Uniforms;
use crate::{MAX_LIGHTS, Parameters};

pub(crate) const FIELD_SHADER: &str = include_str!("field.wgsl");
const EMITTER_TEMPLATE: &str = concat!(
    include_str!("field.wgsl"),
    "\n",
    include_str!("emitters.wgsl")
);

#[myth_material(shader = "myth/gpu-light-field", shader_template_src = EMITTER_TEMPLATE)]
pub struct EmitterMaterial {
    #[uniform(default = "Vec4::new(0.0, 64.0, 0.0, 0.15)")]
    pub controls: Vec4,
    #[uniform(default = "Vec4::new(6.0, 3.0, 6.0, 0.0)")]
    pub dimensions: Vec4,
    #[uniform(default = "Vec4::new(0.5, 2.0, 0.035, 1.0)")]
    pub illumination: Vec4,
    #[uniform(default = "Vec4::new(0.04, 0.3, 1.0, 0.0)")]
    pub color_start: Vec4,
    #[uniform(default = "Vec4::new(0.02, 1.0, 0.5, 0.0)")]
    pub color_end: Vec4,
}

impl EmitterMaterial {
    pub(crate) fn set_uniforms(&self, uniforms: Uniforms) {
        self.set_controls(uniforms.controls.into());
        self.set_dimensions(uniforms.dimensions.into());
        self.set_illumination(uniforms.illumination.into());
        self.set_color_start(uniforms.color_start.into());
        self.set_color_end(uniforms.color_end.into());
    }

    fn field_uniforms(&self) -> Uniforms {
        Uniforms {
            controls: self.controls().to_array(),
            dimensions: self.dimensions().to_array(),
            illumination: self.illumination().to_array(),
            color_start: self.color_start().to_array(),
            color_end: self.color_end().to_array(),
        }
    }
}

/// Visible markers share the compute field's count, position, color and phase.
pub fn emitter_material(parameters: &Parameters) -> Result<Material> {
    parameters.validate()?;
    let material = EmitterMaterial::default()
        .with_alpha_mode(AlphaMode::Blend)
        .with_depth_write(false)
        .with_side(Side::Double);
    material.set_uniforms(parameters.uniforms());
    Ok(Material::new_custom(material))
}

/// Maximum-count geometry permits all count edits without regenerating assets.
/// Loading and runtime preparation maintain tight conservative bounds for the
/// authored field; editor framing must not use undeformed octahedra at origin.
#[must_use]
pub fn emitter_geometry() -> Geometry {
    let corners: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let faces = [
        0u32, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 4, 3, 0, 1, 3, 4, 5, 3, 1, 0, 3, 5,
    ];
    let mut positions = Vec::with_capacity(MAX_LIGHTS as usize * 6);
    let mut ids = Vec::with_capacity(MAX_LIGHTS as usize * 6);
    let mut indices = Vec::with_capacity(MAX_LIGHTS as usize * 24);
    for index in 0..MAX_LIGHTS {
        positions.extend_from_slice(&corners);
        ids.extend(std::iter::repeat_n(index as f32, 6));
        indices.extend(faces.iter().map(|vertex| index * 6 + vertex));
    }
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        myth::Attribute::new_planar(&positions, myth::VertexFormat::Float32x3),
    );
    geometry.set_attribute(
        "gpu_light_id",
        myth::Attribute::new_planar(&ids, myth::VertexFormat::Float32),
    );
    geometry.set_indices_u32(&indices);
    geometry.set_bounding_volume(Parameters::default().bounds());
    geometry
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialParameters {
    uniforms: Uniforms,
    settings: MaterialSettingsDocument,
}

impl MaterialParameters {
    fn parse(value: &Value) -> Result<Self> {
        let result: Self = serde_json::from_value(value.clone())?;
        result.uniforms.validate()?;
        Ok(result)
    }
}

pub struct MaterialCodec;

impl myth::scene_io::MaterialCodec for MaterialCodec {
    fn id(&self) -> &'static str {
        crate::MATERIAL_CODEC_ID
    }
    fn version(&self) -> u32 {
        1
    }
    fn validate_parameters(&self, _version: u32, value: &Value) -> Result<()> {
        MaterialParameters::parse(value).map(|_| ())
    }
    fn supports(&self, material: &dyn RenderableMaterialTrait) -> bool {
        material.as_any().is::<EmitterMaterial>()
    }
    fn encode(
        &self,
        material: &dyn RenderableMaterialTrait,
        _texture: &mut dyn FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Value> {
        let material = material
            .as_any()
            .downcast_ref::<EmitterMaterial>()
            .ok_or_else(|| {
                crate::invalid("GPU field material codec received another material type")
            })?;
        let uniforms = material.field_uniforms();
        uniforms.validate()?;
        myth::scene_io::behavior_json_value(&MaterialParameters {
            uniforms,
            settings: material.settings().into(),
        })
    }
    fn decode(
        &self,
        _version: u32,
        value: &Value,
        _texture: &mut dyn FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<Box<dyn RenderableMaterialTrait>> {
        let parameters = MaterialParameters::parse(value)?;
        let material = EmitterMaterial::default();
        material.set_uniforms(parameters.uniforms);
        *material.settings_mut() = (&parameters.settings).into();
        Ok(Box::new(material))
    }
}
