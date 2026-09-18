//! Bounded scene appearance edits. Resource references resolve only through the
//! current document; authoring tools never open an arbitrary file or URL.

use myth_scene_io::{
    AntiAliasingDocument, AssetDocument, BackgroundDocument, BackgroundMappingDocument,
    BackgroundUniformsDocument, BloomDocument, EnvironmentDocument, Result, SceneDocument,
    SsgiQualityDocument, SsrQualityDocument, TextureDocument, ToneMappingDocument,
    ToneMappingDocumentMode,
};
use serde::{Deserialize, Serialize};

use super::operations::invalid;

pub(super) const SCENE_SETTINGS_ID: &str = "scene-settings";

/// Serde's internally tagged unit variants ignore unknown fields even when
/// their enum denies them. Keep the tool's `{mode:"none"}` contract strict
/// without changing the engine's persisted camera document representation.
pub(super) fn deserialize_camera_aa<'de, D>(
    deserializer: D,
) -> std::result::Result<AntiAliasingDocument, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.get("mode").and_then(serde_json::Value::as_str) == Some("none")
        && let Some(fields) = value.as_object()
        && let Some(field) = fields.keys().find(|field| field.as_str() != "mode")
    {
        return Err(serde::de::Error::unknown_field(field, &["mode"]));
    }
    AntiAliasingDocument::deserialize(value).map_err(serde::de::Error::custom)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackgroundTextureMapping {
    Equirectangular,
    Planar,
    Cube,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackgroundParameters {
    Color {
        color: [f32; 4],
    },
    Gradient {
        top: [f32; 4],
        bottom: [f32; 4],
    },
    Texture {
        texture_id: String,
        mapping: BackgroundTextureMapping,
        intensity: f32,
        rotation_radians: f32,
    },
}

/// Only the basic grading controls; LUT and lens-effect parameters remain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneMappingParameters {
    pub mode: ToneMappingDocumentMode,
    pub exposure: f32,
    pub gamma: f32,
    pub contrast: f32,
    pub saturation: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BloomParameters {
    pub enabled: bool,
    pub strength: f32,
    pub radius: f32,
}

/// Solid color uses its authored hardware-clear value; shader uniforms are
/// reported separately. Imported documents may deliberately differ between
/// these fields and must not be normalized by a read or an unrelated edit.
/// Procedural sky's dense tuning is omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackgroundSettingsSummary {
    pub mode: String,
    pub clear_color: Option<[f32; 4]>,
    pub texture_id: Option<String>,
    pub mapping: Option<BackgroundMappingDocument>,
    pub uniforms: BackgroundUniformsDocument,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Independent authored effect switches, reported read-only.
pub struct ScreenSpaceSettingsSummary {
    pub ssao_enabled: bool,
    pub ssao_sample_count: u32,
    pub ssgi_enabled: bool,
    pub ssgi_quality: SsgiQualityDocument,
    pub ssr_enabled: bool,
    pub ssr_quality: SsrQualityDocument,
    pub ssss_enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSettingsSummary {
    pub environment: EnvironmentDocument,
    /// Procedural sky overrides the stored environment map. A zero intensity
    /// disables illumination independently of this source; ambient is separate.
    pub effective_ibl_source: String,
    pub background: BackgroundSettingsSummary,
    pub tone_mapping: ToneMappingDocument,
    pub bloom: BloomDocument,
    pub screen_space: ScreenSpaceSettingsSummary,
    pub active_camera: Option<String>,
    pub active_camera_aa: Option<AntiAliasingDocument>,
    pub notes: Vec<String>,
}

pub(super) fn settings_summary(document: &SceneDocument) -> SceneSettingsSummary {
    let settings = &document.settings;
    let clear_color = match &settings.background {
        BackgroundDocument::Color { color } => Some(*color),
        _ => None,
    };
    let (mode, texture_id, mapping) = match &settings.background {
        BackgroundDocument::Color { .. } => ("color", None, None),
        BackgroundDocument::Gradient { .. } => ("gradient", None, None),
        BackgroundDocument::Texture {
            texture, mapping, ..
        } => ("texture", Some(texture.clone()), Some(*mapping)),
        BackgroundDocument::Procedural { .. } => ("procedural", None, None),
    };
    let effective_ibl_source = if mode == "procedural" {
        "procedural_sky"
    } else if settings.environment.texture.is_some() {
        "texture"
    } else {
        "none"
    };
    let active_camera_aa = document
        .active_camera
        .as_ref()
        .and_then(|id| document.nodes.iter().find(|node| &node.id == id))
        .and_then(|node| node.camera.as_ref())
        .map(|camera| camera.anti_aliasing.clone());
    SceneSettingsSummary {
        environment: settings.environment.clone(),
        effective_ibl_source: effective_ibl_source.into(),
        background: BackgroundSettingsSummary {
            mode: mode.into(),
            clear_color,
            texture_id,
            mapping,
            uniforms: settings.background_uniforms.clone(),
        },
        tone_mapping: settings.tone_mapping.clone(),
        bloom: settings.bloom.clone(),
        screen_space: ScreenSpaceSettingsSummary {
            ssao_enabled: settings.ssao.enabled,
            ssao_sample_count: settings.ssao.sample_count,
            ssgi_enabled: settings.ssgi.enabled,
            ssgi_quality: settings.ssgi.quality,
            ssr_enabled: settings.ssr.enabled,
            ssr_quality: settings.ssr.quality,
            ssss_enabled: settings.ssss_enabled,
        },
        active_camera: document.active_camera.clone(),
        active_camera_aa,
        notes: vec![
            "Environment rotation and background uniform rotation are radians; colors are linear. Ambient light is independent of IBL; zero IBL intensity disables map/sky lighting.".into(),
            "Direct lights, ambient and effective IBL contribute together; scene exposure multiplies the combined image before tone mapping. Background display intensity is separate from IBL illumination. Light intensity uses engine-relative values, not calibrated lux/candela.".into(),
            "For lighting evaluation use the intended scene camera and compare capture_viewport images plus image_diagnostics at the same pose. Final-LDR near-white pixels are not proof of HDR clipping; sky, emissive surfaces and intentional high-key lighting affect whole-viewport statistics.".into(),
            "Solid color uses clear_color for hardware clear; gradient and texture backgrounds use the reported uniforms. Procedural sky takes priority over a stored IBL texture; disable it in the editor before replacing the map or background with these tools.".into(),
            "Post-processing, FXAA and TAA require High Fidelity. MSAA above one sample disables SSGI and SSR for that view; camera AA does not change these authored effect switches.".into(),
            "These are authored scene settings. The current editor view may use separate camera AA preferences; inspect editor context for effective view settings. SSSS additionally needs a compatible material/profile.".into(),
        ],
    }
}

pub(super) fn texture_name(texture: &TextureDocument) -> Option<&str> {
    let uri = match texture {
        TextureDocument::Native { uri, .. }
        | TextureDocument::Image { uri, .. }
        | TextureDocument::Hdr { uri }
        | TextureDocument::Lut { uri }
        | TextureDocument::Gltf { uri, .. } => uri,
        TextureDocument::Checkerboard { .. } => return None,
    };
    // Display only a source basename, never the project path or URI query data.
    uri.split(['?', '#'])
        .next()
        .and_then(|path| path.rsplit(['/', '\\']).next())
        .filter(|name| !name.is_empty())
}

pub(super) fn texture_source_kind(texture: &TextureDocument) -> &'static str {
    match texture {
        TextureDocument::Native { .. } => "native",
        TextureDocument::Image { .. } => "image",
        TextureDocument::Hdr { .. } => "hdr",
        TextureDocument::Lut { .. } => "lut",
        TextureDocument::Checkerboard { .. } => "checkerboard",
        TextureDocument::Gltf { .. } => "gltf",
    }
}

pub(super) fn texture_dimension(texture: &TextureDocument) -> &'static str {
    match texture.view_dimension() {
        wgpu::TextureViewDimension::D1 => "1d",
        wgpu::TextureViewDimension::D2 => "2d",
        wgpu::TextureViewDimension::D2Array => "2d_array",
        wgpu::TextureViewDimension::Cube => "cube",
        wgpu::TextureViewDimension::CubeArray => "cube_array",
        wgpu::TextureViewDimension::D3 => "3d",
    }
}

fn bounded(value: f32, min: f32, max: f32, field: &str) -> Result<()> {
    if !(min..=max).contains(&value) {
        return Err(invalid(format!(
            "{field} must be finite and within {min}..={max}"
        )));
    }
    Ok(())
}

fn rotation(value: f32) -> Result<()> {
    bounded(
        value,
        -std::f32::consts::TAU,
        std::f32::consts::TAU,
        "rotation_radians",
    )
}

fn color(value: &[f32; 4]) -> Result<()> {
    for component in value {
        bounded(*component, 0.0, 1.0, "background RGBA")?;
    }
    Ok(())
}

fn require_texture_2d(document: &SceneDocument, id: &str) -> Result<()> {
    if id.trim().is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        return Err(invalid("texture_id must be a valid stable asset ID"));
    }
    let Some(AssetDocument::Texture(texture)) = document.assets.get(id) else {
        return Err(invalid(
            "texture_id must identify an existing texture in query kind textures; paths and imports are not accepted",
        ));
    };
    if texture.view_dimension() != wgpu::TextureViewDimension::D2 {
        return Err(invalid(
            "these appearance tools accept only registered 2D textures; cubemaps, arrays and 3D LUTs are not supported",
        ));
    }
    Ok(())
}

fn require_nonprocedural(document: &SceneDocument) -> Result<()> {
    if matches!(
        document.settings.background,
        BackgroundDocument::Procedural { .. }
    ) {
        return Err(invalid(
            "Procedural sky supplies background and IBL. Disable procedural sky in the editor first; these tools do not edit sky or silently override it.",
        ));
    }
    Ok(())
}

pub(super) fn set_environment_lighting(
    document: &mut SceneDocument,
    ambient: [f32; 3],
    intensity: f32,
    rotation_radians: f32,
) -> Result<()> {
    for component in ambient {
        bounded(component, 0.0, 1.0e6, "ambient linear RGB")?;
    }
    bounded(intensity, 0.0, 1.0e6, "IBL intensity")?;
    rotation(rotation_radians)?;
    let environment = &mut document.settings.environment;
    environment.ambient = ambient;
    environment.intensity = intensity;
    environment.rotation = rotation_radians;
    document.settings.validate()
}

pub(super) fn set_ibl_texture(
    document: &mut SceneDocument,
    texture_id: Option<String>,
) -> Result<()> {
    if let Some(id) = &texture_id {
        require_nonprocedural(document)?;
        require_environment(document, id)?;
    }
    document.settings.environment.texture = texture_id;
    document.validate()
}

fn require_environment(document: &SceneDocument, id: &str) -> Result<()> {
    if !crate::assets::library::environment::is_environment_asset(document, id) {
        return Err(invalid(
            "texture_id must identify an Environment asset (2D panorama or cubemap), or an existing legacy environment binding; ordinary textures and model dependencies are not environment maps",
        ));
    }
    Ok(())
}

pub(super) fn set_background(
    document: &mut SceneDocument,
    background: BackgroundParameters,
) -> Result<()> {
    require_nonprocedural(document)?;
    // Synchronize fields consumed by the requested mode. Gradient color is
    // multiplied by intensity in skybox.wgsl, so reset any previous HDR gain.
    // Hardware-cleared solid color does not consume intensity; retain it there.
    match background {
        BackgroundParameters::Color { color: value } => {
            color(&value)?;
            document.settings.background = BackgroundDocument::Color { color: value };
            document.settings.background_uniforms.color_top = value;
        }
        BackgroundParameters::Gradient { top, bottom } => {
            color(&top)?;
            color(&bottom)?;
            document.settings.background = BackgroundDocument::Gradient { top, bottom };
            document.settings.background_uniforms.color_top = top;
            document.settings.background_uniforms.color_bottom = bottom;
            document.settings.background_uniforms.intensity = 1.0;
        }
        BackgroundParameters::Texture {
            texture_id,
            mapping,
            intensity,
            rotation_radians,
        } => {
            if mapping == BackgroundTextureMapping::Planar {
                require_texture_2d(document, &texture_id)?;
            } else {
                require_environment(document, &texture_id)?;
            }
            bounded(intensity, 0.0, 1.0e6, "background intensity")?;
            rotation(rotation_radians)?;
            document.settings.background = BackgroundDocument::Texture {
                texture: texture_id,
                mapping: match mapping {
                    BackgroundTextureMapping::Equirectangular => {
                        BackgroundMappingDocument::Equirectangular
                    }
                    BackgroundTextureMapping::Planar => BackgroundMappingDocument::Planar,
                    BackgroundTextureMapping::Cube => BackgroundMappingDocument::Cube,
                },
                rotation: rotation_radians,
                intensity,
            };
            document.settings.background_uniforms.intensity = intensity;
            document.settings.background_uniforms.rotation = rotation_radians;
        }
    }
    document.validate()
}

pub(super) fn set_tone_mapping(
    document: &mut SceneDocument,
    parameters: &ToneMappingParameters,
) -> Result<()> {
    bounded(parameters.exposure, 0.0, 1.0e6, "exposure multiplier")?;
    bounded(parameters.gamma, 0.01, 10.0, "gamma")?;
    bounded(parameters.contrast, 0.0, 10.0, "contrast")?;
    bounded(parameters.saturation, 0.0, 10.0, "saturation")?;
    let tone = &mut document.settings.tone_mapping;
    tone.mode = parameters.mode;
    tone.exposure = parameters.exposure;
    tone.gamma = parameters.gamma;
    tone.contrast = parameters.contrast;
    tone.saturation = parameters.saturation;
    document.settings.validate()
}

pub(super) fn set_bloom(document: &mut SceneDocument, parameters: &BloomParameters) -> Result<()> {
    bounded(parameters.strength, 0.0, 100.0, "bloom strength")?;
    bounded(parameters.radius, 0.0, 1.0, "bloom radius")?;
    let bloom = &mut document.settings.bloom;
    bloom.enabled = parameters.enabled;
    bloom.strength = parameters.strength;
    bloom.radius = parameters.radius;
    document.settings.validate()
}
