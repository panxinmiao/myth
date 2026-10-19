//! Stable, authored component values. Runtime UUIDs, GPU buffers, temporal
//! history, frame counters and viewport-dependent values are reconstructed.
//! Texture references are logical document IDs; GPU attachments cannot be saved.

use glam::{Vec3, Vec4};
use myth_resources::fxaa::{FxaaQuality, FxaaSettings};
use myth_resources::ssgi::SsgiQuality;
use myth_resources::ssr::SsrQuality;
use myth_resources::taa::TaaSettings;
use myth_resources::texture::TextureSource;
use myth_resources::tone_mapping::{AgxLook, ToneMappingMode};
use myth_resources::{AntiAliasingMode, TextureHandle};
use myth_scene::{
    BackgroundMapping, BackgroundMode, Camera, Light, LightKind, ProceduralSkyParams,
    ProjectionType, Scene, ShadowConfig, ShadowFilter,
};
use serde::{Deserialize, Serialize};

use crate::{Result, SceneIoError};

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(SceneIoError::Invalid(message.into()))
    }
}

fn finite(values: &[f32], field: &str) -> Result<()> {
    require(
        values.iter().all(|v| v.is_finite()),
        &format!("{field} must contain only finite numbers"),
    )
}

fn capture_texture(
    source: TextureSource,
    resolver: &mut impl FnMut(TextureHandle) -> Result<String>,
) -> Result<String> {
    match source {
        TextureSource::Asset(handle) => {
            let id = resolver(handle)?;
            require(!id.trim().is_empty(), "texture ID must not be empty")?;
            Ok(id)
        }
        TextureSource::Attachment(..) => Err(SceneIoError::Unsupported(
            "GPU texture attachments have no persistent asset identity".into(),
        )),
    }
}

fn optional_texture(
    source: Option<TextureSource>,
    resolver: &mut impl FnMut(TextureHandle) -> Result<String>,
) -> Result<Option<String>> {
    source
        .map(|source| capture_texture(source, resolver))
        .transpose()
}

fn resolve_texture(
    id: Option<&str>,
    resolver: &mut impl FnMut(&str) -> Result<TextureHandle>,
) -> Result<Option<TextureSource>> {
    id.map(|id| resolver(id).map(TextureSource::Asset))
        .transpose()
}

macro_rules! enum_document {
    ($name:ident, $runtime:ident, [$($variant:ident),+ $(,)?]) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name { $($variant),+ }
        impl From<$runtime> for $name {
            fn from(value: $runtime) -> Self { match value { $($runtime::$variant => Self::$variant),+ } }
        }
        impl From<$name> for $runtime {
            fn from(value: $name) -> Self { match value { $($name::$variant => Self::$variant),+ } }
        }
    };
}

enum_document!(
    ProjectionDocument,
    ProjectionType,
    [Perspective, Orthographic]
);
enum_document!(FxaaQualityDocument, FxaaQuality, [Low, Medium, High]);
enum_document!(ShadowFilterDocument, ShadowFilter, [Pcf, Pcss]);
enum_document!(
    BackgroundMappingDocument,
    BackgroundMapping,
    [Cube, Equirectangular, Planar]
);
enum_document!(
    SsgiQualityDocument,
    SsgiQuality,
    [Low, Medium, High, Ultra, Custom]
);
enum_document!(
    SsrQualityDocument,
    SsrQuality,
    [Low, Medium, High, Ultra, Custom]
);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum AntiAliasingDocument {
    None,
    Fxaa {
        quality: FxaaQualityDocument,
    },
    Msaa {
        samples: u32,
    },
    MsaaFxaa {
        samples: u32,
        quality: FxaaQualityDocument,
    },
    Taa {
        feedback_weight: f32,
        sharpen_intensity: f32,
    },
    TaaFxaa {
        feedback_weight: f32,
        sharpen_intensity: f32,
        quality: FxaaQualityDocument,
    },
}

impl AntiAliasingDocument {
    fn from_runtime(value: AntiAliasingMode) -> Self {
        match value {
            AntiAliasingMode::None => Self::None,
            AntiAliasingMode::FXAA(f) => Self::Fxaa {
                quality: f.quality.into(),
            },
            AntiAliasingMode::MSAA(samples) => Self::Msaa { samples },
            AntiAliasingMode::MSAA_FXAA(samples, f) => Self::MsaaFxaa {
                samples,
                quality: f.quality.into(),
            },
            AntiAliasingMode::TAA(t) => Self::Taa {
                feedback_weight: t.feedback_weight,
                sharpen_intensity: t.sharpen_intensity,
            },
            AntiAliasingMode::TAA_FXAA(t, f) => Self::TaaFxaa {
                feedback_weight: t.feedback_weight,
                sharpen_intensity: t.sharpen_intensity,
                quality: f.quality.into(),
            },
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Msaa { samples } | Self::MsaaFxaa { samples, .. } => require(
                matches!(samples, 1 | 2 | 4 | 8 | 16),
                "MSAA samples must be 1, 2, 4, 8 or 16",
            ),
            Self::Taa {
                feedback_weight,
                sharpen_intensity,
            }
            | Self::TaaFxaa {
                feedback_weight,
                sharpen_intensity,
                ..
            } => require(
                (0.0..=1.0).contains(feedback_weight) && (0.0..=1.0).contains(sharpen_intensity),
                "TAA feedback and sharpening must be finite and within 0..=1",
            ),
            _ => Ok(()),
        }
    }

    fn to_runtime(&self) -> AntiAliasingMode {
        match *self {
            Self::None => AntiAliasingMode::None,
            Self::Fxaa { quality } => AntiAliasingMode::FXAA(FxaaSettings {
                quality: quality.into(),
            }),
            Self::Msaa { samples } => AntiAliasingMode::MSAA(samples),
            Self::MsaaFxaa { samples, quality } => AntiAliasingMode::MSAA_FXAA(
                samples,
                FxaaSettings {
                    quality: quality.into(),
                },
            ),
            Self::Taa {
                feedback_weight,
                sharpen_intensity,
            } => AntiAliasingMode::TAA(TaaSettings {
                feedback_weight,
                sharpen_intensity,
            }),
            Self::TaaFxaa {
                feedback_weight,
                sharpen_intensity,
                quality,
            } => AntiAliasingMode::TAA_FXAA(
                TaaSettings {
                    feedback_weight,
                    sharpen_intensity,
                },
                FxaaSettings {
                    quality: quality.into(),
                },
            ),
        }
    }
}

#[cfg(feature = "debug_view")]
enum_document!(
    DebugViewModeDocument,
    DebugViewMode,
    [
        None,
        SSAO,
        Normal,
        Velocity,
        Depth,
        ClusterHeatmap,
        SsgiRaw,
        SsgiDenoised,
        SsrRaw,
        SsrResolved,
        SsrTraceDiagnostic,
        SsrTraceState,
        Albedo,
        Roughness,
        Metalness
    ]
);
#[cfg(feature = "debug_view")]
use myth_scene::DebugViewMode;

#[cfg(feature = "debug_view")]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DebugViewDocument {
    pub mode: DebugViewModeDocument,
    pub custom_scale: f32,
}

/// Camera projection and AA authoring state. `far: None` represents positive
/// infinity for perspective cameras, without encoding non-JSON numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraDocument {
    pub name: String,
    pub projection: ProjectionDocument,
    pub fov_radians: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: Option<f32>,
    pub ortho_size: f32,
    pub anti_aliasing: AntiAliasingDocument,
    #[cfg(feature = "debug_view")]
    pub debug_view: DebugViewDocument,
}

impl CameraDocument {
    pub fn from_runtime(camera: &Camera) -> Result<Self> {
        let value = Self {
            name: camera.name.to_string(),
            projection: camera.projection_type().into(),
            fov_radians: camera.fov(),
            aspect: camera.aspect(),
            near: camera.near(),
            far: if camera.far() == f32::INFINITY {
                None
            } else {
                Some(camera.far())
            },
            ortho_size: camera.ortho_size(),
            anti_aliasing: AntiAliasingDocument::from_runtime(camera.aa_mode),
            #[cfg(feature = "debug_view")]
            debug_view: DebugViewDocument {
                mode: camera.debug_view.mode.into(),
                custom_scale: camera.debug_view.custom_scale,
            },
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<()> {
        finite(
            &[self.fov_radians, self.aspect, self.near, self.ortho_size],
            "camera projection",
        )?;
        require(
            self.fov_radians > 0.0 && self.fov_radians < std::f32::consts::PI,
            "camera FOV must be within (0, pi)",
        )?;
        require(
            self.aspect > 0.0 && self.ortho_size > 0.0,
            "camera aspect and orthographic size must be positive",
        )?;
        require(
            self.projection != ProjectionDocument::Perspective || self.near > 0.0,
            "perspective camera near plane must be positive",
        )?;
        if let Some(far) = self.far {
            require(
                far.is_finite() && far > self.near,
                "camera far plane must be finite and greater than near",
            )?;
        }
        require(
            self.far.is_some() || self.projection == ProjectionDocument::Perspective,
            "orthographic camera requires a finite far plane",
        )?;
        self.anti_aliasing.validate()?;
        #[cfg(feature = "debug_view")]
        finite(&[self.debug_view.custom_scale], "camera debug scale")?;
        Ok(())
    }

    pub fn to_runtime(&self) -> Result<Camera> {
        self.validate()?;
        let mut camera = match self.projection {
            ProjectionDocument::Perspective => {
                Camera::new_perspective(60.0, self.aspect, self.near)
            }
            ProjectionDocument::Orthographic => Camera::new_orthographic(
                self.ortho_size,
                self.aspect,
                self.near,
                self.far.expect("validated finite orthographic far"),
            ),
        };
        camera.name = self.name.clone().into();
        camera.set_fov(self.fov_radians);
        camera.set_ortho_size(self.ortho_size);
        camera.set_far(self.far.unwrap_or(f32::INFINITY));
        camera.set_aa_mode(self.anti_aliasing.to_runtime());
        #[cfg(feature = "debug_view")]
        {
            camera.debug_view = myth_scene::DebugViewSettings {
                mode: self.debug_view.mode.into(),
                custom_scale: self.debug_view.custom_scale,
            };
        }
        Ok(camera)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LightKindDocument {
    Directional,
    Point {
        range: f32,
    },
    Spot {
        range: f32,
        inner_cone: f32,
        outer_cone: f32,
    },
    RectArea {
        width: f32,
        height: f32,
        range: f32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowDocument {
    pub bias: f32,
    pub normal_bias: f32,
    pub map_size: u32,
    pub cascade_count: u32,
    pub cascade_split_lambda: f32,
    pub max_shadow_distance: f32,
    pub filter: ShadowFilterDocument,
    pub light_radius: f32,
    pub angular_radius: f32,
    pub blocker_samples: u32,
    pub filter_samples: u32,
    pub max_filter_radius: f32,
}

impl ShadowDocument {
    fn from_runtime(s: &ShadowConfig) -> Self {
        Self {
            bias: s.bias,
            normal_bias: s.normal_bias,
            map_size: s.map_size,
            cascade_count: s.cascade_count,
            cascade_split_lambda: s.cascade_split_lambda,
            max_shadow_distance: s.max_shadow_distance,
            filter: s.filter.into(),
            light_radius: s.light_radius,
            angular_radius: s.angular_radius,
            blocker_samples: s.blocker_samples,
            filter_samples: s.filter_samples,
            max_filter_radius: s.max_filter_radius,
        }
    }
    fn validate(&self) -> Result<()> {
        // Renderer sanitization is deliberately not applied: finite authored
        // values must survive saving even when extraction clamps them.
        finite(
            &[
                self.bias,
                self.normal_bias,
                self.cascade_split_lambda,
                self.max_shadow_distance,
                self.light_radius,
                self.angular_radius,
                self.max_filter_radius,
            ],
            "shadow settings",
        )
    }
    fn to_runtime(&self) -> ShadowConfig {
        ShadowConfig {
            bias: self.bias,
            normal_bias: self.normal_bias,
            map_size: self.map_size,
            cascade_count: self.cascade_count,
            cascade_split_lambda: self.cascade_split_lambda,
            max_shadow_distance: self.max_shadow_distance,
            filter: self.filter.into(),
            light_radius: self.light_radius,
            angular_radius: self.angular_radius,
            blocker_samples: self.blocker_samples,
            filter_samples: self.filter_samples,
            max_filter_radius: self.max_filter_radius,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightDocument {
    pub color: [f32; 3],
    pub intensity: f32,
    /// Point/spot falloff exponent. Missing values in older scenes retain
    /// range-only attenuation; 2.0 selects inverse-square attenuation.
    #[serde(default)]
    pub distance_decay: f32,
    pub flags: u32,
    pub kind: LightKindDocument,
    pub cast_shadows: bool,
    pub shadow: Option<ShadowDocument>,
}

impl LightDocument {
    pub fn from_runtime(light: &Light) -> Result<Self> {
        let kind = match &light.kind {
            LightKind::Directional(_) => LightKindDocument::Directional,
            LightKind::Point(p) => LightKindDocument::Point { range: p.range },
            LightKind::Spot(p) => LightKindDocument::Spot {
                range: p.range,
                inner_cone: p.inner_cone,
                outer_cone: p.outer_cone,
            },
            LightKind::RectArea(p) => LightKindDocument::RectArea {
                width: p.width,
                height: p.height,
                range: p.range,
            },
        };
        let value = Self {
            color: light.color.to_array(),
            intensity: light.intensity,
            distance_decay: light.distance_decay(),
            flags: light.flags,
            kind,
            cast_shadows: light.cast_shadows,
            shadow: light.shadow.as_ref().map(ShadowDocument::from_runtime),
        };
        value.validate()?;
        Ok(value)
    }
    pub fn validate(&self) -> Result<()> {
        finite(&self.color, "light color")?;
        finite(&[self.intensity], "light intensity")?;
        finite(&[self.distance_decay], "light distance decay")?;
        require(
            self.distance_decay >= 0.0,
            "light distance decay must be nonnegative",
        )?;
        match self.kind {
            LightKindDocument::Directional => {}
            LightKindDocument::Point { range } => finite(&[range], "point light range")?,
            LightKindDocument::Spot {
                range,
                inner_cone,
                outer_cone,
            } => finite(&[range, inner_cone, outer_cone], "spot light")?,
            LightKindDocument::RectArea {
                width,
                height,
                range,
            } => finite(&[width, height, range], "rectangular light")?,
        }
        if let Some(shadow) = &self.shadow {
            shadow.validate()?;
        }
        Ok(())
    }
    pub fn to_runtime(&self) -> Result<Light> {
        self.validate()?;
        let c = Vec3::from_array(self.color);
        let mut light = match self.kind {
            LightKindDocument::Directional => Light::new_directional(c, self.intensity),
            LightKindDocument::Point { range } => Light::new_point(c, self.intensity, range),
            LightKindDocument::Spot {
                range,
                inner_cone,
                outer_cone,
            } => Light::new_spot(c, self.intensity, range, inner_cone, outer_cone),
            LightKindDocument::RectArea {
                width,
                height,
                range,
            } => Light::new_rect_area(c, self.intensity, width, height, range),
        };
        light.flags = self.flags;
        light.set_distance_decay(self.distance_decay);
        light.cast_shadows = self.cast_shadows;
        light.shadow = self.shadow.as_ref().map(ShadowDocument::to_runtime);
        Ok(light)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentDocument {
    pub texture: Option<String>,
    pub intensity: f32,
    pub rotation: f32,
    pub ambient: [f32; 3],
    pub base_cube_size: u32,
    pub pmrem_size: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProceduralSkyDocument {
    pub sun_direction: [f32; 3],
    pub moon_direction: [f32; 3],
    pub star_axis: [f32; 3],
    pub sun_disk_size: f32,
    pub moon_disk_size: f32,
    pub sun_intensity: f32,
    pub moon_intensity: f32,
    pub rayleigh_scattering: [f32; 3],
    pub rayleigh_scale_height: f32,
    pub mie_scattering: f32,
    pub mie_absorption: f32,
    pub mie_scale_height: f32,
    pub mie_anisotropy: f32,
    pub ozone_absorption: [f32; 3],
    pub planet_radius: f32,
    pub atmosphere_radius: f32,
    pub moon_albedo_texture: Option<String>,
    pub starbox_texture: Option<String>,
    pub star_intensity: f32,
    pub star_rotation: f32,
}

impl ProceduralSkyDocument {
    fn capture(
        p: &ProceduralSkyParams,
        resolver: &mut impl FnMut(TextureHandle) -> Result<String>,
    ) -> Result<Self> {
        Ok(Self {
            sun_direction: p.sun_direction.to_array(),
            moon_direction: p.moon_direction.to_array(),
            star_axis: p.star_axis.to_array(),
            sun_disk_size: p.sun_disk_size,
            moon_disk_size: p.moon_disk_size,
            sun_intensity: p.sun_intensity,
            moon_intensity: p.moon_intensity,
            rayleigh_scattering: p.rayleigh_scattering.to_array(),
            rayleigh_scale_height: p.rayleigh_scale_height,
            mie_scattering: p.mie_scattering,
            mie_absorption: p.mie_absorption,
            mie_scale_height: p.mie_scale_height,
            mie_anisotropy: p.mie_anisotropy,
            ozone_absorption: p.ozone_absorption.to_array(),
            planet_radius: p.planet_radius,
            atmosphere_radius: p.atmosphere_radius,
            moon_albedo_texture: optional_texture(p.moon_albedo_texture, resolver)?,
            starbox_texture: optional_texture(p.starbox_texture, resolver)?,
            star_intensity: p.star_intensity,
            star_rotation: p.star_rotation,
        })
    }
    fn validate(&self) -> Result<()> {
        for values in [
            &self.sun_direction,
            &self.moon_direction,
            &self.star_axis,
            &self.rayleigh_scattering,
            &self.ozone_absorption,
        ] {
            finite(values, "procedural sky vector")?;
        }
        finite(
            &[
                self.sun_disk_size,
                self.moon_disk_size,
                self.sun_intensity,
                self.moon_intensity,
                self.rayleigh_scale_height,
                self.mie_scattering,
                self.mie_absorption,
                self.mie_scale_height,
                self.mie_anisotropy,
                self.planet_radius,
                self.atmosphere_radius,
                self.star_intensity,
                self.star_rotation,
            ],
            "procedural sky",
        )
    }
    fn to_runtime(
        &self,
        resolver: &mut impl FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<ProceduralSkyParams> {
        let mut p = ProceduralSkyParams::default();
        p.sun_direction = Vec3::from_array(self.sun_direction);
        p.moon_direction = Vec3::from_array(self.moon_direction);
        p.star_axis = Vec3::from_array(self.star_axis);
        p.sun_disk_size = self.sun_disk_size;
        p.moon_disk_size = self.moon_disk_size;
        p.sun_intensity = self.sun_intensity;
        p.moon_intensity = self.moon_intensity;
        p.rayleigh_scattering = Vec3::from_array(self.rayleigh_scattering);
        p.rayleigh_scale_height = self.rayleigh_scale_height;
        p.mie_scattering = self.mie_scattering;
        p.mie_absorption = self.mie_absorption;
        p.mie_scale_height = self.mie_scale_height;
        p.mie_anisotropy = self.mie_anisotropy;
        p.ozone_absorption = Vec3::from_array(self.ozone_absorption);
        p.planet_radius = self.planet_radius;
        p.atmosphere_radius = self.atmosphere_radius;
        p.moon_albedo_texture = resolve_texture(self.moon_albedo_texture.as_deref(), resolver)?;
        p.starbox_texture = resolve_texture(self.starbox_texture.as_deref(), resolver)?;
        p.star_intensity = self.star_intensity;
        p.star_rotation = self.star_rotation;
        Ok(p)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackgroundDocument {
    Color {
        color: [f32; 4],
    },
    Gradient {
        top: [f32; 4],
        bottom: [f32; 4],
    },
    Texture {
        texture: String,
        rotation: f32,
        intensity: f32,
        mapping: BackgroundMappingDocument,
    },
    Procedural {
        sky: ProceduralSkyDocument,
    },
}

impl BackgroundDocument {
    fn capture(
        mode: &BackgroundMode,
        resolver: &mut impl FnMut(TextureHandle) -> Result<String>,
    ) -> Result<Self> {
        Ok(match mode {
            BackgroundMode::Color(c) => Self::Color {
                color: c.to_array(),
            },
            BackgroundMode::Gradient { top, bottom } => Self::Gradient {
                top: top.to_array(),
                bottom: bottom.to_array(),
            },
            BackgroundMode::Texture {
                source,
                rotation,
                intensity,
                mapping,
            } => Self::Texture {
                texture: capture_texture(*source, resolver)?,
                rotation: *rotation,
                intensity: *intensity,
                mapping: (*mapping).into(),
            },
            BackgroundMode::Procedural(p) => Self::Procedural {
                sky: ProceduralSkyDocument::capture(p, resolver)?,
            },
        })
    }
    fn validate(&self) -> Result<()> {
        match self {
            Self::Color { color } => finite(color, "background color"),
            Self::Gradient { top, bottom } => {
                finite(top, "gradient top")?;
                finite(bottom, "gradient bottom")
            }
            Self::Texture {
                rotation,
                intensity,
                texture,
                ..
            } => {
                require(
                    !texture.trim().is_empty(),
                    "background texture ID must not be empty",
                )?;
                finite(&[*rotation, *intensity], "background texture")
            }
            Self::Procedural { sky } => sky.validate(),
        }
    }
    fn to_runtime(
        &self,
        resolver: &mut impl FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<BackgroundMode> {
        Ok(match self {
            Self::Color { color } => BackgroundMode::Color(Vec4::from_array(*color)),
            Self::Gradient { top, bottom } => BackgroundMode::Gradient {
                top: Vec4::from_array(*top),
                bottom: Vec4::from_array(*bottom),
            },
            Self::Texture {
                texture,
                rotation,
                intensity,
                mapping,
            } => BackgroundMode::Texture {
                source: resolver(texture)?.into(),
                rotation: *rotation,
                intensity: *intensity,
                mapping: (*mapping).into(),
            },
            Self::Procedural { sky } => BackgroundMode::Procedural(sky.to_runtime(resolver)?),
        })
    }
}

/// These public skybox parameters can be edited independently of the mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackgroundUniformsDocument {
    pub color_top: [f32; 4],
    pub color_bottom: [f32; 4],
    pub rotation: f32,
    pub intensity: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMappingDocumentMode {
    Linear,
    Neutral,
    Reinhard,
    Cineon,
    AcesFilmic,
    AgxNone,
    AgxPunchy,
}

impl From<ToneMappingMode> for ToneMappingDocumentMode {
    fn from(value: ToneMappingMode) -> Self {
        match value {
            ToneMappingMode::Linear => Self::Linear,
            ToneMappingMode::Neutral => Self::Neutral,
            ToneMappingMode::Reinhard => Self::Reinhard,
            ToneMappingMode::Cineon => Self::Cineon,
            ToneMappingMode::ACESFilmic => Self::AcesFilmic,
            ToneMappingMode::AgX(AgxLook::None) => Self::AgxNone,
            ToneMappingMode::AgX(AgxLook::Punchy) => Self::AgxPunchy,
        }
    }
}
impl From<ToneMappingDocumentMode> for ToneMappingMode {
    fn from(value: ToneMappingDocumentMode) -> Self {
        match value {
            ToneMappingDocumentMode::Linear => Self::Linear,
            ToneMappingDocumentMode::Neutral => Self::Neutral,
            ToneMappingDocumentMode::Reinhard => Self::Reinhard,
            ToneMappingDocumentMode::Cineon => Self::Cineon,
            ToneMappingDocumentMode::AcesFilmic => Self::ACESFilmic,
            ToneMappingDocumentMode::AgxNone => Self::AgX(AgxLook::None),
            ToneMappingDocumentMode::AgxPunchy => Self::AgX(AgxLook::Punchy),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneMappingDocument {
    pub mode: ToneMappingDocumentMode,
    pub exposure: f32,
    pub gamma: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub chromatic_aberration: f32,
    pub film_grain: f32,
    pub lut_texture: Option<String>,
    pub lut_contribution: f32,
    pub vignette_color: [f32; 3],
    pub vignette_intensity: f32,
    pub vignette_smoothness: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BloomDocument {
    pub enabled: bool,
    pub strength: f32,
    pub radius: f32,
    pub max_mip_levels: u32,
    pub karis_average: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsaoDocument {
    pub enabled: bool,
    pub radius: f32,
    pub bias: f32,
    pub intensity: f32,
    pub sample_count: u32,
    /// Full authored kernel, including custom samples. Pixel noise scale and
    /// frame index are runtime state and are not saved.
    pub samples: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsgiDocument {
    pub enabled: bool,
    pub quality: SsgiQualityDocument,
    pub ray_params: [f32; 4],
    pub reprojection_params: [f32; 4],
    pub lighting_params: [f32; 4],
    pub merge_params: [f32; 4],
    pub clamp_gamma: f32,
    pub firefly_luma_limit: f32,
    pub max_steps: u32,
    pub checkerboard_enabled: u32,
    pub atrous_passes: u32,
    pub atrous_step_size: u32,
    pub thickness_heuristic_enabled: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsrDocument {
    pub enabled: bool,
    pub quality: SsrQualityDocument,
    pub ray_params: [f32; 4],
    pub reprojection_params: [f32; 4],
    pub fade_params: [f32; 4],
    pub shading_params: [f32; 4],
    pub variance_gamma: f32,
    pub firefly_luma_limit: f32,
    pub max_steps: u32,
    pub spatial_filter_enabled: u32,
    pub spatial_radius: u32,
    pub half_resolution_enabled: u32,
}

/// Scene authoring settings, independent of renderer device configuration.
/// Screen-space resolution, camera-near overrides and temporal flags are reset.
/// Reserved GPU lanes must remain zero; custom values fail capture explicitly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSettingsDocument {
    pub environment: EnvironmentDocument,
    pub background: BackgroundDocument,
    pub background_uniforms: BackgroundUniformsDocument,
    pub tone_mapping: ToneMappingDocument,
    pub bloom: BloomDocument,
    pub ssao: SsaoDocument,
    pub ssgi: SsgiDocument,
    pub ssr: SsrDocument,
    pub ssss_enabled: bool,
}

impl Default for SceneSettingsDocument {
    fn default() -> Self {
        Self::capture(&Scene::new(), |_| {
            Err(SceneIoError::Invalid(
                "default scene unexpectedly references a texture".into(),
            ))
        })
        .expect("default scene settings are finite and have no texture dependencies")
    }
}

impl SceneSettingsDocument {
    pub fn capture(
        scene: &Scene,
        mut texture_ref: impl FnMut(TextureHandle) -> Result<String>,
    ) -> Result<Self> {
        let env = &scene.environment;
        let bg = scene.background.uniforms.read();
        let tm = scene.tone_mapping.uniforms();
        let ao = scene.ssao.uniforms();
        let gi = scene.ssgi.uniforms();
        let ssr = scene.ssr.uniforms();
        if gi.temporal_params.w != 0.0
            || gi.denoise_params.w != 0
            || ssr.temporal_params.w != 0.0
            || ssr.denoise_params.z != 0
            || ssr.denoise_params.w != 0
        {
            return Err(SceneIoError::Unsupported(
                "nonzero reserved SSGI/SSR uniform lanes cannot be saved".into(),
            ));
        }
        let value = Self {
            environment: EnvironmentDocument {
                texture: optional_texture(env.source_env_map, &mut texture_ref)?,
                intensity: env.intensity,
                rotation: env.rotation,
                ambient: env.ambient.to_array(),
                base_cube_size: env.map_config.base_cube_size,
                pmrem_size: env.map_config.pmrem_size,
            },
            background: BackgroundDocument::capture(scene.background.mode(), &mut texture_ref)?,
            background_uniforms: BackgroundUniformsDocument {
                color_top: bg.color_top.to_array(),
                color_bottom: bg.color_bottom.to_array(),
                rotation: bg.rotation,
                intensity: bg.intensity,
            },
            tone_mapping: ToneMappingDocument {
                mode: scene.tone_mapping.mode.into(),
                exposure: tm.exposure,
                gamma: tm.gamma,
                contrast: tm.contrast,
                saturation: tm.saturation,
                chromatic_aberration: tm.chromatic_aberration,
                film_grain: tm.film_grain,
                lut_texture: scene
                    .tone_mapping
                    .lut_texture
                    .map(|h| capture_texture(h.into(), &mut texture_ref))
                    .transpose()?,
                lut_contribution: tm.lut_contribution,
                vignette_color: tm.vignette_color.to_array(),
                vignette_intensity: tm.vignette_intensity,
                vignette_smoothness: tm.vignette_smoothness,
            },
            bloom: BloomDocument {
                enabled: scene.bloom.enabled,
                strength: scene.bloom.strength(),
                radius: scene.bloom.radius(),
                max_mip_levels: scene.bloom.max_mip_levels(),
                karis_average: scene.bloom.karis_average,
            },
            ssao: SsaoDocument {
                enabled: scene.ssao.enabled,
                radius: ao.radius,
                bias: ao.bias,
                intensity: ao.intensity,
                sample_count: ao.sample_count,
                samples: (0..64).map(|i| ao.samples[i].to_array()).collect(),
            },
            ssgi: SsgiDocument {
                enabled: scene.ssgi.enabled,
                quality: scene.ssgi.quality().into(),
                ray_params: gi.ray_params.to_array(),
                reprojection_params: gi.reprojection_params.to_array(),
                lighting_params: gi.lighting_params.to_array(),
                merge_params: gi.merge_params.to_array(),
                clamp_gamma: gi.temporal_params.x,
                firefly_luma_limit: gi.temporal_params.y,
                max_steps: gi.frame_params.y,
                checkerboard_enabled: gi.frame_params.z,
                atrous_passes: gi.denoise_params.x,
                atrous_step_size: gi.denoise_params.y,
                thickness_heuristic_enabled: gi.denoise_params.z,
            },
            ssr: SsrDocument {
                enabled: scene.ssr.enabled,
                quality: scene.ssr.quality().into(),
                ray_params: ssr.ray_params.to_array(),
                reprojection_params: ssr.reprojection_params.to_array(),
                fade_params: ssr.fade_params.to_array(),
                shading_params: ssr.shading_params.to_array(),
                variance_gamma: ssr.temporal_params.x,
                firefly_luma_limit: ssr.temporal_params.y,
                max_steps: ssr.frame_params.y,
                spatial_filter_enabled: ssr.frame_params.z,
                spatial_radius: ssr.denoise_params.x,
                half_resolution_enabled: ssr.denoise_params.y,
            },
            ssss_enabled: scene.ssss.enabled,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<()> {
        finite(&self.environment.ambient, "environment ambient")?;
        finite(
            &[self.environment.intensity, self.environment.rotation],
            "environment",
        )?;
        require(
            self.environment.base_cube_size > 0 && self.environment.pmrem_size > 0,
            "environment map sizes must be positive",
        )?;
        self.background.validate()?;
        finite(&self.background_uniforms.color_top, "skybox top")?;
        finite(&self.background_uniforms.color_bottom, "skybox bottom")?;
        finite(
            &[
                self.background_uniforms.rotation,
                self.background_uniforms.intensity,
            ],
            "skybox parameters",
        )?;
        let t = &self.tone_mapping;
        finite(
            &[
                t.exposure,
                t.gamma,
                t.contrast,
                t.saturation,
                t.chromatic_aberration,
                t.film_grain,
                t.lut_contribution,
                t.vignette_intensity,
                t.vignette_smoothness,
            ],
            "tone mapping",
        )?;
        finite(&t.vignette_color, "vignette color")?;
        finite(&[self.bloom.strength, self.bloom.radius], "bloom")?;
        require(
            (1..=16).contains(&self.bloom.max_mip_levels),
            "bloom mip count must be within 1..=16",
        )?;
        finite(
            &[self.ssao.radius, self.ssao.bias, self.ssao.intensity],
            "SSAO",
        )?;
        require(
            (1..=64).contains(&self.ssao.sample_count) && self.ssao.samples.len() == 64,
            "SSAO needs 64 kernel entries and sample count within 1..=64",
        )?;
        for sample in &self.ssao.samples {
            finite(sample, "SSAO kernel")?;
        }
        let g = &self.ssgi;
        let r = &self.ssr;
        for v in [
            &g.ray_params,
            &g.reprojection_params,
            &g.lighting_params,
            &g.merge_params,
            &r.ray_params,
            &r.reprojection_params,
            &r.fade_params,
            &r.shading_params,
        ] {
            finite(v, "screen-space effect parameters")?;
        }
        finite(
            &[
                g.clamp_gamma,
                g.firefly_luma_limit,
                r.variance_gamma,
                r.firefly_luma_limit,
            ],
            "screen-space temporal tuning",
        )?;
        for id in self.texture_references() {
            require(!id.trim().is_empty(), "texture ID must not be empty")?;
        }
        Ok(())
    }

    /// All logical references used by the scene settings, for document-level
    /// dependency validation before runtime construction.
    #[must_use]
    pub fn texture_references(&self) -> Vec<&str> {
        let mut ids = Vec::new();
        if let Some(id) = &self.environment.texture {
            ids.push(id.as_str());
        }
        if let Some(id) = &self.tone_mapping.lut_texture {
            ids.push(id.as_str());
        }
        match &self.background {
            BackgroundDocument::Texture { texture, .. } => ids.push(texture.as_str()),
            BackgroundDocument::Procedural { sky } => {
                if let Some(id) = &sky.moon_albedo_texture {
                    ids.push(id.as_str());
                }
                if let Some(id) = &sky.starbox_texture {
                    ids.push(id.as_str());
                }
            }
            _ => {}
        }
        ids
    }

    /// Resolves all dependencies before mutating `scene`, so validation or a
    /// missing texture cannot leave partially applied scene settings.
    pub fn apply(
        &self,
        scene: &mut Scene,
        mut texture: impl FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<()> {
        self.validate()?;
        let env_texture = resolve_texture(self.environment.texture.as_deref(), &mut texture)?;
        let background = self.background.to_runtime(&mut texture)?;
        let lut = self
            .tone_mapping
            .lut_texture
            .as_deref()
            .map(&mut texture)
            .transpose()?;
        let env = &mut scene.environment;
        env.set_env_map(env_texture);
        env.intensity = self.environment.intensity;
        env.rotation = self.environment.rotation;
        env.ambient = Vec3::from_array(self.environment.ambient);
        env.set_base_cube_size(self.environment.base_cube_size);
        env.set_pmrem_size(self.environment.pmrem_size);
        scene.background.set_mode(background);
        {
            let mut u = scene.background.uniforms.write();
            u.color_top = Vec4::from_array(self.background_uniforms.color_top);
            u.color_bottom = Vec4::from_array(self.background_uniforms.color_bottom);
            u.rotation = self.background_uniforms.rotation;
            u.intensity = self.background_uniforms.intensity;
        }
        let t = &self.tone_mapping;
        scene.tone_mapping.mode = t.mode.into();
        scene.tone_mapping.lut_texture = lut;
        {
            let mut u = scene.tone_mapping.uniforms_mut();
            u.exposure = t.exposure;
            u.gamma = t.gamma;
            u.contrast = t.contrast;
            u.saturation = t.saturation;
            u.chromatic_aberration = t.chromatic_aberration;
            u.film_grain = t.film_grain;
            u.lut_contribution = t.lut_contribution;
            u.vignette_color = Vec3::from_array(t.vignette_color);
            u.vignette_intensity = t.vignette_intensity;
            u.vignette_smoothness = t.vignette_smoothness;
        }
        scene.bloom.enabled = self.bloom.enabled;
        scene.bloom.karis_average = self.bloom.karis_average;
        scene.bloom.set_max_mip_levels(self.bloom.max_mip_levels);
        scene.bloom.upsample_uniforms.write().filter_radius = self.bloom.radius;
        scene.bloom.composite_uniforms.write().bloom_strength = self.bloom.strength;
        scene.ssao = myth_resources::ssao::SsaoSettings::default();
        scene.ssao.enabled = self.ssao.enabled;
        {
            let mut u = scene.ssao.uniforms_mut();
            u.radius = self.ssao.radius;
            u.bias = self.ssao.bias;
            u.intensity = self.ssao.intensity;
            u.sample_count = self.ssao.sample_count;
            for (i, sample) in self.ssao.samples.iter().enumerate() {
                u.samples[i] = Vec4::from_array(*sample);
            }
        }
        // Set the named quality first, then restore exact authored payload
        // through the public buffer without relabeling it as Custom.
        scene.ssgi = myth_resources::ssgi::SsgiSettings::default();
        scene.ssgi.set_quality(self.ssgi.quality.into());
        scene.ssgi.enabled = self.ssgi.enabled;
        {
            let g = &self.ssgi;
            let mut u = scene.ssgi.uniforms.write();
            u.ray_params = Vec4::from_array(g.ray_params);
            u.reprojection_params = Vec4::from_array(g.reprojection_params);
            u.lighting_params = Vec4::from_array(g.lighting_params);
            u.merge_params = Vec4::from_array(g.merge_params);
            u.temporal_params.x = g.clamp_gamma;
            u.temporal_params.y = g.firefly_luma_limit;
            u.frame_params.y = g.max_steps;
            u.frame_params.z = g.checkerboard_enabled;
            u.denoise_params.x = g.atrous_passes;
            u.denoise_params.y = g.atrous_step_size;
            u.denoise_params.z = g.thickness_heuristic_enabled;
        }
        scene.ssr = myth_resources::ssr::SsrSettings::default();
        scene.ssr.set_quality(self.ssr.quality.into());
        scene.ssr.enabled = self.ssr.enabled;
        {
            let r = &self.ssr;
            let mut u = scene.ssr.uniforms.write();
            u.ray_params = Vec4::from_array(r.ray_params);
            u.reprojection_params = Vec4::from_array(r.reprojection_params);
            u.fade_params = Vec4::from_array(r.fade_params);
            u.shading_params = Vec4::from_array(r.shading_params);
            u.temporal_params.x = r.variance_gamma;
            u.temporal_params.y = r.firefly_luma_limit;
            u.frame_params.y = r.max_steps;
            u.frame_params.z = r.spatial_filter_enabled;
            u.denoise_params.x = r.spatial_radius;
            u.denoise_params.y = r.half_resolution_enabled;
        }
        scene.ssss.enabled = self.ssss_enabled;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_capture(_: TextureHandle) -> Result<String> {
        panic!("unexpected texture")
    }
    fn no_resolve(_: &str) -> Result<TextureHandle> {
        panic!("unexpected texture")
    }

    #[test]
    fn authored_camera_round_trips_without_runtime_identity() {
        let mut camera = Camera::new_perspective(73.0, 1.7, 0.05);
        camera.set_ortho_size(17.0);
        camera.aa_mode = AntiAliasingMode::TAA_FXAA(
            TaaSettings {
                feedback_weight: 0.82,
                sharpen_intensity: 0.3,
            },
            FxaaSettings {
                quality: FxaaQuality::Low,
            },
        );
        let doc = CameraDocument::from_runtime(&camera).unwrap();
        assert_eq!(doc.far, None);
        let json = serde_json::to_string(&doc).unwrap();
        let decoded: CameraDocument = serde_json::from_str(&json).unwrap();
        let restored = decoded.to_runtime().unwrap();
        assert_eq!(CameraDocument::from_runtime(&restored).unwrap(), doc);
        assert_ne!(camera.uuid(), restored.uuid());
        let ortho = Camera::new_orthographic(7.0, 1.5, -10.0, 250.0);
        let doc = CameraDocument::from_runtime(&ortho).unwrap();
        assert_eq!(
            CameraDocument::from_runtime(&doc.to_runtime().unwrap()).unwrap(),
            doc
        );
    }

    #[test]
    fn all_light_kinds_preserve_authored_shadow_payload() {
        let lights = [
            Light::new_directional(Vec3::ONE, 2.0),
            Light::new_point(Vec3::ONE, 3.0, 0.0),
            Light::new_spot(Vec3::ONE, 4.0, 20.0, 0.2, 0.5),
            Light::new_rect_area(Vec3::ONE, 5.0, 3.0, 4.0, 25.0),
        ];
        for mut light in lights {
            light.flags = 0x12;
            light.cast_shadows = true;
            let shadow = light.shadow.as_mut().unwrap();
            shadow.filter = ShadowFilter::Pcss;
            shadow.blocker_samples = 90;
            shadow.bias = -0.04;
            let doc = LightDocument::from_runtime(&light).unwrap();
            let json = serde_json::to_string(&doc).unwrap();
            let decoded: LightDocument = serde_json::from_str(&json).unwrap();
            let restored = decoded.to_runtime().unwrap();
            assert_eq!(LightDocument::from_runtime(&restored).unwrap(), doc);
            assert_ne!(light.uuid(), restored.uuid());
        }
    }

    #[test]
    fn full_scene_settings_round_trip_and_reset_temporal_state() {
        let mut scene = Scene::new();
        let mut sky = ProceduralSkyParams::sunset();
        sky.moon_intensity = 2.3;
        sky.star_rotation = 0.75;
        scene.background.set_mode(BackgroundMode::Procedural(sky));
        scene.background.set_intensity(0.7);
        scene.environment.ambient = Vec3::new(0.1, 0.2, 0.3);
        scene.environment.rotation = 2.0;
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_film_grain(0.12);
        scene.bloom.enabled = true;
        scene.bloom.set_strength(0.1);
        scene.ssao.set_sample_count(13);
        scene.ssao.uniforms_mut().samples[63] = Vec4::splat(0.3);
        scene.ssgi.set_quality(SsgiQuality::Ultra);
        scene.ssgi.set_frame_index(91);
        scene.ssgi.set_history_flags(3);
        scene.ssr.set_quality(SsrQuality::Custom);
        scene.ssr.uniforms_mut().fade_params = Vec4::new(0.2, 0.8, -0.1, 0.3);
        scene.ssr.set_frame_index(65);
        scene.ssss.enabled = true;
        let doc = SceneSettingsDocument::capture(&scene, no_capture).unwrap();
        let json = serde_json::to_string(&doc).unwrap();
        let decoded: SceneSettingsDocument = serde_json::from_str(&json).unwrap();
        let mut restored = Scene::new();
        decoded.apply(&mut restored, no_resolve).unwrap();
        assert_eq!(
            SceneSettingsDocument::capture(&restored, no_capture).unwrap(),
            doc
        );
        assert_eq!(restored.ssgi.frame_index(), 0);
        assert_eq!(restored.ssgi.history_flags(), 0);
        assert_eq!(restored.ssr.uniforms().frame_params.x, 0);
    }

    #[test]
    fn invalid_data_and_unknown_fields_fail_before_application() {
        let mut scene = Scene::new();
        let before = SceneSettingsDocument::capture(&scene, no_capture).unwrap();
        let mut doc = before.clone();
        doc.ssao.samples.pop();
        assert!(doc.apply(&mut scene, no_resolve).is_err());
        assert_eq!(
            SceneSettingsDocument::capture(&scene, no_capture).unwrap(),
            before
        );
        let mut json = serde_json::to_value(&before).unwrap();
        json["bloom"]["unknown_field"] = true.into();
        assert!(serde_json::from_value::<SceneSettingsDocument>(json).is_err());
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.set_fov(f32::NAN);
        assert!(CameraDocument::from_runtime(&camera).is_err());
        scene.ssr.uniforms.write().temporal_params.w = 1.0;
        assert!(matches!(
            SceneSettingsDocument::capture(&scene, no_capture),
            Err(SceneIoError::Unsupported(_))
        ));
    }

    #[test]
    fn unresolved_texture_does_not_partially_apply_settings() {
        let mut scene = Scene::new();
        let before = SceneSettingsDocument::capture(&scene, no_capture).unwrap();
        let mut doc = before.clone();
        doc.environment.intensity = 9.0;
        doc.tone_mapping.lut_texture = Some("missing".into());
        assert!(
            doc.apply(&mut scene, |id| Err(SceneIoError::Invalid(format!(
                "missing {id}"
            ))))
            .is_err()
        );
        assert_eq!(
            SceneSettingsDocument::capture(&scene, no_capture).unwrap(),
            before
        );
    }

    #[test]
    fn logical_texture_ids_cover_environment_background_lut_and_sky() {
        let handle = TextureHandle::default();
        let mut scene = Scene::new();
        scene.environment.set_env_map(Some(handle));
        scene.tone_mapping.lut_texture = Some(handle);
        scene
            .background
            .set_mode(BackgroundMode::equirectangular(handle, 0.75));
        let capture = |_: TextureHandle| Ok("shared_texture".to_string());
        let doc = SceneSettingsDocument::capture(&scene, capture).unwrap();
        assert_eq!(doc.texture_references(), vec!["shared_texture"; 3]);
        let mut restored = Scene::new();
        doc.apply(&mut restored, |id| {
            assert_eq!(id, "shared_texture");
            Ok(handle)
        })
        .unwrap();
        assert_eq!(
            SceneSettingsDocument::capture(&restored, capture).unwrap(),
            doc
        );

        let mut sky = ProceduralSkyParams::default();
        sky.moon_albedo_texture = Some(handle.into());
        sky.starbox_texture = Some(handle.into());
        scene.background.set_mode(BackgroundMode::Procedural(sky));
        let doc = SceneSettingsDocument::capture(&scene, capture).unwrap();
        assert_eq!(doc.texture_references(), vec!["shared_texture"; 4]);
        doc.apply(&mut restored, |_| Ok(handle)).unwrap();
        assert_eq!(
            SceneSettingsDocument::capture(&restored, capture).unwrap(),
            doc
        );
    }
}
