//! File-owned Bistro lighting presets. Intensities are absolute engine values.

use myth::scene::light::{ShadowConfig, ShadowFilter};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightingScheme {
    pub schema_version: u32,
    pub id: u32,
    pub name: String,
    pub description: String,
    pub base_asset_sha256: String,
    /// Provenance only: every fixture intensity already includes this factor.
    pub source_light_scale: f32,
    pub local_shadow_budget: usize,
    pub fixtures: Vec<LightingFixture>,
    pub moon: MoonSettings,
    pub environment: EnvironmentSettings,
    pub sky: SkySettings,
    pub tone: ToneSettings,
    pub bloom: BloomSettings,
    pub ssao: SsaoSettings,
    pub ssr: SsrSettings,
    pub ssgi: SsgiSettings,
    pub fog: FogSettings,
    pub emissive: EmissiveSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightingFixture {
    pub name: String,
    pub kind: String,
    pub position: [f32; 3],
    pub color: [f32; 3],
    /// Absolute value; do not multiply by source_light_scale again.
    pub intensity: f32,
    pub range: f32,
    pub target: Option<[f32; 3]>,
    pub inner_cone: f32,
    pub outer_cone: f32,
    pub distance_decay: f32,
    pub cast_shadows: bool,
    pub shadow: ShadowSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowSettings {
    pub bias: f32,
    pub normal_bias: f32,
    pub map_size: u32,
    pub cascade_count: u32,
    pub cascade_split_lambda: f32,
    pub max_shadow_distance: f32,
    pub filter: String,
    pub light_radius: f32,
    pub angular_radius: f32,
    pub blocker_samples: u32,
    pub filter_samples: u32,
    pub max_filter_radius: f32,
}

impl ShadowSettings {
    pub fn config(&self) -> ShadowConfig {
        ShadowConfig {
            bias: self.bias,
            normal_bias: self.normal_bias,
            map_size: self.map_size,
            cascade_count: self.cascade_count,
            cascade_split_lambda: self.cascade_split_lambda,
            max_shadow_distance: self.max_shadow_distance,
            filter: if self.filter == "pcss" {
                ShadowFilter::Pcss
            } else {
                ShadowFilter::Pcf
            },
            light_radius: self.light_radius,
            angular_radius: self.angular_radius,
            blocker_samples: self.blocker_samples,
            filter_samples: self.filter_samples,
            max_filter_radius: self.max_filter_radius,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoonSettings {
    pub color: [f32; 3],
    pub intensity: f32,
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub cast_shadows: bool,
    pub shadow: ShadowSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentSettings {
    pub source: String,
    pub intensity: f32,
    pub ambient: [f32; 3],
    pub rotation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkySettings {
    pub top: [f32; 3],
    pub bottom: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneSettings {
    pub mode: String,
    pub exposure: f32,
    pub gamma: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette_intensity: f32,
    pub vignette_smoothness: f32,
    pub vignette_color: [f32; 3],
    pub film_grain: f32,
    pub chromatic_aberration: f32,
    pub lut_contribution: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BloomSettings {
    pub enabled: bool,
    pub strength: f32,
    pub radius: f32,
    pub max_mip_levels: u32,
    pub karis_average: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsaoSettings {
    pub enabled: bool,
    pub radius: f32,
    pub intensity: f32,
    pub bias: f32,
    pub sample_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsrSettings {
    pub enabled: bool,
    pub quality: String,
    pub ray_params: [f32; 4],
    pub reprojection_params: [f32; 4],
    pub fade_params: [f32; 4],
    pub shading_params: [f32; 4],
    pub temporal_params: [f32; 4],
    pub max_steps: u32,
    pub spatial_filter: bool,
    pub spatial_radius: u32,
    pub half_resolution: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsgiSettings {
    pub enabled: bool,
    pub quality: String,
    pub ray_params: [f32; 4],
    pub reprojection_params: [f32; 4],
    pub lighting_params: [f32; 4],
    pub temporal_params: [f32; 4],
    pub merge_params: [f32; 4],
    pub max_steps: u32,
    pub checkerboard: bool,
    pub atrous_passes: u32,
    pub atrous_step_size: u32,
    pub thickness_heuristic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FogSettings {
    pub density: f32,
    #[serde(default)]
    pub start_distance: f32,
    pub ground: f32,
    pub ambient: [f32; 3],
    pub height_falloff: f32,
    pub scattering_scale: f32,
    pub max_lights: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmissiveSettings {
    /// Scheme 1 restores the one-time runtime capture exactly. The material
    /// table additionally preserves the GLB's original factors/strengths.
    pub restore_original: bool,
    pub color_scale: [f32; 3],
    pub intensity_scale: f32,
    pub materials: Vec<EmissiveMaterial>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmissiveMaterial {
    pub name: String,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl LightingScheme {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let scheme: Self = serde_json::from_slice(&data)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        scheme
            .validate()
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(scheme)
    }

    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).expect("validated lighting scheme is serializable")
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.id == 0 || self.name.trim().is_empty() {
            return Err("Lighting requires schema_version 1, a positive id and a name".into());
        }
        if self.local_shadow_budget > 6 || self.fixtures.len() > 512 {
            return Err("Lighting exceeds the desktop budget (6 shadows / 512 fixtures)".into());
        }
        if self.environment.source != super::rig::ENV_FILE {
            return Err("Lighting environment.source must use the loaded Bistro HDR asset".into());
        }
        let mut names = HashSet::new();
        for fixture in &self.fixtures {
            if fixture.name.trim().is_empty() || !names.insert(fixture.name.as_str()) {
                return Err(format!("Duplicate or empty light name: {}", fixture.name));
            }
            if !matches!(fixture.kind.as_str(), "point" | "spot" | "directional") {
                return Err(format!("Unsupported light kind: {}", fixture.kind));
            }
            if !finite(&fixture.position)
                || !nonnegative(&fixture.color)
                || !nonnegative(&[fixture.intensity, fixture.distance_decay])
                || !finite(&[fixture.range, fixture.inner_cone, fixture.outer_cone])
                || fixture.range <= 0.0
                || fixture.inner_cone < 0.0
                || fixture.inner_cone > fixture.outer_cone
                || fixture.outer_cone >= 1.5707964
            {
                return Err(format!("Invalid light values: {}", fixture.name));
            }
            if let Some(target) = fixture.target {
                if !valid_target(fixture.position, target) {
                    return Err(format!("Invalid light target: {}", fixture.name));
                }
            } else if fixture.kind == "spot" {
                return Err(format!("Spot light needs a target: {}", fixture.name));
            }
            validate_shadow(&fixture.shadow)?;
        }
        validate_shadow(&self.moon.shadow)?;
        if !nonnegative(&self.moon.color)
            || !nonnegative(&[self.moon.intensity])
            || !valid_target(self.moon.position, self.moon.target)
            || !nonnegative(&[self.environment.intensity, self.source_light_scale])
            || !nonnegative(&self.environment.ambient)
            || !finite(&[self.environment.rotation])
            || !nonnegative(&self.sky.top)
            || !nonnegative(&self.sky.bottom)
        {
            return Err("Invalid moon, environment or sky values".into());
        }
        if !matches!(
            self.tone.mode.as_str(),
            "aces_filmic" | "agx" | "agx_punchy" | "neutral" | "linear" | "reinhard" | "cineon"
        ) || !nonnegative(&[
            self.tone.exposure,
            self.tone.gamma,
            self.tone.contrast,
            self.tone.saturation,
            self.tone.vignette_intensity,
            self.tone.vignette_smoothness,
            self.tone.film_grain,
            self.tone.chromatic_aberration,
            self.tone.lut_contribution,
        ]) || self.tone.exposure <= 0.0
            || self.tone.gamma <= 0.0
            || !nonnegative(&self.tone.vignette_color)
            || !nonnegative(&[
                self.bloom.strength,
                self.bloom.radius,
                self.ssao.radius,
                self.ssao.intensity,
                self.ssao.bias,
            ])
            || !(1..=12).contains(&self.bloom.max_mip_levels)
            || !(1..=64).contains(&self.ssao.sample_count)
        {
            return Err("Invalid tone, bloom or SSAO settings".into());
        }
        if !valid_quality(&self.ssr.quality)
            || !valid_quality(&self.ssgi.quality)
            || [
                &self.ssr.ray_params,
                &self.ssr.reprojection_params,
                &self.ssr.fade_params,
                &self.ssr.shading_params,
                &self.ssr.temporal_params,
                &self.ssgi.ray_params,
                &self.ssgi.reprojection_params,
                &self.ssgi.lighting_params,
                &self.ssgi.temporal_params,
                &self.ssgi.merge_params,
            ]
            .iter()
            .any(|value| !finite(*value))
            || !(1..=128).contains(&self.ssr.max_steps)
            || !(1..=128).contains(&self.ssgi.max_steps)
            || !(1..=4).contains(&self.ssr.spatial_radius)
            || !(1..=6).contains(&self.ssgi.atrous_passes)
            || self.ssgi.atrous_step_size == 0
        {
            return Err("Invalid SSR or SSGI settings".into());
        }
        if !nonnegative(&[
            self.fog.density,
            self.fog.start_distance,
            self.fog.height_falloff,
            self.fog.scattering_scale,
        ]) || !finite(&[self.fog.ground])
            || !nonnegative(&self.fog.ambient)
            || self.fog.start_distance > 70.0
            || self.fog.max_lights > 8
            || !nonnegative(&self.emissive.color_scale)
            || !nonnegative(&[self.emissive.intensity_scale])
        {
            return Err("Invalid fog or emissive settings".into());
        }
        names.clear();
        for material in &self.emissive.materials {
            if material.name.trim().is_empty()
                || !names.insert(material.name.as_str())
                || !nonnegative(&material.color)
                || !nonnegative(&[material.intensity])
            {
                return Err(format!(
                    "Invalid or duplicate emissive material: {}",
                    material.name
                ));
            }
        }
        Ok(())
    }
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn nonnegative(values: &[f32]) -> bool {
    finite(values) && values.iter().all(|value| *value >= 0.0)
}

fn valid_target(position: [f32; 3], target: [f32; 3]) -> bool {
    finite(&position)
        && finite(&target)
        && position
            .iter()
            .zip(target)
            .map(|(left, right)| (left - right).powi(2))
            .sum::<f32>()
            > 1e-8
}

fn valid_quality(quality: &str) -> bool {
    matches!(quality, "low" | "medium" | "high" | "ultra")
}

fn validate_shadow(shadow: &ShadowSettings) -> Result<(), String> {
    if !finite(&[
        shadow.bias,
        shadow.normal_bias,
        shadow.cascade_split_lambda,
        shadow.max_shadow_distance,
        shadow.light_radius,
        shadow.angular_radius,
        shadow.max_filter_radius,
    ]) || shadow.map_size == 0
        || shadow.map_size > 4096
        || !(1..=4).contains(&shadow.cascade_count)
        || !(0.0..=1.0).contains(&shadow.cascade_split_lambda)
        || shadow.max_shadow_distance <= 0.0
        || shadow.normal_bias < 0.0
        || shadow.light_radius < 0.0
        || shadow.angular_radius < 0.0
        || !(1..=64).contains(&shadow.blocker_samples)
        || !(1..=64).contains(&shadow.filter_samples)
        || !(1.0..=64.0).contains(&shadow.max_filter_radius)
        || !matches!(shadow.filter.as_str(), "pcf" | "pcss")
    {
        return Err("Invalid shadow settings".into());
    }
    Ok(())
}
