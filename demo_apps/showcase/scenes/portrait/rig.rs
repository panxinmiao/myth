//! Shared scene authoring for the portrait viewer and editor scene templates.
//! Keep lighting, camera and material parameters here so saved examples cannot
//! drift away from the interactive showcase.
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;
use std::collections::HashMap;

pub const MODEL_FILE: &str = "cute_girl.glb";
pub const CAMERA_POSITION: Vec3 = Vec3::new(-0.1, 1.45, -0.45);
pub const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 1.5, 0.0);
pub const CAMERA_FOV: f32 = 45.0;
pub const DESKTOP_ANISOTROPY: u16 = 4;

/// Available rendering presets for the portrait showcase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisualPreset {
    Cinematic,
    Studio,
    Daylight,
}

/// Configuration for a single directional light in the three-point rig.
#[derive(Clone)]
struct LightConfig {
    color: Vec3,
    intensity: f32,
    position: Vec3,
    cast_shadows: bool,
}

/// How the background should be rendered for a given preset.
#[derive(Clone)]
#[allow(dead_code)]
enum PresetBackground {
    /// Solid fill color.
    Color(Vec4),
    /// Top-to-bottom gradient.
    Gradient { top: Vec4, bottom: Vec4 },
    /// HDR equirectangular skybox. Falls back to a gradient when the HDR
    /// texture has not finished loading.
    Skybox {
        intensity: f32,
        fallback_top: Vec4,
        fallback_bottom: Vec4,
    },
}

/// Complete rendering parameters for one visual preset.
///
/// Pure data container — [`PortraitRig::apply`] reads from it and
/// writes to the scene. Adding or tuning a preset never requires changing
/// rendering logic.
#[derive(Clone)]
pub struct RenderPreset {
    // ── Environment
    env_intensity: f32,
    ambient_light: Vec3,
    background: PresetBackground,

    // ── Three-point lighting
    key_light: LightConfig,
    fill_light: LightConfig,
    rim_light: LightConfig,

    // ── Tone mapping
    tone_mapping_mode: ToneMappingMode,
    exposure: f32,
    contrast: f32,
    saturation: f32,
    vignette_intensity: f32,
    vignette_smoothness: f32,
    vignette_color: Vec3,
    chromatic_aberration: f32,
    film_grain: f32,
    lut_contribution: f32,

    // ── Bloom
    bloom_enabled: bool,
    bloom_strength: f32,
    bloom_radius: f32,

    // ── SSAO
    ssao_enabled: bool,
    ssao_radius: f32,
    ssao_intensity: f32,

    // —— Screen-space effects
    ssss_enabled: bool,

    // ── Per-preset resources (filenames relative to envs/ or luts/)
    pub hdr_filename: Option<&'static str>,
    pub lut_filename: Option<&'static str>,

    // ── Loaded resource handles (populated asynchronously)
    pub hdr_handle: Option<TextureHandle>,
    pub lut_handle: Option<TextureHandle>,
}

/// Builds the default preset table with all rendering parameters.
#[must_use]
pub fn build_presets(is_mobile: bool) -> HashMap<VisualPreset, RenderPreset> {
    let mut presets = HashMap::new();

    // ── Cinematic: dark IBL, warm key / cool fill, ACES filmic, heavy bloom
    presets.insert(
        VisualPreset::Cinematic,
        RenderPreset {
            env_intensity: 0.8,
            ambient_light: Vec3::splat(0.02),

            background: PresetBackground::Skybox {
                intensity: 1.0,
                fallback_top: Vec4::new(0.02, 0.02, 0.06, 1.0),
                fallback_bottom: Vec4::new(0.0, 0.0, 0.0, 1.0),
            },

            key_light: LightConfig {
                color: Vec3::new(1.0, 0.85, 0.6),
                intensity: 5.0,
                position: Vec3::new(5.0, 5.0, 5.0),
                cast_shadows: false,
            },
            fill_light: LightConfig {
                color: Vec3::new(0.3, 0.5, 1.0),
                intensity: 1.0,
                position: Vec3::new(-5.0, 2.0, -2.0),
                cast_shadows: false,
            },
            rim_light: LightConfig {
                color: Vec3::ONE,
                intensity: 0.0,
                position: Vec3::ZERO,
                cast_shadows: false,
            },

            tone_mapping_mode: ToneMappingMode::AgX(AgxLook::None),
            exposure: 1.0,
            contrast: 1.1,
            saturation: 1.05,
            vignette_intensity: 0.4,
            vignette_smoothness: 0.6,
            vignette_color: Vec3::new(0.0, 0.0, 0.0),
            chromatic_aberration: 0.002,
            film_grain: 0.03,
            lut_contribution: 1.0,

            bloom_enabled: !is_mobile,
            bloom_strength: 0.06,
            bloom_radius: 0.005,

            ssao_enabled: !is_mobile,
            ssao_radius: 0.5,
            ssao_intensity: 1.5,

            ssss_enabled: true,

            hdr_filename: Some("blouberg_sunrise_2_1k.hdr"),
            lut_filename: Some("Rec709 Fujifilm 3513DI D65.bin"),
            hdr_handle: None,
            lut_handle: None,
        },
    );

    // ── Studio: no IBL, pure three-point lighting, neutral tone, strong rim
    presets.insert(
        VisualPreset::Studio,
        RenderPreset {
            env_intensity: 0.3,
            ambient_light: Vec3::splat(0.02),
            background: PresetBackground::Color(Vec4::new(0.03, 0.03, 0.04, 1.0)),

            key_light: LightConfig {
                color: Vec3::new(1.0, 0.85, 0.6),
                intensity: 5.0,
                position: Vec3::new(5.0, 5.0, 5.0),
                cast_shadows: false,
            },
            fill_light: LightConfig {
                color: Vec3::new(0.3, 0.5, 1.0),
                intensity: 1.0,
                position: Vec3::new(-5.0, 2.0, -2.0),
                cast_shadows: false,
            },
            rim_light: LightConfig {
                color: Vec3::ONE,
                intensity: 0.0,
                position: Vec3::ZERO,
                cast_shadows: false,
            },

            tone_mapping_mode: ToneMappingMode::AgX(AgxLook::None),
            exposure: 1.2,
            contrast: 1.1,
            saturation: 1.05,
            vignette_intensity: 0.4,
            vignette_smoothness: 0.6,
            vignette_color: Vec3::new(0.0, 0.0, 0.0),
            chromatic_aberration: 0.002,
            film_grain: 0.0,
            lut_contribution: 0.4,

            bloom_enabled: !is_mobile,
            bloom_strength: 0.06,
            bloom_radius: 0.005,

            ssao_enabled: !is_mobile,
            ssao_radius: 0.5,
            ssao_intensity: 1.5,

            ssss_enabled: true,

            hdr_filename: Some("blouberg_sunrise_2_1k.hdr"),
            lut_filename: Some("Rec709 Kodak 2383 D65.bin"),
            hdr_handle: None,
            lut_handle: None,
        },
    );

    // ── Daylight: full HDR IBL skybox, warm sun key, natural look
    presets.insert(
        VisualPreset::Daylight,
        RenderPreset {
            env_intensity: 3.0,
            ambient_light: Vec3::splat(0.1),
            background: PresetBackground::Skybox {
                intensity: 1.0,
                fallback_top: Vec4::new(0.4, 0.6, 0.9, 1.0),
                fallback_bottom: Vec4::new(0.85, 0.8, 0.7, 1.0),
            },

            key_light: LightConfig {
                color: Vec3::new(1.0, 0.95, 0.9),
                intensity: 2.5,
                position: Vec3::new(1.0, 1.0, 1.0),
                cast_shadows: false,
            },
            fill_light: LightConfig {
                color: Vec3::ONE,
                intensity: 0.0,
                position: Vec3::ZERO,
                cast_shadows: false,
            },
            rim_light: LightConfig {
                color: Vec3::ONE,
                intensity: 0.0,
                position: Vec3::ZERO,
                cast_shadows: false,
            },

            tone_mapping_mode: ToneMappingMode::Neutral,
            exposure: 0.7,
            contrast: 1.0,
            saturation: 1.05,
            vignette_intensity: 0.0,
            vignette_smoothness: 0.5,
            vignette_color: Vec3::new(0.0, 0.0, 0.0),
            chromatic_aberration: 0.0,
            film_grain: 0.0,
            lut_contribution: 0.0,

            bloom_enabled: !is_mobile,
            bloom_strength: 0.04,
            bloom_radius: 0.005,

            ssao_enabled: false,
            ssao_radius: 0.5,
            ssao_intensity: 1.0,

            ssss_enabled: true,

            hdr_filename: Some("spruit_sunrise_1k.hdr"),
            lut_filename: None,
            hdr_handle: None,
            lut_handle: None,
        },
    );

    presets
}

pub struct PortraitRig {
    pub camera: NodeHandle,
    pub lights: [NodeHandle; 3],
}
impl PortraitRig {
    #[must_use]
    pub fn new(scene: &mut Scene, aspect: f32, mobile: bool) -> Self {
        let lights =
            std::array::from_fn(|_| scene.add_light(Light::new_directional(Vec3::ONE, 1.0)));
        let mut camera = Camera::new_perspective(CAMERA_FOV, aspect, 0.01);
        camera.set_aa_mode(if mobile {
            AntiAliasingMode::FXAA(FxaaSettings::default())
        } else {
            AntiAliasingMode::MSAA_FXAA(4, FxaaSettings::default())
        });
        let camera = scene.add_camera(camera);
        scene.active_camera = Some(camera);
        scene
            .edit_node(camera)
            .set_position(CAMERA_POSITION.x, CAMERA_POSITION.y, CAMERA_POSITION.z)
            .look_at(CAMERA_TARGET);
        scene.set_name(camera, "Portrait camera");
        for (handle, name) in lights.iter().zip(["Key light", "Fill light", "Rim light"]) {
            scene.set_name(*handle, name);
        }
        Self { camera, lights }
    }
    /// Applies the given preset's rendering parameters to the active scene.
    ///
    /// This is a pure data-binding function — it reads from [`RenderPreset`]
    /// and writes to the scene. No preset-specific branching lives here.
    pub fn apply(&self, scene: &mut Scene, p: &RenderPreset) {
        // ── Environment
        if let Some(hdr) = p.hdr_handle {
            scene.environment.set_env_map(Some(hdr));
        } else {
            scene.environment.set_env_map(None::<TextureHandle>);
        }
        scene.environment.set_intensity(p.env_intensity);
        scene.environment.set_ambient_light(p.ambient_light);

        // ── Background
        match &p.background {
            PresetBackground::Color(c) => {
                scene.background.set_mode(BackgroundMode::Color(*c));
            }
            PresetBackground::Gradient { top, bottom } => {
                scene.background.set_mode(BackgroundMode::Gradient {
                    top: *top,
                    bottom: *bottom,
                });
            }
            PresetBackground::Skybox {
                intensity,
                fallback_top,
                fallback_bottom,
            } => {
                if let Some(hdr) = p.hdr_handle {
                    scene
                        .background
                        .set_mode(BackgroundMode::equirectangular(hdr, *intensity));
                } else {
                    scene.background.set_mode(BackgroundMode::Gradient {
                        top: *fallback_top,
                        bottom: *fallback_bottom,
                    });
                }
            }
        }

        // ── Three-point lighting
        let apply_light = |scene: &mut Scene, handle: NodeHandle, cfg: &LightConfig| {
            if let Some(light) = scene.light_mut(handle) {
                light.color = cfg.color;
                light.intensity = cfg.intensity;
                light.cast_shadows = cfg.cast_shadows;
            }
            if cfg.intensity > 0.0
                && let Some(node) = scene.node_mut(handle)
            {
                node.transform.position = cfg.position;
                node.transform.look_at(Vec3::ZERO, Vec3::Y);
            }
        };
        apply_light(scene, self.lights[0], &p.key_light);
        apply_light(scene, self.lights[1], &p.fill_light);
        apply_light(scene, self.lights[2], &p.rim_light);

        // ── Tone mapping
        scene.tone_mapping.set_mode(p.tone_mapping_mode);
        scene.tone_mapping.set_exposure(p.exposure);
        scene.tone_mapping.set_contrast(p.contrast);
        scene.tone_mapping.set_saturation(p.saturation);
        scene
            .tone_mapping
            .set_vignette_intensity(p.vignette_intensity);
        scene
            .tone_mapping
            .set_vignette_smoothness(p.vignette_smoothness);
        scene.tone_mapping.set_vignette_color(p.vignette_color);
        scene
            .tone_mapping
            .set_chromatic_aberration(p.chromatic_aberration);
        scene.tone_mapping.set_film_grain(p.film_grain);
        scene.tone_mapping.set_lut_texture(p.lut_handle);
        scene.tone_mapping.set_lut_contribution(p.lut_contribution);

        // ── Bloom
        scene.bloom.set_enabled(p.bloom_enabled);
        scene.bloom.set_strength(p.bloom_strength);
        scene.bloom.set_radius(p.bloom_radius);

        // ── SSAO
        scene.ssao.set_enabled(p.ssao_enabled);
        if p.ssao_enabled {
            scene.ssao.set_radius(p.ssao_radius);
            scene.ssao.set_intensity(p.ssao_intensity);
        }

        scene.ssss.set_enabled(p.ssss_enabled);
    }
}

/// Skin authoring preset shared with the editor's profile creation menu.
#[must_use]
pub fn skin_profile() -> myth::resources::ssss::SssProfile {
    myth::resources::ssss::SssProfile::new(Vec3::new(0.85, 0.25, 0.15), 0.15)
}

/// Bind the exact skin scattering profile used by the original portrait.
pub fn apply_skin_material(
    scene: &Scene,
    assets: &AssetServer,
) -> Result<myth::resources::FeatureId, String> {
    let model_node = scene
        .find_node_by_name("Object_9")
        .ok_or_else(|| "Portrait is missing skin node Object_9".to_owned())?;
    let mesh = scene
        .meshes
        .get(model_node)
        .ok_or_else(|| "Portrait skin node Object_9 has no mesh".to_owned())?;
    let material = assets
        .materials
        .get(mesh.material)
        .ok_or_else(|| "Portrait skin material is unavailable".to_owned())?;
    let pbr = material
        .as_physical()
        .ok_or_else(|| "Portrait skin requires a physical material".to_owned())?;
    let profile = skin_profile();
    let id = assets
        .sss_registry
        .write()
        .add(&profile)
        .ok_or_else(|| "Portrait skin scattering registry is full".to_owned())?;
    pbr.set_sss_id(Some(id));
    Ok(id)
}

/// The first imported action starts in both the showcase and its saved template.
pub fn play_animation(scene: &mut Scene, root: NodeHandle) -> Option<String> {
    let mixer = scene.animation_mixers.get_mut(root)?;
    let mut names = mixer.list_animations();
    names.sort();
    let name = names.into_iter().next()?;
    mixer.play(&name);
    Some(name)
}
