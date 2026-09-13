//! Shared art direction for the original Myth Orrery and its homepage capture.
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;

pub const MODEL_FILE: &str = "myth_orrery/myth_orrery.glb";
pub const ENV_FILE: &str = "myth_orrery/studio.hdr";
pub const ANIMATION: &str = "Orrery_Cycle";
pub const CAMERA_POSITION: Vec3 = Vec3::new(4.2, 4.5, 9.8);
pub const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 2.6, 0.0);
pub const CAMERA_FOV: f32 = 34.0;

/// Preserve the square composition's width when a phone viewport is narrower.
#[must_use]
pub fn camera_fov(aspect: f32) -> f32 {
    (2.0 * ((CAMERA_FOV.to_radians() * 0.5).tan() / aspect.clamp(0.1, 1.0)).atan()).to_degrees()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualPreset {
    Cinematic,
    Studio,
    Daylight,
}
impl VisualPreset {
    #[must_use]
    pub const fn from_index(index: u32) -> Self {
        match index {
            0 => Self::Cinematic,
            1 => Self::Studio,
            _ => Self::Daylight,
        }
    }
    #[allow(
        dead_code,
        reason = "Used by the browser UI and capture metadata, not the native viewer"
    )]
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Cinematic => 0,
            Self::Studio => 1,
            Self::Daylight => 2,
        }
    }
}

/// Owns only the camera and lighting; imported meshes remain authored in Blender.
pub struct OrreryRig {
    #[allow(
        dead_code,
        reason = "The live viewer uses this handle; headless capture only builds the rig"
    )]
    pub camera: NodeHandle,
    pub lights: [NodeHandle; 3],
    environment: TextureHandle,
    mobile: bool,
}
impl OrreryRig {
    pub fn new(scene: &mut Scene, environment: TextureHandle, aspect: f32, mobile: bool) -> Self {
        let lights =
            std::array::from_fn(|_| scene.add_light(Light::new_directional(Vec3::ONE, 1.0)));
        if let Some(light) = scene.light_mut(lights[0])
            && let Some(shadow) = light.shadow.as_mut()
        {
            shadow.map_size = if mobile { 1024 } else { 2048 };
            shadow.cascade_count = 1;
            shadow.max_shadow_distance = 30.0;
            shadow.normal_bias = 0.008;
        }
        let mut camera = Camera::new_perspective(camera_fov(aspect), aspect, 0.05);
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
        Self {
            camera,
            lights,
            environment,
            mobile,
        }
    }
    pub fn apply(&self, scene: &mut Scene, preset: VisualPreset, transparent: bool) {
        // The original studio HDR supplies reflections, while the background
        // stays quiet enough to preserve the artifact's silhouette.
        let (top, bottom, environment, exposure, key, fill, rim) = match preset {
            VisualPreset::Cinematic => (
                Vec4::new(0.018, 0.023, 0.031, 1.0),
                Vec4::new(0.006, 0.009, 0.014, 1.0),
                0.6,
                0.95,
                (Vec3::new(1.0, 0.86, 0.68), 3.0),
                (Vec3::new(0.44, 0.70, 1.0), 0.85),
                (Vec3::new(0.58, 0.84, 1.0), 1.7),
            ),
            VisualPreset::Studio => (
                Vec4::new(0.78, 0.82, 0.86, 1.0),
                Vec4::new(0.48, 0.55, 0.63, 1.0),
                1.05,
                1.0,
                (Vec3::new(1.0, 0.96, 0.89), 2.5),
                (Vec3::new(0.82, 0.90, 1.0), 1.3),
                (Vec3::ONE, 1.2),
            ),
            VisualPreset::Daylight => (
                Vec4::new(0.26, 0.49, 0.70, 1.0),
                Vec4::new(0.84, 0.81, 0.69, 1.0),
                1.3,
                0.95,
                (Vec3::new(1.0, 0.92, 0.78), 3.7),
                (Vec3::new(0.62, 0.79, 1.0), 1.3),
                (Vec3::new(1.0, 0.95, 0.86), 0.6),
            ),
        };
        scene.background.set_mode(if transparent {
            BackgroundMode::color_with_alpha(0.0, 0.0, 0.0, 0.0)
        } else {
            BackgroundMode::gradient(top, bottom)
        });
        scene.environment.set_env_map(Some(self.environment));
        scene.environment.set_intensity(environment);
        scene.environment.set_ambient_light(Vec3::splat(0.018));
        let positions = [
            Vec3::new(5.0, 9.0, 6.0),
            Vec3::new(-6.0, 4.0, 3.0),
            Vec3::new(1.0, 7.0, -6.0),
        ];
        for (index, (color, intensity)) in [key, fill, rim].into_iter().enumerate() {
            if let Some(light) = scene.light_mut(self.lights[index]) {
                light.color = color;
                light.intensity = intensity;
                light.cast_shadows = index == 0;
            }
            let position = positions[index];
            scene
                .edit_node(self.lights[index])
                .set_position(position.x, position.y, position.z)
                .look_at(CAMERA_TARGET);
        }
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_exposure(exposure);
        scene.tone_mapping.set_contrast(1.05);
        scene.tone_mapping.set_saturation(1.02);
        scene.tone_mapping.set_vignette_intensity(0.0);
        scene.tone_mapping.set_chromatic_aberration(0.0);
        scene.tone_mapping.set_film_grain(0.0);
        scene.tone_mapping.set_lut_texture(None);
        scene.tone_mapping.set_lut_contribution(0.0);
        scene.bloom.set_enabled(!self.mobile);
        scene.bloom.set_strength(0.006);
        scene.bloom.set_radius(0.005);
        scene.bloom.set_karis_average(true);
        scene.ssao.set_enabled(!self.mobile);
        scene.ssao.set_radius(0.22);
        scene.ssao.set_intensity(1.15);
        scene.ssss.set_enabled(false);
    }
}

pub fn play_animation(scene: &mut Scene, root: NodeHandle) -> Option<String> {
    let mixer = scene.animation_mixers.get_mut(root)?;
    let name = if mixer.get_action(ANIMATION).is_some() {
        ANIMATION.to_owned()
    } else {
        let mut names = mixer.list_animations();
        names.sort();
        names.into_iter().next()?
    };
    mixer.play(&name);
    Some(name)
}
