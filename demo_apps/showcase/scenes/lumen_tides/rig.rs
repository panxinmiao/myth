//! The architectural light and camera rig. Local illumination lives on the GPU.
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;

pub const MODEL_FILE: &str = "lumen_tides/lumen_tides.glb";
pub const ENV_FILE: &str = "myth_orrery/studio.hdr";
pub const DURATION: f32 = 12.0;
pub const CAMERA_FOV: f32 = 48.0;

#[must_use]
pub fn camera_fov(aspect: f32) -> f32 {
    (2.0 * ((CAMERA_FOV.to_radians() * 0.5).tan() / aspect.clamp(0.1, 1.0)).atan()).to_degrees()
}

/// Spend the logarithmic depth slices on the complete scene instead of empty
/// space in front of it. These bounds include the island and every light range.
pub fn fit_depth_range(camera: &mut Camera, position: Vec3, forward: Vec3) {
    let bounds_min = Vec3::new(-8.0, -1.3, -18.6);
    let bounds_max = Vec3::new(8.0, 9.2, 14.6);
    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;
    for x in [bounds_min.x, bounds_max.x] {
        for y in [bounds_min.y, bounds_max.y] {
            for z in [bounds_min.z, bounds_max.z] {
                let depth = (Vec3::new(x, y, z) - position).dot(forward);
                min_depth = min_depth.min(depth);
                max_depth = max_depth.max(depth);
            }
        }
    }
    let near = (min_depth - 0.3).max(0.5);
    let far = (max_depth + 0.3).max(near + 1.0);
    if (camera.near() - near).abs() > 0.001 {
        camera.set_near(near);
    }
    if (camera.far() - far).abs() > 0.001 {
        camera.set_far(far);
    }
}

#[must_use]
pub fn camera_dock(index: u32) -> (Vec3, Vec3) {
    match index {
        1 => (Vec3::new(3.0, 2.6, 10.0), Vec3::new(0.0, 3.0, -8.0)),
        2 => (Vec3::new(10.0, 12.0, 8.0), Vec3::new(0.0, 2.0, -4.0)),
        _ => (Vec3::new(3.0, 4.3, 20.0), Vec3::new(0.0, 3.8, -3.0)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualPreset {
    Tide,
    Afterglow,
}
impl VisualPreset {
    #[allow(
        dead_code,
        reason = "Interactive preset selection is absent in capture"
    )]
    #[must_use]
    pub const fn from_index(index: u32) -> Self {
        if index == 0 {
            Self::Tide
        } else {
            Self::Afterglow
        }
    }
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Tide => 0,
            Self::Afterglow => 1,
        }
    }
}

pub struct LumenRig {
    #[allow(dead_code, reason = "Headless adapter has a fixed camera")]
    pub camera: NodeHandle,
    pub sun: NodeHandle,
    environment: TextureHandle,
    mobile: bool,
}
impl LumenRig {
    pub fn new(scene: &mut Scene, environment: TextureHandle, aspect: f32, mobile: bool) -> Self {
        let mut light = Light::new_directional(Vec3::new(0.43, 0.57, 1.0), 0.35);
        light.cast_shadows = true;
        if let Some(shadow) = light.shadow.as_mut() {
            shadow.map_size = if mobile { 1024 } else { 2048 };
            shadow.cascade_count = 1;
            shadow.normal_bias = 0.008;
            shadow.max_shadow_distance = 75.0;
        }
        let sun = scene.add_light(light);
        scene
            .edit_node(sun)
            .set_position(5.0, 13.0, 8.0)
            .look_at(Vec3::new(0.0, 2.0, -3.0));
        let (position, target) = camera_dock(0);
        let mut camera = Camera::new_perspective(camera_fov(aspect), aspect, 0.5);
        fit_depth_range(&mut camera, position, (target - position).normalize());
        camera.set_aa_mode(if mobile {
            AntiAliasingMode::FXAA(FxaaSettings::default())
        } else {
            AntiAliasingMode::MSAA_FXAA(4, FxaaSettings::default())
        });
        let camera = scene.add_camera(camera);
        scene
            .edit_node(camera)
            .set_position_vec(position)
            .look_at(target);
        scene.active_camera = Some(camera);
        Self {
            camera,
            sun,
            environment,
            mobile,
        }
    }

    pub fn apply(&self, scene: &mut Scene, preset: VisualPreset, transparent: bool, bloom: bool) {
        let warm = preset == VisualPreset::Afterglow;
        scene.background.set_mode(if transparent {
            BackgroundMode::color_with_alpha(0.0, 0.0, 0.0, 0.0)
        } else {
            BackgroundMode::gradient(
                Vec4::new(0.012, 0.021, 0.035, 1.0),
                Vec4::new(0.003, 0.006, 0.012, 1.0),
            )
        });
        scene.environment.set_env_map(Some(self.environment));
        scene
            .environment
            .set_intensity(if warm { 0.13 } else { 0.08 });
        scene.environment.set_ambient_light(Vec3::splat(0.003));
        if let Some(light) = scene.light_mut(self.sun) {
            light.color = if warm {
                Vec3::new(1.0, 0.55, 0.3)
            } else {
                Vec3::new(0.43, 0.57, 1.0)
            };
            light.intensity = if warm { 0.5 } else { 0.35 };
        }
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_exposure(1.08);
        scene.tone_mapping.set_contrast(1.04);
        scene.tone_mapping.set_saturation(1.04);
        scene.tone_mapping.set_vignette_intensity(0.0);
        scene.tone_mapping.set_film_grain(0.0);
        scene.tone_mapping.set_chromatic_aberration(0.0);
        scene.bloom.set_enabled(bloom);
        scene.bloom.set_strength(0.025);
        scene.bloom.set_radius(0.005);
        scene.ssao.set_enabled(!self.mobile);
        scene.ssao.set_radius(0.26);
        scene.ssao.set_intensity(0.65);
        scene.ssss.set_enabled(false);
    }
}
