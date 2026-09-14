//! Shared art direction and optical materials for Prism Folio.
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;

pub const MODEL_FILE: &str = "prism_folio/prism_folio.glb";
pub const ENV_FILE: &str = "prism_folio/studio.hdr";
pub const ANIMATION: &str = "Folio_Cycle";
pub const CAMERA_POSITION: Vec3 = Vec3::new(3.6, 4.8, 13.6);
pub const CAMERA_TARGET: Vec3 = Vec3::new(-0.45, 0.9, 0.0);
#[allow(
    dead_code,
    reason = "Interactive detail camera is not used by fixed capture"
)]
pub const DETAIL_POSITION: Vec3 = Vec3::new(3.2, 3.0, 7.8);
#[allow(
    dead_code,
    reason = "Interactive detail camera is not used by fixed capture"
)]
pub const DETAIL_TARGET: Vec3 = Vec3::new(2.3, 2.2, 0.0);
pub const CAMERA_FOV: f32 = 43.0;

#[must_use]
pub fn camera_fov(aspect: f32) -> f32 {
    (2.0 * ((CAMERA_FOV.to_radians() * 0.5).tan() / aspect.clamp(0.1, 1.0)).atan()).to_degrees()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualPreset {
    Day,
    Dusk,
}
impl VisualPreset {
    #[must_use]
    pub const fn from_index(index: u32) -> Self {
        if index == 0 { Self::Day } else { Self::Dusk }
    }

    #[allow(dead_code, reason = "The browser bridge uses this value")]
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Day => 0,
            Self::Dusk => 1,
        }
    }
}

/// Both variants have identical IOR, volume and absorption; only dispersion
/// differs. Swapping handles exercises the actual material/shader feature.
#[derive(Clone, Copy)]
pub struct GlassMaterials {
    on: [MaterialHandle; 3],
    off: [MaterialHandle; 3],
}
impl GlassMaterials {
    pub fn new(engine: &mut Engine) -> Self {
        Self::from_assets(&engine.assets)
    }

    /// Create the same optical assets without requiring a window or renderer.
    #[must_use]
    pub fn from_assets(assets: &myth::assets::AssetServer) -> Self {
        let make = |dispersion: bool| {
            std::array::from_fn(|index| {
                let (ior, roughness, thickness, distance, absorption, spread) = match index {
                    0 => (1.52, 0.030, 0.45, 4.0, Vec3::new(0.96, 0.99, 1.0), 0.0),
                    1 => (1.48, 0.240, 0.50, 1.3, Vec3::new(0.62, 0.38, 0.95), 0.0),
                    // Strong optical dispersion keeps the A/B visible at gallery size.
                    _ => (1.65, 0.025, 0.85, 2.0, Vec3::new(1.0, 0.72, 0.38), 2.5),
                };
                let material = PhysicalMaterial::new(Vec4::ONE)
                    .with_ior(ior)
                    .with_roughness(roughness)
                    .with_transmission(1.0, thickness, distance, absorption);
                assets.materials.add(if dispersion && spread > 0.0 {
                    material.with_dispersion(spread)
                } else {
                    material
                })
            })
        };
        Self {
            on: make(true),
            off: make(false),
        }
    }

    #[must_use]
    pub const fn handles(&self, dispersion: bool) -> [MaterialHandle; 3] {
        if dispersion { self.on } else { self.off }
    }

    #[must_use]
    pub const fn from_handles(on: [MaterialHandle; 3], off: [MaterialHandle; 3]) -> Self {
        Self { on, off }
    }

    /// Persistent behavior bindings use handles rather than repeated name lookup.
    pub fn apply_nodes(
        &self,
        scene: &mut Scene,
        nodes: [NodeHandle; 3],
        dispersion: bool,
    ) -> Result<(), String> {
        if nodes.iter().any(|&node| scene.mesh(node).is_none()) {
            return Err("Prism Folio page has no mesh".into());
        }
        for (node, material) in nodes.into_iter().zip(self.handles(dispersion)) {
            let mesh = scene.mesh_mut(node).expect("preflight page mesh");
            mesh.material = material;
            mesh.cast_shadows = false;
        }
        Ok(())
    }

    pub fn apply(&self, scene: &mut Scene, dispersion: bool) -> Result<(), String> {
        let find = |name: &str| {
            scene
                .find_node_by_name(name)
                .ok_or_else(|| format!("Prism Folio is missing its {name} node"))
        };
        let nodes = [
            find("Glass_Clear")?,
            find("Glass_Violet")?,
            find("Glass_Amber")?,
        ];
        // The shadow map does not model colored transmission through glass.
        // Only the opaque plinth, bindings and stage cast conventional shadows.
        self.apply_nodes(scene, nodes, dispersion)
    }
}

pub struct FolioRig {
    #[allow(
        dead_code,
        reason = "Headless capture builds the same rig without orbit input"
    )]
    pub camera: NodeHandle,
    environment: TextureHandle,
    pub lights: [NodeHandle; 3],
    mobile: bool,
}
impl FolioRig {
    pub fn new(scene: &mut Scene, environment: TextureHandle, aspect: f32, mobile: bool) -> Self {
        let lights =
            std::array::from_fn(|_| scene.add_light(Light::new_directional(Vec3::ONE, 1.0)));
        if let Some(light) = scene.light_mut(lights[0])
            && let Some(shadow) = light.shadow.as_mut()
        {
            shadow.map_size = if mobile { 1024 } else { 2048 };
            shadow.cascade_count = 1;
            shadow.max_shadow_distance = 30.0;
            shadow.normal_bias = 0.005;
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
            .set_position_vec(CAMERA_POSITION)
            .look_at(CAMERA_TARGET);
        Self {
            camera,
            environment,
            lights,
            mobile,
        }
    }

    pub fn apply(&self, scene: &mut Scene, preset: VisualPreset, transparent: bool) {
        let (top, bottom, environment, exposure, key, fill, rim) = match preset {
            VisualPreset::Day => (
                Vec4::new(0.55, 0.60, 0.66, 1.0),
                Vec4::new(0.22, 0.25, 0.30, 1.0),
                0.95,
                1.0,
                (Vec3::new(1.0, 0.95, 0.85), 2.5),
                (Vec3::new(0.72, 0.84, 1.0), 1.2),
                (Vec3::new(1.0, 0.95, 0.87), 2.0),
            ),
            VisualPreset::Dusk => (
                Vec4::new(0.022, 0.030, 0.065, 1.0),
                Vec4::new(0.007, 0.009, 0.016, 1.0),
                0.18,
                0.9,
                (Vec3::new(1.0, 0.63, 0.32), 1.3),
                (Vec3::new(0.34, 0.50, 1.0), 0.35),
                (Vec3::new(0.70, 0.80, 1.0), 0.9),
            ),
        };
        scene.background.set_mode(if transparent {
            BackgroundMode::color_with_alpha(0.0, 0.0, 0.0, 0.0)
        } else {
            BackgroundMode::gradient(top, bottom)
        });
        scene.environment.set_env_map(Some(self.environment));
        scene.environment.set_intensity(environment);
        scene.environment.set_ambient_light(Vec3::splat(0.015));
        let positions = [
            Vec3::new(-4.0, 7.0, 6.0),
            Vec3::new(6.0, 4.0, 4.0),
            Vec3::new(-1.0, 6.0, -4.0),
        ];
        for (index, (color, intensity)) in [key, fill, rim].into_iter().enumerate() {
            if let Some(light) = scene.light_mut(self.lights[index]) {
                light.color = color;
                light.intensity = intensity;
                light.cast_shadows = index == 0;
            }
            scene
                .edit_node(self.lights[index])
                .set_position_vec(positions[index])
                .look_at(CAMERA_TARGET);
        }
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_exposure(exposure);
        scene.tone_mapping.set_contrast(1.02);
        scene.tone_mapping.set_saturation(1.0);
        scene.tone_mapping.set_vignette_intensity(0.0);
        scene.tone_mapping.set_chromatic_aberration(0.0);
        scene.tone_mapping.set_film_grain(0.0);
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(!self.mobile);
        scene.ssao.set_radius(0.18);
        scene.ssao.set_intensity(0.9);
        scene.ssss.set_enabled(false);
    }
}

pub fn play_animation(scene: &mut Scene, root: NodeHandle, time: f32) -> Result<f32, String> {
    let mixer = scene
        .animation_mixers
        .get_mut(root)
        .ok_or("Missing Folio animation mixer")?;
    let duration = mixer
        .get_action(ANIMATION)
        .ok_or("Missing Folio_Cycle animation")?
        .clip()
        .duration;
    if !duration.is_finite() || duration <= 0.0 {
        return Err("Invalid Folio animation duration".into());
    }
    mixer.play(ANIMATION);
    if let Some(action) = mixer.action(ANIMATION) {
        action.set_time(time.rem_euclid(duration));
    }
    Ok(duration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_later_page_never_partially_changes_materials_or_shadows() {
        let assets = myth::assets::AssetServer::new();
        let glass = GlassMaterials::from_assets(&assets);
        for missing in [1, 2] {
            let mut scene = Scene::new();
            let pages = glass
                .handles(false)
                .map(|material| scene.add_mesh(Mesh::new(GeometryHandle::default(), material)));
            scene.remove_node(pages[missing]);
            assert!(glass.apply_nodes(&mut scene, pages, true).is_err());
            for (index, page) in pages.into_iter().enumerate() {
                if index != missing {
                    let mesh = scene.mesh(page).unwrap();
                    assert_eq!(mesh.material, glass.handles(false)[index]);
                    assert!(mesh.cast_shadows);
                }
            }
        }
    }
}
