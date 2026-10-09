//! Shared lighting, camera docks and absolute-time motion for Lantern Court.
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;

pub const MODEL_FILE: &str = "lantern_court/lantern_court.glb";
pub const ENV_FILE: &str = "myth_orrery/studio.hdr";
pub const DURATION: f32 = 12.0;
pub const CAMERA_FOV: f32 = 43.0;
pub const CAMERA_POSITION: Vec3 = Vec3::new(12.3, 8.3, 16.3);
pub const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 2.55, 0.0);

#[must_use]
pub fn camera_fov(aspect: f32) -> f32 {
    (2.0 * ((CAMERA_FOV.to_radians() * 0.5).tan() / aspect.clamp(0.1, 1.0)).atan()).to_degrees()
}

#[allow(dead_code, reason = "Interactive camera docks are not used by capture")]
#[must_use]
pub fn camera_dock(index: u32) -> (Vec3, Vec3) {
    match index {
        1 => (Vec3::new(8.8, 4.1, 10.1), Vec3::new(0.2, 1.9, 0.8)),
        2 => (Vec3::new(7.9, 9.0, 10.7), Vec3::new(-1.3, 4.3, -0.7)),
        _ => (CAMERA_POSITION, CAMERA_TARGET),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualPreset {
    Night,
    Dawn,
}
impl VisualPreset {
    #[must_use]
    pub const fn from_index(index: u32) -> Self {
        if index == 0 { Self::Night } else { Self::Dawn }
    }

    #[allow(dead_code, reason = "Browser bridge reads this value")]
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Night => 0,
            Self::Dawn => 1,
        }
    }
}

/// Shared diffuser materials keep each frame allocation-free. Their glow marks
/// the fixtures; only the corresponding finite-range lights illuminate surfaces.
#[derive(Clone, Copy)]
pub struct CourtMaterials([MaterialHandle; 24]);
impl CourtMaterials {
    pub fn new(engine: &mut Engine) -> Self {
        Self::from_assets(&engine.assets)
    }

    #[must_use]
    pub fn from_assets(assets: &myth::assets::AssetServer) -> Self {
        Self::from_handles(std::array::from_fn(|index| {
            let level = index as f32 / 23.0;
            assets.materials.add(
                PhysicalMaterial::new(Vec4::new(0.24, 0.12, 0.035, 1.0))
                    .with_roughness(0.4)
                    .with_emissive(Vec3::new(1.0, 0.47, 0.12), level * 3.5),
            )
        }))
    }

    #[must_use]
    pub const fn handles(&self) -> [MaterialHandle; 24] {
        self.0
    }

    #[must_use]
    pub const fn from_handles(handles: [MaterialHandle; 24]) -> Self {
        Self(handles)
    }
}

pub struct CourtRig {
    #[allow(dead_code, reason = "Headless capture does not use orbit input")]
    pub camera: NodeHandle,
    environment: TextureHandle,
    lights: Vec<(usize, NodeHandle)>,
    pub sun: NodeHandle,
    lenses: Vec<NodeHandle>,
    materials: CourtMaterials,
    mobile: bool,
}

/// One original fixture, shared by the viewer and the editor's component
/// authoring tool. It creates no camera, environment or unrelated scene nodes.
#[must_use]
pub fn fixture_light(index: usize, mobile: bool) -> Option<Light> {
    if index >= 28 {
        return None;
    }
    let color = Vec3::new(1.0, 0.47, 0.17);
    let mut light = if index == 22 {
        Light::new_spot(color, 8.0, 8.5, 0.48, 1.0)
    } else {
        Light::new_point(color, 1.0, if index < 20 { 1.65 } else { 3.1 })
    };
    if let Some(shadow) = light.shadow.as_mut() {
        shadow.map_size = if mobile { 512 } else { 1024 };
        shadow.normal_bias = 0.006;
        shadow.max_shadow_distance = 12.0;
    }
    Some(light)
}

impl CourtRig {
    pub fn new(
        scene: &mut Scene,
        environment: TextureHandle,
        aspect: f32,
        mobile: bool,
        materials: CourtMaterials,
    ) -> Self {
        let selected: Vec<usize> = if mobile {
            vec![1, 4, 7, 10, 14, 18, 22, 23, 24, 26]
        } else {
            (0..28).collect()
        };
        let lights = selected
            .into_iter()
            .map(|index| {
                (
                    index,
                    scene.add_light(fixture_light(index, mobile).expect("fixture index in range")),
                )
            })
            .collect();
        let mut sun_light = Light::new_directional(Vec3::ONE, 1.0);
        if let Some(shadow) = sun_light.shadow.as_mut() {
            shadow.map_size = if mobile { 1024 } else { 2048 };
            shadow.cascade_count = 1;
            shadow.normal_bias = 0.006;
            shadow.max_shadow_distance = 45.0;
        }
        let sun = scene.add_light(sun_light);
        scene
            .edit_node(sun)
            .set_position(7.0, 12.0, 5.0)
            .look_at(Vec3::new(0.0, 2.0, 0.0));
        let mut camera = Camera::new_perspective(camera_fov(aspect), aspect, 0.1);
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
            sun,
            lenses: Vec::new(),
            materials,
            mobile,
        }
    }

    /// Use the named Blender locators, so geometric lamps and real lights cannot
    /// silently drift apart when the architecture is regenerated.
    pub fn bind(&mut self, scene: &mut Scene) -> Result<(), String> {
        self.lenses.clear();
        let stage = scene
            .find_node_by_name("Architecture | Stage | blue-black seamless")
            .ok_or("Lantern Court is missing its studio sweep")?;
        // The surrounding studio receives the model's shadows, but must not
        // occlude the sun or enlarge architectural shadow-caster bounds.
        scene
            .edit_node(stage)
            .set_cast_shadows(false)
            .set_receive_shadows(true);
        for index in 0..28 {
            let name = format!("LampLens_{index:02}");
            let node = scene
                .find_node_by_name(&name)
                .ok_or_else(|| format!("Lantern Court is missing {name}"))?;
            let mesh = scene
                .mesh_mut(node)
                .ok_or_else(|| format!("Lantern Court fixture {name} has no mesh"))?;
            mesh.cast_shadows = false;
            self.lenses.push(node);
        }
        for &(index, light) in &self.lights {
            let name = format!("LampAnchor_{index:02}");
            let anchor = scene
                .find_node_by_name(&name)
                .ok_or_else(|| format!("Lantern Court is missing {name}"))?;
            let position = scene
                .node(anchor)
                .ok_or_else(|| format!("Missing Lantern Court anchor node {name}"))?
                .world_matrix()
                .transform_point3(Vec3::ZERO);
            scene.edit_node(light).set_position_vec(position);
            if index == 22 {
                scene.edit_node(light).look_at(Vec3::new(-0.7, 1.4, 0.6));
            }
        }
        Ok(())
    }

    pub fn apply(&self, scene: &mut Scene, preset: VisualPreset, transparent: bool) {
        let night = preset == VisualPreset::Night;
        let (top, bottom) = if night {
            (
                Vec4::new(0.029, 0.041, 0.065, 1.0),
                Vec4::new(0.008, 0.012, 0.022, 1.0),
            )
        } else {
            (
                Vec4::new(0.38, 0.40, 0.45, 1.0),
                Vec4::new(0.12, 0.16, 0.22, 1.0),
            )
        };
        scene.background.set_mode(if transparent {
            BackgroundMode::color_with_alpha(0.0, 0.0, 0.0, 0.0)
        } else {
            BackgroundMode::gradient(top, bottom)
        });
        scene.environment.set_env_map(Some(self.environment));
        scene
            .environment
            .set_intensity(if night { 0.17 } else { 0.65 });
        scene.environment.set_ambient_light(Vec3::splat(0.005));
        if let Some(light) = scene.light_mut(self.sun) {
            light.color = if night {
                Vec3::new(0.42, 0.58, 1.0)
            } else {
                Vec3::new(1.0, 0.76, 0.53)
            };
            light.intensity = if night { 0.85 } else { 2.3 };
            light.cast_shadows = !night;
        }
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene
            .tone_mapping
            .set_exposure(if night { 1.3 } else { 1.05 });
        scene.tone_mapping.set_contrast(1.04);
        scene.tone_mapping.set_saturation(1.03);
        scene.tone_mapping.set_vignette_intensity(0.0);
        scene.tone_mapping.set_chromatic_aberration(0.0);
        scene.tone_mapping.set_film_grain(0.0);
        scene.bloom.set_enabled(true);
        scene.bloom.set_strength(if night { 0.075 } else { 0.025 });
        scene.bloom.set_radius(0.005);
        scene.ssao.set_enabled(!self.mobile);
        scene.ssao.set_radius(0.16);
        scene.ssao.set_intensity(0.8);
        scene.ssss.set_enabled(false);
    }

    /// Absolute-time lighting: the interactive guide stops at 6 seconds; capture
    /// continues through a slow fade to make the full 12-second sequence loop.
    pub fn animate(&self, scene: &mut Scene, preset: VisualPreset, time: f32, courtyard: bool) {
        animate_bound(
            scene,
            self.lights(),
            self.lenses(),
            self.materials,
            self.mobile,
            CourtFrame {
                preset,
                time,
                courtyard,
            },
        );
    }

    #[must_use]
    pub fn lights(&self) -> &[(usize, NodeHandle)] {
        &self.lights
    }

    #[must_use]
    pub fn lenses(&self) -> &[NodeHandle] {
        &self.lenses
    }
}

/// A frame of the original court sequence, also evaluated by persisted behaviors.
#[derive(Clone, Copy)]
pub struct CourtFrame {
    pub preset: VisualPreset,
    pub time: f32,
    pub courtyard: bool,
}

/// Animate restored bindings with the exact same fixture curves as the viewer.
pub fn animate_bound(
    scene: &mut Scene,
    lights: &[(usize, NodeHandle)],
    lenses: &[NodeHandle],
    materials: CourtMaterials,
    mobile: bool,
    frame: CourtFrame,
) {
    let CourtFrame {
        preset,
        time,
        courtyard,
    } = frame;
    let phase = time.rem_euclid(DURATION);
    let night = preset == VisualPreset::Night;
    for &(index, handle) in lights {
        if let Some(light) = scene.light_mut(handle) {
            let level = fixture_level(index, phase, courtyard);
            let intensity = match index {
                0..20 => {
                    if mobile {
                        4.0
                    } else {
                        1.65
                    }
                }
                20..23 => 7.0,
                23 => 6.0,
                _ => 3.7,
            };
            light.intensity = intensity * level * if night { 1.0 } else { 0.35 };
            light.cast_shadows = night && (index == 22 || (index == 23 && !mobile));
        }
    }
    let materials = materials.handles();
    for (index, &node) in lenses.iter().enumerate() {
        let level = fixture_level(index, phase, courtyard);
        let step = (level * 23.0).round().clamp(0.0, 23.0) as usize;
        let material = materials[step];
        // Keep the settled scene's renderable cache intact. An escaping
        // mutable mesh reference would mark it dirty even if unchanged.
        if scene
            .mesh(node)
            .is_some_and(|mesh| mesh.material != material)
            && let Some(mesh) = scene.mesh_mut(node)
        {
            mesh.material = material;
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let x = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn fixture_level(index: usize, phase: f32, courtyard: bool) -> f32 {
    if index >= 24 {
        return if courtyard { 1.0 } else { 0.0 };
    }
    if index == 23 {
        return 1.0;
    }
    let rise = smoothstep(index as f32 * 0.16, index as f32 * 0.16 + 0.8, phase);
    let fall = 1.0 - smoothstep(8.5, DURATION, phase);
    0.14 + 0.86 * rise * fall
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "Test exact clamped endpoints and unchanged levels when toggling an unrelated lamp group"
)]
mod tests {
    use super::*;

    #[test]
    fn guide_climbs_in_order_and_settles_at_poster_time() {
        assert!(fixture_level(0, 0.9, true) > fixture_level(12, 0.9, true));
        for index in 0..24 {
            assert_eq!(fixture_level(index, 6.0, true).to_bits(), 1.0_f32.to_bits());
        }
    }

    #[test]
    fn loop_is_continuous_and_courtyard_toggle_is_local() {
        for index in 0..28 {
            assert!(
                (fixture_level(index, 0.0, true) - fixture_level(index, DURATION, true)).abs()
                    < 1e-6
            );
            if index < 24 {
                assert_eq!(
                    fixture_level(index, 6.0, false).to_bits(),
                    fixture_level(index, 6.0, true).to_bits()
                );
            } else {
                assert_eq!(
                    fixture_level(index, 6.0, false).to_bits(),
                    0.0_f32.to_bits()
                );
            }
        }
    }
}
