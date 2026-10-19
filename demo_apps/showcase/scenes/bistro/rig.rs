//! One camera, material asset and light rig shared by the native viewer and captures.

use super::lighting::{LightingFixture, LightingScheme};
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::{SsgiQuality, SsrQuality};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const MODEL_FILE: &str = "bistro/bistro_exterior.glb";
pub const MANIFEST_FILE: &str = "bistro/scene_manifest.json";
pub const ENV_FILE: &str = "bistro/environment.hdr";
// The static night view has very high contrast on subpixel bulbs and foliage.
// Motion still uses the resolve's lower history weight and depth rejection.
pub const DEFAULT_TAA_FEEDBACK: f32 = 0.95;

#[derive(Debug, Clone)]
pub struct ViewSettings {
    pub eye: Vec3,
    pub target: Vec3,
    pub vertical_fov: f32,
    pub exposure: f32,
    pub environment_intensity: f32,
    pub light_scale: f32,
    pub distance_decay: f32,
    pub moon_intensity: f32,
    pub ssao: bool,
    pub ssr: bool,
    pub ssgi: bool,
    pub bloom_strength: f32,
    pub aa: AntiAliasingMode,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            // Replaced by the source-derived camera in scene_manifest.json.
            eye: Vec3::new(-2.0, 1.7, 8.0),
            target: Vec3::new(-1.0, 2.2, -15.0),
            vertical_fov: 50.0,
            exposure: 1.0,
            environment_intensity: 0.012,
            light_scale: 0.5,
            distance_decay: 2.0,
            moon_intensity: 0.2,
            ssao: true,
            ssr: true,
            ssgi: false,
            bloom_strength: 0.04,
            aa: AntiAliasingMode::TAA(TaaSettings {
                feedback_weight: DEFAULT_TAA_FEEDBACK,
                ..Default::default()
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Fixture {
    pub name: String,
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub range: f32,
    pub kind: String,
    pub target: Option<Vec3>,
    pub inner_cone: f32,
    pub outer_cone: f32,
    pub cast_shadows: bool,
}

#[derive(Debug, Clone)]
pub struct BistroManifest {
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub camera_fov: f32,
    pub fixtures: Vec<Fixture>,
    pub source: Value,
}

fn vector(value: &Value, key: &str) -> Result<Vec3, String> {
    let array = value[key]
        .as_array()
        .filter(|array| array.len() == 3)
        .ok_or_else(|| format!("Manifest {key} must have three coordinates"))?;
    let mut values = [0.0_f32; 3];
    for (index, item) in array.iter().enumerate() {
        values[index] = item
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("Manifest {key}[{index}] must be finite"))?
            as f32;
    }
    Ok(Vec3::from_array(values))
}

fn number(value: &Value, key: &str, fallback: f32) -> Result<f32, String> {
    match value.get(key) {
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .map(|number| number as f32)
            .ok_or_else(|| format!("Manifest {key} must be finite")),
        None => Ok(fallback),
    }
}

impl BistroManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let source: Value = serde_json::from_slice(
            &std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?,
        )
        .map_err(|error| format!("{}: {error}", path.display()))?;
        let camera = &source["camera"];
        let camera_eye = vector(camera, "position")?;
        let camera_target = vector(camera, "target")?;
        let camera_fov = number(camera, "vertical_fov_degrees", 50.0)?;
        if !(5.0..150.0).contains(&camera_fov) || camera_eye.distance_squared(camera_target) < 0.001
        {
            return Err("Manifest camera has an invalid field of view or look target".into());
        }
        let fixtures = source["lights"]
            .as_array()
            .ok_or("Manifest lights must be an array")?
            .iter()
            .enumerate()
            .map(|(index, fixture)| {
                let intensity = number(fixture, "intensity", 30.0)?;
                let range = number(fixture, "range", 8.0)?;
                if intensity < 0.0 || range <= 0.0 {
                    return Err(format!(
                        "Manifest light {index} has an invalid intensity/range"
                    ));
                }
                let color = vector(fixture, "color")?;
                if color.min_element() < 0.0 {
                    return Err(format!("Manifest light {index} has a negative color"));
                }
                Ok(Fixture {
                    name: fixture["name"].as_str().unwrap_or("Bistro fixture").into(),
                    position: vector(fixture, "position")?,
                    color,
                    intensity,
                    range,
                    kind: fixture["kind"].as_str().unwrap_or("point").into(),
                    target: fixture
                        .get("target")
                        .map(|_| vector(fixture, "target"))
                        .transpose()?,
                    inner_cone: number(fixture, "inner_cone", 0.45)?,
                    outer_cone: number(fixture, "outer_cone", 1.05)?,
                    cast_shadows: fixture["cast_shadows"].as_bool().unwrap_or(false),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            camera_eye,
            camera_target,
            camera_fov,
            fixtures,
            source,
        })
    }
}

#[derive(Clone)]
struct OriginalEmissive {
    handle: MaterialHandle,
    name: String,
    color: Vec3,
    intensity: f32,
}

pub struct BistroRig {
    pub camera: NodeHandle,
    pub moon: NodeHandle,
    /// Currently selected scheme lights; inactive pooled lights are excluded.
    pub fixtures: Vec<NodeHandle>,
    pub settings: ViewSettings,
    environment: TextureHandle,
    fixture_pool: HashMap<String, NodeHandle>,
    originals: Vec<OriginalEmissive>,
    originals_captured: bool,
    active_lighting: LightingScheme,
    requested_local_shadows: usize,
    active_local_shadow_names: Vec<String>,
}

impl BistroRig {
    pub fn new(
        scene: &mut Scene,
        environment: TextureHandle,
        aspect: f32,
        _manifest: &BistroManifest,
        settings: ViewSettings,
        lighting: &LightingScheme,
    ) -> Self {
        lighting
            .validate()
            .expect("Bistro lighting was validated before scene creation");
        let mut camera = Camera::new_perspective(settings.vertical_fov, aspect, 0.08);
        camera.set_aa_mode(settings.aa);
        let camera = scene.add_camera(camera);
        scene.set_name(camera, "Bistro reference camera");
        scene.active_camera = Some(camera);
        scene
            .edit_node(camera)
            .set_position_vec(settings.eye)
            .look_at(settings.target);
        let moon = scene.add_light(Light::new_directional(Vec3::ONE, 0.0));
        scene.set_name(moon, "Bistro night sky key");
        let mut rig = Self {
            camera,
            moon,
            fixtures: Vec::new(),
            settings,
            environment,
            fixture_pool: HashMap::new(),
            originals: Vec::new(),
            originals_captured: false,
            active_lighting: lighting.clone(),
            requested_local_shadows: 0,
            active_local_shadow_names: Vec::new(),
        };
        rig.apply_scene_lighting(scene, lighting);
        rig
    }

    pub fn lighting(&self) -> &LightingScheme {
        &self.active_lighting
    }

    /// Capture each material's actual loaded values once, before any scheme
    /// override. Reapplying a scheme never changes this restoration baseline.
    pub fn capture_original_emissive(
        &mut self,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<usize, String> {
        if self.originals_captured {
            return Ok(self.originals.len());
        }
        let mut handles = HashSet::new();
        let mut originals = Vec::new();
        for (_, mesh) in scene.meshes.iter() {
            if !handles.insert(mesh.material) {
                continue;
            }
            let material = assets
                .materials
                .get(mesh.material)
                .ok_or_else(|| "Bistro material was not ready for emissive capture".to_string())?;
            if let Some(physical) = material.as_physical() {
                let values = physical.uniforms();
                originals.push(OriginalEmissive {
                    handle: mesh.material,
                    name: material.name.as_deref().unwrap_or("").to_owned(),
                    color: values.emissive,
                    intensity: values.emissive_intensity,
                });
            }
        }
        if originals.is_empty() {
            return Err("Bistro emissive capture requires the loaded model".into());
        }
        self.originals = originals;
        self.originals_captured = true;
        Ok(self.originals.len())
    }

    /// Reconcile by stable light name. New names allocate once; other pooled
    /// nodes are hidden and disabled. Camera pose and antialiasing are untouched.
    pub fn apply_lighting(
        &mut self,
        scene: &mut Scene,
        assets: &AssetServer,
        lighting: &LightingScheme,
    ) -> Result<(), String> {
        lighting.validate()?;
        self.apply_emissive(assets, lighting)?;
        self.apply_scene_lighting(scene, lighting);
        Ok(())
    }

    fn apply_emissive(
        &self,
        assets: &AssetServer,
        lighting: &LightingScheme,
    ) -> Result<(), String> {
        if !self.originals_captured {
            // Construction precedes glTF loading. The loading-complete boundary
            // explicitly captures and applies again before the first warm frame.
            return Ok(());
        }
        let overrides: HashMap<_, _> = lighting
            .emissive
            .materials
            .iter()
            .map(|material| (material.name.as_str(), material))
            .collect();
        let scale = Vec3::from_array(lighting.emissive.color_scale);
        for original in &self.originals {
            let material = assets
                .materials
                .get(original.handle)
                .ok_or_else(|| format!("Bistro material disappeared: {}", original.name))?;
            let physical = material
                .as_physical()
                .ok_or_else(|| format!("Bistro material changed type: {}", original.name))?;
            let replacement = if lighting.emissive.restore_original {
                None
            } else {
                overrides.get(original.name.as_str()).copied()
            };
            let color = replacement.map_or(original.color, |value| Vec3::from_array(value.color));
            let intensity = replacement.map_or(original.intensity, |value| value.intensity);
            let mut uniforms = physical.uniforms_mut();
            uniforms.emissive = color * scale;
            uniforms.emissive_intensity = intensity * lighting.emissive.intensity_scale;
        }
        Ok(())
    }

    fn apply_scene_lighting(&mut self, scene: &mut Scene, lighting: &LightingScheme) {
        let mut shadow_candidates: Vec<_> = lighting
            .fixtures
            .iter()
            .enumerate()
            .filter(|(_, fixture)| fixture.cast_shadows && fixture.kind != "directional")
            .map(|(index, _)| index)
            .collect();
        self.requested_local_shadows = shadow_candidates.len();
        shadow_candidates.sort_by(|&left, &right| {
            Vec3::from_array(lighting.fixtures[left].position)
                .distance_squared(self.settings.eye)
                .total_cmp(
                    &Vec3::from_array(lighting.fixtures[right].position)
                        .distance_squared(self.settings.eye),
                )
                .then_with(|| left.cmp(&right))
        });
        shadow_candidates.truncate(lighting.local_shadow_budget);
        self.active_local_shadow_names = shadow_candidates
            .iter()
            .map(|&index| lighting.fixtures[index].name.clone())
            .collect();
        let active_names: HashSet<_> = lighting
            .fixtures
            .iter()
            .map(|fixture| fixture.name.as_str())
            .collect();
        for (name, &handle) in &self.fixture_pool {
            if !active_names.contains(name.as_str()) {
                if let Some(light) = scene.light_mut(handle) {
                    light.intensity = 0.0;
                    light.cast_shadows = false;
                }
                scene.edit_node(handle).set_visible(false);
            }
        }
        self.fixtures.clear();
        for (index, fixture) in lighting.fixtures.iter().enumerate() {
            let handle = *self
                .fixture_pool
                .entry(fixture.name.clone())
                .or_insert_with(|| {
                    let handle = scene.add_light(Light::new_point(Vec3::ONE, 0.0, fixture.range));
                    scene.set_name(handle, &fixture.name);
                    handle
                });
            if let Some(light) = scene.light_mut(handle) {
                let configured = fixture_light(fixture);
                // Retain the component's stable id and the node allocation.
                light.color = configured.color;
                light.intensity = configured.intensity;
                light.kind = configured.kind;
                light.set_distance_decay(fixture.distance_decay);
                light.cast_shadows = fixture.cast_shadows
                    && (fixture.kind == "directional" || shadow_candidates.contains(&index));
                light.shadow = Some(fixture.shadow.config());
            }
            scene
                .edit_node(handle)
                .set_visible(true)
                .set_position_vec(Vec3::from_array(fixture.position))
                .set_rotation(Quat::IDENTITY);
            if let Some(target) = fixture.target {
                let target = Vec3::from_array(target);
                let direction = (target - Vec3::from_array(fixture.position)).normalize();
                if direction.cross(Vec3::Y).length_squared() < 1e-4 {
                    // NodeEditor::look_at uses Y-up and deliberately ignores
                    // parallel directions. Downward road spots need an explicit
                    // rotation instead of silently retaining their -Z axis.
                    scene
                        .edit_node(handle)
                        .set_rotation(Quat::from_rotation_arc(Vec3::NEG_Z, direction));
                } else {
                    scene.edit_node(handle).look_at(target);
                }
            }
            self.fixtures.push(handle);
        }
        if let Some(moon) = scene.light_mut(self.moon) {
            moon.color = Vec3::from_array(lighting.moon.color);
            moon.intensity = lighting.moon.intensity;
            moon.cast_shadows = lighting.moon.cast_shadows;
            moon.shadow = Some(lighting.moon.shadow.config());
        }
        scene
            .edit_node(self.moon)
            .set_position_vec(Vec3::from_array(lighting.moon.position))
            .look_at(Vec3::from_array(lighting.moon.target));
        scene.background.set_mode(BackgroundMode::gradient(
            Vec3::from_array(lighting.sky.top).extend(1.0),
            Vec3::from_array(lighting.sky.bottom).extend(1.0),
        ));
        scene.environment.set_env_map(Some(self.environment));
        scene
            .environment
            .set_intensity(lighting.environment.intensity);
        scene
            .environment
            .set_ambient_light(Vec3::from_array(lighting.environment.ambient));
        scene.environment.rotation = lighting.environment.rotation;
        let tone = &lighting.tone;
        scene.tone_mapping.set_mode(match tone.mode.as_str() {
            "linear" => ToneMappingMode::Linear,
            "neutral" => ToneMappingMode::Neutral,
            "reinhard" => ToneMappingMode::Reinhard,
            "cineon" => ToneMappingMode::Cineon,
            "agx" => ToneMappingMode::AgX(myth::AgxLook::None),
            "agx_punchy" => ToneMappingMode::AgX(myth::AgxLook::Punchy),
            _ => ToneMappingMode::ACESFilmic,
        });
        scene.tone_mapping.set_exposure(tone.exposure);
        scene.tone_mapping.set_gamma(tone.gamma);
        scene.tone_mapping.set_contrast(tone.contrast);
        scene.tone_mapping.set_saturation(tone.saturation);
        scene
            .tone_mapping
            .set_vignette_intensity(tone.vignette_intensity);
        scene
            .tone_mapping
            .set_vignette_smoothness(tone.vignette_smoothness);
        scene
            .tone_mapping
            .set_vignette_color(Vec3::from_array(tone.vignette_color));
        scene.tone_mapping.set_film_grain(tone.film_grain);
        scene
            .tone_mapping
            .set_chromatic_aberration(tone.chromatic_aberration);
        scene.tone_mapping.set_lut_texture(None);
        scene
            .tone_mapping
            .set_lut_contribution(tone.lut_contribution);
        scene.bloom.set_enabled(lighting.bloom.enabled);
        scene.bloom.set_strength(lighting.bloom.strength);
        scene.bloom.set_radius(lighting.bloom.radius);
        scene
            .bloom
            .set_max_mip_levels(lighting.bloom.max_mip_levels);
        scene.bloom.set_karis_average(lighting.bloom.karis_average);
        scene.ssao.set_enabled(lighting.ssao.enabled);
        scene.ssao.set_radius(lighting.ssao.radius);
        scene.ssao.set_intensity(lighting.ssao.intensity);
        scene.ssao.set_bias(lighting.ssao.bias);
        scene.ssao.set_sample_count(lighting.ssao.sample_count);
        scene.ssr.set_enabled(lighting.ssr.enabled);
        scene.ssr.set_quality(match lighting.ssr.quality.as_str() {
            "low" => SsrQuality::Low,
            "medium" => SsrQuality::Medium,
            "ultra" => SsrQuality::Ultra,
            _ => SsrQuality::High,
        });
        {
            let source = &lighting.ssr;
            let mut target = scene.ssr.uniforms.write();
            target.ray_params = Vec4::from_array(source.ray_params);
            target.reprojection_params = Vec4::from_array(source.reprojection_params);
            target.fade_params = Vec4::from_array(source.fade_params);
            target.shading_params = Vec4::from_array(source.shading_params);
            target.temporal_params = Vec4::from_array(source.temporal_params);
            target.frame_params.y = source.max_steps;
            target.frame_params.z = u32::from(source.spatial_filter);
            target.frame_params.w = 0;
            target.denoise_params.x = source.spatial_radius;
            target.denoise_params.y = u32::from(source.half_resolution);
        }
        scene.ssgi.set_enabled(lighting.ssgi.enabled);
        scene
            .ssgi
            .set_quality(match lighting.ssgi.quality.as_str() {
                "low" => SsgiQuality::Low,
                "medium" => SsgiQuality::Medium,
                "ultra" => SsgiQuality::Ultra,
                _ => SsgiQuality::High,
            });
        {
            let source = &lighting.ssgi;
            let mut target = scene.ssgi.uniforms.write();
            target.ray_params = Vec4::from_array(source.ray_params);
            target.reprojection_params = Vec4::from_array(source.reprojection_params);
            target.lighting_params = Vec4::from_array(source.lighting_params);
            target.temporal_params = Vec4::from_array(source.temporal_params);
            target.merge_params = Vec4::from_array(source.merge_params);
            target.frame_params.y = source.max_steps;
            target.frame_params.z = u32::from(source.checkerboard);
            target.frame_params.w = 0;
            target.denoise_params.x = source.atrous_passes;
            target.denoise_params.y = source.atrous_step_size;
            target.denoise_params.z = u32::from(source.thickness_heuristic);
        }
        self.settings.exposure = tone.exposure;
        self.settings.environment_intensity = lighting.environment.intensity;
        self.settings.light_scale = lighting.source_light_scale;
        self.settings.moon_intensity = lighting.moon.intensity;
        self.settings.ssao = lighting.ssao.enabled;
        self.settings.ssr = lighting.ssr.enabled;
        self.settings.ssgi = lighting.ssgi.enabled;
        self.settings.bloom_strength = lighting.bloom.strength;
        if let Some(fixture) = lighting.fixtures.first() {
            self.settings.distance_decay = fixture.distance_decay;
        }
        self.active_lighting = lighting.clone();
        println!(
            "Bistro lighting {}: {} ({} active / {} pooled fixtures, {} local shadows)",
            lighting.id,
            lighting.name,
            self.fixtures.len(),
            self.fixture_pool.len(),
            self.active_local_shadow_names.len()
        );
    }

    pub fn reset_camera(&self, scene: &mut Scene) {
        scene
            .edit_node(self.camera)
            .set_position_vec(self.settings.eye)
            .look_at(self.settings.target);
    }

    pub fn set_exposure(&mut self, scene: &mut Scene, exposure: f32) {
        self.settings.exposure = exposure.clamp(0.05, 8.0);
        self.active_lighting.tone.exposure = self.settings.exposure;
        scene.tone_mapping.set_exposure(self.settings.exposure);
    }

    pub fn description(&self) -> Value {
        json!({
            "reference_camera": {"position": self.settings.eye.to_array(),
                "target": self.settings.target.to_array(), "vertical_fov_degrees": self.settings.vertical_fov},
            "lighting_scheme": {"id": self.active_lighting.id, "name": self.active_lighting.name,
                "source_light_scale": self.active_lighting.source_light_scale,
                "fixture_intensities_are_absolute": true, "pooled_fixtures": self.fixture_pool.len()},
            "exposure": self.settings.exposure,
            "environment_intensity": self.settings.environment_intensity,
            "light_scale": self.settings.light_scale,
            "moon_intensity": self.settings.moon_intensity,
            "fixture_lights": self.fixtures.len(),
            "punctual_distance_decay": self.settings.distance_decay,
            "requested_local_shadow_lights": self.requested_local_shadows,
            "active_local_shadow_lights": self.active_local_shadow_names.len(),
            "local_shadow_budget": self.active_lighting.local_shadow_budget,
            "local_shadow_names": self.active_local_shadow_names,
            "directional_moon_shadows": self.active_lighting.moon.cast_shadows,
            "ssao": self.settings.ssao, "ssr": self.settings.ssr, "ssgi": self.settings.ssgi,
            "anti_aliasing": format!("{:?}", self.settings.aa),
            "bloom_strength": self.settings.bloom_strength,
            "captured_original_emissive_materials": self.originals.len(),
        })
    }
}

fn fixture_light(fixture: &LightingFixture) -> Light {
    let color = Vec3::from_array(fixture.color);
    match fixture.kind.as_str() {
        "spot" => Light::new_spot(
            color,
            fixture.intensity,
            fixture.range,
            fixture.inner_cone,
            fixture.outer_cone,
        ),
        "directional" => Light::new_directional(color, fixture.intensity),
        _ => Light::new_point(color, fixture.intensity, fixture.range),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lighting::EmissiveMaterial;

    #[test]
    fn bistro_lighting_switch_preserves_pool_camera_and_original_emissive() {
        let asset_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets");
        let first = LightingScheme::load(&asset_dir.join("bistro/lighting/scheme-1.json"))
            .expect("frozen first lighting scheme");
        let mut second = LightingScheme::load(&asset_dir.join("bistro/lighting/scheme-2.json"))
            .expect("reference lighting scheme");
        let manifest = BistroManifest::load(&asset_dir.join(MANIFEST_FILE)).unwrap();
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let mut material = Material::new_physical(Vec4::ONE);
        material.name = Some("Bistro lighting restoration fixture".into());
        let original_color = Vec3::new(0.125, 0.25, 0.5);
        let original_intensity = 4.0;
        {
            let mut values = material.as_physical().unwrap().uniforms_mut();
            values.emissive = original_color;
            values.emissive_intensity = original_intensity;
        }
        let material = assets.materials.add(material);
        scene.add_mesh(Mesh::new(GeometryHandle::default(), material));
        let mut settings = ViewSettings::default();
        settings.aa = AntiAliasingMode::fxaa();
        settings.eye = manifest.camera_eye;
        settings.target = manifest.camera_target;
        settings.vertical_fov = manifest.camera_fov;
        let mut rig = BistroRig::new(
            &mut scene,
            TextureHandle::default(),
            16.0 / 9.0,
            &manifest,
            settings,
            &first,
        );
        assert_eq!(rig.capture_original_emissive(&scene, &assets).unwrap(), 1);
        rig.apply_lighting(&mut scene, &assets, &first).unwrap();

        // Switch after a free-flight edit, so an accidental camera reset is
        // observable even when the preset's original pose is unchanged.
        scene
            .edit_node(rig.camera)
            .set_position(3.0, 2.0, 1.0)
            .look_at(Vec3::new(-2.0, 3.0, -4.0));
        let camera_transform = scene.node(rig.camera).unwrap().transform;
        assert!(matches!(
            scene.camera(rig.camera).unwrap().aa_mode,
            AntiAliasingMode::FXAA(_)
        ));
        let camera_aa = scene
            .camera(rig.camera)
            .unwrap()
            .aa_mode
            .fxaa_settings()
            .copied();
        let original_lights: Vec<_> = rig
            .fixture_pool
            .iter()
            .map(|(name, &node)| (name.clone(), node, scene.light(node).unwrap().id()))
            .collect();
        let moon_id = scene.light(rig.moon).unwrap().id();

        let mut extra = first.fixtures[0].clone();
        extra.name = "Bistro switch test additional fill".into();
        extra.intensity = 7.0;
        extra.cast_shadows = false;
        second.fixtures.push(extra);
        second.emissive.restore_original = false;
        second.emissive.color_scale = [0.5, 1.0, 0.25];
        second.emissive.intensity_scale = 2.0;
        second.emissive.materials.push(EmissiveMaterial {
            name: "Bistro lighting restoration fixture".into(),
            color: [0.2, 0.4, 0.8],
            intensity: 5.0,
        });
        rig.apply_lighting(&mut scene, &assets, &second).unwrap();
        let pooled_node_count = scene.nodes.len();
        let pooled_light_count = scene.lights.len();
        let extra_node = rig.fixture_pool["Bistro switch test additional fill"];
        let extra_id = scene.light(extra_node).unwrap().id();

        for _ in 0..3 {
            rig.apply_lighting(&mut scene, &assets, &second).unwrap();
            let mut vertical_spots = 0;
            for fixture in second.fixtures.iter().filter(|light| light.kind == "spot") {
                let node = rig.fixture_pool[&fixture.name];
                let rotation = scene.node(node).unwrap().transform.rotation;
                let expected = (Vec3::from_array(fixture.target.expect("spot target"))
                    - Vec3::from_array(fixture.position))
                .normalize();
                let actual = (rotation * Vec3::NEG_Z).normalize();
                assert!(
                    actual.dot(expected) > 0.9999,
                    "Spotlight {} points {actual:?}, expected {expected:?}",
                    fixture.name
                );
                vertical_spots += usize::from(expected.cross(Vec3::Y).length_squared() < 1e-8);
            }
            assert!(
                vertical_spots > 0,
                "Exercise the Y-parallel road-fill direction"
            );
            let loaded = assets.materials.get(material).unwrap();
            let values = loaded.as_physical().unwrap().uniforms();
            assert_eq!(values.emissive, Vec3::new(0.1, 0.4, 0.2));
            assert_eq!(values.emissive_intensity, 10.0);
            drop(values);
            drop(loaded);
            // A second capture must not replace the original restoration base.
            assert_eq!(rig.capture_original_emissive(&scene, &assets).unwrap(), 1);
            assert!(scene.node(extra_node).unwrap().visible);
            assert_eq!(scene.light(extra_node).unwrap().intensity, 7.0);

            rig.apply_lighting(&mut scene, &assets, &first).unwrap();
            let loaded = assets.materials.get(material).unwrap();
            let values = loaded.as_physical().unwrap().uniforms();
            assert_eq!(values.emissive, original_color);
            assert_eq!(values.emissive_intensity, original_intensity);
            assert!(!scene.node(extra_node).unwrap().visible);
            assert_eq!(scene.light(extra_node).unwrap().intensity, 0.0);
            assert_eq!(scene.nodes.len(), pooled_node_count);
            assert_eq!(scene.lights.len(), pooled_light_count);
            assert_eq!(scene.light(extra_node).unwrap().id(), extra_id);
            assert_eq!(scene.light(rig.moon).unwrap().id(), moon_id);
            for (name, node, light_id) in &original_lights {
                assert_eq!(rig.fixture_pool[name], *node);
                assert_eq!(scene.light(*node).unwrap().id(), *light_id);
            }
            let after = scene.node(rig.camera).unwrap().transform;
            assert_eq!(after.position, camera_transform.position);
            assert_eq!(after.rotation, camera_transform.rotation);
            assert_eq!(after.scale, camera_transform.scale);
            assert!(matches!(
                scene.camera(rig.camera).unwrap().aa_mode,
                AntiAliasingMode::FXAA(_)
            ));
            assert_eq!(
                scene
                    .camera(rig.camera)
                    .unwrap()
                    .aa_mode
                    .fxaa_settings()
                    .copied(),
                camera_aa
            );
        }
    }
}
