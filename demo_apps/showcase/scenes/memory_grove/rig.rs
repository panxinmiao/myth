//! Original solid tree + known-albedo oriented Gaussian leaf surfaces.
use std::sync::Arc;

use half::f16;
use myth::ToneMappingMode;
use myth::prelude::*;
use myth::resources::tone_mapping::AgxLook;
use myth::resources::{
    GaussianAsset, GaussianAssetHandle, GaussianAssetSettings, GaussianColorSpace,
    GaussianPackedV1Page, GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding,
    GaussianPageId, GaussianShTable, GaussianSourceBasis,
};

pub const MODEL_FILE: &str = "memory_grove/memory_grove.glb";
pub const SURFELS_FILE: &str = "memory_grove/canopy.surfels";
pub const ENV_FILE: &str = "myth_orrery/studio.hdr";
pub const CAMERA_POSITION: Vec3 = Vec3::new(8.2, 5.6, 13.8);
pub const CAMERA_TARGET: Vec3 = Vec3::new(-0.45, 2.45, 0.0);
pub const CAMERA_FOV: f32 = 40.0;
#[allow(dead_code, reason = "Interactive reveal is settled in media captures")]
pub const REVEAL_SECONDS: f32 = 4.0;
pub const LOOP_SECONDS: f32 = 12.0;
#[allow(
    dead_code,
    reason = "Capture loads its explicitly selected asset directory"
)]
pub const CANOPY_BYTES: &[u8] =
    include_bytes!("../../../../examples/assets/memory_grove/canopy.surfels");

#[must_use]
pub fn camera_fov(aspect: f32) -> f32 {
    (2.0 * ((CAMERA_FOV.to_radians() * 0.5).tan() / aspect.clamp(0.1, 1.0)).atan()).to_degrees()
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("validated record"),
    )
}
fn scalar(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}
fn pack_half(a: f32, b: f32) -> u32 {
    u32::from(f16::from_f32(a).to_bits()) | (u32::from(f16::from_f32(b).to_bits()) << 16)
}

/// Decode the original offline sample file. Palette RGB is *known* linear
/// albedo, not photographic radiance. Each leaf has a proper tangent frame.
/// The mobile path keeps alternate leaves (all 18 surfels of each kept leaf).
pub fn load_canopy(bytes: &[u8], mobile: bool) -> Result<GaussianAsset, String> {
    if bytes.len() < 16 || &bytes[..8] != b"MGROVE1\0" {
        return Err("Memory Grove has an invalid leaf-surface header".into());
    }
    let count = word(bytes, 8) as usize;
    let palette_count = word(bytes, 12) as usize;
    if count == 0 || count > 120_000 || palette_count == 0 || palette_count > 256 {
        return Err("Memory Grove leaf-surface counts exceed the authoring budget".into());
    }
    let start = 16 + palette_count * 12;
    if bytes.len() != start + count * 44 {
        return Err("Memory Grove leaf-surface data is truncated".into());
    }
    let mut sh_words = Vec::with_capacity(palette_count * 2);
    for color in bytes[16..start].chunks_exact(12) {
        let c = Vec3::new(scalar(color, 0), scalar(color, 4), scalar(color, 8));
        if !c.is_finite() || c.min_element() < 0.0 || c.max_element() > 1.0 {
            return Err("Memory Grove palette must contain finite linear albedos".into());
        }
        let dc = (c - Vec3::splat(0.5)) / 0.282_094_8;
        sh_words.extend([pack_half(dc.x, dc.y), pack_half(dc.z, 0.0)]);
    }
    let mut splats = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count);
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for (index, record) in bytes[start..].chunks_exact(44).enumerate() {
        if mobile && (index / 18) % 2 == 1 {
            continue;
        }
        let p = Vec3::new(scalar(record, 0), scalar(record, 4), scalar(record, 8));
        let q = [
            scalar(record, 12),
            scalar(record, 16),
            scalar(record, 20),
            scalar(record, 24),
        ];
        let scale = [scalar(record, 28), scalar(record, 32), scalar(record, 36)];
        let color = word(record, 40);
        if color as usize >= palette_count {
            return Err("Memory Grove leaf has an invalid palette index".into());
        }
        let splat = GaussianPackedV1Splat::try_from_components(p.to_array(), q, scale, 0.94)
            .map_err(|error| format!("Invalid oriented Memory Grove leaf: {error}"))?;
        splats.push(splat);
        indices.push(color);
        // Include the full three-sigma support, not just source centres.
        let support = Vec3::splat(scale[0].max(scale[1]).max(scale[2]) * 3.0);
        minimum = minimum.min(p - support);
        maximum = maximum.max(p + support);
    }
    let sh = Arc::new(GaussianShTable::new(0, sh_words).map_err(|error| error.to_string())?);
    let packed =
        GaussianPackedV1Page::new(splats, sh, Some(indices)).map_err(|error| error.to_string())?;
    let page = GaussianPage::new(
        GaussianPageId::new(0),
        0,
        minimum,
        maximum,
        0,
        GaussianPageEncoding::MythPackedV1(packed),
    )
    .map_err(|error| error.to_string())?;
    GaussianAsset::new(
        vec![page],
        GaussianSourceBasis::IDENTITY,
        GaussianAssetSettings {
            mip_splatting: true,
            kernel_size: 0.3,
            color_space: GaussianColorSpace::LinRec709Display,
        },
    )
    .map_err(|error| error.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowMode {
    Natural,
    Off,
    #[allow(dead_code, reason = "Interactive directional shadow comparison")]
    MeshToLeaves,
    #[allow(dead_code, reason = "Interactive directional shadow comparison")]
    LeavesToMesh,
}
impl ShadowMode {
    #[allow(dead_code, reason = "Interactive selection uses numeric keys")]
    #[must_use]
    pub const fn from_index(index: u32) -> Self {
        match index {
            1 => Self::Off,
            2 => Self::MeshToLeaves,
            3 => Self::LeavesToMesh,
            _ => Self::Natural,
        }
    }
    #[allow(dead_code, reason = "The browser bridge uses this value")]
    #[must_use]
    pub const fn index(self) -> u32 {
        match self {
            Self::Natural => 0,
            Self::Off => 1,
            Self::MeshToLeaves => 2,
            Self::LeavesToMesh => 3,
        }
    }
}

pub struct GroveRig {
    #[allow(dead_code, reason = "Capture uses the authored camera without input")]
    pub camera: NodeHandle,
    pub canopy: NodeHandle,
    pub key: NodeHandle,
    mobile: bool,
}
impl GroveRig {
    /// Rebind the shared presentation rig to an already loaded editable scene.
    /// Construction does not mutate the scene or reset playback state.
    #[must_use]
    pub const fn from_nodes(
        camera: NodeHandle,
        canopy: NodeHandle,
        key: NodeHandle,
        mobile: bool,
    ) -> Self {
        Self {
            camera,
            canopy,
            key,
            mobile,
        }
    }

    pub fn new(
        scene: &mut Scene,
        environment: TextureHandle,
        canopy: GaussianAssetHandle,
        aspect: f32,
        mobile: bool,
        transparent: bool,
    ) -> Self {
        scene.background.set_mode(if transparent {
            BackgroundMode::color_with_alpha(0.0, 0.0, 0.0, 0.0)
        } else {
            BackgroundMode::gradient(
                Vec4::new(0.063, 0.087, 0.093, 1.0),
                Vec4::new(0.013, 0.025, 0.028, 1.0),
            )
        });
        scene.environment.set_env_map(Some(environment));
        scene.environment.set_intensity(0.38);
        scene
            .environment
            .set_ambient_light(Vec3::new(0.045, 0.060, 0.060));
        scene
            .tone_mapping
            .set_mode(ToneMappingMode::AgX(AgxLook::None));
        scene.tone_mapping.set_exposure(1.15);
        scene.tone_mapping.set_contrast(1.03);
        scene.tone_mapping.set_saturation(1.0);
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(!mobile);
        scene.ssao.set_radius(0.16);
        scene.ssao.set_intensity(0.7);
        scene.ssss.set_enabled(false);
        let mut key = Light::new_directional(Vec3::new(1.0, 0.88, 0.70), 2.8);
        if let Some(shadow) = key.shadow.as_mut() {
            shadow.map_size = if mobile { 1024 } else { 2048 };
            shadow.cascade_count = 1;
            shadow.max_shadow_distance = 30.0;
            shadow.normal_bias = 0.012;
        }
        let key = scene.add_light(key);
        let mut rim = Light::new_directional(Vec3::new(0.43, 0.72, 0.81), 1.3);
        rim.cast_shadows = false;
        let rim = scene.add_light(rim);
        scene
            .edit_node(rim)
            .set_position(-4.0, 6.0, -5.0)
            .look_at(CAMERA_TARGET);
        let canopy = scene.add_gaussian_asset("Oriented_Leaf_Canopy", canopy);
        let mut camera = Camera::new_perspective(camera_fov(aspect), aspect, 0.05);
        camera.set_aa_mode(AntiAliasingMode::FXAA(FxaaSettings::default()));
        let camera = scene.add_camera(camera);
        scene.active_camera = Some(camera);
        scene
            .edit_node(camera)
            .set_position_vec(CAMERA_POSITION)
            .look_at(CAMERA_TARGET);
        let rig = Self {
            camera,
            canopy,
            key,
            mobile,
        };
        rig.set_light(scene, 0.0);
        rig.apply_shadows(scene, ShadowMode::Natural);
        rig.present(scene, 1.0, false);
        rig
    }

    /// Every A/B selection freezes this same key pose. Exposure, fill and
    /// source albedo stay constant; only casting/receiving roles change.
    pub fn apply_shadows(&self, scene: &mut Scene, mode: ShadowMode) {
        let meshes: Vec<_> = scene.meshes.iter().map(|(handle, _)| handle).collect();
        let stage = scene.find_node_by_name("Stage");
        self.apply_shadows_to(scene, mode, &meshes, stage);
    }

    /// Apply the same reference lighting to one explicit model. Editor behaviors
    /// use this scoped entry point so multiple groves never change each other's
    /// shadow flags or a newly authored mesh elsewhere in the scene.
    pub fn apply_shadows_to(
        &self,
        scene: &mut Scene,
        mode: ShadowMode,
        meshes: &[NodeHandle],
        stage: Option<NodeHandle>,
    ) {
        let mesh_cast = matches!(mode, ShadowMode::Natural | ShadowMode::MeshToLeaves);
        let mesh_receive = matches!(mode, ShadowMode::Natural | ShadowMode::LeavesToMesh);
        let gs_cast =
            matches!(mode, ShadowMode::Natural | ShadowMode::LeavesToMesh) && !self.mobile;
        let gs_receive = matches!(mode, ShadowMode::Natural | ShadowMode::MeshToLeaves);
        for &handle in meshes {
            scene
                .edit_node(handle)
                .set_cast_shadows(mesh_cast)
                .set_receive_shadows(mesh_receive);
        }
        // The oversized backdrop is a receiver, never an occluder.
        if let Some(stage) = stage {
            scene.edit_node(stage).set_cast_shadows(false);
        }
        let mut native = GaussianNativeSurfaceSettings::max_density_plane();
        let material = native.material_mut();
        material.set_roughness(0.68).expect("valid leaf roughness");
        material.set_metalness(0.0).expect("dielectric leaf");
        material
            .set_baked_radiance_strength(0.0)
            .expect("source is known albedo");
        material
            .set_direct_strength(1.0)
            .expect("unit direct light");
        material.set_ibl_strength(0.55).expect("valid IBL strength");
        material
            .set_ambient_strength(1.0)
            .expect("unit ambient light");
        material.set_receive_shadows(gs_receive);
        scene.set_gaussian_native_surface(self.canopy, native);
        scene.set_gaussian_cast_shadows(self.canopy, gs_cast);
        if let Some(light) = scene.light_mut(self.key) {
            light.cast_shadows = mode != ShadowMode::Off;
        }
        self.set_light(scene, 0.0);
    }

    /// A short arc keeps the subject legible and brings genuine native
    /// diffuse/specular changes across the oriented source surfaces.
    pub fn set_light(&self, scene: &mut Scene, phase: f32) {
        let angle = -0.55 + phase * 0.75;
        scene
            .edit_node(self.key)
            .set_position(angle.sin() * 7.5, 8.0, angle.cos() * 7.5)
            .look_at(Vec3::new(-0.7, 2.5, 0.0));
    }

    pub fn present(&self, scene: &mut Scene, progress: f32, points: bool) {
        scene.set_gaussian_presentation(self.canopy, Self::presentation(progress, points));
    }

    /// Pure authored snapshot, also used for editor scene variants before Play.
    #[must_use]
    pub fn presentation(progress: f32, points: bool) -> GaussianPresentation {
        // Centre well below the plinth makes the radial front read as a
        // nearly vertical upward scan over the small tree's canopy.
        let mut reveal = GaussianRadialReveal::delayed_dual_wave(Vec3::new(0.0, -20.0, 0.0), 27.0)
            .expect("valid original crown bounds");
        reveal
            .set_linear_dual_wave(1.0, if points { 100.0 } else { 0.18 })
            .expect("positive wave timing");
        reveal.set_lift_height(0.10).expect("small authored lift");
        reveal
            .set_oscillation(0.0)
            .expect("no continuous leaf wobble");
        reveal.set_dot_shape(GaussianRadialDotShape::Spherical {
            clamp_to_source: false,
        });
        reveal.set_dot_size(0.012).expect("small point marks");
        reveal
            .set_dot_keep_fraction(0.20)
            .expect("sparse point comparison");
        reveal
            .set_dot_tint(Vec3::new(0.02, 0.10, 0.08))
            .expect("linear teal tint");
        reveal.set_dot_tint_strength(0.25).expect("subtle tint");
        reveal
            .set_lift_tint_strength(0.0)
            .expect("no artificial light front");
        reveal
            .set_visual_band_width(0.22)
            .expect("finite scan band");
        reveal
            .set_shape_band_width(0.35)
            .expect("finite restoration band");
        // Skip empty travel beneath the crown. 0.69 starts the first points
        // near the lowest leaves; progress one restores the *exact* asset.
        let p = if points {
            1.01 / 101.0
        } else {
            0.69 + progress.clamp(0.0, 1.0) * 0.31
        };
        reveal
            .set_progress(p)
            .expect("clamped presentation progress");
        reveal.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
        GaussianPresentation::new(GaussianReveal::Radial(reveal))
    }

    #[allow(
        dead_code,
        reason = "Deterministic absolute-time adapter used by capture"
    )]
    pub fn capture_time(&self, scene: &mut Scene, time: f32) {
        self.present(scene, 1.0, false);
        let phase = (time.rem_euclid(LOOP_SECONDS) / LOOP_SECONDS * std::f32::consts::TAU).sin();
        self.set_light(scene, phase);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_leaf_clump_then_full_canopy_have_valid_tangent_data() {
        let palette_bytes = word(CANOPY_BYTES, 12) as usize * 12;
        let mut clump = CANOPY_BYTES[..16 + palette_bytes + 720 * 44].to_vec();
        clump[8..12].copy_from_slice(&720_u32.to_le_bytes());
        assert_eq!(load_canopy(&clump, false).unwrap().num_points(), 720);
        assert_eq!(
            load_canopy(CANOPY_BYTES, false).unwrap().num_points(),
            39_600
        );
        assert_eq!(
            load_canopy(CANOPY_BYTES, true).unwrap().num_points(),
            19_800
        );
        for r in CANOPY_BYTES[16 + palette_bytes..].chunks_exact(44) {
            let q = Quat::from_xyzw(scalar(r, 16), scalar(r, 20), scalar(r, 24), scalar(r, 12));
            assert!((q.length_squared() - 1.0).abs() < 0.0001);
            assert!(scalar(r, 36) < scalar(r, 28).min(scalar(r, 32)) * 0.2);
        }
    }

    #[test]
    fn malformed_surface_file_is_rejected_before_packing() {
        assert!(load_canopy(&CANOPY_BYTES[..CANOPY_BYTES.len() - 1], false).is_err());
        let mut wrong_palette = CANOPY_BYTES.to_vec();
        let offset = 16 + word(CANOPY_BYTES, 12) as usize * 12 + 40;
        wrong_palette[offset..offset + 4].copy_from_slice(&999_u32.to_le_bytes());
        assert!(load_canopy(&wrong_palette, false).is_err());
    }
}
