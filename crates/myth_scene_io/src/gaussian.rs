//! Stable scene-document representation of Gaussian instance settings.
//!
//! Resource handles are supplied by the asset resolver at load time. All
//! presentation values are authored snapshots; this module does not save clocks,
//! streaming residency, GPU allocations, or application playback callbacks.

use glam::Vec3;
use myth_resources::GaussianAssetHandle;
use myth_scene::{
    GaussianClip, GaussianGridReveal, GaussianInstance, GaussianLodConstraint,
    GaussianNativeApproximateMaterial, GaussianNativeSurfaceMode, GaussianNativeSurfaceSettings,
    GaussianPresentation, GaussianRadialDotShape, GaussianRadialDualWave, GaussianRadialReveal,
    GaussianRadialRevealFinish, GaussianRadialRevealMode, GaussianRadialTintBlend, GaussianReveal,
};
use serde::{Deserialize, Serialize};

use crate::{Result, SceneIoError};

/// One Gaussian component, referencing an asset by its document-local ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianDocument {
    pub asset: String,
    pub presentation: GaussianPresentationDocument,
    pub clip: Option<GaussianClipDocument>,
    pub lod_constraint: GaussianLodDocument,
    pub native_surface: GaussianNativeSurfaceDocument,
    pub cast_shadows: bool,
}

impl GaussianDocument {
    /// Captures every authored field of a runtime Gaussian component.
    pub fn from_runtime(instance: &GaussianInstance, asset_id: String) -> Result<Self> {
        let GaussianInstance {
            asset: _,
            presentation,
            clip,
            lod_constraint,
            native_surface,
            cast_shadows,
        } = *instance;
        let document = Self {
            asset: asset_id,
            presentation: GaussianPresentationDocument::from_runtime(presentation),
            clip: clip.map(|clip| GaussianClipDocument {
                minimum: clip.minimum().to_array(),
                maximum: clip.maximum().to_array(),
            }),
            lod_constraint: match lod_constraint {
                GaussianLodConstraint::Progressive => GaussianLodDocument::Progressive,
                GaussianLodConstraint::Adaptive => GaussianLodDocument::Adaptive,
                GaussianLodConstraint::CoarsestOnly => GaussianLodDocument::CoarsestOnly,
                _ => {
                    return Err(SceneIoError::Unsupported(
                        "unknown Gaussian LOD constraint".into(),
                    ));
                }
            },
            native_surface: GaussianNativeSurfaceDocument::from_runtime(native_surface)?,
            cast_shadows,
        };
        document.validate()?;
        Ok(document)
    }

    /// Rebuilds a component using a freshly resolved asset handle.
    pub fn to_runtime(&self, asset: GaussianAssetHandle) -> Result<GaussianInstance> {
        self.validate_asset_id()?;
        Ok(GaussianInstance {
            asset,
            presentation: self.presentation.to_runtime()?,
            clip: self
                .clip
                .map(GaussianClipDocument::to_runtime)
                .transpose()?,
            lod_constraint: match self.lod_constraint {
                GaussianLodDocument::Progressive => GaussianLodConstraint::Progressive,
                GaussianLodDocument::Adaptive => GaussianLodConstraint::Adaptive,
                GaussianLodDocument::CoarsestOnly => GaussianLodConstraint::CoarsestOnly,
            },
            native_surface: self.native_surface.to_runtime()?,
            cast_shadows: self.cast_shadows,
        })
    }

    /// Checks semantic invariants using the runtime's validated constructors.
    ///
    /// Asset existence is checked separately by the document asset resolver.
    pub fn validate(&self) -> Result<()> {
        self.validate_asset_id()?;
        self.presentation.to_runtime()?;
        if let Some(clip) = &self.clip {
            clip.to_runtime()?;
        }
        self.native_surface.to_runtime()?;
        Ok(())
    }

    fn validate_asset_id(&self) -> Result<()> {
        if self.asset.trim().is_empty() {
            return Err(SceneIoError::Invalid(
                "Gaussian asset reference must not be empty".into(),
            ));
        }
        Ok(())
    }
}

/// Clipping bounds in canonical Gaussian render-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianClipDocument {
    pub minimum: [f32; 3],
    pub maximum: [f32; 3],
}

impl GaussianClipDocument {
    fn to_runtime(self) -> Result<GaussianClip> {
        GaussianClip::new(
            Vec3::from_array(self.minimum),
            Vec3::from_array(self.maximum),
        )
        .map_err(invalid)
    }
}

/// Streamed LOD selection policy. Residency is deliberately not persisted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianLodDocument {
    Progressive,
    Adaptive,
    CoarsestOnly,
}

/// Native raster surface controls, including material values when disabled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianNativeSurfaceDocument {
    pub mode: GaussianNativeSurfaceModeDocument,
    pub alpha_cutoff: f32,
    pub material: GaussianNativeMaterialDocument,
}

impl GaussianNativeSurfaceDocument {
    fn from_runtime(settings: GaussianNativeSurfaceSettings) -> Result<Self> {
        Ok(Self {
            mode: match settings.mode() {
                GaussianNativeSurfaceMode::Disabled => GaussianNativeSurfaceModeDocument::Disabled,
                GaussianNativeSurfaceMode::MaxDensityPlane => {
                    GaussianNativeSurfaceModeDocument::MaxDensityPlane
                }
                _ => {
                    return Err(SceneIoError::Unsupported(
                        "unknown Gaussian native surface mode".into(),
                    ));
                }
            },
            alpha_cutoff: settings.alpha_cutoff(),
            material: GaussianNativeMaterialDocument::from_runtime(*settings.material()),
        })
    }

    fn to_runtime(&self) -> Result<GaussianNativeSurfaceSettings> {
        let mut settings = GaussianNativeSurfaceSettings::default();
        settings.set_mode(match self.mode {
            GaussianNativeSurfaceModeDocument::Disabled => GaussianNativeSurfaceMode::Disabled,
            GaussianNativeSurfaceModeDocument::MaxDensityPlane => {
                GaussianNativeSurfaceMode::MaxDensityPlane
            }
        });
        settings
            .set_alpha_cutoff(self.alpha_cutoff)
            .map_err(invalid)?;
        settings.set_material(self.material.to_runtime()?);
        Ok(settings)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianNativeSurfaceModeDocument {
    Disabled,
    MaxDensityPlane,
}

/// Approximate material values used by native Gaussian lighting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianNativeMaterialDocument {
    pub roughness: f32,
    pub metalness: f32,
    pub baked_radiance_strength: f32,
    pub direct_strength: f32,
    pub ibl_strength: f32,
    pub ambient_strength: f32,
    pub receive_shadows: bool,
}

impl GaussianNativeMaterialDocument {
    fn from_runtime(material: GaussianNativeApproximateMaterial) -> Self {
        Self {
            roughness: material.roughness(),
            metalness: material.metalness(),
            baked_radiance_strength: material.baked_radiance_strength(),
            direct_strength: material.direct_strength(),
            ibl_strength: material.ibl_strength(),
            ambient_strength: material.ambient_strength(),
            receive_shadows: material.receive_shadows(),
        }
    }

    fn to_runtime(&self) -> Result<GaussianNativeApproximateMaterial> {
        let mut material = GaussianNativeApproximateMaterial::default();
        material.set_roughness(self.roughness).map_err(invalid)?;
        material.set_metalness(self.metalness).map_err(invalid)?;
        material
            .set_baked_radiance_strength(self.baked_radiance_strength)
            .map_err(invalid)?;
        material
            .set_direct_strength(self.direct_strength)
            .map_err(invalid)?;
        material
            .set_ibl_strength(self.ibl_strength)
            .map_err(invalid)?;
        material
            .set_ambient_strength(self.ambient_strength)
            .map_err(invalid)?;
        material.set_receive_shadows(self.receive_shadows);
        Ok(material)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianPresentationDocument {
    pub reveal: GaussianRevealDocument,
}

impl GaussianPresentationDocument {
    fn from_runtime(presentation: GaussianPresentation) -> Self {
        let GaussianPresentation { reveal } = presentation;
        Self {
            reveal: match reveal {
                GaussianReveal::None => GaussianRevealDocument::None,
                GaussianReveal::Radial(reveal) => GaussianRevealDocument::Radial(
                    GaussianRadialRevealDocument::from_runtime(reveal),
                ),
                GaussianReveal::Grid(reveal) => {
                    GaussianRevealDocument::Grid(GaussianGridRevealDocument::from_runtime(reveal))
                }
            },
        }
    }

    fn to_runtime(&self) -> Result<GaussianPresentation> {
        Ok(GaussianPresentation::new(match &self.reveal {
            GaussianRevealDocument::None => GaussianReveal::None,
            GaussianRevealDocument::Radial(reveal) => GaussianReveal::Radial(reveal.to_runtime()?),
            GaussianRevealDocument::Grid(reveal) => GaussianReveal::Grid(reveal.to_runtime()?),
        }))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "settings",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum GaussianRevealDocument {
    None,
    Radial(GaussianRadialRevealDocument),
    Grid(GaussianGridRevealDocument),
}

/// Complete radial reveal snapshot, including independent visual/shape bands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianRadialRevealDocument {
    pub center: [f32; 3],
    pub progress: f32,
    pub end_radius: f32,
    pub visual_band_width: f32,
    pub shape_band_width: f32,
    pub lift_height: f32,
    pub dot_scale: f32,
    pub dot_size: f32,
    pub dot_keep_fraction: f32,
    pub oscillation: f32,
    pub dot_tint: [f32; 3],
    pub dot_tint_strength: f32,
    pub lift_tint: [f32; 3],
    pub lift_tint_strength: f32,
    pub mode: GaussianRadialModeDocument,
    pub dot_shape: GaussianDotShapeDocument,
    pub tint_blend: GaussianTintBlendDocument,
    pub finish: GaussianRevealFinishDocument,
}

impl GaussianRadialRevealDocument {
    fn from_runtime(reveal: GaussianRadialReveal) -> Self {
        Self {
            center: reveal.center().to_array(),
            progress: reveal.progress(),
            end_radius: reveal.end_radius(),
            visual_band_width: reveal.visual_band_width(),
            shape_band_width: reveal.shape_band_width(),
            lift_height: reveal.lift_height(),
            dot_scale: reveal.dot_scale(),
            dot_size: reveal.dot_size(),
            dot_keep_fraction: reveal.dot_keep_fraction(),
            oscillation: reveal.oscillation(),
            dot_tint: reveal.dot_tint().to_array(),
            dot_tint_strength: reveal.dot_tint_strength(),
            lift_tint: reveal.lift_tint().to_array(),
            lift_tint_strength: reveal.lift_tint_strength(),
            mode: match reveal.mode() {
                GaussianRadialRevealMode::CompactBand => GaussianRadialModeDocument::CompactBand,
                GaussianRadialRevealMode::DelayedDualWave(timing) => {
                    GaussianRadialModeDocument::DelayedDualWave {
                        speed: timing.speed(),
                        acceleration: timing.acceleration(),
                        delay: timing.delay(),
                    }
                }
            },
            dot_shape: match reveal.dot_shape() {
                GaussianRadialDotShape::ScaledSource => GaussianDotShapeDocument::ScaledSource,
                GaussianRadialDotShape::Spherical { clamp_to_source } => {
                    GaussianDotShapeDocument::Spherical { clamp_to_source }
                }
            },
            tint_blend: match reveal.tint_blend() {
                GaussianRadialTintBlend::Mix => GaussianTintBlendDocument::Mix,
                GaussianRadialTintBlend::Additive => GaussianTintBlendDocument::Additive,
            },
            finish: match reveal.finish() {
                GaussianRadialRevealFinish::HoldLastFrame => {
                    GaussianRevealFinishDocument::HoldLastFrame
                }
                GaussianRadialRevealFinish::RestoreBaseline => {
                    GaussianRevealFinishDocument::RestoreBaseline
                }
            },
        }
    }

    fn to_runtime(&self) -> Result<GaussianRadialReveal> {
        let mut reveal = GaussianRadialReveal::new(Vec3::from_array(self.center), self.end_radius)
            .map_err(invalid)?;
        reveal.set_progress(self.progress).map_err(invalid)?;
        reveal
            .set_visual_band_width(self.visual_band_width)
            .map_err(invalid)?;
        reveal
            .set_shape_band_width(self.shape_band_width)
            .map_err(invalid)?;
        reveal.set_lift_height(self.lift_height).map_err(invalid)?;
        reveal.set_dot_scale(self.dot_scale).map_err(invalid)?;
        reveal.set_dot_size(self.dot_size).map_err(invalid)?;
        reveal
            .set_dot_keep_fraction(self.dot_keep_fraction)
            .map_err(invalid)?;
        reveal.set_oscillation(self.oscillation).map_err(invalid)?;
        reveal
            .set_dot_tint(Vec3::from_array(self.dot_tint))
            .map_err(invalid)?;
        reveal
            .set_dot_tint_strength(self.dot_tint_strength)
            .map_err(invalid)?;
        reveal
            .set_lift_tint(Vec3::from_array(self.lift_tint))
            .map_err(invalid)?;
        reveal
            .set_lift_tint_strength(self.lift_tint_strength)
            .map_err(invalid)?;
        reveal
            .set_mode(match self.mode {
                GaussianRadialModeDocument::CompactBand => GaussianRadialRevealMode::CompactBand,
                GaussianRadialModeDocument::DelayedDualWave {
                    speed,
                    acceleration,
                    delay,
                } => GaussianRadialRevealMode::DelayedDualWave(
                    GaussianRadialDualWave::new(speed, acceleration, delay).map_err(invalid)?,
                ),
            })
            .map_err(invalid)?;
        reveal.set_dot_shape(match self.dot_shape {
            GaussianDotShapeDocument::ScaledSource => GaussianRadialDotShape::ScaledSource,
            GaussianDotShapeDocument::Spherical { clamp_to_source } => {
                GaussianRadialDotShape::Spherical { clamp_to_source }
            }
        });
        reveal.set_tint_blend(match self.tint_blend {
            GaussianTintBlendDocument::Mix => GaussianRadialTintBlend::Mix,
            GaussianTintBlendDocument::Additive => GaussianRadialTintBlend::Additive,
        });
        reveal.set_finish(match self.finish {
            GaussianRevealFinishDocument::HoldLastFrame => {
                GaussianRadialRevealFinish::HoldLastFrame
            }
            GaussianRevealFinishDocument::RestoreBaseline => {
                GaussianRadialRevealFinish::RestoreBaseline
            }
        });
        Ok(reveal)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianRadialModeDocument {
    CompactBand,
    DelayedDualWave {
        speed: f32,
        acceleration: f32,
        delay: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianDotShapeDocument {
    ScaledSource,
    Spherical { clamp_to_source: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianTintBlendDocument {
    Mix,
    Additive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GaussianRevealFinishDocument {
    HoldLastFrame,
    RestoreBaseline,
}

/// Complete grid reveal snapshot, including its explicitly authored progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianGridRevealDocument {
    pub center: [f32; 3],
    pub progress: f32,
    pub block_count: u32,
    pub block_size: f32,
    pub delay: f32,
    pub duration: f32,
    pub dot_size: f32,
    pub move_tint: [f32; 3],
    pub move_tint_intensity: f32,
    pub land_tint: [f32; 3],
    pub land_duration: f32,
    pub end_radius: f32,
}

impl GaussianGridRevealDocument {
    fn from_runtime(reveal: GaussianGridReveal) -> Self {
        Self {
            center: reveal.center().to_array(),
            progress: reveal.progress(),
            block_count: reveal.block_count(),
            block_size: reveal.block_size(),
            delay: reveal.delay(),
            duration: reveal.duration(),
            dot_size: reveal.dot_size(),
            move_tint: reveal.move_tint().to_array(),
            move_tint_intensity: reveal.move_tint_intensity(),
            land_tint: reveal.land_tint().to_array(),
            land_duration: reveal.land_duration(),
            end_radius: reveal.end_radius(),
        }
    }

    fn to_runtime(&self) -> Result<GaussianGridReveal> {
        // Start with minimal timing/extent so valid authored combinations cannot
        // overflow solely because a constructor's unrelated defaults are larger.
        let mut reveal =
            GaussianGridReveal::new(Vec3::from_array(self.center), 1.0).map_err(invalid)?;
        reveal.set_delay(0.0).map_err(invalid)?;
        reveal.set_duration(f32::from_bits(1)).map_err(invalid)?;
        reveal.set_land_duration(0.0).map_err(invalid)?;
        reveal.set_block_size(f32::from_bits(1)).map_err(invalid)?;
        reveal.set_end_radius(self.end_radius).map_err(invalid)?;
        reveal.set_progress(self.progress).map_err(invalid)?;
        reveal.set_block_count(self.block_count).map_err(invalid)?;
        reveal.set_block_size(self.block_size).map_err(invalid)?;
        reveal.set_delay(self.delay).map_err(invalid)?;
        reveal.set_duration(self.duration).map_err(invalid)?;
        reveal.set_dot_size(self.dot_size).map_err(invalid)?;
        reveal
            .set_move_tint(Vec3::from_array(self.move_tint))
            .map_err(invalid)?;
        reveal
            .set_move_tint_intensity(self.move_tint_intensity)
            .map_err(invalid)?;
        reveal
            .set_land_tint(Vec3::from_array(self.land_tint))
            .map_err(invalid)?;
        reveal
            .set_land_duration(self.land_duration)
            .map_err(invalid)?;
        Ok(reveal)
    }
}

fn invalid(error: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(instance: GaussianInstance) {
        let document = GaussianDocument::from_runtime(&instance, "gaussian-source".into()).unwrap();
        let json = serde_json::to_string_pretty(&document).unwrap();
        let restored: GaussianDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, document);
        assert_eq!(restored.asset, "gaussian-source");
        assert_eq!(restored.to_runtime(instance.asset).unwrap(), instance);
    }

    #[test]
    fn gaussian_instance_roundtrip_preserves_clip_native_material_and_lod() {
        for lod_constraint in [
            GaussianLodConstraint::Progressive,
            GaussianLodConstraint::Adaptive,
            GaussianLodConstraint::CoarsestOnly,
        ] {
            for mode in [
                GaussianNativeSurfaceMode::Disabled,
                GaussianNativeSurfaceMode::MaxDensityPlane,
            ] {
                let mut instance = GaussianInstance::new(GaussianAssetHandle::default());
                instance.clip = Some(
                    GaussianClip::new(Vec3::new(-3.0, -2.0, -1.0), Vec3::new(5.0, 6.0, 7.0))
                        .unwrap(),
                );
                instance.lod_constraint = lod_constraint;
                instance.cast_shadows = true;
                instance.native_surface.set_mode(mode);
                instance.native_surface.set_alpha_cutoff(0.42).unwrap();
                let material = instance.native_surface.material_mut();
                material.set_roughness(0.23).unwrap();
                material.set_metalness(0.64).unwrap();
                material.set_baked_radiance_strength(1.2).unwrap();
                material.set_direct_strength(2.3).unwrap();
                material.set_ibl_strength(3.4).unwrap();
                material.set_ambient_strength(4.5).unwrap();
                material.set_receive_shadows(false);
                roundtrip(instance);
            }
        }
    }

    #[test]
    fn radial_reveal_roundtrip_preserves_both_modes_and_independent_parameters() {
        for mode in [
            GaussianRadialRevealMode::CompactBand,
            GaussianRadialRevealMode::DelayedDualWave(
                GaussianRadialDualWave::new(2.0, 0.7, 1.3).unwrap(),
            ),
        ] {
            let mut reveal = GaussianRadialReveal::new(Vec3::new(1.0, -2.0, 3.0), 20.0).unwrap();
            reveal.set_mode(mode).unwrap();
            reveal.set_progress(0.41).unwrap();
            reveal.set_visual_band_width(2.7).unwrap();
            reveal.set_shape_band_width(3.8).unwrap();
            reveal.set_lift_height(0.57).unwrap();
            reveal.set_dot_scale(0.12).unwrap();
            reveal.set_dot_size(0.034).unwrap();
            reveal.set_dot_keep_fraction(0.35).unwrap();
            reveal.set_oscillation(0.67).unwrap();
            reveal.set_dot_tint(Vec3::new(4.0, 3.0, 2.0)).unwrap();
            reveal.set_dot_tint_strength(0.31).unwrap();
            reveal.set_lift_tint(Vec3::new(2.0, 5.0, 1.0)).unwrap();
            reveal.set_lift_tint_strength(0.72).unwrap();
            reveal.set_dot_shape(GaussianRadialDotShape::Spherical {
                clamp_to_source: false,
            });
            reveal.set_tint_blend(GaussianRadialTintBlend::Additive);
            reveal.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
            roundtrip(GaussianInstance::with_presentation(
                GaussianAssetHandle::default(),
                GaussianPresentation::new(GaussianReveal::Radial(reveal)),
            ));
        }
        roundtrip(GaussianInstance::with_presentation(
            GaussianAssetHandle::default(),
            GaussianPresentation::new(GaussianReveal::Radial(
                GaussianRadialReveal::new(Vec3::ZERO, 3.0).unwrap(),
            )),
        ));
    }

    #[test]
    fn grid_reveal_roundtrip_preserves_all_parameters() {
        let mut reveal = GaussianGridReveal::new(Vec3::new(3.0, -4.0, 5.0), 40.0).unwrap();
        reveal.set_progress(0.53).unwrap();
        reveal.set_block_count(17).unwrap();
        reveal.set_block_size(3.5).unwrap();
        reveal.set_delay(0.12).unwrap();
        reveal.set_duration(1.7).unwrap();
        reveal.set_dot_size(0.025).unwrap();
        reveal.set_move_tint(Vec3::new(4.0, 1.0, 2.0)).unwrap();
        reveal.set_move_tint_intensity(0.43).unwrap();
        reveal.set_land_tint(Vec3::new(1.0, 7.0, 2.0)).unwrap();
        reveal.set_land_duration(1.4).unwrap();
        roundtrip(GaussianInstance::with_presentation(
            GaussianAssetHandle::default(),
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
        ));
    }

    #[test]
    fn invalid_and_unknown_gaussian_settings_are_rejected() {
        let baseline = GaussianDocument::from_runtime(
            &GaussianInstance::new(GaussianAssetHandle::default()),
            "source".into(),
        )
        .unwrap();
        let mut invalid_document = baseline.clone();
        invalid_document.asset = "  ".into();
        assert!(invalid_document.validate().is_err());
        invalid_document = baseline.clone();
        invalid_document.native_surface.material.direct_strength = f32::NAN;
        assert!(invalid_document.validate().is_err());
        invalid_document = baseline.clone();
        invalid_document.clip = Some(GaussianClipDocument {
            minimum: [1.0; 3],
            maximum: [1.0; 3],
        });
        assert!(invalid_document.validate().is_err());
        let mut json = serde_json::to_value(&baseline).unwrap();
        json["native_surface"]["material"]["unrecognized"] = serde_json::json!(1);
        assert!(serde_json::from_value::<GaussianDocument>(json).is_err());
        let mut json = serde_json::to_value(&baseline).unwrap();
        json["presentation"]["reveal"]["ignored"] = serde_json::json!(true);
        assert!(serde_json::from_value::<GaussianDocument>(json).is_err());
    }

    #[test]
    fn reveal_validation_rejects_bad_progress_motion_and_grid_timing() {
        let mut radial = GaussianRadialRevealDocument::from_runtime(
            GaussianRadialReveal::new(Vec3::ZERO, 5.0).unwrap(),
        );
        radial.progress = 1.01;
        assert!(radial.to_runtime().is_err());
        radial.progress = 0.0;
        radial.mode = GaussianRadialModeDocument::DelayedDualWave {
            speed: 0.0,
            acceleration: 0.0,
            delay: 1.0,
        };
        assert!(radial.to_runtime().is_err());
        let mut grid = GaussianGridRevealDocument::from_runtime(
            GaussianGridReveal::new(Vec3::ZERO, 5.0).unwrap(),
        );
        grid.block_count = 1;
        assert!(grid.to_runtime().is_err());
        grid.block_count = 10;
        grid.delay = f32::MAX;
        assert!(grid.to_runtime().is_err());
    }

    #[test]
    fn grid_restore_does_not_overflow_due_to_constructor_default_timing() {
        let mut reveal = GaussianGridReveal::new(Vec3::ZERO, 1.0).unwrap();
        reveal.set_delay(0.0).unwrap();
        reveal.set_duration(f32::MAX).unwrap();
        reveal.set_end_radius(f32::MAX).unwrap();
        roundtrip(GaussianInstance::with_presentation(
            GaussianAssetHandle::default(),
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
        ));
    }
}
