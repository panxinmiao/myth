use glam::Vec3;
use std::hash::{Hash, Hasher};
use uuid::Uuid;

/// Light flag marking a directional light as the sun.
pub const LIGHT_FLAG_IS_SUN: u32 = 1 << 0;
/// Light flag marking a directional light as the moon.
pub const LIGHT_FLAG_IS_MOON: u32 = 1 << 1;

/// Shadow-map filtering, selected independently for each light.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ShadowFilter {
    /// Fixed-size percentage-closer filtering (the compatibility default).
    #[default]
    Pcf,
    /// Contact-hardening percentage-closer soft shadows.
    Pcss,
}

#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub bias: f32,
    pub normal_bias: f32,
    pub map_size: u32,
    /// Number of cascades for directional light CSM (1-4, default 4).
    /// Ignored for spot/point lights.
    pub cascade_count: u32,
    /// Blend factor between logarithmic and uniform cascade split (0.0-1.0, default 0.5).
    pub cascade_split_lambda: f32,
    /// Maximum shadow distance for directional lights (default 100.0).
    /// Beyond this distance, no shadow is rendered.
    pub max_shadow_distance: f32,
    pub filter: ShadowFilter,
    /// Effective world-space emitter radius for point/spot PCSS shadows.
    /// Rectangular lights derive their emitter size from their transformed panel.
    pub light_radius: f32,
    /// Directional PCSS emitter angular radius in radians (default: solar disc).
    pub angular_radius: f32,
    /// PCSS blocker-search sample budget, clamped to 1..=64 by extraction.
    pub blocker_samples: u32,
    /// PCSS filtering sample budget, clamped to 1..=64 by extraction.
    pub filter_samples: u32,
    /// Maximum PCSS search/filter radius in shadow-map texels, clamped to 1..=64.
    pub max_filter_radius: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            bias: 0.0,
            normal_bias: 0.02,
            map_size: 2048,
            cascade_count: 4,
            cascade_split_lambda: 0.5,
            max_shadow_distance: 100.0,
            filter: ShadowFilter::Pcf,
            light_radius: 0.1,
            angular_radius: 0.00465,
            blocker_samples: 16,
            filter_samples: 32,
            max_filter_radius: 32.0,
        }
    }
}

impl ShadowConfig {
    /// Default budget for an optional rectangular main light (six 512px faces).
    #[must_use]
    pub fn for_rect_area() -> Self {
        Self {
            map_size: 512,
            ..Self::default()
        }
    }

    /// Returns finite, bounded settings for shadow allocation and GPU evaluation.
    /// Authored values are retained on the scene component.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        fn finite(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
            if value.is_finite() {
                value.clamp(min, max)
            } else {
                fallback
            }
        }

        let defaults = Self::default();
        Self {
            bias: finite(self.bias, defaults.bias, f32::MIN, f32::MAX),
            normal_bias: finite(self.normal_bias, defaults.normal_bias, f32::MIN, f32::MAX),
            map_size: self.map_size.max(1),
            cascade_count: self.cascade_count.clamp(1, 4),
            cascade_split_lambda: finite(self.cascade_split_lambda, 0.5, 0.0, 1.0),
            max_shadow_distance: if self.max_shadow_distance.is_finite()
                && self.max_shadow_distance > 0.0
            {
                self.max_shadow_distance
            } else {
                defaults.max_shadow_distance
            },
            filter: self.filter,
            light_radius: finite(self.light_radius, defaults.light_radius, 0.0, 1.0e6),
            angular_radius: finite(self.angular_radius, defaults.angular_radius, 0.0, 0.5),
            blocker_samples: self.blocker_samples.clamp(1, 64),
            filter_samples: self.filter_samples.clamp(1, 64),
            max_filter_radius: finite(self.max_filter_radius, 32.0, 1.0, 64.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DirectionalLight {
    // cascades: u32,
}

#[derive(Debug, Clone)]
pub struct PointLight {
    pub range: f32,
}

#[derive(Debug, Clone)]
pub struct SpotLight {
    pub range: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
}

/// A single-sided rectangular emitter in the node's local XY plane, facing -Z.
///
/// Node transforms act on both half axes, preserving roll, non-uniform scale,
/// and shear. The emitting normal is the negative cross product of the world
/// half-width and half-height axes: mirroring one in-plane axis flips the
/// emitting side, while mirroring both preserves it. Z scale alone has no effect.
/// Numerically degenerate panels (including almost-collinear sheared axes) and
/// parameters whose GPU distance/area calculations overflow are disabled.
/// Optional shadows approximate the panel's visibility using a central cube map.
/// At most four visible CPU rectangular lights cast shadows in a frame.
#[derive(Debug, Clone)]
pub struct RectAreaLight {
    /// Full local-space width. Must be finite and positive.
    pub width: f32,
    /// Full local-space height. Must be finite and positive.
    pub height: f32,
    /// Finite world-space cutoff distance from the nearest point on the panel.
    /// Must be positive; node scaling changes the panel, not this distance.
    pub range: f32,
}

impl RectAreaLight {
    /// Invalid dimensions/cutoff or a degenerate world-space panel disable the
    /// light during extraction instead of introducing NaNs into GPU lighting.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.width.is_finite()
            && self.width > 0.0
            && self.height.is_finite()
            && self.height > 0.0
            && self.range.is_finite()
            && self.range > 0.0
    }
}

// High-level abstraction: light component in the scene
#[derive(Debug, Clone)]
pub enum LightKind {
    Directional(DirectionalLight),
    Point(PointLight),
    Spot(SpotLight),
    RectArea(RectAreaLight),
}

#[derive(Debug, Clone)]
pub struct Light {
    uuid: Uuid,
    id: u64,
    /// Bit flags used by renderer-side specialization paths.
    pub flags: u32,
    pub color: Vec3,
    pub intensity: f32, // Suggestion: specify units, e.g. in PBR: Point uses Candela, Directional uses Lux
    distance_decay: f32,
    pub kind: LightKind,

    pub cast_shadows: bool,
    pub shadow: Option<ShadowConfig>,
}

impl Light {
    /// Distance-falloff exponent for point and spot lights.
    ///
    /// `0.0` retains the range-only attenuation used by existing scenes;
    /// `2.0` selects inverse-square falloff before the smooth range cutoff.
    /// Directional and rectangular area lights ignore this value.
    /// The value is always finite and nonnegative.
    #[inline]
    #[must_use]
    pub const fn distance_decay(&self) -> f32 {
        self.distance_decay
    }

    /// Sets the point/spot distance-falloff exponent. Non-finite or negative
    /// values fall back to `0.0` (range-only attenuation).
    #[inline]
    pub fn set_distance_decay(&mut self, decay: f32) {
        self.distance_decay = if decay.is_finite() && decay >= 0.0 {
            decay
        } else {
            0.0
        };
    }

    /// Configures distance falloff; see [`Self::set_distance_decay`].
    #[must_use]
    pub fn with_distance_decay(mut self, decay: f32) -> Self {
        self.set_distance_decay(decay);
        self
    }

    /// Returns the unique identifier for this light.
    #[inline]
    #[must_use]
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    /// Returns the hash-based id derived from uuid.
    #[inline]
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    fn generate_id_from_uuid(uuid: &Uuid) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        uuid.hash(&mut hasher);
        hasher.finish()
    }

    #[must_use]
    pub fn new_directional(color: Vec3, intensity: f32) -> Self {
        let uuid = Uuid::new_v4();
        Self {
            uuid,
            id: Self::generate_id_from_uuid(&uuid),
            flags: 0,
            color,
            intensity,
            distance_decay: 0.0,
            kind: LightKind::Directional(DirectionalLight {
                // cascades: 4,
            }),
            cast_shadows: false,
            shadow: Some(ShadowConfig::default()),
        }
    }

    #[must_use]
    pub fn new_point(color: Vec3, intensity: f32, range: f32) -> Self {
        let uuid = Uuid::new_v4();
        Self {
            uuid,
            id: Self::generate_id_from_uuid(&uuid),
            flags: 0,
            color,
            intensity,
            distance_decay: 0.0,
            kind: LightKind::Point(PointLight { range }),
            cast_shadows: false,
            shadow: Some(ShadowConfig::default()),
        }
    }

    /// Creates a single-sided rectangular area light with shadows disabled.
    ///
    /// `color * intensity` is emitted surface radiance, so enlarging the panel
    /// increases total emitted energy without changing its surface brightness.
    /// The panel lies in local XY and faces -Z; see [`RectAreaLight`] for transform
    /// and range semantics. Non-positive/non-finite dimensions, range, intensity,
    /// non-finite color/position, or a degenerate world transform disable the light.
    /// Enable `cast_shadows` for approximate central-cube visibility. Its default
    /// shadow map is 512 pixels per face; choose [`ShadowFilter::Pcss`] for soft
    /// shadows. The approximation does not integrate visibility across the panel.
    #[must_use]
    pub fn new_rect_area(color: Vec3, intensity: f32, width: f32, height: f32, range: f32) -> Self {
        let uuid = Uuid::new_v4();
        Self {
            uuid,
            id: Self::generate_id_from_uuid(&uuid),
            flags: 0,
            color,
            intensity,
            distance_decay: 0.0,
            kind: LightKind::RectArea(RectAreaLight {
                width,
                height,
                range,
            }),
            cast_shadows: false,
            shadow: Some(ShadowConfig::for_rect_area()),
        }
    }

    #[must_use]
    pub fn new_spot(
        color: Vec3,
        intensity: f32,
        range: f32,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Self {
        let uuid = Uuid::new_v4();
        Self {
            uuid,
            id: Self::generate_id_from_uuid(&uuid),
            flags: 0,
            color,
            intensity,
            distance_decay: 0.0,
            kind: LightKind::Spot(SpotLight {
                range,
                inner_cone,
                outer_cone,
            }),
            cast_shadows: false,
            shadow: Some(ShadowConfig::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcss_settings_are_finite_bounded_and_preserve_pcf_defaults() {
        let defaults = ShadowConfig::default();
        assert_eq!(defaults.filter, ShadowFilter::Pcf);
        let sanitized = defaults.sanitized();
        assert_eq!(sanitized.bias.to_bits(), defaults.bias.to_bits());
        assert_eq!(
            sanitized.normal_bias.to_bits(),
            defaults.normal_bias.to_bits()
        );
        let authored = ShadowConfig {
            map_size: 8192,
            bias: -2.0,
            normal_bias: -0.25,
            max_shadow_distance: 2.0e6,
            ..ShadowConfig::default()
        };
        let unchanged = authored.sanitized();
        assert_eq!(unchanged.map_size, authored.map_size);
        assert_eq!(unchanged.bias.to_bits(), authored.bias.to_bits());
        assert_eq!(
            unchanged.max_shadow_distance.to_bits(),
            authored.max_shadow_distance.to_bits()
        );
        assert_eq!(
            unchanged.normal_bias.to_bits(),
            authored.normal_bias.to_bits()
        );
        let invalid = ShadowConfig {
            filter: ShadowFilter::Pcss,
            map_size: 0,
            light_radius: f32::INFINITY,
            angular_radius: f32::NAN,
            blocker_samples: 0,
            filter_samples: u32::MAX,
            max_filter_radius: -10.0,
            ..ShadowConfig::default()
        };
        let safe = invalid.sanitized();
        assert_eq!(safe.filter, ShadowFilter::Pcss);
        assert_eq!(safe.map_size, 1);
        assert!(safe.light_radius.is_finite());
        assert!(safe.angular_radius.is_finite());
        assert_eq!(safe.blocker_samples, 1);
        assert_eq!(safe.filter_samples, 64);
        assert_eq!(safe.max_filter_radius.to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            invalid.blocker_samples, 0,
            "sanitization must not edit authored settings"
        );
    }
}
