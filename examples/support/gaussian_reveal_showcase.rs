//! Shared camera framing and Reveal presentation authoring for Gaussian examples.

use myth::prelude::Vec3;
use myth::{
    GaussianAsset, GaussianGridReveal, GaussianPage, GaussianPageEncoding, GaussianPresentation,
    GaussianRadialDualWave, GaussianRadialReveal, GaussianRadialRevealFinish, GaussianReveal,
};

pub const COMPACT_REVEAL_DURATION_SECONDS: f32 = 5.5;
pub const DUAL_WAVE_REVEAL_DURATION_SECONDS: f32 = 8.0;
pub const GRID_REVEAL_DURATION_SECONDS: f32 = 8.3;
pub const GRID_FLIGHT_DURATION_SECONDS: f32 = 0.7;
pub const GRID_LAND_DURATION_SECONDS: f32 = 0.6;
pub const CINEMATIC_CAMERA_PULL_IN: f32 = 0.90;
pub const CINEMATIC_FOCUS_PHASE: f32 = 0.82;
pub const SHOWCASE_FOV_DEGREES: f32 = 48.0;
pub const HERO_CAMERA_DISTANCE_METERS: f32 = 55.0;
pub const DEFAULT_WORLD_UNITS_PER_METER: f32 = 1.0;
pub const SHOWCASE_CAMERA_DIRECTION: Vec3 = Vec3::new(0.12, 0.08, 2.35);
pub const DEFAULT_SHOWCASE_ZOOM_SPEED: f32 = 3.0;

const RESIDENT_FRAME_SAMPLE_LIMIT: usize = 65_536;
const FOCUS_LOW_QUANTILE: f64 = 0.10;
const VIEW_LOW_QUANTILE: f64 = 0.25;
const VIEW_HIGH_QUANTILE: f64 = 0.75;
const FOCUS_HIGH_QUANTILE: f64 = 0.90;
const FRAME_PADDING: f32 = 1.15;
const REVEAL_COVERAGE_PADDING: f32 = 1.08;
const TARGET_WHEEL_STEPS_ACROSS_ORBIT_RANGE: f32 = 40.0;
const MIN_SHOWCASE_ZOOM_SPEED: f32 = 2.0;
const MAX_SHOWCASE_ZOOM_SPEED: f32 = 4.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ShowcaseUiVisibility {
    #[default]
    Visible,
    Hidden,
}

impl ShowcaseUiVisibility {
    pub const fn is_visible(self) -> bool {
        matches!(self, Self::Visible)
    }

    pub fn toggle(&mut self) {
        *self = match self {
            Self::Visible => Self::Hidden,
            Self::Hidden => Self::Visible,
        };
    }
}

pub fn showcase_zoom_speed(min_distance: f32, max_distance: f32) -> f32 {
    if !min_distance.is_finite()
        || min_distance <= 0.0
        || !max_distance.is_finite()
        || max_distance <= min_distance
    {
        return DEFAULT_SHOWCASE_ZOOM_SPEED;
    }
    let orbit_ratio = max_distance / min_distance;
    let speed = orbit_ratio.ln() / (TARGET_WHEEL_STEPS_ACROSS_ORBIT_RANGE * -0.95_f32.ln());
    speed.clamp(MIN_SHOWCASE_ZOOM_SPEED, MAX_SHOWCASE_ZOOM_SPEED)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RevealProfile {
    CompactBand,
    #[default]
    DelayedDualWave,
    GridEruption,
}

impl RevealProfile {
    pub const ALL: [Self; 3] = [Self::CompactBand, Self::DelayedDualWave, Self::GridEruption];

    pub const fn label(self) -> &'static str {
        match self {
            Self::CompactBand => "Compact Band",
            Self::DelayedDualWave => "Delayed Dual Wave",
            Self::GridEruption => "Grid Eruption",
        }
    }

    #[allow(dead_code, reason = "used by the dedicated LOD timeline")]
    pub const fn timeline_label(self) -> &'static str {
        match self {
            Self::CompactBand => "COMPACT WAVE",
            Self::DelayedDualWave => "DUAL WAVE",
            Self::GridEruption => "GRID ERUPTION",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevealTuning {
    pub compact_duration: f32,
    pub dual_wave_duration: f32,
    pub grid_duration: f32,
    pub wave_delay: f32,
    pub band_width_fraction: f32,
    pub lift_fraction: f32,
    pub compact_dot_scale: f32,
    pub dual_wave_dot_size: f32,
    pub grid_block_count: u32,
    pub grid_block_size_fraction: f32,
    pub grid_dot_size_fraction: f32,
    pub oscillation_fraction: f32,
    pub compact_tint_strength: f32,
    pub dual_wave_tint_strength: f32,
}

impl Default for RevealTuning {
    fn default() -> Self {
        Self {
            compact_duration: COMPACT_REVEAL_DURATION_SECONDS,
            dual_wave_duration: DUAL_WAVE_REVEAL_DURATION_SECONDS,
            grid_duration: GRID_REVEAL_DURATION_SECONDS,
            wave_delay: GaussianRadialDualWave::DEFAULT_DELAY,
            band_width_fraction: 0.045,
            lift_fraction: 0.022,
            compact_dot_scale: 0.035,
            dual_wave_dot_size: GaussianRadialReveal::DEFAULT_DOT_SIZE,
            grid_block_count: 6,
            grid_block_size_fraction: 4.0 / 35.0,
            grid_dot_size_fraction: 0.01 / 35.0,
            oscillation_fraction: 0.008,
            compact_tint_strength: 0.2,
            dual_wave_tint_strength: 1.0,
        }
    }
}

impl RevealTuning {
    pub fn duration(self, profile: RevealProfile) -> f32 {
        match profile {
            RevealProfile::CompactBand => self.compact_duration,
            RevealProfile::DelayedDualWave => self.dual_wave_duration,
            RevealProfile::GridEruption => self.grid_duration,
        }
    }

    pub fn clamped_wave_delay(self) -> f32 {
        self.wave_delay
            .min((self.dual_wave_duration - 0.1).max(0.0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevealGeometry {
    pub center: Vec3,
    pub coverage_radius: f32,
    pub end_radius: f32,
    pub style_radius: f32,
}

pub fn compact_radius_progress(animation_progress: f32, style_radius: f32, end_radius: f32) -> f32 {
    let focus_fraction = (style_radius / end_radius).clamp(0.0, 1.0);
    let radius_progress = if animation_progress <= CINEMATIC_FOCUS_PHASE {
        focus_fraction * (animation_progress / CINEMATIC_FOCUS_PHASE)
    } else {
        let tail = ((animation_progress - CINEMATIC_FOCUS_PHASE) / (1.0 - CINEMATIC_FOCUS_PHASE))
            .clamp(0.0, 1.0);
        let smooth_tail = tail * tail * (3.0 - 2.0 * tail);
        focus_fraction + (1.0 - focus_fraction) * smooth_tail
    };
    radius_progress.clamp(0.0, 1.0)
}

pub fn grid_delay_for_duration(end_radius: f32, duration: f32) -> f32 {
    let finishing_duration = GRID_FLIGHT_DURATION_SECONDS
        + GRID_LAND_DURATION_SECONDS.max(GaussianGridReveal::LANDING_MORPH_DURATION);
    ((duration - finishing_duration).max(0.0) / end_radius).max(0.0)
}

pub fn grid_reveal_dimensions(
    coverage_radius: f32,
    block_size_fraction: f32,
    dot_size_fraction: f32,
) -> (f32, f32, f32) {
    let block_center_margin = GaussianGridReveal::BLOCK_HALF_DIAGONAL * block_size_fraction;
    debug_assert!(block_center_margin < 1.0);
    let denominator = (1.0 - block_center_margin).max(f32::EPSILON);
    let end_radius = coverage_radius / denominator * (1.0 + 8.0 * f32::EPSILON);
    let block_size = end_radius * block_size_fraction;
    let dot_size = end_radius * dot_size_fraction;
    debug_assert!(
        end_radius - GaussianGridReveal::BLOCK_HALF_DIAGONAL * block_size >= coverage_radius
    );
    (end_radius, block_size, dot_size)
}

pub fn build_reveal_presentation(
    profile: RevealProfile,
    tuning: RevealTuning,
    geometry: RevealGeometry,
    progress: f32,
) -> GaussianPresentation {
    let coverage_radius = geometry.coverage_radius.max(0.1);
    let base_end_radius = geometry.end_radius.max(coverage_radius);
    let style_radius = geometry.style_radius.max(0.1).min(base_end_radius);
    let band_width = (style_radius * tuning.band_width_fraction).max(0.001);
    let restoration_bands = match profile {
        RevealProfile::CompactBand => 1.0,
        RevealProfile::DelayedDualWave => 2.0,
        RevealProfile::GridEruption => 0.0,
    };
    let restored_end_radius =
        (coverage_radius + restoration_bands * band_width) * (1.0 + 8.0 * f32::EPSILON);
    let end_radius = base_end_radius.max(restored_end_radius);
    let style_radius = geometry.style_radius.max(0.1).min(end_radius);
    let animation_progress = progress.clamp(0.0, 1.0);
    let configure_radial = |reveal: &mut GaussianRadialReveal| {
        reveal
            .set_band_width(band_width)
            .expect("UI-constrained reveal band is positive");
        reveal
            .set_lift_height(style_radius * tuning.lift_fraction)
            .expect("UI-constrained lift is non-negative");
        reveal
            .set_oscillation(style_radius * tuning.oscillation_fraction)
            .expect("UI-constrained oscillation is non-negative");
    };

    match profile {
        RevealProfile::CompactBand => {
            let mut reveal = GaussianRadialReveal::new(geometry.center, end_radius)
                .expect("runtime-derived reveal bounds are finite and positive");
            reveal
                .set_progress(compact_radius_progress(
                    animation_progress,
                    style_radius,
                    end_radius,
                ))
                .expect("compact animation progress is normalized");
            reveal
                .set_dot_scale(tuning.compact_dot_scale)
                .expect("UI-constrained compact dot scale is normalized");
            reveal
                .set_tint(Vec3::new(0.22, 0.72, 1.35))
                .expect("the compact showcase tint is valid scene-linear RGB");
            reveal
                .set_tint_strength(tuning.compact_tint_strength)
                .expect("UI-constrained compact tint strength is normalized");
            reveal.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
            configure_radial(&mut reveal);
            GaussianPresentation::new(GaussianReveal::Radial(reveal))
        }
        RevealProfile::DelayedDualWave => {
            let wave_delay = tuning.clamped_wave_delay();
            let travel_duration = (tuning.dual_wave_duration - wave_delay).max(0.1);
            let mut reveal = GaussianRadialReveal::delayed_dual_wave(geometry.center, end_radius)
                .expect("runtime-derived reveal bounds are finite and positive");
            reveal
                .set_linear_dual_wave(travel_duration, wave_delay)
                .expect("UI timing and runtime-derived radius form a finite dual wave");
            reveal
                .set_progress(animation_progress)
                .expect("dual-wave animation progress is normalized");
            reveal
                .set_dot_size(tuning.dual_wave_dot_size)
                .expect("UI-constrained spherical dot size is non-negative");
            reveal
                .set_tint_strength(tuning.dual_wave_tint_strength)
                .expect("UI-constrained additive tint strengths are normalized");
            configure_radial(&mut reveal);
            GaussianPresentation::new(GaussianReveal::Radial(reveal))
        }
        RevealProfile::GridEruption => {
            let (grid_end_radius, block_size, dot_size) = grid_reveal_dimensions(
                geometry.coverage_radius.max(0.1),
                tuning.grid_block_size_fraction,
                tuning.grid_dot_size_fraction,
            );
            let delay = grid_delay_for_duration(grid_end_radius, tuning.grid_duration);
            let mut reveal = GaussianGridReveal::new(geometry.center, grid_end_radius)
                .expect("runtime-derived grid bounds are finite and positive");
            reveal
                .set_block_count(tuning.grid_block_count)
                .expect("UI-constrained grid block count is supported");
            reveal
                .set_block_size(block_size)
                .expect("scale-normalized grid block size is valid");
            reveal
                .set_duration(GRID_FLIGHT_DURATION_SECONDS)
                .expect("authored grid flight duration is positive");
            reveal
                .set_land_duration(GRID_LAND_DURATION_SECONDS)
                .expect("authored grid landing duration is non-negative");
            reveal
                .set_delay(delay)
                .expect("scale-normalized grid delay is valid");
            reveal
                .set_dot_size(dot_size)
                .expect("scale-normalized grid dot size is valid");
            reveal
                .set_progress(animation_progress)
                .expect("grid animation progress is normalized");
            debug_assert!(
                (reveal.completion_time() - tuning.grid_duration).abs()
                    <= 4.0 * f32::EPSILON * tuning.grid_duration.max(1.0)
            );
            GaussianPresentation::new(GaussianReveal::Grid(reveal))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShowcaseFrame {
    pub target: Vec3,
    pub presentation_radius: f32,
    pub focus_radius: f32,
    pub root_cover_radius: f32,
    pub reveal_end_radius: f32,
}

#[allow(dead_code, reason = "used by the resident multi-format showcase")]
pub fn derive_resident_showcase_frame(asset: &GaussianAsset) -> Result<ShowcaseFrame, String> {
    if asset.is_streaming_metadata() {
        return Err("streaming metadata requires Streamed SOG framing".to_string());
    }
    if asset.num_points() == 0 || asset.pages().is_empty() {
        return Err("resident Gaussian asset contains no splats".to_string());
    }

    let root_target = asset.source_to_render_local_point(asset.center());
    if !root_target.is_finite() {
        return Err("resident Gaussian root center is not finite".to_string());
    }
    let root_min = asset.aabb_min();
    let root_max = asset.aabb_max();
    let root_extent_f64 = (f64::from(root_max.x) - f64::from(root_min.x))
        .hypot(f64::from(root_max.y) - f64::from(root_min.y))
        .hypot(f64::from(root_max.z) - f64::from(root_min.z))
        * 0.5;
    let root_extent = if root_extent_f64 == 0.0 {
        0.1
    } else {
        resident_radius_f32(root_extent_f64, "root extent")?
    };
    let samples = resident_frame_samples(asset);
    let mut target = root_target;
    let mut presentation_radius = root_extent.max(0.1);
    let mut focus_radius = root_extent.max(0.1);

    if samples.len() >= 2
        && let (Some(x), Some(y), Some(z)) = (
            resident_axis_quantiles(&samples, 0),
            resident_axis_quantiles(&samples, 1),
            resident_axis_quantiles(&samples, 2),
        )
    {
        let focus_min = Vec3::new(x[0], y[0], z[0]);
        let view_min = Vec3::new(x[1], y[1], z[1]);
        let robust_target = Vec3::new(x[2], y[2], z[2]);
        let view_max = Vec3::new(x[3], y[3], z[3]);
        let focus_max = Vec3::new(x[4], y[4], z[4]);
        let focus_delta = (robust_target - focus_min)
            .abs()
            .max((focus_max - robust_target).abs());
        let view_delta = (robust_target - view_min)
            .abs()
            .max((view_max - robust_target).abs());
        let robust_focus_extent = resident_radius_f32(
            f64::from(focus_delta.x)
                .hypot(f64::from(focus_delta.y))
                .hypot(f64::from(focus_delta.z))
                * f64::from(FRAME_PADDING),
            "cinematic focus extent",
        );
        let robust_view_extent = resident_radius_f32(
            f64::from(view_delta.x)
                .hypot(f64::from(view_delta.y))
                .hypot(f64::from(view_delta.z))
                * f64::from(FRAME_PADDING),
            "cinematic view extent",
        );
        if robust_target.is_finite()
            && let Ok(robust_focus_extent) = robust_focus_extent
            && robust_focus_extent > 0.01
        {
            target = robust_target;
            focus_radius = robust_focus_extent.max(0.1);
            presentation_radius = robust_view_extent
                .unwrap_or(focus_radius * 0.6)
                .max(focus_radius * 0.45)
                .min(focus_radius);
        }
    }

    let root_cover_radius = resident_radius_f32(
        (resident_vec3_distance_f64(target, root_target) + f64::from(root_extent))
            .max(f64::from(focus_radius)),
        "root coverage radius",
    )?;
    let reveal_end_radius = root_cover_radius * REVEAL_COVERAGE_PADDING;
    if !reveal_end_radius.is_finite() {
        return Err("resident Gaussian reveal coverage is not finite".to_string());
    }

    Ok(ShowcaseFrame {
        target,
        presentation_radius,
        focus_radius,
        root_cover_radius,
        reveal_end_radius,
    })
}

fn resident_page_position(page: &GaussianPage, local_index: usize) -> Vec3 {
    match page.encoding() {
        GaussianPageEncoding::MythPackedV1(encoded) => {
            Vec3::from_array(encoded.splats()[local_index].position())
        }
        GaussianPageEncoding::CodebookQ16(encoded) => {
            Vec3::from_array(encoded.positions()[local_index])
        }
    }
}

fn resident_frame_samples(asset: &GaussianAsset) -> Vec<Vec3> {
    let sample_count = asset.num_points().min(RESIDENT_FRAME_SAMPLE_LIMIT);
    let mut samples = Vec::with_capacity(sample_count);
    let mut page_index = 0usize;
    let mut page_start = 0usize;
    for sample_index in 0..sample_count {
        let global_index = ((2u128 * sample_index as u128 + 1) * asset.num_points() as u128
            / (2u128 * sample_count as u128)) as usize;
        while global_index >= page_start + asset.pages()[page_index].point_count() {
            page_start += asset.pages()[page_index].point_count();
            page_index += 1;
        }
        let source_position =
            resident_page_position(&asset.pages()[page_index], global_index - page_start);
        samples.push(asset.source_to_render_local_point(source_position));
    }
    samples
}

fn resident_axis_quantiles(samples: &[Vec3], axis: usize) -> Option<[f32; 5]> {
    let mut values = samples
        .iter()
        .map(|sample| sample[axis])
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    values.sort_by(f32::total_cmp);
    let last_index = values.len().checked_sub(1)?;
    let at =
        |quantile: f64| values[((last_index as f64 * quantile).round() as usize).min(last_index)];
    Some([
        at(FOCUS_LOW_QUANTILE),
        at(VIEW_LOW_QUANTILE),
        at(0.5),
        at(VIEW_HIGH_QUANTILE),
        at(FOCUS_HIGH_QUANTILE),
    ])
}

fn resident_vec3_distance_f64(left: Vec3, right: Vec3) -> f64 {
    (f64::from(left.x) - f64::from(right.x))
        .hypot(f64::from(left.y) - f64::from(right.y))
        .hypot(f64::from(left.z) - f64::from(right.z))
}

fn resident_radius_f32(value: f64, label: &str) -> Result<f32, String> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(format!(
            "resident Gaussian {label} is not representable by the showcase"
        ));
    }
    Ok(value as f32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraFramingMode {
    MetricHero,
    FitContent,
    Authored,
}

impl CameraFramingMode {
    pub const ALL: [Self; 3] = [Self::MetricHero, Self::FitContent, Self::Authored];

    pub const fn label(self) -> &'static str {
        match self {
            Self::MetricHero => "Metric Hero",
            Self::FitContent => "Fit Content",
            Self::Authored => "Authored",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFraming {
    pub mode: CameraFramingMode,
    pub distance_meters: f32,
    pub world_units_per_meter: f32,
}

impl Default for CameraFraming {
    fn default() -> Self {
        Self {
            mode: CameraFramingMode::MetricHero,
            distance_meters: HERO_CAMERA_DISTANCE_METERS,
            world_units_per_meter: DEFAULT_WORLD_UNITS_PER_METER,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuthoredCamera {
    pub home: Vec3,
    pub target: Vec3,
    pub fov_radians: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPlacement {
    pub home: Vec3,
    pub target: Vec3,
    pub fov_radians: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub min_distance: f32,
    pub max_distance: f32,
}

pub fn camera_placement(
    frame: ShowcaseFrame,
    framing: CameraFraming,
    authored: Option<AuthoredCamera>,
) -> Result<CameraPlacement, String> {
    if !frame.target.is_finite()
        || !frame.presentation_radius.is_finite()
        || frame.presentation_radius <= 0.0
        || !frame.focus_radius.is_finite()
        || frame.focus_radius <= 0.0
        || !frame.root_cover_radius.is_finite()
        || frame.root_cover_radius <= 0.0
    {
        return Err("camera framing bounds are invalid".to_string());
    }

    let (home, target, fov_radians) = match framing.mode {
        CameraFramingMode::MetricHero => {
            if !framing.distance_meters.is_finite()
                || framing.distance_meters <= 0.0
                || !framing.world_units_per_meter.is_finite()
                || framing.world_units_per_meter <= 0.0
            {
                return Err("metric camera distance and world scale must be positive".to_string());
            }
            let distance = framing.distance_meters * framing.world_units_per_meter;
            if !distance.is_finite() || distance <= 0.0 {
                return Err("metric camera distance is not representable".to_string());
            }
            (
                frame.target + SHOWCASE_CAMERA_DIRECTION.normalize() * distance,
                frame.target,
                SHOWCASE_FOV_DEGREES.to_radians(),
            )
        }
        CameraFramingMode::FitContent => (
            frame.target
                + SHOWCASE_CAMERA_DIRECTION
                    * (frame.presentation_radius * CINEMATIC_CAMERA_PULL_IN),
            frame.target,
            SHOWCASE_FOV_DEGREES.to_radians(),
        ),
        CameraFramingMode::Authored => {
            let authored =
                authored.ok_or_else(|| "no authored camera has been captured".to_string())?;
            (authored.home, authored.target, authored.fov_radians)
        }
    };

    let camera_distance = home.distance(target);
    let near_plane = (frame.presentation_radius * 0.002).clamp(0.01, 0.5);
    let far_plane = (camera_distance + frame.root_cover_radius * 2.5).max(100.0);
    let min_distance = (frame.presentation_radius * 0.08)
        .min(camera_distance * 0.5)
        .max(0.001)
        .min(camera_distance);
    let max_distance = (frame.root_cover_radius * 8.0)
        .max(frame.focus_radius * 8.0)
        .max(camera_distance * 2.0);
    if !home.is_finite()
        || !target.is_finite()
        || !camera_distance.is_finite()
        || camera_distance <= f32::EPSILON
        || !fov_radians.is_finite()
        || !(0.0..std::f32::consts::PI).contains(&fov_radians)
        || !near_plane.is_finite()
        || near_plane <= 0.0
        || !far_plane.is_finite()
        || far_plane <= near_plane
        || !min_distance.is_finite()
        || min_distance > camera_distance
        || !max_distance.is_finite()
        || max_distance < camera_distance
    {
        return Err("camera placement is not finite or usable".to_string());
    }

    Ok(CameraPlacement {
        home,
        target,
        fov_radians,
        near_plane,
        far_plane,
        min_distance,
        max_distance,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use myth::{
        GaussianAppearanceEncoding, GaussianAssetSettings, GaussianPackedV1Page,
        GaussianPackedV1Splat, GaussianPageId, GaussianShTable, GaussianSourceBasis,
    };

    fn resident_asset(positions: &[Vec3]) -> GaussianAsset {
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let splats = positions
            .iter()
            .map(|position| {
                aabb_min = aabb_min.min(*position);
                aabb_max = aabb_max.max(*position);
                GaussianPackedV1Splat::try_from_components(
                    position.to_array(),
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0; 3],
                    1.0,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let table = Arc::new(GaussianShTable::new(0, vec![0; 2]).unwrap());
        let page = GaussianPage::new(
            GaussianPageId::new(0),
            0,
            aabb_min,
            aabb_max,
            0,
            GaussianPageEncoding::MythPackedV1(
                GaussianPackedV1Page::new(splats, table, Some(vec![0; positions.len()])).unwrap(),
            ),
        )
        .unwrap();
        GaussianAsset::new(
            vec![page],
            GaussianSourceBasis::IDENTITY,
            GaussianAssetSettings {
                appearance_encoding: GaussianAppearanceEncoding::Linear,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn resident_framing_uses_a_robust_target_but_still_covers_outliers() {
        let mut positions = (-50..=50)
            .map(|index| Vec3::new(index as f32 / 50.0, 0.0, 0.0))
            .collect::<Vec<_>>();
        positions.push(Vec3::new(10_000.0, 0.0, 0.0));
        let asset = resident_asset(&positions);

        let frame = derive_resident_showcase_frame(&asset).unwrap();

        assert!(frame.target.x.abs() <= 0.1);
        assert!(frame.presentation_radius < 2.0);
        assert!(frame.focus_radius < 2.0);
        assert!(frame.root_cover_radius >= 10_000.0 - frame.target.x);
        assert!(frame.reveal_end_radius > frame.root_cover_radius);
    }

    #[test]
    fn resident_framing_rejects_an_empty_asset() {
        let asset = GaussianAsset::new(
            Vec::new(),
            GaussianSourceBasis::IDENTITY,
            GaussianAssetSettings::default(),
        )
        .unwrap();

        assert!(derive_resident_showcase_frame(&asset).is_err());
    }

    #[test]
    fn resident_framing_rejects_streaming_metadata_without_dereferencing_pages() {
        let asset = GaussianAsset::new_streaming_metadata(
            1,
            0,
            Vec3::splat(-1.0),
            Vec3::splat(1.0),
            GaussianSourceBasis::IDENTITY,
            GaussianAssetSettings::default(),
        )
        .unwrap();

        assert!(derive_resident_showcase_frame(&asset).is_err());
    }

    #[test]
    fn radial_completion_restores_the_supported_outer_band() {
        let geometry = RevealGeometry {
            center: Vec3::ZERO,
            coverage_radius: 100.0,
            end_radius: 108.0,
            style_radius: 100.0,
        };
        let tuning = RevealTuning {
            band_width_fraction: 0.12,
            ..RevealTuning::default()
        };

        let compact = build_reveal_presentation(RevealProfile::CompactBand, tuning, geometry, 1.0);
        let GaussianReveal::Radial(compact) = compact.reveal else {
            panic!("Compact profile must build a radial reveal");
        };
        assert_eq!(
            compact.finish(),
            GaussianRadialRevealFinish::RestoreBaseline
        );
        assert!(compact.radius() - compact.band_width() >= geometry.coverage_radius);

        let dual = build_reveal_presentation(RevealProfile::DelayedDualWave, tuning, geometry, 1.0);
        let GaussianReveal::Radial(dual) = dual.reveal else {
            panic!("Dual profile must build a radial reveal");
        };
        assert!(
            dual.restore_radius().unwrap() - 2.0 * dual.band_width() >= geometry.coverage_radius
        );
        assert!((dual.completion_time() - tuning.dual_wave_duration).abs() <= 1.0e-5);
    }

    #[test]
    fn showcase_zoom_speed_adapts_to_the_usable_orbit_range() {
        let compact_range = showcase_zoom_speed(1.0, 100.0);
        let wide_range = showcase_zoom_speed(0.1, 10_000.0);

        assert!((MIN_SHOWCASE_ZOOM_SPEED..=MAX_SHOWCASE_ZOOM_SPEED).contains(&compact_range));
        assert!((MIN_SHOWCASE_ZOOM_SPEED..=MAX_SHOWCASE_ZOOM_SPEED).contains(&wide_range));
        assert!(wide_range > compact_range);
        assert_eq!(
            showcase_zoom_speed(f32::NAN, 10.0).to_bits(),
            DEFAULT_SHOWCASE_ZOOM_SPEED.to_bits()
        );
    }
}
