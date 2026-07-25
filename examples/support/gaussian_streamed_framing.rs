//! Robust framing derived from Streamed SOG leaf metadata.

use myth::GaussianAsset;
use myth::assets::loaders::streamed_sog::StreamedSogManifest;
use myth::prelude::Vec3;

use super::gaussian_reveal_showcase::ShowcaseFrame;

const FOCUS_LOW_QUANTILE: f64 = 0.10;
const VIEW_LOW_QUANTILE: f64 = 0.25;
const VIEW_HIGH_QUANTILE: f64 = 0.75;
const FOCUS_HIGH_QUANTILE: f64 = 0.90;
const FRAME_PADDING: f32 = 1.15;
const REVEAL_COVERAGE_PADDING: f32 = 1.08;

#[derive(Debug, Clone, Copy)]
struct FramingSample {
    center: Vec3,
    weight: f64,
}

fn weighted_axis_quantiles(samples: &[FramingSample], axis: usize) -> Option<[f32; 5]> {
    let mut values = samples
        .iter()
        .filter(|sample| sample.weight.is_finite() && sample.weight > 0.0)
        .map(|sample| (sample.center[axis], sample.weight))
        .collect::<Vec<_>>();
    values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let total = values.iter().map(|(_, weight)| *weight).sum::<f64>();
    if values.is_empty() || !total.is_finite() || total <= 0.0 {
        return None;
    }

    let targets = [
        total * FOCUS_LOW_QUANTILE,
        total * VIEW_LOW_QUANTILE,
        total * 0.5,
        total * VIEW_HIGH_QUANTILE,
        total * FOCUS_HIGH_QUANTILE,
    ];
    let fallback = values.last()?.0;
    let mut quantiles = [fallback; 5];
    let mut target_index = 0usize;
    let mut cumulative = 0.0;
    for (value, weight) in values {
        cumulative += weight;
        while target_index < targets.len() && cumulative >= targets[target_index] {
            quantiles[target_index] = value;
            target_index += 1;
        }
        if target_index == targets.len() {
            break;
        }
    }
    Some(quantiles)
}

fn vec3_distance_f64(left: Vec3, right: Vec3) -> f64 {
    (f64::from(left.x) - f64::from(right.x))
        .hypot(f64::from(left.y) - f64::from(right.y))
        .hypot(f64::from(left.z) - f64::from(right.z))
}

fn radius_f32(value: f64, label: &str) -> Result<f32, String> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(format!(
            "Streamed SOG {label} is not representable by the showcase"
        ));
    }
    Ok(value as f32)
}

pub fn derive_streamed_showcase_frame(
    asset: &GaussianAsset,
    manifest: &StreamedSogManifest,
) -> Result<ShowcaseFrame, String> {
    let root_target = asset.source_to_render_local_point(asset.center());
    if !root_target.is_finite() {
        return Err("Streamed SOG root center is not finite".to_string());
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
        radius_f32(root_extent_f64, "root extent")?
    };
    let mut target = root_target;
    let mut presentation_radius = root_extent.max(0.1);
    let mut focus_radius = root_extent.max(0.1);

    let samples = manifest
        .leaves()
        .iter()
        .filter_map(|leaf| {
            let bounds = leaf.bounds();
            let min = Vec3::from(bounds.min());
            let max = Vec3::from(bounds.max());
            let range = leaf.lods().iter().flatten().next()?;
            let center = min * 0.5 + max * 0.5;
            (center.is_finite() && range.count() > 0).then_some(FramingSample {
                center,
                weight: range.count() as f64,
            })
        })
        .collect::<Vec<_>>();

    if samples.len() >= 2
        && let (Some(x), Some(y), Some(z)) = (
            weighted_axis_quantiles(&samples, 0),
            weighted_axis_quantiles(&samples, 1),
            weighted_axis_quantiles(&samples, 2),
        )
    {
        let focus_low_render = asset.source_to_render_local_point(Vec3::new(x[0], y[0], z[0]));
        let view_low_render = asset.source_to_render_local_point(Vec3::new(x[1], y[1], z[1]));
        let robust_target = asset.source_to_render_local_point(Vec3::new(x[2], y[2], z[2]));
        let view_high_render = asset.source_to_render_local_point(Vec3::new(x[3], y[3], z[3]));
        let focus_high_render = asset.source_to_render_local_point(Vec3::new(x[4], y[4], z[4]));
        let focus_min = focus_high_render.min(focus_low_render);
        let focus_max = focus_high_render.max(focus_low_render);
        let focus_delta = (robust_target - focus_min)
            .abs()
            .max((focus_max - robust_target).abs());
        let view_min = view_high_render.min(view_low_render);
        let view_max = view_high_render.max(view_low_render);
        let view_delta = (robust_target - view_min)
            .abs()
            .max((view_max - robust_target).abs());
        let robust_focus_extent = radius_f32(
            f64::from(focus_delta.x)
                .hypot(f64::from(focus_delta.y))
                .hypot(f64::from(focus_delta.z))
                * f64::from(FRAME_PADDING),
            "cinematic focus extent",
        );
        let robust_view_extent = radius_f32(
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

    let root_cover_radius = radius_f32(
        (vec3_distance_f64(target, root_target) + f64::from(root_extent))
            .max(f64::from(focus_radius)),
        "root coverage radius",
    )?;
    let reveal_end_radius = root_cover_radius * REVEAL_COVERAGE_PADDING;
    if !reveal_end_radius.is_finite() {
        return Err("Streamed SOG reveal coverage is not finite".to_string());
    }

    Ok(ShowcaseFrame {
        target,
        presentation_radius,
        focus_radius,
        root_cover_radius,
        reveal_end_radius,
    })
}
