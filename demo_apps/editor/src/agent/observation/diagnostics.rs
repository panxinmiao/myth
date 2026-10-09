//! Bounded-memory measurements of the cropped final-LDR image, before encoding.
//!
//! These are display-image observations, not physical photometry or an HDR
//! clipping test. Keeping them independent of image compression also makes
//! comparisons stable when transport falls back from PNG to JPEG.

use myth::renderer::core::FrameReadbackColorSpace;
use serde::Serialize;

const PERCENTILE_BINS: usize = 1024;
const HISTOGRAM_BINS: usize = 16;
const DARK_LUMINANCE: f64 = 0.01;
const NEAR_WHITE_SRGB: f64 = 0.98;

#[derive(Debug, Serialize)]
pub struct ViewportDiagnostics {
    pub source: &'static str,
    pub source_color_space: &'static str,
    pub encoded_image_color_space: &'static str,
    pub measured_viewport_pixels: [u32; 4],
    pub pixel_count: u64,
    pub luminance: LuminanceDistribution,
    pub dark_pixel_fraction: f64,
    pub near_white_pixel_fraction: f64,
    pub near_limit_channel_pixel_fraction: f64,
    pub thresholds: Thresholds,
    pub limitations: [&'static str; 3],
}

#[derive(Debug, Serialize)]
pub struct LuminanceDistribution {
    pub convention: &'static str,
    pub minimum: f64,
    pub maximum: f64,
    pub mean: f64,
    pub p05: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub percentile_max_error: f64,
    /// Equal-width linear-luminance bins: [0, 1/16), ..., [15/16, 1].
    pub histogram_fraction: [f64; HISTOGRAM_BINS],
    pub histogram_convention: &'static str,
}

#[derive(Debug, Serialize)]
pub struct Thresholds {
    pub dark_linear_luminance_at_most: f64,
    pub near_white_all_srgb_channels_at_least: f64,
    pub near_limit_any_srgb_channel_at_least: f64,
}

pub(super) struct DiagnosticsAccumulator {
    linear_channels: [f64; 256],
    near_white_linear: f64,
    source_color_space: &'static str,
    count: u64,
    sum: f64,
    minimum: f64,
    maximum: f64,
    percentiles: [u64; PERCENTILE_BINS],
    histogram: [u64; HISTOGRAM_BINS],
    dark: u64,
    near_white: u64,
    near_limit: u64,
}

fn srgb_to_linear(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

impl DiagnosticsAccumulator {
    pub(super) fn new(color_space: FrameReadbackColorSpace) -> Self {
        let is_linear = color_space == FrameReadbackColorSpace::Linear;
        Self {
            linear_channels: std::array::from_fn(|channel| {
                let value = channel as f64 / 255.0;
                if is_linear {
                    value
                } else {
                    srgb_to_linear(value)
                }
            }),
            near_white_linear: srgb_to_linear(NEAR_WHITE_SRGB),
            source_color_space: if is_linear {
                "linear_rgb_8bit"
            } else {
                "srgb_8bit"
            },
            count: 0,
            sum: 0.0,
            minimum: 1.0,
            maximum: 0.0,
            percentiles: [0; PERCENTILE_BINS],
            histogram: [0; HISTOGRAM_BINS],
            dark: 0,
            near_white: 0,
            near_limit: 0,
        }
    }

    /// RGBA after channel-order normalization, before transfer conversion.
    pub(super) fn observe(&mut self, pixel: [u8; 4]) {
        let rgb = [pixel[0], pixel[1], pixel[2]].map(|v| self.linear_channels[v as usize]);
        let luminance = (rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722).clamp(0.0, 1.0);
        self.count += 1;
        self.sum += luminance;
        self.minimum = self.minimum.min(luminance);
        self.maximum = self.maximum.max(luminance);
        self.percentiles[(luminance * (PERCENTILE_BINS - 1) as f64).round() as usize] += 1;
        self.histogram[((luminance * HISTOGRAM_BINS as f64) as usize).min(HISTOGRAM_BINS - 1)] += 1;
        self.dark += u64::from(luminance <= DARK_LUMINANCE);
        self.near_white += u64::from(rgb.iter().all(|v| *v >= self.near_white_linear));
        self.near_limit += u64::from(rgb.iter().any(|v| *v >= self.near_white_linear));
    }

    fn percentile(&self, numerator: u64) -> f64 {
        let rank = (self.count * numerator).div_ceil(100);
        let mut cumulative = 0;
        for (index, count) in self.percentiles.iter().enumerate() {
            cumulative += count;
            if cumulative >= rank {
                return index as f64 / (PERCENTILE_BINS - 1) as f64;
            }
        }
        1.0
    }

    pub(super) fn finish(self, crop: [u32; 4]) -> ViewportDiagnostics {
        debug_assert!(self.count > 0);
        let count = self.count as f64;
        ViewportDiagnostics {
            source: "final_ldr_viewport_before_resize_and_compression",
            source_color_space: self.source_color_space,
            encoded_image_color_space: "srgb",
            measured_viewport_pixels: crop,
            pixel_count: self.count,
            luminance: LuminanceDistribution {
                convention: "relative_linear_Rec709_Y_0_to_1; sRGB decoded when needed; not cd/m2 or scene-linear HDR",
                minimum: self.minimum,
                maximum: self.maximum,
                mean: self.sum / count,
                p05: self.percentile(5),
                p50: self.percentile(50),
                p95: self.percentile(95),
                p99: self.percentile(99),
                percentile_max_error: 0.5 / (PERCENTILE_BINS - 1) as f64,
                histogram_fraction: self.histogram.map(|value| value as f64 / count),
                histogram_convention: "16 equal-width bins over linear Y: [0,1/16), ..., [15/16,1]",
            },
            dark_pixel_fraction: self.dark as f64 / count,
            near_white_pixel_fraction: self.near_white as f64 / count,
            near_limit_channel_pixel_fraction: self.near_limit as f64 / count,
            thresholds: Thresholds {
                dark_linear_luminance_at_most: DARK_LUMINANCE,
                near_white_all_srgb_channels_at_least: NEAR_WHITE_SRGB,
                near_limit_any_srgb_channel_at_least: NEAR_WHITE_SRGB,
            },
            limitations: [
                "Final LDR only: near-white or near-limit pixels do not prove HDR clipping or lost source detail.",
                "Whole viewport includes sky, background, emissive surfaces and subjects; no segmentation or subject exposure measurement.",
                "Diagnostic thresholds are descriptive, not pass/fail targets. Preserve intentional high-key, low-key and saturated art direction; compare the same camera and pose.",
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(
        clippy::float_cmp,
        reason = "This four-pixel fixture has exact binary count fractions and endpoint bins."
    )]
    #[test]
    fn separates_near_white_from_single_channel_and_measures_linear_luminance() {
        let mut stats = DiagnosticsAccumulator::new(FrameReadbackColorSpace::Srgb);
        for pixel in [
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [255, 0, 0, 255],
            [128, 128, 128, 255],
        ] {
            stats.observe(pixel);
        }
        let result = stats.finish([5, 8, 4, 1]);
        assert_eq!(result.pixel_count, 4);
        assert_eq!(result.dark_pixel_fraction, 0.25);
        assert_eq!(result.near_white_pixel_fraction, 0.25);
        assert_eq!(result.near_limit_channel_pixel_fraction, 0.5);
        assert_eq!(result.measured_viewport_pixels, [5, 8, 4, 1]);
        assert!((result.luminance.p50 - 0.2126).abs() <= result.luminance.percentile_max_error);
        assert_eq!(result.luminance.p95, 1.0);
        assert_eq!(result.luminance.histogram_fraction.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn source_transfer_changes_measurement_and_alpha_is_not_a_mask() {
        let mut linear = DiagnosticsAccumulator::new(FrameReadbackColorSpace::Linear);
        let mut srgb = DiagnosticsAccumulator::new(FrameReadbackColorSpace::Srgb);
        linear.observe([128, 128, 128, 0]);
        srgb.observe([128, 128, 128, 255]);
        let linear = linear.finish([0, 0, 1, 1]);
        let srgb = srgb.finish([0, 0, 1, 1]);
        assert!((linear.luminance.mean - 128.0 / 255.0).abs() < 1e-12);
        assert!((srgb.luminance.mean - 0.215_860_5).abs() < 1e-6);
        assert_eq!(linear.source_color_space, "linear_rgb_8bit");
        assert_eq!(srgb.source_color_space, "srgb_8bit");
        assert_eq!(linear.pixel_count, 1);
    }

    #[expect(
        clippy::float_cmp,
        reason = "The authored channel classifications require exact count ratios and endpoint bins."
    )]
    #[test]
    fn thresholds_and_percentiles_include_endpoints_without_overflowing_bins() {
        let mut stats = DiagnosticsAccumulator::new(FrameReadbackColorSpace::Srgb);
        for channel in [0, 25, 26, 249, 250, 255] {
            stats.observe([channel, channel, channel, 255]);
        }
        let result = stats.finish([0, 0, 6, 1]);
        assert_eq!(result.dark_pixel_fraction, 2.0 / 6.0);
        assert_eq!(result.near_white_pixel_fraction, 2.0 / 6.0);
        assert_eq!(result.luminance.minimum, 0.0);
        assert_eq!(result.luminance.maximum, 1.0);
        assert_eq!(result.luminance.p05, 0.0);
        assert_eq!(result.luminance.p99, 1.0);
        assert!(serde_json::to_value(&result).is_ok());
    }
}
