// PlayCanvas-compatible finite Gaussian footprint.
//
// The quad spans q in [-2, 2]. Normalizing the truncated exponential makes
// the kernel reach exactly zero at q^2 = 4 instead of retaining an abrupt
// exp(-4) edge. Render and visual picking include this module so their visible
// footprints cannot drift apart.

const GAUSSIAN_SUPPORT_RADIUS: f32 = 2.0;
const GAUSSIAN_SUPPORT_RADIUS_SQ: f32 = 4.0;
const GAUSSIAN_EDGE_WEIGHT: f32 = 0.01831563888873418; // exp(-4)
const GAUSSIAN_WEIGHT_NORMALIZATION: f32 = 1.018657360363774; // 1 / (1 - exp(-4))

fn gaussian_normalized_weight(radius_sq: f32) -> f32 {
    return max(
        0.0,
        (exp(-radius_sq) - GAUSSIAN_EDGE_WEIGHT) * GAUSSIAN_WEIGHT_NORMALIZATION
    );
}

fn gaussian_footprint_alpha(radius_sq: f32, opacity: f32) -> f32 {
    return gaussian_normalized_weight(radius_sq) * opacity;
}
