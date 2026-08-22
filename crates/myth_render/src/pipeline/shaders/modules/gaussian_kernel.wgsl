// KHR_gaussian_splatting ellipse kernel.
//
// The local coordinate is the projected Mahalanobis coordinate. The base KHR
// kernel uses the ordinary Gaussian density and a finite three-sigma cutoff;
// it does not subtract or renormalize the non-zero weight at the cutoff.

const GAUSSIAN_SUPPORT_RADIUS: f32 = 3.0;
const GAUSSIAN_SUPPORT_RADIUS_SQ: f32 = 9.0;

fn gaussian_weight(radius_sq: f32) -> f32 {
    return exp(-0.5 * radius_sq);
}

fn gaussian_footprint_alpha(radius_sq: f32, opacity: f32) -> f32 {
    return gaussian_weight(radius_sq) * opacity;
}
