// Projective depth reconstruction for perspective (finite or infinite far)
// and orthographic cameras. Camera projection matrices have no oblique Z row,
// so view depth is independent of screen XY and jitter. Preserve very small
// nonzero reverse-Z values instead of imposing an artificial near / 0.0001 far.
fn projection_depth_to_view_depth(inverse_projection: mat4x4<f32>, depth: f32) -> f32 {
    let view_z = inverse_projection[2][2] * depth + inverse_projection[3][2];
    let view_w = inverse_projection[2][3] * depth + inverse_projection[3][3];
    let safe_w = max(abs(view_w), 1e-20) * select(-1.0, 1.0, view_w >= 0.0);
    return max(-view_z / safe_w, 0.0);
}

// Motion's predicted previous NDC depth is stored in binary16. Bound both
// sides of its rounding interval in view space; near an orthographic near
// plane the lower side matters even when depth rounded all the way to 1.
// Half a normal half-float ULP is <= depth / 2048, and the subnormal half-step
// is 2^-25. Using half-steps also keeps the smallest positive binary16 value's
// lower endpoint above zero for infinite reverse-Z perspective projections.
fn projection_depth_quantization_tolerance(inverse_projection: mat4x4<f32>, depth: f32) -> f32 {
    let half_step = max(depth * 0.00048828125, 0.000000029802322388);
    let center = projection_depth_to_view_depth(inverse_projection, depth);
    let lower = projection_depth_to_view_depth(inverse_projection, max(depth - half_step, 1e-20));
    let upper = projection_depth_to_view_depth(inverse_projection, min(depth + half_step, 1.0));
    return 2.0 * max(abs(center - lower), abs(center - upper));
}
