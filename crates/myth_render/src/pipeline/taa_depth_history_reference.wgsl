fn previous_position(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let clip = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), depth, 1.0);
    let world = u_params.previous_inverse_view_projection * clip;
    return world.xyz / max(world.w, 1e-10);
}

fn surface_history_valid(raw_uv: vec2<f32>, predicted_depth: f32, dimensions: vec2<i32>) -> bool {
    if (!inside_view(raw_uv) || predicted_depth <= 0.0) { return false; }
    let previous_uv = raw_uv - u_params.jitter.zw * vec2<f32>(0.5, -0.5);
    let expected = previous_position(previous_uv, predicted_depth);
    let near_position = previous_position(previous_uv, 1.0);
    // Both points belong to the previous camera, including orthographic views.
    // Account for the half-float depth payload, especially near an ortho plane.
    let depth_step = max(predicted_depth * 0.001, 0.00000006);
    let upper_depth = min(1.0, predicted_depth + depth_step);
    let lower_depth = max(predicted_depth * 0.5, predicted_depth - depth_step);
    // Check both sides: rounding to exactly 1 must not erase the error bound
    // for a surface close to an orthographic camera's near plane.
    let quantization = max(
        distance(expected, previous_position(previous_uv, upper_depth)),
        distance(expected, previous_position(previous_uv, lower_depth)));
    let tolerance = max(0.001, max(
        DEPTH_REJECTION_TOLERANCE * distance(expected, near_position), 2.0 * quantization));
    let base = vec2<i32>(floor(raw_uv * vec2<f32>(dimensions) - 0.5));
    // Test the footprint without filtering depth across unrelated surfaces.
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let coord = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dimensions - 1);
            let depth = textureLoad(t_history_depth, coord, 0);
            if (depth > 0.0 && distance(expected, previous_position(previous_uv, depth)) <= tolerance) {
                return true;
            }
        }
    }
    return false;
}
