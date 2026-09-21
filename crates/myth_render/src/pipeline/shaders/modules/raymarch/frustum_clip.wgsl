// Clip a view-space segment against the actual jittered depth/color raster.
// Homogeneous clipping preserves a straight ray for perspective and orthographic
// projections, including the near/far planes and the thin jitter-only border.
struct ViewRaySegment {
    start: vec3<f32>,
    end: vec3<f32>,
    valid: bool,
};

fn clip_view_ray_to_frustum(start: vec3<f32>, end: vec3<f32>,
    projection: mat4x4<f32>, jitter: vec2<f32>) -> ViewRaySegment {
    let start_clip = projection * vec4<f32>(start, 1.0);
    let end_clip = projection * vec4<f32>(end, 1.0);
    let planes = array<vec4<f32>, 6>(
        vec4<f32>(1.0, 0.0, 0.0, 1.0 + jitter.x),
        vec4<f32>(-1.0, 0.0, 0.0, 1.0 - jitter.x),
        vec4<f32>(0.0, 1.0, 0.0, 1.0 + jitter.y),
        vec4<f32>(0.0, -1.0, 0.0, 1.0 - jitter.y),
        vec4<f32>(0.0, 0.0, -1.0, 1.0), // reverse-Z near: z <= w
        vec4<f32>(0.0, 0.0, 1.0, 0.0),  // reverse-Z far: z >= 0
    );
    var enter = 0.0;
    var exit = 1.0;
    for (var i = 0u; i < 6u; i++) {
        let first = dot(start_clip, planes[i]);
        let last = dot(end_clip, planes[i]);
        if (first < 0.0 && last < 0.0) {
            return ViewRaySegment(start, end, false);
        }
        if (first < 0.0) {
            enter = max(enter, -first / (last - first));
        } else if (last < 0.0) {
            exit = min(exit, -first / (last - first));
        }
    }
    if (enter >= exit) {
        return ViewRaySegment(start, end, false);
    }
    return ViewRaySegment(mix(start, end, enter), mix(start, end, exit), true);
}
