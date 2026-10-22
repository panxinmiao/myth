// Visible-only outer contour of a complete selected group. All inputs use the
// unjittered output pixel grid; these pixels never enter temporal history.
{$ include 'core/full_screen_vertex' $}

struct OutlineParams {
    color: vec4<f32>,
    // width in output pixels, reverse-Z depth tolerance, reserved, reserved.
    shape: vec4<f32>,
    // Conservative projected AABB before adding the contour's pixel radius.
    pixel_bounds: vec4<f32>,
};

@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var selected_depth: texture_depth_2d;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> outline: OutlineParams;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    let base = textureLoad(scene_color, pixel, 0);
    let width = clamp(outline.shape.x, 1.0, 6.0);
    let padding = vec2<f32>(width + 1.0);
    if (any(in.position.xy < outline.pixel_bounds.xy - padding) ||
        any(in.position.xy > outline.pixel_bounds.zw + padding)) {
        return base;
    }
    // A union mask suppresses seams between selected child meshes, and retaining
    // its hidden interior prevents false contours along foreground occluders.
    if (outline.color.a <= 0.0 || textureLoad(selected_depth, pixel, 0) > 0.0) {
        return base;
    }

    let size = vec2<i32>(textureDimensions(selected_depth));
    let receiver_depth = textureLoad(scene_depth, pixel, 0);
    let radius = i32(ceil(width + 1.0));
    let bias = outline.shape.y;
    var coverage = 0.0;
    // At most a 15x15 neighborhood; the circle test rejects corner taps before
    // loading textures. Width 3 uses a 9x9 neighborhood. The outermost pixel has
    // smooth coverage, including when neither FXAA nor MSAA is enabled.
    for (var y = -radius; y <= radius; y += 1) {
        for (var x = -radius; x <= radius; x += 1) {
            let offset = vec2<i32>(x, y);
            let distance = length(vec2<f32>(offset));
            if (distance >= width + 1.0) { continue; }
            let candidate = pixel + offset;
            // Out-of-bounds taps are empty, not repeated edge texels.
            if (any(candidate < vec2<i32>(0)) || any(candidate >= size)) { continue; }
            let depth = textureLoad(selected_depth, candidate, 0);
            if (depth <= 0.0 || depth + bias < receiver_depth) { continue; }
            if (depth + bias < textureLoad(scene_depth, candidate, 0)) { continue; }
            // Pixel centers are half a pixel inside the binary mask boundary.
            // This produces the requested width plus a one-pixel antialiased rim.
            coverage = max(coverage, 1.0 - smoothstep(width, width + 1.0, distance));
        }
    }
    let alpha = coverage * outline.color.a;
    // Preserve the scene's alpha contract; this is a color annotation, not new
    // geometry or a replacement for the canvas compositing policy.
    return vec4<f32>(mix(base.rgb, outline.color.rgb, alpha), base.a);
}

