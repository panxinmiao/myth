//! Shadow Utilities
//!
//! Pure math functions for shadow mapping, extracted from render passes
//! for reuse and testability.
//!
//! # Provided Functions
//!
//! - Cascade split computation (Practical Split Scheme)
//! - Frustum corner extraction in world space
//! - Orthographic VP matrix construction for CSM cascades
//! - Perspective VP matrix construction for spot light shadows
//! - High-level view builders for directional and spot lights

use glam::{Mat4, Vec3, Vec4};

use crate::core::view::{RasterProjectionView, RenderView};
use myth_scene::camera::{Frustum, RenderCamera};
use myth_scene::light::{PointLight, ShadowConfig, SpotLight};

/// Maximum cascade count per directional light.
pub const MAX_CASCADES: u32 = 4;

/// Number of faces on a cube map (used for point light omnidirectional shadows).
pub const CUBE_FACES: u32 = 6;

/// Maximum number of visible CPU rectangular lights receiving shadow cubes.
pub const MAX_AREA_SHADOW_LIGHTS: usize = 4;

/// Converts the exact conventional-Z projection into PCSS depth/UV metadata.
/// Orthographic near values may be negative because CSM extends toward casters.
#[must_use]
pub(crate) fn projection_depth_params(projection: Mat4, orthographic: bool) -> Vec4 {
    let z_scale = projection.z_axis.z;
    let z_offset = projection.w_axis.z;
    let near = z_offset / z_scale;
    let far = if orthographic {
        (z_offset - 1.0) / z_scale
    } else {
        z_offset / (z_scale + 1.0)
    };
    let params = Vec4::new(
        near,
        far,
        projection.x_axis.x.abs() * 0.5,
        projection.y_axis.y.abs() * 0.5,
    );
    // Very large perspective ranges can round z_scale to -1. Disable PCSS
    // for an unrecoverable projection rather than upload infinite metadata.
    if params.is_finite() {
        params
    } else {
        Vec4::ZERO
    }
}

// ============================================================================
// Cascade Split Computation
// ============================================================================

/// Computes cascade split distances using the Practical Split Scheme.
///
/// `lambda` blends between uniform (`0.0`) and logarithmic (`1.0`) distribution.
/// Returns an array of far distances for each cascade (in view space).
#[must_use]
pub fn compute_cascade_splits(
    cascade_count: u32,
    near: f32,
    far: f32,
    lambda: f32,
) -> [f32; MAX_CASCADES as usize] {
    let mut splits = [0.0f32; MAX_CASCADES as usize];
    let n = cascade_count.min(MAX_CASCADES) as usize;

    for (i, split) in splits.iter_mut().enumerate().take(n) {
        let p = (i + 1) as f32 / n as f32;
        let log_split = near * (far / near).powf(p);
        let uni_split = near + (far - near) * p;
        *split = lambda * log_split + (1.0 - lambda) * uni_split;
    }

    // Ensure the last split reaches the far plane
    if n > 0 {
        splits[n - 1] = far;
    }

    splits
}

// ============================================================================
// Frustum Corners in World Space
// ============================================================================

/// Computes the 8 frustum corners of a view-space frustum slice in world space.
///
/// Intersects each projected corner with the requested view-space depths.
/// This preserves orthographic extents and asymmetric perspective offsets,
/// independently of conventional/reverse Z or an infinite camera far plane.
#[must_use]
pub fn compute_frustum_corners_world(
    camera: &RenderCamera,
    slice_near: f32,
    slice_far: f32,
) -> [Vec3; 8] {
    // Subpixel camera jitter must not move the shadow projection's texel grid.
    let proj = camera.unjittered_projection;
    let inv_view = camera.view_matrix.inverse();
    let mut corners_world = [Vec3::ZERO; 8];
    let ndc_corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    for (face, depth) in [slice_near, slice_far].into_iter().enumerate() {
        let clip_center = proj * Vec4::new(0.0, 0.0, -depth, 1.0);
        for (corner, (ndc_x, ndc_y)) in ndc_corners.into_iter().enumerate() {
            // Solve clip.xy = ndc.xy * clip.w with view z fixed at -depth.
            // Unlike FOV-based reconstruction, orthographic clip.w stays 1.
            // Keeping the cross terms also supports skewed camera projections.
            let a = proj.x_axis.x - ndc_x * proj.x_axis.w;
            let b = proj.y_axis.x - ndc_x * proj.y_axis.w;
            let c = proj.x_axis.y - ndc_y * proj.x_axis.w;
            let d = proj.y_axis.y - ndc_y * proj.y_axis.w;
            let rhs_x = ndc_x * clip_center.w - clip_center.x;
            let rhs_y = ndc_y * clip_center.w - clip_center.y;
            let determinant = a * d - b * c;
            let view_corner = Vec3::new(
                (rhs_x * d - b * rhs_y) / determinant,
                (a * rhs_y - rhs_x * c) / determinant,
                -depth,
            );
            corners_world[face * 4 + corner] = inv_view.transform_point3(view_corner);
        }
    }
    corners_world
}

// ============================================================================
// CSM: Build Cascade VP Matrix
// ============================================================================

/// Builds an orthographic VP matrix for one CSM cascade.
///
/// Fits a rotation-invariant bounding sphere around the frustum slice and
/// applies texel alignment to prevent shimmer when the camera moves.
#[must_use]
pub fn build_cascade_vp(
    light_direction: Vec3,
    frustum_corners: &[Vec3; 8],
    shadow_map_size: u32,
    caster_extension: f32,
) -> Mat4 {
    let (view, projection, _) = build_cascade_projection(
        light_direction,
        frustum_corners,
        shadow_map_size,
        caster_extension,
    );
    projection * view
}

/// Returns the exact view/projection pair and world-space eye used for a CSM
/// cascade. Keeping this decomposition is required by Gaussian covariance
/// projection in the shadow view.
fn build_cascade_projection(
    light_direction: Vec3,
    frustum_corners: &[Vec3; 8],
    shadow_map_size: u32,
    caster_extension: f32,
) -> (Mat4, Mat4, Vec3) {
    let safe_dir = if light_direction.length_squared() > 1e-6 {
        light_direction.normalize()
    } else {
        -Vec3::Z
    };

    // Compute frustum center
    let mut center = Vec3::ZERO;
    for c in frustum_corners {
        center += *c;
    }
    center /= 8.0;

    // A bounding sphere keeps the projection scale stable as the camera rotates.
    let mut radius = 0.0f32;
    for c in frustum_corners {
        radius = radius.max(c.distance(center));
    }

    // Quantize to a fraction of a world unit to absorb floating-point variation
    // without wasting most of a small cascade's shadow-map resolution.
    radius = (radius * 16.0).ceil().max(1.0) / 16.0;

    // Nearest-texel snapping can move the center by half a texel on either axis.
    // Reserve that space without changing the extent based on camera position:
    // radius - radius / resolution must still enclose the bounding sphere.
    // A one-pixel map has no useful stable interior, so leave its center unsnapped.
    let resolution = shadow_map_size.max(1) as f32;
    if shadow_map_size > 1 {
        radius *= resolution / (resolution - 1.0);
    }

    let diameter = radius * 2.0;

    // Temp view to determine stable up vector (looking in light direction)
    let up = if safe_dir.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let temp_view = Mat4::look_at_rh(Vec3::ZERO, safe_dir, up);

    // Transform center to light space to find stable up vector
    let mut center_light_space = temp_view.transform_point3(center);

    // Texel alignment uses the padded projection's actual texel size.
    if shadow_map_size > 1 {
        let texel_size = diameter / resolution;
        center_light_space.x = (center_light_space.x / texel_size).round() * texel_size;
        center_light_space.y = (center_light_space.y / texel_size).round() * texel_size;
    }

    // Transform back to world space after snapping
    let center_world_space = temp_view.inverse().transform_point3(center_light_space);

    let eye = center_world_space - safe_dir;
    let light_view = Mat4::look_at_rh(eye, center_world_space, up);

    let z_far = radius + 50.0; // View frustum extends beyond the bounding sphere to catch casters outside the frustum
    let z_near = -radius - caster_extension; // Extend near plane towards the light to include casters between the camera and light

    let proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, z_near, z_far);

    (light_view, proj, eye)
}

// ============================================================================
// Spot Light VP Matrix
// ============================================================================

/// Builds a perspective VP matrix for a spot light shadow.
#[must_use]
pub fn build_spot_vp(position: Vec3, direction: Vec3, spot: &SpotLight) -> Mat4 {
    let (view, projection) = build_spot_projection(position, direction, spot);
    projection * view
}

fn build_spot_projection(position: Vec3, direction: Vec3, spot: &SpotLight) -> (Mat4, Mat4) {
    let safe_dir = if direction.length_squared() > 1e-6 {
        direction.normalize()
    } else {
        -Vec3::Z
    };
    let up = if safe_dir.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let view = Mat4::look_at_rh(position, position + safe_dir, up);
    let fov = (spot.outer_cone * 2.0).clamp(0.1, std::f32::consts::PI - 0.01);
    let far = spot.range.max(1.0);
    let proj = Mat4::perspective_rh(fov, 1.0, 0.1, far);
    (view, proj)
}

// ============================================================================
// High-level View Builders
// ============================================================================

/// Builds all cascade [`RenderView`]s for a single directional light.
///
/// # Arguments
///
/// - `light_id`: Unique ID of the light.
/// - `light_direction`: World-space direction the light is shining.
/// - `light_buffer_index`: Index into the GPU light storage buffer.
/// - `camera`: The main camera (used to extract frustum slices).
/// - `shadow_cfg`: Shadow configuration for this light.
/// - `shadow_far`: Effective shadow far distance (clamped to camera far).
/// - `caster_extension`: Maximum scene caster extent (for Z extension).
/// - `base_layer`: Starting layer index in the shadow map array.
///
/// Returns a `Vec<RenderView>` with one entry per cascade, plus the
/// computed split distances (indexed by cascade in `[f32; MAX_CASCADES]`).
#[must_use]
pub fn build_directional_views(
    light_id: u64,
    light_direction: Vec3,
    light_buffer_index: usize,
    camera: &RenderCamera,
    shadow_cfg: &ShadowConfig,
    shadow_far: f32,
    caster_extension: f32,
    base_layer: u32,
) -> (Vec<RenderView>, [f32; MAX_CASCADES as usize]) {
    let mut views = Vec::with_capacity(shadow_cfg.cascade_count.clamp(1, MAX_CASCADES) as usize);
    let splits = append_directional_views(
        light_id,
        light_direction,
        light_buffer_index,
        camera,
        shadow_cfg,
        shadow_far,
        caster_extension,
        base_layer,
        &mut views,
    );
    (views, splits)
}

/// Appends directional cascade views into caller-retained storage.
///
/// This is the zero-intermediate-allocation path used by `RenderFrame`; the
/// owned [`build_directional_views`] wrapper remains for public compatibility.
#[allow(clippy::too_many_arguments)]
pub fn append_directional_views(
    light_id: u64,
    light_direction: Vec3,
    light_buffer_index: usize,
    camera: &RenderCamera,
    shadow_cfg: &ShadowConfig,
    shadow_far: f32,
    caster_extension: f32,
    base_layer: u32,
    views: &mut Vec<RenderView>,
) -> [f32; MAX_CASCADES as usize] {
    let cascade_count = shadow_cfg.cascade_count.clamp(1, MAX_CASCADES);
    let cam_near = camera.near.max(0.1);

    let splits = compute_cascade_splits(
        cascade_count,
        cam_near,
        shadow_far,
        shadow_cfg.cascade_split_lambda,
    );

    views.reserve(cascade_count as usize);
    let mut prev_split = cam_near;

    for (c, split) in splits.iter().enumerate().take(cascade_count as usize) {
        let slice_near = prev_split;
        let slice_far = *split;
        prev_split = slice_far;

        let corners = compute_frustum_corners_world(camera, slice_near, slice_far);
        let (view, projection, eye) = build_cascade_projection(
            light_direction,
            &corners,
            shadow_cfg.map_size,
            caster_extension,
        );
        let vp = projection * view;

        // Build culling frustum from the cascade VP.
        // Uses standard-Z extraction since the ortho projection uses standard depth [0, 1].
        // The near plane is disabled (set to zero) so that shadow casters towards the light
        // direction are never culled — only the XY bounds and far plane limit the set.
        let frustum = Frustum::from_matrix_shadow_caster(vp);

        views.push(
            RenderView::new_shadow(
                light_id,
                base_layer + c as u32,
                light_buffer_index,
                "DirectionalShadow",
                vp,
                frustum,
                (shadow_cfg.map_size, shadow_cfg.map_size),
                Some(splits[c]),
            )
            .with_raster_projection(RasterProjectionView {
                view,
                projection,
                eye,
                viewport_size: (shadow_cfg.map_size, shadow_cfg.map_size),
                standard_z: true,
            }),
        );
    }

    splits
}

/// Builds a single [`RenderView`] for a spot light shadow.
#[must_use]
pub fn build_spot_view(
    light_id: u64,
    light_buffer_index: usize,
    position: Vec3,
    direction: Vec3,
    spot: &SpotLight,
    shadow_cfg: &ShadowConfig,
    base_layer: u32,
) -> RenderView {
    let (view, projection) = build_spot_projection(position, direction, spot);
    let vp = projection * view;
    let frustum = Frustum::from_matrix_standard_z(vp);

    RenderView::new_shadow(
        light_id,
        base_layer,
        light_buffer_index,
        "SpotShadow",
        vp,
        frustum,
        (shadow_cfg.map_size, shadow_cfg.map_size),
        None,
    )
    .with_raster_projection(RasterProjectionView {
        view,
        projection,
        eye: position,
        viewport_size: (shadow_cfg.map_size, shadow_cfg.map_size),
        standard_z: true,
    })
}

// ============================================================================
// Point Light: Cube Face VP Matrices
// ============================================================================

/// Cube face definitions: (direction, up) pairs for the 6 standard cube map
/// faces in the order +X, −X, +Y, −Y, +Z, −Z.
///
/// Follows the WebGPU / wgpu convention where cube map textures are laid out
/// as array layers 0–5 corresponding to +X, −X, +Y, −Y, +Z, −Z.
const CUBE_FACE_DIRS: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),     // +X
    (Vec3::NEG_X, Vec3::NEG_Y), // −X
    (Vec3::Y, Vec3::Z),         // +Y
    (Vec3::NEG_Y, Vec3::NEG_Z), // −Y
    (Vec3::Z, Vec3::NEG_Y),     // +Z
    (Vec3::NEG_Z, Vec3::NEG_Y), // −Z
];

/// Builds 6 perspective VP matrices for a point light located at `position`.
///
/// Each matrix corresponds to one cube map face (+X, −X, +Y, −Y, +Z, −Z)
/// with a 90° FOV and aspect ratio 1.0. The near plane is fixed at 0.1
/// and the projection far plane is `max(range, 0.11)`, preserving a finite
/// depth interval for very short authored ranges.
#[must_use]
pub fn build_point_vps(position: Vec3, range: f32) -> [Mat4; CUBE_FACES as usize] {
    build_point_projections(position, range).map(|(view, projection)| projection * view)
}

fn build_point_projections(position: Vec3, range: f32) -> [(Mat4, Mat4); CUBE_FACES as usize] {
    let near = 0.1f32;
    let far = range.max(near + 0.01);
    let mut proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, near, far);

    proj.y_axis.y *= -1.0; // Flip Y for cube maps to match texture coordinate conventions

    let mut projections = [(Mat4::IDENTITY, Mat4::IDENTITY); CUBE_FACES as usize];
    for (i, (dir, up)) in CUBE_FACE_DIRS.iter().enumerate() {
        let view = Mat4::look_at_rh(position, position + *dir, *up);
        projections[i] = (view, proj);
    }
    projections
}

/// Builds 6 [`RenderView`]s for a point light's omnidirectional shadow.
///
/// Each view is a 90° FOV perspective camera aimed at one cube map face.
/// The returned views use consecutive `layer_index` values starting at
/// `base_layer`, suitable for addressing layers within a `CubeArray` texture.
///
/// # Arguments
///
/// - `light_id`: Unique ID of the point light.
/// - `light_buffer_index`: Index into the GPU light storage buffer.
/// - `position`: World-space position of the point light.
/// - `point`: Point light parameters (range).
/// - `shadow_cfg`: Shadow configuration (map size, bias, etc.).
/// - `base_layer`: Starting layer index in the cube array texture.
#[must_use]
pub fn build_point_views(
    light_id: u64,
    light_buffer_index: usize,
    position: Vec3,
    point: &PointLight,
    shadow_cfg: &ShadowConfig,
    base_layer: u32,
) -> Vec<RenderView> {
    let mut views = Vec::with_capacity(CUBE_FACES as usize);
    append_point_views(
        light_id,
        light_buffer_index,
        position,
        point,
        shadow_cfg,
        base_layer,
        &mut views,
    );
    views
}

/// Appends the six point-light cube faces into caller-retained storage.
pub fn append_point_views(
    light_id: u64,
    light_buffer_index: usize,
    position: Vec3,
    point: &PointLight,
    shadow_cfg: &ShadowConfig,
    base_layer: u32,
    views: &mut Vec<RenderView>,
) {
    let projections = build_point_projections(position, point.range);
    views.reserve(CUBE_FACES as usize);
    for (face, (view, projection)) in projections.into_iter().enumerate() {
        let vp = projection * view;
        let frustum = Frustum::from_matrix_standard_z(vp);
        views.push(
            RenderView::new_shadow(
                light_id,
                base_layer + face as u32,
                light_buffer_index,
                "PointShadow",
                vp,
                frustum,
                (shadow_cfg.map_size, shadow_cfg.map_size),
                None,
            )
            .with_raster_projection(RasterProjectionView {
                view,
                projection,
                eye: position,
                viewport_size: (shadow_cfg.map_size, shadow_cfg.map_size),
                standard_z: true,
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_view_builders_preserve_exact_projection_facts() {
        let shadow = ShadowConfig {
            map_size: 256,
            ..ShadowConfig::default()
        };
        let spot = SpotLight {
            range: 25.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        };
        let spot_eye = Vec3::new(3.0, 4.0, 5.0);
        let spot_view = build_spot_view(
            7,
            0,
            spot_eye,
            Vec3::new(-0.2, -1.0, -0.3),
            &spot,
            &shadow,
            0,
        );
        let spot_projection = spot_view
            .raster_projection
            .expect("engine-built spot shadow view must retain projection facts");
        assert!(
            spot_projection
                .view_projection()
                .abs_diff_eq(spot_view.view_projection, 1.0e-5)
        );
        assert!(spot_projection.eye.abs_diff_eq(spot_eye, 1.0e-6));
        assert_eq!(spot_projection.viewport_size, (256, 256));
        assert!(spot_projection.standard_z);

        let point_eye = Vec3::new(-2.0, 1.0, 6.0);
        let point_views =
            build_point_views(9, 1, point_eye, &PointLight { range: 30.0 }, &shadow, 4);
        assert_eq!(point_views.len(), CUBE_FACES as usize);
        for view in point_views {
            let projection = view
                .raster_projection
                .expect("engine-built point shadow view must retain projection facts");
            assert!(
                projection
                    .view_projection()
                    .abs_diff_eq(view.view_projection, 1.0e-5)
            );
            assert!(projection.eye.abs_diff_eq(point_eye, 1.0e-6));
            assert!(projection.standard_z);
        }

        let corners = [
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, -2.0),
            Vec3::new(-2.0, 2.0, -2.0),
            Vec3::new(-4.0, -4.0, -10.0),
            Vec3::new(4.0, -4.0, -10.0),
            Vec3::new(4.0, 4.0, -10.0),
            Vec3::new(-4.0, 4.0, -10.0),
        ];
        let (view, projection, eye) =
            build_cascade_projection(Vec3::new(-0.4, -1.0, -0.2), &corners, 256, 50.0);
        assert!((projection * view).abs_diff_eq(
            build_cascade_vp(Vec3::new(-0.4, -1.0, -0.2), &corners, 256, 50.0),
            1.0e-5,
        ));
        assert!(eye.is_finite());
    }

    #[test]
    fn point_shadow_projection_preserves_safe_near_far_and_depth_mapping() {
        const NEAR: f32 = 0.1;
        const MIN_DEPTH_SPAN: f32 = 0.01;

        for range in [0.05_f32, 0.10, 0.105, 0.11, 25.0] {
            let safe_far = range.max(NEAR + MIN_DEPTH_SPAN);
            assert_eq!(safe_far.to_bits(), range.max(0.11).to_bits());
            let (_, projection) = build_point_projections(Vec3::ZERO, range)[0];
            let projected_near = projection.project_point3(Vec3::new(0.0, 0.0, -NEAR)).z;
            let projected_far = projection.project_point3(Vec3::new(0.0, 0.0, -safe_far)).z;
            assert!(projected_near.is_finite());
            assert!(projected_far.is_finite());
            assert!(projected_near.abs() <= 1.0e-5, "range={range}");
            assert!((projected_far - 1.0).abs() <= 1.0e-5, "range={range}");

            let planar_z = range * 0.5;
            let receiver_depth = (safe_far * (planar_z - NEAR)) / (planar_z * (safe_far - NEAR));
            let projected_depth = projection.project_point3(Vec3::new(0.0, 0.0, -planar_z)).z;
            assert!(receiver_depth.is_finite(), "range={range}");
            assert!(projected_depth.is_finite(), "range={range}");
            assert!(
                (receiver_depth - projected_depth).abs() <= 1.0e-5,
                "range={range}, receiver={receiver_depth}, projection={projected_depth}"
            );
        }
    }
}
