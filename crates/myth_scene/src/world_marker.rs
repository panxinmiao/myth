//! Camera-facing world markers with a stable screen-space footprint.
//!
//! This module deliberately models the small primitive needed by annotations,
//! points of interest, and editor handles.  It is not a general sprite system:
//! markers share an atlas per batch and always face the active camera.

use glam::{UVec2, Vec2, Vec3, Vec4};
use myth_resources::TextureHandle;

use crate::camera::RenderCamera;

const CLIP_EPSILON: f32 = 1.0e-6;

/// One camera-facing marker anchored in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldMarker {
    /// World-space point used for projection and depth testing.
    pub anchor: Vec3,
    /// Marker extent in physical viewport pixels.
    pub size_px: Vec2,
    /// Normalised point inside the quad placed on [`Self::anchor`].
    /// `(0.5, 1.0)` anchors the bottom-centre of a pin.
    pub pivot: Vec2,
    /// Atlas rectangle `(u_min, v_min, u_max, v_max)`.
    pub uv_rect: Vec4,
    /// Linear RGBA tint multiplied with the atlas sample.
    pub color: Vec4,
    /// Stable application identifier, also returned by hit testing.
    pub id: u32,
    /// Higher priority markers win decluttering and pointer hits.
    pub priority: i32,
}

impl WorldMarker {
    /// Creates a bottom-centred, full-atlas white marker.
    #[must_use]
    pub const fn new(id: u32, anchor: Vec3, size_px: Vec2) -> Self {
        Self {
            anchor,
            size_px,
            pivot: Vec2::new(0.5, 1.0),
            uv_rect: Vec4::new(0.0, 0.0, 1.0, 1.0),
            color: Vec4::ONE,
            id,
            priority: 0,
        }
    }
}

/// PlayCanvas-style two-layer visibility policy.
///
/// The base layer tests the marker anchor against scene depth.  The overlay
/// layer ignores depth and remains faintly visible through geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldMarkerOcclusion {
    /// Whether to draw the full-opacity, depth-tested base layer.
    pub depth_test_base: bool,
    /// Opacity multiplier for the always-visible overlay layer.
    pub overlay_alpha: f32,
    /// Reverse-Z NDC bias added to the marker anchor before the base test.
    pub depth_bias_ndc: f32,
}

impl WorldMarkerOcclusion {
    /// A single full-opacity layer which ignores scene depth.
    pub const ALWAYS_VISIBLE: Self = Self {
        depth_test_base: false,
        overlay_alpha: 1.0,
        depth_bias_ndc: 0.0,
    };
}

impl Default for WorldMarkerOcclusion {
    fn default() -> Self {
        Self {
            depth_test_base: true,
            overlay_alpha: 0.25,
            // GreaterEqual already accepts an exactly coincident anchor in
            // reverse-Z.  A fixed NDC offset grows into a very large world-
            // space displacement at distance, so bias is explicit opt-in.
            depth_bias_ndc: 0.0,
        }
    }
}

/// A draw batch sharing one optional texture atlas and visibility policy.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldMarkerBatch {
    /// Cheap retained visibility gate.  Capture systems can suppress markers
    /// for one submission without dropping atlas handles or vector capacity.
    pub enabled: bool,
    /// Optional atlas. `None` uses a white texel, making
    /// [`WorldMarker::color`] a procedural solid-colour marker. Renderers skip
    /// the whole batch while a `Some` atlas is missing or pending; input code
    /// that can observe pending assets should use the availability-aware
    /// layout/hit-test helpers or temporarily set [`Self::enabled`] to false.
    pub atlas: Option<TextureHandle>,
    pub markers: Vec<WorldMarker>,
    pub occlusion: WorldMarkerOcclusion,
    /// Suppress lower-priority markers whose screen rectangles overlap a
    /// marker selected earlier in the same frame.
    pub declutter: bool,
    /// Extra viewport margin retained during culling, in pixels.
    pub viewport_margin_px: f32,
}

impl Default for WorldMarkerBatch {
    fn default() -> Self {
        Self {
            enabled: true,
            atlas: None,
            markers: Vec::new(),
            occlusion: WorldMarkerOcclusion::default(),
            declutter: true,
            viewport_margin_px: 0.0,
        }
    }
}

/// Deterministic screen-space result shared by rendering and input handling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldMarkerScreenRegion {
    pub id: u32,
    /// `(min_x, min_y, max_x, max_y)` in physical viewport pixels.
    pub rect_px: Vec4,
    /// Reverse-Z NDC depth in `[0, 1]` (larger values are closer).
    pub ndc_depth: f32,
    pub priority: i32,
    pub batch_index: usize,
    pub marker_index: usize,
}

impl WorldMarkerScreenRegion {
    #[must_use]
    pub fn contains(self, point_px: Vec2) -> bool {
        point_px.x >= self.rect_px.x
            && point_px.y >= self.rect_px.y
            && point_px.x <= self.rect_px.z
            && point_px.y <= self.rect_px.w
    }
}

/// Stable pointer-hit result for a world marker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldMarkerHit {
    pub id: u32,
    pub rect_px: Vec4,
    pub ndc_depth: f32,
    pub priority: i32,
    pub batch_index: usize,
    pub marker_index: usize,
}

#[derive(Debug, Clone, Copy)]
struct LayoutCandidate {
    region: WorldMarkerScreenRegion,
    declutter: bool,
}

/// Projects, clips, and declutters markers with the same unjittered camera
/// contract used by the native GPU primitive.
///
/// The returned order is draw order: low priority first, high priority last.
#[must_use]
pub fn layout_world_markers(
    camera: &RenderCamera,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
) -> Vec<WorldMarkerScreenRegion> {
    layout_world_markers_with_view_projection_inner(
        camera.unjittered_projection * camera.view_matrix,
        viewport,
        batches,
        None,
    )
}

/// Availability-aware form of [`layout_world_markers`].
///
/// `batch_visibility` must use the same indexing as `batches`. Missing mask
/// entries fail closed. This lets rendering and input omit a batch whose
/// `Some` atlas has not become available without allowing its markers to
/// suppress ready markers during decluttering.
#[must_use]
pub fn layout_world_markers_with_visibility(
    camera: &RenderCamera,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    batch_visibility: &[bool],
) -> Vec<WorldMarkerScreenRegion> {
    layout_world_markers_with_view_projection_inner(
        camera.unjittered_projection * camera.view_matrix,
        viewport,
        batches,
        Some(batch_visibility),
    )
}

/// Matrix-based form of [`layout_world_markers`] for update/input systems
/// which must not consume a [`RenderCamera`] extraction boundary.
#[must_use]
pub fn layout_world_markers_with_view_projection(
    unjittered_view_projection: glam::Mat4,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
) -> Vec<WorldMarkerScreenRegion> {
    layout_world_markers_with_view_projection_inner(
        unjittered_view_projection,
        viewport,
        batches,
        None,
    )
}

/// Matrix-based, availability-aware form of
/// [`layout_world_markers_with_visibility`].
#[must_use]
pub fn layout_world_markers_with_view_projection_and_visibility(
    unjittered_view_projection: glam::Mat4,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    batch_visibility: &[bool],
) -> Vec<WorldMarkerScreenRegion> {
    layout_world_markers_with_view_projection_inner(
        unjittered_view_projection,
        viewport,
        batches,
        Some(batch_visibility),
    )
}

fn layout_world_markers_with_view_projection_inner(
    unjittered_view_projection: glam::Mat4,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    batch_visibility: Option<&[bool]>,
) -> Vec<WorldMarkerScreenRegion> {
    if viewport.x == 0 || viewport.y == 0 {
        return Vec::new();
    }

    if !unjittered_view_projection.is_finite() {
        return Vec::new();
    }

    let viewport_px = viewport.as_vec2();
    let mut candidates = Vec::new();
    for (batch_index, batch) in batches.iter().enumerate() {
        let available = batch_visibility
            .is_none_or(|visibility| visibility.get(batch_index).copied().unwrap_or(false));
        let overlay_visible =
            batch.occlusion.overlay_alpha.is_finite() && batch.occlusion.overlay_alpha > 0.0;
        if !batch.enabled || !available || (!batch.occlusion.depth_test_base && !overlay_visible) {
            continue;
        }
        let margin = batch.viewport_margin_px.max(0.0);
        for (marker_index, marker) in batch.markers.iter().copied().enumerate() {
            if !marker.anchor.is_finite()
                || !marker.size_px.is_finite()
                || !marker.pivot.is_finite()
                || !marker.uv_rect.is_finite()
                || !marker.color.is_finite()
                || marker.size_px.x <= 0.0
                || marker.size_px.y <= 0.0
                || marker.color.w <= 0.0
            {
                continue;
            }

            // The procedural white atlas cannot raise alpha above this tint.
            // Every layer multiplies by at most one, and fragments at or below
            // this threshold are discarded, so this marker cannot take a hit
            // or suppress a drawable marker during decluttering.
            if batch.atlas.is_none() && marker.color.w <= 0.01 {
                continue;
            }

            let clip = unjittered_view_projection * marker.anchor.extend(1.0);
            if !clip.is_finite() || clip.w <= CLIP_EPSILON {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            if !ndc.is_finite() || !(0.0..=1.0).contains(&ndc.z) {
                continue;
            }

            let anchor_px = Vec2::new(
                (ndc.x * 0.5 + 0.5) * viewport_px.x,
                (0.5 - ndc.y * 0.5) * viewport_px.y,
            );
            let min = anchor_px - marker.pivot * marker.size_px;
            let max = min + marker.size_px;
            if max.x < -margin
                || max.y < -margin
                || min.x > viewport_px.x + margin
                || min.y > viewport_px.y + margin
            {
                continue;
            }

            candidates.push(LayoutCandidate {
                region: WorldMarkerScreenRegion {
                    id: marker.id,
                    rect_px: Vec4::new(min.x, min.y, max.x, max.y),
                    ndc_depth: ndc.z,
                    priority: marker.priority,
                    batch_index,
                    marker_index,
                },
                declutter: batch.declutter,
            });
        }
    }

    // Selection order: higher priority first, then the closer anchor, then a
    // stable application id and source location.  This makes layout invariant
    // to unstable sorting implementations and repeatable for pointer input.
    candidates.sort_by(|a, b| {
        b.region
            .priority
            .cmp(&a.region.priority)
            .then_with(|| b.region.ndc_depth.total_cmp(&a.region.ndc_depth))
            .then_with(|| a.region.id.cmp(&b.region.id))
            .then_with(|| a.region.batch_index.cmp(&b.region.batch_index))
            .then_with(|| a.region.marker_index.cmp(&b.region.marker_index))
    });

    let mut selected: Vec<LayoutCandidate> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let overlaps = candidate.declutter
            && selected.iter().any(|accepted| {
                rectangles_overlap(candidate.region.rect_px, accepted.region.rect_px)
            });
        if !overlaps {
            selected.push(candidate);
        }
    }

    selected.sort_by(|a, b| {
        a.region
            .priority
            .cmp(&b.region.priority)
            .then_with(|| a.region.ndc_depth.total_cmp(&b.region.ndc_depth))
            .then_with(|| b.region.id.cmp(&a.region.id))
            .then_with(|| a.region.batch_index.cmp(&b.region.batch_index))
            .then_with(|| a.region.marker_index.cmp(&b.region.marker_index))
    });
    selected.into_iter().map(|entry| entry.region).collect()
}

/// Returns the top-most visible marker under a physical viewport pixel.
///
/// This calls [`layout_world_markers`] so hit testing cannot diverge from
/// renderer culling or decluttering.  The last matching region wins because
/// the layout result is already ordered back-to-front for alpha compositing.
#[must_use]
pub fn hit_test_world_markers(
    camera: &RenderCamera,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    pointer_px: Vec2,
) -> Option<WorldMarkerHit> {
    if !pointer_px.is_finite() {
        return None;
    }
    hit_test_world_marker_layout(layout_world_markers(camera, viewport, batches), pointer_px)
}

/// Availability-aware form of [`hit_test_world_markers`].
#[must_use]
pub fn hit_test_world_markers_with_visibility(
    camera: &RenderCamera,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    batch_visibility: &[bool],
    pointer_px: Vec2,
) -> Option<WorldMarkerHit> {
    if !pointer_px.is_finite() {
        return None;
    }
    hit_test_world_marker_layout(
        layout_world_markers_with_visibility(camera, viewport, batches, batch_visibility),
        pointer_px,
    )
}

/// Matrix-based form of [`hit_test_world_markers`] which is safe to call
/// before the renderer consumes its mutable camera snapshot.
#[must_use]
pub fn hit_test_world_markers_with_view_projection(
    unjittered_view_projection: glam::Mat4,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    pointer_px: Vec2,
) -> Option<WorldMarkerHit> {
    if !pointer_px.is_finite() {
        return None;
    }
    hit_test_world_marker_layout(
        layout_world_markers_with_view_projection(unjittered_view_projection, viewport, batches),
        pointer_px,
    )
}

/// Matrix-based, availability-aware form of
/// [`hit_test_world_markers_with_visibility`].
#[must_use]
pub fn hit_test_world_markers_with_view_projection_and_visibility(
    unjittered_view_projection: glam::Mat4,
    viewport: UVec2,
    batches: &[WorldMarkerBatch],
    batch_visibility: &[bool],
    pointer_px: Vec2,
) -> Option<WorldMarkerHit> {
    if !pointer_px.is_finite() {
        return None;
    }
    hit_test_world_marker_layout(
        layout_world_markers_with_view_projection_and_visibility(
            unjittered_view_projection,
            viewport,
            batches,
            batch_visibility,
        ),
        pointer_px,
    )
}

fn hit_test_world_marker_layout(
    layout: Vec<WorldMarkerScreenRegion>,
    pointer_px: Vec2,
) -> Option<WorldMarkerHit> {
    layout
        .into_iter()
        .rev()
        .find(|region| region.contains(pointer_px))
        .map(|region| WorldMarkerHit {
            id: region.id,
            rect_px: region.rect_px,
            ndc_depth: region.ndc_depth,
            priority: region.priority,
            batch_index: region.batch_index,
            marker_index: region.marker_index,
        })
}

#[inline]
fn rectangles_overlap(a: Vec4, b: Vec4) -> bool {
    a.x < b.z && a.z > b.x && a.y < b.w && a.w > b.y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use glam::Affine3A;

    fn camera() -> RenderCamera {
        let mut camera = Camera::new_perspective(60.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::IDENTITY);
        camera.extract_render_camera()
    }

    #[test]
    fn layout_uses_unjittered_projection_and_bottom_centre_pivot() {
        let mut camera = camera();
        let marker = WorldMarker::new(7, Vec3::new(0.0, 0.0, -2.0), Vec2::new(20.0, 40.0));
        let batches = [WorldMarkerBatch {
            markers: vec![marker],
            ..Default::default()
        }];

        let stable = layout_world_markers(&camera, UVec2::new(200, 200), &batches);
        assert_eq!(stable.len(), 1);
        assert_eq!(stable[0].rect_px, Vec4::new(90.0, 60.0, 110.0, 100.0));

        camera.projection_matrix.w_axis.x = 0.75;
        camera.view_projection_matrix = camera.projection_matrix * camera.view_matrix;
        let jittered = layout_world_markers(&camera, UVec2::new(200, 200), &batches);
        assert_eq!(jittered[0].rect_px, stable[0].rect_px);
    }

    #[test]
    fn layout_rejects_behind_camera_and_off_viewport_markers() {
        let camera = camera();
        let batch = WorldMarkerBatch {
            declutter: false,
            markers: vec![
                WorldMarker::new(1, Vec3::new(0.0, 0.0, 2.0), Vec2::splat(20.0)),
                WorldMarker::new(2, Vec3::new(100.0, 0.0, -2.0), Vec2::splat(20.0)),
                WorldMarker::new(3, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(20.0)),
            ],
            ..Default::default()
        };
        let regions = layout_world_markers(&camera, UVec2::new(200, 200), &[batch]);
        assert_eq!(
            regions.iter().map(|region| region.id).collect::<Vec<_>>(),
            vec![3]
        );
    }

    #[test]
    fn declutter_and_hit_test_choose_priority_then_depth_deterministically() {
        let camera = camera();
        let mut low = WorldMarker::new(10, Vec3::new(0.0, 0.0, -1.0), Vec2::splat(40.0));
        low.priority = 1;
        let mut high_far = WorldMarker::new(20, Vec3::new(0.0, 0.0, -3.0), Vec2::splat(40.0));
        high_far.priority = 5;
        let mut high_near = WorldMarker::new(30, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(40.0));
        high_near.priority = 5;

        let batch = WorldMarkerBatch {
            markers: vec![low, high_far, high_near],
            ..Default::default()
        };
        let regions =
            layout_world_markers(&camera, UVec2::new(200, 200), std::slice::from_ref(&batch));
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].id, 30);

        let hit = hit_test_world_markers(
            &camera,
            UVec2::new(200, 200),
            &[batch],
            Vec2::new(100.0, 90.0),
        )
        .unwrap();
        assert_eq!(hit.id, 30);
    }

    #[test]
    fn non_decluttered_hits_follow_render_priority_order() {
        let camera = camera();
        let mut lower = WorldMarker::new(1, Vec3::new(0.0, 0.0, -1.0), Vec2::splat(40.0));
        lower.priority = 1;
        let mut upper = lower;
        upper.id = 2;
        upper.priority = 2;
        let batch = WorldMarkerBatch {
            declutter: false,
            markers: vec![upper, lower],
            ..Default::default()
        };

        let hit = hit_test_world_markers(
            &camera,
            UVec2::new(200, 200),
            &[batch],
            Vec2::new(100.0, 90.0),
        )
        .unwrap();
        assert_eq!(hit.id, 2);
    }

    #[test]
    fn disabled_batch_suppresses_draw_layout_and_hits_without_dropping_data() {
        let camera = camera();
        let batch = WorldMarkerBatch {
            enabled: false,
            markers: vec![WorldMarker::new(
                9,
                Vec3::new(0.0, 0.0, -2.0),
                Vec2::splat(20.0),
            )],
            ..Default::default()
        };
        assert!(
            layout_world_markers(&camera, UVec2::splat(200), std::slice::from_ref(&batch))
                .is_empty()
        );
        assert!(
            hit_test_world_markers(&camera, UVec2::splat(200), &[batch], Vec2::splat(100.0),)
                .is_none()
        );
    }

    #[test]
    fn unavailable_atlas_batch_neither_declutters_nor_receives_hits() {
        let camera = camera();
        let mut unavailable = WorldMarker::new(1, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(40.0));
        unavailable.priority = 100;
        let ready = WorldMarker::new(2, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(40.0));
        let batches = [
            WorldMarkerBatch {
                markers: vec![unavailable],
                ..Default::default()
            },
            WorldMarkerBatch {
                markers: vec![ready],
                ..Default::default()
            },
        ];
        let visibility = [false, true];

        let layout =
            layout_world_markers_with_visibility(&camera, UVec2::splat(200), &batches, &visibility);
        assert_eq!(
            layout.iter().map(|region| region.id).collect::<Vec<_>>(),
            [2]
        );
        let hit = hit_test_world_markers_with_visibility(
            &camera,
            UVec2::splat(200),
            &batches,
            &visibility,
            Vec2::new(100.0, 90.0),
        )
        .expect("the ready marker must remain interactive");
        assert_eq!(hit.id, 2);
    }

    #[test]
    fn invisible_markers_and_batches_neither_declutter_nor_receive_hits() {
        let camera = camera();
        let visible = WorldMarker::new(2, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(40.0));
        for (alpha, expected_id) in [(0.0, 2), (0.005, 2), (0.01, 2), (0.02, 1)] {
            let mut transparent = WorldMarker::new(1, Vec3::new(0.0, 0.0, -2.0), Vec2::splat(40.0));
            transparent.priority = 100;
            transparent.color.w = alpha;
            let visible_batch = WorldMarkerBatch {
                markers: vec![transparent, visible],
                ..Default::default()
            };

            let layout = layout_world_markers(
                &camera,
                UVec2::splat(200),
                std::slice::from_ref(&visible_batch),
            );
            assert_eq!(
                layout.iter().map(|region| region.id).collect::<Vec<_>>(),
                [expected_id],
                "procedural alpha {alpha} must select the drawable marker"
            );
            let hit = hit_test_world_markers(
                &camera,
                UVec2::splat(200),
                std::slice::from_ref(&visible_batch),
                Vec2::new(100.0, 90.0),
            )
            .expect("the drawable marker must remain interactive");
            assert_eq!(hit.id, expected_id, "procedural alpha {alpha}");
        }

        for overlay_alpha in [0.0, f32::NAN] {
            let hidden_batch = WorldMarkerBatch {
                occlusion: WorldMarkerOcclusion {
                    depth_test_base: false,
                    overlay_alpha,
                    ..Default::default()
                },
                markers: vec![visible],
                ..Default::default()
            };
            assert!(
                layout_world_markers(&camera, UVec2::splat(200), &[hidden_batch]).is_empty(),
                "a batch with no drawable layer must not enter layout"
            );
        }
    }
}
