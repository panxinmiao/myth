//! Target-independent LOD planning for Myth Gaussian Stream (MGS).
//!
//! This module consumes only the transport-neutral Region/Representation
//! graph. Fetching, decoding, cache residency, and renderer transition state
//! remain separate concerns.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use super::{
    GaussianRegionId, GaussianRegionSelection, GaussianRepresentationId, GaussianSharedTableId,
    GaussianStream, GaussianStreamBounds, GaussianStreamPageId, GaussianStreamResourceId,
    GaussianStreamSpanId,
};
use glam::Vec3;

/// Camera values expressed in an MGS source's local coordinate system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythGaussianStreamingView {
    /// Camera position in stream source coordinates.
    pub position: Vec3,
    /// Camera forward direction in stream source coordinates.
    pub forward: Vec3,
    /// Tangent of half the vertical perspective field of view.
    pub tan_half_vertical_fov: f32,
    /// Tangent of half the horizontal perspective field of view.
    pub tan_half_horizontal_fov: f32,
    /// Render-target height used to convert authored geometric error to pixels.
    pub viewport_height: u32,
    /// Uniform source-to-world scale used only for diagnostics and ordering.
    pub uniform_scale: f32,
    /// Orthographic projection scale in pixels per stream-source unit.
    ///
    /// `None` selects the perspective error projection described by the FOV
    /// fields. Orthographic cameras provide this value because projected error
    /// is independent of camera distance.
    pub orthographic_pixels_per_source_unit: Option<f32>,
}

/// Camera selection and scene-budget controls for MGS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythGaussianStreamingPolicy {
    /// Maximum projected geometric error for authored error metrics.
    pub target_error_pixels: f32,
    /// First distance transition when a source provides no geometric error.
    pub fallback_lod_base_distance: f32,
    /// Ratio between successive fallback distance transitions.
    pub fallback_lod_multiplier: f32,
    /// Maximum distance multiplier directly behind the camera.
    pub behind_penalty: f32,
    /// Effective scene splat budget. Zero disables budget coarsening.
    pub splat_budget: u64,
}

impl Default for MythGaussianStreamingPolicy {
    fn default() -> Self {
        Self {
            target_error_pixels: 1.5,
            fallback_lod_base_distance: 5.0,
            fallback_lod_multiplier: 3.0,
            behind_penalty: 1.0,
            splat_budget: 0,
        }
    }
}

/// One adaptive Region decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MythGaussianRegionLodSelection {
    region: GaussianRegionId,
    visible: bool,
    optimal: Option<GaussianRepresentationId>,
    budgeted: Option<GaussianRepresentationId>,
    reference_budgeted: Option<GaussianRepresentationId>,
    world_distance: f32,
    pixels_per_source_unit: f64,
    optimal_error_pixels: Option<f64>,
    budgeted_error_pixels: Option<f64>,
    reference_budgeted_error_pixels: Option<f64>,
    optimal_count: u64,
    budgeted_count: u64,
    reference_budgeted_count: u64,
}

impl MythGaussianRegionLodSelection {
    #[must_use]
    pub const fn region(self) -> GaussianRegionId {
        self.region
    }

    #[must_use]
    pub const fn visible(self) -> bool {
        self.visible
    }

    #[must_use]
    pub const fn optimal(self) -> Option<GaussianRepresentationId> {
        if self.visible { self.optimal } else { None }
    }

    #[must_use]
    pub const fn budgeted(self) -> Option<GaussianRepresentationId> {
        if self.visible { self.budgeted } else { None }
    }

    /// Camera-optimal representation in the post-LOD reference domain,
    /// including Regions rejected by source-level visibility.
    #[must_use]
    pub const fn reference_optimal(self) -> Option<GaussianRepresentationId> {
        self.optimal
    }

    /// Budgeted representation in the post-LOD reference domain, including
    /// Regions rejected by source-level visibility.
    #[must_use]
    pub const fn reference_budgeted(self) -> Option<GaussianRepresentationId> {
        self.reference_budgeted
    }

    #[must_use]
    pub const fn world_distance(self) -> f32 {
        if self.visible {
            self.world_distance
        } else {
            0.0
        }
    }

    /// Camera/FOV-adjusted world-space distance in the complete reference plan.
    #[must_use]
    pub const fn reference_world_distance(self) -> f32 {
        self.world_distance
    }

    /// Camera/FOV-adjusted world-space distance used for budget priority.
    ///
    /// This is retained as a clearer alias for [`Self::world_distance`].
    #[must_use]
    pub const fn priority_distance(self) -> f32 {
        self.world_distance()
    }

    /// Pixels represented by one source-space unit at this Region.
    #[must_use]
    pub const fn pixels_per_source_unit(self) -> f64 {
        if self.visible {
            self.pixels_per_source_unit
        } else {
            0.0
        }
    }

    /// Pixels represented by one source-space unit in the complete reference
    /// plan, including Regions rejected by source-level visibility.
    ///
    /// Runtime presentation uses this value to choose an acceptable cold
    /// progressive tier before that Region has drawable visibility state.
    #[must_use]
    pub const fn reference_pixels_per_source_unit(self) -> f64 {
        self.pixels_per_source_unit
    }

    /// Projected error of the camera-optimal representation, or `None` when
    /// the Region uses distance fallback.
    #[must_use]
    pub const fn optimal_error_pixels(self) -> Option<f64> {
        if self.visible {
            self.optimal_error_pixels
        } else {
            None
        }
    }

    /// Projected error of the camera-optimal representation in the complete
    /// post-LOD reference domain, including source-invisible Regions.
    #[must_use]
    pub const fn reference_optimal_error_pixels(self) -> Option<f64> {
        self.optimal_error_pixels
    }

    /// Projected error after optional scene-budget coarsening, or `None` when
    /// the Region uses distance fallback.
    #[must_use]
    pub const fn budgeted_error_pixels(self) -> Option<f64> {
        if self.visible {
            self.budgeted_error_pixels
        } else {
            None
        }
    }

    /// Projected error after reference-domain scene-budget coarsening.
    #[must_use]
    pub const fn reference_budgeted_error_pixels(self) -> Option<f64> {
        self.reference_budgeted_error_pixels
    }

    #[must_use]
    pub const fn optimal_count(self) -> u64 {
        if self.visible { self.optimal_count } else { 0 }
    }

    #[must_use]
    pub const fn budgeted_count(self) -> u64 {
        if self.visible { self.budgeted_count } else { 0 }
    }

    #[must_use]
    pub const fn reference_optimal_count(self) -> u64 {
        self.optimal_count
    }

    #[must_use]
    pub const fn reference_budgeted_count(self) -> u64 {
        self.reference_budgeted_count
    }
}

/// Immutable result for one MGS instance.
#[derive(Clone, Debug, PartialEq)]
pub struct MythGaussianStreamingPlan {
    selections: Vec<MythGaussianRegionLodSelection>,
    always_resident_splats: u64,
    adaptive_splats: u64,
    scene_splats: u64,
    budget_satisfied: bool,
    reference_adaptive_splats: u64,
    reference_scene_splats: u64,
    reference_budget_satisfied: bool,
}

impl MythGaussianStreamingPlan {
    #[must_use]
    pub fn selections(&self) -> &[MythGaussianRegionLodSelection] {
        &self.selections
    }

    #[must_use]
    pub const fn always_resident_splats(&self) -> u64 {
        self.always_resident_splats
    }

    #[must_use]
    pub const fn adaptive_splats(&self) -> u64 {
        self.adaptive_splats
    }

    #[must_use]
    pub const fn scene_splats(&self) -> u64 {
        self.scene_splats
    }

    #[must_use]
    pub const fn budget_satisfied(&self) -> bool {
        self.budget_satisfied
    }

    /// Adaptive splats after LOD selection but before Region visibility.
    #[must_use]
    pub const fn reference_adaptive_splats(&self) -> u64 {
        self.reference_adaptive_splats
    }

    /// Complete post-LOD scene population before Region visibility.
    #[must_use]
    pub const fn reference_scene_splats(&self) -> u64 {
        self.reference_scene_splats
    }

    #[must_use]
    pub const fn reference_budget_satisfied(&self) -> bool {
        self.reference_budget_satisfied
    }
}

/// Invalid camera/policy input or an inconsistent already-validated graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MythGaussianStreamingPolicyError {
    message: String,
}

impl MythGaussianStreamingPolicyError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for MythGaussianStreamingPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for MythGaussianStreamingPolicyError {}

/// Selects one representation for every adaptive Region.
///
/// `visible_regions` is indexed by dense Region ID. `fixed_scene_splats`
/// accounts for static Gaussian instances outside this stream. Always-resident
/// representations are added by the planner itself. Visibility is retained on
/// each decision for demand filtering, but LOD selection and scene-budget
/// coarsening deliberately operate on the complete post-LOD reference domain.
pub fn plan_myth_gaussian_stream_lods(
    stream: &GaussianStream,
    view: MythGaussianStreamingView,
    visible_regions: &[bool],
    fixed_scene_splats: u64,
    coarsest_only: bool,
    policy: MythGaussianStreamingPolicy,
) -> Result<MythGaussianStreamingPlan, MythGaussianStreamingPolicyError> {
    let forward = validate_inputs(stream, view, visible_regions, policy)?;
    let fov_scale = view.orthographic_pixels_per_source_unit.map_or_else(
        || {
            f64::from(view.tan_half_vertical_fov.min(view.tan_half_horizontal_fov))
                / 0.414_213_562_373_095_03_f64
        },
        |_| 1.0,
    );
    let mut always_resident_splats = 0_u64;
    let mut selections = Vec::new();

    for (region_index, region) in stream.regions().iter().enumerate() {
        match region.selection() {
            GaussianRegionSelection::AlwaysResident { representation } => {
                let count = stream
                    .representation(*representation)
                    .ok_or_else(|| policy_error("always-resident representation is absent"))?
                    .splat_count();
                always_resident_splats = always_resident_splats
                    .checked_add(count)
                    .ok_or_else(|| policy_error("always-resident splat count overflowed u64"))?;
            }
            GaussianRegionSelection::Adaptive { representations } => {
                let region_id = GaussianRegionId::new(region_index as u32);
                let visible = visible_regions[region_index];
                // Region bounds are the stable authored domain for LOD error
                // and fallback-distance thresholds. Representation bounds may
                // be non-nested and are therefore reserved for visibility and
                // demand culling rather than changing level choice semantics.
                let (screen_distance, adjusted_distance, world_distance) = region_distances(
                    region.bounds(),
                    view,
                    forward,
                    fov_scale,
                    policy.behind_penalty,
                )?;
                let selected_slot = if coarsest_only {
                    representations.len() - 1
                } else {
                    optimal_representation_slot(
                        stream,
                        representations,
                        screen_distance,
                        adjusted_distance,
                        view,
                        policy,
                    )?
                };
                let representation = representations[selected_slot];
                let descriptor = stream
                    .representation(representation)
                    .ok_or_else(|| policy_error("adaptive representation is absent"))?;
                let count = descriptor.splat_count();
                let pixels_per_source_unit =
                    projection_pixels_per_source_unit(screen_distance, view);
                let projected_error = descriptor
                    .geometric_error()
                    .map(|error| f64::from(error) * pixels_per_source_unit);
                selections.push(MythGaussianRegionLodSelection {
                    region: region_id,
                    visible,
                    optimal: Some(representation),
                    budgeted: Some(representation),
                    reference_budgeted: Some(representation),
                    world_distance,
                    pixels_per_source_unit,
                    optimal_error_pixels: projected_error,
                    budgeted_error_pixels: projected_error,
                    reference_budgeted_error_pixels: projected_error,
                    optimal_count: count,
                    budgeted_count: count,
                    reference_budgeted_count: count,
                });
            }
        }
    }

    let fixed = fixed_scene_splats
        .checked_add(always_resident_splats)
        .ok_or_else(|| policy_error("fixed scene splat count overflowed u64"))?;
    let mut adaptive_splats = sum_budgeted(&selections, true)?;
    let mut reference_adaptive_splats = sum_budgeted(&selections, false)?;
    if policy.splat_budget > 0 {
        let mut reference_selections = selections.clone();
        let adaptive_budget = policy.splat_budget.saturating_sub(fixed);
        adaptive_splats = coarsen_to_budget(
            stream,
            &mut selections,
            adaptive_splats,
            adaptive_budget,
            true,
        )?;
        reference_adaptive_splats = coarsen_to_budget(
            stream,
            &mut reference_selections,
            reference_adaptive_splats,
            adaptive_budget,
            false,
        )?;
        for (selection, reference) in selections.iter_mut().zip(reference_selections) {
            selection.reference_budgeted = reference.budgeted;
            selection.reference_budgeted_count = reference.budgeted_count;
            selection.reference_budgeted_error_pixels = reference.budgeted_error_pixels;
        }
    }
    let scene_splats = fixed
        .checked_add(adaptive_splats)
        .ok_or_else(|| policy_error("planned scene splat count overflowed u64"))?;
    let budget_satisfied = policy.splat_budget == 0 || scene_splats <= policy.splat_budget;
    let reference_scene_splats = fixed
        .checked_add(reference_adaptive_splats)
        .ok_or_else(|| policy_error("reference scene splat count overflowed u64"))?;
    let reference_budget_satisfied =
        policy.splat_budget == 0 || reference_scene_splats <= policy.splat_budget;
    Ok(MythGaussianStreamingPlan {
        selections,
        always_resident_splats,
        adaptive_splats,
        scene_splats,
        budget_satisfied,
        reference_adaptive_splats,
        reference_scene_splats,
        reference_budget_satisfied,
    })
}

fn validate_inputs(
    stream: &GaussianStream,
    view: MythGaussianStreamingView,
    visible_regions: &[bool],
    policy: MythGaussianStreamingPolicy,
) -> Result<[f64; 3], MythGaussianStreamingPolicyError> {
    if visible_regions.len() != stream.regions().len() {
        return Err(policy_error(format!(
            "visible Region mask has {} entries; expected {}",
            visible_regions.len(),
            stream.regions().len()
        )));
    }
    if !view.position.is_finite() || !view.forward.is_finite() {
        return Err(policy_error(
            "MGS camera position and forward must be finite",
        ));
    }
    if !view.tan_half_vertical_fov.is_finite()
        || view.tan_half_vertical_fov <= 0.0
        || !view.tan_half_horizontal_fov.is_finite()
        || view.tan_half_horizontal_fov <= 0.0
    {
        return Err(policy_error(
            "MGS camera half-FOV tangents must be finite and positive",
        ));
    }
    if view.viewport_height == 0 {
        return Err(policy_error("MGS viewport height must be non-zero"));
    }
    if !view.uniform_scale.is_finite() || view.uniform_scale <= 0.0 {
        return Err(policy_error(
            "MGS source-to-world uniform scale must be finite and positive",
        ));
    }
    if view
        .orthographic_pixels_per_source_unit
        .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
    {
        return Err(policy_error(
            "MGS orthographic projection scale must be finite and positive",
        ));
    }
    if !policy.target_error_pixels.is_finite() || policy.target_error_pixels <= 0.0 {
        return Err(policy_error("MGS target error must be finite and positive"));
    }
    if !policy.fallback_lod_base_distance.is_finite() || policy.fallback_lod_base_distance <= 0.0 {
        return Err(policy_error(
            "MGS fallback LOD base distance must be finite and positive",
        ));
    }
    if !policy.fallback_lod_multiplier.is_finite() || policy.fallback_lod_multiplier < 1.2 {
        return Err(policy_error(
            "MGS fallback LOD multiplier must be finite and at least 1.2",
        ));
    }
    if !policy.behind_penalty.is_finite() || policy.behind_penalty < 1.0 {
        return Err(policy_error(
            "MGS behind penalty must be finite and at least one",
        ));
    }
    let forward = view.forward.as_dvec3();
    let length = forward.length();
    if !length.is_finite() || length <= f64::EPSILON {
        return Err(policy_error("MGS camera forward must be non-zero"));
    }
    Ok((forward / length).to_array())
}

fn region_distances(
    bounds: GaussianStreamBounds,
    view: MythGaussianStreamingView,
    forward: [f64; 3],
    fov_scale: f64,
    behind_penalty: f32,
) -> Result<(f64, f64, f32), MythGaussianStreamingPolicyError> {
    let minimum = bounds.min();
    let maximum = bounds.max();
    let position = view.position.as_dvec3().to_array();
    let mut delta = [0.0_f64; 3];
    for axis in 0..3 {
        let closest = position[axis].clamp(f64::from(minimum[axis]), f64::from(maximum[axis]));
        delta[axis] = closest - position[axis];
    }
    let actual_distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let mut penalized = actual_distance;
    if behind_penalty > 1.0 && actual_distance > 0.01 {
        let direction_dot = (forward[0] * delta[0] + forward[1] * delta[1] + forward[2] * delta[2])
            / actual_distance;
        if direction_dot < 0.0 {
            penalized *= 1.0 + (-direction_dot) * (f64::from(behind_penalty) - 1.0);
        }
    }
    let adjusted = penalized * fov_scale;
    let world_distance = adjusted * f64::from(view.uniform_scale);
    if !world_distance.is_finite() || world_distance > f64::from(f32::MAX) {
        return Err(policy_error(
            "MGS Region world distance is not representable as f32",
        ));
    }
    Ok((penalized, adjusted, world_distance as f32))
}

fn optimal_representation_slot(
    stream: &GaussianStream,
    representations: &[GaussianRepresentationId],
    screen_distance: f64,
    adjusted_distance: f64,
    view: MythGaussianStreamingView,
    policy: MythGaussianStreamingPolicy,
) -> Result<usize, MythGaussianStreamingPolicyError> {
    let has_authored_error = stream
        .representation(representations[0])
        .ok_or_else(|| policy_error("adaptive representation is absent"))?
        .geometric_error()
        .is_some();
    if has_authored_error {
        let pixels_per_source_unit = projection_pixels_per_source_unit(screen_distance, view);
        let mut selected = 0;
        for (slot, id) in representations.iter().copied().enumerate().skip(1) {
            let error = f64::from(
                stream
                    .representation(id)
                    .ok_or_else(|| policy_error("adaptive representation is absent"))?
                    .geometric_error()
                    .ok_or_else(|| {
                        policy_error("adaptive Region mixes authored and unknown geometric errors")
                    })?,
            );
            if error * pixels_per_source_unit > f64::from(policy.target_error_pixels) {
                break;
            }
            selected = slot;
        }
        return Ok(selected);
    }

    let base_distance = f64::from(policy.fallback_lod_base_distance);
    let multiplier = f64::from(policy.fallback_lod_multiplier);
    let mut nearest_finer = 0;
    // Resolve the distance band against authored level numbers, not dense
    // descriptor slots: exact level, then nearest coarser, then nearest finer.
    // `powf` keeps this bounded even for hostile, very sparse u32 levels.
    for (slot, id) in representations.iter().copied().enumerate() {
        let level = stream
            .representation(id)
            .ok_or_else(|| policy_error("adaptive representation is absent"))?
            .level();
        let upper_distance = base_distance * multiplier.powf(f64::from(level));
        if !upper_distance.is_finite() || adjusted_distance < upper_distance {
            return Ok(slot);
        }
        nearest_finer = slot;
    }
    Ok(nearest_finer)
}

fn projection_pixels_per_source_unit(screen_distance: f64, view: MythGaussianStreamingView) -> f64 {
    view.orthographic_pixels_per_source_unit.map_or_else(
        || {
            let distance = screen_distance.max(1.0e-6);
            f64::from(view.viewport_height)
                / (2.0 * f64::from(view.tan_half_vertical_fov) * distance)
        },
        f64::from,
    )
}

fn sum_budgeted(
    selections: &[MythGaussianRegionLodSelection],
    visible_only: bool,
) -> Result<u64, MythGaussianStreamingPolicyError> {
    selections.iter().try_fold(0_u64, |total, selection| {
        if visible_only && !selection.visible {
            return Ok(total);
        }
        total
            .checked_add(selection.budgeted_count)
            .ok_or_else(|| policy_error("adaptive splat count overflowed u64"))
    })
}

fn coarsen_to_budget(
    stream: &GaussianStream,
    selections: &mut [MythGaussianRegionLodSelection],
    mut current: u64,
    budget: u64,
    visible_only: bool,
) -> Result<u64, MythGaussianStreamingPolicyError> {
    let mut far_first = selections
        .iter()
        .enumerate()
        .filter(|(_, selection)| !visible_only || selection.visible)
        .map(|(selection_index, selection)| {
            let region = stream
                .region(selection.region)
                .ok_or_else(|| policy_error("selected MGS Region is absent"))?;
            let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
                return Err(policy_error(
                    "MGS planner selected an always-resident Region",
                ));
            };
            let current_id = selection
                .budgeted
                .ok_or_else(|| policy_error("adaptive MGS Region has no representation"))?;
            let current_slot = representations
                .iter()
                .position(|id| *id == current_id)
                .ok_or_else(|| policy_error("selected representation does not belong to Region"))?;
            Ok((selection_index, current_slot))
        })
        .collect::<Result<Vec<_>, MythGaussianStreamingPolicyError>>()?;
    far_first.sort_unstable_by(|(left, _), (right, _)| {
        selections[*right]
            .world_distance
            .total_cmp(&selections[*left].world_distance)
            .then_with(|| left.cmp(right))
    });
    while current > budget && !far_first.is_empty() {
        let mut next_round = Vec::with_capacity(far_first.len());
        for (selection_index, current_slot) in far_first {
            let selection = &mut selections[selection_index];
            let region = stream
                .region(selection.region)
                .ok_or_else(|| policy_error("selected MGS Region is absent"))?;
            let GaussianRegionSelection::Adaptive { representations } = region.selection() else {
                return Err(policy_error(
                    "MGS planner selected an always-resident Region",
                ));
            };
            let mut next = None;
            for (slot, id) in representations
                .iter()
                .copied()
                .enumerate()
                .skip(current_slot + 1)
            {
                let representation = stream
                    .representation(id)
                    .ok_or_else(|| policy_error("coarser MGS representation is absent"))?;
                if representation.splat_count() < selection.budgeted_count {
                    next = Some((slot, id, representation.splat_count()));
                    break;
                }
            }
            let Some((next_slot, next_id, next_count)) = next else {
                continue;
            };
            current = current
                .checked_sub(selection.budgeted_count)
                .and_then(|value| value.checked_add(next_count))
                .ok_or_else(|| policy_error("MGS budget replacement overflowed u64"))?;
            selection.budgeted = Some(next_id);
            selection.budgeted_count = next_count;
            selection.budgeted_error_pixels = stream
                .representation(next_id)
                .ok_or_else(|| policy_error("coarser MGS representation is absent"))?
                .geometric_error()
                .map(|error| f64::from(error) * selection.pixels_per_source_unit);
            if next_slot + 1 < representations.len() {
                next_round.push((selection_index, next_slot));
            }
            if current <= budget {
                break;
            }
        }
        far_first = next_round;
    }
    Ok(current)
}

fn policy_error(message: impl Into<String>) -> MythGaussianStreamingPolicyError {
    MythGaussianStreamingPolicyError::new(message)
}

/// Canonical physical dependency closure for a set of logical representations.
///
/// The closure unions overlapping logical ranges inside each physical Page and
/// lists every selected Span, Page, shared table, and immutable resource
/// required to decode the selection. IDs are sorted by their dense index so
/// callers can hash or report the result deterministically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamSelectionClosure {
    representations: Vec<GaussianRepresentationId>,
    spans: Vec<GaussianStreamSpanId>,
    pages: Vec<GaussianStreamPageId>,
    shared_tables: Vec<GaussianSharedTableId>,
    resources: Vec<GaussianStreamResourceId>,
    logical_splats: u64,
    physical_page_splats: u64,
}

impl GaussianStreamSelectionClosure {
    #[must_use]
    pub fn representations(&self) -> &[GaussianRepresentationId] {
        &self.representations
    }

    #[must_use]
    pub fn spans(&self) -> &[GaussianStreamSpanId] {
        &self.spans
    }

    #[must_use]
    pub fn pages(&self) -> &[GaussianStreamPageId] {
        &self.pages
    }

    #[must_use]
    pub fn shared_tables(&self) -> &[GaussianSharedTableId] {
        &self.shared_tables
    }

    #[must_use]
    pub fn resources(&self) -> &[GaussianStreamResourceId] {
        &self.resources
    }

    #[must_use]
    pub const fn logical_splats(&self) -> u64 {
        self.logical_splats
    }

    #[must_use]
    pub const fn physical_page_splats(&self) -> u64 {
        self.physical_page_splats
    }
}

/// Invalid representation selection or inconsistent physical dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamSelectionError {
    message: String,
}

impl GaussianStreamSelectionError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GaussianStreamSelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for GaussianStreamSelectionError {}

/// Resolves the exact physical dependency closure of `representations`.
pub fn resolve_gaussian_stream_selection(
    stream: &GaussianStream,
    representations: impl IntoIterator<Item = GaussianRepresentationId>,
) -> Result<GaussianStreamSelectionClosure, GaussianStreamSelectionError> {
    let mut representations = representations.into_iter().collect::<Vec<_>>();
    representations.sort_unstable();
    representations.dedup();

    let mut selected_spans = BTreeSet::new();
    let mut selected_by_page = BTreeMap::<GaussianStreamPageId, Vec<(u32, u32)>>::new();
    for representation_id in &representations {
        let representation = stream.representation(*representation_id).ok_or_else(|| {
            selection_error(format!(
                "representation {} is absent",
                representation_id.index()
            ))
        })?;
        for span_id in representation.spans() {
            if !selected_spans.insert(*span_id) {
                continue;
            }
            let span = stream
                .span(*span_id)
                .ok_or_else(|| selection_error(format!("span {} is absent", span_id.index())))?;
            let end = span
                .first_splat()
                .checked_add(span.splat_count())
                .ok_or_else(|| {
                    selection_error(format!("span {} range overflows u32", span_id.index()))
                })?;
            selected_by_page
                .entry(span.page())
                .or_default()
                .push((span.first_splat(), end));
        }
    }

    let mut logical_splats = 0_u64;
    for selected in selected_by_page.values_mut() {
        selected.sort_unstable();
        let mut union = None::<(u32, u32)>;
        for &(first, end) in selected.iter() {
            match union {
                Some((union_first, union_end)) if first <= union_end => {
                    union = Some((union_first, union_end.max(end)));
                }
                Some((union_first, union_end)) => {
                    logical_splats = logical_splats
                        .checked_add(u64::from(union_end - union_first))
                        .ok_or_else(|| {
                            selection_error("selected logical splat count overflowed u64")
                        })?;
                    union = Some((first, end));
                }
                None => union = Some((first, end)),
            }
        }
        if let Some((first, end)) = union {
            logical_splats = logical_splats
                .checked_add(u64::from(end - first))
                .ok_or_else(|| selection_error("selected logical splat count overflowed u64"))?;
        }
    }

    let pages = selected_by_page.keys().copied().collect::<Vec<_>>();
    let mut shared_tables = BTreeSet::new();
    let mut resources = BTreeSet::new();
    let mut physical_page_splats = 0_u64;
    for page_id in &pages {
        let page = stream
            .page(*page_id)
            .ok_or_else(|| selection_error(format!("page {} is absent", page_id.index())))?;
        physical_page_splats = physical_page_splats
            .checked_add(u64::from(page.splat_count()))
            .ok_or_else(|| selection_error("selected physical Page splat count overflowed u64"))?;
        resources.insert(page.geometry());
        if let Some(resource) = page.sh_indices() {
            resources.insert(resource);
        }
        shared_tables.insert(page.shared_table());
    }
    for table_id in &shared_tables {
        let table = stream.shared_table(*table_id).ok_or_else(|| {
            selection_error(format!("shared table {} is absent", table_id.index()))
        })?;
        resources.insert(table.coefficients());
    }

    Ok(GaussianStreamSelectionClosure {
        representations,
        spans: selected_spans.into_iter().collect(),
        pages,
        shared_tables: shared_tables.into_iter().collect(),
        resources: resources.into_iter().collect(),
        logical_splats,
        physical_page_splats,
    })
}

fn selection_error(message: impl Into<String>) -> GaussianStreamSelectionError {
    GaussianStreamSelectionError::new(message)
}

#[cfg(test)]
mod tests {
    use crate::stream::{
        GaussianRegion, GaussianRepresentation, GaussianSharedTable, GaussianSharedTableId,
        GaussianSpatialIndex, GaussianSpatialNode, GaussianSpatialNodeId,
        GaussianStreamAppearanceEncoding, GaussianStreamPage, GaussianStreamPageId,
        GaussianStreamProfile, GaussianStreamResource, GaussianStreamResourceId,
        GaussianStreamSpan, GaussianStreamSpanId,
    };

    use super::*;

    fn digest(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn two_level_stream(coarse_error: Option<f32>) -> GaussianStream {
        let bounds = GaussianStreamBounds::new([-1.0; 3], [1.0; 3]).unwrap();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("fine.geometry", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("fine.sh", 32, digest('b')).unwrap(),
            GaussianStreamResource::new("coarse.geometry", 48, digest('c')).unwrap(),
            GaussianStreamResource::new("coarse.sh", 16, digest('d')).unwrap(),
        ];
        let tables = vec![
            GaussianSharedTable::myth_sh_f16_v1(4, GaussianStreamResourceId::new(1)),
            GaussianSharedTable::myth_sh_f16_v1(2, GaussianStreamResourceId::new(3)),
        ];
        let pages = vec![
            GaussianStreamPage::myth_packed_v1_direct(
                4,
                GaussianStreamResourceId::new(0),
                GaussianSharedTableId::new(0),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                2,
                GaussianStreamResourceId::new(2),
                GaussianSharedTableId::new(1),
                0,
            ),
        ];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4),
            GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 2),
        ];
        let representations = vec![
            GaussianRepresentation::new(
                0,
                coarse_error.map(|_| 0.0),
                bounds,
                4,
                vec![GaussianStreamSpanId::new(0)],
            ),
            GaussianRepresentation::new(
                1,
                coarse_error,
                bounds,
                2,
                vec![GaussianStreamSpanId::new(1)],
            ),
        ];
        let regions = vec![GaussianRegion::adaptive(
            bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
            ],
        )];
        GaussianStream::new(
            profile,
            bounds,
            resources,
            tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    bounds,
                    vec![GaussianRegionId::new(0)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap()
    }

    fn sparse_source_authored_error_stream() -> GaussianStream {
        let bounds = GaussianStreamBounds::new([-1.0; 3], [1.0; 3]).unwrap();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("sparse-source.geometry", 96, digest('e')).unwrap(),
            GaussianStreamResource::new("sparse-source.sh", 32, digest('f')).unwrap(),
        ];
        let tables = vec![GaussianSharedTable::myth_sh_f16_v1(
            4,
            GaussianStreamResourceId::new(1),
        )];
        let pages = vec![GaussianStreamPage::myth_packed_v1_direct(
            4,
            GaussianStreamResourceId::new(0),
            GaussianSharedTableId::new(0),
            0,
        )];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4),
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 3),
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 2),
        ];
        // Preserve the monotonic geometric errors authored for sparse source
        // levels 0, 2, and 4 while assigning dense MGS wire levels 0, 1, and 2.
        let representations = vec![
            GaussianRepresentation::new(
                0,
                Some(0.0),
                bounds,
                4,
                vec![GaussianStreamSpanId::new(0)],
            ),
            GaussianRepresentation::new(
                1,
                Some(0.02),
                bounds,
                3,
                vec![GaussianStreamSpanId::new(1)],
            ),
            GaussianRepresentation::new(
                2,
                Some(0.08),
                bounds,
                2,
                vec![GaussianStreamSpanId::new(2)],
            ),
        ];
        let regions = vec![GaussianRegion::adaptive(
            bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
                GaussianRepresentationId::new(2),
            ],
        )];
        GaussianStream::new(
            profile,
            bounds,
            resources,
            tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    bounds,
                    vec![GaussianRegionId::new(0)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap()
    }

    fn authored_level_hole_stream() -> GaussianStream {
        let bounds = GaussianStreamBounds::new([-1.0; 3], [1.0; 3]).unwrap();
        let profile = GaussianStreamProfile::new(
            0,
            [1, 2, 3],
            false,
            0.3,
            GaussianStreamAppearanceEncoding::Gamma22,
        )
        .unwrap();
        let resources = vec![
            GaussianStreamResource::new("level-0.geometry", 96, digest('a')).unwrap(),
            GaussianStreamResource::new("level-0.sh", 32, digest('b')).unwrap(),
            GaussianStreamResource::new("level-2.geometry", 120, digest('c')).unwrap(),
            GaussianStreamResource::new("level-2.sh", 40, digest('d')).unwrap(),
            GaussianStreamResource::new("level-4.geometry", 48, digest('e')).unwrap(),
            GaussianStreamResource::new("level-4.sh", 16, digest('f')).unwrap(),
        ];
        let tables = vec![
            GaussianSharedTable::myth_sh_f16_v1(4, GaussianStreamResourceId::new(1)),
            GaussianSharedTable::myth_sh_f16_v1(5, GaussianStreamResourceId::new(3)),
            GaussianSharedTable::myth_sh_f16_v1(2, GaussianStreamResourceId::new(5)),
        ];
        let pages = vec![
            GaussianStreamPage::myth_packed_v1_direct(
                4,
                GaussianStreamResourceId::new(0),
                GaussianSharedTableId::new(0),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                5,
                GaussianStreamResourceId::new(2),
                GaussianSharedTableId::new(1),
                0,
            ),
            GaussianStreamPage::myth_packed_v1_direct(
                2,
                GaussianStreamResourceId::new(4),
                GaussianSharedTableId::new(2),
                0,
            ),
        ];
        let spans = vec![
            GaussianStreamSpan::new(GaussianStreamPageId::new(0), 0, 4),
            GaussianStreamSpan::new(GaussianStreamPageId::new(1), 0, 5),
            GaussianStreamSpan::new(GaussianStreamPageId::new(2), 0, 2),
        ];
        let representations = vec![
            GaussianRepresentation::new(0, None, bounds, 4, vec![GaussianStreamSpanId::new(0)]),
            GaussianRepresentation::new(2, None, bounds, 5, vec![GaussianStreamSpanId::new(1)]),
            GaussianRepresentation::new(4, None, bounds, 2, vec![GaussianStreamSpanId::new(2)]),
        ];
        let regions = vec![GaussianRegion::adaptive(
            bounds,
            vec![
                GaussianRepresentationId::new(0),
                GaussianRepresentationId::new(1),
                GaussianRepresentationId::new(2),
            ],
        )];
        GaussianStream::new(
            profile,
            bounds,
            resources,
            tables,
            pages,
            spans,
            representations,
            regions,
            GaussianSpatialIndex::new(
                GaussianSpatialNodeId::new(0),
                vec![GaussianSpatialNode::new(
                    bounds,
                    vec![GaussianRegionId::new(0)],
                    Vec::new(),
                )],
            ),
        )
        .unwrap()
    }

    fn view(z: f32) -> MythGaussianStreamingView {
        MythGaussianStreamingView {
            position: Vec3::new(0.0, 0.0, z),
            forward: -Vec3::Z,
            tan_half_vertical_fov: 0.414_213_57,
            tan_half_horizontal_fov: 0.414_213_57,
            viewport_height: 1080,
            uniform_scale: 1.0,
            orthographic_pixels_per_source_unit: None,
        }
    }

    #[test]
    fn authored_error_and_fallback_distance_select_whole_representations() {
        let authored = two_level_stream(Some(1.0));
        let near = plan_myth_gaussian_stream_lods(
            &authored,
            view(10.0),
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            near.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(0))
        );
        assert_eq!(near.selections()[0].budgeted_error_pixels(), Some(0.0));
        let far = plan_myth_gaussian_stream_lods(
            &authored,
            view(1000.0),
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            far.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(1))
        );
        assert!(far.selections()[0].budgeted_error_pixels().is_some());

        let fallback = two_level_stream(None);
        let fallback_far = plan_myth_gaussian_stream_lods(
            &fallback,
            view(10.0),
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            fallback_far.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(1))
        );
        assert_eq!(fallback_far.selections()[0].budgeted_error_pixels(), None);
    }

    #[test]
    fn sparse_source_authored_errors_select_dense_wire_levels_by_error() {
        let stream = sparse_source_authored_error_stream();
        let selected = |pixels_per_source_unit| {
            let mut orthographic = view(10.0);
            orthographic.orthographic_pixels_per_source_unit = Some(pixels_per_source_unit);
            let plan = plan_myth_gaussian_stream_lods(
                &stream,
                orthographic,
                &[true],
                0,
                false,
                MythGaussianStreamingPolicy::default(),
            )
            .unwrap();
            plan.selections()[0].optimal()
        };

        assert_eq!(selected(100.0), Some(GaussianRepresentationId::new(0)));
        assert_eq!(selected(50.0), Some(GaussianRepresentationId::new(1)));
        assert_eq!(selected(10.0), Some(GaussianRepresentationId::new(2)));
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "Zero is the exact inside-region or inactive-view distance sentinel"
    )]
    fn lod_distance_stays_in_the_region_domain_when_representation_bounds_are_tighter() {
        let mut current = two_level_stream(None);
        let broad = GaussianStreamBounds::new([-1.0, -1.0, -1.0], [1.0, 1.0, 10.0]).unwrap();
        current.bounds = broad;
        current.regions[0].bounds = broad;
        current.spatial_index.nodes[0].bounds = broad;
        current.validate().unwrap();

        let plan = plan_myth_gaussian_stream_lods(
            &current,
            view(10.0),
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            plan.selections()[0].reference_optimal(),
            Some(GaussianRepresentationId::new(0))
        );
        assert_eq!(plan.selections()[0].reference_world_distance(), 0.0);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "Zero is the exact inside-region or inactive-view distance sentinel"
    )]
    fn invisible_regions_keep_active_getters_empty_but_form_a_reference_plan() {
        let stream = two_level_stream(Some(1.0));
        let plan = plan_myth_gaussian_stream_lods(
            &stream,
            view(10.0),
            &[false],
            0,
            false,
            MythGaussianStreamingPolicy {
                splat_budget: 2,
                ..MythGaussianStreamingPolicy::default()
            },
        )
        .unwrap();
        let selection = plan.selections()[0];

        assert!(!selection.visible());
        assert_eq!(selection.optimal(), None);
        assert_eq!(selection.budgeted(), None);
        assert_eq!(selection.optimal_count(), 0);
        assert_eq!(selection.budgeted_count(), 0);
        assert_eq!(selection.world_distance(), 0.0);
        assert_eq!(selection.optimal_error_pixels(), None);
        assert_eq!(selection.budgeted_error_pixels(), None);
        assert_eq!(plan.adaptive_splats(), 0);
        assert_eq!(plan.scene_splats(), 0);
        assert!(plan.budget_satisfied());

        assert_eq!(
            selection.reference_optimal(),
            Some(GaussianRepresentationId::new(0))
        );
        assert_eq!(
            selection.reference_budgeted(),
            Some(GaussianRepresentationId::new(1))
        );
        assert_eq!(selection.reference_optimal_count(), 4);
        assert_eq!(selection.reference_budgeted_count(), 2);
        assert!(selection.reference_world_distance() > 0.0);
        assert!(selection.reference_pixels_per_source_unit() > 0.0);
        assert_eq!(selection.reference_optimal_error_pixels(), Some(0.0));
        assert!(selection.reference_budgeted_error_pixels().is_some());
        assert_eq!(plan.reference_adaptive_splats(), 2);
        assert_eq!(plan.reference_scene_splats(), 2);
        assert!(plan.reference_budget_satisfied());
    }

    #[test]
    fn zero_budget_fast_path_matches_a_non_binding_budget() {
        for stream in [two_level_stream(None), two_level_stream(Some(1.0))] {
            for visible in [false, true] {
                for coarsest_only in [false, true] {
                    let zero_budget = plan_myth_gaussian_stream_lods(
                        &stream,
                        view(10.0),
                        &[visible],
                        3,
                        coarsest_only,
                        MythGaussianStreamingPolicy::default(),
                    )
                    .unwrap();
                    let non_binding_budget = plan_myth_gaussian_stream_lods(
                        &stream,
                        view(10.0),
                        &[visible],
                        3,
                        coarsest_only,
                        MythGaussianStreamingPolicy {
                            splat_budget: u64::MAX,
                            ..MythGaussianStreamingPolicy::default()
                        },
                    )
                    .unwrap();

                    assert_eq!(zero_budget, non_binding_budget);
                }
            }
        }
    }

    #[test]
    fn scene_budget_coarsens_without_splitting_a_representation() {
        let stream = two_level_stream(Some(1.0));
        let plan = plan_myth_gaussian_stream_lods(
            &stream,
            view(10.0),
            &[true],
            3,
            false,
            MythGaussianStreamingPolicy {
                splat_budget: 5,
                ..MythGaussianStreamingPolicy::default()
            },
        )
        .unwrap();
        assert_eq!(plan.adaptive_splats(), 2);
        assert_eq!(plan.scene_splats(), 5);
        assert!(plan.budget_satisfied());
        assert_eq!(
            plan.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(1))
        );
        let closure = resolve_gaussian_stream_selection(
            &stream,
            plan.selections()
                .iter()
                .filter_map(|selection| selection.budgeted()),
        )
        .unwrap();
        assert_eq!(
            closure.representations(),
            &[GaussianRepresentationId::new(1)]
        );
        assert_eq!(closure.spans(), &[GaussianStreamSpanId::new(1)]);
        assert_eq!(closure.pages(), &[GaussianStreamPageId::new(1)]);
        assert_eq!(closure.shared_tables(), &[GaussianSharedTableId::new(1)]);
        assert_eq!(
            closure.resources(),
            &[
                GaussianStreamResourceId::new(2),
                GaussianStreamResourceId::new(3)
            ]
        );
        assert_eq!(closure.logical_splats(), 2);
        assert_eq!(closure.physical_page_splats(), 2);
    }

    #[test]
    fn authored_level_holes_drive_fallback_and_budget_only_takes_reductions() {
        let stream = authored_level_hole_stream();
        let policy = MythGaussianStreamingPolicy::default();
        let selected = |z| {
            plan_myth_gaussian_stream_lods(&stream, view(z), &[true], 0, false, policy)
                .unwrap()
                .selections()[0]
                .budgeted()
        };

        assert_eq!(selected(2.0), Some(GaussianRepresentationId::new(0)));
        assert_eq!(
            selected(7.0),
            Some(GaussianRepresentationId::new(1)),
            "missing level 1 resolves to the next coarser authored level"
        );
        assert_eq!(
            selected(20.0),
            Some(GaussianRepresentationId::new(1)),
            "an exact authored level remains selected"
        );
        assert_eq!(
            selected(500.0),
            Some(GaussianRepresentationId::new(2)),
            "a request beyond the available series resolves to its nearest finer level"
        );

        let budgeted = plan_myth_gaussian_stream_lods(&stream, view(2.0), &[true], 0, false, {
            MythGaussianStreamingPolicy {
                splat_budget: 3,
                ..policy
            }
        })
        .unwrap();
        assert_eq!(budgeted.adaptive_splats(), 2);
        assert_eq!(
            budgeted.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(2)),
            "budget coarsening must skip level 2 because its local count grows"
        );
    }

    #[test]
    fn orthographic_authored_error_is_independent_of_camera_distance() {
        let stream = two_level_stream(Some(0.01));
        let mut near_view = view(10.0);
        near_view.orthographic_pixels_per_source_unit = Some(100.0);
        let mut far_view = view(1000.0);
        far_view.orthographic_pixels_per_source_unit = Some(100.0);

        let near = plan_myth_gaussian_stream_lods(
            &stream,
            near_view,
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();
        let far = plan_myth_gaussian_stream_lods(
            &stream,
            far_view,
            &[true],
            0,
            false,
            MythGaussianStreamingPolicy::default(),
        )
        .unwrap();

        assert_eq!(
            near.selections()[0].budgeted(),
            far.selections()[0].budgeted()
        );
        assert_eq!(
            near.selections()[0].budgeted(),
            Some(GaussianRepresentationId::new(1))
        );
    }
}
