//! Pure-CPU Streamed SOG LOD and scene-budget planning.
//!
//! The policy mirrors PlayCanvas's geometric distance bands, 45-degree FOV
//! compensation, angular behind-camera penalty, and whole-level budget moves.
//! It deliberately owns no I/O, cache, residency, or renderer state.
//!
//! This is the discrete selection layer, not the complete PlayCanvas world
//! policy. In particular, the renderer's row-padding estimate and stateful
//! adaptive `budgetScale` remain caller concerns. The approximately 15% work
//! buffer headroom is allocator capacity, not an LOD selection allowance, and
//! is intentionally absent here. Callers can supply pre-adjusted distance
//! parameters or an effective scene budget when integrating those policies.

use std::error::Error;
use std::fmt;

use glam::Vec3;
use myth_assets::loaders::streamed_sog::{
    StreamedSogLeaf, StreamedSogLeafId, StreamedSogManifest, StreamedSogRange,
};

/// PlayCanvas's default distance for the first LOD transition.
pub const DEFAULT_STREAMED_SOG_LOD_BASE_DISTANCE: f32 = 5.0;

/// PlayCanvas's default geometric ratio between LOD transition distances.
pub const DEFAULT_STREAMED_SOG_LOD_MULTIPLIER: f32 = 3.0;

/// PlayCanvas's default behind-camera multiplier. One disables the penalty.
pub const DEFAULT_STREAMED_SOG_BEHIND_PENALTY: f32 = 1.0;

/// `tan(22.5°)`, the reference half-angle for a 45-degree field of view.
pub const STREAMED_SOG_REFERENCE_TAN_HALF_FOV: f32 = 0.414_213_57;

/// Camera values expressed in the Streamed SOG asset's original local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamingView {
    /// Camera position in SOG-local coordinates.
    pub position: Vec3,
    /// Camera forward direction in SOG-local coordinates. It is normalized by the planner.
    pub forward: Vec3,
    /// Tangent of half the vertical perspective field of view.
    pub tan_half_vertical_fov: f32,
    /// Tangent of half the horizontal perspective field of view.
    pub tan_half_horizontal_fov: f32,
    /// Uniform instance scale used to report world-space distance.
    pub uniform_scale: f32,
}

/// Distance and global-budget controls for Streamed SOG selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamingPolicy {
    /// Distance of the LOD0-to-LOD1 transition in SOG-local units.
    pub lod_base_distance: f32,
    /// Ratio between successive transition distances. Must be at least 1.2.
    pub lod_multiplier: f32,
    /// Maximum distance multiplier directly behind the camera. One disables it.
    pub behind_penalty: f32,
    /// Effective logical scene splat budget. Zero disables budget adjustment.
    ///
    /// This excludes allocator headroom. The planner subtracts the separately
    /// supplied static occupancy, but does not estimate renderer row padding.
    pub splat_budget: u64,
}

impl Default for GaussianStreamingPolicy {
    fn default() -> Self {
        Self {
            lod_base_distance: DEFAULT_STREAMED_SOG_LOD_BASE_DISTANCE,
            lod_multiplier: DEFAULT_STREAMED_SOG_LOD_MULTIPLIER,
            behind_penalty: DEFAULT_STREAMED_SOG_BEHIND_PENALTY,
            splat_budget: 0,
        }
    }
}

/// LOD decision for one flattened manifest leaf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamingLeafSelection {
    /// Manifest-local leaf identity.
    pub leaf: StreamedSogLeafId,
    /// Whether the caller marked this leaf visible for this planning pass.
    pub visible: bool,
    /// Best available LOD selected by distance, after resolving a missing level.
    pub optimal_lod: Option<u32>,
    /// LOD after applying the scene-wide splat budget.
    pub budgeted_lod: Option<u32>,
    /// FOV/behind-adjusted distance converted by the instance uniform scale.
    pub world_distance: f32,
    /// Splat count at `optimal_lod`, or zero when invisible.
    pub optimal_count: u64,
    /// Splat count at `budgeted_lod`, or zero when invisible.
    pub budgeted_count: u64,
}

/// Complete immutable result of one CPU planning pass.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianStreamingPlan {
    selections: Vec<GaussianStreamingLeafSelection>,
    static_splat_count: u64,
    streaming_splat_count: u64,
    scene_splat_count: u64,
    streaming_budget: Option<u64>,
    budget_satisfied: bool,
}

/// One Streamed SOG instance participating in a shared scene budget.
#[derive(Clone, Copy, Debug)]
pub struct GaussianStreamingSceneInput<'a> {
    pub manifest: &'a StreamedSogManifest,
    pub view: GaussianStreamingView,
    pub visible_leaves: &'a [bool],
    /// Pins visible leaves to their coarsest available LOD. The scene budget
    /// still accounts for those exact levels, but spare budget cannot upgrade
    /// them until the owning instance returns to adaptive selection.
    pub coarsest_only: bool,
}

/// LOD plans for all streamed instances under one scene-wide budget.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianStreamingScenePlan {
    instances: Vec<GaussianStreamingPlan>,
    static_splat_count: u64,
    streaming_splat_count: u64,
    scene_splat_count: u64,
    budget_satisfied: bool,
}

impl GaussianStreamingScenePlan {
    #[inline]
    #[must_use]
    pub fn instances(&self) -> &[GaussianStreamingPlan] {
        &self.instances
    }

    #[inline]
    #[must_use]
    pub fn into_instances(self) -> Vec<GaussianStreamingPlan> {
        self.instances
    }

    #[inline]
    #[must_use]
    pub const fn static_splat_count(&self) -> u64 {
        self.static_splat_count
    }

    #[inline]
    #[must_use]
    pub const fn streaming_splat_count(&self) -> u64 {
        self.streaming_splat_count
    }

    #[inline]
    #[must_use]
    pub const fn scene_splat_count(&self) -> u64 {
        self.scene_splat_count
    }

    #[inline]
    #[must_use]
    pub const fn budget_satisfied(&self) -> bool {
        self.budget_satisfied
    }
}

impl GaussianStreamingPlan {
    /// Returns one selection for every manifest leaf, in manifest order.
    #[inline]
    #[must_use]
    pub fn selections(&self) -> &[GaussianStreamingLeafSelection] {
        &self.selections
    }

    /// Returns the fixed, non-streamed splat occupancy supplied by the caller.
    #[inline]
    #[must_use]
    pub const fn static_splat_count(&self) -> u64 {
        self.static_splat_count
    }

    /// Returns the total selected Streamed SOG splats.
    #[inline]
    #[must_use]
    pub const fn streaming_splat_count(&self) -> u64 {
        self.streaming_splat_count
    }

    /// Returns fixed plus selected streamed splats.
    #[inline]
    #[must_use]
    pub const fn scene_splat_count(&self) -> u64 {
        self.scene_splat_count
    }

    /// Returns the remaining budget offered to streamed leaves, if enabled.
    ///
    /// As in PlayCanvas, this has a minimum of one even when fixed splats have
    /// already consumed the complete scene budget.
    #[inline]
    #[must_use]
    pub const fn streaming_budget(&self) -> Option<u64> {
        self.streaming_budget
    }

    /// Returns whether the final complete-level selection fits the scene budget.
    #[inline]
    #[must_use]
    pub const fn budget_satisfied(&self) -> bool {
        self.budget_satisfied
    }
}

/// Invalid policy input or arithmetic overflow during planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamingPolicyError {
    message: String,
}

impl GaussianStreamingPolicyError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GaussianStreamingPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for GaussianStreamingPolicyError {}

/// Evaluates distance LODs and applies a scene-wide whole-level splat budget.
///
/// Visible leaves start at the nearest available LOD at or below the requested
/// quality: an exact level is preferred, then a coarser level, then the closest
/// finer level if no coarser data exists. When over budget, leaves move one
/// available level per pass from farthest to nearest. When under budget, they
/// move one available level per pass from nearest to farthest, but only when
/// the complete finer level fits; the first non-fitting near candidate stops
/// upgrades, matching PlayCanvas's conservative behavior. Consequently the
/// budgeted result can be finer than the distance-optimal result when spare
/// budget can contain a complete finer level.
pub fn plan_streamed_sog_lods(
    manifest: &StreamedSogManifest,
    view: GaussianStreamingView,
    visible_leaves: &[bool],
    static_splat_count: u64,
    policy: GaussianStreamingPolicy,
) -> Result<GaussianStreamingPlan, GaussianStreamingPolicyError> {
    let normalized_forward = validate_inputs(manifest, view, visible_leaves, policy)?;
    let fov_scale = f64::from(view.tan_half_vertical_fov.min(view.tan_half_horizontal_fov))
        / f64::from(STREAMED_SOG_REFERENCE_TAN_HALF_FOV);

    let mut selections = Vec::with_capacity(manifest.leaves().len());
    let mut optimal_total = 0_u64;
    for (leaf_index, (leaf, visible)) in manifest
        .leaves()
        .iter()
        .zip(visible_leaves.iter().copied())
        .enumerate()
    {
        let (adjusted_local_distance, world_distance) = leaf_distances(
            leaf,
            view,
            normalized_forward,
            fov_scale,
            policy.behind_penalty,
        )?;
        let (optimal_lod, optimal_count) = if visible {
            let requested_lod =
                geometric_lod(adjusted_local_distance, manifest.lod_levels(), policy);
            let range = resolve_available_lod(leaf, requested_lod).ok_or_else(|| {
                GaussianStreamingPolicyError::new(format!(
                    "validated Streamed SOG leaf {leaf_index} has no available LOD"
                ))
            })?;
            optimal_total = optimal_total.checked_add(range.count()).ok_or_else(|| {
                GaussianStreamingPolicyError::new("optimal streamed splat total overflowed u64")
            })?;
            (Some(range.id().lod_level()), range.count())
        } else {
            (None, 0)
        };

        selections.push(GaussianStreamingLeafSelection {
            leaf: leaf.id(),
            visible,
            optimal_lod,
            budgeted_lod: optimal_lod,
            world_distance,
            optimal_count,
            budgeted_count: optimal_count,
        });
    }

    let streaming_budget = (policy.splat_budget > 0).then(|| {
        policy
            .splat_budget
            .saturating_sub(static_splat_count)
            .max(1)
    });
    let streaming_splat_count = if let Some(streaming_budget) = streaming_budget {
        balance_budget(manifest, &mut selections, optimal_total, streaming_budget)?
    } else {
        optimal_total
    };
    let scene_splat_count = static_splat_count
        .checked_add(streaming_splat_count)
        .ok_or_else(|| GaussianStreamingPolicyError::new("scene splat total overflowed u64"))?;
    let budget_satisfied = policy.splat_budget == 0 || scene_splat_count <= policy.splat_budget;

    Ok(GaussianStreamingPlan {
        selections,
        static_splat_count,
        streaming_splat_count,
        scene_splat_count,
        streaming_budget,
        budget_satisfied,
    })
}

/// Evaluates every streamed instance first, then applies one discrete budget
/// across the complete scene. Static visible occupancy is subtracted once.
///
/// This adapter is intentionally separate from [`plan_streamed_sog_lods`]: a
/// single-instance caller keeps the small direct path, while a renderer with
/// repeated sources or multiple transforms cannot accidentally apply the full
/// scene budget independently to every instance.
pub fn plan_streamed_sog_scene_lods(
    inputs: &[GaussianStreamingSceneInput<'_>],
    static_splat_count: u64,
    policy: GaussianStreamingPolicy,
) -> Result<GaussianStreamingScenePlan, GaussianStreamingPolicyError> {
    let distance_policy = GaussianStreamingPolicy {
        splat_budget: 0,
        ..policy
    };
    let mut instances = Vec::with_capacity(inputs.len());
    let mut streaming_splat_count = 0_u64;
    for input in inputs {
        let mut plan = plan_streamed_sog_lods(
            input.manifest,
            input.view,
            input.visible_leaves,
            0,
            distance_policy,
        )?;
        if input.coarsest_only {
            force_coarsest_lods(input.manifest, &mut plan)?;
        }
        streaming_splat_count = streaming_splat_count
            .checked_add(plan.streaming_splat_count)
            .ok_or_else(|| {
                GaussianStreamingPolicyError::new("scene streamed splat total overflowed u64")
            })?;
        instances.push(plan);
    }

    if policy.splat_budget > 0 {
        let budget = policy
            .splat_budget
            .saturating_sub(static_splat_count)
            .max(1);
        streaming_splat_count =
            balance_scene_budget(inputs, &mut instances, streaming_splat_count, budget)?;
    }

    for plan in &mut instances {
        plan.static_splat_count = 0;
        plan.streaming_splat_count =
            plan.selections.iter().try_fold(0_u64, |total, selection| {
                total.checked_add(selection.budgeted_count).ok_or_else(|| {
                    GaussianStreamingPolicyError::new(
                        "instance streamed splat total overflowed u64",
                    )
                })
            })?;
        plan.scene_splat_count = plan.streaming_splat_count;
        plan.streaming_budget = None;
        plan.budget_satisfied = true;
    }

    let scene_splat_count = static_splat_count
        .checked_add(streaming_splat_count)
        .ok_or_else(|| GaussianStreamingPolicyError::new("scene splat total overflowed u64"))?;
    Ok(GaussianStreamingScenePlan {
        instances,
        static_splat_count,
        streaming_splat_count,
        scene_splat_count,
        budget_satisfied: policy.splat_budget == 0 || scene_splat_count <= policy.splat_budget,
    })
}

fn force_coarsest_lods(
    manifest: &StreamedSogManifest,
    plan: &mut GaussianStreamingPlan,
) -> Result<(), GaussianStreamingPolicyError> {
    let mut streaming_splat_count = 0_u64;
    for (leaf, selection) in manifest.leaves().iter().zip(&mut plan.selections) {
        if !selection.visible {
            continue;
        }
        let coarsest = leaf
            .lods()
            .iter()
            .rev()
            .flatten()
            .next()
            .copied()
            .expect("validated Streamed SOG leaf has at least one LOD");
        selection.optimal_lod = Some(coarsest.id().lod_level());
        selection.budgeted_lod = selection.optimal_lod;
        selection.optimal_count = coarsest.count();
        selection.budgeted_count = coarsest.count();
        streaming_splat_count = streaming_splat_count
            .checked_add(coarsest.count())
            .ok_or_else(|| {
                GaussianStreamingPolicyError::new(
                    "coarsest-only streamed splat total overflowed u64",
                )
            })?;
    }
    plan.streaming_splat_count = streaming_splat_count;
    plan.scene_splat_count = streaming_splat_count;
    Ok(())
}

fn validate_inputs(
    manifest: &StreamedSogManifest,
    view: GaussianStreamingView,
    visible_leaves: &[bool],
    policy: GaussianStreamingPolicy,
) -> Result<[f64; 3], GaussianStreamingPolicyError> {
    if visible_leaves.len() != manifest.leaves().len() {
        return policy_error(format!(
            "visible leaf mask has {} entries; expected {}",
            visible_leaves.len(),
            manifest.leaves().len()
        ));
    }
    if !view.position.is_finite() || !view.forward.is_finite() {
        return policy_error("streaming camera position and forward must be finite");
    }
    if !view.tan_half_vertical_fov.is_finite()
        || view.tan_half_vertical_fov <= 0.0
        || !view.tan_half_horizontal_fov.is_finite()
        || view.tan_half_horizontal_fov <= 0.0
    {
        return policy_error("streaming camera half-FOV tangents must be finite and positive");
    }
    if !view.uniform_scale.is_finite() || view.uniform_scale <= 0.0 {
        return policy_error("Streamed SOG uniform scale must be finite and positive");
    }
    if !policy.lod_base_distance.is_finite() || policy.lod_base_distance <= 0.0 {
        return policy_error("Streamed SOG LOD base distance must be finite and positive");
    }
    if !policy.lod_multiplier.is_finite() || policy.lod_multiplier < 1.2 {
        return policy_error("Streamed SOG LOD multiplier must be finite and at least 1.2");
    }
    if !policy.behind_penalty.is_finite() || policy.behind_penalty < 1.0 {
        return policy_error("Streamed SOG behind penalty must be finite and at least one");
    }

    let forward = [
        f64::from(view.forward.x),
        f64::from(view.forward.y),
        f64::from(view.forward.z),
    ];
    let length =
        (forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2]).sqrt();
    if !length.is_finite() || length <= f64::EPSILON {
        return policy_error("streaming camera forward must be non-zero");
    }
    Ok([
        forward[0] / length,
        forward[1] / length,
        forward[2] / length,
    ])
}

fn leaf_distances(
    leaf: &StreamedSogLeaf,
    view: GaussianStreamingView,
    forward: [f64; 3],
    fov_scale: f64,
    behind_penalty: f32,
) -> Result<(f64, f32), GaussianStreamingPolicyError> {
    let min = leaf.bounds().min();
    let max = leaf.bounds().max();
    let position = [
        f64::from(view.position.x),
        f64::from(view.position.y),
        f64::from(view.position.z),
    ];
    let mut delta = [0.0; 3];
    for axis in 0..3 {
        let closest = position[axis].clamp(f64::from(min[axis]), f64::from(max[axis]));
        delta[axis] = closest - position[axis];
    }
    let actual_distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let mut penalized_distance = actual_distance;
    if behind_penalty > 1.0 && actual_distance > 0.01 {
        let dot_over_distance =
            (forward[0] * delta[0] + forward[1] * delta[1] + forward[2] * delta[2])
                / actual_distance;
        if dot_over_distance < 0.0 {
            let behind_amount = -dot_over_distance;
            let factor = 1.0 + behind_amount * (f64::from(behind_penalty) - 1.0);
            penalized_distance *= factor;
        }
    }

    let adjusted_local_distance = penalized_distance * fov_scale;
    let world_distance = adjusted_local_distance * f64::from(view.uniform_scale);
    if !world_distance.is_finite() || world_distance > f64::from(f32::MAX) {
        return policy_error(format!(
            "Streamed SOG leaf {} world distance is not representable as f32",
            leaf.id().index()
        ));
    }
    Ok((adjusted_local_distance, world_distance as f32))
}

fn geometric_lod(
    adjusted_local_distance: f64,
    lod_levels: u32,
    policy: GaussianStreamingPolicy,
) -> u32 {
    let max_lod = lod_levels - 1;
    if max_lod == 0 || adjusted_local_distance < f64::from(policy.lod_base_distance) {
        return 0;
    }

    let mut lod = 1;
    let mut next_threshold = f64::from(policy.lod_base_distance) * f64::from(policy.lod_multiplier);
    while lod < max_lod && adjusted_local_distance >= next_threshold {
        lod += 1;
        next_threshold *= f64::from(policy.lod_multiplier);
    }
    lod
}

fn resolve_available_lod(leaf: &StreamedSogLeaf, requested_lod: u32) -> Option<StreamedSogRange> {
    if let Some(range) = leaf.lod(requested_lod) {
        return Some(range);
    }
    for lod_level in requested_lod + 1..leaf.lods().len() as u32 {
        if let Some(range) = leaf.lod(lod_level) {
            return Some(range);
        }
    }
    (0..requested_lod)
        .rev()
        .find_map(|lod_level| leaf.lod(lod_level))
}

fn next_budget_coarser_lod(
    leaf: &StreamedSogLeaf,
    current_lod: u32,
    current_count: u64,
) -> Option<StreamedSogRange> {
    // Independently authored SSOG levels can be locally non-monotonic even
    // when their asset-wide counts decrease. Preserve every level for distance
    // selection, but a budget move must reduce the active workset.
    (current_lod + 1..leaf.lods().len() as u32)
        .filter_map(|lod_level| leaf.lod(lod_level))
        .find(|range| range.count() < current_count)
}

fn next_finer_lod(leaf: &StreamedSogLeaf, current_lod: u32) -> Option<StreamedSogRange> {
    (0..current_lod)
        .rev()
        .find_map(|lod_level| leaf.lod(lod_level))
}

fn balance_budget(
    manifest: &StreamedSogManifest,
    selections: &mut [GaussianStreamingLeafSelection],
    mut current_splats: u64,
    budget: u64,
) -> Result<u64, GaussianStreamingPolicyError> {
    let mut distance_order = selections
        .iter()
        .enumerate()
        .filter_map(|(index, selection)| selection.visible.then_some(index))
        .collect::<Vec<_>>();
    distance_order.sort_unstable_by(|left, right| {
        selections[*left]
            .world_distance
            .total_cmp(&selections[*right].world_distance)
            .then_with(|| left.cmp(right))
    });

    if current_splats > budget {
        while current_splats > budget {
            let mut modified = false;
            for &index in distance_order.iter().rev() {
                let current_lod = selections[index]
                    .budgeted_lod
                    .expect("distance order contains visible leaves only");
                let leaf = &manifest.leaves()[index];
                if let Some(coarser) =
                    next_budget_coarser_lod(leaf, current_lod, selections[index].budgeted_count)
                {
                    current_splats = replace_count(
                        current_splats,
                        selections[index].budgeted_count,
                        coarser.count(),
                    )?;
                    selections[index].budgeted_lod = Some(coarser.id().lod_level());
                    selections[index].budgeted_count = coarser.count();
                    modified = true;
                    if current_splats <= budget {
                        break;
                    }
                }
            }
            if !modified {
                break;
            }
        }
    } else if current_splats < budget {
        'upgrade: while current_splats < budget {
            let mut modified = false;
            for &index in &distance_order {
                let current_lod = selections[index]
                    .budgeted_lod
                    .expect("distance order contains visible leaves only");
                let leaf = &manifest.leaves()[index];
                if let Some(finer) = next_finer_lod(leaf, current_lod) {
                    let candidate_total = replace_count(
                        current_splats,
                        selections[index].budgeted_count,
                        finer.count(),
                    )?;
                    if candidate_total > budget {
                        break 'upgrade;
                    }
                    current_splats = candidate_total;
                    selections[index].budgeted_lod = Some(finer.id().lod_level());
                    selections[index].budgeted_count = finer.count();
                    modified = true;
                    if current_splats >= budget {
                        break 'upgrade;
                    }
                }
            }
            if !modified {
                break;
            }
        }
    }
    Ok(current_splats)
}

fn balance_scene_budget(
    inputs: &[GaussianStreamingSceneInput<'_>],
    plans: &mut [GaussianStreamingPlan],
    mut current_splats: u64,
    budget: u64,
) -> Result<u64, GaussianStreamingPolicyError> {
    let mut distance_order = plans
        .iter()
        .enumerate()
        .flat_map(|(instance_index, plan)| {
            plan.selections
                .iter()
                .enumerate()
                .filter_map(move |(leaf_index, selection)| {
                    selection.visible.then_some((
                        instance_index,
                        leaf_index,
                        selection.world_distance,
                    ))
                })
        })
        .collect::<Vec<_>>();
    distance_order.sort_unstable_by(|left, right| {
        left.2
            .total_cmp(&right.2)
            .then_with(|| (left.0, left.1).cmp(&(right.0, right.1)))
    });

    if current_splats > budget {
        while current_splats > budget {
            let mut modified = false;
            for &(instance_index, leaf_index, _) in distance_order.iter().rev() {
                let selection = &mut plans[instance_index].selections[leaf_index];
                let current_lod = selection
                    .budgeted_lod
                    .expect("distance order contains visible leaves only");
                let leaf = &inputs[instance_index].manifest.leaves()[leaf_index];
                if let Some(coarser) =
                    next_budget_coarser_lod(leaf, current_lod, selection.budgeted_count)
                {
                    current_splats =
                        replace_count(current_splats, selection.budgeted_count, coarser.count())?;
                    selection.budgeted_lod = Some(coarser.id().lod_level());
                    selection.budgeted_count = coarser.count();
                    modified = true;
                    if current_splats <= budget {
                        break;
                    }
                }
            }
            if !modified {
                break;
            }
        }
    } else if current_splats < budget {
        'upgrade: while current_splats < budget {
            let mut modified = false;
            for &(instance_index, leaf_index, _) in &distance_order {
                if inputs[instance_index].coarsest_only {
                    continue;
                }
                let selection = &mut plans[instance_index].selections[leaf_index];
                let current_lod = selection
                    .budgeted_lod
                    .expect("distance order contains visible leaves only");
                let leaf = &inputs[instance_index].manifest.leaves()[leaf_index];
                if let Some(finer) = next_finer_lod(leaf, current_lod) {
                    let candidate_total =
                        replace_count(current_splats, selection.budgeted_count, finer.count())?;
                    if candidate_total > budget {
                        break 'upgrade;
                    }
                    current_splats = candidate_total;
                    selection.budgeted_lod = Some(finer.id().lod_level());
                    selection.budgeted_count = finer.count();
                    modified = true;
                    if current_splats >= budget {
                        break 'upgrade;
                    }
                }
            }
            if !modified {
                break;
            }
        }
    }
    Ok(current_splats)
}

fn replace_count(
    total: u64,
    old_count: u64,
    new_count: u64,
) -> Result<u64, GaussianStreamingPolicyError> {
    total
        .checked_sub(old_count)
        .and_then(|remaining| remaining.checked_add(new_count))
        .ok_or_else(|| GaussianStreamingPolicyError::new("streaming splat total overflowed u64"))
}

fn policy_error<T>(message: impl Into<String>) -> Result<T, GaussianStreamingPolicyError> {
    Err(GaussianStreamingPolicyError::new(message))
}

#[cfg(test)]
mod tests {
    use myth_assets::loaders::parse_streamed_sog_manifest;

    use super::*;

    const COMPLETE_SINGLE_LEAF: &str = r#"{
        "version": 1,
        "count": 180,
        "counts": [100, 60, 20],
        "lodLevels": 3,
        "filenames": ["0/meta.json", "1/meta.json", "2/meta.json"],
        "tree": {
            "bound": { "min": [0, 0, 8], "max": [0, 0, 8] },
            "lods": {
                "0": { "file": 0, "offset": 0, "count": 100 },
                "1": { "file": 1, "offset": 0, "count": 60 },
                "2": { "file": 2, "offset": 0, "count": 20 }
            }
        }
    }"#;

    const SPARSE_SINGLE_LEAF: &str = r#"{
        "version": 1,
        "count": 120,
        "counts": [100, 0, 20],
        "lodLevels": 3,
        "filenames": ["0/meta.json", "2/meta.json"],
        "tree": {
            "bound": { "min": [0, 0, 8], "max": [0, 0, 8] },
            "lods": {
                "0": { "file": 0, "offset": 0, "count": 100 },
                "2": { "file": 1, "offset": 0, "count": 20 }
            }
        }
    }"#;

    const TWO_LEAF_BUDGET: &str = r#"{
        "version": 1,
        "count": 360,
        "counts": [200, 120, 40],
        "lodLevels": 3,
        "filenames": ["0/meta.json", "1/meta.json", "2/meta.json"],
        "tree": {
            "bound": { "min": [0, 0, 1], "max": [0, 0, 4] },
            "children": [
                {
                    "bound": { "min": [0, 0, 1], "max": [0, 0, 1] },
                    "lods": {
                        "0": { "file": 0, "offset": 0, "count": 100 },
                        "1": { "file": 1, "offset": 0, "count": 60 },
                        "2": { "file": 2, "offset": 0, "count": 20 }
                    }
                },
                {
                    "bound": { "min": [0, 0, 4], "max": [0, 0, 4] },
                    "lods": {
                        "0": { "file": 0, "offset": 100, "count": 100 },
                        "1": { "file": 1, "offset": 60, "count": 60 },
                        "2": { "file": 2, "offset": 20, "count": 20 }
                    }
                }
            ]
        }
    }"#;

    const NON_MONOTONIC_SINGLE_LEAF: &str = r#"{
        "version": 1,
        "count": 260,
        "counts": [100, 120, 40],
        "lodLevels": 3,
        "filenames": ["0/meta.json", "1/meta.json", "2/meta.json"],
        "tree": {
            "bound": { "min": [0, 0, 1], "max": [0, 0, 1] },
            "lods": {
                "0": { "file": 0, "offset": 0, "count": 100 },
                "1": { "file": 1, "offset": 0, "count": 120 },
                "2": { "file": 2, "offset": 0, "count": 40 }
            }
        }
    }"#;

    #[test]
    fn fov_sparse_lods_and_far_first_budget_follow_policy_table() {
        struct Case {
            name: &'static str,
            manifest: &'static str,
            tan_half_fov: f32,
            budget: u64,
            static_splats: u64,
            expected_optimal: &'static [u32],
            expected_budgeted: &'static [u32],
            expected_streaming: u64,
        }

        let cases = [
            Case {
                name: "45-degree reference FOV",
                manifest: COMPLETE_SINGLE_LEAF,
                tan_half_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
                budget: 0,
                static_splats: 0,
                expected_optimal: &[1],
                expected_budgeted: &[1],
                expected_streaming: 60,
            },
            Case {
                name: "wide FOV moves to a coarser band",
                manifest: COMPLETE_SINGLE_LEAF,
                tan_half_fov: 1.0,
                budget: 0,
                static_splats: 0,
                expected_optimal: &[2],
                expected_budgeted: &[2],
                expected_streaming: 20,
            },
            Case {
                name: "missing requested LOD prefers available coarser data",
                manifest: SPARSE_SINGLE_LEAF,
                tan_half_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
                budget: 0,
                static_splats: 0,
                expected_optimal: &[2],
                expected_budgeted: &[2],
                expected_streaming: 20,
            },
            Case {
                name: "spare budget admits one complete finer level",
                manifest: COMPLETE_SINGLE_LEAF,
                tan_half_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
                budget: 100,
                static_splats: 0,
                expected_optimal: &[1],
                expected_budgeted: &[0],
                expected_streaming: 100,
            },
            Case {
                name: "fixed occupancy leaves room to degrade the far leaf first",
                manifest: TWO_LEAF_BUDGET,
                tan_half_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
                budget: 170,
                static_splats: 10,
                expected_optimal: &[0, 0],
                expected_budgeted: &[0, 1],
                expected_streaming: 160,
            },
        ];

        for case in cases {
            let manifest = parse_streamed_sog_manifest(case.manifest.as_bytes()).unwrap();
            let visible = vec![true; manifest.leaves().len()];
            let plan = plan_streamed_sog_lods(
                &manifest,
                GaussianStreamingView {
                    position: Vec3::ZERO,
                    forward: Vec3::Z,
                    tan_half_vertical_fov: case.tan_half_fov,
                    tan_half_horizontal_fov: case.tan_half_fov,
                    uniform_scale: 1.0,
                },
                &visible,
                case.static_splats,
                GaussianStreamingPolicy {
                    splat_budget: case.budget,
                    ..GaussianStreamingPolicy::default()
                },
            )
            .unwrap();

            let optimal = plan
                .selections()
                .iter()
                .map(|selection| selection.optimal_lod.unwrap())
                .collect::<Vec<_>>();
            let budgeted = plan
                .selections()
                .iter()
                .map(|selection| selection.budgeted_lod.unwrap())
                .collect::<Vec<_>>();
            assert_eq!(optimal, case.expected_optimal, "{}", case.name);
            assert_eq!(budgeted, case.expected_budgeted, "{}", case.name);
            assert_eq!(
                plan.streaming_splat_count(),
                case.expected_streaming,
                "{}",
                case.name
            );
        }
    }

    #[test]
    fn coarsest_only_is_accounted_but_never_upgraded_by_spare_scene_budget() {
        let manifest = parse_streamed_sog_manifest(COMPLETE_SINGLE_LEAF.as_bytes()).unwrap();
        let visible = [true];
        let view = GaussianStreamingView {
            position: Vec3::ZERO,
            forward: Vec3::Z,
            tan_half_vertical_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
            tan_half_horizontal_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
            uniform_scale: 1.0,
        };
        let inputs = [
            GaussianStreamingSceneInput {
                manifest: &manifest,
                view,
                visible_leaves: &visible,
                coarsest_only: true,
            },
            GaussianStreamingSceneInput {
                manifest: &manifest,
                view,
                visible_leaves: &visible,
                coarsest_only: false,
            },
        ];

        let scene = plan_streamed_sog_scene_lods(
            &inputs,
            7,
            GaussianStreamingPolicy {
                splat_budget: 1_000,
                ..GaussianStreamingPolicy::default()
            },
        )
        .unwrap();
        assert_eq!(scene.instances()[0].selections()[0].budgeted_lod, Some(2));
        assert_eq!(scene.instances()[0].streaming_splat_count(), 20);
        assert_eq!(scene.instances()[1].selections()[0].budgeted_lod, Some(0));
        assert_eq!(scene.instances()[1].streaming_splat_count(), 100);
        assert_eq!(scene.streaming_splat_count(), 120);
        assert_eq!(scene.scene_splat_count(), 127);
    }

    #[test]
    fn budget_coarsening_skips_authored_lods_that_do_not_reduce_splats() {
        let manifest = parse_streamed_sog_manifest(NON_MONOTONIC_SINGLE_LEAF.as_bytes()).unwrap();
        let visible = [true];
        let view = GaussianStreamingView {
            position: Vec3::ZERO,
            forward: Vec3::Z,
            tan_half_vertical_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
            tan_half_horizontal_fov: STREAMED_SOG_REFERENCE_TAN_HALF_FOV,
            uniform_scale: 1.0,
        };
        let policy = GaussianStreamingPolicy {
            splat_budget: 50,
            ..GaussianStreamingPolicy::default()
        };

        let plan = plan_streamed_sog_lods(&manifest, view, &visible, 0, policy).unwrap();
        assert_eq!(plan.selections()[0].optimal_lod, Some(0));
        assert_eq!(plan.selections()[0].budgeted_lod, Some(2));
        assert_eq!(plan.streaming_splat_count(), 40);

        let inputs = [GaussianStreamingSceneInput {
            manifest: &manifest,
            view,
            visible_leaves: &visible,
            coarsest_only: false,
        }];
        let scene = plan_streamed_sog_scene_lods(&inputs, 0, policy).unwrap();
        assert_eq!(scene.instances()[0].selections()[0].budgeted_lod, Some(2));
        assert_eq!(scene.streaming_splat_count(), 40);
    }
}
