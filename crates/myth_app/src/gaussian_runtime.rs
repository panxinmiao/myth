//! Application-level Gaussian runtime presets.

use std::fmt;

use myth_assets::GaussianStreamingResourcePolicy;
use myth_render::settings::{GaussianBudgetStrategy, GaussianLodPolicy};
use myth_render::settings::{GaussianResidencyPolicy, GaussianWorksetPolicy};

/// Coherent resource and quality presets for the Gaussian runtime.
///
/// Presets are a convenient starting point, not a replacement for the
/// renderer and asset server's low-level Gaussian policies. Only the policies
/// enabled by the crate's 3DGS features participate. [`Balanced`](Self::Balanced)
/// keeps the platform-specific resource and LOD defaults while selecting
/// reference-density-preserving workset sampling.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GaussianRuntimePreset {
    /// Favors bounded memory use and lower upload/request pressure.
    Performance,
    /// Uses platform-specific resource defaults while preserving reference-domain
    /// sampling density after streamed Region visibility.
    #[default]
    Balanced,
    /// Favors a larger resident set and higher streamed LODs.
    Quality,
}

impl fmt::Display for GaussianRuntimePreset {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Performance => "Performance",
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
        })
    }
}

impl GaussianRuntimePreset {
    pub(crate) fn resolve(
        self,
        current_resources: GaussianStreamingResourcePolicy,
    ) -> GaussianRuntimePolicies {
        let mut policies = GaussianRuntimePolicies::default();
        policies.resources.mgs.packed_full_response_policy =
            current_resources.mgs.packed_full_response_policy;
        match self {
            Self::Performance => {
                policies.workset.budget_strategy = GaussianBudgetStrategy::PreserveReferenceDensity;
                policies.residency.gpu_source_budget_bytes =
                    (policies.residency.gpu_source_budget_bytes / 2).max(1);
                policies.residency.upload_budget_bytes_per_frame =
                    (policies.residency.upload_budget_bytes_per_frame / 2).max(1);
                policies.workset.max_active_splats =
                    (policies.workset.max_active_splats / 2).max(1);
                policies.lod.target_error_pixels *= 4.0 / 3.0;
                policies.lod.fallback_lod_base_distance *= 0.75;
                policies.lod.fallback_lod_multiplier *= 0.75;
                policies.lod.visibility_grace_frames =
                    policies.lod.visibility_grace_frames.div_ceil(2);
                policies.lod.progressive_bootstrap_max_error_pixels *= 2.0;
                policies.lod.scene_splat_budget = u64::from(policies.workset.max_active_splats);
                policies.resources.mgs.cpu_cache_budget_bytes =
                    (policies.resources.mgs.cpu_cache_budget_bytes / 2).max(1);
                #[cfg(feature = "3dgs-sog")]
                {
                    policies.resources.streamed_sog.cpu_cache_budget_bytes =
                        (policies.resources.streamed_sog.cpu_cache_budget_bytes / 2).max(1);
                    policies
                        .resources
                        .streamed_sog
                        .max_concurrent_chunk_requests = 1;
                }
            }
            Self::Balanced => {
                policies.workset.budget_strategy = GaussianBudgetStrategy::PreserveReferenceDensity;
            }
            Self::Quality => {
                policies.workset.budget_strategy = GaussianBudgetStrategy::FillVisible;
                policies.residency.gpu_source_budget_bytes =
                    policies.residency.gpu_source_budget_bytes.saturating_mul(2);
                policies.residency.upload_budget_bytes_per_frame = policies
                    .residency
                    .upload_budget_bytes_per_frame
                    .saturating_mul(2);
                policies.workset.max_active_splats =
                    policies.workset.max_active_splats.saturating_mul(2);
                policies.lod.target_error_pixels *= 2.0 / 3.0;
                policies.lod.fallback_lod_base_distance *= 1.5;
                policies.lod.fallback_lod_multiplier *= 1.5;
                policies.lod.visibility_grace_frames =
                    policies.lod.visibility_grace_frames.saturating_mul(2);
                policies.lod.progressive_bootstrap_max_error_pixels *= 0.5;
                policies.resources.mgs.cpu_cache_budget_bytes = policies
                    .resources
                    .mgs
                    .cpu_cache_budget_bytes
                    .saturating_mul(2);
                #[cfg(feature = "3dgs-sog")]
                {
                    policies.resources.streamed_sog.cpu_cache_budget_bytes = policies
                        .resources
                        .streamed_sog
                        .cpu_cache_budget_bytes
                        .saturating_mul(2);
                    policies
                        .resources
                        .streamed_sog
                        .max_concurrent_chunk_requests = 4;
                }
            }
        }
        policies
    }
}

#[derive(Default)]
pub(crate) struct GaussianRuntimePolicies {
    pub(crate) residency: GaussianResidencyPolicy,
    pub(crate) workset: GaussianWorksetPolicy,
    pub(crate) lod: GaussianLodPolicy,
    pub(crate) resources: GaussianStreamingResourcePolicy,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_mapping_preserves_defaults_and_monotonic_resource_quality() {
        use std::num::NonZeroU64;

        use myth_assets::AssetFullResponsePolicy;

        let mut current_resources = GaussianStreamingResourcePolicy::default();
        current_resources.mgs.packed_full_response_policy =
            AssetFullResponsePolicy::AcceptBounded {
                max_bytes: NonZeroU64::new(8 * 1024 * 1024).unwrap(),
            };
        let performance = GaussianRuntimePreset::Performance.resolve(current_resources);
        let balanced = GaussianRuntimePreset::Balanced.resolve(current_resources);
        let quality = GaussianRuntimePreset::Quality.resolve(current_resources);

        assert_eq!(balanced.residency, GaussianResidencyPolicy::default());
        assert_eq!(
            balanced.workset.budget_strategy,
            GaussianBudgetStrategy::PreserveReferenceDensity
        );
        assert_eq!(
            balanced.workset.max_active_splats,
            GaussianWorksetPolicy::default().max_active_splats
        );
        assert_eq!(balanced.lod, GaussianLodPolicy::default());
        assert_eq!(
            balanced.resources.mgs.packed_full_response_policy,
            current_resources.mgs.packed_full_response_policy
        );

        assert!(
            performance.residency.gpu_source_budget_bytes
                < balanced.residency.gpu_source_budget_bytes
                && balanced.residency.gpu_source_budget_bytes
                    < quality.residency.gpu_source_budget_bytes
        );
        assert!(
            performance.residency.upload_budget_bytes_per_frame
                < balanced.residency.upload_budget_bytes_per_frame
                && balanced.residency.upload_budget_bytes_per_frame
                    < quality.residency.upload_budget_bytes_per_frame
        );
        assert!(
            performance.workset.max_active_splats < balanced.workset.max_active_splats
                && balanced.workset.max_active_splats < quality.workset.max_active_splats
        );
        assert_eq!(
            performance.workset.budget_strategy,
            GaussianBudgetStrategy::PreserveReferenceDensity
        );
        assert_eq!(
            quality.workset.budget_strategy,
            GaussianBudgetStrategy::FillVisible
        );
        assert!(
            performance.lod.target_error_pixels > balanced.lod.target_error_pixels
                && balanced.lod.target_error_pixels > quality.lod.target_error_pixels
                && performance.lod.fallback_lod_base_distance
                    < balanced.lod.fallback_lod_base_distance
                && balanced.lod.fallback_lod_base_distance < quality.lod.fallback_lod_base_distance
                && performance.lod.fallback_lod_multiplier < balanced.lod.fallback_lod_multiplier
                && balanced.lod.fallback_lod_multiplier < quality.lod.fallback_lod_multiplier
                && performance.lod.visibility_grace_frames < balanced.lod.visibility_grace_frames
                && balanced.lod.visibility_grace_frames < quality.lod.visibility_grace_frames
                && performance.lod.progressive_bootstrap_max_error_pixels
                    > balanced.lod.progressive_bootstrap_max_error_pixels
                && balanced.lod.progressive_bootstrap_max_error_pixels
                    > quality.lod.progressive_bootstrap_max_error_pixels
        );
        assert_eq!(
            performance.lod.scene_splat_budget,
            u64::from(performance.workset.max_active_splats)
        );
        assert_eq!(balanced.lod.scene_splat_budget, 0);
        assert_eq!(quality.lod.scene_splat_budget, 0);
        assert!(
            performance.resources.mgs.cpu_cache_budget_bytes
                < balanced.resources.mgs.cpu_cache_budget_bytes
                && balanced.resources.mgs.cpu_cache_budget_bytes
                    < quality.resources.mgs.cpu_cache_budget_bytes
        );
        assert_eq!(
            performance.resources.mgs.packed_full_response_policy,
            current_resources.mgs.packed_full_response_policy
        );
        assert_eq!(
            quality.resources.mgs.packed_full_response_policy,
            current_resources.mgs.packed_full_response_policy
        );
        #[cfg(feature = "3dgs-sog")]
        {
            assert!(
                performance.resources.streamed_sog.cpu_cache_budget_bytes
                    < balanced.resources.streamed_sog.cpu_cache_budget_bytes
                    && balanced.resources.streamed_sog.cpu_cache_budget_bytes
                        < quality.resources.streamed_sog.cpu_cache_budget_bytes
            );
            assert!(
                performance
                    .resources
                    .streamed_sog
                    .max_concurrent_chunk_requests
                    < balanced
                        .resources
                        .streamed_sog
                        .max_concurrent_chunk_requests
                    && balanced
                        .resources
                        .streamed_sog
                        .max_concurrent_chunk_requests
                        < quality.resources.streamed_sog.max_concurrent_chunk_requests
            );
        }
    }
}
