//! Application-level Gaussian runtime presets.

use std::fmt;

#[cfg(feature = "3dgs-sog")]
use myth_assets::GaussianStreamPolicy;
#[cfg(feature = "3dgs-sog")]
use myth_render::settings::GaussianStreamingSettings;
use myth_render::settings::{GaussianResidencyPolicy, GaussianWorksetPolicy};

/// Coherent resource and quality presets for the Gaussian runtime.
///
/// Presets are a convenient starting point, not a replacement for the
/// renderer and asset server's low-level Gaussian policies. Only the policies
/// enabled by the crate's 3DGS features participate. [`Balanced`](Self::Balanced)
/// resolves to their platform-specific defaults in every feature combination.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GaussianRuntimePreset {
    /// Favors bounded memory use and lower upload/request pressure.
    Performance,
    /// Uses the platform-specific defaults of every Gaussian policy.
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
    pub(crate) fn resolve(self) -> GaussianRuntimePolicies {
        let mut policies = GaussianRuntimePolicies::default();
        match self {
            Self::Performance => {
                policies.residency.gpu_source_budget_bytes =
                    (policies.residency.gpu_source_budget_bytes / 2).max(1);
                policies.residency.upload_budget_bytes_per_frame =
                    (policies.residency.upload_budget_bytes_per_frame / 2).max(1);
                policies.workset.max_active_splats =
                    (policies.workset.max_active_splats / 2).max(1);
                #[cfg(feature = "3dgs-sog")]
                {
                    policies.streaming.lod_base_distance *= 0.75;
                    policies.streaming.lod_multiplier *= 0.75;
                    policies.streaming.scene_splat_budget =
                        u64::from(policies.workset.max_active_splats);
                    policies.asset_stream.cpu_cache_budget_bytes /= 2;
                    policies.asset_stream.max_concurrent_chunk_requests = 1;
                }
            }
            Self::Balanced => {}
            Self::Quality => {
                policies.residency.gpu_source_budget_bytes =
                    policies.residency.gpu_source_budget_bytes.saturating_mul(2);
                policies.residency.upload_budget_bytes_per_frame = policies
                    .residency
                    .upload_budget_bytes_per_frame
                    .saturating_mul(2);
                policies.workset.max_active_splats =
                    policies.workset.max_active_splats.saturating_mul(2);
                #[cfg(feature = "3dgs-sog")]
                {
                    policies.streaming.lod_base_distance *= 1.5;
                    policies.streaming.lod_multiplier *= 1.5;
                    policies.asset_stream.cpu_cache_budget_bytes = policies
                        .asset_stream
                        .cpu_cache_budget_bytes
                        .saturating_mul(2);
                    policies.asset_stream.max_concurrent_chunk_requests = 4;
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
    #[cfg(feature = "3dgs-sog")]
    pub(crate) streaming: GaussianStreamingSettings,
    #[cfg(feature = "3dgs-sog")]
    pub(crate) asset_stream: GaussianStreamPolicy,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_mapping_preserves_defaults_and_monotonic_resource_quality() {
        let performance = GaussianRuntimePreset::Performance.resolve();
        let balanced = GaussianRuntimePreset::Balanced.resolve();
        let quality = GaussianRuntimePreset::Quality.resolve();

        assert_eq!(balanced.residency, GaussianResidencyPolicy::default());
        assert_eq!(balanced.workset, GaussianWorksetPolicy::default());
        #[cfg(feature = "3dgs-sog")]
        {
            assert_eq!(balanced.streaming, GaussianStreamingSettings::default());
            assert_eq!(balanced.asset_stream, GaussianStreamPolicy::default());
        }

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
        #[cfg(feature = "3dgs-sog")]
        {
            assert!(
                performance.streaming.lod_base_distance < balanced.streaming.lod_base_distance
                    && balanced.streaming.lod_base_distance < quality.streaming.lod_base_distance
                    && performance.streaming.lod_multiplier < balanced.streaming.lod_multiplier
                    && balanced.streaming.lod_multiplier < quality.streaming.lod_multiplier
            );
            assert_eq!(
                performance.streaming.scene_splat_budget,
                u64::from(performance.workset.max_active_splats)
            );
            assert_eq!(balanced.streaming.scene_splat_budget, 0);
            assert_eq!(quality.streaming.scene_splat_budget, 0);
            assert!(
                performance.asset_stream.cpu_cache_budget_bytes
                    < balanced.asset_stream.cpu_cache_budget_bytes
                    && balanced.asset_stream.cpu_cache_budget_bytes
                        < quality.asset_stream.cpu_cache_budget_bytes
            );
            assert!(
                performance.asset_stream.max_concurrent_chunk_requests
                    < balanced.asset_stream.max_concurrent_chunk_requests
                    && balanced.asset_stream.max_concurrent_chunk_requests
                        < quality.asset_stream.max_concurrent_chunk_requests
            );
        }
    }
}
