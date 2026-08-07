//! Public resource policy for out-of-core Gaussian assets.
//!
//! MGS and Streamed SOG intentionally retain separate cache accounting and
//! transport semantics. This module gives applications one coherent
//! [`AssetServer`](crate::AssetServer) configuration surface without claiming
//! that the two backends share one physical cache.

use std::error::Error;
use std::fmt;

#[cfg(feature = "3dgs-sog")]
use crate::gaussian_stream::{GaussianStreamPolicy, GaussianStreamPolicyError};
use crate::io::AssetFullResponsePolicy;
use crate::mgs::MythGaussianStreamCachePolicy;

/// Resource policy for MGS sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MgsResourcePolicy {
    /// Soft budget for decoded physical pages, shared tables, required packed
    /// metadata and permitted packed complete-response residency across all
    /// active MGS sources.
    pub cpu_cache_budget_bytes: u64,
    /// Maximum number of MGS metadata or Resource read stages active across
    /// all sources. A packed complete-response cache hit still counts as a
    /// logical Resource read while its requested slice is copied.
    ///
    /// Valid values are in `1..=64`.
    pub max_concurrent_resource_requests: u32,
    /// Maximum number of MGS Resource or Page decode stages active across all
    /// sources.
    ///
    /// Valid values are in `1..=64`.
    pub max_concurrent_decodes: u32,
    /// Hard limit for encoded Resource bytes admitted across all active MGS
    /// Page jobs. A Page whose declared closure cannot fit fails with a policy
    /// diagnostic instead of temporarily exceeding this limit. Explicitly
    /// accepted packed complete responses are transport-cache residency and
    /// remain governed by [`AssetFullResponsePolicy`] plus
    /// [`Self::cpu_cache_budget_bytes`].
    pub max_in_flight_stored_bytes: u64,
    /// Hard limit for decoded Resource bytes admitted across all active MGS
    /// Page jobs. A Page whose declared closure cannot fit fails with a policy
    /// diagnostic instead of temporarily exceeding this limit.
    pub max_in_flight_decoded_bytes: u64,
    /// Response policy used when a server ignores an exact packed-MGS byte
    /// range request and returns the complete object.
    pub packed_full_response_policy: AssetFullResponsePolicy,
}

impl MgsResourcePolicy {
    /// Returns this policy with an explicit packed-MGS complete-response
    /// fallback.
    #[must_use]
    pub const fn with_packed_full_response_policy(
        mut self,
        packed_full_response_policy: AssetFullResponsePolicy,
    ) -> Self {
        self.packed_full_response_policy = packed_full_response_policy;
        self
    }
}

impl Default for MgsResourcePolicy {
    fn default() -> Self {
        MythGaussianStreamCachePolicy::default().into()
    }
}

impl From<MythGaussianStreamCachePolicy> for MgsResourcePolicy {
    fn from(policy: MythGaussianStreamCachePolicy) -> Self {
        Self {
            cpu_cache_budget_bytes: policy.cpu_cache_budget_bytes,
            max_concurrent_resource_requests: policy.max_concurrent_resource_requests,
            max_concurrent_decodes: policy.max_concurrent_decodes,
            max_in_flight_stored_bytes: policy.max_in_flight_stored_bytes,
            max_in_flight_decoded_bytes: policy.max_in_flight_decoded_bytes,
            packed_full_response_policy: policy.packed_full_response_policy,
        }
    }
}

impl From<MgsResourcePolicy> for MythGaussianStreamCachePolicy {
    fn from(policy: MgsResourcePolicy) -> Self {
        Self {
            cpu_cache_budget_bytes: policy.cpu_cache_budget_bytes,
            max_concurrent_resource_requests: policy.max_concurrent_resource_requests,
            max_concurrent_decodes: policy.max_concurrent_decodes,
            max_in_flight_stored_bytes: policy.max_in_flight_stored_bytes,
            max_in_flight_decoded_bytes: policy.max_in_flight_decoded_bytes,
            packed_full_response_policy: policy.packed_full_response_policy,
        }
    }
}

/// Resource policy for the PlayCanvas Streamed SOG compatibility backend.
#[cfg(feature = "3dgs-sog")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamedSogResourcePolicy {
    /// Soft budget for decoded Streamed SOG chunks across all active sources.
    pub cpu_cache_budget_bytes: u64,
    /// Maximum number of current logical chunk requests across all sources.
    ///
    /// Valid values are in `1..=32`.
    pub max_concurrent_chunk_requests: u32,
}

#[cfg(feature = "3dgs-sog")]
impl Default for StreamedSogResourcePolicy {
    fn default() -> Self {
        GaussianStreamPolicy::default().into()
    }
}

#[cfg(feature = "3dgs-sog")]
impl From<GaussianStreamPolicy> for StreamedSogResourcePolicy {
    fn from(policy: GaussianStreamPolicy) -> Self {
        Self {
            cpu_cache_budget_bytes: policy.cpu_cache_budget_bytes,
            max_concurrent_chunk_requests: policy.max_concurrent_chunk_requests,
        }
    }
}

#[cfg(feature = "3dgs-sog")]
impl From<StreamedSogResourcePolicy> for GaussianStreamPolicy {
    fn from(policy: StreamedSogResourcePolicy) -> Self {
        Self {
            cpu_cache_budget_bytes: policy.cpu_cache_budget_bytes,
            max_concurrent_chunk_requests: policy.max_concurrent_chunk_requests,
        }
    }
}

/// Complete AssetServer policy for out-of-core Gaussian resources.
///
/// MGS and Streamed SOG caches are independent. Their budgets are therefore
/// independent soft limits and may both be resident when an application mixes
/// the two source families.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct GaussianStreamingResourcePolicy {
    /// MGS page, table and packed-transport policy.
    pub mgs: MgsResourcePolicy,
    /// PlayCanvas Streamed SOG compatibility policy.
    #[cfg(feature = "3dgs-sog")]
    pub streamed_sog: StreamedSogResourcePolicy,
}

impl GaussianStreamingResourcePolicy {
    pub(crate) fn validate(self) -> Result<(), GaussianStreamingResourcePolicyError> {
        self.mgs
            .validate()
            .map_err(GaussianStreamingResourcePolicyError::new)?;
        #[cfg(feature = "3dgs-sog")]
        GaussianStreamPolicyError::validate(self.streamed_sog.into())
            .map_err(GaussianStreamingResourcePolicyError::from)?;
        Ok(())
    }
}

impl MgsResourcePolicy {
    fn validate(self) -> Result<(), String> {
        if !(1..=64).contains(&self.max_concurrent_resource_requests) {
            return Err(format!(
                "MGS max_concurrent_resource_requests must be in 1..=64, got {}",
                self.max_concurrent_resource_requests
            ));
        }
        if !(1..=64).contains(&self.max_concurrent_decodes) {
            return Err(format!(
                "MGS max_concurrent_decodes must be in 1..=64, got {}",
                self.max_concurrent_decodes
            ));
        }
        if self.max_in_flight_stored_bytes == 0 {
            return Err("MGS max_in_flight_stored_bytes must be non-zero".into());
        }
        if self.max_in_flight_decoded_bytes == 0 {
            return Err("MGS max_in_flight_decoded_bytes must be non-zero".into());
        }
        Ok(())
    }
}

/// Invalid [`GaussianStreamingResourcePolicy`] supplied at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamingResourcePolicyError {
    message: String,
}

impl GaussianStreamingResourcePolicyError {
    fn new(message: String) -> Self {
        Self { message }
    }
}

#[cfg(feature = "3dgs-sog")]
impl From<GaussianStreamPolicyError> for GaussianStreamingResourcePolicyError {
    fn from(error: GaussianStreamPolicyError) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}

impl fmt::Display for GaussianStreamingResourcePolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for GaussianStreamingResourcePolicyError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mgs_admission_policy_is_nonzero_and_round_trips() {
        let policy = MgsResourcePolicy::default();
        assert!((1..=64).contains(&policy.max_concurrent_resource_requests));
        assert!((1..=64).contains(&policy.max_concurrent_decodes));
        assert!(policy.max_in_flight_stored_bytes > 0);
        assert!(policy.max_in_flight_decoded_bytes > 0);
        let maximum_standard_page_decoded_closure =
            myth_gaussian::stream::GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES
                + u64::from(myth_gaussian::stream::GAUSSIAN_STREAM_MAX_PAGE_SPLATS) * (24 + 4);
        assert!(
            policy.max_in_flight_stored_bytes
                >= myth_gaussian::stream::GAUSSIAN_STREAM_MAX_SHARED_TABLE_DECODED_BYTES
        );
        assert!(policy.max_in_flight_decoded_bytes >= maximum_standard_page_decoded_closure);
        assert_eq!(
            MgsResourcePolicy::from(MythGaussianStreamCachePolicy::from(policy)),
            policy
        );
    }

    #[test]
    fn invalid_mgs_admission_policy_is_rejected() {
        let mut policy = GaussianStreamingResourcePolicy::default();
        policy.mgs.max_concurrent_resource_requests = 0;
        assert!(policy.validate().is_err());

        let mut policy = GaussianStreamingResourcePolicy::default();
        policy.mgs.max_concurrent_decodes = 65;
        assert!(policy.validate().is_err());

        let mut policy = GaussianStreamingResourcePolicy::default();
        policy.mgs.max_in_flight_stored_bytes = 0;
        assert!(policy.validate().is_err());

        let mut policy = GaussianStreamingResourcePolicy::default();
        policy.mgs.max_in_flight_decoded_bytes = 0;
        assert!(policy.validate().is_err());
    }

    #[test]
    fn asset_server_rejects_invalid_mgs_policy_without_partial_update() {
        let assets = crate::AssetServer::new();
        let baseline = assets.gaussian_streaming_resource_policy();
        let mut invalid = baseline;
        invalid.mgs.max_concurrent_decodes = 0;
        assert!(
            assets
                .set_gaussian_streaming_resource_policy(invalid)
                .is_err()
        );
        assert_eq!(assets.gaussian_streaming_resource_policy(), baseline);
    }
}
