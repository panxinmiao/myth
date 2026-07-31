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
    /// Soft budget for decoded physical pages, shared tables and permitted
    /// packed complete-response residency across all active MGS sources.
    pub cpu_cache_budget_bytes: u64,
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
            packed_full_response_policy: policy.packed_full_response_policy,
        }
    }
}

impl From<MgsResourcePolicy> for MythGaussianStreamCachePolicy {
    fn from(policy: MgsResourcePolicy) -> Self {
        Self {
            cpu_cache_budget_bytes: policy.cpu_cache_budget_bytes,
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
        #[cfg(feature = "3dgs-sog")]
        GaussianStreamPolicyError::validate(self.streamed_sog.into())
            .map_err(GaussianStreamingResourcePolicyError::from)?;
        Ok(())
    }
}

/// Invalid [`GaussianStreamingResourcePolicy`] supplied at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianStreamingResourcePolicyError {
    message: String,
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
