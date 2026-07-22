//! Asynchronous, renderer-backed visual selection contracts.
//!
//! Pick coordinates are physical render-target pixels, not logical window
//! coordinates. A visual hit describes what the submitted frame displayed; it
//! does not imply that the point is reachable or suitable for navigation.
//! The first implementation reconstructs hits from rendered depth, so results
//! are approximations rather than exact geometry intersections.

use std::fmt;

use bitflags::bitflags;
use myth_scene::SceneHit;

/// Opaque identity of one asynchronous visual-pick request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisualPickRequestId {
    pub(crate) picker: u64,
    pub(crate) epoch: u64,
    pub(crate) serial: u64,
}

/// Parameters applied when resolving a visual-pick request.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VisualPickOptions {
    /// Minimum rendered alpha accepted as a visual hit.
    ///
    /// The value must be finite and in the inclusive range `0.0..=1.0`.
    /// Values below the renderer's `1/255` visibility cutoff are clamped to
    /// that cutoff so picking cannot select a fragment that was discarded from
    /// the displayed frame.
    pub alpha_threshold: f32,
}

impl VisualPickOptions {
    /// Creates validated visual-pick options.
    pub fn new(alpha_threshold: f32) -> Result<Self, VisualPickError> {
        let options = Self { alpha_threshold };
        options.validate()?;
        Ok(options)
    }

    /// Validates values before a request is queued.
    pub fn validate(&self) -> Result<(), VisualPickError> {
        if !self.alpha_threshold.is_finite() || !(0.0..=1.0).contains(&self.alpha_threshold) {
            return Err(VisualPickError::InvalidOptions);
        }
        Ok(())
    }
}

impl Default for VisualPickOptions {
    fn default() -> Self {
        Self {
            alpha_threshold: 0.3,
        }
    }
}

/// Current state of an asynchronous visual-pick request.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum VisualPickStatus {
    /// GPU work or readback has not completed yet.
    Pending,
    /// The request completed for the provider coverage described by the result.
    Ready(VisualPickResult),
}

bitflags! {
    /// Visual providers evaluated by a completed pick.
    ///
    /// Coverage is composable so future mesh and application providers can
    /// participate in the same result without changing the public contract.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct VisualPickCoverage: u32 {
        /// Rendered Gaussian fragments were evaluated against opaque scene depth.
        ///
        /// A miss does not imply that the pixel contains no opaque mesh.
        const GAUSSIAN = 1 << 0;
    }
}

/// Completed visual-pick result and the scope in which a miss is meaningful.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VisualPickResult {
    /// Nearest visual hit produced by the covered providers.
    pub hit: Option<SceneHit>,
    /// Providers that participated in the result.
    pub coverage: VisualPickCoverage,
}

/// Failure to submit or resolve a visual-pick request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VisualPickError {
    /// The renderer is not initialized or cannot provide visual picking.
    RendererUnavailable,
    /// No active scene is available to own and validate the result.
    SceneUnavailable,
    /// The requested physical pixel is outside the current render target.
    InvalidPixel,
    /// One or more option values are invalid.
    InvalidOptions,
    /// The bounded asynchronous request queue has no free capacity.
    QueueFull,
    /// No live request matches the supplied request identity.
    UnknownRequest,
    /// GPU readback or result decoding failed.
    ReadbackFailed,
    /// The request epoch, submitted scene, node, or asset generation is no longer current.
    Stale,
}

impl fmt::Display for VisualPickError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::RendererUnavailable => "visual picking is unavailable from the renderer",
            Self::SceneUnavailable => "visual picking requires an active scene",
            Self::InvalidPixel => "visual pick pixel is outside the physical render target",
            Self::InvalidOptions => "visual pick options are invalid",
            Self::QueueFull => "visual pick request queue is full",
            Self::UnknownRequest => "visual pick request is unknown",
            Self::ReadbackFailed => "visual pick GPU readback or decoding failed",
            Self::Stale => "visual pick request became stale",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for VisualPickError {}
