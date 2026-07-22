//! Platform-independent application continuity contracts.

/// Whether an application may currently update and render frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppLifecycleState {
    /// The application is visible and may update and render.
    Active,
    /// The window is temporarily hidden but retains its platform resources.
    Occluded,
    /// The platform has suspended the application.
    Suspended,
}

/// Monotonic identity of the current application-continuity interval.
///
/// Work captured under an older generation must not be published into the
/// current interaction state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AppLifecycleGeneration(pub(crate) u64);

impl AppLifecycleGeneration {
    /// Returns the numeric generation for diagnostics and serialization.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One application lifecycle transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppLifecycleEvent {
    /// State before the transition.
    pub previous: AppLifecycleState,
    /// State after the transition.
    pub current: AppLifecycleState,
    /// Continuity generation in effect after the transition.
    pub generation: AppLifecycleGeneration,
}
