//! Host preferences and asset-loading lifecycle, without scene-specific policy.

/// Root shared by the native viewers and staged gallery builds.
pub const ASSET_PATH: &str = match option_env!("MYTH_ASSET_PATH") {
    Some(path) => path,
    None => "examples/assets/",
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "
export function is_mobile_device() { return /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent); }
export function prefers_reduced_motion() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; }
")]
extern "C" {
    pub fn is_mobile_device() -> bool;
    pub fn prefers_reduced_motion() -> bool;
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn is_mobile_device() -> bool {
    false
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn prefers_reduced_motion() -> bool {
    false
}

/// Signal asset readiness to the web shell. Native viewers need no overlay.
pub fn hide_loading_overlay() {
    #[cfg(target_arch = "wasm32")]
    if let Some(doc) = web_sys::window().and_then(|win| win.document())
        && let Some(element) = doc.get_element_by_id("loading-overlay")
    {
        let _ = element.class_list().add_1("fade-out");
    }
}

#[derive(Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Pending,
    Ready,
    Failed,
}

/// Failure is terminal; late asset completion cannot undo it. A ready scene
/// can also report a later resource or binding error through the same shell.
/// Scenes remain responsible for loading and binding their own resources.
#[derive(Default)]
pub struct AssetLoading {
    phase: Phase,
    seconds: f32,
}

impl AssetLoading {
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.phase == Phase::Pending
    }

    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.phase == Phase::Ready
    }

    pub fn advance(&mut self, dt: f32) {
        if self.is_pending() && dt.is_finite() && dt > 0.0 {
            self.seconds += dt;
        }
    }

    #[must_use]
    pub fn timed_out(&self) -> bool {
        self.is_pending() && self.seconds > 90.0
    }

    /// Returns whether this was the first failure notification.
    pub fn fail(&mut self) -> bool {
        if self.phase == Phase::Failed {
            return false;
        }
        self.phase = Phase::Failed;
        true
    }

    pub fn ready(&mut self) {
        if self.is_pending() {
            self.phase = Phase::Ready;
            hide_loading_overlay();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AssetLoading;

    #[test]
    fn failed_assets_cannot_reveal_a_late_ready_scene() {
        let mut loading = AssetLoading::default();
        assert!(loading.fail());
        loading.ready();
        assert!(!loading.is_ready());
        assert!(!loading.fail());
    }

    #[test]
    fn watchdog_only_applies_during_startup() {
        let mut loading = AssetLoading::default();
        loading.advance(f32::NAN);
        loading.advance(-1.0);
        loading.advance(89.0);
        assert!(!loading.timed_out());
        loading.advance(2.0);
        assert!(loading.timed_out());
        loading.ready();
        assert!(loading.is_ready());
        assert!(!loading.timed_out());
        assert!(loading.fail());
        assert!(!loading.is_ready());
        loading.ready();
        assert!(!loading.is_ready());
    }
}
