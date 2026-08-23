//! Platform-independent window abstraction.
//!
//! Defines a [`Window`] trait that decouples application logic from
//! specific windowing backends (e.g., winit). User code interacts with
//! this trait instead of concrete window types.
//!
//! When using the `winit` backend, the concrete implementation is
//! `winit::window::Window`. Advanced users can downcast via [`Window::as_any`]
//! to access platform-specific functionality.

use glam::Vec2;
use myth_core::PlatformError;

/// Cursor capture modes requested from a window backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorCaptureMode {
    /// Release any active pointer lock.
    None,
    /// Lock the pointer and report relative motion without confinement fallback.
    Locked,
}

/// Platform-independent mouse cursor icons.
///
/// Backends should map these semantic icons to the closest cursor provided by
/// the host platform. Unsupported icons may fall back to [`Default`](Self::Default).
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CursorIcon {
    /// The platform-dependent default cursor, usually an arrow.
    #[default]
    Default,
    /// A pointer indicating that the target can be activated, usually a hand.
    Pointer,
    /// A crosshair used for precise selection.
    Crosshair,
    /// An open hand indicating that the target can be grabbed.
    Grab,
    /// A closed hand indicating that the target is currently being grabbed.
    Grabbing,
    /// A busy cursor indicating that the user should wait.
    Wait,
    /// A cursor indicating that the requested action is not allowed.
    NotAllowed,
}

/// Platform-independent window interface.
///
/// Provides core window operations that application code typically needs:
/// setting the title, querying dimensions, requesting redraws, etc.
///
/// # Backend Access
///
/// For advanced use cases (e.g., UI framework integration), the underlying
/// platform window can be accessed via [`as_any`](Self::as_any) and downcasting:
///
/// ```rust,ignore
/// // When using the winit backend:
/// if let Some(winit_window) = window.as_any().downcast_ref::<winit::window::Window>() {
///     // Access winit-specific APIs
/// }
/// ```
pub trait Window: Send + Sync {
    /// Sets the window title.
    fn set_title(&self, title: &str);

    /// Returns the window's inner (client area) size in physical pixels.
    fn inner_size(&self) -> Vec2;

    /// Returns the display scale factor (DPI scaling).
    fn scale_factor(&self) -> f32;

    /// Requests the window to redraw.
    fn request_redraw(&self);

    /// Shows or hides the mouse cursor.
    fn set_cursor_visible(&self, visible: bool);

    /// Sets the semantic mouse cursor icon.
    ///
    /// The default implementation is a no-op so custom and headless window
    /// backends remain source compatible until they opt into this capability.
    fn set_cursor_icon(&self, icon: CursorIcon) {
        let _ = icon;
    }

    /// Requests or releases relative mouse input for first-person controls.
    ///
    /// A successful request does not necessarily mean the cursor is already
    /// captured. In particular, browsers acknowledge acquisition later via
    /// their pointer-lock lifecycle events.
    ///
    /// Backends that cannot confirm a correct pointer-lock lifecycle return a
    /// platform error instead of silently substituting cursor confinement.
    /// The default keeps custom/headless window implementations source
    /// compatible until they opt into this optional capability.
    fn set_cursor_capture(&self, mode: CursorCaptureMode) -> Result<(), PlatformError> {
        let _ = mode;
        Err(PlatformError::FeatureNotEnabled(
            "relative cursor grabbing is unavailable on this window backend".into(),
        ))
    }

    /// Returns the underlying platform window as `Any` for downcasting.
    ///
    /// This enables advanced users to access platform-specific APIs
    /// without coupling the core engine to any particular windowing backend.
    fn as_any(&self) -> &dyn std::any::Any;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CustomWindow;

    impl Window for CustomWindow {
        fn set_title(&self, _title: &str) {}

        fn inner_size(&self) -> Vec2 {
            Vec2::ZERO
        }

        fn scale_factor(&self) -> f32 {
            1.0
        }

        fn request_redraw(&self) {}

        fn set_cursor_visible(&self, _visible: bool) {}

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn cursor_icon_defaults_to_platform_default() {
        assert_eq!(CursorIcon::default(), CursorIcon::Default);
    }

    #[test]
    fn cursor_icon_is_optional_for_custom_window_backends() {
        CustomWindow.set_cursor_icon(CursorIcon::Pointer);
    }
}
