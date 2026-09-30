//! Opt-in Windows clipboard smoke test with no window or GPU requirement.
//!
//! First put a disposable text marker beginning `myth-egui-clipboard-smoke-`
//! on the system clipboard and set MYTH_EGUI_CLIPBOARD_SMOKE_TOKEN to that exact
//! marker. Then explicitly run this ignored test. It refuses to replace other
//! clipboard contents, restores its own marker, and never logs clipboard text.
//! Ordinary test runs do not read or modify the system clipboard.

#![cfg(target_os = "windows")]

fn integration() -> egui_winit::State {
    let context = egui::Context::default();
    egui_winit::State::new(
        context,
        egui::ViewportId::ROOT,
        &winit::raw_window_handle::DisplayHandle::windows(),
        None,
        None,
        None,
    )
}

struct RestoreMarker {
    state: egui_winit::State,
    original: String,
    test_values: [String; 2],
}

impl Drop for RestoreMarker {
    fn drop(&mut self) {
        // Do not replace a new clipboard value copied by the user during the test.
        if self
            .state
            .clipboard_text()
            .is_some_and(|text| self.test_values.contains(&text))
        {
            self.state.set_clipboard_text(self.original.clone());
        }
    }
}

#[test]
#[ignore = "requires an explicitly seeded disposable system clipboard marker"]
fn native_clipboard_is_shared_between_independent_egui_integrations() {
    let marker = std::env::var("MYTH_EGUI_CLIPBOARD_SMOKE_TOKEN")
        .expect("Set MYTH_EGUI_CLIPBOARD_SMOKE_TOKEN to a disposable clipboard marker first.");
    assert!(
        marker.starts_with("myth-egui-clipboard-smoke-") && marker.len() <= 256,
        "The smoke marker must use its dedicated prefix and fit within 256 bytes."
    );
    let mut state = integration();
    assert!(
        state.clipboard_text().as_deref() == Some(marker.as_str()),
        "Refusing to replace the clipboard: it does not contain the supplied smoke marker."
    );
    let mut owned = RestoreMarker {
        state,
        test_values: [format!("{marker}:copy"), format!("{marker}:paste")],
        original: marker,
    };
    let mut other = integration();
    owned.state.set_clipboard_text(owned.test_values[0].clone());
    assert!(
        other.clipboard_text().as_deref() == Some(owned.test_values[0].as_str()),
        "Copy did not reach the independent integration through the system clipboard."
    );
    other.set_clipboard_text(owned.test_values[1].clone());
    assert!(
        owned.state.clipboard_text().as_deref() == Some(owned.test_values[1].as_str()),
        "Paste did not read the independent integration's system clipboard update."
    );
}
