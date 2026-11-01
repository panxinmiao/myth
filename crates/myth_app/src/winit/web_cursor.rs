//! Defer cursor mutations past winit's synchronous borrowed-canvas callbacks.
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Weak},
};

use super::{CursorIcon, Window, WindowId, winit_cursor_icon};

struct Pending {
    window: Weak<Window>,
    visible: Option<bool>,
    icon: Option<CursorIcon>,
    scheduled: bool,
}

thread_local! {
    static WINDOWS: RefCell<HashMap<WindowId, Pending>> = RefCell::new(HashMap::new());
}

pub(super) fn register(window: &Arc<Window>) {
    WINDOWS.with_borrow_mut(|windows| {
        windows.retain(|_, pending| pending.window.strong_count() != 0);
        windows.insert(
            window.id(),
            Pending {
                window: Arc::downgrade(window),
                visible: None,
                icon: None,
                scheduled: false,
            },
        );
    });
}

/// Returns false for windows managed outside the App runner.
pub(super) fn defer(window: &Window, visible: Option<bool>, icon: Option<CursorIcon>) -> bool {
    let id = window.id();
    let Some(schedule) = WINDOWS.with_borrow_mut(|windows| {
        let pending = windows.get_mut(&id)?;
        if let Some(visible) = visible {
            pending.visible = Some(visible);
        }
        if let Some(icon) = icon {
            pending.icon = Some(icon);
        }
        Some(!std::mem::replace(&mut pending.scheduled, true))
    }) else {
        return false;
    };
    if schedule {
        // spawn_local first polls on a later microtask. In particular, an
        // Occluded/Resized callback may still hold winit's canvas Ref here.
        wasm_bindgen_futures::spawn_local(async move {
            let Some((window, visible, icon)) = WINDOWS.with_borrow_mut(|windows| {
                let pending = windows.get_mut(&id)?;
                pending.scheduled = false;
                Some((
                    pending.window.upgrade()?,
                    pending.visible.take(),
                    pending.icon.take(),
                ))
            }) else {
                return;
            };
            if let Some(icon) = icon {
                Window::set_cursor(&window, winit_cursor_icon(icon));
            }
            if let Some(visible) = visible {
                Window::set_cursor_visible(&window, visible);
            }
        });
    }
    true
}
