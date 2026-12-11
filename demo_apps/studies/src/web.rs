use super::{Player, View};
use myth::prelude::*;
use std::cell::Cell;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(
    inline_js = "export function selection() { return new URLSearchParams(location.search).get('scene') || 'lantern'; }"
)]
extern "C" {
    pub(super) fn selection() -> String;
}

thread_local! {
    static VIEW: Cell<Option<View>> = const { Cell::new(None) };
    static READY: Cell<bool> = const { Cell::new(false) };
    static REWIND: Cell<bool> = const { Cell::new(false) };
}

#[wasm_bindgen]
pub fn set_view(control: f32, x: f32, y: f32, zoom: f32, paused: bool) {
    VIEW.set(Some(View {
        control,
        pan: Vec2::new(x, y),
        zoom,
        paused,
    }));
}

#[wasm_bindgen]
pub fn reset_time() {
    REWIND.set(true);
}

#[wasm_bindgen]
pub fn ready() -> bool {
    READY.get()
}

impl Player {
    pub(super) fn input(&mut self, _: &Engine, _: f32) {
        if let Some(view) = VIEW.get() {
            self.view = view;
        }
        if REWIND.replace(false) {
            self.seconds = 0.;
        }
        READY.set(true);
    }
}
